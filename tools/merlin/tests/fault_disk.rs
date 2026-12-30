//! Disk durability and JSONL rotation fault-injection tests for Merlin v2.4.

use merlin::fencing::{
    BarrierTimeoutOutcome, CommandDisposition, FencedCommand, FencingConfig, FencingManager,
};
use merlin::oob_guard::{OobDecision, OobGuardConfig, OobState, OutOfBandGuard, SystemTelemetry};
use merlin::store::{DurabilityMode, ExperienceRow, ExperienceStore};
use merlin::worker::{MicroBranchCoordinator, count_own_zombies_in_proc};
use std::sync::Arc;
use std::thread;

use merlin::detector::MultiMetricDetector;
use merlin::metrics::MetricKind;
use merlin::ring_buffer::{AsyncBatchedObserver, AsyncObserverConfig};

use std::env;
use std::fs;
use std::time::Duration;

use merlin::metrics::MetricFrame;
use merlin::safety_gate::{IntegrityTier, SnapshotSafetyGate};

#[test]
fn fault_snapshot_fsync_and_torn_tmp_power_loss_recovery() {
    let tmp = env::temp_dir().join(format!("merlin_fi_snap_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);

    let mut gate = SnapshotSafetyGate::new(&tmp, 4).unwrap();
    let payload1 = vec![0x42u8; 8192];
    let payload2 = vec![0x99u8; 8192];

    gate.save_snapshot("snap1", 100, 1, &payload1, IntegrityTier::DiskSha256)
        .unwrap();
    let rec2 = gate
        .save_snapshot("snap2", 200, 1, &payload2, IntegrityTier::DiskSha256)
        .unwrap();

    // Simulate power loss leaving a torn .tmp file AND a corrupted snap2
    fs::write(tmp.join(".snap3.tmp"), b"half-written-power-loss-garbage").unwrap();
    let mut corrupted = fs::read(&rec2.path).unwrap();
    corrupted[4096] ^= 0x04;
    fs::write(&rec2.path, corrupted).unwrap();

    // Must ignore torn .tmp, reject corrupted snap2, and recover snap1 cleanly
    let restored = gate.load_latest_valid().unwrap().unwrap();
    assert!(restored.fell_back_from_corrupt);
    assert_eq!(restored.slot_name, "snap1");
    assert_eq!(restored.payload, payload1);

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn fault_jsonl_rotation_bounds_disk_usage() {
    let dir = std::env::temp_dir().join(format!("merlin_jsonl_rot_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();

    let jsonl_path = dir.join("telemetry.jsonl");
    let obs_cfg = AsyncObserverConfig {
        ring_capacity: 1024,
        batch_size: 16,
        poll_interval: Duration::from_micros(200),
        jsonl_path: Some(jsonl_path.clone()),
        jsonl_max_bytes: 4096,
        jsonl_max_backups: 2,
        jsonl_sample_every: 1,
        ..AsyncObserverConfig::default()
    };
    let observer =
        AsyncBatchedObserver::spawn(obs_cfg, MultiMetricDetector::new_default(), |_| {}).unwrap();

    // Push 400 frames (~80 KB raw JSONL) with a 4 KB x (1 + 2) = ~12 KB rotation cap
    for step in 1..=400u64 {
        let mut frame = MetricFrame {
            step,
            timestamp_us: step * 1000,
            step_latency_us: 800.0,
            values: [0.0; 7],
        };
        frame.set(MetricKind::TrainLoss, 1.5);
        frame.set(MetricKind::GradNorm, 0.8);
        assert!(observer.push_nonblocking(frame));
        if step % 32 == 0 {
            thread::sleep(Duration::from_millis(2));
        }
    }
    let stats = observer.shutdown();
    assert_eq!(stats.frames_processed, 400);

    let mut total_bytes = 0u64;
    let mut file_count = 0usize;
    for entry in fs::read_dir(&dir).unwrap().flatten() {
        total_bytes += entry.metadata().unwrap().len();
        file_count += 1;
    }
    // Active + 2 backups = at most 3 files, total strictly bounded well below raw ~80 KB
    assert!(
        file_count <= 3,
        "Expected <= 3 rotated files, got {file_count}"
    );
    assert!(
        total_bytes <= 3 * 8192,
        "Expected bounded disk usage <= 24 KB, got {total_bytes} bytes"
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_fencing_epoch_stale_drop_and_safe_halt() {
    let mut fm = FencingManager::new(FencingConfig::default());
    assert_eq!(fm.begin_barrier(), Some(1));

    // 1st & 2nd timeout -> FailOpen
    assert!(matches!(
        fm.on_barrier_timeout(),
        BarrierTimeoutOutcome::FailOpen {
            aborted_epoch: 1,
            new_local_epoch: 2,
            consecutive_fail_open: 1
        }
    ));
    assert!(matches!(
        fm.handle_command(FencedCommand::Ack { epoch: 1 }),
        CommandDisposition::StaleDropped {
            cmd_epoch: 1,
            local_epoch: 2
        }
    ));
    assert!(matches!(
        fm.on_barrier_timeout(),
        BarrierTimeoutOutcome::FailOpen {
            aborted_epoch: 2,
            new_local_epoch: 3,
            consecutive_fail_open: 2
        }
    ));
    assert!(matches!(
        fm.handle_command(FencedCommand::Restore {
            epoch: 2,
            snapshot_step: 100
        }),
        CommandDisposition::StaleDropped {
            cmd_epoch: 2,
            local_epoch: 3
        }
    ));
    // 3rd timeout -> SafeHaltTriggered
    assert!(matches!(
        fm.on_barrier_timeout(),
        BarrierTimeoutOutcome::SafeHaltTriggered {
            aborted_epoch: 3,
            final_local_epoch: 4,
            consecutive_fail_open: 3
        }
    ));
    assert!(fm.is_safe_halted());
    assert_eq!(
        fm.handle_command(FencedCommand::Ack { epoch: 3 }),
        CommandDisposition::RejectedHalted
    );
}

#[test]
fn test_oob_guard_halted_oob_no_auto_resume() {
    let mut guard = OutOfBandGuard::new(OobGuardConfig::default());
    let crit = SystemTelemetry {
        rss_bytes: 920,
        mem_limit_bytes: 1000,
        rss_growth_bytes_per_sec: 1.0,
        step_ms: 1.0,
        baseline_median_step_ms: 1.0,
        since_last_heartbeat: Duration::from_secs(1),
    };
    assert!(matches!(
        guard.evaluate(&crit),
        OobDecision::TriggerSafePause { .. }
    ));
    assert_eq!(guard.state(), OobState::HaltedOob);

    // Even if memory drops to 40%, evaluate() must NEVER auto-resume.
    let low = SystemTelemetry {
        rss_bytes: 400,
        ..crit
    };
    assert!(matches!(
        guard.evaluate(&low),
        OobDecision::RemainHaltedOob { .. }
    ));
    // Operator resume denied if mem >= 60% or not confirmed
    assert!(guard.try_operator_resume(0.65, true).is_err());
    assert!(guard.try_operator_resume(0.50, false).is_err());
    // Allowed when mem < 60% AND operator confirmed
    assert!(guard.try_operator_resume(0.50, true).is_ok());
    assert_eq!(guard.state(), OobState::Healthy);
}

#[test]
fn test_sqlite_wal_single_writer_8_threads_zero_busy() {
    let db = std::env::temp_dir().join(format!("merlin_test_wal_{}.db", std::process::id()));
    let _ = fs::remove_file(&db);
    let store = ExperienceStore::open(&db, DurabilityMode::Batch).unwrap();
    let handle = Arc::new(store.handle());

    let mut threads = Vec::new();
    for t in 0..8usize {
        let h = Arc::clone(&handle);
        threads.push(thread::spawn(move || {
            for i in 0..125u64 {
                h.record(ExperienceRow {
                    run_id: format!("t{t}"),
                    step: i,
                    context_key: "p0_m01".into(),
                    action: "DecayLrHalf".into(),
                    reward: 0.42,
                    status: "COMPLETED".into(),
                })
                .unwrap();
            }
        }));
    }
    for th in threads {
        th.join().unwrap();
    }
    handle.flush().unwrap();
    assert_eq!(handle.row_count().unwrap(), 1000);
    assert_eq!(handle.sqlite_busy_count(), 0);
    store.shutdown();
    let _ = fs::remove_file(&db);
    let _ = fs::remove_file(format!("{}-wal", db.display()));
    let _ = fs::remove_file(format!("{}-shm", db.display()));
}

#[test]
fn test_worker_subreaper_zero_zombies() {
    let coord = MicroBranchCoordinator::new(format!("ut_{}", std::process::id())).unwrap();
    let res = coord
        .run_isolated_worker(
            "b1",
            "sh",
            &["-c", "sleep 30 & sleep 30"],
            Duration::from_millis(80),
            Duration::from_millis(40),
        )
        .unwrap();
    assert!(res.timed_out);
    assert!(res.workdir_cleaned);
    assert_eq!(count_own_zombies_in_proc(), 0);
}
