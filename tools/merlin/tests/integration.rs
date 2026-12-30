//! Integration tests for Merlin v2.4 covering IPC framing, Slicing-by-8 CRC-32,
//! live epoch synchronization, alarm cooldown, SQLite WAL auto-flush, and D-UCB beta sweep.

use std::env;
use std::fs;
use std::io::Cursor;
use std::thread;
use std::time::Duration;

use merlin::bandit::{Action, BanditConfig, run_beta_sensitivity_sweep};
use merlin::error::MerlinError;
use merlin::fencing::FencingConfig;
use merlin::ipc::WireMessage;
use merlin::metrics::{MetricFrame, MetricKind};
use merlin::oob_guard::OobGuardConfig;
use merlin::orchestrator::{MerlinConfig, MerlinOrchestrator};
use merlin::ring_buffer::AsyncObserverConfig;
use merlin::safety_gate::crc32_ieee;
use merlin::store::{DurabilityMode, ExperienceRow, ExperienceStore};

#[test]
fn integration_ipc_roundtrip_and_corruption_detection() {
    let mut frame = MetricFrame {
        step: 12345,
        timestamp_us: 987654321,
        step_latency_us: 9.42,
        values: [0.0; MetricKind::COUNT],
    };
    frame.set(MetricKind::TrainLoss, 0.1234);
    frame.set(MetricKind::QuantGap, 0.0042);

    let messages = vec![
        WireMessage::Telemetry(frame),
        WireMessage::BarrierRequest {
            epoch: 7,
            step: 500,
            last_snapshot_step: 500,
        },
        WireMessage::BarrierAck { epoch: 7 },
        WireMessage::BarrierAbort { aborted_epoch: 7 },
        WireMessage::RestoreCommand {
            epoch: 8,
            snapshot_step: 450,
            action_id: 1,
        },
        WireMessage::SafeHalt {
            epoch: 9,
            reason_code: 90,
        },
    ];

    let mut wire = Vec::new();
    for msg in &messages {
        msg.write_to(&mut wire).unwrap();
    }

    let mut cursor = Cursor::new(&wire);
    for expected in &messages {
        let decoded = WireMessage::read_from(&mut cursor).unwrap();
        assert_eq!(&decoded, expected);
    }

    // Flip 1 byte in an encoded frame -> must fail with MerlinError::Ipc
    let mut corrupted = WireMessage::BarrierAck { epoch: 42 }.encode();
    corrupted[10] ^= 0x01;
    let mut bad_cursor = Cursor::new(&corrupted);
    let err = WireMessage::read_from(&mut bad_cursor).unwrap_err();
    assert!(matches!(err, MerlinError::Ipc(_)));
}

#[test]
fn integration_slicing_by_8_crc32_matches_reference() {
    // Reference byte-at-a-time IEEE CRC-32
    fn ref_crc32(data: &[u8]) -> u32 {
        let mut crc = 0xFFFF_FFFFu32;
        for &b in data {
            crc ^= b as u32;
            for _ in 0..8 {
                if (crc & 1) != 0 {
                    crc = 0xEDB8_8320 ^ (crc >> 1);
                } else {
                    crc >>= 1;
                }
            }
        }
        !crc
    }

    for len in [0usize, 1, 3, 7, 8, 9, 15, 16, 63, 64, 1024, 16387] {
        let buf: Vec<u8> = (0..len).map(|i| ((i * 31 + 7) & 0xFF) as u8).collect();
        assert_eq!(crc32_ieee(&buf), ref_crc32(&buf), "mismatch at len={len}");
    }
}

#[test]
fn integration_live_epoch_propagation_and_alarm_cooldown() {
    let tmp = env::temp_dir().join(format!("merlin_int_epoch_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    let cfg = MerlinConfig {
        run_id: "int_epoch".into(),
        snapshot_dir: tmp.join("snaps"),
        sqlite_path: tmp.join("exp.db"),
        durability: DurabilityMode::Batch,
        observer: AsyncObserverConfig {
            alarm_cooldown_steps: 25,
            ..AsyncObserverConfig::default()
        },
        bandit: BanditConfig::default(),
        fencing: FencingConfig::default(),
        oob_guard: OobGuardConfig::default(),
        sigma_min_domain: 0.10,
        iqr_warmup: 0.05,
        symptom_active_threshold: 0.4,
    };

    let mut orch = MerlinOrchestrator::start(cfg).unwrap();
    // Advance fencing epoch from 1 -> 2 before any alarm fires
    let _ = orch.on_barrier_timeout();
    assert_eq!(orch.local_epoch(), 2);

    // Feed 60 stable warm-up steps + 30 strong spike steps
    for step in 1..=90u64 {
        let mut f = MetricFrame {
            step,
            timestamp_us: step * 10,
            step_latency_us: 10.0,
            values: [0.0; MetricKind::COUNT],
        };
        let loss = if step <= 60 {
            1.0 + if step % 2 == 0 { 0.02 } else { -0.02 }
        } else {
            5.0
        };
        f.set(MetricKind::TrainLoss, loss);
        orch.emit_metrics(f);
    }

    thread::sleep(Duration::from_millis(40));
    let plans = orch.drain_recent_plans();
    assert!(!plans.is_empty(), "Expected at least one intervention plan");
    // Must carry live barrier_epoch == 2 (not hardcoded 1) and an active intervention
    for p in &plans {
        assert_eq!(p.barrier_epoch, 2);
        assert_ne!(p.recommended_action, Action::ControlBaseline);
    }
    let stats = orch.shutdown();
    assert!(
        stats.alarms_suppressed_by_cooldown > 0,
        "Alarm cooldown must suppress consecutive duplicate alarms"
    );
    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn integration_sqlite_wal_auto_flush_and_select_count() {
    let db = env::temp_dir().join(format!("merlin_int_autoflush_{}.db", std::process::id()));
    let _ = fs::remove_file(&db);
    let store = ExperienceStore::open(&db, DurabilityMode::Batch).unwrap();
    let handle = store.handle();

    for i in 0..5u64 {
        handle
            .record(ExperienceRow {
                run_id: "auto".into(),
                step: i,
                context_key: "p0_m01".into(),
                action: "TightenGradClip".into(),
                reward: 0.5,
                status: "COMPLETED".into(),
            })
            .unwrap();
    }

    // Wait > 250ms auto-flush interval without calling flush()
    thread::sleep(Duration::from_millis(320));
    assert_eq!(handle.rows_written(), 5);
    assert_eq!(handle.row_count().unwrap(), 5);
    assert_eq!(handle.sqlite_busy_count(), 0);

    store.shutdown();
    let _ = fs::remove_file(&db);
    let _ = fs::remove_file(format!("{}-wal", db.display()));
    let _ = fs::remove_file(format!("{}-shm", db.display()));
}

#[test]
fn integration_beta_sweep_confirms_ducb_regime_advantage() {
    let pts = run_beta_sensitivity_sweep(&[0.25, 0.35, 0.70], 15);
    assert_eq!(pts.len(), 3);
    // At calibrated beta=0.25, D-UCB should clearly outperform standard UCB1 after regime shift
    assert!(
        pts[0].ducb_regret_mean < pts[0].ucb1_regret_mean,
        "Expected D-UCB to beat UCB1 at beta=0.25: {:?}",
        pts[0]
    );
}
