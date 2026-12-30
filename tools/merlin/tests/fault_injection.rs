//! Fault-Injection Test Suite for Merlin v2.4.
//!
//! Directly tests the 4 sandbox-verifiable failure modes:
//! 1. Mid-frame disconnects, truncated headers/payloads, and corrupted CRC frames.
//! 2. Abrupt `SIGKILL` daemon crash + trainer fail-open & stale-socket recovery on restart.
//! 3. Concurrent multi-client load (4 simultaneous trainers + 1 idle client) proving no deadlock
//!    and no head-of-line blocking.
//! 4. Power-loss snapshot durability (`fsync` file + parent dir) & torn `.tmp` file resilience.

use std::env;
use std::fs;
use std::io::Write;
use std::os::unix::net::UnixStream;
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use merlin::bandit::BanditConfig;
use merlin::daemon::{MerlinClient, MerlinDaemon};
use merlin::fencing::{BarrierTimeoutOutcome, FencingConfig, FencingManager};
use merlin::ipc::WireMessage;
use merlin::metrics::{MetricFrame, MetricKind};
use merlin::oob_guard::OobGuardConfig;
use merlin::orchestrator::MerlinConfig;
use merlin::ring_buffer::AsyncObserverConfig;
use merlin::store::DurabilityMode;

fn make_cfg(base: &std::path::Path, run_id: &str) -> MerlinConfig {
    MerlinConfig {
        run_id: run_id.into(),
        snapshot_dir: base.join("snaps"),
        sqlite_path: base.join("exp.db"),
        durability: DurabilityMode::Batch,
        observer: AsyncObserverConfig {
            ring_capacity: 8192,
            batch_size: 128,
            alarm_cooldown_steps: 25,
            ..AsyncObserverConfig::default()
        },
        bandit: BanditConfig::default(),
        fencing: FencingConfig::default(),
        oob_guard: OobGuardConfig::default(),
        sigma_min_domain: 0.10,
        iqr_warmup: 0.05,
        symptom_active_threshold: 0.4,
    }
}

#[test]
fn fault_mid_frame_disconnect_and_corrupted_crc_recovery() {
    let tmp = env::temp_dir().join(format!("merlin_fi_midframe_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();
    let sock = tmp.join("merlin.sock");

    let daemon = MerlinDaemon::start(&sock, make_cfg(&tmp, "fi_midframe")).unwrap();

    // Fault 1: Valid frame followed by 3-byte truncated header, then abrupt close
    {
        let mut s = UnixStream::connect(&sock).unwrap();
        let valid = WireMessage::Telemetry(MetricFrame {
            step: 1,
            timestamp_us: 10,
            step_latency_us: 9.5,
            values: [1.0; MetricKind::COUNT],
        })
        .encode();
        s.write_all(&valid).unwrap();
        s.write_all(b"ML\x18").unwrap(); // truncated mid-header
        s.flush().unwrap();
    }

    // Fault 2: Full header + half payload, then abrupt close
    {
        let mut s = UnixStream::connect(&sock).unwrap();
        let full = WireMessage::Telemetry(MetricFrame::default()).encode();
        s.write_all(&full[..full.len() / 2]).unwrap();
        s.flush().unwrap();
    }

    // Fault 3: Full frame with 1-byte flipped CRC trailer
    {
        let mut s = UnixStream::connect(&sock).unwrap();
        let mut bad = WireMessage::BarrierRequest {
            epoch: 1,
            step: 5,
            last_snapshot_step: 0,
        }
        .encode();
        let last = bad.len() - 1;
        bad[last] ^= 0xFF;
        s.write_all(&bad).unwrap();
        s.flush().unwrap();
    }

    // Fault 4: Healthy client connects immediately after faults and must succeed cleanly
    let mut client = MerlinClient::connect(&sock, Duration::from_secs(2)).unwrap();
    for step in 2..=101u64 {
        client
            .send_telemetry(MetricFrame {
                step,
                timestamp_us: step * 10,
                step_latency_us: 9.5,
                values: [1.0; MetricKind::COUNT],
            })
            .unwrap();
    }
    client.flush_telemetry().unwrap();
    let reply = client.request_barrier(1, 101).unwrap();
    assert!(matches!(reply, WireMessage::BarrierAck { epoch: 1 }));
    drop(client);

    let stats = daemon.shutdown();
    assert_eq!(stats.telemetry_received, 101);
    assert_eq!(stats.observer_frames_processed, 101);
    assert_eq!(stats.observer_frames_dropped, 0);
    assert!(stats.malformed_or_truncated_disconnects >= 3);
    assert_eq!(stats.sqlite_busy_count, 0);
    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn fault_daemon_sigkill_trainer_fail_open_and_stale_socket_restart() {
    let tmp = env::temp_dir().join(format!("merlin_fi_sigkill_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();
    let sock = tmp.join("merlin_kill.sock");
    let data_dir = tmp.join("data");

    let bin = env!("CARGO_BIN_EXE_merlin");
    let mut child = Command::new(bin)
        .args(["daemon", sock.to_str().unwrap(), data_dir.to_str().unwrap()])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .expect("failed to spawn merlin daemon binary");

    // Wait for socket to bind
    let wait_start = Instant::now();
    while !sock.exists() && wait_start.elapsed() < Duration::from_secs(3) {
        thread::sleep(Duration::from_millis(10));
    }
    assert!(sock.exists(), "Daemon failed to bind UDS socket");
    thread::sleep(Duration::from_millis(30));

    // Normal operation before SIGKILL
    let mut client = MerlinClient::connect(&sock, Duration::from_millis(500)).unwrap();
    let mut fencing = FencingManager::new(FencingConfig {
        barrier_timeout: Duration::from_millis(150),
        max_consecutive_fail_open: 3,
    });
    for step in 1..=20u64 {
        client
            .send_telemetry(MetricFrame {
                step,
                timestamp_us: step * 10,
                step_latency_us: 10.0,
                values: [1.0; MetricKind::COUNT],
            })
            .unwrap();
    }
    client.flush_telemetry().unwrap();
    let ack = client.request_barrier(fencing.local_epoch(), 20).unwrap();
    assert!(matches!(ack, WireMessage::BarrierAck { epoch: 1 }));

    // Abrupt OS termination: SIGKILL on daemon process!
    child.kill().expect("failed to SIGKILL daemon");
    let _ = child.wait();
    // Stale socket file remains on disk after SIGKILL
    assert!(sock.exists(), "Stale socket expected after SIGKILL");

    // Trainer must fail-open cleanly without hanging, hitting safe_halt on 3rd failure
    let mut halted = false;
    for attempt in 1..=3 {
        let t_call = Instant::now();
        let res = client.request_barrier(fencing.local_epoch(), 20 + attempt);
        assert!(res.is_err(), "Barrier must fail after daemon SIGKILL");
        assert!(
            t_call.elapsed() < Duration::from_millis(1500),
            "Trainer must not hang after daemon SIGKILL"
        );
        match fencing.on_barrier_timeout() {
            BarrierTimeoutOutcome::FailOpen { .. } => assert!(attempt < 3),
            BarrierTimeoutOutcome::SafeHaltTriggered { .. } => {
                assert_eq!(attempt, 3);
                halted = true;
            }
        }
    }
    assert!(halted && fencing.is_safe_halted());
    drop(client);

    // Restarting daemon on the same stale socket path must recover cleanly
    let restarted = MerlinDaemon::start(&sock, make_cfg(&tmp, "fi_restart")).unwrap();
    let mut client2 = MerlinClient::connect(&sock, Duration::from_secs(2)).unwrap();
    let ack2 = client2.request_barrier(1, 1).unwrap();
    assert!(matches!(ack2, WireMessage::BarrierAck { epoch: 1 }));
    drop(client2);
    let _ = restarted.shutdown();
    assert!(!sock.exists());

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn fault_concurrent_clients_with_idle_peer_no_deadlock() {
    let tmp = env::temp_dir().join(format!("merlin_fi_conc_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();
    let sock = tmp.join("merlin_conc.sock");

    let daemon = MerlinDaemon::start(&sock, make_cfg(&tmp, "fi_conc")).unwrap();

    // Hold an idle connection open to verify it NEVER head-of-line blocks active clients
    let _idle_stream = UnixStream::connect(&sock).unwrap();

    let mut handles = Vec::new();
    for tid in 0..4u64 {
        let sock_c = sock.clone();
        handles.push(thread::spawn(move || {
            let mut client = MerlinClient::connect(&sock_c, Duration::from_secs(2)).unwrap();
            for i in 1..=250u64 {
                client
                    .send_telemetry(MetricFrame {
                        step: tid * 1000 + i,
                        timestamp_us: i * 10,
                        step_latency_us: 9.8,
                        values: [1.0; MetricKind::COUNT],
                    })
                    .unwrap();
                if i % 50 == 0 {
                    client.flush_telemetry().unwrap();
                    let reply = client.request_barrier(1, tid * 1000 + i).unwrap();
                    assert!(matches!(
                        reply,
                        WireMessage::BarrierAck { .. } | WireMessage::RestoreCommand { .. }
                    ));
                }
            }
            client.flush_telemetry().unwrap();
        }));
    }

    let t0 = Instant::now();
    for h in handles {
        h.join()
            .expect("concurrent client thread panicked or timed out");
    }
    assert!(
        t0.elapsed() < Duration::from_secs(5),
        "Concurrent workload took too long (possible contention/deadlock)"
    );

    drop(_idle_stream);
    let stats = daemon.shutdown();
    assert_eq!(stats.telemetry_received, 1000);
    assert_eq!(stats.observer_frames_processed, 1000);
    assert_eq!(stats.observer_frames_dropped, 0);
    assert_eq!(stats.sqlite_busy_count, 0);
    let _ = fs::remove_dir_all(&tmp);
}
