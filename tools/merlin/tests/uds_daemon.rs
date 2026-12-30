//! End-to-end integration tests for the real Unix Domain Socket `MerlinDaemon` + `MerlinClient`.

use std::env;
use std::fs;
use std::thread;
use std::time::{Duration, Instant};

use merlin::bandit::BanditConfig;
use merlin::daemon::{MerlinClient, MerlinDaemon};
use merlin::fencing::FencingConfig;
use merlin::ipc::WireMessage;
use merlin::metrics::{MetricFrame, MetricKind};
use merlin::oob_guard::OobGuardConfig;
use merlin::orchestrator::MerlinConfig;
use merlin::ring_buffer::AsyncObserverConfig;
use merlin::store::DurabilityMode;

#[test]
fn uds_daemon_end_to_end_telemetry_barrier_and_restore() {
    let tmp = env::temp_dir().join(format!("merlin_uds_test_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();
    let sock_path = tmp.join("merlin.sock");

    let cfg = MerlinConfig {
        run_id: "uds_e2e".into(),
        snapshot_dir: tmp.join("snaps"),
        sqlite_path: tmp.join("exp.db"),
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
    };

    let daemon = MerlinDaemon::start(&sock_path, cfg).unwrap();
    let mut client = MerlinClient::connect(&sock_path, Duration::from_secs(2)).unwrap();

    let t0 = Instant::now();
    let mut epoch = 1u64;
    let mut ack_count = 0usize;
    let mut restore_received = false;

    for step in 1..=600u64 {
        let mut f = MetricFrame {
            step,
            timestamp_us: step * 11,
            step_latency_us: 10.0,
            values: [0.0; MetricKind::COUNT],
        };
        let loss = if (300..=350).contains(&step) && !restore_received {
            1.0 + 0.08 * ((step - 299) as f32)
        } else {
            1.0 + if step % 2 == 0 { 0.015 } else { -0.015 }
        };
        f.set(MetricKind::TrainLoss, loss);
        f.set(MetricKind::GradNorm, 1.0);
        client.send_telemetry(f).unwrap();

        if step % 32 == 0 {
            client.flush_telemetry().unwrap();
        }
        if step == 150 || step == 330 || step == 500 {
            client.flush_telemetry().unwrap();
            thread::sleep(Duration::from_millis(15));
            match client.request_barrier(epoch, step).unwrap() {
                WireMessage::BarrierAck { epoch: ack_ep } => {
                    assert_eq!(ack_ep, epoch);
                    ack_count += 1;
                }
                WireMessage::RestoreCommand {
                    epoch: cmd_ep,
                    snapshot_step,
                    action_id,
                } => {
                    assert!(
                        (1..=5).contains(&action_id),
                        "Expected valid D-UCB intervention action_id, got {action_id}"
                    );
                    assert_eq!(cmd_ep, epoch);
                    assert!(snapshot_step <= step);
                    restore_received = true;
                }
                other => panic!("Unexpected barrier reply: {other:?}"),
            }
        }
    }
    client.flush_telemetry().unwrap();
    let _elapsed = t0.elapsed();

    // Test BarrierAbort -> advances daemon epoch
    client.send_barrier_abort(epoch).unwrap();
    epoch += 1;
    thread::sleep(Duration::from_millis(15));
    let ack = client.request_barrier(epoch, 600).unwrap();
    assert!(matches!(ack, WireMessage::BarrierAck { epoch: 2 }));

    drop(client);
    let stats = daemon.shutdown();

    assert_eq!(stats.telemetry_received, 600);
    assert_eq!(stats.observer_frames_processed, 600);
    assert_eq!(stats.observer_frames_dropped, 0);
    assert!(ack_count >= 1);
    assert!(
        restore_received,
        "Expected RestoreCommand after step-300 divergence"
    );
    assert_eq!(stats.barrier_aborts_received, 1);
    assert_eq!(stats.sqlite_busy_count, 0);
    assert!(
        !sock_path.exists(),
        "Socket file must be cleaned up on shutdown"
    );

    let _ = fs::remove_dir_all(&tmp);
}
