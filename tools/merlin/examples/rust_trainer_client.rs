//! Pure-Rust out-of-process UDS trainer client example for Merlin v2.4.

use std::env;
use std::time::Duration;

use merlin::daemon::MerlinClient;
use merlin::metrics::{MetricFrame, MetricKind};

fn main() {
    let sock = env::args()
        .nth(1)
        .unwrap_or_else(|| "/tmp/merlin.sock".to_string());
    let mut client = MerlinClient::connect(&sock, Duration::from_millis(250))
        .expect("failed to connect to Merlin daemon socket");
    for step in 1..=20u64 {
        let mut frame = MetricFrame {
            step,
            timestamp_us: step * 1000,
            step_latency_us: 120.0,
            values: [0.0; MetricKind::COUNT],
        };
        frame.set(MetricKind::TrainLoss, 1.0 - (step as f32) * 0.02);
        frame.set(MetricKind::ValLoss, 1.05 - (step as f32) * 0.015);
        client.send_telemetry(frame).expect("telemetry send failed");
    }
    println!("Sent 20 telemetry frames to {sock}");
}
