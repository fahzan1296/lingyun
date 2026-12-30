use crate::bench::ablation::NUM_SEEDS;
use std::fs;
use std::thread;
use std::time::Duration;

use super::sparse_grp::make_daemon_cfg;
use crate::DeterministicRng;
use crate::bench::ablation::dense::{DenseMlp3, build_dense_problem, eval_dense_anchor};
use crate::bench::ablation::report::SeedAuditRow;
use crate::daemon::{MerlinClient, MerlinDaemon};
use crate::ipc::WireMessage;
use crate::metrics::{MetricFrame, MetricKind};
use crate::safety_gate::{IntegrityTier, SnapshotSafetyGate};

pub(crate) fn run_dense_generalization_group(
    tmp: &std::path::Path,
    group_name: &'static str,
    inject_outlier_burst: bool,
    seed_offset: u64,
) -> Vec<SeedAuditRow> {
    let mut rows = Vec::with_capacity(NUM_SEEDS);
    let total_steps = 1_000u64;

    for i in 0..NUM_SEEDS {
        let seed = seed_offset + (i as u64) * 41;
        let (teacher, mut independent_anchor) = build_dense_problem(seed);

        let seed_dir = tmp.join(format!("{group_name}_s{i}"));
        fs::create_dir_all(&seed_dir).unwrap();
        let sock = seed_dir.join("merlin.sock");
        let daemon = MerlinDaemon::start(
            &sock,
            make_daemon_cfg(&seed_dir, &format!("{group_name}_{i}")),
        )
        .unwrap();
        let mut client = MerlinClient::connect(&sock, Duration::from_secs(2)).unwrap();
        let mut snap_gate = SnapshotSafetyGate::new(seed_dir.join("snaps_tr"), 4).unwrap();

        let mut net_base = DenseMlp3::new(seed, 0.008);
        let mut net_merlin = net_base.clone();
        let mut rng_base = DeterministicRng::new(seed + 11);
        let mut rng_merlin = DeterministicRng::new(seed + 11);

        for _ in 0..80 {
            net_base.train_step(&teacher, &mut rng_base, false);
            net_merlin.train_step(&teacher, &mut rng_merlin, false);
        }

        let mut restores = 0usize;
        let mut merlin_filtered_outliers = false;

        for step in 1..=total_steps {
            if step == 350 || step == 500 {
                let w = net_merlin.serialize();
                snap_gate
                    .save_snapshot(
                        format!("snap_{step}"),
                        step,
                        1,
                        &w,
                        IntegrityTier::DiskSha256,
                    )
                    .unwrap();
            }

            let burst_now = inject_outlier_burst && (550..=650).contains(&step);
            let _ = net_base.train_step(&teacher, &mut rng_base, burst_now);
            // If Merlin intervened (CurriculumRewind/TightenGradClip), outlier batches are filtered
            let (loss_m, gnorm_m, clip_m, dead_m, qgap_m) = net_merlin.train_step(
                &teacher,
                &mut rng_merlin,
                burst_now && !merlin_filtered_outliers,
            );

            let mut frame = MetricFrame {
                step,
                timestamp_us: step * 15,
                step_latency_us: 15.0,
                values: [0.0; MetricKind::COUNT],
            };
            frame.set(MetricKind::GradNorm, gnorm_m);
            frame.set(MetricKind::ClipHitRate, clip_m);
            frame.set(MetricKind::TrainLoss, loss_m);
            frame.set(MetricKind::ValLoss, loss_m * 1.03);
            frame.set(MetricKind::DeadReluPct, dead_m);
            frame.set(MetricKind::SatInt8Pct, 0.01);
            frame.set(MetricKind::QuantGap, qgap_m);
            client.send_telemetry(frame).unwrap();

            if step % 32 == 0 {
                client.flush_telemetry().unwrap();
            }

            if step % 50 == 0 || step == 565 {
                client.flush_telemetry().unwrap();
                thread::sleep(Duration::from_millis(2));
                if let Ok(WireMessage::RestoreCommand { .. }) = client.request_barrier(1, step) {
                    if restores == 0 {
                        if let Ok(Some(res)) = snap_gate.load_latest_valid() {
                            let _ = net_merlin.restore(&res.payload);
                        }
                        net_merlin.grad_clip = 1.0;
                        merlin_filtered_outliers = true;
                        restores += 1;
                    }
                }
            }
        }

        client.flush_telemetry().unwrap();
        drop(client);
        let _ = daemon.shutdown();

        independent_anchor.unlock_post_training();
        let anchor_slice = independent_anchor.samples();
        let eval_b = eval_dense_anchor(&net_base, anchor_slice);
        let eval_m = eval_dense_anchor(&net_merlin, anchor_slice);

        rows.push(SeedAuditRow {
            group: group_name,
            model: "DenseMLP_64x48x16x1_Sine_LR0.008",
            seed,
            base_fp32: eval_b.fp32_mse,
            merlin_fp32: eval_m.fp32_mse,
            paired_diff_fp32: eval_m.fp32_mse - eval_b.fp32_mse,
            base_int8: eval_b.int8_mse,
            merlin_int8: eval_m.int8_mse,
            merlin_qgap: eval_m.quant_gap,
            restores,
            anchor_illegal_reads: independent_anchor.illegal_accesses,
        });
    }
    rows
}
