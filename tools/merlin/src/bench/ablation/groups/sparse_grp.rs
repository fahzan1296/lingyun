use crate::bench::ablation::NUM_SEEDS;
use std::fs;
use std::thread;
use std::time::Duration;

use crate::DeterministicRng;
use crate::bandit::BanditConfig;
use crate::bench::ablation::report::SeedAuditRow;
use crate::bench::ablation::sparse::{build_sparse_problem, eval_tinynnue_anchor};
use crate::daemon::{MerlinClient, MerlinDaemon};
use crate::fencing::FencingConfig;
use crate::ipc::WireMessage;
use crate::metrics::{MetricFrame, MetricKind};
use crate::oob_guard::OobGuardConfig;
use crate::orchestrator::MerlinConfig;
use crate::ring_buffer::AsyncObserverConfig;
use crate::safety_gate::{IntegrityTier, SnapshotSafetyGate};
use crate::sim::TinyNnue;
use crate::store::DurabilityMode;

pub(crate) fn make_daemon_cfg(base: &std::path::Path, run_id: &str) -> MerlinConfig {
    MerlinConfig {
        run_id: run_id.into(),
        snapshot_dir: base.join("snaps"),
        sqlite_path: base.join("exp.db"),
        durability: DurabilityMode::Batch,
        observer: AsyncObserverConfig {
            ring_capacity: 16384,
            batch_size: 256,
            poll_interval: Duration::from_micros(200),
            alarm_cooldown_steps: 30,
            ..AsyncObserverConfig::default()
        },
        bandit: BanditConfig::default(),
        fencing: FencingConfig::default(),
        oob_guard: OobGuardConfig::default(),
        sigma_min_domain: 0.10,
        iqr_warmup: 0.04,
        symptom_active_threshold: 0.4,
    }
}

#[derive(Clone, Copy)]
pub(crate) enum SparseGroupKind {
    Normal,
    Divergence,
    Collapse,
}

pub(crate) fn run_sparse_group(
    tmp: &std::path::Path,
    group_name: &'static str,
    kind: SparseGroupKind,
    seed_offset: u64,
) -> Vec<SeedAuditRow> {
    let mut rows = Vec::with_capacity(NUM_SEEDS);
    let total_steps = 1_500u64;

    for i in 0..NUM_SEEDS {
        let seed = seed_offset + (i as u64) * 37;
        let (teacher, mut independent_anchor) = build_sparse_problem(seed);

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

        let mut net_base = TinyNnue::new(seed, 0.015);
        let mut net_merlin = net_base.clone();
        let mut rng_base = DeterministicRng::new(seed + 1);
        let mut rng_merlin = DeterministicRng::new(seed + 1);

        // Identical 100-step pre-stabilization
        for _ in 0..100 {
            net_base.train_step(&teacher, &mut rng_base, 0.04, 0.0);
            net_merlin.train_step(&teacher, &mut rng_merlin, 0.04, 0.0);
        }

        let mut base_collapse = false;
        let mut merlin_collapse = false;
        let mut restores = 0usize;

        for step in 1..=total_steps {
            if step == 400 || step == 550 {
                let w = net_merlin.serialize_weights();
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

            match kind {
                SparseGroupKind::Normal => {}
                SparseGroupKind::Divergence if step == 600 => {
                    net_base.lr = 2.0;
                    net_base.grad_clip = 100.0;
                    net_merlin.lr = 2.0;
                    net_merlin.grad_clip = 100.0;
                }
                SparseGroupKind::Collapse if step == 650 => {
                    base_collapse = true;
                    merlin_collapse = true;
                }
                _ => {}
            }

            let _ = net_base.train_step(
                &teacher,
                &mut rng_base,
                0.04,
                if base_collapse { 4.5 } else { 0.0 },
            );
            let tel_m = net_merlin.train_step(
                &teacher,
                &mut rng_merlin,
                0.04,
                if merlin_collapse { 4.5 } else { 0.0 },
            );

            // Only online training telemetry is sent to Merlin (NEVER the 512 held-out anchor!)
            let mut frame = MetricFrame {
                step,
                timestamp_us: step * 10,
                step_latency_us: 9.8,
                values: [0.0; MetricKind::COUNT],
            };
            frame.set(MetricKind::GradNorm, tel_m.grad_norm);
            frame.set(MetricKind::ClipHitRate, tel_m.clip_hit);
            frame.set(MetricKind::TrainLoss, tel_m.train_loss);
            frame.set(MetricKind::ValLoss, tel_m.val_loss);
            frame.set(MetricKind::DeadReluPct, tel_m.dead_relu_pct);
            frame.set(MetricKind::SatInt8Pct, tel_m.sat_int8_pct);
            frame.set(MetricKind::QuantGap, tel_m.quant_gap);
            client.send_telemetry(frame).unwrap();

            if step % 32 == 0 {
                client.flush_telemetry().unwrap();
            }

            if step % 50 == 0 || step == 620 || step == 670 {
                client.flush_telemetry().unwrap();
                thread::sleep(Duration::from_millis(2));
                if let Ok(WireMessage::RestoreCommand { .. }) = client.request_barrier(1, step) {
                    if restores == 0 {
                        if let Ok(Some(res)) = snap_gate.load_latest_valid() {
                            let _ = net_merlin.restore_weights(&res.payload);
                        }
                        net_merlin.lr = 0.012;
                        net_merlin.grad_clip = 1.5;
                        merlin_collapse = false;
                        restores += 1;
                    }
                }
            }
        }

        client.flush_telemetry().unwrap();
        drop(client);
        let _ = daemon.shutdown();

        // Unlock independent 512-sample anchor strictly AFTER training & daemon shutdown
        independent_anchor.unlock_post_training();
        let anchor_slice = independent_anchor.samples();
        let eval_b = eval_tinynnue_anchor(&net_base, anchor_slice);
        let eval_m = eval_tinynnue_anchor(&net_merlin, anchor_slice);

        rows.push(SeedAuditRow {
            group: group_name,
            model: "TinyNNUE_128x32x1_Sparse_LR0.015",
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
