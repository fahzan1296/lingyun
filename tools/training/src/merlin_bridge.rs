//! Merlin v2.4 orchestrator bridge for Lingyun training.

use std::path::Path;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use lingyun_training_core::network::model::SplitMix64;
use lingyun_training_core::network::{
    EpochTelemetry, InstrumentedConfig, Network, deserialize_network, recalibrate_qat,
};
use merlin::bandit::{Action, BanditConfig, EpisodeOutcome};
use merlin::fencing::FencingConfig;
use merlin::metrics::{MetricFrame, MetricKind};
use merlin::oob_guard::OobGuardConfig;
use merlin::orchestrator::{InterventionPlan, MerlinConfig, MerlinOrchestrator};
use merlin::ring_buffer::AsyncObserverConfig;
use merlin::store::DurabilityMode;

use crate::scheduler::CosineWarmupSchedule;

pub fn start_merlin(output_dir: &Path, shadow: bool) -> Option<MerlinOrchestrator> {
    let merlin_dir = output_dir.join("merlin");
    let snap_dir = merlin_dir.join("snapshots");
    let sqlite_path = merlin_dir.join("experience.db");
    let jsonl_path = merlin_dir.join("telemetry.jsonl");
    let _ = std::fs::create_dir_all(&snap_dir);

    let cfg = MerlinConfig {
        run_id: format!("lingyun_train_{}", std::process::id()),
        snapshot_dir: snap_dir,
        sqlite_path,
        durability: DurabilityMode::Batch,
        observer: AsyncObserverConfig {
            ring_capacity: 1024,
            batch_size: 16,
            poll_interval: Duration::from_millis(5),
            snapshot_interval: Duration::from_secs(30),
            alarm_cooldown_steps: 2,
            jsonl_path: Some(jsonl_path),
            jsonl_max_bytes: 2 * 1024 * 1024,
            jsonl_max_backups: 1,
            jsonl_sample_every: 1,
            shadow_mode: shadow,
            threshold_h_override: None,
        },
        bandit: BanditConfig::default(),
        fencing: FencingConfig::default(),
        oob_guard: OobGuardConfig::default(),
        sigma_min_domain: 0.05,
        iqr_warmup: 0.02,
        symptom_active_threshold: 0.5,
    };

    match MerlinOrchestrator::start(cfg) {
        Ok(orch) => Some(orch),
        Err(e) => {
            eprintln!("[merlin] warning: failed to start ({e}); continuing without Merlin");
            None
        }
    }
}

fn now_us() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_micros() as u64
}

#[allow(clippy::too_many_arguments)]
pub fn step_merlin(
    orch: &mut MerlinOrchestrator,
    epoch: usize,
    step_us: f32,
    tele: &EpochTelemetry,
    holdout_loss: f32,
    pending_plan: &mut Option<(InterventionPlan, f32)>,
    net: &mut Network,
    dyn_cfg: &mut InstrumentedConfig,
    sched: &mut CosineWarmupSchedule,
    rng: &mut SplitMix64,
) {
    if let Some((plan, prev_hl)) = pending_plan.take() {
        let anchor_delta = (prev_hl - holdout_loss) as f64;
        orch.record_episode_outcome(
            epoch as u64,
            plan.context,
            plan.recommended_action,
            EpisodeOutcome::Completed { anchor_delta },
        );
    }

    let mut frame = MetricFrame {
        step: epoch as u64,
        timestamp_us: now_us(),
        step_latency_us: step_us,
        values: [0.0; MetricKind::COUNT],
    };
    frame.set(MetricKind::GradNorm, tele.avg_grad_norm);
    frame.set(MetricKind::ClipHitRate, tele.clip_hit_rate);
    frame.set(MetricKind::TrainLoss, tele.train_loss);
    frame.set(MetricKind::ValLoss, holdout_loss);
    frame.set(MetricKind::DeadReluPct, tele.dead_relu_pct);
    frame.set(MetricKind::SatInt8Pct, tele.sat_int8_pct);
    frame.set(MetricKind::QuantGap, tele.quant_gap);
    orch.emit_metrics(frame);

    std::thread::sleep(Duration::from_millis(6));
    if let Some(plan) = orch.drain_recent_plans().into_iter().last() {
        if !orch.is_shadow_mode() {
            apply_action(plan.recommended_action, net, dyn_cfg, sched, rng, orch);
        }
        *pending_plan = Some((plan, holdout_loss));
    }
}

fn apply_action(
    action: Action,
    net: &mut Network,
    dyn_cfg: &mut InstrumentedConfig,
    sched: &mut CosineWarmupSchedule,
    rng: &mut SplitMix64,
    orch: &MerlinOrchestrator,
) {
    match action {
        Action::ControlBaseline => {}
        Action::DecayLrHalf => {
            sched.apply_merlin_decay(0.5);
            dyn_cfg.learning_rate = (dyn_cfg.learning_rate * 0.5).max(1e-5);
            eprintln!(
                "[merlin] action=DecayLrHalf -> lr={:.6}",
                dyn_cfg.learning_rate
            );
        }
        Action::TightenGradClip => {
            dyn_cfg.max_grad_norm = (dyn_cfg.max_grad_norm * 0.7).max(0.5);
            eprintln!(
                "[merlin] action=TightenGradClip -> clip={:.3}",
                dyn_cfg.max_grad_norm
            );
        }
        Action::CurriculumRewind => {
            dyn_cfg.curriculum_cp_cap = (dyn_cfg.curriculum_cp_cap - 250).max(600);
            eprintln!(
                "[merlin] action=CurriculumRewind -> cap={}",
                dyn_cfg.curriculum_cp_cap
            );
        }
        Action::QatRecalibrate => {
            recalibrate_qat(net);
            eprintln!("[merlin] action=QatRecalibrate -> clamped outlier weights");
        }
        Action::SnapshotRollback => {
            if let Ok(Some(restored)) = orch.restore_latest_valid()
                && let Some(loaded) = deserialize_network(&restored.payload)
            {
                *net = loaded;
                sched.apply_merlin_decay(0.7);
                dyn_cfg.learning_rate = (dyn_cfg.learning_rate * 0.7).max(1e-5);
                let _ = rng.next();
                eprintln!(
                    "[merlin] action=SnapshotRollback -> slot={}",
                    restored.slot_name
                );
            }
        }
    }
}
