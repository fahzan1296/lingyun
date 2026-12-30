//! Top-level Merlin v2.4 Sidecar Orchestrator integrating all subsystems.
//!
//! Bug fixes & improvements in this revision:
//! - Live `Arc<AtomicU64>` fencing epoch synchronized between `FencingManager` and the
//!   background `AsyncBatchedObserver`, eliminating stale hardcoded `barrier_epoch: 1`.
//! - Uses `Action::INTERVENTIONS` (5 active control-plane interventions) so anomalies always
//!   receive an actionable recommendation paired against `Action::ControlBaseline`.
//! - Unified `MerlinResult<T>` error handling across all lifecycle methods.

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use crate::bandit::{
    Action, BanditConfig, ContextKey, EpisodeOutcome, MadScaleGuard, TimeDiscountedUcb,
};
use crate::detector::{MultiMetricDetector, MultiMetricReport};
use crate::error::MerlinResult;
use crate::fencing::{
    BarrierTimeoutOutcome, CommandDisposition, FencedCommand, FencingConfig, FencingManager,
};
use crate::metrics::MetricFrame;
use crate::oob_guard::{OobDecision, OobGuardConfig, OutOfBandGuard, SystemTelemetry};
use crate::ring_buffer::{AsyncBatchedObserver, AsyncObserverConfig, ObserverStats};
use crate::safety_gate::{IntegrityTier, RestoreResult, SnapshotSafetyGate};
use crate::store::{DurabilityMode, ExperienceRow, ExperienceStore, ExperienceStoreHandle};
use crate::worker::MicroBranchCoordinator;

/// Full configuration bundle for a Merlin v2.4 sidecar instance.
#[derive(Debug, Clone)]
pub struct MerlinConfig {
    pub run_id: String,
    pub snapshot_dir: PathBuf,
    pub sqlite_path: PathBuf,
    pub durability: DurabilityMode,
    pub observer: AsyncObserverConfig,
    pub bandit: BanditConfig,
    pub fencing: FencingConfig,
    pub oob_guard: OobGuardConfig,
    /// Mandatory domain floor `sigma_min_domain` (e.g., `c0 * delta_elo = 0.10`).
    pub sigma_min_domain: f64,
    pub iqr_warmup: f64,
    /// Symptom activation threshold for context bitmask discretization.
    pub symptom_active_threshold: f64,
}

/// Action recommendation produced by Merlin when an early symptom is detected.
#[derive(Debug, Clone)]
pub struct InterventionPlan {
    pub step: u64,
    pub barrier_epoch: u64,
    pub context: ContextKey,
    pub recommended_action: Action,
}

/// Top-level Merlin v2.4 autonomous training orchestrator.
pub struct MerlinOrchestrator {
    pub run_id: String,
    observer: Option<AsyncBatchedObserver>,
    policy: Arc<Mutex<TimeDiscountedUcb>>,
    mad_guard: Arc<Mutex<MadScaleGuard>>,
    safety_gate: SnapshotSafetyGate,
    fencing: FencingManager,
    live_epoch: Arc<AtomicU64>,
    oob_guard: OutOfBandGuard,
    workers: MicroBranchCoordinator,
    store: Option<ExperienceStore>,
    store_handle: ExperienceStoreHandle,
    recent_plans: Arc<Mutex<Vec<InterventionPlan>>>,
    shadow_mode: bool,
}

impl MerlinOrchestrator {
    pub fn start(cfg: MerlinConfig) -> MerlinResult<Self> {
        let policy = TimeDiscountedUcb::new(cfg.bandit, Action::INTERVENTIONS.to_vec())?;
        let mad_guard = MadScaleGuard::new(cfg.sigma_min_domain, cfg.iqr_warmup, 32);
        let safety_gate = SnapshotSafetyGate::new(&cfg.snapshot_dir, 4)?;
        let fencing = FencingManager::new(cfg.fencing);
        let live_epoch = Arc::new(AtomicU64::new(fencing.local_epoch()));
        let oob_guard = OutOfBandGuard::new(cfg.oob_guard);
        let workers = MicroBranchCoordinator::new(&cfg.run_id)?;
        let store = ExperienceStore::open(&cfg.sqlite_path, cfg.durability)?;
        let store_handle = store.handle();

        let policy_arc = Arc::new(Mutex::new(policy));
        let mad_arc = Arc::new(Mutex::new(mad_guard));
        let plans_arc = Arc::new(Mutex::new(Vec::new()));

        let policy_cb = Arc::clone(&policy_arc);
        let plans_cb = Arc::clone(&plans_arc);
        let epoch_cb = Arc::clone(&live_epoch);
        let store_cb = store_handle.clone();
        let run_id_cb = cfg.run_id.clone();
        let active_thresh = cfg.symptom_active_threshold;

        let shadow_mode = cfg.observer.shadow_mode;
        let detector =
            MultiMetricDetector::new_with_threshold_override(cfg.observer.threshold_h_override);
        let observer = AsyncBatchedObserver::spawn(
            cfg.observer,
            detector,
            move |report: &MultiMetricReport| {
                let ctx = ContextKey::from_symptoms(&report.symptoms, active_thresh);
                let action = {
                    let mut p = policy_cb.lock().unwrap();
                    p.select_action(ctx, report.step)
                };
                let current_epoch = epoch_cb.load(Ordering::Acquire);
                {
                    let mut plans = plans_cb.lock().unwrap();
                    plans.push(InterventionPlan {
                        step: report.step,
                        barrier_epoch: current_epoch,
                        context: ctx,
                        recommended_action: action,
                    });
                }
                let _ = store_cb.record(ExperienceRow {
                    run_id: run_id_cb.clone(),
                    step: report.step,
                    context_key: format!("p{}_m{:02x}", ctx.primary, ctx.active_mask),
                    action: format!("{action:?}"),
                    reward: 0.0,
                    status: if shadow_mode {
                        "SHADOW_PROPOSED"
                    } else {
                        "PROPOSED"
                    }
                    .to_string(),
                });
            },
        )?;

        Ok(Self {
            run_id: cfg.run_id,
            observer: Some(observer),
            policy: policy_arc,
            mad_guard: mad_arc,
            safety_gate,
            fencing,
            live_epoch,
            oob_guard,
            workers,
            store: Some(store),
            store_handle,
            recent_plans: plans_arc,
            shadow_mode,
        })
    }

    /// Non-blocking hot-path telemetry submission (sub-microsecond).
    #[inline]
    pub fn emit_metrics(&self, frame: MetricFrame) -> bool {
        self.observer
            .as_ref()
            .is_some_and(|obs| obs.push_nonblocking(frame))
    }

    /// Returns the current live monotonic `barrier_epoch`.
    #[inline]
    pub fn local_epoch(&self) -> u64 {
        self.fencing.local_epoch()
    }

    /// Evaluates Out-of-Band physical system telemetry.
    pub fn check_oob(&mut self, telemetry: &SystemTelemetry) -> OobDecision {
        self.oob_guard.evaluate(telemetry)
    }

    /// Attempts operator-confirmed recovery from `HALTED_OOB`.
    pub fn operator_resume_oob(
        &mut self,
        current_mem_ratio: f64,
        operator_confirmed: bool,
    ) -> MerlinResult<()> {
        self.oob_guard
            .try_operator_resume(current_mem_ratio, operator_confirmed)
    }

    /// Saves a verified snapshot via the Dual-Tier Safety Gate.
    pub fn save_snapshot(
        &mut self,
        slot_name: &str,
        step: u64,
        payload: &[u8],
        tier: IntegrityTier,
    ) -> MerlinResult<()> {
        let epoch = self.fencing.local_epoch();
        self.safety_gate
            .save_snapshot(slot_name, step, epoch, payload, tier)?;
        Ok(())
    }

    /// Loads the latest valid snapshot, automatically falling back if corrupted.
    pub fn restore_latest_valid(&self) -> MerlinResult<Option<RestoreResult>> {
        Ok(self.safety_gate.load_latest_valid()?)
    }

    /// Handles a barrier timeout on the trainer fencing manager and updates `live_epoch`.
    pub fn on_barrier_timeout(&mut self) -> BarrierTimeoutOutcome {
        let out = self.fencing.on_barrier_timeout();
        self.live_epoch
            .store(self.fencing.local_epoch(), Ordering::Release);
        out
    }

    /// Handles a fenced sidecar command (`Ack` or `Restore`) and keeps `live_epoch` in sync.
    pub fn handle_fenced_command(&mut self, cmd: FencedCommand) -> CommandDisposition {
        let disp = self.fencing.handle_command(cmd);
        self.live_epoch
            .store(self.fencing.local_epoch(), Ordering::Release);
        disp
    }

    /// Records the outcome of a Micro-Branching evaluation episode into the D-UCB policy & SQLite WAL.
    pub fn record_episode_outcome(
        &mut self,
        step: u64,
        ctx: ContextKey,
        action: Action,
        outcome: EpisodeOutcome,
    ) -> Option<f64> {
        let applied = {
            let mut p = self.policy.lock().unwrap();
            let mut mad = self.mad_guard.lock().unwrap();
            p.update_from_episode(ctx, action, outcome, &mut mad, step)
        };
        let status = match outcome {
            EpisodeOutcome::Completed { .. } => "COMPLETED",
            EpisodeOutcome::CandidateTimeout { .. } => "CANDIDATE_TIMEOUT",
            EpisodeOutcome::HostStallIgnored => "HOST_STALL_IGNORED",
        };
        let _ = self.store_handle.record(ExperienceRow {
            run_id: self.run_id.clone(),
            step,
            context_key: format!("p{}_m{:02x}", ctx.primary, ctx.active_mask),
            action: format!("{action:?}"),
            reward: applied.unwrap_or(0.0),
            status: status.to_string(),
        });
        applied
    }

    pub fn worker_coordinator(&self) -> &MicroBranchCoordinator {
        &self.workers
    }

    pub fn store_handle(&self) -> ExperienceStoreHandle {
        self.store_handle.clone()
    }

    #[inline]
    pub fn is_shadow_mode(&self) -> bool {
        self.shadow_mode
    }

    pub fn last_processed_step_handle(&self) -> Option<Arc<AtomicU64>> {
        self.observer
            .as_ref()
            .map(|o| o.last_processed_step_handle())
    }

    pub fn drain_recent_plans(&self) -> Vec<InterventionPlan> {
        let mut plans = self.recent_plans.lock().unwrap();
        std::mem::take(&mut *plans)
    }

    /// Cleanly drains the async ring buffer and closes the SQLite Single-Writer thread.
    pub fn shutdown(mut self) -> ObserverStats {
        let stats = if let Some(obs) = self.observer.take() {
            obs.shutdown()
        } else {
            ObserverStats::default()
        };
        let _ = self.store_handle.flush();
        if let Some(store) = self.store.take() {
            store.shutdown();
        }
        stats
    }
}
