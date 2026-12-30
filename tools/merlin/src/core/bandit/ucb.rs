use super::mad::MadScaleGuard;
use super::types::{Action, ContextKey, EpisodeOutcome};
use crate::error::{MerlinError, MerlinResult};
use std::collections::HashMap;
pub const BETA_CALIBRATED_MIN: f64 = 0.20;
pub const BETA_CALIBRATED_MAX: f64 = 0.35;

#[derive(Debug, Clone, Copy)]
pub struct BanditConfig {
    /// Discount factor `gamma` per `tau_decay` steps (default: 0.97).
    pub gamma: f64,
    /// Minimum floor `gamma_min` for ultra-rare contexts (default: 0.10).
    pub gamma_min: f64,
    /// Training step decay constant `tau_decay` (default: 10_000.0).
    pub tau_decay: f64,
    /// Exploration coefficient `beta` (must be in `[0.20, 0.35]` unless `allow_uncalibrated_beta`).
    pub beta: f64,
    /// Empirical-Bayes smooth backoff prior strength `n0` (default: 5.0).
    pub backoff_n0: f64,
    /// Bypass the production calibration lock `[0.20, 0.35]` (for ablation sweeps only).
    pub allow_uncalibrated_beta: bool,
}

impl Default for BanditConfig {
    fn default() -> Self {
        Self {
            gamma: 0.97,
            gamma_min: 0.10,
            tau_decay: 10_000.0,
            beta: 0.30,
            backoff_n0: 5.0,
            allow_uncalibrated_beta: false,
        }
    }
}

#[derive(Debug, Clone)]
struct ContextStats {
    last_step: u64,
    counts: HashMap<Action, f64>,
    rewards: HashMap<Action, f64>,
}

impl ContextStats {
    fn new(step: u64) -> Self {
        Self {
            last_step: step,
            counts: HashMap::new(),
            rewards: HashMap::new(),
        }
    }

    fn apply_decay(&mut self, current_step: u64, gamma: f64, gamma_min: f64, tau_decay: f64) {
        if current_step <= self.last_step {
            return;
        }
        let dt = (current_step - self.last_step) as f64;
        let gamma_eff = gamma.powf(dt / tau_decay).max(gamma_min);
        for n in self.counts.values_mut() {
            *n *= gamma_eff;
        }
        for s in self.rewards.values_mut() {
            *s *= gamma_eff;
        }
        self.last_step = current_step;
    }

    fn total_count(&self) -> f64 {
        self.counts.values().sum()
    }

    fn mean_and_count(&self, action: Action) -> (f64, f64) {
        let n = self.counts.get(&action).copied().unwrap_or(0.0);
        let s = self.rewards.get(&action).copied().unwrap_or(0.0);
        if n > 1e-12 { (s / n, n) } else { (0.0, 0.0) }
    }
}

/// Time-Discounted Contextual UCB Policy with Empirical-Bayes Smooth Backoff.
#[derive(Debug, Clone)]
pub struct TimeDiscountedUcb {
    cfg: BanditConfig,
    actions: Vec<Action>,
    table: HashMap<ContextKey, ContextStats>,
}

impl TimeDiscountedUcb {
    pub fn new(cfg: BanditConfig, actions: Vec<Action>) -> MerlinResult<Self> {
        if !cfg.allow_uncalibrated_beta
            && !(BETA_CALIBRATED_MIN..=BETA_CALIBRATED_MAX).contains(&cfg.beta)
        {
            return Err(MerlinError::Config(format!(
                "beta={} is outside calibrated v2.4 range [{:.2}, {:.2}] (Section 7.1)",
                cfg.beta, BETA_CALIBRATED_MIN, BETA_CALIBRATED_MAX
            )));
        }
        if actions.is_empty() {
            return Err(MerlinError::Config(
                "bandit action set cannot be empty".to_string(),
            ));
        }
        Ok(Self {
            cfg,
            actions,
            table: HashMap::new(),
        })
    }

    pub fn config(&self) -> BanditConfig {
        self.cfg
    }

    /// Computes the Empirical-Bayes smoothly interpolated mean estimate for `(ctx, action)`.
    pub fn interpolated_mean(&mut self, ctx: ContextKey, action: Action, step: u64) -> (f64, f64) {
        let marginal_key = ctx.marginal_any();
        if let Some(st) = self.table.get_mut(&ctx) {
            st.apply_decay(step, self.cfg.gamma, self.cfg.gamma_min, self.cfg.tau_decay);
        }
        if let Some(st) = self.table.get_mut(&marginal_key) {
            st.apply_decay(step, self.cfg.gamma, self.cfg.gamma_min, self.cfg.tau_decay);
        }

        let (mu_spec, n_spec) = self
            .table
            .get(&ctx)
            .map_or((0.0, 0.0), |st| st.mean_and_count(action));
        let (mu_any, _) = self
            .table
            .get(&marginal_key)
            .map_or((0.0, 0.0), |st| st.mean_and_count(action));

        let denom = n_spec + self.cfg.backoff_n0;
        let lambda = if denom > 1e-12 { n_spec / denom } else { 0.0 };
        let mu_ctx = lambda * mu_spec + (1.0 - lambda) * mu_any;
        (mu_ctx, n_spec)
    }

    /// Selects the highest-UCB action for `ctx` at training step `step`.
    pub fn select_action(&mut self, ctx: ContextKey, step: u64) -> Action {
        if let Some(st) = self.table.get_mut(&ctx) {
            st.apply_decay(step, self.cfg.gamma, self.cfg.gamma_min, self.cfg.tau_decay);
        }
        let total_n = self
            .table
            .get(&ctx)
            .map_or(0.0, ContextStats::total_count)
            .max(1.0);
        let log_n = total_n.ln().max(1.0);

        let mut best_action = self.actions[0];
        let mut best_score = f64::NEG_INFINITY;

        for i in 0..self.actions.len() {
            let action = self.actions[i];
            let (mu_ctx, n_spec) = self.interpolated_mean(ctx, action, step);
            let score = if n_spec < 1e-9 {
                1e6 + mu_ctx
            } else {
                mu_ctx + self.cfg.beta * (log_n / n_spec).sqrt()
            };
            if score > best_score {
                best_score = score;
                best_action = action;
            }
        }
        best_action
    }

    /// Updates both specific `(primary, active_mask)` and marginal `(primary, ANY)` statistics.
    pub fn update(&mut self, ctx: ContextKey, action: Action, reward: f64, step: u64) {
        let marginal_key = ctx.marginal_any();
        for key in [ctx, marginal_key] {
            let entry = self
                .table
                .entry(key)
                .or_insert_with(|| ContextStats::new(step));
            entry.apply_decay(step, self.cfg.gamma, self.cfg.gamma_min, self.cfg.tau_decay);
            *entry.counts.entry(action).or_insert(0.0) += 1.0;
            *entry.rewards.entry(action).or_insert(0.0) += reward;
        }
    }

    /// Conditional update from a Micro-Branching episode outcome (Section 6.1).
    /// Returns `Some(applied_reward)` if updated, or `None` if ignored due to host stall.
    pub fn update_from_episode(
        &mut self,
        ctx: ContextKey,
        action: Action,
        outcome: EpisodeOutcome,
        mad_guard: &mut MadScaleGuard,
        step: u64,
    ) -> Option<f64> {
        match outcome {
            EpisodeOutcome::HostStallIgnored => None,
            EpisodeOutcome::CandidateTimeout { penalty_to } => {
                let r = -penalty_to.abs();
                self.update(ctx, action, r, step);
                Some(r)
            }
            EpisodeOutcome::Completed { anchor_delta } => {
                mad_guard.push_delta(anchor_delta);
                let r = mad_guard.scale_reward(anchor_delta);
                self.update(ctx, action, r, step);
                Some(r)
            }
        }
    }
}
