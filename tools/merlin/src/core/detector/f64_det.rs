use super::config::{AlarmDirection, SwPhConfig, SwPhOutput};
use std::collections::VecDeque;
const EPSILON_VAR: f64 = 1e-8;
const REBASE_MAGNITUDE_LIMIT: f64 = 1.0e4;

#[derive(Debug, Clone)]
pub struct TwoSidedSwPh {
    cfg: SwPhConfig,
    step: usize,
    // Welford warm-up accumulators
    welford_mean: f64,
    welford_m2: f64,
    // Causal slow EWMA baseline
    ewma_mean: f64,
    ewma_var: f64,
    // Cumulative sums M_t^+ and M_t^-
    m_pos: f64,
    m_neg: f64,
    // Monotonic increasing deques storing (step_index, M_value)
    q_pos: VecDeque<(usize, f64)>,
    q_neg: VecDeque<(usize, f64)>,
    steps_since_rebase: usize,
}

impl TwoSidedSwPh {
    pub fn new(cfg: SwPhConfig) -> Self {
        assert!(cfg.window >= 2, "SW-PH window W must be >= 2");
        assert!(cfg.warmup_steps >= 2, "Welford warmup_steps must be >= 2");
        Self {
            cfg,
            step: 0,
            welford_mean: 0.0,
            welford_m2: 0.0,
            ewma_mean: 0.0,
            ewma_var: 0.0,
            m_pos: 0.0,
            m_neg: 0.0,
            q_pos: VecDeque::with_capacity(cfg.window + 1),
            q_neg: VecDeque::with_capacity(cfg.window + 1),
            steps_since_rebase: 0,
        }
    }

    pub fn config(&self) -> SwPhConfig {
        self.cfg
    }

    pub fn step_count(&self) -> usize {
        self.step
    }

    /// Resets the cumulative PH accumulators and deques while preserving the learned baseline.
    pub fn reset_accumulators(&mut self) {
        self.m_pos = 0.0;
        self.m_neg = 0.0;
        self.q_pos.clear();
        self.q_neg.clear();
        self.steps_since_rebase = 0;
    }

    /// Feeds one new observation `x` and returns the detector state and optional alarm.
    pub fn update(&mut self, x: f64) -> SwPhOutput {
        self.step += 1;

        // Phase 1: Welford Warm-Up (t <= T_warm) — suppress alarms until initial distribution stabilizes.
        if self.step <= self.cfg.warmup_steps {
            let n = self.step as f64;
            let delta = x - self.welford_mean;
            self.welford_mean += delta / n;
            let delta2 = x - self.welford_mean;
            self.welford_m2 += delta * delta2;

            if self.step == self.cfg.warmup_steps {
                self.ewma_mean = self.welford_mean;
                self.ewma_var = (self.welford_m2 / (n - 1.0)).max(0.0);
                self.reset_accumulators();
                // Anchor deque at the boundary of warm-up with M=0
                self.q_pos.push_back((self.step, 0.0));
                self.q_neg.push_back((self.step, 0.0));
            }

            return SwPhOutput {
                step: self.step,
                in_warmup: true,
                ph_pos: 0.0,
                ph_neg: 0.0,
                m_pos: 0.0,
                m_neg: 0.0,
                baseline_mean: self.welford_mean,
                baseline_var: if self.step > 1 {
                    self.welford_m2 / ((self.step - 1) as f64)
                } else {
                    0.0
                },
                alarm: None,
            };
        }

        // Phase 2: Causal two-sided residuals using previous-step baseline (mu_{k-1}, v_{k-1}).
        let mu_prev = self.ewma_mean;
        let var_prev = self.ewma_var;
        let delta_k = self.cfg.delta_scale * (var_prev + EPSILON_VAR).sqrt();

        let d_pos = x - mu_prev - delta_k;
        let d_neg = mu_prev - x - delta_k;

        self.m_pos += d_pos;
        self.m_neg += d_neg;

        // Maintain monotonic increasing deques on sliding window [t - W + 1, t].
        let min_step = self.step.saturating_sub(self.cfg.window - 1);

        push_monotonic(&mut self.q_pos, self.step, self.m_pos, min_step);
        push_monotonic(&mut self.q_neg, self.step, self.m_neg, min_step);

        let ph_pos = self.m_pos - self.q_pos.front().map_or(0.0, |&(_, v)| v);
        let ph_neg = self.m_neg - self.q_neg.front().map_or(0.0, |&(_, v)| v);

        // Periodic O(1) amortized re-basing every W steps or when |M| > 1e6.
        self.steps_since_rebase += 1;
        if self.cfg.enable_rebasing
            && (self.steps_since_rebase >= self.cfg.window
                || self.m_pos.abs() > REBASE_MAGNITUDE_LIMIT
                || self.m_neg.abs() > REBASE_MAGNITUDE_LIMIT)
        {
            self.rebase();
        }

        // Update causal slow EWMA baseline AFTER computing residuals.
        let alpha = self.cfg.alpha;
        let diff = x - self.ewma_mean;
        self.ewma_mean += alpha * diff;
        self.ewma_var = ((1.0 - alpha) * (self.ewma_var + alpha * diff * diff)).max(0.0);

        let alarm = if ph_pos > self.cfg.threshold_h {
            Some(AlarmDirection::Spike)
        } else if ph_neg > self.cfg.threshold_h {
            Some(AlarmDirection::Collapse)
        } else {
            None
        };

        SwPhOutput {
            step: self.step,
            in_warmup: false,
            ph_pos,
            ph_neg,
            m_pos: self.m_pos,
            m_neg: self.m_neg,
            baseline_mean: self.ewma_mean,
            baseline_var: self.ewma_var,
            alarm,
        }
    }

    fn rebase(&mut self) {
        if let Some(&(_, b_pos)) = self.q_pos.front() {
            self.m_pos -= b_pos;
            for (_, v) in &mut self.q_pos {
                *v -= b_pos;
            }
        }
        if let Some(&(_, b_neg)) = self.q_neg.front() {
            self.m_neg -= b_neg;
            for (_, v) in &mut self.q_neg {
                *v -= b_neg;
            }
        }
        self.steps_since_rebase = 0;
    }
}

#[inline]
fn push_monotonic(deque: &mut VecDeque<(usize, f64)>, step: usize, val: f64, min_step: usize) {
    while let Some(&(idx, _)) = deque.front() {
        if idx < min_step {
            deque.pop_front();
        } else {
            break;
        }
    }
    while let Some(&(_, back_val)) = deque.back() {
        if back_val >= val {
            deque.pop_back();
        } else {
            break;
        }
    }
    deque.push_back((step, val));
}
