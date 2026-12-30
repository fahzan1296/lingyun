use super::config::{AlarmDirection, SwPhConfig};
use std::collections::VecDeque;

#[derive(Debug, Clone)]
pub struct TwoSidedSwPhF32 {
    window: usize,
    alpha: f32,
    threshold_h: f32,
    delta_scale: f32,
    warmup_steps: usize,
    enable_rebasing: bool,
    step: usize,
    welford_mean: f32,
    welford_m2: f32,
    ewma_mean: f32,
    ewma_var: f32,
    m_pos: f32,
    m_neg: f32,
    q_pos: VecDeque<(usize, f32)>,
    q_neg: VecDeque<(usize, f32)>,
    steps_since_rebase: usize,
}

impl TwoSidedSwPhF32 {
    pub fn new(cfg: SwPhConfig) -> Self {
        Self {
            window: cfg.window,
            alpha: cfg.alpha as f32,
            threshold_h: cfg.threshold_h as f32,
            delta_scale: cfg.delta_scale as f32,
            warmup_steps: cfg.warmup_steps,
            enable_rebasing: cfg.enable_rebasing,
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

    pub fn update(&mut self, x: f32) -> (f32, f32, f32, f32, Option<AlarmDirection>) {
        self.step += 1;
        if self.step <= self.warmup_steps {
            let n = self.step as f32;
            let delta = x - self.welford_mean;
            self.welford_mean += delta / n;
            let delta2 = x - self.welford_mean;
            self.welford_m2 += delta * delta2;
            if self.step == self.warmup_steps {
                self.ewma_mean = self.welford_mean;
                self.ewma_var = (self.welford_m2 / (n - 1.0)).max(0.0);
                self.m_pos = 0.0;
                self.m_neg = 0.0;
                self.q_pos.clear();
                self.q_neg.clear();
                self.q_pos.push_back((self.step, 0.0));
                self.q_neg.push_back((self.step, 0.0));
            }
            return (0.0, 0.0, 0.0, 0.0, None);
        }

        let delta_k = self.delta_scale * (self.ewma_var + 1e-9_f32).sqrt();
        let d_pos = x - self.ewma_mean - delta_k;
        let d_neg = self.ewma_mean - x - delta_k;
        self.m_pos += d_pos;
        self.m_neg += d_neg;

        let min_step = self.step.saturating_sub(self.window - 1);
        push_monotonic_f32(&mut self.q_pos, self.step, self.m_pos, min_step);
        push_monotonic_f32(&mut self.q_neg, self.step, self.m_neg, min_step);

        let ph_pos = self.m_pos - self.q_pos.front().map_or(0.0, |&(_, v)| v);
        let ph_neg = self.m_neg - self.q_neg.front().map_or(0.0, |&(_, v)| v);

        self.steps_since_rebase += 1;
        if self.enable_rebasing
            && (self.steps_since_rebase >= self.window
                || self.m_pos.abs() > 1_000_000.0
                || self.m_neg.abs() > 1_000_000.0)
        {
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

        let diff = x - self.ewma_mean;
        self.ewma_mean += self.alpha * diff;
        self.ewma_var = ((1.0 - self.alpha) * (self.ewma_var + self.alpha * diff * diff)).max(0.0);

        let alarm = if ph_pos > self.threshold_h {
            Some(AlarmDirection::Spike)
        } else if ph_neg > self.threshold_h {
            Some(AlarmDirection::Collapse)
        } else {
            None
        };
        (ph_pos, ph_neg, self.m_pos, self.m_neg, alarm)
    }
}

#[inline]
fn push_monotonic_f32(deque: &mut VecDeque<(usize, f32)>, step: usize, val: f32, min_step: usize) {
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
