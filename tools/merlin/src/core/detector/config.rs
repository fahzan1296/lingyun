use crate::metrics::MetricProfile;

///
/// v2.3/v2.4 mandates explicitly logging `(window, alpha, threshold_h, delta_scale, warmup_steps)`
/// for full experimental reproducibility.
#[derive(Debug, Clone, Copy)]
pub struct SwPhConfig {
    /// Sliding window size `W`.
    pub window: usize,
    /// Causal slow EWMA decay rate `alpha` (default: 0.01).
    pub alpha: f64,
    /// Alarm threshold `h` (e.g., `[4.0, 20.0]`).
    pub threshold_h: f64,
    /// Multiplier for `delta_k = delta_scale * sqrt(v_{k-1} + eps)` (default: 0.25).
    pub delta_scale: f64,
    /// Welford warm-up length `T_warm` (v2.4 default: 50).
    pub warmup_steps: usize,
    /// Enable periodic re-basing (must be `true` in production; toggleable for ablation tests).
    pub enable_rebasing: bool,
}

impl SwPhConfig {
    /// Preset configuration for a given metric profile.
    pub fn for_profile(profile: MetricProfile) -> Self {
        match profile {
            MetricProfile::FastNoisy => Self {
                window: 40,
                alpha: 0.01,
                threshold_h: 8.0,
                delta_scale: 0.25,
                warmup_steps: 50,
                enable_rebasing: true,
            },
            MetricProfile::Medium => Self {
                window: 40,
                alpha: 0.01,
                threshold_h: 6.0,
                delta_scale: 0.25,
                warmup_steps: 50,
                enable_rebasing: true,
            },
            MetricProfile::SlowDrift => Self {
                window: 60,
                alpha: 0.005,
                threshold_h: 10.0,
                delta_scale: 0.25,
                warmup_steps: 50,
                enable_rebasing: true,
            },
        }
    }

    /// Formats the mandatory reproducibility configuration log line.
    pub fn log_signature(&self) -> String {
        format!(
            "SW-PH(W={}, alpha={:.4}, h={:.2}, delta_scale={:.3}, warmup_steps={}, rebase={})",
            self.window,
            self.alpha,
            self.threshold_h,
            self.delta_scale,
            self.warmup_steps,
            self.enable_rebasing
        )
    }
}

impl Default for SwPhConfig {
    fn default() -> Self {
        Self::for_profile(MetricProfile::Medium)
    }
}

/// Direction of a detected anomaly.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AlarmDirection {
    /// Upward spike / divergence (`PH^+ > h`).
    Spike,
    /// Downward collapse / vanishing (`PH^- > h`).
    Collapse,
}

/// Output produced at each detector step.
#[derive(Debug, Clone, Copy)]
pub struct SwPhOutput {
    pub step: usize,
    pub in_warmup: bool,
    pub ph_pos: f64,
    pub ph_neg: f64,
    pub m_pos: f64,
    pub m_neg: f64,
    pub baseline_mean: f64,
    pub baseline_var: f64,
    pub alarm: Option<AlarmDirection>,
}
