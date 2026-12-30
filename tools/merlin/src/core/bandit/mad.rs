use std::collections::VecDeque;

/// MAD Scale Floor calculator with mandatory `sigma_min_domain` guard (Section 5.3).
///
/// ```text
/// sigma_t = max(eps_abs, sigma_min_domain, c0 * R_scale, 1.4826 * MAD(Delta L_anchor))
/// ```
#[derive(Debug, Clone)]
pub struct MadScaleGuard {
    pub eps_abs: f64,
    pub c0: f64,
    pub sigma_min_domain: f64,
    pub r_scale: f64,
    window: VecDeque<f64>,
    max_window: usize,
}

impl MadScaleGuard {
    /// Creates a MAD scale guard with mandatory domain floor (e.g., `c0 * delta_elo = 0.01 * 10 = 0.10`).
    pub fn new(sigma_min_domain: f64, iqr_warmup: f64, max_window: usize) -> Self {
        assert!(
            sigma_min_domain > 0.0,
            "sigma_min_domain is mandatory in v2.3/v2.4 and must be > 0"
        );
        Self {
            eps_abs: 1e-5,
            c0: 0.01,
            sigma_min_domain,
            r_scale: iqr_warmup.max(0.0),
            window: VecDeque::with_capacity(max_window),
            max_window: max_window.max(1),
        }
    }

    /// Computes `IQR_warmup` from initial warm-up anchor values.
    pub fn compute_iqr(values: &[f64]) -> f64 {
        if values.len() < 4 {
            return 0.0;
        }
        let mut sorted = values.to_vec();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let q1 = percentile_sorted(&sorted, 0.25);
        let q3 = percentile_sorted(&sorted, 0.75);
        (q3 - q1).max(0.0)
    }

    #[inline]
    pub fn push_delta(&mut self, delta_anchor: f64) {
        if self.window.len() == self.max_window {
            self.window.pop_front();
        }
        self.window.push_back(delta_anchor);
    }

    /// Computes `sigma_t` with all 4 guarded terms.
    pub fn sigma_t(&self) -> f64 {
        let mad_term = if self.window.is_empty() {
            0.0
        } else {
            1.4826 * compute_mad_deque(&self.window)
        };
        self.eps_abs
            .max(self.sigma_min_domain)
            .max(self.c0 * self.r_scale)
            .max(mad_term)
    }

    /// Computes smoothly bounded reward `tanh(delta / sigma_t)` without flat-warmup saturation.
    #[inline]
    pub fn scale_reward(&self, delta_anchor: f64) -> f64 {
        (delta_anchor / self.sigma_t()).tanh()
    }
}

fn percentile_sorted(sorted: &[f64], p: f64) -> f64 {
    let idx = p * (sorted.len() - 1) as f64;
    let lo = idx.floor() as usize;
    let hi = idx.ceil() as usize;
    if lo == hi {
        sorted[lo]
    } else {
        let frac = idx - lo as f64;
        sorted[lo] * (1.0 - frac) + sorted[hi] * frac
    }
}

fn compute_mad_deque(values: &VecDeque<f64>) -> f64 {
    let mut sorted: Vec<f64> = values.iter().copied().collect();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let med = percentile_sorted(&sorted, 0.5);
    for v in &mut sorted {
        *v = (*v - med).abs();
    }
    sorted.sort_by(|a, b| a.total_cmp(b));
    percentile_sorted(&sorted, 0.5)
}
