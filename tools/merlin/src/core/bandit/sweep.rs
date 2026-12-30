use super::types::{Action, ContextKey};
use super::ucb::{BanditConfig, TimeDiscountedUcb};
use crate::DeterministicRng;

#[derive(Debug, Clone, Copy)]
pub struct BetaSweepPoint {
    pub beta: f64,
    pub ducb_regret_mean: f64,
    pub ucb1_regret_mean: f64,
    pub delta_pct: f64,
}

/// Reproduces Section 7.1 / Figure 2: `beta` sensitivity sweep comparing D-UCB (`gamma=0.97`)
/// vs standard UCB1 (`gamma=1.00`) across 30 runs with a non-stationary regime shift at episode 300/600.
pub fn run_beta_sensitivity_sweep(betas: &[f64], runs: usize) -> Vec<BetaSweepPoint> {
    let arms = [
        Action::DecayLrHalf,
        Action::TightenGradClip,
        Action::CurriculumRewind,
        Action::QatRecalibrate,
    ];
    let ctx = ContextKey {
        primary: 0,
        active_mask: 0b0001,
    };

    betas
        .iter()
        .map(|&beta| {
            let mut ducb_sum = 0.0_f64;
            let mut ucb1_sum = 0.0_f64;

            for run in 0..runs {
                let mut rng = DeterministicRng::new(42 + (run as u64) * 1009);
                let mut ducb = TimeDiscountedUcb::new(
                    BanditConfig {
                        gamma: 0.97,
                        gamma_min: 0.05,
                        tau_decay: 1.0,
                        beta,
                        backoff_n0: 0.0,
                        allow_uncalibrated_beta: true,
                    },
                    arms.to_vec(),
                )
                .unwrap();
                let mut ucb1 = TimeDiscountedUcb::new(
                    BanditConfig {
                        gamma: 1.00,
                        gamma_min: 1.00,
                        tau_decay: 1.0,
                        beta,
                        backoff_n0: 0.0,
                        allow_uncalibrated_beta: true,
                    },
                    arms.to_vec(),
                )
                .unwrap();

                let mut reg_d = 0.0_f64;
                let mut reg_u = 0.0_f64;

                for ep in 1..=600u64 {
                    // Regime 1 (ep 1..=300): arm 0 optimal (0.80)
                    // Regime 2 (ep 301..=600): arm 2 becomes optimal (0.80), arm 0 drops to 0.25
                    let means = if ep <= 300 {
                        [0.80, 0.45, 0.30, 0.20]
                    } else {
                        [0.25, 0.45, 0.80, 0.30]
                    };
                    let best_mean = 0.80_f64;
                    let noise = 0.10 * rng.next_normal();

                    let a_d = ducb.select_action(ctx, ep);
                    let idx_d = arms.iter().position(|&a| a == a_d).unwrap();
                    let r_d = (means[idx_d] + noise).clamp(0.0, 1.0);
                    ducb.update(ctx, a_d, r_d, ep);
                    if ep > 300 {
                        reg_d += best_mean - means[idx_d];
                    }

                    let a_u = ucb1.select_action(ctx, ep);
                    let idx_u = arms.iter().position(|&a| a == a_u).unwrap();
                    let r_u = (means[idx_u] + noise).clamp(0.0, 1.0);
                    ucb1.update(ctx, a_u, r_u, ep);
                    if ep > 300 {
                        reg_u += best_mean - means[idx_u];
                    }
                }
                ducb_sum += reg_d;
                ucb1_sum += reg_u;
            }

            let ducb_mean = ducb_sum / (runs.max(1) as f64);
            let ucb1_mean = ucb1_sum / (runs.max(1) as f64);
            let delta_pct = ((ducb_mean - ucb1_mean) / ucb1_mean.max(1e-9)) * 100.0;
            BetaSweepPoint {
                beta,
                ducb_regret_mean: ducb_mean,
                ucb1_regret_mean: ucb1_mean,
                delta_pct,
            }
        })
        .collect()
}
