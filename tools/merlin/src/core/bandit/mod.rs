//! Time-Discounted Contextual UCB bandit with Empirical-Bayes backoff and MAD scale floor.

mod mad;
mod sweep;
mod types;
mod ucb;

pub use mad::MadScaleGuard;
pub use sweep::{BetaSweepPoint, run_beta_sensitivity_sweep};
pub use types::{Action, ContextKey, EpisodeOutcome};
pub use ucb::{BETA_CALIBRATED_MAX, BETA_CALIBRATED_MIN, BanditConfig, TimeDiscountedUcb};
