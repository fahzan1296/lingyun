//! Training loop: cross-entropy for WDL, MSE for CP, gradient descent.

pub mod config;
pub mod epoch;
pub mod eval;
pub mod loss;

pub use config::{TrainingConfig, TrainingMetrics};
pub use epoch::train_epoch;
pub use eval::{evaluate_holdout, train};
