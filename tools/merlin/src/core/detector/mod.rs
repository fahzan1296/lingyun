//! Two-Sided Sliding Window Page-Hinkley (SW-PH) detector with Welford warm-up & O(1) re-basing.

mod config;
mod f32_det;
mod f64_det;
mod multi;

pub use config::{AlarmDirection, SwPhConfig, SwPhOutput};
pub use f32_det::TwoSidedSwPhF32;
pub use f64_det::TwoSidedSwPh;
pub use multi::{MultiMetricDetector, MultiMetricReport};
