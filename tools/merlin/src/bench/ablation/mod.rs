//! Empirical proof & multi-seed ablation suite for Merlin v2.4.

pub(crate) mod dense;
pub(crate) mod groups;
pub(crate) mod report;
pub(crate) mod sparse;

pub(crate) const NUM_SEEDS: usize = 5;
pub(crate) const ANCHOR_SAMPLES: usize = 64;
pub(crate) const D_BATCH: usize = 16;

pub use report::run_empirical_proof;
