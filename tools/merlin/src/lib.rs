#![allow(clippy::collapsible_if, clippy::chunks_exact_to_as_chunks)]
//! # Merlin (v2.4)
//!
//! Autonomous Training Orchestrator for TinyML & TinyNNUE in Rust Edition 2024.

pub mod bench;
pub mod core;
pub mod error;
pub mod ipc_net;
pub mod metrics;
pub mod runtime;

pub use bench::{ablation, sim};
pub use core::{bandit, detector, fencing, oob_guard};
pub use ipc_net::{daemon, ipc};
pub use runtime::{orchestrator, ring_buffer, safety_gate, store, worker};

/// Specification revision implemented by Merlin.
pub const MERLIN_SPEC_VERSION: &str = "2.4.0";

/// Deterministic SplitMix64 + Box-Muller PRNG for reproducible tests & verification suites.
#[derive(Debug, Clone)]
pub struct DeterministicRng {
    state: u64,
}

impl DeterministicRng {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform float in `(0, 1)`.
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        ((bits as f64) + 0.5) * (1.0 / ((1u64 << 53) as f64))
    }

    /// Standard normal `N(0, 1)` via Box-Muller transform.
    #[inline]
    pub fn next_normal(&mut self) -> f64 {
        let u1 = self.next_f64().max(1e-12);
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }
}
