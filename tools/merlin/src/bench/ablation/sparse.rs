use crate::DeterministicRng;
use crate::sim::TinyNnue;

use super::ANCHOR_SAMPLES;

pub(crate) struct IndependentAnchor<T> {
    samples: Vec<T>,
    locked_during_training: bool,
    pub(crate) illegal_accesses: usize,
}

impl<T> IndependentAnchor<T> {
    pub(crate) fn new(samples: Vec<T>) -> Self {
        Self {
            samples,
            locked_during_training: true,
            illegal_accesses: 0,
        }
    }

    pub(crate) fn unlock_post_training(&mut self) {
        self.locked_during_training = false;
    }

    pub(crate) fn samples(&mut self) -> &[T] {
        if self.locked_during_training {
            self.illegal_accesses += 1;
            panic!("VIOLATION: Independent held-out anchor accessed during training!");
        }
        &self.samples
    }
}

// =============================================================================
// Model 1: TinyNNUE (128 -> 32 -> 1, sparse features, int8 QAT eval)
// =============================================================================

#[derive(Clone, Copy)]
pub(crate) struct SparseSample {
    pub(crate) active: [usize; 8],
    pub(crate) target: f32,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct EvalMetrics {
    pub(crate) fp32_mse: f64,
    pub(crate) int8_mse: f64,
    pub(crate) quant_gap: f64,
}

#[inline]
pub(crate) fn quantize_i8(x: f32, scale: f32) -> f32 {
    (x / scale).round().clamp(-127.0, 127.0) * scale
}

pub(crate) fn build_sparse_problem(seed: u64) -> ([f32; 128], IndependentAnchor<SparseSample>) {
    let mut rng = DeterministicRng::new(seed);
    let mut teacher_w = [0.0f32; 128];
    for w in &mut teacher_w {
        *w = (rng.next_normal() as f32) * 0.25;
    }
    // Completely separate RNG stream for independent held-out anchor
    let mut anchor_rng = DeterministicRng::new(seed ^ 0xA5A5_5A5A_1234_5678);
    let mut anchor = Vec::with_capacity(ANCHOR_SAMPLES);
    for _ in 0..ANCHOR_SAMPLES {
        let mut active = [0usize; 8];
        let mut target = 0.0f32;
        for slot in &mut active {
            let idx = (anchor_rng.next_u64() as usize) % 128;
            *slot = idx;
            target += teacher_w[idx];
        }
        anchor.push(SparseSample { active, target });
    }
    (teacher_w, IndependentAnchor::new(anchor))
}

pub(crate) fn eval_tinynnue_anchor(net: &TinyNnue, samples: &[SparseSample]) -> EvalMetrics {
    let mut fp32_sum = 0.0f64;
    let mut int8_sum = 0.0f64;
    for s in samples {
        let mut pred = net.b2;
        let mut pred_q = quantize_i8(net.b2, 0.02);
        for j in 0..32 {
            let mut z = net.b1[j];
            for &idx in &s.active {
                z += net.w1[idx * 32 + j];
            }
            let act = z.max(0.0);
            pred += act * net.w2[j];
            pred_q += quantize_i8(act, 0.02) * quantize_i8(net.w2[j], 0.02);
        }
        let e = (pred - s.target) as f64;
        let eq = (pred_q - s.target) as f64;
        fp32_sum += 0.5 * e * e;
        int8_sum += 0.5 * eq * eq;
    }
    let n = samples.len().max(1) as f64;
    let fp32_mse = fp32_sum / n;
    let int8_mse = int8_sum / n;
    EvalMetrics {
        fp32_mse,
        int8_mse,
        quant_gap: (int8_mse - fp32_mse).abs(),
    }
}

// =============================================================================
// Model 2 (Generalization): 3-Layer Dense MLP (64 -> 48 -> 16 -> 1)
// Dataset: Non-linear sinusoidal + pairwise interaction dense regression
// =============================================================================
