#![allow(clippy::needless_range_loop)]
use super::mlp::{D_H1, D_H2, D_IN, DenseMlp3, DenseSample};
use crate::DeterministicRng;
use crate::bench::ablation::ANCHOR_SAMPLES;
use crate::bench::ablation::sparse::{EvalMetrics, IndependentAnchor, quantize_i8};

pub(crate) fn build_dense_problem(seed: u64) -> ([f32; D_IN], IndependentAnchor<DenseSample>) {
    let mut rng = DeterministicRng::new(seed);
    let mut teacher = [0.0f32; D_IN];
    for w in &mut teacher {
        *w = (rng.next_normal() as f32) * 0.20;
    }
    let mut anchor_rng = DeterministicRng::new(seed ^ 0xDEAD_BEEF_CAFE_0001);
    let mut anchor = Vec::with_capacity(ANCHOR_SAMPLES);
    for _ in 0..ANCHOR_SAMPLES {
        anchor.push(DenseMlp3::sample_dense(&teacher, &mut anchor_rng));
    }
    (teacher, IndependentAnchor::new(anchor))
}

pub(crate) fn eval_dense_anchor(net: &DenseMlp3, samples: &[DenseSample]) -> EvalMetrics {
    let mut fp32_sum = 0.0f64;
    let mut int8_sum = 0.0f64;
    for s in samples {
        let mut h1 = [0.0f32; D_H1];
        for j in 0..D_H1 {
            let mut z = net.b1[j];
            for i in 0..D_IN {
                z += s.x[i] * net.w1[i * D_H1 + j];
            }
            h1[j] = z.max(0.0);
        }
        let mut pred = net.b3;
        let mut pred_q = quantize_i8(net.b3, 0.02);
        for k in 0..D_H2 {
            let mut z = net.b2[k];
            for j in 0..D_H1 {
                z += h1[j] * net.w2[j * D_H2 + k];
            }
            let a = z.max(0.0);
            pred += a * net.w3[k];
            pred_q += quantize_i8(a, 0.02) * quantize_i8(net.w3[k], 0.02);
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
// Statistical Summary Helpers (Mean, Median, Std Dev, 95% Student-t CI)
// =============================================================================
