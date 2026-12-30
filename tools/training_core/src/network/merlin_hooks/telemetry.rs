#![allow(clippy::needless_range_loop)]
//! Instrumented training epoch collecting all 7 Merlin TinyNNUE telemetry signals.

use crate::FEATURE_COUNT;
use crate::dataset::{GameResult, Record};
use crate::network::model::{Network, SplitMix64};
use crate::network::quant::quantize;
use crate::network::train::loss::{extract_record_features, result_to_wdl_class};

/// Per-epoch telemetry matching Merlin's 7 core TinyNNUE metrics.
#[derive(Debug, Clone, Copy, Default)]
pub struct EpochTelemetry {
    pub train_loss: f32,
    pub train_wdl_loss: f32,
    pub train_cp_loss: f32,
    pub avg_grad_norm: f32,
    pub clip_hit_rate: f32,
    pub dead_relu_pct: f32,
    pub sat_int8_pct: f32,
    pub quant_gap: f32,
}

/// Controls dynamically adjustable by Merlin's Contextual UCB bandit.
#[derive(Debug, Clone, Copy)]
pub struct InstrumentedConfig {
    pub learning_rate: f32,
    pub batch_size: usize,
    pub max_grad_norm: f32,
    pub curriculum_cp_cap: i32,
}

impl Default for InstrumentedConfig {
    fn default() -> Self {
        Self {
            learning_rate: 0.001,
            batch_size: 256,
            max_grad_norm: 5.0,
            curriculum_cp_cap: 1500,
        }
    }
}

/// Train one epoch while collecting all 7 Merlin telemetry signals.
pub fn train_epoch_instrumented(
    net: &mut Network,
    records: &[Record],
    config: &InstrumentedConfig,
    rng: &mut SplitMix64,
) -> EpochTelemetry {
    let mut total_loss = 0.0f32;
    let mut total_wdl_loss = 0.0f32;
    let mut total_cp_loss = 0.0f32;
    let mut count = 0usize;
    let mut grad_norm_sum = 0.0f64;
    let mut clip_hits = 0usize;
    let mut batch_count = 0usize;
    let mut dead_relu_units = 0u64;
    let mut total_relu_units = 0u64;

    let mut indices: Vec<usize> = records
        .iter()
        .enumerate()
        .filter_map(|(idx, r)| {
            let cp = r.score_cp;
            (cp.abs() <= config.curriculum_cp_cap).then_some(idx)
        })
        .collect();
    if indices.is_empty() {
        indices = (0..records.len()).collect();
    }
    for i in (1..indices.len()).rev() {
        let j = (rng.next() as usize) % (i + 1);
        indices.swap(i, j);
    }

    let hidden = net.config.hidden;
    for batch_start in (0..indices.len()).step_by(config.batch_size.max(1)) {
        let batch_end = (batch_start + config.batch_size.max(1)).min(indices.len());
        let batch_indices = &indices[batch_start..batch_end];
        let mut grad_w1 = vec![0.0f32; hidden * FEATURE_COUNT];
        let mut grad_b1 = vec![0.0f32; hidden];
        let mut grad_w_wdl = vec![0.0f32; 3 * hidden];
        let mut grad_b_wdl = vec![0.0f32; 3];
        let mut grad_w_cp = vec![0.0f32; hidden];
        let mut grad_b_cp = 0.0f32;

        for &idx in batch_indices {
            let record = &records[idx];
            let active = extract_record_features(record);
            let (logits, cp_pred) = net.forward(&active);
            let target_cls = result_to_wdl_class(
                GameResult::from_byte(record.game_result),
                record.side_to_move,
            );
            let probs = Network::softmax(&logits);
            let mut wdl_grad = probs;
            wdl_grad[target_cls] -= 1.0;

            let cp_target = (record.score_cp as f32 / 400.0).clamp(-3.0, 3.0);
            let cp_grad = 2.0 * (cp_pred - cp_target);

            let mut pre_relu = vec![0.0f32; hidden];
            for &feat_idx in &active {
                if feat_idx < FEATURE_COUNT {
                    let base = feat_idx * hidden;
                    for h in 0..hidden {
                        pre_relu[h] += net.w1[base + h];
                    }
                }
            }
            let mut hidden_act = vec![0.0f32; hidden];
            for h in 0..hidden {
                let v = pre_relu[h] + net.b1[h];
                pre_relu[h] = v;
                if v <= 0.0 {
                    dead_relu_units += 1;
                } else {
                    hidden_act[h] = v;
                }
                total_relu_units += 1;
            }

            for c in 0..3 {
                grad_b_wdl[c] += wdl_grad[c];
                let base = c * hidden;
                for h in 0..hidden {
                    grad_w_wdl[base + h] += wdl_grad[c] * hidden_act[h];
                }
            }
            grad_b_cp += cp_grad;
            for h in 0..hidden {
                grad_w_cp[h] += cp_grad * hidden_act[h];
            }

            let mut hidden_grad = vec![0.0f32; hidden];
            for (c, &wg) in wdl_grad.iter().enumerate() {
                let base = c * hidden;
                for (h, hg) in hidden_grad.iter_mut().enumerate() {
                    *hg += wg * net.w_wdl[base + h];
                }
            }
            for h in 0..hidden {
                hidden_grad[h] += cp_grad * net.w_cp[h];
                if pre_relu[h] <= 0.0 {
                    hidden_grad[h] = 0.0;
                }
            }
            for &feat_idx in &active {
                if feat_idx < FEATURE_COUNT {
                    let base = feat_idx * hidden;
                    for h in 0..hidden {
                        grad_w1[base + h] += hidden_grad[h];
                    }
                }
            }
            for h in 0..hidden {
                grad_b1[h] += hidden_grad[h];
            }

            let wdl_loss = -probs[target_cls].max(1e-8).ln();
            let cp_loss = (cp_pred - cp_target).powi(2);
            total_loss += wdl_loss + cp_loss;
            total_wdl_loss += wdl_loss;
            total_cp_loss += cp_loss;
            count += 1;
        }

        let inv_b = 1.0 / (batch_indices.len().max(1) as f32);
        let mut grad_sq = ((grad_b_cp * inv_b) as f64).powi(2);
        for &g in grad_w1
            .iter()
            .chain(grad_b1.iter())
            .chain(grad_w_wdl.iter())
            .chain(grad_b_wdl.iter())
            .chain(grad_w_cp.iter())
        {
            let v = (g * inv_b) as f64;
            grad_sq += v * v;
        }
        let grad_norm = grad_sq.sqrt() as f32;
        grad_norm_sum += grad_norm as f64;
        batch_count += 1;

        let clip_scale = if !grad_norm.is_finite() {
            clip_hits += 1;
            0.0
        } else if grad_norm > config.max_grad_norm {
            clip_hits += 1;
            config.max_grad_norm / grad_norm
        } else {
            1.0
        };
        let lr = config.learning_rate * inv_b * clip_scale;
        for (w, g) in net.w1.iter_mut().zip(grad_w1) {
            *w -= lr * g;
        }
        for (b, g) in net.b1.iter_mut().zip(grad_b1) {
            *b -= lr * g;
        }
        for (w, g) in net.w_wdl.iter_mut().zip(grad_w_wdl) {
            *w -= lr * g;
        }
        for (b, g) in net.b_wdl.iter_mut().zip(grad_b_wdl) {
            *b -= lr * g;
        }
        for (w, g) in net.w_cp.iter_mut().zip(grad_w_cp) {
            *w -= lr * g;
        }
        net.b_cp -= lr * grad_b_cp;
    }

    let (sat_int8_pct, quant_gap) = measure_quant_health(net);
    let n = (count.max(1)) as f32;
    EpochTelemetry {
        train_loss: total_loss / n,
        train_wdl_loss: total_wdl_loss / n,
        train_cp_loss: total_cp_loss / n,
        avg_grad_norm: (grad_norm_sum / (batch_count.max(1) as f64)) as f32,
        clip_hit_rate: (clip_hits as f32) / (batch_count.max(1) as f32),
        dead_relu_pct: (dead_relu_units as f32) / (total_relu_units.max(1) as f32),
        sat_int8_pct,
        quant_gap,
    }
}

/// Measure int8 weight saturation and quantization L1 gap against full-precision weights.
pub fn measure_quant_health(net: &Network) -> (f32, f32) {
    let q = quantize(net);
    let max_w1 = net.w1.iter().map(|v| v.abs()).fold(1e-6f32, f32::max);
    let inv_scale = max_w1 / 127.0;
    let mut sat = 0usize;
    let mut err_sum = 0.0f64;
    for (&fp, &qi) in net.w1.iter().zip(q.w1.iter()) {
        if qi == 127 || qi == -127 {
            sat += 1;
        }
        err_sum += ((fp - (qi as f32) * inv_scale).abs()) as f64;
    }
    let total = net.w1.len().max(1);
    (
        (sat as f32) / (total as f32),
        (err_sum / (total as f64)) as f32,
    )
}
