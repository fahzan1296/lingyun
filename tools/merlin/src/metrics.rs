//! Core metrics taxonomy and lightweight JSONL serialization for Merlin v2.4.
//!
//! Section 4 groups the 7 core training metrics into 3 preset profiles:
//! - `FastNoisy`: `grad_norm`, `clip_hit_rate`
//! - `Medium`: `train_loss`, `val_loss`
//! - `SlowDrift`: `dead_relu_pct`, `sat_int8_pct`, `quant_gap`

use std::fmt::Write as _;

/// Preset sensitivity profile for a monitored metric.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MetricProfile {
    FastNoisy,
    Medium,
    SlowDrift,
}

/// The 7 core TinyML / TinyNNUE training metrics monitored by Merlin.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(usize)]
pub enum MetricKind {
    GradNorm = 0,
    ClipHitRate = 1,
    TrainLoss = 2,
    ValLoss = 3,
    DeadReluPct = 4,
    SatInt8Pct = 5,
    QuantGap = 6,
}

impl MetricKind {
    pub const COUNT: usize = 7;

    pub const ALL: [MetricKind; Self::COUNT] = [
        MetricKind::GradNorm,
        MetricKind::ClipHitRate,
        MetricKind::TrainLoss,
        MetricKind::ValLoss,
        MetricKind::DeadReluPct,
        MetricKind::SatInt8Pct,
        MetricKind::QuantGap,
    ];

    #[inline]
    pub const fn name(self) -> &'static str {
        match self {
            MetricKind::GradNorm => "grad_norm",
            MetricKind::ClipHitRate => "clip_hit_rate",
            MetricKind::TrainLoss => "train_loss",
            MetricKind::ValLoss => "val_loss",
            MetricKind::DeadReluPct => "dead_relu_pct",
            MetricKind::SatInt8Pct => "sat_int8_pct",
            MetricKind::QuantGap => "quant_gap",
        }
    }

    #[inline]
    pub const fn profile(self) -> MetricProfile {
        match self {
            MetricKind::GradNorm | MetricKind::ClipHitRate => MetricProfile::FastNoisy,
            MetricKind::TrainLoss | MetricKind::ValLoss => MetricProfile::Medium,
            MetricKind::DeadReluPct | MetricKind::SatInt8Pct | MetricKind::QuantGap => {
                MetricProfile::SlowDrift
            }
        }
    }
}

/// Fixed-size, Copy-friendly telemetry frame pushed into the lock-free async ring buffer.
///
/// Keeping this `Copy` with no heap allocations guarantees sub-microsecond pushes
/// on the TinyNNUE training hot path.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct MetricFrame {
    pub step: u64,
    pub timestamp_us: u64,
    pub step_latency_us: f32,
    pub values: [f32; MetricKind::COUNT],
}

impl MetricFrame {
    #[inline]
    pub fn get(&self, kind: MetricKind) -> f32 {
        self.values[kind as usize]
    }

    #[inline]
    pub fn set(&mut self, kind: MetricKind, val: f32) {
        self.values[kind as usize] = val;
    }

    /// Formats this frame as a compact JSONL line into `buf` (intended for the async consumer thread).
    pub fn write_jsonl(&self, buf: &mut String) {
        let _ = writeln!(
            buf,
            r#"{{"step":{},"ts_us":{},"step_us":{:.2},"grad_norm":{:.6},"clip_hit_rate":{:.6},"train_loss":{:.6},"val_loss":{:.6},"dead_relu_pct":{:.6},"sat_int8_pct":{:.6},"quant_gap":{:.6}}}"#,
            self.step,
            self.timestamp_us,
            self.step_latency_us,
            self.values[0],
            self.values[1],
            self.values[2],
            self.values[3],
            self.values[4],
            self.values[5],
            self.values[6],
        );
    }
}

/// Normalized 4-dimensional continuous symptom vector `s_t in [0, 1]^4`
/// mapped from the 7 metrics for contextual bandit routing (Section 5.2).
#[derive(Debug, Clone, Copy, Default)]
pub struct SymptomVector {
    /// Gradient instability (grad_norm / clip_hit_rate)
    pub grad_instability: f64,
    /// Loss divergence or collapse (train_loss / val_loss)
    pub loss_anomaly: f64,
    /// Activation & integer saturation (dead_relu_pct / sat_int8_pct)
    pub saturation_risk: f64,
    /// Quantization gap drift (quant_gap)
    pub quant_drift: f64,
}

impl SymptomVector {
    #[inline]
    pub fn as_array(&self) -> [f64; 4] {
        [
            self.grad_instability.clamp(0.0, 1.0),
            self.loss_anomaly.clamp(0.0, 1.0),
            self.saturation_risk.clamp(0.0, 1.0),
            self.quant_drift.clamp(0.0, 1.0),
        ]
    }
}
