use super::config::{AlarmDirection, SwPhConfig};
use super::f64_det::TwoSidedSwPh;
use crate::metrics::{MetricFrame, MetricKind, SymptomVector};

#[derive(Debug, Clone)]
pub struct MultiMetricDetector {
    detectors: [TwoSidedSwPh; MetricKind::COUNT],
    val_loss_ewma: f64,
    val_loss_min: f64,
    val_loss_seen: u64,
    train_loss_ewma: f64,
}

/// Summary of an observed `MetricFrame` across all 7 detectors.
#[derive(Debug, Clone)]
pub struct MultiMetricReport {
    pub step: u64,
    pub alarms: Vec<(MetricKind, AlarmDirection, f64)>,
    pub symptoms: SymptomVector,
}

impl MultiMetricDetector {
    pub fn new_default() -> Self {
        let detectors =
            MetricKind::ALL.map(|kind| TwoSidedSwPh::new(SwPhConfig::for_profile(kind.profile())));
        Self {
            detectors,
            val_loss_ewma: 0.0,
            val_loss_min: f64::INFINITY,
            val_loss_seen: 0,
            train_loss_ewma: 0.0,
        }
    }

    pub fn new_with_threshold_override(threshold_h: Option<f64>) -> Self {
        let detectors = MetricKind::ALL.map(|kind| {
            let mut cfg = SwPhConfig::for_profile(kind.profile());
            if let Some(h) = threshold_h {
                cfg.threshold_h = h;
            }
            TwoSidedSwPh::new(cfg)
        });
        Self {
            detectors,
            val_loss_ewma: 0.0,
            val_loss_min: f64::INFINITY,
            val_loss_seen: 0,
            train_loss_ewma: 0.0,
        }
    }

    pub fn with_configs(configs: [SwPhConfig; MetricKind::COUNT]) -> Self {
        let detectors = configs.map(TwoSidedSwPh::new);
        Self {
            detectors,
            val_loss_ewma: 0.0,
            val_loss_min: f64::INFINITY,
            val_loss_seen: 0,
            train_loss_ewma: 0.0,
        }
    }

    pub fn observe(&mut self, frame: &MetricFrame) -> MultiMetricReport {
        let mut alarms = Vec::new();
        let mut ratios = [0.0_f64; MetricKind::COUNT];

        let val_loss = frame.values[MetricKind::ValLoss as usize] as f64;
        let train_loss = frame.values[MetricKind::TrainLoss as usize] as f64;
        let has_val_baseline = self.val_loss_seen >= 20 && val_loss.is_finite() && val_loss > 0.0;
        let val_improving_or_stable = has_val_baseline
            && val_loss <= self.val_loss_min * 1.02
            && train_loss.is_finite()
            && (self.train_loss_ewma <= 0.0 || train_loss <= self.train_loss_ewma * 2.0);

        for kind in MetricKind::ALL {
            let idx = kind as usize;
            let raw_val = frame.values[idx] as f64;
            let out = self.detectors[idx].update(raw_val);
            let h = self.detectors[idx].config().threshold_h.max(1e-6);

            // Per-metric direction mask: downward drops in loss, clip rate, dead ReLU,
            // int8 saturation, or quantization gap indicate improvement/stability, not anomalies.
            let relevant_ph = match kind {
                MetricKind::GradNorm => out.ph_pos.max(out.ph_neg),
                _ => out.ph_pos,
            };
            ratios[idx] = (relevant_ph / h).clamp(0.0, 1.0);

            if let Some(dir) = out.alarm {
                let allowed = match (kind, dir) {
                    (MetricKind::GradNorm, AlarmDirection::Collapse) => {
                        // Genuine vanishing gradient only; ignore healthy convergence decay.
                        raw_val.abs() < 1e-4
                    }
                    (MetricKind::GradNorm, AlarmDirection::Spike) => {
                        // Do not trigger destructive rollback if val_loss is actively improving.
                        !val_improving_or_stable
                    }
                    (_, AlarmDirection::Spike) => true,
                    (_, AlarmDirection::Collapse) => false,
                };
                if allowed {
                    alarms.push((kind, dir, relevant_ph));
                }
            }
        }

        if val_loss.is_finite() && val_loss > 0.0 {
            if self.val_loss_seen == 0 {
                self.val_loss_ewma = val_loss;
            } else {
                self.val_loss_ewma = 0.9 * self.val_loss_ewma + 0.1 * val_loss;
            }
            if val_loss < self.val_loss_min {
                self.val_loss_min = val_loss;
            }
            self.val_loss_seen += 1;
        }
        if train_loss.is_finite() && train_loss > 0.0 {
            if self.train_loss_ewma == 0.0 {
                self.train_loss_ewma = train_loss;
            } else {
                self.train_loss_ewma = 0.9 * self.train_loss_ewma + 0.1 * train_loss;
            }
        }

        let symptoms = SymptomVector {
            grad_instability: ratios[MetricKind::GradNorm as usize]
                .max(ratios[MetricKind::ClipHitRate as usize]),
            loss_anomaly: ratios[MetricKind::TrainLoss as usize]
                .max(ratios[MetricKind::ValLoss as usize]),
            saturation_risk: ratios[MetricKind::DeadReluPct as usize]
                .max(ratios[MetricKind::SatInt8Pct as usize]),
            quant_drift: ratios[MetricKind::QuantGap as usize],
        };

        MultiMetricReport {
            step: frame.step,
            alarms,
            symptoms,
        }
    }

    pub fn config_signatures(&self) -> Vec<(MetricKind, String)> {
        MetricKind::ALL
            .into_iter()
            .map(|k| (k, self.detectors[k as usize].config().log_signature()))
            .collect()
    }
}
