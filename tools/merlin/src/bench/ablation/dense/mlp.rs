#![allow(clippy::needless_range_loop)]
use crate::DeterministicRng;
use crate::bench::ablation::D_BATCH;
use crate::bench::ablation::sparse::quantize_i8;

pub(crate) const D_IN: usize = 32;
pub(crate) const D_H1: usize = 24;
pub(crate) const D_H2: usize = 16;

#[derive(Clone)]
pub(crate) struct DenseSample {
    pub(crate) x: [f32; D_IN],
    pub(crate) target: f32,
}

#[derive(Clone)]
pub(crate) struct DenseMlp3 {
    pub(crate) w1: Vec<f32>, // D_IN * D_H1
    pub(crate) b1: [f32; D_H1],
    pub(crate) w2: Vec<f32>, // D_H1 * D_H2
    pub(crate) b2: [f32; D_H2],
    pub(crate) w3: [f32; D_H2],
    pub(crate) b3: f32,
    lr: f32,
    pub(crate) grad_clip: f32,
}

impl DenseMlp3 {
    pub(crate) fn new(seed: u64, lr: f32) -> Self {
        let mut rng = DeterministicRng::new(seed);
        let s1 = (2.0 / D_IN as f32).sqrt() * 0.4;
        let s2 = (2.0 / D_H1 as f32).sqrt() * 0.4;
        let s3 = (2.0 / D_H2 as f32).sqrt() * 0.4;
        let w1 = (0..D_IN * D_H1)
            .map(|_| (rng.next_normal() as f32) * s1)
            .collect();
        let w2 = (0..D_H1 * D_H2)
            .map(|_| (rng.next_normal() as f32) * s2)
            .collect();
        let mut w3 = [0.0f32; D_H2];
        for v in &mut w3 {
            *v = (rng.next_normal() as f32) * s3;
        }
        Self {
            w1,
            b1: [0.02; D_H1],
            w2,
            b2: [0.02; D_H2],
            w3,
            b3: 0.0,
            lr,
            grad_clip: 2.0,
        }
    }

    pub(crate) fn sample_dense(teacher: &[f32; D_IN], rng: &mut DeterministicRng) -> DenseSample {
        let mut x = [0.0f32; D_IN];
        let mut lin = 0.0f32;
        for i in 0..D_IN {
            let v = (rng.next_normal() as f32) * 0.5;
            x[i] = v;
            lin += v * teacher[i];
        }
        // Non-linear target: sin(lin) + pairwise interaction
        let target = lin.sin() + 0.25 * x[0] * x[1] - 0.15 * x[2] * x[3];
        DenseSample { x, target }
    }

    pub(crate) fn train_step(
        &mut self,
        teacher: &[f32; D_IN],
        rng: &mut DeterministicRng,
        outlier_burst: bool,
    ) -> (f32, f32, f32, f32, f32) {
        let mut gw1 = vec![0.0f32; D_IN * D_H1];
        let mut gb1 = [0.0f32; D_H1];
        let mut gw2 = vec![0.0f32; D_H1 * D_H2];
        let mut gb2 = [0.0f32; D_H2];
        let mut gw3 = [0.0f32; D_H2];
        let mut gb3 = 0.0f32;

        let mut loss_sum = 0.0f32;
        let mut quant_loss_sum = 0.0f32;
        let mut dead = 0usize;
        let mut total_act = 0usize;
        let inv_b = 1.0 / (D_BATCH as f32);

        for _ in 0..D_BATCH {
            let mut s = Self::sample_dense(teacher, rng);
            // Outlier label-corruption burst (completely different fault type!)
            if outlier_burst {
                s.target += (rng.next_normal() as f32) * 18.0;
            } else {
                s.target += (rng.next_normal() as f32) * 0.03;
            }

            let mut h1 = [0.0f32; D_H1];
            for j in 0..D_H1 {
                let mut z = self.b1[j];
                for i in 0..D_IN {
                    z += s.x[i] * self.w1[i * D_H1 + j];
                }
                let a = z.max(0.0);
                if a == 0.0 {
                    dead += 1;
                }
                total_act += 1;
                h1[j] = a;
            }

            let mut h2 = [0.0f32; D_H2];
            let mut pred = self.b3;
            let mut pred_q = quantize_i8(self.b3, 0.02);
            for k in 0..D_H2 {
                let mut z = self.b2[k];
                for j in 0..D_H1 {
                    z += h1[j] * self.w2[j * D_H2 + k];
                }
                let a = z.max(0.0);
                if a == 0.0 {
                    dead += 1;
                }
                total_act += 1;
                h2[k] = a;
                pred += a * self.w3[k];
                pred_q += quantize_i8(a, 0.02) * quantize_i8(self.w3[k], 0.02);
            }

            let err = pred - s.target;
            loss_sum += 0.5 * err * err;
            let eq = pred_q - s.target;
            quant_loss_sum += 0.5 * eq * eq;

            let d_out = err * inv_b;
            gb3 += d_out;
            let mut dh1 = [0.0f32; D_H1];
            for k in 0..D_H2 {
                gw3[k] += d_out * h2[k];
                if h2[k] > 0.0 {
                    let dk = d_out * self.w3[k];
                    gb2[k] += dk;
                    for j in 0..D_H1 {
                        gw2[j * D_H2 + k] += dk * h1[j];
                        dh1[j] += dk * self.w2[j * D_H2 + k];
                    }
                }
            }
            for j in 0..D_H1 {
                if h1[j] > 0.0 {
                    gb1[j] += dh1[j];
                    for i in 0..D_IN {
                        gw1[i * D_H1 + j] += dh1[j] * s.x[i];
                    }
                }
            }
        }

        let mut gsq = gb3 * gb3;
        for &g in &gb1 {
            gsq += g * g;
        }
        for &g in &gb2 {
            gsq += g * g;
        }
        for &g in &gw3 {
            gsq += g * g;
        }
        for &g in &gw2 {
            gsq += g * g;
        }
        for &g in &gw1 {
            gsq += g * g;
        }
        let gnorm = gsq.sqrt();
        let clip_hit = if gnorm > self.grad_clip { 1.0 } else { 0.0 };
        let scale = if gnorm > self.grad_clip && gnorm > 1e-8 {
            self.grad_clip / gnorm
        } else {
            1.0
        };

        let lr_eff = self.lr * scale;
        self.b3 -= lr_eff * gb3;
        for k in 0..D_H2 {
            self.b2[k] -= lr_eff * gb2[k];
            self.w3[k] -= lr_eff * gw3[k];
        }
        for j in 0..D_H1 {
            self.b1[j] -= lr_eff * gb1[j];
        }
        for idx in 0..gw2.len() {
            self.w2[idx] -= lr_eff * gw2[idx];
        }
        for idx in 0..gw1.len() {
            self.w1[idx] -= lr_eff * gw1[idx];
        }

        let train_loss = loss_sum * inv_b;
        let quant_gap = ((quant_loss_sum * inv_b) - train_loss).abs();
        let dead_pct = (dead as f32) / (total_act.max(1) as f32);
        (train_loss, gnorm, clip_hit, dead_pct, quant_gap)
    }

    pub(crate) fn serialize(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity((self.w1.len() + self.w2.len() + D_H1 + D_H2 * 2 + 1) * 4);
        for &v in &self.w1 {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &self.b1 {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &self.w2 {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &self.b2 {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &self.w3 {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out.extend_from_slice(&self.b3.to_le_bytes());
        out
    }

    pub(crate) fn restore(&mut self, bytes: &[u8]) -> bool {
        let mut off = 0usize;
        let mut read_f32 = || -> Option<f32> {
            let s: [u8; 4] = bytes.get(off..off + 4)?.try_into().ok()?;
            off += 4;
            Some(f32::from_le_bytes(s))
        };
        for v in &mut self.w1 {
            *v = match read_f32() {
                Some(x) => x,
                None => return false,
            };
        }
        for v in &mut self.b1 {
            *v = match read_f32() {
                Some(x) => x,
                None => return false,
            };
        }
        for v in &mut self.w2 {
            *v = match read_f32() {
                Some(x) => x,
                None => return false,
            };
        }
        for v in &mut self.b2 {
            *v = match read_f32() {
                Some(x) => x,
                None => return false,
            };
        }
        for v in &mut self.w3 {
            *v = match read_f32() {
                Some(x) => x,
                None => return false,
            };
        }
        self.b3 = match read_f32() {
            Some(x) => x,
            None => return false,
        };
        true
    }
}
