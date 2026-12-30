//! Kuantisasi int8/int16 dan ekspor format biner `.ly1` native (`LY-Net v1`).

use std::path::Path;

use lingyun::nn::model::{
    LY_F, LY_FILE_LEN, LY_H_K, LY_HEADER_LEN, LY_MAGIC, LY_VERSION, LyModel, validate,
};

use super::model::Network;
use crate::FEATURE_COUNT;

/// Re-export konstanta format `.ly1` dari engine Lingyun agar tidak ada duplikasi skema.
pub use lingyun::nn::model::{
    LY_FILE_LEN as LY1_FILE_LEN, LY_HEADER_LEN as LY1_HEADER_LEN, LY_MAGIC as LY1_HEADER_MAGIC,
    LY_VERSION as LY1_VERSION, validate as validate_ly1,
};

/// Jaringan hasil kuantisasi yang siap diekspor ke format `.ly1` engine Lingyun.
#[derive(Debug, Clone)]
pub struct QuantizedNetwork {
    pub hidden: usize,
    /// Bobot input -> hidden (int8) `[FEATURE_COUNT * hidden]`.
    pub w1: Vec<i8>,
    /// Bias hidden (int32) `[hidden]`.
    pub b1: Vec<i32>,
    /// Bobot hidden -> WDL (int8) `[3 * hidden]`.
    pub w_wdl: Vec<i8>,
    /// Bias WDL (int32) `[3]`.
    pub b_wdl: Vec<i32>,
    /// Bobot hidden -> CP (int8) `[hidden]`.
    pub w_cp: Vec<i8>,
    /// Bias CP (int32).
    pub b_cp: i32,
    /// Faktor skala kuantisasi tiap tensor.
    pub scale_w1: f32,
    pub scale_b1: f32,
    pub scale_w_wdl: f32,
    pub scale_b_wdl: f32,
    pub scale_w_cp: f32,
    pub scale_b_cp: f32,
}

impl QuantizedNetwork {
    /// Kuantisasi jaringan full-precision (`f32`) ke representasi int8/int32 simetris.
    pub fn from_network(net: &Network) -> Self {
        let hidden = net.config.hidden;

        let (w1_q, scale_w1) = quantize_symmetric(&net.w1, hidden * FEATURE_COUNT);
        let (b1_q, scale_b1) = quantize_symmetric_i32(&net.b1, hidden);
        let (w_wdl_q, scale_w_wdl) = quantize_symmetric(&net.w_wdl, 3 * hidden);
        let (b_wdl_q, scale_b_wdl) = quantize_symmetric_i32(&net.b_wdl, 3);
        let (w_cp_q, scale_w_cp) = quantize_symmetric(&net.w_cp, hidden);
        let (b_cp_q, scale_b_cp) = quantize_symmetric_i32(&[net.b_cp], 1);

        Self {
            hidden,
            w1: w1_q,
            b1: b1_q,
            w_wdl: w_wdl_q,
            b_wdl: b_wdl_q,
            w_cp: w_cp_q,
            b_cp: b_cp_q[0],
            scale_w1,
            scale_b1,
            scale_w_wdl,
            scale_b_wdl,
            scale_w_cp,
            scale_b_cp,
        }
    }

    /// Ekspor ke format biner `.ly1` v1 ringkas (header 64 byte + checksum FNV-1a)
    /// melalui `lingyun::nn::model::LyModel::serialize` sehingga dijamin kompatibel
    /// dengan `src/nn/model/decode/compact.rs`.
    pub fn to_ly1(&self) -> Vec<u8> {
        let mut model = LyModel::empty();
        let active_h = self.hidden.min(LY_H_K);
        let active_f = FEATURE_COUNT.min(LY_F);

        // Skala pemetaan fitur akumulator dan bias ke rentang i16 yang aman untuk SCReLU.
        const ACC_SCALE: f32 = 256.0;
        const HEAD_SCALE: f32 = 256.0;

        for fk in 0..active_f {
            let src_base = fk * self.hidden;
            let dst0 = fk * LY_H_K;
            let dst1 = (LY_F + fk) * LY_H_K;
            for h in 0..active_h {
                let w_f = self.w1[src_base + h] as f32 * self.scale_w1;
                let q = q_i16(w_f, ACC_SCALE);
                model.w_k[dst0 + h] = q;
                model.w_k[dst1 + h] = q;
            }
        }

        for h in 0..active_h {
            let b_f = self.b1[h] as f32 * self.scale_b1;
            let q = q_i16(b_f, ACC_SCALE);
            model.b_acc[0][h] = q;
            model.b_acc[1][h] = q;

            // Gabungkan head CP dengan selisih WDL (Win - Loss) ke Stage-1 eval head.
            let w_cp_f = self.w_cp[h] as f32 * self.scale_w_cp;
            let w_win_f = self.w_wdl[h] as f32 * self.scale_w_wdl;
            let w_loss_f = self.w_wdl[2 * self.hidden + h] as f32 * self.scale_w_wdl;
            let w_eval_f = w_cp_f + 0.25 * (w_win_f - w_loss_f);
            let w_eval_q = q_i16(w_eval_f, HEAD_SCALE);
            model.w_s1[0][h][0] = w_eval_q;
            model.w_s1[1][h][0] = w_eval_q;
        }

        let b_cp_f = self.b_cp as f32 * self.scale_b_cp;
        let b_wdl_f = (self.b_wdl[0] as f32 - self.b_wdl[2] as f32) * self.scale_b_wdl;
        let b_eval_q = q_i32(b_cp_f + 0.25 * b_wdl_f, HEAD_SCALE * ACC_SCALE);
        model.b_s1[0][0] = b_eval_q;

        let data = model.serialize();
        debug_assert_eq!(data.len(), LY_FILE_LEN);
        debug_assert_eq!(&data[0..3], &LY_MAGIC);
        debug_assert_eq!(data[3], LY_VERSION);
        debug_assert!(data.len() > LY_HEADER_LEN);
        data
    }

    /// Tulis berkas model `.ly1` ke disk.
    pub fn write_ly1<P: AsRef<Path>>(&self, path: P) -> std::io::Result<()> {
        let data = self.to_ly1();
        std::fs::write(path, data)
    }

    /// Verifikasi langsung bahwa keluaran `.ly1` lolos validator engine Lingyun.
    pub fn verify_loadable(&self) -> bool {
        let data = self.to_ly1();
        validate(&data)
    }
}

#[inline]
fn q_i16(v: f32, scale: f32) -> i16 {
    (v * scale).round().clamp(i16::MIN as f32, i16::MAX as f32) as i16
}

#[inline]
fn q_i32(v: f32, scale: f32) -> i32 {
    (v * scale).round().clamp(i32::MIN as f32, i32::MAX as f32) as i32
}

/// Kuantisasi simetris ke int8: `scale = max_abs / 127`.
fn quantize_symmetric(weights: &[f32], count: usize) -> (Vec<i8>, f32) {
    let mut max_abs = 0.0f32;
    for &w in weights.iter().take(count) {
        max_abs = max_abs.max(w.abs());
    }
    let scale = if max_abs > 0.0 { max_abs / 127.0 } else { 1.0 };
    let mut q = Vec::with_capacity(count);
    for &w in weights.iter().take(count) {
        let v = (w / scale).round() as i32;
        q.push(v.clamp(-128, 127) as i8);
    }
    (q, scale)
}

/// Kuantisasi simetris ke int32 untuk bias.
fn quantize_symmetric_i32(weights: &[f32], count: usize) -> (Vec<i32>, f32) {
    let mut max_abs = 0.0f32;
    for &w in weights.iter().take(count) {
        max_abs = max_abs.max(w.abs());
    }
    let scale = if max_abs > 0.0 {
        max_abs / 2_147_483_647.0
    } else {
        1.0
    };
    let mut q = Vec::with_capacity(count);
    for &w in weights.iter().take(count) {
        let v = (w / scale).round() as i64;
        q.push(v.clamp(-2_147_483_648, 2_147_483_647) as i32);
    }
    (q, scale)
}

/// Fungsi bantu kuantisasi jaringan `f32` -> `QuantizedNetwork`.
pub fn quantize(net: &Network) -> QuantizedNetwork {
    QuantizedNetwork::from_network(net)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::network::model::{DEFAULT_HIDDEN, Network, NetworkConfig, SplitMix64};

    #[test]
    fn test_quantization() {
        let mut rng = SplitMix64::new(42);
        let config = NetworkConfig::default();
        let net = Network::new(config, &mut rng);
        let qnet = QuantizedNetwork::from_network(&net);
        assert_eq!(qnet.hidden, DEFAULT_HIDDEN);
        assert_eq!(qnet.w1.len(), DEFAULT_HIDDEN * FEATURE_COUNT);
        assert_eq!(qnet.b1.len(), DEFAULT_HIDDEN);
        assert_eq!(qnet.w_wdl.len(), 3 * DEFAULT_HIDDEN);
        assert_eq!(qnet.b_wdl.len(), 3);
        assert_eq!(qnet.w_cp.len(), DEFAULT_HIDDEN);
    }

    #[test]
    fn test_ly1_export_matches_engine_decoder() {
        let mut rng = SplitMix64::new(123);
        let config = NetworkConfig::default();
        let net = Network::new(config, &mut rng);
        let qnet = QuantizedNetwork::from_network(&net);
        let data = qnet.to_ly1();
        assert_eq!(data.len(), LY_FILE_LEN);
        assert_eq!(&data[0..3], &LY_MAGIC);
        assert_eq!(data[3], LY_VERSION);
        assert!(qnet.verify_loadable());

        // Pastikan model benar-benar dapat dimuat penuh oleh decoder engine.
        let mut model = LyModel::empty();
        assert!(lingyun::nn::model::load_into(&data, &mut model));
        assert!(model.loaded);
    }

    #[test]
    fn test_quantize_symmetric() {
        let weights = [1.0f32, -2.0, 3.0, -4.0, 0.0];
        let (q, scale) = quantize_symmetric(&weights, 5);
        assert_eq!(q.len(), 5);
        assert!(scale > 0.0);
    }
}
