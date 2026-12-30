//! Network snapshot serialization, QAT recalibration, and EMA shadow weights.

use crate::FEATURE_COUNT;
use crate::network::model::{Network, NetworkConfig};

/// Soft weight-range clamp for Merlin's `QatRecalibrate` intervention.
pub fn recalibrate_qat(net: &mut Network) {
    let clamp_layer = |weights: &mut [f32]| {
        if weights.is_empty() {
            return;
        }
        let mean_abs: f32 = weights.iter().map(|w| w.abs()).sum::<f32>() / (weights.len() as f32);
        let bound = (mean_abs * 4.5).max(0.25);
        for w in weights.iter_mut() {
            *w = w.clamp(-bound, bound);
        }
    };
    clamp_layer(&mut net.w1);
    clamp_layer(&mut net.w_wdl);
    clamp_layer(&mut net.w_cp);
}

/// Exponential Moving Average (EMA) update: `ema = decay * ema + (1 - decay) * src`.
///
/// Cheap high-impact NNUE trick: smooths stochastic weight jitter before int8 quantization.
pub fn ema_update(ema: &mut Network, src: &Network, decay: f32) {
    let d = decay.clamp(0.0, 0.9999);
    let inv = 1.0 - d;
    for (e, &s) in ema.w1.iter_mut().zip(src.w1.iter()) {
        *e = d * *e + inv * s;
    }
    for (e, &s) in ema.b1.iter_mut().zip(src.b1.iter()) {
        *e = d * *e + inv * s;
    }
    for (e, &s) in ema.w_wdl.iter_mut().zip(src.w_wdl.iter()) {
        *e = d * *e + inv * s;
    }
    for (e, &s) in ema.b_wdl.iter_mut().zip(src.b_wdl.iter()) {
        *e = d * *e + inv * s;
    }
    for (e, &s) in ema.w_cp.iter_mut().zip(src.w_cp.iter()) {
        *e = d * *e + inv * s;
    }
    ema.b_cp = d * ema.b_cp + inv * src.b_cp;
}

/// Serialize full-precision `Network` to compact binary bytes for Merlin `SnapshotSafetyGate`.
pub fn serialize_network(net: &Network) -> Vec<u8> {
    let total_floats = net.param_count();
    let mut out = Vec::with_capacity(8 + total_floats * 4);
    out.extend_from_slice(b"KNET");
    out.extend_from_slice(&(net.config.hidden as u32).to_le_bytes());
    for &v in net
        .w1
        .iter()
        .chain(net.b1.iter())
        .chain(net.w_wdl.iter())
        .chain(net.b_wdl.iter())
        .chain(net.w_cp.iter())
    {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out.extend_from_slice(&net.b_cp.to_le_bytes());
    out
}

/// Deserialize `Network` from bytes stored by Merlin `SnapshotSafetyGate`.
pub fn deserialize_network(bytes: &[u8]) -> Option<Network> {
    if bytes.len() < 8 || &bytes[0..4] != b"KNET" {
        return None;
    }
    let hidden = u32::from_le_bytes(bytes[4..8].try_into().ok()?) as usize;
    let w1_len = hidden * FEATURE_COUNT;
    let b1_len = hidden;
    let w_wdl_len = 3 * hidden;
    let b_wdl_len = 3;
    let w_cp_len = hidden;
    let expected_floats = w1_len + b1_len + w_wdl_len + b_wdl_len + w_cp_len + 1;
    if bytes.len() != 8 + expected_floats * 4 {
        return None;
    }
    let mut off = 8;
    let mut read_vec = |len: usize| -> Vec<f32> {
        let mut v = Vec::with_capacity(len);
        for _ in 0..len {
            let chunk = [bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]];
            v.push(f32::from_le_bytes(chunk));
            off += 4;
        }
        v
    };
    let w1 = read_vec(w1_len);
    let b1 = read_vec(b1_len);
    let w_wdl = read_vec(w_wdl_len);
    let b_wdl = read_vec(b_wdl_len);
    let w_cp = read_vec(w_cp_len);
    let b_cp = f32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]);
    Some(Network {
        config: NetworkConfig { hidden },
        w1,
        b1,
        w_wdl,
        b_wdl,
        w_cp,
        b_cp,
    })
}
