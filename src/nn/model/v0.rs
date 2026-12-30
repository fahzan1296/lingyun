//! Loader format `.ly1` v0 (LY-Net v1 final) sesuai spesifikasi teknis model
//! `lingyun-model.ly1`: header 40 byte LE, blok bobot bertumpuk, checksum FNV-1a.
//!
//! Blok: FeatureParams (w_k i8 [12][768][512] + b_k i16 [512]),
//! Stage1Params (w[3][1056] f32 + b[3] + tau_sharp/margin_base/k_sigma),
//! FiLMParams (w_gamma[256][32], b_gamma[256], w_beta[256][32], b_beta[256] f32),
//! L1Params (w[64][512] + b[64]), L2Params (w[32][64] + b[32]),
//! TripleHeadParams (w[4][3][32] + b[4][3]), PSQTParams (mg/eg + mat + alpha_redam).

use super::{LY_F, LY_H_K, LY_OUT, LY_T_DIM, LyModel};
use crate::core::types::types::*;

const V0_HEADER: usizex = 40;
const QUANT: i32x = 2;

fn u32le(data: &[u8x], off: usizex) -> u32x {
    u32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]])
}
fn i32le(data: &[u8x], off: usizex) -> i32x {
    i32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]])
}
fn f32le(data: &[u8x], off: usizex) -> f32 {
    f32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]])
}
fn i16le(data: &[u8x], off: usizex) -> i16x {
    i16::from_le_bytes([data[off], data[off + 1]])
}

fn fnv1a(bytes: &[u8x]) -> u32x {
    let mut h: u32x = 0x811c_9dc5;
    for &b in bytes {
        h ^= b as u32x;
        h = h.wrapping_mul(0x0100_0193);
    }
    h
}

fn q_i16(v: f32) -> i16x {
    (f16r(v) * QUANT as f32).round() as i16x
}
fn q_i32(v: f32) -> i32x {
    (f16r(v) * QUANT as f32).round() as i32x
}

/// Muat berkas `.ly1` v0 ke `model`. Kembali FALSE bila header/checksum/blok tidak sah.
#[allow(clippy::needless_range_loop)]
pub fn load_v0(data: &[u8x], model: &mut LyModel) -> boolx {
    if data.len() < V0_HEADER {
        return FALSE;
    }
    if data[0..4] != [b'L', b'Y', b'1', 0] {
        return FALSE;
    }
    if i32le(data, 4) != 1 {
        return FALSE;
    }
    // Dimensi arsitektur: schema, KB, H_K, T_DIM, L1, L2, Z (F=768 tetap).
    if i32le(data, 8) != 12
        || i32le(data, 12) != 512
        || i32le(data, 16) != 32
        || i32le(data, 20) != 64
        || i32le(data, 24) != 32
        || i32le(data, 28) != 4
    {
        return FALSE;
    }
    let cks = u32le(data, 36);
    let mut blob: Vec<u8x> = Vec::with_capacity(data.len() - 36);
    blob.extend_from_slice(&data[4..36]);
    blob.extend_from_slice(&data[40..]);
    if fnv1a(&blob) != cks {
        return FALSE;
    }

    let f_off: usizex = 40;
    let wk_bytes: usizex = 12 * LY_F * LY_H_K;
    if data.len() < f_off + wk_bytes + 1024 {
        return FALSE;
    }
    // w_k[12][768][512] i8 -> i16 langsung (kuantisasi i8 net).
    model.w_k.resize(12 * LY_F * LY_H_K, 0);
    let mut o: usizex = f_off;
    for b in 0..12 {
        for fk in 0..LY_F {
            let base = (b * LY_F + fk) * LY_H_K;
            for h in 0..LY_H_K {
                model.w_k[base + h] = (data[o] as i8x) as i16x;
                o += 1;
            }
        }
    }
    // b_k[512] i16 -> kedua perspektif (sama untuk kedua perspektif).
    for row in model.b_acc.iter_mut() {
        for h in 0..LY_H_K {
            row[h] = i16le(data, o + 2 * h);
        }
    }

    // Stage1Params
    let s1_off: usizex = 4719656;
    if data.len() < s1_off + 12704 {
        return FALSE;
    }
    // w[3][1056] f32; w[:, 0..1024] == 0 (qsearch bersih) -> w_s1 perspektif nol.
    for persp in model.w_s1.iter_mut() {
        for h in persp.iter_mut() {
            for oo in h.iter_mut() {
                *oo = 0;
            }
        }
    }
    for t in 0..LY_T_DIM {
        for oo in 0..LY_OUT {
            let v = f32le(data, s1_off + (oo * 1056 + 1024 + t) * 4);
            model.w_s1_t[t][oo] = q_i16(v);
        }
    }
    let b_off = s1_off + 3 * 1056 * 4;
    for oo in 0..LY_OUT {
        let v = f32le(data, b_off + oo * 4);
        model.b_s1[0][oo] = q_i32(v);
        model.b_s1[1][oo] = 0;
    }
    let tau_off = b_off + 3 * 4;
    model.v0_tau_sharp = f32le(data, tau_off).round() as i32x;
    model.v0_margin_base = f32le(data, tau_off + 4).round() as i32x;
    model.v0_k_sigma_milli = (f32le(data, tau_off + 8) * 1000.0).round() as i32x;

    // FiLMParams
    let film_off: usizex = 4732360;
    if data.len() < film_off + 67584 {
        return FALSE;
    }
    // w_gamma[256][32] -> w_film[p][ti][256+i] (gamma), w_beta[256][32] -> [0..256] (beta).
    for p in 0..2 {
        for i in 0..256 {
            for t in 0..32 {
                let g = f32le(data, film_off + (i * 32 + t) * 4);
                model.w_film[p][t][256 + i] = q_i16(g);
                let bt = f32le(data, film_off + 32768 + 1024 + (i * 32 + t) * 4);
                model.w_film[p][t][i] = q_i16(bt);
            }
            let bg = f32le(data, film_off + 32768 + i * 4);
            model.v0_b_gamma[p][i] = q_i32(bg);
            let bb = f32le(data, film_off + 32768 + 1024 + 32768 + i * 4);
            model.v0_b_beta[p][i] = q_i32(bb);
        }
    }
    // L1Params
    let l1_off: usizex = 4799944;
    if data.len() < l1_off + 131328 {
        return FALSE;
    }
    for j in 0..64 {
        for i in 0..512 {
            let v = f32le(data, l1_off + (j * 512 + i) * 4);
            model.w_l1[i][j] = q_i16(v);
        }
        model.b_l1[j] = q_i32(f32le(data, l1_off + 64 * 512 * 4 + j * 4));
    }
    // L2Params
    let l2_off: usizex = 4931272;
    if data.len() < l2_off + 8320 {
        return FALSE;
    }
    for j in 0..32 {
        for i in 0..64 {
            let v = f32le(data, l2_off + (j * 64 + i) * 4);
            model.w_l2[i][j] = q_i16(v);
        }
        model.b_l2[j] = q_i32(f32le(data, l2_off + 32 * 64 * 4 + j * 4));
    }
    // TripleHeadParams w[4][3][32] -> w_head[j][z][o]; b[4][3] -> b_head[z][o]
    let th_off: usizex = 4939592;
    if data.len() < th_off + 1600 {
        return FALSE;
    }
    for z in 0..4 {
        for oo in 0..3 {
            for j in 0..32 {
                let v = f32le(data, th_off + (z * 3 + oo) * 32 * 4 + j * 4);
                model.w_head[j][z][oo] = q_i16(v);
            }
            model.b_head[z][oo] = q_i32(f32le(data, th_off + 4 * 3 * 32 * 4 + (z * 3 + oo) * 4));
        }
    }
    // PSQTParams
    let ps_off: usizex = 4941192;
    if data.len() < ps_off + 3136 {
        return FALSE;
    }
    for k in 0..6 {
        for s in 0..64 {
            let mg = f32le(data, ps_off + (k * 64 + s) * 4);
            let eg = f32le(data, ps_off + 6 * 64 * 4 + (k * 64 + s) * 4);
            model.w_psqt[k][s] = q_i16(mg);
            model.w_psqt_eg[k][s] = q_i16(eg);
        }
        let mm = f32le(data, ps_off + 6 * 64 * 4 * 2 + k * 4);
        let me = f32le(data, ps_off + 6 * 64 * 4 * 2 + 6 * 4 + k * 4);
        model.w_mat_mg[k] = q_i16(mm);
        model.w_mat_eg[k] = q_i16(me);
    }
    model.v0_alpha_redam_milli =
        (f32le(data, ps_off + 6 * 64 * 4 * 2 + 6 * 4 * 2) * 1000.0).round() as i32x;

    model.rebuild_simd_cache();
    model.loaded = TRUE;
    TRUE
}

/// Bulatkan f32 ke presisi f16 (1 bit tanda, 5 eksponen, 10 mantissa).
fn f16r(x: f32) -> f32 {
    if x == 0.0 || !x.is_finite() {
        return x;
    }
    let bits = x.to_bits();
    let sign = bits >> 31;
    let mut exp = ((bits >> 23) & 0xff) as i32 - 127;
    let mant = bits & 0x7fffff;
    if exp < -24 {
        return sign as f32 * 0.0; // underflow ke nol
    }
    if exp > 15 {
        return sign as f32 * f32::INFINITY; // overflow
    }
    // Simpan 10 bit mantissa (bit implisit dihilangkan)
    let shift = 23 - 10;
    let guard = (mant >> (shift - 1)) & 1;
    let sticky = (mant & ((1u32 << (shift - 1)) - 1)) != 0;
    let mut m10 = mant >> shift;
    if guard == 1 && (sticky || (m10 & 1) == 1) {
        m10 += 1;
        if m10 == 1024 {
            m10 = 0;
            exp += 1;
        }
    }
    let out: u32x = (sign << 31) | (((exp + 127) as u32x) << 23) | m10;
    f32::from_bits(out)
}
