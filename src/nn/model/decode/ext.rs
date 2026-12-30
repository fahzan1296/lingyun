//! Validasi dan pemuatan format `.ly1` v1 penuh (`lingyun-model.ly1`, 4.944.328 byte):
//! header 40 byte, `w_k` `[12][768][512]` `i8`, `b_acc` `[512]` `i16`, bobot Stage-1/FiLM/L1/L2/Head `f32`,
//! serta tabel PSQT MG/EG dan nilai material `f32`.

use crate::core::types::types::*;
use crate::nn::model::{
    LY_F, LY_H_K, LY_KB, LY_L1, LY_L2, LY_MAGIC, LY_OUT, LY_PHASE_ZONES, LY_T_DIM, LyModel,
};

/// Panjang tepat berkas `.ly1` format penuh (`lingyun-model.ly1`).
const LY_EXT_FILE_LEN: usizex = 4_944_328;
const EXT_HEADER_LEN: usizex = 40;
const OFF_WK: usizex = EXT_HEADER_LEN;
const OFF_B_ACC: usizex = OFF_WK + LY_KB * LY_F * LY_H_K;
const OFF_S1: usizex = OFF_B_ACC + LY_H_K * 2;
const OFF_B_S1: usizex = OFF_S1 + LY_OUT * (2 * LY_H_K + LY_T_DIM) * 4;
const OFF_W_FILM: usizex = 4_732_376;
const OFF_B_FILM: usizex = OFF_W_FILM + LY_T_DIM * LY_H_K * 4;
const OFF_W_L1: usizex = OFF_B_FILM + LY_H_K * 4;
const OFF_B_L1: usizex = OFF_W_L1 + LY_H_K * LY_L1 * 4;
const OFF_W_L2: usizex = OFF_B_L1 + LY_L1 * 4;
const OFF_B_L2: usizex = OFF_W_L2 + LY_L1 * LY_L2 * 4;
const OFF_W_HEAD: usizex = OFF_B_L2 + LY_L2 * 4;
const OFF_B_HEAD: usizex = OFF_W_HEAD + LY_PHASE_ZONES * LY_OUT * LY_L2 * 4;
const OFF_MG_PSQT: usizex = OFF_B_HEAD + LY_PHASE_ZONES * LY_OUT * 4;
const OFF_MG_MAT: usizex = OFF_MG_PSQT + 2 * 6 * 64 * 4;

#[inline(always)]
fn read_u32_le(data: &[u8x], off: usizex) -> u32x {
    u32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]])
}

#[inline(always)]
fn read_f32_le(data: &[u8x], off: usizex) -> f32 {
    f32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]])
}

#[inline(always)]
fn q_i16(v: f32, scale: f32) -> i16x {
    (v * scale).round().clamp(i16::MIN as f32, i16::MAX as f32) as i16x
}

#[inline(always)]
fn q_i32(v: f32, scale: f32) -> i32x {
    (v * scale).round().clamp(i32::MIN as f32, i32::MAX as f32) as i32x
}

/// Validasi header format `.ly1` penuh (40 byte, dimensi 12×512×32×64×32×4, `q_scale=128.0`).
pub(super) fn validate_ext(data: &[u8x]) -> boolx {
    if data.len() != LY_EXT_FILE_LEN || data[0..3] != LY_MAGIC || data[3] != 0 {
        return FALSE;
    }
    let q_scale = read_f32_le(data, 32);
    read_u32_le(data, 4) == 1
        && read_u32_le(data, 8) as usizex == LY_KB
        && read_u32_le(data, 12) as usizex == LY_H_K
        && read_u32_le(data, 16) as usizex == LY_T_DIM
        && read_u32_le(data, 20) as usizex == LY_L1
        && read_u32_le(data, 24) as usizex == LY_L2
        && read_u32_le(data, 28) as usizex == LY_PHASE_ZONES
        && q_scale.is_finite()
        && q_scale > 0.0
}

/// Konversi model `.ly1` penuh (`i8`/`f32`) ke representasi kuantisasi SIMD `LyModel`.
pub(super) fn load_ext(data: &[u8x], model: &mut LyModel) -> boolx {
    if !validate_ext(data) {
        return FALSE;
    }
    *model = LyModel::empty();
    let wk_scale: i16x = 1;

    // Proyeksi bobot akumulator king bucket 0 (i8) -> i16 untuk kedua perspektif.
    for fk in 0..LY_F {
        let (src, dst0, dst1) = (OFF_WK + fk * LY_H_K, fk * LY_H_K, (LY_F + fk) * LY_H_K);
        for h in 0..LY_H_K {
            let v = (data[src + h] as i8) as i16x * wk_scale;
            model.w_k[dst0 + h] = v;
            model.w_k[dst1 + h] = v;
        }
    }
    for h in 0..LY_H_K {
        let b = i16::from_le_bytes([data[OFF_B_ACC + h * 2], data[OFF_B_ACC + h * 2 + 1]]);
        model.b_acc[0][h] = b.saturating_mul(wk_scale);
        model.b_acc[1][h] = b.saturating_mul(wk_scale);
    }

    // Stage-1 heads (`eval`, `sharpness`, `uncertainty`) dan bobot ancaman `w_s1_t`.
    for out_i in 0..LY_OUT {
        let head_off = OFF_S1 + out_i * (2 * LY_H_K + LY_T_DIM) * 4;
        for (p, p_row) in model.w_s1.iter_mut().enumerate() {
            for (h, h_row) in p_row.iter_mut().enumerate() {
                h_row[out_i] = q_i16(read_f32_le(data, head_off + (p * LY_H_K + h) * 4), 1.0);
            }
        }
        let t_off = head_off + 2 * LY_H_K * 4;
        for (ti, t_row) in model.w_s1_t.iter_mut().enumerate() {
            t_row[out_i] = q_i16(read_f32_le(data, t_off + ti * 4), 1.0);
        }
        model.b_s1[0][out_i] = q_i32(read_f32_le(data, OFF_B_S1 + out_i * 4), 1.0);
    }

    // Affine FiLM, L1 (512->64), L2 (64->32), dan Triple-Head (4 zona x 3 output).
    for ti in 0..LY_T_DIM {
        for h in 0..LY_H_K {
            let v = q_i16(read_f32_le(data, OFF_W_FILM + (ti * LY_H_K + h) * 4), 1.0);
            model.w_film[0][ti][h] = v;
            model.w_film[1][ti][h] = v;
        }
    }
    for (h, h_row) in model.w_l1.iter_mut().enumerate() {
        for (j, slot) in h_row.iter_mut().enumerate() {
            *slot = q_i16(read_f32_le(data, OFF_W_L1 + (h * LY_L1 + j) * 4), 1.0);
        }
    }
    for (j, b_slot) in model.b_l1.iter_mut().enumerate() {
        *b_slot = q_i32(read_f32_le(data, OFF_B_L1 + j * 4), 1.0);
        for (k, w_slot) in model.w_l2[j].iter_mut().enumerate() {
            *w_slot = q_i16(read_f32_le(data, OFF_W_L2 + (j * LY_L2 + k) * 4), 1.0);
        }
    }
    for (k, b_slot) in model.b_l2.iter_mut().enumerate() {
        *b_slot = q_i32(read_f32_le(data, OFF_B_L2 + k * 4), 1.0);
    }
    for z in 0..LY_PHASE_ZONES {
        for o in 0..LY_OUT {
            for (k, h_row) in model.w_head.iter_mut().enumerate() {
                let off = OFF_W_HEAD + ((z * LY_OUT + o) * LY_L2 + k) * 4;
                h_row[z][o] = q_i16(read_f32_le(data, off), 1.0);
            }
            model.b_head[z][o] = q_i32(read_f32_le(data, OFF_B_HEAD + (z * LY_OUT + o) * 4), 1.0);
        }
    }

    // PSQT MG + nilai material MG dikalibrasi 2.0 karena `evaluate_cascade` membagi `psqt_side / 2`.
    for (kind, k_row) in model.w_psqt.iter_mut().enumerate() {
        let mat = read_f32_le(data, OFF_MG_MAT + kind * 4);
        for (s, slot) in k_row.iter_mut().enumerate() {
            *slot = q_i16(
                read_f32_le(data, OFF_MG_PSQT + (kind * 64 + s) * 4) + mat,
                2.0,
            );
        }
    }
    model.rebuild_simd_cache();
    model.loaded = TRUE;
    TRUE
}
