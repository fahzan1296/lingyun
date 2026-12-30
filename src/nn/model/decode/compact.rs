//! Validasi dan deserialisasi format `.ly1` v1 (standar 1,72 MB & preview KB4 6,14 MB, checksum FNV-1a).

use crate::core::types::types::*;
use crate::nn::model::{
    Hm16Weights, LY_F, LY_FILE_LEN, LY_FILE_LEN_HM16, LY_FILE_LEN_KB4, LY_FLAG_FAST_SCRELU,
    LY_FLAG_HM16_PW, LY_FLAG_KB4, LY_FLAG_QSCALED, LY_FLAG_SCRELU_OB8, LY_H_K, LY_HEADER_LEN,
    LY_HM16_H, LY_HM16_KB, LY_HM16_OB, LY_HM16_QA, LY_KB, LY_KB4, LY_L1, LY_L2, LY_MAGIC, LY_OUT,
    LY_PHASE_ZONES, LY_Q_SCALE, LY_T_DIM, LY_VERSION, LyModel, fnv1a_32,
};

#[inline(always)]
fn read_u32_le(data: &[u8x], off: usizex) -> u32x {
    u32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]])
}

fn read_i16(data: &[u8x], off: &mut usizex, dst: &mut [i16x]) {
    for d in dst.iter_mut() {
        *d = i16::from_le_bytes([data[*off], data[*off + 1]]);
        *off += 2;
    }
}

fn read_i32(data: &[u8x], off: &mut usizex, dst: &mut [i32x]) {
    for d in dst.iter_mut() {
        *d = i32::from_le_bytes([data[*off], data[*off + 1], data[*off + 2], data[*off + 3]]);
        *off += 4;
    }
}

/// Validasi format `.ly1` v1 standar (`LY_FILE_LEN`) maupun KB4 preview (`LY_FILE_LEN_KB4`).
pub(super) fn validate_compact(data: &[u8x]) -> boolx {
    if data.len() < LY_HEADER_LEN || data[0..3] != LY_MAGIC || data[3] != LY_VERSION {
        return FALSE;
    }
    let flags = read_u32_le(data, 48);
    if (flags & LY_FLAG_HM16_PW) != 0 {
        if data.len() != LY_FILE_LEN_HM16 {
            return FALSE;
        }
        let dims_ok = read_u32_le(data, 4) as usizex == LY_FILE_LEN_HM16
            && read_u32_le(data, 8) as usizex == LY_HM16_KB
            && read_u32_le(data, 12) as usizex == LY_F
            && read_u32_le(data, 16) as usizex == LY_HM16_H
            && read_u32_le(data, 32) as usizex == LY_HM16_OB
            && read_u32_le(data, 36) == 1
            && read_u32_le(data, 40) == LY_HM16_QA as u32x;
        return dims_ok && fnv1a_32(&data[LY_HEADER_LEN..]) == read_u32_le(data, 44);
    }
    let expected_len = if (flags & LY_FLAG_KB4) != 0 {
        LY_FILE_LEN_KB4
    } else {
        LY_FILE_LEN
    };
    if data.len() != expected_len {
        return FALSE;
    }
    let dims_ok = read_u32_le(data, 4) as usizex == expected_len
        && read_u32_le(data, 8) as usizex == LY_KB
        && read_u32_le(data, 12) as usizex == LY_F
        && read_u32_le(data, 16) as usizex == LY_H_K
        && read_u32_le(data, 20) as usizex == LY_T_DIM
        && read_u32_le(data, 24) as usizex == LY_L1
        && read_u32_le(data, 28) as usizex == LY_L2
        && read_u32_le(data, 32) as usizex == LY_PHASE_ZONES
        && read_u32_le(data, 36) as usizex == LY_OUT
        && read_u32_le(data, 40) == LY_Q_SCALE;
    dims_ok && fnv1a_32(&data[LY_HEADER_LEN..]) == read_u32_le(data, 44)
}

/// Parse buffer `.ly1` v1 (standar atau KB4) ke `model` in place.
pub(super) fn load_compact(data: &[u8x], model: &mut LyModel) -> boolx {
    let flags = read_u32_le(data, 48);
    if (flags & LY_FLAG_HM16_PW) != 0 {
        let mut hm = Hm16Weights::empty();
        let mut off: usizex = LY_HEADER_LEN;
        read_i16(data, &mut off, &mut hm.w_ft);
        read_i16(data, &mut off, &mut hm.b_ft);
        for ob_row in hm.w_out.iter_mut() {
            for side_row in ob_row.iter_mut() {
                read_i16(data, &mut off, side_row);
            }
        }
        read_i32(data, &mut off, &mut hm.b_out);
        debug_assert_eq!(off, LY_FILE_LEN_HM16);
        model.hm16 = Some(hm);
        model.q_scaled = FALSE;
        model.fast_screlu = FALSE;
        model.screlu_ob8 = TRUE;
        model.kb4 = FALSE;
        model.loaded = TRUE;
        return TRUE;
    }
    let kb4 = (flags & LY_FLAG_KB4) != 0;
    let bucket_stride = 2 * LY_F * LY_H_K;
    let wk_len = if kb4 {
        LY_KB4 * bucket_stride
    } else {
        bucket_stride
    };
    if model.w_k.len() != wk_len {
        model.w_k.resize(wk_len, 0);
    }
    let mut off: usizex = LY_HEADER_LEN;
    for p in 0..2 {
        for fk in 0..LY_F {
            let base = (p * LY_F + fk) * LY_H_K;
            read_i16(data, &mut off, &mut model.w_k[base..base + LY_H_K]);
        }
    }
    for b_row in model.b_acc.iter_mut() {
        read_i16(data, &mut off, b_row);
    }
    for k_row in model.w_psqt.iter_mut() {
        read_i16(data, &mut off, k_row);
    }
    for p_row in model.w_s1.iter_mut() {
        for h_row in p_row.iter_mut() {
            read_i16(data, &mut off, h_row);
        }
    }
    for b_row in model.b_s1.iter_mut() {
        read_i32(data, &mut off, b_row);
    }
    for t_row in model.w_s1_t.iter_mut() {
        read_i16(data, &mut off, t_row);
    }
    for p_row in model.w_film.iter_mut() {
        for t_row in p_row.iter_mut() {
            read_i16(data, &mut off, t_row);
        }
    }
    for b_row in model.b_film.iter_mut() {
        read_i32(data, &mut off, b_row);
    }
    for h_row in model.w_l1.iter_mut() {
        read_i16(data, &mut off, h_row);
    }
    read_i32(data, &mut off, &mut model.b_l1);
    for h_row in model.w_l2.iter_mut() {
        read_i16(data, &mut off, h_row);
    }
    read_i32(data, &mut off, &mut model.b_l2);
    for l_row in model.w_head.iter_mut() {
        for z_row in l_row.iter_mut() {
            read_i16(data, &mut off, z_row);
        }
    }
    for z_row in model.b_head.iter_mut() {
        read_i32(data, &mut off, z_row);
    }
    debug_assert_eq!(off, LY_FILE_LEN);
    if kb4 {
        for kb in 1..LY_KB4 {
            let start = kb * bucket_stride;
            read_i16(data, &mut off, &mut model.w_k[start..start + bucket_stride]);
        }
        debug_assert_eq!(off, LY_FILE_LEN_KB4);
    }
    model.q_scaled = (flags & LY_FLAG_QSCALED) != 0;
    model.fast_screlu = (flags & LY_FLAG_FAST_SCRELU) != 0;
    model.screlu_ob8 = (flags & LY_FLAG_SCRELU_OB8) != 0;
    model.kb4 = kb4;
    model.hm16 = None;
    model.rebuild_simd_cache();
    model.loaded = TRUE;
    TRUE
}
