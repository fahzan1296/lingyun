//! Pemuatan dan validasi buffer `.ly1` untuk format `HM16-H1536-PW-OB8`.

use super::{Hm16Weights, LY_FILE_LEN_HM16, LY_HM16_H, LY_HM16_KB, LY_HM16_OB, LY_HM16_QA};
use crate::core::types::types::*;
use crate::nn::model::{
    LY_F, LY_FLAG_HM16_PW, LY_HEADER_LEN, LY_L1, LY_L2, LY_MAGIC, LY_T_DIM, LY_VERSION, LyModel,
    fnv1a_32,
};

#[inline(always)]
fn read_u32_le(data: &[u8x], off: usizex) -> u32x {
    u32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]])
}

/// Validasi buffer `.ly1` HM16: magic, versi, panjang, dimensi, dan checksum FNV-1a.
/// Dimensi aux (20/24/28) menerima (32,64,32) maupun (0,0,0) dari bobot rilis v1.
pub(crate) fn validate_hm16(data: &[u8x]) -> boolx {
    if data.len() < LY_HEADER_LEN || data[0..3] != LY_MAGIC || data[3] != LY_VERSION {
        return FALSE;
    }
    let flags = read_u32_le(data, 48);
    if (flags & LY_FLAG_HM16_PW) == 0 {
        return FALSE;
    }
    if data.len() != LY_FILE_LEN_HM16 {
        return FALSE;
    }
    let aux_ok = {
        let t = read_u32_le(data, 20) as usizex;
        let l1 = read_u32_le(data, 24) as usizex;
        let l2 = read_u32_le(data, 28) as usizex;
        (t == LY_T_DIM && l1 == LY_L1 && l2 == LY_L2) || (t == 0 && l1 == 0 && l2 == 0)
    };
    let dims_ok = read_u32_le(data, 4) as usizex == LY_FILE_LEN_HM16
        && read_u32_le(data, 8) as usizex == LY_HM16_KB
        && read_u32_le(data, 12) as usizex == LY_F
        && read_u32_le(data, 16) as usizex == LY_HM16_H
        && aux_ok
        && read_u32_le(data, 32) as usizex == LY_HM16_OB
        && read_u32_le(data, 36) == 1
        && read_u32_le(data, 40) == LY_HM16_QA as u32x;
    dims_ok && fnv1a_32(&data[LY_HEADER_LEN..]) == read_u32_le(data, 44)
}

/// Muat buffer `.ly1` HM16 ke `model` in place.
pub(crate) fn load_hm16(data: &[u8x], model: &mut LyModel) -> boolx {
    let mut hm = Hm16Weights::empty();
    let mut off: usizex = LY_HEADER_LEN;
    // w_ft: [16][768][1536] i16
    for kb in 0..LY_HM16_KB {
        for fk in 0..LY_F {
            let base = (kb * LY_F + fk) * LY_HM16_H;
            read_i16(data, &mut off, &mut hm.w_ft[base..base + LY_HM16_H]);
        }
    }
    // b_ft: [1536] i16
    read_i16(data, &mut off, &mut hm.b_ft);
    // w_out: [8][2][768] i16
    for ob_row in hm.w_out.iter_mut() {
        for side_row in ob_row.iter_mut() {
            read_i16(data, &mut off, side_row);
        }
    }
    // b_out: [8] i32
    read_i32(data, &mut off, &mut hm.b_out);
    debug_assert_eq!(off, LY_FILE_LEN_HM16);
    model.hm16 = Some(hm);
    model.loaded = TRUE;
    TRUE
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
