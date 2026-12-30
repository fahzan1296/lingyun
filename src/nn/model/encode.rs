//! Serialisasi biner `.ly1` v1 (standar 1,72 MB & preview KB4 6,14 MB) dan checksum FNV-1a 32-bit.

use super::{
    LY_F, LY_FILE_LEN, LY_FILE_LEN_HM16, LY_FLAG_HM16_PW, LY_FLAG_SCRELU_OB8, LY_H_K,
    LY_HEADER_LEN, LY_HM16_H, LY_HM16_KB, LY_HM16_OB, LY_HM16_QA, LY_KB, LY_L1, LY_L2, LY_MAGIC,
    LY_OUT, LY_PHASE_ZONES, LY_Q_SCALE, LY_T_DIM, LY_VERSION, LyModel,
};
use crate::core::types::types::*;

/// Hitung checksum FNV-1a 32-bit deterministik untuk verifikasi integritas body `.ly1`.
pub fn fnv1a_32(bytes: &[u8x]) -> u32x {
    let mut hash: u32x = 0x811c_9dc5;
    for &b in bytes {
        hash ^= b as u32x;
        hash = hash.wrapping_mul(0x0100_0193);
    }
    hash
}

#[inline(always)]
pub(super) fn write_u32(dst: &mut [u8x], off: usizex, v: u32x) {
    dst[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

fn write_i16_slice(dst: &mut [u8x], off: &mut usizex, src: &[i16x]) {
    for &v in src {
        dst[*off..*off + 2].copy_from_slice(&v.to_le_bytes());
        *off += 2;
    }
}

fn write_i32_slice(dst: &mut [u8x], off: &mut usizex, src: &[i32x]) {
    for &v in src {
        dst[*off..*off + 4].copy_from_slice(&v.to_le_bytes());
        *off += 4;
    }
}

impl LyModel {
    /// Serialisasi bobot model ke buffer biner `.ly1` v1 lengkap dengan checksum.
    pub fn serialize(&self) -> Vec<u8x> {
        if let Some(hm) = self.hm16.as_deref() {
            let total_len = LY_FILE_LEN_HM16;
            let mut out = vec![0u8; total_len];
            out[0..3].copy_from_slice(&LY_MAGIC);
            out[3] = LY_VERSION;
            write_u32(&mut out, 4, total_len as u32x);
            write_u32(&mut out, 8, LY_HM16_KB as u32x);
            write_u32(&mut out, 12, LY_F as u32x);
            write_u32(&mut out, 16, LY_HM16_H as u32x);
            write_u32(&mut out, 20, LY_T_DIM as u32x);
            write_u32(&mut out, 24, LY_L1 as u32x);
            write_u32(&mut out, 28, LY_L2 as u32x);
            write_u32(&mut out, 32, LY_HM16_OB as u32x);
            write_u32(&mut out, 36, 1);
            write_u32(&mut out, 40, LY_HM16_QA as u32x);
            write_u32(&mut out, 48, LY_FLAG_HM16_PW | LY_FLAG_SCRELU_OB8);
            let mut off = LY_HEADER_LEN;
            write_i16_slice(&mut out, &mut off, &hm.w_ft);
            write_i16_slice(&mut out, &mut off, &hm.b_ft);
            for ob_row in &hm.w_out {
                for side_row in ob_row {
                    write_i16_slice(&mut out, &mut off, side_row);
                }
            }
            write_i32_slice(&mut out, &mut off, &hm.b_out);
            debug_assert_eq!(off, LY_FILE_LEN_HM16);
            let csum = fnv1a_32(&out[LY_HEADER_LEN..]);
            write_u32(&mut out, 44, csum);
            return out;
        }
        let total_len = LY_FILE_LEN;
        let mut out = vec![0u8; total_len];
        out[0..3].copy_from_slice(&LY_MAGIC);
        out[3] = LY_VERSION;
        write_u32(&mut out, 4, total_len as u32x);
        write_u32(&mut out, 8, LY_KB as u32x);
        write_u32(&mut out, 12, LY_F as u32x);
        write_u32(&mut out, 16, LY_H_K as u32x);
        write_u32(&mut out, 20, LY_T_DIM as u32x);
        write_u32(&mut out, 24, LY_L1 as u32x);
        write_u32(&mut out, 28, LY_L2 as u32x);
        write_u32(&mut out, 32, LY_PHASE_ZONES as u32x);
        write_u32(&mut out, 36, LY_OUT as u32x);
        write_u32(&mut out, 40, LY_Q_SCALE);
        let mut off = LY_HEADER_LEN;
        for p in 0..2 {
            for fk in 0..LY_F {
                let base = (p * LY_F + fk) * LY_H_K;
                write_i16_slice(&mut out, &mut off, &self.w_k[base..base + LY_H_K]);
            }
        }
        for b_row in &self.b_acc {
            write_i16_slice(&mut out, &mut off, b_row);
        }
        for k_row in &self.w_psqt {
            write_i16_slice(&mut out, &mut off, k_row);
        }
        for p_row in &self.w_s1 {
            for h_row in p_row {
                write_i16_slice(&mut out, &mut off, h_row);
            }
        }
        for h_row in &self.w_l1 {
            write_i16_slice(&mut out, &mut off, h_row);
        }
        write_i32_slice(&mut out, &mut off, &self.b_l1);
        for h_row in &self.w_l2 {
            write_i16_slice(&mut out, &mut off, h_row);
        }
        write_i32_slice(&mut out, &mut off, &self.b_l2);
        for l_row in &self.w_head {
            for z_row in l_row {
                write_i16_slice(&mut out, &mut off, z_row);
            }
        }
        for z_row in &self.b_head {
            write_i32_slice(&mut out, &mut off, z_row);
        }
        debug_assert_eq!(off, LY_FILE_LEN);

        let csum = fnv1a_32(&out[LY_HEADER_LEN..]);
        write_u32(&mut out, 44, csum);
        out
    }
}
