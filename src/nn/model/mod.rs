//! Model LY-Net v1 dalam format `.ly1` (identitas header `LY1`).
//! Bobot didistribusikan terpisah (GitHub Releases / Hugging Face), tidak
//! di-commit ke source repo.

mod cache;
mod consts;
mod decode;
mod encode;
mod hm16;
#[cfg(test)]
mod tests;

pub use consts::{
    LY_BODY_LEN, LY_F, LY_FILE_LEN, LY_FILE_LEN_KB4, LY_FLAG_FAST_SCRELU, LY_FLAG_HM16_PW,
    LY_FLAG_KB4, LY_FLAG_QSCALED, LY_FLAG_SCRELU_OB8, LY_H_K, LY_HEADER_LEN, LY_KB, LY_KB4,
    LY_KB4_EXTRA_LEN, LY_L1, LY_L2, LY_MAGIC, LY_OUT, LY_PHASE_ZONES, LY_Q_SCALE, LY_T_DIM,
    LY_VERSION,
};
pub use decode::{load_into, validate};
pub use encode::fnv1a_32;
pub use hm16::{
    Hm16Weights, LY_FILE_LEN_HM16, LY_HM16_BODY_LEN, LY_HM16_DIV, LY_HM16_H, LY_HM16_KB,
    LY_HM16_OB, LY_HM16_PAIR, LY_HM16_QA, LY_HM16_QB, LY_HM16_SCALE,
};

use crate::core::types::types::*;

/// Kontainer bobot LY-Net v1 terkuantisasi (dialokasikan sekali di heap).
#[repr(C, align(64))]
pub struct LyModel {
    /// Bobot fitur akumulator relatif raja per perspektif (1 atau 4 king buckets x 2 x F x H_K).
    pub w_k: Vec<i16x>,
    /// Bias akumulator per perspektif (2 x H_K).
    pub b_acc: [[i16x; LY_H_K]; 2],
    /// Tabel PSQT (6 jenis x 64 petak).
    pub w_psqt: [[i16x; 64]; 6],
    /// Bobot Stage-1 (2 x H_K x 3 output).
    pub w_s1: [[[i16x; LY_OUT]; LY_H_K]; 2],
    /// Cache transpos `w_s1` berlayout kontigu `[2][3][H_K]` untuk dot product SIMD Stage-1.
    pub w_s1_simd: [[[i16x; LY_H_K]; LY_OUT]; 2],
    /// Lapisan L1 (512 aktivasi berpasangan -> 64).
    pub w_l1: [[i16x; LY_L1]; LY_H_K],
    /// Cache bobot L1 berpasangan `[256][128]` untuk `_mm512_madd_epi16` / `_mm256_madd_epi16`.
    pub w_l1_pair: Box<[[i16x; LY_L1 * 2]; LY_H_K / 2]>,
    /// Cache kontigu 8 output bucket fase `[8][2][H_K]` untuk mode `LY_FLAG_SCRELU_OB8`.
    pub w_ob8_simd: Box<[[[i16x; LY_H_K]; 2]; 8]>,
    /// Bias L1 (64).
    pub b_l1: [i32x; LY_L1],
    /// Lapisan L2 (64 -> 32).
    pub w_l2: [[i16x; LY_L2]; LY_L1],
    /// Cache bobot L2 berpasangan `[32][64]` untuk `_mm512_madd_epi16` / `_mm256_madd_epi16`.
    pub w_l2_pair: [[i16x; LY_L2 * 2]; LY_L1 / 2],
    /// Bias L2 (32).
    pub b_l2: [i32x; LY_L2],
    /// Bobot triple-head (32 -> 3 x 4 zona).
    pub w_head: [[[i16x; LY_OUT]; LY_PHASE_ZONES]; LY_L2],
    /// Bias triple-head (4 zona x 3).
    pub b_head: [[i32x; LY_OUT]; LY_PHASE_ZONES],
    /// Bobot arsitektur stabil `HM16-H1536-PW-OB8` (`LY_FLAG_HM16_PW`, 36,03 MiB).
    pub hm16: Option<Box<Hm16Weights>>,
    /// Apakah model berhasil dimuat dan valid.
    pub loaded: boolx,
}

impl LyModel {
    /// Petakan petak raja `ks` (0..64) pada perspektif `persp` (0=Putih, 1=Hitam) ke bucket `0..4`:
    /// - `0`: Sayap menteri belakang (rank 0..1, file 0..3)
    /// - `1`: Sayap raja belakang (rank 0..1, file 4..7)
    /// - `2`: Tengah papan bawah (rank 2..3, file 0..7)
    /// - `3`: Maju / endgame (rank 4..7, file 0..7)
    #[inline(always)]
    pub const fn king_bucket(persp: usizex, ks: usizex) -> usizex {
        let oriented = if persp == 0 { ks } else { ks ^ 56 };
        let rank = oriented >> 3;
        let file = oriented & 7;
        if rank < 2 {
            if file < 4 { 0 } else { 1 }
        } else if rank < 4 {
            2
        } else {
            3
        }
    }

    /// Baris bobot fitur untuk satu perspektif dan indeks fitur (bucket 0).
    #[inline(always)]
    pub fn feature_row(&self, persp: usizex, fk: usizex) -> &[i16x; LY_H_K] {
        let base = (persp * LY_F + fk) * LY_H_K;
        debug_assert!(base + LY_H_K <= self.w_k.len());
        // SAFETY: `persp < 2`, `fk < LY_F` (768), dan `w_k.len() >= 2 * LY_F * LY_H_K`.
        unsafe { &*(self.w_k.as_ptr().add(base) as *const [i16x; LY_H_K]) }
    }

    /// Baris bobot fitur untuk `(persp, king_bucket, fk)`.
    #[inline(always)]
    pub fn feature_row_kb(&self, _persp: usizex, _kb: usizex, fk: usizex) -> &[i16x; LY_H_K] {
        let base = fk * LY_H_K;
        debug_assert!(base + LY_H_K <= self.w_k.len());
        // SAFETY: `fk < LY_F` (768), dan `w_k.len() >= 2 * LY_F * LY_H_K`.
        unsafe { &*(self.w_k.as_ptr().add(base) as *const [i16x; LY_H_K]) }
    }

    /// Buat model kosong, tidak valid.
    pub fn empty() -> Self {
        Self {
            w_k: vec![0; 2 * LY_F * LY_H_K],
            b_acc: [[0; LY_H_K]; 2],
            w_psqt: [[0; 64]; 6],
            w_s1: [[[0; LY_OUT]; LY_H_K]; 2],
            w_s1_simd: [[[0; LY_H_K]; LY_OUT]; 2],
            w_l1: [[0; LY_L1]; LY_H_K],
            w_l1_pair: Box::new([[0; LY_L1 * 2]; LY_H_K / 2]),
            w_ob8_simd: Box::new([[[0; LY_H_K]; 2]; 8]),
            b_l1: [0; LY_L1],
            w_l2: [[0; LY_L2]; LY_L1],
            w_l2_pair: [[0; LY_L2 * 2]; LY_L1 / 2],
            b_l2: [0; LY_L2],
            w_head: [[[0; LY_OUT]; LY_PHASE_ZONES]; LY_L2],
            b_head: [[0; LY_OUT]; LY_PHASE_ZONES],
            hm16: None,
            loaded: FALSE,
        }
    }
}
