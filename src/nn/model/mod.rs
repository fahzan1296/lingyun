//! Model LY-Net v1 dalam format `.ly1` (identitas header `LY1`).
//! Bobot didistribusikan terpisah (GitHub Releases / Hugging Face), tidak
//! di-commit ke source repo.

mod cache;
mod decode;
mod encode;
mod hm16;
#[cfg(test)]
mod tests;

pub use decode::{load_into, validate};
pub use encode::fnv1a_32;
pub use hm16::{
    Hm16Weights, LY_FILE_LEN_HM16, LY_HM16_BODY_LEN, LY_HM16_DIV, LY_HM16_H, LY_HM16_KB,
    LY_HM16_OB, LY_HM16_PAIR, LY_HM16_QA, LY_HM16_QB, LY_HM16_SCALE,
};

use crate::core::types::types::*;

/// Magic identitas model Lingyun 1.
pub const LY_MAGIC: [u8x; 3] = *b"LY1";
/// Versi skema biner `.ly1` saat ini (dibekukan pada 1).
pub const LY_VERSION: u8x = 1;
/// Jumlah zona raja (king bucket) header v1.
pub const LY_KB: usizex = 12;
/// Jumlah King Input Buckets pada mode preview `LY_FLAG_KB4`.
pub const LY_KB4: usizex = 4;
/// Dimensi ruang fitur (12 jenis bidak x 64 petak).
pub const LY_F: usizex = 768;
/// Lebar akumulator per perspektif.
pub const LY_H_K: usizex = 512;
/// Dimensi vektor ancaman papan.
pub const LY_T_DIM: usizex = 32;
/// Lebar lapisan tersembunyi 1.
pub const LY_L1: usizex = 64;
/// Lebar lapisan tersembunyi 2.
pub const LY_L2: usizex = 32;
/// Jumlah zona keluaran fase halus.
pub const LY_PHASE_ZONES: usizex = 4;
/// Jumlah output triple-head (eval, sharpness, uncertainty).
pub const LY_OUT: usizex = 3;
/// Skala kuantisasi aktivasi SCReLU.
pub const LY_Q_SCALE: u32x = 256;
/// Flag header offset 48 (bit 0): bobot memakai shift fixed-point (S1>>16, L1>>6, L2>>6, Head>>12).
pub const LY_FLAG_QSCALED: u32x = 1;
/// Flag header offset 48 (bit 1): mode cepat Bullet-style SCReLU langsung pada akumulator.
pub const LY_FLAG_FAST_SCRELU: u32x = 2;
/// Flag header offset 48 (bit 2): mode cepat SCReLU 8 Output Phase Buckets (VNNI i16).
pub const LY_FLAG_SCRELU_OB8: u32x = 4;
/// Flag header offset 48 (bit 3): 4 King Input Buckets (`KB4`, v1 preview).
pub const LY_FLAG_KB4: u32x = 8;
/// Flag header offset 48 (bit 4): 16 King Buckets HM + Shared FT 1536 + Pairwise CReLU + OB8 (v1 preview).
pub const LY_FLAG_HM16_PW: u32x = 16;

/// Panjang header `.ly1` yang tepat dalam byte.
pub const LY_HEADER_LEN: usizex = 64;

/// Panjang tepat body bobot `.ly1` standar (1 king bucket) dalam byte.
pub const LY_BODY_LEN: usizex = (2 * LY_F * LY_H_K * 2)
    + (2 * LY_H_K * 2)
    + (6 * 64 * 2)
    + (2 * LY_H_K * LY_OUT * 2)
    + (2 * LY_OUT * 4)
    + (LY_T_DIM * LY_OUT * 2)
    + (2 * LY_T_DIM * LY_H_K * 2)
    + (2 * LY_T_DIM * 4)
    + (LY_H_K * LY_L1 * 2)
    + (LY_L1 * 4)
    + (LY_L1 * LY_L2 * 2)
    + (LY_L2 * 4)
    + (LY_L2 * LY_PHASE_ZONES * LY_OUT * 2)
    + (LY_PHASE_ZONES * LY_OUT * 4);

/// Panjang tepat berkas `.ly1` standar (header + body) dalam byte.
pub const LY_FILE_LEN: usizex = LY_HEADER_LEN + LY_BODY_LEN;

/// Tambahan byte untuk 3 King Input Bucket ekstra (bucket 1..3) pada mode `LY_FLAG_KB4`.
pub const LY_KB4_EXTRA_LEN: usizex = (LY_KB4 - 1) * 2 * LY_F * LY_H_K * 2;

/// Panjang tepat berkas `.ly1` v1 preview dengan `LY_FLAG_KB4` (6.437.320 byte / 6,14 MiB).
pub const LY_FILE_LEN_KB4: usizex = LY_FILE_LEN + LY_KB4_EXTRA_LEN;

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
    /// Bitmask dimensi ancaman `ti` yang memiliki bobot `w_film` non-nol per perspektif.
    pub w_film_mask: [u32x; 2],
    /// Bitmask dimensi ancaman `ti` yang memiliki bobot `w_s1_t` non-nol.
    pub w_s1_t_mask: u32x,
    /// Benar bila bobot Stage-1 head sharpness/uncertainty non-nol untuk perspektif ini.
    pub w_s1_aux_nonzero: [boolx; 2],
    /// Pra-jumlah bias FiLM (`sum(b_film[p][0..32])`) per perspektif.
    pub b_film_sum: [i32x; 2],
    /// Bias Stage-1 (2 x 3).
    pub b_s1: [[i32x; LY_OUT]; 2],
    /// Bobot Stage-1 dari vektor ancaman T (T_DIM x OUT).
    pub w_s1_t: [[i16x; LY_OUT]; LY_T_DIM],
    /// Bobot linear Stage-1 dari vektor ancaman T ke head taktis (T_DIM).
    pub w_s1_tactical: [i16x; LY_T_DIM],
    /// Bitmask dimensi ancaman `ti` yang memiliki bobot `w_s1_tactical` non-nol.
    pub w_s1_tactical_mask: u32x,
    /// Bobot head taktis Stage-2 dari aktivasi L2 per zona fase (L2 x PHASE_ZONES).
    pub w_head_tactical: [[i16x; LY_PHASE_ZONES]; LY_L2],
    /// Bias head taktis Stage-2 per zona fase (PHASE_ZONES).
    pub b_head_tactical: [i32x; LY_PHASE_ZONES],
    /// Matriks Affine FiLM gamma/beta (2 x T_DIM x H_K).
    pub w_film: [[[i16x; LY_H_K]; LY_T_DIM]; 2],
    /// Bias Affine FiLM (2 x T_DIM).
    pub b_film: [[i32x; LY_T_DIM]; 2],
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
    /// Benar bila bobot Stage-1/Stage-2 memakai shift fixed-point v1.
    pub q_scaled: boolx,
    /// Benar bila model memakai jalur cepat Bullet-style SCReLU langsung pada akumulator.
    pub fast_screlu: boolx,
    /// Benar bila model memakai jalur cepat SCReLU 8 Output Phase Buckets (`w_ob8_simd`).
    pub screlu_ob8: boolx,
    /// Benar bila model memakai 4 King Input Buckets (`LY_FLAG_KB4`, `w_k` berkapasitas 4x).
    pub kb4: boolx,
    /// Bobot arsitektur preview `HM16-H1536-PW-OB8` (`LY_FLAG_HM16_PW`, 36,03 MiB).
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

    /// Baris bobot fitur untuk `(persp, king_bucket, fk)` yang mendukung 1-bucket maupun KB4.
    #[inline(always)]
    pub fn feature_row_kb(&self, persp: usizex, kb: usizex, fk: usizex) -> &[i16x; LY_H_K] {
        let bucket = if self.kb4 { kb } else { 0 };
        let base = ((bucket * 2 + persp) * LY_F + fk) * LY_H_K;
        debug_assert!(base + LY_H_K <= self.w_k.len());
        // SAFETY: `bucket < 4` saat `kb4` (len = 4*2*LY_F*LY_H_K), atau `0` saat 1-bucket.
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
            w_film_mask: [0; 2],
            w_s1_t_mask: 0,
            w_s1_aux_nonzero: [FALSE; 2],
            b_film_sum: [0; 2],
            w_s1_t: [[0; LY_OUT]; LY_T_DIM],
            w_s1_tactical: [0; LY_T_DIM],
            w_s1_tactical_mask: 0,
            b_s1: [[0; LY_OUT]; 2],
            w_film: [[[0; LY_H_K]; LY_T_DIM]; 2],
            b_film: [[0; LY_T_DIM]; 2],
            w_l1: [[0; LY_L1]; LY_H_K],
            w_l1_pair: Box::new([[0; LY_L1 * 2]; LY_H_K / 2]),
            w_ob8_simd: Box::new([[[0; LY_H_K]; 2]; 8]),
            b_l1: [0; LY_L1],
            w_l2: [[0; LY_L2]; LY_L1],
            w_l2_pair: [[0; LY_L2 * 2]; LY_L1 / 2],
            b_l2: [0; LY_L2],
            w_head: [[[0; LY_OUT]; LY_PHASE_ZONES]; LY_L2],
            b_head: [[0; LY_OUT]; LY_PHASE_ZONES],
            w_head_tactical: [[0; LY_PHASE_ZONES]; LY_L2],
            b_head_tactical: [0; LY_PHASE_ZONES],
            q_scaled: FALSE,
            fast_screlu: FALSE,
            screlu_ob8: FALSE,
            kb4: FALSE,
            hm16: None,
            loaded: FALSE,
        }
    }
}
