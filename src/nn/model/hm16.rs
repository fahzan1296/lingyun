//! Bobot & utilitas pengindeksan untuk arsitektur stabil `LY-Net v1 (HM16-H1536-PW-OB8)`.
//!
//! Topologi: `(768 x 16 King Buckets, Color-Symmetric + Horizontal Mirror) -> 1536 x 2
//! -> Pairwise ClippedReLU (768 x 2) -> 1 x 8 Output Buckets`.
//! Total berkas `.ly1` v1: `37.776.480` byte (`36,03 MiB`), `18.888.200` parameter.

use super::LyModel;
use super::{LY_F, LY_HEADER_LEN};
use crate::core::types::types::*;

/// Jumlah King Input Buckets (Horizontal-Mirrored) pada mode `LY_FLAG_HM16_PW`.
pub const LY_HM16_KB: usizex = 16;
/// Lebar akumulator per perspektif (kelipatan 32 untuk AVX-512).
pub const LY_HM16_H: usizex = 1536;
/// Jumlah pasangan Pairwise ClippedReLU per perspektif (`1536 / 2 = 768`).
pub const LY_HM16_PAIR: usizex = LY_HM16_H / 2;
/// Jumlah output phase buckets berdasarkan jumlah buah di papan.
pub const LY_HM16_OB: usizex = 8;
/// Skala kuantisasi aktivasi ClippedReLU (`[0, 255]`).
pub const LY_HM16_QA: i32x = 255;
/// Skala kuantisasi bobot output (`w_out`).
pub const LY_HM16_QB: i32x = 64;
/// Skala evaluasi centipawn (cocok dengan `--cp-norm 400.0`).
pub const LY_HM16_SCALE: i32x = 400;
/// Pembagi fixed-point `(QA * QA / 128) * QB = 508 * 64 = 32512` untuk konversi ke centipawn.
pub const LY_HM16_DIV: i64 = ((LY_HM16_QA * LY_HM16_QA) >> 7) as i64 * LY_HM16_QB as i64;

/// Panjang body biner `HM16-H1536-PW-OB8` dalam byte (`37.776.416` byte).
pub const LY_HM16_BODY_LEN: usizex = (LY_HM16_KB * LY_F * LY_HM16_H * 2)
    + (LY_HM16_H * 2)
    + (LY_HM16_OB * 2 * LY_HM16_PAIR * 2)
    + (LY_HM16_OB * 4);

/// Panjang tepat berkas `.ly1` v1 stabil `HM16-H1536-PW-OB8` (`37.776.480` byte / `36,03 MiB`).
pub const LY_FILE_LEN_HM16: usizex = LY_HEADER_LEN + LY_HM16_BODY_LEN;

/// Kontainer bobot terkuantisasi `HM16-H1536-PW-OB8` (dialokasikan di heap hanya bila dipakai).
#[repr(C, align(64))]
pub struct Hm16Weights {
    /// Shared Color-Symmetric FT weights: `[16][768][1536]`.
    pub w_ft: Vec<i16x>,
    /// Shared FT bias: `[1536]`.
    pub b_ft: [i16x; LY_HM16_H],
    /// Output head weights: `[8 output_buckets][2 sides (0=us, 1=them)][768 pairs]`.
    pub w_out: [[[i16x; LY_HM16_PAIR]; 2]; LY_HM16_OB],
    /// Output head bias: `[8]` (dalam skala `LY_HM16_DIV`).
    pub b_out: [i32x; LY_HM16_OB],
}

impl Hm16Weights {
    /// Alokasikan struktur bobot `HM16` kosong di heap.
    pub fn empty() -> Box<Self> {
        Box::new(Self {
            w_ft: vec![0; LY_HM16_KB * LY_F * LY_HM16_H],
            b_ft: [0; LY_HM16_H],
            w_out: [[[0; LY_HM16_PAIR]; 2]; LY_HM16_OB],
            b_out: [0; LY_HM16_OB],
        })
    }

    /// Hitung `(mirror_mask, king_bucket)` untuk perspektif `persp` (`0=Putih`, `1=Hitam`)
    /// dan petak raja `ks` (`0..64`).
    ///
    /// - `mirror_mask` bernilai `7` bila raja di sayap raja (file `e..h`), `0` bila di `a..d`.
    /// - `king_bucket` berada pada `0..16`:
    ///   - Rank 0 (`a1..d1`): `0..3`
    ///   - Rank 1 (`a2..d2`): `4..7`
    ///   - Rank 2–3: `8..11`
    ///   - Rank 4–7: `12..15`
    #[inline(always)]
    pub const fn king_bucket_hm(persp: usizex, ks: usizex) -> (usizex, usizex) {
        let ks_orient = if persp == 0 { ks } else { ks ^ 56 };
        let file = ks_orient & 7;
        let mirror = if file >= 4 { 7 } else { 0 };
        let mf = file ^ mirror; // 0..3
        let rank = ks_orient >> 3; // 0..7
        let kb = if rank == 0 {
            mf
        } else if rank == 1 {
            4 + mf
        } else if rank < 4 {
            8 + (rank - 2) * 2 + (mf >> 1)
        } else {
            12 + ((rank - 4) >> 1) * 2 + (mf >> 1)
        };
        (mirror, kb)
    }

    /// Indeks fitur Color-Symmetric + Horizontal-Mirrored (`0..768`) untuk buah `(pidx, sq)`.
    #[inline(always)]
    pub const fn feature_idx(persp: usizex, mirror: usizex, pidx: usizex, sq: usizex) -> usizex {
        let color = pidx / 6;
        let kind = pidx % 6;
        let rel_color = if color == persp { 0 } else { 1 };
        let sq_orient = (if persp == 0 { sq } else { sq ^ 56 }) ^ mirror;
        (rel_color * 6 + kind) * 64 + sq_orient
    }

    /// Ambil baris bobot FT `[1536]` untuk `(king_bucket, feature_idx)`.
    #[inline(always)]
    pub fn ft_row(&self, kb: usizex, fk: usizex) -> &[i16x; LY_HM16_H] {
        let base = (kb * LY_F + fk) * LY_HM16_H;
        debug_assert!(base + LY_HM16_H <= self.w_ft.len());
        // SAFETY: `kb < 16`, `fk < 768`, dan `w_ft.len() == 16 * 768 * 1536`.
        unsafe { &*(self.w_ft.as_ptr().add(base) as *const [i16x; LY_HM16_H]) }
    }
}

/// Validasi header format `.ly1` HM16 (64 byte, dimensi 16×768×1536×4×8, `q_scale=255`).
/// Dimensi aux (20/24/28) menerima (32,64,32) maupun (0,0,0) dari bobot rilis v1.
#[inline(always)]
fn read_u32_le(data: &[u8x], off: usizex) -> u32x {
    u32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]])
}

/// Validasi buffer `.ly1` HM16: magic, versi, panjang, dimensi, dan checksum FNV-1a.
pub(super) fn validate_hm16(data: &[u8x]) -> boolx {
    if data.len() < LY_HEADER_LEN || data[0..3] != super::LY_MAGIC || data[3] != super::LY_VERSION {
        return FALSE;
    }
    let flags = read_u32_le(data, 48);
    if (flags & super::LY_FLAG_HM16_PW) == 0 {
        return FALSE;
    }
    if data.len() != LY_FILE_LEN_HM16 {
        return FALSE;
    }
    let aux_ok = {
        let t = read_u32_le(data, 20) as usizex;
        let l1 = read_u32_le(data, 24) as usizex;
        let l2 = read_u32_le(data, 28) as usizex;
        (t == super::LY_T_DIM && l1 == super::LY_L1 && l2 == super::LY_L2)
            || (t == 0 && l1 == 0 && l2 == 0)
    };
    let dims_ok = read_u32_le(data, 4) as usizex == LY_FILE_LEN_HM16
        && read_u32_le(data, 8) as usizex == LY_HM16_KB
        && read_u32_le(data, 12) as usizex == LY_F
        && read_u32_le(data, 16) as usizex == LY_HM16_H
        && aux_ok
        && read_u32_le(data, 32) as usizex == LY_HM16_OB
        && read_u32_le(data, 36) == 1
        && read_u32_le(data, 40) == LY_HM16_QA as u32x;
    dims_ok && crate::nn::model::fnv1a_32(&data[LY_HEADER_LEN..]) == read_u32_le(data, 44)
}

/// Muat buffer `.ly1` HM16 ke `model` in place.
pub(super) fn load_hm16(data: &[u8x], model: &mut LyModel) -> boolx {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::position::board::position::Position;
    use crate::nn::accum::FinnyTable;
    use crate::nn::eval::evaluate_cascade;
    use crate::nn::model::{LyModel, load_into, validate};
    use crate::nn::simd::hm16::{pairwise_crelu_dot_1536, pairwise_crelu_dot_1536_scalar};

    #[test]
    fn hm16_king_buckets_and_symmetry() {
        let mut seen = [false; LY_HM16_KB];
        for sq in 0..64 {
            let (m0, kb0) = Hm16Weights::king_bucket_hm(0, sq);
            let (m1, kb1) = Hm16Weights::king_bucket_hm(1, sq ^ 56);
            assert_eq!(m0, m1);
            assert_eq!(kb0, kb1);
            assert!(kb0 < LY_HM16_KB);
            seen[kb0] = true;
        }
        assert!(
            seen.iter().all(|&x| x),
            "all 16 king buckets must be reachable"
        );
    }

    #[test]
    fn hm16_simd_matches_scalar_exact() {
        let mut acc = [0i16; LY_HM16_H];
        let mut w = [0i16; LY_HM16_PAIR];
        for (i, v) in acc.iter_mut().enumerate() {
            *v = ((i as i32 * 37 - 400) % 500 - 100) as i16;
        }
        for (i, v) in w.iter_mut().enumerate() {
            *v = ((i as i32 * 19 - 200) % 300 - 150) as i16;
        }
        assert_eq!(
            pairwise_crelu_dot_1536(&acc, &w),
            pairwise_crelu_dot_1536_scalar(&acc, &w)
        );
    }

    #[test]
    fn hm16_roundtrip_and_delta_refresh() {
        let mut hm = Hm16Weights::empty();
        for (i, v) in hm.b_ft.iter_mut().enumerate() {
            *v = ((i % 97) as i16) - 20;
        }
        for (i, v) in hm.w_ft.iter_mut().enumerate() {
            if i % 113 == 0 {
                *v = ((i % 61) as i16) - 30;
            }
        }
        for (ob, (b_out, w_ob)) in hm.b_out.iter_mut().zip(hm.w_out.iter_mut()).enumerate() {
            *b_out = (ob as i32 - 3) * 100;
            for (side, w_side) in w_ob.iter_mut().enumerate() {
                for (j, v) in w_side.iter_mut().enumerate() {
                    *v = ((j as i32 + ob as i32 * 7 + side as i32) % 41 - 20) as i16;
                }
            }
        }
        let mut m = LyModel::empty();
        m.hm16 = Some(hm);
        m.loaded = TRUE;
        let bytes = m.serialize();
        assert_eq!(bytes.len(), LY_FILE_LEN_HM16);
        assert_eq!(validate(&bytes), TRUE);

        let mut loaded = LyModel::empty();
        assert_eq!(load_into(&bytes, &mut loaded), TRUE);
        assert!(loaded.hm16.is_some());

        // Header rilis v1 menyimpan aux dims 0/0/0; keduanya harus valid.
        let mut release = bytes.clone();
        release[20..32].fill(0);
        assert_eq!(validate(&release), TRUE);
        let mut loaded_release = LyModel::empty();
        assert_eq!(load_into(&release, &mut loaded_release), TRUE);

        let pos1 = Position::new();
        let mut finny_inc = Box::new(FinnyTable::new());
        let mut finny_fresh = Box::new(FinnyTable::new());
        let e1 = evaluate_cascade(&loaded, &mut finny_inc, &pos1, -30000, 30000, 100, 100);
        let mut pos2 = Position::new();
        assert!(crate::core::position::fen::parse(
            &mut pos2,
            b"rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"
        ));
        let e_inc = evaluate_cascade(&loaded, &mut finny_inc, &pos2, -30000, 30000, 100, 100);
        let e_fresh = evaluate_cascade(&loaded, &mut finny_fresh, &pos2, -30000, 30000, 100, 100);
        assert_eq!(e_inc.eval, e_fresh.eval);
        let _ = e1;
    }
}
