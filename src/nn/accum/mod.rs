//! Tabel Finny 128 entri (`2 perspektif x 64 petak raja`) + EvalCache 16K entri (L2-resident)
//! untuk LY-Net v1 (Lingyun-1.md §2.1).

mod cache;
mod hm16;
mod refresh;
mod refresh_diff;
#[cfg(test)]
mod tests;

use crate::core::position::board::position::Position;
use crate::core::position::board::square as sq;
use crate::core::types::types::*;
use crate::nn::model::{Hm16Weights, LY_H_K, LY_HM16_H, LyModel};
use crate::nn::simd::{add_i16_512, sub_i16_512};
use cache::{EVAL_CACHE_SIZE, EvalCacheEntry};
use hm16::Hm16FinnyTable;

/// Petak relatif terhadap raja pada koordinat melingkar 8x8, dicerminkan bila perlu.
#[inline(always)]
pub(super) fn rel_sq(mirror: usizex, ks: usizex, s: usizex) -> usizex {
    let (mut f, mut kf) = (s & 7, ks & 7);
    if mirror != 0 {
        f = 7 - f;
        kf = 7 - kf;
    }
    ((((s >> 3) + 8 - (ks >> 3)) & 7) << 3) | ((f + 8 - kf) & 7)
}

/// Kontribusi PSQT bertanda dari satu bidak `(pidx, s)` untuk perspektif `persp` (0=Putih, 1=Hitam).
#[inline(always)]
pub(super) fn psqt_piece_contrib(model: &LyModel, persp: usizex, pidx: usizex, s: usizex) -> i32x {
    let kind = pidx % 6;
    let color = pidx / 6;
    // Tabel `w_psqt` berorientasi Putih: balik `s ^ 56` untuk bidak Hitam,
    // lalu beri tanda negatif bila bidak milik lawan.
    let sq_oriented = if color == 0 { s } else { s ^ 56 };
    // SAFETY: `kind < 6` dan `sq_oriented < 64`.
    let val = unsafe { *model.w_psqt.get_unchecked(kind).get_unchecked(sq_oriented) as i32x };
    if color == persp { val } else { -val }
}

/// Satu entri cache akumulator + snapshot bidak kunci oleh `(persp, king_sq)`.
#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct FinnyEntry {
    /// Nilai akumulator relatif raja yang di-cache (rata 64-byte untuk AVX-512).
    pub acc: [i16x; LY_H_K],
    /// Bitboard bidak yang cocok dengan `acc`.
    pub by_piece: [u64x; sq::PIECE_COUNT],
    /// Skor PSQT mentah (sebelum dibagi 2) dari perspektif `persp`, diperbarui inkremental O(1).
    pub psqt_side: i32x,
    /// Apakah entri ini menyimpan snapshot yang valid.
    pub valid: boolx,
}

impl FinnyEntry {
    /// Buat entri cache kosong, tidak valid.
    pub const fn empty() -> Self {
        Self {
            acc: [0; LY_H_K],
            by_piece: [0; sq::PIECE_COUNT],
            psqt_side: 0,
            valid: FALSE,
        }
    }
}

/// Tabel Finny 128 entri (`2 x 64` petak raja, di heap) + EvalCache 16K entri per worker.
pub struct FinnyTable {
    entries: Box<[[FinnyEntry; 64]; 2]>,
    hm16: Option<Box<Hm16FinnyTable>>,
    eval_cache: Box<[EvalCacheEntry; EVAL_CACHE_SIZE]>,
}

impl Default for FinnyTable {
    fn default() -> Self {
        Self::new()
    }
}

impl FinnyTable {
    /// Buat tabel kosong beserta EvalCache L2-resident di heap.
    pub fn new() -> Self {
        Self {
            entries: Box::new([[FinnyEntry::empty(); 64]; 2]),
            hm16: None,
            eval_cache: Box::new([EvalCacheEntry::empty(); EVAL_CACHE_SIZE]),
        }
    }

    /// Reset seluruh entri Finny dan EvalCache agar dihitung ulang pada evaluasi berikutnya.
    pub fn reset(&mut self) {
        for persp_entries in self.entries.iter_mut() {
            for entry in persp_entries.iter_mut() {
                entry.valid = FALSE;
            }
        }
        if let Some(hm) = self.hm16.as_deref_mut() {
            hm.reset();
        }
        self.eval_cache.fill(EvalCacheEntry::empty());
    }

    /// Tambahkan satu fitur (persp, indeks bidak, petak relatif raja) ke entri via SIMD.
    #[inline(always)]
    pub fn add_feature(
        entry: &mut FinnyEntry,
        model: &LyModel,
        persp: usizex,
        piece_idx: usizex,
        rel: usizex,
    ) {
        let row = model.feature_row(persp, (piece_idx << 6) | rel);
        add_i16_512(&mut entry.acc, row);
    }

    /// Kurangi satu fitur (persp, indeks bidak, petak relatif raja) dari entri via SIMD.
    #[inline(always)]
    pub fn sub_feature(
        entry: &mut FinnyEntry,
        model: &LyModel,
        persp: usizex,
        piece_idx: usizex,
        rel: usizex,
    ) {
        let row = model.feature_row(persp, (piece_idx << 6) | rel);
        sub_i16_512(&mut entry.acc, row);
    }

    /// Ambil referensi mutable entri untuk `(perspektif, king_sq)`.
    #[inline(always)]
    pub fn entry_ks(&mut self, persp: usizex, ks: usizex) -> &mut FinnyEntry {
        // SAFETY: `persp < 2`, `ks < 64`.
        unsafe { self.entries.get_unchecked_mut(persp).get_unchecked_mut(ks) }
    }

    /// Ambil referensi immutable entri untuk `(perspektif, king_sq)`.
    #[inline(always)]
    pub fn entry_ks_ref(&self, persp: usizex, ks: usizex) -> &FinnyEntry {
        // SAFETY: `persp < 2`, `ks < 64`.
        unsafe { self.entries.get_unchecked(persp).get_unchecked(ks) }
    }

    /// Benar jika snapshot entri untuk `(persp, ks)` tidak cocok dengan posisi (perlu segar).
    #[inline(always)]
    pub fn entry_stale_ks(&self, persp: usizex, ks: usizex, pos: &Position) -> boolx {
        let e = self.entry_ks_ref(persp, ks);
        !e.valid || e.by_piece != pos.by_piece
    }

    /// Segarkan akumulator HM16 untuk kedua perspektif `(us, them)` secara inkremental/delta.
    #[inline(always)]
    pub fn refresh_hm16_pair(
        &mut self,
        p_us: usizex,
        ks_us: usizex,
        p_them: usizex,
        ks_them: usizex,
        pos: &Position,
        hm: &Hm16Weights,
    ) -> (&[i16x; LY_HM16_H], &[i16x; LY_HM16_H]) {
        let tbl = self
            .hm16
            .get_or_insert_with(|| Box::new(Hm16FinnyTable::new()));
        let ptr_us = tbl.refresh_and_get(p_us, ks_us, pos, hm) as *const [i16x; LY_HM16_H];
        let ptr_them = tbl.refresh_and_get(p_them, ks_them, pos, hm) as *const [i16x; LY_HM16_H];
        // SAFETY: `p_us != p_them` sehingga kedua slot berada di baris perspektif berbeda.
        unsafe { (&*ptr_us, &*ptr_them) }
    }

    /// Hitung ulang akumulator posisi saat ini untuk kedua perspektif.
    pub fn rebuild(&mut self, pos: &Position, model: &LyModel) {
        self.reset();
        for persp in 0..2 {
            let ks = pos.king_square(persp as u8x);
            if ks != sq::SQ_NONE {
                self.refresh_ks(persp, ks, pos, model);
            }
        }
    }
}
