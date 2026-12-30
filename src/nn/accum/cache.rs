//! EvalCache 16K entri (L2-resident, 256 KB) untuk transposisi & re-search tanpa evaluasi ulang.

use super::FinnyTable;
use crate::core::types::types::*;
use crate::nn::eval::EvalOut;

/// Ukuran cache evaluasi statis per worker (pangkat 2; 16,384 x 32 byte = 512 KB, L2-friendly).
pub(super) const EVAL_CACHE_SIZE: usizex = 16_384;
const EVAL_CACHE_MASK: usizex = EVAL_CACHE_SIZE - 1;

/// Bit penanda pada `sharp` untuk membedakan hasil Stage-2 (berlaku untuk semua window)
/// dari hasil Stage-1 early-exit (hanya berlaku bila memenuhi ambang window saat ini).
const CACHE_DEEP_BIT: i16x = 0x4000;
const CACHE_VAL_MASK: i16x = 0x0FFF;

/// Satu entri cache evaluasi statis 32 byte (termasuk head taktis).
#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub(super) struct EvalCacheEntry {
    key: u64x,
    eval: i32x,
    sharp: i16x,
    uncert: i16x,
    /// Skor taktis (centipawn).
    tactical: i32x,
}

impl EvalCacheEntry {
    pub(super) const fn empty() -> Self {
        Self {
            key: 0,
            eval: 0,
            sharp: 0,
            uncert: 0,
            tactical: 0,
        }
    }
}

impl FinnyTable {
    /// Periksa EvalCache untuk `key`: mengembalikan `Some(EvalOut)` hanya jika 100% ekuivalen
    /// dengan `evaluate_cascade` (Stage-2 untuk semua window, atau Stage-1 yang tetap lolos early-exit).
    #[inline(always)]
    pub fn probe_eval_cache(
        &self,
        key: u64x,
        alpha: i32x,
        beta: i32x,
        margin: i32x,
        sharp_thresh: i32x,
    ) -> Option<EvalOut> {
        let idx = (key as usizex) & EVAL_CACHE_MASK;
        // SAFETY: `idx <= EVAL_CACHE_MASK < EVAL_CACHE_SIZE`.
        let e = unsafe { self.eval_cache.get_unchecked(idx) };
        if e.key != key || key == 0 {
            return None;
        }
        let is_deep = (e.sharp & CACHE_DEEP_BIT) != 0;
        let sharp = (e.sharp & CACHE_VAL_MASK) as i32x;
        let uncert = e.uncert as i32x;
        if is_deep {
            return Some(EvalOut {
                eval: e.eval,
                sharpness: sharp,
                uncertainty: uncert,
                tactical: e.tactical,
                early_exit: FALSE,
            });
        }
        let m_sigma = margin + uncert;
        if sharp < sharp_thresh && (e.eval + m_sigma <= alpha || e.eval - m_sigma >= beta) {
            return Some(EvalOut {
                eval: e.eval,
                sharpness: sharp,
                uncertainty: uncert,
                tactical: e.tactical,
                early_exit: TRUE,
            });
        }
        None
    }

    /// Simpan hasil evaluasi ke EvalCache. Tidak menimpa entri Stage-2 untuk key sama dengan Stage-1.
    #[inline(always)]
    pub fn store_eval_cache(&mut self, key: u64x, out: EvalOut) {
        if key == 0 {
            return;
        }
        let idx = (key as usizex) & EVAL_CACHE_MASK;
        // SAFETY: `idx <= EVAL_CACHE_MASK < EVAL_CACHE_SIZE`.
        let slot = unsafe { self.eval_cache.get_unchecked_mut(idx) };
        if slot.key == key && (slot.sharp & CACHE_DEEP_BIT) != 0 && out.early_exit {
            return;
        }
        let mut sharp_packed = (out.sharpness as i16x) & CACHE_VAL_MASK;
        if !out.early_exit {
            sharp_packed |= CACHE_DEEP_BIT;
        }
        *slot = EvalCacheEntry {
            key,
            eval: out.eval,
            sharp: sharp_packed,
            uncert: out.uncertainty as i16x,
            tactical: out.tactical,
        };
    }
}
