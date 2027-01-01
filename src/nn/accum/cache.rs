//! EvalCache 16K entri (L2-resident, 256 KB) untuk transposisi & re-search tanpa evaluasi ulang.

use super::FinnyTable;
use crate::core::types::types::*;
use crate::nn::eval::EvalOut;

/// Ukuran cache evaluasi statis per worker (pangkat 2; 16,384 x 16 byte = 256 KB, L2-friendly).
pub(super) const EVAL_CACHE_SIZE: usizex = 16_384;
const EVAL_CACHE_MASK: usizex = EVAL_CACHE_SIZE - 1;

/// Satu entri cache evaluasi statis 16 byte (aux sharpness/uncertainty dihapus: model HM16
/// tidak menyediakan head tersebut, jadi early-exit ditentukan oleh margin saja).
#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub(super) struct EvalCacheEntry {
    key: u64x,
    eval: i32x,
    early_exit: boolx,
    _pad: u8x,
}

impl EvalCacheEntry {
    pub(super) const fn empty() -> Self {
        Self {
            key: 0,
            eval: 0,
            early_exit: TRUE,
            _pad: 0,
        }
    }
}

impl FinnyTable {
    /// Periksa EvalCache untuk `key`: mengembalikan `Some(EvalOut)` hanya jika 100% ekuivalen
    /// dengan `evaluate_cascade`.
    #[inline(always)]
    pub fn probe_eval_cache(
        &self,
        key: u64x,
        alpha: i32x,
        beta: i32x,
        margin: i32x,
    ) -> Option<EvalOut> {
        let idx = (key as usizex) & EVAL_CACHE_MASK;
        // SAFETY: `idx <= EVAL_CACHE_MASK < EVAL_CACHE_SIZE`.
        let e = unsafe { self.eval_cache.get_unchecked(idx) };
        if e.key != key || key == 0 {
            return None;
        }
        if e.early_exit {
            if e.eval + margin <= alpha || e.eval - margin >= beta {
                return Some(EvalOut {
                    eval: e.eval,
                    early_exit: TRUE,
                });
            }
            None
        } else {
            Some(EvalOut {
                eval: e.eval,
                early_exit: FALSE,
            })
        }
    }

    /// Simpan hasil evaluasi ke EvalCache.
    #[inline(always)]
    pub fn store_eval_cache(&mut self, key: u64x, out: EvalOut) {
        if key == 0 {
            return;
        }
        let idx = (key as usizex) & EVAL_CACHE_MASK;
        // SAFETY: `idx <= EVAL_CACHE_MASK < EVAL_CACHE_SIZE`.
        let slot = unsafe { self.eval_cache.get_unchecked_mut(idx) };
        // Jangan timpa entri deep (exact) dengan entri early-exit.
        if slot.key == key && !slot.early_exit && out.early_exit {
            return;
        }
        *slot = EvalCacheEntry {
            key,
            eval: out.eval,
            early_exit: out.early_exit,
            _pad: 0,
        };
    }
}
