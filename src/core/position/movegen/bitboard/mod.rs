//! Utilitas bitboard.

use crate::core::types::types::*;

/// Indeks bit set terendah.
#[inline(always)]
pub fn ctz64(x: u64x) -> u32x {
    crate::core::types::intrinsics::ctz64(x)
}
