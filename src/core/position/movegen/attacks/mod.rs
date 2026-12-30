//! Lookup serangan O(1) branchless untuk pion, kuda, raja, dan slider.

mod tables;

use crate::core::types::types::*;

pub use tables::{BISHOP_DIRS, KNIGHT_OFFSETS, ROOK_DIRS};
use tables::{
    KING_ATTACKS, KNIGHT_ATTACKS, PAWN_ATTACKS, RAY_E, RAY_N, RAY_NE, RAY_NW, RAY_S, RAY_SE,
    RAY_SW, RAY_W, RAYS,
};

/// Serangan kuda untuk petak.
#[inline(always)]
pub fn knight_attacks(sq_index: u32x) -> u64x {
    // SAFETY: indeks dimasker ke 0..64, selalu dalam batas `KNIGHT_ATTACKS`.
    unsafe { *KNIGHT_ATTACKS.get_unchecked((sq_index & 63) as usizex) }
}

/// Serangan raja untuk petak.
#[inline(always)]
pub fn king_attacks(sq_index: u32x) -> u64x {
    // SAFETY: indeks dimasker ke 0..64, selalu dalam batas `KING_ATTACKS`.
    unsafe { *KING_ATTACKS.get_unchecked((sq_index & 63) as usizex) }
}

/// Serangan pion untuk petak dan warna.
#[inline(always)]
pub fn pawn_attacks(target_sq: u32x, color: u8x) -> u64x {
    // SAFETY: `color & 1` berada di 0..2 dan `target_sq & 63` berada di 0..64.
    unsafe {
        *PAWN_ATTACKS
            .get_unchecked((color & 1) as usizex)
            .get_unchecked((target_sq & 63) as usizex)
    }
}

/// Petak pada ray dari `sq_index`, tanpa asal.
#[inline(always)]
pub fn ray(sq_index: u32x, dir: i32x) -> u64x {
    let idx = match dir {
        8 => RAY_N,
        9 => RAY_NE,
        1 => RAY_E,
        -7 => RAY_SE,
        -8 => RAY_S,
        -9 => RAY_SW,
        -1 => RAY_W,
        7 => RAY_NW,
        _ => return 0,
    };
    // SAFETY: `idx < 8` dan `sq_index & 63 < 64`.
    unsafe {
        *RAYS
            .get_unchecked(idx)
            .get_unchecked((sq_index & 63) as usizex)
    }
}

#[inline(always)]
fn positive_ray_attacks(dir: usizex, s: usizex, occ: u64x) -> u64x {
    // SAFETY: `dir < 8`, `s < 64`, dan bit 63 selalu diset sebelum `trailing_zeros`.
    unsafe {
        let table = RAYS.get_unchecked(dir);
        let ray = *table.get_unchecked(s);
        let first = ((ray & occ) | (1u64 << 63)).trailing_zeros() as usizex;
        ray ^ *table.get_unchecked(first)
    }
}

#[inline(always)]
fn negative_ray_attacks(dir: usizex, s: usizex, occ: u64x) -> u64x {
    // SAFETY: `dir < 8`, `s < 64`, dan bit 0 selalu diset sebelum `leading_zeros`.
    unsafe {
        let table = RAYS.get_unchecked(dir);
        let ray = *table.get_unchecked(s);
        let first = (63 - ((ray & occ) | 1u64).leading_zeros()) as usizex;
        ray ^ *table.get_unchecked(first)
    }
}

/// Serangan diagonal dari `sq_index`, berhenti pada blokir pertama per ray.
#[inline(always)]
pub fn bishop_attacks(sq_index: u32x, occupied: u64x) -> u64x {
    let s = (sq_index & 63) as usizex;
    positive_ray_attacks(RAY_NE, s, occupied)
        | positive_ray_attacks(RAY_NW, s, occupied)
        | negative_ray_attacks(RAY_SE, s, occupied)
        | negative_ray_attacks(RAY_SW, s, occupied)
}

/// Serangan orthogonal dari `sq_index`, berhenti pada blokir pertama per ray.
#[inline(always)]
pub fn rook_attacks(sq_index: u32x, occupied: u64x) -> u64x {
    let s = (sq_index & 63) as usizex;
    positive_ray_attacks(RAY_N, s, occupied)
        | positive_ray_attacks(RAY_E, s, occupied)
        | negative_ray_attacks(RAY_S, s, occupied)
        | negative_ray_attacks(RAY_W, s, occupied)
}

/// Serangan benteng dan gajah gabungan dari `sq_index`.
#[inline(always)]
pub fn queen_attacks(sq_index: u32x, occupied: u64x) -> u64x {
    bishop_attacks(sq_index, occupied) | rook_attacks(sq_index, occupied)
}
