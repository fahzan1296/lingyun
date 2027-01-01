//! Pawn-Structure Hash Correction History: indeks hash pion dan koreksi eval real-time.

use super::super::MATE_MARGIN;
use super::CORR_SIZE;
use super::SearchCtx;
use crate::core::position::board::position::Position;
use crate::core::types::types::*;

/// Batas maksimum koreksi statis real-time (centipawn).
const CORR_LIMIT: i32x = 64;
/// Skala fixed-point untuk entry `i16`.
const CORR_SCALE: i32x = 16;
const CORR_ENTRY_LIMIT: i32x = CORR_LIMIT * CORR_SCALE;

/// Hash cepat struktur pion (Putih + Hitam) ke indeks `0..CORR_SIZE`.
#[inline(always)]
fn pawn_corr_idx(pos: &Position) -> usizex {
    let h = pos.by_piece[0].wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ pos.by_piece[6].wrapping_mul(0xBF58_476D_1CE4_E5B9);
    ((h ^ (h >> 32)) as usizex) & (CORR_SIZE - 1)
}

/// Terapkan koreksi real-time dari Pawn-Structure Hash Correction History.
#[inline(always)]
pub(crate) fn apply_correction(pos: &Position, ctx: &SearchCtx, raw_eval: i32x) -> i32x {
    if !ctx.model.loaded {
        return raw_eval;
    }
    let side = pos.turn as usizex;
    let pi = pawn_corr_idx(pos);
    let corr = (ctx.pawn_corr[side][pi] as i32x / CORR_SCALE).clamp(-CORR_LIMIT, CORR_LIMIT);
    (raw_eval + corr).clamp(-SCORE_INF + MATE_MARGIN, SCORE_INF - MATE_MARGIN)
}

/// Perbarui Pawn-Structure Hash Correction History ketika hasil pencarian bersih dari skor mate.
#[inline(always)]
pub(crate) fn update_correction(pos: &Position, ctx: &mut SearchCtx, depth: u32x, diff: i32x) {
    if !ctx.model.loaded {
        return;
    }
    let side = pos.turn as usizex;
    let pi = pawn_corr_idx(pos);
    let weight = (depth.min(10) as i32x + 1) * 3;
    let target = (diff * CORR_SCALE).clamp(-CORR_ENTRY_LIMIT, CORR_ENTRY_LIMIT);
    let cur = ctx.pawn_corr[side][pi] as i32x;
    let next =
        ((cur * (256 - weight) + target * weight) / 256).clamp(-CORR_ENTRY_LIMIT, CORR_ENTRY_LIMIT);
    ctx.pawn_corr[side][pi] = next as i16;
}
