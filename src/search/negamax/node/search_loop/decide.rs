//! Keputusan per langkah: futility, SEE pruning, skor history, reduksi LMR,
//! penyelesaian node, dan pembungkus quiet cutoff.

use super::super::NodeInfo;
use super::super::ctx::SearchCtx;
use super::super::pruning::finish_node;
use super::super::quiet_cutoff::record_quiet_cutoff;
use crate::core::position::board::position::Position;
use crate::core::types::types::*;
use crate::search::negamax::see::{cont_hist_idx, see_ge, targets_enemy_king_ring};

/// Futility pruning sederhana: eval statis + margin melewati alpha.
#[inline(always)]
pub(super) fn futility(info: &NodeInfo, d: u32x, alpha: i32x) -> bool {
    info.static_eval != -SCORE_INF && info.static_eval + 134 * (d as i32x) <= alpha
}

/// Captures boleh dipruning hanya jika SEE di atas ambang (lebih toleran di king ring).
#[inline(always)]
pub(super) fn see_capture_ok(pos: &Position, m: u16x, d: u32x) -> bool {
    let see_lim = if targets_enemy_king_ring(pos, m) {
        -220
    } else {
        -80
    } * (d as i32x);
    see_ge(pos, m, see_lim)
}

/// Skor history untuk langkah: history + continuation history 1-ply & 2-ply.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(super) fn history_score(
    ctx: &SearchCtx,
    side: usizex,
    from_sq: u32x,
    to_sq: u32x,
    moved_piece: u8x,
    info: &NodeInfo,
    has_ch: bool,
) -> i32x {
    let mut hist_score = ctx.history[side][from_sq as usizex][to_sq as usizex];
    if has_ch && (moved_piece as usizex) < 12 {
        let ch = cont_hist_idx(moved_piece as usizex, to_sq as usizex);
        if info.prev_ch_idx != u16::MAX {
            hist_score += ctx.cont_hist[info.prev_ch_idx as usizex][ch] as i32x;
        }
        if info.prev_ch_idx2 != u16::MAX {
            hist_score += ctx.cont_hist[info.prev_ch_idx2 as usizex][ch] as i32x;
        }
    }
    hist_score
}

/// Hitung reduksi LMR untuk langkah tenang.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(super) fn lmr_reduction(
    lmr_tbl: &[[u32x; 64]; 64],
    d: u32x,
    legal_moves: usizex,
    info: &NodeInfo,
    alpha: i32x,
    hist_score: i32x,
    is_km: bool,
) -> u32x {
    // SAFETY: indeks dijepit ke `0..64`.
    let base = unsafe {
        *lmr_tbl
            .get_unchecked((d as usizex).min(63))
            .get_unchecked(legal_moves.min(63))
    };
    let mut red = base + u32::from(!info.improving) * 3 + u32::from(hist_score < -3000);
    let close = info.static_eval != -SCORE_INF && (info.static_eval - alpha).abs() <= 45;
    if info.is_pv || is_km || close || hist_score > 6000 {
        red = red.saturating_sub(1);
    }
    red.min(d.saturating_sub(2))
}

/// Selesaikan node setelah loop langkah: mate/stalemate, lalu simpan ke TT.
#[allow(clippy::too_many_arguments)]
pub(super) fn finish_after_loop(
    pos: &Position,
    info: NodeInfo,
    best_score: i32x,
    best_move: u16x,
    legal_moves: usizex,
    alpha_start: i32x,
    beta: i32x,
    ctx: &mut SearchCtx,
) -> i32x {
    if legal_moves == 0 {
        return if info.excluded != 0 {
            alpha_start
        } else if info.in_check {
            -super::super::mate_in(info.ply as i32x)
        } else {
            0
        };
    }
    if info.excluded != 0 {
        return best_score;
    }
    finish_node(pos, info, best_score, best_move, alpha_start, beta, ctx)
}

/// Bungkus pencatatan quiet cutoff (killer, countermove, history, continuation).
#[allow(clippy::too_many_arguments)]
pub(super) fn quiet_cutoff(
    ctx: &mut SearchCtx,
    side: usizex,
    info: NodeInfo,
    m: u16x,
    moved_piece: u8x,
    d: u32x,
    tried: &[(u16x, u8x)],
) {
    record_quiet_cutoff(
        ctx,
        side,
        info.ply,
        info.prev_move,
        info.prev_ch_idx,
        info.prev_ch_idx2,
        m,
        moved_piece,
        d,
        tried,
    );
}
