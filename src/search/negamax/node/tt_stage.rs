//! Tahap 1 Staged TT-Move: validasi cepat `is_pseudo_legal_tt`, Singular Extensions + Multi-Cut,
//! dan uji `tt_move` sebelum memanggil `generate_pseudo` + `score_all_moves`.

use super::ctx::{SearchCtx, update_correction};
pub(super) use super::ctx::{StagedState, StagedTtOutcome};
use super::quiet_cutoff::record_quiet_cutoff;
use super::{MATE_MARGIN, NodeInfo, negamax, search_excluded};
use crate::core::position::board::execution;
use crate::core::position::board::execution::apply::is_in_check;
use crate::core::position::board::move_ as mv;
use crate::core::position::board::position::Position;
use crate::core::position::board::square as sq;
use crate::core::types::types::*;
use crate::search::negamax::path::PLY_MAX;
use crate::search::negamax::see::cont_hist_idx;
use crate::search::table::{FLAG_EXACT, FLAG_LOWER, to_tt_score};

mod legal;
use legal::is_pseudo_legal_tt;

/// Uji `tt_move` sebelum movegen penuh (termasuk Singular Extension & Multi-Cut);
/// langsung kembalikan `Cutoff` jika fail-high.
#[inline(always)]
pub(super) fn try_staged_tt_move(
    pos: &mut Position,
    info: NodeInfo,
    mut alpha: i32x,
    beta: i32x,
    ctx: &mut SearchCtx,
) -> StagedTtOutcome {
    let tt_move = info.tt_move;
    if tt_move == 0 || !is_pseudo_legal_tt(pos, tt_move) {
        return StagedTtOutcome::Continue(StagedState::empty(alpha));
    }

    let us = pos.turn;
    let moved_piece = pos.piece_at(mv::move_from(tt_move)) as u8x;

    // Singular Extension + Multi-Cut untuk TT-move yang terbukti unggul di kedalaman tinggi.
    let d = info.depth;
    let mut ext: i32x = 0;
    if d >= 8
        && info.ply > 0
        && info.ply < PLY_MAX - 4
        && info.excluded == 0
        && (info.tt_flag == FLAG_LOWER || info.tt_flag == FLAG_EXACT)
        && info.tt_depth + 3 >= d
        && info.tt_score.abs() < SCORE_INF - MATE_MARGIN
    {
        let s_beta = (info.tt_score - 2 * (d as i32x)).max(-SCORE_INF + MATE_MARGIN);
        let s_depth = (d - 1) / 2;
        let s_score = search_excluded(
            pos,
            s_depth,
            s_beta - 1,
            s_beta,
            info.ply,
            info.prev_move,
            tt_move,
            ctx,
        );
        if ctx.stopped {
            return StagedTtOutcome::Stopped;
        }
        if s_score < s_beta {
            ext = 1;
        } else if s_beta >= beta {
            return StagedTtOutcome::Cutoff(s_beta);
        } else if info.tt_score >= beta {
            ext = -1;
        }
    }

    execution::do_move(pos, tt_move);
    if is_in_check(pos, us) {
        execution::undo_move(pos);
        return StagedTtOutcome::Continue(StagedState::empty(alpha));
    }

    if !ctx.cont_hist.is_empty() {
        let to_sq = mv::move_to(tt_move) as usizex;
        ctx.prev_ch_stack[info.ply as usizex] = cont_hist_idx(moved_piece as usizex, to_sq) as u16x;
    }
    ctx.table.prefetch(pos.key);
    let next_depth = ((d as i32x) - 1 + ext).max(0) as u32x;
    let score = -negamax(pos, next_depth, -beta, -alpha, info.ply + 1, tt_move, ctx);
    execution::undo_move(pos);
    if ctx.stopped {
        return StagedTtOutcome::Stopped;
    }

    alpha = alpha.max(score);
    let is_quiet = !mv::is_capture(tt_move) && !mv::is_promo(tt_move);
    if alpha >= beta {
        if is_quiet {
            record_quiet_cutoff(
                ctx,
                us as usizex,
                info.ply,
                info.prev_move,
                info.prev_ch_idx,
                info.prev_ch_idx2,
                tt_move,
                moved_piece,
                d,
                &[],
            );
        }
        let tt_sc = to_tt_score(score, info.ply);
        ctx.table
            .store(pos.key, tt_sc, d as u16x, FLAG_LOWER, tt_move);
        let can_corr = !info.in_check
            && info.raw_eval != -SCORE_INF
            && score.abs() < SCORE_INF - MATE_MARGIN
            && is_quiet
            && score > info.raw_eval;
        if can_corr {
            update_correction(pos, ctx, d, score - info.raw_eval);
        }
        return StagedTtOutcome::Cutoff(score);
    }

    StagedTtOutcome::Continue(StagedState {
        tried_tt_move: tt_move,
        legal_moves: 1,
        best_score: score,
        best_move: tt_move,
        alpha,
        quiet_tried: if is_quiet { tt_move } else { 0 },
        quiet_tried_piece: if is_quiet {
            moved_piece
        } else {
            sq::PIECE_NONE as u8x
        },
    })
}
