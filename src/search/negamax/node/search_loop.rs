//! Tahap 2 node PVS: generate pseudo-legal moves, lazy legality, LMP, Futility,
//! History Pruning, Threat-Aware SEE pruning, LMR logaritmik, dan PVS re-search.

use super::ctx::SearchCtx;
use super::tt_stage::StagedState;
use super::{LMR_TABLE, MATE_MARGIN, NodeInfo, negamax};
use crate::core::position::board::execution;
use crate::core::position::board::execution::apply::is_in_check;
use crate::core::position::board::move_ as mv;
use crate::core::position::board::position::Position;
use crate::core::position::movegen::generate;
use crate::core::types::types::*;
use crate::search::negamax::see::{cont_hist_idx, pick_next_move};

mod decide;
mod order;
use decide::{
    finish_after_loop, futility, history_score, lmr_reduction, quiet_cutoff, see_capture_ok,
};
use order::{MoveOrder, order_moves};

/// Loop pencarian langkah penuh setelah tahap TT-move.
#[inline(always)]
pub(super) fn search_moves(
    pos: &mut Position,
    info: NodeInfo,
    staged: StagedState,
    alpha_start: i32x,
    beta: i32x,
    ctx: &mut SearchCtx,
) -> i32x {
    let us = pos.turn;
    let side = us as usizex;
    let StagedState {
        tried_tt_move,
        mut legal_moves,
        mut best_score,
        mut best_move,
        mut alpha,
        quiet_tried,
        quiet_tried_piece,
    } = staged;
    let mut quiets_tried: [(u16x, u8x); 32] = [(0, 12); 32];
    let mut quiets_cnt: usizex = usize::from(quiet_tried != 0);
    quiets_tried[0] = (quiet_tried, quiet_tried_piece);

    // SAFETY: `ply < PLY_MAX` (128 < 130) dan seluruh rekursi di bawah menggunakan `ply + 1`.
    let list = unsafe { &mut *mv::MoveList::ply_slot_mut(info.ply as usizex) };
    generate::generate_pseudo(pos, list);
    let MoveOrder { killers, counter } = order_moves(pos, list, &info, ctx, side, tried_tt_move);
    let has_ch = !ctx.cont_hist.is_empty();

    let (d, lmr_tbl) = (info.depth, &*LMR_TABLE);
    // non-improving nodes prune more aggressively (lower LMP threshold)
    // than improving nodes, so quiet moves are cut earlier to save nodes.
    let lmp_lim = (if info.improving { 4 + d * d } else { 3 + d * d }) as usizex;

    for i in 0..list.count {
        let m = pick_next_move(list, i);
        if m == tried_tt_move || m == info.excluded {
            continue;
        }
        let from_sq = mv::move_from(m);
        let to_sq = mv::move_to(m);
        let moved_piece = pos.piece_at(from_sq) as u8x;
        let (is_cap, is_promo) = (mv::is_capture(m), mv::is_promo(m));
        let is_quiet = !is_cap && !is_promo;
        let is_km = m == killers[0] || m == killers[1] || m == counter;
        let can_prune = !info.is_pv
            && !info.in_check
            && legal_moves > 0
            && d <= 4
            && best_score > -SCORE_INF + MATE_MARGIN;

        let hist_score = history_score(ctx, side, from_sq, to_sq, moved_piece, &info, has_ch);

        let fut = futility(&info, d, alpha);
        let prune_quiet_cand =
            can_prune && is_quiet && info.quiet_conf && (legal_moves >= lmp_lim || fut);

        if can_prune && is_cap && !is_promo && !see_capture_ok(pos, m, d) {
            continue;
        }

        execution::do_move(pos, m);
        if is_in_check(pos, us) {
            execution::undo_move(pos);
            continue;
        }
        legal_moves += 1;

        let need_lmr = d >= 3 && legal_moves >= 3 && is_quiet && !info.in_check;
        let gives_check = (prune_quiet_cand || need_lmr) && pos.in_check();
        if prune_quiet_cand && !gives_check {
            execution::undo_move(pos);
            continue;
        }

        if has_ch {
            ctx.prev_ch_stack[info.ply as usizex] =
                cont_hist_idx(moved_piece as usizex, to_sq as usizex) as u16x;
        }
        ctx.table.prefetch(pos.key);
        let next_ply = info.ply + 1;
        let score = if legal_moves == 1 {
            -negamax(pos, d - 1, -beta, -alpha, next_ply, m, ctx)
        } else {
            let red = if need_lmr && !gives_check && is_quiet {
                lmr_reduction(lmr_tbl, d, legal_moves, &info, alpha, hist_score, is_km)
            } else {
                0
            };
            let mut sc = -negamax(pos, d - 1 - red, -(alpha + 1), -alpha, next_ply, m, ctx);
            if !ctx.stopped && sc > alpha && red > 0 {
                sc = -negamax(pos, d - 1, -(alpha + 1), -alpha, next_ply, m, ctx);
            }
            if !ctx.stopped && sc > alpha && sc < beta {
                sc = -negamax(pos, d - 1, -beta, -alpha, next_ply, m, ctx);
            }
            sc
        };
        execution::undo_move(pos);
        if ctx.stopped {
            return 0;
        }

        if score > best_score {
            (best_score, best_move) = (score, m);
        }
        alpha = alpha.max(score);
        if alpha >= beta {
            if is_quiet && info.excluded == 0 {
                quiet_cutoff(
                    ctx,
                    side,
                    info,
                    m,
                    moved_piece,
                    d,
                    &quiets_tried[..quiets_cnt],
                );
            }
            break;
        }
        if is_quiet && quiets_cnt < 32 {
            quiets_tried[quiets_cnt] = (m, moved_piece);
            quiets_cnt += 1;
        }
    }

    finish_after_loop(
        pos,
        info,
        best_score,
        best_move,
        legal_moves,
        alpha_start,
        beta,
        ctx,
    )
}
