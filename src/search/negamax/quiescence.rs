//! Quiescence search: capture-only movegen (`generate_captures`) + lazy legality,
//! TT-move ordering, Stage-1 early-exit, Threat-Aware SEE capture pruning (Lingyun-1.md §6.2),
//! dan Selective Quiet Checks (Lingyun-1.md §7.2) pada qply kecil.

use crate::core::position::board::execution;
use crate::core::position::board::execution::apply::is_in_check;
use crate::core::position::board::move_ as mv;
use crate::core::position::board::position::Position;
use crate::core::position::movegen::generate;
use crate::core::types::types::*;
use crate::search::negamax::node::{
    MATE_MARGIN, SearchCtx, check_abort, draw_score, eval_position, eval_tactical,
};
use crate::search::negamax::path::PLY_MAX;
use crate::search::negamax::see::{pick_next_move, see_ge, see_piece_val, targets_enemy_king_ring};
use crate::search::ordering as ord;
use crate::search::table::{FLAG_EXACT, FLAG_LOWER, FLAG_UPPER, from_tt_score, to_tt_score};

/// Margin jendela early-exit Stage-1 LY-Net v1 yang terkalibrasi (centipawn).
pub const Q_EARLY_MARGIN: i32x = 320;

/// Cari tangkapan, promosi, evasions skak, dan selective quiet checks hingga posisi tenang.
pub fn quiescence(
    pos: &mut Position,
    mut alpha: i32x,
    beta: i32x,
    ply: u32x,
    qply: u32x,
    ctx: &mut SearchCtx,
) -> i32x {
    ctx.stats.nodes += 1;
    if check_abort(ctx) {
        return 0;
    }
    if pos.halfmove_clock >= 100 {
        return draw_score(pos, ctx);
    }
    if ply >= PLY_MAX {
        return eval_position(pos, ctx);
    }

    let is_pv = beta - alpha > 1;
    let mut tt_move: u16x = 0;
    if let Some(entry) = ctx.table.probe(pos.key) {
        tt_move = entry.best_move;
        let tt_score = from_tt_score(entry.score, ply);
        if !is_pv {
            match entry.flag {
                FLAG_EXACT => return tt_score,
                FLAG_LOWER if tt_score >= beta => return tt_score,
                FLAG_UPPER if tt_score <= alpha => return tt_score,
                _ => {}
            }
        }
    }

    let in_check = pos.in_check();
    let (mut best_score, mut best_move) = (-SCORE_INF, 0u16);
    let alpha_start = alpha;
    if !in_check {
        let qm = if qply == 0 { Q_EARLY_MARGIN } else { 220 };
        let ev = eval_tactical(pos, ctx, alpha, beta, qm);
        if ev.eval >= beta {
            return ev.eval;
        }
        best_score = ev.eval;
        alpha = alpha.max(ev.eval);
    }

    // Selective quiet checks hanya di qply 0 dan saat skor mendekati ambang beta.
    let sel_checks = !in_check && qply == 0 && best_score + 80 >= beta;

    // SAFETY: `ply < PLY_MAX` (128 < 130) dan seluruh rekursi di bawah menggunakan `ply + 1`.
    let list = unsafe { &mut *mv::MoveList::ply_slot_mut(ply as usizex) };
    if in_check || sel_checks {
        generate::generate_pseudo(pos, list);
    } else {
        generate::generate_captures(pos, list);
    }
    for k in 0..list.count {
        // SAFETY: `k < list.count <= MOVE_LIST_MAX`.
        unsafe {
            let m = *list.moves.get_unchecked(k);
            let sc = if m == tt_move && tt_move != 0 {
                10_000_000
            } else {
                ord::score_move(pos, m)
            };
            *list.scores.get_unchecked_mut(k) = sc;
        }
    }

    let mut quiet_searched: usizex = 0;
    let us = pos.turn;
    let mut legal_moves: usizex = 0;
    for i in 0..list.count {
        let m = pick_next_move(list, i);
        let is_quiet_cand = !mv::is_capture(m) && !mv::is_promo(m);
        if is_quiet_cand {
            if !sel_checks || quiet_searched >= 4 {
                continue;
            }
            quiet_searched += 1;
        }
        if !in_check && !is_quiet_cand {
            let mut gain: i32x = if mv::is_promo(m) { 1000 } else { 200 };
            if mv::is_capture(m) {
                gain += if mv::move_flag(m) == mv::FLAG_EP {
                    100
                } else {
                    see_piece_val(pos.piece_at(mv::move_to(m)))
                };
            }
            if pos.occupied.count_ones() > 6
                && alpha > -SCORE_INF + MATE_MARGIN
                && best_score + gain < alpha
            {
                continue;
            }
            let see_thresh = if targets_enemy_king_ring(pos, m) {
                -150
            } else {
                0
            };
            if mv::is_capture(m) && !mv::is_promo(m) && !see_ge(pos, m, see_thresh) {
                continue;
            }
        }

        execution::do_move(pos, m);
        if is_in_check(pos, us) {
            execution::undo_move(pos);
            continue;
        }
        if is_quiet_cand && !pos.in_check() {
            execution::undo_move(pos);
            continue;
        }
        legal_moves += 1;
        ctx.table.prefetch(pos.key);

        let score = -quiescence(pos, -beta, -alpha, ply + 1, qply + 1, ctx);
        execution::undo_move(pos);
        if ctx.stopped {
            return 0;
        }
        if score >= beta {
            ctx.table
                .store(pos.key, to_tt_score(score, ply), 0, FLAG_LOWER, m);
            return score;
        }
        if score > best_score {
            best_score = score;
            best_move = m;
        }
        alpha = alpha.max(score);
    }

    if in_check && legal_moves == 0 {
        return -mate_in(ply as i32x);
    }
    let flag = if best_score >= beta {
        FLAG_LOWER
    } else if best_score <= alpha_start {
        FLAG_UPPER
    } else {
        FLAG_EXACT
    };
    ctx.table
        .store(pos.key, to_tt_score(best_score, ply), 0, flag, best_move);
    best_score
}
