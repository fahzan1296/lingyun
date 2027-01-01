//! Satu iterasi kedalaman di root: aspiration window + PVS loop + update history.

use crate::core::position::board::execution;
use crate::core::position::board::move_ as mv;
use crate::core::position::board::position::Position;
use crate::core::types::types::*;
use crate::search::negamax::node::SearchCtx;
use crate::search::negamax::node::{MATE_MARGIN, move_to_front, negamax};
use crate::search::negamax::see::{cont_hist_idx, update_history};
use crate::search::types::SearchResult;

/// Jalankan pencarian satu kedalaman penuh; kembalikan `true` bila selesai
/// (tidak terpotong stop).
#[allow(clippy::too_many_arguments)]
pub(super) fn run_depth(
    pos: &mut Position,
    list: &mut mv::MoveList,
    depth: u32x,
    result: &mut SearchResult,
    stop: fn() -> bool,
    ctx: &mut SearchCtx,
) -> bool {
    let mut delta: i32x = 16;
    let use_asp =
        depth >= 4 && result.depth + 1 == depth && result.score.abs() < SCORE_INF - MATE_MARGIN;
    let (mut a_win, mut b_win) = if use_asp {
        (result.score - delta, result.score + delta)
    } else {
        (-SCORE_INF, SCORE_INF)
    };

    let mut completed = FALSE;
    loop {
        let (mut best, mut best_score, mut alpha) = (list.moves[0], -SCORE_INF, a_win);
        for (i, &m) in list.moves[..list.count].iter().enumerate() {
            // Batas waktu host wajib berlaku juga pada iterasi pertama agar
            // posisi taktis padat tidak melewati clock sebelum sempat berhenti.
            if ctx.stopped || stop() {
                ctx.stopped = TRUE;
                break;
            }
            if !ctx.cont_hist.is_empty() {
                let moved_piece = pos.piece_at(mv::move_from(m));
                ctx.prev_ch_stack[0] = cont_hist_idx(moved_piece, mv::move_to(m) as usizex) as u16x;
            }
            execution::do_move(pos, m);
            ctx.table.prefetch(pos.key);
            ctx.stop = stop;
            let score = if i == 0 {
                -negamax(pos, depth - 1, -b_win, -alpha, 1, m, ctx)
            } else {
                let scout = -negamax(pos, depth - 1, -(alpha + 1), -alpha, 1, m, ctx);
                if !ctx.stopped && scout > alpha && scout < b_win {
                    -negamax(pos, depth - 1, -b_win, -alpha, 1, m, ctx)
                } else {
                    scout
                }
            };
            execution::undo_move(pos);
            if ctx.stopped {
                break;
            }
            if score > best_score {
                (best_score, best) = (score, m);
            }
            alpha = alpha.max(score);
            if alpha >= b_win {
                update_history(
                    &mut ctx.history[pos.turn as usizex][mv::move_from(m) as usizex]
                        [mv::move_to(m) as usizex],
                    64,
                );
                break;
            }
        }
        if ctx.stopped {
            break;
        }
        if best_score <= a_win && a_win > -SCORE_INF {
            b_win = (a_win + b_win) / 2;
            delta = delta.saturating_add(delta / 2 + 15);
            a_win = if delta >= 500 {
                -SCORE_INF
            } else {
                (best_score - delta).max(-SCORE_INF)
            };
            continue;
        }
        if best_score >= b_win && b_win < SCORE_INF {
            delta = delta.saturating_add(delta / 2 + 15);
            b_win = if delta >= 500 {
                SCORE_INF
            } else {
                (best_score + delta).min(SCORE_INF)
            };
            move_to_front(list, best);
            continue;
        }
        (result.best_move, result.score, result.depth) = (best, best_score, depth);
        update_history(
            &mut ctx.history[pos.turn as usizex][mv::move_from(best) as usizex]
                [mv::move_to(best) as usizex],
            16,
        );

        completed = TRUE;
        break;
    }
    completed
}
