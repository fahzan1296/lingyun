//! Loop iterative deepening + aspiration windows + Principal Variation Search di root.
use std::time::Instant;

use super::{extract_pv, phase_decaying_contempt};
use crate::core::position::board::execution;
use crate::core::position::board::move_ as mv;
use crate::core::position::board::position::Position;
use crate::core::position::movegen::generate;
use crate::core::types::types::*;
use crate::nn::accum::FinnyTable;
use crate::nn::model::LyModel;
use crate::search::negamax::node::{CORR_SIZE, MATE_MARGIN, SearchCtx, move_to_front, negamax};
use crate::search::negamax::path::{PLY_MAX, Path};
use crate::search::negamax::see::{CONT_HIST_DIM, cont_hist_idx, update_history};
use crate::search::ordering as ord;
use crate::search::table::Table;
use crate::search::types::{SearchLimits, SearchResult, SearchStats};
/// Driver iterative deepening standar tanpa pengecualian langkah root.
pub fn search_with_eval(
    pos: &mut Position,
    limits: &SearchLimits,
    stop: fn() -> bool,
    table: &Table,
    stats: &mut SearchStats,
    model: &LyModel,
    finny: &mut FinnyTable,
) -> SearchResult {
    search_with_eval_ex(pos, limits, stop, table, stats, model, finny, &[])
}

#[allow(clippy::too_many_arguments)]
/// Seperti `search_with_eval`, tetapi mengecualikan langkah-langkah root yang diberikan
/// (untuk MultiPV). Tabel harus dibersihkan oleh pemanggil sebelum setiap pemanggilan
/// agar skor tidak terkontaminasi entri dari variasi sebelumnya.
pub fn search_with_eval_ex(
    pos: &mut Position,
    limits: &SearchLimits,
    stop: fn() -> bool,
    table: &Table,
    stats: &mut SearchStats,
    model: &LyModel,
    finny: &mut FinnyTable,
    excluded: &[u16],
) -> SearchResult {
    let mut result = SearchResult::new();
    table.next_generation();

    let mut list = mv::MoveList::new();
    generate::generate_legal(pos, &mut list);
    if list.count == 0 {
        result.score = if pos.in_check() { -mate_in(0) } else { 0 };
        return result;
    }
    ord::score_and_sort(pos, &mut list);

    // Pengecualian langkah root (MultiPV).
    {
        let mut kept = 0;
        for i in 0..list.count {
            if !excluded.contains(&list.moves[i]) {
                if kept != i {
                    list.moves[kept] = list.moves[i];
                }
                kept += 1;
            }
        }
        list.count = kept;
    }
    if list.count == 0 {
        return result;
    }

    result.best_move = list.moves[0];
    result.pv[0] = list.moves[0];
    result.pv_len = 1;

    let mut path = Path::new();
    path.seed_from_position(pos);
    let contempt = phase_decaying_contempt(pos, limits.contempt);
    let max_depth = if limits.depth_max > 0 {
        limits.depth_max.min(PLY_MAX)
    } else {
        PLY_MAX
    };

    let start = Instant::now();

    let mut ctx = SearchCtx {
        table,
        stats,
        path: &mut path,
        model,
        finny,
        nodes_max: limits.nodes_max,
        time_start: start,
        time_limit_ms: limits.move_time_ms,
        stop,
        stopped: FALSE,
        root_side: pos.turn,
        contempt,
        killer_moves: [[0; 2]; PLY_MAX as usizex],
        history: [[[0; 64]; 64]; 2],
        cont_hist: vec![[0i16; CONT_HIST_DIM]; CONT_HIST_DIM].into_boxed_slice(),
        countermove: [[0; 64]; 64],
        eval_stack: [-SCORE_INF; PLY_MAX as usizex],
        prev_ch_stack: [u16::MAX; PLY_MAX as usizex],
        pawn_corr: Box::new([[0i16; CORR_SIZE]; 2]),
    };

    for depth in 1..=max_depth {
        if depth > 1
            && (ctx.stopped
                || stop()
                || (limits.nodes_max > 0 && ctx.stats.nodes >= limits.nodes_max)
                || (ctx.time_limit_ms > 0
                    && ctx.time_start.elapsed().as_millis() as u64 >= ctx.time_limit_ms))
        {
            break;
        }
        if result.best_move != mv::FLAG_NONE && result.best_move != 0 {
            move_to_front(&mut list, result.best_move);
        }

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
                    ctx.prev_ch_stack[0] =
                        cont_hist_idx(moved_piece, mv::move_to(m) as usizex) as u16x;
                }
                execution::do_move(pos, m);
                ctx.table.prefetch(pos.key);
                ctx.stop = stop;
                let score = if i == 0 {
                    -negamax(pos, depth - 1, -b_win, -alpha, 1, m, &mut ctx)
                } else {
                    let scout = -negamax(pos, depth - 1, -(alpha + 1), -alpha, 1, m, &mut ctx);
                    if !ctx.stopped && scout > alpha && scout < b_win {
                        -negamax(pos, depth - 1, -b_win, -alpha, 1, m, &mut ctx)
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
                move_to_front(&mut list, best);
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
        if !completed || result.score.abs() > SCORE_INF - MATE_MARGIN {
            break;
        }
    }

    result.nodes = ctx.stats.nodes;
    let pv_len = extract_pv(pos, ctx.table, result.best_move, &mut result.pv);
    if pv_len > 0 {
        result.pv_len = pv_len;
    } else if result.best_move != 0 && result.best_move != mv::FLAG_NONE {
        result.pv[0] = result.best_move;
        result.pv_len = 1;
    }
    result
}
