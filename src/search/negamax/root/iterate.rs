//! Loop iterative deepening + aspiration windows + Principal Variation Search di root.
use std::time::Instant;

use super::{extract_pv, phase_decaying_contempt};
use crate::core::position::board::move_ as mv;
use crate::core::position::board::position::Position;
use crate::core::position::movegen::generate;
use crate::core::types::types::*;
use crate::nn::accum::FinnyTable;
use crate::nn::model::LyModel;
use crate::search::negamax::node::{CORR_SIZE, MATE_MARGIN, SearchCtx, move_to_front};
use crate::search::negamax::path::{PLY_MAX, Path};
use crate::search::negamax::see::CONT_HIST_DIM;
use crate::search::ordering as ord;
use crate::search::table::Table;
use crate::search::types::{SearchLimits, SearchResult, SearchStats};
mod depth;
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

        let completed = depth::run_depth(pos, &mut list, depth, &mut result, stop, &mut ctx);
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
