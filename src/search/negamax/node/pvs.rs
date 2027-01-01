//! Inti pencarian PVS per node (`node`): staged TT-move, check extension,
//! evaluasi taktis, pre-move pruning, dan pemanggilan tahap 2 (`search_moves`).

use super::ctx::{StagedState, eval_tactical_with_raw};
use super::pruning::try_pre_move_pruning;
use super::search_loop::search_moves;
use super::tt_stage::{StagedTtOutcome, try_staged_tt_move};
use super::{MATE_MARGIN, NodeInfo, SearchCtx};
use crate::core::position::board::position::Position;
use crate::core::types::types::*;
use crate::search::negamax::path::PLY_MAX;
use crate::search::negamax::quiescence::{Q_EARLY_MARGIN, quiescence};
use crate::search::table::{FLAG_EXACT, FLAG_LOWER, FLAG_UPPER, from_tt_score};

#[allow(clippy::too_many_arguments)]
pub(super) fn node(
    pos: &mut Position,
    mut depth: u32x,
    mut alpha: i32x,
    mut beta: i32x,
    ply: u32x,
    prev_move: u16x,
    excluded: u16x,
    ctx: &mut SearchCtx,
) -> i32x {
    let is_pv = beta - alpha > 1;
    let in_check = pos.in_check();
    if excluded == 0 && in_check && ply < PLY_MAX - 2 && depth < 24 {
        depth += 1;
    }
    if depth == 0 {
        return quiescence(pos, alpha, beta, ply, 0, ctx);
    }

    let mut tt_move: u16x = 0;
    let mut tt_score: i32x = -SCORE_INF;
    let mut tt_depth: u32x = 0;
    let mut tt_flag: u8x = 0;
    let mut tt_bound: Option<(u8x, i32x)> = None;
    if excluded == 0
        && let Some(entry) = ctx.table.probe(pos.key)
    {
        tt_move = entry.best_move;
        tt_score = from_tt_score(entry.score, ply);
        tt_depth = entry.depth as u32x;
        tt_flag = entry.flag;
        tt_bound = Some((entry.flag, tt_score));
        if !is_pv && tt_depth >= depth {
            match entry.flag {
                FLAG_EXACT => return tt_score,
                FLAG_LOWER if tt_score >= beta => return tt_score,
                FLAG_LOWER => alpha = alpha.max(tt_score),
                FLAG_UPPER if tt_score <= alpha => return tt_score,
                FLAG_UPPER => beta = beta.min(tt_score),
                _ => {}
            }
        }
    }
    if excluded == 0 && depth >= 4 && tt_move == 0 && !in_check && (!is_pv || depth >= 7) {
        depth -= 1;
    }

    let (mut raw_eval, mut static_eval) = (-SCORE_INF, -SCORE_INF);
    if !in_check {
        let (ev, true_raw) = eval_tactical_with_raw(pos, ctx, alpha, beta, Q_EARLY_MARGIN);
        raw_eval = true_raw;
        static_eval = ev.eval;
        if let Some((flag, ts)) = tt_bound
            && ts.abs() < SCORE_INF - MATE_MARGIN
        {
            let improves = match flag {
                FLAG_EXACT => true,
                FLAG_LOWER => ts > static_eval,
                FLAG_UPPER => ts < static_eval,
                _ => false,
            };
            if improves {
                static_eval = ts;
            }
        }
    }
    ctx.eval_stack[ply as usizex] = static_eval;
    let improving = !in_check
        && ply >= 2
        && ctx.eval_stack[(ply - 2) as usizex] != -SCORE_INF
        && static_eval > ctx.eval_stack[(ply - 2) as usizex];

    let prev_ch_idx = if ply > 0 && prev_move != 0 {
        ctx.prev_ch_stack[(ply - 1) as usizex]
    } else {
        u16::MAX
    };
    let prev_ch_idx2 = if ply >= 2 {
        ctx.prev_ch_stack[(ply - 2) as usizex]
    } else {
        u16::MAX
    };

    let info = NodeInfo {
        depth,
        ply,
        prev_move,
        prev_ch_idx,
        prev_ch_idx2,
        tt_move,
        tt_score,
        tt_depth,
        tt_flag,
        excluded,
        is_pv,
        in_check,
        improving,
        // Aux (sharpness/uncertainty) dihapus: model HM16 tidak menyediakannya.
        // quiet_conf selalu true (identik dengan 0/0 lama); king_atk selalu false.
        quiet_conf: TRUE,
        static_eval,
        raw_eval,
    };

    if excluded == 0
        && let Some(pruned) = try_pre_move_pruning(pos, info, alpha, beta, ctx)
    {
        return pruned;
    }

    let alpha_start = alpha;
    let staged = if excluded == 0 {
        match try_staged_tt_move(pos, info, alpha, beta, ctx) {
            StagedTtOutcome::Cutoff(sc) => return sc,
            StagedTtOutcome::Stopped => return 0,
            StagedTtOutcome::Continue(state) => state,
        }
    } else {
        StagedState::empty(alpha)
    };

    search_moves(pos, info, staged, alpha_start, beta, ctx)
}
