//! Node PVS rekursif: staged TT-move sebelum movegen, Singular Extensions + Multi-Cut,
//! lazy legality checking, tabel LMR logaritmik precomputed, razoring, anti-draw contempt,
//! flag improving, countermove, lazy SEE ordering, dan Pawn-Hash Correction History.

mod ctx;
mod pruning;
mod search_loop;
mod tt_stage;

pub use ctx::{
    CORR_SIZE, SearchCtx, check_abort, draw_score, eval_position, eval_tactical, is_lynet_active,
};

use std::sync::LazyLock;

use crate::core::position::board::move_ as mv;
use crate::core::position::board::position::Position;
use crate::core::types::types::*;
use crate::search::negamax::path::PLY_MAX;
use crate::search::negamax::quiescence::{Q_EARLY_MARGIN, Q_SHARP_THRESH, quiescence};
use crate::search::table::{FLAG_EXACT, FLAG_LOWER, FLAG_UPPER, from_tt_score};
use ctx::eval_tactical_with_raw;
use pruning::try_pre_move_pruning;
use search_loop::search_moves;
use tt_stage::{StagedTtOutcome, try_staged_tt_move};

/// Skor dalam margin ini dari skor tak hingga adalah skor mate.
pub const MATE_MARGIN: i32x = 1000;
/// Batas halfmove clock untuk pengenalan aturan 50-langkah.
const FIFTY_MOVE_LIMIT: u16x = 100;

/// Parameter ringkas per node untuk meminimalkan jumlah argumen antar helper internal.
#[derive(Clone, Copy)]
pub(super) struct NodeInfo {
    pub(super) depth: u32x,
    pub(super) ply: u32x,
    pub(super) prev_move: u16x,
    pub(super) prev_ch_idx: u16x,
    pub(super) prev_ch_idx2: u16x,
    pub(super) tt_move: u16x,
    pub(super) tt_score: i32x,
    pub(super) tt_depth: u32x,
    pub(super) tt_flag: u8x,
    pub(super) excluded: u16x,
    pub(super) is_pv: boolx,
    pub(super) in_check: boolx,
    pub(super) improving: boolx,
    pub(super) quiet_conf: boolx,
    /// Evaluasi statis yang sudah terkoreksi + diperhalus dengan bound TT (untuk pruning/improving).
    pub(super) static_eval: i32x,
    /// Evaluasi statis mentah (sebelum koreksi & TT) untuk update correction history.
    pub(super) raw_eval: i32x,
    pub(super) eval_sharp: i32x,
    pub(super) eval_uncert: i32x,
}

/// Tabel reduksi LMR logaritmik `[depth 0..64][move_num 0..64]` untuk jangkauan kedalaman tinggi.
pub(super) static LMR_TABLE: LazyLock<[[u32x; 64]; 64]> = LazyLock::new(|| {
    let mut tbl = [[0u32; 64]; 64];
    for (d, row) in tbl.iter_mut().enumerate().skip(1) {
        for (m, slot) in row.iter_mut().enumerate().skip(1) {
            *slot = (0.75 + (d as f64).ln() * (m as f64).ln() / 2.45) as u32x;
        }
    }
    tbl
});

/// Cari satu node PVS dan kembalikan skor relatif sisi yang bergerak.
pub fn negamax(
    pos: &mut Position,
    depth: u32x,
    alpha: i32x,
    beta: i32x,
    ply: u32x,
    prev_move: u16x,
    ctx: &mut SearchCtx,
) -> i32x {
    ctx.stats.nodes += 1;
    if check_abort(ctx) {
        return 0;
    }
    if ply >= PLY_MAX {
        return eval_position(pos, ctx);
    }
    if pos.halfmove_clock >= FIFTY_MOVE_LIMIT || ctx.path.repeats(pos.key) {
        return draw_score(pos, ctx);
    }
    ctx.path.push(pos.key, pos.halfmove_clock == 0);
    let score = node(pos, depth, alpha, beta, ply, prev_move, 0, ctx);
    ctx.path.pop();
    score
}

/// Pencarian verifikasi Singular Extension pada posisi yang sama dengan mengecualikan `excluded`.
#[allow(clippy::too_many_arguments)]
pub(super) fn search_excluded(
    pos: &mut Position,
    depth: u32x,
    alpha: i32x,
    beta: i32x,
    ply: u32x,
    prev_move: u16x,
    excluded: u16x,
    ctx: &mut SearchCtx,
) -> i32x {
    node(pos, depth, alpha, beta, ply, prev_move, excluded, ctx)
}

#[allow(clippy::too_many_arguments)]
fn node(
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

    let (mut raw_eval, mut static_eval, mut eval_sharp, mut eval_uncert) =
        (-SCORE_INF, -SCORE_INF, 0i32, 0i32);
    if !in_check {
        let (ev, true_raw) =
            eval_tactical_with_raw(pos, ctx, alpha, beta, Q_EARLY_MARGIN, Q_SHARP_THRESH);
        raw_eval = true_raw;
        static_eval = ev.eval;
        eval_sharp = ev.sharpness;
        eval_uncert = ev.uncertainty;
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
        quiet_conf: eval_sharp < Q_SHARP_THRESH && eval_uncert < 40,
        static_eval,
        raw_eval,
        eval_sharp,
        eval_uncert,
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
        ctx::StagedState::empty(alpha)
    };

    search_moves(pos, info, staged, alpha_start, beta, ctx)
}

/// Pindahkan langkah `m` ke indeks 0 pada `list` bila ditemukan (untuk root iterative deepening).
pub(crate) fn move_to_front(list: &mut mv::MoveList, m: u16x) {
    for i in 0..list.count {
        if list.moves[i] == m {
            list.moves.swap(0, i);
            list.scores.swap(0, i);
            return;
        }
    }
}
#[cfg(test)]
mod tests;
