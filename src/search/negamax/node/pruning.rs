//! Pre-move pruning (RFP, Razoring, NMP), quiet cutoff heuristics (1+2 ply cont_hist), dan finalisasi node TT.

use super::ctx::{SearchCtx, update_correction};
use super::{MATE_MARGIN, NodeInfo, negamax};
use crate::core::position::board::move_ as mv;
use crate::core::position::board::position::Position;
use crate::core::position::board::square as sq;
use crate::core::position::movegen::zobrist as zb;
use crate::core::types::types::*;
use crate::search::negamax::quiescence::quiescence;
use crate::search::negamax::see::{
    cont_hist_idx, has_non_pawn_material, update_cont_history, update_history,
};
use crate::search::table::{FLAG_EXACT, FLAG_LOWER, FLAG_UPPER, to_tt_score};

/// Coba Reverse Futility Pruning, Razoring, dan Null-Move Pruning pada non-PV node.
#[inline(always)]
pub(super) fn try_pre_move_pruning(
    pos: &mut Position,
    info: NodeInfo,
    alpha: i32x,
    beta: i32x,
    ctx: &mut SearchCtx,
) -> Option<i32x> {
    if info.is_pv
        || info.in_check
        || alpha <= -SCORE_INF + MATE_MARGIN
        || beta >= SCORE_INF - MATE_MARGIN
    {
        return None;
    }

    let rfp_margin =
        (if info.improving { 72 } else { 95 }) * (info.depth as i32x) + info.eval_uncert;
    if info.depth <= 7 && info.quiet_conf && info.static_eval - rfp_margin >= beta {
        return Some((info.static_eval + beta) / 2);
    }

    if info.depth <= 2 && info.quiet_conf && info.static_eval + 250 * (info.depth as i32x) <= alpha
    {
        let q = quiescence(pos, alpha, alpha + 1, info.ply, 0, ctx);
        if q <= alpha {
            return Some(q);
        }
    }

    if info.depth >= 3
        && info.prev_move != 0
        && info.static_eval >= beta
        && pos.occupied.count_ones() > 6
        && has_non_pawn_material(pos, pos.turn)
    {
        let saved = (pos.turn, pos.ep, pos.key, pos.castling, pos.halfmove_clock);
        pos.turn = sq::color_flip(pos.turn);
        pos.key ^= zb::turn_key();
        if saved.1 < sq::SQ_NONE {
            pos.key ^= zb::ep_key(saved.1);
            pos.ep = sq::SQ_NONE;
        }
        if !ctx.cont_hist.is_empty() {
            ctx.prev_ch_stack[info.ply as usizex] = u16::MAX;
        }
        ctx.table.prefetch(pos.key);
        // Aggressive NMP: smaller depth reduction cuts more quiet nodes.
        let r: u32x = 2 + info.depth / 4 + ((info.static_eval - beta) / 200).clamp(0, 3) as u32x;
        let nm_score = -negamax(
            pos,
            info.depth.saturating_sub(1 + r),
            -beta,
            -beta + 1,
            info.ply + 1,
            0,
            ctx,
        );
        (pos.turn, pos.ep, pos.key, pos.castling, pos.halfmove_clock) = saved;
        if !ctx.stopped && nm_score >= beta {
            return Some(if nm_score > SCORE_INF - MATE_MARGIN {
                beta
            } else {
                nm_score
            });
        }
    }
    None
}

/// Catat killer move, countermove, bonus history per sisi, continuation history 1-ply & 2-ply,
/// dan penalti history untuk langkah tenang sebelumnya.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(super) fn record_quiet_cutoff(
    ctx: &mut SearchCtx,
    side: usizex,
    ply: u32x,
    prev_move: u16x,
    prev_ch_idx: u16x,
    prev_ch_idx2: u16x,
    m: u16x,
    m_piece: u8x,
    depth: u32x,
    quiets_tried: &[(u16x, u8x)],
) {
    let k = ply as usizex;
    if ctx.killer_moves[k][0] != m {
        ctx.killer_moves[k][1] = ctx.killer_moves[k][0];
        ctx.killer_moves[k][0] = m;
    }
    if prev_move != 0 {
        ctx.countermove[mv::move_from(prev_move) as usizex][mv::move_to(prev_move) as usizex] = m;
    }
    let bonus = ((depth as i32x) * (depth as i32x) * 32).min(4096);
    let m_from = mv::move_from(m) as usizex;
    let m_to = mv::move_to(m) as usizex;
    update_history(&mut ctx.history[side][m_from][m_to], bonus);
    let has_ch = !ctx.cont_hist.is_empty();
    if has_ch && (m_piece as usizex) < 12 {
        let ch = cont_hist_idx(m_piece as usizex, m_to);
        if prev_ch_idx != u16::MAX {
            update_cont_history(&mut ctx.cont_hist[prev_ch_idx as usizex][ch], bonus);
        }
        if prev_ch_idx2 != u16::MAX {
            update_cont_history(&mut ctx.cont_hist[prev_ch_idx2 as usizex][ch], bonus);
        }
    }
    for &(qm, qpiece) in quiets_tried {
        let qf = mv::move_from(qm) as usizex;
        let qt = mv::move_to(qm) as usizex;
        update_history(&mut ctx.history[side][qf][qt], -bonus);
        if has_ch && (qpiece as usizex) < 12 {
            let qch = cont_hist_idx(qpiece as usizex, qt);
            if prev_ch_idx != u16::MAX {
                update_cont_history(&mut ctx.cont_hist[prev_ch_idx as usizex][qch], -bonus);
            }
            if prev_ch_idx2 != u16::MAX {
                update_cont_history(&mut ctx.cont_hist[prev_ch_idx2 as usizex][qch], -bonus);
            }
        }
    }
}

/// Simpan hasil node ke TT dan perbarui Correction History bila memenuhi syarat.
#[inline(always)]
pub(super) fn finish_node(
    pos: &Position,
    info: NodeInfo,
    best_score: i32x,
    best_move: u16x,
    alpha_start: i32x,
    beta: i32x,
    ctx: &mut SearchCtx,
) -> i32x {
    let flag = if best_score >= beta {
        FLAG_LOWER
    } else if best_score <= alpha_start {
        FLAG_UPPER
    } else {
        FLAG_EXACT
    };
    ctx.table.store(
        pos.key,
        to_tt_score(best_score, info.ply),
        info.depth as u16x,
        flag,
        best_move,
    );
    if !info.in_check
        && info.raw_eval != -SCORE_INF
        && best_score.abs() < SCORE_INF - MATE_MARGIN
        && (best_move == 0 || (!mv::is_capture(best_move) && !mv::is_promo(best_move)))
    {
        let usable = flag == FLAG_EXACT
            || (flag == FLAG_LOWER && best_score > info.raw_eval)
            || (flag == FLAG_UPPER && best_score < info.raw_eval);
        if usable {
            update_correction(pos, ctx, info.depth, best_score - info.raw_eval);
        }
    }
    best_score
}
