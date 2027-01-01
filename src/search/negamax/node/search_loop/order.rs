//! Pengurutan langkah: TT move, killer, countermove, history, continuation.

use super::super::NodeInfo;
use super::super::ctx::SearchCtx;
use crate::core::position::board::move_ as mv;
use crate::core::position::board::position::Position;
use crate::core::types::types::*;
use crate::search::negamax::see::score_all_moves;

/// Killer/countermove untuk pengurutan dan pengecekan LMR.
pub(super) struct MoveOrder {
    pub(super) killers: [u16x; 2],
    pub(super) counter: u16x,
}

/// Skor dan urutkan seluruh langkah pada list (TT move, killer, counter, history).
#[allow(clippy::too_many_arguments)]
pub(super) fn order_moves(
    pos: &Position,
    list: &mut mv::MoveList,
    info: &NodeInfo,
    ctx: &SearchCtx,
    side: usizex,
    tried_tt_move: u16x,
) -> MoveOrder {
    let counter = if info.prev_move != 0 {
        let (pf, pt) = (mv::move_from(info.prev_move), mv::move_to(info.prev_move));
        ctx.countermove[pf as usizex][pt as usizex]
    } else {
        0
    };
    let tt_hint = if tried_tt_move != 0 || info.excluded != 0 {
        0
    } else {
        info.tt_move
    };
    let killers = ctx.killer_moves[info.ply as usizex];
    let has_ch = !ctx.cont_hist.is_empty();
    let cont_row1 = if has_ch && info.prev_ch_idx != u16::MAX {
        Some(&ctx.cont_hist[info.prev_ch_idx as usizex])
    } else {
        None
    };
    let cont_row2 = if has_ch && info.prev_ch_idx2 != u16::MAX {
        Some(&ctx.cont_hist[info.prev_ch_idx2 as usizex])
    } else {
        None
    };
    score_all_moves(
        pos,
        list,
        tt_hint,
        killers,
        counter,
        &ctx.history[side],
        cont_row1,
        cont_row2,
    );
    MoveOrder { killers, counter }
}
