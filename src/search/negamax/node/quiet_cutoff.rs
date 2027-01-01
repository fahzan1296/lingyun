//! Heuristik quiet cutoff: killer, countermove, bonus/penalti history (1-ply & 2-ply continuation).

use super::ctx::SearchCtx;
use crate::core::position::board::move_ as mv;
use crate::core::types::types::*;
use crate::search::negamax::see::{cont_hist_idx, update_cont_history, update_history};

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
    let bonus = ((depth as i32x) * (depth as i32x) * 64).min(4096);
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
