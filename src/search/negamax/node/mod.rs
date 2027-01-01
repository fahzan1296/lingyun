//! Node PVS rekursif: staged TT-move sebelum movegen, Singular Extensions + Multi-Cut,
//! lazy legality checking, tabel LMR logaritmik precomputed, razoring, anti-draw contempt,
//! flag improving, countermove, lazy SEE ordering, dan Pawn-Hash Correction History.

mod ctx;
mod pruning;
mod pvs;
mod quiet_cutoff;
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
use pvs::node;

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
}

/// Tabel reduksi LMR logaritmik `[depth 0..64][move_num 0..64]` untuk jangkauan kedalaman tinggi.
pub(super) static LMR_TABLE: LazyLock<[[u32x; 64]; 64]> = LazyLock::new(|| {
    let mut tbl = [[0u32; 64]; 64];
    for (d, row) in tbl.iter_mut().enumerate().skip(1) {
        for (m, slot) in row.iter_mut().enumerate().skip(1) {
            *slot = (0.75 + (d as f64).ln() * (m as f64).ln() / 2.0) as u32x;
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
