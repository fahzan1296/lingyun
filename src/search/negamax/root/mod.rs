//! Driver root search: contempt adaptif fase, ekstraksi PV, dan entri default.

mod iterate;
#[cfg(test)]
mod tests;

pub use iterate::{search_with_eval, search_with_eval_ex};

use crate::core::position::board::execution;
use crate::core::position::board::move_ as mv;
use crate::core::position::board::position::Position;
use crate::core::position::movegen::generate;
use crate::core::types::types::*;
use crate::nn::accum::FinnyTable;
use crate::nn::model::LyModel;
use crate::search::table::Table;
use crate::search::types::{PV_MAX, SearchLimits, SearchResult, SearchStats};

/// Hitung contempt efektif yang meluruh halus pada endgame namun tetap menyimpan lantai
/// anti-draw kecil agar mesin tidak membuang keunggulan/skakmat menjadi remis 3x.
#[inline(always)]
pub(super) fn phase_decaying_contempt(pos: &Position, base_contempt: i32x) -> i32x {
    if base_contempt <= 0 {
        return base_contempt;
    }
    let floor = (base_contempt / 3).max(8);
    let pieces = pos.occupied.count_ones() as i32x;
    if pieces >= 14 {
        base_contempt
    } else if pieces <= 6 {
        floor
    } else {
        floor + ((base_contempt - floor) * (pieces - 6)) / 8
    }
}

/// Ekstrak baris Principal Variation (PV) dari tabel transposisi dengan validasi legalitas.
pub(super) fn extract_pv(
    pos: &mut Position,
    table: &Table,
    root_best: u16x,
    out: &mut [u16x; PV_MAX],
) -> usizex {
    if root_best == 0 || root_best == mv::FLAG_NONE {
        return 0;
    }
    let mut len: usizex = 0;
    let mut seen_keys: [u64x; PV_MAX] = [0; PV_MAX];
    let mut cur_move = root_best;

    while len < PV_MAX && cur_move != 0 && cur_move != mv::FLAG_NONE {
        let mut list = mv::MoveList::new();
        generate::generate_legal(pos, &mut list);
        if !list.moves[..list.count].contains(&cur_move) {
            break;
        }
        seen_keys[len] = pos.key;
        out[len] = cur_move;
        len += 1;
        execution::do_move(pos, cur_move);

        if seen_keys[..len].contains(&pos.key) {
            break;
        }
        cur_move = match table.probe(pos.key) {
            Some(e) if e.best_move != 0 => e.best_move,
            _ => 0,
        };
    }

    for _ in 0..len {
        execution::undo_move(pos);
    }
    len
}

/// Driver iterative deepening dengan evaluasi PSQT default (entri praktis untuk pengujian).
pub fn search(
    pos: &mut Position,
    limits: &SearchLimits,
    stop: fn() -> bool,
    table: &Table,
    stats: &mut SearchStats,
) -> SearchResult {
    let model = Box::new(LyModel::empty());
    let mut finny = Box::new(FinnyTable::new());
    search_with_eval(pos, limits, stop, table, stats, &model, &mut finny)
}
