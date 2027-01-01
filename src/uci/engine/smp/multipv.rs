//! Mode MultiPV: cari N variasi terbaik berurutan dengan eksklusi langkah root.

use std::sync::{Arc, RwLock};
use std::time::Instant;

use lingyun::core::position::board::move_::FLAG_NONE;
use lingyun::core::position::board::position::Position;
use lingyun::nn::accum::FinnyTable;
use lingyun::search::negamax::search_with_eval_ex;
use lingyun::search::table::Table;
use lingyun::search::types::{SearchLimits, SearchResult, SearchStats};

use super::info::{format_move, print_info};
use super::{resolve_best, run_single};
use crate::uci::engine::state::{ModelStore, search_stopped};

/// Jalankan MultiPV bila aktif dan limit mendukung; `true` berarti output sudah dicetak.
#[allow(clippy::too_many_arguments)]
pub(super) fn run_multi_pv(
    pos: &mut Position,
    table: &Table,
    models: &Arc<RwLock<ModelStore>>,
    limits: &SearchLimits,
    multipv: usize,
    show_wdl: bool,
    print_line: fn(&str),
    start: Instant,
) -> bool {
    let can_multi = multipv > 1
        && !limits.infinite
        && (limits.depth_max > 0 || limits.move_time_ms > 0 || limits.nodes_max > 0);
    if !can_multi {
        return false;
    }

    // Setiap PV mendapat anggaran waktu terbagi; mode kedalaman tetap mencari
    // sampai kedalaman penuh per PV (biaya N x, eksplisit).
    let per_pv_time = if limits.move_time_ms > 0 {
        limits.move_time_ms / multipv as u64
    } else {
        0
    };
    let mut pv_limits = *limits;
    pv_limits.move_time_ms = per_pv_time;

    let mut excluded: Vec<u16> = Vec::with_capacity(multipv);
    let mut results: Vec<SearchResult> = Vec::with_capacity(multipv);
    let m_guard = models.read().unwrap_or_else(|e| e.into_inner());
    for _ in 0..multipv {
        table.clear();
        let mut stats = SearchStats::new();
        let mut finny = Box::new(FinnyTable::new());
        let res = search_with_eval_ex(
            pos,
            &pv_limits,
            search_stopped,
            table,
            &mut stats,
            &m_guard.ly,
            &mut finny,
            &excluded,
        );
        if res.best_move == 0 || res.best_move == FLAG_NONE {
            break;
        }
        excluded.push(res.best_move);
        results.push(res);
    }

    let elapsed = start.elapsed().as_millis() as u64;
    if results.is_empty() {
        let res = run_single(pos, table, &m_guard.ly, limits);
        print_info(&res, elapsed, None, show_wdl, print_line);
        let best = resolve_best(pos, &res);
        print_line(&format!("bestmove {}", format_move(best)));
        return true;
    }
    for (k, res) in results.iter().enumerate() {
        print_info(res, elapsed, Some(k + 1), show_wdl, print_line);
    }
    let best = resolve_best(pos, &results[0]);
    print_line(&format!("bestmove {}", format_move(best)));
    true
}
