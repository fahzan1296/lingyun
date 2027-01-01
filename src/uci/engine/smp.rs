//! Driver pencarian multi-core Lazy SMP (`Threads` 1..=64) untuk mesin Lingyun
//! menggunakan tabel transposisi lockless bersama (`Arc<Table>`) tanpa salin.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};
use std::time::Instant;

use lingyun::core::position::board::move_::{FLAG_NONE, MoveList};
use lingyun::core::position::board::position::Position;
use lingyun::core::position::movegen::generate::generate_legal;
use lingyun::nn::accum::FinnyTable;
use lingyun::nn::model::LyModel;
use lingyun::search::negamax::search_with_eval;
use lingyun::search::table::Table;
use lingyun::search::types::{SearchLimits, SearchResult, SearchStats};

pub use crate::uci::engine::state::clone_pos;
use crate::uci::engine::state::{ModelStore, SMP_DONE, search_stopped};

mod info;
mod multipv;
use info::{format_move, print_info};
use multipv::run_multi_pv;

fn run_single(
    pos: &mut Position,
    table: &Table,
    model: &LyModel,
    limits: &SearchLimits,
) -> SearchResult {
    let (mut stats, mut finny) = (SearchStats::new(), Box::new(FinnyTable::new()));
    search_with_eval(
        pos,
        limits,
        search_stopped,
        table,
        &mut stats,
        model,
        &mut finny,
    )
}

/// Prediksi balasan lawan untuk mode `go ponder`: cari singkat posisi saat ini
/// (sisi lawan yang giliran) dan kembalikan langkah terbaiknya.
pub fn predicted_reply(
    pos: &mut Position,
    table: &Table,
    models: &Arc<RwLock<ModelStore>>,
    depth: u32,
) -> u16 {
    let mut limits = SearchLimits::new();
    limits.depth_max = depth;
    let m_guard = models.read().unwrap_or_else(|e| e.into_inner());
    let res = run_single(pos, table, &m_guard.ly, &limits);
    res.best_move
}

fn resolve_best(pos: &mut Position, result: &SearchResult) -> u16 {
    if result.best_move != FLAG_NONE && result.best_move != 0 {
        return result.best_move;
    }
    let mut list = MoveList::new();
    generate_legal(pos, &mut list);
    if list.count == 0 {
        FLAG_NONE
    } else {
        list.moves[0]
    }
}

fn run_smp(
    pos: &mut Position,
    table: &Arc<Table>,
    models: &Arc<RwLock<ModelStore>>,
    limits: &SearchLimits,
    threads: usize,
) -> SearchResult {
    SMP_DONE.store(false, Ordering::Relaxed);
    let total_nodes = Arc::new(AtomicU64::new(0));
    let mut handles = Vec::with_capacity(threads - 1);

    for _ in 1..threads {
        let mut h_pos = clone_pos(pos);
        let (h_table, h_models) = (table.clone(), models.clone());
        let h_limits = *limits;
        let h_nodes = total_nodes.clone();
        handles.push(std::thread::spawn(move || {
            let m_guard = h_models.read().unwrap_or_else(|e| e.into_inner());
            let res = run_single(&mut h_pos, &h_table, &m_guard.ly, &h_limits);
            h_nodes.fetch_add(res.nodes, Ordering::Relaxed);
            res
        }));
    }

    let mut best_res = {
        let m_guard = models.read().unwrap_or_else(|e| e.into_inner());
        run_single(pos, table, &m_guard.ly, limits)
    };
    // Hentikan seluruh helper thread segera setelah thread utama selesai.
    SMP_DONE.store(true, Ordering::Relaxed);
    let mut sum_nodes = best_res.nodes;
    for h in handles {
        if let Ok(hr) = h.join() {
            sum_nodes = sum_nodes.saturating_add(hr.nodes);
            if hr.best_move != 0
                && (hr.depth > best_res.depth
                    || (hr.depth == best_res.depth && hr.score > best_res.score))
            {
                best_res = hr;
            }
        }
    }
    SMP_DONE.store(false, Ordering::Relaxed);
    best_res.nodes = sum_nodes;
    best_res
}

/// Jalankan pencarian single-core, Lazy SMP, atau MultiPV lalu cetak
/// UCI `info` + `bestmove`.
#[allow(clippy::too_many_arguments)]
pub fn run_search(
    pos: &mut Position,
    table: Arc<Table>,
    models: Arc<RwLock<ModelStore>>,
    limits: &SearchLimits,
    threads: usize,
    multipv: usize,
    show_wdl: bool,
    print_line: fn(&str),
) {
    let start = Instant::now();
    let threads = threads.clamp(1, 64);
    let multipv = multipv.clamp(1, 500);

    if run_multi_pv(
        pos, &table, &models, limits, multipv, show_wdl, print_line, start,
    ) {
        return;
    }

    let mut result = if threads == 1 {
        SMP_DONE.store(false, Ordering::Relaxed);
        let m_guard = models.read().unwrap_or_else(|e| e.into_inner());
        run_single(pos, &table, &m_guard.ly, limits)
    } else {
        run_smp(pos, &table, &models, limits, threads)
    };

    result.elapsed_ms = start.elapsed().as_millis() as u64;
    print_info(&result, result.elapsed_ms, None, show_wdl, print_line);
    let best = resolve_best(pos, &result);
    print_line(&format!("bestmove {}", format_move(best)));
}
