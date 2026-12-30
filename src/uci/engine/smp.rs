//! Driver pencarian multi-core Lazy SMP (`Threads` 1..=64) untuk mesin Lingyun
//! menggunakan tabel transposisi lockless bersama (`Arc<Table>`) tanpa salin.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};
use std::time::Instant;

use lingyun::core::position::board::move_::{FLAG_NONE, MoveList, move_to_uci};
use lingyun::core::position::board::position::Position;
use lingyun::core::position::movegen::generate::generate_legal;
use lingyun::core::types::types::SCORE_INF;
use lingyun::nn::accum::FinnyTable;
use lingyun::nn::model::LyModel;
use lingyun::search::negamax::node::MATE_MARGIN;
use lingyun::search::negamax::search_with_eval;
use lingyun::search::table::Table;
use lingyun::search::types::{SearchLimits, SearchResult, SearchStats};

pub use crate::uci::engine::state::clone_pos;
use crate::uci::engine::state::{ModelStore, SMP_DONE, search_stopped};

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

fn format_move(m: u16) -> String {
    let mut buf = [0u8; 6];
    let len = move_to_uci(m, &mut buf);
    std::str::from_utf8(&buf[..len])
        .unwrap_or("0000")
        .to_string()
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

    for tid in 1..threads {
        let mut h_pos = clone_pos(pos);
        let (h_table, h_models) = (table.clone(), models.clone());
        let d_max = if limits.depth_max > 0 {
            limits.depth_max.saturating_add((tid as u32) & 1)
        } else {
            0
        };
        let h_limits = SearchLimits {
            depth_max: d_max,
            ..*limits
        };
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

/// Jalankan pencarian single-core atau multi-core Lazy SMP dengan TT lockless bersama
/// dan cetak UCI `info` + `bestmove`.
pub fn run_search(
    pos: &mut Position,
    table: Arc<Table>,
    models: Arc<RwLock<ModelStore>>,
    limits: &SearchLimits,
    threads: usize,
    print_line: fn(&str),
) {
    let start = Instant::now();
    let threads = threads.clamp(1, 64);

    let mut result = if threads == 1 {
        SMP_DONE.store(false, Ordering::Relaxed);
        let m_guard = models.read().unwrap_or_else(|e| e.into_inner());
        run_single(pos, &table, &m_guard.ly, limits)
    } else {
        run_smp(pos, &table, &models, limits, threads)
    };

    result.elapsed_ms = start.elapsed().as_millis() as u64;
    let best = if result.best_move == FLAG_NONE || result.best_move == 0 {
        let mut list = MoveList::new();
        generate_legal(pos, &mut list);
        if list.count == 0 {
            print_line("bestmove 0000");
            return;
        }
        list.moves[0]
    } else {
        result.best_move
    };

    let best_text = format_move(best);
    let pv_parts: Vec<String> = result.pv[..result.pv_len]
        .iter()
        .copied()
        .filter(|&m| m != 0 && m != FLAG_NONE)
        .map(format_move)
        .collect();
    let pv_text = if pv_parts.is_empty() {
        best_text.clone()
    } else {
        pv_parts.join(" ")
    };

    let ms = result.elapsed_ms.max(1);
    let nps = result.nodes.saturating_mul(1000) / ms;
    let score_str = if result.score.abs() > SCORE_INF - MATE_MARGIN {
        let moves = (SCORE_INF - result.score.abs() + 1) / 2;
        format!("mate {}", if result.score < 0 { -moves } else { moves })
    } else {
        format!("cp {}", result.score)
    };
    let (d, n) = (result.depth.max(1), result.nodes);
    print_line(&format!(
        "info depth {d} score {score_str} nodes {n} time {ms} nps {nps} pv {pv_text}"
    ));
    print_line(&format!("bestmove {best_text}"));
}
