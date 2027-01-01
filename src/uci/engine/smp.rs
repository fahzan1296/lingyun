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
use lingyun::search::negamax::{search_with_eval, search_with_eval_ex};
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

fn format_move(m: u16) -> String {
    let mut buf = [0u8; 6];
    let len = move_to_uci(m, &mut buf);
    std::str::from_utf8(&buf[..len])
        .unwrap_or("0000")
        .to_string()
}
fn score_str(score: i32) -> String {
    if score.abs() > SCORE_INF - MATE_MARGIN {
        let moves = (SCORE_INF - score.abs() + 1) / 2;
        format!("mate {}", if score < 0 { -moves } else { moves })
    } else {
        format!("cp {}", score)
    }
}

fn pv_text(result: &SearchResult) -> String {
    let best_text = format_move(result.best_move);
    let parts: Vec<String> = result.pv[..result.pv_len]
        .iter()
        .copied()
        .filter(|&m| m != 0 && m != FLAG_NONE)
        .map(format_move)
        .collect();
    if parts.is_empty() {
        best_text
    } else {
        parts.join(" ")
    }
}

fn wdl_text(score: i32) -> String {
    if score.abs() > SCORE_INF - MATE_MARGIN {
        return if score > 0 {
            "1000 0 0".to_string()
        } else {
            "0 0 1000".to_string()
        };
    }
    let cp = score.clamp(-3000, 3000) as f64;
    let w_raw = 1.0 / (1.0 + (-cp / 400.0).exp());
    let draw = 0.5 * (1.0 - (2.0 * w_raw - 1.0).abs());
    let win = (1.0 - draw) * w_raw;
    let loss = 1.0 - win - draw;
    format!(
        "{} {} {}",
        (win * 1000.0).round() as i32,
        (draw * 1000.0).round() as i32,
        (loss * 1000.0).round() as i32
    )
}

fn print_info(
    result: &SearchResult,
    elapsed_ms: u64,
    multipv: Option<usize>,
    show_wdl: bool,
    print_line: fn(&str),
) {
    let ms = elapsed_ms.max(1);
    let nps = result.nodes.saturating_mul(1000) / ms;
    let mp = multipv.map(|m| format!("multipv {m} ")).unwrap_or_default();
    let wdl = if show_wdl {
        format!(" wdl {}", wdl_text(result.score))
    } else {
        String::new()
    };
    print_line(&format!(
        "info depth {} score {}{} nodes {} time {} nps {} {mp}pv {}",
        result.depth.max(1),
        score_str(result.score),
        wdl,
        result.nodes,
        ms,
        nps,
        pv_text(result)
    ));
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

/// Jalankan pencarian single-core, Lazy SMP, atau MultiPV (Threads=1) lalu cetak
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
    let can_multi = multipv > 1
        && !limits.infinite
        && (limits.depth_max > 0 || limits.move_time_ms > 0 || limits.nodes_max > 0);

    if can_multi {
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
                &table,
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
            let res = run_single(pos, &table, &m_guard.ly, limits);
            print_info(&res, elapsed, None, show_wdl, print_line);
            let best = resolve_best(pos, &res);
            print_line(&format!("bestmove {}", format_move(best)));
            return;
        }
        for (k, res) in results.iter().enumerate() {
            print_info(res, elapsed, Some(k + 1), show_wdl, print_line);
        }
        let best = resolve_best(pos, &results[0]);
        print_line(&format!("bestmove {}", format_move(best)));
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
