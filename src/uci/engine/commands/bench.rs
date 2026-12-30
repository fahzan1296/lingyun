//! Benchmark deterministik `bench` / `bench-nnue` pada 6 posisi standar.

use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Instant;

use lingyun::core::position::board::position::Position;
use lingyun::core::position::fen::parse as fen_parse;
use lingyun::nn::accum::FinnyTable;
use lingyun::nn::model::LyModel;
use lingyun::search::negamax::search_with_eval;
use lingyun::search::table::Table;
use lingyun::search::types::{SearchLimits, SearchStats};

use super::print_line;
use crate::uci::engine::smp::clone_pos;
use crate::uci::engine::state::Engine;

/// Himpunan posisi deterministik untuk perintah `bench`.
const BENCH_FENS: &[&[u8]] = &[
    b"rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    b"r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    b"8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    b"r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
    b"rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    b"r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
];

fn run_pos_worker(
    pos: &mut Position,
    table: &Table,
    engine: &Engine,
    synth: Option<&LyModel>,
    limits: &SearchLimits,
) -> u64 {
    let mut finny = Box::new(FinnyTable::new());
    let mut stats = SearchStats::new();
    if let Some(sm) = synth {
        search_with_eval(pos, limits, || false, table, &mut stats, sm, &mut finny).nodes
    } else {
        let m_guard = engine.models.read().unwrap_or_else(|e| e.into_inner());
        search_with_eval(
            pos,
            limits,
            || false,
            table,
            &mut stats,
            &m_guard.ly,
            &mut finny,
        )
        .nodes
    }
}

/// Jalankan benchmark deterministik pada `BENCH_FENS` dengan kedalaman `depth` dan jumlah `threads`.
pub fn run_bench_with_threads(engine: &Engine, depth: u32, threads: usize, force_nnue: bool) {
    let depth = depth.clamp(1, 64);
    let threads = threads.clamp(1, 64);
    let synth = if force_nnue {
        Some(Arc::from(LyModel::synthetic_bench()))
    } else {
        None
    };
    let table = Arc::new(Table::with_mb(32));
    let mut total_nodes: u64 = 0;
    let start = Instant::now();

    for &fen in BENCH_FENS {
        let mut pos = Position::new();
        if !fen_parse(&mut pos, fen) {
            continue;
        }
        let mut limits = SearchLimits::new();
        limits.depth_max = depth;

        if threads == 1 {
            let nodes = run_pos_worker(&mut pos, &table, engine, synth.as_deref(), &limits);
            total_nodes = total_nodes.saturating_add(nodes);
        } else {
            let mut handles = Vec::with_capacity(threads);
            for _ in 0..threads {
                let mut h_pos = clone_pos(&pos);
                let h_table = table.clone();
                let h_models = engine.models.clone();
                let h_synth = synth.clone();
                let h_limits = SearchLimits {
                    depth_max: depth,
                    ..SearchLimits::new()
                };
                handles.push(std::thread::spawn(move || {
                    let mut finny = Box::new(FinnyTable::new());
                    let mut stats = SearchStats::new();
                    if let Some(ref sm) = h_synth {
                        search_with_eval(
                            &mut h_pos,
                            &h_limits,
                            || false,
                            &h_table,
                            &mut stats,
                            sm,
                            &mut finny,
                        )
                        .nodes
                    } else {
                        let m_guard = h_models.read().unwrap_or_else(|e| e.into_inner());
                        search_with_eval(
                            &mut h_pos,
                            &h_limits,
                            || false,
                            &h_table,
                            &mut stats,
                            &m_guard.ly,
                            &mut finny,
                        )
                        .nodes
                    }
                }));
            }
            for h in handles {
                if let Ok(n) = h.join() {
                    total_nodes = total_nodes.saturating_add(n);
                }
            }
        }
    }

    let ms = (start.elapsed().as_millis() as u64).max(1);
    let nps = total_nodes.saturating_mul(1000) / ms;
    let loaded = engine
        .models
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .ly
        .loaded;
    let mode = if force_nnue || loaded {
        "LY-Net v1"
    } else {
        "PSQT"
    };
    print_line(&format!(
        "info string bench ({mode}, threads {threads}) depth {depth} positions {} nodes {total_nodes} time {ms} nps {nps}",
        BENCH_FENS.len()
    ));
}

/// Jalankan benchmark deterministik dengan jumlah thread saat ini pada `BENCH_FENS`.
pub fn run_bench(engine: &Engine, depth: u32) {
    let threads = engine.threads.load(Ordering::Relaxed);
    run_bench_with_threads(engine, depth, threads, false);
}
