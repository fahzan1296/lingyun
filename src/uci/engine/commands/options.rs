//! Penanganan opsi UCI (`setoption`), `uci`, `eval`, `d`, dan `go`.

use std::sync::atomic::Ordering;

use lingyun::core::position::fen::render as fen_render;
use lingyun::core::types::types::SCORE_INF;
use lingyun::nn::accum::FinnyTable;
use lingyun::nn::eval::evaluate_cascade;
use lingyun::search::types::SearchLimits;

use super::print_line;
use crate::uci::engine::smp::run_search;
use crate::uci::engine::state::{DEADLINE_MS, Engine, STOP_REQUESTED, now_ms};
use crate::uci::engine::time::compute_budget;
use crate::uci::simd::simd_backend_name;

pub(super) fn handle_uci_id() {
    print_line("id name Lingyun 1.1 (experimental, LY-Net v1)");
    print_line("id author Fahzan Dewantara");
    print_line(&format!("info string simd {}", simd_backend_name()));
    print_line("option name Hash type spin default 16 min 1 max 2048");
    print_line("option name EvalFile type string default models/lingyun-model.ly1");
    print_line("option name Clear Hash type button");
    print_line("option name Threads type spin default 1 min 1 max 64");
    print_line("option name MoveOverhead type spin default 20 min 0 max 5000");
    print_line("option name MaxMoveTimeMs type spin default 20000 min 0 max 300000");
    print_line("option name Contempt type spin default 24 min -100 max 100");
    print_line("option name Ponder type check default false");
    print_line("option name MultiPV type spin default 1 min 1 max 500");
    print_line("option name UCI_ShowWDL type check default false");
    print_line("option name BookFile type string default \"\"");
    print_line("option name ModelFile type string default \"\"");
    print_line("uciok");
}

pub(super) fn handle_eval(engine: &Engine) {
    engine.stop_and_join();
    let pos = engine.pos.lock().unwrap_or_else(|e| e.into_inner());
    let m_guard = engine.models.read().unwrap_or_else(|e| e.into_inner());
    let mut finny = Box::new(FinnyTable::new());
    let psqt = pos.score();
    let out = evaluate_cascade(&m_guard.ly, &mut finny, &pos, -SCORE_INF, SCORE_INF, 0);
    let backend = if m_guard.ly.loaded {
        "LY-Net v1"
    } else {
        "PSQT fallback"
    };
    print_line(&format!(
        "info string eval ({backend}) cp {} psqt {}",
        out.eval, psqt
    ));
}

pub(super) fn handle_display(engine: &Engine) {
    engine.stop_and_join();
    let pos = engine.pos.lock().unwrap_or_else(|e| e.into_inner());
    let mut buf = [0u8; 96];
    let len = fen_render(&pos, &mut buf);
    let fen_str = std::str::from_utf8(&buf[..len]).unwrap_or("");
    print_line(&format!("Fen: {fen_str}"));
    print_line(&format!("Key: {:016x}", pos.key));
}

#[allow(clippy::too_many_arguments)]
pub(super) fn handle_go(
    engine: &Engine,
    depth: Option<u32>,
    movetime: Option<u64>,
    wtime: Option<u64>,
    btime: Option<u64>,
    winc: Option<u64>,
    binc: Option<u64>,
    movestogo: Option<u32>,
    infinite: bool,
    ponder: bool,
    nodes: Option<u64>,
) {
    engine.stop_and_join();
    STOP_REQUESTED.store(false, Ordering::Relaxed);
    // Coba langkah opening book (BookFile) sebelum memulai pencarian.
    if !infinite && !ponder {
        let book = engine.book.read().unwrap_or_else(|e| e.into_inner());
        if let Some(pb) = book.as_ref() {
            let mut bpos = engine.pos.lock().unwrap_or_else(|e| e.into_inner());
            let mut rng = crate::uci::book::SplitMix64::new(bpos.key ^ 0x9e37_79b9_7f4a_7c15);
            if let Some(mv) = pb.probe(&mut bpos, &mut rng) {
                print_line(&format!("bestmove {mv}"));
                return;
            }
        }
    }
    let turn = engine.pos.lock().unwrap_or_else(|e| e.into_inner()).turn;
    let overhead = engine.move_overhead_ms.load(Ordering::Relaxed);
    let max_mt = engine.max_move_time_ms.load(Ordering::Relaxed);
    let budget = compute_budget(
        turn, movetime, wtime, btime, winc, binc, movestogo, overhead, max_mt,
    );
    if ponder || infinite {
        DEADLINE_MS.store(u64::MAX, Ordering::Relaxed);
    } else {
        let deadline = budget.map_or(u64::MAX, |b| now_ms().saturating_add(b.hard_ms));
        DEADLINE_MS.store(deadline, Ordering::Relaxed);
    }
    let limits = SearchLimits {
        depth_max: if ponder { 0 } else { depth.unwrap_or(0) },
        nodes_max: if ponder { 0 } else { nodes.unwrap_or(0) },
        time_ms: 0,
        move_time_ms: if ponder || infinite {
            0
        } else {
            budget.map_or(0, |b| b.soft_ms)
        },
        infinite: infinite || ponder,
        contempt: engine.contempt.load(Ordering::Relaxed),
    };
    let threads = engine.threads.load(Ordering::Relaxed);
    let multipv = engine.multipv.load(Ordering::Relaxed);
    let show_wdl = engine.show_wdl.load(Ordering::Relaxed);
    let pos = engine.pos.clone();
    let table = engine.shared_table();
    let models = engine.models.clone();
    let handle = std::thread::spawn(move || {
        let mut pos = pos.lock().unwrap_or_else(|e| e.into_inner());
        let mut ponder_pos;
        let search_pos = if ponder {
            // Ponder tidak boleh mengubah posisi milik engine: cari pada salinan.
            ponder_pos = crate::uci::engine::state::clone_pos(&pos);
            let reply =
                crate::uci::engine::smp::predicted_reply(&mut ponder_pos, &table, &models, 6);
            if reply != 0 && reply != lingyun::core::position::board::move_::FLAG_NONE {
                lingyun::core::position::execution::do_move(&mut ponder_pos, reply);
            }
            &mut ponder_pos
        } else {
            &mut *pos
        };
        run_search(
            search_pos, table, models, &limits, threads, multipv, show_wdl, print_line,
        );
    });
    let mut guard = engine
        .search_handle
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    *guard = Some(handle);
}

pub(super) fn handle_setoption(engine: &Engine, name: &str, value: &str) {
    if name.eq_ignore_ascii_case("Hash") {
        if let Ok(mb) = value.trim().parse::<usize>() {
            let clamped = mb.clamp(1, 2048);
            engine.stop_and_join();
            engine.hash_mb.store(clamped, Ordering::Relaxed);
            engine.resize_table(clamped);
        }
    } else if name.eq_ignore_ascii_case("Clear Hash") {
        engine.stop_and_join();
        engine.shared_table().clear();
    } else if (name.eq_ignore_ascii_case("EvalFile") || name.eq_ignore_ascii_case("ModelFile"))
        && !value.is_empty()
    {
        engine.stop_and_join();
        match std::fs::read(value) {
            Ok(bytes) => {
                if engine.load_model(&bytes) {
                    print_line(&format!("info string EvalFile loaded: {value}"));
                } else {
                    print_line(&format!("info string EvalFile invalid: {value}"));
                }
            }
            Err(_) => print_line(&format!("info string EvalFile error: {value}")),
        }
    } else if name.eq_ignore_ascii_case("Threads") {
        if let Ok(n) = value.trim().parse::<usize>() {
            engine.threads.store(n.clamp(1, 64), Ordering::Relaxed);
        }
    } else if name.eq_ignore_ascii_case("MoveOverhead")
        || name.eq_ignore_ascii_case("Move Overhead")
    {
        if let Ok(ms) = value.trim().parse::<u64>() {
            engine
                .move_overhead_ms
                .store(ms.min(5000), Ordering::Relaxed);
        }
    } else if name.eq_ignore_ascii_case("MaxMoveTimeMs") {
        if let Ok(ms) = value.trim().parse::<u64>() {
            engine
                .max_move_time_ms
                .store(ms.min(300_000), Ordering::Relaxed);
        }
    } else if name.eq_ignore_ascii_case("Contempt")
        && let Ok(c) = value.trim().parse::<i32>()
    {
        engine.contempt.store(c.clamp(-100, 100), Ordering::Relaxed);
    } else if name.eq_ignore_ascii_case("Ponder") {
        if let Ok(v) = value.trim().parse::<bool>() {
            engine.ponder.store(v, Ordering::Relaxed);
        }
    } else if name.eq_ignore_ascii_case("MultiPV") {
        if let Ok(n) = value.trim().parse::<usize>() {
            engine.multipv.store(n.clamp(1, 500), Ordering::Relaxed);
        }
    } else if name.eq_ignore_ascii_case("UCI_ShowWDL") {
        if let Ok(v) = value.trim().parse::<bool>() {
            engine.show_wdl.store(v, Ordering::Relaxed);
        }
    } else if name.eq_ignore_ascii_case("BookFile") {
        *engine.book_file.write().unwrap_or_else(|e| e.into_inner()) = value.to_string();
        let loaded = if value.is_empty() {
            None
        } else {
            crate::uci::book::PolyglotBook::from_file(std::path::Path::new(value))
        };
        *engine.book.write().unwrap_or_else(|e| e.into_inner()) = loaded;
    }
}
