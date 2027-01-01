//! Handler `setoption`: menerapkan opsi UCI ke state `Engine`.

use std::sync::atomic::Ordering;

use super::super::print_line;
use crate::uci::engine::state::Engine;

pub(crate) fn handle_setoption(engine: &Engine, name: &str, value: &str) {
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
