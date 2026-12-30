//! Penanganan perintah UCI utama: `uci`, `position`, `go`, `setoption`, `perft`, `bench`, `eval`, `d`.

mod bench;
mod options;

pub use bench::{run_bench, run_bench_with_threads};

use std::io::Write;
use std::process;
use std::sync::atomic::Ordering;
use std::time::Instant;

use lingyun::core::position::board::move_::{FLAG_NONE, MoveList, uci_to_move};
use lingyun::core::position::board::position::Position;
use lingyun::core::position::execution::do_move;
use lingyun::core::position::fen::parse as fen_parse;
use lingyun::core::position::movegen;
use lingyun::core::position::movegen::generate::generate_legal;
use lingyun::core::types::types::*;

use crate::uci::engine::state::{Engine, STOP_REQUESTED};
use crate::uci::protocol::{UciCommand, parse_command};
use options::{handle_display, handle_eval, handle_go, handle_setoption, handle_uci_id};

const STARTPOS_FEN: &[u8x] = b"rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

fn set_position(pos: &mut Position, fen: Option<&str>) {
    match fen {
        Some(f) => {
            if !fen_parse(pos, f.as_bytes()) {
                eprintln!("info string invalid FEN ignored");
            }
        }
        None => {
            fen_parse(pos, STARTPOS_FEN);
        }
    }
}

fn apply_moves(pos: &mut Position, moves: &[String]) {
    let mut list = MoveList::new();
    for text in moves {
        generate_legal(pos, &mut list);
        let mv = uci_to_move(text.as_bytes(), &list);
        if mv != FLAG_NONE {
            do_move(pos, mv);
        } else {
            eprintln!("info string illegal move ignored: {text}");
            break;
        }
    }
}

pub(super) fn print_line(line: &str) {
    let mut out = std::io::stdout();
    let _ = writeln!(out, "{line}");
    let _ = out.flush();
}

/// Kirim satu baris perintah UCI ke mesin.
pub fn handle_command(engine: &Engine, line: &str) {
    match parse_command(line) {
        UciCommand::Uci => handle_uci_id(),
        UciCommand::IsReady => print_line("readyok"),
        UciCommand::UciNewGame => {
            engine.stop_and_join();
            let mut pos = engine.pos.lock().unwrap_or_else(|e| e.into_inner());
            set_position(&mut pos, None);
            drop(pos);
            engine.shared_table().clear();
        }
        UciCommand::Quit => {
            engine.stop_and_join();
            process::exit(0);
        }
        UciCommand::Stop => STOP_REQUESTED.store(true, Ordering::Relaxed),
        UciCommand::PonderHit => {
            // Ponder hit: the opponent played the expected move.
            // Continue searching with the new position.
            STOP_REQUESTED.store(false, Ordering::Relaxed);
        }
        UciCommand::Perft(depth) => {
            engine.stop_and_join();
            let mut pos = engine.pos.lock().unwrap_or_else(|e| e.into_inner());
            let start = Instant::now();
            let nodes = movegen::perft(&mut pos, depth.min(u8::MAX as u32) as u8);
            let ms = (start.elapsed().as_millis() as u64).max(1);
            print_line(&format!("perft {depth}: {nodes} ({ms} ms)"));
        }
        UciCommand::Bench(depth) => {
            engine.stop_and_join();
            run_bench(engine, depth.unwrap_or(5));
        }
        UciCommand::Eval => handle_eval(engine),
        UciCommand::Display => handle_display(engine),
        UciCommand::Go {
            depth,
            movetime,
            wtime,
            btime,
            winc,
            binc,
            movestogo,
            infinite,
            nodes,
        } => handle_go(
            engine, depth, movetime, wtime, btime, winc, binc, movestogo, infinite, nodes,
        ),
        UciCommand::Position { fen, moves } => {
            engine.stop_and_join();
            let mut pos = engine.pos.lock().unwrap_or_else(|e| e.into_inner());
            set_position(&mut pos, fen.as_deref());
            apply_moves(&mut pos, &moves);
        }
        UciCommand::SetOption { name, value } => handle_setoption(engine, &name, &value),
        UciCommand::Unknown(_) => {}
    }
}
