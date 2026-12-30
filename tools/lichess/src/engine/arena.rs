//! Fast local in-process Elo Arena Gate: pits a candidate `.ly1` model against
//! a baseline model across color-balanced opening book positions before promoting to Lichess.

use std::path::Path;

use lingyun::core::position::board::execution::do_move;
use lingyun::core::position::board::move_::{FLAG_NONE, MoveList, uci_to_move};
use lingyun::core::position::board::position::Position;
use lingyun::core::position::board::square as sq;
use lingyun::core::position::fen::parse as fen_parse;
use lingyun::core::position::movegen::generate::generate_legal;
use lingyun::search::table::Table;
use lingyun_training_core::dataset::GameResult;
use lingyun_training_core::network::model::SplitMix64;

use crate::engine::book::OpeningBook;
use crate::engine::bridge::{LoadedModel, STARTPOS_FEN, choose_move};

#[derive(Debug, Clone, Copy)]
pub struct ArenaReport {
    pub games: usize,
    pub candidate_wins: usize,
    pub draws: usize,
    pub candidate_losses: usize,
    pub score_pct: f64,
    pub elo_diff: f64,
    pub promote: bool,
}

/// Run a color-balanced local match between `candidate_path` and `baseline_path`.
pub fn run_arena_gate(
    candidate_path: &Path,
    baseline_path: &Path,
    games: usize,
    movetime_ms: u64,
    max_depth: u32,
) -> ArenaReport {
    let cand = LoadedModel::from_file(candidate_path);
    let base = LoadedModel::from_file(baseline_path);
    let book = OpeningBook::build();
    let total_games = games.max(2);

    let mut wins = 0usize;
    let mut draws = 0usize;
    let mut losses = 0usize;

    for g in 0..total_games {
        let cand_is_white = g % 2 == 0;
        let seed = 0xA5A5_1234_u64.wrapping_add((g / 2) as u64 * 7919);
        let res = play_arena_game(
            &cand,
            &base,
            &book,
            cand_is_white,
            movetime_ms,
            max_depth,
            seed,
        );
        match (res, cand_is_white) {
            (GameResult::WhiteWin, true) | (GameResult::BlackWin, false) => wins += 1,
            (GameResult::WhiteWin, false) | (GameResult::BlackWin, true) => losses += 1,
            _ => draws += 1,
        }
    }

    let score = (wins as f64 + 0.5 * draws as f64) / (total_games as f64);
    let clamped = score.clamp(0.01, 0.99);
    let elo_diff = -400.0 * (1.0 / clamped - 1.0).log10();
    ArenaReport {
        games: total_games,
        candidate_wins: wins,
        draws,
        candidate_losses: losses,
        score_pct: score * 100.0,
        elo_diff,
        promote: score >= 0.52,
    }
}

fn play_arena_game(
    cand: &LoadedModel,
    base: &LoadedModel,
    book: &OpeningBook,
    cand_is_white: bool,
    movetime_ms: u64,
    max_depth: u32,
    seed: u64,
) -> GameResult {
    let mut pos = Position::new();
    fen_parse(&mut pos, STARTPOS_FEN.as_bytes());
    let mut table_w = Box::new(Table::with_mb(16));
    let mut table_b = Box::new(Table::with_mb(16));
    let mut rng = SplitMix64::new(seed);
    let mut list = MoveList::new();

    for ply in 0..160usize {
        generate_legal(&mut pos, &mut list);
        if list.count == 0 {
            return if pos.in_check() {
                if pos.turn == sq::COLOR_WHITE {
                    GameResult::BlackWin
                } else {
                    GameResult::WhiteWin
                }
            } else {
                GameResult::Draw
            };
        }
        let use_cand = (pos.turn == sq::COLOR_WHITE) == cand_is_white;
        let model = if use_cand { cand } else { base };
        let table = if pos.turn == sq::COLOR_WHITE {
            &mut table_w
        } else {
            &mut table_b
        };
        let use_book = if ply < 6 { Some(book) } else { None };
        let Some(dec) = choose_move(
            &mut pos,
            table,
            model,
            use_book,
            movetime_ms,
            max_depth,
            &mut rng,
        ) else {
            return GameResult::Draw;
        };
        let mv = uci_to_move(dec.uci.as_bytes(), &list);
        if mv == FLAG_NONE {
            return GameResult::Draw;
        }
        do_move(&mut pos, mv);
    }
    GameResult::Draw
}
