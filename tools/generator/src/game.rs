//! Loop satu permainan self-play untuk menghasilkan record dataset pelatihan.

use lingyun::core::position::board::execution::do_move;
use lingyun::core::position::board::move_::MoveList;
use lingyun::core::position::board::position::Position;
use lingyun::core::position::fen::{parse, render};
use lingyun::core::position::movegen::generate::generate_legal;
use lingyun::nn::accum::FinnyTable;
use lingyun::nn::model::LyModel;
use lingyun::search::negamax::search_with_eval;
use lingyun::search::table::Table;
use lingyun::search::types::{SearchLimits, SearchResult, SearchStats};
use lingyun_training_core::dataset::Record;

use crate::rng::SplitMix64;

const MAX_PLY: u32 = 220;

fn never_stop() -> bool {
    false
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(dead_code)]
pub enum GameResult {
    Unfinished = 0,
    WhiteWin = 1,
    BlackWin = 2,
    Draw = 3,
}

/// Mainkan satu permainan self-play hingga selesai atau mencapai batas ply.
pub fn play_game(
    rng: &mut SplitMix64,
    depth: u8,
    nodes_max: u64,
    ply_random: u32,
    model: &LyModel,
    table: &mut Table,
    finny: &mut FinnyTable,
) -> Option<(Vec<Record>, GameResult)> {
    let mut pos = Position::new();
    parse(
        &mut pos,
        b"rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    );
    table.clear();

    let mut records = Vec::new();
    let mut ply = 0u32;
    let (mut win_streak_w, mut win_streak_b) = (0u32, 0u32);

    loop {
        let mut moves = MoveList::new();
        generate_legal(&mut pos, &mut moves);

        if moves.count == 0 {
            let result = if pos.in_check() {
                if pos.turn == 0 {
                    GameResult::BlackWin
                } else {
                    GameResult::WhiteWin
                }
            } else {
                GameResult::Draw
            };
            return Some((records, result));
        }
        if pos.halfmove_clock >= 100 || ply >= MAX_PLY {
            return Some((records, GameResult::Draw));
        }

        let limits = SearchLimits {
            depth_max: depth.max(1) as u32,
            nodes_max,
            ..SearchLimits::new()
        };
        let mut stats = SearchStats::new();
        let search_res: SearchResult = if ply < ply_random {
            SearchResult::new()
        } else {
            search_with_eval(
                &mut pos, &limits, never_stop, table, &mut stats, model, finny,
            )
        };

        let chosen_move = if ply < ply_random || search_res.best_move == 0x4000 {
            let idx = rng.next_range(moves.count as u32) as usize;
            moves.moves[idx]
        } else {
            search_res.best_move
        };

        if ply >= ply_random {
            let mut fen_buf = [0u8; 96];
            let mut fen_out = [0u8; 96];
            let len = render(&pos, &mut fen_out);
            fen_buf[..len.min(95)].copy_from_slice(&fen_out[..len.min(95)]);

            records.push(Record {
                key: pos.key,
                fen: fen_buf,
                score_cp: search_res.score.clamp(-1500, 1500),
                side_to_move: pos.turn,
                game_result: 0,
                ply: ply as u8,
                move_uci: [0; 8],
                pv_line: [0; 32],
                nodes: stats.nodes as u32,
                depth: search_res.depth as u8,
                time_ms: 0,
                mate_score: 0,
                game_id: 0,
                clock_ms: 0,
                _pad: [0; 2],
            });

            let w_score = if pos.turn == 0 {
                search_res.score
            } else {
                -search_res.score
            };
            if w_score >= 700 {
                win_streak_w += 1;
                win_streak_b = 0;
            } else if w_score <= -700 {
                win_streak_b += 1;
                win_streak_w = 0;
            } else {
                win_streak_w = 0;
                win_streak_b = 0;
            }
            if win_streak_w >= 5 {
                return Some((records, GameResult::WhiteWin));
            }
            if win_streak_b >= 5 {
                return Some((records, GameResult::BlackWin));
            }
        }

        do_move(&mut pos, chosen_move);
        ply += 1;
    }
}
