//! Engine-vs-engine selfplay: two Lingyun models play color-balanced games,
//! harvesting every position into a detailed KMRCDS01 dataset (.bin).
//!
//! Output record fields (KMRCDS01 v2): key, fen, score_cp, side_to_move,
//! game_result, ply, move_uci, pv_line, nodes, depth, time_ms, mate_score,
//! game_id, clock_ms.

use lingyun::core::position::board::execution::do_move;
use lingyun::core::position::board::move_::{FLAG_NONE, MoveList, uci_to_move};
use lingyun::core::position::board::position::Position;
use lingyun::core::position::board::square as sq;
use lingyun::core::position::fen::parse as fen_parse;
use lingyun::core::position::movegen::generate::generate_legal;
use lingyun::search::table::Table;
use lingyun_training_core::dataset::write::DatasetWriter;
use lingyun_training_core::dataset::{GameResult, Record};
use lingyun_training_core::network::model::SplitMix64;

use crate::engine::book::OpeningBook;
use crate::engine::bridge::choose_move;

/// Result of one selfplay game.
#[derive(Debug, Clone)]
pub struct SelfplayGameResult {
    pub game_id: u32,
    pub plies: usize,
    pub result: GameResult,
    pub positions: usize,
}

/// Configuration for one selfplay game.
#[derive(Debug, Clone, Copy)]
pub struct SelfplayConfig {
    pub movetime_ms: u64,
    pub max_depth: u32,
    pub min_ply: u8,
    pub max_cp: i32,
    pub hard_swing_cp: i32,
}

impl Default for SelfplayConfig {
    fn default() -> Self {
        Self {
            movetime_ms: 40,
            max_depth: 0,
            min_ply: 8,
            max_cp: 1500,
            hard_swing_cp: 150,
        }
    }
}

/// Play one selfplay game between model A and B, writing every harvested
/// position to `writer`. The game ends on checkmate, stalemate, insufficient
/// material (no legal move), a 256-ply cap, or a move that fails to parse.
pub fn play_selfplay_game(
    game_id: u32,
    model_a: &crate::engine::bridge::LoadedModel,
    model_b: &crate::engine::bridge::LoadedModel,
    book: &OpeningBook,
    cfg: SelfplayConfig,
    writer: &mut DatasetWriter,
) -> std::io::Result<SelfplayGameResult> {
    let mut pos = Position::new();
    fen_parse(&mut pos, crate::engine::bridge::STARTPOS_FEN.as_bytes());

    let mut table_a = Box::new(Table::with_mb(16));
    let mut table_b = Box::new(Table::with_mb(16));
    let mut rng = SplitMix64::new((game_id as u64).wrapping_mul(7919) ^ 0x9E37_79B9_7F4A_7C15);

    let mut positions: Vec<Record> = Vec::new();
    let mut plies = 0usize;

    // Default clock: 10 minutes (600000 ms), no increment for local selfplay.
    let mut clock_a_ms: u32 = 600_000;
    let mut clock_b_ms: u32 = 600_000;

    loop {
        let mut list = MoveList::new();
        generate_legal(&mut pos, &mut list);
        if list.count == 0 {
            let result = if pos.in_check() {
                if pos.turn == sq::COLOR_WHITE {
                    GameResult::BlackWin
                } else {
                    GameResult::WhiteWin
                }
            } else {
                GameResult::Draw
            };
            return finish_game(game_id, plies, result, positions, writer);
        }

        let a_is_white = pos.turn == sq::COLOR_WHITE;
        let model = if a_is_white { model_a } else { model_b };
        let table = if a_is_white {
            &mut table_a
        } else {
            &mut table_b
        };
        let clock = if a_is_white {
            &mut clock_a_ms
        } else {
            &mut clock_b_ms
        };

        let budget_ms = cfg.movetime_ms;
        let Some(decision) = choose_move(
            &mut pos,
            table,
            model,
            Some(book),
            budget_ms,
            cfg.max_depth,
            &mut rng,
        ) else {
            return finish_game(game_id, plies, GameResult::Draw, positions, writer);
        };

        let mv = uci_to_move(decision.uci.as_bytes(), &list);
        if mv == FLAG_NONE {
            return finish_game(game_id, plies, GameResult::Draw, positions, writer);
        }

        // Harvest the position BEFORE the move is played, with full detail.
        if plies as u8 >= cfg.min_ply && !pos.in_check() && decision.score_cp.abs() <= cfg.max_cp {
            let mut fen_buf = [0u8; 96];
            let _ = lingyun::core::position::fen::render(&pos, &mut fen_buf);

            let mut move_buf = [0u8; 8];
            let mlen = decision.uci.len().min(7);
            move_buf[..mlen].copy_from_slice(&decision.uci.as_bytes()[..mlen]);

            let record = Record {
                key: pos.key,
                fen: fen_buf,
                score_cp: decision.score_cp.clamp(-1500, 1500),
                side_to_move: pos.turn,
                game_result: GameResult::Unfinished as u8,
                ply: plies as u8,
                move_uci: move_buf,
                pv_line: [0; 32],
                nodes: decision.nodes as u32,
                depth: decision.depth as u8,
                time_ms: decision.elapsed_ms as u16,
                mate_score: 0,
                game_id,
                clock_ms: *clock,
                _pad: [0; 2],
            };
            positions.push(record);
        }

        do_move(&mut pos, mv);
        plies += 1;

        // Deduct the move's elapsed time from the mover's clock.
        let spent_ms = decision.elapsed_ms as u32;
        if a_is_white {
            clock_a_ms = clock_a_ms.saturating_sub(spent_ms);
        } else {
            clock_b_ms = clock_b_ms.saturating_sub(spent_ms);
        }

        if plies >= 256 {
            return finish_game(game_id, plies, GameResult::Draw, positions, writer);
        }
    }
}

/// Finish a game: backfill the result to all harvested positions, then write
/// every record to `writer`.
fn finish_game(
    game_id: u32,
    plies: usize,
    result: GameResult,
    mut positions: Vec<Record>,
    writer: &mut DatasetWriter,
) -> std::io::Result<SelfplayGameResult> {
    for rec in &mut positions {
        rec.game_result = result as u8;
    }
    let count = positions.len() as u64;
    for rec in &positions {
        writer.write_record(rec)?;
    }
    Ok(SelfplayGameResult {
        game_id,
        plies,
        result,
        positions: count as usize,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::env;
    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_bin() -> PathBuf {
        let mut p = env::temp_dir();
        p.push(format!(
            "lingyun_selfplay_{}.bin",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        p
    }

    #[test]
    fn selfplay_smoke_with_psqt_models() {
        let path = temp_bin();
        let model_a = crate::engine::bridge::LoadedModel::psqt_only();
        let model_b = crate::engine::bridge::LoadedModel::psqt_only();
        let book = OpeningBook::build();
        let mut writer = DatasetWriter::new(&path).unwrap();

        let res = play_selfplay_game(
            1,
            &model_a,
            &model_b,
            &book,
            SelfplayConfig {
                movetime_ms: 5,
                ..Default::default()
            },
            &mut writer,
        )
        .unwrap();
        writer.finish().unwrap();

        assert!(res.positions > 0, "must harvest at least one position");
        eprintln!(
            "[selfplay test] game={} plies={} positions={} result={:?}",
            res.game_id, res.plies, res.positions, res.result
        );

        let _ = std::fs::remove_file(&path);
    }
}
