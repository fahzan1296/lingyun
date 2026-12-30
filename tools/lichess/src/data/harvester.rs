//! Per-game quiet FEN harvester and eval-swing hard-position miner.

use lingyun::core::position::board::position::Position;
use lingyun::core::position::fen::render as fen_render;
use lingyun_training_core::dataset::{GameResult, Record};

/// Captured position from a live Lichess game before final `GameResult` backfill.
#[derive(Debug, Clone)]
pub struct PendingPosition {
    pub record: Record,
    pub fen_string: String,
    pub is_hard_swing: bool,
    pub eval_swing_cp: i32,
}

/// Per-game lightweight accumulator (lives in RAM only until game ends).
pub struct GameHarvester {
    game_id: String,
    min_ply: u8,
    max_cp: i32,
    hard_swing_cp: i32,
    prev_my_score: Option<i32>,
    positions: Vec<PendingPosition>,
}

impl GameHarvester {
    pub fn new(game_id: String, min_ply: u8, max_cp: i32, hard_swing_cp: i32) -> Self {
        Self {
            game_id,
            min_ply,
            max_cp,
            hard_swing_cp,
            prev_my_score: None,
            positions: Vec::new(),
        }
    }

    /// Record a position if it passes quiet/quality filters (post-opening, not in check, bounded cp).
    pub fn observe_position(&mut self, pos: &Position, ply: usize, score_cp: i32, from_book: bool) {
        if from_book || ply < self.min_ply as usize || ply > 250 {
            return;
        }
        if pos.in_check() || score_cp.abs() > self.max_cp {
            return;
        }
        let swing = self
            .prev_my_score
            .map(|prev| (score_cp - prev).abs())
            .unwrap_or(0);
        let is_hard = self.prev_my_score.is_some() && swing >= self.hard_swing_cp;
        self.prev_my_score = Some(score_cp);

        let mut fen_out = [0u8; 96];
        let len = fen_render(pos, &mut fen_out).min(95);
        let mut fen_buf = [0u8; 96];
        fen_buf[..len].copy_from_slice(&fen_out[..len]);
        let fen_string = String::from_utf8_lossy(&fen_out[..len]).to_string();

        let record = Record {
            key: pos.key,
            fen: fen_buf,
            score_cp: score_cp.clamp(-1500, 1500),
            side_to_move: pos.turn,
            game_result: GameResult::Unfinished as u8,
            ply: ply as u8,
            move_uci: [0; 8],
            pv_line: [0; 32],
            nodes: 0,
            depth: 0,
            time_ms: 0,
            mate_score: 0,
            game_id: string_hash_u32(&self.game_id),
            clock_ms: 0,
            _pad: [0; 2],
        };
        self.positions.push(PendingPosition {
            record,
            fen_string,
            is_hard_swing: is_hard,
            eval_swing_cp: swing,
        });
    }

    /// Finalize game: backfill true `GameResult` and return all harvested positions.
    pub fn finish(mut self, result: GameResult) -> (String, Vec<PendingPosition>) {
        for p in &mut self.positions {
            p.record.game_result = result as u8;
        }
        (self.game_id, self.positions)
    }
}

/// Hash game_id string ke u32 deterministik (FNV-1a 32-bit).
fn string_hash_u32(s: &str) -> u32 {
    let mut hash: u32 = 2166136261;
    for &b in s.as_bytes() {
        hash ^= b as u32;
        hash = hash.wrapping_mul(16777619);
    }
    hash
}
