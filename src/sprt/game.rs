//! Permainan satu game antara dua konfigurasi mesin Lingyun.
//! Setiap engine menjalankan pencarian in-process (tanpa overhead UCI).

use crate::core::position::board::move_ as mv;
use crate::core::position::board::position::Position;
use crate::core::position::board::square as sq;
use crate::core::position::fen::parse as fen_parse;
use crate::core::position::movegen::generate::generate_legal;
use crate::core::types::types::*;
use crate::search::negamax::search;
use crate::search::table::Table;
use crate::search::types::{SearchLimits, SearchStats};
use crate::sprt::stat::GameResult;

/// Konfigurasi mesin untuk satu sisi dalam game SPRT.
#[derive(Debug, Clone, Copy)]
pub struct EngineConfig {
    /// Kedalaman pencarian maksimum.
    pub depth: u32x,
    /// Contempt dalam centipawn.
    pub contempt: i32x,
    /// Jumlah thread (saat ini tidak digunakan oleh pencarian single-thread).
    pub threads: usize,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            depth: 6,
            contempt: 0,
            threads: 1,
        }
    }
}

/// Status game dari perspektif mesin A.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GameStatus {
    /// Mesin A menang.
    AWin,
    /// Mesin B menang.
    BWin,
    /// Draw.
    Draw,
}

/// Mainkan satu game dari posisi pembuka `fen`.
///
/// `start_white_is_a` menentukan apakah mesin A memulai sebagai putih.
/// Warna bergantian setiap game di luar fungsi ini (diatur oleh pemanggil).
///
/// Mengembalikan (GameResult dari perspektif mesin A, jumlah ply yang dimainkan).
pub fn play_game(
    config_a: EngineConfig,
    config_b: EngineConfig,
    fen: &[u8x],
    start_white_is_a: bool,
    max_plies: u32x,
) -> (GameResult, u32x) {
    let mut pos = Position::new();
    assert!(fen_parse(&mut pos, fen));

    let mut plies: u32x = 0;
    let mut keys: Vec<u64x> = Vec::with_capacity(512);
    keys.push(pos.key);

    loop {
        if plies >= max_plies {
            return (GameResult::Draw, plies);
        }
        // 50-move rule.
        if pos.halfmove_clock >= 100 {
            return (GameResult::Draw, plies);
        }
        // Threefold repetition.
        let rep_count = keys.iter().filter(|&&k| k == pos.key).count();
        if rep_count >= 3 {
            return (GameResult::Draw, plies);
        }

        // Generate gerakan legal untuk deteksi game over.
        let mut list = mv::MoveList::new();
        generate_legal(&mut pos, &mut list);

        if list.count == 0 {
            if pos.in_check() {
                // Checkmate: sisi yang bergerak kalah.
                let a_loses = if pos.turn == sq::COLOR_WHITE {
                    start_white_is_a // A adalah putih, A kalah
                } else {
                    !start_white_is_a // A adalah hitam, putih kalah, A menang
                };
                return if a_loses {
                    (GameResult::Loss, plies)
                } else {
                    (GameResult::Win, plies)
                };
            } else {
                return (GameResult::Draw, plies); // Stalemate.
            }
        }

        // Tentukan mesin yang akan bergerak.
        let is_a_turn = if start_white_is_a {
            pos.turn == sq::COLOR_WHITE
        } else {
            pos.turn == sq::COLOR_BLACK
        };
        let config = if is_a_turn { config_a } else { config_b };

        let table = Table::with_buckets(4096);
        let mut stats = SearchStats::new();
        let limits = SearchLimits {
            depth_max: config.depth,
            nodes_max: 0,
            time_ms: 0,
            move_time_ms: 0,
            infinite: false,
            contempt: config.contempt,
        };

        let result = search(&mut pos, &limits, || false, &table, &mut stats);
        let best = result.best_move;

        if mv::is_none(best) {
            return (GameResult::Draw, plies);
        }

        crate::core::position::board::execution::apply::do_move(&mut pos, best);
        keys.push(pos.key);
        plies += 1;
    }
}

/// Alias GameStatus ke GameResult untuk kemudahan pemanggilan.
impl From<GameStatus> for GameResult {
    fn from(s: GameStatus) -> Self {
        match s {
            GameStatus::AWin => GameResult::Win,
            GameStatus::BWin => GameResult::Loss,
            GameStatus::Draw => GameResult::Draw,
        }
    }
}
