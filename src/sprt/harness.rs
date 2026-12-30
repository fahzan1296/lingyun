//! SPRT harness: mainkan banyak game antara dua konfigurasi dan terapkan uji SPRT.

use crate::core::types::types::*;
use crate::sprt::game::{EngineConfig, play_game};
use crate::sprt::stat::{
    estimate_elo, sprt_bounds, update_llr, GameResult, SprtConfig, SprtDecision,
};

/// Hasil akhir SPRT.
#[derive(Debug, Clone)]
pub struct SprtResult {
    pub decision: SprtDecision,
    pub llr: f64,
    pub wins: u32x,
    pub draws: u32x,
    pub losses: u32x,
    pub games: u32x,
    pub elo: f64,
    pub lower_bound: f64,
    pub upper_bound: f64,
}

/// Posisi pembuka untuk game SPRT (6 posisi standar, sama dengan `bench` UCI).
pub const OPENING_BOOK: &[&[u8]] = &[
    b"rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    b"r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    b"8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    b"r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
    b"rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    b"r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
];

/// SPRT harness.
pub struct SprtHarness {
    config: SprtConfig,
    config_a: EngineConfig,
    config_b: EngineConfig,
    max_games: u32x,
    max_plies: u32x,
}

impl SprtHarness {
    /// Buat harness baru.
    pub fn new(
        config_a: EngineConfig,
        config_b: EngineConfig,
        config: SprtConfig,
        max_games: u32x,
        max_plies: u32x,
    ) -> Self {
        Self {
            config,
            config_a,
            config_b,
            max_games,
            max_plies,
        }
    }

    /// Jalankan SPRT hingga batas terlampaui atau max_games tercapai.
    pub fn run(&self) -> SprtResult {
        let (lower, upper) = sprt_bounds(&self.config);
        let mut llr = 0.0f64;
        let mut wins: u32x = 0;
        let mut draws: u32x = 0;
        let mut losses: u32x = 0;
        let mut games: u32x = 0;
        let mut decision = SprtDecision::Continue;

        let mut opening_idx = 0usize;

        while games < self.max_games && decision == SprtDecision::Continue {
            let fen = OPENING_BOOK[opening_idx % OPENING_BOOK.len()];
            // Alternate warna: game genap A sebagai putih, game ganjil A sebagai hitam.
            let start_white_is_a = games.is_multiple_of(2);

            let (result, _plies) = play_game(
                self.config_a,
                self.config_b,
                fen,
                start_white_is_a,
                self.max_plies,
            );

            match result {
                GameResult::Win => wins += 1,
                GameResult::Draw => draws += 1,
                GameResult::Loss => losses += 1,
            }
            games += 1;

            let (new_llr, dec) = update_llr(llr, result, &self.config);
            llr = new_llr;
            decision = dec;

            opening_idx += 1;
        }

        SprtResult {
            decision,
            llr,
            wins,
            draws,
            losses,
            games,
            elo: estimate_elo(wins, draws, losses),
            lower_bound: lower,
            upper_bound: upper,
        }
    }
}
