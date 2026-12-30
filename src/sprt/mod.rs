//! SPRT (Sequential Probability Ratio Test) benchmark untuk perbandingan mesin catur.
//! Mainkan game engine vs engine secara in-process dan terapkan uji SPRT
//! untuk menentukan secara statistik apakah konfigurasi A lebih kuat dari B.

pub mod game;
pub mod harness;
pub mod stat;

pub use game::{EngineConfig, GameStatus, play_game};
pub use harness::OPENING_BOOK;
pub use harness::{SprtHarness, SprtResult};
pub use stat::{
    GameResult, SprtConfig, SprtDecision, estimate_elo, expected_score, llr_delta, sprt_bounds,
    update_llr,
};
