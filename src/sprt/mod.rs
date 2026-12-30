//! SPRT (Sequential Probability Ratio Test) benchmark untuk perbandingan mesin catur.
//! Mainkan game engine vs engine secara in-process dan terapkan uji SPRT
//! untuk menentukan secara statistik apakah konfigurasi A lebih kuat dari B.

pub mod game;
pub mod harness;
pub mod stat;

pub use game::{EngineConfig, GameStatus, play_game};
pub use harness::{SprtHarness, SprtResult};
pub use harness::OPENING_BOOK;
pub use stat::{
    estimate_elo, expected_score, GameResult, llr_delta, SprtConfig, SprtDecision, sprt_bounds,
    update_llr,
};
