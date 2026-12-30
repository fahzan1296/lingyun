//! SPRT (Sequential Probability Ratio Test) statistik untuk perbandingan mesin catur.
//! Model logistik dengan draw ratio konstan; draw tidak berkontribusi pada LLR
//! (standar dalam pengujian mesin catur seperti Fishtest / cutechess).

use crate::core::types::types::*;

/// Hasil SPRT setelah batas terlampaui.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SprtDecision {
    /// H0 diterima (mesin A tidak lebih kuat dari mesin B).
    AcceptH0,
    /// H1 diterima (mesin A lebih kuat dari mesin B).
    AcceptH1,
    /// Masih berlanjut, batas belum terlampaui.
    Continue,
}

/// Hasil satu game dari perspektif mesin A.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GameResult {
    Win,
    Draw,
    Loss,
}

/// Konfigurasi SPRT.
#[derive(Debug, Clone, Copy)]
pub struct SprtConfig {
    /// Selisih elo under H0 (biasanya 0).
    pub elo0: i32x,
    /// Selisih elo under H1 (biasanya 5).
    pub elo1: i32x,
    /// Probabilitas kesalahan tipe I (alpha).
    pub alpha: f64,
    /// Probabilitas kesalahan tipe II (beta).
    pub beta: f64,
    /// Rasio draw yang diasumsikan (0.0 = draw tidak berkontribusi pada LLR).
    pub draw_ratio: f64,
}

impl Default for SprtConfig {
    fn default() -> Self {
        Self {
            elo0: 0,
            elo1: 5,
            alpha: 0.05,
            beta: 0.05,
            draw_ratio: 0.0,
        }
    }
}

/// Skor ekspected dari selisih elo (model logistik 400).
#[inline(always)]
pub fn expected_score(elo_diff: i32x) -> f64 {
    1.0 / (1.0 + 10.0f64.powf(-(elo_diff as f64) / 400.0))
}

/// Batas SPRT: (lower, upper).
#[inline(always)]
pub fn sprt_bounds(config: &SprtConfig) -> (f64, f64) {
    let lower = (config.beta / (1.0 - config.alpha)).ln();
    let upper = ((1.0 - config.beta) / config.alpha).ln();
    (lower, upper)
}

/// Delta LLR untuk satu hasil game.
#[inline(always)]
pub fn llr_delta(result: GameResult, config: &SprtConfig) -> f64 {
    let e0 = expected_score(config.elo0);
    let e1 = expected_score(config.elo1);
    match result {
        GameResult::Win => (e1 / e0).ln(),
        GameResult::Draw => 0.0,
        GameResult::Loss => ((1.0 - e1) / (1.0 - e0)).ln(),
    }
}

/// Perbarui LLR dan cek batas. Mengembalikan (new_llr, decision).
#[inline(always)]
pub fn update_llr(
    llr: f64,
    result: GameResult,
    config: &SprtConfig,
) -> (f64, SprtDecision) {
    let (lower, upper) = sprt_bounds(config);
    let new_llr = llr + llr_delta(result, config);
    let decision = if new_llr >= upper {
        SprtDecision::AcceptH1
    } else if new_llr <= lower {
        SprtDecision::AcceptH0
    } else {
        SprtDecision::Continue
    };
    (new_llr, decision)
}

/// Estimasi elo dari W/D/L (dari perspektif mesin A).
#[inline(always)]
pub fn estimate_elo(wins: u32x, draws: u32x, losses: u32x) -> f64 {
    let total = wins + draws + losses;
    if total == 0 {
        return 0.0;
    }
    let score = (wins as f64 + 0.5 * draws as f64) / total as f64;
    if score <= 0.01 {
        return -600.0;
    }
    if score >= 0.99 {
        return 600.0;
    }
    -400.0 * ((1.0 / score - 1.0).log10())
}
