//! Pengujian SPRT benchmark harness.

use lingyun::sprt::game::{EngineConfig, play_game};
use lingyun::sprt::harness::SprtHarness;
use lingyun::sprt::stat::{
    GameResult, SprtConfig, SprtDecision, estimate_elo, expected_score, llr_delta, sprt_bounds,
    update_llr,
};

#[test]
fn sprt_expected_score_sanity() {
    assert!((expected_score(0) - 0.5).abs() < 1e-12);
    assert!(expected_score(100) > 0.5);
    assert!(expected_score(-100) < 0.5);
    assert!(expected_score(400) > expected_score(0));
}

#[test]
fn sprt_bounds_sanity() {
    let config = SprtConfig::default();
    let (lower, upper) = sprt_bounds(&config);
    assert!(lower < 0.0);
    assert!(upper > 0.0);
    // Symmetric when alpha == beta.
    assert!((lower + upper).abs() < 1e-12);
}

#[test]
fn sprt_llr_delta_signs() {
    let config = SprtConfig::default();
    let win_delta = llr_delta(GameResult::Win, &config);
    let draw_delta = llr_delta(GameResult::Draw, &config);
    let loss_delta = llr_delta(GameResult::Loss, &config);
    assert!(win_delta > 0.0, "win should increase LLR");
    assert!(
        (draw_delta - 0.0).abs() < 1e-12,
        "draw should not change LLR"
    );
    assert!(loss_delta < 0.0, "loss should decrease LLR");
}

#[test]
fn sprt_update_llr_crosses_upper_bound() {
    let config = SprtConfig::default();
    let (_, upper) = sprt_bounds(&config);
    let mut llr = 0.0f64;
    let mut crossed = false;
    for _ in 0..300 {
        let (new_llr, decision) = update_llr(llr, GameResult::Win, &config);
        llr = new_llr;
        if decision != SprtDecision::Continue {
            crossed = true;
            assert!(llr >= upper, "LLR should reach upper bound");
            break;
        }
    }
    assert!(crossed, "enough wins should cross upper SPRT bound");
}

#[test]
fn sprt_update_llr_crosses_lower_bound() {
    let config = SprtConfig::default();
    let (lower, _) = sprt_bounds(&config);
    let mut llr = 0.0f64;
    let mut crossed = false;
    for _ in 0..300 {
        let (new_llr, decision) = update_llr(llr, GameResult::Loss, &config);
        llr = new_llr;
        if decision != SprtDecision::Continue {
            crossed = true;
            assert!(llr <= lower, "LLR should reach lower bound");
            break;
        }
    }
    assert!(crossed, "enough losses should cross lower SPRT bound");
}

#[test]
fn sprt_estimate_elo_sanity() {
    assert!((estimate_elo(0, 0, 0) - 0.0).abs() < 1e-12);
    // 50% score = 0 elo.
    let elo = estimate_elo(10, 0, 10);
    assert!(elo.abs() < 1.0, "even score should be ~0 elo, got {}", elo);
    // All wins = max positive.
    assert!((estimate_elo(10, 0, 0) - 600.0).abs() < 1.0);
    // All losses = max negative.
    assert!((estimate_elo(0, 0, 10) - (-600.0)).abs() < 1.0);
}

#[test]
fn sprt_play_game_basic() {
    let config_a = EngineConfig {
        depth: 2,
        contempt: 0,
        threads: 1,
    };
    let config_b = EngineConfig {
        depth: 2,
        contempt: 0,
        threads: 1,
    };
    let fen = b"rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
    let (result, plies) = play_game(config_a, config_b, fen, true, 512);
    assert!(plies > 0, "game should play at least one ply");
    assert!(plies <= 512, "game should respect max plies");
    let _ = result; // result can be anything for equal configs
}

#[test]
fn sprt_play_game_different_depths() {
    let config_a = EngineConfig {
        depth: 4,
        contempt: 0,
        threads: 1,
    };
    let config_b = EngineConfig {
        depth: 2,
        contempt: 0,
        threads: 1,
    };
    let fen = b"rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
    let (result, plies) = play_game(config_a, config_b, fen, true, 512);
    assert!(plies > 0);
    assert!(plies <= 512);
    let _ = result;
}

#[test]
fn sprt_harness_runs_without_panic() {
    let config_a = EngineConfig {
        depth: 2,
        contempt: 0,
        threads: 1,
    };
    let config_b = EngineConfig {
        depth: 2,
        contempt: 0,
        threads: 1,
    };
    let config = SprtConfig::default();
    let harness = SprtHarness::new(config_a, config_b, config, 20, 256);
    let result = harness.run();
    assert_eq!(result.games, 20);
    assert_eq!(result.wins + result.draws + result.losses, result.games);
    assert!(
        result.decision == SprtDecision::Continue
            || result.decision == SprtDecision::AcceptH0
            || result.decision == SprtDecision::AcceptH1
    );
}
