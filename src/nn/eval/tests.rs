//! Pengujian unit untuk jalur evaluasi LY-Net v1 dan simetri king bucket.

use super::*;
use crate::core::position::fen;

#[test]
fn king_bucket_all_12_reachable_and_symmetric() {
    let mut seen = [false; 12];
    for sq_idx in 0..64u32 {
        let (_, kb) = king_bucket_for_sq(sq_idx);
        let (_, kb_m) = king_bucket_for_sq(sq_idx ^ 7);
        assert_eq!(kb, kb_m, "simetri cermin gagal pada petak {sq_idx}");
        seen[kb] = true;
    }
    assert!(seen.iter().all(|&s| s));
}

#[test]
fn unloaded_model_falls_back_to_psqt() {
    let model = Box::new(LyModel::empty());
    let mut finny = Box::new(FinnyTable::new());
    let mut pos = Position::new();
    assert!(fen::parse(
        &mut pos,
        b"rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1",
    ));
    let out = evaluate_cascade(&model, &mut finny, &pos, -SCORE_INF, SCORE_INF, 0, 64);
    assert!(out.early_exit);
    assert_eq!(out.eval, pos.score());
}

#[test]
fn loaded_zero_model_triggers_stage1_early_exit() {
    let mut model = Box::new(LyModel::empty());
    model.loaded = TRUE;
    let mut finny = Box::new(FinnyTable::new());
    let mut pos = Position::new();
    assert!(fen::parse(
        &mut pos,
        b"rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    ));
    let out = evaluate_cascade(&model, &mut finny, &pos, 100, 200, 0, 20);
    assert!(out.early_exit);
    assert_eq!(out.eval, 0);
    assert_eq!(out.sharpness, 0);
    assert_eq!(out.uncertainty, 0);
}
