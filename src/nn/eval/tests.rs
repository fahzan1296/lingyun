//! Pengujian unit untuk jalur evaluasi LY-Net v1 dan simetri king bucket.

use super::*;
use crate::nn::threat::T_DIM;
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
#[test]
fn tactical_head_stage1_linear_projection() {
    let mut model = Box::new(LyModel::empty());
    model.w_s1_tactical[0] = 50;
    model.w_s1_tactical[1] = -25;
    model.rebuild_simd_cache();

    let mut t: [i32x; T_DIM] = [0; T_DIM];
    t[0] = 3;
    t[1] = 2;

    let (_ef, _sf, _uf, tf) = stage1_fast_inner(
        &model,
        &[0; LY_H_K],
        &[0; LY_H_K],
        0,
        1000,
        Some(&t),
    );

    // tactical = 3*50 + 2*(-25) = 100
    assert_eq!(tf, 100);
}

#[test]
fn tactical_head_evaluate_cascade_nonzero() {
    let mut model = Box::new(LyModel::empty());
    model.w_s1_tactical[0] = 50;
    model.w_s1_tactical_mask = 1;
    model.loaded = TRUE;
    model.rebuild_simd_cache();

    let mut finny = Box::new(FinnyTable::new());
    let mut pos = Position::new();
    // Raja putih di e1, kuda hitam di f3 dan g3 menyerang cincin raja → t[0] = 2 (32 bidak, aman untuk accumulator)
    assert!(fen::parse(
        &mut pos,
        b"rnbqkbnr/pppppppp/8/8/8/5nn1/PPPPPPP1/RNBQKB1R w KQkq - 0 1",
    ));

    // sharp_thresh = 0 mencegah early exit Stage-1 (sharp_fast=0, 0<0=false)
    let out = evaluate_cascade(&model, &mut finny, &pos, -SCORE_INF, SCORE_INF, 0, 0);

    assert!(!out.early_exit);
    assert_ne!(out.tactical, 0, "tactical head harus non-nol bila w_s1_tactical[0]!=0 dan t[0]!=0");

}
