//! Pengujian integrasi LY-Net v1: format `.ly1`, FinnyTable, vektor ancaman T[32], dan evaluasi cascade.

use lingyun::core::position::board::position::Position;
use lingyun::core::position::fen;
use lingyun::core::types::types::*;
use lingyun::nn::accum::FinnyTable;
use lingyun::nn::eval::{evaluate_cascade, king_bucket_for_sq, stage1_fast, stage2_deep};
use lingyun::nn::model::{LY_FILE_LEN, LY_H_K, LyModel, load_into, validate};
use lingyun::nn::threat::extract_threat_vec;

#[test]
fn ly1_validate_rejects_corrupt_and_accepts_roundtrip() {
    assert!(!validate(&[]));
    assert!(!validate(&[0u8; 64]));
    assert!(!validate(&vec![0u8; LY_FILE_LEN - 1]));

    let mut src = Box::new(LyModel::empty());
    src.w_k[0] = 42;
    src.w_psqt[0][12] = 15;
    src.b_s1[0][0] = 7;
    src.b_head[0][0] = 11;

    let mut bytes = src.serialize();
    assert_eq!(bytes.len(), LY_FILE_LEN);
    assert!(validate(&bytes));

    // Uji deteksi korupsi checksum.
    bytes[LY_FILE_LEN - 1] ^= 1;
    assert!(!validate(&bytes));
    bytes[LY_FILE_LEN - 1] ^= 1;

    let mut dst = Box::new(LyModel::empty());
    assert!(load_into(&bytes, &mut dst));
    assert!(dst.loaded);
    assert_eq!(dst.w_k[0], 42);
    assert_eq!(dst.w_psqt[0][12], 15);
    assert_eq!(dst.b_s1[0][0], 7);
    assert_eq!(dst.b_head[0][0], 11);
}

#[test]
fn threat_vec_handles_startpos_and_empty_board() {
    let empty = Position::new();
    let t_empty = extract_threat_vec(&empty);
    assert_eq!(t_empty.len(), 32);

    let mut start = Position::new();
    assert!(fen::parse(
        &mut start,
        b"rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    ));
    let t_start = extract_threat_vec(&start);
    assert!(t_start[28] > 0, "fase permainan startpos harus > 0");
    assert_eq!(
        t_start[31], 0,
        "pasangan gajah simetris di startpos menghasilkan selisih 0"
    );
}

#[test]
fn cascade_stage1_and_stage2_with_loaded_model() {
    let mut model = Box::new(LyModel::empty());
    model.b_s1[0][0] = 50;
    model.b_head[0][0] = 80;
    model.b_head[1][0] = 80;
    model.b_head[2][0] = 80;
    model.b_head[3][0] = 80;
    model.loaded = TRUE;

    let mut pos = Position::new();
    assert!(fen::parse(
        &mut pos,
        b"rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    ));
    let mut finny = Box::new(FinnyTable::new());

    // Early-exit di Stage-1 saat jendela sempit dan sharp_fast < sharp_thresh.
    let out_s1 = evaluate_cascade(&model, &mut finny, &pos, 100, 200, 0, 20);
    assert!(out_s1.early_exit);
    assert_eq!(out_s1.eval, 50);

    // Lolos ke Stage-2 saat sharp_thresh = 0 (early-exit dimatikan).
    let out_s2 = evaluate_cascade(&model, &mut finny, &pos, -SCORE_INF, SCORE_INF, 0, 0);
    assert!(!out_s2.early_exit);
    assert_eq!(out_s2.eval, 80);

    // Verifikasi langsung stage1_fast & stage2_deep pada akumulator nol.
    let ak = [0i16; LY_H_K];
    let t = extract_threat_vec(&pos);
    let (e1, _, _, _) = stage1_fast(&model, &ak, &ak, 0, &t);
    assert_eq!(e1, 50);
    let o2 = stage2_deep(&model, &ak, &ak, &t, 0);
    assert_eq!(o2.eval, 80);

    // Pastikan king_bucket_for_sq selalu dalam rentang 0..12.
    for sq_idx in 0..64u32 {
        let (mirror, kb) = king_bucket_for_sq(sq_idx);
        assert!(mirror <= 1);
        assert!(kb < 12);
    }
}
#[test]
fn krk_won_white_to_move() {
    let mut pos = Position::new();
    assert!(fen::parse(
        &mut pos,
        b"8/4k3/8/3R4/4K3/8/8/8 w - - 0 1",
    ));
    assert_eq!(pos.score(), 523, "KRK won harus 523 cp untuk putih");
}

#[test]
fn krk_won_black_to_move() {
    let mut pos = Position::new();
    assert!(fen::parse(
        &mut pos,
        b"8/4k3/8/3R4/4K3/8/8/8 b - - 0 1",
    ));
    assert_eq!(pos.score(), -523, "KRK won harus -523 cp untuk hitam");
}

#[test]
fn krk_won_rook_cutoff() {
    let mut pos = Position::new();
    assert!(fen::parse(
        &mut pos,
        b"8/8/4k3/8/3R4/4K3/8/8 w - - 0 1",
    ));
    assert_eq!(pos.score(), 512, "KRK rook cutoff harus 512 cp");
}
#[test]
fn endgame_bare_kings_is_draw() {
    let mut pos = Position::new();
    assert!(fen::parse(
        &mut pos,
        b"8/8/4k3/8/8/4K3/8/8 w - - 0 1",
    ));
    assert_eq!(pos.score(), 0, "raja vs raja harus remi (0 cp)");
}

#[test]
fn endgame_kpk_won_detected() {
    let mut pos = Position::new();
    assert!(fen::parse(
        &mut pos,
        b"8/8/4k3/3P4/4K3/8/8/8 w - - 0 1",
    ));
    assert_eq!(pos.score(), 103, "KPK won harus terdeteksi 103 cp");
}

#[test]
fn endgame_kqk_won_detected() {
    let mut pos = Position::new();
    assert!(fen::parse(
        &mut pos,
        b"8/8/4k3/8/4Q3/4K3/8/8 w - - 0 1",
    ));
    assert_eq!(pos.score(), 976, "KQK won harus terdeteksi 976 cp");
}
