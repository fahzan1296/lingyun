//! Pengujian integrasi LY-Net v1: format `.ly1`, FinnyTable, vektor ancaman T[32], dan evaluasi cascade.

use lingyun::core::position::board::position::Position;
use lingyun::core::position::fen;
use lingyun::core::types::types::*;
use lingyun::nn::accum::FinnyTable;
use lingyun::nn::eval::{evaluate_cascade, king_bucket_for_sq};
use lingyun::nn::model::{LY_FILE_LEN, LyModel, load_into, validate};
use lingyun::nn::threat::extract_threat_vec;

#[test]
fn ly1_validate_rejects_corrupt_and_non_hm16() {
    assert!(!validate(&[]));
    assert!(!validate(&[0u8; 64]));
    assert!(!validate(&vec![0u8; LY_FILE_LEN - 1]));

    // Berkas `.ly1` format lama (non-HM16) harus ditolak oleh validate HM16-only.
    let mut src = Box::new(LyModel::empty());
    src.w_k[0] = 42;
    src.w_psqt[0][12] = 15;

    let bytes = src.serialize();
    assert_eq!(bytes.len(), LY_FILE_LEN);
    assert!(!validate(&bytes));
    let mut dst = Box::new(LyModel::empty());
    assert!(!load_into(&bytes, &mut dst));
    assert!(!dst.loaded);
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
fn evaluate_cascade_falls_back_to_psqt_tanpa_hm16() {
    let mut model = Box::new(LyModel::empty());
    model.loaded = TRUE;

    let mut pos = Position::new();
    assert!(fen::parse(
        &mut pos,
        b"rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    ));
    let mut finny = Box::new(FinnyTable::new());

    // Tanpa bobot HM16, evaluate_cascade jatuh balik ke PSQT dan early-exit.
    let out = evaluate_cascade(&model, &mut finny, &pos, -SCORE_INF, SCORE_INF, 0, 0);
    assert!(out.early_exit);
    assert_eq!(out.eval, pos.score());
    assert_eq!(out.sharpness, 0);
    assert_eq!(out.uncertainty, 0);

    // king_bucket_for_sq selalu dalam rentang 0..12.
    for sq_idx in 0..64u32 {
        let (mirror, kb) = king_bucket_for_sq(sq_idx);
        assert!(mirror <= 1);
        assert!(kb < 12);
    }
}
#[test]
fn krk_won_white_to_move() {
    let mut pos = Position::new();
    assert!(fen::parse(&mut pos, b"8/4k3/8/3R4/4K3/8/8/8 w - - 0 1",));
    assert_eq!(pos.score(), 523, "KRK won harus 523 cp untuk putih");
}

#[test]
fn krk_won_black_to_move() {
    let mut pos = Position::new();
    assert!(fen::parse(&mut pos, b"8/4k3/8/3R4/4K3/8/8/8 b - - 0 1",));
    assert_eq!(pos.score(), -523, "KRK won harus -523 cp untuk hitam");
}

#[test]
fn krk_won_rook_cutoff() {
    let mut pos = Position::new();
    assert!(fen::parse(&mut pos, b"8/8/4k3/8/3R4/4K3/8/8 w - - 0 1",));
    assert_eq!(pos.score(), 512, "KRK rook cutoff harus 512 cp");
}
#[test]
fn endgame_bare_kings_is_draw() {
    let mut pos = Position::new();
    assert!(fen::parse(&mut pos, b"8/8/4k3/8/8/4K3/8/8 w - - 0 1",));
    assert_eq!(pos.score(), 0, "raja vs raja harus remi (0 cp)");
}

#[test]
fn endgame_kpk_won_detected() {
    let mut pos = Position::new();
    assert!(fen::parse(&mut pos, b"8/8/4k3/3P4/4K3/8/8/8 w - - 0 1",));
    assert_eq!(pos.score(), 103, "KPK won harus terdeteksi 103 cp");
}

#[test]
fn endgame_kqk_won_detected() {
    let mut pos = Position::new();
    assert!(fen::parse(&mut pos, b"8/8/4k3/8/4Q3/4K3/8/8 w - - 0 1",));
    assert_eq!(pos.score(), 976, "KQK won harus terdeteksi 976 cp");
}
