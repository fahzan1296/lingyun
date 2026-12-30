//! Pengujian agresif edge-case (castling, EP, promosi, FEN, model `.ly1` penuh) dan soak test
//! multi-permainan untuk memastikan invarian papan, Zobrist, undo, dan evaluasi tetap ketat.

use lingyun::core::position::board::execution::apply::is_in_check;
use lingyun::core::position::board::execution::{do_move, undo_move};
use lingyun::core::position::board::move_ as mv;
use lingyun::core::position::board::position::Position;
use lingyun::core::position::board::square as sq;
use lingyun::core::position::fen::{key_of, parse};
use lingyun::core::position::movegen::generate::generate_legal;
use lingyun::nn::accum::FinnyTable;
use lingyun::nn::eval::evaluate_cascade;
use lingyun::nn::model::{LyModel, load_into, validate};
use lingyun::search::negamax::search_with_eval;
use lingyun::search::table::Table;
use lingyun::search::types::{SearchLimits, SearchStats};

const UPLOADED_MODEL_PATH: &str = "/working_dir/c_bacc71265a510089/artifacts/file_generation/ttl=63d/intermediate/uploaded_model/lingyun-model.ly1";

fn assert_board_invariants(pos: &Position, ctx: &str) {
    assert_eq!(pos.key, key_of(pos), "Zobrist mismatch ({ctx})");
    assert_eq!(
        pos.by_color[0] & pos.by_color[1],
        0,
        "color overlap ({ctx})"
    );
    assert_eq!(
        pos.by_color[0] | pos.by_color[1],
        pos.occupied,
        "occupied mismatch ({ctx})"
    );
    for s in 0..64u32 {
        let p = pos.board_of[s as usize];
        let bit = 1u64 << s;
        if p == sq::PIECE_NONE {
            assert_eq!(
                pos.occupied & bit,
                0,
                "board_of empty but occupied set at {s} ({ctx})"
            );
        } else {
            assert!(p < sq::PIECE_COUNT, "invalid piece {p} at {s} ({ctx})");
            assert_ne!(
                pos.by_piece[p] & bit,
                0,
                "by_piece missing {p} at {s} ({ctx})"
            );
        }
    }
}

type Snapshot = (
    [u64; 12],
    [u64; 2],
    u64,
    [usize; 64],
    u8,
    u8,
    u32,
    u16,
    u16,
    u64,
);

fn snapshot(pos: &Position) -> Snapshot {
    (
        pos.by_piece,
        pos.by_color,
        pos.occupied,
        pos.board_of,
        pos.turn,
        pos.castling,
        pos.ep,
        pos.halfmove_clock,
        pos.fullmove_number,
        pos.key,
    )
}

#[test]
fn castling_edge_cases_missing_pieces_and_attacks() {
    // FEN mengklaim KQkq padahal benteng h1/a8 hilang -> hak harus tersanitasi.
    let mut pos = Position::new();
    assert!(parse(&mut pos, b"4k3/8/8/8/8/8/8/4K3 w KQkq - 0 1"));
    assert_eq!(pos.castling, 0, "hak castling harus 0 tanpa benteng");
    let mut list = mv::MoveList::new();
    generate_legal(&mut pos, &mut list);
    for &m in list.moves.iter().take(list.count) {
        let f = mv::move_flag(m);
        assert!(f != mv::FLAG_CASTLE_K && f != mv::FLAG_CASTLE_Q);
    }

    // Raja diserang / melewati petak diserang (benteng hitam di f8) -> O-O dilarang.
    assert!(parse(&mut pos, b"4kr2/8/8/8/8/8/8/R3K2R w KQ - 0 1"));
    generate_legal(&mut pos, &mut list);
    let has_k = (0..list.count).any(|i| mv::move_flag(list.moves[i]) == mv::FLAG_CASTLE_K);
    let has_q = (0..list.count).any(|i| mv::move_flag(list.moves[i]) == mv::FLAG_CASTLE_Q);
    assert!(!has_k, "O-O melewati f1 yang diserang harus dilarang");
    assert!(has_q, "O-O-O tetap legal");

    // Menangkap benteng lawan harus mencabut hak castling lawan.
    assert!(parse(&mut pos, b"r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1"));
    let cap_h8 = mv::make_move(sq::SQ_H1, sq::SQ_H8, mv::FLAG_CAPTURE);
    let before = snapshot(&pos);
    do_move(&mut pos, cap_h8);
    assert_eq!(
        pos.castling & sq::CASTLE_BK,
        0,
        "hak k harus hilang setelah h8 ditangkap"
    );
    assert_board_invariants(&pos, "capture rook h8");
    undo_move(&mut pos);
    assert_eq!(snapshot(&pos), before, "undo capture rook h8 harus eksak");
}

#[test]
fn en_passant_pin_and_promo_rook_capture() {
    // Pin horizontal: benteng hitam di a5 mem-pin pion putih d5 saat en passant e5->e6.
    let mut pos = Position::new();
    assert!(parse(&mut pos, b"4k3/8/8/r2pP2K/8/8/8/8 w - d6 0 1"));
    let mut list = mv::MoveList::new();
    generate_legal(&mut pos, &mut list);
    let has_ep = (0..list.count).any(|i| mv::move_flag(list.moves[i]) == mv::FLAG_EP);
    assert!(
        !has_ep,
        "EP yang membuka pin horizontal ke raja harus dilarang"
    );

    // Promosi sekaligus menangkap benteng h8 harus mencabut hak castling k.
    assert!(parse(&mut pos, b"4k2r/6P1/8/8/8/8/8/4K3 w k - 0 1"));
    generate_legal(&mut pos, &mut list);
    let promo_cap = (0..list.count)
        .find(|&i| mv::move_flag(list.moves[i]) == mv::FLAG_PROMO_Q_CAPTURE)
        .expect("harus ada promosi tangkap Q");
    let m = list.moves[promo_cap];
    let before = snapshot(&pos);
    do_move(&mut pos, m);
    assert_eq!(
        pos.castling & sq::CASTLE_BK,
        0,
        "promosi tangkap h8 mencabut hak k"
    );
    assert_board_invariants(&pos, "promo capture h8");
    undo_move(&mut pos);
    assert_eq!(snapshot(&pos), before, "undo promo capture harus eksak");
}

#[test]
fn fen_edge_cases_and_fullmove_number() {
    let mut pos = Position::new();
    assert!(parse(
        &mut pos,
        b"rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 7 42"
    ));
    assert_eq!(pos.halfmove_clock, 7);
    assert_eq!(pos.fullmove_number, 42, "fullmove_number harus terbaca 42");
    assert!(
        !parse(&mut pos, b"4k3/8/8/8/8/8/8/4K3 w KK - 0 1"),
        "duplikat K ditolak"
    );
    assert!(
        !parse(&mut pos, b"4k3/8/8/8/8/8/8/4K3 w - e4 0 1"),
        "EP rank 4 ditolak"
    );
    assert!(parse(
        &mut pos,
        b"4k3/8/8/8/8/8/8/4K3 w - - 9999999999999 9999999999999"
    ));
    assert_eq!(
        pos.fullmove_number,
        u16::MAX,
        "overflow angka harus tersaturasi"
    );
}

#[test]
fn uploaded_real_ly1_model_loads_and_evaluates() {
    let Ok(bytes) = std::fs::read(UPLOADED_MODEL_PATH) else {
        return;
    };
    assert!(validate(&bytes), "header lingyun-model.ly1 harus valid");
    let mut model = Box::new(LyModel::empty());
    assert!(
        load_into(&bytes, &mut model),
        "load_into lingyun-model.ly1 harus berhasil"
    );
    assert!(model.loaded);

    let mut pos = Position::new();
    assert!(parse(
        &mut pos,
        b"rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
    ));
    let mut finny = Box::new(FinnyTable::new());
    let out = evaluate_cascade(&model, &mut finny, &pos, -30_000, 30_000, 0, 0);
    assert!(out.eval.abs() < 30_000, "eval harus wajar: {}", out.eval);

    let table = Table::with_mb(16);
    let mut stats = SearchStats::new();
    let limits = SearchLimits {
        depth_max: 6,
        ..SearchLimits::new()
    };
    let res = search_with_eval(
        &mut pos,
        &limits,
        || false,
        &table,
        &mut stats,
        &model,
        &mut finny,
    );
    assert_ne!(res.best_move, mv::FLAG_NONE);
    assert!(res.nodes > 0);
}

#[test]
fn deterministic_soak_test_invariants_and_undo() {
    let start_fens: &[&[u8]] = &[
        b"rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        b"r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        b"r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        b"rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    ];
    let mut seed: u64 = 0xDEAD_BEEF_CAFE_BABE;
    let mut total_plies = 0usize;
    for (g, fen) in start_fens.iter().enumerate() {
        let mut pos = Position::new();
        assert!(parse(&mut pos, fen));
        let mut list = mv::MoveList::new();
        for ply in 0..250 {
            assert_board_invariants(&pos, "soak loop");
            generate_legal(&mut pos, &mut list);
            if list.count == 0 {
                break;
            }
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let idx = ((seed >> 33) as usize) % list.count;
            let m = list.moves[idx];
            let us = pos.turn;
            let before = snapshot(&pos);
            do_move(&mut pos, m);
            assert!(
                !is_in_check(&pos, us),
                "legal move meninggalkan raja skak (g={g}, p={ply})"
            );
            assert_board_invariants(&pos, "after do_move");
            undo_move(&mut pos);
            assert_eq!(snapshot(&pos), before, "undo tidak eksak (g={g}, p={ply})");
            do_move(&mut pos, m);
            total_plies += 1;
        }
    }
    assert!(
        total_plies > 400,
        "soak test harus menempuh > 400 ply: {total_plies}"
    );
}
