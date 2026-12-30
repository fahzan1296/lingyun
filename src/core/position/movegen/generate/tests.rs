//! Pengujian perft, Zobrist inkremental, dan konsistensi make/unmake.

use super::*;
use crate::core::position::fen;

fn perft_from_fen(fen_str: &str, depth: u8) -> u64x {
    let mut pos = Position::new();
    assert!(
        fen::parse(&mut pos, fen_str.as_bytes()),
        "failed FEN: {fen_str}"
    );
    perft(&mut pos, depth)
}

#[test]
fn perft_startpos_depth_1_to_4() {
    let start = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
    assert_eq!(perft_from_fen(start, 1), 20);
    assert_eq!(perft_from_fen(start, 2), 400);
    assert_eq!(perft_from_fen(start, 3), 8902);
    assert_eq!(perft_from_fen(start, 4), 197281);
}

#[test]
fn perft_kiwipete_depth_3() {
    assert_eq!(
        perft_from_fen(
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            3
        ),
        97862
    );
}

#[test]
fn zobrist_incremental_matches_recomputed_on_castling_and_all_moves() {
    let mut pos = Position::new();
    assert!(fen::parse(
        &mut pos,
        b"r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    ));
    let mut list = mv::MoveList::new();
    generate_legal(&mut pos, &mut list);
    assert_eq!(list.count, 48);
    for &m in &list.moves[..list.count] {
        execution::do_move(&mut pos, m);
        assert_eq!(pos.key, fen::key_of(&pos), "Zobrist mismatch {m:#x}");
        execution::undo_move(&mut pos);
        assert_eq!(pos.key, fen::key_of(&pos));
    }
}

#[test]
fn make_unmake_all_moves_kiwipete() {
    let mut pos = Position::new();
    assert!(fen::parse(
        &mut pos,
        b"r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    ));
    let mut list = mv::MoveList::new();
    generate_legal(&mut pos, &mut list);
    for (i, &m) in list.moves[..list.count].iter().enumerate() {
        let (k, occ, bp, bc, bo) = (
            pos.key,
            pos.occupied,
            pos.by_piece,
            pos.by_color,
            pos.board_of,
        );
        execution::do_move(&mut pos, m);
        assert_eq!(pos.occupied, pos.by_color[0] | pos.by_color[1], "occ {i}");
        execution::undo_move(&mut pos);
        assert_eq!(
            (
                pos.key,
                pos.occupied,
                pos.by_piece,
                pos.by_color,
                pos.board_of
            ),
            (k, occ, bp, bc, bo)
        );
    }
}
