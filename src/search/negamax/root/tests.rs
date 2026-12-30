//! Pengujian unit untuk pencarian root, deteksi mate-in-1, dan batas node.

use super::*;
use crate::core::position::fen;
use crate::search::negamax::node::MATE_MARGIN;

#[test]
fn search_root_returns_move() {
    let mut pos = Position::new();
    assert!(fen::parse(
        &mut pos,
        b"rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    ));
    let mut limits = SearchLimits::new();
    limits.depth_max = 3;
    let model = Box::new(LyModel::empty());
    let mut finny = Box::new(FinnyTable::new());
    let mut stats = SearchStats::new();
    let table = Table::with_buckets(4096);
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
    assert_ne!(res.best_move, 0);
    assert!(res.depth >= 3);
    assert!(res.nodes > 0);
    assert!(res.pv_len >= 1);
}

#[test]
fn search_finds_mate_in_one() {
    let mut pos = Position::new();
    assert!(fen::parse(
        &mut pos,
        b"r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4",
    ));
    let mut limits = SearchLimits::new();
    limits.depth_max = 2;
    let mut stats = SearchStats::new();
    let table = Table::with_buckets(4096);
    let res = search(&mut pos, &limits, || false, &table, &mut stats);

    let mut buf = [0u8; 6];
    let len = mv::move_to_uci(res.best_move, &mut buf);
    let uci = std::str::from_utf8(&buf[..len]).unwrap();
    assert_eq!(uci, "h5f7", "mesin harus menemukan skakmat Qh5xf7#");
    assert!(res.score > SCORE_INF - MATE_MARGIN);
}

#[test]
fn search_respects_nodes_max() {
    let mut pos = Position::new();
    assert!(fen::parse(
        &mut pos,
        b"rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    ));
    let mut limits = SearchLimits::new();
    limits.depth_max = 10;
    limits.nodes_max = 2000;
    let mut stats = SearchStats::new();
    let table = Table::with_buckets(4096);
    let res = search(&mut pos, &limits, || false, &table, &mut stats);
    assert!(res.nodes <= 2100);
    assert_ne!(res.best_move, 0);
}
