//! Pengujian integrasi pencarian: taktik mate, promosi, determinisme, dan batas node/kedalaman.

use lingyun::core::position::board::move_ as mv;
use lingyun::core::position::board::position::Position;
use lingyun::core::position::fen;
use lingyun::core::types::types::SCORE_INF;
use lingyun::search::negamax::node::MATE_MARGIN;
use lingyun::search::negamax::search;
use lingyun::search::table::Table;
use lingyun::search::types::{SearchLimits, SearchStats};

fn move_uci(m: u16) -> String {
    let mut buf = [0u8; 6];
    let len = mv::move_to_uci(m, &mut buf);
    std::str::from_utf8(&buf[..len]).unwrap().to_string()
}

#[test]
fn search_finds_back_rank_mate_in_one() {
    let mut pos = Position::new();
    assert!(fen::parse(&mut pos, b"6k1/5ppp/8/8/8/8/8/3R2K1 w - - 0 1"));
    let mut limits = SearchLimits::new();
    limits.depth_max = 2;
    let table = Table::with_buckets(4096);
    let mut stats = SearchStats::new();

    let res = search(&mut pos, &limits, || false, &table, &mut stats);
    assert_eq!(move_uci(res.best_move), "d1d8");
    assert!(res.score > SCORE_INF - MATE_MARGIN);
}

#[test]
fn search_prefers_queen_promotion() {
    let mut pos = Position::new();
    assert!(fen::parse(&mut pos, b"4k3/P7/8/8/8/8/8/4K3 w - - 0 1"));
    let mut limits = SearchLimits::new();
    limits.depth_max = 3;
    let table = Table::with_buckets(4096);
    let mut stats = SearchStats::new();

    let res = search(&mut pos, &limits, || false, &table, &mut stats);
    assert_eq!(move_uci(res.best_move), "a7a8q");
    assert!(res.score > 500);
}

#[test]
fn search_is_deterministic_with_fixed_tt() {
    let fen_bytes = b"r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4";
    let mut limits = SearchLimits::new();
    limits.depth_max = 4;

    let mut pos1 = Position::new();
    assert!(fen::parse(&mut pos1, fen_bytes));
    let tt1 = Table::with_buckets(8192);
    let mut s1 = SearchStats::new();
    let r1 = search(&mut pos1, &limits, || false, &tt1, &mut s1);

    let mut pos2 = Position::new();
    assert!(fen::parse(&mut pos2, fen_bytes));
    let tt2 = Table::with_buckets(8192);
    let mut s2 = SearchStats::new();
    let r2 = search(&mut pos2, &limits, || false, &tt2, &mut s2);

    assert_eq!(r1.best_move, r2.best_move);
    assert_eq!(r1.score, r2.score);
    assert_eq!(r1.nodes, r2.nodes);
}

#[test]
fn search_honors_immediate_stop_before_any_move() {
    let mut pos = Position::new();
    assert!(fen::parse(
        &mut pos,
        b"r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 9"
    ));
    let mut limits = SearchLimits::new();
    limits.depth_max = 64;
    let table = Table::with_buckets(4096);
    let mut stats = SearchStats::new();

    let res = search(&mut pos, &limits, || true, &table, &mut stats);
    assert_eq!(res.nodes, 0);
    assert_ne!(res.best_move, 0);
}

#[test]
fn search_finds_mate_in_one_positions() {
    let cases: [(&[u8], &str); 4] = [
        (b"6k1/5ppp/8/8/8/8/8/3R2K1 w - - 0 1", "d1d8"),
        (b"6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1", "a1a8"),
        (
            b"r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 0 1",
            "h5f7",
        ),
        (b"6k1/5ppp/8/8/8/8/5PPP/1Q4K1 w - - 0 1", "b1b8"),
    ];
    for (fen_bytes, expected) in cases {
        let mut pos = Position::new();
        assert!(fen::parse(&mut pos, fen_bytes));
        let mut limits = SearchLimits::new();
        limits.depth_max = 2;
        let table = Table::with_buckets(4096);
        let mut stats = SearchStats::new();
        let res = search(&mut pos, &limits, || false, &table, &mut stats);
        assert_eq!(
            move_uci(res.best_move),
            expected,
            "FEN {}",
            std::str::from_utf8(fen_bytes).unwrap()
        );
    }
}
