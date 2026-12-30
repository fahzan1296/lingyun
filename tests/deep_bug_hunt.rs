//! Suite berburu bug mendalam: Perft posisi tricky, FEN round-trip & fuzz input rusak,
//! pemulihan jendela repetisi `Path`, keamanan `see_ge` pada langkah ekstrem,
//! serta uji ketahanan `to_tt_score`/`from_tt_score`.

use lingyun::core::position::board::execution::{do_move, undo_move};
use lingyun::core::position::board::move_ as mv;
use lingyun::core::position::board::position::Position;
use lingyun::core::position::board::square as sq;
use lingyun::core::position::fen::{key_of, parse, render};
use lingyun::core::position::movegen::generate::generate_legal;
use lingyun::core::types::types::SCORE_INF;
use lingyun::search::negamax::path::Path;
use lingyun::search::negamax::see::see_ge;
use lingyun::search::table::{from_tt_score, to_tt_score};

fn perft(pos: &mut Position, depth: u32) -> u64 {
    if depth == 0 {
        return 1;
    }
    let mut list = mv::MoveList::new();
    generate_legal(pos, &mut list);
    if depth == 1 {
        return list.count as u64;
    }
    let mut nodes = 0u64;
    for &m in list.moves.iter().take(list.count) {
        let k = pos.key;
        do_move(pos, m);
        nodes += perft(pos, depth - 1);
        undo_move(pos);
        debug_assert_eq!(pos.key, k, "Zobrist drift after undo");
    }
    nodes
}

#[test]
fn perft_standard_tricky_positions() {
    let cases: &[(&[u8], u32, u64)] = &[
        // Startpos
        (
            b"rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            4,
            197_281,
        ),
        // Kiwipete (castling, EP, promosi, pin)
        (
            b"r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            3,
            97_862,
        ),
        // Position 3 (EP pin & endgame)
        (b"8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 4, 43_238),
        // Position 4 (promosi & castling kompleks)
        (
            b"r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
            3,
            9_467,
        ),
        // Position 5 (pin & promosi)
        (
            b"rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
            3,
            62_379,
        ),
    ];

    for (fen, depth, expected) in cases {
        let mut pos = Position::new();
        assert!(parse(&mut pos, fen), "FEN harus valid");
        let got = perft(&mut pos, *depth);
        assert_eq!(
            got,
            *expected,
            "Perft depth {depth} mismatch pada {}",
            std::str::from_utf8(fen).unwrap_or("?")
        );
        assert_eq!(pos.key, key_of(&pos));
    }
}

#[test]
fn fen_roundtrip_and_malformed_rejection() {
    let valid_fens: &[&[u8]] = &[
        b"rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        b"r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        b"4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 12",
        b"4k3/8/8/8/8/8/8/4K3 b - - 99 65535",
    ];
    let mut pos = Position::new();
    let mut buf = [0u8; 96];
    for &fen in valid_fens {
        assert!(parse(&mut pos, fen));
        let len = render(&pos, &mut buf);
        assert_eq!(&buf[..len], fen, "FEN round-trip mismatch");
        assert_eq!(pos.key, key_of(&pos));
    }

    let invalid_fens: &[&[u8]] = &[
        b"",
        b"8/8/8/8/8/8/8 w - - 0 1",
        b"9/8/8/8/8/8/8/8 w - - 0 1",
        b"4k3/8/8/8/8/8/8/4K3 x - - 0 1",
        b"4k3/8/8/8/8/8/8/4K3 w KK - 0 1",
        b"4k3/8/8/8/8/8/8/4K3 w - e4 0 1",
        b"4k3/8/8/8/8/8/8/4K3 w - z6 0 1",
    ];
    for &bad in invalid_fens {
        assert!(!parse(&mut pos, bad), "FEN rusak harus ditolak");
    }
}

#[test]
fn path_nested_irreversible_pop_restores_all_history() {
    let mut path = Path::new();
    path.push(1, false);
    path.push(2, false);
    path.push(3, false);
    assert!(path.repeats(1));

    // Dorong beberapa langkah ireversibel bersarang, lalu pop satu per satu.
    path.push(10, true);
    assert!(!path.repeats(1));
    assert!(!path.repeats(2));
    assert!(path.repeats(10));

    path.push(20, true);
    assert!(!path.repeats(10));
    assert!(path.repeats(20));

    path.pop();
    assert!(!path.repeats(20));
    assert!(path.repeats(10));
    assert!(!path.repeats(1));

    path.pop();
    assert!(!path.repeats(10));
    assert!(path.repeats(1));
    assert!(path.repeats(2));
    assert!(path.repeats(3));
}

#[test]
fn see_ge_malformed_ep_does_not_panic() {
    let mut pos = Position::new();
    assert!(parse(&mut pos, b"4k3/8/8/8/8/8/8/4K3 w - - 0 1"));
    // EP dengan petak tujuan di rank 1 (underflow jika tidak dijaga).
    let bad_ep_w = mv::make_move(sq::SQ_A2, sq::SQ_B1, mv::FLAG_EP);
    let _ = see_ge(&pos, bad_ep_w, 0);

    assert!(parse(&mut pos, b"4k3/8/8/8/8/8/8/4K3 b - - 0 1"));
    let bad_ep_b = mv::make_move(sq::SQ_A7, sq::SQ_B8, mv::FLAG_EP);
    let _ = see_ge(&pos, bad_ep_b, 0);
}

#[test]
fn tt_mate_score_roundtrip_all_plies() {
    for ply in 0..128u32 {
        for mate_dist in 0..100i32 {
            let win = SCORE_INF - mate_dist;
            let loss = -SCORE_INF + mate_dist;
            assert_eq!(from_tt_score(to_tt_score(win, ply), ply), win);
            assert_eq!(from_tt_score(to_tt_score(loss, ply), ply), loss);
        }
        for cp in [-5000, -100, 0, 100, 5000] {
            assert_eq!(from_tt_score(to_tt_score(cp, ply), ply), cp);
        }
    }
}

#[test]
fn winning_endgame_avoids_immediate_repetition_and_finds_mate() {
    use lingyun::search::negamax::search;
    use lingyun::search::table::Table;
    use lingyun::search::types::{SearchLimits, SearchStats};

    // Posisi KQ vs K: Putih bisa segera skakmat / menang, tidak boleh memilih remis repetisi.
    let mut pos = Position::new();
    assert!(parse(&mut pos, b"k7/8/1K6/8/8/8/8/Q7 w - - 0 1"));
    let table = Table::with_mb(4);
    let mut stats = SearchStats::new();
    let limits = SearchLimits {
        depth_max: 5,
        contempt: 24,
        ..SearchLimits::default()
    };
    let res = search(&mut pos, &limits, || false, &table, &mut stats);
    assert!(res.best_move != 0);
    // Skor harus jauh di atas skor remis (menuju mate).
    assert!(
        res.score > 20_000,
        "harus menemukan jalur mate pada KQ vs K, dapat skor {}",
        res.score
    );
}

#[test]
fn psqt_score_is_exact_antisymmetric_between_white_and_black() {
    let mut pw = Position::new();
    let mut pb = Position::new();
    assert!(parse(
        &mut pw,
        b"r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"
    ));
    assert!(parse(
        &mut pb,
        b"r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 0 1"
    ));
    assert_eq!(
        pw.score(),
        -pb.score(),
        "PSQT White dan Black harus antisimetris eksak"
    );
}
