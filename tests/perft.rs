//! Pengujian perft lintas-modul: memverifikasi jumlah langkah legal terhadap nilai referensi baku.

use lingyun::core::position::board::position::Position;
use lingyun::core::position::fen;
use lingyun::core::position::movegen;

#[test]
fn perft_startpos() {
    let cases = [(1, 20u64), (2, 400), (3, 8_902), (4, 197_281)];
    for (depth, expected) in cases {
        let mut pos = Position::new();
        assert!(fen::parse(
            &mut pos,
            b"rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        ));
        assert_eq!(movegen::perft(&mut pos, depth), expected);
    }
}

#[test]
fn perft_kiwipete() {
    let cases = [(1, 48u64), (2, 2_039), (3, 97_862)];
    for (depth, expected) in cases {
        let mut pos = Position::new();
        assert!(fen::parse(
            &mut pos,
            b"r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        ));
        assert_eq!(movegen::perft(&mut pos, depth), expected);
    }
}

#[test]
fn perft_position3_endgame_ep_pin() {
    let cases = [(1, 14u64), (2, 191), (3, 2_812), (4, 43_238)];
    for (depth, expected) in cases {
        let mut pos = Position::new();
        assert!(fen::parse(
            &mut pos,
            b"8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        ));
        assert_eq!(movegen::perft(&mut pos, depth), expected);
    }
}

#[test]
fn perft_position4_promotions() {
    let cases = [(1, 6u64), (2, 264), (3, 9_467)];
    for (depth, expected) in cases {
        let mut pos = Position::new();
        assert!(fen::parse(
            &mut pos,
            b"r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        ));
        assert_eq!(movegen::perft(&mut pos, depth), expected);
    }
}

#[test]
fn perft_position5_edwards() {
    let cases = [(1, 44u64), (2, 1_486), (3, 62_379)];
    for (depth, expected) in cases {
        let mut pos = Position::new();
        assert!(fen::parse(
            &mut pos,
            b"rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        ));
        assert_eq!(movegen::perft(&mut pos, depth), expected);
    }
}

#[test]
fn perft_position6_middlegame() {
    let cases = [(1, 46u64), (2, 2_079), (3, 89_890)];
    for (depth, expected) in cases {
        let mut pos = Position::new();
        assert!(fen::parse(
            &mut pos,
            b"r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
        ));
        assert_eq!(movegen::perft(&mut pos, depth), expected);
    }
}

#[test]
fn perft_castling_rights_variants() {
    let mut pos = Position::new();
    assert!(fen::parse(
        &mut pos,
        b"r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1"
    ));
    assert_eq!(movegen::perft(&mut pos, 1), 26);

    assert!(fen::parse(&mut pos, b"r3k2r/8/8/8/8/8/8/R3K2R w Q - 0 1"));
    assert_eq!(movegen::perft(&mut pos, 1), 25);

    assert!(fen::parse(&mut pos, b"r3k2r/8/8/8/8/8/8/R3K2R w - - 0 1"));
    assert_eq!(movegen::perft(&mut pos, 1), 24);
}
#[test]
fn perft_kpk_won_white_to_move() {
    let cases = [(1, 7u64), (2, 40), (3, 309)];
    for (depth, expected) in cases {
        let mut pos = Position::new();
        assert!(fen::parse(
            &mut pos,
            b"8/8/4k3/3P4/4K3/8/8/8 w - - 0 1",
        ));
        assert_eq!(movegen::perft(&mut pos, depth), expected);
    }
}

#[test]
fn perft_kpk_drawn_black_to_move() {
    let cases = [(1, 5u64), (2, 36), (3, 149)];
    for (depth, expected) in cases {
        let mut pos = Position::new();
        assert!(fen::parse(
            &mut pos,
            b"8/4k3/3P4/4K3/8/8/8/8 b - - 0 1",
        ));
        assert_eq!(movegen::perft(&mut pos, depth), expected);
    }
}
