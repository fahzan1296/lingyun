//! Pengujian unit untuk Static Exchange Evaluation (SEE).

use super::*;
use crate::core::position::fen;
use crate::core::position::movegen::generate;

#[test]
fn see_distinguishes_winning_and_losing_captures() {
    // Putih punya Q di d1 dan P di e4; Hitam punya P di d5 dilindungi P di c6.
    // e4xd5 menang/impas (SEE >= 0); Qd1xd5 kalah (SEE < 0 karena Q dimakan P).
    let mut pos = Position::new();
    assert!(fen::parse(
        &mut pos,
        b"4k3/8/2p5/3p4/4P3/8/8/3QK3 w - - 0 1"
    ));
    let mut list = mv::MoveList::new();
    generate::generate_legal(&mut pos, &mut list);

    let pxd5 = mv::uci_to_move(b"e4d5", &list);
    let qxd5 = mv::uci_to_move(b"d1d5", &list);
    assert_ne!(pxd5, mv::FLAG_NONE);
    assert_ne!(qxd5, mv::FLAG_NONE);
    assert!(see_ge(&pos, pxd5, 0), "e4xd5 seharusnya SEE >= 0");
    assert!(!see_ge(&pos, qxd5, 0), "Qd1xd5 seharusnya SEE < 0");
}
