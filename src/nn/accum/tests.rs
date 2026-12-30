//! Pengujian unit untuk pembaruan inkremental FinnyTable dan PSQT O(1).

use super::*;
use crate::core::position::board::execution;
use crate::core::position::board::move_::MoveList;
use crate::core::position::fen;
use crate::core::position::movegen::generate;

#[test]
fn incremental_refresh_matches_full_rebuild() {
    let mut model = Box::new(LyModel::empty());
    for (i, w) in model.w_k.iter_mut().enumerate() {
        *w = ((i % 17) as i16) - 8;
    }
    for bias in &mut model.b_acc {
        for (h, slot) in bias.iter_mut().enumerate() {
            *slot = (h % 11) as i16;
        }
    }
    for (k, row) in model.w_psqt.iter_mut().enumerate() {
        for (s, cell) in row.iter_mut().enumerate() {
            *cell = ((k * 31 + s) % 97) as i16;
        }
    }

    let mut pos = Position::new();
    assert!(fen::parse(
        &mut pos,
        b"rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    ));

    let ks = pos.king_square(0);
    let mut inc = Box::new(FinnyTable::new());
    inc.refresh_ks(0, ks, &pos, &model);

    let mut list = MoveList::new();
    generate::generate_legal(&mut pos, &mut list);
    execution::do_move(&mut pos, list.moves[0]);
    assert!(inc.entry_stale_ks(0, ks as usizex, &pos));
    inc.refresh_ks(0, ks, &pos, &model);

    let mut fresh = Box::new(FinnyTable::new());
    fresh.refresh_ks(0, ks, &pos, &model);

    assert_eq!(
        inc.entry_ks_ref(0, ks as usizex).acc,
        fresh.entry_ks_ref(0, ks as usizex).acc
    );
    assert_eq!(
        inc.entry_ks_ref(0, ks as usizex).psqt_side,
        fresh.entry_ks_ref(0, ks as usizex).psqt_side
    );
}
