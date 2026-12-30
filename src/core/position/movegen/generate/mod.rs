//! Pembangkit gerakan bitboard cepat (`generate_pseudo`, `generate_captures`, `generate_legal`, `perft`).

mod captures;
mod castling;
mod pawns;
#[cfg(test)]
mod tests;

use crate::core::position::board::execution;
use crate::core::position::board::execution::apply::is_in_check;
use crate::core::position::board::move_ as mv;
use crate::core::position::board::position::Position;
use crate::core::position::board::square as sq;
use crate::core::position::movegen::attacks as at;
use crate::core::types::types::*;

pub use captures::generate_captures;
use castling::generate_castling;
pub use castling::is_square_attacked;
use pawns::emit_pawn_moves;

/// Tambahkan setiap gerakan legal dari sisi yang bergerak.
pub fn generate_legal(pos: &mut Position, list: &mut mv::MoveList) {
    list.count = 0;
    generate_pseudo(pos, list);
    let mut i = 0;
    let mut kept = 0;
    while i < list.count {
        // SAFETY: `i < list.count <= MOVE_LIST_MAX` dan `kept <= i`.
        let m = unsafe { *list.moves.get_unchecked(i) };
        if legal_move_with(pos, m) {
            unsafe { *list.moves.get_unchecked_mut(kept) = m };
            kept += 1;
        }
        i += 1;
    }
    list.count = kept;
}

/// Tambahkan gerakan pseudo-legal tanpa memeriksa keamanan raja (kecuali castling).
pub fn generate_pseudo(pos: &Position, list: &mut mv::MoveList) {
    list.count = 0;
    let us = pos.turn;
    let them = sq::color_flip(us);
    // SAFETY: `us`/`them` adalah 0 atau 1, `base + 0..=5 < PIECE_COUNT` (12).
    unsafe {
        let us_occ = *pos.by_color.get_unchecked(us as usizex);
        let them_occ = *pos.by_color.get_unchecked(them as usizex);
        let empty = !pos.occupied;
        let base = (us as usizex) * 6;
        let pawns = *pos.by_piece.get_unchecked(base + sq::PIECE_PAWN);
        emit_pawn_moves(pos, us, pawns, them_occ, empty, true, list);

        let not_us = !us_occ;
        let mut bb = *pos.by_piece.get_unchecked(base + sq::PIECE_KNIGHT);
        while bb != 0 {
            let from = bb.trailing_zeros();
            bb &= bb - 1;
            emit_piece_moves(from, at::knight_attacks(from) & not_us, them_occ, list);
        }
        let mut bb = *pos.by_piece.get_unchecked(base + sq::PIECE_BISHOP);
        while bb != 0 {
            let from = bb.trailing_zeros();
            bb &= bb - 1;
            emit_piece_moves(
                from,
                at::bishop_attacks(from, pos.occupied) & not_us,
                them_occ,
                list,
            );
        }
        let mut bb = *pos.by_piece.get_unchecked(base + sq::PIECE_ROOK);
        while bb != 0 {
            let from = bb.trailing_zeros();
            bb &= bb - 1;
            emit_piece_moves(
                from,
                at::rook_attacks(from, pos.occupied) & not_us,
                them_occ,
                list,
            );
        }
        let mut bb = *pos.by_piece.get_unchecked(base + sq::PIECE_QUEEN);
        while bb != 0 {
            let from = bb.trailing_zeros();
            bb &= bb - 1;
            emit_piece_moves(
                from,
                at::queen_attacks(from, pos.occupied) & not_us,
                them_occ,
                list,
            );
        }
        let mut bb = *pos.by_piece.get_unchecked(base + sq::PIECE_KING);
        while bb != 0 {
            let from = bb.trailing_zeros();
            bb &= bb - 1;
            emit_piece_moves(from, at::king_attacks(from) & not_us, them_occ, list);
        }
    }
    if pos.castling != 0 {
        generate_castling(pos, us, list);
    }
}

#[inline(always)]
unsafe fn emit_piece_moves(from: u32x, attacks: u64x, them_occ: u64x, list: &mut mv::MoveList) {
    // SAFETY: pemanggil menjamin `list.count` memiliki ruang untuk seluruh gerakan posisi catur.
    unsafe {
        let mut caps = attacks & them_occ;
        while caps != 0 {
            let to = caps.trailing_zeros();
            caps &= caps - 1;
            list.push_unchecked(mv::make_move(from, to, mv::FLAG_CAPTURE));
        }
        let mut quiets = attacks & !them_occ;
        while quiets != 0 {
            let to = quiets.trailing_zeros();
            quiets &= quiets - 1;
            list.push_unchecked(mv::make_move(from, to, mv::FLAG_QUIET));
        }
    }
}

#[inline(always)]
fn legal_move_with(pos: &mut Position, m: mv::Move) -> boolx {
    let us = pos.turn;
    execution::do_move(pos, m);
    let safe = !is_in_check(pos, us);
    execution::undo_move(pos);
    safe
}

/// Perft (performance test) - hitung node pada kedalaman tertentu.
pub fn perft(pos: &mut Position, depth: u8) -> u64x {
    if depth == 0 {
        return 1;
    }
    let mut list = mv::MoveList::new();
    generate_pseudo(pos, &mut list);
    let us = pos.turn;
    let mut nodes: u64x = 0;
    let mut i = 0;
    while i < list.count {
        // SAFETY: `i < list.count <= MOVE_LIST_MAX`.
        let m = unsafe { *list.moves.get_unchecked(i) };
        execution::do_move(pos, m);
        if !is_in_check(pos, us) {
            nodes += if depth == 1 { 1 } else { perft(pos, depth - 1) };
        }
        execution::undo_move(pos);
        i += 1;
    }
    nodes
}
