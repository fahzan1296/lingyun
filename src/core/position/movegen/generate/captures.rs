//! Pembangkit gerakan taktis saja (`generate_captures`) untuk quiescence search.

use crate::core::position::board::move_ as mv;
use crate::core::position::board::position::Position;
use crate::core::position::board::square as sq;
use crate::core::position::movegen::attacks as at;
use crate::core::types::types::*;

use super::pawns::emit_pawn_moves;

#[inline(always)]
unsafe fn emit_caps(from: u32x, mut caps: u64x, list: &mut mv::MoveList) {
    while caps != 0 {
        let to = caps.trailing_zeros();
        caps &= caps - 1;
        // SAFETY: pemanggil menjamin ruang di `MoveList`.
        unsafe { list.push_unchecked(mv::make_move(from, to, mv::FLAG_CAPTURE)) };
    }
}

/// Tambahkan hanya gerakan taktis pseudo-legal (tangkapan, en-passant, promosi) untuk quiescence.
pub fn generate_captures(pos: &Position, list: &mut mv::MoveList) {
    list.count = 0;
    let us = pos.turn;
    let them = sq::color_flip(us);
    // SAFETY: `them` adalah 0 atau 1, `base + 0..=5 < PIECE_COUNT` (12).
    unsafe {
        let them_occ = *pos.by_color.get_unchecked(them as usizex);
        let empty = !pos.occupied;
        let base = (us as usizex) * 6;
        let pawns = *pos.by_piece.get_unchecked(base + sq::PIECE_PAWN);
        emit_pawn_moves(pos, us, pawns, them_occ, empty, false, list);

        let mut bb = *pos.by_piece.get_unchecked(base + sq::PIECE_KNIGHT);
        while bb != 0 {
            let from = bb.trailing_zeros();
            bb &= bb - 1;
            emit_caps(from, at::knight_attacks(from) & them_occ, list);
        }
        let mut bb = *pos.by_piece.get_unchecked(base + sq::PIECE_BISHOP);
        while bb != 0 {
            let from = bb.trailing_zeros();
            bb &= bb - 1;
            emit_caps(
                from,
                at::bishop_attacks(from, pos.occupied) & them_occ,
                list,
            );
        }
        let mut bb = *pos.by_piece.get_unchecked(base + sq::PIECE_ROOK);
        while bb != 0 {
            let from = bb.trailing_zeros();
            bb &= bb - 1;
            emit_caps(from, at::rook_attacks(from, pos.occupied) & them_occ, list);
        }
        let mut bb = *pos.by_piece.get_unchecked(base + sq::PIECE_QUEEN);
        while bb != 0 {
            let from = bb.trailing_zeros();
            bb &= bb - 1;
            emit_caps(from, at::queen_attacks(from, pos.occupied) & them_occ, list);
        }
        let mut bb = *pos.by_piece.get_unchecked(base + sq::PIECE_KING);
        while bb != 0 {
            let from = bb.trailing_zeros();
            bb &= bb - 1;
            emit_caps(from, at::king_attacks(from) & them_occ, list);
        }
    }
}
