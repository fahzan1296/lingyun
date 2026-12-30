//! Pembangkit castling legal dengan validasi petak raja/benteng dan pemeriksaan serangan O(1).

use crate::core::position::board::move_ as mv;
use crate::core::position::board::position::Position;
use crate::core::position::board::square as sq;
use crate::core::position::movegen::attacks as at;
use crate::core::types::types::*;

/// Pembangkit gerakan castling dengan verifikasi penuh: hak, posisi raja/benteng, petak kosong, dan keamanan.
#[inline(always)]
pub(super) fn generate_castling(pos: &Position, us: u8x, list: &mut mv::MoveList) {
    let them = sq::color_flip(us);
    let occ = pos.occupied;
    let king = sq::make_piece(us, sq::PIECE_KING);
    let rook = sq::make_piece(us, sq::PIECE_ROOK);
    if us == sq::COLOR_WHITE {
        if pos.piece_at(sq::SQ_E1) != king {
            return;
        }
        if pos.castling & sq::CASTLE_WK != 0
            && pos.piece_at(sq::SQ_H1) == rook
            && (occ & ((1u64 << sq::SQ_F1) | (1u64 << sq::SQ_G1))) == 0
            && !is_square_attacked(pos, sq::SQ_E1, them)
            && !is_square_attacked(pos, sq::SQ_F1, them)
            && !is_square_attacked(pos, sq::SQ_G1, them)
        {
            list.push(mv::make_move(sq::SQ_E1, sq::SQ_G1, mv::FLAG_CASTLE_K));
        }
        if pos.castling & sq::CASTLE_WQ != 0
            && pos.piece_at(sq::SQ_A1) == rook
            && (occ & ((1u64 << sq::SQ_D1) | (1u64 << sq::SQ_C1) | (1u64 << sq::SQ_B1))) == 0
            && !is_square_attacked(pos, sq::SQ_E1, them)
            && !is_square_attacked(pos, sq::SQ_D1, them)
            && !is_square_attacked(pos, sq::SQ_C1, them)
        {
            list.push(mv::make_move(sq::SQ_E1, sq::SQ_C1, mv::FLAG_CASTLE_Q));
        }
    } else {
        if pos.piece_at(sq::SQ_E8) != king {
            return;
        }
        if pos.castling & sq::CASTLE_BK != 0
            && pos.piece_at(sq::SQ_H8) == rook
            && (occ & ((1u64 << sq::SQ_F8) | (1u64 << sq::SQ_G8))) == 0
            && !is_square_attacked(pos, sq::SQ_E8, them)
            && !is_square_attacked(pos, sq::SQ_F8, them)
            && !is_square_attacked(pos, sq::SQ_G8, them)
        {
            list.push(mv::make_move(sq::SQ_E8, sq::SQ_G8, mv::FLAG_CASTLE_K));
        }
        if pos.castling & sq::CASTLE_BQ != 0
            && pos.piece_at(sq::SQ_A8) == rook
            && (occ & ((1u64 << sq::SQ_D8) | (1u64 << sq::SQ_C8) | (1u64 << sq::SQ_B8))) == 0
            && !is_square_attacked(pos, sq::SQ_E8, them)
            && !is_square_attacked(pos, sq::SQ_D8, them)
            && !is_square_attacked(pos, sq::SQ_C8, them)
        {
            list.push(mv::make_move(sq::SQ_E8, sq::SQ_C8, mv::FLAG_CASTLE_Q));
        }
    }
}

/// Benar jika petak `target` diserang oleh sisi `by` (O(1) reverse lookup).
#[inline(always)]
pub fn is_square_attacked(pos: &Position, target: u32x, by: u8x) -> boolx {
    let base = (by as usizex) * 6;
    // SAFETY: `by` adalah 0 atau 1 sehingga `base + 0..=5` < `PIECE_COUNT` (12).
    unsafe {
        if at::pawn_attacks(target, sq::color_flip(by))
            & *pos.by_piece.get_unchecked(base + sq::PIECE_PAWN)
            != 0
        {
            return true;
        }
        if at::knight_attacks(target) & *pos.by_piece.get_unchecked(base + sq::PIECE_KNIGHT) != 0 {
            return true;
        }
        let queens = *pos.by_piece.get_unchecked(base + sq::PIECE_QUEEN);
        let orth = *pos.by_piece.get_unchecked(base + sq::PIECE_ROOK) | queens;
        if orth != 0 && (at::rook_attacks(target, pos.occupied) & orth) != 0 {
            return true;
        }
        let diag = *pos.by_piece.get_unchecked(base + sq::PIECE_BISHOP) | queens;
        if diag != 0 && (at::bishop_attacks(target, pos.occupied) & diag) != 0 {
            return true;
        }
        (at::king_attacks(target) & *pos.by_piece.get_unchecked(base + sq::PIECE_KING)) != 0
    }
}
