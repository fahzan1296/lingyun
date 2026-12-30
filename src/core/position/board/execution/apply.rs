//! do_move: terapkan gerakan dengan catatan undo, lalu unmake untuk kembali.

use crate::core::position::board::move_ as mv;
use crate::core::position::board::position::Position;
use crate::core::position::board::square as sq;
use crate::core::position::movegen::attacks::{
    bishop_attacks, king_attacks, knight_attacks, pawn_attacks, rook_attacks,
};
use crate::core::types::types::*;

/// Terapkan gerakan `m` ke `pos` dengan catatan undo. Panggil `undo_move`
/// untuk mengembalikan posisi ke keadaan sebelumnya.
#[inline(always)]
pub fn do_move(pos: &mut Position, m: mv::Move) {
    let key = pos.key;
    super::make::push_undo(pos, m, key);
    super::make::make_move(pos, m);
}

/// Periksa apakah raja sisi `us` sedang diancam setelah papan saat ini.
/// Menggunakan reverse-attack lookup O(1) langsung dari `king_sq`.
#[inline(always)]
pub fn is_in_check(pos: &Position, us: u8x) -> boolx {
    let king_sq = pos.king_square(us);
    if king_sq == sq::SQ_NONE {
        return false;
    }
    let enemy = sq::color_flip(us);
    let base = (enemy as usizex) * 6;
    // SAFETY: `enemy` adalah 0 atau 1 sehingga `base + 0..=5` selalu < `PIECE_COUNT` (12).
    unsafe {
        let enemy_pawns = *pos.by_piece.get_unchecked(base + sq::PIECE_PAWN);
        if pawn_attacks(king_sq, us) & enemy_pawns != 0 {
            return true;
        }
        let enemy_knights = *pos.by_piece.get_unchecked(base + sq::PIECE_KNIGHT);
        if knight_attacks(king_sq) & enemy_knights != 0 {
            return true;
        }
        let enemy_queens = *pos.by_piece.get_unchecked(base + sq::PIECE_QUEEN);
        let orth = *pos.by_piece.get_unchecked(base + sq::PIECE_ROOK) | enemy_queens;
        if orth != 0 && (rook_attacks(king_sq, pos.occupied) & orth) != 0 {
            return true;
        }
        let diag = *pos.by_piece.get_unchecked(base + sq::PIECE_BISHOP) | enemy_queens;
        if diag != 0 && (bishop_attacks(king_sq, pos.occupied) & diag) != 0 {
            return true;
        }
        let enemy_king = *pos.by_piece.get_unchecked(base + sq::PIECE_KING);
        (king_attacks(king_sq) & enemy_king) != 0
    }
}
