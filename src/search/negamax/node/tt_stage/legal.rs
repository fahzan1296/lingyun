//! Validasi cepat pseudo-legalitas langkah dari transposition table.

use crate::core::position::board::move_ as mv;
use crate::core::position::board::position::Position;
use crate::core::position::board::square as sq;
use crate::core::position::movegen::attacks as at;
use crate::core::types::types::*;

/// Validasi cepat apakah `m` (dari TT) pseudo-legal pada `pos` (castling ditolak ke movegen penuh).
#[inline(always)]
pub(super) fn is_pseudo_legal_tt(pos: &Position, m: mv::Move) -> boolx {
    let f = mv::move_flag(m);
    let bad_flag = f == mv::FLAG_CASTLE_K || f == mv::FLAG_CASTLE_Q || f > mv::FLAG_PROMO_Q_CAPTURE;
    if m == 0 || m > mv::MOVE_MAX || bad_flag {
        return FALSE;
    }
    let (from, to, us) = (mv::move_from(m), mv::move_to(m), pos.turn);
    let piece = pos.piece_at(from);
    if from == to || piece >= sq::PIECE_COUNT || sq::piece_color(piece) != us {
        return FALSE;
    }
    let cap = pos.piece_at(to);
    if cap < sq::PIECE_COUNT
        && (sq::piece_color(cap) == us || sq::piece_kind(cap) == sq::PIECE_KING)
    {
        return FALSE;
    }
    let kind = sq::piece_kind(piece);

    if f == mv::FLAG_EP {
        let cap_sq = if us == sq::COLOR_WHITE {
            to.wrapping_sub(8)
        } else {
            to.wrapping_add(8)
        };
        let enemy_pawn = sq::make_piece(sq::color_flip(us), sq::PIECE_PAWN);
        return kind == sq::PIECE_PAWN
            && to == pos.ep
            && cap_sq < 64
            && cap == sq::PIECE_NONE
            && (at::pawn_attacks(from, us) & sq::bit_of(to)) != 0
            && pos.piece_at(cap_sq) == enemy_pawn;
    }

    let is_cap = mv::is_capture(m);
    if is_cap != (cap != sq::PIECE_NONE) {
        return FALSE;
    }
    if kind == sq::PIECE_PAWN {
        let white = us == sq::COLOR_WHITE;
        if f == mv::FLAG_DOUBLE {
            let sr = if white { 1 } else { 6 };
            if sq::rank_of(from) != sr {
                return FALSE;
            }
            let (mid, ok_to) = if white {
                (from + 8, to == from + 16)
            } else {
                (from - 8, from == to + 16)
            };
            return ok_to && pos.piece_at(mid) == sq::PIECE_NONE;
        }
        let promo_rank = if white { 7 } else { 0 };
        if mv::is_promo(m) != (sq::rank_of(to) == promo_rank) {
            return FALSE;
        }
        if is_cap {
            return (at::pawn_attacks(from, us) & sq::bit_of(to)) != 0;
        }
        return if white {
            to == from + 8
        } else {
            from == to + 8
        };
    }

    if f != mv::FLAG_QUIET && f != mv::FLAG_CAPTURE {
        return FALSE;
    }
    let to_bit = sq::bit_of(to);
    let atk = match kind {
        sq::PIECE_KNIGHT => at::knight_attacks(from),
        sq::PIECE_BISHOP => at::bishop_attacks(from, pos.occupied),
        sq::PIECE_ROOK => at::rook_attacks(from, pos.occupied),
        sq::PIECE_QUEEN => at::queen_attacks(from, pos.occupied),
        sq::PIECE_KING => at::king_attacks(from),
        _ => 0,
    };
    (atk & to_bit) != 0
}
