//! Eksekusi gerakan: pembaruan papan dengan jalur cepat `unsafe` unchecked,
//! validasi batas en passant, dan pembaruan kunci Zobrist benteng saat castling secara eksak.

use crate::core::position::board::move_ as mv;
use crate::core::position::board::position::{MAX_PLY, Position, UndoRecord};
use crate::core::position::board::square as sq;
use crate::core::position::movegen::zobrist as zb;
use crate::core::types::types::*;

/// Mask hak castling per petak (di-AND pada `from` dan `to` setiap gerakan).
const CASTLE_MASK: [u8x; 64] = {
    let mut m = [0x0Fu8; 64];
    m[sq::SQ_A1 as usizex] &= !sq::CASTLE_WQ;
    m[sq::SQ_E1 as usizex] &= !(sq::CASTLE_WK | sq::CASTLE_WQ);
    m[sq::SQ_H1 as usizex] &= !sq::CASTLE_WK;
    m[sq::SQ_A8 as usizex] &= !sq::CASTLE_BQ;
    m[sq::SQ_E8 as usizex] &= !(sq::CASTLE_BK | sq::CASTLE_BQ);
    m[sq::SQ_H8 as usizex] &= !sq::CASTLE_BK;
    m
};

#[inline(always)]
fn capture_at(pos: &Position, m: mv::Move) -> (u32x, usizex) {
    let to = mv::move_to(m);
    let s = if mv::move_flag(m) == mv::FLAG_EP {
        if pos.turn == sq::COLOR_WHITE {
            to.wrapping_sub(8)
        } else {
            to.wrapping_add(8)
        }
    } else {
        to
    };
    (
        s,
        if s < 64 {
            pos.piece_at(s)
        } else {
            sq::PIECE_NONE
        },
    )
}

/// Angkat bidak dari petak `s` tanpa bounds check.
#[inline(always)]
pub(crate) unsafe fn lift_unchecked(pos: &mut Position, s: u32x) -> usizex {
    debug_assert!(s < 64);
    // SAFETY: `s < 64` dan jika `piece < PIECE_COUNT` maka warna < 2.
    unsafe {
        let slot = pos.board_of.get_unchecked_mut(s as usizex);
        let piece = *slot;
        if piece != sq::PIECE_NONE {
            let bit = !(1u64 << s);
            *pos.by_piece.get_unchecked_mut(piece) &= bit;
            *pos.by_color
                .get_unchecked_mut(sq::piece_color(piece) as usizex) &= bit;
            pos.occupied &= bit;
            *slot = sq::PIECE_NONE;
        }
        piece
    }
}

/// Letakkan bidak `piece` pada petak `s` tanpa bounds check.
#[inline(always)]
pub(crate) unsafe fn place_unchecked(pos: &mut Position, piece: usizex, s: u32x) {
    debug_assert!(s < 64 && piece < sq::PIECE_COUNT);
    // SAFETY: `s < 64` dan `piece < PIECE_COUNT` sehingga `piece_color(piece) < 2`.
    unsafe {
        let bit = 1u64 << s;
        *pos.by_piece.get_unchecked_mut(piece) |= bit;
        *pos.by_color
            .get_unchecked_mut(sq::piece_color(piece) as usizex) |= bit;
        pos.occupied |= bit;
        *pos.board_of.get_unchecked_mut(s as usizex) = piece;
    }
}

/// Push catatan undo untuk posisi saat ini.
#[inline(always)]
pub fn push_undo(pos: &mut Position, m: mv::Move, key: u64x) {
    let (_, captured) = capture_at(pos, m);
    if pos.undo_len < MAX_PLY {
        // SAFETY: baru saja memastikan `pos.undo_len < MAX_PLY`.
        unsafe {
            *pos.undo.get_unchecked_mut(pos.undo_len) = UndoRecord {
                key,
                castling: pos.castling,
                ep: pos.ep,
                halfmove_clock: pos.halfmove_clock,
                fullmove_number: pos.fullmove_number,
                captured,
                m,
            };
        }
        pos.undo_len += 1;
    }
}

/// Terapkan gerakan ke papan, perbarui kunci Zobrist dan jam secara eksak.
#[inline(always)]
pub fn make_move(pos: &mut Position, m: mv::Move) {
    let (us, from, to, flag) = (pos.turn, mv::move_from(m), mv::move_to(m), mv::move_flag(m));

    // SAFETY: `from` dan `to` adalah field 6-bit dari `Move` (0..64).
    let piece = unsafe { lift_unchecked(pos, from) };
    if piece == sq::PIECE_NONE {
        return;
    }
    pos.key ^= zb::piece_key(piece, from);

    let (kind, enemy) = (sq::piece_kind(piece), sq::color_flip(us));
    let (capture_sq, captured) = capture_at(pos, m);
    if captured != sq::PIECE_NONE {
        pos.key ^= zb::piece_key(captured, capture_sq);
        // SAFETY: `capture_sq < 64` baru saja diverifikasi.
        unsafe { lift_unchecked(pos, capture_sq) };
    }

    let placed = if mv::is_promo(m) {
        sq::make_piece(us, mv::promo_kind(m))
    } else {
        piece
    };
    // SAFETY: `placed < PIECE_COUNT` dan `to < 64`.
    unsafe { place_unchecked(pos, placed, to) };
    pos.key ^= zb::piece_key(placed, to);

    if flag == mv::FLAG_CASTLE_K || flag == mv::FLAG_CASTLE_Q {
        let (rf, rt) = if to > from {
            (to.wrapping_add(1), to.wrapping_sub(1))
        } else {
            (to.wrapping_sub(2), to.wrapping_add(1))
        };
        let expected_rook = sq::make_piece(us, sq::PIECE_ROOK);
        if rf < 64 && rt < 64 && pos.piece_at(rf) == expected_rook {
            // SAFETY: `rf < 64 && rt < 64` dan benteng sudah diverifikasi.
            let rook = unsafe { lift_unchecked(pos, rf) };
            unsafe { place_unchecked(pos, rook, rt) };
            pos.key ^= zb::piece_key(rook, rf) ^ zb::piece_key(rook, rt);
        }
    }

    // SAFETY: `from` dan `to` adalah field 6-bit (0..64).
    let rights = pos.castling
        & unsafe { *CASTLE_MASK.get_unchecked(from as usizex) }
        & unsafe { *CASTLE_MASK.get_unchecked(to as usizex) };
    if rights != pos.castling {
        pos.key ^= zb::castle_key(pos.castling) ^ zb::castle_key(rights);
        pos.castling = rights;
    }

    if pos.ep != sq::SQ_NONE {
        pos.key ^= zb::ep_key(pos.ep);
    }
    pos.ep = if flag == mv::FLAG_DOUBLE {
        let ep_sq = (from + to) >> 1;
        pos.key ^= zb::ep_key(ep_sq);
        ep_sq
    } else {
        sq::SQ_NONE
    };

    pos.key ^= zb::turn_key();
    pos.turn = enemy;
    pos.halfmove_clock = if kind == sq::PIECE_PAWN || captured != sq::PIECE_NONE {
        0
    } else {
        pos.halfmove_clock.saturating_add(1)
    };
    if us == sq::COLOR_BLACK {
        pos.fullmove_number = pos.fullmove_number.saturating_add(1);
    }
}
