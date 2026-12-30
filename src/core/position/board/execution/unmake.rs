//! Undo: pulihkan posisi dari catatan terakhir dengan jalur cepat `unsafe` unchecked.

use crate::core::position::board::execution::make::{lift_unchecked, place_unchecked};
use crate::core::position::board::move_ as mv;
use crate::core::position::board::position::{MAX_PLY, Position, UndoRecord};
use crate::core::position::board::square as sq;

/// Push catatan untuk gerakan yang akan diterapkan.
#[inline(always)]
pub fn push_undo_record(pos: &mut Position, m: mv::Move) {
    let record = UndoRecord {
        key: pos.key,
        castling: pos.castling,
        ep: pos.ep,
        halfmove_clock: pos.halfmove_clock,
        fullmove_number: pos.fullmove_number,
        captured: sq::PIECE_NONE,
        m,
    };
    if pos.undo_len < MAX_PLY {
        // SAFETY: baru saja memeriksa `pos.undo_len < MAX_PLY`.
        unsafe {
            *pos.undo.get_unchecked_mut(pos.undo_len) = record;
        }
        pos.undo_len += 1;
    }
}

/// Undo gerakan yang dicatat terakhir.
#[inline(always)]
pub fn undo_move(pos: &mut Position) {
    if pos.undo_len == 0 {
        return;
    }
    pos.undo_len -= 1;
    // SAFETY: `pos.undo_len` sebelumnya > 0 dan <= `MAX_PLY`, sehingga kini < `MAX_PLY`.
    let record = unsafe { *pos.undo.get_unchecked(pos.undo_len) };
    let m = record.m;

    let enemy = pos.turn;
    let us = sq::color_flip(enemy);
    pos.turn = us;

    let (from, to, flag) = (mv::move_from(m), mv::move_to(m), mv::move_flag(m));

    // SAFETY: `from` dan `to` adalah field 6-bit (0..64).
    let moved = unsafe { lift_unchecked(pos, to) };
    if moved != sq::PIECE_NONE {
        let restored = if mv::is_promo(m) {
            sq::make_piece(us, sq::PIECE_PAWN)
        } else {
            moved
        };
        unsafe {
            place_unchecked(pos, restored, from);
        }
    }

    let captured = record.captured;
    if captured != sq::PIECE_NONE {
        let victim = if flag == mv::FLAG_EP {
            if us == sq::COLOR_WHITE {
                to.wrapping_sub(8)
            } else {
                to.wrapping_add(8)
            }
        } else {
            to
        };
        if victim < 64 {
            // SAFETY: `victim < 64` dan `captured < PIECE_COUNT`.
            unsafe {
                place_unchecked(pos, captured, victim);
            }
        }
    }

    if flag == mv::FLAG_CASTLE_K || flag == mv::FLAG_CASTLE_Q {
        let (rf, rt) = if to > from {
            (to.wrapping_add(1), to.wrapping_sub(1))
        } else {
            (to.wrapping_sub(2), to.wrapping_add(1))
        };
        let expected_rook = sq::make_piece(us, sq::PIECE_ROOK);
        if rf < 64 && rt < 64 && pos.piece_at(rt) == expected_rook {
            // SAFETY: `rf < 64 && rt < 64` dan benteng sudah diverifikasi.
            let rook = unsafe { lift_unchecked(pos, rt) };
            unsafe {
                place_unchecked(pos, rook, rf);
            }
        }
    }

    pos.castling = record.castling;
    pos.ep = record.ep;
    pos.halfmove_clock = record.halfmove_clock;
    pos.fullmove_number = record.fullmove_number;
    pos.key = record.key;
}
