//! Sanitasi bidang FEN: hak castling dan petak en-passant terhadap isi papan.

use crate::core::position::board::position::Position;
use crate::core::position::board::square as sq;
use crate::core::types::types::*;

/// Buang hak castling yang tumpuan raja/bentengnya tidak ada di petak asal.
pub(super) fn sanitize_castling(pos: &mut Position) {
    let wk = sq::make_piece(sq::COLOR_WHITE, sq::PIECE_KING);
    let wr = sq::make_piece(sq::COLOR_WHITE, sq::PIECE_ROOK);
    let bk = sq::make_piece(sq::COLOR_BLACK, sq::PIECE_KING);
    let br = sq::make_piece(sq::COLOR_BLACK, sq::PIECE_ROOK);
    if pos.piece_at(sq::SQ_E1) != wk || pos.piece_at(sq::SQ_H1) != wr {
        pos.castling &= !sq::CASTLE_WK;
    }
    if pos.piece_at(sq::SQ_E1) != wk || pos.piece_at(sq::SQ_A1) != wr {
        pos.castling &= !sq::CASTLE_WQ;
    }
    if pos.piece_at(sq::SQ_E8) != bk || pos.piece_at(sq::SQ_H8) != br {
        pos.castling &= !sq::CASTLE_BK;
    }
    if pos.piece_at(sq::SQ_E8) != bk || pos.piece_at(sq::SQ_A8) != br {
        pos.castling &= !sq::CASTLE_BQ;
    }
}

/// Buang petak en-passant yang tidak didukung pawn double-push sah.
pub(super) fn sanitize_ep(pos: &mut Position) {
    if pos.ep == sq::SQ_NONE {
        return;
    }
    let ep = pos.ep as u32x;
    let valid_rank = (pos.turn == sq::COLOR_WHITE && ep / 8 == 5)
        || (pos.turn == sq::COLOR_BLACK && ep / 8 == 2);
    if !valid_rank {
        pos.ep = sq::SQ_NONE;
        return;
    }
    let (pawn_sq, expected) = if pos.turn == sq::COLOR_WHITE {
        (ep - 8, sq::make_piece(sq::COLOR_BLACK, sq::PIECE_PAWN))
    } else {
        (ep + 8, sq::make_piece(sq::COLOR_WHITE, sq::PIECE_PAWN))
    };
    let ep_empty = pos.piece_at(ep) == sq::PIECE_NONE;
    let pawn_there = pos.piece_at(pawn_sq) == expected;
    if !ep_empty || !pawn_there {
        pos.ep = sq::SQ_NONE;
    }
}
