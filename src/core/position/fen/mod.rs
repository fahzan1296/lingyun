//! Parsing, rendering FEN, dan perhitungan ulang kunci Zobrist.

mod parse;
mod render;
mod sanitize;

use crate::core::position::board::position::Position;
use crate::core::position::board::square as sq;
use crate::core::types::ctz64;
use crate::core::types::types::*;

pub use parse::parse;
pub use render::render;

/// Hitung ulang kunci Zobrist dari awal.
pub fn key_of(pos: &Position) -> u64x {
    let mut key: u64x = 0;
    for (piece, &bb0) in pos.by_piece.iter().enumerate() {
        let mut bb = bb0;
        while bb != 0 {
            let s = ctz64(bb) as u32x;
            bb &= bb - 1;
            key ^= crate::core::position::movegen::zobrist::piece_key(piece, s);
        }
    }
    if pos.turn == sq::COLOR_BLACK {
        key ^= crate::core::position::movegen::zobrist::turn_key();
    }
    if pos.ep != sq::SQ_NONE {
        key ^= crate::core::position::movegen::zobrist::ep_key(pos.ep);
    }
    key ^= crate::core::position::movegen::zobrist::castle_key(pos.castling);
    key
}

/// Tempatkan sebuah bidak pada petak dan segarkan tiga tampilan occupansi.
pub fn place(pos: &mut Position, piece: usizex, sq_index: u32x) {
    pos.board_of[sq_index as usizex] = piece;
    pos.by_piece[piece] |= sq::bit_of(sq_index);
    pos.by_color[sq::piece_color(piece) as usizex] |= sq::bit_of(sq_index);
    pos.occupied |= sq::bit_of(sq_index);
}

/// Ambil bidak pada petak dari papan.
pub fn lift(pos: &mut Position, sq_index: u32x) -> usizex {
    let piece = pos.board_of[sq_index as usizex];
    if piece == sq::PIECE_NONE {
        return sq::PIECE_NONE;
    }
    pos.board_of[sq_index as usizex] = sq::PIECE_NONE;
    pos.by_piece[piece] &= !sq::bit_of(sq_index);
    pos.by_color[sq::piece_color(piece) as usizex] &= !sq::bit_of(sq_index);
    pos.occupied &= !sq::bit_of(sq_index);
    piece
}
