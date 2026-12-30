//! Renderer `Position` ke format FEN.

use crate::core::position::board::position::Position;
use crate::core::position::board::square as sq;
use crate::core::types::types::*;
use crate::core::types::{file_of, rank_of, square_of};

/// Render `pos` ke `out`, mengembalikan jumlah byte yang ditulis.
pub fn render(pos: &Position, out: &mut [u8x; 96]) -> usizex {
    let mut n: usizex = 0;
    let mut empty: u32x = 0;
    for rank in (0..8).rev() {
        for file in 0..8 {
            let piece = pos.board_of[square_of(file, rank) as usizex];
            if piece == sq::PIECE_NONE {
                empty += 1;
            } else {
                if empty > 0 {
                    out[n] = b'0' + empty as u8x;
                    n += 1;
                    empty = 0;
                }
                out[n] = sq::piece_to_char(piece);
                n += 1;
            }
        }
        if empty > 0 {
            out[n] = b'0' + empty as u8x;
            n += 1;
            empty = 0;
        }
        if rank > 0 {
            out[n] = b'/';
            n += 1;
        }
    }
    out[n] = b' ';
    n += 1;
    out[n] = if pos.turn == sq::COLOR_WHITE {
        b'w'
    } else {
        b'b'
    };
    n += 1;
    out[n] = b' ';
    n += 1;
    if pos.castling == 0 {
        out[n] = b'-';
        n += 1;
    } else {
        for &(mask, ch) in &[
            (sq::CASTLE_WK, b'K'),
            (sq::CASTLE_WQ, b'Q'),
            (sq::CASTLE_BK, b'k'),
            (sq::CASTLE_BQ, b'q'),
        ] {
            if pos.castling & mask != 0 {
                out[n] = ch;
                n += 1;
            }
        }
    }
    out[n] = b' ';
    n += 1;
    if pos.ep == sq::SQ_NONE {
        out[n] = b'-';
        n += 1;
    } else {
        out[n] = b'a' + file_of(pos.ep) as u8x;
        n += 1;
        out[n] = b'1' + rank_of(pos.ep) as u8x;
        n += 1;
    }
    out[n] = b' ';
    n += 1;
    n += write_number(out, n, pos.halfmove_clock as u32x);
    out[n] = b' ';
    n += 1;
    n += write_number(out, n, pos.fullmove_number as u32x);
    n
}

fn write_number(out: &mut [u8x; 96], mut n: usizex, mut v: u32x) -> usizex {
    if v == 0 {
        out[n] = b'0';
        return 1;
    }
    let mut digits: [u8x; 10] = [0; 10];
    let mut m: usizex = 0;
    while v > 0 {
        digits[m] = b'0' + (v % 10) as u8x;
        v /= 10;
        m += 1;
    }
    let mut written: usizex = 0;
    while m > 0 {
        m -= 1;
        out[n] = digits[m];
        n += 1;
        written += 1;
    }
    written
}
