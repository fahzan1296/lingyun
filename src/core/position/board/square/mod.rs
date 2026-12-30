//! Square, warna, dan encoding bidak yang dibagikan oleh seluruh engine.

mod consts;

use crate::core::types::types::*;

pub use crate::core::types::{SQ_COUNT, file_of, rank_of, square_of};
pub use consts::*;

const PIECE_CHARS: [u8x; 12] = *b"PNBRQKpnbrqk";

/// Sisi lawan.
#[inline(always)]
pub fn color_flip(c: u8x) -> u8x {
    c ^ 1
}

/// Warna bidak dari indeks gabungan.
#[inline(always)]
pub fn piece_color(p: usizex) -> u8x {
    (p / 6) as u8x
}

/// Jenis bidak (0..6) dari indeks gabungan.
#[inline(always)]
pub fn piece_kind(p: usizex) -> usizex {
    p % 6
}

/// Indeks gabungan jenis bidak untuk suatu warna.
#[inline(always)]
pub fn make_piece(color: u8x, kind: usizex) -> usizex {
    (color as usizex) * 6 + kind
}

/// Masker dengan satu bit yang di-set pada `sq`.
#[inline(always)]
pub fn bit_of(sq: u32x) -> u64x {
    1u64 << (sq & 63)
}

/// Karakter FEN untuk bidak (`P..K`, `p..k`), `.` untuk kosong.
#[inline(always)]
pub fn piece_to_char(p: usizex) -> u8x {
    if p < PIECE_COUNT {
        PIECE_CHARS[p]
    } else {
        b'.'
    }
}

/// Karakter huruf besar untuk bidak putih, `.` untuk kosong/hitam.
#[inline(always)]
pub fn piece_to_upper(p: usizex) -> u8x {
    if p < PIECE_KINDS {
        PIECE_CHARS[p]
    } else {
        b'.'
    }
}

/// Indeks gabungan bidak dari karakter FEN, `PIECE_NONE` jika tidak valid.
pub fn char_to_piece(c: u8x) -> usizex {
    match c {
        b'P' => make_piece(COLOR_WHITE, PIECE_PAWN),
        b'N' => make_piece(COLOR_WHITE, PIECE_KNIGHT),
        b'B' => make_piece(COLOR_WHITE, PIECE_BISHOP),
        b'R' => make_piece(COLOR_WHITE, PIECE_ROOK),
        b'Q' => make_piece(COLOR_WHITE, PIECE_QUEEN),
        b'K' => make_piece(COLOR_WHITE, PIECE_KING),
        b'p' => make_piece(COLOR_BLACK, PIECE_PAWN),
        b'n' => make_piece(COLOR_BLACK, PIECE_KNIGHT),
        b'b' => make_piece(COLOR_BLACK, PIECE_BISHOP),
        b'r' => make_piece(COLOR_BLACK, PIECE_ROOK),
        b'q' => make_piece(COLOR_BLACK, PIECE_QUEEN),
        b'k' => make_piece(COLOR_BLACK, PIECE_KING),
        _ => PIECE_NONE,
    }
}

/// Nama warna untuk log: `w` atau `b`.
#[inline(always)]
pub fn color_to_char(c: u8x) -> u8x {
    if c == COLOR_WHITE { b'w' } else { b'b' }
}
