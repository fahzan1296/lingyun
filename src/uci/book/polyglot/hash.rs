//! Hash Zobrist Polyglot dan konversi langkah 16-bit Polyglot ke UCI.

use lingyun::core::position::board::position::Position;
use lingyun::core::position::board::square as sq;

use super::super::polyglot_keys::POLYGLOT_KEYS;

/// Konversi indeks bidak Lingyun (`0..12`, `P..K` lalu `p..k`) ke indeks Polyglot (`0..12`, `bP,wP..bK,wK`).
#[inline(always)]
fn lingyun_to_poly_piece(piece: usize) -> Option<usize> {
    if piece >= sq::PIECE_COUNT {
        return None;
    }
    let color = sq::piece_color(piece) as usize; // 0 = white, 1 = black
    let kind = sq::piece_kind(piece); // 0=P, 1=N, 2=B, 3=R, 4=Q, 5=K
    // Polyglot: 0=bP, 1=wP, 2=bN, 3=wN, ..., 10=bK, 11=wK
    Some(kind * 2 + (color ^ 1))
}

/// Periksa apakah terdapat bidak pion pihak yang melangkah yang bisa menangkap en-passant ke `ep_sq`.
fn has_ep_capturer(pos: &Position, ep_sq: u32) -> bool {
    let ep_file = (ep_sq % 8) as i32;
    let pawn_rank = if pos.turn == sq::COLOR_WHITE {
        4i32
    } else {
        3i32
    };
    let pawn_piece = sq::make_piece(pos.turn, sq::PIECE_PAWN);
    for df in [-1i32, 1i32] {
        let f = ep_file + df;
        if (0..8).contains(&f) {
            let s = (pawn_rank * 8 + f) as usize;
            if pos.board_of[s] == pawn_piece {
                return true;
            }
        }
    }
    false
}

/// Hitung hash Zobrist 64-bit standar Polyglot untuk `pos`.
pub fn polyglot_hash(pos: &Position) -> u64 {
    let mut h: u64 = 0;
    for s in 0..64usize {
        if let Some(poly_p) = lingyun_to_poly_piece(pos.board_of[s]) {
            h ^= POLYGLOT_KEYS[64 * poly_p + s];
        }
    }
    if (pos.castling & sq::CASTLE_WK) != 0 {
        h ^= POLYGLOT_KEYS[768];
    }
    if (pos.castling & sq::CASTLE_WQ) != 0 {
        h ^= POLYGLOT_KEYS[769];
    }
    if (pos.castling & sq::CASTLE_BK) != 0 {
        h ^= POLYGLOT_KEYS[770];
    }
    if (pos.castling & sq::CASTLE_BQ) != 0 {
        h ^= POLYGLOT_KEYS[771];
    }
    if pos.ep < 64 && has_ep_capturer(pos, pos.ep) {
        h ^= POLYGLOT_KEYS[772 + (pos.ep as usize % 8)];
    }
    if pos.turn == sq::COLOR_WHITE {
        h ^= POLYGLOT_KEYS[780];
    }
    h
}

/// Terjemahkan langkah 16-bit Polyglot ke string UCI standar (termasuk normalisasi rokade).
pub(super) fn decode_poly_move(pos: &Position, raw: u16) -> String {
    let to_file = (raw & 0x7) as u8;
    let to_rank = ((raw >> 3) & 0x7) as u8;
    let from_file = ((raw >> 6) & 0x7) as u8;
    let from_rank = ((raw >> 9) & 0x7) as u8;
    let promo = (raw >> 12) & 0x7;

    let from_sq = (from_rank * 8 + from_file) as usize;
    let is_king = sq::piece_kind(pos.board_of[from_sq]) == sq::PIECE_KING;
    let mut adj_to_file = to_file;
    if is_king && from_file == 4 {
        if from_rank == 0 && to_rank == 0 && to_file == 7 {
            adj_to_file = 6; // e1h1 -> e1g1
        } else if from_rank == 0 && to_rank == 0 && to_file == 0 {
            adj_to_file = 2; // e1a1 -> e1c1
        } else if from_rank == 7 && to_rank == 7 && to_file == 7 {
            adj_to_file = 6; // e8h8 -> e8g8
        } else if from_rank == 7 && to_rank == 7 && to_file == 0 {
            adj_to_file = 2; // e8a8 -> e8c8
        }
    }

    let mut out = String::with_capacity(5);
    out.push((b'a' + from_file) as char);
    out.push((b'1' + from_rank) as char);
    out.push((b'a' + adj_to_file) as char);
    out.push((b'1' + to_rank) as char);
    match promo {
        1 => out.push('n'),
        2 => out.push('b'),
        3 => out.push('r'),
        4 => out.push('q'),
        _ => {}
    }
    out
}
