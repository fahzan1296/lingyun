//! Konversi bolak-balik antara `Move` dan teks koordinat UCI (`e2e4`, `e7e8q`).

use crate::core::position::board::square as sq;
use crate::core::types::square_of;
use crate::core::types::types::*;

use super::{
    FLAG_NONE, FLAG_PROMO_B, FLAG_PROMO_N, FLAG_PROMO_Q, FLAG_PROMO_R, Move, MoveList, is_none,
    is_promo, move_flag, move_from, move_to, promo_kind,
};

/// Teks UCI dari gerakan ("e2e4", "e7e8q"); panjang 0 untuk tidak ada gerakan.
pub fn move_to_uci(m: Move, buf: &mut [u8x; 6]) -> usizex {
    if is_none(m) {
        return 0;
    }
    let from = move_from(m);
    let to = move_to(m);
    buf[0] = b'a' + sq::file_of(from) as u8x;
    buf[1] = b'1' + sq::rank_of(from) as u8x;
    buf[2] = b'a' + sq::file_of(to) as u8x;
    buf[3] = b'1' + sq::rank_of(to) as u8x;
    let mut n: usizex = 4;
    if is_promo(m) {
        buf[4] = match promo_kind(m) {
            sq::PIECE_KNIGHT => b'n',
            sq::PIECE_BISHOP => b'b',
            sq::PIECE_ROOK => b'r',
            _ => b'q',
        };
        n = 5;
    }
    n
}

/// Parse teks UCI empat atau lima karakter ke dalam gerakan dari daftar legal.
pub fn uci_to_move(text: &[u8x], list: &MoveList) -> Move {
    if text.len() < 4 || text.len() > 5 {
        return FLAG_NONE;
    }
    let from_file = text[0].wrapping_sub(b'a');
    let from_rank = text[1].wrapping_sub(b'1');
    let to_file = text[2].wrapping_sub(b'a');
    let to_rank = text[3].wrapping_sub(b'1');
    if from_file > 7 || from_rank > 7 || to_file > 7 || to_rank > 7 {
        return FLAG_NONE;
    }
    let from = square_of(from_file as u32x, from_rank as u32x);
    let to = square_of(to_file as u32x, to_rank as u32x);
    let mut i = 0;
    while i < list.count {
        let m = list.moves[i];
        if move_from(m) == from && move_to(m) == to {
            if text.len() == 4 {
                if !is_promo(m) {
                    return m;
                }
            } else {
                let promo = match text[4] {
                    b'n' => FLAG_PROMO_N,
                    b'b' => FLAG_PROMO_B,
                    b'r' => FLAG_PROMO_R,
                    b'q' => FLAG_PROMO_Q,
                    _ => return FLAG_NONE,
                };
                if move_flag(m) == promo || move_flag(m) == promo + 5 {
                    return m;
                }
            }
        }
        i += 1;
    }
    FLAG_NONE
}
