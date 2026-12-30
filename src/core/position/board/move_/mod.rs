//! Encoding gerakan: 16 bit, tanpa heap, satu nilai per gerakan.

mod list;
mod uci;

use crate::core::position::board::square as sq;
use crate::core::types::types::*;

pub use list::{MOVE_LIST_MAX, MoveList};
pub use uci::{move_to_uci, uci_to_move};

pub const FLAG_QUIET: u16x = 0;
pub const FLAG_DOUBLE: u16x = 1;
pub const FLAG_CASTLE_K: u16x = 2;
pub const FLAG_CASTLE_Q: u16x = 3;
pub const FLAG_EP: u16x = 4;
pub const FLAG_PROMO_N: u16x = 5;
pub const FLAG_PROMO_B: u16x = 6;
pub const FLAG_PROMO_R: u16x = 7;
pub const FLAG_PROMO_Q: u16x = 8;
pub const FLAG_CAPTURE: u16x = 9;
pub const FLAG_PROMO_N_CAPTURE: u16x = 10;
pub const FLAG_PROMO_B_CAPTURE: u16x = 11;
pub const FLAG_PROMO_R_CAPTURE: u16x = 12;
pub const FLAG_PROMO_Q_CAPTURE: u16x = 13;
pub const FLAG_NONE: u16x = 0xFFFF;
pub const MOVE_MAX: u16x = 0xDFFF;

/// Satu gerakan: `u16::MAX` berarti "tidak ada gerakan".
pub type Move = u16x;

/// Benar jika gerakan masih menahan sentinel "tidak ada".
#[inline(always)]
pub fn is_none(m: Move) -> boolx {
    m == FLAG_NONE
}

/// Encode gerakan dari bagian-bagiannya.
#[inline(always)]
pub fn make_move(from: u32x, to: u32x, flag: u16x) -> Move {
    (from as Move) | ((to as Move) << 6) | (flag << 12)
}

/// Petak asal dari gerakan.
#[inline(always)]
pub fn move_from(m: Move) -> u32x {
    (m & 63) as u32x
}

/// Petak tujuan dari gerakan.
#[inline(always)]
pub fn move_to(m: Move) -> u32x {
    ((m >> 6) & 63) as u32x
}

/// Bit flag dari gerakan.
#[inline(always)]
pub fn move_flag(m: Move) -> u16x {
    (m >> 12) & 15
}

/// Benar untuk tangkapan normal, tangkapan en-passant, atau promosi tangkapan.
#[inline(always)]
pub fn is_capture(m: Move) -> boolx {
    let flag = move_flag(m);
    flag == FLAG_CAPTURE || flag == FLAG_EP || flag >= FLAG_PROMO_N_CAPTURE
}

/// Benar untuk setiap promosi (diam atau tangkapan).
#[inline(always)]
pub fn is_promo(m: Move) -> boolx {
    let flag = move_flag(m);
    (FLAG_PROMO_N..=FLAG_PROMO_Q_CAPTURE).contains(&flag) && flag != FLAG_CAPTURE
}

/// Jenis bidak yang dihasilkan oleh gerakan promosi.
#[inline(always)]
pub fn promo_kind(m: Move) -> usizex {
    match move_flag(m) {
        FLAG_PROMO_N | FLAG_PROMO_N_CAPTURE => sq::PIECE_KNIGHT,
        FLAG_PROMO_B | FLAG_PROMO_B_CAPTURE => sq::PIECE_BISHOP,
        FLAG_PROMO_R | FLAG_PROMO_R_CAPTURE => sq::PIECE_ROOK,
        _ => sq::PIECE_QUEEN,
    }
}

/// Flag untuk mempromosikan pion ke `kind`.
#[inline(always)]
pub fn promo_flag(kind: usizex) -> u16x {
    match kind {
        sq::PIECE_KNIGHT => FLAG_PROMO_N,
        sq::PIECE_BISHOP => FLAG_PROMO_B,
        sq::PIECE_ROOK => FLAG_PROMO_R,
        _ => FLAG_PROMO_Q,
    }
}
