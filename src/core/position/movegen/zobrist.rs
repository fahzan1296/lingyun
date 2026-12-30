//! Kunci Zobrist untuk papan, giliran, en-passant, dan hak castling.

use crate::core::types::types::*;

/// Kunci bidak: `piece_key(piece, square)`.
pub fn piece_key(piece: usizex, sq: u32x) -> u64x {
    // Deterministic pseudo-random key derived from piece and square.
    let mut x: u64x = (piece as u64x).wrapping_mul(0x9E3779B97F4A7C15)
        ^ (sq as u64x).wrapping_mul(0xBF58476D1CE4E5B9);
    x = x.wrapping_mul(0x9E3779B97F4A7C15);
    x ^= x >> 32;
    x
}

/// Kunci giliran.
pub fn turn_key() -> u64x {
    0x456789ABCDEF0123
}

/// Kunci en-passant untuk file.
pub fn ep_key(file: u32x) -> u64x {
    let mut x: u64x = (file as u64x).wrapping_mul(0x243F6A8885A308D3);
    x = x.wrapping_mul(0x9E3779B97F4A7C15);
    x ^= x >> 32;
    x
}

/// Kunci hak castling.
pub fn castle_key(rights: u8x) -> u64x {
    let mut x: u64x = (rights as u64x).wrapping_mul(0x8BADF00D1EEDC0DE);
    x = x.wrapping_mul(0x9E3779B97F4A7C15);
    x ^= x >> 32;
    x
}
