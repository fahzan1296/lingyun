//! Entri cache akumulator Finny (`(persp, king_sq)` snapshot bidak kunci).
//! Dipisah dari `mod.rs` agar tiap file ≤175 LOC kode (AGENTS.md).

use crate::core::position::board::square as sq;
use crate::core::types::types::*;
use crate::nn::model::LY_H_K;

/// Satu entri cache akumulator + snapshot bidak kunci oleh `(persp, king_sq)`.
#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct FinnyEntry {
    /// Nilai akumulator relatif raja yang di-cache (rata 64-byte untuk AVX-512).
    pub acc: [i16x; LY_H_K],
    /// Bitboard bidak yang cocok dengan `acc`.
    pub by_piece: [u64x; sq::PIECE_COUNT],
    /// Skor PSQT mentah (sebelum dibagi 2) dari perspektif `persp`, diperbarui inkremental O(1).
    pub psqt_side: i32x,
    /// Apakah entri ini menyimpan snapshot yang valid.
    pub valid: boolx,
}

impl FinnyEntry {
    /// Buat entri cache kosong, tidak valid.
    pub const fn empty() -> Self {
        Self {
            acc: [0; LY_H_K],
            by_piece: [0; sq::PIECE_COUNT],
            psqt_side: 0,
            valid: FALSE,
        }
    }
}
