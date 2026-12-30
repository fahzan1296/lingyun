//! Vektor sinyal ancaman papan `T[32]` (Lingyun-1.md §2.2).
//! Masker bitboard precomputed (O(1) `count_ones`) dan akses `unsafe` unchecked.

mod extract;
mod king;

pub use extract::extract_threat_vec;
pub use king::king_danger_pair;

use crate::core::types::types::*;

/// Panjang vektor ancaman.
pub const T_DIM: usizex = 32;

pub(super) const UPPER_HALF: u64x = 0xFFFF_FFFF_0000_0000;
pub(super) const LOWER_HALF: u64x = 0x0000_0000_FFFF_FFFF;
pub(super) const RANKS_78: u64x = 0xFFFF_0000_0000_0000;
pub(super) const RANKS_12: u64x = 0x0000_0000_0000_FFFF;
pub(super) const NOT_FILE_A: u64x = 0xFEFE_FEFE_FEFE_FEFE;
pub(super) const NOT_FILE_H: u64x = 0x7F7F_7F7F_7F7F_7F7F;

pub(super) const FILE_MASKS: [u64x; 8] = [
    0x0101_0101_0101_0101,
    0x0202_0202_0202_0202,
    0x0404_0404_0404_0404,
    0x0808_0808_0808_0808,
    0x1010_1010_1010_1010,
    0x2020_2020_2020_2020,
    0x4040_4040_4040_4040,
    0x8080_8080_8080_8080,
];

const fn build_king_box5() -> [u64x; 64] {
    let mut out = [0u64; 64];
    let mut s = 0usize;
    while s < 64 {
        let (f, r) = ((s & 7) as i32, (s >> 3) as i32);
        let mut mask = 0u64;
        let mut df = -2i32;
        while df <= 2 {
            let mut dr = -2i32;
            while dr <= 2 {
                let (nf, nr) = (f + df, r + dr);
                if nf >= 0 && nf <= 7 && nr >= 0 && nr <= 7 {
                    mask |= 1u64 << ((nr * 8 + nf) as u32);
                }
                dr += 1;
            }
            df += 1;
        }
        out[s] = mask;
        s += 1;
    }
    out
}

const fn build_pawn_shield() -> [u64x; 64] {
    let mut out = [0u64; 64];
    let mut s = 0usize;
    while s < 64 {
        let (f, r) = ((s & 7) as i32, (s >> 3) as i32);
        let mut mask = 0u64;
        if r < 7 {
            let mut df = -1i32;
            while df <= 1 {
                let nf = f + df;
                if nf >= 0 && nf <= 7 {
                    mask |= 1u64 << (((r + 1) * 8 + nf) as u32);
                }
                df += 1;
            }
        }
        out[s] = mask;
        s += 1;
    }
    out
}

pub(super) static KING_BOX5: [u64x; 64] = build_king_box5();
pub(super) static PAWN_SHIELD: [u64x; 64] = build_pawn_shield();
