//! Sinyal bahaya dan keamanan zona raja: `king_danger_pair` (2 instruksi)
//! serta tekanan cincin raja & integritas perisai pion (`t[0..4]`, `t[8..18]`).

use super::{FILE_MASKS, KING_BOX5, PAWN_SHIELD, T_DIM};
use crate::core::position::board::position::Position;
use crate::core::position::board::square as sq;
use crate::core::position::movegen::attacks::{
    bishop_attacks, knight_attacks, queen_attacks, rook_attacks,
};
use crate::core::types::types::*;

/// Ambil cepat hanya pasangan indeks bahaya raja `(danger_self, danger_enemy)` dalam 2 instruksi.
#[inline(always)]
pub fn king_danger_pair(pos: &Position) -> (i32x, i32x) {
    let us = pos.turn;
    let them = sq::color_flip(us);
    let ku = pos.king_square(us);
    let kt = pos.king_square(them);
    // SAFETY: `us` dan `them` adalah 0/1; `ku` dan `kt` diperiksa `< 64`.
    unsafe {
        let d_self = if ku != sq::SQ_NONE {
            (*KING_BOX5.get_unchecked(ku as usizex) & *pos.by_color.get_unchecked(them as usizex))
                .count_ones() as i32x
        } else {
            0
        };
        let d_enemy = if kt != sq::SQ_NONE {
            (*KING_BOX5.get_unchecked(kt as usizex) & *pos.by_color.get_unchecked(us as usizex))
                .count_ones() as i32x
        } else {
            0
        };
        (d_self, d_enemy)
    }
}

/// Isi tekanan zona raja lawan ke raja kita (`t[0..4]`).
#[inline(always)]
pub(super) fn fill_enemy_ring_pressure(
    t: &mut [i32x; T_DIM],
    ring_us: u64x,
    occ: u64x,
    their_n: u64x,
    their_b: u64x,
    their_r: u64x,
    their_q: u64x,
) {
    if ring_us == 0 {
        return;
    }
    let count_hits = |mut bb: u64x, f: fn(u32x, u64x) -> u64x| -> i32x {
        let mut c = 0i32;
        while bb != 0 {
            let s = bb.trailing_zeros();
            bb &= bb - 1;
            c += ((f(s, occ) & ring_us) != 0) as i32;
        }
        c
    };
    let mut bb = their_n;
    let mut c = 0i32;
    while bb != 0 {
        let s = bb.trailing_zeros();
        bb &= bb - 1;
        c += ((knight_attacks(s) & ring_us) != 0) as i32;
    }
    t[0] = c;
    t[1] = count_hits(their_b, bishop_attacks);
    t[2] = count_hits(their_r, rook_attacks);
    t[3] = count_hits(their_q, queen_attacks);
}

/// Isi integritas perisai pion (`t[8..10]`), lajur terbuka (`t[10..12]`),
/// petak aman (`t[12..14]`), paku (`t[14..16]`), dan bahaya raja 5x5 (`t[16..18]`).
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(super) unsafe fn fill_king_safety(
    t: &mut [i32x; T_DIM],
    king_us: u32x,
    king_them: u32x,
    ring_us: u64x,
    ring_them: u64x,
    occ: u64x,
    our_p: u64x,
    their_p: u64x,
    our_sliders: u64x,
    their_sliders: u64x,
    our_occ: u64x,
    them_occ: u64x,
) {
    let all_pawns = our_p | their_p;
    if king_us != sq::SQ_NONE {
        let ku = king_us as usizex;
        // SAFETY: `ku < 64`, `ku & 7 < 8`.
        unsafe {
            t[8] = (*PAWN_SHIELD.get_unchecked(ku) & our_p).count_ones() as i32x;
            let f_pawns = all_pawns & *FILE_MASKS.get_unchecked(ku & 7);
            t[10] = if f_pawns == 0 {
                8
            } else {
                (f_pawns.trailing_zeros() >> 3) as i32x
            };
            t[12] = (ring_us & !occ).count_ones() as i32x;
            t[14] = their_sliders.count_ones() as i32x;
            t[16] = (*KING_BOX5.get_unchecked(ku) & them_occ).count_ones() as i32x;
        }
    }
    if king_them != sq::SQ_NONE {
        let kt = king_them as usizex;
        // SAFETY: `kt < 64`, `kt & 7 < 8`.
        unsafe {
            t[9] = (*PAWN_SHIELD.get_unchecked(kt) & their_p).count_ones() as i32x;
            let f_pawns = all_pawns & *FILE_MASKS.get_unchecked(kt & 7);
            t[11] = if f_pawns == 0 {
                8
            } else {
                (f_pawns.trailing_zeros() >> 3) as i32x
            };
            t[13] = (ring_them & !occ).count_ones() as i32x;
            t[15] = our_sliders.count_ones() as i32x;
            t[17] = (*KING_BOX5.get_unchecked(kt) & our_occ).count_ones() as i32x;
        }
    }
}
