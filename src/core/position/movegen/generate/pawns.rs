//! Pembangkit gerakan pion massal bitboard (pseudo-legal penuh & taktis saja).

use crate::core::position::board::move_ as mv;
use crate::core::position::board::position::Position;
use crate::core::position::board::square as sq;
use crate::core::position::movegen::attacks as at;
use crate::core::types::types::*;

const NOT_FILE_A: u64x = 0xFEFE_FEFE_FEFE_FEFE;
const NOT_FILE_H: u64x = 0x7F7F_7F7F_7F7F_7F7F;
const RANK_2: u64x = 0x0000_0000_0000_FF00;
const RANK_3: u64x = 0x0000_0000_00FF_0000;
const RANK_6: u64x = 0x0000_FF00_0000_0000;
const RANK_7: u64x = 0x00FF_0000_0000_0000;

const PROMO_QUIET: [u16x; 4] = [
    mv::FLAG_PROMO_Q,
    mv::FLAG_PROMO_R,
    mv::FLAG_PROMO_B,
    mv::FLAG_PROMO_N,
];
const PROMO_CAP: [u16x; 4] = [
    mv::FLAG_PROMO_Q_CAPTURE,
    mv::FLAG_PROMO_R_CAPTURE,
    mv::FLAG_PROMO_B_CAPTURE,
    mv::FLAG_PROMO_N_CAPTURE,
];

#[inline(always)]
unsafe fn emit_shift(mut bb: u64x, delta: i32, flag: u16x, list: &mut mv::MoveList) {
    while bb != 0 {
        let to = bb.trailing_zeros();
        bb &= bb - 1;
        let from = (to as i32 - delta) as u32x;
        // SAFETY: pemanggil menjamin ruang di `MoveList` mencukupi (< 256).
        unsafe { list.push_unchecked(mv::make_move(from, to, flag)) };
    }
}

#[inline(always)]
unsafe fn emit_promos(mut bb: u64x, delta: i32, cap: bool, all: bool, list: &mut mv::MoveList) {
    let f = if cap { &PROMO_CAP } else { &PROMO_QUIET };
    while bb != 0 {
        let to = bb.trailing_zeros();
        bb &= bb - 1;
        let from = (to as i32 - delta) as u32x;
        // SAFETY: pemanggil menjamin ruang di `MoveList` mencukupi (< 256).
        unsafe {
            list.push_unchecked(mv::make_move(from, to, f[0]));
            if all {
                list.push_unchecked(mv::make_move(from, to, f[1]));
                list.push_unchecked(mv::make_move(from, to, f[2]));
            }
            list.push_unchecked(mv::make_move(from, to, f[3]));
        }
    }
}

/// Bangkitkan gerakan pion (`all_moves = true` untuk pseudo-legal penuh, `false` untuk captures/promos).
///
/// # Safety
/// `list` harus memiliki kapasitas tersisa untuk seluruh gerakan pion legal.
#[inline(always)]
pub(super) unsafe fn emit_pawn_moves(
    pos: &Position,
    us: u8x,
    pawns: u64x,
    them_occ: u64x,
    empty: u64x,
    all_moves: bool,
    list: &mut mv::MoveList,
) {
    // SAFETY: diteruskan dari kontrak pemanggil untuk `push_unchecked`.
    unsafe {
        if us == sq::COLOR_WHITE {
            let promo = pawns & RANK_7;
            let non_promo = pawns & !RANK_7;
            if all_moves {
                let single = (non_promo << 8) & empty;
                let double = ((single & RANK_3) << 8) & empty;
                emit_shift(single, 8, mv::FLAG_QUIET, list);
                emit_shift(double, 16, mv::FLAG_DOUBLE, list);
            }
            let cap_l = ((non_promo & NOT_FILE_A) << 7) & them_occ;
            let cap_r = ((non_promo & NOT_FILE_H) << 9) & them_occ;
            emit_shift(cap_l, 7, mv::FLAG_CAPTURE, list);
            emit_shift(cap_r, 9, mv::FLAG_CAPTURE, list);
            if promo != 0 {
                emit_promos((promo << 8) & empty, 8, false, all_moves, list);
                let pl = ((promo & NOT_FILE_A) << 7) & them_occ;
                let pr = ((promo & NOT_FILE_H) << 9) & them_occ;
                emit_promos(pl, 7, true, all_moves, list);
                emit_promos(pr, 9, true, all_moves, list);
            }
        } else {
            let promo = pawns & RANK_2;
            let non_promo = pawns & !RANK_2;
            if all_moves {
                let single = (non_promo >> 8) & empty;
                let double = ((single & RANK_6) >> 8) & empty;
                emit_shift(single, -8, mv::FLAG_QUIET, list);
                emit_shift(double, -16, mv::FLAG_DOUBLE, list);
            }
            let cap_l = ((non_promo & NOT_FILE_A) >> 9) & them_occ;
            let cap_r = ((non_promo & NOT_FILE_H) >> 7) & them_occ;
            emit_shift(cap_l, -9, mv::FLAG_CAPTURE, list);
            emit_shift(cap_r, -7, mv::FLAG_CAPTURE, list);
            if promo != 0 {
                emit_promos((promo >> 8) & empty, -8, false, all_moves, list);
                let pl = ((promo & NOT_FILE_A) >> 9) & them_occ;
                let pr = ((promo & NOT_FILE_H) >> 7) & them_occ;
                emit_promos(pl, -9, true, all_moves, list);
                emit_promos(pr, -7, true, all_moves, list);
            }
        }
        if pos.ep < 64 {
            let opp = sq::color_flip(us);
            let mut ep_src = at::pawn_attacks(pos.ep, opp) & pawns;
            while ep_src != 0 {
                let from = ep_src.trailing_zeros();
                ep_src &= ep_src - 1;
                list.push_unchecked(mv::make_move(from, pos.ep, mv::FLAG_EP));
            }
        }
    }
}
