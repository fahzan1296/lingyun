//! Static Exchange Evaluation (SEE) dan Threat-Aware SEE (Lingyun-1.md §6.2).

mod order;
#[cfg(test)]
mod tests;

pub use order::{
    CONT_HIST_DIM, cont_hist_idx, pick_next_move, score_all_moves, update_cont_history,
    update_history,
};

use crate::core::position::board::move_ as mv;
use crate::core::position::board::position::Position;
use crate::core::position::board::square as sq;
use crate::core::position::movegen::attacks as at;
use crate::core::types::intrinsics::ctz64;
use crate::core::types::types::*;

const SEE_VALS: [i32x; 6] = [100, 320, 330, 500, 900, 20_000];

/// Nilai material bidak untuk SEE dan MVV-LVA.
#[inline(always)]
pub fn see_piece_val(piece: usizex) -> i32x {
    if piece >= sq::PIECE_COUNT {
        return 0;
    }
    // SAFETY: `piece < PIECE_COUNT` (12), sehingga `piece_kind(piece) < 6`.
    unsafe { *SEE_VALS.get_unchecked(sq::piece_kind(piece)) }
}

#[inline(always)]
fn attackers_to(pos: &Position, target: u32x, occ: u64x) -> u64x {
    // SAFETY: indeks `by_piece` konstan dalam `0..12`.
    unsafe {
        let wp = at::pawn_attacks(target, sq::COLOR_BLACK) & *pos.by_piece.get_unchecked(0);
        let bp = at::pawn_attacks(target, sq::COLOR_WHITE) & *pos.by_piece.get_unchecked(6);
        let kn = at::knight_attacks(target)
            & (*pos.by_piece.get_unchecked(1) | *pos.by_piece.get_unchecked(7));
        let kg = at::king_attacks(target)
            & (*pos.by_piece.get_unchecked(5) | *pos.by_piece.get_unchecked(11));
        let diag = at::bishop_attacks(target, occ)
            & (*pos.by_piece.get_unchecked(2)
                | *pos.by_piece.get_unchecked(8)
                | *pos.by_piece.get_unchecked(4)
                | *pos.by_piece.get_unchecked(10));
        let orth = at::rook_attacks(target, occ)
            & (*pos.by_piece.get_unchecked(3)
                | *pos.by_piece.get_unchecked(9)
                | *pos.by_piece.get_unchecked(4)
                | *pos.by_piece.get_unchecked(10));
        (wp | bp | kn | kg | diag | orth) & occ
    }
}

/// Benar bila hasil Static Exchange Evaluation (SEE) dari langkah `m` >= `threshold`.
pub fn see_ge(pos: &Position, m: mv::Move, threshold: i32x) -> boolx {
    let flag = mv::move_flag(m);
    if flag == mv::FLAG_CASTLE_K || flag == mv::FLAG_CASTLE_Q {
        return threshold <= 0;
    }
    let (from, to) = (mv::move_from(m), mv::move_to(m));
    let next_victim = if mv::is_promo(m) {
        // SAFETY: `promo_kind(m)` dalam `1..=4`.
        unsafe { *SEE_VALS.get_unchecked(mv::promo_kind(m)) }
    } else {
        see_piece_val(pos.piece_at(from))
    };
    let mut balance = if flag == mv::FLAG_EP {
        SEE_VALS[0]
    } else if mv::is_capture(m) {
        see_piece_val(pos.piece_at(to))
    } else {
        0
    };
    if mv::is_promo(m) {
        balance += next_victim - SEE_VALS[0];
    }
    balance -= threshold;
    if balance < 0 {
        return FALSE;
    }
    balance -= next_victim;
    if balance >= 0 {
        return TRUE;
    }

    let mut occ = (pos.occupied ^ (1u64 << from)) | (1u64 << to);
    if flag == mv::FLAG_EP {
        let cap_sq = if pos.turn == sq::COLOR_WHITE {
            to.wrapping_sub(8)
        } else {
            to.wrapping_add(8)
        };
        if cap_sq < 64 {
            occ ^= 1u64 << cap_sq;
        }
    }
    let mut attackers = attackers_to(pos, to, occ);
    let diag_sliders = pos.by_piece[2] | pos.by_piece[8] | pos.by_piece[4] | pos.by_piece[10];
    let orth_sliders = pos.by_piece[3] | pos.by_piece[9] | pos.by_piece[4] | pos.by_piece[10];
    let mut stm = sq::color_flip(pos.turn);

    loop {
        let base = (stm as usizex) * 6;
        // SAFETY: `base` adalah 0 atau 6, `k < 6` sehingga `base + k < 12`.
        let stm_att = unsafe {
            (*pos.by_piece.get_unchecked(base)
                | *pos.by_piece.get_unchecked(base + 1)
                | *pos.by_piece.get_unchecked(base + 2)
                | *pos.by_piece.get_unchecked(base + 3)
                | *pos.by_piece.get_unchecked(base + 4)
                | *pos.by_piece.get_unchecked(base + 5))
                & attackers
        };
        if stm_att == 0 {
            break;
        }
        let (mut picked_kind, mut picked_bit) = (5usize, 0u64);
        for k in 0..6 {
            // SAFETY: `base + k < 12`.
            let subset = stm_att & unsafe { *pos.by_piece.get_unchecked(base + k) };
            if subset != 0 {
                picked_kind = k;
                picked_bit = 1u64 << ctz64(subset);
                break;
            }
        }
        stm = sq::color_flip(stm);
        // SAFETY: `picked_kind < 6`.
        balance = -balance - 1 - unsafe { *SEE_VALS.get_unchecked(picked_kind) };
        if balance >= 0 {
            if picked_kind == 5 && (attackers & !stm_att) != 0 {
                stm = sq::color_flip(stm);
            }
            break;
        }
        occ ^= picked_bit;
        if picked_kind == 0 || picked_kind == 2 || picked_kind == 4 {
            attackers |= at::bishop_attacks(to, occ) & diag_sliders;
        }
        if picked_kind == 3 || picked_kind == 4 {
            attackers |= at::rook_attacks(to, occ) & orth_sliders;
        }
        attackers &= occ;
    }
    stm != pos.turn
}

/// Benar bila petak tujuan tangkapan berada di ring raja lawan (indikasi pengorbanan serangan raja).
#[inline(always)]
pub fn targets_enemy_king_ring(pos: &Position, m: mv::Move) -> boolx {
    let ks = pos.king_square(sq::color_flip(pos.turn));
    ks != sq::SQ_NONE && (at::king_attacks(ks) & sq::bit_of(mv::move_to(m))) != 0
}

/// Benar bila `color` memiliki minimal satu bidak non-pion dan non-raja (untuk keamanan null-move).
#[inline(always)]
pub fn has_non_pawn_material(pos: &Position, color: u8x) -> boolx {
    let base = (color as usizex) * 6;
    // SAFETY: `base` adalah 0 atau 6, sehingga `base + 4 < 12`.
    unsafe {
        (*pos.by_piece.get_unchecked(base + 1)
            | *pos.by_piece.get_unchecked(base + 2)
            | *pos.by_piece.get_unchecked(base + 3)
            | *pos.by_piece.get_unchecked(base + 4))
            != 0
    }
}
