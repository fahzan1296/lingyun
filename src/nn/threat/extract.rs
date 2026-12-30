//! Ekstraksi penuh vektor sinyal ancaman papan T[32] (Lingyun-1.md §2.2).

use super::king::{fill_enemy_ring_pressure, fill_king_safety};
use super::{LOWER_HALF, NOT_FILE_A, NOT_FILE_H, RANKS_12, RANKS_78, T_DIM, UPPER_HALF};
use crate::core::position::board::position::Position;
use crate::core::position::board::square as sq;
use crate::core::position::movegen::attacks::{
    bishop_attacks, king_attacks, knight_attacks, queen_attacks, rook_attacks,
};
use crate::core::types::types::*;

/// Ekstrak vektor ancaman `T[32]` dari posisi, urutan kelompok sesuai Lingyun-1.md §2.2.
#[inline]
pub fn extract_threat_vec(pos: &Position) -> [i32x; T_DIM] {
    let mut t: [i32x; T_DIM] = [0; T_DIM];
    let us = pos.turn;
    let them = sq::color_flip(us);
    let us_base = (us as usizex) * 6;
    let them_base = (them as usizex) * 6;
    let occ = pos.occupied;

    // SAFETY: `us` dan `them` adalah 0/1 sehingga `base + 0..=5 < 12`.
    unsafe {
        let our_p = *pos.by_piece.get_unchecked(us_base + sq::PIECE_PAWN);
        let our_n = *pos.by_piece.get_unchecked(us_base + sq::PIECE_KNIGHT);
        let our_b = *pos.by_piece.get_unchecked(us_base + sq::PIECE_BISHOP);
        let our_r = *pos.by_piece.get_unchecked(us_base + sq::PIECE_ROOK);
        let our_q = *pos.by_piece.get_unchecked(us_base + sq::PIECE_QUEEN);
        let our_k = *pos.by_piece.get_unchecked(us_base + sq::PIECE_KING);

        let their_p = *pos.by_piece.get_unchecked(them_base + sq::PIECE_PAWN);
        let their_n = *pos.by_piece.get_unchecked(them_base + sq::PIECE_KNIGHT);
        let their_b = *pos.by_piece.get_unchecked(them_base + sq::PIECE_BISHOP);
        let their_r = *pos.by_piece.get_unchecked(them_base + sq::PIECE_ROOK);
        let their_q = *pos.by_piece.get_unchecked(them_base + sq::PIECE_QUEEN);
        let their_k = *pos.by_piece.get_unchecked(them_base + sq::PIECE_KING);

        let our_occ = *pos.by_color.get_unchecked(us as usizex);
        let them_occ = *pos.by_color.get_unchecked(them as usizex);

        let king_us = if our_k != 0 {
            our_k.trailing_zeros()
        } else {
            sq::SQ_NONE
        };
        let king_them = if their_k != 0 {
            their_k.trailing_zeros()
        } else {
            sq::SQ_NONE
        };
        let ring_us = if king_us != sq::SQ_NONE {
            king_attacks(king_us)
        } else {
            0
        };
        let ring_them = if king_them != sq::SQ_NONE {
            king_attacks(king_them)
        } else {
            0
        };

        fill_enemy_ring_pressure(&mut t, ring_us, occ, their_n, their_b, their_r, their_q);

        // Satu lintasan bidak kita untuk tekanan zona raja lawan (t[4..8]) + capture_tension (t[30]).
        let mut tension: i32x = if us == sq::COLOR_WHITE {
            (((our_p & NOT_FILE_A) << 7) & them_occ).count_ones() as i32x
                + (((our_p & NOT_FILE_H) << 9) & them_occ).count_ones() as i32x
        } else {
            (((our_p & NOT_FILE_A) >> 9) & them_occ).count_ones() as i32x
                + (((our_p & NOT_FILE_H) >> 7) & them_occ).count_ones() as i32x
        };

        let mut bb = our_n;
        let mut c = 0i32;
        while bb != 0 {
            let s = bb.trailing_zeros();
            bb &= bb - 1;
            let at = knight_attacks(s);
            c += ((at & ring_them) != 0) as i32;
            tension += (at & them_occ).count_ones() as i32x;
        }
        t[4] = c;

        let mut scan_our = |mut bb: u64x, f: fn(u32x, u64x) -> u64x| -> i32x {
            let mut hits = 0i32;
            while bb != 0 {
                let s = bb.trailing_zeros();
                bb &= bb - 1;
                let at = f(s, occ);
                hits += ((at & ring_them) != 0) as i32;
                tension += (at & them_occ).count_ones() as i32x;
            }
            hits
        };
        t[5] = scan_our(our_b, bishop_attacks);
        t[6] = scan_our(our_r, rook_attacks);
        t[7] = scan_our(our_q, queen_attacks);
        if king_us != sq::SQ_NONE {
            tension += (ring_us & them_occ).count_ones() as i32x;
        }

        fill_king_safety(
            &mut t,
            king_us,
            king_them,
            ring_us,
            ring_them,
            occ,
            our_p,
            their_p,
            our_r | our_b | our_q,
            their_r | their_b | their_q,
            our_occ,
            them_occ,
        );

        let w_castle = (pos.castling & (sq::CASTLE_WK | sq::CASTLE_WQ)) != 0;
        let b_castle = (pos.castling & (sq::CASTLE_BK | sq::CASTLE_BQ)) != 0;
        t[18] = (w_castle && b_castle) as i32x;
        let w_pawns = *pos.by_piece.get_unchecked(sq::PIECE_PAWN);
        let b_pawns = *pos.by_piece.get_unchecked(6 + sq::PIECE_PAWN);
        t[19] = ((w_pawns & UPPER_HALF).count_ones() + (b_pawns & LOWER_HALF).count_ones()) as i32x;

        let (op, on, ob, or_, oq) = (
            our_p.count_ones() as i32x,
            our_n.count_ones() as i32x,
            our_b.count_ones() as i32x,
            our_r.count_ones() as i32x,
            our_q.count_ones() as i32x,
        );
        let (tp, tn, tb, tr, tq) = (
            their_p.count_ones() as i32x,
            their_n.count_ones() as i32x,
            their_b.count_ones() as i32x,
            their_r.count_ones() as i32x,
            their_q.count_ones() as i32x,
        );

        t[20] = (op - tp) * 100
            + (on - tn) * 320
            + (ob - tb) * 330
            + (or_ - tr) * 500
            + (oq - tq) * 900;
        let minor_diff = (on + ob) - (tn + tb);
        t[21] = minor_diff;
        t[22] = (or_ - tr) * 2 - minor_diff;
        t[23] = oq - tq;

        let (us_adv, them_adv, us_pen, them_pen) = if us == sq::COLOR_WHITE {
            (UPPER_HALF, LOWER_HALF, RANKS_78, RANKS_12)
        } else {
            (LOWER_HALF, UPPER_HALF, RANKS_12, RANKS_78)
        };
        t[24] = (our_p & us_adv).count_ones() as i32x;
        t[25] = (their_p & them_adv).count_ones() as i32x;
        t[26] = ((our_r | our_q) & us_pen).count_ones() as i32x;
        t[27] = ((their_r | their_q) & them_pen).count_ones() as i32x;
        t[28] = on + ob + or_ + oq + tn + tb + tr + tq;
        t[29] = op + tp;
        t[30] = tension;
        t[31] = (ob >= 2) as i32x - (tb >= 2) as i32x;
    }

    t
}
