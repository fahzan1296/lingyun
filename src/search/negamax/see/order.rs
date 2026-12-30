//! Lazy move ordering (scoring, selection sort parsial) dan history gravity.

use super::{see_ge, see_piece_val};
use crate::core::position::board::move_ as mv;
use crate::core::position::board::position::Position;
use crate::core::types::types::*;
use crate::search::ordering as ord;

const HIST_MAX: i32x = 16_384;
/// Jumlah kombinasi `(piece 0..12, sq 0..64)` untuk indeks Continuation History 1-ply & 2-ply.
pub const CONT_HIST_DIM: usizex = 12 * 64;

/// Hitung indeks Continuation History `(piece, to)` yang aman (di bawah `CONT_HIST_DIM`).
#[inline(always)]
pub fn cont_hist_idx(piece: usizex, to: usizex) -> usizex {
    (piece.min(11)) * 64 + (to & 63)
}

/// Beri skor semua langkah (tanpa sort awal): TT > Tangkapan Baik > Killer > Countermove > History + ContHist(1+2 ply) > Tangkapan Buruk.
#[allow(clippy::too_many_arguments)]
pub fn score_all_moves(
    pos: &Position,
    list: &mut mv::MoveList,
    tt_move: u16x,
    killers: [u16x; 2],
    counter: u16x,
    history: &[[i32x; 64]; 64],
    cont_row1: Option<&[i16; CONT_HIST_DIM]>,
    cont_row2: Option<&[i16; CONT_HIST_DIM]>,
) {
    let n = list.count;
    let mut i = 0;
    while i < n {
        // SAFETY: `i < list.count <= MAX_MOVES` (256), `from < 64`, `to < 64`.
        unsafe {
            let m = *list.moves.get_unchecked(i);
            let sc = if m == tt_move && tt_move != 0 {
                10_000_000
            } else if mv::is_capture(m) || mv::is_promo(m) {
                let mvv = ord::score_move(pos, m);
                let fast_win = mv::is_promo(m)
                    || (mv::move_flag(m) != mv::FLAG_EP
                        && see_piece_val(pos.piece_at(mv::move_to(m)))
                            >= see_piece_val(pos.piece_at(mv::move_from(m))));
                if fast_win || see_ge(pos, m, 0) {
                    2_000_000 + mvv
                } else {
                    -1_000_000 + mvv
                }
            } else if m == killers[0] && killers[0] != 0 {
                1_000_000
            } else if m == killers[1] && killers[1] != 0 {
                900_000
            } else if m == counter && counter != 0 {
                800_000
            } else {
                let from = mv::move_from(m) as usize;
                let to = mv::move_to(m) as usize;
                let mut h = *history.get_unchecked(from).get_unchecked(to);
                if cont_row1.is_some() || cont_row2.is_some() {
                    let piece = pos.piece_at(from as u32x);
                    if piece < 12 {
                        let ch = cont_hist_idx(piece, to);
                        if let Some(r1) = cont_row1 {
                            h += *r1.get_unchecked(ch) as i32x;
                        }
                        if let Some(r2) = cont_row2 {
                            h += *r2.get_unchecked(ch) as i32x;
                        }
                    }
                }
                h
            };
            *list.scores.get_unchecked_mut(i) = sc;
        }
        i += 1;
    }
}

/// Lazy selection: tukar langkah berskor tertinggi pada rentang `idx..list.count` ke `idx`.
#[inline(always)]
pub fn pick_next_move(list: &mut mv::MoveList, idx: usizex) -> u16x {
    let n = list.count;
    // SAFETY: `idx < list.count <= MAX_MOVES` (256) dan `j` bergerak dalam `idx+1..n`.
    unsafe {
        let mut best = idx;
        let mut best_sc = *list.scores.get_unchecked(idx);
        let mut j = idx + 1;
        while j < n {
            let sc = *list.scores.get_unchecked(j);
            if sc > best_sc {
                best_sc = sc;
                best = j;
            }
            j += 1;
        }
        if best != idx {
            let tmp_m = *list.moves.get_unchecked(idx);
            *list.moves.get_unchecked_mut(idx) = *list.moves.get_unchecked(best);
            *list.moves.get_unchecked_mut(best) = tmp_m;
            let tmp_s = *list.scores.get_unchecked(idx);
            *list.scores.get_unchecked_mut(idx) = *list.scores.get_unchecked(best);
            *list.scores.get_unchecked_mut(best) = tmp_s;
        }
        *list.moves.get_unchecked(idx)
    }
}

/// Terapkan pembaruan history gravity (`delta` dibatasi, meluruh halus menuju `±HIST_MAX`).
#[inline(always)]
pub fn update_history(entry: &mut i32x, delta: i32x) {
    let clamped = delta.clamp(-HIST_MAX, HIST_MAX);
    let abs_d = clamped.abs();
    *entry += clamped - (*entry * abs_d) / HIST_MAX;
}

/// Terapkan pembaruan continuation history gravity (`i16`, rentang `±HIST_MAX`).
#[inline(always)]
pub fn update_cont_history(entry: &mut i16, delta: i32x) {
    let cur = *entry as i32x;
    let clamped = delta.clamp(-HIST_MAX, HIST_MAX);
    let abs_d = clamped.abs();
    *entry = (cur + clamped - (cur * abs_d) / HIST_MAX).clamp(-HIST_MAX, HIST_MAX) as i16;
}
