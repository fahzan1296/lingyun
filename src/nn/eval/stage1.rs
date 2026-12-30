//! Jalur cepat Stage-1 early-exit dengan dot product SIMD (`stage1_dot1` / `stage1_dot3`).

use super::danger_damp_from_pair;
use crate::core::position::board::position::Position;
use crate::core::position::board::square as sq;
use crate::core::types::types::*;
use crate::nn::model::{LY_H_K, LyModel};
use crate::nn::simd::{stage1_dot1, stage1_dot3};
use crate::nn::threat::T_DIM;

/// Skor PSQT dasar (fallback saat posisi sintetis tidak memiliki raja).
#[inline(always)]
pub(super) fn psqt_base_fallback(pos: &Position, model: &LyModel) -> i32x {
    let mut white_score: i32x = 0;
    for kind in 0..6 {
        // SAFETY: `kind < 6`, `kind + 6 < 12`, `s < 64`, `s ^ 56 < 64`.
        unsafe {
            let table = model.w_psqt.get_unchecked(kind);
            let mut bb = *pos.by_piece.get_unchecked(kind);
            while bb != 0 {
                let s = bb.trailing_zeros() as usizex;
                bb &= bb - 1;
                white_score += *table.get_unchecked(s) as i32x;
            }
            let mut bb = *pos.by_piece.get_unchecked(6 + kind);
            while bb != 0 {
                let s = bb.trailing_zeros() as usizex;
                bb &= bb - 1;
                white_score -= *table.get_unchecked(s ^ 56) as i32x;
            }
        }
    }
    let score = if pos.turn == sq::COLOR_WHITE {
        white_score
    } else {
        -white_score
    };
    score / 2
}

/// Stage-1 inti: bila `t_opt` adalah `None`, bobot `w_s1_t` dan `w_s1_tactical` dijamin nol dan hanya
/// pasangan bahaya raja yang dipakai.
#[inline(always)]
pub(super) fn stage1_fast_inner(
    model: &LyModel,
    ak_s: &[i16x; LY_H_K],
    ak_n: &[i16x; LY_H_K],
    psqt_cp: i32x,
    damp: i32x,
    t_opt: Option<&[i32x; T_DIM]>,
) -> (i32x, i32x, i32x, i32x) {
    let (e0, s0, u0) = if model.w_s1_aux_nonzero[0] {
        stage1_dot3(
            ak_s,
            &model.w_s1_simd[0][0],
            &model.w_s1_simd[0][1],
            &model.w_s1_simd[0][2],
        )
    } else {
        (stage1_dot1(ak_s, &model.w_s1_simd[0][0]), 0, 0)
    };
    let (e1, s1, u1) = if model.w_s1_aux_nonzero[1] {
        stage1_dot3(
            ak_n,
            &model.w_s1_simd[1][0],
            &model.w_s1_simd[1][1],
            &model.w_s1_simd[1][2],
        )
    } else {
        (stage1_dot1(ak_n, &model.w_s1_simd[1][0]), 0, 0)
    };
    let eval_raw = e0 + e1 + model.b_s1[0][0] + model.b_s1[1][0];
    let mut eval_fast = if model.q_scaled {
        eval_raw >> 16
    } else {
        eval_raw
    };
    let mut sharp_fast = s0 + s1 + model.b_s1[0][1] + model.b_s1[1][1];
    let mut sigma_fast = u0 + u1 + model.b_s1[0][2] + model.b_s1[1][2];
    let mut tactical_fast = 0i32;

    if let Some(t) = t_opt {
        let mut mask = model.w_s1_t_mask;
        while mask != 0 {
            let ti = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            // SAFETY: `ti < T_DIM` (32).
            let tv = unsafe { *t.get_unchecked(ti) };
            if tv != 0 {
                let row = unsafe { model.w_s1_t.get_unchecked(ti) };
                eval_fast += tv * row[0] as i32x;
                sharp_fast += tv * row[1] as i32x;
                sigma_fast += tv * row[2] as i32x;
            }
        }
        let mut tmask = model.w_s1_tactical_mask;
        while tmask != 0 {
            let ti = tmask.trailing_zeros() as usizex;
            tmask &= tmask - 1;
            // SAFETY: `ti < T_DIM` (32).
            let tv = unsafe { *t.get_unchecked(ti) };
            if tv != 0 {
                tactical_fast += tv * model.w_s1_tactical[ti] as i32x;
            }
        }
    }

    eval_fast += psqt_cp * damp / 1000;
    (
        eval_fast.clamp(-SCORE_INF, SCORE_INF),
        sharp_fast.clamp(0, 128),
        sigma_fast.clamp(0, 128),
        tactical_fast.clamp(-SCORE_INF, SCORE_INF),
    )
}

/// Stage-1 publik untuk kompatibilitas pengujian langsung.
#[inline(always)]
pub fn stage1_fast(
    model: &LyModel,
    ak_s: &[i16x; LY_H_K],
    ak_n: &[i16x; LY_H_K],
    psqt_cp: i32x,
    t: &[i32x; T_DIM],
) -> (i32x, i32x, i32x, i32x) {
    let damp = danger_damp_from_pair(t[16], t[17]);
    stage1_fast_inner(model, ak_s, ak_n, psqt_cp, damp, Some(t))
}

