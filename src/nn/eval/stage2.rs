//! Jalur dalam Stage-2: Affine FiLM + Pairwise SCReLU + L1/L2 SIMD + Triple-Head fase halus.

use super::{EvalOut, danger_damp_from_pair};
use crate::core::types::types::*;
use crate::nn::model::{LY_H_K, LY_L2, LY_PHASE_ZONES, LY_Q_SCALE, LyModel};
use crate::nn::simd::{
    film_gamma_256, l1_matmul_pair_512x64, l1_matmul_pair_512x64_shift6, l2_matmul_pair_64x32,
    pairwise_screlu_256,
};
use crate::nn::threat::T_DIM;

/// Aktivasi Pairwise SCReLU dengan batas skala Q.
const Q_SCALE: i32x = LY_Q_SCALE as i32x;

/// Zona fase halus (4 zona) dari jumlah bidak dengan bobot lerp ke zona berikutnya.
#[inline(always)]
fn pos_phase_blend_count(count: i32x) -> (usizex, i32x) {
    let n = count.clamp(0, 32);
    let zone = ((n / 8).min(3)) as usizex;
    let w = (n % 8) * 125;
    (zone, w)
}

/// Stage-2 inti: bila `t_opt` adalah `None`, `w_film_mask == [0, 0]` sehingga cukup
/// memakai `piece_count` & `damp`.
#[allow(clippy::needless_range_loop, clippy::too_many_arguments)]
pub(super) fn stage2_deep_inner(
    model: &LyModel,
    ak_s: &[i16x; LY_H_K],
    ak_n: &[i16x; LY_H_K],
    t_opt: Option<&[i32x; T_DIM]>,
    piece_count: i32x,
    damp: i32x,
    psqt_cp: i32x,
) -> EvalOut {
    const HALF: usizex = LY_H_K / 2;
    let mut activated: [i16x; LY_H_K] = [0; LY_H_K];
    let aks: [&[i16x; LY_H_K]; 2] = [ak_s, ak_n];

    // Modulasi Affine FiLM + Pairwise SCReLU tervektorisasi per perspektif.
    for p in 0..2 {
        let mut fmask = model.w_film_mask[p];
        let has_film = fmask != 0;
        let mut gamma: [i32x; HALF] = [0; HALF];
        if let Some(t) = t_opt {
            while fmask != 0 {
                let ti = fmask.trailing_zeros() as usizex;
                fmask &= fmask - 1;
                // SAFETY: `ti < T_DIM` (32) dan `w_film[p][ti]` berukuran `512` (`HALF * 2`).
                let tv = unsafe { *t.get_unchecked(ti) };
                if tv != 0 {
                    let row_hi = unsafe {
                        &*(model.w_film[p][ti].as_ptr().add(HALF) as *const [i16x; HALF])
                    };
                    film_gamma_256(&mut gamma, tv, row_hi);
                }
            }
        }
        // SAFETY: `p < 2`, sehingga `p * HALF + HALF <= LY_H_K` (512).
        let dst_half = unsafe { &mut *(activated.as_mut_ptr().add(p * HALF) as *mut [i16x; HALF]) };
        pairwise_screlu_256(aks[p], &gamma, model.b_film_sum[p], has_film, dst_half);
    }

    let l2 = if model.q_scaled {
        let l1_v =
            l1_matmul_pair_512x64_shift6(&activated, &model.w_l1_pair, &model.b_l1, Q_SCALE * 4);
        let l2_raw = l2_matmul_pair_64x32(&l1_v, &model.w_l2_pair, &model.b_l2);
        std::array::from_fn(|o| (l2_raw[o] >> 6).max(0))
    } else {
        let l1_v = l1_matmul_pair_512x64(&activated, &model.w_l1_pair, &model.b_l1, Q_SCALE * 4);
        l2_matmul_pair_64x32(&l1_v, &model.w_l2_pair, &model.b_l2)
    };

    let (phase_zone, phase_w) = pos_phase_blend_count(piece_count);
    let z0 = phase_zone;
    let z1 = if phase_zone + 1 < LY_PHASE_ZONES {
        phase_zone + 1
    } else {
        phase_zone
    };
    let (w0, w1) = (1000 - phase_w, phase_w);
    let (mut eval_y, mut sharp_y, mut sigma_y, mut tactical_y) = (0i32, 0i32, 0i32, 0i32);
    for j in 0..LY_L2 {
        // SAFETY: `j < LY_L2` (32), `z0 < 4`, `z1 < 4`.
        let lv = unsafe { *l2.get_unchecked(j) };
        if lv == 0 {
            continue;
        }
        let h0 = unsafe { model.w_head.get_unchecked(j).get_unchecked(z0) };
        let h1 = unsafe { model.w_head.get_unchecked(j).get_unchecked(z1) };
        let h0_t = unsafe { model.w_head_tactical.get_unchecked(j).get_unchecked(z0) };
        let h1_t = unsafe { model.w_head_tactical.get_unchecked(j).get_unchecked(z1) };
        eval_y += lv * ((h0[0] as i32x * w0 + h1[0] as i32x * w1) / 1000);
        sharp_y += lv * ((h0[1] as i32x * w0 + h1[1] as i32x * w1) / 1000);
        sigma_y += lv * ((h0[2] as i32x * w0 + h1[2] as i32x * w1) / 1000);
        tactical_y += lv * ((*h0_t as i32x * w0 + *h1_t as i32x * w1) / 1000);
    }
    eval_y += (model.b_head[z0][0] * w0 + model.b_head[z1][0] * w1) / 1000;
    sharp_y += (model.b_head[z0][1] * w0 + model.b_head[z1][1] * w1) / 1000;
    sigma_y += (model.b_head[z0][2] * w0 + model.b_head[z1][2] * w1) / 1000;
    tactical_y += (model.b_head_tactical[z0] * w0 + model.b_head_tactical[z1] * w1) / 1000;

    let eval_head = if model.q_scaled { eval_y >> 12 } else { eval_y };
    let eval_total = eval_head + (psqt_cp * damp / 1000);
    EvalOut {
        eval: eval_total.clamp(-SCORE_INF, SCORE_INF),
        sharpness: sharp_y.clamp(0, 128),
        uncertainty: sigma_y.clamp(0, 128),
        tactical: tactical_y.clamp(-SCORE_INF, SCORE_INF),
        early_exit: FALSE,
    }
}

/// Stage-2 publik untuk kompatibilitas pengujian langsung.
#[inline(always)]
pub fn stage2_deep(
    model: &LyModel,
    ak_s: &[i16x; LY_H_K],
    ak_n: &[i16x; LY_H_K],
    t: &[i32x; T_DIM],
    psqt_cp: i32x,
) -> EvalOut {
    let damp = danger_damp_from_pair(t[16], t[17]);
    stage2_deep_inner(model, ak_s, ak_n, Some(t), t[28] + t[29], damp, psqt_cp)
}
