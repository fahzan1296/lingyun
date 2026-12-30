//! Jalur evaluasi f32 murni format v0 sesuai spesifikasi teknis `lingyun-model.ly1` §3.
//! Dipakai saat model v0 dimuat dengan bobot asli f32 (`v0f_ready`); menggantikan
//! jalur SIMD terkuantisasi agar tidak ada loss kuantisasi.

use super::EvalOut;
use crate::core::position::board::position::Position;
use crate::core::position::board::square as sq;
use crate::core::types::types::*;
use crate::nn::accum::FinnyTable;
use crate::nn::model::{LY_H_K, LY_L1, LY_L2, LY_PHASE_ZONES, LyModel};
use crate::nn::threat::extract_threat_vec;

const Q_F: f32 = 128.0;
const SCORE_INF_F: f32 = 30000.0;
const V0F_ALPHA: f32 = 0.001;
const V0F_TAU: f32 = 64.0;

fn clampf(v: f32, lo: f32, hi: f32) -> f32 {
    v.clamp(lo, hi)
}

/// Evaluasi f16 penuh (Stage-1 early-exit + Stage-2) per spesifikasi v0 §3.
pub fn evaluate_f16(
    model: &LyModel,
    finny: &mut FinnyTable,
    pos: &Position,
    alpha: i32x,
    beta: i32x,
) -> EvalOut {
    let us = pos.turn;
    let them = sq::color_flip(us);
    let ks_us = pos.king_square(us);
    let ks_them = pos.king_square(them);
    let p_us = us as usizex;

    if ks_us != sq::SQ_NONE {
        finny.refresh_ks(p_us, ks_us as u32x, pos, model);
    }
    if ks_them != sq::SQ_NONE {
        finny.refresh_ks(1 - p_us, ks_them as u32x, pos, model);
    }

    let ak_s: [f32; LY_H_K] = if ks_us != sq::SQ_NONE {
        let e = finny.entry_ks_ref(p_us, ks_us as usizex);
        (0..LY_H_K).map(|i| e.acc[i] as f32).collect::<Vec<_>>().try_into().unwrap()
    } else {
        [0.0; LY_H_K]
    };
    let ak_n: [f32; LY_H_K] = if ks_them != sq::SQ_NONE {
        let e = finny.entry_ks_ref(1 - p_us, ks_them as usizex);
        (0..LY_H_K).map(|i| e.acc[i] as f32).collect::<Vec<_>>().try_into().unwrap()
    } else {
        [0.0; LY_H_K]
    };

    let t32 = extract_threat_vec(pos);
    let mut t = [0.0f32; 32];
    for i in 0..32 {
        t[i] = t32[i] as f32;
    }

    // Stage-1: linear projection dari ancaman T + bias.
    let mut eval_fast = model.b_s1[0][0] as f32 + model.b_s1[1][0] as f32;
    let mut sharp_fast = model.b_s1[0][1] as f32 + model.b_s1[1][1] as f32;
    let mut sigma_fast = model.b_s1[0][2] as f32 + model.b_s1[1][2] as f32;
    let mut tactical_fast = 0.0f32;
    for ti in 0..32 {
        if t[ti] != 0.0 {
            eval_fast += t[ti] * model.w_s1_t[ti][0] as f32;
            sharp_fast += t[ti] * model.w_s1_t[ti][1] as f32;
            sigma_fast += t[ti] * model.w_s1_t[ti][2] as f32;
            tactical_fast += t[ti] * model.w_s1_tactical[ti] as f32;
        }
    }

    // PSQT danger-damped f32.
    let damp = clampf(1.0 - V0F_ALPHA * t[16].max(t[17]), 0.5, 1.0);
    let phase_norm = phase_norm_of(pos);
    let psqt_val = psqt_blend(model, pos, phase_norm);
    let stm_sign = if us == 0 { 1.0 } else { -1.0 };
    let psqt_term = damp * stm_sign * psqt_val * 0.5;

    let m_sigma = 0.0f32 + 0.0f32 * sigma_fast;
    let alpha_f = alpha as f32;
    let beta_f = beta as f32;
    if sharp_fast < V0F_TAU
        && (eval_fast + m_sigma <= alpha_f || eval_fast - m_sigma >= beta_f)
    {
        let out = EvalOut {
            eval: ((eval_fast + psqt_term).clamp(-SCORE_INF_F, SCORE_INF_F)).round() as i32x,
            sharpness: clampf(sharp_fast, 0.0, 128.0).round() as i32x,
            uncertainty: clampf(sigma_fast, 0.0, 128.0).round() as i32x,
            tactical: clampf(tactical_fast, -SCORE_INF_F, SCORE_INF_F).round() as i32x,
            early_exit: TRUE,
        };
        return out;
    }

    // Stage-2 f32: Affine FiLM + Pairwise SCReLU.
    let mut activated = [0.0f32; LY_H_K];
    for p in 0..2 {
        let aks: &[f32; LY_H_K] = if p == 0 { &ak_s } else { &ak_n };
        let half = p * 256;
        for i in 0..256 {
            let mut gamma = 0.0f32;
            let mut beta = 0.0f32;
            for ti in 0..32 {
                if t[ti] != 0.0 {
                    gamma += t[ti] * model.w_film[p][ti][256 + i] as f32;
                    beta += t[ti] * model.w_film[p][ti][i] as f32;
                }
            }
            let a0 = clampf(aks[i], 0.0, Q_F);
            if a0 == 0.0 {
                activated[half + i] = 0.0;
                continue;
            }
            let modv = clampf(((Q_F + gamma) * aks[i + 256]) / Q_F + beta, 0.0, Q_F);
            activated[half + i] = (a0 * modv) / Q_F;
        }
    }

    let mut l1 = [0.0f32; LY_L1];
    for j in 0..LY_L1 {
        let mut s = model.b_l1[j] as f32;
        for i in 0..LY_H_K {
            if activated[i] != 0.0 {
                s += activated[i] * model.w_l1[i][j] as f32;
            }
        }
        l1[j] = if s > 0.0 { s } else { 0.0 };
    }
    let mut l2 = [0.0f32; LY_L2];
    for j in 0..LY_L2 {
        let mut s = model.b_l2[j] as f32;
        for i in 0..LY_L1 {
            if l1[i] != 0.0 {
                s += l1[i] * model.w_l2[i][j] as f32;
            }
        }
        l2[j] = if s > 0.0 { s } else { 0.0 };
    }

    let count = pos.occupied.count_ones() as i32x;
    let zone = ((count / 8).min(3)) as usizex;
    let frac = ((count % 8) as f32) / 8.0;
    let z0 = zone;
    let z1 = if zone + 1 < LY_PHASE_ZONES { zone + 1 } else { zone };
    let w0 = 1.0 - frac;
    let w1 = frac;
    let w0m = if z1 == z0 { 1.0 } else { w0 };
    let w1m = if z1 == z0 { 0.0 } else { w1 };

    let mut ys = [0.0f32; 3];
    let mut tactical_y = 0.0f32;
    for o in 0..3 {
        let mut y = 0.0;
        for j in 0..LY_L2 {
            if l2[j] != 0.0 {
                let h0 = model.w_head[j][z0][o] as f32;
                let h1 = model.w_head[j][z1][o] as f32;
                y += l2[j] * (w0m * h0 + w1m * h1);
            }
        }
        let b0 = model.b_head[z0][o] as f32;
        let b1 = model.b_head[z1][o] as f32;
        y += w0m * b0 + w1m * b1;
        ys[o] = y;
    }
    for j in 0..LY_L2 {
        if l2[j] != 0.0 {
            let h0 = model.w_head_tactical[j][z0] as f32;
            let h1 = model.w_head_tactical[j][z1] as f32;
            tactical_y += l2[j] * (w0m * h0 + w1m * h1);
        }
    }
    tactical_y += model.b_head_tactical[z0] as f32 * w0m + model.b_head_tactical[z1] as f32 * w1m;

    let eval_s2 = if us == 1 { -ys[0] } else { ys[0] };
    let sharp_y = ys[1];
    let sigma_y = ys[2];
    let eval_cp = eval_s2 + 0.25 * eval_fast + psqt_term;
    EvalOut {
        eval: clampf(eval_cp, -SCORE_INF_F, SCORE_INF_F).round() as i32x,
        sharpness: clampf(sharp_y, 0.0, 128.0).round() as i32x,
        uncertainty: clampf(sigma_y, 0.0, 128.0).round() as i32x,
        tactical: clampf(tactical_y, -SCORE_INF_F, SCORE_INF_F).round() as i32x,
        early_exit: FALSE,
    }
}

fn phase_norm_of(pos: &Position) -> f32 {
    let count = pos.occupied.count_ones() as i32x;
    ((count % 8) as f32) / 8.0
}

/// Nilai PSQT mg/eg blend sisi putih (white +, black -), petak hitam dicerminkan.
fn psqt_blend(model: &LyModel, pos: &Position, phase_norm: f32) -> f32 {
    let mut mg = 0.0f32;
    let mut eg = 0.0f32;
    for pidx in 0..sq::PIECE_COUNT {
        let kind = pidx % 6;
        let color = pidx / 6;
        let mut bb = unsafe { *pos.by_piece.get_unchecked(pidx) };
        while bb != 0 {
            let s = bb.trailing_zeros() as usizex;
            bb &= bb - 1;
            let sqv = if color == 0 { s } else { s ^ 56 };
            let sign = if color == 0 { 1.0 } else { -1.0 };
            mg += sign * model.w_psqt[kind][sqv] as f32;
            eg += sign * model.w_psqt[kind][sqv] as f32;
        }
    }
    phase_norm * mg + (1.0 - phase_norm) * eg
}
