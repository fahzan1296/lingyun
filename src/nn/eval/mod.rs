//! Evaluasi LY-Net v1: Stage-1 early-exit SIMD, Stage-2 Affine FiLM + Pairwise
//! SCReLU + Triple-Head + Tactical Head SIMD, EvalCache L2-resident, dan Danger-Damped PSQT (Lingyun-1.md §2.3–2.5).

mod stage1;
mod stage2;
#[cfg(test)]
mod tests;

pub use stage1::stage1_fast;
pub use stage2::stage2_deep;

use crate::core::position::board::position::Position;
use crate::core::position::board::square as sq;
use crate::core::types::types::*;
use crate::nn::accum::FinnyTable;
use crate::nn::model::{LY_H_K, LY_HM16_DIV, LY_HM16_SCALE, LyModel};
use crate::nn::simd::{pairwise_crelu_dot_1536, screlu_dot1, screlu_vnni_dot1};
use crate::nn::threat::{extract_threat_vec, king_danger_pair};
use stage1::{psqt_base_fallback, stage1_fast_inner};
use stage2::stage2_deep_inner;

/// Hasil evaluasi LY-Net v1 dengan head tambahan taktis.
#[derive(Clone, Copy, Debug)]
pub struct EvalOut {
    /// Skor evaluasi (centipawn, relatif sisi yang bergerak).
    pub eval: i32x,
    /// Ketajaman posisi (0..128).
    pub sharpness: i32x,
    /// Ketidakpastian evaluasi statis sigma (0..128).
    pub uncertainty: i32x,
    /// Skor peluang taktis (centipawn, positif = peluang taktis bagi siap yang bergerak).
    pub tactical: i32x,
    /// Benar bila evaluasi berhenti di Stage-1 (atau fallback PSQT).
    pub early_exit: boolx,
}

impl EvalOut {
    pub const fn empty() -> Self {
        Self {
            eval: 0,
            sharpness: 0,
            uncertainty: 0,
            tactical: 0,
            early_exit: TRUE,
        }
    }
}


/// Ambang bahaya: faktor peredaman PSQT saat intensitas serangan raja tinggi.
const ALPHA_REDAM_MILLI: i32x = 500;

/// Faktor peredaman bahaya dari pasangan intensitas serangan raja (skala 1000 = 1.0).
#[inline(always)]
pub(super) fn danger_damp_from_pair(danger_self: i32x, danger_enemy: i32x) -> i32x {
    let max_danger = danger_self.clamp(0, 64).max(danger_enemy.clamp(0, 64));
    1000 - (ALPHA_REDAM_MILLI * max_danger / 64)
}

/// Zona raja (king bucket, 0..12) dari petak raja yang sudah dicerminkan ke sisi kiri.
#[inline(always)]
pub fn king_bucket(mf: u32x, r: u32x) -> usizex {
    let f = mf.min(3) as usizex;
    match r {
        0 => f,
        1 => 4 + f,
        2 | 3 => 8 + if f < 2 { 0 } else { 1 },
        _ => 10 + if f < 2 { 0 } else { 1 },
    }
}

/// Hitung `(mirror, king_bucket)` untuk petak raja `ks` (0..64).
#[inline(always)]
pub fn king_bucket_for_sq(ks: u32x) -> (usizex, usizex) {
    let f = sq::file_of(ks);
    let r = sq::rank_of(ks);
    let mirror = if f > 3 { 1 } else { 0 };
    let mf = if f > 3 { 7 - f } else { f };
    (mirror, king_bucket(mf, r))
}

static ZERO_ACC: [i16x; LY_H_K] = [0; LY_H_K];

/// Evaluasi `pos` dengan EvalCache L2-resident + Stage-1 early-exit (zero-copy akumulator).
/// Bila model `.ly1` belum dimuat, otomatis jatuh balik ke evaluasi PSQT inti.
pub fn evaluate_cascade(
    model: &LyModel,
    finny: &mut FinnyTable,
    pos: &Position,
    alpha: i32x,
    beta: i32x,
    margin: i32x,
    sharp_thresh: i32x,
) -> EvalOut {
    if !model.loaded {
        return EvalOut {
            eval: pos.score(),
            sharpness: 0,
            uncertainty: 0,
            tactical: 0,
            early_exit: TRUE,
        };
    }

    if let Some(cached) = finny.probe_eval_cache(pos.key, alpha, beta, margin, sharp_thresh) {
        return cached;
    }

    if let Some(hm) = model.hm16.as_deref() {
        let us = pos.turn;
        let them = sq::color_flip(us);
        let ks_us = pos.king_square(us);
        let ks_them = pos.king_square(them);
        if ks_us == sq::SQ_NONE || ks_them == sq::SQ_NONE {
            return EvalOut {
                eval: pos.score(),
                sharpness: 0,
                uncertainty: 0,
                tactical: 0,
                early_exit: TRUE,
            };
        }
        let (acc_us, acc_them) = finny.refresh_hm16_pair(
            us as usizex,
            ks_us as usizex,
            them as usizex,
            ks_them as usizex,
            pos,
            hm,
        );
        let count = pos.occupied.count_ones() as usizex;
        let ob = (count.saturating_sub(2) / 4).min(7);
        let e_us = pairwise_crelu_dot_1536(acc_us, &hm.w_out[ob][0]);
        let e_them = pairwise_crelu_dot_1536(acc_them, &hm.w_out[ob][1]);
        let total = e_us as i64 + e_them as i64 + hm.b_out[ob] as i64;
        let eval_cp = ((total * LY_HM16_SCALE as i64) / LY_HM16_DIV) as i32;

        // HM16 has no auxiliary heads; derive sharpness/uncertainty from king danger
        // and eval spread between perspectives so search pruning stays calibrated.
        let (ds, de) = king_danger_pair(pos);
        let damp = danger_damp_from_pair(ds, de);
        let danger_level = 1000i32 - damp; // 0..=500
        let mut uncertainty = (danger_level as i64 * 128 / 1000) as i32; // 0..=64
        let spread = (e_us as i64 - e_them as i64).abs()
            * LY_HM16_SCALE as i64
            / LY_HM16_DIV;
        uncertainty += (spread.min(128) as i32) / 2; // 0..=64
        uncertainty = uncertainty.clamp(0, 128);

        let mut sharpness = (danger_level as i64 * 128 / 1000) as i32; // 0..=64
        sharpness += (spread.min(128) as i32) / 4; // 0..=32
        sharpness = sharpness.clamp(0, 128);

        let out = EvalOut {
            eval: eval_cp.clamp(-SCORE_INF, SCORE_INF),
            sharpness,
            uncertainty,
            tactical: 0,
            early_exit: TRUE,
        };
        finny.store_eval_cache(pos.key, out);
        return out;
    }

    let us = pos.turn;
    let them = sq::color_flip(us);
    let ks_us = pos.king_square(us);
    let ks_them = pos.king_square(them);
    let (p_us, p_them) = (us as usizex, them as usizex);

    if ks_us != sq::SQ_NONE {
        finny.refresh_ks(p_us, ks_us, pos, model);
    }
    if ks_them != sq::SQ_NONE {
        finny.refresh_ks(p_them, ks_them, pos, model);
    }

    let (ak_s, psqt_cp) = if ks_us != sq::SQ_NONE {
        let e = finny.entry_ks_ref(p_us, ks_us as usizex);
        (&e.acc, e.psqt_side / 2)
    } else {
        (&ZERO_ACC, psqt_base_fallback(pos, model))
    };
    let ak_n = if ks_them != sq::SQ_NONE {
        &finny.entry_ks_ref(p_them, ks_them as usizex).acc
    } else {
        &ZERO_ACC
    };

    if model.screlu_ob8 {
        let count = pos.occupied.count_ones() as usizex;
        let b = (count.saturating_sub(2) / 4).min(7);
        let e0 = screlu_vnni_dot1(ak_s, &model.w_ob8_simd[b][0]);
        let e1 = screlu_vnni_dot1(ak_n, &model.w_ob8_simd[b][1]);
        let raw = e0 + e1 + model.b_l1[b * 2] + model.b_l1[b * 2 + 1];
        let eval_nn = (raw >> 15) + psqt_cp;
        let out = EvalOut {
            eval: eval_nn.clamp(-SCORE_INF, SCORE_INF),
            sharpness: 0,
            uncertainty: 0,
            tactical: 0,
            early_exit: TRUE,
        };
        finny.store_eval_cache(pos.key, out);
        return out;
    }

    if model.fast_screlu {
        let e0 = screlu_dot1(ak_s, &model.w_s1_simd[0][0]);
        let e1 = screlu_dot1(ak_n, &model.w_s1_simd[1][0]);
        let raw = e0 + e1 + model.b_s1[0][0] + model.b_s1[1][0];
        let eval_nn = (raw >> 16) + psqt_cp;
        let out = EvalOut {
            eval: eval_nn.clamp(-SCORE_INF, SCORE_INF),
            sharpness: 0,
            uncertainty: 0,
            tactical: 0,
            early_exit: TRUE,
        };
        finny.store_eval_cache(pos.key, out);
        return out;
    }

    let (t_cached, damp, eval_fast, sharp_fast, sigma_fast, tac_fast) = if model.w_s1_t_mask == 0 && model.w_s1_tactical_mask == 0 {
        let (ds, de) = king_danger_pair(pos);
        let damp = danger_damp_from_pair(ds, de);
        let (ef, sf, uf, tf) = stage1_fast_inner(model, ak_s, ak_n, psqt_cp, damp, None);
        (None, damp, ef, sf, uf, tf)
    } else {
        let t = extract_threat_vec(pos);
        let damp = danger_damp_from_pair(t[16], t[17]);
        let (ef, sf, uf, tf) = stage1_fast_inner(model, ak_s, ak_n, psqt_cp, damp, Some(&t));
        (Some(t), damp, ef, sf, uf, tf)
    };

    let m_sigma = margin + sigma_fast;
    if sharp_fast < sharp_thresh && (eval_fast + m_sigma <= alpha || eval_fast - m_sigma >= beta) {
        let out = EvalOut {
            eval: eval_fast,
            sharpness: sharp_fast,
            uncertainty: sigma_fast,
            tactical: tac_fast,
            early_exit: TRUE,
        };
        finny.store_eval_cache(pos.key, out);
        return out;
    }

    let mut out = if model.w_film_mask[0] == 0 && model.w_film_mask[1] == 0 {
        let count = pos.occupied.count_ones() as i32x;
        stage2_deep_inner(model, ak_s, ak_n, None, count, damp, psqt_cp)
    } else {
        let t = t_cached.unwrap_or_else(|| extract_threat_vec(pos));
        stage2_deep_inner(model, ak_s, ak_n, Some(&t), t[28] + t[29], damp, psqt_cp)
    };
    out.tactical += tac_fast;
    finny.store_eval_cache(pos.key, out);
    out
}
