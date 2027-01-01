//! Evaluasi LY-Net v1: HM16-H1536-PW-OB8 stabil + fallback PSQT (Lingyun-1.md §2.3–2.5).

use crate::core::position::board::position::Position;
use crate::core::position::board::square as sq;
use crate::core::types::types::*;
use crate::nn::accum::FinnyTable;
use crate::nn::model::{LY_H_K, LY_HM16_DIV, LY_HM16_SCALE, LyModel};
use crate::nn::simd::pairwise_crelu_dot_1536;

/// Hasil evaluasi LY-Net v1 (HM16 stabil).
///
/// Catatan: format HM16 hanya memiliki head `eval`; `sharpness`/`uncertainty` selalu 0
/// (tidak ada head nyata). Konsisten dengan fallback PSQT.
#[derive(Clone, Copy, Debug)]
pub struct EvalOut {
    /// Skor evaluasi (centipawn, relatif sisi yang bergerak).
    pub eval: i32x,
    /// Ketajaman posisi (0..128).
    pub sharpness: i32x,
    /// Ketidakpastian evaluasi statis sigma (0..128).
    pub uncertainty: i32x,
    /// Benar bila evaluasi berhenti di Stage-1 (atau fallback PSQT).
    pub early_exit: boolx,
}

impl EvalOut {
    pub const fn empty() -> Self {
        Self {
            eval: 0,
            sharpness: 0,
            uncertainty: 0,
            early_exit: TRUE,
        }
    }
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

#[allow(dead_code)]
static ZERO_ACC: [i16x; LY_H_K] = [0; LY_H_K];

/// Evaluasi `pos` dengan HM16-H1536-PW-OB8 stabil + fallback PSQT.
/// Bila model `.ly1` belum dimuat atau bukan HM16, otomatis jatuh balik ke evaluasi PSQT inti.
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

        // Model HM16 hanya memiliki head eval (tidak ada sharpness/uncertainty). Set 0/0 agar
        // konsisten dengan fallback PSQT dan tidak menyesatkan gerbang pruning/LMR
        // (Q_SHARP_THRESH=14: 0 dan 7 keduanya < 14, sehingga keputusan search identik;
        // hanya nilai cetak yang berubah). Follow-up P2: hapus field ini sepenuhnya atau
        // implementasikan head nyata.
        let out = EvalOut {
            eval: eval_cp.clamp(-SCORE_INF, SCORE_INF),
            sharpness: 0,
            uncertainty: 0,
            early_exit: FALSE,
        };
        finny.store_eval_cache(pos.key, out);
        return out;
    }

    // Model non-HM16 (compact v1, v0 legacy) — tidak didukung lagi, jatuh balik ke PSQT.
    EvalOut {
        eval: pos.score(),
        sharpness: 0,
        uncertainty: 0,
        early_exit: TRUE,
    }
}
