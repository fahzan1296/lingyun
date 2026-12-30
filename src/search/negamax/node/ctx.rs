//! Konteks pencarian (`SearchCtx`), status tahap TT, Pawn-Hash Correction History, skor seri, dan cek abort.

use super::MATE_MARGIN;
use crate::core::position::board::position::Position;
use crate::core::position::board::square as sq;
use crate::core::types::types::*;
use crate::nn::accum::FinnyTable;
use crate::nn::eval::{EvalOut, evaluate_cascade};
use crate::nn::model::LyModel;
use crate::search::negamax::path::{PLY_MAX, Path};
use crate::search::negamax::see::CONT_HIST_DIM;
use crate::search::table::Table;
use crate::search::types::{NODE_STOP_INTERVAL, SearchStats};

/// Jumlah bucket untuk Pawn-Hash Correction History per sisi (4096 x 2 sisi x 2B = 16 KiB, muat L1).
pub const CORR_SIZE: usizex = 4096;
/// Batas maksimum koreksi statis real-time (centipawn).
const CORR_LIMIT: i32x = 64;
/// Skala fixed-point untuk entry `i16`.
const CORR_SCALE: i32x = 16;
const CORR_ENTRY_LIMIT: i32x = CORR_LIMIT * CORR_SCALE;

/// Status yang diteruskan ke Tahap 2 bila TT-move tidak menghasilkan beta cutoff.
pub(super) struct StagedState {
    pub(super) tried_tt_move: u16x,
    pub(super) legal_moves: usizex,
    pub(super) best_score: i32x,
    pub(super) best_move: u16x,
    pub(super) alpha: i32x,
    pub(super) quiet_tried: u16x,
    pub(super) quiet_tried_piece: u8x,
}

impl StagedState {
    #[inline(always)]
    pub(super) const fn empty(alpha: i32x) -> Self {
        Self {
            tried_tt_move: 0,
            legal_moves: 0,
            best_score: -SCORE_INF,
            best_move: 0,
            alpha,
            quiet_tried: 0,
            quiet_tried_piece: sq::PIECE_NONE as u8x,
        }
    }
}

/// Hasil Tahap 1 Staged TT-Move.
pub(super) enum StagedTtOutcome {
    Cutoff(i32x),
    Stopped,
    Continue(StagedState),
}

/// Konteks pencarian yang dibawa sepanjang pohon rekursif tanpa alokasi per node.
pub struct SearchCtx<'a> {
    /// Tabel transposisi lockless bersama untuk posisi yang dikunjungi pada pencarian ini.
    pub table: &'a Table,
    /// Penghitung node berjalan.
    pub stats: &'a mut SearchStats,
    /// Tumpukan riwayat permainan + jalur pencarian untuk deteksi repetisi.
    pub path: &'a mut Path,
    /// Model evaluasi LY-Net v1 (fallback otomatis ke PSQT bila belum dimuat).
    pub model: &'a LyModel,
    /// Cache akumulator FinnyTable untuk LY-Net v1.
    pub finny: &'a mut FinnyTable,
    /// Batas jumlah node (0 = tidak terbatas).
    pub nodes_max: u64x,
    /// Callback berhenti milik host yang diperiksa secara berkala.
    pub stop: fn() -> bool,
    /// Flag berhenti lengket untuk mencegah skor atau entri TT korup saat abort.
    pub stopped: boolx,
    /// Sisi yang bergerak pada root (untuk tanda anti-draw contempt).
    pub root_side: u8x,
    /// Besaran contempt adaptif fase dalam centipawn.
    pub contempt: i32x,
    /// Killer moves: dua langkah tenang pemotong beta terbaik per ply.
    pub killer_moves: [[u16x; 2]; PLY_MAX as usizex],
    /// History heuristic terpisah per sisi: `[side][from][to]`.
    pub history: [[[i32x; 64]; 64]; 2],
    /// Continuation history 1-ply (opsional).
    pub cont_hist: Box<[[i16; CONT_HIST_DIM]]>,
    /// Tabel countermove diindeks oleh langkah lawan sebelumnya `(from, to)`.
    pub countermove: [[u16x; 64]; 64],
    /// Tumpukan evaluasi statis per ply untuk heuristik `improving`.
    pub eval_stack: [i32x; PLY_MAX as usizex],
    /// Indeks `(prev_piece * 64 + prev_to)` per ply untuk Continuation History (`u16::MAX` = none).
    pub prev_ch_stack: [u16x; PLY_MAX as usizex],
    /// Pawn-Structure Hash Correction History (`[sisi][4096]`, 16 KiB di L1).
    pub pawn_corr: Box<[[i16; CORR_SIZE]; 2]>,
}

/// Hash cepat struktur pion (Putih + Hitam) ke indeks `0..CORR_SIZE`.
#[inline(always)]
fn pawn_corr_idx(pos: &Position) -> usizex {
    let h = pos.by_piece[0].wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ pos.by_piece[6].wrapping_mul(0xBF58_476D_1CE4_E5B9);
    ((h ^ (h >> 32)) as usizex) & (CORR_SIZE - 1)
}

/// Evaluasi statis `pos` menggunakan LY-Net v1 (atau PSQT fallback bila belum dimuat).
#[inline(always)]
pub fn eval_position(pos: &Position, ctx: &mut SearchCtx) -> i32x {
    let out = evaluate_cascade(ctx.model, ctx.finny, pos, -SCORE_INF, SCORE_INF, 0, 0);
    apply_correction(pos, ctx, out.eval)
}

/// Benar jika backend aktif adalah model LY-Net v1 yang telah dimuat.
#[inline(always)]
pub fn is_lynet_active(ctx: &SearchCtx) -> boolx {
    ctx.model.loaded
}

/// Evaluasi taktis dengan Stage-1 early-exit yang dikendalikan window & sharpness (sudah terkoreksi).
#[inline(always)]
pub fn eval_tactical(
    pos: &Position,
    ctx: &mut SearchCtx,
    alpha: i32x,
    beta: i32x,
    margin: i32x,
    sharp_thresh: i32x,
) -> EvalOut {
    let mut out = evaluate_cascade(ctx.model, ctx.finny, pos, alpha, beta, margin, sharp_thresh);
    out.eval = apply_correction(pos, ctx, out.eval);
    out
}

/// Evaluasi taktis yang mengembalikan `(EvalOut_terkoreksi, raw_eval_mentah_tanpa_koreksi)`.
#[inline(always)]
pub(super) fn eval_tactical_with_raw(
    pos: &Position,
    ctx: &mut SearchCtx,
    alpha: i32x,
    beta: i32x,
    margin: i32x,
    sharp_thresh: i32x,
) -> (EvalOut, i32x) {
    let mut out = evaluate_cascade(ctx.model, ctx.finny, pos, alpha, beta, margin, sharp_thresh);
    let raw = out.eval;
    out.eval = apply_correction(pos, ctx, raw);
    (out, raw)
}

/// Terapkan koreksi real-time dari Pawn-Structure Hash Correction History.
#[inline(always)]
pub(super) fn apply_correction(pos: &Position, ctx: &SearchCtx, raw_eval: i32x) -> i32x {
    if !ctx.model.loaded {
        return raw_eval;
    }
    let side = pos.turn as usizex;
    let pi = pawn_corr_idx(pos);
    let corr = (ctx.pawn_corr[side][pi] as i32x / CORR_SCALE).clamp(-CORR_LIMIT, CORR_LIMIT);
    (raw_eval + corr).clamp(-SCORE_INF + MATE_MARGIN, SCORE_INF - MATE_MARGIN)
}

/// Perbarui Pawn-Structure Hash Correction History ketika hasil pencarian bersih dari skor mate.
#[inline(always)]
pub(super) fn update_correction(pos: &Position, ctx: &mut SearchCtx, depth: u32x, diff: i32x) {
    if !ctx.model.loaded {
        return;
    }
    let side = pos.turn as usizex;
    let pi = pawn_corr_idx(pos);
    let weight = (depth.min(10) as i32x + 1) * 3;
    let target = (diff * CORR_SCALE).clamp(-CORR_ENTRY_LIMIT, CORR_ENTRY_LIMIT);
    let cur = ctx.pawn_corr[side][pi] as i32x;
    let next =
        ((cur * (256 - weight) + target * weight) / 256).clamp(-CORR_ENTRY_LIMIT, CORR_ENTRY_LIMIT);
    ctx.pawn_corr[side][pi] = next as i16;
}

/// Skor anti-draw dari perspektif root untuk repetisi dan aturan 50-langkah.
#[inline(always)]
pub fn draw_score(pos: &Position, ctx: &SearchCtx) -> i32x {
    let base = ctx.contempt;
    let raw_psqt = pos.score();
    let root_adv = if pos.turn == ctx.root_side {
        raw_psqt
    } else {
        -raw_psqt
    };
    let win_penalty = if base > 0 && root_adv > 150 {
        (root_adv / 4).min(200)
    } else {
        0
    };
    let pen = base.saturating_add(win_penalty);
    if pos.turn == ctx.root_side { -pen } else { pen }
}

/// Periksa kondisi berhenti (node cap atau host stop callback) dan kunci `ctx.stopped`.
#[inline(always)]
pub fn check_abort(ctx: &mut SearchCtx) -> boolx {
    if ctx.stopped {
        return TRUE;
    }
    if ctx.nodes_max > 0 && ctx.stats.nodes >= ctx.nodes_max {
        ctx.stopped = TRUE;
        return TRUE;
    }
    if (ctx.stats.nodes & (NODE_STOP_INTERVAL - 1)) == 0 && (ctx.stop)() {
        ctx.stopped = TRUE;
        return TRUE;
    }
    FALSE
}
