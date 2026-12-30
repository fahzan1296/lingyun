//! Trainer native **LY-Net v1** (`.ly1`) untuk Lingyun.
//!
//! Membaca stream posisi `fen\tstm_cp\tpiece_count` dari stdin (misalnya dari
//! dataset terkurasi `Fahzan1096/Lingyun-self-label`), melatih seluruh parameter
//! inti (`w_k`, `b_acc`, `w_psqt` diinisialisasi PeSTO, `w_s1`/`b_s1`,
//! `w_l1`/`b_l1`, `w_l2`/`b_l2`, dan `w_head`/`b_head` 4 zona fase) dengan AdamW,
//! lalu mengekspor berkas biner `.ly1` ringkas yang langsung lolos validator engine.

use std::env;
use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::time::{Duration, Instant};

use lingyun::nn::model::{
    LY_F, LY_H_K, LY_L1, LY_L2, LY_PHASE_ZONES, LyModel, load_into, validate,
};

const HALF: usize = LY_H_K / 2;
const Q_SCALE: f32 = 256.0;
const L1_MAX_F: f32 = 1024.0;
const CKPT_MAGIC: &[u8; 8] = b"LY1TRN01";

const BETA1: f32 = 0.9;
const BETA2: f32 = 0.999;
const EPS: f32 = 1e-8;
const CP_NORM: f32 = 400.0;

/// Nilai material PeSTO middlegame (P, N, B, R, Q, K).
const MG_VALUE: [i32; 6] = [82, 337, 365, 477, 1025, 0];

/// Tabel PeSTO middlegame (orientasi visual `a8..h1`, sama dengan `src/core/eval/psqt.rs`).
const MG_TABLE: [[i16; 64]; 6] = [
    [
        0, 0, 0, 0, 0, 0, 0, 0, 98, 134, 61, 95, 68, 126, 34, -11, -6, 7, 26, 31, 65, 56, 25, -20,
        -14, 13, 6, 21, 23, 12, 17, -23, -27, -2, -5, 12, 17, 6, 10, -25, -26, -4, -4, -10, 3, 3,
        33, -12, -35, -1, -20, -23, -15, 24, 38, -22, 0, 0, 0, 0, 0, 0, 0, 0,
    ],
    [
        -167, -89, -34, -49, 61, -97, -15, -107, -73, -41, 72, 36, 23, 62, 7, -17, -47, 60, 37, 65,
        84, 129, 73, 44, -9, 17, 19, 53, 37, 69, 18, 22, -13, 4, 16, 13, 28, 19, 21, -8, -23, -9,
        12, 10, 19, 17, 25, -16, -29, -53, -12, -3, -1, 18, -14, -19, -105, -21, -58, -33, -17,
        -28, -19, -23,
    ],
    [
        -29, 4, -82, -37, -25, -42, 7, -8, -26, 16, -18, -13, 30, 59, 18, -47, -16, 37, 43, 40, 35,
        50, 37, -2, -4, 5, 19, 50, 37, 37, 7, -2, -6, 13, 13, 26, 34, 12, 10, 4, 0, 15, 15, 15, 14,
        27, 18, 10, 4, 15, 16, 0, 7, 21, 33, 1, -33, -3, -14, -21, -13, -12, -39, -21,
    ],
    [
        32, 42, 32, 51, 63, 9, 31, 43, 27, 32, 58, 62, 80, 67, 26, 44, -5, 19, 26, 36, 17, 45, 61,
        16, -24, -11, 7, 26, 24, 35, -8, -20, -36, -26, -12, -1, 9, -7, 6, -23, -45, -25, -16, -17,
        3, 0, -5, -33, -44, -16, -20, -9, -1, 11, -6, -71, -19, -13, 1, 17, 16, 7, -37, -26,
    ],
    [
        -28, 0, 29, 12, 59, 44, 43, 45, -24, -39, -5, 1, -16, 57, 28, 54, -13, -17, 7, 8, 29, 56,
        47, 57, -27, -27, -16, -16, -1, 17, -2, 1, -9, -26, -9, -10, -2, -4, 3, -3, -14, 2, -11,
        -2, -5, 2, 14, 5, -35, -8, 11, 2, 8, 15, -3, 1, -1, -18, -9, 10, -15, -25, -31, -50,
    ],
    [
        -65, 23, 16, -15, -56, -34, 2, 13, 29, -1, -20, -7, -8, -4, -38, -29, -9, 24, 2, -16, -20,
        6, 22, -22, -17, -20, -12, -27, -30, -25, -14, -36, -49, -1, -27, -39, -46, -44, -33, -51,
        -14, -14, -22, -46, -44, -30, -15, -27, 1, 7, -8, -64, -43, -16, 9, 8, -15, 36, 12, -54, 8,
        -28, 24, 14,
    ],
];

/// RNG deterministik SplitMix64 untuk inisialisasi bobot.
struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn next_signed(&mut self) -> f32 {
        let u = (self.next_u64() >> 40) as f32 * (1.0 / (1u64 << 24) as f32);
        u * 2.0 - 1.0
    }
}

/// Petak relatif raja identik dengan `src/nn/accum/mod.rs::rel_sq`.
#[inline(always)]
fn rel_sq(mirror: usize, ks: usize, s: usize) -> usize {
    let (mut f, mut kf) = (s & 7, ks & 7);
    if mirror != 0 {
        f = 7 - f;
        kf = 7 - kf;
    }
    ((((s >> 3) + 8 - (ks >> 3)) & 7) << 3) | ((f + 8 - kf) & 7)
}

/// Fitur hasil parsing satu posisi FEN.
struct ParsedPos {
    /// Fitur aktif perspektif sisi melangkah (`stm`).
    feat_us: [u16; 32],
    /// Fitur aktif perspektif lawan.
    feat_them: [u16; 32],
    /// Indeks `(kind, sq_oriented)` untuk `w_psqt` beserta tanda `+1`/`-1` relatif `stm`.
    psqt_idx: [u16; 32],
    psqt_sign: [f32; 32],
    n_pieces: usize,
    stm_is_white: bool,
}

/// Parse FEN secara zero-allocation langsung ke fitur `LY-Net v1`.
fn parse_fen_ly1(fen: &str) -> Option<ParsedPos> {
    let mut parts = fen.split_ascii_whitespace();
    let board = parts.next()?;
    let side = parts.next()?;
    let stm_is_white = match side {
        "w" => true,
        "b" => false,
        _ => return None,
    };

    let mut pidx_list = [0u8; 32];
    let mut sq_list = [0u8; 32];
    let mut n = 0usize;
    let mut ks_w: Option<usize> = None;
    let mut ks_b: Option<usize> = None;

    let mut rank: i32 = 7;
    let mut file: i32 = 0;
    for b in board.bytes() {
        if b == b'/' {
            rank -= 1;
            file = 0;
            continue;
        }
        if b.is_ascii_digit() {
            file += (b - b'0') as i32;
            continue;
        }
        if !(0..8).contains(&rank) || !(0..8).contains(&file) || n >= 32 {
            return None;
        }
        let pidx = match b {
            b'P' => 0,
            b'N' => 1,
            b'B' => 2,
            b'R' => 3,
            b'Q' => 4,
            b'K' => 5,
            b'p' => 6,
            b'n' => 7,
            b'b' => 8,
            b'r' => 9,
            b'q' => 10,
            b'k' => 11,
            _ => return None,
        };
        let sq = (rank * 8 + file) as usize;
        if pidx == 5 {
            ks_w = Some(sq);
        } else if pidx == 11 {
            ks_b = Some(sq);
        }
        pidx_list[n] = pidx;
        sq_list[n] = sq as u8;
        n += 1;
        file += 1;
    }

    let ks_w = ks_w?;
    let ks_b = ks_b?;
    let (ks_us, ks_them) = if stm_is_white {
        (ks_w, ks_b)
    } else {
        (ks_b, ks_w)
    };
    let mirror_us = usize::from((ks_us & 7) > 3);
    let mirror_them = usize::from((ks_them & 7) > 3);

    let mut feat_us = [0u16; 32];
    let mut feat_them = [0u16; 32];
    let mut psqt_idx = [0u16; 32];
    let mut psqt_sign = [0.0f32; 32];

    for i in 0..n {
        let pidx = pidx_list[i] as usize;
        let sq = sq_list[i] as usize;
        feat_us[i] = ((pidx << 6) | rel_sq(mirror_us, ks_us, sq)) as u16;
        feat_them[i] = ((pidx << 6) | rel_sq(mirror_them, ks_them, sq)) as u16;

        let kind = pidx % 6;
        let is_white = pidx < 6;
        let sq_oriented = if is_white { sq } else { sq ^ 56 };
        psqt_idx[i] = (kind * 64 + sq_oriented) as u16;
        psqt_sign[i] = if is_white == stm_is_white { 1.0 } else { -1.0 };
    }

    Some(ParsedPos {
        feat_us,
        feat_them,
        psqt_idx,
        psqt_sign,
        n_pieces: n,
        stm_is_white,
    })
}

/// Parameter trainable `LY-Net v1` dalam satuan `f32` yang sejajar dengan kuantisasi engine.
///
/// Kontrak skala:
/// - `acc_f` = `acc_i16 / 256` (sehingga `clamp(acc_f, 0, 1)` cocok dengan `clamp(acc_i16, 0, 256)`).
/// - `act_f` = `clamp(a1, 0, 1) * clamp(a2, 0, 1)` (`act_i16 ≈ 256 * act_f`).
/// - `w_psqt_f` dalam **centipawn** (saat ekspor dikali `2.0` karena `evaluate_cascade` membagi `psqt_side / 2`).
/// - `w_l1_f`, `b_l1_f` langsung memetakan ke `i16`/`i32` pada `l1_matmul_pair_512x64` (rentang keluaran `0..1024`).
/// - `w_l2_f`, `b_l2_f` dan `w_head_f`, `b_head_f` diekspor dengan skala integer konsisten.
struct LyWeights {
    w_k: Vec<f32>,    // [2 * LY_F * LY_H_K]
    b_acc: Vec<f32>,  // [2 * LY_H_K]
    w_psqt: Vec<f32>, // [6 * 64] (centipawn)
    w_s1: Vec<f32>,   // [2 * LY_H_K] (eval head Stage-1)
    b_s1: [f32; 2],
    w_l1: Vec<f32>,   // [LY_H_K * LY_L1]
    b_l1: Vec<f32>,   // [LY_L1]
    w_l2: Vec<f32>,   // [LY_L1 * LY_L2]
    b_l2: Vec<f32>,   // [LY_L2]
    w_head: Vec<f32>, // [LY_L2 * LY_PHASE_ZONES]
    b_head: [f32; LY_PHASE_ZONES],
}

impl LyWeights {
    fn new(seed: u64) -> Self {
        let mut rng = Rng(seed);
        let mut w_k = vec![0.0f32; 2 * LY_F * LY_H_K];
        for v in &mut w_k {
            *v = rng.next_signed() * 0.08;
        }
        let b_acc = vec![0.5f32; 2 * LY_H_K];

        // Inisialisasi w_psqt langsung dari PeSTO MG (dalam centipawn, orientasi a1=0..h8=63).
        let mut w_psqt = vec![0.0f32; 6 * 64];
        for kind in 0..6 {
            for s in 0..64 {
                w_psqt[kind * 64 + s] = (MG_VALUE[kind] + MG_TABLE[kind][s ^ 56] as i32) as f32;
            }
        }

        let mut w_s1 = vec![0.0f32; 2 * LY_H_K];
        for v in &mut w_s1 {
            *v = rng.next_signed() * 0.5;
        }
        let mut w_l1 = vec![0.0f32; LY_H_K * LY_L1];
        for v in &mut w_l1 {
            *v = rng.next_signed() * 0.2;
        }
        let b_l1 = vec![0.0f32; LY_L1];

        let mut w_l2 = vec![0.0f32; LY_L1 * LY_L2];
        for v in &mut w_l2 {
            *v = rng.next_signed() * 0.02;
        }
        let b_l2 = vec![0.0f32; LY_L2];

        let mut w_head = vec![0.0f32; LY_L2 * LY_PHASE_ZONES];
        for v in &mut w_head {
            *v = rng.next_signed() * 0.5;
        }

        Self {
            w_k,
            b_acc,
            w_psqt,
            w_s1,
            b_s1: [0.0; 2],
            w_l1,
            b_l1,
            w_l2,
            b_l2,
            w_head,
            b_head: [0.0; LY_PHASE_ZONES],
        }
    }

    fn zeros() -> Self {
        Self {
            w_k: vec![0.0; 2 * LY_F * LY_H_K],
            b_acc: vec![0.0; 2 * LY_H_K],
            w_psqt: vec![0.0; 6 * 64],
            w_s1: vec![0.0; 2 * LY_H_K],
            b_s1: [0.0; 2],
            w_l1: vec![0.0; LY_H_K * LY_L1],
            b_l1: vec![0.0; LY_L1],
            w_l2: vec![0.0; LY_L1 * LY_L2],
            b_l2: vec![0.0; LY_L2],
            w_head: vec![0.0; LY_L2 * LY_PHASE_ZONES],
            b_head: [0.0; LY_PHASE_ZONES],
        }
    }

    fn merge_from(&mut self, other: &Self) {
        for (a, &b) in self.w_k.iter_mut().zip(other.w_k.iter()) {
            *a += b;
        }
        for (a, &b) in self.b_acc.iter_mut().zip(other.b_acc.iter()) {
            *a += b;
        }
        for (a, &b) in self.w_psqt.iter_mut().zip(other.w_psqt.iter()) {
            *a += b;
        }
        for (a, &b) in self.w_s1.iter_mut().zip(other.w_s1.iter()) {
            *a += b;
        }
        for i in 0..2 {
            self.b_s1[i] += other.b_s1[i];
        }
        for (a, &b) in self.w_l1.iter_mut().zip(other.w_l1.iter()) {
            *a += b;
        }
        for (a, &b) in self.b_l1.iter_mut().zip(other.b_l1.iter()) {
            *a += b;
        }
        for (a, &b) in self.w_l2.iter_mut().zip(other.w_l2.iter()) {
            *a += b;
        }
        for (a, &b) in self.b_l2.iter_mut().zip(other.b_l2.iter()) {
            *a += b;
        }
        for (a, &b) in self.w_head.iter_mut().zip(other.w_head.iter()) {
            *a += b;
        }
        for i in 0..LY_PHASE_ZONES {
            self.b_head[i] += other.b_head[i];
        }
    }

    fn copy_from(&mut self, other: &Self) {
        self.w_k.copy_from_slice(&other.w_k);
        self.b_acc.copy_from_slice(&other.b_acc);
        self.w_psqt.copy_from_slice(&other.w_psqt);
        self.w_s1.copy_from_slice(&other.w_s1);
        self.b_s1 = other.b_s1;
        self.w_l1.copy_from_slice(&other.w_l1);
        self.b_l1.copy_from_slice(&other.b_l1);
        self.w_l2.copy_from_slice(&other.w_l2);
        self.b_l2.copy_from_slice(&other.b_l2);
        self.w_head.copy_from_slice(&other.w_head);
        self.b_head = other.b_head;
    }

    fn ema_update(&mut self, src: &Self, decay: f32) {
        let a = 1.0 - decay;
        for (e, &v) in self.w_k.iter_mut().zip(src.w_k.iter()) {
            *e = decay * *e + a * v;
        }
        for (e, &v) in self.b_acc.iter_mut().zip(src.b_acc.iter()) {
            *e = decay * *e + a * v;
        }
        for (e, &v) in self.w_psqt.iter_mut().zip(src.w_psqt.iter()) {
            *e = decay * *e + a * v;
        }
        for (e, &v) in self.w_s1.iter_mut().zip(src.w_s1.iter()) {
            *e = decay * *e + a * v;
        }
        for i in 0..2 {
            self.b_s1[i] = decay * self.b_s1[i] + a * src.b_s1[i];
        }
        for (e, &v) in self.w_l1.iter_mut().zip(src.w_l1.iter()) {
            *e = decay * *e + a * v;
        }
        for (e, &v) in self.b_l1.iter_mut().zip(src.b_l1.iter()) {
            *e = decay * *e + a * v;
        }
        for (e, &v) in self.w_l2.iter_mut().zip(src.w_l2.iter()) {
            *e = decay * *e + a * v;
        }
        for (e, &v) in self.b_l2.iter_mut().zip(src.b_l2.iter()) {
            *e = decay * *e + a * v;
        }
        for (e, &v) in self.w_head.iter_mut().zip(src.w_head.iter()) {
            *e = decay * *e + a * v;
        }
        for i in 0..LY_PHASE_ZONES {
            self.b_head[i] = decay * self.b_head[i] + a * src.b_head[i];
        }
    }

    fn clip_grads(&mut self, bs: usize, max_norm: f32) {
        if max_norm <= 0.0 {
            return;
        }
        let inv_bs = 1.0 / bs.max(1) as f32;
        let mut sq = 0.0f64;
        for s in [
            self.w_k.as_slice(),
            self.b_acc.as_slice(),
            self.w_psqt.as_slice(),
            self.w_s1.as_slice(),
            self.b_s1.as_slice(),
            self.w_l1.as_slice(),
            self.b_l1.as_slice(),
            self.w_l2.as_slice(),
            self.b_l2.as_slice(),
            self.w_head.as_slice(),
            self.b_head.as_slice(),
        ] {
            for &v in s {
                let gv = (v * inv_bs) as f64;
                sq += gv * gv;
            }
        }
        let norm = sq.sqrt() as f32;
        if norm > max_norm && norm.is_finite() {
            let scale = max_norm / norm;
            for s in [
                self.w_k.as_mut_slice(),
                self.b_acc.as_mut_slice(),
                self.w_psqt.as_mut_slice(),
                self.w_s1.as_mut_slice(),
                self.b_s1.as_mut_slice(),
                self.w_l1.as_mut_slice(),
                self.b_l1.as_mut_slice(),
                self.w_l2.as_mut_slice(),
                self.b_l2.as_mut_slice(),
                self.w_head.as_mut_slice(),
                self.b_head.as_mut_slice(),
            ] {
                for v in s {
                    *v *= scale;
                }
            }
        }
    }

    fn zero_grads(&mut self) {
        self.w_k.fill(0.0);
        self.b_acc.fill(0.0);
        self.w_psqt.fill(0.0);
        self.w_s1.fill(0.0);
        self.b_s1 = [0.0; 2];
        self.w_l1.fill(0.0);
        self.b_l1.fill(0.0);
        self.w_l2.fill(0.0);
        self.b_l2.fill(0.0);
        self.w_head.fill(0.0);
        self.b_head = [0.0; LY_PHASE_ZONES];
    }

    /// Ekspor ke `LyModel` biner `.ly1` native dan pastikan lolos `validate` & `load_into`.
    fn export_ly1(&self) -> Vec<u8> {
        let mut m = LyModel::empty();
        // Aktifkan mode shift fixed-point (S1>>16, L1>>6, L2>>6, Head>>12).
        m.q_scaled = lingyun::core::types::types::TRUE;
        for i in 0..m.w_k.len() {
            m.w_k[i] = q_i16(self.w_k[i], Q_SCALE);
        }
        for p in 0..2 {
            for h in 0..LY_H_K {
                m.b_acc[p][h] = q_i16(self.b_acc[p * LY_H_K + h], Q_SCALE);
                // Stage-1: acc (x256) * w_s1 (x256) + b_s1 (x65536) >> 16 = cp.
                m.w_s1[p][h][0] = q_i16(self.w_s1[p * LY_H_K + h], 256.0);
            }
            m.b_s1[p][0] = q_i32(self.b_s1[p], 65_536.0);
        }
        // PSQT dikalibrasi 2.0 karena `evaluate_cascade` membagi `psqt_side / 2`.
        for kind in 0..6 {
            for s in 0..64 {
                m.w_psqt[kind][s] = q_i16(self.w_psqt[kind * 64 + s], 2.0);
            }
        }
        // L1: act (x256) * w_l1 (x64) + b_l1 (x16384) >> 6 = l1 (x256), clamp [0, 1024].
        for k in 0..LY_H_K {
            for j in 0..LY_L1 {
                m.w_l1[k][j] = q_i16(self.w_l1[k * LY_L1 + j], 64.0);
            }
        }
        for j in 0..LY_L1 {
            m.b_l1[j] = q_i32(self.b_l1[j], 16_384.0);
            // L2: l1 (x256) * w_l2 (x64) + b_l2 (x16384) >> 6 = l2 (x256).
            for o in 0..LY_L2 {
                m.w_l2[j][o] = q_i16(self.w_l2[j * LY_L2 + o], 64.0);
            }
        }
        for o in 0..LY_L2 {
            m.b_l2[o] = q_i32(self.b_l2[o], 16_384.0);
            // Head: l2 (x256) * w_head (x16) + b_head (x4096) >> 12 = cp.
            for z in 0..LY_PHASE_ZONES {
                m.w_head[o][z][0] = q_i16(self.w_head[o * LY_PHASE_ZONES + z], 16.0);
            }
        }
        for z in 0..LY_PHASE_ZONES {
            m.b_head[z][0] = q_i32(self.b_head[z], 4_096.0);
        }
        let bytes = m.serialize();
        debug_assert!(validate(&bytes));
        bytes
    }
}

#[inline]
fn q_i16(v: f32, scale: f32) -> i16 {
    (v * scale).round().clamp(i16::MIN as f32, i16::MAX as f32) as i16
}

#[inline]
fn q_i32(v: f32, scale: f32) -> i32 {
    (v * scale).round().clamp(i32::MIN as f32, i32::MAX as f32) as i32
}

struct AdamState {
    step: u64,
    m: LyWeights,
    v: LyWeights,
}

impl AdamState {
    fn new() -> Self {
        Self {
            step: 0,
            m: LyWeights::zeros(),
            v: LyWeights::zeros(),
        }
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn adam_slice(
    w: &mut [f32],
    m: &mut [f32],
    v: &mut [f32],
    g: &[f32],
    inv_bs: f32,
    lr: f32,
    bc1: f32,
    inv_bc2_sqrt: f32,
    wd: f32,
) {
    let step_lr = lr / bc1;
    for i in 0..w.len() {
        let gi = g[i] * inv_bs;
        let mi = BETA1 * m[i] + (1.0 - BETA1) * gi;
        let vi = BETA2 * v[i] + (1.0 - BETA2) * gi * gi;
        m[i] = mi;
        v[i] = vi;
        if wd > 0.0 {
            w[i] *= 1.0 - lr * wd;
        }
        w[i] -= step_lr * mi / (vi.sqrt() * inv_bc2_sqrt + EPS);
    }
}

fn apply_adam(w: &mut LyWeights, adam: &mut AdamState, g: &LyWeights, bs: usize, lr: f32) {
    adam.step += 1;
    let t = adam.step as f32;
    let bc1 = 1.0 - BETA1.powf(t);
    let inv_bc2_sqrt = 1.0 / (1.0 - BETA2.powf(t)).sqrt();
    let inv_bs = 1.0 / bs as f32;
    let wd = 1e-4;

    adam_slice(
        &mut w.w_k,
        &mut adam.m.w_k,
        &mut adam.v.w_k,
        &g.w_k,
        inv_bs,
        lr,
        bc1,
        inv_bc2_sqrt,
        wd,
    );
    adam_slice(
        &mut w.b_acc,
        &mut adam.m.b_acc,
        &mut adam.v.b_acc,
        &g.b_acc,
        inv_bs,
        lr,
        bc1,
        inv_bc2_sqrt,
        0.0,
    );
    adam_slice(
        &mut w.w_psqt,
        &mut adam.m.w_psqt,
        &mut adam.v.w_psqt,
        &g.w_psqt,
        inv_bs,
        lr * 0.5,
        bc1,
        inv_bc2_sqrt,
        0.0,
    );
    adam_slice(
        &mut w.w_s1,
        &mut adam.m.w_s1,
        &mut adam.v.w_s1,
        &g.w_s1,
        inv_bs,
        lr,
        bc1,
        inv_bc2_sqrt,
        wd,
    );
    adam_slice(
        &mut w.b_s1,
        &mut adam.m.b_s1,
        &mut adam.v.b_s1,
        &g.b_s1,
        inv_bs,
        lr,
        bc1,
        inv_bc2_sqrt,
        0.0,
    );
    adam_slice(
        &mut w.w_l1,
        &mut adam.m.w_l1,
        &mut adam.v.w_l1,
        &g.w_l1,
        inv_bs,
        lr,
        bc1,
        inv_bc2_sqrt,
        wd,
    );
    adam_slice(
        &mut w.b_l1,
        &mut adam.m.b_l1,
        &mut adam.v.b_l1,
        &g.b_l1,
        inv_bs,
        lr,
        bc1,
        inv_bc2_sqrt,
        0.0,
    );
    adam_slice(
        &mut w.w_l2,
        &mut adam.m.w_l2,
        &mut adam.v.w_l2,
        &g.w_l2,
        inv_bs,
        lr,
        bc1,
        inv_bc2_sqrt,
        wd,
    );
    adam_slice(
        &mut w.b_l2,
        &mut adam.m.b_l2,
        &mut adam.v.b_l2,
        &g.b_l2,
        inv_bs,
        lr,
        bc1,
        inv_bc2_sqrt,
        0.0,
    );
    adam_slice(
        &mut w.w_head,
        &mut adam.m.w_head,
        &mut adam.v.w_head,
        &g.w_head,
        inv_bs,
        lr,
        bc1,
        inv_bc2_sqrt,
        wd,
    );
    adam_slice(
        &mut w.b_head,
        &mut adam.m.b_head,
        &mut adam.v.b_head,
        &g.b_head,
        inv_bs,
        lr,
        bc1,
        inv_bc2_sqrt,
        0.0,
    );
}

#[inline(always)]
fn phase_blend(piece_count: usize) -> (usize, usize, f32, f32) {
    let n = piece_count.min(32);
    let z0 = (n / 8).min(LY_PHASE_ZONES - 1);
    let z1 = (z0 + 1).min(LY_PHASE_ZONES - 1);
    let w1 = (n % 8) as f32 * 0.125;
    (z0, z1, 1.0 - w1, w1)
}

/// Bobot sampel dinamis berbasis entropi biner target dan galat prediksi.
///
/// Memfokuskan kapasitas gradien pada posisi tipis/seimbang (`low-cp`) dan
/// kasus di mana prediksi model masih jauh dari label depth tinggi.
#[inline(always)]
fn dynamic_sample_weight(target_p: f32, diff_s2: f32) -> f32 {
    let t = target_p.clamp(1e-6, 1.0 - 1e-6);
    let h_norm = -(t * t.ln() + (1.0 - t) * (1.0 - t).ln()) * std::f32::consts::LOG2_E;
    let err_boost = 1.0 + diff_s2.abs();
    (0.25 + 2.25 * h_norm * h_norm * err_boost).clamp(0.25, 4.0)
}

/// Forward + backward satu posisi menggunakan **sigmoid-MSE** dengan
/// Dynamic Sample Weighting berbasis entropi/gradien (fokus posisi `low-cp`).
fn forward_backward(w: &LyWeights, g: &mut LyWeights, pos: &ParsedPos, stm_cp: i32) -> (f32, f32) {
    let n = pos.n_pieces;
    let (p_us, p_them) = if pos.stm_is_white {
        (0usize, 1usize)
    } else {
        (1usize, 0usize)
    };
    let feats = [&pos.feat_us[..n], &pos.feat_them[..n]];
    let persps = [p_us, p_them];

    // 1. Akumulator 2 perspektif [2][512].
    let mut acc = [[0.0f32; LY_H_K]; 2];
    for side in 0..2 {
        let p = persps[side];
        let b_off = p * LY_H_K;
        acc[side].copy_from_slice(&w.b_acc[b_off..b_off + LY_H_K]);
        for &fk in feats[side] {
            let row_off = (p * LY_F + fk as usize) * LY_H_K;
            for h in 0..LY_H_K {
                acc[side][h] += w.w_k[row_off + h];
            }
        }
    }

    // 2. PSQT base (centipawn).
    let mut psqt_cp = 0.0f32;
    for i in 0..n {
        psqt_cp += pos.psqt_sign[i] * w.w_psqt[pos.psqt_idx[i] as usize];
    }

    // 3. Stage-1 eval (early-exit auxiliary head).
    let mut s1_cp = w.b_s1[0] + w.b_s1[1] + psqt_cp;
    for (side, acc_side) in acc.iter().enumerate() {
        let off = side * LY_H_K;
        for (h, &av) in acc_side.iter().enumerate() {
            s1_cp += av * w.w_s1[off + h];
        }
    }

    // 4. Pairwise SCReLU (tanpa FiLM) -> `act` [512].
    let mut act = [0.0f32; LY_H_K];
    let mut a1c = [[0.0f32; HALF]; 2];
    let mut a2c = [[0.0f32; HALF]; 2];
    for side in 0..2 {
        let dst = side * HALF;
        for i in 0..HALF {
            let c1 = acc[side][i].clamp(0.0, 1.0);
            let c2 = acc[side][HALF + i].clamp(0.0, 1.0);
            a1c[side][i] = c1;
            a2c[side][i] = c2;
            act[dst + i] = c1 * c2;
        }
    }

    // 5. L1: 512 -> 64 (skala identik dengan `l1_matmul_pair_512x64`).
    let mut l1_pre = [0.0f32; LY_L1];
    l1_pre.copy_from_slice(&w.b_l1);
    for (k, &ak) in act.iter().enumerate() {
        if ak == 0.0 {
            continue;
        }
        let woff = k * LY_L1;
        for j in 0..LY_L1 {
            l1_pre[j] += ak * w.w_l1[woff + j];
        }
    }
    let mut l1 = [0.0f32; LY_L1];
    let max_l1 = L1_MAX_F / Q_SCALE;
    for j in 0..LY_L1 {
        l1[j] = l1_pre[j].clamp(0.0, max_l1);
    }

    // 6. L2: 64 -> 32.
    let mut l2_pre = [0.0f32; LY_L2];
    l2_pre.copy_from_slice(&w.b_l2);
    for (j, &lv) in l1.iter().enumerate() {
        if lv == 0.0 {
            continue;
        }
        let woff = j * LY_L2;
        for o in 0..LY_L2 {
            l2_pre[o] += lv * w.w_l2[woff + o];
        }
    }
    let mut l2 = [0.0f32; LY_L2];
    for o in 0..LY_L2 {
        l2[o] = l2_pre[o].max(0.0);
    }

    // 7. Triple-Head eval dengan blend 4 zona fase.
    let (z0, z1, fw0, fw1) = phase_blend(n);
    let mut eval_y = fw0 * w.b_head[z0] + fw1 * w.b_head[z1];
    for (o, &lv) in l2.iter().enumerate() {
        if lv == 0.0 {
            continue;
        }
        let woff = o * LY_PHASE_ZONES;
        eval_y += lv * (fw0 * w.w_head[woff + z0] + fw1 * w.w_head[woff + z1]);
    }
    let eval_s2_cp = eval_y + psqt_cp;

    // 8. Loss dalam ruang probabilitas menang sigmoid (lebih stabil untuk skor ekstrem).
    let target_p = 1.0 / (1.0 + (-(stm_cp as f32) / CP_NORM).exp());
    let pred_s2_p = 1.0 / (1.0 + (-eval_s2_cp / CP_NORM).exp());
    let pred_s1_p = 1.0 / (1.0 + (-s1_cp / CP_NORM).exp());

    let diff_s2 = pred_s2_p - target_p;
    let diff_s1 = pred_s1_p - target_p;
    let loss_s2 = diff_s2 * diff_s2;
    let loss_s1 = diff_s1 * diff_s1;

    // Dynamic Sample Weighting berbasis entropi posisi & galat prediksi (low-cp focus).
    let sample_w = dynamic_sample_weight(target_p, diff_s2);

    // Gradien terhadap logit centipawn: d(w * MSE)/d(cp) = w * 2 * (p - t) * p * (1 - p) / CP_NORM.
    let d_s2_cp = sample_w * 2.0 * diff_s2 * pred_s2_p * (1.0 - pred_s2_p) / CP_NORM;
    let d_s1_cp = sample_w * 0.25 * 2.0 * diff_s1 * pred_s1_p * (1.0 - pred_s1_p) / CP_NORM;

    // Backward PSQT (menerima gradien dari S2 dan S1).
    let d_psqt = d_s2_cp + d_s1_cp;
    for i in 0..n {
        g.w_psqt[pos.psqt_idx[i] as usize] += d_psqt * pos.psqt_sign[i];
    }

    // Backward Stage-1 head.
    g.b_s1[0] += d_s1_cp;
    g.b_s1[1] += d_s1_cp;
    let mut d_acc = [[0.0f32; LY_H_K]; 2];
    for side in 0..2 {
        let off = side * LY_H_K;
        for h in 0..LY_H_K {
            g.w_s1[off + h] += d_s1_cp * acc[side][h];
            d_acc[side][h] += d_s1_cp * w.w_s1[off + h];
        }
    }

    // Backward Head.
    g.b_head[z0] += d_s2_cp * fw0;
    g.b_head[z1] += d_s2_cp * fw1;
    let mut d_l2 = [0.0f32; LY_L2];
    for (o, &lv) in l2.iter().enumerate() {
        let woff = o * LY_PHASE_ZONES;
        if lv > 0.0 {
            g.w_head[woff + z0] += d_s2_cp * lv * fw0;
            g.w_head[woff + z1] += d_s2_cp * lv * fw1;
            d_l2[o] = d_s2_cp * (fw0 * w.w_head[woff + z0] + fw1 * w.w_head[woff + z1]);
        }
    }

    // Backward L2 -> L1.
    let mut d_l1 = [0.0f32; LY_L1];
    for (o, &dl) in d_l2.iter().enumerate() {
        if dl == 0.0 {
            continue;
        }
        g.b_l2[o] += dl;
    }
    for (j, &lv) in l1.iter().enumerate() {
        let woff = j * LY_L2;
        let mut s = 0.0f32;
        for (o, &dl) in d_l2.iter().enumerate() {
            if dl == 0.0 {
                continue;
            }
            if lv > 0.0 {
                g.w_l2[woff + o] += dl * lv;
            }
            s += dl * w.w_l2[woff + o];
        }
        if l1_pre[j] > 0.0 && l1_pre[j] < max_l1 {
            d_l1[j] = s;
        }
    }

    // Backward L1 -> Pairwise SCReLU -> Acc.
    for (j, &dl) in d_l1.iter().enumerate() {
        if dl != 0.0 {
            g.b_l1[j] += dl;
        }
    }
    let mut d_act = [0.0f32; LY_H_K];
    for (k, &ak) in act.iter().enumerate() {
        let woff = k * LY_L1;
        let mut s = 0.0f32;
        for (j, &dl) in d_l1.iter().enumerate() {
            if dl == 0.0 {
                continue;
            }
            if ak > 0.0 {
                g.w_l1[woff + j] += dl * ak;
            }
            s += dl * w.w_l1[woff + j];
        }
        d_act[k] = s;
    }

    for side in 0..2 {
        let src = side * HALF;
        for i in 0..HALF {
            let da = d_act[src + i];
            if da == 0.0 {
                continue;
            }
            if acc[side][i] > 0.0 && acc[side][i] < 1.0 {
                d_acc[side][i] += da * a2c[side][i];
            }
            if acc[side][HALF + i] > 0.0 && acc[side][HALF + i] < 1.0 {
                d_acc[side][HALF + i] += da * a1c[side][i];
            }
        }
    }

    // Backward Akumulator -> w_k & b_acc.
    for side in 0..2 {
        let p = persps[side];
        let b_off = p * LY_H_K;
        for h in 0..LY_H_K {
            g.b_acc[b_off + h] += d_acc[side][h];
        }
        for &fk in feats[side] {
            let row_off = (p * LY_F + fk as usize) * LY_H_K;
            for h in 0..LY_H_K {
                g.w_k[row_off + h] += d_acc[side][h];
            }
        }
    }

    (loss_s2, loss_s1)
}

fn write_f32_slice(w: &mut BufWriter<File>, s: &[f32]) -> io::Result<()> {
    for &v in s {
        w.write_all(&v.to_le_bytes())?;
    }
    Ok(())
}

fn read_f32_slice(r: &mut BufReader<File>, s: &mut [f32]) -> io::Result<()> {
    let mut b = [0u8; 4];
    for v in s.iter_mut() {
        r.read_exact(&mut b)?;
        *v = f32::from_le_bytes(b);
    }
    Ok(())
}

fn save_weights(w: &mut BufWriter<File>, wt: &LyWeights) -> io::Result<()> {
    write_f32_slice(w, &wt.w_k)?;
    write_f32_slice(w, &wt.b_acc)?;
    write_f32_slice(w, &wt.w_psqt)?;
    write_f32_slice(w, &wt.w_s1)?;
    write_f32_slice(w, &wt.b_s1)?;
    write_f32_slice(w, &wt.w_l1)?;
    write_f32_slice(w, &wt.b_l1)?;
    write_f32_slice(w, &wt.w_l2)?;
    write_f32_slice(w, &wt.b_l2)?;
    write_f32_slice(w, &wt.w_head)?;
    write_f32_slice(w, &wt.b_head)?;
    Ok(())
}

fn load_weights(r: &mut BufReader<File>, wt: &mut LyWeights) -> io::Result<()> {
    read_f32_slice(r, &mut wt.w_k)?;
    read_f32_slice(r, &mut wt.b_acc)?;
    read_f32_slice(r, &mut wt.w_psqt)?;
    read_f32_slice(r, &mut wt.w_s1)?;
    read_f32_slice(r, &mut wt.b_s1)?;
    read_f32_slice(r, &mut wt.w_l1)?;
    read_f32_slice(r, &mut wt.b_l1)?;
    read_f32_slice(r, &mut wt.w_l2)?;
    read_f32_slice(r, &mut wt.b_l2)?;
    read_f32_slice(r, &mut wt.w_head)?;
    read_f32_slice(r, &mut wt.b_head)?;
    Ok(())
}

fn save_checkpoint(out_dir: &Path, wt: &LyWeights, adam: &AdamState) -> io::Result<()> {
    let path = out_dir.join("ly1_ckpt.bin");
    let tmp = path.with_extension("tmp");
    {
        let mut w = BufWriter::new(File::create(&tmp)?);
        w.write_all(CKPT_MAGIC)?;
        w.write_all(&adam.step.to_le_bytes())?;
        save_weights(&mut w, wt)?;
        save_weights(&mut w, &adam.m)?;
        save_weights(&mut w, &adam.v)?;
        w.flush()?;
    }
    fs::rename(&tmp, &path)?;
    Ok(())
}

fn load_checkpoint(out_dir: &Path, wt: &mut LyWeights, adam: &mut AdamState) -> io::Result<bool> {
    let path = out_dir.join("ly1_ckpt.bin");
    if !path.exists() {
        return Ok(false);
    }
    let mut r = BufReader::new(File::open(&path)?);
    let mut magic = [0u8; 8];
    r.read_exact(&mut magic)?;
    if &magic != CKPT_MAGIC {
        return Ok(false);
    }
    let mut sb = [0u8; 8];
    r.read_exact(&mut sb)?;
    adam.step = u64::from_le_bytes(sb);
    load_weights(&mut r, wt)?;
    load_weights(&mut r, &mut adam.m)?;
    load_weights(&mut r, &mut adam.v)?;
    Ok(true)
}

fn main() -> io::Result<()> {
    let args: Vec<String> = env::args().collect();
    let mut out_dir = String::from("ly1_run");
    let mut lr: f32 = 0.001;
    let mut batch_size: usize = 256;
    let mut time_budget_secs: u64 = 420;
    let mut max_positions: u64 = 0;
    let mut seed: u64 = 0x51a7_c0de_1234_5678;
    let mut threads: usize = 2;
    let mut save_every: u64 = 0;
    let mut lr_min: f32 = 0.0;
    let mut grad_clip: f32 = 0.0;
    let mut ema_decay: f32 = 0.0;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--out-dir" if i + 1 < args.len() => {
                out_dir = args[i + 1].clone();
                i += 2;
            }
            "--lr" if i + 1 < args.len() => {
                lr = args[i + 1].parse().unwrap_or(lr);
                i += 2;
            }
            "--batch-size" if i + 1 < args.len() => {
                batch_size = args[i + 1].parse().unwrap_or(batch_size);
                i += 2;
            }
            "--time-budget-secs" if i + 1 < args.len() => {
                time_budget_secs = args[i + 1].parse().unwrap_or(time_budget_secs);
                i += 2;
            }
            "--max-positions" if i + 1 < args.len() => {
                max_positions = args[i + 1].parse().unwrap_or(max_positions);
                i += 2;
            }
            "--seed" if i + 1 < args.len() => {
                seed = args[i + 1].parse().unwrap_or(seed);
                i += 2;
            }
            "--threads" if i + 1 < args.len() => {
                threads = args[i + 1].parse().unwrap_or(threads).max(1);
                i += 2;
            }
            "--save-every" if i + 1 < args.len() => {
                save_every = args[i + 1].parse().unwrap_or(save_every);
                i += 2;
            }
            "--lr-min" if i + 1 < args.len() => {
                lr_min = args[i + 1].parse().unwrap_or(lr_min);
                i += 2;
            }
            "--grad-clip" if i + 1 < args.len() => {
                grad_clip = args[i + 1].parse().unwrap_or(grad_clip);
                i += 2;
            }
            "--ema-decay" if i + 1 < args.len() => {
                ema_decay = args[i + 1].parse().unwrap_or(ema_decay);
                i += 2;
            }
            _ => i += 1,
        }
    }

    let out_path = Path::new(&out_dir);
    fs::create_dir_all(out_path)?;

    let mut wt = LyWeights::new(seed);
    let mut adam = AdamState::new();
    let resumed = load_checkpoint(out_path, &mut wt, &mut adam)?;
    let mut ema_wt = if ema_decay > 0.0 {
        let mut e = LyWeights::zeros();
        e.copy_from(&wt);
        Some(e)
    } else {
        None
    };
    eprintln!(
        "[train_ly1] init out_dir={} resumed={} step={} lr={} lr_min={} grad_clip={} ema={} batch={} budget={}s",
        out_dir, resumed, adam.step, lr, lr_min, grad_clip, ema_decay, batch_size, time_budget_secs
    );

    let mut grads = LyWeights::zeros();
    let mut worker_grads: Vec<LyWeights> = (0..threads.saturating_sub(1))
        .map(|_| LyWeights::zeros())
        .collect();
    let mut batch_buf: Vec<(ParsedPos, i32)> = Vec::with_capacity(batch_size);
    let t0 = Instant::now();
    let budget = Duration::from_secs(time_budget_secs);
    let mut line = String::with_capacity(192);
    let stdin = io::stdin();
    let mut reader = BufReader::with_capacity(1024 * 1024, stdin.lock());

    let mut seen: u64 = 0;
    let mut last_log_seen: u64 = 0;
    let mut last_save_seen: u64 = 0;
    let mut sum_s2: f64 = 0.0;
    let mut sum_s1: f64 = 0.0;
    let mut win_n: u64 = 0;

    let flush_batch = |wt: &mut LyWeights,
                       ema_wt: &mut Option<LyWeights>,
                       adam: &mut AdamState,
                       grads: &mut LyWeights,
                       worker_grads: &mut [LyWeights],
                       batch: &mut Vec<(ParsedPos, i32)>,
                       cur_lr: f32|
     -> (f64, f64, u64) {
        let bs = batch.len();
        if bs == 0 {
            return (0.0, 0.0, 0);
        }
        grads.zero_grads();
        let (ls2_tot, ls1_tot) = if threads > 1 && bs >= threads * 4 {
            let chunk_size = bs.div_ceil(threads);
            let mut s2_parts = vec![0.0f64; threads];
            let mut s1_parts = vec![0.0f64; threads];
            let (s2_main, s2_rest) = s2_parts.split_first_mut().expect("threads > 0");
            let (s1_main, s1_rest) = s1_parts.split_first_mut().expect("threads > 0");
            let mut chunks = batch.chunks(chunk_size);
            let main_chunk = chunks.next().unwrap_or(&[]);
            std::thread::scope(|s| {
                let mut handles = Vec::with_capacity(worker_grads.len());
                for ((wg, chunk), (s2p, s1p)) in worker_grads
                    .iter_mut()
                    .zip(chunks)
                    .zip(s2_rest.iter_mut().zip(s1_rest.iter_mut()))
                {
                    let wt_ref: &LyWeights = wt;
                    handles.push(s.spawn(move || {
                        wg.zero_grads();
                        let mut ls2 = 0.0f64;
                        let mut ls1 = 0.0f64;
                        for (pos, cp) in chunk {
                            let (a, b) = forward_backward(wt_ref, wg, pos, *cp);
                            ls2 += a as f64;
                            ls1 += b as f64;
                        }
                        *s2p = ls2;
                        *s1p = ls1;
                    }));
                }
                let mut ls2 = 0.0f64;
                let mut ls1 = 0.0f64;
                for (pos, cp) in main_chunk {
                    let (a, b) = forward_backward(wt, grads, pos, *cp);
                    ls2 += a as f64;
                    ls1 += b as f64;
                }
                *s2_main = ls2;
                *s1_main = ls1;
                for h in handles {
                    let _ = h.join();
                }
            });
            for wg in worker_grads.iter() {
                grads.merge_from(wg);
            }
            (
                s2_parts.into_iter().sum::<f64>(),
                s1_parts.into_iter().sum::<f64>(),
            )
        } else {
            let mut ls2 = 0.0f64;
            let mut ls1 = 0.0f64;
            for (pos, cp) in batch.iter() {
                let (a, b) = forward_backward(wt, grads, pos, *cp);
                ls2 += a as f64;
                ls1 += b as f64;
            }
            (ls2, ls1)
        };
        grads.clip_grads(bs, grad_clip);
        apply_adam(wt, adam, grads, bs, cur_lr);
        if let Some(ema) = ema_wt.as_mut() {
            ema.ema_update(wt, ema_decay);
        }
        batch.clear();
        (ls2_tot, ls1_tot, bs as u64)
    };

    while reader.read_line(&mut line)? > 0 {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            line.clear();
            continue;
        }
        let mut fields = trimmed.split('\t');
        let (Some(fen), Some(cp_s)) = (fields.next(), fields.next()) else {
            line.clear();
            continue;
        };
        let Ok(stm_cp) = cp_s.parse::<i32>() else {
            line.clear();
            continue;
        };
        let Some(pos) = parse_fen_ly1(fen) else {
            line.clear();
            continue;
        };
        line.clear();
        batch_buf.push((pos, stm_cp));
        if batch_buf.len() >= batch_size {
            let cur_lr = if lr_min > 0.0 && max_positions > 0 {
                let prog = (seen as f32 / max_positions as f32).clamp(0.0, 1.0);
                let cos = 0.5 * (1.0 + (std::f32::consts::PI * prog).cos());
                lr_min + (lr - lr_min) * cos
            } else {
                lr
            };
            let (ls2, ls1, n_b) = flush_batch(
                &mut wt,
                &mut ema_wt,
                &mut adam,
                &mut grads,
                &mut worker_grads,
                &mut batch_buf,
                cur_lr,
            );
            sum_s2 += ls2;
            sum_s1 += ls1;
            seen += n_b;
            win_n += n_b;

            if seen - last_log_seen >= 200_000 {
                let elapsed = t0.elapsed().as_secs_f64().max(1e-6);
                eprintln!(
                    "[train_ly1] seen={} step={} rate={:.0} pos/s s2_mse={:.5} s1_mse={:.5} elapsed={:.1}s",
                    seen,
                    adam.step,
                    seen as f64 / elapsed,
                    sum_s2 / win_n.max(1) as f64,
                    sum_s1 / win_n.max(1) as f64,
                    elapsed
                );
                sum_s2 = 0.0;
                sum_s1 = 0.0;
                win_n = 0;
                last_log_seen = seen;
            }
            if save_every > 0 && seen - last_save_seen >= save_every {
                let model_bytes = wt.export_ly1();
                let model_path = out_path.join("model.ly1");
                let tmp = model_path.with_extension("tmp");
                fs::write(&tmp, &model_bytes)?;
                fs::rename(&tmp, &model_path)?;
                if let Some(ema) = ema_wt.as_ref() {
                    let ema_bytes = ema.export_ly1();
                    let ema_path = out_path.join("model_ema.ly1");
                    let ema_tmp = ema_path.with_extension("tmp");
                    fs::write(&ema_tmp, &ema_bytes)?;
                    fs::rename(&ema_tmp, &ema_path)?;
                    eprintln!(
                        "[train_ly1] exported model_ema.ly1 ({} bytes)",
                        ema_bytes.len()
                    );
                }
                save_checkpoint(out_path, &wt, &adam)?;
                last_save_seen = seen;
                eprintln!(
                    "[train_ly1] checkpoint saved seen={} step={}",
                    seen, adam.step
                );
            }
            if (max_positions > 0 && seen >= max_positions)
                || (time_budget_secs > 0 && t0.elapsed() >= budget)
            {
                break;
            }
        }
    }

    if !batch_buf.is_empty() {
        let cur_lr = if lr_min > 0.0 && max_positions > 0 {
            lr_min
        } else {
            lr
        };
        let (ls2, ls1, n_b) = flush_batch(
            &mut wt,
            &mut ema_wt,
            &mut adam,
            &mut grads,
            &mut worker_grads,
            &mut batch_buf,
            cur_lr,
        );
        sum_s2 += ls2;
        sum_s1 += ls1;
        seen += n_b;
        win_n += n_b;
        let _ = (sum_s2, sum_s1, win_n);
    }

    let model_bytes = wt.export_ly1();
    let model_path = out_path.join("model.ly1");
    let tmp = model_path.with_extension("tmp");
    fs::write(&tmp, &model_bytes)?;
    fs::rename(&tmp, &model_path)?;

    // Verifikasi langsung menggunakan decoder engine `load_into`.
    let mut check_model = LyModel::empty();
    let ok = load_into(&model_bytes, &mut check_model);
    assert!(
        ok && check_model.loaded,
        "exported model.ly1 must load cleanly"
    );

    save_checkpoint(out_path, &wt, &adam)?;
    let elapsed = t0.elapsed().as_secs_f64().max(1e-6);
    eprintln!(
        "[train_ly1] DONE seen={} step={} rate={:.0} pos/s bytes={} elapsed={:.1}s",
        seen,
        adam.step,
        seen as f64 / elapsed,
        model_bytes.len(),
        elapsed
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_export_and_reload_ly1_roundtrip() {
        let wt = LyWeights::new(42);
        let bytes = wt.export_ly1();
        assert!(validate(&bytes));
        let mut model = LyModel::empty();
        assert!(load_into(&bytes, &mut model));
        assert!(model.loaded);
    }

    #[test]
    fn test_parse_startpos_and_train_step() {
        let fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
        let pos = parse_fen_ly1(fen).expect("valid startpos");
        assert_eq!(pos.n_pieces, 32);
        assert!(pos.stm_is_white);

        let mut wt = LyWeights::new(7);
        let mut g = LyWeights::zeros();
        let mut adam = AdamState::new();
        let (l0, _) = forward_backward(&wt, &mut g, &pos, 25);
        apply_adam(&mut wt, &mut adam, &g, 1, 0.01);
        assert!(l0.is_finite());
    }

    #[test]
    fn test_qscaled_parity_with_engine() {
        use lingyun::core::position::board::position::Position;
        use lingyun::nn::accum::FinnyTable;
        use lingyun::nn::eval::evaluate_cascade;

        let fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
        let pos_f = parse_fen_ly1(fen).expect("valid startpos");
        let wt = LyWeights::new(123);

        // Hitung forward f32 identik dengan forward_backward (tanpa update bobot).
        let n = pos_f.n_pieces;
        let feats = [&pos_f.feat_us[..n], &pos_f.feat_them[..n]];
        let persps = [0usize, 1usize];
        let mut acc = [[0.0f32; LY_H_K]; 2];
        for side in 0..2 {
            let p = persps[side];
            let b_off = p * LY_H_K;
            acc[side].copy_from_slice(&wt.b_acc[b_off..b_off + LY_H_K]);
            for &fk in feats[side] {
                let row_off = (p * LY_F + fk as usize) * LY_H_K;
                for h in 0..LY_H_K {
                    acc[side][h] += wt.w_k[row_off + h];
                }
            }
        }
        let mut psqt_cp = 0.0f32;
        for i in 0..n {
            psqt_cp += pos_f.psqt_sign[i] * wt.w_psqt[pos_f.psqt_idx[i] as usize];
        }
        let mut act = [0.0f32; LY_H_K];
        for (side, acc_side) in acc.iter().enumerate() {
            let dst = side * HALF;
            for i in 0..HALF {
                act[dst + i] = acc_side[i].clamp(0.0, 1.0) * acc_side[HALF + i].clamp(0.0, 1.0);
            }
        }
        let mut l1 = [0.0f32; LY_L1];
        for j in 0..LY_L1 {
            let mut s = wt.b_l1[j];
            for (k, &ak) in act.iter().enumerate() {
                s += ak * wt.w_l1[k * LY_L1 + j];
            }
            l1[j] = s.clamp(0.0, L1_MAX_F / Q_SCALE);
        }
        let mut l2 = [0.0f32; LY_L2];
        for o in 0..LY_L2 {
            let mut s = wt.b_l2[o];
            for (j, &lv) in l1.iter().enumerate() {
                s += lv * wt.w_l2[j * LY_L2 + o];
            }
            l2[o] = s.max(0.0);
        }
        let (z0, z1, fw0, fw1) = phase_blend(n);
        let mut eval_y = fw0 * wt.b_head[z0] + fw1 * wt.b_head[z1];
        for (o, &lv) in l2.iter().enumerate() {
            let woff = o * LY_PHASE_ZONES;
            eval_y += lv * (fw0 * wt.w_head[woff + z0] + fw1 * wt.w_head[woff + z1]);
        }
        let expected_s2 = eval_y + psqt_cp;

        let bytes = wt.export_ly1();
        let mut model = LyModel::empty();
        assert!(load_into(&bytes, &mut model));
        assert_eq!(model.q_scaled, lingyun::core::types::types::TRUE);

        let mut board = Position::new();
        assert!(lingyun::core::position::fen::parse(
            &mut board,
            fen.as_bytes()
        ));
        let mut finny = FinnyTable::new();
        // Paksa Stage-2 dengan jendela alpha/beta sangat ketat di sekitar eval.
        let out = evaluate_cascade(&model, &mut finny, &board, -10, 10, 1000, 0);
        let diff = (out.eval as f32 - expected_s2).abs();
        eprintln!(
            "[parity] engine={} f32={:.2} diff={:.2} early_exit={}",
            out.eval, expected_s2, diff, out.early_exit
        );
        assert!(
            diff < 25.0,
            "q_scaled parity mismatch: engine={} f32={:.2} diff={:.2}",
            out.eval,
            expected_s2,
            diff
        );
    }

    #[test]
    fn test_dynamic_sample_weight_prioritizes_low_cp() {
        let p0 = 0.5f32; // 0 cp
        let p200 = 1.0 / (1.0 + (-200.0f32 / CP_NORM).exp());
        let p1500 = 1.0 / (1.0 + (-1500.0f32 / CP_NORM).exp());
        let w0 = dynamic_sample_weight(p0, 0.1);
        let w200 = dynamic_sample_weight(p200, 0.1);
        let w1500 = dynamic_sample_weight(p1500, 0.1);
        let w0_hard = dynamic_sample_weight(p0, 0.4);
        assert!(w0 > w200 && w200 > w1500);
        assert!(w0_hard > w0);
        assert!((0.25..=4.0).contains(&w1500));
        assert!((0.25..=4.0).contains(&w0_hard));
    }
}
