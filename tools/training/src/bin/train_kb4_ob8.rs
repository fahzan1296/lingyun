//! Trainer multi-thread untuk **LY-Net v1 (KB4-SCReLU-OB8 Preview, `LY_FLAG_SCRELU_OB8 | LY_FLAG_KB4 = 12`)**.
//!
//! Arsitektur King-Bucketed Bullet-style 8 Output Phase Buckets:
//! `(4 King Buckets x 768 -> 512) x 2 -> SCReLU(clamp(x, 0, 1)^2) -> 8 Phase Output Buckets + PeSTO PSQT`.
//! Mengekspor langsung ke kontainer `.ly1` v1 (`6.437.320` byte = 6,14 MiB, `LY_VERSION = 1` dibekukan)
//! dengan flag `LY_FLAG_SCRELU_OB8 | LY_FLAG_KB4 = 12`.
//! Mendukung 100% bit-exact warm-start dari `model_swa_st1.ly1` (OB8-SCReLU 1-bucket),
//! 2-thread deterministic batching, Cosine Annealing LR, L2 grad clipping, dan EMA/SWA (`model_swa.ly1`).

use std::env;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Read, Write};
use std::path::Path;
use std::time::Instant;

use lingyun::core::position::board::position::Position;
use lingyun::core::position::board::square as sq;
use lingyun::core::position::fen;
use lingyun::nn::model::{LY_F, LY_H_K, LY_KB4, LyModel, load_into, validate};

const KB: usize = LY_KB4;
const OB: usize = 8;
const WK_ROWS: usize = KB * 2 * LY_F;
const Q_SCALE: f32 = 256.0;
const CKPT_MAGIC: &[u8; 8] = b"LY1KB401";
const BETA1: f32 = 0.9;
const BETA2: f32 = 0.999;
const EPS: f32 = 1e-8;

#[inline(always)]
fn rel_sq(mirror: usize, ks: usize, s: usize) -> usize {
    let (mut f, mut kf) = (s & 7, ks & 7);
    if mirror != 0 {
        f = 7 - f;
        kf = 7 - kf;
    }
    ((((s >> 3) + 8 - (ks >> 3)) & 7) << 3) | ((f + 8 - kf) & 7)
}

#[inline(always)]
fn phase_bucket(piece_count: usize) -> usize {
    (piece_count.saturating_sub(2) / 4).min(OB - 1)
}

#[derive(Clone)]
struct Weights {
    w_k: Vec<f32>,    // [KB * 2 * LY_F * LY_H_K]
    b_acc: Vec<f32>,  // [2 * LY_H_K]
    w_psqt: Vec<f32>, // [6 * 64] (centipawn)
    w_out: Vec<f32>,  // [OB * 2 * LY_H_K]
    b_out: [f32; OB * 2],
}

impl Weights {
    fn empty() -> Self {
        Self {
            w_k: vec![0.0f32; WK_ROWS * LY_H_K],
            b_acc: vec![0.0f32; 2 * LY_H_K],
            w_psqt: vec![0.0f32; 6 * 64],
            w_out: vec![0.0f32; OB * 2 * LY_H_K],
            b_out: [0.0; OB * 2],
        }
    }

    /// Warm-start 100% bit-exact dari model `.ly1` OB8-SCReLU (`model_swa_st1.ly1`) ke KB4-OB8.
    fn from_ob8_ly1(path: &Path) -> Self {
        let bytes = fs::read(path).expect("read init ly1");
        let mut m = Box::new(LyModel::empty());
        assert!(load_into(&bytes, &mut m), "failed to load init ly1");
        let mut w = Self::empty();
        let bucket_stride = 2 * LY_F * LY_H_K;
        if m.kb4 {
            for (dst, &src) in w.w_k.iter_mut().zip(m.w_k.iter()) {
                *dst = src as f32 / Q_SCALE;
            }
        } else {
            for kb in 0..KB {
                let dst_slice = &mut w.w_k[kb * bucket_stride..(kb + 1) * bucket_stride];
                for (dst, &src) in dst_slice.iter_mut().zip(m.w_k[..bucket_stride].iter()) {
                    *dst = src as f32 / Q_SCALE;
                }
            }
        }
        for p in 0..2 {
            for h in 0..LY_H_K {
                w.b_acc[p * LY_H_K + h] = m.b_acc[p][h] as f32 / Q_SCALE;
            }
        }
        for kind in 0..6 {
            for s in 0..64 {
                w.w_psqt[kind * 64 + s] = m.w_psqt[kind][s] as f32 / 2.0;
            }
        }
        for b in 0..OB {
            for p in 0..2 {
                let col = b * 2 + p;
                let base = col * LY_H_K;
                for h in 0..LY_H_K {
                    w.w_out[base + h] = m.w_l1[h][col] as f32 / 256.0;
                }
                w.b_out[col] = m.b_l1[col] as f32 / 32_768.0;
            }
        }
        w
    }

    fn num_params(&self) -> usize {
        self.w_k.len() + self.b_acc.len() + self.w_psqt.len() + self.w_out.len() + self.b_out.len()
    }

    fn ema_update(&mut self, src: &Self, decay: f32) {
        let one_m = 1.0 - decay;
        let blend = |dst: &mut [f32], s: &[f32]| {
            for (d, &v) in dst.iter_mut().zip(s.iter()) {
                *d = decay * *d + one_m * v;
            }
        };
        blend(&mut self.w_k, &src.w_k);
        blend(&mut self.b_acc, &src.b_acc);
        blend(&mut self.w_psqt, &src.w_psqt);
        blend(&mut self.w_out, &src.w_out);
        blend(&mut self.b_out, &src.b_out);
    }

    fn export_ly1(&self) -> Vec<u8> {
        let mut m = LyModel::empty();
        m.q_scaled = true;
        m.screlu_ob8 = true;
        m.kb4 = true;
        m.w_k.resize(WK_ROWS * LY_H_K, 0);
        for i in 0..m.w_k.len() {
            m.w_k[i] = q_i16(self.w_k[i], Q_SCALE);
        }
        for p in 0..2 {
            for h in 0..LY_H_K {
                m.b_acc[p][h] = q_i16(self.b_acc[p * LY_H_K + h], Q_SCALE);
            }
        }
        for kind in 0..6 {
            for s in 0..64 {
                m.w_psqt[kind][s] = q_i16(self.w_psqt[kind * 64 + s], 2.0);
            }
        }
        for b in 0..OB {
            for p in 0..2 {
                let col = b * 2 + p;
                let base = col * LY_H_K;
                for h in 0..LY_H_K {
                    m.w_l1[h][col] = q_i16(self.w_out[base + h], 256.0);
                }
                m.b_l1[col] = q_i32(self.b_out[col], 32_768.0);
            }
        }
        let bytes = m.serialize();
        assert!(validate(&bytes), "LY1 KB4-OB8 export failed validate()");
        bytes
    }

    fn save_ckpt(&self, ema: &Self, path: &Path, step: u64, adam: &Adam) -> std::io::Result<()> {
        let mut f = File::create(path)?;
        f.write_all(CKPT_MAGIC)?;
        f.write_all(&step.to_le_bytes())?;
        for slice in [
            &self.w_k[..],
            &self.b_acc[..],
            &self.w_psqt[..],
            &self.w_out[..],
            &self.b_out[..],
            &ema.w_k[..],
            &ema.b_acc[..],
            &ema.w_psqt[..],
            &ema.w_out[..],
            &ema.b_out[..],
            &adam.m[..],
            &adam.v[..],
        ] {
            let bytes = unsafe {
                std::slice::from_raw_parts(
                    slice.as_ptr() as *const u8,
                    std::mem::size_of_val(slice),
                )
            };
            f.write_all(bytes)?;
        }
        Ok(())
    }

    fn load_ckpt(path: &Path) -> std::io::Result<(Self, Self, u64, Adam)> {
        let mut f = File::open(path)?;
        let mut magic = [0u8; 8];
        f.read_exact(&mut magic)?;
        assert_eq!(&magic, CKPT_MAGIC, "checkpoint magic mismatch");
        let mut sb = [0u8; 8];
        f.read_exact(&mut sb)?;
        let step = u64::from_le_bytes(sb);
        let mut w = Self::empty();
        let mut ema = Self::empty();
        let mut adam = Adam::new(w.num_params());
        fn read_f32s(f: &mut File, dst: &mut [f32]) -> std::io::Result<()> {
            let bytes = unsafe {
                std::slice::from_raw_parts_mut(
                    dst.as_mut_ptr() as *mut u8,
                    std::mem::size_of_val(dst),
                )
            };
            f.read_exact(bytes)
        }
        read_f32s(&mut f, &mut w.w_k)?;
        read_f32s(&mut f, &mut w.b_acc)?;
        read_f32s(&mut f, &mut w.w_psqt)?;
        read_f32s(&mut f, &mut w.w_out)?;
        read_f32s(&mut f, &mut w.b_out)?;
        read_f32s(&mut f, &mut ema.w_k)?;
        read_f32s(&mut f, &mut ema.b_acc)?;
        read_f32s(&mut f, &mut ema.w_psqt)?;
        read_f32s(&mut f, &mut ema.w_out)?;
        read_f32s(&mut f, &mut ema.b_out)?;
        read_f32s(&mut f, &mut adam.m)?;
        read_f32s(&mut f, &mut adam.v)?;
        Ok((w, ema, step, adam))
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

struct Adam {
    m: Vec<f32>,
    v: Vec<f32>,
}

impl Adam {
    fn new(n: usize) -> Self {
        Self {
            m: vec![0.0; n],
            v: vec![0.0; n],
        }
    }
}

struct Sample {
    feats_us: Vec<u16>,
    feats_them: Vec<u16>,
    p_us: usize,
    p_them: usize,
    kb_us: usize,
    kb_them: usize,
    bucket: usize,
    psqt_idx: Vec<(u16, f32)>,
    stm_cp: i32,
}

fn parse_sample(line: &str) -> Option<Sample> {
    let mut it = line.split('\t');
    let fen_s = it.next()?;
    let cp_s = it.next()?;
    let stm_cp: i32 = cp_s.parse().ok()?;
    let mut pos = Position::new();
    if !fen::parse(&mut pos, fen_s.as_bytes()) || pos.in_check() {
        return None;
    }
    let us = pos.turn;
    let them = us ^ 1;
    let ks_us = pos.king_square(us);
    let ks_them = pos.king_square(them);
    if ks_us == sq::SQ_NONE || ks_them == sq::SQ_NONE {
        return None;
    }
    let bucket = phase_bucket(pos.occupied.count_ones() as usize);
    let (p_us, p_them) = (us as usize, them as usize);
    let kb_us = LyModel::king_bucket(p_us, ks_us as usize);
    let kb_them = LyModel::king_bucket(p_them, ks_them as usize);
    let m_us = if sq::file_of(ks_us) > 3 { 1 } else { 0 };
    let m_them = if sq::file_of(ks_them) > 3 { 1 } else { 0 };
    let mut feats_us = Vec::with_capacity(32);
    let mut feats_them = Vec::with_capacity(32);
    let mut psqt_idx = Vec::with_capacity(32);

    for (pidx, &bb_init) in pos.by_piece.iter().enumerate().take(sq::PIECE_COUNT) {
        let mut bb = bb_init;
        let kind = pidx % 6;
        let color = pidx / 6;
        let sign = if color == p_us { 1.0f32 } else { -1.0f32 };
        while bb != 0 {
            let s = bb.trailing_zeros() as usize;
            bb &= bb - 1;
            feats_us.push(((pidx << 6) | rel_sq(m_us, ks_us as usize, s)) as u16);
            feats_them.push(((pidx << 6) | rel_sq(m_them, ks_them as usize, s)) as u16);
            let sq_o = if color == 0 { s } else { s ^ 56 };
            psqt_idx.push(((kind * 64 + sq_o) as u16, sign));
        }
    }
    Some(Sample {
        feats_us,
        feats_them,
        p_us,
        p_them,
        kb_us,
        kb_them,
        bucket,
        psqt_idx,
        stm_cp,
    })
}

struct Grads {
    g_k: Vec<f32>,
    touched: Vec<bool>,
    g_bacc: Vec<f32>,
    g_psqt: Vec<f32>,
    g_out: Vec<f32>,
    g_bout: [f32; OB * 2],
    mse_sum: f32,
}

fn accum_chunk(w: &Weights, chunk: &[Sample], inv_b: f32, cp_norm: f32) -> Grads {
    let mut g_k = vec![0.0f32; w.w_k.len()];
    let mut touched = vec![false; WK_ROWS];
    let mut g_bacc = vec![0.0f32; w.b_acc.len()];
    let mut g_psqt = vec![0.0f32; w.w_psqt.len()];
    let mut g_out = vec![0.0f32; w.w_out.len()];
    let mut g_bout = [0.0f32; OB * 2];
    let mut mse_sum = 0.0f32;

    let mut acc_us = [0.0f32; LY_H_K];
    let mut acc_them = [0.0f32; LY_H_K];

    for s in chunk {
        let ba_u = s.p_us * LY_H_K;
        let ba_t = s.p_them * LY_H_K;
        acc_us.copy_from_slice(&w.b_acc[ba_u..ba_u + LY_H_K]);
        acc_them.copy_from_slice(&w.b_acc[ba_t..ba_t + LY_H_K]);

        let row_base_u = (s.kb_us * 2 + s.p_us) * LY_F;
        for &fk in &s.feats_us {
            let off = (row_base_u + fk as usize) * LY_H_K;
            let row = &w.w_k[off..off + LY_H_K];
            for h in 0..LY_H_K {
                acc_us[h] += row[h];
            }
        }
        let row_base_t = (s.kb_them * 2 + s.p_them) * LY_F;
        for &fk in &s.feats_them {
            let off = (row_base_t + fk as usize) * LY_H_K;
            let row = &w.w_k[off..off + LY_H_K];
            for h in 0..LY_H_K {
                acc_them[h] += row[h];
            }
        }

        let mut psqt_cp = 0.0f32;
        for &(idx, sign) in &s.psqt_idx {
            psqt_cp += sign * w.w_psqt[idx as usize];
        }

        let col_u = s.bucket * 2;
        let col_t = s.bucket * 2 + 1;
        let wo_u = col_u * LY_H_K;
        let wo_t = col_t * LY_H_K;
        let mut nn_cp = w.b_out[col_u] + w.b_out[col_t];
        for h in 0..LY_H_K {
            let cu = acc_us[h].clamp(0.0, 1.0);
            let ct = acc_them[h].clamp(0.0, 1.0);
            nn_cp += (cu * cu) * w.w_out[wo_u + h] + (ct * ct) * w.w_out[wo_t + h];
        }
        let eval_cp = nn_cp + psqt_cp;

        let target_p = 1.0 / (1.0 + (-(s.stm_cp as f32) / cp_norm).exp());
        let pred_p = 1.0 / (1.0 + (-eval_cp / cp_norm).exp());
        let diff = pred_p - target_p;
        mse_sum += diff * diff;

        let sw = 1.0 + 2.0 * (4.0 * target_p * (1.0 - target_p));
        let d_cp = sw * 2.0 * diff * pred_p * (1.0 - pred_p) / cp_norm * inv_b;

        g_bout[col_u] += d_cp;
        g_bout[col_t] += d_cp;
        for &(idx, sign) in &s.psqt_idx {
            g_psqt[idx as usize] += d_cp * sign * 0.25;
        }

        let mut d_au = [0.0f32; LY_H_K];
        let mut d_at = [0.0f32; LY_H_K];
        for h in 0..LY_H_K {
            let au = acc_us[h];
            if au > 0.0 {
                let cu = au.min(1.0);
                let wo = w.w_out[wo_u + h];
                g_out[wo_u + h] += d_cp * (cu * cu);
                if au < 1.0 {
                    let g = d_cp * (2.0 * cu) * wo;
                    d_au[h] = g;
                    g_bacc[ba_u + h] += g;
                }
            }
            let at = acc_them[h];
            if at > 0.0 {
                let ct = at.min(1.0);
                let wo = w.w_out[wo_t + h];
                g_out[wo_t + h] += d_cp * (ct * ct);
                if at < 1.0 {
                    let g = d_cp * (2.0 * ct) * wo;
                    d_at[h] = g;
                    g_bacc[ba_t + h] += g;
                }
            }
        }
        for &fk in &s.feats_us {
            let ridx = row_base_u + fk as usize;
            touched[ridx] = true;
            let gr = &mut g_k[ridx * LY_H_K..(ridx + 1) * LY_H_K];
            for h in 0..LY_H_K {
                gr[h] += d_au[h];
            }
        }
        for &fk in &s.feats_them {
            let ridx = row_base_t + fk as usize;
            touched[ridx] = true;
            let gr = &mut g_k[ridx * LY_H_K..(ridx + 1) * LY_H_K];
            for h in 0..LY_H_K {
                gr[h] += d_at[h];
            }
        }
    }

    Grads {
        g_k,
        touched,
        g_bacc,
        g_psqt,
        g_out,
        g_bout,
        mse_sum,
    }
}

#[allow(clippy::too_many_arguments)]
fn step_batch(
    w: &mut Weights,
    adam: &mut Adam,
    batch: &[Sample],
    lr: f32,
    wd: f32,
    cp_norm: f32,
    grad_clip: f32,
    t: u64,
) -> f32 {
    let inv_b = 1.0 / batch.len() as f32;
    let mid = batch.len() / 2;
    let (mut ga, gb) = std::thread::scope(|s| {
        let w_ref = &*w;
        let h1 = s.spawn(move || accum_chunk(w_ref, &batch[..mid], inv_b, cp_norm));
        let g2 = accum_chunk(w_ref, &batch[mid..], inv_b, cp_norm);
        (h1.join().unwrap(), g2)
    });

    for r in 0..WK_ROWS {
        if gb.touched[r] {
            ga.touched[r] = true;
            let off = r * LY_H_K;
            for h in 0..LY_H_K {
                ga.g_k[off + h] += gb.g_k[off + h];
            }
        }
    }
    for (a, &b) in ga.g_bacc.iter_mut().zip(gb.g_bacc.iter()) {
        *a += b;
    }
    for (a, &b) in ga.g_psqt.iter_mut().zip(gb.g_psqt.iter()) {
        *a += b;
    }
    for (a, &b) in ga.g_out.iter_mut().zip(gb.g_out.iter()) {
        *a += b;
    }
    for (a, &b) in ga.g_bout.iter_mut().zip(gb.g_bout.iter()) {
        *a += b;
    }
    let mse = (ga.mse_sum + gb.mse_sum) * inv_b;

    let mut sq_norm = 0.0f32;
    for r in 0..WK_ROWS {
        if ga.touched[r] {
            let off = r * LY_H_K;
            for h in 0..LY_H_K {
                let g = ga.g_k[off + h];
                sq_norm += g * g;
            }
        }
    }
    for g in ga
        .g_bacc
        .iter()
        .chain(ga.g_psqt.iter())
        .chain(ga.g_out.iter())
        .chain(ga.g_bout.iter())
    {
        sq_norm += g * g;
    }
    let scale = if grad_clip > 0.0 && sq_norm.sqrt() > grad_clip {
        grad_clip / sq_norm.sqrt()
    } else {
        1.0
    };

    let bc1 = 1.0 - BETA1.powi(t.min(100_000) as i32);
    let bc2 = 1.0 - BETA2.powi(t.min(100_000) as i32);
    let step_lr = lr * bc2.sqrt() / bc1;

    // Sparse AdamW untuk w_k (hanya baris fitur yang aktif di batch ini).
    for r in 0..WK_ROWS {
        if !ga.touched[r] {
            continue;
        }
        let off = r * LY_H_K;
        for h in 0..LY_H_K {
            let idx = off + h;
            let g = ga.g_k[idx] * scale;
            let mi = &mut adam.m[idx];
            let vi = &mut adam.v[idx];
            *mi = BETA1 * *mi + (1.0 - BETA1) * g;
            *vi = BETA2 * *vi + (1.0 - BETA2) * g * g;
            if wd != 0.0 {
                w.w_k[idx] *= 1.0 - lr * wd;
            }
            w.w_k[idx] -= step_lr * *mi / (vi.sqrt() + EPS);
        }
    }

    let mut off = w.w_k.len();
    let update = |params: &mut [f32],
                  grads: &[f32],
                  m: &mut [f32],
                  v: &mut [f32],
                  off: &mut usize,
                  decay: f32| {
        for i in 0..params.len() {
            let g = grads[i] * scale;
            if g == 0.0 && decay == 0.0 {
                continue;
            }
            let mi = &mut m[*off + i];
            let vi = &mut v[*off + i];
            *mi = BETA1 * *mi + (1.0 - BETA1) * g;
            *vi = BETA2 * *vi + (1.0 - BETA2) * g * g;
            if decay != 0.0 {
                params[i] *= 1.0 - lr * decay;
            }
            params[i] -= step_lr * *mi / (vi.sqrt() + EPS);
        }
        *off += params.len();
    };

    update(
        &mut w.b_acc,
        &ga.g_bacc,
        &mut adam.m,
        &mut adam.v,
        &mut off,
        0.0,
    );
    update(
        &mut w.w_psqt,
        &ga.g_psqt,
        &mut adam.m,
        &mut adam.v,
        &mut off,
        0.0,
    );
    update(
        &mut w.w_out,
        &ga.g_out,
        &mut adam.m,
        &mut adam.v,
        &mut off,
        wd,
    );
    update(
        &mut w.b_out,
        &ga.g_bout,
        &mut adam.m,
        &mut adam.v,
        &mut off,
        0.0,
    );

    mse
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut out_dir = "ly1_kb4_ob8_run".to_string();
    let mut init_from = String::new();
    let mut lr = 0.0008f32;
    let mut lr_min = 0.00008f32;
    let mut batch_size = 2048usize;
    let mut max_steps = 10000u64;
    let mut cp_norm = 500.0f32;
    let mut wd = 0.0001f32;
    let mut grad_clip = 5.0f32;
    let mut ema_decay = 0.999f32;
    let mut resume = false;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--out-dir" => {
                out_dir = args[i + 1].clone();
                i += 2;
            }
            "--init-from" => {
                init_from = args[i + 1].clone();
                i += 2;
            }
            "--lr" => {
                lr = args[i + 1].parse().unwrap();
                i += 2;
            }
            "--lr-min" => {
                lr_min = args[i + 1].parse().unwrap();
                i += 2;
            }
            "--batch" => {
                batch_size = args[i + 1].parse().unwrap();
                i += 2;
            }
            "--max-steps" => {
                max_steps = args[i + 1].parse().unwrap();
                i += 2;
            }
            "--cp-norm" => {
                cp_norm = args[i + 1].parse().unwrap();
                i += 2;
            }
            "--wd" => {
                wd = args[i + 1].parse().unwrap();
                i += 2;
            }
            "--grad-clip" => {
                grad_clip = args[i + 1].parse().unwrap();
                i += 2;
            }
            "--ema-decay" => {
                ema_decay = args[i + 1].parse().unwrap();
                i += 2;
            }
            "--resume" => {
                resume = true;
                i += 1;
            }
            _ => {
                i += 1;
            }
        }
    }

    fs::create_dir_all(&out_dir).unwrap();
    let ckpt_path = Path::new(&out_dir).join("ckpt.bin");
    let model_path = Path::new(&out_dir).join("model.ly1");
    let swa_path = Path::new(&out_dir).join("model_swa.ly1");

    let (mut w, mut ema, mut step, mut adam) = if resume && ckpt_path.exists() {
        Weights::load_ckpt(&ckpt_path).expect("load ckpt")
    } else {
        assert!(
            !init_from.is_empty(),
            "--init-from <ob8.ly1> wajib untuk warm-start KB4-OB8"
        );
        let w = Weights::from_ob8_ly1(Path::new(&init_from));
        let ema = w.clone();
        let n = w.num_params();
        eprintln!("[kb4-ob8] warm-started 100% bit-exact from {init_from} (params={n})");
        (w, ema, 0u64, Adam::new(n))
    };

    let stdin = std::io::stdin();
    let reader = BufReader::new(stdin.lock());
    let mut batch = Vec::with_capacity(batch_size);
    let t0 = Instant::now();
    let start_step = step;
    let mut done_steps = 0u64;
    let mut mse_ema = 0.0f32;
    let mut seen = 0u64;

    for line in reader.lines() {
        let Ok(line) = line else { break };
        let Some(s) = parse_sample(&line) else {
            continue;
        };
        batch.push(s);
        if batch.len() < batch_size {
            continue;
        }
        step += 1;
        done_steps += 1;
        seen += batch.len() as u64;
        let prog = (done_steps as f32 / max_steps.max(1) as f32).min(1.0);
        let cur_lr = lr_min + 0.5 * (lr - lr_min) * (1.0 + (std::f32::consts::PI * prog).cos());
        let mse = step_batch(
            &mut w, &mut adam, &batch, cur_lr, wd, cp_norm, grad_clip, step,
        );
        ema.ema_update(&w, ema_decay);
        batch.clear();
        mse_ema = if done_steps == 1 {
            mse
        } else {
            0.95 * mse_ema + 0.05 * mse
        };
        if done_steps.is_multiple_of(500) || done_steps == max_steps {
            let pps = seen as f64 / t0.elapsed().as_secs_f64().max(1e-6);
            eprintln!(
                "[kb4-ob8] step={step} (+{done_steps}/{max_steps}) seen={seen} lr={cur_lr:.6} mse={mse_ema:.5} speed={pps:.0} pos/s"
            );
        }
        if done_steps >= max_steps {
            break;
        }
    }

    w.save_ckpt(&ema, &ckpt_path, step, &adam)
        .expect("save ckpt");
    let bytes = w.export_ly1();
    fs::write(&model_path, &bytes).expect("write model.ly1");
    let swa_bytes = ema.export_ly1();
    fs::write(&swa_path, &swa_bytes).expect("write model_swa.ly1");
    eprintln!(
        "[kb4-ob8] DONE start={start_step} end={step} seen={seen} bytes={} out={}",
        bytes.len(),
        model_path.display()
    );
}
