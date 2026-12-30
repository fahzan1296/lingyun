//! Trainer cepat untuk arsitektur **LY2-SCReLU** (`LY_FLAG_FAST_SCRELU = 2`).
//!
//! Arsitektur Bullet-style shallow/wide:
//! `(768 -> 512) x 2 -> SCReLU(clamp(x, 0, 1)^2) -> 1 + PeSTO PSQT`.
//! Mengekspor langsung ke kontainer `.ly1` standar (`1.718.728` byte) dengan flag
//! `LY_FLAG_FAST_SCRELU = 2` sehingga seluruh loader, validator, dan bot tetap kompatibel.

use std::env;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Read, Write};
use std::path::Path;
use std::time::Instant;

use lingyun::core::position::board::position::Position;
use lingyun::core::position::board::square as sq;
use lingyun::core::position::fen;
use lingyun::nn::model::{LY_F, LY_H_K, LyModel, validate};

const Q_SCALE: f32 = 256.0;
const CKPT_MAGIC: &[u8; 8] = b"LY2SCR01";
const BETA1: f32 = 0.9;
const BETA2: f32 = 0.999;
const EPS: f32 = 1e-8;

const MG_VALUE: [i32; 6] = [82, 337, 365, 477, 1025, 0];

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

#[inline(always)]
fn rel_sq(mirror: usize, ks: usize, s: usize) -> usize {
    let (mut f, mut kf) = (s & 7, ks & 7);
    if mirror != 0 {
        f = 7 - f;
        kf = 7 - kf;
    }
    ((((s >> 3) + 8 - (ks >> 3)) & 7) << 3) | ((f + 8 - kf) & 7)
}

struct Rng(u64);
impl Rng {
    fn next_u32(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
        (self.0 >> 32) as u32
    }
    fn next_signed(&mut self) -> f32 {
        (self.next_u32() as f32 / u32::MAX as f32) * 2.0 - 1.0
    }
}

struct Weights {
    w_k: Vec<f32>,    // [2 * LY_F * LY_H_K]
    b_acc: Vec<f32>,  // [2 * LY_H_K]
    w_psqt: Vec<f32>, // [6 * 64] (centipawn)
    w_out: Vec<f32>,  // [2 * LY_H_K]
    b_out: [f32; 2],
}

impl Weights {
    fn init(seed: u64) -> Self {
        let mut rng = Rng(seed);
        let mut w_k = vec![0.0f32; 2 * LY_F * LY_H_K];
        for v in &mut w_k {
            *v = rng.next_signed() * 0.12;
        }
        let b_acc = vec![0.05f32; 2 * LY_H_K];
        let mut w_psqt = vec![0.0f32; 6 * 64];
        for kind in 0..6 {
            for s in 0..64 {
                w_psqt[kind * 64 + s] = (MG_VALUE[kind] + MG_TABLE[kind][s ^ 56] as i32) as f32;
            }
        }
        let mut w_out = vec![0.0f32; 2 * LY_H_K];
        for v in &mut w_out {
            *v = rng.next_signed() * 2.5;
        }
        Self {
            w_k,
            b_acc,
            w_psqt,
            w_out,
            b_out: [0.0; 2],
        }
    }

    fn export_ly1(&self) -> Vec<u8> {
        let mut m = LyModel::empty();
        m.q_scaled = true;
        m.fast_screlu = true;
        for i in 0..m.w_k.len() {
            m.w_k[i] = q_i16(self.w_k[i], Q_SCALE);
        }
        for p in 0..2 {
            for h in 0..LY_H_K {
                m.b_acc[p][h] = q_i16(self.b_acc[p * LY_H_K + h], Q_SCALE);
                m.w_s1[p][h][0] = q_i16(self.w_out[p * LY_H_K + h], 256.0);
            }
            m.b_s1[p][0] = q_i32(self.b_out[p], 65_536.0);
        }
        for kind in 0..6 {
            for s in 0..64 {
                m.w_psqt[kind][s] = q_i16(self.w_psqt[kind * 64 + s], 2.0);
            }
        }
        let bytes = m.serialize();
        assert!(validate(&bytes), "LY2-SCReLU export failed validate()");
        bytes
    }

    fn save_ckpt(&self, path: &Path, step: u64, adam: &Adam) -> std::io::Result<()> {
        let mut f = File::create(path)?;
        f.write_all(CKPT_MAGIC)?;
        f.write_all(&step.to_le_bytes())?;
        for slice in [
            &self.w_k[..],
            &self.b_acc[..],
            &self.w_psqt[..],
            &self.w_out[..],
            &self.b_out[..],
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

    fn load_ckpt(path: &Path) -> std::io::Result<(Self, u64, Adam)> {
        let mut f = File::open(path)?;
        let mut magic = [0u8; 8];
        f.read_exact(&mut magic)?;
        assert_eq!(&magic, CKPT_MAGIC, "checkpoint magic mismatch");
        let mut sb = [0u8; 8];
        f.read_exact(&mut sb)?;
        let step = u64::from_le_bytes(sb);
        let mut w = Self::init(1);
        let total = w.w_k.len() + w.b_acc.len() + w.w_psqt.len() + w.w_out.len() + w.b_out.len();
        let mut adam = Adam::new(total);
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
        read_f32s(&mut f, &mut adam.m)?;
        read_f32s(&mut f, &mut adam.v)?;
        Ok((w, step, adam))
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
    psqt_idx: Vec<(u16, f32)>,
    stm_cp: i32,
}

fn parse_sample(line: &str) -> Option<Sample> {
    let mut it = line.split('\t');
    let fen_s = it.next()?;
    let cp_s = it.next()?;
    let stm_cp: i32 = cp_s.parse().ok()?;
    let mut pos = Position::new();
    if !fen::parse(&mut pos, fen_s.as_bytes()) {
        return None;
    }
    let us = pos.turn;
    let them = us ^ 1;
    let ks_us = pos.king_square(us);
    let ks_them = pos.king_square(them);
    if ks_us == sq::SQ_NONE || ks_them == sq::SQ_NONE {
        return None;
    }
    let (p_us, p_them) = (us as usize, them as usize);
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
        psqt_idx,
        stm_cp,
    })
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
    let n_k = w.w_k.len();
    let mut g_k = vec![0.0f32; n_k];
    let mut g_bacc = vec![0.0f32; w.b_acc.len()];
    let mut g_psqt = vec![0.0f32; w.w_psqt.len()];
    let mut g_out = vec![0.0f32; w.w_out.len()];
    let mut g_bout = [0.0f32; 2];

    let mut acc_us = [0.0f32; LY_H_K];
    let mut acc_them = [0.0f32; LY_H_K];
    let inv_b = 1.0 / batch.len() as f32;
    let mut mse_sum = 0.0f32;

    for s in batch {
        let ba_u = s.p_us * LY_H_K;
        let ba_t = s.p_them * LY_H_K;
        acc_us.copy_from_slice(&w.b_acc[ba_u..ba_u + LY_H_K]);
        acc_them.copy_from_slice(&w.b_acc[ba_t..ba_t + LY_H_K]);

        let wk_u = s.p_us * LY_F * LY_H_K;
        for &fk in &s.feats_us {
            let row = &w.w_k[wk_u + fk as usize * LY_H_K..wk_u + (fk as usize + 1) * LY_H_K];
            for h in 0..LY_H_K {
                acc_us[h] += row[h];
            }
        }
        let wk_t = s.p_them * LY_F * LY_H_K;
        for &fk in &s.feats_them {
            let row = &w.w_k[wk_t + fk as usize * LY_H_K..wk_t + (fk as usize + 1) * LY_H_K];
            for h in 0..LY_H_K {
                acc_them[h] += row[h];
            }
        }

        let mut psqt_cp = 0.0f32;
        for &(idx, sign) in &s.psqt_idx {
            psqt_cp += sign * w.w_psqt[idx as usize];
        }

        let mut nn_cp = w.b_out[s.p_us] + w.b_out[s.p_them];
        for h in 0..LY_H_K {
            let cu = acc_us[h].clamp(0.0, 1.0);
            let ct = acc_them[h].clamp(0.0, 1.0);
            nn_cp += (cu * cu) * w.w_out[ba_u + h] + (ct * ct) * w.w_out[ba_t + h];
        }
        let eval_cp = nn_cp + psqt_cp;

        let target_p = 1.0 / (1.0 + (-(s.stm_cp as f32) / cp_norm).exp());
        let pred_p = 1.0 / (1.0 + (-eval_cp / cp_norm).exp());
        let diff = pred_p - target_p;
        mse_sum += diff * diff;

        let sw = 1.0 + 2.0 * (4.0 * target_p * (1.0 - target_p));
        let d_cp = sw * 2.0 * diff * pred_p * (1.0 - pred_p) / cp_norm * inv_b;

        g_bout[s.p_us] += d_cp;
        g_bout[s.p_them] += d_cp;
        for &(idx, sign) in &s.psqt_idx {
            g_psqt[idx as usize] += d_cp * sign * 0.25;
        }

        let mut d_au = [0.0f32; LY_H_K];
        let mut d_at = [0.0f32; LY_H_K];
        for h in 0..LY_H_K {
            let au = acc_us[h];
            if au > 0.0 {
                let cu = au.min(1.0);
                let wo = w.w_out[ba_u + h];
                g_out[ba_u + h] += d_cp * (cu * cu);
                if au < 1.0 {
                    let g = d_cp * (2.0 * cu) * wo;
                    d_au[h] = g;
                    g_bacc[ba_u + h] += g;
                }
            }
            let at = acc_them[h];
            if at > 0.0 {
                let ct = at.min(1.0);
                let wo = w.w_out[ba_t + h];
                g_out[ba_t + h] += d_cp * (ct * ct);
                if at < 1.0 {
                    let g = d_cp * (2.0 * ct) * wo;
                    d_at[h] = g;
                    g_bacc[ba_t + h] += g;
                }
            }
        }
        for &fk in &s.feats_us {
            let gr = &mut g_k[wk_u + fk as usize * LY_H_K..wk_u + (fk as usize + 1) * LY_H_K];
            for h in 0..LY_H_K {
                gr[h] += d_au[h];
            }
        }
        for &fk in &s.feats_them {
            let gr = &mut g_k[wk_t + fk as usize * LY_H_K..wk_t + (fk as usize + 1) * LY_H_K];
            for h in 0..LY_H_K {
                gr[h] += d_at[h];
            }
        }
    }

    // L2 grad clipping
    let mut sq_norm = 0.0f32;
    for g in g_k
        .iter()
        .chain(g_bacc.iter())
        .chain(g_psqt.iter())
        .chain(g_out.iter())
        .chain(g_bout.iter())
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

    let mut off = 0usize;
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

    update(&mut w.w_k, &g_k, &mut adam.m, &mut adam.v, &mut off, wd);
    update(
        &mut w.b_acc,
        &g_bacc,
        &mut adam.m,
        &mut adam.v,
        &mut off,
        0.0,
    );
    update(
        &mut w.w_psqt,
        &g_psqt,
        &mut adam.m,
        &mut adam.v,
        &mut off,
        0.0,
    );
    update(&mut w.w_out, &g_out, &mut adam.m, &mut adam.v, &mut off, wd);
    update(
        &mut w.b_out,
        &g_bout,
        &mut adam.m,
        &mut adam.v,
        &mut off,
        0.0,
    );

    mse_sum * inv_b
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut out_dir = "ly2_screlu_run".to_string();
    let mut lr = 0.002f32;
    let mut lr_min = 0.0002f32;
    let mut batch_size = 1024usize;
    let mut max_steps = 5000u64;
    let mut cp_norm = 600.0f32;
    let mut wd = 0.0001f32;
    let mut grad_clip = 5.0f32;
    let mut resume = false;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--out-dir" => {
                out_dir = args[i + 1].clone();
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
    let (mut w, mut step, mut adam) = if resume && ckpt_path.exists() {
        Weights::load_ckpt(&ckpt_path).expect("load ckpt")
    } else {
        let w = Weights::init(0x2026_1229_cafe_babe);
        let total = w.w_k.len() + w.b_acc.len() + w.w_psqt.len() + w.w_out.len() + w.b_out.len();
        (w, 0u64, Adam::new(total))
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
        batch.clear();
        mse_ema = if done_steps == 1 {
            mse
        } else {
            0.95 * mse_ema + 0.05 * mse
        };
        if done_steps.is_multiple_of(500) || done_steps == max_steps {
            let pps = seen as f64 / t0.elapsed().as_secs_f64().max(1e-6);
            eprintln!(
                "[screlu] step={step} (+{done_steps}/{max_steps}) seen={seen} lr={cur_lr:.6} mse={mse_ema:.5} speed={pps:.0} pos/s"
            );
        }
        if done_steps >= max_steps {
            break;
        }
    }

    w.save_ckpt(&ckpt_path, step, &adam).expect("save ckpt");
    let bytes = w.export_ly1();
    fs::write(&model_path, &bytes).expect("write model.ly1");
    eprintln!(
        "[screlu] DONE start={start_step} end={step} seen={seen} bytes={} out={}",
        bytes.len(),
        model_path.display()
    );
}
