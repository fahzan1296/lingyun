//! Trainer multi-thread sparse AdamW untuk **LY-Net v1 (HM16-H1536-PW-OB8 Preview)**.
//!
//! Topologi: `(768 x 16 King Buckets HM, Color-Symmetric Shared FT) -> 1536 x 2
//! -> Pairwise ClippedReLU (768 x 2) -> 1 x 8 Output Phase Buckets`.
//! Total: `18.888.200` parameter, berkas `.ly1` v1 tepat `37.776.480` byte (`36,03 MiB`).

use std::env;
use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::time::Instant;

use lingyun::core::position::board::position::Position;
use lingyun::core::position::board::square as sq;
use lingyun::core::position::fen;
use lingyun::core::types::types::*;
use lingyun::nn::accum::FinnyTable;
use lingyun::nn::eval::evaluate_cascade;
use lingyun::nn::model::{
    Hm16Weights, LY_F, LY_HM16_DIV, LY_HM16_H, LY_HM16_KB, LY_HM16_OB, LY_HM16_PAIR, LY_HM16_QA,
    LY_HM16_QB, LY_HM16_SCALE, LyModel, load_into, validate,
};

const KB: usize = LY_HM16_KB;
const F: usize = LY_F;
const H: usize = LY_HM16_H;
const PAIR: usize = LY_HM16_PAIR;
const OB: usize = LY_HM16_OB;
const FT_ROWS: usize = KB * F; // 12,288
const FT_LEN: usize = FT_ROWS * H; // 18,874,368
const WOUT_LEN: usize = OB * 2 * PAIR; // 12,288
const QA_F: f32 = LY_HM16_QA as f32;
const QB_F: f32 = LY_HM16_QB as f32;
const SCALE_F: f32 = LY_HM16_SCALE as f32;
const DIV_F: f32 = LY_HM16_DIV as f32;

const CKPT_MAGIC: &[u8; 8] = b"LYHM16V1";

#[inline(always)]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline(always)]
fn q_i16(v: f32, scale: f32, lim: f32) -> i16 {
    (v * scale).round().clamp(-lim, lim) as i16
}

struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn uniform(&mut self, lo: f32, hi: f32) -> f32 {
        let u = ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32);
        lo + u * (hi - lo)
    }
}

struct Weights {
    w_ft: Vec<f32>,  // [FT_ROWS * H]
    b_ft: Vec<f32>,  // [H]
    w_out: Vec<f32>, // [OB * 2 * PAIR]
    b_out: Vec<f32>, // [OB]
}

impl Weights {
    fn new_init(seed: u64) -> Self {
        let mut rng = Rng(seed ^ 0x9e37_79b9_7f4a_7c15);
        let lim = 0.12 / (32.0f32).sqrt();
        let mut w_ft = vec![0.0f32; FT_LEN];
        for v in &mut w_ft {
            *v = rng.uniform(-lim, lim);
        }
        // Init b_ft = 0.25 agar 100% pasangan Pairwise CReLU aktif pada langkah 1.
        let b_ft = vec![0.25f32; H];
        let w_out = vec![0.0f32; WOUT_LEN];
        let b_out = vec![0.0f32; OB];
        Self {
            w_ft,
            b_ft,
            w_out,
            b_out,
        }
    }

    fn zeros() -> Self {
        Self {
            w_ft: vec![0.0; FT_LEN],
            b_ft: vec![0.0; H],
            w_out: vec![0.0; WOUT_LEN],
            b_out: vec![0.0; OB],
        }
    }

    fn clone_weights(&self) -> Self {
        Self {
            w_ft: self.w_ft.clone(),
            b_ft: self.b_ft.clone(),
            w_out: self.w_out.clone(),
            b_out: self.b_out.clone(),
        }
    }

    fn to_ly_model(&self) -> LyModel {
        let mut hm = Hm16Weights::empty();
        for (dst, &src) in hm.w_ft.iter_mut().zip(self.w_ft.iter()) {
            *dst = q_i16(src, QA_F, 32000.0);
        }
        for h in 0..H {
            hm.b_ft[h] = q_i16(self.b_ft[h], QA_F, 32000.0);
        }
        for ob in 0..OB {
            for (side, side_row) in hm.w_out[ob].iter_mut().enumerate() {
                let base = (ob * 2 + side) * PAIR;
                for (i, dst) in side_row.iter_mut().enumerate() {
                    *dst = q_i16(self.w_out[base + i], QB_F, 2048.0);
                }
            }
            hm.b_out[ob] = (self.b_out[ob] * DIV_F).round() as i32;
        }
        let mut m = LyModel::empty();
        m.hm16 = Some(hm);
        m.screlu_ob8 = TRUE;
        m.loaded = TRUE;
        m
    }

    fn eval_f32(&self, s: &Sample) -> f32 {
        let mut acc_u = [0.0f32; H];
        let mut acc_t = [0.0f32; H];
        acc_u.copy_from_slice(&self.b_ft);
        acc_t.copy_from_slice(&self.b_ft);
        let base_u = s.kb_u as usize * F;
        for &fk in &s.f_u[..s.n_u as usize] {
            let off = (base_u + fk as usize) * H;
            let row = &self.w_ft[off..off + H];
            for h in 0..H {
                acc_u[h] += row[h];
            }
        }
        let base_t = s.kb_t as usize * F;
        for &fk in &s.f_t[..s.n_t as usize] {
            let off = (base_t + fk as usize) * H;
            let row = &self.w_ft[off..off + H];
            for h in 0..H {
                acc_t[h] += row[h];
            }
        }
        let ob = s.ob as usize;
        let wo_u = &self.w_out[(ob * 2) * PAIR..(ob * 2 + 1) * PAIR];
        let wo_t = &self.w_out[(ob * 2 + 1) * PAIR..(ob * 2 + 2) * PAIR];
        let mut sum = self.b_out[ob];
        for h in 0..PAIR {
            let u0 = acc_u[h].clamp(0.0, 1.0);
            let u1 = acc_u[h + PAIR].clamp(0.0, 1.0);
            let t0 = acc_t[h].clamp(0.0, 1.0);
            let t1 = acc_t[h + PAIR].clamp(0.0, 1.0);
            sum += u0 * u1 * wo_u[h] + t0 * t1 * wo_t[h];
        }
        sum * SCALE_F
    }
}

struct Sample {
    kb_u: u8,
    kb_t: u8,
    ob: u8,
    n_u: u8,
    n_t: u8,
    f_u: [u16; 32],
    f_t: [u16; 32],
    target_cp: f32,
}

fn parse_line(line: &str) -> Option<Sample> {
    let (fen_s, cp_s) = line.split_once('\t')?;
    let target_cp: f32 = cp_s.trim().parse().ok()?;
    let mut pos = Position::new();
    if !fen::parse(&mut pos, fen_s.trim().as_bytes()) {
        return None;
    }
    if pos.in_check() {
        return None;
    }
    let us = pos.turn as usize;
    let them = sq::color_flip(pos.turn) as usize;
    let ks_u = pos.king_square(pos.turn);
    let ks_t = pos.king_square(sq::color_flip(pos.turn));
    if ks_u == sq::SQ_NONE || ks_t == sq::SQ_NONE {
        return None;
    }
    let (mir_u, kb_u) = Hm16Weights::king_bucket_hm(us, ks_u as usize);
    let (mir_t, kb_t) = Hm16Weights::king_bucket_hm(them, ks_t as usize);
    let count = pos.occupied.count_ones() as usize;
    let ob = (count.saturating_sub(2) / 4).min(OB - 1) as u8;

    let mut f_u = [0u16; 32];
    let mut f_t = [0u16; 32];
    let mut n_u = 0usize;
    let mut n_t = 0usize;

    for (pidx, &orig_bb) in pos.by_piece.iter().enumerate() {
        let mut bb = orig_bb;
        while bb != 0 {
            let s = bb.trailing_zeros() as usize;
            bb &= bb - 1;
            if n_u < 32 {
                f_u[n_u] = Hm16Weights::feature_idx(us, mir_u, pidx, s) as u16;
                n_u += 1;
            }
            if n_t < 32 {
                f_t[n_t] = Hm16Weights::feature_idx(them, mir_t, pidx, s) as u16;
                n_t += 1;
            }
        }
    }

    Some(Sample {
        kb_u: kb_u as u8,
        kb_t: kb_t as u8,
        ob,
        n_u: n_u as u8,
        n_t: n_t as u8,
        f_u,
        f_t,
        target_cp,
    })
}

struct WorkerBuf {
    g_ft: Vec<f32>,
    g_bft: Vec<f32>,
    g_wout: Vec<f32>,
    g_bout: Vec<f32>,
    touched: Vec<u32>,
    seen: Vec<u8>,
}

impl WorkerBuf {
    fn new() -> Self {
        Self {
            g_ft: vec![0.0; FT_LEN],
            g_bft: vec![0.0; H],
            g_wout: vec![0.0; WOUT_LEN],
            g_bout: vec![0.0; OB],
            touched: Vec::with_capacity(4096),
            seen: vec![0u8; FT_ROWS],
        }
    }

    fn clear_sparse(&mut self) {
        for &r in &self.touched {
            let off = r as usize * H;
            self.g_ft[off..off + H].fill(0.0);
            self.seen[r as usize] = 0;
        }
        self.touched.clear();
        self.g_bft.fill(0.0);
        self.g_wout.fill(0.0);
        self.g_bout.fill(0.0);
    }

    #[inline(always)]
    fn mark(&mut self, r: usize) {
        if self.seen[r] == 0 {
            self.seen[r] = 1;
            self.touched.push(r as u32);
        }
    }
}

fn process_chunk(
    w: &Weights,
    chunk: &[Sample],
    inv_batch: f32,
    cp_norm: f32,
    buf: &mut WorkerBuf,
) -> f64 {
    let mut acc_u = [0.0f32; H];
    let mut acc_t = [0.0f32; H];
    let mut d_au = [0.0f32; H];
    let mut d_at = [0.0f32; H];
    let scale_ratio = SCALE_F / cp_norm;
    let mut loss_sum = 0.0f64;

    for s in chunk {
        acc_u.copy_from_slice(&w.b_ft);
        acc_t.copy_from_slice(&w.b_ft);
        let base_u = s.kb_u as usize * F;
        for &fk in &s.f_u[..s.n_u as usize] {
            let off = (base_u + fk as usize) * H;
            let row = &w.w_ft[off..off + H];
            for h in 0..H {
                acc_u[h] += row[h];
            }
        }
        let base_t = s.kb_t as usize * F;
        for &fk in &s.f_t[..s.n_t as usize] {
            let off = (base_t + fk as usize) * H;
            let row = &w.w_ft[off..off + H];
            for h in 0..H {
                acc_t[h] += row[h];
            }
        }

        let ob = s.ob as usize;
        let wo_u_off = (ob * 2) * PAIR;
        let wo_t_off = (ob * 2 + 1) * PAIR;
        let wo_u = &w.w_out[wo_u_off..wo_u_off + PAIR];
        let wo_t = &w.w_out[wo_t_off..wo_t_off + PAIR];

        let mut pred_raw = w.b_out[ob];
        for h in 0..PAIR {
            let u0 = acc_u[h].clamp(0.0, 1.0);
            let u1 = acc_u[h + PAIR].clamp(0.0, 1.0);
            let t0 = acc_t[h].clamp(0.0, 1.0);
            let t1 = acc_t[h + PAIR].clamp(0.0, 1.0);
            pred_raw += u0 * u1 * wo_u[h] + t0 * t1 * wo_t[h];
        }

        let p = sigmoid(pred_raw * scale_ratio);
        let y = sigmoid(s.target_cp / cp_norm);
        let diff = p - y;
        loss_sum += (diff * diff) as f64;

        // Pembobotan fokus posisi kritis/seimbang (WDL-aware: ~1.45x di cp~0, ~1.0x di cp~±1500)
        // untuk menstabilkan evaluasi melawan lawan Elo 2470+.
        let bal_w = 1.0 + 0.45 * (4.0 * y * (1.0 - y));
        let d_raw = 2.0 * diff * p * (1.0 - p) * scale_ratio * bal_w * inv_batch;
        buf.g_bout[ob] += d_raw;

        let (gw_u, gw_t) = buf.g_wout[wo_u_off..wo_u_off + 2 * PAIR].split_at_mut(PAIR);

        for h in 0..PAIR {
            let a0 = acc_u[h];
            let a1 = acc_u[h + PAIR];
            let u0 = a0.clamp(0.0, 1.0);
            let u1 = a1.clamp(0.0, 1.0);
            gw_u[h] += d_raw * u0 * u1;
            let dw_u = d_raw * wo_u[h];
            let g0 = if a0 > 0.0 && a0 < 1.0 { dw_u * u1 } else { 0.0 };
            let g1 = if a1 > 0.0 && a1 < 1.0 { dw_u * u0 } else { 0.0 };
            d_au[h] = g0;
            d_au[h + PAIR] = g1;

            let b0 = acc_t[h];
            let b1 = acc_t[h + PAIR];
            let t0 = b0.clamp(0.0, 1.0);
            let t1 = b1.clamp(0.0, 1.0);
            gw_t[h] += d_raw * t0 * t1;
            let dw_t = d_raw * wo_t[h];
            let gt0 = if b0 > 0.0 && b0 < 1.0 { dw_t * t1 } else { 0.0 };
            let gt1 = if b1 > 0.0 && b1 < 1.0 { dw_t * t0 } else { 0.0 };
            d_at[h] = gt0;
            d_at[h + PAIR] = gt1;
        }

        for h in 0..H {
            buf.g_bft[h] += d_au[h] + d_at[h];
        }

        for &fk in &s.f_u[..s.n_u as usize] {
            let r = base_u + fk as usize;
            buf.mark(r);
            let off = r * H;
            let gr = &mut buf.g_ft[off..off + H];
            for h in 0..H {
                gr[h] += d_au[h];
            }
        }
        for &fk in &s.f_t[..s.n_t as usize] {
            let r = base_t + fk as usize;
            buf.mark(r);
            let off = r * H;
            let gr = &mut buf.g_ft[off..off + H];
            for h in 0..H {
                gr[h] += d_at[h];
            }
        }
    }
    loss_sum
}

#[allow(clippy::too_many_arguments)]
fn adamw_slice(
    w: &mut [f32],
    m: &mut [f32],
    v: &mut [f32],
    g: &[f32],
    lr: f32,
    wd: f32,
    b1: f32,
    b2: f32,
    bc1: f32,
    bc2: f32,
    clip: f32,
) {
    let one_m_b1 = 1.0 - b1;
    let one_m_b2 = 1.0 - b2;
    for i in 0..w.len() {
        let gi = g[i].clamp(-clip, clip);
        let mi = b1 * m[i] + one_m_b1 * gi;
        let vi = b2 * v[i] + one_m_b2 * gi * gi;
        m[i] = mi;
        v[i] = vi;
        let mh = mi * bc1;
        let vh = vi * bc2;
        w[i] -= lr * (mh / (vh.sqrt() + 1e-8) + wd * w[i]);
    }
}

fn write_f32s<W: Write>(wr: &mut W, s: &[f32]) -> io::Result<()> {
    for &v in s {
        wr.write_all(&v.to_le_bytes())?;
    }
    Ok(())
}

fn read_f32s<R: Read>(rd: &mut R, s: &mut [f32]) -> io::Result<()> {
    let mut b = [0u8; 4];
    for v in s.iter_mut() {
        rd.read_exact(&mut b)?;
        *v = f32::from_le_bytes(b);
    }
    Ok(())
}

fn save_ckpt(
    path: &Path,
    step: u64,
    w: &Weights,
    m: &Weights,
    v: &Weights,
    swa: &Weights,
) -> io::Result<()> {
    let mut wr = BufWriter::new(File::create(path)?);
    wr.write_all(CKPT_MAGIC)?;
    wr.write_all(&step.to_le_bytes())?;
    for x in [w, m, v, swa] {
        write_f32s(&mut wr, &x.w_ft)?;
        write_f32s(&mut wr, &x.b_ft)?;
        write_f32s(&mut wr, &x.w_out)?;
        write_f32s(&mut wr, &x.b_out)?;
    }
    wr.flush()
}

fn load_ckpt(path: &Path) -> io::Result<(u64, Weights, Weights, Weights, Weights)> {
    let mut rd = BufReader::new(File::open(path)?);
    let mut magic = [0u8; 8];
    rd.read_exact(&mut magic)?;
    if &magic != CKPT_MAGIC {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "bad ckpt magic"));
    }
    let mut sb = [0u8; 8];
    rd.read_exact(&mut sb)?;
    let step = u64::from_le_bytes(sb);
    let mut read_w = || -> io::Result<Weights> {
        let mut x = Weights::zeros();
        read_f32s(&mut rd, &mut x.w_ft)?;
        read_f32s(&mut rd, &mut x.b_ft)?;
        read_f32s(&mut rd, &mut x.w_out)?;
        read_f32s(&mut rd, &mut x.b_out)?;
        Ok(x)
    };
    Ok((step, read_w()?, read_w()?, read_w()?, read_w()?))
}

fn verify_parity(w: &Weights, ly_bytes: &[u8]) {
    assert_eq!(
        validate(ly_bytes),
        TRUE,
        "serialized HM16 model failed validate()"
    );
    let mut loaded = LyModel::empty();
    assert_eq!(load_into(ly_bytes, &mut loaded), TRUE);
    let fens = [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r1bq1rk1/pp2ppbp/2np1np1/8/3NP3/2N1BP2/PPPQ2PP/R3KB1R w KQ - 0 9",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    ];
    let mut finny = Box::new(FinnyTable::new());
    let mut max_err = 0.0f32;
    for f in fens {
        let mut pos = Position::new();
        assert!(fen::parse(&mut pos, f.as_bytes()));
        let s = parse_line(&format!("{f}\t0")).unwrap();
        let f32_cp = w.eval_f32(&s);
        let q_cp = evaluate_cascade(&loaded, &mut finny, &pos, -30000, 30000, 100, 100).eval as f32;
        max_err = max_err.max((f32_cp - q_cp).abs());
    }
    eprintln!("[hm16-pw] quantization parity check max_err={max_err:.2} cp");
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut out_dir = String::from("ly1_hm16_run");
    let mut lr_max = 0.001f32;
    let mut lr_min = 0.0001f32;
    let mut batch_size = 2048usize;
    let mut max_steps = 6000u64;
    let mut cp_norm = 400.0f32;
    let mut wd = 0.0001f32;
    let mut grad_clip = 1.0f32;
    let mut ema_decay = 0.9992f32;
    let mut seed = 1337u64;
    let mut resume = false;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--out-dir" => {
                i += 1;
                out_dir = args[i].clone();
            }
            "--lr" => {
                i += 1;
                lr_max = args[i].parse().unwrap();
            }
            "--lr-min" => {
                i += 1;
                lr_min = args[i].parse().unwrap();
            }
            "--batch" => {
                i += 1;
                batch_size = args[i].parse().unwrap();
            }
            "--max-steps" => {
                i += 1;
                max_steps = args[i].parse().unwrap();
            }
            "--cp-norm" => {
                i += 1;
                cp_norm = args[i].parse().unwrap();
            }
            "--wd" => {
                i += 1;
                wd = args[i].parse().unwrap();
            }
            "--grad-clip" => {
                i += 1;
                grad_clip = args[i].parse().unwrap();
            }
            "--ema-decay" => {
                i += 1;
                ema_decay = args[i].parse().unwrap();
            }
            "--seed" => {
                i += 1;
                seed = args[i].parse().unwrap();
            }
            "--resume" => {
                resume = true;
            }
            other => panic!("argumen tidak dikenal: {other}"),
        }
        i += 1;
    }

    fs::create_dir_all(&out_dir).unwrap();
    let ckpt_path = Path::new(&out_dir).join("ckpt.bin");
    let (start_step, mut w, mut m, mut v, mut swa) = if resume && ckpt_path.exists() {
        let loaded = load_ckpt(&ckpt_path).expect("gagal memuat ckpt.bin");
        eprintln!("[hm16-pw] resumed from step={}", loaded.0);
        loaded
    } else {
        let w = Weights::new_init(seed);
        let swa = w.clone_weights();
        eprintln!("[hm16-pw] fresh init HM16-H1536-PW-OB8 (params=18888200, seed={seed})");
        (0u64, w, Weights::zeros(), Weights::zeros(), swa)
    };

    let stdin = io::stdin();
    let mut reader = BufReader::with_capacity(1 << 20, stdin.lock());
    let mut line = String::new();
    let mut batch: Vec<Sample> = Vec::with_capacity(batch_size);
    let mut buf0 = WorkerBuf::new();
    let mut buf1 = WorkerBuf::new();
    let mut merged_seen = vec![0u8; FT_ROWS];
    let mut merged_rows: Vec<u32> = Vec::with_capacity(6144);

    let b1 = 0.9f32;
    let b2 = 0.999f32;
    let swa_every = 8u64;
    let ema_8 = ema_decay.powi(swa_every as i32);

    let t0 = Instant::now();
    let mut done_steps = 0u64;
    let mut seen_pos = 0u64;
    let mut mse_acc = 0.0f64;
    let mut mse_cnt = 0u64;

    while done_steps < max_steps {
        batch.clear();
        while batch.len() < batch_size {
            line.clear();
            let n = reader.read_line(&mut line).unwrap();
            if n == 0 {
                break;
            }
            if let Some(s) = parse_line(&line) {
                batch.push(s);
            }
        }
        if batch.is_empty() {
            break;
        }

        let cur_n = batch.len();
        let inv_batch = 1.0 / cur_n as f32;
        let mid = cur_n / 2;
        let (c0, c1) = batch.split_at(mid);

        buf0.clear_sparse();
        buf1.clear_sparse();

        let (l0, l1) = std::thread::scope(|s| {
            let w_ref = &w;
            let h0 = s.spawn(|| process_chunk(w_ref, c0, inv_batch, cp_norm, &mut buf0));
            let l1 = process_chunk(w_ref, c1, inv_batch, cp_norm, &mut buf1);
            (h0.join().unwrap(), l1)
        });

        mse_acc += (l0 + l1) / cur_n as f64;
        mse_cnt += 1;
        done_steps += 1;
        seen_pos += cur_n as u64;
        let global_step = start_step + done_steps;

        let frac = (done_steps as f32 / max_steps as f32).clamp(0.0, 1.0);
        let cos = 0.5 * (1.0 + (std::f32::consts::PI * frac).cos());
        let lr = lr_min + (lr_max - lr_min) * cos;
        let bc1 = 1.0 / (1.0 - b1.powi(global_step.min(100_000) as i32));
        let bc2 = 1.0 / (1.0 - b2.powi(global_step.min(100_000) as i32));

        // Gabungkan baris aktif dan update sparse FT
        merged_rows.clear();
        for &r in &buf0.touched {
            if merged_seen[r as usize] == 0 {
                merged_seen[r as usize] = 1;
                merged_rows.push(r);
            }
        }
        for &r in &buf1.touched {
            let ru = r as usize;
            let off = ru * H;
            if merged_seen[ru] == 0 {
                merged_seen[ru] = 1;
                merged_rows.push(r);
                buf0.g_ft[off..off + H].copy_from_slice(&buf1.g_ft[off..off + H]);
            } else {
                for h in 0..H {
                    buf0.g_ft[off + h] += buf1.g_ft[off + h];
                }
            }
        }

        for &r in &merged_rows {
            let ru = r as usize;
            merged_seen[ru] = 0;
            let off = ru * H;
            adamw_slice(
                &mut w.w_ft[off..off + H],
                &mut m.w_ft[off..off + H],
                &mut v.w_ft[off..off + H],
                &buf0.g_ft[off..off + H],
                lr,
                wd,
                b1,
                b2,
                bc1,
                bc2,
                grad_clip,
            );
            // QAT clamping agar kuantisasi i16 stabil dan error paritas tetap rendah
            for x in &mut w.w_ft[off..off + H] {
                *x = x.clamp(-1.98, 1.98);
            }
            // Bersihkan buf0.g_ft untuk baris yang hanya disentuh buf1
            if buf0.seen[ru] == 0 {
                buf0.g_ft[off..off + H].fill(0.0);
            }
        }

        for h in 0..H {
            buf0.g_bft[h] += buf1.g_bft[h];
        }
        adamw_slice(
            &mut w.b_ft,
            &mut m.b_ft,
            &mut v.b_ft,
            &buf0.g_bft,
            lr,
            0.0,
            b1,
            b2,
            bc1,
            bc2,
            grad_clip,
        );

        for i in 0..WOUT_LEN {
            buf0.g_wout[i] += buf1.g_wout[i];
        }
        adamw_slice(
            &mut w.w_out,
            &mut m.w_out,
            &mut v.w_out,
            &buf0.g_wout,
            lr,
            wd,
            b1,
            b2,
            bc1,
            bc2,
            grad_clip,
        );
        for x in &mut w.w_out {
            *x = x.clamp(-31.5, 31.5);
        }

        for i in 0..OB {
            buf0.g_bout[i] += buf1.g_bout[i];
        }
        adamw_slice(
            &mut w.b_out,
            &mut m.b_out,
            &mut v.b_out,
            &buf0.g_bout,
            lr,
            0.0,
            b1,
            b2,
            bc1,
            bc2,
            grad_clip,
        );

        // Update SWA tiap 8 langkah agar overhead < 1%
        if done_steps.is_multiple_of(swa_every) {
            let one_m = 1.0 - ema_8;
            for (s, &cw) in swa.w_ft.iter_mut().zip(w.w_ft.iter()) {
                *s = ema_8 * *s + one_m * cw;
            }
            for (s, &cw) in swa.b_ft.iter_mut().zip(w.b_ft.iter()) {
                *s = ema_8 * *s + one_m * cw;
            }
            for (s, &cw) in swa.w_out.iter_mut().zip(w.w_out.iter()) {
                *s = ema_8 * *s + one_m * cw;
            }
            for (s, &cw) in swa.b_out.iter_mut().zip(w.b_out.iter()) {
                *s = ema_8 * *s + one_m * cw;
            }
        }

        if done_steps.is_multiple_of(500) || done_steps == max_steps {
            let elapsed = t0.elapsed().as_secs_f64().max(0.001);
            let pos_s = (seen_pos as f64 / elapsed) as u64;
            let avg_mse = mse_acc / mse_cnt.max(1) as f64;
            println!(
                "[hm16-pw] step={global_step} (+{done_steps}/{max_steps}) seen={seen_pos} lr={lr:.6} mse={avg_mse:.5} speed={pos_s} pos/s"
            );
            mse_acc = 0.0;
            mse_cnt = 0;
        }
    }

    let final_step = start_step + done_steps;
    let raw_bytes = w.to_ly_model().serialize();
    let swa_bytes = swa.to_ly_model().serialize();
    let raw_path = Path::new(&out_dir).join("model.ly1");
    let swa_path = Path::new(&out_dir).join("model_swa.ly1");
    fs::write(&raw_path, &raw_bytes).unwrap();
    fs::write(&swa_path, &swa_bytes).unwrap();
    save_ckpt(&ckpt_path, final_step, &w, &m, &v, &swa).unwrap();
    verify_parity(&swa, &swa_bytes);
    println!(
        "[hm16-pw] DONE start={start_step} end={final_step} seen={seen_pos} bytes={} out={}",
        raw_bytes.len(),
        raw_path.display()
    );
}
