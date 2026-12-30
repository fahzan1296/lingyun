#![allow(clippy::needless_range_loop)]
//! Streaming per-shard NNUE trainer with zero-allocation hot loop, AdamW optimizer,
//! exact binary checkpoint/resume (`LYCK0001`), strict time budgeting, and LY1 export.
//!
//! Reads compact binary records from stdin:
//!   `[fen_len: u8][fen_bytes: fen_len][stm_cp: i16 LE][depth: u8]`
//! where `stm_cp` is already relative to the side to move.
//! End-of-stream is signaled by `fen_len == 0` or EOF.

use std::env;
use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::time::{Duration, Instant};

use lingyun_training_core::FEATURE_COUNT;
use lingyun_training_core::network::model::SplitMix64;
use lingyun_training_core::network::{Network, NetworkConfig, quantize};

const CKPT_MAGIC: &[u8; 8] = b"LYCK0001";
const HIDDEN: usize = 256;
const W1_LEN: usize = HIDDEN * FEATURE_COUNT;
const W_WDL_LEN: usize = 3 * HIDDEN;
const W_CP_LEN: usize = HIDDEN;

const BETA1: f32 = 0.9;
const BETA2: f32 = 0.999;
const EPS: f32 = 1e-8;

struct AdamState {
    step: u64,
    total_positions: u64,
    shards_done: u64,
    m_w1: Vec<f32>,
    v_w1: Vec<f32>,
    m_b1: Vec<f32>,
    v_b1: Vec<f32>,
    m_w_wdl: Vec<f32>,
    v_w_wdl: Vec<f32>,
    m_b_wdl: [f32; 3],
    v_b_wdl: [f32; 3],
    m_w_cp: Vec<f32>,
    v_w_cp: Vec<f32>,
    m_b_cp: f32,
    v_b_cp: f32,
}

impl AdamState {
    fn new() -> Self {
        Self {
            step: 0,
            total_positions: 0,
            shards_done: 0,
            m_w1: vec![0.0; W1_LEN],
            v_w1: vec![0.0; W1_LEN],
            m_b1: vec![0.0; HIDDEN],
            v_b1: vec![0.0; HIDDEN],
            m_w_wdl: vec![0.0; W_WDL_LEN],
            v_w_wdl: vec![0.0; W_WDL_LEN],
            m_b_wdl: [0.0; 3],
            v_b_wdl: [0.0; 3],
            m_w_cp: vec![0.0; W_CP_LEN],
            v_w_cp: vec![0.0; W_CP_LEN],
            m_b_cp: 0.0,
            v_b_cp: 0.0,
        }
    }
}

struct GradBuffers {
    w1: Vec<f32>,
    b1: [f32; HIDDEN],
    w_wdl: [f32; W_WDL_LEN],
    b_wdl: [f32; 3],
    w_cp: [f32; W_CP_LEN],
    b_cp: f32,
}

impl GradBuffers {
    fn new() -> Self {
        Self {
            w1: vec![0.0; W1_LEN],
            b1: [0.0; HIDDEN],
            w_wdl: [0.0; W_WDL_LEN],
            b_wdl: [0.0; 3],
            w_cp: [0.0; W_CP_LEN],
            b_cp: 0.0,
        }
    }
    fn clear(&mut self) {
        self.w1.fill(0.0);
        self.b1.fill(0.0);
        self.w_wdl.fill(0.0);
        self.b_wdl.fill(0.0);
        self.w_cp.fill(0.0);
        self.b_cp = 0.0;
    }
}

#[inline(always)]
fn piece_to_idx(b: u8) -> Option<usize> {
    match b {
        b'P' => Some(0),
        b'N' => Some(1),
        b'B' => Some(2),
        b'R' => Some(3),
        b'Q' => Some(4),
        b'K' => Some(5),
        b'p' => Some(6),
        b'n' => Some(7),
        b'b' => Some(8),
        b'r' => Some(9),
        b'q' => Some(10),
        b'k' => Some(11),
        _ => None,
    }
}

/// Fast zero-allocation FEN parser producing Lingyun 770-dim sparse feature indices.
/// Coordinates match `a1 = 0 .. h8 = 63` (`rank 0..7`, `file 0..7`).
#[inline(always)]
fn parse_fen_features(fen: &[u8], out: &mut [u16; 36]) -> usize {
    let mut len = 0usize;
    let mut rank: usize = 7;
    let mut file: usize = 0;
    let mut i = 0usize;
    while i < fen.len() {
        let b = fen[i];
        i += 1;
        if b == b' ' {
            break;
        } else if b == b'/' {
            if rank == 0 {
                return 0;
            }
            rank -= 1;
            file = 0;
        } else if b.is_ascii_digit() {
            file += (b - b'0') as usize;
        } else if let Some(pt) = piece_to_idx(b) {
            if file >= 8 || len >= 32 {
                return 0;
            }
            let sq = rank * 8 + file;
            out[len] = (pt * 64 + sq) as u16;
            len += 1;
            file += 1;
        } else {
            return 0;
        }
    }
    if i >= fen.len() {
        return 0;
    }
    let stm = fen[i];
    if stm == b'w' {
        out[len] = 768;
        len += 1;
    } else if stm == b'b' {
        out[len] = 769;
        len += 1;
    } else {
        return 0;
    }
    len
}

#[inline(always)]
fn write_f32_slice(w: &mut impl Write, data: &[f32]) -> io::Result<()> {
    for &v in data {
        w.write_all(&v.to_le_bytes())?;
    }
    Ok(())
}

#[inline(always)]
fn read_f32_slice(r: &mut impl Read, data: &mut [f32]) -> io::Result<()> {
    let mut buf = [0u8; 4];
    for v in data.iter_mut() {
        r.read_exact(&mut buf)?;
        *v = f32::from_le_bytes(buf);
    }
    Ok(())
}

fn save_checkpoint(path: &Path, net: &Network, adam: &AdamState) -> io::Result<()> {
    let tmp = path.with_extension("tmp");
    {
        let f = File::create(&tmp)?;
        let mut w = BufWriter::with_capacity(1 << 16, f);
        w.write_all(CKPT_MAGIC)?;
        w.write_all(&adam.step.to_le_bytes())?;
        w.write_all(&adam.total_positions.to_le_bytes())?;
        w.write_all(&adam.shards_done.to_le_bytes())?;
        write_f32_slice(&mut w, &net.w1)?;
        write_f32_slice(&mut w, &net.b1)?;
        write_f32_slice(&mut w, &net.w_wdl)?;
        write_f32_slice(&mut w, &net.b_wdl)?;
        write_f32_slice(&mut w, &net.w_cp)?;
        w.write_all(&net.b_cp.to_le_bytes())?;
        write_f32_slice(&mut w, &adam.m_w1)?;
        write_f32_slice(&mut w, &adam.v_w1)?;
        write_f32_slice(&mut w, &adam.m_b1)?;
        write_f32_slice(&mut w, &adam.v_b1)?;
        write_f32_slice(&mut w, &adam.m_w_wdl)?;
        write_f32_slice(&mut w, &adam.v_w_wdl)?;
        write_f32_slice(&mut w, &adam.m_b_wdl)?;
        write_f32_slice(&mut w, &adam.v_b_wdl)?;
        write_f32_slice(&mut w, &adam.m_w_cp)?;
        write_f32_slice(&mut w, &adam.v_w_cp)?;
        w.write_all(&adam.m_b_cp.to_le_bytes())?;
        w.write_all(&adam.v_b_cp.to_le_bytes())?;
        w.flush()?;
    }
    fs::rename(&tmp, path)?;
    Ok(())
}

fn load_checkpoint(path: &Path, net: &mut Network, adam: &mut AdamState) -> io::Result<()> {
    let f = File::open(path)?;
    let mut r = BufReader::with_capacity(1 << 16, f);
    let mut magic = [0u8; 8];
    r.read_exact(&mut magic)?;
    if &magic != CKPT_MAGIC {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Invalid checkpoint magic",
        ));
    }
    let mut u64b = [0u8; 8];
    r.read_exact(&mut u64b)?;
    adam.step = u64::from_le_bytes(u64b);
    r.read_exact(&mut u64b)?;
    adam.total_positions = u64::from_le_bytes(u64b);
    r.read_exact(&mut u64b)?;
    adam.shards_done = u64::from_le_bytes(u64b);
    read_f32_slice(&mut r, &mut net.w1)?;
    read_f32_slice(&mut r, &mut net.b1)?;
    read_f32_slice(&mut r, &mut net.w_wdl)?;
    read_f32_slice(&mut r, &mut net.b_wdl)?;
    read_f32_slice(&mut r, &mut net.w_cp)?;
    let mut f32b = [0u8; 4];
    r.read_exact(&mut f32b)?;
    net.b_cp = f32::from_le_bytes(f32b);
    read_f32_slice(&mut r, &mut adam.m_w1)?;
    read_f32_slice(&mut r, &mut adam.v_w1)?;
    read_f32_slice(&mut r, &mut adam.m_b1)?;
    read_f32_slice(&mut r, &mut adam.v_b1)?;
    read_f32_slice(&mut r, &mut adam.m_w_wdl)?;
    read_f32_slice(&mut r, &mut adam.v_w_wdl)?;
    read_f32_slice(&mut r, &mut adam.m_b_wdl)?;
    read_f32_slice(&mut r, &mut adam.v_b_wdl)?;
    read_f32_slice(&mut r, &mut adam.m_w_cp)?;
    read_f32_slice(&mut r, &mut adam.v_w_cp)?;
    r.read_exact(&mut f32b)?;
    adam.m_b_cp = f32::from_le_bytes(f32b);
    r.read_exact(&mut f32b)?;
    adam.v_b_cp = f32::from_le_bytes(f32b);
    Ok(())
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn adam_update_slice(
    weights: &mut [f32],
    m: &mut [f32],
    v: &mut [f32],
    grads: &[f32],
    inv_bs: f32,
    lr: f32,
    bc1: f32,
    bc2: f32,
    wd: f32,
) {
    let step_lr = lr / bc1;
    let inv_bc2 = 1.0 / bc2.sqrt();
    for i in 0..weights.len() {
        let g = grads[i] * inv_bs;
        let mi = BETA1 * m[i] + (1.0 - BETA1) * g;
        let vi = BETA2 * v[i] + (1.0 - BETA2) * g * g;
        m[i] = mi;
        v[i] = vi;
        if wd > 0.0 {
            weights[i] *= 1.0 - lr * wd;
        }
        weights[i] -= step_lr * mi / (vi.sqrt() * inv_bc2 + EPS);
    }
}

fn apply_adam_batch(net: &mut Network, adam: &mut AdamState, g: &GradBuffers, bs: usize, lr: f32) {
    adam.step += 1;
    let t = adam.step as f32;
    let bc1 = 1.0 - BETA1.powf(t);
    let bc2 = 1.0 - BETA2.powf(t);
    let inv_bs = 1.0 / bs as f32;

    adam_update_slice(
        &mut net.w1,
        &mut adam.m_w1,
        &mut adam.v_w1,
        &g.w1,
        inv_bs,
        lr,
        bc1,
        bc2,
        1e-5,
    );
    adam_update_slice(
        &mut net.b1,
        &mut adam.m_b1,
        &mut adam.v_b1,
        &g.b1,
        inv_bs,
        lr,
        bc1,
        bc2,
        0.0,
    );
    adam_update_slice(
        &mut net.w_wdl,
        &mut adam.m_w_wdl,
        &mut adam.v_w_wdl,
        &g.w_wdl,
        inv_bs,
        lr,
        bc1,
        bc2,
        1e-5,
    );
    adam_update_slice(
        &mut net.b_wdl,
        &mut adam.m_b_wdl,
        &mut adam.v_b_wdl,
        &g.b_wdl,
        inv_bs,
        lr,
        bc1,
        bc2,
        0.0,
    );
    adam_update_slice(
        &mut net.w_cp,
        &mut adam.m_w_cp,
        &mut adam.v_w_cp,
        &g.w_cp,
        inv_bs,
        lr,
        bc1,
        bc2,
        1e-5,
    );
    let g_bcp = g.b_cp * inv_bs;
    adam.m_b_cp = BETA1 * adam.m_b_cp + (1.0 - BETA1) * g_bcp;
    adam.v_b_cp = BETA2 * adam.v_b_cp + (1.0 - BETA2) * g_bcp * g_bcp;
    net.b_cp -= (lr / bc1) * adam.m_b_cp / (adam.v_b_cp.sqrt() / bc2.sqrt() + EPS);
}

#[inline(always)]
fn accumulate_sample(
    net: &Network,
    g: &mut GradBuffers,
    active: &[u16],
    stm_cp: i16,
    hidden_act: &mut [f32; HIDDEN],
    hidden_grad: &mut [f32; HIDDEN],
) -> (f32, f32) {
    // 1. Single-pass forward: input -> hidden + ReLU
    hidden_act[..HIDDEN].copy_from_slice(&net.b1[..HIDDEN]);
    for &feat_idx in active {
        let base = (feat_idx as usize) * HIDDEN;
        for h in 0..HIDDEN {
            hidden_act[h] += net.w1[base + h];
        }
    }
    for act in hidden_act.iter_mut().take(HIDDEN) {
        if *act < 0.0 {
            *act = 0.0;
        }
    }

    // 2. WDL & CP heads
    let mut logits = [net.b_wdl[0], net.b_wdl[1], net.b_wdl[2]];
    for (c, logit) in logits.iter_mut().enumerate() {
        let base = c * HIDDEN;
        let mut s = 0.0f32;
        for (h, &act) in hidden_act.iter().enumerate() {
            s += net.w_wdl[base + h] * act;
        }
        *logit += s;
    }
    let mut cp_pred = net.b_cp;
    for h in 0..HIDDEN {
        cp_pred += net.w_cp[h] * hidden_act[h];
    }

    // 3. Soft WDL target from Stockfish centipawns (sigmoid scaling 400cp)
    let cp_f = stm_cp as f32;
    let p_win = 1.0 / (1.0 + (-cp_f / 400.0).exp());
    let draw_prob = 0.5 * (1.0 - (2.0 * p_win - 1.0).abs()).powi(2);
    let t0 = (p_win - 0.5 * draw_prob).clamp(0.0, 1.0);
    let t1 = draw_prob.clamp(0.0, 1.0);
    let t2 = (1.0 - t0 - t1).clamp(0.0, 1.0);
    let targets = [t0, t1, t2];

    let max_l = logits[0].max(logits[1]).max(logits[2]);
    let e0 = (logits[0] - max_l).exp();
    let e1 = (logits[1] - max_l).exp();
    let e2 = (logits[2] - max_l).exp();
    let sum_e = e0 + e1 + e2;
    let probs = [e0 / sum_e, e1 / sum_e, e2 / sum_e];

    let mut wdl_loss = 0.0f32;
    let mut wdl_grad = [0.0f32; 3];
    for c in 0..3 {
        wdl_loss -= targets[c] * probs[c].max(1e-7).ln();
        wdl_grad[c] = probs[c] - targets[c];
    }

    let cp_target = (cp_f / 400.0).clamp(-3.0, 3.0);
    let cp_diff = cp_pred - cp_target;
    let cp_loss = cp_diff * cp_diff;
    let cp_grad = 2.0 * cp_diff;

    // 4. Backward heads
    for c in 0..3 {
        g.b_wdl[c] += wdl_grad[c];
        let base = c * HIDDEN;
        for h in 0..HIDDEN {
            g.w_wdl[base + h] += wdl_grad[c] * hidden_act[h];
        }
    }
    g.b_cp += cp_grad;
    for h in 0..HIDDEN {
        g.w_cp[h] += cp_grad * hidden_act[h];
    }

    // 5. Backward hidden + sparse input layer
    for h in 0..HIDDEN {
        if hidden_act[h] > 0.0 {
            let mut hg = net.w_cp[h] * cp_grad;
            hg += net.w_wdl[h] * wdl_grad[0];
            hg += net.w_wdl[HIDDEN + h] * wdl_grad[1];
            hg += net.w_wdl[2 * HIDDEN + h] * wdl_grad[2];
            hidden_grad[h] = hg;
            g.b1[h] += hg;
        } else {
            hidden_grad[h] = 0.0;
        }
    }
    for &feat_idx in active {
        let base = (feat_idx as usize) * HIDDEN;
        for h in 0..HIDDEN {
            g.w1[base + h] += hidden_grad[h];
        }
    }

    (wdl_loss, cp_loss)
}

fn export_ly1(out_dir: &Path, net: &Network) -> io::Result<()> {
    let qnet = quantize(net);
    let bytes = qnet.to_ly1();
    let model_path = out_dir.join("model.ly1");
    let tmp = model_path.with_extension("tmp");
    fs::write(&tmp, &bytes)?;
    fs::rename(&tmp, &model_path)?;
    Ok(())
}

fn main() -> io::Result<()> {
    let args: Vec<String> = env::args().collect();
    let mut output_dir = String::from("stream_run");
    let mut lr: f32 = 0.0015;
    let mut batch_size: usize = 256;
    let mut time_budget_secs: u64 = 420;
    let mut max_positions: u64 = 0;
    let mut seed: u64 = 0x9e37_79b9_7f4a_7c15;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--output" if i + 1 < args.len() => {
                i += 1;
                output_dir = args[i].clone();
            }
            "--lr" if i + 1 < args.len() => {
                i += 1;
                lr = args[i].parse().unwrap_or(lr);
            }
            "--batch-size" if i + 1 < args.len() => {
                i += 1;
                batch_size = args[i].parse().unwrap_or(batch_size).max(1);
            }
            "--time-budget-secs" if i + 1 < args.len() => {
                i += 1;
                time_budget_secs = args[i].parse().unwrap_or(time_budget_secs);
            }
            "--max-positions" if i + 1 < args.len() => {
                i += 1;
                max_positions = args[i].parse().unwrap_or(max_positions);
            }
            "--seed" if i + 1 < args.len() => {
                i += 1;
                seed = args[i].parse().unwrap_or(seed);
            }
            _ => {}
        }
        i += 1;
    }

    let out_dir = Path::new(&output_dir);
    fs::create_dir_all(out_dir)?;
    let ckpt_path = out_dir.join("checkpoint.bin");

    let mut net = Network::new(NetworkConfig::default(), &mut SplitMix64::new(seed));
    let mut adam = AdamState::new();
    let resumed = if ckpt_path.exists() {
        load_checkpoint(&ckpt_path, &mut net, &mut adam)?;
        true
    } else {
        false
    };

    let mut grads = GradBuffers::new();
    let mut hidden_act = [0.0f32; HIDDEN];
    let mut hidden_grad = [0.0f32; HIDDEN];
    let mut feat_buf = [0u16; 36];
    let mut fen_buf = [0u8; 128];
    let mut meta_buf = [0u8; 3]; // cp: i16 LE, depth: u8

    let stdin = io::stdin();
    let mut reader = BufReader::with_capacity(1 << 16, stdin.lock());

    let start = Instant::now();
    let budget = Duration::from_secs(time_budget_secs);
    let mut seen_this_run: u64 = 0;
    let mut in_batch: usize = 0;
    let mut wdl_sum = 0.0f64;
    let mut cp_sum = 0.0f64;
    let mut first_loss_wdl: Option<f64> = None;
    let mut first_loss_cp: Option<f64> = None;
    let mut last_report = Instant::now();
    let mut hit_time_limit = false;

    let mut len_byte = [0u8; 1];
    loop {
        if start.elapsed() >= budget && time_budget_secs > 0 {
            hit_time_limit = true;
            break;
        }
        if max_positions > 0 && seen_this_run >= max_positions {
            break;
        }
        if reader.read_exact(&mut len_byte).is_err() {
            break;
        }
        let flen = len_byte[0] as usize;
        if flen == 0 || flen > fen_buf.len() {
            break;
        }
        if reader.read_exact(&mut fen_buf[..flen]).is_err() {
            break;
        }
        if reader.read_exact(&mut meta_buf).is_err() {
            break;
        }
        let stm_cp = i16::from_le_bytes([meta_buf[0], meta_buf[1]]);
        let feat_len = parse_fen_features(&fen_buf[..flen], &mut feat_buf);
        if feat_len == 0 {
            continue;
        }

        let (wl, cl) = accumulate_sample(
            &net,
            &mut grads,
            &feat_buf[..feat_len],
            stm_cp,
            &mut hidden_act,
            &mut hidden_grad,
        );
        wdl_sum += wl as f64;
        cp_sum += cl as f64;
        in_batch += 1;
        seen_this_run += 1;

        if in_batch >= batch_size {
            apply_adam_batch(&mut net, &mut adam, &grads, in_batch, lr);
            grads.clear();
            in_batch = 0;

            if first_loss_wdl.is_none() && seen_this_run >= (batch_size as u64 * 4).max(1) {
                first_loss_wdl = Some(wdl_sum / seen_this_run as f64);
                first_loss_cp = Some(cp_sum / seen_this_run as f64);
            }
            if last_report.elapsed() >= Duration::from_secs(15) {
                let elapsed = start.elapsed().as_secs_f64().max(0.001);
                let rate = seen_this_run as f64 / elapsed;
                eprintln!(
                    "[stream] seen={} total={} step={} wdl_loss={:.4} cp_loss={:.4} pos/s={:.0} elapsed={:.1}s",
                    seen_this_run,
                    adam.total_positions + seen_this_run,
                    adam.step,
                    wdl_sum / seen_this_run as f64,
                    cp_sum / seen_this_run as f64,
                    rate,
                    elapsed,
                );
                last_report = Instant::now();
            }
        }
    }

    if in_batch > 0 {
        apply_adam_batch(&mut net, &mut adam, &grads, in_batch, lr);
    }

    adam.total_positions += seen_this_run;
    adam.shards_done += 1;
    save_checkpoint(&ckpt_path, &net, &adam)?;
    export_ly1(out_dir, &net)?;

    let elapsed = start.elapsed().as_secs_f64().max(0.001);
    let avg_wdl = if seen_this_run > 0 {
        wdl_sum / seen_this_run as f64
    } else {
        0.0
    };
    let avg_cp = if seen_this_run > 0 {
        cp_sum / seen_this_run as f64
    } else {
        0.0
    };
    println!(
        r#"{{"resumed":{},"seen":{},"total_positions":{},"shards_done":{},"step":{},"avg_wdl_loss":{:.5},"avg_cp_loss":{:.5},"start_wdl_loss":{:.5},"start_cp_loss":{:.5},"pos_per_sec":{:.1},"elapsed_secs":{:.2},"time_limit":{}}}"#,
        resumed,
        seen_this_run,
        adam.total_positions,
        adam.shards_done,
        adam.step,
        avg_wdl,
        avg_cp,
        first_loss_wdl.unwrap_or(avg_wdl),
        first_loss_cp.unwrap_or(avg_cp),
        seen_this_run as f64 / elapsed,
        elapsed,
        hit_time_limit
    );
    Ok(())
}
