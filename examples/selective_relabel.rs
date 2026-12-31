//! Selective Re-labeling (Hard-Example Mining) + Quiet-Stability Filtering + Correction History.
//!
//! Membaca `fen\tstm_cp\tdepth\tbest_move` dari stdin (tanpa self-play), lalu:
//! 1. Hard-Example Mining: pilih posisi di mana `|static_eval - orig_cp| >= min_err`.
//! 2. Quiet-Stability Filtering: saring posisi skak, tajam, capture/promo, atau ayunan qsearch-search besar.
//! 3. Re-label selektif dengan pencarian Lingyun (`search_with_eval`) dan catat Pawn-Hash Correction History.

use std::fs::{self, File};
use std::io::{BufRead, BufWriter, Write, stdin};
use std::time::Instant;

use lingyun::core::position::board::move_ as mv;
use lingyun::core::position::board::position::Position;
use lingyun::core::position::fen::parse as fen_parse;
use lingyun::core::types::types::*;
use lingyun::nn::accum::FinnyTable;
use lingyun::nn::eval::evaluate_cascade;
use lingyun::nn::model::{LyModel, load_into};
use lingyun::search::negamax::node::SearchCtx;
use lingyun::search::negamax::path::Path;
use lingyun::search::negamax::quiescence::{Q_SHARP_THRESH, quiescence};
use lingyun::search::negamax::search_with_eval;
use lingyun::search::table::Table;
use lingyun::search::types::{SearchLimits, SearchStats};

const CORR_SIZE: usize = 4096;
const CORR_LIMIT: i32 = 64;
const CORR_SCALE: i32 = 16;
const CORR_ENTRY_LIMIT: i32 = CORR_LIMIT * CORR_SCALE;

fn never_stop() -> bool {
    false
}

#[inline(always)]
fn pawn_corr_idx(pos: &Position) -> usize {
    let h = pos.by_piece[0].wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ pos.by_piece[6].wrapping_mul(0xBF58_476D_1CE4_E5B9);
    ((h ^ (h >> 32)) as usize) & (CORR_SIZE - 1)
}

fn format_uci(m: u16) -> String {
    let mut buf = [0u8; 6];
    let len = mv::move_to_uci(m, &mut buf);
    String::from_utf8_lossy(&buf[..len]).into_owned()
}

struct Cfg {
    model_path: String,
    out_path: String,
    min_err: i32,
    max_cp: i32,
    max_q_swing: i32,
    search_depth: u32,
    nodes_max: u64,
    max_keep: usize,
}

fn parse_cfg() -> Cfg {
    let args: Vec<String> = std::env::args().collect();
    let mut cfg = Cfg {
        model_path: String::new(),
        out_path: String::new(),
        min_err: 120,
        max_cp: 1200,
        max_q_swing: 100,
        search_depth: 8,
        nodes_max: 25_000,
        max_keep: 10_000,
    };
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--model" if i + 1 < args.len() => {
                i += 1;
                cfg.model_path = args[i].clone();
            }
            "--out" if i + 1 < args.len() => {
                i += 1;
                cfg.out_path = args[i].clone();
            }
            "--min-err" if i + 1 < args.len() => {
                i += 1;
                cfg.min_err = args[i].parse().unwrap_or(cfg.min_err);
            }
            "--max-cp" if i + 1 < args.len() => {
                i += 1;
                cfg.max_cp = args[i].parse().unwrap_or(cfg.max_cp);
            }
            "--max-q-swing" if i + 1 < args.len() => {
                i += 1;
                cfg.max_q_swing = args[i].parse().unwrap_or(cfg.max_q_swing);
            }
            "--depth" if i + 1 < args.len() => {
                i += 1;
                cfg.search_depth = args[i].parse().unwrap_or(cfg.search_depth);
            }
            "--nodes" if i + 1 < args.len() => {
                i += 1;
                cfg.nodes_max = args[i].parse().unwrap_or(cfg.nodes_max);
            }
            "--max-keep" if i + 1 < args.len() => {
                i += 1;
                cfg.max_keep = args[i].parse().unwrap_or(cfg.max_keep);
            }
            _ => {}
        }
        i += 1;
    }
    assert!(!cfg.model_path.is_empty(), "--model required");
    assert!(!cfg.out_path.is_empty(), "--out required");
    cfg
}

fn main() {
    let cfg = parse_cfg();
    let bytes = fs::read(&cfg.model_path).expect("failed to read model");
    let mut model = Box::new(LyModel::empty());
    assert!(load_into(&bytes, &mut model), "invalid .ly1 model");

    let table = Table::with_mb(16);
    let mut finny = Box::new(FinnyTable::new());
    let mut pawn_corr = Box::new([[0i16; CORR_SIZE]; 2]);
    let mut spare_corr = Box::new([[0i16; CORR_SIZE]; 2]);
    let mut writer = BufWriter::new(File::create(&cfg.out_path).expect("failed to create output"));

    let (mut scanned, mut mined, mut quiet_ok, mut unstable_drop) =
        (0usize, 0usize, 0usize, 0usize);
    let (mut sum_err_raw, mut sum_err_corr, mut sum_err_search) = (0i64, 0i64, 0i64);
    let mut pos = Position::new();

    for line in stdin().lock().lines() {
        let Ok(line) = line else { break };
        let mut parts = line.split('\t');
        let (Some(fen), Some(cp_s), Some(depth_s)) = (parts.next(), parts.next(), parts.next())
        else {
            continue;
        };
        let orig_best = parts.next().unwrap_or("");
        let Ok(orig_cp) = cp_s.parse::<i32>() else {
            continue;
        };
        let orig_depth = depth_s.parse::<u8>().unwrap_or(0);
        if orig_cp.abs() > cfg.max_cp {
            continue;
        }
        if !fen_parse(&mut pos, fen.as_bytes()) {
            continue;
        }
        scanned += 1;
        if pos.in_check() {
            continue;
        }

        // Tahap 1: Hard-Example Mining berdasarkan selisih evaluasi statis vs label acuan.
        let ev = evaluate_cascade(&model, &mut finny, &pos, -SCORE_INF, SCORE_INF, 0, 0);
        if ev.sharpness >= Q_SHARP_THRESH {
            continue;
        }
        let err_raw = (ev.eval - orig_cp).abs();
        if err_raw < cfg.min_err {
            continue;
        }
        mined += 1;

        // Tahap 2: Quiet-Stability Filter (qsearch vs static_eval) tanpa clone 16 KiB per posisi.
        let q_corr = std::mem::replace(&mut pawn_corr, spare_corr);
        let q_score = {
            let mut stats = SearchStats::new();
            let mut path = Path::new();
            path.seed_from_position(&pos);
            let start = Instant::now();
            let mut ctx = SearchCtx {
                table: &table,
                stats: &mut stats,
                path: &mut path,
                model: &model,
                finny: &mut finny,
                nodes_max: 2_000,
                time_start: start,
                time_limit_ms: 0,
                stop: never_stop,
                stopped: FALSE,
                root_side: pos.turn,
                contempt: 0,
                killer_moves: [[0; 2]; 128],
                history: [[[0; 64]; 64]; 2],
                cont_hist: Box::new([]),
                countermove: [[0; 64]; 64],
                eval_stack: [-SCORE_INF; 128],
                prev_ch_stack: [u16::MAX; 128],
                pawn_corr: q_corr,
            };
            let sc = quiescence(&mut pos, -SCORE_INF, SCORE_INF, 0, 0, &mut ctx);
            let back = ctx.pawn_corr;
            (sc, back)
        };
        spare_corr = std::mem::replace(&mut pawn_corr, q_score.1);
        let q_score = q_score.0;
        if (q_score - ev.eval).abs() > cfg.max_q_swing {
            unstable_drop += 1;
            continue;
        }

        // Tahap 3: Re-label selektif dengan pencarian Lingyun.
        let limits = SearchLimits {
            depth_max: cfg.search_depth,
            nodes_max: cfg.nodes_max,
            contempt: 0,
            ..SearchLimits::new()
        };
        let mut stats = SearchStats::new();
        let res = search_with_eval(
            &mut pos, &limits, never_stop, &table, &mut stats, &model, &mut finny,
        );
        if res.best_move == 0
            || res.best_move == mv::FLAG_NONE
            || mv::is_capture(res.best_move)
            || mv::is_promo(res.best_move)
            || (res.score - q_score).abs() > cfg.max_q_swing
            || res.score.abs() >= SCORE_INF - 1000
        {
            unstable_drop += 1;
            continue;
        }

        // Tahap 4: Pembaruan Pawn-Structure Hash Correction History.
        let side = pos.turn as usize;
        let pi = pawn_corr_idx(&pos);
        let corr_before = (pawn_corr[side][pi] as i32 / CORR_SCALE).clamp(-CORR_LIMIT, CORR_LIMIT);
        let eval_corr = ev.eval + corr_before;
        let diff = res.score - ev.eval;
        let weight = (res.depth.min(10) as i32 + 1) * 3;
        let target = (diff * CORR_SCALE).clamp(-CORR_ENTRY_LIMIT, CORR_ENTRY_LIMIT);
        let cur = pawn_corr[side][pi] as i32;
        let next = ((cur * (256 - weight) + target * weight) / 256)
            .clamp(-CORR_ENTRY_LIMIT, CORR_ENTRY_LIMIT);
        pawn_corr[side][pi] = next as i16;
        let corr_after = (next / CORR_SCALE).clamp(-CORR_LIMIT, CORR_LIMIT);

        let err_corr = (eval_corr - orig_cp).abs();
        let err_search = (res.score - orig_cp).abs();
        sum_err_raw += err_raw as i64;
        sum_err_corr += err_corr as i64;
        sum_err_search += err_search as i64;
        quiet_ok += 1;

        let uci = format_uci(res.best_move);
        let _ = writeln!(
            writer,
            "{{\"fen\":\"{fen}\",\"orig_cp\":{orig_cp},\"orig_depth\":{orig_depth},\"orig_best\":\"{orig_best}\",\"static_eval\":{},\"corr_before\":{corr_before},\"corr_after\":{corr_after},\"q_score\":{q_score},\"relabel_cp\":{},\"relabel_depth\":{},\"relabel_best\":\"{uci}\",\"pawn_bucket\":{pi},\"err_raw\":{err_raw},\"err_corr\":{err_corr},\"err_search\":{err_search}}}",
            ev.eval, res.score, res.depth
        );
        if quiet_ok >= cfg.max_keep {
            break;
        }
    }
    let _ = writer.flush();

    let n = quiet_ok.max(1) as f64;
    eprintln!(
        "SUMMARY scanned={scanned} mined={mined} quiet_ok={quiet_ok} unstable_drop={unstable_drop} \
         mae_raw={:.1} mae_corr={:.1} mae_relabel={:.1}",
        sum_err_raw as f64 / n,
        sum_err_corr as f64 / n,
        sum_err_search as f64 / n
    );
}
