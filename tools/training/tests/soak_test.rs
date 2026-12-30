//! Sustained Lingyun + Merlin training soak test:
//! - 30-epoch training with Cosine+Warmup LR, EMA shadow weights, and hard-position oversampling
//! - Live MerlinOrchestrator anomaly & snapshot integrity verification
//! - 1-byte snapshot corruption fallback recovery

use std::env;
use std::fs;
use std::time::Instant;

use lingyun_training::{RunConfig, run};
use lingyun_training_core::dataset::write::DatasetWriter;
use lingyun_training_core::dataset::{GameResult, Record};
use merlin::safety_gate::{IntegrityTier, SnapshotSafetyGate};

const SAMPLE_FENS: [&str; 8] = [
    "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
    "rnbqkbnr/pp1ppppp/8/2p5/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2",
    "rnbqkbnr/pp1ppppp/8/2p5/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2",
    "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
    "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
    "r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 7",
    "8/5pk1/6p1/3P4/8/6P1/5PK1/8 w - - 0 40",
    "4r1k1/5ppp/8/8/8/8/5PPP/4R1K1 w - - 0 35",
];

fn make_record(idx: usize) -> Record {
    let mut rec = Record::new();
    let fen = SAMPLE_FENS[idx % SAMPLE_FENS.len()].as_bytes();
    let n = fen.len().min(rec.fen.len());
    rec.fen[..n].copy_from_slice(&fen[..n]);
    rec.key = 0x9E37_79B9_7F4A_7C15_u64.wrapping_mul((idx + 1) as u64);
    rec.score_cp = ((idx as i32 % 17) - 8) * 25;
    rec.side_to_move = (idx % 2) as u8;
    rec.game_result = match idx % 3 {
        0 => GameResult::WhiteWin as u8,
        1 => GameResult::Draw as u8,
        _ => GameResult::BlackWin as u8,
    };
    rec.ply = (idx % 40) as u8;
    rec
}

#[test]
fn soak_lingyun_merlin_30_epochs_ema_cosine_hard_oversampling() {
    let t0 = Instant::now();
    let root = env::temp_dir().join(format!("lingyun_train_soak_{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    let data_dir = root.join("dataset");
    let hard_dir = root.join("hard");
    let out_dir = root.join("output");
    fs::create_dir_all(&data_dir).unwrap();
    fs::create_dir_all(&hard_dir).unwrap();
    fs::create_dir_all(&out_dir).unwrap();

    // 1. Generate 512 realistic KMRCDS01 records
    let shard_path = data_dir.join("soak_shard_000.bin");
    let mut writer = DatasetWriter::new(&shard_path).unwrap();
    for i in 0..512usize {
        writer.write_record(&make_record(i)).unwrap();
    }
    assert_eq!(writer.finish().unwrap(), 512);

    // 2. Write 32 hard-position JSONL entries (from simulated Lichess eval swings)
    let mut jsonl = String::new();
    for i in 0..32usize {
        let fen = SAMPLE_FENS[i % SAMPLE_FENS.len()];
        let cp = if i % 2 == 0 { 180 } else { -160 };
        jsonl.push_str(&format!(
            "{{\"game_id\":\"soak{i}\",\"ply\":{},\"score_cp\":{cp},\"delta_cp\":260,\"fen\":\"{fen}\"}}\n",
            12 + (i % 20)
        ));
    }
    fs::write(hard_dir.join("hard_positions.jsonl"), jsonl).unwrap();

    // 3. Run full 30-epoch Lingyun+Merlin soak training
    let cfg = RunConfig {
        dataset_dir: data_dir.to_string_lossy().into_owned(),
        hard_dataset_dir: Some(hard_dir.to_string_lossy().into_owned()),
        output_dir: out_dir.to_string_lossy().into_owned(),
        epochs: 30,
        learning_rate: 0.015,
        batch_size: 64,
        holdout_fraction: 0.15,
        seed: 0x50A4_2026_u64,
        enable_merlin: true,
        merlin_shadow: false,
        use_cosine_lr: true,
        ema_decay: 0.99,
        prune_shards_after_load: false,
    };
    run(&cfg).expect("30-epoch Lingyun+Merlin soak run must succeed");

    // 4. Verify exported LY1 model header and epoch.jsonl
    let model_path = out_dir.join("model.ly1");
    let model_bytes = fs::read(&model_path).expect("model.ly1 must be written");
    assert!(model_bytes.len() > 64);
    // Jalur training ini menghasilkan format compact legacy; validator engine kini HM16-only.
    assert_eq!(&model_bytes[..3], b"LY1");
    assert_eq!(model_bytes.len(), lingyun::nn::model::LY_FILE_LEN);
    let metrics_lines = fs::read_to_string(out_dir.join("epoch.jsonl"))
        .unwrap()
        .lines()
        .count();
    assert_eq!(metrics_lines, 30);

    // 5. Verify Merlin SnapshotSafetyGate recovers from 1-byte corruption inside soak dir
    let snap_dir = out_dir.join("merlin_soak_snaps");
    let mut gate = SnapshotSafetyGate::new(&snap_dir, 4).unwrap();
    gate.save_snapshot("ep10", 10, 1, &model_bytes, IntegrityTier::DiskSha256)
        .unwrap();
    let rec2 = gate
        .save_snapshot("ep20", 20, 1, &model_bytes, IntegrityTier::DiskSha256)
        .unwrap();
    let mut raw = fs::read(&rec2.path).unwrap();
    let mid = raw.len() / 2;
    raw[mid] ^= 0xFF;
    fs::write(&rec2.path, raw).unwrap();

    let recovered = gate.load_latest_valid().unwrap().unwrap();
    assert!(recovered.fell_back_from_corrupt);
    assert_eq!(recovered.slot_name, "ep10");
    assert_eq!(recovered.payload, model_bytes);

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
    println!(
        "[SOAK-TRAINING] PASS: 30 epochs + 512 KMRCDS01 + 32x2 hard JSONL + EMA + CosineLR + Merlin + 1-byte corrupt fallback | model={} bytes | elapsed={elapsed_ms:.1} ms",
        model_bytes.len()
    );
    let _ = fs::remove_dir_all(&root);
}
