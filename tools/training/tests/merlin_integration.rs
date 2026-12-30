//! End-to-end integration test verifying Lingyun training orchestrated by Merlin v2.4.

use std::fs;
use std::path::PathBuf;

use lingyun_training::{RunConfig, run};
use lingyun_training_core::dataset::write::DatasetWriter;
use lingyun_training_core::dataset::{GameResult, Record};

#[test]
fn test_lingyun_training_with_merlin_orchestrator_end_to_end() {
    let base = PathBuf::from(format!(
        "{}/lingyun_merlin_e2e_{}",
        std::env::temp_dir().display(),
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&base);
    let ds_dir = base.join("dataset");
    let out_dir = base.join("out");
    fs::create_dir_all(&ds_dir).unwrap();

    // Write a tiny valid KMRCDS01 binary shard
    let shard_path = ds_dir.join("sample_0001.bin");
    let mut writer = DatasetWriter::new(&shard_path).unwrap();
    let fens = [
        "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
        "rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2",
        "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
        "r1bqkbnr/pppp1ppp/2n5/1B2p3/4P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3",
        "r1bqkbnr/1ppp1ppp/p1n5/1B2p3/4P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 0 4",
        "r1bqkbnr/1ppp1ppp/p1n5/4p3/B3P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 1 4",
    ];
    for i in 0..24usize {
        let f = fens[i % fens.len()].as_bytes();
        let mut fen = [0u8; 96];
        fen[..f.len()].copy_from_slice(f);
        let rec = Record {
            key: (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15),
            fen,
            score_cp: ((i as i32 % 5) - 2) * 35,
            side_to_move: (i % 2) as u8,
            game_result: match i % 3 {
                0 => GameResult::WhiteWin as u8,
                1 => GameResult::Draw as u8,
                _ => GameResult::BlackWin as u8,
            },
            ply: (8 + i) as u8,
            move_uci: [0; 8],
            pv_line: [0; 32],
            nodes: 0,
            depth: 0,
            time_ms: 0,
            mate_score: 0,
            game_id: 1,
            clock_ms: 600_000,
            _pad: [0; 2],
        };
        writer.write_record(&rec).unwrap();
    }
    writer.finish().unwrap();

    let cfg = RunConfig {
        dataset_dir: ds_dir.to_string_lossy().into_owned(),
        output_dir: out_dir.to_string_lossy().into_owned(),
        epochs: 3,
        learning_rate: 0.002,
        batch_size: 8,
        holdout_fraction: 0.2,
        seed: 42,
        enable_merlin: true,
        merlin_shadow: false,
        prune_shards_after_load: true,
        ..RunConfig::default()
    };

    run(&cfg).expect("Lingyun + Merlin training run must succeed");

    // Verify outputs exist
    assert!(
        out_dir.join("model.ly1").exists(),
        "model.ly1 must be produced"
    );
    assert!(
        out_dir.join("manifest.json").exists(),
        "manifest.json must be produced"
    );
    assert!(
        out_dir.join("epoch.jsonl").exists(),
        "epoch.jsonl must be produced"
    );
    assert!(
        out_dir.join("merlin/experience.db").exists(),
        "Merlin SQLite WAL DB must exist"
    );
    // Verify disk-saving shard pruning removed the input shard
    assert!(
        !shard_path.exists(),
        "shard should be pruned when prune_shards_after_load=true"
    );

    let _ = fs::remove_dir_all(&base);
}
