//! End-to-end tests for Lingyun Lichess Bot, FEN harvester, disk-cap pruning, and opening book.

use std::fs;
use std::path::PathBuf;

use lingyun::core::position::board::position::Position;
use lingyun::core::position::fen::parse as fen_parse;
use lingyun::search::table::Table;
use lingyun_lichess::book::OpeningBook;
use lingyun_lichess::config::BotConfig;
use lingyun_lichess::dataset::{DatasetSpooler, GameHarvester, RingDedupSet};
use lingyun_lichess::encode::base64_encode;
use lingyun_lichess::engine_bridge::{
    LoadedModel, STARTPOS_FEN, choose_move, compute_time_budget_ms, reconstruct_position,
};
use lingyun_lichess::json::parse_json;
use lingyun_training_core::dataset::{DatasetReader, GameResult};
use lingyun_training_core::network::model::SplitMix64;

#[test]
fn test_json_parser_and_base64() {
    let raw = r#"{"type":"gameFull","id":"abc123","white":{"id":"LingyunBot"},"black":{"id":"Stockfish"},"state":{"status":"started","moves":"e2e4 e7e5","wtime":180000,"btime":179500,"winc":2000,"binc":2000}}"#;
    let v = parse_json(raw).expect("valid json");
    assert_eq!(v.get_str("type"), Some("gameFull"));
    assert_eq!(
        v.get("white").and_then(|w| w.get_str("id")),
        Some("LingyunBot")
    );
    assert_eq!(
        v.get("state").and_then(|s| s.get_u64("wtime")),
        Some(180000)
    );
    assert_eq!(
        v.get("state").and_then(|s| s.get_str("moves")),
        Some("e2e4 e7e5")
    );

    // RFC 4648 base64 test vectors
    assert_eq!(base64_encode(b""), "");
    assert_eq!(base64_encode(b"f"), "Zg==");
    assert_eq!(base64_encode(b"fo"), "Zm8=");
    assert_eq!(base64_encode(b"foo"), "Zm9v");
    assert_eq!(base64_encode(b"foobar"), "Zm9vYmFy");
}

#[test]
fn test_opening_book_probes_legal_moves() {
    let book = OpeningBook::build();
    assert!(
        book.position_count() > 50,
        "book should index >50 positions"
    );
    let mut pos = Position::new();
    fen_parse(&mut pos, STARTPOS_FEN.as_bytes());
    let mut rng = SplitMix64::new(42);
    let mv = book
        .probe(&mut pos, &mut rng)
        .expect("startpos must be in book");
    assert!(["e2e4", "d2d4", "c2c4", "g1f3"].contains(&mv.as_str()));
}

#[test]
fn test_reconstruct_position_and_reject_illegal() {
    let (pos, ply) = reconstruct_position(None, "e2e4 e7e5 g1f3 b8c6 f1b5 a7a6").unwrap();
    assert_eq!(ply, 6);
    assert_eq!(pos.turn, 0); // White to move

    // Illegal move must return Err instead of silently desyncing
    assert!(reconstruct_position(None, "e2e4 e7e5 e1e8").is_err());
}

#[test]
fn test_lag_proof_time_management() {
    // Normal 3+2 blitz
    let t_normal = compute_time_budget_ms(180_000, 2_000, 10, 450);
    assert!((2_000..=15_000).contains(&t_normal));

    // Panic mode (<5s remaining): stays ultra-fast to never flag
    let t_panic = compute_time_budget_ms(2_000, 0, 40, 450);
    assert!(t_panic <= 350);

    // Extreme low time (<overhead): returns minimal instant budget
    let t_critical = compute_time_budget_ms(300, 0, 60, 450);
    assert_eq!(t_critical, 25);
}

#[test]
fn test_choose_move_in_process() {
    let (mut pos, _) = reconstruct_position(None, "e2e4 e7e5 g1f3 b8c6").unwrap();
    let mut table = Table::new();
    let model = LoadedModel::psqt_only();
    let mut rng = SplitMix64::new(7);
    let decision = choose_move(&mut pos, &mut table, &model, None, 80, 2, &mut rng)
        .expect("must return legal move");
    assert!(decision.uci.len() == 4 || decision.uci.len() == 5);
    assert!(!decision.from_book);
}

#[test]
fn test_dataset_harvester_dedup_hard_mining_and_disk_cap() {
    let mut dedup = RingDedupSet::new(1024);
    assert!(dedup.insert_if_new(111));
    assert!(!dedup.insert_if_new(111)); // duplicate rejected
    assert!(dedup.insert_if_new(222));

    let tmp_dir = PathBuf::from(format!(
        "{}/lingyun_lichess_test_{}",
        std::env::temp_dir().display(),
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&tmp_dir);

    let cfg = BotConfig {
        lichess_token: "dummy".into(),
        spool_dir: tmp_dir.to_string_lossy().into_owned(),
        upload_every_games: 1,
        upload_every_records: 50,
        max_local_mb: 1,
        hf_token: String::new(), // offline test
        ..BotConfig::default()
    };

    let mut spooler = DatasetSpooler::from_config(&cfg).unwrap();
    let mut gh = GameHarvester::new("game01".into(), 2, 1500, 150);

    let (p1, _) = reconstruct_position(None, "e2e4 e7e5 g1f3").unwrap();
    let (p2, _) = reconstruct_position(None, "e2e4 e7e5 g1f3 b8c6").unwrap();
    let (p3, _) = reconstruct_position(None, "e2e4 e7e5 g1f3 b8c6 f1b5").unwrap();

    gh.observe_position(&p1, 3, 25, false);
    gh.observe_position(&p2, 4, 210, false); // +185cp swing -> tagged as hard position!
    gh.observe_position(&p3, 5, 220, false);

    let (gid, positions) = gh.finish(GameResult::WhiteWin);
    assert_eq!(positions.len(), 3);
    assert!(positions[1].is_hard_swing);

    spooler.ingest_game(&gid, positions);
    assert_eq!(spooler.stats.games_ingested, 1);
    assert_eq!(spooler.stats.positions_kept, 3);
    assert_eq!(spooler.stats.hard_positions_mined, 1);
    assert_eq!(spooler.stats.shards_flushed, 1);

    // Verify KMRCDS01 binary shard reads back cleanly
    let bin_file = fs::read_dir(&tmp_dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .find(|p| p.extension().and_then(|s| s.to_str()) == Some("bin"))
        .expect("flushed .bin shard must exist");
    let reader = DatasetReader::open(&bin_file).expect("valid KMRCDS01 shard");
    let recs: Vec<_> = reader.collect();
    assert_eq!(recs.len(), 3);
    assert_eq!(recs[0].game_result, GameResult::WhiteWin as u8);

    let _ = fs::remove_dir_all(&tmp_dir);
}
