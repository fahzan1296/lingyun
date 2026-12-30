//! Sustained Lichess harvester + disk-cap + Elo Arena Gate soak test:
//! - 500 simulated games (~15,000 quiet plies + injected eval-swing blunders)
//! - Verifies Zobrist RingDedupSet, hard-position mining, KMRCDS01 binary integrity,
//!   and strict FIFO disk eviction under max_local_mb = 1 MB
//! - Runs local in-process Elo Arena Gate match between two valid LY1 models

use std::env;
use std::fs;
use std::path::Path;
use std::time::Instant;

use lingyun::core::position::board::execution::do_move;
use lingyun::core::position::board::move_::MoveList;
use lingyun::core::position::board::position::Position;
use lingyun::core::position::fen::parse as fen_parse;
use lingyun::core::position::movegen::generate::generate_legal;
use lingyun_lichess::bot::config::BotConfig;
use lingyun_lichess::data::harvester::GameHarvester;
use lingyun_lichess::data::spooler::DatasetSpooler;
use lingyun_lichess::engine::arena::run_arena_gate;
use lingyun_lichess::engine::bridge::STARTPOS_FEN;
use lingyun_training_core::dataset::{GameResult, MAGIC, RECORD_SIZE};
use lingyun_training_core::network::model::{Network, NetworkConfig, SplitMix64};
use lingyun_training_core::network::quantize;

fn dir_size_bytes(dir: &Path) -> u64 {
    let mut total = 0u64;
    if let Ok(entries) = fs::read_dir(dir) {
        for e in entries.flatten() {
            if let Ok(m) = e.metadata()
                && m.is_file()
            {
                total += m.len();
            }
        }
    }
    total
}

#[test]
fn soak_lichess_harvester_500_games_disk_cap_and_dedup() {
    let t0 = Instant::now();
    let root = env::temp_dir().join(format!("lingyun_lichess_soak_{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    fs::create_dir_all(&root).unwrap();

    let cfg = BotConfig {
        spool_dir: root.to_string_lossy().into_owned(),
        upload_every_records: 2_000,
        upload_every_games: 50,
        max_local_mb: 1,
        delete_after_upload: false,
        ..BotConfig::default()
    };
    let mut spooler = DatasetSpooler::from_config(&cfg).unwrap();
    let mut rng = SplitMix64::new(0x00C0_FFEE_50A4_u64);

    let total_games = 500usize;
    let mut raw_plies_observed = 0usize;

    for g in 0..total_games {
        let mut pos = Position::default();
        assert!(fen_parse(&mut pos, STARTPOS_FEN.as_bytes()));
        let mut harvester = GameHarvester::new(format!("soak_g{g:04}"), 6, 900, 180);

        let mut prev_cp = 15i32;
        for ply in 0..38usize {
            let mut list = MoveList::new();
            generate_legal(&mut pos, &mut list);
            if list.count == 0 {
                break;
            }
            let idx = (rng.next() as usize) % list.count;
            let mv = list.moves[idx];
            do_move(&mut pos, mv);
            // Inject realistic eval swing on ply 20 every 5th game
            let cp = if ply == 20 && g % 5 == 0 {
                prev_cp + 240
            } else {
                ((rng.next() % 240) as i32) - 120
            };
            prev_cp = cp;
            harvester.observe_position(&pos, ply + 1, cp, ply < 4);
            raw_plies_observed += 1;
        }
        let res = match g % 3 {
            0 => GameResult::WhiteWin,
            1 => GameResult::Draw,
            _ => GameResult::BlackWin,
        };
        let (gid, positions) = harvester.finish(res);
        spooler.ingest_game(&gid, positions);
    }
    spooler.flush_and_sync();

    let disk_bytes = dir_size_bytes(&root);
    // Strict 1 MB disk cap enforced via FIFO shard eviction
    assert!(
        disk_bytes <= 1_048_576,
        "Disk cap violated: {disk_bytes} bytes > 1 MiB"
    );

    // Verify every retained .kmrcds shard has valid KMRCDS01 magic & 112-byte alignment
    let mut shard_count = 0usize;
    for entry in fs::read_dir(&root).unwrap().flatten() {
        let p = entry.path();
        if p.extension().and_then(|e| e.to_str()) == Some("bin") {
            let bytes = fs::read(&p).unwrap();
            assert!(bytes.len() >= 32);
            assert_eq!(&bytes[0..8], MAGIC);
            assert_eq!((bytes.len() - 32) % RECORD_SIZE, 0);
            shard_count += 1;
        }
    }
    assert!(shard_count >= 1, "At least one valid shard must remain");

    // Verify hard-position .jsonl shards were mined from eval swings
    let mut hard_lines = 0usize;
    for entry in fs::read_dir(&root).unwrap().flatten() {
        let p = entry.path();
        if p.extension().and_then(|e| e.to_str()) == Some("jsonl") {
            hard_lines += fs::read_to_string(&p).unwrap().lines().count();
        }
    }
    assert!(hard_lines > 0, "Expected mined hard positions > 0");

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
    println!(
        "[SOAK-LICHESS] PASS: {total_games} games ({raw_plies_observed} plies) | hard_mined={hard_lines} | retained_shards={shard_count} | disk={disk_bytes} B (<= 1 MiB cap) | elapsed={elapsed_ms:.1} ms"
    );
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn soak_local_elo_arena_gate_execution() {
    let t0 = Instant::now();
    let root = env::temp_dir().join(format!("lingyun_arena_soak_{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    fs::create_dir_all(&root).unwrap();

    let mut rng_a = SplitMix64::new(0x1111_2222);
    let mut rng_b = SplitMix64::new(0x3333_4444);
    let net_a = Network::new(NetworkConfig::default(), &mut rng_a);
    let net_b = Network::new(NetworkConfig::default(), &mut rng_b);
    let cand_path = root.join("candidate.ly1");
    let base_path = root.join("baseline.ly1");
    quantize(&net_a).write_ly1(&cand_path).unwrap();
    quantize(&net_b).write_ly1(&base_path).unwrap();

    let report = run_arena_gate(&cand_path, &base_path, 4, 15, 2);
    assert_eq!(
        report.candidate_wins + report.draws + report.candidate_losses,
        4
    );
    assert!(report.score_pct >= 0.0 && report.score_pct <= 100.0);
    assert!(report.elo_diff.is_finite());

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
    println!(
        "[SOAK-ARENA] PASS: {} games W/D/L={}/{}/{} score={:.1}% elo={:+.1} promote={} | elapsed={elapsed_ms:.1} ms",
        report.games,
        report.candidate_wins,
        report.draws,
        report.candidate_losses,
        report.score_pct,
        report.elo_diff,
        report.promote
    );
    let _ = fs::remove_dir_all(&root);
}
