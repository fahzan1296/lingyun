use std::env;
use std::path::Path;
use std::process;

use lingyun_lichess::arena::run_arena_gate;
use lingyun_lichess::bot::config::BotConfig;
use lingyun_lichess::bot::run_bot;
use lingyun_lichess::engine::selfplay::{SelfplayConfig, play_selfplay_game};
use lingyun_training_core::dataset::write::DatasetWriter;

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.iter().any(|a| a == "--help" || a == "-h") {
        print_help();
        return;
    }

    // Optional local Elo Arena Gate mode: compare candidate vs baseline before promoting to Lichess
    if let Some(pos) = args.iter().position(|a| a == "--arena") {
        if pos + 2 >= args.len() {
            eprintln!(
                "Usage: lingyun-lichess --arena <candidate_model> <baseline_model> [--arena-games N]"
            );
            process::exit(1);
        }
        let cand = Path::new(&args[pos + 1]);
        let base = Path::new(&args[pos + 2]);
        let games = args
            .iter()
            .position(|a| a == "--arena-games")
            .and_then(|i| args.get(i + 1))
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(10);
        let mt = args
            .iter()
            .position(|a| a == "--arena-ms")
            .and_then(|i| args.get(i + 1))
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(40);
        let rep = run_arena_gate(cand, base, games, mt, 3);
        println!(
            "[arena] games={} W/D/L={}/{}/{} score={:.1}% elo={:+.1} promote={}",
            rep.games,
            rep.candidate_wins,
            rep.draws,
            rep.candidate_losses,
            rep.score_pct,
            rep.elo_diff,
            rep.promote
        );
        process::exit(if rep.promote { 0 } else { 2 });
    }

    // Engine-vs-engine selfplay: generate a detailed KMRCDS01 dataset (.bin)
    if let Some(pos) = args.iter().position(|a| a == "--selfplay") {
        if pos + 2 >= args.len() {
            eprintln!(
                "Usage: lingyun-lichess --selfplay <model_a> <model_b> [--games N] [--movetime-ms N] [--output file.bin]"
            );
            process::exit(1);
        }
        let model_a_path = Path::new(&args[pos + 1]);
        let model_b_path = Path::new(&args[pos + 2]);
        let games = args
            .iter()
            .position(|a| a == "--games")
            .and_then(|i| args.get(i + 1))
            .and_then(|s| s.parse::<u32>().ok())
            .unwrap_or(4);
        let movetime_ms = args
            .iter()
            .position(|a| a == "--movetime-ms")
            .and_then(|i| args.get(i + 1))
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(40);
        let output = args
            .iter()
            .position(|a| a == "--output")
            .and_then(|i| args.get(i + 1))
            .map(Path::new)
            .unwrap_or_else(|| Path::new("selfplay_output.bin"));

        let model_a = lingyun_lichess::engine::bridge::LoadedModel::from_file(model_a_path);
        let model_b = lingyun_lichess::engine::bridge::LoadedModel::from_file(model_b_path);
        let book = lingyun_lichess::engine::book::OpeningBook::build();
        let cfg = SelfplayConfig {
            movetime_ms,
            ..Default::default()
        };

        let mut writer = DatasetWriter::new(output).expect("failed to create dataset writer");

        for g in 0..games.max(1) {
            let res = play_selfplay_game(g + 1, &model_a, &model_b, &book, cfg, &mut writer)
                .expect("selfplay game failed");
            eprintln!(
                "[selfplay] game={} plies={} positions={} result={:?}",
                res.game_id, res.plies, res.positions, res.result
            );
        }
        let count = writer.finish().expect("failed to finish dataset writer");
        eprintln!(
            "[selfplay] done: games={} total_records={} output={:?}",
            games.max(1),
            count,
            output.display()
        );
        return;
    }

    let cfg = match BotConfig::load_from_args(&args) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("Configuration error: {e}");
            print_help();
            process::exit(1);
        }
    };

    if let Err(e) = run_bot(cfg) {
        eprintln!("Bot exited with error: {e}");
        process::exit(1);
    }
}

fn print_help() {
    println!("Lingyun + Merlin Unified Lichess Bot, Elo Arena Gate & Dataset Harvester");
    println!("Usage: lingyun-lichess [options]");
    println!(
        "  --arena <cand> <base>         Run local Elo Arena Gate (exit 0 if promote, 2 otherwise)"
    );
    println!("  --arena-games <n>             Games for local arena match (default: 10)");
    println!("  --env <path>                  Env file path (default: config/lichess.env)");
    println!("  --token <lip_...>             Lichess Bot API token (or LICHESS_BOT_TOKEN env)");
    println!("  --model <path>                Model weights (.ly1)");
    println!("  --max-games <n>               Max concurrent Lichess games (default: 2)");
    println!("  --auto-seek / --no-auto-seek  Enable/disable auto-challenge online bots");
    println!("  --move-overhead-ms <ms>       Lag buffer subtracted from clock (default: 450)");
    println!("  --upload-every-games <n>      Flush/upload to HF every N games (default: 10)");
    println!("  --max-local-mb <mb>           Hard local spool disk cap in MB (default: 20)");
    println!("  --hf-repo <owner/repo>        HF Dataset repo");
    println!("  --hf-token <hf_...>           Hugging Face write token (or HF_TOKEN env)");
    println!("  --selfplay <model_a> <model_b>");
    println!(
        "                              Engine-vs-engine selfplay, generate detailed KMRCDS01 dataset"
    );
    println!("  --games <n>                 Selfplay games (default: 4)");
    println!("  --movetime-ms <ms>          Search time per move (default: 40)");
    println!("  --output <file.bin>         Output dataset path (default: selfplay_output.bin)");
}
