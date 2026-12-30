use std::env;
use std::process;

use lingyun_training::RunConfig;

const DEFAULT_OUTPUT_DIR: &str = "run";

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut cfg = RunConfig::default();

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--dataset" => {
                i += 1;
                if i < args.len() {
                    cfg.dataset_dir = args[i].clone();
                }
            }
            "--hard-dataset" => {
                i += 1;
                if i < args.len() {
                    cfg.hard_dataset_dir = Some(args[i].clone());
                }
            }
            "--output" => {
                i += 1;
                if i < args.len() {
                    cfg.output_dir = args[i].clone();
                }
            }
            "--epochs" => {
                i += 1;
                if i < args.len() {
                    cfg.epochs = args[i].parse().unwrap_or(cfg.epochs);
                }
            }
            "--lr" | "--learning-rate" => {
                i += 1;
                if i < args.len() {
                    cfg.learning_rate = args[i].parse().unwrap_or(cfg.learning_rate);
                }
            }
            "--batch-size" => {
                i += 1;
                if i < args.len() {
                    cfg.batch_size = args[i].parse().unwrap_or(cfg.batch_size);
                }
            }
            "--holdout-fraction" => {
                i += 1;
                if i < args.len() {
                    cfg.holdout_fraction = args[i].parse().unwrap_or(cfg.holdout_fraction);
                }
            }
            "--seed" => {
                i += 1;
                if i < args.len() {
                    cfg.seed = args[i].parse().unwrap_or(cfg.seed);
                }
            }
            "--ema-decay" => {
                i += 1;
                if i < args.len() {
                    cfg.ema_decay = args[i].parse().unwrap_or(cfg.ema_decay);
                }
            }
            "--no-cosine-lr" => cfg.use_cosine_lr = false,
            "--no-merlin" => cfg.enable_merlin = false,
            "--merlin-shadow" => {
                cfg.enable_merlin = true;
                cfg.merlin_shadow = true;
            }
            "--prune-shards-after-load" => cfg.prune_shards_after_load = true,
            "--help" | "-h" => {
                print_help();
                process::exit(0);
            }
            _ => {}
        }
        i += 1;
    }

    if cfg.dataset_dir.is_empty() {
        eprintln!("Error: --dataset is required");
        print_help();
        process::exit(1);
    }
    if cfg.output_dir.is_empty() {
        cfg.output_dir = DEFAULT_OUTPUT_DIR.to_string();
    }
    if let Err(e) = lingyun_training::run(&cfg) {
        eprintln!("Training failed: {e}");
        process::exit(1);
    }
}

fn print_help() {
    println!("Lingyun + Merlin v2.4 autonomous training pipeline");
    println!("Usage: training --dataset <dir> [options]");
    println!("  --dataset <dir>             Directory containing KMRCDS01 .bin shards (required)");
    println!("  --hard-dataset <dir>        Directory of Lichess hard eval-swing .jsonl shards");
    println!("  --output <dir>              Output run directory (default: run)");
    println!("  --epochs <n>                Training epochs (default: 10)");
    println!("  --lr <f32>                  Base learning rate (default: 0.001)");
    println!("  --batch-size <n>            Mini-batch size (default: 256)");
    println!("  --ema-decay <f32>           EMA shadow weights decay (default: 0.99, 0 disables)");
    println!("  --no-cosine-lr              Disable Cosine Annealing + Warmup LR schedule");
    println!("  --no-merlin                 Disable Merlin v2.4 orchestrator");
    println!("  --merlin-shadow             Run Merlin in shadow observation mode");
    println!("  --prune-shards-after-load   Delete local .bin shards after RAM load (disk-saving)");
}
