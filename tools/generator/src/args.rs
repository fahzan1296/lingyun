use std::env;

const DEFAULT_GAMES: u32 = 4;
const DEFAULT_DEPTH: u8 = 2;
const DEFAULT_NODES: u64 = 0;
const DEFAULT_SEED: u64 = 0x9e3779b97f4a7c15;
const DEFAULT_PLY_RANDOM: u32 = 0;

pub struct Args {
    pub output_dir: String,
    pub games: u32,
    pub depth: u8,
    pub nodes: u64,
    pub seed: u64,
    pub ply_random: u32,
    pub label: String,
    pub model_path: String,
}

pub fn parse_args() -> Args {
    let args: Vec<String> = env::args().collect();
    let mut output_dir = String::new();
    let mut games = DEFAULT_GAMES;
    let mut depth = DEFAULT_DEPTH;
    let mut nodes = DEFAULT_NODES;
    let mut seed = DEFAULT_SEED;
    let mut ply_random = DEFAULT_PLY_RANDOM;
    let mut label = String::new();
    let mut model_path = String::new();

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--output" => {
                i += 1;
                if i < args.len() {
                    output_dir = args[i].clone();
                }
            }
            "--games" => {
                i += 1;
                if i < args.len() {
                    games = args[i].parse().unwrap_or(DEFAULT_GAMES);
                }
            }
            "--depth" => {
                i += 1;
                if i < args.len() {
                    depth = args[i].parse().unwrap_or(DEFAULT_DEPTH);
                }
            }
            "--nodes" => {
                i += 1;
                if i < args.len() {
                    nodes = args[i].parse().unwrap_or(DEFAULT_NODES);
                }
            }
            "--seed" => {
                i += 1;
                if i < args.len() {
                    seed = parse_seed(&args[i]);
                }
            }
            "--ply-random" => {
                i += 1;
                if i < args.len() {
                    ply_random = args[i].parse().unwrap_or(DEFAULT_PLY_RANDOM);
                }
            }
            "--label" => {
                i += 1;
                if i < args.len() {
                    label = args[i].clone();
                }
            }
            "--model" => {
                i += 1;
                if i < args.len() {
                    model_path = args[i].clone();
                }
            }
            "--help" | "-h" => {
                print_help();
                std::process::exit(0);
            }
            _ => {}
        }
        i += 1;
    }

    if output_dir.is_empty() {
        eprintln!("Error: --output is required");
        print_help();
        std::process::exit(1);
    }

    Args {
        output_dir,
        games,
        depth,
        nodes,
        seed,
        ply_random,
        label,
        model_path,
    }
}

fn parse_seed(s: &str) -> u64 {
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        u64::from_str_radix(hex, 16).unwrap_or(DEFAULT_SEED)
    } else {
        s.parse().unwrap_or(DEFAULT_SEED)
    }
}

pub fn print_help() {
    println!("Lingyun 3.1 self-play dataset generator");
    println!(
        "Usage: generator --output <dir> [--games N] [--depth D] [--nodes N] [--seed S] [--ply-random P] [--label L] [--model PATH]"
    );
}
