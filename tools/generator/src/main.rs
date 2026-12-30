//! CLI pembangkit dataset self-play untuk Lingyun (LY-Net v1 atau PSQT fallback).

mod args;
mod game;
mod rng;
mod shard;

use std::fs;
use std::path::Path;

use lingyun::nn::accum::FinnyTable;
use lingyun::nn::model::{LyModel, load_into};
use lingyun::search::table::Table;

use crate::args::parse_args;
use crate::game::play_game;
use crate::rng::SplitMix64;
use crate::shard::{write_manifest, write_shard};

fn main() {
    let args = parse_args();
    let output_dir = Path::new(&args.output_dir);
    fs::create_dir_all(output_dir).expect("failed to create output directory");

    let mut model = Box::new(LyModel::empty());
    if !args.model_path.is_empty() {
        let bytes = fs::read(&args.model_path).expect("failed to read --model file");
        assert!(load_into(&bytes, &mut model), "invalid .ly1 model file");
    }
    let mut table = Table::with_mb(16);
    let mut finny = Box::new(FinnyTable::new());

    let mut rng = SplitMix64::new(args.seed);
    let mut all_records: Vec<lingyun_training_core::dataset::Record> = Vec::new();
    let mut completed = 0u32;
    for _ in 0..args.games {
        if let Some((mut records, result)) = play_game(
            &mut rng,
            args.depth,
            args.nodes,
            args.ply_random,
            &model,
            &mut table,
            &mut finny,
        ) {
            let result_byte = result as u8;
            for r in &mut records {
                r.game_result = result_byte;
            }
            all_records.extend(records);
            completed += 1;
        }
    }
    let shard = write_shard(output_dir, &args, &all_records).expect("failed to write shard");
    write_manifest(output_dir, &shard, &args).expect("failed to write manifest");
    println!(
        "generated {} records from {} completed games into {}",
        all_records.len(),
        completed,
        shard.name
    );
}
