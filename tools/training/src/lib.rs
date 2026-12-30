//! Lingyun training pipeline: Merlin v2.4 orchestration, Cosine+Warmup LR, EMA shadow weights,
//! hard-position active learning oversampling, and disk-saving shard pruning.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use lingyun_training_core::dataset::{DatasetReader, Record, compute_sha256};
use lingyun_training_core::network::model::SplitMix64;
use lingyun_training_core::network::{
    InstrumentedConfig, Network, NetworkConfig, TrainingMetrics, ema_update, evaluate_holdout,
    quantize, serialize_network, train_epoch_instrumented,
};
use lingyun_training_core::sha256::{hash, to_hex};
use merlin::safety_gate::IntegrityTier;

mod manifest;
mod merlin_bridge;
pub mod scheduler;

pub use manifest::{Manifest, ShardEntry};
use scheduler::{CosineWarmupSchedule, load_hard_jsonl_records};

pub const DEFAULT_EPOCHS: usize = 10;
pub const DEFAULT_LEARNING_RATE: f32 = 0.001;
pub const DEFAULT_BATCH_SIZE: usize = 256;
pub const DEFAULT_HOLDOUT_FRACTION: f32 = 0.1;
pub const DEFAULT_SEED: u64 = 0x9e3779b97f4a7c15;

pub struct RunConfig {
    pub dataset_dir: String,
    pub hard_dataset_dir: Option<String>,
    pub output_dir: String,
    pub epochs: usize,
    pub learning_rate: f32,
    pub batch_size: usize,
    pub holdout_fraction: f32,
    pub seed: u64,
    pub enable_merlin: bool,
    pub merlin_shadow: bool,
    pub use_cosine_lr: bool,
    pub ema_decay: f32,
    pub prune_shards_after_load: bool,
}

impl Default for RunConfig {
    fn default() -> Self {
        Self {
            dataset_dir: String::new(),
            hard_dataset_dir: None,
            output_dir: String::new(),
            epochs: DEFAULT_EPOCHS,
            learning_rate: DEFAULT_LEARNING_RATE,
            batch_size: DEFAULT_BATCH_SIZE,
            holdout_fraction: DEFAULT_HOLDOUT_FRACTION,
            seed: DEFAULT_SEED,
            enable_merlin: true,
            merlin_shadow: false,
            use_cosine_lr: true,
            ema_decay: 0.99,
            prune_shards_after_load: false,
        }
    }
}

pub fn load_records(
    dataset_dir: &Path,
) -> std::io::Result<(Vec<Record>, Vec<ShardEntry>, Vec<PathBuf>)> {
    let mut records = Vec::new();
    let mut shards = Vec::new();
    let mut shard_paths = Vec::new();
    let mut entries: Vec<_> = std::fs::read_dir(dataset_dir)?
        .filter_map(|e| e.ok())
        .collect();
    entries.sort_by_key(|e| e.file_name());
    for entry in entries {
        let path = entry.path();
        if path.extension().and_then(|s| s.to_str()) != Some("bin") {
            continue;
        }
        let name = path.file_name().unwrap().to_string_lossy().to_string();
        let sha256 = compute_sha256(&path)?;
        let mut reader = DatasetReader::open(&path)?;
        for record in reader.by_ref() {
            records.push(record);
        }
        shards.push(ShardEntry { name, sha256 });
        shard_paths.push(path);
    }
    Ok((records, shards, shard_paths))
}

pub fn run(cfg: &RunConfig) -> std::io::Result<()> {
    let dataset_dir = Path::new(&cfg.dataset_dir);
    let output_dir = Path::new(&cfg.output_dir);
    std::fs::create_dir_all(output_dir)?;

    let (all_records, shards, shard_paths) = load_records(dataset_dir)?;
    if all_records.is_empty() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "No training records found",
        ));
    }
    if cfg.prune_shards_after_load {
        for p in &shard_paths {
            let _ = std::fs::remove_file(p);
        }
    }

    let holdout_size = ((all_records.len() as f32 * cfg.holdout_fraction) as usize)
        .min(all_records.len() / 2)
        .max(1);
    let (holdout, base_train) = all_records.split_at(holdout_size);
    let mut train_records = base_train.to_vec();
    if let Some(hard_dir) = &cfg.hard_dataset_dir {
        let hard = load_hard_jsonl_records(Path::new(hard_dir), 2);
        if !hard.is_empty() {
            eprintln!(
                "[training] oversampling {} hard eval-swing positions",
                hard.len()
            );
            train_records.extend(hard);
        }
    }

    let mut net = Network::new(NetworkConfig::default(), &mut SplitMix64::new(cfg.seed));
    let mut ema_net = net.clone();
    let mut best_net = net.clone();
    let mut best_holdout_loss = f32::INFINITY;
    let mut rng = SplitMix64::new(cfg.seed);

    let mut merlin = if cfg.enable_merlin {
        merlin_bridge::start_merlin(output_dir, cfg.merlin_shadow)
    } else {
        None
    };

    let mut sched = CosineWarmupSchedule::new(cfg.learning_rate, cfg.epochs);
    let mut dyn_cfg = InstrumentedConfig {
        learning_rate: cfg.learning_rate,
        batch_size: cfg.batch_size,
        max_grad_norm: 5.0,
        curriculum_cp_cap: 1500,
    };

    let mut epoch_file = BufWriter::new(File::create(output_dir.join("epoch.jsonl"))?);
    let (mut holdout_loss, mut holdout_wdl_loss, mut holdout_cp_loss, mut holdout_wdl_accuracy) =
        (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let mut pending_plan = None;

    for epoch in 1..=cfg.epochs {
        if cfg.use_cosine_lr {
            dyn_cfg.learning_rate = sched.lr_for_epoch(epoch);
        }
        let step_start = Instant::now();
        let tele = train_epoch_instrumented(&mut net, &train_records, &dyn_cfg, &mut rng);
        let step_us = step_start.elapsed().as_micros() as f32;
        if cfg.ema_decay > 0.0 {
            ema_update(&mut ema_net, &net, cfg.ema_decay);
        }

        let (hl, hwl, hcl, hwa) = evaluate_holdout(&net, holdout);
        let (ema_hl, _, _, _) = evaluate_holdout(&ema_net, holdout);
        holdout_loss = hl;
        holdout_wdl_loss = hwl;
        holdout_cp_loss = hcl;
        holdout_wdl_accuracy = hwa;

        let (cand_hl, cand_net) = if cfg.ema_decay > 0.0 && ema_hl.is_finite() && ema_hl < hl {
            (ema_hl, &ema_net)
        } else {
            (hl, &net)
        };
        if cand_hl.is_finite() && cand_hl < best_holdout_loss {
            best_holdout_loss = cand_hl;
            best_net = cand_net.clone();
            if let Some(orch) = merlin.as_mut() {
                let payload = serialize_network(&best_net);
                let _ = orch.save_snapshot(
                    &format!("best_e{epoch}"),
                    epoch as u64,
                    &payload,
                    IntegrityTier::DiskSha256,
                );
            }
        }

        if let Some(orch) = merlin.as_mut() {
            merlin_bridge::step_merlin(
                orch,
                epoch,
                step_us,
                &tele,
                hl,
                &mut pending_plan,
                &mut net,
                &mut dyn_cfg,
                &mut sched,
                &mut rng,
            );
        }

        let metrics = TrainingMetrics {
            epoch,
            train_loss: tele.train_loss,
            train_wdl_loss: tele.train_wdl_loss,
            train_cp_loss: tele.train_cp_loss,
            holdout_loss,
            holdout_wdl_loss,
            holdout_cp_loss,
            holdout_wdl_accuracy,
        };
        writeln!(epoch_file, "{}", metrics.to_json_line())?;
        epoch_file.flush()?;
        epoch_file.get_ref().sync_all()?;
    }
    drop(epoch_file);

    if let Some(orch) = merlin {
        let stats = orch.shutdown();
        eprintln!(
            "[merlin] shutdown: processed={} alarms={} drops={}",
            stats.frames_processed, stats.alarms_triggered, stats.frames_dropped
        );
    }

    let qnet = quantize(&best_net);
    let ly1_path = output_dir.join("model.ly1");
    qnet.write_ly1(&ly1_path)?;
    let ly1_sha256 = to_hex(&hash(&std::fs::read(&ly1_path)?));

    let manifest = Manifest {
        timestamp: manifest::get_utc_timestamp(),
        commit: manifest::get_commit_hash(),
        epochs: cfg.epochs,
        learning_rate: dyn_cfg.learning_rate,
        batch_size: cfg.batch_size,
        holdout_fraction: cfg.holdout_fraction,
        seed: cfg.seed,
        input_shards: shards,
        output_ly1: "model.ly1".to_string(),
        output_ly1_sha256: ly1_sha256,
        holdout_loss: best_holdout_loss.min(holdout_loss),
        holdout_wdl_loss,
        holdout_cp_loss,
        holdout_wdl_accuracy,
    };
    manifest.write_json(output_dir.join("manifest.json"))?;
    Ok(())
}
