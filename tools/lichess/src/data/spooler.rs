//! Disk-saving KMRCDS01 dataset spooler with Hugging Face auto-upload and FIFO disk cap.
//!
//! HF dataset layout (under `hf_path_prefix`, default `lichess_dataset`):
//!   `quiet/YYYY/MM/DD/lichess_<date>_<seq>.bin`
//!   `quiet/YYYY/MM/DD/lichess_<date>_<seq>.manifest.json`
//!   `hard/YYYY/MM/DD/lichess_hard_<date>_<seq>.jsonl`
//!   `hard/YYYY/MM/DD/lichess_hard_<date>_<seq>.manifest.json`
//!   dataset_card.md

use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use lingyun_training_core::dataset::Record;
use lingyun_training_core::dataset::write::DatasetWriter;

use crate::bot::config::BotConfig;
use crate::data::dedup::RingDedupSet;
use crate::data::harvester::PendingPosition;
use crate::data::shard_manifest::{write_hard_jsonl, write_shard_manifest};
use crate::net::http::upload_hf_dataset_files;

#[derive(Debug, Default, Clone, Copy)]
pub struct HarvesterStats {
    pub games_ingested: usize,
    pub positions_kept: usize,
    pub positions_deduped: usize,
    pub hard_positions_mined: usize,
    pub shards_flushed: usize,
    pub shards_uploaded_hf: usize,
    pub shards_pruned_local: usize,
}

/// Global dataset spooler: deduplicates, flushes compact KMRCDS01 shards, uploads to HF, and prunes disk.
pub struct DatasetSpooler {
    spool_dir: PathBuf,
    upload_every_games: usize,
    upload_every_records: usize,
    max_local_bytes: u64,
    delete_after_upload: bool,
    hf_dataset_repo: String,
    hf_token: String,
    hf_branch: String,
    hf_path_prefix: String,
    dedup: RingDedupSet,
    buffer: Vec<Record>,
    hard_buffer: Vec<HardPosition>,
    games_since_flush: usize,
    shard_seq: u64,
    pub stats: HarvesterStats,
}

/// A hard (high eval-swing) position mined during selfplay.
#[derive(Debug, Clone)]
pub struct HardPosition {
    pub fen: String,
    pub score_cp: i32,
    pub game_result: u8,
    pub swing_cp: i32,
}

impl DatasetSpooler {
    pub fn from_config(cfg: &BotConfig) -> std::io::Result<Self> {
        let spool_dir = PathBuf::from(&cfg.spool_dir);
        fs::create_dir_all(&spool_dir)?;
        Ok(Self {
            spool_dir,
            upload_every_games: cfg.upload_every_games.max(1),
            upload_every_records: cfg.upload_every_records.max(50),
            max_local_bytes: cfg.max_local_mb.saturating_mul(1024 * 1024),
            delete_after_upload: cfg.delete_after_upload,
            hf_dataset_repo: cfg.hf_dataset_repo.clone(),
            hf_token: cfg.hf_token.clone(),
            hf_branch: cfg.hf_branch.clone(),
            hf_path_prefix: cfg.hf_path_prefix.clone(),
            dedup: RingDedupSet::new(200_000),
            buffer: Vec::new(),
            hard_buffer: Vec::new(),
            games_since_flush: 0,
            shard_seq: 0,
            stats: HarvesterStats::default(),
        })
    }

    /// Ingest a completed game's positions, deduplicating by Zobrist key, and auto-flush when thresholds hit.
    pub fn ingest_game(&mut self, game_id: &str, positions: Vec<PendingPosition>) {
        let mut kept = 0usize;
        for item in positions {
            let key = item.record.key;
            if self.dedup.insert_if_new(key) {
                if item.is_hard_swing {
                    self.hard_buffer.push(HardPosition {
                        fen: item.fen_string,
                        score_cp: item.record.score_cp,
                        game_result: item.record.game_result,
                        swing_cp: item.eval_swing_cp,
                    });
                    self.stats.hard_positions_mined += 1;
                }
                self.buffer.push(item.record);
                self.stats.positions_kept += 1;
                kept += 1;
            } else {
                self.stats.positions_deduped += 1;
            }
        }
        self.stats.games_ingested += 1;
        self.games_since_flush += 1;
        eprintln!(
            "[dataset] game={game_id} kept={kept} buffered={} hard={} total_kept={}",
            self.buffer.len(),
            self.hard_buffer.len(),
            self.stats.positions_kept
        );

        if self.games_since_flush >= self.upload_every_games
            || self.buffer.len() >= self.upload_every_records
        {
            self.flush_and_sync();
        }
    }

    /// Flush buffered records to a compact KMRCDS01 `.bin` shard (and hard-positions `.jsonl`),
    /// upload to Hugging Face if configured, then enforce the local disk budget.
    pub fn flush_and_sync(&mut self) {
        if self.buffer.is_empty() {
            return;
        }
        self.shard_seq += 1;
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        let bin_name = format!("lichess_{ts}_{:04}.bin", self.shard_seq);
        let bin_path = self.spool_dir.join(&bin_name);

        let Some(written_count) = self.write_shard(&bin_path) else {
            return;
        };

        let prefix = self.hf_path_prefix.trim_end_matches('/');
        let quiet_rel = format!("{}/quiet/{}.bin", prefix, bin_name);
        let mut files: Vec<(PathBuf, String)> = vec![(bin_path.clone(), quiet_rel)];
        if let Some((hard_path, hard_name)) =
            write_hard_jsonl(&self.spool_dir, ts, self.shard_seq, &self.hard_buffer)
        {
            files.push((hard_path, format!("{}/hard/{}", prefix, hard_name)));
        }
        if let Some((manifest_path, manifest_name)) = write_shard_manifest(
            &self.spool_dir,
            &bin_name,
            self.shard_seq,
            ts,
            &bin_path,
            written_count,
            self.stats.games_ingested,
        ) {
            files.push((manifest_path, format!("{}/quiet/{}", prefix, manifest_name)));
        }

        self.buffer.clear();
        self.hard_buffer.clear();
        self.games_since_flush = 0;
        self.stats.shards_flushed += 1;

        eprintln!(
            "[dataset] flushed shard {bin_name} ({written_count} records, {} KB)",
            fs::metadata(&bin_path).map(|m| m.len() / 1024).unwrap_or(0)
        );

        self.upload_to_hf(&files, &bin_name, written_count);
        self.enforce_disk_cap();
    }

    /// Write all buffered records to a `.bin` shard. Returns the record count, or `None` on write error.
    fn write_shard(&mut self, bin_path: &Path) -> Option<u64> {
        let mut writer = DatasetWriter::new(bin_path).ok()?;
        for rec in &self.buffer {
            if let Err(e) = writer.write_record(rec) {
                eprintln!(
                    "[dataset] error writing record to {}: {e}",
                    bin_path.display()
                );
                return None;
            }
        }
        match writer.finish() {
            Ok(n) => Some(n),
            Err(e) => {
                eprintln!("[dataset] error writing shard {}: {e}", bin_path.display());
                None
            }
        }
    }

    /// Upload flushed shard files to Hugging Face (with one retry on transient failure).
    fn upload_to_hf(&mut self, files: &[(PathBuf, String)], bin_name: &str, written_count: u64) {
        if self.hf_token.is_empty() || self.hf_dataset_repo.is_empty() {
            return;
        }
        let summary =
            format!("Lingyun Lichess auto-shard {bin_name} ({written_count} quiet FEN positions)");
        let try_upload = || {
            upload_hf_dataset_files(
                &self.hf_dataset_repo,
                &self.hf_branch,
                &self.hf_token,
                &summary,
                &files
                    .iter()
                    .map(|(p, r)| (p.as_path(), r.clone()))
                    .collect::<Vec<_>>(),
            )
        };
        let mut result = try_upload();
        if result.is_err() {
            std::thread::sleep(std::time::Duration::from_secs(2));
            result = try_upload();
        }
        match result {
            Ok(resp) if resp.is_ok() => {
                self.stats.shards_uploaded_hf += 1;
                eprintln!(
                    "[hf-sync] uploaded {} file(s) to {} (HTTP {})",
                    files.len(),
                    self.hf_dataset_repo,
                    resp.status
                );
                if self.delete_after_upload {
                    for (p, _) in files {
                        if fs::remove_file(p).is_ok() {
                            self.stats.shards_pruned_local += 1;
                        }
                    }
                    eprintln!("[disk-saver] deleted uploaded local shard(s) to save disk");
                }
            }
            Ok(resp) => eprintln!(
                "[hf-sync] upload returned HTTP {}: {}",
                resp.status,
                resp.body.chars().take(200).collect::<String>()
            ),
            Err(e) => eprintln!("[hf-sync] upload failed (will keep local within disk cap): {e}"),
        }
    }

    /// Hard disk-saving guard: evicts oldest local spool files if total spool size exceeds `max_local_bytes`.
    pub fn enforce_disk_cap(&mut self) {
        let Ok(entries) = fs::read_dir(&self.spool_dir) else {
            return;
        };
        let mut files: Vec<(PathBuf, u64, SystemTime)> = entries
            .filter_map(|e| e.ok())
            .filter_map(|e| {
                let p = e.path();
                let meta = e.metadata().ok()?;
                if !meta.is_file() {
                    return None;
                }
                let mtime = meta.modified().unwrap_or(UNIX_EPOCH);
                Some((p, meta.len(), mtime))
            })
            .collect();

        let mut total_bytes: u64 = files.iter().map(|(_, len, _)| *len).sum();
        if total_bytes <= self.max_local_bytes {
            return;
        }
        // Oldest first
        files.sort_by_key(|(_, _, mtime)| *mtime);
        for (path, len, _) in files {
            if total_bytes <= self.max_local_bytes {
                break;
            }
            if fs::remove_file(&path).is_ok() {
                total_bytes = total_bytes.saturating_sub(len);
                self.stats.shards_pruned_local += 1;
                eprintln!(
                    "[disk-saver] evicted oldest local shard {} to stay under {} MB cap",
                    path.display(),
                    self.max_local_bytes / (1024 * 1024)
                );
            }
        }
    }
}
