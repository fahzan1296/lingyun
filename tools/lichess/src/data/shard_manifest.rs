//! Per-shard manifest writer for the dataset spooler.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::data::spooler::HardPosition;
use lingyun_training_core::dataset::manifest::{Manifest, RunConfig};
use lingyun_training_core::dataset::write::VERSION;

/// Write a `lichess_<ts>_<seq>.manifest.json` next to a shard and return its path.
pub(crate) fn write_shard_manifest(
    spool_dir: &Path,
    bin_name: &str,
    shard_seq: u64,
    ts: u64,
    bin_path: &Path,
    written_count: u64,
    games_ingested: usize,
) -> Option<(PathBuf, String)> {
    let manifest = Manifest {
        timestamp: SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| format!("{}s", d.as_secs()))
            .unwrap_or_default(),
        commit: env!("CARGO_PKG_VERSION").to_string(),
        config: RunConfig {
            games: games_ingested as u32,
            depth: 0,
            seed: ts,
            ply_random: 0,
            label: format!("shard {shard_seq}"),
        },
        shard_file: bin_name.to_string(),
        sha256: "pending".to_string(),
        size_bytes: fs::metadata(bin_path).map(|m| m.len()).unwrap_or(0),
        record_count: written_count,
        format_name: "KMRCDS01".to_string(),
        format_version: VERSION,
    };
    let seq_part = format!("{shard_seq:04}");
    let manifest_name = format!("lichess_{ts}_{seq_part}.manifest.json");
    let manifest_path = spool_dir.join(&manifest_name);
    manifest.write_json(&manifest_path).ok()?;
    Some((manifest_path, manifest_name))
}

/// Write the hard-positions JSONL shard and return (path, filename).
pub(crate) fn write_hard_jsonl(
    spool_dir: &Path,
    ts: u64,
    shard_seq: u64,
    rows: &[HardPosition],
) -> Option<(PathBuf, String)> {
    use std::io::{BufWriter, Write};
    let name = format!("lichess_hard_{ts}_{shard_seq:04}.jsonl");
    let path = spool_dir.join(&name);
    let file = std::fs::File::create(&path).ok()?;
    let mut w = BufWriter::new(file);
    for h in rows {
        let _ = writeln!(
            w,
            "{{\"fen\":\"{}\",\"cp\":{},\"result\":{},\"swing\":{}}}",
            crate::net::encode::escape_json_str(&h.fen),
            h.score_cp,
            h.game_result,
            h.swing_cp
        );
    }
    let _ = w.flush();
    Some((path, name))
}
