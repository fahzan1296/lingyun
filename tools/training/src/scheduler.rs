//! Cosine Annealing + Warmup LR Scheduler and Hard-Position JSONL oversampling.

use std::fs;
use std::path::Path;

use lingyun_training_core::dataset::Record;

/// Smooth linear warmup + cosine annealing LR schedule with Merlin decay multiplier.
#[derive(Debug, Clone, Copy)]
pub struct CosineWarmupSchedule {
    pub base_lr: f32,
    pub min_lr: f32,
    pub warmup_epochs: usize,
    pub total_epochs: usize,
    pub merlin_scale: f32,
}

impl CosineWarmupSchedule {
    pub fn new(base_lr: f32, total_epochs: usize) -> Self {
        let warmup = if total_epochs >= 6 { 2 } else { 1 };
        Self {
            base_lr,
            min_lr: (base_lr * 0.05).max(1e-5),
            warmup_epochs: warmup,
            total_epochs: total_epochs.max(1),
            merlin_scale: 1.0,
        }
    }

    /// Compute scheduled LR for 1-indexed `epoch`, respecting Merlin's dynamic scale.
    pub fn lr_for_epoch(&self, epoch: usize) -> f32 {
        let scheduled = if epoch <= self.warmup_epochs && self.warmup_epochs > 0 {
            let frac = (epoch as f32) / (self.warmup_epochs as f32);
            self.min_lr + (self.base_lr - self.min_lr) * frac
        } else {
            let span = self.total_epochs.saturating_sub(self.warmup_epochs).max(1);
            let progress =
                ((epoch.saturating_sub(self.warmup_epochs)) as f32 / span as f32).clamp(0.0, 1.0);
            let cos = 0.5 * (1.0 + (std::f32::consts::PI * progress).cos());
            self.min_lr + (self.base_lr - self.min_lr) * cos
        };
        (scheduled * self.merlin_scale).max(1e-5)
    }

    pub fn apply_merlin_decay(&mut self, factor: f32) {
        self.merlin_scale = (self.merlin_scale * factor).clamp(0.05, 1.0);
    }
}

/// Load hard eval-swing positions exported by `lingyun-lichess` (`*.jsonl`) for active-learning oversampling.
///
/// Expected line format: `{"fen":"...","cp":180,"result":1,"swing":210}`
pub fn load_hard_jsonl_records(dir: &Path, repeat: usize) -> Vec<Record> {
    let Ok(entries) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    let mult = repeat.clamp(1, 5);
    for entry in entries.filter_map(|e| e.ok()) {
        let path = entry.path();
        if path.extension().and_then(|s| s.to_str()) != Some("jsonl") {
            continue;
        }
        let Ok(content) = fs::read_to_string(&path) else {
            continue;
        };
        for line in content.lines() {
            if let Some(rec) = parse_hard_line(line) {
                for _ in 0..mult {
                    out.push(rec);
                }
            }
        }
    }
    out
}

fn parse_hard_line(line: &str) -> Option<Record> {
    let fen_key = "\"fen\":\"";
    let fen_start = line.find(fen_key)? + fen_key.len();
    let fen_end = line[fen_start..].find('"')? + fen_start;
    let fen_str = &line[fen_start..fen_end];

    let cp = extract_int_field(line, "\"cp\":")?;
    let result = extract_int_field(line, "\"result\":")? as u8;
    let side_to_move = if fen_str.contains(" b ") { 1 } else { 0 };

    let mut fen = [0u8; 96];
    let bytes = fen_str.as_bytes();
    let len = bytes.len().min(95);
    fen[..len].copy_from_slice(&bytes[..len]);

    Some(Record {
        key: 0,
        fen,
        score_cp: (cp as i32).clamp(-1500, 1500),
        side_to_move,
        game_result: result,
        ply: 20,
        move_uci: [0; 8],
        pv_line: [0; 32],
        nodes: 0,
        depth: 0,
        time_ms: 0,
        mate_score: 0,
        game_id: 0,
        clock_ms: 0,
        _pad: [0; 2],
    })
}

fn extract_int_field(line: &str, key: &str) -> Option<i64> {
    let start = line.find(key)? + key.len();
    let rest = &line[start..];
    let end = rest
        .find(|c: char| !c.is_ascii_digit() && c != '-')
        .unwrap_or(rest.len());
    rest[..end].parse::<i64>().ok()
}
