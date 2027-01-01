//! Configuration loader (CLI flags + environment variables + `.env` file).

use std::collections::HashMap;
use std::env;
use std::fs;
use std::path::Path;

#[derive(Debug, Clone)]
pub struct BotConfig {
    pub lichess_token: String,
    pub lichess_base_url: String,
    pub model_path: String,
    pub watch_model: bool,
    pub max_concurrent_games: usize,
    pub auto_seek: bool,
    pub auto_challenge_bots: bool,
    pub use_board_seek: bool,
    pub seek_interval_secs: u64,
    pub opponent_cooldown_secs: u64,
    pub seek_clock_secs: u64,
    pub seek_increment_secs: u64,
    pub seek_rated: bool,
    pub accept_rated: bool,
    pub accept_casual: bool,
    pub min_rating_diff: i32,
    pub max_rating_diff: i32,
    pub min_time_secs: u64,
    pub max_time_secs: u64,
    pub move_overhead_ms: u64,
    pub max_depth: u32,
    pub use_book: bool,
    pub resign_cp: i32,
    pub resign_plies: u32,
    // Dataset harvester & disk-saving HF sync
    pub harvest_fen: bool,
    pub spool_dir: String,
    pub upload_every_games: usize,
    pub upload_every_records: usize,
    pub max_local_mb: u64,
    pub delete_after_upload: bool,
    pub min_harvest_ply: u8,
    pub max_harvest_cp: i32,
    pub hard_swing_cp: i32,
    pub min_game_plies: usize,
    pub hf_dataset_repo: String,
    pub hf_token: String,
    pub hf_branch: String,
    pub hf_path_prefix: String,
}

impl Default for BotConfig {
    fn default() -> Self {
        Self {
            lichess_token: String::new(),
            lichess_base_url: "https://lichess.org".to_string(),
            model_path: "models/lingyun-model.ly1".to_string(),
            watch_model: true,
            max_concurrent_games: 1,
            auto_seek: true,
            auto_challenge_bots: true,
            use_board_seek: false,
            seek_interval_secs: 45,
            opponent_cooldown_secs: 300,
            seek_clock_secs: 60,
            seek_increment_secs: 0,
            seek_rated: true,
            accept_rated: true,
            accept_casual: true,
            min_rating_diff: -50,
            max_rating_diff: 150,
            min_time_secs: 60,
            max_time_secs: 900,
            move_overhead_ms: 450,
            max_depth: 28,
            use_book: true,
            resign_cp: -950,
            resign_plies: 4,
            harvest_fen: true,
            spool_dir: "spool_lichess".to_string(),
            upload_every_games: 2,
            upload_every_records: 250,
            max_local_mb: 20,
            delete_after_upload: true,
            min_harvest_ply: 8,
            max_harvest_cp: 1500,
            hard_swing_cp: 150,
            min_game_plies: 16,
            hf_dataset_repo: "Fahzan1096/Lingyun-self-label".to_string(),
            hf_token: String::new(),
            hf_branch: "main".to_string(),
            hf_path_prefix: "lichess_shards".to_string(),
        }
    }
}

pub fn load_env_file(path: &Path) -> HashMap<String, String> {
    let mut map = HashMap::new();
    let Ok(content) = fs::read_to_string(path) else {
        return map;
    };
    for raw_line in content.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some((k, v)) = line.split_once('=') {
            let key = k.trim().to_string();
            let val = v.trim().trim_matches('"').trim_matches('\'').to_string();
            if !key.is_empty() {
                map.insert(key, val);
            }
        }
    }
    map
}

pub(crate) fn get_val(file_env: &HashMap<String, String>, key: &str) -> Option<String> {
    env::var(key)
        .ok()
        .filter(|s| !s.is_empty())
        .or_else(|| file_env.get(key).cloned().filter(|s| !s.is_empty()))
}

pub(crate) fn parse_bool(s: &str) -> Option<bool> {
    match s.to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Some(true),
        "0" | "false" | "no" | "off" => Some(false),
        _ => None,
    }
}
