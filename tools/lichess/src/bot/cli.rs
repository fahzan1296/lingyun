//! CLI & environment-file loader for `BotConfig`.

use std::path::Path;

use crate::bot::config::{BotConfig, get_val, load_env_file, parse_bool};

impl BotConfig {
    /// Load configuration with precedence: CLI flags > process env > `config/lichess.env` > defaults.
    pub fn load_from_args(args: &[String]) -> Result<Self, String> {
        let mut env_path = "config/lichess.env".to_string();
        for i in 1..args.len() {
            if args[i] == "--env" && i + 1 < args.len() {
                env_path = args[i + 1].clone();
            }
        }
        let file_env = load_env_file(Path::new(&env_path));
        let mut cfg = Self::default();

        if let Some(v) = get_val(&file_env, "LICHESS_BOT_TOKEN") {
            cfg.lichess_token = v;
        }
        if let Some(v) = get_val(&file_env, "LICHESS_BASE_URL") {
            cfg.lichess_base_url = v;
        }
        if let Some(v) = get_val(&file_env, "LINGYUN_MODEL") {
            cfg.model_path = v;
        }
        if let Some(v) = get_val(&file_env, "HF_DATASET_REPO") {
            cfg.hf_dataset_repo = v;
        }
        if let Some(v) = get_val(&file_env, "HF_TOKEN") {
            cfg.hf_token = v;
        }
        if let Some(v) = get_val(&file_env, "HF_BRANCH") {
            cfg.hf_branch = v;
        }
        if let Some(v) = get_val(&file_env, "HF_PATH_PREFIX") {
            cfg.hf_path_prefix = v;
        }
        if let Some(v) = get_val(&file_env, "SPOOL_DIR") {
            cfg.spool_dir = v;
        }
        if let Some(v) = get_val(&file_env, "MAX_LOCAL_MB").and_then(|s| s.parse().ok()) {
            cfg.max_local_mb = v;
        }
        if let Some(v) = get_val(&file_env, "UPLOAD_EVERY_GAMES").and_then(|s| s.parse().ok()) {
            cfg.upload_every_games = v;
        }
        if let Some(v) = get_val(&file_env, "UPLOAD_EVERY_RECORDS").and_then(|s| s.parse().ok()) {
            cfg.upload_every_records = v;
        }
        if let Some(v) = get_val(&file_env, "AUTO_SEEK").and_then(|s| parse_bool(&s)) {
            cfg.auto_seek = v;
        }
        if let Some(v) = get_val(&file_env, "AUTO_CHALLENGE_BOTS").and_then(|s| parse_bool(&s)) {
            cfg.auto_challenge_bots = v;
        }
        if let Some(v) = get_val(&file_env, "USE_BOARD_SEEK").and_then(|s| parse_bool(&s)) {
            cfg.use_board_seek = v;
        }
        if let Some(v) = get_val(&file_env, "SEEK_INTERVAL_SECS").and_then(|s| s.parse().ok()) {
            cfg.seek_interval_secs = v;
        }
        if let Some(v) = get_val(&file_env, "OPPONENT_COOLDOWN_SECS").and_then(|s| s.parse().ok()) {
            cfg.opponent_cooldown_secs = v;
        }
        if let Some(v) = get_val(&file_env, "MOVE_OVERHEAD_MS").and_then(|s| s.parse().ok()) {
            cfg.move_overhead_ms = v;
        }

        if let Some(v) = get_val(&file_env, "RESIGN_CP").and_then(|s| s.parse::<i32>().ok()) {
            cfg.resign_cp = v;
        }
        if let Some(v) = get_val(&file_env, "RESIGN_PLIES").and_then(|s| s.parse::<u32>().ok()) {
            cfg.resign_plies = v;
        }
        if let Some(v) =
            get_val(&file_env, "MAX_CONCURRENT_GAMES").and_then(|s| s.parse::<usize>().ok())
        {
            cfg.max_concurrent_games = v.max(1);
        }
        if let Some(v) = get_val(&file_env, "SEEK_CLOCK_SECS").and_then(|s| s.parse().ok()) {
            cfg.seek_clock_secs = v;
        }
        if let Some(v) = get_val(&file_env, "SEEK_INCREMENT_SECS").and_then(|s| s.parse().ok()) {
            cfg.seek_increment_secs = v;
        }
        if let Some(v) = get_val(&file_env, "SEEK_RATED").and_then(|s| parse_bool(&s)) {
            cfg.seek_rated = v;
        }
        if let Some(v) = get_val(&file_env, "MIN_RATING_DIFF").and_then(|s| s.parse::<i32>().ok()) {
            cfg.min_rating_diff = v;
        }
        if let Some(v) = get_val(&file_env, "MAX_RATING_DIFF").and_then(|s| s.parse::<i32>().ok()) {
            cfg.max_rating_diff = v;
        }

        if let Some(v) = get_val(&file_env, "DELETE_AFTER_UPLOAD").and_then(|s| parse_bool(&s)) {
            cfg.delete_after_upload = v;
        }
        if let Some(v) = get_val(&file_env, "KEEP_LOCAL").and_then(|s| parse_bool(&s)) {
            cfg.delete_after_upload = !v;
        }

        let mut i = 1;
        while i < args.len() {
            match args[i].as_str() {
                "--env" => i += 1,
                "--token" => {
                    i += 1;
                    if i < args.len() {
                        cfg.lichess_token = args[i].clone();
                    }
                }
                "--model" => {
                    i += 1;
                    if i < args.len() {
                        cfg.model_path = args[i].clone();
                    }
                }
                "--no-watch-model" => cfg.watch_model = false,
                "--max-games" => {
                    i += 1;
                    if i < args.len() {
                        cfg.max_concurrent_games =
                            args[i].parse().unwrap_or(cfg.max_concurrent_games).max(1);
                    }
                }
                "--auto-seek" => cfg.auto_seek = true,
                "--no-auto-seek" => cfg.auto_seek = false,
                "--board-seek" => cfg.use_board_seek = true,
                "--seek-interval" => {
                    i += 1;
                    if i < args.len() {
                        cfg.seek_interval_secs =
                            args[i].parse().unwrap_or(cfg.seek_interval_secs).max(15);
                    }
                }
                "--seek-clock" => {
                    i += 1;
                    if i < args.len() {
                        cfg.seek_clock_secs = args[i].parse().unwrap_or(cfg.seek_clock_secs);
                    }
                }
                "--seek-inc" => {
                    i += 1;
                    if i < args.len() {
                        cfg.seek_increment_secs =
                            args[i].parse().unwrap_or(cfg.seek_increment_secs);
                    }
                }
                "--casual-only" => {
                    cfg.seek_rated = false;
                    cfg.accept_rated = false;
                }
                "--min-rating-diff" => {
                    i += 1;
                    if i < args.len() {
                        cfg.min_rating_diff = args[i].parse().unwrap_or(cfg.min_rating_diff);
                    }
                }
                "--max-rating-diff" => {
                    i += 1;
                    if i < args.len() {
                        cfg.max_rating_diff = args[i].parse().unwrap_or(cfg.max_rating_diff);
                    }
                }
                "--move-overhead-ms" => {
                    i += 1;
                    if i < args.len() {
                        cfg.move_overhead_ms = args[i].parse().unwrap_or(cfg.move_overhead_ms);
                    }
                }
                "--max-depth" => {
                    i += 1;
                    if i < args.len() {
                        cfg.max_depth = args[i].parse().unwrap_or(cfg.max_depth);
                    }
                }
                "--no-book" => cfg.use_book = false,
                "--no-harvest" => cfg.harvest_fen = false,
                "--spool-dir" => {
                    i += 1;
                    if i < args.len() {
                        cfg.spool_dir = args[i].clone();
                    }
                }
                "--upload-every-games" => {
                    i += 1;
                    if i < args.len() {
                        cfg.upload_every_games =
                            args[i].parse().unwrap_or(cfg.upload_every_games).max(1);
                    }
                }
                "--upload-every-records" => {
                    i += 1;
                    if i < args.len() {
                        cfg.upload_every_records =
                            args[i].parse().unwrap_or(cfg.upload_every_records).max(100);
                    }
                }
                "--max-local-mb" => {
                    i += 1;
                    if i < args.len() {
                        cfg.max_local_mb = args[i].parse().unwrap_or(cfg.max_local_mb).max(1);
                    }
                }
                "--keep-local" => cfg.delete_after_upload = false,
                "--hf-repo" => {
                    i += 1;
                    if i < args.len() {
                        cfg.hf_dataset_repo = args[i].clone();
                    }
                }
                "--hf-token" => {
                    i += 1;
                    if i < args.len() {
                        cfg.hf_token = args[i].clone();
                    }
                }
                "--hard-swing-cp" => {
                    i += 1;
                    if i < args.len() {
                        cfg.hard_swing_cp = args[i].parse().unwrap_or(cfg.hard_swing_cp);
                    }
                }
                _ => {}
            }
            i += 1;
        }

        if cfg.lichess_token.is_empty() {
            return Err("LICHESS_BOT_TOKEN is missing (set --token, LICHESS_BOT_TOKEN, or config/lichess.env)".into());
        }
        Ok(cfg)
    }
}
