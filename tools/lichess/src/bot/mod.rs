use std::collections::HashSet;
use std::io::BufRead;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use crate::bot::config::BotConfig;
use crate::data::DatasetSpooler;
use crate::engine::book::OpeningBook;
use crate::engine::bridge::HotModelManager;
use crate::net::http::{http_get, spawn_ndjson_stream};
use crate::net::json::{JsonValue, parse_json};

pub mod cli;
pub mod config;
pub mod game;
pub mod seek;

#[derive(Clone, Debug, Default)]
pub(crate) struct BotRatings {
    pub(crate) bullet: Option<i32>,
    pub(crate) blitz: Option<i32>,
    pub(crate) rapid: Option<i32>,
    pub(crate) classical: Option<i32>,
}

impl BotRatings {
    pub(crate) fn from_account(acc: &JsonValue) -> Self {
        let get_r = |k: &str| {
            acc.get("perfs")
                .and_then(|p| p.get(k))
                .and_then(|c| c.get_u64("rating"))
                .map(|v| v as i32)
        };
        Self {
            bullet: get_r("bullet"),
            blitz: get_r("blitz"),
            rapid: get_r("rapid"),
            classical: get_r("classical"),
        }
    }

    pub(crate) fn for_category(&self, cat: &str) -> Option<i32> {
        match cat {
            "bullet" => self.bullet,
            "blitz" => self.blitz,
            "rapid" => self.rapid,
            "classical" => self.classical,
            _ => None,
        }
    }
}

pub(crate) fn rating_category(limit_secs: u64, inc_secs: u64) -> &'static str {
    let total = limit_secs.saturating_add(inc_secs.saturating_mul(40));
    if total < 180 {
        "bullet"
    } else if total < 480 {
        "blitz"
    } else if total < 1500 {
        "rapid"
    } else {
        "classical"
    }
}

pub(crate) struct BotShared {
    pub(crate) cfg: BotConfig,
    pub(crate) bot_id: String,
    pub(crate) running: AtomicBool,
    pub(crate) active_games: AtomicUsize,
    pub(crate) active_ids: Mutex<HashSet<String>>,
    pub(crate) model_mgr: Mutex<HotModelManager>,
    pub(crate) book: Option<OpeningBook>,
    pub(crate) spooler: Mutex<Option<DatasetSpooler>>,
    pub(crate) drift_monitor: Mutex<merlin::detector::TwoSidedSwPh>,
    pub(crate) score_record: Mutex<(usize, usize, usize)>,
    pub(crate) ratings: Mutex<BotRatings>,
}

pub fn run_bot(cfg: BotConfig) -> Result<(), String> {
    let account_url = format!("{}/api/account", cfg.lichess_base_url.trim_end_matches('/'));
    let resp = http_get(&account_url, &cfg.lichess_token, 15)?;
    if !resp.is_ok() {
        return Err(format!(
            "Lichess /api/account failed (HTTP {}) {}",
            resp.status,
            resp.body.chars().take(200).collect::<String>()
        ));
    }
    let acc = parse_json(&resp.body)?;
    let bot_id = acc
        .get_str("id")
        .or_else(|| acc.get_str("username"))
        .ok_or_else(|| "missing account id in /api/account response".to_string())?
        .to_ascii_lowercase();
    let ratings = BotRatings::from_account(&acc);
    let title = acc.get_str("title").unwrap_or("");
    if title != "BOT" {
        eprintln!(
            "[lichess] WARNING: account '{}' does not have title='BOT' (got '{}'). \
             Upgrade via POST /api/bot/account/upgrade if Bot API endpoints reject requests.",
            bot_id, title
        );
    }

    let model_mgr = HotModelManager::new(&cfg.model_path, cfg.watch_model);
    let book = if cfg.use_book {
        let b = OpeningBook::build();
        if let Some((path, count)) = b.polyglot_info() {
            eprintln!(
                "[book] loaded Polyglot book '{}' ({count} entries) + curated fallback ({} positions)",
                path,
                b.position_count()
            );
        } else {
            eprintln!(
                "[book] loaded curated micro opening book ({} positions)",
                b.position_count()
            );
        }
        Some(b)
    } else {
        None
    };

    let spooler = if cfg.harvest_fen {
        match DatasetSpooler::from_config(&cfg) {
            Ok(s) => Some(s),
            Err(e) => {
                eprintln!(
                    "[dataset] warning: could not initialize spooler ({}); harvesting disabled",
                    e
                );
                None
            }
        }
    } else {
        None
    };

    let drift_monitor = merlin::detector::TwoSidedSwPh::new(merlin::detector::SwPhConfig {
        window: 20,
        alpha: 0.02,
        threshold_h: 3.5,
        delta_scale: 0.25,
        warmup_steps: 15,
        enable_rebasing: true,
    });

    eprintln!(
        "[lichess] started bot='{}' model='{}' ratings={ratings:?} elo_window=[{}, +{}] max_games={} auto_seek={} harvest_fen={} hf_sync={}",
        bot_id,
        model_mgr.label(),
        cfg.min_rating_diff,
        cfg.max_rating_diff,
        cfg.max_concurrent_games,
        cfg.auto_seek,
        cfg.harvest_fen,
        !cfg.hf_token.is_empty()
    );

    let shared = Arc::new(BotShared {
        cfg,
        bot_id,
        running: AtomicBool::new(true),
        active_games: AtomicUsize::new(0),
        active_ids: Mutex::new(HashSet::new()),
        model_mgr: Mutex::new(model_mgr),
        book,
        spooler: Mutex::new(spooler),
        drift_monitor: Mutex::new(drift_monitor),
        score_record: Mutex::new((0, 0, 0)),
        ratings: Mutex::new(ratings),
    });

    let seek_handle = if shared.cfg.auto_seek {
        let s = Arc::clone(&shared);
        Some(thread::spawn(move || seek::auto_seek_loop(s)))
    } else {
        None
    };

    let mut backoff_secs = 2u64;
    let stream_url = format!(
        "{}/api/stream/event",
        shared.cfg.lichess_base_url.trim_end_matches('/')
    );

    while shared.running.load(Ordering::Relaxed) {
        eprintln!("[lichess] connecting to event stream {stream_url}");
        match spawn_ndjson_stream(&stream_url, &shared.cfg.lichess_token) {
            Ok((mut child, mut reader)) => {
                let mut line = String::new();
                let mut got_data = false;
                while shared.running.load(Ordering::Relaxed) {
                    line.clear();
                    match reader.read_line(&mut line) {
                        Ok(0) => {
                            eprintln!("[lichess] event stream EOF; reconnecting...");
                            break;
                        }
                        Ok(_) => {
                            got_data = true;
                            let trimmed = line.trim();
                            if trimmed.is_empty() {
                                continue;
                            }
                            backoff_secs = 2;
                            if let Ok(event) = parse_json(trimmed) {
                                handle_event(&shared, &event);
                            }
                        }
                        Err(e) => {
                            eprintln!("[lichess] event stream read error: {}", e);
                            break;
                        }
                    }
                }
                let _ = child.kill();
                let _ = child.wait();
                if got_data {
                    backoff_secs = 2;
                }
            }
            Err(e) => {
                eprintln!("[lichess] failed to open event stream: {}", e);
            }
        }

        if shared.running.load(Ordering::Relaxed) {
            eprintln!("[lichess] event stream reconnect in {}s", backoff_secs);
            thread::sleep(Duration::from_secs(backoff_secs));
            backoff_secs = (backoff_secs * 2).min(120);
        }
    }

    if let Some(h) = seek_handle {
        let _ = h.join();
    }
    if let Ok(mut guard) = shared.spooler.lock()
        && let Some(sp) = guard.as_mut()
    {
        sp.flush_and_sync();
    }
    Ok(())
}

fn handle_event(shared: &Arc<BotShared>, event: &JsonValue) {
    match event.get_str("type") {
        Some("challenge") => {
            if let Some(ch) = event.get("challenge") {
                seek::handle_challenge(shared, ch);
            }
        }
        Some("gameStart") => {
            if let Some(game) = event.get("game")
                && let Some(game_id) = game.get_str("gameId").or_else(|| game.get_str("id"))
            {
                spawn_game_thread(shared, game_id.to_string());
            }
        }
        Some("gameFinish") => {
            if let Some(game) = event.get("game")
                && let Some(game_id) = game.get_str("gameId").or_else(|| game.get_str("id"))
            {
                eprintln!("[lichess] event gameFinish id={}", game_id);
            }
        }
        _ => {}
    }
}

fn spawn_game_thread(shared: &Arc<BotShared>, game_id: String) {
    {
        let mut active = shared.active_ids.lock().unwrap_or_else(|e| e.into_inner());
        if !active.insert(game_id.clone()) {
            return;
        }
    }
    shared.active_games.fetch_add(1, Ordering::Relaxed);
    let s = Arc::clone(shared);
    thread::spawn(move || {
        game::play_game_loop(&s, &game_id);
        s.active_games.fetch_sub(1, Ordering::Relaxed);
        let mut active = s.active_ids.lock().unwrap_or_else(|e| e.into_inner());
        active.remove(&game_id);
    });
}
