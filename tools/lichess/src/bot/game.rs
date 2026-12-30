//! Per-game zero-desync NDJSON loop, move submission, Merlin SW-PH monitor, and FEN ingestion.

use std::io::BufRead;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{SystemTime, UNIX_EPOCH};

use lingyun::core::position::board::square as sq;
use lingyun::search::table::Table;
use lingyun_training_core::dataset::GameResult;
use lingyun_training_core::network::model::SplitMix64;
use merlin::detector::AlarmDirection;

use crate::bot::BotShared;
use crate::data::GameHarvester;
use crate::engine::bridge::{choose_move, compute_time_budget_ms, reconstruct_position};
use crate::net::http::{http_post_form, spawn_ndjson_stream};
use crate::net::json::parse_json;

pub(crate) fn play_game_loop(shared: &Arc<BotShared>, game_id: &str) {
    let model = {
        let mut mgr = shared.model_mgr.lock().unwrap_or_else(|e| e.into_inner());
        mgr.get_or_reload()
    };
    let mut table = Box::new(Table::with_mb(64));
    let seed = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos() as u64;
    let mut rng = SplitMix64::new(seed ^ 0x9E37_79B9_7F4A_7C15);

    let mut my_color: Option<u8> = None;
    let mut initial_fen: Option<String> = None;
    let mut last_played_ply: Option<usize> = None;
    let mut bad_eval_streak = 0u32;
    let mut harvester = if shared.cfg.harvest_fen {
        Some(GameHarvester::new(
            game_id.to_string(),
            shared.cfg.min_harvest_ply,
            shared.cfg.max_harvest_cp,
            shared.cfg.hard_swing_cp,
        ))
    } else {
        None
    };

    let url = format!(
        "{}/api/bot/game/stream/{game_id}",
        shared.cfg.lichess_base_url.trim_end_matches('/')
    );
    eprintln!("[game:{game_id}] joining stream with model={}", model.label);

    let mut final_result = GameResult::Unfinished;
    let mut final_plies = 0usize;

    let Ok((mut child, mut reader)) = spawn_ndjson_stream(&url, &shared.cfg.lichess_token) else {
        eprintln!("[game:{game_id}] failed to open game stream");
        return;
    };

    let mut line = String::new();
    while shared.running.load(Ordering::Relaxed) {
        line.clear();
        match reader.read_line(&mut line) {
            Ok(0) => break,
            Ok(_) => {
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let Ok(msg) = parse_json(trimmed) else {
                    continue;
                };
                let state = match msg.get_str("type") {
                    Some("gameFull") => {
                        let white_id = msg
                            .get("white")
                            .and_then(|w| w.get_str("id"))
                            .unwrap_or("")
                            .to_ascii_lowercase();
                        let black_id = msg
                            .get("black")
                            .and_then(|b| b.get_str("id"))
                            .unwrap_or("")
                            .to_ascii_lowercase();
                        my_color = if white_id == shared.bot_id {
                            Some(sq::COLOR_WHITE)
                        } else if black_id == shared.bot_id {
                            Some(sq::COLOR_BLACK)
                        } else {
                            None
                        };
                        initial_fen = msg.get_str("initialFen").map(String::from);
                        match msg.get("state") {
                            Some(st) => st,
                            None => continue,
                        }
                    }
                    Some("gameState") => &msg,
                    _ => continue,
                };

                let status = state.get_str("status").unwrap_or("started");
                let moves_str = state.get_str("moves").unwrap_or("");
                if status != "started" {
                    final_plies = moves_str.split_whitespace().count();
                    final_result = parse_game_result(status, state.get_str("winner"));
                    eprintln!(
                        "[game:{game_id}] finished status={status} plies={final_plies} result={final_result:?}"
                    );
                    break;
                }

                let Some(color) = my_color else {
                    continue;
                };
                let Ok((mut pos, ply)) = reconstruct_position(initial_fen.as_deref(), moves_str)
                else {
                    eprintln!("[game:{game_id}] failed to reconstruct position");
                    continue;
                };
                final_plies = ply;
                if pos.turn != color || last_played_ply == Some(ply) {
                    continue;
                }

                let (rem_ms, inc_ms) = if color == sq::COLOR_WHITE {
                    (
                        state.get_u64("wtime").unwrap_or(60_000),
                        state.get_u64("winc").unwrap_or(0),
                    )
                } else {
                    (
                        state.get_u64("btime").unwrap_or(60_000),
                        state.get_u64("binc").unwrap_or(0),
                    )
                };
                let budget_ms =
                    compute_time_budget_ms(rem_ms, inc_ms, ply, shared.cfg.move_overhead_ms);

                let Some(decision) = choose_move(
                    &mut pos,
                    &mut table,
                    &model,
                    shared.book.as_ref(),
                    budget_ms,
                    shared.cfg.max_depth,
                    &mut rng,
                ) else {
                    continue;
                };

                if let Some(h) = harvester.as_mut() {
                    h.observe_position(&pos, ply, decision.score_cp, decision.from_book);
                }

                // Safe resign guard (only after N consecutive hopeless plies)
                if !decision.from_book && decision.score_cp <= shared.cfg.resign_cp {
                    bad_eval_streak += 1;
                } else {
                    bad_eval_streak = 0;
                }
                if shared.cfg.resign_plies > 0 && bad_eval_streak >= shared.cfg.resign_plies {
                    let resign_url = format!(
                        "{}/api/bot/game/{game_id}/resign",
                        shared.cfg.lichess_base_url.trim_end_matches('/')
                    );
                    let _ = http_post_form(&resign_url, &shared.cfg.lichess_token, &[], 10);
                    eprintln!(
                        "[game:{game_id}] resigned safely (score={}cp streak={bad_eval_streak})",
                        decision.score_cp
                    );
                    last_played_ply = Some(ply);
                    continue;
                }

                let move_url = format!(
                    "{}/api/bot/game/{game_id}/move/{}",
                    shared.cfg.lichess_base_url.trim_end_matches('/'),
                    decision.uci
                );
                let mut post_res = http_post_form(&move_url, &shared.cfg.lichess_token, &[], 10);
                let should_retry = match &post_res {
                    Ok(r) => r.status >= 500,
                    Err(_) => true,
                };
                if should_retry {
                    post_res = http_post_form(&move_url, &shared.cfg.lichess_token, &[], 10);
                }
                match post_res {
                    Ok(r) if r.is_ok() => {
                        last_played_ply = Some(ply);
                        eprintln!(
                            "[game:{game_id}] ply={ply} move={} cp={} d={} nodes={} {}ms{}",
                            decision.uci,
                            decision.score_cp,
                            decision.depth,
                            decision.nodes,
                            decision.elapsed_ms,
                            if decision.from_book { " [book]" } else { "" }
                        );
                    }
                    Ok(r) => {
                        eprintln!(
                            "[game:{game_id}] move {} rejected HTTP {}: {}",
                            decision.uci,
                            r.status,
                            r.body.chars().take(120).collect::<String>()
                        );
                    }
                    Err(e) => {
                        eprintln!("[game:{game_id}] move {} post error: {e}", decision.uci);
                    }
                }
            }
            Err(_) => break,
        }
    }

    let _ = child.kill();
    let _ = child.wait();

    // Update live Merlin SW-PH drift monitor on completed games
    if final_result != GameResult::Unfinished
        && let Some(color) = my_color
    {
        let score_val = match (final_result, color) {
            (GameResult::WhiteWin, sq::COLOR_WHITE) | (GameResult::BlackWin, sq::COLOR_BLACK) => {
                if let Ok(mut rec) = shared.score_record.lock() {
                    rec.0 += 1;
                }
                1.0
            }
            (GameResult::Draw, _) => {
                if let Ok(mut rec) = shared.score_record.lock() {
                    rec.1 += 1;
                }
                0.5
            }
            _ => {
                if let Ok(mut rec) = shared.score_record.lock() {
                    rec.2 += 1;
                }
                0.0
            }
        };
        if let Ok(mut det) = shared.drift_monitor.lock() {
            let out = det.update(score_val);
            if let Some(dir) = out.alarm {
                let tag = match dir {
                    AlarmDirection::Spike => "WINRATE_SURGE",
                    AlarmDirection::Collapse => "WINRATE_REGRESSION_ALERT",
                };
                eprintln!("[merlin-monitor] {tag} detected on live Lichess performance!");
            }
        }
        if let Ok(rec) = shared.score_record.lock() {
            eprintln!("[stats] W/D/L = {}/{}/{}", rec.0, rec.1, rec.2);
        }
    }

    // Ingest quiet FEN positions into disk-saving HF dataset spooler
    if final_result != GameResult::Unfinished
        && final_plies >= shared.cfg.min_game_plies
        && let Some(h) = harvester
    {
        let (gid, positions) = h.finish(final_result);
        if !positions.is_empty()
            && let Ok(mut guard) = shared.spooler.lock()
            && let Some(sp) = guard.as_mut()
        {
            sp.ingest_game(&gid, positions);
        }
    }
}

fn parse_game_result(status: &str, winner: Option<&str>) -> GameResult {
    match (winner, status) {
        (Some("white"), _) => GameResult::WhiteWin,
        (Some("black"), _) => GameResult::BlackWin,
        (_, "draw" | "stalemate" | "outoftime") => GameResult::Draw,
        _ => GameResult::Unfinished,
    }
}
