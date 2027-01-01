//! Auto-seek & auto-challenge worker dengan filter Elo, cooldown per-lawan, dan guard HTTP 429/400.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::thread;
use std::time::{Duration, Instant};

use lingyun_training_core::network::model::SplitMix64;

use crate::bot::{BotRatings, BotShared, rating_category};
use crate::net::http::{http_get, http_post_form};
use crate::net::json::{JsonValue, parse_json};

const RATING_REFRESH_SECS: u64 = 300;
const MAX_BOT_FETCH: u64 = 200;

/// Refresh rating bot sendiri dari `/api/account` agar jendela Elo ikut naik/turun otomatis.
fn refresh_own_ratings(shared: &BotShared, base: &str) {
    let url = format!("{base}/api/account");
    if let Ok(resp) = http_get(&url, &shared.cfg.lichess_token, 12)
        && resp.is_ok()
        && let Ok(acc) = parse_json(&resp.body)
    {
        let next = BotRatings::from_account(&acc);
        if let Ok(mut guard) = shared.ratings.lock() {
            *guard = next;
        }
    }
}

fn current_rating_for(shared: &BotShared, cat: &str) -> Option<i32> {
    shared.ratings.lock().ok().and_then(|r| r.for_category(cat))
}

fn opp_rating_in_perf(bot: &JsonValue, cat: &str) -> Option<i32> {
    bot.get("perfs")
        .and_then(|p| p.get(cat))
        .and_then(|c| c.get_u64("rating"))
        .map(|v| v as i32)
}

pub(crate) fn auto_seek_loop(shared: Arc<BotShared>) {
    let mut cooldowns: HashMap<String, Instant> = HashMap::new();
    let mut rng = SplitMix64::new(0x517C_C1B7_2722_0A95);
    let mut consecutive_429: u32 = 0;
    let mut auth_fail_until: Option<Instant> = None;
    let mut circuit_until: Option<Instant> = None;
    let mut last_rating_refresh = Instant::now();
    let base = shared
        .cfg
        .lichess_base_url
        .trim_end_matches('/')
        .to_string();

    thread::sleep(Duration::from_secs(3));

    while shared.running.load(Ordering::Relaxed) {
        if shared.active_games.load(Ordering::Relaxed) >= shared.cfg.max_concurrent_games {
            thread::sleep(Duration::from_secs(15));
            continue;
        }

        if last_rating_refresh.elapsed() >= Duration::from_secs(RATING_REFRESH_SECS) {
            refresh_own_ratings(&shared, &base);
            last_rating_refresh = Instant::now();
        }

        let now = Instant::now();
        if circuit_until.is_some_and(|t| now >= t) {
            circuit_until = None;
            consecutive_429 = 0;
            eprintln!("[auto-seek] challenge circuit breaker expired; resuming");
        }
        if auth_fail_until.is_some_and(|t| now >= t) {
            auth_fail_until = None;
            consecutive_429 = 0;
            eprintln!("[auto-seek] auth backoff expired; resuming");
        }

        let base_wait = shared.cfg.seek_interval_secs.max(20);
        let backoff = 2u64.pow(consecutive_429.min(5));
        let jitter = rng.next() % 10;
        let mut wait_secs = base_wait * backoff + jitter;

        if shared.cfg.auto_challenge_bots
            && circuit_until.is_none_or(|t| now >= t)
            && auth_fail_until.is_none_or(|t| now >= t)
        {
            let cat = rating_category(shared.cfg.seek_clock_secs, shared.cfg.seek_increment_secs);
            let my_rating = current_rating_for(&shared, cat);
            let bots_url = format!("{base}/api/bot/online?nb={MAX_BOT_FETCH}");
            match http_get(&bots_url, &shared.cfg.lichess_token, 15) {
                Ok(resp) if resp.status == 429 => {
                    consecutive_429 += 1;
                    let ra = resp.retry_after_secs.unwrap_or(600);
                    wait_secs = wait_secs.max(ra).max(180);
                    eprintln!(
                        "[auto-seek] bot list HTTP 429; backing off {wait_secs}s (consecutive={consecutive_429})"
                    );
                }
                Ok(resp) if resp.is_ok() => {
                    consecutive_429 = 0;
                    let candidates =
                        collect_candidates(&shared, &resp.body, cat, my_rating, &cooldowns, now);
                    if candidates.is_empty() {
                        eprintln!(
                            "[auto-seek] no eligible {cat} bots in elo window (my_rating={my_rating:?}, diff=[{}, +{}]); retrying in {wait_secs}s",
                            shared.cfg.min_rating_diff, shared.cfg.max_rating_diff
                        );
                    } else {
                        let pool = candidates.len().min(8);
                        let (target, opp_r) = candidates[(rng.next() as usize) % pool].clone();
                        let ch_res = send_bot_challenge(&shared, &base, &target);
                        match ch_res {
                            ChallengeOutcome::Sent => {
                                cooldowns.insert(
                                    target.clone(),
                                    now + Duration::from_secs(shared.cfg.opponent_cooldown_secs),
                                );
                                eprintln!(
                                    "[auto-seek] challenged '{target}' (elo={opp_r:?}, my={my_rating:?}, {}+{} rated={})",
                                    shared.cfg.seek_clock_secs / 60,
                                    shared.cfg.seek_increment_secs,
                                    shared.cfg.seek_rated
                                );
                            }
                            ChallengeOutcome::RateLimited(ra) => {
                                consecutive_429 += 1;
                                wait_secs = wait_secs.max(ra).max(180);
                                eprintln!(
                                    "[auto-seek] challenge HTTP 429; backing off {wait_secs}s (consecutive={consecutive_429})"
                                );
                                if consecutive_429 >= 5 {
                                    circuit_until = Some(now + Duration::from_secs(1800));
                                    eprintln!("[auto-seek] circuit breaker: pausing 30min");
                                }
                            }
                            ChallengeOutcome::TargetRejected(ra, body) => {
                                cooldowns
                                    .insert(target.clone(), now + Duration::from_secs(ra.max(120)));
                                wait_secs = 3;
                                eprintln!(
                                    "[auto-seek] skip '{target}' HTTP 400 (cooldown {ra}s): {}",
                                    body.chars().take(120).collect::<String>()
                                );
                            }
                            ChallengeOutcome::AuthError(status) => {
                                auth_fail_until = Some(now + Duration::from_secs(1800));
                                eprintln!("[auto-seek] auth HTTP {status}; pausing 30min");
                            }
                            ChallengeOutcome::Other(msg) => {
                                cooldowns.insert(target.clone(), now + Duration::from_secs(120));
                                eprintln!("[auto-seek] challenge '{target}' failed: {msg}");
                            }
                        }
                    }
                }
                Ok(resp) => eprintln!("[auto-seek] bot list HTTP {}", resp.status),
                Err(e) => eprintln!("[auto-seek] bot list error: {e}"),
            }
        }

        thread::sleep(Duration::from_secs(wait_secs));
    }
}

enum ChallengeOutcome {
    Sent,
    RateLimited(u64),
    TargetRejected(u64, String),
    AuthError(u16),
    Other(String),
}

fn send_bot_challenge(shared: &BotShared, base: &str, target: &str) -> ChallengeOutcome {
    let ch_url = format!("{base}/api/challenge/{target}");
    let rated_str = if shared.cfg.seek_rated {
        "true"
    } else {
        "false"
    };
    let limit_str = shared.cfg.seek_clock_secs.to_string();
    let inc_str = shared.cfg.seek_increment_secs.to_string();
    match http_post_form(
        &ch_url,
        &shared.cfg.lichess_token,
        &[
            ("rated", rated_str),
            ("clock.limit", &limit_str),
            ("clock.increment", &inc_str),
            ("variant", "standard"),
        ],
        12,
    ) {
        Ok(r) if r.is_ok() => ChallengeOutcome::Sent,
        Ok(r) if r.status == 429 => {
            ChallengeOutcome::RateLimited(r.retry_after_secs.unwrap_or(600))
        }
        Ok(r) if r.status == 400 => {
            let ra = parse_ratelimit_secs(&r.body).unwrap_or(180);
            ChallengeOutcome::TargetRejected(ra, r.body)
        }
        Ok(r) if r.status == 401 || r.status == 403 => ChallengeOutcome::AuthError(r.status),
        Ok(r) => ChallengeOutcome::Other(format!("HTTP {}", r.status)),
        Err(e) => ChallengeOutcome::Other(e),
    }
}

fn collect_candidates(
    shared: &BotShared,
    body: &str,
    cat: &str,
    my_rating: Option<i32>,
    cooldowns: &HashMap<String, Instant>,
    now: Instant,
) -> Vec<(String, Option<i32>)> {
    let mut out: Vec<(String, Option<i32>, i32)> = Vec::new();
    let ideal_delta = (shared.cfg.min_rating_diff + shared.cfg.max_rating_diff) / 2;
    for line in body.lines() {
        let Ok(v) = parse_json(line.trim()) else {
            continue;
        };
        let Some(id) = v.get_str("id").map(|s| s.to_ascii_lowercase()) else {
            continue;
        };
        if id == shared.bot_id || cooldowns.get(&id).is_some_and(|t| now < *t) {
            continue;
        }
        let opp_r = opp_rating_in_perf(&v, cat);
        if let Some(mr) = my_rating {
            let Some(or) = opp_r else { continue };
            let diff = or - mr;
            if diff < shared.cfg.min_rating_diff || diff > shared.cfg.max_rating_diff {
                continue;
            }
            out.push((id, Some(or), (diff - ideal_delta).abs()));
        } else {
            out.push((id, opp_r, 0));
        }
    }
    out.sort_by_key(|item| item.2);
    out.into_iter().map(|(id, r, _)| (id, r)).collect()
}

fn parse_ratelimit_secs(body: &str) -> Option<u64> {
    let ok = parse_json(body).ok()?;
    ok.get("ratelimit")?.get_u64("seconds")
}

fn check_rating_window(
    shared: &BotShared,
    cat: &str,
    opp_rating: Option<i32>,
) -> Option<&'static str> {
    let my_rating = current_rating_for(shared, cat)?;
    let Some(opp_r) = opp_rating else {
        return Some("generic");
    };
    let diff = opp_r - my_rating;
    if diff > shared.cfg.max_rating_diff {
        Some("tooStrong")
    } else if diff < shared.cfg.min_rating_diff {
        Some("tooWeak")
    } else {
        None
    }
}

pub(super) fn handle_challenge(shared: &Arc<BotShared>, ch: &JsonValue) {
    let Some(challenge_id) = ch.get_str("id") else {
        return;
    };
    let challenger = ch.get("challenger");
    let challenger_id = challenger
        .and_then(|c| c.get_str("id"))
        .unwrap_or("")
        .to_ascii_lowercase();
    if challenger_id == shared.bot_id {
        return;
    }
    let opp_rating = challenger
        .and_then(|c| c.get_u64("rating"))
        .map(|v| v as i32);

    // Human challengers are always accepted without an Elo filter so the
    // bot spreads to more players. Only bot challengers keep the Elo window.
    let challenger_is_bot = challenger.and_then(|c| c.get_bool("bot")).unwrap_or(false)
        || challenger
            .and_then(|c| c.get_str("title"))
            .is_some_and(|t| t.eq_ignore_ascii_case("BOT"));

    let variant = ch
        .get("variant")
        .and_then(|v| v.get_str("key"))
        .unwrap_or("standard");
    let rated = ch.get_bool("rated").unwrap_or(false);
    let tc = ch.get("timeControl");
    let tc_type = tc.and_then(|t| t.get_str("type")).unwrap_or("");
    let limit_secs = tc.and_then(|t| t.get_u64("limit")).unwrap_or(0);
    let inc_secs = tc.and_then(|t| t.get_u64("increment")).unwrap_or(0);
    let cat = rating_category(limit_secs, inc_secs);

    let decline_reason = if variant != "standard" {
        Some("variant")
    } else if tc_type != "clock"
        || limit_secs < shared.cfg.min_time_secs
        || limit_secs > shared.cfg.max_time_secs
    {
        Some("timeControl")
    } else if rated && !shared.cfg.accept_rated {
        Some("casual")
    } else if !rated && !shared.cfg.accept_casual {
        Some("rated")
    } else if shared.active_games.load(Ordering::Relaxed) >= shared.cfg.max_concurrent_games {
        Some("later")
    } else if challenger_is_bot {
        check_rating_window(shared, cat, opp_rating)
    } else {
        None // human challengers accepted without Elo filter
    };

    let base = shared.cfg.lichess_base_url.trim_end_matches('/');
    if let Some(reason) = decline_reason {
        let url = format!("{base}/api/challenge/{challenge_id}/decline");
        let _ = http_post_form(&url, &shared.cfg.lichess_token, &[("reason", reason)], 10);
        eprintln!(
            "[challenge] declined id={challenge_id} from={challenger_id} (elo={opp_rating:?}) reason={reason}"
        );
    } else {
        let url = format!("{base}/api/challenge/{challenge_id}/accept");
        match http_post_form(&url, &shared.cfg.lichess_token, &[], 10) {
            Ok(r) if r.is_ok() => eprintln!(
                "[challenge] accepted id={challenge_id} from={challenger_id} (elo={opp_rating:?} {limit_secs}+{inc_secs} rated={rated})"
            ),
            Ok(r) => eprintln!(
                "[challenge] accept failed HTTP {} for {challenge_id}",
                r.status
            ),
            Err(e) => eprintln!("[challenge] accept error for {challenge_id}: {e}"),
        }
    }
}
