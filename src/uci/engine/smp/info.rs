//! Format baris `info` UCI (score, pv, wdl) untuk hasil pencarian.

use lingyun::core::position::board::move_::{FLAG_NONE, move_to_uci};
use lingyun::core::types::types::SCORE_INF;
use lingyun::search::negamax::node::MATE_MARGIN;
use lingyun::search::types::SearchResult;

pub(super) fn format_move(m: u16) -> String {
    let mut buf = [0u8; 6];
    let len = move_to_uci(m, &mut buf);
    std::str::from_utf8(&buf[..len])
        .unwrap_or("0000")
        .to_string()
}

fn score_str(score: i32) -> String {
    if score.abs() > SCORE_INF - MATE_MARGIN {
        let moves = (SCORE_INF - score.abs() + 1) / 2;
        format!("mate {}", if score < 0 { -moves } else { moves })
    } else {
        format!("cp {}", score)
    }
}

fn pv_text(result: &SearchResult) -> String {
    let best_text = format_move(result.best_move);
    let parts: Vec<String> = result.pv[..result.pv_len]
        .iter()
        .copied()
        .filter(|&m| m != 0 && m != FLAG_NONE)
        .map(format_move)
        .collect();
    if parts.is_empty() {
        best_text
    } else {
        parts.join(" ")
    }
}

fn wdl_text(score: i32) -> String {
    if score.abs() > SCORE_INF - MATE_MARGIN {
        return if score > 0 {
            "1000 0 0".to_string()
        } else {
            "0 0 1000".to_string()
        };
    }
    let cp = score.clamp(-3000, 3000) as f64;
    let w_raw = 1.0 / (1.0 + (-cp / 400.0).exp());
    let draw = 0.5 * (1.0 - (2.0 * w_raw - 1.0).abs());
    let win = (1.0 - draw) * w_raw;
    let loss = 1.0 - win - draw;
    format!(
        "{} {} {}",
        (win * 1000.0).round() as i32,
        (draw * 1000.0).round() as i32,
        (loss * 1000.0).round() as i32
    )
}

pub(super) fn print_info(
    result: &SearchResult,
    elapsed_ms: u64,
    multipv: Option<usize>,
    show_wdl: bool,
    print_line: fn(&str),
) {
    let ms = elapsed_ms.max(1);
    let nps = result.nodes.saturating_mul(1000) / ms;
    let mp = multipv.map(|m| format!("multipv {m} ")).unwrap_or_default();
    let wdl = if show_wdl {
        format!(" wdl {}", wdl_text(result.score))
    } else {
        String::new()
    };
    print_line(&format!(
        "info depth {} score {}{} nodes {} time {} nps {} {mp}pv {}",
        result.depth.max(1),
        score_str(result.score),
        wdl,
        result.nodes,
        ms,
        nps,
        pv_text(result)
    ));
}
