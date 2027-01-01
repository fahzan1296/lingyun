//! Utilitas penguraian protokol UCI dan perintah diagnostik (`perft`, `bench`, `eval`, `d`).

mod parse;
#[cfg(test)]
mod tests;

use parse::{parse_go, parse_position, parse_setoption};

#[allow(dead_code)]
/// Uraikan string gerakan UCI menjadi kotak asal/tujuan dan flag promosi.
/// Mengembalikan `None` pada masukan yang tidak valid (tidak pernah panic).
pub fn parse_uci_move(move_str: &str) -> Option<(u8, u8, Option<char>)> {
    let bytes = move_str.as_bytes();
    if bytes.len() < 4 || bytes.len() > 5 {
        return None;
    }
    let (ff, fr, tf, tr) = (bytes[0], bytes[1], bytes[2], bytes[3]);
    if !(b'a'..=b'h').contains(&ff)
        || !(b'1'..=b'8').contains(&fr)
        || !(b'a'..=b'h').contains(&tf)
        || !(b'1'..=b'8').contains(&tr)
    {
        return None;
    }
    let from_sq = (ff - b'a') + (fr - b'1') * 8;
    let to_sq = (tf - b'a') + (tr - b'1') * 8;
    let promo = if bytes.len() == 5 {
        match bytes[4] {
            b'q' | b'r' | b'b' | b'n' => Some(bytes[4] as char),
            _ => return None,
        }
    } else {
        None
    };
    Some((from_sq, to_sq, promo))
}

#[allow(dead_code)]
/// Format gerakan sebagai string UCI.
pub fn format_uci_move(from: u8, to: u8, promo: Option<char>) -> String {
    let mut result = String::with_capacity(5);
    result.push(((from % 8) + b'a') as char);
    result.push(((from / 8) + b'1') as char);
    result.push(((to % 8) + b'a') as char);
    result.push(((to / 8) + b'1') as char);
    if let Some(p) = promo {
        result.push(p);
    }
    result
}

/// Tipe perintah UCI dan perintah bantu CLI yang didukung Lingyun.
#[derive(Debug, PartialEq)]
pub enum UciCommand {
    Uci,
    IsReady,
    UciNewGame,
    Position {
        fen: Option<String>,
        moves: Vec<String>,
    },
    Go {
        depth: Option<u32>,
        movetime: Option<u64>,
        wtime: Option<u64>,
        btime: Option<u64>,
        winc: Option<u64>,
        binc: Option<u64>,
        movestogo: Option<u32>,
        infinite: bool,
        ponder: bool,
        nodes: Option<u64>,
    },
    Perft(u32),
    Bench(Option<u32>),
    Eval,
    Display,
    Stop,
    PonderHit,
    Quit,
    SetOption {
        name: String,
        value: String,
    },
    Unknown(String),
}

/// Uraikan satu baris perintah UCI menjadi struktur perintah.
pub fn parse_command(line: &str) -> UciCommand {
    let line = line.trim();
    let tokens: Vec<&str> = line.split_whitespace().collect();
    if tokens.is_empty() {
        return UciCommand::Unknown(line.to_string());
    }
    match tokens[0] {
        "uci" => UciCommand::Uci,
        "isready" => UciCommand::IsReady,
        "ucinewgame" => UciCommand::UciNewGame,
        "position" => parse_position(&tokens[1..]),
        "go" => parse_go(&tokens[1..]),
        "perft" => {
            let depth = tokens
                .get(1)
                .and_then(|s| s.parse::<u32>().ok())
                .unwrap_or(1);
            UciCommand::Perft(depth)
        }
        "bench" => UciCommand::Bench(tokens.get(1).and_then(|s| s.parse::<u32>().ok())),
        "eval" => UciCommand::Eval,
        "d" => UciCommand::Display,
        "stop" => UciCommand::Stop,
        "ponderhit" => UciCommand::PonderHit,
        "quit" => UciCommand::Quit,
        "setoption" => parse_setoption(&tokens[1..]),
        _ => UciCommand::Unknown(line.to_string()),
    }
}
