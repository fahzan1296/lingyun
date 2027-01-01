//! Utilitas penguraian protokol UCI dan perintah diagnostik (`perft`, `bench`, `eval`, `d`).

mod parse;
#[cfg(test)]
mod tests;

use parse::{parse_go, parse_position, parse_setoption};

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
