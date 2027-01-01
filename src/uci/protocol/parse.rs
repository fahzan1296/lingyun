//! Parser sub-perintah UCI: `position`, `go`, dan `setoption`.

use super::UciCommand;

pub(super) fn parse_position(tokens: &[&str]) -> UciCommand {
    if tokens.is_empty() {
        return UciCommand::Unknown("position".to_string());
    }
    let mut i = 0;
    let mut fen = None;
    let mut moves = Vec::new();

    if tokens[i] == "startpos" {
        i += 1;
    } else if tokens[i] == "fen" {
        i += 1;
        let mut fen_parts = Vec::new();
        while i < tokens.len() && tokens[i] != "moves" {
            fen_parts.push(tokens[i]);
            i += 1;
        }
        fen = Some(fen_parts.join(" "));
    }

    if i < tokens.len() && tokens[i] == "moves" {
        i += 1;
        while i < tokens.len() {
            moves.push(tokens[i].to_string());
            i += 1;
        }
    }

    UciCommand::Position { fen, moves }
}

pub(super) fn parse_go(tokens: &[&str]) -> UciCommand {
    let mut depth = None;
    let mut movetime = None;
    let mut wtime = None;
    let mut btime = None;
    let mut winc = None;
    let mut binc = None;
    let mut movestogo = None;
    let mut infinite = false;
    let mut ponder = false;
    let mut nodes = None;

    let mut i = 0;
    while i < tokens.len() {
        match tokens[i] {
            "perft" => {
                let d = tokens
                    .get(i + 1)
                    .and_then(|s| s.parse::<u32>().ok())
                    .unwrap_or(1);
                return UciCommand::Perft(d);
            }
            "depth" => {
                i += 1;
                depth = tokens.get(i).and_then(|s| s.parse().ok());
            }
            "movetime" => {
                i += 1;
                movetime = tokens.get(i).and_then(|s| s.parse().ok());
            }
            "wtime" => {
                i += 1;
                wtime = tokens.get(i).and_then(|s| s.parse().ok());
            }
            "btime" => {
                i += 1;
                btime = tokens.get(i).and_then(|s| s.parse().ok());
            }
            "winc" => {
                i += 1;
                winc = tokens.get(i).and_then(|s| s.parse().ok());
            }
            "binc" => {
                i += 1;
                binc = tokens.get(i).and_then(|s| s.parse().ok());
            }
            "movestogo" => {
                i += 1;
                movestogo = tokens.get(i).and_then(|s| s.parse().ok());
            }
            "infinite" => infinite = true,
            "ponder" => ponder = true,
            "nodes" => {
                i += 1;
                nodes = tokens.get(i).and_then(|s| s.parse().ok());
            }
            _ => {}
        }
        i += 1;
    }

    UciCommand::Go {
        depth,
        movetime,
        wtime,
        btime,
        winc,
        binc,
        movestogo,
        infinite,
        ponder,
        nodes,
    }
}

/// Uraikan `setoption name <nama multi-kata> [value <nilai multi-kata>]`.
pub(super) fn parse_setoption(tokens: &[&str]) -> UciCommand {
    let mut name_parts: Vec<&str> = Vec::new();
    let mut value_parts: Vec<&str> = Vec::new();
    let mut mode: u8 = 0;

    for &tok in tokens {
        if tok.eq_ignore_ascii_case("name") && mode == 0 {
            mode = 1;
            continue;
        }
        if tok.eq_ignore_ascii_case("value") && mode == 1 {
            mode = 2;
            continue;
        }
        match mode {
            1 => name_parts.push(tok),
            2 => value_parts.push(tok),
            _ => {}
        }
    }

    UciCommand::SetOption {
        name: name_parts.join(" "),
        value: value_parts.join(" "),
    }
}
