//! Konversi shard biner `.bin` Lingyun menjadi CSV (ke stdout atau berkas).
//!
//! Penggunaan: `ly-bin2csv <input.bin> [output.csv]`

use std::io::{self, Write};
use std::path::PathBuf;

use lingyun_training_core::dataset::read::DatasetReader;

const RESULT: [&str; 4] = ["unfinished", "white_win", "black_win", "draw"];

/// Potong buffer byte pada byte NUL pertama.
fn trim_nul(buf: &[u8]) -> &[u8] {
    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    &buf[..end]
}

/// Escape string sesuai aturan CSV RFC 4180.
fn csv_escape(s: &str) -> String {
    if s.contains([',', '"', '\n', '\r']) {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_string()
    }
}

fn main() -> io::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let input = args.get(1).map(PathBuf::from).unwrap_or_else(|| {
        eprintln!("Usage: ly-bin2csv <input.bin> [output.csv]");
        std::process::exit(2);
    });
    let mut out: Box<dyn Write> = match args.get(2) {
        Some(p) => Box::new(std::fs::File::create(p)?),
        None => Box::new(io::stdout()),
    };

    let mut reader = DatasetReader::open(&input)?;
    writeln!(
        out,
        "key,fen,score_cp,side_to_move,game_result,ply,move_uci,pv_line,nodes,depth,time_ms,mate_score,game_id,clock_ms"
    )?;
    for rec in reader.by_ref() {
        let key = rec.key;
        let score_cp = rec.score_cp;
        let side_to_move = rec.side_to_move;
        let game_result = rec.game_result;
        let ply = rec.ply;
        let nodes = rec.nodes;
        let depth = rec.depth;
        let time_ms = rec.time_ms;
        let mate_score = rec.mate_score;
        let game_id = rec.game_id;
        let clock_ms = rec.clock_ms;
        let fen = String::from_utf8_lossy(trim_nul(&rec.fen)).into_owned();
        let mv = String::from_utf8_lossy(trim_nul(&rec.move_uci)).into_owned();
        let pv = String::from_utf8_lossy(trim_nul(&rec.pv_line)).into_owned();
        writeln!(
            out,
            "{:016x},{},{},{},{},{},{},{},{},{},{},{},{},{}",
            key,
            csv_escape(&fen),
            score_cp,
            if side_to_move == 0 { "white" } else { "black" },
            RESULT
                .get(game_result as usize)
                .copied()
                .unwrap_or("unknown"),
            ply,
            csv_escape(&mv),
            csv_escape(&pv),
            nodes,
            depth,
            time_ms,
            mate_score,
            game_id,
            clock_ms,
        )?;
    }
    Ok(())
}
