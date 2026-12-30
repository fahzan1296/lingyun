//! Lightweight curated opening book keyed by Lingyun's exact Zobrist hash (`Position.key`).
//!
//! Low-cost, high-impact mechanism:
//! - Instant 0ms moves in the opening (conserves clock for middlegame/endgame).
//! - Weighted randomization across 24+ sound classical/hypermodern lines prevents repetitive games
//!   and produces far more diverse FEN training datasets.

mod polyglot;
mod polyglot_keys;

use std::collections::HashMap;

use lingyun::core::position::board::execution::do_move;
use lingyun::core::position::board::move_::{FLAG_NONE, MoveList, uci_to_move};
use lingyun::core::position::board::position::Position;
use lingyun::core::position::fen::parse as fen_parse;
use lingyun::core::position::movegen::generate::generate_legal;
use lingyun_training_core::network::model::SplitMix64;

const STARTPOS: &[u8] = b"rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

/// Sound opening lines with relative weights (UCI move sequences from startpos).
const BOOK_LINES: &[(&[&str], u16)] = &[
    // Ruy Lopez
    (
        &[
            "e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6", "b5a4", "g8f6", "e1g1", "f8e7",
        ],
        20,
    ),
    (
        &[
            "e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "g8f6", "e1g1", "f6e4", "d2d4", "f8e7",
        ],
        12,
    ),
    // Italian Game
    (
        &[
            "e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "f8c5", "c2c3", "g8f6", "d2d3", "d7d6",
        ],
        18,
    ),
    (
        &[
            "e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "g8f6", "d2d3", "f8c5", "c2c3", "d7d6",
        ],
        15,
    ),
    // Scotch Game
    (
        &[
            "e2e4", "e7e5", "g1f3", "b8c6", "d2d4", "e5d4", "f3d4", "g8f6", "b1c3", "f8b4",
        ],
        10,
    ),
    // Sicilian Najdorf / Classical / Dragon / Kan
    (
        &[
            "e2e4", "c7c5", "g1f3", "d7d6", "d2d4", "c5d4", "f3d4", "g8f6", "b1c3", "a7a6",
        ],
        20,
    ),
    (
        &[
            "e2e4", "c7c5", "g1f3", "b8c6", "d2d4", "c5d4", "f3d4", "g8f6", "b1c3", "e7e5",
        ],
        14,
    ),
    (
        &[
            "e2e4", "c7c5", "g1f3", "e7e6", "d2d4", "c5d4", "f3d4", "a7a6", "f1d3", "g8f6",
        ],
        12,
    ),
    (
        &[
            "e2e4", "c7c5", "b1c3", "b8c6", "g2g3", "g7g6", "f1g2", "f8g7", "d2d3", "d7d6",
        ],
        10,
    ),
    // French Defense
    (
        &[
            "e2e4", "e7e6", "d2d4", "d7d5", "b1c3", "g8f6", "e4e5", "f6d7", "f2f4", "c7c5",
        ],
        14,
    ),
    (
        &[
            "e2e4", "e7e6", "d2d4", "d7d5", "b1d2", "g8f6", "e4e5", "f6d7", "f1d3", "c7c5",
        ],
        12,
    ),
    // Caro-Kann Defense
    (
        &[
            "e2e4", "c7c6", "d2d4", "d7d5", "b1c3", "d5e4", "c3e4", "c8f5", "e4g3", "f5g6",
        ],
        14,
    ),
    (
        &[
            "e2e4", "c7c6", "d2d4", "d7d5", "e4e5", "c8f5", "g1f3", "e7e6", "f1e2", "c6c5",
        ],
        12,
    ),
    // Queen's Gambit Declined & Slav
    (
        &[
            "d2d4", "d7d5", "c2c4", "e7e6", "b1c3", "g8f6", "c1g5", "f8e7", "e2e3", "e8g8",
        ],
        20,
    ),
    (
        &[
            "d2d4", "d7d5", "c2c4", "c7c6", "g1f3", "g8f6", "b1c3", "d5c4", "a2a4", "c8f5",
        ],
        16,
    ),
    (
        &[
            "d2d4", "d7d5", "c2c4", "e7e6", "g1f3", "g8f6", "g2g3", "f8e7", "f1g2", "e8g8",
        ],
        14,
    ),
    // Nimzo-Indian & Queen's Indian
    (
        &[
            "d2d4", "g8f6", "c2c4", "e7e6", "b1c3", "f8b4", "e2e3", "e8g8", "f1d3", "d7d5",
        ],
        18,
    ),
    (
        &[
            "d2d4", "g8f6", "c2c4", "e7e6", "g1f3", "b7b6", "g2g3", "c8b7", "f1g2", "f8e7",
        ],
        12,
    ),
    // King's Indian & Grunfeld
    (
        &[
            "d2d4", "g8f6", "c2c4", "g7g6", "b1c3", "f8g7", "e2e4", "d7d6", "g1f3", "e8g8",
        ],
        16,
    ),
    (
        &[
            "d2d4", "g8f6", "c2c4", "g7g6", "b1c3", "d7d5", "c4d5", "f6d5", "e2e4", "d5c3",
        ],
        12,
    ),
    // London System
    (
        &[
            "d2d4", "d7d5", "c1f4", "g8f6", "e2e3", "c7c5", "c2c3", "b8c6", "b1d2", "e7e6",
        ],
        12,
    ),
    // English Opening
    (
        &[
            "c2c4", "e7e5", "b1c3", "g8f6", "g1f3", "b8c6", "g2g3", "f8b4", "f1g2", "e8g8",
        ],
        14,
    ),
    (
        &[
            "c2c4", "c7c5", "g1f3", "g8f6", "b1c3", "b8c6", "g2g3", "g7g6", "f1g2", "f8g7",
        ],
        10,
    ),
    // Reti Opening
    (
        &[
            "g1f3", "d7d5", "g2g3", "g8f6", "f1g2", "c7c6", "e1g1", "c8f5", "d2d3", "e7e6",
        ],
        10,
    ),
];

use self::polyglot::PolyglotBook;
use std::path::Path;

pub struct OpeningBook {
    entries: HashMap<u64, Vec<(&'static str, u16)>>,
    polyglot: Option<PolyglotBook>,
}

impl OpeningBook {
    pub fn build() -> Self {
        let mut entries: HashMap<u64, Vec<(&'static str, u16)>> = HashMap::new();
        for &(line, weight) in BOOK_LINES {
            let mut pos = Position::new();
            fen_parse(&mut pos, STARTPOS);
            let mut list = MoveList::new();
            for &uci in line {
                generate_legal(&mut pos, &mut list);
                let mv = uci_to_move(uci.as_bytes(), &list);
                if mv == FLAG_NONE {
                    break;
                }
                let bucket = entries.entry(pos.key).or_default();
                if let Some(existing) = bucket.iter_mut().find(|(m, _)| *m == uci) {
                    existing.1 = existing.1.saturating_add(weight);
                } else {
                    bucket.push((uci, weight));
                }
                do_move(&mut pos, mv);
            }
        }
        let polyglot = Self::try_load_polyglot();
        Self { entries, polyglot }
    }

    fn try_load_polyglot() -> Option<PolyglotBook> {
        let mut candidates: Vec<String> = Vec::new();
        for key in ["LINGYUN_BOOK", "POLYGLOT_BOOK"] {
            if let Ok(val) = std::env::var(key)
                && !val.trim().is_empty()
            {
                candidates.push(val.trim().to_string());
            }
        }
        for p in [
            "books/Perfect2023.bin",
            "books/Perfect_2023.bin",
            "books/perfect2023.bin",
            "/data/home/lingyun/books/Perfect2023.bin",
            "/data/home/lingyun/books/Perfect_2023.bin",
        ] {
            candidates.push(p.to_string());
        }
        for path in candidates {
            let pb = Path::new(&path);
            if pb.is_file()
                && let Some(book) = PolyglotBook::from_file(pb)
            {
                return Some(book);
            }
        }
        None
    }

    /// Pick a weighted-random legal book move for `pos`, returning its UCI string.
    pub fn probe(&self, pos: &mut Position, rng: &mut SplitMix64) -> Option<String> {
        if let Some(ref pg) = self.polyglot
            && let Some(mv) = pg.probe(pos, rng)
        {
            return Some(mv);
        }
        let candidates = self.entries.get(&pos.key)?;
        if candidates.is_empty() {
            return None;
        }
        let mut legal = MoveList::new();
        generate_legal(pos, &mut legal);

        let valid: Vec<(&str, u32)> = candidates
            .iter()
            .filter_map(|&(uci, w)| {
                let mv = uci_to_move(uci.as_bytes(), &legal);
                if mv != FLAG_NONE {
                    Some((uci, w as u32))
                } else {
                    None
                }
            })
            .collect();

        let total_weight: u32 = valid.iter().map(|(_, w)| *w).sum();
        if total_weight == 0 {
            return None;
        }
        let mut pick = (rng.next() as u32) % total_weight;
        for (uci, w) in valid {
            if pick < w {
                return Some(uci.to_string());
            }
            pick -= w;
        }
        None
    }

    pub fn position_count(&self) -> usize {
        self.entries.len()
    }

    pub fn polyglot_info(&self) -> Option<(&str, usize)> {
        self.polyglot
            .as_ref()
            .map(|p| (p.path.as_str(), p.entry_count()))
    }
}
