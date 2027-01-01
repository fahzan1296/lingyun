//! Pembaca opening book format Polyglot (`.bin`) tanpa dependensi eksternal.
//!
//! Mendukung pencarian biner atas entri 16-byte big-endian `(key, move, weight, learn)`,
//! hash Zobrist standar Polyglot (781 kunci), konversi rokade ke UCI standar, dan fallback
//! otomatis apabila file `.bin` belum tersedia.

use std::fs;
use std::path::Path;

use lingyun::core::position::board::move_::{FLAG_NONE, MoveList, uci_to_move};
use lingyun::core::position::board::position::Position;
use lingyun::core::position::movegen::generate::generate_legal;

mod hash;
use hash::decode_poly_move;
pub use hash::polyglot_hash;

/// RNG SplitMix64 lokal untuk pemilihan langkah book secara acak berbobot.
#[derive(Debug, Clone, Copy)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[allow(clippy::should_implement_trait)]
    pub fn next(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }
}

const ENTRY_SIZE: usize = 16;

/// Entri Polyglot `.bin` terdekode.
#[derive(Clone, Copy, Debug)]
struct Entry {
    key: u64,
    raw_move: u16,
    weight: u16,
}

/// Opening book Polyglot (`.bin`) yang telah terurut berdasarkan `key`.
pub struct PolyglotBook {
    entries: Vec<Entry>,
    #[allow(dead_code)]
    pub path: String,
}

impl PolyglotBook {
    /// Muat file opening book Polyglot `.bin` dari disk.
    pub fn from_file(path: &Path) -> Option<Self> {
        let bytes = fs::read(path).ok()?;
        if bytes.len() < ENTRY_SIZE {
            return None;
        }
        let count = bytes.len() / ENTRY_SIZE;
        let mut entries = Vec::with_capacity(count);
        for chunk in bytes.as_chunks::<ENTRY_SIZE>().0 {
            let key = u64::from_be_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
            ]);
            let raw_move = u16::from_be_bytes([chunk[8], chunk[9]]);
            let weight = u16::from_be_bytes([chunk[10], chunk[11]]);
            entries.push(Entry {
                key,
                raw_move,
                weight,
            });
        }
        // Pastikan terurut jika file eksternal belum sepenuhnya sorted.
        if !entries.windows(2).all(|w| w[0].key <= w[1].key) {
            entries.sort_by_key(|e| e.key);
        }
        Some(Self {
            entries,
            path: path.display().to_string(),
        })
    }

    #[allow(dead_code)]
    pub fn entry_count(&self) -> usize {
        self.entries.len()
    }

    /// Cari langkah legal berbobot untuk `pos` menggunakan pencarian biner Polyglot.
    pub fn probe(&self, pos: &mut Position, rng: &mut SplitMix64) -> Option<String> {
        let key = polyglot_hash(pos);
        let idx = self.entries.partition_point(|e| e.key < key);
        if idx >= self.entries.len() || self.entries[idx].key != key {
            return None;
        }
        let mut legal = MoveList::new();
        generate_legal(pos, &mut legal);

        let mut valid: Vec<(String, u32)> = Vec::new();
        let mut i = idx;
        while i < self.entries.len() && self.entries[i].key == key {
            let e = self.entries[i];
            i += 1;
            if e.weight == 0 {
                continue;
            }
            let uci = decode_poly_move(pos, e.raw_move);
            if uci_to_move(uci.as_bytes(), &legal) != FLAG_NONE {
                valid.push((uci, e.weight as u32));
            }
        }
        let total: u32 = valid.iter().map(|(_, w)| *w).sum();
        if total == 0 {
            return None;
        }
        let mut pick = (rng.next() as u32) % total;
        for (uci, w) in valid {
            if pick < w {
                return Some(uci);
            }
            pick -= w;
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lingyun::core::position::fen::parse as fen_parse;

    #[test]
    fn startpos_polyglot_hash_matches_spec() {
        let mut pos = Position::new();
        fen_parse(
            &mut pos,
            b"rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        );
        assert_eq!(polyglot_hash(&pos), 0x463b96181691fc9c);
    }

    #[test]
    fn after_e4_polyglot_hash_matches_spec() {
        let mut pos = Position::new();
        fen_parse(
            &mut pos,
            b"rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1",
        );
        assert_eq!(polyglot_hash(&pos), 0x823c9b50fd114196);
    }

    #[test]
    fn probe_selects_legal_book_move() {
        let mut pos = Position::new();
        fen_parse(
            &mut pos,
            b"rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        );
        let key = polyglot_hash(&pos);
        // e2e4: from=12 (e2), to=28 (e4), tanpa promosi.
        let raw: u16 = 28 | (12 << 6);
        let book = PolyglotBook {
            entries: vec![Entry {
                key,
                raw_move: raw,
                weight: 1,
            }],
            path: String::new(),
        };
        let mut rng = SplitMix64::new(1);
        let mv = book.probe(&mut pos, &mut rng);
        assert_eq!(mv.as_deref(), Some("e2e4"));
    }
}
