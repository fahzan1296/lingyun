//! Pembaca opening book format Polyglot (`.bin`) tanpa dependensi eksternal.
//!
//! Mendukung pencarian biner atas entri 16-byte big-endian `(key, move, weight, learn)`,
//! hash Zobrist standar Polyglot (781 kunci), konversi rokade ke UCI standar, dan fallback
//! otomatis apabila file `.bin` belum tersedia.

use std::fs;
use std::path::Path;

use lingyun::core::position::board::move_::{FLAG_NONE, MoveList, uci_to_move};
use lingyun::core::position::board::position::Position;
use lingyun::core::position::board::square as sq;
use lingyun::core::position::movegen::generate::generate_legal;

use super::polyglot_keys::POLYGLOT_KEYS;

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

/// Konversi indeks bidak Lingyun (`0..12`, `P..K` lalu `p..k`) ke indeks Polyglot (`0..12`, `bP,wP..bK,wK`).
#[inline(always)]
fn lingyun_to_poly_piece(piece: usize) -> Option<usize> {
    if piece >= sq::PIECE_COUNT {
        return None;
    }
    let color = sq::piece_color(piece) as usize; // 0 = white, 1 = black
    let kind = sq::piece_kind(piece); // 0=P, 1=N, 2=B, 3=R, 4=Q, 5=K
    // Polyglot: 0=bP, 1=wP, 2=bN, 3=wN, ..., 10=bK, 11=wK
    Some(kind * 2 + (color ^ 1))
}

/// Periksa apakah terdapat bidak pion pihak yang melangkah yang bisa menangkap en-passant ke `ep_sq`.
fn has_ep_capturer(pos: &Position, ep_sq: u32) -> bool {
    let ep_file = (ep_sq % 8) as i32;
    let pawn_rank = if pos.turn == sq::COLOR_WHITE {
        4i32
    } else {
        3i32
    };
    let pawn_piece = sq::make_piece(pos.turn, sq::PIECE_PAWN);
    for df in [-1i32, 1i32] {
        let f = ep_file + df;
        if (0..8).contains(&f) {
            let s = (pawn_rank * 8 + f) as usize;
            if pos.board_of[s] == pawn_piece {
                return true;
            }
        }
    }
    false
}

/// Hitung hash Zobrist 64-bit standar Polyglot untuk `pos`.
pub fn polyglot_hash(pos: &Position) -> u64 {
    let mut h: u64 = 0;
    for s in 0..64usize {
        if let Some(poly_p) = lingyun_to_poly_piece(pos.board_of[s]) {
            h ^= POLYGLOT_KEYS[64 * poly_p + s];
        }
    }
    if (pos.castling & sq::CASTLE_WK) != 0 {
        h ^= POLYGLOT_KEYS[768];
    }
    if (pos.castling & sq::CASTLE_WQ) != 0 {
        h ^= POLYGLOT_KEYS[769];
    }
    if (pos.castling & sq::CASTLE_BK) != 0 {
        h ^= POLYGLOT_KEYS[770];
    }
    if (pos.castling & sq::CASTLE_BQ) != 0 {
        h ^= POLYGLOT_KEYS[771];
    }
    if pos.ep < 64 && has_ep_capturer(pos, pos.ep) {
        h ^= POLYGLOT_KEYS[772 + (pos.ep as usize % 8)];
    }
    if pos.turn == sq::COLOR_WHITE {
        h ^= POLYGLOT_KEYS[780];
    }
    h
}

/// Terjemahkan langkah 16-bit Polyglot ke string UCI standar (termasuk normalisasi rokade).
fn decode_poly_move(pos: &Position, raw: u16) -> String {
    let to_file = (raw & 0x7) as u8;
    let to_rank = ((raw >> 3) & 0x7) as u8;
    let from_file = ((raw >> 6) & 0x7) as u8;
    let from_rank = ((raw >> 9) & 0x7) as u8;
    let promo = (raw >> 12) & 0x7;

    let from_sq = (from_rank * 8 + from_file) as usize;
    let is_king = sq::piece_kind(pos.board_of[from_sq]) == sq::PIECE_KING;
    let mut adj_to_file = to_file;
    if is_king && from_file == 4 {
        if from_rank == 0 && to_rank == 0 && to_file == 7 {
            adj_to_file = 6; // e1h1 -> e1g1
        } else if from_rank == 0 && to_rank == 0 && to_file == 0 {
            adj_to_file = 2; // e1a1 -> e1c1
        } else if from_rank == 7 && to_rank == 7 && to_file == 7 {
            adj_to_file = 6; // e8h8 -> e8g8
        } else if from_rank == 7 && to_rank == 7 && to_file == 0 {
            adj_to_file = 2; // e8a8 -> e8c8
        }
    }

    let mut out = String::with_capacity(5);
    out.push((b'a' + from_file) as char);
    out.push((b'1' + from_rank) as char);
    out.push((b'a' + adj_to_file) as char);
    out.push((b'1' + to_rank) as char);
    match promo {
        1 => out.push('n'),
        2 => out.push('b'),
        3 => out.push('r'),
        4 => out.push('q'),
        _ => {}
    }
    out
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
