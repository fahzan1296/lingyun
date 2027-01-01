//! Opening book Polyglot (`.bin`) untuk host UCI.
//!
//! Modul ini hanya membaca file `.bin` dan memilih langkah legal berbobot
//! berdasarkan hash Polyglot posisi.

mod polyglot;
mod polyglot_keys;

pub use polyglot::{PolyglotBook, SplitMix64};

use std::path::Path;

use lingyun::core::position::board::position::Position;

/// Buka book dari path dan pilih langkah berbobot untuk `pos`.
/// Mengembalikan string UCI langkah atau `None` bila tidak ada entri yang cocok.
pub fn probe_path(path: &str, pos: &mut Position) -> Option<String> {
    let pb = Path::new(path);
    let book = PolyglotBook::from_file(pb)?;
    let mut rng = SplitMix64::new(pos.key ^ 0x9e3779b97f4a7c15);
    book.probe(pos, &mut rng)
}
