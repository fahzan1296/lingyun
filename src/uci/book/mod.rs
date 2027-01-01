//! Opening book Polyglot (`.bin`) untuk host UCI.
//!
//! Modul ini hanya membaca file `.bin` dan memilih langkah legal berbobot
//! berdasarkan hash Polyglot posisi.

mod polyglot;
mod polyglot_keys;

pub use polyglot::{PolyglotBook, SplitMix64};
