//! Antarmuka host UCI (stdin/stdout) untuk mesin Lingyun.
//! Modul ini berada di crate host (`src/uci`) sehingga `src/core` tetap murni
//! `#![no_std]` tanpa dependensi std.

pub mod book;
pub mod engine;
pub mod protocol;
pub mod simd;

pub use engine::Engine;
pub use engine::commands::handle_command;
