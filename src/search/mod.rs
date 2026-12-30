//! Modul pencarian alpha-beta, PVS, quiescence, tabel transposisi, dan move ordering.
//! Backend evaluasi: LY-Net v1 (`src/nn`) dengan fallback PSQT inti.

pub mod negamax;
pub mod ordering;
pub mod table;
pub mod types;
