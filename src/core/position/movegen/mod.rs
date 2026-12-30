//! Pembangkit gerakan: masker, tabel serangan, dan pembangkit per bidak.

pub mod attacks;
pub mod bitboard;
pub mod generate;
pub mod masks;
pub mod zobrist;
pub use generate::generate_legal;
pub use generate::perft;

pub use bitboard as bi;
