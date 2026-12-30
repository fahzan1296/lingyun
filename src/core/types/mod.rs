//! Jenis inti: bilangan bulat lebar tetap, intrinsik, dan item runtime.
//! Engine tidak pernah mengalokasi dan tidak pernah mengambil pointer ke
//! blok heap, jadi seluruh engine berbicara dengan bilangan bulat ini.

pub mod intrinsics;
pub mod lang;

#[allow(clippy::module_inception)]
pub mod types;

pub use intrinsics::*;
pub use types::*;

/// Jumlah petak pada papan catur.
pub const SQ_COUNT: u32x = 64;

/// Berkas papan dari suatu petak, 0..8 (`a`..`h`).
#[inline(always)]
pub const fn file_of(sq: u32x) -> u32x {
    sq & 7
}

/// Rank papan dari suatu petak, 0..8 (`1`..`8`).
#[inline(always)]
pub const fn rank_of(sq: u32x) -> u32x {
    sq >> 3
}

/// Indeks petak dari berkas dan rank; tanpa pemeriksaan batas.
#[inline(always)]
pub const fn square_of(file: u32x, rank: u32x) -> u32x {
    (rank << 3) | file
}

/// Benar jika indeks petak ada di papan.
#[inline(always)]
pub const fn is_valid_square(sq: u32x) -> boolx {
    sq < SQ_COUNT
}
