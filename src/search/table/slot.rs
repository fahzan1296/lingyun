//! Format slot atomik 16-byte, cluster 64-byte (4-way set-associative, pas 1 cache line),
//! konstanta flag TT, packing bit, dan normalisasi skor mate.

use std::sync::atomic::AtomicU64;

use crate::core::types::types::*;

/// Jumlah slot default tabel transposisi (pangkat dua: 1.048.576 entri = 16 MiB).
pub const TT_DEFAULT_BUCKETS: usizex = 1_048_576;
/// Jumlah slot per cluster (4 × 16 byte = 64 byte, tepat satu cache line x86_64).
pub const CLUSTER_WAYS: usizex = 4;
/// Penanda generasi awal.
pub const TT_EMPTY: u32x = 0;
/// Skor tersimpan adalah nilai eksak posisi.
pub const FLAG_EXACT: u8x = 0;
/// Skor tersimpan adalah batas bawah (fail-high / beta cutoff).
pub const FLAG_LOWER: u8x = 1;
/// Skor tersimpan adalah batas atas (fail-low / alpha tidak naik).
pub const FLAG_UPPER: u8x = 2;

/// Ambang batas skor mate untuk normalisasi relatif-ply di tabel transposisi.
const TT_MATE_BOUND: i32x = SCORE_INF - 1000;

/// Normalisasi skor pencarian menjadi relatif-root sebelum disimpan ke TT.
#[inline(always)]
pub fn to_tt_score(score: i32x, ply: u32x) -> i32x {
    if score > TT_MATE_BOUND {
        score + ply as i32x
    } else if score < -TT_MATE_BOUND {
        score - ply as i32x
    } else {
        score
    }
}

/// Kembalikan skor TT relatif-root menjadi relatif-ply saat probe.
#[inline(always)]
pub fn from_tt_score(score: i32x, ply: u32x) -> i32x {
    if score > TT_MATE_BOUND {
        score - ply as i32x
    } else if score < -TT_MATE_BOUND {
        score + ply as i32x
    } else {
        score
    }
}

/// Satu hasil entri tabel transposisi yang telah di-unpack.
#[derive(Clone, Copy, Debug, Default)]
pub struct Entry {
    /// Kunci Zobrist posisi.
    pub key: u64x,
    /// Skor tersimpan (centipawn atau mate ter-normalisasi).
    pub score: i32x,
    /// Kedalaman pencarian dalam ply.
    pub depth: u16x,
    /// Flag batas: `FLAG_EXACT`, `FLAG_LOWER`, atau `FLAG_UPPER`.
    pub flag: u8x,
    /// Langkah terbaik yang ditemukan pada posisi ini.
    pub best_move: u16x,
    /// Generasi pencarian (6-bit) saat entri ditulis.
    pub generation: u32x,
}

/// Slot atomik 16-byte untuk hashing lockless (`key_xor = key ^ data`).
#[repr(C, align(16))]
pub struct AtomicSlot {
    pub(super) key_xor: AtomicU64,
    pub(super) data: AtomicU64,
}

impl AtomicSlot {
    #[inline(always)]
    pub(super) fn empty() -> Self {
        Self {
            key_xor: AtomicU64::new(0),
            data: AtomicU64::new(0),
        }
    }
}

/// Cluster 4-way set-associative berukuran tepat 64 byte (1 cache line CPU).
#[repr(C, align(64))]
pub struct Cluster {
    pub(super) ways: [AtomicSlot; CLUSTER_WAYS],
}

impl Cluster {
    #[inline(always)]
    pub(super) fn empty() -> Self {
        Self {
            ways: [
                AtomicSlot::empty(),
                AtomicSlot::empty(),
                AtomicSlot::empty(),
                AtomicSlot::empty(),
            ],
        }
    }
}

#[inline(always)]
pub(super) fn pack_data(
    score: i32x,
    best_move: u16x,
    depth: u16x,
    flag: u8x,
    generation: u32x,
) -> u64x {
    let s = (score as u32) as u64;
    let m = (best_move as u64) << 32;
    let d = ((depth.min(255) as u8) as u64) << 48;
    let f = ((flag & 0x03) as u64) << 56;
    let g = ((generation & 0x3F) as u64) << 58;
    s | m | d | f | g
}

#[inline(always)]
pub(super) fn unpack_data(key: u64x, data: u64x) -> Entry {
    Entry {
        key,
        score: (data as u32) as i32x,
        best_move: ((data >> 32) & 0xFFFF) as u16x,
        depth: ((data >> 48) & 0xFF) as u16x,
        flag: ((data >> 56) & 0x03) as u8x,
        generation: ((data >> 58) & 0x3F) as u32x,
    }
}
