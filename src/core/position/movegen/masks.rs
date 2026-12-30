//! Masker pembangkit gerakan.

use crate::core::types::types::*;

/// Masker baris pertama (rank 1).
pub const RANK_1_MASK: u64x = 0xFF;
/// Masker baris kedelapan (rank 8).
pub const RANK_8_MASK: u64x = 0xFF00000000000000;
/// Masker berkas pertama (file a).
pub const FILE_A_MASK: u64x = 0x0101010101010101;
/// Masker berkas kedelapan (file h).
pub const FILE_H_MASK: u64x = 0x8080808080808080;
