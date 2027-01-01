//! Konstanta dimensi/flag/panjang berkas model LY-Net v1.
//! Dipisah dari `mod.rs` agar tiap file ≤175 LOC kode (AGENTS.md).

use crate::core::types::types::*;

/// Magic identitas model Lingyun 1.
pub const LY_MAGIC: [u8x; 3] = *b"LY1";
/// Versi skema biner `.ly1` saat ini (dibekukan pada 1).
pub const LY_VERSION: u8x = 1;
/// Jumlah zona raja (king bucket) header v1.
pub const LY_KB: usizex = 12;
/// Jumlah King Input Buckets pada mode preview `LY_FLAG_KB4`.
pub const LY_KB4: usizex = 4;
/// Dimensi ruang fitur (12 jenis bidak x 64 petak).
pub const LY_F: usizex = 768;
/// Lebar akumulator per perspektif.
pub const LY_H_K: usizex = 512;
/// Dimensi vektor ancaman papan.
pub const LY_T_DIM: usizex = 32;
/// Lebar lapisan tersembunyi 1.
pub const LY_L1: usizex = 64;
/// Lebar lapisan tersembunyi 2.
pub const LY_L2: usizex = 32;
/// Jumlah zona keluaran fase halus.
pub const LY_PHASE_ZONES: usizex = 4;
/// Jumlah output triple-head (eval, sharpness, uncertainty).
pub const LY_OUT: usizex = 3;
/// Skala kuantisasi aktivasi SCReLU.
pub const LY_Q_SCALE: u32x = 256;
/// Flag header offset 48 (bit 0): bobot memakai shift fixed-point (S1>>16, L1>>6, L2>>6, Head>>12).
pub const LY_FLAG_QSCALED: u32x = 1;
/// Flag header offset 48 (bit 1): mode cepat Bullet-style SCReLU langsung pada akumulator.
pub const LY_FLAG_FAST_SCRELU: u32x = 2;
/// Flag header offset 48 (bit 2): mode cepat SCReLU 8 Output Phase Buckets (VNNI i16).
pub const LY_FLAG_SCRELU_OB8: u32x = 4;
/// Flag header offset 48 (bit 3): 4 King Input Buckets (`KB4`, v1 preview).
pub const LY_FLAG_KB4: u32x = 8;
/// Flag header offset 48 (bit 4): 16 King Buckets HM + Shared FT 1536 + Pairwise CReLU + OB8 (v1 preview).
pub const LY_FLAG_HM16_PW: u32x = 16;

/// Panjang header `.ly1` yang tepat dalam byte.
pub const LY_HEADER_LEN: usizex = 64;

/// Panjang tepat body bobot `.ly1` standar (1 king bucket) dalam byte.
pub const LY_BODY_LEN: usizex = (2 * LY_F * LY_H_K * 2)
    + (2 * LY_H_K * 2)
    + (6 * 64 * 2)
    + (2 * LY_H_K * LY_OUT * 2)
    + (LY_H_K * LY_L1 * 2)
    + (LY_L1 * 4)
    + (LY_L1 * LY_L2 * 2)
    + (LY_L2 * 4)
    + (LY_L2 * LY_PHASE_ZONES * LY_OUT * 2)
    + (LY_PHASE_ZONES * LY_OUT * 4);

/// Panjang tepat berkas `.ly1` standar (header + body) dalam byte.
pub const LY_FILE_LEN: usizex = LY_HEADER_LEN + LY_BODY_LEN;

/// Tambahan byte untuk 3 King Input Bucket ekstra (bucket 1..3) pada mode `LY_FLAG_KB4`.
pub const LY_KB4_EXTRA_LEN: usizex = (LY_KB4 - 1) * 2 * LY_F * LY_H_K * 2;

/// Panjang tepat berkas `.ly1` v1 preview dengan `LY_FLAG_KB4` (6.437.320 byte / 6,14 MiB).
pub const LY_FILE_LEN_KB4: usizex = LY_FILE_LEN + LY_KB4_EXTRA_LEN;
