//! Tabel serangan kuda, raja, pion, dan 8-ray slider yang dibangun saat kompilasi.

use crate::core::position::board::square as sq;
use crate::core::types::square_of;
use crate::core::types::types::*;

pub const KNIGHT_OFFSETS: [i32x; 8] = [17, 15, 10, 6, -6, -10, -15, -17];
pub const BISHOP_DIRS: [i32x; 4] = [9, 7, -7, -9];
pub const ROOK_DIRS: [i32x; 4] = [8, 1, -1, -8];

pub(super) const RAY_N: usizex = 0;
pub(super) const RAY_NE: usizex = 1;
pub(super) const RAY_E: usizex = 2;
pub(super) const RAY_SE: usizex = 3;
pub(super) const RAY_S: usizex = 4;
pub(super) const RAY_SW: usizex = 5;
pub(super) const RAY_W: usizex = 6;
pub(super) const RAY_NW: usizex = 7;

const fn direction_delta(dir: i32x) -> (i32x, i32x) {
    match dir {
        9 => (1, 1),
        7 => (-1, 1),
        -7 => (1, -1),
        -9 => (-1, -1),
        8 => (0, 1),
        1 => (1, 0),
        -1 => (-1, 0),
        -8 => (0, -1),
        17 => (1, 2),
        15 => (-1, 2),
        10 => (2, 1),
        6 => (2, -1),
        -6 => (-2, -1),
        -10 => (-2, 1),
        -15 => (-1, -2),
        -17 => (1, -2),
        _ => (0, 0),
    }
}

const fn build_knight() -> [u64x; 64] {
    let mut out = [0u64; 64];
    let mut sq_i = 0usize;
    while sq_i < 64 {
        let mut mask = 0u64;
        let f = sq::file_of(sq_i as u32x) as i32x;
        let r = sq::rank_of(sq_i as u32x) as i32x;
        let mut i = 0usize;
        while i < 8 {
            let (df, dr) = direction_delta(KNIGHT_OFFSETS[i]);
            let (nf, nr) = (f + df, r + dr);
            if nf >= 0 && nf < 8 && nr >= 0 && nr < 8 {
                mask |= 1u64 << square_of(nf as u32x, nr as u32x);
            }
            i += 1;
        }
        out[sq_i] = mask;
        sq_i += 1;
    }
    out
}

const fn build_king() -> [u64x; 64] {
    let mut out = [0u64; 64];
    let mut i = 0usize;
    while i < 64 {
        let mut mask = 0u64;
        let f = sq::file_of(i as u32x) as i32x;
        let r = sq::rank_of(i as u32x) as i32x;
        let mut df = -1i32;
        while df <= 1 {
            let mut dr = -1i32;
            while dr <= 1 {
                if (df != 0 || dr != 0) && f + df >= 0 && f + df < 8 && r + dr >= 0 && r + dr < 8 {
                    mask |= 1u64 << (((r + dr) * 8 + (f + df)) as u32x);
                }
                dr += 1;
            }
            df += 1;
        }
        out[i] = mask;
        i += 1;
    }
    out
}

const fn build_pawn_attacks() -> [[u64x; 64]; 2] {
    let mut out = [[0u64; 64]; 2];
    let mut i = 0usize;
    while i < 64 {
        let f = sq::file_of(i as u32x) as i32x;
        let r = sq::rank_of(i as u32x) as i32x;
        let mut w = 0u64;
        if f > 0 && r < 7 {
            w |= 1u64 << (((r + 1) * 8 + (f - 1)) as u32x);
        }
        if f < 7 && r < 7 {
            w |= 1u64 << (((r + 1) * 8 + (f + 1)) as u32x);
        }
        out[sq::COLOR_WHITE as usizex][i] = w;
        let mut b = 0u64;
        if f > 0 && r > 0 {
            b |= 1u64 << (((r - 1) * 8 + (f - 1)) as u32x);
        }
        if f < 7 && r > 0 {
            b |= 1u64 << (((r - 1) * 8 + (f + 1)) as u32x);
        }
        out[sq::COLOR_BLACK as usizex][i] = b;
        i += 1;
    }
    out
}

#[allow(clippy::manual_range_contains)]
const fn build_ray_mask(sq_index: u32x, df: i32x, dr: i32x) -> u64x {
    let mut mask = 0u64;
    let mut f = sq::file_of(sq_index) as i32x;
    let mut r = sq::rank_of(sq_index) as i32x;
    loop {
        f += df;
        r += dr;
        if f < 0 || f > 7 || r < 0 || r > 7 {
            break;
        }
        mask |= 1u64 << ((r * 8 + f) as u32x);
    }
    mask
}

const fn build_rays() -> [[u64x; 64]; 8] {
    let mut out = [[0u64; 64]; 8];
    let mut i = 0usize;
    while i < 64 {
        let s = i as u32x;
        out[RAY_N][i] = build_ray_mask(s, 0, 1);
        out[RAY_NE][i] = build_ray_mask(s, 1, 1);
        out[RAY_E][i] = build_ray_mask(s, 1, 0);
        out[RAY_SE][i] = build_ray_mask(s, 1, -1);
        out[RAY_S][i] = build_ray_mask(s, 0, -1);
        out[RAY_SW][i] = build_ray_mask(s, -1, -1);
        out[RAY_W][i] = build_ray_mask(s, -1, 0);
        out[RAY_NW][i] = build_ray_mask(s, -1, 1);
        i += 1;
    }
    out
}

pub(super) static KNIGHT_ATTACKS: [u64x; 64] = build_knight();
pub(super) static KING_ATTACKS: [u64x; 64] = build_king();
pub(super) static PAWN_ATTACKS: [[u64x; 64]; 2] = build_pawn_attacks();
pub(super) static RAYS: [[u64x; 64]; 8] = build_rays();
