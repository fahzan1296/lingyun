//! Pembangunan cache layout SIMD (`w_s1_simd`, `w_l1_pair`, `w_l2_pair`, mask)
//! dan generator model sintetis untuk pengujian & benchmark LY-Net v1.

use super::{LY_H_K, LY_L1, LY_L2, LY_OUT, LY_T_DIM, LyModel};
use crate::core::types::types::*;

impl LyModel {
    /// Bangun ulang seluruh cache layout SIMD (`w_s1_simd`, `w_l1_pair`, `w_l2_pair`, mask) dari bobot utama.
    #[allow(clippy::needless_range_loop)]
    pub fn rebuild_simd_cache(&mut self) {
        for p in 0..2 {
            for h in 0..LY_H_K {
                for o in 0..LY_OUT {
                    self.w_s1_simd[p][o][h] = self.w_s1[p][h][o];
                }
            }
            let mut mask: u32x = 0;
            for (ti, row) in self.w_film[p].iter().enumerate() {
                if row[LY_H_K / 2..].iter().any(|&v| v != 0) {
                    mask |= 1u32 << ti;
                }
            }
            self.w_film_mask[p] = mask;
            let mut bsum: i32x = 0;
            for ti in 0..LY_T_DIM {
                bsum += self.b_film[p][ti];
            }
            self.b_film_sum[p] = bsum;
            self.w_s1_aux_nonzero[p] = self.w_s1_simd[p][1].iter().any(|&v| v != 0)
                || self.w_s1_simd[p][2].iter().any(|&v| v != 0);
        }

        let mut s1_t_mask: u32x = 0;
        for (ti, row) in self.w_s1_t.iter().enumerate() {
            if row[0] != 0 || row[1] != 0 || row[2] != 0 {
                s1_t_mask |= 1u32 << ti;
            }
        }
        self.w_s1_t_mask = s1_t_mask;
        let mut s1_tact_mask: u32x = 0;
        for (ti, &w) in self.w_s1_tactical.iter().enumerate() {
            if w != 0 {
                s1_tact_mask |= 1u32 << ti;
            }
        }
        self.w_s1_tactical_mask = s1_tact_mask;


        for b in 0..8 {
            for p in 0..2 {
                let col = b * 2 + p;
                for h in 0..LY_H_K {
                    self.w_ob8_simd[b][p][h] = self.w_l1[h][col];
                }
            }
        }
        for k in 0..(LY_H_K / 2) {
            for j in 0..LY_L1 {
                self.w_l1_pair[k][2 * j] = self.w_l1[2 * k][j];
                self.w_l1_pair[k][2 * j + 1] = self.w_l1[2 * k + 1][j];
            }
        }
        for k in 0..(LY_L1 / 2) {
            for j in 0..LY_L2 {
                self.w_l2_pair[k][2 * j] = self.w_l2[2 * k][j];
                self.w_l2_pair[k][2 * j + 1] = self.w_l2[2 * k + 1][j];
            }
        }
    }

    /// Buat model sintetis terkalibrasi (materi PSQT + bobot non-nol deterministik)
    /// untuk pengujian dan benchmark jalur penuh LY-Net v1 tanpa berkas `.ly1` eksternal.
    #[allow(clippy::needless_range_loop)]
    pub fn synthetic_bench() -> Box<Self> {
        let mut m = Box::new(Self::empty());
        let piece_vals: [i16x; 6] = [200, 640, 660, 1000, 1800, 0];
        for (k, &v) in piece_vals.iter().enumerate() {
            for s in 0..64 {
                m.w_psqt[k][s] = v;
            }
        }
        for (i, w) in m.w_k.iter_mut().enumerate() {
            *w = ((i.wrapping_mul(13) % 9) as i16x) - 4;
        }
        for p in 0..2 {
            for h in 0..LY_H_K {
                m.w_s1[p][h][0] = if (h & 3) == 0 { 1 } else { 0 };
                m.w_s1[p][h][1] = 0;
                m.w_s1[p][h][2] = 0;
            }
        }
        for i in 0..LY_H_K {
            for j in 0..LY_L1 {
                m.w_l1[i][j] = (((i + j) % 5) as i16x) - 2;
            }
        }
        for i in 0..LY_L1 {
            for j in 0..LY_L2 {
                m.w_l2[i][j] = (((i + j) % 3) as i16x) - 1;
            }
        }
        m.rebuild_simd_cache();
        m.loaded = TRUE;
        m
    }
}
