//! FinnyTable 64-entri L2-resident (`2 persp x 2 mirror x 16 king buckets`)
//! untuk arsitektur preview `LY-Net v1 (HM16-H1536-PW-OB8)`.

use crate::core::position::board::position::Position;
use crate::core::position::board::square as sq;
use crate::core::types::types::*;
use crate::nn::model::{Hm16Weights, LY_HM16_H};
use crate::nn::simd::{add_i16_1536, add4_i16_1536, sub_add_i16_1536, sub_i16_1536};
use std::mem::MaybeUninit;

/// Satu entri cache akumulator `1536 i16` + snapshot bitboard untuk `(persp, mirror, bucket)`.
#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct Hm16FinnyEntry {
    pub acc: [i16x; LY_HM16_H],
    pub by_piece: [u64x; sq::PIECE_COUNT],
    pub valid: boolx,
}

impl Hm16FinnyEntry {
    pub const fn empty() -> Self {
        Self {
            acc: [0; LY_HM16_H],
            by_piece: [0; sq::PIECE_COUNT],
            valid: FALSE,
        }
    }
}

/// Cache FinnyTable 64-entri (`2 persp x 32 (mirror*16 + kb)`), ~200 KiB L2-resident.
pub struct Hm16FinnyTable {
    entries: Box<[[Hm16FinnyEntry; 32]; 2]>,
}

impl Hm16FinnyTable {
    pub fn new() -> Self {
        Self {
            entries: Box::new([[Hm16FinnyEntry::empty(); 32]; 2]),
        }
    }

    pub fn reset(&mut self) {
        for p in self.entries.iter_mut() {
            for e in p.iter_mut() {
                e.valid = FALSE;
            }
        }
    }

    /// Segarkan (delta atau penuh) akumulator untuk perspektif `persp` pada posisi `pos`
    /// dan kembalikan referensi akumulator `[i16; 1536]`.
    #[inline(always)]
    pub fn refresh_and_get(
        &mut self,
        persp: usizex,
        ks: usizex,
        pos: &Position,
        hm: &Hm16Weights,
    ) -> &[i16x; LY_HM16_H] {
        let (mirror, kb) = Hm16Weights::king_bucket_hm(persp, ks);
        let slot = (if mirror != 0 { 16 } else { 0 }) + kb;
        // SAFETY: `persp < 2`, `slot < 32`.
        let entry = unsafe {
            self.entries
                .get_unchecked_mut(persp)
                .get_unchecked_mut(slot)
        };

        if entry.valid && entry.by_piece == pos.by_piece {
            return &entry.acc;
        }

        if entry.valid {
            // Hitung delta jumlah fitur yang berubah; jika terlalu banyak, rebuild penuh lebih cepat.
            let mut rem_fks = [MaybeUninit::<usize>::uninit(); 32];
            let mut add_fks = [MaybeUninit::<usize>::uninit(); 32];
            let mut n_rem = 0usize;
            let mut n_add = 0usize;

            for pidx in 0..sq::PIECE_COUNT {
                let old_bb = entry.by_piece[pidx];
                let new_bb = pos.by_piece[pidx];
                if old_bb == new_bb {
                    continue;
                }
                let mut rem = old_bb & !new_bb;
                while rem != 0 {
                    let s = rem.trailing_zeros() as usizex;
                    rem &= rem - 1;
                    if n_rem < 32 {
                        rem_fks[n_rem].write(Hm16Weights::feature_idx(persp, mirror, pidx, s));
                        n_rem += 1;
                    }
                }
                let mut add = new_bb & !old_bb;
                while add != 0 {
                    let s = add.trailing_zeros() as usizex;
                    add &= add - 1;
                    if n_add < 32 {
                        add_fks[n_add].write(Hm16Weights::feature_idx(persp, mirror, pidx, s));
                        n_add += 1;
                    }
                }
            }

            if n_rem + n_add <= 14 {
                let pairs = n_rem.min(n_add);
                for i in 0..pairs {
                    sub_add_i16_1536(
                        &mut entry.acc,
                        hm.ft_row(kb, unsafe { rem_fks[i].assume_init() }),
                        hm.ft_row(kb, unsafe { add_fks[i].assume_init() }),
                    );
                }
                for fk in rem_fks[pairs..n_rem].iter() {
                    sub_i16_1536(&mut entry.acc, hm.ft_row(kb, unsafe { fk.assume_init() }));
                }
                for fk in add_fks[pairs..n_add].iter() {
                    add_i16_1536(&mut entry.acc, hm.ft_row(kb, unsafe { fk.assume_init() }));
                }
                entry.by_piece = pos.by_piece;
                return &entry.acc;
            }
        }

        // Full rebuild dengan 4-way fused add4_i16_1536.
        entry.acc = hm.b_ft;
        let mut fks = [0usize; 32];
        let mut nf = 0usize;
        for (pidx, &orig_bb) in pos.by_piece.iter().enumerate() {
            let mut bb = orig_bb;
            while bb != 0 {
                let s = bb.trailing_zeros() as usizex;
                bb &= bb - 1;
                if nf < 32 {
                    fks[nf] = Hm16Weights::feature_idx(persp, mirror, pidx, s);
                    nf += 1;
                }
            }
        }
        let mut i = 0;
        while i + 4 <= nf {
            add4_i16_1536(
                &mut entry.acc,
                hm.ft_row(kb, fks[i]),
                hm.ft_row(kb, fks[i + 1]),
                hm.ft_row(kb, fks[i + 2]),
                hm.ft_row(kb, fks[i + 3]),
            );
            i += 4;
        }
        while i < nf {
            add_i16_1536(&mut entry.acc, hm.ft_row(kb, fks[i]));
            i += 1;
        }
        entry.by_piece = pos.by_piece;
        entry.valid = TRUE;
        &entry.acc
    }
}
