//! Pembaruan inkremental 1-pass SIMD (`sub_add`, `sub2_add1`, `sub2_add2`)
//! dan rebuild penuh entri FinnyTable per petak raja (`add4`) beserta delta PSQT O(1),
//! mendukung 1-bucket maupun 4 King Input Buckets (`LY_FLAG_KB4`).

use super::{FinnyEntry, FinnyTable, psqt_piece_contrib, rel_sq};
use crate::core::position::board::position::Position;
use crate::core::position::board::square as sq;
use crate::core::types::types::*;
use crate::nn::model::LyModel;
use crate::nn::simd::{
    add_i16_512, add4_i16_512, sub_add_i16_512, sub_i16_512, sub2_add1_i16_512, sub2_add2_i16_512,
};

/// Kumpulkan indeks fitur berubah dan akumulasi delta PSQT untuk satu bitboard diff.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn collect_diff(
    mut bb: u64x,
    mirror: usizex,
    ks: usizex,
    pidx: usizex,
    out: &mut [u16; 32],
    n: &mut usizex,
    model: &LyModel,
    persp: usizex,
) -> i32x {
    let mut delta: i32x = 0;
    while bb != 0 {
        let s = bb.trailing_zeros() as usizex;
        bb &= bb - 1;
        let rel = rel_sq(mirror, ks, s);
        // SAFETY: jumlah total bidak papan <= 32, sehingga `*n < 32`.
        unsafe { *out.get_unchecked_mut(*n) = ((pidx << 6) | rel) as u16 };
        *n += 1;
        delta += psqt_piece_contrib(model, persp, pidx, s);
    }
    delta
}

/// Terapkan daftar fitur hapus/tambah ke akumulator menggunakan kernel SIMD terpadu.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn apply_feature_diffs(
    entry: &mut FinnyEntry,
    model: &LyModel,
    persp: usizex,
    kb: usizex,
    rem: &[u16; 32],
    rn: usizex,
    add: &[u16; 32],
    an: usizex,
) {
    let r = |fk: u16| model.feature_row_kb(persp, kb, fk as usizex);
    match (rn, an) {
        (0, 0) => {}
        (1, 1) => sub_add_i16_512(&mut entry.acc, r(rem[0]), r(add[0])),
        (2, 1) => sub2_add1_i16_512(&mut entry.acc, r(rem[0]), r(rem[1]), r(add[0])),
        (2, 2) => sub2_add2_i16_512(&mut entry.acc, r(rem[0]), r(rem[1]), r(add[0]), r(add[1])),
        _ => {
            let (mut ri, mut ai) = (0usize, 0usize);
            while ri + 1 < rn && ai + 1 < an {
                sub2_add2_i16_512(
                    &mut entry.acc,
                    r(rem[ri]),
                    r(rem[ri + 1]),
                    r(add[ai]),
                    r(add[ai + 1]),
                );
                ri += 2;
                ai += 2;
            }
            while ri < rn && ai < an {
                sub_add_i16_512(&mut entry.acc, r(rem[ri]), r(add[ai]));
                ri += 1;
                ai += 1;
            }
            while ri < rn {
                sub_i16_512(&mut entry.acc, r(rem[ri]));
                ri += 1;
            }
            while ai < an {
                add_i16_512(&mut entry.acc, r(add[ai]));
                ai += 1;
            }
        }
    }
}

impl FinnyTable {
    /// Segarkan satu entri secara inkremental 1-pass untuk `(persp, ks)`,
    /// atau hitung ulang penuh terpadu (`add4_i16_512`) pada kunjungan pertama petak raja `ks`.
    /// Sekaligus memelihara `entry.psqt_side` secara inkremental O(1).
    #[inline]
    pub fn refresh_ks(&mut self, persp: usizex, ks: u32x, pos: &Position, model: &LyModel) {
        let ks_idx = ks as usizex;
        let kb = LyModel::king_bucket(persp, ks_idx);
        let mirror = if sq::file_of(ks) > 3 { 1 } else { 0 };
        let entry = self.entry_ks(persp, ks_idx);

        if entry.valid {
            let (mut rem_fk, mut add_fk) = ([0u16; 32], [0u16; 32]);
            let (mut rem_n, mut add_n, mut psqt_delta) = (0usize, 0usize, 0i32);

            for pidx in 0..sq::PIECE_COUNT {
                // SAFETY: `pidx < PIECE_COUNT` (12).
                let old_bb = unsafe { *entry.by_piece.get_unchecked(pidx) };
                let new_bb = unsafe { *pos.by_piece.get_unchecked(pidx) };
                if old_bb == new_bb {
                    continue;
                }
                psqt_delta -= collect_diff(
                    old_bb & !new_bb,
                    mirror,
                    ks_idx,
                    pidx,
                    &mut rem_fk,
                    &mut rem_n,
                    model,
                    persp,
                );
                psqt_delta += collect_diff(
                    new_bb & !old_bb,
                    mirror,
                    ks_idx,
                    pidx,
                    &mut add_fk,
                    &mut add_n,
                    model,
                    persp,
                );
                unsafe { *entry.by_piece.get_unchecked_mut(pidx) = new_bb };
            }

            entry.psqt_side += psqt_delta;
            apply_feature_diffs(entry, model, persp, kb, &rem_fk, rem_n, &add_fk, add_n);
            return;
        }

        // Hitung ulang penuh terpadu 4-fitur/pass saat petak raja `ks` pertama kali dikunjungi.
        entry.by_piece = pos.by_piece;
        entry.valid = TRUE;
        entry.acc = model.b_acc[persp];
        let mut add_fk = [0u16; 32];
        let mut add_n: usizex = 0;
        let mut psqt_sum: i32x = 0;
        for pidx in 0..sq::PIECE_COUNT {
            // SAFETY: `pidx < PIECE_COUNT` (12).
            let bb = unsafe { *pos.by_piece.get_unchecked(pidx) };
            if bb != 0 {
                psqt_sum += collect_diff(
                    bb,
                    mirror,
                    ks_idx,
                    pidx,
                    &mut add_fk,
                    &mut add_n,
                    model,
                    persp,
                );
            }
        }
        let r = |fk: u16| model.feature_row_kb(persp, kb, fk as usizex);
        let mut ai: usizex = 0;
        while ai + 3 < add_n {
            add4_i16_512(
                &mut entry.acc,
                r(add_fk[ai]),
                r(add_fk[ai + 1]),
                r(add_fk[ai + 2]),
                r(add_fk[ai + 3]),
            );
            ai += 4;
        }
        while ai < add_n {
            add_i16_512(&mut entry.acc, r(add_fk[ai]));
            ai += 1;
        }
        entry.psqt_side = psqt_sum;
    }
}
