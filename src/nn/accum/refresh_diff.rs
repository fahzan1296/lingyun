//! Helper diff fitur inkremental untuk `FinnyTable::refresh_ks`:
//! pengumpul fitur berubah + delta PSQT dan penerap kernel SIMD terpadu.

use super::{FinnyEntry, psqt_piece_contrib, rel_sq};
use crate::core::types::types::*;
use crate::nn::model::LyModel;
use crate::nn::simd::{
    add_i16_512, sub_add_i16_512, sub_i16_512, sub2_add1_i16_512, sub2_add2_i16_512,
};

/// Kumpulkan indeks fitur berubah dan akumulasi delta PSQT untuk satu bitboard diff.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(super) fn collect_diff(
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
pub(super) fn apply_feature_diffs(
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
