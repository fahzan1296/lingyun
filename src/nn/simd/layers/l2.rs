//! Kernel AVX-512 VNNI, AVX-512F+BW, dan AVX2 untuk lapisan L2 matmul berpasangan (64 -> 32).

use crate::core::types::types::*;

#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
pub(super) unsafe fn l2_matmul_pair_64x32_vnni(
    l1: &[i16x; 64],
    w_pair: &[[i16x; 64]; 32],
    bias: &[i32x; 32],
) -> [i32x; 32] {
    use std::arch::x86_64::*;
    let b_ptr = bias.as_ptr();
    let mut acc0 = unsafe { _mm512_loadu_si512(b_ptr as *const __m512i) };
    let mut acc1 = unsafe { _mm512_loadu_si512(b_ptr.add(16) as *const __m512i) };

    let l1_pairs = l1.as_ptr() as *const i32;
    for chunk in 0..2 {
        let base = chunk * 16;
        let pv = unsafe { _mm512_loadu_si512(l1_pairs.add(base) as *const __m512i) };
        let mut mask = _mm512_test_epi32_mask(pv, pv);
        while mask != 0 {
            let b = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let k = base + b;
            let pair = unsafe { *l1_pairs.add(k) };
            let va = _mm512_set1_epi32(pair);
            let row = unsafe { w_pair.get_unchecked(k).as_ptr() };
            unsafe {
                let w0 = _mm512_loadu_si512(row as *const __m512i);
                let w1 = _mm512_loadu_si512(row.add(32) as *const __m512i);
                acc0 = _mm512_dpwssd_epi32(acc0, va, w0);
                acc1 = _mm512_dpwssd_epi32(acc1, va, w1);
            }
        }
    }

    let mut out = [0i32; 32];
    let o_ptr = out.as_mut_ptr();
    unsafe {
        _mm512_storeu_si512(o_ptr as *mut __m512i, acc0);
        _mm512_storeu_si512(o_ptr.add(16) as *mut __m512i, acc1);
    }
    out
}

#[target_feature(enable = "avx512f,avx512bw")]
pub(super) unsafe fn l2_matmul_pair_64x32_avx512(
    l1: &[i16x; 64],
    w_pair: &[[i16x; 64]; 32],
    bias: &[i32x; 32],
) -> [i32x; 32] {
    use std::arch::x86_64::*;
    let b_ptr = bias.as_ptr();
    let mut acc0 = unsafe { _mm512_loadu_si512(b_ptr as *const __m512i) };
    let mut acc1 = unsafe { _mm512_loadu_si512(b_ptr.add(16) as *const __m512i) };

    let l1_pairs = l1.as_ptr() as *const i32;
    for chunk in 0..2 {
        let base = chunk * 16;
        let pv = unsafe { _mm512_loadu_si512(l1_pairs.add(base) as *const __m512i) };
        let mut mask = _mm512_test_epi32_mask(pv, pv);
        while mask != 0 {
            let b = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let k = base + b;
            let pair = unsafe { *l1_pairs.add(k) };
            let va = _mm512_set1_epi32(pair);
            let row = unsafe { w_pair.get_unchecked(k).as_ptr() };
            unsafe {
                let w0 = _mm512_loadu_si512(row as *const __m512i);
                let w1 = _mm512_loadu_si512(row.add(32) as *const __m512i);
                acc0 = _mm512_add_epi32(acc0, _mm512_madd_epi16(va, w0));
                acc1 = _mm512_add_epi32(acc1, _mm512_madd_epi16(va, w1));
            }
        }
    }

    let mut out = [0i32; 32];
    let o_ptr = out.as_mut_ptr();
    unsafe {
        _mm512_storeu_si512(o_ptr as *mut __m512i, acc0);
        _mm512_storeu_si512(o_ptr.add(16) as *mut __m512i, acc1);
    }
    out
}

#[target_feature(enable = "avx2")]
pub(super) unsafe fn l2_matmul_pair_64x32_avx2(
    l1: &[i16x; 64],
    w_pair: &[[i16x; 64]; 32],
    bias: &[i32x; 32],
) -> [i32x; 32] {
    use std::arch::x86_64::*;
    let b_ptr = bias.as_ptr();
    let mut a0 = unsafe { _mm256_loadu_si256(b_ptr as *const __m256i) };
    let mut a1 = unsafe { _mm256_loadu_si256(b_ptr.add(8) as *const __m256i) };
    let mut a2 = unsafe { _mm256_loadu_si256(b_ptr.add(16) as *const __m256i) };
    let mut a3 = unsafe { _mm256_loadu_si256(b_ptr.add(24) as *const __m256i) };

    let zero_v = _mm256_setzero_si256();
    let l1_pairs = l1.as_ptr() as *const i32;
    for chunk in 0..4 {
        let base = chunk * 8;
        let pv = unsafe { _mm256_loadu_si256(l1_pairs.add(base) as *const __m256i) };
        let zmask = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(pv, zero_v)));
        let mut mask = (!zmask) & 0xff;
        while mask != 0 {
            let b = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let k = base + b;
            let pair = unsafe { *l1_pairs.add(k) };
            let va = _mm256_set1_epi32(pair);
            let row = unsafe { w_pair.get_unchecked(k).as_ptr() };
            unsafe {
                a0 = _mm256_add_epi32(
                    a0,
                    _mm256_madd_epi16(va, _mm256_loadu_si256(row as *const __m256i)),
                );
                a1 = _mm256_add_epi32(
                    a1,
                    _mm256_madd_epi16(va, _mm256_loadu_si256(row.add(16) as *const __m256i)),
                );
                a2 = _mm256_add_epi32(
                    a2,
                    _mm256_madd_epi16(va, _mm256_loadu_si256(row.add(32) as *const __m256i)),
                );
                a3 = _mm256_add_epi32(
                    a3,
                    _mm256_madd_epi16(va, _mm256_loadu_si256(row.add(48) as *const __m256i)),
                );
            }
        }
    }

    let mut out = [0i32; 32];
    let o_ptr = out.as_mut_ptr();
    unsafe {
        _mm256_storeu_si256(o_ptr as *mut __m256i, a0);
        _mm256_storeu_si256(o_ptr.add(8) as *mut __m256i, a1);
        _mm256_storeu_si256(o_ptr.add(16) as *mut __m256i, a2);
        _mm256_storeu_si256(o_ptr.add(24) as *mut __m256i, a3);
    }
    out
}
