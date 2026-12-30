//! Kernel AVX-512F+BW & VNNI untuk lapisan L1 matmul berpasangan (512 -> 64).

use crate::core::types::types::*;

#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
pub(super) unsafe fn l1_matmul_pair_512x64_vnni<const SHIFT: u32>(
    activated: &[i16x; 512],
    w_pair: &[[i16x; 128]; 256],
    bias: &[i32x; 64],
    l1_max: i32x,
) -> [i16x; 64] {
    use std::arch::x86_64::*;
    let b_ptr = bias.as_ptr();
    let mut acc0 = unsafe { _mm512_loadu_si512(b_ptr as *const __m512i) };
    let mut acc1 = unsafe { _mm512_loadu_si512(b_ptr.add(16) as *const __m512i) };
    let mut acc2 = unsafe { _mm512_loadu_si512(b_ptr.add(32) as *const __m512i) };
    let mut acc3 = unsafe { _mm512_loadu_si512(b_ptr.add(48) as *const __m512i) };

    let act_pairs = activated.as_ptr() as *const i32;
    for chunk in 0..16 {
        let base = chunk * 16;
        let pv = unsafe { _mm512_loadu_si512(act_pairs.add(base) as *const __m512i) };
        let mut mask = _mm512_test_epi32_mask(pv, pv);
        while mask != 0 {
            let b = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let k = base + b;
            let pair = unsafe { *act_pairs.add(k) };
            let va = _mm512_set1_epi32(pair);
            let row = unsafe { w_pair.get_unchecked(k).as_ptr() };
            unsafe {
                let w0 = _mm512_loadu_si512(row as *const __m512i);
                let w1 = _mm512_loadu_si512(row.add(32) as *const __m512i);
                let w2 = _mm512_loadu_si512(row.add(64) as *const __m512i);
                let w3 = _mm512_loadu_si512(row.add(96) as *const __m512i);
                acc0 = _mm512_dpwssd_epi32(acc0, va, w0);
                acc1 = _mm512_dpwssd_epi32(acc1, va, w1);
                acc2 = _mm512_dpwssd_epi32(acc2, va, w2);
                acc3 = _mm512_dpwssd_epi32(acc3, va, w3);
            }
        }
    }

    if SHIFT > 0 {
        acc0 = _mm512_srai_epi32::<SHIFT>(acc0);
        acc1 = _mm512_srai_epi32::<SHIFT>(acc1);
        acc2 = _mm512_srai_epi32::<SHIFT>(acc2);
        acc3 = _mm512_srai_epi32::<SHIFT>(acc3);
    }
    let zero = _mm512_setzero_si512();
    let vmax = _mm512_set1_epi32(l1_max);
    acc0 = _mm512_min_epi32(_mm512_max_epi32(acc0, zero), vmax);
    acc1 = _mm512_min_epi32(_mm512_max_epi32(acc1, zero), vmax);
    acc2 = _mm512_min_epi32(_mm512_max_epi32(acc2, zero), vmax);
    acc3 = _mm512_min_epi32(_mm512_max_epi32(acc3, zero), vmax);

    let mut out = [0i16; 64];
    let o_ptr = out.as_mut_ptr();
    unsafe {
        _mm256_storeu_si256(o_ptr as *mut __m256i, _mm512_cvtepi32_epi16(acc0));
        _mm256_storeu_si256(o_ptr.add(16) as *mut __m256i, _mm512_cvtepi32_epi16(acc1));
        _mm256_storeu_si256(o_ptr.add(32) as *mut __m256i, _mm512_cvtepi32_epi16(acc2));
        _mm256_storeu_si256(o_ptr.add(48) as *mut __m256i, _mm512_cvtepi32_epi16(acc3));
    }
    out
}

#[target_feature(enable = "avx512f,avx512bw")]
pub(super) unsafe fn l1_matmul_pair_512x64_avx512<const SHIFT: u32>(
    activated: &[i16x; 512],
    w_pair: &[[i16x; 128]; 256],
    bias: &[i32x; 64],
    l1_max: i32x,
) -> [i16x; 64] {
    use std::arch::x86_64::*;
    let b_ptr = bias.as_ptr();
    let mut acc0 = unsafe { _mm512_loadu_si512(b_ptr as *const __m512i) };
    let mut acc1 = unsafe { _mm512_loadu_si512(b_ptr.add(16) as *const __m512i) };
    let mut acc2 = unsafe { _mm512_loadu_si512(b_ptr.add(32) as *const __m512i) };
    let mut acc3 = unsafe { _mm512_loadu_si512(b_ptr.add(48) as *const __m512i) };

    let act_pairs = activated.as_ptr() as *const i32;
    for chunk in 0..16 {
        let base = chunk * 16;
        let pv = unsafe { _mm512_loadu_si512(act_pairs.add(base) as *const __m512i) };
        let mut mask = _mm512_test_epi32_mask(pv, pv);
        while mask != 0 {
            let b = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let k = base + b;
            let pair = unsafe { *act_pairs.add(k) };
            let va = _mm512_set1_epi32(pair);
            let row = unsafe { w_pair.get_unchecked(k).as_ptr() };
            unsafe {
                let w0 = _mm512_loadu_si512(row as *const __m512i);
                let w1 = _mm512_loadu_si512(row.add(32) as *const __m512i);
                let w2 = _mm512_loadu_si512(row.add(64) as *const __m512i);
                let w3 = _mm512_loadu_si512(row.add(96) as *const __m512i);
                acc0 = _mm512_add_epi32(acc0, _mm512_madd_epi16(va, w0));
                acc1 = _mm512_add_epi32(acc1, _mm512_madd_epi16(va, w1));
                acc2 = _mm512_add_epi32(acc2, _mm512_madd_epi16(va, w2));
                acc3 = _mm512_add_epi32(acc3, _mm512_madd_epi16(va, w3));
            }
        }
    }

    if SHIFT > 0 {
        acc0 = _mm512_srai_epi32::<SHIFT>(acc0);
        acc1 = _mm512_srai_epi32::<SHIFT>(acc1);
        acc2 = _mm512_srai_epi32::<SHIFT>(acc2);
        acc3 = _mm512_srai_epi32::<SHIFT>(acc3);
    }
    let zero = _mm512_setzero_si512();
    let vmax = _mm512_set1_epi32(l1_max);
    acc0 = _mm512_min_epi32(_mm512_max_epi32(acc0, zero), vmax);
    acc1 = _mm512_min_epi32(_mm512_max_epi32(acc1, zero), vmax);
    acc2 = _mm512_min_epi32(_mm512_max_epi32(acc2, zero), vmax);
    acc3 = _mm512_min_epi32(_mm512_max_epi32(acc3, zero), vmax);

    let mut out = [0i16; 64];
    let o_ptr = out.as_mut_ptr();
    unsafe {
        _mm256_storeu_si256(o_ptr as *mut __m256i, _mm512_cvtepi32_epi16(acc0));
        _mm256_storeu_si256(o_ptr.add(16) as *mut __m256i, _mm512_cvtepi32_epi16(acc1));
        _mm256_storeu_si256(o_ptr.add(32) as *mut __m256i, _mm512_cvtepi32_epi16(acc2));
        _mm256_storeu_si256(o_ptr.add(48) as *mut __m256i, _mm512_cvtepi32_epi16(acc3));
    }
    out
}
