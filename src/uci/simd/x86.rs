#![allow(dead_code, unsafe_op_in_unsafe_fn)]
//! Kernel AVX-512F+BW dan AVX2 untuk utilitas SIMD host UCI.

use lingyun::nn::model::{LY_H_K, LY_L1};

#[target_feature(enable = "avx512f,avx512bw")]
pub(super) unsafe fn add_i8_to_i16_avx512(acc: &mut [i16; LY_H_K], weights: &[i8; LY_H_K]) {
    use std::arch::x86_64::*;
    let mut i = 0usize;
    while i < LY_H_K {
        let w8 = _mm256_loadu_si256(weights.as_ptr().add(i) as *const __m256i);
        let w16 = _mm512_cvtepi8_epi16(w8);
        let a16 = _mm512_loadu_si512(acc.as_ptr().add(i) as *const __m512i);
        _mm512_storeu_si512(
            acc.as_mut_ptr().add(i) as *mut __m512i,
            _mm512_add_epi16(a16, w16),
        );
        i += 32;
    }
}

#[target_feature(enable = "avx512f,avx512bw")]
pub(super) unsafe fn sub_i8_to_i16_avx512(acc: &mut [i16; LY_H_K], weights: &[i8; LY_H_K]) {
    use std::arch::x86_64::*;
    let mut i = 0usize;
    while i < LY_H_K {
        let w8 = _mm256_loadu_si256(weights.as_ptr().add(i) as *const __m256i);
        let w16 = _mm512_cvtepi8_epi16(w8);
        let a16 = _mm512_loadu_si512(acc.as_ptr().add(i) as *const __m512i);
        _mm512_storeu_si512(
            acc.as_mut_ptr().add(i) as *mut __m512i,
            _mm512_sub_epi16(a16, w16),
        );
        i += 32;
    }
}

#[target_feature(enable = "avx2")]
pub(super) unsafe fn add_i8_to_i16_avx2(acc: &mut [i16; LY_H_K], weights: &[i8; LY_H_K]) {
    use std::arch::x86_64::*;
    let mut i = 0usize;
    while i < LY_H_K {
        let w8 = _mm_loadu_si128(weights.as_ptr().add(i) as *const __m128i);
        let w16 = _mm256_cvtepi8_epi16(w8);
        let a16 = _mm256_loadu_si256(acc.as_ptr().add(i) as *const __m256i);
        _mm256_storeu_si256(
            acc.as_mut_ptr().add(i) as *mut __m256i,
            _mm256_add_epi16(a16, w16),
        );
        i += 16;
    }
}

#[target_feature(enable = "avx2")]
pub(super) unsafe fn sub_i8_to_i16_avx2(acc: &mut [i16; LY_H_K], weights: &[i8; LY_H_K]) {
    use std::arch::x86_64::*;
    let mut i = 0usize;
    while i < LY_H_K {
        let w8 = _mm_loadu_si128(weights.as_ptr().add(i) as *const __m128i);
        let w16 = _mm256_cvtepi8_epi16(w8);
        let a16 = _mm256_loadu_si256(acc.as_ptr().add(i) as *const __m256i);
        _mm256_storeu_si256(
            acc.as_mut_ptr().add(i) as *mut __m256i,
            _mm256_sub_epi16(a16, w16),
        );
        i += 16;
    }
}

#[target_feature(enable = "avx512f,avx512bw")]
pub(super) unsafe fn nnz4_block_avx512(
    l1_acc: &mut [i32; LY_L1],
    z0: i32,
    z1: i32,
    z2: i32,
    z3: i32,
    w_blk: &[i8; LY_L1 * 4],
) {
    use std::arch::x86_64::*;
    let z_packed = _mm512_set1_epi32(
        (z0 & 0xFF) | ((z1 & 0xFF) << 8) | ((z2 & 0xFF) << 16) | ((z3 & 0xFF) << 24),
    );
    let mut j = 0usize;
    while j < LY_L1 {
        let w = _mm512_loadu_si512(w_blk.as_ptr().add(j * 4) as *const __m512i);
        let prod = _mm512_maddubs_epi16(z_packed, w);
        let sum32 = _mm512_madd_epi16(prod, _mm512_set1_epi16(1));
        let cur = _mm512_loadu_si512(l1_acc.as_ptr().add(j) as *const __m512i);
        _mm512_storeu_si512(
            l1_acc.as_mut_ptr().add(j) as *mut __m512i,
            _mm512_add_epi32(cur, sum32),
        );
        j += 16;
    }
}
