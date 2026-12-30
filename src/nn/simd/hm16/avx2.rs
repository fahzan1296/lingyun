//! Kernel AVX2 (256-bit) untuk `HM16-H1536-PW-OB8`.
//!
//! Kontrak safety: pemanggil wajib memastikan `is_x86_feature_detected!("avx2")`.

use core::arch::x86_64::*;

use crate::core::types::types::*;
use crate::nn::model::{LY_HM16_H, LY_HM16_PAIR, LY_HM16_QA};

#[target_feature(enable = "avx2")]
pub(super) unsafe fn add_i16_1536_avx2(dst: &mut [i16x; LY_HM16_H], src: &[i16x; LY_HM16_H]) {
    let (d, s) = (dst.as_mut_ptr(), src.as_ptr());
    for i in (0..LY_HM16_H).step_by(16) {
        // SAFETY: `i + 16 <= 1536`.
        unsafe {
            let vd = _mm256_loadu_si256(d.add(i) as *const __m256i);
            let vs = _mm256_loadu_si256(s.add(i) as *const __m256i);
            _mm256_storeu_si256(d.add(i) as *mut __m256i, _mm256_add_epi16(vd, vs));
        }
    }
}

#[target_feature(enable = "avx2")]
pub(super) unsafe fn sub_i16_1536_avx2(dst: &mut [i16x; LY_HM16_H], src: &[i16x; LY_HM16_H]) {
    let (d, s) = (dst.as_mut_ptr(), src.as_ptr());
    for i in (0..LY_HM16_H).step_by(16) {
        unsafe {
            let vd = _mm256_loadu_si256(d.add(i) as *const __m256i);
            let vs = _mm256_loadu_si256(s.add(i) as *const __m256i);
            _mm256_storeu_si256(d.add(i) as *mut __m256i, _mm256_sub_epi16(vd, vs));
        }
    }
}

#[target_feature(enable = "avx2")]
pub(super) unsafe fn sub_add_i16_1536_avx2(
    dst: &mut [i16x; LY_HM16_H],
    sub: &[i16x; LY_HM16_H],
    add: &[i16x; LY_HM16_H],
) {
    let (d, s, a) = (dst.as_mut_ptr(), sub.as_ptr(), add.as_ptr());
    for i in (0..LY_HM16_H).step_by(16) {
        unsafe {
            let vd = _mm256_loadu_si256(d.add(i) as *const __m256i);
            let vs = _mm256_loadu_si256(s.add(i) as *const __m256i);
            let va = _mm256_loadu_si256(a.add(i) as *const __m256i);
            let res = _mm256_add_epi16(_mm256_sub_epi16(vd, vs), va);
            _mm256_storeu_si256(d.add(i) as *mut __m256i, res);
        }
    }
}

#[target_feature(enable = "avx2")]
pub(super) unsafe fn add4_i16_1536_avx2(
    dst: &mut [i16x; LY_HM16_H],
    a0: &[i16x; LY_HM16_H],
    a1: &[i16x; LY_HM16_H],
    a2: &[i16x; LY_HM16_H],
    a3: &[i16x; LY_HM16_H],
) {
    let (d, p0, p1, p2, p3) = (
        dst.as_mut_ptr(),
        a0.as_ptr(),
        a1.as_ptr(),
        a2.as_ptr(),
        a3.as_ptr(),
    );
    for i in (0..LY_HM16_H).step_by(16) {
        unsafe {
            let vd = _mm256_loadu_si256(d.add(i) as *const __m256i);
            let s01 = _mm256_add_epi16(
                _mm256_loadu_si256(p0.add(i) as *const __m256i),
                _mm256_loadu_si256(p1.add(i) as *const __m256i),
            );
            let s23 = _mm256_add_epi16(
                _mm256_loadu_si256(p2.add(i) as *const __m256i),
                _mm256_loadu_si256(p3.add(i) as *const __m256i),
            );
            _mm256_storeu_si256(
                d.add(i) as *mut __m256i,
                _mm256_add_epi16(vd, _mm256_add_epi16(s01, s23)),
            );
        }
    }
}

#[target_feature(enable = "avx2")]
pub(super) unsafe fn pairwise_crelu_dot_1536_avx2(
    acc: &[i16x; LY_HM16_H],
    w: &[i16x; LY_HM16_PAIR],
) -> i32x {
    let (zero, qa) = (_mm256_setzero_si256(), _mm256_set1_epi16(LY_HM16_QA as i16));
    let mut sum = _mm256_setzero_si256();
    let pa0 = acc.as_ptr();
    let pa1 = unsafe { acc.as_ptr().add(LY_HM16_PAIR) };
    let pw = w.as_ptr();
    for i in (0..LY_HM16_PAIR).step_by(16) {
        unsafe {
            let x = _mm256_min_epi16(
                _mm256_max_epi16(_mm256_loadu_si256(pa0.add(i) as *const __m256i), zero),
                qa,
            );
            let y = _mm256_min_epi16(
                _mm256_max_epi16(_mm256_loadu_si256(pa1.add(i) as *const __m256i), zero),
                qa,
            );
            let p = _mm256_srli_epi16(_mm256_mullo_epi16(x, y), 7);
            sum = _mm256_add_epi32(
                sum,
                _mm256_madd_epi16(p, _mm256_loadu_si256(pw.add(i) as *const __m256i)),
            );
        }
    }
    let s128 = _mm_add_epi32(
        _mm256_castsi256_si128(sum),
        _mm256_extracti128_si256(sum, 1),
    );
    let s64 = _mm_add_epi32(s128, _mm_shuffle_epi32(s128, 0x4E));
    _mm_cvtsi128_si32(_mm_add_epi32(s64, _mm_shuffle_epi32(s64, 0xB1)))
}
