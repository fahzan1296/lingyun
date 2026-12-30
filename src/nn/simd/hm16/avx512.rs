//! Kernel AVX-512F+BW (512-bit) untuk `HM16-H1536-PW-OB8`.
//!
//! Kontrak safety: pemanggil wajib memastikan `is_x86_feature_detected!("avx512bw")`.

use core::arch::x86_64::*;

use crate::core::types::types::*;
use crate::nn::model::{LY_HM16_H, LY_HM16_PAIR, LY_HM16_QA};

#[target_feature(enable = "avx512f,avx512bw")]
pub(super) unsafe fn add_i16_1536_avx512(dst: &mut [i16x; LY_HM16_H], src: &[i16x; LY_HM16_H]) {
    let (d, s) = (dst.as_mut_ptr(), src.as_ptr());
    for i in (0..LY_HM16_H).step_by(32) {
        // SAFETY: `i + 32 <= 1536`.
        unsafe {
            let vd = _mm512_loadu_si512(d.add(i) as *const __m512i);
            let vs = _mm512_loadu_si512(s.add(i) as *const __m512i);
            _mm512_storeu_si512(d.add(i) as *mut __m512i, _mm512_add_epi16(vd, vs));
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw")]
pub(super) unsafe fn sub_i16_1536_avx512(dst: &mut [i16x; LY_HM16_H], src: &[i16x; LY_HM16_H]) {
    let (d, s) = (dst.as_mut_ptr(), src.as_ptr());
    for i in (0..LY_HM16_H).step_by(32) {
        unsafe {
            let vd = _mm512_loadu_si512(d.add(i) as *const __m512i);
            let vs = _mm512_loadu_si512(s.add(i) as *const __m512i);
            _mm512_storeu_si512(d.add(i) as *mut __m512i, _mm512_sub_epi16(vd, vs));
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw")]
pub(super) unsafe fn sub_add_i16_1536_avx512(
    dst: &mut [i16x; LY_HM16_H],
    sub: &[i16x; LY_HM16_H],
    add: &[i16x; LY_HM16_H],
) {
    let (d, s, a) = (dst.as_mut_ptr(), sub.as_ptr(), add.as_ptr());
    for i in (0..LY_HM16_H).step_by(32) {
        unsafe {
            let vd = _mm512_loadu_si512(d.add(i) as *const __m512i);
            let vs = _mm512_loadu_si512(s.add(i) as *const __m512i);
            let va = _mm512_loadu_si512(a.add(i) as *const __m512i);
            let res = _mm512_add_epi16(_mm512_sub_epi16(vd, vs), va);
            _mm512_storeu_si512(d.add(i) as *mut __m512i, res);
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw")]
pub(super) unsafe fn add4_i16_1536_avx512(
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
    for i in (0..LY_HM16_H).step_by(32) {
        unsafe {
            let vd = _mm512_loadu_si512(d.add(i) as *const __m512i);
            let s01 = _mm512_add_epi16(
                _mm512_loadu_si512(p0.add(i) as *const __m512i),
                _mm512_loadu_si512(p1.add(i) as *const __m512i),
            );
            let s23 = _mm512_add_epi16(
                _mm512_loadu_si512(p2.add(i) as *const __m512i),
                _mm512_loadu_si512(p3.add(i) as *const __m512i),
            );
            _mm512_storeu_si512(
                d.add(i) as *mut __m512i,
                _mm512_add_epi16(vd, _mm512_add_epi16(s01, s23)),
            );
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw")]
pub(super) unsafe fn pairwise_crelu_dot_1536_avx512(
    acc: &[i16x; LY_HM16_H],
    w: &[i16x; LY_HM16_PAIR],
) -> i32x {
    let (zero, qa) = (_mm512_setzero_si512(), _mm512_set1_epi16(LY_HM16_QA as i16));
    let (mut sum0, mut sum1) = (_mm512_setzero_si512(), _mm512_setzero_si512());
    let pa0 = acc.as_ptr();
    let pa1 = unsafe { acc.as_ptr().add(LY_HM16_PAIR) };
    let pw = w.as_ptr();
    for i in (0..LY_HM16_PAIR).step_by(64) {
        unsafe {
            let x0 = _mm512_min_epi16(
                _mm512_max_epi16(_mm512_loadu_si512(pa0.add(i) as *const __m512i), zero),
                qa,
            );
            let y0 = _mm512_min_epi16(
                _mm512_max_epi16(_mm512_loadu_si512(pa1.add(i) as *const __m512i), zero),
                qa,
            );
            let p0 = _mm512_srli_epi16(_mm512_mullo_epi16(x0, y0), 7);
            sum0 = _mm512_add_epi32(
                sum0,
                _mm512_madd_epi16(p0, _mm512_loadu_si512(pw.add(i) as *const __m512i)),
            );
            let x1 = _mm512_min_epi16(
                _mm512_max_epi16(_mm512_loadu_si512(pa0.add(i + 32) as *const __m512i), zero),
                qa,
            );
            let y1 = _mm512_min_epi16(
                _mm512_max_epi16(_mm512_loadu_si512(pa1.add(i + 32) as *const __m512i), zero),
                qa,
            );
            let p1 = _mm512_srli_epi16(_mm512_mullo_epi16(x1, y1), 7);
            sum1 = _mm512_add_epi32(
                sum1,
                _mm512_madd_epi16(p1, _mm512_loadu_si512(pw.add(i + 32) as *const __m512i)),
            );
        }
    }
    _mm512_reduce_add_epi32(_mm512_add_epi32(sum0, sum1))
}
