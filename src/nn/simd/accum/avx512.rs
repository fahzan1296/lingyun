//! Kernel AVX-512F+BW untuk pembaruan akumulator 512 elemen `i16`.

use crate::core::types::types::*;

#[target_feature(enable = "avx512f,avx512bw")]
pub(super) unsafe fn add_i16_512_avx512(dst: &mut [i16x; 512], src: &[i16x; 512]) {
    use std::arch::x86_64::*;
    let d_ptr = dst.as_mut_ptr();
    let s_ptr = src.as_ptr();
    let mut i = 0usize;
    while i < 512 {
        unsafe {
            let vd = _mm512_loadu_si512(d_ptr.add(i) as *const __m512i);
            let vs = _mm512_loadu_si512(s_ptr.add(i) as *const __m512i);
            _mm512_storeu_si512(d_ptr.add(i) as *mut __m512i, _mm512_add_epi16(vd, vs));
        }
        i += 32;
    }
}

#[target_feature(enable = "avx512f,avx512bw")]
pub(super) unsafe fn sub_i16_512_avx512(dst: &mut [i16x; 512], src: &[i16x; 512]) {
    use std::arch::x86_64::*;
    let d_ptr = dst.as_mut_ptr();
    let s_ptr = src.as_ptr();
    let mut i = 0usize;
    while i < 512 {
        unsafe {
            let vd = _mm512_loadu_si512(d_ptr.add(i) as *const __m512i);
            let vs = _mm512_loadu_si512(s_ptr.add(i) as *const __m512i);
            _mm512_storeu_si512(d_ptr.add(i) as *mut __m512i, _mm512_sub_epi16(vd, vs));
        }
        i += 32;
    }
}

#[target_feature(enable = "avx512f,avx512bw")]
pub(super) unsafe fn sub_add_i16_512_avx512(
    dst: &mut [i16x; 512],
    sub: &[i16x; 512],
    add: &[i16x; 512],
) {
    use std::arch::x86_64::*;
    let d = dst.as_mut_ptr();
    let s = sub.as_ptr();
    let a = add.as_ptr();
    let mut i = 0usize;
    while i < 512 {
        unsafe {
            let vd = _mm512_loadu_si512(d.add(i) as *const __m512i);
            let vs = _mm512_loadu_si512(s.add(i) as *const __m512i);
            let va = _mm512_loadu_si512(a.add(i) as *const __m512i);
            let vr = _mm512_add_epi16(_mm512_sub_epi16(vd, vs), va);
            _mm512_storeu_si512(d.add(i) as *mut __m512i, vr);
        }
        i += 32;
    }
}

#[target_feature(enable = "avx512f,avx512bw")]
pub(super) unsafe fn sub2_add1_i16_512_avx512(
    dst: &mut [i16x; 512],
    s0: &[i16x; 512],
    s1: &[i16x; 512],
    a0: &[i16x; 512],
) {
    use std::arch::x86_64::*;
    let d = dst.as_mut_ptr();
    let p_s0 = s0.as_ptr();
    let p_s1 = s1.as_ptr();
    let p_a0 = a0.as_ptr();
    let mut i = 0usize;
    while i < 512 {
        unsafe {
            let vd = _mm512_loadu_si512(d.add(i) as *const __m512i);
            let v0 = _mm512_loadu_si512(p_s0.add(i) as *const __m512i);
            let v1 = _mm512_loadu_si512(p_s1.add(i) as *const __m512i);
            let va = _mm512_loadu_si512(p_a0.add(i) as *const __m512i);
            let vr = _mm512_add_epi16(_mm512_sub_epi16(_mm512_sub_epi16(vd, v0), v1), va);
            _mm512_storeu_si512(d.add(i) as *mut __m512i, vr);
        }
        i += 32;
    }
}

#[target_feature(enable = "avx512f,avx512bw")]
pub(super) unsafe fn sub2_add2_i16_512_avx512(
    dst: &mut [i16x; 512],
    s0: &[i16x; 512],
    s1: &[i16x; 512],
    a0: &[i16x; 512],
    a1: &[i16x; 512],
) {
    use std::arch::x86_64::*;
    let d = dst.as_mut_ptr();
    let p_s0 = s0.as_ptr();
    let p_s1 = s1.as_ptr();
    let p_a0 = a0.as_ptr();
    let p_a1 = a1.as_ptr();
    let mut i = 0usize;
    while i < 512 {
        unsafe {
            let vd = _mm512_loadu_si512(d.add(i) as *const __m512i);
            let vs = _mm512_add_epi16(
                _mm512_loadu_si512(p_s0.add(i) as *const __m512i),
                _mm512_loadu_si512(p_s1.add(i) as *const __m512i),
            );
            let va = _mm512_add_epi16(
                _mm512_loadu_si512(p_a0.add(i) as *const __m512i),
                _mm512_loadu_si512(p_a1.add(i) as *const __m512i),
            );
            let vr = _mm512_add_epi16(_mm512_sub_epi16(vd, vs), va);
            _mm512_storeu_si512(d.add(i) as *mut __m512i, vr);
        }
        i += 32;
    }
}

#[target_feature(enable = "avx512f,avx512bw")]
pub(super) unsafe fn add4_i16_512_avx512(
    dst: &mut [i16x; 512],
    a0: &[i16x; 512],
    a1: &[i16x; 512],
    a2: &[i16x; 512],
    a3: &[i16x; 512],
) {
    use std::arch::x86_64::*;
    let d = dst.as_mut_ptr();
    let p0 = a0.as_ptr();
    let p1 = a1.as_ptr();
    let p2 = a2.as_ptr();
    let p3 = a3.as_ptr();
    let mut i = 0usize;
    while i < 512 {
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
            let vr = _mm512_add_epi16(vd, _mm512_add_epi16(s01, s23));
            _mm512_storeu_si512(d.add(i) as *mut __m512i, vr);
        }
        i += 32;
    }
}
