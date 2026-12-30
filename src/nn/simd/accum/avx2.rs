//! Kernel AVX2 untuk pembaruan akumulator 512 elemen `i16`.

use crate::core::types::types::*;

#[target_feature(enable = "avx2")]
pub(super) unsafe fn add_i16_512_avx2(dst: &mut [i16x; 512], src: &[i16x; 512]) {
    use std::arch::x86_64::*;
    let d_ptr = dst.as_mut_ptr();
    let s_ptr = src.as_ptr();
    let mut i = 0usize;
    while i < 512 {
        unsafe {
            let vd = _mm256_loadu_si256(d_ptr.add(i) as *const __m256i);
            let vs = _mm256_loadu_si256(s_ptr.add(i) as *const __m256i);
            _mm256_storeu_si256(d_ptr.add(i) as *mut __m256i, _mm256_add_epi16(vd, vs));
        }
        i += 16;
    }
}

#[target_feature(enable = "avx2")]
pub(super) unsafe fn sub_i16_512_avx2(dst: &mut [i16x; 512], src: &[i16x; 512]) {
    use std::arch::x86_64::*;
    let d_ptr = dst.as_mut_ptr();
    let s_ptr = src.as_ptr();
    let mut i = 0usize;
    while i < 512 {
        unsafe {
            let vd = _mm256_loadu_si256(d_ptr.add(i) as *const __m256i);
            let vs = _mm256_loadu_si256(s_ptr.add(i) as *const __m256i);
            _mm256_storeu_si256(d_ptr.add(i) as *mut __m256i, _mm256_sub_epi16(vd, vs));
        }
        i += 16;
    }
}

#[target_feature(enable = "avx2")]
pub(super) unsafe fn sub_add_i16_512_avx2(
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
            let vd = _mm256_loadu_si256(d.add(i) as *const __m256i);
            let vs = _mm256_loadu_si256(s.add(i) as *const __m256i);
            let va = _mm256_loadu_si256(a.add(i) as *const __m256i);
            let vr = _mm256_add_epi16(_mm256_sub_epi16(vd, vs), va);
            _mm256_storeu_si256(d.add(i) as *mut __m256i, vr);
        }
        i += 16;
    }
}
