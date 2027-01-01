//! Kernel AVX-512F+BW & VNNI untuk dot product Stage-1 (`stage1_dot1` & `stage1_dot3`).

use crate::core::types::types::*;

#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
pub(super) unsafe fn stage1_dot1_vnni(ak: &[i16x; 512], w0: &[i16x; 512]) -> i32x {
    use std::arch::x86_64::*;
    let p_ak = ak.as_ptr();
    let p_w0 = w0.as_ptr();
    let mut a0 = _mm512_setzero_si512();
    let mut a1 = _mm512_setzero_si512();
    let mut i = 0usize;
    while i < 512 {
        unsafe {
            let vk0 = _mm512_loadu_si512(p_ak.add(i) as *const __m512i);
            let vw0 = _mm512_loadu_si512(p_w0.add(i) as *const __m512i);
            let vk1 = _mm512_loadu_si512(p_ak.add(i + 32) as *const __m512i);
            let vw1 = _mm512_loadu_si512(p_w0.add(i + 32) as *const __m512i);
            a0 = _mm512_dpwssd_epi32(a0, vk0, vw0);
            a1 = _mm512_dpwssd_epi32(a1, vk1, vw1);
        }
        i += 64;
    }
    _mm512_reduce_add_epi32(_mm512_add_epi32(a0, a1))
}

#[target_feature(enable = "avx512f,avx512bw")]
pub(super) unsafe fn stage1_dot1_avx512(ak: &[i16x; 512], w0: &[i16x; 512]) -> i32x {
    use std::arch::x86_64::*;
    let p_ak = ak.as_ptr();
    let p_w0 = w0.as_ptr();
    let mut a0 = _mm512_setzero_si512();
    let mut i = 0usize;
    while i < 512 {
        unsafe {
            let vk = _mm512_loadu_si512(p_ak.add(i) as *const __m512i);
            let vw = _mm512_loadu_si512(p_w0.add(i) as *const __m512i);
            a0 = _mm512_add_epi32(a0, _mm512_madd_epi16(vk, vw));
        }
        i += 32;
    }
    _mm512_reduce_add_epi32(a0)
}

#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
pub(super) unsafe fn stage1_dot3_vnni(
    ak: &[i16x; 512],
    w0: &[i16x; 512],
    w1: &[i16x; 512],
    w2: &[i16x; 512],
) -> (i32x, i32x, i32x) {
    use std::arch::x86_64::*;
    let (p_ak, p_w0, p_w1, p_w2) = (ak.as_ptr(), w0.as_ptr(), w1.as_ptr(), w2.as_ptr());
    let (mut a0, mut a1, mut a2) = (
        _mm512_setzero_si512(),
        _mm512_setzero_si512(),
        _mm512_setzero_si512(),
    );
    let mut i = 0usize;
    while i < 512 {
        unsafe {
            let vk = _mm512_loadu_si512(p_ak.add(i) as *const __m512i);
            let v0 = _mm512_loadu_si512(p_w0.add(i) as *const __m512i);
            let v1 = _mm512_loadu_si512(p_w1.add(i) as *const __m512i);
            let v2 = _mm512_loadu_si512(p_w2.add(i) as *const __m512i);
            a0 = _mm512_dpwssd_epi32(a0, vk, v0);
            a1 = _mm512_dpwssd_epi32(a1, vk, v1);
            a2 = _mm512_dpwssd_epi32(a2, vk, v2);
        }
        i += 32;
    }
    (
        _mm512_reduce_add_epi32(a0),
        _mm512_reduce_add_epi32(a1),
        _mm512_reduce_add_epi32(a2),
    )
}

#[target_feature(enable = "avx512f,avx512bw")]
pub(super) unsafe fn stage1_dot3_avx512(
    ak: &[i16x; 512],
    w0: &[i16x; 512],
    w1: &[i16x; 512],
    w2: &[i16x; 512],
) -> (i32x, i32x, i32x) {
    use std::arch::x86_64::*;
    let (p_ak, p_w0, p_w1, p_w2) = (ak.as_ptr(), w0.as_ptr(), w1.as_ptr(), w2.as_ptr());
    let (mut a0, mut a1, mut a2) = (
        _mm512_setzero_si512(),
        _mm512_setzero_si512(),
        _mm512_setzero_si512(),
    );
    let mut i = 0usize;
    while i < 512 {
        unsafe {
            let vk = _mm512_loadu_si512(p_ak.add(i) as *const __m512i);
            let v0 = _mm512_loadu_si512(p_w0.add(i) as *const __m512i);
            let v1 = _mm512_loadu_si512(p_w1.add(i) as *const __m512i);
            let v2 = _mm512_loadu_si512(p_w2.add(i) as *const __m512i);
            a0 = _mm512_add_epi32(a0, _mm512_madd_epi16(vk, v0));
            a1 = _mm512_add_epi32(a1, _mm512_madd_epi16(vk, v1));
            a2 = _mm512_add_epi32(a2, _mm512_madd_epi16(vk, v2));
        }
        i += 32;
    }
    (
        _mm512_reduce_add_epi32(a0),
        _mm512_reduce_add_epi32(a1),
        _mm512_reduce_add_epi32(a2),
    )
}

mod screlu;
pub(super) use screlu::{screlu_dot1_avx512, screlu_vnni_dot1_avx512, screlu_vnni_dot1_vnni};
