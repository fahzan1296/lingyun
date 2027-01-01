//! Kernel AVX-512 SCReLU dot product untuk Stage-1.

use crate::core::types::types::*;

/// Bullet-style wide SCReLU dot product: `sum(((clamp(ak[i], 0, 256)^2) >> 8) * w0[i])`.
#[target_feature(enable = "avx512f,avx512bw")]
pub(super) unsafe fn screlu_dot1_avx512(ak: &[i16x; 512], w0: &[i16x; 512]) -> i32x {
    use std::arch::x86_64::*;
    let p_ak = ak.as_ptr();
    let p_w0 = w0.as_ptr();
    let zero = _mm512_setzero_si512();
    let qmax = _mm512_set1_epi32(256);
    let mut a0 = zero;
    let mut a1 = zero;
    let mut i = 0usize;
    while i < 512 {
        unsafe {
            let vk0 = _mm512_cvtepi16_epi32(_mm256_loadu_si256(p_ak.add(i) as *const __m256i));
            let vw0 = _mm512_cvtepi16_epi32(_mm256_loadu_si256(p_w0.add(i) as *const __m256i));
            let c0 = _mm512_min_epi32(_mm512_max_epi32(vk0, zero), qmax);
            let s0 = _mm512_srai_epi32::<8>(_mm512_mullo_epi32(c0, c0));
            a0 = _mm512_add_epi32(a0, _mm512_mullo_epi32(s0, vw0));

            let vk1 = _mm512_cvtepi16_epi32(_mm256_loadu_si256(p_ak.add(i + 16) as *const __m256i));
            let vw1 = _mm512_cvtepi16_epi32(_mm256_loadu_si256(p_w0.add(i + 16) as *const __m256i));
            let c1 = _mm512_min_epi32(_mm512_max_epi32(vk1, zero), qmax);
            let s1 = _mm512_srai_epi32::<8>(_mm512_mullo_epi32(c1, c1));
            a1 = _mm512_add_epi32(a1, _mm512_mullo_epi32(s1, vw1));
        }
        i += 32;
    }
    _mm512_reduce_add_epi32(_mm512_add_epi32(a0, a1))
}

/// Ultra-fast VNNI SCReLU dot product: `sum(((clamp(ak[i], 0, 255)^2) >> 9) * w0[i])`.
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
pub(super) unsafe fn screlu_vnni_dot1_vnni(ak: &[i16x; 512], w0: &[i16x; 512]) -> i32x {
    use std::arch::x86_64::*;
    let p_ak = ak.as_ptr();
    let p_w0 = w0.as_ptr();
    let zero = _mm512_setzero_si512();
    let qmax = _mm512_set1_epi16(255);
    let mut a0 = zero;
    let mut a1 = zero;
    let mut i = 0usize;
    while i < 512 {
        unsafe {
            let vk0 = _mm512_loadu_si512(p_ak.add(i) as *const __m512i);
            let vw0 = _mm512_loadu_si512(p_w0.add(i) as *const __m512i);
            let c0 = _mm512_min_epi16(_mm512_max_epi16(vk0, zero), qmax);
            let s0 = _mm512_mulhi_epi16(_mm512_slli_epi16::<7>(c0), c0);
            a0 = _mm512_dpwssd_epi32(a0, s0, vw0);

            let vk1 = _mm512_loadu_si512(p_ak.add(i + 32) as *const __m512i);
            let vw1 = _mm512_loadu_si512(p_w0.add(i + 32) as *const __m512i);
            let c1 = _mm512_min_epi16(_mm512_max_epi16(vk1, zero), qmax);
            let s1 = _mm512_mulhi_epi16(_mm512_slli_epi16::<7>(c1), c1);
            a1 = _mm512_dpwssd_epi32(a1, s1, vw1);
        }
        i += 64;
    }
    _mm512_reduce_add_epi32(_mm512_add_epi32(a0, a1))
}

/// Ultra-fast AVX-512F+BW SCReLU dot product: `sum(((clamp(ak[i], 0, 255)^2) >> 9) * w0[i])`.
#[target_feature(enable = "avx512f,avx512bw")]
pub(super) unsafe fn screlu_vnni_dot1_avx512(ak: &[i16x; 512], w0: &[i16x; 512]) -> i32x {
    use std::arch::x86_64::*;
    let p_ak = ak.as_ptr();
    let p_w0 = w0.as_ptr();
    let zero = _mm512_setzero_si512();
    let qmax = _mm512_set1_epi16(255);
    let mut a0 = zero;
    let mut a1 = zero;
    let mut i = 0usize;
    while i < 512 {
        unsafe {
            let vk0 = _mm512_loadu_si512(p_ak.add(i) as *const __m512i);
            let vw0 = _mm512_loadu_si512(p_w0.add(i) as *const __m512i);
            let c0 = _mm512_min_epi16(_mm512_max_epi16(vk0, zero), qmax);
            let s0 = _mm512_mulhi_epi16(_mm512_slli_epi16::<7>(c0), c0);
            a0 = _mm512_add_epi32(a0, _mm512_madd_epi16(s0, vw0));

            let vk1 = _mm512_loadu_si512(p_ak.add(i + 32) as *const __m512i);
            let vw1 = _mm512_loadu_si512(p_w0.add(i + 32) as *const __m512i);
            let c1 = _mm512_min_epi16(_mm512_max_epi16(vk1, zero), qmax);
            let s1 = _mm512_mulhi_epi16(_mm512_slli_epi16::<7>(c1), c1);
            a1 = _mm512_add_epi32(a1, _mm512_madd_epi16(s1, vw1));
        }
        i += 64;
    }
    _mm512_reduce_add_epi32(_mm512_add_epi32(a0, a1))
}
