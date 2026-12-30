//! Kernel AVX2 untuk dot product Stage-1 (`stage1_dot1` & `stage1_dot3`).

use crate::core::types::types::*;

#[target_feature(enable = "avx2")]
pub(super) unsafe fn stage1_dot1_avx2(ak: &[i16x; 512], w0: &[i16x; 512]) -> i32x {
    use std::arch::x86_64::*;
    let p_ak = ak.as_ptr();
    let p_w0 = w0.as_ptr();
    let mut a0 = _mm256_setzero_si256();
    let mut i = 0usize;
    while i < 512 {
        unsafe {
            let vk = _mm256_loadu_si256(p_ak.add(i) as *const __m256i);
            let vw = _mm256_loadu_si256(p_w0.add(i) as *const __m256i);
            a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(vk, vw));
        }
        i += 16;
    }
    let mut buf = [0i32; 8];
    unsafe {
        _mm256_storeu_si256(buf.as_mut_ptr() as *mut __m256i, a0);
    }
    buf.iter().sum()
}

#[target_feature(enable = "avx2")]
pub(super) unsafe fn stage1_dot3_avx2(
    ak: &[i16x; 512],
    w0: &[i16x; 512],
    w1: &[i16x; 512],
    w2: &[i16x; 512],
) -> (i32x, i32x, i32x) {
    use std::arch::x86_64::*;
    let (p_ak, p_w0, p_w1, p_w2) = (ak.as_ptr(), w0.as_ptr(), w1.as_ptr(), w2.as_ptr());
    let (mut a0, mut a1, mut a2) = (
        _mm256_setzero_si256(),
        _mm256_setzero_si256(),
        _mm256_setzero_si256(),
    );
    let mut i = 0usize;
    while i < 512 {
        unsafe {
            let vk = _mm256_loadu_si256(p_ak.add(i) as *const __m256i);
            let v0 = _mm256_loadu_si256(p_w0.add(i) as *const __m256i);
            let v1 = _mm256_loadu_si256(p_w1.add(i) as *const __m256i);
            let v2 = _mm256_loadu_si256(p_w2.add(i) as *const __m256i);
            a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(vk, v0));
            a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(vk, v1));
            a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(vk, v2));
        }
        i += 16;
    }
    let hsum = |v: __m256i| -> i32x {
        let mut buf = [0i32; 8];
        unsafe {
            _mm256_storeu_si256(buf.as_mut_ptr() as *mut __m256i, v);
        }
        buf.iter().sum()
    };
    (hsum(a0), hsum(a1), hsum(a2))
}

/// Bullet-style wide SCReLU dot product (AVX2): `sum(((clamp(ak[i], 0, 256)^2) >> 8) * w0[i])`.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn screlu_dot1_avx2(ak: &[i16x; 512], w0: &[i16x; 512]) -> i32x {
    use std::arch::x86_64::*;
    let p_ak = ak.as_ptr();
    let p_w0 = w0.as_ptr();
    let zero = _mm256_setzero_si256();
    let qmax = _mm256_set1_epi32(256);
    let mut a0 = zero;
    let mut a1 = zero;
    let mut i = 0usize;
    while i < 512 {
        unsafe {
            let vk0 = _mm256_cvtepi16_epi32(_mm_loadu_si128(p_ak.add(i) as *const __m128i));
            let vw0 = _mm256_cvtepi16_epi32(_mm_loadu_si128(p_w0.add(i) as *const __m128i));
            let c0 = _mm256_min_epi32(_mm256_max_epi32(vk0, zero), qmax);
            let s0 = _mm256_srai_epi32::<8>(_mm256_mullo_epi32(c0, c0));
            a0 = _mm256_add_epi32(a0, _mm256_mullo_epi32(s0, vw0));

            let vk1 = _mm256_cvtepi16_epi32(_mm_loadu_si128(p_ak.add(i + 8) as *const __m128i));
            let vw1 = _mm256_cvtepi16_epi32(_mm_loadu_si128(p_w0.add(i + 8) as *const __m128i));
            let c1 = _mm256_min_epi32(_mm256_max_epi32(vk1, zero), qmax);
            let s1 = _mm256_srai_epi32::<8>(_mm256_mullo_epi32(c1, c1));
            a1 = _mm256_add_epi32(a1, _mm256_mullo_epi32(s1, vw1));
        }
        i += 16;
    }
    let mut buf = [0i32; 8];
    unsafe {
        _mm256_storeu_si256(buf.as_mut_ptr() as *mut __m256i, _mm256_add_epi32(a0, a1));
    }
    buf.iter().sum()
}

/// Ultra-fast AVX2 i16 native SCReLU dot product: `sum(((clamp(ak[i], 0, 255)^2) >> 9) * w0[i])`.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn screlu_vnni_dot1_avx2(ak: &[i16x; 512], w0: &[i16x; 512]) -> i32x {
    use std::arch::x86_64::*;
    let p_ak = ak.as_ptr();
    let p_w0 = w0.as_ptr();
    let zero = _mm256_setzero_si256();
    let qmax = _mm256_set1_epi16(255);
    let mut a0 = zero;
    let mut a1 = zero;
    let mut i = 0usize;
    while i < 512 {
        unsafe {
            let vk0 = _mm256_loadu_si256(p_ak.add(i) as *const __m256i);
            let vw0 = _mm256_loadu_si256(p_w0.add(i) as *const __m256i);
            let c0 = _mm256_min_epi16(_mm256_max_epi16(vk0, zero), qmax);
            let s0 = _mm256_mulhi_epi16(_mm256_slli_epi16::<7>(c0), c0);
            a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(s0, vw0));

            let vk1 = _mm256_loadu_si256(p_ak.add(i + 16) as *const __m256i);
            let vw1 = _mm256_loadu_si256(p_w0.add(i + 16) as *const __m256i);
            let c1 = _mm256_min_epi16(_mm256_max_epi16(vk1, zero), qmax);
            let s1 = _mm256_mulhi_epi16(_mm256_slli_epi16::<7>(c1), c1);
            a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(s1, vw1));
        }
        i += 32;
    }
    let mut buf = [0i32; 8];
    unsafe {
        _mm256_storeu_si256(buf.as_mut_ptr() as *mut __m256i, _mm256_add_epi32(a0, a1));
    }
    buf.iter().sum()
}
