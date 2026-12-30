//! Kernel AVX-512/AVX2 untuk Pairwise SCReLU 32-lane `u16`, varian Affine FiLM, dan akumulasi FiLM.

use crate::core::types::types::*;

#[target_feature(enable = "avx512f,avx512bw")]
pub(super) unsafe fn pairwise_screlu_nofilm_256_avx512(
    ak: &[i16x; 512],
    beta_sum: i32x,
    out: &mut [i16x; 256],
) {
    use std::arch::x86_64::*;
    let p_lo = ak.as_ptr();
    let p_hi = unsafe { ak.as_ptr().add(256) };
    let p_out = out.as_mut_ptr();
    let zero = _mm512_setzero_si512();
    if (-16_000..=16_000).contains(&beta_sum) {
        // Jalur 32-lane i16/u16 penuh: `(a1c << 4) * (z << 4) >> 16 == (a1c * z) >> 8` eksak bit-for-bit.
        let vq = _mm512_set1_epi16(256);
        let vbeta = _mm512_set1_epi16(beta_sum as i16);
        let mut i = 0usize;
        while i < 256 {
            unsafe {
                let a1 = _mm512_loadu_si512(p_lo.add(i) as *const __m512i);
                let a1c = _mm512_min_epi16(_mm512_max_epi16(a1, zero), vq);
                let a2 = _mm512_loadu_si512(p_hi.add(i) as *const __m512i);
                let a2b = if beta_sum != 0 {
                    _mm512_adds_epi16(a2, vbeta)
                } else {
                    a2
                };
                let z = _mm512_min_epi16(_mm512_max_epi16(a2b, zero), vq);
                let prod = _mm512_mulhi_epu16(_mm512_slli_epi16(a1c, 4), _mm512_slli_epi16(z, 4));
                _mm512_storeu_si512(p_out.add(i) as *mut __m512i, prod);
            }
            i += 32;
        }
        return;
    }
    let vq = _mm512_set1_epi32(256);
    let vbeta = _mm512_set1_epi32(beta_sum);
    let mut i = 0usize;
    while i < 256 {
        unsafe {
            let a1 = _mm512_cvtepi16_epi32(_mm256_loadu_si256(p_lo.add(i) as *const __m256i));
            let a1c = _mm512_min_epi32(_mm512_max_epi32(a1, zero), vq);
            let a2 = _mm512_cvtepi16_epi32(_mm256_loadu_si256(p_hi.add(i) as *const __m256i));
            let z = _mm512_min_epi32(_mm512_max_epi32(_mm512_add_epi32(a2, vbeta), zero), vq);
            let prod = _mm512_srli_epi32(_mm512_mullo_epi32(a1c, z), 8);
            _mm256_storeu_si256(p_out.add(i) as *mut __m256i, _mm512_cvtepi32_epi16(prod));
        }
        i += 16;
    }
}

/// Pairwise SCReLU + Affine FiLM 16-lane AVX-512 (truncating `/ 256` eksak bit-for-bit).
#[target_feature(enable = "avx512f,avx512bw")]
pub(super) unsafe fn pairwise_screlu_film_256_avx512(
    ak: &[i16x; 512],
    gamma: &[i32x; 256],
    beta_sum: i32x,
    out: &mut [i16x; 256],
) {
    use std::arch::x86_64::*;
    let (p_lo, p_hi) = (ak.as_ptr(), unsafe { ak.as_ptr().add(256) });
    let (p_g, p_out) = (gamma.as_ptr(), out.as_mut_ptr());
    let (zero, vq, vbias_neg) = (
        _mm512_setzero_si512(),
        _mm512_set1_epi32(256),
        _mm512_set1_epi32(255),
    );
    let vbeta = _mm512_set1_epi32(beta_sum);
    let mut i = 0usize;
    while i < 256 {
        unsafe {
            let a1 = _mm512_cvtepi16_epi32(_mm256_loadu_si256(p_lo.add(i) as *const __m256i));
            let a1c = _mm512_min_epi32(_mm512_max_epi32(a1, zero), vq);
            let a2 = _mm512_cvtepi16_epi32(_mm256_loadu_si256(p_hi.add(i) as *const __m256i));
            let g = _mm512_loadu_si512(p_g.add(i) as *const __m512i);
            let num = _mm512_mullo_epi32(_mm512_add_epi32(vq, g), a2);
            let sign = _mm512_srai_epi32(num, 31);
            let div =
                _mm512_srai_epi32(_mm512_add_epi32(num, _mm512_and_si512(sign, vbias_neg)), 8);
            let z = _mm512_min_epi32(_mm512_max_epi32(_mm512_add_epi32(div, vbeta), zero), vq);
            let prod = _mm512_srli_epi32(_mm512_mullo_epi32(a1c, z), 8);
            _mm256_storeu_si256(p_out.add(i) as *mut __m256i, _mm512_cvtepi32_epi16(prod));
        }
        i += 16;
    }
}

#[target_feature(enable = "avx512f")]
pub(super) unsafe fn scale_add_i16_to_i32_avx512(
    dst: *mut i32x,
    src: *const i16x,
    scale: i32x,
    len: usize,
) {
    use std::arch::x86_64::*;
    let v_scale = _mm512_set1_epi32(scale);
    let mut i = 0usize;
    while i < len {
        unsafe {
            let v16 = _mm256_loadu_si256(src.add(i) as *const __m256i);
            let prod = _mm512_mullo_epi32(_mm512_cvtepi16_epi32(v16), v_scale);
            let cur = _mm512_loadu_si512(dst.add(i) as *const __m512i);
            _mm512_storeu_si512(dst.add(i) as *mut __m512i, _mm512_add_epi32(cur, prod));
        }
        i += 16;
    }
}

#[target_feature(enable = "avx2")]
pub(super) unsafe fn scale_add_i16_to_i32_avx2(
    dst: *mut i32x,
    src: *const i16x,
    scale: i32x,
    len: usize,
) {
    use std::arch::x86_64::*;
    let v_scale = _mm256_set1_epi32(scale);
    let mut i = 0usize;
    while i < len {
        unsafe {
            let v16 = _mm_loadu_si128(src.add(i) as *const __m128i);
            let prod = _mm256_mullo_epi32(_mm256_cvtepi16_epi32(v16), v_scale);
            let cur = _mm256_loadu_si256(dst.add(i) as *const __m256i);
            _mm256_storeu_si256(dst.add(i) as *mut __m256i, _mm256_add_epi32(cur, prod));
        }
        i += 8;
    }
}
