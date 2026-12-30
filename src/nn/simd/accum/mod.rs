//! Dispatcher SIMD untuk pembaruan akumulator 512 elemen `i16`
//! (1-pass `add`, `sub`, `sub_add`, `sub2_add1`, `sub2_add2`).

#[cfg(target_arch = "x86_64")]
mod avx2;
#[cfg(target_arch = "x86_64")]
mod avx512;

use crate::core::types::types::*;

/// Tambahkan `src` ke `dst` (512 elemen `i16`, wrapping).
#[inline(always)]
pub fn add_i16_512(dst: &mut [i16x; 512], src: &[i16x; 512]) {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("avx512f") {
            // SAFETY: fitur CPU AVX-512F+BW telah diverifikasi; array berukuran tepat 512.
            unsafe { avx512::add_i16_512_avx512(dst, src) };
            return;
        }
        if is_x86_feature_detected!("avx2") {
            // SAFETY: fitur CPU AVX2 telah diverifikasi; array berukuran tepat 512.
            unsafe { avx2::add_i16_512_avx2(dst, src) };
            return;
        }
    }
    for i in 0..512 {
        // SAFETY: `i < 512`.
        unsafe {
            let d = dst.get_unchecked_mut(i);
            *d = d.wrapping_add(*src.get_unchecked(i));
        }
    }
}

/// Kurangi `src` dari `dst` (512 elemen `i16`, wrapping).
#[inline(always)]
pub fn sub_i16_512(dst: &mut [i16x; 512], src: &[i16x; 512]) {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("avx512f") {
            // SAFETY: fitur CPU AVX-512F+BW telah diverifikasi; array berukuran tepat 512.
            unsafe { avx512::sub_i16_512_avx512(dst, src) };
            return;
        }
        if is_x86_feature_detected!("avx2") {
            // SAFETY: fitur CPU AVX2 telah diverifikasi; array berukuran tepat 512.
            unsafe { avx2::sub_i16_512_avx2(dst, src) };
            return;
        }
    }
    for i in 0..512 {
        // SAFETY: `i < 512`.
        unsafe {
            let d = dst.get_unchecked_mut(i);
            *d = d.wrapping_sub(*src.get_unchecked(i));
        }
    }
}

/// Fused 1-pass: `dst[i] = dst[i] - sub[i] + add[i]` (gerakan tenang 1 bidak).
#[inline(always)]
pub fn sub_add_i16_512(dst: &mut [i16x; 512], sub: &[i16x; 512], add: &[i16x; 512]) {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("avx512f") {
            // SAFETY: fitur CPU AVX-512F+BW telah diverifikasi; seluruh array berukuran 512.
            unsafe { avx512::sub_add_i16_512_avx512(dst, sub, add) };
            return;
        }
        if is_x86_feature_detected!("avx2") {
            // SAFETY: fitur CPU AVX2 telah diverifikasi; seluruh array berukuran 512.
            unsafe { avx2::sub_add_i16_512_avx2(dst, sub, add) };
            return;
        }
    }
    for i in 0..512 {
        // SAFETY: `i < 512`.
        unsafe {
            let d = dst.get_unchecked_mut(i);
            *d = d
                .wrapping_sub(*sub.get_unchecked(i))
                .wrapping_add(*add.get_unchecked(i));
        }
    }
}

/// Fused 1-pass: `dst[i] = dst[i] - s0[i] - s1[i] + a0[i]` (tangkapan).
#[inline(always)]
pub fn sub2_add1_i16_512(
    dst: &mut [i16x; 512],
    s0: &[i16x; 512],
    s1: &[i16x; 512],
    a0: &[i16x; 512],
) {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("avx512f") {
        // SAFETY: fitur CPU AVX-512F+BW telah diverifikasi; seluruh array berukuran 512.
        unsafe { avx512::sub2_add1_i16_512_avx512(dst, s0, s1, a0) };
        return;
    }
    for i in 0..512 {
        // SAFETY: `i < 512`.
        unsafe {
            let d = dst.get_unchecked_mut(i);
            *d = d
                .wrapping_sub(*s0.get_unchecked(i))
                .wrapping_sub(*s1.get_unchecked(i))
                .wrapping_add(*a0.get_unchecked(i));
        }
    }
}

/// Fused 1-pass: `dst[i] = dst[i] - s0[i] - s1[i] + a0[i] + a1[i]` (castling / pindah cabang).
#[inline(always)]
pub fn sub2_add2_i16_512(
    dst: &mut [i16x; 512],
    s0: &[i16x; 512],
    s1: &[i16x; 512],
    a0: &[i16x; 512],
    a1: &[i16x; 512],
) {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("avx512f") {
        // SAFETY: fitur CPU AVX-512F+BW telah diverifikasi; seluruh array berukuran 512.
        unsafe { avx512::sub2_add2_i16_512_avx512(dst, s0, s1, a0, a1) };
        return;
    }
    for i in 0..512 {
        // SAFETY: `i < 512`.
        unsafe {
            let d = dst.get_unchecked_mut(i);
            *d = d
                .wrapping_sub(*s0.get_unchecked(i))
                .wrapping_sub(*s1.get_unchecked(i))
                .wrapping_add(*a0.get_unchecked(i))
                .wrapping_add(*a1.get_unchecked(i));
        }
    }
}

/// Fused 1-pass: `dst[i] = dst[i] + a0[i] + a1[i] + a2[i] + a3[i]` (rebuild dingin Finny).
#[inline(always)]
pub fn add4_i16_512(
    dst: &mut [i16x; 512],
    a0: &[i16x; 512],
    a1: &[i16x; 512],
    a2: &[i16x; 512],
    a3: &[i16x; 512],
) {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("avx512f") {
        // SAFETY: fitur CPU AVX-512F+BW telah diverifikasi; seluruh array berukuran 512.
        unsafe { avx512::add4_i16_512_avx512(dst, a0, a1, a2, a3) };
        return;
    }
    for i in 0..512 {
        // SAFETY: `i < 512`.
        unsafe {
            let d = dst.get_unchecked_mut(i);
            *d = d
                .wrapping_add(*a0.get_unchecked(i))
                .wrapping_add(*a1.get_unchecked(i))
                .wrapping_add(*a2.get_unchecked(i))
                .wrapping_add(*a3.get_unchecked(i));
        }
    }
}
