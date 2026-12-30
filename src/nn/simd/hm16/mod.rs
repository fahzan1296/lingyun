//! Kernel SIMD `unsafe` untuk arsitektur preview `LY-Net v1 (HM16-H1536-PW-OB8)`.
//!
//! Mendukung dispatch runtime AVX-512F+BW (512-bit), AVX2 (256-bit), dan fallback skalar
//! yang identik bit-for-bit untuk akumulator `1536 i16` dan Pairwise ClippedReLU `768` pasang.

#[cfg(target_arch = "x86_64")]
mod avx2;
#[cfg(target_arch = "x86_64")]
mod avx512;
mod scalar;

use crate::core::types::types::*;
use crate::nn::model::{LY_HM16_H, LY_HM16_PAIR};

pub use scalar::pairwise_crelu_dot_1536_scalar;

/// `dst[i] += src[i]` untuk 1536 elemen `i16`.
#[inline(always)]
pub fn add_i16_1536(dst: &mut [i16x; LY_HM16_H], src: &[i16x; LY_HM16_H]) {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512bw") {
            // SAFETY: AVX-512BW terdeteksi dan kedua slice panjang tepat 1536 (48 x 32).
            unsafe { avx512::add_i16_1536_avx512(dst, src) };
            return;
        }
        if is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 terdeteksi dan kedua slice panjang tepat 1536 (96 x 16).
            unsafe { avx2::add_i16_1536_avx2(dst, src) };
            return;
        }
    }
    scalar::add_i16_1536_scalar(dst, src);
}

/// `dst[i] -= src[i]` untuk 1536 elemen `i16`.
#[inline(always)]
pub fn sub_i16_1536(dst: &mut [i16x; LY_HM16_H], src: &[i16x; LY_HM16_H]) {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512bw") {
            // SAFETY: AVX-512BW terdeteksi dan panjang tepat 1536.
            unsafe { avx512::sub_i16_1536_avx512(dst, src) };
            return;
        }
        if is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 terdeteksi dan panjang tepat 1536.
            unsafe { avx2::sub_i16_1536_avx2(dst, src) };
            return;
        }
    }
    scalar::sub_i16_1536_scalar(dst, src);
}

/// `dst[i] += add[i] - sub[i]` (fused sub+add) untuk 1536 elemen `i16`.
#[inline(always)]
pub fn sub_add_i16_1536(
    dst: &mut [i16x; LY_HM16_H],
    sub: &[i16x; LY_HM16_H],
    add: &[i16x; LY_HM16_H],
) {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512bw") {
            // SAFETY: AVX-512BW terdeteksi dan panjang tepat 1536.
            unsafe { avx512::sub_add_i16_1536_avx512(dst, sub, add) };
            return;
        }
        if is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 terdeteksi dan panjang tepat 1536.
            unsafe { avx2::sub_add_i16_1536_avx2(dst, sub, add) };
            return;
        }
    }
    scalar::sub_add_i16_1536_scalar(dst, sub, add);
}

/// `dst[i] += a0[i] + a1[i] + a2[i] + a3[i]` (4-way fused add) untuk 1536 elemen `i16`.
#[inline(always)]
pub fn add4_i16_1536(
    dst: &mut [i16x; LY_HM16_H],
    a0: &[i16x; LY_HM16_H],
    a1: &[i16x; LY_HM16_H],
    a2: &[i16x; LY_HM16_H],
    a3: &[i16x; LY_HM16_H],
) {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512bw") {
            // SAFETY: AVX-512BW terdeteksi dan panjang tepat 1536.
            unsafe { avx512::add4_i16_1536_avx512(dst, a0, a1, a2, a3) };
            return;
        }
        if is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 terdeteksi dan panjang tepat 1536.
            unsafe { avx2::add4_i16_1536_avx2(dst, a0, a1, a2, a3) };
            return;
        }
    }
    scalar::add4_i16_1536_scalar(dst, a0, a1, a2, a3);
}

/// Pairwise ClippedReLU dot-product untuk 1 perspektif (`1536` -> `768` pasang).
#[inline(always)]
pub fn pairwise_crelu_dot_1536(acc: &[i16x; LY_HM16_H], w: &[i16x; LY_HM16_PAIR]) -> i32x {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512bw") {
            // SAFETY: AVX-512BW terdeteksi, `acc` = 1536, `w` = 768 (24 x 32).
            return unsafe { avx512::pairwise_crelu_dot_1536_avx512(acc, w) };
        }
        if is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 terdeteksi, `acc` = 1536, `w` = 768 (48 x 16).
            return unsafe { avx2::pairwise_crelu_dot_1536_avx2(acc, w) };
        }
    }
    scalar::pairwise_crelu_dot_1536_scalar(acc, w)
}
