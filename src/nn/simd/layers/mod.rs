//! Dispatcher SIMD untuk lapisan Stage-2: Affine FiLM, Pairwise SCReLU, L1 (512->64), L2 (64->32).

#[cfg(target_arch = "x86_64")]
mod l1_avx2;
#[cfg(target_arch = "x86_64")]
mod l1_avx512;
#[cfg(target_arch = "x86_64")]
mod l2;
mod matmul;
#[cfg(target_arch = "x86_64")]
mod screlu;

pub use matmul::{l1_matmul_pair_512x64, l1_matmul_pair_512x64_shift6, l2_matmul_pair_64x32};

use crate::core::types::types::*;

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn has_avx512_bw() -> bool {
    is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw")
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn has_avx512_vnni() -> bool {
    has_avx512_bw() && is_x86_feature_detected!("avx512vnni")
}

/// Akumulasi skala `dst[j] += tv * row_hi[j]` untuk 256 kanal Affine FiLM.
#[inline(always)]
pub fn film_gamma_256(dst: &mut [i32x; 256], tv: i32x, row_hi: &[i16x; 256]) {
    #[cfg(target_arch = "x86_64")]
    {
        let (dp, rp) = (dst.as_mut_ptr(), row_hi.as_ptr());
        if is_x86_feature_detected!("avx512f") {
            // SAFETY: fitur CPU AVX-512F telah diverifikasi; array berukuran tepat 256.
            unsafe { screlu::scale_add_i16_to_i32_avx512(dp, rp, tv, 256) };
            return;
        }
        if is_x86_feature_detected!("avx2") {
            // SAFETY: fitur CPU AVX2 telah diverifikasi; array berukuran tepat 256.
            unsafe { screlu::scale_add_i16_to_i32_avx2(dp, rp, tv, 256) };
            return;
        }
    }
    for j in 0..256 {
        // SAFETY: `j < 256`.
        unsafe { *dst.get_unchecked_mut(j) += tv * (*row_hi.get_unchecked(j) as i32x) };
    }
}

/// Pairwise SCReLU + Affine FiLM untuk 256 pasang elemen -> output `[i16; 256]` (rentang `0..=256`).
#[inline(always)]
pub fn pairwise_screlu_256(
    ak: &[i16x; 512],
    gamma: &[i32x; 256],
    beta_sum: i32x,
    has_film: boolx,
    out: &mut [i16x; 256],
) {
    #[cfg(target_arch = "x86_64")]
    if has_avx512_bw() {
        // SAFETY: fitur CPU AVX-512F+BW telah diverifikasi; ukuran array tetap 512/256.
        if has_film {
            unsafe { screlu::pairwise_screlu_film_256_avx512(ak, gamma, beta_sum, out) };
        } else {
            unsafe { screlu::pairwise_screlu_nofilm_256_avx512(ak, beta_sum, out) };
        }
        return;
    }
    const Q: i32x = 256;
    for i in 0..256 {
        // SAFETY: `i < 256`, `256 + i < 512`.
        unsafe {
            let a1 = (*ak.get_unchecked(i) as i32x).clamp(0, Q);
            if a1 == 0 {
                *out.get_unchecked_mut(i) = 0;
                continue;
            }
            let a2 = *ak.get_unchecked(256 + i) as i32x;
            let z = if has_film {
                ((Q + *gamma.get_unchecked(i)) * a2 / Q + beta_sum).clamp(0, Q)
            } else {
                (a2 + beta_sum).clamp(0, Q)
            };
            *out.get_unchecked_mut(i) = ((a1 * z) >> 8) as i16x;
        }
    }
}
