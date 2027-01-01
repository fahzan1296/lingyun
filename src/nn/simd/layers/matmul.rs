//! Matmul Stage-2: L1 (512->64) dan L2 (64->32) dengan pasangan bobot terpadu.

use crate::core::types::types::*;

#[cfg(target_arch = "x86_64")]
use super::{has_avx512_bw, has_avx512_vnni};

/// Fused paired-weight `_mm512_madd_epi16` L1 matmul (512 `i16` -> 64 `i16` clamped `[0, l1_max]`).
#[inline(always)]
pub fn l1_matmul_pair_512x64(
    act: &[i16x; 512],
    w_pair: &[[i16x; 128]; 256],
    bias: &[i32x; 64],
    l1_max: i32x,
) -> [i16x; 64] {
    l1_matmul_pair_512x64_shifted::<0>(act, w_pair, bias, l1_max)
}

/// Fused paired-weight L1 matmul dengan shift aritmatika kanan 6 bit (`q_scaled`).
#[inline(always)]
pub fn l1_matmul_pair_512x64_shift6(
    act: &[i16x; 512],
    w_pair: &[[i16x; 128]; 256],
    bias: &[i32x; 64],
    l1_max: i32x,
) -> [i16x; 64] {
    l1_matmul_pair_512x64_shifted::<6>(act, w_pair, bias, l1_max)
}

#[inline(always)]
fn l1_matmul_pair_512x64_shifted<const SHIFT: u32>(
    act: &[i16x; 512],
    w_pair: &[[i16x; 128]; 256],
    bias: &[i32x; 64],
    l1_max: i32x,
) -> [i16x; 64] {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512_vnni() {
            // SAFETY: fitur CPU AVX-512F+BW+VNNI telah diverifikasi; dimensi tetap 512 -> 64.
            return unsafe {
                super::l1_avx512::l1_matmul_pair_512x64_vnni::<SHIFT>(act, w_pair, bias, l1_max)
            };
        }
        if has_avx512_bw() {
            // SAFETY: fitur CPU AVX-512F+BW telah diverifikasi; dimensi tetap 512 -> 64.
            return unsafe {
                super::l1_avx512::l1_matmul_pair_512x64_avx512::<SHIFT>(act, w_pair, bias, l1_max)
            };
        }
        if is_x86_feature_detected!("avx2") {
            // SAFETY: fitur CPU AVX2 telah diverifikasi; dimensi tetap 512 -> 64.
            return unsafe {
                super::l1_avx2::l1_matmul_pair_512x64_avx2::<SHIFT>(act, w_pair, bias, l1_max)
            };
        }
    }
    let mut acc = *bias;
    for k in 0..256 {
        // SAFETY: `2*k + 1 < 512`, `2*j + 1 < 128`.
        unsafe {
            let a0 = *act.get_unchecked(2 * k) as i32x;
            let a1 = *act.get_unchecked(2 * k + 1) as i32x;
            if (a0 | a1) == 0 {
                continue;
            }
            let row = w_pair.get_unchecked(k);
            for j in 0..64 {
                let w0 = *row.get_unchecked(2 * j) as i32x;
                let w1 = *row.get_unchecked(2 * j + 1) as i32x;
                *acc.get_unchecked_mut(j) += a0 * w0 + a1 * w1;
            }
        }
    }
    std::array::from_fn(|j| (acc[j] >> SHIFT).clamp(0, l1_max) as i16x)
}

/// Fused paired-weight `_mm512_madd_epi16` L2 matmul (64 `i16` -> 32 `i32`).
#[inline(always)]
pub fn l2_matmul_pair_64x32(
    l1: &[i16x; 64],
    w_pair: &[[i16x; 64]; 32],
    bias: &[i32x; 32],
) -> [i32x; 32] {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512_vnni() {
            // SAFETY: fitur CPU AVX-512F+BW+VNNI telah diverifikasi; dimensi tetap 64 -> 32.
            return unsafe { super::l2::l2_matmul_pair_64x32_vnni(l1, w_pair, bias) };
        }
        if has_avx512_bw() {
            // SAFETY: fitur CPU AVX-512F+BW telah diverifikasi; dimensi tetap 64 -> 32.
            return unsafe { super::l2::l2_matmul_pair_64x32_avx512(l1, w_pair, bias) };
        }
        if is_x86_feature_detected!("avx2") {
            // SAFETY: fitur CPU AVX2 telah diverifikasi; dimensi tetap 64 -> 32.
            return unsafe { super::l2::l2_matmul_pair_64x32_avx2(l1, w_pair, bias) };
        }
    }
    let mut acc = *bias;
    for k in 0..32 {
        // SAFETY: `2*k + 1 < 64`, `2*j + 1 < 64`.
        unsafe {
            let a0 = *l1.get_unchecked(2 * k) as i32x;
            let a1 = *l1.get_unchecked(2 * k + 1) as i32x;
            if (a0 | a1) == 0 {
                continue;
            }
            let row = w_pair.get_unchecked(k);
            for j in 0..32 {
                let w0 = *row.get_unchecked(2 * j) as i32x;
                let w1 = *row.get_unchecked(2 * j + 1) as i32x;
                *acc.get_unchecked_mut(j) += a0 * w0 + a1 * w1;
            }
        }
    }
    acc
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::*;

    fn lcg(s: &mut u64) -> u64 {
        *s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *s
    }

    fn small(s: &mut u64, span: i32) -> i32 {
        let t = (lcg(s) >> 33) as i32;
        (t % (2 * span + 1)) - span
    }

    fn scalar_l1<const SHIFT: u32>(
        act: &[i16x; 512],
        w_pair: &[[i16x; 128]; 256],
        bias: &[i32x; 64],
        l1_max: i32x,
    ) -> [i16x; 64] {
        let mut acc = *bias;
        for k in 0..256 {
            let a0 = act[2 * k] as i32;
            let a1 = act[2 * k + 1] as i32;
            if (a0 | a1) == 0 {
                continue;
            }
            for j in 0..64 {
                acc[j] += a0 * (w_pair[k][2 * j] as i32) + a1 * (w_pair[k][2 * j + 1] as i32);
            }
        }
        std::array::from_fn(|j| (acc[j] >> SHIFT).clamp(0, l1_max) as i16x)
    }

    fn scalar_l2(l1: &[i16x; 64], w_pair: &[[i16x; 64]; 32], bias: &[i32x; 32]) -> [i32x; 32] {
        let mut acc = *bias;
        for k in 0..32 {
            let a0 = l1[2 * k] as i32;
            let a1 = l1[2 * k + 1] as i32;
            if (a0 | a1) == 0 {
                continue;
            }
            for j in 0..32 {
                acc[j] += a0 * (w_pair[k][2 * j] as i32) + a1 * (w_pair[k][2 * j + 1] as i32);
            }
        }
        acc
    }

    #[test]
    fn matmul_dispatch_matches_scalar_reference() {
        let mut s: u64 = 7;
        let mut act = [0i16; 512];
        for v in act.iter_mut() {
            *v = small(&mut s, 20) as i16;
        }
        act[0] = 0;
        act[1] = 0;
        act[2] = -300;
        let mut w1 = [[0i16; 128]; 256];
        for row in w1.iter_mut() {
            for v in row.iter_mut() {
                *v = small(&mut s, 20) as i16;
            }
        }
        let mut bias = [0i32; 64];
        for v in bias.iter_mut() {
            *v = small(&mut s, 100);
        }
        assert_eq!(
            l1_matmul_pair_512x64(&act, &w1, &bias, 256),
            scalar_l1::<0>(&act, &w1, &bias, 256)
        );
        assert_eq!(
            l1_matmul_pair_512x64_shift6(&act, &w1, &bias, 256),
            scalar_l1::<6>(&act, &w1, &bias, 256)
        );

        let mut l1 = [0i16; 64];
        for v in l1.iter_mut() {
            *v = small(&mut s, 30) as i16;
        }
        let mut w2 = [[0i16; 64]; 32];
        for row in w2.iter_mut() {
            for v in row.iter_mut() {
                *v = small(&mut s, 20) as i16;
            }
        }
        let mut b2 = [0i32; 32];
        for v in b2.iter_mut() {
            *v = small(&mut s, 100);
        }
        assert_eq!(
            l2_matmul_pair_64x32(&l1, &w2, &b2),
            scalar_l2(&l1, &w2, &b2)
        );
    }
}
