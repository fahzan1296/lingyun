//! Dispatcher SIMD untuk dot product Stage-1 (`stage1_dot1` dan `stage1_dot3`).

#[cfg(target_arch = "x86_64")]
mod avx2;
#[cfg(target_arch = "x86_64")]
mod avx512;

use crate::core::types::types::*;

/// Hitung 1 dot product Stage-1 (`eval`) saat head auxiliary (sharpness/uncertainty) bernilai nol.
#[inline(always)]
pub fn stage1_dot1(ak: &[i16x; 512], w0: &[i16x; 512]) -> i32x {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512vnni")
            && is_x86_feature_detected!("avx512bw")
            && is_x86_feature_detected!("avx512f")
        {
            // SAFETY: fitur CPU AVX-512F+BW+VNNI telah diverifikasi; array berukuran tepat 512.
            return unsafe { avx512::stage1_dot1_vnni(ak, w0) };
        }
        if is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("avx512f") {
            // SAFETY: fitur CPU AVX-512F+BW telah diverifikasi; array berukuran tepat 512.
            return unsafe { avx512::stage1_dot1_avx512(ak, w0) };
        }
        if is_x86_feature_detected!("avx2") {
            // SAFETY: fitur CPU AVX2 telah diverifikasi; array berukuran tepat 512.
            return unsafe { avx2::stage1_dot1_avx2(ak, w0) };
        }
    }
    let mut s0: i32x = 0;
    for i in 0..512 {
        // SAFETY: `i < 512`.
        unsafe {
            s0 += (*ak.get_unchecked(i) as i32x) * (*w0.get_unchecked(i) as i32x);
        }
    }
    s0
}

/// Hitung 3 dot product Stage-1 secara bersamaan dalam satu lintasan memori terhadap `ak`.
#[inline(always)]
pub fn stage1_dot3(
    ak: &[i16x; 512],
    w0: &[i16x; 512],
    w1: &[i16x; 512],
    w2: &[i16x; 512],
) -> (i32x, i32x, i32x) {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512vnni")
            && is_x86_feature_detected!("avx512bw")
            && is_x86_feature_detected!("avx512f")
        {
            // SAFETY: fitur CPU AVX-512F+BW+VNNI telah diverifikasi; seluruh array berukuran 512.
            return unsafe { avx512::stage1_dot3_vnni(ak, w0, w1, w2) };
        }
        if is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("avx512f") {
            // SAFETY: fitur CPU AVX-512F+BW telah diverifikasi; seluruh array berukuran tepat 512.
            return unsafe { avx512::stage1_dot3_avx512(ak, w0, w1, w2) };
        }
        if is_x86_feature_detected!("avx2") {
            // SAFETY: fitur CPU AVX2 telah diverifikasi; seluruh array berukuran tepat 512.
            return unsafe { avx2::stage1_dot3_avx2(ak, w0, w1, w2) };
        }
    }
    let (mut s0, mut s1, mut s2) = (0i32, 0i32, 0i32);
    for i in 0..512 {
        // SAFETY: `i < 512`.
        unsafe {
            let v = *ak.get_unchecked(i) as i32x;
            s0 += v * (*w0.get_unchecked(i) as i32x);
            s1 += v * (*w1.get_unchecked(i) as i32x);
            s2 += v * (*w2.get_unchecked(i) as i32x);
        }
    }
    (s0, s1, s2)
}

/// Bullet-style wide SCReLU dot product: `sum(((clamp(ak[i], 0, 256)^2) >> 8) * w0[i])`.
#[inline(always)]
pub fn screlu_dot1(ak: &[i16x; 512], w0: &[i16x; 512]) -> i32x {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("avx512f") {
            // SAFETY: fitur CPU AVX-512F+BW telah diverifikasi; array berukuran tepat 512.
            return unsafe { avx512::screlu_dot1_avx512(ak, w0) };
        }
        if is_x86_feature_detected!("avx2") {
            // SAFETY: fitur CPU AVX2 telah diverifikasi; array berukuran tepat 512.
            return unsafe { avx2::screlu_dot1_avx2(ak, w0) };
        }
    }
    let mut s0: i32x = 0;
    for i in 0..512 {
        // SAFETY: `i < 512`.
        unsafe {
            let c = (*ak.get_unchecked(i) as i32x).clamp(0, 256);
            let sc = (c * c) >> 8;
            s0 += sc * (*w0.get_unchecked(i) as i32x);
        }
    }
    s0
}

/// Ultra-fast i16 native SCReLU dot product: `sum(((clamp(ak[i], 0, 255)^2) >> 9) * w0[i])`.
#[inline(always)]
pub fn screlu_vnni_dot1(ak: &[i16x; 512], w0: &[i16x; 512]) -> i32x {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512vnni")
            && is_x86_feature_detected!("avx512bw")
            && is_x86_feature_detected!("avx512f")
        {
            // SAFETY: fitur CPU AVX-512F+BW+VNNI telah diverifikasi; array berukuran tepat 512.
            return unsafe { avx512::screlu_vnni_dot1_vnni(ak, w0) };
        }
        if is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("avx512f") {
            // SAFETY: fitur CPU AVX-512F+BW telah diverifikasi; array berukuran tepat 512.
            return unsafe { avx512::screlu_vnni_dot1_avx512(ak, w0) };
        }
        if is_x86_feature_detected!("avx2") {
            // SAFETY: fitur CPU AVX2 telah diverifikasi; array berukuran tepat 512.
            return unsafe { avx2::screlu_vnni_dot1_avx2(ak, w0) };
        }
    }
    let mut s0: i32x = 0;
    for i in 0..512 {
        // SAFETY: `i < 512`.
        unsafe {
            let c = (*ak.get_unchecked(i) as i32x).clamp(0, 255);
            let sc = (c * c) >> 9;
            s0 += sc * (*w0.get_unchecked(i) as i32x);
        }
    }
    s0
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::*;

    fn bufs(seed: u64) -> ([i16x; 512], [i16x; 512]) {
        let mut s = seed;
        let mut a = [0i16; 512];
        let mut w = [0i16; 512];
        for i in 0..512 {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            a[i] = ((((s >> 33) as i32) % 601) - 300) as i16;

            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            w[i] = ((((s >> 40) as i32) % 601) - 300) as i16;
        }
        for (i, v) in [0i16, -1, 1, 255, 256, 257, 1000, -30000, 30000]
            .iter()
            .enumerate()
        {
            a[i] = *v;
        }
        (a, w)
    }

    fn dot(a: &[i16x; 512], w: &[i16x; 512]) -> i32x {
        let mut s = 0i32;
        for i in 0..512 {
            s += (a[i] as i32) * (w[i] as i32);
        }
        s
    }

    fn screlu(a: &[i16x; 512], w: &[i16x; 512], qmax: i32, shift: u32) -> i32x {
        let mut s = 0i32;
        for i in 0..512 {
            let c = (a[i] as i32).clamp(0, qmax);
            s += ((c * c) >> shift) * (w[i] as i32);
        }
        s
    }

    #[test]
    fn dispatch_matches_scalar_reference() {
        let (a, w) = bufs(1);
        let (b, w2) = bufs(2);
        assert_eq!(stage1_dot1(&a, &w), dot(&a, &w));
        assert_eq!(screlu_dot1(&a, &w), screlu(&a, &w, 256, 8));
        assert_eq!(screlu_vnni_dot1(&a, &w), screlu(&a, &w, 255, 9));
        assert_eq!(
            stage1_dot3(&a, &w, &w2, &b),
            (dot(&a, &w), dot(&a, &w2), dot(&a, &b))
        );
    }
}
