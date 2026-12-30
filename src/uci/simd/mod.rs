#![allow(dead_code)]
//! Deteksi fitur SIMD CPU dan dispatcher kernel rendah level untuk host UCI.

#[cfg(target_arch = "aarch64")]
mod neon;
#[cfg(target_arch = "x86_64")]
mod x86;

use lingyun::nn::model::{LY_H_K, LY_L1};

/// Nama instruksi SIMD tercepat yang tersedia pada CPU saat ini.
pub fn simd_backend_name() -> &'static str {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("avx512bw") {
            return "AVX-512";
        }
        if std::is_x86_feature_detected!("avx2") {
            return "AVX2";
        }
    }
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("neon") {
        return "NEON";
    }
    "Scalar"
}

/// Tambahkan bobot embedding `i8` sejumlah `LY_H_K` ke akumulator `i16` menggunakan jalur SIMD terbaik.
pub fn add_i8_to_i16(acc: &mut [i16; LY_H_K], weights: &[i8; LY_H_K]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("avx512bw") {
            // SAFETY: pemeriksaan fitur di atas menjamin dukungan AVX-512F + AVX-512BW.
            unsafe { x86::add_i8_to_i16_avx512(acc, weights) };
            return;
        }
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: pemeriksaan fitur di atas menjamin dukungan AVX2.
            unsafe { x86::add_i8_to_i16_avx2(acc, weights) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("neon") {
        // SAFETY: pemeriksaan fitur di atas menjamin dukungan NEON.
        unsafe { neon::add_i8_to_i16_neon(acc, weights) };
        return;
    }
    for (a, &w) in acc.iter_mut().zip(weights.iter()) {
        *a += w as i16;
    }
}

/// Kurangi bobot embedding `i8` sejumlah `LY_H_K` dari akumulator `i16`.
pub fn sub_i8_to_i16(acc: &mut [i16; LY_H_K], weights: &[i8; LY_H_K]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("avx512bw") {
            // SAFETY: pemeriksaan fitur di atas menjamin dukungan AVX-512F + AVX-512BW.
            unsafe { x86::sub_i8_to_i16_avx512(acc, weights) };
            return;
        }
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: pemeriksaan fitur di atas menjamin dukungan AVX2.
            unsafe { x86::sub_i8_to_i16_avx2(acc, weights) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("neon") {
        // SAFETY: pemeriksaan fitur di atas menjamin dukungan NEON.
        unsafe { neon::sub_i8_to_i16_neon(acc, weights) };
        return;
    }
    for (a, &w) in acc.iter_mut().zip(weights.iter()) {
        *a -= w as i16;
    }
}

/// Akumulasi satu blok sparse NNZ4 (`4` aktivasi tak berurutan x `64` output x `4` bobot bertanda).
pub fn nnz4_block_accum(l1_acc: &mut [i32; LY_L1], z4: &[u8; 4], w_blk: &[i8; LY_L1 * 4]) {
    let (z0, z1, z2, z3) = (z4[0] as i32, z4[1] as i32, z4[2] as i32, z4[3] as i32);
    if (z0 | z1 | z2 | z3) == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("avx512bw") {
        // SAFETY: pemeriksaan fitur di atas menjamin dukungan AVX-512F + AVX-512BW.
        unsafe { x86::nnz4_block_avx512(l1_acc, z0, z1, z2, z3, w_blk) };
        return;
    }
    for (acc, w4) in l1_acc.iter_mut().zip(w_blk.as_chunks::<4>().0) {
        *acc += z0 * w4[0] as i32 + z1 * w4[1] as i32 + z2 * w4[2] as i32 + z3 * w4[3] as i32;
    }
}
