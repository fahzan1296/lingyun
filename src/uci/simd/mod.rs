//! Deteksi fitur SIMD CPU untuk pelaporan backend pada `uci` handshake.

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
