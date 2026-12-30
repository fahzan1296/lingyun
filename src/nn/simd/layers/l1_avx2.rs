//! Kernel AVX2 untuk lapisan L1 matmul berpasangan (512 -> 64).

use crate::core::types::types::*;

#[target_feature(enable = "avx2")]
pub(super) unsafe fn l1_matmul_pair_512x64_avx2<const SHIFT: u32>(
    activated: &[i16x; 512],
    w_pair: &[[i16x; 128]; 256],
    bias: &[i32x; 64],
    l1_max: i32x,
) -> [i16x; 64] {
    use std::arch::x86_64::*;
    let b_ptr = bias.as_ptr();
    let mut a0 = unsafe { _mm256_loadu_si256(b_ptr as *const __m256i) };
    let mut a1 = unsafe { _mm256_loadu_si256(b_ptr.add(8) as *const __m256i) };
    let mut a2 = unsafe { _mm256_loadu_si256(b_ptr.add(16) as *const __m256i) };
    let mut a3 = unsafe { _mm256_loadu_si256(b_ptr.add(24) as *const __m256i) };
    let mut a4 = unsafe { _mm256_loadu_si256(b_ptr.add(32) as *const __m256i) };
    let mut a5 = unsafe { _mm256_loadu_si256(b_ptr.add(40) as *const __m256i) };
    let mut a6 = unsafe { _mm256_loadu_si256(b_ptr.add(48) as *const __m256i) };
    let mut a7 = unsafe { _mm256_loadu_si256(b_ptr.add(56) as *const __m256i) };

    let zero_v = _mm256_setzero_si256();
    let act_pairs = activated.as_ptr() as *const i32;
    for chunk in 0..32 {
        let base = chunk * 8;
        let pv = unsafe { _mm256_loadu_si256(act_pairs.add(base) as *const __m256i) };
        let zmask = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(pv, zero_v)));
        let mut mask = (!zmask) & 0xff;
        while mask != 0 {
            let b = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let k = base + b;
            let pair = unsafe { *act_pairs.add(k) };
            let va = _mm256_set1_epi32(pair);
            let row = unsafe { w_pair.get_unchecked(k).as_ptr() };
            unsafe {
                a0 = _mm256_add_epi32(
                    a0,
                    _mm256_madd_epi16(va, _mm256_loadu_si256(row as *const __m256i)),
                );
                a1 = _mm256_add_epi32(
                    a1,
                    _mm256_madd_epi16(va, _mm256_loadu_si256(row.add(16) as *const __m256i)),
                );
                a2 = _mm256_add_epi32(
                    a2,
                    _mm256_madd_epi16(va, _mm256_loadu_si256(row.add(32) as *const __m256i)),
                );
                a3 = _mm256_add_epi32(
                    a3,
                    _mm256_madd_epi16(va, _mm256_loadu_si256(row.add(48) as *const __m256i)),
                );
                a4 = _mm256_add_epi32(
                    a4,
                    _mm256_madd_epi16(va, _mm256_loadu_si256(row.add(64) as *const __m256i)),
                );
                a5 = _mm256_add_epi32(
                    a5,
                    _mm256_madd_epi16(va, _mm256_loadu_si256(row.add(80) as *const __m256i)),
                );
                a6 = _mm256_add_epi32(
                    a6,
                    _mm256_madd_epi16(va, _mm256_loadu_si256(row.add(96) as *const __m256i)),
                );
                a7 = _mm256_add_epi32(
                    a7,
                    _mm256_madd_epi16(va, _mm256_loadu_si256(row.add(112) as *const __m256i)),
                );
            }
        }
    }

    let mut tmp = [0i32; 64];
    let t_ptr = tmp.as_mut_ptr();
    unsafe {
        _mm256_storeu_si256(t_ptr as *mut __m256i, a0);
        _mm256_storeu_si256(t_ptr.add(8) as *mut __m256i, a1);
        _mm256_storeu_si256(t_ptr.add(16) as *mut __m256i, a2);
        _mm256_storeu_si256(t_ptr.add(24) as *mut __m256i, a3);
        _mm256_storeu_si256(t_ptr.add(32) as *mut __m256i, a4);
        _mm256_storeu_si256(t_ptr.add(40) as *mut __m256i, a5);
        _mm256_storeu_si256(t_ptr.add(48) as *mut __m256i, a6);
        _mm256_storeu_si256(t_ptr.add(56) as *mut __m256i, a7);
    }
    let mut out = [0i16; 64];
    for j in 0..64 {
        out[j] = (tmp[j] >> SHIFT).clamp(0, l1_max) as i16x;
    }
    out
}
