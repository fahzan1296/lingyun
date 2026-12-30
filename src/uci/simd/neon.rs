#![allow(dead_code, unsafe_op_in_unsafe_fn)]
//! Kernel ARM NEON untuk utilitas SIMD host UCI.

use lingyun::nn::model::LY_H_K;

#[target_feature(enable = "neon")]
pub(super) unsafe fn add_i8_to_i16_neon(acc: &mut [i16; LY_H_K], weights: &[i8; LY_H_K]) {
    use std::arch::aarch64::*;
    let mut i = 0usize;
    while i < LY_H_K {
        let w8 = vld1_s8(weights.as_ptr().add(i));
        let w16 = vmovl_s8(w8);
        let a16 = vld1q_s16(acc.as_ptr().add(i));
        vst1q_s16(acc.as_mut_ptr().add(i), vaddq_s16(a16, w16));
        i += 8;
    }
}

#[target_feature(enable = "neon")]
pub(super) unsafe fn sub_i8_to_i16_neon(acc: &mut [i16; LY_H_K], weights: &[i8; LY_H_K]) {
    use std::arch::aarch64::*;
    let mut i = 0usize;
    while i < LY_H_K {
        let w8 = vld1_s8(weights.as_ptr().add(i));
        let w16 = vmovl_s8(w8);
        let a16 = vld1q_s16(acc.as_ptr().add(i));
        vst1q_s16(acc.as_mut_ptr().add(i), vsubq_s16(a16, w16));
        i += 8;
    }
}
