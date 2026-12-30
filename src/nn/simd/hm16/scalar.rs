//! Fallback skalar bit-exact untuk kernel `HM16-H1536-PW-OB8`.

use crate::core::types::types::*;
use crate::nn::model::{LY_HM16_H, LY_HM16_PAIR, LY_HM16_QA};

#[inline(always)]
pub(super) fn add_i16_1536_scalar(dst: &mut [i16x; LY_HM16_H], src: &[i16x; LY_HM16_H]) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d = d.wrapping_add(s);
    }
}

#[inline(always)]
pub(super) fn sub_i16_1536_scalar(dst: &mut [i16x; LY_HM16_H], src: &[i16x; LY_HM16_H]) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d = d.wrapping_sub(s);
    }
}

#[inline(always)]
pub(super) fn sub_add_i16_1536_scalar(
    dst: &mut [i16x; LY_HM16_H],
    sub: &[i16x; LY_HM16_H],
    add: &[i16x; LY_HM16_H],
) {
    for i in 0..LY_HM16_H {
        dst[i] = dst[i].wrapping_sub(sub[i]).wrapping_add(add[i]);
    }
}

#[inline(always)]
pub(super) fn add4_i16_1536_scalar(
    dst: &mut [i16x; LY_HM16_H],
    a0: &[i16x; LY_HM16_H],
    a1: &[i16x; LY_HM16_H],
    a2: &[i16x; LY_HM16_H],
    a3: &[i16x; LY_HM16_H],
) {
    for i in 0..LY_HM16_H {
        dst[i] = dst[i]
            .wrapping_add(a0[i])
            .wrapping_add(a1[i])
            .wrapping_add(a2[i])
            .wrapping_add(a3[i]);
    }
}

#[inline(always)]
pub fn pairwise_crelu_dot_1536_scalar(acc: &[i16x; LY_HM16_H], w: &[i16x; LY_HM16_PAIR]) -> i32x {
    let mut sum: i32x = 0;
    for (i, &wi) in w.iter().enumerate() {
        let v0 = (acc[i] as i32x).clamp(0, LY_HM16_QA) as u32;
        let v1 = (acc[i + LY_HM16_PAIR] as i32x).clamp(0, LY_HM16_QA) as u32;
        sum += (((v0 * v1) >> 7) as i32x) * (wi as i32x);
    }
    sum
}
