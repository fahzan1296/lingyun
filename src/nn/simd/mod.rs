//! Kernel SIMD `unsafe` untuk inferensi dan akumulator LY-Net v1.
//!
//! Mendukung dispatch runtime AVX-512F+BW+VNNI (512-bit), AVX2 (256-bit), serta
//! fallback skalar yang identik bit-for-bit.

mod accum;
pub mod hm16;
mod layers;
mod stage1;

pub use accum::{
    add_i16_512, add4_i16_512, sub_add_i16_512, sub_i16_512, sub2_add1_i16_512, sub2_add2_i16_512,
};
pub use hm16::{
    add_i16_1536, add4_i16_1536, pairwise_crelu_dot_1536, sub_add_i16_1536, sub_i16_1536,
};
pub use layers::{
    film_gamma_256, l1_matmul_pair_512x64, l1_matmul_pair_512x64_shift6, l2_matmul_pair_64x32,
    pairwise_screlu_256,
};
pub use stage1::{screlu_dot1, screlu_vnni_dot1, stage1_dot1, stage1_dot3};
