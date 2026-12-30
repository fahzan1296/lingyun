//! Dispatcher validasi dan pemuatan format biner `.ly1` (HM16 stabil 36,03 MiB).

mod compact;
mod ext;

use super::LyModel;
use super::hm16;
use crate::core::types::types::*;

/// Validasi buffer byte mentah terhadap skema `.ly1` HM16 yang didukung.
pub fn validate(data: &[u8x]) -> boolx {
    hm16::validate_hm16(data)
}

/// Muat buffer `.ly1` (format HM16 stabil) ke `model`.
pub fn load_into(data: &[u8x], model: &mut LyModel) -> boolx {
    if hm16::validate_hm16(data) {
        return hm16::load_hm16(data, model);
    }
    FALSE
}
