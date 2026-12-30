//! Dispatcher validasi dan pemuatan format biner `.ly1` (HM16 stabil 36,03 MiB & kompak 1,72 MB & legacy 4,94 MB).

mod compact;
mod ext;

use super::LyModel;
use super::hm16;
use crate::core::types::types::*;


/// Validasi buffer byte mentah terhadap salah satu skema `.ly1` v1 yang didukung.
pub fn validate(data: &[u8x]) -> boolx {
    hm16::validate_hm16(data) || compact::validate_compact(data) || ext::validate_ext(data)
}

/// Muat buffer `.ly1` (format HM16 stabil, kompak v1, atau legacy v0) ke `model`.
pub fn load_into(data: &[u8x], model: &mut LyModel) -> boolx {
    if hm16::validate_hm16(data) {
        return hm16::load_hm16(data, model);
    }
    if compact::validate_compact(data) {
        return compact::load_compact(data, model);
    }
    if ext::validate_ext(data) {
        return ext::load_ext(data, model);
    }
    FALSE
}
