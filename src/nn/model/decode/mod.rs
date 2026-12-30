//! Dispatcher validasi dan pemuatan format biner `.ly1` (ringkas 1.72 MB & penuh 4.94 MB).

mod compact;
mod ext;

use super::LyModel;
use crate::core::types::types::*;

/// Validasi buffer byte mentah terhadap salah satu skema `.ly1` v1 yang didukung.
pub fn validate(data: &[u8x]) -> boolx {
    compact::validate_compact(data) || ext::validate_ext(data)
}

/// Muat buffer `.ly1` (format ringkas maupun format penuh `lingyun-model.ly1`) ke `model`.
pub fn load_into(data: &[u8x], model: &mut LyModel) -> boolx {
    if compact::validate_compact(data) {
        return compact::load_compact(data, model);
    }
    if ext::validate_ext(data) {
        return ext::load_ext(data, model);
    }
    FALSE
}
