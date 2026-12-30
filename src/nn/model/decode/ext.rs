//! Format `.ly1` v0 legacy tidak lagi didukung — hanya HM16 stabil yang dimuat.

use crate::core::types::types::*;

/// Format v0 legacy tidak didukung. Hanya HM16 stabil yang dimuat.
#[allow(dead_code)]
pub(super) fn validate_ext(_data: &[u8x]) -> boolx {
    FALSE
}

/// Format v0 legacy tidak didukung.
#[allow(dead_code)]
pub(super) fn load_ext(_data: &[u8x], _model: &mut super::LyModel) -> boolx {
    FALSE
}
