//! Format `.ly1` kompak (v1) tidak lagi didukung — hanya HM16 stabil yang dimuat.

use crate::core::types::types::*;

/// Format kompak v1 tidak didukung. Hanya HM16 stabil yang dimuat.
#[allow(dead_code)]
pub(super) fn validate_compact(_data: &[u8x]) -> boolx {
    FALSE
}

/// Format kompak v1 tidak didukung.
#[allow(dead_code)]
pub(super) fn load_compact(_data: &[u8x], _model: &mut super::LyModel) -> boolx {
    FALSE
}
