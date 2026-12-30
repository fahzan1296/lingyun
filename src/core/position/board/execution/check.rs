//! Pemeriksaan skak: apakah raja sisi yang bergerak sedang diancam.

use crate::core::position::board::position::Position;
use crate::core::types::types::*;

/// Benar jika sisi yang bergerak sedang dalam skak pada posisi saat ini.
pub fn side_to_move_in_check(pos: &Position) -> boolx {
    super::apply::is_in_check(pos, pos.turn)
}
