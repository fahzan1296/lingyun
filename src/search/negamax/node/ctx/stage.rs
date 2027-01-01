//! Tipe status yang diteruskan dari Tahap 1 (staged TT-move) ke Tahap 2.

use crate::core::position::board::square as sq;
use crate::core::types::types::*;

/// Status yang diteruskan ke Tahap 2 bila TT-move tidak menghasilkan beta cutoff.
pub(crate) struct StagedState {
    pub(crate) tried_tt_move: u16x,
    pub(crate) legal_moves: usizex,
    pub(crate) best_score: i32x,
    pub(crate) best_move: u16x,
    pub(crate) alpha: i32x,
    pub(crate) quiet_tried: u16x,
    pub(crate) quiet_tried_piece: u8x,
}

impl StagedState {
    #[inline(always)]
    pub(crate) const fn empty(alpha: i32x) -> Self {
        Self {
            tried_tt_move: 0,
            legal_moves: 0,
            best_score: -SCORE_INF,
            best_move: 0,
            alpha,
            quiet_tried: 0,
            quiet_tried_piece: sq::PIECE_NONE as u8x,
        }
    }
}

/// Hasil Tahap 1 Staged TT-Move.
pub(crate) enum StagedTtOutcome {
    Cutoff(i32x),
    Stopped,
    Continue(StagedState),
}
