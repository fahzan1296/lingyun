//! Evaluasi Tapered PeSTO (MG/EG) + Bishop Pair dalam centipawn.
//!
//! Skor relatif sisi yang bergerak (`pos.turn`): positif berarti sisi yang bergerak unggul.
//! Menggunakan tabel PeSTO standar (disusun visual rank 8 `a8..h8` ke rank 1 `a1..h1`),
//! sehingga untuk koordinat Lingyun (`a1 = 0 .. h8 = 63`):
//! - Putih membaca indeks `s ^ 56`
//! - Hitam membaca indeks `s`

use crate::core::position::board::position::Position;
use crate::core::position::board::square as sq;
use crate::core::types::intrinsics::ctz64;
use crate::core::types::types::*;

/// Nilai material standar (dipertahankan untuk kompatibilitas konstanta publik).
pub const VALUE_PAWN: i32x = 100;
pub const VALUE_KNIGHT: i32x = 320;
pub const VALUE_BISHOP: i32x = 330;
pub const VALUE_ROOK: i32x = 500;
pub const VALUE_QUEEN: i32x = 900;
pub const VALUE_KING: i32x = 0;

/// Bobot fase permainan per jenis bidak (total awal = 24).
const PHASE_INC: [i32x; 6] = [0, 1, 1, 2, 4, 0];
const MAX_PHASE: i32x = 24;

/// Nilai material PeSTO middlegame (P, N, B, R, Q, K).
const MG_VALUE: [i32x; 6] = [82, 337, 365, 477, 1025, 0];
/// Nilai material PeSTO endgame (P, N, B, R, Q, K).
const EG_VALUE: [i32x; 6] = [94, 281, 297, 512, 936, 0];

/// Bonus pasangan gajah (bishop pair).
const BISHOP_PAIR_MG: i32x = 30;
const BISHOP_PAIR_EG: i32x = 45;

/// Tabel PeSTO Middlegame (disusun visual `a8..h1`).
const MG_TABLE: [[i16x; 64]; 6] = [
    // Pion MG
    [
        0, 0, 0, 0, 0, 0, 0, 0, 98, 134, 61, 95, 68, 126, 34, -11, -6, 7, 26, 31, 65, 56, 25, -20,
        -14, 13, 6, 21, 23, 12, 17, -23, -27, -2, -5, 12, 17, 6, 10, -25, -26, -4, -4, -10, 3, 3,
        33, -12, -35, -1, -20, -23, -15, 24, 38, -22, 0, 0, 0, 0, 0, 0, 0, 0,
    ],
    // Kuda MG
    [
        -167, -89, -34, -49, 61, -97, -15, -107, -73, -41, 72, 36, 23, 62, 7, -17, -47, 60, 37, 65,
        84, 129, 73, 44, -9, 17, 19, 53, 37, 69, 18, 22, -13, 4, 16, 13, 28, 19, 21, -8, -23, -9,
        12, 10, 19, 17, 25, -16, -29, -53, -12, -3, -1, 18, -14, -19, -105, -21, -58, -33, -17,
        -28, -19, -23,
    ],
    // Gajah MG
    [
        -29, 4, -82, -37, -25, -42, 7, -8, -26, 16, -18, -13, 30, 59, 18, -47, -16, 37, 43, 40, 35,
        50, 37, -2, -4, 5, 19, 50, 37, 37, 7, -2, -6, 13, 13, 26, 34, 12, 10, 4, 0, 15, 15, 15, 14,
        27, 18, 10, 4, 15, 16, 0, 7, 21, 33, 1, -33, -3, -14, -21, -13, -12, -39, -21,
    ],
    // Benteng MG
    [
        32, 42, 32, 51, 63, 9, 31, 43, 27, 32, 58, 62, 80, 67, 26, 44, -5, 19, 26, 36, 17, 45, 61,
        16, -24, -11, 7, 26, 24, 35, -8, -20, -36, -26, -12, -1, 9, -7, 6, -23, -45, -25, -16, -17,
        3, 0, -5, -33, -44, -16, -20, -9, -1, 11, -6, -71, -19, -13, 1, 17, 16, 7, -37, -26,
    ],
    // Menteri MG
    [
        -28, 0, 29, 12, 59, 44, 43, 45, -24, -39, -5, 1, -16, 57, 28, 54, -13, -17, 7, 8, 29, 56,
        47, 57, -27, -27, -16, -16, -1, 17, -2, 1, -9, -26, -9, -10, -2, -4, 3, -3, -14, 2, -11,
        -2, -5, 2, 14, 5, -35, -8, 11, 2, 8, 15, -3, 1, -1, -18, -9, 10, -15, -25, -31, -50,
    ],
    // Raja MG
    [
        -65, 23, 16, -15, -56, -34, 2, 13, 29, -1, -20, -7, -8, -4, -38, -29, -9, 24, 2, -16, -20,
        6, 22, -22, -17, -20, -12, -27, -30, -25, -14, -36, -49, -1, -27, -39, -46, -44, -33, -51,
        -14, -14, -22, -46, -44, -30, -15, -27, 1, 7, -8, -64, -43, -16, 9, 8, -15, 36, 12, -54, 8,
        -28, 24, 14,
    ],
];

/// Tabel PeSTO Endgame (disusun visual `a8..h1`).
const EG_TABLE: [[i16x; 64]; 6] = [
    // Pion EG
    [
        0, 0, 0, 0, 0, 0, 0, 0, 178, 173, 158, 134, 147, 132, 165, 187, 94, 100, 85, 67, 56, 53,
        82, 84, 32, 24, 13, 5, -2, 4, 17, 17, 13, 9, -3, -7, -7, -8, 3, -1, 4, 7, -6, 1, 0, -5, -1,
        -8, 13, 8, 8, 10, 13, 0, 2, -7, 0, 0, 0, 0, 0, 0, 0, 0,
    ],
    // Kuda EG
    [
        -58, -38, -13, -28, -31, -27, -63, -99, -25, -8, -25, -2, -9, -25, -24, -52, -24, -20, 10,
        9, -1, -9, -19, -41, -17, 3, 22, 22, 22, 11, 8, -18, -18, -6, 16, 25, 16, 17, 4, -18, -23,
        -3, -1, 15, 10, -3, -20, -22, -42, -20, -10, -5, -2, -20, -23, -44, -29, -51, -23, -15,
        -22, -18, -50, -64,
    ],
    // Gajah EG
    [
        -14, -21, -11, -8, -7, -9, -17, -24, -8, -4, 7, -12, -3, -13, -4, -14, 2, -8, 0, -1, -2, 6,
        0, 4, -3, 9, 12, 9, 14, 10, 3, 2, -6, 3, 13, 19, 7, 10, -3, -9, -12, -3, 8, 10, 13, 3, -7,
        -15, -14, -18, -7, -1, 4, -9, -15, -27, -23, -9, -23, -5, -9, -16, -5, -17,
    ],
    // Benteng EG
    [
        13, 10, 18, 15, 12, 12, 8, 5, 11, 13, 13, 11, -3, 3, 8, 3, 7, 7, 7, 5, 4, -3, -5, -3, 4, 3,
        13, 1, 2, 1, -1, 2, 3, 5, 8, 4, -5, -6, -8, -11, -4, 0, -5, -1, -7, -12, -8, -16, -6, -6,
        0, 2, -9, -9, -11, -3, -9, 2, 3, -1, -5, -13, 4, -20,
    ],
    // Menteri EG
    [
        -9, 22, 22, 27, 27, 19, 10, 20, -17, 20, 32, 41, 58, 25, 30, 0, -20, 6, 9, 49, 47, 35, 19,
        9, 3, 22, 24, 45, 57, 40, 57, 36, -18, 28, 19, 47, 31, 34, 39, 23, -16, -27, 15, 6, 9, 17,
        10, 5, -22, -23, -30, -16, -16, -23, -36, -32, -33, -28, -22, -43, -5, -32, -20, -41,
    ],
    // Raja EG
    [
        -74, -35, -18, -18, -11, 15, 4, -17, -12, 17, 14, 17, 17, 38, 23, 11, 10, 17, 23, 15, 20,
        45, 44, 13, -8, 22, 24, 27, 26, 33, 26, 3, -18, -4, 21, 24, 27, 23, 9, -11, -19, -3, 11,
        21, 23, 16, 7, -9, -27, -11, 4, 13, 14, 4, -5, -17, -53, -34, -21, -11, -28, -14, -24, -43,
    ],
];

/// Hitung evaluasi statis Tapered PeSTO (MG/EG + Bishop Pair), relatif sisi yang bergerak.
pub fn evaluate(pos: &Position) -> i32x {
    let mut mg_score: i32x = 0;
    let mut eg_score: i32x = 0;
    let mut phase: i32x = 0;

    for kind in 0..6 {
        let p_inc = PHASE_INC[kind];
        let mg_v = MG_VALUE[kind];
        let eg_v = EG_VALUE[kind];
        let mg_t = &MG_TABLE[kind];
        let eg_t = &EG_TABLE[kind];

        // Putih: indeks visual PeSTO = `s ^ 56`.
        let mut bb = pos.by_piece[sq::make_piece(sq::COLOR_WHITE, kind)];
        while bb != 0 {
            let s = ctz64(bb) as usizex;
            bb &= bb - 1;
            let idx = s ^ 56;
            mg_score += mg_v + mg_t[idx] as i32x;
            eg_score += eg_v + eg_t[idx] as i32x;
            phase += p_inc;
        }

        // Hitam: indeks visual PeSTO = `s` (sudah terbalik dari sudut pandang hitam).
        let mut bb = pos.by_piece[sq::make_piece(sq::COLOR_BLACK, kind)];
        while bb != 0 {
            let s = ctz64(bb) as usizex;
            bb &= bb - 1;
            mg_score -= mg_v + mg_t[s] as i32x;
            eg_score -= eg_v + eg_t[s] as i32x;
            phase += p_inc;
        }
    }

    // Bonus bishop pair.
    if pos.by_piece[sq::make_piece(sq::COLOR_WHITE, sq::PIECE_BISHOP)].count_ones() >= 2 {
        mg_score += BISHOP_PAIR_MG;
        eg_score += BISHOP_PAIR_EG;
    }
    if pos.by_piece[sq::make_piece(sq::COLOR_BLACK, sq::PIECE_BISHOP)].count_ones() >= 2 {
        mg_score -= BISHOP_PAIR_MG;
        eg_score -= BISHOP_PAIR_EG;
    }

    let mg_phase = phase.min(MAX_PHASE);
    let eg_phase = MAX_PHASE - mg_phase;
    let white_score = (mg_score * mg_phase + eg_score * eg_phase) / MAX_PHASE;
    if pos.turn == sq::COLOR_WHITE {
        white_score
    } else {
        -white_score
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::position::fen;

    #[test]
    fn startpos_is_symmetric_zero() {
        let mut pos = Position::new();
        assert!(fen::parse(
            &mut pos,
            b"rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
        ));
        assert_eq!(evaluate(&pos), 0);
    }

    #[test]
    fn white_pawn_seventh_rank_beats_second_rank() {
        let mut p_adv = Position::new();
        let mut p_home = Position::new();
        assert!(fen::parse(&mut p_adv, b"4k3/4P3/8/8/8/8/8/4K3 w - - 0 1"));
        assert!(fen::parse(&mut p_home, b"4k3/8/8/8/8/8/4P3/4K3 w - - 0 1"));
        assert!(evaluate(&p_adv) > evaluate(&p_home) + 100);
    }

    #[test]
    fn castled_king_beats_exposed_center_king_in_opening() {
        let mut p_safe = Position::new();
        let mut p_center = Position::new();
        assert!(fen::parse(
            &mut p_safe,
            b"rnbq1rk1/pppp1ppp/5n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQ1RK1 w - - 6 5"
        ));
        assert!(fen::parse(
            &mut p_center,
            b"rnbq1rk1/pppp1ppp/5n2/2b1p3/2B1P3/4KN2/PPPP1PPP/RNBQ3R w - - 6 5"
        ));
        assert!(evaluate(&p_safe) > evaluate(&p_center) + 50);
    }
}
