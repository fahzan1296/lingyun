//! Ekstraksi fitur: FEN ke 770 indeks fitur piece-square + side-to-move.

use lingyun::core::position::board::position::Position;
use lingyun::core::position::board::square::COLOR_WHITE;
use lingyun::core::position::fen::parse;

/// Jumlah total fitur input (64 petak × 12 tipe bidak = 768, ditambah 2 side-to-move = 770).
pub const FEATURE_COUNT: usize = 770;

/// Indeks fitur untuk giliran jalan Putih dan Hitam.
pub const SIDE_TO_MOVE_WHITE: usize = 768;
pub const SIDE_TO_MOVE_BLACK: usize = 769;

/// Ekstrak indeks fitur aktif dari string FEN.
pub fn extract_features(fen: &[u8]) -> Vec<usize> {
    let mut pos = Position::new();
    if !parse(&mut pos, fen) {
        panic!(
            "Failed to parse FEN: {}",
            core::str::from_utf8(fen).unwrap_or("invalid utf8")
        );
    }
    extract_features_from_position(&pos)
}

/// Ekstrak indeks fitur aktif dari `Position`.
pub fn extract_features_from_position(pos: &Position) -> Vec<usize> {
    let mut features = Vec::with_capacity(32);

    for (piece_type, &bb_init) in pos.by_piece.iter().enumerate() {
        let mut bb = bb_init;
        while bb != 0 {
            let sq = bb.trailing_zeros() as usize;
            bb &= bb - 1;
            features.push(piece_type * 64 + sq);
        }
    }

    if pos.turn == COLOR_WHITE {
        features.push(SIDE_TO_MOVE_WHITE);
    } else {
        features.push(SIDE_TO_MOVE_BLACK);
    }

    features.sort_unstable();
    features
}

/// Konversi indeks fitur aktif menjadi vektor input padat `[f32; 770]` untuk pelatihan.
pub fn features_to_input(active: &[usize]) -> [f32; FEATURE_COUNT] {
    let mut input = [0.0f32; FEATURE_COUNT];
    for &idx in active {
        if idx < FEATURE_COUNT {
            input[idx] = 1.0;
        }
    }
    input
}

/// Verifikasi jumlah fitur dasar (`768` piece-square + `2` side-to-move).
pub const fn verify_feature_count() -> bool {
    FEATURE_COUNT == 768 + 2
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_start_position_features() {
        let fen = b"rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
        let features = extract_features(fen);
        assert_eq!(features.len(), 33);
        assert!(features.contains(&SIDE_TO_MOVE_WHITE));
        assert!(!features.contains(&SIDE_TO_MOVE_BLACK));
        for sq in 8..16 {
            assert!(features.contains(&sq), "white pawn on {sq}");
        }
        for sq in 48..56 {
            assert!(features.contains(&(6 * 64 + sq)), "black pawn on {sq}");
        }
    }

    #[test]
    fn test_side_to_move_black() {
        let fen = b"rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1";
        let features = extract_features(fen);
        assert!(features.contains(&SIDE_TO_MOVE_BLACK));
        assert!(!features.contains(&SIDE_TO_MOVE_WHITE));
    }

    #[test]
    fn test_feature_count_constant() {
        assert!(verify_feature_count());
        assert_eq!(FEATURE_COUNT, 770);
    }

    #[test]
    fn test_features_to_input() {
        let fen = b"rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
        let features = extract_features(fen);
        let input = features_to_input(&features);
        let sum: f32 = input.iter().sum();
        assert_eq!(sum, 33.0);
    }

    #[test]
    fn test_deterministic() {
        let fen = b"rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
        assert_eq!(extract_features(fen), extract_features(fen));
    }
}
