//! Parser FEN ketat ke dalam `Position`.

use crate::core::position::board::position::Position;
use crate::core::position::board::square as sq;
use crate::core::types::square_of;
use crate::core::types::types::*;

use super::{key_of, place};

/// Parse catatan FEN ke `pos`. Mengembalikan `false` pada bidang yang rusak.
pub fn parse(pos: &mut Position, fen: &[u8x]) -> boolx {
    pos.clear();
    let (mut i, mut rank, mut file): (usizex, u32x, u32x) = (0, 7, 0);
    loop {
        if i >= fen.len() {
            return FALSE;
        }
        match fen[i] {
            b'1'..=b'8' => {
                file += (fen[i] - b'0') as u32x;
                i += 1;
            }
            b'/' => {
                if file != 8 || rank == 0 {
                    return FALSE;
                }
                rank -= 1;
                file = 0;
                i += 1;
            }
            c @ (b'P' | b'N' | b'B' | b'R' | b'Q' | b'K' | b'p' | b'n' | b'b' | b'r' | b'q'
            | b'k') => {
                if file >= 8 {
                    return FALSE;
                }
                place(pos, sq::char_to_piece(c), square_of(file, rank));
                file += 1;
                i += 1;
            }
            _ => break,
        }
    }
    if file != 8 || rank != 0 {
        return FALSE;
    }

    // Validasi: masing-masing sisi harus memiliki tepat satu raja dan pion tidak di rank 1/8.
    let wk = sq::make_piece(sq::COLOR_WHITE, sq::PIECE_KING);
    let bk = sq::make_piece(sq::COLOR_BLACK, sq::PIECE_KING);
    if pos.by_piece[wk].count_ones() != 1 || pos.by_piece[bk].count_ones() != 1 {
        return FALSE;
    }
    let wp = sq::make_piece(sq::COLOR_WHITE, sq::PIECE_PAWN);
    let bp = sq::make_piece(sq::COLOR_BLACK, sq::PIECE_PAWN);
    let back_ranks: u64x = 0xFFu64 | (0xFFu64 << 56);
    if (pos.by_piece[wp] | pos.by_piece[bp]) & back_ranks != 0 {
        return FALSE;
    }

    skip_spaces(fen, &mut i);
    if i >= fen.len() {
        return FALSE;
    }
    pos.turn = match fen[i] {
        b'w' => sq::COLOR_WHITE,
        b'b' => sq::COLOR_BLACK,
        _ => return FALSE,
    };
    i += 1;

    skip_spaces(fen, &mut i);
    pos.castling = 0;
    if i < fen.len() && fen[i] == b'-' {
        i += 1;
    } else {
        while i < fen.len() && fen[i] != b' ' {
            let bit = match fen[i] {
                b'K' => sq::CASTLE_WK,
                b'Q' => sq::CASTLE_WQ,
                b'k' => sq::CASTLE_BK,
                b'q' => sq::CASTLE_BQ,
                _ => return FALSE,
            };
            if pos.castling & bit != 0 {
                return FALSE;
            }
            pos.castling |= bit;
            i += 1;
        }
    }
    // Mask hak castling agar konsisten dengan keberadaan raja dan benteng di petak asal.
    sanitize_castling(pos);

    skip_spaces(fen, &mut i);
    pos.ep = sq::SQ_NONE;
    if i < fen.len() && fen[i] == b'-' {
        i += 1;
    } else if i + 1 < fen.len()
        && (b'a'..=b'h').contains(&fen[i])
        && matches!(fen[i + 1], b'3' | b'6')
    {
        pos.ep = square_of((fen[i] - b'a') as u32x, (fen[i + 1] - b'1') as u32x);
        i += 2;
    } else if i < fen.len() {
        return FALSE;
    }

    sanitize_ep(pos);

    skip_spaces(fen, &mut i);
    pos.halfmove_clock = read_number(fen, &mut i).min(u16::MAX as u32) as u16x;
    skip_spaces(fen, &mut i);
    let fm = read_number(fen, &mut i).min(u16::MAX as u32) as u16x;
    pos.fullmove_number = fm.max(1);

    pos.key = key_of(pos);
    pos.undo_len = 0;
    pos.repetition_start = 0;
    TRUE
}

fn sanitize_castling(pos: &mut Position) {
    let wk = sq::make_piece(sq::COLOR_WHITE, sq::PIECE_KING);
    let wr = sq::make_piece(sq::COLOR_WHITE, sq::PIECE_ROOK);
    let bk = sq::make_piece(sq::COLOR_BLACK, sq::PIECE_KING);
    let br = sq::make_piece(sq::COLOR_BLACK, sq::PIECE_ROOK);
    if pos.piece_at(sq::SQ_E1) != wk || pos.piece_at(sq::SQ_H1) != wr {
        pos.castling &= !sq::CASTLE_WK;
    }
    if pos.piece_at(sq::SQ_E1) != wk || pos.piece_at(sq::SQ_A1) != wr {
        pos.castling &= !sq::CASTLE_WQ;
    }
    if pos.piece_at(sq::SQ_E8) != bk || pos.piece_at(sq::SQ_H8) != br {
        pos.castling &= !sq::CASTLE_BK;
    }
    if pos.piece_at(sq::SQ_E8) != bk || pos.piece_at(sq::SQ_A8) != br {
        pos.castling &= !sq::CASTLE_BQ;
    }
}

fn sanitize_ep(pos: &mut Position) {
    if pos.ep == sq::SQ_NONE {
        return;
    }
    let ep = pos.ep as u32x;
    let valid_rank = (pos.turn == sq::COLOR_WHITE && ep / 8 == 5)
        || (pos.turn == sq::COLOR_BLACK && ep / 8 == 2);
    if !valid_rank {
        pos.ep = sq::SQ_NONE;
        return;
    }
    let (pawn_sq, expected) = if pos.turn == sq::COLOR_WHITE {
        (ep - 8, sq::make_piece(sq::COLOR_BLACK, sq::PIECE_PAWN))
    } else {
        (ep + 8, sq::make_piece(sq::COLOR_WHITE, sq::PIECE_PAWN))
    };
    let ep_empty = pos.piece_at(ep) == sq::PIECE_NONE;
    let pawn_there = pos.piece_at(pawn_sq) == expected;
    if !ep_empty || !pawn_there {
        pos.ep = sq::SQ_NONE;
    }
}

#[inline(always)]
fn skip_spaces(text: &[u8x], i: &mut usizex) {
    while *i < text.len() && text[*i] == b' ' {
        *i += 1;
    }
}

fn read_number(text: &[u8x], i: &mut usizex) -> u32x {
    let mut n: u32x = 0;
    while *i < text.len() && text[*i].is_ascii_digit() {
        n = n
            .saturating_mul(10)
            .saturating_add((text[*i] - b'0') as u32x);
        *i += 1;
    }
    n
}

#[cfg(test)]
mod tests {
    use super::parse;
    use crate::core::position::board::position::Position;
    use crate::core::position::board::square as sq;

    #[test]
    fn ep_valid_kept() {
        let mut pos = Position::new();
        assert!(parse(
            &mut pos,
            b"rnbqkbnr/pppppppp/8/4p3/8/8/PPPPPPPP/RNBQKBNR w KQkq e6 0 1"
        ));
        assert_ne!(pos.ep, sq::SQ_NONE);
    }

    #[test]
    fn ep_invalid_rank_sanitized() {
        let mut pos = Position::new();
        assert!(parse(
            &mut pos,
            b"rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq e3 0 1"
        ));
        assert_eq!(pos.ep, sq::SQ_NONE);
    }

    #[test]
    fn ep_missing_pawn_sanitized() {
        let mut pos = Position::new();
        assert!(parse(
            &mut pos,
            b"rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq e6 0 1"
        ));
        assert_eq!(pos.ep, sq::SQ_NONE);
    }

    #[test]
    fn castling_kept_when_king_and_rook_present() {
        let mut pos = Position::new();
        assert!(parse(
            &mut pos,
            b"rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
        ));
        assert_ne!(pos.castling & sq::CASTLE_WK, 0);
        assert_ne!(pos.castling & sq::CASTLE_WQ, 0);
        assert_ne!(pos.castling & sq::CASTLE_BK, 0);
        assert_ne!(pos.castling & sq::CASTLE_BQ, 0);
    }

    #[test]
    fn castling_dropped_without_rook() {
        let mut pos = Position::new();
        assert!(parse(
            &mut pos,
            b"rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBN1 w KQkq - 0 1"
        ));
        assert_eq!(pos.castling & sq::CASTLE_WK, 0);
        assert_ne!(pos.castling & sq::CASTLE_WQ, 0);
    }

    #[test]
    fn castling_all_dropped_without_pieces() {
        let mut pos = Position::new();
        assert!(parse(&mut pos, b"4k3/8/8/8/8/8/8/4K3 w KQkq - 0 1"));
        assert_eq!(pos.castling, 0);
    }

    #[test]
    fn render_round_trip_preserves_key() {
        let cases: [&[u8]; 3] = [
            b"rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            b"rnbqkbnr/pppppppp/8/4p3/8/8/PPPPPPPP/RNBQKBNR w KQkq e6 0 1",
            b"rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBN1 w KQkq - 0 1",
        ];
        for fen in cases {
            let mut a = Position::new();
            assert!(parse(&mut a, fen));
            let mut buf = [0u8; 96];
            let n = crate::core::position::fen::render(&a, &mut buf);
            let mut b = Position::new();
            assert!(parse(&mut b, &buf[..n]));
            assert_eq!(a.key, b.key);
            assert_eq!(a.ep, b.ep);
        }
    }
}
