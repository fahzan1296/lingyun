//! Move ordering dasar berbasis MVV-LVA dan promosi.
//!
//! Digunakan pada root iterative deepening dan quiescence; killer, countermove,
//! history, serta lazy SEE ordering berada di `negamax::see`.

use crate::core::position::board::move_ as mv;
use crate::core::position::board::position::Position;
use crate::core::position::board::square as sq;
use crate::core::types::types::*;

/// Skor heuristik MVV-LVA untuk satu langkah: tangkapan menurut nilai korban,
/// promosi menurut bonus bidak promosi.
#[inline(always)]
pub fn score_move(pos: &Position, m: mv::Move) -> i32x {
    let flag = mv::move_flag(m);
    if flag == mv::FLAG_EP {
        return 200;
    }
    let to = mv::move_to(m);
    let victim = pos.piece_at(to);
    if mv::is_capture(m) {
        let attacker = pos.piece_at(mv::move_from(m));
        return 1000 + piece_value(victim) - piece_value(attacker) / 16;
    }
    if mv::is_promo(m) {
        return 800 + piece_value(sq::make_piece(pos.turn, mv::promo_kind(m))) / 4;
    }
    0
}

/// Nilai material standar untuk MVV-LVA.
#[inline(always)]
fn piece_value(piece: usizex) -> i32x {
    match sq::piece_kind(piece) {
        sq::PIECE_KNIGHT => 320,
        sq::PIECE_BISHOP => 330,
        sq::PIECE_ROOK => 500,
        sq::PIECE_QUEEN => 900,
        sq::PIECE_KING => 20_000,
        _ => 100,
    }
}

/// Urutkan daftar langkah in-place (selection sort) dari skor tertinggi ke terendah.
pub fn sort(list: &mut mv::MoveList) {
    let mut i = 0;
    while i + 1 < list.count {
        let mut best = i;
        let mut best_score = list.scores[i];
        let mut j = i + 1;
        while j < list.count {
            if list.scores[j] > best_score {
                best = j;
                best_score = list.scores[j];
            }
            j += 1;
        }
        if best != i {
            list.moves.swap(i, best);
            list.scores.swap(i, best);
        }
        i += 1;
    }
}

/// Isi array skor dengan MVV-LVA lalu urutkan daftar langkah.
pub fn score_and_sort(pos: &Position, list: &mut mv::MoveList) {
    let mut i = 0;
    while i < list.count {
        list.scores[i] = score_move(pos, list.moves[i]);
        i += 1;
    }
    sort(list);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::position::fen;
    use crate::core::position::movegen::generate;

    #[test]
    fn mvv_lva_prefers_queen_capture_over_quiet() {
        let mut pos = Position::new();
        assert!(fen::parse(&mut pos, b"4k3/8/8/3q4/4P3/8/8/4K3 w - - 0 1"));
        let mut list = mv::MoveList::new();
        generate::generate_legal(&mut pos, &mut list);
        score_and_sort(&pos, &mut list);
        assert!(list.count > 0);
        // Tangkapan pion ke menteri (e4xd5) harus berada di indeks 0.
        assert!(mv::is_capture(list.moves[0]));
    }
}
