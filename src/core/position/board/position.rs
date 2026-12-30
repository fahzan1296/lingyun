//! Position: seluruh status yang dapat dicari dalam satu struct berukuran tetap.
//! Occupancy disimpan per bidak dan per warna plus peta flat `board_of`, sehingga
//! tiga tampilan tidak pernah bertentangan. Semua pembaruan melalui modul
//! execution (`do_move` / `undo_move`) yang memelihara kunci Zobrist dan tumpukan
//! undo secara inkremental; tidak ada yang mengalokasi.

use crate::core::position::board::move_ as mv;
use crate::core::position::board::square as sq;
use crate::core::types::types::*;

/// Maksimum ply yang disimpan di tumpukan undo; cukup untuk pencarian perpetual.
pub const MAX_PLY: usizex = 1024;

/// Satu catatan undo: segala sesuatu yang diubah gerakan yang tidak dapat di-rekompute.
#[derive(Clone, Copy)]
pub struct UndoRecord {
    /// Kunci Zobrist sebelum gerakan.
    pub key: u64x,
    /// Hak castling sebelum gerakan.
    pub castling: u8x,
    /// Square en-passant sebelum gerakan (di-encode sebagai u32 untuk alignment).
    pub ep: u32x,
    /// Jam setengah gerak sebelum gerakan.
    pub halfmove_clock: u16x,
    /// Nomor gerak penuh sebelum gerakan.
    pub fullmove_number: u16x,
    /// Jenis bidak yang ditangkap (PIECE_NONE jika diam).
    pub captured: usizex,
    /// Gerakan yang dilakukan.
    pub m: mv::Move,
}

impl UndoRecord {
    /// Buat catatan kosong.
    const fn blank() -> Self {
        Self {
            key: 0,
            castling: 0,
            ep: sq::SQ_NONE,
            halfmove_clock: 0,
            fullmove_number: 0,
            captured: sq::PIECE_NONE,
            m: mv::FLAG_NONE,
        }
    }
}

/// Posisi yang dapat dicari.
pub struct Position {
    /// Bidak per jenis (indeks gabungan).
    pub by_piece: [u64x; sq::PIECE_COUNT],
    /// Bidak per warna.
    pub by_color: [u64x; sq::COLOR_COUNT],
    /// Occupansi gabungan.
    pub occupied: u64x,
    /// Peta flat papan.
    pub board_of: [usizex; sq::SQ_COUNT as usize],
    /// Sisi yang bergerak.
    pub turn: u8x,
    /// Hak castling.
    pub castling: u8x,
    /// Square en-passant.
    pub ep: u32x,
    /// Jam setengah gerak.
    pub halfmove_clock: u16x,
    /// Nomor gerak penuh.
    pub fullmove_number: u16x,
    /// Kunci Zobrist.
    pub key: u64x,
    /// Tumpukan undo.
    pub undo: [UndoRecord; MAX_PLY],
    /// Panjang tumpukan undo.
    pub undo_len: usizex,
    /// Awal deteksi repetisi.
    pub repetition_start: usizex,
}

impl Position {
    /// Buat posisi kosong.
    pub fn new() -> Self {
        Self {
            by_piece: [0; sq::PIECE_COUNT],
            by_color: [0; sq::COLOR_COUNT],
            occupied: 0,
            board_of: [sq::PIECE_NONE; sq::SQ_COUNT as usize],
            turn: sq::COLOR_WHITE,
            castling: 0,
            ep: sq::SQ_NONE,
            halfmove_clock: 0,
            fullmove_number: 1,
            key: 0,
            undo: [UndoRecord::blank(); MAX_PLY],
            undo_len: 0,
            repetition_start: 0,
        }
    }

    /// Bersihkan posisi ke keadaan kosong.
    pub fn clear(&mut self) {
        self.by_piece = [0; sq::PIECE_COUNT];
        self.by_color = [0; sq::COLOR_COUNT];
        self.occupied = 0;
        self.board_of = [sq::PIECE_NONE; sq::SQ_COUNT as usize];
        self.turn = sq::COLOR_WHITE;
        self.castling = 0;
        self.ep = sq::SQ_NONE;
        self.halfmove_clock = 0;
        self.fullmove_number = 1;
        self.key = 0;
        self.undo_len = 0;
        self.repetition_start = 0;
    }

    /// Petak raja untuk `color`.
    #[inline(always)]
    pub fn king_square(&self, color: u8x) -> u32x {
        let king = sq::make_piece(color & 1, sq::PIECE_KING);
        // SAFETY: `king` adalah 5 (putih) atau 11 (hitam), keduanya < `PIECE_COUNT` (12).
        let bb = unsafe { *self.by_piece.get_unchecked(king) };
        if bb != 0 {
            return bb.trailing_zeros();
        }
        sq::SQ_NONE
    }

    /// Bidak pada petak.
    #[inline(always)]
    pub fn piece_at(&self, sq_index: u32x) -> usizex {
        // SAFETY: `sq_index & 63` selalu berada dalam batas `board_of` (64).
        unsafe { *self.board_of.get_unchecked((sq_index & 63) as usize) }
    }

    /// Benar bila sisi yang bergerak sedang dalam skak.
    #[inline(always)]
    pub fn in_check(&self) -> boolx {
        super::execution::check::side_to_move_in_check(self)
    }

    /// Evaluasi PSQT statis dasar (relatif sisi yang bergerak).
    #[inline(always)]
    pub fn score(&self) -> i32x {
        crate::core::eval::psqt::evaluate(self)
    }
}

impl Default for Position {
    fn default() -> Self {
        Self::new()
    }
}
