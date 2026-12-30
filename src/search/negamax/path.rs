//! Pelacakan pengulangan posisi (repetition) untuk riwayat permainan dan jalur pencarian aktif.
//!
//! Menyemai jendela pengulangan dari `Position::undo` agar pencarian mendeteksi
//! pengulangan dua kali maupun tiga kali secara akurat sepanjang partai.

use crate::core::position::board::position::Position;
use crate::core::types::types::*;

/// Kedalaman maksimum (ply) sebelum pencarian langsung mengevaluasi secara statis.
pub const PLY_MAX: u32x = 128;
/// Kapasitas total kunci (jendela riwayat partai + ply pencarian).
pub const PATH_CAP: usizex = 256;

/// Tumpukan kunci Zobrist posisi pada riwayat partai + jalur pencarian saat ini.
pub struct Path {
    /// Kunci posisi dari yang paling lama ke terbaru.
    keys: [u64x; PATH_CAP],
    /// Simpanan `window_start` sebelumnya per slot agar `pop()` memulihkan riwayat eksak.
    windows: [usizex; PATH_CAP],
    /// Jumlah kunci aktif saat ini.
    len: usizex,
    /// Indeks kunci pertama yang masih dapat terulang; sebelumnya ireversibel.
    window_start: usizex,
}

impl Path {
    /// Buat jalur kosong.
    pub fn new() -> Self {
        Self {
            keys: [0; PATH_CAP],
            windows: [0; PATH_CAP],
            len: 0,
            window_start: 0,
        }
    }

    /// Semai jalur dengan riwayat permainan ireversibel dari `pos.undo`.
    pub fn seed_from_position(&mut self, pos: &Position) {
        self.len = 0;
        self.window_start = 0;
        let start = if pos.undo_len > 120 {
            let floor = pos.undo_len - 120;
            pos.repetition_start.max(floor)
        } else {
            pos.repetition_start
        };
        let mut i = start;
        while i < pos.undo_len && self.len < PATH_CAP - PLY_MAX as usizex {
            self.keys[self.len] = pos.undo[i].key;
            self.len += 1;
            i += 1;
        }
        self.push(pos.key, FALSE);
    }

    /// Catat posisi yang dikunjungi pada tumpukan jalur.
    #[inline(always)]
    pub fn push(&mut self, key: u64x, irreversible: boolx) {
        if self.len < PATH_CAP {
            self.windows[self.len] = self.window_start;
            self.keys[self.len] = key;
            if irreversible {
                self.window_start = self.len;
            }
            self.len += 1;
        }
    }

    /// Hapus posisi terbaru saat mundur (unmake) dan pulihkan batas jendela repetisi.
    #[inline(always)]
    pub fn pop(&mut self) {
        if self.len > 0 {
            self.len -= 1;
            self.window_start = self.windows[self.len];
        }
    }

    /// Benar bila `key` sudah pernah muncul di dalam jendela pengulangan aktif.
    #[inline(always)]
    pub fn repeats(&self, key: u64x) -> boolx {
        let mut i = self.len;
        while i > self.window_start {
            i -= 1;
            if self.keys[i] == key {
                return TRUE;
            }
        }
        FALSE
    }
}

impl Default for Path {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repetition_window_and_irreversible_reset() {
        let mut path = Path::new();
        path.push(11, false);
        path.push(22, false);
        assert!(path.repeats(11));
        assert!(!path.repeats(33));

        // Langkah ireversibel (mis. pion/tangkapan) memutus jendela pengulangan sebelumnya.
        path.push(33, true);
        assert!(!path.repeats(11));
        assert!(path.repeats(33));

        path.pop();
        assert!(!path.repeats(33));
        // Setelah pop langkah ireversibel, riwayat repetisi sebelumnya harus pulih eksak.
        assert!(path.repeats(11));
        assert!(path.repeats(22));
    }
}
