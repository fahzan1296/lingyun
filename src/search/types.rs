//! Batas pencarian, statistik, dan pelaporan hasil pencarian.

use crate::core::types::types::*;

/// Interval node antara dua pemeriksaan callback berhenti dari host (pangkat dua).
/// Nilai lebih kecil membuat pencarian merespons permintaan berhenti (termasuk batas waktu)
/// lebih cepat, sehingga anggaran waktu terpakai lebih penuh sebelum search dihentikan.
pub const NODE_STOP_INTERVAL: u64x = 128;

/// Panjang maksimum Principal Variation (PV) yang dikembalikan ke UCI.
pub const PV_MAX: usizex = 64;

/// Kondisi berhenti dan parameter perilaku untuk satu pencarian.
#[derive(Clone, Copy, Debug)]
pub struct SearchLimits {
    /// Kedalaman maksimum pencarian (0 = tidak terbatas hingga PLY_MAX).
    pub depth_max: u32x,
    /// Maksimum node yang dicari (0 = tidak terbatas).
    pub nodes_max: u64x,
    /// Total anggaran waktu dalam milidetik (0 = tidak terbatas).
    /// Ditetapkan oleh host melalui callback `stop` / deadline.
    pub time_ms: u64x,
    /// Anggaran waktu lunak per langkah dalam milidetik (0 = tidak terbatas).
    pub move_time_ms: u64x,
    /// Jika benar, pencarian berjalan hingga secara eksplisit dihentikan.
    pub infinite: boolx,
    /// Besaran contempt dasar dalam centipawn (untuk keengganan remis adaptif).
    pub contempt: i32x,
}

impl SearchLimits {
    /// Buat batas default.
    pub fn new() -> Self {
        Self {
            depth_max: 0,
            nodes_max: 0,
            time_ms: 0,
            move_time_ms: 0,
            infinite: FALSE,
            contempt: 18,
        }
    }
}

impl Default for SearchLimits {
    fn default() -> Self {
        Self::new()
    }
}

/// Penghitung yang dikumpulkan saat pencarian berjalan.
#[derive(Clone, Copy, Debug, Default)]
pub struct SearchStats {
    /// Jumlah total node (main search + quiescence) yang dikunjungi.
    pub nodes: u64x,
}

impl SearchStats {
    pub fn new() -> Self {
        Self { nodes: 0 }
    }
}

/// Hasil akhir yang dipilih pencarian beserta skor, kedalaman, dan PV.
#[derive(Clone, Copy, Debug)]
pub struct SearchResult {
    /// Langkah terbaik pada root.
    pub best_move: u16x,
    /// Skor terbaik relatif sisi yang bergerak (centipawn atau mate).
    pub score: i32x,
    /// Kedalaman penuh terakhir yang selesai.
    pub depth: u32x,
    /// Jumlah total node yang dikunjungi.
    pub nodes: u64x,
    /// Durasi pencarian dalam milidetik (diisi oleh host UCI).
    pub elapsed_ms: u64x,
    /// Daftar langkah Principal Variation.
    pub pv: [u16x; PV_MAX],
    /// Panjang aktif pada `pv`.
    pub pv_len: usizex,
}

impl SearchResult {
    pub fn new() -> Self {
        Self {
            best_move: 0,
            score: 0,
            depth: 0,
            nodes: 0,
            elapsed_ms: 0,
            pv: [0; PV_MAX],
            pv_len: 0,
        }
    }
}

impl Default for SearchResult {
    fn default() -> Self {
        Self::new()
    }
}
