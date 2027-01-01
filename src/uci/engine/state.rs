//! State mesin UCI: model `LyModel` (`.ly1`), tabel transposisi lockless (`Hash`),
//! konfigurasi Lazy SMP (`Threads`), `Contempt`, dan kendali waktu.

use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::thread::JoinHandle;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::uci::book::PolyglotBook;
use lingyun::core::position::board::position::Position;
use lingyun::core::types::types::*;
use lingyun::nn::model::{LY_MAGIC, LyModel, load_into};
use lingyun::search::table::Table;

pub static STOP_REQUESTED: AtomicBool = AtomicBool::new(false);
pub static SMP_DONE: AtomicBool = AtomicBool::new(false);
pub static DEADLINE_MS: AtomicU64 = AtomicU64::new(u64::MAX);

/// Gandakan `Position` untuk worker Lazy SMP.
pub fn clone_pos(src: &Position) -> Position {
    let mut dst = Position::new();
    dst.by_piece = src.by_piece;
    dst.by_color = src.by_color;
    dst.occupied = src.occupied;
    dst.board_of = src.board_of;
    dst.turn = src.turn;
    dst.castling = src.castling;
    dst.ep = src.ep;
    dst.halfmove_clock = src.halfmove_clock;
    dst.fullmove_number = src.fullmove_number;
    dst.key = src.key;
    dst.undo = src.undo;
    dst.undo_len = src.undo_len;
    dst.repetition_start = src.repetition_start;
    dst
}

/// Waktu sistem saat ini dalam milidetik sejak UNIX epoch.
pub fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

/// Callback berhenti yang diperiksa secara berkala oleh jalur pencarian (termasuk stop Lazy SMP).
pub fn search_stopped() -> bool {
    STOP_REQUESTED.load(Ordering::Relaxed)
        || SMP_DONE.load(Ordering::Relaxed)
        || now_ms() >= DEADLINE_MS.load(Ordering::Relaxed)
}

/// Penyimpan bobot LY-Net v1 (`.ly1`) yang dibagikan antar thread secara aman.
pub struct ModelStore {
    pub ly: Box<LyModel>,
}

impl Default for ModelStore {
    fn default() -> Self {
        Self::new()
    }
}

impl ModelStore {
    pub fn new() -> Self {
        Self {
            ly: Box::new(LyModel::empty()),
        }
    }

    /// Deteksi header `LY1`, validasi penuh, dan muat bobot `.ly1`.
    pub fn load_bytes(&mut self, data: &[u8x]) -> bool {
        if data.len() >= 3 && data[0..3] == LY_MAGIC {
            return load_into(data, &mut self.ly);
        }
        false
    }
}

/// State global mesin UCI untuk satu sesi host.
pub struct Engine {
    pub pos: Arc<Mutex<Position>>,
    /// Tabel transposisi lockless bersama (di-swap hanya saat `setoption name Hash`).
    pub table: RwLock<Arc<Table>>,
    pub models: Arc<RwLock<ModelStore>>,
    pub search_handle: Mutex<Option<JoinHandle<()>>>,
    pub hash_mb: AtomicUsize,
    pub threads: AtomicUsize,
    pub move_overhead_ms: AtomicU64,
    pub max_move_time_ms: AtomicU64,
    pub contempt: AtomicI32,
    pub ponder: AtomicBool,
    pub multipv: AtomicUsize,
    pub show_wdl: AtomicBool,
    pub book_file: RwLock<String>,
    pub book: RwLock<Option<PolyglotBook>>,
}

impl Default for Engine {
    fn default() -> Self {
        Self::new()
    }
}

impl Engine {
    pub fn new() -> Self {
        let default_hash_mb = 16;
        Engine {
            pos: {
                let mut p = Position::new();
                lingyun::core::position::fen::parse(
                    &mut p,
                    b"rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
                );
                Arc::new(Mutex::new(p))
            },
            table: RwLock::new(Arc::new(Table::with_mb(default_hash_mb))),
            models: Arc::new(RwLock::new(ModelStore::new())),
            search_handle: Mutex::new(None),
            hash_mb: AtomicUsize::new(default_hash_mb),
            threads: AtomicUsize::new(1),
            move_overhead_ms: AtomicU64::new(20),
            max_move_time_ms: AtomicU64::new(20_000),
            contempt: AtomicI32::new(24),
            ponder: AtomicBool::new(false),
            multipv: AtomicUsize::new(1),
            show_wdl: AtomicBool::new(false),
            book_file: RwLock::new(String::new()),
            book: RwLock::new(None),
        }
    }

    /// Ambil handle `Arc<Table>` aktif secara O(1) tanpa menyalin isi TT.
    pub fn shared_table(&self) -> Arc<Table> {
        self.table.read().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// Ganti tabel transposisi dengan ukuran baru (`Hash` MB).
    pub fn resize_table(&self, mb: usize) {
        let mut guard = self.table.write().unwrap_or_else(|e| e.into_inner());
        *guard = Arc::new(Table::with_mb(mb));
    }

    /// Muat buffer `.ly1` ke penyimpanan model aktif.
    pub fn load_model(&self, data: &[u8x]) -> bool {
        let mut guard = self.models.write().unwrap_or_else(|e| e.into_inner());
        guard.load_bytes(data)
    }

    /// Hentikan pencarian yang sedang berjalan dan tunggu thread selesai dengan bersih.
    pub fn stop_and_join(&self) {
        STOP_REQUESTED.store(true, Ordering::Relaxed);
        let mut guard = self.search_handle.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(handle) = guard.take() {
            let _ = handle.join();
        }
        STOP_REQUESTED.store(false, Ordering::Relaxed);
        SMP_DONE.store(false, Ordering::Relaxed);
        DEADLINE_MS.store(u64::MAX, Ordering::Relaxed);
    }
}
