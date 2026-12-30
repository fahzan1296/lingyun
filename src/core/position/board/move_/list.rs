//! Buffer `MoveList` kapasitas tetap dan thread-local per-ply pool tanpa `memset`.

use crate::core::types::types::*;

use super::{FLAG_NONE, Move};

/// Kapasitas tetap daftar gerakan (kapasitas 256 mencakup setiap posisi legal).
pub const MOVE_LIST_MAX: usizex = 256;

/// Buffer gerakan dengan bidang `count`; dihasilkan oleh modul movegen.
#[derive(Clone, Copy)]
pub struct MoveList {
    pub moves: [Move; MOVE_LIST_MAX],
    pub scores: [i32x; MOVE_LIST_MAX],
    pub count: usizex,
}

impl MoveList {
    /// Buat daftar gerakan kosong dengan seluruh elemen terinisialisasi.
    #[inline(always)]
    pub fn new() -> Self {
        Self {
            moves: [FLAG_NONE; MOVE_LIST_MAX],
            scores: [0; MOVE_LIST_MAX],
            count: 0,
        }
    }

    /// Ambil pointer mutable ke slot `MoveList` per-ply di thread-local pool (tanpa `memset` 1.5 KB).
    ///
    /// # Safety
    /// Pemanggil wajib menjamin `ply < 130` dan tidak ada referensi aktif lain pada `ply` yang sama
    /// di thread saat ini (panggilan rekursif wajib menaikkan `ply`).
    #[inline(always)]
    pub unsafe fn ply_slot_mut(ply: usizex) -> *mut Self {
        use std::cell::UnsafeCell;
        thread_local! {
            static POOL: UnsafeCell<Box<[MoveList; 130]>> =
                UnsafeCell::new(Box::new([MoveList::new(); 130]));
        }
        POOL.with(|cell| {
            // SAFETY: kontrak pemanggil menjamin `ply < 130` dan eksklusivitas per ply.
            unsafe {
                let ptr = (*cell.get()).as_mut_ptr().add(ply);
                (*ptr).count = 0;
                ptr
            }
        })
    }

    /// Tambahkan gerakan ke daftar dengan pemeriksaan batas.
    #[inline(always)]
    pub fn push(&mut self, m: Move) {
        if self.count < MOVE_LIST_MAX {
            // SAFETY: baru saja memastikan `self.count < MOVE_LIST_MAX`.
            unsafe {
                *self.moves.get_unchecked_mut(self.count) = m;
            }
            self.count += 1;
        }
    }

    /// Tambahkan gerakan tanpa pemeriksaan batas untuk jalur panas movegen.
    ///
    /// # Safety
    /// Pemanggil wajib menjamin `self.count < MOVE_LIST_MAX` (256; posisi catur legal maks 218).
    #[inline(always)]
    pub unsafe fn push_unchecked(&mut self, m: Move) {
        debug_assert!(self.count < MOVE_LIST_MAX);
        // SAFETY: kontrak pemanggil menjamin `self.count < MOVE_LIST_MAX`.
        unsafe {
            *self.moves.get_unchecked_mut(self.count) = m;
        }
        self.count += 1;
    }
}

impl Default for MoveList {
    fn default() -> Self {
        Self::new()
    }
}
