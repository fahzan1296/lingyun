//! Operasi probe/simpan tabel transposisi lockless.
//! Dipisah dari `mod.rs` agar tiap file ≤175 LOC kode (AGENTS.md).

use std::sync::atomic::Ordering;

use super::Table;
use super::slot::{pack_data, unpack_data};
use super::{Entry, FLAG_EXACT};
use crate::core::types::types::*;

impl Table {
    /// Indeks cluster untuk kunci Zobrist.
    #[inline(always)]
    pub fn index_of(&self, key: u64x) -> usizex {
        (key as usizex) & self.mask
    }

    /// Prefetch seluruh cluster 64-byte ke cache L1 sebelum ekspansi node anak.
    #[inline(always)]
    pub fn prefetch(&self, key: u64x) {
        #[cfg(target_arch = "x86_64")]
        {
            let idx = self.index_of(key);
            // SAFETY: `idx <= self.mask < self.clusters.len()`.
            unsafe {
                let ptr = self.clusters.as_ptr().add(idx) as *const i8;
                std::arch::x86_64::_mm_prefetch(ptr, std::arch::x86_64::_MM_HINT_T0);
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = key;
        }
    }

    /// Probe 4 slot dalam satu cache line secara lockless; kunci harus cocok persis setelah XOR.
    #[inline(always)]
    pub fn probe(&self, key: u64x) -> Option<Entry> {
        let idx = self.index_of(key);
        // SAFETY: `idx = key & mask`, dan `mask = clusters.len() - 1` (pangkat dua).
        let cluster = unsafe { self.clusters.get_unchecked(idx) };
        for slot in &cluster.ways {
            let data = slot.data.load(Ordering::Relaxed);
            let kx = slot.key_xor.load(Ordering::Relaxed);
            if (kx ^ data) == key && data != 0 {
                return Some(unpack_data(key, data));
            }
        }
        None
    }

    /// Simpan entri secara lockless ke cluster 4-way dengan kebijakan aging + depth replacement:
    /// - Jika `key` sudah ada, perbarui di tempat bila generasi baru, `FLAG_EXACT`, atau cukup dalam.
    /// - Jika penuh, ganti slot kosong atau entri dengan skor `depth - 8 * age_diff` terendah
    ///   sehingga entri PV dalam tidak tertimpa oleh node qsearch `depth 0`.
    #[inline(always)]
    pub fn store(&self, key: u64x, score: i32x, depth: u16x, flag: u8x, best_move: u16x) {
        let idx = self.index_of(key);
        // SAFETY: `idx = key & mask < clusters.len()`.
        let cluster = unsafe { self.clusters.get_unchecked(idx) };
        let gen_cur = self.generation.load(Ordering::Relaxed) & 0x3F;

        let mut victim_idx: usizex = 0;
        let mut victim_score: i32x = i32::MAX;

        for (i, slot) in cluster.ways.iter().enumerate() {
            let old_data = slot.data.load(Ordering::Relaxed);
            if old_data == 0 {
                let new_data = pack_data(score, best_move, depth, flag, gen_cur);
                slot.data.store(new_data, Ordering::Relaxed);
                slot.key_xor.store(key ^ new_data, Ordering::Relaxed);
                return;
            }
            let old_kx = slot.key_xor.load(Ordering::Relaxed);
            let old_depth = ((old_data >> 48) & 0xFF) as u16x;
            let old_gen = ((old_data >> 58) & 0x3F) as u32x;
            if (old_kx ^ old_data) == key {
                if old_gen != gen_cur || flag == FLAG_EXACT || depth + 1 >= old_depth {
                    let keep_move = if best_move != 0 {
                        best_move
                    } else {
                        ((old_data >> 32) & 0xFFFF) as u16x
                    };
                    let new_data = pack_data(score, keep_move, depth, flag, gen_cur);
                    slot.data.store(new_data, Ordering::Relaxed);
                    slot.key_xor.store(key ^ new_data, Ordering::Relaxed);
                }
                return;
            }
            let age_diff = ((gen_cur.wrapping_sub(old_gen)) & 0x3F) as i32x;
            let sc = (old_depth as i32x) - age_diff * 8;
            if sc < victim_score {
                victim_score = sc;
                victim_idx = i;
            }
        }

        // Lindungi entri dalam dari generasi aktif terhadap timpaan qsearch dangkal.
        if (depth as i32x) + 4 >= victim_score {
            let slot = &cluster.ways[victim_idx];
            let new_data = pack_data(score, best_move, depth, flag, gen_cur);
            slot.data.store(new_data, Ordering::Relaxed);
            slot.key_xor.store(key ^ new_data, Ordering::Relaxed);
        }
    }
}
