//! Tabel transposisi lockless 4-way set-associative (cluster 64-byte = 1 cache line)
//! dengan Hyatt-Mann XOR trick, aging + depth replacement, dan prefetch CPU untuk Lazy SMP.

mod slot;
#[cfg(test)]
mod tests;

pub use slot::{
    AtomicSlot, CLUSTER_WAYS, Cluster, Entry, FLAG_EXACT, FLAG_LOWER, FLAG_UPPER,
    TT_DEFAULT_BUCKETS, TT_EMPTY, from_tt_score, to_tt_score,
};

use std::sync::atomic::{AtomicU32, Ordering};

use crate::core::types::types::*;
use slot::{pack_data, unpack_data};

/// Tabel transposisi pangkat dua lockless 4-way yang aman dibagikan antar thread (`Sync`).
pub struct Table {
    clusters: Box<[Cluster]>,
    mask: usizex,
    generation: AtomicU32,
}

impl Table {
    /// Buat tabel transposisi dengan ukuran default (`TT_DEFAULT_BUCKETS` slot = 16 MiB).
    pub fn new() -> Self {
        Self::with_buckets(TT_DEFAULT_BUCKETS)
    }

    /// Buat tabel transposisi dengan total `buckets` slot (dibulatkan ke cluster pangkat dua).
    pub fn with_buckets(buckets: usizex) -> Self {
        let cluster_count = (buckets / CLUSTER_WAYS).max(256).next_power_of_two();
        let mut vec = Vec::with_capacity(cluster_count);
        for _ in 0..cluster_count {
            vec.push(Cluster::empty());
        }
        Self {
            clusters: vec.into_boxed_slice(),
            mask: cluster_count - 1,
            generation: AtomicU32::new(TT_EMPTY),
        }
    }

    /// Buat tabel transposisi dengan anggaran memori dalam megabyte (dibulatkan ke pangkat dua).
    pub fn with_mb(mb: usizex) -> Self {
        let bytes = mb.clamp(1, 2048).saturating_mul(1024 * 1024);
        let slot_size = std::mem::size_of::<AtomicSlot>().max(1);
        let raw_slots = (bytes / slot_size).max(1024);
        let pow2_slots = if raw_slots.is_power_of_two() {
            raw_slots
        } else {
            raw_slots.next_power_of_two() >> 1
        }
        .max(1024);
        Self::with_buckets(pow2_slots)
    }

    /// Ubah ukuran tabel transposisi sesuai opsi UCI `Hash` (MB) dan kosongkan isinya.
    pub fn resize_mb(&mut self, mb: usizex) {
        *self = Self::with_mb(mb);
    }

    /// Naikkan generasi agar entri lama menjadi prioritas penggantian.
    #[inline(always)]
    pub fn next_generation(&self) {
        self.generation.fetch_add(1, Ordering::Relaxed);
    }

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

    /// Hapus seluruh entri dan reset generasi.
    pub fn clear(&self) {
        for cluster in self.clusters.iter() {
            for slot in &cluster.ways {
                slot.key_xor.store(0, Ordering::Relaxed);
                slot.data.store(0, Ordering::Relaxed);
            }
        }
        self.generation.store(TT_EMPTY, Ordering::Relaxed);
    }
}

impl Default for Table {
    fn default() -> Self {
        Self::new()
    }
}
