//! Tabel transposisi lockless 4-way set-associative (cluster 64-byte = 1 cache line)
//! dengan Hyatt-Mann XOR trick, aging + depth replacement, dan prefetch CPU untuk Lazy SMP.

mod ops;
mod slot;
#[cfg(test)]
mod tests;

pub use slot::{
    AtomicSlot, CLUSTER_WAYS, Cluster, Entry, FLAG_EXACT, FLAG_LOWER, FLAG_UPPER,
    TT_DEFAULT_BUCKETS, TT_EMPTY, from_tt_score, to_tt_score,
};

use std::sync::atomic::{AtomicU32, Ordering};

use crate::core::types::types::*;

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
