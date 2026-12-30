//! Pengujian unit untuk tabel transposisi lockless dan roundtrip skor mate.

use super::*;

#[test]
fn store_probe_and_preserve_best_move() {
    let tt = Table::with_buckets(1024);
    tt.next_generation();
    tt.store(0xDEAD_BEEF, 120, 4, FLAG_EXACT, 0x0123);
    let e = tt.probe(0xDEAD_BEEF).expect("entri harus ditemukan");
    assert_eq!(e.score, 120);
    assert_eq!(e.depth, 4);
    assert_eq!(e.best_move, 0x0123);

    // Pembaruan kunci sama tanpa best_move harus mempertahankan best_move lama.
    tt.store(0xDEAD_BEEF, 150, 5, FLAG_LOWER, 0);
    let e2 = tt.probe(0xDEAD_BEEF).expect("entri harus ditemukan");
    assert_eq!(e2.score, 150);
    assert_eq!(e2.best_move, 0x0123);
}

#[test]
fn mate_score_tt_roundtrip() {
    let mate_ply5 = mate_in(5);
    let stored = to_tt_score(mate_ply5, 5);
    assert_eq!(from_tt_score(stored, 5), mate_ply5);

    let mated_ply3 = -mate_in(3);
    let stored_neg = to_tt_score(mated_ply3, 3);
    assert_eq!(from_tt_score(stored_neg, 3), mated_ply3);
}

#[test]
fn with_mb_allocates_exact_power_of_two() {
    let tt4 = Table::with_mb(4);
    let expected_bytes = 4 * 1024 * 1024;
    let actual_bytes = tt4.clusters.len() * CLUSTER_WAYS * std::mem::size_of::<AtomicSlot>();
    assert_eq!(actual_bytes, expected_bytes);
}
