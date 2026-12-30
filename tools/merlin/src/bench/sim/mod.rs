//! TinyNNUE training simulator and 4-scenario verification benchmark.

mod bench_ab;
mod bench_cd;
mod nnue;

pub use nnue::{StepTelemetry, TinyNnue};

pub fn run_full_training_simulation() {
    println!("=========================================================================");
    println!("  MERLIN v2.4 — Simulasi Pelatihan TinyNNUE (128 -> 32 -> 1, batch 16)");
    println!("=========================================================================\n");
    let teacher = nnue::make_teacher(2026);
    let tmp = std::env::temp_dir().join(format!("merlin_sim_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();
    let pure_us = bench_ab::run_part_ab(&teacher, &tmp);
    bench_cd::run_part_cd(&teacher, &tmp, pure_us);
}
