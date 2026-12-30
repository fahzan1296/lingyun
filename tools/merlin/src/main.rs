#![allow(clippy::collapsible_if)]
mod cli;

use merlin::MERLIN_SPEC_VERSION;
use std::env;

fn main() {
    let args: Vec<String> = env::args().collect();
    let cmd = args.get(1).map(String::as_str).unwrap_or("verify");

    match cmd {
        "verify" => cli::run_full_v24_verification(),
        "demo" => cli::demo::run_tinynnue_demo(),
        "simulate" => merlin::sim::run_full_training_simulation(),
        "prove" => merlin::ablation::run_empirical_proof(),
        "sweep" => cli::demo::run_beta_sweep_cli(),
        "daemon" => cli::demo::run_uds_daemon_cli(&args[2..]),
        "info" => print_info(),
        _ => {
            eprintln!(
                "Penggunaan: merlin [daemon [socket_path] [data_dir] | prove | verify | simulate | sweep | demo | info]"
            );
            std::process::exit(1);
        }
    }
}

fn print_info() {
    println!(
        "Merlin Autonomous Training Orchestrator — Spec v{MERLIN_SPEC_VERSION} (Rust Edition 2024)"
    );
    println!("Komponen Inti:");
    println!("  1. Two-Sided SW-PH + Welford Warm-Up (warmup_steps=50) + Periodic Re-Basing O(1)");
    println!(
        "  2. Time-Discounted Contextual UCB (beta terkunci di [0.20, 0.35], Smooth Backoff n0=5)"
    );
    println!("  3. MAD Scale Floor dengan Guard Domain Wajib (sigma_min_domain)");
    println!("  4. Lock-Free SPSC Async Ring Buffer & Batched Observer");
    println!("  5. Dual-Tier Safety Gate (CRC-32 IEEE RAM / SHA-256 Disk + Snapshot Fallback)");
    println!("  6. Fencing Token (barrier_epoch) & Fail-Open Limit (safe_halt pada timeout ke-3)");
    println!("  7. Out-of-Band System Guard (RSS 80%/90%, HALTED_OOB tanpa auto-resume)");
    println!(
        "  8. Micro-Branching Workers (setpgid + PR_SET_CHILD_SUBREAPER + waitpid + /dev/shm)"
    );
    println!("  9. Experience Store SQLite WAL Single-Writer Only (Batch / Normal / Full)");
}
