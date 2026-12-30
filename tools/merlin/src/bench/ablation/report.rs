use super::groups::{SparseGroupKind, run_dense_generalization_group, run_sparse_group};
use std::env;
use std::fs::{self, File};
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;
const T_CRIT_95_DF9: f64 = 2.262157;

#[derive(Debug, Clone)]
pub(crate) struct SeedAuditRow {
    pub(crate) group: &'static str,
    pub(crate) model: &'static str,
    pub(crate) seed: u64,
    pub(crate) base_fp32: f64,
    pub(crate) merlin_fp32: f64,
    pub(crate) paired_diff_fp32: f64, // merlin - base (negative = Merlin better)
    pub(crate) base_int8: f64,
    pub(crate) merlin_int8: f64,
    pub(crate) merlin_qgap: f64,
    pub(crate) restores: usize,
    pub(crate) anchor_illegal_reads: usize,
}

#[derive(Debug, Clone, Copy)]
struct StatsSummary {
    n_finite: usize,
    mean: f64,
    median: f64,
    std_dev: f64,
    ci95_low: f64,
    ci95_high: f64,
}

fn summarize(values: &[f64]) -> StatsSummary {
    let mut finite: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
    let n = finite.len();
    if n == 0 {
        return StatsSummary {
            n_finite: 0,
            mean: f64::NAN,
            median: f64::NAN,
            std_dev: f64::NAN,
            ci95_low: f64::NAN,
            ci95_high: f64::NAN,
        };
    }
    finite.sort_by(|a, b| a.total_cmp(b));
    let median = if n % 2 == 1 {
        finite[n / 2]
    } else {
        0.5 * (finite[n / 2 - 1] + finite[n / 2])
    };
    let mean = finite.iter().sum::<f64>() / (n as f64);
    let std_dev = if n > 1 {
        let var = finite.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / ((n - 1) as f64);
        var.sqrt()
    } else {
        0.0
    };
    let se = std_dev / (n as f64).sqrt();
    let half_ci = T_CRIT_95_DF9 * se;
    StatsSummary {
        n_finite: n,
        mean,
        median,
        std_dev,
        ci95_low: mean - half_ci,
        ci95_high: mean + half_ci,
    }
}

fn print_group_report(title: &str, rows: &[SeedAuditRow]) {
    let base_vals: Vec<f64> = rows.iter().map(|r| r.base_fp32).collect();
    let merlin_vals: Vec<f64> = rows.iter().map(|r| r.merlin_fp32).collect();
    let diffs: Vec<f64> = rows.iter().map(|r| r.paired_diff_fp32).collect();
    let total_restores: usize = rows.iter().map(|r| r.restores).sum();
    let wins = rows.iter().filter(|r| r.merlin_fp32 < r.base_fp32).count();
    let ties = rows
        .iter()
        .filter(|r| (r.merlin_fp32 - r.base_fp32).abs() < 1e-12)
        .count();
    let losses = rows.len() - wins - ties;
    let illegal: usize = rows.iter().map(|r| r.anchor_illegal_reads).sum();

    let sb = summarize(&base_vals);
    let sm = summarize(&merlin_vals);
    let sd = summarize(&diffs);

    println!(
        "=== {title} (n={}/{} finite seed, illegal_anchor_reads={illegal}) ===",
        sd.n_finite,
        rows.len()
    );
    println!(
        "  Base   FP32 Anchor: mean={:.5}, median={:.5}, sd={:.5}, 95% CI=[{:.5}, {:.5}]",
        sb.mean, sb.median, sb.std_dev, sb.ci95_low, sb.ci95_high
    );
    println!(
        "  Merlin FP32 Anchor: mean={:.5}, median={:.5}, sd={:.5}, 95% CI=[{:.5}, {:.5}]",
        sm.mean, sm.median, sm.std_dev, sm.ci95_low, sm.ci95_high
    );
    println!(
        "  Paired Diff (M-B) : mean={:+.5}, median={:+.5}, sd={:.5}, 95% CI=[{:+.5}, {:+.5}]",
        sd.mean, sd.median, sd.std_dev, sd.ci95_low, sd.ci95_high
    );
    println!("  Win/Tie/Loss      : {wins}/{ties}/{losses} | Total Restore={total_restores}\n");
}

pub fn run_empirical_proof() {
    let t0 = Instant::now();
    println!("=========================================================================");
    println!("  MERLIN v2.4 — Audit Ilmiah A/B Per-Seed & Uji Generalisasi (4 Kelompok)");
    println!("  512 Held-Out Anchor Independen (0 akses saat training/seleksi/reward)");
    println!("=========================================================================\n");

    let tmp = env::temp_dir().join(format!("merlin_audit_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    let g1 = run_sparse_group(&tmp, "G1_TinyNNUE_Normal", SparseGroupKind::Normal, 100);
    let g2 = run_sparse_group(
        &tmp,
        "G2_TinyNNUE_Divergence",
        SparseGroupKind::Divergence,
        200,
    );
    let g3 = run_sparse_group(&tmp, "G3_TinyNNUE_Collapse", SparseGroupKind::Collapse, 300);
    let g4_norm = run_dense_generalization_group(&tmp, "G4a_DenseMLP3_Normal", false, 400);
    let g4_fault = run_dense_generalization_group(&tmp, "G4b_DenseMLP3_OutlierBurst", true, 500);

    print_group_report("G1: TinyNNUE (128->32->1) — NORMAL (Tanpa Gangguan)", &g1);
    print_group_report(
        "G2: TinyNNUE (128->32->1) — GANGGUAN DIVERGENSI (LR=2.0)",
        &g2,
    );
    print_group_report(
        "G3: TinyNNUE (128->32->1) — GANGGUAN COLLAPSE (Dead-ReLU)",
        &g3,
    );
    print_group_report(
        "G4a: Generalisasi DenseMLP3 (64->48->16->1, Sine, LR=0.008) — NORMAL",
        &g4_norm,
    );
    print_group_report(
        "G4b: Generalisasi DenseMLP3 (64->48->16->1, Sine, LR=0.008) — OUTLIER BURST",
        &g4_fault,
    );

    // Export ALL 50 per-seed rows to CSV for independent inspection
    let csv_path = env::var("MERLIN_AUDIT_CSV")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("merlin_ablation_audit.csv"));
    let mut csv = File::create(&csv_path).expect("failed to create audit CSV");
    writeln!(
        csv,
        "group,model,seed,base_fp32_anchor_mse,merlin_fp32_anchor_mse,paired_diff_fp32,base_int8_anchor_mse,merlin_int8_anchor_mse,merlin_quant_gap,restores,anchor_illegal_reads"
    )
    .unwrap();

    for row in g1
        .iter()
        .chain(g2.iter())
        .chain(g3.iter())
        .chain(g4_norm.iter())
        .chain(g4_fault.iter())
    {
        writeln!(
            csv,
            "{},{},{},{:.8},{:.8},{:.8},{:.8},{:.8},{:.8},{},{}",
            row.group,
            row.model,
            row.seed,
            row.base_fp32,
            row.merlin_fp32,
            row.paired_diff_fp32,
            row.base_int8,
            row.merlin_int8,
            row.merlin_qgap,
            row.restores,
            row.anchor_illegal_reads
        )
        .unwrap();
    }

    let _ = fs::remove_dir_all(&tmp);
    println!(
        "Seluruh 50 baris hasil per-seed tersimpan di: {} (waktu total: {:.2} detik).",
        csv_path.display(),
        t0.elapsed().as_secs_f64()
    );
}
