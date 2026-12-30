use std::fs;
use std::path::Path;
use std::time::Duration;

use super::nnue::{IN_DIM, TinyNnue, to_frame};
use crate::DeterministicRng;
use crate::bandit::BanditConfig;
use crate::detector::{AlarmDirection, MultiMetricDetector};
use crate::fencing::{BarrierTimeoutOutcome, CommandDisposition, FencedCommand, FencingConfig};
use crate::metrics::MetricKind;
use crate::oob_guard::{OobDecision, OobGuardConfig, SystemTelemetry};
use crate::orchestrator::{MerlinConfig, MerlinOrchestrator};
use crate::ring_buffer::AsyncObserverConfig;
use crate::safety_gate::IntegrityTier;
use crate::store::DurabilityMode;
use crate::worker::count_own_zombies_in_proc;

pub(super) fn run_part_cd(teacher: &[f32; IN_DIM], tmp: &Path, pure_us: f64) {
    // -------------------------------------------------------------------------
    // BAGIAN 4: Skenario C — Vanishing/Dead-ReLU Collapse + Korupsi 1-Byte Snapshot Fallback
    // -------------------------------------------------------------------------
    let cfg_c = MerlinConfig {
        run_id: "sim_collapse_fallback".into(),
        snapshot_dir: tmp.join("c_snaps"),
        sqlite_path: tmp.join("c_exp.db"),
        durability: DurabilityMode::Batch,
        observer: AsyncObserverConfig::default(),
        bandit: BanditConfig::default(),
        fencing: FencingConfig::default(),
        oob_guard: OobGuardConfig::default(),
        sigma_min_domain: 0.10,
        iqr_warmup: 0.0, // Edge case flat warm-up
        symptom_active_threshold: 0.4,
    };
    let mut merlin_c = MerlinOrchestrator::start(cfg_c).unwrap();
    let mut net_c = TinyNnue::new(404, 0.015);
    let mut rng_c = DeterministicRng::new(404);
    for _ in 0..100 {
        net_c.train_step(teacher, &mut rng_c, 0.05, 0.0);
    }
    let mut det_c = MultiMetricDetector::new_default();
    let mut collapse_detected_step: Option<u64> = None;
    let mut fallback_slot = String::new();
    let mut fallback_triggered = false;
    let mut dead_relu_at_collapse = 0.0f32;
    let mut dead_relu_after_restore = 0.0f32;
    let mut collapse_active = false;

    for step in 1..=900u64 {
        if step == 300 {
            let w = net_c.serialize_weights();
            merlin_c
                .save_snapshot("snap1_healthy", step, &w, IntegrityTier::DiskSha256)
                .unwrap();
        }
        if step == 450 {
            let w = net_c.serialize_weights();
            merlin_c
                .save_snapshot("snap2_latest", step, &w, IntegrityTier::DiskSha256)
                .unwrap();
            // Simulasi bit-flip / korupsi 1-byte pada snap2_latest di disk
            let p2 = tmp.join("c_snaps").join("snap2_latest.bin");
            let mut raw = fs::read(&p2).unwrap();
            raw[128] ^= 0x01;
            fs::write(&p2, raw).unwrap();
        }
        if step == 500 {
            collapse_active = true;
        }

        let bias = if collapse_active { 4.5 } else { 0.0 };
        let tel = net_c.train_step(teacher, &mut rng_c, 0.05, bias);
        let rep = det_c.observe(&to_frame(step, pure_us as f32, tel));

        if collapse_active
            && collapse_detected_step.is_none()
            && rep.alarms.iter().any(|&(k, dir, _)| {
                (k == MetricKind::GradNorm && dir == AlarmDirection::Collapse)
                    || (k == MetricKind::DeadReluPct && dir == AlarmDirection::Spike)
            })
        {
            collapse_detected_step = Some(step);
            dead_relu_at_collapse = tel.dead_relu_pct * 100.0;
            // Restore snapshot -> snap2 korup, otomatis fallback ke snap1_healthy
            if let Ok(Some(restored)) = merlin_c.restore_latest_valid() {
                fallback_triggered = restored.fell_back_from_corrupt;
                fallback_slot = restored.slot_name;
                assert!(net_c.restore_weights(&restored.payload));
                collapse_active = false;
            }
        }
        if step == 900 {
            dead_relu_after_restore = tel.dead_relu_pct * 100.0;
        }
    }
    let _ = merlin_c.shutdown();

    println!("[4] Skenario C — Dead-ReLU / Vanishing Collapse (Injeksi step 500) + Korupsi 1-Byte");
    println!(
        "    - Collapse terdeteksi     : step {} (LTD = {} langkah, dead_relu={dead_relu_at_collapse:.1}%)",
        collapse_detected_step.unwrap_or(0),
        collapse_detected_step.unwrap_or(500).saturating_sub(500)
    );
    println!(
        "    - Safety Gate Fallback    : korupsi snap2 tertangkap={fallback_triggered}, pulih ke '{fallback_slot}'"
    );
    println!("    - Dead-ReLU pasca-pulih   : {dead_relu_after_restore:.1}% (normal kembali)\n");

    // -------------------------------------------------------------------------
    // BAGIAN 5: Skenario D — Out-of-Band Guard, Fencing Crash-Loop, & Subreaper
    // -------------------------------------------------------------------------
    let cfg_d = MerlinConfig {
        run_id: "sim_sysguard".into(),
        snapshot_dir: tmp.join("d_snaps"),
        sqlite_path: tmp.join("d_exp.db"),
        durability: DurabilityMode::PerRowNormal,
        observer: AsyncObserverConfig::default(),
        bandit: BanditConfig::default(),
        fencing: FencingConfig::default(),
        oob_guard: OobGuardConfig::default(),
        sigma_min_domain: 0.10,
        iqr_warmup: 0.05,
        symptom_active_threshold: 0.4,
    };
    let mut merlin_d = MerlinOrchestrator::start(cfg_d).unwrap();

    // OOB Guard: 84% -> Warning, 93% -> TriggerSafePause (HALTED_OOB), 50% tanpa konfirmasi -> tetap terkunci, 50% + konfirmasi -> pulih
    let oob_warn = merlin_d.check_oob(&SystemTelemetry {
        rss_bytes: 840,
        mem_limit_bytes: 1000,
        rss_growth_bytes_per_sec: 0.0,
        step_ms: 0.02,
        baseline_median_step_ms: 0.015,
        since_last_heartbeat: Duration::from_secs(1),
    });
    let oob_crit = merlin_d.check_oob(&SystemTelemetry {
        rss_bytes: 930,
        mem_limit_bytes: 1000,
        rss_growth_bytes_per_sec: 5.0,
        step_ms: 0.02,
        baseline_median_step_ms: 0.015,
        since_last_heartbeat: Duration::from_secs(1),
    });
    let oob_auto_blocked = merlin_d.check_oob(&SystemTelemetry {
        rss_bytes: 450,
        mem_limit_bytes: 1000,
        rss_growth_bytes_per_sec: 0.0,
        step_ms: 0.015,
        baseline_median_step_ms: 0.015,
        since_last_heartbeat: Duration::from_secs(1),
    });
    let oob_resume_ok = merlin_d.operator_resume_oob(0.45, true).is_ok();

    // Fencing: 3 timeout beruntun
    let mut stale_drops = 0usize;
    let mut halted = false;
    for ep in 1..=3u64 {
        if matches!(
            merlin_d.on_barrier_timeout(),
            BarrierTimeoutOutcome::SafeHaltTriggered { .. }
        ) {
            halted = true;
        }
        if matches!(
            merlin_d.handle_fenced_command(FencedCommand::Ack { epoch: ep }),
            CommandDisposition::StaleDropped { .. } | CommandDisposition::RejectedHalted
        ) {
            stale_drops += 1;
        }
    }

    // Micro-Branching Worker timeout + Subreaper
    let mut reaped_total = 0usize;
    for i in 0..3 {
        let r = merlin_d
            .worker_coordinator()
            .run_isolated_worker(
                &format!("sim_w{i}"),
                "sh",
                &["-c", "sleep 15 & sleep 15"],
                Duration::from_millis(40),
                Duration::from_millis(20),
            )
            .unwrap();
        reaped_total += r.reaped_grandchildren;
    }
    let zombies = count_own_zombies_in_proc();
    let _ = merlin_d.shutdown();
    let _ = fs::remove_dir_all(tmp);

    println!("[5] Skenario D — Uji Ketahanan Sistem (OOB Guard, Fencing, Subreaper)");
    println!(
        "    - OOB Guard (RSS 84% -> 93% -> 45%) : warn={}, halted_oob={}, no_auto_resume={}, operator_resume={}",
        matches!(oob_warn, OobDecision::Warning(_)),
        matches!(oob_crit, OobDecision::TriggerSafePause { .. }),
        matches!(oob_auto_blocked, OobDecision::RemainHaltedOob { .. }),
        oob_resume_ok
    );
    println!(
        "    - Fencing Token (3 timeout)         : {stale_drops}/3 stale ACK dibuang, safe_halt={halted}"
    );
    println!(
        "    - Micro-Branch Subreaper (3 worker) : {reaped_total} proses di-reap, {zombies} zombie di /proc\n"
    );

    println!("Simulasi end-to-end Merlin v2.4 selesai dengan sukses.");
}
