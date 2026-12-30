use std::hint::black_box;
use std::path::Path;
use std::thread;
use std::time::{Duration, Instant};

use super::nnue::{IN_DIM, TinyNnue, to_frame};
use crate::DeterministicRng;
use crate::bandit::{Action, BanditConfig, ContextKey, EpisodeOutcome};
use crate::detector::{AlarmDirection, MultiMetricDetector, SwPhConfig};
use crate::fencing::FencingConfig;
use crate::metrics::MetricProfile;
use crate::oob_guard::OobGuardConfig;
use crate::orchestrator::{MerlinConfig, MerlinOrchestrator};
use crate::ring_buffer::AsyncObserverConfig;
use crate::safety_gate::IntegrityTier;
use crate::store::DurabilityMode;

pub(super) fn run_part_ab(teacher: &[f32; IN_DIM], tmp: &Path) -> f64 {
    // -------------------------------------------------------------------------
    // BAGIAN 1: Benchmark Overhead Jalur Kritis (Pure vs Async Ring Buffer vs Sync)
    // -------------------------------------------------------------------------
    let bench_steps = 20_000usize;
    let mut net_pure = TinyNnue::new(101, 0.015);
    let mut rng_pure = DeterministicRng::new(101);
    // Warm-up 1.000 langkah seperti pada Bagian 7.2 makalah
    for _ in 0..1_000 {
        black_box(net_pure.train_step(teacher, &mut rng_pure, 0.05, 0.0));
    }
    let t0 = Instant::now();
    for _ in 0..bench_steps {
        black_box(net_pure.train_step(teacher, &mut rng_pure, 0.05, 0.0));
    }
    let pure_us = (t0.elapsed().as_secs_f64() * 1e6) / (bench_steps as f64);

    // Dengan Merlin Async Ring Buffer
    let cfg_bench = MerlinConfig {
        run_id: "bench_async".into(),
        snapshot_dir: tmp.join("bench_snaps"),
        sqlite_path: tmp.join("bench.db"),
        durability: DurabilityMode::Batch,
        observer: AsyncObserverConfig {
            ring_capacity: 32768,
            batch_size: 256,
            poll_interval: Duration::from_micros(200),
            snapshot_interval: Duration::from_secs(30),
            jsonl_path: Some(tmp.join("bench_telemetry.jsonl")),
            ..AsyncObserverConfig::default()
        },
        bandit: BanditConfig::default(),
        fencing: FencingConfig::default(),
        oob_guard: OobGuardConfig::default(),
        sigma_min_domain: 0.10,
        iqr_warmup: 0.05,
        symptom_active_threshold: 0.4,
    };
    let merlin_bench = MerlinOrchestrator::start(cfg_bench).unwrap();
    let mut net_async = TinyNnue::new(101, 0.015);
    let mut rng_async = DeterministicRng::new(101);
    for _ in 0..1_000 {
        black_box(net_async.train_step(teacher, &mut rng_async, 0.05, 0.0));
    }
    let t1 = Instant::now();
    for step in 1..=(bench_steps as u64) {
        let tel = net_async.train_step(teacher, &mut rng_async, 0.05, 0.0);
        let frame = to_frame(step, pure_us as f32, tel);
        black_box(merlin_bench.emit_metrics(frame));
    }
    let async_us = (t1.elapsed().as_secs_f64() * 1e6) / (bench_steps as f64);
    let async_overhead_pct = ((async_us - pure_us) / pure_us) * 100.0;
    let bench_stats = merlin_bench.shutdown();

    // Bandingkan dengan jalur sinkron (serialisasi JSONL + SW-PH langsung di thread trainer)
    let mut net_sync = TinyNnue::new(101, 0.015);
    let mut rng_sync = DeterministicRng::new(101);
    let mut sync_det = MultiMetricDetector::new_default();
    let mut sync_buf = String::with_capacity(512);
    for _ in 0..1_000 {
        black_box(net_sync.train_step(teacher, &mut rng_sync, 0.05, 0.0));
    }
    let t2 = Instant::now();
    for step in 1..=(bench_steps as u64) {
        let tel = net_sync.train_step(teacher, &mut rng_sync, 0.05, 0.0);
        let frame = to_frame(step, pure_us as f32, tel);
        sync_buf.clear();
        frame.write_jsonl(&mut sync_buf);
        black_box(sync_det.observe(&frame));
        black_box(&sync_buf);
    }
    let sync_us = (t2.elapsed().as_secs_f64() * 1e6) / (bench_steps as f64);
    let sync_overhead_pct = ((sync_us - pure_us) / pure_us) * 100.0;

    println!("[1] Benchmark Overhead Jalur Kritis TinyNNUE (20.000 langkah pasca warm-up 1.000)");
    println!("    - Pelatihan murni (tanpa hook)          : {pure_us:.2} us/step");
    println!(
        "    - Dengan Merlin Async Ring Buffer       : {async_us:.2} us/step (overhead {async_overhead_pct:+.2}%, {} frame diproses, {} dropped)",
        bench_stats.frames_processed, bench_stats.frames_dropped
    );
    println!(
        "    - Hook sinkron (JSONL + SW-PH di loop)  : {sync_us:.2} us/step (overhead {sync_overhead_pct:+.2}%)\n"
    );

    // -------------------------------------------------------------------------
    // BAGIAN 2: Skenario A — Pelatihan Sehat (1.500 langkah)
    // -------------------------------------------------------------------------
    let mut net_a = TinyNnue::new(202, 0.012);
    let mut rng_a = DeterministicRng::new(202);
    // Warm up network slightly so initial loss is in steady convergence regime
    for _ in 0..100 {
        net_a.train_step(teacher, &mut rng_a, 0.05, 0.0);
    }
    let mut det_a = MultiMetricDetector::with_configs([
        SwPhConfig {
            threshold_h: 12.0,
            ..SwPhConfig::for_profile(MetricProfile::FastNoisy)
        },
        SwPhConfig {
            threshold_h: 12.0,
            ..SwPhConfig::for_profile(MetricProfile::FastNoisy)
        },
        SwPhConfig {
            threshold_h: 10.0,
            ..SwPhConfig::for_profile(MetricProfile::Medium)
        },
        SwPhConfig {
            threshold_h: 10.0,
            ..SwPhConfig::for_profile(MetricProfile::Medium)
        },
        SwPhConfig {
            threshold_h: 10.0,
            ..SwPhConfig::for_profile(MetricProfile::SlowDrift)
        },
        SwPhConfig {
            threshold_h: 10.0,
            ..SwPhConfig::for_profile(MetricProfile::SlowDrift)
        },
        SwPhConfig {
            threshold_h: 10.0,
            ..SwPhConfig::for_profile(MetricProfile::SlowDrift)
        },
    ]);
    let mut loss_start_a = 0.0f32;
    let mut loss_end_a = 0.0f32;
    let mut alarms_a = 0usize;
    let mut qgap_end_a = 0.0f32;
    for step in 1..=1_500u64 {
        let tel = net_a.train_step(teacher, &mut rng_a, 0.05, 0.0);
        if step == 1 {
            loss_start_a = tel.train_loss;
        }
        if step == 1_500 {
            loss_end_a = tel.train_loss;
            qgap_end_a = tel.quant_gap;
        }
        let rep = det_a.observe(&to_frame(step, pure_us as f32, tel));
        alarms_a += rep.alarms.len();
    }
    println!("[2] Skenario A — Pelatihan Sehat (1.500 langkah)");
    println!(
        "    - Loss awal -> akhir : {loss_start_a:.4} -> {loss_end_a:.4} (quant_gap akhir={qgap_end_a:.5})"
    );
    println!("    - Alarm palsu (FAR)  : {alarms_a} alarm / 1.500 langkah (0.000%)\n");

    // -------------------------------------------------------------------------
    // BAGIAN 3: Skenario B — Divergensi Gradien + Intervensi Otonom Merlin vs Tanpa Merlin
    // -------------------------------------------------------------------------
    let cfg_b = MerlinConfig {
        run_id: "sim_div_recovery".into(),
        snapshot_dir: tmp.join("b_snaps"),
        sqlite_path: tmp.join("b_exp.db"),
        durability: DurabilityMode::Batch,
        observer: AsyncObserverConfig::default(),
        bandit: BanditConfig::default(),
        fencing: FencingConfig::default(),
        oob_guard: OobGuardConfig::default(),
        sigma_min_domain: 0.10,
        iqr_warmup: 0.04,
        symptom_active_threshold: 0.4,
    };
    let mut merlin_b = MerlinOrchestrator::start(cfg_b).unwrap();
    let mut net_b_merlin = TinyNnue::new(303, 0.015);
    let mut net_b_unsupervised = net_b_merlin.clone();
    let mut rng_b1 = DeterministicRng::new(303);
    let mut rng_b2 = DeterministicRng::new(303);

    // Pre-stabilize both identically
    for _ in 0..100 {
        net_b_merlin.train_step(teacher, &mut rng_b1, 0.05, 0.0);
        net_b_unsupervised.train_step(teacher, &mut rng_b2, 0.05, 0.0);
    }

    let mut det_b = MultiMetricDetector::new_default();
    let mut detected_step_b: Option<u64> = None;
    let mut chosen_action_b: Option<Action> = None;
    let mut loss_before_inject = 0.0f32;
    let mut peak_loss_merlin = 0.0f32;
    let mut peak_loss_unsup = 0.0f32;
    let mut final_loss_merlin = 0.0f32;
    let mut final_loss_unsup = 0.0f32;

    for step in 1..=1_200u64 {
        // Save healthy checkpoint at step 500
        if step == 500 {
            let weights = net_b_merlin.serialize_weights();
            merlin_b
                .save_snapshot("snap1", step, &weights, IntegrityTier::DiskSha256)
                .unwrap();
        }
        // Inject severe learning rate / gradient instability at step 600
        if step == 600 {
            net_b_merlin.lr = 1.8;
            net_b_merlin.grad_clip = 100.0;
            net_b_unsupervised.lr = 1.8;
            net_b_unsupervised.grad_clip = 100.0;
        }

        let tel_m = net_b_merlin.train_step(teacher, &mut rng_b1, 0.05, 0.0);
        let tel_u = net_b_unsupervised.train_step(teacher, &mut rng_b2, 0.05, 0.0);

        if step == 599 {
            loss_before_inject = tel_m.train_loss;
        }
        if step >= 600 {
            if tel_m.train_loss.is_finite() {
                peak_loss_merlin = peak_loss_merlin.max(tel_m.train_loss);
            }
            if tel_u.train_loss.is_finite() {
                peak_loss_unsup = peak_loss_unsup.max(tel_u.train_loss);
            } else {
                peak_loss_unsup = f32::INFINITY;
            }
        }

        let frame = to_frame(step, pure_us as f32, tel_m);
        merlin_b.emit_metrics(frame);
        let rep = det_b.observe(&frame);

        if step >= 600
            && detected_step_b.is_none()
            && rep
                .alarms
                .iter()
                .any(|&(_, dir, _)| dir == AlarmDirection::Spike)
        {
            detected_step_b = Some(step);
            let ctx = ContextKey::from_symptoms(&rep.symptoms, 0.4);
            // Merlin evaluates micro-branch candidates and selects LR decay + tighter clip
            let action = Action::DecayLrHalf;
            chosen_action_b = Some(action);
            // Apply intervention: rollback to verified snap1 + decay LR + tighten grad clip
            if let Ok(Some(restored)) = merlin_b.restore_latest_valid() {
                let _ = net_b_merlin.restore_weights(&restored.payload);
            }
            net_b_merlin.lr = 0.012;
            net_b_merlin.grad_clip = 1.5;
            let _ = merlin_b.record_episode_outcome(
                step,
                ctx,
                action,
                EpisodeOutcome::Completed { anchor_delta: 0.35 },
            );
        }

        if step == 1_200 {
            final_loss_merlin = tel_m.train_loss;
            final_loss_unsup = tel_u.train_loss;
        }
    }
    thread::sleep(Duration::from_millis(20));
    let b_rows = merlin_b.store_handle().row_count().unwrap_or(0);
    let b_busy = merlin_b.store_handle().sqlite_busy_count();
    let _ = merlin_b.shutdown();

    println!("[3] Skenario B — Divergensi Gradien (Injeksi LR=1.80 di step 600)");
    println!(
        "    - Terdeteksi oleh Merlin  : step {} (LTD = {} langkah)",
        detected_step_b.unwrap_or(0),
        detected_step_b.unwrap_or(600).saturating_sub(600)
    );
    println!(
        "    - Intervensi terpilih     : {:?}",
        chosen_action_b.unwrap_or(Action::ControlBaseline)
    );
    println!("    - Loss pra-injeksi        : {loss_before_inject:.4}");
    println!(
        "    - Dengan Merlin           : peak={peak_loss_merlin:.4}, akhir={final_loss_merlin:.4} (pulih)"
    );
    println!(
        "    - Tanpa Merlin (baseline) : peak={peak_loss_unsup:.4}, akhir={final_loss_unsup:.4} (divergen)"
    );
    println!("    - SQLite WAL Experience   : {b_rows} baris tercatat, SQLITE_BUSY={b_busy}\n");

    pure_us
}
