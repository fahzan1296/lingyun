use merlin::DeterministicRng;
use merlin::MERLIN_SPEC_VERSION;
use merlin::bandit::ContextKey;
use merlin::bandit::{BanditConfig, EpisodeOutcome, run_beta_sensitivity_sweep};
use merlin::daemon::MerlinDaemon;
use merlin::fencing::FencingConfig;
use merlin::metrics::{MetricFrame, MetricKind};
use merlin::oob_guard::OobGuardConfig;
use merlin::orchestrator::{MerlinConfig, MerlinOrchestrator};
use merlin::ring_buffer::AsyncObserverConfig;
use merlin::safety_gate::IntegrityTier;
use merlin::store::DurabilityMode;
use std::fs;
use std::time::Duration;
use std::{env, thread};

pub(crate) fn run_tinynnue_demo() {
    println!(
        "Menjalankan demo sidecar Merlin v{MERLIN_SPEC_VERSION} pada pelatihan TinyNNUE simulasi..."
    );
    let tmp = env::temp_dir().join(format!("merlin_demo_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    let cfg = MerlinConfig {
        run_id: "tinynnue_demo".into(),
        snapshot_dir: tmp.join("snapshots"),
        sqlite_path: tmp.join("experience.db"),
        durability: DurabilityMode::Batch,
        observer: AsyncObserverConfig {
            jsonl_path: Some(tmp.join("telemetry.jsonl")),
            ..AsyncObserverConfig::default()
        },
        bandit: BanditConfig::default(),
        fencing: FencingConfig::default(),
        oob_guard: OobGuardConfig::default(),
        sigma_min_domain: 0.10,
        iqr_warmup: 0.0,
        symptom_active_threshold: 0.4,
    };

    let mut merlin = MerlinOrchestrator::start(cfg).expect("gagal memulai MerlinOrchestrator");
    merlin
        .save_snapshot("snap1", 50, b"tinynnue-weights-v1", IntegrityTier::RamCrc32)
        .unwrap();

    let mut rng = DeterministicRng::new(2026);
    for step in 1..=220u64 {
        let mut frame = MetricFrame {
            step,
            timestamp_us: step * 11,
            step_latency_us: 10.98,
            values: [0.0; MetricKind::COUNT],
        };
        let noise = (0.04 * rng.next_normal()) as f32;
        frame.set(MetricKind::GradNorm, 1.0 + noise);
        frame.set(MetricKind::ClipHitRate, 0.05 + (noise * 0.1).abs());
        // Inject divergence on train_loss starting at step 140
        let loss = if step >= 140 {
            0.5 + 0.03 * ((step - 139) as f32) + noise
        } else {
            0.5 + noise
        };
        frame.set(MetricKind::TrainLoss, loss);
        frame.set(MetricKind::ValLoss, 0.52 + noise);
        frame.set(MetricKind::DeadReluPct, 0.02);
        frame.set(MetricKind::SatInt8Pct, 0.01);
        frame.set(MetricKind::QuantGap, 0.005);
        merlin.emit_metrics(frame);
    }

    // Give background observer a moment to drain
    thread::sleep(Duration::from_millis(30));
    let plans = merlin.drain_recent_plans();
    if let Some(first) = plans.first() {
        println!(
            "Anomali awal terdeteksi pada step {} -> rekomendasi aksi D-UCB: {:?}",
            first.step, first.recommended_action
        );
        let reward = merlin.record_episode_outcome(
            first.step + 20,
            ContextKey {
                primary: first.context.primary,
                active_mask: first.context.active_mask,
            },
            first.recommended_action,
            EpisodeOutcome::Completed { anchor_delta: 0.18 },
        );
        println!(
            "Outcome Micro-Branching tercatat di SQLite WAL (reward terskala: {:?})",
            reward
        );
    }

    let stats = merlin.shutdown();
    println!(
        "Ringkasan observer asinkron: {} frame diproses, {} dropped, {} alarm terdeteksi.",
        stats.frames_processed, stats.frames_dropped, stats.alarms_triggered
    );
    let _ = fs::remove_dir_all(&tmp);
}

pub(crate) fn run_beta_sweep_cli() {
    println!("=========================================================================");
    println!(
        "  MERLIN v{MERLIN_SPEC_VERSION} — Sweep Sensitivitas Koefisien Eksplorasi Beta (Bagian 7.1)"
    );
    println!("  30 run, pergeseran rezim episode 300/600, D-UCB (gamma=0.97) vs UCB1");
    println!("=========================================================================\n");
    let betas = [0.15, 0.25, 0.35, 0.40, 0.50, 0.70, 1.00];
    let pts = run_beta_sensitivity_sweep(&betas, 30);
    println!(
        "{:>6} | {:>14} | {:>14} | {:>10} | Status",
        "beta", "D-UCB Regret", "UCB1 Regret", "Delta %"
    );
    println!("-------+----------------+----------------+------------+-------------------------");
    for p in pts {
        let status = if (0.20..=0.35).contains(&p.beta) {
            "TERKALIBRASI [0.20,0.35]"
        } else if p.delta_pct < 0.0 {
            "Unggul (di luar kunci)"
        } else {
            "RISIKO (kalah dari UCB1)"
        };
        println!(
            "{:>6.2} | {:>14.2} | {:>14.2} | {:>+9.1}% | {}",
            p.beta, p.ducb_regret_mean, p.ucb1_regret_mean, p.delta_pct, status
        );
    }
}

pub(crate) fn run_uds_daemon_cli(args: &[String]) {
    let mut positional: Vec<String> = Vec::new();
    let mut shadow_mode = false;
    let mut threshold_h_override: Option<f64> = None;
    let mut alarm_cooldown_steps: u64 = 25;
    let mut poll_us: u64 = 200;
    let mut no_jsonl = false;
    let mut jsonl_max_mb: u64 = 50;
    let mut jsonl_backups: usize = 3;
    let mut jsonl_every: u64 = 1;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--shadow" => shadow_mode = true,
            "--threshold-h" => {
                if let Some(v) = args.get(i + 1).and_then(|s| s.parse::<f64>().ok()) {
                    threshold_h_override = Some(v);
                    i += 1;
                }
            }
            "--cooldown" => {
                if let Some(v) = args.get(i + 1).and_then(|s| s.parse::<u64>().ok()) {
                    alarm_cooldown_steps = v;
                    i += 1;
                }
            }
            "--poll-us" => {
                if let Some(v) = args.get(i + 1).and_then(|s| s.parse::<u64>().ok()) {
                    poll_us = v.max(50);
                    i += 1;
                }
            }
            "--no-jsonl" => no_jsonl = true,
            "--jsonl-max-mb" => {
                if let Some(v) = args.get(i + 1).and_then(|s| s.parse::<u64>().ok()) {
                    jsonl_max_mb = v.max(1);
                    i += 1;
                }
            }
            "--jsonl-backups" => {
                if let Some(v) = args.get(i + 1).and_then(|s| s.parse::<usize>().ok()) {
                    jsonl_backups = v;
                    i += 1;
                }
            }
            "--jsonl-every" => {
                if let Some(v) = args.get(i + 1).and_then(|s| s.parse::<u64>().ok()) {
                    jsonl_every = v.max(1);
                    i += 1;
                }
            }
            other => positional.push(other.to_string()),
        }
        i += 1;
    }

    let sock_path = positional
        .first()
        .cloned()
        .unwrap_or_else(|| "/tmp/merlin.sock".to_string());
    let data_dir = positional
        .get(1)
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| env::temp_dir().join("merlin_daemon_data"));
    let _ = fs::create_dir_all(&data_dir);

    let cfg = MerlinConfig {
        run_id: "merlin_uds_live".into(),
        snapshot_dir: data_dir.join("snapshots"),
        sqlite_path: data_dir.join("experience.db"),
        durability: DurabilityMode::Batch,
        observer: AsyncObserverConfig {
            ring_capacity: 8192,
            batch_size: 128,
            poll_interval: Duration::from_micros(poll_us),
            alarm_cooldown_steps,
            jsonl_path: if no_jsonl {
                None
            } else {
                Some(data_dir.join("telemetry.jsonl"))
            },
            jsonl_max_bytes: jsonl_max_mb * 1024 * 1024,
            jsonl_max_backups: jsonl_backups,
            jsonl_sample_every: jsonl_every,
            shadow_mode,
            threshold_h_override,
            ..AsyncObserverConfig::default()
        },
        bandit: BanditConfig::default(),
        fencing: FencingConfig::default(),
        oob_guard: OobGuardConfig::default(),
        sigma_min_domain: 0.10,
        iqr_warmup: 0.05,
        symptom_active_threshold: 0.4,
    };

    let daemon = MerlinDaemon::start(&sock_path, cfg).unwrap_or_else(|e| {
        eprintln!("Gagal memulai Merlin UDS daemon: {e}");
        std::process::exit(1);
    });
    println!(
        "[Merlin UDS Daemon v{MERLIN_SPEC_VERSION}] Mendengarkan pada {sock_path} (data: {})",
        data_dir.display()
    );

    // Block until socket is cleaned up via SafeHalt from trainer or external stop
    while std::path::Path::new(&sock_path).exists() {
        thread::sleep(Duration::from_millis(25));
    }
    let stats = daemon.shutdown();
    println!(
        "[Merlin UDS Daemon] Selesai bersih: conn={}, telemetry={}, processed={}, dropped={}, ack={}, restore={}, abort={}, sqlite_rows={}, sqlite_busy={}",
        stats.connections_handled,
        stats.telemetry_received,
        stats.observer_frames_processed,
        stats.observer_frames_dropped,
        stats.barriers_acked,
        stats.restore_commands_sent,
        stats.barrier_aborts_received,
        stats.sqlite_rows_written,
        stats.sqlite_busy_count
    );
}
