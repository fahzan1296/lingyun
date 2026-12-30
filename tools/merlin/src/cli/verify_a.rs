use merlin::DeterministicRng;
use merlin::MERLIN_SPEC_VERSION;
use merlin::detector::{AlarmDirection, SwPhConfig, TwoSidedSwPh};

pub(crate) fn run_verify_part_a() {
    println!("=========================================================================");
    println!(
        "  MERLIN v{MERLIN_SPEC_VERSION} — Rangkaian Verifikasi Penuh Rollout 100% (Rust 2024)"
    );
    println!("=========================================================================\n");

    let cfg = SwPhConfig {
        window: 40,
        alpha: 0.01,
        threshold_h: 4.0,
        delta_scale: 0.25,
        warmup_steps: 50,
        enable_rebasing: true,
    };
    println!("[Config] {}\n", cfg.log_signature());

    // 1. Cold-start ekstrem (100 seed x 300 step, lonjakan +/-0.25 di step 1)
    let mut cold_false_alarms = 0usize;
    for seed in 0..100u64 {
        let mut rng = DeterministicRng::new(42 + seed * 7919);
        let mut det = TwoSidedSwPh::new(cfg);
        for step in 1..=300 {
            let mut x = 1.0 + 0.08 * rng.next_normal();
            if step == 1 {
                x += if seed % 2 == 0 { 0.25 } else { -0.25 };
            }
            if det.update(x).alarm.is_some() {
                cold_false_alarms += 1;
            }
        }
    }
    println!(
        "[1] Cold-start ekstrem (100 seed x 300 step): {} alarm palsu / 30.000 step (FAR = {:.3}%) -> {}",
        cold_false_alarms,
        (cold_false_alarms as f64 / 30_000.0) * 100.0,
        if cold_false_alarms == 0 {
            "LOLOS"
        } else {
            "GAGAL"
        }
    );

    // 2. Rollout 100% (50 job): 30 sehat, 8 divergensi (step 120), 7 collapse (step 150), 5 plateau+spike (step 180)
    let mut healthy_false_alarms = 0usize;
    for job in 0..30u64 {
        let mut rng = DeterministicRng::new(1000 + job * 31);
        let mut det = TwoSidedSwPh::new(cfg);
        for _ in 1..=300 {
            let x = 1.0 + 0.08 * rng.next_normal();
            if det.update(x).alarm.is_some() {
                healthy_false_alarms += 1;
            }
        }
    }
    println!(
        "[2] Job sehat (30 job x 300 step)          : {} alarm palsu / 9.000 step (FAR = {:.3}%) -> {}",
        healthy_false_alarms,
        (healthy_false_alarms as f64 / 9_000.0) * 100.0,
        if healthy_false_alarms == 0 {
            "LOLOS"
        } else {
            "GAGAL"
        }
    );

    let mut early_alarms = 0usize;
    let mut div_ltds = Vec::new();
    let mut col_ltds = Vec::new();
    let mut plat_ltds = Vec::new();
    let mut steps_saved = 0usize;

    // 8 divergence jobs (injection step 120)
    for job in 0..8u64 {
        let mut rng = DeterministicRng::new(2000 + job * 53);
        let mut det = TwoSidedSwPh::new(cfg);
        let mut detected = None;
        for step in 1..=300 {
            let noise = 0.08 * rng.next_normal();
            let x = if step >= 120 {
                1.0 + 0.025 * ((step - 119) as f64) + noise
            } else {
                1.0 + noise
            };
            let out = det.update(x);
            if step < 120 && out.alarm.is_some() {
                early_alarms += 1;
            } else if step >= 120 && detected.is_none() && out.alarm == Some(AlarmDirection::Spike)
            {
                detected = Some(step - 120);
                steps_saved += 300 - step;
                break;
            }
        }
        if let Some(ltd) = detected {
            div_ltds.push(ltd);
        }
    }

    // 7 collapse jobs (injection step 150)
    for job in 0..7u64 {
        let mut rng = DeterministicRng::new(3000 + job * 67);
        let mut det = TwoSidedSwPh::new(cfg);
        let mut detected = None;
        for step in 1..=300 {
            let noise = 0.08 * rng.next_normal();
            let x = if step >= 150 {
                (1.0 - 0.02 * ((step - 149) as f64)).max(0.0) + noise
            } else {
                1.0 + noise
            };
            let out = det.update(x);
            if step < 150 && out.alarm.is_some() {
                early_alarms += 1;
            } else if step >= 150
                && detected.is_none()
                && out.alarm == Some(AlarmDirection::Collapse)
            {
                detected = Some(step - 150);
                steps_saved += 300 - step;
                break;
            }
        }
        if let Some(ltd) = detected {
            col_ltds.push(ltd);
        }
    }

    // 5 plateau + spike jobs (injection step 180)
    for job in 0..5u64 {
        let mut rng = DeterministicRng::new(4000 + job * 89);
        let mut det = TwoSidedSwPh::new(cfg);
        let mut detected = None;
        for step in 1..=300 {
            let noise = 0.08 * rng.next_normal();
            let x = if step >= 180 {
                1.0 + 0.06 * ((step - 179) as f64) + noise
            } else {
                1.0 + noise
            };
            let out = det.update(x);
            if step < 180 && out.alarm.is_some() {
                early_alarms += 1;
            } else if step >= 180 && detected.is_none() && out.alarm == Some(AlarmDirection::Spike)
            {
                detected = Some(step - 180);
                steps_saved += 300 - step;
                break;
            }
        }
        if let Some(ltd) = detected {
            plat_ltds.push(ltd);
        }
    }

    let stats_str = |v: &[usize]| -> String {
        if v.is_empty() {
            return "n/a".into();
        }
        let sum: usize = v.iter().sum();
        let avg = sum as f64 / v.len() as f64;
        let min = *v.iter().min().unwrap();
        let max = *v.iter().max().unwrap();
        format!("rata-rata LTD {avg:.1} step (min {min}, maks {max})")
    };

    println!(
        "[3] Alarm dini pada job anomali            : {} alarm sebelum injeksi -> {}",
        early_alarms,
        if early_alarms == 0 { "LOLOS" } else { "GAGAL" }
    );
    println!(
        "[4] Divergensi (8 job, injeksi step 120)   : {}/8 terdeteksi; {} -> {}",
        div_ltds.len(),
        stats_str(&div_ltds),
        if div_ltds.len() == 8 {
            "LOLOS"
        } else {
            "GAGAL"
        }
    );
    println!(
        "[5] Collapse (7 job, injeksi step 150)     : {}/7 terdeteksi; {} -> {}",
        col_ltds.len(),
        stats_str(&col_ltds),
        if col_ltds.len() == 7 {
            "LOLOS"
        } else {
            "GAGAL"
        }
    );
    println!(
        "[6] Plateau + Spike (5 job, step 180)      : {}/5 terdeteksi; {} -> {}",
        plat_ltds.len(),
        stats_str(&plat_ltds),
        if plat_ltds.len() == 5 {
            "LOLOS"
        } else {
            "GAGAL"
        }
    );
    println!("[7] Total langkah anomali dihemat          : {steps_saved} step");
}
