//! Core unit tests for Merlin v2.4.

use std::fs;

use merlin::bandit::{
    Action, BanditConfig, ContextKey, EpisodeOutcome, MadScaleGuard, TimeDiscountedUcb,
};
use merlin::detector::{AlarmDirection, SwPhConfig, TwoSidedSwPh, TwoSidedSwPhF32};

use merlin::safety_gate::{IntegrityTier, SnapshotSafetyGate, crc32_ieee, sha256_hex};

use merlin::DeterministicRng;

#[test]
fn test_swph_cold_start_100_seeds_zero_false_alarms() {
    let cfg = SwPhConfig {
        window: 40,
        alpha: 0.01,
        threshold_h: 4.0,
        delta_scale: 0.25,
        warmup_steps: 50,
        enable_rebasing: true,
    };
    let mut false_alarms = 0usize;
    for seed in 0..100u64 {
        let mut rng = DeterministicRng::new(42 + seed * 997);
        let mut det = TwoSidedSwPh::new(cfg);
        for step in 1..=300 {
            let mut x = 1.0 + 0.08 * rng.next_normal();
            if step == 1 {
                x += if seed % 2 == 0 { 0.25 } else { -0.25 };
            }
            if det.update(x).alarm.is_some() {
                false_alarms += 1;
            }
        }
    }
    assert_eq!(
        false_alarms, 0,
        "Expected 0 FAR across 100 extreme cold-start seeds"
    );
}

#[test]
fn test_swph_detects_both_spike_and_collapse() {
    let cfg = SwPhConfig {
        window: 40,
        alpha: 0.01,
        threshold_h: 4.0,
        delta_scale: 0.25,
        warmup_steps: 50,
        enable_rebasing: true,
    };
    let mut rng = DeterministicRng::new(42);
    let mut det_spike = TwoSidedSwPh::new(cfg);
    let mut det_collapse = TwoSidedSwPh::new(cfg);
    let mut spike_ltd = None;
    let mut collapse_ltd = None;

    for step in 1..=250 {
        let noise = 0.08 * rng.next_normal();
        let x_spike = if step >= 120 {
            1.0 + 0.025 * ((step - 119) as f64) + noise
        } else {
            1.0 + noise
        };
        let x_collapse = if step >= 150 {
            (1.0 - 0.02 * ((step - 149) as f64)).max(0.0) + noise
        } else {
            1.0 + noise
        };

        let out_s = det_spike.update(x_spike);
        if step < 120 {
            assert!(
                out_s.alarm.is_none(),
                "No early alarm before spike injection"
            );
        } else if spike_ltd.is_none() && out_s.alarm == Some(AlarmDirection::Spike) {
            spike_ltd = Some(step - 120);
        }

        let out_c = det_collapse.update(x_collapse);
        if step < 150 {
            assert!(
                out_c.alarm.is_none(),
                "No early alarm before collapse injection"
            );
        } else if collapse_ltd.is_none() && out_c.alarm == Some(AlarmDirection::Collapse) {
            collapse_ltd = Some(step - 150);
        }
    }
    assert!(spike_ltd.is_some(), "Must detect upward ramp");
    assert!(collapse_ltd.is_some(), "Must detect downward collapse");
}

#[test]
fn test_swph_f32_periodic_rebasing_200k_steps() {
    let cfg_with = SwPhConfig {
        window: 40,
        alpha: 0.01,
        threshold_h: 8.0,
        delta_scale: 0.25,
        warmup_steps: 50,
        enable_rebasing: true,
    };
    let cfg_without = SwPhConfig {
        enable_rebasing: false,
        ..cfg_with
    };
    let mut rng = DeterministicRng::new(1337);
    let mut with_rb = TwoSidedSwPhF32::new(cfg_with);
    let mut without_rb = TwoSidedSwPhF32::new(cfg_without);
    let mut max_abs_with = 0.0_f32;
    let mut max_abs_without = 0.0_f32;

    for _ in 0..200_000 {
        let x = (1.0 + 0.08 * rng.next_normal()) as f32;
        let (_, _, mp1, mn1, _) = with_rb.update(x);
        let (_, _, mp2, mn2, _) = without_rb.update(x);
        max_abs_with = max_abs_with.max(mp1.abs()).max(mn1.abs());
        max_abs_without = max_abs_without.max(mp2.abs()).max(mn2.abs());
    }
    assert!(
        max_abs_with < 10.0,
        "Re-based |M| must stay near 0, got {max_abs_with}"
    );
    assert!(
        max_abs_without > 500.0,
        "Un-rebased |M| should drift large, got {max_abs_without}"
    );
}

#[test]
fn test_bandit_beta_calibration_and_mad_guard() {
    let bad_cfg = BanditConfig {
        beta: 0.50,
        allow_uncalibrated_beta: false,
        ..BanditConfig::default()
    };
    assert!(
        TimeDiscountedUcb::new(bad_cfg, Action::ALL.to_vec()).is_err(),
        "beta=0.50 must be rejected when calibration lock is active"
    );

    let good_cfg = BanditConfig {
        beta: 0.30,
        ..BanditConfig::default()
    };
    let mut bandit = TimeDiscountedUcb::new(good_cfg, Action::ALL.to_vec()).unwrap();

    // Flat warm-up edge case (IQR_warmup = 0): sigma_min_domain must prevent tanh saturation!
    let mut mad = MadScaleGuard::new(0.10, 0.0, 20);
    let r = mad.scale_reward(0.01);
    assert!(
        r < 0.2,
        "With sigma_min_domain=0.10, tanh(0.01/sigma_t) must NOT saturate to 1.0, got {r}"
    );

    // Host stall must ignore episode
    let ctx = ContextKey {
        primary: 1,
        active_mask: 0b0010,
    };
    assert_eq!(
        bandit.update_from_episode(
            ctx,
            Action::DecayLrHalf,
            EpisodeOutcome::HostStallIgnored,
            &mut mad,
            100
        ),
        None
    );
}

#[test]
fn test_crc32_sha256_and_1byte_corruption_fallback() {
    assert_eq!(crc32_ieee(b"123456789"), 0xCBF4_3926);
    assert_eq!(
        sha256_hex(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );

    let dir = std::env::temp_dir().join(format!("merlin_test_snap_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let mut gate = SnapshotSafetyGate::new(&dir, 4).unwrap();
    let data1 = vec![0xABu8; 4096];
    let data2 = vec![0xCDu8; 4096];
    gate.save_snapshot("snap1", 100, 1, &data1, IntegrityTier::DiskSha256)
        .unwrap();
    let rec2 = gate
        .save_snapshot("snap2", 200, 1, &data2, IntegrityTier::DiskSha256)
        .unwrap();

    // Flip 1 byte in snap2
    let mut corrupted = fs::read(&rec2.path).unwrap();
    corrupted[1024] ^= 0x01;
    fs::write(&rec2.path, corrupted).unwrap();

    let restored = gate.load_latest_valid().unwrap().unwrap();
    assert!(restored.fell_back_from_corrupt);
    assert_eq!(restored.slot_name, "snap1");
    assert_eq!(restored.payload, data1);
    let _ = fs::remove_dir_all(&dir);
}
