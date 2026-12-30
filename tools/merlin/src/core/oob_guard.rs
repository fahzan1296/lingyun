//! Out-of-Band System Guard (Section 3, Page 4).
//!
//! Monitors physical resource health independently of training symptom queues:
//! - Memory (RSS): Warning at >= 80% of container/cgroup limit or OOM projection < 15 min;
//!   Critical at >= 90% -> triggers `safe_pause()` + emergency snapshot -> locks `HALTED_OOB`.
//! - Step Latency (`step_ms`): Warning at > 2x median baseline; Critical at > 5x baseline
//!   for `K_sys` consecutive readings or heartbeat timeout > `T_hb`.
//! - Recovery Policy: Locked in `HALTED_OOB` with NO auto-resume until memory drops < 60%
//!   AND explicit operator / external supervisor confirmation is received.

use std::fs;
use std::time::Duration;

use crate::error::{MerlinError, MerlinResult};

/// Configuration thresholds for the Out-of-Band System Guard.
#[derive(Debug, Clone, Copy)]
pub struct OobGuardConfig {
    pub mem_warn_ratio: f64,
    pub mem_crit_ratio: f64,
    pub mem_resume_ratio: f64,
    pub oom_projection_warn_secs: f64,
    pub latency_warn_mult: f64,
    pub latency_crit_mult: f64,
    pub k_sys_consecutive: u32,
    pub heartbeat_timeout: Duration,
}

impl Default for OobGuardConfig {
    fn default() -> Self {
        Self {
            mem_warn_ratio: 0.80,
            mem_crit_ratio: 0.90,
            mem_resume_ratio: 0.60,
            oom_projection_warn_secs: 15.0 * 60.0,
            latency_warn_mult: 2.0,
            latency_crit_mult: 5.0,
            k_sys_consecutive: 3,
            heartbeat_timeout: Duration::from_secs(10),
        }
    }
}

/// Snapshot of physical host/container telemetry sampled out-of-band.
#[derive(Debug, Clone, Copy)]
pub struct SystemTelemetry {
    pub rss_bytes: u64,
    pub mem_limit_bytes: u64,
    /// Estimated RSS growth rate in bytes/sec (for OOM < 15 min projection).
    pub rss_growth_bytes_per_sec: f64,
    pub step_ms: f64,
    pub baseline_median_step_ms: f64,
    pub since_last_heartbeat: Duration,
}

impl SystemTelemetry {
    #[inline]
    pub fn mem_ratio(&self) -> f64 {
        if self.mem_limit_bytes == 0 {
            0.0
        } else {
            self.rss_bytes as f64 / self.mem_limit_bytes as f64
        }
    }

    /// Projects seconds remaining until `rss_bytes` hits `mem_limit_bytes`.
    pub fn projected_oom_secs(&self) -> Option<f64> {
        if self.rss_growth_bytes_per_sec <= 0.0 || self.rss_bytes >= self.mem_limit_bytes {
            return None;
        }
        let remaining = (self.mem_limit_bytes - self.rss_bytes) as f64;
        Some(remaining / self.rss_growth_bytes_per_sec)
    }

    /// Reads current process RSS from `/proc/self/statm` and memory limit from cgroup/meminfo on Linux.
    pub fn sample_linux_process(
        step_ms: f64,
        baseline_median_step_ms: f64,
        since_last_heartbeat: Duration,
        rss_growth_bytes_per_sec: f64,
    ) -> Self {
        let rss_bytes = read_proc_rss_bytes().unwrap_or(0);
        let mem_limit_bytes = read_memory_limit_bytes().unwrap_or(u64::MAX);
        Self {
            rss_bytes,
            mem_limit_bytes,
            rss_growth_bytes_per_sec,
            step_ms,
            baseline_median_step_ms,
            since_last_heartbeat,
        }
    }
}

/// Operating state of the Out-of-Band System Guard.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OobState {
    Healthy,
    Warning,
    HaltedOob,
}

/// Action decision returned by `OutOfBandGuard::evaluate`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OobDecision {
    Nominal,
    Warning(String),
    TriggerSafePause { reason: String },
    RemainHaltedOob { reason: String },
}

/// Out-of-Band System Guard enforcing non-auto-resuming `HALTED_OOB` safety.
#[derive(Debug, Clone)]
pub struct OutOfBandGuard {
    cfg: OobGuardConfig,
    state: OobState,
    consecutive_crit_latency: u32,
    last_mem_ratio: f64,
}

impl OutOfBandGuard {
    pub fn new(cfg: OobGuardConfig) -> Self {
        Self {
            cfg,
            state: OobState::Healthy,
            consecutive_crit_latency: 0,
            last_mem_ratio: 0.0,
        }
    }

    #[inline]
    pub fn state(&self) -> OobState {
        self.state
    }

    /// Evaluates one out-of-band telemetry sample.
    pub fn evaluate(&mut self, tel: &SystemTelemetry) -> OobDecision {
        let mem_ratio = tel.mem_ratio();
        self.last_mem_ratio = mem_ratio;

        if self.state == OobState::HaltedOob {
            return OobDecision::RemainHaltedOob {
                reason: format!(
                    "HALTED_OOB locked (mem={:.1}%, requires <{:.0}% + operator confirmation)",
                    mem_ratio * 100.0,
                    self.cfg.mem_resume_ratio * 100.0
                ),
            };
        }

        if mem_ratio >= self.cfg.mem_crit_ratio {
            self.state = OobState::HaltedOob;
            return OobDecision::TriggerSafePause {
                reason: format!(
                    "RSS critical {:.1}% >= {:.0}% limit; triggering safe_pause() + emergency snapshot",
                    mem_ratio * 100.0,
                    self.cfg.mem_crit_ratio * 100.0
                ),
            };
        }

        if tel.since_last_heartbeat > self.cfg.heartbeat_timeout {
            self.state = OobState::HaltedOob;
            return OobDecision::TriggerSafePause {
                reason: format!(
                    "Heartbeat timeout {:?} > {:?}",
                    tel.since_last_heartbeat, self.cfg.heartbeat_timeout
                ),
            };
        }

        let base = tel.baseline_median_step_ms.max(1e-6);
        if tel.step_ms > self.cfg.latency_crit_mult * base {
            self.consecutive_crit_latency += 1;
            if self.consecutive_crit_latency >= self.cfg.k_sys_consecutive {
                self.state = OobState::HaltedOob;
                return OobDecision::TriggerSafePause {
                    reason: format!(
                        "Step latency {:.2}ms > {:.1}x baseline ({:.2}ms) for {} consecutive ticks",
                        tel.step_ms,
                        self.cfg.latency_crit_mult,
                        base,
                        self.consecutive_crit_latency
                    ),
                };
            }
        } else {
            self.consecutive_crit_latency = 0;
        }

        if mem_ratio >= self.cfg.mem_warn_ratio {
            self.state = OobState::Warning;
            return OobDecision::Warning(format!(
                "RSS warning {:.1}% >= {:.0}%",
                mem_ratio * 100.0,
                self.cfg.mem_warn_ratio * 100.0
            ));
        }

        if let Some(oom_secs) = tel.projected_oom_secs()
            && oom_secs < self.cfg.oom_projection_warn_secs
        {
            self.state = OobState::Warning;
            return OobDecision::Warning(format!(
                "Projected OOM in {:.1} min (< 15 min threshold)",
                oom_secs / 60.0
            ));
        }

        if tel.step_ms > self.cfg.latency_warn_mult * base {
            self.state = OobState::Warning;
            return OobDecision::Warning(format!(
                "Step latency warning {:.2}ms > {:.1}x baseline ({:.2}ms)",
                tel.step_ms, self.cfg.latency_warn_mult, base
            ));
        }

        self.state = OobState::Healthy;
        OobDecision::Nominal
    }

    /// Explicit operator/supervisor recovery from `HALTED_OOB`.
    /// Succeeds ONLY when `current_mem_ratio < 0.60` AND `operator_confirmed == true`.
    pub fn try_operator_resume(
        &mut self,
        current_mem_ratio: f64,
        operator_confirmed: bool,
    ) -> MerlinResult<()> {
        if self.state != OobState::HaltedOob {
            return Ok(());
        }
        if !operator_confirmed {
            return Err(MerlinError::OobRecoveryDenied(
                "explicit operator/supervisor confirmation required".into(),
            ));
        }
        if current_mem_ratio >= self.cfg.mem_resume_ratio {
            return Err(MerlinError::OobRecoveryDenied(format!(
                "memory {:.1}% is not below {:.0}% safe threshold",
                current_mem_ratio * 100.0,
                self.cfg.mem_resume_ratio * 100.0
            )));
        }
        self.state = OobState::Healthy;
        self.consecutive_crit_latency = 0;
        Ok(())
    }
}

fn read_proc_rss_bytes() -> Option<u64> {
    let statm = fs::read_to_string("/proc/self/statm").ok()?;
    let rss_pages: u64 = statm.split_whitespace().nth(1)?.parse().ok()?;
    Some(rss_pages * 4096)
}

fn read_memory_limit_bytes() -> Option<u64> {
    if let Ok(raw) = fs::read_to_string("/sys/fs/cgroup/memory.max") {
        let trimmed = raw.trim();
        if trimmed != "max"
            && let Ok(val) = trimmed.parse::<u64>()
        {
            return Some(val);
        }
    }
    let meminfo = fs::read_to_string("/proc/meminfo").ok()?;
    for line in meminfo.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
            return Some(kb * 1024);
        }
    }
    None
}
