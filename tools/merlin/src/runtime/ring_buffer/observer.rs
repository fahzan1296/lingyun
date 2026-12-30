use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use super::jsonl::RotatingJsonlWriter;
use super::spsc::SpscRingBuffer;
use crate::detector::{MultiMetricDetector, MultiMetricReport};
use crate::metrics::MetricFrame;

#[derive(Debug, Clone, Default)]
pub struct ObserverStats {
    pub frames_processed: u64,
    pub frames_dropped: u64,
    pub alarms_triggered: u64,
    pub alarms_suppressed_by_cooldown: u64,
    pub snapshot_ticks: u64,
}

/// Configuration for the asynchronous batched observer sidecar.
#[derive(Debug, Clone)]
pub struct AsyncObserverConfig {
    pub ring_capacity: usize,
    pub batch_size: usize,
    pub poll_interval: Duration,
    /// Time-based snapshot schedule (e.g., 30-60 seconds per Section 7.2, never per-N steps).
    pub snapshot_interval: Duration,
    /// Minimum steps between emitted alarm callbacks to prevent alarm storms (0 disables cooldown).
    pub alarm_cooldown_steps: u64,
    /// Optional JSONL log file written asynchronously in batches (None disables JSONL logging).
    pub jsonl_path: Option<PathBuf>,
    /// Maximum size in bytes of the active JSONL file before rotating (default: 50 MiB).
    pub jsonl_max_bytes: u64,
    /// Maximum number of rotated backup JSONL files retained (default: 3 => 200 MiB hard cap).
    pub jsonl_max_backups: usize,
    /// Subsampling stride for JSONL output (1 = log every frame, 10 = log every 10th frame).
    pub jsonl_sample_every: u64,
    /// When true, daemon logs proposed interventions to SQLite WAL but replies BarrierAck (no rollback).
    pub shadow_mode: bool,
    /// Optional global override for SW-PH threshold_h across all 7 metric detectors.
    pub threshold_h_override: Option<f64>,
}

impl Default for AsyncObserverConfig {
    fn default() -> Self {
        Self {
            ring_capacity: 4096,
            batch_size: 128,
            poll_interval: Duration::from_micros(500),
            snapshot_interval: Duration::from_secs(30),
            alarm_cooldown_steps: 25,
            jsonl_path: None,
            jsonl_max_bytes: 50 * 1024 * 1024,
            jsonl_max_backups: 3,
            jsonl_sample_every: 1,
            shadow_mode: false,
            threshold_h_override: None,
        }
    }
}

/// Background batched observer that consumes `MetricFrame`s off the training hot path.
pub struct AsyncBatchedObserver {
    ring: Arc<SpscRingBuffer<MetricFrame>>,
    stop: Arc<AtomicBool>,
    last_processed_step: Arc<AtomicU64>,
    handle: Option<JoinHandle<ObserverStats>>,
}

impl AsyncBatchedObserver {
    pub fn spawn<F>(
        cfg: AsyncObserverConfig,
        mut detector: MultiMetricDetector,
        mut on_alarm: F,
    ) -> std::io::Result<Self>
    where
        F: FnMut(&MultiMetricReport) + Send + 'static,
    {
        let ring = Arc::new(SpscRingBuffer::with_capacity_pow2(cfg.ring_capacity));
        let stop = Arc::new(AtomicBool::new(false));
        let last_processed_step = Arc::new(AtomicU64::new(0));

        let mut writer = match cfg.jsonl_path {
            Some(path) => Some(RotatingJsonlWriter::open(
                path,
                cfg.jsonl_max_bytes,
                cfg.jsonl_max_backups,
            )?),
            None => None,
        };
        let sample_every = cfg.jsonl_sample_every.max(1);

        let ring_bg = Arc::clone(&ring);
        let stop_bg = Arc::clone(&stop);
        let step_bg = Arc::clone(&last_processed_step);

        let handle = thread::Builder::new()
            .name("merlin-async-observer".into())
            .spawn(move || {
                let mut stats = ObserverStats::default();
                let mut batch = Vec::with_capacity(cfg.batch_size);
                let mut json_buf = String::with_capacity(16 * 1024);
                let mut last_snapshot = Instant::now();
                let mut last_alarm_step: Option<u64> = None;

                loop {
                    batch.clear();
                    let count = ring_bg.drain_batch(&mut batch, cfg.batch_size);

                    if count > 0 {
                        json_buf.clear();
                        for frame in &batch {
                            let report = detector.observe(frame);
                            stats.frames_processed += 1;
                            if !report.alarms.is_empty() {
                                let in_cooldown = last_alarm_step.is_some_and(|prev| {
                                    cfg.alarm_cooldown_steps > 0
                                        && report.step.saturating_sub(prev)
                                            < cfg.alarm_cooldown_steps
                                });
                                if in_cooldown {
                                    stats.alarms_suppressed_by_cooldown += 1;
                                } else {
                                    stats.alarms_triggered += 1;
                                    last_alarm_step = Some(report.step);
                                    on_alarm(&report);
                                }
                            }
                            step_bg.fetch_max(frame.step, Ordering::Release);
                            if writer.is_some() && (stats.frames_processed % sample_every == 0) {
                                frame.write_jsonl(&mut json_buf);
                            }
                        }
                        if let Some(w) = writer.as_mut() {
                            w.write_batch(json_buf.as_bytes());
                        }
                    } else {
                        if stop_bg.load(Ordering::Acquire) && ring_bg.is_empty() {
                            break;
                        }
                        thread::sleep(cfg.poll_interval);
                    }

                    if last_snapshot.elapsed() >= cfg.snapshot_interval {
                        stats.snapshot_ticks += 1;
                        last_snapshot = Instant::now();
                        if let Some(w) = writer.as_mut() {
                            w.flush();
                        }
                    }
                }

                if let Some(w) = writer.as_mut() {
                    w.flush();
                }
                stats.frames_dropped = ring_bg.dropped_count();
                stats
            })?;

        Ok(Self {
            ring,
            stop,
            last_processed_step,
            handle: Some(handle),
        })
    }

    /// Returns a lock-free atomic handle tracking the latest step drained by the observer.
    pub fn last_processed_step_handle(&self) -> Arc<AtomicU64> {
        Arc::clone(&self.last_processed_step)
    }

    /// Hot-path push: completely non-blocking and lock-free.
    #[inline]
    pub fn push_nonblocking(&self, frame: MetricFrame) -> bool {
        self.ring.try_push(frame)
    }

    /// Signals the background consumer to drain remaining frames and stop cleanly.
    pub fn shutdown(mut self) -> ObserverStats {
        self.stop.store(true, Ordering::Release);
        if let Some(h) = self.handle.take() {
            h.join().unwrap_or_default()
        } else {
            ObserverStats::default()
        }
    }
}

impl Drop for AsyncBatchedObserver {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}
