use std::fs;
use std::io::ErrorKind;
use std::os::unix::net::UnixListener;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use crate::error::MerlinResult;
use crate::orchestrator::{MerlinConfig, MerlinOrchestrator};

#[derive(Debug, Clone, Default)]
pub struct DaemonStats {
    pub connections_handled: u64,
    pub telemetry_received: u64,
    pub barriers_acked: u64,
    pub restore_commands_sent: u64,
    pub barrier_aborts_received: u64,
    pub safe_halts_triggered: u64,
    pub malformed_or_truncated_disconnects: u64,
    pub observer_frames_processed: u64,
    pub observer_frames_dropped: u64,
    pub sqlite_rows_written: u64,
    pub sqlite_busy_count: u64,
}

#[derive(Default)]
pub(super) struct AtomicStats {
    connections_handled: AtomicU64,
    pub(super) telemetry_received: AtomicU64,
    pub(super) barriers_acked: AtomicU64,
    pub(super) restore_commands_sent: AtomicU64,
    pub(super) barrier_aborts_received: AtomicU64,
    pub(super) safe_halts_triggered: AtomicU64,
    pub(super) malformed_or_truncated_disconnects: AtomicU64,
    pub(super) last_snapshot_step: AtomicU64,
}

/// Handle to a running Unix Domain Socket `MerlinDaemon`.
pub struct MerlinDaemon {
    socket_path: PathBuf,
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<DaemonStats>>,
}

impl MerlinDaemon {
    /// Binds a Unix Domain Socket at `socket_path` and spawns the Merlin sidecar accept loop.
    /// Removes any stale socket file left behind by a prior crashed (`SIGKILL`) daemon.
    pub fn start(socket_path: impl AsRef<Path>, cfg: MerlinConfig) -> MerlinResult<Self> {
        let socket_path = socket_path.as_ref().to_path_buf();
        if socket_path.exists() {
            let _ = fs::remove_file(&socket_path);
        }
        if let Some(parent) = socket_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }

        let listener = UnixListener::bind(&socket_path)?;
        listener.set_nonblocking(true)?;

        let orch_inner = MerlinOrchestrator::start(cfg)?;
        let observer_step = orch_inner
            .last_processed_step_handle()
            .unwrap_or_else(|| Arc::new(AtomicU64::new(0)));
        let orch = Arc::new(Mutex::new(orch_inner));
        let stop = Arc::new(AtomicBool::new(false));
        let stats = Arc::new(AtomicStats::default());

        let stop_bg = Arc::clone(&stop);
        let sock_bg = socket_path.clone();

        let handle = thread::Builder::new()
            .name("merlin-uds-accept".into())
            .spawn(move || {
                let mut conn_handles: Vec<JoinHandle<()>> = Vec::new();

                while !stop_bg.load(Ordering::Acquire) {
                    // Reap finished connection threads periodically
                    conn_handles.retain(|h| !h.is_finished());

                    match listener.accept() {
                        Ok((stream, _addr)) => {
                            stats.connections_handled.fetch_add(1, Ordering::Relaxed);
                            let orch_c = Arc::clone(&orch);
                            let obs_step_c = Arc::clone(&observer_step);
                            let stop_c = Arc::clone(&stop_bg);
                            let stats_c = Arc::clone(&stats);
                            if let Ok(jh) = thread::Builder::new()
                                .name("merlin-uds-conn".into())
                                .spawn(move || {
                                    super::conn::handle_connection(
                                        stream, orch_c, obs_step_c, stop_c, stats_c,
                                    );
                                })
                            {
                                conn_handles.push(jh);
                            }
                        }
                        Err(e) if e.kind() == ErrorKind::WouldBlock => {
                            thread::sleep(Duration::from_millis(2));
                        }
                        Err(_) => {
                            thread::sleep(Duration::from_millis(5));
                        }
                    }
                }

                // Wait for active connection threads to exit cleanly
                for jh in conn_handles {
                    let _ = jh.join();
                }

                let mut final_stats = DaemonStats {
                    connections_handled: stats.connections_handled.load(Ordering::Relaxed),
                    telemetry_received: stats.telemetry_received.load(Ordering::Relaxed),
                    barriers_acked: stats.barriers_acked.load(Ordering::Relaxed),
                    restore_commands_sent: stats.restore_commands_sent.load(Ordering::Relaxed),
                    barrier_aborts_received: stats.barrier_aborts_received.load(Ordering::Relaxed),
                    safe_halts_triggered: stats.safe_halts_triggered.load(Ordering::Relaxed),
                    malformed_or_truncated_disconnects: stats
                        .malformed_or_truncated_disconnects
                        .load(Ordering::Relaxed),
                    ..DaemonStats::default()
                };

                if let Ok(mutex) = Arc::try_unwrap(orch)
                    && let Ok(o) = mutex.into_inner()
                {
                    let store_h = o.store_handle();
                    let _ = store_h.flush();
                    final_stats.sqlite_rows_written =
                        store_h.row_count().unwrap_or(store_h.rows_written());
                    final_stats.sqlite_busy_count = store_h.sqlite_busy_count();
                    let obs = o.shutdown();
                    final_stats.observer_frames_processed = obs.frames_processed;
                    final_stats.observer_frames_dropped = obs.frames_dropped;
                }

                let _ = fs::remove_file(&sock_bg);
                final_stats
            })?;

        Ok(Self {
            socket_path,
            stop,
            handle: Some(handle),
        })
    }

    pub fn socket_path(&self) -> &Path {
        &self.socket_path
    }

    /// Signals the daemon to exit gracefully, join active connections, flush SQLite WAL,
    /// and remove the socket file.
    pub fn shutdown(mut self) -> DaemonStats {
        self.stop.store(true, Ordering::Release);
        if let Some(h) = self.handle.take() {
            h.join().unwrap_or_default()
        } else {
            DaemonStats::default()
        }
    }
}

impl Drop for MerlinDaemon {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
        let _ = fs::remove_file(&self.socket_path);
    }
}
