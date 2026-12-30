use std::io::{BufReader, BufWriter, ErrorKind, Write};
use std::os::unix::net::UnixStream;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use super::server::AtomicStats;
use crate::fencing::BarrierTimeoutOutcome;
use crate::ipc::WireMessage;
use crate::orchestrator::MerlinOrchestrator;

pub(super) fn handle_connection(
    stream: UnixStream,
    orch: Arc<Mutex<MerlinOrchestrator>>,
    observer_step: Arc<AtomicU64>,
    stop: Arc<AtomicBool>,
    stats: Arc<AtomicStats>,
) {
    let _ = stream.set_nonblocking(false);
    let _ = stream.set_read_timeout(Some(Duration::from_millis(50)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(2)));

    let Ok(write_clone) = stream.try_clone() else {
        return;
    };
    let mut reader = BufReader::with_capacity(64 * 1024, stream);
    let mut writer = BufWriter::with_capacity(16 * 1024, write_clone);

    while !stop.load(Ordering::Acquire) {
        // Blocking read happens OUTSIDE any orchestrator mutex to guarantee zero deadlock.
        match WireMessage::read_from(&mut reader) {
            Ok(WireMessage::Telemetry(frame)) => {
                stats.telemetry_received.fetch_add(1, Ordering::Relaxed);
                if let Ok(guard) = orch.lock() {
                    let _ = guard.emit_metrics(frame);
                }
            }
            Ok(WireMessage::BarrierRequest {
                epoch,
                step,
                last_snapshot_step,
            }) => {
                // Wait lock-free for async observer to drain telemetry up to `step` (bounded 25ms)
                let sync_start = std::time::Instant::now();
                while observer_step.load(Ordering::Acquire) < step
                    && sync_start.elapsed() < Duration::from_millis(25)
                    && !stop.load(Ordering::Acquire)
                {
                    thread::sleep(Duration::from_micros(50));
                }
                stats
                    .last_snapshot_step
                    .fetch_max(last_snapshot_step, Ordering::Relaxed);
                let reply = {
                    let Ok(guard) = orch.lock() else { break };
                    if epoch < guard.local_epoch() {
                        None
                    } else {
                        let plans = guard.drain_recent_plans();
                        if let Some(plan) = plans.last()
                            && !guard.is_shadow_mode()
                        {
                            stats.restore_commands_sent.fetch_add(1, Ordering::Relaxed);
                            Some(WireMessage::RestoreCommand {
                                epoch: guard.local_epoch(),
                                snapshot_step: last_snapshot_step.min(step),
                                action_id: plan.recommended_action.as_u8(),
                            })
                        } else {
                            stats.barriers_acked.fetch_add(1, Ordering::Relaxed);
                            Some(WireMessage::BarrierAck {
                                epoch: guard.local_epoch(),
                            })
                        }
                    }
                };
                if let Some(msg) = reply
                    && (msg.write_to(&mut writer).is_err() || writer.flush().is_err())
                {
                    break;
                }
            }
            Ok(WireMessage::BarrierAbort { aborted_epoch: _ }) => {
                stats
                    .barrier_aborts_received
                    .fetch_add(1, Ordering::Relaxed);
                let halt_msg = {
                    let Ok(mut guard) = orch.lock() else { break };
                    match guard.on_barrier_timeout() {
                        BarrierTimeoutOutcome::SafeHaltTriggered {
                            final_local_epoch, ..
                        } => {
                            stats.safe_halts_triggered.fetch_add(1, Ordering::Relaxed);
                            Some(WireMessage::SafeHalt {
                                epoch: final_local_epoch,
                                reason_code: 1,
                            })
                        }
                        BarrierTimeoutOutcome::FailOpen { .. } => None,
                    }
                };
                if let Some(halt) = halt_msg {
                    let _ = halt.write_to(&mut writer);
                    let _ = writer.flush();
                    break;
                }
            }
            Ok(WireMessage::SafeHalt { .. }) => {
                stats.safe_halts_triggered.fetch_add(1, Ordering::Relaxed);
                stop.store(true, Ordering::Release);
                break;
            }
            Ok(WireMessage::BarrierAck { .. } | WireMessage::RestoreCommand { .. }) => {}
            Err(crate::error::MerlinError::Io(e))
                if e.kind() == ErrorKind::WouldBlock || e.kind() == ErrorKind::TimedOut =>
            {
                continue;
            }
            Err(crate::error::MerlinError::Io(e)) if e.kind() == ErrorKind::UnexpectedEof => {
                // Clean EOF at frame boundary OR mid-frame disconnect: terminate this connection safely
                stats
                    .malformed_or_truncated_disconnects
                    .fetch_add(1, Ordering::Relaxed);
                break;
            }
            Err(crate::error::MerlinError::Ipc(_)) => {
                // Corrupted CRC-32 / invalid magic / invalid frame length: drop connection safely
                stats
                    .malformed_or_truncated_disconnects
                    .fetch_add(1, Ordering::Relaxed);
                break;
            }
            Err(_) => {
                break;
            }
        }
    }
}
