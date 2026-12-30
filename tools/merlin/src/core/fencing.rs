//! Fencing Token (`barrier_epoch`) & Fail-Open Limit (Section 6.2).
//!
//! Guarantees deterministic distributed/sidecar safety:
//! 1. Every barrier carries a monotonic `barrier_epoch`.
//! 2. On barrier timeout (`T_barrier` in 2-5s), the trainer increments `local_epoch += 1`,
//!    emits `BarrierAbort(epoch)`, and continues training (fail-open).
//! 3. Any delayed `Ack` or `Restore` command with `epoch < local_epoch` is deterministically dropped.
//! 4. Reaching `max_consecutive_fail_open` (default: 3) triggers an emergency snapshot and `safe_halt()`.

use std::time::Duration;

/// Configuration for barrier fencing.
#[derive(Debug, Clone, Copy)]
pub struct FencingConfig {
    /// Barrier timeout window (recommended: 2-5 seconds).
    pub barrier_timeout: Duration,
    /// Maximum consecutive fail-open timeouts before `safe_halt()` (default: 3).
    pub max_consecutive_fail_open: u32,
}

impl Default for FencingConfig {
    fn default() -> Self {
        Self {
            barrier_timeout: Duration::from_secs(3),
            max_consecutive_fail_open: 3,
        }
    }
}

/// Current lifecycle state of the fenced trainer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrainerFenceState {
    Running,
    SafeHalted,
}

/// Event emitted when a barrier times out.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BarrierTimeoutOutcome {
    /// Trainer incremented `local_epoch`, sent `BARRIER_ABORT(aborted_epoch)`, and continued.
    FailOpen {
        aborted_epoch: u64,
        new_local_epoch: u64,
        consecutive_fail_open: u32,
    },
    /// Consecutive fail-open limit reached: save emergency snapshot and halt safely.
    SafeHaltTriggered {
        aborted_epoch: u64,
        final_local_epoch: u64,
        consecutive_fail_open: u32,
    },
}

/// Incoming sidecar message gated by `barrier_epoch`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FencedCommand {
    Ack { epoch: u64 },
    Restore { epoch: u64, snapshot_step: u64 },
}

/// Disposition of an incoming fenced command.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CommandDisposition {
    Accepted,
    StaleDropped { cmd_epoch: u64, local_epoch: u64 },
    RejectedHalted,
}

/// Monotonic fencing token manager on the trainer side.
#[derive(Debug, Clone)]
pub struct FencingManager {
    cfg: FencingConfig,
    local_epoch: u64,
    consecutive_fail_open: u32,
    stale_dropped_count: u64,
    state: TrainerFenceState,
}

impl FencingManager {
    pub fn new(cfg: FencingConfig) -> Self {
        Self {
            cfg,
            local_epoch: 1,
            consecutive_fail_open: 0,
            stale_dropped_count: 0,
            state: TrainerFenceState::Running,
        }
    }

    #[inline]
    pub fn local_epoch(&self) -> u64 {
        self.local_epoch
    }

    #[inline]
    pub fn state(&self) -> TrainerFenceState {
        self.state
    }

    #[inline]
    pub fn is_safe_halted(&self) -> bool {
        self.state == TrainerFenceState::SafeHalted
    }

    #[inline]
    pub fn consecutive_fail_open(&self) -> u32 {
        self.consecutive_fail_open
    }

    #[inline]
    pub fn stale_dropped_count(&self) -> u64 {
        self.stale_dropped_count
    }

    #[inline]
    pub fn barrier_timeout(&self) -> Duration {
        self.cfg.barrier_timeout
    }

    /// Initiates a new barrier carrying the current `local_epoch`.
    #[inline]
    pub fn begin_barrier(&self) -> Option<u64> {
        if self.is_safe_halted() {
            None
        } else {
            Some(self.local_epoch)
        }
    }

    /// Handles a barrier timeout (`elapsed > T_barrier`).
    pub fn on_barrier_timeout(&mut self) -> BarrierTimeoutOutcome {
        let aborted_epoch = self.local_epoch;
        self.local_epoch += 1;
        self.consecutive_fail_open += 1;

        if self.consecutive_fail_open >= self.cfg.max_consecutive_fail_open {
            self.state = TrainerFenceState::SafeHalted;
            BarrierTimeoutOutcome::SafeHaltTriggered {
                aborted_epoch,
                final_local_epoch: self.local_epoch,
                consecutive_fail_open: self.consecutive_fail_open,
            }
        } else {
            BarrierTimeoutOutcome::FailOpen {
                aborted_epoch,
                new_local_epoch: self.local_epoch,
                consecutive_fail_open: self.consecutive_fail_open,
            }
        }
    }

    /// Validates an incoming sidecar `Ack` or `Restore` command against `local_epoch`.
    pub fn handle_command(&mut self, cmd: FencedCommand) -> CommandDisposition {
        if self.is_safe_halted() {
            return CommandDisposition::RejectedHalted;
        }
        let cmd_epoch = match cmd {
            FencedCommand::Ack { epoch } | FencedCommand::Restore { epoch, .. } => epoch,
        };
        if cmd_epoch < self.local_epoch {
            self.stale_dropped_count += 1;
            return CommandDisposition::StaleDropped {
                cmd_epoch,
                local_epoch: self.local_epoch,
            };
        }
        // Valid epoch resets consecutive fail-open counter and advances epoch if needed
        self.consecutive_fail_open = 0;
        if cmd_epoch > self.local_epoch {
            self.local_epoch = cmd_epoch;
        }
        CommandDisposition::Accepted
    }
}
