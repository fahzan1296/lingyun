//! Unified error types for Merlin v2.4.

use std::fmt;
use std::io;

/// Top-level error enum returned by Merlin subsystems.
#[derive(Debug)]
pub enum MerlinError {
    /// I/O error (filesystem, `/dev/shm`, process spawning, IPC).
    Io(io::Error),
    /// Invalid configuration or violated v2.4 calibration guardrail (e.g., `beta` out of `[0.20, 0.35]`).
    Config(String),
    /// SQLite WAL Experience Store error (`dlopen`, SQL execution, channel closure).
    Store(String),
    /// Out-of-Band Guard recovery denied (e.g., memory >= 60% or missing operator confirmation).
    OobRecoveryDenied(String),
    /// Wire protocol / IPC framing or CRC-32 corruption error.
    Ipc(String),
}

impl fmt::Display for MerlinError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MerlinError::Io(e) => write!(f, "I/O error: {e}"),
            MerlinError::Config(msg) => write!(f, "Configuration error: {msg}"),
            MerlinError::Store(msg) => write!(f, "ExperienceStore error: {msg}"),
            MerlinError::OobRecoveryDenied(msg) => write!(f, "OOB recovery denied: {msg}"),
            MerlinError::Ipc(msg) => write!(f, "IPC framing error: {msg}"),
        }
    }
}

impl std::error::Error for MerlinError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            MerlinError::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<io::Error> for MerlinError {
    fn from(err: io::Error) -> Self {
        MerlinError::Io(err)
    }
}

/// Convenience result alias for Merlin operations.
pub type MerlinResult<T> = Result<T, MerlinError>;
