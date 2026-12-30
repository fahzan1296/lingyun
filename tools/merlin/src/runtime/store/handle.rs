use crate::error::{MerlinError, MerlinResult};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, Sender};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DurabilityMode {
    /// Batched transaction commits (`BEGIN` ... `COMMIT`), `synchronous=NORMAL`, plus 250ms auto-flush.
    Batch,
    /// Per-row commits with `PRAGMA synchronous=NORMAL`.
    PerRowNormal,
    /// Per-row crash-safe commits with `PRAGMA synchronous=FULL`.
    PerRowFull,
}

/// An experience row recorded in the SQLite WAL Experience Store.
#[derive(Debug, Clone)]
pub struct ExperienceRow {
    pub run_id: String,
    pub step: u64,
    pub context_key: String,
    pub action: String,
    pub reward: f64,
    pub status: String,
}

pub(super) enum StoreCmd {
    Insert(ExperienceRow),
    Flush(mpsc::Sender<MerlinResult<()>>),
    Count(mpsc::Sender<MerlinResult<u64>>),
    Shutdown,
}

/// Thread-safe handle for enqueuing writes to the Single-Writer Experience Store.
#[derive(Clone)]
pub struct ExperienceStoreHandle {
    pub(super) tx: Sender<StoreCmd>,
    pub(super) busy_errors: Arc<AtomicU64>,
    pub(super) rows_written: Arc<AtomicU64>,
}

impl ExperienceStoreHandle {
    pub fn record(&self, row: ExperienceRow) -> MerlinResult<()> {
        self.tx
            .send(StoreCmd::Insert(row))
            .map_err(|e| MerlinError::Store(format!("ExperienceStore channel closed: {e}")))
    }

    pub fn flush(&self) -> MerlinResult<()> {
        let (reply_tx, reply_rx) = mpsc::channel();
        self.tx
            .send(StoreCmd::Flush(reply_tx))
            .map_err(|e| MerlinError::Store(format!("ExperienceStore channel closed: {e}")))?;
        reply_rx
            .recv()
            .map_err(|e| MerlinError::Store(format!("ExperienceStore flush dropped: {e}")))?
    }

    /// Queries the live persisted row count directly from SQLite (`SELECT COUNT(*) FROM experiences`).
    pub fn row_count(&self) -> MerlinResult<u64> {
        let (reply_tx, reply_rx) = mpsc::channel();
        self.tx
            .send(StoreCmd::Count(reply_tx))
            .map_err(|e| MerlinError::Store(format!("ExperienceStore channel closed: {e}")))?;
        reply_rx
            .recv()
            .map_err(|e| MerlinError::Store(format!("ExperienceStore count dropped: {e}")))?
    }

    #[inline]
    pub fn sqlite_busy_count(&self) -> u64 {
        self.busy_errors.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn rows_written(&self) -> u64 {
        self.rows_written.load(Ordering::Relaxed)
    }
}
