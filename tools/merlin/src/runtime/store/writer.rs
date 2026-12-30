use super::ffi::{SQLITE_BUSY, SQLITE_OK, SqliteApi};
use super::handle::{DurabilityMode, ExperienceRow, ExperienceStoreHandle, StoreCmd};
use crate::error::{MerlinError, MerlinResult};
use std::ffi::{CString, c_void};
use std::path::Path;
use std::ptr;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError, Sender};
use std::thread::{self, JoinHandle};
use std::time::Duration;

/// Single-Writer SQLite WAL Experience Store.
pub struct ExperienceStore {
    tx: Sender<StoreCmd>,
    busy_errors: Arc<AtomicU64>,
    rows_written: Arc<AtomicU64>,
    handle: Option<JoinHandle<()>>,
}

impl ExperienceStore {
    pub fn open(db_path: impl AsRef<Path>, mode: DurabilityMode) -> MerlinResult<Self> {
        let api = SqliteApi::load()?;
        let path_str = db_path
            .as_ref()
            .to_str()
            .ok_or_else(|| MerlinError::Store("Non-UTF8 SQLite path".to_string()))?
            .to_string();

        let (tx, rx) = mpsc::channel::<StoreCmd>();
        let busy_errors = Arc::new(AtomicU64::new(0));
        let rows_written = Arc::new(AtomicU64::new(0));

        let busy_bg = Arc::clone(&busy_errors);
        let written_bg = Arc::clone(&rows_written);
        let (init_tx, init_rx) = mpsc::channel::<MerlinResult<()>>();

        let handle = thread::Builder::new()
            .name("merlin-sqlite-writer".into())
            .spawn(move || {
                let cpath = match CString::new(path_str) {
                    Ok(c) => c,
                    Err(_) => {
                        let _ = init_tx.send(Err(MerlinError::Store("Invalid SQLite path".into())));
                        return;
                    }
                };
                let mut db: *mut c_void = ptr::null_mut();
                let rc = unsafe { (api.open)(cpath.as_ptr(), &mut db) };
                if rc != SQLITE_OK || db.is_null() {
                    let _ = init_tx.send(Err(MerlinError::Store(format!(
                        "sqlite3_open failed with code {rc}"
                    ))));
                    return;
                }

                let sync_pragma = match mode {
                    DurabilityMode::Batch | DurabilityMode::PerRowNormal => {
                        "PRAGMA synchronous=NORMAL;"
                    }
                    DurabilityMode::PerRowFull => "PRAGMA synchronous=FULL;",
                };

                let init_sql = format!(
                    "PRAGMA journal_mode=WAL;\
                     PRAGMA busy_timeout=5000;\
                     {sync_pragma}\
                     CREATE TABLE IF NOT EXISTS experiences (\
                       id INTEGER PRIMARY KEY AUTOINCREMENT,\
                       run_id TEXT NOT NULL,\
                       step INTEGER NOT NULL,\
                       context_key TEXT NOT NULL,\
                       action TEXT NOT NULL,\
                       reward REAL NOT NULL,\
                       status TEXT NOT NULL\
                     );"
                );

                if let Err((_, msg)) = api.exec_sql(db, &init_sql) {
                    let _ = init_tx.send(Err(MerlinError::Store(msg)));
                    unsafe { (api.close)(db) };
                    return;
                }
                let _ = init_tx.send(Ok(()));

                let mut pending_batch: Vec<ExperienceRow> = Vec::with_capacity(64);
                let auto_flush_interval = Duration::from_millis(250);

                let flush_batch = |batch: &mut Vec<ExperienceRow>| -> MerlinResult<()> {
                    if batch.is_empty() {
                        return Ok(());
                    }
                    let mut sql = String::with_capacity(batch.len() * 120 + 32);
                    sql.push_str("BEGIN IMMEDIATE;");
                    for r in batch.iter() {
                        sql.push_str(&format!(
                            "INSERT INTO experiences(run_id, step, context_key, action, reward, status) \
                             VALUES ('{}', {}, '{}', '{}', {:.8}, '{}');",
                            escape_sql(&r.run_id),
                            r.step,
                            escape_sql(&r.context_key),
                            escape_sql(&r.action),
                            r.reward,
                            escape_sql(&r.status),
                        ));
                    }
                    sql.push_str("COMMIT;");
                    let count = batch.len() as u64;
                    batch.clear();
                    match api.exec_sql(db, &sql) {
                        Ok(()) => {
                            written_bg.fetch_add(count, Ordering::Relaxed);
                            Ok(())
                        }
                        Err((code, msg)) => {
                            if code == SQLITE_BUSY {
                                busy_bg.fetch_add(1, Ordering::Relaxed);
                            }
                            let _ = api.exec_sql(db, "ROLLBACK;");
                            Err(MerlinError::Store(msg))
                        }
                    }
                };

                loop {
                    match rx.recv_timeout(auto_flush_interval) {
                        Ok(StoreCmd::Insert(row)) => match mode {
                            DurabilityMode::Batch => {
                                pending_batch.push(row);
                                if pending_batch.len() >= 64 {
                                    let _ = flush_batch(&mut pending_batch);
                                }
                            }
                            DurabilityMode::PerRowNormal | DurabilityMode::PerRowFull => {
                                let sql = format!(
                                    "INSERT INTO experiences(run_id, step, context_key, action, reward, status) \
                                     VALUES ('{}', {}, '{}', '{}', {:.8}, '{}');",
                                    escape_sql(&row.run_id),
                                    row.step,
                                    escape_sql(&row.context_key),
                                    escape_sql(&row.action),
                                    row.reward,
                                    escape_sql(&row.status),
                                );
                                match api.exec_sql(db, &sql) {
                                    Ok(()) => {
                                        written_bg.fetch_add(1, Ordering::Relaxed);
                                    }
                                    Err((code, _)) => {
                                        if code == SQLITE_BUSY {
                                            busy_bg.fetch_add(1, Ordering::Relaxed);
                                        }
                                    }
                                }
                            }
                        },
                        Ok(StoreCmd::Flush(reply)) => {
                            let res = flush_batch(&mut pending_batch);
                            let _ = reply.send(res);
                        }
                        Ok(StoreCmd::Count(reply)) => {
                            let _ = flush_batch(&mut pending_batch);
                            let res = api
                                .query_u64(db, "SELECT COUNT(*) FROM experiences;")
                                .map_err(|(_, m)| MerlinError::Store(m));
                            let _ = reply.send(res);
                        }
                        Ok(StoreCmd::Shutdown) | Err(RecvTimeoutError::Disconnected) => {
                            let _ = flush_batch(&mut pending_batch);
                            break;
                        }
                        Err(RecvTimeoutError::Timeout) => {
                            // Periodic auto-flush guarantees bounded durability latency
                            if !pending_batch.is_empty() {
                                let _ = flush_batch(&mut pending_batch);
                            }
                        }
                    }
                }

                unsafe {
                    (api.close)(db);
                }
            })
            .map_err(|e| MerlinError::Store(format!("Failed to spawn SQLite writer: {e}")))?;

        init_rx
            .recv()
            .map_err(|e| MerlinError::Store(format!("SQLite writer init failed: {e}")))??;

        Ok(Self {
            tx,
            busy_errors,
            rows_written,
            handle: Some(handle),
        })
    }

    pub fn handle(&self) -> ExperienceStoreHandle {
        ExperienceStoreHandle {
            tx: self.tx.clone(),
            busy_errors: Arc::clone(&self.busy_errors),
            rows_written: Arc::clone(&self.rows_written),
        }
    }

    pub fn shutdown(mut self) {
        let _ = self.tx.send(StoreCmd::Shutdown);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

impl Drop for ExperienceStore {
    fn drop(&mut self) {
        let _ = self.tx.send(StoreCmd::Shutdown);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

fn escape_sql(s: &str) -> String {
    s.replace('\'', "''")
}
