use std::fs::{self};
use std::path::{Path, PathBuf};

use super::hash::{crc32_ieee, sha256};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IntegrityTier {
    /// Fast RAM / tmpfs ring buffer tier (Slicing-by-8 CRC-32 IEEE).
    RamCrc32,
    /// Permanent disk persistence tier (SHA-256).
    DiskSha256,
}

/// Metadata for a stored snapshot slot.
#[derive(Debug, Clone)]
pub struct SnapshotRecord {
    pub slot_name: String,
    pub step: u64,
    pub epoch: u64,
    pub path: PathBuf,
    pub crc32: u32,
    pub sha256: Option<[u8; 32]>,
    pub tier: IntegrityTier,
}

/// Result of restoring the latest valid snapshot.
#[derive(Debug, Clone)]
pub struct RestoreResult {
    pub slot_name: String,
    pub step: u64,
    pub epoch: u64,
    pub payload: Vec<u8>,
    pub fell_back_from_corrupt: bool,
}

/// Dual-Tier Snapshot Safety Gate maintaining rotating slots (`snap1`, `snap2`)
/// with automatic corruption detection and fallback.
#[derive(Debug, Clone)]
pub struct SnapshotSafetyGate {
    base_dir: PathBuf,
    slots: Vec<SnapshotRecord>,
    max_slots: usize,
}

impl SnapshotSafetyGate {
    pub fn new(base_dir: impl AsRef<Path>, max_slots: usize) -> std::io::Result<Self> {
        let base_dir = base_dir.as_ref().to_path_buf();
        fs::create_dir_all(&base_dir)?;
        Ok(Self {
            base_dir,
            slots: Vec::new(),
            max_slots: max_slots.max(2),
        })
    }

    /// Saves a snapshot atomically (write temp file + rename) with Tier-1 CRC-32 IEEE
    /// and Tier-2 SHA-256 when `tier == DiskSha256`.
    pub fn save_snapshot(
        &mut self,
        slot_name: impl Into<String>,
        step: u64,
        epoch: u64,
        payload: &[u8],
        tier: IntegrityTier,
    ) -> std::io::Result<SnapshotRecord> {
        let slot_name = slot_name.into();
        let path = self.base_dir.join(format!("{slot_name}.bin"));
        let tmp_path = self.base_dir.join(format!(".{slot_name}.tmp"));
        {
            use std::io::Write as _;
            let mut f = fs::File::create(&tmp_path)?;
            f.write_all(payload)?;
            if tier == IntegrityTier::DiskSha256 {
                f.sync_all()?;
            }
        }
        fs::rename(&tmp_path, &path)?;
        if tier == IntegrityTier::DiskSha256
            && let Ok(dir) = fs::File::open(&self.base_dir)
        {
            let _ = dir.sync_all();
        }

        let crc32 = crc32_ieee(payload);
        let sha256_hash = match tier {
            IntegrityTier::RamCrc32 => None,
            IntegrityTier::DiskSha256 => Some(sha256(payload)),
        };

        let rec = SnapshotRecord {
            slot_name,
            step,
            epoch,
            path,
            crc32,
            sha256: sha256_hash,
            tier,
        };
        self.slots.push(rec.clone());
        if self.slots.len() > self.max_slots {
            let evicted = self.slots.remove(0);
            let _ = fs::remove_file(&evicted.path);
        }
        Ok(rec)
    }

    /// Verifies a specific snapshot record on disk/tmpfs against its stored checksum(s).
    pub fn verify_record(rec: &SnapshotRecord) -> std::io::Result<Option<Vec<u8>>> {
        let bytes = fs::read(&rec.path)?;
        if crc32_ieee(&bytes) != rec.crc32 {
            return Ok(None);
        }
        if let Some(expected_sha) = rec.sha256
            && sha256(&bytes) != expected_sha
        {
            return Ok(None);
        }
        Ok(Some(bytes))
    }

    /// Loads the newest valid snapshot, automatically falling back to earlier slots
    /// if the newest snapshot is corrupted (e.g., 1-byte flip).
    pub fn load_latest_valid(&self) -> std::io::Result<Option<RestoreResult>> {
        let mut fell_back = false;
        for rec in self.slots.iter().rev() {
            match Self::verify_record(rec) {
                Ok(Some(payload)) => {
                    return Ok(Some(RestoreResult {
                        slot_name: rec.slot_name.clone(),
                        step: rec.step,
                        epoch: rec.epoch,
                        payload,
                        fell_back_from_corrupt: fell_back,
                    }));
                }
                Ok(None) | Err(_) => {
                    fell_back = true;
                }
            }
        }
        Ok(None)
    }

    pub fn records(&self) -> &[SnapshotRecord] {
        &self.slots
    }
}
