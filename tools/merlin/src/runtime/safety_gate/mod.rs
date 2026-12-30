//! Dual-Tier Safety Gate (CRC-32 IEEE / SHA-256) with atomic snapshot persistence.

mod gate;
mod hash;

pub use gate::{IntegrityTier, RestoreResult, SnapshotRecord, SnapshotSafetyGate};
pub use hash::{crc32_ieee, sha256, sha256_hex};
