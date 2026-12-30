//! Live FEN dataset harvesting, Zobrist dedup, and disk-saving HF spooler.

pub mod dedup;
pub mod harvester;
pub mod shard_manifest;
pub mod spooler;

pub use dedup::RingDedupSet;
pub use harvester::{GameHarvester, PendingPosition};
pub use spooler::{DatasetSpooler, HarvesterStats};
