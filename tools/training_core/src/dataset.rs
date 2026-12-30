//! KMRCDS01 binary dataset format reader and writer.

pub mod manifest;
pub mod read;
pub mod write;

pub use manifest::{Manifest, RunConfig};
pub use read::{DatasetReader, compute_sha256};
pub use write::{GameResult, MAGIC, RECORD_SIZE, Record, VERSION};
