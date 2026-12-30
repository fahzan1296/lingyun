//! Unix Domain Socket sidecar daemon and client for Merlin v2.4.

mod client;
mod conn;
mod server;

pub use client::MerlinClient;
pub use server::{DaemonStats, MerlinDaemon};
