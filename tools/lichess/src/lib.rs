//! Lingyun Lichess Bot, Local Elo Arena Gate, and Disk-Saving Dataset Harvester.

pub mod bot;
pub mod data;
pub mod engine;
pub mod net;

pub use bot::config;
pub use data as dataset;
pub use engine::{arena, book, bridge as engine_bridge, selfplay};
pub use net::{encode, http, json};
