//! Pencarian alpha-beta dengan iterative deepening, aspiration windows,
//! Principal Variation Search (PVS), dan Phase-Decaying Contempt (Lingyun-1.md §6.3).

pub mod node;
pub mod path;
pub mod quiescence;
mod root;
pub mod see;

pub use root::{search, search_with_eval, search_with_eval_ex};
