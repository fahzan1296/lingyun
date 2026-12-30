mod dense_grp;
mod sparse_grp;

pub(crate) use dense_grp::run_dense_generalization_group;
pub(crate) use sparse_grp::{SparseGroupKind, run_sparse_group};
