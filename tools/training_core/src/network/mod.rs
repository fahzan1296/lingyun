//! Jaringan saraf evaluasi Lingyun dengan head WDL/CP, kuantisasi `.ly1`, dan hook Merlin.

pub mod merlin_hooks;
pub mod model;
pub mod quant;
pub mod train;

pub use merlin_hooks::{
    EpochTelemetry, InstrumentedConfig, deserialize_network, ema_update, measure_quant_health,
    recalibrate_qat, serialize_network, train_epoch_instrumented,
};
pub use model::{Network, NetworkConfig};
pub use quant::{
    LY1_FILE_LEN, LY1_HEADER_LEN, LY1_HEADER_MAGIC, LY1_VERSION, QuantizedNetwork, quantize,
    validate_ly1,
};
pub use train::{TrainingConfig, TrainingMetrics, evaluate_holdout, train_epoch};
