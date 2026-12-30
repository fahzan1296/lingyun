//! Merlin integration hooks for Lingyun training: instrumented epoch telemetry,
//! QAT recalibration, EMA shadow weights, and network snapshot serialization.

pub mod snapshot;
pub mod telemetry;

pub use snapshot::{deserialize_network, ema_update, recalibrate_qat, serialize_network};
pub use telemetry::{
    EpochTelemetry, InstrumentedConfig, measure_quant_health, train_epoch_instrumented,
};
