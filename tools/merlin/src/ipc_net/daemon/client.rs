use std::io::{BufReader, BufWriter, Write};
use std::os::unix::net::UnixStream;
use std::path::Path;
use std::time::Duration;

use crate::error::MerlinResult;
use crate::ipc::WireMessage;
use crate::metrics::MetricFrame;

/// Lightweight Trainer-side UDS client for sending telemetry and fenced barriers to `MerlinDaemon`.
pub struct MerlinClient {
    reader: BufReader<UnixStream>,
    writer: BufWriter<UnixStream>,
}

impl MerlinClient {
    pub fn connect(socket_path: impl AsRef<Path>, barrier_timeout: Duration) -> MerlinResult<Self> {
        let stream = UnixStream::connect(socket_path)?;
        stream.set_read_timeout(Some(barrier_timeout))?;
        stream.set_write_timeout(Some(barrier_timeout))?;
        let write_clone = stream.try_clone()?;
        Ok(Self {
            reader: BufReader::with_capacity(16 * 1024, stream),
            writer: BufWriter::with_capacity(64 * 1024, write_clone),
        })
    }

    /// Buffers a telemetry frame (call `flush_telemetry()` periodically in batches).
    #[inline]
    pub fn send_telemetry(&mut self, frame: MetricFrame) -> MerlinResult<()> {
        WireMessage::Telemetry(frame).write_to(&mut self.writer)
    }

    /// Flushes buffered telemetry frames to the UDS socket.
    #[inline]
    pub fn flush_telemetry(&mut self) -> MerlinResult<()> {
        self.writer.flush()?;
        Ok(())
    }

    /// Sends a fenced `BarrierRequest` and waits up to `barrier_timeout` for `BarrierAck` or `RestoreCommand`.
    pub fn request_barrier(&mut self, epoch: u64, step: u64) -> MerlinResult<WireMessage> {
        self.request_barrier_with_snapshot(epoch, step, step)
    }

    /// Sends a fenced `BarrierRequest` carrying the trainer's actual `last_snapshot_step`.
    pub fn request_barrier_with_snapshot(
        &mut self,
        epoch: u64,
        step: u64,
        last_snapshot_step: u64,
    ) -> MerlinResult<WireMessage> {
        WireMessage::BarrierRequest {
            epoch,
            step,
            last_snapshot_step,
        }
        .write_to(&mut self.writer)?;
        self.writer.flush()?;
        WireMessage::read_from(&mut self.reader)
    }

    /// Notifies Merlin of a timed-out barrier (`fail-open`).
    pub fn send_barrier_abort(&mut self, aborted_epoch: u64) -> MerlinResult<()> {
        WireMessage::BarrierAbort { aborted_epoch }.write_to(&mut self.writer)?;
        self.writer.flush()?;
        Ok(())
    }

    /// Signals a clean `SafeHalt` shutdown to the daemon.
    pub fn send_safe_halt(&mut self, epoch: u64, reason_code: u16) -> MerlinResult<()> {
        WireMessage::SafeHalt { epoch, reason_code }.write_to(&mut self.writer)?;
        self.writer.flush()?;
        Ok(())
    }
}
