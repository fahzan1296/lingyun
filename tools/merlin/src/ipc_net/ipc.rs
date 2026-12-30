//! Binary IPC Framing Protocol for Out-of-Process Trainer <-> Merlin Sidecar Communication.
//!
//! Each wire frame has a fixed 10-byte header + payload + 4-byte CRC-32 IEEE trailer:
//! `[magic: 2B ("ML")] [version: 1B] [msg_type: 1B] [payload_len: 4B LE] [payload...] [crc32: 4B LE]`

use std::io::{Read, Write};

use crate::error::{MerlinError, MerlinResult};
use crate::metrics::{MetricFrame, MetricKind};
use crate::safety_gate::crc32_ieee;

const MAGIC: [u8; 2] = *b"ML";
const WIRE_VERSION: u8 = 24; // v2.4
const MAX_PAYLOAD_BYTES: usize = 1024 * 1024; // 1 MiB guard

/// Messages exchanged between a Trainer process and the Merlin sidecar daemon.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum WireMessage {
    /// Non-blocking telemetry sample pushed from Trainer -> Merlin.
    Telemetry(MetricFrame),
    /// Trainer initiates a fenced barrier carrying `barrier_epoch` and its actual saved `last_snapshot_step`.
    BarrierRequest {
        epoch: u64,
        step: u64,
        last_snapshot_step: u64,
    },
    /// Merlin acknowledges barrier at `epoch`.
    BarrierAck { epoch: u64 },
    /// Trainer aborts timed-out barrier (`fail-open`) and increments `local_epoch`.
    BarrierAbort { aborted_epoch: u64 },
    /// Merlin commands Trainer to restore a verified snapshot at `epoch` with D-UCB `action_id`.
    RestoreCommand {
        epoch: u64,
        snapshot_step: u64,
        action_id: u8,
    },
    /// Emergency `safe_halt()` notification from Trainer or Out-of-Band Guard.
    SafeHalt { epoch: u64, reason_code: u16 },
}

impl WireMessage {
    fn tag(&self) -> u8 {
        match self {
            WireMessage::Telemetry(_) => 1,
            WireMessage::BarrierRequest { .. } => 2,
            WireMessage::BarrierAck { .. } => 3,
            WireMessage::BarrierAbort { .. } => 4,
            WireMessage::RestoreCommand { .. } => 5,
            WireMessage::SafeHalt { .. } => 6,
        }
    }

    /// Encodes the message into a CRC-32 protected binary frame.
    pub fn encode(&self) -> Vec<u8> {
        let mut payload = Vec::with_capacity(64);
        match *self {
            WireMessage::Telemetry(f) => {
                payload.extend_from_slice(&f.step.to_le_bytes());
                payload.extend_from_slice(&f.timestamp_us.to_le_bytes());
                payload.extend_from_slice(&f.step_latency_us.to_le_bytes());
                for v in f.values {
                    payload.extend_from_slice(&v.to_le_bytes());
                }
            }
            WireMessage::BarrierRequest {
                epoch,
                step,
                last_snapshot_step,
            } => {
                payload.extend_from_slice(&epoch.to_le_bytes());
                payload.extend_from_slice(&step.to_le_bytes());
                payload.extend_from_slice(&last_snapshot_step.to_le_bytes());
            }
            WireMessage::BarrierAck { epoch } => {
                payload.extend_from_slice(&epoch.to_le_bytes());
            }
            WireMessage::BarrierAbort { aborted_epoch } => {
                payload.extend_from_slice(&aborted_epoch.to_le_bytes());
            }
            WireMessage::RestoreCommand {
                epoch,
                snapshot_step,
                action_id,
            } => {
                payload.extend_from_slice(&epoch.to_le_bytes());
                payload.extend_from_slice(&snapshot_step.to_le_bytes());
                payload.push(action_id);
            }
            WireMessage::SafeHalt { epoch, reason_code } => {
                payload.extend_from_slice(&epoch.to_le_bytes());
                payload.extend_from_slice(&reason_code.to_le_bytes());
            }
        }

        let mut frame = Vec::with_capacity(8 + payload.len() + 4);
        frame.extend_from_slice(&MAGIC);
        frame.push(WIRE_VERSION);
        frame.push(self.tag());
        frame.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        frame.extend_from_slice(&payload);
        let crc = crc32_ieee(&frame);
        frame.extend_from_slice(&crc.to_le_bytes());
        frame
    }

    /// Writes an encoded frame to any `Write` stream (e.g., Unix domain socket or pipe).
    pub fn write_to<W: Write>(&self, writer: &mut W) -> MerlinResult<()> {
        let bytes = self.encode();
        writer.write_all(&bytes)?;
        Ok(())
    }

    /// Reads and verifies a single CRC-32 protected frame from any `Read` stream.
    pub fn read_from<R: Read>(reader: &mut R) -> MerlinResult<Self> {
        let mut header = [0u8; 8];
        reader.read_exact(&mut header)?;
        if header[0..2] != MAGIC {
            return Err(MerlinError::Ipc("Invalid wire frame magic bytes".into()));
        }
        if header[2] != WIRE_VERSION {
            return Err(MerlinError::Ipc(format!(
                "Unsupported wire version {} (expected {})",
                header[2], WIRE_VERSION
            )));
        }
        let tag = header[3];
        let len = u32::from_le_bytes([header[4], header[5], header[6], header[7]]) as usize;
        if len > MAX_PAYLOAD_BYTES {
            return Err(MerlinError::Ipc(format!(
                "Payload length {len} exceeds maximum {MAX_PAYLOAD_BYTES}"
            )));
        }

        let mut body = vec![0u8; len + 4];
        reader.read_exact(&mut body)?;

        let payload = &body[..len];
        let expected_crc =
            u32::from_le_bytes([body[len], body[len + 1], body[len + 2], body[len + 3]]);

        let mut full = Vec::with_capacity(8 + len);
        full.extend_from_slice(&header);
        full.extend_from_slice(payload);
        let actual_crc = crc32_ieee(&full);
        if actual_crc != expected_crc {
            return Err(MerlinError::Ipc(format!(
                "CRC-32 mismatch: expected 0x{expected_crc:08x}, got 0x{actual_crc:08x}"
            )));
        }

        Self::decode_payload(tag, payload)
    }

    fn decode_payload(tag: u8, p: &[u8]) -> MerlinResult<Self> {
        let read_u64 = |off: usize| -> MerlinResult<u64> {
            let slice: [u8; 8] = p
                .get(off..off + 8)
                .ok_or_else(|| MerlinError::Ipc("Truncated u64 field".into()))?
                .try_into()
                .unwrap();
            Ok(u64::from_le_bytes(slice))
        };
        let read_f32 = |off: usize| -> MerlinResult<f32> {
            let slice: [u8; 4] = p
                .get(off..off + 4)
                .ok_or_else(|| MerlinError::Ipc("Truncated f32 field".into()))?
                .try_into()
                .unwrap();
            Ok(f32::from_le_bytes(slice))
        };

        match tag {
            1 => {
                let step = read_u64(0)?;
                let timestamp_us = read_u64(8)?;
                let step_latency_us = read_f32(16)?;
                let mut values = [0.0f32; MetricKind::COUNT];
                for (i, slot) in values.iter_mut().enumerate() {
                    *slot = read_f32(20 + i * 4)?;
                }
                Ok(WireMessage::Telemetry(MetricFrame {
                    step,
                    timestamp_us,
                    step_latency_us,
                    values,
                }))
            }
            2 => {
                let epoch = read_u64(0)?;
                let step = read_u64(8)?;
                let last_snapshot_step = if p.len() >= 24 { read_u64(16)? } else { step };
                Ok(WireMessage::BarrierRequest {
                    epoch,
                    step,
                    last_snapshot_step,
                })
            }
            3 => Ok(WireMessage::BarrierAck {
                epoch: read_u64(0)?,
            }),
            4 => Ok(WireMessage::BarrierAbort {
                aborted_epoch: read_u64(0)?,
            }),
            5 => Ok(WireMessage::RestoreCommand {
                epoch: read_u64(0)?,
                snapshot_step: read_u64(8)?,
                action_id: p.get(16).copied().unwrap_or(0),
            }),
            6 => {
                let epoch = read_u64(0)?;
                let rc_bytes: [u8; 2] = p
                    .get(8..10)
                    .ok_or_else(|| MerlinError::Ipc("Truncated reason_code".into()))?
                    .try_into()
                    .unwrap();
                Ok(WireMessage::SafeHalt {
                    epoch,
                    reason_code: u16::from_le_bytes(rc_bytes),
                })
            }
            _ => Err(MerlinError::Ipc(format!("Unknown wire message tag: {tag}"))),
        }
    }
}
