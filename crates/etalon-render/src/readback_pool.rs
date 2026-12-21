//! Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.
//!
//! WP-SOTA-16: Bounded Persistent 3-Slot `ReadbackStagingPool` (<= 64 KiB total)
//! and `FrameEncoderBudgetGuard` (<= 2 command encoders per frame).

use serde::{Deserialize, Serialize};

pub const READBACK_POOL_SLOTS: usize = 3;
pub const READBACK_POOL_MAX_TOTAL_BYTES: u64 = 64 * 1024;
pub const READBACK_SLOT_ALIGNMENT_BYTES: u64 = 256;
pub const READBACK_SLOT_MAX_BYTES: u64 =
    (READBACK_POOL_MAX_TOTAL_BYTES / (READBACK_POOL_SLOTS as u64)) / READBACK_SLOT_ALIGNMENT_BYTES
        * READBACK_SLOT_ALIGNMENT_BYTES;

pub const FLUTTER_ENERGY_READBACK_BYTES: u64 = 64;
pub const AUTO_EXPOSURE_STATS_READBACK_BYTES: u64 = 16;
pub const MESHLET_COUNTERS_READBACK_BYTES: u64 = 32;
pub const THERMAL_PROBE_MAX_READBACK_BYTES: u64 = 4096;
pub const MAX_COMMAND_ENCODERS_PER_FRAME: u32 = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ReadbackChannelKind {
    FlutterEnergy,
    AutoExposureStats,
    MeshletCounters,
    ThermalProbes,
    CompactReduction,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ReadbackPoolError {
    ZeroByteRequest,
    UnalignedCopySize(u64),
    FullFrameReadbackProhibited {
        requested_bytes: u64,
        slot_limit_bytes: u64,
    },
    TotalPoolBudgetExceeded {
        total_bytes: u64,
        limit_bytes: u64,
    },
    AllSlotsBusy,
    InvalidSlotIndex(usize),
    InvalidSlotTransition {
        slot_index: usize,
    },
    CopyRangeOutOfBounds {
        src_offset: u64,
        byte_len: u64,
        src_size: u64,
    },
    EncoderBudgetExceeded {
        attempted: u32,
        max_allowed: u32,
    },
    GpuMapError(String),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReadbackSlotState {
    Idle,
    CopyRecorded {
        frame_index: u64,
        byte_len: u64,
        channel: ReadbackChannelKind,
    },
    MappingPending {
        frame_index: u64,
        byte_len: u64,
        channel: ReadbackChannelKind,
    },
    Ready {
        frame_index: u64,
        byte_len: u64,
        channel: ReadbackChannelKind,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReadbackPoolConfig {
    pub slot_capacity_bytes: u64,
}

impl Default for ReadbackPoolConfig {
    fn default() -> Self {
        Self {
            slot_capacity_bytes: 8 * 1024,
        }
    }
}

impl ReadbackPoolConfig {
    pub fn validated_slot_bytes(self) -> Result<u64, ReadbackPoolError> {
        if self.slot_capacity_bytes == 0 {
            return Err(ReadbackPoolError::ZeroByteRequest);
        }
        let overflow = ReadbackPoolError::TotalPoolBudgetExceeded {
            total_bytes: u64::MAX,
            limit_bytes: READBACK_POOL_MAX_TOTAL_BYTES,
        };
        let aligned = self
            .slot_capacity_bytes
            .div_ceil(READBACK_SLOT_ALIGNMENT_BYTES)
            .checked_mul(READBACK_SLOT_ALIGNMENT_BYTES)
            .ok_or_else(|| overflow.clone())?;
        let total = aligned
            .checked_mul(READBACK_POOL_SLOTS as u64)
            .ok_or(overflow)?;
        if total > READBACK_POOL_MAX_TOTAL_BYTES {
            return Err(ReadbackPoolError::TotalPoolBudgetExceeded {
                total_bytes: total,
                limit_bytes: READBACK_POOL_MAX_TOTAL_BYTES,
            });
        }
        Ok(aligned)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReadbackPoolTelemetry {
    pub slot_count: usize,
    pub slot_capacity_bytes: u64,
    pub total_pool_bytes: u64,
    pub buffer_allocations_after_warmup: u64,
    pub rejected_full_frame_requests: u64,
    pub completed_readbacks: u64,
}

/// Triple-buffered persistent staging state machine (zero per-frame allocations after warmup).
#[derive(Clone, Debug)]
pub struct ReadbackPoolRingState {
    slot_capacity_bytes: u64,
    slots: [ReadbackSlotState; READBACK_POOL_SLOTS],
    next_cursor: usize,
    buffer_allocations_after_warmup: u64,
    rejected_full_frame_requests: u64,
    completed_readbacks: u64,
}

impl ReadbackPoolRingState {
    pub fn new(config: ReadbackPoolConfig) -> Result<Self, ReadbackPoolError> {
        Ok(Self {
            slot_capacity_bytes: config.validated_slot_bytes()?,
            slots: [ReadbackSlotState::Idle; READBACK_POOL_SLOTS],
            next_cursor: 0,
            buffer_allocations_after_warmup: 0,
            rejected_full_frame_requests: 0,
            completed_readbacks: 0,
        })
    }

    #[inline]
    pub const fn slot_capacity_bytes(&self) -> u64 {
        self.slot_capacity_bytes
    }

    #[inline]
    pub const fn total_pool_bytes(&self) -> u64 {
        self.slot_capacity_bytes * (READBACK_POOL_SLOTS as u64)
    }

    #[inline]
    pub fn slot_state(&self, slot: usize) -> Result<ReadbackSlotState, ReadbackPoolError> {
        self.slots
            .get(slot)
            .copied()
            .ok_or(ReadbackPoolError::InvalidSlotIndex(slot))
    }

    pub fn acquire_write_slot(
        &mut self,
        frame_index: u64,
        byte_len: u64,
        channel: ReadbackChannelKind,
    ) -> Result<usize, ReadbackPoolError> {
        if byte_len == 0 {
            return Err(ReadbackPoolError::ZeroByteRequest);
        }
        if byte_len > self.slot_capacity_bytes {
            self.rejected_full_frame_requests = self.rejected_full_frame_requests.saturating_add(1);
            return Err(ReadbackPoolError::FullFrameReadbackProhibited {
                requested_bytes: byte_len,
                slot_limit_bytes: self.slot_capacity_bytes,
            });
        }
        if byte_len % 4 != 0 {
            return Err(ReadbackPoolError::UnalignedCopySize(byte_len));
        }
        for offset in 0..READBACK_POOL_SLOTS {
            let idx = (self.next_cursor + offset) % READBACK_POOL_SLOTS;
            if self.slots[idx] == ReadbackSlotState::Idle {
                self.slots[idx] = ReadbackSlotState::CopyRecorded {
                    frame_index,
                    byte_len,
                    channel,
                };
                self.next_cursor = (idx + 1) % READBACK_POOL_SLOTS;
                return Ok(idx);
            }
        }
        Err(ReadbackPoolError::AllSlotsBusy)
    }

    pub fn mark_mapping_pending(&mut self, slot: usize) -> Result<(), ReadbackPoolError> {
        let s = self
            .slots
            .get_mut(slot)
            .ok_or(ReadbackPoolError::InvalidSlotIndex(slot))?;
        let ReadbackSlotState::CopyRecorded {
            frame_index,
            byte_len,
            channel,
        } = *s
        else {
            return Err(ReadbackPoolError::InvalidSlotTransition { slot_index: slot });
        };
        *s = ReadbackSlotState::MappingPending {
            frame_index,
            byte_len,
            channel,
        };
        Ok(())
    }

    pub fn mark_ready(&mut self, slot: usize) -> Result<(), ReadbackPoolError> {
        let s = self
            .slots
            .get_mut(slot)
            .ok_or(ReadbackPoolError::InvalidSlotIndex(slot))?;
        let ReadbackSlotState::MappingPending {
            frame_index,
            byte_len,
            channel,
        } = *s
        else {
            return Err(ReadbackPoolError::InvalidSlotTransition { slot_index: slot });
        };
        *s = ReadbackSlotState::Ready {
            frame_index,
            byte_len,
            channel,
        };
        Ok(())
    }

    pub fn release_slot(
        &mut self,
        slot: usize,
    ) -> Result<(u64, u64, ReadbackChannelKind), ReadbackPoolError> {
        let s = self
            .slots
            .get_mut(slot)
            .ok_or(ReadbackPoolError::InvalidSlotIndex(slot))?;
        let ReadbackSlotState::Ready {
            frame_index,
            byte_len,
            channel,
        } = *s
        else {
            return Err(ReadbackPoolError::InvalidSlotTransition { slot_index: slot });
        };
        *s = ReadbackSlotState::Idle;
        self.completed_readbacks = self.completed_readbacks.saturating_add(1);
        Ok((frame_index, byte_len, channel))
    }

    /// Reclaims a `CopyRecorded` or `MappingPending` slot back to `Idle` on failed/cancelled `map_async`.
    pub fn abort_slot(&mut self, slot: usize) -> Result<(), ReadbackPoolError> {
        let s = self
            .slots
            .get_mut(slot)
            .ok_or(ReadbackPoolError::InvalidSlotIndex(slot))?;
        match *s {
            ReadbackSlotState::CopyRecorded { .. } | ReadbackSlotState::MappingPending { .. } => {
                *s = ReadbackSlotState::Idle;
                Ok(())
            }
            _ => Err(ReadbackPoolError::InvalidSlotTransition { slot_index: slot }),
        }
    }

    #[inline]
    pub const fn telemetry(&self) -> ReadbackPoolTelemetry {
        ReadbackPoolTelemetry {
            slot_count: READBACK_POOL_SLOTS,
            slot_capacity_bytes: self.slot_capacity_bytes,
            total_pool_bytes: self.total_pool_bytes(),
            buffer_allocations_after_warmup: self.buffer_allocations_after_warmup,
            rejected_full_frame_requests: self.rejected_full_frame_requests,
            completed_readbacks: self.completed_readbacks,
        }
    }
}

/// Persistent GPU 3-slot `MAP_READ | COPY_DST` staging pool (`<= 64 KiB` total).
#[cfg(feature = "gpu")]
pub struct ReadbackStagingPool {
    buffers: [etalon::Buffer; READBACK_POOL_SLOTS],
    ring: ReadbackPoolRingState,
}

#[cfg(feature = "gpu")]
impl ReadbackStagingPool {
    pub fn new(
        device: &etalon::Device,
        config: ReadbackPoolConfig,
    ) -> Result<Self, ReadbackPoolError> {
        let ring = ReadbackPoolRingState::new(config)?;
        let size = ring.slot_capacity_bytes();
        let alloc = |label| {
            device.create_buffer(&etalon::BufferDescriptor {
                label: Some(label),
                size,
                usage: etalon::BufferUsages::MAP_READ | etalon::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        Ok(Self {
            buffers: [
                alloc("etalon-readback-slot-0"),
                alloc("etalon-readback-slot-1"),
                alloc("etalon-readback-slot-2"),
            ],
            ring,
        })
    }

    pub fn record_copy_from_gpu(
        &mut self,
        encoder: &mut etalon::CommandEncoder,
        src: &etalon::Buffer,
        src_offset: u64,
        byte_len: u64,
        frame_index: u64,
        channel: ReadbackChannelKind,
    ) -> Result<usize, ReadbackPoolError> {
        if src_offset % 4 != 0 {
            return Err(ReadbackPoolError::UnalignedCopySize(src_offset));
        }
        if src_offset
            .checked_add(byte_len)
            .is_none_or(|e| e > src.size())
        {
            return Err(ReadbackPoolError::CopyRangeOutOfBounds {
                src_offset,
                byte_len,
                src_size: src.size(),
            });
        }
        let slot = self
            .ring
            .acquire_write_slot(frame_index, byte_len, channel)?;
        encoder.copy_buffer_to_buffer(src, src_offset, &self.buffers[slot], 0, byte_len);
        Ok(slot)
    }

    #[inline]
    pub fn slot_buffer(&self, slot: usize) -> Result<&etalon::Buffer, ReadbackPoolError> {
        self.buffers
            .get(slot)
            .ok_or(ReadbackPoolError::InvalidSlotIndex(slot))
    }
    #[inline]
    pub fn ring_mut(&mut self) -> &mut ReadbackPoolRingState {
        &mut self.ring
    }
    #[inline]
    pub const fn telemetry(&self) -> ReadbackPoolTelemetry {
        self.ring.telemetry()
    }
}

/// Enforces `<= 2` command encoders per rendered frame and tracks `encoder_count_per_frame`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FrameEncoderBudgetGuard {
    frame_index: u64,
    encoder_count_per_frame: u32,
    max_encoders_allowed: u32,
    peak_encoder_count: u32,
    total_frames_recorded: u64,
}

impl Default for FrameEncoderBudgetGuard {
    fn default() -> Self {
        Self::new()
    }
}

impl FrameEncoderBudgetGuard {
    #[inline]
    pub const fn new() -> Self {
        Self {
            frame_index: 0,
            encoder_count_per_frame: 0,
            max_encoders_allowed: MAX_COMMAND_ENCODERS_PER_FRAME,
            peak_encoder_count: 0,
            total_frames_recorded: 0,
        }
    }

    #[inline]
    pub fn begin_frame(&mut self, frame_index: u64) {
        self.frame_index = frame_index;
        self.encoder_count_per_frame = 0;
        self.total_frames_recorded = self.total_frames_recorded.saturating_add(1);
    }

    #[inline]
    pub fn record_encoder(&mut self) -> Result<u32, ReadbackPoolError> {
        let next = self.encoder_count_per_frame.saturating_add(1);
        if next > self.max_encoders_allowed {
            return Err(ReadbackPoolError::EncoderBudgetExceeded {
                attempted: next,
                max_allowed: self.max_encoders_allowed,
            });
        }
        self.encoder_count_per_frame = next;
        if next > self.peak_encoder_count {
            self.peak_encoder_count = next;
        }
        Ok(next)
    }

    #[cfg(feature = "gpu")]
    pub fn create_command_encoder(
        &mut self,
        device: &etalon::Device,
        label: &'static str,
    ) -> Result<etalon::CommandEncoder, ReadbackPoolError> {
        self.record_encoder()?;
        Ok(device.create_command_encoder(&etalon::CommandEncoderDescriptor { label: Some(label) }))
    }

    #[inline]
    pub const fn encoder_count_per_frame(&self) -> u32 {
        self.encoder_count_per_frame
    }
    #[inline]
    pub const fn peak_encoder_count(&self) -> u32 {
        self.peak_encoder_count
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pool_enforces_64kib_ceiling_and_rejects_full_frame_readbacks() {
        assert!(
            READBACK_SLOT_MAX_BYTES * (READBACK_POOL_SLOTS as u64) <= READBACK_POOL_MAX_TOTAL_BYTES
        );
        assert!(matches!(
            ReadbackPoolRingState::new(ReadbackPoolConfig {
                slot_capacity_bytes: 32 * 1024
            }),
            Err(ReadbackPoolError::TotalPoolBudgetExceeded { .. })
        ));
        let mut ring = ReadbackPoolRingState::new(ReadbackPoolConfig::default()).unwrap();
        assert_eq!(ring.total_pool_bytes(), 24 * 1024);
        assert!(matches!(
            ring.acquire_write_slot(1, 1920 * 1080 * 4, ReadbackChannelKind::CompactReduction),
            Err(ReadbackPoolError::FullFrameReadbackProhibited { .. })
        ));
        assert_eq!(ring.telemetry().rejected_full_frame_requests, 1);
        assert_eq!(ring.telemetry().buffer_allocations_after_warmup, 0);
    }

    #[test]
    fn triple_buffered_ring_and_encoder_budget_guard_behave_deterministically() {
        let mut ring = ReadbackPoolRingState::new(ReadbackPoolConfig::default()).unwrap();
        let s0 = ring
            .acquire_write_slot(
                1,
                FLUTTER_ENERGY_READBACK_BYTES,
                ReadbackChannelKind::FlutterEnergy,
            )
            .unwrap();
        let s1 = ring
            .acquire_write_slot(
                2,
                AUTO_EXPOSURE_STATS_READBACK_BYTES,
                ReadbackChannelKind::AutoExposureStats,
            )
            .unwrap();
        let s2 = ring
            .acquire_write_slot(
                3,
                MESHLET_COUNTERS_READBACK_BYTES,
                ReadbackChannelKind::MeshletCounters,
            )
            .unwrap();
        assert_eq!([s0, s1, s2], [0, 1, 2]);
        assert_eq!(
            ring.acquire_write_slot(4, 64, ReadbackChannelKind::ThermalProbes),
            Err(ReadbackPoolError::AllSlotsBusy)
        );

        ring.mark_mapping_pending(s0).unwrap();
        ring.mark_ready(s0).unwrap();
        assert_eq!(
            ring.release_slot(s0).unwrap(),
            (1, 64, ReadbackChannelKind::FlutterEnergy)
        );
        assert_eq!(
            ring.acquire_write_slot(
                4,
                THERMAL_PROBE_MAX_READBACK_BYTES,
                ReadbackChannelKind::ThermalProbes
            )
            .unwrap(),
            0
        );
        // Aborting a MappingPending or CopyRecorded slot reclaims it cleanly without leaking.
        ring.mark_mapping_pending(s1).unwrap();
        ring.abort_slot(s1).unwrap();
        assert_eq!(ring.slot_state(s1).unwrap(), ReadbackSlotState::Idle);
        assert_eq!(
            ring.abort_slot(s1),
            Err(ReadbackPoolError::InvalidSlotTransition { slot_index: s1 })
        );
        assert_eq!(
            ring.acquire_write_slot(5, 64, ReadbackChannelKind::FlutterEnergy)
                .unwrap(),
            s1
        );
        ring.abort_slot(s1).unwrap();
        assert_eq!(
            (
                ring.telemetry().completed_readbacks,
                ring.telemetry().buffer_allocations_after_warmup
            ),
            (1, 0)
        );

        let mut guard = FrameEncoderBudgetGuard::new();
        guard.begin_frame(10);
        assert_eq!(
            (guard.record_encoder(), guard.record_encoder()),
            (Ok(1), Ok(2))
        );
        assert_eq!(
            guard.record_encoder(),
            Err(ReadbackPoolError::EncoderBudgetExceeded {
                attempted: 3,
                max_allowed: 2
            })
        );
        assert_eq!(
            (guard.encoder_count_per_frame(), guard.peak_encoder_count()),
            (2, 2)
        );
        guard.begin_frame(11);
        assert_eq!(guard.encoder_count_per_frame(), 0);
    }
}
