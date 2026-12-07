//! Fixed-capacity 5-frame temporal soft LLR ring buffer with IEEE-754 `f16` conversion helpers.
//!
//! Copyright (c) 2026 Timothy Charles Holborn — CC BY-NC-ND 4.0.

pub use crate::spectral::lut::{f16_to_f32, f32_to_f16};

/// Number of soft-decision LLR channel symbols per Profile B `CA-Polar(256, 112)` frame.
pub const LLR_FRAME_SLOTS: usize = 256;
/// Fixed temporal accumulation window depth (3-5 frames at 60 FPS).
pub const LLR_RING_CAPACITY: usize = 5;
/// Maximum clamped magnitude per LLR slot preventing `inf - inf = NaN`.
pub const MAX_LLR_MAGNITUDE: f32 = 1024.0;

#[inline]
pub(crate) const fn sanitize_llr(x: f32) -> f32 {
    if x.is_nan() {
        0.0
    } else if x > MAX_LLR_MAGNITUDE {
        MAX_LLR_MAGNITUDE
    } else if x < -MAX_LLR_MAGNITUDE {
        -MAX_LLR_MAGNITUDE
    } else if x == 0.0 {
        0.0
    } else {
        x
    }
}

/// Fixed-capacity 5-frame temporal soft LLR ring buffer with zero dynamic heap allocation.
#[derive(Clone, Debug, PartialEq)]
pub struct LlrRingBuffer {
    frames: [[f32; LLR_FRAME_SLOTS]; LLR_RING_CAPACITY],
    write_cursor: usize,
    len: usize,
}

impl Default for LlrRingBuffer {
    fn default() -> Self {
        Self::new()
    }
}

impl LlrRingBuffer {
    /// Construct an empty 5-frame ring buffer without heap allocation.
    #[inline]
    pub const fn new() -> Self {
        Self {
            frames: [[0.0f32; LLR_FRAME_SLOTS]; LLR_RING_CAPACITY],
            write_cursor: 0,
            len: 0,
        }
    }

    /// Fixed frame capacity (`5`).
    #[inline]
    pub const fn capacity(&self) -> usize {
        LLR_RING_CAPACITY
    }

    /// Number of currently stored frames (`0..=5`).
    #[inline]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` when no frames are stored.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Push one 256-slot `f32` LLR frame, overwriting the oldest slot once full.
    ///
    /// Non-finite `NaN` values clamp to exact `0.0` erasure; infinities clamp to
    /// `±MAX_LLR_MAGNITUDE`.
    pub fn push_frame(&mut self, frame: &[f32; LLR_FRAME_SLOTS]) {
        let dst = &mut self.frames[self.write_cursor];
        for (slot, &sample) in dst.iter_mut().zip(frame.iter()) {
            *slot = sanitize_llr(sample);
        }
        self.write_cursor = (self.write_cursor + 1) % LLR_RING_CAPACITY;
        if self.len < LLR_RING_CAPACITY {
            self.len += 1;
        }
    }

    /// Push one 256-slot IEEE-754 `f16` (`u16`) LLR frame without heap allocation.
    pub fn push_frame_f16(&mut self, frame_f16: &[u16; LLR_FRAME_SLOTS]) {
        let dst = &mut self.frames[self.write_cursor];
        for (slot, &bits) in dst.iter_mut().zip(frame_f16.iter()) {
            *slot = sanitize_llr(f16_to_f32(bits));
        }
        self.write_cursor = (self.write_cursor + 1) % LLR_RING_CAPACITY;
        if self.len < LLR_RING_CAPACITY {
            self.len += 1;
        }
    }

    /// Sum all active frames in the ring buffer per slot, clamping to `[-MAX_LLR_MAGNITUDE, MAX_LLR_MAGNITUDE]`.
    pub fn summed_llrs(&self) -> [f32; LLR_FRAME_SLOTS] {
        let mut acc = [0.0f32; LLR_FRAME_SLOTS];
        for frame_idx in 0..self.len {
            let frame = &self.frames[frame_idx];
            for (dst, &v) in acc.iter_mut().zip(frame.iter()) {
                *dst = sanitize_llr(*dst + v);
            }
        }
        acc
    }

    /// Sum all active frames and quantize each slot to IEEE-754 `f16` (`u16`).
    pub fn summed_llrs_f16(&self) -> [u16; LLR_FRAME_SLOTS] {
        let summed = self.summed_llrs();
        let mut out = [0u16; LLR_FRAME_SLOTS];
        for (dst, &v) in out.iter_mut().zip(summed.iter()) {
            *dst = f32_to_f16(v);
        }
        out
    }

    /// Return the most recently pushed frame, or `None` when empty.
    pub fn latest_frame(&self) -> Option<&[f32; LLR_FRAME_SLOTS]> {
        if self.len == 0 {
            None
        } else {
            let idx = (self.write_cursor + LLR_RING_CAPACITY - 1) % LLR_RING_CAPACITY;
            Some(&self.frames[idx])
        }
    }

    /// Clear all stored frames to exact `0.0` and reset length/cursor to zero.
    pub fn clear(&mut self) {
        for frame in &mut self.frames {
            frame.fill(0.0);
        }
        self.write_cursor = 0;
        self.len = 0;
    }
}
