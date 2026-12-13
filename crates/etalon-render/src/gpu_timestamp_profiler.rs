use serde::{Deserialize, Serialize};

pub const TARGET_FRAME_BUDGET_MS: f64 = 4.0;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GpuPassTimingSample {
    pub pass_label: String,
    pub duration_ns: f64,
    pub duration_ms: f64,
    pub within_4ms_budget: bool,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct GpuFrameTimingReport {
    pub hardware_timestamps_active: bool,
    pub timestamp_period_ns: f32,
    pub total_gpu_ms: f64,
    pub ema_gpu_ms: f64,
    pub within_4ms_budget: bool,
    pub passes: Vec<GpuPassTimingSample>,
}

pub fn decode_timestamp_pairs_to_report(
    labels: &[String],
    raw_ticks: &[u64],
    timestamp_period_ns: f32,
    previous_ema_ms: Option<f64>,
) -> GpuFrameTimingReport {
    let period = (timestamp_period_ns.max(0.0)) as f64;
    let mut passes = Vec::with_capacity(labels.len());
    let mut total_ms = 0.0;

    for (idx, label) in labels.iter().enumerate() {
        let start_slot = idx * 2;
        let end_slot = start_slot + 1;
        let ticks = if end_slot < raw_ticks.len() {
            raw_ticks[end_slot].saturating_sub(raw_ticks[start_slot])
        } else {
            0
        };
        let duration_ns = (ticks as f64) * period;
        let duration_ms = duration_ns * 1.0e-6;
        total_ms += duration_ms;
        passes.push(GpuPassTimingSample {
            pass_label: label.clone(),
            duration_ns,
            duration_ms,
            within_4ms_budget: duration_ms <= TARGET_FRAME_BUDGET_MS,
        });
    }

    let ema_gpu_ms = match previous_ema_ms {
        Some(prev) => prev * 0.85 + total_ms * 0.15,
        None => total_ms,
    };

    GpuFrameTimingReport {
        hardware_timestamps_active: period > 0.0,
        timestamp_period_ns,
        total_gpu_ms: total_ms,
        ema_gpu_ms,
        within_4ms_budget: total_ms <= TARGET_FRAME_BUDGET_MS,
        passes,
    }
}

#[cfg(feature = "gpu")]
pub struct GpuTimestampProfiler {
    max_passes: u32,
    supported: bool,
    query_set: Option<etalon::QuerySet>,
    resolve_buffer: Option<etalon::Buffer>,
    readback_buffer: Option<etalon::Buffer>,
    recorded_labels: Vec<String>,
    ema_gpu_ms: Option<f64>,
}

#[cfg(feature = "gpu")]
impl GpuTimestampProfiler {
    pub fn new(device: &etalon::Device, max_passes: u32) -> Self {
        let clamped_passes = max_passes.clamp(1, 256);
        let query_count = clamped_passes * 2;
        let byte_size = (query_count as u64) * 8;
        let supported = device
            .features()
            .contains(etalon::Features::TIMESTAMP_QUERY);

        if !supported {
            return Self {
                max_passes: clamped_passes,
                supported: false,
                query_set: None,
                resolve_buffer: None,
                readback_buffer: None,
                recorded_labels: Vec::new(),
                ema_gpu_ms: None,
            };
        }

        let query_set = device.create_query_set(&etalon::QuerySetDescriptor {
            label: Some("etalon_gpu_timestamp_query_set"),
            ty: etalon::QueryType::Timestamp,
            count: query_count,
        });

        let resolve_buffer = device.create_buffer(&etalon::BufferDescriptor {
            label: Some("etalon_gpu_timestamp_resolve"),
            size: byte_size,
            usage: etalon::BufferUsages::QUERY_RESOLVE | etalon::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let readback_buffer = device.create_buffer(&etalon::BufferDescriptor {
            label: Some("etalon_gpu_timestamp_readback"),
            size: byte_size,
            usage: etalon::BufferUsages::MAP_READ | etalon::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        Self {
            max_passes: clamped_passes,
            supported: true,
            query_set: Some(query_set),
            resolve_buffer: Some(resolve_buffer),
            readback_buffer: Some(readback_buffer),
            recorded_labels: Vec::with_capacity(clamped_passes as usize),
            ema_gpu_ms: None,
        }
    }

    pub fn is_supported(&self) -> bool {
        self.supported
    }

    pub fn readback_buffer(&self) -> Option<&etalon::Buffer> {
        self.readback_buffer.as_ref()
    }

    pub fn recorded_pass_count(&self) -> usize {
        self.recorded_labels.len()
    }

    pub fn begin_frame(&mut self) {
        self.recorded_labels.clear();
    }

    pub fn allocate_render_pass_writes(
        &mut self,
        pass_label: impl Into<String>,
    ) -> Option<etalon::RenderPassTimestampWrites<'_>> {
        if !self.supported || (self.recorded_labels.len() as u32) >= self.max_passes {
            return None;
        }
        let slot = (self.recorded_labels.len() as u32) * 2;
        self.recorded_labels.push(pass_label.into());
        let qs = self.query_set.as_ref()?;
        Some(etalon::RenderPassTimestampWrites {
            query_set: qs,
            beginning_of_pass_write_index: Some(slot),
            end_of_pass_write_index: Some(slot + 1),
        })
    }

    pub fn allocate_compute_pass_writes(
        &mut self,
        pass_label: impl Into<String>,
    ) -> Option<etalon::ComputePassTimestampWrites<'_>> {
        if !self.supported || (self.recorded_labels.len() as u32) >= self.max_passes {
            return None;
        }
        let slot = (self.recorded_labels.len() as u32) * 2;
        self.recorded_labels.push(pass_label.into());
        let qs = self.query_set.as_ref()?;
        Some(etalon::ComputePassTimestampWrites {
            query_set: qs,
            beginning_of_pass_write_index: Some(slot),
            end_of_pass_write_index: Some(slot + 1),
        })
    }

    pub fn encode_resolve(&self, encoder: &mut etalon::CommandEncoder) {
        if !self.supported || self.recorded_labels.is_empty() {
            return;
        }
        let (Some(qs), Some(resolve_buf), Some(readback_buf)) = (
            self.query_set.as_ref(),
            self.resolve_buffer.as_ref(),
            self.readback_buffer.as_ref(),
        ) else {
            return;
        };
        let count = (self.recorded_labels.len() as u32) * 2;
        let bytes = (count as u64) * 8;
        encoder.resolve_query_set(qs, 0..count, resolve_buf, 0);
        encoder.copy_buffer_to_buffer(resolve_buf, 0, readback_buf, 0, bytes);
    }

    pub fn decode_resolved_ticks(
        &mut self,
        raw_ticks: &[u64],
        queue: &etalon::Queue,
    ) -> GpuFrameTimingReport {
        let period = queue.get_timestamp_period();
        let report = decode_timestamp_pairs_to_report(
            &self.recorded_labels,
            raw_ticks,
            period,
            self.ema_gpu_ms,
        );
        self.ema_gpu_ms = Some(report.ema_gpu_ms);
        report
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timestamp_pair_decoder_tracks_sub_4ms_budget_and_ema() {
        let labels = vec!["sky_raymarch".to_string(), "cook_torrance_pbr".to_string()];
        let ticks = [1_000_000u64, 1_850_000u64, 2_000_000u64, 3_400_000u64];
        let r1 = decode_timestamp_pairs_to_report(&labels, &ticks, 1.0, None);
        assert!(r1.hardware_timestamps_active);
        assert_eq!(r1.passes.len(), 2);
        assert!((r1.passes[0].duration_ms - 0.85).abs() < 1.0e-6);
        assert!((r1.passes[1].duration_ms - 1.40).abs() < 1.0e-6);
        assert!((r1.total_gpu_ms - 2.25).abs() < 1.0e-6);
        assert!(r1.within_4ms_budget);

        let spike_ticks = [0u64, 5_000_000u64, 5_000_000u64, 6_000_000u64];
        let r2 = decode_timestamp_pairs_to_report(&labels, &spike_ticks, 1.0, Some(r1.ema_gpu_ms));
        assert!(!r2.within_4ms_budget);
        assert!(r2.ema_gpu_ms > 2.25 && r2.ema_gpu_ms < 6.0);
    }
}
