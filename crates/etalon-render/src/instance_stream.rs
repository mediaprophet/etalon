//! Bounded per-instance transform storage for indexed mesh batches.

use crate::instance_culling::GpuInstanceRecord;
use etalon::util::DeviceExt;

pub const MAX_MESH_INSTANCES: usize = crate::instance_culling::MAX_GPU_MESH_INSTANCES;
pub const MAX_COALESCED_DIRTY_RANGES: usize = 32;
pub const MAX_WORLD_FOREST_INSTANCES: u32 = 16_777_216;
pub const QAP_ENTRY_ALIGN: u64 = 64;
pub const TIER_A_SSBO_PAGE_BYTES: u64 = 128 * 1024 * 1024;
pub const TIER_B_SSBO_PAGE_BYTES: u64 = 64 * 1024 * 1024;
pub const TIER_C_TEXTURE_DIM: u32 = 4096;
pub const RGBA32UI_TEXEL_BYTES: u64 = 16;
pub const TIER_C_TEXTURE_PAGE_BYTES: u64 =
    (TIER_C_TEXTURE_DIM as u64) * (TIER_C_TEXTURE_DIM as u64) * RGBA32UI_TEXEL_BYTES;
const DIRTY_RANGE_SCRATCH_CAP: usize = 256;

/// Aligns `bytes` upward to the 64-byte `QAP_ENTRY_ALIGN` boundary.
#[inline]
pub const fn align_up_qap(bytes: u64) -> u64 {
    let mask = QAP_ENTRY_ALIGN - 1;
    bytes.saturating_add(mask) & !mask
}

/// Runtime instance-buffer tier selecting page backing and byte budget.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RuntimeInstanceTier {
    /// Desktop Vulkan / modern native adapters: 128 MiB SSBO pages.
    TierADesktopVulkan = 0,
    /// Standard WebGPU adapters: 64 MiB SSBO pages.
    TierBWebGpu = 1,
    /// WebGL2 / downlevel adapters: 4096 x 4096 RGBA32UI 2D texture pages.
    TierCWebGl2Rgba32UiTexture = 2,
}

impl RuntimeInstanceTier {
    /// Per-page byte budget for this runtime tier (64-byte `QAP_ENTRY_ALIGN` aligned).
    #[inline]
    pub const fn page_byte_budget(self) -> u64 {
        match self {
            Self::TierADesktopVulkan => TIER_A_SSBO_PAGE_BYTES,
            Self::TierBWebGpu => TIER_B_SSBO_PAGE_BYTES,
            Self::TierCWebGl2Rgba32UiTexture => TIER_C_TEXTURE_PAGE_BYTES,
        }
    }

    /// Returns `true` when instance storage is emulated via 2D `RGBA32UI` textures.
    #[inline]
    pub const fn is_texture_emulated(self) -> bool {
        matches!(self, Self::TierCWebGl2Rgba32UiTexture)
    }

    /// Backing 2D texture dimensions for `TierCWebGl2Rgba32UiTexture`, or `None` for SSBO tiers.
    #[inline]
    pub const fn texture_dimensions(self) -> Option<(u32, u32)> {
        match self {
            Self::TierCWebGl2Rgba32UiTexture => Some((TIER_C_TEXTURE_DIM, TIER_C_TEXTURE_DIM)),
            Self::TierADesktopVulkan | Self::TierBWebGpu => None,
        }
    }
}

/// Resolved zero-heap location of an instance inside a paged instance stream.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InstancePageAddress {
    pub page_index: u32,
    pub slot_in_page: u32,
    pub byte_offset_in_page: u64,
    pub texel_x: u32,
    pub texel_y: u32,
}

/// Zero-heap page geometry for up to `MAX_WORLD_FOREST_INSTANCES` (16M) instances.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PagedInstanceLayout {
    pub tier: RuntimeInstanceTier,
    pub total_instances: u32,
    pub record_stride_bytes: u64,
    pub page_byte_budget: u64,
    pub aligned_page_bytes: u64,
    pub instances_per_page: u32,
    pub page_count: u32,
    pub last_page_instances: u32,
    pub last_page_bytes: u64,
    pub texture_width: u32,
    pub texture_height: u32,
    pub texels_per_record: u32,
}

impl PagedInstanceLayout {
    /// Computes 64-byte `QAP_ENTRY_ALIGN`-aligned page geometry for `GpuInstanceRecord` streams.
    pub fn for_tier(
        tier: RuntimeInstanceTier,
        total_instances: u32,
    ) -> Result<Self, MeshInstanceUploadError> {
        Self::for_tier_with_stride(
            tier,
            total_instances,
            std::mem::size_of::<GpuInstanceRecord>() as u64,
        )
    }

    /// Computes 64-byte `QAP_ENTRY_ALIGN`-aligned page geometry for an explicit record byte stride.
    pub fn for_tier_with_stride(
        tier: RuntimeInstanceTier,
        total_instances: u32,
        record_stride_bytes: u64,
    ) -> Result<Self, MeshInstanceUploadError> {
        if total_instances > MAX_WORLD_FOREST_INSTANCES {
            return Err(MeshInstanceUploadError::TooManyInstances {
                count: total_instances as usize,
                maximum: MAX_WORLD_FOREST_INSTANCES as usize,
            });
        }
        if record_stride_bytes == 0 {
            return Err(MeshInstanceUploadError::BufferSizeOverflow);
        }

        let page_byte_budget = tier.page_byte_budget();
        let (
            instances_per_page,
            aligned_page_bytes,
            texture_width,
            texture_height,
            texels_per_record,
        ) = match tier {
            RuntimeInstanceTier::TierADesktopVulkan | RuntimeInstanceTier::TierBWebGpu => {
                let per_page_u64 = page_byte_budget / record_stride_bytes;
                let per_page = u32::try_from(per_page_u64)
                    .map_err(|_| MeshInstanceUploadError::BufferSizeOverflow)?;
                if per_page == 0 {
                    return Err(MeshInstanceUploadError::BufferSizeOverflow);
                }
                let raw_bytes = (per_page as u64)
                    .checked_mul(record_stride_bytes)
                    .ok_or(MeshInstanceUploadError::BufferSizeOverflow)?;
                (per_page, align_up_qap(raw_bytes), 0, 0, 0)
            }
            RuntimeInstanceTier::TierCWebGl2Rgba32UiTexture => {
                let texels_per_rec_u64 = record_stride_bytes.div_ceil(RGBA32UI_TEXEL_BYTES);
                let texels_per_rec = u32::try_from(texels_per_rec_u64)
                    .map_err(|_| MeshInstanceUploadError::BufferSizeOverflow)?;
                let total_texels = (TIER_C_TEXTURE_DIM as u64) * (TIER_C_TEXTURE_DIM as u64);
                let per_page_u64 = total_texels / texels_per_rec_u64;
                let per_page = u32::try_from(per_page_u64)
                    .map_err(|_| MeshInstanceUploadError::BufferSizeOverflow)?;
                if per_page == 0 {
                    return Err(MeshInstanceUploadError::BufferSizeOverflow);
                }
                (
                    per_page,
                    align_up_qap(page_byte_budget),
                    TIER_C_TEXTURE_DIM,
                    TIER_C_TEXTURE_DIM,
                    texels_per_rec,
                )
            }
        };

        let (page_count, last_page_instances, last_page_bytes) = if total_instances == 0 {
            (0, 0, 0)
        } else {
            let pages = total_instances.div_ceil(instances_per_page);
            let rem = total_instances % instances_per_page;
            let last_instances = if rem == 0 { instances_per_page } else { rem };
            let last_raw = match tier {
                RuntimeInstanceTier::TierADesktopVulkan | RuntimeInstanceTier::TierBWebGpu => {
                    (last_instances as u64)
                        .checked_mul(record_stride_bytes)
                        .ok_or(MeshInstanceUploadError::BufferSizeOverflow)?
                }
                RuntimeInstanceTier::TierCWebGl2Rgba32UiTexture => (last_instances as u64)
                    .checked_mul(texels_per_record as u64)
                    .and_then(|t| t.checked_mul(RGBA32UI_TEXEL_BYTES))
                    .ok_or(MeshInstanceUploadError::BufferSizeOverflow)?,
            };
            (pages, last_instances, align_up_qap(last_raw))
        };

        Ok(Self {
            tier,
            total_instances,
            record_stride_bytes,
            page_byte_budget,
            aligned_page_bytes,
            instances_per_page,
            page_count,
            last_page_instances,
            last_page_bytes,
            texture_width,
            texture_height,
            texels_per_record,
        })
    }

    /// Resolves `instance_index` into its page index, byte offset, and optional 2D texel coordinate.
    #[inline]
    pub const fn resolve_instance(&self, instance_index: u32) -> Option<InstancePageAddress> {
        if instance_index >= self.total_instances || self.instances_per_page == 0 {
            return None;
        }
        let page_index = instance_index / self.instances_per_page;
        let slot_in_page = instance_index % self.instances_per_page;
        match self.tier {
            RuntimeInstanceTier::TierADesktopVulkan | RuntimeInstanceTier::TierBWebGpu => {
                Some(InstancePageAddress {
                    page_index,
                    slot_in_page,
                    byte_offset_in_page: (slot_in_page as u64) * self.record_stride_bytes,
                    texel_x: 0,
                    texel_y: 0,
                })
            }
            RuntimeInstanceTier::TierCWebGl2Rgba32UiTexture => {
                let linear_texel = (slot_in_page as u64) * (self.texels_per_record as u64);
                let width = TIER_C_TEXTURE_DIM as u64;
                Some(InstancePageAddress {
                    page_index,
                    slot_in_page,
                    byte_offset_in_page: linear_texel * RGBA32UI_TEXEL_BYTES,
                    texel_x: (linear_texel % width) as u32,
                    texel_y: (linear_texel / width) as u32,
                })
            }
        }
    }

    /// Number of active instances stored in `page_index`.
    #[inline]
    pub const fn page_instances(&self, page_index: u32) -> u32 {
        if page_index >= self.page_count {
            0
        } else if page_index + 1 == self.page_count {
            self.last_page_instances
        } else {
            self.instances_per_page
        }
    }

    /// 64-byte `QAP_ENTRY_ALIGN`-aligned byte footprint for `page_index`.
    #[inline]
    pub const fn page_aligned_bytes(&self, page_index: u32) -> u64 {
        if page_index >= self.page_count {
            0
        } else if page_index + 1 == self.page_count {
            self.last_page_bytes
        } else {
            self.aligned_page_bytes
        }
    }
}

/// Zero-heap async pipeline warmup state machine for frame-1 proxy hull rendering while
/// parallax ray-march and spectral resolve shaders compile asynchronously.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AsyncPipelineWarmupState {
    #[default]
    ColdHullFallback = 0,
    CompilingRayMarch = 1,
    ReadyFullPipeline = 2,
}

impl AsyncPipelineWarmupState {
    /// Starts in the cold proxy-hull fallback state.
    #[inline]
    pub const fn new() -> Self {
        Self::ColdHullFallback
    }

    /// Advances `ColdHullFallback` -> `CompilingRayMarch` when async shader compilation begins.
    #[inline]
    pub const fn begin_compiling(self) -> Self {
        match self {
            Self::ColdHullFallback => Self::CompilingRayMarch,
            Self::CompilingRayMarch => Self::CompilingRayMarch,
            Self::ReadyFullPipeline => Self::ReadyFullPipeline,
        }
    }

    /// Advances `CompilingRayMarch` -> `ReadyFullPipeline` once async shader compilation completes.
    #[inline]
    pub const fn complete_compile(self) -> Self {
        match self {
            Self::ColdHullFallback => Self::ColdHullFallback,
            Self::CompilingRayMarch => Self::ReadyFullPipeline,
            Self::ReadyFullPipeline => Self::ReadyFullPipeline,
        }
    }

    /// Validates an explicit forward transition (`ColdHullFallback -> CompilingRayMarch -> ReadyFullPipeline`).
    #[inline]
    pub const fn try_transition(self, target: Self) -> Result<Self, Self> {
        match (self, target) {
            (Self::ColdHullFallback, Self::ColdHullFallback)
            | (Self::ColdHullFallback, Self::CompilingRayMarch)
            | (Self::CompilingRayMarch, Self::CompilingRayMarch)
            | (Self::CompilingRayMarch, Self::ReadyFullPipeline)
            | (Self::ReadyFullPipeline, Self::ReadyFullPipeline) => Ok(target),
            _ => Err(self),
        }
    }

    /// Resets back to `ColdHullFallback` (for example after GPU device loss).
    #[inline]
    pub const fn reset(self) -> Self {
        Self::ColdHullFallback
    }

    /// Returns `true` when the frame must draw the fast proxy hull fallback.
    #[inline]
    pub const fn uses_proxy_hull(self) -> bool {
        !matches!(self, Self::ReadyFullPipeline)
    }

    /// Returns `true` when full parallax ray-march and spectral resolve pipelines are ready.
    #[inline]
    pub const fn allows_full_ray_march(self) -> bool {
        matches!(self, Self::ReadyFullPipeline)
    }
}

/// Fixed-layout, zero-heap frame tracker wrapping [`AsyncPipelineWarmupState`].
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AsyncPipelineWarmupDriver {
    pub state: AsyncPipelineWarmupState,
    pub proxy_frames_drawn: u32,
    pub compile_poll_ticks: u32,
}

impl AsyncPipelineWarmupDriver {
    /// Creates a cold warmup driver in `ColdHullFallback`.
    #[inline]
    pub const fn new() -> Self {
        Self {
            state: AsyncPipelineWarmupState::ColdHullFallback,
            proxy_frames_drawn: 0,
            compile_poll_ticks: 0,
        }
    }

    /// Advances one frame without heap allocation, returning the active pipeline state for this frame.
    #[inline]
    pub fn step_frame(
        &mut self,
        compile_started: bool,
        compile_finished: bool,
    ) -> AsyncPipelineWarmupState {
        match self.state {
            AsyncPipelineWarmupState::ColdHullFallback => {
                self.proxy_frames_drawn = self.proxy_frames_drawn.saturating_add(1);
                if compile_started {
                    self.state = self.state.begin_compiling();
                }
            }
            AsyncPipelineWarmupState::CompilingRayMarch => {
                self.compile_poll_ticks = self.compile_poll_ticks.saturating_add(1);
                if compile_finished {
                    self.state = self.state.complete_compile();
                } else {
                    self.proxy_frames_drawn = self.proxy_frames_drawn.saturating_add(1);
                }
            }
            AsyncPipelineWarmupState::ReadyFullPipeline => {}
        }
        self.state
    }
}

/// Fixed-size descriptor for one compressed impostor/standpoint slice upload.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CompressedSliceUploadJob {
    pub atlas_id: u32,
    pub slice_index: u32,
    pub mip_level: u32,
    pub width: u32,
    pub height: u32,
    pub payload_offset: u32,
    pub payload_bytes: u32,
    pub bytes_per_row: u32,
    pub rows_per_image: u32,
}

/// Fixed-capacity, zero-heap ring queue draining at most `max_slices_per_frame`
/// (default `2`) compressed texture slices per frame for `queue.write_texture`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ThrottledSliceUploadRing<const CAP: usize = 64> {
    slots: [CompressedSliceUploadJob; CAP],
    head: usize,
    len: usize,
    max_slices_per_frame: usize,
}

impl<const CAP: usize> Default for ThrottledSliceUploadRing<CAP> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<const CAP: usize> ThrottledSliceUploadRing<CAP> {
    /// Default per-frame upload cap to prevent main-thread texture upload stalls.
    pub const DEFAULT_MAX_SLICES_PER_FRAME: usize = 2;

    /// Creates an empty ring with `max_slices_per_frame = 2`.
    #[inline]
    pub const fn new() -> Self {
        Self::with_max_slices_per_frame(Self::DEFAULT_MAX_SLICES_PER_FRAME)
    }

    /// Creates an empty ring with an explicit per-frame slice cap.
    #[inline]
    pub const fn with_max_slices_per_frame(max_slices_per_frame: usize) -> Self {
        Self {
            slots: [CompressedSliceUploadJob {
                atlas_id: 0,
                slice_index: 0,
                mip_level: 0,
                width: 0,
                height: 0,
                payload_offset: 0,
                payload_bytes: 0,
                bytes_per_row: 0,
                rows_per_image: 0,
            }; CAP],
            head: 0,
            len: 0,
            max_slices_per_frame,
        }
    }

    /// Fixed ring capacity.
    #[inline]
    pub const fn capacity(&self) -> usize {
        CAP
    }

    /// Queued slice count.
    #[inline]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` when no slices are queued.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns `true` when the ring cannot accept additional slices.
    #[inline]
    pub const fn is_full(&self) -> bool {
        self.len >= CAP
    }

    /// Configured maximum slices drained per frame.
    #[inline]
    pub const fn max_slices_per_frame(&self) -> usize {
        self.max_slices_per_frame
    }

    /// Updates the maximum slices drained per frame.
    #[inline]
    pub fn set_max_slices_per_frame(&mut self, max_slices_per_frame: usize) {
        self.max_slices_per_frame = max_slices_per_frame;
    }

    /// Enqueues one compressed slice upload without heap allocation.
    #[inline]
    pub fn push(&mut self, job: CompressedSliceUploadJob) -> Result<(), CompressedSliceUploadJob> {
        if CAP == 0 || self.len >= CAP {
            return Err(job);
        }
        let tail = (self.head + self.len) % CAP;
        self.slots[tail] = job;
        self.len += 1;
        Ok(())
    }

    /// Pops the oldest queued slice upload, if any.
    #[inline]
    pub fn pop_one(&mut self) -> Option<CompressedSliceUploadJob> {
        if CAP == 0 || self.len == 0 {
            return None;
        }
        let job = self.slots[self.head];
        self.head = (self.head + 1) % CAP;
        self.len -= 1;
        Some(job)
    }

    /// Pops at most `self.max_slices_per_frame` slices into caller-owned `out`.
    #[inline]
    pub fn pop_frame_batch(&mut self, out: &mut [CompressedSliceUploadJob]) -> usize {
        let count = self.len.min(self.max_slices_per_frame).min(out.len());
        for slot in out.iter_mut().take(count) {
            if let Some(job) = self.pop_one() {
                *slot = job;
            }
        }
        count
    }

    /// Drains at most `self.max_slices_per_frame` slices through `upload`.
    #[inline]
    pub fn drain_frame_with<F>(&mut self, mut upload: F) -> usize
    where
        F: FnMut(CompressedSliceUploadJob),
    {
        let count = self.len.min(self.max_slices_per_frame);
        let mut drained = 0usize;
        while drained < count {
            let Some(job) = self.pop_one() else {
                break;
            };
            upload(job);
            drained += 1;
        }
        drained
    }

    /// Drains at most `self.max_slices_per_frame` slices and submits `queue.write_texture`.
    pub fn upload_frame_slices(
        &mut self,
        queue: &etalon::Queue,
        texture: &etalon::Texture,
        compressed_staging: &[u8],
    ) -> usize {
        let count = self.len.min(self.max_slices_per_frame);
        let mut uploaded = 0usize;
        while uploaded < count {
            let Some(job) = self.pop_one() else {
                break;
            };
            let start = job.payload_offset as usize;
            let Some(end) = start.checked_add(job.payload_bytes as usize) else {
                continue;
            };
            let Some(slice_bytes) = compressed_staging.get(start..end) else {
                continue;
            };
            queue.write_texture(
                etalon::TexelCopyTextureInfo {
                    texture,
                    mip_level: job.mip_level,
                    origin: etalon::Origin3d {
                        x: 0,
                        y: 0,
                        z: job.slice_index,
                    },
                    aspect: etalon::TextureAspect::All,
                },
                slice_bytes,
                etalon::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(job.bytes_per_row),
                    rows_per_image: Some(job.rows_per_image),
                },
                etalon::Extent3d {
                    width: job.width,
                    height: job.height,
                    depth_or_array_layers: 1,
                },
            );
            uploaded += 1;
        }
        uploaded
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DirtyInstanceRange {
    pub start: u32,
    pub count: u32,
}

impl DirtyInstanceRange {
    /// Creates a dirty instance range starting at `start` covering `count` records.
    #[inline]
    pub const fn new(start: u32, count: u32) -> Self {
        Self { start, count }
    }

    /// Checked exclusive end index (`start + count`).
    #[inline]
    pub const fn end(self) -> Option<u32> {
        self.start.checked_add(self.count)
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DirtyUploadPolicy {
    /// Merge adjacent dirty ranges separated by at most `max_gap_records` clean records.
    pub max_gap_records: u32,
    /// When coalesced dirty records * 100 >= total_records * full_upload_percent, emit a single full upload.
    pub full_upload_percent: u8,
}

impl Default for DirtyUploadPolicy {
    fn default() -> Self {
        Self {
            max_gap_records: 4,
            full_upload_percent: 65,
        }
    }
}

/// Validates and coalesces `ranges` into `out` in deterministic ascending order without heap allocation.
///
/// - Rejects `total_records > MAX_MESH_INSTANCES` with [`MeshInstanceUploadError::TooManyInstances`].
/// - Rejects any range where `start + count > total_records` (or `u32` overflow) with
///   [`MeshInstanceUploadError::BufferSizeOverflow`].
/// - Ignores empty ranges (`count == 0`).
/// - Sorts and merges overlapping or nearby ranges (`next.start <= cur_end + policy.max_gap_records`)
///   on a fixed stack buffer.
/// - Collapses into a single `[0..total_records]` upload when the coalesced range count exceeds
///   [`MAX_COALESCED_DIRTY_RANGES`] or when `covered_records * 100 >= total_records * policy.full_upload_percent`.
pub fn coalesce_dirty_ranges(
    ranges: &[DirtyInstanceRange],
    total_records: u32,
    policy: DirtyUploadPolicy,
    out: &mut [DirtyInstanceRange; MAX_COALESCED_DIRTY_RANGES],
) -> Result<usize, MeshInstanceUploadError> {
    if (total_records as usize) > MAX_MESH_INSTANCES {
        return Err(MeshInstanceUploadError::TooManyInstances {
            count: total_records as usize,
            maximum: MAX_MESH_INSTANCES,
        });
    }
    for range in ranges {
        let end = range
            .end()
            .ok_or(MeshInstanceUploadError::BufferSizeOverflow)?;
        if end > total_records {
            return Err(MeshInstanceUploadError::BufferSizeOverflow);
        }
    }
    if total_records == 0 {
        return Ok(0);
    }

    let mut scratch = [DirtyInstanceRange::new(0, 0); DIRTY_RANGE_SCRATCH_CAP];
    let mut len = 0usize;
    let mut overflowed_scratch = false;
    let gap = policy.max_gap_records as u64;

    for &range in ranges {
        if range.count == 0 {
            continue;
        }
        if len == DIRTY_RANGE_SCRATCH_CAP {
            overflowed_scratch = true;
            break;
        }
        // Binary search insertion point by `start` to maintain sorted order on the stack.
        let mut lo = 0usize;
        let mut hi = len;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if scratch[mid].start <= range.start {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        let mut idx = len;
        while idx > lo {
            scratch[idx] = scratch[idx - 1];
            idx -= 1;
        }
        scratch[lo] = range;
        len += 1;

        // Coalesce overlapping and gap-adjacent intervals in-place.
        let mut write = 0usize;
        for read in 1..len {
            let cur = scratch[write];
            let next = scratch[read];
            let cur_end = cur.start as u64 + cur.count as u64;
            let next_start = next.start as u64;
            let next_end = next_start + next.count as u64;
            if next_start <= cur_end.saturating_add(gap) {
                let merged_end = cur_end.max(next_end) as u32;
                scratch[write] = DirtyInstanceRange {
                    start: cur.start,
                    count: merged_end - cur.start,
                };
            } else {
                write += 1;
                scratch[write] = next;
            }
        }
        len = write + 1;
    }

    if !overflowed_scratch && len == 0 {
        return Ok(0);
    }
    if overflowed_scratch || len > MAX_COALESCED_DIRTY_RANGES {
        out[0] = DirtyInstanceRange {
            start: 0,
            count: total_records,
        };
        return Ok(1);
    }

    let covered_records: u64 = scratch[..len].iter().map(|r| r.count as u64).sum();
    if covered_records.saturating_mul(100)
        >= (total_records as u64).saturating_mul(policy.full_upload_percent as u64)
    {
        out[0] = DirtyInstanceRange {
            start: 0,
            count: total_records,
        };
        return Ok(1);
    }

    out[..len].copy_from_slice(&scratch[..len]);
    Ok(len)
}

/// Validates [`supports_affine_transform`] only for records inside `coalesced_ranges`.
pub fn validate_dirty_ranges_packed(
    packed_records: &[u8],
    coalesced_ranges: &[DirtyInstanceRange],
) -> Result<(), MeshInstanceUploadError> {
    let record_size = std::mem::size_of::<GpuInstanceRecord>();
    if packed_records.len() % record_size != 0 {
        return Err(MeshInstanceUploadError::InvalidTransform { index: 0 });
    }
    let records = packed_records.len() / record_size;
    if records > MAX_MESH_INSTANCES {
        return Err(MeshInstanceUploadError::TooManyInstances {
            count: records,
            maximum: MAX_MESH_INSTANCES,
        });
    }
    let total_records =
        u32::try_from(records).map_err(|_| MeshInstanceUploadError::BufferSizeOverflow)?;
    for range in coalesced_ranges {
        let end = range
            .end()
            .ok_or(MeshInstanceUploadError::BufferSizeOverflow)?;
        if end > total_records {
            return Err(MeshInstanceUploadError::BufferSizeOverflow);
        }
        for index in (range.start as usize)..(end as usize) {
            let byte_offset = index * record_size;
            let bytes = &packed_records[byte_offset..byte_offset + record_size];
            let record = bytemuck::pod_read_unaligned::<GpuInstanceRecord>(bytes);
            if !supports_affine_transform(&record) {
                return Err(MeshInstanceUploadError::InvalidTransform { index });
            }
        }
    }
    Ok(())
}
const IDENTITY: [[f32; 4]; 4] = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];
const IDENTITY3: [[f32; 4]; 3] = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
];
const DEFAULT_INSTANCE: GpuInstanceRecord = GpuInstanceRecord {
    world_from_local: IDENTITY,
    normal_from_local: IDENTITY3,
    semantic_id_words: [0; 2],
    orientation_sign: 1.0,
    _padding: 0,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MeshInstanceUploadError {
    TooManyInstances { count: usize, maximum: usize },
    InvalidTransform { index: usize },
    TransparentInstancesRequireSortedSubmission,
    ReservationRefused,
    BufferSizeOverflow,
}

pub struct GpuInstanceStream<R> {
    buffer: etalon::Buffer,
    bind_group: etalon::BindGroup,
    _reservation: R,
    capacity: usize,
    count: u32,
}

impl<R> GpuInstanceStream<R> {
    /// Creates with the given state.
    pub fn new(
        device: &etalon::Device,
        layout: &etalon::BindGroupLayout,
        reserve: impl FnOnce(u64) -> Option<R>,
    ) -> Result<Self, MeshInstanceUploadError> {
        let bytes = std::mem::size_of::<GpuInstanceRecord>() as u64;
        let reservation = reserve(bytes).ok_or(MeshInstanceUploadError::ReservationRefused)?;
        let buffer = device.create_buffer_init(&etalon::util::BufferInitDescriptor {
            label: Some("portal-mesh-instances"),
            contents: bytemuck::bytes_of(&DEFAULT_INSTANCE),
            usage: etalon::BufferUsages::STORAGE | etalon::BufferUsages::COPY_DST,
        });
        let bind_group = bind_group(device, layout, &buffer);
        Ok(Self {
            buffer,
            bind_group,
            _reservation: reservation,
            capacity: 1,
            count: 1,
        })
    }

    /// `replace_packed`.
    pub fn replace_packed(
        &mut self,
        device: &etalon::Device,
        queue: &etalon::Queue,
        layout: &etalon::BindGroupLayout,
        packed_records: &[u8],
        reserve: impl FnOnce(u64) -> Option<R>,
    ) -> Result<(), MeshInstanceUploadError> {
        let record_size = std::mem::size_of::<GpuInstanceRecord>();
        if packed_records.len() % record_size != 0 {
            return Err(MeshInstanceUploadError::InvalidTransform { index: 0 });
        }
        let records = packed_records.len() / record_size;
        if records > MAX_MESH_INSTANCES {
            return Err(MeshInstanceUploadError::TooManyInstances {
                count: records,
                maximum: MAX_MESH_INSTANCES,
            });
        }
        for (index, bytes) in packed_records.chunks_exact(record_size).enumerate() {
            let record = bytemuck::pod_read_unaligned::<GpuInstanceRecord>(bytes);
            if !supports_affine_transform(&record) {
                return Err(MeshInstanceUploadError::InvalidTransform { index });
            }
        }

        let (upload, count) = if records == 0 {
            (bytemuck::bytes_of(&DEFAULT_INSTANCE), 1_u32)
        } else {
            (
                packed_records,
                u32::try_from(records).map_err(|_| MeshInstanceUploadError::BufferSizeOverflow)?,
            )
        };
        let required = upload.len() / record_size;
        if required <= self.capacity {
            queue.write_buffer(&self.buffer, 0, upload);
            self.count = count;
            return Ok(());
        }

        // Grow geometrically but never beyond the declared 10k-instance workload. Reserve the
        // replacement while the old stream remains valid; if admission fails, current draws stay
        // intact and the caller receives a deterministic refusal.
        let capacity = required
            .checked_next_power_of_two()
            .unwrap_or(MAX_MESH_INSTANCES)
            .min(MAX_MESH_INSTANCES);
        let buffer_bytes = (capacity as u64)
            .checked_mul(record_size as u64)
            .ok_or(MeshInstanceUploadError::BufferSizeOverflow)?;
        let reservation =
            reserve(buffer_bytes).ok_or(MeshInstanceUploadError::ReservationRefused)?;
        let buffer = device.create_buffer(&etalon::BufferDescriptor {
            label: Some("portal-mesh-instances-grown"),
            size: buffer_bytes,
            usage: etalon::BufferUsages::STORAGE | etalon::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&buffer, 0, upload);
        let bind_group = bind_group(device, layout, &buffer);
        self.buffer = buffer;
        self.bind_group = bind_group;
        self._reservation = reservation;
        self.capacity = capacity;
        self.count = count;
        Ok(())
    }

    /// Replace the camera-visible stream. Unlike the source stream, zero visible records means
    /// no indexed instances should be drawn (an empty source stream still means legacy identity).
    pub fn replace_culled_packed(
        &mut self,
        device: &etalon::Device,
        queue: &etalon::Queue,
        layout: &etalon::BindGroupLayout,
        packed_records: &[u8],
        reserve: impl FnOnce(u64) -> Option<R>,
    ) -> Result<(), MeshInstanceUploadError> {
        if packed_records.is_empty() {
            self.count = 0;
            return Ok(());
        }
        self.replace_packed(device, queue, layout, packed_records, reserve)
    }

    /// Updates only the coalesced dirty subranges of an already-sized instance stream.
    ///
    /// When `records > self.capacity` or `self.count != records as u32`, delegates to
    /// [`Self::replace_packed`] and returns `Ok(1)`. Otherwise, coalesces `dirty_ranges` via
    /// [`coalesce_dirty_ranges`], validates [`supports_affine_transform`] only for records inside
    /// the coalesced ranges, and issues one `queue.write_buffer` per coalesced range, returning
    /// the number of `write_buffer` calls issued.
    pub fn update_dirty_ranges_packed(
        &mut self,
        device: &etalon::Device,
        queue: &etalon::Queue,
        layout: &etalon::BindGroupLayout,
        packed_records: &[u8],
        dirty_ranges: &[DirtyInstanceRange],
        policy: DirtyUploadPolicy,
        reserve: impl FnOnce(u64) -> Option<R>,
    ) -> Result<usize, MeshInstanceUploadError> {
        let record_size = std::mem::size_of::<GpuInstanceRecord>();
        if packed_records.len() % record_size != 0 {
            return Err(MeshInstanceUploadError::InvalidTransform { index: 0 });
        }
        let records = packed_records.len() / record_size;
        if records > MAX_MESH_INSTANCES {
            return Err(MeshInstanceUploadError::TooManyInstances {
                count: records,
                maximum: MAX_MESH_INSTANCES,
            });
        }
        let total_records =
            u32::try_from(records).map_err(|_| MeshInstanceUploadError::BufferSizeOverflow)?;

        if records > self.capacity || self.count != total_records {
            for range in dirty_ranges {
                let end = range
                    .end()
                    .ok_or(MeshInstanceUploadError::BufferSizeOverflow)?;
                if end > total_records {
                    return Err(MeshInstanceUploadError::BufferSizeOverflow);
                }
            }
            self.replace_packed(device, queue, layout, packed_records, reserve)?;
            return Ok(1);
        }

        let mut coalesced = [DirtyInstanceRange::new(0, 0); MAX_COALESCED_DIRTY_RANGES];
        let range_count =
            coalesce_dirty_ranges(dirty_ranges, total_records, policy, &mut coalesced)?;
        validate_dirty_ranges_packed(packed_records, &coalesced[..range_count])?;

        for range in &coalesced[..range_count] {
            let byte_offset = (range.start as usize)
                .checked_mul(record_size)
                .ok_or(MeshInstanceUploadError::BufferSizeOverflow)?;
            let byte_len = (range.count as usize)
                .checked_mul(record_size)
                .ok_or(MeshInstanceUploadError::BufferSizeOverflow)?;
            let span_bytes = &packed_records[byte_offset..byte_offset + byte_len];
            queue.write_buffer(&self.buffer, byte_offset as u64, span_bytes);
        }
        Ok(range_count)
    }

    /// `bind_group`.
    pub fn bind_group(&self) -> &etalon::BindGroup {
        &self.bind_group
    }

    /// `count`.
    pub fn count(&self) -> u32 {
        self.count
    }
}

fn bind_group(
    device: &etalon::Device,
    layout: &etalon::BindGroupLayout,
    buffer: &etalon::Buffer,
) -> etalon::BindGroup {
    device.create_bind_group(&etalon::BindGroupDescriptor {
        label: Some("portal-mesh-instance-bind"),
        layout,
        entries: &[etalon::BindGroupEntry {
            binding: 0,
            resource: buffer.as_entire_binding(),
        }],
    })
}

/// Reject transforms that cannot produce a stable, matching inverse-transpose normal matrix.
fn supports_affine_transform(record: &GpuInstanceRecord) -> bool {
    let matrix = record.world_from_local;
    if matrix.iter().flatten().any(|value| !value.is_finite())
        || matrix[0][3].abs() > 1.0e-5
        || matrix[1][3].abs() > 1.0e-5
        || matrix[2][3].abs() > 1.0e-5
        || (matrix[3][3] - 1.0).abs() > 1.0e-5
    {
        return false;
    }
    let columns = [
        [matrix[0][0], matrix[0][1], matrix[0][2]],
        [matrix[1][0], matrix[1][1], matrix[1][2]],
        [matrix[2][0], matrix[2][1], matrix[2][2]],
    ];
    let length = |column: [f32; 3]| {
        (column[0] * column[0] + column[1] * column[1] + column[2] * column[2]).sqrt()
    };
    let volume_scale = length(columns[0]) * length(columns[1]) * length(columns[2]);
    let cross = |a: [f32; 3], b: [f32; 3]| {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    };
    let cofactors = [
        cross(columns[1], columns[2]),
        cross(columns[2], columns[0]),
        cross(columns[0], columns[1]),
    ];
    let determinant = columns[0][0] * cofactors[0][0]
        + columns[0][1] * cofactors[0][1]
        + columns[0][2] * cofactors[0][2];
    if !determinant.is_finite()
        || !volume_scale.is_finite()
        || volume_scale == 0.0
        || determinant.abs() <= 1.0e-6 * volume_scale
    {
        return false;
    }
    let expected = GpuInstanceRecord::new(matrix, record.semantic_id());
    if !record
        .normal_from_local
        .iter()
        .flatten()
        .all(|value| value.is_finite())
        || !record.orientation_sign.is_finite()
        || (record.orientation_sign - expected.orientation_sign).abs() > 1.0e-5
    {
        return false;
    }
    record
        .normal_from_local
        .iter()
        .flatten()
        .zip(expected.normal_from_local.iter().flatten())
        .all(|(actual, expected)| (actual - expected).abs() <= 1.0e-4 * (1.0 + expected.abs()))
}

#[cfg(test)]
mod tests {
    use super::{supports_affine_transform, GpuInstanceRecord};

    #[test]
    fn accepts_rigid_and_nonuniform_affine_scale() {
        let mut transform = [
            [0.0, 2.0, 0.0, 0.0],
            [-2.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 2.0, 0.0],
            [3.0, -4.0, 5.0, 1.0],
        ];
        assert!(supports_affine_transform(&GpuInstanceRecord::new(
            transform, 1
        )));
        transform[0][0] = f32::NAN;
        assert!(!supports_affine_transform(&GpuInstanceRecord::new(
            transform, 1
        )));
    }

    #[test]
    fn accepts_reflection_and_rejects_singular_scale() {
        let mut nonuniform = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 2.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        assert!(supports_affine_transform(&GpuInstanceRecord::new(
            nonuniform, 1
        )));
        nonuniform[0][0] = -1.0;
        nonuniform[1][1] = 1.0;
        assert!(supports_affine_transform(&GpuInstanceRecord::new(
            nonuniform, 1
        )));
        nonuniform[1][1] = 0.0;
        assert!(!supports_affine_transform(&GpuInstanceRecord::new(
            nonuniform, 1
        )));
    }

    #[test]
    fn rejects_a_forged_normal_frame() {
        let matrix = [
            [2.0, 0.0, 0.0, 0.0],
            [0.0, 3.0, 0.0, 0.0],
            [0.0, 0.0, 4.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        let mut record = GpuInstanceRecord::new(matrix, 8);
        assert!((record.normal_from_local[0][0] - 0.5).abs() < 1.0e-6);
        assert!((record.normal_from_local[1][1] - 1.0 / 3.0).abs() < 1.0e-6);
        assert!((record.normal_from_local[2][2] - 0.25).abs() < 1.0e-6);
        assert!(supports_affine_transform(&record));
        record.normal_from_local[0][0] = 1.0;
        assert!(!supports_affine_transform(&record));
    }

    #[test]
    fn determinant_guard_is_scale_relative_for_small_instances() {
        let transform = [
            [1.0e-10, 0.0, 0.0, 0.0],
            [0.0, 1.0e-10, 0.0, 0.0],
            [0.0, 0.0, 1.0e-10, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        let record = GpuInstanceRecord::new(transform, 9);
        assert!(supports_affine_transform(&record));
        assert!((record.normal_from_local[0][0] - 1.0e10).abs() < 2048.0);
    }

    #[test]
    fn coalesces_overlapping_and_gap_adjacent_dirty_ranges() {
        use super::{
            coalesce_dirty_ranges, DirtyInstanceRange, DirtyUploadPolicy,
            MAX_COALESCED_DIRTY_RANGES,
        };
        let mut out = [DirtyInstanceRange::new(0, 0); MAX_COALESCED_DIRTY_RANGES];
        let policy = DirtyUploadPolicy::default(); // max_gap_records = 4, full_upload_percent = 65
        let ranges = [
            DirtyInstanceRange::new(20, 4), // [20..24]
            DirtyInstanceRange::new(5, 0),  // empty, ignored
            DirtyInstanceRange::new(2, 5),  // [2..7]
            DirtyInstanceRange::new(6, 4),  // [6..10], overlaps [2..7] -> [2..10]
            DirtyInstanceRange::new(14, 2), // [14..16], gap from 10 is 4 <= 4 -> [2..16]
            DirtyInstanceRange::new(40, 3), // [40..43], gap from 24 is 16 > 4 -> separate
        ];
        // Note: [2..16] and [20..24] have gap 20 - 16 = 4 <= 4 -> merges into [2..24] (count 22)!
        let count = coalesce_dirty_ranges(&ranges, 100, policy, &mut out).unwrap();
        assert_eq!(count, 2);
        assert_eq!(out[0], DirtyInstanceRange::new(2, 22));
        assert_eq!(out[1], DirtyInstanceRange::new(40, 3));
    }

    #[test]
    fn rejects_out_of_bounds_and_overflowing_dirty_ranges() {
        use super::{
            coalesce_dirty_ranges, DirtyInstanceRange, DirtyUploadPolicy, MeshInstanceUploadError,
            MAX_COALESCED_DIRTY_RANGES, MAX_MESH_INSTANCES,
        };
        let mut out = [DirtyInstanceRange::new(0, 0); MAX_COALESCED_DIRTY_RANGES];
        let policy = DirtyUploadPolicy::default();
        assert_eq!(
            coalesce_dirty_ranges(&[DirtyInstanceRange::new(96, 5)], 100, policy, &mut out),
            Err(MeshInstanceUploadError::BufferSizeOverflow)
        );
        assert_eq!(
            coalesce_dirty_ranges(
                &[DirtyInstanceRange::new(u32::MAX, 2)],
                100,
                policy,
                &mut out
            ),
            Err(MeshInstanceUploadError::BufferSizeOverflow)
        );
        assert_eq!(
            coalesce_dirty_ranges(&[], (MAX_MESH_INSTANCES + 1) as u32, policy, &mut out),
            Err(MeshInstanceUploadError::TooManyInstances {
                count: MAX_MESH_INSTANCES + 1,
                maximum: MAX_MESH_INSTANCES,
            })
        );
    }

    #[test]
    fn collapses_to_full_upload_on_threshold_or_range_count_exceeded() {
        use super::{
            coalesce_dirty_ranges, DirtyInstanceRange, DirtyUploadPolicy,
            MAX_COALESCED_DIRTY_RANGES,
        };
        let mut out = [DirtyInstanceRange::new(0, 0); MAX_COALESCED_DIRTY_RANGES];
        let policy = DirtyUploadPolicy::default(); // 65%
                                                   // 65 / 100 == 65% -> collapses to [0..100]
        let count = coalesce_dirty_ranges(
            &[
                DirtyInstanceRange::new(10, 30),
                DirtyInstanceRange::new(50, 35),
            ],
            100,
            policy,
            &mut out,
        )
        .unwrap();
        assert_eq!(count, 1);
        assert_eq!(out[0], DirtyInstanceRange::new(0, 100));

        // 33 disjoint 1-record ranges with gap 5 > 4 -> exceeds MAX_COALESCED_DIRTY_RANGES (32),
        // collapses to [0..500] even though covered records (33/500 = 6.6%) < 65%.
        let mut many = [DirtyInstanceRange::new(0, 0); 33];
        for (i, slot) in many.iter_mut().enumerate() {
            *slot = DirtyInstanceRange::new((i as u32) * 10, 1);
        }
        let count = coalesce_dirty_ranges(&many, 500, policy, &mut out).unwrap();
        assert_eq!(count, 1);
        assert_eq!(out[0], DirtyInstanceRange::new(0, 500));
    }

    #[test]
    fn validates_transforms_only_within_coalesced_dirty_subranges() {
        use super::{
            coalesce_dirty_ranges, validate_dirty_ranges_packed, DirtyInstanceRange,
            DirtyUploadPolicy, MeshInstanceUploadError, DEFAULT_INSTANCE,
            MAX_COALESCED_DIRTY_RANGES,
        };
        let mut records = [DEFAULT_INSTANCE; 10];
        // Corrupt record 7 (outside dirty range [1..3])
        records[7].world_from_local[0][0] = 0.0;
        let packed: &[u8] = bytemuck::cast_slice(&records);

        let mut coalesced = [DirtyInstanceRange::new(0, 0); MAX_COALESCED_DIRTY_RANGES];
        let n = coalesce_dirty_ranges(
            &[DirtyInstanceRange::new(1, 2)],
            10,
            DirtyUploadPolicy::default(),
            &mut coalesced,
        )
        .unwrap();
        assert_eq!(n, 1);
        assert_eq!(
            validate_dirty_ranges_packed(packed, &coalesced[..n]),
            Ok(())
        );

        // Including record 7 in a dirty subrange catches the invalid transform at index 7.
        let n = coalesce_dirty_ranges(
            &[DirtyInstanceRange::new(1, 2), DirtyInstanceRange::new(6, 3)],
            10,
            DirtyUploadPolicy::default(),
            &mut coalesced,
        )
        .unwrap();
        assert_eq!(
            validate_dirty_ranges_packed(packed, &coalesced[..n]),
            Err(MeshInstanceUploadError::InvalidTransform { index: 7 })
        );
    }

    #[test]
    fn partitions_16m_instances_across_tiers_a_b_c_with_qap_alignment() {
        use super::{
            align_up_qap, MeshInstanceUploadError, PagedInstanceLayout, RuntimeInstanceTier,
            MAX_WORLD_FOREST_INSTANCES, QAP_ENTRY_ALIGN, TIER_A_SSBO_PAGE_BYTES,
            TIER_B_SSBO_PAGE_BYTES, TIER_C_TEXTURE_DIM, TIER_C_TEXTURE_PAGE_BYTES,
        };

        assert_eq!(MAX_WORLD_FOREST_INSTANCES, 16_777_216);
        assert_eq!(QAP_ENTRY_ALIGN, 64);

        let tier_a = PagedInstanceLayout::for_tier(
            RuntimeInstanceTier::TierADesktopVulkan,
            MAX_WORLD_FOREST_INSTANCES,
        )
        .unwrap();
        assert_eq!(tier_a.page_byte_budget, TIER_A_SSBO_PAGE_BYTES);
        assert_eq!(tier_a.aligned_page_bytes % QAP_ENTRY_ALIGN, 0);
        assert_eq!(tier_a.instances_per_page, 1_048_576);
        assert_eq!(tier_a.page_count, 16);
        assert_eq!(tier_a.last_page_instances, 1_048_576);
        assert_eq!(tier_a.last_page_bytes % QAP_ENTRY_ALIGN, 0);

        let tier_b = PagedInstanceLayout::for_tier(
            RuntimeInstanceTier::TierBWebGpu,
            MAX_WORLD_FOREST_INSTANCES,
        )
        .unwrap();
        assert_eq!(tier_b.page_byte_budget, TIER_B_SSBO_PAGE_BYTES);
        assert_eq!(tier_b.aligned_page_bytes % QAP_ENTRY_ALIGN, 0);
        assert_eq!(tier_b.instances_per_page, 524_288);
        assert_eq!(tier_b.page_count, 32);
        assert_eq!(tier_b.last_page_bytes % QAP_ENTRY_ALIGN, 0);

        let tier_c = PagedInstanceLayout::for_tier(
            RuntimeInstanceTier::TierCWebGl2Rgba32UiTexture,
            MAX_WORLD_FOREST_INSTANCES,
        )
        .unwrap();
        assert_eq!(tier_c.page_byte_budget, TIER_C_TEXTURE_PAGE_BYTES);
        assert_eq!(tier_c.texture_width, TIER_C_TEXTURE_DIM);
        assert_eq!(tier_c.texture_height, TIER_C_TEXTURE_DIM);
        assert_eq!(tier_c.texels_per_record, 8);
        assert_eq!(tier_c.instances_per_page, 2_097_152);
        assert_eq!(tier_c.page_count, 8);
        assert_eq!(tier_c.aligned_page_bytes % QAP_ENTRY_ALIGN, 0);

        let first_in_page_1 = tier_c.resolve_instance(2_097_152).unwrap();
        assert_eq!(first_in_page_1.page_index, 1);
        assert_eq!(first_in_page_1.slot_in_page, 0);
        assert_eq!(first_in_page_1.texel_x, 0);
        assert_eq!(first_in_page_1.texel_y, 0);

        let row_1_start = tier_c.resolve_instance(512).unwrap();
        assert_eq!(row_1_start.page_index, 0);
        assert_eq!(row_1_start.texel_x, 0);
        assert_eq!(row_1_start.texel_y, 1);

        // Odd record stride still rounds tail page bytes up to 64-byte QAP_ENTRY_ALIGN.
        let unaligned_tail =
            PagedInstanceLayout::for_tier_with_stride(RuntimeInstanceTier::TierBWebGpu, 3, 24)
                .unwrap();
        assert_eq!(unaligned_tail.last_page_bytes, align_up_qap(72));
        assert_eq!(unaligned_tail.last_page_bytes, 128);
        assert_eq!(unaligned_tail.last_page_bytes % QAP_ENTRY_ALIGN, 0);

        assert_eq!(
            PagedInstanceLayout::for_tier(
                RuntimeInstanceTier::TierADesktopVulkan,
                MAX_WORLD_FOREST_INSTANCES + 1
            ),
            Err(MeshInstanceUploadError::TooManyInstances {
                count: (MAX_WORLD_FOREST_INSTANCES + 1) as usize,
                maximum: MAX_WORLD_FOREST_INSTANCES as usize,
            })
        );
    }

    #[test]
    fn async_pipeline_warmup_state_transitions_and_driver() {
        use super::{AsyncPipelineWarmupDriver, AsyncPipelineWarmupState};

        let cold = AsyncPipelineWarmupState::new();
        assert_eq!(cold, AsyncPipelineWarmupState::ColdHullFallback);
        assert!(cold.uses_proxy_hull());
        assert!(!cold.allows_full_ray_march());

        // Cannot skip directly from ColdHullFallback to ReadyFullPipeline.
        assert_eq!(
            cold.try_transition(AsyncPipelineWarmupState::ReadyFullPipeline),
            Err(AsyncPipelineWarmupState::ColdHullFallback)
        );

        let compiling = cold
            .try_transition(AsyncPipelineWarmupState::CompilingRayMarch)
            .unwrap();
        assert!(compiling.uses_proxy_hull());
        assert!(!compiling.allows_full_ray_march());

        let ready = compiling
            .try_transition(AsyncPipelineWarmupState::ReadyFullPipeline)
            .unwrap();
        assert!(!ready.uses_proxy_hull());
        assert!(ready.allows_full_ray_march());

        // Driver is Copy and zero-heap across frame ticks.
        let mut driver = AsyncPipelineWarmupDriver::new();
        let copy_snapshot = driver;
        assert_eq!(
            copy_snapshot.state,
            AsyncPipelineWarmupState::ColdHullFallback
        );

        assert_eq!(
            driver.step_frame(true, false),
            AsyncPipelineWarmupState::CompilingRayMarch
        );
        assert_eq!(driver.proxy_frames_drawn, 1);
        assert_eq!(
            driver.step_frame(true, false),
            AsyncPipelineWarmupState::CompilingRayMarch
        );
        assert_eq!(driver.proxy_frames_drawn, 2);
        assert_eq!(driver.compile_poll_ticks, 1);
        assert_eq!(
            driver.step_frame(true, true),
            AsyncPipelineWarmupState::ReadyFullPipeline
        );
        assert_eq!(driver.proxy_frames_drawn, 2);
        assert_eq!(driver.compile_poll_ticks, 2);
    }

    #[test]
    fn throttled_slice_upload_ring_drains_two_slices_per_frame_zero_heap() {
        use super::{CompressedSliceUploadJob, ThrottledSliceUploadRing};

        let mut ring: ThrottledSliceUploadRing<4> = ThrottledSliceUploadRing::new();
        assert_eq!(ring.max_slices_per_frame(), 2);
        assert_eq!(ring.capacity(), 4);
        assert!(ring.is_empty());

        for slice_index in 0..4u32 {
            ring.push(CompressedSliceUploadJob {
                atlas_id: 7,
                slice_index,
                mip_level: 0,
                width: 256,
                height: 256,
                payload_offset: slice_index * 1024,
                payload_bytes: 1024,
                bytes_per_row: 1024,
                rows_per_image: 256,
            })
            .unwrap();
        }
        assert!(ring.is_full());
        assert!(ring
            .push(CompressedSliceUploadJob {
                slice_index: 99,
                ..Default::default()
            })
            .is_err());

        let mut popped_ids = [u32::MAX; 4];
        let mut count = 0usize;
        let drained_frame_1 = ring.drain_frame_with(|job| {
            popped_ids[count] = job.slice_index;
            count += 1;
        });
        assert_eq!(drained_frame_1, 2);
        assert_eq!(ring.len(), 2);

        // Push one more after draining to verify ring wraparound.
        ring.push(CompressedSliceUploadJob {
            atlas_id: 7,
            slice_index: 4,
            ..Default::default()
        })
        .unwrap();

        let mut batch = [CompressedSliceUploadJob::default(); 4];
        let drained_frame_2 = ring.pop_frame_batch(&mut batch);
        assert_eq!(drained_frame_2, 2);
        assert_eq!(batch[0].slice_index, 2);
        assert_eq!(batch[1].slice_index, 3);
        assert_eq!(ring.len(), 1);

        let drained_frame_3 = ring.pop_frame_batch(&mut batch);
        assert_eq!(drained_frame_3, 1);
        assert_eq!(batch[0].slice_index, 4);
        assert!(ring.is_empty());
        assert_eq!(&popped_ids[..2], &[0, 1]);
    }
}
