// Copyright (c) 2026 Timothy Charles Holborn. Licensed under CC BY-NC-ND 4.0

use super::{MAX_ALIAS_SLOTS, MAX_ANVIL_TIER, MAX_GROUPS, MAX_PASSES, MAX_PASS_DEPENDENCIES, MAX_RESOURCES};

/// Stable identity of standard render targets and textures in the engine.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FrameResourceId {
    SceneColor, LinearDepth, TemporalLinearDepth, Normals, MotionVectors, ReactiveMask,
    TemporalColor, HistoryColor, ShadowCascade(u8), AoVisibility, BloomIntermediate(u8),
    VelocityHistory, OutputSurface, SvtFeedback, WindField, CohortVertices, MeshletIndirect,
    IblCubemap, ClusterLightMasks, DdgiIrradiance, HzbPyramid, BiomeGrassIndirect,
    LocalShadowAtlas, FroxelVolume, PickingBuffer, WaterOpaqueSnapshot, GiGBuffer,
    SsrReflections, RefractionColor, AutoExposureStats, ThermalEmfField, Custom(u64),
}

/// Format of a managed frame target.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ResourceFormat {
    Rgba16Float, Rgba8Unorm, Rgba8Srgb, Depth32Float, R8Unorm, Rg16Float, R32Float, R32Uint,
}

impl ResourceFormat {
    /// Bytes per pixel for format.
    pub const fn bytes_per_pixel(self) -> u32 {
        match self {
            Self::Rgba16Float => 8,
            Self::Rgba8Unorm | Self::Rgba8Srgb | Self::Depth32Float | Self::Rg16Float
            | Self::R32Float | Self::R32Uint => 4,
            Self::R8Unorm => 1,
        }
    }
}

/// Relative resolution divisor applied to base viewport dimensions.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ResolutionScale {
    #[default]
    Full,
    Half,
    Quarter,
}

impl ResolutionScale {
    /// Integer divisor corresponding to this resolution scale.
    pub const fn divisor(self) -> u32 {
        match self { Self::Full => 1, Self::Half => 2, Self::Quarter => 4 }
    }

    /// Compute scaled dimensions using ceiling division, clamped to at least `1`.
    pub const fn scaled_extent(self, width: u32, height: u32) -> (u32, u32) {
        let div = self.divisor();
        let w = width.div_ceil(div);
        let h = height.div_ceil(div);
        (if w == 0 { 1 } else { w }, if h == 0 { 1 } else { h })
    }
}

/// Description of a frame target resource.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResourceDesc {
    pub id: FrameResourceId,
    pub format: ResourceFormat,
    pub width: u32,
    pub height: u32,
    pub is_transient: bool,
    pub resolution_scale: ResolutionScale,
}

impl ResourceDesc {
    /// Create a full-resolution resource description.
    pub const fn new(
        id: FrameResourceId,
        format: ResourceFormat,
        width: u32,
        height: u32,
        is_transient: bool,
    ) -> Self {
        Self { id, format, width, height, is_transient, resolution_scale: ResolutionScale::Full }
    }

    /// Builder: set resolution scale divisor for this resource.
    pub const fn with_resolution_scale(mut self, scale: ResolutionScale) -> Self {
        self.resolution_scale = scale;
        self
    }

    /// Effective `(width, height)` after applying `resolution_scale`.
    pub const fn scaled_dimensions(&self) -> (u32, u32) {
        let base_w = if self.width == 0 { 1 } else { self.width };
        let base_h = if self.height == 0 { 1 } else { self.height };
        self.resolution_scale.scaled_extent(base_w, base_h)
    }

    /// Compute exact byte requirement for this resource with checked arithmetic.
    pub fn byte_size(&self) -> Option<u64> {
        let (w, h) = self.scaled_dimensions();
        let pixels = u64::from(w).checked_mul(u64::from(h))?;
        pixels.checked_mul(u64::from(self.format.bytes_per_pixel()))
    }
}

/// Execution queue affinity hint for multi-queue and CUDA interop scheduling.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum QueueAffinity {
    #[default]
    Graphics,
    AsyncCompute,
    ExternalCudaInterop,
}

/// Multi-GPU device affinity hint for `H5..H6` scheduling.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum MultiGpuAffinity {
    #[default]
    Primary,
    SecondaryCompute,
    Any,
}

/// Unique identifier for each modular rendering pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PassId {
    ShadowCascade(u8), DepthPrepass, AoCompute, AoBilateralFilter, ForwardLighting,
    TemporalProducers, TemporalLinearDepth, TemporalResolve, HistoryPublication, Skybox,
    BloomExtract, BloomBlur(u8), BloomComposite, SdrOutputComposite, SemanticPicking,
    SvtFeedback, WindField, CohortDeform, MeshletCut, IblConvolve, ClusterLightCull,
    DdgiTrace, DdgiBlend, HzbIndirectCull, BiomeGrassCompute, LocalShadowAtlas,
    VolumetricFogCompute, VolumetricFogComposite, ThermalEmfSolve, OpaqueScenePass,
    MsaaFoliageMask, WaterSnapshot, PostOpaqueScenePass, GiGBuffer, HzbDepthPyramid,
    SsrHiZ, RtGi, RefractionGlass, AutoExposureHistogram, PostOptics, OutputChainComposite,
    Custom(u64),
}

/// Single pass registration node.
#[derive(Clone, Copy, Debug)]
pub struct PassNode {
    pub id: PassId,
    pub enabled: bool,
    pub min_tier: u8,
    pub max_tier: u8,
    pub capability_ok: bool,
    pub required: bool,
    pub group_id: Option<u32>,
    pub fallback_of: Option<u32>,
    pub queue_affinity: QueueAffinity,
    pub gpu_affinity: MultiGpuAffinity,
    pub reads: [Option<FrameResourceId>; MAX_PASS_DEPENDENCIES],
    pub read_count: usize,
    pub writes: [Option<FrameResourceId>; MAX_PASS_DEPENDENCIES],
    pub write_count: usize,
}

impl PassNode {
    /// Creates a default `PassNode` eligible across `Anvil H0..H6` on `Graphics`/`Primary`.
    pub const fn new(id: PassId) -> Self {
        Self {
            id, enabled: true, min_tier: 0, max_tier: MAX_ANVIL_TIER, capability_ok: true,
            required: true, group_id: None, fallback_of: None,
            queue_affinity: QueueAffinity::Graphics, gpu_affinity: MultiGpuAffinity::Primary,
            reads: [None; MAX_PASS_DEPENDENCIES], read_count: 0,
            writes: [None; MAX_PASS_DEPENDENCIES], write_count: 0,
        }
    }

    pub fn with_read(mut self, res: FrameResourceId) -> Self {
        if self.read_count < MAX_PASS_DEPENDENCIES {
            self.reads[self.read_count] = Some(res);
            self.read_count += 1;
        }
        self
    }

    pub fn try_with_read(mut self, res: FrameResourceId) -> Result<Self, FrameGraphError> {
        if self.read_count >= MAX_PASS_DEPENDENCIES {
            return Err(FrameGraphError::DependencyLimitExceeded);
        }
        self.reads[self.read_count] = Some(res);
        self.read_count += 1;
        Ok(self)
    }

    pub fn with_write(mut self, res: FrameResourceId) -> Self {
        if self.write_count < MAX_PASS_DEPENDENCIES {
            self.writes[self.write_count] = Some(res);
            self.write_count += 1;
        }
        self
    }

    pub fn try_with_write(mut self, res: FrameResourceId) -> Result<Self, FrameGraphError> {
        if self.write_count >= MAX_PASS_DEPENDENCIES {
            return Err(FrameGraphError::DependencyLimitExceeded);
        }
        self.writes[self.write_count] = Some(res);
        self.write_count += 1;
        Ok(self)
    }

    pub const fn with_enabled(mut self, enabled: bool) -> Self { self.enabled = enabled; self }
    pub const fn with_tier_range(mut self, min_tier: u8, max_tier: u8) -> Self {
        self.min_tier = min_tier;
        self.max_tier = max_tier;
        self
    }
    pub const fn with_capability_ok(mut self, ok: bool) -> Self { self.capability_ok = ok; self }
    pub const fn with_required(mut self, required: bool) -> Self { self.required = required; self }
    pub const fn with_group(mut self, group_id: u32) -> Self { self.group_id = Some(group_id); self }
    pub const fn with_fallback_of(mut self, primary_group_id: u32) -> Self {
        self.fallback_of = Some(primary_group_id);
        self
    }
    pub const fn with_queue_affinity(mut self, queue: QueueAffinity) -> Self {
        self.queue_affinity = queue;
        self
    }
    pub const fn with_gpu_affinity(mut self, gpu: MultiGpuAffinity) -> Self {
        self.gpu_affinity = gpu;
        self
    }
}

/// Fail-closed errors from frame graph compilation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameGraphError {
    PassLimitExceeded,
    ResourceLimitExceeded,
    DependencyLimitExceeded,
    GroupLimitExceeded,
    CyclicDependency,
    UnsatisfiedDependency,
    InvalidTierRange { min_tier: u8, max_tier: u8 },
    InvalidGroupConfiguration { group_id: u32 },
    GroupFallbackFailed { group_id: u32 },
    ArithmeticOverflow,
    BudgetExceeded { required: u64, budget: u64 },
}

/// Reason a registered pass was excluded from the compiled schedule.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PruneReason {
    Disabled, TierOutOfRange, CapabilityUnsupported, GroupRolledBack, FallbackUnused, FallbackFailed,
}

/// Transaction outcome for a primary `fx.group`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GroupTransactionOutcome {
    PrimaryCommitted { group_id: u32 },
    FallbackCommitted { primary_group_id: u32, fallback_group_id: u32 },
    StandaloneFallbackCommitted { primary_group_id: u32, fallback_pass: PassId },
    PrunedOptional { group_id: u32 },
}

/// Lifetime interval and optional alias slot assignment for one registered resource.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResourceLifetime {
    pub id: FrameResourceId,
    pub first_write: u16,
    pub last_read: u16,
    pub start_pass: u16,
    pub end_pass: u16,
    pub byte_size: u64,
    pub is_transient: bool,
    pub used: bool,
    pub alias_slot: Option<u16>,
    pub alias_offset_bytes: u64,
}

/// Packed physical memory slot shared by non-overlapping transient targets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AliasSlot {
    pub slot_index: u16,
    pub offset_bytes: u64,
    pub size_bytes: u64,
    pub aligned_size_bytes: u64,
    pub alignment: u64,
    pub last_end_pass: u16,
    pub member_count: u16,
}

/// Ordered temporal handoff selected while compiling a frame graph.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TemporalOutputSchedule {
    pub enabled: bool,
    pub reset_history: bool,
    pub reads_history: bool,
    pub publish_history: bool,
    pub final_output: bool,
}

impl TemporalOutputSchedule {
    pub const fn disabled() -> Self {
        Self { enabled: false, reset_history: false, reads_history: false, publish_history: false, final_output: false }
    }
    pub const fn fail_closed() -> Self { Self::disabled() }
    pub const fn is_valid(self) -> bool {
        self.enabled && self.publish_history && self.final_output && !(self.reset_history && self.reads_history)
    }
    pub const fn is_complete(self) -> bool { self.is_valid() }
    pub const fn with_reset_history(mut self) -> Self {
        self.reset_history = true;
        self.reads_history = false;
        self
    }
}

/// Compact deterministic summary of a compiled frame graph schedule.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameGraphScheduleSummary {
    pub active_tier: u8,
    pub executed_pass_count: u16,
    pub pruned_pass_count: u16,
    pub graphics_pass_count: u16,
    pub async_compute_pass_count: u16,
    pub cuda_interop_pass_count: u16,
    pub alias_slot_count: u16,
    pub unaliased_transient_bytes: u64,
    pub aliased_transient_bytes: u64,
    pub aligned_aliased_transient_bytes: u64,
    pub total_resource_bytes: u64,
    pub group_fallback_count: u16,
    pub temporal_enabled: bool,
}

/// Output execution schedule for a compiled frame.
#[derive(Clone, Copy, Debug)]
pub struct CompiledSchedule {
    pub passes: [Option<PassId>; MAX_PASSES],
    pub pass_queues: [QueueAffinity; MAX_PASSES],
    pub pass_gpu_affinity: [MultiGpuAffinity; MAX_PASSES],
    pub pass_groups: [Option<u32>; MAX_PASSES],
    pub pass_count: usize,
    pub pruned_passes: [Option<(PassId, PruneReason)>; MAX_PASSES],
    pub pruned_count: usize,
    pub group_outcomes: [Option<GroupTransactionOutcome>; MAX_GROUPS],
    pub group_outcome_count: usize,
    pub resource_lifetimes: [Option<ResourceLifetime>; MAX_RESOURCES],
    pub resource_lifetime_count: usize,
    pub alias_slots: [Option<AliasSlot>; MAX_ALIAS_SLOTS],
    pub alias_slot_count: usize,
    pub active_tier: u8,
    pub unaliased_transient_bytes: u64,
    pub aliased_transient_bytes: u64,
    pub aligned_aliased_transient_bytes: u64,
    pub peak_transient_bytes: u64,
    pub total_resource_bytes: u64,
    pub temporal: TemporalOutputSchedule,
}

impl CompiledSchedule {
    pub fn pass_index(&self, id: PassId) -> Option<usize> {
        self.passes[..self.pass_count].iter().position(|pass| *pass == Some(id))
    }

    pub fn contains(&self, id: PassId) -> bool { self.pass_index(id).is_some() }

    pub fn resource_lifetime(&self, id: FrameResourceId) -> Option<ResourceLifetime> {
        self.resource_lifetimes[..self.resource_lifetime_count]
            .iter()
            .flatten()
            .copied()
            .find(|lt| lt.id == id)
    }

    pub fn alias_slot_for(&self, id: FrameResourceId) -> Option<u16> {
        self.resource_lifetime(id).and_then(|lt| lt.alias_slot)
    }

    pub fn prune_reason(&self, id: PassId) -> Option<PruneReason> {
        self.pruned_passes[..self.pruned_count]
            .iter()
            .flatten()
            .find_map(|(pid, reason)| (*pid == id).then_some(*reason))
    }

    pub fn summary(&self) -> FrameGraphScheduleSummary {
        let (mut graphics, mut async_c, mut cuda) = (0u16, 0u16, 0u16);
        for &queue in &self.pass_queues[..self.pass_count] {
            match queue {
                QueueAffinity::Graphics => graphics += 1,
                QueueAffinity::AsyncCompute => async_c += 1,
                QueueAffinity::ExternalCudaInterop => cuda += 1,
            }
        }
        let group_fallback_count = self.group_outcomes[..self.group_outcome_count]
            .iter()
            .flatten()
            .filter(|o| {
                matches!(
                    o,
                    GroupTransactionOutcome::FallbackCommitted { .. }
                        | GroupTransactionOutcome::StandaloneFallbackCommitted { .. }
                )
            })
            .count() as u16;
        FrameGraphScheduleSummary {
            active_tier: self.active_tier,
            executed_pass_count: self.pass_count as u16,
            pruned_pass_count: self.pruned_count as u16,
            graphics_pass_count: graphics,
            async_compute_pass_count: async_c,
            cuda_interop_pass_count: cuda,
            alias_slot_count: self.alias_slot_count as u16,
            unaliased_transient_bytes: self.unaliased_transient_bytes,
            aliased_transient_bytes: self.aliased_transient_bytes,
            aligned_aliased_transient_bytes: self.aligned_aliased_transient_bytes,
            total_resource_bytes: self.total_resource_bytes,
            group_fallback_count,
            temporal_enabled: self.temporal.enabled,
        }
    }

    pub fn temporal_order_is_valid(&self) -> bool {
        if !self.temporal.enabled { return true; }
        let Some(resolve) = self.pass_index(PassId::TemporalResolve) else { return false; };
        let Some(linear_depth) = self.pass_index(PassId::TemporalLinearDepth) else { return false; };
        let Some(publication) = self.pass_index(PassId::HistoryPublication) else { return false; };
        let output = self
            .pass_index(PassId::BloomComposite)
            .or_else(|| self.pass_index(PassId::SdrOutputComposite));
        output.is_some_and(|o| linear_depth < resolve && resolve < publication && publication < o)
    }
}
