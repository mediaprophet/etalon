// Copyright (c) 2026 Timothy Charles Holborn. Licensed under CC BY-NC-ND 4.0

//! Deterministic, allocation-free frame graph resource and pass dependency model.

mod aliasing;
mod compiler;
mod types;

pub use types::{
    AliasSlot, CompiledSchedule, FrameGraphError, FrameGraphScheduleSummary, FrameResourceId,
    GroupTransactionOutcome, MultiGpuAffinity, PassId, PassNode, PruneReason, QueueAffinity,
    ResolutionScale, ResourceDesc, ResourceFormat, ResourceLifetime, TemporalOutputSchedule,
};

use super::quality_profiles::RenderQualityProfile;
use super::temporal_resolve::TemporalResolveConfig;

/// Maximum number of render passes in a single frame graph.
pub const MAX_PASSES: usize = 64;
/// Maximum number of distinct resources tracked in the frame graph.
pub const MAX_RESOURCES: usize = 96;
/// Maximum number of read or write dependencies per pass.
pub const MAX_PASS_DEPENDENCIES: usize = 12;
/// Maximum number of atomic `fx.group` records evaluated in one graph.
pub const MAX_GROUPS: usize = 32;
/// Maximum number of physical transient VRAM alias slots.
pub const MAX_ALIAS_SLOTS: usize = MAX_RESOURCES;
/// Hardware heap alignment applied to packed transient alias slot offsets.
pub const DEFAULT_VRAM_ALIGNMENT: u64 = 256;
/// Highest supported `Anvil` tier index (`H0..=H6`).
pub const MAX_ANVIL_TIER: u8 = 6;

/// Deterministic, stack-allocated frame graph builder and scheduler.
pub struct FrameGraphBuilder {
    passes: [Option<PassNode>; MAX_PASSES],
    pass_count: usize,
    resources: [Option<ResourceDesc>; MAX_RESOURCES],
    resource_count: usize,
    temporal: TemporalOutputSchedule,
    active_tier: u8,
}

impl Default for FrameGraphBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl FrameGraphBuilder {
    /// Creates a default `FrameGraphBuilder` targeting `Anvil H6` (no tier pruning by default).
    pub const fn new() -> Self {
        Self {
            passes: [None; MAX_PASSES],
            pass_count: 0,
            resources: [None; MAX_RESOURCES],
            resource_count: 0,
            temporal: TemporalOutputSchedule::disabled(),
            active_tier: MAX_ANVIL_TIER,
        }
    }

    /// Set the active `Anvil H0..H6` tier used to prune out-of-range passes during compilation.
    pub fn set_active_tier(&mut self, tier: u8) -> Result<(), FrameGraphError> {
        if tier > MAX_ANVIL_TIER {
            return Err(FrameGraphError::InvalidTierRange {
                min_tier: tier,
                max_tier: MAX_ANVIL_TIER,
            });
        }
        self.active_tier = tier;
        Ok(())
    }

    /// Currently configured `Anvil` tier floor/ceiling selector.
    pub const fn active_tier(&self) -> u8 {
        self.active_tier
    }

    /// Set the explicit temporal output contract carried on the compiled schedule.
    pub fn set_temporal_output_schedule(&mut self, temporal: TemporalOutputSchedule) {
        self.temporal = temporal;
    }

    /// Register a resource target (idempotent for matching `ResourceDesc::id`).
    pub fn add_resource(&mut self, desc: ResourceDesc) -> Result<(), FrameGraphError> {
        for slot in self.resources[..self.resource_count].iter().flatten() {
            if slot.id == desc.id {
                return Ok(());
            }
        }
        if self.resource_count >= MAX_RESOURCES {
            return Err(FrameGraphError::ResourceLimitExceeded);
        }
        self.resources[self.resource_count] = Some(desc);
        self.resource_count += 1;
        Ok(())
    }

    /// Register a pass node.
    pub fn add_pass(&mut self, pass: PassNode) -> Result<(), FrameGraphError> {
        if self.pass_count >= MAX_PASSES {
            return Err(FrameGraphError::PassLimitExceeded);
        }
        self.passes[self.pass_count] = Some(pass);
        self.pass_count += 1;
        Ok(())
    }

    /// Number of registered passes.
    pub const fn pass_count(&self) -> usize {
        self.pass_count
    }

    /// Number of registered resources.
    pub const fn resource_count(&self) -> usize {
        self.resource_count
    }

    /// Configure active passes and resource dimensions from a `RenderQualityProfile`.
    pub fn configure_from_profile(
        &mut self,
        profile: &RenderQualityProfile,
        viewport_width: u32,
        viewport_height: u32,
    ) -> Result<(), FrameGraphError> {
        self.configure_from_profile_with_temporal(
            profile,
            viewport_width,
            viewport_height,
            TemporalResolveConfig::disabled(),
        )
    }

    /// Configure the frame graph with an explicitly admitted temporal output path.
    pub fn configure_from_profile_with_temporal(
        &mut self,
        profile: &RenderQualityProfile,
        viewport_width: u32,
        viewport_height: u32,
        temporal: TemporalResolveConfig,
    ) -> Result<(), FrameGraphError> {
        self.active_tier = (profile.tier as u8).min(MAX_ANVIL_TIER);
        self.temporal = if temporal.can_schedule() {
            TemporalOutputSchedule {
                enabled: true,
                reset_history: temporal.reset_history,
                reads_history: temporal.reads_history(),
                publish_history: true,
                final_output: true,
            }
        } else {
            TemporalOutputSchedule::fail_closed()
        };

        let render_w =
            ((viewport_width as u64 * profile.render_scale_bps as u64) / 10_000).max(1) as u32;
        let render_h =
            ((viewport_height as u64 * profile.render_scale_bps as u64) / 10_000).max(1) as u32;
        let color_format = if profile.hdr_enabled {
            ResourceFormat::Rgba16Float
        } else {
            ResourceFormat::Rgba8Unorm
        };

        self.add_resource(ResourceDesc::new(
            FrameResourceId::SceneColor,
            color_format,
            render_w,
            render_h,
            false,
        ))?;
        self.add_resource(ResourceDesc::new(
            FrameResourceId::LinearDepth,
            ResourceFormat::Depth32Float,
            render_w,
            render_h,
            true,
        ))?;
        self.add_resource(ResourceDesc::new(
            FrameResourceId::OutputSurface,
            ResourceFormat::Rgba8Srgb,
            viewport_width.max(1),
            viewport_height.max(1),
            false,
        ))?;

        if profile.shadows_enabled && profile.shadow_map_dimension > 0 {
            for cascade in 0..profile.shadow_cascade_count {
                self.add_resource(ResourceDesc::new(
                    FrameResourceId::ShadowCascade(cascade),
                    ResourceFormat::Depth32Float,
                    profile.shadow_map_dimension as u32,
                    profile.shadow_map_dimension as u32,
                    true,
                ))?;
                self.add_pass(
                    PassNode::new(PassId::ShadowCascade(cascade))
                        .try_with_write(FrameResourceId::ShadowCascade(cascade))?,
                )?;
            }
        }

        if profile.ambient_occlusion_enabled {
            let ao_scale = if profile.ao_scale_bps <= 3_000 {
                ResolutionScale::Quarter
            } else if profile.ao_scale_bps <= 6_700 {
                ResolutionScale::Half
            } else {
                ResolutionScale::Full
            };
            self.add_resource(ResourceDesc::new(
                FrameResourceId::Normals,
                ResourceFormat::Rgba8Unorm,
                render_w,
                render_h,
                true,
            ))?;
            self.add_resource(
                ResourceDesc::new(
                    FrameResourceId::AoVisibility,
                    ResourceFormat::R8Unorm,
                    render_w,
                    render_h,
                    true,
                )
                .with_resolution_scale(ao_scale),
            )?;
            self.add_pass(
                PassNode::new(PassId::DepthPrepass)
                    .try_with_write(FrameResourceId::LinearDepth)?
                    .try_with_write(FrameResourceId::Normals)?,
            )?;
            self.add_pass(
                PassNode::new(PassId::AoCompute)
                    .with_queue_affinity(QueueAffinity::AsyncCompute)
                    .try_with_read(FrameResourceId::LinearDepth)?
                    .try_with_read(FrameResourceId::Normals)?
                    .try_with_write(FrameResourceId::AoVisibility)?,
            )?;
        }

        let mut forward =
            PassNode::new(PassId::ForwardLighting).try_with_write(FrameResourceId::SceneColor)?;
        if profile.ambient_occlusion_enabled {
            forward = forward
                .try_with_read(FrameResourceId::AoVisibility)?
                .try_with_read(FrameResourceId::LinearDepth)?;
        } else {
            forward = forward.try_with_write(FrameResourceId::LinearDepth)?;
        }
        if profile.shadows_enabled {
            for cascade in 0..profile.shadow_cascade_count {
                forward = forward.try_with_read(FrameResourceId::ShadowCascade(cascade))?;
            }
        }
        self.add_pass(forward)?;

        let temporal_enabled = temporal.can_schedule();
        if temporal_enabled {
            self.add_resource(ResourceDesc::new(
                FrameResourceId::TemporalLinearDepth,
                ResourceFormat::Rgba16Float,
                render_w,
                render_h,
                false,
            ))?;
            self.add_resource(ResourceDesc::new(
                FrameResourceId::MotionVectors,
                ResourceFormat::Rg16Float,
                render_w,
                render_h,
                true,
            ))?;
            self.add_resource(ResourceDesc::new(
                FrameResourceId::ReactiveMask,
                ResourceFormat::R8Unorm,
                render_w,
                render_h,
                true,
            ))?;
            self.add_resource(ResourceDesc::new(
                FrameResourceId::TemporalColor,
                color_format,
                render_w,
                render_h,
                true,
            ))?;
            self.add_resource(ResourceDesc::new(
                FrameResourceId::HistoryColor,
                color_format,
                render_w,
                render_h,
                false,
            ))?;

            self.add_pass(
                PassNode::new(PassId::TemporalProducers)
                    .try_with_read(FrameResourceId::LinearDepth)?
                    .try_with_write(FrameResourceId::MotionVectors)?
                    .try_with_write(FrameResourceId::ReactiveMask)?,
            )?;
            self.add_pass(
                PassNode::new(PassId::TemporalLinearDepth)
                    .try_with_read(FrameResourceId::LinearDepth)?
                    .try_with_write(FrameResourceId::TemporalLinearDepth)?,
            )?;
            self.add_pass(
                PassNode::new(PassId::TemporalResolve)
                    .try_with_read(FrameResourceId::SceneColor)?
                    .try_with_read(FrameResourceId::TemporalLinearDepth)?
                    .try_with_read(FrameResourceId::MotionVectors)?
                    .try_with_read(FrameResourceId::ReactiveMask)?
                    .try_with_write(FrameResourceId::TemporalColor)?,
            )?;
            self.add_pass(
                PassNode::new(PassId::HistoryPublication)
                    .try_with_read(FrameResourceId::TemporalColor)?
                    .try_with_write(FrameResourceId::HistoryColor)?,
            )?;
        }

        let output_source = if temporal_enabled {
            FrameResourceId::TemporalColor
        } else {
            FrameResourceId::SceneColor
        };

        if profile.bloom_enabled && profile.hdr_enabled {
            self.add_resource(
                ResourceDesc::new(
                    FrameResourceId::BloomIntermediate(0),
                    ResourceFormat::Rgba16Float,
                    render_w,
                    render_h,
                    true,
                )
                .with_resolution_scale(ResolutionScale::Half),
            )?;
            self.add_pass(
                PassNode::new(PassId::BloomExtract)
                    .try_with_read(output_source)?
                    .try_with_write(FrameResourceId::BloomIntermediate(0))?,
            )?;
            self.add_pass(
                PassNode::new(PassId::BloomComposite)
                    .try_with_read(output_source)?
                    .try_with_read(FrameResourceId::BloomIntermediate(0))?
                    .try_with_write(FrameResourceId::OutputSurface)?,
            )?;
        } else {
            self.add_pass(
                PassNode::new(PassId::SdrOutputComposite)
                    .try_with_read(output_source)?
                    .try_with_write(FrameResourceId::OutputSurface)?,
            )?;
        }

        Ok(())
    }

    /// Compile passes using the builder's active `Anvil` tier.
    pub fn compile(
        &self,
        vram_target_budget: Option<u64>,
    ) -> Result<CompiledSchedule, FrameGraphError> {
        compiler::compile_graph(
            &self.passes,
            self.pass_count,
            &self.resources,
            self.resource_count,
            self.temporal,
            self.active_tier,
            vram_target_budget,
        )
    }

    /// Compile passes for an explicit `Anvil H0..H6` tier and optional VRAM budget.
    pub fn compile_for_tier(
        &self,
        anvil_tier: u8,
        vram_target_budget: Option<u64>,
    ) -> Result<CompiledSchedule, FrameGraphError> {
        compiler::compile_graph(
            &self.passes,
            self.pass_count,
            &self.resources,
            self.resource_count,
            self.temporal,
            anvil_tier,
            vram_target_budget,
        )
    }
}

#[cfg(test)]
mod tests;
