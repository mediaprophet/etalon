// Copyright (c) 2026 Timothy Charles Holborn. Licensed under CC BY-NC-ND 4.0

use super::super::quality_profiles::{QualityTier, RenderQualityProfile};
use super::super::temporal_resolve::TemporalResolveConfig;
use super::*;

fn balanced_profile() -> RenderQualityProfile {
    RenderQualityProfile {
        tier: QualityTier::Balanced, render_scale_bps: 8_500, shadows_enabled: true,
        shadow_map_dimension: 1024, shadow_cascade_count: 2, ambient_occlusion_enabled: true,
        ao_scale_bps: 5_000, bloom_enabled: true, bloom_levels: 3,
        texture_residency_bytes: 512 * 1024 * 1024, hdr_enabled: true,
        volume_projection_enabled: false,
    }
}

fn conservative_profile() -> RenderQualityProfile {
    RenderQualityProfile {
        tier: QualityTier::Conservative, render_scale_bps: 5_000, shadows_enabled: false,
        shadow_map_dimension: 0, shadow_cascade_count: 0, ambient_occlusion_enabled: false,
        ao_scale_bps: 0, bloom_enabled: false, bloom_levels: 0,
        texture_residency_bytes: 64 * 1024 * 1024, hdr_enabled: false,
        volume_projection_enabled: false,
    }
}

#[test]
fn frame_graph_empty_compiles_cleanly() {
    let schedule = FrameGraphBuilder::new().compile(None).expect("empty schedule");
    assert_eq!(schedule.pass_count, 0);
    assert_eq!(schedule.total_resource_bytes, 0);
    assert_eq!(schedule.aliased_transient_bytes, 0);
    assert_eq!(schedule.unaliased_transient_bytes, 0);
}

#[test]
fn frame_graph_topological_order_is_deterministic() {
    let mut builder = FrameGraphBuilder::new();
    builder.add_pass(
        PassNode::new(PassId::ForwardLighting)
            .with_read(FrameResourceId::ShadowCascade(0))
            .with_write(FrameResourceId::SceneColor),
    ).unwrap();
    builder.add_pass(
        PassNode::new(PassId::ShadowCascade(0)).with_write(FrameResourceId::ShadowCascade(0)),
    ).unwrap();
    let schedule = builder.compile(None).expect("valid DAG");
    assert_eq!(schedule.pass_count, 2);
    assert_eq!(schedule.passes[0], Some(PassId::ShadowCascade(0)));
    assert_eq!(schedule.passes[1], Some(PassId::ForwardLighting));
}

#[test]
fn frame_graph_detects_cycles() {
    let mut builder = FrameGraphBuilder::new();
    builder.add_pass(
        PassNode::new(PassId::ShadowCascade(0))
            .with_read(FrameResourceId::SceneColor)
            .with_write(FrameResourceId::ShadowCascade(0)),
    ).unwrap();
    builder.add_pass(
        PassNode::new(PassId::ForwardLighting)
            .with_read(FrameResourceId::ShadowCascade(0))
            .with_write(FrameResourceId::SceneColor),
    ).unwrap();
    assert_eq!(builder.compile(None).err(), Some(FrameGraphError::CyclicDependency));
}

#[test]
fn frame_graph_rejects_missing_producer_fail_closed() {
    let mut builder = FrameGraphBuilder::new();
    builder.add_resource(ResourceDesc::new(
        FrameResourceId::AoVisibility, ResourceFormat::R8Unorm, 640, 360, true,
    )).unwrap();
    builder.add_pass(
        PassNode::new(PassId::ForwardLighting)
            .with_read(FrameResourceId::AoVisibility)
            .with_write(FrameResourceId::SceneColor),
    ).unwrap();
    assert_eq!(builder.compile(None).err(), Some(FrameGraphError::UnsatisfiedDependency));
}

#[test]
fn frame_graph_prunes_disabled_passes() {
    let mut builder = FrameGraphBuilder::new();
    builder.add_pass(
        PassNode::new(PassId::AoCompute)
            .with_write(FrameResourceId::AoVisibility)
            .with_enabled(false),
    ).unwrap();
    builder.add_pass(
        PassNode::new(PassId::ForwardLighting).with_write(FrameResourceId::SceneColor),
    ).unwrap();
    let schedule = builder.compile(None).expect("schedule");
    assert_eq!(schedule.pass_count, 1);
    assert_eq!(schedule.passes[0], Some(PassId::ForwardLighting));
    assert_eq!(schedule.prune_reason(PassId::AoCompute), Some(PruneReason::Disabled));
}

#[test]
fn frame_graph_admits_64_passes_and_96_resources_and_rejects_overflow() {
    let mut builder = FrameGraphBuilder::new();
    for r in 0..MAX_RESOURCES {
        builder.add_resource(ResourceDesc::new(
            FrameResourceId::Custom(r as u64), ResourceFormat::Rgba8Unorm, 256, 256, true,
        )).unwrap();
    }
    assert_eq!(
        builder.add_resource(ResourceDesc::new(
            FrameResourceId::Custom(MAX_RESOURCES as u64), ResourceFormat::Rgba8Unorm, 256, 256, true,
        )),
        Err(FrameGraphError::ResourceLimitExceeded)
    );
    for p in 0..MAX_PASSES {
        let mut node = PassNode::new(PassId::Custom(p as u64));
        if p > 0 { node = node.with_read(FrameResourceId::Custom((p - 1) as u64)); }
        builder.add_pass(node.with_write(FrameResourceId::Custom(p as u64))).unwrap();
    }
    assert_eq!(
        builder.add_pass(PassNode::new(PassId::Custom(MAX_PASSES as u64))),
        Err(FrameGraphError::PassLimitExceeded)
    );
    let schedule = builder.compile(None).expect("64-pass 96-resource graph");
    assert_eq!(schedule.pass_count, MAX_PASSES);
    assert_eq!(schedule.passes[0], Some(PassId::Custom(0)));
    assert_eq!(schedule.passes[MAX_PASSES - 1], Some(PassId::Custom((MAX_PASSES - 1) as u64)));
    assert!(schedule.aliased_transient_bytes < schedule.unaliased_transient_bytes);
}

#[test]
fn frame_graph_resolution_scale_exact_sizing() {
    let full = ResourceDesc::new(FrameResourceId::SceneColor, ResourceFormat::Rgba16Float, 1920, 1080, true);
    let half = full.with_resolution_scale(ResolutionScale::Half);
    let quarter = full.with_resolution_scale(ResolutionScale::Quarter);
    assert_eq!(full.scaled_dimensions(), (1920, 1080));
    assert_eq!(half.scaled_dimensions(), (960, 540));
    assert_eq!(quarter.scaled_dimensions(), (480, 270));
    assert_eq!(full.byte_size(), Some(1920u64 * 1080 * 8));
    assert_eq!(half.byte_size(), Some(960u64 * 540 * 8));
    assert_eq!(quarter.byte_size(), Some(480u64 * 270 * 8));
    let odd = ResourceDesc::new(FrameResourceId::AoVisibility, ResourceFormat::R8Unorm, 1921, 1081, true)
        .with_resolution_scale(ResolutionScale::Half);
    assert_eq!(odd.scaled_dimensions(), (961, 541));
    assert_eq!(odd.byte_size(), Some(961u64 * 541));
}

#[test]
fn frame_graph_transient_vram_aliasing_packs_non_overlapping_lifetimes() {
    let mut builder = FrameGraphBuilder::new();
    for id in 0u64..4 {
        builder.add_resource(ResourceDesc::new(
            FrameResourceId::Custom(id), ResourceFormat::Rgba16Float, 1024, 1024, true,
        )).unwrap();
    }
    builder.add_pass(PassNode::new(PassId::Custom(0)).with_write(FrameResourceId::Custom(0))).unwrap();
    builder.add_pass(PassNode::new(PassId::Custom(1)).with_read(FrameResourceId::Custom(0)).with_write(FrameResourceId::Custom(1))).unwrap();
    builder.add_pass(PassNode::new(PassId::Custom(2)).with_read(FrameResourceId::Custom(1)).with_write(FrameResourceId::Custom(2))).unwrap();
    builder.add_pass(PassNode::new(PassId::Custom(3)).with_read(FrameResourceId::Custom(2)).with_write(FrameResourceId::Custom(3))).unwrap();

    let one_target = 1024u64 * 1024 * 8;
    let schedule = builder.compile(None).expect("aliased chain");
    assert_eq!(schedule.unaliased_transient_bytes, one_target * 4);
    assert_eq!(schedule.aliased_transient_bytes, one_target * 2);
    assert_eq!(schedule.peak_transient_bytes, schedule.aliased_transient_bytes);
    assert_eq!(schedule.alias_slot_count, 2);
    assert_eq!(schedule.alias_slot_for(FrameResourceId::Custom(0)), schedule.alias_slot_for(FrameResourceId::Custom(2)));
    assert_ne!(schedule.alias_slot_for(FrameResourceId::Custom(0)), schedule.alias_slot_for(FrameResourceId::Custom(1)));
}

#[test]
fn frame_graph_anvil_tier_pruning_h0_to_h6() {
    let mut builder = FrameGraphBuilder::new();
    builder.add_pass(PassNode::new(PassId::OpaqueScenePass).with_tier_range(0, 6).with_write(FrameResourceId::SceneColor)).unwrap();
    builder.add_pass(PassNode::new(PassId::DdgiTrace).with_tier_range(2, 6).with_queue_affinity(QueueAffinity::AsyncCompute).with_write(FrameResourceId::DdgiIrradiance)).unwrap();
    builder.add_pass(PassNode::new(PassId::RtGi).with_tier_range(4, 6).with_gpu_affinity(MultiGpuAffinity::SecondaryCompute).with_write(FrameResourceId::SsrReflections)).unwrap();

    let h0 = builder.compile_for_tier(0, None).expect("H0");
    assert!(h0.contains(PassId::OpaqueScenePass));
    assert!(!h0.contains(PassId::DdgiTrace));
    assert!(!h0.contains(PassId::RtGi));
    assert_eq!(h0.prune_reason(PassId::DdgiTrace), Some(PruneReason::TierOutOfRange));

    let h2 = builder.compile_for_tier(2, None).expect("H2");
    assert!(h2.contains(PassId::DdgiTrace) && !h2.contains(PassId::RtGi));

    let h5 = builder.compile_for_tier(5, None).expect("H5");
    assert!(h5.contains(PassId::OpaqueScenePass) && h5.contains(PassId::DdgiTrace) && h5.contains(PassId::RtGi));
    let rt_idx = h5.pass_index(PassId::RtGi).unwrap();
    assert_eq!(h5.pass_gpu_affinity[rt_idx], MultiGpuAffinity::SecondaryCompute);

    assert_eq!(
        builder.compile_for_tier(7, None).err(),
        Some(FrameGraphError::InvalidTierRange { min_tier: 7, max_tier: MAX_ANVIL_TIER })
    );
}

#[test]
fn frame_graph_atomic_fx_group_swaps_to_fallback_on_partial_failure() {
    let mut builder = FrameGraphBuilder::new();
    builder.add_resource(ResourceDesc::new(
        FrameResourceId::DdgiIrradiance, ResourceFormat::Rgba16Float, 128, 128, true,
    )).unwrap();
    builder.add_pass(PassNode::new(PassId::DdgiTrace).with_group(10).with_required(true).with_write(FrameResourceId::DdgiIrradiance)).unwrap();
    builder.add_pass(PassNode::new(PassId::DdgiBlend).with_group(10).with_required(true).with_capability_ok(false).with_read(FrameResourceId::DdgiIrradiance).with_write(FrameResourceId::SceneColor)).unwrap();
    builder.add_pass(PassNode::new(PassId::IblConvolve).with_group(11).with_fallback_of(10).with_write(FrameResourceId::SceneColor)).unwrap();

    let schedule = builder.compile(None).expect("fallback swap succeeds");
    assert!(!schedule.contains(PassId::DdgiTrace));
    assert!(!schedule.contains(PassId::DdgiBlend));
    assert!(schedule.contains(PassId::IblConvolve));
    assert_eq!(schedule.prune_reason(PassId::DdgiTrace), Some(PruneReason::GroupRolledBack));
    assert_eq!(schedule.prune_reason(PassId::DdgiBlend), Some(PruneReason::GroupRolledBack));
    assert_eq!(schedule.summary().group_fallback_count, 1);
}

#[test]
fn frame_graph_required_group_fails_closed_without_valid_fallback() {
    let mut builder = FrameGraphBuilder::new();
    builder.add_pass(PassNode::new(PassId::DdgiTrace).with_group(7).with_required(true).with_capability_ok(false).with_write(FrameResourceId::DdgiIrradiance)).unwrap();
    assert_eq!(builder.compile(None).err(), Some(FrameGraphError::GroupFallbackFailed { group_id: 7 }));
}

#[test]
fn frame_graph_queue_and_gpu_affinity_preserved_in_schedule() {
    let mut builder = FrameGraphBuilder::new();
    builder.add_pass(PassNode::new(PassId::ThermalEmfSolve).with_queue_affinity(QueueAffinity::ExternalCudaInterop).with_gpu_affinity(MultiGpuAffinity::SecondaryCompute).with_write(FrameResourceId::ThermalEmfField)).unwrap();
    builder.add_pass(PassNode::new(PassId::WindField).with_queue_affinity(QueueAffinity::AsyncCompute).with_gpu_affinity(MultiGpuAffinity::Any).with_write(FrameResourceId::WindField)).unwrap();
    builder.add_pass(PassNode::new(PassId::OpaqueScenePass).with_read(FrameResourceId::ThermalEmfField).with_read(FrameResourceId::WindField).with_write(FrameResourceId::SceneColor)).unwrap();

    let schedule = builder.compile(None).expect("multi-queue schedule");
    let t_idx = schedule.pass_index(PassId::ThermalEmfSolve).unwrap();
    let w_idx = schedule.pass_index(PassId::WindField).unwrap();
    let o_idx = schedule.pass_index(PassId::OpaqueScenePass).unwrap();
    assert_eq!(schedule.pass_queues[t_idx], QueueAffinity::ExternalCudaInterop);
    assert_eq!(schedule.pass_gpu_affinity[t_idx], MultiGpuAffinity::SecondaryCompute);
    assert_eq!(schedule.pass_queues[w_idx], QueueAffinity::AsyncCompute);
    assert_eq!(schedule.pass_gpu_affinity[w_idx], MultiGpuAffinity::Any);
    assert_eq!(schedule.pass_queues[o_idx], QueueAffinity::Graphics);
    assert_eq!(schedule.pass_gpu_affinity[o_idx], MultiGpuAffinity::Primary);
    let summary = schedule.summary();
    assert_eq!(summary.cuda_interop_pass_count, 1);
    assert_eq!(summary.async_compute_pass_count, 1);
    assert_eq!(summary.graphics_pass_count, 1);
}

#[test]
fn frame_graph_configures_from_balanced_profile() {
    let mut builder = FrameGraphBuilder::new();
    builder.configure_from_profile(&balanced_profile(), 1920, 1080).expect("configure profile");
    let schedule = builder.compile(None).expect("compiled schedule");
    assert!(schedule.pass_count >= 5);
    let forward_idx = schedule.pass_index(PassId::ForwardLighting).unwrap();
    let depth_idx = schedule.pass_index(PassId::DepthPrepass).unwrap();
    let bloom_idx = schedule.pass_index(PassId::BloomComposite).unwrap();
    assert!(depth_idx < forward_idx && forward_idx < bloom_idx);
}

#[test]
fn frame_graph_configures_conservative_no_ao_no_hdr_fallback() {
    let mut builder = FrameGraphBuilder::new();
    builder.configure_from_profile(&conservative_profile(), 1280, 720).expect("configure conservative");
    let schedule = builder.compile(None).expect("conservative schedule");
    assert_eq!(schedule.passes[0], Some(PassId::ForwardLighting));
    assert_eq!(schedule.passes[1], Some(PassId::SdrOutputComposite));
    assert_eq!(schedule.pass_count, 2);
}

#[test]
fn frame_graph_budget_refusal_fails_closed() {
    let mut builder = FrameGraphBuilder::new();
    builder.add_resource(ResourceDesc::new(FrameResourceId::SceneColor, ResourceFormat::Rgba16Float, 3840, 2160, false)).unwrap();
    let bytes = 3840u64 * 2160 * 8;
    let budget_too_small = bytes / 2;
    assert_eq!(
        builder.compile(Some(budget_too_small)).expect_err("over budget"),
        FrameGraphError::BudgetExceeded { required: bytes, budget: budget_too_small }
    );
}

#[test]
fn temporal_output_schedule_resolves_before_history_and_final_transform() {
    let mut builder = FrameGraphBuilder::new();
    let mut profile = balanced_profile();
    profile.render_scale_bps = 10_000;
    profile.shadows_enabled = false;
    profile.ambient_occlusion_enabled = false;
    profile.bloom_enabled = false;
    profile.hdr_enabled = false;
    let temporal = TemporalResolveConfig {
        enabled: true, motion_vectors_available: true, reactive_mask_available: true,
        history_valid: true, reset_history: false,
    };
    builder.configure_from_profile_with_temporal(&profile, 1280, 720, temporal).expect("configure");
    let schedule = builder.compile(None).expect("compile");
    let t = schedule.pass_index(PassId::TemporalResolve).unwrap();
    let h = schedule.pass_index(PassId::HistoryPublication).unwrap();
    let d = schedule.pass_index(PassId::TemporalLinearDepth).unwrap();
    let o = schedule.pass_index(PassId::SdrOutputComposite).unwrap();
    assert!(d < t && t < h && h < o);
    assert!(!schedule.temporal.reset_history && schedule.temporal.is_complete() && schedule.temporal_order_is_valid());
}

#[test]
fn temporal_schedule_falls_back_without_reactive_or_motion_inputs() {
    let mut builder = FrameGraphBuilder::new();
    builder.configure_from_profile_with_temporal(
        &conservative_profile(), 640, 360,
        TemporalResolveConfig { enabled: true, motion_vectors_available: false, reactive_mask_available: false, history_valid: true, reset_history: false },
    ).expect("configure fallback");
    let schedule = builder.compile(None).expect("compile fallback");
    assert!(!schedule.contains(PassId::TemporalResolve));
    assert_eq!(schedule.passes[0], Some(PassId::ForwardLighting));
    assert_eq!(schedule.passes[1], Some(PassId::SdrOutputComposite));
    assert_eq!(schedule.temporal, TemporalOutputSchedule::disabled());
    assert!(schedule.temporal_order_is_valid());
}

#[test]
fn frame_graph_duplicate_read_edge_does_not_cause_false_cycle() {
    let mut builder = FrameGraphBuilder::new();
    builder.add_pass(
        PassNode::new(PassId::Custom(0)).with_write(FrameResourceId::Custom(0)),
    ).unwrap();
    builder.add_pass(
        PassNode::new(PassId::Custom(1))
            .with_read(FrameResourceId::Custom(0))
            .with_read(FrameResourceId::Custom(0))
            .with_write(FrameResourceId::Custom(1)),
    ).unwrap();
    let schedule = builder.compile(None).expect("deduplicated edge must not cycle");
    assert_eq!(schedule.pass_count, 2);
    assert_eq!(schedule.passes[0], Some(PassId::Custom(0)));
    assert_eq!(schedule.passes[1], Some(PassId::Custom(1)));
}

#[test]
fn frame_graph_waw_hazard_orders_sequential_writers() {
    let mut builder = FrameGraphBuilder::new();
    builder.add_pass(PassNode::new(PassId::Custom(10)).with_write(FrameResourceId::SceneColor)).unwrap();
    builder.add_pass(PassNode::new(PassId::Custom(11)).with_write(FrameResourceId::SceneColor)).unwrap();
    builder.add_pass(PassNode::new(PassId::Custom(12)).with_write(FrameResourceId::SceneColor)).unwrap();
    let schedule = builder.compile(None).expect("WAW chain compiles deterministically");
    assert_eq!(schedule.passes[0], Some(PassId::Custom(10)));
    assert_eq!(schedule.passes[1], Some(PassId::Custom(11)));
    assert_eq!(schedule.passes[2], Some(PassId::Custom(12)));
}

#[test]
fn frame_graph_budget_uses_aligned_aliased_transient_bytes() {
    let mut builder = FrameGraphBuilder::new();
    builder.add_resource(ResourceDesc::new(
        FrameResourceId::Custom(0), ResourceFormat::R8Unorm, 100, 1, true,
    )).unwrap();
    builder.add_pass(
        PassNode::new(PassId::Custom(0)).with_write(FrameResourceId::Custom(0)),
    ).unwrap();
    assert_eq!(
        builder.compile(Some(200)).expect_err("must enforce 256-byte aligned budget"),
        FrameGraphError::BudgetExceeded { required: 256, budget: 200 }
    );
    let ok = builder.compile(Some(256)).expect("exact aligned budget succeeds");
    assert_eq!(ok.aliased_transient_bytes, 100);
    assert_eq!(ok.aligned_aliased_transient_bytes, 256);
}

#[test]
fn frame_graph_standalone_fallback_distinct_outcome_and_picks_first() {
    let mut builder = FrameGraphBuilder::new();
    builder.add_pass(
        PassNode::new(PassId::DdgiTrace)
            .with_group(20)
            .with_required(true)
            .with_capability_ok(false)
            .with_write(FrameResourceId::DdgiIrradiance),
    ).unwrap();
    builder.add_pass(
        PassNode::new(PassId::IblConvolve)
            .with_fallback_of(20)
            .with_write(FrameResourceId::SceneColor),
    ).unwrap();
    builder.add_pass(
        PassNode::new(PassId::Custom(99))
            .with_fallback_of(20)
            .with_write(FrameResourceId::SceneColor),
    ).unwrap();

    let schedule = builder.compile(None).expect("standalone fallback succeeds");
    assert!(schedule.contains(PassId::IblConvolve));
    assert!(!schedule.contains(PassId::Custom(99)));
    assert_eq!(schedule.prune_reason(PassId::Custom(99)), Some(PruneReason::FallbackUnused));
    assert_eq!(schedule.summary().group_fallback_count, 1);
    assert_eq!(
        schedule.group_outcomes[0],
        Some(GroupTransactionOutcome::StandaloneFallbackCommitted {
            primary_group_id: 20,
            fallback_pass: PassId::IblConvolve,
        })
    );
}

#[test]
fn frame_graph_try_with_dependencies_fails_closed_past_limit() {
    let mut node = PassNode::new(PassId::Custom(0));
    for i in 0..MAX_PASS_DEPENDENCIES {
        node = node.try_with_read(FrameResourceId::Custom(i as u64)).expect("within read limit");
        node = node.try_with_write(FrameResourceId::Custom(100 + i as u64)).expect("within write limit");
    }
    assert_eq!(
        node.try_with_read(FrameResourceId::Custom(999)).err(),
        Some(FrameGraphError::DependencyLimitExceeded)
    );
    assert_eq!(
        node.try_with_write(FrameResourceId::Custom(998)).err(),
        Some(FrameGraphError::DependencyLimitExceeded)
    );
}
