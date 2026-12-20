//! Decoupled volumetric, HUD, and EMF rendering substrate.

#[cfg(test)]
mod ao_normal_tests;

pub mod emf;
pub mod hud;
pub mod output_adaptation;
pub mod scene_contract;
#[cfg(feature = "gpu")]
pub mod volumetric;

pub use emf::{
    checked_field_bytes, checked_grid_cell_count, EmfFieldCell, EmfSliceUniform,
    EMF_VOLUMETRIC_WGSL,
};
#[cfg(feature = "gpu")]
pub use emf::{EmfPipeline, EmfPipelineDesc};
pub use hud::{
    AlignItems, ComputedUiRect, Edges, FlexDirection, HudVertex, JustifyContent, Margin, Padding,
    SizeRule, UiLayoutNode, UiLayoutStyle, UiLayoutTree, MAX_UI_NODES, NO_UI_NODE,
};
pub use scene_contract::{FrameCameraPod, ManifoldProjectionPod};
#[cfg(feature = "gpu")]
pub use volumetric::{
    CameraUniform, HolographicNodeGpu, ObserverStandpointUniform, VolumetricPipeline,
    HOLOGRAPHIC_WGSL,
};

#[cfg(feature = "gpu")]
pub mod mesh_normals;
#[cfg(feature = "gpu")]
pub mod shadow_math;
#[cfg(feature = "gpu")]
pub mod targets;
#[cfg(feature = "gpu")]
pub mod texture_mips;

#[cfg(feature = "gpu")]
pub mod holographic;
#[cfg(feature = "gpu")]
pub mod picking;
#[cfg(feature = "gpu")]
pub mod texture_layout;

#[cfg(feature = "gpu")]
pub mod temporal;
#[cfg(feature = "gpu")]
pub mod temporal_producers;

#[cfg(feature = "gpu")]
pub mod bloom;
#[cfg(feature = "gpu")]
pub mod output_pass;

#[cfg(feature = "gpu")]
pub mod ao;
#[cfg(feature = "gpu")]
pub mod shadows;

#[cfg(feature = "gpu")]
pub mod picking_readback;

#[cfg(feature = "gpu")]
pub mod readback;

#[cfg(feature = "gpu")]
pub mod compute_readback;

#[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
pub mod vbd_spatial_filter;

#[cfg(feature = "gpu")]
pub mod biome_scatter;
#[cfg(feature = "gpu")]
pub mod indirect_cull;
pub mod instance_culling;
#[cfg(feature = "gpu")]
pub mod instance_stream;
#[cfg(feature = "gpu")]
pub mod mesh_slab;

#[cfg(feature = "gpu")]
pub mod materials;

#[cfg(feature = "gpu")]
pub mod mesh;

#[cfg(feature = "gpu")]
pub mod texture_residency;

#[cfg(feature = "gpu")]
pub mod lighting;

#[cfg(feature = "gpu")]
pub mod texture_precomputed;

pub mod anchor_vision;
pub mod control;
pub mod frame_lock;
pub mod frame_quality;
pub mod geo_viewport;
pub mod gpu_timestamp_profiler;
pub mod ibl_cubemap;
pub mod live_presence;
pub mod meshlet_dag;
pub mod prism_webgl2;
pub mod shaders;
pub mod skeletal;
pub mod spatial_math;
pub mod spectral;
pub mod studio_story;
pub mod surface_frames;
pub mod terrain;
pub mod texture_codec;
pub mod ui_canvas;
pub mod vegetation;
pub mod verification_telemetry;
pub mod water_surface;
pub mod webizen_core;

pub use frame_lock::{
    CompanionDeviceRole, CompanionSyncMessage, ConicalDomeWedge, FrameLockPacket, FrustumWedge,
    FRAME_LOCK_MAGIC, FRAME_LOCK_VERSION,
};
#[cfg(feature = "gpu")]
pub use gpu_timestamp_profiler::GpuTimestampProfiler;
pub use gpu_timestamp_profiler::{
    decode_timestamp_pairs_to_report, GpuFrameTimingReport, GpuPassTimingSample,
    TARGET_FRAME_BUDGET_MS,
};
pub use meshlet_dag::{
    cpu_select_meshlet_cut, euler_bernoulli_cantilever_deflection_m,
    euler_bernoulli_cantilever_state_m, euler_bernoulli_deformed_vertex_pos_m,
    meshlet_error_threshold_px_for_tier, meshlet_projection_scale, pack_meshlet_lod_tag,
    project_meshlet_error_px, validate_meshlet_clusters_monotonic, CohortDeformUniform,
    CohortDescriptor, CohortRestVertexGpu, CohortValidationError, MeshletClusterGpu,
    MeshletCutCountersGpu, MeshletCutUniform, MeshletValidationError,
    COHORT_FLAG_ACOUSTIC_EMITTER, COHORT_FLAG_THERMAL_ACTIVE, COHORT_FLAG_WIND_COUPLED,
    COHORT_KNOWN_FLAGS, MESHLET_ROOT_ERROR_SENTINEL,
};
pub use spectral::matter64_emf::{
    EmfWaveState, Matter64Record, SpectralConservationError, SpectralOpticalBands,
    ThermalEnvUniform, ThermalNodeTopology, WaveMatterPreset, WavebandProfile,
};
pub use verification_telemetry::{
    strict_no_fallback_enabled, AovOutputMode, PassTraceEntry, RenderFallbackCounters,
    RenderPassTrace, PASS_TRACE_PATH_ENV, STRICT_NO_FALLBACK_ENV,
};
