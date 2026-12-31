//! Decoupled volumetric, HUD, and EMF rendering substrate.

#[cfg(test)]
mod ao_normal_tests;

pub mod emf;
pub mod hud;
pub mod output_adaptation;
pub mod output_adaptation_out07;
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
pub mod anvil_runtime;
pub mod control;
pub mod correlated_wind;
pub mod frame_lock;
pub mod frame_quality;
pub mod froxel_fog;
pub mod geo_viewport;
pub mod gpu_timestamp_profiler;
pub mod ibl_cubemap;
pub mod live_presence;
pub mod meshlet_dag;
pub mod observer_lenses;
pub mod post_optics;
pub mod prism_webgl2;
pub mod readback_pool;
pub mod seeded_noise;
pub mod shader_contracts;
pub mod shaders;
pub mod skeletal;
pub mod spatial_math;
pub mod spectral;
pub mod studio_story;
pub mod surface_frames;
pub mod terrain;
pub mod texture_codec;
pub mod token_crest;
pub mod ui_canvas;
pub mod vegetation;
pub mod verification_telemetry;
pub mod visibility_cohorts;
pub mod water_surface;
pub mod webizen_core;

pub use anvil_runtime::{
    validate_no_silent_downgrade, verify_monotonic_tier_progression, verify_tier_slice,
    AnvilAoMode, AnvilGiLadderTier, AnvilRuntimeError, AnvilRuntimeProfile, AnvilSsrMode,
    AnvilTraceSummary, EtalonTierKnobSet, OUTPUT_MODE_OUT01_REC2020_HDR,
    OUTPUT_MODE_OUT06_WEBGL2_ATLAS, OUTPUT_MODE_OUT07_MULTI_FRUSTUM_DISPLAY,
    REFERENCE_SVT_MASTER_DIM_PX,
};
pub use correlated_wind::{
    advect_particulate_step, aerodynamic_drag_load_n_m, aerodynamic_resistance_s_m,
    convective_heat_transfer_h, convective_sensible_flux_w_m2,
    cox_munk_anisotropic_water_roughness, cox_munk_slope_variance, evaporative_latent_flux_w_m2,
    flutter_energy_to_qac_rms, flutter_kinetic_energy_j, magnus_saturation_vapor_pressure_pa,
    sample_advected_gust_wind, thermal_buoyancy_updraft_m_s, validate_direction_envelopes,
    wind_phase_lag_s, AtmosphereWindExtensionGpu, FluidPressureFieldGpu, FlutterEnergyReadbackGpu,
    InstructiveDirectionEnvelopeGpu, ALL_COHORTS_MASK, DIRECTION_MODE_AURA, DIRECTION_MODE_PULSE,
    FLUTTER_ENERGY_COHORT_SLOTS, MAX_ACTIVE_WIND_ENVELOPES, WIND_FIELD_WGSL,
};
pub use frame_lock::{
    CompanionDeviceRole, CompanionSyncMessage, ConicalDomeWedge, FrameLockPacket, FrustumWedge,
    FRAME_LOCK_MAGIC, FRAME_LOCK_VERSION,
};
pub use froxel_fog::{
    evaluate_froxel_column_cpu, froxel_dimensions_for_tier, froxel_slice_depth_m,
    henyey_greenstein_phase, rayleigh_phase, FroxelFogError, FroxelFogUniform, FroxelHardwareTier,
    FroxelSunShadowUniform, FROXEL_COMPOSITE_WGSL, FROXEL_FLAG_SHADOW_ENABLED,
    FROXEL_FLAG_WIND_PLUME_ENABLED, FROXEL_KNOWN_FLAGS, FROXEL_VOLUMETRIC_FOG_WGSL,
    REFRACTION_GLASS_WGSL, SKY_SYNC_MIE_G,
};
pub use shaders::BILATERAL_UPSAMPLE_WGSL;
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
    MeshletCutCountersGpu, MeshletCutUniform, MeshletValidationError, COHORT_FLAG_ACOUSTIC_EMITTER,
    COHORT_FLAG_THERMAL_ACTIVE, COHORT_FLAG_WIND_COUPLED, COHORT_KNOWN_FLAGS,
    MESHLET_ROOT_ERROR_SENTINEL,
};
pub use observer_lenses::{
    compute_stokes_dolp_aolp, compute_stokes_dop, evaluate_observer_lens, ironbow_lwir_ramp,
    okabe_ito_ramp, ObserverLensError, ObserverLensMode, ObserverLensUniform, ObserverSampleInput,
    LENS_FLAG_CVD_OKABE_ITO, LENS_FLAG_PRESERVE_RADIOMETRIC_SCALE,
    LENS_FLAG_SHOW_POLARIZATION_ANGLE, LENS_KNOWN_FLAGS,
};
pub use output_adaptation_out07::{
    evaluate_out07_pixel_reference, validate_out07_shader_prism, MultiFrustumUniforms,
    OffAxisFrustum, Out07DisplayOetf, Out07Error, OA_MODE_OUT07_MULTI_FRUSTUM,
    OUT07_FLAG_APPLY_OVERSCAN_CROP, OUT07_FLAG_BYPASS_WARP_AND_BLEND,
    OUT07_FLAG_ENABLE_HARDING_POST, OUT07_FLAG_HAS_BEZEL_MASK, OUT07_FLAG_USE_LUT_3D,
    OUT07_FLAG_USE_WARP_MAP, OUTPUT_ADAPTATION_OUT07_WGSL,
};
pub use post_optics::{
    amd_cas_sharpen_5tap, apply_subpixel_jitter_to_projection, cas_sharpness_for_tier,
    catmull_rom_5tap_weights, compute_coc_px, halton_jitter_2_3, halton_radical_inverse,
    unjitter_projection, variance_clip_3x3, AutoExposureSummaryGpu, AutoExposureUniform,
    PostOpticsError, PostOpticsUniform, AUTO_EXPOSURE_HISTOGRAM_WGSL, POST_OPTICS_FLAG_BLOOM,
    POST_OPTICS_FLAG_CAS, POST_OPTICS_FLAG_DOF, POST_OPTICS_FLAG_LUT_3D,
    POST_OPTICS_FLAG_MOTION_BLUR, POST_OPTICS_KNOWN_FLAGS, POST_OPTICS_WGSL,
};
#[cfg(feature = "gpu")]
pub use readback_pool::ReadbackStagingPool;
pub use readback_pool::{
    FrameEncoderBudgetGuard, ReadbackChannelKind, ReadbackPoolConfig, ReadbackPoolError,
    ReadbackPoolRingState, ReadbackPoolTelemetry, ReadbackSlotState,
    AUTO_EXPOSURE_STATS_READBACK_BYTES, FLUTTER_ENERGY_READBACK_BYTES,
    MAX_COMMAND_ENCODERS_PER_FRAME, MESHLET_COUNTERS_READBACK_BYTES, READBACK_POOL_MAX_TOTAL_BYTES,
    READBACK_POOL_SLOTS, READBACK_SLOT_MAX_BYTES, THERMAL_PROBE_MAX_READBACK_BYTES,
};
pub use spectral::matter64_emf::{
    EmfWaveState, Matter64Record, SpectralConservationError, SpectralOpticalBands,
    ThermalEnvUniform, ThermalNodeTopology, WaveMatterPreset, WavebandProfile,
    THERMAL_ENV_FLAG_LATENT_EVAP, THERMAL_ENV_FLAG_WIND_CONVECTION,
};
pub use verification_telemetry::{
    strict_no_fallback_enabled, AovOutputMode, PassTraceEntry, RenderFallbackCounters,
    RenderPassTrace, PASS_TRACE_PATH_ENV, STRICT_NO_FALLBACK_ENV,
};
