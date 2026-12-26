//! Viewport WGSL shader source catalog for Etalon rendering passes.

pub const SPECTRAL_WGSL: &str = include_str!("spectral.wgsl");
pub const AMBIENT_WGSL: &str = concat!(include_str!("spectral.wgsl"), include_str!("ambient.wgsl"));
pub const PROJECTOR_WGSL: &str = concat!(
    include_str!("spectral.wgsl"),
    include_str!("projector.wgsl")
);
pub const SHADOW_RECEIVER_WGSL: &str = include_str!("shadow_receiver.wgsl");
pub const MESH_WGSL: &str = concat!(
    include_str!("shadow_receiver.wgsl"),
    include_str!("mesh.wgsl")
);
pub const MESH_WEBGL2_FAST_WGSL: &str = include_str!("mesh_webgl2_fast.wgsl");
pub const WATER_WGSL: &str = include_str!("water.wgsl");
pub const HYDROLOGIC_OPTICS_WGSL: &str = include_str!("hydrologic_optics.wgsl");
pub const SUN_SHADOW_WGSL: &str = include_str!("sun_shadow.wgsl");
pub const AO_PREPASS_WGSL: &str = include_str!("ao_prepass.wgsl");
pub const AO_GENERATE_WGSL: &str = include_str!("ao_generate.wgsl");
pub const AO_TEMPORAL_DENOISE_WGSL: &str = include_str!("ao_temporal_denoise.wgsl");
pub const TERRAIN_WGSL: &str = concat!(
    include_str!("shadow_receiver.wgsl"),
    include_str!("terrain.wgsl")
);
pub const TERRAIN_SHADOW_WGSL: &str = include_str!("terrain_shadow.wgsl");
pub const TERRAIN_AO_PREPASS_WGSL: &str = include_str!("terrain_ao_prepass.wgsl");
pub const SLAB_CULL_INDIRECT_WGSL: &str = include_str!("slab_cull_indirect.wgsl");
pub const SLAB_MESH_WGSL: &str = concat!(
    include_str!("shadow_receiver.wgsl"),
    include_str!("slab_mesh.wgsl")
);
pub const SLAB_SHADOW_WGSL: &str = include_str!("slab_shadow.wgsl");
pub const SLAB_AO_PREPASS_WGSL: &str = include_str!("slab_ao_prepass.wgsl");
pub const BIOME_GRASS_WGSL: &str = concat!(
    include_str!("shadow_receiver.wgsl"),
    include_str!("biome_grass.wgsl")
);
pub const SKY_WGSL: &str = include_str!("sky.wgsl");
pub const OUTPUT_TRANSFORM_WGSL: &str = include_str!("output_transform.wgsl");
pub const OUTPUT_WGSL: &str = concat!(
    include_str!("output_transform.wgsl"),
    include_str!("output_composite.wgsl")
);
pub const TEMPORAL_RESOLVE_WGSL: &str = include_str!("temporal_resolve.wgsl");
pub const TEMPORAL_DEPTH_WGSL: &str = include_str!("temporal_depth.wgsl");
pub const TEMPORAL_OUTPUT_WGSL: &str = concat!(
    include_str!("output_transform.wgsl"),
    include_str!("temporal_output.wgsl")
);
pub const TEMPORAL_MOTION_WGSL: &str = include_str!("temporal_motion.wgsl");
pub const TEMPORAL_REACTIVE_WGSL: &str = include_str!("temporal_reactive.wgsl");
pub const BLOOM_WGSL: &str = concat!(
    include_str!("output_transform.wgsl"),
    include_str!("bloom.wgsl")
);
pub const EPISTEMIC_WGSL: &str = include_str!("epistemic.wgsl");
pub const SCREEN_WGSL: &str = include_str!("screen.wgsl");
pub const EMF_VOLUMETRIC_WGSL: &str = include_str!("emf_volumetric.wgsl");
pub const SURFEL_INSTANCED_WGSL: &str = include_str!("surfel_instanced.wgsl");
pub const ACOUSTIC_VOXEL_CONE_WGSL: &str = include_str!("acoustic_voxel_cone.wgsl");
pub const DEFERRED_RESOLVE_WGSL: &str = include_str!("deferred_resolve.wgsl");
pub const HOLOGRAPHIC_WGSL: &str = concat!(
    include_str!("spectral.wgsl"),
    include_str!("holographic.wgsl")
);
pub const SWE_SOLVER_WGSL: &str = include_str!("swe_solver.wgsl");
pub const PRECIPITATION_WGSL: &str = include_str!("precipitation.wgsl");
pub const CLUSTER_LIGHT_WGSL: &str = include_str!("cluster_light.wgsl");
pub const SGGX_MICROFLAKE_WGSL: &str = include_str!("sggx_microflake.wgsl");
pub const FOLIAGE_LOD_WGSL: &str = include_str!("foliage_lod.wgsl");
pub const TEMPORAL_WARP_WGSL: &str = include_str!("temporal_warp.wgsl");
pub const TILE_COMPACTION_WGSL: &str = include_str!("tile_compaction.wgsl");
pub const INSTANCE_CULL_INDIRECT_WGSL: &str = include_str!("instance_cull_indirect.wgsl");
pub const MIP_GENERATE_WGSL: &str = include_str!("mip_generate.wgsl");
pub const HOLOGRAPHIC_STANDALONE_WGSL: &str = include_str!("holographic_standalone.wgsl");
pub const VBD_SPATIAL_FILTER_WGSL: &str = include_str!("vbd_spatial_filter.wgsl");
pub const EMF_OPPONENT_DECODE_WGSL: &str = include_str!("emf_opponent_decode.wgsl");
pub const SAUVOLA_RETINEX_WGSL: &str = include_str!("sauvola_retinex.wgsl");
pub const FOURIER_MELLIN_SYNC_WGSL: &str = include_str!("fourier_mellin_sync.wgsl");
pub const TPS_DEWARP_D4_WGSL: &str = include_str!("tps_dewarp_d4.wgsl");
pub const HUBER_SCRATCH_ERASURE_WGSL: &str = include_str!("huber_scratch_erasure.wgsl");
pub const SKIN_MORPH_PARITY_WGSL: &str = include_str!("skin_morph_parity.wgsl");
pub const SVT_FEEDBACK_WGSL: &str = include_str!("svt_feedback.wgsl");
pub const DDGI_TRACE_WGSL: &str = include_str!("ddgi_trace.wgsl");
pub const DDGI_BLEND_WGSL: &str = include_str!("ddgi_blend.wgsl");
pub const GI_GBUF_WGSL: &str = include_str!("gi_gbuf.wgsl");
pub const HZB_DEPTH_WGSL: &str = include_str!("hzb_depth.wgsl");
pub const SSR_HIZ_WGSL: &str = include_str!("ssr_hiz.wgsl");
pub const RT_BVH_GI_WGSL: &str = include_str!("rt_bvh_gi.wgsl");
pub const RT_RAY_QUERY_GI_WGSL: &str = include_str!("rt_ray_query_gi.wgsl");
pub const THERMAL_EMF_WGSL: &str = include_str!("thermal_emf.wgsl");
pub const COHORT_DEFORM_WGSL: &str = include_str!("cohort_deform.wgsl");
pub const MESHLET_CUT_WGSL: &str = include_str!("meshlet_cut.wgsl");
pub const WIND_FIELD_WGSL: &str = include_str!("wind_field.wgsl");
pub const FROXEL_VOLUMETRIC_FOG_WGSL: &str = include_str!("froxel_volumetric_fog.wgsl");
pub const FROXEL_COMPOSITE_WGSL: &str = include_str!("froxel_composite.wgsl");
pub const REFRACTION_GLASS_WGSL: &str = include_str!("refraction_glass.wgsl");
pub const POST_OPTICS_WGSL: &str = include_str!("post_optics.wgsl");
pub const AUTO_EXPOSURE_HISTOGRAM_WGSL: &str = include_str!("auto_exposure_histogram.wgsl");

pub fn etalon_render_wesl_registry(
) -> Result<etalon_wgsl_forge::WeslModuleRegistry, etalon_wgsl_forge::WeslError> {
    let mut reg = etalon_wgsl_forge::WeslModuleRegistry::new();
    etalon_wgsl_forge::wesl_stdlib::showcase::register_showcase_modules(&mut reg)?;
    reg.register_or_replace("etalon::render::spectral", SPECTRAL_WGSL)?;
    reg.register_or_replace("etalon::render::output_transform", OUTPUT_TRANSFORM_WGSL)?;
    reg.register_or_replace("etalon::render::sky", SKY_WGSL)?;
    reg.register_or_replace("etalon::render::epistemic", EPISTEMIC_WGSL)?;
    reg.register_or_replace("etalon::render::sggx_microflake", SGGX_MICROFLAKE_WGSL)?;
    Ok(reg)
}

#[cfg(test)]
mod emf_tests {
    include!("emf_tests_abi.rs");
    include!("emf_tests_webgl2.rs");
}
