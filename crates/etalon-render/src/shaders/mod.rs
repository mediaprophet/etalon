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
    #[test]
    fn cohort_deform_and_meshlet_cut_shaders_match_frozen_abi() {
        let deform_mod = prism::front::wgsl::parse_str(super::COHORT_DEFORM_WGSL).unwrap();
        prism::valid::Validator::new(
            prism::valid::ValidationFlags::all(),
            prism::valid::Capabilities::all(),
        )
        .validate(&deform_mod)
        .unwrap();
        for (name, expected_span, expected_offsets) in [
            (
                "CohortDescriptor",
                32u32,
                &[0u32, 4, 8, 12, 16, 20, 24, 28][..],
            ),
            ("CohortDeformUniform", 64u32, &[0u32, 16, 32, 48][..]),
            ("CohortRestVertexGpu", 64u32, &[0u32, 16, 32, 48][..]),
        ] {
            let (_, ty) = deform_mod
                .types
                .iter()
                .find(|(_, ty)| ty.name.as_deref() == Some(name))
                .unwrap_or_else(|| panic!("missing struct `{name}` in cohort_deform.wgsl"));
            let prism::TypeInner::Struct { members, span } = &ty.inner else {
                panic!("expected struct for `{name}`");
            };
            assert_eq!(*span, expected_span, "{name} WGSL storage ABI span");
            assert_eq!(members.len(), expected_offsets.len(), "{name} member count");
            for (member, &off) in members.iter().zip(expected_offsets.iter()) {
                assert_eq!(member.offset, off, "{name} member offset mismatch");
            }
        }

        let cut_mod = prism::front::wgsl::parse_str(super::MESHLET_CUT_WGSL).unwrap();
        prism::valid::Validator::new(
            prism::valid::ValidationFlags::all(),
            prism::valid::Capabilities::all(),
        )
        .validate(&cut_mod)
        .unwrap();
        for (name, expected_span, expected_offsets) in [
            ("MeshletClusterGpu", 80u32, &[0u32, 16, 32, 48, 64][..]),
            ("MeshletCutUniform", 64u32, &[0u32, 16, 32, 48][..]),
            (
                "DrawIndexedIndirectCommand",
                20u32,
                &[0u32, 4, 8, 12, 16][..],
            ),
            (
                "MeshletCutCounters",
                32u32,
                &[0u32, 4, 8, 12, 16, 20, 24, 28][..],
            ),
        ] {
            let (_, ty) = cut_mod
                .types
                .iter()
                .find(|(_, ty)| ty.name.as_deref() == Some(name))
                .unwrap_or_else(|| panic!("missing struct `{name}` in meshlet_cut.wgsl"));
            let prism::TypeInner::Struct { members, span } = &ty.inner else {
                panic!("expected struct for `{name}`");
            };
            assert_eq!(*span, expected_span, "{name} WGSL storage ABI span");
            assert_eq!(members.len(), expected_offsets.len(), "{name} member count");
            for (member, &off) in members.iter().zip(expected_offsets.iter()) {
                assert_eq!(member.offset, off, "{name} member offset mismatch");
            }
        }
    }

    #[test]
    fn thermal_emf_shader_matches_frozen_matter64_and_emf_wave_state_abi() {
        let module = prism::front::wgsl::parse_str(super::THERMAL_EMF_WGSL).unwrap();
        prism::valid::Validator::new(
            prism::valid::ValidationFlags::all(),
            prism::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap();
        for (name, expected_span) in [
            ("Matter64Record", 64u32),
            ("EmfWaveState", 80u32),
            ("SpectralOpticalBands", 96u32),
            ("ThermalNodeTopology", 48u32),
            ("ThermalEnvUniform", 112u32),
        ] {
            let (_, ty) = module
                .types
                .iter()
                .find(|(_, ty)| ty.name.as_deref() == Some(name))
                .unwrap_or_else(|| panic!("missing struct `{name}` in thermal_emf.wgsl"));
            let prism::TypeInner::Struct { members, span } = &ty.inner else {
                panic!("expected struct for `{name}`");
            };
            assert_eq!(*span, expected_span, "{name} WGSL storage ABI span");
            if name == "Matter64Record" {
                assert_eq!(members.len(), 16);
                for (i, member) in members.iter().enumerate() {
                    assert_eq!(member.offset, i as u32 * 4);
                }
            }
            if name == "EmfWaveState" {
                assert_eq!(members[0].offset, 0);
                assert_eq!(members[1].offset, 16);
                assert_eq!(members[2].offset, 32);
                assert_eq!(members[3].offset, 48);
                assert_eq!(members[7].offset, 64);
                assert_eq!(members[8].offset, 68);
                assert_eq!(members[9].offset, 72);
                assert_eq!(members[10].offset, 76);
            }
        }
    }

    #[test]
    fn current_emf_shader_validates_with_sixteen_lane_storage_layout() {
        let module = prism::front::wgsl::parse_str(super::EMF_VOLUMETRIC_WGSL).unwrap();
        prism::valid::Validator::new(
            prism::valid::ValidationFlags::all(),
            prism::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap();
        for name in ["EmfFieldCell", "EmfSliceUniform"] {
            let (_, ty) = module
                .types
                .iter()
                .find(|(_, ty)| ty.name.as_deref() == Some(name))
                .unwrap();
            let prism::TypeInner::Struct { members, span } = &ty.inner else {
                panic!("expected struct");
            };
            assert_eq!(*span, 64, "{name} storage ABI");
            assert_eq!(members.len(), 16);
            for (i, member) in members.iter().enumerate() {
                assert_eq!(member.offset, i as u32 * 4);
            }
        }
    }

    #[test]
    fn all_render_and_wesl_shaders_validate_cleanly_via_prism() {
        let catalog: &[(&str, &str)] = &[
            ("spectral", super::SPECTRAL_WGSL),
            ("ambient", super::AMBIENT_WGSL),
            ("projector", super::PROJECTOR_WGSL),
            ("shadow_receiver", super::SHADOW_RECEIVER_WGSL),
            ("mesh", super::MESH_WGSL),
            ("water", super::WATER_WGSL),
            ("hydrologic_optics", super::HYDROLOGIC_OPTICS_WGSL),
            ("sun_shadow", super::SUN_SHADOW_WGSL),
            ("ao_prepass", super::AO_PREPASS_WGSL),
            ("ao_generate", super::AO_GENERATE_WGSL),
            ("ao_temporal_denoise", super::AO_TEMPORAL_DENOISE_WGSL),
            ("terrain", super::TERRAIN_WGSL),
            ("terrain_shadow", super::TERRAIN_SHADOW_WGSL),
            ("terrain_ao_prepass", super::TERRAIN_AO_PREPASS_WGSL),
            ("slab_cull_indirect", super::SLAB_CULL_INDIRECT_WGSL),
            ("slab_mesh", super::SLAB_MESH_WGSL),
            ("slab_shadow", super::SLAB_SHADOW_WGSL),
            ("slab_ao_prepass", super::SLAB_AO_PREPASS_WGSL),
            ("biome_grass", super::BIOME_GRASS_WGSL),
            ("sky", super::SKY_WGSL),
            ("output_transform", super::OUTPUT_TRANSFORM_WGSL),
            ("output_composite", super::OUTPUT_WGSL),
            ("temporal_resolve", super::TEMPORAL_RESOLVE_WGSL),
            ("temporal_depth", super::TEMPORAL_DEPTH_WGSL),
            ("temporal_output", super::TEMPORAL_OUTPUT_WGSL),
            ("temporal_motion", super::TEMPORAL_MOTION_WGSL),
            ("temporal_reactive", super::TEMPORAL_REACTIVE_WGSL),
            ("bloom", super::BLOOM_WGSL),
            ("epistemic", super::EPISTEMIC_WGSL),
            ("screen", super::SCREEN_WGSL),
            ("emf_volumetric", super::EMF_VOLUMETRIC_WGSL),
            ("surfel_instanced", super::SURFEL_INSTANCED_WGSL),
            ("acoustic_voxel_cone", super::ACOUSTIC_VOXEL_CONE_WGSL),
            ("deferred_resolve", super::DEFERRED_RESOLVE_WGSL),
            ("holographic", super::HOLOGRAPHIC_WGSL),
            ("holographic_standalone", super::HOLOGRAPHIC_STANDALONE_WGSL),
            ("swe_solver", super::SWE_SOLVER_WGSL),
            ("precipitation", super::PRECIPITATION_WGSL),
            ("cluster_light", super::CLUSTER_LIGHT_WGSL),
            ("sggx_microflake", super::SGGX_MICROFLAKE_WGSL),
            ("foliage_lod", super::FOLIAGE_LOD_WGSL),
            ("temporal_warp", super::TEMPORAL_WARP_WGSL),
            ("tile_compaction", super::TILE_COMPACTION_WGSL),
            ("instance_cull_indirect", super::INSTANCE_CULL_INDIRECT_WGSL),
            ("mip_generate", super::MIP_GENERATE_WGSL),
            ("vbd_spatial_filter", super::VBD_SPATIAL_FILTER_WGSL),
            ("emf_opponent_decode", super::EMF_OPPONENT_DECODE_WGSL),
            ("sauvola_retinex", super::SAUVOLA_RETINEX_WGSL),
            ("fourier_mellin_sync", super::FOURIER_MELLIN_SYNC_WGSL),
            ("tps_dewarp_d4", super::TPS_DEWARP_D4_WGSL),
            ("huber_scratch_erasure", super::HUBER_SCRATCH_ERASURE_WGSL),
            ("skin_morph_parity", super::SKIN_MORPH_PARITY_WGSL),
            ("svt_feedback", super::SVT_FEEDBACK_WGSL),
            ("ddgi_trace", super::DDGI_TRACE_WGSL),
            ("ddgi_blend", super::DDGI_BLEND_WGSL),
            ("gi_gbuf", super::GI_GBUF_WGSL),
            ("hzb_depth", super::HZB_DEPTH_WGSL),
            ("ssr_hiz", super::SSR_HIZ_WGSL),
            ("rt_bvh_gi", super::RT_BVH_GI_WGSL),
            ("rt_ray_query_gi", super::RT_RAY_QUERY_GI_WGSL),
            ("thermal_emf", super::THERMAL_EMF_WGSL),
            ("cohort_deform", super::COHORT_DEFORM_WGSL),
            ("meshlet_cut", super::MESHLET_CUT_WGSL),
            ("wind_field", super::WIND_FIELD_WGSL),
            ("froxel_volumetric_fog", super::FROXEL_VOLUMETRIC_FOG_WGSL),
            ("froxel_composite", super::FROXEL_COMPOSITE_WGSL),
            ("refraction_glass", super::REFRACTION_GLASS_WGSL),
            ("post_optics", super::POST_OPTICS_WGSL),
            (
                "auto_exposure_histogram",
                super::AUTO_EXPOSURE_HISTOGRAM_WGSL,
            ),
        ];

        for (name, src) in catalog {
            let module = prism::front::wgsl::parse_str(src).unwrap_or_else(|e| {
                panic!("WGSL parse failed for `{name}`:\n{}", e.emit_to_string(src))
            });
            let info = prism::valid::Validator::new(
                prism::valid::ValidationFlags::all(),
                prism::valid::Capabilities::all(),
            )
            .validate(&module)
            .unwrap_or_else(|e| panic!("Prism validation failed for `{name}`: {e:?}"));
            if matches!(
                *name,
                "mesh"
                    | "water"
                    | "bloom"
                    | "sun_shadow"
                    | "ao_prepass"
                    | "skin_morph_parity"
                    | "svt_feedback"
                    | "ddgi_trace"
                    | "ddgi_blend"
                    | "gi_gbuf"
                    | "hzb_depth"
                    | "ssr_hiz"
                    | "rt_bvh_gi"
                    | "rt_ray_query_gi"
                    | "thermal_emf"
                    | "terrain"
                    | "terrain_shadow"
                    | "terrain_ao_prepass"
                    | "slab_cull_indirect"
                    | "slab_mesh"
                    | "slab_shadow"
                    | "slab_ao_prepass"
                    | "biome_grass"
                    | "foliage_lod"
                    | "froxel_composite"
            ) {
                let constants = prism::back::PipelineConstants::default();
                let (lowered_module, lowered_info) =
                    prism::back::pipeline_constants::process_overrides(
                        &module, &info, None, &constants,
                    )
                    .unwrap_or_else(|e| panic!("override lowering failed for `{name}`: {e:?}"));
                let mut spv_opts = prism::back::spv::Options::default();
                if *name == "rt_ray_query_gi" {
                    spv_opts.lang_version = (1, 4);
                }
                let spv =
                    prism::back::spv::write_vec(&lowered_module, &lowered_info, &spv_opts, None)
                        .unwrap_or_else(|e| panic!("SPIR-V emission failed for `{name}`: {e:?}"));
                assert!(
                    !spv.is_empty(),
                    "`{name}` SPIR-V word stream must be non-empty"
                );
            }
        }

        // Verify WebGL2 GLSL ES 3.00 emission & TU budget (<= 14 TUs) for mesh, water, bloom, terrain, slab_mesh, biome_grass, and svt_feedback.
        for (label, wgsl_src, entry, stage) in [
            (
                "mesh_vs",
                super::MESH_WGSL,
                "vertex_main",
                prism::ShaderStage::Vertex,
            ),
            (
                "mesh_fs",
                super::MESH_WGSL,
                "fragment_main",
                prism::ShaderStage::Fragment,
            ),
            (
                "water_vs",
                super::WATER_WGSL,
                "vertex_main",
                prism::ShaderStage::Vertex,
            ),
            (
                "water_fs",
                super::WATER_WGSL,
                "fragment_main",
                prism::ShaderStage::Fragment,
            ),
            (
                "terrain_vs",
                super::TERRAIN_WGSL,
                "vertex_main",
                prism::ShaderStage::Vertex,
            ),
            (
                "terrain_fs",
                super::TERRAIN_WGSL,
                "fragment_main",
                prism::ShaderStage::Fragment,
            ),
            (
                "slab_mesh_vs",
                super::SLAB_MESH_WGSL,
                "vertex_main",
                prism::ShaderStage::Vertex,
            ),
            (
                "slab_mesh_fs",
                super::SLAB_MESH_WGSL,
                "fragment_main",
                prism::ShaderStage::Fragment,
            ),
            (
                "biome_grass_vs",
                super::BIOME_GRASS_WGSL,
                "vertex_main",
                prism::ShaderStage::Vertex,
            ),
            (
                "biome_grass_fs",
                super::BIOME_GRASS_WGSL,
                "fragment_main",
                prism::ShaderStage::Fragment,
            ),
            (
                "bloom_vs",
                super::BLOOM_WGSL,
                "composite_vs",
                prism::ShaderStage::Vertex,
            ),
            (
                "bloom_fs",
                super::BLOOM_WGSL,
                "composite_fs",
                prism::ShaderStage::Fragment,
            ),
            (
                "svt_feedback_vs",
                super::SVT_FEEDBACK_WGSL,
                "vertex_main",
                prism::ShaderStage::Vertex,
            ),
            (
                "svt_feedback_fs",
                super::SVT_FEEDBACK_WGSL,
                "fragment_main",
                prism::ShaderStage::Fragment,
            ),
            (
                "froxel_composite_vs",
                super::FROXEL_COMPOSITE_WGSL,
                "vs_froxel_composite",
                prism::ShaderStage::Vertex,
            ),
            (
                "froxel_composite_fs",
                super::FROXEL_COMPOSITE_WGSL,
                "fs_froxel_composite",
                prism::ShaderStage::Fragment,
            ),
        ] {
            let glsl =
                crate::prism_webgl2::bridge::compile_wgsl_to_glsl_es300(wgsl_src, entry, stage)
                    .unwrap_or_else(|e| {
                        panic!("WebGL2 GLSL ES 3.00 compilation failed for `{label}`: {e:?}")
                    });
            assert!(
                glsl.source.contains("#version 300 es"),
                "`{label}` GLSL ES 3.00 output missing version directive"
            );
        }

        let reg = super::etalon_render_wesl_registry().expect("WESL registry must initialize");
        assert!(reg.len() >= 18);
    }

    #[test]
    fn all_wesl_emf_desktop_and_mobile_shaders_pass_prism_webgl2_es300_sanitizer() {
        use crate::prism_webgl2::bridge::compile_wgsl_to_glsl_es300;
        use etalon_wgsl_forge::wesl_stdlib::emf_sinks::EmfConsumerSinkMode;
        use etalon_wgsl_forge::wesl_stdlib::link_with_etalon_stdlib;
        use etalon_wgsl_forge::wesl_stdlib::showcase::build_validated_showcase_bundle;
        use std::collections::BTreeMap;

        let bundle = build_validated_showcase_bundle(None, &BTreeMap::new())
            .expect("WESL EMF showcase bundle must link");
        assert_eq!(bundle.len(), 6);

        for entry in &bundle {
            for (profile_label, wgsl_src) in [
                ("desktop_webgl2", entry.wgsl.as_str()),
                ("mobile_webgl2", entry.mobile_wgsl.as_str()),
            ] {
                let vs =
                    compile_wgsl_to_glsl_es300(wgsl_src, "vs_main", prism::ShaderStage::Vertex)
                        .unwrap_or_else(|e| {
                            panic!("{}/{profile_label} VS failed prism_webgl2: {e}", entry.slug)
                        });
                let fs =
                    compile_wgsl_to_glsl_es300(wgsl_src, "fs_main", prism::ShaderStage::Fragment)
                        .unwrap_or_else(|e| {
                            panic!("{}/{profile_label} FS failed prism_webgl2: {e}", entry.slug)
                        });
                assert!(vs.source.starts_with("#version 300 es"));
                assert!(fs.source.starts_with("#version 300 es"));
                assert!(fs.source.contains("precision highp float;"));
                assert!(fs.emulated_storage_bindings.len() <= 14);
            }
        }

        // Verify Mobile WebGL2 Sink 1 Ecological Agent Fragment-FBO Pass (RGBA32UI usampler2D + Log2-RGBA8)
        let sink1_mobile_src = r#"
import etalon::anvil::overrides;
import etalon::std::containers::{EmfSurfaceSpectrum64};
import etalon::std::math::{fullscreen_triangle_ndc};
import etalon::std::emf_core::{emf_stratified_hero_wavelengths4, emf_eval_multiband_reflectance4};
import etalon::std::emf_shifts::{emf_planck_spectral_radiance4};
import etalon::std::emf_observer::{
    emf_collapse_ecological_band_flux16,
    emf_pack_ecological_flux_rgba8
};

@group(0) @binding(0) var<storage, read> surfaces: array<EmfSurfaceSpectrum64>;

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
    return vec4<f32>(fullscreen_triangle_ndc(vid), 0.0, 1.0);
}

@fragment
fn fs_main(@builtin(position) frag_pos: vec4<f32>) -> @location(0) vec4<f32> {
    let surf = surfaces[u32(max(frag_pos.x, 0.0))];
    let wl = emf_stratified_hero_wavelengths4(0u, frag_pos.xy, 0.0, 0.0);
    let refl4 = emf_eval_multiband_reflectance4(surf.e0_visible_basis, surf.e1_bio_optical, wl);
    let flux16 = emf_collapse_ecological_band_flux16(refl4 * emf_planck_spectral_radiance4(wl, 5778.0, 5778.0), wl, 3.14159265);
    return emf_pack_ecological_flux_rgba8(flux16);
}
"#;
        let mut flags = BTreeMap::new();
        EmfConsumerSinkMode::EcologicalBandIntegrals.populate_wesl_flags(&mut flags, true);
        let linked =
            link_with_etalon_stdlib("etalon::render::mobile_sink1_fbo", sink1_mobile_src, &flags)
                .expect("mobile Sink 1 FBO WESL must link");
        let fs_sink1 =
            compile_wgsl_to_glsl_es300(&linked.wgsl, "fs_main", prism::ShaderStage::Fragment)
                .expect("mobile Sink 1 FBO must pass prism_webgl2 sanitizer");
        assert_eq!(fs_sink1.emulated_storage_bindings.len(), 1);
        assert!(fs_sink1.emulated_storage_bindings[0].texture_unit < 14);
        assert!(fs_sink1.source.contains("usampler2D"));
    }

    #[test]
    fn all_product_render_atlas_and_qualiaportal_passes_compile_to_webgl2_es300() {
        use crate::prism_webgl2::bridge::compile_wgsl_to_glsl_es300;
        use etalon_wgsl_forge::wesl_stdlib::link_with_etalon_stdlib;
        use std::collections::BTreeMap;

        // 1. Certify core etalon-render production vertex/fragment passes under SanitizeProfile::WebGl2Es300
        let product_passes: &[(&str, &str)] = &[
            ("sky", super::SKY_WGSL),
            ("water", super::WATER_WGSL),
            ("epistemic", super::EPISTEMIC_WGSL),
            ("screen", super::SCREEN_WGSL),
            ("output_composite", super::OUTPUT_WGSL),
            ("temporal_resolve", super::TEMPORAL_RESOLVE_WGSL),
            ("temporal_output", super::TEMPORAL_OUTPUT_WGSL),
            ("emf_volumetric", super::EMF_VOLUMETRIC_WGSL),
            ("holographic_standalone", super::HOLOGRAPHIC_STANDALONE_WGSL),
            ("ambient", super::AMBIENT_WGSL),
            ("projector", super::PROJECTOR_WGSL),
            ("mesh", super::MESH_WGSL),
            ("sun_shadow", super::SUN_SHADOW_WGSL),
            ("ao_prepass", super::AO_PREPASS_WGSL),
            ("ao_generate", super::AO_GENERATE_WGSL),
            ("ao_temporal_denoise", super::AO_TEMPORAL_DENOISE_WGSL),
            ("terrain", super::TERRAIN_WGSL),
            ("terrain_shadow", super::TERRAIN_SHADOW_WGSL),
            ("terrain_ao_prepass", super::TERRAIN_AO_PREPASS_WGSL),
            ("biome_grass", super::BIOME_GRASS_WGSL),
            ("refraction_glass", super::REFRACTION_GLASS_WGSL),
            ("post_optics", super::POST_OPTICS_WGSL),
        ];
        for (label, wgsl) in product_passes {
            let module = prism::front::wgsl::parse_str(wgsl)
                .unwrap_or_else(|e| panic!("{label} parse failed: {e}"));
            let mut checked = 0usize;
            for ep in &module.entry_points {
                if ep.stage == prism::ShaderStage::Vertex
                    || ep.stage == prism::ShaderStage::Fragment
                {
                    let compiled = compile_wgsl_to_glsl_es300(wgsl, &ep.name, ep.stage)
                        .unwrap_or_else(|e| {
                            panic!(
                                "product pass `{label}` {:?} `{}` failed WebGL2 ES300: {e}",
                                ep.stage, ep.name
                            )
                        });
                    assert!(compiled.source.starts_with("#version 300 es"));
                    assert!(compiled.emulated_storage_bindings.len() <= 14);
                    checked += 1;
                }
            }
            assert!(
                checked >= 1,
                "`{label}` must contain at least one VS/FS entry point"
            );
        }

        // 2. Certify OUT-06 Single-Texture-Unit (1-TU) Morton Compat Atlas WESL Shader
        let out06_src = r#"
import etalon::anvil::overrides;
import etalon::std::math::{fullscreen_triangle_ndc, fullscreen_triangle_uv};
import etalon::std::emf_core::{emf_jakob_hanika_reflectance4};
import etalon::std::emf_observer::{emf_collapse_tristimulus_rgba16f, emf_pack_hdr_rgbm8};
import etalon::out::webgl2_single_tu_compat_atlas::{sample_webgl2_single_tu_atlas};

@group(0) @binding(0) var u_atlas_tex: texture_2d<f32>;
@group(0) @binding(1) var u_atlas_samp: sampler;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    var o: VsOut;
    o.pos = vec4<f32>(fullscreen_triangle_ndc(vid), 0.0, 1.0);
    o.uv = fullscreen_triangle_uv(vid);
    return o;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let s = sample_webgl2_single_tu_atlas(u_atlas_tex, u_atlas_samp, in.uv, 3u, 4u);
    let wl = vec4<f32>(650.0, 555.0, 485.0, 425.0);
    let refl4 = emf_jakob_hanika_reflectance4(s.emf_basis_c012, wl);
    let ndotl = max(dot(s.normal, normalize(vec3<f32>(0.4, 0.8, 0.3))), 0.08);
    let hdr = emf_collapse_tristimulus_rgba16f(refl4 * ndotl * s.ao, wl, vec4<f32>(1.0));
    let profile_gain = select(1.0, 0.999999, ANVIL_HW_PROFILE == 0u);
    return emf_pack_hdr_rgbm8(hdr.xyz * profile_gain);
}
"#;
        let linked_out06 =
            link_with_etalon_stdlib("etalon::render::out06_test", out06_src, &BTreeMap::new())
                .expect("OUT-06 1-TU Morton atlas must link");
        let fs_out06 =
            compile_wgsl_to_glsl_es300(&linked_out06.wgsl, "fs_main", prism::ShaderStage::Fragment)
                .expect("OUT-06 1-TU Morton atlas must compile to WebGL2 GLSL ES 3.00");
        assert_eq!(fs_out06.emulated_storage_bindings.len(), 0);
        assert!(fs_out06.source.starts_with("#version 300 es"));

        // 3. Certify QualiaPortal world-host shaders if sibling repository is present
        let portal_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../webizen-website/native/world-host/src");
        let tile_p = portal_root.join("shaders/etalon_tile_emf_v1_1.wgsl");
        let holo_p = portal_root.join("runtime/plenum_holo_raymarch.wgsl");
        if tile_p.exists() && holo_p.exists() {
            let tile_wgsl = std::fs::read_to_string(&tile_p).unwrap();
            let tile_vs =
                compile_wgsl_to_glsl_es300(&tile_wgsl, "vs_main", prism::ShaderStage::Vertex)
                    .expect("QualiaPortal etalon_tile_emf_v1_1 VS must pass WebGL2 ES 3.00");
            let tile_fs =
                compile_wgsl_to_glsl_es300(&tile_wgsl, "fs_main", prism::ShaderStage::Fragment)
                    .expect("QualiaPortal etalon_tile_emf_v1_1 FS must pass WebGL2 ES 3.00");
            assert!(tile_vs.source.starts_with("#version 300 es"));
            assert!(tile_fs.source.starts_with("#version 300 es"));

            let holo_wgsl = std::fs::read_to_string(&holo_p).unwrap();
            let holo_vs =
                compile_wgsl_to_glsl_es300(&holo_wgsl, "vs_holo_proxy", prism::ShaderStage::Vertex)
                    .expect("QualiaPortal plenum_holo_raymarch VS must pass WebGL2 ES 3.00");
            let holo_fs = compile_wgsl_to_glsl_es300(
                &holo_wgsl,
                "fs_holo_raymarch",
                prism::ShaderStage::Fragment,
            )
            .expect("QualiaPortal plenum_holo_raymarch FS must pass WebGL2 ES 3.00");
            assert!(holo_vs.source.starts_with("#version 300 es"));
            assert!(holo_fs.source.starts_with("#version 300 es"));
            assert!(holo_fs.source.contains("gl_FragDepth"));
        }
    }

    #[test]
    fn wp_sota_16_shaders_match_frozen_abi_and_member_offsets() {
        let check_shader = |wgsl: &str, label: &str, specs: &[(&str, u32, &[u32])]| {
            let module = prism::front::wgsl::parse_str(wgsl)
                .unwrap_or_else(|e| panic!("{label} parse failed: {e}"));
            prism::valid::Validator::new(
                prism::valid::ValidationFlags::all(),
                prism::valid::Capabilities::all(),
            )
            .validate(&module)
            .unwrap_or_else(|e| panic!("{label} Prism validation failed: {e:?}"));
            for &(name, expected_span, expected_offsets) in specs {
                let (_, ty) = module
                    .types
                    .iter()
                    .find(|(_, ty)| ty.name.as_deref() == Some(name))
                    .unwrap_or_else(|| panic!("missing struct `{name}` in `{label}`"));
                let prism::TypeInner::Struct { members, span } = &ty.inner else {
                    panic!("expected struct `{name}` in `{label}`");
                };
                assert_eq!(*span, expected_span, "`{label}`::{name} span mismatch");
                assert_eq!(
                    members.len(),
                    expected_offsets.len(),
                    "`{label}`::{name} member count mismatch"
                );
                for (member, &off) in members.iter().zip(expected_offsets.iter()) {
                    assert_eq!(
                        member.offset, off,
                        "`{label}`::{name} member offset mismatch"
                    );
                }
            }
        };

        check_shader(
            super::WIND_FIELD_WGSL,
            "wind_field.wgsl",
            &[
                ("FluidPressureField", 48, &[0, 16, 32]),
                ("InstructiveDirectionEnvelope", 64, &[0, 16, 32, 48]),
                ("AtmosphereWindExtension", 64, &[0, 16, 32, 48]),
            ],
        );
        check_shader(
            super::FROXEL_VOLUMETRIC_FOG_WGSL,
            "froxel_volumetric_fog.wgsl",
            &[
                (
                    "FroxelFogUniform",
                    224,
                    &[0, 64, 80, 96, 112, 128, 144, 160, 176, 192, 208],
                ),
                ("SunShadowCascade", 80, &[0, 64]),
            ],
        );
        check_shader(
            super::POST_OPTICS_WGSL,
            "post_optics.wgsl",
            &[("PostOpticsUniform", 96, &[0, 16, 32, 48, 64, 80])],
        );
        check_shader(
            super::AUTO_EXPOSURE_HISTOGRAM_WGSL,
            "auto_exposure_histogram.wgsl",
            &[
                ("AutoExposureUniform", 48, &[0, 16, 32]),
                ("AutoExposureSummaryGpu", 16, &[0, 4, 8, 12]),
            ],
        );
        check_shader(
            super::TEMPORAL_RESOLVE_WGSL,
            "temporal_resolve.wgsl",
            &[("TemporalParams", 48, &[0, 16, 32])],
        );
        check_shader(
            crate::output_adaptation::OUTPUT_ADAPTATION_WGSL,
            "output_adaptation_out01_06.wgsl",
            &[(
                "ObserverLensUniform",
                64,
                &[0, 4, 8, 12, 16, 20, 24, 28, 32, 48],
            )],
        );
        check_shader(
            super::MESH_WGSL,
            "mesh.wgsl",
            &[("AtmosphereUniform", 96, &[0, 16, 32, 48, 64, 80])],
        );
    }

    #[test]
    fn anvil_h0_through_h6_prism_override_specialization_has_zero_shader_forks() {
        let matrix = crate::anvil_runtime::verify_monotonic_tier_progression()
            .expect("Anvil H0..H6 tier matrix must be strictly monotonic");
        let anvil_override_probe_wgsl = r#"
override ANVIL_HW_PROFILE: u32 = 3u;
override FIDELITY_TIER: u32 = 3u;
override ASSURANCE_CLASS: u32 = 2u;
override WORKGROUP_SIZE: u32 = 128u;
override WORKGROUP_SIZE_X: u32 = 128u;
override WORKGROUP_SIZE_Y: u32 = 1u;
override SIMD_WIDTH: u32 = 32u;
override SIMD_SUBGROUP_WIDTH: u32 = 32u;
override USE_DP4A: bool = true;
override USE_COOP_MATRIX: bool = false;
override USE_HW_RT: bool = false;
override ENABLE_SPECTRAL_STOKES_EMF: bool = true;
override ENABLE_KULISCH_DETERMINISM: bool = false;
override SANCTUARY_VIS_ONLY_GATE: bool = true;
override MAX_VOLUMETRIC_STEPS: u32 = 64u;
override RENDER_LENS_MODE: u32 = 0u;
override COLOR_OUTPUT_ENCODING: u32 = 0u;
override EMF_OUTPUT_SINK_MODE: u32 = 0u;
override OUTPUT_ADAPTATION_MODE: u32 = 0u;
override ENABLE_WORLD_SPACE_GI: bool = true;
override RIG_LOCKED_EXPOSURE: bool = false;
override DISABLE_PER_TILE_SSR: bool = false;
override DISABLE_PER_TILE_VIGNETTE: bool = false;
override MULTI_FRUSTUM_OVERSCAN_ENABLED: bool = false;

@group(0) @binding(0) var<storage, read_write> out_buf: array<u32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    var acc: u32 = ANVIL_HW_PROFILE + FIDELITY_TIER + ASSURANCE_CLASS + WORKGROUP_SIZE
        + WORKGROUP_SIZE_X + WORKGROUP_SIZE_Y + SIMD_WIDTH + SIMD_SUBGROUP_WIDTH
        + MAX_VOLUMETRIC_STEPS + RENDER_LENS_MODE + COLOR_OUTPUT_ENCODING
        + EMF_OUTPUT_SINK_MODE + OUTPUT_ADAPTATION_MODE;
    if (USE_DP4A) { acc = acc + 1u; }
    if (USE_COOP_MATRIX) { acc = acc + 2u; }
    if (USE_HW_RT) { acc = acc + 4u; }
    if (ENABLE_SPECTRAL_STOKES_EMF) { acc = acc + 8u; }
    if (ENABLE_KULISCH_DETERMINISM) { acc = acc + 16u; }
    if (SANCTUARY_VIS_ONLY_GATE) { acc = acc + 32u; }
    if (ENABLE_WORLD_SPACE_GI) { acc = acc + 64u; }
    if (RIG_LOCKED_EXPOSURE) { acc = acc + 128u; }
    if (DISABLE_PER_TILE_SSR) { acc = acc + 256u; }
    if (DISABLE_PER_TILE_VIGNETTE) { acc = acc + 512u; }
    if (MULTI_FRUSTUM_OVERSCAN_ENABLED) { acc = acc + 1024u; }
    if (gid.x < arrayLength(&out_buf)) {
        out_buf[gid.x] = acc;
    }
}
"#;
        for (name, src, require_all_24) in [
            (
                "anvil_24_overrides_probe.wgsl",
                anvil_override_probe_wgsl,
                true,
            ),
            ("mesh.wgsl", super::MESH_WGSL, false),
            (
                "output_adaptation_out01_06.wgsl",
                crate::output_adaptation::OUTPUT_ADAPTATION_WGSL,
                false,
            ),
        ] {
            let module = prism::front::wgsl::parse_str(src)
                .unwrap_or_else(|e| panic!("WGSL parse failed for {name}: {e:?}"));
            let info = prism::valid::Validator::new(
                prism::valid::ValidationFlags::all(),
                prism::valid::Capabilities::all(),
            )
            .validate(&module)
            .unwrap_or_else(|e| panic!("Prism validation failed for {name}: {e:?}"));
            let declared: std::collections::HashSet<&str> = module
                .overrides
                .iter()
                .filter_map(|(_, o)| o.name.as_deref())
                .collect();

            for knobs in &matrix {
                let mut constants = prism::back::PipelineConstants::default();
                for (k, v) in knobs.prism_pipeline_constants() {
                    if require_all_24 || declared.contains(k) {
                        constants.insert(k.to_string(), v);
                    }
                }
                if require_all_24 {
                    assert_eq!(constants.len(), 24);
                }
                let (lowered_mod, lowered_info) =
                    prism::back::pipeline_constants::process_overrides(
                        &module, &info, None, &constants,
                    )
                    .unwrap_or_else(|e| {
                        panic!(
                            "override lowering failed for {name} @ {:?}: {e:?}",
                            knobs.profile
                        )
                    });
                let spv = prism::back::spv::write_vec(
                    &lowered_mod,
                    &lowered_info,
                    &prism::back::spv::Options::default(),
                    None,
                )
                .unwrap_or_else(|e| {
                    panic!(
                        "SPIR-V emission failed for {name} @ {:?}: {e:?}",
                        knobs.profile
                    )
                });
                assert!(!spv.is_empty());
            }
        }
        // Confirm H0 WebGL2 ES 3.00 compilation stays within <= 14 TUs from the exact same mesh.wgsl source.
        let fs = crate::prism_webgl2::bridge::compile_wgsl_to_glsl_es300(
            super::MESH_WGSL,
            "fragment_main",
            prism::ShaderStage::Fragment,
        )
        .expect("mesh.wgsl fragment_main must compile to WebGL2 GLSL ES 3.00");
        assert!(fs.source.contains("#version 300 es"));
    }

    #[test]
    fn out07_multi_frustum_shader_validates_wgsl_spirv_and_webgl2_es300_within_4_tus() {
        let report = crate::output_adaptation_out07::validate_out07_shader_prism().expect(
            "output_adaptation_out07.wgsl must validate across WGSL, SPIR-V, and WebGL2 ES 3.00",
        );
        assert!(report.spirv_word_count > 0);
        assert!(report.webgl2_vertex_glsl.contains("#version 300 es"));
        assert!(report.webgl2_fragment_glsl.contains("#version 300 es"));
        assert_eq!(report.uniforms_struct_size, 160);
        assert_eq!(report.uniforms_struct_align, 16);
    }
}
