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
    include_str!("terrain_surface_grad.wgsl"),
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
pub const BILATERAL_UPSAMPLE_WGSL: &str = include_str!("bilateral_upsample.wgsl");
pub const PROCEDURAL_NOISE_WGSL: &str = include_str!("procedural_noise.wgsl");
pub const REFRACTION_GLASS_WGSL: &str = include_str!("refraction_glass.wgsl");
pub const POST_OPTICS_WGSL: &str = include_str!("post_optics.wgsl");
pub const AUTO_EXPOSURE_HISTOGRAM_WGSL: &str = include_str!("auto_exposure_histogram.wgsl");
pub const QUANTIZED_VERTEX_DEQUANT_WGSL: &str = include_str!("quantized_vertex_dequant.wgsl");
pub const PROCEDURAL_SCATTER_WGSL: &str = include_str!("procedural_scatter.wgsl");
pub const EMISSIVE_LTC_NPR_WGSL: &str = include_str!("emissive_ltc_npr.wgsl");
pub const VOLUMETRIC_CLOUDS_4D_WGSL: &str = include_str!("volumetric_clouds_4d.wgsl");
pub const PLANAR_REFLECTION_WGSL: &str = include_str!("planar_reflection.wgsl");
pub const BOTANICAL_OPTICS_WGSL: &str = include_str!("botanical_optics.wgsl");
pub const OCTAHEDRAL_IMPOSTOR_WGSL: &str = include_str!("octahedral_impostor.wgsl");
pub const HYDROLOGY_FFT_SURF_WGSL: &str = include_str!("hydrology_fft_surf.wgsl");
pub const CAMERA_WATERLINE_MENISCUS_WGSL: &str = include_str!("camera_waterline_meniscus.wgsl");
pub const WEATHER_OIT_OPTICS_WGSL: &str = include_str!("weather_oit_optics.wgsl");
pub const QMSH_V2_UNPACK_WGSL: &str = include_str!("qmsh_v2_unpack.wgsl");
pub const MEGALIGHTS_RESTIR_DI_WGSL: &str = include_str!("megalights_restir_di.wgsl");
pub const VISBUFFER_VSM_RC_WGSL: &str = include_str!("visbuffer_vsm_rc.wgsl");
pub const OROGRAPHIC_GEOLOGY_PYRO_WGSL: &str = include_str!("orographic_geology_pyro.wgsl");
pub const CHARACTER_HAIR_CLOTH_DQS_WGSL: &str = include_str!("character_hair_cloth_dqs.wgsl");
pub const NTC_GS_AUTODIFF_WGSL: &str = include_str!("ntc_gs_autodiff.wgsl");
pub const SPECTRAL_STOKES_FDTD_4D_WGSL: &str = include_str!("spectral_stokes_fdtd_4d.wgsl");
pub const ASTRO_AURORA_DIAG_LENSES_WGSL: &str = include_str!("astro_aurora_diag_lenses.wgsl");
pub const XR_VRS_PROJECTIONS_WGSL: &str = include_str!("xr_vrs_projections.wgsl");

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

#[cfg(test)]
mod r1b_shader_tests {
    use super::{
        BILATERAL_UPSAMPLE_WGSL, FROXEL_COMPOSITE_WGSL, MESH_WEBGL2_FAST_WGSL, MESH_WGSL,
    };

    fn validate_prism(name: &str, src: &str) -> (prism::Module, prism::valid::ModuleInfo) {
        let module = prism::front::wgsl::parse_str(src).unwrap_or_else(|e| {
            panic!("WGSL parse failed for `{name}`:\n{}", e.emit_to_string(src))
        });
        let info = prism::valid::Validator::new(
            prism::valid::ValidationFlags::all(),
            prism::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("Prism validation failed for `{name}`: {e:?}"));
        (module, info)
    }

    #[test]
    fn bilateral_upsample_and_froxel_composite_validate_wgsl_spirv_and_webgl2() {
        for (name, src, vs_ep, fs_ep) in [
            (
                "bilateral_upsample",
                BILATERAL_UPSAMPLE_WGSL,
                "vs_bilateral_upsample",
                "fs_bilateral_upsample",
            ),
            (
                "froxel_composite",
                FROXEL_COMPOSITE_WGSL,
                "vs_froxel_composite",
                "fs_froxel_composite",
            ),
        ] {
            let (module, info) = validate_prism(name, src);
            let spv = prism::back::spv::write_vec(
                &module,
                &info,
                &prism::back::spv::Options::default(),
                None,
            )
            .unwrap_or_else(|e| panic!("SPIR-V emission failed for `{name}`: {e:?}"));
            assert!(!spv.is_empty());

            let vs = crate::prism_webgl2::bridge::compile_wgsl_to_glsl_es300(
                src,
                vs_ep,
                prism::ShaderStage::Vertex,
            )
            .unwrap_or_else(|e| panic!("WebGL2 VS failed for `{name}`: {e:?}"));
            let fs = crate::prism_webgl2::bridge::compile_wgsl_to_glsl_es300(
                src,
                fs_ep,
                prism::ShaderStage::Fragment,
            )
            .unwrap_or_else(|e| panic!("WebGL2 FS failed for `{name}`: {e:?}"));
            assert!(vs.source.contains("#version 300 es"));
            assert!(fs.source.contains("#version 300 es"));
        }

        let (fc_mod, _) = validate_prism("froxel_composite", FROXEL_COMPOSITE_WGSL);
        let (_, cp_ty) = fc_mod
            .types
            .iter()
            .find(|(_, ty)| ty.name.as_deref() == Some("FroxelCompositeParams"))
            .expect("FroxelCompositeParams struct required");
        let prism::TypeInner::Struct { span, .. } = cp_ty.inner else {
            panic!("FroxelCompositeParams must be struct");
        };
        assert_eq!(span, 32);

        let (bu_mod, _) = validate_prism("bilateral_upsample", BILATERAL_UPSAMPLE_WGSL);
        let (_, bu_ty) = bu_mod
            .types
            .iter()
            .find(|(_, ty)| ty.name.as_deref() == Some("BilateralUpsampleUniform"))
            .expect("BilateralUpsampleUniform struct required");
        let prism::TypeInner::Struct { span, .. } = bu_ty.inner else {
            panic!("BilateralUpsampleUniform must be struct");
        };
        assert_eq!(span, 64);
    }

    #[test]
    fn decision7_mesh_group1_svt_and_webgl2_array_validate_in_prism() {
        let (mesh_mod, mesh_info) = validate_prism("mesh", MESH_WGSL);
        let constants = prism::back::PipelineConstants::default();
        let (lowered, lowered_info) = prism::back::pipeline_constants::process_overrides(
            &mesh_mod, &mesh_info, None, &constants,
        )
        .expect("mesh override lowering");
        let spv = prism::back::spv::write_vec(
            &lowered,
            &lowered_info,
            &prism::back::spv::Options::default(),
            None,
        )
        .expect("mesh SPIR-V");
        assert!(!spv.is_empty());

        let has_svt_ind = mesh_mod.global_variables.iter().any(|(_, v)| {
            v.name.as_deref() == Some("svt_indirection_map")
                && v.binding == Some(prism::ResourceBinding { group: 1, binding: 3 })
        });
        let has_svt_atlas = mesh_mod.global_variables.iter().any(|(_, v)| {
            v.name.as_deref() == Some("svt_physical_atlas_map")
                && v.binding == Some(prism::ResourceBinding { group: 1, binding: 4 })
        });
        let has_svt_samp = mesh_mod.global_variables.iter().any(|(_, v)| {
            v.name.as_deref() == Some("svt_atlas_sampler")
                && v.binding == Some(prism::ResourceBinding { group: 1, binding: 5 })
        });
        let has_emissive = mesh_mod.global_variables.iter().any(|(_, v)| {
            v.name.as_deref() == Some("emissive_map")
                && v.binding == Some(prism::ResourceBinding { group: 2, binding: 5 })
        });
        assert!(has_svt_ind && has_svt_atlas && has_svt_samp && has_emissive);
        assert!(
            MESH_WGSL.contains("!svt_enabled && material.texture_flags_extra.x") == false,
            "emissive_map sampling must not be blocked when SVT is enabled"
        );

        let (gl_mod, _) = validate_prism("mesh_webgl2_fast", MESH_WEBGL2_FAST_WGSL);
        let has_mat_array = gl_mod.global_variables.iter().any(|(_, v)| {
            v.name.as_deref() == Some("material_array_map")
                && v.binding == Some(prism::ResourceBinding { group: 2, binding: 1 })
        });
        assert!(has_mat_array);
        let gl_fs = crate::prism_webgl2::bridge::compile_wgsl_to_glsl_es300(
            MESH_WEBGL2_FAST_WGSL,
            "fragment_main",
            prism::ShaderStage::Fragment,
        )
        .expect("mesh_webgl2_fast FS WebGL2 ES 3.00");
        assert!(gl_fs.source.contains("#version 300 es"));
        assert!(gl_fs.source.contains("sampler2DArray"));
        assert!(MESH_WEBGL2_FAST_WGSL.contains("gl_srgb_to_linear(s.rgb)"));
        assert!(MESH_WEBGL2_FAST_WGSL.contains("gl_srgb_to_linear(es) * emissive_scale"));
    }
}
