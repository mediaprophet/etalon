// Prism shader validation and ABI layout tests.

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
            ("mesh_webgl2_fast", super::MESH_WEBGL2_FAST_WGSL),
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
            (
                "quantized_vertex_dequant",
                super::QUANTIZED_VERTEX_DEQUANT_WGSL,
            ),
            ("procedural_scatter", super::PROCEDURAL_SCATTER_WGSL),
            ("emissive_ltc_npr", super::EMISSIVE_LTC_NPR_WGSL),
            ("volumetric_clouds_4d", super::VOLUMETRIC_CLOUDS_4D_WGSL),
            ("planar_reflection", super::PLANAR_REFLECTION_WGSL),
            ("botanical_optics", super::BOTANICAL_OPTICS_WGSL),
            ("octahedral_impostor", super::OCTAHEDRAL_IMPOSTOR_WGSL),
            ("hydrology_fft_surf", super::HYDROLOGY_FFT_SURF_WGSL),
            (
                "camera_waterline_meniscus",
                super::CAMERA_WATERLINE_MENISCUS_WGSL,
            ),
            ("weather_oit_optics", super::WEATHER_OIT_OPTICS_WGSL),
            ("qmsh_v2_unpack", super::QMSH_V2_UNPACK_WGSL),
            ("megalights_restir_di", super::MEGALIGHTS_RESTIR_DI_WGSL),
            ("visbuffer_vsm_rc", super::VISBUFFER_VSM_RC_WGSL),
            (
                "orographic_geology_pyro",
                super::OROGRAPHIC_GEOLOGY_PYRO_WGSL,
            ),
            (
                "character_hair_cloth_dqs",
                super::CHARACTER_HAIR_CLOTH_DQS_WGSL,
            ),
            ("ntc_gs_autodiff", super::NTC_GS_AUTODIFF_WGSL),
            (
                "spectral_stokes_fdtd_4d",
                super::SPECTRAL_STOKES_FDTD_4D_WGSL,
            ),
            (
                "astro_aurora_diag_lenses",
                super::ASTRO_AURORA_DIAG_LENSES_WGSL,
            ),
            ("xr_vrs_projections", super::XR_VRS_PROJECTIONS_WGSL),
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

        // Decision #7: WebGL2 GLSL ES 3.00 uses mesh_webgl2_fast (4-layer RGBA8Unorm sampler2DArray, <= 14 TUs).
        for (label, wgsl_src, entry, stage) in [
            (
                "mesh_webgl2_fast_vs",
                super::MESH_WEBGL2_FAST_WGSL,
                "vertex_main",
                prism::ShaderStage::Vertex,
            ),
            (
                "mesh_webgl2_fast_fs",
                super::MESH_WEBGL2_FAST_WGSL,
                "fragment_main",
                prism::ShaderStage::Fragment,
            ),
            (
                "mesh_webgl2_fast_pick_fs",
                super::MESH_WEBGL2_FAST_WGSL,
                "picking_fragment_main",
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

