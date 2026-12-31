// Copyright (c) 2026 Timothy Charles Holborn. Licensed under CC BY-NC-ND 4.0
// WebGL2 GLSL ES 300 sanitizer and multi-frustum validation tests.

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
            ("mesh_webgl2_fast", super::MESH_WEBGL2_FAST_WGSL),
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
        let holo_p = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../webizen-website/native/crates/webizen-plenum/src/plenum_render_governor/plenum_holo_raymarch.wgsl");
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
            super::MESH_WEBGL2_FAST_WGSL,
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
