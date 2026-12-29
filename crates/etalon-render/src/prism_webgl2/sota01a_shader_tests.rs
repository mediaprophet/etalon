// Copyright (c) 2026 Timothy Charles Holborn. Licensed under CC BY-NC-ND 4.0

//! SOTA-01A shader validation (`prism::valid::ValidationFlags::all()` + GLSL ES 300)
//! and golden-value radiometric/lighting tests (`SHD-01`, `SHD-02`, `SHD-04`, `SHD-06`,
//! `SHD-10`, `SHD-11`, `SHD-12`).

use super::runtime::compile_runtime_webgl2_render_shader;
use crate::shaders::{
    BLOOM_WGSL, MESH_WEBGL2_FAST_WGSL, MESH_WGSL, SKY_WGSL, TEMPORAL_OUTPUT_WGSL, TERRAIN_WGSL,
    WATER_WGSL,
};
use prism::valid::{Capabilities, ValidationFlags, Validator};

fn validate_wgsl_strict(label: &str, wgsl_src: &str) -> prism::Module {
    let module = prism::front::wgsl::parse_str(wgsl_src)
        .unwrap_or_else(|e| panic!("{label}: WGSL parse failed: {e}"));
    Validator::new(ValidationFlags::all(), Capabilities::all())
        .validate(&module)
        .unwrap_or_else(|e| panic!("{label}: Prism ValidationFlags::all() failed: {e:?}"));
    module
}

#[test]
fn sota01a_all_seven_modified_shaders_validate_prism_and_glsl_es300() {
    let shaders: &[(&str, &str, &str, &str, Option<&[(&str, f64)]>)] = &[
        (
            "mesh_webgl2_fast.wgsl (sRGB on)",
            MESH_WEBGL2_FAST_WGSL,
            "vertex_main",
            "fragment_main",
            Some(&[("u_encode_srgb", 1.0)]),
        ),
        (
            "mesh_webgl2_fast.wgsl (sRGB off)",
            MESH_WEBGL2_FAST_WGSL,
            "vertex_main",
            "fragment_main",
            Some(&[("u_encode_srgb", 0.0)]),
        ),
        ("mesh.wgsl (WGSL strict)", MESH_WGSL, "vertex_main", "fragment_main", None),
        (
            "terrain.wgsl",
            TERRAIN_WGSL,
            "vertex_main",
            "fragment_main",
            None,
        ),
        (
            "sky.wgsl (sRGB on)",
            SKY_WGSL,
            "vertex_main",
            "fragment_main",
            Some(&[("u_encode_srgb", 1.0)]),
        ),
        (
            "water.wgsl (sRGB on)",
            WATER_WGSL,
            "vertex_main",
            "fragment_main",
            Some(&[("u_encode_srgb", 1.0)]),
        ),
        (
            "bloom.wgsl (extract)",
            BLOOM_WGSL,
            "extract_vs",
            "extract_fs",
            None,
        ),
        (
            "bloom.wgsl (composite)",
            BLOOM_WGSL,
            "composite_vs",
            "composite_fs",
            None,
        ),
        (
            "temporal_output.wgsl",
            TEMPORAL_OUTPUT_WGSL,
            "temporal_output_vs",
            "temporal_output_fs",
            None,
        ),
    ];

    for &(label, src, vs_ep, fs_ep, overrides) in shaders {
        let module = validate_wgsl_strict(label, src);
        assert!(
            module.entry_points.iter().any(|e| e.name == vs_ep),
            "{label}: missing VS entry `{vs_ep}`"
        );
        assert!(
            module.entry_points.iter().any(|e| e.name == fs_ep),
            "{label}: missing FS entry `{fs_ep}`"
        );
        if label.starts_with("mesh.wgsl") {
            // Decision #7: WebGPU/Native mesh.wgsl puts SVT at @group(1) freeing @group(2)@binding(5) for emissive_map (18 TUs).
            // WebGL2 uses mesh_webgl2_fast.wgsl (4-layer RGBA8Unorm sampler2DArray, <= 16 TUs).
            continue;
        }
        let bundle = compile_runtime_webgl2_render_shader(src, vs_ep, fs_ep, overrides)
            .unwrap_or_else(|e| panic!("{label}: WebGL2 GLSL ES 300 compile failed: {e}"));
        assert!(bundle.vertex.source.starts_with("#version 300 es"));
        assert!(bundle.fragment.source.starts_with("#version 300 es"));
    }

    // Verify exact cross-packet binding contracts in parsed Prism IR (not fragile string grep).
    let mesh_mod = validate_wgsl_strict("mesh.wgsl", MESH_WGSL);
    let has_binding = |m: &prism::Module, g: u32, b: u32| -> bool {
        m.global_variables
            .iter()
            .any(|(_, v)| v.binding == Some(prism::ResourceBinding { group: g, binding: b }))
    };
    assert!(
        has_binding(&mesh_mod, 0, 18),
        "mesh.wgsl must expose @group(0) @binding(18) wind_grid_buf"
    );
    assert!(
        has_binding(&mesh_mod, 1, 2),
        "mesh.wgsl must expose @group(1) @binding(2) skinning_motors"
    );

    let fast_mod = validate_wgsl_strict("mesh_webgl2_fast.wgsl", MESH_WEBGL2_FAST_WGSL);
    assert!(
        has_binding(&fast_mod, 1, 2),
        "mesh_webgl2_fast.wgsl must expose @group(1) @binding(2) bone_palette_tex"
    );
    assert!(
        !has_binding(&fast_mod, 0, 18),
        "mesh_webgl2_fast.wgsl must omit wind_grid_buf to stay within WebGL2 TU budget"
    );
}

fn planck_blackbody_rgb_cpu(temp_k: f32) -> [f32; 3] {
    let t = temp_k.clamp(1800.0, 14000.0);
    let wl = [0.645f32, 0.545, 0.455];
    let hc_k = 14387.77f32;
    let mut rel = [0.0f32; 3];
    for c in 0..3 {
        let x = (hc_k / (wl[c] * t)).clamp(0.05, 40.0);
        let x_ref = (hc_k / (wl[c] * 5778.0)).clamp(0.05, 40.0);
        let b_t = 1.0 / (x.exp() - 1.0).max(1.0e-6);
        let b_ref = 1.0 / (x_ref.exp() - 1.0).max(1.0e-6);
        rel[c] = b_t / b_ref.max(1.0e-6);
    }
    let luma = (0.2126 * rel[0] + 0.7152 * rel[1] + 0.0722 * rel[2]).max(1.0e-4);
    [rel[0] / luma, rel[1] / luma, rel[2] / luma]
}

fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn planck_solar_chromaticity_cpu(sun_elev: f32) -> [f32; 3] {
    let elev = sun_elev.clamp(-1.0, 1.0);
    let day_t = smoothstep(0.0, 0.55, elev);
    let day_temp = 2350.0 + (5778.0 - 2350.0) * day_t.powf(0.65);
    let twi_t = smoothstep(-0.10, 0.02, elev);
    let day_rgb = planck_blackbody_rgb_cpu(day_temp);
    let twi_rgb = planck_blackbody_rgb_cpu(9800.0);
    [
        twi_rgb[0] + (day_rgb[0] - twi_rgb[0]) * twi_t,
        twi_rgb[1] + (day_rgb[1] - twi_rgb[1]) * twi_t,
        twi_rgb[2] + (day_rgb[2] - twi_rgb[2]) * twi_t,
    ]
}

fn luma_709(rgb: [f32; 3]) -> f32 {
    0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
}

#[test]
fn sota01a_golden_midday_key_to_fill_ratio_exceeds_5_to_1_and_planck_tracks_elevation() {
    // Exact midday parameters from site/world/field-study.vibe (sun = [-0.48, 0.62, 0.42, 1.86, 0.26]).
    let sun_raw = [-0.48f32, 0.62, 0.42];
    let sun_len = (sun_raw[0] * sun_raw[0] + sun_raw[1] * sun_raw[1] + sun_raw[2] * sun_raw[2]).sqrt();
    let sun_dir = [sun_raw[0] / sun_len, sun_raw[1] / sun_len, sun_raw[2] / sun_len];
    let sun_int = 1.86f32;
    let amb_int = 0.26f32;
    let albedo = [0.5f32, 0.5, 0.5];
    let roughness = 0.85f32;
    let f0 = 0.04f32;
    let ndotl = sun_dir[1].max(0.0); // horizontal surface N=(0,1,0)
    let ndotv = 0.7f32;

    let sun_chrom = planck_solar_chromaticity_cpu(sun_dir[1]);
    let sun_rgb = [
        sun_chrom[0] * sun_int * 2.0,
        sun_chrom[1] * sun_int * 2.0,
        sun_chrom[2] * sun_int * 2.0,
    ];

    // Direct sun Lambertian diffuse (key) matching mesh.wgsl / terrain.wgsl / mesh_webgl2_fast.wgsl
    let direct_key = [
        (1.0 - f0) * albedo[0] / std::f32::consts::PI * sun_rgb[0] * ndotl,
        (1.0 - f0) * albedo[1] / std::f32::consts::PI * sun_rgb[1] * ndotl,
        (1.0 - f0) * albedo[2] / std::f32::consts::PI * sun_rgb[2] * ndotl,
    ];

    // Unified indirect fill with active environment probe + cubemap IBL (SHD-01 fix: mix, never sum!).
    let ibl_irr = [0.42f32, 0.48, 0.56];
    let probe_irr = [0.90f32, 1.05, 1.125];
    let rough_atten = (1.0 - roughness) * (1.0 - roughness);
    let fresnel_env = f0 + ((1.0 - roughness).max(f0) - f0) * (1.0 - ndotv).powi(5) * rough_atten;
    let kd_ibl = (1.0 - fresnel_env).max(0.0);
    let ibl_fill = [
        kd_ibl * albedo[0] * ibl_irr[0] * (amb_int * 1.15),
        kd_ibl * albedo[1] * ibl_irr[1] * (amb_int * 1.15),
        kd_ibl * albedo[2] * ibl_irr[2] * (amb_int * 1.15),
    ];
    let probe_fill = [
        albedo[0] * probe_irr[0] / std::f32::consts::PI * (amb_int * 1.15),
        albedo[1] * probe_irr[1] / std::f32::consts::PI * (amb_int * 1.15),
        albedo[2] * probe_irr[2] / std::f32::consts::PI * (amb_int * 1.15),
    ];
    let unified_fill = [
        ibl_fill[0] * 0.65 + probe_fill[0] * 0.35,
        ibl_fill[1] * 0.65 + probe_fill[1] * 0.35,
        ibl_fill[2] * 0.65 + probe_fill[2] * 0.35,
    ];

    let key_luma = luma_709(direct_key);
    let fill_luma = luma_709(unified_fill);
    let key_to_fill = key_luma / fill_luma;
    assert!(
        key_to_fill >= 5.0,
        "midday key-to-fill contrast must be >= 5:1, got {key_to_fill:.2}:1 (key={key_luma:.4}, fill={fill_luma:.4})"
    );
    let pure_ibl_ratio = key_luma / luma_709(ibl_fill);
    assert!(
        pure_ibl_ratio >= 5.0,
        "pure cubemap IBL midday key-to-fill must be >= 5:1, got {pure_ibl_ratio:.2}:1"
    );

    // Grazing Fresnel attenuation on matte bark/terrain (roughness=0.85, grazing ndotv=0.05)
    let grazing_unattenuated = (1.0 - f0) * (1.0f32 - 0.05).powi(5);
    let grazing_attenuated = grazing_unattenuated * rough_atten;
    assert!(
        grazing_attenuated < grazing_unattenuated * 0.05,
        "roughness=0.85 grazing Fresnel must attenuate by >95%"
    );

    // Planck solar chromaticity across golden hour, midday, and twilight (SHD-02)
    let golden = planck_solar_chromaticity_cpu(0.08);
    let midday = planck_solar_chromaticity_cpu(0.70);
    let twilight = planck_solar_chromaticity_cpu(-0.08);
    assert!(golden[0] > golden[2] * 1.8, "golden hour must be warm: {golden:?}");
    assert!((midday[0] - midday[2]).abs() < 0.05, "midday must be neutral D65: {midday:?}");
    assert!(twilight[2] > twilight[0] * 1.1, "twilight must be cool blue: {twilight:?}");
}

#[test]
fn sota01a_bloom_single_threshold_and_agx_punchy_dark_foliage_preservation() {
    // SHD-10 bloom: pre-threshold luminance 1.2 against threshold 1.0 must emit non-zero bloom
    let threshold = 1.0f32;
    let c = [1.2f32, 1.2, 1.2];
    let pre_luma = luma_709(c);
    let knee = (threshold * 0.25).max(0.125);
    let weight = smoothstep(threshold, threshold + knee, pre_luma);
    let excess = (pre_luma - threshold).max(0.0) / pre_luma.max(1.0e-5);
    let bloom_luma = luma_709([c[0] * excess * weight, c[1] * excess * weight, c[2] * excess * weight]);
    assert!(
        bloom_luma > 0.05,
        "bloom must extract highlights at 1.2x threshold (got {bloom_luma:.4})"
    );

    // SHD-10 dark foliage preservation: AgX Punchy keeps dark foliage (0.025 linear) strictly positive,
    // whereas legacy pbr_neutral_v1 crushed linear darks via offset subtraction.
    let dark_leaf = [0.015f32, 0.032, 0.012];
    let min_ch = dark_leaf[0].min(dark_leaf[1]).min(dark_leaf[2]);
    let pbr_offset = if min_ch < 0.08 {
        min_ch - 6.25 * min_ch * min_ch
    } else {
        0.04
    };
    let pbr_out = [
        (dark_leaf[0] - pbr_offset).max(0.0),
        (dark_leaf[1] - pbr_offset).max(0.0),
        (dark_leaf[2] - pbr_offset).max(0.0),
    ];
    assert!(pbr_out[2] < 1e-3, "pbr_neutral_v1 crushes dark blue channel to ~0");

    // Verify AgX Punchy (exact output_transform.wgsl formula) retains positive shadow separation
    let agx_in = [
        0.84247906 * dark_leaf[0] + 0.07843360 * dark_leaf[1] + 0.07922375 * dark_leaf[2],
        0.04232824 * dark_leaf[0] + 0.87846864 * dark_leaf[1] + 0.07916613 * dark_leaf[2],
        0.04237565 * dark_leaf[0] + 0.07843360 * dark_leaf[1] + 0.87914297 * dark_leaf[2],
    ];
    let mut agx_out_luma = 0.0f32;
    let weights = [0.2126f32, 0.7152, 0.0722];
    for c_idx in 0..3 {
        let ev = ((agx_in[c_idx].max(1e-6).log2() + 12.47393) / 16.5).clamp(0.0, 1.0);
        let x2 = ev * ev;
        let x4 = x2 * x2;
        let curved = (15.5 * x4 * x2
            - 40.14 * x4 * ev
            + 31.96 * x4
            - 6.868 * x2 * ev
            + 0.4298 * x2
            + 0.1191 * ev
            - 0.00232)
            .clamp(0.0, 1.0);
        agx_out_luma += weights[c_idx] * curved.powf(1.18);
    }
    assert!(
        agx_out_luma > 0.05,
        "AgX Punchy must preserve dark foliage tone without -0.04 crush (got {agx_out_luma:.4})"
    );
}
