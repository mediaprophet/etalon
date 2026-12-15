// Etalon WESL SOTA Artistic Debug & Display Uniform Module (`etalon::std::artistic_debug`)
// Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.

import etalon::anvil::overrides::{
    ANVIL_HW_PROFILE,
    FIDELITY_TIER,
    MAX_VOLUMETRIC_STEPS,
    RENDER_LENS_MODE,
    COLOR_OUTPUT_ENCODING,
    SANCTUARY_VIS_ONLY_GATE
};
import etalon::std::noise::{ign_noise};
import etalon::std::color::{
    grade_oklab_perceptual,
    linear_to_srgb_exact,
    tonemap_agx_punchy,
    tonemap_aces_filmic_hill,
    tonemap_pbr_neutral_branchless
};

// 64-byte (4 x vec4<f32>) 16-byte-aligned artistic & diagnostic debug uniform block.
// Zero vec3<f32> alignment traps across WGSL, SPIR-V std140, and WebGL2 GLSL ES 3.00 UBOs.
struct ArtisticDisplayDebugUniforms {
    // x: exposure (EV), y: tonemap_curve_id (0=AgX, 1=ACES Filmic, 2=PBR Neutral), z: oklab_contrast, w: oklab_chroma
    exposure_curve_contrast_chroma: vec4<f32>,
    // x: roughness_bias, y: sss_strength, z: sun_elevation_rad, w: fbm_warp_strength
    roughness_sss_sun_warp: vec4<f32>,
    // x: spring_damping, y: dither_gain, z: diagnostic_lens_mode, w: time_s
    spring_dither_lens_time: vec4<f32>,
    // xy: viewport width/height (px), zw: reciprocal viewport width/height (1/px)
    viewport_wh_inv_wh: vec4<f32>,
}

// Zero-mean triangular-PDF Interleaved Gradient Noise (IGN) sample in [-1.0, 1.0].
// Wraps frame index modulo 64 for exact f32 stability and applies coprime spatial + temporal
// decorrelation between the two uniform IGN draws before forming the triangular variate.
fn ign_dither_triangle(pixel_xy: vec2<f32>, frame_idx: u32) -> f32 {
    let phase0 = f32(frame_idx & 63u);
    let phase1 = f32((frame_idx + 17u) & 63u);
    let n0 = ign_noise(pixel_xy, phase0);
    let n1 = ign_noise(pixel_xy + vec2<f32>(17.0, 31.0), phase1);
    return n0 + n1 - 1.0;
}

// Branchless artistic display transform operating in linear sRGB after EV exposure scaling:
//   curve_id == 0u -> AgX (punchy filmic highlight desaturation)
//   curve_id == 1u -> Stephen Hill ACES Filmic RRT+ODT fit
//   curve_id == 2u -> Khronos PBR Neutral hue-preserving display transform
fn apply_artistic_tonemap(linear_rgb: vec3<f32>, curve_id: u32, exposure: f32) -> vec3<f32> {
    let exposed = max(linear_rgb, vec3<f32>(0.0)) * exp2(clamp(exposure, -12.0, 12.0));
    let agx = tonemap_agx_punchy(exposed);
    let aces = tonemap_aces_filmic_hill(exposed);
    let pbr_neutral = tonemap_pbr_neutral_branchless(exposed);
    let curve_01 = select(agx, aces, curve_id == 1u);
    return select(curve_01, pbr_neutral, curve_id == 2u);
}

// Perceptual Oklab grading, artistic tonemapping, and Anvil profile-aware output encoding + IGN dither.
fn artistic_debug_present_rgb(
    scene_linear: vec3<f32>,
    dbg: ArtisticDisplayDebugUniforms,
    pixel_xy: vec2<f32>,
    frame_idx: u32
) -> vec3<f32> {
    let exposure_ev = dbg.exposure_curve_contrast_chroma.x;
    let curve_id = u32(max(round(dbg.exposure_curve_contrast_chroma.y), 0.0));
    let contrast = dbg.exposure_curve_contrast_chroma.z;
    let chroma = dbg.exposure_curve_contrast_chroma.w;

    let graded_linear = grade_oklab_perceptual(scene_linear, exposure_ev, contrast, chroma);
    let mapped_linear = apply_artistic_tonemap(graded_linear, curve_id, 0.0);

    let use_srgb = (COLOR_OUTPUT_ENCODING == 0u) || (COLOR_OUTPUT_ENCODING == 2u);
    let encoded = select(mapped_linear, linear_to_srgb_exact(mapped_linear), use_srgb);
    let tri = ign_dither_triangle(pixel_xy, frame_idx);
    let dither_step = tri * (dbg.spring_dither_lens_time.y / 255.0);
    let dither_rgb = vec3<f32>(dither_step, -dither_step * 0.85, dither_step * 0.92);
    return clamp(encoded + dither_rgb, vec3<f32>(0.0), vec3<f32>(1.0));
}

// Effective volumetric march step cap scaled by ANVIL_HW_PROFILE (H0..H5), FIDELITY_TIER, and MAX_VOLUMETRIC_STEPS.
fn artistic_debug_volumetric_steps(requested_steps: u32) -> u32 {
    let half_steps = max(requested_steps >> 1u, 1u);
    let scaled = select(max(requested_steps, 1u), half_steps, FIDELITY_TIER <= 1u);
    var profile_cap: u32 = 24u;
    if (ANVIL_HW_PROFILE >= 5u) {
        profile_cap = 128u;
    } else if (ANVIL_HW_PROFILE == 4u) {
        profile_cap = 96u;
    } else if (ANVIL_HW_PROFILE == 3u) {
        profile_cap = 64u;
    } else if (ANVIL_HW_PROFILE == 2u) {
        profile_cap = 48u;
    } else if (ANVIL_HW_PROFILE == 1u) {
        profile_cap = 31u;
    }
    let tier_cap = min(MAX_VOLUMETRIC_STEPS, profile_cap);
    return min(scaled, max(tier_cap, 1u));
}

// Resolve effective diagnostic lens mode, honoring override and Sanctuary vis-only gate.
fn artistic_debug_effective_lens(dbg: ArtisticDisplayDebugUniforms) -> u32 {
    let raw_lens = u32(max(round(dbg.spring_dither_lens_time.z), 0.0));
    let selected = select(raw_lens, RENDER_LENS_MODE, RENDER_LENS_MODE != 0u);
    return select(selected, 0u, SANCTUARY_VIS_ONLY_GATE && (ANVIL_HW_PROFILE == 0u) && (selected > 7u));
}

// Compute clamped [0, 1] viewport UV directly from pre-inverted viewport dimensions.
fn artistic_debug_ndc_uv(frag_coord_xy: vec2<f32>, dbg: ArtisticDisplayDebugUniforms) -> vec2<f32> {
    return clamp(frag_coord_xy * dbg.viewport_wh_inv_wh.zw, vec2<f32>(0.0), vec2<f32>(1.0));
}
