// Etalon Output Adaptation Suite (`OUT-01` through `OUT-06`)
// Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.
//
// Unified fullscreen presentation and compute pass implementing:
//   OUT-01 (0u): Linear CIE 1931 XYZ -> Rec.2020 + ST-2084 PQ / BT.2100 HLG / AgX / ACES / PBR-Neutral + triangular IGN dither
//   OUT-02 (1u): Equidistant / orthographic fulldome fisheye ray-projection remap
//   OUT-03 (2u): Multi-view plenoptic quilt / SLM angular-spectrum phase light-field synthesis
//   OUT-04 (3u): Radial foveated XR gaze-centered warp + lateral chromatic dispersion pre-compensation
//   OUT-05 (4u): Temporal ITU-R BT.1702 Harding (< 3.0 Hz) luminance & saturated-red flash slew-rate regulator
//   OUT-06 (5u): WebGL2 1-TU Morton 2x2 packed EMF compat atlas sampling path

const OA_PI: f32 = 3.14159265359;
const OA_TAU: f32 = 6.28318530718;
const OA_INV_PI: f32 = 0.31830988618;

const OA_MODE_OUT01_REC2020_HDR: u32 = 0u;
const OA_MODE_OUT02_FULLDOME_FISHEYE: u32 = 1u;
const OA_MODE_OUT03_PLENOPTIC_QUILT: u32 = 2u;
const OA_MODE_OUT04_FOVEATED_XR: u32 = 3u;
const OA_MODE_OUT05_HARDING_TEMPORAL: u32 = 4u;
const OA_MODE_OUT06_WEBGL2_ATLAS: u32 = 5u;
const OA_MODE_OUT07_MULTI_FRUSTUM: u32 = 6u;

const OA_TRANSFER_SDR: u32 = 0u;
const OA_TRANSFER_ST2084_PQ: u32 = 1u;
const OA_TRANSFER_HLG_BT2100: u32 = 2u;

const OA_TONEMAP_AGX: u32 = 0u;
const OA_TONEMAP_ACES_FILMIC: u32 = 1u;
const OA_TONEMAP_PBR_NEUTRAL: u32 = 2u;
const OA_TONEMAP_BYPASS: u32 = 3u;

const OA_FLAG_INPUT_IS_CIE_XYZ: u32 = 1u;
const OA_FLAG_SURFACE_IS_SRGB_HW: u32 = 2u;
const OA_FLAG_ENABLE_DITHER: u32 = 4u;
const OA_FLAG_INPUT_IS_REC2020: u32 = 8u;
const OA_FLAG_HW_PROFILE_EXPLICIT: u32 = 64u;

// 128-byte (8 x vec4) 16-byte-aligned uniform block; zero vec3 alignment traps, zero reserved keywords.
struct OutputAdaptationUniforms {
    // x: mode_u32 (0..5), y: submode_u32, z: tonemap_curve_u32 (0..3), w: color_flags_u32
    mode_flags: vec4<u32>,
    // xy: viewport width/height (px), zw: reciprocal width/height (1/px)
    viewport_px_inv: vec4<f32>,
    // x: exposure_scale, y: dither_strength, z: hdr_reference_white_nits, w: frame_index_f32
    exposure_dither_nits_frame: vec4<f32>,
    // xyz: white_balance_gains, w: hdr_peak_nits
    white_balance_and_peak: vec4<f32>,
    // x: dome_fov_rad, y: dome_tilt_rad, z: quilt_cols, w: quilt_rows
    fisheye_quilt_params: vec4<f32>,
    // x: view_cone_rad, y: slm_wavelength_um, z: gaze_uv_x, w: gaze_uv_y
    quilt_slm_fovea_params: vec4<f32>,
    // x: fovea_inner_radius, y: fovea_periphery_compression, z: chromatic_dispersion_r_b, w: fovea_edge_falloff
    fovea_chromatic_params: vec4<f32>,
    // x: dt_sec, y: max_flash_hz, z: atlas_tile_id, w: atlas_tiles_per_side_log2
    harding_and_atlas_params: vec4<f32>,
};

// WP-SOTA-16: Frozen 64-byte ObserverLensUniform matching observer_lenses.rs byte-for-byte.
struct ObserverLensUniform {
    mode: u32,
    flags: u32,
    target_band_min_hz: f32,
    target_band_max_hz: f32,
    temp_min_k: f32,
    temp_max_k: f32,
    uv_sensitivity_gain: f32,
    exposure_scale: f32,
    geomagnetic_field_ut: vec4<f32>,
    stokes_display_params: vec4<f32>, // x: dolp_gain, y: chroma_weight, z: unused, w: lut_strength [0,1]
};

@group(0) @binding(0) var u_sampler: sampler;
@group(0) @binding(1) var u_current_tex: texture_2d<f32>;
@group(0) @binding(2) var u_prev_tex: texture_2d<f32>;
@group(0) @binding(3) var<uniform> u_params: OutputAdaptationUniforms;
// Accessed exclusively by `cs_output_adaptation_pass`; unused and omitted in WebGL2 VS/FS compilation.
@group(0) @binding(4) var<storage, read_write> cs_output_pixels: array<vec4<f32>>;
@group(0) @binding(5) var<uniform> u_observer_lens: ObserverLensUniform;
@group(0) @binding(6) var u_aux_emf_tex: texture_2d<f32>;
@group(0) @binding(7) var u_lut_3d: texture_3d<f32>;

struct OutputVsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

fn oa_safe_pow_v3(base: vec3<f32>, exponent: vec3<f32>) -> vec3<f32> {
    let pos = max(base, vec3<f32>(0.0));
    let computed = pow(max(pos, vec3<f32>(1.0e-12)), exponent);
    return select(vec3<f32>(0.0), computed, pos > vec3<f32>(0.0));
}

fn oa_safe_pow_f32(base: f32, exponent: f32) -> f32 {
    let pos = max(base, 0.0);
    let computed = pow(max(pos, 1.0e-12), exponent);
    return select(0.0, computed, pos > 0.0);
}

fn oa_safe_atan2(y: f32, x: f32) -> f32 {
    let near_zero = (abs(x) < 1.0e-7) && (abs(y) < 1.0e-7);
    let safe_x = select(x, 1.0, near_zero);
    let safe_y = select(y, 0.0, near_zero);
    return atan2(safe_y, safe_x);
}

fn oa_safe_normalize3(v: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let m2 = dot(v, v);
    let valid = (m2 > 1.0e-10) && (m2 < 1.0e20);
    return select(fallback, v * inverseSqrt(max(m2, 1.0e-10)), valid);
}

fn oa_resolve_hw_profile(flags: u32) -> u32 {
    let is_explicit = (flags & OA_FLAG_HW_PROFILE_EXPLICIT) != 0u;
    let encoded = min((flags >> 8u) & 7u, 5u);
    return select(3u, encoded, is_explicit);
}

fn oa_resolve_transfer_mode(mode_id: u32, submode_id: u32, flags: u32) -> u32 {
    let flag_xfer = min((flags >> 4u) & 3u, 2u);
    let out01_xfer = min(submode_id, 2u);
    return select(flag_xfer, max(out01_xfer, flag_xfer), mode_id == OA_MODE_OUT01_REC2020_HDR);
}

// D65 Linear sRGB (BT.709) <-> CIE 1931 XYZ <-> Linear ITU-R BT.2020
fn oa_linear_srgb_to_cie_xyz(rgb: vec3<f32>) -> vec3<f32> {
    let c = max(rgb, vec3<f32>(0.0));
    return vec3<f32>(
        dot(c, vec3<f32>(0.4124564, 0.3575761, 0.1804375)),
        dot(c, vec3<f32>(0.2126729, 0.7151522, 0.0721750)),
        dot(c, vec3<f32>(0.0193339, 0.1191920, 0.9503041))
    );
}

fn oa_cie_xyz_to_rec2020(xyz: vec3<f32>) -> vec3<f32> {
    let c = max(xyz, vec3<f32>(0.0));
    return max(
        vec3<f32>(
            dot(c, vec3<f32>(1.7166512, -0.3556708, -0.2533663)),
            dot(c, vec3<f32>(-0.6666844, 1.6164812, 0.0157685)),
            dot(c, vec3<f32>(0.0176399, -0.0427706, 0.9421031))
        ),
        vec3<f32>(0.0)
    );
}

fn oa_rec2020_to_linear_srgb(rec2020: vec3<f32>) -> vec3<f32> {
    let c = max(rec2020, vec3<f32>(0.0));
    return max(
        vec3<f32>(
            dot(c, vec3<f32>(1.6604910, -0.5876411, -0.0728499)),
            dot(c, vec3<f32>(-0.1245505, 1.1328999, -0.0083494)),
            dot(c, vec3<f32>(-0.0181508, -0.1005789, 1.1187297))
        ),
        vec3<f32>(0.0)
    );
}

fn oa_srgb_to_linear(c_in: vec3<f32>) -> vec3<f32> {
    let c = clamp(c_in, vec3<f32>(0.0), vec3<f32>(1.0));
    let lo = c * (1.0 / 12.92);
    let hi = oa_safe_pow_v3((c + vec3<f32>(0.055)) * (1.0 / 1.055), vec3<f32>(2.4));
    return select(hi, lo, c <= vec3<f32>(0.04045));
}

fn oa_linear_to_srgb(linear: vec3<f32>) -> vec3<f32> {
    let c = max(linear, vec3<f32>(0.0));
    let lo = c * 12.92;
    let hi = fma(oa_safe_pow_v3(c, vec3<f32>(1.0 / 2.4)), vec3<f32>(1.055), vec3<f32>(-0.055));
    return clamp(select(hi, lo, c <= vec3<f32>(0.0031308)), vec3<f32>(0.0), vec3<f32>(1.0));
}

// SMPTE ST-2084 PQ OETF (normalized 0..1 corresponding to 0..10,000 nits)
fn oa_linear_to_pq_st2084(l_norm_in: vec3<f32>) -> vec3<f32> {
    let l_norm = clamp(l_norm_in, vec3<f32>(0.0), vec3<f32>(1.0));
    let ym1 = oa_safe_pow_v3(l_norm, vec3<f32>(0.1593017578125));
    let num = fma(vec3<f32>(18.8515625), ym1, vec3<f32>(0.8359375));
    let den = fma(vec3<f32>(18.6875), ym1, vec3<f32>(1.0));
    let pq = oa_safe_pow_v3(num / max(den, vec3<f32>(1.0e-7)), vec3<f32>(78.84375));
    return select(vec3<f32>(0.0), clamp(pq, vec3<f32>(0.0), vec3<f32>(1.0)), l_norm > vec3<f32>(0.0));
}

// SMPTE ST-2084 PQ EOTF (signal 0..1 -> linear 0..1 representing 0..10,000 nits)
fn oa_pq_st2084_to_linear(pq_in: vec3<f32>) -> vec3<f32> {
    let n = clamp(pq_in, vec3<f32>(0.0), vec3<f32>(1.0));
    let p = oa_safe_pow_v3(n, vec3<f32>(1.0 / 78.84375));
    let num = max(p - vec3<f32>(0.8359375), vec3<f32>(0.0));
    let den = max(vec3<f32>(18.8515625) - vec3<f32>(18.6875) * p, vec3<f32>(1.0e-7));
    let lin = oa_safe_pow_v3(num / den, vec3<f32>(1.0 / 0.1593017578125));
    return select(vec3<f32>(0.0), clamp(lin, vec3<f32>(0.0), vec3<f32>(1.0)), num > vec3<f32>(0.0));
}

// ITU-R BT.2100 Hybrid Log-Gamma (HLG) OETF & inverse EOTF
fn oa_linear_to_hlg_bt2100(e_in: vec3<f32>) -> vec3<f32> {
    let e = clamp(e_in, vec3<f32>(0.0), vec3<f32>(1.0));
    let lo = sqrt(3.0 * e);
    let hi = fma(vec3<f32>(0.17883277), log(max(fma(vec3<f32>(12.0), e, vec3<f32>(-0.28466892)), vec3<f32>(1.0e-6))), vec3<f32>(0.55991073));
    return clamp(select(hi, lo, e <= vec3<f32>(1.0 / 12.0)), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn oa_hlg_bt2100_to_linear(ep_in: vec3<f32>) -> vec3<f32> {
    let ep = clamp(ep_in, vec3<f32>(0.0), vec3<f32>(1.0));
    let lo = (ep * ep) * (1.0 / 3.0);
    let hi = (exp((ep - vec3<f32>(0.55991073)) * (1.0 / 0.17883277)) + vec3<f32>(0.28466892)) * (1.0 / 12.0);
    return clamp(select(hi, lo, ep <= vec3<f32>(0.5)), vec3<f32>(0.0), vec3<f32>(1.0));
}

// Tone mapping curves operating on linear Rec.2020
fn oa_tonemap_pbr_neutral(c_in: vec3<f32>) -> vec3<f32> {
    let c0 = max(c_in, vec3<f32>(0.0));
    let min_ch = min(c0.r, min(c0.g, c0.b));
    let offset = select(0.04, fma(-6.25 * min_ch, min_ch, min_ch), min_ch < 0.08);
    let color = max(c0 - vec3<f32>(offset), vec3<f32>(0.0));
    let peak = max(color.r, max(color.g, color.b));
    let start_compression = 0.76;
    let d = 1.0 - start_compression;
    let safe_peak = max(peak, start_compression + 1.0e-5);
    let new_peak = 1.0 - (d * d) / (safe_peak + d - start_compression);
    let scaled = color * (new_peak / safe_peak);
    let gray_mix = 1.0 - 1.0 / fma(0.15, safe_peak - new_peak, 1.0);
    let compressed = mix(scaled, vec3<f32>(new_peak), gray_mix);
    return select(compressed, color, peak < start_compression);
}

fn oa_tonemap_agx(c_in: vec3<f32>) -> vec3<f32> {
    let v = max(c_in, vec3<f32>(1.0e-6));
    let agx_in = vec3<f32>(
        dot(v, vec3<f32>(0.84247906, 0.07843360, 0.07922375)),
        dot(v, vec3<f32>(0.04232824, 0.87846864, 0.07916613)),
        dot(v, vec3<f32>(0.04237565, 0.07843360, 0.87914297))
    );
    let ev = clamp((log2(max(agx_in, vec3<f32>(1.0e-6))) + vec3<f32>(12.47393)) * (1.0 / 16.5), vec3<f32>(0.0), vec3<f32>(1.0));
    let x2 = ev * ev;
    let x4 = x2 * x2;
    let curved = clamp(
        fma(vec3<f32>(15.5), x4 * x2,
            fma(vec3<f32>(-40.14), x4 * ev,
            fma(vec3<f32>(31.96), x4,
            fma(vec3<f32>(-6.868), x2 * ev,
            fma(vec3<f32>(0.4298), x2,
            fma(vec3<f32>(0.1191), ev, vec3<f32>(-0.00232))))))),
        vec3<f32>(0.0),
        vec3<f32>(1.0)
    );
    let agx_out = vec3<f32>(
        dot(curved, vec3<f32>(1.19687901, -0.09802088, -0.09902974)),
        dot(curved, vec3<f32>(-0.05289685, 1.15190313, -0.09896118)),
        dot(curved, vec3<f32>(-0.05297164, -0.09804345, 1.15107367))
    );
    return oa_srgb_to_linear(agx_out);
}

fn oa_tonemap_aces_filmic(c_in: vec3<f32>) -> vec3<f32> {
    let v = max(c_in, vec3<f32>(0.0));
    let aces_in = vec3<f32>(
        dot(v, vec3<f32>(0.59719, 0.35458, 0.04823)),
        dot(v, vec3<f32>(0.07600, 0.90834, 0.01566)),
        dot(v, vec3<f32>(0.02840, 0.13383, 0.83777))
    );
    let a = aces_in * (aces_in + vec3<f32>(0.0245786)) - vec3<f32>(0.000090537);
    let b = aces_in * fma(aces_in, vec3<f32>(0.983729), vec3<f32>(0.4329510)) + vec3<f32>(0.238081);
    let rrt = a / max(b, vec3<f32>(1.0e-6));
    let aces_out = vec3<f32>(
        dot(rrt, vec3<f32>(1.60475, -0.53108, -0.07367)),
        dot(rrt, vec3<f32>(-0.10208, 1.10813, -0.00605)),
        dot(rrt, vec3<f32>(-0.00327, -0.07276, 1.07602))
    );
    return clamp(aces_out, vec3<f32>(0.0), vec3<f32>(1.0));
}

// Triangular-PDF Interleaved Gradient Noise (IGN) dither
fn oa_ign_noise(pixel_xy: vec2<f32>, phase_u: u32) -> f32 {
    let phase_f = f32(phase_u & 63u);
    let p = pixel_xy + vec2<f32>(5.588238 * fract(phase_f * 0.015625) * 64.0);
    return fract(52.9829189 * fract(dot(p, vec2<f32>(0.06711056, 0.00583715))));
}

fn oa_ign_triangular_dither(pixel_xy: vec2<f32>, frame_index: f32, strength: f32) -> vec3<f32> {
    let f_idx = u32(max(floor(max(frame_index, 0.0)), 0.0));
    let n0 = oa_ign_noise(pixel_xy, f_idx);
    let n1 = oa_ign_noise(pixel_xy + vec2<f32>(17.0, 31.0), f_idx + 17u);
    let tri = (n0 + n1 - 1.0) * (max(strength, 0.0) / 255.0);
    return vec3<f32>(tri, -tri * 0.85, tri * 0.92);
}

fn oa_input_to_rec2020(raw_rgb: vec3<f32>, flags: u32) -> vec3<f32> {
    let is_xyz = (flags & OA_FLAG_INPUT_IS_CIE_XYZ) != 0u;
    let is_2020 = (flags & OA_FLAG_INPUT_IS_REC2020) != 0u;
    let from_srgb = oa_cie_xyz_to_rec2020(oa_linear_srgb_to_cie_xyz(raw_rgb));
    let from_xyz = oa_cie_xyz_to_rec2020(raw_rgb);
    let direct_2020 = max(raw_rgb, vec3<f32>(0.0));
    let non_xyz = select(from_srgb, direct_2020, is_2020);
    return select(non_xyz, from_xyz, is_xyz);
}

fn oa_grade_and_tonemap_rec2020(
    rec2020_in: vec3<f32>,
    exposure_scale: f32,
    wb_gains: vec3<f32>,
    curve_id: u32
) -> vec3<f32> {
    let bal = max(rec2020_in * max(exposure_scale, 0.0) * max(wb_gains, vec3<f32>(0.0)), vec3<f32>(0.0));
    let c_agx = oa_tonemap_agx(bal);
    let c_aces = oa_tonemap_aces_filmic(bal);
    let c_pbr = oa_tonemap_pbr_neutral(bal);
    let s01 = select(c_agx, c_aces, curve_id == OA_TONEMAP_ACES_FILMIC);
    let s012 = select(s01, c_pbr, curve_id == OA_TONEMAP_PBR_NEUTRAL);
    return select(s012, bal, curve_id >= OA_TONEMAP_BYPASS);
}

fn oa_encode_display(
    graded_2020: vec3<f32>,
    flags: u32,
    transfer_mode: u32,
    ref_white_nits: f32,
    peak_nits: f32,
    dither_strength: f32,
    frame_index: f32,
    pixel_xy: vec2<f32>
) -> vec3<f32> {
    let safe_ref_nits = max(ref_white_nits, 1.0);
    let safe_peak_nits = max(peak_nits, 100.0);

    let sdr_linear = oa_rec2020_to_linear_srgb(graded_2020);
    let hw_srgb = (flags & OA_FLAG_SURFACE_IS_SRGB_HW) != 0u;
    let sdr_encoded = select(
        oa_linear_to_srgb(sdr_linear),
        clamp(sdr_linear, vec3<f32>(0.0), vec3<f32>(1.0)),
        hw_srgb
    );

    let pq_encoded = oa_linear_to_pq_st2084(graded_2020 * (safe_ref_nits / 10000.0));
    let hlg_encoded = oa_linear_to_hlg_bt2100(graded_2020 * (safe_ref_nits / safe_peak_nits));

    let x01 = select(sdr_encoded, pq_encoded, transfer_mode == OA_TRANSFER_ST2084_PQ);
    let encoded = select(x01, hlg_encoded, transfer_mode == OA_TRANSFER_HLG_BT2100);

    let do_dither = (flags & OA_FLAG_ENABLE_DITHER) != 0u;
    let dither = select(
        vec3<f32>(0.0),
        oa_ign_triangular_dither(pixel_xy, frame_index, dither_strength),
        do_dither
    );
    return clamp(encoded + dither, vec3<f32>(0.0), vec3<f32>(1.0));
}

fn oa_decode_prev_to_rec2020(
    prev_raw: vec3<f32>,
    flags: u32,
    transfer_mode: u32,
    ref_white_nits: f32,
    peak_nits: f32
) -> vec3<f32> {
    let safe_ref_nits = max(ref_white_nits, 1.0);
    let safe_peak_nits = max(peak_nits, 100.0);
    let hw_srgb = (flags & OA_FLAG_SURFACE_IS_SRGB_HW) != 0u;

    let prev_srgb_lin = select(oa_srgb_to_linear(prev_raw), max(prev_raw, vec3<f32>(0.0)), hw_srgb);
    let prev_from_sdr = oa_cie_xyz_to_rec2020(oa_linear_srgb_to_cie_xyz(prev_srgb_lin));
    let prev_from_pq = oa_pq_st2084_to_linear(prev_raw) * (10000.0 / safe_ref_nits);
    let prev_from_hlg = oa_hlg_bt2100_to_linear(prev_raw) * (safe_peak_nits / safe_ref_nits);

    let p01 = select(prev_from_sdr, prev_from_pq, transfer_mode == OA_TRANSFER_ST2084_PQ);
    return select(p01, prev_from_hlg, transfer_mode == OA_TRANSFER_HLG_BT2100);
}

// OUT-02: Equidistant / orthographic fulldome fisheye ray-projection remap
fn oa_fulldome_sample_uv(uv: vec2<f32>, submode_id: u32, aa_uv_fw: f32) -> vec3<f32> {
    let wh = max(u_params.viewport_px_inv.xy, vec2<f32>(1.0));
    let min_dim = max(min(wh.x, wh.y), 1.0);
    let aspect_scale = wh / min_dim;
    let ndc_xy = fma(uv, vec2<f32>(2.0), vec2<f32>(-1.0)) * aspect_scale;
    let r = length(ndc_xy);

    let edge_aa = max(aa_uv_fw * max(aspect_scale.x, aspect_scale.y) * 2.0, 1.0e-4);
    let inside_dome = 1.0 - smoothstep(1.0 - edge_aa, 1.0 + edge_aa, r);

    let half_fov = 0.5 * clamp(u_params.fisheye_quilt_params.x, 0.01, OA_PI);
    let r_clamped = clamp(r, 0.0, 1.0);
    let theta_equidist = r_clamped * half_fov;
    let theta_ortho = asin(clamp(r_clamped * sin(half_fov), 0.0, 1.0));
    let theta = select(theta_equidist, theta_ortho, submode_id == 1u);

    let phi = oa_safe_atan2(ndc_xy.y, ndc_xy.x);
    let sin_t = sin(theta);
    let dir0 = oa_safe_normalize3(
        vec3<f32>(sin_t * cos(phi), sin_t * sin(phi), cos(theta)),
        vec3<f32>(0.0, 0.0, 1.0)
    );

    let tilt = u_params.fisheye_quilt_params.y;
    let ct = cos(tilt);
    let st = sin(tilt);
    let dir = vec3<f32>(
        dir0.x,
        fma(ct, dir0.y, -st * dir0.z),
        fma(st, dir0.y, ct * dir0.z)
    );

    let lon = oa_safe_atan2(dir.x, dir.z);
    let lat = asin(clamp(dir.y, -1.0, 1.0));
    let sample_uv = vec2<f32>(
        fract(0.5 + lon * (1.0 / OA_TAU)),
        clamp(0.5 - lat * OA_INV_PI, 0.0, 1.0)
    );
    return vec3<f32>(sample_uv, inside_dome);
}

// OUT-03: Multi-view plenoptic quilt + SLM angular-spectrum phase light-field synthesis
fn oa_cgh_angular_spectrum_phase(fx_per_um: f32, fy_per_um: f32, lambda_um: f32, z_mm: f32) -> f32 {
    let wl_um = max(lambda_um, 0.25);
    let u = fx_per_um * wl_um;
    let v = fy_per_um * wl_um;
    let rad2 = max(1.0 - fma(u, u, v * v), 0.0);
    let kz_cycles_per_mm = (sqrt(rad2) / wl_um) * 1000.0;
    return fract(kz_cycles_per_mm * z_mm) * OA_TAU;
}

fn oa_plenoptic_quilt_sample(uv: vec2<f32>, submode_id: u32) -> vec3<f32> {
    let cols = max(floor(max(u_params.fisheye_quilt_params.z, 1.0)), 1.0);
    let rows = max(floor(max(u_params.fisheye_quilt_params.w, 1.0)), 1.0);
    let total_views = max(cols * rows - 1.0, 1.0);
    let uv_c = clamp(uv, vec2<f32>(0.0), vec2<f32>(0.999999));
    let scaled = uv_c * vec2<f32>(cols, rows);
    let tile_xy = min(floor(scaled), vec2<f32>(cols - 1.0, rows - 1.0));
    let local_uv = fract(scaled);
    let view_idx = tile_xy.y * cols + tile_xy.x;
    let view_norm = clamp(view_idx / total_views, 0.0, 1.0) - 0.5;
    let view_cone = clamp(u_params.quilt_slm_fovea_params.x, 0.01, 2.2);
    let theta_view = view_norm * view_cone;

    let depth_hint = clamp(textureSampleLevel(u_prev_tex, u_sampler, local_uv, 0.0).r, 0.0, 1.0);
    let parallax_dx = sin(theta_view) * (0.045 * (depth_hint - 0.5) - 0.025);
    let sample_uv = clamp(local_uv + vec2<f32>(parallax_dx, 0.0), vec2<f32>(0.0), vec2<f32>(1.0));
    let view_rgb = textureSampleLevel(u_current_tex, u_sampler, sample_uv, 0.0).rgb;

    let wl_um = max(u_params.quilt_slm_fovea_params.y, 0.25);
    let f_xy = (local_uv - vec2<f32>(0.5)) * (0.90 / wl_um);
    let z_mm = 1.0 + view_norm * 4.0;
    let phase = oa_cgh_angular_spectrum_phase(f_xy.x, f_xy.y, wl_um, z_mm);
    let slm_carrier = 0.5 + 0.5 * cos(phase);
    return select(view_rgb, view_rgb * slm_carrier, submode_id == 1u);
}

// OUT-04: Radial foveated XR gaze-centered warp + chromatic dispersion pre-compensation
fn oa_foveated_xr_sample(uv: vec2<f32>, submode_id: u32, hw_profile: u32, flags: u32) -> vec3<f32> {
    let gaze = clamp(u_params.quilt_slm_fovea_params.zw, vec2<f32>(0.0), vec2<f32>(1.0));
    let delta = uv - gaze;
    let dist = length(delta);
    let dir = select(
        vec2<f32>(0.0),
        delta * inverseSqrt(max(dot(delta, delta), 1.0e-12)),
        dist > 1.0e-6
    );
    let inner_r = max(u_params.fovea_chromatic_params.x, 0.02);
    let compression = clamp(u_params.fovea_chromatic_params.y, 0.0, 2.0);
    let excess = max(dist - inner_r, 0.0);
    let warped_r = dist + excess * excess * compression;

    let ca_raw = clamp(u_params.fovea_chromatic_params.z, -0.08, 0.08);
    let ca = select(ca_raw, 0.0, (submode_id == 1u) || (hw_profile == 0u));
    let r2 = dist * dist;

    let uv_r = clamp(gaze + dir * (warped_r * (1.0 - ca * r2)), vec2<f32>(0.0), vec2<f32>(1.0));
    let uv_g = clamp(gaze + dir * warped_r, vec2<f32>(0.0), vec2<f32>(1.0));
    let uv_b = clamp(gaze + dir * (warped_r * (1.0 + ca * r2)), vec2<f32>(0.0), vec2<f32>(1.0));

    let s_r = oa_input_to_rec2020(textureSampleLevel(u_current_tex, u_sampler, uv_r, 0.0).rgb, flags).x;
    let s_g = oa_input_to_rec2020(textureSampleLevel(u_current_tex, u_sampler, uv_g, 0.0).rgb, flags).y;
    let s_b = oa_input_to_rec2020(textureSampleLevel(u_current_tex, u_sampler, uv_b, 0.0).rgb, flags).z;

    let falloff = clamp(u_params.fovea_chromatic_params.w, 0.0, 1.0);
    let vignette = 1.0 - smoothstep(0.85, 1.15, dist) * falloff;
    return max(vec3<f32>(s_r, s_g, s_b), vec3<f32>(0.0)) * vignette;
}

// OUT-05: Temporal ITU-R BT.1702 Harding (< 3.0 Hz) luminance & saturated-red flash slew-rate regulator
fn oa_harding_regulate_rec2020(
    curr_disp_2020: vec3<f32>,
    prev_disp_2020: vec3<f32>,
    dt_sec: f32,
    max_flash_hz: f32,
    regulate_red: bool
) -> vec3<f32> {
    let bt2020_w = vec3<f32>(0.2627002, 0.6779981, 0.0593017);
    let y_lin_curr = max(dot(curr_disp_2020, bt2020_w), 0.0);
    let y_lin_prev = max(dot(prev_disp_2020, bt2020_w), 0.0);

    let y_rel_curr = oa_safe_pow_f32(y_lin_curr / (1.0 + y_lin_curr), 1.0 / 2.2);
    let y_rel_prev = oa_safe_pow_f32(y_lin_prev / (1.0 + y_lin_prev), 1.0 / 2.2);

    let safe_hz = clamp(max_flash_hz, 0.5, 2.90);
    let safe_dt = max(dt_sec, 1.0e-4);
    let max_step = clamp(0.19 * safe_hz * safe_dt, 0.008, 0.085);

    let y_rel_clamped = clamp(
        y_rel_curr,
        max(y_rel_prev - max_step, 0.0),
        min(y_rel_prev + max_step, 0.995)
    );
    let needs_rel_clamp = abs(y_rel_curr - y_rel_prev) > max_step;

    let p = oa_safe_pow_f32(y_rel_clamped, 2.2);
    let y_lin_from_rel = p / max(1.0 - p, 1.0e-4);
    let y_lin_target = select(y_lin_curr, y_lin_from_rel, needs_rel_clamp);
    let y_lin_clamped = clamp(y_lin_target, max(y_lin_prev - max_step, 0.0), y_lin_prev + max_step);

    let needs_luma_clamp = needs_rel_clamp || (abs(y_lin_curr - y_lin_prev) > max_step);
    let scale = clamp(y_lin_clamped / max(y_lin_curr, 1.0e-5), 0.0, 32.0);
    let luma_regulated = select(curr_disp_2020, curr_disp_2020 * scale, needs_luma_clamp);

    // ITU-R BT.1702 saturated-red flash gate: R / (R + G + B) >= 0.80 and |d(R - G)| >= 0.20
    let sum_c = max(luma_regulated.x + luma_regulated.y + luma_regulated.z, 1.0e-4);
    let sum_p = max(prev_disp_2020.x + prev_disp_2020.y + prev_disp_2020.z, 1.0e-4);
    let is_sat_red = ((luma_regulated.x / sum_c) >= 0.80) || ((prev_disp_2020.x / sum_p) >= 0.80);
    let rg_curr = luma_regulated.x - luma_regulated.y;
    let rg_prev = prev_disp_2020.x - prev_disp_2020.y;
    let rg_diff = abs(rg_curr - rg_prev);
    let max_red_step = clamp(0.38 * safe_hz * safe_dt, 0.015, 0.175);
    let needs_red_clamp = regulate_red && is_sat_red && (rg_diff > max_red_step);
    let t_red = clamp(max_red_step / max(rg_diff, 1.0e-5), 0.0, 1.0);
    let red_regulated = mix(prev_disp_2020, luma_regulated, t_red);
    return select(luma_regulated, red_regulated, needs_red_clamp);
}

// OUT-06: WebGL2 1-TU Morton 2x2 packed atlas helpers
fn oa_morton_tile_origin_uv(tile_id: u32, tiles_per_side_log2: u32) -> vec2<f32> {
    let side = f32(1u << min(tiles_per_side_log2, 8u));
    var x = tile_id & 0x55555555u;
    var y = (tile_id >> 1u) & 0x55555555u;
    x = (x | (x >> 1u)) & 0x33333333u;
    x = (x | (x >> 2u)) & 0x0F0F0F0Fu;
    x = (x | (x >> 4u)) & 0x00FF00FFu;
    x = (x | (x >> 8u)) & 0x0000FFFFu;
    y = (y | (y >> 1u)) & 0x33333333u;
    y = (y | (y >> 2u)) & 0x0F0F0F0Fu;
    y = (y | (y >> 4u)) & 0x00FF00FFu;
    y = (y | (y >> 8u)) & 0x0000FFFFu;
    return vec2<f32>(f32(x), f32(y)) / max(side, 1.0);
}

fn oa_oct_decode_normal(e: vec2<f32>) -> vec3<f32> {
    var v = vec3<f32>(e.x, e.y, 1.0 - abs(e.x) - abs(e.y));
    let t = max(-v.z, 0.0);
    let adjust = select(vec2<f32>(t), vec2<f32>(-t), v.xy >= vec2<f32>(0.0));
    v = vec3<f32>(v.xy + adjust, v.z);
    return oa_safe_normalize3(v, vec3<f32>(0.0, 0.0, 1.0));
}

fn oa_jakob_hanika_reflectance4(coeffs: vec3<f32>, lambdas_nm: vec4<f32>) -> vec4<f32> {
    let u = clamp((lambdas_nm - vec4<f32>(380.0)) * 0.0025, vec4<f32>(0.0), vec4<f32>(1.0));
    let f = fma(u, fma(vec4<f32>(coeffs.x), u, vec4<f32>(coeffs.y)), vec4<f32>(coeffs.z));
    return fma(f * inverseSqrt(fma(f, f, vec4<f32>(1.0))), vec4<f32>(0.5), vec4<f32>(0.5));
}

fn oa_wyman_cmf_x4(lambdas_nm: vec4<f32>) -> vec4<f32> {
    let dx1 = (lambdas_nm - vec4<f32>(599.8)) * (1.0 / 43.2);
    let dx2 = (lambdas_nm - vec4<f32>(442.0)) * (1.0 / 32.0);
    let dx3 = (lambdas_nm - vec4<f32>(501.1)) * (1.0 / 20.4);
    let x1 = 1.056 * exp(-0.5 * (dx1 * dx1));
    let x2 = 0.362 * exp(-0.5 * (dx2 * dx2));
    let x3 = -0.065 * exp(-0.5 * (dx3 * dx3));
    return max(x1 + x2 + x3, vec4<f32>(0.0));
}

fn oa_wyman_cmf_y4(lambdas_nm: vec4<f32>) -> vec4<f32> {
    let dy1 = (lambdas_nm - vec4<f32>(568.8)) * (1.0 / 46.9);
    let dy2 = (lambdas_nm - vec4<f32>(530.9)) * (1.0 / 16.3);
    let y1 = 0.821 * exp(-0.5 * (dy1 * dy1));
    let y2 = 0.286 * exp(-0.5 * (dy2 * dy2));
    return max(y1 + y2, vec4<f32>(0.0));
}

fn oa_wyman_cmf_z4(lambdas_nm: vec4<f32>) -> vec4<f32> {
    let dz1 = (lambdas_nm - vec4<f32>(437.0)) * (1.0 / 11.8);
    let dz2 = (lambdas_nm - vec4<f32>(459.0)) * (1.0 / 26.0);
    let z1 = 1.217 * exp(-0.5 * (dz1 * dz1));
    let z2 = 0.681 * exp(-0.5 * (dz2 * dz2));
    return max(z1 + z2, vec4<f32>(0.0));
}

fn oa_integrate_cie1931_xyz(radiance4: vec4<f32>, lambdas_nm: vec4<f32>) -> vec3<f32> {
    let rad = max(radiance4, vec4<f32>(0.0));
    let wx = oa_wyman_cmf_x4(lambdas_nm);
    let wy = oa_wyman_cmf_y4(lambdas_nm);
    let wz = oa_wyman_cmf_z4(lambdas_nm);
    let norm_x = max(dot(vec4<f32>(1.0), wx), 1.0e-4);
    let norm_y = max(dot(vec4<f32>(1.0), wy), 1.0e-4);
    let norm_z = max(dot(vec4<f32>(1.0), wz), 1.0e-4);
    return vec3<f32>(
        0.95047 * dot(rad, wx) / norm_x,
        1.00000 * dot(rad, wy) / norm_y,
        1.08883 * dot(rad, wz) / norm_z
    );
}

fn oa_sample_webgl2_atlas_rec2020(uv: vec2<f32>, submode_id: u32) -> vec3<f32> {
    let tile_id = u32(max(round(u_params.harding_and_atlas_params.z), 0.0));
    let side_log2 = min(u32(max(round(u_params.harding_and_atlas_params.w), 0.0)), 8u);
    let side = f32(1u << side_log2);
    let tile_span = 1.0 / max(side, 1.0);
    let sub_span = tile_span * 0.5;
    let atlas_texels = max(vec2<f32>(textureDimensions(u_current_tex, 0)), vec2<f32>(2.0));
    let subquad_texels = atlas_texels * sub_span;
    let gutter = vec2<f32>(0.5) / max(subquad_texels, vec2<f32>(2.0));
    let local_uv = clamp(fract(uv), gutter, vec2<f32>(1.0) - gutter);
    let uv_clamped = local_uv * sub_span;
    let base_uv = oa_morton_tile_origin_uv(tile_id, side_log2);

    let q0 = textureSampleLevel(u_current_tex, u_sampler, base_uv + uv_clamped, 0.0);
    let q1 = textureSampleLevel(u_current_tex, u_sampler, base_uv + vec2<f32>(sub_span, 0.0) + uv_clamped, 0.0);
    let q2 = textureSampleLevel(u_current_tex, u_sampler, base_uv + vec2<f32>(0.0, sub_span) + uv_clamped, 0.0);
    let q3 = textureSampleLevel(u_current_tex, u_sampler, base_uv + vec2<f32>(sub_span, sub_span) + uv_clamped, 0.0);

    let c012 = fma(q0.xyz, vec3<f32>(16.0), vec3<f32>(-8.0));
    let roughness = clamp(q0.w, 0.04, 1.0);
    let normal = oa_oct_decode_normal(fma(q1.xy, vec2<f32>(2.0), vec2<f32>(-1.0)));
    let ao = clamp(q3.x, 0.0, 1.0);
    let dolp = clamp(q3.z, 0.0, 1.0);
    let conf = clamp(q3.w, 0.0, 1.0);
    let nir_850 = clamp(q1.z, 0.0, 1.0);
    let lwir_emis = clamp(q2.z, 0.0, 1.0);

    let wl = vec4<f32>(650.0, 555.0, 485.0, 425.0);
    let refl4 = oa_jakob_hanika_reflectance4(c012, wl);
    let light_dir = oa_safe_normalize3(vec3<f32>(0.4, 0.8, 0.3), vec3<f32>(0.0, 1.0, 0.0));
    let ndotl = max(dot(normal, light_dir), 0.08);
    let xyz = oa_integrate_cie1931_xyz(refl4 * ndotl * ao * (1.0 + 0.12 * dolp), wl);
    let shaded_2020 = oa_cie_xyz_to_rec2020(xyz) * mix(0.35, 1.0, conf);

    let diag_rgb = vec3<f32>(
        fma(normal.x, 0.5, 0.5),
        fma(normal.y, 0.5, 0.5),
        mix(roughness, 0.5 * (nir_850 + lwir_emis), 0.35)
    ) * ao;
    let diag_2020 = oa_cie_xyz_to_rec2020(oa_linear_srgb_to_cie_xyz(diag_rgb));
    return select(shaded_2020, diag_2020, submode_id == 1u);
}

fn oa_cie_xyz_to_linear_srgb(xyz: vec3<f32>) -> vec3<f32> {
    let c = max(xyz, vec3<f32>(0.0));
    return max(
        vec3<f32>(
            dot(c, vec3<f32>(3.2404542, -1.5371385, -0.4985314)),
            dot(c, vec3<f32>(-0.9692660, 1.8760108, 0.0415560)),
            dot(c, vec3<f32>(0.0556434, -0.2040259, 1.0572252))
        ),
        vec3<f32>(0.0)
    );
}

fn oa_input_to_linear_srgb(raw_rgb: vec3<f32>, flags: u32) -> vec3<f32> {
    let is_xyz = (flags & OA_FLAG_INPUT_IS_CIE_XYZ) != 0u;
    let is_2020 = (flags & OA_FLAG_INPUT_IS_REC2020) != 0u;
    let from_xyz = oa_cie_xyz_to_linear_srgb(raw_rgb);
    let from_2020 = oa_rec2020_to_linear_srgb(raw_rgb);
    let direct_srgb = max(raw_rgb, vec3<f32>(0.0));
    let non_xyz = select(direct_srgb, from_2020, is_2020);
    return select(non_xyz, from_xyz, is_xyz);
}

fn oa_ironbow_ramp(t_in: f32) -> vec3<f32> {
    let t = clamp(t_in, 0.0, 1.0) * 4.0;
    let c0 = vec3<f32>(0.020, 0.010, 0.085);
    let c1 = vec3<f32>(0.320, 0.045, 0.360);
    let c2 = vec3<f32>(0.720, 0.140, 0.180);
    let c3 = vec3<f32>(0.950, 0.480, 0.040);
    let c4 = vec3<f32>(1.000, 0.960, 0.780);
    if (t < 1.0) { return mix(c0, c1, t); }
    if (t < 2.0) { return mix(c1, c2, t - 1.0); }
    if (t < 3.0) { return mix(c2, c3, t - 2.0); }
    return mix(c3, c4, clamp(t - 3.0, 0.0, 1.0));
}

// Colorblind-safe Okabe-Ito 8-stop palette matching observer_lenses.rs::okabe_ito_ramp.
fn oa_okabe_ito_ramp(t_in: f32) -> vec3<f32> {
    let t = clamp(t_in, 0.0, 1.0) * 7.0;
    let c0 = vec3<f32>(0.015, 0.015, 0.025);
    let c1 = vec3<f32>(0.000, 0.165, 0.445);
    let c2 = vec3<f32>(0.095, 0.480, 0.780);
    let c3 = vec3<f32>(0.000, 0.340, 0.175);
    let c4 = vec3<f32>(0.620, 0.215, 0.410);
    let c5 = vec3<f32>(0.680, 0.115, 0.000);
    let c6 = vec3<f32>(0.780, 0.345, 0.000);
    let c7 = vec3<f32>(0.880, 0.780, 0.065);
    if (t < 1.0) { return mix(c0, c1, t); }
    if (t < 2.0) { return mix(c1, c2, t - 1.0); }
    if (t < 3.0) { return mix(c2, c3, t - 2.0); }
    if (t < 4.0) { return mix(c3, c4, t - 3.0); }
    if (t < 5.0) { return mix(c4, c5, t - 4.0); }
    if (t < 6.0) { return mix(c5, c6, t - 5.0); }
    return mix(c6, c7, clamp(t - 6.0, 0.0, 1.0));
}

fn oa_apply_observer_lens_and_lut_rec2020(uv: vec2<f32>, raw_rgb: vec3<f32>, flags: u32) -> vec3<f32> {
    let aux = textureSampleLevel(u_aux_emf_tex, u_sampler, uv, 0.0);
    let mode = u_observer_lens.mode;
    let exp_s = select(1.0, max(u_observer_lens.exposure_scale, 1.0e-4), u_observer_lens.exposure_scale > 0.0);
    var rgb_srgb = oa_input_to_linear_srgb(raw_rgb, flags);
    var use_srgb_lens = false;

    if (mode == 1u) {
        // Pollinator / Avian UV (300-400 nm)
        let uv_band = max(aux.r, 0.0) * max(u_observer_lens.uv_sensitivity_gain, 0.1);
        rgb_srgb = vec3<f32>(
            uv_band * 1.15,
            0.45 * rgb_srgb.g + 0.15 * rgb_srgb.b,
            0.55 * rgb_srgb.b + 0.65 * uv_band
        ) * exp_s;
        use_srgb_lens = true;
    } else if (mode == 2u) {
        // Thermal LWIR (8-14 um) radiometric ironbow scaled by temp_min_k..temp_max_k.
        let t_min = max(u_observer_lens.temp_min_k, 1.0);
        let t_span = max(u_observer_lens.temp_max_k - t_min, 1.0e-3);
        let t_k = mix(270.0, 350.0, clamp(aux.g, 0.0, 1.0));
        let t_norm = clamp((t_k - t_min) / t_span, 0.0, 1.0);
        rgb_srgb = oa_ironbow_ramp(t_norm) * exp_s;
        use_srgb_lens = true;
    } else if (mode == 3u) {
        // Stokes Polarization (DoLP + AoLP)
        let dolp = clamp(aux.b * max(u_observer_lens.stokes_display_params.x, 1.0), 0.0, 1.5);
        let aolp = (aux.a * 2.0 - 1.0) * OA_PI * 0.5;
        let cw = clamp(u_observer_lens.stokes_display_params.y, 0.0, 1.0);
        let hue = vec3<f32>(0.5 + 0.5 * cos(2.0 * aolp), 0.5 + 0.5 * sin(2.0 * aolp), 0.5 - 0.5 * cos(2.0 * aolp));
        rgb_srgb = dolp * mix(vec3<f32>(1.0), hue, cw) * exp_s;
        use_srgb_lens = true;
    } else if (mode == 4u) {
        // Geomagnetic Inclination computed from 3D dipole vector B = (Bx, By, Bz).
        let luma = dot(rgb_srgb, vec3<f32>(0.2126, 0.7152, 0.0722));
        let b_vec = u_observer_lens.geomagnetic_field_ut.xyz;
        let b_horiz = max(length(vec2<f32>(b_vec.x, b_vec.z)), 1.0e-5);
        let dip_from_vec = atan2(b_vec.y, b_horiz);
        let dip_rad = select(u_observer_lens.geomagnetic_field_ut.w, dip_from_vec, length(b_vec) > 1.0e-4);
        let incl_t = clamp(0.5 + 0.5 * sin(dip_rad + uv.y * 2.4 - uv.x * 1.2 + aux.a), 0.0, 1.0);
        rgb_srgb = mix(vec3<f32>(luma * 0.45), oa_okabe_ito_ramp(incl_t), 0.72) * exp_s;
        use_srgb_lens = true;
    } else if (mode == 5u) {
        // Assistive Cross-Spectrum Lens (CVD-safe Okabe-Ito)
        let band_t = clamp(max(aux.a, dot(rgb_srgb, vec3<f32>(0.2126, 0.7152, 0.0722))), 0.0, 1.0);
        rgb_srgb = oa_okabe_ito_ramp(band_t) * exp_s;
        use_srgb_lens = true;
    }

    var rec2020 = select(
        oa_input_to_rec2020(raw_rgb, flags),
        oa_cie_xyz_to_rec2020(oa_linear_srgb_to_cie_xyz(rgb_srgb)),
        use_srgb_lens
    );

    // Optional 32^3 3D LUT color grading (single-pass owner; strength in stokes_display_params.w).
    let lut_w = clamp(u_observer_lens.stokes_display_params.w, 0.0, 1.0);
    if (lut_w > 1.0e-4) {
        let shaped = max(rec2020, vec3<f32>(0.0)) / (max(rec2020, vec3<f32>(0.0)) + vec3<f32>(1.0));
        let uvw = clamp(shaped * (31.0 / 32.0) + vec3<f32>(0.5 / 32.0), vec3<f32>(0.5 / 32.0), vec3<f32>(31.5 / 32.0));
        let graded_s = clamp(textureSampleLevel(u_lut_3d, u_sampler, uvw, 0.0).rgb, vec3<f32>(0.0), vec3<f32>(0.9995));
        let graded_hdr = graded_s / max(vec3<f32>(1.0) - graded_s, vec3<f32>(5.0e-4));
        rec2020 = mix(rec2020, graded_hdr, lut_w);
    }
    return rec2020;
}

fn evaluate_output_adaptation(uv_in: vec2<f32>, pixel_xy: vec2<f32>, aa_uv_fw: f32) -> vec4<f32> {
    let uv = clamp(uv_in, vec2<f32>(0.0), vec2<f32>(1.0));
    let mode_id = u32(u_params.mode_flags.x);
    let submode_id = u32(u_params.mode_flags.y);
    let tonemap_id = u32(u_params.mode_flags.z);
    let flags = u32(u_params.mode_flags.w);

    let hw_profile = oa_resolve_hw_profile(flags);
    let transfer_mode = oa_resolve_transfer_mode(mode_id, submode_id, flags);
    // Prevent double exposure multiplication when ObserverLens modes 1..=5 already apply exposure_scale.
    let exposure_scale = select(u_params.exposure_dither_nits_frame.x, 1.0, u_observer_lens.mode != 0u);
    let dither_strength = u_params.exposure_dither_nits_frame.y;
    let ref_white_nits = u_params.exposure_dither_nits_frame.z;
    let frame_index = u_params.exposure_dither_nits_frame.w;
    let wb_gains = u_params.white_balance_and_peak.xyz;
    let peak_nits = u_params.white_balance_and_peak.w;

    var graded_2020 = vec3<f32>(0.0);
    var out_alpha = 1.0;

    if (mode_id == OA_MODE_OUT01_REC2020_HDR || mode_id == OA_MODE_OUT07_MULTI_FRUSTUM) {
        let src = textureSampleLevel(u_current_tex, u_sampler, uv, 0.0);
        let rec2020_in = oa_apply_observer_lens_and_lut_rec2020(uv, src.rgb, flags);
        graded_2020 = oa_grade_and_tonemap_rec2020(rec2020_in, exposure_scale, wb_gains, tonemap_id);
        out_alpha = src.a;
    } else if (mode_id == OA_MODE_OUT02_FULLDOME_FISHEYE) {
        let dome = oa_fulldome_sample_uv(uv, submode_id, aa_uv_fw);
        let s_uv = dome.xy;
        let inside_dome = dome.z;
        var raw_dome = textureSampleLevel(u_current_tex, u_sampler, s_uv, 0.0).rgb;
        if (hw_profile >= 4u) {
            let eps = max(aa_uv_fw * 0.35, 1.0e-4);
            let s0 = textureSampleLevel(u_current_tex, u_sampler, clamp(s_uv + vec2<f32>(eps, 0.25 * eps), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).rgb;
            let s1 = textureSampleLevel(u_current_tex, u_sampler, clamp(s_uv + vec2<f32>(-eps, -0.25 * eps), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).rgb;
            let s2 = textureSampleLevel(u_current_tex, u_sampler, clamp(s_uv + vec2<f32>(-0.25 * eps, eps), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).rgb;
            let s3 = textureSampleLevel(u_current_tex, u_sampler, clamp(s_uv + vec2<f32>(0.25 * eps, -eps), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).rgb;
            raw_dome = (s0 + s1 + s2 + s3) * 0.25;
        }
        let rec2020_in = oa_apply_observer_lens_and_lut_rec2020(s_uv, raw_dome, flags) * inside_dome;
        graded_2020 = oa_grade_and_tonemap_rec2020(rec2020_in, exposure_scale, wb_gains, tonemap_id) * inside_dome;
        out_alpha = inside_dome;
    } else if (mode_id == OA_MODE_OUT03_PLENOPTIC_QUILT) {
        let quilt_raw = oa_plenoptic_quilt_sample(uv, submode_id);
        let rec2020_in = oa_apply_observer_lens_and_lut_rec2020(uv, quilt_raw, flags);
        graded_2020 = oa_grade_and_tonemap_rec2020(rec2020_in, exposure_scale, wb_gains, tonemap_id);
    } else if (mode_id == OA_MODE_OUT04_FOVEATED_XR) {
        let fovea_2020 = oa_foveated_xr_sample(uv, submode_id, hw_profile, flags);
        let rec2020_in = oa_apply_observer_lens_and_lut_rec2020(uv, fovea_2020, OA_FLAG_INPUT_IS_REC2020);
        graded_2020 = oa_grade_and_tonemap_rec2020(rec2020_in, exposure_scale, wb_gains, tonemap_id);
    } else if (mode_id == OA_MODE_OUT05_HARDING_TEMPORAL) {
        let curr_raw = textureSampleLevel(u_current_tex, u_sampler, uv, 0.0).rgb;
        let prev_raw = textureSampleLevel(u_prev_tex, u_sampler, uv, 0.0).rgb;
        let curr_2020 = oa_apply_observer_lens_and_lut_rec2020(uv, curr_raw, flags);
        let curr_disp_2020 = oa_grade_and_tonemap_rec2020(curr_2020, exposure_scale, wb_gains, tonemap_id);
        let prev_disp_2020 = oa_decode_prev_to_rec2020(
            prev_raw,
            flags,
            transfer_mode,
            ref_white_nits,
            peak_nits
        );
        graded_2020 = oa_harding_regulate_rec2020(
            curr_disp_2020,
            prev_disp_2020,
            u_params.harding_and_atlas_params.x,
            u_params.harding_and_atlas_params.y,
            submode_id == 0u
        );
    } else {
        // OA_MODE_OUT06_WEBGL2_ATLAS (5u)
        let atlas_2020 = oa_sample_webgl2_atlas_rec2020(uv, submode_id);
        let rec2020_in = oa_apply_observer_lens_and_lut_rec2020(uv, atlas_2020, OA_FLAG_INPUT_IS_REC2020);
        graded_2020 = oa_grade_and_tonemap_rec2020(rec2020_in, exposure_scale, wb_gains, tonemap_id);
    }

    let final_rgb = oa_encode_display(
        graded_2020,
        flags,
        transfer_mode,
        ref_white_nits,
        peak_nits,
        dither_strength,
        frame_index,
        pixel_xy
    );
    return vec4<f32>(final_rgb, out_alpha);
}

@vertex
fn vs_output_adaptation(@builtin(vertex_index) vid: u32) -> OutputVsOut {
    let x = f32((vid << 1u) & 2u);
    let y = f32(vid & 2u);
    var vs_out: OutputVsOut;
    vs_out.clip_pos = vec4<f32>(fma(x, 2.0, -1.0), fma(-y, 2.0, 1.0), 0.0, 1.0);
    vs_out.uv = vec2<f32>(x, y);
    return vs_out;
}

@fragment
fn fs_output_adaptation(in_vs: OutputVsOut) -> @location(0) vec4<f32> {
    let fw = fwidth(in_vs.uv);
    let aa_uv_fw = max(max(fw.x, fw.y), 1.0e-5);
    return evaluate_output_adaptation(in_vs.uv, in_vs.clip_pos.xy, aa_uv_fw);
}

@compute @workgroup_size(8, 8, 1)
fn cs_output_adaptation_pass(@builtin(global_invocation_id) gid: vec3<u32>) {
    let width = max(u32(max(round(u_params.viewport_px_inv.x), 1.0)), 1u);
    let height = max(u32(max(round(u_params.viewport_px_inv.y), 1.0)), 1u);
    if (gid.x >= width || gid.y >= height) {
        return;
    }
    let inv_w = 1.0 / f32(width);
    let inv_h = 1.0 / f32(height);
    let pixel_xy = vec2<f32>(f32(gid.x), f32(gid.y)) + vec2<f32>(0.5);
    let uv = pixel_xy * vec2<f32>(inv_w, inv_h);
    let aa_uv_fw = max(max(inv_w, inv_h), 1.0e-5);
    let idx = gid.y * width + gid.x;
    cs_output_pixels[idx] = evaluate_output_adaptation(uv, pixel_xy, aa_uv_fw);
}
