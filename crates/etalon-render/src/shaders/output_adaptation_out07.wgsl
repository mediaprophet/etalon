// Etalon Output Adaptation `OUT-07MultiFrustumDisplay` (`WP-SOTA-21`)
// Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.
// Strictly 4/14 WebGL2 TUs (`u_current_tex`, `u_prev_tex`, `u_lut_3d`, `u_warp_map`) + 2 UBOs (288 B << 16 KiB).

const OA_MODE_OUT07_MULTI_FRUSTUM: u32 = 6u;
const OA_FLAG_INPUT_IS_CIE_XYZ: u32 = 1u;
const OA_FLAG_SURFACE_IS_SRGB_HW: u32 = 2u;
const OA_FLAG_ENABLE_DITHER: u32 = 4u;
const OA_FLAG_INPUT_IS_REC2020: u32 = 8u;

const OA_TONEMAP_AGX: u32 = 0u;
const OA_TONEMAP_ACES_FILMIC: u32 = 1u;
const OA_TONEMAP_PBR_NEUTRAL: u32 = 2u;
const OA_TONEMAP_BYPASS: u32 = 3u;

const OUT07_FLAG_BYPASS_WARP_AND_BLEND: u32 = 1u;
const OUT07_FLAG_USE_WARP_MAP: u32 = 2u;
const OUT07_FLAG_USE_LUT_3D: u32 = 4u;
const OUT07_FLAG_APPLY_OVERSCAN_CROP: u32 = 8u;
const OUT07_FLAG_HAS_BEZEL_MASK: u32 = 16u;
const OUT07_FLAG_ENABLE_HARDING_POST: u32 = 32u;

const OUT07_OETF_SRGB: u32 = 0u;
const OUT07_OETF_DCI_P3: u32 = 1u;
const OUT07_OETF_ST2084_PQ: u32 = 2u;
const OUT07_OETF_HLG_BT2100: u32 = 3u;

// Frozen 128-byte (8 x vec4) OutputAdaptationUniforms shared with OUT-01..OUT-06.
struct OutputAdaptationUniforms {
    mode_flags: vec4<u32>,
    viewport_px_inv: vec4<f32>,
    exposure_dither_nits_frame: vec4<f32>,
    white_balance_and_peak: vec4<f32>,
    fisheye_quilt_params: vec4<f32>,
    quilt_slm_fovea_params: vec4<f32>,
    fovea_chromatic_params: vec4<f32>,
    harding_and_atlas_params: vec4<f32>,
};

// Frozen 160-byte (10 x vec4) 16-byte-aligned MultiFrustumUniforms (`WP-SOTA-21` §2).
struct MultiFrustumUniforms {
    display_and_flags: vec4<u32>,       // [display_index, rig_display_count, out07_flags, display_oetf (0..3)]
    frustum_tangents: vec4<f32>,        // [left_tan, right_tan, bottom_tan, top_tan]
    near_far_bezel_overscan: vec4<f32>, // [near_m, far_m, overscan_guard_frac, bezel_feather_px]
    overscan_uv_rect: vec4<f32>,        // [uv_min_x, uv_min_y, uv_max_x, uv_max_y]
    bezel_uv_rect: vec4<f32>,           // [active_min_x, active_min_y, active_max_x, active_max_y]
    edge_blend_and_lift: vec4<f32>,     // [soft_edge_blend_gamma, black_level_lift, lut_size_f32, lut_strength]
    rig_exposure_and_sync: vec4<f32>,   // [rig_exposure_scale, rig_wb_r, rig_wb_g, rig_wb_b]
    projection_col0: vec4<f32>,
    projection_col1: vec4<f32>,
    projection_col2_row3: vec4<f32>,
};

@group(0) @binding(0) var u_sampler: sampler;
@group(0) @binding(1) var u_current_tex: texture_2d<f32>;
@group(0) @binding(2) var u_prev_tex: texture_2d<f32>;
@group(0) @binding(3) var<uniform> u_params: OutputAdaptationUniforms;
@group(0) @binding(4) var<storage, read_write> cs_output_pixels: array<vec4<f32>>;
@group(0) @binding(5) var<uniform> u_multi_frustum: MultiFrustumUniforms;
@group(0) @binding(6) var u_lut_3d: texture_3d<f32>;
@group(0) @binding(7) var u_warp_map: texture_2d<f32>;

struct Out07VsOut { @builtin(position) clip_pos: vec4<f32>, @location(0) uv: vec2<f32> };

fn out07_safe_pow_v3(base: vec3<f32>, exponent: vec3<f32>) -> vec3<f32> {
    let pos = max(base, vec3<f32>(0.0));
    return select(vec3<f32>(0.0), pow(max(pos, vec3<f32>(1.0e-12)), exponent), pos > vec3<f32>(0.0));
}
fn out07_safe_pow_f32(base: f32, exponent: f32) -> f32 {
    let pos = max(base, 0.0);
    return select(0.0, pow(max(pos, 1.0e-12), exponent), pos > 0.0);
}

fn out07_linear_srgb_to_cie_xyz(rgb: vec3<f32>) -> vec3<f32> {
    let c = max(rgb, vec3<f32>(0.0));
    return vec3<f32>(
        dot(c, vec3<f32>(0.4124564, 0.3575761, 0.1804375)),
        dot(c, vec3<f32>(0.2126729, 0.7151522, 0.0721750)),
        dot(c, vec3<f32>(0.0193339, 0.1191920, 0.9503041))
    );
}

fn out07_cie_xyz_to_rec2020(xyz: vec3<f32>) -> vec3<f32> {
    let c = max(xyz, vec3<f32>(0.0));
    return max(vec3<f32>(
        dot(c, vec3<f32>(1.7166512, -0.3556708, -0.2533663)),
        dot(c, vec3<f32>(-0.6666844, 1.6164812, 0.0157685)),
        dot(c, vec3<f32>(0.0176399, -0.0427706, 0.9421031))
    ), vec3<f32>(0.0));
}

fn out07_rec2020_to_linear_srgb(rec2020: vec3<f32>) -> vec3<f32> {
    let c = max(rec2020, vec3<f32>(0.0));
    return max(vec3<f32>(
        dot(c, vec3<f32>(1.6604910, -0.5876411, -0.0728499)),
        dot(c, vec3<f32>(-0.1245505, 1.1328999, -0.0083494)),
        dot(c, vec3<f32>(-0.0181508, -0.1005789, 1.1187297))
    ), vec3<f32>(0.0));
}

fn out07_rec2020_to_linear_dci_p3(rec2020: vec3<f32>) -> vec3<f32> {
    let c = max(rec2020, vec3<f32>(0.0));
    return max(vec3<f32>(
        dot(c, vec3<f32>(1.34357825, -0.28217967, -0.06139858)),
        dot(c, vec3<f32>(-0.06529745, 1.07578792, -0.01049046)),
        dot(c, vec3<f32>(0.00282179, -0.01959849, 1.01677671))
    ), vec3<f32>(0.0));
}

fn out07_srgb_to_linear(c_in: vec3<f32>) -> vec3<f32> {
    let c = clamp(c_in, vec3<f32>(0.0), vec3<f32>(1.0));
    let lo = c * (1.0 / 12.92);
    let hi = out07_safe_pow_v3((c + vec3<f32>(0.055)) * (1.0 / 1.055), vec3<f32>(2.4));
    return select(hi, lo, c <= vec3<f32>(0.04045));
}

fn out07_linear_to_srgb(linear: vec3<f32>) -> vec3<f32> {
    let c = max(linear, vec3<f32>(0.0));
    let lo = c * 12.92;
    let hi = fma(out07_safe_pow_v3(c, vec3<f32>(1.0 / 2.4)), vec3<f32>(1.055), vec3<f32>(-0.055));
    return clamp(select(hi, lo, c <= vec3<f32>(0.0031308)), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn out07_linear_to_pq_st2084(l_norm_in: vec3<f32>) -> vec3<f32> {
    let l_norm = clamp(l_norm_in, vec3<f32>(0.0), vec3<f32>(1.0));
    let ym1 = out07_safe_pow_v3(l_norm, vec3<f32>(0.1593017578125));
    let num = fma(vec3<f32>(18.8515625), ym1, vec3<f32>(0.8359375));
    let den = fma(vec3<f32>(18.6875), ym1, vec3<f32>(1.0));
    let pq = out07_safe_pow_v3(num / max(den, vec3<f32>(1.0e-7)), vec3<f32>(78.84375));
    return select(vec3<f32>(0.0), clamp(pq, vec3<f32>(0.0), vec3<f32>(1.0)), l_norm > vec3<f32>(0.0));
}

fn out07_pq_st2084_to_linear(pq_in: vec3<f32>) -> vec3<f32> {
    let p = out07_safe_pow_v3(clamp(pq_in, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(1.0 / 78.84375));
    let num = max(p - vec3<f32>(0.8359375), vec3<f32>(0.0));
    let den = max(vec3<f32>(18.8515625) - vec3<f32>(18.6875) * p, vec3<f32>(1.0e-7));
    let lin = out07_safe_pow_v3(num / den, vec3<f32>(1.0 / 0.1593017578125));
    return select(vec3<f32>(0.0), clamp(lin, vec3<f32>(0.0), vec3<f32>(1.0)), num > vec3<f32>(0.0));
}

fn out07_linear_to_hlg_bt2100(e_in: vec3<f32>) -> vec3<f32> {
    let e = clamp(e_in, vec3<f32>(0.0), vec3<f32>(1.0));
    let lo = sqrt(3.0 * e);
    let hi = fma(vec3<f32>(0.17883277), log(max(fma(vec3<f32>(12.0), e, vec3<f32>(-0.28466892)), vec3<f32>(1.0e-6))), vec3<f32>(0.55991073));
    return clamp(select(hi, lo, e <= vec3<f32>(1.0 / 12.0)), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn out07_hlg_bt2100_to_linear(ep_in: vec3<f32>) -> vec3<f32> {
    let ep = clamp(ep_in, vec3<f32>(0.0), vec3<f32>(1.0));
    let lo = (ep * ep) * (1.0 / 3.0);
    let hi = (exp((ep - vec3<f32>(0.55991073)) * (1.0 / 0.17883277)) + vec3<f32>(0.28466892)) * (1.0 / 12.0);
    return clamp(select(hi, lo, ep <= vec3<f32>(0.5)), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn out07_tonemap_pbr_neutral(c_in: vec3<f32>) -> vec3<f32> {
    let c0 = max(c_in, vec3<f32>(0.0));
    let min_ch = min(c0.r, min(c0.g, c0.b));
    let offset = select(0.04, fma(-6.25 * min_ch, min_ch, min_ch), min_ch < 0.08);
    let color = max(c0 - vec3<f32>(offset), vec3<f32>(0.0));
    let peak = max(color.r, max(color.g, color.b));
    let safe_peak = max(peak, 0.76001);
    let new_peak = 1.0 - 0.0576 / (safe_peak - 0.52);
    let gray_mix = 1.0 - 1.0 / fma(0.15, safe_peak - new_peak, 1.0);
    return select(mix(color * (new_peak / safe_peak), vec3<f32>(new_peak), gray_mix), color, peak < 0.76);
}

fn out07_tonemap_agx(c_in: vec3<f32>) -> vec3<f32> {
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
        fma(vec3<f32>(15.5), x4 * x2, fma(vec3<f32>(-40.14), x4 * ev, fma(vec3<f32>(31.96), x4,
            fma(vec3<f32>(-6.868), x2 * ev, fma(vec3<f32>(0.4298), x2, fma(vec3<f32>(0.1191), ev, vec3<f32>(-0.00232))))))),
        vec3<f32>(0.0), vec3<f32>(1.0)
    );
    return out07_srgb_to_linear(vec3<f32>(
        dot(curved, vec3<f32>(1.19687901, -0.09802088, -0.09902974)),
        dot(curved, vec3<f32>(-0.05289685, 1.15190313, -0.09896118)),
        dot(curved, vec3<f32>(-0.05297164, -0.09804345, 1.15107367))
    ));
}

fn out07_tonemap_aces_filmic(c_in: vec3<f32>) -> vec3<f32> {
    let v = max(c_in, vec3<f32>(0.0));
    let aces_in = vec3<f32>(
        dot(v, vec3<f32>(0.59719, 0.35458, 0.04823)),
        dot(v, vec3<f32>(0.07600, 0.90834, 0.01566)),
        dot(v, vec3<f32>(0.02840, 0.13383, 0.83777))
    );
    let a = aces_in * (aces_in + vec3<f32>(0.0245786)) - vec3<f32>(0.000090537);
    let b = aces_in * fma(aces_in, vec3<f32>(0.983729), vec3<f32>(0.4329510)) + vec3<f32>(0.238081);
    let rrt = a / max(b, vec3<f32>(1.0e-6));
    return clamp(vec3<f32>(
        dot(rrt, vec3<f32>(1.60475, -0.53108, -0.07367)),
        dot(rrt, vec3<f32>(-0.10208, 1.10813, -0.00605)),
        dot(rrt, vec3<f32>(-0.00327, -0.07276, 1.07602))
    ), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn out07_input_to_rec2020(raw_rgb: vec3<f32>, flags: u32) -> vec3<f32> {
    if ((flags & OA_FLAG_INPUT_IS_CIE_XYZ) != 0u) { return out07_cie_xyz_to_rec2020(raw_rgb); }
    if ((flags & OA_FLAG_INPUT_IS_REC2020) != 0u) { return max(raw_rgb, vec3<f32>(0.0)); }
    return out07_cie_xyz_to_rec2020(out07_linear_srgb_to_cie_xyz(raw_rgb));
}

fn out07_grade_and_tonemap(rec2020_in: vec3<f32>, exposure: f32, wb: vec3<f32>, tonemap_id: u32) -> vec3<f32> {
    let graded = max(rec2020_in, vec3<f32>(0.0)) * max(exposure, 0.0) * max(wb, vec3<f32>(0.0));
    if (tonemap_id == OA_TONEMAP_ACES_FILMIC) { return out07_tonemap_aces_filmic(graded); }
    if (tonemap_id == OA_TONEMAP_PBR_NEUTRAL) { return out07_tonemap_pbr_neutral(graded); }
    if (tonemap_id == OA_TONEMAP_BYPASS) { return graded; }
    return out07_tonemap_agx(graded);
}

fn out07_ign_noise(pixel_xy: vec2<f32>, phase_u: u32) -> f32 {
    let phase_f = f32(phase_u & 63u);
    let p = pixel_xy + vec2<f32>(5.588238 * fract(phase_f * 0.015625) * 64.0);
    return fract(52.9829189 * fract(dot(p, vec2<f32>(0.06711056, 0.00583715))));
}

fn out07_ign_triangular_dither(pixel_xy: vec2<f32>, frame_index: f32, strength: f32) -> vec3<f32> {
    let f_idx = u32(max(floor(max(frame_index, 0.0)), 0.0));
    let n0 = out07_ign_noise(pixel_xy, f_idx);
    let n1 = out07_ign_noise(pixel_xy + vec2<f32>(17.0, 31.0), f_idx + 17u);
    let tri = (n0 + n1 - 1.0) * (max(strength, 0.0) / 255.0);
    return vec3<f32>(tri, -tri * 0.85, tri * 0.92);
}

fn out07_harding_regulate_rec2020(curr_2020: vec3<f32>, prev_2020: vec3<f32>, dt_sec: f32, max_flash_hz: f32) -> vec3<f32> {
    let luma_w = vec3<f32>(0.2627002, 0.6779981, 0.0593017);
    let y_curr = max(dot(max(curr_2020, vec3<f32>(0.0)), luma_w), 0.0);
    let y_prev = max(dot(max(prev_2020, vec3<f32>(0.0)), luma_w), 0.0);
    let y_rel_c = out07_safe_pow_f32(y_curr / (1.0 + y_curr), 1.0 / 2.2);
    let y_rel_p = out07_safe_pow_f32(y_prev / (1.0 + y_prev), 1.0 / 2.2);
    let safe_hz = clamp(max_flash_hz, 0.5, 2.90);
    let safe_dt = max(dt_sec, 1.0e-4);
    let max_step = clamp(0.19 * safe_hz * safe_dt, 0.008, 0.085);
    let y_rel_clamped = clamp(y_rel_c, max(y_rel_p - max_step, 0.0), min(y_rel_p + max_step, 0.995));
    let p = out07_safe_pow_f32(y_rel_clamped, 2.2);
    let y_lin_target = select(y_curr, p / max(1.0 - p, 1.0e-4), abs(y_rel_c - y_rel_p) > max_step);
    let y_lin_clamped = clamp(y_lin_target, max(y_prev - max_step, 0.0), y_prev + max_step);
    let needs_luma = (abs(y_rel_c - y_rel_p) > max_step) || (abs(y_curr - y_prev) > max_step);
    let luma_reg = select(curr_2020, curr_2020 * clamp(y_lin_clamped / max(y_curr, 1.0e-5), 0.0, 32.0), needs_luma);
    // ITU-R BT.1702 saturated-red flash gate: R/(R+G+B) >= 0.80 and |d(R-G)| > max_red_step.
    let sum_c = max(luma_reg.x + luma_reg.y + luma_reg.z, 1.0e-4);
    let sum_p = max(prev_2020.x + prev_2020.y + prev_2020.z, 1.0e-4);
    let is_sat_red = ((luma_reg.x / sum_c) >= 0.80) || ((prev_2020.x / sum_p) >= 0.80);
    let rg_diff = abs((luma_reg.x - luma_reg.y) - (prev_2020.x - prev_2020.y));
    let max_red_step = clamp(0.38 * safe_hz * safe_dt, 0.015, 0.175);
    let red_reg = mix(prev_2020, luma_reg, clamp(max_red_step / max(rg_diff, 1.0e-5), 0.0, 1.0));
    return select(luma_reg, red_reg, is_sat_red && (rg_diff > max_red_step));
}

fn out07_decode_prev_to_rec2020(prev_raw: vec3<f32>, oetf_mode: u32, oa_flags: u32, ref_white_nits: f32, peak_nits: f32) -> vec3<f32> {
    let safe_ref = max(ref_white_nits, 1.0);
    let safe_peak = max(peak_nits, 100.0);
    if (oetf_mode == OUT07_OETF_ST2084_PQ) { return out07_pq_st2084_to_linear(prev_raw) * (10000.0 / safe_ref); }
    if (oetf_mode == OUT07_OETF_HLG_BT2100) { return out07_hlg_bt2100_to_linear(prev_raw) * (safe_peak / safe_ref); }
    let lin = select(out07_srgb_to_linear(prev_raw), max(prev_raw, vec3<f32>(0.0)), (oa_flags & OA_FLAG_SURFACE_IS_SRGB_HW) != 0u);
    if (oetf_mode == OUT07_OETF_DCI_P3) {
        return max(vec3<f32>(
            dot(lin, vec3<f32>(0.75383303, 0.19859737, 0.04756960)),
            dot(lin, vec3<f32>(0.04574385, 0.94177722, 0.01247893)),
            dot(lin, vec3<f32>(-0.00121034, 0.01760172, 0.98360862))
        ), vec3<f32>(0.0));
    }
    return out07_cie_xyz_to_rec2020(out07_linear_srgb_to_cie_xyz(lin));
}

fn out07_encode_display(
    rec2020_in: vec3<f32>, oetf_mode: u32, oa_flags: u32,
    ref_white_nits: f32, peak_nits: f32, dither_strength: f32, frame_index: f32, pixel_xy: vec2<f32>
) -> vec3<f32> {
    let safe_ref = max(ref_white_nits, 1.0);
    let safe_peak = max(peak_nits, 100.0);
    var encoded = vec3<f32>(0.0);
    if (oetf_mode == OUT07_OETF_ST2084_PQ) {
        encoded = out07_linear_to_pq_st2084(max(rec2020_in, vec3<f32>(0.0)) * (safe_ref / 10000.0));
    } else if (oetf_mode == OUT07_OETF_HLG_BT2100) {
        encoded = out07_linear_to_hlg_bt2100(max(rec2020_in, vec3<f32>(0.0)) * (safe_ref / safe_peak));
    } else if (oetf_mode == OUT07_OETF_DCI_P3) {
        let p3_lin = out07_rec2020_to_linear_dci_p3(rec2020_in);
        encoded = select(out07_linear_to_srgb(p3_lin), clamp(p3_lin, vec3<f32>(0.0), vec3<f32>(1.0)), (oa_flags & OA_FLAG_SURFACE_IS_SRGB_HW) != 0u);
    } else {
        let srgb_lin = out07_rec2020_to_linear_srgb(rec2020_in);
        encoded = select(out07_linear_to_srgb(srgb_lin), clamp(srgb_lin, vec3<f32>(0.0), vec3<f32>(1.0)), (oa_flags & OA_FLAG_SURFACE_IS_SRGB_HW) != 0u);
    }
    if ((oa_flags & OA_FLAG_ENABLE_DITHER) != 0u) {
        return clamp(encoded + out07_ign_triangular_dither(pixel_xy, frame_index, dither_strength), vec3<f32>(0.0), vec3<f32>(1.0));
    }
    return encoded;
}

fn evaluate_out07_multi_frustum(uv_in: vec2<f32>, pixel_xy: vec2<f32>) -> vec4<f32> {
    let uv = clamp(uv_in, vec2<f32>(0.0), vec2<f32>(1.0));
    let tonemap_id = u_params.mode_flags.z;
    let oa_flags = u_params.mode_flags.w;
    let flags07 = u_multi_frustum.display_and_flags.z;
    let oetf_mode = u_multi_frustum.display_and_flags.w;
    let bypass_warp = (flags07 & OUT07_FLAG_BYPASS_WARP_AND_BLEND) != 0u;
    let use_overscan = (flags07 & OUT07_FLAG_APPLY_OVERSCAN_CROP) != 0u;
    let crop_min = u_multi_frustum.overscan_uv_rect.xy;
    let crop_max = u_multi_frustum.overscan_uv_rect.zw;

    var sample_uv = uv;
    var edge_weight = 1.0;
    var black_lift = 0.0;
    var surface_mask = 1.0;

    if (bypass_warp) {
        if (use_overscan) { sample_uv = mix(crop_min, crop_max, uv); }
    } else {
        var base_uv = uv;
        var edge_alpha = 1.0;
        if ((flags07 & OUT07_FLAG_USE_WARP_MAP) != 0u) {
            let warp = textureSampleLevel(u_warp_map, u_sampler, uv, 0.0);
            base_uv = clamp(warp.xy, vec2<f32>(0.0), vec2<f32>(1.0));
            edge_alpha = clamp(warp.z, 0.0, 1.0);
            surface_mask = clamp(warp.w, 0.0, 1.0);
        }
        sample_uv = select(base_uv, mix(crop_min, crop_max, base_uv), use_overscan);
        let gamma = clamp(u_multi_frustum.edge_blend_and_lift.x, 0.5, 4.0);
        edge_weight = out07_safe_pow_f32(edge_alpha, gamma);
        black_lift = clamp(u_multi_frustum.edge_blend_and_lift.y, 0.0, 0.25) * (1.0 - edge_weight);
    }

    if ((flags07 & OUT07_FLAG_HAS_BEZEL_MASK) != 0u) {
        let b = u_multi_frustum.bezel_uv_rect;
        surface_mask = select(0.0, surface_mask, (uv.x >= b.x) && (uv.x <= b.z) && (uv.y >= b.y) && (uv.y <= b.w));
    }

    let src = textureSampleLevel(u_current_tex, u_sampler, sample_uv, 0.0);
    var graded_2020 = out07_grade_and_tonemap(
        out07_input_to_rec2020(src.rgb, oa_flags),
        u_multi_frustum.rig_exposure_and_sync.x, u_multi_frustum.rig_exposure_and_sync.yzw, tonemap_id
    );
    if (!bypass_warp) { graded_2020 = graded_2020 * edge_weight + vec3<f32>(black_lift); }
    graded_2020 = graded_2020 * surface_mask;

    if ((flags07 & OUT07_FLAG_USE_LUT_3D) != 0u) {
        let lut_n = max(u_multi_frustum.edge_blend_and_lift.z, 2.0);
        let lut_strength = clamp(u_multi_frustum.edge_blend_and_lift.w, 0.0, 1.0);
        let lut_uv = (clamp(graded_2020, vec3<f32>(0.0), vec3<f32>(1.0)) * (lut_n - 1.0) + vec3<f32>(0.5)) / lut_n;
        graded_2020 = mix(graded_2020, max(textureSampleLevel(u_lut_3d, u_sampler, lut_uv, 0.0).rgb, vec3<f32>(0.0)), lut_strength);
    }

    // Final linear Rec.2020 stage before display OETF so u_prev_tex matches post-LUT output.
    if ((flags07 & OUT07_FLAG_ENABLE_HARDING_POST) != 0u) {
        let prev_2020 = out07_decode_prev_to_rec2020(
            textureSampleLevel(u_prev_tex, u_sampler, uv, 0.0).rgb,
            oetf_mode, oa_flags, u_params.exposure_dither_nits_frame.z, u_params.white_balance_and_peak.w
        );
        graded_2020 = out07_harding_regulate_rec2020(
            graded_2020, prev_2020, u_params.harding_and_atlas_params.x, u_params.harding_and_atlas_params.y
        );
    }

    let final_rgb = out07_encode_display(
        graded_2020, oetf_mode, oa_flags, u_params.exposure_dither_nits_frame.z, u_params.white_balance_and_peak.w,
        u_params.exposure_dither_nits_frame.y, u_params.exposure_dither_nits_frame.w, pixel_xy
    );
    return vec4<f32>(final_rgb, src.a * surface_mask);
}

@vertex
fn vs_output_adaptation_out07(@builtin(vertex_index) vid: u32) -> Out07VsOut {
    let x = f32((vid << 1u) & 2u);
    let y = f32(vid & 2u);
    var vs_out: Out07VsOut;
    vs_out.clip_pos = vec4<f32>(fma(x, 2.0, -1.0), fma(-y, 2.0, 1.0), 0.0, 1.0);
    vs_out.uv = vec2<f32>(x, y);
    return vs_out;
}

@fragment
fn fs_output_adaptation_out07(in_vs: Out07VsOut) -> @location(0) vec4<f32> {
    return evaluate_out07_multi_frustum(in_vs.uv, in_vs.clip_pos.xy);
}

@compute @workgroup_size(8, 8, 1)
fn cs_output_adaptation_out07(@builtin(global_invocation_id) gid: vec3<u32>) {
    let width = max(u32(max(round(u_params.viewport_px_inv.x), 1.0)), 1u);
    let height = max(u32(max(round(u_params.viewport_px_inv.y), 1.0)), 1u);
    if (gid.x >= width || gid.y >= height) { return; }
    let idx = gid.y * width + gid.x;
    if (idx >= arrayLength(&cs_output_pixels)) { return; }
    let pixel_xy = vec2<f32>(f32(gid.x), f32(gid.y)) + vec2<f32>(0.5);
    let uv = pixel_xy * vec2<f32>(1.0 / f32(width), 1.0 / f32(height));
    cs_output_pixels[idx] = evaluate_out07_multi_frustum(uv, pixel_xy);
}
