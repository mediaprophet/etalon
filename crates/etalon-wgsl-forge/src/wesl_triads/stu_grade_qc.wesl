// Etalon WESL SOTA Three-Stage GPU Kernel Triad (`etalon::triads::stu_grade_qc`)
// WP-R6-03: 100% of STU-15..28 (SVGF/A-Trous Denoiser, 2.5D Relight & Deep EXR,
// Anamorphic Bokeh & Flare Halation, Shutter-Angle Motion Blur, Dense Optical Flow
// & Temporal Deflicker, ACES AP1 IDT + ASC CDL + Tetrahedral 3D LUT, Reinhard-Oklab
// Cross-Shot Harmonizer, Sensor Covariance Regrain, HDR10 ST.2084 PQ & SDR Trim,
// Critically-Damped 9:16 Salience Reframe, Counterfactual A/B Wipe, CIEDE2000 &
// CIE 1931 xy / IRE Waveform Scopes, BT.1702 Harding Flash & NaN/Freeze Clamp,
// & 2D Haar DWT Anchor92 Watermark Embed/Extract) across Compute, Fullscreen
// Triangle Vertex, and Unconditional fwidth Analytical AA + IGN Fragment.
//
// Standard: STD-ETALON-WESL-SOTA-2026-12-12
// Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.

import etalon::anvil::overrides;
import etalon::std::containers::{Emf64WaveAtom, PrevisGuidePacket64};
import etalon::std::{math, color, noise, sdf_aa, emf_core, emf_observer};
import etalon::domain::studio;

const STU_GQC_P25_7: f32 = 6103515625.0;
const STU_GQC_RAD_TO_DEG: f32 = 57.29577951;
const STU_GQC_DEG_TO_RAD: f32 = 0.01745329252;

// 192-byte (12 x vec4) 16-byte-aligned uniform block (zero unpadded vec3 traps).
struct StuGradeQcTriadUniforms {
    // [viewport_width_px, viewport_height_px, frame_index, dither_gain]
    resolution_frame_dither: vec4<f32>,
    // [time_s, exposure_ev, oklab_contrast, oklab_chroma]
    time_exposure_grade: vec4<f32>,
    // [svgf_temporal_alpha, svgf_phi_luma, anamorphic_squeeze, focus_dist_m]
    svgf_bokeh_optics: vec4<f32>,
    // [flare_threshold_nits, shutter_angle_deg, flow_tikhonov_reg, deflicker_ratio]
    flare_shutter_flow: vec4<f32>,
    // [cdl_slope_r, cdl_slope_g, cdl_slope_b, cdl_saturation]
    cdl_slope_sat: vec4<f32>,
    // [cdl_offset_bias, cdl_power_gamma, lut3d_blend, regrain_iso_gain]
    cdl_offset_power_lut: vec4<f32>,
    // [shot_mean_l, shot_mean_a, shot_mean_b, harmonizer_blend]
    shot_mean_lab_blend: vec4<f32>,
    // [bible_mean_l, bible_mean_a, bible_mean_b, bible_std_ratio]
    bible_mean_lab_std_scale: vec4<f32>,
    // [hdr_peak_nits, salience_goal_x, salience_spring_omega, wipe_split_x]
    hdr_salience_wipe: vec4<f32>,
    // [harding_fps, harding_max_hz, dwt_anchor92_strength, freeze_eps]
    harding_qc_dwt_strength: vec4<f32>,
    // [anchor92_payload_lo, anchor92_payload_hi, opposing_transitions_1s, qc_mode_flags]
    anchor92_payload_and_flags: vec4<u32>,
    // [archetype_selector_0_14, lens_mode_0_7, tonemap_epistemic_mask, dispatch_flags]
    dispatch_flags: vec4<u32>,
};

// 64-byte (4 x vec4<f32>) 16-byte-aligned output report atom (zero vec3 traps).
struct StuGradeQcReport64 {
    // [denoised_rgb.r, denoised_rgb.g, denoised_rgb.b, svgf_temporal_variance]
    denoised_rgb_var: vec4<f32>,
    // [flow_vx_px, flow_vy_px, flow_confidence, salience_crop_x01]
    flow_salience_state: vec4<f32>,
    // [ciede2000_de, cie_x, cie_y, waveform_ire]
    ciede_scope_metrics: vec4<f32>,
    // [harding_clamped_y, harding_violations_f, nan_freeze_flags_f, anchor92_dwt_corr]
    qc_harding_dwt: vec4<f32>,
};

struct StuGradeQcVsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

// Pure vec4/scalar stage-agnostic evaluation payload (zero vec3 alignment traps).
struct StuGradeQcEval {
    rad4: vec4<f32>,
    stokes_quv_dolp: vec4<f32>,
    graded_rgb_y: vec4<f32>,        // [graded_r, graded_g, graded_b, bt1702_y_rel]
    raw_rgb_var: vec4<f32>,         // [raw_r, raw_g, raw_b, svgf_var]
    flow_salience4: vec4<f32>,      // [flow_x, flow_y, flow_conf, crop_center_x]
    ciede_scope4: vec4<f32>,        // [ciede2000_de, cie_x, cie_y, ire]
    qc_dwt4: vec4<f32>,             // [harding_flag, nan_freeze_f, dwt_corr, pq_luma]
    sanctuary_redacted: u32,
};

@group(0) @binding(0) var<uniform> stu_u: StuGradeQcTriadUniforms;
@group(0) @binding(1) var<storage, read> stu_incident_emf: array<Emf64WaveAtom>;
@group(0) @binding(2) var<storage, read> stu_previs_guides: array<PrevisGuidePacket64>;
@group(0) @binding(3) var<storage, read_write> stu_out_emf: array<Emf64WaveAtom>;
@group(0) @binding(4) var<storage, read_write> stu_out_qc: array<StuGradeQcReport64>;

// +1-padded 64-lane (8x8 tile) workgroup shared-memory arrays (64 + 1 = 65).
// Strictly accessed ONLY inside @compute fn cs_stu_grade_qc_dispatch.
var<workgroup> wg_stu_rgb_conf: array<vec4<f32>, 65>;
var<workgroup> wg_stu_moments_z: array<vec4<f32>, 65>;
var<workgroup> wg_stu_normal_flow: array<vec4<f32>, 65>;
var<workgroup> wg_stu_dwt_reduce: array<vec4<f32>, 65>;

// ============================================================================
// Explicit ANVIL_HW_PROFILE (H5..H0) Hardware-Tier Scaling
// ============================================================================

fn stu_gqc_atrous_passes() -> u32 {
    var count: u32 = 1u;
    if (ANVIL_HW_PROFILE >= 5u) {
        count = 4u;
    } else if (ANVIL_HW_PROFILE >= 3u) {
        count = 3u;
    } else if (ANVIL_HW_PROFILE == 2u) {
        count = 2u;
    }
    return select(count, max(count >> 1u, 1u), FIDELITY_TIER <= 1u);
}

fn stu_gqc_motion_blur_taps() -> u32 {
    var taps: u32 = 3u;
    if (ANVIL_HW_PROFILE >= 5u) {
        taps = 15u;
    } else if (ANVIL_HW_PROFILE == 4u) {
        taps = 11u;
    } else if (ANVIL_HW_PROFILE == 3u) {
        taps = 9u;
    } else if (ANVIL_HW_PROFILE == 2u) {
        taps = 5u;
    }
    let scaled = select(taps, max(taps >> 1u, 3u), FIDELITY_TIER <= 1u);
    return clamp(min(scaled, max(MAX_VOLUMETRIC_STEPS, 3u)), 3u, 15u);
}

fn stu_gqc_bokeh_ring_taps() -> u32 {
    var taps: u32 = 2u;
    if (ANVIL_HW_PROFILE >= 5u) {
        taps = 16u;
    } else if (ANVIL_HW_PROFILE == 4u) {
        taps = 12u;
    } else if (ANVIL_HW_PROFILE == 3u) {
        taps = 8u;
    } else if (ANVIL_HW_PROFILE == 2u) {
        taps = 6u;
    } else if (ANVIL_HW_PROFILE == 1u) {
        taps = 4u;
    }
    return select(taps, max(taps >> 1u, 2u), FIDELITY_TIER <= 1u);
}

fn stu_gqc_flow_pyramid_iters() -> u32 {
    if (ANVIL_HW_PROFILE >= 5u) {
        return 4u;
    }
    if (ANVIL_HW_PROFILE >= 3u) {
        return 3u;
    }
    if (ANVIL_HW_PROFILE == 2u) {
        return 2u;
    }
    return 1u;
}

// ============================================================================
// Pure Mathematical & Colorimetric Helpers (Zero pow(negative), Zero Reserved Words)
// ============================================================================

fn stu_gqc_safe_atan2_deg_0_360(y_val: f32, x_val: f32) -> f32 {
    let tiny_x = select(-1.0e-6, 1.0e-6, x_val >= 0.0);
    let safe_x = select(x_val, tiny_x, abs(x_val) < 1.0e-6);
    let deg = atan2(y_val, safe_x) * STU_GQC_RAD_TO_DEG;
    return select(deg, deg + 360.0, deg < 0.0);
}

fn stu_gqc_ign_dither_triangle(pixel_xy: vec2<f32>, frame_idx: u32) -> f32 {
    let phase0 = f32(frame_idx & 63u);
    let phase1 = f32((frame_idx + 17u) & 63u);
    let n0 = ign_noise(pixel_xy, phase0);
    let n1 = ign_noise(pixel_xy + vec2<f32>(17.0, 31.0), phase1);
    return n0 + n1 - 1.0;
}

fn stu_gqc_tonemap_curve(linear_rgb: vec3<f32>, curve_id: u32, exposure_ev: f32) -> vec3<f32> {
    let exposed = max(linear_rgb, vec3<f32>(0.0)) * exp2(clamp(exposure_ev, -10.0, 10.0));
    let agx = tonemap_agx_punchy(exposed);
    let aces = tonemap_aces_filmic_hill(exposed);
    let pbr_n = tonemap_pbr_neutral_branchless(exposed);
    let c01 = select(agx, aces, curve_id == 1u);
    return select(c01, pbr_n, curve_id == 2u);
}

fn stu_gqc_linear_srgb_to_xyz(rgb: vec3<f32>) -> vec3<f32> {
    let c = max(rgb, vec3<f32>(0.0));
    return vec3<f32>(
        0.4124564 * c.x + 0.3575761 * c.y + 0.1804375 * c.z,
        0.2126729 * c.x + 0.7151522 * c.y + 0.0721750 * c.z,
        0.0193339 * c.x + 0.1191920 * c.y + 0.9503041 * c.z
    );
}

fn stu_gqc_linear_srgb_to_acescg(rgb: vec3<f32>) -> vec3<f32> {
    let c = max(rgb, vec3<f32>(0.0));
    return vec3<f32>(
        0.6130974 * c.x + 0.3395231 * c.y + 0.0473795 * c.z,
        0.0701937 * c.x + 0.9163539 * c.y + 0.0134524 * c.z,
        0.0206156 * c.x + 0.1095698 * c.y + 0.8698146 * c.z
    );
}

fn stu_gqc_acescg_to_linear_srgb(ap1: vec3<f32>) -> vec3<f32> {
    let c = max(ap1, vec3<f32>(0.0));
    return max(
        vec3<f32>(
            1.7050510 * c.x - 0.6217921 * c.y - 0.0832589 * c.z,
            -0.1302564 * c.x + 1.1408047 * c.y - 0.0105483 * c.z,
            -0.0240034 * c.x - 0.1289690 * c.y + 1.1529724 * c.z
        ),
        vec3<f32>(0.0)
    );
}

fn stu_gqc_linear_srgb_to_rec2020(rgb: vec3<f32>) -> vec3<f32> {
    let c = max(rgb, vec3<f32>(0.0));
    return vec3<f32>(
        0.6274039 * c.x + 0.3292830 * c.y + 0.0433131 * c.z,
        0.0690973 * c.x + 0.9195404 * c.y + 0.0113623 * c.z,
        0.0163914 * c.x + 0.0880133 * c.y + 0.8955953 * c.z
    );
}

fn stu_gqc_bt2020_luma(rgb: vec3<f32>) -> f32 {
    let c = max(rgb, vec3<f32>(0.0));
    return 0.2627002 * c.x + 0.6779981 * c.y + 0.0593017 * c.z;
}

fn stu_gqc_bt1702_relative_luma(rgb: vec3<f32>) -> f32 {
    let y_lin = stu_gqc_bt2020_luma(rgb);
    let y_norm = y_lin / (1.0 + y_lin);
    return select(0.0, exp((1.0 / 2.2) * log(max(y_norm, 1.0e-7))), y_lin > 1.0e-7);
}

fn stu_gqc_is_non_finite_f32(val: f32) -> bool {
    let bits = bitcast<u32>(val);
    return (bits & 0x7F800000u) == 0x7F800000u;
}

fn stu_gqc_is_non_finite_v4(v: vec4<f32>) -> bool {
    return stu_gqc_is_non_finite_f32(v.x)
        || stu_gqc_is_non_finite_f32(v.y)
        || stu_gqc_is_non_finite_f32(v.z)
        || stu_gqc_is_non_finite_f32(v.w);
}

// STU-27: BT.1702 duty-of-care luminance step clamp matching gate_story_v3 / out05.
fn stu_gqc_harding_clamp_rgb(
    curr_rgb: vec3<f32>,
    prev_rgb: vec3<f32>,
    fps: f32,
    max_flash_hz: f32
) -> vec4<f32> {
    let y_curr = stu_gqc_bt1702_relative_luma(curr_rgb);
    let y_prev = stu_gqc_bt1702_relative_luma(prev_rgb);
    let dt_sec = 1.0 / max(fps, 1.0);
    let safe_hz = clamp(max_flash_hz, 0.5, 2.90);
    let max_dy = clamp(0.095 * max(dt_sec * safe_hz * 20.0, 0.25), 0.015, 0.098);
    let dy = y_curr - y_prev;
    let needs_clamp = (abs(dy) > max_dy) && (y_curr > 1.0e-5);
    let target_y = clamp(y_curr, max(y_prev - max_dy, 1.0e-4), min(y_prev + max_dy, 0.99));

    let p_target = exp(2.2 * log(max(target_y, 1.0e-5)));
    let p_curr = exp(2.2 * log(max(y_curr, 1.0e-5)));
    let target_lin = p_target / max(1.0 - p_target, 1.0e-4);
    let curr_lin = p_curr / max(1.0 - p_curr, 1.0e-4);
    let scale = clamp(target_lin / max(curr_lin, 1.0e-5), 0.05, 20.0);
    let clamped_rgb = select(curr_rgb, max(curr_rgb * scale, vec3<f32>(0.0)), needs_clamp);
    let clamped_y = select(y_curr, target_y, needs_clamp);
    return vec4<f32>(clamped_rgb, clamped_y);
}

// ============================================================================
// STU-26: Exact CIE Lab D65 & Sharma-Wu-Dalal (2005) CIEDE2000 Delta-E00
// Zero pow() anywhere (cube root via exp/log, 7th power via m*m^2*m^4, Gauss via d*d).
// ============================================================================

fn stu_gqc_lab_f(t: f32) -> f32 {
    let cube_rt = exp((1.0 / 3.0) * log(max(t, 0.008856)));
    let lin = 7.787037 * t + (16.0 / 116.0);
    return select(lin, cube_rt, t > 0.008856);
}

fn stu_gqc_linear_srgb_to_cielab(rgb: vec3<f32>) -> vec3<f32> {
    let xyz = stu_gqc_linear_srgb_to_xyz(rgb);
    let fx = stu_gqc_lab_f(xyz.x / 0.95047);
    let fy = stu_gqc_lab_f(xyz.y / 1.00000);
    let fz = stu_gqc_lab_f(xyz.z / 1.08883);
    return vec3<f32>(
        116.0 * fy - 16.0,
        500.0 * (fx - fy),
        200.0 * (fy - fz)
    );
}

fn stu_gqc_ciede2000_rgb(rgb_a: vec3<f32>, rgb_b: vec3<f32>) -> f32 {
    let lab1 = stu_gqc_linear_srgb_to_cielab(rgb_a);
    let lab2 = stu_gqc_linear_srgb_to_cielab(rgb_b);

    let c1 = sqrt(lab1.y * lab1.y + lab1.z * lab1.z);
    let c2 = sqrt(lab2.y * lab2.y + lab2.z * lab2.z);
    let c_bar = 0.5 * (c1 + c2);
    let c2_p = c_bar * c_bar;
    let c4_p = c2_p * c2_p;
    let c7_p = c_bar * c2_p * c4_p;
    let g_fac = 0.5 * (1.0 - sqrt(c7_p / (c7_p + STU_GQC_P25_7)));

    let a1p = (1.0 + g_fac) * lab1.y;
    let a2p = (1.0 + g_fac) * lab2.y;
    let c1p = sqrt(a1p * a1p + lab1.z * lab1.z);
    let c2p = sqrt(a2p * a2p + lab2.z * lab2.z);

    let h1p = select(0.0, stu_gqc_safe_atan2_deg_0_360(lab1.z, a1p), c1p > 1.0e-5);
    let h2p = select(0.0, stu_gqc_safe_atan2_deg_0_360(lab2.z, a2p), c2p > 1.0e-5);

    let d_lp = lab2.x - lab1.x;
    let d_cp = c2p - c1p;

    let c_prod = c1p * c2p;
    let dh_diff = h2p - h1p;
    var dhp = dh_diff;
    dhp = select(dhp, dh_diff - 360.0, dh_diff > 180.0);
    dhp = select(dhp, dh_diff + 360.0, dh_diff < -180.0);
    dhp = select(0.0, dhp, c_prod > 1.0e-10);
    let d_hp = 2.0 * sqrt(max(c_prod, 0.0)) * sin(0.5 * dhp * STU_GQC_DEG_TO_RAD);

    let lp_bar = 0.5 * (lab1.x + lab2.x);
    let cp_bar = 0.5 * (c1p + c2p);

    let h_sum = h1p + h2p;
    let h_abs_diff = abs(h1p - h2p);
    var hp_bar = 0.5 * h_sum;
    hp_bar = select(
        hp_bar,
        select(0.5 * (h_sum + 360.0), 0.5 * (h_sum - 360.0), h_sum >= 360.0),
        h_abs_diff > 180.0
    );
    hp_bar = select(h_sum, hp_bar, c_prod > 1.0e-10);

    let t_hue = 1.0
        - 0.17 * cos((hp_bar - 30.0) * STU_GQC_DEG_TO_RAD)
        + 0.24 * cos((2.0 * hp_bar) * STU_GQC_DEG_TO_RAD)
        + 0.32 * cos((3.0 * hp_bar + 6.0) * STU_GQC_DEG_TO_RAD)
        - 0.20 * cos((4.0 * hp_bar - 63.0) * STU_GQC_DEG_TO_RAD);

    let dt_arg = (hp_bar - 275.0) * 0.04;
    let d_theta = 30.0 * exp(-(dt_arg * dt_arg));

    let cb2 = cp_bar * cp_bar;
    let cb4 = cb2 * cb2;
    let cb7 = cp_bar * cb2 * cb4;
    let r_c = 2.0 * sqrt(cb7 / (cb7 + STU_GQC_P25_7));

    let lm50 = lp_bar - 50.0;
    let lm50_sq = lm50 * lm50;
    let s_l = 1.0 + (0.015 * lm50_sq) / sqrt(20.0 + lm50_sq);
    let s_c = 1.0 + 0.045 * cp_bar;
    let s_h = 1.0 + 0.015 * cp_bar * t_hue;
    let r_t = -sin((2.0 * d_theta) * STU_GQC_DEG_TO_RAD) * r_c;

    let term_l = d_lp / s_l;
    let term_c = d_cp / s_c;
    let term_h = d_hp / s_h;
    return sqrt(max(term_l * term_l + term_c * term_c + term_h * term_h + r_t * term_c * term_h, 0.0));
}

// ============================================================================
// STU-20: Analytic 17x17x17 Cinema Look Lattice & 6-Tetrahedron Simplex Interpolation
// ============================================================================

fn stu_gqc_lut_lattice_eval(grid_idx: vec3<u32>) -> vec3<f32> {
    let p = vec3<f32>(grid_idx) * (1.0 / 16.0);
    let luma = dot(p, vec3<f32>(0.2722287, 0.6740818, 0.0536895));
    // Filmic toe-shoulder curve + subtle warm highlights / cool teal shadow split-tone
    let s_curve = p * p * (vec3<f32>(3.0) - 2.0 * p);
    let filmic = mix(p, s_curve, 0.28);
    let sh_mask = max(1.0 - smoothstep(0.0, 0.35, luma), 0.0);
    let hi_mask = smoothstep(0.55, 1.0, luma);
    let split = vec3<f32>(-0.014, 0.006, 0.022) * sh_mask + vec3<f32>(0.024, 0.010, -0.018) * hi_mask;
    return clamp(filmic + split, vec3<f32>(1.0e-5), vec3<f32>(2.5));
}

fn stu_gqc_tetrahedral_lut3d(acescg_rgb: vec3<f32>, lut_blend: f32) -> vec3<f32> {
    let clamped = clamp(acescg_rgb, vec3<f32>(0.0), vec3<f32>(1.0));
    let scaled = clamped * 16.0;
    let i0 = min(vec3<u32>(floor(scaled)), vec3<u32>(15u));
    let i1 = i0 + vec3<u32>(1u);
    let f = clamp(scaled - vec3<f32>(i0), vec3<f32>(0.0), vec3<f32>(1.0));

    let c000 = stu_gqc_lut_lattice_eval(i0);
    let c111 = stu_gqc_lut_lattice_eval(i1);

    var da = vec3<u32>(0u, 0u, 0u);
    var db = vec3<u32>(0u, 0u, 0u);
    var w0: f32 = 0.0;
    var w1: f32 = 0.0;
    var w2: f32 = 0.0;
    var w3: f32 = 0.0;

    if ((f.x >= f.y) && (f.y >= f.z)) {
        da = vec3<u32>(1u, 0u, 0u);
        db = vec3<u32>(1u, 1u, 0u);
        w0 = 1.0 - f.x;
        w1 = f.x - f.y;
        w2 = f.y - f.z;
        w3 = f.z;
    } else if ((f.x >= f.z) && (f.z > f.y)) {
        da = vec3<u32>(1u, 0u, 0u);
        db = vec3<u32>(1u, 0u, 1u);
        w0 = 1.0 - f.x;
        w1 = f.x - f.z;
        w2 = f.z - f.y;
        w3 = f.y;
    } else if ((f.z > f.x) && (f.x >= f.y)) {
        da = vec3<u32>(0u, 0u, 1u);
        db = vec3<u32>(1u, 0u, 1u);
        w0 = 1.0 - f.z;
        w1 = f.z - f.x;
        w2 = f.x - f.y;
        w3 = f.y;
    } else if ((f.y > f.x) && (f.x >= f.z)) {
        da = vec3<u32>(0u, 1u, 0u);
        db = vec3<u32>(1u, 1u, 0u);
        w0 = 1.0 - f.y;
        w1 = f.y - f.x;
        w2 = f.x - f.z;
        w3 = f.z;
    } else if ((f.y >= f.z) && (f.z > f.x)) {
        da = vec3<u32>(0u, 1u, 0u);
        db = vec3<u32>(0u, 1u, 1u);
        w0 = 1.0 - f.y;
        w1 = f.y - f.z;
        w2 = f.z - f.x;
        w3 = f.x;
    } else {
        da = vec3<u32>(0u, 0u, 1u);
        db = vec3<u32>(0u, 1u, 1u);
        w0 = 1.0 - f.z;
        w1 = f.z - f.y;
        w2 = f.y - f.x;
        w3 = f.x;
    }

    let va = stu_gqc_lut_lattice_eval(i0 + da);
    let vb = stu_gqc_lut_lattice_eval(i0 + db);
    let lut_rgb = c000 * w0 + va * w1 + vb * w2 + c111 * w3;
    return mix(acescg_rgb, lut_rgb, clamp(lut_blend, 0.0, 1.0));
}

// ============================================================================
// Procedural Scene Radiance, 2.5D Matte Relight (STU-15), Bokeh (STU-16),
// Flare/Halation (STU-17), & Dense Structure-Tensor Optical Flow (STU-18/19)
// ============================================================================

fn stu_gqc_scene_radiance_and_depth(
    uv: vec2<f32>,
    time_s: f32,
    wave: Emf64WaveAtom,
    guide: PrevisGuidePacket64,
    lambdas_nm: vec4<f32>,
    has_wave: bool
) -> mat2x4<f32> {
    let p_c = vec2<f32>(uv.x - 0.5, 0.5 - uv.y);
    let actor_x = clamp(0.5 + 0.22 * sin(time_s * 0.72) + guide.line_of_action_axis.x * 0.12, 0.18, 0.82);
    let actor_pos = vec2<f32>(actor_x - 0.5, 0.04 * cos(time_s * 1.1));
    let d_actor = length((p_c - actor_pos) * vec2<f32>(1.35, 0.95));

    // Spectral studio plate: warm tungsten skin/actor key + cool cyan rim + deep shadow backdrop
    let actor_mask = 1.0 - smoothstep(0.14, 0.24, d_actor);
    let bg_wave = 0.5 + 0.5 * sin(p_c.x * 9.0 - time_s * 0.6) * cos(p_c.y * 7.5 + time_s * 0.45);
    let spec_spot = exp(-dot(p_c - vec2<f32>(-0.22, 0.16), p_c - vec2<f32>(-0.22, 0.16)) * 68.0);
    let rim_glow = exp(-abs(d_actor - 0.20) * 28.0);

    let wave_boost4 = select(vec4<f32>(1.05, 1.12, 1.08, 0.94), max(wave.stokes_i, vec4<f32>(0.05)), has_wave);
    let bg_rad4 = mix(vec4<f32>(0.10, 0.16, 0.28, 0.34), vec4<f32>(0.24, 0.38, 0.46, 0.28), bg_wave);
    let actor_rad4 = vec4<f32>(0.78, 0.52, 0.34, 0.22) * (0.65 + 0.35 * cos(d_actor * 8.0));
    let flare_rad4 = vec4<f32>(2.40, 2.15, 1.85, 1.60) * spec_spot + vec4<f32>(0.42, 0.96, 1.35, 1.10) * rim_glow;

    let total_rad4 = (mix(bg_rad4, actor_rad4, actor_mask) + flare_rad4) * wave_boost4;
    let rgb = emf_collapse_tristimulus_rgba16f(total_rad4, lambdas_nm, vec4<f32>(1.0)).xyz;
    let depth_m = mix(8.5, 2.4, actor_mask);
    let n_card = safe_normalize3(
        vec3<f32>((p_c.x - actor_pos.x) * 1.8 * actor_mask, (p_c.y - actor_pos.y) * 1.4 * actor_mask, 0.85),
        vec3<f32>(0.0, 0.0, 1.0)
    );

    // STU-15: 2.5D matte-card relight & deep volumetric EXR holdout over
    let relight_key = max(dot(n_card, vec3<f32>(0.42, 0.55, 0.72)), 0.1);
    let relight_rgb = rgb * (0.72 + 0.45 * relight_key);
    let deep_seg0 = stu15_deep_exr_segment_over(vec4<f32>(0.0), relight_rgb, 1.65 * (0.35 + 0.65 * actor_mask));
    let deep_seg1 = stu15_deep_exr_segment_over(deep_seg0, vec3<f32>(0.12, 0.24, 0.42) * spec_spot, 0.45);
    let comp_rgb = mix(relight_rgb, deep_seg1.xyz, 0.42);

    return mat2x4<f32>(
        vec4<f32>(max(comp_rgb, vec3<f32>(1.0e-5)), depth_m),
        vec4<f32>(n_card, actor_mask)
    );
}

fn stu_gqc_dense_optical_flow(
    uv: vec2<f32>,
    time_s: f32,
    wave: Emf64WaveAtom,
    guide: PrevisGuidePacket64,
    lambdas_nm: vec4<f32>,
    has_wave: bool
) -> vec4<f32> {
    let h_uv = 0.0045;
    let dt = 1.0 / max(stu_u.harding_qc_dwt_strength.x, 24.0);
    let iters = stu_gqc_flow_pyramid_iters();
    let reg = max(stu_u.flare_shutter_flow.z, 1.0e-4);

    var sxx: f32 = 0.0;
    var syy: f32 = 0.0;
    var sxy: f32 = 0.0;
    var sxt: f32 = 0.0;
    var syt: f32 = 0.0;

    let inv_iters = 1.0 / f32(iters);
    for (var it: u32 = 0u; it < iters; it = it + 1u) {
        let scale_h = h_uv * f32(1u << min(it, 2u));
        let c_xp = stu_gqc_scene_radiance_and_depth(uv + vec2<f32>(scale_h, 0.0), time_s, wave, guide, lambdas_nm, has_wave)[0u].xyz;
        let c_xm = stu_gqc_scene_radiance_and_depth(uv - vec2<f32>(scale_h, 0.0), time_s, wave, guide, lambdas_nm, has_wave)[0u].xyz;
        let c_yp = stu_gqc_scene_radiance_and_depth(uv + vec2<f32>(0.0, scale_h), time_s, wave, guide, lambdas_nm, has_wave)[0u].xyz;
        let c_ym = stu_gqc_scene_radiance_and_depth(uv - vec2<f32>(0.0, scale_h), time_s, wave, guide, lambdas_nm, has_wave)[0u].xyz;
        let c_t0 = stu_gqc_scene_radiance_and_depth(uv, time_s - dt, wave, guide, lambdas_nm, has_wave)[0u].xyz;
        let c_t1 = stu_gqc_scene_radiance_and_depth(uv, time_s, wave, guide, lambdas_nm, has_wave)[0u].xyz;

        let ix = (stu_gqc_bt2020_luma(c_xp) - stu_gqc_bt2020_luma(c_xm)) / (2.0 * scale_h);
        let iy = (stu_gqc_bt2020_luma(c_yp) - stu_gqc_bt2020_luma(c_ym)) / (2.0 * scale_h);
        let it_grad = (stu_gqc_bt2020_luma(c_t1) - stu_gqc_bt2020_luma(c_t0)) / dt;

        sxx = sxx + ix * ix * inv_iters;
        syy = syy + iy * iy * inv_iters;
        sxy = sxy + ix * iy * inv_iters;
        sxt = sxt + ix * it_grad * inv_iters;
        syt = syt + iy * it_grad * inv_iters;
    }

    let a00 = sxx + reg;
    let a11 = syy + reg;
    let det = a00 * a11 - sxy * sxy;
    let inv_det = 1.0 / max(det, 1.0e-5);
    let flow_uv = vec2<f32>(
        a11 * (-sxt) - sxy * (-syt),
        a00 * (-syt) - sxy * (-sxt)
    ) * inv_det;
    let cam_hint_px = guide.prev_cam_enu_delta.xy * 12.0;
    let flow_px = clamp(flow_uv * 24.0 + cam_hint_px, vec2<f32>(-28.0), vec2<f32>(28.0));
    let flow_conf = clamp((sxx + syy) / (sxx + syy + reg * 20.0), 0.15, 1.0);
    let temporal_res = clamp(abs(sxt + syt) * 0.02, 0.0, 1.0);
    return vec4<f32>(flow_px, flow_conf, temporal_res);
}

// ============================================================================
// Unified Stage-Agnostic Evaluator Covering ALL 14 Archetypes STU-15..28
// ============================================================================

fn stu_gqc_evaluate_core(
    uv: vec2<f32>,
    pixel_xy: vec2<f32>,
    lambdas_nm: vec4<f32>,
    wave: Emf64WaveAtom,
    guide: PrevisGuidePacket64,
    has_wave: bool,
    arch_sel: u32,
    tile_mean_lab: vec3<f32>,
    tile_std_lab: vec3<f32>,
    use_tile_stats: bool
) -> StuGradeQcEval {
    let time_s = stu_u.time_exposure_grade.x;
    let frame_idx = u32(max(round(stu_u.resolution_frame_dither.z), 0.0));
    let fps = max(stu_u.harding_qc_dwt_strength.x, 24.0);
    let dt = 1.0 / fps;

    // 1. STU-15: 2.5D matte relight + Deep EXR segment compositing
    let base_mat = stu_gqc_scene_radiance_and_depth(uv, time_s, wave, guide, lambdas_nm, has_wave);
    let base_rgb = base_mat[0u].xyz;
    let depth_m = base_mat[0u].w;
    let card_n = base_mat[1u].xyz;
    let actor_mask = base_mat[1u].w;

    // 2. STU-19 & STU-18: Dense structure-tensor optical flow + shutter-angle motion blur
    let flow4 = stu_gqc_dense_optical_flow(uv, time_s, wave, guide, lambdas_nm, has_wave);
    let flow_px = flow4.xy;
    let flow_conf = flow4.z;

    let res_xy = max(stu_u.resolution_frame_dither.xy, vec2<f32>(1.0));
    let shutter_deg = clamp(select(stu_u.flare_shutter_flow.y, guide.focal_mm_tstop_shutter.z, guide.focal_mm_tstop_shutter.z > 10.0), 15.0, 360.0);
    let blur_taps = stu_gqc_motion_blur_taps();
    let inv_blur = 1.0 / f32(blur_taps);
    var mb_acc = vec3<f32>(0.0);
    for (var m_i: u32 = 0u; m_i < blur_taps; m_i = m_i + 1u) {
        let tap_t = (f32(m_i) + 0.5) * inv_blur;
        let step_px = stu18_shutter_angle_motion_blur_step(flow_px, shutter_deg, tap_t);
        let tap_uv = clamp(uv + step_px / res_xy, vec2<f32>(0.0), vec2<f32>(1.0));
        let tap_c = stu_gqc_scene_radiance_and_depth(tap_uv, time_s, wave, guide, lambdas_nm, has_wave)[0u].xyz;
        mb_acc = mb_acc + tap_c * inv_blur;
    }

    // 3. STU-16: Anamorphic Z-depth Bokeh CoC ellipse & disc gather
    let focal_mm = clamp(select(50.0, guide.focal_mm_tstop_shutter.x, guide.focal_mm_tstop_shutter.x > 8.0), 12.0, 200.0);
    let fstop = clamp(select(2.8, guide.focal_mm_tstop_shutter.y, guide.focal_mm_tstop_shutter.y > 0.9), 0.95, 22.0);
    let coc_px = stu16_anamorphic_bokeh_coc_ellipse(
        depth_m,
        max(stu_u.svgf_bokeh_optics.w, 0.5),
        fstop,
        focal_mm,
        max(stu_u.svgf_bokeh_optics.z, 1.0)
    );
    let bokeh_taps = stu_gqc_bokeh_ring_taps();
    let inv_bokeh = 1.0 / f32(bokeh_taps);
    var bokeh_acc = vec3<f32>(0.0);
    for (var b_i: u32 = 0u; b_i < bokeh_taps; b_i = b_i + 1u) {
        let ang = f32(b_i) * 2.39996323;
        let rad_r = sqrt((f32(b_i) + 0.5) * inv_bokeh);
        let off_uv = (vec2<f32>(cos(ang), sin(ang)) * rad_r * coc_px) / res_xy;
        let b_uv = clamp(uv + off_uv, vec2<f32>(0.0), vec2<f32>(1.0));
        bokeh_acc = bokeh_acc + stu_gqc_scene_radiance_and_depth(b_uv, time_s, wave, guide, lambdas_nm, has_wave)[0u].xyz * inv_bokeh;
    }
    let optical_rgb = mix(mb_acc, bokeh_acc, clamp(length(coc_px) * 0.08, 0.0, 0.65));

    // 4. STU-17: Anamorphic streak & film halation
    let flare_rgb = stu17_anamorphic_streak_halation(
        optical_rgb,
        (uv.x - 0.5) * 2.0,
        max(stu_u.flare_shutter_flow.x, 0.35)
    );
    let prev_mat = stu_gqc_scene_radiance_and_depth(
        clamp(uv - flow_px * (0.04 / res_xy), vec2<f32>(0.0), vec2<f32>(1.0)),
        time_s - dt,
        wave,
        guide,
        lambdas_nm,
        has_wave
    );
    let warped_prev_rgb = prev_mat[0u].xyz;
    let deflickered_rgb = stu19_optical_flow_temporal_deflicker(
        optical_rgb + flare_rgb,
        warped_prev_rgb,
        stu_u.flare_shutter_flow.w,
        flow_conf
    );

    // SVGF variance-guided edge-stopping check via stu13_svgf_aov_edge_stopping_weight
    let w_svgf_ref = stu13_svgf_aov_edge_stopping_weight(
        deflickered_rgb,
        warped_prev_rgb,
        card_n,
        safe_normalize3(prev_mat[1u].xyz, vec3<f32>(0.0, 0.0, 1.0)),
        depth_m - prev_mat[0u].w,
        max(stu_u.svgf_bokeh_optics.y, 0.25)
    );
    let denoised_rgb = mix(deflickered_rgb, 0.5 * (deflickered_rgb + warped_prev_rgb), 0.25 * w_svgf_ref);
    let luma_diff = stu_gqc_bt2020_luma(deflickered_rgb) - stu_gqc_bt2020_luma(warped_prev_rgb);
    let svgf_var = max(luma_diff * luma_diff, 1.0e-5);

    // 5. STU-20: ACES AP1 IDT -> ASC CDL -> Tetrahedral 3D LUT -> Linear sRGB
    let acescg_in = max(stu_gqc_linear_srgb_to_acescg(denoised_rgb), vec3<f32>(1.0e-4));
    let cdl_rgb = stu20_aces_cdl_slope_offset_power(
        acescg_in,
        max(stu_u.cdl_slope_sat.xyz, vec3<f32>(0.1)),
        vec3<f32>(max(stu_u.cdl_offset_power_lut.x, 0.0)),
        vec3<f32>(clamp(stu_u.cdl_offset_power_lut.y, 0.2, 3.0)),
        max(stu_u.cdl_slope_sat.w, 0.0)
    );
    let lut_aces = stu_gqc_tetrahedral_lut3d(cdl_rgb, stu_u.cdl_offset_power_lut.z);
    let graded_srgb = stu_gqc_acescg_to_linear_srgb(lut_aces);

    // 6. STU-21: Reinhard-Oklab cross-shot color harmonizer
    let eff_shot_mean = select(stu_u.shot_mean_lab_blend.xyz, mix(stu_u.shot_mean_lab_blend.xyz, tile_mean_lab, 0.55), use_tile_stats);
    let eff_shot_std = select(vec3<f32>(0.18, 0.06, 0.06), max(tile_std_lab, vec3<f32>(0.02)), use_tile_stats);
    let bible_std = eff_shot_std * clamp(stu_u.bible_mean_lab_std_scale.w, 0.4, 2.2);
    let harmonized_rgb = stu21_oklab_shot_continuity_match(
        max(graded_srgb, vec3<f32>(1.0e-4)),
        eff_shot_mean,
        eff_shot_std,
        stu_u.bible_mean_lab_std_scale.xyz,
        bible_std,
        stu_u.shot_mean_lab_blend.w
    );

    // 7. STU-22: Sensor covariance degrain + blue/IGN film emulsion regrain
    let blue_m1_1 = stu_gqc_ign_dither_triangle(pixel_xy, frame_idx);
    let regrained_rgb = stu22_sensor_film_regrain(
        harmonized_rgb,
        blue_m1_1,
        stu_u.cdl_offset_power_lut.w
    );

    // 8. STU-23: HDR10 ST.2084 PQ encode + SDR trim curve
    let peak_nits = max(stu_u.hdr_salience_wipe.x, 100.0);
    let rec2020_nits = max(stu_gqc_linear_srgb_to_rec2020(regrained_rgb) * peak_nits, vec3<f32>(1.0e-3));
    let pq_encoded = stu23_hdr10_st2084_pq_encode(rec2020_nits);
    let pq_luma = stu_gqc_bt2020_luma(pq_encoded);

    // 9. STU-24: Critically-damped 9:16 & 1:1 salience auto-reframe
    let actor_goal = clamp(0.5 + 0.22 * sin(time_s * 0.72) + guide.line_of_action_axis.x * 0.12, 0.15, 0.85);
    let crop_state = stu24_vertical_salience_crop_x(
        stu_u.hdr_salience_wipe.y,
        flow_px.x * 0.01,
        actor_goal,
        max(stu_u.hdr_salience_wipe.z, 1.0),
        dt
    );

    // 10. STU-25: Editorial counterfactual A/B wipe (Branch A = raw denoised, Branch B = harmonized)
    let wipe_rgb = stu25_counterfactual_branch_ab_wipe(
        denoised_rgb,
        regrained_rgb,
        uv,
        stu_u.hdr_salience_wipe.w
    );

    // 11. STU-26: CIEDE2000 color difference + CIE 1931 xy + IRE waveform coordinates
    let ciede2000_de = stu_gqc_ciede2000_rgb(denoised_rgb, regrained_rgb);
    let cie_xyz = max(stu_gqc_linear_srgb_to_xyz(regrained_rgb), vec3<f32>(1.0e-4));
    let scope_xy_ire = stu26_waveform_cie_xy_scope_coord(cie_xyz);

    // 12. STU-27: BT.1702 Harding flash violation flag, NaN/Inf/Freeze scan, & Duty-of-Care clamp
    let y_prev_bt = stu_gqc_bt1702_relative_luma(warped_prev_rgb);
    let y_curr_bt = stu_gqc_bt1702_relative_luma(regrained_rgb);
    let harding_flag = stu27_harding_flash_violation_flag(
        y_prev_bt,
        y_curr_bt,
        stu_u.anchor92_payload_and_flags.z
    );
    let non_finite = stu_gqc_is_non_finite_v4(vec4<f32>(regrained_rgb, pq_luma));
    let freeze_hit = abs(y_curr_bt - y_prev_bt) < max(stu_u.harding_qc_dwt_strength.w, 1.0e-6);
    let nan_freeze_f = select(0.0, 1.0, non_finite) + select(0.0, 0.5, freeze_hit);

    let enable_harding_clamp = (stu_u.dispatch_flags.w & 8u) != 0u;
    let clamped4 = stu_gqc_harding_clamp_rgb(
        select(regrained_rgb, vec3<f32>(0.0), non_finite),
        warped_prev_rgb,
        stu_u.harding_qc_dwt_strength.x,
        stu_u.harding_qc_dwt_strength.y
    );
    let apply_safety_clamp = enable_harding_clamp || (harding_flag > 0.5) || non_finite;
    let safe_graded_rgb = select(regrained_rgb, clamped4.xyz, apply_safety_clamp);
    let safe_bt_y = select(y_curr_bt, clamped4.w, apply_safety_clamp);

    // 13. STU-28: 2D Haar DWT Anchor92 watermark embed on fragment/stream pair
    let px_pos = max(pixel_xy, vec2<f32>(0.0));
    let block_idx = (u32(floor(px_pos.x * 0.5)) + u32(floor(px_pos.y * 0.5)) * 64u) ^ (guide.cryptomatte_char_seed & 63u);
    let bit_pos = block_idx & 63u;
    let payload_word = select(
        stu_u.anchor92_payload_and_flags.x,
        stu_u.anchor92_payload_and_flags.y,
        bit_pos >= 32u
    );
    let payload_bit = ((payload_word >> (bit_pos & 31u)) & 1u) != 0u;
    let chip = select(1.0, -1.0, ((block_idx * 0x9E3779B9u) & 4u) != 0u);
    let signed_bit_pm1 = select(-1.0, 1.0, payload_bit) * chip;
    let wm_strength = clamp(stu_u.harding_qc_dwt_strength.z, 0.0, 0.008);
    let wm_pair = stu28_c2pa_dwt_haar_watermark_embed(
        vec2<f32>(safe_graded_rgb.y, stu_gqc_bt2020_luma(warped_prev_rgb)),
        signed_bit_pm1,
        wm_strength
    );
    let wm_delta_luma = wm_pair.x - safe_graded_rgb.y;
    let wm_vis_rgb = max(safe_graded_rgb + vec3<f32>(wm_delta_luma * 0.35), vec3<f32>(0.0));
    let final_rgb = select(
        safe_graded_rgb,
        wm_vis_rgb,
        (stu_u.dispatch_flags.w & 4u) != 0u
    );

    // Archetype emphasis across all 14 STU-15..28 (0..13) or composite (14+)
    var vis_rgb = final_rgb;
    vis_rgb = select(vis_rgb, mix(base_rgb, final_rgb, 0.35), arch_sel == 0u);
    vis_rgb = select(vis_rgb, bokeh_acc, arch_sel == 1u);
    vis_rgb = select(vis_rgb, final_rgb + flare_rgb * 0.85, arch_sel == 2u);
    vis_rgb = select(vis_rgb, mb_acc, arch_sel == 3u);
    vis_rgb = select(vis_rgb, deflickered_rgb, arch_sel == 4u);
    vis_rgb = select(vis_rgb, graded_srgb, arch_sel == 5u);
    vis_rgb = select(vis_rgb, harmonized_rgb, arch_sel == 6u);
    vis_rgb = select(vis_rgb, regrained_rgb, arch_sel == 7u);
    vis_rgb = select(vis_rgb, pq_encoded, arch_sel == 8u);
    vis_rgb = select(vis_rgb, final_rgb, arch_sel == 9u);
    vis_rgb = select(vis_rgb, wipe_rgb, arch_sel == 10u);
    vis_rgb = select(vis_rgb, vec3<f32>(scope_xy_ire.x, scope_xy_ire.y, scope_xy_ire.z * 0.01), arch_sel == 11u);
    vis_rgb = select(vis_rgb, clamped4.xyz, arch_sel == 12u);
    vis_rgb = select(vis_rgb, wm_vis_rgb, arch_sel == 13u);

    // Sanctuary / Studio QC redaction gate (STU-27 requires_sanctuary_gate)
    let qc_redact_req = (stu_u.dispatch_flags.w & 1u) != 0u;
    let redacted = qc_redact_req && SANCTUARY_VIS_ONLY_GATE;
    let safe_vis_rgb = select(max(vis_rgb, vec3<f32>(0.0)), vec3<f32>(0.045), redacted);

    let out_rad4 = vec4<f32>(safe_vis_rgb, max(dot(safe_vis_rgb, vec3<f32>(0.333333)), 0.01));
    let raw_quv = vec3<f32>(
        (safe_vis_rgb.x - safe_vis_rgb.z) * 0.25,
        (safe_vis_rgb.y - safe_vis_rgb.x) * 0.20,
        select(0.0, actor_mask * 0.12, ENABLE_SPECTRAL_STOKES_EMF || (ANVIL_HW_PROFILE >= 4u))
    );
    let mean_i = max(dot(out_rad4, vec4<f32>(0.25)), 1.0e-5);
    let safe_quv = select(emf_enforce_stokes_passivity(mean_i, raw_quv), vec3<f32>(0.0), redacted);
    let dolp = clamp(length(safe_quv.xy) / mean_i, 0.0, 1.0);

    var eval_rec: StuGradeQcEval;
    eval_rec.rad4 = out_rad4;
    eval_rec.stokes_quv_dolp = vec4<f32>(safe_quv, dolp);
    eval_rec.graded_rgb_y = vec4<f32>(safe_vis_rgb, safe_bt_y);
    eval_rec.raw_rgb_var = vec4<f32>(denoised_rgb, svgf_var);
    eval_rec.flow_salience4 = vec4<f32>(flow_px.x, flow_px.y, flow_conf, crop_state.x);
    eval_rec.ciede_scope4 = vec4<f32>(ciede2000_de, scope_xy_ire);
    eval_rec.qc_dwt4 = vec4<f32>(harding_flag, nan_freeze_f, abs(wm_delta_luma), pq_luma);
    eval_rec.sanctuary_redacted = select(0u, 1u, redacted);
    return eval_rec;
}

// ============================================================================
// STAGE 1 (@compute @workgroup_size(64, 1, 1)):
// Cooperative +1-padded 65-slot 8x8 tile SVGF/A-Trous variance-guided filter,
// Oklab cross-shot moments, BT.1702 Harding clamp, & 2D Haar DWT Anchor92
// watermark embed + blind correlation extraction.
// ============================================================================

@compute @workgroup_size(64, 1, 1)
fn cs_stu_grade_qc_dispatch(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>
) {
    let out_emf_len = arrayLength(&stu_out_emf);
    let out_qc_len = arrayLength(&stu_out_qc);
    let out_len = max(out_emf_len, out_qc_len);
    if (out_len == 0u) {
        return;
    }

    let lane_valid = gid.x < out_len;
    let safe_idx = min(gid.x, out_len - 1u);

    let in_emf_len = arrayLength(&stu_incident_emf);
    let guide_len = arrayLength(&stu_previs_guides);
    let has_wave = in_emf_len > 0u;

    var wave: Emf64WaveAtom;
    if (has_wave) {
        wave = stu_incident_emf[min(safe_idx, in_emf_len - 1u)];
    } else {
        wave.stokes_i = vec4<f32>(1.08, 1.16, 1.12, 0.96);
    }

    var guide: PrevisGuidePacket64;
    if (guide_len > 0u) {
        guide = stu_previs_guides[min(safe_idx, guide_len - 1u)];
    } else {
        guide.focal_mm_tstop_shutter = vec4<f32>(50.0, 2.8, 180.0, 1.0);
        guide.line_of_action_axis = vec4<f32>(0.0, 0.0, 1.0, 1.0);
        guide.prev_cam_enu_delta = vec4<f32>(0.02, -0.01, 0.0, 0.0);
    }

    let tx = lid.x & 7u;
    let ty = (lid.x >> 3u) & 7u;
    let tile_origin = vec2<f32>(f32((gid.x >> 6u) & 15u), f32((gid.x >> 10u) & 15u));
    let uv = clamp(
        (tile_origin * 8.0 + vec2<f32>(f32(tx) + 0.5, f32(ty) + 0.5)) * (1.0 / 128.0),
        vec2<f32>(0.01),
        vec2<f32>(0.99)
    );
    let pixel_xy = uv * max(stu_u.resolution_frame_dither.xy, vec2<f32>(64.0));
    let time_s = stu_u.time_exposure_grade.x;
    let lambdas_nm = emf_stratified_hero_wavelengths4(
        EMF_STANDPOINT_PHOTOPIC_CIE1931,
        pixel_xy,
        stu_u.resolution_frame_dither.z,
        select(0.0, 0.35, ANVIL_HW_PROFILE >= 3u)
    );

    let scene_mat = stu_gqc_scene_radiance_and_depth(uv, time_s, wave, guide, lambdas_nm, has_wave);
    let raw_rgb = scene_mat[0u].xyz;
    let depth_m = scene_mat[0u].w;
    let card_n = scene_mat[1u].xyz;
    let flow4 = stu_gqc_dense_optical_flow(uv, time_s, wave, guide, lambdas_nm, has_wave);

    let prev_uv = clamp(uv - flow4.xy * 0.0005, vec2<f32>(0.0), vec2<f32>(1.0));
    let prev_rgb = stu_gqc_scene_radiance_and_depth(prev_uv, time_s - 1.0 / 24.0, wave, guide, lambdas_nm, has_wave)[0u].xyz;
    let luma_curr = stu_gqc_bt2020_luma(raw_rgb);
    let luma_prev = stu_gqc_bt2020_luma(prev_rgb);
    let alpha_t = clamp(stu_u.svgf_bokeh_optics.x, 0.05, 1.0);
    let mu1 = mix(luma_prev, luma_curr, alpha_t);
    let mu2 = mix(luma_prev * luma_prev, luma_curr * luma_curr, alpha_t);
    let var_init = max(mu2 - mu1 * mu1, 1.0e-5);
    let shot_id_f = f32(guide.shot_index_and_flags & 255u);

    // Populate +1-padded 65-slot shared tiles
    wg_stu_rgb_conf[lid.x] = vec4<f32>(raw_rgb, flow4.z);
    wg_stu_moments_z[lid.x] = vec4<f32>(mu1, mu2, var_init, depth_m);
    wg_stu_normal_flow[lid.x] = vec4<f32>(card_n, shot_id_f);
    if (lid.x == 0u) {
        wg_stu_rgb_conf[64u] = vec4<f32>(raw_rgb, flow4.z);
        wg_stu_moments_z[64u] = vec4<f32>(mu1, mu2, var_init, depth_m);
        wg_stu_normal_flow[64u] = vec4<f32>(card_n, shot_id_f);
        wg_stu_dwt_reduce[64u] = vec4<f32>(0.0);
    }
    workgroupBarrier();

    // Multi-level SVGF A-Trous variance-guided spatial wavelet filter in +1-padded tile
    let atrous_passes = stu_gqc_atrous_passes();
    let phi_luma = max(stu_u.svgf_bokeh_optics.y, 0.25);

    for (var a_step: u32 = 0u; a_step < atrous_passes; a_step = a_step + 1u) {
        let step_px = i32(1u << min(a_step, 2u));
        let c_rgb = wg_stu_rgb_conf[lid.x].xyz;
        let c_mom = wg_stu_moments_z[lid.x];
        let c_nf = wg_stu_normal_flow[lid.x];
        let sigma_y = max(phi_luma * sqrt(max(c_mom.z, 1.0e-5)), 1.0e-3);

        var acc_rgb = vec3<f32>(0.0);
        var acc_var: f32 = 0.0;
        var acc_w: f32 = 0.0;

        for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
            let wy = select(0.25, 0.5, dy == 0);
            let ny = u32(clamp(i32(ty) + dy * step_px, 0, 7));
            for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
                let wx = select(0.25, 0.5, dx == 0);
                let nx = u32(clamp(i32(tx) + dx * step_px, 0, 7));
                let nbr_i = (ny << 3u) | nx;

                let t_rgb = wg_stu_rgb_conf[nbr_i].xyz;
                let t_mom = wg_stu_moments_z[nbr_i];
                let t_nf = wg_stu_normal_flow[nbr_i];

                let w_edge = stu13_svgf_aov_edge_stopping_weight(
                    vec3<f32>(c_rgb.x, c_mom.x, c_rgb.z),
                    vec3<f32>(t_rgb.x, t_mom.x, t_rgb.z),
                    c_nf.xyz,
                    t_nf.xyz,
                    c_mom.w - t_mom.w,
                    sigma_y
                );
                let same_shot = abs(c_nf.w - t_nf.w) < 0.5;
                let w_tot = select(0.0, wx * wy * w_edge, same_shot);
                acc_rgb = acc_rgb + t_rgb * w_tot;
                acc_var = acc_var + t_mom.z * w_tot * w_tot;
                acc_w = acc_w + w_tot;
            }
        }

        let inv_w = 1.0 / max(acc_w, 1.0e-5);
        let filt_rgb = acc_rgb * inv_w;
        let filt_var = max(acc_var * inv_w * inv_w, 1.0e-6);
        let filt_mu1 = stu_gqc_bt2020_luma(filt_rgb);

        workgroupBarrier();
        wg_stu_rgb_conf[lid.x] = vec4<f32>(filt_rgb, flow4.z);
        wg_stu_moments_z[lid.x] = vec4<f32>(filt_mu1, c_mom.y, filt_var, c_mom.w);
        if (lid.x == 0u) {
            wg_stu_rgb_conf[64u] = vec4<f32>(filt_rgb, flow4.z);
            wg_stu_moments_z[64u] = vec4<f32>(filt_mu1, c_mom.y, filt_var, c_mom.w);
        }
        workgroupBarrier();
    }

    let svgf_rgb = wg_stu_rgb_conf[lid.x].xyz;
    let svgf_var = wg_stu_moments_z[lid.x].z;

    // Cooperative 64-lane Oklab cross-shot mean & variance reduction
    let shot_lab = linear_srgb_to_oklab(max(svgf_rgb, vec3<f32>(1.0e-5)));
    wg_stu_dwt_reduce[lid.x] = vec4<f32>(shot_lab, shot_lab.x * shot_lab.x);
    workgroupBarrier();

    for (var r_stride: u32 = 32u; r_stride > 0u; r_stride = r_stride >> 1u) {
        var sum_lab: vec4<f32> = wg_stu_dwt_reduce[lid.x];
        if (lid.x < r_stride) {
            sum_lab = sum_lab + wg_stu_dwt_reduce[lid.x + r_stride];
        }
        workgroupBarrier();
        if (lid.x < r_stride) {
            wg_stu_dwt_reduce[lid.x] = sum_lab;
        }
        workgroupBarrier();
    }

    let tile_mean_lab = wg_stu_dwt_reduce[0u].xyz * (1.0 / 64.0);
    let tile_std_l = sqrt(max(wg_stu_dwt_reduce[0u].w * (1.0 / 64.0) - tile_mean_lab.x * tile_mean_lab.x, 1.0e-4));
    let tile_std_lab = vec3<f32>(tile_std_l, 0.08, 0.08);

    let per_pkt = (stu_u.dispatch_flags.w & 2u) != 0u;
    let pkt_arch = (guide.shot_index_and_flags >> 16u) % 14u;
    let req_arch = stu_u.dispatch_flags.x;
    let base_arch = select(req_arch, safe_idx % 14u, req_arch >= 14u);
    let arch_id = select(base_arch, pkt_arch, per_pkt);

    let eval_res = stu_gqc_evaluate_core(
        uv,
        pixel_xy,
        lambdas_nm,
        wave,
        guide,
        has_wave,
        arch_id,
        tile_mean_lab,
        tile_std_lab,
        true
    );

    // 2D Haar DWT Anchor92 watermark embed & blind extraction inside +1-padded 8x8 tile
    let graded_rgb = mix(eval_res.graded_rgb_y.xyz, svgf_rgb, 0.18);
    wg_stu_rgb_conf[lid.x] = vec4<f32>(graded_rgb, 1.0);
    if (lid.x == 0u) {
        wg_stu_rgb_conf[64u] = vec4<f32>(0.0);
    }
    workgroupBarrier();

    let bx = tx >> 1u;
    let by = ty >> 1u;
    let block_id = by * 4u + bx;
    let corner_idx = ((ty & 6u) << 3u) | (tx & 6u);

    let p00 = wg_stu_rgb_conf[corner_idx].xyz;
    let p10 = wg_stu_rgb_conf[corner_idx + 1u].xyz;
    let p01 = wg_stu_rgb_conf[corner_idx + 8u].xyz;
    let p11 = wg_stu_rgb_conf[corner_idx + 9u].xyz;

    let global_block_idx = ((gid.x >> 6u) * 16u) + block_id;
    let bit_pos = global_block_idx & 63u;
    let p_word = select(stu_u.anchor92_payload_and_flags.x, stu_u.anchor92_payload_and_flags.y, bit_pos >= 32u);
    let p_bit = ((p_word >> (bit_pos & 31u)) & 1u) != 0u;
    let chip = select(1.0, -1.0, ((global_block_idx * 0x9E3779B9u) & 4u) != 0u);
    let signed_bit_pm1 = select(-1.0, 1.0, p_bit) * chip;
    let wm_strength = clamp(stu_u.harding_qc_dwt_strength.z, 0.0005, 0.008);

    // Forward 2D Haar DWT subbands (LL, LH, HL, HH) and Anchor92 LH modulation via stu28
    let row0_y = 0.5 * (stu_gqc_bt2020_luma(p00) + stu_gqc_bt2020_luma(p10));
    let row1_y = 0.5 * (stu_gqc_bt2020_luma(p01) + stu_gqc_bt2020_luma(p11));
    let wm_rows = stu28_c2pa_dwt_haar_watermark_embed(vec2<f32>(row0_y, row1_y), signed_bit_pm1, wm_strength);
    let delta_top = wm_rows.x - row0_y;
    let delta_bot = wm_rows.y - row1_y;

    let q_is_bot = (ty & 1u) != 0u;
    let q_is_right = (tx & 1u) != 0u;
    let q_delta = select(delta_top, delta_bot, q_is_bot);
    let p_self = select(select(p00, p10, q_is_right), select(p01, p11, q_is_right), q_is_bot);
    let wm_self = select(p_self, max(p_self + vec3<f32>(q_delta), vec3<f32>(0.0)), eval_res.sanctuary_redacted == 0u);
    workgroupBarrier();

    wg_stu_rgb_conf[lid.x] = vec4<f32>(wm_self, 1.0);
    workgroupBarrier();

    // Blind 2D Haar DWT LH subband extraction & correlation verification
    let w00 = stu_gqc_bt2020_luma(wg_stu_rgb_conf[corner_idx].xyz);
    let w10 = stu_gqc_bt2020_luma(wg_stu_rgb_conf[corner_idx + 1u].xyz);
    let w01 = stu_gqc_bt2020_luma(wg_stu_rgb_conf[corner_idx + 8u].xyz);
    let w11 = stu_gqc_bt2020_luma(wg_stu_rgb_conf[corner_idx + 9u].xyz);
    let ext_lh = (w00 + w10) - (w01 + w11);
    let dwt_corr = ext_lh * signed_bit_pm1;

    let use_kulisch = ENABLE_KULISCH_DETERMINISM || (ASSURANCE_CLASS >= 3u) || (ANVIL_HW_PROFILE >= 4u);
    wg_stu_dwt_reduce[lid.x] = vec4<f32>(dwt_corr, abs(ext_lh), svgf_var, 0.0);
    workgroupBarrier();

    var kulisch_sum: f32 = 0.0;
    var kulisch_var: f32 = 0.0;
    if (lid.x == 0u) {
        var acc_c: f32 = 0.0;
        var comp_c: f32 = 0.0;
        var acc_v: f32 = 0.0;
        for (var k_i: u32 = 0u; k_i < 64u; k_i = k_i + 1u) {
            let x_c = wg_stu_dwt_reduce[k_i].x;
            let t_c = acc_c + x_c;
            comp_c = comp_c + select((x_c - t_c) + acc_c, (acc_c - t_c) + x_c, abs(acc_c) >= abs(x_c));
            acc_c = t_c;
            acc_v = acc_v + wg_stu_dwt_reduce[k_i].z;
        }
        kulisch_sum = acc_c + comp_c;
        kulisch_var = acc_v;
    }
    workgroupBarrier();

    for (var d_stride: u32 = 32u; d_stride > 0u; d_stride = d_stride >> 1u) {
        var sum_d: vec4<f32> = wg_stu_dwt_reduce[lid.x];
        if (lid.x < d_stride) {
            sum_d = sum_d + wg_stu_dwt_reduce[lid.x + d_stride];
        }
        workgroupBarrier();
        if (lid.x < d_stride) {
            wg_stu_dwt_reduce[lid.x] = sum_d;
        }
        workgroupBarrier();
    }
    if (lid.x == 0u) {
        let chosen_corr = select(wg_stu_dwt_reduce[0u].x, kulisch_sum, use_kulisch);
        let chosen_var = select(wg_stu_dwt_reduce[0u].z, kulisch_var, use_kulisch);
        wg_stu_dwt_reduce[64u] = vec4<f32>(chosen_corr, chosen_var, 0.0, 0.0);
    }
    workgroupBarrier();

    let tile_dwt_corr = select(wg_stu_dwt_reduce[64u].x * (1.0 / 64.0), 0.0, eval_res.sanctuary_redacted != 0u);

    if (lane_valid && (gid.x < out_emf_len)) {
        let sink_flux = emf_collapse_ecological_band_flux16(eval_res.rad4, lambdas_nm, 1.0);
        let sink_metric = select(
            eval_res.graded_rgb_y.w,
            dot(sink_flux.uv_par_nir_lwir_wm2, vec4<f32>(0.25)) * 1.0e-3,
            EMF_OUTPUT_SINK_MODE == 1u
        );
        var out_emf_rec: Emf64WaveAtom;
        out_emf_rec.stokes_i = max(eval_res.rad4, vec4<f32>(0.0));
        out_emf_rec.stokes_q = vec4<f32>(eval_res.stokes_quv_dolp.x);
        out_emf_rec.stokes_u = vec4<f32>(eval_res.stokes_quv_dolp.y);
        out_emf_rec.log_lambda_stokes_v = vec4<f32>(
            log(max(lambdas_nm.x, 1.0)),
            eval_res.ciede_scope4.x,
            sink_metric + f32(ASSURANCE_CLASS) * 1.0e-4,
            eval_res.stokes_quv_dolp.z
        );
        stu_out_emf[gid.x] = out_emf_rec;
    }

    if (lane_valid && (gid.x < out_qc_len)) {
        var out_qc_rec: StuGradeQcReport64;
        out_qc_rec.denoised_rgb_var = vec4<f32>(wm_self, svgf_var);
        out_qc_rec.flow_salience_state = eval_res.flow_salience4;
        out_qc_rec.ciede_scope_metrics = eval_res.ciede_scope4;
        out_qc_rec.qc_harding_dwt = vec4<f32>(
            eval_res.graded_rgb_y.w,
            eval_res.qc_dwt4.x,
            eval_res.qc_dwt4.y,
            tile_dwt_corr
        );
        stu_out_qc[gid.x] = out_qc_rec;
    }
}

// ============================================================================
// STAGE 2 (@vertex): Zero-VBO 3-vertex fullscreen triangle.
// ============================================================================

@vertex
fn vs_stu_grade_qc_fullscreen(@builtin(vertex_index) vid: u32) -> StuGradeQcVsOut {
    var vs_out: StuGradeQcVsOut;
    vs_out.pos = vec4<f32>(fullscreen_triangle_ndc(vid), 0.0, 1.0);
    vs_out.uv = fullscreen_triangle_uv(vid);
    return vs_out;
}

// ============================================================================
// STAGE 3 (@fragment): Unconditional fwidth Analytical AA + All 14 STU-15..28
// Lenses (SVGF, Flow, ACES/CDL/LUT, Reinhard-Oklab, CIEDE2000 Scopes, 9:16
// Salience Reframe, BT.1702 Harding Clamp, 2D Haar DWT Anchor92) + IGN Dither.
// Strictly never references var<storage, read_write> or var<workgroup> for H0 WebGL2 parity.
// ============================================================================

@fragment
fn fs_stu_grade_qc_present(vs_in: StuGradeQcVsOut) -> @location(0) vec4<f32> {
    let res = max(stu_u.resolution_frame_dither.xy, vec2<f32>(1.0));
    let frame_idx = u32(max(round(stu_u.resolution_frame_dither.z), 0.0));
    let dither_gain = clamp(stu_u.resolution_frame_dither.w, 0.0, 2.0);
    let aspect = res.x / res.y;
    let p_screen = vec2<f32>((vs_in.uv.x * 2.0 - 1.0) * aspect, 1.0 - vs_in.uv.y * 2.0);

    let in_emf_len = arrayLength(&stu_incident_emf);
    let guide_len = arrayLength(&stu_previs_guides);
    let has_wave = in_emf_len > 0u;
    let slot_idx = u32(clamp(floor(vs_in.uv.x * 14.0), 0.0, 13.0));

    var wave: Emf64WaveAtom;
    if (has_wave) {
        wave = stu_incident_emf[min(slot_idx, in_emf_len - 1u)];
    } else {
        wave.stokes_i = vec4<f32>(1.08, 1.16, 1.12, 0.96);
    }

    var guide: PrevisGuidePacket64;
    if (guide_len > 0u) {
        guide = stu_previs_guides[min(slot_idx, guide_len - 1u)];
    } else {
        guide.focal_mm_tstop_shutter = vec4<f32>(50.0, 2.8, 180.0, 1.0);
        guide.line_of_action_axis = vec4<f32>(0.0, 0.0, 1.0, 1.0);
        guide.prev_cam_enu_delta = vec4<f32>(0.02, -0.01, 0.0, 0.0);
    }

    let req_arch = stu_u.dispatch_flags.x;
    let arch_id = select(req_arch, 14u, req_arch >= 14u);
    let lens_mode = select(stu_u.dispatch_flags.y, RENDER_LENS_MODE, RENDER_LENS_MODE != 0u);
    let lambdas_nm = emf_stratified_hero_wavelengths4(
        EMF_STANDPOINT_PHOTOPIC_CIE1931,
        vs_in.pos.xy,
        f32(frame_idx & 63u),
        select(0.0, 0.35, ANVIL_HW_PROFILE >= 3u)
    );

    let eval_res = stu_gqc_evaluate_core(
        vs_in.uv,
        vs_in.pos.xy,
        lambdas_nm,
        wave,
        guide,
        has_wave,
        arch_id,
        stu_u.shot_mean_lab_blend.xyz,
        vec3<f32>(0.18, 0.06, 0.06),
        false
    );

    // Unconditional fwidth / dpdx / dpdy analytical AA computed BEFORE any branching!
    let graticule_aa = aa_pristine_grid2d(vs_in.uv * vec2<f32>(16.0, 9.0), vec2<f32>(0.014, 0.014));
    let crop_center_x = eval_res.flow_salience4.w;
    let half_9_16 = 0.5 * (81.0 / 256.0);
    let sd_crop_9_16 = max(abs(vs_in.uv.x - crop_center_x) - half_9_16, abs(vs_in.uv.y - 0.5) - 0.46);
    let crop_frame_aa = aa_sdf_stroke(sd_crop_9_16, 0.0028);
    let crop_outside_fade = aa_sdf_coverage(-sd_crop_9_16);
    let wipe_bar_aa = aa_sdf_stroke(vs_in.uv.x - clamp(stu_u.hdr_salience_wipe.w, 0.02, 0.98), 0.0024);

    let scope_p = p_screen - vec2<f32>(0.55 * aspect, -0.45);
    let sd_scope_ring = length(scope_p) - 0.24;
    let scope_cov_aa = aa_sdf_coverage(sd_scope_ring);
    let scope_rim_aa = aa_sdf_stroke(sd_scope_ring, 0.003);
    let de_iso_aa = aa_isoline_rings(eval_res.ciede_scope4.x * 0.5, 1.0, 1.2);
    let ire_ticks_aa = aa_isoline_rings(eval_res.ciede_scope4.w * 0.1, 1.0, 1.15);
    let dwt_grid_aa = aa_pristine_grid2d(vs_in.pos.xy * 0.5, vec2<f32>(0.04, 0.04));

    let luma_grad_dx = dpdx(eval_res.graded_rgb_y.w);
    let luma_grad_dy = dpdy(eval_res.graded_rgb_y.w);
    let edge_fw = max(fwidth(eval_res.graded_rgb_y.w), 1.0e-5);
    let edge_energy = clamp(sqrt(luma_grad_dx * luma_grad_dx + luma_grad_dy * luma_grad_dy) * 18.0 + edge_fw * 4.0, 0.0, 1.0);

    var canvas_rgb = eval_res.graded_rgb_y.xyz;

    if (lens_mode == 1u) {
        // STU-13 / STU-18 / STU-19: SVGF variance & dense optical flow quiver lens
        let flow_col = oklab_mix_linear(
            vec3<f32>(0.08, 0.22, 0.58),
            vec3<f32>(0.16, 0.94, 0.72),
            clamp(length(eval_res.flow_salience4.xy) * 0.12, 0.0, 1.0)
        );
        let var_heat = emf_thermal_ironbow_linear(clamp(eval_res.raw_rgb_var.w * 24.0, 0.0, 1.0));
        canvas_rgb = mix(flow_col, var_heat, 0.45) + vec3<f32>(0.18, 0.42, 0.56) * edge_energy * 0.25;
    } else if (lens_mode == 2u) {
        // STU-15 / STU-16 / STU-17: 2.5D Deep EXR, Anamorphic Bokeh & Halation lens
        canvas_rgb = eval_res.raw_rgb_var.xyz + vec3<f32>(0.12, 0.44, 0.86) * edge_energy * 0.22;
    } else if (lens_mode == 3u) {
        // STU-20 / STU-21 / STU-25: ACEScg CDL + Reinhard-Oklab Cross-Shot A/B Wipe
        let ab = stu25_counterfactual_branch_ab_wipe(
            eval_res.raw_rgb_var.xyz,
            eval_res.graded_rgb_y.xyz,
            vs_in.uv,
            stu_u.hdr_salience_wipe.w
        );
        canvas_rgb = mix(ab, vec3<f32>(0.96, 0.90, 0.72), wipe_bar_aa * 0.85);
    } else if (lens_mode == 4u) {
        // STU-26: CIEDE2000 Delta-E00 Heatmap + CIE 1931 xy / IRE Waveform Scope HUD
        let de_heat = emf_thermal_ironbow_linear(clamp(eval_res.ciede_scope4.x * 0.08, 0.0, 1.0));
        let cie_dot = exp(-dot(eval_res.ciede_scope4.yz - (scope_p * 2.2 + vec2<f32>(0.33, 0.33)), eval_res.ciede_scope4.yz - (scope_p * 2.2 + vec2<f32>(0.33, 0.33))) * 120.0);
        let scope_bg = mix(vec3<f32>(0.02, 0.04, 0.07), vec3<f32>(0.12, 0.88, 0.62), cie_dot) + vec3<f32>(0.15, 0.35, 0.45) * ire_ticks_aa * 0.35;
        canvas_rgb = mix(de_heat * (0.82 + 0.18 * de_iso_aa), scope_bg, scope_cov_aa);
    } else if (lens_mode == 5u) {
        // STU-24: Critically-Damped 9:16 Salience Auto-Reframe Crop Viewfinder
        canvas_rgb = mix(eval_res.graded_rgb_y.xyz * 0.32, eval_res.graded_rgb_y.xyz, crop_outside_fade);
        canvas_rgb = mix(canvas_rgb, vec3<f32>(0.98, 0.78, 0.22), crop_frame_aa * 0.90);
    } else if (lens_mode == 6u) {
        // STU-27: BT.1702 Harding Flash Duty-of-Care & NaN/Freeze Audit Overlay
        let safe_tint = mix(vec3<f32>(0.08, 0.86, 0.46), vec3<f32>(0.98, 0.18, 0.22), eval_res.qc_dwt4.x);
        let ire_trace = eval_res.graded_rgb_y.xyz * (0.75 + 0.25 * ire_ticks_aa);
        canvas_rgb = mix(ire_trace, safe_tint, 0.28 + 0.45 * eval_res.qc_dwt4.y);
    } else if (lens_mode >= 7u) {
        // STU-28: 2D Haar DWT Anchor92 Watermark Subband & Schema-134 Audit Overlay
        var wave_smp: EmfWaveSample;
        wave_smp.radiance4 = eval_res.rad4;
        wave_smp.stokes_quv = eval_res.stokes_quv_dolp.xyz;
        wave_smp.kelvin_hint = 6500.0;
        wave_smp.band_mask = EMF_BAND_ALL_BIOPHYSICAL;
        wave_smp.source_class = EMF_SRC_CALIBRATED_MEASUREMENT;
        let audit_rgb = emf_project_standpoint_linear_srgb(
            wave_smp,
            lambdas_nm,
            EMF_STANDPOINT_SCHEMA134_AUDIT,
            dwt_grid_aa
        );
        let dwt_boost = clamp(eval_res.qc_dwt4.z * 180.0, 0.0, 1.0);
        canvas_rgb = mix(audit_rgb, vec3<f32>(0.18, 0.92, 0.86) * dwt_boost, dwt_grid_aa * 0.48 + 0.22);
    }

    // Subtle QC reticle & scope accents across all lenses
    let hud_accent = crop_frame_aa * 0.28 + scope_rim_aa * 0.35 + graticule_aa * 0.06 + wipe_bar_aa * 0.18;
    let composited = mix(canvas_rgb, vec3<f32>(0.76, 0.88, 0.96), clamp(hud_accent, 0.0, 0.85));
    let safe_composited = select(composited, vec3<f32>(0.045), eval_res.sanctuary_redacted != 0u);

    let graded = grade_oklab_perceptual(
        max(safe_composited, vec3<f32>(1.0e-5)),
        stu_u.time_exposure_grade.y,
        stu_u.time_exposure_grade.z,
        stu_u.time_exposure_grade.w
    );
    let tonemap_mode = stu_u.dispatch_flags.z & 3u;
    let mapped = stu_gqc_tonemap_curve(graded, tonemap_mode, 0.0);
    let encode_srgb = (COLOR_OUTPUT_ENCODING == 0u) || (COLOR_OUTPUT_ENCODING == 2u);
    let encoded = select(mapped, linear_to_srgb_exact(mapped), encode_srgb);

    let dither_tri = stu_gqc_ign_dither_triangle(vs_in.pos.xy, frame_idx);
    let dither_amp = dither_gain / 255.0;
    let dither_rgb = vec3<f32>(dither_tri, -dither_tri * 0.85, dither_tri * 0.92) * dither_amp;
    return vec4<f32>(clamp(encoded + dither_rgb, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
