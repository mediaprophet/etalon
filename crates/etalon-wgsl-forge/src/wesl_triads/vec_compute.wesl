// Etalon WESL SOTA Three-Stage GPU Kernel Triad (`etalon::triads::vec_compute`)
// WP-R6-04: 100% of VEC-01..24 (Full-GPU Compute Vector, Vello-Class Path Flattening,
// Prefix-Sum Tile Binning in +1-Padded 65-Slot Workgroup Memory, Analytic Area Winding,
// SDF CSG Booleans, Oklab/Spectral Coons Gradients, 32-Script MSDF Median-of-3 Glyph Atlas,
// Story Data Charts, 16-bit HDR Overlays, CMYK TAC<=300% GCR Proofing & Epistemic Citation Aura)
// across Compute (@workgroup_size(64, 1, 1)), Fullscreen Triangle Vertex, and Analytical AA/IGN Fragment.
//
// Standard: STD-ETALON-WESL-SOTA-2026-12-12
// Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.

import etalon::anvil::overrides;
import etalon::std::containers::{
    Emf64WaveAtom,
    BifurcationContext16
};
import etalon::std::{
    math,
    color,
    noise,
    sdf_aa,
    emf_core,
    emf_observer
};
import etalon::domain::vector;

const VEC_COMP_TILE_CAP: u32 = 65u;
const VEC_COMP_GL_PT: f32 = 0.28867513;

// 160-byte (10 x vec4) 16-byte-aligned uniform block (zero unpadded vec3 traps).
struct VecComputeTriadUniforms {
    // [viewport_width_px, viewport_height_px, frame_index, dither_gain]
    resolution_frame_dither: vec4<f32>,
    // [time_s, exposure_ev, oklab_contrast, oklab_chroma]
    time_exposure_grade: vec4<f32>,
    // [pan_x, pan_y, zoom_scale, wang_tolerance_px]
    canvas_pan_zoom_tol: vec4<f32>,
    // [clip_min_x, clip_min_y, clip_max_x, clip_max_y]
    clip_bounds_rect: vec4<f32>,
    // [cubic_p0_x, cubic_p0_y, cubic_p1_x, cubic_p1_y]
    bezier_ctrl_p0_p1: vec4<f32>,
    // [cubic_p2_x, cubic_p2_y, cubic_p3_x, cubic_p3_y]
    bezier_ctrl_p2_p3: vec4<f32>,
    // [msdf_px_range, script_id_0_31, karaoke_progress01, cmyk_max_tac]
    glyph_script_karaoke_tac: vec4<f32>,
    // [gcr_strength01, halftone_lpi, stroke_width_px, glass_corner_r]
    print_stroke_glass_params: vec4<f32>,
    // [chart_domain_min, chart_domain_max, scroll_target01, icon_torus_ratio]
    chart_scroll_icon_params: vec4<f32>,
    // [archetype_selector_0_24, lens_mode_0_7, tonemap_epistemic_flags, dispatch_sanctuary_flags]
    dispatch_flags: vec4<u32>,
};

// 64-byte (4 x vec4) 16-byte-aligned vector path primitive input atom (zero vec3 traps).
struct VecPathPrimitive64 {
    // [p0_x, p0_y, p1_x, p1_y]
    anchor_ctrl_a: vec4<f32>,
    // [p2_x, p2_y, p3_x, p3_y]
    ctrl_b_anchor_b: vec4<f32>,
    // [fill_r_lin, fill_g_lin, fill_b_lin, stroke_px_or_alpha]
    color_stroke_rgba: vec4<f32>,
    // [path_id_tag, script_or_chart_mode, epistemic_flags, blend_csg_flags]
    path_tag_u32: vec4<u32>,
};

// 64-byte (4 x vec4) 16-byte-aligned PTCL compute tile & proofing output record (zero vec3 traps).
struct VecTileCommandRecord64 {
    // [bbox_min_x, bbox_min_y, bbox_max_x, bbox_max_y]
    clipped_bbox_rect: vec4<f32>,
    // [analytic_coverage, signed_winding, cmyk_tac_sum, sdf_csg_dist]
    raster_coverage_tac: vec4<f32>,
    // [cmyk_c, cmyk_m, cmyk_y, cmyk_k]
    cmyk_gcr_plates: vec4<f32>,
    // [tile_bin_coord, prefix_sum_offset, wang_segment_count, ptcl_cmd_word]
    bin_prefix_ptcl_u32: vec4<u32>,
};

struct VecComputeVsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

// Pure vec4/scalar evaluation helpers (zero vec3 alignment hazards).
struct VecMsdfSample {
    msdf_rgb_pad: vec4<f32>,
    med_cov_grad_pad: vec4<f32>,
};

struct VecCmykGcrProof {
    cmyk_plates: vec4<f32>,
    softproof_rgb_tac: vec4<f32>,
    overflow_flags: vec4<u32>,
};

struct VecBezierFlattenResult {
    bbox_rect: vec4<f32>,
    winding_cov_arc_segs: vec4<f32>,
    seg_count: u32,
};

struct VecComputeEval {
    rad4: vec4<f32>,
    stokes_quv_dolp: vec4<f32>,
    hdr_vector_rgba: vec4<f32>,
    oklab_patch_rgb_d: vec4<f32>,
    cmyk_plates: vec4<f32>,
    proof_rgb_tac: vec4<f32>,
    msdf_rgb_med: vec4<f32>,
    charts_rib_choro_axis: vec4<f32>,
    diegetic_rig_spring: vec4<f32>,
    csg_icon_aura_rgba: vec4<f32>,
    bbox_clipped: vec4<f32>,
    winding_arc_tile_segs: vec4<f32>,
    tile_bin_idx: u32,
    wang_segments: u32,
    epistemic_primary: u32,
    sanctuary_redacted: u32,
};

@group(0) @binding(0) var<uniform> vec_u: VecComputeTriadUniforms;
@group(0) @binding(1) var<storage, read> vec_primitives_in: array<VecPathPrimitive64>;
@group(0) @binding(2) var<storage, read> vec_incident_emf: array<Emf64WaveAtom>;
@group(0) @binding(3) var<storage, read> vec_bifurcation_ctx: array<BifurcationContext16>;
@group(0) @binding(4) var<storage, read_write> vec_out_emf: array<Emf64WaveAtom>;
@group(0) @binding(5) var<storage, read_write> vec_out_tile_cmds: array<VecTileCommandRecord64>;
@group(0) @binding(6) var<storage, read_write> vec_out_bifurcation: array<BifurcationContext16>;

// +1-padded 64-lane workgroup shared-memory tiles (64 + 1 = 65) eliminating shared bank conflicts.
// Strictly accessed ONLY inside @compute fn cs_vec_compute_dispatch.
var<workgroup> wg_vec_seg_counts: array<u32, 65>;
var<workgroup> wg_vec_prefix_scan: array<u32, 65>;
var<workgroup> wg_vec_bbox_xyzw: array<vec4<f32>, 65>;
var<workgroup> wg_vec_rad4: array<vec4<f32>, 65>;
var<workgroup> wg_vec_tile_meta: array<u32, 65>;

// ============================================================================
// ANVIL_HW_PROFILE (H5..H0) Explicit Hardware-Tier Scaling
// ============================================================================

fn vec_comp_wang_segment_cap() -> u32 {
    var seg_cap: u32 = 2u;
    if (ANVIL_HW_PROFILE >= 5u) {
        seg_cap = 32u;
    } else if (ANVIL_HW_PROFILE == 4u) {
        seg_cap = 24u;
    } else if (ANVIL_HW_PROFILE == 3u) {
        seg_cap = 16u;
    } else if (ANVIL_HW_PROFILE == 2u) {
        seg_cap = 8u;
    } else if (ANVIL_HW_PROFILE == 1u) {
        seg_cap = 4u;
    }
    let tier_scaled = select(seg_cap, max(seg_cap >> 1u, 2u), FIDELITY_TIER <= 1u);
    return clamp(min(tier_scaled, max(MAX_VOLUMETRIC_STEPS, 2u)), 2u, 48u);
}

fn vec_comp_icon_raymarch_steps() -> u32 {
    var steps: u32 = 4u;
    if (ANVIL_HW_PROFILE >= 5u) {
        steps = 48u;
    } else if (ANVIL_HW_PROFILE == 4u) {
        steps = 32u;
    } else if (ANVIL_HW_PROFILE == 3u) {
        steps = 24u;
    } else if (ANVIL_HW_PROFILE == 2u) {
        steps = 12u;
    } else if (ANVIL_HW_PROFILE == 1u) {
        steps = 8u;
    }
    let tier_scaled = select(steps, max(steps >> 1u, 4u), FIDELITY_TIER <= 1u);
    return clamp(min(tier_scaled, max(MAX_VOLUMETRIC_STEPS, 4u)), 4u, 64u);
}

fn vec_comp_tile_pixel_size() -> u32 {
    if (ANVIL_HW_PROFILE >= 2u) {
        return 16u;
    }
    return 8u;
}

fn vec_comp_noise_octaves() -> u32 {
    if (ANVIL_HW_PROFILE >= 5u) {
        return 5u;
    }
    if (ANVIL_HW_PROFILE == 4u) {
        return 4u;
    }
    if (ANVIL_HW_PROFILE >= 2u) {
        return 3u;
    }
    return 2u;
}

// ============================================================================
// Derivative-Free Core Helpers (Compute-Safe & Fragment-Safe)
// ============================================================================

fn vec_comp_safe_atan2(y_val: f32, x_val: f32) -> f32 {
    let tiny_x = select(-1.0e-6, 1.0e-6, x_val >= 0.0);
    let safe_x = select(x_val, tiny_x, abs(x_val) < 1.0e-6);
    return atan2(y_val, safe_x);
}

fn vec_comp_ign_dither_triangle(pixel_xy: vec2<f32>, frame_idx: u32) -> f32 {
    let phase0 = f32(frame_idx & 63u);
    let phase1 = f32((frame_idx + 13u) & 63u);
    let n0 = ign_noise(pixel_xy, phase0);
    let n1 = ign_noise(pixel_xy + vec2<f32>(17.0, 31.0), phase1);
    return n0 + n1 - 1.0;
}

fn vec_comp_tonemap_curve(linear_rgb: vec3<f32>, curve_id: u32, exposure_ev: f32) -> vec3<f32> {
    let exposed = max(linear_rgb, vec3<f32>(0.0)) * exp2(clamp(exposure_ev, -10.0, 10.0));
    let agx = tonemap_agx_punchy(exposed);
    let aces = tonemap_aces_filmic_hill(exposed);
    let pbr_n = tonemap_pbr_neutral_branchless(exposed);
    let c01 = select(agx, aces, curve_id == 1u);
    return select(c01, pbr_n, curve_id == 2u);
}

fn vec_comp_sd_rounded_box2(p: vec2<f32>, half_ext: vec2<f32>, corner_r: f32) -> f32 {
    let r = clamp(corner_r, 0.0, min(half_ext.x, half_ext.y));
    let q = abs(p) - max(half_ext - vec2<f32>(r), vec2<f32>(0.0));
    return length(max(q, vec2<f32>(0.0))) + min(max(q.x, q.y), 0.0) - r;
}

fn vec_comp_sd_capsule2(pt: vec2<f32>, seg_a: vec2<f32>, seg_b: vec2<f32>, rad_a: f32, rad_b: f32) -> f32 {
    let pa = pt - seg_a;
    let ba = seg_b - seg_a;
    let h = clamp(dot(pa, ba) / max(dot(ba, ba), 1.0e-6), 0.0, 1.0);
    let radius = mix(rad_a, rad_b, h);
    return length(pa - ba * h) - max(radius, 0.002);
}

// Analytical SDF CSG boolean combination (smooth union, subtraction & intersection).
fn vec_comp_csg_badge_sdf(p: vec2<f32>, time_s: f32, smooth_k: f32) -> f32 {
    let box_d = vec_comp_sd_rounded_box2(p, vec2<f32>(0.24, 0.16), 0.045);
    let orb_shift = vec2<f32>(0.14 * cos(time_s * 0.7), 0.06 * sin(time_s * 0.9));
    let orb_d = length(p - orb_shift) - 0.125;
    let cutout_d = length(p + vec2<f32>(0.12, -0.02)) - 0.068;
    let lens_d = length(p - vec2<f32>(0.0, 0.02)) - 0.19;
    let fused = smin_cubic(box_d, orb_d, smooth_k);
    let carved = smax_cubic(fused, -cutout_d, smooth_k * 0.5);
    return smax_cubic(carved, lens_d - 0.08, smooth_k * 0.35);
}

// Vello-class analytic subpixel trapezoidal signed-area coverage over unit pixel cell [-0.5, +0.5]^2.
// Strictly derivative-free so it executes identically in @compute and @fragment.
fn vec_comp_segment_signed_area(pixel_center_px: vec2<f32>, seg_a_px: vec2<f32>, seg_b_px: vec2<f32>) -> f32 {
    let p0 = seg_a_px - pixel_center_px;
    let p1 = seg_b_px - pixel_center_px;
    let y0 = clamp(p0.y, -0.5, 0.5);
    let y1 = clamp(p1.y, -0.5, 0.5);
    let dy = y1 - y0;
    let full_dy = p1.y - p0.y;
    let safe_dy = select(full_dy, select(-1.0e-5, 1.0e-5, full_dy >= 0.0), abs(full_dy) < 1.0e-5);
    let y_mid = 0.5 * (y0 + y1);
    let g_off = VEC_COMP_GL_PT * dy;
    let t_a = clamp(((y_mid - g_off) - p0.y) / safe_dy, 0.0, 1.0);
    let t_b = clamp(((y_mid + g_off) - p0.y) / safe_dy, 0.0, 1.0);
    let x_a = mix(p0.x, p1.x, t_a);
    let x_b = mix(p0.x, p1.x, t_b);
    let cov_a = clamp(0.5 - x_a, 0.0, 1.0);
    let cov_b = clamp(0.5 - x_b, 0.0, 1.0);
    return dy * 0.5 * (cov_a + cov_b);
}

// VEC-01 / VEC-03 / VEC-06: Wang cubic subdivision + Euler cubic flattening + analytic winding.
fn vec_comp_cubic_flattening_and_winding(
    p0_uv: vec2<f32>,
    p1_uv: vec2<f32>,
    p2_uv: vec2<f32>,
    p3_uv: vec2<f32>,
    sample_uv: vec2<f32>,
    viewport_wh: vec2<f32>,
    tol_px: f32,
    even_odd: bool
) -> VecBezierFlattenResult {
    let inv_tol = 1.0 / max(tol_px, 0.125);
    let p0_px = p0_uv * viewport_wh;
    let p1_px = p1_uv * viewport_wh;
    let p2_px = p2_uv * viewport_wh;
    let p3_px = p3_uv * viewport_wh;

    let wang_raw = vec01_wang_cubic_segments(p0_px, p1_px, p2_px, p3_px, inv_tol);
    let cap = vec_comp_wang_segment_cap();
    let segs = clamp(wang_raw, 1u, cap);
    let inv_s = 1.0 / f32(segs);

    var prev_uv = p0_uv;
    var min_xy = min(p0_uv, p3_uv);
    var max_xy = max(p0_uv, p3_uv);
    var signed_winding: f32 = 0.0;
    var arc_len_px: f32 = 0.0;
    let sample_px = sample_uv * viewport_wh;

    for (var s_i: u32 = 1u; s_i <= segs; s_i = s_i + 1u) {
        let t = f32(s_i) * inv_s;
        let cur_uv = vec03_euler_cubic_eval(p0_uv, p1_uv, p2_uv, p3_uv, t);
        min_xy = min(min_xy, cur_uv);
        max_xy = max(max_xy, cur_uv);
        let a_px = prev_uv * viewport_wh;
        let b_px = cur_uv * viewport_wh;
        arc_len_px = arc_len_px + length(b_px - a_px);
        signed_winding = signed_winding + vec_comp_segment_signed_area(sample_px, a_px, b_px);
        prev_uv = cur_uv;
    }

    // Close cubic chord to baseline to form a bounded region for analytic winding coverage
    let close_base_uv = vec2<f32>(p0_uv.x, p3_uv.y);
    signed_winding = signed_winding + vec_comp_segment_signed_area(sample_px, p3_px, close_base_uv * viewport_wh);
    signed_winding = signed_winding + vec_comp_segment_signed_area(sample_px, close_base_uv * viewport_wh, p0_px);

    let cov = vec06_ptcl_winding_nonzero_alpha(signed_winding, even_odd);

    var out_res: VecBezierFlattenResult;
    out_res.bbox_rect = vec4<f32>(min_xy, max_xy);
    out_res.winding_cov_arc_segs = vec4<f32>(signed_winding, cov, arc_len_px, f32(wang_raw));
    out_res.seg_count = segs;
    return out_res;
}

// VEC-09 / VEC-10 / VEC-17: Procedural 32-script Multi-Channel SDF (MSDF) median-of-3 generator.
// Separates sharp glyph corners across (R, G, B) edge channels so corner intersections remain crisp.
fn vec_comp_eval_32script_msdf(local_uv: vec2<f32>, script_id_f: f32, px_range: f32) -> VecMsdfSample {
    let sid = u32(clamp(round(script_id_f), 0.0, 31.0));
    let family = sid & 7u;
    let variant = (sid >> 3u) & 3u;
    let var_ang = f32(variant) * 0.42 + f32(sid) * 0.13;
    let c = cos(var_ang);
    let s = sin(var_ang);
    let p = vec2<f32>(local_uv.x * c - local_uv.y * s, local_uv.x * s + local_uv.y * c);

    // Channel 0 (Red/Green corner-edge group): primary horizontal crossbar / shirorekha / diacritic bar
    let bar_y = select(0.24, -0.04, (family & 1u) != 0u);
    let sd_bar = vec_comp_sd_capsule2(local_uv, vec2<f32>(-0.26, bar_y), vec2<f32>(0.26, bar_y), 0.052, 0.046);

    // Channel 1 (Green/Blue corner-edge group): vertical stem / cursive hook / frame
    let stem_x = select(-0.18, 0.16, (family & 2u) != 0u);
    let sd_stem = vec_comp_sd_capsule2(local_uv, vec2<f32>(stem_x, -0.28), vec2<f32>(stem_x, 0.28), 0.050, 0.050);

    // Channel 2 (Blue/Red corner-edge group): ring bowl / diagonal stroke / Hangul-CJK radical box
    let sd_ring = abs(length(p - vec2<f32>(0.02, -0.02)) - 0.19) - 0.045;
    let sd_diag = vec_comp_sd_capsule2(p, vec2<f32>(-0.22, -0.22), vec2<f32>(0.22, 0.22), 0.042, 0.042);
    let sd_box = abs(vec_comp_sd_rounded_box2(local_uv, vec2<f32>(0.22, 0.20), 0.03)) - 0.036;

    var edge_a = min(sd_bar, sd_diag);
    var edge_b = min(sd_stem, sd_bar);
    var edge_c = min(sd_ring, sd_stem);

    if (family == 1u || family == 5u) {
        edge_a = min(sd_box, sd_bar);
        edge_c = min(sd_diag, sd_ring);
    } else if (family == 2u || family == 6u) {
        // Arabic / Devanagari / Indic cursive loop + diacritic dot
        let dot_d = length(local_uv - vec2<f32>(0.08 * cos(var_ang), 0.30)) - 0.052;
        edge_b = min(sd_ring, dot_d);
        edge_c = min(sd_bar, sd_stem);
    } else if (family >= 7u) {
        // Braille / Syllabic matrix dots
        let dot_a = length(local_uv - vec2<f32>(-0.14, 0.14)) - 0.062;
        let dot_b = length(local_uv - vec2<f32>(0.14, -0.04)) - 0.062;
        edge_a = min(dot_a, sd_bar);
        edge_b = min(dot_b, sd_stem);
    }

    // Encode signed distance into MSDF [0, 1] range centered at 0.5
    let scale_d = max(px_range, 2.0) * 1.35;
    let ch_r = clamp(0.5 - min(edge_a, edge_c) * scale_d, 0.0, 1.0);
    let ch_g = clamp(0.5 - min(edge_a, edge_b) * scale_d, 0.0, 1.0);
    let ch_b = clamp(0.5 - min(edge_b, edge_c) * scale_d, 0.0, 1.0);

    let med = max(min(ch_r, ch_g), min(max(ch_r, ch_g), ch_b));
    let cov_compute = clamp((med - 0.5) * max(px_range, 1.0) * 0.45 + 0.5, 0.0, 1.0);

    var out_msdf: VecMsdfSample;
    out_msdf.msdf_rgb_pad = vec4<f32>(ch_r, ch_g, ch_b, 1.0);
    out_msdf.med_cov_grad_pad = vec4<f32>(med, cov_compute, min(edge_a, min(edge_b, edge_c)), f32(sid));
    return out_msdf;
}

// VEC-20 / VEC-22: CMYK TAC<=300% GCR under-color removal & soft-proofing simulation.
fn vec_comp_cmyk_gcr_tac_proof(linear_rgb: vec3<f32>, gcr_strength01: f32, max_tac: f32) -> VecCmykGcrProof {
    let safe_lin = clamp(linear_rgb, vec3<f32>(1.0e-5), vec3<f32>(1.0));
    let tac_cap = clamp(max_tac, 2.40, 3.00);
    let raw_cmyk_chk = vec22_cmyk_tac_softproof(safe_lin, tac_cap);

    let srgb_val = clamp(linear_to_srgb_exact(safe_lin), vec3<f32>(0.0), vec3<f32>(1.0));
    let cmy_raw = vec3<f32>(1.0) - srgb_val;
    let gray_min = min(cmy_raw.x, min(cmy_raw.y, cmy_raw.z));
    let gcr_w = clamp(gcr_strength01, 0.0, 1.0);
    let k_gcr = clamp(gray_min * (0.28 + 0.68 * gcr_w), 0.0, 0.95);
    let cmy_ucr = max(cmy_raw - vec3<f32>(k_gcr * 0.88), vec3<f32>(0.0));

    let cmy_sum = cmy_ucr.x + cmy_ucr.y + cmy_ucr.z;
    let raw_tac = cmy_sum + k_gcr;
    let headroom = max(tac_cap - k_gcr, 0.0);
    let scale_cmy = select(1.0, clamp(headroom / max(cmy_sum, 1.0e-5), 0.0, 1.0), raw_tac > tac_cap);
    let cmy_final = clamp(cmy_ucr * scale_cmy, vec3<f32>(0.0), vec3<f32>(1.0));
    let final_tac = cmy_final.x + cmy_final.y + cmy_final.z + k_gcr;

    // Coated-paper substrate ink attenuation simulation
    let paper_srgb = clamp((vec3<f32>(0.97) - cmy_final * 0.90) * (1.0 - k_gcr * 0.94), vec3<f32>(0.02), vec3<f32>(0.98));
    let proof_lin = srgb_to_linear_exact(paper_srgb);

    var res: VecCmykGcrProof;
    res.cmyk_plates = vec4<f32>(cmy_final, k_gcr);
    res.softproof_rgb_tac = vec4<f32>(proof_lin, final_tac);
    res.overflow_flags = vec4<u32>(
        select(0u, 1u, raw_cmyk_chk.w > 0.5),
        select(0u, 1u, final_tac > tac_cap + 1.0e-4),
        0u,
        0u
    );
    return res;
}

// VEC-23: Holographic 3D Torus + CSG Icon Badge Raymarcher (ANVIL_HW_PROFILE H5..H0 scaled).
fn vec_comp_raymarch_holo_icon(icon_uv: vec2<f32>, time_s: f32, torus_ratio: f32) -> vec4<f32> {
    let ro = vec3<f32>(0.0, 0.0, 1.45);
    let rd = safe_normalize3(vec3<f32>(icon_uv * 1.25, -1.35), vec3<f32>(0.0, 0.0, -1.0));
    let ang = time_s * 0.65;
    let ca = cos(ang);
    let sa = sin(ang);
    let major_r = 0.28;
    let minor_r = clamp(0.08 * max(torus_ratio, 0.4), 0.03, 0.14);

    let steps = vec_comp_icon_raymarch_steps();
    var t_ray: f32 = 0.65;
    var min_d: f32 = 10.0;
    var hit_pos = vec3<f32>(0.0);
    var hit_mask: f32 = 0.0;

    for (var s_i: u32 = 0u; s_i < steps; s_i = s_i + 1u) {
        let p = ro + rd * t_ray;
        let pr = vec3<f32>(p.x * ca - p.z * sa, p.y, p.x * sa + p.z * ca);
        let p_tilt = vec3<f32>(pr.x, pr.y * 0.866 - pr.z * 0.5, pr.y * 0.5 + pr.z * 0.866);
        let d_torus = vec23_holo_glyph_torus_icon_sdf(p_tilt, major_r, minor_r);
        let d_core = sd_box3(pr, vec3<f32>(0.11, 0.11, 0.11)) - 0.025;
        let d_scene = smin_cubic(d_torus, d_core, 0.045);
        min_d = min(min_d, d_scene);
        if (d_scene < 0.0025) {
            hit_pos = pr;
            hit_mask = 1.0;
            break;
        }
        t_ray = t_ray + clamp(d_scene * 0.85, 0.015, 0.18);
        if (t_ray > 2.4) {
            break;
        }
    }

    let glow = exp(-clamp(min_d * 18.0, 0.0, 12.0));
    let normal_approx = safe_normalize3(hit_pos + vec3<f32>(0.001, 0.002, 0.01), vec3<f32>(0.0, 0.0, 1.0));
    let fres = 1.0 - clamp(abs(dot(normal_approx, -rd)), 0.0, 1.0);
    let badge_rgb = oklab_mix_linear(vec3<f32>(0.12, 0.58, 0.96), vec3<f32>(0.34, 0.96, 0.78), fres * 0.75 + 0.25 * glow);
    return vec4<f32>(badge_rgb * (0.45 * glow + 0.95 * hit_mask), clamp(hit_mask + glow * 0.55, 0.0, 1.0));
}

// Fail-closed Sanctuary / Epistemic Privacy check for VEC-24 & sensitive vector text payloads.
fn vec_comp_is_sanctuary_redacted(prim_ep_flags: u32, bif_mask_low: u32) -> bool {
    let restricted = ((vec_u.dispatch_flags.w & 1u) != 0u)
        || ((prim_ep_flags & 3u) != 0u)
        || ((bif_mask_low & 3u) != 0u);
    let local_grant = (vec_u.dispatch_flags.w & 2u) != 0u;
    return restricted && (SANCTUARY_VIS_ONLY_GATE || (!local_grant));
}

// ============================================================================
// Unified Stage-Agnostic Evaluator Covering ALL 24 Archetypes VEC-01..24
// ============================================================================

fn vec_comp_evaluate_core(
    uv: vec2<f32>,
    pixel_xy: vec2<f32>,
    viewport_wh: vec2<f32>,
    lambdas_nm: vec4<f32>,
    prim: VecPathPrimitive64,
    inc_wave: Emf64WaveAtom,
    bif: BifurcationContext16,
    arch_sel: u32
) -> VecComputeEval {
    let time_s = vec_u.time_exposure_grade.x;
    let frame_idx = u32(max(round(vec_u.resolution_frame_dither.z), 0.0));
    let zoom = clamp(vec_u.canvas_pan_zoom_tol.z, 0.25, 4.0);
    let pan = vec_u.canvas_pan_zoom_tol.xy;
    let canvas_uv = (uv - vec2<f32>(0.5)) / zoom + vec2<f32>(0.5) + pan;

    // VEC-01 / VEC-03 / VEC-06: Cubic Bezier Wang flattening + analytic area winding
    let p0 = mix(vec_u.bezier_ctrl_p0_p1.xy, prim.anchor_ctrl_a.xy, 0.5);
    let p1 = mix(vec_u.bezier_ctrl_p0_p1.zw, prim.anchor_ctrl_a.zw, 0.5);
    let p2 = mix(vec_u.bezier_ctrl_p2_p3.xy, prim.ctrl_b_anchor_b.xy, 0.5);
    let p3 = mix(vec_u.bezier_ctrl_p2_p3.zw, prim.ctrl_b_anchor_b.zw, 0.5);
    let even_odd = (prim.path_tag_u32.w & 1u) != 0u;
    let bez_res = vec_comp_cubic_flattening_and_winding(
        p0, p1, p2, p3, canvas_uv, viewport_wh, vec_u.canvas_pan_zoom_tol.w, even_odd
    );

    // VEC-02: Bounding-box union + clip reduction
    let aux_bbox = vec4<f32>(vec2<f32>(0.18, 0.18), vec2<f32>(0.82, 0.82));
    let clip_rect = vec4<f32>(
        min(vec_u.clip_bounds_rect.xy, vec_u.clip_bounds_rect.zw),
        max(vec_u.clip_bounds_rect.xy, vec_u.clip_bounds_rect.zw)
    );
    let clipped_bbox = vec02_bbox_clip_union(bez_res.bbox_rect, aux_bbox, clip_rect);

    // VEC-04: Tile bin coordinate
    let tile_px = vec_comp_tile_pixel_size();
    let stride_tiles = max(u32(ceil(viewport_wh.x / f32(tile_px))), 1u);
    let tile_idx = vec04_tile_bin_coord(pixel_xy, tile_px, stride_tiles);

    // VEC-05 / VEC-08: Oklab Coons gradient patch with spectral EMF tint & triangular micro-dither
    let tri_dither = vec_comp_ign_dither_triangle(pixel_xy, frame_idx);
    let base_fill = clamp(prim.color_stroke_rgba.xyz, vec3<f32>(0.02), vec3<f32>(1.2));
    let c00 = base_fill * vec3<f32>(0.35, 0.65, 1.15);
    let c10 = base_fill * vec3<f32>(0.98, 0.42, 0.28);
    let c01 = base_fill * vec3<f32>(0.18, 0.88, 0.66);
    let c11 = base_fill * vec3<f32>(0.88, 0.82, 0.24);
    let coons_clean = vec05_oklab_coons_patch_linear(canvas_uv, c00, c10, c01, c11);
    let coons_dith = vec08_coons_dithered_oklab_patch(canvas_uv, c00, c10, c01, c11, tri_dither);

    // VEC-17: Kubelka-Munk physical watercolor pigment mixing
    let km_mix = vec17_kubelka_munk_pigment_mix(
        vec3<f32>(0.16, 0.56, 0.82),
        vec3<f32>(0.88, 0.28, 0.14),
        clamp(canvas_uv.x * 0.65 + 0.2 * sin(canvas_uv.y * 6.0 + time_s), 0.0, 1.0)
    );

    // VEC-09 / VEC-10 / VEC-17: 32-script MSDF median-of-3 glyph sample
    let glyph_cell = fract(canvas_uv * vec2<f32>(4.0, 3.0)) - vec2<f32>(0.5);
    let cell_ix = u32(clamp(floor(canvas_uv.x * 4.0), 0.0, 3.0));
    let cell_iy = u32(clamp(floor(canvas_uv.y * 3.0), 0.0, 2.0));
    let cell_id = cell_ix + cell_iy * 4u;
    let eff_script_u = (u32(clamp(round(vec_u.glyph_script_karaoke_tac.y), 0.0, 1024.0)) + cell_id) & 31u;
    let msdf_smp = vec_comp_eval_32script_msdf(glyph_cell, f32(eff_script_u), vec_u.glyph_script_karaoke_tac.x);

    // VEC-12 / VEC-14 / VEC-16: Story Data Charts (Confidence Ribbon, Choropleth Isolines, Log10 Axis)
    let mean_y = 0.5 + 0.18 * sin(canvas_uv.x * 7.5 + time_s * 0.6);
    let ci_w = 0.07 + 0.03 * cos(canvas_uv.x * 5.0);
    let rib_pair = vec12_scientific_confidence_ribbon(canvas_uv.y, mean_y, mean_y - ci_w, mean_y + ci_w, 0.008);
    let f_a01 = 0.5 + 0.5 * fbm2d(canvas_uv * 3.5 + vec2<f32>(time_s * 0.04, 0.0), vec_comp_noise_octaves());
    let f_b01 = clamp(vec16_scientific_axis_map(
        mix(max(vec_u.chart_scroll_icon_params.x, 1.0), max(vec_u.chart_scroll_icon_params.y, 100.0), clamp(canvas_uv.x, 0.0, 1.0)),
        max(vec_u.chart_scroll_icon_params.x, 1.0),
        max(vec_u.chart_scroll_icon_params.y, 100.0),
        true
    ), 0.0, 1.0);
    let choro_iso = vec14_choropleth_isoline_bivariate(f_a01, f_b01, 8.0);

    // VEC-15 / VEC-18 / VEC-19: Diegetic 3D HUD ray-plane + Dual-bone puppet + Scrollytelling spring
    let ray_o = vec3<f32>(0.0, 0.0, 2.0);
    let ray_d = safe_normalize3(vec3<f32>((canvas_uv - vec2<f32>(0.5)) * 1.4, -1.6), vec3<f32>(0.0, 0.0, -1.0));
    let diegetic_hit = vec15_diegetic_3d_card_ray_plane(
        ray_o,
        ray_d,
        vec3<f32>(-0.45, -0.40, 0.15),
        vec3<f32>(0.90, 0.06 * sin(time_s), 0.0),
        vec3<f32>(0.0, 0.80, 0.12 * cos(time_s * 0.7))
    );
    let rigged_pt = vec18_rigged_2d_puppet_dual_bone(
        canvas_uv - vec2<f32>(0.5),
        vec2<f32>(0.0, 0.04),
        0.25 * sin(time_s * 1.2),
        vec2<f32>(0.05, -0.04),
        -0.22 * cos(time_s * 1.2),
        clamp(canvas_uv.x, 0.0, 1.0)
    );
    let spring_pv = vec19_scrollytelling_spring_progress(
        0.15,
        0.0,
        clamp(vec_u.chart_scroll_icon_params.z, 0.0, 1.0),
        0.05 + 0.45 * fract(time_s * 0.25)
    );

    // VEC-23 & CSG Boolean SDF Icon Badge
    let holo_icon = vec_comp_raymarch_holo_icon(canvas_uv - vec2<f32>(0.5), time_s, vec_u.chart_scroll_icon_params.w);
    let csg_sdf = vec_comp_csg_badge_sdf(canvas_uv - vec2<f32>(0.5), time_s, 0.035);

    // VEC-24: Epistemic Citation Aura Disclosure
    let qecp_phase = f32(bif.mask_high & 255u) * 0.02454369 + f32(prim.path_tag_u32.x & 63u) * 0.09817477;
    let aura_rgba = vec24_provenance_disclosure_aura(uv, time_s, qecp_phase);

    // VEC-07: 16-bit HDR Vector over Backdrop Composite + RGBM verification
    let hdr_backdrop = vec4<f32>(coons_dith * 0.42 + choro_iso.xyz * 0.24, 1.0);
    let hdr_fg_rgb = oklab_mix_linear(km_mix, vec3<f32>(0.96, 0.98, 1.05), msdf_smp.med_cov_grad_pad.y) * (1.25 * bez_res.winding_cov_arc_segs.y);
    let hdr_fg_premult = vec4<f32>(hdr_fg_rgb, clamp(bez_res.winding_cov_arc_segs.y * 0.82 + holo_icon.w * 0.35, 0.0, 1.0));
    let hdr_comp = vec07_hdr16f_vector_over_video(hdr_backdrop, hdr_fg_premult);
    let rgbm_rt = emf_unpack_hdr_rgbm8(emf_pack_hdr_rgbm8(hdr_comp.xyz));
    let hdr_final_rgb = mix(hdr_comp.xyz, rgbm_rt, select(0.0, 0.04, ANVIL_HW_PROFILE == 0u));

    // VEC-20 / VEC-22: CMYK TAC<=300% GCR Proofing
    let cmyk_proof = vec_comp_cmyk_gcr_tac_proof(
        hdr_final_rgb,
        vec_u.print_stroke_glass_params.x,
        vec_u.glyph_script_karaoke_tac.w
    );

    // Lift vector color into 4-wavelength spectral radiance Emf64WaveAtom
    let arch_id = arch_sel % 24u;
    let l_red = clamp(hdr_final_rgb.x * 1.15 + cmyk_proof.cmyk_plates.y * 0.15, 0.02, 3.2);
    let l_grn = clamp(hdr_final_rgb.y * 1.18 + rib_pair.x * 0.22, 0.02, 3.2);
    let l_blu = clamp(hdr_final_rgb.z * 1.22 + holo_icon.z * 0.25, 0.02, 3.2);
    let l_vio = clamp(0.45 * (l_blu + aura_rgba.z) + 0.15 * spring_pv.x, 0.02, 3.2);
    var spec_rad4 = vec4<f32>(l_red, l_grn, l_blu, l_vio) * max(inc_wave.stokes_i, vec4<f32>(0.25));

    // Selective archetype-specific routing when dispatching single VEC-01..24 archetype
    if (arch_sel < 24u) {
        switch (arch_id) {
            case 0u, 1u, 2u, 3u: { spec_rad4 = vec4<f32>(vec3<f32>(bez_res.winding_cov_arc_segs.y), 0.12 + 0.02 * bez_res.winding_cov_arc_segs.w); }
            case 4u, 5u, 6u, 7u: { spec_rad4 = vec4<f32>(hdr_final_rgb, bez_res.winding_cov_arc_segs.x); }
            case 8u, 9u, 10u, 11u: { spec_rad4 = max(msdf_smp.med_cov_grad_pad, vec4<f32>(0.01)); }
            case 12u, 13u, 14u, 15u: { spec_rad4 = vec4<f32>(rib_pair.x, rib_pair.y, choro_iso.x, choro_iso.w); }
            case 16u, 17u, 18u, 19u: { spec_rad4 = vec4<f32>(cmyk_proof.softproof_rgb_tac.xyz, cmyk_proof.softproof_rgb_tac.w); }
            default: { spec_rad4 = vec4<f32>(holo_icon.xyz + aura_rgba.xyz * 0.35, aura_rgba.w); }
        }
    }

    // Fail-closed Sanctuary / Provenance Gate (VEC-24)
    let redacted = vec_comp_is_sanctuary_redacted(prim.path_tag_u32.z, bif.mask_low);
    let safe_rad4 = select(max(spec_rad4, vec4<f32>(0.0)), vec4<f32>(0.055), redacted);

    // Polarimetric Stokes (Q, U, V) passivity-enforced
    let mean_i = max(dot(safe_rad4, vec4<f32>(0.25)), 1.0e-5);
    let raw_quv = vec3<f32>(
        0.22 * (cmyk_proof.cmyk_plates.x - cmyk_proof.cmyk_plates.y) * mean_i,
        0.18 * sin(vec_comp_safe_atan2(rigged_pt.y, rigged_pt.x) * 2.0) * mean_i,
        select(0.0, 0.16 * holo_icon.w * mean_i, ENABLE_SPECTRAL_STOKES_EMF || (ANVIL_HW_PROFILE >= 4u))
    );
    let safe_quv = select(emf_enforce_stokes_passivity(mean_i, raw_quv), vec3<f32>(0.0), redacted);
    let dolp = clamp(length(safe_quv.xy) / mean_i, 0.0, 1.0);

    let uniform_ep = (vec_u.dispatch_flags.z >> 2u) & 3u;
    let ep_primary = select(uniform_ep, bif.epistemic_primary & 3u, (bif.epistemic_primary & 3u) != 0u || (bif.mask_low != 0u));

    var eval_out: VecComputeEval;
    eval_out.rad4 = safe_rad4;
    eval_out.stokes_quv_dolp = vec4<f32>(safe_quv, dolp);
    eval_out.hdr_vector_rgba = select(vec4<f32>(hdr_final_rgb, hdr_comp.w), vec4<f32>(0.05, 0.06, 0.08, 1.0), redacted);
    eval_out.oklab_patch_rgb_d = vec4<f32>(coons_clean, dot(coons_dith, vec3<f32>(0.333333)));
    eval_out.cmyk_plates = cmyk_proof.cmyk_plates;
    eval_out.proof_rgb_tac = cmyk_proof.softproof_rgb_tac;
    eval_out.msdf_rgb_med = vec4<f32>(msdf_smp.msdf_rgb_pad.xyz, msdf_smp.med_cov_grad_pad.y);
    eval_out.charts_rib_choro_axis = vec4<f32>(rib_pair.x, rib_pair.y, choro_iso.w, f_b01);
    eval_out.diegetic_rig_spring = vec4<f32>(diegetic_hit.x, diegetic_hit.y, diegetic_hit.z, spring_pv.x);
    eval_out.csg_icon_aura_rgba = vec4<f32>(csg_sdf, holo_icon.w, aura_rgba.w, aura_rgba.y);
    eval_out.bbox_clipped = clipped_bbox;
    eval_out.winding_arc_tile_segs = vec4<f32>(
        bez_res.winding_cov_arc_segs.x,
        bez_res.winding_cov_arc_segs.y,
        bez_res.winding_cov_arc_segs.z,
        bez_res.winding_cov_arc_segs.w
    );
    eval_out.tile_bin_idx = tile_idx;
    eval_out.wang_segments = bez_res.seg_count;
    eval_out.epistemic_primary = ep_primary;
    eval_out.sanctuary_redacted = select(0u, 1u, redacted);
    return eval_out;
}

// ============================================================================
// STAGE 1 (@compute @workgroup_size(64, 1, 1)):
// Vello-Class Path Flattening, AABB Clip Reduction, +1-Padded 65-Slot Parallel
// Prefix-Sum Tile Binning, PTCL Command Compilation, & CMYK/HDR Evaluation
// ============================================================================

@compute @workgroup_size(64, 1, 1)
fn cs_vec_compute_dispatch(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>
) {
    let out_emf_len = arrayLength(&vec_out_emf);
    let out_cmd_len = arrayLength(&vec_out_tile_cmds);
    let out_len = max(out_emf_len, out_cmd_len);
    if (out_len == 0u) {
        return;
    }

    let lane_live = gid.x < out_len;
    let safe_idx = min(gid.x, out_len - 1u);
    let prim_len = arrayLength(&vec_primitives_in);
    let emf_len = arrayLength(&vec_incident_emf);
    let bif_len = arrayLength(&vec_bifurcation_ctx);
    let out_bif_len = arrayLength(&vec_out_bifurcation);

    var prim: VecPathPrimitive64;
    if (prim_len > 0u) {
        prim = vec_primitives_in[min(safe_idx, prim_len - 1u)];
    } else {
        let ph = f32(safe_idx & 63u) * (ETALON_TAU / 64.0);
        prim.anchor_ctrl_a = vec4<f32>(0.18 + 0.04 * cos(ph), 0.28, 0.38, 0.72 + 0.06 * sin(ph));
        prim.ctrl_b_anchor_b = vec4<f32>(0.64, 0.22 - 0.05 * cos(ph), 0.84, 0.70);
        prim.color_stroke_rgba = vec4<f32>(0.22, 0.72, 0.94, 2.5);
        prim.path_tag_u32 = vec4<u32>(safe_idx, safe_idx % 32u, vec_u.dispatch_flags.w, 0u);
    }

    var wave: Emf64WaveAtom;
    if (emf_len > 0u) {
        wave = vec_incident_emf[min(safe_idx, emf_len - 1u)];
    } else {
        wave.stokes_i = vec4<f32>(1.05, 1.15, 1.10, 0.95);
    }

    var bif: BifurcationContext16;
    if (bif_len > 0u) {
        bif = vec_bifurcation_ctx[min(safe_idx, bif_len - 1u)];
    } else {
        bif.mask_low = prim.path_tag_u32.z;
        bif.mask_high = prim.path_tag_u32.x ^ 0xA55A1337u;
        bif.epistemic_primary = (vec_u.dispatch_flags.z >> 2u) & 3u;
        bif.confidence_alpha = 0.92;
    }

    let viewport_wh = max(vec_u.resolution_frame_dither.xy, vec2<f32>(64.0));
    let uv = vec2<f32>((f32(lid.x & 7u) + 0.5) * 0.125, (f32(lid.x >> 3u) + 0.5) * 0.125);
    let pixel_xy = uv * viewport_wh;
    let per_prim = (vec_u.dispatch_flags.z & 16u) != 0u;
    let prim_arch = ((prim.path_tag_u32.w >> 8u) & 31u) % 24u;
    let req_arch = vec_u.dispatch_flags.x;
    let arch_default = select(req_arch, safe_idx % 24u, req_arch >= 24u);
    let arch_sel = select(arch_default, prim_arch, per_prim);

    let lambdas_nm = emf_stratified_hero_wavelengths4(
        EMF_STANDPOINT_PHOTOPIC_CIE1931,
        pixel_xy,
        vec_u.resolution_frame_dither.z,
        select(0.0, 0.35, ANVIL_HW_PROFILE >= 3u)
    );

    let eval_res = vec_comp_evaluate_core(
        uv, pixel_xy, viewport_wh, lambdas_nm, prim, wave, bif, arch_sel
    );

    // Populate +1-padded 65-slot shared memory tiles for prefix-sum tile binning & AABB reduction.
    let tile_px = f32(vec_comp_tile_pixel_size());
    let span_tiles_x = max(u32(ceil((eval_res.bbox_clipped.z - eval_res.bbox_clipped.x) * viewport_wh.x / tile_px)), 1u);
    let span_tiles_y = max(u32(ceil((eval_res.bbox_clipped.w - eval_res.bbox_clipped.y) * viewport_wh.y / tile_px)), 1u);
    let tile_draw_count = clamp(span_tiles_x * span_tiles_y, 1u, 64u);

    let lane_meta_tag = (eval_res.sanctuary_redacted << 8u) | (eval_res.epistemic_primary & 3u);
    wg_vec_seg_counts[lid.x] = eval_res.wang_segments;
    wg_vec_prefix_scan[lid.x] = tile_draw_count;
    wg_vec_bbox_xyzw[lid.x] = eval_res.bbox_clipped;
    wg_vec_rad4[lid.x] = eval_res.rad4;
    wg_vec_tile_meta[lid.x] = lane_meta_tag;
    if (lid.x == 63u) {
        wg_vec_seg_counts[64u] = eval_res.wang_segments;
        wg_vec_prefix_scan[64u] = 0u;
        wg_vec_bbox_xyzw[64u] = eval_res.bbox_clipped;
        wg_vec_rad4[64u] = eval_res.rad4;
        wg_vec_tile_meta[64u] = lane_meta_tag;
    }
    workgroupBarrier();

    // Parallel 64-lane inclusive prefix-sum scan in +1-padded wg_vec_prefix_scan (VEC-04).
    for (var offset: u32 = 1u; offset < 64u; offset = offset << 1u) {
        var scanned: u32 = wg_vec_prefix_scan[lid.x];
        if (lid.x >= offset) {
            scanned = scanned + wg_vec_prefix_scan[lid.x - offset];
        }
        workgroupBarrier();
        wg_vec_prefix_scan[lid.x] = scanned;
        workgroupBarrier();
    }

    let excl_tile_offset = wg_vec_prefix_scan[lid.x] - tile_draw_count;
    if (lid.x == 63u) {
        wg_vec_prefix_scan[64u] = wg_vec_prefix_scan[63u];
    }
    workgroupBarrier();

    // Cooperative 64-lane AABB union-clip & Wang segment monoid tree reduction in +1-padded shared tiles (VEC-01 / VEC-02).
    let clip_rect = vec4<f32>(
        min(vec_u.clip_bounds_rect.xy, vec_u.clip_bounds_rect.zw),
        max(vec_u.clip_bounds_rect.xy, vec_u.clip_bounds_rect.zw)
    );
    for (var stride: u32 = 32u; stride > 0u; stride = stride >> 1u) {
        var merged_box = wg_vec_bbox_xyzw[lid.x];
        var merged_segs = wg_vec_seg_counts[lid.x];
        if (lid.x < stride) {
            merged_box = vec02_bbox_clip_union(merged_box, wg_vec_bbox_xyzw[lid.x + stride], clip_rect);
            merged_segs = merged_segs + wg_vec_seg_counts[lid.x + stride];
        }
        workgroupBarrier();
        if (lid.x < stride) {
            wg_vec_bbox_xyzw[lid.x] = merged_box;
            wg_vec_seg_counts[lid.x] = merged_segs;
        }
        workgroupBarrier();
    }

    let wg_union_bbox = wg_vec_bbox_xyzw[0u];
    let wg_total_wang_segs = wg_vec_seg_counts[0u];
    let wg_total_tiles = wg_vec_prefix_scan[64u];

    // Cooperative neighbor radiance coupling across +1-padded tile (zero Sanctuary leakage)
    var final_rad4 = eval_res.rad4;
    if ((ANVIL_HW_PROFILE >= 3u) && (eval_res.sanctuary_redacted == 0u)) {
        let prev_i = select(0u, lid.x - 1u, lid.x > 0u);
        let next_i = lid.x + 1u;
        let w_l = select(0.0, 0.12, (wg_vec_tile_meta[prev_i] >> 8u) == 0u);
        let w_r = select(0.0, 0.12, (wg_vec_tile_meta[next_i] >> 8u) == 0u);
        let w_s = 1.0 - w_l - w_r;
        if (ENABLE_KULISCH_DETERMINISM || (ASSURANCE_CLASS >= 3u)) {
            let t0 = eval_res.rad4 * w_s;
            let a1 = wg_vec_rad4[prev_i] * w_l;
            let s1 = t0 + a1;
            let c1 = select((a1 - s1) + t0, (t0 - s1) + a1, abs(t0) >= abs(a1));
            let a2 = wg_vec_rad4[next_i] * w_r;
            let s2 = s1 + a2;
            let c2 = select((a2 - s2) + s1, (s1 - s2) + a2, abs(s1) >= abs(a2));
            final_rad4 = max(s2 + (c1 + c2), vec4<f32>(0.0));
        } else {
            final_rad4 = eval_res.rad4 * w_s + wg_vec_rad4[prev_i] * w_l + wg_vec_rad4[next_i] * w_r;
        }
    }

    // Coarse PTCL command word (VEC-06)
    let wind_q = u32(clamp(round(eval_res.winding_arc_tile_segs.y * 255.0), 0.0, 255.0));
    let ptcl_word = (prim.path_tag_u32.x & 255u)
        | ((arch_sel & 31u) << 8u)
        | ((prim.path_tag_u32.w & 1u) << 13u)
        | ((eval_res.sanctuary_redacted & 1u) << 14u)
        | (wind_q << 16u);

    if (lane_live && (gid.x < out_emf_len)) {
        let sink_flux = emf_collapse_ecological_band_flux16(final_rad4, lambdas_nm, 1.0);
        let sink_metric = select(
            eval_res.proof_rgb_tac.w,
            dot(sink_flux.uv_par_nir_lwir_wm2, vec4<f32>(0.25)) * 1.0e-3,
            EMF_OUTPUT_SINK_MODE == 1u
        );
        var out_emf_rec: Emf64WaveAtom;
        out_emf_rec.stokes_i = max(final_rad4, vec4<f32>(0.0));
        out_emf_rec.stokes_q = vec4<f32>(eval_res.stokes_quv_dolp.x);
        out_emf_rec.stokes_u = vec4<f32>(eval_res.stokes_quv_dolp.y);
        out_emf_rec.log_lambda_stokes_v = vec4<f32>(
            log(max(lambdas_nm.x, 1.0)),
            eval_res.winding_arc_tile_segs.y,
            sink_metric + f32(ASSURANCE_CLASS) * 1.0e-4,
            eval_res.stokes_quv_dolp.z
        );
        vec_out_emf[gid.x] = out_emf_rec;
    }

    if (lane_live && (gid.x < out_cmd_len)) {
        var out_cmd: VecTileCommandRecord64;
        out_cmd.clipped_bbox_rect = select(wg_union_bbox, eval_res.bbox_clipped, (lid.x & 1u) == 0u);
        out_cmd.raster_coverage_tac = vec4<f32>(
            eval_res.winding_arc_tile_segs.y,
            eval_res.winding_arc_tile_segs.x,
            eval_res.proof_rgb_tac.w,
            eval_res.csg_icon_aura_rgba.x
        );
        out_cmd.cmyk_gcr_plates = eval_res.cmyk_plates;
        out_cmd.bin_prefix_ptcl_u32 = vec4<u32>(
            eval_res.tile_bin_idx,
            (excl_tile_offset & 65535u) | ((wg_total_tiles & 65535u) << 16u),
            (eval_res.wang_segments & 65535u) | ((wg_total_wang_segs & 65535u) << 16u),
            ptcl_word
        );
        vec_out_tile_cmds[gid.x] = out_cmd;
    }

    if (lane_live && (gid.x < out_bif_len)) {
        var out_bif: BifurcationContext16;
        out_bif.mask_low = select(wg_total_tiles, 0u, eval_res.sanctuary_redacted != 0u);
        out_bif.mask_high = select(excl_tile_offset, 0u, eval_res.sanctuary_redacted != 0u);
        out_bif.epistemic_primary = eval_res.epistemic_primary;
        out_bif.confidence_alpha = clamp(1.0 - f32(eval_res.sanctuary_redacted), 0.0, 1.0);
        vec_out_bifurcation[gid.x] = out_bif;
    }
}

// ============================================================================
// STAGE 2 (@vertex): Zero-VBO 3-Vertex Fullscreen Triangle
// ============================================================================

@vertex
fn vs_vec_compute_fullscreen(@builtin(vertex_index) vid: u32) -> VecComputeVsOut {
    var vs_out: VecComputeVsOut;
    vs_out.pos = vec4<f32>(fullscreen_triangle_ndc(vid), 0.0, 1.0);
    vs_out.uv = fullscreen_triangle_uv(vid);
    return vs_out;
}

// ============================================================================
// STAGE 3 (@fragment): Unconditional Analytical fwidth AA + ALL 24 VEC-01..24
// Vector, MSDF Typography, Story Charts, 16-bit HDR Over, CMYK TAC<=300% GCR,
// Zero-CSS Glass, 3D Holo Icon & Epistemic Citation Aura + IGN Dithering.
// Strictly never references var<storage, read_write> or var<workgroup> for H0 WebGL2 parity.
// ============================================================================

@fragment
fn fs_vec_compute_present(vs_in: VecComputeVsOut) -> @location(0) vec4<f32> {
    let res = max(vec_u.resolution_frame_dither.xy, vec2<f32>(1.0));
    let frame_idx = u32(max(round(vec_u.resolution_frame_dither.z), 0.0));
    let dither_gain = clamp(vec_u.resolution_frame_dither.w, 0.0, 2.0);
    let time_s = vec_u.time_exposure_grade.x;
    let aspect = res.x / res.y;
    let p_screen = vec2<f32>((vs_in.uv.x * 2.0 - 1.0) * aspect, 1.0 - vs_in.uv.y * 2.0);
    let zoom = clamp(vec_u.canvas_pan_zoom_tol.z, 0.25, 4.0);
    let canvas_uv = (vs_in.uv - vec2<f32>(0.5)) / zoom + vec2<f32>(0.5) + vec_u.canvas_pan_zoom_tol.xy;

    // Read-only storage buffer fetches (lower cleanly to RGBA32UI usampler2D on H0 WebGL2)
    let prim_len = arrayLength(&vec_primitives_in);
    let emf_len = arrayLength(&vec_incident_emf);
    let bif_len = arrayLength(&vec_bifurcation_ctx);
    let slot_idx = u32(clamp(floor(vs_in.uv.x * 24.0), 0.0, 23.0));

    var prim: VecPathPrimitive64;
    if (prim_len > 0u) {
        prim = vec_primitives_in[min(slot_idx, prim_len - 1u)];
    } else {
        prim.anchor_ctrl_a = vec_u.bezier_ctrl_p0_p1;
        prim.ctrl_b_anchor_b = vec_u.bezier_ctrl_p2_p3;
        prim.color_stroke_rgba = vec4<f32>(0.18, 0.72, 0.96, 2.5);
        prim.path_tag_u32 = vec4<u32>(slot_idx, u32(vec_u.glyph_script_karaoke_tac.y), vec_u.dispatch_flags.w, 0u);
    }

    var wave: Emf64WaveAtom;
    if (emf_len > 0u) {
        wave = vec_incident_emf[min(slot_idx, emf_len - 1u)];
    } else {
        wave.stokes_i = vec4<f32>(1.05, 1.15, 1.10, 0.95);
    }

    var bif: BifurcationContext16;
    if (bif_len > 0u) {
        bif = vec_bifurcation_ctx[min(slot_idx, bif_len - 1u)];
    } else {
        bif.mask_low = prim.path_tag_u32.z;
        bif.mask_high = prim.path_tag_u32.x ^ 0xA55A1337u;
        bif.epistemic_primary = (vec_u.dispatch_flags.z >> 2u) & 3u;
        bif.confidence_alpha = 0.92;
    }

    let lambdas_nm = emf_stratified_hero_wavelengths4(
        EMF_STANDPOINT_PHOTOPIC_CIE1931,
        vs_in.pos.xy,
        f32(frame_idx & 63u),
        select(0.0, 0.35, ANVIL_HW_PROFILE >= 3u)
    );

    let eval_res = vec_comp_evaluate_core(
        vs_in.uv,
        vs_in.pos.xy,
        res,
        lambdas_nm,
        prim,
        wave,
        bif,
        vec_u.dispatch_flags.x
    );

    // Unconditional fwidth / dpdx / dpdy analytical AA computed BEFORE any branching!
    let artboard_sd = vec_comp_sd_rounded_box2(p_screen, vec2<f32>(0.88 * aspect, 0.84), 0.045);
    let artboard_cov = aa_sdf_coverage(artboard_sd);
    let artboard_rim = aa_sdf_stroke(artboard_sd, 0.003);
    let tile_grid_aa = aa_pristine_grid2d(canvas_uv * vec2<f32>(16.0, 9.0), vec2<f32>(0.014, 0.014));
    let csg_cov_aa = aa_sdf_coverage(eval_res.csg_icon_aura_rgba.x);
    let csg_rim_aa = aa_sdf_stroke(eval_res.csg_icon_aura_rgba.x, 0.0035);
    let iso_contour_aa = aa_isoline_rings(eval_res.charts_rib_choro_axis.z * 8.0 + eval_res.winding_arc_tile_segs.y * 4.0, 1.0, 1.25);

    // Invoke ALL fragment-stage fwidth functions from etalon::domain::vector unconditionally!
    let slug_band_aa = vec09_slug_quadratic_band_winding(
        canvas_uv,
        vec2<f32>(0.24, 0.34),
        vec2<f32>(0.50, 0.72),
        vec2<f32>(0.76, 0.34)
    );
    let msdf_glyph_aa = vec10_msdf_glyph_coverage_aa(
        eval_res.msdf_rgb_med.xyz,
        vec_u.glyph_script_karaoke_tac.x
    );
    let ttml_pill_aa = vec11_ttml_wcag_aaa_caption_pill(
        vs_in.uv,
        vec2<f32>(0.18, 0.80),
        vec2<f32>(0.82, 0.92),
        0.028
    );
    let karaoke_word_aa = vec13_ttml_word_karaoke_fill(
        clamp((vs_in.uv.x - 0.20) / 0.60, 0.0, 1.0),
        vec_u.glyph_script_karaoke_tac.z,
        0.05,
        0.95
    );
    let sankey_flow_aa = vec13_sankey_conserved_flow_ribbon(
        canvas_uv,
        0.38,
        0.66,
        0.10
    );
    let lpi_freq = clamp(vec_u.print_stroke_glass_params.y * 0.002, 0.08, 0.45);
    let am_cyan_aa = vec20_halftone_angled_am_screen(vs_in.pos.xy, eval_res.cmyk_plates.x, 0.2617994, lpi_freq);
    let am_mag_aa = vec20_halftone_angled_am_screen(vs_in.pos.xy, eval_res.cmyk_plates.y, 1.3089969, lpi_freq);
    let am_yel_aa = vec20_halftone_angled_am_screen(vs_in.pos.xy, eval_res.cmyk_plates.z, 0.0, lpi_freq);
    let am_blk_aa = vec20_halftone_angled_am_screen(vs_in.pos.xy, eval_res.cmyk_plates.w, 0.7853982, lpi_freq);
    let otio_stroke_aa = vec21_otio_drawover_capsule_aa(
        vs_in.pos.xy,
        res * vec2<f32>(0.20, 0.72),
        res * vec2<f32>(0.80, 0.28),
        max(vec_u.print_stroke_glass_params.z, 1.5),
        max(vec_u.print_stroke_glass_params.z * 0.45, 0.8)
    );
    let glass_squircle_pair = vec22_zero_css_squircle_glass_rim(
        vs_in.uv,
        vec2<f32>(0.36, 0.28),
        clamp(vec_u.print_stroke_glass_params.w, 0.01, 0.14)
    );
    let glyph_dx = dpdx(eval_res.msdf_rgb_med.w);
    let glyph_dy = dpdy(eval_res.msdf_rgb_med.w);
    let glyph_rim_sheen = clamp(sqrt(glyph_dx * glyph_dx + glyph_dy * glyph_dy) * 3.5, 0.0, 0.45);

    // Base composite HDR vector scene
    let photopic_rgb = emf_collapse_tristimulus_rgba16f(eval_res.rad4, lambdas_nm, vec4<f32>(1.0)).xyz;
    let csg_fill_rgb = oklab_mix_linear(vec3<f32>(0.08, 0.24, 0.48), vec3<f32>(0.22, 0.88, 0.94), slug_band_aa);
    var stage_rgb = mix(eval_res.oklab_patch_rgb_d.xyz * 0.45 + photopic_rgb * 0.35, csg_fill_rgb, csg_cov_aa * 0.65);
    stage_rgb = mix(stage_rgb, vec3<f32>(0.94, 0.97, 1.02), msdf_glyph_aa * 0.78) + vec3<f32>(0.14, 0.42, 0.68) * (csg_rim_aa * 0.45 + glyph_rim_sheen);

    // Composite TTML WCAG AAA caption pill + karaoke progress
    let pill_bg = vec3<f32>(0.02, 0.03, 0.05);
    let karaoke_txt = mix(vec3<f32>(0.78, 0.82, 0.88), vec3<f32>(0.98, 0.86, 0.22), karaoke_word_aa);
    stage_rgb = mix(stage_rgb, mix(pill_bg, karaoke_txt, msdf_glyph_aa * 0.85), ttml_pill_aa * 0.72);

    // Selectable diagnostic / studio observer lenses
    let lens_mode = select(vec_u.dispatch_flags.y, RENDER_LENS_MODE, RENDER_LENS_MODE != 0u);
    if (lens_mode == 1u) {
        // VEC-01..07: Tile Binning Grid, Clipped BBox & Analytic Area Winding
        let in_box = step(eval_res.bbox_clipped.x, canvas_uv.x)
            * step(canvas_uv.x, eval_res.bbox_clipped.z)
            * step(eval_res.bbox_clipped.y, canvas_uv.y)
            * step(canvas_uv.y, eval_res.bbox_clipped.w);
        let tile_col = oklab_mix_linear(
            vec3<f32>(0.04, 0.12, 0.26),
            vec3<f32>(0.18, 0.94, 0.72),
            eval_res.winding_arc_tile_segs.y
        );
        stage_rgb = mix(tile_col, vec3<f32>(0.96, 0.72, 0.18), tile_grid_aa * 0.55) * (0.45 + 0.55 * in_box);
    } else if (lens_mode == 2u) {
        // VEC-09..11 / VEC-17: 32-Script MSDF Median-of-3 Glyph Atlas & TTML Karaoke
        let msdf_bg = vec3<f32>(0.025, 0.035, 0.055);
        let glyph_col = mix(vec3<f32>(0.92, 0.96, 1.0), vec3<f32>(0.24, 0.94, 0.78), karaoke_word_aa);
        stage_rgb = mix(msdf_bg, glyph_col, max(msdf_glyph_aa, slug_band_aa * 0.45));
    } else if (lens_mode == 3u) {
        // VEC-12..14 / VEC-16: Story Data Charts (Confidence Ribbon + Sankey + Choropleth Isolines)
        let chart_base = oklab_mix_linear(
            vec3<f32>(0.04, 0.14, 0.24),
            vec3<f32>(0.12, 0.82, 0.88),
            eval_res.charts_rib_choro_axis.w
        );
        let sankey_col = oklab_mix_linear(vec3<f32>(0.12, 0.64, 0.96), vec3<f32>(0.96, 0.52, 0.18), canvas_uv.x);
        var ch_rgb = mix(chart_base, vec3<f32>(0.28, 0.92, 0.62), eval_res.charts_rib_choro_axis.y);
        ch_rgb = mix(ch_rgb, vec3<f32>(0.98, 0.96, 0.88), eval_res.charts_rib_choro_axis.x);
        ch_rgb = mix(ch_rgb, sankey_col, sankey_flow_aa * 0.65);
        stage_rgb = ch_rgb + vec3<f32>(0.88, 0.86, 0.72) * eval_res.charts_rib_choro_axis.z * 0.28;
    } else if (lens_mode == 4u) {
        // VEC-15 / VEC-18 / VEC-19 / VEC-21: Diegetic 3D HUD, Dual-Bone Rig & OTIO Drawover
        let hud_bg = mix(vec3<f32>(0.03, 0.05, 0.09), vec3<f32>(0.14, 0.48, 0.78), eval_res.diegetic_rig_spring.z * 0.65);
        stage_rgb = mix(hud_bg, vec3<f32>(0.98, 0.42, 0.18), otio_stroke_aa * 0.88);
    } else if (lens_mode == 5u) {
        // VEC-20 / VEC-22: CMYK TAC<=300% GCR Proofing & 4-Plate Angled AM Screen
        let ink_c = vec3<f32>(1.0 - am_cyan_aa * 0.88, 1.0, 1.0);
        let ink_m = vec3<f32>(1.0, 1.0 - am_mag_aa * 0.88, 1.0);
        let ink_y = vec3<f32>(1.0, 1.0, 1.0 - am_yel_aa * 0.88);
        let ink_k = vec3<f32>(1.0 - am_blk_aa * 0.92);
        let screen_lin = srgb_to_linear_exact(clamp(ink_c * ink_m * ink_y * ink_k, vec3<f32>(0.02), vec3<f32>(0.98)));
        stage_rgb = mix(eval_res.proof_rgb_tac.xyz, screen_lin, 0.45);
    } else if (lens_mode == 6u) {
        // VEC-22 / VEC-23: Zero-CSS Squircle Glass & Raymarched 3D Holographic Icon Badge
        let glass_fill = eval_res.hdr_vector_rgba.xyz * 0.52 + vec3<f32>(0.06, 0.14, 0.22);
        stage_rgb = mix(stage_rgb * 0.4, glass_fill, glass_squircle_pair.x * 0.85)
            + vec3<f32>(0.34, 0.82, 1.0) * glass_squircle_pair.y * 0.65;
        stage_rgb = mix(stage_rgb, vec3<f32>(0.24, 0.92, 0.88), eval_res.csg_icon_aura_rgba.y * 0.72);
    } else if (lens_mode >= 7u) {
        // VEC-24: Epistemic Citation Aura Disclosure & Schema-134 Provenance Audit
        var wave_smp: EmfWaveSample;
        wave_smp.radiance4 = eval_res.rad4;
        wave_smp.stokes_quv = eval_res.stokes_quv_dolp.xyz;
        wave_smp.kelvin_hint = 6500.0;
        wave_smp.band_mask = EMF_BAND_ALL_BIOPHYSICAL;
        wave_smp.source_class = EMF_SRC_CONSTITUTIVE_BIOPHYSICAL;
        stage_rgb = emf_project_standpoint_linear_srgb(
            wave_smp,
            lambdas_nm,
            EMF_STANDPOINT_SCHEMA134_AUDIT,
            iso_contour_aa
        );
    }

    // Composite VEC-07 16-bit HDR overlay & VEC-24 Epistemic Citation Aura Disclosure
    let hdr_overlay = vec07_hdr16f_vector_over_video(
        vec4<f32>(stage_rgb, 1.0),
        vec4<f32>(vec3<f32>(0.08, 0.72, 0.92) * eval_res.csg_icon_aura_rgba.z, eval_res.csg_icon_aura_rgba.z * 0.85)
    );
    let safe_stage = select(
        hdr_overlay.xyz,
        vec3<f32>(0.045, 0.052, 0.064),
        eval_res.sanctuary_redacted != 0u
    );

    let bg_rgb = mix(vec3<f32>(0.010, 0.014, 0.022), vec3<f32>(0.026, 0.040, 0.058), tile_grid_aa * 0.42);
    let composited = mix(bg_rgb, safe_stage, artboard_cov) + vec3<f32>(0.14, 0.44, 0.68) * artboard_rim * 0.38;

    // Oklab perceptual grading -> AgX/ACES/PBR-Neutral tonemap -> Anvil sRGB encoding -> IGN triangular dithering
    let graded = grade_oklab_perceptual(
        max(composited, vec3<f32>(1.0e-5)),
        vec_u.time_exposure_grade.y,
        vec_u.time_exposure_grade.z,
        vec_u.time_exposure_grade.w
    );
    let curve_id = vec_u.dispatch_flags.z & 3u;
    let mapped = vec_comp_tonemap_curve(graded, curve_id, 0.0);
    let encode_srgb = (COLOR_OUTPUT_ENCODING == 0u) || (COLOR_OUTPUT_ENCODING == 2u);
    let encoded = select(mapped, linear_to_srgb_exact(mapped), encode_srgb);

    let dither_tri = vec_comp_ign_dither_triangle(vs_in.pos.xy, frame_idx);
    let dither_amp = dither_gain / 255.0;
    let dither_rgb = vec3<f32>(dither_tri, -dither_tri * 0.85, dither_tri * 0.92) * dither_amp;
    return vec4<f32>(clamp(encoded + dither_rgb, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
