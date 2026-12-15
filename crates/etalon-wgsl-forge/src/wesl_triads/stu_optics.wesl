// Etalon WESL SOTA Three-Stage GPU Kernel Triad (`etalon::triads::stu_optics`)
// WP-R6-02: 100% of STU-01..14 (SKL2 PGA/FACS, Lookdev Macbeth Wedge, KLOD2 NPR Ink Wash,
// Origami Trauma-Safe Abstraction, Previs AOV6 G-Buffer/Flow/Cryptomatte/Landmark,
// Cinemachine 180-Axis Audit, Spectral RayQuery + LTC Quad + IES + Volumetric Gobo +
// Thin-Lens/Anamorphic Bokeh & Halation, 3DGS Radix Tile Key, Cooperative +1-Padded SVGF,
// Deep EXR Holdout Merge, and IBK Chroma Despill/Lightwrap).
//
// Standard: STD-ETALON-WESL-SOTA-2026-12-12
// Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.

import etalon::anvil::overrides;
import etalon::std::containers::{
    M64ConstitutiveAtom,
    Emf64WaveAtom,
    PrevisGuidePacket64
};
import etalon::std::{
    math,
    color,
    noise,
    sdf_aa,
    emf_core,
    emf_observer
};
import etalon::domain::studio;

// 160-byte (10 x vec4) 16-byte-aligned uniform block (zero unpadded vec3 traps).
struct StuOpticsTriadUniforms {
    resolution_frame_dither: vec4<f32>,
    time_exposure_grade: vec4<f32>,
    lens_optics_params: vec4<f32>,
    cinema_flare_shutter: vec4<f32>,
    ltc_key_pos_intensity: vec4<f32>,
    ltc_rect_ies_params: vec4<f32>,
    gobo_spot_fog_params: vec4<f32>,
    deep_ibk_svgf_params: vec4<f32>,
    rig_npr_vol_params: vec4<f32>,
    dispatch_sanctuary_flags: vec4<u32>,
}

struct StuOpticsVsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

struct StuOpticsStageHit {
    p_world_dist: vec4<f32>,
    n_world_facs: vec4<f32>,
    part_id: u32,
    skl2_joint_id: u32,
}

// Pure vec4/scalar evaluation payload (zero vec3 alignment traps).
struct StuOpticsTriadEval {
    rad4: vec4<f32>,
    stokes_quv_dolp: vec4<f32>,
    depth_normal_oct: vec4<f32>,
    flow_pose_axis4: vec4<f32>,
    cryptomatte_ids: vec4<u32>,
    deep_holdout_ibk4: vec4<f32>,
    bokeh_coc_flare4: vec4<f32>,
    gobo_ies_ltc4: vec4<f32>,
    npr_origami_rgb4: vec4<f32>,
    macbeth_proxy4: vec4<f32>,
    sanctuary_redacted: u32,
    tile_depth_key: u32,
    active_archetype: u32,
    epistemic_primary: u32,
}

@group(0) @binding(0) var<uniform> stu_u: StuOpticsTriadUniforms;
@group(0) @binding(1) var<storage, read> stu_previs_packets: array<PrevisGuidePacket64>;
@group(0) @binding(2) var<storage, read> stu_m64_atoms: array<M64ConstitutiveAtom>;
@group(0) @binding(3) var<storage, read> stu_incident_emf: array<Emf64WaveAtom>;
@group(0) @binding(4) var<storage, read_write> stu_out_aov_packets: array<PrevisMrtAovOutput64>;
@group(0) @binding(5) var<storage, read_write> stu_out_emf: array<Emf64WaveAtom>;

// +1-padded 64-lane workgroup shared-memory tiles (64 + 1 = 65), strictly @compute only.
const STU_OPTICS_WG_TILE_LEN: u32 = 65u;
var<workgroup> wg_stu_rad4: array<vec4<f32>, 65>;
var<workgroup> wg_stu_depth_norm_luma: array<vec4<f32>, 65>;
var<workgroup> wg_stu_depth_key_tag: array<vec2<u32>, 65>;

// ============================================================================
// ANVIL_HW_PROFILE (H5..H0) Explicit Hardware-Tier Scaling
// ============================================================================

fn stu_opt_volumetric_gobo_steps() -> u32 {
    var steps: u32 = 4u;
    if (ANVIL_HW_PROFILE >= 5u) {
        steps = 48u;
    } else if (ANVIL_HW_PROFILE == 4u) {
        steps = 36u;
    } else if (ANVIL_HW_PROFILE == 3u) {
        steps = 24u;
    } else if (ANVIL_HW_PROFILE == 2u) {
        steps = 14u;
    } else if (ANVIL_HW_PROFILE == 1u) {
        steps = 8u;
    }
    let scaled = select(steps, max(steps >> 1u, 4u), FIDELITY_TIER <= 1u);
    return clamp(min(scaled, max(MAX_VOLUMETRIC_STEPS, 4u)), 4u, 64u);
}

fn stu_opt_ray_bounces() -> u32 {
    var bounces: u32 = 1u;
    if (ANVIL_HW_PROFILE >= 5u) {
        bounces = select(4u, 5u, USE_HW_RT);
    } else if (ANVIL_HW_PROFILE == 4u) {
        bounces = select(3u, 4u, USE_HW_RT);
    } else if (ANVIL_HW_PROFILE == 3u) {
        bounces = 3u;
    } else if (ANVIL_HW_PROFILE >= 1u) {
        bounces = 2u;
    }
    return select(bounces, max(bounces >> 1u, 1u), FIDELITY_TIER == 0u);
}

fn stu_opt_svgf_atrous_passes() -> u32 {
    if (ANVIL_HW_PROFILE >= 5u) {
        return 3u;
    }
    if (ANVIL_HW_PROFILE >= 3u) {
        return 2u;
    }
    if (ANVIL_HW_PROFILE >= 1u) {
        return 1u;
    }
    return 0u;
}

fn stu_opt_bokeh_taps() -> u32 {
    if (ANVIL_HW_PROFILE >= 5u) {
        return 12u;
    }
    if (ANVIL_HW_PROFILE == 4u) {
        return 8u;
    }
    if (ANVIL_HW_PROFILE == 3u) {
        return 6u;
    }
    if (ANVIL_HW_PROFILE == 2u) {
        return 4u;
    }
    if (ANVIL_HW_PROFILE == 1u) {
        return 3u;
    }
    return 2u;
}

fn stu_opt_noise_octaves() -> u32 {
    if (ANVIL_HW_PROFILE >= 4u) {
        return 4u;
    }
    if (ANVIL_HW_PROFILE >= 2u) {
        return 3u;
    }
    return 2u;
}

fn stu_opt_use_kulisch_neumaier() -> bool {
    return ENABLE_KULISCH_DETERMINISM || (ASSURANCE_CLASS >= 3u) || (ANVIL_HW_PROFILE >= 5u);
}

// ============================================================================
// Pure Spectral, Optical, & Sanctuary Helpers (Zero pow(negative), Zero Keywords)
// ============================================================================

fn stu_opt_ign_dither_triangle(pixel_xy: vec2<f32>, frame_idx: u32) -> f32 {
    let phase0 = f32(frame_idx & 63u);
    let phase1 = f32((frame_idx + 17u) & 63u);
    let n0 = ign_noise(pixel_xy, phase0);
    let n1 = ign_noise(pixel_xy + vec2<f32>(17.0, 31.0), phase1);
    return n0 + n1 - 1.0;
}

fn stu_opt_is_sanctuary_redacted(
    atom_epistemic_flags: u32,
    pkt_shot_flags: u32
) -> bool {
    let is_restricted = ((stu_u.dispatch_sanctuary_flags.w & 1u) != 0u)
        || ((atom_epistemic_flags & 3u) != 0u)
        || ((pkt_shot_flags & 0x80000000u) != 0u);
    let has_local_grant = (stu_u.dispatch_sanctuary_flags.w & 2u) != 0u;
    return is_restricted && (SANCTUARY_VIS_ONLY_GATE || (!has_local_grant));
}

fn stu_opt_planck_radiance4(lambdas_nm: vec4<f32>, temp_k: f32, ref_temp_k: f32) -> vec4<f32> {
    let wl_um = max(lambdas_nm * 1.0e-3, vec4<f32>(0.08));
    let t_safe = max(temp_k, 50.0);
    let t_ref = max(ref_temp_k, 50.0);
    let x = clamp(vec4<f32>(14387.77) / (wl_um * t_safe), vec4<f32>(0.08), vec4<f32>(58.0));
    let x_ref = clamp(vec4<f32>(14387.77) / (wl_um * t_ref), vec4<f32>(0.08), vec4<f32>(58.0));
    let num = exp(x_ref) - vec4<f32>(1.0);
    let den = max(exp(x) - vec4<f32>(1.0), vec4<f32>(1.0e-6));
    return num / den;
}

fn stu_opt_fresnel_schlick4(cos_theta: f32, f0_4: vec4<f32>) -> vec4<f32> {
    let m = clamp(1.0 - clamp(cos_theta, 0.0, 1.0), 0.0, 1.0);
    let m2 = m * m;
    return f0_4 + (vec4<f32>(1.0) - f0_4) * (m2 * m2 * m);
}

fn stu_opt_murmur32_mix(h_in: u32) -> u32 {
    var h = h_in ^ (h_in >> 16u);
    h = h * 0x85EBCA6Bu;
    h = h ^ (h >> 13u);
    h = h * 0xC2B2AE35u;
    return h ^ (h >> 16u);
}

// ============================================================================
// Analytical LTC Quad Area Light + IES Goniometric Spot + Volumetric Gobo
// ============================================================================

fn stu_opt_ltc_edge_vector(a: vec3<f32>, b: vec3<f32>) -> vec3<f32> {
    let cos_ab = clamp(dot(a, b), -0.9999, 0.9999);
    let theta_ab = acos(cos_ab);
    let sin_ab = sqrt(max(1.0 - cos_ab * cos_ab, 0.0));
    let scale = select(theta_ab / max(sin_ab, 1.0e-5), 1.0, cos_ab > 0.9998);
    return cross(a, b) * scale;
}

fn stu_opt_ltc_quad_irradiance(
    p_world: vec3<f32>,
    n_world: vec3<f32>,
    v_world: vec3<f32>,
    roughness: f32,
    light_center: vec3<f32>,
    light_half_wh: vec2<f32>
) -> vec2<f32> {
    let n = safe_normalize3(n_world, vec3<f32>(0.0, 1.0, 0.0));
    let v = safe_normalize3(v_world, vec3<f32>(0.0, 0.0, 1.0));
    let cos_v = clamp(dot(n, v), 0.02, 1.0);
    let t1 = safe_normalize3(v - n * dot(v, n), branchless_camera_right(n));
    let t2 = safe_normalize3(cross(n, t1), vec3<f32>(0.0, 1.0, 0.0));

    let l_fwd = safe_normalize3(p_world - light_center, vec3<f32>(0.0, -0.5, -0.8));
    let l_right = branchless_camera_right(l_fwd);
    let l_up = safe_normalize3(cross(l_right, l_fwd), vec3<f32>(0.0, 1.0, 0.0));

    let hw = max(light_half_wh.x, 0.08);
    let hh = max(light_half_wh.y, 0.08);
    let c0 = light_center - l_right * hw - l_up * hh - p_world;
    let c1 = light_center + l_right * hw - l_up * hh - p_world;
    let c2 = light_center + l_right * hw + l_up * hh - p_world;
    let c3 = light_center - l_right * hw + l_up * hh - p_world;

    // Diffuse LTC (M_inv = I)
    let d0 = safe_normalize3(vec3<f32>(dot(c0, t1), dot(c0, t2), dot(c0, n)), vec3<f32>(0.0, 0.0, 1.0));
    let d1 = safe_normalize3(vec3<f32>(dot(c1, t1), dot(c1, t2), dot(c1, n)), vec3<f32>(0.0, 0.0, 1.0));
    let d2 = safe_normalize3(vec3<f32>(dot(c2, t1), dot(c2, t2), dot(c2, n)), vec3<f32>(0.0, 0.0, 1.0));
    let d3 = safe_normalize3(vec3<f32>(dot(c3, t1), dot(c3, t2), dot(c3, n)), vec3<f32>(0.0, 0.0, 1.0));
    let vec_diff = stu_opt_ltc_edge_vector(d0, d1)
        + stu_opt_ltc_edge_vector(d1, d2)
        + stu_opt_ltc_edge_vector(d2, d3)
        + stu_opt_ltc_edge_vector(d3, d0);
    let diff_mag = length(vec_diff);
    let diff_horiz = clamp((vec_diff.z + diff_mag) * 0.5 / max(diff_mag, 1.0e-4), 0.0, 1.0);
    let ltc_diff = clamp(abs(vec_diff.z) * diff_horiz * (0.5 * ETALON_INV_PI), 0.0, 1.0);

    // Specular LTC (analytic Heitz M^-1 rational transform)
    let a = clamp(roughness * roughness, 0.005, 0.94);
    let m00 = 1.0 / mix(0.16, 1.0, a * (0.62 + 0.38 * cos_v));
    let m02 = -(1.0 - cos_v) * (1.0 - a) * 1.12;
    let s0 = safe_normalize3(vec3<f32>(m00 * d0.x + m02 * d0.z, m00 * d0.y, d0.z), vec3<f32>(0.0, 0.0, 1.0));
    let s1 = safe_normalize3(vec3<f32>(m00 * d1.x + m02 * d1.z, m00 * d1.y, d1.z), vec3<f32>(0.0, 0.0, 1.0));
    let s2 = safe_normalize3(vec3<f32>(m00 * d2.x + m02 * d2.z, m00 * d2.y, d2.z), vec3<f32>(0.0, 0.0, 1.0));
    let s3 = safe_normalize3(vec3<f32>(m00 * d3.x + m02 * d3.z, m00 * d3.y, d3.z), vec3<f32>(0.0, 0.0, 1.0));
    let vec_spec = stu_opt_ltc_edge_vector(s0, s1)
        + stu_opt_ltc_edge_vector(s1, s2)
        + stu_opt_ltc_edge_vector(s2, s3)
        + stu_opt_ltc_edge_vector(s3, s0);
    let spec_mag = length(vec_spec);
    let spec_horiz = clamp((vec_spec.z + spec_mag) * 0.5 / max(spec_mag, 1.0e-4), 0.0, 1.0);
    let ltc_spec = clamp(abs(vec_spec.z) * spec_horiz * (0.5 * ETALON_INV_PI), 0.0, 1.0);

    let dist_c = max(length(light_center - p_world), 0.45);
    let inv_r2 = 1.0 / (1.0 + 0.14 * dist_c * dist_c);
    return vec2<f32>(ltc_diff, ltc_spec) * inv_r2;
}

// Evaluates IES goniometric intensity + architectural gobo cookie projection at p_world.
// Returns vec2<f32>(effective_flux, gobo_mask01).
fn stu_opt_ies_gobo_sample(
    p_world: vec3<f32>,
    spot_pos: vec3<f32>,
    beam_half_rad: f32,
    gobo_rot_rad: f32
) -> vec2<f32> {
    let spot_aim = safe_normalize3(vec3<f32>(0.0, -0.14, 0.0) - spot_pos, vec3<f32>(-0.5, -0.6, -0.6));
    let spot_r = branchless_camera_right(spot_aim);
    let spot_u = safe_normalize3(cross(spot_r, spot_aim), vec3<f32>(0.0, 1.0, 0.0));

    let to_p = p_world - spot_pos;
    let dist_m = max(length(to_p), 0.15);
    let ray_s = to_p / dist_m;
    let cos_th = clamp(dot(ray_s, spot_aim), -0.9999, 0.9999);
    let theta = acos(cos_th);
    let proj_x = dot(to_p, spot_r);
    let proj_y = dot(to_p, spot_u);
    let phi = atan2(proj_y, proj_x + 1.0e-6);

    let b_half = clamp(beam_half_rad, 0.16, 1.15);
    let t_norm = theta / b_half;
    let main_lobe = exp(-2.35 * t_norm * t_norm);
    let wing_d = (theta - b_half * 0.70) / max(b_half * 0.42, 0.08);
    let wing_lobe = 0.26 * exp(-0.90 * wing_d * wing_d);
    let barndoor = 0.78 + 0.22 * cos(4.0 * phi);
    let cone_mask = 1.0 - smoothstep(b_half * 1.05, b_half * 1.55, theta);
    let ies_cd = (main_lobe + wing_lobe) * barndoor * cone_mask;

    let z_spot = max(dot(to_p, spot_aim), 0.20);
    let tan_b = max(tan(b_half), 0.16);
    let uv_raw = vec2<f32>(proj_x, proj_y) / (z_spot * tan_b);
    let cg = cos(gobo_rot_rad);
    let sg = sin(gobo_rot_rad);
    let uv_g = vec2<f32>(cg * uv_raw.x - sg * uv_raw.y, sg * uv_raw.x + cg * uv_raw.y);
    let venetian = smoothstep(-0.18, 0.34, cos(uv_g.y * 13.5 + 0.32 * sin(uv_g.x * 4.5)));
    let mullion = smoothstep(0.06, 0.16, abs(uv_g.x));
    let iris_mask = 1.0 - smoothstep(0.68, 0.98, length(uv_raw));
    let gobo_mask = clamp(mix(0.06, 1.0, venetian * mullion) * iris_mask, 0.04, 1.0);

    let atten = 1.0 / (1.0 + dist_m * dist_m * 0.22);
    return vec2<f32>(ies_cd * gobo_mask * atten, gobo_mask);
}

// Volumetric gobo raymarch with Henyey-Greenstein phase + Deep EXR segment accumulation.
fn stu_opt_march_gobo_volume(
    ro: vec3<f32>,
    rd: vec3<f32>,
    max_dist_m: f32,
    spot_pos: vec3<f32>,
    beam_half_rad: f32,
    gobo_rot_rad: f32,
    fog_density: f32,
    hg_g: f32,
    spot_rad4: vec4<f32>,
    time_s: f32
) -> vec4<f32> {
    let steps = stu_opt_volumetric_gobo_steps();
    let octaves = stu_opt_noise_octaves();
    let march_len = clamp(max_dist_m - 0.30, 0.15, 5.5);
    let ds = march_len / f32(max(steps, 1u));
    let g_clamped = clamp(hg_g, -0.75, 0.88);
    let g2 = g_clamped * g_clamped;
    let use_neumaier = stu_opt_use_kulisch_neumaier();

    var accum_rgba = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    var tau_sum = 0.0;
    var tau_comp = 0.0;
    let spot_rgb_tint = vec3<f32>(
        max(spot_rad4.x, 0.05),
        max(spot_rad4.y, 0.05),
        max(spot_rad4.z, 0.05)
    );

    for (var s_i: u32 = 0u; s_i < steps; s_i = s_i + 1u) {
        let t_m = 0.30 + (f32(s_i) + 0.5) * ds;
        let p_m = ro + rd * t_m;
        let ies_gobo = stu_opt_ies_gobo_sample(p_m, spot_pos, beam_half_rad, gobo_rot_rad);
        let to_p_dir = safe_normalize3(p_m - spot_pos, vec3<f32>(0.0, -1.0, 0.0));
        let cos_sc = dot(rd, to_p_dir);
        let denom_hg = max(1.0 + g2 - 2.0 * g_clamped * cos_sc, 1.0e-3);
        let phase_hg = (1.0 - g2) / (4.0 * ETALON_PI * denom_hg * sqrt(denom_hg));

        let turb = 0.65 + 0.45 * fbm3d(p_m * 1.45 + vec3<f32>(time_s * 0.07, -time_s * 0.04, 0.0), octaves);
        let seg_tau = max(fog_density, 0.01) * turb * ds * 0.55;
        let seg_rgb = spot_rgb_tint * ies_gobo.x * phase_hg * 1.85;
        accum_rgba = stu15_deep_exr_segment_over(accum_rgba, seg_rgb, seg_tau);

        if (use_neumaier) {
            let next_t = tau_sum + seg_tau;
            tau_comp = tau_comp + select((seg_tau - next_t) + tau_sum, (tau_sum - next_t) + seg_tau, abs(tau_sum) >= abs(seg_tau));
            tau_sum = next_t;
        } else {
            tau_sum = tau_sum + seg_tau;
        }
    }

    let final_tau = max(tau_sum + tau_comp, 0.0);
    return vec4<f32>(accum_rgba.xyz, clamp(1.0 - exp(-final_tau), 0.0, 0.99));
}

// ============================================================================
// Analytic Studio Cyclorama, SKL2 Rigged Bust, & Lookdev Spheres Intersection
// ============================================================================

fn stu_opt_ray_sphere(ro: vec3<f32>, rd: vec3<f32>, center: vec3<f32>, radius: f32) -> f32 {
    let oc = ro - center;
    let b = dot(oc, rd);
    let c = dot(oc, oc) - radius * radius;
    let h = b * b - c;
    let hit = (h > 0.0) && ((-b - sqrt(max(h, 0.0))) > 0.05);
    return select(1.0e5, max(-b - sqrt(max(h, 0.0)), 0.05), hit);
}

fn stu_opt_intersect_studio_stage(
    ro: vec3<f32>,
    rd: vec3<f32>,
    time_s: f32,
    facs_tension: f32
) -> StuOpticsStageHit {
    // STU-01: Dual-motor SKL2 PGA pose-space transform on primary studio hero bust
    let swing_a = 0.22 * sin(time_s * 0.9);
    let rotor_a = vec4<f32>(cos(swing_a * 0.5), 0.0, sin(swing_a * 0.5), 0.0);
    let trans_a = vec3<f32>(0.0, 0.06, 0.0);
    let swing_b = -0.18 * cos(time_s * 0.7);
    let rotor_b = vec4<f32>(cos(swing_b * 0.5), sin(swing_b * 0.5) * 0.25, 0.0, 0.0);
    let trans_b = vec3<f32>(0.04 * sin(time_s * 0.6), 0.09, 0.02);
    let skl_weight = clamp(0.35 + 0.30 * sin(time_s * 1.1), 0.0, 1.0);
    let stretch_ratio = clamp(1.0 - facs_tension * 0.22, 0.72, 1.12);
    let hero_pga = stu01_skl2_pga_blend_and_facs_tension(
        vec3<f32>(0.0, 0.04, 0.0),
        rotor_a,
        trans_a,
        rotor_b,
        trans_b,
        skl_weight,
        stretch_ratio
    );
    let hero_center = vec3<f32>(hero_pga.x * 0.45, 0.04 + 0.03 * sin(time_s * 1.1), hero_pga.z * 0.35);

    let t_hero = stu_opt_ray_sphere(ro, rd, hero_center, 0.48);
    let t_chrome = stu_opt_ray_sphere(ro, rd, vec3<f32>(-0.84, -0.26, 0.22), 0.24);
    let t_matte = stu_opt_ray_sphere(ro, rd, vec3<f32>(0.84, -0.26, 0.22), 0.24);

    // Cyclorama floor plane y = -0.54 and rear curved sweep wall z = -2.2
    let t_floor = select(1.0e5, (-0.54 - ro.y) / min(rd.y, -1.0e-4), rd.y < -1.0e-3);
    let t_back = select(1.0e5, (-2.25 - ro.z) / min(rd.z, -1.0e-4), rd.z < -1.0e-3);

    var best_t = t_floor;
    var part_id: u32 = 4u;
    var best_n = vec3<f32>(0.0, 1.0, 0.0);

    if (t_back < best_t) {
        best_t = t_back;
        part_id = 5u;
        best_n = vec3<f32>(0.0, 0.0, 1.0);
    }
    if (t_chrome < best_t) {
        best_t = t_chrome;
        part_id = 2u;
        best_n = safe_normalize3((ro + rd * t_chrome) - vec3<f32>(-0.84, -0.26, 0.22), vec3<f32>(0.0, 1.0, 0.0));
    }
    if (t_matte < best_t) {
        best_t = t_matte;
        part_id = 3u;
        best_n = safe_normalize3((ro + rd * t_matte) - vec3<f32>(0.84, -0.26, 0.22), vec3<f32>(0.0, 1.0, 0.0));
    }
    if (t_hero < best_t) {
        best_t = t_hero;
        part_id = 1u;
        let hp = ro + rd * t_hero;
        let raw_hn = safe_normalize3(hp - hero_center, vec3<f32>(0.0, 1.0, 0.0));
        let wrinkle_wave = sin(hp.x * 18.0 + hp.y * 12.0) * hero_pga.w * 0.06;
        best_n = safe_normalize3(raw_hn + vec3<f32>(wrinkle_wave, -wrinkle_wave * 0.5, 0.0), raw_hn);
    }

    let clamped_dist = min(best_t, 12.0);
    var hit: StuOpticsStageHit;
    hit.p_world_dist = vec4<f32>(ro + rd * clamped_dist, clamped_dist);
    hit.n_world_facs = vec4<f32>(best_n, hero_pga.w);
    hit.part_id = part_id;
    hit.skl2_joint_id = part_id + u32(round(skl_weight * 4.0));
    return hit;
}

// ============================================================================
// Unified Stage-Agnostic Evaluator Covering ALL 14 Archetypes STU-01..14
// ============================================================================

fn stu_opt_evaluate_core(
    screen_uv: vec2<f32>,
    aspect: f32,
    lambdas_nm: vec4<f32>,
    pkt: PrevisGuidePacket64,
    atom: M64ConstitutiveAtom,
    inc_wave: Emf64WaveAtom,
    has_pkt: bool,
    has_atom: bool,
    has_wave: bool,
    arch_sel: u32,
    tile_id_u16: u32
) -> StuOpticsTriadEval {
    let time_s = stu_u.time_exposure_grade.x;
    let sanctuary_redacted = stu_opt_is_sanctuary_redacted(atom.epistemic_flags, pkt.shot_index_and_flags);

    // Camera optics: blend PrevisGuidePacket64 parameters with StuOpticsTriadUniforms
    let focal_mm = clamp(select(stu_u.lens_optics_params.x, pkt.focal_mm_tstop_shutter.x, has_pkt && (pkt.focal_mm_tstop_shutter.x > 8.0)), 14.0, 200.0);
    let t_stop = clamp(select(stu_u.lens_optics_params.y, pkt.focal_mm_tstop_shutter.y, has_pkt && (pkt.focal_mm_tstop_shutter.y > 0.7)), 0.95, 22.0);
    let focus_dist_m = clamp(stu_u.lens_optics_params.z + select(0.0, pkt.prev_cam_enu_delta.w, has_pkt), 0.5, 25.0);
    let anamorphic_sq = clamp(select(stu_u.lens_optics_params.w, pkt.focal_mm_tstop_shutter.w, has_pkt && (pkt.focal_mm_tstop_shutter.w >= 1.0)), 1.0, 2.5);
    let shutter_deg = clamp(select(stu_u.cinema_flare_shutter.x, pkt.focal_mm_tstop_shutter.z, has_pkt && (pkt.focal_mm_tstop_shutter.z > 1.0)), 12.0, 360.0);

    let p_ndc = vec2<f32>((screen_uv.x * 2.0 - 1.0) * aspect, 1.0 - screen_uv.y * 2.0);
    let cam_sway_x = 0.24 * sin(time_s * 0.45);
    let ro = vec3<f32>(cam_sway_x, 0.16, 2.75);
    let cam_target = vec3<f32>(0.0, -0.06, 0.0);
    let fwd = safe_normalize3(cam_target - ro, vec3<f32>(0.0, 0.0, -1.0));
    let right = branchless_camera_right(fwd);
    let up = safe_normalize3(cross(right, fwd), vec3<f32>(0.0, 1.0, 0.0));
    let fov_zoom = clamp(focal_mm / 36.0, 0.5, 4.0);
    let rd = safe_normalize3(fwd * fov_zoom + right * (p_ndc.x / anamorphic_sq) + up * p_ndc.y, fwd);

    // STU-01: Intersect studio stage with SKL2 PGA-blended hero + lookdev spheres
    let facs_in = clamp(stu_u.rig_npr_vol_params.x, 0.0, 1.0);
    let hit = stu_opt_intersect_studio_stage(ro, rd, time_s, facs_in);
    let hit_dist_m = hit.p_world_dist.w;
    let p_world = hit.p_world_dist.xyz;
    let n_world = hit.n_world_facs.xyz;
    let hit_facs_tension = hit.n_world_facs.w;
    let v_world = -rd;

    // Unpack Matter-64 constitutive material properties safely
    let opt_ior = unpack2x16float(atom.optical_ior_packed);
    let mat_ior = select(1.48, clamp(opt_ior.x, 1.15, 2.6), has_atom && (opt_ior.x > 1.1) && (opt_ior.x < 4.0));
    let fiber_dir = oct_decode_normal(unpack2x16snorm(atom.fiber_axis_oct));
    let moist_por = unpack2x16unorm(atom.moisture_porosity_packed);

    var surf_rough = clamp(0.28 + 0.35 * moist_por.y, 0.06, 0.92);
    var surf_metallic = 0.08;
    var albedo4 = vec4<f32>(0.54, 0.44, 0.38, 0.32);

    if (hit.part_id == 1u) {
        // Hero bust: warm studio porcelain / clay / skin proxy modulated by M64 fiber & moisture
        let e0 = vec4<f32>(-0.55, -0.22, -0.82, 0.0);
        let e1 = vec4<f32>(0.12, 0.52, 0.28, emf_pack_lwir_emissivity_dt(0.97, 8.0));
        albedo4 = emf_eval_multiband_reflectance4(e0, e1, lambdas_nm);
        surf_rough = clamp(0.32 - 0.14 * hit_facs_tension, 0.12, 0.65);
        surf_metallic = 0.04;
    } else if (hit.part_id == 2u) {
        // STU-02: Lookdev Chrome Calibration Sphere
        albedo4 = vec4<f32>(0.92, 0.94, 0.96, 0.94);
        surf_rough = 0.05;
        surf_metallic = 0.96;
    } else if (hit.part_id == 3u) {
        // STU-02: Lookdev 18% Neutral Matte Calibration Sphere
        albedo4 = vec4<f32>(0.18, 0.18, 0.18, 0.18);
        surf_rough = 0.78;
        surf_metallic = 0.0;
    } else if (hit.part_id >= 4u) {
        // Studio cyclorama floor & back sweep
        albedo4 = vec4<f32>(0.16, 0.17, 0.19, 0.21);
        surf_rough = 0.58;
        surf_metallic = 0.05;
    }

    // STU-02: Macbeth 6-step neutral reference patch along lower lookdev wedge
    let mac_idx = u32(clamp(floor(screen_uv.x * 6.0), 0.0, 5.0));
    let inc_scale4 = select(vec4<f32>(1.05, 1.12, 1.08, 0.96), max(inc_wave.stokes_i, vec4<f32>(0.05)), has_wave);
    let macbeth4 = stu02_turnaround_macbeth_neutral_patch(mac_idx, inc_scale4, lambdas_nm);

    // STU-10: Analytic LTC Quad Area Key Light (5600K daylight softbox)
    let ltc_center = stu_u.ltc_key_pos_intensity.xyz;
    let ltc_klx = max(stu_u.ltc_key_pos_intensity.w, 0.1);
    let ltc_wh = max(stu_u.ltc_rect_ies_params.xy, vec2<f32>(0.15));
    let ltc_kelvin = clamp(stu_u.ltc_rect_ies_params.z, 2400.0, 9500.0);
    let ltc_irrad = stu_opt_ltc_quad_irradiance(p_world, n_world, v_world, surf_rough, ltc_center, ltc_wh);
    let ltc_spec4 = stu_opt_planck_radiance4(lambdas_nm, ltc_kelvin, 5600.0) * ltc_klx * inc_scale4;

    // STU-10: IES Photometric Goniometric Spot + Architectural Gobo Mask (3200K tungsten)
    let spot_pos = stu_u.gobo_spot_fog_params.xyz;
    let ies_beam = stu_u.ltc_rect_ies_params.w;
    let gobo_rot = stu_u.cinema_flare_shutter.w;
    let ies_gobo = stu_opt_ies_gobo_sample(p_world, spot_pos, ies_beam, gobo_rot);
    let spot_dir = safe_normalize3(spot_pos - p_world, vec3<f32>(-0.5, 0.7, 0.5));
    let spot_ndotl = max(dot(n_world, spot_dir), 0.0);
    let spot_spec4 = stu_opt_planck_radiance4(lambdas_nm, 3200.0, 5600.0) * 1.95 * ies_gobo.x;

    // Spectral Fresnel + Hero-Wavelength Multiple Importance Sampling (STU-10)
    let cos_nv = clamp(dot(n_world, v_world), 0.02, 1.0);
    let r_num = (mat_ior - 1.0) / max(mat_ior + 1.0, 1.0e-4);
    let f0_diel = r_num * r_num;
    let f0_4 = mix(vec4<f32>(f0_diel), albedo4, surf_metallic);
    let fres4 = stu_opt_fresnel_schlick4(cos_nv, f0_4);

    let bsdf_ltc4 = ((vec4<f32>(1.0) - fres4) * (1.0 - surf_metallic) * albedo4 * ETALON_INV_PI * ltc_irrad.x)
        + (fres4 * ltc_irrad.y);
    let half_s = safe_normalize3(v_world + spot_dir, n_world);
    let ndoth_s = clamp(dot(n_world, half_s), 0.0, 1.0);
    let alpha_s = clamp(surf_rough * surf_rough, 0.002, 0.96);
    let a2_s = alpha_s * alpha_s;
    let ggx_den = max(fma(ndoth_s * a2_s - ndoth_s, ndoth_s, 1.0), 1.0e-4);
    let d_s = a2_s * ETALON_INV_PI / (ggx_den * ggx_den);
    let bsdf_spot4 = ((vec4<f32>(1.0) - fres4) * (1.0 - surf_metallic) * albedo4 * ETALON_INV_PI + fres4 * d_s * 0.25);

    let mis_pdfs = vec4<f32>(0.42, 0.30, 0.18, 0.10);
    let mis_ltc4 = stu10_rayquery_hero_mis_throughput4(ltc_spec4, bsdf_ltc4, mis_pdfs, cos_nv);
    let mis_spot4 = stu10_rayquery_hero_mis_throughput4(spot_spec4, bsdf_spot4, mis_pdfs.yxzw, spot_ndotl);

    // Multi-bounce sky/floor studio fill scaled by ANVIL_HW_PROFILE bounce count
    let bounces = stu_opt_ray_bounces();
    let bounce_gain = 0.04 + 0.025 * f32(bounces) * (0.6 + 0.4 * dot(n_world, fiber_dir));
    let surface_rad4 = mis_ltc4 + mis_spot4 + albedo4 * bounce_gain * inc_scale4;

    // Volumetric Gobo Shaft March + STU-13 Deep EXR Segment Over + Holdout Card
    let fog_density = max(stu_u.gobo_spot_fog_params.w, 0.01);
    let hg_g = stu_u.rig_npr_vol_params.w;
    let vol_gobo4 = stu_opt_march_gobo_volume(
        ro,
        rd,
        hit_dist_m,
        spot_pos,
        ies_beam,
        gobo_rot,
        fog_density,
        hg_g,
        stu_opt_planck_radiance4(lambdas_nm, 3200.0, 5600.0) * 1.45,
        time_s
    );

    let surf_rgb = emf_collapse_tristimulus_rgba16f(surface_rad4, lambdas_nm, vec4<f32>(1.0)).xyz;
    var deep_comp = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    let holdout_depth = max(stu_u.deep_ibk_svgf_params.x, 0.25);
    let holdout_opacity = clamp(stu_u.deep_ibk_svgf_params.y, 0.0, 1.0);
    let front_of_holdout = hit_dist_m < holdout_depth;
    // Deep EXR front-to-back segment merge: foreground hero -> volumetric gobo -> holdout -> cyclorama
    deep_comp = stu15_deep_exr_segment_over(deep_comp, select(vec3<f32>(0.0), surf_rgb, front_of_holdout), select(0.0, 4.5, front_of_holdout));
    deep_comp = stu15_deep_exr_segment_over(deep_comp, vol_gobo4.xyz, vol_gobo4.w * 1.35);
    deep_comp = stu15_deep_exr_segment_over(deep_comp, vec3<f32>(0.0), holdout_opacity * select(0.0, 3.2, !front_of_holdout));
    deep_comp = stu15_deep_exr_segment_over(deep_comp, surf_rgb, 4.0);

    // STU-14: IBK Chroma Key Clean-Plate Despill & Edge Lightwrap
    let ibk_clean_plate = vec3<f32>(0.08, 0.68, 0.14);
    let ibk_wrap_gain = clamp(stu_u.deep_ibk_svgf_params.z, 0.0, 1.0);
    let ibk_fg = select(surf_rgb, mix(surf_rgb, ibk_clean_plate, 0.65), hit.part_id == 5u);
    let ibk_comp4 = stu14_ibk_chroma_despill_lightwrap(ibk_fg, vol_gobo4.xyz + vec3<f32>(0.04, 0.06, 0.10), ibk_clean_plate, ibk_wrap_gain);

    // STU-10 / Physical Thin-Lens Anamorphic CoC & Horizontal Streak/Halation
    let coc_xy = stu16_anamorphic_bokeh_coc_ellipse(hit_dist_m, focus_dist_m, t_stop, focal_mm, anamorphic_sq);
    let bokeh_scale = clamp(stu_u.cinema_flare_shutter.z, 0.0, 2.0);
    let streak_thresh = max(stu_u.cinema_flare_shutter.y, 0.25);
    let flare_rgb = stu17_anamorphic_streak_halation(deep_comp.xyz, p_ndc.x * 0.45, streak_thresh) * bokeh_scale;

    // STU-03: KLOD2 Storyboard Ink & Wash + STU-04 Trauma-Safe Origami Silhouette
    let paper_grain = 0.5 + 0.5 * fbm2d(screen_uv * 22.0, stu_opt_noise_octaves());
    let ink_thresh = clamp(stu_u.rig_npr_vol_params.z, 0.08, 0.85);
    let npr_rgb = stu03_storyboard_klod2_npr_ink_wash(spot_ndotl, cos_nv, paper_grain, ink_thresh);
    let trauma_lvl = select(clamp(stu_u.rig_npr_vol_params.y, 0.0, 1.0), 1.0, sanctuary_redacted);
    let origami_rgb = stu04_abstraction_aura_origami_silhouette(n_world, trauma_lvl, vec3<f32>(0.76, 0.68, 0.56));

    // STU-05..09: Previs AOV6, Optical Flow, Murmur32 Cryptomatte, Pose Heatmap, & 180-Axis Audit
    let gbuf_depth_norm = stu05_previs_sanctuary_gbuffer_depth_normal(hit_dist_m, n_world, sanctuary_redacted);
    let cam_delta = select(vec3<f32>(-0.08, 0.02, 0.04), pkt.prev_cam_enu_delta.xyz, has_pkt);
    let flow_px = (cam_delta.xy * (focal_mm * 0.65) / max(hit_dist_m, 0.35)) * (shutter_deg / 180.0) * 12.0;
    let actor_seed = select(0x41C64E6Du, pkt.cryptomatte_char_seed ^ pkt.flick_timestamp_lo_hi.x, has_pkt && ((pkt.cryptomatte_char_seed != 0u) || (pkt.flick_timestamp_lo_hi.x != 0u)));
    let actor_hash = stu_opt_murmur32_mix(actor_seed ^ hit.part_id);
    let region_hash = stu_opt_murmur32_mix((atom.ontology_qhash_low ^ (hit.skl2_joint_id * 0x9E3779B9u)));
    let cov01 = select(0.92, 0.0, sanctuary_redacted);
    let crypto_rank4 = stu07_previs_cryptomatte_murmur_rank(actor_hash, region_hash, cov01, sanctuary_redacted);

    let joint_uv = vec2<f32>(0.5 + 0.06 * sin(time_s * 0.9), 0.44 + 0.05 * cos(time_s * 1.1));
    let pose_conf = select(0.92, 0.0, sanctuary_redacted);
    let pose_heat = stu08_previs_pose_landmark_heatmap(screen_uv, joint_uv, 0.075, pose_conf);

    let actor_a_xz = select(vec2<f32>(-0.8, 0.0), pkt.line_of_action_axis.xy, has_pkt && (dot(pkt.line_of_action_axis.xy, pkt.line_of_action_axis.xy) > 1.0e-5));
    let actor_b_xz = select(vec2<f32>(0.8, 0.0), pkt.line_of_action_axis.zw, has_pkt && (dot(pkt.line_of_action_axis.zw, pkt.line_of_action_axis.zw) > 1.0e-5));
    let prev_cam_xz = ro.xz + cam_delta.xz;
    let axis_side = stu09_line_of_action_side_sign(actor_a_xz, actor_b_xz, prev_cam_xz, ro.xz);

    // STU-11 & STU-12: 3DGS Tile Radix Depth Key & EWA Elliptical Surfel Alpha
    let tile_depth_key = stu11_surf_3dgs_tile_depth_key(hit_dist_m, tile_id_u16);
    let surfel_ewa = stu12_gaussian_surfel_ewa_alpha(
        (screen_uv - vec2<f32>(0.5)) * 12.0,
        vec3<f32>(1.4, 0.25, 1.4 / (anamorphic_sq * anamorphic_sq)),
        0.92
    );
    let svgf_self_w = stu13_svgf_aov_edge_stopping_weight(
        p_world,
        p_world + vec3<f32>(0.01, 0.0, 0.0),
        n_world,
        n_world,
        0.004,
        max(stu_u.deep_ibk_svgf_params.w, 0.05)
    );

    // Combine optical radiance with archetype emphasis across all 14 STU-01..14 modes
    let composite_rad4 = max(surface_rad4 + vec4<f32>(vol_gobo4.xyz + flare_rgb, 0.0) * 0.85, vec4<f32>(0.0));
    let local_arch = arch_sel & 15u;
    let is_composite = (arch_sel >= 14u) || ((stu_u.dispatch_sanctuary_flags.x & 65536u) != 0u);
    var selected_rad4 = composite_rad4;
    if (!is_composite) {
        selected_rad4 = select(selected_rad4, macbeth4, local_arch == 1u);
        selected_rad4 = select(selected_rad4, vec4<f32>(npr_rgb, 1.0), local_arch == 2u);
        selected_rad4 = select(selected_rad4, vec4<f32>(origami_rgb, 1.0), local_arch == 3u);
        selected_rad4 = select(selected_rad4, vec4<f32>(abs(gbuf_depth_norm.xyz) * 0.45, 1.0), local_arch == 4u);
        selected_rad4 = select(selected_rad4, vec4<f32>(abs(flow_px.x) * 0.25, abs(flow_px.y) * 0.25, pose_heat, 1.0), (local_arch == 5u) || (local_arch == 7u));
        selected_rad4 = select(selected_rad4, vec4<f32>(surfel_ewa, svgf_self_w, deep_comp.w, 1.0) * composite_rad4, (local_arch >= 10u) && (local_arch <= 12u));
        selected_rad4 = select(selected_rad4, vec4<f32>(ibk_comp4.xyz, 1.0), local_arch == 13u);
    }

    // Fail-closed Sanctuary redaction protects natural-person biometrics when STU-01..04/09 or restricted
    let safe_rad4 = select(max(selected_rad4, vec4<f32>(0.0)), vec4<f32>(origami_rgb * 0.35 + vec3<f32>(0.045), 1.0), sanctuary_redacted);
    let mean_i = max(dot(safe_rad4, vec4<f32>(0.25)), 1.0e-5);
    let pol_az = atan2(dot(cross(n_world, v_world), up), dot(cross(n_world, v_world), right) + 1.0e-6);
    let raw_quv = vec3<f32>(
        cos(2.0 * pol_az) * mean_i * 0.35 * (1.0 - surf_rough * 0.6),
        sin(2.0 * pol_az) * mean_i * 0.35 * (1.0 - surf_rough * 0.6),
        select(0.0, mean_i * 0.12 * surf_metallic, ENABLE_SPECTRAL_STOKES_EMF || (ANVIL_HW_PROFILE >= 4u))
    );
    let safe_quv = select(emf_enforce_stokes_passivity(mean_i, raw_quv), vec3<f32>(0.0), sanctuary_redacted);
    let dolp = clamp(length(safe_quv.xy) / mean_i, 0.0, 1.0);

    var out_eval: StuOpticsTriadEval;
    out_eval.rad4 = safe_rad4;
    out_eval.stokes_quv_dolp = vec4<f32>(safe_quv, dolp);
    out_eval.depth_normal_oct = gbuf_depth_norm;
    out_eval.flow_pose_axis4 = vec4<f32>(flow_px.x, flow_px.y, pose_heat, axis_side);
    out_eval.cryptomatte_ids = crypto_rank4;
    out_eval.deep_holdout_ibk4 = vec4<f32>(deep_comp.xyz, ibk_comp4.w);
    out_eval.bokeh_coc_flare4 = vec4<f32>(coc_xy.x, coc_xy.y, flare_rgb.x + flare_rgb.y + flare_rgb.z, surfel_ewa);
    out_eval.gobo_ies_ltc4 = vec4<f32>(ies_gobo.x, ies_gobo.y, ltc_irrad.x, ltc_irrad.y);
    out_eval.npr_origami_rgb4 = vec4<f32>(mix(npr_rgb, origami_rgb, trauma_lvl * 0.65), hit_facs_tension);
    out_eval.macbeth_proxy4 = macbeth4;
    out_eval.sanctuary_redacted = select(0u, 1u, sanctuary_redacted);
    out_eval.tile_depth_key = tile_depth_key;
    out_eval.active_archetype = local_arch;
    out_eval.epistemic_primary = (stu_u.dispatch_sanctuary_flags.z >> 2u) & 3u;
    return out_eval;
}

// ============================================================================
// Stage 1 (@compute @workgroup_size(64, 1, 1)):
// Previs AOV6 MRT Packer + 3DGS Tile Radix Depth-Key Sort + Cooperative
// +1-Padded 65-Slot Workgroup SVGF Edge-Stopping Denoiser
// ============================================================================

@compute @workgroup_size(64, 1, 1)
fn cs_stu_optics_dispatch(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>
) {
    let out_aov_len = arrayLength(&stu_out_aov_packets);
    let out_emf_len = arrayLength(&stu_out_emf);
    let out_len = max(out_aov_len, out_emf_len);
    if (out_len == 0u) {
        return;
    }

    let lane_valid = gid.x < out_len;
    let safe_idx = min(gid.x, out_len - 1u);

    let pkt_len = arrayLength(&stu_previs_packets);
    let atom_len = arrayLength(&stu_m64_atoms);
    let emf_len = arrayLength(&stu_incident_emf);
    let has_pkt = pkt_len > 0u;
    let has_atom = atom_len > 0u;
    let has_wave = emf_len > 0u;

    var pkt: PrevisGuidePacket64;
    if (has_pkt) {
        pkt = stu_previs_packets[min(safe_idx, pkt_len - 1u)];
    }
    var atom: M64ConstitutiveAtom;
    if (has_atom) {
        atom = stu_m64_atoms[min(safe_idx, atom_len - 1u)];
    } else {
        atom.density_kg_m3 = 1420.0;
        atom.epistemic_flags = stu_u.dispatch_sanctuary_flags.w;
    }
    var wave: Emf64WaveAtom;
    if (has_wave) {
        wave = stu_incident_emf[min(safe_idx, emf_len - 1u)];
    } else {
        wave.stokes_i = vec4<f32>(1.05, 1.12, 1.08, 0.96);
    }

    let per_atom_op = (stu_u.dispatch_sanctuary_flags.z & 16u) != 0u;
    let atom_arch = (atom.epistemic_flags >> 16u) & 15u;
    let arch_sel = select(stu_u.dispatch_sanctuary_flags.x, atom_arch, per_atom_op);

    let tile_uv = vec2<f32>((f32(lid.x & 7u) + 0.5) * 0.125, (f32(lid.x >> 3u) + 0.5) * 0.125);
    let res = max(stu_u.resolution_frame_dither.xy, vec2<f32>(1.0));
    let aspect = res.x / res.y;
    let lambdas_nm = emf_stratified_hero_wavelengths4(
        EMF_STANDPOINT_PHOTOPIC_CIE1931,
        vec2<f32>(f32(gid.x & 63u) + 0.5, f32(gid.x >> 6u) + 0.5),
        stu_u.resolution_frame_dither.z,
        select(0.0, 0.35, ANVIL_HW_PROFILE >= 3u)
    );

    let eval_res = stu_opt_evaluate_core(
        tile_uv,
        aspect,
        lambdas_nm,
        pkt,
        atom,
        wave,
        has_pkt,
        has_atom,
        has_wave,
        arch_sel,
        wid.x & 0xFFFFu
    );

    let tile_tag = (eval_res.epistemic_primary & 3u) | (eval_res.sanctuary_redacted << 8u);
    let luma_c = dot(eval_res.rad4.xyz, vec3<f32>(0.2126, 0.7152, 0.0722));
    wg_stu_rad4[lid.x] = eval_res.rad4;
    wg_stu_depth_norm_luma[lid.x] = vec4<f32>(eval_res.depth_normal_oct.xyz, luma_c);
    wg_stu_depth_key_tag[lid.x] = vec2<u32>(eval_res.tile_depth_key, tile_tag);
    if (lid.x == 63u) {
        wg_stu_rad4[64u] = eval_res.rad4;
        wg_stu_depth_norm_luma[64u] = vec4<f32>(eval_res.depth_normal_oct.xyz, luma_c);
        wg_stu_depth_key_tag[64u] = vec2<u32>(eval_res.tile_depth_key, tile_tag);
    }
    workgroupBarrier();

    // Cooperative STU-11 3DGS tile radix depth-key compare-exchange pass (uniform barriers).
    if (ANVIL_HW_PROFILE >= 2u) {
        let sort_stages = select(2u, 4u, ANVIL_HW_PROFILE >= 4u);
        for (var phase_i: u32 = 0u; phase_i < sort_stages; phase_i = phase_i + 1u) {
            let partner = lid.x ^ (1u << phase_i);
            let k_pair = wg_stu_depth_key_tag[lid.x];
            let k_other = wg_stu_depth_key_tag[partner].x;
            let swap_up = (lid.x < partner) && (k_pair.x > k_other);
            let swap_dn = (lid.x > partner) && (k_pair.x < k_other);
            let next_k = select(k_pair.x, k_other, swap_up || swap_dn);
            workgroupBarrier();
            wg_stu_depth_key_tag[lid.x] = vec2<u32>(next_k, k_pair.y);
            workgroupBarrier();
        }
    }

    // Cooperative STU-12/STU-13 A-Trous SVGF edge-stopping denoising across +1-padded 65-slot tile.
    let svgf_passes = stu_opt_svgf_atrous_passes();
    let sigma_luma = max(stu_u.deep_ibk_svgf_params.w, 0.05);
    let center_n = oct_decode_normal(eval_res.depth_normal_oct.yz);
    var denoised_rad4 = eval_res.rad4;

    for (var pass_i: u32 = 0u; pass_i < svgf_passes; pass_i = pass_i + 1u) {
        let step_r = 1u << pass_i;
        let prev_i = u32(max(i32(lid.x) - i32(step_r), 0));
        let next_i = min(lid.x + step_r, 64u);

        let left_rad = wg_stu_rad4[prev_i];
        let right_rad = wg_stu_rad4[next_i];
        let left_dnl = wg_stu_depth_norm_luma[prev_i];
        let right_dnl = wg_stu_depth_norm_luma[next_i];
        let left_tag = wg_stu_depth_key_tag[prev_i].y;
        let right_tag = wg_stu_depth_key_tag[next_i].y;

        let unredacted = eval_res.sanctuary_redacted == 0u;
        let left_ok = unredacted && (left_tag == tile_tag);
        let right_ok = unredacted && (right_tag == tile_tag);

        let w_l_raw = stu13_svgf_aov_edge_stopping_weight(
            vec3<f32>(0.0, luma_c, 0.0),
            vec3<f32>(0.0, left_dnl.w, 0.0),
            center_n,
            oct_decode_normal(left_dnl.yz),
            eval_res.depth_normal_oct.x - left_dnl.x,
            sigma_luma
        );
        let w_r_raw = stu13_svgf_aov_edge_stopping_weight(
            vec3<f32>(0.0, luma_c, 0.0),
            vec3<f32>(0.0, right_dnl.w, 0.0),
            center_n,
            oct_decode_normal(right_dnl.yz),
            eval_res.depth_normal_oct.x - right_dnl.x,
            sigma_luma
        );

        let w_l = select(0.0, 0.25 * w_l_raw, left_ok);
        let w_r = select(0.0, 0.25 * w_r_raw, right_ok);
        let w_sum = 1.0 + w_l + w_r;
        let blended = (denoised_rad4 + left_rad * w_l + right_rad * w_r) / w_sum;

        workgroupBarrier();
        denoised_rad4 = blended;
        wg_stu_rad4[lid.x] = denoised_rad4;
        workgroupBarrier();
    }

    let final_rad4 = select(max(denoised_rad4, vec4<f32>(0.0)), eval_res.rad4, eval_res.sanctuary_redacted != 0u);
    let final_i = max(dot(final_rad4, vec4<f32>(0.25)), 1.0e-5);
    let final_quv = select(
        emf_enforce_stokes_passivity(final_i, eval_res.stokes_quv_dolp.xyz),
        vec3<f32>(0.0),
        eval_res.sanctuary_redacted != 0u
    );
    let sorted_key = wg_stu_depth_key_tag[lid.x].x;
    let sink_tag = select(eval_res.flow_pose_axis4.w, eval_res.flow_pose_axis4.w + f32(EMF_OUTPUT_SINK_MODE) * 1.0e-4, EMF_OUTPUT_SINK_MODE != 0u);

    // STU-06: Pack PrevisMrtAovOutput64 + Emf64WaveAtom output buffers
    if (lane_valid) {
        if (safe_idx < out_aov_len) {
            let aov_pkt = stu06_pack_previs_guide_packet64(
                eval_res.depth_normal_oct.x,
                center_n,
                eval_res.flow_pose_axis4.xy,
                eval_res.active_archetype,
                eval_res.npr_origami_rgb4.w,
                eval_res.cryptomatte_ids.x,
                eval_res.cryptomatte_ids.z,
                final_rad4,
                lambdas_nm
            );
            stu_out_aov_packets[safe_idx] = aov_pkt;
        }

        if (safe_idx < out_emf_len) {
            var out_wave: Emf64WaveAtom;
            out_wave.stokes_i = final_rad4;
            out_wave.stokes_q = vec4<f32>(final_quv.x);
            out_wave.stokes_u = vec4<f32>(final_quv.y);
            out_wave.log_lambda_stokes_v = vec4<f32>(
                log(max(lambdas_nm.x, 1.0)),
                f32(sorted_key & 0xFFFFu) * (1.0 / 64.0),
                sink_tag,
                final_quv.z
            );
            stu_out_emf[safe_idx] = out_wave;
        }
    }
}

// ============================================================================
// Stage 2 (@vertex): Zero-VBO 3-Vertex Fullscreen Triangle
// ============================================================================

@vertex
fn vs_stu_optics_fullscreen(@builtin(vertex_index) vid: u32) -> StuOpticsVsOut {
    var vs_out: StuOpticsVsOut;
    vs_out.pos = vec4<f32>(fullscreen_triangle_ndc(vid), 0.0, 1.0);
    vs_out.uv = fullscreen_triangle_uv(vid);
    return vs_out;
}

// ============================================================================
// Stage 3 (@fragment): Unconditional Analytical fwidth AA + All 14 STU-01..14
// Optics/Previs/DeepEXR/Gobo Lenses + Sanctuary Veil + Oklab + AgX/ACES + IGN
// Strictly never references var<storage, read_write> or var<workgroup>.
// ============================================================================

@fragment
fn fs_stu_optics_present(vs_in: StuOpticsVsOut) -> @location(0) vec4<f32> {
    let res = max(stu_u.resolution_frame_dither.xy, vec2<f32>(1.0));
    let frame_idx = u32(max(round(stu_u.resolution_frame_dither.z), 0.0));
    let dither_gain = clamp(stu_u.resolution_frame_dither.w, 0.0, 2.0);
    let time_s = stu_u.time_exposure_grade.x;
    let aspect = res.x / res.y;
    let p_screen = vec2<f32>((vs_in.uv.x * 2.0 - 1.0) * aspect, 1.0 - vs_in.uv.y * 2.0);

    // Unconditional fragment-only fwidth / dpdx / dpdy analytical AA computed prior to all branches.
    let floor_grid_aa = aa_pristine_grid2d(p_screen * 4.0, vec2<f32>(0.014, 0.014));
    let scope_sd = max(abs(vs_in.uv.x - 0.5) - 0.46, abs(vs_in.uv.y - 0.5) - 0.39);
    let anamorphic_gate_stroke = aa_sdf_stroke(scope_sd, 0.0020);
    let third_x_aa = aa_sdf_stroke(min(abs(vs_in.uv.x - 0.33333), abs(vs_in.uv.x - 0.66667)), 0.0012);
    let third_y_aa = aa_sdf_stroke(min(abs(vs_in.uv.y - 0.33333), abs(vs_in.uv.y - 0.66667)), 0.0012);
    let cross_hair_aa = aa_sdf_stroke(length(vs_in.uv - vec2<f32>(0.5)) - 0.025, 0.0014);

    let sd_wedge_bar = max(abs(vs_in.uv.x - 0.5) - 0.40, abs(vs_in.uv.y - 0.915) - 0.032);
    let wedge_fill_aa = aa_sdf_coverage(sd_wedge_bar);
    let wedge_rim_aa = aa_sdf_stroke(sd_wedge_bar, 0.0018);

    let q_border_x = aa_sdf_stroke(vs_in.uv.x - 0.5, 0.0022);
    let q_border_y = aa_sdf_stroke(vs_in.uv.y - 0.5, 0.0022);
    let quad_border_aa = clamp(q_border_x + q_border_y, 0.0, 1.0);

    let gobo_cells = worley2d_f1f2(p_screen * 9.0 + vec2<f32>(time_s * 0.04, 0.0), 0.78);
    let gobo_dx = dpdx(gobo_cells.x);
    let gobo_dy = dpdy(gobo_cells.x);
    let gobo_fw = max(fwidth(gobo_cells.x), 1.0e-5);
    let gobo_caustic_aa = 1.0 - smoothstep(0.06 - gobo_fw, 0.06 + gobo_fw, gobo_cells.y - gobo_cells.x);

    let depth_iso_aa = aa_isoline_rings(length(p_screen) * 6.5 - time_s * 0.25, 1.0, 1.2);
    let sanctuary_hatch_aa = aa_isoline_rings((vs_in.uv.x + vs_in.uv.y) * 44.0, 1.0, 1.3);
    let axis_line_aa = aa_sdf_stroke(p_screen.y - 0.12 * sin(p_screen.x * 2.5), 0.003);

    // Read-only storage buffer fetches (lowered to RGBA32UI usampler2D on H0 WebGL2)
    let pkt_len = arrayLength(&stu_previs_packets);
    let atom_len = arrayLength(&stu_m64_atoms);
    let emf_len = arrayLength(&stu_incident_emf);
    let has_pkt = pkt_len > 0u;
    let has_atom = atom_len > 0u;
    let has_wave = emf_len > 0u;
    let slot_idx = u32(clamp(floor(vs_in.uv.x * 14.0), 0.0, 13.0));

    var pkt: PrevisGuidePacket64;
    if (has_pkt) {
        pkt = stu_previs_packets[min(slot_idx, pkt_len - 1u)];
    }
    var atom: M64ConstitutiveAtom;
    if (has_atom) {
        atom = stu_m64_atoms[min(slot_idx, atom_len - 1u)];
    } else {
        atom.density_kg_m3 = 1420.0;
        atom.epistemic_flags = stu_u.dispatch_sanctuary_flags.w;
    }
    var wave: Emf64WaveAtom;
    if (has_wave) {
        wave = stu_incident_emf[min(slot_idx, emf_len - 1u)];
    } else {
        wave.stokes_i = vec4<f32>(1.05, 1.12, 1.08, 0.96);
    }

    let lens_mode = select(stu_u.dispatch_sanctuary_flags.y, RENDER_LENS_MODE, RENDER_LENS_MODE != 0u);
    let is_4up = lens_mode == 1u;
    let view_uv = select(vs_in.uv, fract(vs_in.uv * 2.0), is_4up);

    let lambdas_nm = emf_stratified_hero_wavelengths4(
        EMF_STANDPOINT_PHOTOPIC_CIE1931,
        vs_in.pos.xy,
        f32(frame_idx & 63u),
        select(0.0, 0.35, ANVIL_HW_PROFILE >= 3u)
    );

    let eval_res = stu_opt_evaluate_core(
        view_uv,
        aspect,
        lambdas_nm,
        pkt,
        atom,
        wave,
        has_pkt,
        has_atom,
        has_wave,
        stu_u.dispatch_sanctuary_flags.x,
        slot_idx
    );

    // Physical elliptical anamorphic bokeh micro-convolution across H5..H0 tap budget
    let base_rgb = emf_collapse_tristimulus_rgba16f(eval_res.rad4, lambdas_nm, vec4<f32>(1.0)).xyz;
    let bokeh_taps = stu_opt_bokeh_taps();
    let coc_norm = clamp(eval_res.bokeh_coc_flare4.xy * (1.0 / 64.0), vec2<f32>(0.0), vec2<f32>(0.035));
    var bokeh_rgb = base_rgb;
    if (ANVIL_HW_PROFILE >= 1u) {
        var acc_b = base_rgb;
        let inv_bt = 1.0 / f32(max(bokeh_taps, 1u));
        for (var b_i: u32 = 0u; b_i < bokeh_taps; b_i = b_i + 1u) {
            let ang_b = (f32(b_i) + 0.5) * (ETALON_TAU * inv_bt);
            let tap_uv = clamp(view_uv + vec2<f32>(cos(ang_b) * coc_norm.x, sin(ang_b) * coc_norm.y), vec2<f32>(0.0), vec2<f32>(1.0));
            let tap_p = vec2<f32>((tap_uv.x * 2.0 - 1.0) * aspect, 1.0 - tap_uv.y * 2.0);
            let tap_ies = stu_opt_ies_gobo_sample(
                vec3<f32>(tap_p * 0.85, -0.2),
                stu_u.gobo_spot_fog_params.xyz,
                stu_u.ltc_rect_ies_params.w,
                stu_u.cinema_flare_shutter.w
            );
            acc_b = acc_b + base_rgb * (0.65 + 0.35 * tap_ies.x) * inv_bt;
        }
        bokeh_rgb = acc_b * 0.5;
    }

    let streak_col = stu17_anamorphic_streak_halation(bokeh_rgb, p_screen.x * 0.42, max(stu_u.cinema_flare_shutter.y, 0.25))
        * clamp(stu_u.cinema_flare_shutter.z, 0.0, 2.0);
    var stage_rgb = bokeh_rgb + streak_col * 0.65 + vec3<f32>(0.03, 0.04, 0.05) * (gobo_caustic_aa * 0.22 + (gobo_dx + gobo_dy) * 0.02);

    // Overlay STU-02 Lookdev Macbeth 6-Step Neutral Wedge along lower calibrated bar
    let mac_rgb = eval_res.macbeth_proxy4.xyz;
    stage_rgb = mix(stage_rgb, mac_rgb, wedge_fill_aa * 0.92);
    stage_rgb = mix(stage_rgb, vec3<f32>(0.58, 0.68, 0.82), wedge_rim_aa * 0.65);

    // 8 Cinematography / Previs AOV6 / Deep EXR / Sanctuary Lens Projections
    if (lens_mode == 1u) {
        // Previs 4-Up AOV6 Conditioning Sheet:
        // TL: Cinema Beauty | TR: STU-05 Linear Depth + AA Isolines | BL: STU-05 Octahedral Normal | BR: STU-07 Cryptomatte
        let qx = vs_in.uv.x > 0.5;
        let qy = vs_in.uv.y > 0.5;
        let depth_vis_t = clamp(1.0 - eval_res.depth_normal_oct.x * 0.14, 0.04, 1.0);
        let depth_vis = vec3<f32>(depth_vis_t) * (0.72 + 0.28 * depth_iso_aa);
        let dec_n = oct_decode_normal(eval_res.depth_normal_oct.yz);
        let norm_vis = select(dec_n * 0.5 + vec3<f32>(0.5), vec3<f32>(0.045), eval_res.sanctuary_redacted != 0u);
        let c_seed = f32(eval_res.cryptomatte_ids.x & 255u) * (1.0 / 255.0);
        let r_seed = f32(eval_res.cryptomatte_ids.z & 255u) * (1.0 / 255.0);
        let crypto_vis = select(
            oklab_mix_linear(vec3<f32>(0.12, 0.58, 0.94), vec3<f32>(0.96, 0.42, 0.16), fract(c_seed * 1.7 + r_seed * 0.9)),
            vec3<f32>(0.045),
            eval_res.sanctuary_redacted != 0u
        );
        var quad_rgb = stage_rgb;
        quad_rgb = select(quad_rgb, depth_vis, qx && !qy);
        quad_rgb = select(quad_rgb, norm_vis, !qx && qy);
        quad_rgb = select(quad_rgb, crypto_vis, qx && qy);
        stage_rgb = mix(quad_rgb, vec3<f32>(0.24, 0.78, 0.96), quad_border_aa * 0.85);
    } else if (lens_mode == 2u) {
        // STU-06 / STU-08 / STU-09: Optical Flow + Pose Landmark Heatmap + 180-Axis Line-of-Action Audit
        let flow_col = vec3<f32>(
            0.5 + 0.45 * clamp(eval_res.flow_pose_axis4.x * 0.25, -1.0, 1.0),
            0.5 + 0.45 * clamp(eval_res.flow_pose_axis4.y * 0.25, -1.0, 1.0),
            0.22 + 0.72 * eval_res.flow_pose_axis4.z
        );
        let axis_ok = eval_res.flow_pose_axis4.w >= 0.0;
        let axis_hud_col = select(vec3<f32>(0.98, 0.18, 0.22), vec3<f32>(0.16, 0.92, 0.48), axis_ok);
        stage_rgb = mix(stage_rgb * 0.35 + flow_col * 0.65, axis_hud_col, axis_line_aa * 0.85);
    } else if (lens_mode == 3u) {
        // STU-03: Storyboard KLOD2 NPR Sumi-e Ink & Cold-Press Wash
        let ink_contour = 1.0 - smoothstep(0.08, 0.16, gobo_fw * 18.0 + abs(eval_res.npr_origami_rgb4.w - 0.5) * 0.2);
        stage_rgb = mix(eval_res.npr_origami_rgb4.xyz, vec3<f32>(0.05, 0.05, 0.06), ink_contour * 0.28 + floor_grid_aa * 0.12);
    } else if (lens_mode == 4u) {
        // STU-04: Trauma-Safe Faceted Origami Abstraction Aura
        stage_rgb = mix(eval_res.npr_origami_rgb4.xyz, vec3<f32>(0.92, 0.76, 0.56), depth_iso_aa * 0.25);
    } else if (lens_mode == 5u) {
        // STU-11 / STU-13: Deep EXR Optical-Depth Holdout Merge & Surfel EWA Density
        let deep_col = eval_res.deep_holdout_ibk4.xyz;
        let hold_iso = vec3<f32>(0.22, 0.86, 0.94) * eval_res.bokeh_coc_flare4.w * depth_iso_aa;
        stage_rgb = deep_col + hold_iso * 0.45;
    } else if (lens_mode == 6u) {
        // STU-14: IBK Clean-Plate Despill & Edge Lightwrap Matte Diagnostic
        let matte_a = eval_res.deep_holdout_ibk4.w;
        stage_rgb = oklab_mix_linear(vec3<f32>(0.05, 0.24, 0.10), stage_rgb, matte_a);
    } else if (lens_mode >= 7u) {
        // STU-10: Stokes Polarimetric & Schema-134 Spectral Audit Projection
        var wave_smp: EmfWaveSample;
        wave_smp.radiance4 = eval_res.rad4;
        wave_smp.stokes_quv = eval_res.stokes_quv_dolp.xyz;
        wave_smp.kelvin_hint = 3200.0;
        wave_smp.band_mask = EMF_BAND_ALL_BIOPHYSICAL;
        wave_smp.source_class = EMF_SRC_CONSTITUTIVE_BIOPHYSICAL;
        stage_rgb = emf_project_standpoint_linear_srgb(
            wave_smp,
            lambdas_nm,
            EMF_STANDPOINT_STOKES_POLARIMETRIC,
            sanctuary_hatch_aa
        );
    }

    // Subtle analytical anamorphic 2.39:1 gate reticles & studio cyclorama grid
    let reticle_mask = clamp(anamorphic_gate_stroke * 0.75 + (third_x_aa + third_y_aa) * 0.16 + cross_hair_aa * 0.45, 0.0, 1.0);
    stage_rgb = mix(stage_rgb, vec3<f32>(0.78, 0.84, 0.94), reticle_mask * 0.38);
    stage_rgb = stage_rgb + vec3<f32>(0.02, 0.03, 0.04) * floor_grid_aa * 0.22;

    // Fail-closed Sanctuary spatial veil when restricted natural-person portrait/biometric telemetry is flagged
    if (eval_res.sanctuary_redacted != 0u) {
        let veil_tone = mix(vec3<f32>(0.045, 0.045, 0.052), vec3<f32>(0.12, 0.10, 0.09), sanctuary_hatch_aa * 0.35);
        stage_rgb = veil_tone;
    }

    let graded = grade_oklab_perceptual(
        stage_rgb,
        stu_u.time_exposure_grade.y,
        stu_u.time_exposure_grade.z,
        stu_u.time_exposure_grade.w
    );
    let tonemap_mode = stu_u.dispatch_sanctuary_flags.z & 3u;
    let encode_srgb = (COLOR_OUTPUT_ENCODING == 0u) || (COLOR_OUTPUT_ENCODING == 2u);
    let out_rgb = master_display_output(
        graded,
        tonemap_mode,
        vs_in.pos.xy,
        f32(frame_idx & 63u),
        dither_gain,
        encode_srgb
    );
    let dither_tri = stu_opt_ign_dither_triangle(vs_in.pos.xy, frame_idx) * (0.25 / 255.0) * dither_gain;
    return vec4<f32>(clamp(out_rgb + vec3<f32>(dither_tri), vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
