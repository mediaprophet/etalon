// Copyright (c) 2026 Timothy Charles Holborn. Licensed under CC BY-NC-ND 4.0

// GPU procedural tree amplification and botanical optics library.
// Zero non-ASCII. Zero sin()/fract() hashing (integer PCG32/XXHash32 only).

const BOT_PI: f32 = 3.1415926535897932;
const BOT_AIR_DENSITY_KG_M3: f32 = 1.225;
const BOT_MAX_TURGOR_DROOP_RAD: f32 = 1.2217304763960306;
const BOT_INV_2_24: f32 = 0.000000059604644775390625;

// Mirrors `BotanicalSpeciesParamsGpu` (96 bytes, 6 x vec4<f32>).
struct BotanicalSpeciesParams {
    // x: pendulous_hang_bias, y: isobilateral_symmetry, z: heliotropism_strength, w: turgor_droop
    leaf_optics: vec4<f32>,
    // x: glaucous_wax_strength, y: glaucous_wax_f0, z: bark_peel_intensity, w: bark_fissure_freq
    wax_and_bark: vec4<f32>,
    // xyz: linear RGB wax tint, w: wax_roughness
    wax_tint_rough: vec4<f32>,
    // x: root_flare_height_m, y: blend_sharpness, z: buttress_freq, w: buttress_amp
    root_flare_params: vec4<f32>,
    // x: youngs_modulus_pa, y: structural_damping, z: wind_drag_coeff, w: twig_flutter_gain
    wind_biomechanics: vec4<f32>,
    // xyz: linear RGB dual-face leaf transmittance tint, w: peel_height_max_m
    leaf_transmittance_and_peel: vec4<f32>,
};

struct BarkPeelSample {
    peel_mask: f32,
    fissure_depth: f32,
    inner_bark_blend: f32,
    normal_slope_x: f32,
};

struct RootFlareBlend {
    soil_blend: f32,
    buttress_offset_m: f32,
    blended_normal: vec3<f32>,
    blended_albedo: vec3<f32>,
};

struct WindSwayResult {
    displacement_m: vec3<f32>,
    tip_amplitude_m: f32,
    flutter_phase: f32,
    flexural_rigidity_ei: f32,
};

fn bot_is_finite_f32(x: f32) -> bool {
    return (x == x) && (abs(x) < 3.4e38);
}

fn bot_sanitize_f32(x: f32, fallback: f32) -> f32 {
    return select(fallback, x, bot_is_finite_f32(x));
}

fn bot_safe_normalize3(v: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let len_sq = dot(v, v);
    if (!bot_is_finite_f32(len_sq) || len_sq <= 1.0e-12) {
        return fallback;
    }
    return v * inverseSqrt(len_sq);
}

// Stateless PCG-RXS-M-XS 32-bit hash (bit-identical to Rust `pcg32`).
fn bot_pcg32(input: u32) -> u32 {
    let state = input * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn bot_xxh_rotl32(value: u32, shift: u32) -> u32 {
    return (value << shift) | (value >> (32u - shift));
}

fn bot_xxh_round32(acc: u32, lane: u32) -> u32 {
    let a = acc + lane * 0x85EBCA77u;
    return bot_xxh_rotl32(a, 13u) * 0x9E3779B1u;
}

fn bot_xxhash32_u4(k0: u32, k1: u32, k2: u32, k3: u32) -> u32 {
    let v1 = bot_xxh_round32(0x9E3779B1u + 0x85EBCA77u, k0);
    let v2 = bot_xxh_round32(0x85EBCA77u, k1);
    let v3 = bot_xxh_round32(0u, k2);
    let v4 = bot_xxh_round32(0u - 0x9E3779B1u, k3);
    var h = bot_xxh_rotl32(v1, 1u)
        + bot_xxh_rotl32(v2, 7u)
        + bot_xxh_rotl32(v3, 12u)
        + bot_xxh_rotl32(v4, 18u)
        + 16u;
    h = h ^ (h >> 15u);
    h = h * 0x85EBCA77u;
    h = h ^ (h >> 13u);
    h = h * 0xC2B2AE3Du;
    h = h ^ (h >> 16u);
    return h;
}

fn bot_hash_unit_f32(h: u32) -> f32 {
    return f32(h >> 8u) * BOT_INV_2_24;
}

fn bot_quintic(t: f32) -> f32 {
    let c = clamp(t, 0.0, 1.0);
    return c * c * c * (c * (c * 6.0 - 15.0) + 10.0);
}

fn bot_value_noise_2d(p: vec2<f32>, seed: u32) -> f32 {
    let ix = i32(floor(p.x));
    let iy = i32(floor(p.y));
    let fx = bot_quintic(p.x - f32(ix));
    let fy = bot_quintic(p.y - f32(iy));
    let n00 = bot_hash_unit_f32(bot_pcg32(bot_xxhash32_u4(bitcast<u32>(ix), bitcast<u32>(iy), seed, 0x243F6A88u)));
    let n10 = bot_hash_unit_f32(bot_pcg32(bot_xxhash32_u4(bitcast<u32>(ix + 1), bitcast<u32>(iy), seed, 0x243F6A88u)));
    let n01 = bot_hash_unit_f32(bot_pcg32(bot_xxhash32_u4(bitcast<u32>(ix), bitcast<u32>(iy + 1), seed, 0x243F6A88u)));
    let n11 = bot_hash_unit_f32(bot_pcg32(bot_xxhash32_u4(bitcast<u32>(ix + 1), bitcast<u32>(iy + 1), seed, 0x243F6A88u)));
    let nx0 = mix(n00, n10, fx);
    let nx1 = mix(n01, n11, fx);
    return mix(nx0, nx1, fy);
}

fn bot_rodrigues_rotate(v: vec3<f32>, axis_raw: vec3<f32>, angle_rad: f32) -> vec3<f32> {
    let axis = bot_safe_normalize3(axis_raw, vec3<f32>(1.0, 0.0, 0.0));
    let a = bot_sanitize_f32(angle_rad, 0.0);
    let c = cos(a);
    let s = sin(a);
    return v * c + cross(axis, v) * s + axis * (dot(axis, v) * (1.0 - c));
}

// Loop-Blinn quadratic Bezier implicit function: <= 0 is inside convex side.
fn loop_blinn_bezier_implicit(u: f32, v: f32) -> f32 {
    return u * u - v;
}

fn loop_blinn_bezier_inside(u: f32, v: f32) -> bool {
    if (!bot_is_finite_f32(u) || !bot_is_finite_f32(v)) {
        return false;
    }
    return loop_blinn_bezier_implicit(u, v) <= 0.0;
}

// Derivative-free coverage helper for compute/vertex evaluation or explicit gradients.
fn loop_blinn_bezier_coverage_grad(u: f32, v: f32, side_sign: f32, grad_len: f32) -> f32 {
    if (!bot_is_finite_f32(u) || !bot_is_finite_f32(v)) {
        return 0.0;
    }
    let s = select(1.0, -1.0, side_sign < 0.0);
    let f = loop_blinn_bezier_implicit(u, v) * s;
    let aa = max(bot_sanitize_f32(grad_len, 1.0e-5), 1.0e-5);
    return clamp(0.5 - f / aa, 0.0, 1.0);
}

// Fragment-stage analytic anti-aliased Loop-Blinn coverage using fwidth/derivatives.
fn loop_blinn_bezier_coverage_aa(u: f32, v: f32, side_sign: f32, fw_scale: f32) -> f32 {
    let finite = bot_is_finite_f32(u) && bot_is_finite_f32(v);
    let u_safe = select(0.0, u, finite);
    let v_safe = select(0.0, v, finite);
    let s = select(1.0, -1.0, side_sign < 0.0);
    let f = loop_blinn_bezier_implicit(u_safe, v_safe) * s;
    let du_dx = dpdx(u_safe);
    let du_dy = dpdy(u_safe);
    let dv_dx = dpdx(v_safe);
    let dv_dy = dpdy(v_safe);
    let df_dx = s * (2.0 * u_safe * du_dx - dv_dx);
    let df_dy = s * (2.0 * u_safe * du_dy - dv_dy);
    let grad_euclid = sqrt(df_dx * df_dx + df_dy * df_dy);
    let fw_l1 = fwidth(f) * 0.70710678;
    let scale = max(bot_sanitize_f32(fw_scale, 1.0), 0.25);
    let aa = max(max(grad_euclid, fw_l1) * scale, 1.0e-5);
    let coverage = clamp(0.5 - f / aa, 0.0, 1.0);
    return select(0.0, coverage, finite);
}

// Falcate/lanceolate leaf cutout using symmetric Loop-Blinn parabola (u = 2t-1, v = 1-w).
fn loop_blinn_leaf_silhouette_aa(uv: vec2<f32>, width_scale: f32, falcate_bend: f32, fw_scale: f32) -> f32 {
    let t = clamp(bot_sanitize_f32(uv.y, 0.5), 0.0, 1.0);
    let u = t * 2.0 - 1.0;
    let bend = bot_sanitize_f32(falcate_bend, 0.0) * (1.0 - u * u);
    let w_norm = abs((uv.x - 0.5 - bend) * 2.0) / max(bot_sanitize_f32(width_scale, 1.0), 0.1);
    let v = 1.0 - w_norm;
    return loop_blinn_bezier_coverage_aa(u, v, 1.0, fw_scale);
}

// Gravity-aligned pendulous pitch bias increasing along stem node index [0..1].
fn apply_pendulous_hang_pitch(leaf_axis: vec3<f32>, node_t: f32, pendulous_bias: f32) -> vec3<f32> {
    let base = bot_safe_normalize3(leaf_axis, vec3<f32>(0.0, 1.0, 0.0));
    let down = vec3<f32>(0.0, -1.0, 0.0);
    let bias = clamp(bot_sanitize_f32(pendulous_bias, 0.0), 0.0, 1.0);
    let node_factor = mix(0.35, 1.0, clamp(bot_sanitize_f32(node_t, 1.0), 0.0, 1.0));
    let hang_w = clamp(bias * node_factor, 0.0, 0.98);
    let axis = cross(base, down);
    let axis_len = length(axis);
    if (axis_len <= 1.0e-5) {
        return select(base, down, hang_w > 0.5);
    }
    let angle = acos(clamp(dot(base, down), -1.0, 1.0)) * hang_w;
    return bot_safe_normalize3(bot_rodrigues_rotate(base, axis / axis_len, angle), down);
}

// Combines solar-tracking heliotropism with water-stress turgor droop [0..1].
fn apply_heliotropism_and_turgor_droop(
    leaf_normal: vec3<f32>,
    sun_dir: vec3<f32>,
    heliotropism_strength: f32,
    turgor_droop: f32,
) -> vec3<f32> {
    let n0 = bot_safe_normalize3(leaf_normal, vec3<f32>(0.0, 1.0, 0.0));
    let s_dir = bot_safe_normalize3(sun_dir, vec3<f32>(0.0, 1.0, 0.0));
    let droop = clamp(bot_sanitize_f32(turgor_droop, 0.0), 0.0, 1.0);
    let helio = clamp(bot_sanitize_f32(heliotropism_strength, 0.0), 0.0, 1.0) * (1.0 - 0.55 * droop);
    let tracked = bot_safe_normalize3(mix(n0, s_dir, helio), n0);

    let down = vec3<f32>(0.0, -1.0, 0.0);
    let bend_axis = cross(tracked, down);
    let bend_len = length(bend_axis);
    if (bend_len <= 1.0e-5 || droop <= 1.0e-5) {
        return tracked;
    }
    let droop_angle = droop * BOT_MAX_TURGOR_DROOP_RAD;
    return bot_safe_normalize3(bot_rodrigues_rotate(tracked, bend_axis / bend_len, droop_angle), tracked);
}

// Dual-face isobilateral leaf reflectance + backlight transmittance (energy-conserving).
fn eval_isobilateral_leaf_bsdf(
    normal: vec3<f32>,
    view_dir: vec3<f32>,
    sun_dir: vec3<f32>,
    adaxial_albedo: vec3<f32>,
    abaxial_albedo: vec3<f32>,
    transmittance_rgb: vec3<f32>,
    isobilateral_symmetry: f32,
) -> vec3<f32> {
    let n_raw = bot_safe_normalize3(normal, vec3<f32>(0.0, 1.0, 0.0));
    let v = bot_safe_normalize3(view_dir, vec3<f32>(0.0, 0.0, 1.0));
    let l = bot_safe_normalize3(sun_dir, vec3<f32>(0.0, 1.0, 0.0));
    let iso = clamp(bot_sanitize_f32(isobilateral_symmetry, 1.0), 0.0, 1.0);

    let front_facing = dot(n_raw, v) >= 0.0;
    let n_eff = select(-n_raw, n_raw, front_facing);
    let avg_albedo = 0.5 * (max(adaxial_albedo, vec3<f32>(0.0)) + max(abaxial_albedo, vec3<f32>(0.0)));
    let face_albedo = select(max(abaxial_albedo, vec3<f32>(0.0)), max(adaxial_albedo, vec3<f32>(0.0)), front_facing);
    let eff_albedo = mix(face_albedo, avg_albedo, iso);

    let n_dot_l = dot(n_eff, l);
    let refl = max(n_dot_l, 0.0);
    let back_asym = select(1.18, 0.78, front_facing);
    let trans_gain = mix(back_asym, 1.0, iso);
    let trans = max(-n_dot_l, 0.0) * trans_gain;

    let trans_col = max(transmittance_rgb, vec3<f32>(0.0));
    return (eff_albedo * refl + trans_col * eff_albedo * trans) * (1.0 / BOT_PI);
}

// Epicuticular glaucous wax sheen (blue-grey Fresnel grazing scattering lobe).
fn eval_glaucous_wax_sheen(
    normal: vec3<f32>,
    view_dir: vec3<f32>,
    sun_dir: vec3<f32>,
    params: BotanicalSpeciesParams,
) -> vec3<f32> {
    let n_raw = bot_safe_normalize3(normal, vec3<f32>(0.0, 1.0, 0.0));
    let v = bot_safe_normalize3(view_dir, vec3<f32>(0.0, 0.0, 1.0));
    let l = bot_safe_normalize3(sun_dir, vec3<f32>(0.0, 1.0, 0.0));
    let n = select(-n_raw, n_raw, dot(n_raw, v) >= 0.0);

    let strength = clamp(bot_sanitize_f32(params.wax_and_bark.x, 0.0), 0.0, 1.0);
    let f0 = clamp(bot_sanitize_f32(params.wax_and_bark.y, 0.045), 0.0, 0.2);
    let rough = clamp(bot_sanitize_f32(params.wax_tint_rough.w, 0.38), 0.05, 1.0);
    let wax_tint = max(params.wax_tint_rough.xyz, vec3<f32>(0.0));

    let n_dot_v = clamp(dot(n, v), 0.0, 1.0);
    let one_minus = max(1.0 - n_dot_v, 1.0e-6);
    let fresnel = f0 + (1.0 - f0) * pow(one_minus, 5.0);
    let sheen_pow = mix(4.8, 2.2, rough);
    let grazing = pow(one_minus, sheen_pow);
    let wrap_l = max(dot(n, l) * 0.5 + 0.5, 0.0);
    let lobe = strength * (fresnel + 0.38 * grazing) * wrap_l;
    return wax_tint * max(lobe, 0.0);
}

// Decorticating bark ribbon peel & vertical fissure synthesis (height & curvature modulated).
fn eval_decorticating_bark_peel(
    azimuth_rad: f32,
    height_m: f32,
    trunk_curvature: f32,
    species_seed: u32,
    params: BotanicalSpeciesParams,
) -> BarkPeelSample {
    let peel_intensity = clamp(bot_sanitize_f32(params.wax_and_bark.z, 0.0), 0.0, 1.0);
    let fissure_freq = max(bot_sanitize_f32(params.wax_and_bark.w, 16.0), 1.0);
    let peel_max_h = max(bot_sanitize_f32(params.leaf_transmittance_and_peel.w, 12.0), 0.5);

    let h = max(bot_sanitize_f32(height_m, 0.0), 0.0);
    let h_norm = clamp(h / peel_max_h, 0.0, 1.0);
    let curv = clamp(abs(bot_sanitize_f32(trunk_curvature, 0.0)), 0.0, 4.0);

    // Integer-hashed anisotropic noise stretched vertically for bark ribbons.
    let u = azimuth_rad * (fissure_freq / (2.0 * BOT_PI));
    let v_fissure = h * 0.9;
    let n_fine = bot_value_noise_2d(vec2<f32>(u * 2.0, v_fissure * 1.4), species_seed);
    let n_ribbon = bot_value_noise_2d(vec2<f32>(u * 0.65, h * 0.32), species_seed ^ 0x51F7A2E3u);
    let n_edge = bot_value_noise_2d(vec2<f32>(u * 3.1 + 1.7, h * 0.55), species_seed ^ 0x85A308D3u);

    let basal_rough = 1.0 - smoothstep(0.05, 0.42, h_norm);
    let fissure_depth = clamp((0.55 + 0.45 * basal_rough) * (1.0 - n_fine), 0.0, 1.0);

    // Ribbon peel peaks on curved mid-trunk sections where outer bark detaches.
    let height_env = smoothstep(0.12, 0.35, h_norm) * (1.0 - smoothstep(0.82, 1.0, h_norm) * 0.45);
    let curv_boost = 1.0 + curv * 0.35;
    let peel_field = n_ribbon * height_env * curv_boost;
    let peel_mask = clamp(smoothstep(0.42, 0.62, peel_field) * peel_intensity, 0.0, 1.0);
    let inner_bark_blend = clamp(smoothstep(0.48, 0.72, peel_field + 0.15 * n_edge) * peel_intensity, 0.0, 1.0);

    let eps = 0.08;
    let n_plus = bot_value_noise_2d(vec2<f32>((u + eps) * 2.0, v_fissure * 1.4), species_seed);
    let normal_slope_x = (n_fine - n_plus) * (1.0 / eps) * (0.25 + 0.75 * basal_rough);

    var out: BarkPeelSample;
    out.peel_mask = peel_mask;
    out.fissure_depth = fissure_depth;
    out.inner_bark_blend = inner_bark_blend;
    out.normal_slope_x = bot_sanitize_f32(normal_slope_x, 0.0);
    return out;
}

// Smooth root-flare buttress height blend into soil terrain normal & albedo.
fn eval_root_flare_ground_blend(
    height_above_soil_m: f32,
    azimuth_rad: f32,
    bark_normal: vec3<f32>,
    bark_albedo: vec3<f32>,
    terrain_normal: vec3<f32>,
    terrain_albedo: vec3<f32>,
    instance_seed: u32,
    params: BotanicalSpeciesParams,
) -> RootFlareBlend {
    let flare_h = max(bot_sanitize_f32(params.root_flare_params.x, 1.2), 1.0e-3);
    let sharpness = max(bot_sanitize_f32(params.root_flare_params.y, 2.2), 0.5);
    let butt_freq = max(bot_sanitize_f32(params.root_flare_params.z, 5.0), 1.0);
    let butt_amp = max(bot_sanitize_f32(params.root_flare_params.w, 0.18), 0.0);

    let h = max(bot_sanitize_f32(height_above_soil_m, 0.0), 0.0);
    let h_ratio = 1.0 - clamp(h / flare_h, 0.0, 1.0);
    let flare_profile = select(0.0, pow(max(h_ratio, 1.0e-6), sharpness), h_ratio > 0.0);

    let phase = bot_hash_unit_f32(bot_pcg32(instance_seed)) * (2.0 * BOT_PI);
    let ridge = 0.5 + 0.5 * cos(azimuth_rad * butt_freq + phase);
    let buttress_offset_m = flare_profile * butt_amp * (0.4 + 0.6 * ridge);

    let soil_blend = smoothstep(0.0, 0.65, flare_profile * (0.75 + 0.25 * (1.0 - ridge)));
    let n_bark = bot_safe_normalize3(bark_normal, vec3<f32>(0.0, 1.0, 0.0));
    let n_terr = bot_safe_normalize3(terrain_normal, vec3<f32>(0.0, 1.0, 0.0));

    var out: RootFlareBlend;
    out.soil_blend = soil_blend;
    out.buttress_offset_m = bot_sanitize_f32(buttress_offset_m, 0.0);
    out.blended_normal = bot_safe_normalize3(mix(n_bark, n_terr, soil_blend), n_terr);
    out.blended_albedo = mix(max(bark_albedo, vec3<f32>(0.0)), max(terrain_albedo, vec3<f32>(0.0)), soil_blend);
    return out;
}

// Flexural rigidity EI = E * pi * r^4 / 4 (solid circular cross-section).
fn cohort_flexural_rigidity(radius_m: f32, youngs_modulus_pa: f32) -> f32 {
    let r = bot_sanitize_f32(radius_m, 0.0);
    let e = bot_sanitize_f32(youngs_modulus_pa, 0.0);
    if (r <= 0.0 || e <= 0.0) {
        return 0.0;
    }
    let r2 = r * r;
    return e * (BOT_PI * r2 * r2 * 0.25);
}

// Tip sway amplitude from Euler-Bernoulli cantilever under aerodynamic drag load.
fn wind_sway_amplitude_m(
    wind_speed_m_s: f32,
    radius_m: f32,
    length_m: f32,
    youngs_modulus_pa: f32,
    drag_coeff: f32,
) -> f32 {
    let v = abs(bot_sanitize_f32(wind_speed_m_s, 0.0));
    let r = bot_sanitize_f32(radius_m, 0.0);
    let l = bot_sanitize_f32(length_m, 0.0);
    let cd = max(bot_sanitize_f32(drag_coeff, 1.2), 0.0);
    let ei = cohort_flexural_rigidity(r, youngs_modulus_pa);
    if (v <= 0.0 || l <= 0.0 || ei <= 1.0e-12) {
        return 0.0;
    }
    let q = BOT_AIR_DENSITY_KG_M3 * cd * r * v * v;
    let l2 = l * l;
    let raw = (q * l2 * l2) / (8.0 * ei);
    return clamp(bot_sanitize_f32(raw, 0.0), 0.0, l);
}

// Diameter-cohort wind sway: thick trunks sway slowly; fine twigs flutter fast with phase lag.
fn eval_diameter_cohort_wind_sway(
    root_pos: vec3<f32>,
    wind_vel_m_s: vec3<f32>,
    norm_height_s: f32,
    radius_m: f32,
    length_m: f32,
    time_s: f32,
    node_seed: u32,
    params: BotanicalSpeciesParams,
) -> WindSwayResult {
    var out: WindSwayResult;
    out.displacement_m = vec3<f32>(0.0, 0.0, 0.0);
    out.tip_amplitude_m = 0.0;
    out.flutter_phase = 0.0;
    out.flexural_rigidity_ei = cohort_flexural_rigidity(radius_m, params.wind_biomechanics.x);

    let speed_sq = dot(wind_vel_m_s, wind_vel_m_s);
    if (!bot_is_finite_f32(speed_sq) || speed_sq <= 1.0e-8) {
        return out;
    }
    let wind_speed = sqrt(speed_sq);
    let wind_dir = wind_vel_m_s / wind_speed;

    let cd = max(bot_sanitize_f32(params.wind_biomechanics.z, 1.2), 0.0);
    let flutter_gain = max(bot_sanitize_f32(params.wind_biomechanics.w, 1.0), 0.0);
    let damping = clamp(bot_sanitize_f32(params.wind_biomechanics.y, 0.08), 0.0, 1.0);
    let tip_amp = wind_sway_amplitude_m(wind_speed, radius_m, length_m, params.wind_biomechanics.x, cd);
    out.tip_amplitude_m = tip_amp;

    // Exact Euler-Bernoulli uniform-load cantilever deflection shape psi(s) in [0, 1].
    let s = clamp(bot_sanitize_f32(norm_height_s, 0.0), 0.0, 1.0);
    let s2 = s * s;
    let psi = (s2 * (6.0 - 4.0 * s + s2)) * (1.0 / 3.0);

    // Downstream advection lag + deterministic integer-hashed node phase lag.
    let advect_lag = dot(root_pos, wind_dir) / (wind_speed + 0.25);
    let seed_phase = bot_hash_unit_f32(bot_pcg32(node_seed)) * (2.0 * BOT_PI);
    let r_safe = max(bot_sanitize_f32(radius_m, 0.01), 1.0e-3);
    let l_safe = max(bot_sanitize_f32(length_m, 1.0), 0.05);

    // Natural frequency scales with r / L^2 (thick short vs slender fine twigs).
    let cohort_omega = clamp(1.4 + 2.2 * (1.0 / (0.15 + r_safe * 8.0)) + 0.6 / l_safe, 0.5, 18.0);
    let phase = (bot_sanitize_f32(time_s, 0.0) - advect_lag) * cohort_omega + seed_phase;
    out.flutter_phase = phase;

    let gust = 0.65 + 0.35 * sin(phase);
    let flutter_scale = clamp(0.012 / r_safe, 0.0, 0.65) * flutter_gain * (1.0 - 0.5 * damping);
    let perp = bot_safe_normalize3(cross(wind_dir, vec3<f32>(0.0, 1.0, 0.0)), vec3<f32>(1.0, 0.0, 0.0));
    let flutter = sin(phase * 2.37 + 1.1) * flutter_scale * tip_amp * psi;

    out.displacement_m = wind_dir * (tip_amp * psi * gust) + perp * flutter;
    return out;
}
