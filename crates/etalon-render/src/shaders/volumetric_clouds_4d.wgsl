// Copyright (c) 2026 Timothy Charles Holborn. Licensed under CC BY-NC-ND 4.0
// 3D/4D Volumetric Clouds raymarch + temporal reprojection shader.
// Output contract matches bilateral_upsample.wgsl (Half/Quarter RGBA16F + linear depth).
// Pure integer PCG32 + XXHash32 hashing (zero sin/cos/fract hash primitives).

const CLOUDS_PI: f32 = 3.14159265359;
const CLOUDS_MAX_RADIANCE: f32 = 65000.0;
const CLOUDS_INV_2_24: f32 = 0.000000059604644775390625;
const CLOUDS_XXH_PRIME1: u32 = 0x9E3779B1u;
const CLOUDS_XXH_PRIME2: u32 = 0x85EBCA77u;
const CLOUDS_XXH_PRIME3: u32 = 0xC2B2AE3Du;

const CLOUDS_FLAG_REVERSE_Z: u32 = 1u;
const CLOUDS_FLAG_INFINITE_FAR: u32 = 2u;
const CLOUDS_FLAG_TEMPORAL_REPROJECT: u32 = 4u;
const CLOUDS_FLAG_HAS_HISTORY: u32 = 8u;

struct VolumetricCloudsUniform {
    inv_view_proj: mat4x4<f32>,
    prev_view_proj: mat4x4<f32>,
    // xyz: camera world pos (m), w: simulation time (s)
    camera_pos_time: vec4<f32>,
    // xyz: unit sun direction (toward sun), w: sun radiance
    sun_dir_intensity: vec4<f32>,
    // rgb: linear sun color, w: coverage [0, 1]
    sun_color_coverage: vec4<f32>,
    // rgb: sky ambient color, w: base extinction sigma_t (1/m)
    sky_ambient_density: vec4<f32>,
    // xyz: wind velocity (m/s), w: anvil shear factor
    wind_vel_shear: vec4<f32>,
    // x: base_alt_m, y: thickness_m, z: planet_radius_m, w: max_march_dist_m
    layer_alt_params: vec4<f32>,
    // x: g_fwd, y: g_back, z: dual_lobe_blend, w: powder_strength [0, 0.333]
    phase_params: vec4<f32>,
    // x: near_m, y: far_m, z: history_blend [0, 0.96], w: variance_clamp_k
    ray_march_params: vec4<f32>,
    // x: flags, y: primary_steps, z: light_steps, w: frame_index
    flags_and_steps: vec4<u32>,
};

@group(0) @binding(0) var<uniform> params: VolumetricCloudsUniform;
@group(0) @binding(1) var scene_depth_tex: texture_depth_2d;
@group(0) @binding(2) var history_clouds_tex: texture_2d<f32>;
@group(0) @binding(3) var history_depth_tex: texture_2d<f32>;
@group(0) @binding(4) var clouds_sampler: sampler;

struct CloudsVsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

struct CloudsFsOut {
    // Half/quarter-res RGBA16F: rgb = pre-multiplied in-scatter, a = transmittance [0, 1].
    @location(0) scatter_transmittance: vec4<f32>,
    // x: effective linear depth (m), y: total optical depth, z: opacity, w: temporal weight.
    @location(1) linear_depth_meta: vec4<f32>,
};

@vertex
fn vs_volumetric_clouds_4d(@builtin(vertex_index) vid: u32) -> CloudsVsOut {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -3.0),
        vec2<f32>(-1.0, 1.0),
        vec2<f32>(3.0, 1.0),
    );
    var uv = array<vec2<f32>, 3>(
        vec2<f32>(0.0, 2.0),
        vec2<f32>(0.0, 0.0),
        vec2<f32>(2.0, 0.0),
    );
    var out: CloudsVsOut;
    out.clip_pos = vec4<f32>(pos[vid], 0.0, 1.0);
    out.uv = uv[vid];
    return out;
}

fn clouds_sanitize_f32(x: f32, fallback: f32) -> f32 {
    let finite = (x == x) && (abs(x) < 1.0e20);
    return select(fallback, x, finite);
}

fn clouds_sanitize_v3(v: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        clouds_sanitize_f32(v.x, fallback.x),
        clouds_sanitize_f32(v.y, fallback.y),
        clouds_sanitize_f32(v.z, fallback.z),
    );
}

fn clouds_safe_normalize(v: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let sv = clouds_sanitize_v3(v, fallback);
    let len2 = dot(sv, sv);
    let ok = (len2 > 1.0e-12) && (len2 < 1.0e20);
    return select(fallback, sv * inverseSqrt(max(len2, 1.0e-12)), ok);
}

fn clouds_pcg32(input: u32) -> u32 {
    let state = input * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn clouds_xxh_rotl32(value: u32, shift: u32) -> u32 {
    return (value << shift) | (value >> (32u - shift));
}

fn clouds_xxh_round32(acc: u32, lane: u32) -> u32 {
    let a = acc + lane * CLOUDS_XXH_PRIME2;
    return clouds_xxh_rotl32(a, 13u) * CLOUDS_XXH_PRIME1;
}

fn clouds_xxh_avalanche32(h_in: u32) -> u32 {
    var h = h_in;
    h = h ^ (h >> 15u);
    h = h * CLOUDS_XXH_PRIME2;
    h = h ^ (h >> 13u);
    h = h * CLOUDS_XXH_PRIME3;
    h = h ^ (h >> 16u);
    return h;
}

fn clouds_xxhash32_u4(k0: u32, k1: u32, k2: u32, k3: u32) -> u32 {
    let v1 = clouds_xxh_round32(CLOUDS_XXH_PRIME1 + CLOUDS_XXH_PRIME2, k0);
    let v2 = clouds_xxh_round32(CLOUDS_XXH_PRIME2, k1);
    let v3 = clouds_xxh_round32(0u, k2);
    let v4 = clouds_xxh_round32(0u - CLOUDS_XXH_PRIME1, k3);
    let h = clouds_xxh_rotl32(v1, 1u)
        + clouds_xxh_rotl32(v2, 7u)
        + clouds_xxh_rotl32(v3, 12u)
        + clouds_xxh_rotl32(v4, 18u)
        + 16u;
    return clouds_xxh_avalanche32(h);
}

fn clouds_hash_3d(p: vec3<i32>, seed: u32) -> u32 {
    return clouds_pcg32(clouds_xxhash32_u4(
        bitcast<u32>(p.x),
        bitcast<u32>(p.y),
        bitcast<u32>(p.z),
        seed,
    ));
}

fn clouds_hash_4d(p: vec4<i32>, seed: u32) -> u32 {
    let s = clouds_pcg32(seed ^ CLOUDS_XXH_PRIME1);
    return clouds_pcg32(clouds_xxhash32_u4(
        bitcast<u32>(p.x) ^ s,
        bitcast<u32>(p.y),
        bitcast<u32>(p.z),
        bitcast<u32>(p.w),
    ));
}

fn clouds_u32_to_unit(h: u32) -> f32 {
    return f32(h >> 8u) * CLOUDS_INV_2_24;
}

fn clouds_quintic(t: f32) -> f32 {
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
}

fn clouds_quintic3(t: vec3<f32>) -> vec3<f32> {
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
}

fn clouds_remap(v: f32, in_lo: f32, in_hi: f32, out_lo: f32, out_hi: f32) -> f32 {
    let span = in_hi - in_lo;
    let safe_span = select(1.0, span, abs(span) > 1.0e-6);
    let t = (v - in_lo) / safe_span;
    return out_lo + (out_hi - out_lo) * t;
}

fn clouds_value_noise_3d(p: vec3<f32>, seed: u32) -> f32 {
    let ip = floor(p);
    let i = vec3<i32>(ip);
    let u = clouds_quintic3(clamp(p - ip, vec3<f32>(0.0), vec3<f32>(1.0)));

    let n000 = clouds_u32_to_unit(clouds_hash_3d(i + vec3<i32>(0, 0, 0), seed));
    let n100 = clouds_u32_to_unit(clouds_hash_3d(i + vec3<i32>(1, 0, 0), seed));
    let n010 = clouds_u32_to_unit(clouds_hash_3d(i + vec3<i32>(0, 1, 0), seed));
    let n110 = clouds_u32_to_unit(clouds_hash_3d(i + vec3<i32>(1, 1, 0), seed));
    let n001 = clouds_u32_to_unit(clouds_hash_3d(i + vec3<i32>(0, 0, 1), seed));
    let n101 = clouds_u32_to_unit(clouds_hash_3d(i + vec3<i32>(1, 0, 1), seed));
    let n011 = clouds_u32_to_unit(clouds_hash_3d(i + vec3<i32>(0, 1, 1), seed));
    let n111 = clouds_u32_to_unit(clouds_hash_3d(i + vec3<i32>(1, 1, 1), seed));

    let x00 = mix(n000, n100, u.x);
    let x10 = mix(n010, n110, u.x);
    let x01 = mix(n001, n101, u.x);
    let x11 = mix(n011, n111, u.x);
    return mix(mix(x00, x10, u.y), mix(x01, x11, u.y), u.z);
}

fn clouds_value_noise_4d(p: vec4<f32>, seed: u32) -> f32 {
    let ip = floor(p);
    let iw = i32(ip.w);
    let fw = clouds_quintic(clamp(p.w - ip.w, 0.0, 1.0));
    let s0 = clouds_pcg32(seed ^ bitcast<u32>(iw));
    let s1 = clouds_pcg32(seed ^ bitcast<u32>(iw + 1i));
    let a = clouds_value_noise_3d(p.xyz, s0);
    let b = clouds_value_noise_3d(p.xyz, s1);
    return mix(a, b, fw);
}

// Inverted 3D Worley cellular noise in [0, 1] (bright billow lobes near cell centers).
fn clouds_worley_3d(p: vec3<f32>, seed: u32) -> f32 {
    let ip = floor(p);
    let base = vec3<i32>(ip);
    let f = p - ip;
    var min_d2 = 9.0;
    for (var dz: i32 = -1i; dz <= 1i; dz = dz + 1i) {
        for (var dy: i32 = -1i; dy <= 1i; dy = dy + 1i) {
            for (var dx: i32 = -1i; dx <= 1i; dx = dx + 1i) {
                let off = vec3<i32>(dx, dy, dz);
                let h0 = clouds_hash_3d(base + off, seed);
                let h1 = clouds_pcg32(h0 ^ 0xA24BAED4u);
                let h2 = clouds_pcg32(h1 ^ 0x9FB21C65u);
                let feature = vec3<f32>(off) + vec3<f32>(
                    clouds_u32_to_unit(h0),
                    clouds_u32_to_unit(h1),
                    clouds_u32_to_unit(h2),
                );
                let dv = feature - f;
                min_d2 = min(min_d2, dot(dv, dv));
            }
        }
    }
    return clamp(1.0 - sqrt(min_d2), 0.0, 1.0);
}

// Continuous 4D Worley via quintic blend across adjacent temporal slices.
fn clouds_worley_4d(p: vec4<f32>, seed: u32) -> f32 {
    let iw_f = floor(p.w);
    let iw = i32(iw_f);
    let fw = clouds_quintic(clamp(p.w - iw_f, 0.0, 1.0));
    let s0 = clouds_pcg32(clouds_hash_4d(vec4<i32>(0, 0, 0, iw), seed));
    let s1 = clouds_pcg32(clouds_hash_4d(vec4<i32>(0, 0, 0, iw + 1i), seed));
    return mix(clouds_worley_3d(p.xyz, s0), clouds_worley_3d(p.xyz, s1), fw);
}

fn clouds_value_fbm_4d(p: vec4<f32>, seed: u32) -> f32 {
    var sum = 0.0;
    var amp = 0.5;
    var freq = 1.0;
    var norm = 0.0;
    for (var i: u32 = 0u; i < 4u; i = i + 1u) {
        let s = seed ^ clouds_pcg32(i + 11u);
        sum += amp * clouds_value_noise_4d(p * freq, s);
        norm += amp;
        freq *= 2.07;
        amp *= 0.5;
    }
    return select(0.0, sum / norm, norm > 1.0e-6);
}

fn clouds_worley_fbm_3d(p: vec3<f32>, seed: u32) -> f32 {
    let w0 = clouds_worley_3d(p, seed);
    let w1 = clouds_worley_3d(p * 2.03, seed ^ 0x51F7A2E3u);
    let w2 = clouds_worley_3d(p * 4.09, seed ^ 0xC2B2AE3Du);
    return w0 * 0.625 + w1 * 0.25 + w2 * 0.125;
}

// Pure integer 3D/4D value + Worley + Perlin-Worley FBM cloud density evaluator.
fn clouds_sample_density_4d(
    pos_m: vec3<f32>,
    time_s: f32,
    coverage: f32,
    base_alt_m: f32,
    thickness_m: f32,
    anvil_shear: f32,
    wind_vel: vec3<f32>,
) -> f32 {
    let p = clouds_sanitize_v3(pos_m, vec3<f32>(0.0));
    let t = clouds_sanitize_f32(time_s, 0.0);
    let cov = clamp(clouds_sanitize_f32(coverage, 0.0), 0.0, 1.0);
    let base_alt = clouds_sanitize_f32(base_alt_m, 1500.0);
    let thick = max(clouds_sanitize_f32(thickness_m, 2500.0), 1.0);
    let shear = clamp(clouds_sanitize_f32(anvil_shear, 0.0), -2.0, 2.0);
    let wind = clouds_sanitize_v3(wind_vel, vec3<f32>(0.0));

    let h = (p.y - base_alt) / thick;
    if (h <= 0.0 || h >= 1.0 || cov <= 1.0e-5) {
        return 0.0;
    }

    // Wind advection plus quadratic altitude shear for anvil tops.
    let advected = p - wind * t + wind * (h * h * shear * 25.0);
    let shape_coord = advected * (1.0 / 2400.0);
    let evolve_w = t * 0.035;

    let base_val = clouds_value_fbm_4d(vec4<f32>(shape_coord, evolve_w), 0x6A09E667u);
    let base_worley = clouds_worley_fbm_3d(shape_coord * 1.35, 0xBB67AE85u);
    let perlin_worley = clamp(
        clouds_remap(base_val, -(1.0 - base_worley) * 0.65, 1.0, 0.0, 1.0),
        0.0,
        1.0,
    );

    // Cumulus bottom flatness and rounded/anviled top gradient.
    let low_grad = clamp(clouds_remap(h, 0.0, 0.14, 0.0, 1.0), 0.0, 1.0);
    let top_cut = mix(0.82, 0.96, clamp(abs(shear) * 0.5, 0.0, 1.0));
    let high_grad = clamp(clouds_remap(h, top_cut, 1.0, 1.0, 0.0), 0.0, 1.0);
    let height_grad = low_grad * high_grad;

    let anvil_spread = mix(1.0, 1.35, smoothstep(0.65, 0.98, h) * clamp(abs(shear), 0.0, 1.0));
    let cov_local = clamp(cov * anvil_spread, 0.0, 1.0);
    let base_cloud = clouds_remap(perlin_worley * height_grad, 1.0 - cov_local, 1.0, 0.0, 1.0);
    if (base_cloud <= 1.0e-5) {
        return 0.0;
    }

    // High-frequency Worley detail erosion (stronger at cloud edges).
    let detail_w = clouds_worley_4d(vec4<f32>(advected * (1.0 / 680.0), evolve_w * 1.4), 0x3C6EF372u);
    let detail_mod = mix(detail_w, 1.0 - detail_w, clamp(h * 1.2, 0.0, 1.0));
    let eroded = clouds_remap(base_cloud, detail_mod * 0.28, 1.0, 0.0, 1.0);
    return clamp(eroded * height_grad, 0.0, 1.0);
}

fn hg_single(cos_theta: f32, g_in: f32) -> f32 {
    let g = clamp(clouds_sanitize_f32(g_in, 0.0), -0.95, 0.95);
    let ct = clamp(clouds_sanitize_f32(cos_theta, 0.0), -1.0, 1.0);
    let g2 = g * g;
    let denom = max(1.0 + g2 - 2.0 * g * ct, 1.0e-6);
    return (1.0 - g2) / (4.0 * CLOUDS_PI * pow(denom, 1.5));
}

// Dual-lobe Henyey-Greenstein phase (strictly positive, normalized to integral 1 over sphere).
fn hg_dual_lobe(cos_theta: f32, g_fwd: f32, g_back: f32, blend: f32) -> f32 {
    let w = clamp(clouds_sanitize_f32(blend, 0.5), 0.0, 1.0);
    return mix(hg_single(cos_theta, g_back), hg_single(cos_theta, g_fwd), w);
}

// Monotonic Beer-Powder transmittance: T(d2) <= T(d1) for all d2 >= d1 >= 0.
// Powder coefficient p is bounded to [0, 1/3] so dT/dtau <= 0 everywhere.
fn beer_powder(optical_depth: f32, cos_theta: f32) -> f32 {
    let tau = max(clouds_sanitize_f32(optical_depth, 0.0), 0.0);
    let ct = clamp(clouds_sanitize_f32(cos_theta, 0.0), -1.0, 1.0);
    let powder_max = clamp(clouds_sanitize_f32(params.phase_params.w, 0.30), 0.0, 0.3333333);
    let away_from_sun = 1.0 - clamp(0.5 + 0.5 * ct, 0.0, 1.0);
    let p = powder_max * away_from_sun;
    let beer = exp(-tau);
    return clamp(beer * (1.0 - p * exp(-2.0 * tau)), 0.0, 1.0);
}

// Energy-conserving 4-octave multi-scattering approximation (Frostbite/Hillaire style).
fn clouds_multi_scatter(
    light_optical_depth: f32,
    cos_theta: f32,
    g_fwd: f32,
    g_back: f32,
    lobe_blend: f32,
) -> f32 {
    let tau = max(clouds_sanitize_f32(light_optical_depth, 0.0), 0.0);
    var scatter = 0.0;
    var norm = 0.0;
    var a = 1.0;
    var b = 1.0;
    var c = 1.0;
    for (var oct: u32 = 0u; oct < 4u; oct = oct + 1u) {
        let phase = hg_dual_lobe(cos_theta, g_fwd * c, g_back * c, lobe_blend);
        let trans = beer_powder(tau * b, cos_theta);
        scatter += a * phase * trans;
        norm += a;
        a *= 0.5;
        b *= 0.5;
        c *= 0.5;
    }
    return scatter / max(norm, 1.0e-6);
}

// Temporal reprojection blend with neighborhood min/max and variance clamping.
fn clouds_temporal_reproject(
    curr_val: vec4<f32>,
    hist_val: vec4<f32>,
    nb_min: vec4<f32>,
    nb_max: vec4<f32>,
    nb_mean: vec4<f32>,
    nb_stddev: vec4<f32>,
    variance_k: f32,
    history_blend: f32,
    valid_history: bool,
) -> vec4<f32> {
    if (!valid_history) {
        return curr_val;
    }
    let k = clamp(clouds_sanitize_f32(variance_k, 1.25), 0.25, 4.0);
    let lo = max(nb_min, nb_mean - nb_stddev * k);
    let hi = min(nb_max, nb_mean + nb_stddev * k);
    let safe_lo = min(lo, hi);
    let safe_hi = max(lo, hi);
    let clamped_hist = clamp(hist_val, safe_lo, safe_hi);
    let alpha = clamp(clouds_sanitize_f32(history_blend, 0.85), 0.0, 0.96);
    return mix(curr_val, clamped_hist, alpha);
}

fn clouds_linearize_depth(raw_z: f32, near_m: f32, far_m: f32, rev_z: bool, inf_far: bool) -> f32 {
    let z = clamp(clouds_sanitize_f32(raw_z, select(1.0, 0.0, rev_z)), 0.0, 1.0);
    let n = max(near_m, 1.0e-4);
    let f = max(far_m, n + 1.0e-3);
    if (rev_z) {
        if (inf_far) {
            return n / max(z, 1.0e-6);
        }
        return (n * f) / max(n + z * (f - n), 1.0e-6);
    }
    if (inf_far) {
        return n / max(1.0 - z, 1.0e-6);
    }
    return (n * f) / max(f - z * (f - n), 1.0e-6);
}

fn clouds_intersect_slab(
    ro: vec3<f32>,
    rd: vec3<f32>,
    y_min: f32,
    y_max: f32,
    max_dist: f32,
) -> vec2<f32> {
    if (abs(rd.y) < 1.0e-5) {
        if (ro.y >= y_min && ro.y <= y_max) {
            return vec2<f32>(0.0, max_dist);
        }
        return vec2<f32>(1.0, 0.0);
    }
    let inv_dy = 1.0 / rd.y;
    let t0 = (y_min - ro.y) * inv_dy;
    let t1 = (y_max - ro.y) * inv_dy;
    let t_enter = max(min(t0, t1), 0.0);
    let t_exit = min(max(t0, t1), max_dist);
    return vec2<f32>(t_enter, t_exit);
}

fn clouds_reconstruct_ray_dir(uv: vec2<f32>, cam_pos: vec3<f32>) -> vec3<f32> {
    let rev_z = (params.flags_and_steps.x & CLOUDS_FLAG_REVERSE_Z) != 0u;
    let ndc_z = select(1.0, 0.5, rev_z);
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let world_h = params.inv_view_proj * vec4<f32>(ndc, ndc_z, 1.0);
    let safe_w = select(1.0, world_h.w, abs(world_h.w) > 1.0e-6);
    let world_far = world_h.xyz / safe_w;
    return clouds_safe_normalize(world_far - cam_pos, vec3<f32>(0.0, 1.0, 0.0));
}

fn clouds_march_light(
    pos_m: vec3<f32>,
    sun_dir: vec3<f32>,
    time_s: f32,
    coverage: f32,
    base_alt_m: f32,
    thickness_m: f32,
    anvil_shear: f32,
    wind_vel: vec3<f32>,
    sigma_t: f32,
    light_steps: u32,
) -> f32 {
    let steps = clamp(light_steps, 1u, 12u);
    let step_len = max(thickness_m * 0.18 / f32(steps), 10.0);
    var tau = 0.0;
    for (var i: u32 = 0u; i < steps; i = i + 1u) {
        let dist = (f32(i) + 0.5) * step_len;
        let sp = pos_m + sun_dir * dist;
        let d = clouds_sample_density_4d(sp, time_s, coverage, base_alt_m, thickness_m, anvil_shear, wind_vel);
        tau += d * sigma_t * step_len;
    }
    return tau;
}

@fragment
fn fs_volumetric_clouds_4d(in_v: CloudsVsOut) -> CloudsFsOut {
    let uv = clamp(in_v.uv, vec2<f32>(0.0), vec2<f32>(1.0));
    let flags = params.flags_and_steps.x;
    let rev_z = (flags & CLOUDS_FLAG_REVERSE_Z) != 0u;
    let inf_far = (flags & CLOUDS_FLAG_INFINITE_FAR) != 0u;
    let do_temporal = (flags & CLOUDS_FLAG_TEMPORAL_REPROJECT) != 0u;
    let has_history = (flags & CLOUDS_FLAG_HAS_HISTORY) != 0u;

    let cam_pos = clouds_sanitize_v3(params.camera_pos_time.xyz, vec3<f32>(0.0));
    let time_s = clouds_sanitize_f32(params.camera_pos_time.w, 0.0);
    let sun_dir = clouds_safe_normalize(params.sun_dir_intensity.xyz, vec3<f32>(0.0, 1.0, 0.0));
    let sun_rad = max(clouds_sanitize_f32(params.sun_dir_intensity.w, 0.0), 0.0);
    let sun_color = max(clouds_sanitize_v3(params.sun_color_coverage.rgb, vec3<f32>(1.0)), vec3<f32>(0.0));
    let coverage = clamp(clouds_sanitize_f32(params.sun_color_coverage.w, 0.0), 0.0, 1.0);
    let sky_ambient = max(clouds_sanitize_v3(params.sky_ambient_density.rgb, vec3<f32>(0.0)), vec3<f32>(0.0));
    let sigma_t = max(clouds_sanitize_f32(params.sky_ambient_density.w, 0.004), 0.0);
    let wind_vel = clouds_sanitize_v3(params.wind_vel_shear.xyz, vec3<f32>(0.0));
    let anvil_shear = clamp(clouds_sanitize_f32(params.wind_vel_shear.w, 0.0), -2.0, 2.0);
    let base_alt = clouds_sanitize_f32(params.layer_alt_params.x, 1500.0);
    let thickness = max(clouds_sanitize_f32(params.layer_alt_params.y, 2500.0), 1.0);
    let max_dist = max(clouds_sanitize_f32(params.layer_alt_params.w, 40000.0), 10.0);
    let g_fwd = clamp(clouds_sanitize_f32(params.phase_params.x, 0.72), -0.95, 0.95);
    let g_back = clamp(clouds_sanitize_f32(params.phase_params.y, -0.30), -0.95, 0.95);
    let lobe_blend = clamp(clouds_sanitize_f32(params.phase_params.z, 0.65), 0.0, 1.0);
    let near_m = max(clouds_sanitize_f32(params.ray_march_params.x, 0.1), 1.0e-4);
    let far_m = max(clouds_sanitize_f32(params.ray_march_params.y, 50000.0), near_m + 1.0e-3);
    let history_blend = clamp(clouds_sanitize_f32(params.ray_march_params.z, 0.85), 0.0, 0.96);
    let variance_k = clamp(clouds_sanitize_f32(params.ray_march_params.w, 1.25), 0.25, 4.0);
    let primary_steps = clamp(params.flags_and_steps.y, 1u, 96u);
    let light_steps = clamp(params.flags_and_steps.z, 1u, 12u);
    let frame_idx = params.flags_and_steps.w;

    let sd_dims = textureDimensions(scene_depth_tex);
    let sd_max = max(vec2<i32>(sd_dims) - vec2<i32>(1), vec2<i32>(0));
    let sd_px = clamp(vec2<i32>(uv * vec2<f32>(sd_dims)), vec2<i32>(0), sd_max);
    let raw_scene_z = textureLoad(scene_depth_tex, sd_px, 0);
    let scene_is_sky = select(raw_scene_z >= 0.99999, raw_scene_z <= 1.0e-5, rev_z);
    let scene_lin_m = select(
        clouds_linearize_depth(raw_scene_z, near_m, far_m, rev_z, inf_far),
        max_dist,
        scene_is_sky,
    );
    let march_limit = min(scene_lin_m, max_dist);
    let ray_dir = clouds_reconstruct_ray_dir(uv, cam_pos);
    let seg = clouds_intersect_slab(cam_pos, ray_dir, base_alt, base_alt + thickness, march_limit);

    var out: CloudsFsOut;
    if (seg.y <= seg.x || coverage <= 1.0e-5 || sigma_t <= 1.0e-6) {
        out.scatter_transmittance = vec4<f32>(0.0, 0.0, 0.0, 1.0);
        out.linear_depth_meta = vec4<f32>(max_dist, 0.0, 0.0, 0.0);
        return out;
    }

    let step_len = (seg.y - seg.x) / f32(primary_steps);
    let jitter_hash = clouds_hash_3d(vec3<i32>(sd_px.x, sd_px.y, i32(frame_idx & 0x7FFFu)), 0x1F83D9ABu);
    let jitter = clouds_u32_to_unit(jitter_hash);
    let cos_theta = dot(ray_dir, sun_dir);

    var radiance = vec3<f32>(0.0);
    var transmittance = 1.0;
    var total_tau = 0.0;
    var weighted_dist = 0.0;
    var weight_sum = 0.0;

    for (var i: u32 = 0u; i < primary_steps; i = i + 1u) {
        if (transmittance < 0.005) {
            break;
        }
        let dist = seg.x + (f32(i) + jitter) * step_len;
        let sample_pos = cam_pos + ray_dir * dist;
        let density = clouds_sample_density_4d(
            sample_pos, time_s, coverage, base_alt, thickness, anvil_shear, wind_vel
        );
        if (density <= 1.0e-5) {
            continue;
        }

        let step_tau = density * sigma_t * step_len;
        let light_tau = clouds_march_light(
            sample_pos, sun_dir, time_s, coverage, base_alt, thickness, anvil_shear, wind_vel, sigma_t, light_steps
        );
        let direct_ms = clouds_multi_scatter(light_tau, cos_theta, g_fwd, g_back, lobe_blend);
        let h_norm = clamp((sample_pos.y - base_alt) / thickness, 0.0, 1.0);
        let ambient_term = sky_ambient * mix(0.45, 1.0, h_norm);
        let src = sun_color * (sun_rad * direct_ms) + ambient_term;

        let step_trans = exp(-step_tau);
        let alpha_step = 1.0 - step_trans;
        radiance += transmittance * src * alpha_step;
        weighted_dist += transmittance * alpha_step * dist;
        weight_sum += transmittance * alpha_step;
        transmittance *= step_trans;
        total_tau += step_tau;
    }

    let safe_rad = clamp(radiance, vec3<f32>(0.0), vec3<f32>(CLOUDS_MAX_RADIANCE));
    var curr_rgba = vec4<f32>(safe_rad, clamp(transmittance, 0.0, 1.0));
    var eff_depth = select(max_dist, weighted_dist / max(weight_sum, 1.0e-6), weight_sum > 1.0e-5);
    var temporal_w = 0.0;

    if (do_temporal && has_history) {
        let rep_world = cam_pos + ray_dir * eff_depth;
        let prev_clip = params.prev_view_proj * vec4<f32>(rep_world, 1.0);
        let valid_w = prev_clip.w > 1.0e-5;
        let prev_ndc = prev_clip.xy / max(prev_clip.w, 1.0e-5);
        let prev_uv = vec2<f32>(prev_ndc.x * 0.5 + 0.5, 0.5 - prev_ndc.y * 0.5);
        let in_screen = valid_w
            && prev_uv.x >= 0.0 && prev_uv.x <= 1.0
            && prev_uv.y >= 0.0 && prev_uv.y <= 1.0;

        if (in_screen) {
            let h_dims = textureDimensions(history_clouds_tex, 0);
            let h_max = max(vec2<i32>(h_dims) - vec2<i32>(1), vec2<i32>(0));
            let h_px = clamp(vec2<i32>(prev_uv * vec2<f32>(h_dims)), vec2<i32>(0), h_max);
            let hd_dims = textureDimensions(history_depth_tex, 0);
            let hd_max = max(vec2<i32>(hd_dims) - vec2<i32>(1), vec2<i32>(0));
            let hd_px = clamp(vec2<i32>(prev_uv * vec2<f32>(hd_dims)), vec2<i32>(0), hd_max);
            let prev_depth_m = textureLoad(history_depth_tex, hd_px, 0).x;
            let depth_ok = abs(prev_depth_m - eff_depth) <= max(eff_depth * 0.25, 150.0);

            if (depth_ok) {
                let hist_sample = textureSampleLevel(history_clouds_tex, clouds_sampler, prev_uv, 0.0);
                var nb_min = curr_rgba;
                var nb_max = curr_rgba;
                var m1 = curr_rgba;
                var m2 = curr_rgba * curr_rgba;
                for (var oy: i32 = -1i; oy <= 1i; oy = oy + 1i) {
                    for (var ox: i32 = -1i; ox <= 1i; ox = ox + 1i) {
                        let tp = clamp(h_px + vec2<i32>(ox, oy), vec2<i32>(0), h_max);
                        let tv = textureLoad(history_clouds_tex, tp, 0);
                        nb_min = min(nb_min, tv);
                        nb_max = max(nb_max, tv);
                        m1 += tv;
                        m2 += tv * tv;
                    }
                }
                let mean = m1 * 0.1;
                let var_v = max(m2 * 0.1 - mean * mean, vec4<f32>(0.0));
                let stddev = sqrt(var_v);
                curr_rgba = clouds_temporal_reproject(
                    curr_rgba, hist_sample, nb_min, nb_max, mean, stddev, variance_k, history_blend, true
                );
                temporal_w = history_blend;
            }
        }
    }

    out.scatter_transmittance = vec4<f32>(
        clamp(curr_rgba.rgb, vec3<f32>(0.0), vec3<f32>(CLOUDS_MAX_RADIANCE)),
        clamp(curr_rgba.a, 0.0, 1.0),
    );
    out.linear_depth_meta = vec4<f32>(eff_depth, total_tau, 1.0 - out.scatter_transmittance.a, temporal_w);
    return out;
}
