// Copyright (c) 2026 Timothy Charles Holborn. Licensed under CC BY-NC-ND 4.0
//
// Dynamic Weather, Weighted Blended OIT, and Physical Lens Optics (`weather_oit_optics.wgsl`).
// Strictly ASCII, integer PCG32/XXHash32 hashing (no sin/fract hashes), NaN/pow-guarded.
// Scientific mode (`mode_flags.x != 0u`) bypasses all artistic lens/grade effects and
// forces Khronos PBR Neutral tonemapping.

const WO_PI: f32 = 3.14159265359;
const WO_TWO_PI: f32 = 6.28318530718;
const WO_POW_EPS: f32 = 1.0e-6;

const WO_TONEMAP_KHRONOS_PBR_NEUTRAL: u32 = 0u;
const WO_TONEMAP_AGX: u32 = 1u;
const WO_TONEMAP_ACES_20: u32 = 2u;

struct WeatherOpticsUniform {
    // x: wind_x (m/s), y: wind_y (m/s), z: wind_z (m/s), w: time_s
    wind_and_time: vec4<f32>,
    // x: rain_intensity [0,1], y: snow_intensity [0,1], z: spindrift_strength [0,1], w: rime_thickness_mm
    precip_params: vec4<f32>,
    // x: puddle_wetness [0,1], y: air_temp_c, z: glaze_ior, w: lightning_flash_power
    puddle_and_glaze: vec4<f32>,
    // xyz: lightning_pos_m, w: lightning_radius_m
    lightning_pos_and_range: vec4<f32>,
};

struct PhysicalLensOpticsUniform {
    // x: exposure_mul, y: ambient_lux, z: focal_length_mm, w: f_stop
    exposure_and_lux: vec4<f32>,
    // x: starburst_strength, y: anamorphic_flare_strength, z: lateral_ca_px, w: longitudinal_ca_px
    flare_and_ca: vec4<f32>,
    // x: vignette_strength, y: halation_strength, z: sensor_grain_strength, w: dither_strength
    vignette_halation_grain: vec4<f32>,
    // x: purkinje_strength, y: aperture_blades, z: sensor_half_diag_mm, w: flare_threshold
    purkinje_and_blades: vec4<f32>,
    // xyz: ASC-CDL slope, w: ASC-CDL saturation
    cdl_slope: vec4<f32>,
    // xyz: ASC-CDL offset, w: OkLab hue shift (rad)
    cdl_offset: vec4<f32>,
    // xyz: ASC-CDL power, w: OkLab chroma scale
    cdl_power: vec4<f32>,
    // x: scientific_mode (!=0 skips lens optics), y: tonemap_mode, z: frame_seed, w: output_is_srgb
    mode_flags: vec4<u32>,
};

struct RimeGlazeResult {
    albedo: vec3<f32>,
    roughness: f32,
    fresnel_coat: f32,
    frost_sheen: f32,
};

struct WboitAccumSample {
    accum: vec4<f32>,
    reveal: f32,
};

struct WoVertexOutput {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@group(0) @binding(0) var<uniform> wo_lens_u: PhysicalLensOpticsUniform;
@group(0) @binding(1) var wo_hdr_tex: texture_2d<f32>;
@group(0) @binding(2) var wo_wboit_accum_tex: texture_2d<f32>;
@group(0) @binding(3) var wo_wboit_reveal_tex: texture_2d<f32>;
@group(0) @binding(4) var wo_linear_samp: sampler;

// ---------------------------------------------------------------------------
// Safety guards (NaN / Inf / pow base >= 1e-6)
// ---------------------------------------------------------------------------

fn wo_sanitize_f32(x: f32, fallback: f32) -> f32 {
    let valid = (x == x) && (abs(x) <= 1.0e20);
    return select(fallback, x, valid);
}

fn wo_sanitize_vec3(v: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        wo_sanitize_f32(v.x, fallback.x),
        wo_sanitize_f32(v.y, fallback.y),
        wo_sanitize_f32(v.z, fallback.z)
    );
}

fn wo_safe_normalize3(v: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let s = wo_sanitize_vec3(v, fallback);
    let len_sq = dot(s, s);
    let valid = (len_sq == len_sq) && (len_sq > 1.0e-12) && (len_sq <= 1.0e38);
    if (valid) {
        return s * inverseSqrt(len_sq);
    }
    return fallback;
}

fn wo_safe_pow_f32(base: f32, exp_v: f32) -> f32 {
    let b = clamp(wo_sanitize_f32(base, WO_POW_EPS), WO_POW_EPS, 1.0e12);
    let e = clamp(wo_sanitize_f32(exp_v, 1.0), -16.0, 16.0);
    return pow(b, e);
}

fn wo_safe_pow_vec3(base: vec3<f32>, exp_v: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        wo_safe_pow_f32(base.x, exp_v.x),
        wo_safe_pow_f32(base.y, exp_v.y),
        wo_safe_pow_f32(base.z, exp_v.z)
    );
}

// ---------------------------------------------------------------------------
// Integer hashing: PCG32 & XXHash32 (zero sin()/fract() hashing)
// ---------------------------------------------------------------------------

fn wo_pcg32(state_in: u32) -> u32 {
    let state = state_in * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn wo_pcg32_u01(state: u32) -> f32 {
    return f32(wo_pcg32(state) >> 8u) * (1.0 / 16777216.0);
}

fn wo_rotl32(x: u32, r: u32) -> u32 {
    return (x << r) | (x >> (32u - r));
}

fn wo_xxhash32_3(x: u32, y: u32, z: u32, seed: u32) -> u32 {
    let p2: u32 = 2246822519u;
    let p3: u32 = 3266489917u;
    let p4: u32 = 668265263u;
    let p5: u32 = 374761393u;
    var h = seed + p5 + 12u;
    h = wo_rotl32(h + x * p3, 17u) * p4;
    h = wo_rotl32(h + y * p3, 17u) * p4;
    h = wo_rotl32(h + z * p3, 17u) * p4;
    h = h ^ (h >> 15u);
    h = h * p2;
    h = h ^ (h >> 13u);
    h = h * p3;
    h = h ^ (h >> 16u);
    return h;
}

fn wo_xxhash32_u01(cell: vec3<i32>, seed: u32) -> f32 {
    let h = wo_xxhash32_3(bitcast<u32>(cell.x), bitcast<u32>(cell.y), bitcast<u32>(cell.z), seed);
    return f32(h >> 8u) * (1.0 / 16777216.0);
}

fn wo_cell_coord(p: f32) -> i32 {
    return i32(floor(wo_sanitize_f32(p, 0.0)));
}

// ---------------------------------------------------------------------------
// Overhead-depth-occluded rain streaks, splashes, puddle ripples, spindrift,
// rime/glaze ice accretion, and ~30,000 K dielectric lightning flash
// ---------------------------------------------------------------------------

fn wo_is_under_roof(world_y: f32, sampled_roof_depth_y: f32, margin_m: f32) -> bool {
    let wy = wo_sanitize_f32(world_y, 0.0);
    let ry = wo_sanitize_f32(sampled_roof_depth_y, -1.0e9);
    let m = max(wo_sanitize_f32(margin_m, 0.05), 0.0);
    return wy < (ry - m);
}

// Returns vec4(streak_alpha, splash_alpha, ripple_height, exposed_mask).
fn wo_rain_streak_and_splash(
    world_pos: vec3<f32>,
    surface_normal: vec3<f32>,
    sampled_roof_depth_y: f32,
    weather: WeatherOpticsUniform
) -> vec4<f32> {
    if (wo_is_under_roof(world_pos.y, sampled_roof_depth_y, 0.05)) {
        return vec4<f32>(0.0, 0.0, 0.0, 0.0);
    }
    let rain_i = clamp(wo_sanitize_f32(weather.precip_params.x, 0.0), 0.0, 1.0);
    if (rain_i <= 1.0e-4) {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    let t = wo_sanitize_f32(weather.wind_and_time.w, 0.0);
    let wind_xz = vec2<f32>(
        wo_sanitize_f32(weather.wind_and_time.x, 0.0),
        wo_sanitize_f32(weather.wind_and_time.z, 0.0)
    );
    let fall_speed = 9.0;
    let advected = world_pos - vec3<f32>(wind_xz.x, -fall_speed, wind_xz.y) * t;
    let cell = vec3<i32>(
        wo_cell_coord(advected.x * 2.5),
        wo_cell_coord(advected.y * 0.45),
        wo_cell_coord(advected.z * 2.5)
    );
    let spawn = wo_xxhash32_u01(cell, 0x5241494Eu);
    let is_active = smoothstep(1.0 - rain_i * 0.65, 1.0 - rain_i * 0.35, spawn);
    let local_x = advected.x * 2.5 - floor(advected.x * 2.5) - 0.5;
    let local_z = advected.z * 2.5 - floor(advected.z * 2.5) - 0.5;
    let jitter_x = (wo_xxhash32_u01(cell, 0xA1B2C3D4u) - 0.5) * 0.55;
    let jitter_z = (wo_xxhash32_u01(cell, 0x9E3779B9u) - 0.5) * 0.55;
    let radial = length(vec2<f32>(local_x - jitter_x, local_z - jitter_z));
    let streak_alpha = is_active * (1.0 - smoothstep(0.015, 0.085, radial)) * rain_i;

    let up_mask = smoothstep(0.55, 0.85, wo_sanitize_f32(surface_normal.y, 0.0));
    let wetness = clamp(wo_sanitize_f32(weather.puddle_and_glaze.x, 0.0), 0.0, 1.0);
    let p_cell = vec3<i32>(wo_cell_coord(world_pos.x * 1.8), 0, wo_cell_coord(world_pos.z * 1.8));
    let period_s = 0.65;
    let phase_offset = wo_xxhash32_u01(p_cell, 0x53504C41u);
    let cycle = (t / period_s) + phase_offset;
    let epoch = i32(floor(cycle));
    let age = cycle - floor(cycle);
    let hit_gate = wo_xxhash32_u01(vec3<i32>(p_cell.x, epoch, p_cell.z), 0x7F4A7C15u);
    let drop_enable = select(0.0, 1.0, hit_gate < rain_i);
    let ring_cx = (wo_xxhash32_u01(vec3<i32>(p_cell.x, epoch, p_cell.z), 0x1337C0DEu) - 0.5) * 0.5;
    let ring_cz = (wo_xxhash32_u01(vec3<i32>(p_cell.x, epoch, p_cell.z), 0xDEADBEEFu) - 0.5) * 0.5;
    let p_lx = world_pos.x * 1.8 - floor(world_pos.x * 1.8) - 0.5;
    let p_lz = world_pos.z * 1.8 - floor(world_pos.z * 1.8) - 0.5;
    let dist_drop = length(vec2<f32>(p_lx - ring_cx, p_lz - ring_cz));
    let ring_r = age * 0.42;
    let ring_x = (dist_drop - ring_r) / 0.045;
    let ring_band = exp(-(ring_x * ring_x));
    let ripple_h = ring_band * sin((dist_drop - ring_r) * 58.0) * (1.0 - age) * drop_enable * wetness * up_mask;
    let splash_alpha = exp(-age * 7.0) * (1.0 - smoothstep(0.0, 0.09, dist_drop)) * drop_enable * up_mask * rain_i;

    return vec4<f32>(clamp(streak_alpha, 0.0, 1.0), clamp(splash_alpha, 0.0, 1.0), ripple_h, 1.0);
}

fn wo_puddle_ripple_normal(
    world_pos: vec3<f32>,
    base_normal: vec3<f32>,
    sampled_roof_depth_y: f32,
    weather: WeatherOpticsUniform
) -> vec3<f32> {
    let n0 = wo_safe_normalize3(base_normal, vec3<f32>(0.0, 1.0, 0.0));
    if (wo_is_under_roof(world_pos.y, sampled_roof_depth_y, 0.05)) {
        return n0;
    }
    let eps = 0.02;
    let hc = wo_rain_streak_and_splash(world_pos, n0, sampled_roof_depth_y, weather).z;
    let hx = wo_rain_streak_and_splash(world_pos + vec3<f32>(eps, 0.0, 0.0), n0, sampled_roof_depth_y, weather).z;
    let hz = wo_rain_streak_and_splash(world_pos + vec3<f32>(0.0, 0.0, eps), n0, sampled_roof_depth_y, weather).z;
    let dx = (hx - hc) / eps;
    let dz = (hz - hc) / eps;
    return normalize(vec3<f32>(n0.x - dx * 0.08, max(n0.y, 0.1), n0.z - dz * 0.08));
}

// Advected horizontal blizzard spindrift streak density (occluded under roofs).
fn wo_blizzard_spindrift(
    world_pos: vec3<f32>,
    sampled_roof_depth_y: f32,
    weather: WeatherOpticsUniform
) -> f32 {
    if (wo_is_under_roof(world_pos.y, sampled_roof_depth_y, 0.05)) {
        return 0.0;
    }
    let strength = clamp(wo_sanitize_f32(weather.precip_params.z, 0.0), 0.0, 1.0);
    let snow_i = clamp(wo_sanitize_f32(weather.precip_params.y, 0.0), 0.0, 1.0);
    if (strength * snow_i <= 1.0e-4) {
        return 0.0;
    }
    let wind = vec3<f32>(
        wo_sanitize_f32(weather.wind_and_time.x, 0.0),
        0.0,
        wo_sanitize_f32(weather.wind_and_time.z, 0.0)
    );
    let speed = length(wind);
    if (speed < 0.25) {
        return 0.0;
    }
    let dir = wind / speed;
    let perp = vec3<f32>(-dir.z, 0.0, dir.x);
    let t = wo_sanitize_f32(weather.wind_and_time.w, 0.0);
    let u_along = dot(world_pos, dir) - speed * t * 1.15;
    let u_cross = dot(world_pos, perp);
    let cell = vec3<i32>(
        wo_cell_coord(u_along * 0.25),
        wo_cell_coord(world_pos.y * 1.6),
        wo_cell_coord(u_cross * 2.2)
    );
    let h = wo_xxhash32_u01(cell, 0x534E4F57u);
    let streak = smoothstep(0.35, 0.92, h);
    let height_fade = exp(-max(world_pos.y, 0.0) * 0.22);
    let speed_gain = clamp((speed - 0.25) / 14.0, 0.0, 1.0);
    return clamp(streak * height_fade * speed_gain * strength * snow_i, 0.0, 1.0);
}

// Rime/glaze ice accretion frost sheen + dielectric Fresnel glaze thickness.
fn wo_rime_glaze_surface(
    base_albedo: vec3<f32>,
    base_roughness: f32,
    normal: vec3<f32>,
    view_dir: vec3<f32>,
    world_y: f32,
    sampled_roof_depth_y: f32,
    weather: WeatherOpticsUniform
) -> RimeGlazeResult {
    var out: RimeGlazeResult;
    let alb = clamp(wo_sanitize_vec3(base_albedo, vec3<f32>(0.5)), vec3<f32>(0.0), vec3<f32>(1.0));
    let rough = clamp(wo_sanitize_f32(base_roughness, 0.5), 0.04, 1.0);
    let thickness_mm = max(wo_sanitize_f32(weather.precip_params.w, 0.0), 0.0);
    let exposed = select(1.0, 0.25, wo_is_under_roof(world_y, sampled_roof_depth_y, 0.05));
    let eff_mm = thickness_mm * exposed;
    let cover = clamp(1.0 - exp(-eff_mm * 0.35), 0.0, 1.0);
    if (cover <= 1.0e-4) {
        out.albedo = alb;
        out.roughness = rough;
        out.fresnel_coat = 0.0;
        out.frost_sheen = 0.0;
        return out;
    }

    let n = wo_safe_normalize3(normal, vec3<f32>(0.0, 1.0, 0.0));
    let v = wo_safe_normalize3(view_dir, vec3<f32>(0.0, 0.0, 1.0));
    let wind_dir_raw = vec3<f32>(
        wo_sanitize_f32(weather.wind_and_time.x, 0.0),
        0.2,
        wo_sanitize_f32(weather.wind_and_time.z, 0.0)
    );
    let wind_len = max(length(wind_dir_raw), 1.0e-4);
    let wind_bias = 0.45 + 0.55 * clamp(dot(n, -wind_dir_raw / wind_len) * 0.5 + 0.5, 0.0, 1.0);
    let local_cover = clamp(cover * wind_bias, 0.0, 1.0);

    let ndotv = clamp(dot(n, v), 0.0, 1.0);
    let ior = clamp(wo_sanitize_f32(weather.puddle_and_glaze.z, 1.309), 1.25, 1.40);
    let f0_s = (ior - 1.0) / (ior + 1.0);
    let f0 = f0_s * f0_s;
    let fresnel = f0 + (1.0 - f0) * wo_safe_pow_f32(1.0 - ndotv, 5.0);

    let air_temp_c = wo_sanitize_f32(weather.puddle_and_glaze.y, -2.0);
    // Colder air yields brighter diffuse rime frost; near 0 C yields clearer glaze ice.
    let rime_ratio = clamp((-air_temp_c + 1.0) / 8.0, 0.0, 1.0);
    let frost_albedo = vec3<f32>(0.86, 0.91, 0.96);
    out.albedo = mix(alb, frost_albedo, local_cover * rime_ratio * 0.72);
    out.roughness = mix(rough, mix(0.08, 0.48, rime_ratio), local_cover);
    out.fresnel_coat = fresnel * local_cover * (1.0 - 0.5 * rime_ratio);
    out.frost_sheen = wo_safe_pow_f32(1.0 - ndotv, 3.0) * local_cover * rime_ratio * 0.55;
    return out;
}

// ~30,000 K nitrogen dielectric lightning plasma irradiance.
fn wo_lightning_blackbody_30000k_rgb() -> vec3<f32> {
    return vec3<f32>(0.62, 0.74, 1.00);
}

fn wo_lightning_irradiance(
    world_pos: vec3<f32>,
    normal: vec3<f32>,
    weather: WeatherOpticsUniform
) -> vec3<f32> {
    let power = max(wo_sanitize_f32(weather.puddle_and_glaze.w, 0.0), 0.0);
    if (power <= 1.0e-5) {
        return vec3<f32>(0.0);
    }
    let strike = wo_sanitize_vec3(weather.lightning_pos_and_range.xyz, vec3<f32>(0.0, 100.0, 0.0));
    let radius = max(wo_sanitize_f32(weather.lightning_pos_and_range.w, 500.0), 1.0);
    let to_strike = strike - world_pos;
    let dist2 = dot(to_strike, to_strike);
    let dist = sqrt(max(dist2, 1.0));
    let falloff = clamp(1.0 - dist / radius, 0.0, 1.0);
    let dir = to_strike / dist;
    let n = wo_safe_normalize3(normal, vec3<f32>(0.0, 1.0, 0.0));
    let ndotl = clamp(dot(n, dir), 0.0, 1.0);
    let atten = (falloff * falloff) / (1.0 + dist2 * 1.0e-4);
    return wo_lightning_blackbody_30000k_rgb() * (power * atten * (0.25 + 0.75 * ndotl));
}

// ---------------------------------------------------------------------------
// Weighted Blended OIT (McGuire & Bavoil).
// Weights are capped for RGBA16F accumulation targets; RGBA32F may also be
// used if unbounded HDR emitters are accumulated.
// ---------------------------------------------------------------------------

fn wboit_weight(depth_z: f32, alpha: f32) -> f32 {
    let a = clamp(wo_sanitize_f32(alpha, 0.0), 0.0, 1.0);
    if (a <= 1.0e-5) {
        return 0.0;
    }
    let z_norm = clamp(wo_sanitize_f32(depth_z, 1.0) / 500.0, 0.0, 0.999);
    let alpha_term = wo_safe_pow_f32(min(1.0, a * 10.0) + 0.01, 3.0);
    let depth_term = wo_safe_pow_f32(1.0 - z_norm * 0.9, 3.0);
    return clamp(alpha_term * depth_term, 1.0e-3, 64.0) * a;
}

fn wboit_accumulate(color_rgb: vec3<f32>, alpha: f32, depth_z: f32) -> WboitAccumSample {
    let a = clamp(wo_sanitize_f32(alpha, 0.0), 0.0, 1.0);
    let c = clamp(wo_sanitize_vec3(color_rgb, vec3<f32>(0.0)), vec3<f32>(0.0), vec3<f32>(65504.0));
    let w = wboit_weight(depth_z, a);
    var out: WboitAccumSample;
    out.accum = clamp(vec4<f32>(c * a * w, a * w), vec4<f32>(0.0), vec4<f32>(65000.0));
    out.reveal = a;
    return out;
}

fn wboit_composite(accum_rgba: vec4<f32>, revealage: f32, bg_rgb: vec3<f32>) -> vec3<f32> {
    let acc_rgb = clamp(wo_sanitize_vec3(accum_rgba.rgb, vec3<f32>(0.0)), vec3<f32>(0.0), vec3<f32>(1.0e12));
    let acc_a = max(wo_sanitize_f32(accum_rgba.a, 0.0), 1.0e-5);
    let rev = clamp(wo_sanitize_f32(revealage, 1.0), 0.0, 1.0);
    let bg = clamp(wo_sanitize_vec3(bg_rgb, vec3<f32>(0.0)), vec3<f32>(0.0), vec3<f32>(65504.0));
    let avg_color = clamp(acc_rgb / acc_a, vec3<f32>(0.0), vec3<f32>(65504.0));
    return mix(avg_color, bg, rev);
}

// ---------------------------------------------------------------------------
// Color Science: OkLab, Purkinje mesopic shift, ASC-CDL, ACES 2.0 / AgX / PBR Neutral
// ---------------------------------------------------------------------------

fn wo_luminance_709(rgb: vec3<f32>) -> f32 {
    return max(dot(wo_sanitize_vec3(rgb, vec3<f32>(0.0)), vec3<f32>(0.2126, 0.7152, 0.0722)), 0.0);
}

fn wo_srgb_to_linear(c_in: vec3<f32>) -> vec3<f32> {
    let c = clamp(wo_sanitize_vec3(c_in, vec3<f32>(0.0)), vec3<f32>(0.0), vec3<f32>(1.0));
    let lo = c * (1.0 / 12.92);
    let hi = wo_safe_pow_vec3((c + vec3<f32>(0.055)) * (1.0 / 1.055), vec3<f32>(2.4));
    return select(hi, lo, c <= vec3<f32>(0.04045));
}

fn wo_linear_to_srgb(c_in: vec3<f32>) -> vec3<f32> {
    let c = clamp(wo_sanitize_vec3(c_in, vec3<f32>(0.0)), vec3<f32>(0.0), vec3<f32>(1.0));
    let lo = c * 12.92;
    let hi = wo_safe_pow_vec3(c, vec3<f32>(1.0 / 2.4)) * 1.055 - vec3<f32>(0.055);
    return select(hi, lo, c <= vec3<f32>(0.0031308));
}

fn wo_linear_srgb_to_oklab(rgb_in: vec3<f32>) -> vec3<f32> {
    let c = max(wo_sanitize_vec3(rgb_in, vec3<f32>(0.0)), vec3<f32>(0.0));
    let l = 0.4122214708 * c.r + 0.5363325363 * c.g + 0.0514459929 * c.b;
    let m = 0.2119034982 * c.r + 0.6806995451 * c.g + 0.1073969566 * c.b;
    let s = 0.0883024619 * c.r + 0.2817188376 * c.g + 0.6299787005 * c.b;
    let l_ = wo_safe_pow_f32(max(l, 0.0), 1.0 / 3.0);
    let m_ = wo_safe_pow_f32(max(m, 0.0), 1.0 / 3.0);
    let s_ = wo_safe_pow_f32(max(s, 0.0), 1.0 / 3.0);
    return vec3<f32>(
        0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_,
        1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_,
        0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_
    );
}

fn wo_oklab_to_linear_srgb(lab: vec3<f32>) -> vec3<f32> {
    let l_ = lab.x + 0.3963377774 * lab.y + 0.2158037573 * lab.z;
    let m_ = lab.x - 0.1055613458 * lab.y - 0.0638541728 * lab.z;
    let s_ = lab.x - 0.0894841775 * lab.y - 1.2914855480 * lab.z;
    let l = l_ * l_ * l_;
    let m = m_ * m_ * m_;
    let s = s_ * s_ * s_;
    return max(vec3<f32>(
        4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
        -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
        -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s
    ), vec3<f32>(0.0));
}

fn wo_purkinje_shift(rgb_linear: vec3<f32>, ambient_lux: f32, strength: f32) -> vec3<f32> {
    let k_str = clamp(wo_sanitize_f32(strength, 0.0), 0.0, 1.0);
    if (k_str <= 1.0e-4) {
        return rgb_linear;
    }
    let lux = max(wo_sanitize_f32(ambient_lux, 100.0), 1.0e-4);
    let log_lux = log2(lux) * 0.3010299957;
    // Mesopic window: full scotopic below ~0.005 lux, photopic above ~3.0 lux.
    let scotopic_blend = (1.0 - smoothstep(-2.3, 0.5, log_lux)) * k_str;
    let c = max(rgb_linear, vec3<f32>(0.0));
    let scotopic_v = max(dot(c, vec3<f32>(0.014, 0.562, 0.424)), 0.0);
    let rod_tint = vec3<f32>(0.68, 0.90, 1.18) * scotopic_v;
    return mix(c, rod_tint, scotopic_blend);
}

fn wo_apply_asc_cdl(
    rgb_in: vec3<f32>,
    slope_in: vec3<f32>,
    offset_in: vec3<f32>,
    power_in: vec3<f32>,
    sat_in: f32
) -> vec3<f32> {
    let slope = max(wo_sanitize_vec3(slope_in, vec3<f32>(1.0)), vec3<f32>(0.0));
    let offset = wo_sanitize_vec3(offset_in, vec3<f32>(0.0));
    let power = clamp(wo_sanitize_vec3(power_in, vec3<f32>(1.0)), vec3<f32>(0.1), vec3<f32>(8.0));
    let sat = max(wo_sanitize_f32(sat_in, 1.0), 0.0);
    let sop_base = max(rgb_in * slope + offset, vec3<f32>(WO_POW_EPS));
    let sop = wo_safe_pow_vec3(sop_base, power);
    let luma = wo_luminance_709(sop);
    return max(vec3<f32>(luma) + (sop - vec3<f32>(luma)) * sat, vec3<f32>(0.0));
}

fn wo_apply_oklab_grade(rgb_in: vec3<f32>, hue_shift_rad: f32, chroma_scale: f32) -> vec3<f32> {
    let hs = wo_sanitize_f32(hue_shift_rad, 0.0);
    let cs = max(wo_sanitize_f32(chroma_scale, 1.0), 0.0);
    if (abs(hs) <= 1.0e-5 && abs(cs - 1.0) <= 1.0e-5) {
        return rgb_in;
    }
    let lab = wo_linear_srgb_to_oklab(rgb_in);
    let sn = sin(hs);
    let cn = cos(hs);
    let a = (lab.y * cn - lab.z * sn) * cs;
    let b = (lab.y * sn + lab.z * cn) * cs;
    return wo_oklab_to_linear_srgb(vec3<f32>(lab.x, a, b));
}

fn wo_tonemap_khronos_pbr_neutral(color_in: vec3<f32>) -> vec3<f32> {
    let c0 = max(wo_sanitize_vec3(color_in, vec3<f32>(0.0)), vec3<f32>(0.0));
    let min_ch = min(c0.r, min(c0.g, c0.b));
    let offset = select(0.04, min_ch - 6.25 * min_ch * min_ch, min_ch < 0.08);
    let color = max(c0 - vec3<f32>(offset), vec3<f32>(0.0));
    let peak = max(color.r, max(color.g, color.b));
    let start = 0.76;
    let d = 1.0 - start;
    let safe_peak = max(peak, start + 1.0e-5);
    let new_peak = 1.0 - (d * d) / (safe_peak + d - start);
    let scaled = color * (new_peak / safe_peak);
    let gray_mix = 1.0 - 1.0 / (0.15 * (safe_peak - new_peak) + 1.0);
    let compressed = mix(scaled, vec3<f32>(new_peak), gray_mix);
    return clamp(select(compressed, color, peak < start), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn wo_tonemap_agx(color_in: vec3<f32>) -> vec3<f32> {
    let v = max(wo_sanitize_vec3(color_in, vec3<f32>(0.0)), vec3<f32>(WO_POW_EPS));
    let agx_in = vec3<f32>(
        dot(v, vec3<f32>(0.84247906, 0.07843360, 0.07922375)),
        dot(v, vec3<f32>(0.04232824, 0.87846864, 0.07916613)),
        dot(v, vec3<f32>(0.04237565, 0.07843360, 0.87914297))
    );
    let ev = clamp((log2(max(agx_in, vec3<f32>(WO_POW_EPS))) + vec3<f32>(12.47393)) / 16.5, vec3<f32>(0.0), vec3<f32>(1.0));
    let x2 = ev * ev;
    let x4 = x2 * x2;
    let curved = clamp(
        15.5 * x4 * x2 - 40.14 * x4 * ev + 31.96 * x4 - 6.868 * x2 * ev + 0.4298 * x2 + 0.1191 * ev - vec3<f32>(0.00232),
        vec3<f32>(0.0),
        vec3<f32>(1.0)
    );
    let luma = dot(curved, vec3<f32>(0.2126, 0.7152, 0.0722));
    let sat = max(vec3<f32>(luma) + (curved - vec3<f32>(luma)) * 1.24, vec3<f32>(WO_POW_EPS));
    let punchy = wo_safe_pow_vec3(sat, vec3<f32>(1.18));
    let agx_out = vec3<f32>(
        dot(punchy, vec3<f32>(1.19687901, -0.09802088, -0.09902974)),
        dot(punchy, vec3<f32>(-0.05289685, 1.15190313, -0.09896118)),
        dot(punchy, vec3<f32>(-0.05297164, -0.09804345, 1.15107367))
    );
    return wo_srgb_to_linear(clamp(agx_out, vec3<f32>(0.0), vec3<f32>(1.0)));
}

// ACES 2.0-inspired AP0->AP1 compression with smooth highlight hue preservation.
fn wo_tonemap_aces_20(color_in: vec3<f32>) -> vec3<f32> {
    let v = max(wo_sanitize_vec3(color_in, vec3<f32>(0.0)), vec3<f32>(0.0));
    let ap1 = vec3<f32>(
        dot(v, vec3<f32>(0.613097, 0.339523, 0.047379)),
        dot(v, vec3<f32>(0.070194, 0.916354, 0.013452)),
        dot(v, vec3<f32>(0.020616, 0.109570, 0.869815))
    );
    // Gamut compression guard against extreme negative primaries before sigmoid.
    let m = max(ap1.r, max(ap1.g, ap1.b));
    let safe_m = max(m, 1.0e-5);
    let dist = clamp((safe_m - ap1) / safe_m, vec3<f32>(0.0), vec3<f32>(1.0));
    let compressed = ap1 / (vec3<f32>(1.0) + dist * 0.12);
    let n = max(compressed, vec3<f32>(0.0));
    let a = n * (n + vec3<f32>(0.0245786)) - vec3<f32>(0.000090537);
    let b = n * (n * 0.983729 + vec3<f32>(0.432951)) + vec3<f32>(0.238081);
    let mapped = clamp(a / max(b, vec3<f32>(WO_POW_EPS)), vec3<f32>(0.0), vec3<f32>(1.0));
    let out_rgb = vec3<f32>(
        dot(mapped, vec3<f32>(1.705051, -0.621792, -0.083259)),
        dot(mapped, vec3<f32>(-0.130256, 1.140805, -0.010548)),
        dot(mapped, vec3<f32>(-0.024003, -0.128969, 1.152972))
    );
    return clamp(out_rgb, vec3<f32>(0.0), vec3<f32>(1.0));
}

fn wo_apply_tonemap(color_in: vec3<f32>, tonemap_mode: u32) -> vec3<f32> {
    if (tonemap_mode == WO_TONEMAP_AGX) {
        return wo_tonemap_agx(color_in);
    }
    if (tonemap_mode == WO_TONEMAP_ACES_20) {
        return wo_tonemap_aces_20(color_in);
    }
    return wo_tonemap_khronos_pbr_neutral(color_in);
}

// ---------------------------------------------------------------------------
// Physical Lens Optics (STRICTLY SKIPPED when u.mode_flags.x != 0u)
// ---------------------------------------------------------------------------

fn wo_vignette_cos4(
    uv: vec2<f32>,
    focal_length_mm: f32,
    sensor_half_diag_mm: f32,
    strength: f32
) -> f32 {
    let s = clamp(wo_sanitize_f32(strength, 0.0), 0.0, 1.0);
    if (s <= 1.0e-4) {
        return 1.0;
    }
    let fl = max(wo_sanitize_f32(focal_length_mm, 35.0), 1.0);
    let sd = max(wo_sanitize_f32(sensor_half_diag_mm, 21.63), 1.0);
    let r = length((uv - vec2<f32>(0.5)) * 2.0);
    let tan_theta = (r * sd) / fl;
    let cos2 = 1.0 / (1.0 + tan_theta * tan_theta);
    let cos4 = cos2 * cos2;
    return mix(1.0, cos4, s);
}

fn wo_sample_chromatic_aberration(
    hdr_tex: texture_2d<f32>,
    samp: sampler,
    uv: vec2<f32>,
    texel_size: vec2<f32>,
    lateral_ca_px: f32,
    longitudinal_ca_px: f32
) -> vec3<f32> {
    let lat = clamp(wo_sanitize_f32(lateral_ca_px, 0.0), 0.0, 12.0);
    let lon = clamp(wo_sanitize_f32(longitudinal_ca_px, 0.0), 0.0, 8.0);
    if (lat <= 1.0e-4 && lon <= 1.0e-4) {
        return max(wo_sanitize_vec3(textureSampleLevel(hdr_tex, samp, uv, 0.0).rgb, vec3<f32>(0.0)), vec3<f32>(0.0));
    }
    let delta = uv - vec2<f32>(0.5);
    let r_off = delta * (lat * texel_size * 2.0);
    let b_off = -delta * (lat * texel_size * 2.0);
    let cr = textureSampleLevel(hdr_tex, samp, clamp(uv + r_off, vec2<f32>(0.0005), vec2<f32>(0.9995)), 0.0).r;
    let cg = textureSampleLevel(hdr_tex, samp, clamp(uv, vec2<f32>(0.0005), vec2<f32>(0.9995)), 0.0).g;
    let cb = textureSampleLevel(hdr_tex, samp, clamp(uv + b_off, vec2<f32>(0.0005), vec2<f32>(0.9995)), 0.0).b;
    var rgb = max(wo_sanitize_vec3(vec3<f32>(cr, cg, cb), vec3<f32>(0.0)), vec3<f32>(0.0));
    if (lon > 1.0e-4) {
        let d = texel_size * lon;
        let s0 = max(textureSampleLevel(hdr_tex, samp, clamp(uv + vec2<f32>(d.x, 0.0), vec2<f32>(0.0005), vec2<f32>(0.9995)), 0.0).rgb, vec3<f32>(0.0));
        let s1 = max(textureSampleLevel(hdr_tex, samp, clamp(uv - vec2<f32>(d.x, 0.0), vec2<f32>(0.0005), vec2<f32>(0.9995)), 0.0).rgb, vec3<f32>(0.0));
        let fringe = (s0 + s1) * 0.5;
        rgb = vec3<f32>(mix(rgb.r, fringe.r, 0.18), rgb.g, mix(rgb.b, fringe.b, 0.24));
    }
    return rgb;
}

fn wo_aperture_starburst(
    hdr_tex: texture_2d<f32>,
    samp: sampler,
    uv: vec2<f32>,
    texel_size: vec2<f32>,
    blades: f32,
    threshold: f32,
    strength: f32
) -> vec3<f32> {
    let str = clamp(wo_sanitize_f32(strength, 0.0), 0.0, 2.0);
    if (str <= 1.0e-4) {
        return vec3<f32>(0.0);
    }
    let thresh = max(wo_sanitize_f32(threshold, 2.0), 0.1);
    let b_int = max(u32(round(clamp(wo_sanitize_f32(blades, 7.0), 3.0, 12.0))), 3u);
    let spikes = select(b_int * 2u, b_int, (b_int & 1u) == 0u);
    var acc = vec3<f32>(0.0);
    let n_spikes = min(spikes, 12u);
    for (var s: u32 = 0u; s < 12u; s = s + 1u) {
        if (s >= n_spikes) {
            break;
        }
        let ang = (f32(s) / f32(n_spikes)) * WO_TWO_PI;
        let dir = vec2<f32>(cos(ang), sin(ang));
        for (var k: u32 = 1u; k <= 3u; k = k + 1u) {
            let step_px = f32(k) * 5.0;
            let suv = clamp(uv + dir * (step_px * texel_size), vec2<f32>(0.0005), vec2<f32>(0.9995));
            let c = max(wo_sanitize_vec3(textureSampleLevel(hdr_tex, samp, suv, 0.0).rgb, vec3<f32>(0.0)), vec3<f32>(0.0));
            let lum = wo_luminance_709(c);
            let excess = max(lum - thresh, 0.0) / max(lum, 1.0e-4);
            acc += c * excess * (1.0 / f32(k));
        }
    }
    return acc * (str / f32(n_spikes * 2u));
}

fn wo_anamorphic_flare(
    hdr_tex: texture_2d<f32>,
    samp: sampler,
    uv: vec2<f32>,
    texel_size: vec2<f32>,
    threshold: f32,
    strength: f32
) -> vec3<f32> {
    let str = clamp(wo_sanitize_f32(strength, 0.0), 0.0, 2.0);
    if (str <= 1.0e-4) {
        return vec3<f32>(0.0);
    }
    let thresh = max(wo_sanitize_f32(threshold, 2.0), 0.1);
    var acc = vec3<f32>(0.0);
    for (var i: i32 = -4; i <= 4; i = i + 1) {
        if (i == 0) {
            continue;
        }
        let suv = clamp(uv + vec2<f32>(f32(i) * 9.0 * texel_size.x, 0.0), vec2<f32>(0.0005), vec2<f32>(0.9995));
        let c = max(wo_sanitize_vec3(textureSampleLevel(hdr_tex, samp, suv, 0.0).rgb, vec3<f32>(0.0)), vec3<f32>(0.0));
        let lum = wo_luminance_709(c);
        let excess = max(lum - thresh, 0.0) / max(lum, 1.0e-4);
        let w = 1.0 / (1.0 + abs(f32(i)) * 0.55);
        acc += c * excess * w;
    }
    return acc * vec3<f32>(0.32, 0.58, 1.15) * (str * 0.09);
}

fn wo_photochemical_halation(
    hdr_tex: texture_2d<f32>,
    samp: sampler,
    uv: vec2<f32>,
    texel_size: vec2<f32>,
    threshold: f32,
    strength: f32
) -> vec3<f32> {
    let str = clamp(wo_sanitize_f32(strength, 0.0), 0.0, 1.0);
    if (str <= 1.0e-4) {
        return vec3<f32>(0.0);
    }
    let thresh = max(wo_sanitize_f32(threshold, 1.5), 0.1);
    var ring = vec3<f32>(0.0);
    for (var k: u32 = 0u; k < 6u; k = k + 1u) {
        let ang = (f32(k) / 6.0) * WO_TWO_PI;
        let off = vec2<f32>(cos(ang), sin(ang)) * (6.5 * texel_size);
        let c = max(wo_sanitize_vec3(textureSampleLevel(hdr_tex, samp, clamp(uv + off, vec2<f32>(0.0005), vec2<f32>(0.9995)), 0.0).rgb, vec3<f32>(0.0)), vec3<f32>(0.0));
        let lum = wo_luminance_709(c);
        ring += c * max(lum - thresh, 0.0) / max(lum, 1.0e-4);
    }
    return (ring / 6.0) * vec3<f32>(1.0, 0.28, 0.06) * (str * 0.22);
}

fn wo_sensor_grain_and_dither(
    px: vec2<u32>,
    frame_seed: u32,
    grain_strength: f32,
    dither_strength: f32,
    luma: f32
) -> vec3<f32> {
    let gs = clamp(wo_sanitize_f32(grain_strength, 0.0), 0.0, 0.25);
    let ds = clamp(wo_sanitize_f32(dither_strength, 0.0), 0.0, 4.0);
    if (gs <= 1.0e-5 && ds <= 1.0e-5) {
        return vec3<f32>(0.0);
    }
    let base_seed = wo_xxhash32_3(px.x, px.y, frame_seed, 0x47524149u);
    let n0 = wo_pcg32_u01(base_seed);
    let n1 = wo_pcg32_u01(base_seed ^ 0x9E3779B9u);
    let n2 = wo_pcg32_u01(base_seed ^ 0x7F4A7C15u);
    let tri = (n0 + n1 - 1.0) * (ds / 255.0);
    let photon_scale = sqrt(max(luma, 0.001));
    let grain = (n2 - 0.5) * 2.0 * gs * mix(0.35, 1.0, clamp(1.0 - photon_scale, 0.0, 1.0));
    return vec3<f32>(tri + grain, -tri * 0.85 + grain, tri * 0.92 + grain);
}

fn wo_evaluate_physical_lens_optics(
    hdr_tex: texture_2d<f32>,
    samp: sampler,
    uv: vec2<f32>,
    px: vec2<u32>,
    u: PhysicalLensOpticsUniform
) -> vec3<f32> {
    let exposure = max(wo_sanitize_f32(u.exposure_and_lux.x, 1.0), 1.0e-5);
    let out_srgb = u.mode_flags.w != 0u;

    // Hard scientific bypass: zero lens/flare/CA/vignette/halation/Purkinje/CDL/grain,
    // strictly Khronos PBR Neutral tonemapper.
    if (u.mode_flags.x != 0u) {
        let raw = max(wo_sanitize_vec3(textureSampleLevel(hdr_tex, samp, uv, 0.0).rgb, vec3<f32>(0.0)), vec3<f32>(0.0));
        let mapped = wo_tonemap_khronos_pbr_neutral(raw * exposure);
        return select(mapped, wo_linear_to_srgb(mapped), out_srgb);
    }

    let dims = vec2<f32>(max(textureDimensions(hdr_tex, 0), vec2<u32>(1u)));
    let texel = vec2<f32>(1.0) / dims;
    var rgb = wo_sample_chromatic_aberration(
        hdr_tex, samp, uv, texel, u.flare_and_ca.z, u.flare_and_ca.w
    );
    rgb += wo_aperture_starburst(
        hdr_tex, samp, uv, texel, u.purkinje_and_blades.y, u.purkinje_and_blades.w, u.flare_and_ca.x
    );
    rgb += wo_anamorphic_flare(
        hdr_tex, samp, uv, texel, u.purkinje_and_blades.w, u.flare_and_ca.y
    );
    rgb += wo_photochemical_halation(
        hdr_tex, samp, uv, texel, u.purkinje_and_blades.w, u.vignette_halation_grain.y
    );
    rgb *= wo_vignette_cos4(
        uv, u.exposure_and_lux.z, u.purkinje_and_blades.z, u.vignette_halation_grain.x
    );
    rgb = max(rgb * exposure, vec3<f32>(0.0));
    rgb = wo_purkinje_shift(rgb, u.exposure_and_lux.y, u.purkinje_and_blades.x);
    rgb = wo_apply_asc_cdl(rgb, u.cdl_slope.xyz, u.cdl_offset.xyz, u.cdl_power.xyz, u.cdl_slope.w);
    rgb = wo_apply_oklab_grade(rgb, u.cdl_offset.w, u.cdl_power.w);

    var mapped = wo_apply_tonemap(rgb, u.mode_flags.y);
    let dither = wo_sensor_grain_and_dither(
        px, u.mode_flags.z, u.vignette_halation_grain.z, u.vignette_halation_grain.w, wo_luminance_709(mapped)
    );
    mapped = clamp(mapped + dither, vec3<f32>(0.0), vec3<f32>(1.0));
    return select(mapped, wo_linear_to_srgb(mapped), out_srgb);
}

// ---------------------------------------------------------------------------
// Entry points
// ---------------------------------------------------------------------------

@vertex
fn vs_lens_optics_main(@builtin(vertex_index) vid: u32) -> WoVertexOutput {
    let x = f32((vid << 1u) & 2u);
    let y = f32(vid & 2u);
    var out: WoVertexOutput;
    out.clip_pos = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    out.uv = vec2<f32>(x, y);
    return out;
}

@fragment
fn fs_lens_optics_main(in_vs: WoVertexOutput) -> @location(0) vec4<f32> {
    let uv = clamp(in_vs.uv, vec2<f32>(0.0), vec2<f32>(1.0));
    let px = vec2<u32>(max(in_vs.clip_pos.xy, vec2<f32>(0.0)));
    let rgb = wo_evaluate_physical_lens_optics(wo_hdr_tex, wo_linear_samp, uv, px, wo_lens_u);
    return vec4<f32>(rgb, 1.0);
}

@fragment
fn fs_wboit_composite_main(in_vs: WoVertexOutput) -> @location(0) vec4<f32> {
    let uv = clamp(in_vs.uv, vec2<f32>(0.0), vec2<f32>(1.0));
    let bg = textureSampleLevel(wo_hdr_tex, wo_linear_samp, uv, 0.0).rgb;
    let accum = textureSampleLevel(wo_wboit_accum_tex, wo_linear_samp, uv, 0.0);
    let reveal = textureSampleLevel(wo_wboit_reveal_tex, wo_linear_samp, uv, 0.0).r;
    return vec4<f32>(wboit_composite(accum, reveal, bg), 1.0);
}
