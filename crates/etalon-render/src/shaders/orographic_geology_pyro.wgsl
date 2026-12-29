// Copyright (c) 2026 Timothy Charles Holborn. Licensed under CC BY-NC-ND 4.0
//
// R4-D: 4D Orographic Boundary-Layer Wind, Geology/Erosion, Fire/Pyrolysis,
// Ice/Snow Optics, and Closed-Loop thermal_emf Radiative-to-Thermal Feedback.
// Pure ASCII, integer PCG32/XXHash32 hashing (zero sin/cos/fract hashes),
// guarded pow/log/sqrt/normalize, WebGPU-baseline storage binding count (6).

const OGP_PI: f32 = 3.14159265359;
const OGP_TAU: f32 = 6.28318530718;
const OGP_POW_EPS: f32 = 1.0e-6;
const OGP_LOG_EPS: f32 = 1.0e-6;
const OGP_STEFAN_BOLTZMANN: f32 = 5.6703744e-8;
const OGP_PLANCK_C1: f32 = 1.191043e8;
const OGP_PLANCK_C2: f32 = 14387.769;
const OGP_GRAVITY: f32 = 9.80665;
const OGP_AIR_DENSITY: f32 = 1.225;

const OGP_PYRO_DRY: u32 = 0u;
const OGP_PYRO_OUTGAS: u32 = 1u;
const OGP_PYRO_CHAR: u32 = 2u;
const OGP_PYRO_ASH: u32 = 3u;
const OGP_PYRO_IGNITION_K: f32 = 573.0;
const OGP_PYRO_CHAR_K: f32 = 700.0;

const OGP_PARTICLE_DUST: u32 = 0u;
const OGP_PARTICLE_POLLEN: u32 = 1u;
const OGP_PARTICLE_SPINDRIFT: u32 = 2u;
const OGP_PARTICLE_SEA_SPRAY: u32 = 3u;
const OGP_PARTICLE_LEAF: u32 = 4u;

const OGP_PLANCK_MIN_K: f32 = 1000.0;
const OGP_PLANCK_MAX_K: f32 = 6000.0;
const OGP_MAX_WIND_SPEED: f32 = 120.0;

struct OrographicWindUniform {
    // xyz: u_ref (m/s), w: z_ref (m)
    base_wind_and_ref_z: vec4<f32>,
    // x: z0 (m), y: ridge_gain, z: lee_rotor_gain, w: lee_decay_m
    roughness_and_ridge: vec4<f32>,
    // x: turbulence_intensity, y: integral_length_m, z: time_s, w: dt_s
    gust_params: vec4<f32>,
    // x: ambient_temp_k, y: solar_zenith_cos, z: latitude_rad, w: sea_level_m
    env_thermo: vec4<f32>,
    // x: base_snow_line_m, y: aspect_shift_m, z: sun_azimuth_rad, w: plume_height_m
    snow_and_fire: vec4<f32>,
};

struct ErosionParamsUniform {
    // x: width, y: height, z: step_index, w: flags
    grid_and_cell: vec4<u32>,
    // x: dx_m, y: dt_s, z: rainfall_rate, w: evap_rate
    cell_scale: vec4<f32>,
    // x: stream_power_k, y: area_exp_m, z: slope_exp_n, w: sediment_capacity_c
    hydraulic: vec4<f32>,
    // x: repose_tan, y: talus_creep_rate, z: deposit_rate, w: max_delta_m
    thermal: vec4<f32>,
};

struct ThermalFeedbackDispatchUniform {
    // x: ambient_temp_k, y: dt_s, z: plume_height_m, w: wind_speed_m_s
    ambient_and_dt: vec4<f32>,
    // x: cell_count, y: step_seed, z: flags, w: reserved
    counts_and_flags: vec4<u32>,
};

struct TerrainErosionCell {
    height_m: f32,
    water_depth_m: f32,
    sediment: f32,
    talus_depth_m: f32,
    flow_accum: f32,
    hardness: f32,
    snow_depth_m: f32,
    pad0: f32,
};

struct PyroThermalCell {
    temp_k: f32,
    moisture: f32,
    fuel_mass: f32,
    char_fraction: f32,
    ash_fraction: f32,
    heat_capacity_j_kg_k: f32,
    emissivity_lwir: f32,
    pyro_state: u32,
    rho_refl: f32,
    tau_trans: f32,
    incident_flux_w_m2: f32,
    ember_intensity: f32,
};

struct AeolianParticle {
    pos_and_life: vec4<f32>,
    vel_and_size: vec4<f32>,
    kind_and_seed: vec4<u32>,
};

@group(0) @binding(0) var<uniform> ogp_wind_cfg: OrographicWindUniform;
@group(0) @binding(1) var<uniform> ogp_erosion_cfg: ErosionParamsUniform;
@group(0) @binding(2) var<uniform> ogp_thermal_cfg: ThermalFeedbackDispatchUniform;
@group(0) @binding(3) var<storage, read> ogp_terrain_in: array<TerrainErosionCell>;
@group(0) @binding(4) var<storage, read_write> ogp_terrain_out: array<TerrainErosionCell>;
@group(0) @binding(5) var<storage, read> ogp_pyro_in: array<PyroThermalCell>;
@group(0) @binding(6) var<storage, read_write> ogp_pyro_out: array<PyroThermalCell>;
@group(0) @binding(7) var<storage, read_write> ogp_particles: array<AeolianParticle>;
@group(0) @binding(8) var<storage, read_write> ogp_wind_buoyancy_out: array<vec4<f32>>;

// --- Guarded Math & Integer PRNG (Zero sin/cos/fract Hashing) ---

fn ogp_safe_pow(base: f32, exponent: f32) -> f32 {
    return pow(max(base, OGP_POW_EPS), exponent);
}

fn ogp_safe_log(val: f32) -> f32 {
    return log(max(val, OGP_LOG_EPS));
}

fn ogp_safe_sqrt(val: f32) -> f32 {
    return sqrt(max(val, 0.0));
}

fn ogp_pow4(val: f32) -> f32 {
    let s = val * val;
    return s * s;
}

fn ogp_safe_normalize2(v: vec2<f32>, fallback: vec2<f32>) -> vec2<f32> {
    let len2 = dot(v, v);
    if (len2 <= 1.0e-10) {
        return fallback;
    }
    return v * inverseSqrt(max(len2, 1.0e-10));
}

fn ogp_safe_normalize3(v: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let len2 = dot(v, v);
    if (len2 <= 1.0e-10) {
        return fallback;
    }
    return v * inverseSqrt(max(len2, 1.0e-10));
}

fn ogp_pcg32(state_in: u32) -> u32 {
    let state = state_in * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn ogp_xxhash32_mix(seed: u32, lane: u32) -> u32 {
    var h = seed + lane * 3266489917u + 374761393u;
    h = ((h << 17u) | (h >> 15u)) * 668265263u;
    h = h ^ (h >> 15u);
    h = h * 2246822519u;
    h = h ^ (h >> 13u);
    h = h * 3266489917u;
    return h ^ (h >> 16u);
}

fn ogp_hash2_u32(cell: vec2<i32>, seed: u32) -> u32 {
    let h0 = ogp_xxhash32_mix(seed, bitcast<u32>(cell.x));
    return ogp_pcg32(h0 ^ ogp_xxhash32_mix(seed ^ 0x9E3779B9u, bitcast<u32>(cell.y)));
}

fn ogp_hash3_u32(cell: vec3<i32>, seed: u32) -> u32 {
    let h0 = ogp_hash2_u32(cell.xy, seed);
    return ogp_pcg32(h0 ^ ogp_xxhash32_mix(seed ^ 0x85EBCA6Bu, bitcast<u32>(cell.z)));
}

fn ogp_u32_to_unit(v: u32) -> f32 {
    return f32(v >> 8u) * (1.0 / 16777216.0);
}

fn ogp_value_noise2(p: vec2<f32>, seed: u32) -> f32 {
    let fl = floor(p);
    let i = vec2<i32>(fl);
    let f = p - fl;
    let u = f * f * (vec2<f32>(3.0) - 2.0 * f);
    let a = ogp_u32_to_unit(ogp_hash2_u32(i, seed));
    let b = ogp_u32_to_unit(ogp_hash2_u32(i + vec2<i32>(1, 0), seed));
    let c = ogp_u32_to_unit(ogp_hash2_u32(i + vec2<i32>(0, 1), seed));
    let d = ogp_u32_to_unit(ogp_hash2_u32(i + vec2<i32>(1, 1), seed));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn ogp_value_noise3(p: vec3<f32>, seed: u32) -> f32 {
    let fl = floor(p);
    let i = vec3<i32>(fl);
    let f = p - fl;
    let u = f * f * (vec3<f32>(3.0) - 2.0 * f);
    let c000 = ogp_u32_to_unit(ogp_hash3_u32(i + vec3<i32>(0, 0, 0), seed));
    let c100 = ogp_u32_to_unit(ogp_hash3_u32(i + vec3<i32>(1, 0, 0), seed));
    let c010 = ogp_u32_to_unit(ogp_hash3_u32(i + vec3<i32>(0, 1, 0), seed));
    let c110 = ogp_u32_to_unit(ogp_hash3_u32(i + vec3<i32>(1, 1, 0), seed));
    let c001 = ogp_u32_to_unit(ogp_hash3_u32(i + vec3<i32>(0, 0, 1), seed));
    let c101 = ogp_u32_to_unit(ogp_hash3_u32(i + vec3<i32>(1, 0, 1), seed));
    let c011 = ogp_u32_to_unit(ogp_hash3_u32(i + vec3<i32>(0, 1, 1), seed));
    let c111 = ogp_u32_to_unit(ogp_hash3_u32(i + vec3<i32>(1, 1, 1), seed));
    let x00 = mix(c000, c100, u.x);
    let x10 = mix(c010, c110, u.x);
    let x01 = mix(c001, c101, u.x);
    let x11 = mix(c011, c111, u.x);
    return mix(mix(x00, x10, u.y), mix(x01, x11, u.y), u.z);
}

fn ogp_fbm2(p: vec2<f32>, seed: u32, octaves: u32) -> f32 {
    var sum = 0.0;
    var amp = 0.5;
    var norm = 0.0;
    var q = p;
    let count = min(octaves, 6u);
    for (var k: u32 = 0u; k < count; k = k + 1u) {
        sum = sum + amp * ogp_value_noise2(q, seed ^ (k * 0x27D4EB2Du));
        norm = norm + amp;
        q = q * 2.03 + vec2<f32>(13.7, -7.9);
        amp = amp * 0.5;
    }
    return select(0.0, sum / norm, norm > 1.0e-6);
}

// --- 1. 4D Orographic Boundary-Layer Wind ---

// Logarithmic vertical shear: u(z) = u_ref * ln(max(z / z0, 1.0)) / ln(z_ref / z0).
fn ogp_log_vertical_shear_scale(z_m: f32, z_ref_m: f32, z0_m: f32) -> f32 {
    let z0 = max(z0_m, 1.0e-4);
    let z_ratio = max(z_m / z0, 1.0);
    let ref_ratio = max(z_ref_m / z0, 1.0001);
    let denom = max(ogp_safe_log(ref_ratio), OGP_LOG_EPS);
    return clamp(ogp_safe_log(z_ratio) / denom, 0.0, 3.0);
}

// Venturi ridge speedup: 1.0 + ridge_gain * max(slope_dot, 0.0).
fn ogp_venturi_ridge_speedup(slope_grad_xz: vec2<f32>, wind_dir_xz: vec2<f32>, ridge_gain: f32) -> f32 {
    let u_hat = ogp_safe_normalize2(wind_dir_xz, vec2<f32>(1.0, 0.0));
    let slope_dot = dot(slope_grad_xz, u_hat);
    return clamp(1.0 + max(ridge_gain, 0.0) * max(slope_dot, 0.0), 1.0, 4.0);
}

// Leeward rotor wake recirculation eddy behind elevated ridges.
fn ogp_leeward_rotor_wake(
    world_pos: vec3<f32>,
    ridge_pos: vec3<f32>,
    wind_dir_xz: vec2<f32>,
    ridge_height_m: f32,
    base_speed: f32,
    rotor_gain: f32,
    decay_len_m: f32,
) -> vec3<f32> {
    if (ridge_height_m <= 1.0e-3 || base_speed <= 1.0e-4 || rotor_gain <= 1.0e-4) {
        return vec3<f32>(0.0);
    }
    let u_hat = ogp_safe_normalize2(wind_dir_xz, vec2<f32>(1.0, 0.0));
    let rel_xz = world_pos.xz - ridge_pos.xz;
    let downwind = dot(rel_xz, u_hat);
    if (downwind <= 0.0) {
        return vec3<f32>(0.0);
    }
    let decay = max(decay_len_m, 1.0);
    let h_rel = (world_pos.y - ridge_pos.y) / max(ridge_height_m, 1.0);
    let wake_h = exp(-max(h_rel - 0.35, 0.0) * 2.2) * (1.0 - smoothstep(0.95, 1.35, h_rel));
    let env = exp(-downwind / decay) * wake_h * clamp(rotor_gain, 0.0, 2.0);
    let swirl_phase = (downwind / max(ridge_height_m * 1.4, 2.0)) * OGP_PI;
    // Lower half reverses against macro wind; core oscillates vertically as a rotor roller.
    let horiz_recirc = -cos(h_rel * OGP_PI) * sin(swirl_phase);
    let vert_recirc = cos(swirl_phase) * sin(clamp(h_rel, 0.0, 1.0) * OGP_PI);
    let horiz_vec = u_hat * (horiz_recirc * base_speed * env);
    return vec3<f32>(horiz_vec.x, vert_recirc * base_speed * env * 0.55, horiz_vec.y);
}

// Multi-octave Von Karman / Dryden turbulence spectrum via Taylor frozen advection.
fn ogp_von_karman_dryden_gust(
    world_pos: vec3<f32>,
    base_wind: vec3<f32>,
    turbulence: f32,
    integral_len_m: f32,
    time_s: f32,
    seed: u32,
) -> vec3<f32> {
    let speed = length(base_wind);
    let turb = clamp(turbulence, 0.0, 2.0);
    if (speed <= 1.0e-4 || turb <= 1.0e-4) {
        return vec3<f32>(0.0);
    }
    let u_hat = ogp_safe_normalize2(base_wind.xz, vec2<f32>(1.0, 0.0));
    let perp = vec2<f32>(-u_hat.y, u_hat.x);
    let len_scale = max(integral_len_m, 1.0);
    let advected_x = dot(world_pos.xz, u_hat) - speed * time_s;
    let cross_z = dot(world_pos.xz, perp);

    var accum_u = 0.0;
    var accum_v = 0.0;
    var accum_w = 0.0;
    var norm_long = 0.0;
    var norm_trans = 0.0;

    for (var band: u32 = 0u; band < 4u; band = band + 1u) {
        let freq_mul = f32(1u << band);
        let omega = freq_mul * 0.65;
        let denom_base = 1.0 + 1.339 * omega * omega;
        let psd_long = 1.0 / ogp_safe_pow(denom_base, 0.8333333);
        let psd_trans = (1.0 + 2.667 * 1.339 * omega * omega) / ogp_safe_pow(denom_base, 1.8333333);
        let w_long = ogp_safe_sqrt(psd_long);
        let w_trans = ogp_safe_sqrt(psd_trans);

        let b_seed = ogp_pcg32(seed ^ (band * 0x9E3779B9u));
        let p_off = ogp_u32_to_unit(b_seed) * OGP_TAU;
        let k = (OGP_TAU * freq_mul) / len_scale;
        let n_sample = ogp_value_noise3(
            vec3<f32>(advected_x * k * 0.35 + p_off, world_pos.y * k * 0.45, cross_z * k * 0.35),
            b_seed ^ 0xA511E9B3u,
        ) * 2.0 - 1.0;

        accum_u = accum_u + w_long * (0.6 * sin(advected_x * k + cross_z * k * 0.25 + p_off) + 0.4 * n_sample);
        accum_v = accum_v + w_trans * (0.6 * cos(cross_z * k + world_pos.y * k * 0.3 - p_off) + 0.4 * n_sample);
        accum_w = accum_w + w_trans * 0.65 * sin(advected_x * k * 0.8 - world_pos.y * k * 0.5 + p_off * 1.3);
        norm_long = norm_long + w_long;
        norm_trans = norm_trans + w_trans;
    }

    let sigma = speed * turb * 0.38;
    let du = (accum_u / max(norm_long, 1.0e-5)) * sigma;
    let dv = (accum_v / max(norm_trans, 1.0e-5)) * sigma * 0.78;
    let dw = (accum_w / max(norm_trans, 1.0e-5)) * sigma * 0.52;
    let h_delta = u_hat * du + perp * dv;
    return vec3<f32>(h_delta.x, dw, h_delta.y);
}

fn ogp_orographic_wind_sample(
    world_pos: vec3<f32>,
    ground_height_m: f32,
    slope_grad_xz: vec2<f32>,
    ridge_pos: vec3<f32>,
    ridge_height_m: f32,
    cfg: OrographicWindUniform,
    seed: u32,
) -> vec3<f32> {
    let base_wind = cfg.base_wind_and_ref_z.xyz;
    let z_above = max(world_pos.y - ground_height_m, 0.0);
    let shear = ogp_log_vertical_shear_scale(
        z_above,
        cfg.base_wind_and_ref_z.w,
        cfg.roughness_and_ridge.x,
    );
    let venturi = ogp_venturi_ridge_speedup(
        slope_grad_xz,
        base_wind.xz,
        cfg.roughness_and_ridge.y,
    );
    let sheared = base_wind * (shear * venturi);
    let rotor = ogp_leeward_rotor_wake(
        world_pos,
        ridge_pos,
        base_wind.xz,
        ridge_height_m,
        length(base_wind) * shear,
        cfg.roughness_and_ridge.z,
        cfg.roughness_and_ridge.w,
    );
    let gust = ogp_von_karman_dryden_gust(
        world_pos,
        sheared,
        cfg.gust_params.x,
        cfg.gust_params.y,
        cfg.gust_params.z,
        seed,
    );
    let combined = sheared + rotor + gust;
    let spd = length(combined);
    if (spd > OGP_MAX_WIND_SPEED) {
        return (combined / spd) * OGP_MAX_WIND_SPEED;
    }
    return combined;
}

// Advected grassland wind-waves propagating downstream across canopies/meadows.
fn ogp_grassland_wind_wave(
    world_xz: vec2<f32>,
    wind_xz: vec2<f32>,
    time_s: f32,
    stiffness: f32,
    seed: u32,
) -> vec2<f32> {
    let speed = length(wind_xz);
    let u_hat = ogp_safe_normalize2(wind_xz, vec2<f32>(1.0, 0.0));
    let perp = vec2<f32>(-u_hat.y, u_hat.x);
    let wave_speed = max(speed * 0.85, 0.35);
    let s_along = dot(world_xz, u_hat) - wave_speed * time_s;
    let s_cross = dot(world_xz, perp);
    let patch_mod = ogp_fbm2(vec2<f32>(s_along * 0.08, s_cross * 0.14), seed, 3u);
    let packet = 0.5 + 0.5 * sin(s_along * 0.42 + s_cross * 0.11 + patch_mod * 2.4);
    let flutter = sin(s_along * 2.15 + s_cross * 1.37 - time_s * 2.8) * 0.25;
    let bend_gain = (speed / max(stiffness + 1.0, 0.5)) * (0.35 + 0.65 * packet);
    return u_hat * (bend_gain + flutter * bend_gain * 0.2) + perp * (flutter * bend_gain * 0.3);
}

// Aeolian particulate advection: dust, pollen, spindrift, sea-spray, falling leaves.
fn ogp_advect_aeolian_particle(
    p_in: AeolianParticle,
    wind_vel: vec3<f32>,
    ground_height_m: f32,
    cfg: OrographicWindUniform,
    step_seed: u32,
) -> AeolianParticle {
    var p = p_in;
    let dt = clamp(cfg.gust_params.w, 0.0, 0.25);
    let life = p.pos_and_life.w - dt;
    let h0 = ogp_pcg32(p.kind_and_seed.y ^ step_seed);
    let h1 = ogp_pcg32(h0 ^ 0x9E3779B9u);
    let h2 = ogp_pcg32(h1 ^ 0x85EBCA6Bu);

    if (life <= 0.0) {
        let rx = (ogp_u32_to_unit(h0) - 0.5) * 80.0;
        let rz = (ogp_u32_to_unit(h1) - 0.5) * 80.0;
        let ry = ground_height_m + 0.5 + ogp_u32_to_unit(h2) * 18.0;
        p.pos_and_life = vec4<f32>(rx, ry, rz, 2.5 + ogp_u32_to_unit(h0 ^ h2) * 6.0);
        p.vel_and_size = vec4<f32>(wind_vel * 0.6, p.vel_and_size.w);
        p.kind_and_seed.y = h2;
        return p;
    }

    var drag = 1.6;
    var terminal_fall = -0.35;
    var turb_gain = 0.45;
    var flutter = vec3<f32>(0.0);
    let kind = p.kind_and_seed.x;

    if (kind == OGP_PARTICLE_POLLEN) {
        drag = 3.2;
        terminal_fall = -0.06;
        turb_gain = 0.85;
    } else if (kind == OGP_PARTICLE_SPINDRIFT) {
        drag = 2.4;
        terminal_fall = -1.15;
        turb_gain = 0.55;
    } else if (kind == OGP_PARTICLE_SEA_SPRAY) {
        drag = 1.1;
        terminal_fall = -2.4;
        turb_gain = 0.35;
    } else if (kind == OGP_PARTICLE_LEAF) {
        drag = 2.8;
        terminal_fall = -0.55;
        turb_gain = 0.7;
        let phase = cfg.gust_params.z * 3.4 + ogp_u32_to_unit(h0) * OGP_TAU;
        flutter = vec3<f32>(sin(phase) * 0.85, abs(cos(phase * 1.4)) * 0.25, cos(phase * 0.9) * 0.85);
    }

    let j = vec3<f32>(
        ogp_u32_to_unit(h0) - 0.5,
        ogp_u32_to_unit(h1) - 0.5,
        ogp_u32_to_unit(h2) - 0.5,
    ) * (2.0 * turb_gain);
    let vel_rel = wind_vel - p.vel_and_size.xyz;
    let accel = vel_rel * drag + vec3<f32>(0.0, terminal_fall, 0.0) + j + flutter;
    var next_vel = p.vel_and_size.xyz + accel * dt;
    var next_pos = p.pos_and_life.xyz + next_vel * dt;

    // Ground saltation bounce for dust and spindrift; settling for others.
    if (next_pos.y < ground_height_m + 0.03) {
        next_pos.y = ground_height_m + 0.03;
        if (kind == OGP_PARTICLE_DUST || kind == OGP_PARTICLE_SPINDRIFT) {
            next_vel.y = abs(next_vel.y) * 0.35 + 0.12 * length(wind_vel.xz);
        } else {
            next_vel = next_vel * 0.15;
        }
    }
    p.pos_and_life = vec4<f32>(next_pos, life);
    p.vel_and_size = vec4<f32>(next_vel, p.vel_and_size.w);
    p.kind_and_seed.y = h1;
    return p;
}

// --- 2. Geology & Erosion ---

// Full 3D Vector Displacement Map (VDM) offset supporting cliff overhangs.
fn ogp_vdm_overhang_offset(
    base_pos: vec3<f32>,
    geo_normal: vec3<f32>,
    tangent: vec3<f32>,
    bitangent: vec3<f32>,
    vdm_sample: vec3<f32>,
    scale_m: f32,
) -> vec3<f32> {
    let gn = ogp_safe_normalize3(geo_normal, vec3<f32>(0.0, 1.0, 0.0));
    let t_orth = ogp_safe_normalize3(tangent - gn * dot(tangent, gn), vec3<f32>(1.0, 0.0, 0.0));
    let b_orth = ogp_safe_normalize3(bitangent - gn * dot(bitangent, gn), cross(gn, t_orth));
    let offset = (t_orth * vdm_sample.x + gn * vdm_sample.y + b_orth * vdm_sample.z) * scale_m;
    return base_pos + offset;
}

// 3D stratified bedding planes and tectonic jointing fracture mask.
// Returns x: strata_value [0,1], y: joint_fracture_mask [0,1].
fn ogp_stratified_bedding_and_joints(
    world_pos: vec3<f32>,
    dip_dir_xz: vec2<f32>,
    dip_angle_rad: f32,
    layer_freq: f32,
    joint_freq: f32,
    seed: u32,
) -> vec2<f32> {
    let d_hat = ogp_safe_normalize2(dip_dir_xz, vec2<f32>(1.0, 0.0));
    let fold = (ogp_fbm2(world_pos.xz * 0.025, seed, 3u) - 0.5) * 4.5;
    let s_coord = world_pos.y * cos(dip_angle_rad)
        + dot(world_pos.xz, d_hat) * sin(dip_angle_rad)
        + fold;
    let strata_raw = 0.55 * sin(s_coord * layer_freq)
        + 0.30 * sin(s_coord * layer_freq * 2.71 + 1.1)
        + 0.15 * (ogp_value_noise3(world_pos * (layer_freq * 0.45), seed ^ 0x41C64E6Du) * 2.0 - 1.0);
    let strata_mask = clamp(0.5 + 0.5 * strata_raw, 0.0, 1.0);

    // Orthogonal tectonic joint sets warped by low-frequency noise.
    let warp = (ogp_value_noise3(world_pos * (joint_freq * 0.28), seed ^ 0xB5297A4Du) - 0.5) * 0.7;
    let j0 = abs(sin((dot(world_pos.xz, d_hat) + warp) * joint_freq * OGP_PI));
    let d_perp = vec2<f32>(-d_hat.y, d_hat.x);
    let j1 = abs(sin((dot(world_pos.xz, d_perp) - warp) * joint_freq * 0.79 * OGP_PI));
    let joint_crack = 1.0 - smoothstep(0.03, 0.16, min(j0, j1));
    return vec2<f32>(strata_mask, joint_crack);
}

// Orographic snow-line elevation with hemisphere-aware solar-aspect shift.
// World convention: +Z = South, -Z = North. Equator-facing slopes receive
// greater solar insolation and therefore carry a HIGHER snow-line.
fn ogp_orographic_snow_line_m(
    base_snow_line_m: f32,
    aspect_shift_m: f32,
    normal_xz: vec2<f32>,
    latitude_rad: f32,
    wind_dir_xz: vec2<f32>,
    wind_drift_m: f32,
) -> f32 {
    let hemi_sign = select(-1.0, 1.0, latitude_rad >= 0.0);
    let equator_dir = vec2<f32>(0.0, hemi_sign);
    let n_horiz = normal_xz;
    let n_len = length(n_horiz);
    let aspect_dot = select(0.0, dot(n_horiz / max(n_len, 1.0e-5), equator_dir), n_len > 1.0e-4);
    let slope_weight = clamp(n_len, 0.0, 1.0);
    let u_hat = ogp_safe_normalize2(wind_dir_xz, vec2<f32>(1.0, 0.0));
    let windward_dot = dot(n_horiz, -u_hat);
    let solar_shift = max(aspect_shift_m, 0.0) * aspect_dot * slope_weight;
    let orog_shift = -wind_drift_m * windward_dot;
    return max(base_snow_line_m + solar_shift + orog_shift, 0.0);
}

fn ogp_solar_aspect_insolation(
    world_normal: vec3<f32>,
    sun_dir: vec3<f32>,
    sky_view_factor: f32,
    elevation_m: f32,
) -> f32 {
    let n = ogp_safe_normalize3(world_normal, vec3<f32>(0.0, 1.0, 0.0));
    let l = ogp_safe_normalize3(sun_dir, vec3<f32>(0.0, 1.0, 0.0));
    let clearness = clamp(0.75 + 0.000045 * max(elevation_m, 0.0), 0.75, 1.15);
    let direct = max(dot(n, l), 0.0) * clearness;
    let diffuse = clamp(sky_view_factor, 0.0, 1.0) * 0.25 * max(n.y * 0.5 + 0.5, 0.0);
    return clamp(direct + diffuse, 0.0, 1.5);
}

// Talus sorting by angle of repose: 0 = soil/flat, 1 = sorted angular scree.
fn ogp_talus_sorting(slope_tan: f32, repose_tan: f32, bedding_hardness: f32, noise_val: f32) -> f32 {
    let s = max(slope_tan, 0.0);
    let r = max(repose_tan, 0.15);
    let lower = smoothstep(r * 0.45, r * 0.85, s);
    let upper = 1.0 - smoothstep(r * 1.02, r * 1.45, s);
    let soft_bias = mix(1.0, 0.45, clamp(bedding_hardness, 0.0, 1.0));
    return clamp(lower * upper * soft_bias * (0.75 + 0.25 * clamp(noise_val, 0.0, 1.0)), 0.0, 1.0);
}

// Height-lerp crevice splatting for crisp grit/moss/snow accumulation in recesses.
fn ogp_height_lerp_crevice_splat(
    h_a: f32,
    w_a: f32,
    h_b: f32,
    w_b: f32,
    crevice_ao: f32,
    contrast: f32,
) -> vec2<f32> {
    let c = max(contrast, 0.01);
    let recess = clamp(1.0 - crevice_ao, 0.0, 1.0);
    let score_a = h_a + w_a;
    let score_b = h_b + w_b + recess * 0.35;
    let m = max(score_a, score_b) - c;
    let ba = max(score_a - m, 0.0);
    let bb = max(score_b - m, 0.0);
    let inv = 1.0 / max(ba + bb, 1.0e-6);
    return vec2<f32>(ba * inv, bb * inv);
}

// Multi-km horizon occlusion march over the terrain heightfield storage buffer.
fn ogp_horizon_occlusion_from_grid(
    origin_xz: vec2<f32>,
    origin_y: f32,
    sun_dir: vec3<f32>,
    max_dist_m: f32,
    step_count: u32,
    dx_m: f32,
    grid_w: u32,
    grid_h: u32,
) -> f32 {
    if (grid_w == 0u || grid_h == 0u || step_count == 0u || dx_m <= 1.0e-4) {
        return 1.0;
    }
    let dir_xz_len = length(sun_dir.xz);
    if (sun_dir.y <= 0.0) {
        return 0.0;
    }
    let sun_tan = sun_dir.y / max(dir_xz_len, 1.0e-4);
    let step_dir_xz = ogp_safe_normalize2(sun_dir.xz, vec2<f32>(1.0, 0.0));
    let total_dist = max(max_dist_m, dx_m);
    let n_steps = min(step_count, 32u);
    var max_occ = 0.0;

    for (var s: u32 = 1u; s <= n_steps; s = s + 1u) {
        let u = f32(s) / f32(n_steps);
        // Quadratic step spacing concentrates resolution near the observer and spans multi-km ridges.
        let dist = total_dist * u * u;
        let sample_xz = origin_xz + step_dir_xz * dist;
        let gx = clamp(i32(round(sample_xz.x / dx_m)), 0, i32(grid_w) - 1);
        let gz = clamp(i32(round(sample_xz.y / dx_m)), 0, i32(grid_h) - 1);
        let idx = u32(gz) * grid_w + u32(gx);
        if (idx >= arrayLength(&ogp_terrain_in)) {
            continue;
        }
        let h_sample = ogp_terrain_in[idx].height_m;
        let elev_tan = (h_sample - origin_y) / max(dist, 1.0);
        let occ = smoothstep(sun_tan - 0.03, sun_tan + 0.04, elev_tan);
        max_occ = max(max_occ, occ);
    }
    return clamp(1.0 - max_occ, 0.0, 1.0);
}

// GPU Hydraulic (stream-power) + Thermal (talus creep) erosion cell update.
@compute @workgroup_size(8, 8, 1)
fn cs_erosion_step(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = ogp_erosion_cfg.grid_and_cell.x;
    let h = ogp_erosion_cfg.grid_and_cell.y;
    if (gid.x >= w || gid.y >= h || w == 0u || h == 0u) {
        return;
    }
    let idx = gid.y * w + gid.x;
    if (idx >= arrayLength(&ogp_terrain_in) || idx >= arrayLength(&ogp_terrain_out)) {
        return;
    }

    var cell = ogp_terrain_in[idx];
    let dx = max(ogp_erosion_cfg.cell_scale.x, 1.0e-3);
    let dt = clamp(ogp_erosion_cfg.cell_scale.y, 0.0, 10.0);
    let rain = max(ogp_erosion_cfg.cell_scale.z, 0.0);
    let evap = clamp(ogp_erosion_cfg.cell_scale.w, 0.0, 1.0);

    let xm = select(gid.x, gid.x - 1u, gid.x > 0u);
    let xp = min(gid.x + 1u, w - 1u);
    let ym = select(gid.y, gid.y - 1u, gid.y > 0u);
    let yp = min(gid.y + 1u, h - 1u);

    let h_xm = ogp_terrain_in[gid.y * w + xm].height_m;
    let h_xp = ogp_terrain_in[gid.y * w + xp].height_m;
    let h_ym = ogp_terrain_in[ym * w + gid.x].height_m;
    let h_yp = ogp_terrain_in[yp * w + gid.x].height_m;

    let gx = (h_xp - h_xm) / (2.0 * dx);
    let gz = (h_yp - h_ym) / (2.0 * dx);
    let slope_mag = ogp_safe_sqrt(gx * gx + gz * gz);

    // Hydraulic update: rainfall, evaporation, stream-power incision E = k * A^m * S^n.
    var water = max(cell.water_depth_m + rain * dt, 0.0);
    let k_sp = max(ogp_erosion_cfg.hydraulic.x, 0.0);
    let exp_m = clamp(ogp_erosion_cfg.hydraulic.y, 0.0, 2.0);
    let exp_n = clamp(ogp_erosion_cfg.hydraulic.z, 0.0, 3.0);
    let cap_c = max(ogp_erosion_cfg.hydraulic.w, 0.0);
    let area = max(cell.flow_accum + water * dx * dx, dx * dx);
    let soft_fac = clamp(1.0 - cell.hardness * 0.85, 0.1, 1.0);

    let incision = k_sp * soft_fac * ogp_safe_pow(area, exp_m) * ogp_safe_pow(max(slope_mag, 1.0e-5), exp_n) * dt;
    let capacity = cap_c * ogp_safe_sqrt(water) * slope_mag;
    let deposit_rate = clamp(ogp_erosion_cfg.thermal.z, 0.0, 1.0);
    let max_delta = max(ogp_erosion_cfg.thermal.w, 1.0e-4);

    var dh_hydro = 0.0;
    var sed = max(cell.sediment, 0.0);
    if (capacity > sed) {
        let erode_amt = min(incision, min(capacity - sed, max_delta));
        dh_hydro = -erode_amt;
        sed = sed + erode_amt;
    } else {
        let dep_amt = min((sed - capacity) * deposit_rate, max_delta);
        dh_hydro = dep_amt;
        sed = sed - dep_amt;
    }
    water = water * max(1.0 - evap * dt, 0.0);

    // Thermal erosion (talus creep) toward steepest neighbor below angle of repose.
    let repose_tan = max(ogp_erosion_cfg.thermal.x, 0.1);
    let creep_rate = clamp(ogp_erosion_cfg.thermal.y, 0.0, 0.5);
    let h_min_nbr = min(min(h_xm, h_xp), min(h_ym, h_yp));
    let h_max_nbr = max(max(h_xm, h_xp), max(h_ym, h_yp));
    let drop_tan = (cell.height_m - h_min_nbr) / dx;
    let supply_tan = (h_max_nbr - cell.height_m) / dx;

    var dh_talus = 0.0;
    var talus = max(cell.talus_depth_m, 0.0);
    if (drop_tan > repose_tan) {
        let excess = (drop_tan - repose_tan) * dx * creep_rate;
        let loss = min(excess, max_delta);
        dh_talus = dh_talus - loss;
        talus = max(talus - loss * 0.5, 0.0);
    }
    if (supply_tan > repose_tan) {
        let gain = min((supply_tan - repose_tan) * dx * creep_rate * 0.5, max_delta);
        dh_talus = dh_talus + gain;
        talus = talus + gain;
    }

    cell.height_m = cell.height_m + clamp(dh_hydro + dh_talus, -max_delta, max_delta);
    cell.water_depth_m = water;
    cell.sediment = sed;
    cell.talus_depth_m = talus;
    ogp_terrain_out[idx] = cell;
}

// --- 3. Fire, Pyrolysis, Ice & Snow ---

// Planck blackbody spectral radiance [W / (m^2 sr um)] clamped to 1000..=6000 K.
fn ogp_planck_radiance_clamped(wavelength_um: f32, temp_k: f32) -> f32 {
    let lam = max(wavelength_um, 0.05);
    let t = clamp(temp_k, OGP_PLANCK_MIN_K, OGP_PLANCK_MAX_K);
    let exponent = min(OGP_PLANCK_C2 / (lam * t), 80.0);
    let denom = exp(exponent) - 1.0;
    if (denom <= 1.0e-12) {
        return 0.0;
    }
    let lam2 = lam * lam;
    let lam5 = lam2 * lam2 * lam;
    return OGP_PLANCK_C1 / (lam5 * denom);
}

// Unclamped Planck radiance for ambient/LWIR thermal_emf band emission (>= 50 K).
fn ogp_planck_radiance_any_k(wavelength_um: f32, temp_k: f32) -> f32 {
    let lam = max(wavelength_um, 0.05);
    let t = max(temp_k, 50.0);
    let exponent = min(OGP_PLANCK_C2 / (lam * t), 80.0);
    let denom = exp(exponent) - 1.0;
    if (denom <= 1.0e-12) {
        return 0.0;
    }
    let lam2 = lam * lam;
    let lam5 = lam2 * lam2 * lam;
    return OGP_PLANCK_C1 / (lam5 * denom);
}

fn ogp_blackbody_linear_rgb(temp_k: f32) -> vec3<f32> {
    let t = clamp(temp_k, OGP_PLANCK_MIN_K, OGP_PLANCK_MAX_K);
    let r = ogp_planck_radiance_clamped(0.63, t);
    let g = ogp_planck_radiance_clamped(0.53, t);
    let b = ogp_planck_radiance_clamped(0.46, t);
    let max_c = max(max(r, g), max(b, 1.0e-12));
    return vec3<f32>(r, g, b) / max_c;
}

fn ogp_sanitize_f32(x: f32, fallback: f32) -> f32 {
    let ok = (x == x) && (abs(x) <= 1.0e20);
    return select(fallback, x, ok);
}

// Kirchhoff absorptivity conservation: rho + tau + alpha <= 1.0 (normalized when rho + tau > 1.0).
fn ogp_kirchhoff_absorptivity(rho: f32, tau: f32) -> f32 {
    var r = max(ogp_sanitize_f32(rho, 0.0), 0.0);
    var t = max(ogp_sanitize_f32(tau, 0.0), 0.0);
    let rt_sum = r + t;
    if (rt_sum > 1.0) {
        let inv_rt = 1.0 / rt_sum;
        r = r * inv_rt;
        t = t * inv_rt;
    }
    return clamp(1.0 - r - t, 0.0, 1.0);
}

// Solid-fuel pyrolysis state machine: 0=MoistureDry -> 1=Outgas -> 2=IncandescentChar -> 3=Ash.
fn ogp_pyrolysis_step(
    cell_in: PyroThermalCell,
    ambient_temp_k: f32,
    wind_speed_m_s: f32,
    dt_s: f32,
) -> PyroThermalCell {
    var c = cell_in;
    let dt = clamp(max(ogp_sanitize_f32(dt_s, 0.0), 0.0), 0.0, 1.0e6);
    let t_amb = clamp(ogp_sanitize_f32(ambient_temp_k, 293.15), 100.0, 500.0);
    let temp_cur = clamp(ogp_sanitize_f32(c.temp_k, t_amb), 50.0, OGP_PLANCK_MAX_K);
    let wind = max(ogp_sanitize_f32(wind_speed_m_s, 0.0), 0.0);
    var rho_c = max(ogp_sanitize_f32(c.rho_refl, 0.0), 0.0);
    var tau_c = max(ogp_sanitize_f32(c.tau_trans, 0.0), 0.0);
    let rt_sum = rho_c + tau_c;
    if (rt_sum > 1.0) {
        let inv_rt = 1.0 / rt_sum;
        rho_c = rho_c * inv_rt;
        tau_c = tau_c * inv_rt;
    }
    let alpha = ogp_kirchhoff_absorptivity(rho_c, tau_c);
    let eps = clamp(ogp_sanitize_f32(c.emissivity_lwir, 0.9), 0.05, 1.0);
    let flux_in = max(ogp_sanitize_f32(c.incident_flux_w_m2, 0.0), 0.0);
    let cp = max(ogp_sanitize_f32(c.heat_capacity_j_kg_k, 1000.0), 100.0);

    var q_exo = 0.0;
    var state = c.pyro_state;
    var moist = clamp(ogp_sanitize_f32(c.moisture, 0.0), 0.0, 1.0);
    var fuel = max(ogp_sanitize_f32(c.fuel_mass, 0.0), 0.0);
    var char_f = clamp(ogp_sanitize_f32(c.char_fraction, 0.0), 0.0, 1.0);
    var ash_f = clamp(ogp_sanitize_f32(c.ash_fraction, 0.0), 0.0, 1.0);

    if (state == OGP_PYRO_DRY) {
        if (temp_cur >= 373.0 && moist > 0.0) {
            let dry_rate = clamp((temp_cur - 363.0) * 0.0025 * dt, 0.0, moist);
            moist = moist - dry_rate;
        }
        if (moist <= 0.02 && temp_cur >= OGP_PYRO_IGNITION_K) {
            state = OGP_PYRO_OUTGAS;
        }
    } else if (state == OGP_PYRO_OUTGAS) {
        let rate = clamp(0.18 * (1.0 + 0.06 * wind) * dt, 0.0, 0.4);
        char_f = clamp(char_f + rate, 0.0, 1.0);
        fuel = max(fuel - rate * 0.35, 0.0);
        q_exo = 18000.0 * (1.0 + 0.04 * wind);
        if (char_f >= 0.45 && temp_cur >= OGP_PYRO_CHAR_K) {
            state = OGP_PYRO_CHAR;
        }
    } else if (state == OGP_PYRO_CHAR) {
        let ox_rate = clamp(0.12 * (1.0 + 0.08 * wind) * dt, 0.0, 0.35);
        ash_f = clamp(ash_f + ox_rate, 0.0, 1.0);
        char_f = clamp(char_f + ox_rate * 0.3, 0.0, 1.0);
        fuel = max(fuel - ox_rate * 0.55, 0.0);
        q_exo = 11000.0 * max(1.0 - ash_f, 0.05);
        if (fuel <= 0.02 || ash_f >= 0.92) {
            state = OGP_PYRO_ASH;
        }
    }

    let q_rad_in = alpha * flux_in;
    let q_rad_out = eps * OGP_STEFAN_BOLTZMANN * (ogp_pow4(max(temp_cur, 1.0)) - ogp_pow4(t_amb));
    let h_conv = 5.7 + 3.8 * wind;
    let q_conv = h_conv * (temp_cur - t_amb);
    let q_in = q_rad_in + q_exo;
    let q_net = q_in - q_rad_out - q_conv;
    let therm_mass = max(max(fuel, 0.08) * cp, 10.0);
    let delta_t = (q_net * dt) / therm_mass;
    var t_next = clamp(temp_cur + delta_t, 50.0, OGP_PLANCK_MAX_K);
    if (q_net < 0.0 && temp_cur > t_amb && q_in <= 0.0) {
        t_next = max(t_next, t_amb);
    }

    c.temp_k = t_next;
    c.rho_refl = rho_c;
    c.tau_trans = tau_c;
    c.moisture = moist;
    c.fuel_mass = fuel;
    c.char_fraction = char_f;
    c.ash_fraction = ash_f;
    c.pyro_state = state;
    c.ember_intensity = select(
        0.0,
        clamp((t_next - OGP_PYRO_IGNITION_K) / 900.0, 0.0, 1.0),
        state == OGP_PYRO_OUTGAS || state == OGP_PYRO_CHAR,
    );
    return c;
}

// Rothermel-inspired slope + wind firefront spread rate [m/s].
fn ogp_firefront_spread_rate(
    base_r0: f32,
    slope_tan: f32,
    wind_speed_m_s: f32,
    slope_wind_cos: f32,
    moisture: f32,
) -> f32 {
    let m_damp = exp(-3.5 * clamp(moisture, 0.0, 1.0));
    let phi_s = 5.275 * ogp_safe_pow(max(slope_tan, 0.0), 2.0) * max(slope_wind_cos, 0.0);
    let phi_w = 0.25 * ogp_safe_pow(max(wind_speed_m_s, 0.0), 1.35);
    return max(base_r0, 0.0) * (1.0 + phi_s + phi_w) * m_damp;
}

// Lofted spotting firebrand ballistic drift position.
fn ogp_spotting_firebrand_offset(
    origin: vec3<f32>,
    wind_vel: vec3<f32>,
    plume_updraft_m_s: f32,
    seed: u32,
    age_s: f32,
) -> vec3<f32> {
    let t = max(age_s, 0.0);
    let h0 = ogp_pcg32(seed);
    let h1 = ogp_pcg32(h0 ^ 0x9E3779B9u);
    let jitter_xz = vec2<f32>(ogp_u32_to_unit(h0) - 0.5, ogp_u32_to_unit(h1) - 0.5) * (t * 0.65);
    let lift_y = max(plume_updraft_m_s, 0.0) * t - 0.5 * OGP_GRAVITY * 0.28 * t * t;
    let drift = wind_vel * t + vec3<f32>(jitter_xz.x, lift_y, jitter_xz.y);
    return origin + drift;
}

// Schlieren refractive heat shimmer UV offset driven by Gladstone-Dale dn/dT.
fn ogp_schlieren_shimmer_uv(
    uv: vec2<f32>,
    world_pos: vec3<f32>,
    heat_flux_w_m2: f32,
    air_temp_k: f32,
    time_s: f32,
    seed: u32,
) -> vec2<f32> {
    let flux = max(heat_flux_w_m2, 0.0);
    if (flux <= 1.0) {
        return uv;
    }
    let t_safe = max(air_temp_k, 150.0);
    let dn_dt = -0.000293 * (273.15 / (t_safe * t_safe));
    let rising = vec3<f32>(world_pos.x * 2.2, world_pos.y * 2.8 - time_s * 5.2, world_pos.z * 2.2);
    let gx = ogp_value_noise3(rising + vec3<f32>(0.15, 0.0, 0.0), seed)
        - ogp_value_noise3(rising - vec3<f32>(0.15, 0.0, 0.0), seed);
    let gy = ogp_value_noise3(rising + vec3<f32>(0.0, 0.15, 0.0), seed ^ 0xA511E9B3u)
        - ogp_value_noise3(rising - vec3<f32>(0.0, 0.15, 0.0), seed ^ 0xA511E9B3u);
    let amp = clamp(abs(dn_dt) * flux * 2200.0, 0.0, 0.018);
    return uv + vec2<f32>(gx, gy) * amp;
}

// Multi-layer Beer-Lambert parallax ice absorption (glacial blue transmission + internal veil).
fn ogp_beer_lambert_ice_absorption(
    view_dir: vec3<f32>,
    surf_normal: vec3<f32>,
    thickness_m: f32,
    ior: f32,
    layer_count: u32,
    seed: u32,
) -> vec3<f32> {
    let v = ogp_safe_normalize3(view_dir, vec3<f32>(0.0, 1.0, 0.0));
    let n = ogp_safe_normalize3(surf_normal, vec3<f32>(0.0, 1.0, 0.0));
    let refr = refract(-v, n, 1.0 / max(ior, 1.01));
    let cos_t = max(abs(dot(refr, n)), 0.15);
    let total_path = max(thickness_m, 0.0) / cos_t;
    let sigma = vec3<f32>(0.45, 0.085, 0.022);
    let layers = max(min(layer_count, 8u), 1u);
    let dl = total_path / f32(layers);
    var transmittance = vec3<f32>(1.0);
    var veil = vec3<f32>(0.0);

    for (var k: u32 = 0u; k < layers; k = k + 1u) {
        let frac_d = (f32(k) + 0.5) / f32(layers);
        let p_layer = refr * (total_path * frac_d);
        let bubbles = ogp_value_noise3(p_layer * 4.5, seed ^ (k * 0x41C64E6Du));
        let scatter = smoothstep(0.62, 0.92, bubbles) * 0.18;
        veil = veil + transmittance * vec3<f32>(0.68, 0.84, 0.96) * scatter;
        transmittance = transmittance * exp(-sigma * dl);
    }
    return clamp(transmittance + veil, vec3<f32>(0.0), vec3<f32>(1.0));
}

// Deformable snow trail depression: x = trough_depth_m, y = displaced_berm_m.
fn ogp_deformable_snow_depression(
    snow_depth_m: f32,
    foot_pos_xz: vec2<f32>,
    world_xz: vec2<f32>,
    radius_m: f32,
    load_factor: f32,
) -> vec2<f32> {
    let depth = max(snow_depth_m, 0.0);
    let r = max(radius_m, 0.05);
    let dist_norm = length(world_xz - foot_pos_xz) / r;
    let load = clamp(load_factor, 0.0, 1.0);
    let trough = (1.0 - smoothstep(0.55, 1.0, dist_norm)) * depth * (0.45 + 0.45 * load);
    let berm = exp(-ogp_safe_pow((dist_norm - 1.12) / 0.28, 2.0)) * depth * 0.18 * load;
    return vec2<f32>(trough, berm);
}

// Discrete microfacet ice/snow sparkle glints strictly using integer PCG32.
fn ogp_snow_sparkle_glint(
    world_pos: vec3<f32>,
    view_dir: vec3<f32>,
    light_dir: vec3<f32>,
    surf_normal: vec3<f32>,
    grain_scale: f32,
    seed: u32,
) -> f32 {
    let cell = vec3<i32>(floor(world_pos * max(grain_scale, 1.0)));
    let h0 = ogp_hash3_u32(cell, seed);
    let h1 = ogp_pcg32(h0 ^ 0x9E3779B9u);
    let h2 = ogp_pcg32(h1 ^ 0x85EBCA6Bu);
    let n = ogp_safe_normalize3(surf_normal, vec3<f32>(0.0, 1.0, 0.0));
    let jitter = vec3<f32>(
        ogp_u32_to_unit(h0) * 2.0 - 1.0,
        ogp_u32_to_unit(h1) * 2.0 - 1.0,
        ogp_u32_to_unit(h2) * 2.0 - 1.0,
    );
    let facet_n = ogp_safe_normalize3(n + jitter * 0.42, n);
    let half_v = ogp_safe_normalize3(view_dir + light_dir, n);
    let ndh = max(dot(facet_n, half_v), 0.0);
    let glint = ogp_safe_pow(ndh, 256.0);
    return select(0.0, glint * 2.5, (h0 & 7u) == 0u);
}

// --- Compute Entry Points ---

@compute @workgroup_size(64, 1, 1)
fn cs_thermal_pyro_feedback_step(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let count = min(ogp_thermal_cfg.counts_and_flags.x, arrayLength(&ogp_pyro_in));
    if (idx >= count || idx >= arrayLength(&ogp_pyro_out)) {
        return;
    }
    let ambient_k = ogp_thermal_cfg.ambient_and_dt.x;
    let dt_s = ogp_thermal_cfg.ambient_and_dt.y;
    let plume_h = max(ogp_thermal_cfg.ambient_and_dt.z, 0.0);
    let wind_spd = max(ogp_thermal_cfg.ambient_and_dt.w, 0.0);

    let updated = ogp_pyrolysis_step(ogp_pyro_in[idx], ambient_k, wind_spd, dt_s);
    ogp_pyro_out[idx] = updated;

    if (idx < arrayLength(&ogp_wind_buoyancy_out)) {
        let dt_pos = max(updated.temp_k - ambient_k, 0.0);
        let ta_safe = clamp(ambient_k, 150.0, 400.0);
        let w_buoy = ogp_safe_sqrt((OGP_GRAVITY * dt_pos * plume_h) / ta_safe);
        let lwir_rad = ogp_planck_radiance_any_k(10.5, updated.temp_k) * clamp(updated.emissivity_lwir, 0.0, 1.0);
        ogp_wind_buoyancy_out[idx] = vec4<f32>(0.0, w_buoy, 0.0, lwir_rad);
    }
}

@compute @workgroup_size(64, 1, 1)
fn cs_aeolian_advect_step(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= arrayLength(&ogp_particles)) {
        return;
    }
    let p = ogp_particles[idx];
    let sea_lvl = ogp_wind_cfg.env_thermo.w;
    let local_wind = ogp_orographic_wind_sample(
        p.pos_and_life.xyz,
        sea_lvl,
        vec2<f32>(0.0, 0.0),
        vec3<f32>(0.0, sea_lvl, 0.0),
        0.0,
        ogp_wind_cfg,
        p.kind_and_seed.y ^ ogp_thermal_cfg.counts_and_flags.y,
    );
    ogp_particles[idx] = ogp_advect_aeolian_particle(
        p,
        local_wind,
        sea_lvl,
        ogp_wind_cfg,
        ogp_thermal_cfg.counts_and_flags.y ^ idx,
    );
}
