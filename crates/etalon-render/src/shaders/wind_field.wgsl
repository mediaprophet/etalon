// Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.
//
// WP-SOTA-16 Unified CorrelatedWindField 3D Compute Shader.
// Updates the 3D atmospheric velocity + pressure perturbation grid (xyz = u(x,t) m/s,
// w = delta_P Pa) from FluidPressureField + InstructiveDirectionEnvelope(s) + thermal
// buoyancy updrafts, and provides the shared advected curl/gust helper consumed across
// mesh, biome_grass, water, cohort_deform, and thermal_emf passes.

const WIND_TAU: f32 = 6.28318530718;
const WIND_GRAVITY_M_S2: f32 = 9.80665;
const WIND_MAX_ENVELOPES: u32 = 16u;
const WIND_MODE_AURA: u32 = 0u;
const WIND_MODE_PULSE: u32 = 1u;
const WIND_MAX_SPEED_M_S: f32 = 120.0;
const WIND_MAX_DELTA_P_PA: f32 = 50000.0;

struct FluidPressureField {
    cell_origin: vec4<f32>,     // xyz = world origin (m), w = ambient_temp_k
    cell_dimensions: vec4<f32>, // xyz = cell size (m), w = relative_humidity [0, 1]
    grid_resolution: vec4<u32>, // Nx, Ny, Nz, sim_tick_low32
};

struct InstructiveDirectionEnvelope {
    origin_and_radius: vec4<f32>,     // xyz = envelope focus (m), w = influence radius (m)
    wind_vector_and_gust: vec4<f32>,  // xyz = macro airflow u(x,t) (m/s), w = pressure_trough_pa
    time_bounds_and_phase: vec4<f32>, // x = start_s, y = duration_s, z = turbulence_intensity, w = moisture_flux_bias
    cohort_mask_and_flags: vec4<u32>, // x = target_cohort_id, y = mode (0=aura|1=pulse), z = instrument_id, w = flags
};

struct WindGridDispatchUniform {
    time_and_dt: vec4<f32>,      // x = sim_time_s, y = dt_s, z = plume_height_m, w = base_pressure_pa
    counts_and_flags: vec4<u32>, // x = envelope_count, y = buoyancy_cell_count, z = flags, w = reserved
};

// Mirrors AtmosphereUniform extension (64 B) for zero-binding-growth raster passes.
struct AtmosphereWindExtension {
    wind_origin_temp: vec4<f32>, // xyz = grid origin (m), w = ambient_temp_k
    wind_dims_rh: vec4<f32>,     // xyz = grid extent (m), w = relative_humidity [0, 1]
    wind_vel_gust: vec4<f32>,    // xyz = macro wind u (m/s), w = turbulence_intensity
    wind_time_press: vec4<f32>,  // x = sim_time_s, y = pressure_trough_pa, z = buoyancy_scale, w = flags
};

@group(0) @binding(0) var<uniform> fluid_field: FluidPressureField;
@group(0) @binding(1) var<uniform> dispatch_params: WindGridDispatchUniform;
@group(0) @binding(2) var<storage, read> envelopes: array<InstructiveDirectionEnvelope>;
@group(0) @binding(3) var<storage, read> thermal_buoyancy_delta_t: array<f32>;
@group(0) @binding(4) var<storage, read_write> wind_grid_out: array<vec4<f32>>;

fn wind_safe_normalize_xz(v: vec2<f32>) -> vec2<f32> {
    let len = length(v);
    if (len <= 1.0e-5) {
        return vec2<f32>(1.0, 0.0);
    }
    return v / len;
}

// Shared advected curl/gust helper using downstream traveling wave phase
// `dot(world_pos.xz, u_hat) - |u| * t` (replaces global lockstep two-sine sway).
fn wind_advected_curl_gust(
    world_pos: vec3<f32>,
    base_wind: vec3<f32>,
    turbulence: f32,
    time_s: f32,
) -> vec3<f32> {
    let speed = length(base_wind);
    let turb = max(turbulence, 0.0);
    if (speed <= 1.0e-5 || turb <= 1.0e-5) {
        return base_wind;
    }
    let u_hat_xz = wind_safe_normalize_xz(base_wind.xz);
    let perp_xz = vec2<f32>(-u_hat_xz.y, u_hat_xz.x);

    // Primary downstream traveling gust wave + cross-stream curl harmonics.
    let advected_coord = dot(world_pos.xz, u_hat_xz) - speed * time_s;
    let cross_coord = dot(world_pos.xz, perp_xz);
    let phase_a = advected_coord * 0.27 + cross_coord * 0.11;
    let phase_b = advected_coord * 0.61 - cross_coord * 0.37 + world_pos.y * 0.23;
    let phase_c = cross_coord * 0.43 + world_pos.y * 0.31 - speed * time_s * 0.35;

    let gust_long = 0.65 * sin(phase_a) + 0.35 * cos(phase_b);
    let curl_lat = 0.55 * cos(phase_a * 0.85 + 1.1) - 0.45 * sin(phase_c);
    let curl_vert = 0.35 * sin(phase_b - phase_c);

    let amp = speed * min(turb, 2.0);
    let delta_xz = u_hat_xz * (gust_long * amp * 0.35) + perp_xz * (curl_lat * amp * 0.22);
    let delta_y = curl_vert * amp * 0.14;
    return base_wind + vec3<f32>(delta_xz.x, delta_y, delta_xz.y);
}

// Raster-pass helper consuming AtmosphereWindExtension with zero extra UBO/TU bindings.
fn wind_sample_atmosphere_extension(
    ext: AtmosphereWindExtension,
    world_pos: vec3<f32>,
) -> vec3<f32> {
    let rel_pos = world_pos - ext.wind_origin_temp.xyz;
    return wind_advected_curl_gust(
        rel_pos,
        ext.wind_vel_gust.xyz,
        ext.wind_vel_gust.w,
        ext.wind_time_press.x,
    );
}

// Boussinesq free thermal buoyancy updraft: w_buoy = sqrt(g * max(Ts - Ta, 0) * H / Ta).
fn wind_thermal_buoyancy_updraft(
    delta_t_k: f32,
    ambient_temp_k: f32,
    plume_height_m: f32,
) -> f32 {
    let dt_pos = max(delta_t_k, 0.0);
    let h_pos = max(plume_height_m, 0.0);
    let ta_safe = clamp(ambient_temp_k, 150.0, 400.0);
    return sqrt((WIND_GRAVITY_M_S2 * dt_pos * h_pos) / ta_safe);
}

fn wind_envelope_temporal_weight(env: InstructiveDirectionEnvelope, sim_time_s: f32) -> f32 {
    let start_s = env.time_bounds_and_phase.x;
    let duration_s = env.time_bounds_and_phase.y;
    if (duration_s <= 1.0e-5) {
        return 0.0;
    }
    let elapsed = sim_time_s - start_s;
    if (elapsed < 0.0 || elapsed > duration_s) {
        return 0.0;
    }
    let u = clamp(elapsed / duration_s, 0.0, 1.0);
    let mode = env.cohort_mask_and_flags.y;
    if (mode == WIND_MODE_PULSE) {
        // Raised-cosine impulse: 0 at boundaries, 1 at midpoint.
        return 0.5 * (1.0 - cos(WIND_TAU * u));
    }
    if (mode == WIND_MODE_AURA) {
        // Smooth Tukey taper (10% rise/fall, sustained 1.0 plateau).
        let rise = smoothstep(0.0, 0.1, u);
        let fall = smoothstep(0.0, 0.1, 1.0 - u);
        return rise * fall;
    }
    return 0.0;
}

fn wind_envelope_spatial_weight(world_pos: vec3<f32>, env: InstructiveDirectionEnvelope) -> f32 {
    let radius = env.origin_and_radius.w;
    if (radius <= 1.0e-5) {
        return 0.0;
    }
    let dist = length(world_pos - env.origin_and_radius.xyz);
    if (dist >= radius) {
        return 0.0;
    }
    let t = clamp(1.0 - (dist / radius), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

fn wind_clamp_velocity(v: vec3<f32>) -> vec3<f32> {
    let speed = length(v);
    if (speed > WIND_MAX_SPEED_M_S) {
        return (v / speed) * WIND_MAX_SPEED_M_S;
    }
    return v;
}

@compute @workgroup_size(64, 1, 1)
fn cs_update_wind_field(@builtin(global_invocation_id) gid: vec3<u32>) {
    let nx = fluid_field.grid_resolution.x;
    let ny = fluid_field.grid_resolution.y;
    let nz = fluid_field.grid_resolution.z;
    if (nx == 0u || ny == 0u || nz == 0u || nx > 1024u || ny > 1024u || nz > 1024u) {
        return;
    }

    let plane = nx * ny;
    let total_cells = plane * nz;
    let out_cap = arrayLength(&wind_grid_out);
    let max_cells = min(total_cells, out_cap);
    let cell_idx = gid.x;
    if (cell_idx >= max_cells) {
        return;
    }

    let iz = cell_idx / plane;
    let rem = cell_idx - iz * plane;
    let iy = rem / nx;
    let ix = rem - iy * nx;

    let cell_dims = max(fluid_field.cell_dimensions.xyz, vec3<f32>(1.0e-4));
    let world_pos = fluid_field.cell_origin.xyz
        + (vec3<f32>(f32(ix) + 0.5, f32(iy) + 0.5, f32(iz) + 0.5) * cell_dims);

    let sim_time_s = max(dispatch_params.time_and_dt.x, 0.0);
    let plume_height_m = max(dispatch_params.time_and_dt.z, 0.0);
    let ambient_temp_k = clamp(fluid_field.cell_origin.w, 150.0, 400.0);

    let env_cap = min(
        min(dispatch_params.counts_and_flags.x, WIND_MAX_ENVELOPES),
        arrayLength(&envelopes),
    );

    var accum_vel = vec3<f32>(0.0, 0.0, 0.0);
    var accum_delta_p = 0.0;

    for (var e: u32 = 0u; e < env_cap; e = e + 1u) {
        let env = envelopes[e];
        let tw = wind_envelope_temporal_weight(env, sim_time_s);
        if (tw <= 1.0e-6) {
            continue;
        }
        let sw = wind_envelope_spatial_weight(world_pos, env);
        let weight = tw * sw;
        if (weight <= 1.0e-6) {
            continue;
        }
        let local_u = wind_advected_curl_gust(
            world_pos,
            env.wind_vector_and_gust.xyz,
            env.time_bounds_and_phase.z,
            sim_time_s,
        );
        accum_vel = accum_vel + local_u * weight;
        accum_delta_p = accum_delta_p + env.wind_vector_and_gust.w * weight;
    }

    // Coupling 2: Free thermal buoyancy updraft fed from thermal_emf_pass (T_s - T_a).
    let buoy_cap = min(
        dispatch_params.counts_and_flags.y,
        arrayLength(&thermal_buoyancy_delta_t),
    );
    if (cell_idx < buoy_cap) {
        let delta_t_k = thermal_buoyancy_delta_t[cell_idx];
        let w_buoy = wind_thermal_buoyancy_updraft(delta_t_k, ambient_temp_k, plume_height_m);
        accum_vel.y = accum_vel.y + w_buoy;
        // Hydrostatic thermal low-pressure deficit: delta_P = -rho_a * g * H * (dT / Ta).
        let thermal_dp = -1.225 * WIND_GRAVITY_M_S2 * plume_height_m * (max(delta_t_k, 0.0) / ambient_temp_k);
        accum_delta_p = accum_delta_p + thermal_dp;
    }

    let final_vel = wind_clamp_velocity(accum_vel);
    let final_dp = clamp(accum_delta_p, -WIND_MAX_DELTA_P_PA, WIND_MAX_DELTA_P_PA);
    wind_grid_out[cell_idx] = vec4<f32>(final_vel.x, final_vel.y, final_vel.z, final_dp);
}
