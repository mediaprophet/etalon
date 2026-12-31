// Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.
//
// WP-SOTA-16: Sky-Synced Froxel Volumetric Fog & Aerial Perspective Compute Shader.
// Single-pass front-to-back raymarch per frustum column (x, y) over z = 0..nz:
// - Rayleigh + Henyey-Greenstein Mie phase synchronized with `sky.wgsl` (g = 0.76)
// - Exponential depth-sliced froxels (160x90x64 H3-H5, 64x36x24 H2, bypassed H0-H1)
// - CSM sun visibility sampling (`sun_shadow_csm`) + wind-advected particulate & thermal
//   buoyancy plume density (`wind_plume_grid`)
// - Exact Beer-Lambert monotonic transmittance T(d2) <= T(d1) written to Rgba16Float 3D LUT.

const PI: f32 = 3.14159265359;
const MAX_HALF_RADIANCE: f32 = 65000.0;
const FROXEL_FLAG_SHADOW: u32 = 1u;
const FROXEL_FLAG_WIND_PLUME: u32 = 2u;
const FROXEL_FLAG_LOCAL_EMISSIVE: u32 = 4u;
const EMISSIVE_ROLE_APPEARANCE_ONLY: u32 = 0u;

struct FroxelFogUniform {
    inv_view_proj: mat4x4<f32>,
    camera_pos_near: vec4<f32>,   // xyz: camera world pos (m), w: near plane (m)
    far_height_params: vec4<f32>, // x: far plane (m), y: height falloff (1/m), z: base alt (m), w: slice power k >= 1
    sun_dir_radiance: vec4<f32>,  // xyz: normalized sun dir, w: sun radiance
    rayleigh_coeff_g: vec4<f32>,  // xyz: beta_r (m^-1), w: Mie asymmetry g
    mie_coeff_ext: vec4<f32>,     // xyz: beta_m (m^-1), w: baseline extinction scale
    ambient_sky_plume: vec4<f32>, // xyz: ambient sky multiple scatter, w: buoyancy plume density gain
    wind_vel_time: vec4<f32>,     // xyz: wind velocity (m/s), w: sim time (s)
    wind_origin_inv: vec4<f32>,   // xyz: wind domain origin (m), w: inverse domain extent (1/m)
    csm_splits_bias: vec4<f32>,   // x: cascade 0 split (m), y: cascade 1 split (m), z: shadow strength, w: bias
    grid_dims_flags: vec4<u32>,   // x: nx, y: ny, z: nz, w: flags (bit 0 shadow, bit 1 wind plume, bit 2 local emissive glow)
};

struct SunShadowCascade {
    light_view_proj: mat4x4<f32>,
    params: vec4<f32>, // x: enabled (>0.5), y: inv_size, z: receiver_bias, w: ambient_floor
};

struct FroxelLocalEmitter {
    pos_radius: vec4<f32>,      // xyz: world pos (m), w: radius (m)
    color_intensity: vec4<f32>, // rgb: linear color, w: intensity
    role_and_shape: vec4<u32>,  // x: EmissiveRole (0=appearance_only), y: shape, z/w: reserved
};

struct FroxelLocalEmitterUniform {
    counts_and_pad: vec4<u32>, // x: active emitter count (<= 8)
    emitters: array<FroxelLocalEmitter, 8>,
};

@group(0) @binding(0) var<uniform> fog: FroxelFogUniform;
@group(0) @binding(1) var<uniform> sun_cascade: SunShadowCascade;
@group(0) @binding(2) var sun_shadow_csm: texture_depth_2d_array;
@group(0) @binding(3) var sun_shadow_sampler: sampler_comparison;
@group(0) @binding(4) var wind_plume_grid: texture_3d<f32>;
@group(0) @binding(5) var wind_sampler: sampler;
@group(0) @binding(6) var froxel_volume: texture_storage_3d<rgba16float, write>;
@group(0) @binding(7) var<uniform> local_emitters: FroxelLocalEmitterUniform;

fn safe_normalize_v3(v: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let m2 = dot(v, v);
    let ok = (m2 > 1.0e-10) && (m2 < 1.0e20);
    return select(fallback, v * inverseSqrt(max(m2, 1.0e-10)), ok);
}

fn rayleigh_phase(cos_theta: f32) -> f32 {
    return (3.0 / (16.0 * PI)) * (1.0 + cos_theta * cos_theta);
}

fn henyey_greenstein_phase(cos_theta: f32, g_in: f32) -> f32 {
    let g = clamp(g_in, -0.99, 0.99);
    let g2 = g * g;
    let denom = max(1.0 + g2 - 2.0 * g * cos_theta, 0.015);
    return (1.0 - g2) / (4.0 * PI * denom * sqrt(denom));
}

fn slice_depth_m(z_idx: f32, nz_f: f32, near_m: f32, far_m: f32, power: f32) -> f32 {
    let u = clamp(z_idx / max(nz_f, 1.0), 0.0, 1.0);
    let shaped = pow(u, max(power, 1.0));
    return near_m + (far_m - near_m) * shaped;
}

fn reconstruct_ray_dir(uv: vec2<f32>) -> vec3<f32> {
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let clip_probe = vec4<f32>(ndc, 0.5, 1.0);
    let world_h = fog.inv_view_proj * clip_probe;
    let inv_w = select(1.0, 1.0 / world_h.w, abs(world_h.w) > 1.0e-6);
    let world_probe = world_h.xyz * inv_w;
    return safe_normalize_v3(world_probe - fog.camera_pos_near.xyz, vec3<f32>(0.0, 0.0, -1.0));
}

fn sample_sun_visibility(world_pos: vec3<f32>) -> f32 {
    let shadow_flag = (fog.grid_dims_flags.w & 1u) != 0u;
    if (!shadow_flag || sun_cascade.params.x < 0.5) {
        return 1.0;
    }
    let lclip = sun_cascade.light_view_proj * vec4<f32>(world_pos, 1.0);
    if (abs(lclip.w) <= 1.0e-6) {
        return 1.0;
    }
    let lndc = lclip.xyz / lclip.w;
    let suv = vec2<f32>(lndc.x * 0.5 + 0.5, 0.5 - lndc.y * 0.5);
    let in_bounds = (suv.x >= 0.0) && (suv.x <= 1.0)
        && (suv.y >= 0.0) && (suv.y <= 1.0)
        && (lndc.z >= 0.0) && (lndc.z <= 1.0);
    let bias = max(fog.csm_splits_bias.w, sun_cascade.params.z);
    let depth_ref = clamp(lndc.z - bias, 0.0, 1.0);
    let clamped_uv = clamp(suv, vec2<f32>(0.0), vec2<f32>(1.0));
    let raw_vis = textureSampleCompareLevel(sun_shadow_csm, sun_shadow_sampler, clamped_uv, 0i, depth_ref);
    let vis = select(1.0, raw_vis, in_bounds);
    let strength = clamp(fog.csm_splits_bias.z, 0.0, 1.0);
    return mix(1.0, max(vis, clamp(sun_cascade.params.w, 0.0, 1.0)), strength);
}

fn sample_wind_buoyancy_plume(world_pos: vec3<f32>) -> f32 {
    let plume_flag = (fog.grid_dims_flags.w & 2u) != 0u;
    if (!plume_flag || fog.ambient_sky_plume.w <= 0.0) {
        return 0.0;
    }
    let inv_scale = max(fog.wind_origin_inv.w, 1.0e-5);
    let base_uvw = (world_pos - fog.wind_origin_inv.xyz) * inv_scale;
    let base_clamped = clamp(base_uvw, vec3<f32>(0.0), vec3<f32>(1.0));
    let local_sample = textureSampleLevel(wind_plume_grid, wind_sampler, base_clamped, 0.0);
    // wind_plume_grid.rgb encodes local unit wind direction in [0, 1] -> [-1, 1]; combine with macro speed.
    let macro_speed = length(fog.wind_vel_time.xyz);
    let local_dir = local_sample.rgb * 2.0 - vec3<f32>(1.0);
    let local_dir_len = length(local_dir);
    let local_wind = select(
        fog.wind_vel_time.xyz,
        (local_dir / max(local_dir_len, 1.0e-4)) * macro_speed,
        local_dir_len > 0.05 && macro_speed > 1.0e-4,
    );
    let advected_pos = world_pos - local_wind * (fog.wind_vel_time.w * 0.15);
    let uvw = (advected_pos - fog.wind_origin_inv.xyz) * inv_scale;
    let inside = all(uvw >= vec3<f32>(0.0)) && all(uvw <= vec3<f32>(1.0));
    let clamped = clamp(uvw, vec3<f32>(0.0), vec3<f32>(1.0));
    let sample4 = textureSampleLevel(wind_plume_grid, wind_sampler, clamped, 0.0);
    let plume_density = max(sample4.w, 0.0) * fog.ambient_sky_plume.w;
    return select(0.0, plume_density, inside);
}

// Bounded analytical inverse-square + Henyey-Greenstein local/emissive fog scatter.
// Strictly skips any emitter marked appearance_only (role_flags == 0u) or non-positive intensity.
fn eval_local_emissive_fog_scatter(
    world_pos: vec3<f32>,
    ray_dir: vec3<f32>,
    emitter_pos_radius: vec4<f32>,
    emitter_color_intensity: vec4<f32>,
    role_flags: u32,
    mie_g: f32,
    sigma_s: vec3<f32>,
) -> vec3<f32> {
    if (role_flags == EMISSIVE_ROLE_APPEARANCE_ONLY || emitter_color_intensity.w <= 0.0 || emitter_pos_radius.w <= 0.05) {
        return vec3<f32>(0.0);
    }
    let to_emitter = emitter_pos_radius.xyz - world_pos;
    let dist_sq = dot(to_emitter, to_emitter);
    let radius = emitter_pos_radius.w;
    if (dist_sq >= radius * radius) {
        return vec3<f32>(0.0);
    }
    let dist = sqrt(max(dist_sq, 1.0e-8));
    let l_dir = to_emitter / dist;
    let ratio = dist / radius;
    let r2 = ratio * ratio;
    let window = clamp(1.0 - r2 * r2, 0.0, 1.0);
    let atten = (window * window) / (dist_sq + 0.15);
    let phase = henyey_greenstein_phase(clamp(dot(ray_dir, l_dir), -1.0, 1.0), mie_g);
    let radiance = max(emitter_color_intensity.rgb, vec3<f32>(0.0)) * (emitter_color_intensity.w * atten * phase);
    return min(sigma_s * radiance, vec3<f32>(MAX_HALF_RADIANCE));
}

// Area-emitter regularized local emissive scatter (prevents near-field fog spikes on panels/tubes).
fn eval_local_emissive_fog_area_scatter(
    world_pos: vec3<f32>,
    ray_dir: vec3<f32>,
    emitter_pos_radius: vec4<f32>,
    emitter_color_intensity: vec4<f32>,
    emitter_normal: vec3<f32>,
    emitter_eff_radius: f32,
    role_flags: u32,
    mie_g: f32,
    sigma_s: vec3<f32>,
) -> vec3<f32> {
    if (role_flags == EMISSIVE_ROLE_APPEARANCE_ONLY || emitter_color_intensity.w <= 0.0 || emitter_pos_radius.w <= 0.05) {
        return vec3<f32>(0.0);
    }
    let to_emitter = emitter_pos_radius.xyz - world_pos;
    let dist_sq = dot(to_emitter, to_emitter);
    let radius = emitter_pos_radius.w;
    if (dist_sq >= radius * radius) {
        return vec3<f32>(0.0);
    }
    let dist = sqrt(max(dist_sq, 1.0e-8));
    let l_dir = to_emitter / dist;
    let ln = safe_normalize_v3(emitter_normal, -l_dir);
    let emit_cos = max(dot(-l_dir, ln), 0.0);
    if (emit_cos <= 1.0e-4) {
        return vec3<f32>(0.0);
    }
    let r_eff = max(emitter_eff_radius, 0.02);
    let ratio = max(dist - r_eff, 0.0) / radius;
    let r2 = ratio * ratio;
    let window = clamp(1.0 - r2 * r2, 0.0, 1.0);
    let atten = (window * window) * emit_cos / (dist_sq + r_eff * r_eff + 0.15);
    let phase = henyey_greenstein_phase(clamp(dot(ray_dir, l_dir), -1.0, 1.0), mie_g);
    let radiance = max(emitter_color_intensity.rgb, vec3<f32>(0.0)) * (emitter_color_intensity.w * atten * phase);
    return min(sigma_s * radiance, vec3<f32>(MAX_HALF_RADIANCE));
}

@compute @workgroup_size(8, 8, 1)
fn integrate_froxel_volume(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = fog.grid_dims_flags.xyz;
    if (dims.x == 0u || dims.y == 0u || dims.z == 0u) {
        return;
    }
    if (gid.x >= dims.x || gid.y >= dims.y) {
        return;
    }

    let nx_f = f32(dims.x);
    let ny_f = f32(dims.y);
    let nz_f = f32(dims.z);
    let uv = (vec2<f32>(f32(gid.x), f32(gid.y)) + vec2<f32>(0.5)) / vec2<f32>(nx_f, ny_f);
    let ray_dir = reconstruct_ray_dir(uv);
    let sun_dir = safe_normalize_v3(fog.sun_dir_radiance.xyz, vec3<f32>(0.0, 1.0, 0.0));
    let sun_rad = max(fog.sun_dir_radiance.w, 0.0);

    let near_m = max(fog.camera_pos_near.w, 0.05);
    let far_m = max(fog.far_height_params.x, near_m + 1.0);
    let height_falloff = max(fog.far_height_params.y, 0.0);
    let base_alt_m = fog.far_height_params.z;
    let slice_pow = clamp(fog.far_height_params.w, 1.0, 6.0);

    let cos_theta = clamp(dot(ray_dir, sun_dir), -1.0, 1.0);
    let p_rayleigh = rayleigh_phase(cos_theta);
    let p_mie = henyey_greenstein_phase(cos_theta, fog.rayleigh_coeff_g.w);

    let beta_r_base = max(fog.rayleigh_coeff_g.xyz, vec3<f32>(0.0));
    let beta_m_base = max(fog.mie_coeff_ext.xyz, vec3<f32>(0.0));
    let ext_scale = max(fog.mie_coeff_ext.w, 0.0);
    let ambient_sky = max(fog.ambient_sky_plume.xyz, vec3<f32>(0.0));

    var accum_scatter = vec3<f32>(0.0);
    var transmittance = 1.0;

    for (var z: u32 = 0u; z < dims.z; z = z + 1u) {
        let d0 = slice_depth_m(f32(z), nz_f, near_m, far_m, slice_pow);
        let d1 = slice_depth_m(f32(z + 1u), nz_f, near_m, far_m, slice_pow);
        let dz = max(d1 - d0, 1.0e-4);
        let d_mid = 0.5 * (d0 + d1);
        let world_pos = fog.camera_pos_near.xyz + ray_dir * d_mid;

        let alt_delta = max(world_pos.y - base_alt_m, 0.0);
        let height_density = exp(-min(alt_delta * height_falloff, 32.0));
        let plume_density = sample_wind_buoyancy_plume(world_pos);
        let sun_vis = sample_sun_visibility(world_pos);

        let sigma_r = beta_r_base * height_density;
        let sigma_m = beta_m_base * (height_density + plume_density);
        let sigma_s = sigma_r + sigma_m;
        let sigma_t_rgb = (sigma_r + sigma_m * 1.11) * max(ext_scale, 1.0e-5);
        let sigma_t = max(dot(sigma_t_rgb, vec3<f32>(0.2126, 0.7152, 0.0722)), 0.0);

        let direct_scatter = (sigma_r * p_rayleigh + sigma_m * p_mie) * (sun_rad * sun_vis);
        let ambient_scatter = sigma_s * ambient_sky * (1.0 / (4.0 * PI));
        var local_emissive_scatter = vec3<f32>(0.0);
        // Guarded by grid_dims_flags.w bit 2 (FROXEL_FLAG_LOCAL_EMISSIVE) and bound @binding(7) uniform.
        let local_emissive_active = (fog.grid_dims_flags.w & FROXEL_FLAG_LOCAL_EMISSIVE) != 0u;
        if (local_emissive_active) {
            let emitter_count = min(local_emitters.counts_and_pad.x, 8u);
            for (var ei: u32 = 0u; ei < emitter_count; ei = ei + 1u) {
                let em = local_emitters.emitters[ei];
                local_emissive_scatter += eval_local_emissive_fog_scatter(
                    world_pos,
                    ray_dir,
                    em.pos_radius,
                    em.color_intensity,
                    em.role_and_shape.x,
                    fog.rayleigh_coeff_g.w,
                    sigma_s,
                );
            }
        }
        let in_scatter = max(direct_scatter + ambient_scatter + local_emissive_scatter, vec3<f32>(0.0));

        let step_trans = exp(-min(sigma_t * dz, 40.0));
        let slice_integ = select(
            in_scatter * dz,
            in_scatter * ((1.0 - step_trans) / max(sigma_t, 1.0e-5)),
            sigma_t > 1.0e-5,
        );

        accum_scatter = min(accum_scatter + transmittance * slice_integ, vec3<f32>(MAX_HALF_RADIANCE));
        transmittance = clamp(transmittance * step_trans, 0.0, 1.0);

        textureStore(
            froxel_volume,
            vec3<i32>(i32(gid.x), i32(gid.y), i32(z)),
            vec4<f32>(accum_scatter, transmittance),
        );
    }
}
