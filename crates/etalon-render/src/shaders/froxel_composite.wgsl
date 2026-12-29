// Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.
//
// WP-SOTA-16 / R1-B: Fullscreen Froxel Volumetric Fog Composite with Reverse-Z awareness
// and 2x2 depth-aware joint bilateral upsampling to prevent silhouette halos.

const COMPOSITE_FLAG_REVERSE_Z: u32 = 1u;
const COMPOSITE_FLAG_BILATERAL_ENABLED: u32 = 2u;

struct FroxelFogUniform {
    inv_view_proj: mat4x4<f32>,
    camera_pos_near: vec4<f32>,
    far_height_params: vec4<f32>,
    sun_dir_radiance: vec4<f32>,
    rayleigh_coeff_g: vec4<f32>,
    mie_coeff_ext: vec4<f32>,
    ambient_sky_plume: vec4<f32>,
    wind_vel_time: vec4<f32>,
    wind_origin_inv: vec4<f32>,
    csm_splits_bias: vec4<f32>,
    grid_dims_flags: vec4<u32>,
};

struct FroxelCompositeParams {
    // x: depth_sigma_m, y: sky_depth_epsilon, z: relative_depth_sigma, w: weight_epsilon
    depth_params: vec4<f32>,
    // x: flags (bit 0 = REVERSE_Z, bit 1 = BILATERAL_ENABLED), y: filter_radius_px, z/w: reserved
    flags_and_filter: vec4<u32>,
};

@group(0) @binding(0) var<uniform> fog: FroxelFogUniform;
@group(0) @binding(1) var froxel_volume: texture_3d<f32>;
@group(0) @binding(2) var froxel_sampler: sampler;
@group(0) @binding(3) var scene_depth: texture_depth_2d;
// Retained for bind-group layout compatibility with volumetric_fog_composite.rs (@binding(4));
// depth is read strictly via textureLoad so WebGL2 ES 3.00 lowers cleanly.
@group(0) @binding(4) var depth_sampler: sampler;
@group(0) @binding(5) var<uniform> composite_params: FroxelCompositeParams;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_froxel_composite(@builtin(vertex_index) vid: u32) -> VsOut {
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
    var out: VsOut;
    out.clip_pos = vec4<f32>(pos[vid], 0.0, 1.0);
    out.uv = uv[vid];
    return out;
}

fn froxel_is_sky_depth(raw_depth: f32, is_reverse_z: bool, sky_eps: f32) -> bool {
    return select(raw_depth >= (1.0 - sky_eps), raw_depth <= sky_eps, is_reverse_z);
}

fn froxel_reconstruct_dist(uv: vec2<f32>, raw_depth: f32) -> f32 {
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let world_h = fog.inv_view_proj * vec4<f32>(ndc, raw_depth, 1.0);
    let inv_w = select(1.0, 1.0 / world_h.w, abs(world_h.w) > 1.0e-6);
    let world_pos = world_h.xyz * inv_w;
    return length(world_pos - fog.camera_pos_near.xyz);
}

fn froxel_slice_u(dist: f32) -> f32 {
    let near_m = max(fog.camera_pos_near.w, 0.05);
    let far_m = max(fog.far_height_params.x, near_m + 1.0);
    let slice_pow = clamp(fog.far_height_params.w, 1.0, 6.0);
    let norm_d = clamp((dist - near_m) / max(far_m - near_m, 1.0e-3), 0.0, 1.0);
    return select(0.0, pow(norm_d, 1.0 / slice_pow), norm_d > 1.0e-6);
}

@fragment
fn fs_froxel_composite(in_v: VsOut) -> @location(0) vec4<f32> {
    let uv = clamp(in_v.uv, vec2<f32>(0.0), vec2<f32>(1.0));
    let flags = composite_params.flags_and_filter.x;
    let is_reverse_z = (flags & COMPOSITE_FLAG_REVERSE_Z) != 0u;
    let bilateral_on = (flags & COMPOSITE_FLAG_BILATERAL_ENABLED) != 0u;
    let sky_eps = clamp(composite_params.depth_params.y, 1.0e-6, 0.01);

    let depth_dims = textureDimensions(scene_depth);
    let depth_max_i = max(vec2<i32>(depth_dims) - vec2<i32>(1), vec2<i32>(0));
    let depth_px = clamp(vec2<i32>(uv * vec2<f32>(depth_dims)), vec2<i32>(0), depth_max_i);
    let raw_depth = textureLoad(scene_depth, depth_px, 0);
    if (froxel_is_sky_depth(raw_depth, is_reverse_z, sky_eps)) {
        let sky_vol = textureSampleLevel(froxel_volume, froxel_sampler, vec3<f32>(uv, 1.0), 0.0);
        return vec4<f32>(max(sky_vol.rgb, vec3<f32>(0.0)), clamp(sky_vol.a, 0.0, 1.0));
    }

    let dist = froxel_reconstruct_dist(uv, raw_depth);
    let slice_u = froxel_slice_u(dist);

    var vol = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    if (!bilateral_on) {
        vol = textureSampleLevel(froxel_volume, froxel_sampler, vec3<f32>(uv, slice_u), 0.0);
    } else {
        let vol_dims = max(fog.grid_dims_flags.xy, vec2<u32>(1u));
        let vol_dims_f = vec2<f32>(vol_dims);
        let vol_max_i = max(vec2<i32>(vol_dims) - vec2<i32>(1), vec2<i32>(0));
        let fcoord = uv * vol_dims_f - vec2<f32>(0.5);
        let base_px = vec2<i32>(floor(fcoord));
        let frac = clamp(fcoord - floor(fcoord), vec2<f32>(0.0), vec2<f32>(1.0));
        let sigma = max(composite_params.depth_params.x, 1.0e-3)
            + dist * max(composite_params.depth_params.z, 0.0);
        let w_eps = max(composite_params.depth_params.w, 1.0e-6);

        var accum = vec4<f32>(0.0);
        var w_sum = 0.0;
        var best_diff = 1.0e30;
        var best_vol = vec4<f32>(0.0, 0.0, 0.0, 1.0);
        var any_valid = false;

        for (var oy = 0i; oy <= 1i; oy = oy + 1i) {
            let wy = select(1.0 - frac.y, frac.y, oy == 1i);
            for (var ox = 0i; ox <= 1i; ox = ox + 1i) {
                let wx = select(1.0 - frac.x, frac.x, ox == 1i);
                let tap_i = clamp(base_px + vec2<i32>(ox, oy), vec2<i32>(0), vol_max_i);
                let tap_uv = (vec2<f32>(tap_i) + vec2<f32>(0.5)) / vol_dims_f;
                let tap_dpx = clamp(vec2<i32>(tap_uv * vec2<f32>(depth_dims)), vec2<i32>(0), depth_max_i);
                let tap_raw = textureLoad(scene_depth, tap_dpx, 0);
                if (froxel_is_sky_depth(tap_raw, is_reverse_z, sky_eps)) {
                    continue;
                }
                let tap_dist = froxel_reconstruct_dist(tap_uv, tap_raw);
                let tap_vol = textureSampleLevel(
                    froxel_volume,
                    froxel_sampler,
                    vec3<f32>(tap_uv, slice_u),
                    0.0,
                );
                let dz = abs(tap_dist - dist);
                if (!any_valid || dz < best_diff) {
                    best_diff = dz;
                    best_vol = tap_vol;
                    any_valid = true;
                }
                let rel_dz = dz / max(sigma, 1.0e-3);
                let w = max(wx * wy, 1.0e-4) * exp(-0.5 * rel_dz * rel_dz);
                accum += tap_vol * w;
                w_sum += w;
            }
        }

        if (w_sum > w_eps) {
            vol = accum / w_sum;
        } else if (any_valid) {
            vol = best_vol;
        } else {
            vol = textureSampleLevel(froxel_volume, froxel_sampler, vec3<f32>(uv, slice_u), 0.0);
        }
    }

    let scatter = max(vol.rgb, vec3<f32>(0.0));
    let transmittance = clamp(vol.a, 0.0, 1.0);
    return vec4<f32>(scatter, transmittance);
}
