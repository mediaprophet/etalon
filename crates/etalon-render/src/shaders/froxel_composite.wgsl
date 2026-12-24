// Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.
//
// WP-SOTA-16: Fullscreen Froxel Volumetric Fog & Sky-Synced Aerial Perspective Composite.
// Samples the integrated 3D Rgba16Float froxel scattering/transmittance volume at the
// reconstructed world distance of each opaque/water fragment and blends onto the HDR scene
// via hardware `One * src.rgb + SrcAlpha * dst.rgb` (`accum_scatter + scene * transmittance`).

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

@group(0) @binding(0) var<uniform> fog: FroxelFogUniform;
@group(0) @binding(1) var froxel_volume: texture_3d<f32>;
@group(0) @binding(2) var froxel_sampler: sampler;
@group(0) @binding(3) var scene_depth: texture_depth_2d;
@group(0) @binding(4) var depth_sampler: sampler;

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

@fragment
fn fs_froxel_composite(in_v: VsOut) -> @location(0) vec4<f32> {
    let uv = clamp(in_v.uv, vec2<f32>(0.0), vec2<f32>(1.0));
    let depth_dims = textureDimensions(scene_depth);
    let depth_max_i = max(vec2<i32>(depth_dims) - vec2<i32>(1), vec2<i32>(0));
    let depth_px = clamp(vec2<i32>(uv * vec2<f32>(depth_dims)), vec2<i32>(0), depth_max_i);
    let raw_depth = textureLoad(scene_depth, depth_px, 0);
    if (raw_depth >= 0.99999) {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let world_h = fog.inv_view_proj * vec4<f32>(ndc, raw_depth, 1.0);
    let inv_w = select(1.0, 1.0 / world_h.w, abs(world_h.w) > 1.0e-6);
    let world_pos = world_h.xyz * inv_w;
    let dist = length(world_pos - fog.camera_pos_near.xyz);

    let near_m = max(fog.camera_pos_near.w, 0.05);
    let far_m = max(fog.far_height_params.x, near_m + 1.0);
    let slice_pow = clamp(fog.far_height_params.w, 1.0, 6.0);
    let norm_d = clamp((dist - near_m) / max(far_m - near_m, 1.0e-3), 0.0, 1.0);
    let slice_u = select(0.0, pow(norm_d, 1.0 / slice_pow), norm_d > 1.0e-6);

    let vol = textureSampleLevel(froxel_volume, froxel_sampler, vec3<f32>(uv, slice_u), 0.0);
    let scatter = max(vol.rgb, vec3<f32>(0.0));
    let transmittance = clamp(vol.a, 0.0, 1.0);
    return vec4<f32>(scatter, transmittance);
}
