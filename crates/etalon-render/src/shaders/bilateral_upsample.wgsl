// Copyright (c) 2026 Timothy Charles Holborn. Licensed under CC BY-NC-ND 4.0
// Reverse-Z-safe joint bilateral depth/normal upsampler for Half and Quarter resolution targets.
// Normal inputs default to signed [-1, 1]; set UPSAMPLE_FLAG_NORMALS_UNORM for [0, 1] Rgba8Unorm.

const UPSAMPLE_FLAG_REVERSE_Z: u32 = 1u;
const UPSAMPLE_FLAG_USE_NORMALS: u32 = 2u;
const UPSAMPLE_FLAG_DEPTH_IS_LINEAR: u32 = 4u;
const UPSAMPLE_FLAG_SKY_PASSTHROUGH: u32 = 8u;
const UPSAMPLE_FLAG_INFINITE_FAR: u32 = 16u;
const UPSAMPLE_FLAG_NORMALS_UNORM: u32 = 32u;

struct BilateralUpsampleUniform {
    // x: near_m, y: far_m, z: depth_sigma_m, w: relative_depth_sigma
    depth_params: vec4<f32>,
    // x: normal_power, y: sky_depth_epsilon, z: weight_epsilon, w: normal_is_oct_encoded (>0.5)
    edge_params: vec4<f32>,
    // Fallback RGBA returned on sky pixels when UPSAMPLE_FLAG_SKY_PASSTHROUGH is set.
    sky_fallback: vec4<f32>,
    // x: flags, y: scale_factor (2 = half, 4 = quarter), z/w: reserved
    flags_and_scale: vec4<u32>,
};

@group(0) @binding(0) var<uniform> params: BilateralUpsampleUniform;
@group(0) @binding(1) var low_res_source: texture_2d<f32>;
@group(0) @binding(2) var low_res_depth: texture_2d<f32>;
@group(0) @binding(3) var full_res_depth: texture_depth_2d;
@group(0) @binding(4) var low_res_normals: texture_2d<f32>;
@group(0) @binding(5) var full_res_normals: texture_2d<f32>;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_bilateral_upsample(@builtin(vertex_index) vid: u32) -> VsOut {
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

fn bilateral_is_sky(raw_depth: f32, is_reverse_z: bool, sky_eps: f32) -> bool {
    return select(raw_depth >= (1.0 - sky_eps), raw_depth <= sky_eps, is_reverse_z);
}

fn bilateral_linearize_depth(
    raw_depth: f32,
    near_m: f32,
    far_m: f32,
    is_reverse_z: bool,
    infinite_far: bool,
    depth_is_linear: bool
) -> f32 {
    if (depth_is_linear) {
        return max(raw_depth, near_m);
    }
    let z = clamp(raw_depth, 0.0, 1.0);
    if (is_reverse_z) {
        if (infinite_far) {
            return near_m / max(z, 1.0e-6);
        }
        return (near_m * far_m) / max(near_m + z * (far_m - near_m), 1.0e-6);
    }
    return (near_m * far_m) / max(far_m - z * (far_m - near_m), 1.0e-6);
}

fn bilateral_oct_decode(e: vec2<f32>) -> vec3<f32> {
    var v = vec3<f32>(e.x, e.y, 1.0 - abs(e.x) - abs(e.y));
    if (v.z < 0.0) {
        let sx = select(-1.0, 1.0, v.x >= 0.0);
        let sy = select(-1.0, 1.0, v.y >= 0.0);
        v.x = (1.0 - abs(e.y)) * sx;
        v.y = (1.0 - abs(e.x)) * sy;
    }
    let len2 = dot(v, v);
    return select(vec3<f32>(0.0, 0.0, 1.0), v * inverseSqrt(max(len2, 1.0e-12)), len2 > 1.0e-12);
}

fn bilateral_decode_normal(sample4: vec4<f32>, oct_encoded: bool, normals_unorm: bool) -> vec3<f32> {
    if (oct_encoded) {
        let e = select(sample4.xy, sample4.xy * 2.0 - vec2<f32>(1.0), normals_unorm);
        return bilateral_oct_decode(e);
    }
    let n = select(sample4.xyz, sample4.xyz * 2.0 - vec3<f32>(1.0), normals_unorm);
    let len2 = dot(n, n);
    return select(vec3<f32>(0.0, 0.0, 1.0), n * inverseSqrt(max(len2, 1.0e-12)), len2 > 1.0e-12);
}

@fragment
fn fs_bilateral_upsample(in_v: VsOut) -> @location(0) vec4<f32> {
    let flags = params.flags_and_scale.x;
    let is_reverse_z = (flags & UPSAMPLE_FLAG_REVERSE_Z) != 0u;
    let use_normals = (flags & UPSAMPLE_FLAG_USE_NORMALS) != 0u;
    let depth_is_linear = (flags & UPSAMPLE_FLAG_DEPTH_IS_LINEAR) != 0u;
    let sky_passthrough = (flags & UPSAMPLE_FLAG_SKY_PASSTHROUGH) != 0u;
    let infinite_far = (flags & UPSAMPLE_FLAG_INFINITE_FAR) != 0u;
    let normals_unorm = (flags & UPSAMPLE_FLAG_NORMALS_UNORM) != 0u;

    let near_m = max(params.depth_params.x, 1.0e-4);
    let far_m = max(params.depth_params.y, near_m + 1.0e-3);
    let sky_eps = clamp(params.edge_params.y, 1.0e-6, 0.01);
    let weight_eps = max(params.edge_params.z, 1.0e-6);
    let normal_power = clamp(params.edge_params.x, 0.5, 64.0);
    let oct_encoded = params.edge_params.w > 0.5;

    let uv = clamp(in_v.uv, vec2<f32>(0.0), vec2<f32>(1.0));
    let full_dims = textureDimensions(full_res_depth);
    let low_dims = textureDimensions(low_res_source);
    let full_max_i = max(vec2<i32>(full_dims) - vec2<i32>(1), vec2<i32>(0));
    let low_max_i = max(vec2<i32>(low_dims) - vec2<i32>(1), vec2<i32>(0));
    let full_px = clamp(vec2<i32>(uv * vec2<f32>(full_dims)), vec2<i32>(0), full_max_i);

    let full_raw_z = textureLoad(full_res_depth, full_px, 0);
    let center_is_sky = !depth_is_linear && bilateral_is_sky(full_raw_z, is_reverse_z, sky_eps);
    if (sky_passthrough && center_is_sky) {
        return params.sky_fallback;
    }

    let center_lin_z = bilateral_linearize_depth(
        full_raw_z, near_m, far_m, is_reverse_z, infinite_far, depth_is_linear
    );
    let depth_sigma = max(params.depth_params.z, 1.0e-4)
        + center_lin_z * max(params.depth_params.w, 0.0);

    var center_n = vec3<f32>(0.0, 0.0, 1.0);
    if (use_normals) {
        let fn_dims = textureDimensions(full_res_normals, 0);
        let fn_max_i = max(vec2<i32>(fn_dims) - vec2<i32>(1), vec2<i32>(0));
        let fn_px = clamp(vec2<i32>(uv * vec2<f32>(fn_dims)), vec2<i32>(0), fn_max_i);
        center_n = bilateral_decode_normal(textureLoad(full_res_normals, fn_px, 0), oct_encoded, normals_unorm);
    }

    let low_coord_f = uv * vec2<f32>(low_dims) - vec2<f32>(0.5);
    let base_px = vec2<i32>(floor(low_coord_f));
    let frac = clamp(low_coord_f - floor(low_coord_f), vec2<f32>(0.0), vec2<f32>(1.0));

    let ld_dims = textureDimensions(low_res_depth, 0);
    let ld_max_i = max(vec2<i32>(ld_dims) - vec2<i32>(1), vec2<i32>(0));
    let ln_dims = textureDimensions(low_res_normals, 0);
    let ln_max_i = max(vec2<i32>(ln_dims) - vec2<i32>(1), vec2<i32>(0));

    var accum = vec4<f32>(0.0);
    var w_sum = 0.0;
    var best_diff = 1.0e30;
    var best_sample = vec4<f32>(0.0);
    var any_valid = false;

    for (var oy: i32 = 0; oy <= 1; oy = oy + 1) {
        let wy = select(1.0 - frac.y, frac.y, oy == 1);
        for (var ox: i32 = 0; ox <= 1; ox = ox + 1) {
            let wx = select(1.0 - frac.x, frac.x, ox == 1);
            let tap_px = clamp(base_px + vec2<i32>(ox, oy), vec2<i32>(0), low_max_i);
            let tap_uv = (vec2<f32>(tap_px) + vec2<f32>(0.5)) / max(vec2<f32>(low_dims), vec2<f32>(1.0));
            let tap_src = textureLoad(low_res_source, tap_px, 0);

            let ld_px = clamp(vec2<i32>(tap_uv * vec2<f32>(ld_dims)), vec2<i32>(0), ld_max_i);
            let tap_raw_z = textureLoad(low_res_depth, ld_px, 0).x;
            let tap_is_sky = !depth_is_linear && bilateral_is_sky(tap_raw_z, is_reverse_z, sky_eps);

            if (tap_is_sky != center_is_sky) {
                continue;
            }

            let tap_lin_z = bilateral_linearize_depth(
                tap_raw_z, near_m, far_m, is_reverse_z, infinite_far, depth_is_linear
            );
            let dz = abs(tap_lin_z - center_lin_z);
            if (!any_valid || dz < best_diff) {
                best_diff = dz;
                best_sample = tap_src;
                any_valid = true;
            }

            let rel_dz = dz / max(depth_sigma, 1.0e-4);
            var w = max(wx * wy, 1.0e-4) * exp(-0.5 * rel_dz * rel_dz);

            if (use_normals && !center_is_sky) {
                let ln_px = clamp(vec2<i32>(tap_uv * vec2<f32>(ln_dims)), vec2<i32>(0), ln_max_i);
                let tap_n = bilateral_decode_normal(textureLoad(low_res_normals, ln_px, 0), oct_encoded, normals_unorm);
                let ndot = max(dot(center_n, tap_n), 0.0);
                w *= select(0.0, pow(max(ndot, 1.0e-5), normal_power), ndot > 0.0);
            }

            accum += tap_src * w;
            w_sum += w;
        }
    }

    if (w_sum > weight_eps) {
        return accum / w_sum;
    }
    if (any_valid) {
        return best_sample;
    }
    let fallback_px = clamp(vec2<i32>(uv * vec2<f32>(low_dims)), vec2<i32>(0), low_max_i);
    return textureLoad(low_res_source, fallback_px, 0);
}
