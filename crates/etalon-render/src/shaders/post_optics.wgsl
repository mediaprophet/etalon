// Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.
//
// Optical Post-Stack Fragment Shader (`post_optics.wgsl`).
// Order: MotionBlur -> DOF -> Bloom -> AutoExposure -> ColorGrade (32^3 LUT) -> CAS.
// Supports Standard-Z, Reverse-Z finite, Reverse-Z infinite, and pre-linearized depth in `flags_and_aov.w`.
// Uses <= 5/14 WebGL2 texture units, < 1 KiB UBO, integer `textureLoad` for depth/velocity.

const PI: f32 = 3.14159265359;
const GOLDEN_ANGLE: f32 = 2.39996322973;

const FLAG_DOF: u32 = 1u << 0u;
const FLAG_MOTION_BLUR: u32 = 1u << 1u;
const FLAG_BLOOM: u32 = 1u << 2u;
const FLAG_LUT_3D: u32 = 1u << 3u;
const FLAG_CAS: u32 = 1u << 4u;

const DEPTH_MODE_STANDARD_Z: u32 = 0u;
const DEPTH_MODE_REVERSE_Z_FINITE: u32 = 1u;
const DEPTH_MODE_REVERSE_Z_INFINITE: u32 = 2u;
const DEPTH_MODE_ALREADY_LINEAR: u32 = 3u;

struct PostOpticsUniform {
    dof_params: vec4<f32>,             // x: focus_m, y: f_stop, z: focal_len_m, w: sensor_h_m
    dof_limits_and_near_far: vec4<f32>,// x: max_coc_px, y: dof_strength, z: near_m, w: far_m
    motion_bloom_params: vec4<f32>,    // x: shutter_scale, y: max_blur_px, z: bloom_intensity, w: exposure_scale
    lut_cas_params: vec4<f32>,         // x: lut_strength, y: lut_dim, z: cas_sharpness [0,0.5], w: reserved
    viewport_inv: vec4<f32>,           // x: width, y: height, z: inv_w, w: inv_h
    flags_and_aov: vec4<u32>,          // x: flags, y: aov_mode (0=Beauty), z: aov_bypass_mask, w: depth_mode
};

@group(0) @binding(0) var<uniform> opt: PostOpticsUniform;
// Strictly 5/14 WebGL2 sampled texture units:
@group(0) @binding(1) var hdr_scene: texture_2d<f32>;
@group(0) @binding(2) var depth_tex: texture_2d<f32>; // integer textureLoad (supports non-filterable R32Float)
@group(0) @binding(3) var velocity_tex: texture_2d<f32>;
@group(0) @binding(4) var bloom_tex: texture_2d<f32>;
@group(0) @binding(5) var lut_3d: texture_3d<f32>;
@group(0) @binding(6) var linear_clamp_sampler: sampler;

struct VertexOutput {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vertex_main(@builtin(vertex_index) vid: u32) -> VertexOutput {
    let x = f32((vid << 1u) & 2u);
    let y = f32(vid & 2u);
    var out: VertexOutput;
    out.clip_pos = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    out.uv = vec2<f32>(x, y);
    return out;
}

fn load_linear_depth_m(uv: vec2<f32>) -> f32 {
    let dims = textureDimensions(depth_tex, 0);
    let max_i = max(vec2<i32>(dims) - vec2<i32>(1), vec2<i32>(0));
    let px = clamp(vec2<i32>(uv * vec2<f32>(dims)), vec2<i32>(0), max_i);
    let raw_z = textureLoad(depth_tex, px, 0).r;
    let near_m = max(opt.dof_limits_and_near_far.z, 0.01);
    let far_m = max(opt.dof_limits_and_near_far.w, near_m + 1.0);
    let depth_mode = opt.flags_and_aov.w;

    if (depth_mode == DEPTH_MODE_ALREADY_LINEAR) {
        if (!(raw_z >= 0.0 && raw_z <= 1.0e30)) {
            return far_m;
        }
        return clamp(raw_z, near_m, far_m);
    }
    if (depth_mode == DEPTH_MODE_REVERSE_Z_INFINITE) {
        if (raw_z <= 1.0e-6) {
            return far_m;
        }
        return clamp(near_m / clamp(raw_z, 1.0e-6, 1.0), near_m, far_m);
    }
    if (depth_mode == DEPTH_MODE_REVERSE_Z_FINITE) {
        let z = clamp(raw_z, 0.0, 1.0);
        let denom = max(near_m + z * (far_m - near_m), 1.0e-4);
        return clamp((near_m * far_m) / denom, near_m, far_m);
    }
    let z = clamp(raw_z, 1.0e-5, 1.0);
    let denom = max(far_m - z * (far_m - near_m), 1.0e-4);
    return clamp((near_m * far_m) / denom, near_m, far_m);
}

fn physical_coc_px(depth_m: f32) -> f32 {
    let focus_m = max(opt.dof_params.x, 0.05);
    let f_stop = max(opt.dof_params.y, 0.7);
    let f_len = max(opt.dof_params.z, 0.004);
    let sensor_h = max(opt.dof_params.w, 0.004);
    let vp_h = max(opt.viewport_inv.y, 1.0);
    let max_coc = max(opt.dof_limits_and_near_far.x, 0.0);
    let d = max(depth_m, 0.01);
    let focus_minus_f = max(focus_m - f_len, 1.0e-3);
    let coc_m = (f_len * f_len / (f_stop * focus_minus_f)) * abs(d - focus_m) / d;
    return clamp(coc_m * (vp_h / sensor_h), 0.0, max_coc);
}

fn gather_physical_dof(uv: vec2<f32>, center_rgb: vec3<f32>) -> vec3<f32> {
    let strength = clamp(opt.dof_limits_and_near_far.y, 0.0, 1.0);
    if ((opt.flags_and_aov.x & FLAG_DOF) == 0u || strength <= 1.0e-4) {
        return center_rgb;
    }
    let center_depth = load_linear_depth_m(uv);
    let center_coc = physical_coc_px(center_depth);
    if (center_coc <= 0.35) {
        return center_rgb;
    }
    let inv_vp = opt.viewport_inv.zw;
    var accum = center_rgb;
    var wsum = 1.0;
    for (var i: u32 = 0u; i < 8u; i = i + 1u) {
        let fi = f32(i) + 0.5;
        let r_frac = sqrt(fi / 8.0);
        let ang = fi * GOLDEN_ANGLE;
        let offset_uv = vec2<f32>(cos(ang), sin(ang)) * (r_frac * center_coc) * inv_vp;
        let suv = clamp(uv + offset_uv, vec2<f32>(0.0005), vec2<f32>(0.9995));
        let s_depth = load_linear_depth_m(suv);
        let s_coc = physical_coc_px(s_depth);
        // Prevent crisp foreground from bleeding onto defocused background.
        let bg_ok = select(smoothstep(0.25, 1.5, s_coc), 1.0, s_depth >= center_depth - 0.05);
        let w = clamp(bg_ok, 0.0, 1.0);
        let sample_raw = max(textureSampleLevel(hdr_scene, linear_clamp_sampler, suv, 0.0).rgb, vec3<f32>(0.0));
        let sample_rgb = gather_velocity_blur_tap(suv, sample_raw);
        accum += sample_rgb * w;
        wsum += w;
    }
    let blurred = accum / max(wsum, 1.0e-4);
    return mix(center_rgb, blurred, strength);
}

fn gather_velocity_blur_tap(uv: vec2<f32>, base_rgb: vec3<f32>) -> vec3<f32> {
    if ((opt.flags_and_aov.x & FLAG_MOTION_BLUR) == 0u || opt.motion_bloom_params.x <= 1.0e-4) {
        return base_rgb;
    }
    let vdims = textureDimensions(velocity_tex, 0);
    let vmax_i = max(vec2<i32>(vdims) - vec2<i32>(1), vec2<i32>(0));
    let vpx = clamp(vec2<i32>(uv * vec2<f32>(vdims)), vec2<i32>(0), vmax_i);
    let vel_raw = textureLoad(velocity_tex, vpx, 0).xy * opt.motion_bloom_params.x;
    let vel_px = vel_raw * opt.viewport_inv.xy;
    let speed_px = length(vel_px);
    if (speed_px <= 0.35) {
        return base_rgb;
    }
    let max_px = max(opt.motion_bloom_params.y, 1.0);
    let clamped_uv = vel_raw * min(1.0, max_px / max(speed_px, 1.0e-4));
    let suv_p = clamp(uv + clamped_uv * 0.33, vec2<f32>(0.0005), vec2<f32>(0.9995));
    let suv_n = clamp(uv - clamped_uv * 0.33, vec2<f32>(0.0005), vec2<f32>(0.9995));
    let p = max(textureSampleLevel(hdr_scene, linear_clamp_sampler, suv_p, 0.0).rgb, vec3<f32>(0.0));
    let n = max(textureSampleLevel(hdr_scene, linear_clamp_sampler, suv_n, 0.0).rgb, vec3<f32>(0.0));
    return (base_rgb + p + n) / 3.0;
}

fn gather_velocity_blur(uv: vec2<f32>, base_rgb: vec3<f32>) -> vec3<f32> {
    if ((opt.flags_and_aov.x & FLAG_MOTION_BLUR) == 0u || opt.motion_bloom_params.x <= 1.0e-4) {
        return base_rgb;
    }
    let vdims = textureDimensions(velocity_tex, 0);
    let vmax_i = max(vec2<i32>(vdims) - vec2<i32>(1), vec2<i32>(0));
    let vpx = clamp(vec2<i32>(uv * vec2<f32>(vdims)), vec2<i32>(0), vmax_i);
    let vel_raw = textureLoad(velocity_tex, vpx, 0).xy * opt.motion_bloom_params.x;
    let vel_px = vel_raw * opt.viewport_inv.xy;
    let speed_px = length(vel_px);
    if (speed_px <= 0.35) {
        return base_rgb;
    }
    let max_px = max(opt.motion_bloom_params.y, 1.0);
    let clamped_uv = vel_raw * min(1.0, max_px / max(speed_px, 1.0e-4));
    var accum = base_rgb;
    var count = 1.0;
    for (var s: i32 = -3; s <= 3; s = s + 1) {
        if (s == 0) {
            continue;
        }
        let t = f32(s) / 3.0;
        let suv = clamp(uv + clamped_uv * (0.5 * t), vec2<f32>(0.0005), vec2<f32>(0.9995));
        accum += max(textureSampleLevel(hdr_scene, linear_clamp_sampler, suv, 0.0).rgb, vec3<f32>(0.0));
        count += 1.0;
    }
    return accum / count;
}

fn apply_cas_5tap(uv: vec2<f32>, center_raw: vec3<f32>, exposure_scale: f32) -> vec3<f32> {
    let sharpness = clamp(opt.lut_cas_params.z, 0.0, 0.5);
    let c = apply_lut_3d(center_raw * exposure_scale);
    if ((opt.flags_and_aov.x & FLAG_CAS) == 0u || sharpness <= 1.0e-4) {
        return c;
    }
    let duv = opt.viewport_inv.zw;
    let n_raw = max(textureSampleLevel(hdr_scene, linear_clamp_sampler, clamp(uv + vec2<f32>(0.0, -duv.y), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).rgb, vec3<f32>(0.0));
    let s_raw = max(textureSampleLevel(hdr_scene, linear_clamp_sampler, clamp(uv + vec2<f32>(0.0, duv.y), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).rgb, vec3<f32>(0.0));
    let e_raw = max(textureSampleLevel(hdr_scene, linear_clamp_sampler, clamp(uv + vec2<f32>(duv.x, 0.0), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).rgb, vec3<f32>(0.0));
    let w_raw = max(textureSampleLevel(hdr_scene, linear_clamp_sampler, clamp(uv + vec2<f32>(-duv.x, 0.0), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).rgb, vec3<f32>(0.0));
    let n = apply_lut_3d(n_raw * exposure_scale);
    let s = apply_lut_3d(s_raw * exposure_scale);
    let e = apply_lut_3d(e_raw * exposure_scale);
    let w = apply_lut_3d(w_raw * exposure_scale);

    let mn = min(c, min(min(n, s), min(e, w)));
    let mx = max(c, max(max(n, s), max(e, w)));
    let mn_c = max(mn, vec3<f32>(0.0)) / (vec3<f32>(1.0) + max(mn, vec3<f32>(0.0)));
    let mx_c = max(mx, vec3<f32>(0.0)) / (vec3<f32>(1.0) + max(mx, vec3<f32>(0.0)));
    let amp = sqrt(clamp(min(mn_c, vec3<f32>(1.0) - mx_c) / max(mx_c, vec3<f32>(1.0e-4)), vec3<f32>(0.0), vec3<f32>(1.0)));
    let peak = -1.0 / mix(8.0, 5.0, sharpness * 2.0);
    let wt = amp * peak;
    let num = c + (n + s + e + w) * wt;
    let den = max(vec3<f32>(1.0) + 4.0 * wt, vec3<f32>(0.25));
    return clamp(num / den, mn, mx);
}

fn apply_lut_3d(rgb: vec3<f32>) -> vec3<f32> {
    let strength = clamp(opt.lut_cas_params.x, 0.0, 1.0);
    let dim = max(opt.lut_cas_params.y, 2.0);
    if ((opt.flags_and_aov.x & FLAG_LUT_3D) == 0u || strength <= 1.0e-4) {
        return rgb;
    }
    let shaped = max(rgb, vec3<f32>(0.0)) / (max(rgb, vec3<f32>(0.0)) + vec3<f32>(1.0));
    let scale = (dim - 1.0) / dim;
    let bias = 0.5 / dim;
    let uvw = clamp(shaped * scale + vec3<f32>(bias), vec3<f32>(bias), vec3<f32>(1.0 - bias));
    let graded_shaped = clamp(textureSampleLevel(lut_3d, linear_clamp_sampler, uvw, 0.0).rgb, vec3<f32>(0.0), vec3<f32>(0.9995));
    let graded_hdr = graded_shaped / max(vec3<f32>(1.0) - graded_shaped, vec3<f32>(5.0e-4));
    return mix(rgb, graded_hdr, strength);
}

@fragment
fn fragment_main(in_vs: VertexOutput) -> @location(0) vec4<f32> {
    let uv = clamp(in_vs.uv, vec2<f32>(0.0), vec2<f32>(1.0));
    let raw_hdr = textureSampleLevel(hdr_scene, linear_clamp_sampler, uv, 0.0);

    // Clean AOV bypass: when aov_mode != Beauty (0), pass through linear AOV untouched.
    if (opt.flags_and_aov.y != 0u) {
        return vec4<f32>(max(raw_hdr.rgb, vec3<f32>(0.0)), raw_hdr.a);
    }

    // Exact order: MotionBlur -> DOF -> Bloom -> AutoExposure -> ColorGrade (32^3 LUT) -> CAS.
    let base_hdr = max(raw_hdr.rgb, vec3<f32>(0.0));
    var color = gather_velocity_blur(uv, base_hdr);
    color = gather_physical_dof(uv, color);

    if ((opt.flags_and_aov.x & FLAG_BLOOM) != 0u && opt.motion_bloom_params.z > 0.0) {
        let bloom_rgb = max(textureSampleLevel(bloom_tex, linear_clamp_sampler, uv, 0.0).rgb, vec3<f32>(0.0));
        color += bloom_rgb * opt.motion_bloom_params.z;
    }

    let exposure_scale = max(opt.motion_bloom_params.w, 1.0e-5);
    color *= exposure_scale;
    color = apply_lut_3d(color);

    // Apply CAS last, attenuated on defocused bokeh or motion-blurred trails.
    if ((opt.flags_and_aov.x & FLAG_CAS) != 0u && opt.lut_cas_params.z > 1.0e-4) {
        var sharp_mask = 1.0;
        if ((opt.flags_and_aov.x & FLAG_DOF) != 0u && opt.dof_limits_and_near_far.y > 1.0e-4) {
            let coc = physical_coc_px(load_linear_depth_m(uv));
            sharp_mask *= 1.0 - smoothstep(0.35, 2.0, coc) * clamp(opt.dof_limits_and_near_far.y, 0.0, 1.0);
        }
        if ((opt.flags_and_aov.x & FLAG_MOTION_BLUR) != 0u && opt.motion_bloom_params.x > 1.0e-4) {
            let vdims = textureDimensions(velocity_tex, 0);
            let vmax_i = max(vec2<i32>(vdims) - vec2<i32>(1), vec2<i32>(0));
            let vpx = clamp(vec2<i32>(uv * vec2<f32>(vdims)), vec2<i32>(0), vmax_i);
            let speed_px = length(textureLoad(velocity_tex, vpx, 0).xy * opt.motion_bloom_params.x * opt.viewport_inv.xy);
            sharp_mask *= 1.0 - smoothstep(0.35, 2.5, speed_px);
        }
        let cas_graded = apply_cas_5tap(uv, base_hdr, exposure_scale);
        let cas_delta = cas_graded - apply_lut_3d(base_hdr * exposure_scale);
        let max_step = max(color, vec3<f32>(0.05)) * 0.5;
        color = max(color + clamp(cas_delta, -max_step, max_step) * clamp(sharp_mask, 0.0, 1.0), vec3<f32>(0.0));
    }

    return vec4<f32>(clamp(color, vec3<f32>(0.0), vec3<f32>(65000.0)), 1.0);
}
