// Copyright (c) 2026 Timothy Charles Holborn. Licensed under CC BY-NC-ND 4.0
// Oblique-near-plane planar reflection sampling library and fragment pass.
// Supports wave-normal perturbation, grazing Fresnel Schlick ramp, depth-aware fade,
// and half-texel safe edge clamping to prevent mirror border bleeding.

const PLANAR_FLAG_REVERSE_Z: u32 = 1u;
const PLANAR_FLAG_INFINITE_FAR: u32 = 2u;
const PLANAR_FLAG_USE_DEPTH_FADE: u32 = 4u;
const PLANAR_FLAG_ENABLED: u32 = 8u;
const PLANAR_FLAG_NORMALS_UNORM: u32 = 16u;

struct PlanarReflectionUniform {
    mirror_view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    // xyz: unit plane normal, w: plane offset d (n.p + d = 0)
    plane_normal_d: vec4<f32>,
    // xyz: camera world pos (m), w: surface roughness [0, 1]
    camera_pos_rough: vec4<f32>,
    // x: wave normal perturb scale, y: fresnel_f0, z: edge fade width (uv), w: depth fade distance (m)
    distort_fresnel: vec4<f32>,
    // x: near_m, y: far_m, z: mirror_near_m, w: reflection strength [0, 1]
    depth_params: vec4<f32>,
    // x: width, y: height, z: flags, w: reserved
    viewport_flags: vec4<u32>,
};

@group(0) @binding(0) var<uniform> planar_params: PlanarReflectionUniform;
@group(0) @binding(1) var reflection_color_tex: texture_2d<f32>;
@group(0) @binding(2) var reflection_depth_tex: texture_depth_2d;
@group(0) @binding(3) var scene_depth_tex: texture_depth_2d;
@group(0) @binding(4) var scene_normal_tex: texture_2d<f32>;
@group(0) @binding(5) var reflection_sampler: sampler;

struct PlanarVsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_planar_reflection(@builtin(vertex_index) vid: u32) -> PlanarVsOut {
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
    var out: PlanarVsOut;
    out.clip_pos = vec4<f32>(pos[vid], 0.0, 1.0);
    out.uv = uv[vid];
    return out;
}

fn planar_sanitize_f32(x: f32, fallback: f32) -> f32 {
    let finite = (x == x) && (abs(x) < 1.0e20);
    return select(fallback, x, finite);
}

fn planar_sanitize_v3(v: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        planar_sanitize_f32(v.x, fallback.x),
        planar_sanitize_f32(v.y, fallback.y),
        planar_sanitize_f32(v.z, fallback.z),
    );
}

fn planar_safe_normalize(v: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let sv = planar_sanitize_v3(v, fallback);
    let len2 = dot(sv, sv);
    let ok = (len2 > 1.0e-12) && (len2 < 1.0e20);
    return select(fallback, sv * inverseSqrt(max(len2, 1.0e-12)), ok);
}

fn planar_linearize_depth(raw_z: f32, near_m: f32, far_m: f32, rev_z: bool, inf_far: bool) -> f32 {
    let z = clamp(planar_sanitize_f32(raw_z, select(1.0, 0.0, rev_z)), 0.0, 1.0);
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

fn planar_fresnel_schlick(cos_theta: f32, f0_in: f32) -> f32 {
    let ct = clamp(planar_sanitize_f32(cos_theta, 0.0), 0.0, 1.0);
    let f0 = clamp(planar_sanitize_f32(f0_in, 0.02), 0.0, 1.0);
    let om = max(1.0 - ct, 1.0e-6);
    return clamp(f0 + (1.0 - f0) * pow(om, 5.0), 0.0, 1.0);
}

fn planar_fresnel_schlick_roughness(cos_theta: f32, f0_in: f32, roughness_in: f32) -> f32 {
    let ct = clamp(planar_sanitize_f32(cos_theta, 0.0), 0.0, 1.0);
    let f0 = clamp(planar_sanitize_f32(f0_in, 0.02), 0.0, 1.0);
    let rough = clamp(planar_sanitize_f32(roughness_in, 0.05), 0.0, 1.0);
    let f_max = max(1.0 - rough, f0);
    let om = max(1.0 - ct, 1.0e-6);
    return clamp(f0 + (f_max - f0) * pow(om, 5.0), 0.0, 1.0);
}

fn planar_edge_mask(uv: vec2<f32>, fade_width_in: f32) -> f32 {
    let fw = clamp(planar_sanitize_f32(fade_width_in, 0.06), 1.0e-4, 0.45);
    let d_edge = min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y));
    return smoothstep(0.0, fw, d_edge);
}

fn planar_safe_uv_clamp(uv: vec2<f32>, dims: vec2<u32>) -> vec2<f32> {
    let fdims = max(vec2<f32>(dims), vec2<f32>(1.0));
    let half_tex = vec2<f32>(0.5) / fdims;
    return clamp(uv, half_tex, vec2<f32>(1.0) - half_tex);
}

fn planar_tangent_perturbation(wave_normal: vec3<f32>, plane_normal: vec3<f32>) -> vec2<f32> {
    let wn = planar_safe_normalize(wave_normal, plane_normal);
    let pn = planar_safe_normalize(plane_normal, vec3<f32>(0.0, 1.0, 0.0));
    let ref_axis = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(pn.x) > 0.9);
    let tangent = planar_safe_normalize(cross(ref_axis, pn), vec3<f32>(0.0, 0.0, 1.0));
    let bitangent = planar_safe_normalize(cross(pn, tangent), vec3<f32>(1.0, 0.0, 0.0));
    let delta = wn - pn * dot(wn, pn);
    return vec2<f32>(dot(delta, tangent), dot(delta, bitangent));
}

fn planar_reconstruct_world(uv: vec2<f32>, raw_z: f32) -> vec3<f32> {
    let ndc = vec3<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, clamp(raw_z, 0.0, 1.0));
    let h = planar_params.inv_view_proj * vec4<f32>(ndc, 1.0);
    let inv_w = select(1.0, 1.0 / h.w, abs(h.w) > 1.0e-6);
    return planar_sanitize_v3(h.xyz * inv_w, vec3<f32>(0.0));
}

// Evaluates oblique-near-plane planar reflection: rgb = premultiplied color, a = blend weight.
fn planar_sample_reflection(
    world_pos: vec3<f32>,
    wave_normal: vec3<f32>,
    view_dir: vec3<f32>,
    scene_lin_depth_m: f32,
) -> vec4<f32> {
    let flags = planar_params.viewport_flags.z;
    if ((flags & PLANAR_FLAG_ENABLED) == 0u) {
        return vec4<f32>(0.0);
    }
    let use_depth_fade = (flags & PLANAR_FLAG_USE_DEPTH_FADE) != 0u;

    let pn = planar_safe_normalize(planar_params.plane_normal_d.xyz, vec3<f32>(0.0, 1.0, 0.0));
    let plane_d = planar_sanitize_f32(planar_params.plane_normal_d.w, 0.0);
    let dist_to_plane = dot(pn, world_pos) + plane_d;
    if (dist_to_plane < -0.5) {
        return vec4<f32>(0.0);
    }

    let clip = planar_params.mirror_view_proj * vec4<f32>(world_pos, 1.0);
    if (clip.w <= 1.0e-5) {
        return vec4<f32>(0.0);
    }
    let ndc = clip.xy / clip.w;
    let base_uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if (base_uv.x < 0.0 || base_uv.x > 1.0 || base_uv.y < 0.0 || base_uv.y > 1.0) {
        return vec4<f32>(0.0);
    }

    let perturb_scale = max(planar_sanitize_f32(planar_params.distort_fresnel.x, 0.02), 0.0);
    let f0 = clamp(planar_sanitize_f32(planar_params.distort_fresnel.y, 0.02), 0.0, 1.0);
    let edge_fade = clamp(planar_sanitize_f32(planar_params.distort_fresnel.z, 0.06), 1.0e-4, 0.45);
    let depth_fade_m = max(planar_sanitize_f32(planar_params.distort_fresnel.w, 8.0), 1.0e-3);
    let rough = clamp(planar_sanitize_f32(planar_params.camera_pos_rough.w, 0.05), 0.0, 1.0);
    let strength = clamp(planar_sanitize_f32(planar_params.depth_params.w, 1.0), 0.0, 1.0);

    let pre_edge = planar_edge_mask(base_uv, edge_fade);
    let delta_uv = planar_tangent_perturbation(wave_normal, pn) * (perturb_scale * pre_edge);
    let refl_dims = textureDimensions(reflection_color_tex, 0);
    let safe_uv = planar_safe_uv_clamp(base_uv + delta_uv, refl_dims);
    let edge_mask = planar_edge_mask(safe_uv, edge_fade);
    if (edge_mask <= 1.0e-5) {
        return vec4<f32>(0.0);
    }

    let lod = clamp(rough * 4.0, 0.0, 4.0);
    let raw_color = textureSampleLevel(reflection_color_tex, reflection_sampler, safe_uv, lod).rgb;
    let color = max(planar_sanitize_v3(raw_color, vec3<f32>(0.0)), vec3<f32>(0.0));

    var depth_mask = 1.0;
    if (use_depth_fade) {
        // Oblique hardware depth in reflection_depth_tex uses a tilted near plane
        // and cannot be linearized via standard perspective planar_linearize_depth.
        // Exact linear reflection depth comparison requires inv_mirror_view_proj;
        // reflection_depth_tex stays bound at binding(2) to preserve the ABI.
        // Fade solely by perpendicular distance to the mirror plane.
        depth_mask = 1.0 - smoothstep(0.0, depth_fade_m, abs(dist_to_plane));
    }

    let n_dot_v = max(dot(planar_safe_normalize(wave_normal, pn), view_dir), 0.0);
    let fresnel = planar_fresnel_schlick_roughness(n_dot_v, f0, rough);
    let weight = clamp(fresnel * edge_mask * depth_mask * strength, 0.0, 1.0);
    return vec4<f32>(min(color, vec3<f32>(65000.0)) * weight, weight);
}

@fragment
fn fs_planar_reflection(in_v: PlanarVsOut) -> @location(0) vec4<f32> {
    let uv = clamp(in_v.uv, vec2<f32>(0.0), vec2<f32>(1.0));
    let flags = planar_params.viewport_flags.z;
    let rev_z = (flags & PLANAR_FLAG_REVERSE_Z) != 0u;
    let inf_far = (flags & PLANAR_FLAG_INFINITE_FAR) != 0u;
    let normals_unorm = (flags & PLANAR_FLAG_NORMALS_UNORM) != 0u;

    let sd_dims = textureDimensions(scene_depth_tex);
    let sd_max = max(vec2<i32>(sd_dims) - vec2<i32>(1), vec2<i32>(0));
    let sd_px = clamp(vec2<i32>(uv * vec2<f32>(sd_dims)), vec2<i32>(0), sd_max);
    let raw_z = textureLoad(scene_depth_tex, sd_px, 0);
    let is_sky = select(raw_z >= 0.99999, raw_z <= 1.0e-5, rev_z);
    if (is_sky) {
        return vec4<f32>(0.0);
    }

    let near_m = max(planar_sanitize_f32(planar_params.depth_params.x, 0.1), 1.0e-4);
    let far_m = max(planar_sanitize_f32(planar_params.depth_params.y, 10000.0), near_m + 1.0e-3);
    let scene_lin_m = planar_linearize_depth(raw_z, near_m, far_m, rev_z, inf_far);

    let sn_dims = textureDimensions(scene_normal_tex, 0);
    let sn_max = max(vec2<i32>(sn_dims) - vec2<i32>(1), vec2<i32>(0));
    let sn_px = clamp(vec2<i32>(uv * vec2<f32>(sn_dims)), vec2<i32>(0), sn_max);
    let n_sample = textureLoad(scene_normal_tex, sn_px, 0).xyz;
    let n_raw = select(n_sample, n_sample * 2.0 - vec3<f32>(1.0), normals_unorm);
    let pn = planar_safe_normalize(planar_params.plane_normal_d.xyz, vec3<f32>(0.0, 1.0, 0.0));
    let wave_n = planar_safe_normalize(n_raw, pn);

    let world_pos = planar_reconstruct_world(uv, raw_z);
    let cam_pos = planar_sanitize_v3(planar_params.camera_pos_rough.xyz, vec3<f32>(0.0));
    let view_dir = planar_safe_normalize(cam_pos - world_pos, vec3<f32>(0.0, 1.0, 0.0));

    return planar_sample_reflection(world_pos, wave_n, view_dir, scene_lin_m);
}
