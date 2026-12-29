// Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.
// Reactive mask producer for temporal accumulation.
// Legacy entry point `temporal_reactive_fs` preserves @group(0) @binding(0) ABI (R8Unorm).
// Per-pixel entry point `temporal_reactive_per_pixel_fs` outputs Rgba8Unorm:
//   .r = clamped reactivity [0, 1]
//   .g = diegetic-isolation flag (1.0 for diegetic 3D UI quads)
//   .b = disocclusion confidence [0, 1]
//   .a = 1.0

const CLASS_WATER: u32 = 1u << 0u;
const CLASS_ALPHA_CUTOUT_FOLIAGE: u32 = 1u << 1u;
const CLASS_ANIMATED_EMISSIVE: u32 = 1u << 2u;
const CLASS_DECAL: u32 = 1u << 3u;
const CLASS_PARTICLE: u32 = 1u << 4u;
const CLASS_DIEGETIC_QUAD: u32 = 1u << 5u;

struct ReactiveParams {
    weights: vec4<f32>, // x: alpha_edge, y: water, z: particle, w: base
};

struct ReactiveExtParams {
    class_weights_a: vec4<f32>, // x: water, y: foliage_cutout, z: animated_emissive, w: decal
    class_weights_b: vec4<f32>, // x: particle, y: diegetic_quad, z: luma_delta_scale, w: vel_boost_scale
    thresholds: vec4<f32>,      // x: vel_grad_px_thresh, y: luma_rel_thresh, z: width, w: height
    flags: vec4<u32>,           // x: has_prev_hdr (0|1), yzw: reserved
};

@group(0) @binding(0) var<uniform> params: ReactiveParams;

@group(1) @binding(0) var surface_class_mask: texture_2d<u32>;
@group(1) @binding(1) var motion_vectors_tex: texture_2d<f32>;
@group(1) @binding(2) var current_hdr_tex: texture_2d<f32>;
@group(1) @binding(3) var previous_hdr_tex: texture_2d<f32>;
@group(1) @binding(4) var<uniform> ext: ReactiveExtParams;

fn fullscreen_position(vertex_index: u32) -> vec4<f32> {
    let positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0)
    );
    return vec4<f32>(positions[vertex_index], 0.0, 1.0);
}

fn is_finite_f32(v: f32) -> bool {
    return v == v && abs(v) < 3.402823e+37;
}

fn rec709_luma(rgb: vec3<f32>) -> f32 {
    let safe = max(rgb, vec3<f32>(0.0));
    return dot(safe, vec3<f32>(0.2126, 0.7152, 0.0722));
}

fn clamp_px(px: vec2<i32>, dims: vec2<i32>) -> vec2<i32> {
    return clamp(px, vec2<i32>(0), max(dims - vec2<i32>(1), vec2<i32>(0)));
}

@vertex
fn temporal_reactive_vs(@builtin(vertex_index) vertex_index: u32) -> @builtin(position) vec4<f32> {
    return fullscreen_position(vertex_index);
}

@fragment
fn temporal_reactive_fs(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    _ = position.xy;
    let combined = max(
        clamp(params.weights.w, 0.0, 1.0),
        max(
            clamp(params.weights.x, 0.0, 1.0),
            max(clamp(params.weights.y, 0.0, 1.0), clamp(params.weights.z, 0.0, 1.0)),
        ),
    );
    return vec4<f32>(clamp(combined, 0.0, 1.0), 0.0, 0.0, 1.0);
}

@fragment
fn temporal_reactive_per_pixel_fs(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(textureDimensions(surface_class_mask, 0));
    let dims_f = max(vec2<f32>(dims), vec2<f32>(1.0));
    let inv_dims = vec2<f32>(1.0) / dims_f;
    let px = clamp_px(vec2<i32>(floor(position.xy)), dims);

    // 1. Surface-class mask reactivity and diegetic isolation flag.
    let cls = textureLoad(surface_class_mask, px, 0).r;
    var reactivity = clamp(params.weights.w, 0.0, 1.0);
    if ((cls & CLASS_WATER) != 0u) {
        reactivity = max(reactivity, clamp(ext.class_weights_a.x, 0.0, 1.0));
    }
    if ((cls & CLASS_ALPHA_CUTOUT_FOLIAGE) != 0u) {
        reactivity = max(reactivity, clamp(ext.class_weights_a.y, 0.0, 1.0));
    }
    if ((cls & CLASS_ANIMATED_EMISSIVE) != 0u) {
        reactivity = max(reactivity, clamp(ext.class_weights_a.z, 0.0, 1.0));
    }
    if ((cls & CLASS_DECAL) != 0u) {
        reactivity = max(reactivity, clamp(ext.class_weights_a.w, 0.0, 1.0));
    }
    if ((cls & CLASS_PARTICLE) != 0u) {
        reactivity = max(reactivity, clamp(ext.class_weights_b.x, 0.0, 1.0));
    }
    let is_diegetic = (cls & CLASS_DIEGETIC_QUAD) != 0u;
    let diegetic_flag = select(0.0, 1.0, is_diegetic);
    if (is_diegetic) {
        reactivity = max(reactivity, clamp(ext.class_weights_b.y, 0.0, 1.0));
    }

    // 2. Motion-vector magnitude and 3x3 velocity-gradient disocclusion boost.
    let mv_dims = vec2<i32>(textureDimensions(motion_vectors_tex, 0));
    let mv_px = clamp_px(px, mv_dims);
    let mv_center = textureLoad(motion_vectors_tex, mv_px, 0).xy;
    var disocclusion = 0.0;
    var safe_mv = vec2<f32>(0.0);
    if (is_finite_f32(mv_center.x) && is_finite_f32(mv_center.y)) {
        safe_mv = mv_center;
        let center_px_vel = mv_center * dims_f;
        let speed_px = length(center_px_vel);
        var max_grad_px = 0.0;
        for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
            for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
                if (dx == 0 && dy == 0) {
                    continue;
                }
                let spx = clamp_px(mv_px + vec2<i32>(dx, dy), mv_dims);
                let nmv = textureLoad(motion_vectors_tex, spx, 0).xy;
                if (is_finite_f32(nmv.x) && is_finite_f32(nmv.y)) {
                    max_grad_px = max(max_grad_px, length((nmv - mv_center) * dims_f));
                }
            }
        }
        let grad_thresh = max(ext.thresholds.x, 0.25);
        let grad_term = clamp((max_grad_px - grad_thresh) / (grad_thresh * 3.0), 0.0, 1.0);
        let speed_term = clamp(speed_px / (grad_thresh * 8.0), 0.0, 1.0);
        disocclusion = clamp(max(grad_term, speed_term * 0.6), 0.0, 1.0);
        reactivity = max(reactivity, clamp(disocclusion * max(ext.class_weights_b.w, 0.0), 0.0, 1.0));
    } else {
        disocclusion = 1.0;
        reactivity = 1.0;
    }

    // 3. Local luminance temporal delta rejection.
    if (ext.flags.x != 0u) {
        let hdr_dims = vec2<i32>(textureDimensions(current_hdr_tex, 0));
        let prev_dims = vec2<i32>(textureDimensions(previous_hdr_tex, 0));
        let curr_rgb = textureLoad(current_hdr_tex, clamp_px(px, hdr_dims), 0).rgb;
        let curr_uv = (vec2<f32>(px) + vec2<f32>(0.5)) * inv_dims;
        let prev_uv = curr_uv + safe_mv;
        let prev_in_bounds = is_finite_f32(prev_uv.x)
            && is_finite_f32(prev_uv.y)
            && all(prev_uv >= vec2<f32>(0.0))
            && all(prev_uv <= vec2<f32>(1.0));
        if (!prev_in_bounds) {
            disocclusion = 1.0;
            reactivity = 1.0;
        } else {
            let prev_px = clamp_px(vec2<i32>(round(prev_uv * vec2<f32>(prev_dims) - vec2<f32>(0.5))), prev_dims);
            let prev_rgb = textureLoad(previous_hdr_tex, prev_px, 0).rgb;
            let l_curr = rec709_luma(curr_rgb);
            let l_prev = rec709_luma(prev_rgb);
            if (is_finite_f32(l_curr) && is_finite_f32(l_prev)) {
                let rel_delta = abs(l_curr - l_prev) / max(max(l_curr, l_prev), 0.05);
                let luma_thresh = max(ext.thresholds.y, 0.01);
                let luma_reject = clamp((rel_delta - luma_thresh) / max(1.0 - luma_thresh, 0.1), 0.0, 1.0);
                let scaled = clamp(luma_reject * max(ext.class_weights_b.z, 0.0), 0.0, 1.0);
                reactivity = max(reactivity, scaled);
                disocclusion = max(disocclusion, luma_reject * 0.5);
            } else {
                disocclusion = 1.0;
                reactivity = 1.0;
            }
        }
    }

    return vec4<f32>(
        clamp(reactivity, 0.0, 1.0),
        diegetic_flag,
        clamp(disocclusion, 0.0, 1.0),
        1.0,
    );
}
