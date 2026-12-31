// Renderer-owned temporal resolve (`OUT-04` + `WP-SOTA-16` Catmull-Rom TAA + Variance Clip + CAS).
// Accumulates strictly in linear CIE 1931 XYZ (never gamma sRGB).
// Controls bitmask in `temporal.controls.w`:
//   bit 0 (1): history_valid
//   bit 1 (2): reset_history
//   bit 2 (4): scene_is_cie_xyz (producer already emitted linear CIE 1931 XYZ Rgba16Float
//              from 4-lane R2 Hero-Wavelength .emf transport)
//   bit 3 (8): enable_catmull_rom_history (default on when sampler bound; uses 5-tap Jimenez bicubic)

struct TemporalParams {
    // xy = dimensions, zw = reciprocal dimensions.
    viewport: vec4<f32>,
    // x = depth threshold, y = maximum accepted motion, z = maximum history weight,
    // w = bitmask (1 = history_valid, 2 = reset_history, 4 = scene_is_cie_xyz).
    controls: vec4<f32>,
    // x = variance clip gamma [1.25, 1.5] (0 => default 1.35),
    // y = AMD CAS sharpness [0.0, 0.5] (0 on H6 seam-safe),
    // zw = sub-pixel jitter offset in pixels (for unjittering UV before motion fetch).
    taa_tuning: vec4<f32>,
};

@group(0) @binding(0) var current_scene: texture_2d<f32>;
@group(0) @binding(1) var history_scene: texture_2d<f32>;
@group(0) @binding(2) var current_linear_depth: texture_2d<f32>;
@group(0) @binding(3) var history_linear_depth: texture_2d<f32>;
@group(0) @binding(4) var motion_vectors: texture_2d<f32>;
@group(0) @binding(5) var reactive_mask: texture_2d<f32>;
@group(0) @binding(6) var<uniform> temporal: TemporalParams;
@group(0) @binding(8) var history_sampler: sampler;

fn fullscreen_position(vertex_index: u32) -> vec4<f32> {
    let x = f32((vertex_index << 1u) & 2u);
    let y = f32(vertex_index & 2u);
    return vec4<f32>(fma(x, 2.0, -1.0), fma(y, 2.0, -1.0), 0.0, 1.0);
}

fn clamp_pixel(pixel: vec2<i32>, dimensions: vec2<i32>) -> vec2<i32> {
    return clamp(pixel, vec2<i32>(0), dimensions - vec2<i32>(1));
}

fn finite(value: f32) -> bool {
    return value == value && abs(value) < 3.402823e+37;
}

fn finite2(value: vec2<f32>) -> bool {
    return finite(value.x) && finite(value.y);
}

fn finite3(value: vec3<f32>) -> bool {
    return finite(value.x) && finite(value.y) && finite(value.z);
}

fn linear_srgb_to_cie_xyz_tr(rgb: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        dot(rgb, vec3<f32>(0.4124564, 0.3575761, 0.1804375)),
        dot(rgb, vec3<f32>(0.2126729, 0.7151522, 0.0721750)),
        dot(rgb, vec3<f32>(0.0193339, 0.1191920, 0.9503041)),
    );
}

fn cie_xyz_to_linear_srgb_tr(xyz: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        dot(xyz, vec3<f32>(3.2404542, -1.5371385, -0.4985314)),
        dot(xyz, vec3<f32>(-0.9692660, 1.8760108, 0.0415560)),
        dot(xyz, vec3<f32>(0.0556434, -0.2040259, 1.0572252)),
    );
}

// 5-tap Jimenez/Filmic Catmull-Rom bicubic history fetch using bilinear clamp sampler.
fn sample_history_catmull_rom_5tap(uv: vec2<f32>, tex_size: vec2<f32>, inv_size: vec2<f32>) -> vec4<f32> {
    let sample_pos = uv * tex_size;
    let tc1 = floor(sample_pos - vec2<f32>(0.5)) + vec2<f32>(0.5);
    let f = clamp(sample_pos - tc1, vec2<f32>(0.0), vec2<f32>(1.0));
    let f2 = f * f;
    let f3 = f2 * f;

    let w0 = -0.5 * f3 + f2 - 0.5 * f;
    let w1 = 1.5 * f3 - 2.5 * f2 + vec2<f32>(1.0);
    let w2 = -1.5 * f3 + 2.0 * f2 + 0.5 * f;
    let w3 = 0.5 * f3 - 0.5 * f2;
    let w12 = w1 + w2;
    let offset12 = w2 / max(w12, vec2<f32>(1.0e-5));

    let tc0 = (tc1 - vec2<f32>(1.0)) * inv_size;
    let tc3 = (tc1 + vec2<f32>(2.0)) * inv_size;
    let tc12 = (tc1 + offset12) * inv_size;

    let c_uv0 = clamp(vec2<f32>(tc12.x, tc0.y), vec2<f32>(0.0), vec2<f32>(1.0));
    let c_uv1 = clamp(vec2<f32>(tc0.x, tc12.y), vec2<f32>(0.0), vec2<f32>(1.0));
    let c_uv2 = clamp(vec2<f32>(tc12.x, tc12.y), vec2<f32>(0.0), vec2<f32>(1.0));
    let c_uv3 = clamp(vec2<f32>(tc3.x, tc12.y), vec2<f32>(0.0), vec2<f32>(1.0));
    let c_uv4 = clamp(vec2<f32>(tc12.x, tc3.y), vec2<f32>(0.0), vec2<f32>(1.0));

    let wt0 = w12.x * w0.y;
    let wt1 = w0.x * w12.y;
    let wt2 = w12.x * w12.y;
    let wt3 = w3.x * w12.y;
    let wt4 = w12.x * w3.y;
    let w_sum = max(wt0 + wt1 + wt2 + wt3 + wt4, 1.0e-5);

    let accum = textureSampleLevel(history_scene, history_sampler, c_uv0, 0.0) * wt0
        + textureSampleLevel(history_scene, history_sampler, c_uv1, 0.0) * wt1
        + textureSampleLevel(history_scene, history_sampler, c_uv2, 0.0) * wt2
        + textureSampleLevel(history_scene, history_sampler, c_uv3, 0.0) * wt3
        + textureSampleLevel(history_scene, history_sampler, c_uv4, 0.0) * wt4;
    return max(accum / w_sum, vec4<f32>(0.0));
}

// Single-pass AMD CAS 5-tap sharpening in linear space with strict [mn, mx] anti-ringing clamp.
fn apply_amd_cas_5tap(
    center: vec3<f32>,
    n: vec3<f32>,
    s: vec3<f32>,
    e: vec3<f32>,
    w: vec3<f32>,
    sharpness_in: f32,
) -> vec3<f32> {
    let sh = clamp(sharpness_in, 0.0, 0.5);
    if (sh <= 1.0e-5) {
        return center;
    }
    let mn = min(center, min(min(n, s), min(e, w)));
    let mx = max(center, max(max(n, s), max(e, w)));
    // Tone-compress bounds so linear HDR pixels >= 1.0 retain full contrast-adaptive sharpening.
    let mn_c = max(mn, vec3<f32>(0.0)) / (vec3<f32>(1.0) + max(mn, vec3<f32>(0.0)));
    let mx_c = max(mx, vec3<f32>(0.0)) / (vec3<f32>(1.0) + max(mx, vec3<f32>(0.0)));
    let amp = sqrt(clamp(
        min(mn_c, vec3<f32>(1.0) - mx_c) / max(mx_c, vec3<f32>(1.0e-4)),
        vec3<f32>(0.0),
        vec3<f32>(1.0),
    ));
    let peak = -1.0 / mix(8.0, 5.0, sh * 2.0);
    let wt = amp * peak;
    let num = center + (n + s + e + w) * wt;
    let den = max(vec3<f32>(1.0) + 4.0 * wt, vec3<f32>(0.25));
    return clamp(num / den, mn, mx);
}

@vertex
fn temporal_vs(@builtin(vertex_index) vertex_index: u32) -> @builtin(position) vec4<f32> {
    return fullscreen_position(vertex_index);
}

@fragment
fn temporal_fs(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    let dimensions = vec2<i32>(vec2<f32>(textureDimensions(current_scene)));
    let dims_f = max(vec2<f32>(dimensions), vec2<f32>(1.0));
    let inv_dims = vec2<f32>(1.0) / dims_f;
    let current_pixel = clamp_pixel(vec2<i32>(floor(position.xy)), dimensions);
    let current = textureLoad(current_scene, current_pixel, 0);

    let current_depth = textureLoad(current_linear_depth, current_pixel, 0).r;
    let motion = textureLoad(motion_vectors, current_pixel, 0).xy;
    let reactive_sample = textureLoad(reactive_mask, current_pixel, 0);
    let reactive = reactive_sample.r;
    let diegetic_iso = reactive_sample.g;
    let reactive_disocclusion = reactive_sample.b;

    let ctrl_bits = u32(max(temporal.controls.w, 0.0) + 0.5);
    let history_valid = (ctrl_bits & 1u) != 0u;
    let reset_history = (ctrl_bits & 2u) != 0u;
    let scene_is_cie_xyz = (ctrl_bits & 4u) != 0u;

    let motion_valid = finite2(motion);
    let safe_motion = select(vec2<f32>(0.0), motion, motion_valid);
    let curr_uv = (vec2<f32>(current_pixel) + vec2<f32>(0.5)) * inv_dims;
    // taa_tuning.zw carries optional host motion-vector unjitter offset (0 when motion is unjittered).
    let unjitter_uv = temporal.taa_tuning.zw * inv_dims;
    let history_uv = curr_uv - unjitter_uv + safe_motion;
    let history_pixel_float = history_uv * dims_f - vec2<f32>(0.5);
    let history_in_bounds = finite2(history_uv)
        && all(history_uv >= vec2<f32>(0.0))
        && all(history_uv <= vec2<f32>(1.0));
    let history_pixel = clamp_pixel(vec2<i32>(round(history_pixel_float)), dimensions);

    // 5-tap Jimenez/Filmic Catmull-Rom bicubic history fetch (clamped linear sampler).
    let clamped_hist_uv = clamp(history_uv, vec2<f32>(0.0), vec2<f32>(1.0));
    let history = sample_history_catmull_rom_5tap(clamped_hist_uv, dims_f, inv_dims);
    let history_depth = textureLoad(history_linear_depth, history_pixel, 0).r;
    let reactive_valid = finite(reactive);
    let safe_reactive = select(1.0, clamp(reactive, 0.0, 1.0), reactive_valid);
    let safe_diegetic = select(0.0, clamp(diegetic_iso, 0.0, 1.0), finite(diegetic_iso));
    let is_diegetic_isolated = safe_diegetic >= 0.5;
    let safe_disocclusion = select(0.0, clamp(reactive_disocclusion, 0.0, 1.0), finite(reactive_disocclusion));
    let motion_length = length(safe_motion);
    let motion_confidence = 1.0 - clamp(
        motion_length / max(temporal.controls.y, 0.0001),
        0.0,
        1.0
    );
    let raw_history_weight = clamp(
        (1.0 - safe_reactive)
            * (1.0 - safe_disocclusion)
            * motion_confidence
            * temporal.controls.z,
        0.0,
        temporal.controls.z
    );
    let history_weight = select(raw_history_weight, 0.0, is_diegetic_isolated);

    // Accumulate strictly in linear CIE 1931 XYZ (never gamma sRGB).
    let cur_xyz = select(linear_srgb_to_cie_xyz_tr(current.rgb), current.rgb, scene_is_cie_xyz);
    var hist_xyz = select(linear_srgb_to_cie_xyz_tr(history.rgb), history.rgb, scene_is_cie_xyz);

    // Full 3x3 statistical variance clipping in linear CIE 1931 XYZ (gamma in [1.25, 1.5])
    // plus 3x3 depth neighborhood bounds for jitter-robust silhouette AA + strict disocclusion.
    let raw_gamma = temporal.taa_tuning.x;
    let gamma = select(clamp(raw_gamma, 1.25, 1.5), 1.35, raw_gamma <= 0.01);
    var m1 = vec3<f32>(0.0);
    var m2 = vec3<f32>(0.0);
    var d_min = current_depth;
    var d_max = current_depth;
    var n_xyz = cur_xyz;
    var s_xyz = cur_xyz;
    var e_xyz = cur_xyz;
    var w_xyz = cur_xyz;
    for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
        for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
            let spx = clamp_pixel(current_pixel + vec2<i32>(dx, dy), dimensions);
            let srgb = textureLoad(current_scene, spx, 0).rgb;
            let sxyz = select(linear_srgb_to_cie_xyz_tr(srgb), srgb, scene_is_cie_xyz);
            m1 += sxyz;
            m2 += sxyz * sxyz;
            let sd = textureLoad(current_linear_depth, spx, 0).r;
            if (finite(sd)) {
                d_min = min(d_min, sd);
                d_max = max(d_max, sd);
            }
            if (dx == 0 && dy == -1) { n_xyz = sxyz; }
            if (dx == 0 && dy == 1) { s_xyz = sxyz; }
            if (dx == 1 && dy == 0) { e_xyz = sxyz; }
            if (dx == -1 && dy == 0) { w_xyz = sxyz; }
        }
    }
    let depth_tol = max(temporal.controls.x, abs(current_depth) * 0.015);
    let depth_valid = finite(current_depth)
        && finite(history_depth)
        && history_depth >= (d_min - depth_tol)
        && history_depth <= (d_max + depth_tol);
    let mean_xyz = m1 * (1.0 / 9.0);
    let std_xyz = sqrt(max(m2 * (1.0 / 9.0) - mean_xyz * mean_xyz, vec3<f32>(0.0)));
    let clip_pad = select(vec3<f32>(1.0e-4), vec3<f32>(0.012), scene_is_cie_xyz);
    let box_min = mean_xyz - std_xyz * gamma - clip_pad;
    let box_max = mean_xyz + std_xyz * gamma + clip_pad;
    hist_xyz = clamp(hist_xyz, box_min, box_max);

    let accept_history = history_valid
        && !reset_history
        && !is_diegetic_isolated
        && history_in_bounds
        && depth_valid
        && reactive_valid
        && motion_valid
        && finite3(hist_xyz);
    let resolved_xyz = select(cur_xyz, mix(cur_xyz, hist_xyz, history_weight), accept_history);
    let raw_out = select(cie_xyz_to_linear_srgb_tr(resolved_xyz), resolved_xyz, scene_is_cie_xyz);
    let safe_out = select(
        vec3<f32>(0.0),
        select(vec3<f32>(0.0), raw_out, raw_out == raw_out),
        abs(raw_out) < vec3<f32>(65000.0),
    );
    var out_rgb = clamp(safe_out, vec3<f32>(0.0), vec3<f32>(64.0));

    // Single-pass AMD CAS sharpening in output linear color space (strictly bounded within
    // 5-tap neighborhood to prevent chromatic overshoot; gated 0 on H6 seam-safe).
    let cas_sharpness = clamp(temporal.taa_tuning.y, 0.0, 0.5);
    if (cas_sharpness > 1.0e-4) {
        let n_out = max(select(cie_xyz_to_linear_srgb_tr(n_xyz), n_xyz, scene_is_cie_xyz), vec3<f32>(0.0));
        let s_out = max(select(cie_xyz_to_linear_srgb_tr(s_xyz), s_xyz, scene_is_cie_xyz), vec3<f32>(0.0));
        let e_out = max(select(cie_xyz_to_linear_srgb_tr(e_xyz), e_xyz, scene_is_cie_xyz), vec3<f32>(0.0));
        let w_out = max(select(cie_xyz_to_linear_srgb_tr(w_xyz), w_xyz, scene_is_cie_xyz), vec3<f32>(0.0));
        var cas_n = n_out;
        var cas_s = s_out;
        var cas_e = e_out;
        var cas_w = w_out;
        if (accept_history) {
            let hn_rgb = max(textureSampleLevel(history_scene, history_sampler, clamp(clamped_hist_uv + vec2<f32>(0.0, -inv_dims.y), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).rgb, vec3<f32>(0.0));
            let hs_rgb = max(textureSampleLevel(history_scene, history_sampler, clamp(clamped_hist_uv + vec2<f32>(0.0, inv_dims.y), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).rgb, vec3<f32>(0.0));
            let he_rgb = max(textureSampleLevel(history_scene, history_sampler, clamp(clamped_hist_uv + vec2<f32>(inv_dims.x, 0.0), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).rgb, vec3<f32>(0.0));
            let hw_rgb = max(textureSampleLevel(history_scene, history_sampler, clamp(clamped_hist_uv + vec2<f32>(-inv_dims.x, 0.0), vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).rgb, vec3<f32>(0.0));
            cas_n = mix(n_out, hn_rgb, history_weight);
            cas_s = mix(s_out, hs_rgb, history_weight);
            cas_e = mix(e_out, he_rgb, history_weight);
            cas_w = mix(w_out, hw_rgb, history_weight);
        }
        out_rgb = apply_amd_cas_5tap(out_rgb, cas_n, cas_s, cas_e, cas_w, cas_sharpness);
    }

    let out_a = select(current.a, mix(current.a, history.a, history_weight), accept_history);
    return vec4<f32>(max(out_rgb, vec3<f32>(0.0)), out_a);
}

@group(0) @binding(7) var publish_linear_depth: texture_2d<f32>;

@fragment
fn publish_depth_fs(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    let dimensions = vec2<i32>(vec2<f32>(textureDimensions(publish_linear_depth)));
    let pixel = clamp_pixel(vec2<i32>(floor(position.xy)), dimensions);
    let depth = textureLoad(publish_linear_depth, pixel, 0).r;
    return vec4<f32>(depth, 0.0, 0.0, 1.0);
}
