// Renderer-owned temporal resolve (`OUT-04`).
// Accumulates strictly in linear CIE 1931 XYZ (never gamma sRGB).
// Controls bitmask in `temporal.controls.w`:
//   bit 0 (1): history_valid
//   bit 1 (2): reset_history
//   bit 2 (4): scene_is_cie_xyz (producer already emitted linear CIE 1931 XYZ Rgba16Float
//              from 4-lane R2 Hero-Wavelength .emf transport; enables 3x3 XYZ variance clamp)

struct TemporalParams {
    // xy = dimensions, zw = reciprocal dimensions.
    viewport: vec4<f32>,
    // x = depth threshold, y = maximum accepted motion, z = maximum history weight,
    // w = bitmask (1 = history_valid, 2 = reset_history, 4 = scene_is_cie_xyz).
    controls: vec4<f32>,
};

@group(0) @binding(0) var current_scene: texture_2d<f32>;
@group(0) @binding(1) var history_scene: texture_2d<f32>;
@group(0) @binding(2) var current_linear_depth: texture_2d<f32>;
@group(0) @binding(3) var history_linear_depth: texture_2d<f32>;
@group(0) @binding(4) var motion_vectors: texture_2d<f32>;
@group(0) @binding(5) var reactive_mask: texture_2d<f32>;
@group(0) @binding(6) var<uniform> temporal: TemporalParams;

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

@vertex
fn temporal_vs(@builtin(vertex_index) vertex_index: u32) -> @builtin(position) vec4<f32> {
    return fullscreen_position(vertex_index);
}

@fragment
fn temporal_fs(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    let dimensions = vec2<i32>(vec2<f32>(textureDimensions(current_scene)));
    let current_pixel = clamp_pixel(vec2<i32>(floor(position.xy)), dimensions);
    let current = textureLoad(current_scene, current_pixel, 0);

    let current_depth = textureLoad(current_linear_depth, current_pixel, 0).r;
    let motion = textureLoad(motion_vectors, current_pixel, 0).xy;
    let reactive = textureLoad(reactive_mask, current_pixel, 0).r;

    let ctrl_bits = u32(max(temporal.controls.w, 0.0) + 0.5);
    let history_valid = (ctrl_bits & 1u) != 0u;
    let reset_history = (ctrl_bits & 2u) != 0u;
    let scene_is_cie_xyz = (ctrl_bits & 4u) != 0u;

    let motion_valid = finite2(motion);
    let safe_motion = select(vec2<f32>(0.0), motion, motion_valid);
    let history_pixel_float = vec2<f32>(current_pixel) + safe_motion * temporal.viewport.xy;
    let history_in_bounds = finite2(history_pixel_float)
        && all(history_pixel_float >= vec2<f32>(0.0))
        && all(history_pixel_float < temporal.viewport.xy);
    let history_pixel = clamp_pixel(vec2<i32>(floor(history_pixel_float)), dimensions);
    let history = textureLoad(history_scene, history_pixel, 0);
    let history_depth = textureLoad(history_linear_depth, history_pixel, 0).r;
    let depth_valid = finite(current_depth)
        && finite(history_depth)
        && abs(current_depth - history_depth) <= temporal.controls.x;
    let reactive_valid = finite(reactive);
    let safe_reactive = select(1.0, reactive, reactive_valid);
    let motion_length = length(safe_motion);
    let motion_confidence = 1.0 - clamp(
        motion_length / max(temporal.controls.y, 0.0001),
        0.0,
        1.0
    );
    let history_weight = clamp(
        (1.0 - clamp(safe_reactive, 0.0, 1.0))
            * motion_confidence
            * temporal.controls.z,
        0.0,
        temporal.controls.z
    );

    // Accumulate strictly in linear CIE 1931 XYZ so R2-jittered 4-lane Hero Wavelengths
    // converge linearly to the full 380-780 nm tristimulus integral.
    let cur_xyz = select(linear_srgb_to_cie_xyz_tr(current.rgb), current.rgb, scene_is_cie_xyz);
    var hist_xyz = select(linear_srgb_to_cie_xyz_tr(history.rgb), history.rgb, scene_is_cie_xyz);

    if (scene_is_cie_xyz) {
        // 5-tap cross variance box in linear CIE XYZ prevents disocclusion ghosting while
        // allowing stratified spectral wavelength lanes to converge over 2-4 frames.
        let n_px = textureLoad(current_scene, clamp_pixel(current_pixel + vec2<i32>(0, -1), dimensions), 0).rgb;
        let s_px = textureLoad(current_scene, clamp_pixel(current_pixel + vec2<i32>(0, 1), dimensions), 0).rgb;
        let w_px = textureLoad(current_scene, clamp_pixel(current_pixel + vec2<i32>(-1, 0), dimensions), 0).rgb;
        let e_px = textureLoad(current_scene, clamp_pixel(current_pixel + vec2<i32>(1, 0), dimensions), 0).rgb;
        let m1 = (cur_xyz + n_px + s_px + w_px + e_px) * 0.2;
        let m2 = (cur_xyz * cur_xyz + n_px * n_px + s_px * s_px + w_px * w_px + e_px * e_px) * 0.2;
        let sigma = sqrt(max(m2 - m1 * m1, vec3<f32>(1.0e-6))) * 2.25 + vec3<f32>(0.015);
        hist_xyz = clamp(hist_xyz, m1 - sigma, m1 + sigma);
    }

    let accept_history = history_valid
        && !reset_history
        && history_in_bounds
        && depth_valid
        && reactive_valid
        && motion_valid
        && finite3(hist_xyz);
    let resolved_xyz = select(cur_xyz, mix(cur_xyz, hist_xyz, history_weight), accept_history);
    let out_rgb = select(cie_xyz_to_linear_srgb_tr(resolved_xyz), resolved_xyz, scene_is_cie_xyz);
    let out_a = select(current.a, mix(current.a, history.a, history_weight), accept_history);
    return vec4<f32>(out_rgb, out_a);
}

@group(0) @binding(7) var publish_linear_depth: texture_2d<f32>;

@fragment
fn publish_depth_fs(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    let dimensions = vec2<i32>(vec2<f32>(textureDimensions(publish_linear_depth)));
    let pixel = clamp_pixel(vec2<i32>(floor(position.xy)), dimensions);
    let depth = textureLoad(publish_linear_depth, pixel, 0).r;
    return vec4<f32>(depth, 0.0, 0.0, 1.0);
}
