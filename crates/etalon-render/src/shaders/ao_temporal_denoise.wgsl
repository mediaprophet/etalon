// Spatial bilateral denoise + temporal reprojection accumulation for GTAO, Bent Normals,
// and Screen-Space Contact Shadows (Rgba8Unorm, zero extra samplers / 100% WebGL2 ES 3.00 clean).

struct AoUniform {
    viewport: vec4<f32>,
    eye: vec4<f32>,
    camera_forward: vec4<f32>,
    camera_right: vec4<f32>,
    camera_up: vec4<f32>,
    params: vec4<f32>,
    depth: vec4<f32>,
    sun_and_contact: vec4<f32>,
    prev_view_projection: mat4x4<f32>,
};

@group(0) @binding(0) var raw_ao_tex: texture_2d<f32>;
@group(0) @binding(1) var scene_surface: texture_2d<f32>;
@group(0) @binding(2) var history_ao_tex: texture_2d<f32>;
@group(0) @binding(3) var<uniform> ao: AoUniform;

const AODEPTH_LOG1P_BA16: f32 = 1.0;

struct FullscreenOutput {
    @builtin(position) position: vec4<f32>,
};

@vertex
fn vertex_main(@builtin(vertex_index) index: u32) -> FullscreenOutput {
    var output: FullscreenOutput;
    let x = f32((index << 1u) & 2u);
    let y = f32(index & 2u);
    output.position = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    return output;
}

fn decode_depth_code(surface: vec4<f32>) -> u32 {
    let high = u32(round(surface.b * 255.0));
    let low = u32(round(surface.a * 255.0));
    return (high << 8u) | low;
}

fn decode_oct(rg: vec2<f32>) -> vec3<f32> {
    let encoded = rg * 2.0 - vec2<f32>(1.0);
    var normal = vec3<f32>(encoded, 1.0 - abs(encoded.x) - abs(encoded.y));
    let fold = clamp(-normal.z, 0.0, 1.0);
    normal.x += select(-fold, fold, normal.x >= 0.0);
    normal.y += select(-fold, fold, normal.y >= 0.0);
    return normalize(normal);
}

fn oct_encode(normal: vec3<f32>) -> vec2<f32> {
    let len = max(length(normal), 1e-6);
    let n = normal / len;
    let inv_l1 = 1.0 / max(abs(n.x) + abs(n.y) + abs(n.z), 1e-6);
    let projected = n.xy * inv_l1;
    var folded = projected;
    if (n.z < 0.0) {
        folded = (vec2<f32>(1.0) - abs(projected.yx))
            * select(vec2<f32>(-1.0), vec2<f32>(1.0), projected >= vec2<f32>(0.0));
    }
    return clamp(folded * 0.5 + vec2<f32>(0.5), vec2<f32>(0.0), vec2<f32>(1.0));
}

fn decode_view_depth(surface: vec4<f32>) -> f32 {
    let code = decode_depth_code(surface);
    return exp2(f32(code - 1u) * ao.depth.y) - 1.0;
}

fn reconstruct_world(pixel: vec2<i32>, view_depth: f32) -> vec3<f32> {
    let uv = (vec2<f32>(pixel) + vec2<f32>(0.5)) * ao.viewport.zw;
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let view_x = ndc.x * ao.depth.w * ao.depth.z * view_depth;
    let view_y = ndc.y * ao.depth.z * view_depth;
    return ao.eye.xyz
        + ao.camera_forward.xyz * view_depth
        + ao.camera_right.xyz * view_x
        + ao.camera_up.xyz * view_y;
}

@fragment
fn fragment_main(input: FullscreenOutput) -> @location(0) vec4<f32> {
    if (ao.camera_forward.w != AODEPTH_LOG1P_BA16) {
        return vec4<f32>(1.0, 0.5, 0.5, 1.0);
    }
    let pixel = vec2<i32>(input.position.xy);
    let dims = vec2<i32>(ao.viewport.xy);
    let center_surf = textureLoad(scene_surface, pixel, 0);
    if (decode_depth_code(center_surf) == 0u) {
        return vec4<f32>(1.0, 0.5, 0.5, 1.0);
    }

    let center_depth = decode_view_depth(center_surf);
    let center_normal = decode_oct(center_surf.rg);
    let center_raw = textureLoad(raw_ao_tex, pixel, 0);
    let depth_sigma = 1.0 / max(center_depth * 0.08, 0.04);

    // 5x5 depth- and normal-aware Gaussian bilateral filter (interpolating bent normals in 3D space).
    var ao_sum = 0.0;
    var cs_sum = 0.0;
    var bent_sum = vec3<f32>(0.0);
    var weight_sum = 0.0;
    var ao_min = center_raw.r;
    var ao_max = center_raw.r;
    var cs_min = center_raw.a;
    var cs_max = center_raw.a;

    for (var dy = -2; dy <= 2; dy = dy + 1) {
        for (var dx = -2; dx <= 2; dx = dx + 1) {
            let p = clamp(pixel + vec2<i32>(dx, dy), vec2<i32>(0), dims - vec2<i32>(1));
            let s = textureLoad(scene_surface, p, 0);
            if (decode_depth_code(s) == 0u) {
                continue;
            }
            let d = decode_view_depth(s);
            let n = decode_oct(s.rg);
            let tap = textureLoad(raw_ao_tex, p, 0);
            let w_depth = exp(-abs(d - center_depth) * depth_sigma);
            let dn = max(dot(center_normal, n), 0.0);
            let dn2 = dn * dn;
            let dn4 = dn2 * dn2;
            let w_norm = dn4 * dn4;
            let dist2 = f32(dx * dx + dy * dy);
            let w_spatial = exp(-dist2 * 0.48);
            let w = w_spatial * w_depth * w_norm;
            if (w > 1e-4) {
                ao_sum += tap.r * w;
                cs_sum += tap.a * w;
                bent_sum += decode_oct(tap.gb) * w;
                weight_sum += w;
                if (abs(dx) <= 1 && abs(dy) <= 1 && w_depth > 0.35 && w_norm > 0.5) {
                    ao_min = min(ao_min, tap.r);
                    ao_max = max(ao_max, tap.r);
                    cs_min = min(cs_min, tap.a);
                    cs_max = max(cs_max, tap.a);
                }
            }
        }
    }

    let spatial_ao = select(center_raw.r, ao_sum / max(weight_sum, 1e-5), weight_sum > 1e-5);
    let spatial_cs = select(center_raw.a, cs_sum / max(weight_sum, 1e-5), weight_sum > 1e-5);
    let spatial_bent = select(
        decode_oct(center_raw.gb),
        normalize(bent_sum),
        dot(bent_sum, bent_sum) > 1e-6
    );

    var final_ao = spatial_ao;
    var final_cs = spatial_cs;
    var final_bent = spatial_bent;

    // Temporal reprojection accumulation with neighborhood clamping & edge rejection.
    let blend_alpha = clamp(ao.camera_up.w, 0.0, 0.90);
    if (blend_alpha > 0.01) {
        let world_pos = reconstruct_world(pixel, center_depth);
        let prev_clip = ao.prev_view_projection * vec4<f32>(world_pos, 1.0);
        if (prev_clip.w > 1e-4) {
            let prev_ndc = prev_clip.xy / prev_clip.w;
            let prev_uv = vec2<f32>(prev_ndc.x * 0.5 + 0.5, 0.5 - prev_ndc.y * 0.5);
            if (all(prev_uv > vec2<f32>(0.0)) && all(prev_uv < vec2<f32>(1.0))) {
                let hist_pos = prev_uv * ao.viewport.xy - vec2<f32>(0.5);
                let base = vec2<i32>(floor(hist_pos));
                let f = clamp(fract(hist_pos), vec2<f32>(0.0), vec2<f32>(1.0));
                var h_ao = 0.0;
                var h_cs = 0.0;
                var h_bent = vec3<f32>(0.0);
                for (var hy = 0; hy < 2; hy = hy + 1) {
                    for (var hx = 0; hx < 2; hx = hx + 1) {
                        let hp = clamp(base + vec2<i32>(hx, hy), vec2<i32>(0), dims - vec2<i32>(1));
                        let hs = textureLoad(history_ao_tex, hp, 0);
                        let wx = select(1.0 - f.x, f.x, hx == 1);
                        let wy = select(1.0 - f.y, f.y, hy == 1);
                        let hw = wx * wy;
                        h_ao += hs.r * hw;
                        h_cs += hs.a * hw;
                        h_bent += decode_oct(hs.gb) * hw;
                    }
                }
                let margin = 0.05;
                let clamped_ao = clamp(h_ao, max(ao_min - margin, 0.0), min(ao_max + margin, 1.0));
                let clamped_cs = clamp(h_cs, max(cs_min - margin, 0.0), min(cs_max + margin, 1.0));
                final_ao = mix(spatial_ao, clamped_ao, blend_alpha);
                final_cs = mix(spatial_cs, clamped_cs, blend_alpha * 0.70);
                if (dot(h_bent, h_bent) > 1e-6) {
                    final_bent = normalize(mix(spatial_bent, normalize(h_bent), blend_alpha));
                }
            }
        }
    }

    return vec4<f32>(
        clamp(final_ao, 0.0, 1.0),
        oct_encode(final_bent),
        clamp(final_cs, 0.0, 1.0)
    );
}
