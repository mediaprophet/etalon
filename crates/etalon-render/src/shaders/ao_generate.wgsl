// Ground-Truth Ambient Occlusion (GTAO, Jimenez et al. 2016) + Bent Normals + Screen-Space Contact Shadows.
// Output Rgba8Unorm packing (zero extra WebGL2 TUs in mesh.wgsl):
//   R   = GTAO visibility [0, 1]
//   G,B = octahedral-encoded world-space bent normal [0, 1]^2
//   A   = short-range screen-space sun contact shadow visibility [0, 1]

struct AoUniform {
    viewport: vec4<f32>,          // half_w, half_h, inv_w, inv_h
    eye: vec4<f32>,               // eye.xyz, sample_count
    camera_forward: vec4<f32>,    // forward.xyz, AODEPTH_LOG1P_BA16
    camera_right: vec4<f32>,      // right.xyz, frame_index_mod_64
    camera_up: vec4<f32>,         // up.xyz, temporal_blend_alpha
    params: vec4<f32>,            // radius, strength, bias, enabled
    depth: vec4<f32>,             // far, log2_depth_step, tan_half_fov, aspect
    sun_and_contact: vec4<f32>,   // sun_dir.xyz, contact_shadow_strength
    prev_view_projection: mat4x4<f32>,
};

@group(0) @binding(0) var scene_surface: texture_2d<f32>;
@group(0) @binding(1) var<uniform> ao: AoUniform;

const AODEPTH_LOG1P_BA16: f32 = 1.0;
const PI: f32 = 3.14159265;
const HALF_PI: f32 = 1.57079633;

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

fn decode_normal(surface: vec4<f32>) -> vec3<f32> {
    let encoded = surface.rg * 2.0 - vec2<f32>(1.0);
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

fn project_world_to_pixel(world_pos: vec3<f32>) -> vec3<f32> {
    let rel = world_pos - ao.eye.xyz;
    let z = dot(rel, ao.camera_forward.xyz);
    if (z <= 1e-4) {
        return vec3<f32>(-1.0, -1.0, z);
    }
    let vx = dot(rel, ao.camera_right.xyz);
    let vy = dot(rel, ao.camera_up.xyz);
    let ndc_x = vx / max(ao.depth.w * ao.depth.z * z, 1e-6);
    let ndc_y = vy / max(ao.depth.z * z, 1e-6);
    let uv = vec2<f32>(ndc_x * 0.5 + 0.5, 0.5 - ndc_y * 0.5);
    return vec3<f32>(uv * ao.viewport.xy, z);
}

fn eval_ign(coord: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(coord, vec2<f32>(0.06711056, 0.00583715))));
}

fn eval_contact_shadow(
    center: vec3<f32>,
    normal: vec3<f32>,
    view_depth: f32,
    ign_jitter: f32
) -> f32 {
    let strength = clamp(ao.sun_and_contact.w, 0.0, 1.0);
    if (strength <= 0.01) {
        return 1.0;
    }
    let sun_len = length(ao.sun_and_contact.xyz);
    if (sun_len <= 1e-4) {
        return 1.0;
    }
    let sun_dir = ao.sun_and_contact.xyz / sun_len;
    let ndotl = dot(normal, sun_dir);
    if (ndotl <= 0.03) {
        return 1.0;
    }
    let dims = vec2<i32>(ao.viewport.xy);
    let ray_len = clamp(view_depth * 0.065, 0.14, 0.45);
    let normal_bias = clamp(view_depth * 0.0045, 0.006, 0.03);
    let start_world = center + normal * normal_bias;
    let min_dz = clamp(view_depth * 0.005, 0.012, 0.04);
    let max_thickness = clamp(view_depth * 0.032, 0.08, 0.28);

    var occlusion = 0.0;
    for (var s = 0u; s < 8u; s = s + 1u) {
        let t = (f32(s) + 0.25 + 0.65 * ign_jitter) / 8.0;
        let sample_world = start_world + sun_dir * (ray_len * t);
        let proj = project_world_to_pixel(sample_world);
        if (proj.z <= 1e-4) {
            continue;
        }
        let sp = vec2<i32>(floor(proj.xy));
        if (any(sp < vec2<i32>(0)) || any(sp >= dims)) {
            break;
        }
        let surf = textureLoad(scene_surface, sp, 0);
        if (decode_depth_code(surf) == 0u) {
            continue;
        }
        let sample_depth = decode_view_depth(surf);
        let dz = proj.z - sample_depth;
        if (dz > min_dz && dz < max_thickness) {
            let enter = smoothstep(min_dz, min_dz * 2.2, dz);
            let exit = 1.0 - smoothstep(max_thickness * 0.60, max_thickness, dz);
            let ray_fade = 1.0 - smoothstep(0.65, 1.0, t);
            occlusion = max(occlusion, enter * exit * ray_fade);
        }
    }
    let grazing_fade = smoothstep(0.03, 0.16, ndotl);
    return clamp(1.0 - occlusion * strength * grazing_fade, 0.0, 1.0);
}

@fragment
fn fragment_main(input: FullscreenOutput) -> @location(0) vec4<f32> {
    if (ao.camera_forward.w != AODEPTH_LOG1P_BA16) {
        return vec4<f32>(1.0, 0.5, 0.5, 1.0);
    }
    let pixel = vec2<i32>(input.position.xy);
    let dims = vec2<i32>(ao.viewport.xy);
    let surface = textureLoad(scene_surface, pixel, 0);
    if (decode_depth_code(surface) == 0u) {
        return vec4<f32>(1.0, 0.5, 0.5, 1.0);
    }

    let view_depth = decode_view_depth(surface);
    let normal = decode_normal(surface);
    let center = reconstruct_world(pixel, view_depth);
    let view_distance = max(view_depth, 0.05);

    // Spatio-temporal Interleaved Gradient Noise (IGN) eliminates radial/ring banding.
    let frame_phase = ao.camera_right.w;
    let jitter_xy = vec2<f32>(pixel) + vec2<f32>(frame_phase * 5.588238, frame_phase * 7.548776);
    let ign_rot = eval_ign(jitter_xy);
    let ign_step = eval_ign(jitter_xy + vec2<f32>(17.0, 31.0));

    let world_radius = max(ao.params.x, 0.05);
    let pixel_radius = clamp(
        world_radius * ao.viewport.y / max(2.0 * view_distance * ao.depth.z, 1e-4),
        2.5,
        28.0
    );

    let sample_tier = u32(round(ao.eye.w));
    var num_slices = 3u;
    var num_steps = 4u;
    if (sample_tier <= 4u) {
        num_slices = 2u;
        num_steps = 3u;
    } else if (sample_tier >= 8u) {
        num_slices = 4u;
        num_steps = 5u;
    }

    let to_eye = ao.eye.xyz - center;
    let view_dir = to_eye / max(length(to_eye), 1e-5);
    let bias_slope = max(ao.params.z, 0.008);

    var vis_sum = 0.0;
    var weight_sum = 0.0;
    var bent_sum = vec3<f32>(0.0);

    for (var s = 0u; s < 4u; s = s + 1u) {
        if (s >= num_slices) {
            break;
        }
        let phi = (f32(s) + ign_rot) * (PI / f32(num_slices));
        let omega = vec2<f32>(cos(phi), sin(phi));
        let slice_ign_step = eval_ign(jitter_xy + vec2<f32>(f32(s) * 19.0 + 17.0, f32(s) * 29.0 + 31.0));
        // Screen +Y points downward -> negate camera_up to match screen pixel offsets.
        let slice_dir = ao.camera_right.xyz * omega.x - ao.camera_up.xyz * omega.y;
        let ortho_raw = slice_dir - view_dir * dot(slice_dir, view_dir);
        let ortho_dir = ortho_raw / max(length(ortho_raw), 1e-5);
        let axis_raw = cross(view_dir, ortho_dir);
        let axis = axis_raw / max(length(axis_raw), 1e-5);

        let proj_n = normal - axis * dot(normal, axis);
        let proj_n_len = max(length(proj_n), 1e-5);
        let proj_n_unit = proj_n / proj_n_len;
        let cos_n = clamp(dot(proj_n_unit, view_dir), -0.999999, 0.999999);
        let sin_n_raw = dot(proj_n_unit, ortho_dir);
        let n_angle = select(-1.0, 1.0, sin_n_raw >= 0.0) * acos(cos_n);
        let sin_n = sin(n_angle);

        var c_h1 = -1.0; // -omega horizon cosine
        var c_h2 = -1.0; // +omega horizon cosine

        for (var step = 0u; step < 5u; step = step + 1u) {
            if (step >= num_steps) {
                break;
            }
            let frac = (f32(step) + slice_ign_step) / f32(num_steps);
            let r_px = max(1.0, pow(max(frac, 1e-4), 1.5) * pixel_radius);
            let offset_px = vec2<i32>(round(omega * r_px));
            if (offset_px.x == 0 && offset_px.y == 0) {
                continue;
            }

            // Positive side (+omega)
            let p_pos = pixel + offset_px;
            if (all(p_pos >= vec2<i32>(0)) && all(p_pos < dims)) {
                let s_pos = textureLoad(scene_surface, p_pos, 0);
                if (decode_depth_code(s_pos) != 0u) {
                    let sw = reconstruct_world(p_pos, decode_view_depth(s_pos));
                    let delta = sw - center;
                    let dist = length(delta);
                    if (dist > 1e-4 && dist < world_radius) {
                        let elev = dot(normal, delta);
                        if (elev > bias_slope * max(dist, 0.2)) {
                            let falloff = clamp((world_radius - dist) / (world_radius * 0.65), 0.0, 1.0);
                            let raw_cos = dot(delta / dist, view_dir);
                            c_h2 = max(c_h2, mix(-1.0, raw_cos, falloff));
                        }
                    }
                }
            }

            // Negative side (-omega)
            let p_neg = pixel - offset_px;
            if (all(p_neg >= vec2<i32>(0)) && all(p_neg < dims)) {
                let s_neg = textureLoad(scene_surface, p_neg, 0);
                if (decode_depth_code(s_neg) != 0u) {
                    let sw = reconstruct_world(p_neg, decode_view_depth(s_neg));
                    let delta = sw - center;
                    let dist = length(delta);
                    if (dist > 1e-4 && dist < world_radius) {
                        let elev = dot(normal, delta);
                        if (elev > bias_slope * max(dist, 0.2)) {
                            let falloff = clamp((world_radius - dist) / (world_radius * 0.65), 0.0, 1.0);
                            let raw_cos = dot(delta / dist, view_dir);
                            c_h1 = max(c_h1, mix(-1.0, raw_cos, falloff));
                        }
                    }
                }
            }
        }

        let h1 = n_angle + max(-acos(clamp(c_h1, -1.0, 1.0)) - n_angle, -HALF_PI);
        let h2 = n_angle + min(acos(clamp(c_h2, -1.0, 1.0)) - n_angle, HALF_PI);

        // Jimenez et al. 2016 analytic cosine-weighted GTAO integral over [h1, h2].
        let i1 = -cos(2.0 * h1 - n_angle) + cos_n + 2.0 * h1 * sin_n;
        let i2 = -cos(2.0 * h2 - n_angle) + cos_n + 2.0 * h2 * sin_n;
        let slice_vis = clamp(0.25 * (i1 + i2), 0.0, 1.0);
        vis_sum += proj_n_len * slice_vis;
        weight_sum += proj_n_len;

        let h_mid = 0.5 * (h1 + h2);
        let slice_bent = view_dir * cos(h_mid) + ortho_dir * sin(h_mid);
        bent_sum += slice_bent * (proj_n_len * (0.20 + 0.80 * slice_vis));
    }

    let raw_vis = clamp(vis_sum / max(weight_sum, 1e-5), 0.0, 1.0);
    let gtao_vis = clamp(1.0 - ao.params.y * (1.0 - raw_vis), 0.0, 1.0);

    let bent_raw = select(normal, bent_sum / max(length(bent_sum), 1e-5), dot(bent_sum, bent_sum) > 1e-6);
    let bent_mix = clamp((1.0 - raw_vis) * 0.85, 0.0, 0.85);
    let bent_world = normalize(mix(normal, bent_raw, bent_mix));
    let contact_vis = eval_contact_shadow(center, normal, view_depth, ign_step);

    return vec4<f32>(gtao_vis, oct_encode(bent_world), contact_vis);
}
