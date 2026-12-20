// Unified Multi-Asset Slab Mesh PBR Shader (`slab_mesh.wgsl`, WP-SOTA-10).
//
// Renders multi-LOD assets hosted in `MeshSlabArenaGpu` (`MeshSlabVertex` + `SlabInstanceVertex`)
// across 4 physical shading modes:
//   0 = Opaque PBR (bark, boulders, cliff outcrops, fallen timber)
//   1 = Alpha-Tested Double-Sided Leaf Cards (hierarchical wind sway + PROSPECT-D translucency)
//   2 = Band 2 Parallax Impostor Cards (view-angle parallax offset + alpha silhouette + translucency)
//   3 = Band 3 SGGX Anisotropic Microflake Horizon Canopies (microflake NDF + Nilson-Kuusk gap)
//
// Shares @group(0) (PortalGpu frame bind group) with mesh.wgsl and terrain.wgsl.
// Total WebGL2 texture units: 9 (<= 14 budget), zero storage buffers.

struct Camera {
    view_projection: mat4x4<f32>,
    yaw: f32,
    pitch: f32,
    zoom: f32,
    tensor_mode: u32,
    _padding0: vec4<f32>,
    _padding1: vec4<f32>,
    _padding2: vec4<f32>,
};

struct ObserverStandpoint {
    standpoint_hash: vec2<u32>,
    session_nonce: vec2<u32>,
    epistemic_q: f32,
    t_slice: f32,
    t_window: f32,
    deontic_lane: u32,
    standpoint_class: u32,
    fabric_gate: u32,
    _padding0: vec2<f32>,
    _padding1: vec4<f32>,
    _padding2: vec4<f32>,
    _padding3: vec4<f32>,
    _padding4: vec4<f32>,
    _padding5: vec4<f32>,
};

struct Csm4ShadowUniform {
    light_view_projection: array<mat4x4<f32>, 4>,
    cascade_splits: vec4<f32>,
    params: vec4<f32>,
};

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

struct AtmosphereUniform {
    fog_color_density: vec4<f32>,
    height: vec4<f32>,
    wind_origin_temp: vec4<f32>,
    wind_dims_rh: vec4<f32>,
    wind_vel_gust: vec4<f32>,
    wind_time_press: vec4<f32>,
};

struct SceneLight {
    position_radius: vec4<f32>,
    color_intensity: vec4<f32>,
    direction_type: vec4<f32>,
    shape_or_cone: vec4<f32>,
    area_bitangent_height: vec4<f32>,
};

struct SceneLightsUniform {
    view_bounds: vec4<f32>,
    view_matrix: mat4x4<f32>,
    grid_and_count: vec4<u32>,
    lights: array<SceneLight, 128>,
};

struct ClusterLightMasksUniform {
    masks: array<vec4<u32>, 1024>,
};

struct LocalShadowAtlasSlot {
    light_view_projection: mat4x4<f32>,
    atlas_uv_rect: vec4<f32>,
    light_and_bias_params: vec4<f32>,
};

struct LocalShadowAtlasUniform {
    atlas_params: vec4<f32>,
    sun_extra: vec4<f32>,
    slots: array<LocalShadowAtlasSlot, 8>,
};

struct BiomeWindUniform {
    wind_dir_speed: vec4<f32>,
    time_and_params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> camera: Camera;
@group(0) @binding(1) var<uniform> observer: ObserverStandpoint;
@group(0) @binding(2) var sun_shadow_csm: texture_depth_2d_array;
@group(0) @binding(3) var local_shadow_atlas: texture_depth_2d;
@group(0) @binding(4) var sun_shadow_sampler: sampler_comparison;
@group(0) @binding(5) var<uniform> sun_shadow: Csm4ShadowUniform;
@group(0) @binding(6) var dynamic_ao_map: texture_2d<f32>;
@group(0) @binding(7) var dynamic_ao_surface: texture_2d<f32>;
@group(0) @binding(8) var<uniform> dynamic_ao: AoUniform;
@group(0) @binding(9) var<uniform> atmosphere: AtmosphereUniform;
@group(0) @binding(10) var ibl_irradiance_cube: texture_cube<f32>;
@group(0) @binding(11) var ibl_specular_cube: texture_cube<f32>;
@group(0) @binding(12) var ibl_brdf_lut: texture_2d<f32>;
@group(0) @binding(13) var ibl_sampler: sampler;
@group(0) @binding(14) var<uniform> scene_lights: SceneLightsUniform;
@group(0) @binding(15) var<uniform> cluster_masks: ClusterLightMasksUniform;
@group(0) @binding(16) var<uniform> local_shadow_uniform: LocalShadowAtlasUniform;

@group(1) @binding(0) var<uniform> wind: BiomeWindUniform;
@group(1) @binding(1) var slab_albedo_array: texture_2d_array<f32>;
@group(1) @binding(2) var slab_normal_array: texture_2d_array<f32>;
@group(1) @binding(3) var slab_sampler: sampler;

const PI_SLAB: f32 = 3.14159265;
const AODEPTH_LOG1P_BA16: f32 = 1.0;

struct VertexOut {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) world_position: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) world_tangent: vec4<f32>,
    @location(3) uv: vec2<f32>,
    @location(4) vertex_color: vec4<f32>,
    @location(5) tint_lod: vec4<f32>,
    @location(6) pbr_flags: vec4<f32>,
    @location(7) extra: vec4<f32>,
    @location(8) camera_depth: f32,
};

fn oct_decode_normal(encoded: vec2<f32>) -> vec3<f32> {
    var p = encoded * 2.0 - vec2<f32>(1.0);
    var n = vec3<f32>(p.x, p.y, 1.0 - abs(p.x) - abs(p.y));
    if (n.z < 0.0) {
        let sign_x = select(-1.0, 1.0, n.x >= 0.0);
        let sign_y = select(-1.0, 1.0, n.y >= 0.0);
        let nx = (1.0 - abs(n.y)) * sign_x;
        let ny = (1.0 - abs(n.x)) * sign_y;
        n.x = nx;
        n.y = ny;
    }
    return normalize(n);
}

fn decode_ao_view_depth(encoded: vec2<f32>) -> f32 {
    let code = u32(round(encoded.x * 255.0)) * 256u + u32(round(encoded.y * 255.0));
    if (code == 0u) {
        return 0.0;
    }
    if (dynamic_ao.depth.z >= AODEPTH_LOG1P_BA16) {
        return exp2(f32(code - 1u) * dynamic_ao.depth.y) - 1.0;
    }
    return f32(code - 1u) * dynamic_ao.depth.y;
}

struct GtaoSample {
    visibility: f32,
    bent_normal: vec3<f32>,
    contact_shadow: f32,
};

fn screen_space_gtao_sample(clip_pos: vec4<f32>, world_normal: vec3<f32>, camera_depth: f32) -> GtaoSample {
    var out = GtaoSample(1.0, world_normal, 1.0);
    if (dynamic_ao.params.x < 0.5) {
        return out;
    }
    let ao_dims = vec2<i32>(textureDimensions(dynamic_ao_map));
    if (ao_dims.x <= 1 || ao_dims.y <= 1) {
        return out;
    }
    let full_size = max(dynamic_ao.viewport.xy, vec2<f32>(1.0));
    let uv = clamp(clip_pos.xy / full_size, vec2<f32>(0.0), vec2<f32>(1.0));
    let ao_coord = uv * vec2<f32>(ao_dims) - vec2<f32>(0.5);
    let base = vec2<i32>(floor(ao_coord));
    let frac = clamp(ao_coord - vec2<f32>(base), vec2<f32>(0.0), vec2<f32>(1.0));
    let max_coord = ao_dims - vec2<i32>(1);
    let depth_sigma = max(dynamic_ao.params.y * 0.65, 0.14);

    var ao_sum = 0.0;
    var contact_sum = 0.0;
    var bent_sum = vec3<f32>(0.0);
    var weight_sum = 0.0;
    for (var dy = 0; dy <= 1; dy = dy + 1) {
        let wy = select(1.0 - frac.y, frac.y, dy == 1);
        for (var dx = 0; dx <= 1; dx = dx + 1) {
            let wx = select(1.0 - frac.x, frac.x, dx == 1);
            let tap = clamp(base + vec2<i32>(dx, dy), vec2<i32>(0), max_coord);
            let packed = textureLoad(dynamic_ao_surface, tap, 0);
            let tap_depth = decode_ao_view_depth(packed.ba);
            if (tap_depth <= 0.0) {
                continue;
            }
            let tap_normal = oct_decode_normal(packed.rg);
            let n_weight = pow(max(dot(world_normal, tap_normal), 0.0), 4.0);
            let d_diff = abs(tap_depth - camera_depth) / depth_sigma;
            let w = wx * wy * n_weight * exp(-d_diff * d_diff);
            let sample_tex = textureLoad(dynamic_ao_map, tap, 0);
            ao_sum += sample_tex.r * w;
            bent_sum += oct_decode_normal(sample_tex.gb) * w;
            contact_sum += sample_tex.a * w;
            weight_sum += w;
        }
    }
    if (weight_sum > 1e-4) {
        out.visibility = clamp(ao_sum / weight_sum, 0.0, 1.0);
        out.contact_shadow = clamp(contact_sum / weight_sum, 0.0, 1.0);
        if (dot(bent_sum, bent_sum) > 1e-6) {
            out.bent_normal = normalize(mix(world_normal, normalize(bent_sum), 0.72));
        }
    }
    return out;
}

fn gtao_multi_bounce(ao: f32, albedo: vec3<f32>) -> vec3<f32> {
    let a = 2.0404 * albedo - vec3<f32>(0.3324);
    let b = -4.7951 * albedo + vec3<f32>(0.6417);
    let c = 2.7552 * albedo + vec3<f32>(0.6903);
    return clamp(max(vec3<f32>(ao), ((vec3<f32>(ao) * a + b) * ao + c) * ao), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn shadow_ign_angle(pixel_xy: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(pixel_xy, vec2<f32>(0.06711056, 0.00583715)))) * 6.2831853;
}

fn sample_csm_cascade_pcss(
    cascade_idx: u32,
    world_pos: vec3<f32>,
    wp_dx: vec3<f32>,
    wp_dy: vec3<f32>,
    pixel_xy: vec2<f32>,
    normal: vec3<f32>,
    light: vec3<f32>
) -> f32 {
    let m = sun_shadow.light_view_projection[cascade_idx];
    let texel = sun_shadow.params.y;
    let ndotl = max(dot(normal, light), 0.0);
    let inv_half_extent = max(length(vec3<f32>(m[0].x, m[1].x, m[2].x)), 1e-4);
    let world_texel = (2.0 * texel) / inv_half_extent;
    let normal_offset = normal * (world_texel * (0.75 + 1.85 * (1.0 - ndotl)));
    let clip = m * vec4<f32>(world_pos + normal_offset, 1.0);
    if (clip.w <= 0.0) {
        return 1.0;
    }
    let recv = shadow_receiver_coordinates(clip);
    if (recv.z < 0.0 || recv.z > 1.0 || any(recv.xy < vec2<f32>(0.0)) || any(recv.xy > vec2<f32>(1.0))) {
        return 1.0;
    }
    let d_clip_x = (m * vec4<f32>(wp_dx, 0.0)).xyz;
    let d_clip_y = (m * vec4<f32>(wp_dy, 0.0)).xyz;
    let d_recv_x = vec3<f32>(d_clip_x.x * 0.5, -d_clip_x.y * 0.5, d_clip_x.z);
    let d_recv_y = vec3<f32>(d_clip_y.x * 0.5, -d_clip_y.y * 0.5, d_clip_y.z);
    let plane = shadow_receiver_gradient(d_recv_x, d_recv_y, texel, sun_shadow.params.z);
    let rot_angle = shadow_ign_angle(pixel_xy);
    let layer = i32(cascade_idx);

    let cascade_scale = 1.0 / (1.0 + f32(cascade_idx) * 0.65);
    let filter_radius = max(1.4, 3.4 * cascade_scale) * texel;
    var visibility = 0.0;
    for (var i = 0u; i < 8u; i = i + 1u) {
        let r = sqrt((f32(i) + 0.5) / 8.0) * filter_radius;
        let theta = f32(i) * 2.3999632 + rot_angle;
        let s_uv = clamp(recv.xy + vec2<f32>(cos(theta), sin(theta)) * r, vec2<f32>(0.0), vec2<f32>(1.0));
        let tap = (s_uv - recv.xy) / texel;
        let cmp = shadow_receiver_compare_depth(
            recv.z, plane, tap, fract(s_uv / texel - vec2<f32>(0.5)), ndotl, sun_shadow.params.z
        );
        visibility += textureSampleCompareLevel(sun_shadow_csm, sun_shadow_sampler, s_uv, layer, cmp);
    }
    return visibility * 0.125;
}

fn cascaded_shadow_visibility(
    world_pos: vec3<f32>,
    wp_dx: vec3<f32>,
    wp_dy: vec3<f32>,
    camera_depth: f32,
    pixel_xy: vec2<f32>,
    normal: vec3<f32>,
    light: vec3<f32>
) -> f32 {
    if (sun_shadow.params.x < 0.5) {
        return 1.0;
    }
    let active_cascades = clamp(u32(round(local_shadow_uniform.sun_extra.x)), 1u, 4u);
    let band_frac = clamp(sun_shadow.params.w, 0.02, 0.45);
    let d = max(camera_depth, 0.0);
    var prev_split = max(local_shadow_uniform.sun_extra.z, 0.05);
    var c0 = active_cascades - 1u;
    var c1 = c0;
    var blend = 0.0;
    for (var i = 0u; i < 4u; i = i + 1u) {
        if (i >= active_cascades) { break; }
        var split_end = sun_shadow.cascade_splits.w;
        if (i == 0u) { split_end = sun_shadow.cascade_splits.x; }
        else if (i == 1u) { split_end = sun_shadow.cascade_splits.y; }
        else if (i == 2u) { split_end = sun_shadow.cascade_splits.z; }
        if (d <= split_end || i + 1u == active_cascades) {
            c0 = i;
            c1 = i;
            if (i + 1u < active_cascades) {
                let span = max(split_end - prev_split, 1e-3);
                let band_start = split_end - span * band_frac;
                if (d > band_start) {
                    let t = clamp((d - band_start) / (span * band_frac), 0.0, 1.0);
                    blend = t * t * (3.0 - 2.0 * t);
                    c1 = i + 1u;
                }
            }
            break;
        }
        prev_split = split_end;
    }
    let vis0 = sample_csm_cascade_pcss(c0, world_pos, wp_dx, wp_dy, pixel_xy, normal, light);
    if (c1 == c0 || blend <= 1e-4) {
        return vis0;
    }
    let vis1 = sample_csm_cascade_pcss(c1, world_pos, wp_dx, wp_dy, pixel_xy, normal, light);
    return mix(vis0, vis1, blend);
}

fn eval_ggx_brdf_radiance(
    n: vec3<f32>,
    view_dir: vec3<f32>,
    light_dir: vec3<f32>,
    base: vec3<f32>,
    metallic: f32,
    roughness: f32,
    f0: vec3<f32>,
    ndotv: f32
) -> vec3<f32> {
    let ndotl = max(dot(n, light_dir), 0.0);
    if (ndotl <= 1e-5) {
        return vec3<f32>(0.0);
    }
    let h = normalize(light_dir + view_dir + vec3<f32>(0.0, 0.0, 1e-8));
    let ndoth = max(dot(n, h), 0.0);
    let vdoth = max(dot(view_dir, h), 0.0);
    let a = roughness * roughness;
    let a2 = a * a;
    let denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
    let d_ggx = a2 / max(PI_SLAB * denom * denom, 1e-6);
    let k = (roughness + 1.0) * (roughness + 1.0) * 0.125;
    let g_v = ndotv / (ndotv * (1.0 - k) + k);
    let g_l = ndotl / (ndotl * (1.0 - k) + k);
    let f = f0 + (vec3<f32>(1.0) - f0) * pow(1.0 - vdoth, 5.0);
    let spec = d_ggx * g_v * g_l * f / max(4.0 * ndotv * ndotl, 1e-4);
    let diff = (vec3<f32>(1.0) - f) * base * ((1.0 - metallic) / PI_SLAB);
    return (diff + spec) * ndotl;
}

// Band 3 far-horizon SGGX anisotropic microflake canopy BRDF + Nilson-Kuusk gap factor.
fn eval_sggx_canopy_radiance(
    n: vec3<f32>,
    view_dir: vec3<f32>,
    light_dir: vec3<f32>,
    base: vec3<f32>,
    sun_int: f32,
    sun_vis: f32
) -> vec3<f32> {
    let h = normalize(view_dir + light_dir + vec3<f32>(0.0, 1e-6, 0.0));
    let sv2 = 0.22 * 0.22;
    let st2 = 0.62 * 0.62;
    let t = vec3<f32>(0.0, 1.0, 0.0);
    let th = dot(t, h);
    let quad = (th * th) / sv2 + max(1.0 - th * th, 0.0) / st2;
    let det_sqrt = sqrt(sv2 * st2 * st2);
    let d_sggx = 1.0 / max(PI_SLAB * det_sqrt * quad * quad, 1e-4);
    let tv = dot(t, view_dir);
    let tl = dot(t, light_dir);
    let sigma_v = sqrt(max(sv2 * tv * tv + st2 * (1.0 - tv * tv), 1e-4));
    let sigma_l = sqrt(max(sv2 * tl * tl + st2 * (1.0 - tl * tl), 1e-4));
    let g_smith = 1.0 / max(sigma_v + sigma_l, 1e-3);
    let cos_d = max(dot(light_dir, h), 0.0);
    let f_wax = 0.04 + 0.96 * pow(1.0 - cos_d, 5.0);
    let spec = (d_sggx * f_wax * g_smith) * 0.18;
    let ndotl = max(dot(n, light_dir), 0.0);
    let wrap_diff = max((dot(n, light_dir) + 0.35) / 1.35, 0.0);
    let gap = exp(-0.5 * 0.82 * 2.2 / max(abs(view_dir.y), 0.25));
    let diff = base * (1.0 / PI_SLAB) * mix(wrap_diff, ndotl, 0.5) * (1.0 - 0.18 * gap);
    return (diff + vec3<f32>(spec)) * (sun_int * sun_vis);
}

fn apply_atmosphere(color: vec3<f32>, world_pos: vec3<f32>, sun_dir: vec3<f32>) -> vec3<f32> {
    let density = atmosphere.fog_color_density.w;
    if (density <= 0.0) {
        return color;
    }
    let eye = camera._padding0.yzw;
    let to_frag = world_pos - eye;
    let dist = length(to_frag);
    let view_dir = to_frag / max(dist, 1e-5);
    let height_falloff = atmosphere.height.y;
    let base_y = atmosphere.height.x;
    let avg_y = max(0.5 * (eye.y + world_pos.y) - base_y, 0.0);
    let height_atten = exp(-height_falloff * avg_y);
    let fog_factor = clamp(1.0 - exp(-density * dist * height_atten), 0.0, 0.92);
    let sun_scatter = pow(max(dot(view_dir, sun_dir), 0.0), 6.0);
    let fog_col = atmosphere.fog_color_density.rgb + vec3<f32>(0.26, 0.20, 0.11) * (sun_scatter * 0.45);
    return mix(color, fog_col, fog_factor);
}

fn ctz32(x_in: u32) -> u32 {
    var x = x_in;
    var n = 0u;
    if ((x & 0xFFFFu) == 0u) { n = n + 16u; x = x >> 16u; }
    if ((x & 0x00FFu) == 0u) { n = n + 8u; x = x >> 8u; }
    if ((x & 0x000Fu) == 0u) { n = n + 4u; x = x >> 4u; }
    if ((x & 0x0003u) == 0u) { n = n + 2u; x = x >> 2u; }
    if ((x & 0x0001u) == 0u) { n = n + 1u; }
    return n;
}

fn evaluate_clustered_lights_slab(
    clip_pos: vec4<f32>,
    world_pos: vec3<f32>,
    n: vec3<f32>,
    view_dir: vec3<f32>,
    base: vec3<f32>,
    metallic: f32,
    roughness: f32,
    f0: vec3<f32>,
    ndotv: f32
) -> vec3<f32> {
    let total_lights = min(scene_lights.grid_and_count.w, 128u);
    if (total_lights == 0u) {
        return vec3<f32>(0.0);
    }
    let vp_w = max(scene_lights.view_bounds.x, 1.0);
    let vp_h = max(scene_lights.view_bounds.y, 1.0);
    let z_near = max(scene_lights.view_bounds.z, 0.01);
    let z_far = max(scene_lights.view_bounds.w, z_near + 1.0);
    let view_pos = (scene_lights.view_matrix * vec4<f32>(world_pos, 1.0)).xyz;
    let lin_z = clamp(-view_pos.z, z_near, z_far);
    let gx = scene_lights.grid_and_count.x;
    let gy = scene_lights.grid_and_count.y;
    let gz = scene_lights.grid_and_count.z;
    let tx = min(u32(clamp(clip_pos.x / vp_w, 0.0, 0.9999) * f32(gx)), gx - 1u);
    let ty = min(u32(clamp(clip_pos.y / vp_h, 0.0, 0.9999) * f32(gy)), gy - 1u);
    let slice_f = (log(lin_z / z_near) / max(log(z_far / z_near), 1e-4)) * f32(gz);
    let tz = min(u32(clamp(slice_f, 0.0, f32(gz) - 0.001)), gz - 1u);
    let cluster_idx = min(tz * (gx * gy) + ty * gx + tx, 1023u);
    let mask_vec = cluster_masks.masks[cluster_idx];
    var accum = vec3<f32>(0.0);
    for (var w = 0u; w < 4u; w = w + 1u) {
        var bits = mask_vec.x;
        if (w == 1u) { bits = mask_vec.y; }
        else if (w == 2u) { bits = mask_vec.z; }
        else if (w == 3u) { bits = mask_vec.w; }
        while (bits != 0u) {
            let bit_idx = ctz32(bits);
            bits = bits & (bits - 1u);
            let light_idx = w * 32u + bit_idx;
            if (light_idx >= total_lights) { break; }
            let lgt = scene_lights.lights[light_idx];
            let ltype = u32(round(lgt.direction_type.w));
            let rad_color = lgt.color_intensity.rgb * max(lgt.color_intensity.w, 0.0);
            if (ltype == 0u) {
                let l_dir = normalize(-lgt.direction_type.xyz + vec3<f32>(0.0, 1e-6, 0.0));
                accum += eval_ggx_brdf_radiance(n, view_dir, l_dir, base, metallic, roughness, f0, ndotv) * rad_color;
            } else {
                let to_l = lgt.position_radius.xyz - world_pos;
                let dist2 = dot(to_l, to_l);
                let radius = max(lgt.position_radius.w, 0.05);
                if (dist2 >= radius * radius) { continue; }
                let dist = sqrt(max(dist2, 1e-6));
                let l_dir = to_l / dist;
                let ratio = dist / radius;
                let win = clamp(1.0 - ratio * ratio * ratio * ratio, 0.0, 1.0);
                var atten = (win * win) / (dist2 + 1.0);
                if (ltype == 2u) {
                    let spot_dir = normalize(lgt.direction_type.xyz + vec3<f32>(0.0, -1e-6, 0.0));
                    let cos_theta = dot(-l_dir, spot_dir);
                    let cos_outer = lgt.shape_or_cone.y;
                    let cos_inner = max(lgt.shape_or_cone.x, cos_outer + 1e-4);
                    let cone = clamp((cos_theta - cos_outer) / (cos_inner - cos_outer), 0.0, 1.0);
                    atten *= cone * cone;
                }
                if (atten > 1e-5) {
                    accum += eval_ggx_brdf_radiance(n, view_dir, l_dir, base, metallic, roughness, f0, ndotv) * (rad_color * atten);
                }
            }
        }
    }
    return accum;
}

@vertex
fn vertex_main(
    @location(0) pos_uvx: vec4<f32>,
    @location(1) norm_uvy: vec4<f32>,
    @location(2) tangent: vec4<f32>,
    @location(3) color: vec4<f32>,
    @location(4) inst_m0: vec4<f32>,
    @location(5) inst_m1: vec4<f32>,
    @location(6) inst_m2: vec4<f32>,
    @location(7) inst_tint_lod: vec4<f32>,
    @location(8) inst_pbr_flags: vec4<f32>,
    @location(9) inst_extra: vec4<f32>,
) -> VertexOut {
    let local_pos = pos_uvx.xyz;
    let uv = vec2<f32>(pos_uvx.w, norm_uvy.w);
    let local_n = norm_uvy.xyz;

    // Affine world transform from per-instance rows.
    var world_pos = vec3<f32>(
        dot(inst_m0.xyz, local_pos) + inst_m0.w,
        dot(inst_m1.xyz, local_pos) + inst_m1.w,
        dot(inst_m2.xyz, local_pos) + inst_m2.w,
    );

    // Hierarchical branch-to-leaf wind sway for foliage cards & impostors.
    let wind_strength = inst_pbr_flags.w;
    if (wind_strength > 0.001) {
        let t = wind.time_and_params.x;
        let gust_freq = max(wind.wind_dir_speed.w, 0.25);
        let phase = inst_extra.z + world_pos.x * 0.28 + world_pos.z * 0.21;
        let height_w = clamp(max(local_pos.y, 0.0) * 0.35, 0.0, 1.6);
        let macro_sway = sin(t * gust_freq + phase) * 0.65 + sin(t * gust_freq * 2.13 + phase * 1.7) * 0.35;
        let leaf_flutter = sin(t * 5.8 + dot(local_pos, vec3<f32>(7.3, 11.1, 9.7)) + phase) * 0.045;
        let disp = wind.wind_dir_speed.xyz * (macro_sway * height_w * wind_strength * 0.18)
            + vec3<f32>(leaf_flutter, leaf_flutter * 0.5, -leaf_flutter) * wind_strength;
        world_pos += disp;
    }

    let raw_n = vec3<f32>(
        dot(inst_m0.xyz, local_n),
        dot(inst_m1.xyz, local_n),
        dot(inst_m2.xyz, local_n),
    );
    let world_n = normalize(select(vec3<f32>(0.0, 1.0, 0.0), raw_n, dot(raw_n, raw_n) > 1e-8));
    let raw_t = vec3<f32>(
        dot(inst_m0.xyz, tangent.xyz),
        dot(inst_m1.xyz, tangent.xyz),
        dot(inst_m2.xyz, tangent.xyz),
    );
    let world_t = normalize(select(vec3<f32>(1.0, 0.0, 0.0), raw_t, dot(raw_t, raw_t) > 1e-8));

    let eye = camera._padding0.yzw;
    let fwd = vec3<f32>(
        -sin(camera.yaw) * cos(camera.pitch),
        -sin(camera.pitch),
        -cos(camera.yaw) * cos(camera.pitch),
    );
    var out: VertexOut;
    out.clip_position = camera.view_projection * vec4<f32>(world_pos, 1.0);
    out.world_position = world_pos;
    out.world_normal = world_n;
    out.world_tangent = vec4<f32>(world_t, select(1.0, tangent.w, abs(tangent.w) > 0.5));
    out.uv = uv;
    out.vertex_color = color;
    out.tint_lod = inst_tint_lod;
    out.pbr_flags = inst_pbr_flags;
    out.extra = inst_extra;
    out.camera_depth = max(dot(world_pos - eye, fwd), 0.0);
    return out;
}

@fragment
fn fragment_main(input: VertexOut, @builtin(front_facing) front_facing: bool) -> @location(0) vec4<f32> {
    let wp_dx = dpdx(input.world_position);
    let wp_dy = dpdy(input.world_position);
    let shading_mode = u32(round(max(input.extra.y, 0.0)));
    let tex_layer = i32(round(max(input.extra.x, 0.0)));
    let lod_tier = input.tint_lod.w;

    let to_eye = camera._padding0.yzw - input.world_position;
    let view_dir = normalize(select(vec3<f32>(0.0, 0.0, 1.0), to_eye, dot(to_eye, to_eye) > 1e-12));

    var geo_n = normalize(input.world_normal);
    if ((shading_mode == 1u || shading_mode == 2u) && !front_facing) {
        geo_n = -geo_n;
    }
    let t_ortho = normalize(input.world_tangent.xyz - geo_n * dot(input.world_tangent.xyz, geo_n) + vec3<f32>(1e-5, 0.0, 0.0));
    let bitangent = cross(geo_n, t_ortho) * input.world_tangent.w;

    // Band 2 parallax UV shift along tangent-space view ray.
    var sample_uv = input.uv;
    if (shading_mode == 2u) {
        let view_ts = vec3<f32>(dot(view_dir, t_ortho), dot(view_dir, bitangent), max(abs(dot(view_dir, geo_n)), 0.25));
        let depth_hint = clamp(input.vertex_color.a, 0.0, 1.0);
        sample_uv = clamp(input.uv + (view_ts.xy / view_ts.z) * ((0.5 - depth_hint) * 0.055), vec2<f32>(0.002), vec2<f32>(0.998));
    }

    let tex_albedo = textureSampleLevel(slab_albedo_array, slab_sampler, sample_uv, tex_layer, 0.0);
    let tex_norm = textureSampleLevel(slab_normal_array, slab_sampler, sample_uv, tex_layer, 0.0).xyz * 2.0 - vec3<f32>(1.0);
    let alpha_cutoff = input.pbr_flags.z;
    if (alpha_cutoff > 0.01 && tex_albedo.a < alpha_cutoff) {
        discard;
    }

    var base = clamp(tex_albedo.rgb * input.vertex_color.rgb * input.tint_lod.rgb, vec3<f32>(0.0), vec3<f32>(2.0));
    let roughness = clamp(input.pbr_flags.x, 0.06, 1.0);
    let metallic = clamp(input.pbr_flags.y, 0.0, 1.0);
    let translucency = clamp(input.extra.w, 0.0, 1.0);

    var mapped_n = normalize(t_ortho * tex_norm.x + bitangent * tex_norm.y + geo_n * max(tex_norm.z, 0.25));
    if (shading_mode == 2u) {
        // Synthesize 3D spherical crown dome normal for Band 2 parallax impostors so mid-valley
        // canopies receive directional sunlit crown relief & cool lower-hemisphere bounce.
        let s_xy = clamp((sample_uv - vec2<f32>(0.5, 0.44)) * vec2<f32>(2.1, 2.2), vec2<f32>(-0.95), vec2<f32>(0.95));
        let s_z = sqrt(max(1.0 - dot(s_xy, s_xy), 0.14));
        let dome_n = normalize(t_ortho * s_xy.x + vec3<f32>(0.0, -s_xy.y, 0.0) + geo_n * s_z);
        mapped_n = normalize(mix(dome_n, mapped_n, 0.48));
        let crown_lift = smoothstep(0.82, 0.15, sample_uv.y);
        base *= mix(vec3<f32>(0.78, 0.84, 0.78), vec3<f32>(1.24, 1.20, 0.98), crown_lift);
    } else if (shading_mode == 3u) {
        // Band 3 SGGX anisotropic microflake far-horizon canopy reflectance (continuous foliage
        // volume without sampling transparent gaps from alpha-tested leaf-card layers).
        let wp = input.world_position;
        let cluster = 0.5 + 0.5 * sin(wp.x * 7.5 + wp.z * 5.2) * cos(wp.y * 8.4 - wp.x * 4.3);
        let micro = 0.5 + 0.5 * sin(wp.x * 19.0 - wp.y * 15.0 + wp.z * 17.0);
        let canopy_up = smoothstep(-0.35, 0.85, geo_n.y);
        let deep_sage = vec3<f32>(0.055, 0.135, 0.048);
        let sunlit_olive = vec3<f32>(0.185, 0.305, 0.088);
        let sggx_col = mix(
            deep_sage,
            sunlit_olive,
            clamp(0.32 + 0.48 * canopy_up + 0.14 * cluster + 0.08 * micro, 0.0, 1.0),
        );
        base = clamp(sggx_col * input.tint_lod.rgb, vec3<f32>(0.0), vec3<f32>(2.0));
        mapped_n = normalize(mix(geo_n, vec3<f32>(0.0, 1.0, 0.0), 0.18));
    }
    // Soft spherical canopy normal blend for natural leaf-card shading.
    let n = select(mapped_n, normalize(mix(mapped_n, vec3<f32>(0.0, 1.0, 0.0), 0.22)), shading_mode == 1u || shading_mode == 2u);

    var sun_dir = vec3<f32>(camera._padding1.w, camera._padding2.x, camera._padding2.y);
    if (dot(sun_dir, sun_dir) < 0.01) {
        sun_dir = vec3<f32>(0.45, 0.8, 0.55);
    }
    let key = normalize(sun_dir);
    let sun_int = camera._padding2.z;
    let amb_int = camera._padding2.w;
    let ndotv = max(dot(n, view_dir), 1e-4);

    let csm_visibility = cascaded_shadow_visibility(
        input.world_position,
        wp_dx,
        wp_dy,
        input.camera_depth,
        input.clip_position.xy,
        n,
        key
    );
    let gtao = screen_space_gtao_sample(input.clip_position, n, input.camera_depth);
    let ambient_visibility = gtao.visibility;
    let sun_visibility = select(
        min(csm_visibility, gtao.contact_shadow),
        csm_visibility,
        shading_mode == 1u || shading_mode == 2u || shading_mode == 3u
    );

    // Diagnostic AOV modes including WP-SOTA-10 LodHeatmap (7u).
    let aov_mode = u32(round(max(observer._padding0.y, 0.0)));
    if (aov_mode == 1u) {
        return vec4<f32>(clamp(base, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
    }
    if (aov_mode == 2u) {
        return vec4<f32>(clamp(n * 0.5 + vec3<f32>(0.5), vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
    }
    if (aov_mode == 3u) {
        return vec4<f32>(ambient_visibility, roughness, metallic, 1.0);
    }
    if (aov_mode == 4u) {
        return vec4<f32>(vec3<f32>(clamp(ambient_visibility, 0.0, 1.0)), 1.0);
    }
    if (aov_mode == 5u) {
        return vec4<f32>(vec3<f32>(clamp(sun_visibility, 0.0, 1.0)), 1.0);
    }
    if (aov_mode == 7u) {
        // LOD0 = bright green, LOD1 = chartreuse, Band2 Impostor = gold, Band3 SGGX = cobalt blue.
        var lod_col = vec3<f32>(0.16, 0.52, 0.98);
        if (lod_tier < 0.5) {
            lod_col = vec3<f32>(0.14, 0.86, 0.28);
        } else if (lod_tier < 1.5) {
            lod_col = vec3<f32>(0.64, 0.90, 0.16);
        } else if (lod_tier < 2.5) {
            lod_col = vec3<f32>(0.98, 0.74, 0.12);
        }
        return vec4<f32>(lod_col, 1.0);
    }

    let f0 = mix(vec3<f32>(0.04), base, metallic);
    let fresnel_env = f0 + (max(vec3<f32>(1.0 - roughness), f0) - f0) * pow(1.0 - ndotv, 5.0);
    let k_d_ibl = max(vec3<f32>(1.0) - fresnel_env, vec3<f32>(0.0)) * (1.0 - metallic);
    let irradiance_n = textureSampleLevel(ibl_irradiance_cube, ibl_sampler, n, 0.0).rgb;
    let irradiance_bent = textureSampleLevel(ibl_irradiance_cube, ibl_sampler, gtao.bent_normal, 0.0).rgb;
    let multi_bounce_ao = gtao_multi_bounce(ambient_visibility, base);
    let irradiance_effective = min(irradiance_bent * multi_bounce_ao, irradiance_n);
    let canopy_inner_ao = select(1.0, mix(0.48, 1.0, smoothstep(-0.3, 0.75, n.y)), shading_mode >= 1u);
    let ambient = k_d_ibl * base * irradiance_effective * (max(amb_int, 0.0) * 1.15 * canopy_inner_ao);

    let refl_dir = reflect(-view_dir, n);
    let prefiltered_spec = textureSampleLevel(ibl_specular_cube, ibl_sampler, refl_dir, roughness * 4.0).rgb;
    let brdf = textureSampleLevel(
        ibl_brdf_lut,
        ibl_sampler,
        vec2<f32>(clamp(ndotv, 0.001, 0.999), clamp(roughness, 0.04, 0.999)),
        0.0
    ).rg;
    let ibl_spec_gain = clamp(max(amb_int, 0.0) * 2.5 + max(sun_int, 0.0) * 0.25, 0.0, 1.0);
    let spec_occlusion = clamp(
        pow(ndotv + ambient_visibility, exp2(-16.0 * roughness - 1.0)) - 1.0 + ambient_visibility,
        0.0,
        1.0
    );
    let spec_fresnel = f0 * brdf.x + vec3<f32>(brdf.y);
    let foliage_spec_atten = select(1.0, 0.16, shading_mode >= 1u);
    let sky_spec = prefiltered_spec * spec_fresnel * (ibl_spec_gain * spec_occlusion * foliage_spec_atten);

    if (aov_mode == 6u) {
        return vec4<f32>(clamp(ambient + sky_spec, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
    }

    var direct_sun = eval_ggx_brdf_radiance(n, view_dir, key, base, metallic, roughness, f0, ndotv)
        * (sun_int * sun_visibility);
    if (shading_mode == 3u) {
        direct_sun = eval_sggx_canopy_radiance(n, view_dir, key, base, sun_int, sun_visibility);
    }

    // PROSPECT-D backlit chlorophyll translucency for leaf cards, impostors, and far canopies.
    var foliage_scatter = vec3<f32>(0.0);
    if (translucency > 0.01) {
        let back_l = max(dot(view_dir, -key), 0.0);
        let ndotl_s = max(dot(n, key), 0.0);
        let leaf_path = 0.42 / max(ndotv, 0.28);
        let prospect_tau4 = exp(-vec4<f32>(3.40, 0.48, 1.75, 3.10) * leaf_path);
        let trans_phase = pow(back_l, 2.4) * (0.42 + 0.58 * (1.0 - ndotl_s)) + 0.18 * (1.0 - ndotl_s);
        let rad4 = prospect_tau4 * (trans_phase * 0.65);
        let tristim = vec3<f32>(
            dot(rad4, vec4<f32>(0.08, 0.34, 0.46, 0.16)),
            dot(rad4, vec4<f32>(0.06, 0.72, 0.20, 0.02)),
            dot(rad4, vec4<f32>(0.36, 0.10, 0.02, 0.00))
        );
        foliage_scatter = base * tristim * (translucency * wind.time_and_params.z * 1.45 * sun_int * (0.32 + 0.68 * sun_visibility));
    }

    let local_direct = evaluate_clustered_lights_slab(
        input.clip_position,
        input.world_position,
        n,
        view_dir,
        base,
        metallic,
        roughness,
        f0,
        ndotv
    );

    let col = ambient + sky_spec + direct_sun + foliage_scatter + local_direct;
    return vec4<f32>(apply_atmosphere(col, input.world_position, key), 1.0);
}
