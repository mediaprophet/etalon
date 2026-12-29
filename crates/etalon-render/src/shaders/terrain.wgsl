// Copyright (c) 2026 Timothy Charles Holborn. Licensed under CC BY-NC-ND 4.0
// Multi-layer height-blended PBR terrain splatting with automatic world-space triplanar cliff
// projection, shoreline wetness modulation, and projected world-space decals (WP-SOTA-09).
//
// Shares @group(0) (PortalGpu frame bind group) and @group(1) (model transform) with mesh.wgsl.
// Total WebGL2 combined texture units: 11 (<= 14 budget), zero storage buffers.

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

struct TerrainLayerParams {
    scale_and_height: vec4<f32>,   // uv_scale, height_contrast, height_bias, triplanar_strength
    tint_and_roughness: vec4<f32>, // tint.rgb, roughness_scale
};

struct TerrainDecal {
    center_and_radius_x: vec4<f32>, // world.xyz, half_extent_x
    axis_and_radius_z: vec4<f32>,   // cos_yaw, sin_yaw, half_extent_z, half_height_y
    color_and_opacity: vec4<f32>,   // albedo.rgb, opacity
    material_and_shape: vec4<f32>,  // target_roughness, normal_flatten, shape(0=disk,1=box), edge_softness
};

struct TerrainUniform {
    params0: vec4<f32>,      // layer_count, height_blend_depth, cliff_slope_start_cos, cliff_slope_end_cos
    params1: vec4<f32>,      // cliff_layer_index, water_level_y, wet_band_height, wetness_enabled
    params2: vec4<f32>,      // wet_albedo_scale, wet_roughness, decal_count, triplanar_sharpness
    world_bounds: vec4<f32>, // min_x, min_z, inv_size_x, inv_size_z
    layers: array<TerrainLayerParams, 8>,
    decals: array<TerrainDecal, 16>,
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

@group(1) @binding(0) var<uniform> model: mat4x4<f32>;

@group(2) @binding(0) var<uniform> terrain: TerrainUniform;
@group(2) @binding(1) var terrain_albedo_array: texture_2d_array<f32>;
@group(2) @binding(2) var terrain_normal_array: texture_2d_array<f32>;
@group(2) @binding(3) var terrain_orm_array: texture_2d_array<f32>;
@group(2) @binding(4) var terrain_splat_array: texture_2d_array<f32>;
@group(2) @binding(5) var terrain_repeat_sampler: sampler;
@group(2) @binding(6) var terrain_splat_sampler: sampler;

const AODEPTH_LOG1P_BA16: f32 = 1.0;

struct VertexOut {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) world_position: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) splat_uv: vec2<f32>,
    @location(3) camera_depth: f32,
};

struct LayerSample {
    albedo: vec3<f32>,
    height: f32,
    surf_grad: vec3<f32>,
    orm: vec3<f32>,
};

struct GtaoSample {
    visibility: f32,
    bent_normal: vec3<f32>,
    contact_shadow: f32,
};

@vertex
fn vertex_main(
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
) -> VertexOut {
    let world = (model * vec4<f32>(position, 1.0)).xyz;
    let n_mat = mat3x3<f32>(model[0].xyz, model[1].xyz, model[2].xyz);
    let world_n = tsg_safe_normalize(n_mat * normal);
    let forward = vec3<f32>(
        -sin(camera.yaw) * cos(camera.pitch),
        -sin(camera.pitch),
        -cos(camera.yaw) * cos(camera.pitch)
    );
    var out: VertexOut;
    out.clip_position = camera.view_projection * vec4<f32>(world, 1.0);
    out.world_position = world;
    out.world_normal = world_n;
    out.splat_uv = uv;
    out.camera_depth = max(dot(world - camera._padding0.yzw, forward), 0.0);
    return out;
}

fn unpack_tangent_normal(rgba: vec4<f32>) -> vec3<f32> {
    let xy = rgba.xy * 2.0 - vec2<f32>(1.0);
    let z = sqrt(max(1.0 - dot(xy, xy), 0.01));
    return normalize(vec3<f32>(xy, z));
}

// Ben Golus / Whiteout world-space normal blending for planar XZ projection.
fn whiteout_world_normal_y(t_y: vec3<f32>, geo_n: vec3<f32>) -> vec3<f32> {
    let n_xz = vec2<f32>(t_y.x + geo_n.x, t_y.y + geo_n.z);
    return normalize(vec3<f32>(n_xz.x, abs(t_y.z) * geo_n.y, n_xz.y));
}

// Samples one terrain layer with optional stochastic hex-tiling on planar XZ,
// automatic triplanar cliff projection, and Mikkelsen surface-gradient normals.
fn sample_terrain_layer(
    layer_idx: u32,
    world_pos: vec3<f32>,
    wp_dx: vec3<f32>,
    wp_dy: vec3<f32>,
    geo_n: vec3<f32>,
    tri_weights: vec3<f32>,
    use_triplanar: f32,
    use_hex: bool
) -> LayerSample {
    let lp = terrain.layers[layer_idx];
    let scale = max(lp.scale_and_height.x, 0.01);
    let li = i32(layer_idx);

    let uv_y = world_pos.xz * scale;
    let ddx_y = wp_dx.xz * scale;
    let ddy_y = wp_dy.xz * scale;

    var alb_y = vec4<f32>(0.0);
    var orm_y = vec3<f32>(0.0);
    var sg_y = vec3<f32>(0.0);

    if (use_hex && use_triplanar < 0.5) {
        let ht = hex_tile_weights_and_uvs(uv_y, layer_idx * 1973u + 17u);
        let ddx0 = tsg_rot2(ddx_y, ht.rot0);
        let ddy0 = tsg_rot2(ddy_y, ht.rot0);
        let ddx1 = tsg_rot2(ddx_y, ht.rot1);
        let ddy1 = tsg_rot2(ddy_y, ht.rot1);
        let ddx2 = tsg_rot2(ddx_y, ht.rot2);
        let ddy2 = tsg_rot2(ddy_y, ht.rot2);

        let a0 = textureSampleGrad(terrain_albedo_array, terrain_repeat_sampler, ht.uv0, li, ddx0, ddy0);
        let a1 = textureSampleGrad(terrain_albedo_array, terrain_repeat_sampler, ht.uv1, li, ddx1, ddy1);
        let a2 = textureSampleGrad(terrain_albedo_array, terrain_repeat_sampler, ht.uv2, li, ddx2, ddy2);

        let o0 = textureSampleGrad(terrain_orm_array, terrain_repeat_sampler, ht.uv0, li, ddx0, ddy0).rgb;
        let o1 = textureSampleGrad(terrain_orm_array, terrain_repeat_sampler, ht.uv1, li, ddx1, ddy1).rgb;
        let o2 = textureSampleGrad(terrain_orm_array, terrain_repeat_sampler, ht.uv2, li, ddx2, ddy2).rgb;

        let n0 = unpack_tangent_normal(textureSampleGrad(terrain_normal_array, terrain_repeat_sampler, ht.uv0, li, ddx0, ddy0));
        let n1 = unpack_tangent_normal(textureSampleGrad(terrain_normal_array, terrain_repeat_sampler, ht.uv1, li, ddx1, ddy1));
        let n2 = unpack_tangent_normal(textureSampleGrad(terrain_normal_array, terrain_repeat_sampler, ht.uv2, li, ddx2, ddy2));

        let g0 = surface_gradient_planar_y(vec3<f32>(tsg_unrot2(n0.xy, ht.rot0), n0.z), geo_n);
        let g1 = surface_gradient_planar_y(vec3<f32>(tsg_unrot2(n1.xy, ht.rot1), n1.z), geo_n);
        let g2 = surface_gradient_planar_y(vec3<f32>(tsg_unrot2(n2.xy, ht.rot2), n2.z), geo_n);

        alb_y = vec4<f32>(
            hex_variance_blend_vec3(a0.rgb, a1.rgb, a2.rgb, ht.weights),
            hex_variance_blend_f32(a0.a, a1.a, a2.a, ht.weights)
        );
        orm_y = hex_variance_blend_vec3(o0, o1, o2, ht.weights);
        sg_y = blend_surface_gradients(blend_surface_gradients(g0, ht.weights.x, g1, ht.weights.y), 1.0, g2, ht.weights.z);
    } else {
        alb_y = textureSampleGrad(terrain_albedo_array, terrain_repeat_sampler, uv_y, li, ddx_y, ddy_y);
        let nrm_y_t = unpack_tangent_normal(
            textureSampleGrad(terrain_normal_array, terrain_repeat_sampler, uv_y, li, ddx_y, ddy_y)
        );
        orm_y = textureSampleGrad(terrain_orm_array, terrain_repeat_sampler, uv_y, li, ddx_y, ddy_y).rgb;
        sg_y = surface_gradient_planar_y(nrm_y_t, geo_n);
    }

    var albedo_h = alb_y;
    var orm = orm_y;
    var surf_grad = sg_y;

    if (use_triplanar > 0.02) {
        let uv_x = world_pos.zy * scale;
        let ddx_x = wp_dx.zy * scale;
        let ddy_x = wp_dy.zy * scale;
        let alb_x = textureSampleGrad(terrain_albedo_array, terrain_repeat_sampler, uv_x, li, ddx_x, ddy_x);
        let nrm_x_t = unpack_tangent_normal(
            textureSampleGrad(terrain_normal_array, terrain_repeat_sampler, uv_x, li, ddx_x, ddy_x)
        );
        let orm_x = textureSampleGrad(terrain_orm_array, terrain_repeat_sampler, uv_x, li, ddx_x, ddy_x).rgb;
        let sg_x = surface_gradient_triplanar_x(nrm_x_t, geo_n);

        let uv_z = world_pos.xy * scale;
        let ddx_z = wp_dx.xy * scale;
        let ddy_z = wp_dy.xy * scale;
        let alb_z = textureSampleGrad(terrain_albedo_array, terrain_repeat_sampler, uv_z, li, ddx_z, ddy_z);
        let nrm_z_t = unpack_tangent_normal(
            textureSampleGrad(terrain_normal_array, terrain_repeat_sampler, uv_z, li, ddx_z, ddy_z)
        );
        let orm_z = textureSampleGrad(terrain_orm_array, terrain_repeat_sampler, uv_z, li, ddx_z, ddy_z).rgb;
        let sg_z = surface_gradient_triplanar_z(nrm_z_t, geo_n);

        let tri_alb = alb_x * tri_weights.x + alb_y * tri_weights.y + alb_z * tri_weights.z;
        let tri_orm = orm_x * tri_weights.x + orm_y * tri_weights.y + orm_z * tri_weights.z;
        let tri_sg = blend_surface_gradients(
            blend_surface_gradients(sg_x, tri_weights.x, sg_y, tri_weights.y),
            1.0,
            sg_z,
            tri_weights.z
        );

        albedo_h = mix(alb_y, tri_alb, use_triplanar);
        orm = mix(orm_y, tri_orm, use_triplanar);
        surf_grad = blend_surface_gradients(sg_y, 1.0 - use_triplanar, tri_sg, use_triplanar);
    }

    let tinted = albedo_h.rgb * lp.tint_and_roughness.rgb;
    let height = clamp(albedo_h.a * lp.scale_and_height.y + lp.scale_and_height.z, 0.0, 2.0);
    let scaled_orm = vec3<f32>(
        clamp(orm.x, 0.0, 1.0),
        clamp(orm.y * lp.tint_and_roughness.w, 0.045, 1.0),
        clamp(orm.z, 0.0, 1.0)
    );
    return LayerSample(tinted, height, surf_grad, scaled_orm);
}

fn decode_oct_normal(rg: vec2<f32>) -> vec3<f32> {
    let encoded = rg * 2.0 - vec2<f32>(1.0);
    var normal = vec3<f32>(encoded, 1.0 - abs(encoded.x) - abs(encoded.y));
    let fold = clamp(-normal.z, 0.0, 1.0);
    normal.x += select(-fold, fold, normal.x >= 0.0);
    normal.y += select(-fold, fold, normal.y >= 0.0);
    return normalize(normal);
}

fn gtao_multi_bounce(visibility: f32, albedo: vec3<f32>) -> vec3<f32> {
    let x = clamp(visibility, 0.0, 1.0);
    if (x >= 0.999) {
        return vec3<f32>(1.0);
    }
    let a = 2.0404 * albedo - vec3<f32>(0.3324);
    let b = -4.7951 * albedo + vec3<f32>(0.6417);
    let c = 2.7552 * albedo + vec3<f32>(0.6903);
    return clamp(x * ((x * a + b) * x + c), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn screen_space_gtao_sample(position: vec4<f32>, normal: vec3<f32>, depth: f32) -> GtaoSample {
    let n = tsg_safe_normalize(normal);
    if (dynamic_ao.params.w < 0.5 || dynamic_ao.camera_forward.w != AODEPTH_LOG1P_BA16) {
        return GtaoSample(1.0, n, 1.0);
    }
    let ao_position = position.xy * 0.5 - vec2<f32>(0.5);
    let base = vec2<i32>(floor(ao_position));
    let fraction = fract(ao_position);
    let dims = vec2<i32>(dynamic_ao.viewport.xy);
    var vis_total = 0.0;
    var cs_total = 0.0;
    var bent_total = vec3<f32>(0.0);
    var total_weight = 0.0;
    for (var y = 0; y < 2; y = y + 1) {
        for (var x = 0; x < 2; x = x + 1) {
            let coord = clamp(base + vec2<i32>(x, y), vec2<i32>(0), dims - vec2<i32>(1));
            let surface = textureLoad(dynamic_ao_surface, coord, 0);
            let depth_code = (u32(round(surface.b * 255.0)) << 8u)
                | u32(round(surface.a * 255.0));
            if (depth_code == 0u) { continue; }
            let stored_depth = exp2(f32(depth_code - 1u) * dynamic_ao.depth.y) - 1.0;
            let stored_normal = decode_oct_normal(surface.rg);
            let ao_texel = textureLoad(dynamic_ao_map, coord, 0);
            let wx = select(1.0 - fraction.x, fraction.x, x == 1);
            let wy = select(1.0 - fraction.y, fraction.y, y == 1);
            let bilateral = exp(-abs(stored_depth - depth) * 96.0)
                * pow(max(dot(n, stored_normal), 1.0e-6), 16.0);
            let weight = wx * wy * bilateral;
            vis_total += ao_texel.r * weight;
            cs_total += ao_texel.a * weight;
            bent_total += decode_oct_normal(ao_texel.gb) * weight;
            total_weight += weight;
        }
    }
    if (total_weight <= 1e-5) {
        return GtaoSample(1.0, n, 1.0);
    }
    let inv_w = 1.0 / total_weight;
    let vis = clamp(vis_total * inv_w, 0.0, 1.0);
    let cs = clamp(cs_total * inv_w, 0.0, 1.0);
    let bent_len2 = dot(bent_total, bent_total);
    let raw_bent = select(n, bent_total * inverseSqrt(max(bent_len2, 1e-6)), bent_len2 > 1e-6);
    let bent = tsg_safe_normalize(mix(n, raw_bent, 0.75));
    return GtaoSample(vis, bent, cs);
}

fn shadow_ign_angle(pixel_xy: vec2<f32>) -> f32 {
    let ign = fract(52.9829189 * fract(dot(pixel_xy, vec2<f32>(0.06711056, 0.00583715))));
    return ign * 6.283185307;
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

    let pcss_enabled = local_shadow_uniform.sun_extra.w > 0.5;
    if (!pcss_enabled) {
        var vis_fast = 0.0;
        let r_fast = 1.5 * texel;
        for (var i = 0u; i < 4u; i = i + 1u) {
            let r = sqrt((f32(i) + 0.5) / 4.0) * r_fast;
            let theta = f32(i) * 2.3999632 + rot_angle;
            let s_uv = clamp(recv.xy + vec2<f32>(cos(theta), sin(theta)) * r, vec2<f32>(0.0), vec2<f32>(1.0));
            let tap = (s_uv - recv.xy) / texel;
            let cmp = shadow_receiver_compare_depth(
                recv.z, plane, tap, fract(s_uv / texel - vec2<f32>(0.5)), ndotl, sun_shadow.params.z
            );
            vis_fast += textureSampleCompareLevel(sun_shadow_csm, sun_shadow_sampler, s_uv, layer, cmp);
        }
        return vis_fast * 0.25;
    }

    let cascade_scale = 1.0 / (1.0 + f32(cascade_idx) * 0.65);
    let grazing_scale = smoothstep(0.05, 0.45, ndotl);
    let filter_radius = max(1.5, 3.8 * cascade_scale * mix(0.4, 1.0, grazing_scale)) * texel;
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
    let d_ggx = a2 / max(3.14159265 * denom * denom, 1e-6);
    let k = (roughness + 1.0) * (roughness + 1.0) * 0.125;
    let g_v = ndotv / (ndotv * (1.0 - k) + k);
    let g_l = ndotl / (ndotl * (1.0 - k) + k);
    let f = f0 + (vec3<f32>(1.0) - f0) * pow(max(1.0 - vdoth, 1.0e-6), 5.0);
    let spec = d_ggx * g_v * g_l * f / max(4.0 * ndotv * ndotl, 1e-4);
    let diff = (vec3<f32>(1.0) - f) * base * ((1.0 - metallic) / 3.14159265);
    return (diff + spec) * ndotl;
}

fn sample_local_shadow_atlas(
    light_idx: u32,
    face_idx: u32,
    world_pos: vec3<f32>,
    normal: vec3<f32>,
    light_dir: vec3<f32>,
    pixel_xy: vec2<f32>
) -> f32 {
    let slot_count = min(u32(round(local_shadow_uniform.atlas_params.x)), 8u);
    var found = false;
    var found_idx = 0u;
    for (var s = 0u; s < 8u; s = s + 1u) {
        if (s >= slot_count) { break; }
        let lb = local_shadow_uniform.slots[s].light_and_bias_params;
        let c_light = u32(round(lb.x));
        let c_face = u32(round(lb.y));
        if (c_light == light_idx && c_face == face_idx) {
            found_idx = s;
            found = true;
            break;
        }
    }
    if (!found) {
        return 1.0;
    }
    let ndotl = max(dot(normal, light_dir), 0.0);
    let normal_bias = local_shadow_uniform.atlas_params.w * (1.0 + 1.5 * (1.0 - ndotl));
    let clip = local_shadow_uniform.slots[found_idx].light_view_projection * vec4<f32>(world_pos + normal * normal_bias, 1.0);
    if (clip.w <= 1e-5) {
        return 1.0;
    }
    let ndc = clip.xyz / clip.w;
    if (ndc.z < 0.0 || ndc.z > 1.0) {
        return 1.0;
    }
    let local_uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if (any(local_uv <= vec2<f32>(0.002)) || any(local_uv >= vec2<f32>(0.998))) {
        return 1.0;
    }
    let rect = local_shadow_uniform.slots[found_idx].atlas_uv_rect;
    let inv_atlas = local_shadow_uniform.atlas_params.y;
    let pcf_r = local_shadow_uniform.atlas_params.z * inv_atlas;
    let depth_bias = local_shadow_uniform.slots[found_idx].light_and_bias_params.z * (1.0 + 2.0 * (1.0 - ndotl));
    let cmp_z = clamp(ndc.z - depth_bias, 0.0, 1.0);
    let uv_min = rect.xy + vec2<f32>(inv_atlas * 1.5);
    let uv_max = rect.xy + rect.zw - vec2<f32>(inv_atlas * 1.5);
    let center_uv = rect.xy + local_uv * rect.zw;
    let rot = shadow_ign_angle(pixel_xy);
    var vis = 0.0;
    for (var i = 0u; i < 8u; i = i + 1u) {
        let r = sqrt((f32(i) + 0.5) / 8.0) * pcf_r;
        let theta = f32(i) * 2.3999632 + rot;
        let s_uv = clamp(center_uv + vec2<f32>(cos(theta), sin(theta)) * r, uv_min, uv_max);
        vis += textureSampleCompareLevel(local_shadow_atlas, sun_shadow_sampler, s_uv, cmp_z);
    }
    return vis * 0.125;
}

fn evaluate_clustered_lights(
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
    let light_count = min(scene_lights.grid_and_count.w, 128u);
    if (light_count == 0u) {
        return vec3<f32>(0.0);
    }
    let gx = max(scene_lights.grid_and_count.x, 1u);
    let gy = max(scene_lights.grid_and_count.y, 1u);
    let gz = max(scene_lights.grid_and_count.z, 1u);
    let vp_w = max(scene_lights.view_bounds.x, 1.0);
    let vp_h = max(scene_lights.view_bounds.y, 1.0);
    let z_near = max(scene_lights.view_bounds.z, 0.05);
    let z_far = max(scene_lights.view_bounds.w, z_near + 1.0);
    let view_pos = (scene_lights.view_matrix * vec4<f32>(world_pos, 1.0)).xyz;
    let view_z = clamp(-view_pos.z, z_near, z_far);
    let tx = min(u32(floor(clamp(clip_pos.x / vp_w, 0.0, 0.9999) * f32(gx))), gx - 1u);
    let ty = min(u32(floor(clamp(clip_pos.y / vp_h, 0.0, 0.9999) * f32(gy))), gy - 1u);
    let slice_f = log(view_z / z_near) / max(log(z_far / z_near), 1e-4) * f32(gz);
    let tz = min(u32(floor(clamp(slice_f, 0.0, f32(gz) - 0.0001))), gz - 1u);
    let cluster_idx = min(tz * (gx * gy) + ty * gx + tx, 1023u);
    let mask = cluster_masks.masks[cluster_idx];

    var accum = vec3<f32>(0.0);
    for (var w = 0u; w < 4u; w = w + 1u) {
        var bits = mask[w];
        while (bits != 0u) {
            let bit = ctz32(bits);
            bits = bits & (bits - 1u);
            let light_idx = w * 32u + bit;
            if (light_idx >= light_count) { break; }
            let light = scene_lights.lights[light_idx];
            let ltype = u32(round(light.direction_type.w));
            if (ltype == 0u) {
                let l_dir = tsg_safe_normalize(light.direction_type.xyz);
                let brdf = eval_ggx_brdf_radiance(n, view_dir, l_dir, base, metallic, roughness, f0, ndotv);
                accum += brdf * light.color_intensity.rgb * light.color_intensity.w;
            } else if (ltype == 1u || ltype == 2u) {
                let to_l = light.position_radius.xyz - world_pos;
                let dist = length(to_l);
                let radius = max(light.position_radius.w, 0.05);
                if (dist >= radius) { continue; }
                let l_dir = to_l / max(dist, 1e-5);
                let ratio = dist / radius;
                let win = clamp(1.0 - ratio * ratio * ratio * ratio, 0.0, 1.0);
                var atten = (win * win) / (dist * dist + 1.0);
                if (ltype == 2u) {
                    let spot_dir = tsg_safe_normalize(light.direction_type.xyz);
                    let cos_ang = dot(-l_dir, spot_dir);
                    let cone = clamp((cos_ang - light.shape_or_cone.y)
                        / max(light.shape_or_cone.x - light.shape_or_cone.y, 1e-4), 0.0, 1.0);
                    atten *= cone * cone;
                }
                if (atten > 1e-5) {
                    var local_vis = 1.0;
                    if (light.shape_or_cone.z > 0.5 && local_shadow_uniform.atlas_params.x > 0.5) {
                        var face_idx = 0u;
                        if (ltype == 1u) {
                            let fl = -l_dir;
                            let af = abs(fl);
                            if (af.x >= af.y && af.x >= af.z) {
                                face_idx = select(1u, 0u, fl.x >= 0.0);
                            } else if (af.y >= af.z) {
                                face_idx = select(3u, 2u, fl.y >= 0.0);
                            } else {
                                face_idx = select(5u, 4u, fl.z >= 0.0);
                            }
                        }
                        local_vis = sample_local_shadow_atlas(light_idx, face_idx, world_pos, n, l_dir, clip_pos.xy);
                    }
                    let brdf = eval_ggx_brdf_radiance(n, view_dir, l_dir, base, metallic, roughness, f0, ndotv);
                    accum += brdf * light.color_intensity.rgb * (light.color_intensity.w * atten * local_vis);
                }
            } else {
                continue;
            }
        }
    }
    return accum;
}

fn apply_atmosphere(rgb: vec3<f32>, world_position: vec3<f32>, sun_dir: vec3<f32>) -> vec3<f32> {
    let density = atmosphere.fog_color_density.w;
    if (atmosphere.height.w < 0.5 || density <= 0.0) {
        return rgb;
    }
    let eye = camera._padding0.yzw;
    let to_frag = world_position - eye;
    let distance = length(to_frag);
    let view_ray = to_frag / max(distance, 1.0e-4);
    let mean_height = max(0.0, 0.5 * (world_position.y + eye.y) - atmosphere.height.x);
    let height_density = density * exp(-atmosphere.height.y * mean_height);
    let transmittance = exp(-height_density * distance);
    let fog_amount = clamp(1.0 - transmittance, 0.0, atmosphere.height.z);
    let sun_align = max(dot(view_ray, sun_dir), 0.0);
    let mie_glow = vec3<f32>(1.18, 0.92, 0.66) * (pow(max(sun_align, 1.0e-6), 6.0) * 0.45);
    let aerial_color = atmosphere.fog_color_density.rgb + mie_glow;
    return mix(rgb, aerial_color, fog_amount);
}

@fragment
fn fragment_main(input: VertexOut) -> @location(0) vec4<f32> {
    // Compute derivatives in uniform control flow once for all triplanar/shadow sampling.
    let wp_dx = dpdx(input.world_position);
    let wp_dy = dpdy(input.world_position);
    let geo_n = tsg_safe_normalize(input.world_normal);

    let layer_count = clamp(u32(round(terrain.params0.x)), 1u, 8u);
    let blend_depth = max(terrain.params0.y, 0.02);
    let cliff_start_cos = terrain.params0.z;
    let cliff_end_cos = terrain.params0.w;
    let cliff_layer = min(u32(round(terrain.params1.x)), layer_count - 1u);

    // Sample 8-channel splat weights (2 RGBA layers) in uniform control flow.
    let splat_uv = clamp(input.splat_uv, vec2<f32>(0.0), vec2<f32>(1.0));
    let s03 = textureSample(terrain_splat_array, terrain_splat_sampler, splat_uv, 0);
    let s47 = textureSample(terrain_splat_array, terrain_splat_sampler, splat_uv, 1);

    var splat_w = array<f32, 8>(
        s03.x, s03.y, s03.z, s03.w,
        s47.x, s47.y, s47.z, s47.w
    );

    // Automatic steep-slope cliff projection override.
    let slope_up = clamp(geo_n.y, 0.0, 1.0);
    let cliff_mask = 1.0 - smoothstep(cliff_end_cos, cliff_start_cos, slope_up);
    if (cliff_mask > 0.001) {
        let non_cliff_scale = 1.0 - cliff_mask;
        for (var i = 0u; i < 8u; i = i + 1u) {
            splat_w[i] *= non_cliff_scale;
        }
        splat_w[cliff_layer] = clamp(splat_w[cliff_layer] + cliff_mask, 0.0, 1.0);
    }

    var w_sum = 0.0;
    for (var i = 0u; i < 8u; i = i + 1u) {
        if (i >= layer_count) {
            splat_w[i] = 0.0;
        } else {
            w_sum += splat_w[i];
        }
    }
    if (w_sum <= 1e-5) {
        splat_w[0] = 1.0;
        w_sum = 1.0;
    }
    for (var i = 0u; i < 8u; i = i + 1u) {
        splat_w[i] /= w_sum;
    }

    // World-space triplanar axis weights pow(|N|, sharpness).
    // Positive params2.w enables stochastic hex-tiling on planar XZ; negative disables it.
    let hex_enabled = terrain.params2.w > 0.0;
    let sharp = clamp(abs(terrain.params2.w), 1.0, 12.0);
    let tri_pow = pow(max(abs(geo_n), vec3<f32>(1e-4)), vec3<f32>(sharp));
    let tri_weights = tri_pow / max(tri_pow.x + tri_pow.y + tri_pow.z, 1e-5);

    var layer_albedos: array<vec3<f32>, 8>;
    var layer_sgs: array<vec3<f32>, 8>;
    var layer_orms: array<vec3<f32>, 8>;
    var layer_heights: array<f32, 8>;
    var max_score = -1e9;

    for (var i = 0u; i < 8u; i = i + 1u) {
        if (i >= layer_count || splat_w[i] <= 0.001) {
            layer_albedos[i] = vec3<f32>(0.0);
            layer_sgs[i] = vec3<f32>(0.0);
            layer_orms[i] = vec3<f32>(1.0, 0.85, 0.0);
            layer_heights[i] = 0.0;
            continue;
        }
        let tri_blend = clamp(max(cliff_mask, terrain.layers[i].scale_and_height.w), 0.0, 1.0);
        let sampled = sample_terrain_layer(
            i,
            input.world_position,
            wp_dx,
            wp_dy,
            geo_n,
            tri_weights,
            tri_blend,
            hex_enabled
        );
        layer_albedos[i] = sampled.albedo;
        layer_sgs[i] = sampled.surf_grad;
        layer_orms[i] = sampled.orm;
        layer_heights[i] = sampled.height;
        max_score = max(max_score, sampled.height + splat_w[i]);
    }

    // Height-blended combination in Mikkelsen surface-gradient space.
    var base = vec3<f32>(0.0);
    var sg_accum = vec3<f32>(0.0);
    var orm_accum = vec3<f32>(0.0);
    var height_accum = 0.0;
    var hw_sum = 0.0;
    let score_floor = max_score - blend_depth;

    for (var i = 0u; i < 8u; i = i + 1u) {
        if (i >= layer_count || splat_w[i] <= 0.001) {
            continue;
        }
        let hw = max((layer_heights[i] + splat_w[i]) - score_floor, 0.0);
        if (hw > 0.0) {
            base += layer_albedos[i] * hw;
            sg_accum = blend_surface_gradients(sg_accum, 1.0, layer_sgs[i], hw);
            orm_accum += layer_orms[i] * hw;
            height_accum += layer_heights[i] * hw;
            hw_sum += hw;
        }
    }
    let inv_hw = 1.0 / max(hw_sum, 1e-5);
    base *= inv_hw;
    var surf_grad = sg_accum * inv_hw;
    var baked_ao = clamp(orm_accum.x * inv_hw, 0.0, 1.0);
    var roughness = clamp(orm_accum.y * inv_hw, 0.045, 1.0);
    var metallic = clamp(orm_accum.z * inv_hw, 0.0, 1.0);
    let blended_height = clamp(height_accum * inv_hw, 0.0, 1.0);

    // Projected world-space DBuffer decals in Mikkelsen surface-gradient space.
    let decal_count = min(u32(round(terrain.params2.z)), 16u);
    let decal_up_mask = smoothstep(0.25, 0.65, geo_n.y);
    for (var d = 0u; d < 16u; d = d + 1u) {
        if (d >= decal_count) { break; }
        let dec = terrain.decals[d];
        let rel = input.world_position - dec.center_and_radius_x.xyz;
        let half_h = max(dec.axis_and_radius_z.w, 0.05);
        if (abs(rel.y) > half_h) { continue; }
        let c_yaw = dec.axis_and_radius_z.x;
        let s_yaw = dec.axis_and_radius_z.y;
        let rx = rel.x * c_yaw + rel.z * s_yaw;
        let rz = -rel.x * s_yaw + rel.z * c_yaw;
        let lx = rx / max(dec.center_and_radius_x.w, 0.01);
        let lz = rz / max(dec.axis_and_radius_z.z, 0.01);
        let shape_dist = select(length(vec2<f32>(lx, lz)), max(abs(lx), abs(lz)), dec.material_and_shape.z >= 0.5);
        if (shape_dist >= 1.0) { continue; }
        let soft = clamp(dec.material_and_shape.w, 0.02, 0.98);
        let edge_mask = 1.0 - smoothstep(1.0 - soft, 1.0, shape_dist);
        let vert_mask = 1.0 - smoothstep(half_h * 0.5, half_h, abs(rel.y));
        let alpha_d = edge_mask * vert_mask * decal_up_mask * clamp(dec.color_and_opacity.w, 0.0, 1.0);
        if (alpha_d > 0.001) {
            let flatten = clamp(dec.material_and_shape.y, 0.0, 1.0);
            let dec_res = eval_dbuffer_decal_sg(
                base,
                roughness,
                surf_grad,
                dec.color_and_opacity.rgb,
                dec.material_and_shape.x,
                surf_grad * (1.0 - flatten),
                1.0,
                alpha_d
            );
            base = dec_res.albedo;
            roughness = dec_res.roughness;
            surf_grad = dec_res.surf_grad;
        }
    }

    // 3-stage gravity wetness: capillary darkening, micro-roughness film, flat pooled puddles.
    var base_geo_n = geo_n;
    if (terrain.params1.w > 0.001) {
        let water_y = terrain.params1.y;
        let band_h = max(terrain.params1.z, 0.05);
        let wetness_amt = clamp(terrain.params1.w, 0.0, 1.0);
        let puddle_noise = tsg_puddle_noise(input.world_position.xz, 0x51F7A329u);
        let puddle_mask = smoothstep(0.42, 0.72, puddle_noise + (1.0 - blended_height) * 0.25);
        let shore_scaled_y = water_y + (input.world_position.y - water_y) / band_h;
        let scaled_pos = vec3<f32>(input.world_position.x, shore_scaled_y, input.world_position.z);
        let wet_res = eval_gravity_wetness(scaled_pos, geo_n, water_y, wetness_amt, puddle_mask);
        let wet_strength = max(wet_res.capillary_factor, max(wet_res.film_factor, wet_res.puddle_factor));
        if (wet_strength > 0.001) {
            let cfg_albedo_scale = clamp(terrain.params2.x, 0.15, 1.0);
            let cfg_wet_rough = clamp(terrain.params2.y, 0.05, 0.95);
            let target_albedo_scale = mix(
                wet_res.albedo_scale,
                min(wet_res.albedo_scale, cfg_albedo_scale),
                wet_res.capillary_factor
            );
            base *= target_albedo_scale;
            let stage_rough = mix(
                min(roughness, cfg_wet_rough),
                wet_res.roughness_override,
                max(wet_res.film_factor, wet_res.puddle_factor)
            );
            roughness = mix(roughness, min(roughness, stage_rough), wet_res.roughness_blend);
            let ripple_sg = eval_puddle_ripple_grad(
                input.world_position.xz,
                atmosphere.wind_time_press.x,
                wet_res.puddle_factor
            );
            surf_grad = blend_surface_gradients(surf_grad, 1.0 - wet_res.normal_flatten, ripple_sg, 1.0);
            base_geo_n = tsg_safe_normalize(mix(geo_n, vec3<f32>(0.0, 1.0, 0.0), wet_res.puddle_factor));
        }
    }
    let n = resolve_surface_gradient_normal(base_geo_n, surf_grad);

    // Canonical sun, camera, CSM4+PCSS shadow, and temporal GTAO + bent-normal + contact shadow.
    var sun_dir = vec3<f32>(camera._padding1.w, camera._padding2.x, camera._padding2.y);
    if (dot(sun_dir, sun_dir) < 0.01) {
        sun_dir = vec3<f32>(0.45, 0.8, 0.55);
    }
    let key = normalize(sun_dir);
    let sun_int = camera._padding2.z;
    let amb_int = camera._padding2.w;

    let to_eye = camera._padding0.yzw - input.world_position;
    let view_dir = normalize(select(vec3<f32>(0.0, 0.0, 1.0), to_eye, dot(to_eye, to_eye) > 1e-12));
    let ndotl = max(dot(n, key), 0.0);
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
    let ambient_visibility = min(baked_ao, gtao.visibility);
    let sun_visibility = min(csm_visibility, gtao.contact_shadow);

    // Diagnostic AOV routing matching mesh.wgsl verbatim.
    let aov_mode = u32(round(max(observer._padding0.y, 0.0)));
    if (aov_mode == 1u) {
        return vec4<f32>(clamp(base, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
    }
    if (aov_mode == 2u) {
        return vec4<f32>(clamp(n * 0.5 + vec3<f32>(0.5), vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
    }
    if (aov_mode == 3u) {
        return vec4<f32>(baked_ao, roughness, metallic, 1.0);
    }
    if (aov_mode == 4u) {
        return vec4<f32>(vec3<f32>(clamp(ambient_visibility, 0.0, 1.0)), 1.0);
    }
    if (aov_mode == 5u) {
        return vec4<f32>(vec3<f32>(clamp(sun_visibility, 0.0, 1.0)), 1.0);
    }
    if (aov_mode == 7u) {
        return vec4<f32>(0.18, 0.24, 0.28, 1.0);
    }

    // Cook-Torrance GGX direct sun with Planck solar chromaticity + split-sum cubemap IBL + clustered local lights.
    let t_elev = clamp(key.y, -1.0, 1.0);
    let t_day = smoothstep(0.0, 0.55, t_elev);
    let t_temp = mix(2350.0, 5778.0, pow(max(t_day, 1.0e-6), 0.65));
    let t_twi = smoothstep(-0.10, 0.02, t_elev);
    let t_wl = vec3<f32>(0.645, 0.545, 0.455);
    let t_hc = 14387.77;
    let t_x_day = clamp(vec3<f32>(t_hc) / (t_wl * t_temp), vec3<f32>(0.05), vec3<f32>(40.0));
    let t_x_twi = clamp(vec3<f32>(t_hc) / (t_wl * 9800.0), vec3<f32>(0.05), vec3<f32>(40.0));
    let t_x_ref = clamp(vec3<f32>(t_hc) / (t_wl * 5778.0), vec3<f32>(0.05), vec3<f32>(40.0));
    let t_b_ref = vec3<f32>(1.0) / max(exp(t_x_ref) - vec3<f32>(1.0), vec3<f32>(1.0e-6));
    let t_rel_day = (vec3<f32>(1.0) / max(exp(t_x_day) - vec3<f32>(1.0), vec3<f32>(1.0e-6))) / max(t_b_ref, vec3<f32>(1.0e-6));
    let t_rel_twi = (vec3<f32>(1.0) / max(exp(t_x_twi) - vec3<f32>(1.0), vec3<f32>(1.0e-6))) / max(t_b_ref, vec3<f32>(1.0e-6));
    let t_rgb_day = t_rel_day / max(dot(t_rel_day, vec3<f32>(0.2126, 0.7152, 0.0722)), 1.0e-4);
    let t_rgb_twi = t_rel_twi / max(dot(t_rel_twi, vec3<f32>(0.2126, 0.7152, 0.0722)), 1.0e-4);
    let sun_rgb = mix(t_rgb_twi, t_rgb_day, t_twi) * (max(sun_int, 0.0) * 2.0);

    let f0 = mix(vec3<f32>(0.04), base, metallic);
    let direct_sun = eval_ggx_brdf_radiance(n, view_dir, key, base, metallic, roughness, f0, ndotv)
        * (sun_rgb * sun_visibility);

    let rough_atten = (1.0 - roughness) * (1.0 - roughness);
    let fresnel_env = f0 + (max(vec3<f32>(1.0 - roughness), f0) - f0) * pow(max(1.0 - ndotv, 1.0e-6), 5.0) * rough_atten;
    let k_d_ibl = max(vec3<f32>(1.0) - fresnel_env, vec3<f32>(0.0)) * (1.0 - metallic);
    let irradiance_n = textureSampleLevel(ibl_irradiance_cube, ibl_sampler, n, 0.0).rgb;
    let irradiance_bent = textureSampleLevel(ibl_irradiance_cube, ibl_sampler, gtao.bent_normal, 0.0).rgb;
    let multi_bounce_ao = gtao_multi_bounce(ambient_visibility, base);
    let irradiance_effective = min(irradiance_bent * multi_bounce_ao, irradiance_n);
    let ambient = k_d_ibl * base * irradiance_effective * (max(amb_int, 0.0) * 1.15);

    let refl_dir = reflect(-view_dir, n);
    let prefiltered_spec = textureSampleLevel(
        ibl_specular_cube,
        ibl_sampler,
        refl_dir,
        roughness * 4.0
    ).rgb;
    let brdf = textureSampleLevel(
        ibl_brdf_lut,
        ibl_sampler,
        vec2<f32>(clamp(ndotv, 0.001, 0.999), clamp(roughness, 0.04, 0.999)),
        0.0
    ).rg;
    let ibl_spec_gain = clamp(max(amb_int, 0.0) * 2.5 + max(sun_int, 0.0) * 0.25, 0.0, 1.0);
    let spec_occlusion = clamp(
        pow(max(ndotv + ambient_visibility, 1.0e-6), exp2(-16.0 * roughness - 1.0)) - 1.0 + ambient_visibility,
        0.0,
        1.0
    );
    let grazing_atten = mix(rough_atten, 1.0, metallic);
    let spec_fresnel = f0 * brdf.x + vec3<f32>(brdf.y * grazing_atten);
    let sky_spec = prefiltered_spec * spec_fresnel * (ibl_spec_gain * spec_occlusion);

    if (aov_mode == 6u) {
        return vec4<f32>(clamp(ambient + sky_spec, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
    }

    let local_direct = evaluate_clustered_lights(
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
    let col = ambient + sky_spec + direct_sun + local_direct;
    return vec4<f32>(apply_atmosphere(col, input.world_position, key), 1.0);
}
