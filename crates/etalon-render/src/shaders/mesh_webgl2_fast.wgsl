// Copyright (c) 2026 Timothy Charles Holborn. Licensed under CC BY-NC-ND 4.0
// Single-pass WebGL2 (ANGLE/D3D11 fxc) forward PBR shader with WebGPU feature parity.
// Matches `mesh.wgsl` bind-group layout and vertex input locations strictly
// (<= 16 combined texture units, UBO + RGBA32F bone palette texture, zero storage writes).
// Supports >= 2,048-joint dual-quaternion GPU skinning & morph targets, 4-tap Vogel-disk PCF
// shadows with slope-scaled bias, Planck solar chromaticity, split-sum IBL + BRDF LUT,
// normal/ORM/AO/emissive maps, PROSPECT-D foliage optics, bounded local point/spot lights,
// AgX Punchy tonemapping, and conditional sRGB output encoding (`u_encode_srgb`).

override SKIP_ABSENT_MATERIAL_MAPS: bool = false;
override u_encode_srgb: u32 = 1u;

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

struct GpuSkinMotor {
    r: vec4<f32>,
    d: vec4<f32>,
};
struct SkinningPaletteUniform {
    // [enabled, joint_count, morph_count, bone_palette_tex_width (0 = legacy 128-joint UBO)]
    counts_and_flags: vec4<u32>,
    morph_weights: array<vec4<f32>, 4>,
    motors: array<GpuSkinMotor, 128>,
};
struct MeshInstance {
    world_from_local: mat4x4<f32>,
    normal_from_local: mat3x3<f32>,
    semantic_id: vec2<u32>,
    orientation_sign: f32,
    _padding: u32,
};

struct Material {
    base_color: vec4<f32>,
    emissive: vec4<f32>,
    factors: vec4<f32>,
    flags: vec4<u32>,
    texture_flags: vec4<u32>,
    texture_flags_extra: vec4<u32>,
    coverage: vec4<u32>,
    sampler_modes: vec4<u32>,
    uv_transform: array<vec4<f32>, 12>,
    coat_params: vec4<f32>,
    subsurface_params: vec4<f32>,
    sheen_params: vec4<f32>,
    anisotropy_params: vec4<f32>,
    transmission_params: vec4<f32>,
    attenuation_color_film: vec4<f32>,
    detail_params: vec4<f32>,
    svt_params: vec4<f32>,
    svt_atlas_info: vec4<f32>,
    svt_udim_info: vec4<f32>,
};

struct EnvironmentProbe {
    position_radius: vec4<f32>,
    irradiance: vec4<f32>,
    specular_levels: array<vec4<f32>, 5>,
    dominant_valid: vec4<f32>,
};
struct EnvironmentLighting {
    metadata: vec4<u32>,
    direct_fallback: vec4<f32>,
    probes: array<EnvironmentProbe, 4>,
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
struct DdgiVolumeUniform {
    origin_enabled: vec4<f32>,
    spacing_bias: vec4<f32>,
    grid_counts: vec4<u32>,
    atlas_dims: vec4<f32>,
    probe_texels: vec4<f32>,
    params: vec4<f32>,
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
@group(0) @binding(17) var<uniform> ddgi_volume: DdgiVolumeUniform;

@group(1) @binding(0) var<uniform> model: mat4x4<f32>;
@group(1) @binding(1) var<uniform> skinning: SkinningPaletteUniform;
// RGBA32F bone palette texture (>= 2,048 joints, e.g. 256x32 = 4,096 joints, 2 texels [r, d] per joint).
@group(1) @binding(2) var bone_palette_tex: texture_2d<f32>;

@group(2) @binding(0) var<uniform> material: Material;
// 4-layer RGBA8Unorm texture_2d_array: [0] BaseColor (sRGB bytes -> gl_srgb_to_linear),
// [1] Normal, [2] ORM (R=AO, G=Roughness, B=Metallic), [3] Emissive (sRGB -> gl_srgb_to_linear * max(material.emissive.w, 1.0)).
@group(2) @binding(1) var material_array_map: texture_2d_array<f32>;
@group(2) @binding(2) var stylized_ramp_map: texture_2d<f32>;
@group(2) @binding(3) var material_array_sampler: sampler;
@group(2) @binding(4) var stylized_ramp_sampler: sampler;
@group(2) @binding(5) var<uniform> environment: EnvironmentLighting;

@group(3) @binding(0) var<storage, read> mesh_instances: array<MeshInstance>;

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) world_position: vec3<f32>,
    @location(1) color: vec4<f32>,
    @location(2) normal: vec3<f32>,
    @location(3) tangent: vec4<f32>,
    @location(4) uv0: vec2<f32>,
    @location(5) view_depth: f32,
    @location(6) @interpolate(flat) instance_index: u32,
};

fn gl_mat_uv(uv: vec2<f32>, role: u32) -> vec2<f32> {
    let os = material.uv_transform[role * 2u];
    let rot = material.uv_transform[role * 2u + 1u];
    let s = uv * os.zw;
    return vec2<f32>(rot.x * s.x - rot.y * s.y, rot.y * s.x + rot.x * s.y) + os.xy;
}

fn gl_fetch_skin_motor(joint_idx: u32) -> GpuSkinMotor {
    let tex_w = skinning.counts_and_flags.w;
    if (tex_w > 0u) {
        let dims = textureDimensions(bone_palette_tex, 0);
        let max_x = max(i32(dims.x) - 1, 0);
        let max_y = max(i32(dims.y) - 1, 0);
        let w_u = max(tex_w, 2u);
        let t0 = joint_idx * 2u;
        let t1 = t0 + 1u;
        let p0 = clamp(vec2<i32>(i32(t0 % w_u), i32(t0 / w_u)), vec2<i32>(0), vec2<i32>(max_x, max_y));
        let p1 = clamp(vec2<i32>(i32(t1 % w_u), i32(t1 / w_u)), vec2<i32>(0), vec2<i32>(max_x, max_y));
        let r = textureLoad(bone_palette_tex, p0, 0);
        let d = textureLoad(bone_palette_tex, p1, 0);
        return GpuSkinMotor(r, d);
    }
    return skinning.motors[min(joint_idx, 127u)];
}

fn gl_pga_dq_rotate_vector(r: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let qv = r.yzw;
    let t = 2.0 * cross(qv, v);
    return v + r.x * t + cross(qv, t);
}

fn gl_pga_dq_transform_point(m: GpuSkinMotor, p: vec3<f32>) -> vec3<f32> {
    let rot_p = gl_pga_dq_rotate_vector(m.r, p);
    let tx = 2.0 * (m.d.y * m.r.x - m.d.x * m.r.y + m.d.w * m.r.z - m.d.z * m.r.w);
    let ty = 2.0 * (m.d.z * m.r.x - m.d.w * m.r.y - m.d.x * m.r.z + m.d.y * m.r.w);
    let tz = 2.0 * (m.d.w * m.r.x + m.d.z * m.r.y - m.d.y * m.r.z - m.d.x * m.r.w);
    return rot_p + vec3<f32>(tx, ty, tz);
}

fn gl_blend_skin_motor(joints: vec4<u32>, weights: vec4<f32>) -> GpuSkinMotor {
    let max_j = max(skinning.counts_and_flags.y, 1u) - 1u;
    let m0 = gl_fetch_skin_motor(min(joints.x, max_j));
    let m1 = gl_fetch_skin_motor(min(joints.y, max_j));
    let m2 = gl_fetch_skin_motor(min(joints.z, max_j));
    let m3 = gl_fetch_skin_motor(min(joints.w, max_j));

    var ref_r = m0.r;
    if (weights.x <= 0.0) {
        if (weights.y > 0.0) { ref_r = m1.r; }
        else if (weights.z > 0.0) { ref_r = m2.r; }
        else if (weights.w > 0.0) { ref_r = m3.r; }
    }
    let s0 = select(1.0, -1.0, dot(ref_r, m0.r) < 0.0);
    let s1 = select(1.0, -1.0, dot(ref_r, m1.r) < 0.0);
    let s2 = select(1.0, -1.0, dot(ref_r, m2.r) < 0.0);
    let s3 = select(1.0, -1.0, dot(ref_r, m3.r) < 0.0);

    let r_sum = m0.r * (weights.x * s0)
        + m1.r * (weights.y * s1)
        + m2.r * (weights.z * s2)
        + m3.r * (weights.w * s3);
    let d_sum = m0.d * (weights.x * s0)
        + m1.d * (weights.y * s1)
        + m2.d * (weights.z * s2)
        + m3.d * (weights.w * s3);
    let norm_sq = dot(r_sum, r_sum);
    if (norm_sq < 1e-12) {
        return GpuSkinMotor(vec4<f32>(1.0, 0.0, 0.0, 0.0), vec4<f32>(0.0));
    }
    let inv_norm = inverseSqrt(norm_sq);
    let r_unit = r_sum * inv_norm;
    let d_scaled = d_sum * inv_norm;
    let d_ortho = d_scaled - r_unit * dot(r_unit, d_scaled);
    return GpuSkinMotor(r_unit, d_ortho);
}

@vertex
fn vertex_main(
    @location(0) position: vec3<f32>,
    @location(1) color: vec4<f32>,
    @location(2) normal: vec3<f32>,
    @location(3) tangent: vec4<f32>,
    @location(4) uv0: vec2<f32>,
    @location(5) joints: vec4<u32>,
    @location(6) weights: vec4<f32>,
    @location(7) morph0_pos: vec3<f32>,
    @location(8) morph0_norm: vec3<f32>,
    @location(9) morph1_pos: vec3<f32>,
    @location(10) morph1_norm: vec3<f32>,
    @builtin(instance_index) instance_index: u32
) -> VertexOutput {
    let inst = mesh_instances[instance_index];
    var lp = position;
    var ln = normal;
    var lt = tangent.xyz;

    // 1. Apply morph target position & normal offsets.
    if (skinning.counts_and_flags.z > 0u) {
        let mw0 = skinning.morph_weights[0].x;
        let mw1 = skinning.morph_weights[0].y;
        lp = lp + morph0_pos * mw0 + morph1_pos * mw1;
        let morphed_n = ln + morph0_norm * mw0 + morph1_norm * mw1;
        let n_len = length(morphed_n);
        if (n_len > 1e-6) {
            ln = morphed_n / n_len;
        }
    }

    // 2. Apply 4-influence PGA dual-quaternion GPU skinning (>= 2,048 joints via bone_palette_tex).
    if (skinning.counts_and_flags.x != 0u && skinning.counts_and_flags.y > 0u) {
        let w_sum = weights.x + weights.y + weights.z + weights.w;
        if (w_sum > 1e-6) {
            let m_skin = gl_blend_skin_motor(joints, weights);
            lp = gl_pga_dq_transform_point(m_skin, lp);
            ln = normalize(gl_pga_dq_rotate_vector(m_skin.r, ln));
            lt = normalize(gl_pga_dq_rotate_vector(m_skin.r, lt));
        }
    }

    // 3. Advected wind sway matching CorrelatedWindField extension.
    if ((material.flags.z & 1u) != 0u) {
        let height_w = clamp(lp.y * 0.8, 0.08, 1.0);
        let base_wind = atmosphere.wind_vel_gust.xyz;
        let wind_speed = length(base_wind);
        let sim_t = select(camera._padding0.x, atmosphere.wind_time_press.x, atmosphere.wind_time_press.x > 0.0);
        let eff_wind = select(vec3<f32>(1.2, 0.0, 0.35), base_wind, wind_speed > 1.0e-4);
        let eff_speed = max(length(eff_wind), 1.0e-4);
        let xz_len = length(eff_wind.xz);
        let u_hat = select(vec2<f32>(1.0, 0.0), eff_wind.xz / max(xz_len, 1.0e-5), xz_len > 1.0e-5);
        let perp = vec2<f32>(-u_hat.y, u_hat.x);
        let wp_approx = (model * inst.world_from_local * vec4<f32>(lp, 1.0)).xyz;
        let rel_p = wp_approx - atmosphere.wind_origin_temp.xyz;
        let advected = dot(rel_p.xz, u_hat) - eff_speed * sim_t;
        let cross_c = dot(rel_p.xz, perp);
        let turb = select(0.25, clamp(atmosphere.wind_vel_gust.w, 0.0, 2.0), wind_speed > 1.0e-4);
        let phase_a = advected * 0.27 + cross_c * 0.11;
        let phase_b = advected * 0.61 - cross_c * 0.37 + rel_p.y * 0.23;
        let gust_long = (0.65 * sin(phase_a) + 0.35 * cos(phase_b)) * turb;
        let curl_lat = (0.55 * cos(phase_a * 0.85 + 1.1) - 0.45 * sin(cross_c * 0.43 - eff_speed * sim_t * 0.35)) * turb;
        let bend_scale = clamp(eff_speed * 0.025, 0.0, 0.35) * height_w;
        let disp_xz = u_hat * (1.0 + 0.35 * gust_long) * bend_scale + perp * (0.22 * curl_lat * bend_scale);
        lp.x += disp_xz.x;
        lp.z += disp_xz.y;
    }

    let m = model * inst.world_from_local;
    let wp = (m * vec4<f32>(lp, 1.0)).xyz;
    let n_w = normalize((model * vec4<f32>(inst.normal_from_local * ln, 0.0)).xyz);
    let t_w = (m * vec4<f32>(lt, 0.0)).xyz;
    let ot = t_w - n_w * dot(n_w, t_w);
    let ot_len = length(ot);
    let eye = camera._padding0.yzw;
    let fwd = normalize(camera._padding1.xyz - eye);
    var out: VertexOutput;
    out.clip_position = camera.view_projection * vec4<f32>(wp, 1.0);
    out.world_position = wp;
    out.color = color;
    out.normal = n_w;
    out.tangent = vec4<f32>(select(vec3<f32>(1.0, 0.0, 0.0), ot / max(ot_len, 1e-6), ot_len > 1e-6), tangent.w * inst.orientation_sign);
    out.uv0 = uv0;
    out.view_depth = max(dot(wp - eye, fwd), 0.0);
    out.instance_index = instance_index;
    return out;
}

fn gl_pow5(x: f32) -> f32 {
    let x2 = x * x;
    return x2 * x2 * x;
}

fn gl_srgb_to_linear(c_in: vec3<f32>) -> vec3<f32> {
    let c = clamp(c_in, vec3<f32>(0.0), vec3<f32>(1.0));
    let lo = c * (1.0 / 12.92);
    let hi = pow((c + vec3<f32>(0.055)) * (1.0 / 1.055), vec3<f32>(2.4));
    return select(hi, lo, c <= vec3<f32>(0.04045));
}

fn gl_linear_to_srgb(c_in: vec3<f32>) -> vec3<f32> {
    let c = clamp(c_in, vec3<f32>(0.0), vec3<f32>(1.0));
    let low = c * 12.92;
    let high = fma(pow(c, vec3<f32>(1.0 / 2.4)), vec3<f32>(1.055), vec3<f32>(-0.055));
    return select(high, low, c <= vec3<f32>(0.0031308));
}

fn gl_tonemap_agx_punchy(input_color: vec3<f32>) -> vec3<f32> {
    let v = max(input_color, vec3<f32>(1.0e-6));
    let agx_in = vec3<f32>(
        dot(v, vec3<f32>(0.84247906, 0.07843360, 0.07922375)),
        dot(v, vec3<f32>(0.04232824, 0.87846864, 0.07916613)),
        dot(v, vec3<f32>(0.04237565, 0.07843360, 0.87914297))
    );
    let ev = clamp((log2(max(agx_in, vec3<f32>(1.0e-6))) + vec3<f32>(12.47393)) / 16.5, vec3<f32>(0.0), vec3<f32>(1.0));
    let x2 = ev * ev;
    let x4 = x2 * x2;
    let curved = clamp(
        fma(vec3<f32>(15.5), x4 * x2,
            fma(vec3<f32>(-40.14), x4 * ev,
            fma(vec3<f32>(31.96), x4,
            fma(vec3<f32>(-6.868), x2 * ev,
            fma(vec3<f32>(0.4298), x2,
            fma(vec3<f32>(0.1191), ev, vec3<f32>(-0.00232))))))),
        vec3<f32>(0.0),
        vec3<f32>(1.0)
    );
    let luma = dot(curved, vec3<f32>(0.2126, 0.7152, 0.0722));
    let sat = max(vec3<f32>(luma) + (curved - vec3<f32>(luma)) * 1.24, vec3<f32>(0.0));
    let punchy = select(
        vec3<f32>(0.0),
        pow(max(sat, vec3<f32>(1.0e-6)), vec3<f32>(1.18)),
        sat > vec3<f32>(1.0e-6)
    );
    let agx_out = vec3<f32>(
        dot(punchy, vec3<f32>(1.19687901, -0.09802088, -0.09902974)),
        dot(punchy, vec3<f32>(-0.05289685, 1.15190313, -0.09896118)),
        dot(punchy, vec3<f32>(-0.05297164, -0.09804345, 1.15107367))
    );
    return clamp(gl_srgb_to_linear(clamp(agx_out, vec3<f32>(0.0), vec3<f32>(1.0))), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn gl_planck_blackbody_rgb(temp_k: f32) -> vec3<f32> {
    let t = clamp(temp_k, 1800.0, 14000.0);
    let wl = vec3<f32>(0.645, 0.545, 0.455);
    let hc_k = 14387.77;
    let x = clamp(vec3<f32>(hc_k) / (wl * t), vec3<f32>(0.05), vec3<f32>(40.0));
    let x_ref = clamp(vec3<f32>(hc_k) / (wl * 5778.0), vec3<f32>(0.05), vec3<f32>(40.0));
    let b_t = vec3<f32>(1.0) / max(exp(x) - vec3<f32>(1.0), vec3<f32>(1.0e-6));
    let b_ref = vec3<f32>(1.0) / max(exp(x_ref) - vec3<f32>(1.0), vec3<f32>(1.0e-6));
    let rel = b_t / max(b_ref, vec3<f32>(1.0e-6));
    let luma = max(dot(rel, vec3<f32>(0.2126, 0.7152, 0.0722)), 1.0e-4);
    return rel / luma;
}

fn gl_planck_solar_chromaticity(sun_elev: f32) -> vec3<f32> {
    let elev = clamp(sun_elev, -1.0, 1.0);
    let day_t = smoothstep(0.0, 0.55, elev);
    let day_temp = mix(2350.0, 5778.0, pow(day_t, 0.65));
    let twilight_t = smoothstep(-0.10, 0.02, elev);
    return mix(gl_planck_blackbody_rgb(9800.0), gl_planck_blackbody_rgb(day_temp), twilight_t);
}

fn gl_sample_brdf_lut(ndotv: f32, rough: f32) -> vec2<f32> {
    let uv = vec2<f32>(clamp(ndotv, 0.004, 0.996), clamp(rough, 0.04, 0.996));
    if (ddgi_volume.origin_enabled.w > 0.5) {
        let atlas_dims = max(ddgi_volume.atlas_dims.xy, vec2<f32>(1.0));
        let brdf_y0 = ddgi_volume.atlas_dims.z
            + f32(ddgi_volume.grid_counts.y) * ddgi_volume.probe_texels.w
            + 2.0;
        let px = vec2<f32>(
            clamp(uv.x * 128.0, 0.5, 127.5),
            brdf_y0 + clamp(uv.y * 128.0, 0.5, 127.5)
        );
        return textureSampleLevel(ibl_brdf_lut, ibl_sampler, px / atlas_dims, 0.0).rg;
    }
    return textureSampleLevel(ibl_brdf_lut, ibl_sampler, uv, 0.0).rg;
}

fn gl_sample_screen_ao(clip_xy: vec2<f32>) -> f32 {
    if (dynamic_ao.params.w < 0.5) {
        return 1.0;
    }
    let dims = textureDimensions(dynamic_ao_map, 0);
    if (dims.x <= 1u || dims.y <= 1u) {
        return 1.0;
    }
    let vp = max(dynamic_ao.viewport.xy, vec2<f32>(1.0));
    let uv = clamp(clip_xy / vp, vec2<f32>(0.0), vec2<f32>(0.9999));
    let max_px = max(vec2<i32>(dims) - vec2<i32>(1), vec2<i32>(0));
    let px = clamp(vec2<i32>(uv * vec2<f32>(dims)), vec2<i32>(0), max_px);
    return clamp(textureLoad(dynamic_ao_map, px, 0).r, 0.0, 1.0);
}

// 4-tap rotated Vogel-disk PCF with slope-scaled bias across active CSM cascades.
fn gl_sample_sun_shadow(
    wp: vec3<f32>,
    n: vec3<f32>,
    light_dir: vec3<f32>,
    view_depth: f32,
    clip_xy: vec2<f32>
) -> f32 {
    if (sun_shadow.params.x < 0.5 || material.flags.w == 0u) {
        return 1.0;
    }
    let active_cascades = clamp(
        select(2u, u32(round(local_shadow_uniform.sun_extra.x)), local_shadow_uniform.sun_extra.x > 0.5),
        1u,
        4u
    );
    var layer = 0;
    if (active_cascades >= 4u && view_depth > sun_shadow.cascade_splits.z) {
        if (view_depth > sun_shadow.cascade_splits.w) { return 1.0; }
        layer = 3;
    } else if (active_cascades >= 3u && view_depth > sun_shadow.cascade_splits.y) {
        if (view_depth > sun_shadow.cascade_splits.z) { return 1.0; }
        layer = 2;
    } else if (active_cascades >= 2u && view_depth > sun_shadow.cascade_splits.x) {
        if (view_depth > sun_shadow.cascade_splits.y) { return 1.0; }
        layer = 1;
    } else if (active_cascades == 1u && view_depth > sun_shadow.cascade_splits.x) {
        return 1.0;
    }

    let ndl = clamp(dot(n, light_dir), 0.0, 1.0);
    let slope = sqrt(max(1.0 - ndl * ndl, 0.0)) / max(ndl, 0.08);
    let texel = max(sun_shadow.params.y, 1.0 / 2048.0);
    let normal_offset = (0.025 + 0.065 * (1.0 - ndl)) * (1.0 + f32(layer) * 0.55);
    let biased = wp + n * normal_offset;
    let clip = sun_shadow.light_view_projection[layer] * vec4<f32>(biased, 1.0);
    if (clip.w <= 0.0) {
        return 1.0;
    }
    let ndc = clip.xyz / clip.w;
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if (uv.x <= 0.0 || uv.x >= 1.0 || uv.y <= 0.0 || uv.y >= 1.0 || ndc.z <= 0.0 || ndc.z >= 1.0) {
        return 1.0;
    }
    let depth_bias = clamp(sun_shadow.params.z * (1.0 + 0.5 * slope), 0.0002, 0.015);
    let compare_z = clamp(ndc.z - depth_bias, 0.0, 1.0);
    let rot = fract(52.9829189 * fract(dot(clip_xy, vec2<f32>(0.06711056, 0.00583715)))) * 6.2831853;
    let filter_radius = 1.65 * texel;
    var vis = 0.0;
    for (var i = 0u; i < 4u; i = i + 1u) {
        let r = sqrt((f32(i) + 0.5) * 0.25) * filter_radius;
        let theta = f32(i) * 2.39996323 + rot;
        let sample_uv = clamp(uv + vec2<f32>(cos(theta), sin(theta)) * r, vec2<f32>(0.0005), vec2<f32>(0.9995));
        vis += textureSampleCompareLevel(sun_shadow_csm, sun_shadow_sampler, sample_uv, layer, compare_z);
    }
    return vis * 0.25;
}

fn gl_eval_ggx_direct(
    n: vec3<f32>,
    v: vec3<f32>,
    l: vec3<f32>,
    diff_col: vec3<f32>,
    f0: vec3<f32>,
    roughness: f32,
    ndotv: f32
) -> vec3<f32> {
    let ndotl = max(dot(n, l), 0.0);
    if (ndotl <= 1e-5) {
        return vec3<f32>(0.0);
    }
    let h = normalize(l + v + vec3<f32>(0.0, 0.0, 1e-6));
    let ndoth = max(dot(n, h), 0.0);
    let vdoth = max(dot(v, h), 0.0);
    let a = roughness * roughness;
    let a2 = a * a;
    let denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
    let d_ggx = a2 / max(3.14159265 * denom * denom, 1e-6);
    let k = (roughness + 1.0) * (roughness + 1.0) * 0.125;
    let g_v = ndotv / (ndotv * (1.0 - k) + k);
    let g_l = ndotl / (ndotl * (1.0 - k) + k);
    let fres = f0 + (vec3<f32>(1.0) - f0) * gl_pow5(max(1.0 - vdoth, 0.0));
    let spec = (d_ggx * g_v * g_l * fres) / max(4.0 * ndotv * ndotl, 1e-4);
    return (diff_col / 3.14159265 * (vec3<f32>(1.0) - fres) + spec) * ndotl;
}

fn gl_ltc_edge_vec(v1: vec3<f32>, v2: vec3<f32>) -> vec3<f32> {
    let x = clamp(dot(v1, v2), -0.9999, 0.9999);
    let y = abs(x);
    let a = 0.8543985 + (0.4965155 + 0.0145206 * y) * y;
    let b = 3.4175940 + (4.1616724 + y) * y;
    let v = a / b;
    let ts = select(0.5 * inverseSqrt(max(1.0 - x * x, 1.0e-7)) - v, v, x > 0.0);
    return cross(v1, v2) * ts;
}

// Compact WebGL2 analytical LTC rectangle emissive evaluator (no pointers, zero extra TUs).
// Skips appearance_only / disabled emitters (color_intensity.w <= 0.0 or zero half-extents).
fn eval_webgl2_emissive_ltc_rect(
    light: SceneLight,
    wp: vec3<f32>,
    n: vec3<f32>,
    v: vec3<f32>,
    diff_col: vec3<f32>,
    f0: vec3<f32>,
    roughness: f32,
    ndotv: f32
) -> vec3<f32> {
    if (light.color_intensity.w <= 0.0 || light.shape_or_cone.w <= 0.0 || light.area_bitangent_height.w <= 0.0) {
        return vec3<f32>(0.0);
    }
    let center = light.position_radius.xyz;
    let radius = max(light.position_radius.w, 0.1);
    let ln_len2 = dot(light.direction_type.xyz, light.direction_type.xyz);
    let ln = select(vec3<f32>(0.0, -1.0, 0.0), light.direction_type.xyz * inverseSqrt(max(ln_len2, 1.0e-8)), ln_len2 > 1.0e-8);
    let rel = wp - center;
    if (dot(rel, ln) <= -1.0e-4) {
        return vec3<f32>(0.0);
    }
    let lu_len2 = dot(light.shape_or_cone.xyz, light.shape_or_cone.xyz);
    let lu = select(vec3<f32>(1.0, 0.0, 0.0), light.shape_or_cone.xyz * inverseSqrt(max(lu_len2, 1.0e-8)), lu_len2 > 1.0e-8);
    let lv_len2 = dot(light.area_bitangent_height.xyz, light.area_bitangent_height.xyz);
    let lv = select(vec3<f32>(0.0, 0.0, 1.0), light.area_bitangent_height.xyz * inverseSqrt(max(lv_len2, 1.0e-8)), lv_len2 > 1.0e-8);
    let hw = max(light.shape_or_cone.w, 0.02);
    let hh = max(light.area_bitangent_height.w, 0.02);
    let closest = center + lu * clamp(dot(rel, lu), -hw, hw) + lv * clamp(dot(rel, lv), -hh, hh);
    let dist_rect = length(wp - closest);
    let ratio = dist_rect / radius;
    let r2 = ratio * ratio;
    let window = clamp(1.0 - r2 * r2, 0.0, 1.0);
    let atten = window * window;
    if (atten <= 1.0e-5) {
        return vec3<f32>(0.0);
    }

    let v_perp = v - n * dot(v, n);
    let vp_len2 = dot(v_perp, v_perp);
    let fb = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(n.x) > 0.9);
    let t1 = select(normalize(cross(fb, n)), v_perp * inverseSqrt(max(vp_len2, 1.0e-8)), vp_len2 > 1.0e-6);
    let t2 = cross(n, t1);
    let ex = lu * hw;
    let ey = lv * hh;
    let d0 = (center - ex - ey) - wp;
    let d1 = (center + ex - ey) - wp;
    let d2 = (center + ex + ey) - wp;
    let d3 = (center - ex + ey) - wp;

    var ql: array<vec3<f32>, 4>;
    ql[0] = vec3<f32>(dot(d0, t1), dot(d0, t2), dot(d0, n));
    ql[1] = vec3<f32>(dot(d1, t1), dot(d1, t2), dot(d1, n));
    ql[2] = vec3<f32>(dot(d2, t1), dot(d2, t2), dot(d2, n));
    ql[3] = vec3<f32>(dot(d3, t1), dot(d3, t2), dot(d3, n));

    var clipped: array<vec3<f32>, 6>;
    var c_count = 0u;
    var prev = ql[3];
    var prev_in = prev.z >= 0.0;
    for (var i = 0u; i < 4u; i = i + 1u) {
        let cur = ql[i];
        let cur_in = cur.z >= 0.0;
        if (cur_in != prev_in && c_count < 6u) {
            let dz = prev.z - cur.z;
            let t = select(0.0, prev.z / dz, abs(dz) > 1.0e-6);
            let hit = prev + (cur - prev) * t;
            clipped[c_count] = vec3<f32>(hit.x, hit.y, 0.0);
            c_count = c_count + 1u;
        }
        if (cur_in && c_count < 6u) {
            clipped[c_count] = cur;
            c_count = c_count + 1u;
        }
        prev = cur;
        prev_in = cur_in;
    }
    if (c_count < 3u) {
        return vec3<f32>(0.0);
    }
    var vsum = vec3<f32>(0.0);
    for (var i = 0u; i < 6u; i = i + 1u) {
        if (i >= c_count) {
            break;
        }
        let j = select(i + 1u, 0u, i + 1u >= c_count);
        let p1 = clipped[i];
        let p2 = clipped[j];
        let v1 = p1 / max(length(p1), 1.0e-6);
        let v2 = p2 / max(length(p2), 1.0e-6);
        vsum += gl_ltc_edge_vec(v1, v2);
    }
    let diff_ff = clamp(abs(vsum.z), 0.0, 1.0);
    let to_closest = closest - wp;
    let dc = max(length(to_closest), 1.0e-4);
    let l_rep = to_closest / dc;
    let fres = f0 + (vec3<f32>(1.0) - f0) * gl_pow5(max(1.0 - ndotv, 0.0));
    let spec_rep = gl_eval_ggx_direct(n, v, l_rep, vec3<f32>(0.0), f0, roughness, ndotv);
    let area = 4.0 * hw * hh;
    let rad = max(light.color_intensity.rgb, vec3<f32>(0.0)) * (light.color_intensity.w * atten);
    return (diff_col * (vec3<f32>(1.0) - fres) * diff_ff + spec_rep * clamp(area / (dc * dc + area), 0.0, 1.0)) * rad;
}

// WebGL2 parity with mesh.wgsl stylized cel ramp (bands 0.20 / 0.62 / 1.0 at N.L 0.22 / 0.66).
// Reuses existing @group(2) @binding(2) stylized_ramp_map with zero extra texture units.
fn webgl2_stylized_ramp_eval(ndotl: f32) -> vec4<f32> {
    let ndl = clamp(ndotl, 0.0, 1.0);
    var band = 0.20;
    if (ndl >= 0.66) {
        band = 1.0;
    } else if (ndl >= 0.22) {
        band = 0.62;
    }
    let ramp_uv = gl_mat_uv(vec2<f32>(ndl, 0.5), 5u);
    let sampled = textureSampleLevel(stylized_ramp_map, stylized_ramp_sampler, ramp_uv, 0.0).rgb;
    let ramp = select(vec3<f32>(1.0), sampled, material.texture_flags_extra.y != 0u);
    return vec4<f32>(ramp, band);
}

fn gl_eval_local_lights(
    wp: vec3<f32>,
    n: vec3<f32>,
    v: vec3<f32>,
    diff_col: vec3<f32>,
    f0: vec3<f32>,
    roughness: f32,
    ndotv: f32
) -> vec3<f32> {
    let count = min(scene_lights.grid_and_count.w, 16u);
    if (count == 0u) {
        return vec3<f32>(0.0);
    }
    var accum = vec3<f32>(0.0);
    for (var i = 0u; i < 16u; i = i + 1u) {
        if (i >= count) {
            break;
        }
        let light = scene_lights.lights[i];
        let light_type = u32(round(light.direction_type.w));
        if (light_type == 0u) {
            let d2 = dot(light.direction_type.xyz, light.direction_type.xyz);
            let l_dir = select(
                vec3<f32>(0.0, 1.0, 0.0),
                light.direction_type.xyz * inverseSqrt(max(d2, 1.0e-8)),
                d2 > 1.0e-8
            );
            let radiance = light.color_intensity.rgb * max(light.color_intensity.w, 0.0);
            accum += gl_eval_ggx_direct(n, v, l_dir, diff_col, f0, roughness, ndotv) * radiance;
            continue;
        }
        if (light_type == 3u) {
            accum += eval_webgl2_emissive_ltc_rect(
                light, wp, n, v, diff_col, f0, roughness, ndotv
            );
            continue;
        }
        // Skip disk (4u), sphere (5u), tube (6u), and unknown types until analytical WebGL2 support lands.
        if (light_type != 1u && light_type != 2u) {
            continue;
        }
        let to_light = light.position_radius.xyz - wp;
        let dist_sq = dot(to_light, to_light);
        let radius = max(light.position_radius.w, 0.05);
        if (dist_sq >= radius * radius || dist_sq <= 1e-8) {
            continue;
        }
        let dist = sqrt(dist_sq);
        let l_dir = to_light / dist;
        let ratio = dist / radius;
        let r2 = ratio * ratio;
        let window = clamp(1.0 - r2 * r2, 0.0, 1.0);
        var atten = (window * window) / (dist_sq + 0.05);
        if (light_type == 2u) {
            let sd2 = dot(light.direction_type.xyz, light.direction_type.xyz);
            let spot_dir = select(
                vec3<f32>(0.0, -1.0, 0.0),
                light.direction_type.xyz * inverseSqrt(max(sd2, 1.0e-8)),
                sd2 > 1.0e-8
            );
            let cos_ang = dot(-l_dir, spot_dir);
            let cos_outer = light.shape_or_cone.y;
            let cos_inner = max(light.shape_or_cone.x, cos_outer + 0.001);
            let cone = clamp((cos_ang - cos_outer) / (cos_inner - cos_outer), 0.0, 1.0);
            atten *= cone * cone;
        }
        if (atten > 1e-5) {
            let radiance = light.color_intensity.rgb * (max(light.color_intensity.w, 0.0) * atten);
            accum += gl_eval_ggx_direct(n, v, l_dir, diff_col, f0, roughness, ndotv) * radiance;
        }
    }
    return accum;
}

@fragment
fn fragment_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let to_eye = camera._padding0.yzw - in.world_position;
    let dist = length(to_eye);
    let v = select(vec3<f32>(0.0, 0.0, 1.0), to_eye / max(dist, 1e-6), dist > 1e-6);
    let double_sided = (material.flags.z & 2u) != 0u;
    let n_un = normalize(in.normal);
    let side = select(1.0, -1.0, double_sided && dot(n_un, to_eye) < 0.0);
    let n_g = n_un * side;

    var base = material.base_color;
    if (material.flags.y != 0u) {
        base *= in.color;
    }
    var n = n_g;
    var metallic = clamp(material.factors.x, 0.0, 1.0);
    var roughness = clamp(material.factors.y, 0.045, 1.0);
    var baked_ao = 1.0;
    var emissive = material.emissive.rgb;

    if (!SKIP_ABSENT_MATERIAL_MAPS || material.texture_flags.x != 0u) {
        let s = textureSample(material_array_map, material_array_sampler, gl_mat_uv(in.uv0, 0u), 0);
        if (material.texture_flags.x != 0u) {
            base *= vec4<f32>(gl_srgb_to_linear(s.rgb), s.a);
        }
    }
    if (material.coverage.x == 1u && base.a < material.factors.w) {
        discard;
    }
    if (!SKIP_ABSENT_MATERIAL_MAPS || material.texture_flags.y != 0u) {
        let ns = textureSample(material_array_map, material_array_sampler, gl_mat_uv(in.uv0, 1u), 1);
        if (material.texture_flags.y != 0u) {
            var enc = ns.xyz * 2.0 - vec3<f32>(1.0);
            if (ns.b < 0.02) {
                enc.z = sqrt(max(1.0 - dot(enc.xy, enc.xy), 0.0));
            }
            let nscale = bitcast<f32>(material.texture_flags_extra.w);
            let tr = in.tangent.xyz - n_g * dot(n_g, in.tangent.xyz);
            let t = select(vec3<f32>(1.0, 0.0, 0.0), normalize(tr), dot(tr, tr) > 1e-6);
            let b = normalize(cross(n_g, t)) * in.tangent.w * side;
            n = normalize(t * (enc.x * nscale) + b * (enc.y * nscale) + n_g * max(enc.z, 0.01));
        }
    }
    if (!SKIP_ABSENT_MATERIAL_MAPS || material.texture_flags.z != 0u || material.texture_flags.w != 0u) {
        let orm = textureSample(material_array_map, material_array_sampler, gl_mat_uv(in.uv0, 2u), 2);
        if (material.texture_flags.z != 0u) {
            roughness = clamp(orm.g, 0.045, 1.0);
            metallic = clamp(select(metallic * orm.b, orm.b, abs(material.factors.x - 1.0) <= 0.02), 0.0, 1.0);
        }
        if (material.texture_flags.w != 0u) {
            let ao_s = bitcast<f32>(material.texture_flags_extra.z);
            baked_ao = mix(1.0, orm.r, clamp(ao_s, 0.0, 1.0));
        }
    }
    let emissive_scale = max(material.emissive.w, 1.0);
    if (!SKIP_ABSENT_MATERIAL_MAPS || material.texture_flags_extra.x != 0u) {
        let es = textureSample(material_array_map, material_array_sampler, gl_mat_uv(in.uv0, 4u), 3).rgb;
        if (material.texture_flags_extra.x != 0u) {
            emissive = vec3<f32>(material.emissive.rgb) * gl_srgb_to_linear(es) * emissive_scale;
        }
    }

    let screen_ao = gl_sample_screen_ao(in.clip_position.xy);
    let ao = min(baked_ao, screen_ao);
    let is_foliage = (material.coverage.x == 1u) || ((material.flags.z & 5u) != 0u);
    let foliage_mask = select(0.0, 1.0, is_foliage);
    let canopy_inner_ao = mix(1.0, mix(0.42, 1.0, smoothstep(-0.35, 0.75, n.y)), foliage_mask);

    let raw_sun = vec3<f32>(camera._padding1.w, camera._padding2.x, camera._padding2.y);
    let l_dir = select(vec3<f32>(0.35, 0.82, 0.45), normalize(raw_sun), dot(raw_sun, raw_sun) > 1e-6);
    let sun_i = max(camera._padding2.z, 0.0);
    let amb_i = clamp(camera._padding2.w, 0.0, 2.0);
    let sun_elev = clamp(l_dir.y, -1.0, 1.0);
    let sun_col = gl_planck_solar_chromaticity(sun_elev) * (sun_i * 2.0);

    let ndotv = clamp(dot(n, v), 1e-4, 1.0);
    let ndotl = max(dot(n, l_dir), 0.0);
    let f0 = mix(vec3<f32>(0.04 * material.factors.z), base.rgb, metallic);
    let diff_col = base.rgb * (1.0 - metallic);
    let shadow = gl_sample_sun_shadow(in.world_position, n_g, l_dir, in.view_depth, in.clip_position.xy);

    let local_light = gl_eval_local_lights(in.world_position, n, v, diff_col, f0, roughness, ndotv);
    var direct = gl_eval_ggx_direct(n, v, l_dir, diff_col, f0, roughness, ndotv) * sun_col * shadow;
    direct += local_light;

    // PROSPECT-D foliar transmittance + restrained cuticular wax sheen (SHD-11).
    if (foliage_mask > 0.0) {
        let back_l = max(dot(v, -l_dir), 0.0);
        let leaf_path = 0.42 / max(ndotv, 0.28);
        let chl_sigma4 = vec4<f32>(3.40, 0.48, 1.75, 3.10);
        let prospect_tau4 = exp(-chl_sigma4 * leaf_path);
        let sggx_velvet = (pow(max(1.0 - ndotv, 1e-6), 2.8) / max(ndotv + roughness, 0.25)) * (0.14 + 0.36 * ndotl);
        let trans_phase = pow(max(back_l, 1e-6), 2.6) * (0.38 + 0.62 * (1.0 - ndotl));
        let foliar_rad4 = prospect_tau4 * (trans_phase * 0.62) + (vec4<f32>(0.04) + prospect_tau4 * 0.22) * (sggx_velvet * 0.14);
        let foliar_rgb = vec3<f32>(
            dot(foliar_rad4, vec4<f32>(0.08, 0.34, 0.46, 0.16)),
            dot(foliar_rad4, vec4<f32>(0.06, 0.72, 0.20, 0.02)),
            dot(foliar_rad4, vec4<f32>(0.36, 0.10, 0.02, 0.00))
        );
        direct += base.rgb * foliar_rgb * sun_col * (foliage_mask * 1.75 * (0.30 + 0.70 * shadow));
    }

    // Split-sum cubemap IBL with BRDF LUT and (1 - roughness)^2 grazing Fresnel attenuation (SHD-01/SHD-05/SHD-06).
    let rough_atten = (1.0 - roughness) * (1.0 - roughness);
    let sky_day = smoothstep(-0.08, 0.25, sun_elev);
    let hemi_up = mix(vec3<f32>(0.04, 0.06, 0.12), vec3<f32>(0.34, 0.46, 0.68), sky_day);
    let hemi_dn = mix(vec3<f32>(0.02, 0.02, 0.03), vec3<f32>(0.14, 0.12, 0.09), sky_day);
    let hemi = mix(hemi_dn, hemi_up, n.y * 0.5 + 0.5);
    let ibl_irr = textureSampleLevel(ibl_irradiance_cube, ibl_sampler, n, 0.0).rgb;
    let has_ibl = max(ibl_irr.r, max(ibl_irr.g, ibl_irr.b)) > 1e-4;
    let eff_irr = select(hemi * 0.65, ibl_irr, has_ibl) * (max(amb_i, 0.0) * 1.15);

    let refl_dir = reflect(-v, n);
    let ibl_spec = textureSampleLevel(ibl_specular_cube, ibl_sampler, refl_dir, roughness * 4.0).rgb;
    let brdf = gl_sample_brdf_lut(ndotv, roughness);
    let grazing_atten = mix(rough_atten, 1.0, metallic);
    let dfg_ess = max(brdf.x + brdf.y, 0.25);
    let multi_scatter = vec3<f32>(1.0) + f0 * (1.0 / dfg_ess - 1.0);
    let spec_fresnel = (f0 * brdf.x + vec3<f32>(brdf.y * grazing_atten)) * multi_scatter;
    let ibl_f = f0 + (max(vec3<f32>(1.0 - roughness), f0) - f0) * gl_pow5(1.0 - ndotv) * rough_atten;
    let k_d_ibl = max(vec3<f32>(1.0) - ibl_f, vec3<f32>(0.0));
    let ibl_spec_gain = clamp(max(amb_i, 0.0) * 2.5 + max(sun_i, 0.0) * 0.25, 0.0, 1.0);
    let spec_occ = clamp(
        pow(max(ndotv + ao, 1e-4), exp2(-16.0 * roughness - 1.0)) - 1.0 + ao,
        0.0,
        1.0
    );
    let ambient = (diff_col * k_d_ibl * eff_irr * canopy_inner_ao
        + ibl_spec * spec_fresnel * ibl_spec_gain * spec_occ * (1.0 - 0.88 * foliage_mask))
        * ao * max(observer.epistemic_q, 0.1);

    var color = vec3<f32>(0.0);
    if (material.flags.x == 1u) {
        let stylized = webgl2_stylized_ramp_eval(ndotl);
        let facing = clamp(abs(n.z), 0.0, 1.0);
        let rim = pow(max(1.0 - facing, 1.0e-6), 3.0);
        let stylized_amb = base.rgb * (amb_i * ao) * stylized.rgb;
        let stylized_indirect = mix(stylized_amb, diff_col * eff_irr * ao, select(0.0, 0.35, has_ibl && amb_i > 1e-4));
        color = stylized_indirect
            + base.rgb * gl_planck_solar_chromaticity(sun_elev) * (stylized.a * sun_i * 2.0 * shadow) * stylized.rgb
            + local_light * stylized.rgb
            + emissive
            + base.rgb * rim * 0.12;
    } else {
        color = direct + ambient + emissive;
    }
    if (atmosphere.height.w > 0.5 && atmosphere.fog_color_density.w > 0.0) {
        let to_frag = in.world_position - camera._padding0.yzw;
        let view_ray = to_frag / max(dist, 1e-4);
        let mean_h = max(0.0, 0.5 * (in.world_position.y + camera._padding0.y) - atmosphere.height.x);
        let h_dens = atmosphere.fog_color_density.w * exp(-atmosphere.height.y * mean_h);
        let fog_a = clamp(1.0 - exp(-h_dens * dist), 0.0, atmosphere.height.z);
        let sun_align = max(dot(view_ray, l_dir), 0.0);
        let mie_glow = vec3<f32>(1.18, 0.92, 0.66) * (pow(max(sun_align, 1.0e-6), 6.0) * 0.45);
        color = mix(color, atmosphere.fog_color_density.rgb + mie_glow, fog_a);
    }

    let lin = max(color, vec3<f32>(0.0));
    let mapped = gl_tonemap_agx_punchy(lin);
    let encoded = select(mapped, gl_linear_to_srgb(mapped), u_encode_srgb != 0u);
    let alpha = select(1.0, base.a, material.coverage.x == 2u);
    return vec4<f32>(encoded, alpha);
}

@fragment
fn picking_fragment_main(in: VertexOutput) -> @location(0) u32 {
    let use_vc = material.flags.y != 0u;
    let va = select(1.0, in.color.a, use_vc);
    let bs = select(vec4<f32>(1.0), textureSample(material_array_map, material_array_sampler, gl_mat_uv(in.uv0, 0u), 0), material.texture_flags.x != 0u);
    let alpha = material.base_color.a * va * bs.a;
    if (material.coverage.x == 1u && alpha < material.factors.w) {
        discard;
    }
    if (material.coverage.x == 2u && alpha < 0.05) {
        discard;
    }
    return 0x80000000u | in.instance_index;
}
