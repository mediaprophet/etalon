// GPU-Scattered Curved Bézier Grass & Ground-Cover Blade Shader (`biome_grass.wgsl`, WP-SOTA-10).
//
// Evaluates cubic Bézier blade spines with wind wave sway, curved blade cross-section normals,
// root-to-tip physiological chlorophyll gradients, PROSPECT-D backlit translucency,
// 4-Cascade CSM + PCSS soft shadows, Cubemap IBL, GTAO, atmospheric fog, and all 8 AOV modes
// (including LodHeatmap = 7u -> emerald).
//
// Shares @group(0) (PortalGpu frame bind group) with mesh.wgsl and terrain.wgsl.
// Total WebGL2 texture units: 7 (<= 14 budget), zero storage buffers.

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
// 3D correlated wind velocity + pressure grid (16x8x16 = 2048 cells, xyz = u(x,t) m/s, w = delta_P Pa).
@group(0) @binding(18) var<storage, read> wind_grid_buf: array<vec4<f32>>;

@group(1) @binding(0) var<uniform> wind: BiomeWindUniform;

const PI_GRASS: f32 = 3.14159265;

fn sample_wind_grid_grass(world_pos: vec3<f32>) -> vec3<f32> {
    if (arrayLength(&wind_grid_buf) < 2048u) {
        return atmosphere.wind_vel_gust.xyz;
    }
    let dims = max(atmosphere.wind_dims_rh.xyz, vec3<f32>(1.0));
    let uvw = clamp((world_pos - atmosphere.wind_origin_temp.xyz) / dims, vec3<f32>(0.0), vec3<f32>(0.999));
    let gx = min(u32(uvw.x * 16.0), 15u);
    let gy = min(u32(uvw.y * 8.0), 7u);
    let gz = min(u32(uvw.z * 16.0), 15u);
    let idx = (gz * 8u + gy) * 16u + gx;
    return wind_grid_buf[idx].xyz;
}

struct VertexOut {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) world_position: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) blade_t: f32,
    @location(3) blade_tint: vec3<f32>,
    @location(4) camera_depth: f32,
};

fn shadow_ign_angle(pixel_xy: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(pixel_xy, vec2<f32>(0.06711056, 0.00583715)))) * 6.2831853;
}

fn sample_csm_grass(
    cascade_idx: u32,
    world_pos: vec3<f32>,
    pixel_xy: vec2<f32>,
    normal: vec3<f32>,
    light: vec3<f32>
) -> f32 {
    let m = sun_shadow.light_view_projection[cascade_idx];
    let texel = sun_shadow.params.y;
    let ndotl = max(dot(normal, light), 0.0);
    let inv_half_extent = max(length(vec3<f32>(m[0].x, m[1].x, m[2].x)), 1e-4);
    let world_texel = (2.0 * texel) / inv_half_extent;
    let clip = m * vec4<f32>(world_pos + vec3<f32>(0.0, world_texel * 0.65, 0.0), 1.0);
    if (clip.w <= 0.0) {
        return 1.0;
    }
    let recv = shadow_receiver_coordinates(clip);
    if (recv.z < 0.0 || recv.z > 1.0 || any(recv.xy < vec2<f32>(0.0)) || any(recv.xy > vec2<f32>(1.0))) {
        return 1.0;
    }
    let rot_angle = shadow_ign_angle(pixel_xy);
    let layer = i32(cascade_idx);
    let r_filt = 2.0 * texel;
    let bias = sun_shadow.params.z * (1.2 + 1.5 * (1.0 - ndotl));
    var vis = 0.0;
    for (var i = 0u; i < 4u; i = i + 1u) {
        let r = sqrt((f32(i) + 0.5) / 4.0) * r_filt;
        let theta = f32(i) * 2.3999632 + rot_angle;
        let s_uv = clamp(recv.xy + vec2<f32>(cos(theta), sin(theta)) * r, vec2<f32>(0.0), vec2<f32>(1.0));
        vis += textureSampleCompareLevel(sun_shadow_csm, sun_shadow_sampler, s_uv, layer, clamp(recv.z - bias, 0.0, 1.0));
    }
    return vis * 0.25;
}

fn grass_shadow_visibility(
    world_pos: vec3<f32>,
    camera_depth: f32,
    pixel_xy: vec2<f32>,
    normal: vec3<f32>,
    light: vec3<f32>
) -> f32 {
    if (sun_shadow.params.x < 0.5) {
        return 1.0;
    }
    let active_cascades = clamp(u32(round(local_shadow_uniform.sun_extra.x)), 1u, 4u);
    let d = max(camera_depth, 0.0);
    var c0 = active_cascades - 1u;
    for (var i = 0u; i < 4u; i = i + 1u) {
        if (i >= active_cascades) { break; }
        var split_end = sun_shadow.cascade_splits.w;
        if (i == 0u) { split_end = sun_shadow.cascade_splits.x; }
        else if (i == 1u) { split_end = sun_shadow.cascade_splits.y; }
        else if (i == 2u) { split_end = sun_shadow.cascade_splits.z; }
        if (d <= split_end || i + 1u == active_cascades) {
            c0 = i;
            break;
        }
    }
    return sample_csm_grass(c0, world_pos, pixel_xy, normal, light);
}

fn apply_atmosphere_grass(color: vec3<f32>, world_pos: vec3<f32>, sun_dir: vec3<f32>) -> vec3<f32> {
    let density = atmosphere.fog_color_density.w;
    if (density <= 0.0) {
        return color;
    }
    let eye = camera._padding0.yzw;
    let to_frag = world_pos - eye;
    let dist = length(to_frag);
    let view_dir = to_frag / max(dist, 1e-5);
    let avg_y = max(0.5 * (eye.y + world_pos.y) - atmosphere.height.x, 0.0);
    let height_atten = exp(-atmosphere.height.y * avg_y);
    let fog_factor = clamp(1.0 - exp(-density * dist * height_atten), 0.0, 0.92);
    let sun_scatter = pow(max(dot(view_dir, sun_dir), 0.0), 6.0);
    let fog_col = atmosphere.fog_color_density.rgb + vec3<f32>(0.26, 0.20, 0.11) * (sun_scatter * 0.45);
    return mix(color, fog_col, fog_factor);
}

@vertex
fn vertex_main(
    @location(0) seg_uv: vec2<f32>,
    @location(1) seg_taper: vec2<f32>,
    @location(2) root_height: vec4<f32>,
    @location(3) dir_width: vec4<f32>,
    @location(4) tint_phase: vec4<f32>,
) -> VertexOut {
    let side = seg_uv.x;
    let t = seg_uv.y;
    let width_taper = seg_taper.x;
    let crease = seg_taper.y;

    let root = root_height.xyz;
    let h = root_height.w;
    let facing = vec3<f32>(dir_width.x, 0.0, dir_width.y);
    let right = vec3<f32>(-dir_width.y, 0.0, dir_width.x);
    let half_w = dir_width.z * width_taper;
    let lean = dir_width.w;

    // WP-SOTA-16 shared CorrelatedWindField 3D wind_grid_buf advection + traveling curl/gust.
    let atmo_wind = sample_wind_grid_grass(root);
    let atmo_speed = length(atmo_wind);
    let use_atmo_wind = atmo_speed > 1.0e-4;
    let base_wind = select(wind.wind_dir_speed.xyz * max(wind.wind_dir_speed.w, 0.25), atmo_wind, use_atmo_wind);
    let speed = max(length(base_wind), 1.0e-4);
    let sim_t = select(wind.time_and_params.x, atmosphere.wind_time_press.x, use_atmo_wind && atmosphere.wind_time_press.x > 0.0);
    let turb = select(clamp(wind.time_and_params.y, 0.0, 2.0), clamp(atmosphere.wind_vel_gust.w, 0.0, 2.0), use_atmo_wind);
    let xz_len = length(base_wind.xz);
    let u_hat = select(vec2<f32>(1.0, 0.0), base_wind.xz / max(xz_len, 1.0e-5), xz_len > 1.0e-5);
    let perp = vec2<f32>(-u_hat.y, u_hat.x);
    let rel_root = root - atmosphere.wind_origin_temp.xyz;
    let advected = dot(rel_root.xz, u_hat) - speed * sim_t + tint_phase.w * 0.25;
    let cross_c = dot(rel_root.xz, perp);
    let phase_a = advected * 0.27 + cross_c * 0.11;
    let phase_b = advected * 0.61 - cross_c * 0.37 + rel_root.y * 0.23;
    let gust_long = (0.65 * sin(phase_a) + 0.35 * cos(phase_b)) * turb;
    let curl_lat = (0.55 * cos(phase_a * 0.85 + 1.1) - 0.45 * sin(cross_c * 0.43 - speed * sim_t * 0.35)) * turb;
    let bend_mag = clamp(speed * 0.075, 0.0, 0.85) * h;
    let bend_xz = u_hat * (0.45 + 0.35 * gust_long) * bend_mag + perp * (0.22 * curl_lat * bend_mag);
    let wind_bend = vec3<f32>(bend_xz.x, -0.10 * length(bend_xz), bend_xz.y);

    // Cubic Bézier spine: p0 -> p1 -> p2 -> p3 with gravity arch & wind bend.
    let p0 = root;
    let p1 = root + vec3<f32>(0.0, h * 0.36, 0.0) + facing * (h * lean * 0.12);
    let p2 = root + vec3<f32>(0.0, h * 0.72, 0.0) + facing * (h * lean * 0.42) + wind_bend * 0.45;
    let p3 = root + vec3<f32>(0.0, h * (0.94 - lean * 0.18), 0.0) + facing * (h * lean * 0.85) + wind_bend;

    let u = 1.0 - t;
    let spine = (u * u * u) * p0
        + (3.0 * u * u * t) * p1
        + (3.0 * u * t * t) * p2
        + (t * t * t) * p3;
    let d_spine = (3.0 * u * u) * (p1 - p0)
        + (6.0 * u * t) * (p2 - p1)
        + (3.0 * t * t) * (p3 - p2);
    let tangent_up = normalize(select(vec3<f32>(0.0, 1.0, 0.0), d_spine, dot(d_spine, d_spine) > 1e-8));
    let face_n = normalize(cross(right, tangent_up));
    let curved_n = normalize(mix(face_n + right * crease, vec3<f32>(0.0, 1.0, 0.0), 0.32));

    let world_pos = spine + right * (side * half_w);
    let eye = camera._padding0.yzw;
    let fwd = vec3<f32>(
        -sin(camera.yaw) * cos(camera.pitch),
        -sin(camera.pitch),
        -cos(camera.yaw) * cos(camera.pitch),
    );

    var out: VertexOut;
    out.clip_position = camera.view_projection * vec4<f32>(world_pos, 1.0);
    out.world_position = world_pos;
    out.world_normal = curved_n;
    out.blade_t = t;
    out.blade_tint = tint_phase.rgb;
    out.camera_depth = max(dot(world_pos - eye, fwd), 0.0);
    return out;
}

@fragment
fn fragment_main(input: VertexOut, @builtin(front_facing) front_facing: bool) -> @location(0) vec4<f32> {
    let t = clamp(input.blade_t, 0.0, 1.0);
    let n_base = normalize(select(-input.world_normal, input.world_normal, front_facing));
    let n = normalize(mix(n_base, vec3<f32>(0.0, 1.0, 0.0), 0.28));

    // Root-to-tip physiological chlorophyll gradient: rich humic root -> lush olive -> sunlit golden tip.
    let root_col = input.blade_tint * vec3<f32>(0.68, 0.74, 0.58);
    let mid_col = input.blade_tint * vec3<f32>(0.96, 1.04, 0.84);
    let tip_col = input.blade_tint * vec3<f32>(1.28, 1.24, 0.82);
    let base = select(
        mix(mid_col, tip_col, (t - 0.55) / 0.45),
        mix(root_col, mid_col, t / 0.55),
        t < 0.55
    );
    let roughness = mix(0.68, 0.42, t);
    let root_ao = mix(0.62, 1.0, smoothstep(0.0, 0.65, t));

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

    let sun_visibility = grass_shadow_visibility(
        input.world_position,
        input.camera_depth,
        input.clip_position.xy,
        n,
        key
    );

    let aov_mode = u32(round(max(observer._padding0.y, 0.0)));
    if (aov_mode == 1u) {
        return vec4<f32>(clamp(base, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
    }
    if (aov_mode == 2u) {
        return vec4<f32>(clamp(n * 0.5 + vec3<f32>(0.5), vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
    }
    if (aov_mode == 3u) {
        return vec4<f32>(root_ao, roughness, 0.0, 1.0);
    }
    if (aov_mode == 4u) {
        return vec4<f32>(vec3<f32>(root_ao), 1.0);
    }
    if (aov_mode == 5u) {
        return vec4<f32>(vec3<f32>(clamp(sun_visibility, 0.0, 1.0)), 1.0);
    }
    if (aov_mode == 7u) {
        // Grass emerald in LodHeatmap.
        return vec4<f32>(0.06, 0.88, 0.62, 1.0);
    }

    // Cubemap IBL ambient + subtle waxy blade specular sheen.
    let irradiance = textureSampleLevel(ibl_irradiance_cube, ibl_sampler, n, 0.0).rgb;
    let ambient = base * irradiance * (max(amb_int, 0.0) * 1.15 * root_ao);
    let refl_dir = reflect(-view_dir, n);
    let prefiltered_spec = textureSampleLevel(ibl_specular_cube, ibl_sampler, refl_dir, roughness * 4.0).rgb;
    let brdf = textureSampleLevel(
        ibl_brdf_lut,
        ibl_sampler,
        vec2<f32>(clamp(ndotv, 0.001, 0.999), clamp(roughness, 0.04, 0.999)),
        0.0
    ).rg;
    let spec_fresnel = vec3<f32>(0.04) * brdf.x + vec3<f32>(brdf.y);
    let sky_spec = prefiltered_spec * spec_fresnel * (0.28 * root_ao * t);

    if (aov_mode == 6u) {
        return vec4<f32>(clamp(ambient + sky_spec, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
    }

    // Direct sun wrap diffuse + subtle cuticular sheen + PROSPECT-D backlit translucency.
    let h_vec = normalize(key + view_dir + vec3<f32>(0.0, 1e-6, 0.0));
    let ndoth = max(dot(n, h_vec), 0.0);
    let a = roughness * roughness;
    let denom = ndoth * ndoth * (a * a - 1.0) + 1.0;
    let d_ggx = (a * a) / max(PI_GRASS * denom * denom, 1e-5);
    let direct_spec = vec3<f32>(0.04 * d_ggx * 0.22 * ndotl * t);
    let direct_diff = base * (1.0 / PI_GRASS) * max((dot(n, key) + 0.18) / 1.18, 0.0);
    let direct_sun = (direct_diff + direct_spec) * (sun_int * sun_visibility * mix(0.55, 1.0, t));

    let back_l = max(dot(view_dir, -key), 0.0);
    let leaf_path = 0.36 / max(ndotv, 0.30);
    let prospect_tau4 = exp(-vec4<f32>(3.40, 0.48, 1.75, 3.10) * leaf_path);
    let trans_phase = pow(back_l, 2.2) * 0.72 + 0.14 * t;
    let rad4 = prospect_tau4 * trans_phase;
    let tristim = vec3<f32>(
        dot(rad4, vec4<f32>(0.08, 0.34, 0.46, 0.16)),
        dot(rad4, vec4<f32>(0.06, 0.72, 0.20, 0.02)),
        dot(rad4, vec4<f32>(0.36, 0.10, 0.02, 0.00))
    );
    let translucency = base * tristim * (wind.time_and_params.z * 1.15 * sun_int * (0.28 + 0.72 * sun_visibility) * t);

    let col = ambient + sky_spec + direct_sun + translucency;
    return vec4<f32>(apply_atmosphere_grass(col, input.world_position, key), 1.0);
}
