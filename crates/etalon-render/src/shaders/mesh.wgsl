// Triangle-mesh renderer — imported OBJ / STL / GLB surfaces (Phase 1.2,
// RENDERER_IMPLEMENTATION_PLAN.md). Uses an area-weighted normal stream for
// smooth legacy direct lighting. Shares the orbit camera with projector/ambient.

override SKIP_ABSENT_MATERIAL_MAPS: bool = false;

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

@group(0) @binding(0) var<uniform> camera: Camera;
@group(0) @binding(1) var<uniform> observer: ObserverStandpoint;
// Per-artefact model transform (Phase 2): the kinematic-joint pose, identity when not animating.
@group(1) @binding(0) var<uniform> model: mat4x4<f32>;
struct GpuSkinMotor {
    r: vec4<f32>,
    d: vec4<f32>,
};
struct SkinningPaletteUniform {
    counts_and_flags: vec4<u32>,
    morph_weights: array<vec4<f32>, 4>,
    motors: array<GpuSkinMotor, 128>,
};
@group(1) @binding(1) var<uniform> skinning: SkinningPaletteUniform;
// Resizable >= 2,048-joint dual-quaternion skinning palette storage buffer (WebGPU/Native).
@group(1) @binding(2) var<storage, read> skinning_motors: array<GpuSkinMotor>;
// Decision #7: SVT indirection page table and physical tile cache live in @group(1),
// freeing @group(2) @binding(5) unambiguously for emissive_map.
@group(1) @binding(3) var svt_indirection_map: texture_2d<f32>;
@group(1) @binding(4) var svt_physical_atlas_map: texture_2d<f32>;
@group(1) @binding(5) var svt_atlas_sampler: sampler;
struct MeshInstance {
    world_from_local: mat4x4<f32>,
    normal_from_local: mat3x3<f32>,
    semantic_id: vec2<u32>,
    orientation_sign: f32,
    _padding: u32,
};
@group(3) @binding(0) var<storage, read> mesh_instances: array<MeshInstance>;

struct Material {
    base_color: vec4<f32>,
    emissive: vec4<f32>,
    factors: vec4<f32>, // metallic, roughness, dielectric specular, alpha cutoff
    flags: vec4<u32>,   // model; vertex colour; bit 0 wind / bit 1 double-sided; receives shadow
    texture_flags: vec4<u32>, // base, normal, metallic-roughness, occlusion
    texture_flags_extra: vec4<u32>, // emissive, stylized ramp, AO strength bits, normal scale bits
    coverage: vec4<u32>, // 0 opaque, 1 mask, 2 blend
    sampler_modes: vec4<u32>, // six packed 7-bit min-filter/U/V address records
    uv_transform: array<vec4<f32>, 12>,
    coat_params: vec4<f32>,            // weight, roughness, ior, thin_walled
    subsurface_params: vec4<f32>,      // radius_rgb, weight
    sheen_params: vec4<f32>,           // color_rgb, roughness
    anisotropy_params: vec4<f32>,      // strength, cos_rot, sin_rot, sss_anisotropy
    transmission_params: vec4<f32>,    // weight, ior, attenuation_distance, height_scale
    attenuation_color_film: vec4<f32>, // attenuation_rgb, thin_film_nm
    detail_params: vec4<f32>,          // detail_scale_m, normal_strength, roughness_strength, mat5_active
    svt_params: vec4<f32>,             // virtual_width, virtual_height, tile_size, gutter_px
    svt_atlas_info: vec4<f32>,         // atlas_width_px, atlas_height_px, slot_stride_px, max_mip
    svt_udim_info: vec4<f32>,          // udim_cols, udim_rows, min_allowed_mip, indirection_max_mip
};
@group(2) @binding(0) var<uniform> material: Material;
@group(2) @binding(1) var base_color_map: texture_2d<f32>;
@group(2) @binding(2) var normal_map: texture_2d<f32>;
@group(2) @binding(3) var metallic_roughness_map: texture_2d<f32>;
@group(2) @binding(4) var occlusion_map: texture_2d<f32>;
@group(2) @binding(5) var emissive_map: texture_2d<f32>;
@group(2) @binding(6) var stylized_ramp_map: texture_2d<f32>;
@group(2) @binding(7) var base_color_sampler: sampler;
@group(2) @binding(8) var normal_sampler: sampler;
@group(2) @binding(9) var metallic_roughness_sampler: sampler;
@group(2) @binding(10) var occlusion_sampler: sampler;
@group(2) @binding(11) var emissive_sampler: sampler;
@group(2) @binding(12) var stylized_ramp_sampler: sampler;

// Fixed-size, texture-independent probe source data. The CPU only packs authored probe inputs;
// this shader performs the bounded blend so a CPU lighting result is never masqueraded as a bind.
struct EnvironmentProbe {
    position_radius: vec4<f32>,
    irradiance: vec4<f32>,
    specular_levels: array<vec4<f32>, 5>,
    dominant_valid: vec4<f32>,
};
struct EnvironmentLighting {
    metadata: vec4<u32>, // probe count, usable probe count, reserved, reserved
    direct_fallback: vec4<f32>,
    probes: array<EnvironmentProbe, 4>,
};
@group(2) @binding(13) var<uniform> environment: EnvironmentLighting;

struct Csm4ShadowUniform {
    light_view_projection: array<mat4x4<f32>, 4>,
    cascade_splits: vec4<f32>,
    params: vec4<f32>, // enabled, inverse size, receiver bias, blend band fraction
};
@group(0) @binding(2) var sun_shadow_csm: texture_depth_2d_array;
@group(0) @binding(3) var local_shadow_atlas: texture_depth_2d;
@group(0) @binding(4) var sun_shadow_sampler: sampler_comparison;
@group(0) @binding(5) var<uniform> sun_shadow: Csm4ShadowUniform;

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
@group(0) @binding(6) var dynamic_ao_map: texture_2d<f32>;
@group(0) @binding(7) var dynamic_ao_surface: texture_2d<f32>;
@group(0) @binding(8) var<uniform> dynamic_ao: AoUniform;

struct AtmosphereUniform {
    fog_color_density: vec4<f32>, // linear RGB + extinction density
    height: vec4<f32>,            // base height, falloff, maximum opacity, enabled
    wind_origin_temp: vec4<f32>,  // xyz = grid origin (m), w = ambient_temp_k
    wind_dims_rh: vec4<f32>,      // xyz = grid extent (m), w = relative_humidity [0, 1]
    wind_vel_gust: vec4<f32>,     // xyz = macro wind u (m/s), w = turbulence_intensity
    wind_time_press: vec4<f32>,   // x = sim_time_s, y = pressure_trough_pa, z = buoyancy_scale, w = flags
};
@group(0) @binding(9) var<uniform> atmosphere: AtmosphereUniform;
@group(0) @binding(10) var ibl_irradiance_cube: texture_cube<f32>;
@group(0) @binding(11) var ibl_specular_cube: texture_cube<f32>;
@group(0) @binding(12) var ibl_brdf_lut: texture_2d<f32>;
@group(0) @binding(13) var ibl_sampler: sampler;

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
    atlas_params: vec4<f32>, // active_slot_count, inv_atlas_res, pcf_radius_texels, normal_bias
    sun_extra: vec4<f32>,    // active_cascades, pcss_light_size, camera_near, pcss_enabled
    slots: array<LocalShadowAtlasSlot, 8>,
};

@group(0) @binding(14) var<uniform> scene_lights: SceneLightsUniform;
@group(0) @binding(15) var<uniform> cluster_masks: ClusterLightMasksUniform;
@group(0) @binding(16) var<uniform> local_shadow_uniform: LocalShadowAtlasUniform;

struct DdgiVolumeUniform {
    origin_enabled: vec4<f32>,
    spacing_bias: vec4<f32>,
    grid_counts: vec4<u32>,
    atlas_dims: vec4<f32>,
    probe_texels: vec4<f32>,
    params: vec4<f32>,
};
// When ddgi_volume.origin_enabled.w > 0.5, `@binding(12) ibl_brdf_lut` is the packed Rgba16Float
// DDGI+BRDF atlas (Band 0: octahedral irradiance, Band 1: Chebyshev visibility, Band 2: 128x128 GGX BRDF LUT),
// preserving exact 14/14 WebGL2 texture units (13 textures + 1 emulated mesh_instances SSBO).
@group(0) @binding(17) var<uniform> ddgi_volume: DdgiVolumeUniform;
// 3D correlated wind velocity + pressure grid (16x8x16 = 2048 cells, xyz = u(x,t) m/s, w = delta_P Pa).
@group(0) @binding(18) var<storage, read> wind_grid_buf: array<vec4<f32>>;

fn mesh_pow5(x: f32) -> f32 {
    let x2 = x * x;
    return x2 * x2 * x;
}

fn planck_blackbody_rgb(temp_k: f32) -> vec3<f32> {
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

fn planck_solar_chromaticity(sun_elev: f32) -> vec3<f32> {
    let elev = clamp(sun_elev, -1.0, 1.0);
    let day_t = smoothstep(0.0, 0.55, elev);
    let day_temp = mix(2350.0, 5778.0, pow(day_t, 0.65));
    let twilight_t = smoothstep(-0.10, 0.02, elev);
    return mix(planck_blackbody_rgb(9800.0), planck_blackbody_rgb(day_temp), twilight_t);
}

fn sample_wind_grid_advection(world_pos: vec3<f32>) -> vec3<f32> {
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

fn sample_brdf_lut(ndotv: f32, rough: f32) -> vec2<f32> {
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

fn ddgi_oct_encode_snorm(n_in: vec3<f32>) -> vec2<f32> {
    let len_sq = dot(n_in, n_in);
    let n = select(vec3<f32>(0.0, 1.0, 0.0), n_in * inverseSqrt(max(len_sq, 1e-10)), len_sq > 1e-10);
    let inv_l1 = 1.0 / max(abs(n.x) + abs(n.y) + abs(n.z), 1e-6);
    var p = n.xy * inv_l1;
    if (n.z < 0.0) {
        let sx = select(-1.0, 1.0, p.x >= 0.0);
        let sy = select(-1.0, 1.0, p.y >= 0.0);
        p = (vec2<f32>(1.0) - abs(p.yx)) * vec2<f32>(sx, sy);
    }
    return p;
}

// Samples packed 3D DDGI octahedral irradiance + Chebyshev visibility volume.
// Returns (linear_exitant_radiance_rgb, volume_coverage_weight).
fn sample_ddgi_irradiance(world_pos: vec3<f32>, n: vec3<f32>, view_dir: vec3<f32>) -> vec4<f32> {
    if (ddgi_volume.origin_enabled.w < 0.5) {
        return vec4<f32>(0.0, 0.0, 0.0, 0.0);
    }
    let gx = ddgi_volume.grid_counts.x;
    let gy = ddgi_volume.grid_counts.y;
    let gz = ddgi_volume.grid_counts.z;
    if (gx < 2u || gy < 2u || gz < 2u) {
        return vec4<f32>(0.0, 0.0, 0.0, 0.0);
    }
    let origin = ddgi_volume.origin_enabled.xyz;
    let spacing = max(ddgi_volume.spacing_bias.xyz, vec3<f32>(1e-3));
    let p_bias = world_pos + n * ddgi_volume.spacing_bias.w + view_dir * ddgi_volume.atlas_dims.w;
    let grid_f = (p_bias - origin) / spacing;
    let max_coord = vec3<f32>(f32(gx - 1u), f32(gy - 1u), f32(gz - 1u));

    let over_lo = max(-grid_f - vec3<f32>(0.65), vec3<f32>(0.0));
    let over_hi = max(grid_f - (max_coord + vec3<f32>(0.65)), vec3<f32>(0.0));
    let outside = max(max(over_lo.x + over_hi.x, over_lo.y + over_hi.y), over_lo.z + over_hi.z);
    let vol_cov = clamp(1.0 - outside, 0.0, 1.0);
    if (vol_cov <= 1e-4) {
        return vec4<f32>(0.0, 0.0, 0.0, 0.0);
    }

    let clamped = clamp(grid_f, vec3<f32>(0.0), max_coord - vec3<f32>(1e-4));
    let base = vec3<u32>(floor(clamped));
    let alpha = clamp(grid_f - vec3<f32>(base), vec3<f32>(0.0), vec3<f32>(1.0));

    let irr_oct = ddgi_oct_encode_snorm(n) * 0.5 + vec2<f32>(0.5);
    let irr_int = ddgi_volume.probe_texels.x;
    let irr_stride = ddgi_volume.probe_texels.y;
    let vis_int = ddgi_volume.probe_texels.z;
    let vis_stride = ddgi_volume.probe_texels.w;
    let atlas_dims = max(ddgi_volume.atlas_dims.xy, vec2<f32>(1.0));
    let irr_band_h = ddgi_volume.atlas_dims.z;
    let gamma = max(ddgi_volume.params.y, 1.0);

    var sum_irr = vec3<f32>(0.0);
    var sum_w = 0.0;
    for (var i = 0u; i < 8u; i += 1u) {
        let off = vec3<u32>(i & 1u, (i >> 1u) & 1u, (i >> 2u) & 1u);
        let pc = min(base + off, vec3<u32>(gx - 1u, gy - 1u, gz - 1u));
        let col = f32(pc.z * gx + pc.x);
        let row = f32(pc.y);

        let irr_px = vec2<f32>(
            col * irr_stride + 1.0 + irr_oct.x * irr_int,
            row * irr_stride + 1.0 + irr_oct.y * irr_int
        );
        let enc_sample = textureSampleLevel(ibl_brdf_lut, ibl_sampler, irr_px / atlas_dims, 0.0);
        // Skip probes flagged inside solid geometry so dead probes never paint dark smudges.
        if (enc_sample.a < 0.25) {
            continue;
        }

        let trilin_v = mix(vec3<f32>(1.0) - alpha, alpha, vec3<f32>(off));
        let trilin = max(trilin_v.x * trilin_v.y * trilin_v.z, 1e-4);

        let probe_pos = origin + vec3<f32>(pc) * spacing;
        let to_probe = probe_pos - world_pos;
        let to_bias = probe_pos - p_bias;
        let dist_bias = length(to_bias);
        let dir_to_probe = to_probe / max(length(to_probe), 1e-4);
        let dir_from_probe = -to_bias / max(dist_bias, 1e-4);

        // Majercik 2019 smooth backface weighting (explicit square avoids pow(0, 2) UB).
        let bf_base = clamp(dot(dir_to_probe, n) * 0.5 + 0.5, 0.0, 1.0);
        let bf = bf_base * bf_base + 0.2;

        let vis_oct = ddgi_oct_encode_snorm(dir_from_probe) * 0.5 + vec2<f32>(0.5);
        let vis_px = vec2<f32>(
            col * vis_stride + 1.0 + vis_oct.x * vis_int,
            irr_band_h + row * vis_stride + 1.0 + vis_oct.y * vis_int
        );
        let moments = textureSampleLevel(ibl_brdf_lut, ibl_sampler, vis_px / atlas_dims, 0.0).rg;
        let mean_d = moments.x;
        let min_step = min(spacing.x, min(spacing.y, spacing.z));
        var cheb = 1.0;
        if (dist_bias > mean_d) {
            let variance = max(moments.y - mean_d * mean_d, max(0.08 * min_step * min_step, 0.02));
            let diff = dist_bias - mean_d;
            let p_vis = variance / (variance + diff * diff);
            cheb = max(p_vis * p_vis, 0.0);
        }

        let w = trilin * bf * max(cheb, 1e-4);
        sum_irr += max(enc_sample.rgb, vec3<f32>(0.0)) * w;
        sum_w += w;
    }
    if (sum_w <= 1e-5) {
        return vec4<f32>(0.0, 0.0, 0.0, 0.0);
    }
    let lin_irr = pow(max(sum_irr / sum_w, vec3<f32>(1e-6)), vec3<f32>(gamma));
    return vec4<f32>(lin_irr, vol_cov);
}

fn material_uv(uv: vec2<f32>, role: u32) -> vec2<f32> {
    let offset_scale = material.uv_transform[role * 2u];
    let rotation = material.uv_transform[role * 2u + 1u];
    let scaled = uv * offset_scale.zw;
    return vec2<f32>(
        rotation.x * scaled.x - rotation.y * scaled.y,
        rotation.y * scaled.x + rotation.x * scaled.y
    ) + offset_scale.xy;
}

fn material_uv_linear(duv: vec2<f32>, role: u32) -> vec2<f32> {
    let offset_scale = material.uv_transform[role * 2u];
    let rotation = material.uv_transform[role * 2u + 1u];
    let scaled = duv * offset_scale.zw;
    return vec2<f32>(
        rotation.x * scaled.x - rotation.y * scaled.y,
        rotation.y * scaled.x + rotation.x * scaled.y
    );
}

fn sampler_record(role: u32) -> u32 {
    let word = select(material.sampler_modes[0], material.sampler_modes[1], role >= 4u);
    let slot = select(role, role - 4u, role >= 4u);
    return (word >> (slot * 7u)) & 127u;
}

fn is_nearest_filter(role: u32, rho: f32) -> bool {
    let record = sampler_record(role);
    let min_filter = record & 7u;
    let min_nearest = min_filter == 0u || min_filter == 2u;
    let mag_nearest = (material.coverage.w & (1u << role)) != 0u;
    return (mag_nearest && rho <= 1.0) || (min_nearest && rho > 1.0);
}

fn nearest_texel(uv: vec2<f32>, role: u32, dims: vec2<u32>, levels: u32, rho: f32) -> vec3<i32> {
    let record = sampler_record(role);
    let min_filter = record & 7u;
    let wrap_s = (record >> 3u) & 3u;
    let wrap_t = (record >> 5u) & 3u;
    var wrapped = uv;
    if (wrap_s == 0u) { wrapped.x = clamp(wrapped.x, 0.0, 1.0); }
    if (wrap_s == 1u) {
        let phase = wrapped.x - 2.0 * floor(wrapped.x / 2.0);
        wrapped.x = select(phase, 2.0 - phase, phase > 1.0);
    }
    if (wrap_s == 2u) { wrapped.x = wrapped.x - floor(wrapped.x); }
    if (wrap_t == 0u) { wrapped.y = clamp(wrapped.y, 0.0, 1.0); }
    if (wrap_t == 1u) {
        let phase = wrapped.y - 2.0 * floor(wrapped.y / 2.0);
        wrapped.y = select(phase, 2.0 - phase, phase > 1.0);
    }
    if (wrap_t == 2u) { wrapped.y = wrapped.y - floor(wrapped.y); }
    var level = 0u;
    if (min_filter == 2u && levels > 1u) {
        let lod = clamp(log2(max(rho, 0.000001)), 0.0, f32(levels - 1u));
        level = u32(floor(lod + 0.5));
    }
    let level_dims = max(dims >> vec2<u32>(level), vec2<u32>(1u));
    let pixel = min(vec2<u32>(floor(wrapped * vec2<f32>(level_dims))), level_dims - vec2<u32>(1u));
    return vec3<i32>(vec2<i32>(pixel), i32(level));
}

fn sample_base_color(uv: vec2<f32>) -> vec4<f32> {
    if (SKIP_ABSENT_MATERIAL_MAPS && material.texture_flags.x == 0u) { return vec4<f32>(1.0); }
    let sampled = textureSample(base_color_map, base_color_sampler, uv);
    let dims = textureDimensions(base_color_map, 0);
    let dx = dpdx(uv) * vec2<f32>(dims);
    let dy = dpdy(uv) * vec2<f32>(dims);
    let rho = max(length(dx), length(dy));
    if ((material.coverage.y & 1u) != 0u && is_nearest_filter(0u, rho)) {
        let p = nearest_texel(uv, 0u, dims, 1u, rho);
        return textureLoad(base_color_map, p.xy, p.z);
    }
    return sampled;
}

fn sample_base_color_grad(uv: vec2<f32>, duv_dx: vec2<f32>, duv_dy: vec2<f32>) -> vec4<f32> {
    if (SKIP_ABSENT_MATERIAL_MAPS && material.texture_flags.x == 0u) { return vec4<f32>(1.0); }
    let sampled = textureSampleGrad(base_color_map, base_color_sampler, uv, duv_dx, duv_dy);
    let dims = textureDimensions(base_color_map, 0);
    let rho = max(length(duv_dx * vec2<f32>(dims)), length(duv_dy * vec2<f32>(dims)));
    if ((material.coverage.y & 1u) != 0u && is_nearest_filter(0u, rho)) {
        let p = nearest_texel(uv, 0u, dims, 1u, rho);
        return textureLoad(base_color_map, p.xy, p.z);
    }
    return sampled;
}

struct SvtSampleResult {
    color: vec4<f32>,
    resident_mip: u32,
    sheet_uv: vec2<f32>,
};

struct SvtTapResult {
    color: vec4<f32>,
    resident_mip: u32,
};

// Dispatch textureLoad with compile-time constant LOD (0..=8 covers up to 16384/64=256 tiles)
// so SIMD fragment lanes straddling a mip boundary never cross-contaminate mip descriptors.
fn svt_load_indirection_const_lod(coord: vec2<i32>, lod: u32) -> vec4<f32> {
    if (lod == 0u) { return textureLoad(svt_indirection_map, coord, 0); }
    if (lod == 1u) { return textureLoad(svt_indirection_map, coord, 1); }
    if (lod == 2u) { return textureLoad(svt_indirection_map, coord, 2); }
    if (lod == 3u) { return textureLoad(svt_indirection_map, coord, 3); }
    if (lod == 4u) { return textureLoad(svt_indirection_map, coord, 4); }
    if (lod == 5u) { return textureLoad(svt_indirection_map, coord, 5); }
    if (lod == 6u) { return textureLoad(svt_indirection_map, coord, 6); }
    if (lod == 7u) { return textureLoad(svt_indirection_map, coord, 7); }
    return textureLoad(svt_indirection_map, coord, 8);
}

// O(1) GPU page-table indirection tap via @group(1) svt_indirection_map into
// @group(1) svt_physical_atlas_map, preserving @group(2) @binding(5) for emissive_map.
fn svt_indirection_tap(sheet_uv: vec2<f32>, lookup_mip: u32) -> SvtTapResult {
    let virt_dims = max(material.svt_params.xy, vec2<f32>(1.0));
    let tile_sz = max(material.svt_params.z, 1.0);
    let gutter = max(material.svt_params.w, 0.0);
    let atlas_dims = max(material.svt_atlas_info.xy, vec2<f32>(1.0));
    let slot_stride = max(material.svt_atlas_info.z, tile_sz);
    let ind_max_mip = min(u32(max(material.svt_udim_info.w, 0.0)), 8u);
    let clamped_lookup = min(lookup_mip, ind_max_mip);

    let base_ind_dims = textureDimensions(svt_indirection_map, 0);
    let ind_dims = max(base_ind_dims >> vec2<u32>(clamped_lookup), vec2<u32>(1u));
    let lookup_w = max(floor(virt_dims.x / exp2(f32(clamped_lookup))), 1.0);
    let lookup_h = max(floor(virt_dims.y / exp2(f32(clamped_lookup))), 1.0);
    let itx = min(u32(floor(sheet_uv.x * lookup_w) / tile_sz), max(ind_dims.x, 1u) - 1u);
    let ity = min(u32(floor(sheet_uv.y * lookup_h) / tile_sz), max(ind_dims.y, 1u) - 1u);
    let pt = svt_load_indirection_const_lod(vec2<i32>(i32(itx), i32(ity)), clamped_lookup);

    let slot_x = floor(pt.r * 255.0 + 0.5);
    let slot_y = floor(pt.g * 255.0 + 0.5);
    let res_mip_f = floor(pt.b * 255.0 + 0.5);
    let res_mip_u = u32(res_mip_f);

    let res_w = max(floor(virt_dims.x / exp2(res_mip_f)), 1.0);
    let res_h = max(floor(virt_dims.y / exp2(res_mip_f)), 1.0);
    let virt_px = sheet_uv * vec2<f32>(res_w, res_h);
    let max_tx = max(ceil(res_w / tile_sz) - 1.0, 0.0);
    let max_ty = max(ceil(res_h / tile_sz) - 1.0, 0.0);
    let res_tx = min(floor(virt_px.x / tile_sz), max_tx);
    let res_ty = min(floor(virt_px.y / tile_sz), max_ty);
    let valid_w = min(res_w - res_tx * tile_sz, tile_sz);
    let valid_h = min(res_h - res_ty * tile_sz, tile_sz);
    let local_px = clamp(
        virt_px - vec2<f32>(res_tx, res_ty) * tile_sz,
        vec2<f32>(0.0),
        vec2<f32>(valid_w, valid_h)
    );
    let atlas_px = vec2<f32>(slot_x, slot_y) * slot_stride + vec2<f32>(gutter) + local_px;
    let atlas_uv = atlas_px / atlas_dims;
    let color = textureSampleLevel(svt_physical_atlas_map, svt_atlas_sampler, atlas_uv, 0.0);
    return SvtTapResult(color, res_mip_u);
}

fn sample_svt_virtual_base_color(
    uv_in: vec2<f32>,
    duv_dx: vec2<f32>,
    duv_dy: vec2<f32>
) -> SvtSampleResult {
    let virt_dims = max(material.svt_params.xy, vec2<f32>(1.0));
    let max_mip = max(material.svt_atlas_info.w, 0.0);
    let udim_grid = max(material.svt_udim_info.xy, vec2<f32>(1.0));
    let min_allowed = max(material.svt_udim_info.z, 0.0);
    let is_udim = (udim_grid.x > 1.5) || (udim_grid.y > 1.5);

    let sheet_uv = select(
        uv_in - floor(uv_in),
        clamp(uv_in, vec2<f32>(0.0), udim_grid - vec2<f32>(1e-5)) / udim_grid,
        is_udim
    );
    let deriv_scale = virt_dims / udim_grid;
    let dx = duv_dx * deriv_scale;
    let dy = duv_dy * deriv_scale;
    let rho_sq = max(dot(dx, dx), dot(dy, dy));
    let desired_mip = clamp(0.5 * log2(max(rho_sq, 1.0)), min_allowed, max_mip);

    let mip_lo = u32(floor(desired_mip));
    let mip_hi = min(mip_lo + 1u, u32(max_mip));
    let frac = fract(desired_mip);

    let tap_lo = svt_indirection_tap(sheet_uv, mip_lo);
    let tap_hi = svt_indirection_tap(sheet_uv, mip_hi);
    let blended = mix(tap_lo.color, tap_hi.color, frac);
    return SvtSampleResult(blended, tap_lo.resident_mip, sheet_uv);
}

fn sample_normal_grad(uv: vec2<f32>, duv_dx: vec2<f32>, duv_dy: vec2<f32>) -> vec4<f32> {
    if (SKIP_ABSENT_MATERIAL_MAPS && material.texture_flags.y == 0u) { return vec4<f32>(0.5, 0.5, 1.0, 1.0); }
    let sampled = textureSampleGrad(normal_map, normal_sampler, uv, duv_dx, duv_dy);
    let dims = textureDimensions(normal_map, 0);
    let rho = max(length(duv_dx * vec2<f32>(dims)), length(duv_dy * vec2<f32>(dims)));
    if ((material.coverage.y & 2u) != 0u && is_nearest_filter(1u, rho)) {
        let p = nearest_texel(uv, 1u, dims, 1u, rho);
        return textureLoad(normal_map, p.xy, p.z);
    }
    return sampled;
}

fn sample_metallic_roughness_grad(uv: vec2<f32>, duv_dx: vec2<f32>, duv_dy: vec2<f32>) -> vec4<f32> {
    if (SKIP_ABSENT_MATERIAL_MAPS && material.texture_flags.z == 0u) { return vec4<f32>(0.0, 1.0, 1.0, 1.0); }
    let sampled = textureSampleGrad(metallic_roughness_map, metallic_roughness_sampler, uv, duv_dx, duv_dy);
    let dims = textureDimensions(metallic_roughness_map, 0);
    let rho = max(length(duv_dx * vec2<f32>(dims)), length(duv_dy * vec2<f32>(dims)));
    if ((material.coverage.y & 4u) != 0u && is_nearest_filter(2u, rho)) {
        let p = nearest_texel(uv, 2u, dims, 1u, rho);
        return textureLoad(metallic_roughness_map, p.xy, p.z);
    }
    return sampled;
}

fn sample_occlusion_grad(uv: vec2<f32>, duv_dx: vec2<f32>, duv_dy: vec2<f32>) -> vec4<f32> {
    if (SKIP_ABSENT_MATERIAL_MAPS && material.texture_flags.w == 0u) { return vec4<f32>(1.0); }
    let sampled = textureSampleGrad(occlusion_map, occlusion_sampler, uv, duv_dx, duv_dy);
    let dims = textureDimensions(occlusion_map, 0);
    let rho = max(length(duv_dx * vec2<f32>(dims)), length(duv_dy * vec2<f32>(dims)));
    if ((material.coverage.y & 8u) != 0u && is_nearest_filter(3u, rho)) {
        let p = nearest_texel(uv, 3u, dims, 1u, rho);
        return textureLoad(occlusion_map, p.xy, p.z);
    }
    return sampled;
}

fn sample_emissive_grad(uv: vec2<f32>, duv_dx: vec2<f32>, duv_dy: vec2<f32>) -> vec4<f32> {
    if (SKIP_ABSENT_MATERIAL_MAPS && material.texture_flags_extra.x == 0u) { return vec4<f32>(1.0); }
    let sampled = textureSampleGrad(emissive_map, emissive_sampler, uv, duv_dx, duv_dy);
    let dims = textureDimensions(emissive_map, 0);
    let rho = max(length(duv_dx * vec2<f32>(dims)), length(duv_dy * vec2<f32>(dims)));
    if ((material.coverage.y & 16u) != 0u && is_nearest_filter(4u, rho)) {
        let p = nearest_texel(uv, 4u, dims, 1u, rho);
        return textureLoad(emissive_map, p.xy, p.z);
    }
    return sampled;
}

fn sample_stylized_ramp(uv: vec2<f32>) -> vec4<f32> {
    if (SKIP_ABSENT_MATERIAL_MAPS && material.texture_flags_extra.y == 0u) { return vec4<f32>(1.0); }
    let sampled = textureSample(stylized_ramp_map, stylized_ramp_sampler, uv);
    let dims = textureDimensions(stylized_ramp_map, 0);
    let dx = dpdx(uv) * vec2<f32>(dims);
    let dy = dpdy(uv) * vec2<f32>(dims);
    let rho = max(length(dx), length(dy));
    if ((material.coverage.y & 32u) != 0u && is_nearest_filter(5u, rho)) {
        let p = nearest_texel(uv, 5u, dims, 1u, rho);
        return textureLoad(stylized_ramp_map, p.xy, p.z);
    }
    return sampled;
}

fn environment_probe_weight(world_position: vec3<f32>, probe: EnvironmentProbe) -> f32 {
    if (probe.dominant_valid.w < 0.5 || probe.position_radius.w <= 0.0) {
        return 0.0;
    }
    let delta = world_position - probe.position_radius.xyz;
    let distance_sq = dot(delta, delta);
    let radius_sq = probe.position_radius.w * probe.position_radius.w;
    if (distance_sq >= radius_sq) {
        return 0.0;
    }
    let coverage = clamp(1.0 - distance_sq / radius_sq, 0.0, 1.0);
    return (1.0 / (distance_sq + 1.0)) * coverage * coverage;
}

fn sample_environment_lighting(
    world_position: vec3<f32>,
    normal: vec3<f32>,
    view_dir: vec3<f32>,
    base: vec3<f32>,
    metallic: f32,
    roughness: f32,
    ao: f32
) -> vec4<f32> {
    if (environment.metadata.y == 0u) {
        return vec4<f32>(environment.direct_fallback.rgb, 0.0);
    }
    let n_dot_v = clamp(dot(normal, view_dir), 0.0, 1.0);
    let f0 = mix(vec3<f32>(0.04), base, metallic);
    let rough_atten = (1.0 - roughness) * (1.0 - roughness);
    let fresnel = f0 + (vec3<f32>(1.0) - f0) * mesh_pow5(1.0 - n_dot_v) * rough_atten;
    let scaled_roughness = clamp(roughness, 0.0, 1.0) * 4.0;
    let lower = min(u32(floor(scaled_roughness)), 4u);
    let upper = min(lower + 1u, 4u);
    let level_mix = scaled_roughness - f32(lower);
    var diffuse_accum = vec3<f32>(0.0);
    var specular_accum = vec3<f32>(0.0);
    var total_weight = 0.0;
    let probe_count = min(environment.metadata.x, 4u);
    for (var index = 0u; index < 4u; index = index + 1u) {
        if (index >= probe_count) { continue; }
        let probe = environment.probes[index];
        let weight = environment_probe_weight(world_position, probe);
        if (weight <= 0.0) { continue; }
        let prefiltered = mix(
            probe.specular_levels[lower].rgb,
            probe.specular_levels[upper].rgb,
            level_mix
        );
        let n_dot_l = max(dot(normal, normalize(probe.dominant_valid.xyz)), 0.0);
        diffuse_accum += (1.0 - metallic) * base * probe.irradiance.rgb
            * (n_dot_l / 3.14159265) * ao * weight;
        specular_accum += prefiltered * fresnel * weight;
        total_weight += weight;
    }
    if (total_weight <= 1e-6) {
        return vec4<f32>(environment.direct_fallback.rgb, 0.0);
    }
    return vec4<f32>((diffuse_accum + specular_accum) / total_weight, 1.0);
}

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) normal: vec3<f32>,
    @location(1) color: vec4<f32>,
    @location(2) tangent: vec4<f32>,
    @location(3) uv0: vec2<f32>,
    @location(4) camera_depth: f32,
    @location(5) world_position: vec3<f32>,
    @interpolate(flat) @location(6) semantic_id: vec2<u32>,
    @interpolate(flat) @location(7) instance_index: u32,
    @interpolate(flat) @location(8) meshlet_lod_tag: u32,
};

fn pga_dq_rotate_vector(r: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let qv = r.yzw;
    let t = 2.0 * cross(qv, v);
    return v + r.x * t + cross(qv, t);
}

fn pga_dq_transform_point(m: GpuSkinMotor, p: vec3<f32>) -> vec3<f32> {
    let rot_p = pga_dq_rotate_vector(m.r, p);
    let tx = 2.0 * (m.d.y * m.r.x - m.d.x * m.r.y + m.d.w * m.r.z - m.d.z * m.r.w);
    let ty = 2.0 * (m.d.z * m.r.x - m.d.w * m.r.y - m.d.x * m.r.z + m.d.y * m.r.w);
    let tz = 2.0 * (m.d.w * m.r.x + m.d.z * m.r.y - m.d.y * m.r.z - m.d.x * m.r.w);
    return rot_p + vec3<f32>(tx, ty, tz);
}

fn fetch_skin_motor(joint_idx: u32) -> GpuSkinMotor {
    let buf_len = arrayLength(&skinning_motors);
    if (buf_len > 1u && joint_idx < buf_len) {
        return skinning_motors[joint_idx];
    }
    return skinning.motors[min(joint_idx, 127u)];
}

fn blend_skin_motor(joints: vec4<u32>, weights: vec4<f32>) -> GpuSkinMotor {
    let max_j = max(skinning.counts_and_flags.y, 1u) - 1u;
    let j0 = min(joints.x, max_j);
    let j1 = min(joints.y, max_j);
    let j2 = min(joints.z, max_j);
    let j3 = min(joints.w, max_j);
    let m0 = fetch_skin_motor(j0);
    let m1 = fetch_skin_motor(j1);
    let m2 = fetch_skin_motor(j2);
    let m3 = fetch_skin_motor(j3);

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
    var output: VertexOutput;
    let instance = mesh_instances[instance_index];
    var local_position = position;
    var local_normal = normal;
    var local_tangent = tangent.xyz;
    if (skinning.counts_and_flags.z > 0u) {
        let mw0 = skinning.morph_weights[0].x;
        let mw1 = skinning.morph_weights[0].y;
        local_position = local_position + morph0_pos * mw0 + morph1_pos * mw1;
        let morphed_n = local_normal + morph0_norm * mw0 + morph1_norm * mw1;
        let n_len = length(morphed_n);
        if (n_len > 1e-6) {
            local_normal = morphed_n / n_len;
        }
    }
    if (skinning.counts_and_flags.x != 0u && skinning.counts_and_flags.y > 0u) {
        let w_sum = weights.x + weights.y + weights.z + weights.w;
        if (w_sum > 1e-6) {
            let m = blend_skin_motor(joints, weights);
            local_position = pga_dq_transform_point(m, local_position);
            local_normal = normalize(pga_dq_rotate_vector(m.r, local_normal));
            local_tangent = normalize(pga_dq_rotate_vector(m.r, local_tangent));
        }
    }
    if ((material.flags.z & 1u) != 0u) {
        // WP-SOTA-16 shared CorrelatedWindField 3D wind_grid_buf advection + traveling curl/gust.
        let height_weight = clamp(local_position.y * 0.8, 0.08, 1.0);
        let approx_world = (model * instance.world_from_local * vec4<f32>(local_position, 1.0)).xyz;
        let grid_wind = sample_wind_grid_advection(approx_world);
        let base_wind = select(atmosphere.wind_vel_gust.xyz, grid_wind, dot(grid_wind, grid_wind) > 1.0e-6);
        let wind_speed = length(base_wind);
        let sim_t = select(camera._padding0.x, atmosphere.wind_time_press.x, atmosphere.wind_time_press.x > 0.0);
        let eff_wind = select(vec3<f32>(1.2, 0.0, 0.35), base_wind, wind_speed > 1.0e-4);
        let eff_speed = max(length(eff_wind), 1.0e-4);
        let xz_len = length(eff_wind.xz);
        let u_hat = select(vec2<f32>(1.0, 0.0), eff_wind.xz / max(xz_len, 1.0e-5), xz_len > 1.0e-5);
        let perp = vec2<f32>(-u_hat.y, u_hat.x);
        let rel_p = approx_world - atmosphere.wind_origin_temp.xyz;
        let advected = dot(rel_p.xz, u_hat) - eff_speed * sim_t;
        let cross_c = dot(rel_p.xz, perp);
        let turb = select(0.25, clamp(atmosphere.wind_vel_gust.w, 0.0, 2.0), wind_speed > 1.0e-4);
        let phase_a = advected * 0.27 + cross_c * 0.11;
        let phase_b = advected * 0.61 - cross_c * 0.37 + rel_p.y * 0.23;
        let gust_long = (0.65 * sin(phase_a) + 0.35 * cos(phase_b)) * turb;
        let curl_lat = (0.55 * cos(phase_a * 0.85 + 1.1) - 0.45 * sin(cross_c * 0.43 - eff_speed * sim_t * 0.35)) * turb;
        let bend_scale = clamp(eff_speed * 0.025, 0.0, 0.35) * height_weight;
        let disp_xz = u_hat * (1.0 + 0.35 * gust_long) * bend_scale + perp * (0.22 * curl_lat * bend_scale);
        local_position.x += disp_xz.x;
        local_position.z += disp_xz.y;
    }
    let instance_model = model * instance.world_from_local;
    let world = (instance_model * vec4<f32>(local_position, 1.0)).xyz;
    output.normal = normalize((model * vec4<f32>(instance.normal_from_local * local_normal, 0.0)).xyz);
    let tangent_world = (instance_model * vec4<f32>(local_tangent, 0.0)).xyz;
    let ortho_t = tangent_world - output.normal * dot(output.normal, tangent_world);
    let ortho_t_len = length(ortho_t);
    output.tangent = vec4<f32>(
        select(vec3<f32>(1.0, 0.0, 0.0), ortho_t / max(ortho_t_len, 1e-6), ortho_t_len > 1e-6),
        tangent.w * instance.orientation_sign
    );
    output.semantic_id = instance.semantic_id;
    output.instance_index = instance_index;
    output.meshlet_lod_tag = instance._padding;
    output.color = color;
    output.uv0 = uv0;
    let camera_eye = camera._padding0.yzw;
    let camera_forward = normalize(camera._padding1.xyz - camera_eye);
    output.camera_depth = dot(world - camera_eye, camera_forward);
    output.world_position = world;
    output.clip_position = camera.view_projection * vec4<f32>(world, 1.0);
    return output;
}

fn mesh_hash31(p: vec3<f32>) -> f32 {
    let q = fract(p * vec3<f32>(0.1031, 0.1030, 0.0973));
    let r = q + dot(q, q.yzx + vec3<f32>(33.33));
    return fract((r.x + r.y) * r.z);
}

fn mesh_vnoise3(p: vec3<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (vec3<f32>(3.0) - 2.0 * f);
    let n000 = mesh_hash31(i + vec3<f32>(0.0, 0.0, 0.0));
    let n100 = mesh_hash31(i + vec3<f32>(1.0, 0.0, 0.0));
    let n010 = mesh_hash31(i + vec3<f32>(0.0, 1.0, 0.0));
    let n110 = mesh_hash31(i + vec3<f32>(1.0, 1.0, 0.0));
    let n001 = mesh_hash31(i + vec3<f32>(0.0, 0.0, 1.0));
    let n101 = mesh_hash31(i + vec3<f32>(1.0, 0.0, 1.0));
    let n011 = mesh_hash31(i + vec3<f32>(0.0, 1.0, 1.0));
    let n111 = mesh_hash31(i + vec3<f32>(1.0, 1.0, 1.0));
    let nx00 = mix(n000, n100, u.x);
    let nx10 = mix(n010, n110, u.x);
    let nx01 = mix(n001, n101, u.x);
    let nx11 = mix(n011, n111, u.x);
    return mix(mix(nx00, nx10, u.y), mix(nx01, nx11, u.y), u.z);
}

fn mesh_procedural_relief(p: vec3<f32>) -> vec4<f32> {
    let f_macro = mesh_vnoise3(p * 0.42);
    let f_micro = mesh_vnoise3(p * 2.65 + vec3<f32>(11.3, 7.1, 19.7));
    let h = f_macro * 0.58 + f_micro * 0.42;
    let eps = 0.08;
    let hx = mesh_vnoise3((p + vec3<f32>(eps, 0.0, 0.0)) * 2.65 + vec3<f32>(11.3, 7.1, 19.7)) - f_micro;
    let hy = mesh_vnoise3((p + vec3<f32>(0.0, eps, 0.0)) * 2.65 + vec3<f32>(11.3, 7.1, 19.7)) - f_micro;
    let hz = mesh_vnoise3((p + vec3<f32>(0.0, 0.0, eps)) * 2.65 + vec3<f32>(11.3, 7.1, 19.7)) - f_micro;
    return vec4<f32>(hx, hy, hz, h);
}

fn mat5_world_micro_detail(p: vec3<f32>, scale_m: f32) -> vec4<f32> {
    let freq = 1.0 / max(scale_m, 0.005);
    let q1 = p * freq;
    let q2 = p * (freq * 2.73) + vec3<f32>(17.3, 9.1, 23.7);
    let h1 = mesh_vnoise3(q1);
    let h2 = mesh_vnoise3(q2);
    let h = h1 * 0.62 + h2 * 0.38;
    let eps = 0.06;
    let eps2 = eps * 2.73;
    let hx = (mesh_vnoise3(q1 + vec3<f32>(eps, 0.0, 0.0)) - h1) * 0.62
        + (mesh_vnoise3(q2 + vec3<f32>(eps2, 0.0, 0.0)) - h2) * 0.38;
    let hy = (mesh_vnoise3(q1 + vec3<f32>(0.0, eps, 0.0)) - h1) * 0.62
        + (mesh_vnoise3(q2 + vec3<f32>(0.0, eps2, 0.0)) - h2) * 0.38;
    let hz = (mesh_vnoise3(q1 + vec3<f32>(0.0, 0.0, eps)) - h1) * 0.62
        + (mesh_vnoise3(q2 + vec3<f32>(0.0, 0.0, eps2)) - h2) * 0.38;
    return vec4<f32>(hx / eps, hy / eps, hz / eps, h);
}

// Explicit MAT5 height-source bitmask encoded in coat_params.w:
//   bit 0 (1u) = thin_walled
//   bit 1 (2u) = normal_alpha_height (`normal_map.a`)
//   bit 2 (4u) = occlusion_red_height (`occlusion_map.r`; NEVER `.g` which is Roughness)
fn mat5_sample_height_mapped(map_uv: vec2<f32>, use_normal_alpha: bool) -> f32 {
    if (use_normal_alpha) {
        return textureSampleLevel(normal_map, normal_sampler, map_uv, 0.0).a;
    }
    return textureSampleLevel(occlusion_map, occlusion_sampler, map_uv, 0.0).r;
}

fn mat5_parallax_uv(
    uv_in: vec2<f32>,
    view_dir: vec3<f32>,
    t_geom: vec3<f32>,
    b_geom: vec3<f32>,
    n_geom: vec3<f32>,
    height_scale: f32,
    detail_dist: f32,
    mat5_flags: u32
) -> vec2<f32> {
    let use_normal_alpha = ((mat5_flags & 2u) != 0u) && (material.texture_flags.y != 0u);
    let use_occlusion_red = !use_normal_alpha && ((mat5_flags & 4u) != 0u) && (material.texture_flags.w != 0u);
    if (height_scale <= 1e-4 || (!use_normal_alpha && !use_occlusion_red)) {
        return uv_in;
    }
    let dist_fade = 1.0 - smoothstep(10.0, 38.0, detail_dist);
    let eff_height = height_scale * dist_fade;
    if (eff_height <= 1e-4) {
        return uv_in;
    }

    let vx = dot(view_dir, t_geom);
    let vy = dot(view_dir, b_geom);
    let vz = clamp(dot(view_dir, n_geom), 0.14, 1.0);
    let p_vec = (vec2<f32>(vx, vy) / vz) * eff_height;

    let height_role = select(3u, 1u, use_normal_alpha);
    let base_map_uv = material_uv(uv_in, height_role);
    let p_map = material_uv_linear(p_vec, height_role);

    // Adaptive grazing step count (8 head-on -> 24 at grazing angles)
    let steps = u32(round(mix(24.0, 8.0, vz)));
    let layer_step = 1.0 / f32(steps);

    var cur_t = 0.0;
    var prev_t = 0.0;
    var cur_depth = 1.0 - mat5_sample_height_mapped(base_map_uv, use_normal_alpha);
    var prev_diff = cur_depth;

    for (var i = 0u; i < 24u; i = i + 1u) {
        if (i >= steps || cur_t >= cur_depth) {
            break;
        }
        prev_t = cur_t;
        prev_diff = cur_depth - cur_t;
        cur_t = cur_t + layer_step;
        let sample_uv = base_map_uv - p_map * cur_t;
        cur_depth = 1.0 - mat5_sample_height_mapped(sample_uv, use_normal_alpha);
    }

    // 2-step binary refinement FIRST to tighten bracket [lo_t, hi_t]
    var lo_t = prev_t;
    var hi_t = cur_t;
    var lo_diff = prev_diff;
    var hi_diff = cur_depth - cur_t;
    for (var b = 0u; b < 2u; b = b + 1u) {
        let mid_t = 0.5 * (lo_t + hi_t);
        let mid_depth = 1.0 - mat5_sample_height_mapped(base_map_uv - p_map * mid_t, use_normal_alpha);
        let mid_diff = mid_depth - mid_t;
        if (mid_diff > 0.0) {
            lo_t = mid_t;
            lo_diff = mid_diff;
        } else {
            hi_t = mid_t;
            hi_diff = mid_diff;
        }
    }
    // Secant linear interpolation LAST on the refined bracket so the secant root is returned
    let denom = lo_diff - hi_diff;
    let frac = select(0.5, clamp(lo_diff / denom, 0.0, 1.0), abs(denom) > 1e-5);
    let hit_t = mix(lo_t, hi_t, frac);
    return uv_in - p_vec * hit_t;
}

fn mat5_d_ggx_aniso(ndoth: f32, tdoth: f32, bdoth: f32, at: f32, ab: f32) -> f32 {
    let a2 = at * ab;
    let v = vec3<f32>(ab * tdoth, at * bdoth, a2 * ndoth);
    let v2 = max(dot(v, v), 1e-7);
    let w2 = a2 / v2;
    return a2 * w2 * w2 * (1.0 / 3.14159265);
}

fn mat5_v_smith_ggx_aniso(
    at: f32, ab: f32,
    tdotv: f32, bdotv: f32,
    tdotl: f32, bdotl: f32,
    ndotv: f32, ndotl: f32
) -> f32 {
    let lv = ndotl * length(vec3<f32>(at * tdotv, ab * bdotv, ndotv));
    let ll = ndotv * length(vec3<f32>(at * tdotl, ab * bdotl, ndotl));
    return 0.5 / max(lv + ll, 1e-5);
}

fn mat5_d_charlie(sheen_rough: f32, ndoth: f32) -> f32 {
    let inv_r = 1.0 / max(sheen_rough * sheen_rough, 0.0025);
    let cos2h = ndoth * ndoth;
    let sin2h = max(1.0 - cos2h, 0.0078125);
    return (2.0 + inv_r) * pow(sin2h, inv_r * 0.5) / 6.2831853;
}

fn mat5_v_neubelt(ndotv: f32, ndotl: f32) -> f32 {
    return 1.0 / max(4.0 * (ndotl + ndotv - ndotl * ndotv), 1e-4);
}

// Smooth fit to Estevez & Kulla (2017) Charlie sheen directional albedo E(mu, alpha):
// Preserves dark velvety core (E(1.0, 0.3) ~= 0.03) and plush grazing halo (E(0.3, 0.3) ~= 0.50).
fn mat5_sheen_directional_albedo(ndotv: f32, sheen_rough: f32) -> f32 {
    let x = clamp(ndotv, 0.0, 1.0);
    let r = clamp(sheen_rough, 0.05, 1.0);
    let base_n = 0.015 + 0.18 * r * r;
    let edge_p = mix(2.2, 1.15, r);
    return clamp(base_n + (0.94 - base_n) * pow(1.0 - x, edge_p), 0.0, 1.0);
}

// Physically grounded Airy / Belcour-Barla (2017) dielectric thin-film interference Fresnel.
// Evaluates air (n1=1.0) -> thin film (n2=1.38) -> substrate (base_f0 / metallic) with exact
// pi half-wave phase shift at the external air->film interface and r12/r23 amplitude weighting.
fn mat5_thin_film_fresnel(
    cos_theta1: f32,
    base_f0: vec3<f32>,
    metallic: f32,
    thin_film_nm: f32
) -> vec3<f32> {
    let c1 = clamp(cos_theta1, 0.001, 1.0);
    let schlick = base_f0 + (vec3<f32>(1.0) - base_f0) * pow(1.0 - c1, 5.0);
    if (thin_film_nm <= 1.0) {
        return schlick;
    }
    let n1 = 1.0;
    let n2 = 1.50;
    let sin2_t2 = max(1.0 - c1 * c1, 0.0) / (n2 * n2);
    let c2 = sqrt(max(1.0 - sin2_t2, 1e-4));

    // Unpolarized amplitude reflection magnitude at air->film interface (n1 < n2 => pi phase shift)
    let rs12 = (n1 * c1 - n2 * c2) / max(n1 * c1 + n2 * c2, 1e-4);
    let rp12 = (n2 * c1 - n1 * c2) / max(n2 * c1 + n1 * c2, 1e-4);
    let r12_sq = clamp(0.5 * (rs12 * rs12 + rp12 * rp12), 0.0, 0.99);
    let r12 = sqrt(r12_sq);

    // Internal film->substrate reflection amplitude from base_f0 at film-internal angle c2
    let f23 = base_f0 + (vec3<f32>(1.0) - base_f0) * pow(1.0 - c2, 5.0);
    let r23 = sqrt(clamp(f23, vec3<f32>(1e-4), vec3<f32>(0.999)));

    // Net phase shift: air->film gives pi; film->metal or film->higher-IOR substrate adds pi (net 0 mod 2pi),
    // while film->lower-IOR dielectric adds 0 (net pi).
    let f0_film = ((n2 - 1.0) / (n2 + 1.0)) * ((n2 - 1.0) / (n2 + 1.0));
    let f0_luma = dot(base_f0, vec3<f32>(0.2126, 0.7152, 0.0722));
    let higher_substrate = (metallic > 0.5) || (f0_luma >= f0_film);
    let phi_interface = select(3.14159265, 0.0, higher_substrate);

    let opd = 2.0 * n2 * thin_film_nm * c2;
    let delta_phi = (6.2831853 * opd) / vec3<f32>(650.0, 532.0, 460.0) + vec3<f32>(phi_interface);
    // Spectral coherence falloff for thick films (> ~600 nm approaches incoherent average)
    let coherence = exp(-max(thin_film_nm - 600.0, 0.0) * 0.0006);
    let cos_phi = cos(delta_phi) * coherence;

    // Exact Airy multiple-beam interference reflectance: | (r12 + r23 e^{i*dphi}) / (1 + r12 r23 e^{i*dphi}) |^2
    let num = vec3<f32>(r12_sq) + (r23 * r23) + (2.0 * r12) * r23 * cos_phi;
    let den = vec3<f32>(1.0) + (r12_sq * r23 * r23) + (2.0 * r12) * r23 * cos_phi;
    let airy = clamp(num / max(den, vec3<f32>(1e-4)), vec3<f32>(0.0), vec3<f32>(1.0));
    // Smooth onset for tiny film thicknesses (0..25 nm) so thin_film_nm -> 0 is C0-continuous
    let onset = smoothstep(0.0, 25.0, thin_film_nm);
    return mix(schlick, airy, onset);
}

fn mat5_eval_direct_brdf(
    n: vec3<f32>,
    n_coat: vec3<f32>,
    aniso_t: vec3<f32>,
    aniso_b: vec3<f32>,
    view_dir: vec3<f32>,
    light_dir: vec3<f32>,
    base: vec3<f32>,
    metallic: f32,
    roughness: f32,
    base_f0: vec3<f32>,
    ndotv: f32
) -> vec3<f32> {
    let raw_ndotl = dot(n, light_dir);
    let ndotl = max(raw_ndotl, 0.0);
    let sss_w = clamp(material.subsurface_params.w, 0.0, 1.0) * (1.0 - metallic);
    let trans_w = clamp(material.transmission_params.x, 0.0, 1.0) * (1.0 - metallic);
    let coat_w = clamp(material.coat_params.x, 0.0, 1.0);
    let coat_rough = clamp(material.coat_params.y, 0.045, 1.0);
    let coat_ior = clamp(material.coat_params.z, 1.0, 3.0);
    let sheen_col = material.sheen_params.xyz;
    let sheen_max = max(sheen_col.x, max(sheen_col.y, sheen_col.z));
    let sheen_rough = clamp(material.sheen_params.w, 0.05, 1.0);
    let aniso = clamp(material.anisotropy_params.x, -0.98, 0.98);
    let thin_film_nm = material.attenuation_color_film.w;

    let h = normalize(light_dir + view_dir + vec3<f32>(0.0, 0.0, 1e-8));
    let ndoth = max(dot(n, h), 0.0);
    let vdoth = max(dot(view_dir, h), 0.0);
    let f = mat5_thin_film_fresnel(vdoth, base_f0, metallic, thin_film_nm);

    var base_direct = vec3<f32>(0.0);
    if (ndotl > 1e-5) {
        var spec = vec3<f32>(0.0);
        if (abs(aniso) > 1e-4) {
            let a_base = roughness * roughness;
            let at = max(a_base * (1.0 + aniso), 0.0025);
            let ab = max(a_base * (1.0 - aniso), 0.0025);
            let tdoth = dot(aniso_t, h);
            let bdoth = dot(aniso_b, h);
            let tdotv = dot(aniso_t, view_dir);
            let bdotv = dot(aniso_b, view_dir);
            let tdotl = dot(aniso_t, light_dir);
            let bdotl = dot(aniso_b, light_dir);
            let d_a = mat5_d_ggx_aniso(ndoth, tdoth, bdoth, at, ab);
            let v_a = mat5_v_smith_ggx_aniso(at, ab, tdotv, bdotv, tdotl, bdotl, ndotv, ndotl);
            spec = d_a * v_a * f;
        } else {
            let a = roughness * roughness;
            let a2 = a * a;
            let denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
            let d_ggx = a2 / max(3.14159265 * denom * denom, 1e-6);
            let k = (roughness + 1.0) * (roughness + 1.0) * 0.125;
            let g_v = ndotv / (ndotv * (1.0 - k) + k);
            let g_l = ndotl / (ndotl * (1.0 - k) + k);
            spec = d_ggx * g_v * g_l * f / max(4.0 * ndotv * ndotl, 1e-4);
        }
        let diff_lambert = (vec3<f32>(1.0) - f) * base * ((1.0 - metallic) * (1.0 - trans_w) / 3.14159265);
        base_direct = (diff_lambert * (1.0 - sss_w) + spec) * ndotl;

        if (sheen_max > 1e-4) {
            let d_c = mat5_d_charlie(sheen_rough, ndoth);
            let v_c = mat5_v_neubelt(ndotv, ndotl);
            let sheen_albedo_scale = max(
                1.0 - sheen_max * max(
                    mat5_sheen_directional_albedo(ndotv, sheen_rough),
                    mat5_sheen_directional_albedo(ndotl, sheen_rough)
                ),
                0.0
            );
            base_direct = base_direct * sheen_albedo_scale
                + sheen_col * (d_c * v_c * ndotl);
        }
    }

    // Energy-conserving Dual-Lobe BSSRDF:
    //  1) Fresnel-transmitted chromatic wrap diffusion (integral <= 1.0, no >1 gain)
    //  2) Optical-depth-attenuated Henyey-Greenstein backlit transmittance (thin rims glow, thick centers stay grounded)
    if (sss_w > 1e-4) {
        let rad = clamp(material.subsurface_params.xyz, vec3<f32>(0.02), vec3<f32>(2.0));
        let wrap = clamp(rad * 0.50, vec3<f32>(0.04), vec3<f32>(0.80));
        let ndotl_wrap = clamp(
            (vec3<f32>(raw_ndotl) + wrap) / ((vec3<f32>(1.0) + wrap) * (vec3<f32>(1.0) + wrap)),
            vec3<f32>(0.0),
            vec3<f32>(1.0)
        );
        let sss_g = clamp(material.anisotropy_params.w, -0.85, 0.85);
        let back_dir = normalize(light_dir + n * 0.42);
        let cos_back = clamp(dot(view_dir, -back_dir), -1.0, 1.0);
        let hg_den = max(1.0 + sss_g * sss_g - 2.0 * sss_g * cos_back, 0.12);
        let hg_phase = min((1.0 - sss_g * sss_g) / (4.0 * 3.14159265 * pow(hg_den, 1.5)), 1.0);
        let optical_depth = mix(0.45, 2.8, ndotv);
        let medium_tau = exp(-optical_depth / max(rad, vec3<f32>(0.05)));
        let backlit = max(dot(view_dir, -back_dir), 0.0);
        let back_scatter = medium_tau * hg_phase * (0.25 + 0.75 * (backlit * backlit)) * 0.35;
        let f_enter = mat5_thin_film_fresnel(ndotv, base_f0, metallic, thin_film_nm);
        let sss_diffuse = (vec3<f32>(1.0) - f_enter) * base
            * (ndotl_wrap * (1.0 / 3.14159265) + back_scatter);
        base_direct = base_direct + sss_diffuse * (sss_w * (1.0 - trans_w));
    }

    // Clearcoat top dielectric layer: always attenuates underlying layers (including backlit SSS)
    if (coat_w > 1e-4) {
        let c_ndotv = clamp(dot(n_coat, view_dir), 1e-4, 1.0);
        let c_ndotl = max(dot(n_coat, light_dir), 0.0);
        let cr = (coat_ior - 1.0) / (coat_ior + 1.0);
        let cf0 = cr * cr;
        let f_coat_v = cf0 + (1.0 - cf0) * mesh_pow5(1.0 - c_ndotv);
        if (c_ndotl > 1e-5) {
            let c_ndoth = max(dot(n_coat, h), 0.0);
            let f_coat = cf0 + (1.0 - cf0) * mesh_pow5(max(1.0 - vdoth, 0.0));
            let ca = coat_rough * coat_rough;
            let ca2 = ca * ca;
            let c_den = c_ndoth * c_ndoth * (ca2 - 1.0) + 1.0;
            let d_coat = ca2 / max(3.14159265 * c_den * c_den, 1e-6);
            let ck = (coat_rough + 1.0) * (coat_rough + 1.0) * 0.125;
            let g_cv = c_ndotv / (c_ndotv * (1.0 - ck) + ck);
            let g_cl = c_ndotl / (c_ndotl * (1.0 - ck) + ck);
            let coat_spec = (d_coat * g_cv * g_cl * f_coat) / max(4.0 * c_ndotv * c_ndotl, 1e-4);
            base_direct = base_direct * (1.0 - coat_w * max(f_coat, f_coat_v))
                + vec3<f32>(coat_spec * coat_w * c_ndotl);
        } else {
            base_direct = base_direct * (1.0 - coat_w * f_coat_v);
        }
    }
    return base_direct;
}

@fragment
fn fragment_main(input: VertexOutput) -> @location(0) vec4<f32> {
    // Hoist all screen-space derivatives before alpha discard, POM, and cascade branches.
    let wp_dx = dpdx(input.world_position);
    let wp_dy = dpdy(input.world_position);
    let uv0_dx = dpdx(input.uv0);
    let uv0_dy = dpdy(input.uv0);

    let double_sided = (material.flags.z & 2u) != 0u;
    let to_eye = camera._padding0.yzw - input.world_position;
    let detail_dist = length(to_eye);
    var view_dir = normalize(vec3<f32>(sin(camera.yaw), sin(camera.pitch), cos(camera.yaw)));
    if (dot(to_eye, to_eye) > 1e-12) {
        view_dir = normalize(to_eye);
    }

    let n_unflipped = normalize(input.normal);
    let normal_side = select(1.0, -1.0, double_sided && dot(n_unflipped, to_eye) < 0.0);
    let n_geom = n_unflipped * normal_side;
    let t_raw = input.tangent.xyz - n_geom * dot(n_geom, input.tangent.xyz);
    let t_fallback = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(n_geom.x) > 0.9);
    let t_geom = select(
        normalize(cross(t_fallback, n_geom)),
        normalize(t_raw),
        dot(t_raw, t_raw) > 1e-6
    );
    let b_geom = normalize(cross(n_geom, t_geom)) * input.tangent.w * normal_side;

    let mat5_flags = u32(round(max(material.coat_params.w, 0.0)));

    // MAT5 Steep Parallax Occlusion Mapping (POM) before surface map lookups
    let height_scale = clamp(material.transmission_params.w, 0.0, 0.15);
    let pom_uv = mat5_parallax_uv(
        input.uv0, view_dir, t_geom, b_geom, n_geom, height_scale, detail_dist, mat5_flags
    );

    var n = n_geom;
    let normal_sample = sample_normal_grad(
        material_uv(pom_uv, 1u),
        material_uv_linear(uv0_dx, 1u),
        material_uv_linear(uv0_dy, 1u)
    );
    if (material.texture_flags.y != 0u) {
        var encoded = normal_sample.xyz * 2.0 - vec3<f32>(1.0);
        if (normal_sample.b < 0.02) {
            encoded.z = sqrt(max(1.0 - dot(encoded.xy, encoded.xy), 0.0));
        }
        let normal_scale = bitcast<f32>(material.texture_flags_extra.w);
        n = normalize(
            t_geom * (encoded.x * normal_scale)
            + b_geom * (encoded.y * normal_scale)
            + n_geom * encoded.z
        );
    }
    // MAT5 World-Scale Micro-Detail normal & roughness breakup with Nyquist pixel-footprint anti-aliasing
    // and hemisphere-flip guard (`dot(n, n_geom) >= 0.05`).
    let detail_scale_m = material.detail_params.x;
    let detail_n_str = material.detail_params.y;
    let detail_r_str = material.detail_params.z;
    var micro_rough_delta = 0.0;
    if (detail_scale_m > 1e-4 && (detail_n_str > 1e-4 || detail_r_str > 1e-4)) {
        let pixel_footprint = max(length(wp_dx), length(wp_dy));
        let nyquist_fade = 1.0 - smoothstep(0.25, 0.85, pixel_footprint / max(detail_scale_m, 0.005));
        let d_dist_fade = 1.0 - smoothstep(
            12.0 * detail_scale_m + 6.0,
            55.0 * detail_scale_m + 30.0,
            detail_dist
        );
        let d_mip_fade = nyquist_fade * d_dist_fade;
        if (d_mip_fade > 0.005) {
            let md = mat5_world_micro_detail(input.world_position, detail_scale_m);
            if (detail_n_str > 1e-4) {
                let surf_g = md.xyz - n * dot(md.xyz, n);
                let n_cand = normalize(n - surf_g * (0.28 * detail_n_str * d_mip_fade));
                // Prevent hemisphere inversion at high detail_normal_strength
                let dot_ng = dot(n_cand, n_geom);
                if (dot_ng < 0.05) {
                    n = normalize(n_cand + n_geom * (0.05 - dot_ng + 0.05));
                } else {
                    n = n_cand;
                }
            }
            micro_rough_delta = (md.w - 0.5) * detail_r_str * d_mip_fade;
        }
    }

    // Orthonormal shading tangent basis preserving mirrored-UV handedness, rotated by anisotropy_rotation
    let t_shade_raw = t_geom - n * dot(n, t_geom);
    let t_shade = select(t_geom, normalize(t_shade_raw), dot(t_shade_raw, t_shade_raw) > 1e-6);
    let b_shade = normalize(cross(n, t_shade)) * input.tangent.w * normal_side;
    let aniso_cos = material.anisotropy_params.y;
    let aniso_sin = material.anisotropy_params.z;
    let aniso_t = normalize(t_shade * aniso_cos + b_shade * aniso_sin);
    let aniso_b = normalize(-t_shade * aniso_sin + b_shade * aniso_cos);

    // Configurable directional key/sun light:
    // _padding1.w = sun_dir_x, _padding2.x = sun_dir_y, _padding2.y = sun_dir_z
    var sun_dir = vec3<f32>(camera._padding1.w, camera._padding2.x, camera._padding2.y);
    if (dot(sun_dir, sun_dir) < 0.01) {
        sun_dir = vec3<f32>(0.45, 0.8, 0.55);
    }
    let key = normalize(sun_dir);

    let sun_int = max(camera._padding2.z, 0.0);
    let amb_int = max(camera._padding2.w, 0.0);
    // Physical solar illuminance calibration: direct Lambertian BRDF divides by PI while
    // cubemap irradiance is pre-divided by PI, so 2.0x preserves >= 5:1 midday key-to-fill contrast.
    let sun_rgb = planck_solar_chromaticity(key.y) * (sun_int * 2.0);

    let use_vertex_color = material.flags.y != 0u;
    let vertex_rgb = select(vec3<f32>(1.0), input.color.rgb, use_vertex_color);
    let vertex_alpha = select(1.0, input.color.a, use_vertex_color);
    let svt_enabled = material.svt_params.x > 0.5;
    let base_uv0 = material_uv(pom_uv, 0u);
    let base_dx0 = material_uv_linear(uv0_dx, 0u);
    let base_dy0 = material_uv_linear(uv0_dy, 0u);
    var svt_res = SvtSampleResult(vec4<f32>(1.0), 0u, vec2<f32>(0.0));
    var base_sample = vec4<f32>(1.0);
    if (svt_enabled) {
        svt_res = sample_svt_virtual_base_color(base_uv0, base_dx0, base_dy0);
        base_sample = svt_res.color;
    } else if (material.texture_flags.x != 0u) {
        base_sample = sample_base_color_grad(base_uv0, base_dx0, base_dy0);
    }
    let emissive_sample = select(
        vec3<f32>(1.0),
        sample_emissive_grad(
            material_uv(pom_uv, 4u),
            material_uv_linear(uv0_dx, 4u),
            material_uv_linear(uv0_dy, 4u)
        ).rgb,
        material.texture_flags_extra.x != 0u
    );
    // SHD-11: activate PROSPECT-D SSS, canopy AO, and cuticular wax sheen when OpacityMode::Mask
    // (coverage.x == 1) OR wind/foliage flag bits (flags.z bit 0 = wind foliage, bit 2 = foliage optics) are set.
    let is_foliage = (material.coverage.x == 1u) || ((material.flags.z & 5u) != 0u);
    let foliage_mask = select(0.0, 1.0, is_foliage);
    let base = material.base_color.rgb * vertex_rgb * base_sample.rgb;
    let sampled_alpha = material.base_color.a * vertex_alpha * base_sample.a;
    if (material.coverage.x == 1u && sampled_alpha < material.factors.w) {
        discard;
    }
    let alpha = select(1.0, sampled_alpha, material.coverage.x == 2u);
    let ndotl = max(dot(n, key), 0.0);
    let csm_visibility = cascaded_shadow_visibility(
        input.world_position,
        wp_dx,
        wp_dy,
        input.camera_depth,
        input.clip_position.xy,
        n,
        key
    );
    let ao_sample = select(
        1.0,
        sample_occlusion_grad(
            material_uv(pom_uv, 3u),
            material_uv_linear(uv0_dx, 3u),
            material_uv_linear(uv0_dy, 3u)
        ).r,
        material.texture_flags.w != 0u
    );
    let ao_strength = bitcast<f32>(material.texture_flags_extra.z);
    let baked_visibility = mix(1.0, ao_sample, ao_strength);
    let gtao = screen_space_gtao_sample(input.clip_position, n, input.camera_depth);
    let ambient_visibility = min(baked_visibility, gtao.visibility);
    let sun_visibility = select(
        csm_visibility,
        min(csm_visibility, gtao.contact_shadow),
        material.flags.w != 0u
    );
    let emissive = material.emissive.rgb * emissive_sample;

    let has_orm_tex = material.texture_flags.z != 0u;
    let mr_sample = select(
        vec4<f32>(0.0, 1.0, 1.0, 1.0),
        sample_metallic_roughness_grad(
            material_uv(pom_uv, 2u),
            material_uv_linear(uv0_dx, 2u),
            material_uv_linear(uv0_dy, 2u)
        ),
        has_orm_tex
    );
    // SHD-12: when ORM texture is bound, sample mr_sample.g directly rather than squaring roughness * orm.g;
    // record non-unit factor diagnostic for AOV mode 8.
    let non_unit_rough_factor = has_orm_tex && abs(material.factors.y - 1.0) > 0.02;
    let non_unit_albedo_factor = (material.texture_flags.x != 0u || svt_enabled)
        && (abs(material.base_color.r - 1.0) > 0.02
            || abs(material.base_color.g - 1.0) > 0.02
            || abs(material.base_color.b - 1.0) > 0.02);
    let authored_rough = select(material.factors.y, mr_sample.g, has_orm_tex);
    let base_rough = clamp(authored_rough + micro_rough_delta, 0.045, 1.0);
    // Kaplanyan/Toksvig geometric specular anti-aliasing suppresses grazing shimmer.
    let dndu = dpdx(n);
    let dndv = dpdy(n);
    let n_var = clamp(0.18 * (dot(dndu, dndu) + dot(dndv, dndv)), 0.0, 0.16);
    let alpha_aa = base_rough * base_rough;
    let roughness = clamp(sqrt(sqrt(min(alpha_aa * alpha_aa + 2.0 * n_var, 1.0))), base_rough, 1.0);
    let metallic = clamp(
        select(
            material.factors.x,
            select(material.factors.x * mr_sample.b, mr_sample.b, abs(material.factors.x - 1.0) <= 0.02),
            has_orm_tex
        ),
        0.0,
        1.0
    );
    let env_sample = sample_environment_lighting(
        input.world_position,
        n,
        view_dir,
        base,
        metallic,
        roughness,
        ambient_visibility
    );

    let aov_mode = u32(round(max(observer._padding0.y, 0.0)));
    if (aov_mode == 1u) {
        return vec4<f32>(clamp(base, vec3<f32>(0.0), vec3<f32>(1.0)), alpha);
    }
    if (aov_mode == 2u) {
        return vec4<f32>(clamp(n * 0.5 + vec3<f32>(0.5), vec3<f32>(0.0), vec3<f32>(1.0)), alpha);
    }
    if (aov_mode == 3u) {
        return vec4<f32>(
            clamp(baked_visibility, 0.0, 1.0),
            clamp(roughness, 0.0, 1.0),
            clamp(metallic, 0.0, 1.0),
            alpha
        );
    }
    if (aov_mode == 4u) {
        return vec4<f32>(vec3<f32>(clamp(ambient_visibility, 0.0, 1.0)), alpha);
    }
    if (aov_mode == 5u) {
        return vec4<f32>(vec3<f32>(clamp(sun_visibility, 0.0, 1.0)), alpha);
    }
    if (aov_mode == 8u) {
        // SHD-12 material factor diagnostic: magenta = both non-unit albedo & roughness,
        // amber = non-unit roughness over bound ORM, red = non-unit albedo over bound texture, green = clean.
        var diag_col = vec3<f32>(0.12, 0.78, 0.28);
        if (non_unit_rough_factor && non_unit_albedo_factor) {
            diag_col = vec3<f32>(0.95, 0.12, 0.85);
        } else if (non_unit_rough_factor) {
            diag_col = vec3<f32>(0.96, 0.62, 0.08);
        } else if (non_unit_albedo_factor) {
            diag_col = vec3<f32>(0.95, 0.18, 0.14);
        }
        return vec4<f32>(diag_col, alpha);
    }

    if (material.flags.x == 1u) {
        var band = 0.20;
        if (ndotl >= 0.66) {
            band = 1.0;
        } else if (ndotl >= 0.22) {
            band = 0.62;
        }
        let facing = clamp(abs(n.z), 0.0, 1.0);
        let rim = pow(1.0 - facing, 3.0);
        let ramp = select(
            vec3<f32>(1.0),
            sample_stylized_ramp(material_uv(vec2<f32>(ndotl, 0.5), 5u)).rgb,
            material.texture_flags_extra.y != 0u
        );
        let stylized_amb = base * (amb_int * ambient_visibility) * ramp;
        let stylized_indirect = select(
            select(env_sample.rgb, stylized_amb, amb_int > 1e-4),
            mix(stylized_amb, env_sample.rgb, 0.35),
            env_sample.a > 0.5 && amb_int > 1e-4
        );
        if (aov_mode == 6u) {
            return vec4<f32>(clamp(stylized_indirect, vec3<f32>(0.0), vec3<f32>(1.0)), alpha);
        }
        let col = stylized_indirect
            + base * planck_solar_chromaticity(key.y) * (band * sun_int * sun_visibility) * ramp + emissive
            + base * rim * 0.12;
        return vec4<f32>(apply_atmosphere(col, input.world_position, key), alpha);
    }

    // Physical MAT5 / PBR metallic-roughness + optical layers
    let ior = clamp(material.transmission_params.y, 1.0, 3.0);
    let ior_r = (ior - 1.0) / (ior + 1.0);
    let dielectric_f0 = clamp(material.factors.z, 0.0, 1.0) * (ior_r * ior_r);
    let ndotv = clamp(dot(n, view_dir), 1e-4, 1.0);
    let base_f0 = mix(vec3<f32>(dielectric_f0), base, metallic);
    let thin_film_nm = material.attenuation_color_film.w;
    let n_coat = normalize(mix(n_geom, n, 0.15));

    let sun_brdf = mat5_eval_direct_brdf(
        n, n_coat, aniso_t, aniso_b, view_dir, key, base, metallic, roughness, base_f0, ndotv
    );

    // Split-sum cubemap IBL with GTAO bent-normal skylight, Jimenez multi-bounce AO,
    // Anisotropic bent-reflection IBL, Clearcoat IBL, Charlie Sheen IBL, BSSRDF IBL,
    // and Beer-Lambert Refractive Transmission IBL.
    let canopy_inner_ao = mix(1.0, mix(0.42, 1.0, smoothstep(-0.35, 0.75, n.y)), foliage_mask);
    let trans_w = clamp(material.transmission_params.x, 0.0, 1.0) * (1.0 - metallic);
    let sss_w = clamp(material.subsurface_params.w, 0.0, 1.0) * (1.0 - metallic);
    let coat_w = clamp(material.coat_params.x, 0.0, 1.0);
    let coat_rough = clamp(material.coat_params.y, 0.045, 1.0);
    let coat_ior = clamp(material.coat_params.z, 1.0, 3.0);
    let sheen_col = material.sheen_params.xyz;
    let sheen_max = max(sheen_col.x, max(sheen_col.y, sheen_col.z));
    let sheen_rough = clamp(material.sheen_params.w, 0.05, 1.0);
    let aniso = clamp(material.anisotropy_params.x, -0.98, 0.98);

    // SHD-01: Attenuate grazing Fresnel by (1.0 - roughness)^2 so matte bark/terrain never shows plastic rim sheen.
    let rough_atten = (1.0 - roughness) * (1.0 - roughness);
    let fresnel_ndotv = mat5_thin_film_fresnel(ndotv, base_f0, metallic, thin_film_nm);
    let fresnel_env = mix(
        base_f0 + (max(vec3<f32>(1.0 - roughness), base_f0) - base_f0) * mesh_pow5(1.0 - ndotv) * rough_atten,
        fresnel_ndotv,
        smoothstep(0.0, 25.0, thin_film_nm) * (1.0 - 0.5 * roughness)
    );

    let k_d_ibl = max(vec3<f32>(1.0) - fresnel_env, vec3<f32>(0.0)) * (1.0 - metallic) * (1.0 - trans_w);
    let irradiance_n = textureSampleLevel(ibl_irradiance_cube, ibl_sampler, n, 0.0).rgb;
    let irradiance_bent = textureSampleLevel(ibl_irradiance_cube, ibl_sampler, gtao.bent_normal, 0.0).rgb;
    let multi_bounce_ao = gtao_multi_bounce(ambient_visibility, base);
    let irradiance_effective = min(irradiance_bent * multi_bounce_ao, irradiance_n);
    let ibl_diffuse_gain = amb_int * 1.15;
    let ddgi_res = sample_ddgi_irradiance(input.world_position, n, view_dir);
    let diffuse_irr_active = mix(
        irradiance_effective * ibl_diffuse_gain,
        ddgi_res.rgb * multi_bounce_ao * ddgi_volume.params.w,
        ddgi_res.a
    );
    var ambient = k_d_ibl * base * diffuse_irr_active * canopy_inner_ao;
    if (sss_w > 1e-4) {
        // Convex energy-conserving blend with AO-gated back-hemisphere irradiance (no double counting)
        let sss_rad = clamp(material.subsurface_params.xyz, vec3<f32>(0.02), vec3<f32>(2.0));
        let irr_back = textureSampleLevel(ibl_irradiance_cube, ibl_sampler, -n, 0.0).rgb * multi_bounce_ao * ibl_diffuse_gain;
        let back_blend = clamp(sss_rad * (0.28 * sss_w * (1.0 - 0.65 * ndotv)), vec3<f32>(0.0), vec3<f32>(0.45));
        let blended_irr = mix(diffuse_irr_active, irr_back, back_blend);
        ambient = k_d_ibl * base * blended_irr * canopy_inner_ao;
    }

    // Unbent isotropic reflection direction (used for Sheen IBL) and bent reflection for Anisotropic IBL
    let iso_refl_dir = reflect(-view_dir, n);
    var ibl_refl_n = n;
    if (abs(aniso) > 1e-4) {
        let aniso_dir = select(aniso_t, aniso_b, aniso >= 0.0);
        let aniso_perp = cross(aniso_dir, view_dir);
        let bent_raw = cross(aniso_perp, aniso_dir);
        let bent_len = length(bent_raw);
        let bent_aniso = select(n, bent_raw / max(bent_len, 1e-5), bent_len > 1e-4);
        let bend_factor = abs(aniso) * clamp(5.0 * roughness, 0.0, 1.0) * 0.65;
        ibl_refl_n = normalize(mix(n, bent_aniso, bend_factor));
    }
    let refl_dir = reflect(-view_dir, ibl_refl_n);
    let brdf_ndotv = select(ndotv, clamp(dot(ibl_refl_n, view_dir), 0.001, 1.0), abs(aniso) > 1e-4);
    let max_reflection_lod = 4.0;
    let prefiltered_spec = textureSampleLevel(
        ibl_specular_cube,
        ibl_sampler,
        refl_dir,
        roughness * max_reflection_lod
    ).rgb;
    let brdf = sample_brdf_lut(brdf_ndotv, roughness);
    let ibl_spec_gain = clamp(amb_int * 2.5 + sun_int * 0.25, 0.0, 1.0);
    let spec_occlusion = clamp(
        pow(max(ndotv + ambient_visibility, 1e-4), exp2(-16.0 * roughness - 1.0)) - 1.0 + ambient_visibility,
        0.0,
        1.0
    );
    // Fdez-Agüera multi-scattering GGX energy compensation with (1-roughness)^2 dielectric grazing attenuation.
    let dfg_ess = max(brdf.x + brdf.y, 0.25);
    let multi_scatter_comp = vec3<f32>(1.0) + base_f0 * (1.0 / dfg_ess - 1.0);
    let grazing_atten = mix(rough_atten, 1.0, metallic);
    let spec_fresnel_base = (base_f0 * brdf.x + vec3<f32>(brdf.y * grazing_atten)) * multi_scatter_comp;
    let spec_fresnel = select(
        spec_fresnel_base,
        mat5_thin_film_fresnel(brdf_ndotv, base_f0, metallic, thin_film_nm) * (brdf.x + brdf.y) * multi_scatter_comp,
        thin_film_nm > 1.0
    );
    var sky_spec = prefiltered_spec * spec_fresnel
        * ibl_spec_gain * spec_occlusion * (1.0 - 0.88 * foliage_mask);

    // Refractive Transmission + Beer-Lambert Volume Attenuation IBL.
    // Note: WP-SOTA-12 implements cubemap IBL refraction + Beer-Lambert volume absorption;
    // screen-space scene-color refraction pass is scoped to WP-SOTA-16 post-processing.
    var transmission_ibl = vec3<f32>(0.0);
    if (trans_w > 1e-4) {
        let thin_walled = (mat5_flags & 1u) != 0u;
        var refract_dir = -view_dir;
        if (!thin_walled) {
            let r1 = refract(-view_dir, n, 1.0 / ior);
            if (dot(r1, r1) > 1e-4) {
                refract_dir = normalize(mix(r1, -view_dir - n * (1.0 - 1.0 / ior) * 0.55, 0.35));
            }
        }
        let refracted_env = textureSampleLevel(
            ibl_specular_cube,
            ibl_sampler,
            refract_dir,
            clamp(roughness * 3.5, 0.0, 4.0)
        ).rgb;
        let atten_col = clamp(material.attenuation_color_film.xyz, vec3<f32>(0.002), vec3<f32>(1.0));
        let atten_dist = material.transmission_params.z;
        // Per material_section.rs contract: attenuation_distance == 0 means zero volume absorption.
        var volume_tau = vec3<f32>(1.0);
        if (atten_dist > 1e-4) {
            let path_thickness = select(mix(0.45, 1.85, ndotv), 0.15, thin_walled);
            let sigma_a = -log(atten_col) / atten_dist;
            volume_tau = exp(-sigma_a * path_thickness);
        }
        let trans_fresnel = max(vec3<f32>(1.0) - fresnel_env, vec3<f32>(0.0));
        transmission_ibl = refracted_env * base * volume_tau * trans_fresnel
            * (trans_w * ibl_spec_gain);
    }

    // Sheen IBL (unbent isotropic reflection lookup, energy-conserving base albedo scaling, no magic gain)
    var sheen_ibl = vec3<f32>(0.0);
    if (sheen_max > 1e-4) {
        let e_sheen = mat5_sheen_directional_albedo(ndotv, sheen_rough);
        let sheen_env = textureSampleLevel(
            ibl_specular_cube,
            ibl_sampler,
            iso_refl_dir,
            mix(2.4, 4.0, sheen_rough)
        ).rgb;
        let sheen_light = mix(irradiance_effective * ibl_diffuse_gain, sheen_env * ibl_spec_gain, 0.65);
        sheen_ibl = sheen_col * e_sheen * sheen_light * spec_occlusion;
        let base_scale = max(1.0 - sheen_max * e_sheen, 0.0);
        ambient = ambient * base_scale;
        sky_spec = sky_spec * base_scale;
    }

    // Clearcoat IBL with directional-reflectance base attenuation and coat-roughness specular occlusion
    var coat_ibl = vec3<f32>(0.0);
    if (coat_w > 1e-4) {
        let c_ndotv = clamp(dot(n_coat, view_dir), 1e-4, 1.0);
        let cr = (coat_ior - 1.0) / (coat_ior + 1.0);
        let cf0 = cr * cr;
        let c_refl = reflect(-view_dir, n_coat);
        let c_prefiltered = textureSampleLevel(
            ibl_specular_cube,
            ibl_sampler,
            c_refl,
            coat_rough * max_reflection_lod
        ).rgb;
        let c_brdf = sample_brdf_lut(c_ndotv, coat_rough);
        let coat_spec_occlusion = clamp(
            pow(max(c_ndotv + ambient_visibility, 1e-4), exp2(-16.0 * coat_rough - 1.0)) - 1.0 + ambient_visibility,
            0.0,
            1.0
        );
        let coat_dir_refl = clamp(cf0 * c_brdf.x + c_brdf.y, 0.0, 1.0);
        coat_ibl = c_prefiltered * (coat_dir_refl * coat_w * ibl_spec_gain * coat_spec_occlusion);
        let coat_atten = max(1.0 - coat_w * coat_dir_refl, 0.0);
        ambient = ambient * coat_atten;
        sky_spec = sky_spec * coat_atten;
        sheen_ibl = sheen_ibl * coat_atten;
        transmission_ibl = transmission_ibl * coat_atten;
    }

    // SHD-01: Unified indirect lighting (never sum local probes + cubemap IBL simultaneously).
    // When amb_int == 0 (probe-only scenes), authored local probes illuminate directly without amb_int scaling.
    let has_ibl_cube = max(irradiance_n.r, max(irradiance_n.g, irradiance_n.b)) > 1e-4 && amb_int > 1e-4;
    let ibl_core = ambient + sky_spec;
    let probe_blended = env_sample.rgb * (amb_int * 1.15);
    let indirect_core = select(
        select(env_sample.rgb, ibl_core, has_ibl_cube),
        mix(ibl_core, probe_blended, 0.35),
        env_sample.a > 0.5 && has_ibl_cube
    );

    if (aov_mode == 6u) {
        let indirect_radiance = indirect_core + sheen_ibl + coat_ibl + transmission_ibl;
        return vec4<f32>(clamp(indirect_radiance, vec3<f32>(0.0), vec3<f32>(1.0)), alpha);
    }
    if (aov_mode == 7u) {
        if (svt_enabled) {
            let svt_dims = max(material.svt_params.xy, vec2<f32>(1.0));
            let tile_sz = max(material.svt_params.z, 1.0);
            let mip_idx = min(svt_res.resident_mip, 8u);
            var band_col = vec3<f32>(0.15, 0.35, 0.92); // Mip 5+ cobalt
            if (mip_idx == 0u) {
                band_col = vec3<f32>(0.92, 0.16, 0.42); // Mip 0 crimson/magenta (finest)
            } else if (mip_idx == 1u) {
                band_col = vec3<f32>(0.96, 0.48, 0.12); // Mip 1 bright orange
            } else if (mip_idx == 2u) {
                band_col = vec3<f32>(0.95, 0.84, 0.16); // Mip 2 warm gold
            } else if (mip_idx == 3u) {
                band_col = vec3<f32>(0.18, 0.85, 0.36); // Mip 3 vibrant emerald
            } else if (mip_idx == 4u) {
                band_col = vec3<f32>(0.12, 0.78, 0.88); // Mip 4 cyan
            }
            let mip_scale = exp2(-f32(mip_idx));
            let tiles_xy = max(ceil(floor(svt_dims * mip_scale) / tile_sz), vec2<f32>(1.0));
            let tile_coord = svt_res.sheet_uv * tiles_xy;
            let tile_frac = fract(tile_coord);
            let fw = max(fwidth(tile_coord), vec2<f32>(1e-4));
            let edge_px = min(
                min(tile_frac.x, 1.0 - tile_frac.x) / fw.x,
                min(tile_frac.y, 1.0 - tile_frac.y) / fw.y
            );
            let grid_line = smoothstep(0.6, 1.4, edge_px);
            let shaded = band_col * (0.28 + 0.72 * grid_line);
            return vec4<f32>(shaded, alpha);
        }
        let lod_nibble = input.meshlet_lod_tag & 0xFu;
        if (lod_nibble != 0u) {
            let lod_idx = lod_nibble - 1u;
            let cluster_id = (input.meshlet_lod_tag >> 8u) & 0xFFFFu;
            var h = cluster_id ^ 0x9e3779b9u;
            h = (h ^ (h >> 16u)) * 0x7feb352du;
            h = (h ^ (h >> 15u)) * 0x846ca68bu;
            h = h ^ (h >> 16u);
            let cluster_hash = f32(h & 0xFFFFu) / 65535.0;
            let cluster_shade = 0.78 + 0.24 * cluster_hash;
            var lod_col = vec3<f32>(0.20, 0.50, 0.96); // LOD3+ cobalt
            if (lod_idx == 0u) {
                lod_col = vec3<f32>(0.14, 0.86, 0.34); // LOD0 emerald
            } else if (lod_idx == 1u) {
                lod_col = vec3<f32>(0.90, 0.84, 0.16); // LOD1 gold
            } else if (lod_idx == 2u) {
                lod_col = vec3<f32>(0.96, 0.44, 0.14); // LOD2 orange
            }
            return vec4<f32>(clamp(lod_col * cluster_shade, vec3<f32>(0.0), vec3<f32>(1.0)), alpha);
        }
        return vec4<f32>(0.14, 0.84, 0.28, alpha);
    }
    // 4-lane .emf PROSPECT-D foliar Beer-Lambert mesophyll transmittance
    // ([0.445, 0.545, 0.610, 0.675] um) + restrained cuticular wax sheen (no chalky wash).
    var foliage_scatter = vec3<f32>(0.0);
    if (foliage_mask > 0.0) {
        let back_l = max(dot(view_dir, -key), 0.0);
        let leaf_path = 0.42 / max(ndotv, 0.28);
        let chl_sigma4 = vec4<f32>(3.40, 0.48, 1.75, 3.10);
        let prospect_tau4 = exp(-chl_sigma4 * leaf_path);
        let lambda_um4 = vec4<f32>(0.445, 0.545, 0.610, 0.675);
        let wax_ior4 = vec4<f32>(1.44) + vec4<f32>(0.0048) / (lambda_um4 * lambda_um4);
        let wax_f0_4 = ((wax_ior4 - vec4<f32>(1.0)) / (wax_ior4 + vec4<f32>(1.0)))
            * ((wax_ior4 - vec4<f32>(1.0)) / (wax_ior4 + vec4<f32>(1.0)));
        let sggx_velvet = (pow(max(1.0 - ndotv, 1e-6), 2.8) / max(ndotv + roughness, 0.25)) * (0.14 + 0.36 * ndotl);
        let trans_phase = pow(max(back_l, 1e-6), 2.6) * (0.38 + 0.62 * (1.0 - ndotl));
        let foliar_rad4 = prospect_tau4 * (trans_phase * 0.62) + (wax_f0_4 * 1.15 + prospect_tau4 * 0.22) * (sggx_velvet * 0.14);
        let foliar_tristimulus = vec3<f32>(
            dot(foliar_rad4, vec4<f32>(0.08, 0.34, 0.46, 0.16)),
            dot(foliar_rad4, vec4<f32>(0.06, 0.72, 0.20, 0.02)),
            dot(foliar_rad4, vec4<f32>(0.36, 0.10, 0.02, 0.00))
        );
        foliage_scatter = base * foliar_tristimulus * sun_rgb * (foliage_mask * 1.75 * (0.30 + 0.70 * sun_visibility));
    }
    let local_direct = evaluate_clustered_lights(
        input.clip_position,
        input.world_position,
        n,
        n_coat,
        aniso_t,
        aniso_b,
        view_dir,
        base,
        metallic,
        roughness,
        base_f0,
        ndotv,
        spec_fresnel
    );
    let col = indirect_core + sheen_ibl + coat_ibl + transmission_ibl
        + sun_brdf * (sun_rgb * sun_visibility)
        + local_direct + foliage_scatter + emissive;
    return vec4<f32>(apply_atmosphere(col, input.world_position, key), alpha);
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
    let f = f0 + (vec3<f32>(1.0) - f0) * pow(1.0 - vdoth, 5.0);
    let spec = d_ggx * g_v * g_l * f / max(4.0 * ndotv * ndotl, 1e-4);
    let diff = (vec3<f32>(1.0) - f) * base * ((1.0 - metallic) / 3.14159265);
    return (diff + spec) * ndotl;
}

fn ltc_integrate_edge_vec(v1: vec3<f32>, v2: vec3<f32>) -> vec3<f32> {
    let x = clamp(dot(v1, v2), -0.9999, 0.9999);
    let y = abs(x);
    let a = 0.8543985 + (0.4965155 + 0.0145206 * y) * y;
    let b = 3.4175940 + (4.1616724 + y) * y;
    let v = a / b;
    let theta_sintheta = select(
        0.5 * inverseSqrt(max(1.0 - x * x, 1e-7)) - v,
        v,
        x > 0.0
    );
    return cross(v1, v2) * theta_sintheta;
}

fn ltc_clip_poly_z_pos(
    in_pts: array<vec3<f32>, 5>,
    in_count: u32,
    out_pts: ptr<function, array<vec3<f32>, 6>>
) -> u32 {
    var count = 0u;
    if (in_count < 3u) {
        return 0u;
    }
    var prev = in_pts[in_count - 1u];
    var prev_in = prev.z >= 0.0;
    for (var i = 0u; i < in_count; i = i + 1u) {
        let cur = in_pts[i];
        let cur_in = cur.z >= 0.0;
        if (cur_in != prev_in) {
            let t = prev.z / (prev.z - cur.z);
            let hit = prev + (cur - prev) * t;
            if (count < 6u) {
                (*out_pts)[count] = vec3<f32>(hit.x, hit.y, 0.0);
                count = count + 1u;
            }
        }
        if (cur_in && count < 6u) {
            (*out_pts)[count] = cur;
            count = count + 1u;
        }
        prev = cur;
        prev_in = cur_in;
    }
    return count;
}

fn ltc_form_factor_poly(pts: array<vec3<f32>, 6>, count: u32) -> f32 {
    if (count < 3u) {
        return 0.0;
    }
    var vsum = vec3<f32>(0.0);
    for (var i = 0u; i < count; i = i + 1u) {
        let j = select(i + 1u, 0u, i + 1u >= count);
        let v1 = pts[i] / max(length(pts[i]), 1e-6);
        let v2 = pts[j] / max(length(pts[j]), 1e-6);
        vsum = vsum + ltc_integrate_edge_vec(v1, v2);
    }
    return clamp(abs(vsum.z), 0.0, 1.0);
}

fn eval_ltc_area_rect(
    light: SceneLight,
    world_pos: vec3<f32>,
    n: vec3<f32>,
    n_coat: vec3<f32>,
    view_dir: vec3<f32>,
    base: vec3<f32>,
    metallic: f32,
    roughness: f32,
    ndotv: f32,
    spec_fresnel: vec3<f32>
) -> vec3<f32> {
    let center = light.position_radius.xyz;
    let radius = max(light.position_radius.w, 0.1);
    let ln = normalize(light.direction_type.xyz);
    let rel = world_pos - center;
    if (dot(rel, ln) <= -1e-4) {
        return vec3<f32>(0.0);
    }
    let lu = normalize(light.shape_or_cone.xyz);
    let hw = max(light.shape_or_cone.w, 0.02);
    let lv = normalize(light.area_bitangent_height.xyz);
    let hh = max(light.area_bitangent_height.w, 0.02);

    let cl_u = clamp(dot(rel, lu), -hw, hw);
    let cl_v = clamp(dot(rel, lv), -hh, hh);
    let closest = center + lu * cl_u + lv * cl_v;
    let dist_rect = length(world_pos - closest);
    let ratio = dist_rect / radius;
    let r2 = ratio * ratio;
    let window = clamp(1.0 - r2 * r2, 0.0, 1.0);
    let atten = window * window;
    if (atten <= 1e-5) {
        return vec3<f32>(0.0);
    }

    // Orthonormal shading tangent basis (T1, T2, N) aligned with V
    let v_perp = view_dir - n * dot(view_dir, n);
    let v_perp_len = length(v_perp);
    let fallback_axis = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(n.x) > 0.9);
    let t1 = select(normalize(cross(fallback_axis, n)), v_perp / max(v_perp_len, 1e-5), v_perp_len > 1e-4);
    let t2 = cross(n, t1);

    let ex = lu * hw;
    let ey = lv * hh;
    let d0 = (center - ex - ey) - world_pos;
    let d1 = (center + ex - ey) - world_pos;
    let d2 = (center + ex + ey) - world_pos;
    let d3 = (center - ex + ey) - world_pos;

    var quad_local: array<vec3<f32>, 5>;
    quad_local[0] = vec3<f32>(dot(d0, t1), dot(d0, t2), dot(d0, n));
    quad_local[1] = vec3<f32>(dot(d1, t1), dot(d1, t2), dot(d1, n));
    quad_local[2] = vec3<f32>(dot(d2, t1), dot(d2, t2), dot(d2, n));
    quad_local[3] = vec3<f32>(dot(d3, t1), dot(d3, t2), dot(d3, n));
    quad_local[4] = vec3<f32>(0.0);

    // Clip rectangle to shading upper hemisphere (z >= 0) for exact diffuse LTC & zero underground leak
    var clipped_h: array<vec3<f32>, 6>;
    let h_count = ltc_clip_poly_z_pos(quad_local, 4u, &clipped_h);
    if (h_count < 3u) {
        return vec3<f32>(0.0);
    }
    let diff_ff = ltc_form_factor_poly(clipped_h, h_count);

    // Analytic GGX LTC inverse transform M^{-1}(roughness, ndotv) centered on reflection lobe
    let cos_t = clamp(ndotv, 1e-4, 1.0);
    let sin_t = sqrt(max(1.0 - cos_t * cos_t, 0.0));
    let r_local = vec3<f32>(-sin_t, 0.0, cos_t);
    let rough2 = roughness * roughness;
    let z_r = normalize(mix(r_local, vec3<f32>(0.0, 0.0, 1.0), rough2 * rough2));
    let y_r = vec3<f32>(0.0, 1.0, 0.0);
    let x_r = cross(y_r, z_r);
    let inv_alpha = 1.0 / clamp(rough2, 0.018, 1.0);

    var spec_in: array<vec3<f32>, 5>;
    let clamp_count = min(h_count, 5u);
    for (var k = 0u; k < clamp_count; k = k + 1u) {
        let p = clipped_h[k];
        spec_in[k] = vec3<f32>(dot(p, x_r) * inv_alpha, dot(p, y_r) * inv_alpha, dot(p, z_r));
    }
    var spec_clipped: array<vec3<f32>, 6>;
    let spec_count = ltc_clip_poly_z_pos(spec_in, clamp_count, &spec_clipped);
    let spec_ff = ltc_form_factor_poly(spec_clipped, spec_count);

    let trans_w = clamp(material.transmission_params.x, 0.0, 1.0) * (1.0 - metallic);
    let sss_w = clamp(material.subsurface_params.w, 0.0, 1.0) * (1.0 - metallic);
    let sheen_col = material.sheen_params.xyz;
    let sheen_max = max(sheen_col.x, max(sheen_col.y, sheen_col.z));
    let sheen_rough = clamp(material.sheen_params.w, 0.05, 1.0);
    let coat_w = clamp(material.coat_params.x, 0.0, 1.0);
    let coat_rough = clamp(material.coat_params.y, 0.045, 1.0);
    let coat_ior = clamp(material.coat_params.z, 1.0, 3.0);

    let k_d = max(vec3<f32>(1.0) - spec_fresnel, vec3<f32>(0.0)) * (1.0 - metallic) * (1.0 - trans_w);
    let sss_rad = clamp(material.subsurface_params.xyz, vec3<f32>(0.02), vec3<f32>(2.0));
    let diff_term = k_d * base * (diff_ff * (1.0 - sss_w) + diff_ff * sss_w * mix(vec3<f32>(1.0), clamp(sss_rad, vec3<f32>(0.2), vec3<f32>(1.0)), 0.45));
    var out_col = diff_term + spec_fresnel * spec_ff;

    if (sheen_max > 1e-4) {
        let e_sheen = mat5_sheen_directional_albedo(ndotv, sheen_rough);
        let sheen_scale = max(1.0 - sheen_max * e_sheen, 0.0);
        out_col = out_col * sheen_scale + sheen_col * (e_sheen * diff_ff);
    }

    if (coat_w > 1e-4) {
        let c_ndotv = max(dot(n_coat, view_dir), 1e-4);
        let cr = (coat_ior - 1.0) / (coat_ior + 1.0);
        let cf0 = cr * cr;
        let f_coat = cf0 + (1.0 - cf0) * pow(1.0 - c_ndotv, 5.0);
        let c_rough2 = coat_rough * coat_rough;
        let c_zr = normalize(mix(r_local, vec3<f32>(0.0, 0.0, 1.0), c_rough2 * c_rough2));
        let c_xr = cross(y_r, c_zr);
        let c_inv_alpha = 1.0 / clamp(c_rough2, 0.018, 1.0);
        var c_spec_in: array<vec3<f32>, 5>;
        for (var k = 0u; k < clamp_count; k = k + 1u) {
            let p = clipped_h[k];
            c_spec_in[k] = vec3<f32>(dot(p, c_xr) * c_inv_alpha, dot(p, y_r) * c_inv_alpha, dot(p, c_zr));
        }
        var c_spec_clipped: array<vec3<f32>, 6>;
        let c_spec_count = ltc_clip_poly_z_pos(c_spec_in, clamp_count, &c_spec_clipped);
        let c_spec_ff = ltc_form_factor_poly(c_spec_clipped, c_spec_count);
        out_col = out_col * max(1.0 - coat_w * f_coat, 0.0) + vec3<f32>(coat_w * f_coat * c_spec_ff);
    }

    let radiance = light.color_intensity.rgb * light.color_intensity.w * atten;
    return out_col * radiance;
}

fn eval_area_disk_or_sphere(
    light: SceneLight,
    is_disk: bool,
    world_pos: vec3<f32>,
    n: vec3<f32>,
    n_coat: vec3<f32>,
    aniso_t: vec3<f32>,
    aniso_b: vec3<f32>,
    view_dir: vec3<f32>,
    base: vec3<f32>,
    metallic: f32,
    roughness: f32,
    base_f0: vec3<f32>,
    ndotv: f32
) -> vec3<f32> {
    let center = light.position_radius.xyz;
    let inf_r = max(light.position_radius.w, 0.1);
    let shape_r = max(light.shape_or_cone.w, 0.02);
    let to_center = center - world_pos;
    let d_center = length(to_center);
    let ratio = max(d_center - shape_r, 0.0) / inf_r;
    let r2 = ratio * ratio;
    let window = clamp(1.0 - r2 * r2, 0.0, 1.0);
    let atten = (window * window) / (d_center * d_center + shape_r * shape_r + 1.0);
    if (atten <= 1e-5) {
        return vec3<f32>(0.0);
    }
    var emitter_factor = 1.0;
    if (is_disk) {
        let ln = normalize(light.direction_type.xyz);
        emitter_factor = max(dot(-to_center / max(d_center, 1e-4), ln), 0.0);
        if (emitter_factor <= 1e-4) {
            return vec3<f32>(0.0);
        }
    }
    // Karis representative-point area specular broadening with MAT5 BSDF parity
    let refl = reflect(-view_dir, n);
    let center_to_ray = dot(to_center, refl) * refl - to_center;
    let closest_pt = to_center + center_to_ray * clamp(shape_r / max(length(center_to_ray), 1e-4), 0.0, 1.0);
    let l_spec = normalize(closest_pt);
    let a = roughness * roughness;
    let a_prime = clamp(a + shape_r / max(2.0 * d_center, 1e-3), 0.04, 1.0);
    let norm = (a * a) / max(a_prime * a_prime, 1e-4);
    let rough_eff = sqrt(a_prime);
    let l_diff = to_center / max(d_center, 1e-4);
    let brdf_diff_and_layers = mat5_eval_direct_brdf(
        n, n_coat, aniso_t, aniso_b, view_dir, l_diff, base, metallic, rough_eff, base_f0, ndotv
    );
    let spec_rep = mat5_eval_direct_brdf(
        n, n_coat, aniso_t, aniso_b, view_dir, l_spec, vec3<f32>(0.0), 1.0, rough_eff, base_f0, ndotv
    ) * norm;
    let radiance = light.color_intensity.rgb * light.color_intensity.w * atten * emitter_factor;
    return (brdf_diff_and_layers + spec_rep * 0.5) * radiance;
}

fn evaluate_clustered_lights(
    clip_pos: vec4<f32>,
    world_pos: vec3<f32>,
    n: vec3<f32>,
    n_coat: vec3<f32>,
    aniso_t: vec3<f32>,
    aniso_b: vec3<f32>,
    view_dir: vec3<f32>,
    base: vec3<f32>,
    metallic: f32,
    roughness: f32,
    base_f0: vec3<f32>,
    ndotv: f32,
    spec_fresnel: vec3<f32>
) -> vec3<f32> {
    let total_lights = scene_lights.grid_and_count.w;
    if (total_lights == 0u) {
        return vec3<f32>(0.0);
    }
    let gx = max(scene_lights.grid_and_count.x, 1u);
    let gy = max(scene_lights.grid_and_count.y, 1u);
    let gz = max(scene_lights.grid_and_count.z, 1u);
    let w = max(scene_lights.view_bounds.x, 1.0);
    let h = max(scene_lights.view_bounds.y, 1.0);
    let near = max(scene_lights.view_bounds.z, 1e-4);
    let far = max(scene_lights.view_bounds.w, near + 1.0);

    let tile_x = min(u32(clamp(clip_pos.x / w, 0.0, 0.9999) * f32(gx)), gx - 1u);
    let tile_y = min(u32(clamp(clip_pos.y / h, 0.0, 0.9999) * f32(gy)), gy - 1u);
    let view_pos = (scene_lights.view_matrix * vec4<f32>(world_pos, 1.0)).xyz;
    let lin_z = clamp(-view_pos.z, near, far);
    let z_t = log2(lin_z / near) / max(log2(far / near), 1e-4);
    let tile_z = min(u32(clamp(z_t, 0.0, 0.9999) * f32(gz)), gz - 1u);
    let cluster_idx = min(tile_x + tile_y * gx + tile_z * (gx * gy), 1023u);

    let mask = cluster_masks.masks[cluster_idx];
    if (mask.x == 0u && mask.y == 0u && mask.z == 0u && mask.w == 0u) {
        return vec3<f32>(0.0);
    }

    var accum = vec3<f32>(0.0);
    for (var word_idx = 0u; word_idx < 4u; word_idx = word_idx + 1u) {
        var bits = mask.x;
        if (word_idx == 1u) { bits = mask.y; }
        else if (word_idx == 2u) { bits = mask.z; }
        else if (word_idx == 3u) { bits = mask.w; }

        while (bits != 0u) {
            let bit = ctz32(bits);
            bits = bits & (bits - 1u);
            let light_idx = (word_idx << 5u) + bit;
            if (light_idx >= total_lights) {
                break;
            }
            let light = scene_lights.lights[light_idx];
            let ltype = u32(round(light.direction_type.w));
            if (ltype == 0u) {
                let l_dir = normalize(light.direction_type.xyz);
                let brdf = mat5_eval_direct_brdf(
                    n, n_coat, aniso_t, aniso_b, view_dir, l_dir, base, metallic, roughness, base_f0, ndotv
                );
                accum = accum + brdf * light.color_intensity.rgb * light.color_intensity.w;
            } else if (ltype == 1u || ltype == 2u) {
                let to_light = light.position_radius.xyz - world_pos;
                let d2 = dot(to_light, to_light);
                let d = sqrt(max(d2, 1e-6));
                let l_dir = to_light / d;
                let ratio = d / max(light.position_radius.w, 1e-3);
                let r2 = ratio * ratio;
                let window = clamp(1.0 - r2 * r2, 0.0, 1.0);
                var atten = (window * window) / (d2 + 1.0);
                if (ltype == 2u) {
                    let spot_dir = normalize(light.direction_type.xyz);
                    let cos_theta = dot(-l_dir, spot_dir);
                    let cos_inner = light.shape_or_cone.x;
                    let cos_outer = light.shape_or_cone.y;
                    let t = clamp((cos_theta - cos_outer) / max(cos_inner - cos_outer, 1e-4), 0.0, 1.0);
                    atten = atten * t * t;
                }
                if (atten > 1e-5) {
                    var local_vis = 1.0;
                    if (material.flags.w != 0u && light.shape_or_cone.z > 0.5 && local_shadow_uniform.atlas_params.x > 0.5) {
                        var face_idx = 0u;
                        if (ltype == 1u) {
                            let from_light = world_pos - light.position_radius.xyz;
                            let ad = abs(from_light);
                            if (ad.x >= ad.y && ad.x >= ad.z) {
                                face_idx = select(1u, 0u, from_light.x >= 0.0);
                            } else if (ad.y >= ad.z) {
                                face_idx = select(3u, 2u, from_light.y >= 0.0);
                            } else {
                                face_idx = select(5u, 4u, from_light.z >= 0.0);
                            }
                        }
                        local_vis = sample_local_shadow_atlas(
                            light_idx, face_idx, world_pos, n, l_dir, clip_pos.xy
                        );
                    }
                    if (local_vis > 1e-4) {
                        let brdf = mat5_eval_direct_brdf(
                            n, n_coat, aniso_t, aniso_b, view_dir, l_dir, base, metallic, roughness, base_f0, ndotv
                        );
                        accum = accum + brdf * light.color_intensity.rgb * (light.color_intensity.w * atten * local_vis);
                    }
                }
            } else if (ltype == 3u) {
                accum = accum + eval_ltc_area_rect(
                    light, world_pos, n, n_coat, view_dir, base, metallic, roughness, ndotv, spec_fresnel
                );
            } else {
                accum = accum + eval_area_disk_or_sphere(
                    light, ltype == 4u, world_pos, n, n_coat, aniso_t, aniso_b, view_dir, base, metallic, roughness, base_f0, ndotv
                );
            }
        }
    }
    return accum;
}

// R32Uint carries a tagged visible-instance slot. The CPU resolves the slot through the
// submission-time semantic-ID snapshot, preserving the full u64 identity without shader-u64
// requirements. Alpha MASK follows forward coverage; nearly invisible BLEND fragments do not
// steal a pick from visible geometry behind them.
@fragment
fn picking_fragment_main(input: VertexOutput) -> @location(0) u32 {
    let use_vertex_color = material.flags.y != 0u;
    let vertex_alpha = select(1.0, input.color.a, use_vertex_color);
    let base_sample = select(
        vec4<f32>(1.0),
        sample_base_color(material_uv(input.uv0, 0u)),
        material.texture_flags.x != 0u
    );
    let alpha = material.base_color.a * vertex_alpha * base_sample.a;
    if (material.coverage.x == 1u && alpha < material.factors.w) {
        discard;
    }
    if (material.coverage.x == 2u && alpha < 0.05) {
        discard;
    }
    return 0x80000000u | input.instance_index;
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
    let mie_glow = vec3<f32>(1.18, 0.92, 0.66) * (pow(sun_align, 6.0) * 0.45);
    let aerial_color = atmosphere.fog_color_density.rgb + mie_glow;
    return mix(rgb, aerial_color, fog_amount);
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
    // Exact orthographic world-space texel size from light_view_projection X-axis scale:
    let inv_half_extent = max(length(vec3<f32>(m[0].x, m[1].x, m[2].x)), 1e-4);
    let world_texel = (2.0 * texel) / inv_half_extent;
    // Normal-offset bias eliminates grazing-face self-shadowing without peter-panning flat receivers.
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
    let seam_safe_pcss = local_shadow_uniform.sun_extra.w > 1.5;
    let plane = select(
        shadow_receiver_gradient(d_recv_x, d_recv_y, texel, sun_shadow.params.z),
        vec3<f32>(0.0),
        seam_safe_pcss
    );
    let rot_angle = select(shadow_ign_angle(pixel_xy), 0.0, seam_safe_pcss);
    let layer = i32(cascade_idx);

    let pcss_enabled = local_shadow_uniform.sun_extra.w > 0.5;
    if (!pcss_enabled) {
        // Low-tier H0/H1 fallback: 4-tap IGN-rotated Vogel disk PCF.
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

    // Multi-depth stratified blocker search using hardware comparison sampling (0 extra TUs,
    // 100% WebGL2 GLSL ES 3.00 compatible): distinguishes tight contact blockers from elevated
    // casters to drive physical variable-penumbra filtering.
    let cascade_scale = 1.0 / (1.0 + f32(cascade_idx) * 0.65);
    let grazing_scale = smoothstep(0.05, 0.45, ndotl);
    let search_radius = max(1.5, 6.5 * cascade_scale * mix(0.35, 1.0, grazing_scale)) * texel;
    let tiers = vec4<f32>(0.004, 0.012, 0.026, 0.055);
    var blocker_dz_sum = 0.0;
    var blocker_weight = 0.0;
    for (var k = 0u; k < 8u; k = k + 1u) {
        let r = sqrt((f32(k) + 0.5) / 8.0) * search_radius;
        let theta = f32(k) * 2.3999632 + rot_angle;
        let s_uv = clamp(recv.xy + vec2<f32>(cos(theta), sin(theta)) * r, vec2<f32>(0.0), vec2<f32>(1.0));
        let tap = (s_uv - recv.xy) / texel;
        let base_cmp = shadow_receiver_compare_depth(
            recv.z, plane, tap, fract(s_uv / texel - vec2<f32>(0.5)), ndotl, sun_shadow.params.z
        );
        let tier_idx = k & 3u;
        var dz = tiers.x;
        if (tier_idx == 1u) { dz = tiers.y; }
        else if (tier_idx == 2u) { dz = tiers.z; }
        else if (tier_idx == 3u) { dz = tiers.w; }
        let lit = textureSampleCompareLevel(
            sun_shadow_csm, sun_shadow_sampler, s_uv, layer, max(base_cmp - dz, 0.0)
        );
        let blocked = 1.0 - lit;
        blocker_dz_sum += blocked * dz;
        blocker_weight += blocked;
    }
    let avg_dz = select(0.0, blocker_dz_sum / max(blocker_weight, 1e-4), blocker_weight > 0.001);
    let light_size = max(local_shadow_uniform.sun_extra.y, 0.25);
    let max_penumbra = max(2.25, 9.0 * cascade_scale) * mix(0.35, 1.0, grazing_scale);
    let penumbra_texels = clamp(
        1.0 + light_size * avg_dz * 260.0 * cascade_scale * mix(0.35, 1.0, grazing_scale),
        1.0,
        max(max_penumbra, 1.0)
    );
    let filter_radius = penumbra_texels * texel;

    var visibility = 0.0;
    for (var i = 0u; i < 12u; i = i + 1u) {
        let r = sqrt((f32(i) + 0.5) / 12.0) * filter_radius;
        let theta = f32(i) * 2.3999632 + rot_angle + 0.7853982;
        let s_uv = clamp(recv.xy + vec2<f32>(cos(theta), sin(theta)) * r, vec2<f32>(0.0), vec2<f32>(1.0));
        let tap = (s_uv - recv.xy) / texel;
        let cmp = shadow_receiver_compare_depth(
            recv.z, plane, tap, fract(s_uv / texel - vec2<f32>(0.5)), ndotl, sun_shadow.params.z
        );
        visibility += textureSampleCompareLevel(sun_shadow_csm, sun_shadow_sampler, s_uv, layer, cmp);
    }
    return visibility / 12.0;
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
    if (sun_shadow.params.x < 0.5 || material.flags.w == 0u) {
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
        if (i >= active_cascades) {
            break;
        }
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
        if (s >= slot_count) {
            break;
        }
        let lb = local_shadow_uniform.slots[s].light_and_bias_params;
        if (lb.w > 0.5
            && u32(round(lb.x)) == light_idx
            && u32(round(lb.y)) == face_idx)
        {
            found_idx = s;
            found = true;
            break;
        }
    }
    if (!found) {
        return 1.0;
    }
    let normal_bias = local_shadow_uniform.atlas_params.w;
    let biased_pos = world_pos + normal * normal_bias;
    let clip = local_shadow_uniform.slots[found_idx].light_view_projection * vec4<f32>(biased_pos, 1.0);
    if (clip.w <= 1e-4) {
        return 1.0;
    }
    let ndc = clip.xyz / clip.w;
    let local_uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if (ndc.z < 0.0 || ndc.z > 1.0 || any(local_uv < vec2<f32>(0.0)) || any(local_uv > vec2<f32>(1.0))) {
        return 1.0;
    }
    let inv_atlas = local_shadow_uniform.atlas_params.y;
    let pcf_radius = max(local_shadow_uniform.atlas_params.z, 1.0) * inv_atlas;
    let rect = local_shadow_uniform.slots[found_idx].atlas_uv_rect;
    let pad = 1.5 * inv_atlas;
    let uv_min = rect.xy + vec2<f32>(pad);
    let uv_max = rect.xy + rect.zw - vec2<f32>(pad);
    let base_uv = clamp(rect.xy + local_uv * rect.zw, uv_min, uv_max);
    let ndotl = max(dot(normal, light_dir), 0.0);
    let depth_bias = local_shadow_uniform.slots[found_idx].light_and_bias_params.z * (1.0 + 2.0 * (1.0 - ndotl));
    let cmp_depth = clamp(ndc.z - depth_bias, 0.0, 1.0);
    let rot_angle = shadow_ign_angle(pixel_xy);

    var vis = 0.0;
    for (var i = 0u; i < 8u; i = i + 1u) {
        let r = sqrt((f32(i) + 0.5) / 8.0) * pcf_radius;
        let theta = f32(i) * 2.3999632 + rot_angle;
        let s_uv = clamp(base_uv + vec2<f32>(cos(theta), sin(theta)) * r, uv_min, uv_max);
        vis += textureSampleCompareLevel(local_shadow_atlas, sun_shadow_sampler, s_uv, cmp_depth);
    }
    return vis * 0.125;
}

const AODEPTH_LOG1P_BA16: f32 = 1.0;

struct GtaoSample {
    visibility: f32,
    bent_normal: vec3<f32>,
    contact_shadow: f32,
};

fn decode_oct_normal(rg: vec2<f32>) -> vec3<f32> {
    let encoded = rg * 2.0 - vec2<f32>(1.0);
    var normal = vec3<f32>(encoded, 1.0 - abs(encoded.x) - abs(encoded.y));
    let fold = clamp(-normal.z, 0.0, 1.0);
    normal.x += select(-fold, fold, normal.x >= 0.0);
    normal.y += select(-fold, fold, normal.y >= 0.0);
    return normalize(normal);
}

// Jimenez et al. (2016) multi-bounce diffuse ambient occlusion approximation.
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
    let n = normalize(normal);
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
            let dn = max(dot(n, stored_normal), 0.0);
            let dn2 = dn * dn;
            let dn4 = dn2 * dn2;
            let dn8 = dn4 * dn4;
            let bilateral = exp(-abs(stored_depth - depth) * 96.0) * (dn8 * dn8);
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
    let raw_bent = select(n, normalize(bent_total), dot(bent_total, bent_total) > 1e-6);
    let bent = normalize(mix(n, raw_bent, 0.75));
    return GtaoSample(vis, bent, cs);
}


// ── GPU PGA Dual-Quaternion Skinning & .10d PROC1 Harmonic Motor Oscillation ──

struct PgaSkinMotor {
    r: vec4<f32>,
    d: vec4<f32>,
};

fn pga_blade4_to_quat(b: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(b.x, -b.w, -b.z, -b.y);
}

fn pga_quat_mul(a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(
        a.x * b.x - a.y * b.y - a.z * b.z - a.w * b.w,
        a.x * b.y + a.y * b.x + a.z * b.w - a.w * b.z,
        a.x * b.z - a.y * b.w + a.z * b.x + a.w * b.y,
        a.x * b.w + a.y * b.z - a.z * b.y + a.w * b.x
    );
}

fn pga_motor_blend_4(
    m0_r: vec4<f32>, m0_d: vec4<f32>,
    m1_r: vec4<f32>, m1_d: vec4<f32>,
    m2_r: vec4<f32>, m2_d: vec4<f32>,
    m3_r: vec4<f32>, m3_d: vec4<f32>,
    weights: vec4<f32>
) -> PgaSkinMotor {
    let s1 = select(1.0, -1.0, dot(m0_r, m1_r) < 0.0);
    let s2 = select(1.0, -1.0, dot(m0_r, m2_r) < 0.0);
    let s3 = select(1.0, -1.0, dot(m0_r, m3_r) < 0.0);
    let w1 = weights.y * s1;
    let w2 = weights.z * s2;
    let w3 = weights.w * s3;
    let r_sum = m0_r * weights.x + m1_r * w1 + m2_r * w2 + m3_r * w3;
    let d_sum = m0_d * weights.x + m1_d * w1 + m2_d * w2 + m3_d * w3;
    let inv_norm = inverseSqrt(max(dot(r_sum, r_sum), 1e-12));
    let r_unit = r_sum * inv_norm;
    let d_scaled = d_sum * inv_norm;
    let d_ortho = d_scaled - r_unit * dot(r_unit, d_scaled);
    return PgaSkinMotor(r_unit, d_ortho);
}

fn pga_motor_transform_point(m: PgaSkinMotor, p: vec3<f32>) -> vec3<f32> {
    let qr = pga_blade4_to_quat(m.r);
    let qd = pga_blade4_to_quat(m.d);
    let qr_conj = vec4<f32>(qr.x, -qr.y, -qr.z, -qr.w);
    let p_q = vec4<f32>(0.0, p.x, p.y, p.z);
    let p_rot = pga_quat_mul(pga_quat_mul(qr, p_q), qr_conj);
    let t_q = pga_quat_mul(qd, qr_conj);
    return vec3<f32>(
        p_rot.y + 2.0 * t_q.y,
        p_rot.z + 2.0 * t_q.z,
        p_rot.w + 2.0 * t_q.w
    );
}

fn pga_motor_transform_vector(m_r: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let qr = pga_blade4_to_quat(m_r);
    let qr_conj = vec4<f32>(qr.x, -qr.y, -qr.z, -qr.w);
    let v_q = vec4<f32>(0.0, v.x, v.y, v.z);
    let v_rot = pga_quat_mul(pga_quat_mul(qr, v_q), qr_conj);
    return vec3<f32>(v_rot.y, v_rot.z, v_rot.w);
}

fn pga_eval_proc_motor_oscillation(
    pos: vec3<f32>,
    axis: vec3<f32>,
    amp_rad: f32,
    freq_hz: f32,
    damping: f32,
    time_s: f32,
    phase_rad: f32
) -> vec3<f32> {
    let omega = 6.283185307 * freq_hz;
    let decay = exp(-damping * max(time_s, 0.0));
    let theta = amp_rad * sin(omega * time_s + phase_rad) * decay;
    let half_theta = theta * 0.5;
    let ax = normalize(select(vec3<f32>(0.0, 0.0, 1.0), axis, dot(axis, axis) > 1e-8));
    let s = sin(half_theta);
    let r = vec4<f32>(cos(half_theta), s * (-ax.z), s * ax.y, s * (-ax.x));
    return pga_motor_transform_vector(r, pos);
}
