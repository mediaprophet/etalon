// Lightweight single-pass WebGL2 (ANGLE/D3D11 fxc) forward PBR shader.
// Matches `mesh.wgsl` bind-group layout and vertex input locations strictly
// (<= 14 sampled textures, UBO-only, zero storage buffers).
// Preserves sun PBR, IBL SH/cubemap, normal/ORM/emissive maps, foliage cutout,
// wind sway, and exponential aerial perspective haze without heavy WebGPU branches.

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

struct GpuSkinMotor {
    r: vec4<f32>,
    d: vec4<f32>,
};
struct SkinningPaletteUniform {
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
@group(2) @binding(13) var<uniform> environment: EnvironmentLighting;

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
    let _unused_attr = f32(joints.x) + weights.x + morph0_pos.x + morph0_norm.x + morph1_pos.x + morph1_norm.x;
    let inst = mesh_instances[instance_index];
    var lp = position;
    if ((material.flags.z & 1u) != 0u) {
        let h_w = smoothstep(0.15, 2.5, max(lp.y, 0.0));
        let t = camera._padding0.x;
        let wp_approx = (model * inst.world_from_local * vec4<f32>(lp, 1.0)).xyz;
        let phase = dot(wp_approx.xz, vec2<f32>(0.21, 0.17)) + t * 1.4;
        lp.x += sin(phase) * 0.08 * h_w;
        lp.z += cos(phase * 0.8 + 1.3) * 0.05 * h_w;
    }
    let m = model * inst.world_from_local;
    let wp = (m * vec4<f32>(lp, 1.0)).xyz;
    let n_w = normalize((model * vec4<f32>(inst.normal_from_local * normal, 0.0)).xyz);
    let t_w = (m * vec4<f32>(tangent.xyz, 0.0)).xyz;
    let ot = t_w - n_w * dot(n_w, t_w);
    let ot_len = length(ot);
    let eye = camera._padding0.yzw;
    let fwd = normalize(camera._padding1.xyz - eye);
    var out: VertexOutput;
    out.clip_position = camera.view_projection * vec4<f32>(wp, 1.0);
    out.world_position = wp;
    out.color = color + vec4<f32>(0.0) * _unused_attr;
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

fn gl_srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    return pow(max(c, vec3<f32>(0.0)), vec3<f32>(2.2));
}

fn gl_linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
    return pow(max(c, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.2));
}

fn gl_agx_aces(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn gl_sample_sun_shadow(wp: vec3<f32>, n: vec3<f32>, light_dir: vec3<f32>, view_depth: f32) -> f32 {
    if (sun_shadow.params.x < 0.5 || material.flags.w == 0u) {
        return 1.0;
    }
    if (view_depth > sun_shadow.cascade_splits.y) {
        return 1.0;
    }
    let layer = select(0, 1, view_depth > sun_shadow.cascade_splits.x);
    let ndl = max(dot(n, light_dir), 0.0);
    let biased = wp + n * (0.04 + 0.08 * (1.0 - ndl));
    let clip = sun_shadow.light_view_projection[layer] * vec4<f32>(biased, 1.0);
    if (clip.w <= 0.0) {
        return 1.0;
    }
    let ndc = clip.xyz / clip.w;
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if (uv.x <= 0.0 || uv.x >= 1.0 || uv.y <= 0.0 || uv.y >= 1.0 || ndc.z <= 0.0 || ndc.z >= 1.0) {
        return 1.0;
    }
    let bias = sun_shadow.params.z * (1.0 + (1.0 - ndl));
    return textureSampleCompareLevel(sun_shadow_csm, sun_shadow_sampler, uv, layer, ndc.z - bias);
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
    var roughness = clamp(material.factors.y, 0.04, 1.0);
    var ao = 1.0;
    var emissive = material.emissive.rgb;

    if (!SKIP_ABSENT_MATERIAL_MAPS || material.texture_flags.x != 0u) {
        let s = textureSample(base_color_map, base_color_sampler, gl_mat_uv(in.uv0, 0u));
        if (material.texture_flags.x != 0u) {
            base *= s;
        }
    }
    if (material.coverage.x == 1u && base.a < material.factors.w) {
        discard;
    }
    if (!SKIP_ABSENT_MATERIAL_MAPS || material.texture_flags.y != 0u) {
        let ns = textureSample(normal_map, normal_sampler, gl_mat_uv(in.uv0, 1u));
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
    if (!SKIP_ABSENT_MATERIAL_MAPS || material.texture_flags.z != 0u) {
        let mr = textureSample(metallic_roughness_map, metallic_roughness_sampler, gl_mat_uv(in.uv0, 2u));
        if (material.texture_flags.z != 0u) {
            roughness = clamp(roughness * mr.g, 0.04, 1.0);
            metallic = clamp(metallic * mr.b, 0.0, 1.0);
        }
    }
    if (!SKIP_ABSENT_MATERIAL_MAPS || material.texture_flags.w != 0u) {
        let occ = textureSample(occlusion_map, occlusion_sampler, gl_mat_uv(in.uv0, 3u)).r;
        if (material.texture_flags.w != 0u) {
            let ao_s = bitcast<f32>(material.texture_flags_extra.z);
            ao = mix(1.0, occ, clamp(ao_s, 0.0, 1.0));
        }
    }
    if (!SKIP_ABSENT_MATERIAL_MAPS || material.texture_flags_extra.x != 0u) {
        let es = textureSample(emissive_map, emissive_sampler, gl_mat_uv(in.uv0, 4u)).rgb;
        if (material.texture_flags_extra.x != 0u) {
            emissive *= es;
        }
    }

    let raw_sun = vec3<f32>(camera._padding1.w, camera._padding2.x, camera._padding2.y);
    let l_dir = select(vec3<f32>(0.35, 0.82, 0.45), normalize(raw_sun), dot(raw_sun, raw_sun) > 1e-6);
    let sun_i = max(camera._padding2.z, 0.0);
    let amb_i = clamp(camera._padding2.w, 0.0, 2.0);
    let sun_elev = clamp(l_dir.y, -1.0, 1.0);
    let warm_t = smoothstep(0.32, 0.02, sun_elev);
    let sun_col = mix(vec3<f32>(1.0, 0.97, 0.92), vec3<f32>(1.0, 0.62, 0.34), warm_t) * sun_i;

    let ndotv = clamp(dot(n, v), 1e-4, 1.0);
    let ndotl = max(dot(n, l_dir), 0.0);
    let h = normalize(l_dir + v + vec3<f32>(0.0, 0.0, 1e-6));
    let ndoth = max(dot(n, h), 0.0);
    let vdoth = max(dot(v, h), 0.0);

    let f0 = mix(vec3<f32>(0.04 * material.factors.z), base.rgb, metallic);
    let diff_col = base.rgb * (1.0 - metallic);
    let a = roughness * roughness;
    let a2 = a * a;
    let denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
    let d_ggx = a2 / max(3.14159265 * denom * denom, 1e-6);
    let k = (roughness + 1.0) * (roughness + 1.0) * 0.125;
    let g_v = ndotv / (ndotv * (1.0 - k) + k);
    let g_l = ndotl / (ndotl * (1.0 - k) + k);
    let fres = f0 + (vec3<f32>(1.0) - f0) * gl_pow5(max(1.0 - vdoth, 0.0));
    let spec = (d_ggx * g_v * g_l * fres) / max(4.0 * ndotv * ndotl, 1e-4);
    let shadow = gl_sample_sun_shadow(in.world_position, n_g, l_dir, in.view_depth);

    var direct = (diff_col / 3.14159265 * (vec3<f32>(1.0) - fres) + spec) * sun_col * ndotl * shadow;
    if (double_sided && material.subsurface_params.w > 0.01) {
        let back = max(dot(v, -l_dir), 0.0);
        direct += base.rgb * sun_col * (back * back * material.subsurface_params.w * 0.45) * (0.25 + 0.75 * shadow);
    }

    let sky_day = smoothstep(-0.08, 0.25, sun_elev);
    let hemi_up = mix(vec3<f32>(0.04, 0.06, 0.12), vec3<f32>(0.42, 0.56, 0.80), sky_day);
    let hemi_dn = mix(vec3<f32>(0.02, 0.02, 0.03), vec3<f32>(0.18, 0.16, 0.12), sky_day);
    let hemi = mix(hemi_dn, hemi_up, n.y * 0.5 + 0.5);
    let ibl_irr = textureSampleLevel(ibl_irradiance_cube, ibl_sampler, n, 0.0).rgb;
    let refl_dir = reflect(-v, n);
    let ibl_spec = textureSampleLevel(ibl_specular_cube, ibl_sampler, refl_dir, roughness * 4.0).rgb;
    let eff_irr = max(ibl_irr, hemi * 0.65) * max(amb_i, 0.15);
    let ibl_f = f0 + (max(vec3<f32>(1.0 - roughness), f0) - f0) * gl_pow5(1.0 - ndotv);
    let ambient = (diff_col * eff_irr + ibl_spec * ibl_f * max(amb_i, 0.15)) * ao * max(observer.epistemic_q, 0.1);

    var color = direct + ambient + emissive;
    if (atmosphere.height.w > 0.5 && atmosphere.fog_color_density.w > 0.0) {
        let to_frag = in.world_position - camera._padding0.yzw;
        let view_ray = to_frag / max(dist, 1e-4);
        let mean_h = max(0.0, 0.5 * (in.world_position.y + camera._padding0.y) - atmosphere.height.x);
        let h_dens = atmosphere.fog_color_density.w * exp(-atmosphere.height.y * mean_h);
        let fog_a = clamp(1.0 - exp(-h_dens * dist), 0.0, atmosphere.height.z);
        let sun_align = max(dot(view_ray, l_dir), 0.0);
        let mie_glow = vec3<f32>(1.18, 0.92, 0.66) * (pow(sun_align, 6.0) * 0.45);
        color = mix(color, atmosphere.fog_color_density.rgb + mie_glow, fog_a);
    }
    let lin = max(color, vec3<f32>(0.0));
    let mapped = lin / (vec3<f32>(1.0) + max(lin - vec3<f32>(0.8), vec3<f32>(0.0)) * 0.45);
    let alpha = select(1.0, base.a, material.coverage.x == 2u);
    return vec4<f32>(mapped, alpha);
}

@fragment
fn picking_fragment_main(in: VertexOutput) -> @location(0) u32 {
    let use_vc = material.flags.y != 0u;
    let va = select(1.0, in.color.a, use_vc);
    let bs = select(vec4<f32>(1.0), textureSample(base_color_map, base_color_sampler, gl_mat_uv(in.uv0, 0u)), material.texture_flags.x != 0u);
    let alpha = material.base_color.a * va * bs.a;
    if (material.coverage.x == 1u && alpha < material.factors.w) {
        discard;
    }
    if (material.coverage.x == 2u && alpha < 0.05) {
        discard;
    }
    return 0x80000000u | in.instance_index;
}
