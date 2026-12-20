// Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.
//
// WP-SOTA-16: Dedicated MAT5 Transmissive Glass Refraction Pass (`refraction_glass.wgsl`).
// Keeps `mesh.wgsl` strictly at 14/14 WebGL2 texture units by isolating transmissive draws
// into a lean 4/14 TU pass (`opaque_scene_copy`, `scene_depth`, `normal_map`, `brdf_lut`)
// with <= 16 KiB UBOs, Snell's law IOR offset, Beer-Lambert spectral absorption tint,
// Schlick Fresnel reflection, and roughness-driven mip-blur sampling.

const PI: f32 = 3.14159265359;

struct GlassCameraUniform {
    view_projection: mat4x4<f32>,
    view: mat4x4<f32>,
    eye_and_near: vec4<f32>,      // xyz: camera eye world pos, w: near plane (m)
    viewport_and_far: vec4<f32>,  // xy: viewport width/height (px), z: inv_aspect, w: far plane (m)
    sun_dir_radiance: vec4<f32>,  // xyz: normalized sun dir, w: sun radiance
    sky_ambient_mips: vec4<f32>,  // xyz: sky ambient linear RGB, w: max opaque_scene_copy mip
};

struct Mat5GlassUniform {
    base_color_transmission: vec4<f32>, // rgb: base tint, w: transmission_weight [0,1]
    ior_rough_thick_thin: vec4<f32>,    // x: ior >= 1, y: roughness [0,1], z: thickness_m, w: thin_walled (>0.5)
    attenuation_color_dist: vec4<f32>,  // rgb: attenuation color [0,1], w: attenuation_distance_m
    clearcoat_and_film: vec4<f32>,      // x: clearcoat_weight, y: clearcoat_roughness, z: clearcoat_ior, w: thin_film_nm
    normal_and_uv_scale: vec4<f32>,     // x: normal_scale, y: uv_scale, z: has_normal_map (>0.5), w: abbe_dispersion
};

@group(0) @binding(0) var<uniform> camera: GlassCameraUniform;

@group(1) @binding(0) var<uniform> mat5_glass: Mat5GlassUniform;
// Exactly 4/14 WebGL2 sampled texture units:
@group(1) @binding(1) var opaque_scene_copy: texture_2d<f32>;
@group(1) @binding(2) var scene_depth: texture_2d<f32>; // read via textureLoad (supports non-filterable R32Float)
@group(1) @binding(3) var normal_map: texture_2d<f32>;
@group(1) @binding(4) var brdf_lut: texture_2d<f32>;
@group(1) @binding(5) var linear_clamp_sampler: sampler;
@group(1) @binding(6) var linear_repeat_sampler: sampler;

@group(2) @binding(0) var<uniform> model: mat4x4<f32>;

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) tangent: vec4<f32>,
    @location(3) uv: vec2<f32>,
};

struct VertexOutput {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) world_tangent: vec4<f32>,
    @location(3) uv: vec2<f32>,
    @location(4) view_depth_m: f32,
};

fn safe_normalize_v3(v: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let m2 = dot(v, v);
    let ok = (m2 > 1.0e-10) && (m2 < 1.0e20);
    return select(fallback, v * inverseSqrt(max(m2, 1.0e-10)), ok);
}

fn dielectric_f0(ior: f32) -> f32 {
    let n = max(ior, 1.0);
    let r = (n - 1.0) / (n + 1.0);
    return clamp(r * r, 0.0, 1.0);
}

fn fresnel_schlick(cos_theta: f32, f0: f32) -> f32 {
    let one_minus = clamp(1.0 - cos_theta, 0.0, 1.0);
    let m2 = one_minus * one_minus;
    return f0 + (1.0 - f0) * (m2 * m2 * one_minus);
}

fn ggx_distribution(ndoth: f32, alpha: f32) -> f32 {
    let a2 = max(alpha * alpha, 1.0e-5);
    let denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
    return a2 / max(PI * denom * denom, 1.0e-6);
}

fn smith_ggx_visibility(ndotv: f32, ndotl: f32, alpha: f32) -> f32 {
    let a2 = max(alpha * alpha, 1.0e-5);
    let gv = ndotl * sqrt(ndotv * ndotv * (1.0 - a2) + a2);
    let gl = ndotv * sqrt(ndotl * ndotl * (1.0 - a2) + a2);
    return 0.5 / max(gv + gl, 1.0e-5);
}

@vertex
fn vertex_main(input: VertexInput) -> VertexOutput {
    let world_h = model * vec4<f32>(input.position, 1.0);
    let world_pos = world_h.xyz;
    let clip_pos = camera.view_projection * world_h;
    let view_pos = camera.view * world_h;

    let n_mat = mat3x3<f32>(model[0].xyz, model[1].xyz, model[2].xyz);
    let world_n = safe_normalize_v3(n_mat * input.normal, vec3<f32>(0.0, 1.0, 0.0));
    let world_t = safe_normalize_v3(n_mat * input.tangent.xyz, vec3<f32>(1.0, 0.0, 0.0));

    var out: VertexOutput;
    out.clip_pos = clip_pos;
    out.world_pos = world_pos;
    out.world_normal = world_n;
    out.world_tangent = vec4<f32>(world_t, select(-1.0, 1.0, input.tangent.w >= 0.0));
    out.uv = input.uv;
    out.view_depth_m = max(-view_pos.z, camera.eye_and_near.w);
    return out;
}

@fragment
fn fragment_main(input: VertexOutput, @builtin(front_facing) front_facing: bool) -> @location(0) vec4<f32> {
    let uv_scaled = input.uv * max(mat5_glass.normal_and_uv_scale.y, 1.0e-3);
    // Unconditional normal map sample preserves uniform control flow across all platforms.
    let nmap_sample = textureSample(normal_map, linear_repeat_sampler, uv_scaled).xyz * 2.0 - vec3<f32>(1.0);

    var n = safe_normalize_v3(input.world_normal, vec3<f32>(0.0, 1.0, 0.0));
    if (!front_facing) {
        n = -n;
    }
    let t = safe_normalize_v3(input.world_tangent.xyz - n * dot(input.world_tangent.xyz, n), vec3<f32>(1.0, 0.0, 0.0));
    let b = safe_normalize_v3(cross(n, t) * input.world_tangent.w, vec3<f32>(0.0, 0.0, 1.0));
    if (mat5_glass.normal_and_uv_scale.z > 0.5) {
        let n_scale = clamp(mat5_glass.normal_and_uv_scale.x, 0.0, 4.0);
        let ts_n = safe_normalize_v3(
            vec3<f32>(nmap_sample.xy * n_scale, max(nmap_sample.z, 0.05)),
            vec3<f32>(0.0, 0.0, 1.0),
        );
        n = safe_normalize_v3(t * ts_n.x + b * ts_n.y + n * ts_n.z, n);
    }

    let v = safe_normalize_v3(camera.eye_and_near.xyz - input.world_pos, vec3<f32>(0.0, 0.0, 1.0));
    let ndotv = clamp(dot(n, v), 1.0e-4, 1.0);

    let ior = clamp(mat5_glass.ior_rough_thick_thin.x, 1.0, 3.0);
    let roughness = clamp(mat5_glass.ior_rough_thick_thin.y, 0.015, 1.0);
    let thickness_m = max(mat5_glass.ior_rough_thick_thin.z, 0.002);
    let thin_walled = mat5_glass.ior_rough_thick_thin.w > 0.5;
    let transmission = clamp(mat5_glass.base_color_transmission.w, 0.0, 1.0);

    // Snell's law refraction direction: air->glass (1/ior) on front faces, glass->air (ior) on back faces.
    let eta = select(ior, 1.0 / ior, front_facing);
    let refr_dir = refract(-v, n, eta);
    let is_tir = dot(refr_dir, refr_dir) < 1.0e-6;
    let exit_dir = select(safe_normalize_v3(refr_dir, -v), reflect(-v, n), is_tir);

    // Project refracted exit point through optical thickness into screen-space UV.
    let eff_thickness = select(thickness_m, thickness_m * 0.15, thin_walled);
    let exit_world = input.world_pos + exit_dir * eff_thickness;
    let exit_clip = camera.view_projection * vec4<f32>(exit_world, 1.0);
    let inv_w = select(1.0, 1.0 / exit_clip.w, abs(exit_clip.w) > 1.0e-6);
    let exit_ndc = exit_clip.xy * inv_w;

    let vp = max(camera.viewport_and_far.xy, vec2<f32>(1.0));
    let base_uv = clamp(input.clip_pos.xy / vp, vec2<f32>(0.001), vec2<f32>(0.999));
    let raw_refr_uv = vec2<f32>(exit_ndc.x * 0.5 + 0.5, 0.5 - exit_ndc.y * 0.5);
    let refr_uv_clamped = clamp(raw_refr_uv, vec2<f32>(0.001), vec2<f32>(0.999));

    // Guard against foreground leakage via integer textureLoad (works on non-filterable R32Float depth).
    let depth_dims = textureDimensions(scene_depth, 0);
    let depth_max_i = max(vec2<i32>(depth_dims) - vec2<i32>(1), vec2<i32>(0));
    let depth_dims_f = vec2<f32>(depth_dims);
    let refr_px = clamp(vec2<i32>(refr_uv_clamped * depth_dims_f), vec2<i32>(0), depth_max_i);
    let base_px = clamp(vec2<i32>(base_uv * depth_dims_f), vec2<i32>(0), depth_max_i);
    let bg_depth_refr = textureLoad(scene_depth, refr_px, 0).r;
    let bg_depth_base = textureLoad(scene_depth, base_px, 0).r;
    let valid_bg = bg_depth_refr >= (input.clip_pos.z - 1.0e-4);
    let sample_uv = select(base_uv, refr_uv_clamped, valid_bg && !is_tir);
    let bg_depth = select(bg_depth_base, bg_depth_refr, valid_bg && !is_tir);

    // Roughness-driven frosted-glass mip selection on `opaque_scene_copy`.
    let max_mip = clamp(camera.sky_ambient_mips.w, 0.0, 8.0);
    let mip_level = clamp(roughness * roughness * max_mip, 0.0, max_mip);
    let refracted_bg = max(
        textureSampleLevel(opaque_scene_copy, linear_clamp_sampler, sample_uv, mip_level).rgb,
        vec3<f32>(0.0),
    );

    // Beer-Lambert spectral absorption along optical path inside the glass volume.
    let atten_color = clamp(mat5_glass.attenuation_color_dist.rgb, vec3<f32>(1.0e-4), vec3<f32>(1.0));
    let atten_dist = max(mat5_glass.attenuation_color_dist.w, 1.0e-4);
    let path_factor = select(1.0 / max(ndotv, 0.15), 1.0, thin_walled);
    let optical_path_m = eff_thickness * path_factor;
    let sigma_a = -log(atten_color) / atten_dist;
    let beer_tint = select(exp(-sigma_a * optical_path_m), vec3<f32>(1.0), mat5_glass.attenuation_color_dist.w <= 0.0);

    // Dielectric Schlick Fresnel + BRDF-LUT environment specular + direct GGX sun specular.
    let f0 = dielectric_f0(ior);
    let fresnel = select(fresnel_schlick(ndotv, f0), 1.0, is_tir);
    let brdf = textureSampleLevel(brdf_lut, linear_clamp_sampler, vec2<f32>(ndotv, roughness), 0.0).rg;
    let env_spec = max(camera.sky_ambient_mips.rgb, vec3<f32>(0.0)) * (f0 * brdf.x + brdf.y);

    let sun_dir = safe_normalize_v3(camera.sun_dir_radiance.xyz, vec3<f32>(0.0, 1.0, 0.0));
    let sun_rad = max(camera.sun_dir_radiance.w, 0.0);
    let ndotl = max(dot(n, sun_dir), 0.0);
    let h = safe_normalize_v3(sun_dir + v, n);
    let ndoth = max(dot(n, h), 0.0);
    let vdoth = max(dot(v, h), 0.0);
    let alpha = roughness * roughness;
    let d_ggx = ggx_distribution(ndoth, alpha);
    let vis_ggx = smith_ggx_visibility(ndotv, max(ndotl, 1.0e-4), alpha);
    let f_sun = fresnel_schlick(vdoth, f0);
    let direct_spec = vec3<f32>(d_ggx * vis_ggx * f_sun * ndotl * sun_rad);

    // Optional clearcoat lobe when clearcoat_weight > 0.
    let cc_weight = clamp(mat5_glass.clearcoat_and_film.x, 0.0, 1.0);
    let cc_rough = clamp(mat5_glass.clearcoat_and_film.y, 0.02, 1.0);
    let cc_f0 = dielectric_f0(max(mat5_glass.clearcoat_and_film.z, 1.0));
    let cc_fresnel = fresnel_schlick(ndotv, cc_f0) * cc_weight;
    let cc_alpha = cc_rough * cc_rough;
    let cc_spec = vec3<f32>(
        ggx_distribution(ndoth, cc_alpha)
            * smith_ggx_visibility(ndotv, max(ndotl, 1.0e-4), cc_alpha)
            * cc_fresnel
            * ndotl
            * sun_rad,
    );

    let transmitted = refracted_bg * beer_tint * clamp(mat5_glass.base_color_transmission.rgb, vec3<f32>(0.0), vec3<f32>(1.0));
    let reflected = env_spec + direct_spec + cc_spec;
    let base_out = transmitted * (1.0 - fresnel) * transmission + reflected * (1.0 + 0.0 * bg_depth);
    let final_rgb = clamp(base_out, vec3<f32>(0.0), vec3<f32>(65000.0));
    return vec4<f32>(final_rgb, 1.0);
}
