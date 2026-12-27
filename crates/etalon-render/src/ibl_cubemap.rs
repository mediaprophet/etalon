//! Procedural Sky Cubemap Generation, Cosine-Weighted Diffuse Irradiance Convolution,
//! 5-Mip GGX Importance-Sampled Specular Prefiltering & 2D Split-Sum BRDF LUT (`IblCubemapGenerator`).
//!
//! Replaces flat SH-only ambient approximations with physically grounded cubemap Image-Based
//! Lighting (IBL) synchronized with the active atmospheric sun elevation, turbidity, and ground bounce.

use bytemuck::{Pod, Zeroable};

pub const IBL_ENV_CUBEMAP_SIZE: u32 = 128;
pub const IBL_IRRADIANCE_CUBEMAP_SIZE: u32 = 32;
pub const IBL_SPECULAR_CUBEMAP_SIZE: u32 = 128;
pub const IBL_SPECULAR_MIP_COUNT: u32 = 5;
pub const IBL_BRDF_LUT_SIZE: u32 = 128;
pub const IBL_CONVOLVE_DISPATCH_COUNT: u64 = 1 + IBL_SPECULAR_MIP_COUNT as u64;

#[cfg(feature = "gpu")]
const IBL_UNIFORM_SLOT_STRIDE: u64 = 256;
#[cfg(feature = "gpu")]
const IBL_UNIFORM_SLOT_COUNT: usize = 6;

/// WGSL compute shader for 6-face procedural sky cubemap generation, diffuse irradiance
/// convolution, and 5-mip GGX importance-sampled specular prefiltering.
pub const IBL_CUBEMAP_CONVOLVE_WGSL: &str = r#"
struct IblCubemapUniforms {
    sun_dir_and_turbidity: vec4<f32>,      // xyz = normalized sun direction, w = turbidity
    ground_albedo_and_intensity: vec4<f32>,// xyz = ground bounce RGB, w = radiance intensity
    zenith_and_mie_g: vec4<f32>,           // xyz = zenith Rayleigh RGB, w = Mie anisotropy g
    roughness_and_dims: vec4<f32>,         // x = roughness (for specular mip), y = face_size, z = sample_count, w = mode
};

@group(0) @binding(0) var<uniform> u_ibl: IblCubemapUniforms;
@group(0) @binding(1) var out_cubemap: texture_storage_2d_array<rgba16float, write>;

const PI: f32 = 3.141592653589793;

fn cubemap_face_uv_to_dir(face: u32, uv: vec2<f32>) -> vec3<f32> {
    // uv in [-1, 1]^2
    let u = uv.x;
    let v = uv.y;
    var d = vec3<f32>(0.0, 0.0, 1.0);
    switch face {
        case 0u: { d = vec3<f32>( 1.0,   -v,   -u); } // +X
        case 1u: { d = vec3<f32>(-1.0,   -v,    u); } // -X
        case 2u: { d = vec3<f32>(   u,  1.0,    v); } // +Y
        case 3u: { d = vec3<f32>(   u, -1.0,   -v); } // -Y
        case 4u: { d = vec3<f32>(   u,   -v,  1.0); } // +Z
        default: { d = vec3<f32>(  -u,   -v, -1.0); } // -Z
    }
    return normalize(d);
}

fn eval_procedural_sky(dir: vec3<f32>, include_solar_disc: bool) -> vec3<f32> {
    let sun_dir = normalize(u_ibl.sun_dir_and_turbidity.xyz);
    let turbidity = clamp(u_ibl.sun_dir_and_turbidity.w, 1.0, 12.0);
    let intensity = max(u_ibl.ground_albedo_and_intensity.w, 0.0);
    let cos_theta = clamp(dir.y, -1.0, 1.0);
    let cos_gamma = clamp(dot(dir, sun_dir), -1.0, 1.0);

    if (cos_theta < 0.0) {
        let sun_elev = clamp(sun_dir.y, 0.08, 1.0);
        let horizon_blend = 1.0 + cos_theta;
        let bounce = u_ibl.ground_albedo_and_intensity.xyz
            * (0.35 + 0.65 * sun_elev)
            * (0.45 + 0.55 * horizon_blend);
        return bounce * intensity;
    }

    // Single-weighted physical Rayleigh + Henyey-Greenstein Mie daylight atmosphere.
    let zenith_deg = acos(cos_theta) * 180.0 / PI;
    let optical_mass = min(1.0 / (cos_theta + 0.15 * pow(max(93.885 - zenith_deg, 1.0), -1.253)), 12.0);
    let rayleigh_phase = 0.75 * (1.0 + cos_gamma * cos_gamma);
    let g = clamp(u_ibl.zenith_and_mie_g.w, 0.0, 0.96);
    let g2 = g * g;
    let mie_phase = (1.0 - g2) / (4.0 * PI * pow(max(1.0 + g2 - 2.0 * g * cos_gamma, 1e-4), 1.5));

    let beta_r = vec3<f32>(0.095, 0.165, 0.285);
    let beta_m = vec3<f32>(0.038 * turbidity);
    let extinction = exp(-(beta_r + beta_m) * optical_mass);
    let horizon_haze = pow(1.0 - cos_theta, 3.0) * vec3<f32>(0.24, 0.22, 0.18)
        * (0.45 + 0.55 * pow(max(cos_gamma, 0.0), 3.0));
    let inscatter = (u_ibl.zenith_and_mie_g.xyz * rayleigh_phase + vec3<f32>(1.0, 0.95, 0.88) * mie_phase * 0.14 * turbidity)
        * (1.0 - extinction)
        + horizon_haze;
    let solar_halo = pow(max(cos_gamma, 0.0), 48.0) * vec3<f32>(1.35, 1.22, 1.02) * extinction;
    let solar_disc = select(
        vec3<f32>(0.0),
        smoothstep(0.994, 0.9994, cos_gamma) * vec3<f32>(16.0, 14.5, 12.0) * extinction,
        include_solar_disc
    );
    return (inscatter + solar_halo + solar_disc) * intensity;
}

fn radical_inverse_vdc(bits_in: u32) -> f32 {
    var bits = bits_in;
    bits = (bits << 16u) | (bits >> 16u);
    bits = ((bits & 0x55555555u) << 1u) | ((bits & 0xAAAAAAAAu) >> 1u);
    bits = ((bits & 0x33333333u) << 2u) | ((bits & 0xCCCCCCCCu) >> 2u);
    bits = ((bits & 0x0F0F0F0Fu) << 4u) | ((bits & 0xF0F0F0F0u) >> 4u);
    bits = ((bits & 0x00FF00FFu) << 8u) | ((bits & 0xFF00FF00u) >> 8u);
    return f32(bits) * 2.3283064365386963e-10;
}

fn hammersley(i: u32, n: u32) -> vec2<f32> {
    return vec2<f32>(f32(i) / f32(max(n, 1u)), radical_inverse_vdc(i));
}

fn importance_sample_ggx(xi: vec2<f32>, n: vec3<f32>, roughness: f32) -> vec3<f32> {
    let a = roughness * roughness;
    let phi = 2.0 * PI * xi.x;
    let cos_theta = sqrt((1.0 - xi.y) / (1.0 + (a * a - 1.0) * xi.y));
    let sin_theta = sqrt(max(1.0 - cos_theta * cos_theta, 0.0));
    let h_local = vec3<f32>(cos(phi) * sin_theta, sin(phi) * sin_theta, cos_theta);
    let up = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(n.z) < 0.999);
    let tangent = normalize(cross(up, n));
    let bitangent = cross(n, tangent);
    return normalize(tangent * h_local.x + bitangent * h_local.y + n * h_local.z);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dim = u32(max(u_ibl.roughness_and_dims.y, 1.0));
    if (gid.x >= dim || gid.y >= dim || gid.z >= 6u) {
        return;
    }
    let uv = (vec2<f32>(f32(gid.x) + 0.5, f32(gid.y) + 0.5) / f32(dim)) * 2.0 - 1.0;
    let n = cubemap_face_uv_to_dir(gid.z, uv);
    let mode = u32(u_ibl.roughness_and_dims.w);

    if (mode == 0u) {
        // Mode 0: Direct procedural sky cubemap generation (mirror specular mip 0 retains solar disc)
        let sky = eval_procedural_sky(n, true);
        textureStore(out_cubemap, vec2<i32>(i32(gid.x), i32(gid.y)), i32(gid.z), vec4<f32>(sky, 1.0));
        return;
    }

    if (mode == 1u) {
        // Mode 1: Cosine-weighted diffuse irradiance convolution (suppress delta solar disc)
        let up = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(n.y) < 0.999);
        let right = normalize(cross(up, n));
        let fwd = cross(n, right);
        let sample_count = max(u32(u_ibl.roughness_and_dims.z), 128u);
        var irradiance = vec3<f32>(0.0);
        for (var i: u32 = 0u; i < sample_count; i = i + 1u) {
            let xi = hammersley(i, sample_count);
            let phi = 2.0 * PI * xi.x;
            let cos_theta = sqrt(1.0 - xi.y);
            let sin_theta = sqrt(xi.y);
            let dir = normalize(
                right * (cos(phi) * sin_theta) +
                fwd * (sin(phi) * sin_theta) +
                n * cos_theta
            );
            irradiance += eval_procedural_sky(dir, false);
        }
        irradiance = irradiance / f32(sample_count);
        textureStore(out_cubemap, vec2<i32>(i32(gid.x), i32(gid.y)), i32(gid.z), vec4<f32>(irradiance, 1.0));
        return;
    }

    // Mode 2: GGX importance-sampled specular prefilter convolution (mips 1..4 suppress delta disc)
    let r = n;
    let v = r;
    let roughness = clamp(u_ibl.roughness_and_dims.x, 0.04, 1.0);
    let sample_count = max(u32(u_ibl.roughness_and_dims.z), 128u);
    var prefiltered = vec3<f32>(0.0);
    var total_weight: f32 = 0.0;
    for (var i: u32 = 0u; i < sample_count; i = i + 1u) {
        let xi = hammersley(i, sample_count);
        let h = importance_sample_ggx(xi, n, roughness);
        let l = normalize(2.0 * dot(v, h) * h - v);
        let n_dot_l = max(dot(n, l), 0.0);
        if (n_dot_l > 0.0) {
            prefiltered += eval_procedural_sky(l, false) * n_dot_l;
            total_weight += n_dot_l;
        }
    }
    prefiltered = prefiltered / max(total_weight, 1e-4);
    textureStore(out_cubemap, vec2<i32>(i32(gid.x), i32(gid.y)), i32(gid.z), vec4<f32>(prefiltered, 1.0));
}
"#;

/// Uniform parameters for [`IblCubemapGenerator`] (64 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct IblCubemapParams {
    /// `xyz` = normalized sun direction, `w` = atmospheric turbidity (`1.0..12.0`).
    pub sun_dir_and_turbidity: [f32; 4],
    /// `xyz` = ground bounce albedo RGB, `w` = radiance intensity multiplier.
    pub ground_albedo_and_intensity: [f32; 4],
    /// `xyz` = daylight scatter gain RGB (neutral solar spectrum; Rayleigh `beta_r` provides blue shift), `w` = Mie anisotropy $g \in [0, 0.96]$.
    pub zenith_and_mie_g: [f32; 4],
    /// `x` = roughness, `y` = face dimension, `z` = sample count, `w` = mode (`0` = env, `1` = irradiance, `2` = GGX specular).
    pub roughness_and_dims: [f32; 4],
}

const _: [(); 64] = [(); std::mem::size_of::<IblCubemapParams>()];

impl Default for IblCubemapParams {
    fn default() -> Self {
        Self {
            sun_dir_and_turbidity: [0.35, 0.82, 0.45, 2.2],
            ground_albedo_and_intensity: [0.28, 0.23, 0.18, 1.0],
            zenith_and_mie_g: [0.88, 0.96, 1.04, 0.76],
            roughness_and_dims: [0.0, IBL_ENV_CUBEMAP_SIZE as f32, 256.0, 0.0],
        }
    }
}

impl IblCubemapParams {
    /// Builds deterministic procedural sky cubemap parameters from active scene lighting.
    #[must_use]
    pub fn from_scene_lighting(
        sun_dir: [f32; 3],
        sun_intensity: f32,
        ambient_intensity: f32,
        sky_enabled: bool,
    ) -> Self {
        let len =
            (sun_dir[0] * sun_dir[0] + sun_dir[1] * sun_dir[1] + sun_dir[2] * sun_dir[2]).sqrt();
        let dir = if len > 1e-6 && len.is_finite() {
            [sun_dir[0] / len, sun_dir[1] / len, sun_dir[2] / len]
        } else {
            [0.35, 0.82, 0.45]
        };
        let sun_i = sun_intensity.max(0.0);
        let amb_i = ambient_intensity.max(0.0);
        let elev = dir[1].clamp(-1.0, 1.0);
        let day_t = ((elev + 0.10) / 0.35).clamp(0.0, 1.0);
        let day_smooth = day_t * day_t * (3.0 - 2.0 * day_t);
        let sunset_t = (1.0 - (elev.max(0.0) / 0.28).clamp(0.0, 1.0)) * day_smooth;
        let intensity = if sky_enabled {
            let day_i = (0.75 + 0.22 * sun_i.min(3.0)).clamp(0.55, 1.55);
            let night_i = (0.04 + 0.18 * amb_i.min(1.5)).clamp(0.03, 0.28);
            night_i + (day_i - night_i) * day_smooth
        } else if sun_i <= 0.0 && amb_i <= 0.0 {
            0.0
        } else {
            (amb_i * 1.10 + sun_i * 0.18).clamp(0.04, 1.45)
        };
        let (zenith_rgb, ground_rgb, turbidity) = if sky_enabled {
            (
                [
                    (0.06 + 0.82 * day_smooth + 0.18 * sunset_t).clamp(0.04, 1.25),
                    (0.09 + 0.87 * day_smooth - 0.12 * sunset_t).clamp(0.06, 1.15),
                    (0.18 + 0.86 * day_smooth - 0.38 * sunset_t).clamp(0.10, 1.12),
                ],
                [
                    0.05 + 0.23 * day_smooth + 0.06 * sunset_t,
                    0.05 + 0.18 * day_smooth,
                    0.06 + 0.12 * day_smooth,
                ],
                2.2 + 1.8 * sunset_t,
            )
        } else {
            ([0.88, 0.96, 1.04], [0.28, 0.23, 0.18], 2.2)
        };
        Self {
            sun_dir_and_turbidity: [dir[0], dir[1], dir[2], turbidity],
            ground_albedo_and_intensity: [ground_rgb[0], ground_rgb[1], ground_rgb[2], intensity],
            zenith_and_mie_g: [zenith_rgb[0], zenith_rgb[1], zenith_rgb[2], 0.76],
            roughness_and_dims: [0.0, IBL_SPECULAR_CUBEMAP_SIZE as f32, 256.0, 0.0],
        }
    }
}

/// Maps a cubemap face index (`0..=5` for `+X, -X, +Y, -Y, +Z, -Z`) and normalized face coordinates
/// `uv` in `[-1.0, 1.0]^2` to a unit world-space direction vector.
///
/// Purely stack-resident (`HotZeroHeap`).
#[inline]
pub fn cubemap_face_uv_to_direction(face: u32, uv: [f32; 2]) -> [f32; 3] {
    let u = uv[0];
    let v = uv[1];
    let raw = match face {
        0 => [1.0, -v, -u],
        1 => [-1.0, -v, u],
        2 => [u, 1.0, v],
        3 => [u, -1.0, -v],
        4 => [u, -v, 1.0],
        _ => [-u, -v, -1.0],
    };
    let len = (raw[0] * raw[0] + raw[1] * raw[1] + raw[2] * raw[2])
        .sqrt()
        .max(1e-8);
    [raw[0] / len, raw[1] / len, raw[2] / len]
}

/// Evaluates the procedural Rayleigh + Henyey-Greenstein Mie sky radiance in direction `dir`
/// on the CPU with zero heap allocations (`HotZeroHeap`).
#[inline]
pub fn eval_procedural_sky_radiance_zero_heap(
    dir: [f32; 3],
    params: &IblCubemapParams,
) -> [f32; 3] {
    eval_procedural_sky_radiance_zero_heap_with_disc(dir, params, true)
}

/// Evaluates the procedural sky radiance on CPU with explicit control over the delta solar disc.
#[inline]
pub fn eval_procedural_sky_radiance_zero_heap_with_disc(
    dir: [f32; 3],
    params: &IblCubemapParams,
    include_solar_disc: bool,
) -> [f32; 3] {
    let s = params.sun_dir_and_turbidity;
    let s_len = (s[0] * s[0] + s[1] * s[1] + s[2] * s[2]).sqrt().max(1e-8);
    let sun_dir = [s[0] / s_len, s[1] / s_len, s[2] / s_len];
    let turbidity = s[3].clamp(1.0, 12.0);
    let intensity = params.ground_albedo_and_intensity[3].max(0.0);

    let d_len = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2])
        .sqrt()
        .max(1e-8);
    let d = [dir[0] / d_len, dir[1] / d_len, dir[2] / d_len];
    let cos_theta = d[1].clamp(-1.0, 1.0);
    let cos_gamma = (d[0] * sun_dir[0] + d[1] * sun_dir[1] + d[2] * sun_dir[2]).clamp(-1.0, 1.0);

    if cos_theta < 0.0 {
        let sun_elev = sun_dir[1].clamp(0.08, 1.0);
        let horizon_blend = 1.0 + cos_theta;
        let factor = (0.35 + 0.65 * sun_elev) * (0.45 + 0.55 * horizon_blend) * intensity;
        return [
            params.ground_albedo_and_intensity[0] * factor,
            params.ground_albedo_and_intensity[1] * factor,
            params.ground_albedo_and_intensity[2] * factor,
        ];
    }

    let pi = std::f32::consts::PI;
    let zenith_deg = cos_theta.acos() * 180.0 / pi;
    let optical_mass =
        (1.0 / (cos_theta + 0.15 * (93.885 - zenith_deg).max(1.0).powf(-1.253))).min(12.0);
    let rayleigh_phase = 0.75 * (1.0 + cos_gamma * cos_gamma);
    let g = params.zenith_and_mie_g[3].clamp(0.0, 0.96);
    let g2 = g * g;
    let mie_phase = (1.0 - g2) / (4.0 * pi * (1.0 + g2 - 2.0 * g * cos_gamma).max(1e-4).powf(1.5));

    let beta_r = [0.095f32, 0.165, 0.285];
    let beta_m = 0.038 * turbidity;
    let ext = [
        (-(beta_r[0] + beta_m) * optical_mass).exp(),
        (-(beta_r[1] + beta_m) * optical_mass).exp(),
        (-(beta_r[2] + beta_m) * optical_mass).exp(),
    ];

    let t = ((cos_gamma - 0.994) / (0.9994 - 0.994)).clamp(0.0, 1.0);
    let solar_smooth = if include_solar_disc {
        t * t * (3.0 - 2.0 * t)
    } else {
        0.0
    };
    let halo_pow = cos_gamma.max(0.0).powf(48.0);
    let horizon_w = (1.0 - cos_theta).powi(3) * (0.45 + 0.55 * cos_gamma.max(0.0).powi(3));

    let mut out = [0.0f32; 3];
    let mie_tint = [1.0f32, 0.95, 0.88];
    let horizon_tint = [0.24f32, 0.22, 0.18];
    let solar_tint = [16.0f32, 14.5, 12.0];
    let halo_tint = [1.35f32, 1.22, 1.02];
    for c in 0..3 {
        let inscatter = (params.zenith_and_mie_g[c] * rayleigh_phase
            + mie_tint[c] * mie_phase * 0.14 * turbidity)
            * (1.0 - ext[c])
            + horizon_w * horizon_tint[c];
        let solar = (solar_smooth * solar_tint[c] + halo_pow * halo_tint[c]) * ext[c];
        out[c] = (inscatter + solar) * intensity;
    }
    out
}

#[inline]
fn radical_inverse_vdc_u32(mut bits: u32) -> f32 {
    bits = (bits << 16) | (bits >> 16);
    bits = ((bits & 0x5555_5555) << 1) | ((bits & 0xAAAA_AAAA) >> 1);
    bits = ((bits & 0x3333_3333) << 2) | ((bits & 0xCCCC_CCCC) >> 2);
    bits = ((bits & 0x0F0F_0F0F) << 4) | ((bits & 0xF0F0_F0F0) >> 4);
    bits = ((bits & 0x00FF_00FF) << 8) | ((bits & 0xFF00_FF00) >> 8);
    (bits as f32) * 2.328_306_4e-10
}

/// Evaluates the split-sum BRDF integration $(s, b)$ at `(n_dot_v, roughness)` using Hammersley
/// GGX importance sampling with zero heap allocations (`HotZeroHeap`).
#[inline]
pub fn integrate_split_sum_brdf_zero_heap(
    n_dot_v: f32,
    roughness: f32,
    sample_count: u32,
) -> [f32; 2] {
    let nv = n_dot_v.clamp(1e-4, 1.0);
    let r = roughness.clamp(0.04, 1.0);
    let a = r * r;
    let k = (a * 0.5).max(1e-4);

    let vx = (1.0 - nv * nv).max(0.0).sqrt();
    let vz = nv;
    let count = sample_count.max(8);

    let mut scale_acc = 0.0f32;
    let mut bias_acc = 0.0f32;

    for i in 0..count {
        let xi_x = (i as f32) / (count as f32);
        let xi_y = radical_inverse_vdc_u32(i);
        let phi = 2.0 * std::f32::consts::PI * xi_x;
        let cos_theta = ((1.0 - xi_y) / (1.0 + (a * a - 1.0) * xi_y))
            .clamp(0.0, 1.0)
            .sqrt();
        let sin_theta = (1.0 - cos_theta * cos_theta).max(0.0).sqrt();

        let hx = phi.cos() * sin_theta;
        let hy = phi.sin() * sin_theta;
        let hz = cos_theta;

        let v_dot_h = (vx * hx + vz * hz).max(0.0);
        let lx = 2.0 * v_dot_h * hx - vx;
        let ly = 2.0 * v_dot_h * hy;
        let lz = 2.0 * v_dot_h * hz - vz;
        let _ = (lx, ly);

        let n_dot_l = lz.max(0.0);
        let n_dot_h = hz.max(1e-4);

        if n_dot_l > 0.0 {
            let g_v = nv / (nv * (1.0 - k) + k);
            let g_l = n_dot_l / (n_dot_l * (1.0 - k) + k);
            let g = g_v * g_l;
            let g_vis = (g * v_dot_h) / (n_dot_h * nv);
            let fc = (1.0 - v_dot_h).clamp(0.0, 1.0).powi(5);
            scale_acc += (1.0 - fc) * g_vis;
            bias_acc += fc * g_vis;
        }
    }

    [scale_acc / (count as f32), bias_acc / (count as f32)]
}

/// Converts a finite `f32` into IEEE-754 binary16 bits (clamping overflow to max finite f16).
#[inline]
pub fn f32_to_f16_bits(value: f32) -> u16 {
    if !value.is_finite() {
        return 0;
    }
    let clamped = value.clamp(-65_504.0, 65_504.0);
    let bits = clamped.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
    let mantissa = bits & 0x007F_FFFF;

    if exp <= 0 {
        if exp < -10 {
            return sign;
        }
        let m = (mantissa | 0x0080_0000) >> (1 - exp);
        return sign | ((m + 0x1000) >> 13) as u16;
    }
    if exp >= 31 {
        return sign | 0x7BFF;
    }
    let rounded = mantissa + 0x1000;
    if rounded & 0x0080_0000 != 0 {
        if exp + 1 >= 31 {
            return sign | 0x7BFF;
        }
        return sign | (((exp + 1) as u16) << 10);
    }
    sign | ((exp as u16) << 10) | ((rounded >> 13) as u16)
}

#[cfg(feature = "gpu")]
#[path = "ibl_cubemap_gpu.rs"]
mod ibl_cubemap_gpu;
#[cfg(feature = "gpu")]
pub use ibl_cubemap_gpu::IblCubemapGenerator;

#[cfg(test)]
#[path = "ibl_cubemap_tests.rs"]
mod ibl_cubemap_tests;
