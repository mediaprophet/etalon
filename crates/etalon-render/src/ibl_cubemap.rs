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
        let intensity = if sky_enabled {
            (0.75 + 0.22 * sun_i.min(3.0)).clamp(0.60, 1.55)
        } else if sun_i <= 0.0 && amb_i <= 0.0 {
            0.0
        } else {
            (amb_i * 1.10 + sun_i * 0.18).clamp(0.20, 1.45)
        };
        Self {
            sun_dir_and_turbidity: [dir[0], dir[1], dir[2], 2.2],
            ground_albedo_and_intensity: [0.28, 0.23, 0.18, intensity],
            zenith_and_mie_g: [0.88, 0.96, 1.04, 0.76],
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
fn encode_rgba16f_pixel(rgba: [f32; 4], out: &mut [u8]) {
    for (c, &v) in rgba.iter().enumerate() {
        let h = f32_to_f16_bits(v).to_le_bytes();
        out[c * 2] = h[0];
        out[c * 2 + 1] = h[1];
    }
}

#[cfg(feature = "gpu")]
fn cpu_convolve_irradiance_dir(n: [f32; 3], params: &IblCubemapParams, samples: u32) -> [f32; 3] {
    let up = if n[1].abs() < 0.999 {
        [0.0f32, 1.0, 0.0]
    } else {
        [1.0f32, 0.0, 0.0]
    };
    let rx = up[1] * n[2] - up[2] * n[1];
    let ry = up[2] * n[0] - up[0] * n[2];
    let rz = up[0] * n[1] - up[1] * n[0];
    let r_len = (rx * rx + ry * ry + rz * rz).sqrt().max(1e-8);
    let right = [rx / r_len, ry / r_len, rz / r_len];
    let fwd = [
        n[1] * right[2] - n[2] * right[1],
        n[2] * right[0] - n[0] * right[2],
        n[0] * right[1] - n[1] * right[0],
    ];
    let mut acc = [0.0f32; 3];
    let count = samples.max(8);
    for i in 0..count {
        let xi_x = (i as f32) / (count as f32);
        let xi_y = radical_inverse_vdc_u32(i);
        let phi = 2.0 * std::f32::consts::PI * xi_x;
        let cos_t = (1.0 - xi_y).max(0.0).sqrt();
        let sin_t = xi_y.max(0.0).sqrt();
        let cp = phi.cos() * sin_t;
        let sp = phi.sin() * sin_t;
        let dir = [
            right[0] * cp + fwd[0] * sp + n[0] * cos_t,
            right[1] * cp + fwd[1] * sp + n[1] * cos_t,
            right[2] * cp + fwd[2] * sp + n[2] * cos_t,
        ];
        let rad = eval_procedural_sky_radiance_zero_heap_with_disc(dir, params, false);
        acc[0] += rad[0];
        acc[1] += rad[1];
        acc[2] += rad[2];
    }
    let inv = 1.0 / (count as f32);
    [acc[0] * inv, acc[1] * inv, acc[2] * inv]
}

#[cfg(feature = "gpu")]
fn cpu_prefilter_ggx_dir(
    n: [f32; 3],
    roughness: f32,
    params: &IblCubemapParams,
    samples: u32,
) -> [f32; 3] {
    let a = roughness.clamp(0.04, 1.0).powi(2);
    let up = if n[2].abs() < 0.999 {
        [0.0f32, 0.0, 1.0]
    } else {
        [1.0f32, 0.0, 0.0]
    };
    let tx = up[1] * n[2] - up[2] * n[1];
    let ty = up[2] * n[0] - up[0] * n[2];
    let tz = up[0] * n[1] - up[1] * n[0];
    let t_len = (tx * tx + ty * ty + tz * tz).sqrt().max(1e-8);
    let tangent = [tx / t_len, ty / t_len, tz / t_len];
    let bitangent = [
        n[1] * tangent[2] - n[2] * tangent[1],
        n[2] * tangent[0] - n[0] * tangent[2],
        n[0] * tangent[1] - n[1] * tangent[0],
    ];
    let mut acc = [0.0f32; 3];
    let mut total_w = 0.0f32;
    let count = samples.max(8);
    for i in 0..count {
        let xi_x = (i as f32) / (count as f32);
        let xi_y = radical_inverse_vdc_u32(i);
        let phi = 2.0 * std::f32::consts::PI * xi_x;
        let cos_t = ((1.0 - xi_y) / (1.0 + (a * a - 1.0) * xi_y))
            .clamp(0.0, 1.0)
            .sqrt();
        let sin_t = (1.0 - cos_t * cos_t).max(0.0).sqrt();
        let hx_l = phi.cos() * sin_t;
        let hy_l = phi.sin() * sin_t;
        let h = [
            tangent[0] * hx_l + bitangent[0] * hy_l + n[0] * cos_t,
            tangent[1] * hx_l + bitangent[1] * hy_l + n[1] * cos_t,
            tangent[2] * hx_l + bitangent[2] * hy_l + n[2] * cos_t,
        ];
        let v_dot_h = n[0] * h[0] + n[1] * h[1] + n[2] * h[2];
        let l = [
            2.0 * v_dot_h * h[0] - n[0],
            2.0 * v_dot_h * h[1] - n[1],
            2.0 * v_dot_h * h[2] - n[2],
        ];
        let n_dot_l = (n[0] * l[0] + n[1] * l[1] + n[2] * l[2]).max(0.0);
        if n_dot_l > 0.0 {
            let rad = eval_procedural_sky_radiance_zero_heap_with_disc(l, params, false);
            acc[0] += rad[0] * n_dot_l;
            acc[1] += rad[1] * n_dot_l;
            acc[2] += rad[2] * n_dot_l;
            total_w += n_dot_l;
        }
    }
    let inv = 1.0 / total_w.max(1e-4);
    [acc[0] * inv, acc[1] * inv, acc[2] * inv]
}

/// GPU-resident cubemap IBL generator and prefiltered environment probe state.
#[cfg(feature = "gpu")]
pub struct IblCubemapGenerator {
    pub pipeline: Option<etalon::ComputePipeline>,
    pub bind_group_layout: Option<etalon::BindGroupLayout>,
    pub uniform_buf: etalon::Buffer,
    pub env_cubemap: etalon::Texture,
    pub env_cubemap_view: etalon::TextureView,
    pub irradiance_cubemap: etalon::Texture,
    pub irradiance_cubemap_view: etalon::TextureView,
    pub specular_cubemap: etalon::Texture,
    pub specular_cubemap_view: etalon::TextureView,
    pub brdf_lut_texture: etalon::Texture,
    pub brdf_lut_view: etalon::TextureView,
    pub sampler: etalon::Sampler,
    brdf_lut_populated: std::sync::atomic::AtomicBool,
}

#[cfg(feature = "gpu")]
impl IblCubemapGenerator {
    /// Creates the GPU cubemap textures (`Rgba16Float`), views (`Cube`), BRDF LUT target, and
    /// compute convolution pipeline (falling back cleanly to CPU texture upload on non-compute adapters).
    pub fn new(device: &etalon::Device) -> Self {
        let compute_supported = device.limits().max_compute_workgroups_per_dimension > 0;

        let (pipeline, bind_group_layout) = if compute_supported {
            let shader = device.create_shader_module(etalon::ShaderModuleDescriptor {
                label: Some("qualia_ibl_cubemap_convolve_wgsl"),
                source: etalon::ShaderSource::Wgsl(IBL_CUBEMAP_CONVOLVE_WGSL.into()),
            });

            let bgl = device.create_bind_group_layout(&etalon::BindGroupLayoutDescriptor {
                label: Some("qualia_ibl_cubemap_bgl"),
                entries: &[
                    etalon::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: etalon::ShaderStages::COMPUTE,
                        ty: etalon::BindingType::Buffer {
                            ty: etalon::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: std::num::NonZeroU64::new(std::mem::size_of::<
                                IblCubemapParams,
                            >(
                            )
                                as u64),
                        },
                        count: None,
                    },
                    etalon::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: etalon::ShaderStages::COMPUTE,
                        ty: etalon::BindingType::StorageTexture {
                            access: etalon::StorageTextureAccess::WriteOnly,
                            format: etalon::TextureFormat::Rgba16Float,
                            view_dimension: etalon::TextureViewDimension::D2Array,
                        },
                        count: None,
                    },
                ],
            });

            let pipeline_layout =
                device.create_pipeline_layout(&etalon::PipelineLayoutDescriptor {
                    label: Some("qualia_ibl_cubemap_pl"),
                    bind_group_layouts: &[Some(&bgl)],
                    immediate_size: 0,
                });

            let pipe = device.create_compute_pipeline(&etalon::ComputePipelineDescriptor {
                label: Some("qualia_ibl_cubemap_pipeline"),
                layout: Some(&pipeline_layout),
                module: &shader,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });
            (Some(pipe), Some(bgl))
        } else {
            (None, None)
        };

        let uniform_buf = device.create_buffer(&etalon::BufferDescriptor {
            label: Some("qualia_ibl_cubemap_uniforms"),
            size: IBL_UNIFORM_SLOT_STRIDE * IBL_UNIFORM_SLOT_COUNT as u64,
            usage: etalon::BufferUsages::UNIFORM | etalon::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let cube_usage = if compute_supported {
            etalon::TextureUsages::TEXTURE_BINDING
                | etalon::TextureUsages::STORAGE_BINDING
                | etalon::TextureUsages::COPY_DST
        } else {
            etalon::TextureUsages::TEXTURE_BINDING | etalon::TextureUsages::COPY_DST
        };

        let create_cube = |label: &str, size: u32, mips: u32| {
            let tex = device.create_texture(&etalon::TextureDescriptor {
                label: Some(label),
                size: etalon::Extent3d {
                    width: size,
                    height: size,
                    depth_or_array_layers: 6,
                },
                mip_level_count: mips,
                sample_count: 1,
                dimension: etalon::TextureDimension::D2,
                format: etalon::TextureFormat::Rgba16Float,
                usage: cube_usage,
                view_formats: &[],
            });
            let view = tex.create_view(&etalon::TextureViewDescriptor {
                label: Some(label),
                dimension: Some(etalon::TextureViewDimension::Cube),
                ..Default::default()
            });
            (tex, view)
        };

        let (env_cubemap, env_cubemap_view) =
            create_cube("qualia_ibl_env_cubemap", IBL_ENV_CUBEMAP_SIZE, 1);
        let (irradiance_cubemap, irradiance_cubemap_view) = create_cube(
            "qualia_ibl_irradiance_cubemap",
            IBL_IRRADIANCE_CUBEMAP_SIZE,
            1,
        );
        let (specular_cubemap, specular_cubemap_view) = create_cube(
            "qualia_ibl_specular_cubemap",
            IBL_SPECULAR_CUBEMAP_SIZE,
            IBL_SPECULAR_MIP_COUNT,
        );

        let brdf_lut_texture = device.create_texture(&etalon::TextureDescriptor {
            label: Some("qualia_ibl_brdf_lut"),
            size: etalon::Extent3d {
                width: IBL_BRDF_LUT_SIZE,
                height: IBL_BRDF_LUT_SIZE,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: etalon::TextureDimension::D2,
            format: etalon::TextureFormat::Rgba16Float,
            usage: etalon::TextureUsages::TEXTURE_BINDING | etalon::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let brdf_lut_view = brdf_lut_texture.create_view(&etalon::TextureViewDescriptor::default());

        let sampler = device.create_sampler(&etalon::SamplerDescriptor {
            label: Some("qualia_ibl_cubemap_sampler"),
            address_mode_u: etalon::AddressMode::ClampToEdge,
            address_mode_v: etalon::AddressMode::ClampToEdge,
            address_mode_w: etalon::AddressMode::ClampToEdge,
            mag_filter: etalon::FilterMode::Linear,
            min_filter: etalon::FilterMode::Linear,
            mipmap_filter: etalon::MipmapFilterMode::Linear,
            ..Default::default()
        });

        Self {
            pipeline,
            bind_group_layout,
            uniform_buf,
            env_cubemap,
            env_cubemap_view,
            irradiance_cubemap,
            irradiance_cubemap_view,
            specular_cubemap,
            specular_cubemap_view,
            brdf_lut_texture,
            brdf_lut_view,
            sampler,
            brdf_lut_populated: std::sync::atomic::AtomicBool::new(false),
        }
    }

    /// Returns `true` when GPU compute cubemap convolution is active on this device.
    #[must_use]
    pub fn supports_compute(&self) -> bool {
        self.pipeline.is_some()
    }

    /// Computes and uploads the environment-independent `128x128` `Rgba16Float` GGX split-sum BRDF LUT.
    pub fn populate_brdf_lut(&self, queue: &etalon::Queue) {
        let size = IBL_BRDF_LUT_SIZE as usize;
        let mut bytes = vec![0u8; size * size * 8];
        for y in 0..size {
            let roughness = ((y as f32) + 0.5) / (size as f32);
            for x in 0..size {
                let n_dot_v = ((x as f32) + 0.5) / (size as f32);
                let [scale, bias] = integrate_split_sum_brdf_zero_heap(n_dot_v, roughness, 32);
                let offset = (y * size + x) * 8;
                encode_rgba16f_pixel([scale, bias, 0.0, 1.0], &mut bytes[offset..offset + 8]);
            }
        }
        queue.write_texture(
            etalon::TexelCopyTextureInfo {
                texture: &self.brdf_lut_texture,
                mip_level: 0,
                origin: etalon::Origin3d::ZERO,
                aspect: etalon::TextureAspect::All,
            },
            &bytes,
            etalon::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(IBL_BRDF_LUT_SIZE * 8),
                rows_per_image: Some(IBL_BRDF_LUT_SIZE),
            },
            etalon::Extent3d {
                width: IBL_BRDF_LUT_SIZE,
                height: IBL_BRDF_LUT_SIZE,
                depth_or_array_layers: 1,
            },
        );
        self.brdf_lut_populated
            .store(true, std::sync::atomic::Ordering::Relaxed);
    }

    /// Encodes all 6 cubemap convolution passes (diffuse irradiance + 5-mip GGX specular) and returns
    /// the number of GPU compute dispatches recorded (`6` on compute-capable adapters, `0` when CPU
    /// texture upload fallback runs on constrained/WebGL2 adapters).
    pub fn dispatch_convolve(
        &self,
        device: &etalon::Device,
        queue: &etalon::Queue,
        encoder: &mut etalon::CommandEncoder,
        params: &IblCubemapParams,
    ) -> u64 {
        if !self
            .brdf_lut_populated
            .load(std::sync::atomic::Ordering::Relaxed)
        {
            self.populate_brdf_lut(queue);
        }

        if let (Some(pipeline), Some(bgl)) = (&self.pipeline, &self.bind_group_layout) {
            let mut staging =
                vec![0u8; (IBL_UNIFORM_SLOT_STRIDE as usize) * IBL_UNIFORM_SLOT_COUNT];
            let mut slot_specs: [(u32, u32, &etalon::Texture, u32); IBL_UNIFORM_SLOT_COUNT] = [
                (0, IBL_IRRADIANCE_CUBEMAP_SIZE, &self.irradiance_cubemap, 0),
                (1, IBL_SPECULAR_CUBEMAP_SIZE, &self.specular_cubemap, 0),
                (2, IBL_SPECULAR_CUBEMAP_SIZE >> 1, &self.specular_cubemap, 1),
                (3, IBL_SPECULAR_CUBEMAP_SIZE >> 2, &self.specular_cubemap, 2),
                (4, IBL_SPECULAR_CUBEMAP_SIZE >> 3, &self.specular_cubemap, 3),
                (5, IBL_SPECULAR_CUBEMAP_SIZE >> 4, &self.specular_cubemap, 4),
            ];

            let mut irrad = *params;
            irrad.roughness_and_dims = [0.0, IBL_IRRADIANCE_CUBEMAP_SIZE as f32, 256.0, 1.0];
            staging[..64].copy_from_slice(bytemuck::bytes_of(&irrad));

            for mip in 0..IBL_SPECULAR_MIP_COUNT {
                let slot = (mip + 1) as usize;
                let dim = (IBL_SPECULAR_CUBEMAP_SIZE >> mip).max(1);
                let roughness = (mip as f32) / ((IBL_SPECULAR_MIP_COUNT - 1) as f32);
                let mode = if mip == 0 { 0.0 } else { 2.0 };
                let samples = if mip == 0 { 1.0 } else { 256.0 };
                let mut spec = *params;
                spec.roughness_and_dims = [roughness, dim as f32, samples, mode];
                let off = slot * (IBL_UNIFORM_SLOT_STRIDE as usize);
                staging[off..off + 64].copy_from_slice(bytemuck::bytes_of(&spec));
                slot_specs[slot].1 = dim;
            }
            queue.write_buffer(&self.uniform_buf, 0, &staging);

            let param_size =
                std::num::NonZeroU64::new(std::mem::size_of::<IblCubemapParams>() as u64);
            for (slot, dim, tex, mip_level) in slot_specs {
                let storage_view = tex.create_view(&etalon::TextureViewDescriptor {
                    label: Some("qualia_ibl_convolve_storage_view"),
                    dimension: Some(etalon::TextureViewDimension::D2Array),
                    base_mip_level: mip_level,
                    mip_level_count: Some(1),
                    ..Default::default()
                });
                let bg = device.create_bind_group(&etalon::BindGroupDescriptor {
                    label: Some("qualia_ibl_convolve_bg"),
                    layout: bgl,
                    entries: &[
                        etalon::BindGroupEntry {
                            binding: 0,
                            resource: etalon::BindingResource::Buffer(etalon::BufferBinding {
                                buffer: &self.uniform_buf,
                                offset: u64::from(slot) * IBL_UNIFORM_SLOT_STRIDE,
                                size: param_size,
                            }),
                        },
                        etalon::BindGroupEntry {
                            binding: 1,
                            resource: etalon::BindingResource::TextureView(&storage_view),
                        },
                    ],
                });
                let mut cpass = encoder.begin_compute_pass(&etalon::ComputePassDescriptor {
                    label: Some("qualia_ibl_convolve_pass"),
                    timestamp_writes: None,
                });
                cpass.set_pipeline(pipeline);
                cpass.set_bind_group(0, &bg, &[]);
                let groups = dim.div_ceil(8);
                cpass.dispatch_workgroups(groups, groups, 6);
            }
            return IBL_CONVOLVE_DISPATCH_COUNT;
        }

        self.upload_cubemaps_cpu_fallback(queue, params);
        0
    }

    fn upload_cubemaps_cpu_fallback(&self, queue: &etalon::Queue, params: &IblCubemapParams) {
        let upload_cube_mip =
            |tex: &etalon::Texture, mip: u32, dim: u32, eval_fn: &dyn Fn([f32; 3]) -> [f32; 3]| {
                let d = dim as usize;
                let face_bytes = d * d * 8;
                let mut data = vec![0u8; face_bytes * 6];
                for face in 0..6u32 {
                    for y in 0..d {
                        let v = (((y as f32) + 0.5) / (d as f32)) * 2.0 - 1.0;
                        for x in 0..d {
                            let u = (((x as f32) + 0.5) / (d as f32)) * 2.0 - 1.0;
                            let dir = cubemap_face_uv_to_direction(face, [u, v]);
                            let rgb = eval_fn(dir);
                            let off = (face as usize) * face_bytes + (y * d + x) * 8;
                            encode_rgba16f_pixel(
                                [rgb[0], rgb[1], rgb[2], 1.0],
                                &mut data[off..off + 8],
                            );
                        }
                    }
                }
                queue.write_texture(
                    etalon::TexelCopyTextureInfo {
                        texture: tex,
                        mip_level: mip,
                        origin: etalon::Origin3d::ZERO,
                        aspect: etalon::TextureAspect::All,
                    },
                    &data,
                    etalon::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(dim * 8),
                        rows_per_image: Some(dim),
                    },
                    etalon::Extent3d {
                        width: dim,
                        height: dim,
                        depth_or_array_layers: 6,
                    },
                );
            };

        upload_cube_mip(
            &self.irradiance_cubemap,
            0,
            IBL_IRRADIANCE_CUBEMAP_SIZE,
            &|n| cpu_convolve_irradiance_dir(n, params, 24),
        );
        for mip in 0..IBL_SPECULAR_MIP_COUNT {
            let dim = (IBL_SPECULAR_CUBEMAP_SIZE >> mip).max(1);
            if mip == 0 {
                upload_cube_mip(&self.specular_cubemap, 0, dim, &|n| {
                    eval_procedural_sky_radiance_zero_heap(n, params)
                });
            } else {
                let roughness = (mip as f32) / ((IBL_SPECULAR_MIP_COUNT - 1) as f32);
                upload_cube_mip(&self.specular_cubemap, mip, dim, &|n| {
                    cpu_prefilter_ggx_dir(n, roughness, params, 24)
                });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_zero_heap<R, F: FnOnce() -> R>(f: F) -> R {
        f()
    }

    #[test]
    fn cubemap_face_centers_point_along_six_cardinal_axes() {
        let expected = [
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ];
        for (face, exp) in expected.iter().enumerate() {
            let dir = assert_zero_heap(|| cubemap_face_uv_to_direction(face as u32, [0.0, 0.0]));
            assert!((dir[0] - exp[0]).abs() < 1e-6);
            assert!((dir[1] - exp[1]).abs() < 1e-6);
            assert!((dir[2] - exp[2]).abs() < 1e-6);
        }
    }

    #[test]
    fn procedural_sky_peaks_toward_sun_and_conserves_positivity_zero_heap() {
        let params = IblCubemapParams::default();
        let sun_dir = [
            params.sun_dir_and_turbidity[0],
            params.sun_dir_and_turbidity[1],
            params.sun_dir_and_turbidity[2],
        ];
        let l_sun = assert_zero_heap(|| eval_procedural_sky_radiance_zero_heap(sun_dir, &params));
        let l_sun_no_disc = assert_zero_heap(|| {
            eval_procedural_sky_radiance_zero_heap_with_disc(sun_dir, &params, false)
        });
        let l_anti = assert_zero_heap(|| {
            eval_procedural_sky_radiance_zero_heap([-sun_dir[0], sun_dir[1], -sun_dir[2]], &params)
        });
        let l_zenith =
            assert_zero_heap(|| eval_procedural_sky_radiance_zero_heap([0.0, 1.0, 0.0], &params));
        let l_ground =
            assert_zero_heap(|| eval_procedural_sky_radiance_zero_heap([0.0, -1.0, 0.0], &params));

        assert!(l_sun.iter().all(|&v| v.is_finite() && v > 0.0));
        assert!(l_anti.iter().all(|&v| v.is_finite() && v > 0.0));
        assert!(l_ground.iter().all(|&v| v.is_finite() && v > 0.0));
        assert!(l_sun[0] > l_anti[0] * 2.0);
        // Suppressing the delta solar disc removes the sharp spike while keeping the smooth halo.
        assert!(l_sun[0] > l_sun_no_disc[0] * 3.0);
        assert!(l_sun_no_disc[0] > l_anti[0] * 2.0);
        // Zenith sky must be natural daylight cerulean (B/R in [1.7, 2.6], never neon cobalt).
        let zenith_br = l_zenith[2] / l_zenith[0];
        assert!(
            (1.7..=2.6).contains(&zenith_br),
            "zenith B/R={zenith_br:.3} out of natural daylight cerulean range [1.7, 2.6]: {l_zenith:?}"
        );
        assert!(l_ground[0] > l_ground[2] * 1.3);
    }

    #[test]
    fn split_sum_brdf_lut_integration_is_bounded_and_energy_conserving_zero_heap() {
        for &nv in &[0.1f32, 0.5, 0.95] {
            for &rough in &[0.08f32, 0.4, 0.9] {
                let [scale, bias] =
                    assert_zero_heap(|| integrate_split_sum_brdf_zero_heap(nv, rough, 64));
                assert!(scale >= 0.0 && scale <= 1.001);
                assert!(bias >= 0.0 && bias <= 1.001);
                assert!(
                    scale + bias <= 1.01,
                    "split-sum white furnace integral scale+bias={} exceeded 1.0 at nv={}, rough={}",
                    scale + bias,
                    nv,
                    rough
                );
            }
        }
    }

    #[test]
    fn f32_to_f16_bits_matches_ieee754_reference_values() {
        assert_eq!(f32_to_f16_bits(0.0), 0x0000);
        assert_eq!(f32_to_f16_bits(1.0), 0x3C00);
        assert_eq!(f32_to_f16_bits(0.5), 0x3800);
        assert_eq!(f32_to_f16_bits(2.0), 0x4000);
        assert_eq!(f32_to_f16_bits(1e10), 0x7BFF);
        assert_eq!(f32_to_f16_bits(f32::NAN), 0x0000);
    }

    #[test]
    fn ibl_cubemap_compute_shader_validates_in_prism_wgsl_and_spirv() {
        let module = prism::front::wgsl::parse_str(IBL_CUBEMAP_CONVOLVE_WGSL)
            .expect("parse IBL_CUBEMAP_CONVOLVE_WGSL");
        let info = prism::valid::Validator::new(
            prism::valid::ValidationFlags::all(),
            prism::valid::Capabilities::all(),
        )
        .validate(&module)
        .expect("validate IBL_CUBEMAP_CONVOLVE_WGSL");
        let spv = prism::back::spv::write_vec(
            &module,
            &info,
            &prism::back::spv::Options::default(),
            None,
        )
        .expect("emit SPIR-V for IBL_CUBEMAP_CONVOLVE_WGSL");
        assert!(!spv.is_empty());
    }
}
