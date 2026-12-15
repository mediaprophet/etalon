//! Etalon WESL SOTA Extension B: GPU-driven Meshlet Cluster-DAG indirect culling,
//! 64-bit Visibility Buffer, hybrid `.10d` v2 / 3DGS splat-raymarch, and exact
//! analytical reverse-mode adjoint differentiable Cook-Torrance BRDF.
//!
//! Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.

#[cfg(feature = "prism-validate")]
use core::mem::{align_of, offset_of, size_of};
use std::collections::BTreeMap;

use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};

#[cfg(feature = "prism-validate")]
use crate::layout_verifier::{
    verify_wgsl_struct_layout, LayoutMismatchError, VerifiedStructLayout,
};
use crate::wesl_linker::{LinkedWeslShader, WeslError, WeslModuleRegistry};
use crate::wesl_stdlib::register_etalon_stdlib;

/// Canonical WESL module path for [`WESL_SOTA_VISBUFFER_AUTODIFF_SRC`].
pub const WESL_SOTA_VISBUFFER_AUTODIFF_MODULE: &str = "etalon::sota::visbuffer_autodiff";

/// Raw WESL source for `etalon::sota::visbuffer_autodiff`.
pub const WESL_SOTA_VISBUFFER_AUTODIFF_SRC: &str = include_str!("visbuffer_autodiff.wesl");

const ETALON_PI_F32: f32 = 3.14159265359;
const ETALON_INV_PI_F32: f32 = 0.31830988618;
const ETALON_PI_F64: f64 = 3.14159265359;
const ETALON_INV_PI_F64: f64 = 0.31830988618;

/// 64-byte (`4 x vec4`) 16-byte-aligned Rust POD mirror of `MeshletClusterDesc`.
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct MeshletClusterDesc {
    /// `[center_x, center_y, center_z, bounding_radius]`
    pub bounds_center_radius: [f32; 4],
    /// `[cone_axis_x, cone_axis_y, cone_axis_z, cone_cutoff]`
    pub cone_axis_cutoff: [f32; 4],
    /// `[err_child, err_parent, min_depth, hzb_occluder_depth]`
    pub lod_errors_depth: [f32; 4],
    /// `[meshlet_id, vertex_count, first_vertex, material_and_flags]`
    pub meshlet_meta: [u32; 4],
}

const _: () = assert!(core::mem::size_of::<MeshletClusterDesc>() == 64);
const _: () = assert!(core::mem::align_of::<MeshletClusterDesc>() == 16);

/// 16-byte Rust POD mirror of `IndirectDrawCmd` (`DrawIndirectArgs` ABI).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Pod, Zeroable, Serialize, Deserialize)]
pub struct IndirectDrawCmd {
    pub vertex_count: u32,
    pub instance_count: u32,
    pub first_vertex: u32,
    pub first_instance: u32,
}

const _: () = assert!(core::mem::size_of::<IndirectDrawCmd>() == 16);
const _: () = assert!(core::mem::align_of::<IndirectDrawCmd>() == 4);

/// 8-byte Rust POD mirror of `VisBufferPixel64` (`vec2<u32>` = `(meshlet_id, tri_id)`).
#[repr(C, align(8))]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Pod, Zeroable, Serialize, Deserialize)]
pub struct VisBufferPixel64 {
    pub packed: [u32; 2],
}

const _: () = assert!(core::mem::size_of::<VisBufferPixel64>() == 8);
const _: () = assert!(core::mem::align_of::<VisBufferPixel64>() == 8);

/// 64-byte (`4 x vec4<f32>`) 16-byte-aligned Rust POD mirror of `AdjointBrdfParamGrad`.
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct AdjointBrdfParamGrad {
    /// `[dL/dalbedo.r, dL/dalbedo.g, dL/dalbedo.b, loss]`
    pub grad_albedo_loss: [f32; 4],
    /// `[dL/droughness, dL/dmetallic, dL/dao, n_dot_l]`
    pub grad_rough_metal_ao_ndl: [f32; 4],
    /// `[pred.r, pred.g, pred.b, pred_luma]`
    pub pred_rgb_luma: [f32; 4],
    /// `[pred.r - target.r, pred.g - target.g, pred.b - target.b, param_grad_l2_norm]`
    pub residual_rgb_grad_norm: [f32; 4],
}

const _: () = assert!(core::mem::size_of::<AdjointBrdfParamGrad>() == 64);
const _: () = assert!(core::mem::align_of::<AdjointBrdfParamGrad>() == 16);

/// 160-byte (`10 x vec4`) 16-byte-aligned Rust POD mirror of `VisBufferCullUniforms`.
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct VisBufferCullUniforms {
    pub frustum_planes: [[f32; 4]; 6],
    pub cam_pos_focal_px: [f32; 4],
    pub viewport_err_thresh: [f32; 4],
    pub counts_flags: [u32; 4],
    pub light_dir_intensity: [f32; 4],
}

const _: () = assert!(core::mem::size_of::<VisBufferCullUniforms>() == 160);
const _: () = assert!(core::mem::align_of::<VisBufferCullUniforms>() == 16);

/// 80-byte (`5 x vec4<f32>`) 16-byte-aligned Rust POD mirror of `AdjointBrdfSample`.
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct AdjointBrdfSample {
    /// `[nx, ny, nz, roughness]`
    pub normal_roughness: [f32; 4],
    /// `[vx, vy, vz, metallic]`
    pub view_metallic: [f32; 4],
    /// `[lx, ly, lz, ao]`
    pub light_ao: [f32; 4],
    /// `[albedo_r, albedo_g, albedo_b, sample_weight]`
    pub albedo_weight: [f32; 4],
    /// `[target_r, target_g, target_b, light_radiance]`
    pub target_rgb_radiance: [f32; 4],
}

const _: () = assert!(core::mem::size_of::<AdjointBrdfSample>() == 80);
const _: () = assert!(core::mem::align_of::<AdjointBrdfSample>() == 16);

impl VisBufferPixel64 {
    #[inline]
    pub const fn pack(meshlet_id: u32, tri_id: u32) -> Self {
        Self {
            packed: [meshlet_id, tri_id],
        }
    }

    #[inline]
    pub const fn meshlet_id(self) -> u32 {
        self.packed[0]
    }

    #[inline]
    pub const fn tri_id(self) -> u32 {
        self.packed[1]
    }
}

/// Register `etalon::sota::visbuffer_autodiff` alongside `etalon::std` and link it into WGSL.
pub fn link_visbuffer_autodiff(
    flags: &BTreeMap<String, bool>,
) -> Result<LinkedWeslShader, WeslError> {
    let mut registry = WeslModuleRegistry::new();
    register_etalon_stdlib(&mut registry)?;
    registry.register_or_replace(
        WESL_SOTA_VISBUFFER_AUTODIFF_MODULE,
        WESL_SOTA_VISBUFFER_AUTODIFF_SRC,
    )?;
    registry.link(WESL_SOTA_VISBUFFER_AUTODIFF_MODULE, flags)
}

#[inline]
fn dot3_f32(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn safe_normalize3_f32(v: [f32; 3], fallback: [f32; 3]) -> [f32; 3] {
    let m2 = dot3_f32(v, v);
    if m2 > 1.0e-10 && m2 < 1.0e20 {
        let inv = 1.0 / m2.max(1.0e-10).sqrt();
        [v[0] * inv, v[1] * inv, v[2] * inv]
    } else {
        fallback
    }
}

#[inline]
fn dot3_f64(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn safe_normalize3_f64(v: [f64; 3], fallback: [f64; 3]) -> [f64; 3] {
    let m2 = dot3_f64(v, v);
    if m2 > 1.0e-10 && m2 < 1.0e20 {
        let inv = 1.0 / m2.max(1.0e-10).sqrt();
        [v[0] * inv, v[1] * inv, v[2] * inv]
    } else {
        fallback
    }
}

/// CPU verification oracle matching `etalon::sota::visbuffer_autodiff::adjoint_reverse_autodiff_brdf_core`
/// and `@compute fn cs_adjoint_reverse_autodiff_brdf`.
pub fn evaluate_adjoint_brdf_cpu(s: &AdjointBrdfSample) -> AdjointBrdfParamGrad {
    let n = safe_normalize3_f32(
        [
            s.normal_roughness[0],
            s.normal_roughness[1],
            s.normal_roughness[2],
        ],
        [0.0, 1.0, 0.0],
    );
    let v = safe_normalize3_f32(
        [s.view_metallic[0], s.view_metallic[1], s.view_metallic[2]],
        [0.0, 0.0, 1.0],
    );
    let l = safe_normalize3_f32(
        [s.light_ao[0], s.light_ao[1], s.light_ao[2]],
        [0.0, 1.0, 0.0],
    );
    let h = safe_normalize3_f32([v[0] + l[0], v[1] + l[1], v[2] + l[2]], n);

    let roughness = s.normal_roughness[3];
    let metallic = s.view_metallic[3];
    let ao = s.light_ao[3];
    let albedo = [s.albedo_weight[0], s.albedo_weight[1], s.albedo_weight[2]];
    let sample_weight = s.albedo_weight[3];
    let target_rgb = [
        s.target_rgb_radiance[0],
        s.target_rgb_radiance[1],
        s.target_rgb_radiance[2],
    ];
    let light_radiance = s.target_rgb_radiance[3];

    let n_dot_v = dot3_f32(n, v).max(1.0e-4);
    let n_dot_l = dot3_f32(n, l).max(0.0);
    let n_dot_l_safe = n_dot_l.max(1.0e-4);
    let n_dot_h = dot3_f32(n, h).clamp(0.0, 1.0);
    let l_dot_h = dot3_f32(l, h).clamp(0.0, 1.0);

    let r_clamped = roughness.clamp(0.045, 1.0);
    let dr_drough = if roughness > 0.045 && roughness < 1.0 {
        1.0
    } else {
        0.0
    };
    let alpha = r_clamped * r_clamped;
    let a2_raw = alpha * alpha;
    let a2 = a2_raw.max(1.0e-4);
    let da2_dalpha = if a2_raw > 1.0e-4 { 2.0 * alpha } else { 0.0 };

    let metal_clamped = metallic.clamp(0.0, 1.0);
    let dmetal_dinput = if metallic > 0.0 && metallic < 1.0 {
        1.0
    } else {
        0.0
    };

    let m = (1.0 - l_dot_h).clamp(0.0, 1.0);
    let m2 = m * m;
    let m5 = m2 * m2 * m;
    let one_minus_m5 = 1.0 - m5;
    let f0 = [
        0.04 + (albedo[0] - 0.04) * metal_clamped,
        0.04 + (albedo[1] - 0.04) * metal_clamped,
        0.04 + (albedo[2] - 0.04) * metal_clamped,
    ];
    let f = [
        f0[0] + (1.0 - f0[0]) * m5,
        f0[1] + (1.0 - f0[1]) * m5,
        f0[2] + (1.0 - f0[2]) * m5,
    ];

    let nh2 = n_dot_h * n_dot_h;
    let f_ggx = nh2.mul_add(a2 - 1.0, 1.0);
    let denom_d_raw = ETALON_PI_F32 * f_ggx * f_ggx;
    let denom_d = denom_d_raw.max(1.0e-7);
    let d = a2 / denom_d;

    let one_minus_nv2 = 1.0 - n_dot_v * n_dot_v;
    let one_minus_nl2 = 1.0 - n_dot_l_safe * n_dot_l_safe;
    let rad_v = (n_dot_v * (1.0 - a2)).mul_add(n_dot_v, a2);
    let rad_l = (n_dot_l_safe * (1.0 - a2)).mul_add(n_dot_l_safe, a2);
    let sqrt_v = rad_v.max(1.0e-12).sqrt();
    let sqrt_l = rad_l.max(1.0e-12).sqrt();
    let denom_vis_raw = n_dot_l_safe * sqrt_v + n_dot_v * sqrt_l;
    let denom_vis = denom_vis_raw.max(1.0e-5);
    let vis = 0.5 / denom_vis;

    let ec_raw = 1.0 - 0.28 * alpha;
    let ec_denom = ec_raw.max(0.35);
    let ec_factor = (1.0 / ec_denom) - 1.0;
    let energy_comp = [
        1.0 + f0[0] * ec_factor,
        1.0 + f0[1] * ec_factor,
        1.0 + f0[2] * ec_factor,
    ];

    let dv = d * vis;
    let spec_base = [
        f[0] * energy_comp[0],
        f[1] * energy_comp[1],
        f[2] * energy_comp[2],
    ];
    let specular = [spec_base[0] * dv, spec_base[1] * dv, spec_base[2] * dv];
    let one_minus_metal = 1.0 - metal_clamped;
    let ao_factor = 0.65 + 0.35 * ao;
    let diff_scale = ETALON_INV_PI_F32 * ao_factor;
    let kd = [
        (1.0 - f[0]) * one_minus_metal,
        (1.0 - f[1]) * one_minus_metal,
        (1.0 - f[2]) * one_minus_metal,
    ];
    let diffuse = [
        kd[0] * albedo[0] * diff_scale,
        kd[1] * albedo[1] * diff_scale,
        kd[2] * albedo[2] * diff_scale,
    ];

    let nl_rad = n_dot_l * light_radiance;
    let pred_rgb = [
        (diffuse[0] + specular[0]) * nl_rad,
        (diffuse[1] + specular[1]) * nl_rad,
        (diffuse[2] + specular[2]) * nl_rad,
    ];

    let err_rgb = [
        pred_rgb[0] - target_rgb[0],
        pred_rgb[1] - target_rgb[1],
        pred_rgb[2] - target_rgb[2],
    ];
    let loss = 0.5 * sample_weight * dot3_f32(err_rgb, err_rgb);

    // Reverse-mode adjoint backpropagation
    let bar_brdf = [
        err_rgb[0] * sample_weight * nl_rad,
        err_rgb[1] * sample_weight * nl_rad,
        err_rgb[2] * sample_weight * nl_rad,
    ];

    let bar_albedo_diff = [
        bar_brdf[0] * kd[0] * diff_scale,
        bar_brdf[1] * kd[1] * diff_scale,
        bar_brdf[2] * kd[2] * diff_scale,
    ];
    let bar_one_minus_metal = dot3_f32(
        bar_brdf,
        [
            (1.0 - f[0]) * albedo[0],
            (1.0 - f[1]) * albedo[1],
            (1.0 - f[2]) * albedo[2],
        ],
    ) * diff_scale;
    let bar_f_diff = [
        -bar_brdf[0] * one_minus_metal * albedo[0] * diff_scale,
        -bar_brdf[1] * one_minus_metal * albedo[1] * diff_scale,
        -bar_brdf[2] * one_minus_metal * albedo[2] * diff_scale,
    ];
    let grad_ao = dot3_f32(
        bar_brdf,
        [kd[0] * albedo[0], kd[1] * albedo[1], kd[2] * albedo[2]],
    ) * (ETALON_INV_PI_F32 * 0.35);

    let bar_dv = dot3_f32(bar_brdf, spec_base);
    let bar_f_spec = [
        bar_brdf[0] * dv * energy_comp[0],
        bar_brdf[1] * dv * energy_comp[1],
        bar_brdf[2] * dv * energy_comp[2],
    ];
    let bar_energy_comp = [
        bar_brdf[0] * dv * f[0],
        bar_brdf[1] * dv * f[1],
        bar_brdf[2] * dv * f[2],
    ];

    let bar_f0_ec = [
        bar_energy_comp[0] * ec_factor,
        bar_energy_comp[1] * ec_factor,
        bar_energy_comp[2] * ec_factor,
    ];
    let bar_ec_factor = dot3_f32(bar_energy_comp, f0);
    let dec_dalpha = if ec_raw > 0.35 {
        0.28 / (ec_denom * ec_denom)
    } else {
        0.0
    };
    let bar_alpha_ec = bar_ec_factor * dec_dalpha;

    let bar_f = [
        bar_f_diff[0] + bar_f_spec[0],
        bar_f_diff[1] + bar_f_spec[1],
        bar_f_diff[2] + bar_f_spec[2],
    ];
    let bar_f0 = [
        bar_f[0] * one_minus_m5 + bar_f0_ec[0],
        bar_f[1] * one_minus_m5 + bar_f0_ec[1],
        bar_f[2] * one_minus_m5 + bar_f0_ec[2],
    ];
    let grad_albedo = [
        bar_albedo_diff[0] + bar_f0[0] * metal_clamped,
        bar_albedo_diff[1] + bar_f0[1] * metal_clamped,
        bar_albedo_diff[2] + bar_f0[2] * metal_clamped,
    ];
    let bar_metal_f0 = dot3_f32(
        bar_f0,
        [albedo[0] - 0.04, albedo[1] - 0.04, albedo[2] - 0.04],
    );
    let grad_metallic = (bar_metal_f0 - bar_one_minus_metal) * dmetal_dinput;

    let bar_d = bar_dv * vis;
    let bar_vis = bar_dv * d;

    let dd_da2_unclamped = (1.0 - (2.0 * a2 * nh2) / f_ggx) / denom_d;
    let dd_da2 = if denom_d_raw > 1.0e-7 {
        dd_da2_unclamped
    } else {
        1.0 / denom_d
    };

    let dsqrt_v_da2 = if rad_v > 1.0e-12 {
        0.5 * one_minus_nv2 / sqrt_v
    } else {
        0.0
    };
    let dsqrt_l_da2 = if rad_l > 1.0e-12 {
        0.5 * one_minus_nl2 / sqrt_l
    } else {
        0.0
    };
    let ddenom_vis_da2 = n_dot_l_safe * dsqrt_v_da2 + n_dot_v * dsqrt_l_da2;
    let dvis_da2 = if denom_vis_raw > 1.0e-5 {
        -0.5 * ddenom_vis_da2 / (denom_vis * denom_vis)
    } else {
        0.0
    };

    let bar_a2 = bar_d * dd_da2 + bar_vis * dvis_da2;
    let bar_alpha = bar_a2 * da2_dalpha + bar_alpha_ec;
    let grad_roughness = bar_alpha * (2.0 * r_clamped) * dr_drough;

    let pred_luma = 0.2126 * pred_rgb[0] + 0.7152 * pred_rgb[1] + 0.0722 * pred_rgb[2];
    let albedo_norm = dot3_f32(grad_albedo, grad_albedo).sqrt();
    let grad_norm = (albedo_norm * albedo_norm
        + grad_roughness * grad_roughness
        + grad_metallic * grad_metallic)
        .sqrt();

    AdjointBrdfParamGrad {
        grad_albedo_loss: [grad_albedo[0], grad_albedo[1], grad_albedo[2], loss],
        grad_rough_metal_ao_ndl: [grad_roughness, grad_metallic, grad_ao, n_dot_l],
        pred_rgb_luma: [pred_rgb[0], pred_rgb[1], pred_rgb[2], pred_luma],
        residual_rgb_grad_norm: [err_rgb[0], err_rgb[1], err_rgb[2], grad_norm],
    }
}

/// Evaluates `evaluate_adjoint_brdf_cpu` across a slice of samples.
pub fn evaluate_adjoint_brdf_batch_cpu(samples: &[AdjointBrdfSample]) -> Vec<AdjointBrdfParamGrad> {
    samples.iter().map(evaluate_adjoint_brdf_cpu).collect()
}

/// High-precision `f64` forward Cook-Torrance GGX + Lambert loss evaluation for finite-difference verification.
pub fn evaluate_cook_torrance_loss_f64(
    n_in: [f64; 3],
    v_in: [f64; 3],
    l_in: [f64; 3],
    albedo: [f64; 3],
    roughness: f64,
    metallic: f64,
    ao: f64,
    sample_weight: f64,
    target_rgb: [f64; 3],
    light_radiance: f64,
) -> f64 {
    let n = safe_normalize3_f64(n_in, [0.0, 1.0, 0.0]);
    let v = safe_normalize3_f64(v_in, [0.0, 0.0, 1.0]);
    let l = safe_normalize3_f64(l_in, [0.0, 1.0, 0.0]);
    let h = safe_normalize3_f64([v[0] + l[0], v[1] + l[1], v[2] + l[2]], n);

    let n_dot_v = dot3_f64(n, v).max(1.0e-4);
    let n_dot_l = dot3_f64(n, l).max(0.0);
    let n_dot_l_safe = n_dot_l.max(1.0e-4);
    let n_dot_h = dot3_f64(n, h).clamp(0.0, 1.0);
    let l_dot_h = dot3_f64(l, h).clamp(0.0, 1.0);

    let r_clamped = roughness.clamp(0.045, 1.0);
    let alpha = r_clamped * r_clamped;
    let a2 = (alpha * alpha).max(1.0e-4);
    let metal_clamped = metallic.clamp(0.0, 1.0);

    let m = (1.0 - l_dot_h).clamp(0.0, 1.0);
    let m5 = m * m * m * m * m;
    let f0 = [
        0.04 + (albedo[0] - 0.04) * metal_clamped,
        0.04 + (albedo[1] - 0.04) * metal_clamped,
        0.04 + (albedo[2] - 0.04) * metal_clamped,
    ];
    let f = [
        f0[0] + (1.0 - f0[0]) * m5,
        f0[1] + (1.0 - f0[1]) * m5,
        f0[2] + (1.0 - f0[2]) * m5,
    ];

    let nh2 = n_dot_h * n_dot_h;
    let f_ggx = nh2 * (a2 - 1.0) + 1.0;
    let denom_d = (ETALON_PI_F64 * f_ggx * f_ggx).max(1.0e-7);
    let d = a2 / denom_d;

    let rad_v = n_dot_v * n_dot_v * (1.0 - a2) + a2;
    let rad_l = n_dot_l_safe * n_dot_l_safe * (1.0 - a2) + a2;
    let denom_vis = (n_dot_l_safe * rad_v.max(1.0e-12).sqrt()
        + n_dot_v * rad_l.max(1.0e-12).sqrt())
    .max(1.0e-5);
    let vis = 0.5 / denom_vis;

    let ec_denom = (1.0 - 0.28 * alpha).max(0.35);
    let ec_factor = (1.0 / ec_denom) - 1.0;
    let energy_comp = [
        1.0 + f0[0] * ec_factor,
        1.0 + f0[1] * ec_factor,
        1.0 + f0[2] * ec_factor,
    ];

    let dv = d * vis;
    let ao_factor = 0.65 + 0.35 * ao;
    let diff_scale = ETALON_INV_PI_F64 * ao_factor;
    let one_minus_metal = 1.0 - metal_clamped;
    let nl_rad = n_dot_l * light_radiance;

    let mut err2 = 0.0;
    for c in 0..3 {
        let diffuse = (1.0 - f[c]) * one_minus_metal * albedo[c] * diff_scale;
        let specular = f[c] * energy_comp[c] * dv;
        let pred = (diffuse + specular) * nl_rad;
        let err = pred - target_rgb[c];
        err2 += err * err;
    }
    0.5 * sample_weight * err2
}

/// CPU verification oracle matching `@compute fn cs_meshlet_hiz_cull_indirect`.
pub fn evaluate_meshlet_cull_cpu(
    cluster: &MeshletClusterDesc,
    uniforms: &VisBufferCullUniforms,
    hw_profile: u32,
    fidelity_tier: u32,
) -> bool {
    let center = [
        cluster.bounds_center_radius[0],
        cluster.bounds_center_radius[1],
        cluster.bounds_center_radius[2],
    ];
    let radius = cluster.bounds_center_radius[3].max(1.0e-5);
    let cam_pos = [
        uniforms.cam_pos_focal_px[0],
        uniforms.cam_pos_focal_px[1],
        uniforms.cam_pos_focal_px[2],
    ];
    let focal_px = uniforms.cam_pos_focal_px[3].max(1.0);

    for plane in &uniforms.frustum_planes {
        if plane[0] * center[0] + plane[1] * center[1] + plane[2] * center[2] + plane[3] < -radius {
            return false;
        }
    }

    let to_eye = [
        cam_pos[0] - center[0],
        cam_pos[1] - center[1],
        cam_pos[2] - center[2],
    ];
    let view_dir = safe_normalize3_f32(to_eye, [0.0, 0.0, 1.0]);
    let cone_axis = safe_normalize3_f32(
        [
            cluster.cone_axis_cutoff[0],
            cluster.cone_axis_cutoff[1],
            cluster.cone_axis_cutoff[2],
        ],
        view_dir,
    );
    let cone_cutoff = cluster.cone_axis_cutoff[3];
    if cone_cutoff > -1.0 && dot3_f32(view_dir, cone_axis) < cone_cutoff {
        return false;
    }

    let profile_scale = match hw_profile {
        5.. => 0.50,
        4 => 0.75,
        3 => 1.00,
        2 => 1.50,
        1 => 2.25,
        0 => 3.50,
    };
    let fidelity_scale = if fidelity_tier <= 1 { 1.35 } else { 1.0 };
    let tau_eff = uniforms.viewport_err_thresh[2].max(0.25) * profile_scale * fidelity_scale;

    let min_dist = (dot3_f32(to_eye, to_eye).sqrt() - radius).max(1.0e-3);
    let proj_scale = focal_px / min_dist;
    let err_child_world = cluster.lod_errors_depth[0].max(0.0);
    let err_parent_world = cluster.lod_errors_depth[1].max(err_child_world);
    let eps_child = err_child_world * proj_scale;
    let eps_parent = err_parent_world * proj_scale;
    if !(eps_parent >= eps_child && eps_child <= tau_eff && tau_eff < eps_parent) {
        return false;
    }

    let hzb_enabled = ((uniforms.counts_flags[3] & 1) != 0) && (hw_profile >= 1);
    if hzb_enabled && cluster.lod_errors_depth[2] > cluster.lod_errors_depth[3] + 1.0e-4 {
        return false;
    }

    true
}

/// Verify all host-mirrored structs in `etalon::sota::visbuffer_autodiff` against Prism's WGSL `Layouter`.
#[cfg(feature = "prism-validate")]
pub fn verify_visbuffer_autodiff_layouts() -> Result<Vec<VerifiedStructLayout>, LayoutMismatchError>
{
    let linked = link_visbuffer_autodiff(&BTreeMap::new())
        .map_err(|err| LayoutMismatchError::WgslParse(err.to_string()))?;

    let mut out = Vec::with_capacity(6);
    out.push(verify_wgsl_struct_layout(
        &linked.wgsl,
        "MeshletClusterDesc",
        size_of::<MeshletClusterDesc>(),
        align_of::<MeshletClusterDesc>(),
        &[
            (
                "bounds_center_radius",
                offset_of!(MeshletClusterDesc, bounds_center_radius),
            ),
            (
                "cone_axis_cutoff",
                offset_of!(MeshletClusterDesc, cone_axis_cutoff),
            ),
            (
                "lod_errors_depth",
                offset_of!(MeshletClusterDesc, lod_errors_depth),
            ),
            ("meshlet_meta", offset_of!(MeshletClusterDesc, meshlet_meta)),
        ],
    )?);

    out.push(verify_wgsl_struct_layout(
        &linked.wgsl,
        "IndirectDrawCmd",
        size_of::<IndirectDrawCmd>(),
        align_of::<IndirectDrawCmd>(),
        &[
            ("vertex_count", offset_of!(IndirectDrawCmd, vertex_count)),
            (
                "instance_count",
                offset_of!(IndirectDrawCmd, instance_count),
            ),
            ("first_vertex", offset_of!(IndirectDrawCmd, first_vertex)),
            (
                "first_instance",
                offset_of!(IndirectDrawCmd, first_instance),
            ),
        ],
    )?);

    out.push(verify_wgsl_struct_layout(
        &linked.wgsl,
        "VisBufferPixel64",
        size_of::<VisBufferPixel64>(),
        align_of::<VisBufferPixel64>(),
        &[("packed", offset_of!(VisBufferPixel64, packed))],
    )?);

    out.push(verify_wgsl_struct_layout(
        &linked.wgsl,
        "AdjointBrdfParamGrad",
        size_of::<AdjointBrdfParamGrad>(),
        align_of::<AdjointBrdfParamGrad>(),
        &[
            (
                "grad_albedo_loss",
                offset_of!(AdjointBrdfParamGrad, grad_albedo_loss),
            ),
            (
                "grad_rough_metal_ao_ndl",
                offset_of!(AdjointBrdfParamGrad, grad_rough_metal_ao_ndl),
            ),
            (
                "pred_rgb_luma",
                offset_of!(AdjointBrdfParamGrad, pred_rgb_luma),
            ),
            (
                "residual_rgb_grad_norm",
                offset_of!(AdjointBrdfParamGrad, residual_rgb_grad_norm),
            ),
        ],
    )?);

    out.push(verify_wgsl_struct_layout(
        &linked.wgsl,
        "VisBufferCullUniforms",
        size_of::<VisBufferCullUniforms>(),
        align_of::<VisBufferCullUniforms>(),
        &[
            (
                "frustum_planes",
                offset_of!(VisBufferCullUniforms, frustum_planes),
            ),
            (
                "cam_pos_focal_px",
                offset_of!(VisBufferCullUniforms, cam_pos_focal_px),
            ),
            (
                "viewport_err_thresh",
                offset_of!(VisBufferCullUniforms, viewport_err_thresh),
            ),
            (
                "counts_flags",
                offset_of!(VisBufferCullUniforms, counts_flags),
            ),
            (
                "light_dir_intensity",
                offset_of!(VisBufferCullUniforms, light_dir_intensity),
            ),
        ],
    )?);

    out.push(verify_wgsl_struct_layout(
        &linked.wgsl,
        "AdjointBrdfSample",
        size_of::<AdjointBrdfSample>(),
        align_of::<AdjointBrdfSample>(),
        &[
            (
                "normal_roughness",
                offset_of!(AdjointBrdfSample, normal_roughness),
            ),
            (
                "view_metallic",
                offset_of!(AdjointBrdfSample, view_metallic),
            ),
            ("light_ao", offset_of!(AdjointBrdfSample, light_ao)),
            (
                "albedo_weight",
                offset_of!(AdjointBrdfSample, albedo_weight),
            ),
            (
                "target_rgb_radiance",
                offset_of!(AdjointBrdfSample, target_rgb_radiance),
            ),
        ],
    )?);

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rust_pod_sizes_and_alignments_match_contracts() {
        assert_eq!(core::mem::size_of::<MeshletClusterDesc>(), 64);
        assert_eq!(core::mem::align_of::<MeshletClusterDesc>(), 16);
        assert_eq!(core::mem::size_of::<AdjointBrdfParamGrad>(), 64);
        assert_eq!(core::mem::align_of::<AdjointBrdfParamGrad>(), 16);
        assert_eq!(core::mem::size_of::<IndirectDrawCmd>(), 16);
        assert_eq!(core::mem::align_of::<IndirectDrawCmd>(), 4);
        assert_eq!(core::mem::size_of::<VisBufferPixel64>(), 8);
        assert_eq!(core::mem::align_of::<VisBufferPixel64>(), 8);
        assert_eq!(core::mem::size_of::<VisBufferCullUniforms>(), 160);
        assert_eq!(core::mem::size_of::<AdjointBrdfSample>(), 80);

        let desc = MeshletClusterDesc {
            bounds_center_radius: [1.0, 2.0, 3.0, 0.75],
            cone_axis_cutoff: [0.0, 1.0, 0.0, 0.1],
            lod_errors_depth: [0.25, 1.5, 0.12, 0.85],
            meshlet_meta: [42, 192, 512, 7],
        };
        let bytes = bytemuck::bytes_of(&desc);
        assert_eq!(bytes.len(), 64);
        let roundtrip: &MeshletClusterDesc = bytemuck::from_bytes(bytes);
        assert_eq!(*roundtrip, desc);

        let px = VisBufferPixel64::pack(77, 13);
        assert_eq!(px.meshlet_id(), 77);
        assert_eq!(px.tri_id(), 13);
    }

    #[test]
    fn adjoint_reverse_autodiff_matches_central_finite_differences() {
        let cases = [
            // Matte organic soil / dielectric foliage
            AdjointBrdfSample {
                normal_roughness: [0.18, 0.92, 0.35, 0.78],
                view_metallic: [0.22, 0.65, 0.73, 0.12],
                light_ao: [-0.30, 0.82, 0.48, 0.85],
                albedo_weight: [0.32, 0.48, 0.18, 1.0],
                target_rgb_radiance: [0.12, 0.16, 0.08, 2.4],
            },
            // Satin automotive clearcoat polymer
            AdjointBrdfSample {
                normal_roughness: [0.0, 0.88, 0.47, 0.36],
                view_metallic: [0.35, 0.55, 0.75, 0.25],
                light_ao: [0.42, 0.78, 0.46, 1.0],
                albedo_weight: [0.74, 0.22, 0.15, 1.5],
                target_rgb_radiance: [0.45, 0.19, 0.12, 3.2],
            },
            // Brushed metallic copper / gold conductor
            AdjointBrdfSample {
                normal_roughness: [-0.25, 0.85, 0.46, 0.24],
                view_metallic: [0.15, 0.72, 0.68, 0.92],
                light_ao: [0.20, 0.76, 0.62, 0.90],
                albedo_weight: [0.95, 0.64, 0.34, 0.75],
                target_rgb_radiance: [0.80, 0.42, 0.18, 1.8],
            },
            // Grazing incidence specular highlight
            AdjointBrdfSample {
                normal_roughness: [0.0, 1.0, 0.0, 0.16],
                view_metallic: [0.85, 0.18, 0.49, 0.45],
                light_ao: [-0.82, 0.24, -0.52, 0.70],
                albedo_weight: [0.55, 0.62, 0.71, 1.0],
                target_rgb_radiance: [0.30, 0.35, 0.40, 2.0],
            },
            // Low-roughness boundary (a2 clamped at 1e-4, energy_comp gradient still exact)
            AdjointBrdfSample {
                normal_roughness: [0.10, 0.95, 0.29, 0.08],
                view_metallic: [0.25, 0.70, 0.67, 0.60],
                light_ao: [0.30, 0.74, 0.60, 0.95],
                albedo_weight: [0.60, 0.50, 0.40, 1.2],
                target_rgb_radiance: [0.25, 0.22, 0.20, 1.5],
            },
            // Near-dielectric interior (smooth w.r.t. central finite difference)
            AdjointBrdfSample {
                normal_roughness: [0.0, 0.707, 0.707, 0.52],
                view_metallic: [0.0, 0.60, 0.80, 0.02],
                light_ao: [0.40, 0.75, 0.52, 0.80],
                albedo_weight: [0.42, 0.38, 0.28, 1.0],
                target_rgb_radiance: [0.18, 0.15, 0.10, 1.0],
            },
        ];

        let h: f64 = 1.0e-6;
        for (idx, s) in cases.iter().enumerate() {
            let adj = evaluate_adjoint_brdf_cpu(s);
            let n = [
                s.normal_roughness[0] as f64,
                s.normal_roughness[1] as f64,
                s.normal_roughness[2] as f64,
            ];
            let v = [
                s.view_metallic[0] as f64,
                s.view_metallic[1] as f64,
                s.view_metallic[2] as f64,
            ];
            let l = [
                s.light_ao[0] as f64,
                s.light_ao[1] as f64,
                s.light_ao[2] as f64,
            ];
            let albedo = [
                s.albedo_weight[0] as f64,
                s.albedo_weight[1] as f64,
                s.albedo_weight[2] as f64,
            ];
            let roughness = s.normal_roughness[3] as f64;
            let metallic = s.view_metallic[3] as f64;
            let ao = s.light_ao[3] as f64;
            let weight = s.albedo_weight[3] as f64;
            let target = [
                s.target_rgb_radiance[0] as f64,
                s.target_rgb_radiance[1] as f64,
                s.target_rgb_radiance[2] as f64,
            ];
            let light_rad = s.target_rgb_radiance[3] as f64;

            // Check forward loss consistency
            let loss_f64 = evaluate_cook_torrance_loss_f64(
                n, v, l, albedo, roughness, metallic, ao, weight, target, light_rad,
            );
            assert!(
                (adj.grad_albedo_loss[3] as f64 - loss_f64).abs()
                    < 1.0e-4 * loss_f64.abs().max(1.0),
                "case {idx}: loss mismatch {} vs {}",
                adj.grad_albedo_loss[3],
                loss_f64
            );

            // Check dL/d(albedo.r, g, b)
            for c in 0..3 {
                let mut a_p = albedo;
                let mut a_m = albedo;
                a_p[c] += h;
                a_m[c] -= h;
                let fd = (evaluate_cook_torrance_loss_f64(
                    n, v, l, a_p, roughness, metallic, ao, weight, target, light_rad,
                ) - evaluate_cook_torrance_loss_f64(
                    n, v, l, a_m, roughness, metallic, ao, weight, target, light_rad,
                )) / (2.0 * h);
                let err = (adj.grad_albedo_loss[c] as f64 - fd).abs();
                assert!(
                    err < 1.0e-4 * fd.abs().max(1.0),
                    "case {idx} albedo[{c}]: adjoint={} fd={fd} err={err}",
                    adj.grad_albedo_loss[c]
                );
            }

            // Check dL/d(roughness)
            let fd_rough = (evaluate_cook_torrance_loss_f64(
                n,
                v,
                l,
                albedo,
                roughness + h,
                metallic,
                ao,
                weight,
                target,
                light_rad,
            ) - evaluate_cook_torrance_loss_f64(
                n,
                v,
                l,
                albedo,
                roughness - h,
                metallic,
                ao,
                weight,
                target,
                light_rad,
            )) / (2.0 * h);
            let err_rough = (adj.grad_rough_metal_ao_ndl[0] as f64 - fd_rough).abs();
            assert!(
                err_rough < 1.0e-4 * fd_rough.abs().max(1.0),
                "case {idx} roughness: adjoint={} fd={fd_rough} err={err_rough}",
                adj.grad_rough_metal_ao_ndl[0]
            );

            // Check dL/d(metallic)
            let fd_metal = (evaluate_cook_torrance_loss_f64(
                n,
                v,
                l,
                albedo,
                roughness,
                metallic + h,
                ao,
                weight,
                target,
                light_rad,
            ) - evaluate_cook_torrance_loss_f64(
                n,
                v,
                l,
                albedo,
                roughness,
                metallic - h,
                ao,
                weight,
                target,
                light_rad,
            )) / (2.0 * h);
            let err_metal = (adj.grad_rough_metal_ao_ndl[1] as f64 - fd_metal).abs();
            assert!(
                err_metal < 1.0e-4 * fd_metal.abs().max(1.0),
                "case {idx} metallic: adjoint={} fd={fd_metal} err={err_metal}",
                adj.grad_rough_metal_ao_ndl[1]
            );

            // Check dL/d(ao)
            let fd_ao = (evaluate_cook_torrance_loss_f64(
                n,
                v,
                l,
                albedo,
                roughness,
                metallic,
                ao + h,
                weight,
                target,
                light_rad,
            ) - evaluate_cook_torrance_loss_f64(
                n,
                v,
                l,
                albedo,
                roughness,
                metallic,
                ao - h,
                weight,
                target,
                light_rad,
            )) / (2.0 * h);
            let err_ao = (adj.grad_rough_metal_ao_ndl[2] as f64 - fd_ao).abs();
            assert!(
                err_ao < 1.0e-4 * fd_ao.abs().max(1.0),
                "case {idx} ao: adjoint={} fd={fd_ao} err={err_ao}",
                adj.grad_rough_metal_ao_ndl[2]
            );
        }

        // Clamped boundary inputs yield zero parameter derivative outside (lo, hi)
        let clamped_metal = evaluate_adjoint_brdf_cpu(&AdjointBrdfSample {
            normal_roughness: [0.0, 1.0, 0.0, 0.5],
            view_metallic: [0.0, 0.7, 0.7, 0.0],
            light_ao: [0.3, 0.8, 0.5, 1.0],
            albedo_weight: [0.5, 0.4, 0.3, 1.0],
            target_rgb_radiance: [0.1, 0.1, 0.1, 1.5],
        });
        assert_eq!(clamped_metal.grad_rough_metal_ao_ndl[1], 0.0);

        let clamped_rough = evaluate_adjoint_brdf_cpu(&AdjointBrdfSample {
            normal_roughness: [0.0, 1.0, 0.0, 0.04],
            view_metallic: [0.0, 0.7, 0.7, 0.5],
            light_ao: [0.3, 0.8, 0.5, 1.0],
            albedo_weight: [0.5, 0.4, 0.3, 1.0],
            target_rgb_radiance: [0.1, 0.1, 0.1, 1.5],
        });
        assert_eq!(clamped_rough.grad_rough_metal_ao_ndl[0], 0.0);
    }

    #[test]
    fn meshlet_cluster_dag_cull_monotonic_cut_and_hzb_cpu() {
        let uniforms = VisBufferCullUniforms {
            frustum_planes: [
                [1.0, 0.0, 0.0, 100.0],
                [-1.0, 0.0, 0.0, 100.0],
                [0.0, 1.0, 0.0, 100.0],
                [0.0, -1.0, 0.0, 100.0],
                [0.0, 0.0, 1.0, 100.0],
                [0.0, 0.0, -1.0, 100.0],
            ],
            cam_pos_focal_px: [0.0, 0.0, 10.0, 1000.0],
            viewport_err_thresh: [1280.0, 720.0, 1.0, 0.0],
            counts_flags: [3, 0, 20, 1],
            light_dir_intensity: [0.4, 0.8, 0.4, 2.0],
        };

        let lod_chain = [
            MeshletClusterDesc {
                bounds_center_radius: [0.0, 0.0, 0.0, 1.0],
                cone_axis_cutoff: [0.0, 0.0, 1.0, 0.0],
                lod_errors_depth: [0.0, 0.006, 0.25, 0.90],
                meshlet_meta: [0, 192, 0, 1],
            },
            MeshletClusterDesc {
                bounds_center_radius: [0.0, 0.0, 0.0, 1.0],
                cone_axis_cutoff: [0.0, 0.0, 1.0, 0.0],
                lod_errors_depth: [0.006, 0.025, 0.25, 0.90],
                meshlet_meta: [1, 192, 192, 1],
            },
            MeshletClusterDesc {
                bounds_center_radius: [0.0, 0.0, 0.0, 1.0],
                cone_axis_cutoff: [0.0, 0.0, 1.0, 0.0],
                lod_errors_depth: [0.025, 1.0e12, 0.25, 0.90],
                meshlet_meta: [2, 192, 384, 1],
            },
        ];

        // Across H0..H5, monotonically one Cluster-DAG level is selected per cut
        for &hw in &[0u32, 3u32, 5u32] {
            let vis_count: usize = lod_chain
                .iter()
                .filter(|c| evaluate_meshlet_cull_cpu(c, &uniforms, hw, hw))
                .count();
            assert_eq!(
                vis_count, 1,
                "H{hw} must select exactly 1 Cluster-DAG level"
            );
        }

        // Backfacing cone culled
        let back = MeshletClusterDesc {
            cone_axis_cutoff: [0.0, 0.0, -1.0, 0.0],
            ..lod_chain[1]
        };
        assert!(!evaluate_meshlet_cull_cpu(&back, &uniforms, 3, 3));

        // HZB occluded culled when min_depth > hzb_occluder_depth
        let occluded = MeshletClusterDesc {
            lod_errors_depth: [0.006, 0.025, 0.95, 0.50],
            ..lod_chain[1]
        };
        assert!(!evaluate_meshlet_cull_cpu(&occluded, &uniforms, 3, 3));
    }

    #[cfg(feature = "prism-validate")]
    #[test]
    fn visbuffer_autodiff_prism_struct_layouts_and_spirv_validate() {
        use crate::wesl_linker::{validate_linked_multi_backend, MultiBackendValidationConfig};

        let layouts = verify_visbuffer_autodiff_layouts()
            .expect("all visbuffer_autodiff WGSL structs must match Rust POD layouts");
        assert_eq!(layouts.len(), 6);
        assert_eq!(layouts[0].size, 64);
        assert_eq!(layouts[0].align, 16);
        assert_eq!(layouts[1].size, 16);
        assert_eq!(layouts[2].size, 8);
        assert_eq!(layouts[3].size, 64);
        assert_eq!(layouts[3].align, 16);
        assert_eq!(layouts[4].size, 160);
        assert_eq!(layouts[5].size, 80);

        let linked = link_visbuffer_autodiff(&BTreeMap::new())
            .expect("etalon::sota::visbuffer_autodiff must link cleanly");
        let cfg = MultiBackendValidationConfig {
            validate_glsl_es300: false,
            ..Default::default()
        };
        let report = validate_linked_multi_backend(&linked.wgsl, &cfg)
            .expect("visbuffer_autodiff compute kernels must validate across WGSL and SPIR-V");
        assert_eq!(
            report.entry_points,
            vec![
                "cs_adjoint_reverse_autodiff_brdf",
                "cs_meshlet_hiz_cull_indirect",
                "cs_visbuffer_hybrid_10d_3dgs_resolve",
            ]
        );
        let spirv = report.spirv_words.expect("SPIR-V words must be emitted");
        assert_eq!(spirv.first().copied(), Some(0x0723_0203));
    }

    #[cfg(feature = "prism-validate")]
    #[test]
    fn visbuffer_autodiff_specializes_across_h0_h3_h5() {
        use crate::wesl_stdlib::anvil_bridge::{specialize_wesl_for_anvil, ANVIL_OVERRIDE_NAMES};
        use anvil_gpu::{
            AnvilHwProfile, AnvilPipelineOverrides, AssuranceClass, ColabWorkerProfile,
            EmfSinkOverride,
        };

        let linked = link_visbuffer_autodiff(&BTreeMap::new())
            .expect("etalon::sota::visbuffer_autodiff must link cleanly");

        let h0 = AnvilPipelineOverrides::for_mobile_webgl2_h0(
            false,
            EmfSinkOverride::Sink0TristimulusDisplayHdr,
        );
        let h3 = AnvilPipelineOverrides::for_colab_worker(
            ColabWorkerProfile::ProfileBHighRamQ42,
            AssuranceClass::A2Schema134Biophysical,
            EmfSinkOverride::Sink0TristimulusDisplayHdr,
        );
        let h5 = AnvilPipelineOverrides::for_colab_worker(
            ColabWorkerProfile::ProfileA2A100H100Master,
            AssuranceClass::A4EvidentiaryKulisch,
            EmfSinkOverride::Sink0TristimulusDisplayHdr,
        );

        assert_eq!(h0.anvil_hw_profile, AnvilHwProfile::H0WasmWebGl2);
        assert_eq!(h3.anvil_hw_profile, AnvilHwProfile::H3DesktopDgpu);
        assert_eq!(h5.anvil_hw_profile, AnvilHwProfile::H5ExhibitionCinema);

        let out_h0 = specialize_wesl_for_anvil(&linked.wgsl, &h0).expect("H0 specialize");
        let out_h3 = specialize_wesl_for_anvil(&linked.wgsl, &h3).expect("H3 specialize");
        let out_h5 = specialize_wesl_for_anvil(&linked.wgsl, &h5).expect("H5 specialize");

        let all = [&out_h0, &out_h3, &out_h5];
        for out in all {
            assert_eq!(out.spirv_words.first().copied(), Some(0x0723_0203));
            assert_eq!(out.pipeline_constants.len(), 18);
            for name in ANVIL_OVERRIDE_NAMES {
                assert!(out.pipeline_constants.contains_key(name));
            }
            assert_eq!(
                out.entry_points,
                vec![
                    "cs_adjoint_reverse_autodiff_brdf",
                    "cs_meshlet_hiz_cull_indirect",
                    "cs_visbuffer_hybrid_10d_3dgs_resolve",
                ]
            );
        }

        for i in 0..all.len() {
            for j in (i + 1)..all.len() {
                assert_ne!(
                    all[i].spirv_words, all[j].spirv_words,
                    "profiles {:?} and {:?} must produce distinct SPIR-V",
                    all[i].hw_profile, all[j].hw_profile
                );
                assert_ne!(
                    all[i].specialized_digest, all[j].specialized_digest,
                    "profiles {:?} and {:?} must produce distinct BLAKE3 digests",
                    all[i].hw_profile, all[j].hw_profile
                );
            }
        }

        let out_h5_repeat =
            specialize_wesl_for_anvil(&linked.wgsl, &h5).expect("H5 repeat specialize");
        assert_eq!(out_h5, out_h5_repeat);
    }
}
