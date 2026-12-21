//! Etalon Output Adaptation `OUT-07MultiFrustumDisplay` (`WP-SOTA-21`).
//!
//! Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.
//!
//! Frozen `160 B` (`10 x vec4`) [`MultiFrustumUniforms`], asymmetric [`OffAxisFrustum`] WebGPU
//! `[0, 1]` Z projection matrix builder, bit-faithful CPU reference [`evaluate_out07_pixel_reference`],
//! and Prism / WebGL2 ES 3.00 validator for [`OUTPUT_ADAPTATION_OUT07_WGSL`].

use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::output_adaptation::{
    cie_xyz_to_rec2020, harding_regulate_temporal_rec2020, hlg_bt2100_to_linear,
    ign_triangular_dither, linear_srgb_to_cie_xyz, linear_to_hlg_bt2100, linear_to_pq_st2084,
    linear_to_srgb, pq_st2084_to_linear, rec2020_to_linear_srgb, srgb_to_linear,
    tonemap_aces_filmic, tonemap_agx, tonemap_pbr_neutral, CpuTexture2d,
    OutputAdaptationPrismReport, OutputAdaptationUniforms, OutputAdaptationValidationError,
    OUTPUT_FLAG_ENABLE_DITHER, OUTPUT_FLAG_INPUT_IS_CIE_XYZ, OUTPUT_FLAG_INPUT_IS_REC2020,
    OUTPUT_FLAG_SURFACE_IS_SRGB_HW,
};

pub const OUTPUT_ADAPTATION_OUT07_WGSL: &str = include_str!("shaders/output_adaptation_out07.wgsl");
pub const OA_MODE_OUT07_MULTI_FRUSTUM: u32 = 6;
pub const OUT07_FLAG_BYPASS_WARP_AND_BLEND: u32 = 1u32 << 0;
pub const OUT07_FLAG_USE_WARP_MAP: u32 = 1u32 << 1;
pub const OUT07_FLAG_USE_LUT_3D: u32 = 1u32 << 2;
pub const OUT07_FLAG_APPLY_OVERSCAN_CROP: u32 = 1u32 << 3;
pub const OUT07_FLAG_HAS_BEZEL_MASK: u32 = 1u32 << 4;
pub const OUT07_FLAG_ENABLE_HARDING_POST: u32 = 1u32 << 5;

#[repr(u32)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Out07DisplayOetf {
    #[default]
    Srgb = 0,
    DciP3 = 1,
    St2084Pq = 2,
    HlgBt2100 = 3,
}

#[derive(Clone, Debug, PartialEq, Error)]
pub enum Out07Error {
    #[error("non-finite floating-point value in `{field}`")]
    NonFiniteField { field: &'static str },
    #[error("invalid clip planes: near_m ({near_m}) must be > 0 and < far_m ({far_m})")]
    InvalidClipPlanes { near_m: f32, far_m: f32 },
    #[error("invalid frustum tangents: require left < right and bottom < top")]
    InvalidFrustumTangents,
    #[error("bezel tangent expansion values must be finite and >= 0")]
    InvalidBezelExpansion,
    #[error("overscan guard-band {overscan} outside [0.0, 0.25]")]
    OverscanOutOfRange { overscan: f32 },
    #[error("invalid UV rectangle `{field}`: require 0 <= min < max <= 1")]
    InvalidUvRect { field: &'static str },
    #[error("black_level_lift {lift} outside [0.0, 0.25]")]
    BlackLevelLiftOutOfRange { lift: f32 },
    #[error("soft_edge_blend_gamma {gamma} outside [0.5, 4.0]")]
    EdgeBlendGammaOutOfRange { gamma: f32 },
    #[error("rig_exposure_scale {scale} must be finite and > 0")]
    InvalidRigExposureScale { scale: f32 },
    #[error("rig white balance gains must be finite and >= 0")]
    InvalidWhiteBalance,
    #[error("invalid display index {display_index} for rig_display_count {rig_display_count}")]
    InvalidDisplayIndex {
        display_index: u32,
        rig_display_count: u32,
    },
    #[error("unsupported display OETF discriminator {oetf}")]
    UnsupportedDisplayOetf { oetf: u32 },
    #[error("invalid 3D LUT parameters: require size >= 2 and strength in [0, 1]")]
    InvalidLutParams,
}

/// Shared-nodal-eye asymmetric off-axis display frustum descriptor (`WP-SOTA-21` §2).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct OffAxisFrustum {
    pub left_tan: f32,
    pub right_tan: f32,
    pub bottom_tan: f32,
    pub top_tan: f32,
    pub near_m: f32,
    pub far_m: f32,
    pub bezel_tan_expand: [f32; 4],
    pub overscan_guard_frac: f32,
}

impl OffAxisFrustum {
    #[allow(clippy::too_many_arguments)]
    pub fn coplanar_grid_tile(
        col: u32,
        row: u32,
        cols: u32,
        rows: u32,
        total_half_tan_x: f32,
        total_half_tan_y: f32,
        near_m: f32,
        far_m: f32,
        overscan_guard_frac: f32,
    ) -> Result<Self, Out07Error> {
        if cols == 0 || rows == 0 || col >= cols || row >= rows {
            return Err(Out07Error::InvalidDisplayIndex {
                display_index: row.saturating_mul(cols).saturating_add(col),
                rig_display_count: cols.saturating_mul(rows),
            });
        }
        if !total_half_tan_x.is_finite()
            || !total_half_tan_y.is_finite()
            || total_half_tan_x <= 0.0
            || total_half_tan_y <= 0.0
        {
            return Err(Out07Error::InvalidFrustumTangents);
        }
        let (dx, dy) = (
            (2.0 * total_half_tan_x) / cols as f32,
            (2.0 * total_half_tan_y) / rows as f32,
        );
        let (left_tan, top_tan) = (
            -total_half_tan_x + col as f32 * dx,
            total_half_tan_y - row as f32 * dy,
        );
        let f = Self {
            left_tan,
            right_tan: left_tan + dx,
            bottom_tan: top_tan - dy,
            top_tan,
            near_m,
            far_m,
            bezel_tan_expand: [0.0; 4],
            overscan_guard_frac,
        };
        f.validate()?;
        Ok(f)
    }

    pub fn validate(&self) -> Result<(), Out07Error> {
        if [self.left_tan, self.right_tan, self.bottom_tan, self.top_tan]
            .iter()
            .any(|v| !v.is_finite())
        {
            return Err(Out07Error::NonFiniteField {
                field: "frustum_tangents",
            });
        }
        if self.right_tan <= self.left_tan || self.top_tan <= self.bottom_tan {
            return Err(Out07Error::InvalidFrustumTangents);
        }
        if !self.near_m.is_finite()
            || !self.far_m.is_finite()
            || self.near_m <= 0.0
            || self.far_m <= self.near_m
        {
            return Err(Out07Error::InvalidClipPlanes {
                near_m: self.near_m,
                far_m: self.far_m,
            });
        }
        if self
            .bezel_tan_expand
            .iter()
            .any(|v| !v.is_finite() || *v < 0.0)
        {
            return Err(Out07Error::InvalidBezelExpansion);
        }
        if !self.overscan_guard_frac.is_finite()
            || !(0.0..=0.25).contains(&self.overscan_guard_frac)
        {
            return Err(Out07Error::OverscanOutOfRange {
                overscan: self.overscan_guard_frac,
            });
        }
        Ok(())
    }

    pub fn effective_tangents(&self) -> Result<[f32; 4], Out07Error> {
        self.validate()?;
        let (bl, br) = (
            self.left_tan - self.bezel_tan_expand[0],
            self.right_tan + self.bezel_tan_expand[1],
        );
        let (bb, bt) = (
            self.bottom_tan - self.bezel_tan_expand[2],
            self.top_tan + self.bezel_tan_expand[3],
        );
        let (px, py) = (
            0.5 * (br - bl) * self.overscan_guard_frac,
            0.5 * (bt - bb) * self.overscan_guard_frac,
        );
        Ok([bl - px, br + px, bb - py, bt + py])
    }

    pub fn overscan_uv_rect(&self) -> Result<[f32; 4], Out07Error> {
        let [el, er, eb, et] = self.effective_tangents()?;
        let (iw, ih) = (1.0 / (er - el), 1.0 / (et - eb));
        Ok([
            ((self.left_tan - el) * iw).clamp(0.0, 1.0),
            ((et - self.top_tan) * ih).clamp(0.0, 1.0),
            ((self.right_tan - el) * iw).clamp(0.0, 1.0),
            ((et - self.bottom_tan) * ih).clamp(0.0, 1.0),
        ])
    }

    /// Right-handed WGSL/WebGPU `[0, 1]` Z column-major off-axis projection matrix.
    pub fn build_off_axis_projection_matrix(&self) -> Result<[[f32; 4]; 4], Out07Error> {
        let [lt, rt, bt, tt] = self.effective_tangents()?;
        let (iw, ih, iz) = (
            1.0 / (rt - lt),
            1.0 / (tt - bt),
            1.0 / (self.near_m - self.far_m),
        );
        Ok([
            [2.0 * iw, 0.0, 0.0, 0.0],
            [0.0, 2.0 * ih, 0.0, 0.0],
            [(rt + lt) * iw, (tt + bt) * ih, self.far_m * iz, -1.0],
            [0.0, 0.0, self.far_m * self.near_m * iz, 0.0],
        ])
    }
}

/// Frozen `160 B` (`10 x vec4`) 16-byte-aligned Rust POD mirror of WGSL `MultiFrustumUniforms`.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct MultiFrustumUniforms {
    pub display_and_flags: [u32; 4],
    pub frustum_tangents: [f32; 4],
    pub near_far_bezel_overscan: [f32; 4],
    pub overscan_uv_rect: [f32; 4],
    pub bezel_uv_rect: [f32; 4],
    pub edge_blend_and_lift: [f32; 4],
    pub rig_exposure_and_sync: [f32; 4],
    pub projection_col0: [f32; 4],
    pub projection_col1: [f32; 4],
    pub projection_col2_row3: [f32; 4],
}

const _: () = assert!(core::mem::size_of::<MultiFrustumUniforms>() == 160);
const _: () = assert!(core::mem::align_of::<MultiFrustumUniforms>() == 16);

impl MultiFrustumUniforms {
    pub fn direct_view_monitor(
        display_index: u32,
        rig_display_count: u32,
        frustum: &OffAxisFrustum,
        rig_exposure_scale: f32,
        oetf: Out07DisplayOetf,
    ) -> Result<Self, Out07Error> {
        let proj = frustum.build_off_axis_projection_matrix()?;
        let crop = frustum.overscan_uv_rect()?;
        let mut flags = OUT07_FLAG_BYPASS_WARP_AND_BLEND;
        if frustum.overscan_guard_frac > 0.0 || frustum.bezel_tan_expand.iter().any(|&v| v > 0.0) {
            flags |= OUT07_FLAG_APPLY_OVERSCAN_CROP;
        }
        let u = Self {
            display_and_flags: [display_index, rig_display_count, flags, oetf as u32],
            frustum_tangents: [
                frustum.left_tan,
                frustum.right_tan,
                frustum.bottom_tan,
                frustum.top_tan,
            ],
            near_far_bezel_overscan: [
                frustum.near_m,
                frustum.far_m,
                frustum.overscan_guard_frac,
                0.0,
            ],
            overscan_uv_rect: crop,
            bezel_uv_rect: [0.0, 0.0, 1.0, 1.0],
            edge_blend_and_lift: [2.2, 0.0, 0.0, 0.0],
            rig_exposure_and_sync: [rig_exposure_scale, 1.0, 1.0, 1.0],
            projection_col0: proj[0],
            projection_col1: proj[1],
            projection_col2_row3: [proj[2][0], proj[2][1], proj[2][2], proj[3][2]],
        };
        u.validate()?;
        Ok(u)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn warped_projection_surface(
        display_index: u32,
        rig_display_count: u32,
        frustum: &OffAxisFrustum,
        rig_exposure_scale: f32,
        soft_edge_blend_gamma: f32,
        black_level_lift: f32,
        oetf: Out07DisplayOetf,
    ) -> Result<Self, Out07Error> {
        let mut u = Self::direct_view_monitor(
            display_index,
            rig_display_count,
            frustum,
            rig_exposure_scale,
            oetf,
        )?;
        u.display_and_flags[2] =
            (u.display_and_flags[2] & !OUT07_FLAG_BYPASS_WARP_AND_BLEND) | OUT07_FLAG_USE_WARP_MAP;
        u.edge_blend_and_lift[0] = soft_edge_blend_gamma;
        u.edge_blend_and_lift[1] = black_level_lift;
        u.validate()?;
        Ok(u)
    }

    pub fn validate(&self) -> Result<(), Out07Error> {
        let [idx, count, flags, oetf] = self.display_and_flags;
        if count == 0 || idx >= count {
            return Err(Out07Error::InvalidDisplayIndex {
                display_index: idx,
                rig_display_count: count,
            });
        }
        if oetf > Out07DisplayOetf::HlgBt2100 as u32 {
            return Err(Out07Error::UnsupportedDisplayOetf { oetf });
        }
        for (field, arr) in [
            ("frustum_tangents", self.frustum_tangents),
            ("near_far_bezel_overscan", self.near_far_bezel_overscan),
            ("overscan_uv_rect", self.overscan_uv_rect),
            ("bezel_uv_rect", self.bezel_uv_rect),
            ("edge_blend_and_lift", self.edge_blend_and_lift),
            ("rig_exposure_and_sync", self.rig_exposure_and_sync),
            ("projection_col0", self.projection_col0),
            ("projection_col1", self.projection_col1),
            ("projection_col2_row3", self.projection_col2_row3),
        ] {
            if arr.iter().any(|v| !v.is_finite()) {
                return Err(Out07Error::NonFiniteField { field });
            }
        }
        if self.frustum_tangents[1] <= self.frustum_tangents[0]
            || self.frustum_tangents[3] <= self.frustum_tangents[2]
        {
            return Err(Out07Error::InvalidFrustumTangents);
        }
        let [near_m, far_m, overscan, _] = self.near_far_bezel_overscan;
        if near_m <= 0.0 || far_m <= near_m {
            return Err(Out07Error::InvalidClipPlanes { near_m, far_m });
        }
        if !(0.0..=0.25).contains(&overscan) {
            return Err(Out07Error::OverscanOutOfRange { overscan });
        }
        validate_uv_rect("overscan_uv_rect", self.overscan_uv_rect)?;
        validate_uv_rect("bezel_uv_rect", self.bezel_uv_rect)?;
        let [gamma, lift, lut_size, lut_strength] = self.edge_blend_and_lift;
        if !(0.5..=4.0).contains(&gamma) {
            return Err(Out07Error::EdgeBlendGammaOutOfRange { gamma });
        }
        if !(0.0..=0.25).contains(&lift) {
            return Err(Out07Error::BlackLevelLiftOutOfRange { lift });
        }
        if (flags & OUT07_FLAG_USE_LUT_3D) != 0
            && (lut_size < 2.0 || !(0.0..=1.0).contains(&lut_strength))
        {
            return Err(Out07Error::InvalidLutParams);
        }
        let [exp, wb_r, wb_g, wb_b] = self.rig_exposure_and_sync;
        if exp <= 0.0 {
            return Err(Out07Error::InvalidRigExposureScale { scale: exp });
        }
        if wb_r < 0.0 || wb_g < 0.0 || wb_b < 0.0 {
            return Err(Out07Error::InvalidWhiteBalance);
        }
        Ok(())
    }
}

fn validate_uv_rect(field: &'static str, r: [f32; 4]) -> Result<(), Out07Error> {
    if r[0] < 0.0 || r[1] < 0.0 || r[2] > 1.0 || r[3] > 1.0 || r[0] >= r[2] || r[1] >= r[3] {
        return Err(Out07Error::InvalidUvRect { field });
    }
    Ok(())
}

/// CPU 3D LUT mirroring WGSL `texture_3d<f32>` trilinear sampling (`u_lut_3d`).
#[derive(Clone, Debug, PartialEq)]
pub struct CpuLut3d {
    pub size: usize,
    pub texels: Vec<[f32; 3]>,
}

impl CpuLut3d {
    #[must_use]
    pub fn identity(size: usize) -> Self {
        let n = size.max(2);
        let d = (n - 1) as f32;
        let mut texels = Vec::with_capacity(n * n * n);
        for b in 0..n {
            for g in 0..n {
                for r in 0..n {
                    texels.push([r as f32 / d, g as f32 / d, b as f32 / d]);
                }
            }
        }
        Self { size: n, texels }
    }

    #[must_use]
    pub fn sample_trilinear(&self, rgb: [f32; 3]) -> [f32; 3] {
        let (n, m) = (self.size.max(2), (self.size.max(2) - 1) as f32);
        let c = [
            rgb[0].clamp(0.0, 1.0) * m,
            rgb[1].clamp(0.0, 1.0) * m,
            rgb[2].clamp(0.0, 1.0) * m,
        ];
        let (x0, y0, z0) = (
            (c[0].floor() as usize).min(n - 1),
            (c[1].floor() as usize).min(n - 1),
            (c[2].floor() as usize).min(n - 1),
        );
        let (x1, y1, z1) = (
            (x0 + 1).min(n - 1),
            (y0 + 1).min(n - 1),
            (z0 + 1).min(n - 1),
        );
        let (fx, fy, fz) = (c[0] - x0 as f32, c[1] - y0 as f32, c[2] - z0 as f32);
        let at = |x: usize, y: usize, z: usize| self.texels[(z * n + y) * n + x];
        let l3 = |a: [f32; 3], b: [f32; 3], t: f32| {
            [
                a[0] + (b[0] - a[0]) * t,
                a[1] + (b[1] - a[1]) * t,
                a[2] + (b[2] - a[2]) * t,
            ]
        };
        l3(
            l3(
                l3(at(x0, y0, z0), at(x1, y0, z0), fx),
                l3(at(x0, y1, z0), at(x1, y1, z0), fx),
                fy,
            ),
            l3(
                l3(at(x0, y0, z1), at(x1, y0, z1), fx),
                l3(at(x0, y1, z1), at(x1, y1, z1), fx),
                fy,
            ),
            fz,
        )
    }
}

fn mat3_mul_nonneg(m: [[f32; 3]; 3], v: [f32; 3]) -> [f32; 3] {
    let c = [v[0].max(0.0), v[1].max(0.0), v[2].max(0.0)];
    [
        (m[0][0] * c[0] + m[0][1] * c[1] + m[0][2] * c[2]).max(0.0),
        (m[1][0] * c[0] + m[1][1] * c[1] + m[1][2] * c[2]).max(0.0),
        (m[2][0] * c[0] + m[2][1] * c[1] + m[2][2] * c[2]).max(0.0),
    ]
}

const REC2020_TO_DCI_P3: [[f32; 3]; 3] = [
    [1.343_578_2, -0.282_179_68, -0.061_398_58],
    [-0.065_297_45, 1.075_787_9, -0.010_490_46],
    [0.002_821_79, -0.019_598_49, 1.016_776_7],
];
const DCI_P3_TO_REC2020: [[f32; 3]; 3] = [
    [0.753_833_06, 0.198_597_37, 0.047_569_6],
    [0.045_743_85, 0.941_777_2, 0.012_478_93],
    [-0.001_210_34, 0.017_601_72, 0.983_608_6],
];

/// CPU reference evaluator mirroring [`OUTPUT_ADAPTATION_OUT07_WGSL`] bit-for-bit.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn evaluate_out07_pixel_reference(
    current: &CpuTexture2d,
    prev: Option<&CpuTexture2d>,
    warp_map: Option<&CpuTexture2d>,
    lut_3d: Option<&CpuLut3d>,
    base_uniforms: &OutputAdaptationUniforms,
    multi: &MultiFrustumUniforms,
    uv_in: [f32; 2],
    pixel_xy: [f32; 2],
) -> [f32; 4] {
    let uv = [uv_in[0].clamp(0.0, 1.0), uv_in[1].clamp(0.0, 1.0)];
    let (tonemap_id, oa_flags) = (base_uniforms.mode_flags[2], base_uniforms.mode_flags[3]);
    let (flags07, oetf_mode) = (multi.display_and_flags[2], multi.display_and_flags[3]);
    let bypass_warp = (flags07 & OUT07_FLAG_BYPASS_WARP_AND_BLEND) != 0;
    let use_overscan = (flags07 & OUT07_FLAG_APPLY_OVERSCAN_CROP) != 0;
    let crop = multi.overscan_uv_rect;
    let map_crop = |u: [f32; 2]| {
        if use_overscan {
            [
                crop[0] + (crop[2] - crop[0]) * u[0],
                crop[1] + (crop[3] - crop[1]) * u[1],
            ]
        } else {
            u
        }
    };

    let (sample_uv, edge_weight, black_lift, mut surface_mask) = if bypass_warp {
        (map_crop(uv), 1.0f32, 0.0f32, 1.0f32)
    } else {
        let (base_uv, edge_alpha, mask) = match ((flags07 & OUT07_FLAG_USE_WARP_MAP) != 0, warp_map)
        {
            (true, Some(wm)) => {
                let w = wm.sample_bilinear_clamped(uv);
                (
                    [w[0].clamp(0.0, 1.0), w[1].clamp(0.0, 1.0)],
                    w[2].clamp(0.0, 1.0),
                    w[3].clamp(0.0, 1.0),
                )
            }
            _ => (uv, 1.0, 1.0),
        };
        let gamma = multi.edge_blend_and_lift[0].clamp(0.5, 4.0);
        let w = if edge_alpha > 0.0 {
            edge_alpha.max(1.0e-12).powf(gamma)
        } else {
            0.0
        };
        (
            map_crop(base_uv),
            w,
            multi.edge_blend_and_lift[1].clamp(0.0, 0.25) * (1.0 - w),
            mask,
        )
    };
    if (flags07 & OUT07_FLAG_HAS_BEZEL_MASK) != 0 {
        let b = multi.bezel_uv_rect;
        if uv[0] < b[0] || uv[0] > b[2] || uv[1] < b[1] || uv[1] > b[3] {
            surface_mask = 0.0;
        }
    }

    let src = current.sample_bilinear_clamped(sample_uv);
    let rec2020_in = if (oa_flags & OUTPUT_FLAG_INPUT_IS_CIE_XYZ) != 0 {
        cie_xyz_to_rec2020([src[0], src[1], src[2]])
    } else if (oa_flags & OUTPUT_FLAG_INPUT_IS_REC2020) != 0 {
        [src[0].max(0.0), src[1].max(0.0), src[2].max(0.0)]
    } else {
        cie_xyz_to_rec2020(linear_srgb_to_cie_xyz([src[0], src[1], src[2]]))
    };
    let exp = multi.rig_exposure_and_sync[0].max(0.0);
    let scaled = [
        rec2020_in[0] * exp * multi.rig_exposure_and_sync[1].max(0.0),
        rec2020_in[1] * exp * multi.rig_exposure_and_sync[2].max(0.0),
        rec2020_in[2] * exp * multi.rig_exposure_and_sync[3].max(0.0),
    ];
    let mut graded = match tonemap_id {
        1 => tonemap_aces_filmic(scaled),
        2 => tonemap_pbr_neutral(scaled),
        3 => scaled,
        _ => tonemap_agx(scaled),
    };
    if !bypass_warp {
        graded = [
            graded[0] * edge_weight + black_lift,
            graded[1] * edge_weight + black_lift,
            graded[2] * edge_weight + black_lift,
        ];
    }
    graded = [
        graded[0] * surface_mask,
        graded[1] * surface_mask,
        graded[2] * surface_mask,
    ];

    let (safe_ref, safe_peak) = (
        base_uniforms.exposure_dither_nits_frame[2].max(1.0),
        base_uniforms.white_balance_and_peak[3].max(100.0),
    );
    if (flags07 & OUT07_FLAG_USE_LUT_3D) != 0 {
        if let Some(lut) = lut_3d {
            let s = multi.edge_blend_and_lift[3].clamp(0.0, 1.0);
            let l = lut.sample_trilinear(graded);
            graded = [
                graded[0] + (l[0].max(0.0) - graded[0]) * s,
                graded[1] + (l[1].max(0.0) - graded[1]) * s,
                graded[2] + (l[2].max(0.0) - graded[2]) * s,
            ];
        }
    }
    if (flags07 & OUT07_FLAG_ENABLE_HARDING_POST) != 0 {
        if let Some(prev_tex) = prev {
            let p = prev_tex.sample_bilinear_clamped(uv);
            let prev_lin = |c: [f32; 3]| {
                if (oa_flags & OUTPUT_FLAG_SURFACE_IS_SRGB_HW) != 0 {
                    c.map(|v| v.max(0.0))
                } else {
                    srgb_to_linear(c)
                }
            };
            let prev_2020 = match oetf_mode {
                2 => pq_st2084_to_linear([p[0], p[1], p[2]]).map(|v| v * (10000.0 / safe_ref)),
                3 => hlg_bt2100_to_linear([p[0], p[1], p[2]]).map(|v| v * (safe_peak / safe_ref)),
                1 => mat3_mul_nonneg(DCI_P3_TO_REC2020, prev_lin([p[0], p[1], p[2]])),
                _ => cie_xyz_to_rec2020(linear_srgb_to_cie_xyz(prev_lin([p[0], p[1], p[2]]))),
            };
            graded = harding_regulate_temporal_rec2020(
                graded,
                prev_2020,
                base_uniforms.harding_and_atlas_params[0],
                base_uniforms.harding_and_atlas_params[1],
                true,
            );
        }
    }
    let encode_sdr = |c: [f32; 3]| {
        if (oa_flags & OUTPUT_FLAG_SURFACE_IS_SRGB_HW) != 0 {
            c.map(|v| v.clamp(0.0, 1.0))
        } else {
            linear_to_srgb(c)
        }
    };
    let mut enc = match oetf_mode {
        2 => linear_to_pq_st2084(graded.map(|v| v.max(0.0) * (safe_ref / 10000.0))),
        3 => linear_to_hlg_bt2100(graded.map(|v| v.max(0.0) * (safe_ref / safe_peak))),
        1 => encode_sdr(mat3_mul_nonneg(REC2020_TO_DCI_P3, graded)),
        _ => encode_sdr(rec2020_to_linear_srgb(graded)),
    };
    if (oa_flags & OUTPUT_FLAG_ENABLE_DITHER) != 0 {
        let d = ign_triangular_dither(
            pixel_xy,
            base_uniforms.exposure_dither_nits_frame[3],
            base_uniforms.exposure_dither_nits_frame[1],
        );
        enc = [
            (enc[0] + d[0]).clamp(0.0, 1.0),
            (enc[1] + d[1]).clamp(0.0, 1.0),
            (enc[2] + d[2]).clamp(0.0, 1.0),
        ];
    }
    [enc[0], enc[1], enc[2], src[3] * surface_mask]
}

/// Validates [`OUTPUT_ADAPTATION_OUT07_WGSL`] across WGSL, Prism IR, SPIR-V, WebGL2 ES 3.00, and 128 B + 160 B ABIs.
pub fn validate_out07_shader_prism(
) -> Result<OutputAdaptationPrismReport, OutputAdaptationValidationError> {
    let report = etalon_wgsl_forge::validate_linked_multi_backend(
        OUTPUT_ADAPTATION_OUT07_WGSL,
        &etalon_wgsl_forge::MultiBackendValidationConfig::default(),
    )?;
    let spirv =
        report
            .spirv_words
            .as_ref()
            .ok_or(OutputAdaptationValidationError::MissingArtifact(
                "spirv_words",
            ))?;
    if spirv.first().copied() != Some(0x0723_0203) {
        return Err(OutputAdaptationValidationError::DirectSpirv(
            "SPIR-V missing magic".into(),
        ));
    }
    let compile = |ep: &'static str, st: prism::ShaderStage| {
        crate::prism_webgl2::bridge::compile_wgsl_to_glsl_es300(
            OUTPUT_ADAPTATION_OUT07_WGSL,
            ep,
            st,
        )
        .map_err(|e| OutputAdaptationValidationError::WebGl2Sanitize {
            entry_point: ep,
            message: e.to_string(),
        })
    };
    let vs = compile("vs_output_adaptation_out07", prism::ShaderStage::Vertex)?;
    let fs = compile("fs_output_adaptation_out07", prism::ShaderStage::Fragment)?;
    if !vs.source.starts_with("#version 300 es")
        || !fs.source.starts_with("#version 300 es")
        || !fs.emulated_storage_bindings.is_empty()
    {
        return Err(OutputAdaptationValidationError::WebGl2Sanitize {
            entry_point: "fs_output_adaptation_out07",
            message: "WebGL2 ES 3.00 header or storage check failed".into(),
        });
    }
    let _base_layout = etalon_wgsl_forge::verify_wgsl_struct_layout(
        OUTPUT_ADAPTATION_OUT07_WGSL,
        "OutputAdaptationUniforms",
        core::mem::size_of::<OutputAdaptationUniforms>(),
        core::mem::align_of::<OutputAdaptationUniforms>(),
        &[
            (
                "mode_flags",
                core::mem::offset_of!(OutputAdaptationUniforms, mode_flags),
            ),
            (
                "harding_and_atlas_params",
                core::mem::offset_of!(OutputAdaptationUniforms, harding_and_atlas_params),
            ),
        ],
    )?;
    let layout = etalon_wgsl_forge::verify_wgsl_struct_layout(
        OUTPUT_ADAPTATION_OUT07_WGSL,
        "MultiFrustumUniforms",
        core::mem::size_of::<MultiFrustumUniforms>(),
        core::mem::align_of::<MultiFrustumUniforms>(),
        &[
            (
                "display_and_flags",
                core::mem::offset_of!(MultiFrustumUniforms, display_and_flags),
            ),
            (
                "frustum_tangents",
                core::mem::offset_of!(MultiFrustumUniforms, frustum_tangents),
            ),
            (
                "near_far_bezel_overscan",
                core::mem::offset_of!(MultiFrustumUniforms, near_far_bezel_overscan),
            ),
            (
                "overscan_uv_rect",
                core::mem::offset_of!(MultiFrustumUniforms, overscan_uv_rect),
            ),
            (
                "bezel_uv_rect",
                core::mem::offset_of!(MultiFrustumUniforms, bezel_uv_rect),
            ),
            (
                "edge_blend_and_lift",
                core::mem::offset_of!(MultiFrustumUniforms, edge_blend_and_lift),
            ),
            (
                "rig_exposure_and_sync",
                core::mem::offset_of!(MultiFrustumUniforms, rig_exposure_and_sync),
            ),
            (
                "projection_col0",
                core::mem::offset_of!(MultiFrustumUniforms, projection_col0),
            ),
            (
                "projection_col1",
                core::mem::offset_of!(MultiFrustumUniforms, projection_col1),
            ),
            (
                "projection_col2_row3",
                core::mem::offset_of!(MultiFrustumUniforms, projection_col2_row3),
            ),
        ],
    )?;
    Ok(OutputAdaptationPrismReport {
        entry_points: report.entry_points,
        spirv_word_count: spirv.len(),
        webgl2_vertex_glsl: vs.source,
        webgl2_fragment_glsl: fs.source,
        uniforms_struct_size: layout.size,
        uniforms_struct_align: layout.align,
        source_hash: report.source_hash,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::output_adaptation::{OutputAdaptationMode, OutputTonemapCurve};

    fn ndc_to_view_ray(p: &[[f32; 4]; 4], nx: f32, ny: f32) -> [f32; 2] {
        [(nx + p[2][0]) / p[0][0], (ny + p[2][1]) / p[1][1]]
    }

    #[test]
    fn layout_160b_and_prism_webgl2_validation() {
        assert_eq!(
            (
                core::mem::size_of::<MultiFrustumUniforms>(),
                core::mem::align_of::<MultiFrustumUniforms>()
            ),
            (160, 16)
        );
        let f =
            OffAxisFrustum::coplanar_grid_tile(0, 0, 2, 2, 1.0, 0.5625, 0.1, 1000.0, 0.08).unwrap();
        let u = MultiFrustumUniforms::direct_view_monitor(0, 4, &f, 1.0, Out07DisplayOetf::Srgb)
            .unwrap();
        assert_eq!(bytemuck::bytes_of(&u).len(), 160);
        let r = validate_out07_shader_prism().expect("OUT-07 WGSL must pass Prism & WebGL2");
        assert_eq!((r.uniforms_struct_size, r.uniforms_struct_align), (160, 16));
    }

    #[test]
    fn off_axis_frustum_zero_ray_discontinuity_across_2x2_and_4x4_grids() {
        for (cols, rows) in [(2u32, 2u32), (4u32, 4u32)] {
            let projs: Vec<_> = (0..rows)
                .flat_map(|r| {
                    (0..cols).map(move |c| {
                        OffAxisFrustum::coplanar_grid_tile(
                            c, r, cols, rows, 1.2, 0.75, 0.1, 500.0, 0.0,
                        )
                        .unwrap()
                        .build_off_axis_projection_matrix()
                        .unwrap()
                    })
                })
                .collect();
            for r in 0..rows {
                for c in 0..(cols - 1) {
                    let (rl, rr) = (
                        ndc_to_view_ray(&projs[(r * cols + c) as usize], 1.0, 0.25),
                        ndc_to_view_ray(&projs[(r * cols + c + 1) as usize], -1.0, 0.25),
                    );
                    assert!((rl[0] - rr[0]).abs() < 1.0e-6 && (rl[1] - rr[1]).abs() < 1.0e-6);
                }
            }
            for r in 0..(rows - 1) {
                for c in 0..cols {
                    let (rt, rb) = (
                        ndc_to_view_ray(&projs[(r * cols + c) as usize], -0.3, -1.0),
                        ndc_to_view_ray(&projs[((r + 1) * cols + c) as usize], -0.3, 1.0),
                    );
                    assert!((rt[0] - rb[0]).abs() < 1.0e-6 && (rt[1] - rb[1]).abs() < 1.0e-6);
                }
            }
        }
    }

    #[test]
    fn direct_view_bypass_blend_lift_and_post_lut_harding_red_clamp() {
        let (tex, warp) = (
            CpuTexture2d::filled(4, 4, [0.4, 0.4, 0.4, 1.0]),
            CpuTexture2d::filled(4, 4, [0.5, 0.5, 0.5, 1.0]),
        );
        let base =
            OutputAdaptationUniforms::from_viewport(OutputAdaptationMode::Out01Rec2020Hdr, 4, 4)
                .with_tonemap(OutputTonemapCurve::Bypass)
                .with_color_flags(OUTPUT_FLAG_INPUT_IS_REC2020 | OUTPUT_FLAG_SURFACE_IS_SRGB_HW);
        let f = OffAxisFrustum::coplanar_grid_tile(0, 0, 1, 1, 1.0, 1.0, 0.1, 100.0, 0.0).unwrap();

        let mut direct =
            MultiFrustumUniforms::direct_view_monitor(0, 1, &f, 1.0, Out07DisplayOetf::Srgb)
                .unwrap();
        direct.edge_blend_and_lift[1] = 0.2;
        let out_direct = evaluate_out07_pixel_reference(
            &tex,
            None,
            Some(&warp),
            None,
            &base,
            &direct,
            [0.5, 0.5],
            [2.5, 2.5],
        );
        assert!((out_direct[0] - 0.4).abs() < 1.0e-3);

        let warped = MultiFrustumUniforms::warped_projection_surface(
            0,
            2,
            &f,
            1.0,
            2.0,
            0.08,
            Out07DisplayOetf::Srgb,
        )
        .unwrap();
        let out_warped = evaluate_out07_pixel_reference(
            &tex,
            None,
            Some(&warp),
            None,
            &base,
            &warped,
            [0.5, 0.5],
            [2.5, 2.5],
        );
        assert!((out_warped[0] - (0.4 * 0.25 + 0.08 * 0.75)).abs() < 1.0e-3);

        // Post-LUT Harding catches a saturated-red flash synthesized by a 3D LUT from dark u_prev_tex.
        let red_boost_lut = CpuLut3d {
            size: 2,
            texels: vec![[0.95, 0.01, 0.01]; 8],
        };
        let prev_dark = CpuTexture2d::filled(4, 4, [0.02, 0.02, 0.02, 1.0]);
        let mut lut_harding = direct;
        lut_harding.display_and_flags[2] |= OUT07_FLAG_USE_LUT_3D | OUT07_FLAG_ENABLE_HARDING_POST;
        lut_harding.edge_blend_and_lift = [2.2, 0.0, 2.0, 1.0];
        let out_clamped = evaluate_out07_pixel_reference(
            &tex,
            Some(&prev_dark),
            None,
            Some(&red_boost_lut),
            &base,
            &lut_harding,
            [0.5, 0.5],
            [2.5, 2.5],
        );
        assert!(
            out_clamped[0] < 0.25,
            "post-LUT saturated-red flash must be clamped by OUT-05 Harding, got {}",
            out_clamped[0]
        );
    }

    #[test]
    fn fail_closed_validation_rejects_invalid_frustums_and_uniforms() {
        let mut f =
            OffAxisFrustum::coplanar_grid_tile(0, 0, 1, 1, 1.0, 1.0, 0.1, 100.0, 0.05).unwrap();
        f.near_m = 0.0;
        assert!(matches!(
            f.build_off_axis_projection_matrix(),
            Err(Out07Error::InvalidClipPlanes { .. })
        ));
        f.near_m = 100.0;
        assert!(matches!(
            f.validate(),
            Err(Out07Error::InvalidClipPlanes { .. })
        ));
        f.near_m = 0.1;
        f.overscan_guard_frac = 0.30;
        assert!(matches!(
            f.validate(),
            Err(Out07Error::OverscanOutOfRange { .. })
        ));
        f.overscan_guard_frac = 0.05;
        f.right_tan = f.left_tan;
        assert!(matches!(
            f.validate(),
            Err(Out07Error::InvalidFrustumTangents)
        ));

        let gf =
            OffAxisFrustum::coplanar_grid_tile(0, 0, 2, 1, 1.0, 0.5, 0.1, 100.0, 0.08).unwrap();
        let mut u = MultiFrustumUniforms::warped_projection_surface(
            0,
            2,
            &gf,
            1.0,
            2.2,
            0.02,
            Out07DisplayOetf::St2084Pq,
        )
        .unwrap();
        u.edge_blend_and_lift[1] = 0.30;
        assert!(matches!(
            u.validate(),
            Err(Out07Error::BlackLevelLiftOutOfRange { .. })
        ));
        u.edge_blend_and_lift[1] = 0.02;
        u.edge_blend_and_lift[0] = 0.4;
        assert!(matches!(
            u.validate(),
            Err(Out07Error::EdgeBlendGammaOutOfRange { .. })
        ));
        u.edge_blend_and_lift[0] = 2.2;
        u.rig_exposure_and_sync[0] = 0.0;
        assert!(matches!(
            u.validate(),
            Err(Out07Error::InvalidRigExposureScale { .. })
        ));
        u.rig_exposure_and_sync[0] = 1.0;
        u.overscan_uv_rect = [0.6, 0.0, 0.4, 1.0];
        assert!(matches!(
            u.validate(),
            Err(Out07Error::InvalidUvRect { .. })
        ));
    }
}
