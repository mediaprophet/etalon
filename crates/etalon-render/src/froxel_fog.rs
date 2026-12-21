//! Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.
//!
//! WP-SOTA-16: Tier-adaptive Froxel Volumetric Fog & Aerial Perspective ABI,
//! sky-synced Rayleigh + Henyey-Greenstein Mie phase evaluators, and Beer-Lambert solver.

use bytemuck::{Pod, Zeroable};

pub const FROXEL_VOLUMETRIC_FOG_WGSL: &str = include_str!("shaders/froxel_volumetric_fog.wgsl");
pub const FROXEL_COMPOSITE_WGSL: &str = include_str!("shaders/froxel_composite.wgsl");
pub const REFRACTION_GLASS_WGSL: &str = include_str!("shaders/refraction_glass.wgsl");

pub const FROXEL_FLAG_SHADOW_ENABLED: u32 = 1 << 0;
pub const FROXEL_FLAG_WIND_PLUME_ENABLED: u32 = 1 << 1;
pub const FROXEL_KNOWN_FLAGS: u32 = FROXEL_FLAG_SHADOW_ENABLED | FROXEL_FLAG_WIND_PLUME_ENABLED;
pub const SKY_SYNC_MIE_G: f32 = 0.76;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum FroxelHardwareTier {
    H0 = 0,
    H1 = 1,
    H2 = 2,
    H3 = 3,
    H4 = 4,
    H5 = 5,
    H6 = 6,
}

impl FroxelHardwareTier {
    #[inline]
    pub const fn from_u8(level: u8) -> Option<Self> {
        match level {
            0 => Some(Self::H0),
            1 => Some(Self::H1),
            2 => Some(Self::H2),
            3 => Some(Self::H3),
            4 => Some(Self::H4),
            5 => Some(Self::H5),
            6 => Some(Self::H6),
            _ => None,
        }
    }

    #[inline]
    pub const fn froxel_dimensions(self) -> Option<[u32; 3]> {
        match self {
            Self::H0 | Self::H1 => None,
            Self::H2 => Some([64, 36, 24]),
            Self::H3 | Self::H4 | Self::H5 | Self::H6 => Some([160, 90, 64]),
        }
    }

    #[inline]
    pub const fn dispatch_workgroups(self) -> Option<[u32; 3]> {
        match self.froxel_dimensions() {
            Some([nx, ny, _]) => Some([nx.div_ceil(8), ny.div_ceil(8), 1]),
            None => None,
        }
    }
}

#[inline]
pub const fn froxel_dimensions_for_tier(tier_level: u8) -> Option<[u32; 3]> {
    match FroxelHardwareTier::from_u8(tier_level) {
        Some(t) => t.froxel_dimensions(),
        None => None,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FroxelFogError {
    NonFiniteField,
    InvalidDepthRange,
    InvalidSlicePower,
    DegenerateSunDirection,
    NegativeScatteringOrRadiantParam,
    InvalidMieAsymmetry,
    InvalidShadowStrength,
    InvalidGridDimensions,
    UnknownFlags(u32),
}

/// Frozen 224-byte GPU uniform matching `FroxelFogUniform` in `froxel_volumetric_fog.wgsl`.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct FroxelFogUniform {
    pub inv_view_proj: [[f32; 4]; 4],
    pub camera_pos_near: [f32; 4],
    pub far_height_params: [f32; 4],
    pub sun_dir_radiance: [f32; 4],
    pub rayleigh_coeff_g: [f32; 4],
    pub mie_coeff_ext: [f32; 4],
    pub ambient_sky_plume: [f32; 4],
    pub wind_vel_time: [f32; 4],
    pub wind_origin_inv: [f32; 4],
    pub csm_splits_bias: [f32; 4],
    pub grid_dims_flags: [u32; 4],
}

const _: [(); 224] = [(); core::mem::size_of::<FroxelFogUniform>()];
const _: [(); 16] = [(); core::mem::align_of::<FroxelFogUniform>()];

/// Frozen 80-byte sun cascade uniform matching `SunShadowCascade` in `froxel_volumetric_fog.wgsl`.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct FroxelSunShadowUniform {
    pub light_view_proj: [[f32; 4]; 4],
    pub params: [f32; 4],
}

const _: [(); 80] = [(); core::mem::size_of::<FroxelSunShadowUniform>()];
const _: [(); 16] = [(); core::mem::align_of::<FroxelSunShadowUniform>()];

impl FroxelFogUniform {
    pub fn sky_synced_default(tier: FroxelHardwareTier) -> Option<Self> {
        let [nx, ny, nz] = tier.froxel_dimensions()?;
        Some(Self {
            inv_view_proj: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            camera_pos_near: [0.0, 2.0, 0.0, 0.25],
            far_height_params: [240.0, 0.015, 0.0, 2.0],
            sun_dir_radiance: [0.0, 0.707_106_77, 0.707_106_77, 1.65],
            rayleigh_coeff_g: [0.00055, 0.00100, 0.00285, SKY_SYNC_MIE_G],
            mie_coeff_ext: [0.0018, 0.0020, 0.0023, 1.0],
            ambient_sky_plume: [0.22, 0.30, 0.44, 0.35],
            wind_vel_time: [3.2, 0.0, 0.0, 0.0],
            wind_origin_inv: [-64.0, 0.0, -64.0, 1.0 / 128.0],
            csm_splits_bias: [24.0, 96.0, 0.90, 0.002],
            grid_dims_flags: [nx, ny, nz, FROXEL_KNOWN_FLAGS],
        })
    }

    pub fn validate(&self) -> Result<(), FroxelFogError> {
        let all_finite = self.inv_view_proj.iter().flatten().all(|v| v.is_finite())
            && self.camera_pos_near.iter().all(|v| v.is_finite())
            && self.far_height_params.iter().all(|v| v.is_finite())
            && self.sun_dir_radiance.iter().all(|v| v.is_finite())
            && self.rayleigh_coeff_g.iter().all(|v| v.is_finite())
            && self.mie_coeff_ext.iter().all(|v| v.is_finite())
            && self.ambient_sky_plume.iter().all(|v| v.is_finite())
            && self.wind_vel_time.iter().all(|v| v.is_finite())
            && self.wind_origin_inv.iter().all(|v| v.is_finite())
            && self.csm_splits_bias.iter().all(|v| v.is_finite());
        if !all_finite {
            return Err(FroxelFogError::NonFiniteField);
        }
        let near = self.camera_pos_near[3];
        let far = self.far_height_params[0];
        if near <= 0.0 || far <= near {
            return Err(FroxelFogError::InvalidDepthRange);
        }
        if !(1.0..=6.0).contains(&self.far_height_params[3]) {
            return Err(FroxelFogError::InvalidSlicePower);
        }
        let s = self.sun_dir_radiance;
        if s[0] * s[0] + s[1] * s[1] + s[2] * s[2] < 1.0e-8 {
            return Err(FroxelFogError::DegenerateSunDirection);
        }
        if !(-0.995..=0.995).contains(&self.rayleigh_coeff_g[3]) {
            return Err(FroxelFogError::InvalidMieAsymmetry);
        }
        if self.far_height_params[1] < 0.0
            || self.sun_dir_radiance[3] < 0.0
            || self.rayleigh_coeff_g[..3].iter().any(|&v| v < 0.0)
            || self.mie_coeff_ext.iter().any(|&v| v < 0.0)
            || self.ambient_sky_plume.iter().any(|&v| v < 0.0)
            || self.wind_origin_inv[3] < 0.0
            || self.csm_splits_bias[3] < 0.0
        {
            return Err(FroxelFogError::NegativeScatteringOrRadiantParam);
        }
        if !(0.0..=1.0).contains(&self.csm_splits_bias[2]) {
            return Err(FroxelFogError::InvalidShadowStrength);
        }
        let [nx, ny, nz, flags] = self.grid_dims_flags;
        if nx == 0 || ny == 0 || nz == 0 || nx > 320 || ny > 180 || nz > 128 {
            return Err(FroxelFogError::InvalidGridDimensions);
        }
        if (flags & !FROXEL_KNOWN_FLAGS) != 0 {
            return Err(FroxelFogError::UnknownFlags(flags & !FROXEL_KNOWN_FLAGS));
        }
        Ok(())
    }
}

#[inline]
pub fn rayleigh_phase(cos_theta: f32) -> f32 {
    let c = cos_theta.clamp(-1.0, 1.0);
    (3.0 / (16.0 * core::f32::consts::PI)) * (1.0 + c * c)
}

#[inline]
pub fn henyey_greenstein_phase(cos_theta: f32, g_in: f32) -> f32 {
    let g = g_in.clamp(-0.99, 0.99);
    let c = cos_theta.clamp(-1.0, 1.0);
    let g2 = g * g;
    let denom = (1.0 + g2 - 2.0 * g * c).max(0.015);
    (1.0 - g2) / (4.0 * core::f32::consts::PI * denom * denom.sqrt())
}

#[inline]
pub fn froxel_slice_depth_m(z_idx: u32, nz: u32, near_m: f32, far_m: f32, power: f32) -> f32 {
    let u = (z_idx as f32 / (nz.max(1) as f32)).clamp(0.0, 1.0);
    near_m + (far_m - near_m) * u.powf(power.clamp(1.0, 6.0))
}

/// CPU reference column raymarch matching `froxel_volumetric_fog.wgsl`.
pub fn evaluate_froxel_column_cpu<Fs, Fp>(
    uniform: &FroxelFogUniform,
    ray_dir_in: [f32; 3],
    mut shadow_vis_fn: Fs,
    mut plume_density_fn: Fp,
) -> Result<Vec<[f32; 4]>, FroxelFogError>
where
    Fs: FnMut([f32; 3]) -> f32,
    Fp: FnMut([f32; 3]) -> f32,
{
    uniform.validate()?;
    let norm = |v: [f32; 3]| -> [f32; 3] {
        let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1.0e-6);
        [v[0] / len, v[1] / len, v[2] / len]
    };
    let ray_dir = norm(ray_dir_in);
    let sun_dir = norm([
        uniform.sun_dir_radiance[0],
        uniform.sun_dir_radiance[1],
        uniform.sun_dir_radiance[2],
    ]);
    let cos_theta = (ray_dir[0] * sun_dir[0] + ray_dir[1] * sun_dir[1] + ray_dir[2] * sun_dir[2])
        .clamp(-1.0, 1.0);
    let p_r = rayleigh_phase(cos_theta);
    let p_m = henyey_greenstein_phase(cos_theta, uniform.rayleigh_coeff_g[3]);

    let nz = uniform.grid_dims_flags[2];
    let (near_m, far_m) = (uniform.camera_pos_near[3], uniform.far_height_params[0]);
    let (h_fall, base_alt, spow) = (
        uniform.far_height_params[1],
        uniform.far_height_params[2],
        uniform.far_height_params[3],
    );
    let sun_rad = uniform.sun_dir_radiance[3];
    let ext_scale = uniform.mie_coeff_ext[3].max(1.0e-5);
    let plume_gain = uniform.ambient_sky_plume[3];
    let shadow_on = (uniform.grid_dims_flags[3] & FROXEL_FLAG_SHADOW_ENABLED) != 0;
    let plume_on = (uniform.grid_dims_flags[3] & FROXEL_FLAG_WIND_PLUME_ENABLED) != 0;

    let mut out = Vec::with_capacity(nz as usize);
    let mut accum = [0.0f32; 3];
    let mut trans = 1.0f32;
    for z in 0..nz {
        let d0 = froxel_slice_depth_m(z, nz, near_m, far_m, spow);
        let d1 = froxel_slice_depth_m(z + 1, nz, near_m, far_m, spow);
        let dz = (d1 - d0).max(1.0e-4);
        let d_mid = 0.5 * (d0 + d1);
        let wp = [
            uniform.camera_pos_near[0] + ray_dir[0] * d_mid,
            uniform.camera_pos_near[1] + ray_dir[1] * d_mid,
            uniform.camera_pos_near[2] + ray_dir[2] * d_mid,
        ];
        let h_dens = (-((wp[1] - base_alt).max(0.0) * h_fall).min(32.0)).exp();
        let p_dens = if plume_on {
            plume_density_fn(wp).max(0.0) * plume_gain
        } else {
            0.0
        };
        let sun_vis = if shadow_on {
            1.0 + (shadow_vis_fn(wp).clamp(0.0, 1.0) - 1.0) * uniform.csm_splits_bias[2]
        } else {
            1.0
        };

        let mut sigma_t_rgb = [0.0f32; 3];
        let mut in_scatter = [0.0f32; 3];
        for c in 0..3 {
            let sr = uniform.rayleigh_coeff_g[c] * h_dens;
            let sm = uniform.mie_coeff_ext[c] * (h_dens + p_dens);
            sigma_t_rgb[c] = (sr + sm * 1.11) * ext_scale;
            let direct = (sr * p_r + sm * p_m) * (sun_rad * sun_vis);
            let ambient = (sr + sm) * uniform.ambient_sky_plume[c] / (4.0 * core::f32::consts::PI);
            in_scatter[c] = (direct + ambient).max(0.0);
        }
        let sigma_t =
            (0.2126 * sigma_t_rgb[0] + 0.7152 * sigma_t_rgb[1] + 0.0722 * sigma_t_rgb[2]).max(0.0);
        let step_trans = (-(sigma_t * dz).min(40.0)).exp();
        for c in 0..3 {
            let integ = if sigma_t > 1.0e-5 {
                in_scatter[c] * ((1.0 - step_trans) / sigma_t)
            } else {
                in_scatter[c] * dz
            };
            accum[c] = (accum[c] + trans * integ).min(65000.0);
        }
        trans = (trans * step_trans).clamp(0.0, 1.0);
        out.push([accum[0], accum[1], accum[2], trans]);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tier_grid_dimensions_match_h0_h6_contract() {
        assert_eq!(froxel_dimensions_for_tier(0), None);
        assert_eq!(froxel_dimensions_for_tier(1), None);
        assert_eq!(froxel_dimensions_for_tier(2), Some([64, 36, 24]));
        for t in 3..=6 {
            assert_eq!(froxel_dimensions_for_tier(t), Some([160, 90, 64]));
        }
        assert_eq!(froxel_dimensions_for_tier(9), None);
        assert_eq!(
            FroxelHardwareTier::H2.dispatch_workgroups(),
            Some([8, 5, 1])
        );
        assert_eq!(
            FroxelHardwareTier::H3.dispatch_workgroups(),
            Some([20, 12, 1])
        );
    }

    #[test]
    fn uniform_validation_fails_closed_on_invalid_inputs() {
        let base = FroxelFogUniform::sky_synced_default(FroxelHardwareTier::H3).unwrap();
        assert!(base.validate().is_ok());

        let mut bad = base;
        bad.far_height_params[0] = f32::NAN;
        assert_eq!(bad.validate(), Err(FroxelFogError::NonFiniteField));

        bad = base;
        bad.far_height_params[0] = bad.camera_pos_near[3];
        assert_eq!(bad.validate(), Err(FroxelFogError::InvalidDepthRange));

        bad = base;
        bad.rayleigh_coeff_g[3] = 1.0;
        assert_eq!(bad.validate(), Err(FroxelFogError::InvalidMieAsymmetry));

        bad = base;
        bad.grid_dims_flags[3] = 1 << 7;
        assert_eq!(bad.validate(), Err(FroxelFogError::UnknownFlags(1 << 7)));
    }

    #[test]
    fn beer_lambert_transmittance_monotonic_and_shadow_ratio_meets_probe() {
        let uniform = FroxelFogUniform::sky_synced_default(FroxelHardwareTier::H3).unwrap();
        let ray = [0.0, 0.15, 0.988_686];
        let sunlit = evaluate_froxel_column_cpu(&uniform, ray, |_| 1.0, |_| 0.0).unwrap();
        let shadowed = evaluate_froxel_column_cpu(&uniform, ray, |_| 0.0, |_| 0.0).unwrap();
        assert_eq!(sunlit.len(), 64);
        for i in 1..sunlit.len() {
            assert!(sunlit[i][3] <= sunlit[i - 1][3] + 1.0e-7);
            assert!(sunlit[i].iter().all(|v| v.is_finite() && *v >= 0.0));
        }
        let luma = |c: [f32; 4]| 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
        let ratio = luma(*sunlit.last().unwrap()) / luma(*shadowed.last().unwrap()).max(1.0e-6);
        assert!(ratio >= 1.25, "sunlit/shadowed ratio {ratio:.3} < 1.25x");
        assert!(
            henyey_greenstein_phase(0.95, SKY_SYNC_MIE_G)
                > henyey_greenstein_phase(-0.95, SKY_SYNC_MIE_G)
        );

        let plumed = evaluate_froxel_column_cpu(&uniform, ray, |_| 1.0, |_| 2.5).unwrap();
        assert!(luma(*plumed.last().unwrap()) > luma(*sunlit.last().unwrap()));
    }

    #[test]
    fn wgsl_froxel_and_refraction_glass_validate_with_prism_and_tu_budgets() {
        let fog_mod = prism::front::wgsl::parse_str(FROXEL_VOLUMETRIC_FOG_WGSL).unwrap();
        prism::valid::Validator::new(
            prism::valid::ValidationFlags::all(),
            prism::valid::Capabilities::all(),
        )
        .validate(&fog_mod)
        .unwrap();
        let (mut fog_abi_ok, mut shadow_abi_ok) = (false, false);
        for (_, ty) in fog_mod.types.iter() {
            if let prism::TypeInner::Struct { span, .. } = &ty.inner {
                match ty.name.as_deref() {
                    Some("FroxelFogUniform") => {
                        assert_eq!(*span as usize, core::mem::size_of::<FroxelFogUniform>());
                        fog_abi_ok = true;
                    }
                    Some("SunShadowCascade") => {
                        assert_eq!(
                            *span as usize,
                            core::mem::size_of::<FroxelSunShadowUniform>()
                        );
                        shadow_abi_ok = true;
                    }
                    _ => {}
                }
            }
        }
        assert!(fog_abi_ok && shadow_abi_ok);

        let glass_mod = prism::front::wgsl::parse_str(REFRACTION_GLASS_WGSL).unwrap();
        prism::valid::Validator::new(
            prism::valid::ValidationFlags::all(),
            prism::valid::Capabilities::all(),
        )
        .validate(&glass_mod)
        .unwrap();
        let (mut tus, mut ubo_bytes) = (0usize, 0u32);
        for (_, gv) in glass_mod.global_variables.iter() {
            match &glass_mod.types[gv.ty].inner {
                prism::TypeInner::Image { .. } => tus += 1,
                prism::TypeInner::Struct { span, .. }
                    if gv.space == prism::AddressSpace::Uniform =>
                {
                    ubo_bytes += *span;
                }
                prism::TypeInner::Matrix {
                    columns,
                    rows,
                    scalar,
                } if gv.space == prism::AddressSpace::Uniform => {
                    ubo_bytes += (*columns as u32) * (*rows as u32) * (scalar.width as u32);
                }
                _ => {}
            }
        }
        assert_eq!(
            tus, 4,
            "refraction_glass.wgsl must use exactly 4/14 WebGL2 TUs"
        );
        assert!(ubo_bytes <= 16 * 1024);
    }
}
