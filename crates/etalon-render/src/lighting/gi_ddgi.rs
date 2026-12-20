//! DDGI 3D octahedral probe volume, Hi-Z SSR, and RT Surfel GI GPU uniform contracts (WP-SOTA-15).
//!
//! Copyright (c) 2026 Timothy Charles Holborn — CC BY-NC-ND 4.0.

use bytemuck::{Pod, Zeroable};

/// Default DDGI octahedral irradiance interior texels per probe (`8x8`, `+2` border = `10x10`).
pub const DDGI_IRR_INTERIOR: u32 = 8;
pub const DDGI_IRR_STRIDE: u32 = DDGI_IRR_INTERIOR + 2;
/// Default DDGI octahedral Chebyshev visibility interior texels per probe (`16x16`, `+2` border = `18x18`).
pub const DDGI_VIS_INTERIOR: u32 = 16;
pub const DDGI_VIS_STRIDE: u32 = DDGI_VIS_INTERIOR + 2;
/// Rays traced per probe per frame (spherical Fibonacci distribution, 1 workgroup per probe).
pub const DDGI_RAYS_PER_PROBE: u32 = 128;
/// World-space spatial-hash surfel cache size for H4/H5 RT Surfel GI.
pub const RT_SURFEL_BUCKET_COUNT: u32 = 16_384;

/// 3D probe grid dimensions and atlas geometry for a single packed `Rgba16Float` DDGI atlas.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DdgiGridConfig {
    pub grid_x: u32,
    pub grid_y: u32,
    pub grid_z: u32,
    pub rays_per_probe: u32,
}

impl Default for DdgiGridConfig {
    fn default() -> Self {
        Self {
            grid_x: 6,
            grid_y: 6,
            grid_z: 6,
            rays_per_probe: DDGI_RAYS_PER_PROBE,
        }
    }
}

/// Guard rows + 128x128 GGX split-sum BRDF LUT packed in Band 2 of the shared Rgba16Float atlas
/// so `mesh.wgsl` consumes zero extra WebGL2 texture units (strictly 14/14 TUs including SSBO).
pub const DDGI_BRDF_GUARD_ROWS: u32 = 2;
pub const DDGI_BRDF_LUT_DIM: u32 = 128;

impl DdgiGridConfig {
    pub const fn total_probes(&self) -> u32 {
        self.grid_x * self.grid_y * self.grid_z
    }

    pub const fn probe_cols(&self) -> u32 {
        self.grid_x * self.grid_z
    }

    pub const fn irr_band_height(&self) -> u32 {
        self.grid_y * DDGI_IRR_STRIDE
    }

    pub const fn vis_band_height(&self) -> u32 {
        self.grid_y * DDGI_VIS_STRIDE
    }

    pub const fn brdf_lut_y_offset(&self) -> u32 {
        self.irr_band_height() + self.vis_band_height() + DDGI_BRDF_GUARD_ROWS
    }

    /// Packed 2D `Rgba16Float` atlas dimensions `(width, height)`.
    /// Band 0: octahedral irradiance (`10x10` per probe); Band 1: Chebyshev visibility (`18x18` per probe);
    /// Band 2: exact `128x128` GGX split-sum BRDF LUT (zero extra WebGL2 texture units!).
    pub const fn atlas_dimensions(&self) -> (u32, u32) {
        let w = self.probe_cols() * DDGI_VIS_STRIDE;
        let w_final = if w < DDGI_BRDF_LUT_DIM {
            DDGI_BRDF_LUT_DIM
        } else {
            w
        };
        let h = self.brdf_lut_y_offset() + DDGI_BRDF_LUT_DIM;
        (w_final, h)
    }
}

/// 96-byte uniform bound at `@group(0) @binding(17)` in `mesh.wgsl` (and in DDGI compute passes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct DdgiVolumeUniform {
    /// `xyz = world origin of probe (0,0,0)`, `w = 1.0` when active else `0.0`.
    pub origin_enabled: [f32; 4],
    /// `xyz = probe spacing in world metres`, `w = normal surface bias`.
    pub spacing_bias: [f32; 4],
    /// `x = grid_x`, `y = grid_y`, `z = grid_z`, `w = frame_index`.
    pub grid_counts: [u32; 4],
    /// `x = atlas_w`, `y = atlas_h`, `z = irr_band_h`, `w = view surface bias`.
    pub atlas_dims: [f32; 4],
    /// `[irr_interior=8, irr_stride=10, vis_interior=16, vis_stride=18]`.
    pub probe_texels: [f32; 4],
    /// `[hysteresis, irradiance_gamma=5.0, max_ray_dist, gi_intensity]`.
    pub params: [f32; 4],
}

const _: [(); 96] = [(); std::mem::size_of::<DdgiVolumeUniform>()];

impl DdgiVolumeUniform {
    pub fn disabled(cfg: DdgiGridConfig) -> Self {
        let (aw, ah) = cfg.atlas_dimensions();
        Self {
            origin_enabled: [0.0, 0.0, 0.0, 0.0],
            spacing_bias: [1.0, 1.0, 1.0, 0.04],
            grid_counts: [cfg.grid_x, cfg.grid_y, cfg.grid_z, 0],
            atlas_dims: [aw as f32, ah as f32, cfg.irr_band_height() as f32, 0.08],
            probe_texels: [
                DDGI_IRR_INTERIOR as f32,
                DDGI_IRR_STRIDE as f32,
                DDGI_VIS_INTERIOR as f32,
                DDGI_VIS_STRIDE as f32,
            ],
            params: [0.0, 5.0, 20.0, 1.0],
        }
    }

    /// Fit the 3D probe volume cleanly inside/around `[scene_min, scene_max]` with slight inset
    /// so probes sit cleanly inside enclosed rooms (like Cornell boxes) while covering open scenes.
    pub fn fit_scene_bounds(
        cfg: DdgiGridConfig,
        scene_min: [f32; 3],
        scene_max: [f32; 3],
        frame_index: u32,
        hysteresis: f32,
    ) -> Self {
        let mut origin = [0.0f32; 3];
        let mut spacing = [1.0f32; 3];
        let counts = [cfg.grid_x, cfg.grid_y, cfg.grid_z];
        let mut max_extent = 1.0f32;
        for a in 0..3 {
            let lo = scene_min[a];
            let hi = scene_max[a];
            let span = (hi - lo).max(0.5);
            max_extent = max_extent.max(span);
            let step = span / (counts[a].max(2) as f32);
            let inset = (step * 0.45).min(span * 0.12);
            let inner_span = (span - 2.0 * inset).max(0.25);
            origin[a] = lo + inset;
            spacing[a] = inner_span / ((counts[a].max(2) - 1) as f32);
        }
        let min_step = spacing[0].min(spacing[1]).min(spacing[2]).max(0.05);
        let (aw, ah) = cfg.atlas_dimensions();
        Self {
            origin_enabled: [origin[0], origin[1], origin[2], 1.0],
            spacing_bias: [
                spacing[0],
                spacing[1],
                spacing[2],
                (min_step * 0.22).clamp(0.025, 0.26),
            ],
            grid_counts: [cfg.grid_x, cfg.grid_y, cfg.grid_z, frame_index],
            atlas_dims: [
                aw as f32,
                ah as f32,
                cfg.irr_band_height() as f32,
                (min_step * 0.30).clamp(0.04, 0.36),
            ],
            probe_texels: [
                DDGI_IRR_INTERIOR as f32,
                DDGI_IRR_STRIDE as f32,
                DDGI_VIS_INTERIOR as f32,
                DDGI_VIS_STRIDE as f32,
            ],
            params: [hysteresis, 5.0, (max_extent * 2.5).max(8.0), 1.0],
        }
    }
}

/// 64-byte uniform passed to `ddgi_trace.wgsl` with sun, sky, and BVH counts.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct DdgiTraceParamsGpu {
    /// `xyz = unit sun direction`, `w = sun intensity`.
    pub sun_dir_intensity: [f32; 4],
    /// `rgb = sky miss fallback / clear color`, `w = sky_enabled` (`1.0` or `0.0`).
    pub sky_color_enabled: [f32; 4],
    /// `x = bvh_node_count`, `y = bvh_tri_count`, `z = rays_per_probe`, `w = frame_seed`.
    pub counts: [u32; 4],
    /// `x = bounce_gain`, `y = ambient_intensity`, `z = light_count`, `w = 0`.
    pub lighting: [f32; 4],
}

const _: [(); 64] = [(); std::mem::size_of::<DdgiTraceParamsGpu>()];

/// 176-byte uniform for `ssr_hiz.wgsl` (Hierarchical-Z Screen-Space Reflections).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct SsrUniformGpu {
    pub view_proj: [[f32; 4]; 4],
    pub inv_view_proj: [[f32; 4]; 4],
    /// `xyz = camera eye world pos`, `w = hzb_max_mip`.
    pub eye_and_mip: [f32; 4],
    /// `x = width`, `y = height`, `z = max_roughness`, `w = thickness`.
    pub viewport_and_params: [f32; 4],
    /// `x = max_steps`, `y = ibl_spec_gain`, `z = intensity`, `w = enabled`.
    pub march_params: [f32; 4],
}

const _: [(); 176] = [(); std::mem::size_of::<SsrUniformGpu>()];

/// 224-byte uniform for `rt_bvh_gi.wgsl` and `rt_ray_query_gi.wgsl` (H4/H5 RT Reflections,
/// RT Soft Shadows & World-Space RT Surfel GI).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct RtGiUniformGpu {
    pub view_proj: [[f32; 4]; 4],
    pub inv_view_proj: [[f32; 4]; 4],
    /// `xyz = camera eye world pos`, `w = frame_index as f32`.
    pub eye_and_frame: [f32; 4],
    /// `xyz = unit sun dir`, `w = sun_intensity`.
    pub sun_dir_intensity: [f32; 4],
    /// `x = width`, `y = height`, `z = max_roughness`, `w = surfel_cell_size`.
    pub viewport_and_surfel: [f32; 4],
    /// `x = bvh_node_count`, `y = bvh_tri_count`, `z = surfel_bucket_count`, `w = light_count`.
    pub counts: [u32; 4],
    /// `x = rt_refl_strength`, `y = rt_shadow_cone_rad`, `z = rt_surfel_strength`, `w = sky_enabled`.
    pub weights: [f32; 4],
    /// `rgb = sky/clear fallback color`, `w = ambient_intensity`.
    pub sky_and_ambient: [f32; 4],
}

const _: [(); 224] = [(); std::mem::size_of::<RtGiUniformGpu>()];

/// 32-byte atomic fixed-point world-space spatial-hash surfel cache record (`RT_SURFEL_BUCKET_COUNT` entries).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct RtSurfelBucketGpu {
    /// `[r_fp, g_fp, b_fp, sample_count]` accumulated atomically with fixed-point scale 1024.
    pub irradiance_fp_count: [u32; 4],
    /// `x = hash_tag`, `y = last_frame`, `z = reserved0`, `w = reserved1`.
    pub tag_frame: [u32; 4],
}

const _: [(); 32] = [(); std::mem::size_of::<RtSurfelBucketGpu>()];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ddgi_atlas_layout_and_bounds_fit_are_deterministic() {
        let cfg = DdgiGridConfig::default();
        assert_eq!(cfg.total_probes(), 216);
        let (aw, ah) = cfg.atlas_dimensions();
        assert_eq!(aw, 36 * 18);
        assert_eq!(
            ah,
            6 * 10 + 6 * 18 + DDGI_BRDF_GUARD_ROWS + DDGI_BRDF_LUT_DIM
        );
        let u = DdgiVolumeUniform::fit_scene_bounds(cfg, [-1.1; 3], [1.1; 3], 1, 0.5);
        assert_eq!(u.origin_enabled[3], 1.0);
        assert!(u.origin_enabled[0] > -1.1 && u.origin_enabled[0] < -0.8);
        let last_x = u.origin_enabled[0] + u.spacing_bias[0] * (cfg.grid_x - 1) as f32;
        assert!(last_x < 1.1 && last_x > 0.8);
    }
}
