/// Active GPU compute pipeline owner for Continuous Multi-Scale Foliage LOD (`FOLIAGE_LOD_WGSL`).
pub struct FoliageLodPipelineGpu {
    pub pipeline: etalon::ComputePipeline,
    pub bind_group_layout: etalon::BindGroupLayout,
}

impl FoliageLodPipelineGpu {
    pub fn new(device: &etalon::Device) -> Self {
        let shader = device.create_shader_module(etalon::ShaderModuleDescriptor {
            label: Some("qualia_foliage_lod_wgsl"),
            source: etalon::ShaderSource::Wgsl(include_str!("../shaders/foliage_lod.wgsl").into()),
        });

        let bind_group_layout =
            device.create_bind_group_layout(&etalon::BindGroupLayoutDescriptor {
                label: Some("qualia_foliage_lod_bgl"),
                entries: &[
                    etalon::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: etalon::ShaderStages::COMPUTE,
                        ty: etalon::BindingType::Buffer {
                            ty: etalon::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    etalon::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: etalon::ShaderStages::COMPUTE,
                        ty: etalon::BindingType::Buffer {
                            ty: etalon::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    etalon::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: etalon::ShaderStages::COMPUTE,
                        ty: etalon::BindingType::Buffer {
                            ty: etalon::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    etalon::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: etalon::ShaderStages::COMPUTE,
                        ty: etalon::BindingType::Buffer {
                            ty: etalon::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });

        let layout = device.create_pipeline_layout(&etalon::PipelineLayoutDescriptor {
            label: Some("qualia_foliage_lod_pl"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let pipeline = device.create_compute_pipeline(&etalon::ComputePipelineDescriptor {
            label: Some("qualia_foliage_lod_pipeline"),
            layout: Some(&layout),
            module: &shader,
            entry_point: Some("foliage_cull_and_generate"),
            compilation_options: Default::default(),
            cache: None,
        });

        Self {
            pipeline,
            bind_group_layout,
        }
    }
}

/// 64-byte Inherent Optical Properties (IOP) descriptor mirroring `DielectricVolumeIop` in `HYDROLOGIC_OPTICS_WGSL`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct DielectricVolumeIopGpu {
    pub ior_spectrum: [f32; 3],
    pub _pad0: f32,
    pub absorption_coeff: [f32; 3],
    pub _pad1: f32,
    pub rayleigh_scattering: [f32; 3],
    pub _pad2: f32,
    pub mie_scattering: [f32; 4],
}

const _: [(); 64] = [(); std::mem::size_of::<DielectricVolumeIopGpu>()];

impl DielectricVolumeIopGpu {
    /// Evaluates Beer-Lambert transmittance $T(d) = \exp(-(a + b_r + b_m) d)$ with zero heap allocations.
    #[inline]
    pub fn beer_lambert_transmittance(&self, distance_m: f32) -> [f32; 3] {
        let d = distance_m.max(0.0);
        [
            (-((self.absorption_coeff[0] + self.rayleigh_scattering[0] + self.mie_scattering[0])
                * d))
                .exp(),
            (-((self.absorption_coeff[1] + self.rayleigh_scattering[1] + self.mie_scattering[1])
                * d))
                .exp(),
            (-((self.absorption_coeff[2] + self.rayleigh_scattering[2] + self.mie_scattering[2])
                * d))
                .exp(),
        ]
    }
}

pub use crate::geo_viewport::vegetation_effects::{
    query_emf_canopy_acoustic_rustle, query_emf_lidar_waveform_return,
    query_emf_rf_vegetation_attenuation_db, query_emf_swir_fire_ignition_coupling,
    EmfCanopyBiophysicsParams, LidarDualWaveformReturn, SwirFireIgnitionCoupling,
};

pub const CANOPY_SHADOW_BASE_CELL_SPACING_M: f32 = 8.0;
pub const CANOPY_SHADOW_MAX_MIP_LEVELS: usize = 6;
pub const CANOPY_SHADOW_8KM_SECTOR_EXTENT_M: f32 = 8_192.0;
pub const CANOPY_SHADOW_DEFAULT_BASE_DIM: u32 = 64;
pub const CANOPY_SHADOW_DEFAULT_CELL_CAPACITY: usize = 5_464;
pub const CANOPY_SHADOW_8KM_BASE_DIM: u32 = 1024;
pub const CANOPY_SHADOW_8KM_CELL_CAPACITY: usize = 1_397_760;

/// Tier C WebGL2 `2048 x 2048` 2-cascade shadow map configuration with reverse-Z / `EXT_clip_control` support.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WebGl2ShadowCascadeFallbackConfig {
    pub resolution: u32,
    pub cascade_count: u32,
    pub reverse_z: bool,
    pub ext_clip_control_zero_to_one: bool,
    pub split_distance_m: f32,
    pub far_distance_m: f32,
    pub receiver_bias: f32,
}

impl Default for WebGl2ShadowCascadeFallbackConfig {
    #[inline]
    fn default() -> Self {
        Self::webgl2_default()
    }
}

impl WebGl2ShadowCascadeFallbackConfig {
    #[inline]
    pub const fn webgl2_default() -> Self {
        Self {
            resolution: 2048,
            cascade_count: 2,
            reverse_z: true,
            ext_clip_control_zero_to_one: true,
            split_distance_m: 32.0,
            far_distance_m: 250.0,
            receiver_bias: 0.0015,
        }
    }

    #[inline]
    pub const fn for_downlevel_flags(downlevel_flags: etalon_types::DownlevelFlags) -> Self {
        let zero_to_one =
            downlevel_flags.contains(etalon_types::DownlevelFlags::CLIP_CONTROL_ZERO_TO_ONE);
        Self {
            resolution: 2048,
            cascade_count: 2,
            reverse_z: zero_to_one,
            ext_clip_control_zero_to_one: zero_to_one,
            split_distance_m: 32.0,
            far_distance_m: 250.0,
            receiver_bias: 0.0015,
        }
    }

    #[inline]
    pub const fn clip_depth_clear_value(&self) -> f32 {
        if self.reverse_z {
            0.0
        } else {
            1.0
        }
    }

    #[inline]
    pub const fn requires_negative_one_to_one_remap(&self) -> bool {
        !self.ext_clip_control_zero_to_one
    }

    #[inline]
    pub const fn total_shadow_map_bytes(&self) -> u64 {
        (self.resolution as u64) * (self.resolution as u64) * 4 * (self.cascade_count as u64)
    }
}

/// 16-byte GPU-aligned 2.5D canopy cell storing top elevation and optical extinction (`LAI`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct CanopyShadowCell {
    pub top_elevation_m: f32,
    pub base_elevation_m: f32,
    pub optical_lai: f32,
    pub clumping_omega: f32,
}

const _: [(); 16] = [(); std::mem::size_of::<CanopyShadowCell>()];

impl Default for CanopyShadowCell {
    #[inline]
    fn default() -> Self {
        Self {
            top_elevation_m: 0.0,
            base_elevation_m: 0.0,
            optical_lai: 0.0,
            clumping_omega: 0.85,
        }
    }
}

impl CanopyShadowCell {
    #[inline]
    pub const fn new(top_elevation_m: f32, optical_lai: f32) -> Self {
        Self {
            top_elevation_m,
            base_elevation_m: 0.0,
            optical_lai,
            clumping_omega: 0.85,
        }
    }

    #[inline]
    pub const fn with_base(
        base_elevation_m: f32,
        top_elevation_m: f32,
        optical_lai: f32,
        clumping_omega: f32,
    ) -> Self {
        Self {
            top_elevation_m,
            base_elevation_m,
            optical_lai,
            clumping_omega,
        }
    }
}

/// Configuration for a 2.5D canopy height-pyramid impostor shadow field and Tier C WebGL2 cascade fallback.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CanopyShadowPyramidDesc {
    pub origin_xz: [f32; 2],
    pub base_cell_spacing_m: f32,
    pub base_width: u32,
    pub base_height: u32,
    pub mip_levels: u32,
    pub extinction_kappa: f32,
    pub max_march_distance_m: f32,
    pub webgl2_fallback: WebGl2ShadowCascadeFallbackConfig,
}

impl Default for CanopyShadowPyramidDesc {
    #[inline]
    fn default() -> Self {
        Self {
            origin_xz: [0.0, 0.0],
            base_cell_spacing_m: CANOPY_SHADOW_BASE_CELL_SPACING_M,
            base_width: CANOPY_SHADOW_DEFAULT_BASE_DIM,
            base_height: CANOPY_SHADOW_DEFAULT_BASE_DIM,
            mip_levels: CANOPY_SHADOW_MAX_MIP_LEVELS as u32,
            extinction_kappa: 0.5,
            max_march_distance_m: CANOPY_SHADOW_8KM_SECTOR_EXTENT_M,
            webgl2_fallback: WebGl2ShadowCascadeFallbackConfig::webgl2_default(),
        }
    }
}

impl CanopyShadowPyramidDesc {
    /// Descriptor covering a full `8 km x 8 km` landscape sector (`1024 x 1024` at `8.0 m` spacing, 6 mips).
    #[inline]
    pub const fn landscape_8km(origin_xz: [f32; 2]) -> Self {
        Self {
            origin_xz,
            base_cell_spacing_m: CANOPY_SHADOW_BASE_CELL_SPACING_M,
            base_width: CANOPY_SHADOW_8KM_BASE_DIM,
            base_height: CANOPY_SHADOW_8KM_BASE_DIM,
            mip_levels: CANOPY_SHADOW_MAX_MIP_LEVELS as u32,
            extinction_kappa: 0.5,
            max_march_distance_m: CANOPY_SHADOW_8KM_SECTOR_EXTENT_M,
            webgl2_fallback: WebGl2ShadowCascadeFallbackConfig::webgl2_default(),
        }
    }

    #[inline]
    pub fn world_extent_m(&self) -> [f32; 2] {
        let spacing = self.base_cell_spacing_m.max(0.5);
        [
            self.base_width as f32 * spacing,
            self.base_height as f32 * spacing,
        ]
    }

    #[inline]
    pub fn mip_cell_spacing_m(&self, mip: usize) -> f32 {
        let shift = mip.min(CANOPY_SHADOW_MAX_MIP_LEVELS - 1) as u32;
        self.base_cell_spacing_m.max(0.5) * ((1u32 << shift) as f32)
    }

    #[inline]
    pub fn required_total_cells(&self) -> Option<usize> {
        compute_mip_layout(
            self.base_width,
            self.base_height,
            self.mip_levels,
            usize::MAX,
        )
        .map(|(_, _, _, total)| total)
    }
}

fn compute_mip_layout(
    base_width: u32,
    base_height: u32,
    mip_levels: u32,
    max_cells: usize,
) -> Option<(
    [usize; CANOPY_SHADOW_MAX_MIP_LEVELS],
    [(u32, u32); CANOPY_SHADOW_MAX_MIP_LEVELS],
    usize,
    usize,
)> {
    if base_width == 0 || base_height == 0 || mip_levels == 0 {
        return None;
    }
    let target_levels = (mip_levels as usize).clamp(1, CANOPY_SHADOW_MAX_MIP_LEVELS);
    let mut offsets = [0usize; CANOPY_SHADOW_MAX_MIP_LEVELS];
    let mut dims = [(0u32, 0u32); CANOPY_SHADOW_MAX_MIP_LEVELS];
    let mut cursor = 0usize;
    let mut w = base_width;
    let mut h = base_height;
    let mut count = 0usize;

    for m in 0..target_levels {
        let len = (w as usize).checked_mul(h as usize)?;
        let next = cursor.checked_add(len)?;
        if next > max_cells {
            return None;
        }
        offsets[m] = cursor;
        dims[m] = (w, h);
        cursor = next;
        count = m + 1;
        if w == 1 && h == 1 {
            break;
        }
        w = (w / 2).max(1);
        h = (h / 2).max(1);
    }

    Some((offsets, dims, count, cursor))
}

fn rebuild_mip_chain_slice(
    cells: &mut [CanopyShadowCell],
    offsets: &[usize; CANOPY_SHADOW_MAX_MIP_LEVELS],
    dims: &[(u32, u32); CANOPY_SHADOW_MAX_MIP_LEVELS],
    mip_count: usize,
) {
    for m in 1..mip_count {
        let (prev_w, prev_h) = dims[m - 1];
        let prev_off = offsets[m - 1];
        let (next_w, next_h) = dims[m];
        let next_off = offsets[m];

        for z in 0..next_h {
            let sz0 = (z * 2).min(prev_h - 1);
            let sz1 = (z * 2 + 1).min(prev_h - 1);
            for x in 0..next_w {
                let sx0 = (x * 2).min(prev_w - 1);
                let sx1 = (x * 2 + 1).min(prev_w - 1);

                let c00 = cells[prev_off + (sz0 * prev_w + sx0) as usize];
                let c10 = cells[prev_off + (sz0 * prev_w + sx1) as usize];
                let c01 = cells[prev_off + (sz1 * prev_w + sx0) as usize];
                let c11 = cells[prev_off + (sz1 * prev_w + sx1) as usize];

                let top_elevation_m = c00
                    .top_elevation_m
                    .max(c10.top_elevation_m)
                    .max(c01.top_elevation_m)
                    .max(c11.top_elevation_m);
                let base_elevation_m = c00
                    .base_elevation_m
                    .min(c10.base_elevation_m)
                    .min(c01.base_elevation_m)
                    .min(c11.base_elevation_m);
                let optical_lai =
                    0.25 * (c00.optical_lai + c10.optical_lai + c01.optical_lai + c11.optical_lai);
                let clumping_omega = 0.25
                    * (c00.clumping_omega
                        + c10.clumping_omega
                        + c01.clumping_omega
                        + c11.clumping_omega);

                cells[next_off + (z * next_w + x) as usize] = CanopyShadowCell {
                    top_elevation_m,
                    base_elevation_m,
                    optical_lai,
                    clumping_omega,
                };
            }
        }
    }
}

/// Borrowed zero-heap view over a 2.5D canopy height and optical extinction mip pyramid.
#[derive(Clone, Copy, Debug)]
pub struct CanopyHeightShadowPyramidView<'a> {
    pub desc: CanopyShadowPyramidDesc,
    pub cells: &'a [CanopyShadowCell],
    pub mip_offsets: [usize; CANOPY_SHADOW_MAX_MIP_LEVELS],
    pub mip_dims: [(u32, u32); CANOPY_SHADOW_MAX_MIP_LEVELS],
    pub mip_count: usize,
}

impl<'a> CanopyHeightShadowPyramidView<'a> {
    /// Builds a `max`-reduced canopy height pyramid from `mip0` directly into `out_cells` (`HotZeroHeap`).
    pub fn build_into(
        desc: CanopyShadowPyramidDesc,
        mip0: &[CanopyShadowCell],
        out_cells: &'a mut [CanopyShadowCell],
    ) -> Option<Self> {
        let base_len = (desc.base_width as usize).checked_mul(desc.base_height as usize)?;
        if mip0.len() < base_len {
            return None;
        }
        let (mip_offsets, mip_dims, mip_count, _) = compute_mip_layout(
            desc.base_width,
            desc.base_height,
            desc.mip_levels,
            out_cells.len(),
        )?;
        out_cells[..base_len].copy_from_slice(&mip0[..base_len]);
        rebuild_mip_chain_slice(out_cells, &mip_offsets, &mip_dims, mip_count);
        Some(Self {
            desc,
            cells: out_cells,
            mip_offsets,
            mip_dims,
            mip_count,
        })
    }

    #[inline]
    pub fn sample_mip(&self, mip: usize, x: u32, z: u32) -> CanopyShadowCell {
        if self.mip_count == 0 || self.cells.is_empty() {
            return CanopyShadowCell::default();
        }
        let m = mip.min(self.mip_count - 1);
        let (w, h) = self.mip_dims[m];
        if w == 0 || h == 0 {
            return CanopyShadowCell::default();
        }
        let cx = x.min(w - 1);
        let cz = z.min(h - 1);
        let idx = self.mip_offsets[m] + (cz * w + cx) as usize;
        self.cells.get(idx).copied().unwrap_or_default()
    }
}

/// Zero-heap bounded 2.5D canopy top-elevation and optical-extinction (`LAI`) mip pyramid
/// with fixed default stack capacity (`CANOPY_SHADOW_DEFAULT_CELL_CAPACITY`).
pub type CanopyHeightShadowPyramid =
    CanopyHeightShadowPyramidSized<CANOPY_SHADOW_DEFAULT_CELL_CAPACITY>;

/// Zero-heap bounded 2.5D canopy top-elevation and optical-extinction (`LAI`) mip pyramid
/// parameterized by fixed storage capacity `MAX_CELLS`.
#[derive(Clone, Copy, Debug)]
pub struct CanopyHeightShadowPyramidSized<const MAX_CELLS: usize> {
    pub desc: CanopyShadowPyramidDesc,
    pub cells: [CanopyShadowCell; MAX_CELLS],
    pub mip_offsets: [usize; CANOPY_SHADOW_MAX_MIP_LEVELS],
    pub mip_dims: [(u32, u32); CANOPY_SHADOW_MAX_MIP_LEVELS],
    pub mip_count: usize,
    pub total_cells: usize,
}

impl Default for CanopyHeightShadowPyramidSized<CANOPY_SHADOW_DEFAULT_CELL_CAPACITY> {
    fn default() -> Self {
        Self::new(CanopyShadowPyramidDesc::default())
    }
}

impl<const MAX_CELLS: usize> CanopyHeightShadowPyramidSized<MAX_CELLS> {
    /// Attempts to allocate a bounded canopy height pyramid inside fixed capacity `MAX_CELLS`.
    pub fn try_new(desc: CanopyShadowPyramidDesc) -> Option<Self> {
        let (mip_offsets, mip_dims, mip_count, total_cells) = compute_mip_layout(
            desc.base_width,
            desc.base_height,
            desc.mip_levels,
            MAX_CELLS,
        )?;
        Some(Self {
            desc,
            cells: [CanopyShadowCell::default(); MAX_CELLS],
            mip_offsets,
            mip_dims,
            mip_count,
            total_cells,
        })
    }

    pub fn new(desc: CanopyShadowPyramidDesc) -> Self {
        Self::try_new(desc)
            .expect("CanopyHeightShadowPyramid descriptor exceeds fixed MAX_CELLS capacity")
    }

    #[inline]
    pub fn set_base_cell(&mut self, x: u32, z: u32, cell: CanopyShadowCell) {
        if self.mip_count == 0 {
            return;
        }
        let (w, h) = self.mip_dims[0];
        if x < w && z < h {
            self.cells[self.mip_offsets[0] + (z * w + x) as usize] = cell;
        }
    }

    pub fn fill_rect_mip0(
        &mut self,
        min_x: u32,
        min_z: u32,
        max_x: u32,
        max_z: u32,
        cell: CanopyShadowCell,
    ) {
        if self.mip_count == 0 {
            return;
        }
        let (w, h) = self.mip_dims[0];
        let x0 = min_x.min(w);
        let z0 = min_z.min(h);
        let x1 = max_x.min(w);
        let z1 = max_z.min(h);
        let off = self.mip_offsets[0];
        for z in z0..z1 {
            for x in x0..x1 {
                self.cells[off + (z * w + x) as usize] = cell;
            }
        }
    }

    pub fn rebuild_mips(&mut self) {
        rebuild_mip_chain_slice(
            &mut self.cells[..self.total_cells],
            &self.mip_offsets,
            &self.mip_dims,
            self.mip_count,
        );
    }

    #[inline]
    pub fn sample_mip(&self, mip: usize, x: u32, z: u32) -> CanopyShadowCell {
        self.as_view().sample_mip(mip, x, z)
    }

    #[inline]
    pub fn as_view(&self) -> CanopyHeightShadowPyramidView<'_> {
        CanopyHeightShadowPyramidView {
            desc: self.desc,
            cells: &self.cells[..self.total_cells],
            mip_offsets: self.mip_offsets,
            mip_dims: self.mip_dims,
            mip_count: self.mip_count,
        }
    }
}

#[inline]
fn dda_cell_exit_dist(
    lx: f32,
    lz: f32,
    cx: u32,
    cz: u32,
    cell_size_x: f32,
    cell_size_z: f32,
    dx: f32,
    dz: f32,
) -> f32 {
    let tx = if dx > 1e-6 {
        (((cx + 1) as f32 * cell_size_x - lx) / dx).max(1e-4)
    } else if dx < -1e-6 {
        ((lx - cx as f32 * cell_size_x) / (-dx)).max(1e-4)
    } else {
        f32::INFINITY
    };
    let tz = if dz > 1e-6 {
        (((cz + 1) as f32 * cell_size_z - lz) / dz).max(1e-4)
    } else if dz < -1e-6 {
        ((lz - cz as f32 * cell_size_z) / (-dz)).max(1e-4)
    } else {
        f32::INFINITY
    };
    tx.min(tz)
}

/// Hierarchically marches along `sun_dir` across `8 m -> 64 m` mip cells of a borrowed canopy pyramid,
/// accumulating Beer-Lambert canopy self-shadowing transmittance $T_{\text{shadow}} \in [0, 1]$.
pub fn march_canopy_sun_shadow_transmittance_view(
    view: &CanopyHeightShadowPyramidView<'_>,
    world_pos: [f32; 3],
    sun_dir: [f32; 3],
    max_steps: u32,
) -> f32 {
    if !world_pos.iter().all(|v| v.is_finite()) || !sun_dir.iter().all(|v| v.is_finite()) {
        return 1.0;
    }
    let dir_len =
        (sun_dir[0] * sun_dir[0] + sun_dir[1] * sun_dir[1] + sun_dir[2] * sun_dir[2]).sqrt();
    if dir_len <= 1e-6 || !dir_len.is_finite() {
        return 1.0;
    }
    let dir = [
        sun_dir[0] / dir_len,
        sun_dir[1] / dir_len,
        sun_dir[2] / dir_len,
    ];
    if dir[1] <= 1e-4 {
        return 0.0;
    }
    if max_steps == 0 || view.mip_count == 0 {
        return 1.0;
    }

    let base_spacing = view.desc.base_cell_spacing_m.max(0.5);
    let extent_x = view.desc.base_width as f32 * base_spacing;
    let extent_z = view.desc.base_height as f32 * base_spacing;
    if extent_x <= 0.0 || extent_z <= 0.0 {
        return 1.0;
    }

    let max_march_dist = view.desc.max_march_distance_m.max(base_spacing);
    let extinction_kappa = view.desc.extinction_kappa.max(0.0);
    let max_mip = view.mip_count - 1;
    let finest_far_cap = max_mip.min(3);

    let mut s = 0.0f32;
    let mut mip = 0usize;
    let mut optical_depth = 0.0f32;

    for _ in 0..max_steps {
        if s >= max_march_dist || optical_depth >= 12.0 {
            break;
        }
        let px = world_pos[0] + dir[0] * s;
        let py = world_pos[1] + dir[1] * s;
        let pz = world_pos[2] + dir[2] * s;

        let lx = px - view.desc.origin_xz[0];
        let lz = pz - view.desc.origin_xz[1];
        if lx < 0.0 || lx >= extent_x || lz < 0.0 || lz >= extent_z {
            break;
        }

        let base_mip = if s < 4.0 * base_spacing {
            0
        } else if s < 12.0 * base_spacing {
            1
        } else if s < 28.0 * base_spacing {
            2
        } else {
            3
        }
        .min(finest_far_cap);

        mip = mip.max(base_mip).min(max_mip);

        // Descend coarse mips when the ray intersects a conservative max-height cell.
        while mip > base_mip {
            let (mw, mh) = view.mip_dims[mip];
            let csx = extent_x / (mw as f32);
            let csz = extent_z / (mh as f32);
            let cx = ((lx / csx).floor() as i32).clamp(0, mw as i32 - 1) as u32;
            let cz = ((lz / csz).floor() as i32).clamp(0, mh as i32 - 1) as u32;
            if py < view.sample_mip(mip, cx, cz).top_elevation_m {
                mip -= 1;
            } else {
                break;
            }
        }

        let (mw, mh) = view.mip_dims[mip];
        let cell_size_x = extent_x / (mw as f32);
        let cell_size_z = extent_z / (mh as f32);
        let cx = ((lx / cell_size_x).floor() as i32).clamp(0, mw as i32 - 1) as u32;
        let cz = ((lz / cell_size_z).floor() as i32).clamp(0, mh as i32 - 1) as u32;
        let cell = view.sample_mip(mip, cx, cz);

        let ds_horiz = dda_cell_exit_dist(lx, lz, cx, cz, cell_size_x, cell_size_z, dir[0], dir[2]);

        if py >= cell.top_elevation_m {
            if !ds_horiz.is_finite() {
                break;
            }
            s += ds_horiz + 1e-3 * base_spacing;
            mip = (mip + 1).min(max_mip);
            continue;
        }

        let ds_top = ((cell.top_elevation_m - py) / dir[1]).max(0.0);
        let ds_step = ds_horiz.min(ds_top);

        let y_enter = py.max(cell.base_elevation_m);
        let y_exit = (py + ds_step * dir[1]).min(cell.top_elevation_m);
        let overlap_y = (y_exit - y_enter).max(0.0);
        if overlap_y > 0.0 && cell.optical_lai > 0.0 {
            let thickness = (cell.top_elevation_m - cell.base_elevation_m).max(1.0);
            let ds_active = overlap_y / dir[1];
            let kappa =
                (extinction_kappa * cell.clumping_omega.clamp(0.05, 1.5) * cell.optical_lai)
                    / thickness;
            optical_depth += kappa * ds_active;
        }

        if ds_top <= ds_horiz {
            s += ds_top + 1e-3;
        } else {
            s += ds_horiz + 1e-3 * base_spacing;
        }
    }

    (-optical_depth).exp().clamp(0.0, 1.0)
}

/// Hierarchically marches along `sun_dir` across `8 m -> 64 m` mip cells of a bounded canopy pyramid,
/// accumulating Beer-Lambert canopy self-shadowing transmittance $T_{\text{shadow}} \in [0, 1]$.
#[inline]
pub fn march_canopy_sun_shadow_transmittance<const MAX_CELLS: usize>(
    pyramid: &CanopyHeightShadowPyramidSized<MAX_CELLS>,
    world_pos: [f32; 3],
    sun_dir: [f32; 3],
    max_steps: u32,
) -> f32 {
    march_canopy_sun_shadow_transmittance_view(&pyramid.as_view(), world_pos, sun_dir, max_steps)
}

/// Spectral Geometric-Optical (`exp(-x)`) canopy radiative transfer parameters (`HotZeroHeap`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct SpectralCanopyGoParams {
    pub lai: f32,
    pub clumping_omega: f32,
    pub g_projection: f32,
    pub chlorophyll_ug_cm2: f32,
    pub ewt_g_cm2: f32,
    pub lma_g_cm2: f32,
    pub omega_par_override: f32,
    pub omega_nir_override: f32,
}

const _: [(); 32] = [(); std::mem::size_of::<SpectralCanopyGoParams>()];

impl Default for SpectralCanopyGoParams {
    #[inline]
    fn default() -> Self {
        Self {
            lai: 4.5,
            clumping_omega: 0.85,
            g_projection: 0.5,
            chlorophyll_ug_cm2: 45.0,
            ewt_g_cm2: 0.015,
            lma_g_cm2: 0.010,
            omega_par_override: 0.0,
            omega_nir_override: 0.0,
        }
    }
}

/// Spectral Geometric-Optical canopy gap probability and PAR / NIR / SWIR multiple-scattering transmittances.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct SpectralCanopyGoResult {
    pub p_gap: f32,
    pub t_par: f32,
    pub t_nir: f32,
    pub t_swir: f32,
    pub omega_par: f32,
    pub omega_nir: f32,
    pub omega_swir: f32,
    pub nir_multiple_scatter_glow: f32,
}

/// Evaluates Nilson-Kuusk clumped gap probability and spectral PAR/NIR/SWIR multiple-scattering
/// transmittance (`T_multiple = exp(-G * Omega * LAI * sqrt(1 - omega) / max(cos_theta, 0.05))`).
#[inline]
pub fn evaluate_spectral_go_canopy(
    params: &SpectralCanopyGoParams,
    cos_theta: f32,
) -> SpectralCanopyGoResult {
    let lai = if params.lai.is_finite() {
        params.lai.max(0.0)
    } else {
        0.0
    };
    let omega_clump = if params.clumping_omega.is_finite() {
        params.clumping_omega.clamp(0.05, 1.5)
    } else {
        0.85
    };
    let g_proj = if params.g_projection.is_finite() {
        params.g_projection.clamp(0.1, 1.0)
    } else {
        0.5
    };
    let chl = if params.chlorophyll_ug_cm2.is_finite() {
        params.chlorophyll_ug_cm2.max(0.0)
    } else {
        45.0
    };
    let ewt = if params.ewt_g_cm2.is_finite() {
        params.ewt_g_cm2.max(0.0)
    } else {
        0.015
    };
    let lma = if params.lma_g_cm2.is_finite() {
        params.lma_g_cm2.max(0.0)
    } else {
        0.010
    };
    let mu = if cos_theta.is_finite() {
        cos_theta.max(0.05)
    } else {
        1.0
    };

    let omega_par = if params.omega_par_override.is_finite() && params.omega_par_override > 0.0 {
        params.omega_par_override.clamp(0.01, 0.95)
    } else {
        (0.075 + 0.35 * (-0.048 * chl).exp()).clamp(0.05, 0.60)
    };
    let omega_nir = if params.omega_nir_override.is_finite() && params.omega_nir_override > 0.0 {
        params.omega_nir_override.clamp(0.05, 0.98)
    } else {
        (0.915 - 1.5 * ewt - 1.2 * lma).clamp(0.45, 0.94)
    };
    let omega_swir = (0.72 * (-32.0 * ewt).exp() - 2.0 * lma).clamp(0.08, 0.75);

    let tau_clumped = (g_proj * omega_clump * lai) / mu;
    let p_gap = (-tau_clumped).exp().clamp(0.0, 1.0);
    let t_par = (-tau_clumped * (1.0 - omega_par).max(0.001).sqrt())
        .exp()
        .clamp(0.0, 1.0);
    let t_nir = (-tau_clumped * (1.0 - omega_nir).max(0.001).sqrt())
        .exp()
        .clamp(0.0, 1.0);
    let t_swir = (-tau_clumped * (1.0 - omega_swir).max(0.001).sqrt())
        .exp()
        .clamp(0.0, 1.0);
    let nir_multiple_scatter_glow = (t_nir - p_gap).max(0.0);

    SpectralCanopyGoResult {
        p_gap,
        t_par,
        t_nir,
        t_swir,
        omega_par,
        omega_nir,
        omega_swir,
        nir_multiple_scatter_glow,
    }
}

#[inline]
fn radical_inverse(mut index: u32, base: u32) -> f32 {
    let mut result = 0.0f32;
    let inv_base = 1.0 / (base as f32);
    let mut factor = inv_base;
    while index > 0 {
        let digit = index % base;
        result += (digit as f32) * factor;
        index /= base;
        factor *= inv_base;
    }
    result
}

/// Evaluates centered Halton `(2, 3)` sub-pixel jitter in `[-0.5, 0.5]` pixels for Band 5 TAA.
#[inline]
pub fn halton_2_3_jitter_px(frame_index: u32) -> [f32; 2] {
    let n = (frame_index % 16) + 1;
    [radical_inverse(n, 2) - 0.5, radical_inverse(n, 3) - 0.5]
}

/// Converts centered Halton `(2, 3)` pixel jitter into NDC clip offsets for a given viewport.
#[inline]
pub fn halton_2_3_ndc_jitter(
    frame_index: u32,
    viewport_width_px: f32,
    viewport_height_px: f32,
) -> [f32; 2] {
    let px = halton_2_3_jitter_px(frame_index);
    let w = if viewport_width_px.is_finite() {
        viewport_width_px.max(1.0)
    } else {
        1.0
    };
    let h = if viewport_height_px.is_finite() {
        viewport_height_px.max(1.0)
    } else {
        1.0
    };
    [2.0 * px[0] / w, -2.0 * px[1] / h]
}

#[inline]
pub fn rgb_to_ycocg(rgb: [f32; 3]) -> [f32; 3] {
    let r = if rgb[0].is_finite() { rgb[0] } else { 0.0 };
    let g = if rgb[1].is_finite() { rgb[1] } else { 0.0 };
    let b = if rgb[2].is_finite() { rgb[2] } else { 0.0 };
    [
        0.25 * r + 0.5 * g + 0.25 * b,
        0.5 * r - 0.5 * b,
        -0.25 * r + 0.5 * g - 0.25 * b,
    ]
}

#[inline]
pub fn ycocg_to_rgb(ycocg: [f32; 3]) -> [f32; 3] {
    let y = ycocg[0];
    let co = ycocg[1];
    let cg = ycocg[2];
    [
        (y + co - cg).max(0.0),
        (y + cg).max(0.0),
        (y - co - cg).max(0.0),
    ]
}

/// Wind-aware YCoCg neighborhood variance clamp and temporal resolve for Band 5 horizon foliage (`HotZeroHeap`).
pub fn clamp_taa_foliage_history_ycocg(
    current_rgb: [f32; 3],
    history_rgb: [f32; 3],
    neighborhood_rgb: &[[f32; 3]],
    motion_px: [f32; 2],
    wind_speed_m_s: f32,
    base_history_weight: f32,
) -> [f32; 3] {
    let curr_y = rgb_to_ycocg(current_rgb);
    let hist_y = rgb_to_ycocg(history_rgb);

    let mut min_y = curr_y;
    let mut max_y = curr_y;
    let mut sum_y = curr_y;
    let mut sum_sq_y = [
        curr_y[0] * curr_y[0],
        curr_y[1] * curr_y[1],
        curr_y[2] * curr_y[2],
    ];
    let mut count = 1.0f32;

    for &sample in neighborhood_rgb {
        let s = rgb_to_ycocg(sample);
        for c in 0..3 {
            min_y[c] = min_y[c].min(s[c]);
            max_y[c] = max_y[c].max(s[c]);
            sum_y[c] += s[c];
            sum_sq_y[c] += s[c] * s[c];
        }
        count += 1.0;
    }

    let inv_count = 1.0 / count;
    let wind = if wind_speed_m_s.is_finite() {
        wind_speed_m_s.max(0.0)
    } else {
        0.0
    };
    let mx = if motion_px[0].is_finite() {
        motion_px[0]
    } else {
        0.0
    };
    let my = if motion_px[1].is_finite() {
        motion_px[1]
    } else {
        0.0
    };
    let motion_mag = (mx * mx + my * my).sqrt();

    let gust_tightening = (wind / 15.0).clamp(0.0, 1.0);
    let motion_tightening = (motion_mag / 8.0).clamp(0.0, 1.0);
    let gamma = (1.5 - 0.65 * gust_tightening - 0.35 * motion_tightening).clamp(0.5, 1.5);

    let mut clamped_hist_y = [0.0f32; 3];
    for c in 0..3 {
        let mean = sum_y[c] * inv_count;
        let var = (sum_sq_y[c] * inv_count - mean * mean).max(0.0);
        let sigma = var.sqrt();
        let lo = (mean - gamma * sigma).max(min_y[c]);
        let hi = (mean + gamma * sigma).min(max_y[c]);
        clamped_hist_y[c] = hist_y[c].clamp(lo, hi);
    }

    let safe_base_weight = if base_history_weight.is_finite() {
        base_history_weight.clamp(0.0, 0.96)
    } else {
        0.0
    };
    let weight =
        safe_base_weight * (1.0 - 0.55 * gust_tightening) * (1.0 - 0.45 * motion_tightening);

    let resolved_y = [
        curr_y[0] + (clamped_hist_y[0] - curr_y[0]) * weight,
        curr_y[1] + (clamped_hist_y[1] - curr_y[1]) * weight,
        curr_y[2] + (clamped_hist_y[2] - curr_y[2]) * weight,
    ];
    ycocg_to_rgb(resolved_y)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sun_shadow_and_sggx_shaders_validate_with_prism_and_webgl2_budget() {
        let sun_module = prism::front::wgsl::parse_str(crate::shaders::SUN_SHADOW_WGSL)
            .expect("SUN_SHADOW_WGSL must parse");
        prism::valid::Validator::new(
            prism::valid::ValidationFlags::all(),
            prism::valid::Capabilities::all(),
        )
        .validate(&sun_module)
        .expect("SUN_SHADOW_WGSL must validate");

        for (ep, stage) in [
            ("shadow_vertex_near", prism::ShaderStage::Vertex),
            ("shadow_vertex_far", prism::ShaderStage::Vertex),
            ("shadow_mask_fragment", prism::ShaderStage::Fragment),
        ] {
            let sanitized = crate::prism_webgl2::sanitize(&sun_module, ep, stage)
                .expect("SUN_SHADOW_WGSL entry point must pass WebGL2 sanitizer");
            assert!(
                sanitized.combined_texture_units
                    <= crate::prism_webgl2::MAX_WEBGL2_COMBINED_TEXTURE_UNITS
            );
        }

        let sun_helper_probe = format!(
            "{}\n@fragment\nfn fs_canopy_shadow_probe(@location(0) args: vec4<f32>) -> @location(0) vec4<f32> {{\n    let t0 = eval_canopy_optical_transmittance(args.x, args.y, args.z);\n    let t1 = march_heightfield_canopy_shadow_4step(args, 8.0, 0.085);\n    return vec4<f32>(t0, t1, 0.0, 1.0);\n}}\n",
            crate::shaders::SUN_SHADOW_WGSL
        );
        let sun_glsl = crate::prism_webgl2::compile_wgsl_to_glsl_es300(
            &sun_helper_probe,
            "fs_canopy_shadow_probe",
            prism::ShaderStage::Fragment,
        )
        .expect("SUN_SHADOW_WGSL canopy helpers must compile to GLSL ES 300");
        assert!(sun_glsl.source.contains("#version 300 es"));

        let sggx_module = prism::front::wgsl::parse_str(crate::shaders::SGGX_MICROFLAKE_WGSL)
            .expect("SGGX_MICROFLAKE_WGSL must parse");
        prism::valid::Validator::new(
            prism::valid::ValidationFlags::all(),
            prism::valid::Capabilities::all(),
        )
        .validate(&sggx_module)
        .expect("SGGX_MICROFLAKE_WGSL must validate");

        let sggx_sanitized = crate::prism_webgl2::sanitize(
            &sggx_module,
            "evaluate_sggx_ground_brdf",
            prism::ShaderStage::Fragment,
        )
        .expect("SGGX_MICROFLAKE_WGSL must pass WebGL2 sanitizer");
        assert!(
            sggx_sanitized.combined_texture_units
                <= crate::prism_webgl2::MAX_WEBGL2_COMBINED_TEXTURE_UNITS
        );

        let sggx_probe = format!(
            "{}\n@fragment\nfn fs_sggx_go_probe(@location(0) world_pos: vec3<f32>) -> @location(0) vec4<f32> {{\n    let brdf = evaluate_sggx_ground_brdf(world_pos, vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.12, 0.28, 0.09));\n    let gap = evaluate_nilson_kuusk_gap_probability(4.5, 0.85, 0.8);\n    let go = evaluate_spectral_go_crown_transmittance(4.5, 0.85, 0.8, vec3<f32>(0.12, 0.88, 0.45));\n    return vec4<f32>(brdf * go, gap);\n}}\n",
            crate::shaders::SGGX_MICROFLAKE_WGSL
        );
        let sggx_glsl = crate::prism_webgl2::compile_wgsl_to_glsl_es300(
            &sggx_probe,
            "fs_sggx_go_probe",
            prism::ShaderStage::Fragment,
        )
        .expect("SGGX_MICROFLAKE_WGSL helpers must compile to GLSL ES 300");
        assert!(sggx_glsl.source.contains("#version 300 es"));
    }

    #[test]
    fn canopy_height_pyramid_reduces_max_and_marches_monotonically_with_lai_and_slant() {
        let cfg = WebGl2ShadowCascadeFallbackConfig::default();
        assert_eq!(cfg.resolution, 2048);
        assert_eq!(cfg.cascade_count, 2);
        assert!(cfg.reverse_z);
        assert!(cfg.ext_clip_control_zero_to_one);
        assert_eq!(cfg.clip_depth_clear_value(), 0.0);
        assert!(!cfg.requires_negative_one_to_one_remap());

        let desc_8km = CanopyShadowPyramidDesc::landscape_8km([0.0, 0.0]);
        assert_eq!(desc_8km.world_extent_m(), [8192.0, 8192.0]);
        assert_eq!(desc_8km.mip_cell_spacing_m(0), 8.0);
        assert_eq!(desc_8km.mip_cell_spacing_m(3), 64.0);
        assert_eq!(
            desc_8km.required_total_cells(),
            Some(CANOPY_SHADOW_8KM_CELL_CAPACITY)
        );

        let mut pyramid = CanopyHeightShadowPyramid::new(CanopyShadowPyramidDesc::default());
        pyramid.fill_rect_mip0(0, 0, 64, 64, CanopyShadowCell::new(20.0, 2.0));
        pyramid.set_base_cell(10, 10, CanopyShadowCell::new(32.0, 2.0));
        pyramid.rebuild_mips();
        assert!((pyramid.sample_mip(1, 5, 5).top_elevation_m - 32.0).abs() < 1e-4);
        assert!((pyramid.sample_mip(3, 1, 1).top_elevation_m - 32.0).abs() < 1e-4);

        let high_sun = [0.1, 0.995, 0.0];
        let low_sun = [0.96, 0.28, 0.0];
        let origin = [128.0, 0.0, 128.0];

        let t_low_lai_high_sun =
            march_canopy_sun_shadow_transmittance(&pyramid, origin, high_sun, 128);

        pyramid.fill_rect_mip0(0, 0, 64, 64, CanopyShadowCell::new(20.0, 5.5));
        pyramid.set_base_cell(10, 10, CanopyShadowCell::new(32.0, 5.5));
        pyramid.rebuild_mips();

        let t_high_lai_high_sun =
            march_canopy_sun_shadow_transmittance(&pyramid, origin, high_sun, 128);
        let t_high_lai_low_sun =
            march_canopy_sun_shadow_transmittance(&pyramid, origin, low_sun, 128);

        assert!(t_low_lai_high_sun < 1.0 && t_low_lai_high_sun > 0.0);
        assert!(t_high_lai_high_sun < t_low_lai_high_sun);
        assert!(t_high_lai_low_sun < t_high_lai_high_sun);

        // Clearing under high sun is unshadowed, while low sun receives forest cast shadow.
        pyramid.fill_rect_mip0(0, 0, 64, 64, CanopyShadowCell::default());
        pyramid.fill_rect_mip0(20, 0, 64, 64, CanopyShadowCell::new(24.0, 5.0));
        pyramid.rebuild_mips();
        let clearing_pos = [120.0, 0.0, 256.0];
        let t_clearing_noon =
            march_canopy_sun_shadow_transmittance(&pyramid, clearing_pos, [0.0, 1.0, 0.0], 128);
        let t_clearing_dusk =
            march_canopy_sun_shadow_transmittance(&pyramid, clearing_pos, low_sun, 128);
        assert!((t_clearing_noon - 1.0).abs() < 1e-5);
        assert!(t_clearing_dusk < 0.5);
    }

    #[test]
    fn spectral_go_canopy_exhibits_nir_multiple_scattering_glow_over_par() {
        let healthy = SpectralCanopyGoParams {
            lai: 4.5,
            clumping_omega: 0.85,
            g_projection: 0.5,
            chlorophyll_ug_cm2: 45.0,
            ewt_g_cm2: 0.015,
            lma_g_cm2: 0.010,
            omega_par_override: 0.0,
            omega_nir_override: 0.0,
        };
        let res_nadir = evaluate_spectral_go_canopy(&healthy, 1.0);
        assert!(res_nadir.omega_par < 0.14);
        assert!(res_nadir.omega_nir > 0.85);
        assert!(
            res_nadir.t_nir > 3.0 * res_nadir.t_par,
            "healthy foliage must have T_nir > 3.0 * T_par: t_nir={}, t_par={}",
            res_nadir.t_nir,
            res_nadir.t_par
        );
        assert!(res_nadir.nir_multiple_scatter_glow > 0.15);

        let res_slanted = evaluate_spectral_go_canopy(&healthy, 0.5);
        assert!(res_slanted.t_nir > 3.0 * res_slanted.t_par);
        assert!(res_slanted.p_gap < res_nadir.p_gap);
    }

    #[test]
    fn halton_jitter_and_wind_aware_ycocg_taa_clamp_prevent_fireflies_and_ghosting() {
        for frame in 0..32 {
            let j = halton_2_3_jitter_px(frame);
            assert!(j[0] >= -0.5 && j[0] <= 0.5);
            assert!(j[1] >= -0.5 && j[1] <= 0.5);
            let ndc = halton_2_3_ndc_jitter(frame, 1920.0, 1080.0);
            assert!(ndc[0].abs() <= 1.0 / 1920.0 + 1e-6);
            assert!(ndc[1].abs() <= 1.0 / 1080.0 + 1e-6);
        }
        assert_ne!(halton_2_3_jitter_px(0), halton_2_3_jitter_px(1));

        let current = [0.12, 0.34, 0.08];
        let neighborhood = [
            [0.10, 0.32, 0.07],
            [0.14, 0.36, 0.09],
            [0.11, 0.33, 0.08],
            [0.13, 0.35, 0.09],
        ];
        let stale_firefly = [4.0, 0.2, 3.5];

        let calm = clamp_taa_foliage_history_ycocg(
            current,
            stale_firefly,
            &neighborhood,
            [0.0, 0.0],
            0.5,
            0.9,
        );
        let gust = clamp_taa_foliage_history_ycocg(
            current,
            stale_firefly,
            &neighborhood,
            [4.0, 1.0],
            14.0,
            0.9,
        );

        let dist_sq = |a: [f32; 3], b: [f32; 3]| {
            (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)
        };
        assert!(dist_sq(calm, current) < 0.05);
        assert!(dist_sq(gust, current) <= dist_sq(calm, current));
    }
}
