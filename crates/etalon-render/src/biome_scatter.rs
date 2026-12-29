//! GPU-driven biome scatter, slab-mesh instancing, and Bézier grass blade types (`WP-SOTA-10`).
//!
//! Copyright (c) 2026 Timothy Charles Holborn — CC BY-NC-ND 4.0.

use bytemuck::{Pod, Zeroable};

use crate::lighting::FoliageLodPipelineGpu;

#[path = "biome_grass_gpu.rs"]
mod biome_grass_gpu;
#[path = "slab_cull_gpu.rs"]
mod slab_cull_gpu;
pub use biome_grass_gpu::{
    cpu_scatter_grass_blades, BiomeGrassScatterGpu, GrassScatterConfig, GrassScatterUniformGpu,
};
pub use slab_cull_gpu::{SlabCullCountersGpu, SlabCullInputGpu, SlabIndirectCullGpu};

/// Shading mode encoded in `SlabInstanceVertex::extra[1]`.
#[repr(u32)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SlabShadingMode {
    /// Opaque PBR bark, boulders, cliff outcrops, and fallen timber.
    #[default]
    OpaquePbr = 0,
    /// Double-sided alpha-tested foliage leaf cards with wind sway and PROSPECT-D translucency.
    AlphaLeafCard = 1,
    /// Mid-distance Band 2 parallax impostor canopy card.
    Band2Impostor = 2,
    /// Far-horizon Band 3 SGGX anisotropic microflake canopy crown.
    Band3SggxCanopy = 3,
}

impl SlabShadingMode {
    #[inline]
    pub const fn as_f32(self) -> f32 {
        (self as u32) as f32
    }

    #[inline]
    pub const fn is_alpha_tested(self) -> bool {
        matches!(self, Self::AlphaLeafCard | Self::Band2Impostor)
    }
}

/// 96-byte per-instance vertex record (`VertexStepMode::Instance`) for `slab_mesh.wgsl`.
///
/// Uses vertex instancing (`@location(4..=9)`) rather than storage buffers so `slab_mesh.wgsl`
/// stays 100% WebGL2 GLSL ES 3.00 compliant (`9 <= 14` TUs, `0` SSBOs) while pairing seamlessly
/// with `MeshSlabArenaGpu` and `IndirectCullPipelineGpu`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct SlabInstanceVertex {
    /// Row 0 of affine world transform: `[m00, m01, m02, tx]`.
    pub m0: [f32; 4],
    /// Row 1 of affine world transform: `[m10, m11, m12, ty]`.
    pub m1: [f32; 4],
    /// Row 2 of affine world transform: `[m20, m21, m22, tz]`.
    pub m2: [f32; 4],
    /// `rgb` = linear albedo tint multiplier, `w` = active LOD tier (`0..=3`).
    pub tint_lod: [f32; 4],
    /// `[roughness, metallic, alpha_cutoff, wind_strength]`.
    pub pbr_flags: [f32; 4],
    /// `[tex_layer, shading_mode, wind_phase, translucency]`.
    pub extra: [f32; 4],
}

const _: [(); 96] = [(); std::mem::size_of::<SlabInstanceVertex>()];

impl Default for SlabInstanceVertex {
    fn default() -> Self {
        Self::from_trs([0.0, 0.0, 0.0], 0.0, [1.0, 1.0, 1.0])
    }
}

impl SlabInstanceVertex {
    /// Builds a slab instance vertex from world translation, Y-axis yaw (radians), and non-uniform scale.
    #[inline]
    pub fn from_trs(pos: [f32; 3], yaw: f32, scale: [f32; 3]) -> Self {
        let (s, c) = yaw.sin_cos();
        Self {
            m0: [c * scale[0], 0.0, s * scale[2], pos[0]],
            m1: [0.0, scale[1], 0.0, pos[1]],
            m2: [-s * scale[0], 0.0, c * scale[2], pos[2]],
            tint_lod: [1.0, 1.0, 1.0, 0.0],
            pbr_flags: [0.78, 0.0, 0.0, 0.0],
            extra: [0.0, SlabShadingMode::OpaquePbr.as_f32(), 0.0, 0.0],
        }
    }

    /// Builds a slab instance vertex from translation, full `(pitch, yaw, roll)` Euler angles, and scale.
    #[inline]
    pub fn from_euler_trs(pos: [f32; 3], euler_xyz: [f32; 3], scale: [f32; 3]) -> Self {
        let (sx, cx) = euler_xyz[0].sin_cos();
        let (sy, cy) = euler_xyz[1].sin_cos();
        let (sz, cz) = euler_xyz[2].sin_cos();
        // R = Ry * Rx * Rz
        let r00 = cy * cz + sy * sx * sz;
        let r01 = -cy * sz + sy * sx * cz;
        let r02 = sy * cx;
        let r10 = cx * sz;
        let r11 = cx * cz;
        let r12 = -sx;
        let r20 = -sy * cz + cy * sx * sz;
        let r21 = sy * sz + cy * sx * cz;
        let r22 = cy * cx;
        Self {
            m0: [r00 * scale[0], r01 * scale[1], r02 * scale[2], pos[0]],
            m1: [r10 * scale[0], r11 * scale[1], r12 * scale[2], pos[1]],
            m2: [r20 * scale[0], r21 * scale[1], r22 * scale[2], pos[2]],
            tint_lod: [1.0, 1.0, 1.0, 0.0],
            pbr_flags: [0.78, 0.0, 0.0, 0.0],
            extra: [0.0, SlabShadingMode::OpaquePbr.as_f32(), 0.0, 0.0],
        }
    }

    /// Returns the world-space translation stored in the affine matrix.
    #[inline]
    pub const fn translation(&self) -> [f32; 3] {
        [self.m0[3], self.m1[3], self.m2[3]]
    }

    /// Returns the approximate per-axis scale magnitudes of the affine matrix.
    #[inline]
    pub fn scale(&self) -> [f32; 3] {
        let sx = (self.m0[0] * self.m0[0] + self.m1[0] * self.m1[0] + self.m2[0] * self.m2[0])
            .sqrt()
            .max(1e-4);
        let sy = (self.m0[1] * self.m0[1] + self.m1[1] * self.m1[1] + self.m2[1] * self.m2[1])
            .sqrt()
            .max(1e-4);
        let sz = (self.m0[2] * self.m0[2] + self.m1[2] * self.m1[2] + self.m2[2] * self.m2[2])
            .sqrt()
            .max(1e-4);
        [sx, sy, sz]
    }
}

/// 32-byte shared wind & animation uniform for `slab_mesh.wgsl`, `slab_shadow.wgsl`,
/// `slab_ao_prepass.wgsl`, and `biome_grass.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct BiomeWindUniformGpu {
    /// `xyz` = normalized horizontal wind direction * speed (m/s), `w` = gust frequency.
    pub wind_dir_speed: [f32; 4],
    /// `x` = simulation time (s), `y` = gust strength, `z` = foliage translucency boost, `w` = reserved.
    pub time_and_params: [f32; 4],
}

const _: [(); 32] = [(); std::mem::size_of::<BiomeWindUniformGpu>()];

impl Default for BiomeWindUniformGpu {
    fn default() -> Self {
        Self {
            wind_dir_speed: [0.85, 0.0, 0.52, 1.6],
            time_and_params: [0.0, 0.35, 1.0, 0.0],
        }
    }
}

/// Telemetry counters reported by the 2-phase HZB & frustum indirect culling pass.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SlabCullStats {
    pub total_instances: u32,
    pub visible_instances: u32,
    pub frustum_culled: u32,
    pub hzb_occluded: u32,
    pub subpixel_culled: u32,
    pub visible_groups: u32,
    pub lod_counts: [u32; 4],
    pub gpu_dispatches: u64,
    pub used_gpu_compute: bool,
}

impl SlabCullStats {
    #[inline]
    pub const fn culled_instances(&self) -> u32 {
        self.total_instances.saturating_sub(self.visible_instances)
    }
}

/// 16-byte static segment vertex for a curved tapered Bézier grass blade (`VertexStepMode::Vertex`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GrassBladeSegmentVertex {
    /// `x` = side coordinate in `[-1.0, 1.0]`, `y` = normalized height `t` in `[0.0, 1.0]`.
    pub seg_uv: [f32; 2],
    /// `x` = half-width taper factor `[1.0 -> 0.0]`, `y` = cross-section crease normal sign `[-1.0, 1.0]`.
    pub seg_taper: [f32; 2],
}

const _: [(); 16] = [(); std::mem::size_of::<GrassBladeSegmentVertex>()];

/// Builds a 7-vertex, 5-triangle curved tapered grass blade strip (`t = 0.0, 0.33, 0.67, 1.0`).
pub fn build_grass_blade_geometry() -> ([GrassBladeSegmentVertex; 7], [u16; 15]) {
    let verts = [
        GrassBladeSegmentVertex {
            seg_uv: [-1.0, 0.0],
            seg_taper: [1.0, -0.45],
        },
        GrassBladeSegmentVertex {
            seg_uv: [1.0, 0.0],
            seg_taper: [1.0, 0.45],
        },
        GrassBladeSegmentVertex {
            seg_uv: [-1.0, 0.33],
            seg_taper: [0.82, -0.40],
        },
        GrassBladeSegmentVertex {
            seg_uv: [1.0, 0.33],
            seg_taper: [0.82, 0.40],
        },
        GrassBladeSegmentVertex {
            seg_uv: [-1.0, 0.67],
            seg_taper: [0.48, -0.32],
        },
        GrassBladeSegmentVertex {
            seg_uv: [1.0, 0.67],
            seg_taper: [0.48, 0.32],
        },
        GrassBladeSegmentVertex {
            seg_uv: [0.0, 1.0],
            seg_taper: [0.0, 0.0],
        },
    ];
    let indices: [u16; 15] = [
        0, 1, 2, 1, 3, 2, // lower segment
        2, 3, 4, 3, 5, 4, // mid segment
        4, 5, 6, // tapered tip
    ];
    (verts, indices)
}

/// 48-byte per-blade instance record (`VertexStepMode::Instance`) for `biome_grass.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GrassBladeInstance {
    /// `xyz` = terrain-grounded root position, `w` = blade height in meters.
    pub root_height: [f32; 4],
    /// `x` = facing cos(yaw), `y` = facing sin(yaw), `z` = half-width (m), `w` = natural arch/lean.
    pub dir_width: [f32; 4],
    /// `rgb` = linear chlorophyll base tint, `w` = wind phase seed `[0..TAU]`.
    pub tint_phase: [f32; 4],
}

const _: [(); 48] = [(); std::mem::size_of::<GrassBladeInstance>()];

/// 128-byte uniform layout matching `FoliageLodUniform` in `foliage_lod.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct FoliageLodUniformGpu {
    pub camera_pos: [f32; 4],
    pub viewport_dim: [f32; 4],
    pub wind_vector: [f32; 4],
    pub clipmap_center: [f32; 4],
    pub view_proj: [[f32; 4]; 4],
}

const _: [(); 128] = [(); std::mem::size_of::<FoliageLodUniformGpu>()];

/// 48-byte ecotope patch descriptor matching `EcotopeGpuPatch` in `foliage_lod.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct EcotopeGpuPatchGpu {
    pub species_mix: [f32; 4],
    pub params: [f32; 4],
    pub trample: [f32; 4],
}

const _: [(); 48] = [(); std::mem::size_of::<EcotopeGpuPatchGpu>()];

impl Default for EcotopeGpuPatchGpu {
    fn default() -> Self {
        Self {
            species_mix: [0.45, 0.15, 0.30, 0.10],
            params: [0.32, 2.4, 1.15, 0.72],
            trample: [0.0, 0.0, 0.0, 0.0],
        }
    }
}

/// Statistics for the GPU/CPU grass scatter pass.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BiomeGrassStats {
    pub patch_count: u32,
    pub blade_count: u32,
    pub gpu_dispatches: u64,
    pub used_gpu_compute: bool,
}

/// GPU compute dispatcher wrapping `FoliageLodPipelineGpu` (`foliage_lod.wgsl`) with pre-allocated
/// bounded buffers for deterministic zero-allocation per-frame Bézier blade generation.
pub struct FoliageLodDispatchGpu {
    pub pipeline: FoliageLodPipelineGpu,
    pub uniform_buf: etalon::Buffer,
    pub patches_buf: etalon::Buffer,
    pub blade_vertices_buf: etalon::Buffer,
    pub draw_indirect_buf: etalon::Buffer,
    pub bind_group: etalon::BindGroup,
    pub max_patches: u32,
}

impl FoliageLodDispatchGpu {
    /// Creates the compute dispatcher when compute shaders and storage buffers are supported.
    pub fn try_new(device: &etalon::Device, max_patches: u32) -> Option<Self> {
        let limits = device.limits();
        if limits.max_compute_workgroups_per_dimension == 0
            || limits.max_storage_buffers_per_shader_stage < 3
        {
            return None;
        }
        let max_patches = max_patches.clamp(64, 1024);
        let pipeline = FoliageLodPipelineGpu::new(device);
        let uniform_buf = device.create_buffer(&etalon::BufferDescriptor {
            label: Some("qualia-foliage-lod-uniform"),
            size: std::mem::size_of::<FoliageLodUniformGpu>() as u64,
            usage: etalon::BufferUsages::UNIFORM | etalon::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let patches_buf = device.create_buffer(&etalon::BufferDescriptor {
            label: Some("qualia-foliage-lod-patches"),
            size: u64::from(max_patches) * std::mem::size_of::<EcotopeGpuPatchGpu>() as u64,
            usage: etalon::BufferUsages::STORAGE | etalon::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        // 16 blades * 4 BladeVertex (32 bytes) per patch matches `foliage_lod.wgsl`.
        let blade_vertices_buf = device.create_buffer(&etalon::BufferDescriptor {
            label: Some("qualia-foliage-lod-blade-vertices"),
            size: u64::from(max_patches) * 16 * 4 * 32,
            usage: etalon::BufferUsages::STORAGE | etalon::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let draw_indirect_buf = device.create_buffer(&etalon::BufferDescriptor {
            label: Some("qualia-foliage-lod-draw-indirect"),
            size: 16,
            usage: etalon::BufferUsages::STORAGE
                | etalon::BufferUsages::INDIRECT
                | etalon::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind_group = device.create_bind_group(&etalon::BindGroupDescriptor {
            label: Some("qualia-foliage-lod-bg"),
            layout: &pipeline.bind_group_layout,
            entries: &[
                etalon::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                etalon::BindGroupEntry {
                    binding: 1,
                    resource: patches_buf.as_entire_binding(),
                },
                etalon::BindGroupEntry {
                    binding: 2,
                    resource: blade_vertices_buf.as_entire_binding(),
                },
                etalon::BindGroupEntry {
                    binding: 3,
                    resource: draw_indirect_buf.as_entire_binding(),
                },
            ],
        });
        Some(Self {
            pipeline,
            uniform_buf,
            patches_buf,
            blade_vertices_buf,
            draw_indirect_buf,
            bind_group,
            max_patches,
        })
    }

    /// Uploads ecotope patches and dispatches `foliage_cull_and_generate` on the GPU.
    pub fn dispatch_patches(
        &self,
        queue: &etalon::Queue,
        encoder: &mut etalon::CommandEncoder,
        uniform: &FoliageLodUniformGpu,
        patches: &[EcotopeGpuPatchGpu],
    ) -> u64 {
        let count = patches.len().min(self.max_patches as usize);
        if count == 0 {
            return 0;
        }
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(uniform));
        queue.write_buffer(
            &self.patches_buf,
            0,
            bytemuck::cast_slice(&patches[..count]),
        );
        encoder.clear_buffer(&self.draw_indirect_buf, 0, Some(16));
        let workgroups = (count as u32).div_ceil(64).max(1);
        {
            let mut pass = encoder.begin_compute_pass(&etalon::ComputePassDescriptor {
                label: Some("qualia-biome-foliage-grass-gen"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline.pipeline);
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.dispatch_workgroups(workgroups, 1, 1);
        }
        1
    }
}

/// Deterministic 2D world-cell hash returning `[0.0, 1.0)` with zero heap allocations.
#[inline]
pub fn deterministic_cell_hash(cell_x: i32, cell_z: i32, salt: u32) -> f32 {
    let mut h = (cell_x as u32).wrapping_mul(0x9E37_79B1);
    h ^= (cell_z as u32).wrapping_mul(0x85EB_CA77);
    h ^= salt.wrapping_mul(0xC2B2_AE3D);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2C1B_3C6D);
    h ^= h >> 12;
    h = h.wrapping_mul(0x297A_2D39);
    h ^= h >> 15;
    (h & 0x00FF_FFFF) as f32 / 16_777_216.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grass_blade_geometry_has_valid_taper_and_indices() {
        let (verts, indices) = build_grass_blade_geometry();
        assert_eq!(verts.len(), 7);
        assert_eq!(indices.len(), 15);
        assert_eq!(verts[0].seg_uv[1], 0.0);
        assert_eq!(verts[6].seg_uv[1], 1.0);
        assert_eq!(verts[6].seg_taper[0], 0.0);
        for &idx in &indices {
            assert!((idx as usize) < verts.len());
        }
    }

    #[test]
    fn slab_instance_trs_preserves_translation_and_scale() {
        let inst = SlabInstanceVertex::from_trs([3.5, -1.25, 7.0], 0.75, [1.5, 2.25, 1.5]);
        assert_eq!(inst.translation(), [3.5, -1.25, 7.0]);
        let s = inst.scale();
        assert!((s[0] - 1.5).abs() < 1e-4);
        assert!((s[1] - 2.25).abs() < 1e-4);
        assert!((s[2] - 1.5).abs() < 1e-4);
    }

    #[test]
    fn deterministic_cell_hash_is_reproducible_and_unit_bounded() {
        for x in -4..=4 {
            for z in -4..=4 {
                let a = deterministic_cell_hash(x, z, 17);
                let b = deterministic_cell_hash(x, z, 17);
                assert_eq!(a, b);
                assert!((0.0..1.0).contains(&a));
            }
        }
    }
}
