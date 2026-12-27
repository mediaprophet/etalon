//! GPU-driven terrain-grounded grass scatter compute pipeline (`WP-SOTA-10`).
//!
//! Copyright (c) 2026 Timothy Charles Holborn — CC BY-NC-ND 4.0.

use bytemuck::{Pod, Zeroable};

use crate::biome_scatter::{deterministic_cell_hash, GrassBladeInstance};
use crate::indirect_cull::DrawIndexedIndirectCommand;

/// 96-byte uniform matching `GrassScatterUniform` in `foliage_lod.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GrassScatterUniformGpu {
    pub bounds_and_cell: [f32; 4],
    pub grid_and_water: [f32; 4],
    pub slope_and_blade: [f32; 4],
    pub counts_and_seed: [u32; 4],
    pub density_and_width: [f32; 4],
    pub wind_and_lean: [f32; 4],
}

const _: [(); 96] = [(); std::mem::size_of::<GrassScatterUniformGpu>()];

/// High-level GPU/CPU terrain-grounded grass scatter configuration.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GrassScatterConfig {
    pub water_level_y: f32,
    pub water_margin_y: f32,
    pub min_normal_y: f32,
    pub cell_size_m: f32,
    pub min_height_m: f32,
    pub max_height_m: f32,
    pub density_threshold: f32,
    pub max_blades_per_cell: f32,
    pub min_half_width_m: f32,
    pub max_half_width_m: f32,
    pub min_lean: f32,
    pub max_lean: f32,
    pub root_sink_m: f32,
}

impl Default for GrassScatterConfig {
    fn default() -> Self {
        Self {
            water_level_y: 0.0,
            water_margin_y: 0.22,
            min_normal_y: 0.78,
            cell_size_m: 0.28,
            min_height_m: 0.16,
            max_height_m: 0.40,
            density_threshold: 0.10,
            max_blades_per_cell: 12.0,
            min_half_width_m: 0.015,
            max_half_width_m: 0.029,
            min_lean: 0.06,
            max_lean: 0.24,
            root_sink_m: 0.015,
        }
    }
}

impl GrassScatterConfig {
    /// Builds the 96-byte GPU uniform for `foliage_lod.wgsl::biome_grass_scatter_indirect`.
    pub fn to_uniform(
        self,
        min_xz: [f32; 2],
        max_xz: [f32; 2],
        grid_dim: (u32, u32),
        max_blades: u32,
    ) -> GrassScatterUniformGpu {
        let cell = self.cell_size_m.max(0.05);
        let span_x = (max_xz[0] - min_xz[0]).abs().max(cell);
        let span_z = (max_xz[1] - min_xz[1]).abs().max(cell);
        let cells_x = ((span_x / cell).ceil() as u32).clamp(1, 512);
        let cells_z = ((span_z / cell).ceil() as u32).clamp(1, 512);
        GrassScatterUniformGpu {
            bounds_and_cell: [min_xz[0], min_xz[1], max_xz[0], max_xz[1]],
            grid_and_water: [
                grid_dim.0.max(2) as f32,
                grid_dim.1.max(2) as f32,
                self.water_level_y,
                self.water_margin_y,
            ],
            slope_and_blade: [
                self.min_normal_y,
                cell,
                self.min_height_m,
                self.max_height_m,
            ],
            counts_and_seed: [cells_x, cells_z, max_blades.max(1), 15],
            density_and_width: [
                self.density_threshold,
                self.max_blades_per_cell,
                self.min_half_width_m,
                self.max_half_width_m,
            ],
            wind_and_lean: [self.min_lean, self.max_lean, self.root_sink_m, 0.0],
        }
    }
}

/// GPU-driven grass blade scatterer writing directly to `STORAGE|VERTEX` + `STORAGE|INDIRECT`.
pub struct BiomeGrassScatterGpu {
    pub pipeline: etalon::ComputePipeline,
    pub empty_bg: etalon::BindGroup,
    pub uniform_buf: etalon::Buffer,
    pub terrain_samples_buf: etalon::Buffer,
    pub blade_instances_buf: etalon::Buffer,
    pub draw_indirect_buf: etalon::Buffer,
    pub bind_group: etalon::BindGroup,
    pub max_blades: u32,
    pub max_terrain_samples: u32,
}

impl BiomeGrassScatterGpu {
    pub fn try_new(
        device: &etalon::Device,
        max_blades: u32,
        max_terrain_samples: u32,
    ) -> Option<Self> {
        let limits = device.limits();
        if limits.max_compute_workgroups_per_dimension == 0
            || limits.max_storage_buffers_per_shader_stage < 3
        {
            return None;
        }
        let max_blades = max_blades.clamp(1_024, 65_536);
        let max_terrain_samples = max_terrain_samples.clamp(256, 65_536);

        let shader = device.create_shader_module(etalon::ShaderModuleDescriptor {
            label: Some("qualia_biome_grass_scatter_wgsl"),
            source: etalon::ShaderSource::Wgsl(crate::shaders::FOLIAGE_LOD_WGSL.into()),
        });
        let empty_bgl = device.create_bind_group_layout(&etalon::BindGroupLayoutDescriptor {
            label: Some("qualia_biome_grass_scatter_empty_bgl"),
            entries: &[],
        });
        let empty_bg = device.create_bind_group(&etalon::BindGroupDescriptor {
            label: Some("qualia_biome_grass_scatter_empty_bg"),
            layout: &empty_bgl,
            entries: &[],
        });
        let storage_entry = |binding: u32, read_only: bool| etalon::BindGroupLayoutEntry {
            binding,
            visibility: etalon::ShaderStages::COMPUTE,
            ty: etalon::BindingType::Buffer {
                ty: etalon::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let scatter_bgl = device.create_bind_group_layout(&etalon::BindGroupLayoutDescriptor {
            label: Some("qualia_biome_grass_scatter_bgl"),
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
                storage_entry(1, true),
                storage_entry(2, false),
                storage_entry(3, false),
            ],
        });
        let pl = device.create_pipeline_layout(&etalon::PipelineLayoutDescriptor {
            label: Some("qualia_biome_grass_scatter_pl"),
            bind_group_layouts: &[Some(&empty_bgl), Some(&scatter_bgl)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&etalon::ComputePipelineDescriptor {
            label: Some("qualia_biome_grass_scatter_pipeline"),
            layout: Some(&pl),
            module: &shader,
            entry_point: Some("biome_grass_scatter_indirect"),
            compilation_options: Default::default(),
            cache: None,
        });

        let uniform_buf = device.create_buffer(&etalon::BufferDescriptor {
            label: Some("qualia_biome_grass_scatter_uniform"),
            size: std::mem::size_of::<GrassScatterUniformGpu>() as u64,
            usage: etalon::BufferUsages::UNIFORM | etalon::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let terrain_samples_buf = device.create_buffer(&etalon::BufferDescriptor {
            label: Some("qualia_biome_grass_terrain_samples"),
            size: u64::from(max_terrain_samples) * 16,
            usage: etalon::BufferUsages::STORAGE | etalon::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let blade_instances_buf = device.create_buffer(&etalon::BufferDescriptor {
            label: Some("qualia_biome_grass_gpu_blades"),
            size: u64::from(max_blades) * std::mem::size_of::<GrassBladeInstance>() as u64,
            usage: etalon::BufferUsages::STORAGE
                | etalon::BufferUsages::VERTEX
                | etalon::BufferUsages::COPY_DST
                | etalon::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let draw_indirect_buf = device.create_buffer(&etalon::BufferDescriptor {
            label: Some("qualia_biome_grass_draw_indirect"),
            size: std::mem::size_of::<DrawIndexedIndirectCommand>() as u64,
            usage: etalon::BufferUsages::STORAGE
                | etalon::BufferUsages::INDIRECT
                | etalon::BufferUsages::COPY_DST
                | etalon::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let bind_group = device.create_bind_group(&etalon::BindGroupDescriptor {
            label: Some("qualia_biome_grass_scatter_bg"),
            layout: &scatter_bgl,
            entries: &[
                etalon::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                etalon::BindGroupEntry {
                    binding: 1,
                    resource: terrain_samples_buf.as_entire_binding(),
                },
                etalon::BindGroupEntry {
                    binding: 2,
                    resource: blade_instances_buf.as_entire_binding(),
                },
                etalon::BindGroupEntry {
                    binding: 3,
                    resource: draw_indirect_buf.as_entire_binding(),
                },
            ],
        });
        Some(Self {
            pipeline,
            empty_bg,
            uniform_buf,
            terrain_samples_buf,
            blade_instances_buf,
            draw_indirect_buf,
            bind_group,
            max_blades,
            max_terrain_samples,
        })
    }

    pub fn upload_terrain_samples(&self, queue: &etalon::Queue, samples: &[[f32; 4]]) -> usize {
        let count = samples.len().min(self.max_terrain_samples as usize);
        if count > 0 {
            queue.write_buffer(
                &self.terrain_samples_buf,
                0,
                bytemuck::cast_slice(&samples[..count]),
            );
        }
        count
    }

    /// Resets `draw_indirect_buf.instance_count = 0` and dispatches GPU grass scatter.
    pub fn dispatch_scatter(
        &self,
        queue: &etalon::Queue,
        encoder: &mut etalon::CommandEncoder,
        uniform: &GrassScatterUniformGpu,
    ) -> u64 {
        let total_cells = uniform.counts_and_seed[0].saturating_mul(uniform.counts_and_seed[1]);
        if total_cells == 0 {
            return 0;
        }
        let init_cmd = DrawIndexedIndirectCommand {
            index_count: uniform.counts_and_seed[3],
            instance_count: 0,
            first_index: 0,
            base_vertex: 0,
            first_instance: 0,
        };
        queue.write_buffer(&self.draw_indirect_buf, 0, bytemuck::bytes_of(&init_cmd));
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(uniform));
        let workgroups = total_cells.div_ceil(64).max(1);
        {
            let mut pass = encoder.begin_compute_pass(&etalon::ComputePassDescriptor {
                label: Some("qualia_biome_grass_scatter_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.empty_bg, &[]);
            pass.set_bind_group(1, &self.bind_group, &[]);
            pass.dispatch_workgroups(workgroups, 1, 1);
        }
        1
    }
}

/// Deterministic CPU mirror of `biome_grass_scatter_indirect`, reserved strictly for non-compute
/// WebGL2 (`H0`) fallback adapters.
pub fn cpu_scatter_grass_blades(
    terrain_samples: &[[f32; 4]],
    uniform: &GrassScatterUniformGpu,
) -> Vec<GrassBladeInstance> {
    let gw = (uniform.grid_and_water[0] as usize).max(2);
    let gh = (uniform.grid_and_water[1] as usize).max(2);
    if terrain_samples.len() < gw * gh {
        return Vec::new();
    }
    let min_x = uniform.bounds_and_cell[0];
    let min_z = uniform.bounds_and_cell[1];
    let max_x = uniform.bounds_and_cell[2];
    let max_z = uniform.bounds_and_cell[3];
    let water_cutoff = uniform.grid_and_water[2] + uniform.grid_and_water[3];
    let min_ny = uniform.slope_and_blade[0];
    let cell_size = uniform.slope_and_blade[1];
    let cells_x = uniform.counts_and_seed[0];
    let cells_z = uniform.counts_and_seed[1];
    let max_blades = uniform.counts_and_seed[2] as usize;
    let mut out = Vec::with_capacity(max_blades.min(8192));

    let sample_terrain = |wx: f32, wz: f32| -> (f32, f32) {
        let u = ((wx - min_x) / (max_x - min_x).max(1e-4)).clamp(0.0, 1.0) * (gw - 1) as f32;
        let v = ((wz - min_z) / (max_z - min_z).max(1e-4)).clamp(0.0, 1.0) * (gh - 1) as f32;
        let x0 = (u.floor() as usize).min(gw - 1);
        let z0 = (v.floor() as usize).min(gh - 1);
        let x1 = (x0 + 1).min(gw - 1);
        let z1 = (z0 + 1).min(gh - 1);
        let fx = u.fract();
        let fz = v.fract();
        let s00 = terrain_samples[z0 * gw + x0];
        let s10 = terrain_samples[z0 * gw + x1];
        let s01 = terrain_samples[z1 * gw + x0];
        let s11 = terrain_samples[z1 * gw + x1];
        let lerp4 = |a: [f32; 4], b: [f32; 4], t: f32| {
            [
                a[0] + (b[0] - a[0]) * t,
                a[1] + (b[1] - a[1]) * t,
                a[2] + (b[2] - a[2]) * t,
                a[3] + (b[3] - a[3]) * t,
            ]
        };
        let res = lerp4(lerp4(s00, s10, fx), lerp4(s01, s11, fx), fz);
        let n_len = (res[1] * res[1] + (res[2] + 1e-5).powi(2) + res[3] * res[3])
            .sqrt()
            .max(1e-6);
        (res[0], (res[2] + 1e-5) / n_len)
    };

    let center_x = 0.5 * (min_x + max_x);
    let center_z = 0.5 * (min_z + max_z);
    for cell_idx in 0..(cells_x * cells_z) {
        let ix = (cell_idx % cells_x) as i32 - (cells_x / 2) as i32;
        let iz = (cell_idx / cells_x) as i32 - (cells_z / 2) as i32;
        let base_x = center_x + (ix as f32 + 0.5) * cell_size;
        let base_z = center_z + (iz as f32 + 0.5) * cell_size;
        let ix_world = (base_x / cell_size).floor() as i32;
        let iz_world = (base_z / cell_size).floor() as i32;
        let clump_density = deterministic_cell_hash(ix_world, iz_world, 5);
        if clump_density < uniform.density_and_width[0] {
            continue;
        }
        let blades_in_cell = 8 + (clump_density * uniform.density_and_width[1]) as u32;
        for b in 0..blades_in_cell {
            if out.len() >= max_blades {
                return out;
            }
            let rx = deterministic_cell_hash(ix_world, iz_world, 100 + b * 3);
            let rz = deterministic_cell_hash(ix_world, iz_world, 101 + b * 3);
            let rv = deterministic_cell_hash(ix_world, iz_world, 102 + b * 3);
            let wx = base_x + (rx - 0.5) * cell_size * 1.15;
            let wz = base_z + (rz - 0.5) * cell_size * 1.15;
            if wx < min_x + 0.30 || wx > max_x - 0.30 || wz < min_z + 0.30 || wz > max_z - 0.30 {
                continue;
            }
            let (wy, ny) = sample_terrain(wx, wz);
            if wy <= water_cutoff || ny < min_ny {
                continue;
            }
            let yaw = rx * std::f32::consts::TAU;
            let h = uniform.slope_and_blade[2]
                + (uniform.slope_and_blade[3] - uniform.slope_and_blade[2]) * rv;
            let hw = uniform.density_and_width[2]
                + (uniform.density_and_width[3] - uniform.density_and_width[2]) * (1.0 - rv);
            let lean = uniform.wind_and_lean[0]
                + (uniform.wind_and_lean[1] - uniform.wind_and_lean[0]) * rz;
            let warm = rv * 0.45 + clump_density * 0.25;
            out.push(GrassBladeInstance {
                root_height: [wx, wy - uniform.wind_and_lean[2], wz, h],
                dir_width: [yaw.cos(), yaw.sin(), hw, lean],
                tint_phase: [
                    0.15 + 0.14 * warm,
                    0.27 + 0.13 * (1.0 - warm * 0.4),
                    0.08 + 0.04 * (1.0 - warm),
                    (rx + rz) * std::f32::consts::TAU,
                ],
            });
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_scatter_centers_on_nonzero_bounds() {
        let min_xz = [-64.0_f32, -26.0_f32];
        let max_xz = [32.0_f32, 70.0_f32];
        let cfg = GrassScatterConfig {
            cell_size_m: 4.0,
            max_blades_per_cell: 4.0,
            ..GrassScatterConfig::default()
        };
        let uniform = cfg.to_uniform(min_xz, max_xz, (4, 4), 10_000);
        let samples = vec![[2.0_f32, 0.0, 1.0, 0.0]; 16];
        let blades = cpu_scatter_grass_blades(&samples, &uniform);
        assert!(!blades.is_empty(), "expected grass blades for non-zero bounds");
        let mean_x = blades.iter().map(|b| b.root_height[0]).sum::<f32>() / blades.len() as f32;
        let mean_z = blades.iter().map(|b| b.root_height[2]).sum::<f32>() / blades.len() as f32;
        assert!((mean_x - (-16.0)).abs() < 8.0, "mean_x={mean_x}");
        assert!((mean_z - 22.0).abs() < 8.0, "mean_z={mean_z}");
    }
}
