//! GPU-driven slab indirect culling and terrain-grounded grass scatter pipelines (`WP-SOTA-10`).
//!
//! Copyright (c) 2026 Timothy Charles Holborn — CC BY-NC-ND 4.0.

use bytemuck::{Pod, Zeroable};

use crate::biome_scatter::{SlabCullStats, SlabInstanceVertex};
use crate::indirect_cull::{CullUniformsGpu, DrawIndexedIndirectCommand, InstanceCullDescriptor};

/// 176-byte combined cull descriptor and source instance vertex for `slab_cull_indirect.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct SlabCullInputGpu {
    pub r: [f32; 4],
    pub d: [f32; 4],
    pub scale_radius: [f32; 4],
    /// `[asset_slot, alpha_tested_bit | ((rep_policy as u32) << 16), 0, 0]`.
    pub packed_ids: [u32; 4],
    /// `[alpha_salience, sigma_spectral, prev_lod_tier, 0.0]`.
    pub epistemic_and_lod: [f32; 4],
    pub vertex: SlabInstanceVertex,
}

const _: [(); 176] = [(); std::mem::size_of::<SlabCullInputGpu>()];

impl SlabCullInputGpu {
    #[inline]
    pub fn from_desc_and_vertex(
        desc: &InstanceCullDescriptor,
        vertex: SlabInstanceVertex,
        alpha_tested: bool,
    ) -> Self {
        let flags = u32::from(alpha_tested) | ((desc.rep_policy as u32) << 16);
        Self {
            r: desc.r,
            d: desc.d,
            scale_radius: desc.scale_radius,
            packed_ids: [desc.asset_id, flags, 0, 0],
            epistemic_and_lod: [
                desc.alpha_salience,
                desc.sigma_spectral,
                desc.prev_lod_tier,
                0.0,
            ],
            vertex,
        }
    }
}

/// 48-byte GPU telemetry counters written by `slab_cull_indirect.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct SlabCullCountersGpu {
    pub opaque_cmd_count: u32,
    pub alpha_cmd_count: u32,
    pub visible_instances: u32,
    pub frustum_culled: u32,
    pub hzb_occluded: u32,
    pub subpixel_culled: u32,
    pub lod_counts: [u32; 4],
    pub _pad: [u32; 2],
}

const _: [(); 48] = [(); std::mem::size_of::<SlabCullCountersGpu>()];

impl SlabCullCountersGpu {
    #[inline]
    pub const fn to_stats(self, total_instances: u32, gpu_dispatches: u64) -> SlabCullStats {
        SlabCullStats {
            total_instances,
            visible_instances: self.visible_instances,
            frustum_culled: self.frustum_culled,
            hzb_occluded: self.hzb_occluded,
            subpixel_culled: self.subpixel_culled,
            visible_groups: self.opaque_cmd_count.saturating_add(self.alpha_cmd_count),
            lod_counts: self.lod_counts,
            gpu_dispatches,
            used_gpu_compute: true,
        }
    }
}

/// GPU-driven 2-phase HZB indirect culling & compacted `SlabInstanceVertex` emitter.
pub struct SlabIndirectCullGpu {
    pub pipeline: etalon::ComputePipeline,
    pub bind_group_layout: etalon::BindGroupLayout,
    pub uniform_buf: etalon::Buffer,
    pub src_instances_buf: etalon::Buffer,
    pub opaque_draw_cmds_buf: etalon::Buffer,
    pub alpha_draw_cmds_buf: etalon::Buffer,
    pub out_instances_buf: etalon::Buffer,
    pub counters_buf: etalon::Buffer,
    pub hzb_texture: etalon::Texture,
    pub hzb_view: etalon::TextureView,
    pub max_instances: u32,
    pub hzb_mip_count: u32,
    pub uses_indirect_first_instance: bool,
}

impl SlabIndirectCullGpu {
    /// Creates the GPU slab indirect cull pipeline when compute + 6 storage buffers are supported.
    pub fn try_new(device: &etalon::Device, max_instances: u32, hzb_base_dim: u32) -> Option<Self> {
        let limits = device.limits();
        if limits.max_compute_workgroups_per_dimension == 0
            || limits.max_storage_buffers_per_shader_stage < 6
        {
            return None;
        }
        let cap = max_instances.max(64) as u64;
        let hzb_dim = hzb_base_dim.max(16).next_power_of_two();
        let hzb_mip_count = (hzb_dim.ilog2() + 1).min(8);
        let uses_indirect_first_instance = device
            .features()
            .contains(etalon::Features::INDIRECT_FIRST_INSTANCE);

        let shader = device.create_shader_module(etalon::ShaderModuleDescriptor {
            label: Some("qualia_slab_cull_indirect_wgsl"),
            source: etalon::ShaderSource::Wgsl(crate::shaders::SLAB_CULL_INDIRECT_WGSL.into()),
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
        let bind_group_layout =
            device.create_bind_group_layout(&etalon::BindGroupLayoutDescriptor {
                label: Some("qualia_slab_cull_indirect_bgl"),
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
                    storage_entry(2, true),
                    storage_entry(3, false),
                    storage_entry(4, false),
                    storage_entry(5, false),
                    storage_entry(6, false),
                    etalon::BindGroupLayoutEntry {
                        binding: 7,
                        visibility: etalon::ShaderStages::COMPUTE,
                        ty: etalon::BindingType::Texture {
                            sample_type: etalon::TextureSampleType::Float { filterable: false },
                            view_dimension: etalon::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                ],
            });
        let pipeline_layout = device.create_pipeline_layout(&etalon::PipelineLayoutDescriptor {
            label: Some("qualia_slab_cull_indirect_pl"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&etalon::ComputePipelineDescriptor {
            label: Some("qualia_slab_cull_indirect_pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        let uniform_buf = device.create_buffer(&etalon::BufferDescriptor {
            label: Some("qualia_slab_cull_uniforms"),
            size: std::mem::size_of::<CullUniformsGpu>() as u64,
            usage: etalon::BufferUsages::UNIFORM | etalon::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let src_instances_buf = device.create_buffer(&etalon::BufferDescriptor {
            label: Some("qualia_slab_cull_src_instances"),
            size: cap * std::mem::size_of::<SlabCullInputGpu>() as u64,
            usage: etalon::BufferUsages::STORAGE | etalon::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let cmd_size = cap * std::mem::size_of::<DrawIndexedIndirectCommand>() as u64;
        let cmd_usage = etalon::BufferUsages::STORAGE
            | etalon::BufferUsages::INDIRECT
            | etalon::BufferUsages::COPY_DST
            | etalon::BufferUsages::COPY_SRC;
        let opaque_draw_cmds_buf = device.create_buffer(&etalon::BufferDescriptor {
            label: Some("qualia_slab_opaque_draw_indirect"),
            size: cmd_size,
            usage: cmd_usage,
            mapped_at_creation: false,
        });
        let alpha_draw_cmds_buf = device.create_buffer(&etalon::BufferDescriptor {
            label: Some("qualia_slab_alpha_draw_indirect"),
            size: cmd_size,
            usage: cmd_usage,
            mapped_at_creation: false,
        });
        let out_instances_buf = device.create_buffer(&etalon::BufferDescriptor {
            label: Some("qualia_slab_compacted_instances"),
            size: cap * std::mem::size_of::<SlabInstanceVertex>() as u64,
            usage: etalon::BufferUsages::STORAGE
                | etalon::BufferUsages::VERTEX
                | etalon::BufferUsages::COPY_DST
                | etalon::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let counters_buf = device.create_buffer(&etalon::BufferDescriptor {
            label: Some("qualia_slab_cull_counters"),
            size: std::mem::size_of::<SlabCullCountersGpu>() as u64,
            usage: etalon::BufferUsages::STORAGE
                | etalon::BufferUsages::COPY_DST
                | etalon::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let hzb_texture = device.create_texture(&etalon::TextureDescriptor {
            label: Some("qualia_slab_hzb_pyramid"),
            size: etalon::Extent3d {
                width: hzb_dim,
                height: hzb_dim,
                depth_or_array_layers: 1,
            },
            mip_level_count: hzb_mip_count,
            sample_count: 1,
            dimension: etalon::TextureDimension::D2,
            format: etalon::TextureFormat::R32Float,
            usage: etalon::TextureUsages::TEXTURE_BINDING | etalon::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let hzb_view = hzb_texture.create_view(&etalon::TextureViewDescriptor::default());

        Some(Self {
            pipeline,
            bind_group_layout,
            uniform_buf,
            src_instances_buf,
            opaque_draw_cmds_buf,
            alpha_draw_cmds_buf,
            out_instances_buf,
            counters_buf,
            hzb_texture,
            hzb_view,
            max_instances: cap as u32,
            hzb_mip_count,
            uses_indirect_first_instance,
        })
    }

    pub fn hzb_base_dim(&self) -> u32 {
        self.hzb_texture.width()
    }

    pub fn upload_hzb_pyramid(
        &self,
        queue: &etalon::Queue,
        mip_texels: &[f32],
        mip_slices: &[(usize, u32, u32)],
        mip_count: usize,
    ) {
        let levels = mip_count
            .min(self.hzb_mip_count as usize)
            .min(mip_slices.len());
        for (mip, &(offset, w, h)) in mip_slices.iter().take(levels).enumerate() {
            let count = (w as usize).saturating_mul(h as usize);
            if count == 0 || offset + count > mip_texels.len() {
                continue;
            }
            let bytes = bytemuck::cast_slice(&mip_texels[offset..offset + count]);
            queue.write_texture(
                etalon::TexelCopyTextureInfo {
                    texture: &self.hzb_texture,
                    mip_level: mip as u32,
                    origin: etalon::Origin3d::ZERO,
                    aspect: etalon::TextureAspect::All,
                },
                bytes,
                etalon::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(w * 4),
                    rows_per_image: Some(h),
                },
                etalon::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
            );
        }
    }

    /// Clears indirect command slots and counters on GPU, uploads source instances, and dispatches
    /// `slab_cull_indirect.wgsl` to populate compacted `out_instances_buf` and indirect commands.
    pub fn dispatch_slab_cull(
        &self,
        device: &etalon::Device,
        queue: &etalon::Queue,
        encoder: &mut etalon::CommandEncoder,
        asset_table_buffer: &etalon::Buffer,
        uniforms: &CullUniformsGpu,
        inputs: &[SlabCullInputGpu],
    ) -> u64 {
        let count = inputs.len().min(self.max_instances as usize);
        if count == 0 {
            return 0;
        }
        let mut u = *uniforms;
        u.counts_and_flags[0] = count as u32;
        u.counts_and_flags[3] = u32::from(self.uses_indirect_first_instance);
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&u));
        queue.write_buffer(
            &self.src_instances_buf,
            0,
            bytemuck::cast_slice(&inputs[..count]),
        );

        let clear_bytes = (count as u64) * std::mem::size_of::<DrawIndexedIndirectCommand>() as u64;
        encoder.clear_buffer(&self.opaque_draw_cmds_buf, 0, Some(clear_bytes));
        encoder.clear_buffer(&self.alpha_draw_cmds_buf, 0, Some(clear_bytes));
        encoder.clear_buffer(&self.counters_buf, 0, None);

        let bind_group = device.create_bind_group(&etalon::BindGroupDescriptor {
            label: Some("qualia_slab_cull_indirect_bg"),
            layout: &self.bind_group_layout,
            entries: &[
                etalon::BindGroupEntry {
                    binding: 0,
                    resource: self.uniform_buf.as_entire_binding(),
                },
                etalon::BindGroupEntry {
                    binding: 1,
                    resource: self.src_instances_buf.as_entire_binding(),
                },
                etalon::BindGroupEntry {
                    binding: 2,
                    resource: asset_table_buffer.as_entire_binding(),
                },
                etalon::BindGroupEntry {
                    binding: 3,
                    resource: self.opaque_draw_cmds_buf.as_entire_binding(),
                },
                etalon::BindGroupEntry {
                    binding: 4,
                    resource: self.alpha_draw_cmds_buf.as_entire_binding(),
                },
                etalon::BindGroupEntry {
                    binding: 5,
                    resource: self.out_instances_buf.as_entire_binding(),
                },
                etalon::BindGroupEntry {
                    binding: 6,
                    resource: self.counters_buf.as_entire_binding(),
                },
                etalon::BindGroupEntry {
                    binding: 7,
                    resource: etalon::BindingResource::TextureView(&self.hzb_view),
                },
            ],
        });

        let workgroups = (count as u32).div_ceil(64).max(1);
        {
            let mut pass = encoder.begin_compute_pass(&etalon::ComputePassDescriptor {
                label: Some("qualia_slab_cull_indirect_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(workgroups, 1, 1);
        }
        1
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::indirect_cull::build_hzb_mip_chain_zero_heap;
    use crate::instance_culling::extract_frustum_planes;
    use crate::mesh_slab::{ResidentAssetEntry, SubmeshSlice};
    use crate::spatial_math::camera::{
        look_at_rh, orbit_eye_position_target, orbit_view_projection_with_near, CAMERA_NEAR_PLANE,
        CAMERA_TAN_HALF_FOV,
    };

    fn block_on_std<F: std::future::Future>(future: F) -> F::Output {
        let mut fut = std::pin::pin!(future);
        let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
        loop {
            if let std::task::Poll::Ready(out) = fut.as_mut().poll(&mut cx) {
                return out;
            }
            std::thread::yield_now();
        }
    }

    #[test]
    fn gpu_slab_cull_hzb_handles_divergent_mips_and_occludes_four_cliff_spheres() {
        let inst = etalon::Instance::new(etalon::InstanceDescriptor::new_without_display_handle());
        let Ok(adapter) =
            block_on_std(inst.request_adapter(&etalon::RequestAdapterOptions::default()))
        else {
            return;
        };
        let Ok((device, queue)) = block_on_std(adapter.request_device(&etalon::DeviceDescriptor {
            label: Some("slab-cull-test"),
            required_features: adapter.features() & etalon::Features::INDIRECT_FIRST_INSTANCE,
            required_limits: adapter.limits(),
            ..Default::default()
        })) else {
            return;
        };
        let Some(cull) = SlabIndirectCullGpu::try_new(&device, 64, 64) else {
            return;
        };
        let mut entry = ResidentAssetEntry::default();
        entry.lod_slices[0] = SubmeshSlice {
            first_index: 0,
            index_count: 36,
            base_vertex: 0,
            rep_kind: 0,
            aabb_min: [-1.0; 4],
            aabb_max: [1.0; 4],
        };
        let asset_buf = device.create_buffer(&etalon::BufferDescriptor {
            label: Some("test-assets"),
            size: std::mem::size_of::<ResidentAssetEntry>() as u64,
            usage: etalon::BufferUsages::STORAGE | etalon::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&asset_buf, 0, bytemuck::bytes_of(&entry));

        let (yaw, pitch, zoom, target) = (-0.30f32, 0.22f32, 8.6f32, [-0.15f32, 1.85, -0.75]);
        let vp = orbit_view_projection_with_near(
            yaw,
            pitch,
            zoom,
            target,
            512.0 / 320.0,
            CAMERA_NEAR_PLANE,
        );
        let eye = orbit_eye_position_target(yaw, pitch, zoom, target);
        let planes = extract_frustum_planes(&vp);
        let pvecs = std::array::from_fn(|i| {
            [
                planes[i].normal[0],
                planes[i].normal[1],
                planes[i].normal[2],
                planes[i].d,
            ]
        });
        // Cliff occluder across right half (x >= 40, y >= 24) at realistic depth 0.993.
        let mut mip0 = vec![1.0f32; 64 * 64];
        for y in 24..64 {
            for x in 40..64 {
                mip0[y * 64 + x] = 0.993;
            }
        }
        let mut pyr = vec![1.0f32; 64 * 64 * 2];
        let (_w, slices, mips) = build_hzb_mip_chain_zero_heap(&mip0, 64, 64, &mut pyr);
        cull.upload_hzb_pyramid(&queue, &pyr, &slices, mips);

        let uniforms = CullUniformsGpu {
            view_proj: vp,
            view_matrix: look_at_rh(eye, target, [0.0, 1.0, 0.0]),
            frustum_planes: pvecs,
            camera_pos_and_focal_px: [eye[0], eye[1], eye[2], 160.0 / CAMERA_TAN_HALF_FOV],
            viewport_and_hzb_dims: [512.0, 320.0, 64.0, 64.0],
            lod_thresholds_px: [72.0, 46.0, 28.0, 1.5],
            counts_and_flags: [6, mips as u32, 1, 0],
        };
        // Mix high-mip foreground logs (mip 5) with low-mip occluded cliff spheres (mip 1) in one subgroup.
        let inputs: Vec<SlabCullInputGpu> = [
            (-3.25f32, 1.60f32, 1.85f32, 0.95f32, 0.92f32),
            (-2.65, 1.65, 2.55, 0.80, 0.92),
            (3.65, 0.45, -0.55, 0.30, 0.30),
            (3.85, 0.55, -1.25, 0.30, 0.30),
            (3.55, 0.35, -1.95, 0.30, 0.30),
            (3.95, 0.50, -2.55, 0.30, 0.30),
        ]
        .iter()
        .map(|&(x, y, z, sc, lr)| {
            let mut d = InstanceCullDescriptor::default().with_translation([x, y, z], lr);
            d.scale_radius = [sc, sc, sc, lr];
            SlabCullInputGpu::from_desc_and_vertex(
                &d,
                SlabInstanceVertex::from_trs([x, y, z], 0.0, [sc; 3]),
                false,
            )
        })
        .collect();
        let mut enc = device.create_command_encoder(&etalon::CommandEncoderDescriptor::default());
        cull.dispatch_slab_cull(&device, &queue, &mut enc, &asset_buf, &uniforms, &inputs);
        let len = std::mem::size_of::<SlabCullCountersGpu>() as u64;
        let staging = device.create_buffer(&etalon::BufferDescriptor {
            label: Some("counters-readback"),
            size: len,
            usage: etalon::BufferUsages::COPY_DST | etalon::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        enc.copy_buffer_to_buffer(&cull.counters_buf, 0, &staging, 0, len);
        queue.submit(Some(enc.finish()));
        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(etalon::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = device.poll(etalon::PollType::wait_indefinitely());
        rx.recv().unwrap().unwrap();
        let view = slice.get_mapped_range().unwrap();
        let counters: SlabCullCountersGpu = *bytemuck::from_bytes(&view);
        drop(view);
        staging.unmap();
        assert_eq!(
            counters.visible_instances, 2,
            "foreground logs must stay visible: {counters:?}"
        );
        assert_eq!(
            counters.hzb_occluded, 4,
            "all 4 spheres behind cliff must be HZB-occluded: {counters:?}"
        );
    }
}
