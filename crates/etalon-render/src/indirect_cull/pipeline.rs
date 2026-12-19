use super::*;
/// GPU-resident compute pipeline and indirect stream buffers for `INSTANCE_CULL_INDIRECT_WGSL`.
pub struct IndirectCullPipelineGpu {
    pub pipeline: etalon::ComputePipeline,
    pub bind_group_layout: etalon::BindGroupLayout,
    pub uniform_buf: etalon::Buffer,
    pub instance_buf: etalon::Buffer,
    pub draw_commands_buf: etalon::Buffer,
    pub visible_mesh_buf: etalon::Buffer,
    pub visible_holo_buf: etalon::Buffer,
    pub visible_surfel_buf: etalon::Buffer,
    pub counters_buf: etalon::Buffer,
    pub hzb_texture: etalon::Texture,
    pub hzb_view: etalon::TextureView,
    pub max_instances: u32,
    pub hzb_mip_count: u32,
}

impl IndirectCullPipelineGpu {
    /// Creates the GPU indirect culling compute pipeline, stream buffers, and HZB pyramid texture.
    pub fn new(device: &etalon::Device, max_instances: u32, hzb_base_dim: u32) -> Self {
        let cap = max_instances.max(64) as u64;
        let hzb_dim = hzb_base_dim.max(16).next_power_of_two();
        let hzb_mip_count = (hzb_dim.ilog2() + 1).min(8);

        let shader = device.create_shader_module(etalon::ShaderModuleDescriptor {
            label: Some("qualia_instance_cull_indirect_wgsl"),
            source: etalon::ShaderSource::Wgsl(
                include_str!("../shaders/instance_cull_indirect.wgsl").into(),
            ),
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
                label: Some("qualia_indirect_cull_bgl"),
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
                    storage_entry(7, false),
                    etalon::BindGroupLayoutEntry {
                        binding: 8,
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
            label: Some("qualia_indirect_cull_pl"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let pipeline = device.create_compute_pipeline(&etalon::ComputePipelineDescriptor {
            label: Some("qualia_indirect_cull_pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        let uniform_buf = device.create_buffer(&etalon::BufferDescriptor {
            label: Some("qualia_indirect_cull_uniforms"),
            size: std::mem::size_of::<CullUniformsGpu>() as u64,
            usage: etalon::BufferUsages::UNIFORM | etalon::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let instance_buf = device.create_buffer(&etalon::BufferDescriptor {
            label: Some("qualia_indirect_cull_instances"),
            size: cap * std::mem::size_of::<InstanceCullDescriptor>() as u64,
            usage: etalon::BufferUsages::STORAGE | etalon::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let draw_commands_buf = device.create_buffer(&etalon::BufferDescriptor {
            label: Some("qualia_indirect_draw_commands"),
            size: cap * std::mem::size_of::<DrawIndexedIndirectCommand>() as u64,
            usage: etalon::BufferUsages::STORAGE
                | etalon::BufferUsages::INDIRECT
                | etalon::BufferUsages::COPY_DST
                | etalon::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let visible_mesh_buf = device.create_buffer(&etalon::BufferDescriptor {
            label: Some("qualia_visible_mesh_instances"),
            size: cap * 4,
            usage: etalon::BufferUsages::STORAGE | etalon::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let visible_holo_buf = device.create_buffer(&etalon::BufferDescriptor {
            label: Some("qualia_visible_holo_instances"),
            size: cap * 4,
            usage: etalon::BufferUsages::STORAGE | etalon::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let visible_surfel_buf = device.create_buffer(&etalon::BufferDescriptor {
            label: Some("qualia_visible_surfel_instances"),
            size: cap * 4,
            usage: etalon::BufferUsages::STORAGE | etalon::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let counters_buf = device.create_buffer(&etalon::BufferDescriptor {
            label: Some("qualia_indirect_stream_counters"),
            size: std::mem::size_of::<IndirectCullStreamCounts>() as u64,
            usage: etalon::BufferUsages::STORAGE
                | etalon::BufferUsages::COPY_DST
                | etalon::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let hzb_texture = device.create_texture(&etalon::TextureDescriptor {
            label: Some("qualia_hzb_depth_pyramid"),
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

        Self {
            pipeline,
            bind_group_layout,
            uniform_buf,
            instance_buf,
            draw_commands_buf,
            visible_mesh_buf,
            visible_holo_buf,
            visible_surfel_buf,
            counters_buf,
            hzb_texture,
            hzb_view,
            max_instances: cap as u32,
            hzb_mip_count,
        }
    }

    /// Returns the base dimension of the HZB mip 0 texture.
    pub fn hzb_base_dim(&self) -> u32 {
        self.hzb_texture.width()
    }

    /// Uploads a CPU-built HZB depth pyramid mip chain (`build_hzb_mip_chain_zero_heap`) into `hzb_texture`.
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

    /// Uploads cull uniforms and instance descriptors, resets stream counters, and dispatches
    /// `instance_cull_indirect.wgsl` against `asset_table_buffer`. Returns workgroup dispatches.
    pub fn dispatch_cull(
        &self,
        device: &etalon::Device,
        queue: &etalon::Queue,
        encoder: &mut etalon::CommandEncoder,
        asset_table_buffer: &etalon::Buffer,
        uniforms: &CullUniformsGpu,
        instances: &[InstanceCullDescriptor],
    ) -> u64 {
        let count = instances.len().min(self.max_instances as usize);
        if count == 0 {
            return 0;
        }
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(uniforms));
        queue.write_buffer(
            &self.instance_buf,
            0,
            bytemuck::cast_slice(&instances[..count]),
        );
        let zero_counts = IndirectCullStreamCounts::default();
        queue.write_buffer(&self.counters_buf, 0, bytemuck::bytes_of(&zero_counts));

        let bind_group = device.create_bind_group(&etalon::BindGroupDescriptor {
            label: Some("qualia_indirect_cull_bg"),
            layout: &self.bind_group_layout,
            entries: &[
                etalon::BindGroupEntry {
                    binding: 0,
                    resource: self.uniform_buf.as_entire_binding(),
                },
                etalon::BindGroupEntry {
                    binding: 1,
                    resource: self.instance_buf.as_entire_binding(),
                },
                etalon::BindGroupEntry {
                    binding: 2,
                    resource: asset_table_buffer.as_entire_binding(),
                },
                etalon::BindGroupEntry {
                    binding: 3,
                    resource: self.draw_commands_buf.as_entire_binding(),
                },
                etalon::BindGroupEntry {
                    binding: 4,
                    resource: self.visible_mesh_buf.as_entire_binding(),
                },
                etalon::BindGroupEntry {
                    binding: 5,
                    resource: self.visible_holo_buf.as_entire_binding(),
                },
                etalon::BindGroupEntry {
                    binding: 6,
                    resource: self.visible_surfel_buf.as_entire_binding(),
                },
                etalon::BindGroupEntry {
                    binding: 7,
                    resource: self.counters_buf.as_entire_binding(),
                },
                etalon::BindGroupEntry {
                    binding: 8,
                    resource: etalon::BindingResource::TextureView(&self.hzb_view),
                },
            ],
        });

        let workgroups = (count as u32).div_ceil(64).max(1);
        {
            let mut pass = encoder.begin_compute_pass(&etalon::ComputePassDescriptor {
                label: Some("qualia-hzb-indirect-cull"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(workgroups, 1, 1);
        }
        1
    }
}
