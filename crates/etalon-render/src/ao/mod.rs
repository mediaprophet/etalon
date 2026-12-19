//! Half-resolution temporal multi-ring GTAO + Bent Normals + Screen-Space Contact Shadows.
//!
//! Packs GTAO visibility (`R`), octahedral world-space bent normal (`G, B`), and short-range
//! screen-space sun contact shadow (`A`) into a single `Rgba8Unorm` target so `mesh.wgsl` stays
//! within WebGL2's 14 combined texture unit budget.

const IDENTITY_MAT4: [[f32; 4]; 4] = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct AoUniform {
    /// Half-resolution width, height, and their reciprocals.
    pub viewport: [f32; 4],
    /// Camera eye XYZ; W is sample quality tier (`4`, `8`, or `12`).
    pub eye: [f32; 4],
    /// XYZ forward basis; W is internal `AODEPTH_LOG1P_BA16` encoding version (`1.0`).
    pub camera_forward: [f32; 4],
    /// XYZ right basis; W is temporal frame phase (`0..63`).
    pub camera_right: [f32; 4],
    /// XYZ up basis; W is temporal history blend alpha (`0.0` on reset, up to `0.85`).
    pub camera_up: [f32; 4],
    /// World-space radius, strength, world-space bias, enabled.
    pub params: [f32; 4],
    /// Far distance, log2(1 + depth) per BA16 code, tan(vertical FOV / 2), aspect.
    pub depth: [f32; 4],
    /// Primary directional sun vector XYZ; W is screen-space contact shadow strength (`0..1`).
    pub sun_and_contact: [f32; 4],
    /// Previous frame's camera view-projection matrix for temporal reprojection.
    pub prev_view_projection: [[f32; 4]; 4],
}

const _: [(); 192] = [(); std::mem::size_of::<AoUniform>()];

impl AoUniform {
    /// Enriches a base `AoUniform` with primary sun direction, contact-shadow strength,
    /// temporal frame phase, history blend weight, and previous-frame view-projection matrix.
    #[inline]
    pub fn with_temporal_and_sun(
        mut self,
        sun_dir: [f32; 3],
        contact_shadow_strength: f32,
        frame_phase: u32,
        temporal_blend_alpha: f32,
        prev_view_projection: [[f32; 4]; 4],
    ) -> Self {
        self.camera_right[3] = (frame_phase % 64) as f32;
        self.camera_up[3] = if temporal_blend_alpha.is_finite() {
            temporal_blend_alpha.clamp(0.0, 0.90)
        } else {
            0.0
        };
        let strength = if contact_shadow_strength.is_finite() {
            contact_shadow_strength.clamp(0.0, 1.0)
        } else {
            0.0
        };
        self.sun_and_contact = [sun_dir[0], sun_dir[1], sun_dir[2], strength];
        self.prev_view_projection = prev_view_projection;
        self
    }

    /// Default neutral sun/temporal tail (identity `prev_view_projection`, zero temporal blend).
    #[inline]
    pub const fn default_prev_view_projection() -> [[f32; 4]; 4] {
        IDENTITY_MAT4
    }
}

pub struct AoTargets<R> {
    _depth_texture: etalon::Texture,
    depth_view: etalon::TextureView,
    _normal_texture: etalon::Texture,
    normal_view: etalon::TextureView,
    _raw_ao_texture: etalon::Texture,
    raw_ao_view: etalon::TextureView,
    ao_output_texture: etalon::Texture,
    ao_output_view: etalon::TextureView,
    history_texture: etalon::Texture,
    _history_view: etalon::TextureView,
    _reservation: R,
    depth_prepass: etalon::RenderPipeline,
    ao_pipeline: etalon::RenderPipeline,
    ao_generate_bind: etalon::BindGroup,
    denoise_pipeline: etalon::RenderPipeline,
    denoise_bind: etalon::BindGroup,
    width: u32,
    height: u32,
}

impl<R> AoTargets<R> {
    /// Allocates GTAO/normal/history targets at half resolution; `None` if VRAM reservation is refused.
    #[allow(clippy::too_many_arguments)]
    pub fn try_new(
        device: &etalon::Device,
        width: u32,
        height: u32,
        camera_layout: &etalon::BindGroupLayout,
        model_layout: &etalon::BindGroupLayout,
        instance_layout: &etalon::BindGroupLayout,
        material_layout: &etalon::BindGroupLayout,
        _texture_layout: &etalon::BindGroupLayout,
        uniform_buf: &etalon::Buffer,
        copy_source: bool,
        reserve: impl FnOnce(u64) -> Option<R>,
    ) -> Option<Self> {
        let bytes = target_bytes(width, height)?;
        let (width, height) = half_extent(width, height);
        let reservation = reserve(bytes)?;

        let size = etalon::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };
        let depth_texture = device.create_texture(&etalon::TextureDescriptor {
            label: Some("qualia-ao-depth-half"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: etalon::TextureDimension::D2,
            format: etalon::TextureFormat::Depth32Float,
            usage: etalon::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let depth_view = depth_texture.create_view(&etalon::TextureViewDescriptor::default());
        let normal_usage = etalon::TextureUsages::RENDER_ATTACHMENT
            | etalon::TextureUsages::TEXTURE_BINDING
            | if copy_source {
                etalon::TextureUsages::COPY_SRC
            } else {
                etalon::TextureUsages::empty()
            };
        let normal_texture = device.create_texture(&etalon::TextureDescriptor {
            label: Some("qualia-ao-normal-log1p-ba16-v1-half"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: etalon::TextureDimension::D2,
            format: etalon::TextureFormat::Rgba8Unorm,
            usage: normal_usage,
            view_formats: &[],
        });
        let normal_view = normal_texture.create_view(&etalon::TextureViewDescriptor::default());
        let raw_ao_texture = device.create_texture(&etalon::TextureDescriptor {
            label: Some("qualia-gtao-raw-rgba8-half"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: etalon::TextureDimension::D2,
            format: etalon::TextureFormat::Rgba8Unorm,
            usage: etalon::TextureUsages::RENDER_ATTACHMENT
                | etalon::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let raw_ao_view = raw_ao_texture.create_view(&etalon::TextureViewDescriptor::default());
        let ao_output_texture = device.create_texture(&etalon::TextureDescriptor {
            label: Some("qualia-gtao-denoised-rgba8-half"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: etalon::TextureDimension::D2,
            format: etalon::TextureFormat::Rgba8Unorm,
            usage: etalon::TextureUsages::RENDER_ATTACHMENT
                | etalon::TextureUsages::TEXTURE_BINDING
                | etalon::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let ao_output_view =
            ao_output_texture.create_view(&etalon::TextureViewDescriptor::default());
        let history_texture = device.create_texture(&etalon::TextureDescriptor {
            label: Some("qualia-gtao-history-rgba8-half"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: etalon::TextureDimension::D2,
            format: etalon::TextureFormat::Rgba8Unorm,
            usage: etalon::TextureUsages::TEXTURE_BINDING | etalon::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let history_view = history_texture.create_view(&etalon::TextureViewDescriptor::default());

        let depth_prepass_layout =
            device.create_pipeline_layout(&etalon::PipelineLayoutDescriptor {
                label: Some("qualia-ao-depth-normal-pipeline-layout"),
                bind_group_layouts: &[
                    Some(camera_layout),
                    Some(model_layout),
                    Some(material_layout),
                    Some(instance_layout),
                ],
                immediate_size: 0,
            });
        let prepass_shader = device.create_shader_module(etalon::ShaderModuleDescriptor {
            label: Some("qualia-ao-depth-normal-wgsl"),
            source: etalon::ShaderSource::Wgsl(include_str!("../shaders/ao_prepass.wgsl").into()),
        });
        let position_layout = etalon::VertexBufferLayout {
            array_stride: 12,
            step_mode: etalon::VertexStepMode::Vertex,
            attributes: &[etalon::VertexAttribute {
                format: etalon::VertexFormat::Float32x3,
                offset: 0,
                shader_location: 0,
            }],
        };
        let normal_layout = etalon::VertexBufferLayout {
            array_stride: 12,
            step_mode: etalon::VertexStepMode::Vertex,
            attributes: &[etalon::VertexAttribute {
                format: etalon::VertexFormat::Float32x3,
                offset: 0,
                shader_location: 1,
            }],
        };
        let color_layout = etalon::VertexBufferLayout {
            array_stride: 16,
            step_mode: etalon::VertexStepMode::Vertex,
            attributes: &[etalon::VertexAttribute {
                format: etalon::VertexFormat::Float32x4,
                offset: 0,
                shader_location: 2,
            }],
        };
        let uv_layout = etalon::VertexBufferLayout {
            array_stride: 8,
            step_mode: etalon::VertexStepMode::Vertex,
            attributes: &[etalon::VertexAttribute {
                format: etalon::VertexFormat::Float32x2,
                offset: 0,
                shader_location: 3,
            }],
        };
        let skin_morph_layout = crate::skeletal::GpuSkinMorphVertex::vertex_buffer_layout();
        let depth_prepass = device.create_render_pipeline(&etalon::RenderPipelineDescriptor {
            label: Some("qualia-ao-depth-normal-prepass"),
            layout: Some(&depth_prepass_layout),
            vertex: etalon::VertexState {
                module: &prepass_shader,
                entry_point: Some("vertex_main"),
                compilation_options: Default::default(),
                buffers: &[
                    Some(position_layout),
                    Some(normal_layout),
                    Some(color_layout),
                    Some(uv_layout),
                    Some(skin_morph_layout),
                ],
            },
            fragment: Some(etalon::FragmentState {
                module: &prepass_shader,
                entry_point: Some("fragment_main"),
                compilation_options: Default::default(),
                targets: &[Some(etalon::ColorTargetState {
                    format: etalon::TextureFormat::Rgba8Unorm,
                    blend: None,
                    write_mask: etalon::ColorWrites::ALL,
                })],
            }),
            primitive: etalon::PrimitiveState {
                topology: etalon::PrimitiveTopology::TriangleList,
                ..Default::default()
            },
            depth_stencil: Some(etalon::DepthStencilState {
                format: etalon::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(etalon::CompareFunction::Less),
                stencil: etalon::StencilState::default(),
                bias: etalon::DepthBiasState::default(),
            }),
            multisample: etalon::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let tex_entry = |binding| etalon::BindGroupLayoutEntry {
            binding,
            visibility: etalon::ShaderStages::FRAGMENT,
            ty: etalon::BindingType::Texture {
                sample_type: etalon::TextureSampleType::Float { filterable: false },
                view_dimension: etalon::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let uniform_entry = |binding| etalon::BindGroupLayoutEntry {
            binding,
            visibility: etalon::ShaderStages::FRAGMENT,
            ty: etalon::BindingType::Buffer {
                ty: etalon::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: std::num::NonZeroU64::new(std::mem::size_of::<AoUniform>() as u64),
            },
            count: None,
        };

        let depth_normal_layout =
            device.create_bind_group_layout(&etalon::BindGroupLayoutDescriptor {
                label: Some("qualia-gtao-input-layout"),
                entries: &[tex_entry(0), uniform_entry(1)],
            });
        let ao_layout = device.create_pipeline_layout(&etalon::PipelineLayoutDescriptor {
            label: Some("qualia-gtao-pipeline-layout"),
            bind_group_layouts: &[Some(&depth_normal_layout)],
            immediate_size: 0,
        });
        let ao_shader = device.create_shader_module(etalon::ShaderModuleDescriptor {
            label: Some("qualia-gtao-generate-wgsl"),
            source: etalon::ShaderSource::Wgsl(include_str!("../shaders/ao_generate.wgsl").into()),
        });
        let ao_pipeline = device.create_render_pipeline(&etalon::RenderPipelineDescriptor {
            label: Some("qualia-gtao-evaluate-half-resolution"),
            layout: Some(&ao_layout),
            vertex: etalon::VertexState {
                module: &ao_shader,
                entry_point: Some("vertex_main"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(etalon::FragmentState {
                module: &ao_shader,
                entry_point: Some("fragment_main"),
                compilation_options: Default::default(),
                targets: &[Some(etalon::ColorTargetState {
                    format: etalon::TextureFormat::Rgba8Unorm,
                    blend: None,
                    write_mask: etalon::ColorWrites::ALL,
                })],
            }),
            primitive: etalon::PrimitiveState {
                topology: etalon::PrimitiveTopology::TriangleList,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: etalon::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        let ao_generate_bind = device.create_bind_group(&etalon::BindGroupDescriptor {
            label: Some("qualia-gtao-generate-inputs"),
            layout: &depth_normal_layout,
            entries: &[
                etalon::BindGroupEntry {
                    binding: 0,
                    resource: etalon::BindingResource::TextureView(&normal_view),
                },
                etalon::BindGroupEntry {
                    binding: 1,
                    resource: uniform_buf.as_entire_binding(),
                },
            ],
        });

        let denoise_layout = device.create_bind_group_layout(&etalon::BindGroupLayoutDescriptor {
            label: Some("qualia-gtao-temporal-denoise-layout"),
            entries: &[tex_entry(0), tex_entry(1), tex_entry(2), uniform_entry(3)],
        });
        let denoise_pipeline_layout =
            device.create_pipeline_layout(&etalon::PipelineLayoutDescriptor {
                label: Some("qualia-gtao-temporal-denoise-pipeline-layout"),
                bind_group_layouts: &[Some(&denoise_layout)],
                immediate_size: 0,
            });
        let denoise_shader = device.create_shader_module(etalon::ShaderModuleDescriptor {
            label: Some("qualia-gtao-temporal-denoise-wgsl"),
            source: etalon::ShaderSource::Wgsl(
                include_str!("../shaders/ao_temporal_denoise.wgsl").into(),
            ),
        });
        let denoise_pipeline = device.create_render_pipeline(&etalon::RenderPipelineDescriptor {
            label: Some("qualia-gtao-temporal-denoise-half-resolution"),
            layout: Some(&denoise_pipeline_layout),
            vertex: etalon::VertexState {
                module: &denoise_shader,
                entry_point: Some("vertex_main"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(etalon::FragmentState {
                module: &denoise_shader,
                entry_point: Some("fragment_main"),
                compilation_options: Default::default(),
                targets: &[Some(etalon::ColorTargetState {
                    format: etalon::TextureFormat::Rgba8Unorm,
                    blend: None,
                    write_mask: etalon::ColorWrites::ALL,
                })],
            }),
            primitive: etalon::PrimitiveState {
                topology: etalon::PrimitiveTopology::TriangleList,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: etalon::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        let denoise_bind = device.create_bind_group(&etalon::BindGroupDescriptor {
            label: Some("qualia-gtao-temporal-denoise-inputs"),
            layout: &denoise_layout,
            entries: &[
                etalon::BindGroupEntry {
                    binding: 0,
                    resource: etalon::BindingResource::TextureView(&raw_ao_view),
                },
                etalon::BindGroupEntry {
                    binding: 1,
                    resource: etalon::BindingResource::TextureView(&normal_view),
                },
                etalon::BindGroupEntry {
                    binding: 2,
                    resource: etalon::BindingResource::TextureView(&history_view),
                },
                etalon::BindGroupEntry {
                    binding: 3,
                    resource: uniform_buf.as_entire_binding(),
                },
            ],
        });

        Some(Self {
            _depth_texture: depth_texture,
            depth_view,
            _normal_texture: normal_texture,
            normal_view,
            _raw_ao_texture: raw_ao_texture,
            raw_ao_view,
            ao_output_texture,
            ao_output_view,
            history_texture,
            _history_view: history_view,
            _reservation: reservation,
            depth_prepass,
            ao_pipeline,
            ao_generate_bind,
            denoise_pipeline,
            denoise_bind,
            width,
            height,
        })
    }

    /// Records the 3-stage GTAO pipeline: depth/normal prepass -> GTAO + bent-normal + contact-shadow
    /// generation -> spatial bilateral + temporal reprojection denoise -> history snapshot copy.
    pub fn record(
        &self,
        encoder: &mut etalon::CommandEncoder,
        draw: impl FnOnce(&mut etalon::RenderPass<'_>),
    ) {
        let mut prepass = encoder.begin_render_pass(&etalon::RenderPassDescriptor {
            label: Some("qualia-ao-depth-normal-prepass"),
            color_attachments: &[Some(etalon::RenderPassColorAttachment {
                view: &self.normal_view,
                depth_slice: None,
                resolve_target: None,
                ops: etalon::Operations {
                    load: etalon::LoadOp::Clear(etalon::Color {
                        r: 0.5,
                        g: 0.5,
                        b: 0.0,
                        a: 0.0,
                    }),
                    store: etalon::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(etalon::RenderPassDepthStencilAttachment {
                view: &self.depth_view,
                depth_ops: Some(etalon::Operations {
                    load: etalon::LoadOp::Clear(1.0),
                    store: etalon::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            occlusion_query_set: None,
            multiview_mask: None,
            timestamp_writes: None,
        });
        prepass.set_pipeline(&self.depth_prepass);
        draw(&mut prepass);
        drop(prepass);

        let clear_neutral = etalon::Color {
            r: 1.0,
            g: 0.5,
            b: 0.5,
            a: 1.0,
        };
        let mut ao = encoder.begin_render_pass(&etalon::RenderPassDescriptor {
            label: Some("qualia-gtao-evaluate-half-resolution"),
            color_attachments: &[Some(etalon::RenderPassColorAttachment {
                view: &self.raw_ao_view,
                depth_slice: None,
                resolve_target: None,
                ops: etalon::Operations {
                    load: etalon::LoadOp::Clear(clear_neutral),
                    store: etalon::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            occlusion_query_set: None,
            multiview_mask: None,
            timestamp_writes: None,
        });
        ao.set_pipeline(&self.ao_pipeline);
        ao.set_bind_group(0, &self.ao_generate_bind, &[]);
        ao.draw(0..3, 0..1);
        drop(ao);

        let mut denoise = encoder.begin_render_pass(&etalon::RenderPassDescriptor {
            label: Some("qualia-gtao-temporal-denoise-half-resolution"),
            color_attachments: &[Some(etalon::RenderPassColorAttachment {
                view: &self.ao_output_view,
                depth_slice: None,
                resolve_target: None,
                ops: etalon::Operations {
                    load: etalon::LoadOp::Clear(clear_neutral),
                    store: etalon::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            occlusion_query_set: None,
            multiview_mask: None,
            timestamp_writes: None,
        });
        denoise.set_pipeline(&self.denoise_pipeline);
        denoise.set_bind_group(0, &self.denoise_bind, &[]);
        denoise.draw(0..3, 0..1);
        drop(denoise);

        // Snapshot denoised RGBA8 GTAO+bent-normal+contact-shadow output into history for next frame.
        encoder.copy_texture_to_texture(
            self.ao_output_texture.as_image_copy(),
            self.history_texture.as_image_copy(),
            etalon::Extent3d {
                width: self.width,
                height: self.height,
                depth_or_array_layers: 1,
            },
        );
    }

    /// Denoised RGBA8 GTAO + Bent Normal + Contact Shadow texture view.
    pub fn ao_view(&self) -> &etalon::TextureView {
        &self.ao_output_view
    }
    /// Internal transient RG8 oct normal / BA16 AODEPTH_LOG1P_BA16 depth view.
    pub fn normal_view(&self) -> &etalon::TextureView {
        &self.normal_view
    }
    /// Current target extent.
    pub fn extent(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// Test-only normal texture.
    pub fn normal_texture_for_test(&self) -> &etalon::Texture {
        &self._normal_texture
    }
}

pub fn half_extent(width: u32, height: u32) -> (u32, u32) {
    (width.div_ceil(2).max(1), height.div_ceil(2).max(1))
}

/// Target byte size (`Depth32Float` 4B + `Normal` 4B + `RawGtao` 4B + `Output` 4B + `History` 4B = 20B/half-res px).
pub fn target_bytes(width: u32, height: u32) -> Option<u64> {
    let (width, height) = half_extent(width, height);
    target_bytes_at_half(width, height)
}

/// Target bytes at half res.
pub fn target_bytes_at_half(width: u32, height: u32) -> Option<u64> {
    u64::from(width)
        .checked_mul(u64::from(height))?
        .checked_mul(20)
}
