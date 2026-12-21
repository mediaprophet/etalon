//! Live GPU visual, validation, and performance audit integration suite for `etalon-render`.
//!
//! Copyright (c) 2026 Timothy Charles Holborn — CC BY-NC-ND 4.0.

#[cfg(feature = "gpu")]
mod gpu_audit {
    use core::mem::size_of;
    use core::num::NonZeroU64;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;
    use std::time::Instant;

    use etalon_render::observer_lenses::{ObserverLensMode, ObserverLensUniform};
    use etalon_render::output_adaptation::{
        evaluate_output_adaptation_image, morton_encode_2d, pack_webgl2_morton_tile, CpuTexture2d,
        OutputAdaptationMode, OutputAdaptationUniforms, OutputTonemapCurve, OutputTransferCurve,
        OUTPUT_ADAPTATION_WGSL, OUTPUT_FLAG_ENABLE_DITHER, OUTPUT_FLAG_INPUT_IS_CIE_XYZ,
        OUTPUT_FLAG_INPUT_IS_REC2020, OUTPUT_FLAG_SURFACE_IS_SRGB_HW,
    };
    use etalon_render::studio_story::gate_story_v3::evaluate_harding_itur_bt1702_sequence;

    const WIDTH: u32 = 32;
    const HEIGHT: u32 = 32;
    const PIXEL_COUNT: usize = (WIDTH as usize) * (HEIGHT as usize);
    const BYTES_PER_F16_TEXEL: u32 = 8;
    const F16_BYTES_PER_ROW: u32 = WIDTH * BYTES_PER_F16_TEXEL;

    fn block_on_std<F: std::future::Future>(future: F) -> F::Output {
        use std::pin::pin;
        use std::task::{Context, Poll, Wake, Waker};
        use std::thread::{self, Thread};

        struct ThreadWaker(Thread);
        impl Wake for ThreadWaker {
            fn wake(self: Arc<Self>) {
                self.0.unpark();
            }
            fn wake_by_ref(self: &Arc<Self>) {
                self.0.unpark();
            }
        }

        let waker = Waker::from(Arc::new(ThreadWaker(thread::current())));
        let mut cx = Context::from_waker(&waker);
        let mut future = pin!(future);
        loop {
            match future.as_mut().poll(&mut cx) {
                Poll::Ready(output) => return output,
                Poll::Pending => thread::park(),
            }
        }
    }

    fn f32_to_f16_bits(value: f32) -> u16 {
        let bits = value.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xFF) as i32;
        let mant = bits & 0x007F_FFFF;

        if exp == 0xFF {
            return sign | 0x7C00 | if mant != 0 { 0x0200 } else { 0 };
        }
        let new_exp = exp - 127 + 15;
        if new_exp >= 31 {
            return sign | 0x7C00;
        }
        if new_exp <= 0 {
            if new_exp < -10 {
                return sign;
            }
            let m = (mant | 0x0080_0000) >> (14 - new_exp);
            return sign | (m as u16);
        }
        let round_bit = (mant >> 12) & 1;
        let rounded = (mant >> 13) + round_bit;
        if rounded >= 0x0400 {
            let e = (new_exp + 1) as u16;
            if e >= 31 {
                return sign | 0x7C00;
            }
            return sign | (e << 10);
        }
        sign | ((new_exp as u16) << 10) | (rounded as u16)
    }

    fn f16_bits_to_f32(bits: u16) -> f32 {
        let sign = u32::from(bits & 0x8000) << 16;
        let exp = u32::from((bits >> 10) & 0x1F);
        let mant = u32::from(bits & 0x03FF);
        let f32_bits = if exp == 0 {
            if mant == 0 {
                sign
            } else {
                let mut m = mant;
                let mut e_val: i32 = 127 - 14;
                while (m & 0x0400) == 0 {
                    m <<= 1;
                    e_val -= 1;
                }
                m &= 0x03FF;
                sign | ((e_val as u32) << 23) | (m << 13)
            }
        } else if exp == 31 {
            if mant == 0 {
                sign | 0x7F80_0000
            } else {
                sign | 0x7FC0_0000 | (mant << 13)
            }
        } else {
            let e32 = exp + (127 - 15);
            sign | (e32 << 23) | (mant << 13)
        };
        f32::from_bits(f32_bits)
    }

    fn encode_rgba16f_pixels(pixels: &[[f32; 4]]) -> (Vec<u8>, Vec<[f32; 4]>) {
        let mut bytes = Vec::with_capacity(pixels.len() * 8);
        let mut quantized = Vec::with_capacity(pixels.len());
        for px in pixels {
            let mut q = [0.0f32; 4];
            for (c_idx, &v) in px.iter().enumerate() {
                let h = f32_to_f16_bits(v);
                bytes.extend_from_slice(&h.to_le_bytes());
                q[c_idx] = f16_bits_to_f32(h);
            }
            quantized.push(q);
        }
        (bytes, quantized)
    }

    fn acquire_compute_adapter(instance: &etalon::Instance) -> Option<etalon::Adapter> {
        let mut candidates = Vec::new();
        for power in [
            etalon::PowerPreference::HighPerformance,
            etalon::PowerPreference::LowPower,
        ] {
            if let Ok(adapter) =
                block_on_std(instance.request_adapter(&etalon::RequestAdapterOptions {
                    power_preference: power,
                    compatible_surface: None,
                    force_fallback_adapter: false,
                    ..Default::default()
                }))
            {
                candidates.push(adapter);
            }
        }
        for adapter in block_on_std(instance.enumerate_adapters(etalon::Backends::all())) {
            candidates.push(adapter);
        }
        if let Ok(fallback) =
            block_on_std(instance.request_adapter(&etalon::RequestAdapterOptions {
                power_preference: etalon::PowerPreference::None,
                compatible_surface: None,
                force_fallback_adapter: true,
                ..Default::default()
            }))
        {
            candidates.push(fallback);
        }

        candidates.into_iter().find(|adapter| {
            let info = adapter.get_info();
            let limits = adapter.limits();
            info.backend != etalon::Backend::Noop
                && limits.max_compute_workgroup_size_x >= 8
                && limits.max_compute_workgroup_size_y >= 8
                && limits.max_compute_invocations_per_workgroup >= 64
                && limits.max_storage_buffers_per_shader_stage >= 1
                && limits.max_uniform_buffers_per_shader_stage >= 1
        })
    }

    fn upload_rgba16f_texture(
        queue: &etalon::Queue,
        texture: &etalon::Texture,
        pixels: &[[f32; 4]],
    ) -> Vec<[f32; 4]> {
        assert_eq!(pixels.len(), PIXEL_COUNT);
        let (bytes, quantized) = encode_rgba16f_pixels(pixels);
        queue.write_texture(
            etalon::TexelCopyTextureInfo {
                texture,
                mip_level: 0,
                origin: etalon::Origin3d::ZERO,
                aspect: etalon::TextureAspect::All,
            },
            &bytes,
            etalon::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(F16_BYTES_PER_ROW),
                rows_per_image: Some(HEIGHT),
            },
            etalon::Extent3d {
                width: WIDTH,
                height: HEIGHT,
                depth_or_array_layers: 1,
            },
        );
        quantized
    }

    fn dispatch_compute_and_readback(
        device: &etalon::Device,
        queue: &etalon::Queue,
        pipeline: &etalon::ComputePipeline,
        bind_group: &etalon::BindGroup,
        uniform_buffer: &etalon::Buffer,
        output_buffer: &etalon::Buffer,
        staging_buffer: &etalon::Buffer,
        uniforms: &OutputAdaptationUniforms,
    ) -> (Vec<[f32; 4]>, f64) {
        let out_bytes = (PIXEL_COUNT * size_of::<[f32; 4]>()) as u64;
        queue.write_buffer(uniform_buffer, 0, bytemuck::bytes_of(uniforms));

        let t0 = Instant::now();
        let mut encoder = device.create_command_encoder(&etalon::CommandEncoderDescriptor {
            label: Some("sota-visual-audit-compute-encoder"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&etalon::ComputePassDescriptor {
                label: Some("sota-visual-audit-compute-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, bind_group, &[]);
            pass.dispatch_workgroups(WIDTH / 8, HEIGHT / 8, 1);
        }
        encoder.copy_buffer_to_buffer(output_buffer, 0, staging_buffer, 0, out_bytes);
        let _submission = queue.submit(core::iter::once(encoder.finish()));

        let slice = staging_buffer.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(etalon::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        device
            .poll(etalon::PollType::wait_indefinitely())
            .expect("GPU compute device.poll must succeed");
        rx.recv()
            .expect("GPU compute map_async channel must deliver status")
            .expect("GPU compute buffer readback map_async must succeed");

        let mut out_pixels = vec![[0.0f32; 4]; PIXEL_COUNT];
        {
            let mapped = slice
                .get_mapped_range()
                .expect("GPU compute staging get_mapped_range must succeed");
            bytemuck::cast_slice_mut::<[f32; 4], u8>(&mut out_pixels)
                .copy_from_slice(&mapped[..(out_bytes as usize)]);
        }
        staging_buffer.unmap();
        let latency_ms = t0.elapsed().as_secs_f64() * 1000.0;
        (out_pixels, latency_ms)
    }

    fn assert_finite_non_degenerate(label: &str, pixels: &[[f32; 4]]) {
        assert_eq!(pixels.len(), PIXEL_COUNT, "{label}: pixel count mismatch");
        let mut energy = 0.0f64;
        let mut min_rgb = [f32::INFINITY; 3];
        let mut max_rgb = [f32::NEG_INFINITY; 3];
        for (idx, px) in pixels.iter().enumerate() {
            for c in 0..4 {
                assert!(
                    px[c].is_finite(),
                    "{label}: non-finite component ch={c} at pixel {idx}: {px:?}"
                );
            }
            for c in 0..3 {
                energy += f64::from(px[c].max(0.0));
                min_rgb[c] = min_rgb[c].min(px[c]);
                max_rgb[c] = max_rgb[c].max(px[c]);
            }
        }
        assert!(energy > 0.0, "{label}: total RGB energy must be > 0");
        let max_span = (max_rgb[0] - min_rgb[0])
            .max(max_rgb[1] - min_rgb[1])
            .max(max_rgb[2] - min_rgb[2]);
        assert!(
            max_span > 1.0e-3,
            "{label}: pixels must remain distinct across input values (max_span={max_span})"
        );
    }

    fn assert_max_abs_diff(label: &str, lhs: &[[f32; 4]], rhs: &[[f32; 4]], tol: f32) -> f32 {
        assert_eq!(lhs.len(), rhs.len(), "{label}: buffer length mismatch");
        let mut max_diff = 0.0f32;
        let mut worst_idx = 0usize;
        let mut worst_ch = 0usize;
        for (idx, (a, b)) in lhs.iter().zip(rhs.iter()).enumerate() {
            for c in 0..4 {
                assert!(
                    a[c].is_finite() && b[c].is_finite(),
                    "{label}: non-finite value at px={idx} ch={c}: lhs={a:?}, rhs={b:?}"
                );
                let d = (a[c] - b[c]).abs();
                if d > max_diff {
                    max_diff = d;
                    worst_idx = idx;
                    worst_ch = c;
                }
            }
        }
        assert!(
            max_diff < tol,
            "{label}: max_abs_diff={max_diff} >= {tol} at px={worst_idx} ch={worst_ch} (lhs={:?}, rhs={:?})",
            lhs[worst_idx],
            rhs[worst_idx]
        );
        max_diff
    }

    #[allow(clippy::too_many_arguments)]
    fn render_fullscreen_and_readback(
        device: &etalon::Device,
        queue: &etalon::Queue,
        pipeline: &etalon::RenderPipeline,
        bind_group: &etalon::BindGroup,
        uniform_buffer: &etalon::Buffer,
        render_target: &etalon::Texture,
        render_target_view: &etalon::TextureView,
        render_staging: &etalon::Buffer,
        uniforms: &OutputAdaptationUniforms,
    ) -> (Vec<[f32; 4]>, f64) {
        let render_staging_bytes = u64::from(F16_BYTES_PER_ROW) * u64::from(HEIGHT);
        queue.write_buffer(uniform_buffer, 0, bytemuck::bytes_of(uniforms));

        let t0 = Instant::now();
        let mut enc = device.create_command_encoder(&etalon::CommandEncoderDescriptor {
            label: Some("sota-oa-render-encoder"),
        });
        {
            let mut rpass = enc.begin_render_pass(&etalon::RenderPassDescriptor {
                label: Some("sota-oa-fullscreen-pass"),
                color_attachments: &[Some(etalon::RenderPassColorAttachment {
                    view: render_target_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: etalon::Operations {
                        load: etalon::LoadOp::Clear(etalon::Color::BLACK),
                        store: etalon::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                occlusion_query_set: None,
                timestamp_writes: None,
                multiview_mask: None,
            });
            rpass.set_pipeline(pipeline);
            rpass.set_bind_group(0, bind_group, &[]);
            rpass.draw(0..3, 0..1);
        }
        enc.copy_texture_to_buffer(
            etalon::TexelCopyTextureInfo {
                texture: render_target,
                mip_level: 0,
                origin: etalon::Origin3d::ZERO,
                aspect: etalon::TextureAspect::All,
            },
            etalon::TexelCopyBufferInfo {
                buffer: render_staging,
                layout: etalon::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(F16_BYTES_PER_ROW),
                    rows_per_image: Some(HEIGHT),
                },
            },
            etalon::Extent3d {
                width: WIDTH,
                height: HEIGHT,
                depth_or_array_layers: 1,
            },
        );
        let _submission = queue.submit(core::iter::once(enc.finish()));
        let slice = render_staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(etalon::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        device
            .poll(etalon::PollType::wait_indefinitely())
            .expect("GPU render device.poll must succeed");
        rx.recv()
            .expect("GPU render map_async channel must deliver status")
            .expect("GPU render readback map_async must succeed");

        let mut render_pixels = Vec::with_capacity(PIXEL_COUNT);
        {
            let mapped = slice
                .get_mapped_range()
                .expect("GPU render staging get_mapped_range must succeed");
            for chunk in mapped[..(render_staging_bytes as usize)].chunks_exact(8) {
                let r = f16_bits_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
                let g = f16_bits_to_f32(u16::from_le_bytes([chunk[2], chunk[3]]));
                let b = f16_bits_to_f32(u16::from_le_bytes([chunk[4], chunk[5]]));
                let a = f16_bits_to_f32(u16::from_le_bytes([chunk[6], chunk[7]]));
                render_pixels.push([r, g, b, a]);
            }
        }
        render_staging.unmap();
        let render_ms = t0.elapsed().as_secs_f64() * 1000.0;
        assert!(render_ms.is_finite() && render_ms >= 0.0);
        (render_pixels, render_ms)
    }

    pub fn run_live_gpu_audit() {
        assert!(
            !etalon::Instance::enabled_backend_features().is_empty(),
            "#[cfg(feature = \"gpu\")] requires at least one enabled Etalon GPU backend; silent skip is forbidden"
        );

        let instance =
            etalon::Instance::new(etalon::InstanceDescriptor::new_without_display_handle());
        let adapter = acquire_compute_adapter(&instance).expect(
            "#[cfg(feature = \"gpu\")] must acquire a real compute-capable non-Noop GPU adapter; silent skip is forbidden",
        );

        let adapter_info = adapter.get_info();
        assert_ne!(
            adapter_info.backend,
            etalon::Backend::Noop,
            "sota_gpu_output_adaptation_and_zero_validation_errors must not run on Backend::Noop"
        );
        let (device, queue) = block_on_std(adapter.request_device(&etalon::DeviceDescriptor {
            label: Some("sota-visual-audit-device"),
            required_features: etalon::Features::empty(),
            required_limits: etalon::Limits::default(),
            experimental_features: etalon::ExperimentalFeatures::disabled(),
            ..Default::default()
        }))
        .expect("request_device must succeed on discovered non-Noop adapter");

        let validation_errors = Arc::new(AtomicUsize::new(0));
        let counter_ref = Arc::clone(&validation_errors);
        device.on_uncaptured_error(Arc::new(move |err| {
            let count = counter_ref.fetch_add(1, Ordering::SeqCst) + 1;
            eprintln!("[sota_visual_audit] GPU uncaptured error #{count}: {err}");
        }));

        let shader_module = device.create_shader_module(etalon::ShaderModuleDescriptor {
            label: Some("output-adaptation-out01-06"),
            source: etalon::ShaderSource::Wgsl(OUTPUT_ADAPTATION_WGSL.into()),
        });
        let compile_info = block_on_std(shader_module.get_compilation_info());
        for msg in &compile_info.messages {
            assert_ne!(
                msg.message_type,
                etalon::CompilationMessageType::Error,
                "shader compilation error in OUTPUT_ADAPTATION_WGSL: {}",
                msg.message
            );
        }

        let compute_bgl = device.create_bind_group_layout(&etalon::BindGroupLayoutDescriptor {
            label: Some("sota-oa-compute-bgl"),
            entries: &[
                etalon::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: etalon::ShaderStages::COMPUTE,
                    ty: etalon::BindingType::Sampler(etalon::SamplerBindingType::Filtering),
                    count: None,
                },
                etalon::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: etalon::ShaderStages::COMPUTE,
                    ty: etalon::BindingType::Texture {
                        sample_type: etalon::TextureSampleType::Float { filterable: true },
                        view_dimension: etalon::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                etalon::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: etalon::ShaderStages::COMPUTE,
                    ty: etalon::BindingType::Texture {
                        sample_type: etalon::TextureSampleType::Float { filterable: true },
                        view_dimension: etalon::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                etalon::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: etalon::ShaderStages::COMPUTE,
                    ty: etalon::BindingType::Buffer {
                        ty: etalon::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(
                            size_of::<OutputAdaptationUniforms>() as u64
                        ),
                    },
                    count: None,
                },
                etalon::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: etalon::ShaderStages::COMPUTE,
                    ty: etalon::BindingType::Buffer {
                        ty: etalon::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(16),
                    },
                    count: None,
                },
                etalon::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: etalon::ShaderStages::COMPUTE,
                    ty: etalon::BindingType::Buffer {
                        ty: etalon::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(size_of::<ObserverLensUniform>() as u64),
                    },
                    count: None,
                },
                etalon::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: etalon::ShaderStages::COMPUTE,
                    ty: etalon::BindingType::Texture {
                        sample_type: etalon::TextureSampleType::Float { filterable: true },
                        view_dimension: etalon::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                etalon::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: etalon::ShaderStages::COMPUTE,
                    ty: etalon::BindingType::Texture {
                        sample_type: etalon::TextureSampleType::Float { filterable: true },
                        view_dimension: etalon::TextureViewDimension::D3,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });

        let compute_pipeline_layout =
            device.create_pipeline_layout(&etalon::PipelineLayoutDescriptor {
                label: Some("sota-oa-compute-layout"),
                bind_group_layouts: &[Some(&compute_bgl)],
                immediate_size: 0,
            });

        let compute_pipeline = device.create_compute_pipeline(&etalon::ComputePipelineDescriptor {
            label: Some("sota-oa-compute-pipeline"),
            layout: Some(&compute_pipeline_layout),
            module: &shader_module,
            entry_point: Some("cs_output_adaptation_pass"),
            compilation_options: etalon::PipelineCompilationOptions::default(),
            cache: None,
        });

        let tex_desc = |label| etalon::TextureDescriptor {
            label: Some(label),
            size: etalon::Extent3d {
                width: WIDTH,
                height: HEIGHT,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: etalon::TextureDimension::D2,
            format: etalon::TextureFormat::Rgba16Float,
            usage: etalon::TextureUsages::TEXTURE_BINDING | etalon::TextureUsages::COPY_DST,
            view_formats: &[],
        };
        let curr_tex = device.create_texture(&tex_desc("sota-oa-current-tex"));
        let prev_tex = device.create_texture(&tex_desc("sota-oa-prev-tex"));
        let curr_view = curr_tex.create_view(&etalon::TextureViewDescriptor::default());
        let prev_view = prev_tex.create_view(&etalon::TextureViewDescriptor::default());

        let sampler = device.create_sampler(&etalon::SamplerDescriptor {
            label: Some("sota-oa-sampler"),
            address_mode_u: etalon::AddressMode::ClampToEdge,
            address_mode_v: etalon::AddressMode::ClampToEdge,
            address_mode_w: etalon::AddressMode::ClampToEdge,
            mag_filter: etalon::FilterMode::Linear,
            min_filter: etalon::FilterMode::Linear,
            mipmap_filter: etalon::MipmapFilterMode::Nearest,
            ..Default::default()
        });

        let uniform_buffer = device.create_buffer(&etalon::BufferDescriptor {
            label: Some("sota-oa-uniforms"),
            size: size_of::<OutputAdaptationUniforms>() as u64,
            usage: etalon::BufferUsages::UNIFORM | etalon::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let out_bytes = (PIXEL_COUNT * size_of::<[f32; 4]>()) as u64;
        let output_buffer = device.create_buffer(&etalon::BufferDescriptor {
            label: Some("sota-oa-storage-out"),
            size: out_bytes,
            usage: etalon::BufferUsages::STORAGE | etalon::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let staging_buffer = device.create_buffer(&etalon::BufferDescriptor {
            label: Some("sota-oa-staging-readback"),
            size: out_bytes,
            usage: etalon::BufferUsages::MAP_READ | etalon::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let observer_lens_buffer = device.create_buffer(&etalon::BufferDescriptor {
            label: Some("sota-oa-observer-lens"),
            size: size_of::<ObserverLensUniform>() as u64,
            usage: etalon::BufferUsages::UNIFORM | etalon::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let default_lens = ObserverLensUniform::for_mode(ObserverLensMode::HumanPhotopic);
        queue.write_buffer(&observer_lens_buffer, 0, bytemuck::bytes_of(&default_lens));
        let lut_3d_tex = device.create_texture(&etalon::TextureDescriptor {
            label: Some("sota-oa-lut-3d"),
            size: etalon::Extent3d {
                width: 2,
                height: 2,
                depth_or_array_layers: 2,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: etalon::TextureDimension::D3,
            format: etalon::TextureFormat::Rgba8Unorm,
            usage: etalon::TextureUsages::TEXTURE_BINDING | etalon::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let lut_3d_view = lut_3d_tex.create_view(&etalon::TextureViewDescriptor::default());

        let compute_bind_group = device.create_bind_group(&etalon::BindGroupDescriptor {
            label: Some("sota-oa-compute-bg"),
            layout: &compute_bgl,
            entries: &[
                etalon::BindGroupEntry {
                    binding: 0,
                    resource: etalon::BindingResource::Sampler(&sampler),
                },
                etalon::BindGroupEntry {
                    binding: 1,
                    resource: etalon::BindingResource::TextureView(&curr_view),
                },
                etalon::BindGroupEntry {
                    binding: 2,
                    resource: etalon::BindingResource::TextureView(&prev_view),
                },
                etalon::BindGroupEntry {
                    binding: 3,
                    resource: uniform_buffer.as_entire_binding(),
                },
                etalon::BindGroupEntry {
                    binding: 4,
                    resource: output_buffer.as_entire_binding(),
                },
                etalon::BindGroupEntry {
                    binding: 5,
                    resource: observer_lens_buffer.as_entire_binding(),
                },
                etalon::BindGroupEntry {
                    binding: 6,
                    resource: etalon::BindingResource::TextureView(&prev_view),
                },
                etalon::BindGroupEntry {
                    binding: 7,
                    resource: etalon::BindingResource::TextureView(&lut_3d_view),
                },
            ],
        });

        let render_bgl = device.create_bind_group_layout(&etalon::BindGroupLayoutDescriptor {
            label: Some("sota-oa-render-bgl"),
            entries: &[
                etalon::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: etalon::ShaderStages::FRAGMENT,
                    ty: etalon::BindingType::Sampler(etalon::SamplerBindingType::Filtering),
                    count: None,
                },
                etalon::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: etalon::ShaderStages::FRAGMENT,
                    ty: etalon::BindingType::Texture {
                        sample_type: etalon::TextureSampleType::Float { filterable: true },
                        view_dimension: etalon::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                etalon::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: etalon::ShaderStages::FRAGMENT,
                    ty: etalon::BindingType::Texture {
                        sample_type: etalon::TextureSampleType::Float { filterable: true },
                        view_dimension: etalon::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                etalon::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: etalon::ShaderStages::FRAGMENT,
                    ty: etalon::BindingType::Buffer {
                        ty: etalon::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(
                            size_of::<OutputAdaptationUniforms>() as u64
                        ),
                    },
                    count: None,
                },
                etalon::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: etalon::ShaderStages::FRAGMENT,
                    ty: etalon::BindingType::Buffer {
                        ty: etalon::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(size_of::<ObserverLensUniform>() as u64),
                    },
                    count: None,
                },
                etalon::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: etalon::ShaderStages::FRAGMENT,
                    ty: etalon::BindingType::Texture {
                        sample_type: etalon::TextureSampleType::Float { filterable: true },
                        view_dimension: etalon::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                etalon::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: etalon::ShaderStages::FRAGMENT,
                    ty: etalon::BindingType::Texture {
                        sample_type: etalon::TextureSampleType::Float { filterable: true },
                        view_dimension: etalon::TextureViewDimension::D3,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let render_pipeline_layout =
            device.create_pipeline_layout(&etalon::PipelineLayoutDescriptor {
                label: Some("sota-oa-render-layout"),
                bind_group_layouts: &[Some(&render_bgl)],
                immediate_size: 0,
            });
        let render_pipeline = device.create_render_pipeline(&etalon::RenderPipelineDescriptor {
            label: Some("sota-oa-render-pipeline"),
            layout: Some(&render_pipeline_layout),
            vertex: etalon::VertexState {
                module: &shader_module,
                entry_point: Some("vs_output_adaptation"),
                compilation_options: etalon::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            fragment: Some(etalon::FragmentState {
                module: &shader_module,
                entry_point: Some("fs_output_adaptation"),
                compilation_options: etalon::PipelineCompilationOptions::default(),
                targets: &[Some(etalon::ColorTargetState {
                    format: etalon::TextureFormat::Rgba16Float,
                    blend: None,
                    write_mask: etalon::ColorWrites::ALL,
                })],
            }),
            primitive: etalon::PrimitiveState::default(),
            depth_stencil: None,
            multisample: etalon::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        let render_bind_group = device.create_bind_group(&etalon::BindGroupDescriptor {
            label: Some("sota-oa-render-bg"),
            layout: &render_bgl,
            entries: &[
                etalon::BindGroupEntry {
                    binding: 0,
                    resource: etalon::BindingResource::Sampler(&sampler),
                },
                etalon::BindGroupEntry {
                    binding: 1,
                    resource: etalon::BindingResource::TextureView(&curr_view),
                },
                etalon::BindGroupEntry {
                    binding: 2,
                    resource: etalon::BindingResource::TextureView(&prev_view),
                },
                etalon::BindGroupEntry {
                    binding: 3,
                    resource: uniform_buffer.as_entire_binding(),
                },
                etalon::BindGroupEntry {
                    binding: 5,
                    resource: observer_lens_buffer.as_entire_binding(),
                },
                etalon::BindGroupEntry {
                    binding: 6,
                    resource: etalon::BindingResource::TextureView(&prev_view),
                },
                etalon::BindGroupEntry {
                    binding: 7,
                    resource: etalon::BindingResource::TextureView(&lut_3d_view),
                },
            ],
        });
        let render_target = device.create_texture(&etalon::TextureDescriptor {
            label: Some("sota-oa-render-target"),
            size: etalon::Extent3d {
                width: WIDTH,
                height: HEIGHT,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: etalon::TextureDimension::D2,
            format: etalon::TextureFormat::Rgba16Float,
            usage: etalon::TextureUsages::RENDER_ATTACHMENT | etalon::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let render_target_view =
            render_target.create_view(&etalon::TextureViewDescriptor::default());
        let render_staging_bytes = u64::from(F16_BYTES_PER_ROW) * u64::from(HEIGHT);
        let render_staging = device.create_buffer(&etalon::BufferDescriptor {
            label: Some("sota-oa-render-staging"),
            size: render_staging_bytes,
            usage: etalon::BufferUsages::MAP_READ | etalon::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let eval_compute_render_cpu_parity =
            |label: &str,
             cpu_curr: &CpuTexture2d,
             cpu_prev: &CpuTexture2d,
             uniforms: &OutputAdaptationUniforms|
             -> (Vec<[f32; 4]>, Vec<[f32; 4]>, f64, f64, f32) {
                let (compute_px, cs_ms) = dispatch_compute_and_readback(
                    &device,
                    &queue,
                    &compute_pipeline,
                    &compute_bind_group,
                    &uniform_buffer,
                    &output_buffer,
                    &staging_buffer,
                    uniforms,
                );
                assert!(cs_ms.is_finite() && cs_ms >= 0.0);
                let (render_px, rs_ms) = render_fullscreen_and_readback(
                    &device,
                    &queue,
                    &render_pipeline,
                    &render_bind_group,
                    &uniform_buffer,
                    &render_target,
                    &render_target_view,
                    &render_staging,
                    uniforms,
                );
                let cpu_ref = evaluate_output_adaptation_image(cpu_curr, cpu_prev, uniforms);
                assert_max_abs_diff(
                    &format!("{label} Render vs Compute"),
                    &render_px,
                    &compute_px,
                    1.0e-2,
                );
                let cs_cpu_diff = assert_max_abs_diff(
                    &format!("{label} Compute vs CPU"),
                    &compute_px,
                    &cpu_ref.pixels,
                    1.0e-2,
                );
                let rs_cpu_diff = assert_max_abs_diff(
                    &format!("{label} Render vs CPU"),
                    &render_px,
                    &cpu_ref.pixels,
                    1.0e-2,
                );
                (
                    compute_px,
                    render_px,
                    cs_ms,
                    rs_ms,
                    cs_cpu_diff.max(rs_cpu_diff),
                )
            };

        // 1. OUT-01: CIE 1931 XYZ gradient -> Rec.2020 -> AgX SDR + IGN dither & ST-2084 PQ (Compute, Render, CPU parity).
        let mut xyz_gradient = Vec::with_capacity(PIXEL_COUNT);
        for y in 0..HEIGHT {
            for x in 0..WIDTH {
                let u = (x as f32 + 0.5) / WIDTH as f32;
                let v = (y as f32 + 0.5) / HEIGHT as f32;
                xyz_gradient.push([
                    0.10 + 1.40 * u,
                    0.08 + 1.15 * v,
                    0.05 + 0.90 * (1.0 - u),
                    1.0,
                ]);
            }
        }
        let xyz_quantized = upload_rgba16f_texture(&queue, &curr_tex, &xyz_gradient);
        let depth_ramp: Vec<[f32; 4]> = (0..PIXEL_COUNT)
            .map(|i| {
                let t = (i % (WIDTH as usize)) as f32 / (WIDTH as f32);
                [0.2 + 0.7 * t, 0.0, 0.0, 1.0]
            })
            .collect();
        let depth_quantized = upload_rgba16f_texture(&queue, &prev_tex, &depth_ramp);
        let cpu_curr = CpuTexture2d::new(WIDTH, HEIGHT, xyz_quantized);
        let cpu_prev = CpuTexture2d::new(WIDTH, HEIGHT, depth_quantized);

        let u_out01 = OutputAdaptationUniforms::from_viewport(
            OutputAdaptationMode::Out01Rec2020Hdr,
            WIDTH,
            HEIGHT,
        )
        .with_color_flags(OUTPUT_FLAG_INPUT_IS_CIE_XYZ | OUTPUT_FLAG_ENABLE_DITHER)
        .with_tonemap(OutputTonemapCurve::Agx)
        .with_transfer(OutputTransferCurve::Sdr)
        .with_anvil_hw_profile(3)
        .with_hdr_and_dither(1.15, 1.0, 100.0, 1000.0, 7);
        let (out01_gpu, out01_render, out01_ms, render_ms, max_abs_diff) =
            eval_compute_render_cpu_parity("OUT-01 AgX SDR", &cpu_curr, &cpu_prev, &u_out01);
        assert_finite_non_degenerate("OUT-01 AgX SDR Compute", &out01_gpu);
        assert_finite_non_degenerate("OUT-01 AgX SDR Render", &out01_render);

        let u_out01_pq = u_out01
            .with_tonemap(OutputTonemapCurve::Bypass)
            .with_transfer(OutputTransferCurve::St2084Pq)
            .with_hdr_and_dither(1.0, 0.0, 100.0, 10000.0, 0);
        let (out01_pq_gpu, out01_pq_render, out01_pq_ms, _, _) =
            eval_compute_render_cpu_parity("OUT-01 ST-2084 PQ", &cpu_curr, &cpu_prev, &u_out01_pq);
        assert_finite_non_degenerate("OUT-01 ST-2084 PQ Compute", &out01_pq_gpu);
        assert_finite_non_degenerate("OUT-01 ST-2084 PQ Render", &out01_pq_render);

        // 2. OUT-02: Fulldome Fisheye H5 (Compute, Render, CPU parity + dome mask verification).
        let u_out02 = OutputAdaptationUniforms::from_viewport(
            OutputAdaptationMode::Out02FulldomeFisheye,
            WIDTH,
            HEIGHT,
        )
        .with_color_flags(OUTPUT_FLAG_INPUT_IS_CIE_XYZ | OUTPUT_FLAG_SURFACE_IS_SRGB_HW)
        .with_tonemap(OutputTonemapCurve::PbrNeutral)
        .with_anvil_hw_profile(5)
        .with_fisheye(core::f32::consts::PI, 0.0, false);
        let (out02_gpu, out02_render, _, _, _) =
            eval_compute_render_cpu_parity("OUT-02 Fulldome H5", &cpu_curr, &cpu_prev, &u_out02);
        assert_finite_non_degenerate("OUT-02 Fulldome H5 Compute", &out02_gpu);
        assert_finite_non_degenerate("OUT-02 Fulldome H5 Render", &out02_render);
        let center_idx = (HEIGHT as usize / 2) * (WIDTH as usize) + (WIDTH as usize / 2);
        assert_eq!(
            out02_gpu[0][3], 0.0,
            "OUT-02 corner outside dome must mask alpha=0"
        );
        assert_eq!(
            out02_render[0][3], 0.0,
            "OUT-02 render corner outside dome must mask alpha=0"
        );
        assert!(
            out02_gpu[center_idx][3] > 0.99,
            "OUT-02 center inside dome must have alpha~1"
        );
        assert!(
            out02_render[center_idx][3] > 0.99,
            "OUT-02 render center inside dome must have alpha~1"
        );

        // 3. OUT-03: Plenoptic Quilt SLM phase + multi-view quilt parallax (Compute, Render, CPU parity).
        let u_out03 = OutputAdaptationUniforms::from_viewport(
            OutputAdaptationMode::Out03PlenopticQuilt,
            WIDTH,
            HEIGHT,
        )
        .with_color_flags(OUTPUT_FLAG_INPUT_IS_CIE_XYZ | OUTPUT_FLAG_SURFACE_IS_SRGB_HW)
        .with_tonemap(OutputTonemapCurve::Agx)
        .with_plenoptic_quilt(4, 3, 0.785_398_2, true, 0.532);
        let (out03_gpu, out03_render, _, _, _) = eval_compute_render_cpu_parity(
            "OUT-03 Plenoptic Quilt SLM",
            &cpu_curr,
            &cpu_prev,
            &u_out03,
        );
        assert_finite_non_degenerate("OUT-03 Plenoptic Quilt SLM Compute", &out03_gpu);
        assert_finite_non_degenerate("OUT-03 Plenoptic Quilt SLM Render", &out03_render);

        let u_out03_parallax = OutputAdaptationUniforms::from_viewport(
            OutputAdaptationMode::Out03PlenopticQuilt,
            WIDTH,
            HEIGHT,
        )
        .with_color_flags(OUTPUT_FLAG_INPUT_IS_CIE_XYZ | OUTPUT_FLAG_SURFACE_IS_SRGB_HW)
        .with_tonemap(OutputTonemapCurve::Bypass)
        .with_plenoptic_quilt(4, 2, 0.785_398_2, false, 0.532);
        let (out03_parallax_gpu, out03_parallax_render, _, _, _) = eval_compute_render_cpu_parity(
            "OUT-03 Multi-View Quilt Parallax",
            &cpu_curr,
            &cpu_prev,
            &u_out03_parallax,
        );
        assert_finite_non_degenerate(
            "OUT-03 Multi-View Quilt Parallax Compute",
            &out03_parallax_gpu,
        );
        assert_finite_non_degenerate(
            "OUT-03 Multi-View Quilt Parallax Render",
            &out03_parallax_render,
        );
        // Pixels (4, 8) in tile (0,0) and (28, 24) in tile (3,1) share identical local_uv=(0.5625, 0.53125).
        let left_view_idx = 8 * (WIDTH as usize) + 4;
        let right_view_idx = 24 * (WIDTH as usize) + 28;
        let parallax_shift_cs = (out03_parallax_gpu[left_view_idx][0]
            - out03_parallax_gpu[right_view_idx][0])
            .abs()
            .max(
                (out03_parallax_gpu[left_view_idx][2] - out03_parallax_gpu[right_view_idx][2])
                    .abs(),
            );
        let parallax_shift_rs = (out03_parallax_render[left_view_idx][0]
            - out03_parallax_render[right_view_idx][0])
            .abs()
            .max(
                (out03_parallax_render[left_view_idx][2]
                    - out03_parallax_render[right_view_idx][2])
                    .abs(),
            );
        assert!(
            parallax_shift_cs > 5.0e-3 && parallax_shift_rs > 5.0e-3,
            "OUT-03 leftmost vs rightmost quilt views must exhibit measurable parallax shift: cs={parallax_shift_cs}, rs={parallax_shift_rs}"
        );

        // 4. OUT-04: Foveated XR foveal preservation vs peripheral chromatic dispersion (Compute, Render, CPU parity).
        let u_out04 = OutputAdaptationUniforms::from_viewport(
            OutputAdaptationMode::Out04FoveatedXr,
            WIDTH,
            HEIGHT,
        )
        .with_color_flags(OUTPUT_FLAG_INPUT_IS_CIE_XYZ | OUTPUT_FLAG_SURFACE_IS_SRGB_HW)
        .with_tonemap(OutputTonemapCurve::AcesFilmic)
        .with_foveated_xr([0.5, 0.5], 0.18, 0.65, 0.06, 0.15);
        let u_out04_no_ca = u_out04.with_submode(1);
        let (out04_gpu, out04_render, _, _, _) =
            eval_compute_render_cpu_parity("OUT-04 Foveated XR CA", &cpu_curr, &cpu_prev, &u_out04);
        let (out04_noca_gpu, out04_noca_render, _, _, _) = eval_compute_render_cpu_parity(
            "OUT-04 Foveated XR No-CA",
            &cpu_curr,
            &cpu_prev,
            &u_out04_no_ca,
        );
        assert_finite_non_degenerate("OUT-04 Foveated XR CA Compute", &out04_gpu);
        assert_finite_non_degenerate("OUT-04 Foveated XR CA Render", &out04_render);
        assert_finite_non_degenerate("OUT-04 Foveated XR No-CA Compute", &out04_noca_gpu);
        assert_finite_non_degenerate("OUT-04 Foveated XR No-CA Render", &out04_noca_render);

        let fovea_idx = 16 * (WIDTH as usize) + 16;
        let periph_idx = 24 * (WIDTH as usize) + 29;
        let foveal_ca_delta_cs = (0..3)
            .map(|c| (out04_gpu[fovea_idx][c] - out04_noca_gpu[fovea_idx][c]).abs())
            .fold(0.0f32, f32::max);
        let foveal_ca_delta_rs = (0..3)
            .map(|c| (out04_render[fovea_idx][c] - out04_noca_render[fovea_idx][c]).abs())
            .fold(0.0f32, f32::max);
        let periph_ca_delta_cs = (out04_gpu[periph_idx][0] - out04_noca_gpu[periph_idx][0])
            .abs()
            .max((out04_gpu[periph_idx][2] - out04_noca_gpu[periph_idx][2]).abs());
        let periph_ca_delta_rs = (out04_render[periph_idx][0] - out04_noca_render[periph_idx][0])
            .abs()
            .max((out04_render[periph_idx][2] - out04_noca_render[periph_idx][2]).abs());
        assert!(
            foveal_ca_delta_cs < 1.0e-3 && foveal_ca_delta_rs < 1.0e-3,
            "OUT-04 foveal center chromatic dispersion must remain negligible: cs={foveal_ca_delta_cs}, rs={foveal_ca_delta_rs}"
        );
        assert!(
            periph_ca_delta_cs > 5.0e-3 && periph_ca_delta_rs > 5.0e-3,
            "OUT-04 peripheral R/B chromatic dispersion must exceed 5e-3: cs={periph_ca_delta_cs}, rs={periph_ca_delta_rs}"
        );
        assert!(
            periph_ca_delta_cs > 5.0 * foveal_ca_delta_cs.max(1.0e-5)
                && periph_ca_delta_rs > 5.0 * foveal_ca_delta_rs.max(1.0e-5),
            "OUT-04 peripheral dispersion must dominate foveal dispersion"
        );

        // 5. OUT-06: WebGL2 1-TU Morton 2x2 packed atlas warm/cool + edge/corner half-texel gutter isolation.
        let side_log2 = 2u32;
        let mut atlas_cpu = CpuTexture2d::filled(WIDTH, HEIGHT, [0.0; 4]);
        let warm_tile = morton_encode_2d([1, 1]);
        let cool_tile = morton_encode_2d([0, 2]);
        pack_webgl2_morton_tile(
            &mut atlas_cpu,
            warm_tile,
            side_log2,
            [-2.2, 4.5, -1.6],
            0.35,
            [0.0, 0.92, 0.39],
            0.65,
            0.22,
            1.45,
            0.008,
            0.94,
            127,
            0.95,
            0.12,
            0.15,
            1.0,
        );
        pack_webgl2_morton_tile(
            &mut atlas_cpu,
            cool_tile,
            side_log2,
            [-3.5, -1.2, 1.8],
            0.55,
            [0.2, 0.95, 0.24],
            0.42,
            0.15,
            1.33,
            0.004,
            0.96,
            127,
            0.88,
            0.08,
            0.05,
            1.0,
        );
        let atlas_quantized = upload_rgba16f_texture(&queue, &curr_tex, &atlas_cpu.pixels);
        let cpu_atlas = CpuTexture2d::new(WIDTH, HEIGHT, atlas_quantized);

        let u_warm_nodither = OutputAdaptationUniforms::from_viewport(
            OutputAdaptationMode::Out06WebGl2Atlas,
            WIDTH,
            HEIGHT,
        )
        .with_color_flags(0)
        .with_tonemap(OutputTonemapCurve::Agx)
        .with_webgl2_atlas(warm_tile, side_log2, false);
        let (out06_nodither_gpu, out06_nodither_render, _, _, _) = eval_compute_render_cpu_parity(
            "OUT-06 Warm No-Dither Gutter",
            &cpu_atlas,
            &cpu_prev,
            &u_warm_nodither,
        );
        let w_us = WIDTH as usize;
        let h_us = HEIGHT as usize;
        let center_ref = out06_nodither_gpu[center_idx];
        for (px_idx, (cs_px, rs_px)) in out06_nodither_gpu
            .iter()
            .zip(out06_nodither_render.iter())
            .enumerate()
        {
            for c in 0..3 {
                assert!(
                    (cs_px[c] - center_ref[c]).abs() < 1.0e-3
                        && (rs_px[c] - center_ref[c]).abs() < 1.0e-3,
                    "OUT-06 half-texel gutter failed isolation at px={px_idx} ch={c}: cs={cs_px:?}, rs={rs_px:?}, center={center_ref:?}"
                );
            }
        }
        for edge_idx in [
            0,
            w_us - 1,
            (h_us - 1) * w_us,
            h_us * w_us - 1,
            (h_us / 2) * w_us,
            (h_us / 2) * w_us + (w_us - 1),
            w_us / 2,
            (h_us - 1) * w_us + (w_us / 2),
        ] {
            assert!(
                out06_nodither_gpu[edge_idx][0] > out06_nodither_gpu[edge_idx][2]
                    && out06_nodither_render[edge_idx][0] > out06_nodither_render[edge_idx][2],
                "OUT-06 edge/corner pixel {edge_idx} must remain warm without sub-quadrant bleed"
            );
        }

        let u_warm = u_warm_nodither.with_color_flags(OUTPUT_FLAG_ENABLE_DITHER);
        let u_cool = u_warm.with_webgl2_atlas(cool_tile, side_log2, false);
        let (out06_warm, out06_warm_render, _, _, _) = eval_compute_render_cpu_parity(
            "OUT-06 Warm Morton Tile",
            &cpu_atlas,
            &cpu_prev,
            &u_warm,
        );
        let (out06_cool, out06_cool_render, _, _, _) = eval_compute_render_cpu_parity(
            "OUT-06 Cool Morton Tile",
            &cpu_atlas,
            &cpu_prev,
            &u_cool,
        );
        assert_finite_non_degenerate("OUT-06 Warm Morton Tile Compute", &out06_warm);
        assert_finite_non_degenerate("OUT-06 Warm Morton Tile Render", &out06_warm_render);
        assert_finite_non_degenerate("OUT-06 Cool Morton Tile Compute", &out06_cool);
        assert_finite_non_degenerate("OUT-06 Cool Morton Tile Render", &out06_cool_render);
        assert!(
            out06_warm[center_idx][0] > out06_warm[center_idx][2]
                && out06_warm_render[center_idx][0] > out06_warm_render[center_idx][2],
            "OUT-06 warm tile must produce R > B: cs={:?}, rs={:?}",
            out06_warm[center_idx],
            out06_warm_render[center_idx]
        );
        assert!(
            out06_cool[center_idx][2] > out06_cool[center_idx][0]
                && out06_cool_render[center_idx][2] > out06_cool_render[center_idx][0],
            "OUT-06 cool tile must produce B > R: cs={:?}, rs={:?}",
            out06_cool[center_idx],
            out06_cool_render[center_idx]
        );

        // 6A. OUT-05: 24-frame 12 Hz luminance strobe regulated on GPU -> ITU-R BT.1702 Harding < 3.0 Hz + Compute/Render/CPU parity.
        let mut raw_strobe_frames = Vec::with_capacity(24);
        for f in 0..24 {
            let base = if f % 2 == 0 { 0.03f32 } else { 0.92f32 };
            let mut frame = Vec::with_capacity(PIXEL_COUNT);
            for y in 0..HEIGHT {
                for x in 0..WIDTH {
                    let sx = 0.80 + 0.20 * ((x as f32 + 0.5) / WIDTH as f32);
                    let sy = 0.80 + 0.20 * ((y as f32 + 0.5) / HEIGHT as f32);
                    frame.push([base * sx, base * sy, base * 0.90, 1.0]);
                }
            }
            raw_strobe_frames.push(frame);
        }
        let raw_harding = evaluate_harding_itur_bt1702_sequence(&raw_strobe_frames, 24.0, 3.0);
        assert!(
            !raw_harding.harding_safe && raw_harding.max_flash_hz >= 11.0,
            "input 12 Hz strobe must violate raw BT.1702 gate before GPU OUT-05 regulation: {raw_harding:?}"
        );

        let u_out05_init = OutputAdaptationUniforms::from_viewport(
            OutputAdaptationMode::Out01Rec2020Hdr,
            WIDTH,
            HEIGHT,
        )
        .with_color_flags(OUTPUT_FLAG_INPUT_IS_REC2020 | OUTPUT_FLAG_SURFACE_IS_SRGB_HW)
        .with_tonemap(OutputTonemapCurve::Bypass)
        .with_transfer(OutputTransferCurve::Sdr);
        let u_out05 = OutputAdaptationUniforms::from_viewport(
            OutputAdaptationMode::Out05HardingTemporal,
            WIDTH,
            HEIGHT,
        )
        .with_color_flags(OUTPUT_FLAG_INPUT_IS_REC2020 | OUTPUT_FLAG_SURFACE_IS_SRGB_HW)
        .with_tonemap(OutputTonemapCurve::Bypass)
        .with_harding_regulator(1.0 / 24.0, 2.5, true);

        let mut gpu_regulated_frames = Vec::with_capacity(24);
        let mut total_harding_gpu_ms = 0.0f64;

        let f0_q = upload_rgba16f_texture(&queue, &curr_tex, &raw_strobe_frames[0]);
        let cpu_f0_curr = CpuTexture2d::new(WIDTH, HEIGHT, f0_q);
        let (frame0_gpu, frame0_render, ms0, _, _) = eval_compute_render_cpu_parity(
            "OUT-05 Luma Frame 0",
            &cpu_f0_curr,
            &cpu_prev,
            &u_out05_init,
        );
        assert_finite_non_degenerate("OUT-05 Frame 0 Compute", &frame0_gpu);
        assert_finite_non_degenerate("OUT-05 Frame 0 Render", &frame0_render);
        total_harding_gpu_ms += ms0;
        gpu_regulated_frames.push(frame0_gpu);

        for (f_idx, raw_frame) in raw_strobe_frames.iter().enumerate().skip(1) {
            let curr_q = upload_rgba16f_texture(&queue, &curr_tex, raw_frame);
            let prev_q =
                upload_rgba16f_texture(&queue, &prev_tex, &gpu_regulated_frames[f_idx - 1]);
            let u_frame = u_out05.with_hdr_and_dither(1.0, 0.0, 100.0, 1000.0, f_idx as u32);
            let cpu_f_curr = CpuTexture2d::new(WIDTH, HEIGHT, curr_q);
            let cpu_f_prev = CpuTexture2d::new(WIDTH, HEIGHT, prev_q);
            let (frame_gpu, ms_f) = if f_idx == 1 {
                let (cs_px, rs_px, cs_ms, _, _) = eval_compute_render_cpu_parity(
                    "OUT-05 Luma Frame 1",
                    &cpu_f_curr,
                    &cpu_f_prev,
                    &u_frame,
                );
                assert_finite_non_degenerate("OUT-05 Luma Frame 1 Render", &rs_px);
                (cs_px, cs_ms)
            } else {
                let (cs_px, cs_ms) = dispatch_compute_and_readback(
                    &device,
                    &queue,
                    &compute_pipeline,
                    &compute_bind_group,
                    &uniform_buffer,
                    &output_buffer,
                    &staging_buffer,
                    &u_frame,
                );
                let cpu_ref = evaluate_output_adaptation_image(&cpu_f_curr, &cpu_f_prev, &u_frame);
                assert_max_abs_diff(
                    &format!("OUT-05 Luma Frame {f_idx} Compute vs CPU"),
                    &cs_px,
                    &cpu_ref.pixels,
                    5.0e-3,
                );
                (cs_px, cs_ms)
            };
            assert_finite_non_degenerate("OUT-05 Regulated Frame", &frame_gpu);
            total_harding_gpu_ms += ms_f;
            gpu_regulated_frames.push(frame_gpu);
        }

        let gpu_harding = evaluate_harding_itur_bt1702_sequence(&gpu_regulated_frames, 24.0, 3.0);
        assert!(
            gpu_harding.finite_clean && gpu_harding.harding_safe && gpu_harding.max_flash_hz < 3.0,
            "GPU OUT-05 readback sequence must satisfy ITU-R BT.1702 < 3.0 Hz compliance: {gpu_harding:?}"
        );

        // 6B. OUT-05: 24-frame 12 Hz isoluminant saturated-red flash (`R/(R+G+B) >= 0.80`) regulated on GPU.
        let mut raw_red_frames = Vec::with_capacity(24);
        for f in 0..24 {
            let mut frame = Vec::with_capacity(PIXEL_COUNT);
            for y in 0..HEIGHT {
                for x in 0..WIDTH {
                    let sx = 0.90 + 0.10 * ((x as f32 + 0.5) / WIDTH as f32);
                    let sy = 0.90 + 0.10 * ((y as f32 + 0.5) / HEIGHT as f32);
                    if f % 2 == 0 {
                        frame.push([0.95 * sx, 0.01, 0.01, 1.0]);
                    } else {
                        frame.push([0.01, 0.365 * sy, 0.01, 1.0]);
                    }
                }
            }
            raw_red_frames.push(frame);
        }
        let sample_red = raw_red_frames[0][0];
        let sat_red_ratio = sample_red[0] / (sample_red[0] + sample_red[1] + sample_red[2]);
        assert!(
            sat_red_ratio >= 0.80,
            "OUT-05 saturated-red stimulus must satisfy R/(R+G+B) >= 0.80 (got {sat_red_ratio})"
        );
        let raw_rg_step = ((raw_red_frames[0][0][0] - raw_red_frames[0][0][1])
            - (raw_red_frames[1][0][0] - raw_red_frames[1][0][1]))
            .abs();
        assert!(
            raw_rg_step >= 0.20,
            "raw isoluminant saturated-red strobe must violate |d(R-G)| >= 0.20 (got {raw_rg_step})"
        );

        let u_out05_red_init = OutputAdaptationUniforms::from_viewport(
            OutputAdaptationMode::Out01Rec2020Hdr,
            WIDTH,
            HEIGHT,
        )
        .with_color_flags(OUTPUT_FLAG_SURFACE_IS_SRGB_HW)
        .with_tonemap(OutputTonemapCurve::Bypass)
        .with_transfer(OutputTransferCurve::Sdr);
        let u_out05_red = OutputAdaptationUniforms::from_viewport(
            OutputAdaptationMode::Out05HardingTemporal,
            WIDTH,
            HEIGHT,
        )
        .with_color_flags(OUTPUT_FLAG_SURFACE_IS_SRGB_HW)
        .with_tonemap(OutputTonemapCurve::Bypass)
        .with_harding_regulator(1.0 / 24.0, 2.5, true);

        let mut gpu_red_frames = Vec::with_capacity(24);
        let red0_q = upload_rgba16f_texture(&queue, &curr_tex, &raw_red_frames[0]);
        let cpu_red0_curr = CpuTexture2d::new(WIDTH, HEIGHT, red0_q);
        let (red0_gpu, red0_render, _, _, _) = eval_compute_render_cpu_parity(
            "OUT-05 SatRed Frame 0",
            &cpu_red0_curr,
            &cpu_prev,
            &u_out05_red_init,
        );
        assert_finite_non_degenerate("OUT-05 SatRed Frame 0 Compute", &red0_gpu);
        assert_finite_non_degenerate("OUT-05 SatRed Frame 0 Render", &red0_render);
        gpu_red_frames.push(red0_gpu);

        for (f_idx, raw_frame) in raw_red_frames.iter().enumerate().skip(1) {
            let curr_q = upload_rgba16f_texture(&queue, &curr_tex, raw_frame);
            let prev_q = upload_rgba16f_texture(&queue, &prev_tex, &gpu_red_frames[f_idx - 1]);
            let u_frame = u_out05_red.with_hdr_and_dither(1.0, 0.0, 100.0, 1000.0, f_idx as u32);
            let cpu_f_curr = CpuTexture2d::new(WIDTH, HEIGHT, curr_q);
            let cpu_f_prev = CpuTexture2d::new(WIDTH, HEIGHT, prev_q);
            let frame_gpu = if f_idx == 1 {
                let (cs_px, rs_px, _, _, _) = eval_compute_render_cpu_parity(
                    "OUT-05 SatRed Frame 1",
                    &cpu_f_curr,
                    &cpu_f_prev,
                    &u_frame,
                );
                assert_finite_non_degenerate("OUT-05 SatRed Frame 1 Render", &rs_px);
                cs_px
            } else {
                let (cs_px, _) = dispatch_compute_and_readback(
                    &device,
                    &queue,
                    &compute_pipeline,
                    &compute_bind_group,
                    &uniform_buffer,
                    &output_buffer,
                    &staging_buffer,
                    &u_frame,
                );
                let cpu_ref = evaluate_output_adaptation_image(&cpu_f_curr, &cpu_f_prev, &u_frame);
                assert_max_abs_diff(
                    &format!("OUT-05 SatRed Frame {f_idx} Compute vs CPU"),
                    &cs_px,
                    &cpu_ref.pixels,
                    5.0e-3,
                );
                cs_px
            };
            for (px_idx, (curr_px, prev_px)) in frame_gpu
                .iter()
                .zip(gpu_red_frames[f_idx - 1].iter())
                .enumerate()
            {
                assert!(
                    curr_px.iter().all(|v| v.is_finite()),
                    "OUT-05 SatRed non-finite pixel at frame={f_idx} px={px_idx}"
                );
                let drg = ((curr_px[0] - curr_px[1]) - (prev_px[0] - prev_px[1])).abs();
                assert!(
                    drg < 0.20,
                    "OUT-05 saturated-red step |d(R-G)|={drg} must remain < 0.20 at frame={f_idx} px={px_idx}"
                );
            }
            gpu_red_frames.push(frame_gpu);
        }
        let gpu_red_harding = evaluate_harding_itur_bt1702_sequence(&gpu_red_frames, 24.0, 3.0);
        assert!(
            gpu_red_harding.finite_clean && gpu_red_harding.harding_safe,
            "GPU OUT-05 isoluminant saturated-red sequence must pass BT.1702 gate: {gpu_red_harding:?}"
        );

        device
            .poll(etalon::PollType::wait_indefinitely())
            .expect("final GPU poll must succeed");
        assert_eq!(
            validation_errors.load(Ordering::SeqCst),
            0,
            "expected ZERO GPUValidationErrors across live Etalon GPU execution"
        );

        eprintln!(
            "[sota_visual_audit] adapter='{}' backend={:?} type={:?} out01_ms={out01_ms:.3} out01_pq_ms={out01_pq_ms:.3} harding_24f_ms={total_harding_gpu_ms:.3} render_ms={render_ms:.3} harding_hz={:.3} max_cpu_diff={max_abs_diff:.6} validation_errors=0",
            adapter_info.name,
            adapter_info.backend,
            adapter_info.device_type,
            gpu_harding.max_flash_hz
        );
    }
}

#[cfg(feature = "gpu")]
#[test]
fn sota_gpu_output_adaptation_and_zero_validation_errors() {
    gpu_audit::run_live_gpu_audit();
}

#[test]
fn sota_256_archetype_catalog_and_out01_06_contract_completeness() {
    use core::mem::{align_of, size_of};
    use std::collections::BTreeSet;

    use etalon_render::output_adaptation::{
        validate_output_adaptation_shader_prism, OutputAdaptationMode, OutputAdaptationUniforms,
    };
    use etalon_render::studio_story::studio_previs::{
        check_180_degree_line_of_action, decode_openexr2_header_channels,
        decode_openexr2_scanline_image, encode_openexr2_aov6_guides, octa_decode_unit_normal,
        octa_encode_unit_normal, PrevisPixelGuide64, OPENEXR_MAGIC, SANCTUARY_POSE_BIT31,
    };
    use etalon_wgsl_forge::wesl_domains::{
        catalog::{
            canonical_256_archetype_catalog, seal_domain_forge_certificate, ALL_DOMAIN_STRATA,
        },
        oracles::run_all_stage4_domain_oracles,
        ALL_WESL_DOMAIN_MODULES, ALL_WESL_REFERENCE_KERNELS,
    };
    use etalon_wgsl_forge::wesl_triads::{
        bio_cellular::BIO_CELLULAR_ARCHETYPE_CODES, bio_clinical::BIO_CLINICAL_ARCHETYPE_CODES,
        cos_planetary::COS_PLANETARY_ARCHETYPE_CODES,
        cos_relativistic::COS_RELATIVISTIC_ARCHETYPE_CODES,
        eco_atmosphere::ECO_ATMOSPHERE_ARCHETYPE_CODES,
        eco_geosphere::ECO_GEOSPHERE_ARCHETYPE_CODES,
        fau_appearance::FAU_APPEARANCE_ARCHETYPE_CODES, fau_biomech::FAU_BIOMECH_ARCHETYPE_CODES,
        flo_dynamics::FLO_DYNAMICS_ARCHETYPE_CODES, flo_radiative::FLO_RADIATIVE_ARCHETYPE_CODES,
        poi_made_world::POI_MADE_WORLD_ARCHETYPE_CODES, qnt_l6::QNT_L6_ARCHETYPE_CODES,
        sen_empirical::SEN_EMPIRICAL_ARCHETYPE_CODES, stu_grade_qc::STU_GRADE_QC_ARCHETYPE_CODES,
        stu_optics::STU_OPTICS_ARCHETYPE_CODES, vec_compute::VEC_COMPUTE_ARCHETYPE_CODES,
    };

    // 1. Verify full 11-domain 256-archetype catalog and deterministic certificate sealing.
    assert_eq!(ALL_DOMAIN_STRATA.len(), 11);
    assert_eq!(ALL_WESL_DOMAIN_MODULES.len(), 11);
    assert_eq!(ALL_WESL_REFERENCE_KERNELS.len(), 3);

    let catalog = canonical_256_archetype_catalog();
    assert_eq!(catalog.len(), 256);
    assert_eq!(catalog.first().map(|a| a.opcode_u8), Some(0x00));
    assert_eq!(catalog.last().map(|a| a.opcode_u8), Some(0xFF));

    let stratum_sum: usize = ALL_DOMAIN_STRATA.iter().map(|s| s.archetype_count()).sum();
    assert_eq!(stratum_sum, 256);

    let catalog_codes: BTreeSet<&str> = catalog.iter().map(|a| a.code.as_str()).collect();
    let unique_specs: BTreeSet<&str> = catalog.iter().map(|a| a.canonical_spec_name).collect();
    let unique_kernels: BTreeSet<&str> = catalog.iter().map(|a| a.wesl_kernel_fn).collect();
    assert_eq!(catalog_codes.len(), 256);
    assert_eq!(unique_specs.len(), 256);
    assert_eq!(unique_kernels.len(), 256);

    // Verify all 16 triad archetype tables (250 codes) + OUT-01..06 (6 modes) form an exact 256-entry bijection.
    let triad_groups: [&[&str]; 16] = [
        &BIO_CELLULAR_ARCHETYPE_CODES,
        &BIO_CLINICAL_ARCHETYPE_CODES,
        &FAU_BIOMECH_ARCHETYPE_CODES,
        &FAU_APPEARANCE_ARCHETYPE_CODES,
        &FLO_DYNAMICS_ARCHETYPE_CODES,
        &FLO_RADIATIVE_ARCHETYPE_CODES,
        &ECO_GEOSPHERE_ARCHETYPE_CODES,
        &ECO_ATMOSPHERE_ARCHETYPE_CODES,
        &COS_PLANETARY_ARCHETYPE_CODES,
        &COS_RELATIVISTIC_ARCHETYPE_CODES,
        &SEN_EMPIRICAL_ARCHETYPE_CODES,
        &QNT_L6_ARCHETYPE_CODES,
        &POI_MADE_WORLD_ARCHETYPE_CODES,
        &STU_OPTICS_ARCHETYPE_CODES,
        &STU_GRADE_QC_ARCHETYPE_CODES,
        &VEC_COMPUTE_ARCHETYPE_CODES,
    ];
    let mut covered_codes = BTreeSet::new();
    let mut triad_total = 0usize;
    for group in triad_groups {
        triad_total += group.len();
        for &code in group {
            assert!(
                covered_codes.insert(code.to_string()),
                "duplicate triad archetype code {code}"
            );
        }
    }
    assert_eq!(triad_total, 250);

    for idx in 0..6u32 {
        let mode = OutputAdaptationMode::from_u32(idx).expect("OUT-01..06 mode must exist");
        assert_eq!(mode.as_u32(), idx);
        let out_code = format!("OUT-{:02}", idx + 1);
        assert!(
            covered_codes.insert(out_code),
            "OUT-01..06 code must not collide with triad codes"
        );
    }
    assert_eq!(
        OutputAdaptationMode::from_u32(6),
        Some(OutputAdaptationMode::Out07MultiFrustumDisplay)
    );
    assert!(OutputAdaptationMode::from_u32(7).is_none());
    assert_eq!(covered_codes.len(), 256);
    for code in &catalog_codes {
        assert!(
            covered_codes.contains(*code),
            "catalog archetype {code} missing from triad + OUT-01..06 coverage"
        );
    }

    let cert = seal_domain_forge_certificate();
    assert_eq!(cert.archetype_count, 256);
    assert_eq!(cert.domain_count, 11);
    assert_ne!(cert.catalog_crc32c, 0);
    assert_ne!(cert.wesl_sources_crc32c, 0);

    let stage4_summary = run_all_stage4_domain_oracles().expect("Stage 4 domain oracles must pass");
    assert!(stage4_summary.energy_passivity_max_sum <= 1.0 + 1.0e-5);
    assert!(stage4_summary.stokes_min_slack >= -1.0e-5);
    assert_eq!(stage4_summary.kulisch_permutation_bit_diff, 0);
    assert_eq!(stage4_summary.sanctuary_egress_leak_norm, 0.0);
    assert_eq!(stage4_summary.harding_post_clamp_violations, 0);

    // 2. Verify OutputAdaptationUniforms alignment, size multiple of 16 bytes, and Prism shader/ABI report.
    assert_eq!(size_of::<OutputAdaptationUniforms>(), 128);
    assert_eq!(size_of::<OutputAdaptationUniforms>() % 16, 0);
    assert_eq!(align_of::<OutputAdaptationUniforms>(), 16);

    let prism_report = validate_output_adaptation_shader_prism().expect(
        "OUTPUT_ADAPTATION_WGSL must pass Prism WGSL, SPIR-V, WebGL2 ES 3.00, and ABI checks",
    );
    assert_eq!(prism_report.uniforms_struct_size, 128);
    assert_eq!(prism_report.uniforms_struct_align, 16);
    assert!(prism_report.spirv_word_count > 100);
    assert!(prism_report
        .webgl2_vertex_glsl
        .starts_with("#version 300 es"));
    assert!(prism_report
        .webgl2_fragment_glsl
        .starts_with("#version 300 es"));
    assert_eq!(
        prism_report.entry_points,
        vec![
            "cs_output_adaptation_pass",
            "fs_output_adaptation",
            "vs_output_adaptation",
        ]
    );

    // 3. Verify PrevisPixelGuide64 ABI and OpenEXR 2.0 6-AOV guide round-trip integrity.
    assert_eq!(size_of::<PrevisPixelGuide64>(), 64);
    assert_eq!(size_of::<PrevisPixelGuide64>() % 16, 0);

    let n_unit = [0.267_261_24, -0.534_522_5, 0.801_783_7];
    let oct = octa_encode_unit_normal(n_unit);
    let n_decoded = octa_decode_unit_normal(oct);
    let oct_err = ((n_decoded[0] - n_unit[0]).powi(2)
        + (n_decoded[1] - n_unit[1]).powi(2)
        + (n_decoded[2] - n_unit[2]).powi(2))
    .sqrt();
    assert!(
        oct_err < 1.0e-5,
        "octahedral normal round-trip error {oct_err} too large"
    );

    let px0 = PrevisPixelGuide64::from_raw_aov(
        [1.25, 0.75, 0.35, 1.0],
        4.5,
        n_unit,
        [0.015, -0.025],
        7,
        0.98,
        101,
        202,
        false,
    );
    let px1 = PrevisPixelGuide64::from_raw_aov(
        [0.42, 0.68, 0.91, 1.0],
        11.25,
        [0.0, 1.0, 0.0],
        [-0.01, 0.03],
        12,
        0.92,
        303,
        404,
        false,
    );
    let px_protected = PrevisPixelGuide64::from_raw_aov(
        [0.9, 0.6, 0.4, 1.0],
        2.1,
        [0.0, 0.0, 1.0],
        [0.05, 0.05],
        SANCTUARY_POSE_BIT31 | 3,
        0.99,
        999,
        888,
        true,
    );
    let px3 = PrevisPixelGuide64::from_raw_aov(
        [0.18, 0.32, 0.55, 1.0],
        25.0,
        [1.0, 0.0, 0.0],
        [0.0, 0.0],
        2,
        1.0,
        505,
        606,
        false,
    );
    assert!(!px0.is_sanctuary_scrubbed());
    assert!(px_protected.is_sanctuary_scrubbed());
    assert_eq!(px_protected.depth_normal_octa[0], 0.0);
    assert_eq!(px_protected.cryptomatte_ids[0], 0);
    assert!(check_180_degree_line_of_action(
        [0.0, 0.0],
        [2.0, 0.0],
        [1.0, -3.0],
        [1.5, -2.5]
    ));

    let guides = [px0, px1, px_protected, px3];
    let exr_bytes =
        encode_openexr2_aov6_guides(2, 2, &guides).expect("OpenEXR 2.0 6-AOV encode must succeed");
    assert_eq!(&exr_bytes[0..4], &OPENEXR_MAGIC);

    let (hdr_w, hdr_h, hdr_channels) = decode_openexr2_header_channels(&exr_bytes)
        .expect("OpenEXR 2.0 header decode must succeed");
    assert_eq!((hdr_w, hdr_h), (2, 2));
    for expected_ch in [
        "B",
        "CryptoAsset",
        "DepthZ",
        "G",
        "MotionX",
        "MotionY",
        "NormalOctX",
        "NormalOctY",
        "PoseMask",
        "R",
    ] {
        assert!(
            hdr_channels.iter().any(|c| c == expected_ch),
            "OpenEXR 2.0 header missing channel `{expected_ch}`"
        );
    }

    let decoded = decode_openexr2_scanline_image(&exr_bytes)
        .expect("OpenEXR 2.0 scanline decode must succeed");
    assert_eq!((decoded.width, decoded.height), (2, 2));
    assert_eq!(decoded.non_finite_count, 0);
    let depth_z = decoded
        .depth_z
        .as_ref()
        .expect("DepthZ channel must be decoded");
    let normal_oct = decoded
        .normal_oct
        .as_ref()
        .expect("NormalOctX/NormalOctY channels must be decoded");
    let motion_xy = decoded
        .motion_xy
        .as_ref()
        .expect("MotionX/MotionY channels must be decoded");
    let pose_mask = decoded
        .pose_mask
        .as_ref()
        .expect("PoseMask channel must be decoded");
    let crypto_asset = decoded
        .crypto_asset
        .as_ref()
        .expect("CryptoAsset channel must be decoded");
    assert_eq!(depth_z.len(), 4);
    assert_eq!(normal_oct.len(), 4);
    assert_eq!(motion_xy.len(), 4);
    assert_eq!(pose_mask.len(), 4);
    assert_eq!(crypto_asset.len(), 4);

    for (idx, src) in guides.iter().enumerate() {
        assert_eq!(decoded.rgba[idx][0], src.beauty_proxy_rgba[0]);
        assert_eq!(decoded.rgba[idx][1], src.beauty_proxy_rgba[1]);
        assert_eq!(decoded.rgba[idx][2], src.beauty_proxy_rgba[2]);
        assert_eq!(decoded.rgba[idx][3], 1.0);
        assert_eq!(depth_z[idx], src.depth_normal_octa[0]);
        assert_eq!(normal_oct[idx][0], src.depth_normal_octa[1]);
        assert_eq!(normal_oct[idx][1], src.depth_normal_octa[2]);
        assert_eq!(motion_xy[idx][0], src.motion_pose_mask[0]);
        assert_eq!(motion_xy[idx][1], src.motion_pose_mask[1]);
        assert_eq!(pose_mask[idx], src.motion_pose_mask[2]);
        assert_eq!(
            crypto_asset[idx].to_bits(),
            src.cryptomatte_ids[0] & 0x7F7F_FFFF
        );
    }

    // Verify full 10-channel Sanctuary zeroing on px_protected (idx == 2) and non-protected normal round-trip.
    assert_eq!(decoded.rgba[2], [0.0, 0.0, 0.0, 1.0]);
    assert_eq!(depth_z[2], 0.0);
    assert_eq!(normal_oct[2], [0.0, 0.0]);
    assert_eq!(motion_xy[2], [0.0, 0.0]);
    assert_eq!(pose_mask[2], 0.0);
    assert_eq!(crypto_asset[2], 0.0);
    assert_eq!(pose_mask[0], 7.0);
    assert_ne!(crypto_asset[0].to_bits(), 0);
    let n0_roundtrip = octa_decode_unit_normal(normal_oct[0]);
    let n0_err = ((n0_roundtrip[0] - n_unit[0]).powi(2)
        + (n0_roundtrip[1] - n_unit[1]).powi(2)
        + (n0_roundtrip[2] - n_unit[2]).powi(2))
    .sqrt();
    assert!(
        n0_err < 1.0e-5,
        "10-channel OpenEXR NormalOctX/Y round-trip error {n0_err} too large"
    );

    let mut corrupt_magic = exr_bytes.clone();
    corrupt_magic[0] ^= 0xFF;
    assert!(decode_openexr2_scanline_image(&corrupt_magic).is_err());
    assert!(decode_openexr2_scanline_image(&exr_bytes[..exr_bytes.len() - 4]).is_err());
}
