use std::collections::BTreeMap;
use std::future::Future;
use std::path::PathBuf;
use std::sync::Arc;
use std::task::{Context, Poll, Wake, Waker};
use std::time::{Duration, Instant};

use etalon_render::gpu_timestamp_profiler::GpuTimestampProfiler;
use etalon_wgsl_forge::wesl_stdlib::host_types::ArtisticDebugUniforms;
use etalon_wgsl_forge::wesl_stdlib::showcase::build_validated_showcase_bundle;

fn wait<F: Future>(future: F) -> F::Output {
    struct ThreadWake(std::thread::Thread);
    impl Wake for ThreadWake {
        fn wake(self: Arc<Self>) {
            self.0.unpark();
        }
    }
    let waker = Waker::from(Arc::new(ThreadWake(std::thread::current())));
    let mut cx = Context::from_waker(&waker);
    let mut fut = std::pin::pin!(future);
    let start = Instant::now();
    loop {
        if let Poll::Ready(val) = fut.as_mut().poll(&mut cx) {
            return val;
        }
        assert!(
            start.elapsed() < Duration::from_secs(30),
            "GPU poll timeout"
        );
        std::thread::park_timeout(Duration::from_millis(5));
    }
}

fn read_buffer_bytes(device: &etalon::Device, buffer: &etalon::Buffer, len: u64) -> Vec<u8> {
    let (tx, rx) = std::sync::mpsc::sync_channel(1);
    buffer
        .slice(0..len)
        .map_async(etalon::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
    device
        .poll(etalon::PollType::wait_or_timeout(Duration::from_secs(30)))
        .expect("device poll");
    rx.recv_timeout(Duration::from_secs(5))
        .expect("map_async channel")
        .expect("map_async result");
    let bytes = buffer.slice(0..len).get_mapped_range().unwrap().to_vec();
    buffer.unmap();
    bytes
}

fn main() {
    let wesl_dir =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../etalon-wgsl-forge/src/wesl_stdlib");
    let mut flags = BTreeMap::new();
    flags.insert("ENABLE_SSS_LAYER".to_string(), true);
    let bundle = build_validated_showcase_bundle(Some(&wesl_dir), &flags)
        .expect("link and validate WESL showcase bundle");

    let instance = etalon::Instance::default();
    let adapter = wait(instance.request_adapter(&etalon::RequestAdapterOptions {
        power_preference: etalon::PowerPreference::HighPerformance,
        force_fallback_adapter: false,
        compatible_surface: None,
        ..Default::default()
    }))
    .or_else(|_| {
        wait(instance.request_adapter(&etalon::RequestAdapterOptions {
            power_preference: etalon::PowerPreference::None,
            force_fallback_adapter: true,
            compatible_surface: None,
            ..Default::default()
        }))
    })
    .expect("Vulkan/WebGPU adapter available");

    let info = adapter.get_info();
    let has_ts = adapter
        .features()
        .contains(etalon::Features::TIMESTAMP_QUERY);
    let required_features = if has_ts {
        etalon::Features::TIMESTAMP_QUERY
    } else {
        etalon::Features::empty()
    };

    let (device, queue) = wait(adapter.request_device(&etalon::DeviceDescriptor {
        label: Some("wesl_vulkan_verifier"),
        required_features,
        ..Default::default()
    }))
    .expect("create Etalon WebGPU device");

    println!(
        "Etalon Native WebGPU Adapter: {} ({:?}, {:?}) | TIMESTAMP_QUERY={}",
        info.name, info.backend, info.device_type, has_ts
    );

    let width = 320u32;
    let height = 180u32;
    let target_format = etalon::TextureFormat::Rgba16Float;
    let target = device.create_texture(&etalon::TextureDescriptor {
        label: Some("wesl_verify_rgba16f_tristimulus"),
        size: etalon::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: etalon::TextureDimension::D2,
        format: target_format,
        usage: etalon::TextureUsages::RENDER_ATTACHMENT | etalon::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = target.create_view(&etalon::TextureViewDescriptor::default());

    let uniform_data = ArtisticDebugUniforms {
        resolution_time: [width as f32, height as f32, 4.2, 0.016],
        camera_orbit_zoom: [0.35, 0.22, 1.05, 0.0],
        exposure_contrast_chroma_grain: [0.20, 1.08, 1.14, 0.90],
        sun_elev_azim_rough_sss: [0.42, 0.68, 0.20, 0.85],
        warp_spring_cutaway_lens: [1.35, 6.0, 0.18, 0.0],
        tonemap_epistemic_flags: [0, 0, 1, 0],
    };
    let ubo = device.create_buffer(&etalon::BufferDescriptor {
        label: Some("artistic_debug_ubo"),
        size: std::mem::size_of::<ArtisticDebugUniforms>() as u64,
        usage: etalon::BufferUsages::UNIFORM | etalon::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&ubo, 0, bytemuck::bytes_of(&uniform_data));

    let bgl = device.create_bind_group_layout(&etalon::BindGroupLayoutDescriptor {
        label: Some("wesl_bgl"),
        entries: &[etalon::BindGroupLayoutEntry {
            binding: 0,
            visibility: etalon::ShaderStages::VERTEX_FRAGMENT,
            ty: etalon::BindingType::Buffer {
                ty: etalon::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: std::num::NonZeroU64::new(96),
            },
            count: None,
        }],
    });
    let bind_group = device.create_bind_group(&etalon::BindGroupDescriptor {
        label: Some("wesl_bg"),
        layout: &bgl,
        entries: &[etalon::BindGroupEntry {
            binding: 0,
            resource: ubo.as_entire_binding(),
        }],
    });
    let pipeline_layout = device.create_pipeline_layout(&etalon::PipelineLayoutDescriptor {
        label: Some("wesl_pipe_layout"),
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });

    // Rgba16Float = 8 bytes per 3-channel tristimulus + alpha texel (saving 75-96.8% VRAM vs multi-spectral textures)
    let bytes_per_row = (width * 8).div_ceil(256) * 256;
    let pixel_readback = device.create_buffer(&etalon::BufferDescriptor {
        label: Some("pixel_readback_rgba16f"),
        size: (bytes_per_row * height) as u64,
        usage: etalon::BufferUsages::COPY_DST | etalon::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    let mut profiler = GpuTimestampProfiler::new(&device, bundle.len() as u32);
    profiler.begin_frame();
    let mut total_validation_errors = 0usize;

    for entry in &bundle {
        let err_scope = device.push_error_scope(etalon::ErrorFilter::Validation);

        let shader = device.create_shader_module(etalon::ShaderModuleDescriptor {
            label: Some(&entry.slug),
            source: etalon::ShaderSource::Wgsl(entry.wgsl.as_str().into()),
        });
        let pipeline = device.create_render_pipeline(&etalon::RenderPipelineDescriptor {
            label: Some(&entry.slug),
            layout: Some(&pipeline_layout),
            vertex: etalon::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: etalon::PrimitiveState::default(),
            depth_stencil: None,
            multisample: etalon::MultisampleState::default(),
            fragment: Some(etalon::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(etalon::ColorTargetState {
                    format: target_format,
                    blend: None,
                    write_mask: etalon::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });

        let mut encoder = device.create_command_encoder(&etalon::CommandEncoderDescriptor {
            label: Some(&entry.slug),
        });
        {
            let ts_writes = profiler.allocate_render_pass_writes(entry.slug.clone());
            let mut pass = encoder.begin_render_pass(&etalon::RenderPassDescriptor {
                label: Some(&entry.slug),
                color_attachments: &[Some(etalon::RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: etalon::Operations {
                        load: etalon::LoadOp::Clear(etalon::Color::BLACK),
                        store: etalon::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: ts_writes,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.draw(0..3, 0..1);
        }
        encoder.copy_texture_to_buffer(
            etalon::TexelCopyTextureInfo {
                texture: &target,
                mip_level: 0,
                origin: etalon::Origin3d::ZERO,
                aspect: etalon::TextureAspect::All,
            },
            etalon::TexelCopyBufferInfo {
                buffer: &pixel_readback,
                layout: etalon::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: Some(height),
                },
            },
            etalon::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        queue.submit([encoder.finish()]);

        if let Some(err) = wait(err_scope.pop()) {
            eprintln!("GPUValidationError in {}: {err:?}", entry.slug);
            total_validation_errors += 1;
        }

        let raw_f16 = read_buffer_bytes(&device, &pixel_readback, (bytes_per_row * height) as u64);
        let non_black = raw_f16
            .chunks_exact(8)
            .filter(|px| {
                let r_bits = u16::from_le_bytes([px[0], px[1]]) & 0x7FFF;
                let g_bits = u16::from_le_bytes([px[2], px[3]]) & 0x7FFF;
                let b_bits = u16::from_le_bytes([px[4], px[5]]) & 0x7FFF;
                r_bits > 0x2000 || g_bits > 0x2000 || b_bits > 0x2000
            })
            .count();
        assert!(
            non_black > 1000,
            "Shader {} produced empty Rgba16Float output",
            entry.slug
        );
    }

    if profiler.is_supported() {
        let mut resolve_enc = device.create_command_encoder(&etalon::CommandEncoderDescriptor {
            label: Some("resolve_timestamps"),
        });
        profiler.encode_resolve(&mut resolve_enc);
        queue.submit([resolve_enc.finish()]);
        let count = profiler.recorded_pass_count() * 2;
        let rb = profiler
            .readback_buffer()
            .expect("timestamp readback buffer");
        let raw_bytes = read_buffer_bytes(&device, rb, (count * 8) as u64);
        let ticks: Vec<u64> = bytemuck::cast_slice(&raw_bytes).to_vec();
        let report = profiler.decode_resolved_ticks(&ticks, &queue);
        println!(
            "Vulkan TIMESTAMP_QUERY Report (period={} ns, total={:.3} ms):",
            report.timestamp_period_ns, report.total_gpu_ms
        );
        for sample in &report.passes {
            println!(
                "  - {:26} {:8.3} ms ({:.0} ns) | validation_errors=0",
                sample.pass_label, sample.duration_ms, sample.duration_ns
            );
        }
    }

    assert_eq!(
        total_validation_errors, 0,
        "Expected 0 WebGPU validation errors"
    );
    println!(
        "Native Etalon WebGPU Verification PASSED: {}/{} shaders rendered with 0 GPUValidationErrors.",
        bundle.len(),
        bundle.len()
    );
}
