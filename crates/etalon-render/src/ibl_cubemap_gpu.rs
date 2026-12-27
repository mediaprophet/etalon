//! CPU convolution fallback and GPU IblCubemapGenerator compute/upload pipeline.

use super::*;

fn encode_rgba16f_pixel(rgba: [f32; 4], out: &mut [u8]) {
    for (c, &v) in rgba.iter().enumerate() {
        let h = f32_to_f16_bits(v).to_le_bytes();
        out[c * 2] = h[0];
        out[c * 2 + 1] = h[1];
    }
}

#[cfg(feature = "gpu")]
pub(super) fn cpu_convolve_irradiance_dir(n: [f32; 3], params: &IblCubemapParams, samples: u32) -> [f32; 3] {
    let up = if n[1].abs() < 0.999 {
        [0.0f32, 1.0, 0.0]
    } else {
        [1.0f32, 0.0, 0.0]
    };
    let rx = up[1] * n[2] - up[2] * n[1];
    let ry = up[2] * n[0] - up[0] * n[2];
    let rz = up[0] * n[1] - up[1] * n[0];
    let r_len = (rx * rx + ry * ry + rz * rz).sqrt().max(1e-8);
    let right = [rx / r_len, ry / r_len, rz / r_len];
    let fwd = [
        n[1] * right[2] - n[2] * right[1],
        n[2] * right[0] - n[0] * right[2],
        n[0] * right[1] - n[1] * right[0],
    ];
    let mut acc = [0.0f32; 3];
    let count = samples.max(8);
    for i in 0..count {
        let xi_x = (i as f32) / (count as f32);
        let xi_y = radical_inverse_vdc_u32(i);
        let phi = 2.0 * std::f32::consts::PI * xi_x;
        let cos_t = (1.0 - xi_y).max(0.0).sqrt();
        let sin_t = xi_y.max(0.0).sqrt();
        let cp = phi.cos() * sin_t;
        let sp = phi.sin() * sin_t;
        let dir = [
            right[0] * cp + fwd[0] * sp + n[0] * cos_t,
            right[1] * cp + fwd[1] * sp + n[1] * cos_t,
            right[2] * cp + fwd[2] * sp + n[2] * cos_t,
        ];
        let rad = eval_procedural_sky_radiance_zero_heap_with_disc(dir, params, false);
        acc[0] += rad[0];
        acc[1] += rad[1];
        acc[2] += rad[2];
    }
    let inv = 1.0 / (count as f32);
    [acc[0] * inv, acc[1] * inv, acc[2] * inv]
}

#[cfg(feature = "gpu")]
pub(super) fn cpu_prefilter_ggx_dir(
    n: [f32; 3],
    roughness: f32,
    params: &IblCubemapParams,
    samples: u32,
) -> [f32; 3] {
    let a = roughness.clamp(0.04, 1.0).powi(2);
    let up = if n[2].abs() < 0.999 {
        [0.0f32, 0.0, 1.0]
    } else {
        [1.0f32, 0.0, 0.0]
    };
    let tx = up[1] * n[2] - up[2] * n[1];
    let ty = up[2] * n[0] - up[0] * n[2];
    let tz = up[0] * n[1] - up[1] * n[0];
    let t_len = (tx * tx + ty * ty + tz * tz).sqrt().max(1e-8);
    let tangent = [tx / t_len, ty / t_len, tz / t_len];
    let bitangent = [
        n[1] * tangent[2] - n[2] * tangent[1],
        n[2] * tangent[0] - n[0] * tangent[2],
        n[0] * tangent[1] - n[1] * tangent[0],
    ];
    let mut acc = [0.0f32; 3];
    let mut total_w = 0.0f32;
    let count = samples.max(8);
    for i in 0..count {
        let xi_x = (i as f32) / (count as f32);
        let xi_y = radical_inverse_vdc_u32(i);
        let phi = 2.0 * std::f32::consts::PI * xi_x;
        let cos_t = ((1.0 - xi_y) / (1.0 + (a * a - 1.0) * xi_y))
            .clamp(0.0, 1.0)
            .sqrt();
        let sin_t = (1.0 - cos_t * cos_t).max(0.0).sqrt();
        let hx_l = phi.cos() * sin_t;
        let hy_l = phi.sin() * sin_t;
        let h = [
            tangent[0] * hx_l + bitangent[0] * hy_l + n[0] * cos_t,
            tangent[1] * hx_l + bitangent[1] * hy_l + n[1] * cos_t,
            tangent[2] * hx_l + bitangent[2] * hy_l + n[2] * cos_t,
        ];
        let v_dot_h = n[0] * h[0] + n[1] * h[1] + n[2] * h[2];
        let l = [
            2.0 * v_dot_h * h[0] - n[0],
            2.0 * v_dot_h * h[1] - n[1],
            2.0 * v_dot_h * h[2] - n[2],
        ];
        let n_dot_l = (n[0] * l[0] + n[1] * l[1] + n[2] * l[2]).max(0.0);
        if n_dot_l > 0.0 {
            let rad = eval_procedural_sky_radiance_zero_heap_with_disc(l, params, false);
            acc[0] += rad[0] * n_dot_l;
            acc[1] += rad[1] * n_dot_l;
            acc[2] += rad[2] * n_dot_l;
            total_w += n_dot_l;
        }
    }
    let inv = 1.0 / total_w.max(1e-4);
    [acc[0] * inv, acc[1] * inv, acc[2] * inv]
}

/// GPU-resident cubemap IBL generator and prefiltered environment probe state.
#[cfg(feature = "gpu")]
pub struct IblCubemapGenerator {
    pub pipeline: Option<etalon::ComputePipeline>,
    pub bind_group_layout: Option<etalon::BindGroupLayout>,
    pub uniform_buf: etalon::Buffer,
    pub env_cubemap: etalon::Texture,
    pub env_cubemap_view: etalon::TextureView,
    pub irradiance_cubemap: etalon::Texture,
    pub irradiance_cubemap_view: etalon::TextureView,
    pub specular_cubemap: etalon::Texture,
    pub specular_cubemap_view: etalon::TextureView,
    pub brdf_lut_texture: etalon::Texture,
    pub brdf_lut_view: etalon::TextureView,
    pub sampler: etalon::Sampler,
    brdf_lut_populated: std::sync::atomic::AtomicBool,
}

#[cfg(feature = "gpu")]
impl IblCubemapGenerator {
    /// Creates the GPU cubemap textures (`Rgba16Float`), views (`Cube`), BRDF LUT target, and
    /// compute convolution pipeline (falling back cleanly to CPU texture upload on non-compute adapters).
    pub fn new(device: &etalon::Device) -> Self {
        let compute_supported = device.limits().max_compute_workgroups_per_dimension > 0;

        let (pipeline, bind_group_layout) = if compute_supported {
            let shader = device.create_shader_module(etalon::ShaderModuleDescriptor {
                label: Some("qualia_ibl_cubemap_convolve_wgsl"),
                source: etalon::ShaderSource::Wgsl(IBL_CUBEMAP_CONVOLVE_WGSL.into()),
            });

            let bgl = device.create_bind_group_layout(&etalon::BindGroupLayoutDescriptor {
                label: Some("qualia_ibl_cubemap_bgl"),
                entries: &[
                    etalon::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: etalon::ShaderStages::COMPUTE,
                        ty: etalon::BindingType::Buffer {
                            ty: etalon::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: std::num::NonZeroU64::new(std::mem::size_of::<
                                IblCubemapParams,
                            >(
                            )
                                as u64),
                        },
                        count: None,
                    },
                    etalon::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: etalon::ShaderStages::COMPUTE,
                        ty: etalon::BindingType::StorageTexture {
                            access: etalon::StorageTextureAccess::WriteOnly,
                            format: etalon::TextureFormat::Rgba16Float,
                            view_dimension: etalon::TextureViewDimension::D2Array,
                        },
                        count: None,
                    },
                ],
            });

            let pipeline_layout =
                device.create_pipeline_layout(&etalon::PipelineLayoutDescriptor {
                    label: Some("qualia_ibl_cubemap_pl"),
                    bind_group_layouts: &[Some(&bgl)],
                    immediate_size: 0,
                });

            let pipe = device.create_compute_pipeline(&etalon::ComputePipelineDescriptor {
                label: Some("qualia_ibl_cubemap_pipeline"),
                layout: Some(&pipeline_layout),
                module: &shader,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });
            (Some(pipe), Some(bgl))
        } else {
            (None, None)
        };

        let uniform_buf = device.create_buffer(&etalon::BufferDescriptor {
            label: Some("qualia_ibl_cubemap_uniforms"),
            size: IBL_UNIFORM_SLOT_STRIDE * IBL_UNIFORM_SLOT_COUNT as u64,
            usage: etalon::BufferUsages::UNIFORM | etalon::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let cube_usage = if compute_supported {
            etalon::TextureUsages::TEXTURE_BINDING
                | etalon::TextureUsages::STORAGE_BINDING
                | etalon::TextureUsages::COPY_DST
        } else {
            etalon::TextureUsages::TEXTURE_BINDING | etalon::TextureUsages::COPY_DST
        };

        let create_cube = |label: &str, size: u32, mips: u32| {
            let tex = device.create_texture(&etalon::TextureDescriptor {
                label: Some(label),
                size: etalon::Extent3d {
                    width: size,
                    height: size,
                    depth_or_array_layers: 6,
                },
                mip_level_count: mips,
                sample_count: 1,
                dimension: etalon::TextureDimension::D2,
                format: etalon::TextureFormat::Rgba16Float,
                usage: cube_usage,
                view_formats: &[],
            });
            let view = tex.create_view(&etalon::TextureViewDescriptor {
                label: Some(label),
                dimension: Some(etalon::TextureViewDimension::Cube),
                ..Default::default()
            });
            (tex, view)
        };

        let (env_cubemap, env_cubemap_view) =
            create_cube("qualia_ibl_env_cubemap", IBL_ENV_CUBEMAP_SIZE, 1);
        let (irradiance_cubemap, irradiance_cubemap_view) = create_cube(
            "qualia_ibl_irradiance_cubemap",
            IBL_IRRADIANCE_CUBEMAP_SIZE,
            1,
        );
        let (specular_cubemap, specular_cubemap_view) = create_cube(
            "qualia_ibl_specular_cubemap",
            IBL_SPECULAR_CUBEMAP_SIZE,
            IBL_SPECULAR_MIP_COUNT,
        );

        let brdf_lut_texture = device.create_texture(&etalon::TextureDescriptor {
            label: Some("qualia_ibl_brdf_lut"),
            size: etalon::Extent3d {
                width: IBL_BRDF_LUT_SIZE,
                height: IBL_BRDF_LUT_SIZE,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: etalon::TextureDimension::D2,
            format: etalon::TextureFormat::Rgba16Float,
            usage: etalon::TextureUsages::TEXTURE_BINDING | etalon::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let brdf_lut_view = brdf_lut_texture.create_view(&etalon::TextureViewDescriptor::default());

        let sampler = device.create_sampler(&etalon::SamplerDescriptor {
            label: Some("qualia_ibl_cubemap_sampler"),
            address_mode_u: etalon::AddressMode::ClampToEdge,
            address_mode_v: etalon::AddressMode::ClampToEdge,
            address_mode_w: etalon::AddressMode::ClampToEdge,
            mag_filter: etalon::FilterMode::Linear,
            min_filter: etalon::FilterMode::Linear,
            mipmap_filter: etalon::MipmapFilterMode::Linear,
            ..Default::default()
        });

        Self {
            pipeline,
            bind_group_layout,
            uniform_buf,
            env_cubemap,
            env_cubemap_view,
            irradiance_cubemap,
            irradiance_cubemap_view,
            specular_cubemap,
            specular_cubemap_view,
            brdf_lut_texture,
            brdf_lut_view,
            sampler,
            brdf_lut_populated: std::sync::atomic::AtomicBool::new(false),
        }
    }

    /// Returns `true` when GPU compute cubemap convolution is active on this device.
    #[must_use]
    pub fn supports_compute(&self) -> bool {
        self.pipeline.is_some()
    }

    /// Computes and uploads the environment-independent `128x128` `Rgba16Float` GGX split-sum BRDF LUT.
    pub fn populate_brdf_lut(&self, queue: &etalon::Queue) {
        let size = IBL_BRDF_LUT_SIZE as usize;
        let mut bytes = vec![0u8; size * size * 8];
        for y in 0..size {
            let roughness = ((y as f32) + 0.5) / (size as f32);
            for x in 0..size {
                let n_dot_v = ((x as f32) + 0.5) / (size as f32);
                let [scale, bias] = integrate_split_sum_brdf_zero_heap(n_dot_v, roughness, 32);
                let offset = (y * size + x) * 8;
                encode_rgba16f_pixel([scale, bias, 0.0, 1.0], &mut bytes[offset..offset + 8]);
            }
        }
        queue.write_texture(
            etalon::TexelCopyTextureInfo { texture: &self.brdf_lut_texture, mip_level: 0, origin: etalon::Origin3d::ZERO, aspect: etalon::TextureAspect::All },
            &bytes,
            etalon::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(IBL_BRDF_LUT_SIZE * 8), rows_per_image: Some(IBL_BRDF_LUT_SIZE) },
            etalon::Extent3d { width: IBL_BRDF_LUT_SIZE, height: IBL_BRDF_LUT_SIZE, depth_or_array_layers: 1 },
        );
        self.brdf_lut_populated.store(true, std::sync::atomic::Ordering::Relaxed);
    }

    /// Encodes all 6 cubemap convolution passes (diffuse irradiance + 5-mip GGX specular) and returns
    /// the number of GPU compute dispatches recorded (`6` on compute-capable adapters, `0` when CPU
    /// texture upload fallback runs on constrained/WebGL2 adapters).
    pub fn dispatch_convolve(
        &self,
        device: &etalon::Device,
        queue: &etalon::Queue,
        encoder: &mut etalon::CommandEncoder,
        params: &IblCubemapParams,
    ) -> u64 {
        if !self
            .brdf_lut_populated
            .load(std::sync::atomic::Ordering::Relaxed)
        {
            self.populate_brdf_lut(queue);
        }

        if let (Some(pipeline), Some(bgl)) = (&self.pipeline, &self.bind_group_layout) {
            let mut staging =
                vec![0u8; (IBL_UNIFORM_SLOT_STRIDE as usize) * IBL_UNIFORM_SLOT_COUNT];
            let mut slot_specs: [(u32, u32, &etalon::Texture, u32); IBL_UNIFORM_SLOT_COUNT] = [
                (0, IBL_IRRADIANCE_CUBEMAP_SIZE, &self.irradiance_cubemap, 0),
                (1, IBL_SPECULAR_CUBEMAP_SIZE, &self.specular_cubemap, 0),
                (2, IBL_SPECULAR_CUBEMAP_SIZE >> 1, &self.specular_cubemap, 1),
                (3, IBL_SPECULAR_CUBEMAP_SIZE >> 2, &self.specular_cubemap, 2),
                (4, IBL_SPECULAR_CUBEMAP_SIZE >> 3, &self.specular_cubemap, 3),
                (5, IBL_SPECULAR_CUBEMAP_SIZE >> 4, &self.specular_cubemap, 4),
            ];

            let mut irrad = *params;
            irrad.roughness_and_dims = [0.0, IBL_IRRADIANCE_CUBEMAP_SIZE as f32, 256.0, 1.0];
            staging[..64].copy_from_slice(bytemuck::bytes_of(&irrad));

            for mip in 0..IBL_SPECULAR_MIP_COUNT {
                let slot = (mip + 1) as usize;
                let dim = (IBL_SPECULAR_CUBEMAP_SIZE >> mip).max(1);
                let roughness = (mip as f32) / ((IBL_SPECULAR_MIP_COUNT - 1) as f32);
                let mode = if mip == 0 { 0.0 } else { 2.0 };
                let samples = if mip == 0 { 1.0 } else { 256.0 };
                let mut spec = *params;
                spec.roughness_and_dims = [roughness, dim as f32, samples, mode];
                let off = slot * (IBL_UNIFORM_SLOT_STRIDE as usize);
                staging[off..off + 64].copy_from_slice(bytemuck::bytes_of(&spec));
                slot_specs[slot].1 = dim;
            }
            queue.write_buffer(&self.uniform_buf, 0, &staging);

            let param_size =
                std::num::NonZeroU64::new(std::mem::size_of::<IblCubemapParams>() as u64);
            for (slot, dim, tex, mip_level) in slot_specs {
                let storage_view = tex.create_view(&etalon::TextureViewDescriptor {
                    label: Some("qualia_ibl_convolve_storage_view"),
                    dimension: Some(etalon::TextureViewDimension::D2Array),
                    base_mip_level: mip_level,
                    mip_level_count: Some(1),
                    ..Default::default()
                });
                let bg = device.create_bind_group(&etalon::BindGroupDescriptor {
                    label: Some("qualia_ibl_convolve_bg"),
                    layout: bgl,
                    entries: &[
                        etalon::BindGroupEntry {
                            binding: 0,
                            resource: etalon::BindingResource::Buffer(etalon::BufferBinding {
                                buffer: &self.uniform_buf,
                                offset: u64::from(slot) * IBL_UNIFORM_SLOT_STRIDE,
                                size: param_size,
                            }),
                        },
                        etalon::BindGroupEntry {
                            binding: 1,
                            resource: etalon::BindingResource::TextureView(&storage_view),
                        },
                    ],
                });
                let mut cpass = encoder.begin_compute_pass(&etalon::ComputePassDescriptor {
                    label: Some("qualia_ibl_convolve_pass"),
                    timestamp_writes: None,
                });
                cpass.set_pipeline(pipeline);
                cpass.set_bind_group(0, &bg, &[]);
                let groups = dim.div_ceil(8);
                cpass.dispatch_workgroups(groups, groups, 6);
            }
            return IBL_CONVOLVE_DISPATCH_COUNT;
        }

        self.upload_cubemaps_cpu_fallback(queue, params);
        0
    }

    /// Computes and uploads diffuse irradiance (`32x32x6`), environment (`128x128x6`), and
    /// 5-mip GGX prefiltered specular (`128..8` x 6) RGBA16F cubemaps on CPU for adapters
    /// without compute shaders (e.g. WebGL2 / emulated storage backends).
    pub fn upload_cubemaps_cpu_fallback(&self, queue: &etalon::Queue, params: &IblCubemapParams) {
        if !self
            .brdf_lut_populated
            .load(std::sync::atomic::Ordering::Relaxed)
        {
            self.populate_brdf_lut(queue);
        }
        let cpu_data = generate_cubemaps_cpu_bytes(params);
        let write_cube = |tex: &etalon::Texture, mip: u32, dim: u32, bytes: &[u8]| {
            queue.write_texture(
                etalon::TexelCopyTextureInfo { texture: tex, mip_level: mip, origin: etalon::Origin3d::ZERO, aspect: etalon::TextureAspect::All },
                bytes,
                etalon::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(dim * 8), rows_per_image: Some(dim) },
                etalon::Extent3d { width: dim, height: dim, depth_or_array_layers: 6 },
            );
        };
        write_cube(&self.irradiance_cubemap, 0, IBL_IRRADIANCE_CUBEMAP_SIZE, &cpu_data.irradiance_rgba16f);
        if let Some((dim0, bytes0)) = cpu_data.specular_mips_rgba16f.first() {
            write_cube(&self.env_cubemap, 0, *dim0, bytes0);
        }
        for (mip, (dim, bytes)) in cpu_data.specular_mips_rgba16f.iter().enumerate() {
            write_cube(&self.specular_cubemap, mip as u32, *dim, bytes);
        }
    }
}

#[cfg(feature = "gpu")]
pub(super) struct CpuIblCubemapData {
    pub irradiance_rgba16f: Vec<u8>,
    pub specular_mips_rgba16f: Vec<(u32, Vec<u8>)>,
}

#[cfg(feature = "gpu")]
fn bake_cube_mip_rgba16f(dim: u32, eval_fn: &dyn Fn([f32; 3]) -> [f32; 3]) -> Vec<u8> {
    let d = dim as usize;
    let face_bytes = d * d * 8;
    let mut data = vec![0u8; face_bytes * 6];
    for face in 0..6u32 {
        for y in 0..d {
            let v = (((y as f32) + 0.5) / (d as f32)) * 2.0 - 1.0;
            for x in 0..d {
                let u = (((x as f32) + 0.5) / (d as f32)) * 2.0 - 1.0;
                let rgb = eval_fn(cubemap_face_uv_to_direction(face, [u, v]));
                let off = (face as usize) * face_bytes + (y * d + x) * 8;
                encode_rgba16f_pixel([rgb[0], rgb[1], rgb[2], 1.0], &mut data[off..off + 8]);
            }
        }
    }
    data
}

#[cfg(feature = "gpu")]
pub(super) const CPU_IRRADIANCE_SAMPLE_COUNT: u32 = 128;

#[cfg(feature = "gpu")]
pub(super) const fn cpu_specular_sample_count_for_mip(mip: u32) -> u32 {
    match mip {
        0 => 1,
        1 => 64,
        2 => 128,
        _ => 256,
    }
}

#[cfg(feature = "gpu")]
pub(super) fn generate_cubemaps_cpu_bytes(params: &IblCubemapParams) -> CpuIblCubemapData {
    let irradiance_rgba16f = bake_cube_mip_rgba16f(IBL_IRRADIANCE_CUBEMAP_SIZE, &|n| {
        cpu_convolve_irradiance_dir(n, params, CPU_IRRADIANCE_SAMPLE_COUNT)
    });
    let mut specular_mips_rgba16f = Vec::with_capacity(IBL_SPECULAR_MIP_COUNT as usize);
    for mip in 0..IBL_SPECULAR_MIP_COUNT {
        let dim = (IBL_SPECULAR_CUBEMAP_SIZE >> mip).max(1);
        let bytes = if mip == 0 {
            bake_cube_mip_rgba16f(dim, &|n| eval_procedural_sky_radiance_zero_heap(n, params))
        } else {
            let roughness = (mip as f32) / ((IBL_SPECULAR_MIP_COUNT - 1) as f32);
            let samples = cpu_specular_sample_count_for_mip(mip);
            bake_cube_mip_rgba16f(dim, &|n| cpu_prefilter_ggx_dir(n, roughness, params, samples))
        };
        specular_mips_rgba16f.push((dim, bytes));
    }
    CpuIblCubemapData { irradiance_rgba16f, specular_mips_rgba16f }
}

