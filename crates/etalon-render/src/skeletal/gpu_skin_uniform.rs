//! Portable UBO PGA Dual-Quaternion Skinning Palette & Morph Vertex ABI (`WP-SOTA-11`).
//!
//! Fits 128 PGA dual-quaternion joint motors (`4,096 B`) + 16 morph target weights (`64 B`) +
//! flags (`16 B`) into a single `4,176 B` uniform buffer (`<= 16 KiB` WebGL2 UBO budget, `0`
//! SSBOs, `0` extra texture units). Shared identically across `mesh.wgsl`, `sun_shadow.wgsl`,
//! `ao_prepass.wgsl`, and `skin_morph_parity.wgsl`.

use super::{valid_motor, Motor};

/// Maximum joints supported in the WebGL2-safe `SkinningPaletteUniform` UBO (`4,176 B <= 16 KiB`).
pub const MAX_GPU_SKIN_UNIFORM_JOINTS: usize = 128;

/// Maximum morph target weights packed into `SkinningPaletteUniform`.
pub const MAX_GPU_MORPH_UNIFORM_WEIGHTS: usize = 16;

/// Single-frame 32-byte PGA dual-quaternion skinning motor (`r = [w,x,y,z]`, `d = 0.5*T*R`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuSkinMotor32 {
    pub r: [f32; 4],
    pub d: [f32; 4],
}

const _: [(); 32] = [(); core::mem::size_of::<GpuSkinMotor32>()];

impl Default for GpuSkinMotor32 {
    fn default() -> Self {
        Self::identity()
    }
}

impl GpuSkinMotor32 {
    #[inline]
    pub const fn identity() -> Self {
        Self {
            r: [1.0, 0.0, 0.0, 0.0],
            d: [0.0, 0.0, 0.0, 0.0],
        }
    }

    #[inline]
    pub fn from_motor(motor: &Motor) -> Self {
        let m = if valid_motor(motor) {
            motor.normalize()
        } else {
            Motor::identity()
        };
        Self {
            r: [m.r_w as f32, m.r_x as f32, m.r_y as f32, m.r_z as f32],
            d: [m.d_w as f32, m.d_x as f32, m.d_y as f32, m.d_z as f32],
        }
    }
}

/// 4,176-byte WebGL2-safe UBO bound at `@group(1) @binding(1)` across `mesh.wgsl`,
/// `sun_shadow.wgsl`, and `ao_prepass.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct SkinningPaletteUniform {
    /// `[skinning_enabled (0|1), joint_count, morph_target_count, vertex_count_for_parity]`
    pub counts_and_flags: [u32; 4],
    /// Up to 16 morph target weights in 4 std140 `vec4<f32>` rows.
    pub morph_weights: [[f32; 4]; 4],
    /// Up to 128 joint skinning PGA dual-quaternion motors.
    pub motors: [GpuSkinMotor32; MAX_GPU_SKIN_UNIFORM_JOINTS],
}

const _: [(); 4176] = [(); core::mem::size_of::<SkinningPaletteUniform>()];

impl Default for SkinningPaletteUniform {
    fn default() -> Self {
        Self::identity()
    }
}

impl SkinningPaletteUniform {
    pub fn identity() -> Self {
        Self {
            counts_and_flags: [0, 0, 0, 0],
            morph_weights: [[0.0; 4]; 4],
            motors: [GpuSkinMotor32::identity(); MAX_GPU_SKIN_UNIFORM_JOINTS],
        }
    }

    pub fn set_motors_f64(&mut self, skin_motors: &[Motor]) {
        let count = skin_motors.len().min(MAX_GPU_SKIN_UNIFORM_JOINTS);
        for (i, motor) in skin_motors.iter().take(count).enumerate() {
            self.motors[i] = GpuSkinMotor32::from_motor(motor);
        }
        for i in count..MAX_GPU_SKIN_UNIFORM_JOINTS {
            self.motors[i] = GpuSkinMotor32::identity();
        }
        self.counts_and_flags[0] = u32::from(count > 0);
        self.counts_and_flags[1] = count as u32;
    }

    pub fn set_motors_gpu(&mut self, motors: &[GpuSkinMotor32]) {
        let count = motors.len().min(MAX_GPU_SKIN_UNIFORM_JOINTS);
        self.motors[..count].copy_from_slice(&motors[..count]);
        for i in count..MAX_GPU_SKIN_UNIFORM_JOINTS {
            self.motors[i] = GpuSkinMotor32::identity();
        }
        self.counts_and_flags[0] = u32::from(count > 0);
        self.counts_and_flags[1] = count as u32;
    }

    pub fn set_morph_weights(&mut self, weights: &[f32]) {
        self.morph_weights = [[0.0; 4]; 4];
        let count = weights.len().min(MAX_GPU_MORPH_UNIFORM_WEIGHTS);
        for (i, &w) in weights.iter().take(count).enumerate() {
            self.morph_weights[i / 4][i % 4] = if w.is_finite() { w } else { 0.0 };
        }
        self.counts_and_flags[2] = count as u32;
    }
}

/// 72-byte per-vertex skinning + dual morph-target delta attribute uploaded once per mesh.
///
/// Consumes only 1 vertex buffer slot (`locations 5..=10`), keeping total vertex buffers `<= 6`
/// and attributes `<= 11` across Native Vulkan, WebGPU, and WebGL2 ES 3.00.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuSkinMorphVertex {
    pub joints: [u16; 4],
    pub weights: [f32; 4],
    pub morph0_pos: [f32; 3],
    pub morph0_norm: [f32; 3],
    pub morph1_pos: [f32; 3],
    pub morph1_norm: [f32; 3],
}

const _: [(); 72] = [(); core::mem::size_of::<GpuSkinMorphVertex>()];

impl Default for GpuSkinMorphVertex {
    fn default() -> Self {
        Self::static_neutral()
    }
}

impl GpuSkinMorphVertex {
    #[inline]
    pub const fn static_neutral() -> Self {
        Self {
            joints: [0; 4],
            weights: [0.0; 4],
            morph0_pos: [0.0; 3],
            morph0_norm: [0.0; 3],
            morph1_pos: [0.0; 3],
            morph1_norm: [0.0; 3],
        }
    }

    #[cfg(feature = "gpu")]
    pub const ATTRS_FULL: [etalon::VertexAttribute; 6] = [
        etalon::VertexAttribute {
            format: etalon::VertexFormat::Uint16x4,
            offset: 0,
            shader_location: 5,
        },
        etalon::VertexAttribute {
            format: etalon::VertexFormat::Float32x4,
            offset: 8,
            shader_location: 6,
        },
        etalon::VertexAttribute {
            format: etalon::VertexFormat::Float32x3,
            offset: 24,
            shader_location: 7,
        },
        etalon::VertexAttribute {
            format: etalon::VertexFormat::Float32x3,
            offset: 36,
            shader_location: 8,
        },
        etalon::VertexAttribute {
            format: etalon::VertexFormat::Float32x3,
            offset: 48,
            shader_location: 9,
        },
        etalon::VertexAttribute {
            format: etalon::VertexFormat::Float32x3,
            offset: 60,
            shader_location: 10,
        },
    ];

    #[cfg(feature = "gpu")]
    pub const ATTRS_POSITION_ONLY: [etalon::VertexAttribute; 4] = [
        etalon::VertexAttribute {
            format: etalon::VertexFormat::Uint16x4,
            offset: 0,
            shader_location: 5,
        },
        etalon::VertexAttribute {
            format: etalon::VertexFormat::Float32x4,
            offset: 8,
            shader_location: 6,
        },
        etalon::VertexAttribute {
            format: etalon::VertexFormat::Float32x3,
            offset: 24,
            shader_location: 7,
        },
        etalon::VertexAttribute {
            format: etalon::VertexFormat::Float32x3,
            offset: 48,
            shader_location: 9,
        },
    ];

    #[cfg(feature = "gpu")]
    pub fn vertex_buffer_layout() -> etalon::VertexBufferLayout<'static> {
        etalon::VertexBufferLayout {
            array_stride: core::mem::size_of::<Self>() as u64,
            step_mode: etalon::VertexStepMode::Vertex,
            attributes: &Self::ATTRS_FULL,
        }
    }

    #[cfg(feature = "gpu")]
    pub fn shadow_vertex_buffer_layout() -> etalon::VertexBufferLayout<'static> {
        etalon::VertexBufferLayout {
            array_stride: core::mem::size_of::<Self>() as u64,
            step_mode: etalon::VertexStepMode::Vertex,
            attributes: &Self::ATTRS_POSITION_ONLY,
        }
    }
}

/// Independent `f64` reference evaluator for morph target displacement followed by
/// 4-joint PGA dual-quaternion skinning (exact Plücker re-orthogonalization).
pub fn skin_morph_vertex_reference_f64(
    position: [f32; 3],
    normal: [f32; 3],
    attr: &GpuSkinMorphVertex,
    skin_motors: &[Motor],
    morph_weights: &[f32],
) -> ([f32; 3], [f32; 3]) {
    let mut p = [position[0] as f64, position[1] as f64, position[2] as f64];
    let mut n = [normal[0] as f64, normal[1] as f64, normal[2] as f64];
    let mw0 = morph_weights.first().copied().unwrap_or(0.0) as f64;
    let mw1 = morph_weights.get(1).copied().unwrap_or(0.0) as f64;
    if !morph_weights.is_empty() {
        for k in 0..3 {
            p[k] += (attr.morph0_pos[k] as f64) * mw0 + (attr.morph1_pos[k] as f64) * mw1;
            n[k] += (attr.morph0_norm[k] as f64) * mw0 + (attr.morph1_norm[k] as f64) * mw1;
        }
        let n_len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        if n_len > 1e-12 {
            n = [n[0] / n_len, n[1] / n_len, n[2] / n_len];
        }
    }
    let w_sum: f64 = attr.weights.iter().map(|&w| w as f64).sum();
    if skin_motors.is_empty() || w_sum <= 1e-6 {
        return (
            [p[0] as f32, p[1] as f32, p[2] as f32],
            [n[0] as f32, n[1] as f32, n[2] as f32],
        );
    }

    let max_j = skin_motors.len() - 1;
    let mut ref_r = [1.0f64, 0.0, 0.0, 0.0];
    for slot in 0..4 {
        if attr.weights[slot] > 0.0 {
            let m = skin_motors[(attr.joints[slot] as usize).min(max_j)].normalize();
            ref_r = [m.r_w, m.r_x, m.r_y, m.r_z];
            break;
        }
    }
    let mut r_sum = [0.0f64; 4];
    let mut d_sum = [0.0f64; 4];
    for slot in 0..4 {
        let w = attr.weights[slot] as f64;
        if w <= 0.0 || !w.is_finite() {
            continue;
        }
        let m = skin_motors[(attr.joints[slot] as usize).min(max_j)].normalize();
        let dot = ref_r[0] * m.r_w + ref_r[1] * m.r_x + ref_r[2] * m.r_y + ref_r[3] * m.r_z;
        let sign = if dot < 0.0 { -1.0 } else { 1.0 };
        let sw = w * sign;
        r_sum[0] += m.r_w * sw;
        r_sum[1] += m.r_x * sw;
        r_sum[2] += m.r_y * sw;
        r_sum[3] += m.r_z * sw;
        d_sum[0] += m.d_w * sw;
        d_sum[1] += m.d_x * sw;
        d_sum[2] += m.d_y * sw;
        d_sum[3] += m.d_z * sw;
    }
    let norm_sq =
        r_sum[0] * r_sum[0] + r_sum[1] * r_sum[1] + r_sum[2] * r_sum[2] + r_sum[3] * r_sum[3];
    let blended = if norm_sq < 1e-12 {
        Motor::identity()
    } else {
        let inv = norm_sq.sqrt().recip();
        let r = [
            r_sum[0] * inv,
            r_sum[1] * inv,
            r_sum[2] * inv,
            r_sum[3] * inv,
        ];
        let d_scaled = [
            d_sum[0] * inv,
            d_sum[1] * inv,
            d_sum[2] * inv,
            d_sum[3] * inv,
        ];
        let rd = r[0] * d_scaled[0] + r[1] * d_scaled[1] + r[2] * d_scaled[2] + r[3] * d_scaled[3];
        Motor {
            r_w: r[0],
            r_x: r[1],
            r_y: r[2],
            r_z: r[3],
            d_w: d_scaled[0] - r[0] * rd,
            d_x: d_scaled[1] - r[1] * rd,
            d_y: d_scaled[2] - r[2] * rd,
            d_z: d_scaled[3] - r[3] * rd,
        }
    };
    let p_out = blended.transform_point(p);
    let (rw, rx, ry, rz) = (blended.r_w, blended.r_x, blended.r_y, blended.r_z);
    let tx = 2.0 * (ry * n[2] - rz * n[1]);
    let ty = 2.0 * (rz * n[0] - rx * n[2]);
    let tz = 2.0 * (rx * n[1] - ry * n[0]);
    let n_rot = [
        n[0] + rw * tx + (ry * tz - rz * ty),
        n[1] + rw * ty + (rz * tx - rx * tz),
        n[2] + rw * tz + (rx * ty - ry * tx),
    ];
    let n_len = (n_rot[0] * n_rot[0] + n_rot[1] * n_rot[1] + n_rot[2] * n_rot[2])
        .sqrt()
        .max(1e-12);
    (
        [p_out[0] as f32, p_out[1] as f32, p_out[2] as f32],
        [
            (n_rot[0] / n_len) as f32,
            (n_rot[1] / n_len) as f32,
            (n_rot[2] / n_len) as f32,
        ],
    )
}

#[cfg(feature = "gpu")]
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct ParityOutVertex {
    position: [f32; 4],
    normal: [f32; 4],
}

/// GPU compute parity harness verifying WGSL PGA dual-quaternion skinning + morph output
/// directly against resident GPU mesh buffers.
#[cfg(feature = "gpu")]
pub struct SkinMorphParityGpu {
    pipeline: etalon::ComputePipeline,
    layout: etalon::BindGroupLayout,
}

#[cfg(feature = "gpu")]
impl SkinMorphParityGpu {
    pub fn try_new(device: &etalon::Device) -> Option<Self> {
        if device.limits().max_compute_workgroups_per_dimension == 0 {
            return None;
        }
        let shader = device.create_shader_module(etalon::ShaderModuleDescriptor {
            label: Some("etalon-skin-morph-parity-wgsl"),
            source: etalon::ShaderSource::Wgsl(
                include_str!("../shaders/skin_morph_parity.wgsl").into(),
            ),
        });
        let entry = |binding, ty| etalon::BindGroupLayoutEntry {
            binding,
            visibility: etalon::ShaderStages::COMPUTE,
            ty: etalon::BindingType::Buffer {
                ty,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&etalon::BindGroupLayoutDescriptor {
            label: Some("etalon-skin-morph-parity-layout"),
            entries: &[
                entry(0, etalon::BufferBindingType::Uniform),
                entry(1, etalon::BufferBindingType::Storage { read_only: true }),
                entry(2, etalon::BufferBindingType::Storage { read_only: true }),
                entry(3, etalon::BufferBindingType::Storage { read_only: true }),
                entry(4, etalon::BufferBindingType::Storage { read_only: false }),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&etalon::PipelineLayoutDescriptor {
            label: Some("etalon-skin-morph-parity-pipeline-layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&etalon::ComputePipelineDescriptor {
            label: Some("etalon-skin-morph-parity-pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        Some(Self { pipeline, layout })
    }

    pub fn evaluate_on_gpu(
        &self,
        device: &etalon::Device,
        queue: &etalon::Queue,
        skinning: &SkinningPaletteUniform,
        positions_buf: &etalon::Buffer,
        normals_buf: &etalon::Buffer,
        skin_morph_buf: &etalon::Buffer,
        vertex_count: u32,
    ) -> Result<(Vec<[f32; 3]>, Vec<[f32; 3]>), String> {
        use etalon::util::DeviceExt;
        if vertex_count == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        let mut u = *skinning;
        u.counts_and_flags[3] = vertex_count;
        let u_buf = device.create_buffer_init(&etalon::util::BufferInitDescriptor {
            label: Some("etalon-skin-parity-uniform"),
            contents: bytemuck::bytes_of(&u),
            usage: etalon::BufferUsages::UNIFORM,
        });
        let out_bytes = u64::from(vertex_count) * (core::mem::size_of::<ParityOutVertex>() as u64);
        let out_buf = device.create_buffer(&etalon::BufferDescriptor {
            label: Some("etalon-skin-parity-out"),
            size: out_bytes,
            usage: etalon::BufferUsages::STORAGE | etalon::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let staging = device.create_buffer(&etalon::BufferDescriptor {
            label: Some("etalon-skin-parity-staging"),
            size: out_bytes,
            usage: etalon::BufferUsages::COPY_DST | etalon::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let bind = device.create_bind_group(&etalon::BindGroupDescriptor {
            label: Some("etalon-skin-parity-bind"),
            layout: &self.layout,
            entries: &[
                etalon::BindGroupEntry {
                    binding: 0,
                    resource: u_buf.as_entire_binding(),
                },
                etalon::BindGroupEntry {
                    binding: 1,
                    resource: positions_buf.as_entire_binding(),
                },
                etalon::BindGroupEntry {
                    binding: 2,
                    resource: normals_buf.as_entire_binding(),
                },
                etalon::BindGroupEntry {
                    binding: 3,
                    resource: skin_morph_buf.as_entire_binding(),
                },
                etalon::BindGroupEntry {
                    binding: 4,
                    resource: out_buf.as_entire_binding(),
                },
            ],
        });
        let mut enc = device.create_command_encoder(&etalon::CommandEncoderDescriptor {
            label: Some("etalon-skin-parity-enc"),
        });
        {
            let mut cpass = enc.begin_compute_pass(&etalon::ComputePassDescriptor {
                label: Some("etalon-skin-parity-pass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.pipeline);
            cpass.set_bind_group(0, &bind, &[]);
            cpass.dispatch_workgroups(vertex_count.div_ceil(64), 1, 1);
        }
        enc.copy_buffer_to_buffer(&out_buf, 0, &staging, 0, out_bytes);
        queue.submit(Some(enc.finish()));
        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(etalon::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = device.poll(etalon::PollType::wait_indefinitely());
        rx.recv()
            .map_err(|_| "skin parity readback channel closed".to_string())?
            .map_err(|e| format!("skin parity map failed: {e:?}"))?;
        let view = slice
            .get_mapped_range()
            .map_err(|e| format!("skin parity mapped range failed: {e:?}"))?;
        let rows: &[ParityOutVertex] = bytemuck::cast_slice(&view);
        let mut positions = Vec::with_capacity(rows.len());
        let mut normals = Vec::with_capacity(rows.len());
        for row in rows {
            positions.push([row.position[0], row.position[1], row.position[2]]);
            normals.push([row.normal[0], row.normal[1], row.normal[2]]);
        }
        drop(view);
        staging.unmap();
        Ok((positions, normals))
    }
}
