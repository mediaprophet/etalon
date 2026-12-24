//! 3D Clustered Multi-Light Culling (`cluster_light.wgsl`) + LTC Area Light GPU types.

/// 8 x 8 x 16 = 1,024 frustum clusters (`1024 * 16 = 16,384` bytes = WebGL2 `MAX_UNIFORM_BLOCK_SIZE`).
pub const CLUSTER_GRID_X: u32 = 8;
pub const CLUSTER_GRID_Y: u32 = 8;
pub const CLUSTER_GRID_Z: u32 = 16;
pub const CLUSTER_TOTAL_COUNT: u32 = CLUSTER_GRID_X * CLUSTER_GRID_Y * CLUSTER_GRID_Z;
pub const MAX_SCENE_LIGHTS: usize = 128;

pub const LIGHT_TYPE_DIRECTIONAL: f32 = 0.0;
pub const LIGHT_TYPE_POINT: f32 = 1.0;
pub const LIGHT_TYPE_SPOT: f32 = 2.0;
pub const LIGHT_TYPE_AREA_RECT: f32 = 3.0;
pub const LIGHT_TYPE_AREA_DISK: f32 = 4.0;
pub const LIGHT_TYPE_AREA_SPHERE: f32 = 5.0;

/// 80-byte (`5 x vec4<f32>`) GPU light record supporting Directional, Point, Spot, and LTC Area lights.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct SceneLightGpu {
    /// World-space xyz position, w = influence radius in meters.
    pub position_radius: [f32; 4],
    /// Linear RGB color, w = luminous intensity / radiance scale.
    pub color_intensity: [f32; 4],
    /// Unit direction (Directional: toward light; Spot: emission axis; Area: plane normal), w = light type.
    pub direction_type: [f32; 4],
    /// Spot: `[cos_inner, cos_outer, 0, 0]`; Area: `[tangent_u.xyz, half_width_or_radius]`.
    pub shape_or_cone: [f32; 4],
    /// Area: `[bitangent_v.xyz, half_height_or_radius]`.
    pub area_bitangent_height: [f32; 4],
}

const _: [(); 80] = [(); std::mem::size_of::<SceneLightGpu>()];

impl SceneLightGpu {
    pub fn directional(dir_toward_light: [f32; 3], color: [f32; 3], intensity: f32) -> Self {
        let d = normalize3(dir_toward_light);
        Self {
            position_radius: [0.0, 0.0, 0.0, 1.0e6],
            color_intensity: [
                color[0].max(0.0),
                color[1].max(0.0),
                color[2].max(0.0),
                intensity.max(0.0),
            ],
            direction_type: [d[0], d[1], d[2], LIGHT_TYPE_DIRECTIONAL],
            shape_or_cone: [0.0; 4],
            area_bitangent_height: [0.0; 4],
        }
    }

    pub fn point(position: [f32; 3], radius: f32, color: [f32; 3], intensity: f32) -> Self {
        Self {
            position_radius: [position[0], position[1], position[2], radius.max(0.05)],
            color_intensity: [
                color[0].max(0.0),
                color[1].max(0.0),
                color[2].max(0.0),
                intensity.max(0.0),
            ],
            direction_type: [0.0, -1.0, 0.0, LIGHT_TYPE_POINT],
            shape_or_cone: [0.0; 4],
            area_bitangent_height: [0.0; 4],
        }
    }

    pub fn spot(
        position: [f32; 3],
        direction: [f32; 3],
        radius: f32,
        inner_cone_rad: f32,
        outer_cone_rad: f32,
        color: [f32; 3],
        intensity: f32,
    ) -> Self {
        let d = normalize3(direction);
        let outer = outer_cone_rad.clamp(0.02, std::f32::consts::FRAC_PI_2);
        let inner = inner_cone_rad.clamp(0.01, outer - 0.005);
        Self {
            position_radius: [position[0], position[1], position[2], radius.max(0.05)],
            color_intensity: [
                color[0].max(0.0),
                color[1].max(0.0),
                color[2].max(0.0),
                intensity.max(0.0),
            ],
            direction_type: [d[0], d[1], d[2], LIGHT_TYPE_SPOT],
            shape_or_cone: [inner.cos(), outer.cos(), 1.0, 0.0],
            area_bitangent_height: [0.0; 4],
        }
    }

    /// Enables or disables local shadow-atlas casting for Point (`1`) and Spot (`2`) lights.
    #[inline]
    pub fn with_shadows(mut self, casts_shadows: bool) -> Self {
        let ltype = self.direction_type[3].round() as u32;
        if ltype == 1 || ltype == 2 {
            self.shape_or_cone[2] = if casts_shadows { 1.0 } else { 0.0 };
        }
        self
    }

    /// Returns true if this local Spot or Point light should allocate a local shadow atlas tile.
    #[inline]
    pub fn casts_shadows(&self) -> bool {
        let ltype = self.direction_type[3].round() as u32;
        (ltype == 1 || ltype == 2) && self.shape_or_cone[2] > 0.5 && self.color_intensity[3] > 0.0
    }

    #[allow(clippy::too_many_arguments)]
    pub fn area_rect(
        position: [f32; 3],
        normal: [f32; 3],
        tangent_u: [f32; 3],
        half_width: f32,
        half_height: f32,
        radius: f32,
        color: [f32; 3],
        intensity: f32,
    ) -> Self {
        let n = normalize3(normal);
        let raw_u = [
            tangent_u[0] - n[0] * dot3(tangent_u, n),
            tangent_u[1] - n[1] * dot3(tangent_u, n),
            tangent_u[2] - n[2] * dot3(tangent_u, n),
        ];
        let u = if dot3(raw_u, raw_u) > 1e-6 {
            normalize3(raw_u)
        } else {
            orthonormal_tangent(n)
        };
        let v = normalize3(cross3(n, u));
        Self {
            position_radius: [position[0], position[1], position[2], radius.max(0.1)],
            color_intensity: [
                color[0].max(0.0),
                color[1].max(0.0),
                color[2].max(0.0),
                intensity.max(0.0),
            ],
            direction_type: [n[0], n[1], n[2], LIGHT_TYPE_AREA_RECT],
            shape_or_cone: [u[0], u[1], u[2], half_width.max(0.02)],
            area_bitangent_height: [v[0], v[1], v[2], half_height.max(0.02)],
        }
    }

    pub fn area_disk(
        position: [f32; 3],
        normal: [f32; 3],
        disk_radius: f32,
        influence_radius: f32,
        color: [f32; 3],
        intensity: f32,
    ) -> Self {
        let n = normalize3(normal);
        let u = orthonormal_tangent(n);
        let v = normalize3(cross3(n, u));
        let r = disk_radius.max(0.02);
        Self {
            position_radius: [
                position[0],
                position[1],
                position[2],
                influence_radius.max(0.1),
            ],
            color_intensity: [
                color[0].max(0.0),
                color[1].max(0.0),
                color[2].max(0.0),
                intensity.max(0.0),
            ],
            direction_type: [n[0], n[1], n[2], LIGHT_TYPE_AREA_DISK],
            shape_or_cone: [u[0], u[1], u[2], r],
            area_bitangent_height: [v[0], v[1], v[2], r],
        }
    }

    pub fn area_sphere(
        position: [f32; 3],
        sphere_radius: f32,
        influence_radius: f32,
        color: [f32; 3],
        intensity: f32,
    ) -> Self {
        let r = sphere_radius.max(0.02);
        Self {
            position_radius: [
                position[0],
                position[1],
                position[2],
                influence_radius.max(0.1),
            ],
            color_intensity: [
                color[0].max(0.0),
                color[1].max(0.0),
                color[2].max(0.0),
                intensity.max(0.0),
            ],
            direction_type: [0.0, -1.0, 0.0, LIGHT_TYPE_AREA_SPHERE],
            shape_or_cone: [1.0, 0.0, 0.0, r],
            area_bitangent_height: [0.0, 0.0, 1.0, r],
        }
    }
}

/// 10,336-byte uniform block (`<= 16,384` WebGL2 UBO limit) shared by `cluster_light.wgsl` and `mesh.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct SceneLightsUniformGpu {
    /// `[width, height, near_plane, far_plane]`
    pub view_bounds: [f32; 4],
    /// Column-major right-handed world-to-view matrix.
    pub view_matrix: [[f32; 4]; 4],
    /// `[grid_x (8), grid_y (8), grid_z (16), active_light_count (0..=128)]`
    pub grid_and_count: [u32; 4],
    pub lights: [SceneLightGpu; MAX_SCENE_LIGHTS],
}

const _: [(); 10_336] = [(); std::mem::size_of::<SceneLightsUniformGpu>()];

impl Default for SceneLightsUniformGpu {
    fn default() -> Self {
        Self {
            view_bounds: [1.0, 1.0, 0.1, 1000.0],
            view_matrix: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            grid_and_count: [CLUSTER_GRID_X, CLUSTER_GRID_Y, CLUSTER_GRID_Z, 0],
            lights: [bytemuck::Zeroable::zeroed(); MAX_SCENE_LIGHTS],
        }
    }
}

/// 16,384-byte uniform/storage block (`1024 x vec4<u32>`) holding 128-bit light visibility masks per cluster.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ClusterLightMasksUniformGpu {
    pub masks: [[u32; 4]; CLUSTER_TOTAL_COUNT as usize],
}

const _: [(); 16_384] = [(); std::mem::size_of::<ClusterLightMasksUniformGpu>()];

impl Default for ClusterLightMasksUniformGpu {
    fn default() -> Self {
        Self {
            masks: [[0u32; 4]; CLUSTER_TOTAL_COUNT as usize],
        }
    }
}

/// 128-byte uniform block for `CLUSTER_LIGHT_WGSL` (`8 x 8 x 16 = 1,024` frustum clusters).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ClusterGridParamsGpu {
    pub grid_dim: [u32; 4],
    pub view_size: [f32; 4],
    pub fov_aspect: [f32; 4],
    pub view_matrix: [[f32; 4]; 4],
    pub light_count: u32,
    pub max_lights_per_cluster: u32,
    pub _pad0: u32,
    pub _pad1: u32,
}

const _: [(); 128] = [(); std::mem::size_of::<ClusterGridParamsGpu>()];

/// Active GPU compute + CPU-fallback owner for 3D Clustered Light Culling (`CLUSTER_LIGHT_WGSL`).
pub struct ClusterLightPipelineGpu {
    pub build_aabbs_pipeline: Option<etalon::ComputePipeline>,
    pub cull_lights_pipeline: Option<etalon::ComputePipeline>,
    pub bind_group_layout: Option<etalon::BindGroupLayout>,
    pub compute_bind_group: Option<etalon::BindGroup>,
    pub params_buf: etalon::Buffer,
    pub cluster_aabbs_buf: etalon::Buffer,
    pub scene_lights_buf: etalon::Buffer,
    pub cluster_masks_buf: etalon::Buffer,
    pub compute_supported: bool,
}

impl ClusterLightPipelineGpu {
    pub const TOTAL_CLUSTERS: u32 = CLUSTER_TOTAL_COUNT;
    pub const MAX_LIGHTS_PER_CLUSTER: u32 = MAX_SCENE_LIGHTS as u32;

    pub fn new(device: &etalon::Device, _max_lights: u32) -> Self {
        let limits = device.limits();
        let compute_supported = limits.max_compute_invocations_per_workgroup >= 64
            && limits.max_storage_buffers_per_shader_stage >= 2;

        let params_buf = device.create_buffer(&etalon::BufferDescriptor {
            label: Some("qualia_cluster_params_buf"),
            size: std::mem::size_of::<ClusterGridParamsGpu>() as u64,
            usage: etalon::BufferUsages::UNIFORM | etalon::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let aabbs_usage = if compute_supported {
            etalon::BufferUsages::STORAGE | etalon::BufferUsages::COPY_DST
        } else {
            etalon::BufferUsages::COPY_DST
        };
        let cluster_aabbs_buf = device.create_buffer(&etalon::BufferDescriptor {
            label: Some("qualia_cluster_aabbs_buf"),
            size: u64::from(Self::TOTAL_CLUSTERS) * 32,
            usage: aabbs_usage,
            mapped_at_creation: false,
        });

        let scene_lights_buf = device.create_buffer(&etalon::BufferDescriptor {
            label: Some("qualia_scene_lights_uniform_buf"),
            size: std::mem::size_of::<SceneLightsUniformGpu>() as u64,
            usage: etalon::BufferUsages::UNIFORM | etalon::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let masks_usage = if compute_supported {
            etalon::BufferUsages::STORAGE
                | etalon::BufferUsages::UNIFORM
                | etalon::BufferUsages::COPY_DST
        } else {
            etalon::BufferUsages::UNIFORM | etalon::BufferUsages::COPY_DST
        };
        let cluster_masks_buf = device.create_buffer(&etalon::BufferDescriptor {
            label: Some("qualia_cluster_masks_buf"),
            size: std::mem::size_of::<ClusterLightMasksUniformGpu>() as u64,
            usage: masks_usage,
            mapped_at_creation: false,
        });

        let (build_aabbs_pipeline, cull_lights_pipeline, bind_group_layout, compute_bind_group) =
            if compute_supported {
                let shader = device.create_shader_module(etalon::ShaderModuleDescriptor {
                    label: Some("qualia_cluster_light_wgsl"),
                    source: etalon::ShaderSource::Wgsl(
                        include_str!("../shaders/cluster_light.wgsl").into(),
                    ),
                });
                let storage_rw = |binding: u32| etalon::BindGroupLayoutEntry {
                    binding,
                    visibility: etalon::ShaderStages::COMPUTE,
                    ty: etalon::BindingType::Buffer {
                        ty: etalon::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                };
                let uniform_entry = |binding: u32| etalon::BindGroupLayoutEntry {
                    binding,
                    visibility: etalon::ShaderStages::COMPUTE,
                    ty: etalon::BindingType::Buffer {
                        ty: etalon::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                };
                let bgl = device.create_bind_group_layout(&etalon::BindGroupLayoutDescriptor {
                    label: Some("qualia_cluster_light_bgl"),
                    entries: &[
                        uniform_entry(0),
                        storage_rw(1),
                        uniform_entry(2),
                        storage_rw(3),
                    ],
                });
                let pl = device.create_pipeline_layout(&etalon::PipelineLayoutDescriptor {
                    label: Some("qualia_cluster_light_pl"),
                    bind_group_layouts: &[Some(&bgl)],
                    immediate_size: 0,
                });
                let build_pipe =
                    device.create_compute_pipeline(&etalon::ComputePipelineDescriptor {
                        label: Some("qualia_cluster_build_aabbs"),
                        layout: Some(&pl),
                        module: &shader,
                        entry_point: Some("cluster_build_aabbs"),
                        compilation_options: Default::default(),
                        cache: None,
                    });
                let cull_pipe =
                    device.create_compute_pipeline(&etalon::ComputePipelineDescriptor {
                        label: Some("qualia_cluster_cull_lights"),
                        layout: Some(&pl),
                        module: &shader,
                        entry_point: Some("cluster_cull_lights"),
                        compilation_options: Default::default(),
                        cache: None,
                    });
                let bg = device.create_bind_group(&etalon::BindGroupDescriptor {
                    label: Some("qualia_cluster_light_bg"),
                    layout: &bgl,
                    entries: &[
                        etalon::BindGroupEntry {
                            binding: 0,
                            resource: params_buf.as_entire_binding(),
                        },
                        etalon::BindGroupEntry {
                            binding: 1,
                            resource: cluster_aabbs_buf.as_entire_binding(),
                        },
                        etalon::BindGroupEntry {
                            binding: 2,
                            resource: scene_lights_buf.as_entire_binding(),
                        },
                        etalon::BindGroupEntry {
                            binding: 3,
                            resource: cluster_masks_buf.as_entire_binding(),
                        },
                    ],
                });
                (Some(build_pipe), Some(cull_pipe), Some(bgl), Some(bg))
            } else {
                (None, None, None, None)
            };

        Self {
            build_aabbs_pipeline,
            cull_lights_pipeline,
            bind_group_layout,
            compute_bind_group,
            params_buf,
            cluster_aabbs_buf,
            scene_lights_buf,
            cluster_masks_buf,
            compute_supported,
        }
    }

    /// Uploads `lights` + frustum parameters and dispatches GPU cluster culling (`2` dispatches),
    /// or executes exact CPU frustum culling on compute-less adapters (returns dispatch count).
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_cull(
        &self,
        queue: &etalon::Queue,
        encoder: &mut etalon::CommandEncoder,
        width: u32,
        height: u32,
        near: f32,
        far: f32,
        tan_half_fov_y: f32,
        view_matrix: [[f32; 4]; 4],
        lights: &[SceneLightGpu],
    ) -> u64 {
        let count = lights.len().min(MAX_SCENE_LIGHTS);
        let w = width.max(1) as f32;
        let h = height.max(1) as f32;
        let near_clamped = near.max(1e-4);
        let far_clamped = far.max(near_clamped + 1.0);
        let aspect = (w / h).max(0.05);

        let mut uniform = SceneLightsUniformGpu {
            view_bounds: [w, h, near_clamped, far_clamped],
            view_matrix,
            grid_and_count: [CLUSTER_GRID_X, CLUSTER_GRID_Y, CLUSTER_GRID_Z, count as u32],
            lights: [bytemuck::Zeroable::zeroed(); MAX_SCENE_LIGHTS],
        };
        uniform.lights[..count].copy_from_slice(&lights[..count]);
        queue.write_buffer(&self.scene_lights_buf, 0, bytemuck::bytes_of(&uniform));

        if count == 0 {
            let zero_masks = ClusterLightMasksUniformGpu::default();
            queue.write_buffer(&self.cluster_masks_buf, 0, bytemuck::bytes_of(&zero_masks));
            return 0;
        }

        let params = ClusterGridParamsGpu {
            grid_dim: [
                CLUSTER_GRID_X,
                CLUSTER_GRID_Y,
                CLUSTER_GRID_Z,
                Self::TOTAL_CLUSTERS,
            ],
            view_size: [w, h, near_clamped, far_clamped],
            fov_aspect: [tan_half_fov_y.max(1e-4), aspect, 0.0, 0.0],
            view_matrix,
            light_count: count as u32,
            max_lights_per_cluster: Self::MAX_LIGHTS_PER_CLUSTER,
            _pad0: 0,
            _pad1: 0,
        };
        queue.write_buffer(&self.params_buf, 0, bytemuck::bytes_of(&params));

        if let (Some(build_pipe), Some(cull_pipe), Some(bg)) = (
            self.build_aabbs_pipeline.as_ref(),
            self.cull_lights_pipeline.as_ref(),
            self.compute_bind_group.as_ref(),
        ) {
            let mut pass = encoder.begin_compute_pass(&etalon::ComputePassDescriptor {
                label: Some("qualia_cluster_light_cull_pass"),
                timestamp_writes: None,
            });
            pass.set_bind_group(0, bg, &[]);
            pass.set_pipeline(build_pipe);
            pass.dispatch_workgroups(1, 1, CLUSTER_GRID_Z);
            pass.set_pipeline(cull_pipe);
            pass.dispatch_workgroups(Self::TOTAL_CLUSTERS.div_ceil(64), 1, 1);
            return 2;
        }

        let masks = cull_lights_cpu_fallback(&params, &lights[..count]);
        queue.write_buffer(&self.cluster_masks_buf, 0, bytemuck::bytes_of(&masks));
        0
    }
}

/// CPU fallback matching `cluster_light.wgsl` bit-for-bit on adapters without compute shaders.
pub fn cull_lights_cpu_fallback(
    params: &ClusterGridParamsGpu,
    lights: &[SceneLightGpu],
) -> ClusterLightMasksUniformGpu {
    let mut out = ClusterLightMasksUniformGpu::default();
    let near = params.view_size[2].max(1e-4);
    let far = params.view_size[3].max(near + 1.0);
    let tan_y = params.fov_aspect[0].max(1e-4);
    let tan_x = tan_y * params.fov_aspect[1].max(0.05);
    let ratio = far / near;
    let count = lights.len().min(MAX_SCENE_LIGHTS);

    for tz in 0..CLUSTER_GRID_Z {
        let z_near = near * ratio.powf(tz as f32 / CLUSTER_GRID_Z as f32);
        let z_far = near * ratio.powf((tz + 1) as f32 / CLUSTER_GRID_Z as f32);
        for ty in 0..CLUSTER_GRID_Y {
            let v0 = ty as f32 / CLUSTER_GRID_Y as f32;
            let v1 = (ty + 1) as f32 / CLUSTER_GRID_Y as f32;
            let ny_b = (1.0 - v1) * 2.0 - 1.0;
            let ny_t = (1.0 - v0) * 2.0 - 1.0;
            let y_min = (ny_b * tan_y * z_near).min(ny_b * tan_y * z_far);
            let y_max = (ny_t * tan_y * z_near).max(ny_t * tan_y * z_far);
            for tx in 0..CLUSTER_GRID_X {
                let u0 = tx as f32 / CLUSTER_GRID_X as f32;
                let u1 = (tx + 1) as f32 / CLUSTER_GRID_X as f32;
                let nx0 = u0 * 2.0 - 1.0;
                let nx1 = u1 * 2.0 - 1.0;
                let x_min = (nx0 * tan_x * z_near).min(nx0 * tan_x * z_far);
                let x_max = (nx1 * tan_x * z_near).max(nx1 * tan_x * z_far);
                let aabb_min = [x_min, y_min, -z_far];
                let aabb_max = [x_max, y_max, -z_near];
                let aabb_c = [
                    0.5 * (aabb_min[0] + aabb_max[0]),
                    0.5 * (aabb_min[1] + aabb_max[1]),
                    0.5 * (aabb_min[2] + aabb_max[2]),
                ];
                let aabb_e = [
                    0.5 * (aabb_max[0] - aabb_min[0]),
                    0.5 * (aabb_max[1] - aabb_min[1]),
                    0.5 * (aabb_max[2] - aabb_min[2]),
                ];
                let aabb_r = dot3(aabb_e, aabb_e).sqrt();

                let mut mask = [0u32; 4];
                for (i, light) in lights.iter().take(count).enumerate() {
                    let ltype = light.direction_type[3].round() as u32;
                    let visible = if ltype == 0 {
                        true
                    } else {
                        let p = transform_point(
                            params.view_matrix,
                            [
                                light.position_radius[0],
                                light.position_radius[1],
                                light.position_radius[2],
                            ],
                        );
                        let mut r = light.position_radius[3].max(0.0);
                        if ltype >= 3 {
                            r += (light.shape_or_cone[3].powi(2)
                                + light.area_bitangent_height[3].powi(2))
                            .sqrt();
                        }
                        let mut hit = sphere_intersects_aabb_cpu(p, r, aabb_min, aabb_max);
                        if hit && ltype == 2 {
                            let d = normalize3(transform_dir(
                                params.view_matrix,
                                [
                                    light.direction_type[0],
                                    light.direction_type[1],
                                    light.direction_type[2],
                                ],
                            ));
                            let diff = [aabb_c[0] - p[0], aabb_c[1] - p[1], aabb_c[2] - p[2]];
                            if dot3(diff, d) < -aabb_r {
                                hit = false;
                            }
                        }
                        hit
                    };
                    if visible {
                        mask[i >> 5] |= 1u32 << (i & 31);
                    }
                }
                let idx =
                    (tx + ty * CLUSTER_GRID_X + tz * CLUSTER_GRID_X * CLUSTER_GRID_Y) as usize;
                out.masks[idx] = mask;
            }
        }
    }
    out
}

fn sphere_intersects_aabb_cpu(c: [f32; 3], r: f32, mn: [f32; 3], mx: [f32; 3]) -> bool {
    let dx = c[0] - c[0].clamp(mn[0], mx[0]);
    let dy = c[1] - c[1].clamp(mn[1], mx[1]);
    let dz = c[2] - c[2].clamp(mn[2], mx[2]);
    dx * dx + dy * dy + dz * dz <= r * r
}

fn transform_point(m: [[f32; 4]; 4], p: [f32; 3]) -> [f32; 3] {
    [
        m[0][0] * p[0] + m[1][0] * p[1] + m[2][0] * p[2] + m[3][0],
        m[0][1] * p[0] + m[1][1] * p[1] + m[2][1] * p[2] + m[3][1],
        m[0][2] * p[0] + m[1][2] * p[1] + m[2][2] * p[2] + m[3][2],
    ]
}

fn transform_dir(m: [[f32; 4]; 4], d: [f32; 3]) -> [f32; 3] {
    [
        m[0][0] * d[0] + m[1][0] * d[1] + m[2][0] * d[2],
        m[0][1] * d[0] + m[1][1] * d[1] + m[2][1] * d[2],
        m[0][2] * d[0] + m[1][2] * d[1] + m[2][2] * d[2],
    ]
}

fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn normalize3(v: [f32; 3]) -> [f32; 3] {
    let len = dot3(v, v).sqrt();
    if len > 1e-6 && len.is_finite() {
        [v[0] / len, v[1] / len, v[2] / len]
    } else {
        [0.0, 1.0, 0.0]
    }
}

fn orthonormal_tangent(n: [f32; 3]) -> [f32; 3] {
    let axis = if n[1].abs() < 0.9 {
        [0.0, 1.0, 0.0]
    } else {
        [1.0, 0.0, 0.0]
    };
    normalize3(cross3(axis, n))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_cluster_cull_places_local_point_light_only_in_intersecting_clusters() {
        let light = SceneLightGpu::point([0.0, 0.0, -5.0], 1.2, [1.0, 0.6, 0.2], 12.0);
        let params = ClusterGridParamsGpu {
            grid_dim: [
                CLUSTER_GRID_X,
                CLUSTER_GRID_Y,
                CLUSTER_GRID_Z,
                CLUSTER_TOTAL_COUNT,
            ],
            view_size: [512.0, 320.0, 0.1, 100.0],
            fov_aspect: [0.414_213_57, 1.6, 0.0, 0.0],
            view_matrix: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            light_count: 1,
            max_lights_per_cluster: 128,
            _pad0: 0,
            _pad1: 0,
        };
        let masks = cull_lights_cpu_fallback(&params, &[light]);
        let hit_count = masks.masks.iter().filter(|m| m[0] & 1 != 0).count();
        assert!(
            hit_count > 0,
            "point light in front of camera must hit clusters"
        );
        assert!(
            hit_count < CLUSTER_TOTAL_COUNT as usize / 2,
            "localized point light must be culled out of distant clusters, got {hit_count}"
        );
    }
}
