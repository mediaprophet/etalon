// Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.

use thiserror::Error;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ParityTolerance {
    pub abs: f64,
    pub rel: f64,
}

impl Default for ParityTolerance {
    fn default() -> Self {
        Self {
            abs: 1.0e-5,
            rel: 1.0e-4,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParityBackend {
    CpuOracleAndPrism,
    GpuCompute,
}

#[derive(Debug, Clone)]
pub struct ParityHarnessCase {
    pub name: String,
    pub wgsl_source: String,
    pub entry_point: String,
    pub tolerance: ParityTolerance,
    pub workgroups: [u32; 3],
    pub inputs: Vec<f32>,
    pub expected_outputs: Vec<f32>,
    pub cpu_kernel: fn(&[f32]) -> Vec<f32>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ParityReport {
    pub case_name: String,
    pub backend: ParityBackend,
    pub elements_checked: usize,
    pub max_abs_err: f64,
    pub max_rel_err: f64,
    pub passed: bool,
}

#[derive(Error, Debug, Clone, PartialEq)]
pub enum ParityError {
    #[error("WGSL parse/validation failed for `{case_name}`: {message}")]
    WgslInvalid { case_name: String, message: String },
    #[error("missing entry point `{entry_point}` in `{case_name}`")]
    MissingEntryPoint {
        case_name: String,
        entry_point: String,
    },
    #[error("output length mismatch in `{case_name}`: expected {expected}, got {actual}")]
    LengthMismatch {
        case_name: String,
        expected: usize,
        actual: usize,
    },
    #[error("non-finite value at index {index} in `{case_name}`")]
    NonFiniteValue { case_name: String, index: usize },
    #[error(
        "tolerance exceeded in `{case_name}` at index {index}: ref={expected}, actual={actual}, abs={abs_err}, rel={rel_err}"
    )]
    ToleranceExceeded {
        case_name: String,
        index: usize,
        expected: f32,
        actual: f32,
        abs_err: f64,
        rel_err: f64,
    },
    #[error("GPU execution error in `{case_name}`: {message}")]
    GpuError { case_name: String, message: String },
}

pub fn compare_buffers(
    case_name: &str,
    expected: &[f32],
    actual: &[f32],
    tol: ParityTolerance,
) -> Result<(f64, f64), ParityError> {
    if expected.len() != actual.len() {
        return Err(ParityError::LengthMismatch {
            case_name: case_name.to_string(),
            expected: expected.len(),
            actual: actual.len(),
        });
    }
    let mut max_abs_err = 0.0f64;
    let mut max_rel_err = 0.0f64;
    for (idx, (&exp, &act)) in expected.iter().zip(actual.iter()).enumerate() {
        if !exp.is_finite() || !act.is_finite() {
            return Err(ParityError::NonFiniteValue {
                case_name: case_name.to_string(),
                index: idx,
            });
        }
        let abs_err = (f64::from(act) - f64::from(exp)).abs();
        let denom = f64::from(exp).abs().max(f64::from(act).abs()).max(1.0e-12);
        let rel_err = abs_err / denom;
        max_abs_err = max_abs_err.max(abs_err);
        max_rel_err = max_rel_err.max(rel_err);
        if abs_err > tol.abs && rel_err > tol.rel {
            return Err(ParityError::ToleranceExceeded {
                case_name: case_name.to_string(),
                index: idx,
                expected: exp,
                actual: act,
                abs_err,
                rel_err,
            });
        }
    }
    Ok((max_abs_err, max_rel_err))
}

impl ParityHarnessCase {
    pub fn run(&self) -> Result<ParityReport, ParityError> {
        #[cfg(feature = "prism-validate")]
        validate_wgsl_entry(&self.name, &self.wgsl_source, &self.entry_point)?;

        let cpu_out = (self.cpu_kernel)(&self.inputs);
        let (cpu_abs, cpu_rel) =
            compare_buffers(&self.name, &self.expected_outputs, &cpu_out, self.tolerance)?;

        #[cfg(all(feature = "runtime", not(target_family = "wasm")))]
        if let Some(gpu_out) = try_dispatch_gpu_f32(self)? {
            let (gpu_abs, gpu_rel) =
                compare_buffers(&self.name, &cpu_out, &gpu_out, self.tolerance)?;
            return Ok(ParityReport {
                case_name: self.name.clone(),
                backend: ParityBackend::GpuCompute,
                elements_checked: gpu_out.len(),
                max_abs_err: gpu_abs.max(cpu_abs),
                max_rel_err: gpu_rel.max(cpu_rel),
                passed: true,
            });
        }

        Ok(ParityReport {
            case_name: self.name.clone(),
            backend: ParityBackend::CpuOracleAndPrism,
            elements_checked: cpu_out.len(),
            max_abs_err: cpu_abs,
            max_rel_err: cpu_rel,
            passed: true,
        })
    }
}

#[cfg(feature = "prism-validate")]
fn validate_wgsl_entry(case_name: &str, wgsl: &str, entry_point: &str) -> Result<(), ParityError> {
    let module = prism::front::wgsl::parse_str(wgsl).map_err(|err| ParityError::WgslInvalid {
        case_name: case_name.to_string(),
        message: err.emit_to_string(wgsl),
    })?;
    let mut validator = prism::valid::Validator::new(
        prism::valid::ValidationFlags::all(),
        prism::valid::Capabilities::all(),
    );
    validator
        .validate(&module)
        .map_err(|err| ParityError::WgslInvalid {
            case_name: case_name.to_string(),
            message: format!("{err:?}"),
        })?;
    if !module.entry_points.iter().any(|ep| ep.name == entry_point) {
        return Err(ParityError::MissingEntryPoint {
            case_name: case_name.to_string(),
            entry_point: entry_point.to_string(),
        });
    }
    Ok(())
}

#[cfg(all(feature = "runtime", not(target_family = "wasm")))]
fn try_dispatch_gpu_f32(case: &ParityHarnessCase) -> Result<Option<Vec<f32>>, ParityError> {
    use wgpu::util::DeviceExt;

    let instance = wgpu::Instance::default();
    let Some(adapter) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::LowPower,
        compatible_surface: None,
        force_fallback_adapter: false,
        apply_limit_buckets: false,
    }))
    .ok() else {
        return Ok(None);
    };

    let (device, queue) = match pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())) {
        Ok(pair) => pair,
        Err(_) => return Ok(None),
    };

    let out_len = case.expected_outputs.len();
    let out_bytes = (out_len * core::mem::size_of::<f32>()) as u64;
    if out_bytes == 0 {
        return Ok(Some(Vec::new()));
    }

    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(&case.name),
        source: wgpu::ShaderSource::Wgsl(case.wgsl_source.as_str().into()),
    });

    let input_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("parity_in"),
        contents: bytemuck::cast_slice(&case.inputs),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let output_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("parity_out"),
        size: out_bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let staging_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("parity_staging"),
        size: out_bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("parity_bgl"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    });

    let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("parity_bg"),
        layout: &bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: input_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: output_buf.as_entire_binding(),
            },
        ],
    });

    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("parity_pl"),
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });

    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(&case.name),
        layout: Some(&pl),
        module: &shader,
        entry_point: Some(&case.entry_point),
        compilation_options: Default::default(),
        cache: None,
    });

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("parity_enc"),
    });
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("parity_pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(case.workgroups[0], case.workgroups[1], case.workgroups[2]);
    }
    encoder.copy_buffer_to_buffer(&output_buf, 0, &staging_buf, 0, out_bytes);
    queue.submit(Some(encoder.finish()));

    let slice = staging_buf.slice(..);
    let (tx, rx) = futures_channel::oneshot::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    let map_res = pollster::block_on(rx).map_err(|_| ParityError::GpuError {
        case_name: case.name.clone(),
        message: "readback channel closed".to_string(),
    })?;
    map_res.map_err(|err| ParityError::GpuError {
        case_name: case.name.clone(),
        message: format!("{err:?}"),
    })?;

    let view = slice.get_mapped_range().map_err(|err| ParityError::GpuError {
        case_name: case.name.clone(),
        message: format!("{err:?}"),
    })?;
    let result: Vec<f32> = bytemuck::cast_slice(&view).to_vec();
    drop(view);
    staging_buf.unmap();
    Ok(Some(result))
}

#[cfg(test)]
mod tests {
    use super::*;

    const SDF_SPHERE_WGSL: &str = r#"
@group(0) @binding(0) var<storage, read> input_pts: array<f32>;
@group(0) @binding(1) var<storage, read_write> out_dist: array<f32>;

@compute @workgroup_size(64)
fn cs_sdf_sphere(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= arrayLength(&out_dist)) {
        return;
    }
    let b = i * 4u;
    let p = vec3<f32>(input_pts[b], input_pts[b + 1u], input_pts[b + 2u]);
    let r = input_pts[b + 3u];
    out_dist[i] = length(p) - r;
}
"#;

    fn cpu_sdf_sphere(inputs: &[f32]) -> Vec<f32> {
        inputs
            .chunks_exact(4)
            .map(|c| (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt() - c[3])
            .collect()
    }

    #[test]
    fn sdf_sphere_dual_target_parity_passes() {
        let inputs = vec![
            0.0, 0.0, 0.0, 1.0,
            3.0, 4.0, 0.0, 2.0,
            1.0, 2.0, 2.0, 3.0,
            0.5, -0.5, 0.5, 0.25,
        ];
        let expected = vec![-1.0, 3.0, 0.0, 0.616_025_4];
        let case = ParityHarnessCase {
            name: "sdf_sphere_leaf".to_string(),
            wgsl_source: SDF_SPHERE_WGSL.to_string(),
            entry_point: "cs_sdf_sphere".to_string(),
            tolerance: ParityTolerance::default(),
            workgroups: [1, 1, 1],
            inputs,
            expected_outputs: expected,
            cpu_kernel: cpu_sdf_sphere,
        };
        let report = case.run().expect("parity harness must pass");
        assert!(report.passed);
        assert_eq!(report.elements_checked, 4);
        assert!(report.max_abs_err <= 1.0e-5);
    }

    #[test]
    fn parity_comparison_fails_closed_on_drift_and_nan() {
        let err = compare_buffers(
            "drift_case",
            &[1.0, 2.0],
            &[1.0, 2.1],
            ParityTolerance::default(),
        )
        .unwrap_err();
        assert!(matches!(err, ParityError::ToleranceExceeded { index: 1, .. }));

        let nan_err = compare_buffers(
            "nan_case",
            &[1.0],
            &[f32::NAN],
            ParityTolerance::default(),
        )
        .unwrap_err();
        assert_eq!(
            nan_err,
            ParityError::NonFiniteValue {
                case_name: "nan_case".to_string(),
                index: 0,
            }
        );
    }
}
