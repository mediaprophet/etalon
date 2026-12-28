// Copyright (c) 2026 Timothy Charles Holborn. Licensed under CC BY-NC-ND 4.0

//! GPU compute pipeline compilation & dispatch helper for Regime III `exoskeletal_cuticle`
//! (`EXOSKELETAL_CUTICLE_WGSL`), wiring the arthropod/crustacean dicondylic hinge solver
//! cleanly for `SOTA-01C` and `SOTA-10`.

use super::exoskeletal_cuticle::{
    BicondylarHinge, CuticleSclerite, ExoHingeGpu, HemolymphHydraulics, EXOSKELETAL_CUTICLE_WGSL,
};
use super::SkeletalError;

/// 16-byte uniform parameter block matching `struct ExoParams` in `EXOSKELETAL_CUTICLE_WGSL`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ExoParamsGpu {
    pub hinge_count: u32,
    pub dt: f32,
    pub _pad0: u32,
    pub _pad1: u32,
}

const _: [(); 16] = [(); core::mem::size_of::<ExoParamsGpu>()];

/// Packs CPU `BicondylarHinge`, `HemolymphHydraulics`, `CuticleSclerite`, and net apodeme torque
/// into the 64-byte GPU record consumed by `EXOSKELETAL_CUTICLE_WGSL`.
pub fn build_exo_hinge_gpu(
    hinge: &BicondylarHinge,
    hydraulics: &HemolymphHydraulics,
    sclerite: &CuticleSclerite,
    apodeme_torque_nm: f64,
) -> Result<ExoHingeGpu, SkeletalError> {
    if !sclerite.effective_inertia_kg_m2.is_finite()
        || sclerite.effective_inertia_kg_m2 <= 0.0
        || !apodeme_torque_nm.is_finite()
    {
        return Err(SkeletalError::InvalidInput);
    }
    let (axis, _, _) = hinge.axis_and_pivot()?;
    let rigidity = sclerite.shell_rigidity_factor();
    let net_torque = hinge.external_torque_nm + apodeme_torque_nm;
    Ok(ExoHingeGpu {
        axis_theta: [
            axis[0] as f32,
            axis[1] as f32,
            axis[2] as f32,
            hinge.theta_rad as f32,
        ],
        omega_bounds_inertia: [
            hinge.omega_rad_s as f32,
            hinge.min_angle_rad as f32,
            hinge.max_angle_rad as f32,
            sclerite.effective_inertia_kg_m2 as f32,
        ],
        hyd_pressure_area_arm_sign: [
            hydraulics.pressure_pa as f32,
            hydraulics.effective_area_m2 as f32,
            hydraulics.hydraulic_moment_arm_m as f32,
            hydraulics.extension_sign as f32,
        ],
        torque_stiff_damp_rest: [
            net_torque as f32,
            (hinge.membrane_stiffness_nm_rad * rigidity) as f32,
            (hinge.membrane_damping_nm_s_rad * rigidity) as f32,
            hinge.rest_angle_rad as f32,
        ],
    })
}

/// Validates `EXOSKELETAL_CUTICLE_WGSL` through `prism` (`ValidationFlags::all()`) and SPIR-V emission.
pub fn validate_exoskeletal_cuticle_wgsl() -> Result<(), String> {
    let module = prism::front::wgsl::parse_str(EXOSKELETAL_CUTICLE_WGSL)
        .map_err(|e| format!("EXOSKELETAL_CUTICLE_WGSL parse failed: {e}"))?;
    let info = prism::valid::Validator::new(
        prism::valid::ValidationFlags::all(),
        prism::valid::Capabilities::all(),
    )
    .validate(&module)
    .map_err(|e| format!("EXOSKELETAL_CUTICLE_WGSL validation failed: {e:?}"))?;
    #[cfg(not(target_arch = "wasm32"))]
    {
        let spv = prism::back::spv::write_vec(
            &module,
            &info,
            &prism::back::spv::Options::default(),
            None,
        )
        .map_err(|e| format!("EXOSKELETAL_CUTICLE_WGSL SPIR-V emission failed: {e:?}"))?;
        if spv.is_empty() {
            return Err("EXOSKELETAL_CUTICLE_WGSL emitted empty SPIR-V".to_string());
        }
    }
    #[cfg(target_arch = "wasm32")]
    let _ = &info;
    Ok(())
}

/// Compiled GPU compute pipeline for `EXOSKELETAL_CUTICLE_WGSL` (`step_exoskeletal_hinges`).
#[cfg(feature = "gpu")]
pub struct ExoskeletalCuticlePipelineGpu {
    pub pipeline: etalon::ComputePipeline,
    pub bind_group_layout: etalon::BindGroupLayout,
}

#[cfg(feature = "gpu")]
impl ExoskeletalCuticlePipelineGpu {
    /// Compiles the `EXOSKELETAL_CUTICLE_WGSL` compute pipeline on compute-capable adapters.
    /// Returns `None` on non-compute backends (e.g. WebGL2) where callers run `step_exoskeletal_cuticle_zero_heap`.
    pub fn try_new(device: &etalon::Device) -> Option<Self> {
        if device.limits().max_compute_workgroups_per_dimension == 0
            || device.limits().max_storage_buffers_per_shader_stage == 0
        {
            return None;
        }
        let shader = device.create_shader_module(etalon::ShaderModuleDescriptor {
            label: Some("etalon-exoskeletal-cuticle-wgsl"),
            source: etalon::ShaderSource::Wgsl(EXOSKELETAL_CUTICLE_WGSL.into()),
        });
        let bind_group_layout =
            device.create_bind_group_layout(&etalon::BindGroupLayoutDescriptor {
                label: Some("etalon-exoskeletal-cuticle-bgl"),
                entries: &[
                    etalon::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: etalon::ShaderStages::COMPUTE,
                        ty: etalon::BindingType::Buffer {
                            ty: etalon::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: core::num::NonZeroU64::new(
                                core::mem::size_of::<ExoParamsGpu>() as u64,
                            ),
                        },
                        count: None,
                    },
                    etalon::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: etalon::ShaderStages::COMPUTE,
                        ty: etalon::BindingType::Buffer {
                            ty: etalon::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: core::num::NonZeroU64::new(
                                core::mem::size_of::<ExoHingeGpu>() as u64,
                            ),
                        },
                        count: None,
                    },
                ],
            });
        let pipeline_layout = device.create_pipeline_layout(&etalon::PipelineLayoutDescriptor {
            label: Some("etalon-exoskeletal-cuticle-pl"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&etalon::ComputePipelineDescriptor {
            label: Some("etalon-exoskeletal-cuticle-pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("step_exoskeletal_hinges"),
            compilation_options: Default::default(),
            cache: None,
        });
        Some(Self {
            pipeline,
            bind_group_layout,
        })
    }

    /// Dispatches `step_exoskeletal_hinges` over `hinge_count` dicondylic hinges (workgroup size 64).
    pub fn dispatch(
        &self,
        encoder: &mut etalon::CommandEncoder,
        bind_group: &etalon::BindGroup,
        hinge_count: u32,
    ) {
        if hinge_count == 0 {
            return;
        }
        let mut cpass = encoder.begin_compute_pass(&etalon::ComputePassDescriptor {
            label: Some("etalon-exoskeletal-cuticle-pass"),
            timestamp_writes: None,
        });
        cpass.set_pipeline(&self.pipeline);
        cpass.set_bind_group(0, bind_group, &[]);
        cpass.dispatch_workgroups(hinge_count.div_ceil(64), 1, 1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exoskeletal_cuticle_wgsl_validates_in_prism_and_packs_hinge_gpu() {
        validate_exoskeletal_cuticle_wgsl().expect("EXOSKELETAL_CUTICLE_WGSL must validate");
        let sclerite = CuticleSclerite::default();
        let hinge = BicondylarHinge::default();
        let hyd = HemolymphHydraulics {
            pressure_pa: 4_500.0,
            ..Default::default()
        };
        let gpu = build_exo_hinge_gpu(&hinge, &hyd, &sclerite, 0.002).unwrap();
        assert!((gpu.axis_theta[0] - 1.0).abs() < 1e-6);
        assert!((gpu.hyd_pressure_area_arm_sign[0] - 4_500.0).abs() < 1e-3);
        assert!(gpu.torque_stiff_damp_rest[0] > 0.0);
    }
}
