//! Specialist `qinst:SemanticInstrument` capsule registry, frozen ABI records,
//! and reference physics capsules for Etalon WGSL/WESL compute pipelines.
//!
//! Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.

pub mod abi_schemas;
pub mod reference_capsules;
pub mod registry;
pub mod shaders;

#[cfg(test)]
mod tests;

use bytemuck::{Pod, Zeroable};

#[cfg(feature = "prism-validate")]
pub use abi_schemas::verify_frozen_abi_schemas;
pub use abi_schemas::{
    cohort_descriptor_schema, emf_wave_state_schema, emit_frozen_abi_wgsl,
    fluid_pressure_field_schema, frozen_abi_schemas, instructive_direction_envelope_schema,
    matter64_record_schema,
};
pub use reference_capsules::{
    euler_bernoulli_branch_sway_capsule, kirchhoff_radiative_thermal_capsule,
    monin_obukhov_convective_cooling_capsule, reference_capsules, register_reference_capsules,
    EULER_BERNOULLI_URI, KIRCHHOFF_THERMAL_URI, MONIN_OBUKHOV_URI, STEFAN_BOLTZMANN_SIGMA,
};
pub use registry::{
    CapsuleOracleFn, CapsuleVerificationReport, DeterministicTestVector, SemanticCapsule,
    SemanticCapsuleError, SemanticCapsuleManifest, SemanticCapsuleRegistry, PC_PAYDOWN_POLICY_URI,
    QINST_SEMANTIC_INSTRUMENT_TYPE, SEMANTIC_CAPSULE_FORMAT_VERSION, SI_SEMANTIC_INSTRUMENT_TYPE,
};

/// Canonical WESL module path hosting the frozen §6.1–6.4 ABI struct definitions.
pub const FROZEN_ABI_MODULE_PATH: &str = "qinst::abi::frozen_records";

/// Frozen §6.1 constitutive material record (64 bytes, 64-byte aligned).
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct Matter64Record {
    pub mass_density: f32,
    pub youngs_modulus: f32,
    pub shear_modulus: f32,
    pub poisson_ratio: f32,
    pub moisture_turgor_ratio: f32,
    pub thermal_capacity: f32,
    pub thermal_conductivity: f32,
    pub yield_strength: f32,
    pub biochemical_marker_id: u32,
    pub dielectric_permittivity: f32,
    pub acoustic_velocity_shear: f32,
    pub acoustic_velocity_bulk: f32,
    pub damping_loss_factor: f32,
    pub porosity: f32,
    pub temperature_k: f32,
    pub thermal_emissivity_lwir: f32,
}

/// Frozen §6.2 full-spectrum electromagnetic wave state (80 bytes, 16-byte aligned).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct EmfWaveState {
    pub spectral_radiance: [f32; 8],
    pub polarization_stokes: [f32; 4],
    pub phase_coherence: f32,
    pub scattering_albedo: f32,
    pub extinction_coeff: f32,
    pub refractive_index_real: f32,
    pub absorbed_power_w_m2: f32,
    pub solar_band_absorptance: f32,
    pub thermal_lwir_emissivity: f32,
    pub waveband_profile_id: u32,
}

/// Frozen §6.3 structural cohort descriptor (32 bytes, 16-byte aligned).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct CohortDescriptor {
    pub instance_offset: u32,
    pub instance_count: u32,
    pub diameter_min_m: f32,
    pub diameter_max_m: f32,
    pub matter_id: u32,
    pub flexural_rigidity_ei: f32,
    pub structural_damping: f32,
    pub flags: u32,
}

/// Frozen §6.4 atmospheric fluid pressure field descriptor (48 bytes, 16-byte aligned).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct FluidPressureField {
    pub cell_origin: [f32; 4],
    pub cell_dimensions: [f32; 4],
    pub grid_resolution: [u32; 4],
}

/// Frozen §6.4 hierarchical instructive direction envelope (64 bytes, 16-byte aligned).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct InstructiveDirectionEnvelope {
    pub origin_and_radius: [f32; 4],
    pub wind_vector_and_gust: [f32; 4],
    pub time_bounds_and_phase: [f32; 4],
    pub cohort_mask_and_flags: [u32; 4],
}

const _: () = {
    assert!(core::mem::size_of::<Matter64Record>() == 64);
    assert!(core::mem::align_of::<Matter64Record>() == 64);
    assert!(core::mem::size_of::<EmfWaveState>() == 80);
    assert!(core::mem::align_of::<EmfWaveState>() == 16);
    assert!(core::mem::size_of::<CohortDescriptor>() == 32);
    assert!(core::mem::align_of::<CohortDescriptor>() == 16);
    assert!(core::mem::size_of::<FluidPressureField>() == 48);
    assert!(core::mem::align_of::<FluidPressureField>() == 16);
    assert!(core::mem::size_of::<InstructiveDirectionEnvelope>() == 64);
    assert!(core::mem::align_of::<InstructiveDirectionEnvelope>() == 16);
};

/// Frozen §6.1–6.4 WGSL struct definitions matching Rust host POD layouts byte-for-byte.
pub const FROZEN_ABI_WGSL: &str = r#"
struct Matter64Record {
    mass_density: f32,
    youngs_modulus: f32,
    shear_modulus: f32,
    poisson_ratio: f32,
    moisture_turgor_ratio: f32,
    thermal_capacity: f32,
    thermal_conductivity: f32,
    yield_strength: f32,
    biochemical_marker_id: u32,
    dielectric_permittivity: f32,
    acoustic_velocity_shear: f32,
    acoustic_velocity_bulk: f32,
    damping_loss_factor: f32,
    porosity: f32,
    temperature_k: f32,
    thermal_emissivity_lwir: f32,
};

struct EmfWaveState {
    spectral_radiance: array<f32, 8>,
    polarization_stokes: vec4<f32>,
    phase_coherence: f32,
    scattering_albedo: f32,
    extinction_coeff: f32,
    refractive_index_real: f32,
    absorbed_power_w_m2: f32,
    solar_band_absorptance: f32,
    thermal_lwir_emissivity: f32,
    waveband_profile_id: u32,
};

struct CohortDescriptor {
    instance_offset: u32,
    instance_count: u32,
    diameter_min_m: f32,
    diameter_max_m: f32,
    matter_id: u32,
    flexural_rigidity_ei: f32,
    structural_damping: f32,
    flags: u32,
};

struct FluidPressureField {
    cell_origin: vec4<f32>,
    cell_dimensions: vec4<f32>,
    grid_resolution: vec4<u32>,
};

struct InstructiveDirectionEnvelope {
    origin_and_radius: vec4<f32>,
    wind_vector_and_gust: vec4<f32>,
    time_bounds_and_phase: vec4<f32>,
    cohort_mask_and_flags: vec4<u32>,
};
"#;
