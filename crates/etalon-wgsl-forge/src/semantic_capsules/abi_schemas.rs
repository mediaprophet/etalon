// Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.

use crate::abi_synthesis::{
    emit_wgsl_struct, AbiField, AbiScalarOrVec, AbiStructSchema, AbiSynthesisError,
};

#[cfg(feature = "prism-validate")]
use crate::abi_synthesis::verify_schema_with_prism;
#[cfg(feature = "prism-validate")]
use crate::layout_verifier::VerifiedStructLayout;

pub fn matter64_record_schema() -> AbiStructSchema {
    AbiStructSchema::storage(
        "Matter64Record",
        false,
        vec![
            AbiField::new("mass_density", AbiScalarOrVec::F32),
            AbiField::new("youngs_modulus", AbiScalarOrVec::F32),
            AbiField::new("shear_modulus", AbiScalarOrVec::F32),
            AbiField::new("poisson_ratio", AbiScalarOrVec::F32),
            AbiField::new("moisture_turgor_ratio", AbiScalarOrVec::F32),
            AbiField::new("thermal_capacity", AbiScalarOrVec::F32),
            AbiField::new("thermal_conductivity", AbiScalarOrVec::F32),
            AbiField::new("yield_strength", AbiScalarOrVec::F32),
            AbiField::new("biochemical_marker_id", AbiScalarOrVec::U32),
            AbiField::new("dielectric_permittivity", AbiScalarOrVec::F32),
            AbiField::new("acoustic_velocity_shear", AbiScalarOrVec::F32),
            AbiField::new("acoustic_velocity_bulk", AbiScalarOrVec::F32),
            AbiField::new("damping_loss_factor", AbiScalarOrVec::F32),
            AbiField::new("porosity", AbiScalarOrVec::F32),
            AbiField::new("temperature_k", AbiScalarOrVec::F32),
            AbiField::new("thermal_emissivity_lwir", AbiScalarOrVec::F32),
        ],
    )
    .with_host_align(64)
}

pub fn emf_wave_state_schema() -> AbiStructSchema {
    AbiStructSchema::storage(
        "EmfWaveState",
        false,
        vec![
            AbiField::new(
                "spectral_radiance",
                AbiScalarOrVec::array(AbiScalarOrVec::F32, 8),
            ),
            AbiField::new("polarization_stokes", AbiScalarOrVec::Vec4F32),
            AbiField::new("phase_coherence", AbiScalarOrVec::F32),
            AbiField::new("scattering_albedo", AbiScalarOrVec::F32),
            AbiField::new("extinction_coeff", AbiScalarOrVec::F32),
            AbiField::new("refractive_index_real", AbiScalarOrVec::F32),
            AbiField::new("absorbed_power_w_m2", AbiScalarOrVec::F32),
            AbiField::new("solar_band_absorptance", AbiScalarOrVec::F32),
            AbiField::new("thermal_lwir_emissivity", AbiScalarOrVec::F32),
            AbiField::new("waveband_profile_id", AbiScalarOrVec::U32),
        ],
    )
    .with_host_align(16)
}

pub fn cohort_descriptor_schema() -> AbiStructSchema {
    AbiStructSchema::storage(
        "CohortDescriptor",
        true,
        vec![
            AbiField::new("instance_offset", AbiScalarOrVec::U32),
            AbiField::new("instance_count", AbiScalarOrVec::U32),
            AbiField::new("diameter_min_m", AbiScalarOrVec::F32),
            AbiField::new("diameter_max_m", AbiScalarOrVec::F32),
            AbiField::new("matter_id", AbiScalarOrVec::U32),
            AbiField::new("flexural_rigidity_ei", AbiScalarOrVec::F32),
            AbiField::new("structural_damping", AbiScalarOrVec::F32),
            AbiField::new("flags", AbiScalarOrVec::U32),
        ],
    )
    .with_host_align(16)
}

pub fn fluid_pressure_field_schema() -> AbiStructSchema {
    AbiStructSchema::uniform(
        "FluidPressureField",
        vec![
            AbiField::new("cell_origin", AbiScalarOrVec::Vec4F32),
            AbiField::new("cell_dimensions", AbiScalarOrVec::Vec4F32),
            AbiField::new("grid_resolution", AbiScalarOrVec::Vec4U32),
        ],
    )
    .with_host_align(16)
}

pub fn instructive_direction_envelope_schema() -> AbiStructSchema {
    AbiStructSchema::uniform(
        "InstructiveDirectionEnvelope",
        vec![
            AbiField::new("origin_and_radius", AbiScalarOrVec::Vec4F32),
            AbiField::new("wind_vector_and_gust", AbiScalarOrVec::Vec4F32),
            AbiField::new("time_bounds_and_phase", AbiScalarOrVec::Vec4F32),
            AbiField::new("cohort_mask_and_flags", AbiScalarOrVec::Vec4U32),
        ],
    )
    .with_host_align(16)
}

pub fn frozen_abi_schemas() -> [AbiStructSchema; 5] {
    [
        matter64_record_schema(),
        emf_wave_state_schema(),
        cohort_descriptor_schema(),
        fluid_pressure_field_schema(),
        instructive_direction_envelope_schema(),
    ]
}

pub fn emit_frozen_abi_wgsl() -> Result<String, AbiSynthesisError> {
    let mut out = String::new();
    for schema in frozen_abi_schemas() {
        out.push_str(&emit_wgsl_struct(&schema)?);
        out.push('\n');
    }
    Ok(out)
}

#[cfg(feature = "prism-validate")]
pub fn verify_frozen_abi_schemas() -> Result<Vec<VerifiedStructLayout>, AbiSynthesisError> {
    let mut verified = Vec::with_capacity(5);
    for schema in frozen_abi_schemas() {
        verified.push(verify_schema_with_prism(&schema)?);
    }
    Ok(verified)
}
