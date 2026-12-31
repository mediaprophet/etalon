//! Unit tests for specialist `qinst:SemanticInstrument` capsules, frozen ABI
//! WGSL struct layouts, deterministic test vectors, and fail-closed honesty.

use std::collections::BTreeMap;

use super::*;

#[test]
fn reference_capsules_register_link_and_prism_validate() {
    let mut registry = SemanticCapsuleRegistry::new();
    let reports = register_reference_capsules(&mut registry)
        .expect("all three reference capsules must register and pass verification");
    assert_eq!(registry.len(), 3);
    assert_eq!(reports.len(), 3);

    for report in &reports {
        assert_eq!(report.vectors_passed, report.vectors_total);
        assert!(report.vectors_total >= 2);
        assert!(!report.prov_was_attributed_to.is_empty());
        assert_eq!(report.odrl_has_policy, PC_PAYDOWN_POLICY_URI);
        #[cfg(feature = "prism-validate")]
        {
            assert!(report.validation.prism_validated);
            assert!(report
                .validation
                .entry_points
                .iter()
                .any(|ep| ep == &report.wgsl_entry_point));
        }
    }

    assert!(registry
        .get_by_si_entry("qinst.euler_bernoulli.branch_sway")
        .is_some());
    assert!(registry
        .get_by_si_entry("qinst.kirchhoff.radiative_thermal")
        .is_some());
    assert!(registry
        .get_by_si_entry("qinst.monin_obukhov.convective_cooling")
        .is_some());
}

#[cfg(feature = "prism-validate")]
#[test]
fn frozen_abi_structs_match_prism_wgsl_layouts() {
    use crate::layout_verifier::verify_wgsl_struct_layout;
    use core::mem::{align_of, offset_of, size_of};

    // Matter64Record is 64-byte cache-line aligned on host (multiple of WGSL 4-byte scalar align).
    assert_eq!(size_of::<Matter64Record>(), 64);
    assert_eq!(align_of::<Matter64Record>(), 64);
    let m64 = verify_wgsl_struct_layout(
        FROZEN_ABI_WGSL,
        "Matter64Record",
        size_of::<Matter64Record>(),
        4,
        &[
            ("mass_density", offset_of!(Matter64Record, mass_density)),
            ("youngs_modulus", offset_of!(Matter64Record, youngs_modulus)),
            ("shear_modulus", offset_of!(Matter64Record, shear_modulus)),
            ("poisson_ratio", offset_of!(Matter64Record, poisson_ratio)),
            (
                "moisture_turgor_ratio",
                offset_of!(Matter64Record, moisture_turgor_ratio),
            ),
            (
                "thermal_capacity",
                offset_of!(Matter64Record, thermal_capacity),
            ),
            (
                "thermal_conductivity",
                offset_of!(Matter64Record, thermal_conductivity),
            ),
            ("yield_strength", offset_of!(Matter64Record, yield_strength)),
            (
                "biochemical_marker_id",
                offset_of!(Matter64Record, biochemical_marker_id),
            ),
            (
                "dielectric_permittivity",
                offset_of!(Matter64Record, dielectric_permittivity),
            ),
            (
                "acoustic_velocity_shear",
                offset_of!(Matter64Record, acoustic_velocity_shear),
            ),
            (
                "acoustic_velocity_bulk",
                offset_of!(Matter64Record, acoustic_velocity_bulk),
            ),
            (
                "damping_loss_factor",
                offset_of!(Matter64Record, damping_loss_factor),
            ),
            ("porosity", offset_of!(Matter64Record, porosity)),
            ("temperature_k", offset_of!(Matter64Record, temperature_k)),
            (
                "thermal_emissivity_lwir",
                offset_of!(Matter64Record, thermal_emissivity_lwir),
            ),
        ],
    )
    .expect("Matter64Record WGSL layout must match frozen 64-byte ABI");
    assert_eq!(m64.size, 64);
    assert_eq!(align_of::<Matter64Record>() % m64.align, 0);

    let emf = crate::assert_wgsl_struct_layout!(
        FROZEN_ABI_WGSL,
        EmfWaveState,
        "EmfWaveState",
        [
            spectral_radiance,
            polarization_stokes,
            phase_coherence,
            scattering_albedo,
            extinction_coeff,
            refractive_index_real,
            absorbed_power_w_m2,
            solar_band_absorptance,
            thermal_lwir_emissivity,
            waveband_profile_id
        ]
    );
    assert_eq!(emf.size, 80);
    assert_eq!(emf.align, 16);

    assert_eq!(size_of::<CohortDescriptor>(), 32);
    assert_eq!(align_of::<CohortDescriptor>(), 16);
    let cohort = verify_wgsl_struct_layout(
        FROZEN_ABI_WGSL,
        "CohortDescriptor",
        size_of::<CohortDescriptor>(),
        4,
        &[
            (
                "instance_offset",
                offset_of!(CohortDescriptor, instance_offset),
            ),
            (
                "instance_count",
                offset_of!(CohortDescriptor, instance_count),
            ),
            (
                "diameter_min_m",
                offset_of!(CohortDescriptor, diameter_min_m),
            ),
            (
                "diameter_max_m",
                offset_of!(CohortDescriptor, diameter_max_m),
            ),
            ("matter_id", offset_of!(CohortDescriptor, matter_id)),
            (
                "flexural_rigidity_ei",
                offset_of!(CohortDescriptor, flexural_rigidity_ei),
            ),
            (
                "structural_damping",
                offset_of!(CohortDescriptor, structural_damping),
            ),
            ("flags", offset_of!(CohortDescriptor, flags)),
        ],
    )
    .expect("CohortDescriptor WGSL layout must match frozen 32-byte ABI");
    assert_eq!(cohort.size, 32);
    assert_eq!(align_of::<CohortDescriptor>() % cohort.align, 0);

    let fluid = crate::assert_wgsl_struct_layout!(
        FROZEN_ABI_WGSL,
        FluidPressureField,
        "FluidPressureField",
        [cell_origin, cell_dimensions, grid_resolution]
    );
    assert_eq!(fluid.size, 48);
    assert_eq!(fluid.align, 16);

    let env = crate::assert_wgsl_struct_layout!(
        FROZEN_ABI_WGSL,
        InstructiveDirectionEnvelope,
        "InstructiveDirectionEnvelope",
        [
            origin_and_radius,
            wind_vector_and_gust,
            time_bounds_and_phase,
            cohort_mask_and_flags
        ]
    );
    assert_eq!(env.size, 64);
    assert_eq!(env.align, 16);
}

#[cfg(feature = "prism-validate")]
#[test]
fn abi_schemas_match_frozen_wgsl_and_host_layouts() {
    use crate::abi_synthesis::synthesize_abi_bundle;
    use crate::abi_synthesis::ShaderStageFlags;
    use crate::layout_verifier::verify_wgsl_struct_layout;
    use core::mem::{align_of, size_of};

    let emitted_wgsl = emit_frozen_abi_wgsl().expect("frozen ABI WGSL synthesis must succeed");
    let verified = verify_frozen_abi_schemas()
        .expect("all 5 frozen ABI schemas must pass Prism validation and layouter checks");
    assert_eq!(verified.len(), 5);

    let expected: [(&str, usize, usize); 5] = [
        ("Matter64Record", size_of::<Matter64Record>(), align_of::<Matter64Record>()),
        ("EmfWaveState", size_of::<EmfWaveState>(), align_of::<EmfWaveState>()),
        ("CohortDescriptor", size_of::<CohortDescriptor>(), align_of::<CohortDescriptor>()),
        ("FluidPressureField", size_of::<FluidPressureField>(), align_of::<FluidPressureField>()),
        (
            "InstructiveDirectionEnvelope",
            size_of::<InstructiveDirectionEnvelope>(),
            align_of::<InstructiveDirectionEnvelope>(),
        ),
    ];

    for (schema, (name, rust_size, rust_align)) in frozen_abi_schemas().iter().zip(expected) {
        let bundle = synthesize_abi_bundle(schema, 0, ShaderStageFlags::COMPUTE).unwrap();
        assert_eq!(bundle.layout.name, name);
        assert_eq!(bundle.layout.size, rust_size);
        assert_eq!(rust_align % bundle.layout.wgsl_align, 0);
        assert!(bundle.rust_src.contains("#[repr(C, align("));
        assert_eq!(bundle.bind_group_layout_desc.entries[0].min_binding_size, rust_size as u64);

        let offsets: Vec<(&str, usize)> = bundle
            .layout
            .fields
            .iter()
            .map(|f| (f.name.as_str(), f.offset))
            .collect();
        let frozen_check = verify_wgsl_struct_layout(
            FROZEN_ABI_WGSL,
            name,
            bundle.layout.size,
            bundle.layout.wgsl_align,
            &offsets,
        )
        .expect("synthesized schema must match FROZEN_ABI_WGSL byte-for-byte");
        let emitted_check = verify_wgsl_struct_layout(
            &emitted_wgsl,
            name,
            bundle.layout.size,
            bundle.layout.wgsl_align,
            &offsets,
        )
        .expect("combined emitted WGSL must match schema byte-for-byte");
        assert_eq!(frozen_check, emitted_check);
    }
}

#[test]
fn euler_bernoulli_doubling_radius_scales_ei_16x_and_deflection_1_over_16() {
    let mut registry = SemanticCapsuleRegistry::new();
    register_reference_capsules(&mut registry).unwrap();

    let capsule = registry.get(EULER_BERNOULLI_URI).unwrap();
    let out_r1 = registry
        .evaluate_inputs(EULER_BERNOULLI_URI, &capsule.test_vectors[0].inputs)
        .unwrap();
    let out_r2 = registry
        .evaluate_inputs(EULER_BERNOULLI_URI, &capsule.test_vectors[1].inputs)
        .unwrap();

    let ei_ratio = out_r2["flexural_rigidity_ei_n_m2"] / out_r1["flexural_rigidity_ei_n_m2"];
    let delta_ratio = out_r1["tip_deflection_m"] / out_r2["tip_deflection_m"];
    assert!((ei_ratio - 16.0).abs() < 1.0e-12);
    assert!((delta_ratio - 16.0).abs() < 1.0e-12);
}

#[test]
fn kirchhoff_black_panel_heats_substantially_faster_than_white_under_1000_w_m2() {
    let mut registry = SemanticCapsuleRegistry::new();
    register_reference_capsules(&mut registry).unwrap();

    let capsule = registry.get(KIRCHHOFF_THERMAL_URI).unwrap();
    let black = registry
        .evaluate_inputs(KIRCHHOFF_THERMAL_URI, &capsule.test_vectors[0].inputs)
        .unwrap();
    let white = registry
        .evaluate_inputs(KIRCHHOFF_THERMAL_URI, &capsule.test_vectors[1].inputs)
        .unwrap();

    assert!(black["absorbed_power_w_m2"] > white["absorbed_power_w_m2"] * 5.0);
    assert!(black["temp_rate_k_s"] > white["temp_rate_k_s"] * 8.0);
    assert!(black["lwir_emission_w_m2"] > 0.0);
    assert!(white["lwir_emission_w_m2"] > 0.0);
}

#[test]
fn monin_obukhov_7_m_s_breeze_cools_panel_faster_than_calm_air() {
    let mut registry = SemanticCapsuleRegistry::new();
    register_reference_capsules(&mut registry).unwrap();

    let capsule = registry.get(MONIN_OBUKHOV_URI).unwrap();
    let calm = registry
        .evaluate_inputs(MONIN_OBUKHOV_URI, &capsule.test_vectors[0].inputs)
        .unwrap();
    let breeze = registry
        .evaluate_inputs(MONIN_OBUKHOV_URI, &capsule.test_vectors[1].inputs)
        .unwrap();

    assert!(breeze["convective_coeff_w_m2_k"] > calm["convective_coeff_w_m2_k"] * 4.0);
    assert!(breeze["sensible_heat_flux_w_m2"] > calm["sensible_heat_flux_w_m2"] * 4.0);
    assert!(breeze["temp_rate_k_s"] < calm["temp_rate_k_s"] * 4.0);
}

#[test]
fn honesty_policy_fails_closed_on_missing_nan_or_unconserved_inputs() {
    let mut registry = SemanticCapsuleRegistry::new();
    register_reference_capsules(&mut registry).unwrap();

    // Missing required .m64 input.
    let mut missing_m64 = registry.get(EULER_BERNOULLI_URI).unwrap().test_vectors[0]
        .inputs
        .clone();
    missing_m64.remove("youngs_modulus_pa");
    assert_eq!(
        registry.evaluate_inputs(EULER_BERNOULLI_URI, &missing_m64),
        Err(SemanticCapsuleError::MissingRequiredInput {
            domain: "m64",
            field: "youngs_modulus_pa".to_string(),
        })
    );

    // Missing required .emf input.
    let mut missing_emf = registry.get(KIRCHHOFF_THERMAL_URI).unwrap().test_vectors[0]
        .inputs
        .clone();
    missing_emf.remove("solar_absorptance_alpha");
    assert_eq!(
        registry.evaluate_inputs(KIRCHHOFF_THERMAL_URI, &missing_emf),
        Err(SemanticCapsuleError::MissingRequiredInput {
            domain: "emf",
            field: "solar_absorptance_alpha".to_string(),
        })
    );

    // NaN input rejected.
    let mut nan_input = registry.get(MONIN_OBUKHOV_URI).unwrap().test_vectors[0]
        .inputs
        .clone();
    nan_input.insert("wind_speed_m_s".to_string(), f64::NAN);
    assert!(matches!(
        registry.evaluate_inputs(MONIN_OBUKHOV_URI, &nan_input),
        Err(SemanticCapsuleError::NonFiniteInput { field, .. }) if field == "wind_speed_m_s"
    ));

    // Negative wind speed rejected.
    let mut neg_wind = registry.get(MONIN_OBUKHOV_URI).unwrap().test_vectors[0]
        .inputs
        .clone();
    neg_wind.insert("wind_speed_m_s".to_string(), -2.5);
    assert!(matches!(
        registry.evaluate_inputs(MONIN_OBUKHOV_URI, &neg_wind),
        Err(SemanticCapsuleError::OutOfPhysicalBounds { field, .. }) if field == "wind_speed_m_s"
    ));

    // Kirchhoff rho + tau + alpha != 1.0 rejected fail-closed.
    let mut bad_kirchhoff = registry.get(KIRCHHOFF_THERMAL_URI).unwrap().test_vectors[0]
        .inputs
        .clone();
    bad_kirchhoff.insert("reflectance_rho".to_string(), 0.50);
    bad_kirchhoff.insert("transmittance_tau".to_string(), 0.10);
    bad_kirchhoff.insert("solar_absorptance_alpha".to_string(), 0.80);
    assert!(matches!(
        registry.evaluate_inputs(KIRCHHOFF_THERMAL_URI, &bad_kirchhoff),
        Err(SemanticCapsuleError::EnergyConservationViolation { .. })
    ));
}

#[test]
fn manifest_governance_rejects_missing_attribution_policy_or_non_fail_closed() {
    let mut registry = SemanticCapsuleRegistry::new();

    let mut no_attr = euler_bernoulli_branch_sway_capsule();
    no_attr.manifest.prov_was_attributed_to.clear();
    assert_eq!(
        registry.register_with_oracle(no_attr, reference_capsules::euler_bernoulli_oracle),
        Err(SemanticCapsuleError::MissingAttribution)
    );

    let mut no_policy = euler_bernoulli_branch_sway_capsule();
    no_policy.manifest.odrl_has_policy.clear();
    assert_eq!(
        registry.register_with_oracle(no_policy, reference_capsules::euler_bernoulli_oracle),
        Err(SemanticCapsuleError::MissingPolicy)
    );

    let mut not_fail_closed = euler_bernoulli_branch_sway_capsule();
    not_fail_closed.manifest.honesty_fail_closed = false;
    assert_eq!(
        registry.register_with_oracle(not_fail_closed, reference_capsules::euler_bernoulli_oracle),
        Err(SemanticCapsuleError::HonestyPolicyNotFailClosed)
    );

    #[cfg(feature = "prism-validate")]
    {
        let mut wrong_ep = euler_bernoulli_branch_sway_capsule();
        wrong_ep.manifest.wgsl_entry_point = "nonexistent_entry_point".to_string();
        assert!(matches!(
            registry.register_with_oracle(wrong_ep, reference_capsules::euler_bernoulli_oracle),
            Err(SemanticCapsuleError::MissingWgslEntryPoint { entry_point, .. })
                if entry_point == "nonexistent_entry_point"
        ));
    }

    let mut empty_map = BTreeMap::new();
    empty_map.insert("unused".to_string(), 1.0);
    assert!(matches!(
        registry.evaluate_inputs(EULER_BERNOULLI_URI, &empty_map),
        Err(SemanticCapsuleError::UnknownCapsule(_))
    ));
}
