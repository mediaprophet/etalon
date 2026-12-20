//! Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.
//!
//! Unit tests for frozen 32-byte `CohortDescriptor` ABI, Euler-Bernoulli cross-section physics,
//! and `MeshletClusterGpu` fail-closed monotonicity (`WP-SOTA-14`).

use super::*;

#[test]
fn cohort_descriptor_matches_frozen_32b_abi_offsets() {
    assert_eq!(std::mem::size_of::<CohortDescriptor>(), 32);
    assert_eq!(std::mem::align_of::<CohortDescriptor>(), 16);
    assert_eq!(std::mem::offset_of!(CohortDescriptor, instance_offset), 0);
    assert_eq!(std::mem::offset_of!(CohortDescriptor, instance_count), 4);
    assert_eq!(std::mem::offset_of!(CohortDescriptor, diameter_min_m), 8);
    assert_eq!(std::mem::offset_of!(CohortDescriptor, diameter_max_m), 12);
    assert_eq!(std::mem::offset_of!(CohortDescriptor, matter_id), 16);
    assert_eq!(
        std::mem::offset_of!(CohortDescriptor, flexural_rigidity_ei),
        20
    );
    assert_eq!(
        std::mem::offset_of!(CohortDescriptor, structural_damping),
        24
    );
    assert_eq!(std::mem::offset_of!(CohortDescriptor, flags), 28);
}

#[test]
fn euler_bernoulli_rigidity_scales_quartically_16x_on_radius_doubling() {
    let e_wood = 11.0e9_f32;
    let thin = CohortDescriptor::from_circular_cantilever(
        0,
        1,
        0.05,
        1,
        e_wood,
        0.08,
        COHORT_FLAG_WIND_COUPLED,
    );
    let thick = CohortDescriptor::from_circular_cantilever(
        1,
        1,
        0.10,
        1,
        e_wood,
        0.08,
        COHORT_FLAG_WIND_COUPLED,
    );
    thin.validate().expect("thin cohort valid");
    thick.validate().expect("thick cohort valid");
    let ei_ratio = thick.flexural_rigidity_ei / thin.flexural_rigidity_ei;
    assert!((ei_ratio - 16.0).abs() < 1.0e-4);

    let w = [12.0, 0.0, 0.0];
    let l = 3.0;
    let d_thin = euler_bernoulli_cantilever_deflection_m(&thin, 1.0, l, w, [0.0; 3], 0.0, 0.0, 0.0);
    let d_thick =
        euler_bernoulli_cantilever_deflection_m(&thick, 1.0, l, w, [0.0; 3], 0.0, 0.0, 0.0);
    let expected_tip = w[0] * l.powi(4) / (8.0 * thin.flexural_rigidity_ei);
    assert!((d_thin[0] - expected_tip).abs() < 1.0e-5);
    assert!(((d_thin[0] / d_thick[0]) - 16.0).abs() < 1.0e-4);
}

#[test]
fn cross_section_rotation_preserves_radius_and_tilts_rim_orthogonal_to_beam() {
    let cohort = CohortDescriptor::from_circular_cantilever(
        0,
        1,
        0.08,
        1,
        3.2e8,
        0.1,
        COHORT_FLAG_WIND_COUPLED,
    );
    let rv = CohortRestVertexGpu {
        pos_s: [0.08, 3.0, 0.0, 1.0],
        normal_len: [1.0, 0.0, 0.0, 3.0],
        root_and_radius: [0.0, 0.0, 0.0, 0.08],
        ids: [0, 0, 0, 0],
    };
    let p = euler_bernoulli_deformed_vertex_pos_m(
        &cohort,
        &rv,
        3.0,
        [140.0, 0.0, 0.0],
        [0.0; 3],
        0.0,
        0.0,
        1.25,
        0.0,
    );
    let (delta, _) = euler_bernoulli_cantilever_state_m(
        &cohort,
        1.0,
        3.0,
        [140.0, 0.0, 0.0],
        [0.0; 3],
        0.0,
        0.0,
        1.25,
        0.0,
    );
    let dx = p[0] - delta[0];
    let dy = p[1] - (3.0 + delta[1]);
    let dz = p[2] - delta[2];
    let r_deformed = (dx * dx + dy * dy + dz * dz).sqrt();
    assert!(
        (r_deformed - 0.08).abs() < 1.0e-5,
        "cross-section radius must be preserved"
    );
    assert!(
        dy < -1.0e-3,
        "outer +X rim must dip downward under +X bending"
    );
}

#[test]
fn meshlet_cluster_validate_rejects_non_monotonic_and_bad_proj_scale_fails_safe() {
    let bad = MeshletClusterGpu {
        group_error_sphere: [0.0, 0.0, 0.0, 1.0],
        parent_error_sphere: [0.0, 0.0, 0.0, 1.0],
        error_params: [0.2, 0.2, 0.0, 0.0],
        draw_meta: [0, 18, 0, 0],
        dag_meta: [0, 1, 0, 0],
    };
    assert_eq!(
        bad.validate(),
        Err(MeshletValidationError::NonMonotonicError)
    );

    let p = project_meshlet_error_px([0.0, 0.0, -5.0, 1.0], 0.5, [0.0, 0.0, 0.0], 0.0);
    assert!(p > 0.0);
}

#[test]
fn cohort_validate_rejects_malformed_inputs_fail_closed() {
    let base = CohortDescriptor::from_circular_cantilever(
        0,
        1,
        0.05,
        0,
        9.0e9,
        0.05,
        COHORT_FLAG_WIND_COUPLED,
    );
    assert_eq!(
        CohortDescriptor {
            diameter_min_m: f32::NAN,
            ..base
        }
        .validate(),
        Err(CohortValidationError::NonFiniteField)
    );
    assert_eq!(
        CohortDescriptor {
            diameter_max_m: 0.01,
            ..base
        }
        .validate(),
        Err(CohortValidationError::InvalidDiameterRange)
    );
    assert_eq!(
        CohortDescriptor {
            flexural_rigidity_ei: 0.0,
            ..base
        }
        .validate(),
        Err(CohortValidationError::NonPositiveRigidity)
    );
    assert_eq!(
        CohortDescriptor {
            structural_damping: -0.1,
            ..base
        }
        .validate(),
        Err(CohortValidationError::NegativeDamping)
    );
    assert_eq!(
        CohortDescriptor {
            flags: 1 << 7,
            ..base
        }
        .validate(),
        Err(CohortValidationError::UnknownFlags(1 << 7))
    );
}
