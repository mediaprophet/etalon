//! Integration tests for Stage 4 GPU compute oracles and Anvil shader specialization.
//!
//! Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.

use std::collections::BTreeMap;

use etalon_wgsl_forge::wesl_domains::{
    gpu_oracles::{STAGE4_GPU_ORACLE_ENTRY, STAGE4_GPU_ORACLE_MODULE, STAGE4_GPU_ORACLE_WESL},
    link_with_etalon_domains,
};

#[test]
fn stage4_gpu_oracle_wesl_links_all_seven_domains() {
    let linked = link_with_etalon_domains(
        STAGE4_GPU_ORACLE_MODULE,
        STAGE4_GPU_ORACLE_WESL,
        &BTreeMap::new(),
    )
    .expect("STAGE4_GPU_ORACLE_WESL must link all imported domain modules");

    assert!(linked
        .wgsl
        .contains(&format!("fn {STAGE4_GPU_ORACLE_ENTRY}")));
    for domain in [
        "etalon::domain::flora",
        "etalon::domain::fauna",
        "etalon::domain::eco",
        "etalon::domain::cosmos",
        "etalon::domain::sense",
        "etalon::domain::bio",
        "etalon::domain::out",
    ] {
        assert!(
            linked.module_order.iter().any(|m| m == domain),
            "missing linked module {domain}"
        );
    }
}

#[cfg(feature = "prism-validate")]
#[test]
fn stage4_gpu_oracle_shader_specializes_across_anvil_h0_h3_h5() {
    let receipt =
        etalon_wgsl_forge::wesl_domains::gpu_oracles::verify_stage4_gpu_oracle_shader_specialization(
        )
        .expect("Stage 4 GPU oracle specialization across Anvil H0, H3, H5 must succeed");

    assert!(!receipt.linked_source_hash.is_empty());
    assert_ne!(receipt.h0_digest, receipt.h3_digest);
    assert_ne!(receipt.h3_digest, receipt.h5_digest);
    assert_ne!(receipt.h0_digest, receipt.h5_digest);
    assert!(receipt.h0_spirv_words_len > 0);
    assert!(receipt.h3_spirv_words_len > 0);
    assert!(receipt.h5_spirv_words_len > 0);
}

#[cfg(feature = "runtime")]
#[test]
#[serial_test::serial(gpu)]
fn stage4_gpu_oracles_execute_on_headless_gpu_device() {
    use etalon_wgsl_forge::wesl_domains::gpu_oracles::{
        execute_stage4_gpu_oracles_on_device, NO_GPU_ADAPTER_ERR_PREFIX,
    };

    match execute_stage4_gpu_oracles_on_device() {
        Ok(receipt) => {
            assert_eq!(receipt.validation_error_count, 0);
            assert_eq!(receipt.dispatched_lane_count, 64);
            assert!(receipt.prospect_min_component >= 0.0);
            assert!(receipt.prospect_rt_max <= 1.0 + 1.0e-5);
            assert!(receipt.stokes_min_slack >= -1.0e-5);
            assert!(receipt.hydrostat_max_det_drift <= 1.0e-5);
            assert!((receipt.kerr_schwarzschild_r_plus - 2.0).abs() <= 1.0e-5);
            assert!((receipt.kerr_schwarzschild_r_isco - 6.0).abs() <= 1.0e-4);
            assert!(receipt.kerr_kerr85_r_plus > 1.0 && receipt.kerr_kerr85_r_plus < 2.0);
            assert!(
                receipt.kerr_kerr85_r_isco > receipt.kerr_kerr85_r_plus
                    && receipt.kerr_kerr85_r_isco < 6.0
            );
            assert!(receipt.kerr_max_null_residual <= 5.0e-5);
            assert!(receipt.doppler_liouville_max_drift <= 1.0e-5);
            assert!(receipt.swe_min_depth >= -1.0e-6);
            assert!(receipt.swe_relative_mass_drift <= 1.0e-5);
            assert!(receipt.sanctuary_unshielded_diff > 0.01);
            assert_eq!(receipt.sanctuary_egress_diff, 0.0);
            assert!(receipt.harding_raw_violations >= 1);
            assert_eq!(receipt.harding_post_violations, 0);
            assert!(receipt.harding_max_clamped_step_dy <= 0.0985);
            assert_eq!(receipt.kulisch_fwd_u64, 20);
            assert_eq!(receipt.kulisch_rev_u64, 20);
            assert_eq!(receipt.kulisch_permutation_bit_diff, 0);
            assert!(receipt.kulisch_all_perms_match);
            assert_eq!(receipt.epistemic_zero_unc_leak, 0.0);
            assert!(receipt.symplectic_max_energy_drift <= 1.0e-4);
            assert!(receipt.df64_ecef_rebase_err <= 1.0e-5);
            assert!(receipt.agx_tonemap_luma > 0.0 && receipt.agx_tonemap_luma <= 1.0);
        }
        Err(err) if err.starts_with(NO_GPU_ADAPTER_ERR_PREFIX) => {
            eprintln!("Skipping stage4_gpu_oracles GPU execution test: {err}");
        }
        Err(err) => {
            panic!("Stage 4 GPU oracle execution failed on GPU device: {err}");
        }
    }
}
