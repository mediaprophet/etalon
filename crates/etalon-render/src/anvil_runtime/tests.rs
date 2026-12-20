//! Unit tests for Anvil `H0-H6MultiDisplay` specialization and strict no-fallback enforcement.
//!
//! Copyright (c) 2026 Timothy Charles Holborn — CC BY-NC-ND 4.0.

use super::*;

#[test]
fn all_seven_tiers_match_blueprint_and_pass_monotonic_progression() {
    let m = verify_monotonic_tier_progression().expect("7-tier matrix is monotonic");
    assert_eq!(
        (
            m[0].svt_max_virtual_dim,
            m[0].svt_atlas_slots(),
            m[0].output_adaptation_mode
        ),
        (512, 16, 5)
    );
    assert_eq!(
        (
            m[1].svt_max_virtual_dim,
            m[1].svt_atlas_slots(),
            m[1].shadow_cascade_count
        ),
        (1_024, 36, 3)
    );
    assert_eq!(
        (m[2].froxel_fog_dims, m[2].meshlet_error_threshold_px),
        (Some([64, 36, 24]), 2.0)
    );
    assert_eq!(
        (
            m[3].svt_atlas_slots(),
            m[3].meshlet_error_threshold_px,
            m[3].froxel_fog_dims
        ),
        (144, 1.0, Some([160, 90, 64]))
    );
    assert_eq!(
        (
            m[4].meshlet_error_threshold_px,
            m[5].svt_atlas_slots(),
            m[5].meshlet_error_threshold_px
        ),
        (0.75, 400, 0.5)
    );
    assert_eq!(
        m[6].output_adaptation_mode,
        OUTPUT_MODE_OUT07_MULTI_FRUSTUM_DISPLAY
    );
    assert!(
        m[6].multi_display_seam_safe
            && m[6].ssr_mode == AnvilSsrMode::Off
            && m[6].vignette_disabled
            && m[6].rig_locked_exposure
    );
    assert_eq!(
        (
            m[0].svt_min_allowed_mip_for_virtual_dim(4_096),
            m[3].svt_min_allowed_mip_for_virtual_dim(4_096)
        ),
        (3, 0)
    );
    assert_eq!(m[0].svt_min_allowed_mip_for_virtual_dim(3_000), 3);
}

#[test]
fn prism_pipeline_constants_match_specializer_18_plus_6_keys() {
    let h6 = AnvilRuntimeProfile::H6MultiDisplay.knobs();
    let all = h6.prism_pipeline_constants();
    assert_eq!(all.len(), 24);
    let keys: [&str; 24] = [
        "ANVIL_HW_PROFILE",
        "FIDELITY_TIER",
        "ASSURANCE_CLASS",
        "WORKGROUP_SIZE",
        "WORKGROUP_SIZE_X",
        "WORKGROUP_SIZE_Y",
        "SIMD_WIDTH",
        "SIMD_SUBGROUP_WIDTH",
        "USE_DP4A",
        "USE_COOP_MATRIX",
        "USE_HW_RT",
        "ENABLE_SPECTRAL_STOKES_EMF",
        "ENABLE_KULISCH_DETERMINISM",
        "SANCTUARY_VIS_ONLY_GATE",
        "MAX_VOLUMETRIC_STEPS",
        "RENDER_LENS_MODE",
        "COLOR_OUTPUT_ENCODING",
        "EMF_OUTPUT_SINK_MODE",
        "OUTPUT_ADAPTATION_MODE",
        "ENABLE_WORLD_SPACE_GI",
        "RIG_LOCKED_EXPOSURE",
        "DISABLE_PER_TILE_SSR",
        "DISABLE_PER_TILE_VIGNETTE",
        "MULTI_FRUSTUM_OVERSCAN_ENABLED",
    ];
    for (i, k) in keys.iter().enumerate() {
        assert_eq!(all[i].0, *k);
    }
    assert_eq!(
        (all[0].1, all[10].1, all[18].1, all[20].1, all[21].1, all[22].1),
        (6.0, 1.0, 6.0, 1.0, 1.0, 1.0)
    );
    let (sw_h6, _) = h6.resolve_for_adapter(false);
    assert_eq!(sw_h6.prism_base_constants()[10], ("USE_HW_RT", 0.0));
}

#[test]
fn strict_no_fallback_rejects_silent_downgrades_and_tags_sw_rt_bvh() {
    let req_h5 = AnvilRuntimeProfile::H5.knobs();
    let (sw_h5, sw_flag) = req_h5.resolve_for_adapter(false);
    assert!(sw_flag);
    let trace = validate_no_silent_downgrade(&req_h5, &sw_h5, true, false).unwrap();
    assert!(
        trace.software_rt_bvh_fallback_active && trace.gi_quality_tier == "H4_H5_rt_surfel_bvh"
    );
    assert!(matches!(
        validate_no_silent_downgrade(&req_h5, &sw_h5, true, true),
        Err(AnvilRuntimeError::SilentGiDowngrade { .. })
    ));

    let req_h3 = AnvilRuntimeProfile::H3.knobs();
    let (mut bad_gi, mut bad_svt, mut bad_fog, mut bad_mesh, mut bad_ao, mut bad_ssr) =
        (req_h3, req_h3, req_h3, req_h3, req_h3, req_h3);
    bad_gi.gi_quality_tier = AnvilGiLadderTier::H0H1IblOnly;
    bad_svt.svt_min_allowed_mip = 4;
    bad_fog.froxel_fog_dims = None;
    bad_mesh.meshlet_error_threshold_px = 4.0;
    bad_ao.ao_mode = AnvilAoMode::Off;
    bad_ssr.ssr_mode = AnvilSsrMode::Off;
    assert!(matches!(
        validate_no_silent_downgrade(&req_h3, &bad_gi, true, false),
        Err(AnvilRuntimeError::SilentGiDowngrade { .. })
    ));
    assert!(matches!(
        validate_no_silent_downgrade(&req_h3, &bad_svt, true, false),
        Err(AnvilRuntimeError::SilentPipelineDowngrade {
            subsystem: "svt_residency",
            ..
        })
    ));
    assert!(matches!(
        validate_no_silent_downgrade(&req_h3, &bad_fog, true, false),
        Err(AnvilRuntimeError::SilentPipelineDowngrade {
            subsystem: "froxel_fog",
            ..
        })
    ));
    assert!(matches!(
        validate_no_silent_downgrade(&req_h3, &bad_mesh, true, false),
        Err(AnvilRuntimeError::SilentPipelineDowngrade {
            subsystem: "meshlet_lod",
            ..
        })
    ));
    assert!(matches!(
        validate_no_silent_downgrade(&req_h3, &bad_ao, true, false),
        Err(AnvilRuntimeError::SilentPipelineDowngrade {
            subsystem: "ao",
            ..
        })
    ));
    assert!(matches!(
        validate_no_silent_downgrade(&req_h3, &bad_ssr, true, false),
        Err(AnvilRuntimeError::SilentPipelineDowngrade {
            subsystem: "ssr",
            ..
        })
    ));

    let json = serde_json::to_string(&trace).expect("serialize AnvilTraceSummary");
    assert!(
        json.contains("\"anvil_profile\":\"H5_ExhibitionCinema\"")
            && json.contains("\"software_rt_bvh_fallback_active\":true")
    );
}
