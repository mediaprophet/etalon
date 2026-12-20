//! Prism override constants, monotonic tier progression checks, and strict no-fallback audits
//! for Anvil `H0-H6MultiDisplay` specialization (`WP-SOTA-17`).
//!
//! Copyright (c) 2026 Timothy Charles Holborn — CC BY-NC-ND 4.0.

use super::{
    bool_f64, AnvilGiLadderTier, AnvilRuntimeError, AnvilRuntimeProfile, AnvilSsrMode,
    AnvilTraceSummary, EtalonTierKnobSet, OUTPUT_MODE_OUT07_MULTI_FRUSTUM_DISPLAY,
};

impl EtalonTierKnobSet {
    /// 18 base Prism override constants matching `anvil-gpu/src/specializer.rs:678-702`.
    pub const fn prism_base_constants(self) -> [(&'static str, f64); 18] {
        let p = self.profile.as_u8();
        let simd = if p >= AnvilRuntimeProfile::H3.as_u8() {
            32.0
        } else {
            16.0
        };
        let has_dp4a = p >= AnvilRuntimeProfile::H2.as_u8();
        let has_coop = p >= AnvilRuntimeProfile::H4.as_u8();
        let has_hw_rt = matches!(
            self.gi_quality_tier,
            AnvilGiLadderTier::H4H5HardwareRayQuery
        );
        let has_stokes = p >= AnvilRuntimeProfile::H3.as_u8();
        [
            ("ANVIL_HW_PROFILE", p as f64),
            (
                "FIDELITY_TIER",
                self.profile.default_fidelity_tier_u8() as f64,
            ),
            ("ASSURANCE_CLASS", 2.0),
            ("WORKGROUP_SIZE", self.workgroup_size_x as f64),
            ("WORKGROUP_SIZE_X", self.workgroup_size_x as f64),
            ("WORKGROUP_SIZE_Y", 1.0),
            ("SIMD_WIDTH", simd),
            ("SIMD_SUBGROUP_WIDTH", simd),
            ("USE_DP4A", bool_f64(has_dp4a)),
            ("USE_COOP_MATRIX", bool_f64(has_coop)),
            ("USE_HW_RT", bool_f64(has_hw_rt)),
            ("ENABLE_SPECTRAL_STOKES_EMF", bool_f64(has_stokes)),
            ("ENABLE_KULISCH_DETERMINISM", 0.0),
            ("SANCTUARY_VIS_ONLY_GATE", 1.0),
            ("MAX_VOLUMETRIC_STEPS", self.max_volumetric_steps as f64),
            ("RENDER_LENS_MODE", 0.0),
            ("COLOR_OUTPUT_ENCODING", 0.0),
            ("EMF_OUTPUT_SINK_MODE", 0.0),
        ]
    }

    /// 6 `H6MultiDisplay` / `OUT-07` override constants matching `anvil-gpu/src/specializer.rs:705-717`.
    pub const fn prism_multi_display_constants(self) -> [(&'static str, f64); 6] {
        let world_gi = self.profile.as_u8() >= AnvilRuntimeProfile::H2.as_u8();
        let disable_ssr =
            self.multi_display_seam_safe && matches!(self.ssr_mode, AnvilSsrMode::Off);
        [
            ("OUTPUT_ADAPTATION_MODE", self.output_adaptation_mode as f64),
            ("ENABLE_WORLD_SPACE_GI", bool_f64(world_gi)),
            ("RIG_LOCKED_EXPOSURE", bool_f64(self.rig_locked_exposure)),
            ("DISABLE_PER_TILE_SSR", bool_f64(disable_ssr)),
            (
                "DISABLE_PER_TILE_VIGNETTE",
                bool_f64(self.vignette_disabled),
            ),
            (
                "MULTI_FRUSTUM_OVERSCAN_ENABLED",
                bool_f64(self.multi_display_seam_safe),
            ),
        ]
    }

    /// Complete `18 + 6 = 24` Prism override constants consumable by `prism::back::PipelineConstants`.
    pub const fn prism_pipeline_constants(self) -> [(&'static str, f64); 24] {
        let (b, m) = (
            self.prism_base_constants(),
            self.prism_multi_display_constants(),
        );
        [
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9], b[10], b[11], b[12], b[13],
            b[14], b[15], b[16], b[17], m[0], m[1], m[2], m[3], m[4], m[5],
        ]
    }

    pub fn trace_summary(&self, software_rt_bvh_fallback_active: bool) -> AnvilTraceSummary {
        AnvilTraceSummary {
            anvil_profile: self.profile.label().to_string(),
            svt_min_allowed_mip: self.svt_min_allowed_mip,
            meshlet_error_threshold_px: self.meshlet_error_threshold_px,
            gi_quality_tier: self.gi_quality_tier.label().to_string(),
            output_adaptation_mode: self.output_adaptation_mode,
            seam_safe_multi_display: self.multi_display_seam_safe,
            software_rt_bvh_fallback_active,
        }
    }
}

pub fn verify_monotonic_tier_progression() -> Result<[EtalonTierKnobSet; 7], AnvilRuntimeError> {
    let matrix = [
        AnvilRuntimeProfile::H0.knobs(),
        AnvilRuntimeProfile::H1.knobs(),
        AnvilRuntimeProfile::H2.knobs(),
        AnvilRuntimeProfile::H3.knobs(),
        AnvilRuntimeProfile::H4.knobs(),
        AnvilRuntimeProfile::H5.knobs(),
        AnvilRuntimeProfile::H6MultiDisplay.knobs(),
    ];
    verify_tier_slice(&matrix)?;
    Ok(matrix)
}

pub fn verify_tier_slice(tiers: &[EtalonTierKnobSet]) -> Result<(), AnvilRuntimeError> {
    if tiers.len() != AnvilRuntimeProfile::ALL.len() {
        return Err(AnvilRuntimeError::IncompleteTierMatrix {
            expected: AnvilRuntimeProfile::ALL.len(),
            actual: tiers.len(),
        });
    }
    for (idx, cur) in tiers.iter().enumerate() {
        if !cur.meshlet_error_threshold_px.is_finite() || cur.meshlet_error_threshold_px <= 0.0 {
            return Err(AnvilRuntimeError::InvalidMeshletThreshold {
                profile: cur.profile,
                error_px: cur.meshlet_error_threshold_px,
            });
        }
        if cur.profile == AnvilRuntimeProfile::H6MultiDisplay
            && (!cur.multi_display_seam_safe
                || cur.ssr_mode != AnvilSsrMode::Off
                || !cur.vignette_disabled
                || !cur.rig_locked_exposure
                || cur.output_adaptation_mode != OUTPUT_MODE_OUT07_MULTI_FRUSTUM_DISPLAY)
        {
            return Err(AnvilRuntimeError::H6SeamSafetyViolation {
                detail: "H6 requires seam-safe GI, SSR off, vignette off, rig-locked EV, and OUT-07 (6u)",
            });
        }
        if idx == 0 {
            continue;
        }
        let prev = &tiers[idx - 1];
        if cur.profile.as_u8() <= prev.profile.as_u8() {
            return Err(AnvilRuntimeError::MonotonicRegression {
                prev: prev.profile,
                next: cur.profile,
                field: "profile_order",
            });
        }
        if cur.svt_max_virtual_dim < prev.svt_max_virtual_dim
            || cur.svt_pool_mib < prev.svt_pool_mib
            || cur.svt_atlas_slots() < prev.svt_atlas_slots()
            || cur.svt_min_allowed_mip > prev.svt_min_allowed_mip
        {
            return Err(AnvilRuntimeError::MonotonicRegression {
                prev: prev.profile,
                next: cur.profile,
                field: "svt_budget",
            });
        }
        if cur.meshlet_error_threshold_px > prev.meshlet_error_threshold_px {
            return Err(AnvilRuntimeError::MonotonicRegression {
                prev: prev.profile,
                next: cur.profile,
                field: "meshlet_error_px",
            });
        }
        if cur.gi_quality_tier < prev.gi_quality_tier {
            return Err(AnvilRuntimeError::MonotonicRegression {
                prev: prev.profile,
                next: cur.profile,
                field: "gi_quality_tier",
            });
        }
        if cur.shadow_cascade_count < prev.shadow_cascade_count
            || cur.shadow_map_res_px < prev.shadow_map_res_px
        {
            return Err(AnvilRuntimeError::MonotonicRegression {
                prev: prev.profile,
                next: cur.profile,
                field: "shadow_budget",
            });
        }
        if cur.workgroup_size_x < prev.workgroup_size_x
            || cur.max_volumetric_steps < prev.max_volumetric_steps
        {
            return Err(AnvilRuntimeError::MonotonicRegression {
                prev: prev.profile,
                next: cur.profile,
                field: "compute_steps",
            });
        }
    }
    Ok(())
}

/// Fail-closed audit enforcing `ETALON_STRICT_NO_FALLBACK=1` while explicitly recording
/// documented `EXPERIMENTAL_RAY_QUERY -> H4H5RtSurfelBvh` software-adapter execution.
pub fn validate_no_silent_downgrade(
    requested: &EtalonTierKnobSet,
    actual: &EtalonTierKnobSet,
    strict_no_fallback: bool,
    hardware_ray_query_supported: bool,
) -> Result<AnvilTraceSummary, AnvilRuntimeError> {
    let sw_rt_fallback = !hardware_ray_query_supported
        && requested.gi_quality_tier == AnvilGiLadderTier::H4H5HardwareRayQuery
        && actual.gi_quality_tier == AnvilGiLadderTier::H4H5RtSurfelBvh;
    if strict_no_fallback {
        if !actual.meshlet_error_threshold_px.is_finite()
            || actual.meshlet_error_threshold_px <= 0.0
            || actual.meshlet_error_threshold_px > requested.meshlet_error_threshold_px
        {
            return Err(AnvilRuntimeError::SilentPipelineDowngrade {
                profile: requested.profile,
                subsystem: "meshlet_lod",
            });
        }
        if actual.gi_quality_tier < requested.gi_quality_tier && !sw_rt_fallback {
            return Err(AnvilRuntimeError::SilentGiDowngrade {
                profile: requested.profile,
                requested: requested.gi_quality_tier,
                actual: actual.gi_quality_tier,
            });
        }
        if actual.svt_max_virtual_dim < requested.svt_max_virtual_dim
            || actual.svt_pool_mib < requested.svt_pool_mib
            || actual.svt_atlas_slots() < requested.svt_atlas_slots()
            || actual.svt_min_allowed_mip > requested.svt_min_allowed_mip
        {
            return Err(AnvilRuntimeError::SilentPipelineDowngrade {
                profile: requested.profile,
                subsystem: "svt_residency",
            });
        }
        if requested.froxel_fog_dims.is_some()
            && actual.froxel_fog_dims != requested.froxel_fog_dims
        {
            return Err(AnvilRuntimeError::SilentPipelineDowngrade {
                profile: requested.profile,
                subsystem: "froxel_fog",
            });
        }
        if actual.shadow_cascade_count < requested.shadow_cascade_count
            || actual.shadow_map_res_px < requested.shadow_map_res_px
        {
            return Err(AnvilRuntimeError::SilentPipelineDowngrade {
                profile: requested.profile,
                subsystem: "shadows_csm",
            });
        }
        if actual.ao_mode < requested.ao_mode {
            return Err(AnvilRuntimeError::SilentPipelineDowngrade {
                profile: requested.profile,
                subsystem: "ao",
            });
        }
        if !requested.multi_display_seam_safe && actual.ssr_mode < requested.ssr_mode {
            return Err(AnvilRuntimeError::SilentPipelineDowngrade {
                profile: requested.profile,
                subsystem: "ssr",
            });
        }
        if actual.output_adaptation_mode != requested.output_adaptation_mode {
            return Err(AnvilRuntimeError::OutputModeMismatch {
                profile: requested.profile,
                requested: requested.output_adaptation_mode,
                actual: actual.output_adaptation_mode,
            });
        }
        if requested.multi_display_seam_safe
            && (!actual.multi_display_seam_safe
                || actual.ssr_mode != AnvilSsrMode::Off
                || !actual.vignette_disabled
                || !actual.rig_locked_exposure)
        {
            return Err(AnvilRuntimeError::H6SeamSafetyViolation {
                detail: "seam-safe multi-display invariants cannot be relaxed",
            });
        }
    }
    Ok(actual.trace_summary(sw_rt_fallback))
}
