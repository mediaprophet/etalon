//! Anvil `H0-H6MultiDisplay` specializer runtime translation layer for Etalon (`WP-SOTA-17`).
//!
//! Copyright (c) 2026 Timothy Charles Holborn — CC BY-NC-ND 4.0.

#[cfg(test)]
mod tests;
mod validate;

pub use validate::{
    validate_no_silent_downgrade, verify_monotonic_tier_progression, verify_tier_slice,
};

use serde::{Deserialize, Serialize};
use thiserror::Error;

pub const OUTPUT_MODE_OUT01_REC2020_HDR: u32 = 0;
pub const OUTPUT_MODE_OUT06_WEBGL2_ATLAS: u32 = 5;
pub const OUTPUT_MODE_OUT07_MULTI_FRUSTUM_DISPLAY: u32 = 6;
pub const REFERENCE_SVT_MASTER_DIM_PX: u32 = 16_384;

#[repr(u8)]
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum AnvilRuntimeProfile {
    H0 = 0,
    H1 = 1,
    H2 = 2,
    #[default]
    H3 = 3,
    H4 = 4,
    H5 = 5,
    H6MultiDisplay = 6,
}

impl AnvilRuntimeProfile {
    pub const ALL: [Self; 7] = [
        Self::H0,
        Self::H1,
        Self::H2,
        Self::H3,
        Self::H4,
        Self::H5,
        Self::H6MultiDisplay,
    ];

    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    pub const fn from_u8(value: u8) -> Option<Self> {
        match value {
            0 => Some(Self::H0),
            1 => Some(Self::H1),
            2 => Some(Self::H2),
            3 => Some(Self::H3),
            4 => Some(Self::H4),
            5 => Some(Self::H5),
            6 => Some(Self::H6MultiDisplay),
            _ => None,
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::H0 => "H0_WasmWebGl2",
            Self::H1 => "H1_MobileWebGpu",
            Self::H2 => "H2_DesktopIgpu",
            Self::H3 => "H3_DesktopDgpu",
            Self::H4 => "H4_WorkstationCoop",
            Self::H5 => "H5_ExhibitionCinema",
            Self::H6MultiDisplay => "H6_MultiDisplay",
        }
    }

    pub const fn default_fidelity_tier_u8(self) -> u8 {
        match self {
            Self::H0 => 1,
            Self::H1 | Self::H2 => 2,
            Self::H3 => 3,
            Self::H4 => 4,
            Self::H5 | Self::H6MultiDisplay => 5,
        }
    }

    pub const fn knobs(self) -> EtalonTierKnobSet {
        EtalonTierKnobSet::for_profile(self)
    }
}

#[repr(u8)]
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum AnvilGiLadderTier {
    #[default]
    H0H1IblOnly = 0,
    H2H3DdgiSsr = 1,
    H4H5RtSurfelBvh = 2,
    H4H5HardwareRayQuery = 3,
}

impl AnvilGiLadderTier {
    pub const fn label(self) -> &'static str {
        match self {
            Self::H0H1IblOnly => "H0_H1_ibl_only",
            Self::H2H3DdgiSsr => "H2_H3_ddgi_ssr",
            Self::H4H5RtSurfelBvh => "H4_H5_rt_surfel_bvh",
            Self::H4H5HardwareRayQuery => "H4_H5_hardware_ray_query",
        }
    }
}

#[repr(u8)]
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum AnvilAoMode {
    #[default]
    Off = 0,
    HalfResSsao = 1,
    HalfResGtao = 2,
    FullResGtao = 3,
}

#[repr(u8)]
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum AnvilSsrMode {
    #[default]
    Off = 0,
    HalfRes = 1,
    FullRes = 2,
    RtReflections = 3,
    RtReflectionsPathTrace = 4,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct EtalonTierKnobSet {
    pub profile: AnvilRuntimeProfile,
    pub svt_max_virtual_dim: u32,
    pub svt_pool_mib: u32,
    pub svt_atlas_cols: u32,
    pub svt_atlas_rows: u32,
    pub svt_min_allowed_mip: u8,
    pub meshlet_error_threshold_px: f32,
    pub gi_quality_tier: AnvilGiLadderTier,
    pub shadow_cascade_count: u8,
    pub shadow_map_res_px: u32,
    pub ao_mode: AnvilAoMode,
    pub ssr_mode: AnvilSsrMode,
    pub froxel_fog_dims: Option<[u32; 3]>,
    pub msaa_4x_supported: bool,
    pub taa_enabled: bool,
    pub multi_display_seam_safe: bool,
    pub vignette_disabled: bool,
    pub rig_locked_exposure: bool,
    pub output_adaptation_mode: u32,
    pub workgroup_size_x: u16,
    pub max_volumetric_steps: u32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AnvilTraceSummary {
    pub anvil_profile: String,
    pub svt_min_allowed_mip: u8,
    pub meshlet_error_threshold_px: f32,
    pub gi_quality_tier: String,
    pub output_adaptation_mode: u32,
    pub seam_safe_multi_display: bool,
    pub software_rt_bvh_fallback_active: bool,
}

#[derive(Clone, Debug, PartialEq, Error)]
pub enum AnvilRuntimeError {
    #[error("incomplete tier matrix: expected {expected}, got {actual}")]
    IncompleteTierMatrix { expected: usize, actual: usize },
    #[error("tier regression from {prev:?} to {next:?} on `{field}`")]
    MonotonicRegression {
        prev: AnvilRuntimeProfile,
        next: AnvilRuntimeProfile,
        field: &'static str,
    },
    #[error("invalid meshlet error threshold {error_px} px on {profile:?}")]
    InvalidMeshletThreshold {
        profile: AnvilRuntimeProfile,
        error_px: f32,
    },
    #[error("H6MultiDisplay seam-safety invariant violated: {detail}")]
    H6SeamSafetyViolation { detail: &'static str },
    #[error("strict no-fallback violation on {profile:?}: silent GI downgrade {requested:?} -> {actual:?}")]
    SilentGiDowngrade {
        profile: AnvilRuntimeProfile,
        requested: AnvilGiLadderTier,
        actual: AnvilGiLadderTier,
    },
    #[error("strict no-fallback violation on {profile:?}: `{subsystem}` dropped or regressed")]
    SilentPipelineDowngrade {
        profile: AnvilRuntimeProfile,
        subsystem: &'static str,
    },
    #[error("strict no-fallback violation on {profile:?}: output mode {requested} -> {actual}")]
    OutputModeMismatch {
        profile: AnvilRuntimeProfile,
        requested: u32,
        actual: u32,
    },
}

pub(crate) const fn bool_f64(flag: bool) -> f64 {
    if flag {
        1.0
    } else {
        0.0
    }
}

#[allow(clippy::too_many_arguments)]
const fn build_knobs(
    profile: AnvilRuntimeProfile,
    svt_dim: u32,
    svt_mib: u32,
    atlas: u32,
    min_mip: u8,
    mesh_px: f32,
    gi: AnvilGiLadderTier,
    csm_n: u8,
    csm_res: u32,
    ao: AnvilAoMode,
    ssr: AnvilSsrMode,
    fog: Option<[u32; 3]>,
    msaa4x: bool,
    taa: bool,
    seam_safe: bool,
    out_mode: u32,
    wg: u16,
    vol_steps: u32,
) -> EtalonTierKnobSet {
    EtalonTierKnobSet {
        profile,
        svt_max_virtual_dim: svt_dim,
        svt_pool_mib: svt_mib,
        svt_atlas_cols: atlas,
        svt_atlas_rows: atlas,
        svt_min_allowed_mip: min_mip,
        meshlet_error_threshold_px: mesh_px,
        gi_quality_tier: gi,
        shadow_cascade_count: csm_n,
        shadow_map_res_px: csm_res,
        ao_mode: ao,
        ssr_mode: ssr,
        froxel_fog_dims: fog,
        msaa_4x_supported: msaa4x,
        taa_enabled: taa,
        multi_display_seam_safe: seam_safe,
        vignette_disabled: seam_safe,
        rig_locked_exposure: seam_safe,
        output_adaptation_mode: out_mode,
        workgroup_size_x: wg,
        max_volumetric_steps: vol_steps,
    }
}

impl EtalonTierKnobSet {
    pub const fn for_profile(profile: AnvilRuntimeProfile) -> Self {
        use AnvilAoMode as Ao;
        use AnvilGiLadderTier as Gi;
        use AnvilSsrMode as Ssr;
        match profile {
            AnvilRuntimeProfile::H0 => build_knobs(
                profile,
                512,
                16,
                4,
                5,
                4.0,
                Gi::H0H1IblOnly,
                2,
                1_024,
                Ao::Off,
                Ssr::Off,
                None,
                false,
                false,
                false,
                OUTPUT_MODE_OUT06_WEBGL2_ATLAS,
                64,
                24,
            ),
            AnvilRuntimeProfile::H1 => build_knobs(
                profile,
                1_024,
                32,
                6,
                4,
                4.0,
                Gi::H0H1IblOnly,
                3,
                1_024,
                Ao::HalfResSsao,
                Ssr::Off,
                None,
                false,
                false,
                false,
                OUTPUT_MODE_OUT01_REC2020_HDR,
                64,
                31,
            ),
            AnvilRuntimeProfile::H2 => build_knobs(
                profile,
                2_048,
                64,
                8,
                3,
                2.0,
                Gi::H2H3DdgiSsr,
                4,
                2_048,
                Ao::HalfResGtao,
                Ssr::HalfRes,
                Some([64, 36, 24]),
                false,
                true,
                false,
                OUTPUT_MODE_OUT01_REC2020_HDR,
                64,
                48,
            ),
            AnvilRuntimeProfile::H3 => build_knobs(
                profile,
                4_096,
                128,
                12,
                2,
                1.0,
                Gi::H2H3DdgiSsr,
                4,
                4_096,
                Ao::FullResGtao,
                Ssr::FullRes,
                Some([160, 90, 64]),
                true,
                true,
                false,
                OUTPUT_MODE_OUT01_REC2020_HDR,
                128,
                64,
            ),
            AnvilRuntimeProfile::H4 => build_knobs(
                profile,
                8_192,
                256,
                16,
                1,
                0.75,
                Gi::H4H5HardwareRayQuery,
                4,
                4_096,
                Ao::FullResGtao,
                Ssr::RtReflections,
                Some([160, 90, 64]),
                true,
                true,
                false,
                OUTPUT_MODE_OUT01_REC2020_HDR,
                256,
                96,
            ),
            AnvilRuntimeProfile::H5 => build_knobs(
                profile,
                16_384,
                512,
                20,
                0,
                0.5,
                Gi::H4H5HardwareRayQuery,
                4,
                4_096,
                Ao::FullResGtao,
                Ssr::RtReflectionsPathTrace,
                Some([160, 90, 64]),
                true,
                true,
                false,
                OUTPUT_MODE_OUT01_REC2020_HDR,
                256,
                128,
            ),
            AnvilRuntimeProfile::H6MultiDisplay => build_knobs(
                profile,
                16_384,
                512,
                20,
                0,
                0.5,
                Gi::H4H5HardwareRayQuery,
                4,
                4_096,
                Ao::FullResGtao,
                Ssr::Off,
                Some([160, 90, 64]),
                true,
                true,
                true,
                OUTPUT_MODE_OUT07_MULTI_FRUSTUM_DISPLAY,
                256,
                128,
            ),
        }
    }

    pub const fn svt_atlas_slots(self) -> u32 {
        self.svt_atlas_cols * self.svt_atlas_rows
    }

    pub const fn svt_min_allowed_mip_for_virtual_dim(self, virtual_dim_px: u32) -> u8 {
        if virtual_dim_px == 0
            || self.svt_max_virtual_dim == 0
            || virtual_dim_px <= self.svt_max_virtual_dim
        {
            return 0;
        }
        let mut mip = virtual_dim_px
            .ilog2()
            .saturating_sub(self.svt_max_virtual_dim.ilog2());
        if (virtual_dim_px >> mip) > self.svt_max_virtual_dim {
            mip += 1;
        }
        mip as u8
    }

    pub fn set_multi_display_seam_safe(&mut self, enabled: bool) {
        self.multi_display_seam_safe = enabled;
        if enabled {
            self.ssr_mode = AnvilSsrMode::Off;
            self.vignette_disabled = true;
            self.rig_locked_exposure = true;
            self.output_adaptation_mode = OUTPUT_MODE_OUT07_MULTI_FRUSTUM_DISPLAY;
        }
    }

    pub const fn resolve_for_adapter(self, hardware_ray_query_supported: bool) -> (Self, bool) {
        if matches!(
            self.gi_quality_tier,
            AnvilGiLadderTier::H4H5HardwareRayQuery
        ) && !hardware_ray_query_supported
        {
            let mut adjusted = self;
            adjusted.gi_quality_tier = AnvilGiLadderTier::H4H5RtSurfelBvh;
            return (adjusted, true);
        }
        (self, false)
    }
}
