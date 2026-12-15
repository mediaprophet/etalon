//! SOTA Three-Stage GPU Kernel Triad (`etalon::triads::stu_grade_qc`) covering 100% of
//! `STU-15..28` (SVGF/À-Trous Denoiser, 2.5D Relight & Deep EXR, Anamorphic Bokeh & Flare,
//! Dense Optical Flow & Shutter Motion Blur, ACES AP1 IDT + CDL + Tetrahedral 3D LUT,
//! Reinhard-Oklab Cross-Shot Harmonizer, Sensor Regrain, HDR10 ST.2084 PQ & SDR Trim,
//! Critically-Damped 9:16 Salience Reframe, Counterfactual A/B Wipe, CIEDE2000 & Waveform
//! / CIE 1931 xy Scopes, BT.1702 Harding Flash & NaN/Freeze Clamp, and 2D Haar DWT
//! Anchor92 Watermark Embed/Extract).
//!
//! Standard: `STD-ETALON-WESL-SOTA-2026-12-12`
//! Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.

#[cfg(feature = "prism-validate")]
use core::mem::{align_of, offset_of, size_of};
use std::collections::BTreeMap;

#[cfg(feature = "prism-validate")]
use anvil_gpu::AnvilPipelineOverrides;
use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};

#[cfg(feature = "prism-validate")]
use crate::layout_verifier::{
    verify_wgsl_struct_layout, LayoutMismatchError, VerifiedStructLayout,
};
use crate::wesl_domains::catalog::STRATUM_L0_CONTINUUM_FIELD;
use crate::wesl_domains::register_etalon_domain_modules;
use crate::wesl_linker::{LinkedWeslShader, WeslError, WeslModuleRegistry};
use crate::wesl_stdlib::abi_compat::CanonicalAbiStruct;
#[cfg(feature = "prism-validate")]
use crate::wesl_stdlib::anvil_bridge::{specialize_wesl_for_anvil, SpecializedAnvilOutputs};
#[cfg(feature = "prism-validate")]
use crate::wesl_stdlib::host_types::{Emf64WaveAtom, PrevisGuidePacket64};

/// Canonical WESL module path for [`WESL_TRIAD_STU_GRADE_QC_SRC`].
pub const WESL_TRIAD_STU_GRADE_QC_MODULE: &str = "etalon::triads::stu_grade_qc";

/// Raw WESL source for `etalon::triads::stu_grade_qc`.
pub const WESL_TRIAD_STU_GRADE_QC_SRC: &str = include_str!("stu_grade_qc.wesl");

/// First canonical catalog `opcode_u8` in `STU-15..28` (`STU-15 = 0xDA = 218`, `STU-28 = 0xE7 = 231`).
pub const STU_GRADE_QC_BASE_OPCODE_U8: u32 = 218;

/// Ordered list of all 14 Studio Color Grading, Editorial, Scope & Broadcast QC archetypes (`STU-15..28`).
pub const STU_GRADE_QC_ARCHETYPE_CODES: [&str; 14] = [
    "STU-15", "STU-16", "STU-17", "STU-18", "STU-19", "STU-20", "STU-21", "STU-22", "STU-23",
    "STU-24", "STU-25", "STU-26", "STU-27", "STU-28",
];

/// Stage 1 (`@compute @workgroup_size(64, 1, 1)`) entry point name.
pub const STU_GRADE_QC_COMPUTE_ENTRY: &str = "cs_stu_grade_qc_dispatch";

/// Stage 2 (3-vertex fullscreen triangle `@vertex`) entry point name.
pub const STU_GRADE_QC_VERTEX_ENTRY: &str = "vs_stu_grade_qc_fullscreen";

/// Stage 3 (`@fragment` unconditional `fwidth` analytical AA + IGN present) entry point name.
pub const STU_GRADE_QC_FRAGMENT_ENTRY: &str = "fs_stu_grade_qc_present";

/// Composite selector evaluating all 14 `STU-15..28` stages simultaneously across lanes/tiles.
pub const STU_GRADE_QC_ARCHETYPE_ALL_COMPOSITE: u32 = 14;

/// Enables Sanctuary / QC redaction gate (`dispatch_flags[3]` bit 0).
pub const STU_GRADE_QC_FLAG_SANCTUARY_REDACT: u32 = 1u32 << 0;

/// Routes per-packet archetype override from `(PrevisGuidePacket64.shot_index_and_flags >> 16) % 14` (`dispatch_flags[3]` bit 1).
pub const STU_GRADE_QC_FLAG_PER_PACKET_OPCODE: u32 = 1u32 << 1;

/// Enables 2D Haar DWT Anchor92 watermark embedding in color output (`dispatch_flags[3]` bit 2).
pub const STU_GRADE_QC_FLAG_DWT_WATERMARK_EMBED: u32 = 1u32 << 2;

/// Enforces BT.1702 Harding luminance step clamping unconditionally (`dispatch_flags[3]` bit 3).
pub const STU_GRADE_QC_FLAG_HARDING_CLAMP_FORCE: u32 = 1u32 << 3;

/// Canonical metadata record for each `STU-15..28` archetype synchronized with `archetype_table.rs` and `catalog.rs`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct StuGradeQcArchetypeSpec {
    pub local_index: u8,
    pub opcode_u8: u8,
    pub code: &'static str,
    pub canonical_spec_name: &'static str,
    pub domain_kernel_fn: &'static str,
    pub l0_l6_mask: u8,
    pub requires_sanctuary_gate: bool,
}

/// Canonical 14-entry `STU-15..28` metadata table.
pub const STU_GRADE_QC_ARCHETYPE_SPECS: [StuGradeQcArchetypeSpec; 14] = [
    StuGradeQcArchetypeSpec {
        local_index: 0,
        opcode_u8: 0xDA,
        code: "STU-15",
        canonical_spec_name: "etalon.studio.relight_25d_matte_card_projection",
        domain_kernel_fn: "stu15_deep_exr_segment_over",
        l0_l6_mask: STRATUM_L0_CONTINUUM_FIELD,
        requires_sanctuary_gate: false,
    },
    StuGradeQcArchetypeSpec {
        local_index: 1,
        opcode_u8: 0xDB,
        code: "STU-16",
        canonical_spec_name: "etalon.studio.zdepth_anamorphic_bokeh_defocus",
        domain_kernel_fn: "stu16_anamorphic_bokeh_coc_ellipse",
        l0_l6_mask: STRATUM_L0_CONTINUUM_FIELD,
        requires_sanctuary_gate: false,
    },
    StuGradeQcArchetypeSpec {
        local_index: 2,
        opcode_u8: 0xDC,
        code: "STU-17",
        canonical_spec_name: "etalon.studio.anamorphic_flare_halation_emulsion",
        domain_kernel_fn: "stu17_anamorphic_streak_halation",
        l0_l6_mask: STRATUM_L0_CONTINUUM_FIELD,
        requires_sanctuary_gate: false,
    },
    StuGradeQcArchetypeSpec {
        local_index: 3,
        opcode_u8: 0xDD,
        code: "STU-18",
        canonical_spec_name: "etalon.studio.vector_motion_blur_shutter_angle",
        domain_kernel_fn: "stu18_shutter_angle_motion_blur_step",
        l0_l6_mask: STRATUM_L0_CONTINUUM_FIELD,
        requires_sanctuary_gate: false,
    },
    StuGradeQcArchetypeSpec {
        local_index: 4,
        opcode_u8: 0xDE,
        code: "STU-19",
        canonical_spec_name: "etalon.studio.optical_flow_deflicker_speedramp",
        domain_kernel_fn: "stu19_optical_flow_temporal_deflicker",
        l0_l6_mask: STRATUM_L0_CONTINUUM_FIELD,
        requires_sanctuary_gate: false,
    },
    StuGradeQcArchetypeSpec {
        local_index: 5,
        opcode_u8: 0xDF,
        code: "STU-20",
        canonical_spec_name: "etalon.studio.aces_idt_cdl_tetrahedral_3dlut",
        domain_kernel_fn: "stu20_aces_cdl_slope_offset_power",
        l0_l6_mask: STRATUM_L0_CONTINUUM_FIELD,
        requires_sanctuary_gate: false,
    },
    StuGradeQcArchetypeSpec {
        local_index: 6,
        opcode_u8: 0xE0,
        code: "STU-21",
        canonical_spec_name: "etalon.studio.oklab_cross_shot_color_harmonizer",
        domain_kernel_fn: "stu21_oklab_shot_continuity_match",
        l0_l6_mask: STRATUM_L0_CONTINUUM_FIELD,
        requires_sanctuary_gate: false,
    },
    StuGradeQcArchetypeSpec {
        local_index: 7,
        opcode_u8: 0xE1,
        code: "STU-22",
        canonical_spec_name: "etalon.studio.sensor_degrain_covariance_regrain",
        domain_kernel_fn: "stu22_sensor_film_regrain",
        l0_l6_mask: STRATUM_L0_CONTINUUM_FIELD,
        requires_sanctuary_gate: false,
    },
    StuGradeQcArchetypeSpec {
        local_index: 8,
        opcode_u8: 0xE2,
        code: "STU-23",
        canonical_spec_name: "etalon.studio.hdr_pq_sdr_trim_tone_mapper",
        domain_kernel_fn: "stu23_hdr10_st2084_pq_encode",
        l0_l6_mask: STRATUM_L0_CONTINUUM_FIELD,
        requires_sanctuary_gate: false,
    },
    StuGradeQcArchetypeSpec {
        local_index: 9,
        opcode_u8: 0xE3,
        code: "STU-24",
        canonical_spec_name: "etalon.studio.salience_9x16_1x1_auto_reframe",
        domain_kernel_fn: "stu24_vertical_salience_crop_x",
        l0_l6_mask: STRATUM_L0_CONTINUUM_FIELD,
        requires_sanctuary_gate: false,
    },
    StuGradeQcArchetypeSpec {
        local_index: 10,
        opcode_u8: 0xE4,
        code: "STU-25",
        canonical_spec_name: "etalon.studio.editorial_transition_dissolve_wipe",
        domain_kernel_fn: "stu25_counterfactual_branch_ab_wipe",
        l0_l6_mask: STRATUM_L0_CONTINUUM_FIELD,
        requires_sanctuary_gate: false,
    },
    StuGradeQcArchetypeSpec {
        local_index: 11,
        opcode_u8: 0xE5,
        code: "STU-26",
        canonical_spec_name: "etalon.studio.video_waveform_vectorscope_cie_hud",
        domain_kernel_fn: "stu26_waveform_cie_xy_scope_coord",
        l0_l6_mask: STRATUM_L0_CONTINUUM_FIELD,
        requires_sanctuary_gate: false,
    },
    StuGradeQcArchetypeSpec {
        local_index: 12,
        opcode_u8: 0xE6,
        code: "STU-27",
        canonical_spec_name: "etalon.studio.qc_harding_flash_nan_freeze_scan",
        domain_kernel_fn: "stu27_harding_flash_violation_flag",
        l0_l6_mask: STRATUM_L0_CONTINUUM_FIELD,
        requires_sanctuary_gate: true,
    },
    StuGradeQcArchetypeSpec {
        local_index: 13,
        opcode_u8: 0xE7,
        code: "STU-28",
        canonical_spec_name: "etalon.studio.c2pa_invisible_dwt_frame_watermark",
        domain_kernel_fn: "stu28_c2pa_dwt_haar_watermark_embed",
        l0_l6_mask: STRATUM_L0_CONTINUUM_FIELD,
        requires_sanctuary_gate: false,
    },
];

/// 192-byte (`12 x vec4`) 16-byte-aligned Rust POD mirror of
/// `etalon::triads::stu_grade_qc::StuGradeQcTriadUniforms`.
///
/// Strictly composed of 16-byte `vec4` lanes (`[f32; 4]` / `[u32; 4]`) with zero unpadded `vec3`
/// alignment traps across WGSL, SPIR-V, and WebGL2 GLSL ES 3.00 UBOs.
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct StuGradeQcTriadUniforms {
    /// `[viewport_width_px, viewport_height_px, frame_index, dither_gain]`
    pub resolution_frame_dither: [f32; 4],
    /// `[time_s, exposure_ev, oklab_contrast, oklab_chroma]`
    pub time_exposure_grade: [f32; 4],
    /// `[svgf_temporal_alpha, svgf_phi_luma, anamorphic_squeeze, focus_dist_m]`
    pub svgf_bokeh_optics: [f32; 4],
    /// `[flare_threshold_nits, shutter_angle_deg, flow_tikhonov_reg, deflicker_ratio]`
    pub flare_shutter_flow: [f32; 4],
    /// `[cdl_slope_r, cdl_slope_g, cdl_slope_b, cdl_saturation]`
    pub cdl_slope_sat: [f32; 4],
    /// `[cdl_offset_bias, cdl_power_gamma, lut3d_blend, regrain_iso_gain]`
    pub cdl_offset_power_lut: [f32; 4],
    /// `[shot_mean_l, shot_mean_a, shot_mean_b, harmonizer_blend]`
    pub shot_mean_lab_blend: [f32; 4],
    /// `[bible_mean_l, bible_mean_a, bible_mean_b, bible_std_ratio]`
    pub bible_mean_lab_std_scale: [f32; 4],
    /// `[hdr_peak_nits, salience_goal_x, salience_spring_omega, wipe_split_x]`
    pub hdr_salience_wipe: [f32; 4],
    /// `[harding_fps, harding_max_hz, dwt_anchor92_strength, freeze_eps]`
    pub harding_qc_dwt_strength: [f32; 4],
    /// `[anchor92_payload_lo, anchor92_payload_hi, opposing_transitions_1s, qc_mode_flags]`
    pub anchor92_payload_and_flags: [u32; 4],
    /// `[archetype_selector_0_14, lens_mode_0_7, tonemap_epistemic_mask, dispatch_flags]`
    pub dispatch_flags: [u32; 4],
}

const _: () = assert!(core::mem::size_of::<StuGradeQcTriadUniforms>() == 192);
const _: () = assert!(core::mem::align_of::<StuGradeQcTriadUniforms>() == 16);

impl CanonicalAbiStruct for StuGradeQcTriadUniforms {
    const WGSL_NAME: &'static str = "StuGradeQcTriadUniforms";
    const EXPECTED_SIZE: usize = 192;
    const EXPECTED_ALIGN: usize = 16;
}

impl Default for StuGradeQcTriadUniforms {
    fn default() -> Self {
        Self::from_viewport(1920.0, 1080.0)
    }
}

impl StuGradeQcTriadUniforms {
    /// Constructs cinema color-grading & broadcast QC defaults for a viewport size in pixels.
    pub fn from_viewport(width_px: f32, height_px: f32) -> Self {
        let w = width_px.max(1.0);
        let h = height_px.max(1.0);
        Self {
            resolution_frame_dither: [w, h, 0.0, 0.85],
            time_exposure_grade: [0.0, 0.0, 1.04, 1.06],
            svgf_bokeh_optics: [0.20, 2.2, 1.85, 2.5],
            flare_shutter_flow: [0.85, 180.0, 0.025, 1.0],
            cdl_slope_sat: [1.02, 1.0, 0.98, 1.08],
            cdl_offset_power_lut: [0.002, 1.0, 0.65, 0.014],
            shot_mean_lab_blend: [0.54, 0.01, 0.02, 0.55],
            bible_mean_lab_std_scale: [0.56, 0.015, 0.03, 1.05],
            hdr_salience_wipe: [1000.0, 0.50, 8.5, 0.50],
            harding_qc_dwt_strength: [24.0, 2.5, 0.004, 1.0e-5],
            anchor92_payload_and_flags: [0xA92C_2FA1, 0x5E04_92BC, 0, 0],
            dispatch_flags: [
                STU_GRADE_QC_ARCHETYPE_ALL_COMPOSITE,
                0,
                0,
                STU_GRADE_QC_FLAG_DWT_WATERMARK_EMBED | STU_GRADE_QC_FLAG_HARDING_CLAMP_FORCE,
            ],
        }
    }

    /// Updates viewport width and height in pixels.
    pub fn set_viewport(&mut self, width_px: f32, height_px: f32) {
        self.resolution_frame_dither[0] = width_px.max(1.0);
        self.resolution_frame_dither[1] = height_px.max(1.0);
    }

    /// Selects a single archetype (`0..=13` for `STU-15..28`) or composite (`14`).
    pub fn with_archetype(mut self, selector: u32) -> Self {
        self.dispatch_flags[0] = selector.min(STU_GRADE_QC_ARCHETYPE_ALL_COMPOSITE);
        self
    }

    /// Selects a single archetype by canonical code (`"STU-15"` .. `"STU-28"`).
    pub fn from_archetype_code(code: &str, width_px: f32, height_px: f32) -> Option<Self> {
        let idx = STU_GRADE_QC_ARCHETYPE_CODES
            .iter()
            .position(|&c| c == code)?;
        Some(Self::from_viewport(width_px, height_px).with_archetype(idx as u32))
    }

    /// Selects the active grading / scope / QC diagnostic lens (`0..=7`).
    pub fn with_lens_mode(mut self, lens_mode: u32) -> Self {
        self.dispatch_flags[1] = lens_mode.min(7);
        self
    }

    /// Sets the 64-bit Anchor92 payload digest and Haar DWT embedding strength.
    pub fn with_anchor92_payload(mut self, payload_digest_64: u64, strength: f32) -> Self {
        self.anchor92_payload_and_flags[0] = (payload_digest_64 & 0xFFFF_FFFF) as u32;
        self.anchor92_payload_and_flags[1] = (payload_digest_64 >> 32) as u32;
        self.harding_qc_dwt_strength[2] = strength.clamp(0.0, 0.008);
        self.dispatch_flags[3] |= STU_GRADE_QC_FLAG_DWT_WATERMARK_EMBED;
        self
    }

    /// Configures ITU-R BT.1702 Harding flash rate guard and opposing transition counter.
    pub fn with_harding_guard(
        mut self,
        fps: f32,
        max_flash_hz: f32,
        opposing_transitions_1s: u32,
        enforce_clamp: bool,
    ) -> Self {
        self.harding_qc_dwt_strength[0] = fps.max(1.0);
        self.harding_qc_dwt_strength[1] = max_flash_hz.clamp(0.5, 2.95);
        self.anchor92_payload_and_flags[2] = opposing_transitions_1s;
        if enforce_clamp {
            self.dispatch_flags[3] |= STU_GRADE_QC_FLAG_HARDING_CLAMP_FORCE;
        } else {
            self.dispatch_flags[3] &= !STU_GRADE_QC_FLAG_HARDING_CLAMP_FORCE;
        }
        self
    }
}

/// 64-byte (`4 x vec4<f32>`) 16-byte-aligned Rust POD mirror of
/// `etalon::triads::stu_grade_qc::StuGradeQcReport64`.
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct StuGradeQcReport64 {
    /// `[denoised_r, denoised_g, denoised_b, svgf_temporal_variance]`
    pub denoised_rgb_var: [f32; 4],
    /// `[flow_vx_px, flow_vy_px, flow_confidence, salience_crop_x01]`
    pub flow_salience_state: [f32; 4],
    /// `[ciede2000_de, cie_x, cie_y, waveform_ire]`
    pub ciede_scope_metrics: [f32; 4],
    /// `[harding_clamped_y, harding_violations_f, nan_freeze_flags_f, anchor92_dwt_corr]`
    pub qc_harding_dwt: [f32; 4],
}

const _: () = assert!(core::mem::size_of::<StuGradeQcReport64>() == 64);
const _: () = assert!(core::mem::align_of::<StuGradeQcReport64>() == 16);

impl CanonicalAbiStruct for StuGradeQcReport64 {
    const WGSL_NAME: &'static str = "StuGradeQcReport64";
    const EXPECTED_SIZE: usize = 64;
    const EXPECTED_ALIGN: usize = 16;
}

/// Registers `etalon::triads::stu_grade_qc` inside an existing [`WeslModuleRegistry`].
pub fn register_stu_grade_qc_triad(registry: &mut WeslModuleRegistry) -> Result<(), WeslError> {
    registry.register_or_replace(WESL_TRIAD_STU_GRADE_QC_MODULE, WESL_TRIAD_STU_GRADE_QC_SRC)
}

/// Links `etalon::triads::stu_grade_qc` with `etalon::anvil::overrides`, `etalon::std::*`,
/// and `etalon::domain::studio`.
pub fn link_stu_grade_qc_triad(
    flags: &BTreeMap<String, bool>,
) -> Result<LinkedWeslShader, WeslError> {
    let mut registry = WeslModuleRegistry::new();
    register_etalon_domain_modules(&mut registry)?;
    register_stu_grade_qc_triad(&mut registry)?;
    registry.link(WESL_TRIAD_STU_GRADE_QC_MODULE, flags)
}

/// Verifies [`StuGradeQcTriadUniforms`] (192B), [`StuGradeQcReport64`] (64B),
/// [`Emf64WaveAtom`] (64B), and [`PrevisGuidePacket64`] (64B) Rust POD layouts
/// against the linked WGSL layout computed by Prism.
#[cfg(feature = "prism-validate")]
pub fn verify_stu_grade_qc_layouts() -> Result<Vec<VerifiedStructLayout>, LayoutMismatchError> {
    let linked = link_stu_grade_qc_triad(&BTreeMap::new())
        .map_err(|err| LayoutMismatchError::WgslParse(err.to_string()))?;
    let wgsl = &linked.wgsl;

    let mut verified = Vec::with_capacity(4);
    verified.push(verify_wgsl_struct_layout(
        wgsl,
        "StuGradeQcTriadUniforms",
        size_of::<StuGradeQcTriadUniforms>(),
        align_of::<StuGradeQcTriadUniforms>(),
        &[
            (
                "resolution_frame_dither",
                offset_of!(StuGradeQcTriadUniforms, resolution_frame_dither),
            ),
            (
                "time_exposure_grade",
                offset_of!(StuGradeQcTriadUniforms, time_exposure_grade),
            ),
            (
                "svgf_bokeh_optics",
                offset_of!(StuGradeQcTriadUniforms, svgf_bokeh_optics),
            ),
            (
                "flare_shutter_flow",
                offset_of!(StuGradeQcTriadUniforms, flare_shutter_flow),
            ),
            (
                "cdl_slope_sat",
                offset_of!(StuGradeQcTriadUniforms, cdl_slope_sat),
            ),
            (
                "cdl_offset_power_lut",
                offset_of!(StuGradeQcTriadUniforms, cdl_offset_power_lut),
            ),
            (
                "shot_mean_lab_blend",
                offset_of!(StuGradeQcTriadUniforms, shot_mean_lab_blend),
            ),
            (
                "bible_mean_lab_std_scale",
                offset_of!(StuGradeQcTriadUniforms, bible_mean_lab_std_scale),
            ),
            (
                "hdr_salience_wipe",
                offset_of!(StuGradeQcTriadUniforms, hdr_salience_wipe),
            ),
            (
                "harding_qc_dwt_strength",
                offset_of!(StuGradeQcTriadUniforms, harding_qc_dwt_strength),
            ),
            (
                "anchor92_payload_and_flags",
                offset_of!(StuGradeQcTriadUniforms, anchor92_payload_and_flags),
            ),
            (
                "dispatch_flags",
                offset_of!(StuGradeQcTriadUniforms, dispatch_flags),
            ),
        ],
    )?);

    verified.push(verify_wgsl_struct_layout(
        wgsl,
        "StuGradeQcReport64",
        size_of::<StuGradeQcReport64>(),
        align_of::<StuGradeQcReport64>(),
        &[
            (
                "denoised_rgb_var",
                offset_of!(StuGradeQcReport64, denoised_rgb_var),
            ),
            (
                "flow_salience_state",
                offset_of!(StuGradeQcReport64, flow_salience_state),
            ),
            (
                "ciede_scope_metrics",
                offset_of!(StuGradeQcReport64, ciede_scope_metrics),
            ),
            (
                "qc_harding_dwt",
                offset_of!(StuGradeQcReport64, qc_harding_dwt),
            ),
        ],
    )?);

    verified.push(verify_wgsl_struct_layout(
        wgsl,
        "Emf64WaveAtom",
        size_of::<Emf64WaveAtom>(),
        align_of::<Emf64WaveAtom>(),
        &[
            ("stokes_i", offset_of!(Emf64WaveAtom, stokes_i)),
            ("stokes_q", offset_of!(Emf64WaveAtom, stokes_q)),
            ("stokes_u", offset_of!(Emf64WaveAtom, stokes_u)),
            (
                "log_lambda_stokes_v",
                offset_of!(Emf64WaveAtom, log_lambda_stokes_v),
            ),
        ],
    )?);

    verified.push(verify_wgsl_struct_layout(
        wgsl,
        "PrevisGuidePacket64",
        size_of::<PrevisGuidePacket64>(),
        align_of::<PrevisGuidePacket64>(),
        &[
            (
                "flick_timestamp_lo_hi",
                offset_of!(PrevisGuidePacket64, flick_timestamp_lo_hi),
            ),
            (
                "shot_index_and_flags",
                offset_of!(PrevisGuidePacket64, shot_index_and_flags),
            ),
            (
                "cryptomatte_char_seed",
                offset_of!(PrevisGuidePacket64, cryptomatte_char_seed),
            ),
            (
                "focal_mm_tstop_shutter",
                offset_of!(PrevisGuidePacket64, focal_mm_tstop_shutter),
            ),
            (
                "line_of_action_axis",
                offset_of!(PrevisGuidePacket64, line_of_action_axis),
            ),
            (
                "prev_cam_enu_delta",
                offset_of!(PrevisGuidePacket64, prev_cam_enu_delta),
            ),
        ],
    )?);

    Ok(verified)
}

/// Links and specializes `etalon::triads::stu_grade_qc` for a target [`AnvilPipelineOverrides`] profile.
#[cfg(feature = "prism-validate")]
pub fn specialize_stu_grade_qc_for_anvil(
    overrides: &AnvilPipelineOverrides,
    flags: &BTreeMap<String, bool>,
) -> Result<SpecializedAnvilOutputs, WeslError> {
    let linked = link_stu_grade_qc_triad(flags)?;
    specialize_wesl_for_anvil(&linked.wgsl, overrides)
}

fn cpu_linear_srgb_to_cielab(rgb: [f32; 3]) -> [f32; 3] {
    let r = rgb[0].max(0.0);
    let g = rgb[1].max(0.0);
    let b = rgb[2].max(0.0);
    let x = 0.4124564 * r + 0.3575761 * g + 0.1804375 * b;
    let y = 0.2126729 * r + 0.7151522 * g + 0.0721750 * b;
    let z = 0.0193339 * r + 0.1191920 * g + 0.9503041 * b;
    let lab_f = |t: f32| -> f32 {
        if t > 0.008856 {
            t.cbrt()
        } else {
            7.787037 * t + 16.0 / 116.0
        }
    };
    let fx = lab_f(x / 0.95047);
    let fy = lab_f(y / 1.00000);
    let fz = lab_f(z / 1.08883);
    [116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)]
}

/// CPU reference oracle matching `stu_gqc_ciede2000_rgb` (`STU-26` Sharma-Wu-Dalal 2005 CIEDE2000).
pub fn evaluate_ciede2000_cpu(rgb_a: [f32; 3], rgb_b: [f32; 3]) -> f32 {
    let lab1 = cpu_linear_srgb_to_cielab(rgb_a);
    let lab2 = cpu_linear_srgb_to_cielab(rgb_b);
    let p25_7: f32 = 6103515625.0;

    let c1 = (lab1[1] * lab1[1] + lab1[2] * lab1[2]).sqrt();
    let c2 = (lab2[1] * lab2[1] + lab2[2] * lab2[2]).sqrt();
    let c_bar = 0.5 * (c1 + c2);
    let c2_p = c_bar * c_bar;
    let c7_p = c_bar * c2_p * (c2_p * c2_p);
    let g_fac = 0.5 * (1.0 - (c7_p / (c7_p + p25_7)).sqrt());

    let a1p = (1.0 + g_fac) * lab1[1];
    let a2p = (1.0 + g_fac) * lab2[1];
    let c1p = (a1p * a1p + lab1[2] * lab1[2]).sqrt();
    let c2p = (a2p * a2p + lab2[2] * lab2[2]).sqrt();

    let safe_atan2_deg = |y_v: f32, x_v: f32| -> f32 {
        let sx = if x_v.abs() < 1.0e-6 {
            if x_v >= 0.0 {
                1.0e-6
            } else {
                -1.0e-6
            }
        } else {
            x_v
        };
        let d = y_v.atan2(sx).to_degrees();
        if d < 0.0 {
            d + 360.0
        } else {
            d
        }
    };

    let h1p = if c1p > 1.0e-5 {
        safe_atan2_deg(lab1[2], a1p)
    } else {
        0.0
    };
    let h2p = if c2p > 1.0e-5 {
        safe_atan2_deg(lab2[2], a2p)
    } else {
        0.0
    };

    let d_lp = lab2[0] - lab1[0];
    let d_cp = c2p - c1p;
    let c_prod = c1p * c2p;
    let dh_diff = h2p - h1p;
    let dhp = if c_prod <= 1.0e-10 {
        0.0
    } else if dh_diff > 180.0 {
        dh_diff - 360.0
    } else if dh_diff < -180.0 {
        dh_diff + 360.0
    } else {
        dh_diff
    };
    let d_hp = 2.0 * c_prod.max(0.0).sqrt() * (0.5 * dhp).to_radians().sin();

    let lp_bar = 0.5 * (lab1[0] + lab2[0]);
    let cp_bar = 0.5 * (c1p + c2p);
    let h_sum = h1p + h2p;
    let hp_bar = if c_prod <= 1.0e-10 {
        h_sum
    } else if (h1p - h2p).abs() > 180.0 {
        if h_sum >= 360.0 {
            0.5 * (h_sum - 360.0)
        } else {
            0.5 * (h_sum + 360.0)
        }
    } else {
        0.5 * h_sum
    };

    let t_hue = 1.0 - 0.17 * (hp_bar - 30.0).to_radians().cos()
        + 0.24 * (2.0 * hp_bar).to_radians().cos()
        + 0.32 * (3.0 * hp_bar + 6.0).to_radians().cos()
        - 0.20 * (4.0 * hp_bar - 63.0).to_radians().cos();

    let dt_arg = (hp_bar - 275.0) * 0.04;
    let d_theta = 30.0 * (-(dt_arg * dt_arg)).exp();
    let cb2 = cp_bar * cp_bar;
    let cb7 = cp_bar * cb2 * (cb2 * cb2);
    let r_c = 2.0 * (cb7 / (cb7 + p25_7)).sqrt();

    let lm50 = lp_bar - 50.0;
    let lm50_sq = lm50 * lm50;
    let s_l = 1.0 + (0.015 * lm50_sq) / (20.0 + lm50_sq).sqrt();
    let s_c = 1.0 + 0.045 * cp_bar;
    let s_h = 1.0 + 0.015 * cp_bar * t_hue;
    let r_t = -(2.0 * d_theta).to_radians().sin() * r_c;

    let tl = d_lp / s_l;
    let tc = d_cp / s_c;
    let th = d_hp / s_h;
    (tl * tl + tc * tc + th * th + r_t * tc * th)
        .max(0.0)
        .sqrt()
}

/// CPU reference oracle mirroring the GPU 8x8 tile 2D Haar DWT Anchor92 embed & blind extract (`STU-28`).
pub fn evaluate_haar_dwt_anchor92_8x8_cpu(
    luma_tile: &[f32; 64],
    payload_u64: u64,
    strength: f32,
) -> (u16, f32) {
    let mut wm_tile = *luma_tile;
    let strength_q = strength.clamp(0.0, 0.008);

    for by in 0u32..4u32 {
        for bx in 0u32..4u32 {
            let block_id = by * 4 + bx;
            let corner = ((by * 2) * 8 + (bx * 2)) as usize;
            let row0_y = 0.5 * (luma_tile[corner] + luma_tile[corner + 1]);
            let row1_y = 0.5 * (luma_tile[corner + 8] + luma_tile[corner + 9]);
            let p_bit = ((payload_u64 >> block_id) & 1) == 1;
            let chip = if (block_id.wrapping_mul(0x9E37_79B9) & 4) != 0 {
                -1.0f32
            } else {
                1.0f32
            };
            let signed_bit_pm1 = if p_bit { 1.0f32 } else { -1.0f32 } * chip;
            let avg = 0.5 * (row0_y + row1_y);
            let detail = 0.5 * (row0_y - row1_y) + signed_bit_pm1 * strength_q;
            let wm_row0 = (avg + detail).max(0.0);
            let wm_row1 = (avg - detail).max(0.0);
            let d_top = wm_row0 - row0_y;
            let d_bot = wm_row1 - row1_y;

            wm_tile[corner] = (luma_tile[corner] + d_top).max(0.0);
            wm_tile[corner + 1] = (luma_tile[corner + 1] + d_top).max(0.0);
            wm_tile[corner + 8] = (luma_tile[corner + 8] + d_bot).max(0.0);
            wm_tile[corner + 9] = (luma_tile[corner + 9] + d_bot).max(0.0);
        }
    }

    let mut extracted_low16 = 0u16;
    let mut corr_sum = 0.0f32;
    for by in 0u32..4u32 {
        for bx in 0u32..4u32 {
            let block_id = by * 4 + bx;
            let corner = ((by * 2) * 8 + (bx * 2)) as usize;
            let ext_lh = (wm_tile[corner] + wm_tile[corner + 1])
                - (wm_tile[corner + 8] + wm_tile[corner + 9]);
            let chip = if (block_id.wrapping_mul(0x9E37_79B9) & 4) != 0 {
                -1.0f32
            } else {
                1.0f32
            };
            let demod = ext_lh * chip;
            if demod >= 0.0 {
                extracted_low16 |= 1u16 << block_id;
            }
            let p_bit = ((payload_u64 >> block_id) & 1) == 1;
            let signed_bit = if p_bit { 1.0f32 } else { -1.0f32 };
            corr_sum += demod * signed_bit;
        }
    }
    (extracted_low16, corr_sum / 16.0)
}

/// CPU reference oracle matching `stu_gqc_harding_clamp_rgb` (`STU-27` BT.1702 flash safety).
pub fn evaluate_harding_clamp_sequence_cpu(lumas: &[f32], fps: f32, max_hz: f32) -> (u32, u32) {
    let count_violations = |vals: &[f32]| -> u32 {
        let mut opposing = 0u32;
        let mut last_dir = 0i32;
        let mut violations = 0u32;
        for w in vals.windows(2) {
            let dy = w[1] - w[0];
            let darker = w[0].min(w[1]);
            if dy.abs() >= 0.10 && darker < 0.80 {
                let dir = if dy > 0.0 { 1 } else { -1 };
                if last_dir != 0 && dir != last_dir {
                    opposing += 1;
                } else if last_dir == 0 {
                    opposing = 1;
                }
                last_dir = dir;
                if opposing >= 6 {
                    violations += 1;
                }
            }
        }
        violations
    };

    if lumas.len() < 2 {
        return (0, 0);
    }

    let bt1702_y = |v: f32| -> f32 {
        let y_lin = v.max(0.0);
        if y_lin > 1.0e-7 {
            (y_lin / (1.0 + y_lin)).powf(1.0 / 2.2)
        } else {
            0.0
        }
    };

    let raw_rel: Vec<f32> = lumas.iter().copied().map(bt1702_y).collect();
    let raw_violations = count_violations(&raw_rel);

    let dt_sec = 1.0 / fps.max(1.0);
    let safe_hz = max_hz.clamp(0.5, 2.90);
    let max_dy = (0.095 * (dt_sec * safe_hz * 20.0).max(0.25)).clamp(0.015, 0.098);

    let mut clamped_rel = Vec::with_capacity(raw_rel.len());
    clamped_rel.push(raw_rel[0]);
    for &y_curr in raw_rel.iter().skip(1) {
        let y_prev = *clamped_rel.last().unwrap();
        let dy = y_curr - y_prev;
        if dy.abs() > max_dy && y_curr > 1.0e-5 {
            clamped_rel
                .push(y_curr.clamp((y_prev - max_dy).max(1.0e-4), (y_prev + max_dy).min(0.99)));
        } else {
            clamped_rel.push(y_curr);
        }
    }
    let post_violations = count_violations(&clamped_rel);
    (raw_violations, post_violations)
}

/// CPU reference oracle verifying SVGF À-Trous spatial variance reduction across 8x8 tile passes.
pub fn evaluate_svgf_atrous_tile_variance_reduction_cpu(
    noisy_tile: &[f32; 64],
    passes: u32,
) -> (f32, f32) {
    let tile_var = |buf: &[f32; 64]| -> f32 {
        let mean: f32 = buf.iter().sum::<f32>() / 64.0;
        buf.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / 64.0
    };
    let var_before = tile_var(noisy_tile);
    let mut cur = *noisy_tile;

    for pass_i in 0..passes {
        let step_px = 1i32 << pass_i.min(2);
        let mut next = cur;
        for ty in 0..8i32 {
            for tx in 0..8i32 {
                let mut acc = 0.0f32;
                let mut w_sum = 0.0f32;
                for dy in -1i32..=1 {
                    let wy = if dy == 0 { 0.5f32 } else { 0.25f32 };
                    let ny = (ty + dy * step_px).clamp(0, 7) as usize;
                    for dx in -1i32..=1 {
                        let wx = if dx == 0 { 0.5f32 } else { 0.25f32 };
                        let nx = (tx + dx * step_px).clamp(0, 7) as usize;
                        let w = wx * wy;
                        acc += cur[ny * 8 + nx] * w;
                        w_sum += w;
                    }
                }
                next[(ty as usize) * 8 + (tx as usize)] = acc / w_sum.max(1.0e-5);
            }
        }
        cur = next;
    }

    (var_before, tile_var(&cur))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wesl_domains::catalog::canonical_256_archetype_catalog;

    #[test]
    fn stu_grade_qc_catalog_codes_specs_and_pod_roundtrip() {
        assert_eq!(STU_GRADE_QC_ARCHETYPE_CODES.len(), 14);
        assert_eq!(STU_GRADE_QC_ARCHETYPE_CODES[0], "STU-15");
        assert_eq!(STU_GRADE_QC_ARCHETYPE_CODES[13], "STU-28");

        assert!(
            WESL_TRIAD_STU_GRADE_QC_SRC.contains("stu13_svgf_aov_edge_stopping_weight"),
            "stu_grade_qc.wesl must invoke SVGF edge-stopping weight `stu13_svgf_aov_edge_stopping_weight`"
        );

        let catalog = canonical_256_archetype_catalog();
        for (idx, spec) in STU_GRADE_QC_ARCHETYPE_SPECS.iter().enumerate() {
            assert_eq!(spec.local_index as usize, idx);
            assert_eq!(spec.code, STU_GRADE_QC_ARCHETYPE_CODES[idx]);
            let expected_code = format!("STU-{}", 15 + idx);
            assert_eq!(spec.code, expected_code);

            let cat_entry = &catalog[STU_GRADE_QC_BASE_OPCODE_U8 as usize + idx];
            assert_eq!(cat_entry.opcode_u8, spec.opcode_u8);
            assert_eq!(cat_entry.code, spec.code);
            assert_eq!(cat_entry.canonical_spec_name, spec.canonical_spec_name);
            assert_eq!(cat_entry.wesl_kernel_fn, spec.domain_kernel_fn);
            assert_eq!(cat_entry.l0_l6_mask, spec.l0_l6_mask);
            assert_eq!(
                cat_entry.requires_sanctuary_gate,
                spec.requires_sanctuary_gate
            );
            assert!(
                WESL_TRIAD_STU_GRADE_QC_SRC.contains(spec.domain_kernel_fn),
                "stu_grade_qc.wesl must invoke `{}` for `{}`",
                spec.domain_kernel_fn,
                spec.code
            );
        }

        assert_eq!(core::mem::size_of::<StuGradeQcTriadUniforms>(), 192);
        assert_eq!(core::mem::align_of::<StuGradeQcTriadUniforms>(), 16);
        assert_eq!(core::mem::size_of::<StuGradeQcReport64>(), 64);
        assert_eq!(core::mem::align_of::<StuGradeQcReport64>(), 16);

        let mut u = StuGradeQcTriadUniforms::from_archetype_code("STU-26", 1920.0, 1080.0)
            .expect("STU-26 must resolve")
            .with_lens_mode(4)
            .with_anchor92_payload(0xDEAD_BEEF_CAFE_92A1, 0.005)
            .with_harding_guard(24.0, 2.5, 4, true);
        u.set_viewport(3840.0, 2160.0);

        let bytes = u.as_abi_bytes();
        assert_eq!(bytes.len(), 192);
        assert_eq!(*bytemuck::from_bytes::<StuGradeQcTriadUniforms>(bytes), u);
        assert_eq!(u.resolution_frame_dither[0], 3840.0);
        assert_eq!(u.resolution_frame_dither[1], 2160.0);
        assert_eq!(u.dispatch_flags[0], 11);
        assert_eq!(u.dispatch_flags[1], 4);
        assert_eq!(u.anchor92_payload_and_flags[0], 0xCAFE_92A1);
        assert_eq!(u.anchor92_payload_and_flags[1], 0xDEAD_BEEF);

        let report = StuGradeQcReport64 {
            denoised_rgb_var: [0.42, 0.36, 0.28, 0.0004],
            flow_salience_state: [2.5, -1.2, 0.92, 0.51],
            ciede_scope_metrics: [1.85, 0.3127, 0.3290, 54.0],
            qc_harding_dwt: [0.48, 0.0, 0.0, 0.014],
        };
        let r_bytes = report.as_abi_bytes();
        assert_eq!(r_bytes.len(), 64);
        assert_eq!(*bytemuck::from_bytes::<StuGradeQcReport64>(r_bytes), report);
    }

    #[test]
    fn stu_grade_qc_cpu_oracles_ciede2000_haar_dwt_harding_and_svgf() {
        let a = [0.48f32, 0.34, 0.22];
        let b = [0.51f32, 0.35, 0.21];
        let c = [0.85f32, 0.14, 0.12];
        assert!(evaluate_ciede2000_cpu(a, a) < 1.0e-5);
        assert!((evaluate_ciede2000_cpu(a, b) - evaluate_ciede2000_cpu(b, a)).abs() < 1.0e-5);
        assert!(evaluate_ciede2000_cpu(a, b) < evaluate_ciede2000_cpu(a, c));
        assert!(evaluate_ciede2000_cpu([0.8, 0.1, 0.1], [0.1, 0.8, 0.1]) > 40.0);

        let mut tile = [0.0f32; 64];
        for y in 0..8usize {
            for x in 0..8usize {
                tile[y * 8 + x] = 0.35 + 0.04 * (x as f32) + 0.01 * ((x as f32) * 0.7).sin();
            }
        }
        let payload_u64 = 0xA92C_2FA1_5E04_92BCu64;
        let (ext_low16, corr_mean) = evaluate_haar_dwt_anchor92_8x8_cpu(&tile, payload_u64, 0.004);
        assert_eq!(ext_low16, (payload_u64 & 0xFFFF) as u16);
        assert!(corr_mean > 0.012);

        let mut strobe = [0.0f32; 24];
        for (i, v) in strobe.iter_mut().enumerate() {
            *v = if i % 2 == 0 { 0.03 } else { 0.92 };
        }
        let (raw_v, post_v) = evaluate_harding_clamp_sequence_cpu(&strobe, 24.0, 2.5);
        assert!(raw_v > 0, "12 Hz raw strobe must trigger Harding detector");
        assert_eq!(
            post_v, 0,
            "BT.1702 duty-of-care clamp must yield 0 violations"
        );

        let mut noisy = [0.0f32; 64];
        for y in 0..8usize {
            for x in 0..8usize {
                let sign = if ((x ^ y) & 1) != 0 { 1.0f32 } else { -1.0f32 };
                noisy[y * 8 + x] = 0.5 + 0.35 * sign;
            }
        }
        let (v0, v1) = evaluate_svgf_atrous_tile_variance_reduction_cpu(&noisy, 1);
        let (_, v3) = evaluate_svgf_atrous_tile_variance_reduction_cpu(&noisy, 3);
        let (_, v4) = evaluate_svgf_atrous_tile_variance_reduction_cpu(&noisy, 4);
        assert!(v1 < v0 * 0.25);
        assert!(v3 <= v1);
        assert!(v4 <= v3);
    }

    #[cfg(feature = "prism-validate")]
    #[test]
    fn stu_grade_qc_prism_struct_layouts_and_multi_backend_validate() {
        use crate::wesl_linker::{validate_linked_multi_backend, MultiBackendValidationConfig};

        let verified = verify_stu_grade_qc_layouts()
            .expect("stu_grade_qc WGSL structs must match Rust POD layouts");
        assert_eq!(verified.len(), 4);

        assert_eq!(verified[0].struct_name, "StuGradeQcTriadUniforms");
        assert_eq!(verified[0].size, 192);
        assert_eq!(verified[0].align, 16);
        assert_eq!(
            verified[0]
                .fields
                .iter()
                .map(|f| f.offset)
                .collect::<Vec<_>>(),
            vec![0, 16, 32, 48, 64, 80, 96, 112, 128, 144, 160, 176]
        );

        assert_eq!(verified[1].struct_name, "StuGradeQcReport64");
        assert_eq!(verified[1].size, 64);
        assert_eq!(verified[1].align, 16);
        assert_eq!(
            verified[1]
                .fields
                .iter()
                .map(|f| f.offset)
                .collect::<Vec<_>>(),
            vec![0, 16, 32, 48]
        );

        assert_eq!(verified[2].struct_name, "Emf64WaveAtom");
        assert_eq!(verified[2].size, 64);
        assert_eq!(verified[3].struct_name, "PrevisGuidePacket64");
        assert_eq!(verified[3].size, 64);

        let linked = link_stu_grade_qc_triad(&BTreeMap::new())
            .expect("etalon::triads::stu_grade_qc must link cleanly");
        assert!(!linked.wgsl.contains("import "));

        let report =
            validate_linked_multi_backend(&linked.wgsl, &MultiBackendValidationConfig::default())
                .expect("stu_grade_qc triad must validate across WGSL, SPIR-V, and GLSL ES 3.00");
        assert_eq!(
            report.entry_points,
            vec![
                STU_GRADE_QC_COMPUTE_ENTRY,
                STU_GRADE_QC_FRAGMENT_ENTRY,
                STU_GRADE_QC_VERTEX_ENTRY,
            ]
        );
        assert_eq!(report.binding_count, 5);
        assert_eq!(
            report.spirv_words.as_ref().and_then(|w| w.first().copied()),
            Some(0x0723_0203)
        );
        assert_eq!(report.glsl_es300_sources.len(), 2);
        for glsl in &report.glsl_es300_sources {
            assert!(glsl.source.starts_with("#version 300 es"));
        }
        assert!(
            report
                .glsl_es300_sources
                .iter()
                .any(|s| s.entry_point == STU_GRADE_QC_FRAGMENT_ENTRY
                    && s.source.contains("usampler2D")),
            "GLSL ES 3.00 fragment shader must lower readonly storage buffers to usampler2D"
        );
    }

    #[cfg(feature = "prism-validate")]
    #[test]
    fn stu_grade_qc_specializes_across_h0_h3_h5_with_webgl2_es300() {
        use crate::wesl_stdlib::anvil_bridge::ANVIL_OVERRIDE_NAMES;
        use anvil_gpu::{
            AnvilHwProfile, AnvilPipelineOverrides, AssuranceClass, ColabWorkerProfile,
            EmfSinkOverride, FidelityTier,
        };

        let flags = BTreeMap::new();
        let h0 = AnvilPipelineOverrides::for_mobile_webgl2_h0(
            false,
            EmfSinkOverride::Sink0TristimulusDisplayHdr,
        );
        let h3 = AnvilPipelineOverrides::for_colab_worker(
            ColabWorkerProfile::ProfileBHighRamQ42,
            AssuranceClass::A2Schema134Biophysical,
            EmfSinkOverride::Sink0TristimulusDisplayHdr,
        );
        let h5 = AnvilPipelineOverrides::for_colab_worker(
            ColabWorkerProfile::ProfileA2A100H100Master,
            AssuranceClass::A4EvidentiaryKulisch,
            EmfSinkOverride::Sink0TristimulusDisplayHdr,
        );

        assert_eq!(h0.anvil_hw_profile, AnvilHwProfile::H0WasmWebGl2);
        assert_eq!(h3.anvil_hw_profile, AnvilHwProfile::H3DesktopDgpu);
        assert_eq!(h5.anvil_hw_profile, AnvilHwProfile::H5ExhibitionCinema);
        assert_eq!(h5.fidelity_tier, FidelityTier::F5CinemaReference);

        let out_h0 = specialize_stu_grade_qc_for_anvil(&h0, &flags)
            .expect("H0 WebGL2 specialization must succeed");
        let out_h3 =
            specialize_stu_grade_qc_for_anvil(&h3, &flags).expect("H3 specialization must succeed");
        let out_h5 =
            specialize_stu_grade_qc_for_anvil(&h5, &flags).expect("H5 specialization must succeed");

        let expected_entries = vec![
            STU_GRADE_QC_COMPUTE_ENTRY.to_string(),
            STU_GRADE_QC_FRAGMENT_ENTRY.to_string(),
            STU_GRADE_QC_VERTEX_ENTRY.to_string(),
        ];
        let all = [&out_h0, &out_h3, &out_h5];
        for out in all {
            assert_eq!(out.spirv_words.first().copied(), Some(0x0723_0203));
            assert_eq!(out.entry_points, expected_entries);
            assert_eq!(out.pipeline_constants.len(), 18);
            assert_eq!(out.applied_override_keys.len(), 18);
            for name in ANVIL_OVERRIDE_NAMES {
                assert!(out.pipeline_constants.contains_key(name));
                assert!(out.applied_override_keys.iter().any(|k| k.as_str() == name));
            }
        }

        assert_eq!(out_h0.glsl_es300_sources.len(), 2);
        for glsl in &out_h0.glsl_es300_sources {
            assert!(glsl.source.starts_with("#version 300 es"));
            assert!(glsl.source.contains("precision highp float;"));
        }
        let fs_glsl = out_h0
            .glsl_es300_sources
            .iter()
            .find(|ep| ep.entry_point == STU_GRADE_QC_FRAGMENT_ENTRY)
            .expect("H0 GLSL ES 3.00 must contain fs_stu_grade_qc_present");
        assert!(
            fs_glsl.source.contains("usampler2D"),
            "fragment var<storage, read> buffers must lower to RGBA32UI usampler2D on WebGL2"
        );
        assert!(out_h3.glsl_es300_sources.is_empty());
        assert!(out_h5.glsl_es300_sources.is_empty());

        for i in 0..all.len() {
            for j in (i + 1)..all.len() {
                assert_ne!(
                    all[i].spirv_words, all[j].spirv_words,
                    "profiles {:?} and {:?} must specialize to distinct SPIR-V binaries",
                    all[i].hw_profile, all[j].hw_profile
                );
                assert_ne!(
                    all[i].specialized_digest, all[j].specialized_digest,
                    "profiles {:?} and {:?} must yield distinct BLAKE3 digests",
                    all[i].hw_profile, all[j].hw_profile
                );
            }
        }

        let out_h0_repeat =
            specialize_stu_grade_qc_for_anvil(&h0, &flags).expect("H0 repeat specialization");
        assert_eq!(out_h0, out_h0_repeat);
    }
}
