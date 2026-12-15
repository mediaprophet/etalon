//! SOTA Three-Stage GPU Kernel Triad for `STU-01..14`:
//! Studio Cinematography, SKL2 PGA/FACS, Lookdev Macbeth Wedge, KLOD2 NPR Ink Wash,
//! Trauma-Safe Origami Abstraction, Previs AOV6 MRT (`PrevisMrtAovOutput64` / `PrevisGuidePacket64`),
//! Cinemachine 180-Axis Audit, Spectral RayQuery + Analytic LTC Quad & IES/Gobo Volumetric Raymarch,
//! Physical Thin-Lens/Anamorphic Bokeh & Halation, 3DGS Tile Depth Sort, Cooperative `+1`-Padded
//! Workgroup SVGF Edge-Stopping Denoise, Deep EXR Holdout Merge, and IBK Chroma Despill.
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
use crate::wesl_domains::catalog::{
    STRATUM_L0_CONTINUUM_FIELD, STRATUM_L1_RIGID_ARTICULATED_KINETICS,
};
use crate::wesl_domains::register_etalon_domain_modules;
use crate::wesl_linker::{LinkedWeslShader, WeslError, WeslModuleRegistry};
use crate::wesl_stdlib::abi_compat::CanonicalAbiStruct;
#[cfg(feature = "prism-validate")]
use crate::wesl_stdlib::anvil_bridge::{specialize_wesl_for_anvil, SpecializedAnvilOutputs};
#[cfg(feature = "prism-validate")]
use crate::wesl_stdlib::host_types::{Emf64WaveAtom, M64ConstitutiveAtom, PrevisGuidePacket64};

/// Canonical WESL module path for [`WESL_TRIAD_STU_OPTICS_SRC`].
pub const WESL_TRIAD_STU_OPTICS_MODULE: &str = "etalon::triads::stu_optics";

/// Raw WESL source for `etalon::triads::stu_optics`.
pub const WESL_TRIAD_STU_OPTICS_SRC: &str = include_str!("stu_optics.wesl");

/// First canonical catalog `opcode_u8` in `STU-01..14` (`STU-01 = 0xCC = 204`, `STU-14 = 0xD9 = 217`).
pub const STU_OPTICS_BASE_OPCODE_U8: u32 = 204;

/// Ordered list of all 14 studio cinematography, physical optics, Previs AOV6, Deep EXR, and IBK archetypes (`STU-01..14`).
pub const STU_OPTICS_ARCHETYPE_CODES: [&str; 14] = [
    "STU-01", "STU-02", "STU-03", "STU-04", "STU-05", "STU-06", "STU-07", "STU-08", "STU-09",
    "STU-10", "STU-11", "STU-12", "STU-13", "STU-14",
];

/// Stage 1 (`@compute @workgroup_size(64, 1, 1)`) entry point name.
pub const STU_OPTICS_COMPUTE_ENTRY: &str = "cs_stu_optics_dispatch";

/// Stage 2 (3-vertex fullscreen triangle `@vertex`) entry point name.
pub const STU_OPTICS_VERTEX_ENTRY: &str = "vs_stu_optics_fullscreen";

/// Stage 3 (`@fragment` unconditional analytical AA + IGN present) entry point name.
pub const STU_OPTICS_FRAGMENT_ENTRY: &str = "fs_stu_optics_present";

/// Composite selector dispatching all 14 `STU-01..14` archetypes simultaneously.
pub const STU_OPTICS_ARCHETYPE_ALL_COMPOSITE: u32 = 14;

/// Enables composite multi-archetype triad synthesis across `STU-01..14` (`dispatch_sanctuary_flags[0]` bit 16).
pub const STU_OPTICS_FLAG_COMPOSITE_TRIAD: u32 = 1u32 << 16;

/// Routes per-atom archetype opcode from `(atom.epistemic_flags >> 16) & 0xF` (`dispatch_sanctuary_flags[2]` bit 4).
pub const STU_OPTICS_FLAG_PER_ATOM_OPCODE: u32 = 1u32 << 4;

/// Marks subject telemetry as restricted under natural-person Sanctuary protection (`dispatch_sanctuary_flags[3]` bit 0).
pub const STU_OPTICS_SANCTUARY_RESTRICTED_FLAG: u32 = 1u32 << 0;

/// Marks an explicit authorized local custodian grant (`dispatch_sanctuary_flags[3]` bit 1).
pub const STU_OPTICS_SANCTUARY_LOCAL_GRANT_FLAG: u32 = 1u32 << 1;

/// Canonical metadata record for each `STU-01..14` archetype synchronized with `archetype_table.rs` and `catalog.rs`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct StuOpticsArchetypeSpec {
    pub local_index: u8,
    pub opcode_u8: u8,
    pub code: &'static str,
    pub canonical_spec_name: &'static str,
    pub domain_kernel_fn: &'static str,
    pub l0_l6_mask: u8,
    pub requires_sanctuary_gate: bool,
}

/// Canonical 14-entry `STU-01..14` metadata table.
pub const STU_OPTICS_ARCHETYPE_SPECS: [StuOpticsArchetypeSpec; 14] = [
    StuOpticsArchetypeSpec {
        local_index: 0,
        opcode_u8: 0xCC,
        code: "STU-01",
        canonical_spec_name: "etalon.studio.skl2_rbf_posespace_mrp1_facs52",
        domain_kernel_fn: "stu01_skl2_pga_blend_and_facs_tension",
        l0_l6_mask: STRATUM_L1_RIGID_ARTICULATED_KINETICS,
        requires_sanctuary_gate: true,
    },
    StuOpticsArchetypeSpec {
        local_index: 1,
        opcode_u8: 0xCD,
        code: "STU-02",
        canonical_spec_name: "etalon.studio.turnaround_lookdev_macbeth_wedge",
        domain_kernel_fn: "stu02_turnaround_macbeth_neutral_patch",
        l0_l6_mask: STRATUM_L1_RIGID_ARTICULATED_KINETICS,
        requires_sanctuary_gate: true,
    },
    StuOpticsArchetypeSpec {
        local_index: 2,
        opcode_u8: 0xCE,
        code: "STU-03",
        canonical_spec_name: "etalon.studio.storyboard_klod2_npr_ink_wash",
        domain_kernel_fn: "stu03_storyboard_klod2_npr_ink_wash",
        l0_l6_mask: STRATUM_L1_RIGID_ARTICULATED_KINETICS,
        requires_sanctuary_gate: true,
    },
    StuOpticsArchetypeSpec {
        local_index: 3,
        opcode_u8: 0xCF,
        code: "STU-04",
        canonical_spec_name: "etalon.studio.abstraction_aura_origami_silhouette",
        domain_kernel_fn: "stu04_abstraction_aura_origami_silhouette",
        l0_l6_mask: STRATUM_L1_RIGID_ARTICULATED_KINETICS,
        requires_sanctuary_gate: true,
    },
    StuOpticsArchetypeSpec {
        local_index: 4,
        opcode_u8: 0xD0,
        code: "STU-05",
        canonical_spec_name: "etalon.studio.previs_aov_uber_gbuffer_export",
        domain_kernel_fn: "stu05_previs_sanctuary_gbuffer_depth_normal",
        l0_l6_mask: STRATUM_L0_CONTINUUM_FIELD,
        requires_sanctuary_gate: false,
    },
    StuOpticsArchetypeSpec {
        local_index: 5,
        opcode_u8: 0xD1,
        code: "STU-06",
        canonical_spec_name: "etalon.studio.previs_optical_flow_motion_vec",
        domain_kernel_fn: "stu06_pack_previs_guide_packet64",
        l0_l6_mask: STRATUM_L0_CONTINUUM_FIELD,
        requires_sanctuary_gate: false,
    },
    StuOpticsArchetypeSpec {
        local_index: 6,
        opcode_u8: 0xD2,
        code: "STU-07",
        canonical_spec_name: "etalon.studio.previs_cryptomatte_regional_id",
        domain_kernel_fn: "stu07_previs_cryptomatte_murmur_rank",
        l0_l6_mask: STRATUM_L0_CONTINUUM_FIELD,
        requires_sanctuary_gate: false,
    },
    StuOpticsArchetypeSpec {
        local_index: 7,
        opcode_u8: 0xD3,
        code: "STU-08",
        canonical_spec_name: "etalon.studio.previs_pose_skeleton_facs_landmark",
        domain_kernel_fn: "stu08_previs_pose_landmark_heatmap",
        l0_l6_mask: STRATUM_L0_CONTINUUM_FIELD,
        requires_sanctuary_gate: false,
    },
    StuOpticsArchetypeSpec {
        local_index: 8,
        opcode_u8: 0xD4,
        code: "STU-09",
        canonical_spec_name: "etalon.studio.cinemachine_180_axis_frustum_audit",
        domain_kernel_fn: "stu09_line_of_action_side_sign",
        l0_l6_mask: STRATUM_L1_RIGID_ARTICULATED_KINETICS,
        requires_sanctuary_gate: true,
    },
    StuOpticsArchetypeSpec {
        local_index: 9,
        opcode_u8: 0xD5,
        code: "STU-10",
        canonical_spec_name: "etalon.studio.vulkan_rayquery_spectral_pathtracer",
        domain_kernel_fn: "stu10_rayquery_hero_mis_throughput4",
        l0_l6_mask: STRATUM_L0_CONTINUUM_FIELD,
        requires_sanctuary_gate: false,
    },
    StuOpticsArchetypeSpec {
        local_index: 10,
        opcode_u8: 0xD6,
        code: "STU-11",
        canonical_spec_name: "etalon.studio.surf_3dgs_2dgs_radix_tile_splat",
        domain_kernel_fn: "stu11_surf_3dgs_tile_depth_key",
        l0_l6_mask: STRATUM_L0_CONTINUUM_FIELD,
        requires_sanctuary_gate: false,
    },
    StuOpticsArchetypeSpec {
        local_index: 11,
        opcode_u8: 0xD7,
        code: "STU-12",
        canonical_spec_name: "etalon.studio.aov_svgf_oidn_spatiotemporal_denoise",
        domain_kernel_fn: "stu12_gaussian_surfel_ewa_alpha",
        l0_l6_mask: STRATUM_L0_CONTINUUM_FIELD,
        requires_sanctuary_gate: false,
    },
    StuOpticsArchetypeSpec {
        local_index: 12,
        opcode_u8: 0xD8,
        code: "STU-13",
        canonical_spec_name: "etalon.studio.deep_exr_volumetric_holdout_merge",
        domain_kernel_fn: "stu13_svgf_aov_edge_stopping_weight",
        l0_l6_mask: STRATUM_L0_CONTINUUM_FIELD,
        requires_sanctuary_gate: false,
    },
    StuOpticsArchetypeSpec {
        local_index: 13,
        opcode_u8: 0xD9,
        code: "STU-14",
        canonical_spec_name: "etalon.studio.ibk_chroma_despill_lightwrap_key",
        domain_kernel_fn: "stu14_ibk_chroma_despill_lightwrap",
        l0_l6_mask: STRATUM_L0_CONTINUUM_FIELD,
        requires_sanctuary_gate: false,
    },
];

/// 160-byte (`10 x vec4`) 16-byte-aligned Rust POD mirror of
/// `etalon::triads::stu_optics::StuOpticsTriadUniforms`.
///
/// Strictly composed of 16-byte `vec4` lanes (`[f32; 4]` / `[u32; 4]`) with zero unpadded `vec3`
/// alignment traps across WGSL, SPIR-V, and WebGL2 GLSL ES 3.00 UBOs.
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct StuOpticsTriadUniforms {
    /// `[viewport_width_px, viewport_height_px, frame_index, dither_gain]`
    pub resolution_frame_dither: [f32; 4],
    /// `[time_s, exposure_ev, oklab_contrast, oklab_chroma]`
    pub time_exposure_grade: [f32; 4],
    /// `[focal_mm, t_stop, focus_dist_m, anamorphic_squeeze]`
    pub lens_optics_params: [f32; 4],
    /// `[shutter_angle_deg, halation_threshold_nits, bokeh_coc_gain, gobo_rotation_rad]`
    pub cinema_flare_shutter: [f32; 4],
    /// `[ltc_key_x, ltc_key_y, ltc_key_z, ltc_intensity_klx]`
    pub ltc_key_pos_intensity: [f32; 4],
    /// `[ltc_half_w_m, ltc_half_h_m, ltc_kelvin, ies_beam_angle_rad]`
    pub ltc_rect_ies_params: [f32; 4],
    /// `[gobo_spot_x, gobo_spot_y, gobo_spot_z, vol_fog_density]`
    pub gobo_spot_fog_params: [f32; 4],
    /// `[holdout_depth_m, deep_exr_opacity, ibk_lightwrap_gain, svgf_sigma_luma]`
    pub deep_ibk_svgf_params: [f32; 4],
    /// `[facs_tension01, trauma_abstraction01, ink_threshold, hg_anisotropy_g]`
    pub rig_npr_vol_params: [f32; 4],
    /// `[archetype_selector_flags, lens_mode_0_7, tonemap_epistemic_flags, sanctuary_and_stage_flags]`
    pub dispatch_sanctuary_flags: [u32; 4],
}

const _: () = assert!(core::mem::size_of::<StuOpticsTriadUniforms>() == 160);
const _: () = assert!(core::mem::align_of::<StuOpticsTriadUniforms>() == 16);

impl CanonicalAbiStruct for StuOpticsTriadUniforms {
    const WGSL_NAME: &'static str = "StuOpticsTriadUniforms";
    const EXPECTED_SIZE: usize = 160;
    const EXPECTED_ALIGN: usize = 16;
}

impl Default for StuOpticsTriadUniforms {
    fn default() -> Self {
        Self::from_viewport(1280.0, 720.0)
    }
}

impl StuOpticsTriadUniforms {
    /// Constructs physically calibrated cinematography, LTC/IES lighting, volumetric gobo,
    /// Previs AOV6, and Deep EXR defaults for a viewport in pixels.
    pub fn from_viewport(width_px: f32, height_px: f32) -> Self {
        let w = width_px.max(1.0);
        let h = height_px.max(1.0);
        Self {
            resolution_frame_dither: [w, h, 0.0, 0.85],
            time_exposure_grade: [0.0, 0.0, 1.04, 1.05],
            lens_optics_params: [50.0, 2.0, 2.75, 2.0],
            cinema_flare_shutter: [180.0, 1.15, 0.95, 0.28],
            ltc_key_pos_intensity: [-1.45, 1.35, 1.65, 2.8],
            ltc_rect_ies_params: [0.85, 0.65, 5600.0, 0.58],
            gobo_spot_fog_params: [1.55, 1.60, 1.40, 0.18],
            deep_ibk_svgf_params: [3.2, 0.88, 0.45, 0.24],
            rig_npr_vol_params: [0.38, 0.0, 0.42, 0.62],
            dispatch_sanctuary_flags: [
                STU_OPTICS_FLAG_COMPOSITE_TRIAD | STU_OPTICS_ARCHETYPE_ALL_COMPOSITE,
                0,
                0,
                0,
            ],
        }
    }

    /// Updates viewport width and height in pixels.
    pub fn set_viewport(&mut self, width_px: f32, height_px: f32) {
        self.resolution_frame_dither[0] = width_px.max(1.0);
        self.resolution_frame_dither[1] = height_px.max(1.0);
    }

    /// Selects a primary archetype index `0..=13` (`STU-01..=STU-14`) and optional composite synthesis.
    pub fn with_archetype(mut self, stu_index_0_to_13: u32, composite_mode: bool) -> Self {
        let clamped = stu_index_0_to_13.min(STU_OPTICS_ARCHETYPE_ALL_COMPOSITE);
        let composite_bit = if composite_mode {
            STU_OPTICS_FLAG_COMPOSITE_TRIAD
        } else {
            0
        };
        self.dispatch_sanctuary_flags[0] = clamped | composite_bit;
        self
    }

    /// Selects a single archetype by canonical code (`"STU-01"` .. `"STU-14"`).
    pub fn from_archetype_code(code: &str, width_px: f32, height_px: f32) -> Option<Self> {
        let idx = STU_OPTICS_ARCHETYPE_CODES.iter().position(|&c| c == code)?;
        Some(Self::from_viewport(width_px, height_px).with_archetype(idx as u32, false))
    }

    /// Selects the active Previs AOV6 / optical / Deep EXR diagnostic lens (`0..=7`).
    pub fn with_lens_mode(mut self, lens_mode: u32) -> Self {
        self.dispatch_sanctuary_flags[1] = lens_mode.min(7);
        self
    }

    /// Configures natural-person Sanctuary protection and explicit local custodian grant bits.
    pub fn with_sanctuary_gate(mut self, restricted: bool, local_grant: bool) -> Self {
        let mut flags = self.dispatch_sanctuary_flags[3]
            & !(STU_OPTICS_SANCTUARY_RESTRICTED_FLAG | STU_OPTICS_SANCTUARY_LOCAL_GRANT_FLAG);
        if restricted {
            flags |= STU_OPTICS_SANCTUARY_RESTRICTED_FLAG;
        }
        if local_grant {
            flags |= STU_OPTICS_SANCTUARY_LOCAL_GRANT_FLAG;
        }
        self.dispatch_sanctuary_flags[3] = flags;
        self
    }

    /// Configures physical cinema lens focal length, T-stop, focus distance, and anamorphic squeeze.
    pub fn with_anamorphic_optics(
        mut self,
        focal_mm: f32,
        t_stop: f32,
        focus_dist_m: f32,
        squeeze_ratio: f32,
    ) -> Self {
        self.lens_optics_params = [
            focal_mm.clamp(14.0, 200.0),
            t_stop.clamp(0.95, 22.0),
            focus_dist_m.clamp(0.5, 25.0),
            squeeze_ratio.clamp(1.0, 2.5),
        ];
        self
    }
}

/// 64-byte (`4 x vec4`) 16-byte-aligned Rust POD mirror of
/// `etalon::domain::studio::PrevisMrtAovOutput64`.
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct PrevisMrtAovOutput64 {
    /// `[linear_depth_m, oct_normal_x, oct_normal_y, valid_alpha]`
    pub depth_normal_oct: [f32; 4],
    /// `[flow_px_x, flow_px_y, skl2_joint_id_f32, facs_au_dominant]`
    pub flow_pose_id: [f32; 4],
    /// `[actor_cryptomatte_id, region_cryptomatte_id, skl2_joint_id, tag_magic]`
    pub cryptomatte_ids: [u32; 4],
    /// `[beauty_r, beauty_g, beauty_b, beauty_a]`
    pub beauty_proxy_rgba: [f32; 4],
}

const _: () = assert!(core::mem::size_of::<PrevisMrtAovOutput64>() == 64);
const _: () = assert!(core::mem::align_of::<PrevisMrtAovOutput64>() == 16);

impl CanonicalAbiStruct for PrevisMrtAovOutput64 {
    const WGSL_NAME: &'static str = "PrevisMrtAovOutput64";
    const EXPECTED_SIZE: usize = 64;
    const EXPECTED_ALIGN: usize = 16;
}

/// Registers `etalon::triads::stu_optics` inside an existing [`WeslModuleRegistry`].
pub fn register_stu_optics_triad(registry: &mut WeslModuleRegistry) -> Result<(), WeslError> {
    registry.register_or_replace(WESL_TRIAD_STU_OPTICS_MODULE, WESL_TRIAD_STU_OPTICS_SRC)
}

/// Links `etalon::triads::stu_optics` with `etalon::anvil::overrides`, `etalon::std::*`,
/// and `etalon::domain::studio`.
pub fn link_stu_optics_triad(
    flags: &BTreeMap<String, bool>,
) -> Result<LinkedWeslShader, WeslError> {
    let mut registry = WeslModuleRegistry::new();
    register_etalon_domain_modules(&mut registry)?;
    register_stu_optics_triad(&mut registry)?;
    registry.link(WESL_TRIAD_STU_OPTICS_MODULE, flags)
}

/// Verifies [`StuOpticsTriadUniforms`] (160B), [`PrevisGuidePacket64`] (64B),
/// [`PrevisMrtAovOutput64`] (64B), [`M64ConstitutiveAtom`] (64B), and [`Emf64WaveAtom`] (64B)
/// Rust POD layouts against Prism's WGSL `Layouter`.
#[cfg(feature = "prism-validate")]
pub fn verify_stu_optics_triad_layouts() -> Result<Vec<VerifiedStructLayout>, LayoutMismatchError> {
    let linked = link_stu_optics_triad(&BTreeMap::new())
        .map_err(|err| LayoutMismatchError::WgslParse(err.to_string()))?;
    let wgsl = &linked.wgsl;

    let mut verified = Vec::with_capacity(5);
    verified.push(verify_wgsl_struct_layout(
        wgsl,
        "StuOpticsTriadUniforms",
        size_of::<StuOpticsTriadUniforms>(),
        align_of::<StuOpticsTriadUniforms>(),
        &[
            (
                "resolution_frame_dither",
                offset_of!(StuOpticsTriadUniforms, resolution_frame_dither),
            ),
            (
                "time_exposure_grade",
                offset_of!(StuOpticsTriadUniforms, time_exposure_grade),
            ),
            (
                "lens_optics_params",
                offset_of!(StuOpticsTriadUniforms, lens_optics_params),
            ),
            (
                "cinema_flare_shutter",
                offset_of!(StuOpticsTriadUniforms, cinema_flare_shutter),
            ),
            (
                "ltc_key_pos_intensity",
                offset_of!(StuOpticsTriadUniforms, ltc_key_pos_intensity),
            ),
            (
                "ltc_rect_ies_params",
                offset_of!(StuOpticsTriadUniforms, ltc_rect_ies_params),
            ),
            (
                "gobo_spot_fog_params",
                offset_of!(StuOpticsTriadUniforms, gobo_spot_fog_params),
            ),
            (
                "deep_ibk_svgf_params",
                offset_of!(StuOpticsTriadUniforms, deep_ibk_svgf_params),
            ),
            (
                "rig_npr_vol_params",
                offset_of!(StuOpticsTriadUniforms, rig_npr_vol_params),
            ),
            (
                "dispatch_sanctuary_flags",
                offset_of!(StuOpticsTriadUniforms, dispatch_sanctuary_flags),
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

    verified.push(verify_wgsl_struct_layout(
        wgsl,
        "PrevisMrtAovOutput64",
        size_of::<PrevisMrtAovOutput64>(),
        align_of::<PrevisMrtAovOutput64>(),
        &[
            (
                "depth_normal_oct",
                offset_of!(PrevisMrtAovOutput64, depth_normal_oct),
            ),
            (
                "flow_pose_id",
                offset_of!(PrevisMrtAovOutput64, flow_pose_id),
            ),
            (
                "cryptomatte_ids",
                offset_of!(PrevisMrtAovOutput64, cryptomatte_ids),
            ),
            (
                "beauty_proxy_rgba",
                offset_of!(PrevisMrtAovOutput64, beauty_proxy_rgba),
            ),
        ],
    )?);

    verified.push(verify_wgsl_struct_layout(
        wgsl,
        "M64ConstitutiveAtom",
        size_of::<M64ConstitutiveAtom>(),
        align_of::<M64ConstitutiveAtom>(),
        &[
            (
                "density_kg_m3",
                offset_of!(M64ConstitutiveAtom, density_kg_m3),
            ),
            (
                "bulk_modulus_pa",
                offset_of!(M64ConstitutiveAtom, bulk_modulus_pa),
            ),
            (
                "shear_modulus_pa",
                offset_of!(M64ConstitutiveAtom, shear_modulus_pa),
            ),
            (
                "viscosity_pas",
                offset_of!(M64ConstitutiveAtom, viscosity_pas),
            ),
            (
                "fiber_axis_oct",
                offset_of!(M64ConstitutiveAtom, fiber_axis_oct),
            ),
            (
                "anisotropy_ratio",
                offset_of!(M64ConstitutiveAtom, anisotropy_ratio),
            ),
            (
                "moisture_porosity_packed",
                offset_of!(M64ConstitutiveAtom, moisture_porosity_packed),
            ),
            (
                "thermal_packed",
                offset_of!(M64ConstitutiveAtom, thermal_packed),
            ),
            (
                "electrochem_packed",
                offset_of!(M64ConstitutiveAtom, electrochem_packed),
            ),
            (
                "damage_fatigue_packed",
                offset_of!(M64ConstitutiveAtom, damage_fatigue_packed),
            ),
            (
                "optical_ior_packed",
                offset_of!(M64ConstitutiveAtom, optical_ior_packed),
            ),
            (
                "ontology_qhash_low",
                offset_of!(M64ConstitutiveAtom, ontology_qhash_low),
            ),
            (
                "ontology_qhash_high",
                offset_of!(M64ConstitutiveAtom, ontology_qhash_high),
            ),
            (
                "epistemic_flags",
                offset_of!(M64ConstitutiveAtom, epistemic_flags),
            ),
            (
                "temp_kelvin_ita_packed",
                offset_of!(M64ConstitutiveAtom, temp_kelvin_ita_packed),
            ),
            (
                "reserved_crc32c",
                offset_of!(M64ConstitutiveAtom, reserved_crc32c),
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

    Ok(verified)
}

/// Links and specializes `etalon::triads::stu_optics` for a target [`AnvilPipelineOverrides`] profile.
#[cfg(feature = "prism-validate")]
pub fn specialize_stu_optics_triad_for_anvil(
    overrides: &AnvilPipelineOverrides,
    flags: &BTreeMap<String, bool>,
) -> Result<SpecializedAnvilOutputs, WeslError> {
    let linked = link_stu_optics_triad(flags)?;
    specialize_wesl_for_anvil(&linked.wgsl, overrides)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wesl_domains::catalog::canonical_256_archetype_catalog;

    #[test]
    fn stu_optics_catalog_codes_specs_and_pod_roundtrip() {
        assert_eq!(STU_OPTICS_ARCHETYPE_CODES.len(), 14);
        assert_eq!(STU_OPTICS_ARCHETYPE_CODES[0], "STU-01");
        assert_eq!(STU_OPTICS_ARCHETYPE_CODES[13], "STU-14");

        let catalog = canonical_256_archetype_catalog();
        for (idx, spec) in STU_OPTICS_ARCHETYPE_SPECS.iter().enumerate() {
            assert_eq!(spec.local_index as usize, idx);
            assert_eq!(spec.code, STU_OPTICS_ARCHETYPE_CODES[idx]);
            let expected = format!("STU-{:02}", 1 + idx);
            assert_eq!(spec.code, expected);

            let cat_entry = &catalog[STU_OPTICS_BASE_OPCODE_U8 as usize + idx];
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
                WESL_TRIAD_STU_OPTICS_SRC.contains(spec.domain_kernel_fn),
                "stu_optics triad must invoke `{}` for `{}`",
                spec.domain_kernel_fn,
                spec.code
            );
        }

        assert_eq!(core::mem::size_of::<StuOpticsTriadUniforms>(), 160);
        assert_eq!(core::mem::align_of::<StuOpticsTriadUniforms>(), 16);
        assert_eq!(core::mem::size_of::<PrevisMrtAovOutput64>(), 64);
        assert_eq!(core::mem::align_of::<PrevisMrtAovOutput64>(), 16);

        let mut u = StuOpticsTriadUniforms::from_archetype_code("STU-10", 1920.0, 1080.0)
            .expect("STU-10 must resolve")
            .with_lens_mode(5)
            .with_sanctuary_gate(true, false)
            .with_anamorphic_optics(40.0, 2.0, 3.2, 2.0);
        u.set_viewport(2560.0, 1440.0);

        let bytes = u.as_abi_bytes();
        assert_eq!(bytes.len(), 160);
        let roundtrip: &StuOpticsTriadUniforms = bytemuck::from_bytes(bytes);
        assert_eq!(*roundtrip, u);
        assert_eq!(u.resolution_frame_dither[0], 2560.0);
        assert_eq!(u.resolution_frame_dither[1], 1440.0);
        assert_eq!(u.lens_optics_params, [40.0, 2.0, 3.2, 2.0]);
        assert_eq!(u.dispatch_sanctuary_flags[0], 9);
        assert_eq!(u.dispatch_sanctuary_flags[1], 5);
        assert_eq!(
            u.dispatch_sanctuary_flags[3] & STU_OPTICS_SANCTUARY_RESTRICTED_FLAG,
            STU_OPTICS_SANCTUARY_RESTRICTED_FLAG
        );

        let aov = PrevisMrtAovOutput64::default();
        assert_eq!(aov.as_abi_bytes().len(), 64);
    }

    #[cfg(feature = "prism-validate")]
    #[test]
    fn stu_optics_prism_struct_layouts_and_multi_backend_validate() {
        use crate::wesl_linker::{validate_linked_multi_backend, MultiBackendValidationConfig};

        let verified = verify_stu_optics_triad_layouts()
            .expect("stu_optics WGSL structs must match Rust POD layouts");
        assert_eq!(verified.len(), 5);

        assert_eq!(verified[0].struct_name, "StuOpticsTriadUniforms");
        assert_eq!(verified[0].size, 160);
        assert_eq!(verified[0].align, 16);
        assert_eq!(
            verified[0]
                .fields
                .iter()
                .map(|f| f.offset)
                .collect::<Vec<_>>(),
            vec![0, 16, 32, 48, 64, 80, 96, 112, 128, 144]
        );
        assert_eq!(verified[1].struct_name, "PrevisGuidePacket64");
        assert_eq!(verified[1].size, 64);
        assert_eq!(verified[2].struct_name, "PrevisMrtAovOutput64");
        assert_eq!(verified[2].size, 64);
        assert_eq!(verified[3].struct_name, "M64ConstitutiveAtom");
        assert_eq!(verified[3].size, 64);
        assert_eq!(verified[4].struct_name, "Emf64WaveAtom");
        assert_eq!(verified[4].size, 64);

        let linked = link_stu_optics_triad(&BTreeMap::new())
            .expect("etalon::triads::stu_optics must link cleanly");
        assert!(!linked.wgsl.contains("import "));
        let report =
            validate_linked_multi_backend(&linked.wgsl, &MultiBackendValidationConfig::default())
                .expect("stu_optics triad must validate across WGSL, SPIR-V, and GLSL ES 3.00");
        assert_eq!(
            report.entry_points,
            vec![
                STU_OPTICS_COMPUTE_ENTRY,
                STU_OPTICS_FRAGMENT_ENTRY,
                STU_OPTICS_VERTEX_ENTRY,
            ]
        );
        assert_eq!(report.binding_count, 6);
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
                .any(|s| s.entry_point == STU_OPTICS_FRAGMENT_ENTRY
                    && s.source.contains("usampler2D")),
            "GLSL ES 3.00 fragment shader must lower readonly storage buffers to usampler2D"
        );
    }

    #[cfg(feature = "prism-validate")]
    #[test]
    fn stu_optics_triad_specializes_h0_h3_h5_and_emits_webgl2_es300() {
        use crate::wesl_stdlib::anvil_bridge::ANVIL_OVERRIDE_NAMES;
        use anvil_gpu::{
            AnvilHwProfile, AssuranceClass, ColabWorkerProfile, EmfSinkOverride, FidelityTier,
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
            EmfSinkOverride::Sink2OfflineHyperspectralCube,
        );

        assert_eq!(h0.anvil_hw_profile, AnvilHwProfile::H0WasmWebGl2);
        assert_eq!(h3.anvil_hw_profile, AnvilHwProfile::H3DesktopDgpu);
        assert_eq!(h5.anvil_hw_profile, AnvilHwProfile::H5ExhibitionCinema);
        assert_eq!(h5.fidelity_tier, FidelityTier::F5CinemaReference);

        let out_h0 = specialize_stu_optics_triad_for_anvil(&h0, &flags)
            .expect("H0 WebGL2 stu_optics specialization must succeed");
        let out_h3 = specialize_stu_optics_triad_for_anvil(&h3, &flags)
            .expect("H3 dGPU stu_optics specialization must succeed");
        let out_h5 = specialize_stu_optics_triad_for_anvil(&h5, &flags)
            .expect("H5 Cinema stu_optics specialization must succeed");

        let expected_entries = vec![
            STU_OPTICS_COMPUTE_ENTRY.to_string(),
            STU_OPTICS_FRAGMENT_ENTRY.to_string(),
            STU_OPTICS_VERTEX_ENTRY.to_string(),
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

        // Only H0WasmWebGl2 emits WebGL2 GLSL ES 3.00 outputs (vertex + fragment, skipping compute).
        assert_eq!(out_h0.glsl_es300_sources.len(), 2);
        for glsl in &out_h0.glsl_es300_sources {
            assert!(glsl.source.starts_with("#version 300 es"));
            assert!(glsl.source.contains("precision highp float;"));
        }
        let fs_glsl = out_h0
            .glsl_es300_sources
            .iter()
            .find(|ep| ep.entry_point == STU_OPTICS_FRAGMENT_ENTRY)
            .expect("H0 GLSL ES 3.00 must contain fs_stu_optics_present");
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

        let out_h0_repeat = specialize_stu_optics_triad_for_anvil(&h0, &flags)
            .expect("H0 deterministic repeat specialization must succeed");
        assert_eq!(out_h0, out_h0_repeat);
    }
}
