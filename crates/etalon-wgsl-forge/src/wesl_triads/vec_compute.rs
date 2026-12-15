//! SOTA Three-Stage GPU Kernel Triad for `VEC-01..24`:
//! Full-GPU Compute Vector, Vello-Class Path Flattening, Prefix-Sum Tile Binning in `+1`-Padded
//! `65`-Slot Workgroup Shared Memory, Analytic Area Winding Rasterization, SDF CSG Booleans,
//! Oklab/Spectral Coons Gradients, 32-Script MSDF Median-of-3 Glyph Atlas, Story Data Charts,
//! 16-bit HDR Overlays, CMYK `TAC <= 300%` GCR Proofing, Zero-CSS Glass, Raymarched 3D Holo Icon,
//! and Epistemic Citation Aura Disclosure.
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
use crate::wesl_stdlib::host_types::{BifurcationContext16, Emf64WaveAtom};

/// Canonical WESL module path for [`WESL_TRIAD_VEC_COMPUTE_SRC`].
pub const WESL_TRIAD_VEC_COMPUTE_MODULE: &str = "etalon::triads::vec_compute";

/// Raw WESL source for `etalon::triads::vec_compute`.
pub const WESL_TRIAD_VEC_COMPUTE_SRC: &str = include_str!("vec_compute.wesl");

/// First canonical catalog `opcode_u8` in `VEC-01..24` (`VEC-01 = 0xE8 = 232`, `VEC-24 = 0xFF = 255`).
pub const VEC_COMPUTE_BASE_OPCODE_U8: u32 = 232;

/// Ordered list of all 24 GPU vector, typography, chart, proofing, and disclosure archetypes (`VEC-01..24`).
pub const VEC_COMPUTE_ARCHETYPE_CODES: [&str; 24] = [
    "VEC-01", "VEC-02", "VEC-03", "VEC-04", "VEC-05", "VEC-06", "VEC-07", "VEC-08", "VEC-09",
    "VEC-10", "VEC-11", "VEC-12", "VEC-13", "VEC-14", "VEC-15", "VEC-16", "VEC-17", "VEC-18",
    "VEC-19", "VEC-20", "VEC-21", "VEC-22", "VEC-23", "VEC-24",
];

/// Stage 1 (`@compute @workgroup_size(64, 1, 1)`) entry point name.
pub const VEC_COMPUTE_COMPUTE_ENTRY: &str = "cs_vec_compute_dispatch";

/// Stage 2 (3-vertex fullscreen triangle `@vertex`) entry point name.
pub const VEC_COMPUTE_VERTEX_ENTRY: &str = "vs_vec_compute_fullscreen";

/// Stage 3 (`@fragment` unconditional analytical AA + IGN present) entry point name.
pub const VEC_COMPUTE_FRAGMENT_ENTRY: &str = "fs_vec_compute_present";

/// Composite selector dispatching all 24 `VEC-01..24` archetypes simultaneously across lanes/tiles.
pub const VEC_COMPUTE_ARCHETYPE_ALL_COMPOSITE: u32 = 24;

/// Routes per-primitive archetype opcode from `(prim.path_tag_u32[3] >> 8) & 0x1F` (`dispatch_flags[2]` bit 4).
pub const VEC_COMPUTE_FLAG_PER_PRIMITIVE_OPCODE: u32 = 1u32 << 4;

/// Marks text/vector payload as inside a restricted natural-person Sanctuary context (`dispatch_flags[3]` bit 0).
pub const VEC_SANCTUARY_RESTRICTED_PAYLOAD: u32 = 1u32 << 0;

/// Marks an explicit authorized local custodian grant (`dispatch_flags[3]` bit 1).
pub const VEC_SANCTUARY_LOCAL_CUSTODIAN_GRANT: u32 = 1u32 << 1;

/// Canonical metadata record for each `VEC-01..24` archetype synchronized with `archetype_table.rs` and `catalog.rs`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct VecComputeArchetypeSpec {
    pub local_index: u8,
    pub opcode_u8: u8,
    pub code: &'static str,
    pub canonical_spec_name: &'static str,
    pub domain_kernel_fn: &'static str,
    pub l0_l6_mask: u8,
    pub requires_sanctuary_gate: bool,
}

/// Canonical 24-entry `VEC-01..24` metadata table.
pub const VEC_COMPUTE_ARCHETYPE_SPECS: [VecComputeArchetypeSpec; 24] = [
    VecComputeArchetypeSpec {
        local_index: 0,
        opcode_u8: 0xE8,
        code: "VEC-01",
        canonical_spec_name: "etalon.vec.pathtag_monoid_reduce_scan",
        domain_kernel_fn: "vec01_wang_cubic_segments",
        l0_l6_mask: STRATUM_L0_CONTINUUM_FIELD,
        requires_sanctuary_gate: false,
    },
    VecComputeArchetypeSpec {
        local_index: 1,
        opcode_u8: 0xE9,
        code: "VEC-02",
        canonical_spec_name: "etalon.vec.path_bbox_clear_and_clip_reduce",
        domain_kernel_fn: "vec02_bbox_clip_union",
        l0_l6_mask: STRATUM_L0_CONTINUUM_FIELD,
        requires_sanctuary_gate: false,
    },
    VecComputeArchetypeSpec {
        local_index: 2,
        opcode_u8: 0xEA,
        code: "VEC-03",
        canonical_spec_name: "etalon.vec.euler_spiral_cubic_flatten",
        domain_kernel_fn: "vec03_euler_cubic_eval",
        l0_l6_mask: STRATUM_L0_CONTINUUM_FIELD,
        requires_sanctuary_gate: false,
    },
    VecComputeArchetypeSpec {
        local_index: 3,
        opcode_u8: 0xEB,
        code: "VEC-04",
        canonical_spec_name: "etalon.vec.draw_monoid_binning_tile_alloc",
        domain_kernel_fn: "vec04_tile_bin_coord",
        l0_l6_mask: STRATUM_L0_CONTINUUM_FIELD,
        requires_sanctuary_gate: false,
    },
    VecComputeArchetypeSpec {
        local_index: 4,
        opcode_u8: 0xEC,
        code: "VEC-05",
        canonical_spec_name: "etalon.vec.path_count_backdrop_winding",
        domain_kernel_fn: "vec05_oklab_coons_patch_linear",
        l0_l6_mask: STRATUM_L0_CONTINUUM_FIELD,
        requires_sanctuary_gate: false,
    },
    VecComputeArchetypeSpec {
        local_index: 5,
        opcode_u8: 0xED,
        code: "VEC-06",
        canonical_spec_name: "etalon.vec.coarse_ptcl_command_compiler",
        domain_kernel_fn: "vec06_ptcl_winding_nonzero_alpha",
        l0_l6_mask: STRATUM_L0_CONTINUUM_FIELD,
        requires_sanctuary_gate: false,
    },
    VecComputeArchetypeSpec {
        local_index: 6,
        opcode_u8: 0xEE,
        code: "VEC-07",
        canonical_spec_name: "etalon.vec.fine_analytic_aa_hdr_composite",
        domain_kernel_fn: "vec07_hdr16f_vector_over_video",
        l0_l6_mask: STRATUM_L0_CONTINUUM_FIELD,
        requires_sanctuary_gate: false,
    },
    VecComputeArchetypeSpec {
        local_index: 7,
        opcode_u8: 0xEF,
        code: "VEC-08",
        canonical_spec_name: "etalon.vec.coons_tensor_patch_gradient_mesh",
        domain_kernel_fn: "vec08_coons_dithered_oklab_patch",
        l0_l6_mask: STRATUM_L0_CONTINUUM_FIELD,
        requires_sanctuary_gate: false,
    },
    VecComputeArchetypeSpec {
        local_index: 8,
        opcode_u8: 0xF0,
        code: "VEC-09",
        canonical_spec_name: "etalon.vec.universal_32script_glyph_slug_msdf",
        domain_kernel_fn: "vec09_slug_quadratic_band_winding",
        l0_l6_mask: STRATUM_L0_CONTINUUM_FIELD,
        requires_sanctuary_gate: false,
    },
    VecComputeArchetypeSpec {
        local_index: 9,
        opcode_u8: 0xF1,
        code: "VEC-10",
        canonical_spec_name: "etalon.vec.kinetic_typography_lower_third_rig",
        domain_kernel_fn: "vec10_msdf_glyph_coverage_aa",
        l0_l6_mask: STRATUM_L0_CONTINUUM_FIELD,
        requires_sanctuary_gate: false,
    },
    VecComputeArchetypeSpec {
        local_index: 10,
        opcode_u8: 0xF2,
        code: "VEC-11",
        canonical_spec_name: "etalon.vec.karaoke_ttml_imsc1_caption_overlay",
        domain_kernel_fn: "vec11_ttml_wcag_aaa_caption_pill",
        l0_l6_mask: STRATUM_L0_CONTINUUM_FIELD,
        requires_sanctuary_gate: false,
    },
    VecComputeArchetypeSpec {
        local_index: 11,
        opcode_u8: 0xF3,
        code: "VEC-12",
        canonical_spec_name: "etalon.vec.scientific_plot_confidence_ribbon",
        domain_kernel_fn: "vec12_scientific_confidence_ribbon",
        l0_l6_mask: STRATUM_L0_CONTINUUM_FIELD,
        requires_sanctuary_gate: false,
    },
    VecComputeArchetypeSpec {
        local_index: 12,
        opcode_u8: 0xF4,
        code: "VEC-13",
        canonical_spec_name: "etalon.vec.sankey_alluvial_network_flow_card",
        domain_kernel_fn: "vec13_sankey_conserved_flow_ribbon",
        l0_l6_mask: STRATUM_L0_CONTINUUM_FIELD,
        requires_sanctuary_gate: false,
    },
    VecComputeArchetypeSpec {
        local_index: 13,
        opcode_u8: 0xF5,
        code: "VEC-14",
        canonical_spec_name: "etalon.vec.thematic_choropleth_carto_isolines",
        domain_kernel_fn: "vec14_choropleth_isoline_bivariate",
        l0_l6_mask: STRATUM_L0_CONTINUUM_FIELD,
        requires_sanctuary_gate: false,
    },
    VecComputeArchetypeSpec {
        local_index: 14,
        opcode_u8: 0xF6,
        code: "VEC-15",
        canonical_spec_name: "etalon.vec.diegetic_world_anchored_3d_hud",
        domain_kernel_fn: "vec15_diegetic_3d_card_ray_plane",
        l0_l6_mask: STRATUM_L0_CONTINUUM_FIELD,
        requires_sanctuary_gate: false,
    },
    VecComputeArchetypeSpec {
        local_index: 15,
        opcode_u8: 0xF7,
        code: "VEC-16",
        canonical_spec_name: "etalon.vec.otio_grease_pencil_dailies_stroke",
        domain_kernel_fn: "vec16_scientific_axis_map",
        l0_l6_mask: STRATUM_L0_CONTINUUM_FIELD,
        requires_sanctuary_gate: false,
    },
    VecComputeArchetypeSpec {
        local_index: 16,
        opcode_u8: 0xF8,
        code: "VEC-17",
        canonical_spec_name: "etalon.vec.vector_brush_watercolor_impasto",
        domain_kernel_fn: "vec17_kubelka_munk_pigment_mix",
        l0_l6_mask: STRATUM_L0_CONTINUUM_FIELD,
        requires_sanctuary_gate: false,
    },
    VecComputeArchetypeSpec {
        local_index: 17,
        opcode_u8: 0xF9,
        code: "VEC-18",
        canonical_spec_name: "etalon.vec.rigged_2d_mesh_deform_spine_puppet",
        domain_kernel_fn: "vec18_rigged_2d_puppet_dual_bone",
        l0_l6_mask: STRATUM_L0_CONTINUUM_FIELD,
        requires_sanctuary_gate: false,
    },
    VecComputeArchetypeSpec {
        local_index: 18,
        opcode_u8: 0xFA,
        code: "VEC-19",
        canonical_spec_name: "etalon.vec.scrollytelling_parallax_camera_lerp",
        domain_kernel_fn: "vec19_scrollytelling_spring_progress",
        l0_l6_mask: STRATUM_L0_CONTINUUM_FIELD,
        requires_sanctuary_gate: false,
    },
    VecComputeArchetypeSpec {
        local_index: 19,
        opcode_u8: 0xFB,
        code: "VEC-20",
        canonical_spec_name: "etalon.vec.cmyk_spot_ink_overprint_softproof",
        domain_kernel_fn: "vec20_halftone_angled_am_screen",
        l0_l6_mask: STRATUM_L0_CONTINUUM_FIELD,
        requires_sanctuary_gate: false,
    },
    VecComputeArchetypeSpec {
        local_index: 20,
        opcode_u8: 0xFC,
        code: "VEC-21",
        canonical_spec_name: "etalon.vec.halftone_stochastic_fm_dither",
        domain_kernel_fn: "vec21_otio_drawover_capsule_aa",
        l0_l6_mask: STRATUM_L0_CONTINUUM_FIELD,
        requires_sanctuary_gate: false,
    },
    VecComputeArchetypeSpec {
        local_index: 21,
        opcode_u8: 0xFD,
        code: "VEC-22",
        canonical_spec_name: "etalon.vec.vibe_zero_css_glass_surface_chrome",
        domain_kernel_fn: "vec22_zero_css_squircle_glass_rim",
        l0_l6_mask: STRATUM_L0_CONTINUUM_FIELD,
        requires_sanctuary_gate: false,
    },
    VecComputeArchetypeSpec {
        local_index: 22,
        opcode_u8: 0xFE,
        code: "VEC-23",
        canonical_spec_name: "etalon.vec.holo_glyph_3d_icon_badge_raymarch",
        domain_kernel_fn: "vec23_holo_glyph_torus_icon_sdf",
        l0_l6_mask: STRATUM_L0_CONTINUUM_FIELD,
        requires_sanctuary_gate: false,
    },
    VecComputeArchetypeSpec {
        local_index: 23,
        opcode_u8: 0xFF,
        code: "VEC-24",
        canonical_spec_name: "etalon.vec.epistemic_citation_aura_disclosure",
        domain_kernel_fn: "vec24_provenance_disclosure_aura",
        l0_l6_mask: STRATUM_L0_CONTINUUM_FIELD,
        requires_sanctuary_gate: true,
    },
];

/// 160-byte (`10 x vec4`) 16-byte-aligned Rust POD mirror of
/// `etalon::triads::vec_compute::VecComputeTriadUniforms`.
///
/// Strictly composed of 16-byte `vec4` lanes (`[f32; 4]` / `[u32; 4]`) with zero unpadded `vec3`
/// alignment traps across WGSL, SPIR-V, and WebGL2 GLSL ES 3.00 UBOs.
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct VecComputeTriadUniforms {
    /// `[viewport_width_px, viewport_height_px, frame_index, dither_gain]`
    pub resolution_frame_dither: [f32; 4],
    /// `[time_s, exposure_ev, oklab_contrast, oklab_chroma]`
    pub time_exposure_grade: [f32; 4],
    /// `[pan_x, pan_y, zoom_scale, wang_tolerance_px]`
    pub canvas_pan_zoom_tol: [f32; 4],
    /// `[clip_min_x, clip_min_y, clip_max_x, clip_max_y]`
    pub clip_bounds_rect: [f32; 4],
    /// `[cubic_p0_x, cubic_p0_y, cubic_p1_x, cubic_p1_y]`
    pub bezier_ctrl_p0_p1: [f32; 4],
    /// `[cubic_p2_x, cubic_p2_y, cubic_p3_x, cubic_p3_y]`
    pub bezier_ctrl_p2_p3: [f32; 4],
    /// `[msdf_px_range, script_id_0_31, karaoke_progress01, cmyk_max_tac]`
    pub glyph_script_karaoke_tac: [f32; 4],
    /// `[gcr_strength01, halftone_lpi, stroke_width_px, glass_corner_r]`
    pub print_stroke_glass_params: [f32; 4],
    /// `[chart_domain_min, chart_domain_max, scroll_target01, icon_torus_ratio]`
    pub chart_scroll_icon_params: [f32; 4],
    /// `[archetype_selector_0_24, lens_mode_0_7, tonemap_epistemic_flags, dispatch_sanctuary_flags]`
    pub dispatch_flags: [u32; 4],
}

const _: () = assert!(core::mem::size_of::<VecComputeTriadUniforms>() == 160);
const _: () = assert!(core::mem::align_of::<VecComputeTriadUniforms>() == 16);

impl CanonicalAbiStruct for VecComputeTriadUniforms {
    const WGSL_NAME: &'static str = "VecComputeTriadUniforms";
    const EXPECTED_SIZE: usize = 160;
    const EXPECTED_ALIGN: usize = 16;
}

impl Default for VecComputeTriadUniforms {
    fn default() -> Self {
        Self::from_viewport(1280.0, 720.0)
    }
}

impl VecComputeTriadUniforms {
    /// Constructs calibrated Vello-class vector, MSDF typography, chart, and CMYK `TAC <= 300%` GCR defaults.
    pub fn from_viewport(width_px: f32, height_px: f32) -> Self {
        let w = width_px.max(1.0);
        let h = height_px.max(1.0);
        Self {
            resolution_frame_dither: [w, h, 0.0, 0.85],
            time_exposure_grade: [0.0, 0.0, 1.04, 1.06],
            canvas_pan_zoom_tol: [0.0, 0.0, 1.0, 0.25],
            clip_bounds_rect: [0.02, 0.02, 0.98, 0.98],
            bezier_ctrl_p0_p1: [0.16, 0.28, 0.36, 0.78],
            bezier_ctrl_p2_p3: [0.64, 0.18, 0.84, 0.72],
            glyph_script_karaoke_tac: [6.0, 0.0, 0.45, 3.00],
            print_stroke_glass_params: [0.75, 150.0, 3.5, 0.045],
            chart_scroll_icon_params: [1.0, 1000.0, 0.62, 1.0],
            dispatch_flags: [VEC_COMPUTE_ARCHETYPE_ALL_COMPOSITE, 0, 0, 0],
        }
    }

    /// Updates viewport width and height in pixels.
    pub fn set_viewport(&mut self, width_px: f32, height_px: f32) {
        self.resolution_frame_dither[0] = width_px.max(1.0);
        self.resolution_frame_dither[1] = height_px.max(1.0);
    }

    /// Selects a single archetype (`0..=23` for `VEC-01..24`) or composite (`24`).
    pub fn with_archetype(mut self, selector: u32) -> Self {
        self.dispatch_flags[0] = selector.min(VEC_COMPUTE_ARCHETYPE_ALL_COMPOSITE);
        self
    }

    /// Selects a single archetype by canonical code (`"VEC-01"` .. `"VEC-24"`).
    pub fn from_archetype_code(code: &str, width_px: f32, height_px: f32) -> Option<Self> {
        let idx = VEC_COMPUTE_ARCHETYPE_CODES
            .iter()
            .position(|&c| c == code)?;
        Some(Self::from_viewport(width_px, height_px).with_archetype(idx as u32))
    }

    /// Selects the active presentation / proofing / disclosure lens (`0..=7`).
    pub fn with_lens_mode(mut self, lens_mode: u32) -> Self {
        self.dispatch_flags[1] = lens_mode.min(7);
        self
    }

    /// Configures 32-script MSDF glyph class (`0..=31`), pixel range, and CMYK GCR `TAC <= 300%` limit.
    pub fn with_msdf_and_cmyk_proofing(
        mut self,
        script_id_0_31: u32,
        msdf_px_range: f32,
        gcr_strength01: f32,
        max_tac: f32,
    ) -> Self {
        self.glyph_script_karaoke_tac[0] = msdf_px_range.clamp(1.0, 24.0);
        self.glyph_script_karaoke_tac[1] = (script_id_0_31.min(31)) as f32;
        self.glyph_script_karaoke_tac[3] = max_tac.clamp(2.40, 3.00);
        self.print_stroke_glass_params[0] = gcr_strength01.clamp(0.0, 1.0);
        self
    }

    /// Configures Sanctuary / provenance gate bits in `dispatch_flags[3]`.
    pub fn with_sanctuary_flags(mut self, sanctuary_flags: u32) -> Self {
        self.dispatch_flags[3] = sanctuary_flags;
        self
    }
}

/// 64-byte (`4 x vec4`) 16-byte-aligned Rust POD mirror of
/// `etalon::triads::vec_compute::VecPathPrimitive64`.
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct VecPathPrimitive64 {
    /// `[p0_x, p0_y, p1_x, p1_y]`
    pub anchor_ctrl_a: [f32; 4],
    /// `[p2_x, p2_y, p3_x, p3_y]`
    pub ctrl_b_anchor_b: [f32; 4],
    /// `[fill_r_lin, fill_g_lin, fill_b_lin, stroke_px_or_alpha]`
    pub color_stroke_rgba: [f32; 4],
    /// `[path_id_tag, script_or_chart_mode, epistemic_flags, blend_csg_flags]`
    pub path_tag_u32: [u32; 4],
}

const _: () = assert!(core::mem::size_of::<VecPathPrimitive64>() == 64);
const _: () = assert!(core::mem::align_of::<VecPathPrimitive64>() == 16);

impl CanonicalAbiStruct for VecPathPrimitive64 {
    const WGSL_NAME: &'static str = "VecPathPrimitive64";
    const EXPECTED_SIZE: usize = 64;
    const EXPECTED_ALIGN: usize = 16;
}

/// 64-byte (`4 x vec4`) 16-byte-aligned Rust POD mirror of
/// `etalon::triads::vec_compute::VecTileCommandRecord64`.
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct VecTileCommandRecord64 {
    /// `[bbox_min_x, bbox_min_y, bbox_max_x, bbox_max_y]`
    pub clipped_bbox_rect: [f32; 4],
    /// `[analytic_coverage, signed_winding, cmyk_tac_sum, sdf_csg_dist]`
    pub raster_coverage_tac: [f32; 4],
    /// `[cmyk_c, cmyk_m, cmyk_y, cmyk_k]`
    pub cmyk_gcr_plates: [f32; 4],
    /// `[tile_bin_coord, prefix_sum_offset, wang_segment_count, ptcl_cmd_word]`
    pub bin_prefix_ptcl_u32: [u32; 4],
}

const _: () = assert!(core::mem::size_of::<VecTileCommandRecord64>() == 64);
const _: () = assert!(core::mem::align_of::<VecTileCommandRecord64>() == 16);

impl CanonicalAbiStruct for VecTileCommandRecord64 {
    const WGSL_NAME: &'static str = "VecTileCommandRecord64";
    const EXPECTED_SIZE: usize = 64;
    const EXPECTED_ALIGN: usize = 16;
}

/// Registers `etalon::triads::vec_compute` inside an existing [`WeslModuleRegistry`].
pub fn register_vec_compute_triad(registry: &mut WeslModuleRegistry) -> Result<(), WeslError> {
    registry.register_or_replace(WESL_TRIAD_VEC_COMPUTE_MODULE, WESL_TRIAD_VEC_COMPUTE_SRC)
}

/// Links `etalon::triads::vec_compute` with `etalon::anvil::overrides`, `etalon::std::*`,
/// and `etalon::domain::vector`.
pub fn link_vec_compute_triad(
    flags: &BTreeMap<String, bool>,
) -> Result<LinkedWeslShader, WeslError> {
    let mut registry = WeslModuleRegistry::new();
    register_etalon_domain_modules(&mut registry)?;
    register_vec_compute_triad(&mut registry)?;
    registry.link(WESL_TRIAD_VEC_COMPUTE_MODULE, flags)
}

/// Verifies [`VecComputeTriadUniforms`] (160B), [`VecPathPrimitive64`] (64B),
/// [`VecTileCommandRecord64`] (64B), [`Emf64WaveAtom`] (64B), and [`BifurcationContext16`] (16B)
/// Rust POD layouts against Prism's WGSL `Layouter`.
#[cfg(feature = "prism-validate")]
pub fn verify_vec_compute_layouts() -> Result<Vec<VerifiedStructLayout>, LayoutMismatchError> {
    let linked = link_vec_compute_triad(&BTreeMap::new())
        .map_err(|err| LayoutMismatchError::WgslParse(err.to_string()))?;
    let wgsl = &linked.wgsl;

    let mut verified = Vec::with_capacity(5);
    verified.push(verify_wgsl_struct_layout(
        wgsl,
        "VecComputeTriadUniforms",
        size_of::<VecComputeTriadUniforms>(),
        align_of::<VecComputeTriadUniforms>(),
        &[
            (
                "resolution_frame_dither",
                offset_of!(VecComputeTriadUniforms, resolution_frame_dither),
            ),
            (
                "time_exposure_grade",
                offset_of!(VecComputeTriadUniforms, time_exposure_grade),
            ),
            (
                "canvas_pan_zoom_tol",
                offset_of!(VecComputeTriadUniforms, canvas_pan_zoom_tol),
            ),
            (
                "clip_bounds_rect",
                offset_of!(VecComputeTriadUniforms, clip_bounds_rect),
            ),
            (
                "bezier_ctrl_p0_p1",
                offset_of!(VecComputeTriadUniforms, bezier_ctrl_p0_p1),
            ),
            (
                "bezier_ctrl_p2_p3",
                offset_of!(VecComputeTriadUniforms, bezier_ctrl_p2_p3),
            ),
            (
                "glyph_script_karaoke_tac",
                offset_of!(VecComputeTriadUniforms, glyph_script_karaoke_tac),
            ),
            (
                "print_stroke_glass_params",
                offset_of!(VecComputeTriadUniforms, print_stroke_glass_params),
            ),
            (
                "chart_scroll_icon_params",
                offset_of!(VecComputeTriadUniforms, chart_scroll_icon_params),
            ),
            (
                "dispatch_flags",
                offset_of!(VecComputeTriadUniforms, dispatch_flags),
            ),
        ],
    )?);

    verified.push(verify_wgsl_struct_layout(
        wgsl,
        "VecPathPrimitive64",
        size_of::<VecPathPrimitive64>(),
        align_of::<VecPathPrimitive64>(),
        &[
            (
                "anchor_ctrl_a",
                offset_of!(VecPathPrimitive64, anchor_ctrl_a),
            ),
            (
                "ctrl_b_anchor_b",
                offset_of!(VecPathPrimitive64, ctrl_b_anchor_b),
            ),
            (
                "color_stroke_rgba",
                offset_of!(VecPathPrimitive64, color_stroke_rgba),
            ),
            ("path_tag_u32", offset_of!(VecPathPrimitive64, path_tag_u32)),
        ],
    )?);

    verified.push(verify_wgsl_struct_layout(
        wgsl,
        "VecTileCommandRecord64",
        size_of::<VecTileCommandRecord64>(),
        align_of::<VecTileCommandRecord64>(),
        &[
            (
                "clipped_bbox_rect",
                offset_of!(VecTileCommandRecord64, clipped_bbox_rect),
            ),
            (
                "raster_coverage_tac",
                offset_of!(VecTileCommandRecord64, raster_coverage_tac),
            ),
            (
                "cmyk_gcr_plates",
                offset_of!(VecTileCommandRecord64, cmyk_gcr_plates),
            ),
            (
                "bin_prefix_ptcl_u32",
                offset_of!(VecTileCommandRecord64, bin_prefix_ptcl_u32),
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
        "BifurcationContext16",
        size_of::<BifurcationContext16>(),
        align_of::<BifurcationContext16>(),
        &[
            ("mask_low", offset_of!(BifurcationContext16, mask_low)),
            ("mask_high", offset_of!(BifurcationContext16, mask_high)),
            (
                "epistemic_primary",
                offset_of!(BifurcationContext16, epistemic_primary),
            ),
            (
                "confidence_alpha",
                offset_of!(BifurcationContext16, confidence_alpha),
            ),
        ],
    )?);

    Ok(verified)
}

/// Links and specializes `etalon::triads::vec_compute` for a target [`AnvilPipelineOverrides`] profile.
#[cfg(feature = "prism-validate")]
pub fn specialize_vec_compute_for_anvil(
    overrides: &AnvilPipelineOverrides,
    flags: &BTreeMap<String, bool>,
) -> Result<SpecializedAnvilOutputs, WeslError> {
    let linked = link_vec_compute_triad(flags)?;
    specialize_wesl_for_anvil(&linked.wgsl, overrides)
}

/// CPU reference oracle mirroring `vec01_wang_cubic_segments` (`VEC-01`).
pub fn evaluate_wang_cubic_segments_cpu(
    p0: [f32; 2],
    p1: [f32; 2],
    p2: [f32; 2],
    p3: [f32; 2],
    inv_tol_px: f32,
) -> u32 {
    let v0 = [p2[0] - 2.0 * p1[0] + p0[0], p2[1] - 2.0 * p1[1] + p0[1]];
    let v1 = [p3[0] - 2.0 * p2[0] + p1[0], p3[1] - 2.0 * p2[1] + p1[1]];
    let max_d2 = (v0[0] * v0[0] + v0[1] * v0[1]).max(v1[0] * v1[0] + v1[1] * v1[1]);
    let n_f = (0.75 * inv_tol_px.max(1.0) * max_d2.sqrt()).sqrt().ceil();
    (n_f.max(1.0) as u32).clamp(1, 1024)
}

/// CPU reference oracle mirroring the 64-lane Hillis-Steele prefix-sum tile allocator (`VEC-04`).
pub fn evaluate_prefix_sum_tile_binning_cpu(counts: &[u32; 64]) -> ([u32; 64], u32) {
    let mut scan = *counts;
    let mut offset = 1usize;
    while offset < 64 {
        let prev = scan;
        for i in offset..64 {
            scan[i] = prev[i] + prev[i - offset];
        }
        offset <<= 1;
    }
    let total = scan[63];
    let mut excl = [0u32; 64];
    for i in 0..64 {
        excl[i] = scan[i] - counts[i];
    }
    (excl, total)
}

/// CPU reference oracle mirroring `vec_comp_cmyk_gcr_tac_proof` (`VEC-20` / `VEC-22`, `TAC <= 300%`).
pub fn evaluate_cmyk_gcr_tac300_cpu(
    linear_rgb: [f32; 3],
    gcr_strength01: f32,
    max_tac: f32,
) -> ([f32; 4], f32) {
    let to_srgb = |c: f32| -> f32 {
        let clamped = c.clamp(1.0e-5, 1.0);
        if clamped <= 0.0031308 {
            clamped * 12.92
        } else {
            1.055 * clamped.powf(1.0 / 2.4) - 0.055
        }
    };
    let srgb = [
        to_srgb(linear_rgb[0]).clamp(0.0, 1.0),
        to_srgb(linear_rgb[1]).clamp(0.0, 1.0),
        to_srgb(linear_rgb[2]).clamp(0.0, 1.0),
    ];
    let cmy_raw = [1.0 - srgb[0], 1.0 - srgb[1], 1.0 - srgb[2]];
    let gray_min = cmy_raw[0].min(cmy_raw[1]).min(cmy_raw[2]);
    let gcr_w = gcr_strength01.clamp(0.0, 1.0);
    let k_gcr = (gray_min * (0.28 + 0.68 * gcr_w)).clamp(0.0, 0.95);
    let cmy_ucr = [
        (cmy_raw[0] - k_gcr * 0.88).max(0.0),
        (cmy_raw[1] - k_gcr * 0.88).max(0.0),
        (cmy_raw[2] - k_gcr * 0.88).max(0.0),
    ];
    let tac_cap = max_tac.clamp(2.40, 3.00);
    let cmy_sum = cmy_ucr[0] + cmy_ucr[1] + cmy_ucr[2];
    let raw_tac = cmy_sum + k_gcr;
    let headroom = (tac_cap - k_gcr).max(0.0);
    let scale_cmy = if raw_tac > tac_cap {
        (headroom / cmy_sum.max(1.0e-5)).clamp(0.0, 1.0)
    } else {
        1.0
    };
    let cmy = [
        (cmy_ucr[0] * scale_cmy).clamp(0.0, 1.0),
        (cmy_ucr[1] * scale_cmy).clamp(0.0, 1.0),
        (cmy_ucr[2] * scale_cmy).clamp(0.0, 1.0),
    ];
    let final_tac = cmy[0] + cmy[1] + cmy[2] + k_gcr;
    ([cmy[0], cmy[1], cmy[2], k_gcr], final_tac)
}

/// CPU reference oracle verifying MSDF median-of-3 reconstruction (`VEC-09` / `VEC-10` / `VEC-17`).
pub fn evaluate_msdf_median3_cpu(msdf_rgb: [f32; 3]) -> f32 {
    let r = msdf_rgb[0];
    let g = msdf_rgb[1];
    let b = msdf_rgb[2];
    r.min(g).max(r.max(g).min(b))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wesl_domains::catalog::canonical_256_archetype_catalog;

    #[test]
    fn vec_compute_catalog_codes_and_pod_roundtrip() {
        assert_eq!(VEC_COMPUTE_ARCHETYPE_CODES.len(), 24);
        assert_eq!(VEC_COMPUTE_ARCHETYPE_CODES[0], "VEC-01");
        assert_eq!(VEC_COMPUTE_ARCHETYPE_CODES[23], "VEC-24");

        let catalog = canonical_256_archetype_catalog();
        for (idx, spec) in VEC_COMPUTE_ARCHETYPE_SPECS.iter().enumerate() {
            assert_eq!(spec.local_index as usize, idx);
            assert_eq!(spec.code, VEC_COMPUTE_ARCHETYPE_CODES[idx]);
            let expected_code = format!("VEC-{:02}", idx + 1);
            assert_eq!(spec.code, expected_code);

            let cat_entry = &catalog[VEC_COMPUTE_BASE_OPCODE_U8 as usize + idx];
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
                WESL_TRIAD_VEC_COMPUTE_SRC.contains(spec.domain_kernel_fn),
                "vec_compute.wesl must invoke `{}` for `{}`",
                spec.domain_kernel_fn,
                spec.code
            );
        }

        assert!(WESL_TRIAD_VEC_COMPUTE_SRC.contains("vec13_ttml_word_karaoke_fill"));
        assert!(WESL_TRIAD_VEC_COMPUTE_SRC.contains("vec22_cmyk_tac_softproof"));

        assert_eq!(core::mem::size_of::<VecComputeTriadUniforms>(), 160);
        assert_eq!(core::mem::align_of::<VecComputeTriadUniforms>(), 16);
        assert_eq!(core::mem::size_of::<VecPathPrimitive64>(), 64);
        assert_eq!(core::mem::align_of::<VecPathPrimitive64>(), 16);
        assert_eq!(core::mem::size_of::<VecTileCommandRecord64>(), 64);
        assert_eq!(core::mem::align_of::<VecTileCommandRecord64>(), 16);

        let mut u = VecComputeTriadUniforms::from_archetype_code("VEC-20", 1920.0, 1080.0)
            .expect("VEC-20 must resolve")
            .with_lens_mode(5)
            .with_msdf_and_cmyk_proofing(17, 8.0, 0.85, 3.00)
            .with_sanctuary_flags(VEC_SANCTUARY_RESTRICTED_PAYLOAD);
        u.set_viewport(2560.0, 1440.0);

        let bytes = u.as_abi_bytes();
        assert_eq!(bytes.len(), 160);
        assert_eq!(*bytemuck::from_bytes::<VecComputeTriadUniforms>(bytes), u);
        assert_eq!(u.resolution_frame_dither[0], 2560.0);
        assert_eq!(u.resolution_frame_dither[1], 1440.0);
        assert_eq!(u.dispatch_flags[0], 19);
        assert_eq!(u.dispatch_flags[1], 5);
        assert_eq!(u.glyph_script_karaoke_tac[1], 17.0);
        assert_eq!(u.glyph_script_karaoke_tac[3], 3.00);
        assert_eq!(u.dispatch_flags[3], VEC_SANCTUARY_RESTRICTED_PAYLOAD);

        let prim = VecPathPrimitive64 {
            anchor_ctrl_a: [0.1, 0.2, 0.3, 0.8],
            ctrl_b_anchor_b: [0.7, 0.2, 0.9, 0.8],
            color_stroke_rgba: [0.25, 0.65, 0.95, 2.0],
            path_tag_u32: [42, 17, 0, 1],
        };
        assert_eq!(
            *bytemuck::from_bytes::<VecPathPrimitive64>(prim.as_abi_bytes()),
            prim
        );

        let cmd = VecTileCommandRecord64 {
            clipped_bbox_rect: [0.1, 0.2, 0.9, 0.8],
            raster_coverage_tac: [0.75, 1.0, 2.65, -0.02],
            cmyk_gcr_plates: [0.65, 0.55, 0.45, 0.80],
            bin_prefix_ptcl_u32: [12, 64, 8, 0x00FF_172A],
        };
        assert_eq!(
            *bytemuck::from_bytes::<VecTileCommandRecord64>(cmd.as_abi_bytes()),
            cmd
        );
    }

    #[test]
    fn vec_compute_cpu_oracles_match_wang_prefix_msdf_and_cmyk_tac300() {
        let flat_segs = evaluate_wang_cubic_segments_cpu(
            [0.0, 0.0],
            [100.0, 0.0],
            [200.0, 0.0],
            [300.0, 0.0],
            4.0,
        );
        assert_eq!(flat_segs, 1);

        let curved_segs = evaluate_wang_cubic_segments_cpu(
            [0.0, 0.0],
            [100.0, 280.0],
            [300.0, -240.0],
            [400.0, 120.0],
            4.0,
        );
        assert!(curved_segs > 20);

        let mut counts = [0u32; 64];
        for (i, slot) in counts.iter_mut().enumerate() {
            *slot = ((i as u32) % 5) + 1;
        }
        let (excl, total) = evaluate_prefix_sum_tile_binning_cpu(&counts);
        assert_eq!(excl[0], 0);
        assert_eq!(total, counts.iter().sum::<u32>());
        assert_eq!(excl[63] + counts[63], total);

        let (cmyk_black, tac_black) = evaluate_cmyk_gcr_tac300_cpu([0.0, 0.0, 0.0], 0.85, 3.00);
        assert!(
            tac_black <= 3.0001,
            "GCR softproof TAC must stay <= 300%: got {tac_black} ({cmyk_black:?})"
        );
        assert!(
            cmyk_black[3] > 0.75,
            "GCR black plate must absorb neutral shadow"
        );

        let (cmyk_mid, tac_mid) = evaluate_cmyk_gcr_tac300_cpu([0.18, 0.42, 0.76], 0.75, 2.80);
        assert!(tac_mid <= 2.8001);
        assert!(cmyk_mid[0] > cmyk_mid[2]);

        let med_corner = evaluate_msdf_median3_cpu([0.82, 0.82, 0.14]);
        assert!((med_corner - 0.82).abs() < 1.0e-6);
    }

    #[cfg(feature = "prism-validate")]
    #[test]
    fn vec_compute_prism_wgsl_struct_layouts_and_multi_backend_validate() {
        use crate::wesl_linker::{validate_linked_multi_backend, MultiBackendValidationConfig};

        let verified = verify_vec_compute_layouts()
            .expect("vec_compute WGSL structs must match Rust POD layouts");
        assert_eq!(verified.len(), 5);

        assert_eq!(verified[0].struct_name, "VecComputeTriadUniforms");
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

        assert_eq!(verified[1].struct_name, "VecPathPrimitive64");
        assert_eq!(verified[1].size, 64);
        assert_eq!(verified[1].align, 16);
        assert_eq!(verified[2].struct_name, "VecTileCommandRecord64");
        assert_eq!(verified[2].size, 64);
        assert_eq!(verified[2].align, 16);
        assert_eq!(verified[3].struct_name, "Emf64WaveAtom");
        assert_eq!(verified[3].size, 64);
        assert_eq!(verified[4].struct_name, "BifurcationContext16");
        assert_eq!(verified[4].size, 16);

        let linked = link_vec_compute_triad(&BTreeMap::new())
            .expect("etalon::triads::vec_compute must link cleanly");
        assert!(!linked.wgsl.contains("import "));

        let report =
            validate_linked_multi_backend(&linked.wgsl, &MultiBackendValidationConfig::default())
                .expect("vec_compute triad must validate across WGSL, SPIR-V, and GLSL ES 3.00");
        assert_eq!(
            report.entry_points,
            vec![
                VEC_COMPUTE_COMPUTE_ENTRY,
                VEC_COMPUTE_FRAGMENT_ENTRY,
                VEC_COMPUTE_VERTEX_ENTRY,
            ]
        );
        assert_eq!(report.binding_count, 7);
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
                .any(|s| s.entry_point == VEC_COMPUTE_FRAGMENT_ENTRY
                    && s.source.contains("usampler2D")),
            "GLSL ES 3.00 fragment shader must lower readonly storage buffers to usampler2D"
        );
    }

    #[cfg(feature = "prism-validate")]
    #[test]
    fn vec_compute_specializes_across_h0_h3_h5_with_webgl2_es300() {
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
            EmfSinkOverride::Sink0TristimulusDisplayHdr,
        );

        assert_eq!(h0.anvil_hw_profile, AnvilHwProfile::H0WasmWebGl2);
        assert_eq!(h3.anvil_hw_profile, AnvilHwProfile::H3DesktopDgpu);
        assert_eq!(h5.anvil_hw_profile, AnvilHwProfile::H5ExhibitionCinema);
        assert_eq!(h5.fidelity_tier, FidelityTier::F5CinemaReference);

        let out_h0 = specialize_vec_compute_for_anvil(&h0, &flags)
            .expect("H0 WebGL2 vec_compute specialization must succeed");
        let out_h3 = specialize_vec_compute_for_anvil(&h3, &flags)
            .expect("H3 dGPU vec_compute specialization must succeed");
        let out_h5 = specialize_vec_compute_for_anvil(&h5, &flags)
            .expect("H5 Cinema vec_compute specialization must succeed");

        let expected_entries = vec![
            VEC_COMPUTE_COMPUTE_ENTRY.to_string(),
            VEC_COMPUTE_FRAGMENT_ENTRY.to_string(),
            VEC_COMPUTE_VERTEX_ENTRY.to_string(),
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
            .find(|ep| ep.entry_point == VEC_COMPUTE_FRAGMENT_ENTRY)
            .expect("H0 GLSL ES 3.00 must contain fs_vec_compute_present");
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

        let out_h0_repeat = specialize_vec_compute_for_anvil(&h0, &flags)
            .expect("H0 deterministic repeat specialization must succeed");
        assert_eq!(out_h0, out_h0_repeat);
    }
}
