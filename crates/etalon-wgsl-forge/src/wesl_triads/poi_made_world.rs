//! SOTA Three-Stage GPU Kernel Triad for `POI-01..22` (Poiesis Made-World Engineering &
//! Craft Materials: Anisotropic Metals, Clearcoat Flake, Dispersive Borosilicate Glass,
//! Jacquard Textiles & XPBD Seam Drape, Ceramic/Polymer Composites, Concrete/Masonry/Timber
//! Joinery, Retroreflective Signage, PCB/SiO2/OLED/E-Ink & UV Weathering, CAD SDFB/HLR/BOM,
//! FEA Von Mises Stress, CFD Nusselt Thermal Flux, Microgrid MPPT, Room Acoustics & TSDF/Anchor PAD).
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
    STRATUM_L2_SOFT_BODY_FLUID_CONTINUUM, STRATUM_L3_MOLECULAR_CHEMICAL_KINETICS,
};
use crate::wesl_domains::register_etalon_domain_modules;
use crate::wesl_linker::{LinkedWeslShader, WeslError, WeslModuleRegistry};
use crate::wesl_stdlib::abi_compat::CanonicalAbiStruct;
#[cfg(feature = "prism-validate")]
use crate::wesl_stdlib::anvil_bridge::{specialize_wesl_for_anvil, SpecializedAnvilOutputs};
#[cfg(feature = "prism-validate")]
use crate::wesl_stdlib::host_types::{Emf64WaveAtom, M64ConstitutiveAtom, Qac64AcousticAtom};

/// Canonical WESL module path for [`WESL_TRIAD_POI_MADE_WORLD_SRC`].
pub const WESL_TRIAD_POI_MADE_WORLD_MODULE: &str = "etalon::triads::poi_made_world";

/// Raw WESL source for `etalon::triads::poi_made_world`.
pub const WESL_TRIAD_POI_MADE_WORLD_SRC: &str = include_str!("poi_made_world.wesl");

/// First canonical catalog `opcode_u8` in `POI-01..22` (`POI-01 = 0xB6 = 182`, `POI-22 = 0xCB = 203`).
pub const POI_MADE_WORLD_BASE_OPCODE_U8: u32 = 182;

/// Ordered list of all 22 Poiesis Made-World engineering & craft material archetypes (`POI-01..22`).
pub const POI_MADE_WORLD_ARCHETYPE_CODES: [&str; 22] = [
    "POI-01", "POI-02", "POI-03", "POI-04", "POI-05", "POI-06", "POI-07", "POI-08", "POI-09",
    "POI-10", "POI-11", "POI-12", "POI-13", "POI-14", "POI-15", "POI-16", "POI-17", "POI-18",
    "POI-19", "POI-20", "POI-21", "POI-22",
];

/// Stage 1 (`@compute @workgroup_size(64, 1, 1)`) entry point name.
pub const POI_MADE_WORLD_COMPUTE_ENTRY: &str = "cs_poi_made_world_dispatch";

/// Stage 2 (3-vertex fullscreen triangle `@vertex`) entry point name.
pub const POI_MADE_WORLD_VERTEX_ENTRY: &str = "vs_poi_made_world_fullscreen";

/// Stage 3 (`@fragment` analytical AA + IGN present) entry point name.
pub const POI_MADE_WORLD_FRAGMENT_ENTRY: &str = "fs_poi_made_world_present";

/// Composite selector dispatching all 22 `POI-01..22` archetypes across lanes and tiles.
pub const POI_MADE_WORLD_ARCHETYPE_ALL_COMPOSITE: u32 = 22;

/// Override uniform archetype selector per-atom via `((atom.epistemic_flags >> 16) & 0xFF) % 22` (`dispatch_flags[3]` bit 0).
pub const POI_MADE_WORLD_FLAG_PER_ATOM_OPCODE: u32 = 1u32 << 0;

/// Natural-Person Sanctuary gate bit (`dispatch_flags[3]` bit 1).
pub const POI_MADE_WORLD_SANCTUARY_NATURAL_PERSON_FLAG: u32 = 1u32 << 1;

/// Explicit local custodian authorization bit (`dispatch_flags[3]` bit 2).
pub const POI_MADE_WORLD_SANCTUARY_LOCAL_GRANT_FLAG: u32 = 1u32 << 2;

/// Canonical metadata record for each `POI-01..22` archetype dispatched by this triad.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct PoiMadeWorldArchetypeSpec {
    pub local_index: u8,
    pub opcode_u8: u8,
    pub code: &'static str,
    pub canonical_spec_name: &'static str,
    pub domain_kernel_fn: &'static str,
    pub l0_l6_mask: u8,
    pub requires_sanctuary_gate: bool,
}

/// Full 22-entry metadata table for `POI-01..22` synchronized with `wesl_domains::archetype_table` and `catalog`.
pub const POI_MADE_WORLD_ARCHETYPE_SPECS: [PoiMadeWorldArchetypeSpec; 22] = [
    PoiMadeWorldArchetypeSpec {
        local_index: 0,
        opcode_u8: 0xB6,
        code: "POI-01",
        canonical_spec_name: "etalon.poiesis.anisotropic_machined_metal_bsdf",
        domain_kernel_fn: "poi01_complex_conductor_reflectance4",
        l0_l6_mask: STRATUM_L0_CONTINUUM_FIELD,
        requires_sanctuary_gate: false,
    },
    PoiMadeWorldArchetypeSpec {
        local_index: 1,
        opcode_u8: 0xB7,
        code: "POI-02",
        canonical_spec_name: "etalon.poiesis.automotive_aerospace_clearcoat_flake",
        domain_kernel_fn: "poi02_automotive_clearcoat_flake",
        l0_l6_mask: STRATUM_L0_CONTINUUM_FIELD,
        requires_sanctuary_gate: false,
    },
    PoiMadeWorldArchetypeSpec {
        local_index: 2,
        opcode_u8: 0xB8,
        code: "POI-03",
        canonical_spec_name: "etalon.poiesis.dielectric_borosilicate_thin_glass",
        domain_kernel_fn: "poi03_dispersive_glass_transmittance4",
        l0_l6_mask: STRATUM_L0_CONTINUUM_FIELD,
        requires_sanctuary_gate: false,
    },
    PoiMadeWorldArchetypeSpec {
        local_index: 3,
        opcode_u8: 0xB9,
        code: "POI-04",
        canonical_spec_name: "etalon.poiesis.woven_jacquard_microfiber_cloth_bsdf",
        domain_kernel_fn: "poi04_jacquard_microfiber_sheen",
        l0_l6_mask: STRATUM_L2_SOFT_BODY_FLUID_CONTINUUM,
        requires_sanctuary_gate: false,
    },
    PoiMadeWorldArchetypeSpec {
        local_index: 4,
        opcode_u8: 0xBA,
        code: "POI-05",
        canonical_spec_name: "etalon.poiesis.polymer_ceramic_subsurface_composite",
        domain_kernel_fn: "poi05_woven_warp_weft_highlight",
        l0_l6_mask: STRATUM_L0_CONTINUUM_FIELD,
        requires_sanctuary_gate: false,
    },
    PoiMadeWorldArchetypeSpec {
        local_index: 5,
        opcode_u8: 0xBB,
        code: "POI-06",
        canonical_spec_name: "etalon.poiesis.concrete_masonry_timber_architectural",
        domain_kernel_fn: "poi06_porous_concrete_wet_darkening",
        l0_l6_mask: STRATUM_L0_CONTINUUM_FIELD,
        requires_sanctuary_gate: false,
    },
    PoiMadeWorldArchetypeSpec {
        local_index: 6,
        opcode_u8: 0xBC,
        code: "POI-07",
        canonical_spec_name: "etalon.poiesis.retroreflective_safety_signage_bsdf",
        domain_kernel_fn: "poi07_retroreflective_cube_corner",
        l0_l6_mask: STRATUM_L0_CONTINUUM_FIELD,
        requires_sanctuary_gate: false,
    },
    PoiMadeWorldArchetypeSpec {
        local_index: 7,
        opcode_u8: 0xBD,
        code: "POI-08",
        canonical_spec_name: "etalon.poiesis.pcb_solder_silicon_die_iridescence",
        domain_kernel_fn: "poi08_silicon_die_oxide_iridescence4",
        l0_l6_mask: STRATUM_L0_CONTINUUM_FIELD | STRATUM_L3_MOLECULAR_CHEMICAL_KINETICS,
        requires_sanctuary_gate: false,
    },
    PoiMadeWorldArchetypeSpec {
        local_index: 8,
        opcode_u8: 0xBE,
        code: "POI-09",
        canonical_spec_name: "etalon.poiesis.garment_xpbd_panel_seam_drape",
        domain_kernel_fn: "poi09_garment_xpbd_seam_delta",
        l0_l6_mask: STRATUM_L2_SOFT_BODY_FLUID_CONTINUUM,
        requires_sanctuary_gate: false,
    },
    PoiMadeWorldArchetypeSpec {
        local_index: 9,
        opcode_u8: 0xBF,
        code: "POI-10",
        canonical_spec_name: "etalon.poiesis.cad_sdfb_bijective_section_cutaway",
        domain_kernel_fn: "poi10_cad_sdfb_bijective_region",
        l0_l6_mask: STRATUM_L1_RIGID_ARTICULATED_KINETICS,
        requires_sanctuary_gate: false,
    },
    PoiMadeWorldArchetypeSpec {
        local_index: 10,
        opcode_u8: 0xC0,
        code: "POI-11",
        canonical_spec_name: "etalon.poiesis.cad_hlr_technical_blueprint_edge",
        domain_kernel_fn: "poi11_engineering_section_cutaway",
        l0_l6_mask: STRATUM_L1_RIGID_ARTICULATED_KINETICS,
        requires_sanctuary_gate: false,
    },
    PoiMadeWorldArchetypeSpec {
        local_index: 11,
        opcode_u8: 0xC1,
        code: "POI-12",
        canonical_spec_name: "etalon.poiesis.exploded_bom_leader_qudt_callout",
        domain_kernel_fn: "poi12_exploded_bom_part_offset",
        l0_l6_mask: STRATUM_L1_RIGID_ARTICULATED_KINETICS,
        requires_sanctuary_gate: false,
    },
    PoiMadeWorldArchetypeSpec {
        local_index: 12,
        opcode_u8: 0xC2,
        code: "POI-13",
        canonical_spec_name: "etalon.poiesis.fea_von_mises_modal_strain_lens",
        domain_kernel_fn: "poi13_fea_von_mises_stress",
        l0_l6_mask: STRATUM_L2_SOFT_BODY_FLUID_CONTINUUM,
        requires_sanctuary_gate: false,
    },
    PoiMadeWorldArchetypeSpec {
        local_index: 13,
        opcode_u8: 0xC3,
        code: "POI-14",
        canonical_spec_name: "etalon.poiesis.cfd_thermal_streamline_emf_overlay",
        domain_kernel_fn: "poi14_cfd_thermal_nusselt_flux",
        l0_l6_mask: STRATUM_L2_SOFT_BODY_FLUID_CONTINUUM,
        requires_sanctuary_gate: false,
    },
    PoiMadeWorldArchetypeSpec {
        local_index: 14,
        opcode_u8: 0xC4,
        code: "POI-15",
        canonical_spec_name: "etalon.poiesis.microgrid_powerflow_hydraulic_telemetry",
        domain_kernel_fn: "poi15_microgrid_mppt_soc_step",
        l0_l6_mask: STRATUM_L2_SOFT_BODY_FLUID_CONTINUUM,
        requires_sanctuary_gate: false,
    },
    PoiMadeWorldArchetypeSpec {
        local_index: 15,
        opcode_u8: 0xC5,
        code: "POI-16",
        canonical_spec_name: "etalon.poiesis.clustered_pbr_decal_wear_projector",
        domain_kernel_fn: "poi16_pbr_cavity_edge_wear_mask",
        l0_l6_mask: STRATUM_L1_RIGID_ARTICULATED_KINETICS,
        requires_sanctuary_gate: false,
    },
    PoiMadeWorldArchetypeSpec {
        local_index: 16,
        opcode_u8: 0xC6,
        code: "POI-17",
        canonical_spec_name: "etalon.poiesis.anchor_emf_opponent_bayer_decode",
        domain_kernel_fn: "poi17_anchor_emf_opponent_decode",
        l0_l6_mask: STRATUM_L0_CONTINUUM_FIELD,
        requires_sanctuary_gate: false,
    },
    PoiMadeWorldArchetypeSpec {
        local_index: 17,
        opcode_u8: 0xC7,
        code: "POI-18",
        canonical_spec_name: "etalon.poiesis.anchor_sauvola_retinex_normalize",
        domain_kernel_fn: "poi18_anchor_sauvola_threshold",
        l0_l6_mask: STRATUM_L0_CONTINUUM_FIELD,
        requires_sanctuary_gate: false,
    },
    PoiMadeWorldArchetypeSpec {
        local_index: 18,
        opcode_u8: 0xC8,
        code: "POI-19",
        canonical_spec_name: "etalon.poiesis.anchor_tps_dewarp_huber_erasure",
        domain_kernel_fn: "poi19_anchor_tps_radial_basis",
        l0_l6_mask: STRATUM_L0_CONTINUUM_FIELD,
        requires_sanctuary_gate: false,
    },
    PoiMadeWorldArchetypeSpec {
        local_index: 19,
        opcode_u8: 0xC9,
        code: "POI-20",
        canonical_spec_name: "etalon.poiesis.live_photon_loop_antideepfake_pad",
        domain_kernel_fn: "poi20_live_photon_loop_pad_score",
        l0_l6_mask: STRATUM_L0_CONTINUUM_FIELD,
        requires_sanctuary_gate: false,
    },
    PoiMadeWorldArchetypeSpec {
        local_index: 20,
        opcode_u8: 0xCA,
        code: "POI-21",
        canonical_spec_name: "etalon.poiesis.carrier_s1_s6_dfm_stress_audit",
        domain_kernel_fn: "poi21_kirchhoff_lwir_emission4",
        l0_l6_mask: STRATUM_L2_SOFT_BODY_FLUID_CONTINUUM,
        requires_sanctuary_gate: false,
    },
    PoiMadeWorldArchetypeSpec {
        local_index: 21,
        opcode_u8: 0xCB,
        code: "POI-22",
        canonical_spec_name: "etalon.poiesis.tsdf_2dgs_mikkt_pbr_reconstruct",
        domain_kernel_fn: "poi22_tsdf_voxel_running_fuse",
        l0_l6_mask: STRATUM_L2_SOFT_BODY_FLUID_CONTINUUM,
        requires_sanctuary_gate: false,
    },
];

/// 160-byte (`10 x vec4`) 16-byte-aligned Rust POD mirror of
/// `etalon::triads::poi_made_world::PoiMadeWorldTriadUniforms`.
///
/// Strictly composed of 16-byte `vec4` lanes (`[f32; 4]` / `[u32; 4]`) with zero unpadded `vec3`
/// alignment traps across WGSL, SPIR-V `std140`/`std430`, and WebGL2 GLSL ES 3.00 UBOs.
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct PoiMadeWorldTriadUniforms {
    /// `[viewport_width_px, viewport_height_px, frame_index, dither_gain]`
    pub resolution_frame_dither: [f32; 4],
    /// `[time_s, exposure_ev, oklab_contrast, oklab_chroma]`
    pub time_exposure_grade: [f32; 4],
    /// `[sun_dir_x, sun_dir_y, sun_dir_z, solar_irradiance_scale]`
    pub light_dir_irradiance: [f32; 4],
    /// `[cam_pos_x, cam_pos_y, cam_pos_z, fov_scale]`
    pub cam_pos_fov: [f32; 4],
    /// `[aniso_rough_t, aniso_rough_b, clearcoat_ior, glass_thickness_m]`
    pub metal_coat_glass_params: [f32; 4],
    /// `[sheen_roughness, ceramic_sss_amount, concrete_porosity, moisture01]`
    pub textile_ceramic_timber_params: [f32; 4],
    /// `[sio2_film_nm, oled_eink_drive01, uv_quantum_yield_k, weathering_dt_hours]`
    pub pcb_display_weather_params: [f32; 4],
    /// `[explode_t01, hatch_pitch_m, fea_stress_mpa, cfd_reynolds_re]`
    pub cad_fea_cfd_params: [f32; 4],
    /// `[pv_irradiance_wm2, room_rt60_sabine_alpha, acoustic_freq_hz, tsdf_trunc_m]`
    pub microgrid_acoustic_tsdf_params: [f32; 4],
    /// `[archetype_selector_0_22, lens_mode_0_7, tonemap_epistemic_mask, sanctuary_and_mode_flags]`
    pub dispatch_flags: [u32; 4],
}

const _: () = assert!(core::mem::size_of::<PoiMadeWorldTriadUniforms>() == 160);
const _: () = assert!(core::mem::align_of::<PoiMadeWorldTriadUniforms>() == 16);

impl CanonicalAbiStruct for PoiMadeWorldTriadUniforms {
    const WGSL_NAME: &'static str = "PoiMadeWorldTriadUniforms";
    const EXPECTED_SIZE: usize = 160;
    const EXPECTED_ALIGN: usize = 16;
}

impl Default for PoiMadeWorldTriadUniforms {
    fn default() -> Self {
        Self::from_viewport(1280.0, 720.0)
    }
}

impl PoiMadeWorldTriadUniforms {
    /// Constructs calibrated physical engineering, craft material, daylight, and room-acoustic
    /// defaults for a viewport size in pixels.
    pub fn from_viewport(width_px: f32, height_px: f32) -> Self {
        let w = width_px.max(1.0);
        let h = height_px.max(1.0);
        Self {
            resolution_frame_dither: [w, h, 0.0, 0.85],
            time_exposure_grade: [0.0, 0.0, 1.04, 1.05],
            light_dir_irradiance: [0.42, 0.78, 0.45, 1.15],
            cam_pos_fov: [0.0, 0.15, 2.4, 1.25],
            metal_coat_glass_params: [0.16, 0.48, 1.52, 0.014],
            textile_ceramic_timber_params: [0.34, 0.55, 0.36, 0.24],
            pcb_display_weather_params: [280.0, 0.72, 2.5e-4, 12.0],
            cad_fea_cfd_params: [0.35, 0.045, 118.0, 4200.0],
            microgrid_acoustic_tsdf_params: [780.0, 0.32, 440.0, 0.12],
            dispatch_flags: [POI_MADE_WORLD_ARCHETYPE_ALL_COMPOSITE, 0, 0, 0],
        }
    }

    /// Updates viewport width and height in pixels.
    pub fn set_viewport(&mut self, width_px: f32, height_px: f32) {
        self.resolution_frame_dither[0] = width_px.max(1.0);
        self.resolution_frame_dither[1] = height_px.max(1.0);
    }

    /// Selects either a single archetype index (`0..=21` for `POI-01..22`) or composite (`22`).
    pub fn with_archetype(mut self, selector: u32) -> Self {
        self.dispatch_flags[0] = selector.min(POI_MADE_WORLD_ARCHETYPE_ALL_COMPOSITE);
        self
    }

    /// Selects an engineering / optical diagnostic lens mode (`0..=7`).
    pub fn with_lens_mode(mut self, lens_mode: u32) -> Self {
        self.dispatch_flags[1] = lens_mode.min(7);
        self
    }

    /// Enables or disables per-atom opcode routing (`dispatch_flags[3]` bit 0).
    pub fn with_per_atom_opcode(mut self, enabled: bool) -> Self {
        if enabled {
            self.dispatch_flags[3] |= POI_MADE_WORLD_FLAG_PER_ATOM_OPCODE;
        } else {
            self.dispatch_flags[3] &= !POI_MADE_WORLD_FLAG_PER_ATOM_OPCODE;
        }
        self
    }

    /// Configures Natural-Person Sanctuary redaction and local custodian grant bits.
    pub fn with_sanctuary_gate(mut self, natural_person: bool, local_grant: bool) -> Self {
        let mut flags = self.dispatch_flags[3]
            & !(POI_MADE_WORLD_SANCTUARY_NATURAL_PERSON_FLAG
                | POI_MADE_WORLD_SANCTUARY_LOCAL_GRANT_FLAG);
        if natural_person {
            flags |= POI_MADE_WORLD_SANCTUARY_NATURAL_PERSON_FLAG;
        }
        if local_grant {
            flags |= POI_MADE_WORLD_SANCTUARY_LOCAL_GRANT_FLAG;
        }
        self.dispatch_flags[3] = flags;
        self
    }
}

/// Registers `etalon::triads::poi_made_world` inside an existing [`WeslModuleRegistry`].
pub fn register_poi_made_world_triad(registry: &mut WeslModuleRegistry) -> Result<(), WeslError> {
    registry.register_or_replace(
        WESL_TRIAD_POI_MADE_WORLD_MODULE,
        WESL_TRIAD_POI_MADE_WORLD_SRC,
    )
}

/// Links `etalon::triads::poi_made_world` with `etalon::std::*`, `etalon::anvil::overrides`,
/// and `etalon::domain::poiesis`.
pub fn link_poi_made_world_triad(
    flags: &BTreeMap<String, bool>,
) -> Result<LinkedWeslShader, WeslError> {
    let mut registry = WeslModuleRegistry::new();
    register_etalon_domain_modules(&mut registry)?;
    register_poi_made_world_triad(&mut registry)?;
    registry.link(WESL_TRIAD_POI_MADE_WORLD_MODULE, flags)
}

/// Verifies [`PoiMadeWorldTriadUniforms`], [`M64ConstitutiveAtom`], [`Emf64WaveAtom`], and
/// [`Qac64AcousticAtom`] Rust POD layouts against the linked WGSL layout computed by Prism.
#[cfg(feature = "prism-validate")]
pub fn verify_poi_made_world_triad_layouts(
) -> Result<Vec<VerifiedStructLayout>, LayoutMismatchError> {
    let linked = link_poi_made_world_triad(&BTreeMap::new())
        .map_err(|err| LayoutMismatchError::WgslParse(err.to_string()))?;
    let wgsl = &linked.wgsl;

    let mut verified = Vec::with_capacity(4);
    verified.push(verify_wgsl_struct_layout(
        wgsl,
        "PoiMadeWorldTriadUniforms",
        size_of::<PoiMadeWorldTriadUniforms>(),
        align_of::<PoiMadeWorldTriadUniforms>(),
        &[
            (
                "resolution_frame_dither",
                offset_of!(PoiMadeWorldTriadUniforms, resolution_frame_dither),
            ),
            (
                "time_exposure_grade",
                offset_of!(PoiMadeWorldTriadUniforms, time_exposure_grade),
            ),
            (
                "light_dir_irradiance",
                offset_of!(PoiMadeWorldTriadUniforms, light_dir_irradiance),
            ),
            (
                "cam_pos_fov",
                offset_of!(PoiMadeWorldTriadUniforms, cam_pos_fov),
            ),
            (
                "metal_coat_glass_params",
                offset_of!(PoiMadeWorldTriadUniforms, metal_coat_glass_params),
            ),
            (
                "textile_ceramic_timber_params",
                offset_of!(PoiMadeWorldTriadUniforms, textile_ceramic_timber_params),
            ),
            (
                "pcb_display_weather_params",
                offset_of!(PoiMadeWorldTriadUniforms, pcb_display_weather_params),
            ),
            (
                "cad_fea_cfd_params",
                offset_of!(PoiMadeWorldTriadUniforms, cad_fea_cfd_params),
            ),
            (
                "microgrid_acoustic_tsdf_params",
                offset_of!(PoiMadeWorldTriadUniforms, microgrid_acoustic_tsdf_params),
            ),
            (
                "dispatch_flags",
                offset_of!(PoiMadeWorldTriadUniforms, dispatch_flags),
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

    verified.push(verify_wgsl_struct_layout(
        wgsl,
        "Qac64AcousticAtom",
        size_of::<Qac64AcousticAtom>(),
        align_of::<Qac64AcousticAtom>(),
        &[
            (
                "pressure_bands_pa",
                offset_of!(Qac64AcousticAtom, pressure_bands_pa),
            ),
            (
                "particle_vel_imp",
                offset_of!(Qac64AcousticAtom, particle_vel_imp),
            ),
            (
                "sh_hoa_order1",
                offset_of!(Qac64AcousticAtom, sh_hoa_order1),
            ),
            (
                "doppler_haptic",
                offset_of!(Qac64AcousticAtom, doppler_haptic),
            ),
        ],
    )?);

    Ok(verified)
}

/// Links and specializes `etalon::triads::poi_made_world` for a target [`AnvilPipelineOverrides`] profile.
#[cfg(feature = "prism-validate")]
pub fn specialize_poi_made_world_triad_for_anvil(
    overrides: &AnvilPipelineOverrides,
    flags: &BTreeMap<String, bool>,
) -> Result<SpecializedAnvilOutputs, WeslError> {
    let linked = link_poi_made_world_triad(flags)?;
    specialize_wesl_for_anvil(&linked.wgsl, overrides)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wesl_domains::catalog::canonical_256_archetype_catalog;

    #[test]
    fn poi_made_world_catalog_codes_specs_and_pod_roundtrip() {
        assert_eq!(POI_MADE_WORLD_ARCHETYPE_CODES.len(), 22);
        assert_eq!(POI_MADE_WORLD_ARCHETYPE_CODES[0], "POI-01");
        assert_eq!(POI_MADE_WORLD_ARCHETYPE_CODES[21], "POI-22");
        assert_eq!(POI_MADE_WORLD_ARCHETYPE_SPECS.len(), 22);

        let catalog = canonical_256_archetype_catalog();
        for (idx, &code) in POI_MADE_WORLD_ARCHETYPE_CODES.iter().enumerate() {
            let expected = format!("POI-{:02}", 1 + idx);
            assert_eq!(code, expected);
            let entry = catalog
                .iter()
                .find(|d| d.code == code)
                .unwrap_or_else(|| panic!("missing catalog entry for `{code}`"));
            let spec = POI_MADE_WORLD_ARCHETYPE_SPECS[idx];
            assert_eq!(spec.local_index as usize, idx);
            assert_eq!(spec.opcode_u8, entry.opcode_u8);
            assert_eq!(
                spec.opcode_u8 as u32,
                POI_MADE_WORLD_BASE_OPCODE_U8 + idx as u32
            );
            assert_eq!(spec.code, entry.code);
            assert_eq!(spec.canonical_spec_name, entry.canonical_spec_name);
            assert_eq!(spec.domain_kernel_fn, entry.wesl_kernel_fn);
            assert_eq!(spec.l0_l6_mask, entry.l0_l6_mask);
            assert_eq!(spec.requires_sanctuary_gate, entry.requires_sanctuary_gate);
            assert!(
                WESL_TRIAD_POI_MADE_WORLD_SRC.contains(entry.wesl_kernel_fn),
                "poi_made_world triad must invoke `{}` for `{code}`",
                entry.wesl_kernel_fn
            );
        }
        assert!(
            WESL_TRIAD_POI_MADE_WORLD_SRC.contains("poi08_uv_photodegradation_weathering_step"),
            "poi_made_world triad must also invoke poi08_uv_photodegradation_weathering_step"
        );

        assert_eq!(core::mem::size_of::<PoiMadeWorldTriadUniforms>(), 160);
        assert_eq!(core::mem::align_of::<PoiMadeWorldTriadUniforms>(), 16);

        let mut u = PoiMadeWorldTriadUniforms::from_viewport(1920.0, 1080.0)
            .with_archetype(10)
            .with_lens_mode(3)
            .with_per_atom_opcode(true)
            .with_sanctuary_gate(true, false);
        u.set_viewport(2560.0, 1440.0);

        let bytes = u.as_abi_bytes();
        assert_eq!(bytes.len(), 160);
        let roundtrip: &PoiMadeWorldTriadUniforms = bytemuck::from_bytes(bytes);
        assert_eq!(*roundtrip, u);
        assert_eq!(u.resolution_frame_dither[0], 2560.0);
        assert_eq!(u.resolution_frame_dither[1], 1440.0);
        assert_eq!(u.dispatch_flags[0], 10);
        assert_eq!(u.dispatch_flags[1], 3);
        assert_eq!(
            u.dispatch_flags[3],
            POI_MADE_WORLD_FLAG_PER_ATOM_OPCODE | POI_MADE_WORLD_SANCTUARY_NATURAL_PERSON_FLAG
        );
    }

    #[cfg(feature = "prism-validate")]
    #[test]
    fn poi_made_world_prism_struct_layouts_and_multi_backend_validate() {
        use crate::wesl_linker::{validate_linked_multi_backend, MultiBackendValidationConfig};

        let verified = verify_poi_made_world_triad_layouts()
            .expect("poi_made_world WGSL structs must match Rust POD layouts");
        assert_eq!(verified.len(), 4);

        assert_eq!(verified[0].struct_name, "PoiMadeWorldTriadUniforms");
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
        assert_eq!(verified[1].struct_name, "M64ConstitutiveAtom");
        assert_eq!(verified[1].size, 64);
        assert_eq!(verified[2].struct_name, "Emf64WaveAtom");
        assert_eq!(verified[2].size, 64);
        assert_eq!(verified[3].struct_name, "Qac64AcousticAtom");
        assert_eq!(verified[3].size, 64);

        let linked = link_poi_made_world_triad(&BTreeMap::new())
            .expect("etalon::triads::poi_made_world must link cleanly");
        assert!(!linked.wgsl.contains("import "));
        let report =
            validate_linked_multi_backend(&linked.wgsl, &MultiBackendValidationConfig::default())
                .expect("poi_made_world triad must validate across WGSL, SPIR-V, and GLSL ES 3.00");
        assert_eq!(
            report.entry_points,
            vec![
                POI_MADE_WORLD_COMPUTE_ENTRY,
                POI_MADE_WORLD_FRAGMENT_ENTRY,
                POI_MADE_WORLD_VERTEX_ENTRY,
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
            assert!(glsl.source.contains("precision highp float;"));
        }
        assert!(
            report
                .glsl_es300_sources
                .iter()
                .any(|s| s.entry_point == POI_MADE_WORLD_FRAGMENT_ENTRY
                    && s.source.contains("usampler2D")),
            "GLSL ES 3.00 fragment shader must lower readonly storage buffers to usampler2D"
        );
    }

    #[cfg(feature = "prism-validate")]
    #[test]
    fn poi_made_world_specializes_across_h0_h3_h5_with_webgl2_es300() {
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

        let out_h0 = specialize_poi_made_world_triad_for_anvil(&h0, &flags)
            .expect("H0 WebGL2 poi_made_world specialization must succeed");
        let out_h3 = specialize_poi_made_world_triad_for_anvil(&h3, &flags)
            .expect("H3 dGPU poi_made_world specialization must succeed");
        let out_h5 = specialize_poi_made_world_triad_for_anvil(&h5, &flags)
            .expect("H5 Cinema Kulisch poi_made_world specialization must succeed");

        let expected_entries = vec![
            POI_MADE_WORLD_COMPUTE_ENTRY.to_string(),
            POI_MADE_WORLD_FRAGMENT_ENTRY.to_string(),
            POI_MADE_WORLD_VERTEX_ENTRY.to_string(),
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

        // Only H0WasmWebGl2 emits WebGL2 GLSL ES 3.00 outputs (vertex + fragment).
        assert_eq!(out_h0.glsl_es300_sources.len(), 2);
        for glsl in &out_h0.glsl_es300_sources {
            assert!(glsl.source.starts_with("#version 300 es"));
            assert!(glsl.source.contains("precision highp float;"));
        }
        let fs_glsl = out_h0
            .glsl_es300_sources
            .iter()
            .find(|ep| ep.entry_point == POI_MADE_WORLD_FRAGMENT_ENTRY)
            .expect("H0 GLSL ES 3.00 must contain fs_poi_made_world_present");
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

        let out_h0_repeat = specialize_poi_made_world_triad_for_anvil(&h0, &flags)
            .expect("H0 deterministic repeat specialization must succeed");
        assert_eq!(out_h0, out_h0_repeat);
    }
}
