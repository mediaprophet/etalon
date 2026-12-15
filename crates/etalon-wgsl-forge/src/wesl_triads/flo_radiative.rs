//! SOTA Three-Stage GPU Kernel Triad for `FLO-15..28`:
//! Canopy Cluster-DAG LOD, Cuticle, PROSPECT-D + SIF Foliar BSDF, Anisotropic Bark,
//! Bryophytes, Lichen, Fungal Mycelium/Sporocarp, Kelp Buoyancy, Dew Meniscus, & Pollen/Spore Transport.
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
    STRATUM_L3_MOLECULAR_CHEMICAL_KINETICS, STRATUM_L4_CELLULAR_TISSUE_MORPHOGENESIS,
    STRATUM_L5_ECOLOGICAL_GEOMORPHIC_PLANETARY,
};
use crate::wesl_domains::register_etalon_domain_modules;
use crate::wesl_linker::{LinkedWeslShader, WeslError, WeslModuleRegistry};
use crate::wesl_stdlib::abi_compat::CanonicalAbiStruct;
#[cfg(feature = "prism-validate")]
use crate::wesl_stdlib::anvil_bridge::{specialize_wesl_for_anvil, SpecializedAnvilOutputs};
#[cfg(feature = "prism-validate")]
use crate::wesl_stdlib::host_types::{Emf64WaveAtom, M64ConstitutiveAtom};

/// Canonical WESL module path for [`WESL_TRIAD_FLO_RADIATIVE_SRC`].
pub const WESL_TRIAD_FLO_RADIATIVE_MODULE: &str = "etalon::triads::flo_radiative";

/// Raw WESL source for `etalon::triads::flo_radiative`.
pub const WESL_TRIAD_FLO_RADIATIVE_SRC: &str = include_str!("flo_radiative.wesl");

/// First canonical catalog `opcode_u8` in `FLO-15..28` (`FLO-15 = 0x54`, `FLO-28 = 0x61`).
pub const FLO_RADIATIVE_BASE_OPCODE_U8: u32 = 84;

/// Ordered list of all 14 canopy radiative, cuticle, bark, cryptogam, fungi, and transport archetypes (`FLO-15..28`).
pub const FLO_RADIATIVE_ARCHETYPE_CODES: [&str; 14] = [
    "FLO-15", "FLO-16", "FLO-17", "FLO-18", "FLO-19", "FLO-20", "FLO-21", "FLO-22", "FLO-23",
    "FLO-24", "FLO-25", "FLO-26", "FLO-27", "FLO-28",
];

/// Stage 1 (`@compute @workgroup_size(64, 1, 1)`) entry point name.
pub const FLO_RADIATIVE_COMPUTE_ENTRY: &str = "cs_flo_radiative_dispatch";

/// Stage 2 (3-vertex fullscreen triangle `@vertex`) entry point name.
pub const FLO_RADIATIVE_VERTEX_ENTRY: &str = "vs_flo_radiative_fullscreen";

/// Stage 3 (`@fragment` analytical AA + IGN present) entry point name.
pub const FLO_RADIATIVE_FRAGMENT_ENTRY: &str = "fs_flo_radiative_present";

/// Composite selector evaluating all 14 `FLO-15..28` archetypes across lanes and spatial domains.
pub const FLO_RADIATIVE_ARCHETYPE_ALL_COMPOSITE: u32 = 14;

/// Protected Sanctuary field-record flag bit (`dispatch_flags[3]` bit 0).
pub const FLO_RADIATIVE_SANCTUARY_PROTECTED_FLAG: u32 = 1u32 << 0;

/// Explicit local authorization bit (`dispatch_flags[3]` bit 1).
pub const FLO_RADIATIVE_SANCTUARY_LOCAL_GRANT_FLAG: u32 = 1u32 << 1;

/// Canonical metadata record for each `FLO-15..28` archetype dispatched by the triad.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct FloRadiativeArchetypeSpec {
    pub local_index: u8,
    pub opcode_u8: u8,
    pub code: &'static str,
    pub canonical_spec_name: &'static str,
    pub domain_kernel_fn: &'static str,
    pub l0_l6_mask: u8,
    pub requires_sanctuary_gate: bool,
}

/// Full metadata table for `FLO-15..28` synchronized with `wesl_domains::archetype_table` and `catalog`.
pub const FLO_RADIATIVE_ARCHETYPE_SPECS: [FloRadiativeArchetypeSpec; 14] = [
    FloRadiativeArchetypeSpec {
        local_index: 0,
        opcode_u8: 0x54,
        code: "FLO-15",
        canonical_spec_name: "etalon.flora.pyrolysis_bark_char_epicormic_resprout",
        domain_kernel_fn: "flo15_pyrolysis_bark_insulation_epicormic",
        l0_l6_mask: STRATUM_L3_MOLECULAR_CHEMICAL_KINETICS
            | STRATUM_L4_CELLULAR_TISSUE_MORPHOGENESIS,
        requires_sanctuary_gate: false,
    },
    FloRadiativeArchetypeSpec {
        local_index: 1,
        opcode_u8: 0x55,
        code: "FLO-16",
        canonical_spec_name: "etalon.flora.canopy_cdag_to_surf_gaussian_cut",
        domain_kernel_fn: "flo16_canopy_cdag_to_surf_blend",
        l0_l6_mask: STRATUM_L4_CELLULAR_TISSUE_MORPHOGENESIS,
        requires_sanctuary_gate: false,
    },
    FloRadiativeArchetypeSpec {
        local_index: 2,
        opcode_u8: 0x56,
        code: "FLO-17",
        canonical_spec_name: "etalon.flora.canopy_impo_v2_octahedral_forest",
        domain_kernel_fn: "flo17_impo_v2_hemi_octa_encode",
        l0_l6_mask: STRATUM_L4_CELLULAR_TISSUE_MORPHOGENESIS,
        requires_sanctuary_gate: false,
    },
    FloRadiativeArchetypeSpec {
        local_index: 3,
        opcode_u8: 0x57,
        code: "FLO-18",
        canonical_spec_name: "etalon.flora.herbaceous_meadow_blade_instancer",
        domain_kernel_fn: "flo18_meadow_blade_honami_gust",
        l0_l6_mask: STRATUM_L4_CELLULAR_TISSUE_MORPHOGENESIS,
        requires_sanctuary_gate: false,
    },
    FloRadiativeArchetypeSpec {
        local_index: 4,
        opcode_u8: 0x58,
        code: "FLO-19",
        canonical_spec_name: "etalon.flora.canopy_spectral_transmittance_shadow",
        domain_kernel_fn: "flo19_canopy_sunfleck_spectral_shadow4",
        l0_l6_mask: STRATUM_L4_CELLULAR_TISSUE_MORPHOGENESIS,
        requires_sanctuary_gate: false,
    },
    FloRadiativeArchetypeSpec {
        local_index: 5,
        opcode_u8: 0x59,
        code: "FLO-20",
        canonical_spec_name: "etalon.flora.prospect_leaf_plate_spectral_bsdf",
        domain_kernel_fn: "flo20_prospect_leaf_refl_trans4",
        l0_l6_mask: STRATUM_L4_CELLULAR_TISSUE_MORPHOGENESIS,
        requires_sanctuary_gate: false,
    },
    FloRadiativeArchetypeSpec {
        local_index: 6,
        opcode_u8: 0x5A,
        code: "FLO-21",
        canonical_spec_name: "etalon.flora.bark_rhytidome_exfoliation_relief",
        domain_kernel_fn: "flo21_bark_rhytidome_ribbon_curl",
        l0_l6_mask: STRATUM_L4_CELLULAR_TISSUE_MORPHOGENESIS,
        requires_sanctuary_gate: false,
    },
    FloRadiativeArchetypeSpec {
        local_index: 7,
        opcode_u8: 0x5B,
        code: "FLO-22",
        canonical_spec_name: "etalon.flora.floral_petal_conical_cell_velvet",
        domain_kernel_fn: "flo22_petal_conical_epidermal_velvet",
        l0_l6_mask: STRATUM_L4_CELLULAR_TISSUE_MORPHOGENESIS,
        requires_sanctuary_gate: false,
    },
    FloRadiativeArchetypeSpec {
        local_index: 8,
        opcode_u8: 0x5C,
        code: "FLO-23",
        canonical_spec_name: "etalon.flora.bryophyte_moss_lichen_crust_shell",
        domain_kernel_fn: "flo23_bryophyte_poikilohydric_albedo4",
        l0_l6_mask: STRATUM_L4_CELLULAR_TISSUE_MORPHOGENESIS,
        requires_sanctuary_gate: false,
    },
    FloRadiativeArchetypeSpec {
        local_index: 9,
        opcode_u8: 0x5D,
        code: "FLO-24",
        canonical_spec_name: "etalon.flora.basidiomycete_gill_spore_translucent",
        domain_kernel_fn: "flo24_basidiomycete_lamellae_biolum4",
        l0_l6_mask: STRATUM_L4_CELLULAR_TISSUE_MORPHOGENESIS,
        requires_sanctuary_gate: false,
    },
    FloRadiativeArchetypeSpec {
        local_index: 10,
        opcode_u8: 0x5E,
        code: "FLO-25",
        canonical_spec_name: "etalon.flora.aquatic_kelp_seagrass_buoyancy_bsdf",
        domain_kernel_fn: "flo25_kelp_pneumatocyst_buoyancy_sway",
        l0_l6_mask: STRATUM_L5_ECOLOGICAL_GEOMORPHIC_PLANETARY,
        requires_sanctuary_gate: false,
    },
    FloRadiativeArchetypeSpec {
        local_index: 11,
        opcode_u8: 0x5F,
        code: "FLO-26",
        canonical_spec_name: "etalon.flora.epicuticular_dewdrop_rain_meniscus",
        domain_kernel_fn: "flo26_epicuticular_contact_angle_meniscus",
        l0_l6_mask: STRATUM_L4_CELLULAR_TISSUE_MORPHOGENESIS,
        requires_sanctuary_gate: false,
    },
    FloRadiativeArchetypeSpec {
        local_index: 12,
        opcode_u8: 0x60,
        code: "FLO-27",
        canonical_spec_name: "etalon.flora.pollen_nectar_resin_kino_exudate",
        domain_kernel_fn: "flo27_kino_resin_amber_absorption4",
        l0_l6_mask: STRATUM_L3_MOLECULAR_CHEMICAL_KINETICS
            | STRATUM_L4_CELLULAR_TISSUE_MORPHOGENESIS,
        requires_sanctuary_gate: false,
    },
    FloRadiativeArchetypeSpec {
        local_index: 13,
        opcode_u8: 0x61,
        code: "FLO-28",
        canonical_spec_name: "etalon.flora.forest_stand_agb_shannon_lens",
        domain_kernel_fn: "flo28_forest_agb_shannon_diversity",
        l0_l6_mask: STRATUM_L5_ECOLOGICAL_GEOMORPHIC_PLANETARY,
        requires_sanctuary_gate: false,
    },
];

/// 176-byte (`11 x vec4`) 16-byte-aligned Rust POD mirror of
/// `etalon::triads::flo_radiative::FloRadiativeTriadUniforms`.
///
/// Strictly composed of 16-byte `vec4` lanes (`[f32; 4]` / `[u32; 4]`) with zero unpadded `vec3`
/// alignment traps across WGSL, SPIR-V `std140`/`std430`, and WebGL2 GLSL ES 3.00 UBOs.
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct FloRadiativeTriadUniforms {
    /// `[viewport_width_px, viewport_height_px, frame_index, dither_gain]`
    pub resolution_frame_dither: [f32; 4],
    /// `[time_s, exposure_ev, oklab_contrast, oklab_chroma]`
    pub time_exposure_grade: [f32; 4],
    /// `[sun_dir_x, sun_dir_y, sun_dir_z, solar_irradiance_scale]`
    pub sun_dir_irradiance: [f32; 4],
    /// `[cam_x, cam_y, cam_z, canopy_screen_px]`
    pub cam_pos_lod_px: [f32; 4],
    /// `[chl_ug_cm2, car_ug_cm2, ant_ug_cm2, ewt_cm]`
    pub prospect_pigments: [f32; 4],
    /// `[lma_g_cm2, mesophyll_n, wax_roughness, sif_quantum_yield]`
    pub cuticle_sif_params: [f32; 4],
    /// `[wind_x_ms, wind_z_ms, canopy_gap_fraction, clumping_omega]`
    pub canopy_wind_gap: [f32; 4],
    /// `[fire_surface_temp_k, bark_thick_cm, fire_duration_s, petal_cone_aspect]`
    pub pyrolysis_bark_petal: [f32; 4],
    /// `[bryophyte_hydration01, fungal_luciferin_flux, spore_density_conc, dew_contact_deg]`
    pub crypto_fungi_transport: [f32; 4],
    /// `[dbh_cm, tree_height_m, wood_rho_gcm3, species_shannon_p]`
    pub stand_allometry_params: [f32; 4],
    /// `[archetype_selector_0_14, lens_mode_0_7, tonemap_epistemic_mask, sanctuary_atom_flags]`
    pub dispatch_flags: [u32; 4],
}

const _: () = assert!(core::mem::size_of::<FloRadiativeTriadUniforms>() == 176);
const _: () = assert!(core::mem::align_of::<FloRadiativeTriadUniforms>() == 16);

impl CanonicalAbiStruct for FloRadiativeTriadUniforms {
    const WGSL_NAME: &'static str = "FloRadiativeTriadUniforms";
    const EXPECTED_SIZE: usize = 176;
    const EXPECTED_ALIGN: usize = 16;
}

impl Default for FloRadiativeTriadUniforms {
    fn default() -> Self {
        Self::from_viewport(1280.0, 720.0)
    }
}

impl FloRadiativeTriadUniforms {
    /// Constructs calibrated radiative canopy, PROSPECT-D, cuticle, bark, bryophyte, and fungal defaults.
    pub fn from_viewport(width_px: f32, height_px: f32) -> Self {
        let w = width_px.max(1.0);
        let h = height_px.max(1.0);
        Self {
            resolution_frame_dither: [w, h, 0.0, 0.85],
            time_exposure_grade: [0.0, 0.0, 1.04, 1.06],
            sun_dir_irradiance: [0.42, 0.78, 0.45, 1.25],
            cam_pos_lod_px: [0.0, 0.2, 2.4, 84.0],
            prospect_pigments: [42.0, 9.5, 1.8, 0.015],
            cuticle_sif_params: [0.0085, 1.65, 0.22, 0.045],
            canopy_wind_gap: [3.2, 1.4, 0.28, 0.78],
            pyrolysis_bark_petal: [580.0, 2.4, 45.0, 1.85],
            crypto_fungi_transport: [0.68, 0.42, 0.55, 142.0],
            stand_allometry_params: [48.0, 26.5, 0.68, 0.28],
            dispatch_flags: [FLO_RADIATIVE_ARCHETYPE_ALL_COMPOSITE, 0, 0, 0],
        }
    }

    /// Updates viewport width and height in pixels.
    pub fn set_viewport(&mut self, width_px: f32, height_px: f32) {
        self.resolution_frame_dither[0] = width_px.max(1.0);
        self.resolution_frame_dither[1] = height_px.max(1.0);
    }

    /// Selects a single archetype (`0..=13` for `FLO-15..28`) or composite (`14`).
    pub fn with_archetype(mut self, selector: u32) -> Self {
        self.dispatch_flags[0] = selector.min(FLO_RADIATIVE_ARCHETYPE_ALL_COMPOSITE);
        self
    }

    /// Selects the active diagnostic / observer standpoint lens (`0..=7`).
    pub fn with_lens_mode(mut self, lens_mode: u32) -> Self {
        self.dispatch_flags[1] = lens_mode.min(7);
        self
    }

    /// Configures protected Sanctuary and local authorization bits in `dispatch_flags[3]`.
    pub fn with_sanctuary_gate(mut self, protected: bool, local_grant: bool) -> Self {
        let mut flags = self.dispatch_flags[3]
            & !(FLO_RADIATIVE_SANCTUARY_PROTECTED_FLAG | FLO_RADIATIVE_SANCTUARY_LOCAL_GRANT_FLAG);
        if protected {
            flags |= FLO_RADIATIVE_SANCTUARY_PROTECTED_FLAG;
        }
        if local_grant {
            flags |= FLO_RADIATIVE_SANCTUARY_LOCAL_GRANT_FLAG;
        }
        self.dispatch_flags[3] = flags;
        self
    }
}

/// Registers `etalon::triads::flo_radiative` inside an existing [`WeslModuleRegistry`].
pub fn register_flo_radiative_triad(registry: &mut WeslModuleRegistry) -> Result<(), WeslError> {
    registry.register_or_replace(
        WESL_TRIAD_FLO_RADIATIVE_MODULE,
        WESL_TRIAD_FLO_RADIATIVE_SRC,
    )
}

/// Links `etalon::triads::flo_radiative` with `etalon::anvil::overrides`, `etalon::std::*`,
/// and `etalon::domain::flora`.
pub fn link_flo_radiative_triad(
    flags: &BTreeMap<String, bool>,
) -> Result<LinkedWeslShader, WeslError> {
    let mut registry = WeslModuleRegistry::new();
    register_etalon_domain_modules(&mut registry)?;
    register_flo_radiative_triad(&mut registry)?;
    registry.link(WESL_TRIAD_FLO_RADIATIVE_MODULE, flags)
}

/// Verifies [`FloRadiativeTriadUniforms`] (176B), [`M64ConstitutiveAtom`] (64B), and
/// [`Emf64WaveAtom`] (64B) Rust POD layouts against the linked WGSL layout computed by Prism.
#[cfg(feature = "prism-validate")]
pub fn verify_flo_radiative_layouts() -> Result<Vec<VerifiedStructLayout>, LayoutMismatchError> {
    let linked = link_flo_radiative_triad(&BTreeMap::new())
        .map_err(|err| LayoutMismatchError::WgslParse(err.to_string()))?;
    let wgsl = &linked.wgsl;

    let mut verified = Vec::with_capacity(3);
    verified.push(verify_wgsl_struct_layout(
        wgsl,
        "FloRadiativeTriadUniforms",
        size_of::<FloRadiativeTriadUniforms>(),
        align_of::<FloRadiativeTriadUniforms>(),
        &[
            (
                "resolution_frame_dither",
                offset_of!(FloRadiativeTriadUniforms, resolution_frame_dither),
            ),
            (
                "time_exposure_grade",
                offset_of!(FloRadiativeTriadUniforms, time_exposure_grade),
            ),
            (
                "sun_dir_irradiance",
                offset_of!(FloRadiativeTriadUniforms, sun_dir_irradiance),
            ),
            (
                "cam_pos_lod_px",
                offset_of!(FloRadiativeTriadUniforms, cam_pos_lod_px),
            ),
            (
                "prospect_pigments",
                offset_of!(FloRadiativeTriadUniforms, prospect_pigments),
            ),
            (
                "cuticle_sif_params",
                offset_of!(FloRadiativeTriadUniforms, cuticle_sif_params),
            ),
            (
                "canopy_wind_gap",
                offset_of!(FloRadiativeTriadUniforms, canopy_wind_gap),
            ),
            (
                "pyrolysis_bark_petal",
                offset_of!(FloRadiativeTriadUniforms, pyrolysis_bark_petal),
            ),
            (
                "crypto_fungi_transport",
                offset_of!(FloRadiativeTriadUniforms, crypto_fungi_transport),
            ),
            (
                "stand_allometry_params",
                offset_of!(FloRadiativeTriadUniforms, stand_allometry_params),
            ),
            (
                "dispatch_flags",
                offset_of!(FloRadiativeTriadUniforms, dispatch_flags),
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

/// Links and specializes `etalon::triads::flo_radiative` for a target [`AnvilPipelineOverrides`] profile.
#[cfg(feature = "prism-validate")]
pub fn specialize_flo_radiative_for_anvil(
    overrides: &AnvilPipelineOverrides,
    flags: &BTreeMap<String, bool>,
) -> Result<SpecializedAnvilOutputs, WeslError> {
    let linked = link_flo_radiative_triad(flags)?;
    specialize_wesl_for_anvil(&linked.wgsl, overrides)
}

/// CPU physical oracle matching `flo_rad_eval_prospect_bsdf` passive energy conservation (`R + T <= 1.0`).
pub fn evaluate_prospect_d_passivity_cpu(
    lambda_nm: f32,
    chl_ug_cm2: f32,
    car_ug_cm2: f32,
    ant_ug_cm2: f32,
    ewt_cm: f32,
    lma_g_cm2: f32,
    mesophyll_n: f32,
) -> (f32, f32) {
    let d_chl_b = (lambda_nm - 445.0) * 0.028;
    let d_chl_r = (lambda_nm - 672.0) * 0.042;
    let d_car = (lambda_nm - 465.0) * 0.032;
    let d_ant = (lambda_nm - 538.0) * 0.036;
    let d_nir_oh = (lambda_nm - 970.0) * 0.015;
    let d_swir_a = (lambda_nm - 1450.0) * 0.006;
    let d_swir_b = (lambda_nm - 1610.0) * 0.005;

    let g_chl = (-0.5 * d_chl_b * d_chl_b).exp() + (-0.5 * d_chl_r * d_chl_r).exp();
    let g_car = (-0.5 * d_car * d_car).exp();
    let g_ant = (-0.5 * d_ant * d_ant).exp();
    let g_h2o = (-0.5 * d_nir_oh * d_nir_oh).exp() * 0.18
        + (-0.5 * d_swir_a * d_swir_a).exp()
        + (-0.5 * d_swir_b * d_swir_b).exp() * 0.65;

    let k_slab = chl_ug_cm2.max(0.0) * 0.024 * g_chl
        + car_ug_cm2.max(0.0) * 0.032 * g_car
        + ant_ug_cm2.max(0.0) * 0.028 * g_ant
        + ewt_cm.max(0.0) * 28.0 * g_h2o
        + lma_g_cm2.max(0.0) * 4.5;
    let n = mesophyll_n.clamp(1.0, 3.5);
    let tau = (-(k_slab / n).clamp(0.002, 14.0)).exp();
    let r_int = (0.085 * n / (1.0 + 0.085 * (n - 1.0))).clamp(0.03, 0.48);
    let refl = (r_int * (1.0 + tau * tau * 0.82)).clamp(0.01, 0.54);
    let trans = ((1.0 - refl) * tau * 0.96).clamp(0.0, 0.99999 - refl);
    (refl, trans)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wesl_domains::catalog::canonical_256_archetype_catalog;

    #[test]
    fn flo_radiative_catalog_codes_specs_and_pod_roundtrip() {
        assert_eq!(FLO_RADIATIVE_ARCHETYPE_CODES.len(), 14);
        assert_eq!(FLO_RADIATIVE_ARCHETYPE_CODES[0], "FLO-15");
        assert_eq!(FLO_RADIATIVE_ARCHETYPE_CODES[13], "FLO-28");

        let catalog = canonical_256_archetype_catalog();
        for (idx, spec) in FLO_RADIATIVE_ARCHETYPE_SPECS.iter().enumerate() {
            let expected = format!("FLO-{}", 15 + idx);
            assert_eq!(spec.local_index as usize, idx);
            assert_eq!(spec.code, FLO_RADIATIVE_ARCHETYPE_CODES[idx]);
            assert_eq!(spec.code, expected);

            let cat_entry = &catalog[FLO_RADIATIVE_BASE_OPCODE_U8 as usize + idx];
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
                WESL_TRIAD_FLO_RADIATIVE_SRC.contains(cat_entry.wesl_kernel_fn),
                "triad source must invoke `{}` for `{}`",
                cat_entry.wesl_kernel_fn,
                spec.code
            );
        }

        assert_eq!(core::mem::size_of::<FloRadiativeTriadUniforms>(), 176);
        assert_eq!(core::mem::align_of::<FloRadiativeTriadUniforms>(), 16);

        let mut u = FloRadiativeTriadUniforms::from_viewport(1920.0, 1080.0)
            .with_archetype(5)
            .with_lens_mode(2)
            .with_sanctuary_gate(true, false);
        u.set_viewport(2560.0, 1440.0);
        let bytes = u.as_abi_bytes();
        assert_eq!(bytes.len(), 176);
        assert_eq!(*bytemuck::from_bytes::<FloRadiativeTriadUniforms>(bytes), u);
        assert_eq!(u.resolution_frame_dither[0], 2560.0);
        assert_eq!(u.resolution_frame_dither[1], 1440.0);
        assert_eq!(u.dispatch_flags[0], 5);
        assert_eq!(u.dispatch_flags[1], 2);
        assert_eq!(
            u.dispatch_flags[3] & FLO_RADIATIVE_SANCTUARY_PROTECTED_FLAG,
            FLO_RADIATIVE_SANCTUARY_PROTECTED_FLAG
        );

        // Verify PROSPECT-D energy passivity across 400..2200 nm.
        for step in 0..=36 {
            let wl = 400.0 + (step as f32) * 50.0;
            let (r, t) = evaluate_prospect_d_passivity_cpu(wl, 42.0, 9.5, 1.8, 0.015, 0.0085, 1.65);
            assert!(r >= 0.0 && t >= 0.0 && (r + t) <= 1.0 - 1.0e-6);
        }
    }

    #[cfg(feature = "prism-validate")]
    #[test]
    fn flo_radiative_prism_struct_layouts_and_multi_backend_validate() {
        use crate::wesl_linker::{validate_linked_multi_backend, MultiBackendValidationConfig};

        let verified = verify_flo_radiative_layouts()
            .expect("flo_radiative WGSL structs must match Rust POD layouts");
        assert_eq!(verified.len(), 3);

        assert_eq!(verified[0].struct_name, "FloRadiativeTriadUniforms");
        assert_eq!(verified[0].size, 176);
        assert_eq!(verified[0].align, 16);
        assert_eq!(
            verified[0]
                .fields
                .iter()
                .map(|f| f.offset)
                .collect::<Vec<_>>(),
            vec![0, 16, 32, 48, 64, 80, 96, 112, 128, 144, 160]
        );
        assert_eq!(verified[1].struct_name, "M64ConstitutiveAtom");
        assert_eq!(verified[1].size, 64);
        assert_eq!(verified[2].struct_name, "Emf64WaveAtom");
        assert_eq!(verified[2].size, 64);

        let linked = link_flo_radiative_triad(&BTreeMap::new())
            .expect("etalon::triads::flo_radiative must link cleanly");
        assert!(!linked.wgsl.contains("import "));

        let report =
            validate_linked_multi_backend(&linked.wgsl, &MultiBackendValidationConfig::default())
                .expect("flo_radiative triad must validate across WGSL, SPIR-V, and GLSL ES 3.00");
        assert_eq!(
            report.entry_points,
            vec![
                FLO_RADIATIVE_COMPUTE_ENTRY,
                FLO_RADIATIVE_FRAGMENT_ENTRY,
                FLO_RADIATIVE_VERTEX_ENTRY,
            ]
        );
        assert_eq!(report.binding_count, 4);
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
                .any(|s| s.entry_point == FLO_RADIATIVE_FRAGMENT_ENTRY
                    && s.source.contains("usampler2D")),
            "GLSL ES 3.00 fragment shader must lower readonly storage buffers to usampler2D"
        );
    }

    #[cfg(feature = "prism-validate")]
    #[test]
    fn flo_radiative_specializes_across_h0_h3_h5_with_glsl_es300() {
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

        let out_h0 = specialize_flo_radiative_for_anvil(&h0, &flags)
            .expect("H0 specialization including GLSL ES 3.00 must succeed");
        let out_h3 = specialize_flo_radiative_for_anvil(&h3, &flags)
            .expect("H3 specialization must succeed");
        let out_h5 = specialize_flo_radiative_for_anvil(&h5, &flags)
            .expect("H5 specialization must succeed");

        let expected_entries = vec![
            FLO_RADIATIVE_COMPUTE_ENTRY.to_string(),
            FLO_RADIATIVE_FRAGMENT_ENTRY.to_string(),
            FLO_RADIATIVE_VERTEX_ENTRY.to_string(),
        ];
        let all = [&out_h0, &out_h3, &out_h5];
        for out in all {
            assert_eq!(out.spirv_words.first().copied(), Some(0x0723_0203));
            assert_eq!(out.entry_points, expected_entries);
            assert_eq!(out.pipeline_constants.len(), 18);
            assert_eq!(out.applied_override_keys.len(), 18);
            for name in ANVIL_OVERRIDE_NAMES {
                assert!(out.pipeline_constants.contains_key(name));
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
            .find(|ep| ep.entry_point == FLO_RADIATIVE_FRAGMENT_ENTRY)
            .expect("H0 GLSL ES 3.00 must contain fs_flo_radiative_present");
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
            specialize_flo_radiative_for_anvil(&h0, &flags).expect("H0 repeat specialization");
        assert_eq!(out_h0, out_h0_repeat);
    }
}
