//! SOTA Three-Stage GPU Kernel Triad (`etalon::triads::cos_planetary`) covering 100% of
//! `COS-01..12` (Morton-Octree Barnes-Hut/FMM Symplectic KDK Astrodynamics, CR3BP Lagrange
//! Manifolds, Hapke Planetary Regolith, Planetary Ring Scattering, Jovian Zonal Bands,
//! Cometary Coma/Tails, Dipole/Auroral Magnetospheres, Stellar Photosphere Granulation &
//! Limb-Darkening, Coronal MHD Loops/Solar Wind, Gaia 3D Starfield PSF, Constellation
//! Geodesics & Exoplanet Transit Transmission Spectroscopy).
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
    STRATUM_L2_SOFT_BODY_FLUID_CONTINUUM, STRATUM_L5_ECOLOGICAL_GEOMORPHIC_PLANETARY,
};
use crate::wesl_domains::register_etalon_domain_modules;
use crate::wesl_linker::{LinkedWeslShader, WeslError, WeslModuleRegistry};
use crate::wesl_stdlib::abi_compat::CanonicalAbiStruct;
#[cfg(feature = "prism-validate")]
use crate::wesl_stdlib::anvil_bridge::{specialize_wesl_for_anvil, SpecializedAnvilOutputs};
#[cfg(feature = "prism-validate")]
use crate::wesl_stdlib::host_types::{Emf64WaveAtom, M64ConstitutiveAtom};

/// Canonical WESL module path for [`WESL_TRIAD_COS_PLANETARY_SRC`].
pub const WESL_TRIAD_COS_PLANETARY_MODULE: &str = "etalon::triads::cos_planetary";

/// Raw WESL source for `etalon::triads::cos_planetary`.
pub const WESL_TRIAD_COS_PLANETARY_SRC: &str = include_str!("cos_planetary.wesl");

/// First canonical catalog `opcode_u8` in `COS-01..12` (`COS-01 = 0x82 = 130`, `COS-12 = 0x8D = 141`).
pub const COS_PLANETARY_BASE_OPCODE_U8: u32 = 130;

/// Ordered list of all 12 astrodynamics, planetary regolith/rings/magnetosphere, and stellar
/// photosphere/corona archetype codes covered by this triad.
pub const COS_PLANETARY_ARCHETYPE_CODES: [&str; 12] = [
    "COS-01", "COS-02", "COS-03", "COS-04", "COS-05", "COS-06", "COS-07", "COS-08", "COS-09",
    "COS-10", "COS-11", "COS-12",
];

/// Sorted `@compute @workgroup_size(64, 1, 1)` entry points forming the three-stage triad.
pub const COS_PLANETARY_TRIAD_ENTRY_POINTS: [&str; 3] = [
    "cs_cos_planetary_stage0_gather",
    "cs_cos_planetary_stage1_solve",
    "cs_cos_planetary_stage2_spectral",
];

/// Interpret `dispatch_meta[0]` as a local `0..=11` COS index instead of canonical `130..=141`.
pub const COS_DISPATCH_FLAG_LOCAL_OPCODE_0_11: u32 = 1u32 << 0;

/// Override uniform opcode per-atom using `(atom.epistemic_flags >> 16) & 0xFF`.
pub const COS_DISPATCH_FLAG_PER_ATOM_OPCODE: u32 = 1u32 << 1;

/// Force 4th-order symplectic Yoshida composition for `COS-01` KDK steps across all profiles.
pub const COS_DISPATCH_FLAG_YOSHIDA_4TH_ORDER: u32 = 1u32 << 3;

/// Write the Neumaier/Kulisch compensated tile total Hamiltonian invariant into `thermo_optics_fields.w`.
pub const COS_DISPATCH_FLAG_EMIT_KULISCH_HAMILTONIAN: u32 = 1u32 << 4;

/// Compute stage within the `etalon::triads::cos_planetary` GPU kernel triad.
#[repr(u32)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CosPlanetaryTriadStage {
    Stage0Gather = 0,
    Stage1Solve = 1,
    Stage2SpectralEmit = 2,
}

impl CosPlanetaryTriadStage {
    /// Returns the WGSL `@compute` entry-point name for this triad stage.
    #[inline]
    pub const fn entry_point(self) -> &'static str {
        match self {
            Self::Stage0Gather => "cs_cos_planetary_stage0_gather",
            Self::Stage1Solve => "cs_cos_planetary_stage1_solve",
            Self::Stage2SpectralEmit => "cs_cos_planetary_stage2_spectral",
        }
    }
}

/// Canonical metadata record for each of the 12 `COS-01..12` archetypes dispatched by the triad.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CosPlanetaryArchetypeSpec {
    pub local_index: u8,
    pub opcode_u8: u8,
    pub code: &'static str,
    pub canonical_spec_name: &'static str,
    pub domain_kernel_fn: &'static str,
    pub l0_l6_mask: u8,
    pub requires_sanctuary_gate: bool,
}

/// Full metadata table for `COS-01..12` synchronized with `wesl_domains::archetype_table` and `catalog`.
pub const COS_PLANETARY_ARCHETYPE_SPECS: [CosPlanetaryArchetypeSpec; 12] = [
    CosPlanetaryArchetypeSpec {
        local_index: 0,
        opcode_u8: 0x82,
        code: "COS-01",
        canonical_spec_name: "etalon.cosmos.symplectic_nbody_barnes_hut_fmm",
        domain_kernel_fn: "cos01_symplectic_kdk_step",
        l0_l6_mask: STRATUM_L1_RIGID_ARTICULATED_KINETICS,
        requires_sanctuary_gate: false,
    },
    CosPlanetaryArchetypeSpec {
        local_index: 1,
        opcode_u8: 0x83,
        code: "COS-02",
        canonical_spec_name: "etalon.cosmos.cr3bp_lagrange_manifold_tubes",
        domain_kernel_fn: "cos02_cr3bp_jacobi_potential",
        l0_l6_mask: STRATUM_L1_RIGID_ARTICULATED_KINETICS,
        requires_sanctuary_gate: false,
    },
    CosPlanetaryArchetypeSpec {
        local_index: 2,
        opcode_u8: 0x84,
        code: "COS-03",
        canonical_spec_name: "etalon.cosmos.airless_regolith_hapke_opposition",
        domain_kernel_fn: "cos03_airless_lommel_seeliger_surge",
        l0_l6_mask: STRATUM_L1_RIGID_ARTICULATED_KINETICS,
        requires_sanctuary_gate: false,
    },
    CosPlanetaryArchetypeSpec {
        local_index: 3,
        opcode_u8: 0x85,
        code: "COS-04",
        canonical_spec_name: "etalon.cosmos.planetary_ring_mie_wakes_raymarch",
        domain_kernel_fn: "cos04_planetary_ring_optical_depth",
        l0_l6_mask: STRATUM_L1_RIGID_ARTICULATED_KINETICS,
        requires_sanctuary_gate: false,
    },
    CosPlanetaryArchetypeSpec {
        local_index: 4,
        opcode_u8: 0x86,
        code: "COS-05",
        canonical_spec_name: "etalon.cosmos.jovian_banded_zonal_vortex_atmo",
        domain_kernel_fn: "cos05_jovian_zonal_methane_band4",
        l0_l6_mask: STRATUM_L2_SOFT_BODY_FLUID_CONTINUUM,
        requires_sanctuary_gate: false,
    },
    CosPlanetaryArchetypeSpec {
        local_index: 5,
        opcode_u8: 0x87,
        code: "COS-06",
        canonical_spec_name: "etalon.cosmos.cometary_coma_dust_ion_tail",
        domain_kernel_fn: "cos06_cometary_dust_ion_tail4",
        l0_l6_mask: STRATUM_L2_SOFT_BODY_FLUID_CONTINUUM,
        requires_sanctuary_gate: false,
    },
    CosPlanetaryArchetypeSpec {
        local_index: 6,
        opcode_u8: 0x88,
        code: "COS-07",
        canonical_spec_name: "etalon.cosmos.magnetosphere_aurora_curtain_emf",
        domain_kernel_fn: "cos07_hapke_regolith_emf4",
        l0_l6_mask: STRATUM_L0_CONTINUUM_FIELD,
        requires_sanctuary_gate: false,
    },
    CosPlanetaryArchetypeSpec {
        local_index: 7,
        opcode_u8: 0x89,
        code: "COS-08",
        canonical_spec_name: "etalon.cosmos.stellar_photosphere_granulation_limb",
        domain_kernel_fn: "cos08_stellar_eddington_limb_darkening4",
        l0_l6_mask: STRATUM_L0_CONTINUUM_FIELD,
        requires_sanctuary_gate: false,
    },
    CosPlanetaryArchetypeSpec {
        local_index: 8,
        opcode_u8: 0x8A,
        code: "COS-09",
        canonical_spec_name: "etalon.cosmos.coronal_mhd_prominence_cme_emf",
        domain_kernel_fn: "cos09_aurora_forbidden_lines_emf4",
        l0_l6_mask: STRATUM_L0_CONTINUUM_FIELD,
        requires_sanctuary_gate: false,
    },
    CosPlanetaryArchetypeSpec {
        local_index: 9,
        opcode_u8: 0x8B,
        code: "COS-10",
        canonical_spec_name: "etalon.cosmos.gaia_3d_parsec_starfield_surfels",
        domain_kernel_fn: "cos10_gaia_parsec_airy_star_psf",
        l0_l6_mask: STRATUM_L5_ECOLOGICAL_GEOMORPHIC_PLANETARY,
        requires_sanctuary_gate: false,
    },
    CosPlanetaryArchetypeSpec {
        local_index: 10,
        opcode_u8: 0x8C,
        code: "COS-11",
        canonical_spec_name: "etalon.cosmos.pluralistic_constellation_sky_lore",
        domain_kernel_fn: "cos11_constellation_geodesic_arc_aa",
        l0_l6_mask: STRATUM_L5_ECOLOGICAL_GEOMORPHIC_PLANETARY,
        requires_sanctuary_gate: false,
    },
    CosPlanetaryArchetypeSpec {
        local_index: 11,
        opcode_u8: 0x8D,
        code: "COS-12",
        canonical_spec_name: "etalon.cosmos.exoplanet_transit_transmission_emf",
        domain_kernel_fn: "cos12_exoplanet_transit_depth4",
        l0_l6_mask: STRATUM_L0_CONTINUUM_FIELD,
        requires_sanctuary_gate: false,
    },
];

/// 160-byte (`10 x vec4`) 16-byte-aligned Rust POD mirror of `CosPlanetaryTriadUniforms`.
///
/// Strictly composed of 16-byte `vec4` lanes (`[u32; 4]` / `[f32; 4]`) with zero unpadded `vec3`
/// alignment traps across WGSL, SPIR-V, and WebGL2 GLSL ES 3.00 UBOs.
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct CosPlanetaryTriadUniforms {
    /// `[archetype_opcode, requested_iterations, stage_hint_and_frame, dispatch_flags]`
    pub dispatch_meta: [u32; 4],
    /// `[element_count, grid_nx, grid_ny, prng_seed]`
    pub domain_counts_seed: [u32; 4],
    /// `[time_s, dt_s, grav_g_scaled, softening_eps_m]`
    pub nbody_time_grav: [f32; 4],
    /// `[mu_mass_ratio, domain_half_extent, bh_theta_override, manifold_eps]`
    pub cr3bp_fmm_params: [f32; 4],
    /// `[hapke_albedo01, hapke_surge_b0, hapke_width_h, ring_wave_freq]`
    pub regolith_ring_params: [f32; 4],
    /// `[jovian_jet_count, jovian_ch4_depth, comet_dist_au, comet_beta_rad_press]`
    pub atmo_comet_params: [f32; 4],
    /// `[dipole_moment_norm, solar_wind_ram_pa, aurora_precip_flux, aurora_alt_km]`
    pub magnetosphere_params: [f32; 4],
    /// `[stellar_teff_k, granule_contrast, corona_b_gauss, solar_wind_kms]`
    pub stellar_corona_params: [f32; 4],
    /// `[aperture_d_over_lambda, transit_rp_over_rs, transit_scale_height, impact_param_b]`
    pub gaia_transit_params: [f32; 4],
    /// `[sun_azim_rad, sun_elev_rad, phase_angle_rad, optical_gain]`
    pub spectral_observer_params: [f32; 4],
}

const _: () = assert!(core::mem::size_of::<CosPlanetaryTriadUniforms>() == 160);
const _: () = assert!(core::mem::align_of::<CosPlanetaryTriadUniforms>() == 16);

impl CanonicalAbiStruct for CosPlanetaryTriadUniforms {
    const WGSL_NAME: &'static str = "CosPlanetaryTriadUniforms";
    const EXPECTED_SIZE: usize = 160;
    const EXPECTED_ALIGN: usize = 16;
}

impl Default for CosPlanetaryTriadUniforms {
    fn default() -> Self {
        Self::for_opcode_stage(
            COS_PLANETARY_BASE_OPCODE_U8,
            CosPlanetaryTriadStage::Stage0Gather,
            64,
        )
    }
}

impl CosPlanetaryTriadUniforms {
    /// Constructs calibrated astrodynamics, planetary, and stellar triad uniforms for a canonical
    /// `COS-01..12` opcode (`130..=141`).
    pub fn for_opcode_stage(
        canonical_opcode_u8: u32,
        stage: CosPlanetaryTriadStage,
        element_count: u32,
    ) -> Self {
        let clamped_op = canonical_opcode_u8.clamp(
            COS_PLANETARY_BASE_OPCODE_U8,
            COS_PLANETARY_BASE_OPCODE_U8 + 11,
        );
        Self {
            dispatch_meta: [clamped_op, 0, stage as u32, 0],
            domain_counts_seed: [element_count, 8, 8, 0xC050_A719],
            nbody_time_grav: [0.0, 1.0 / 60.0, 3.986_004, 0.08],
            cr3bp_fmm_params: [0.012_15, 24.0, 0.0, 1.0e-4],
            regolith_ring_params: [0.34, 1.15, 0.065, 42.0],
            atmo_comet_params: [10.0, 0.85, 0.92, 0.45],
            magnetosphere_params: [2.4, 1.85, 1.4, 118.0],
            stellar_corona_params: [5778.0, 0.14, 12.0, 420.0],
            gaia_transit_params: [1200.0, 0.095, 0.0045, 0.32],
            spectral_observer_params: [0.65, 0.58, 0.24, 1.45],
        }
    }

    /// Constructs triad uniforms from an archetype code (`"COS-01"` .. `"COS-12"`).
    pub fn from_archetype_code(
        code: &str,
        stage: CosPlanetaryTriadStage,
        element_count: u32,
    ) -> Option<Self> {
        let idx = COS_PLANETARY_ARCHETYPE_CODES
            .iter()
            .position(|&c| c == code)?;
        Some(Self::for_opcode_stage(
            COS_PLANETARY_BASE_OPCODE_U8 + idx as u32,
            stage,
            element_count,
        ))
    }

    /// Configures N-body gravitational coupling (`gm`), softening length, and Barnes-Hut `theta`.
    pub fn with_nbody_gravity(
        mut self,
        gm_scaled: f32,
        softening_eps_m: f32,
        domain_half_extent: f32,
        bh_theta_override: f32,
    ) -> Self {
        self.nbody_time_grav[2] = gm_scaled.max(0.05);
        self.nbody_time_grav[3] = softening_eps_m.max(1.0e-3);
        self.cr3bp_fmm_params[1] = domain_half_extent.max(1.0);
        self.cr3bp_fmm_params[2] = bh_theta_override.max(0.0);
        self
    }

    /// Configures stellar photosphere effective temperature, granulation contrast, and coronal B-field.
    pub fn with_stellar_photosphere(
        mut self,
        teff_k: f32,
        granule_contrast: f32,
        corona_b_gauss: f32,
        solar_wind_kms: f32,
    ) -> Self {
        self.stellar_corona_params = [
            teff_k.clamp(2200.0, 35000.0),
            granule_contrast.clamp(0.01, 0.65),
            corona_b_gauss.max(0.1),
            solar_wind_kms.max(50.0),
        ];
        self
    }

    /// Updates the triad stage hint and temporal frame index packed in `dispatch_meta[2]`.
    #[inline]
    pub fn set_stage_and_frame(&mut self, stage: CosPlanetaryTriadStage, frame_index: u32) {
        self.dispatch_meta[2] = ((frame_index & 0x3FFF_FFFF) << 2) | (stage as u32 & 3);
    }

    /// Resolves the `0..=11` local index within `COS-01..12` for uniform dispatch.
    #[inline]
    pub fn archetype_local_index(&self) -> usize {
        if (self.dispatch_meta[3] & COS_DISPATCH_FLAG_LOCAL_OPCODE_0_11) != 0 {
            self.dispatch_meta[0].min(11) as usize
        } else {
            self.dispatch_meta[0]
                .clamp(
                    COS_PLANETARY_BASE_OPCODE_U8,
                    COS_PLANETARY_BASE_OPCODE_U8 + 11,
                )
                .saturating_sub(COS_PLANETARY_BASE_OPCODE_U8) as usize
        }
    }
}

/// 96-byte (`6 x vec4`) 16-byte-aligned Rust POD mirror of `CosPlanetaryStateAtom`.
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct CosPlanetaryStateAtom {
    /// `[x, y, z, mass_or_radius]`
    pub pos_mass: [f32; 4],
    /// `[vx, vy, vz, potential_or_jacobi]`
    pub vel_energy: [f32; 4],
    /// `[ax, ay, az, soft_eps_or_tau]`
    pub accel_force: [f32; 4],
    /// `[bx, by, bz, plasma_beta_or_flux]`
    pub mag_plasma_fields: [f32; 4],
    /// `[temp_k, optical_depth_or_granule, limb_mu_or_phase, conserved_energy_e]`
    pub thermo_optics_fields: [f32; 4],
    /// `[cos_local_idx_0_11, stage_mask, morton30_code, epistemic_tag]`
    pub morton_meta_u32: [u32; 4],
}

const _: () = assert!(core::mem::size_of::<CosPlanetaryStateAtom>() == 96);
const _: () = assert!(core::mem::align_of::<CosPlanetaryStateAtom>() == 16);

impl CanonicalAbiStruct for CosPlanetaryStateAtom {
    const WGSL_NAME: &'static str = "CosPlanetaryStateAtom";
    const EXPECTED_SIZE: usize = 96;
    const EXPECTED_ALIGN: usize = 16;
}

/// Registers `etalon::triads::cos_planetary` inside an existing [`WeslModuleRegistry`].
pub fn register_cos_planetary_triad(registry: &mut WeslModuleRegistry) -> Result<(), WeslError> {
    registry.register_or_replace(
        WESL_TRIAD_COS_PLANETARY_MODULE,
        WESL_TRIAD_COS_PLANETARY_SRC,
    )
}

/// Links `etalon::triads::cos_planetary` together with `etalon::anvil::overrides`,
/// `etalon::std::*`, and `etalon::domain::cosmos`.
pub fn link_cos_planetary_triad(
    flags: &BTreeMap<String, bool>,
) -> Result<LinkedWeslShader, WeslError> {
    let mut registry = WeslModuleRegistry::new();
    register_etalon_domain_modules(&mut registry)?;
    register_cos_planetary_triad(&mut registry)?;
    registry.link(WESL_TRIAD_COS_PLANETARY_MODULE, flags)
}

/// Verifies that `CosPlanetaryTriadUniforms` (160B), `CosPlanetaryStateAtom` (96B),
/// `M64ConstitutiveAtom` (64B), and `Emf64WaveAtom` (64B) match the linked WGSL layouts computed
/// by Prism's `Layouter`.
#[cfg(feature = "prism-validate")]
pub fn verify_cos_planetary_triad_layouts() -> Result<Vec<VerifiedStructLayout>, LayoutMismatchError>
{
    let linked = link_cos_planetary_triad(&BTreeMap::new())
        .map_err(|err| LayoutMismatchError::WgslParse(err.to_string()))?;
    let wgsl = &linked.wgsl;

    let mut verified = Vec::with_capacity(4);
    verified.push(verify_wgsl_struct_layout(
        wgsl,
        "CosPlanetaryTriadUniforms",
        size_of::<CosPlanetaryTriadUniforms>(),
        align_of::<CosPlanetaryTriadUniforms>(),
        &[
            (
                "dispatch_meta",
                offset_of!(CosPlanetaryTriadUniforms, dispatch_meta),
            ),
            (
                "domain_counts_seed",
                offset_of!(CosPlanetaryTriadUniforms, domain_counts_seed),
            ),
            (
                "nbody_time_grav",
                offset_of!(CosPlanetaryTriadUniforms, nbody_time_grav),
            ),
            (
                "cr3bp_fmm_params",
                offset_of!(CosPlanetaryTriadUniforms, cr3bp_fmm_params),
            ),
            (
                "regolith_ring_params",
                offset_of!(CosPlanetaryTriadUniforms, regolith_ring_params),
            ),
            (
                "atmo_comet_params",
                offset_of!(CosPlanetaryTriadUniforms, atmo_comet_params),
            ),
            (
                "magnetosphere_params",
                offset_of!(CosPlanetaryTriadUniforms, magnetosphere_params),
            ),
            (
                "stellar_corona_params",
                offset_of!(CosPlanetaryTriadUniforms, stellar_corona_params),
            ),
            (
                "gaia_transit_params",
                offset_of!(CosPlanetaryTriadUniforms, gaia_transit_params),
            ),
            (
                "spectral_observer_params",
                offset_of!(CosPlanetaryTriadUniforms, spectral_observer_params),
            ),
        ],
    )?);

    verified.push(verify_wgsl_struct_layout(
        wgsl,
        "CosPlanetaryStateAtom",
        size_of::<CosPlanetaryStateAtom>(),
        align_of::<CosPlanetaryStateAtom>(),
        &[
            ("pos_mass", offset_of!(CosPlanetaryStateAtom, pos_mass)),
            ("vel_energy", offset_of!(CosPlanetaryStateAtom, vel_energy)),
            (
                "accel_force",
                offset_of!(CosPlanetaryStateAtom, accel_force),
            ),
            (
                "mag_plasma_fields",
                offset_of!(CosPlanetaryStateAtom, mag_plasma_fields),
            ),
            (
                "thermo_optics_fields",
                offset_of!(CosPlanetaryStateAtom, thermo_optics_fields),
            ),
            (
                "morton_meta_u32",
                offset_of!(CosPlanetaryStateAtom, morton_meta_u32),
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

/// Links and specializes `etalon::triads::cos_planetary` for an [`AnvilPipelineOverrides`] target.
#[cfg(feature = "prism-validate")]
pub fn specialize_cos_planetary_triad_for_anvil(
    overrides: &AnvilPipelineOverrides,
    flags: &BTreeMap<String, bool>,
) -> Result<SpecializedAnvilOutputs, WeslError> {
    let linked = link_cos_planetary_triad(flags)?;
    specialize_wesl_for_anvil(&linked.wgsl, overrides)
}

/// CPU reference oracle matching `cos_expand_bits_10` + `cos_morton30_encode` (`COS-01`).
#[inline]
pub fn encode_morton30_cpu(x_q10: u32, y_q10: u32, z_q10: u32) -> u32 {
    let expand10 = |v_in: u32| -> u32 {
        let mut v = v_in & 0x3FF;
        v = (v | (v << 16)) & 0x0300_00FF;
        v = (v | (v << 8)) & 0x0300_F00F;
        v = (v | (v << 4)) & 0x030C_30C3;
        v = (v | (v << 2)) & 0x0924_9249;
        v
    };
    expand10(x_q10) | (expand10(y_q10) << 1) | (expand10(z_q10) << 2)
}

/// CPU reference oracle matching `cos01_symplectic_kdk_step` Hamiltonian energy drift over `steps` (`COS-01`).
pub fn evaluate_symplectic_kepler_kdk_energy_cpu(
    mut pos: [f64; 3],
    mut vel: [f64; 3],
    gm: f64,
    softening_eps2: f64,
    dt: f64,
    steps: usize,
) -> (f64, f64, f64) {
    let energy = |p: [f64; 3], v: [f64; 3]| -> f64 {
        let r = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2] + softening_eps2).sqrt();
        0.5 * (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]) - gm / r
    };
    let accel_fn = |p: [f64; 3]| -> [f64; 3] {
        let r2 = p[0] * p[0] + p[1] * p[1] + p[2] * p[2] + softening_eps2.max(1.0e-12);
        let inv_r = 1.0 / r2.sqrt();
        let f = -gm * inv_r * inv_r * inv_r;
        [p[0] * f, p[1] * f, p[2] * f]
    };

    let h0 = energy(pos, vel);
    let mut a = accel_fn(pos);
    let mut max_rel_drift = 0.0f64;
    for _ in 0..steps {
        let v_half = [
            vel[0] + 0.5 * dt * a[0],
            vel[1] + 0.5 * dt * a[1],
            vel[2] + 0.5 * dt * a[2],
        ];
        pos = [
            pos[0] + dt * v_half[0],
            pos[1] + dt * v_half[1],
            pos[2] + dt * v_half[2],
        ];
        a = accel_fn(pos);
        vel = [
            v_half[0] + 0.5 * dt * a[0],
            v_half[1] + 0.5 * dt * a[1],
            v_half[2] + 0.5 * dt * a[2],
        ];
        let h_now = energy(pos, vel);
        max_rel_drift = max_rel_drift.max(((h_now - h0) / h0.abs().max(1.0e-12)).abs());
    }
    (h0, energy(pos, vel), max_rel_drift)
}

/// CPU reference oracle matching `cos02_cr3bp_jacobi_potential` (`COS-02`).
pub fn evaluate_cr3bp_jacobi_constant_cpu(pos_rot: [f32; 3], vel_rot: [f32; 3], mu_in: f32) -> f32 {
    let mu = mu_in.clamp(1.0e-6, 0.5);
    let r1 = ((pos_rot[0] + mu).powi(2) + pos_rot[1] * pos_rot[1] + pos_rot[2] * pos_rot[2])
        .sqrt()
        .max(1.0e-4);
    let r2 =
        ((pos_rot[0] - (1.0 - mu)).powi(2) + pos_rot[1] * pos_rot[1] + pos_rot[2] * pos_rot[2])
            .sqrt()
            .max(1.0e-4);
    let omega =
        0.5 * (pos_rot[0] * pos_rot[0] + pos_rot[1] * pos_rot[1]) + (1.0 - mu) / r1 + mu / r2;
    let v2 = vel_rot[0] * vel_rot[0] + vel_rot[1] * vel_rot[1] + vel_rot[2] * vel_rot[2];
    2.0 * omega - v2
}

/// CPU reference oracle matching `cos07_hapke_regolith_emf4` (`COS-03` / `COS-07`).
pub fn evaluate_hapke_opposition_albedo_cpu(
    ssa: f32,
    cos_i: f32,
    cos_e: f32,
    phase_angle_rad: f32,
    surge_b0: f32,
    surge_width_h: f32,
) -> f32 {
    let mu0 = cos_i.max(1.0e-4);
    let mu = cos_e.max(1.0e-4);
    let b_opp = surge_b0
        / (1.0
            + (0.5 * phase_angle_rad.clamp(0.0, core::f32::consts::PI * 0.99)).tan()
                / surge_width_h.max(0.005));
    let p_phase = 1.0 + b_opp;
    let gamma = (1.0 - ssa).max(1.0e-5).sqrt();
    let h0 = (1.0 + 2.0 * mu0) / (1.0 + gamma * 2.0 * mu0);
    let he = (1.0 + 2.0 * mu) / (1.0 + gamma * 2.0 * mu);
    ((ssa / (4.0 * core::f32::consts::PI)) * (mu0 / (mu0 + mu)) * (p_phase + h0 * he - 1.0))
        .clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wesl_domains::catalog::canonical_256_archetype_catalog;

    #[test]
    fn cos_planetary_pod_layouts_opcodes_and_catalog_match() {
        assert_eq!(core::mem::size_of::<CosPlanetaryTriadUniforms>(), 160);
        assert_eq!(core::mem::align_of::<CosPlanetaryTriadUniforms>(), 16);
        assert_eq!(core::mem::size_of::<CosPlanetaryStateAtom>(), 96);
        assert_eq!(core::mem::align_of::<CosPlanetaryStateAtom>(), 16);

        assert_eq!(COS_PLANETARY_ARCHETYPE_CODES.len(), 12);
        assert_eq!(COS_PLANETARY_ARCHETYPE_CODES[0], "COS-01");
        assert_eq!(COS_PLANETARY_ARCHETYPE_CODES[11], "COS-12");

        let catalog = canonical_256_archetype_catalog();
        for (i, spec) in COS_PLANETARY_ARCHETYPE_SPECS.iter().enumerate() {
            assert_eq!(spec.local_index as usize, i);
            assert_eq!(spec.code, COS_PLANETARY_ARCHETYPE_CODES[i]);
            let cat_entry = &catalog[COS_PLANETARY_BASE_OPCODE_U8 as usize + i];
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
                WESL_TRIAD_COS_PLANETARY_SRC.contains(spec.domain_kernel_fn),
                "triad source must invoke `{}` for `{}`",
                spec.domain_kernel_fn,
                spec.code
            );

            let mut u = CosPlanetaryTriadUniforms::from_archetype_code(
                spec.code,
                CosPlanetaryTriadStage::Stage1Solve,
                256,
            )
            .expect("all COS-01..12 codes must resolve")
            .with_nbody_gravity(4.0, 0.05, 32.0, 0.45)
            .with_stellar_photosphere(5800.0, 0.16, 15.0, 450.0);
            assert_eq!(u.archetype_local_index(), i);
            u.set_stage_and_frame(CosPlanetaryTriadStage::Stage2SpectralEmit, 19);
            assert_eq!(u.dispatch_meta[2], (19 << 2) | 2);

            let bytes = u.as_abi_bytes();
            assert_eq!(bytes.len(), 160);
            assert_eq!(*bytemuck::from_bytes::<CosPlanetaryTriadUniforms>(bytes), u);
        }

        let st = CosPlanetaryStateAtom {
            pos_mass: [1.5, 0.25, -0.75, 2.0],
            vel_energy: [-0.4, 0.9, 0.1, -1.25],
            accel_force: [-0.6, -0.1, 0.3, 0.0025],
            mag_plasma_fields: [0.05, 0.85, -0.15, 0.42],
            thermo_optics_fields: [5778.0, 0.72, 0.88, -0.85],
            morton_meta_u32: [0, 3, encode_morton30_cpu(512, 600, 400), 1],
        };
        let st_bytes = st.as_abi_bytes();
        assert_eq!(st_bytes.len(), 96);
        assert_eq!(*bytemuck::from_bytes::<CosPlanetaryStateAtom>(st_bytes), st);
    }

    #[test]
    fn cos_planetary_cpu_morton_symplectic_cr3bp_and_hapke_invariants() {
        // 1. 30-bit Morton Z-order corner and octant prefix invariants
        assert_eq!(encode_morton30_cpu(0, 0, 0), 0);
        assert_eq!(encode_morton30_cpu(1023, 1023, 1023), 0x3FFF_FFFF);
        let m_lo = encode_morton30_cpu(200, 300, 100);
        let m_hi = encode_morton30_cpu(900, 800, 700);
        assert_ne!((m_lo >> 27) & 7, (m_hi >> 27) & 7);

        // 2. COS-01: Symplectic KDK Kepler orbit energy conservation over 1,000 steps
        let (_h0, _h1, max_drift) = evaluate_symplectic_kepler_kdk_energy_cpu(
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            1.0,
            1.0e-6,
            0.005,
            1000,
        );
        assert!(
            max_drift < 1.0e-4,
            "Symplectic KDK Kepler Hamiltonian drift exceeded 1e-4: {max_drift}"
        );

        // 3. COS-02: CR3BP L4 Lagrange triangular point potential (x = 0.5 - mu, y = sqrt(3)/2 => C_J = 3 - mu*(1-mu))
        let mu = 0.012_15f32;
        let l4_pos = [0.5 - mu, 0.866_025_4, 0.0];
        let cj_l4 = evaluate_cr3bp_jacobi_constant_cpu(l4_pos, [0.0, 0.0, 0.0], mu);
        let expected_cj = 3.0 - mu * (1.0 - mu);
        assert!(
            (cj_l4 - expected_cj).abs() < 1.0e-4,
            "CR3BP L4 Jacobi constant mismatch: got {cj_l4}, expected {expected_cj}"
        );

        // 4. COS-03/07: Hapke opposition surge strictly brightens toward zero phase & stays passive <= 1.0
        let refl_zero = evaluate_hapke_opposition_albedo_cpu(0.45, 0.9, 0.9, 0.0, 1.2, 0.06);
        let refl_side = evaluate_hapke_opposition_albedo_cpu(0.45, 0.9, 0.9, 0.65, 1.2, 0.06);
        assert!(refl_zero > refl_side);
        assert!(refl_zero <= 1.0 && refl_side > 0.0);
    }

    #[cfg(feature = "prism-validate")]
    #[test]
    fn cos_planetary_prism_wgsl_struct_layouts_match_rust_pods() {
        let verified = verify_cos_planetary_triad_layouts()
            .expect("cos_planetary WGSL structs must match Rust POD layouts");
        assert_eq!(verified.len(), 4);

        assert_eq!(verified[0].struct_name, "CosPlanetaryTriadUniforms");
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

        assert_eq!(verified[1].struct_name, "CosPlanetaryStateAtom");
        assert_eq!(verified[1].size, 96);
        assert_eq!(verified[1].align, 16);
        assert_eq!(
            verified[1]
                .fields
                .iter()
                .map(|f| f.offset)
                .collect::<Vec<_>>(),
            vec![0, 16, 32, 48, 64, 80]
        );

        assert_eq!(verified[2].struct_name, "M64ConstitutiveAtom");
        assert_eq!(verified[2].size, 64);
        assert_eq!(verified[3].struct_name, "Emf64WaveAtom");
        assert_eq!(verified[3].size, 64);
    }

    #[cfg(feature = "prism-validate")]
    #[test]
    fn cos_planetary_triad_validates_wgsl_and_spirv() {
        use crate::wesl_linker::{validate_linked_multi_backend, MultiBackendValidationConfig};

        let linked = link_cos_planetary_triad(&BTreeMap::new())
            .expect("etalon::triads::cos_planetary must link cleanly");
        assert!(!linked.wgsl.contains("import "));
        let cfg = MultiBackendValidationConfig {
            validate_glsl_es300: false,
            ..Default::default()
        };
        let report = validate_linked_multi_backend(&linked.wgsl, &cfg)
            .expect("cos_planetary compute triad must pass WGSL and SPIR-V validation");
        assert_eq!(report.entry_points, COS_PLANETARY_TRIAD_ENTRY_POINTS);
        assert_eq!(report.binding_count, 6);
        let spirv = report.spirv_words.expect("SPIR-V words must be emitted");
        assert_eq!(spirv.first().copied(), Some(0x0723_0203));
    }

    #[cfg(feature = "prism-validate")]
    #[test]
    fn cos_planetary_triad_specializes_across_h0_h3_h5_with_distinct_spirv() {
        use crate::wesl_stdlib::anvil_bridge::ANVIL_OVERRIDE_NAMES;
        use anvil_gpu::{AnvilHwProfile, AssuranceClass, ColabWorkerProfile, EmfSinkOverride};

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

        let out_h0 =
            specialize_cos_planetary_triad_for_anvil(&h0, &flags).expect("H0 cos triad specialize");
        let out_h3 =
            specialize_cos_planetary_triad_for_anvil(&h3, &flags).expect("H3 cos triad specialize");
        let out_h5 =
            specialize_cos_planetary_triad_for_anvil(&h5, &flags).expect("H5 cos triad specialize");

        let all = [&out_h0, &out_h3, &out_h5];
        let mut spv_hashes = Vec::with_capacity(all.len());
        for out in all {
            assert_eq!(out.spirv_words.first().copied(), Some(0x0723_0203));
            assert_eq!(out.entry_points, COS_PLANETARY_TRIAD_ENTRY_POINTS);
            assert!(out.glsl_es300_sources.is_empty());
            assert_eq!(out.pipeline_constants.len(), 18);
            assert_eq!(out.applied_override_keys.len(), 18);
            for name in ANVIL_OVERRIDE_NAMES {
                assert!(out.pipeline_constants.contains_key(name));
                assert!(out.applied_override_keys.iter().any(|k| k.as_str() == name));
            }
            let spv_bytes: &[u8] = bytemuck::cast_slice(&out.spirv_words);
            spv_hashes.push(blake3::hash(spv_bytes).to_hex().to_string());
        }

        for i in 0..all.len() {
            for j in (i + 1)..all.len() {
                assert_ne!(
                    all[i].spirv_words, all[j].spirv_words,
                    "profiles {:?} and {:?} must specialize to distinct SPIR-V binaries",
                    all[i].hw_profile, all[j].hw_profile
                );
                assert_ne!(
                    spv_hashes[i], spv_hashes[j],
                    "profiles {:?} and {:?} must produce distinct SPIR-V BLAKE3 digests",
                    all[i].hw_profile, all[j].hw_profile
                );
                assert_ne!(
                    all[i].specialized_digest, all[j].specialized_digest,
                    "profiles {:?} and {:?} must produce distinct Anvil specialized digests",
                    all[i].hw_profile, all[j].hw_profile
                );
            }
        }

        let out_h5_repeat = specialize_cos_planetary_triad_for_anvil(&h5, &flags)
            .expect("H5 cos triad repeat specialize");
        assert_eq!(out_h5, out_h5_repeat);
    }
}
