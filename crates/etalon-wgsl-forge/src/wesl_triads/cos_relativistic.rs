//! SOTA Three-Stage GPU Kernel Triad for `COS-13..24`:
//! Emission/Reflection Nebulae, Synchrotron Stokes, Pulsar Relativistic Jets,
//! Adaptive RK4 Kerr-Newman Black Hole + Novikov-Thorne Disk + Beloborodov H0 Fallback,
//! Morris-Thorne Wormhole Portal, GW Quadrupole Strain, SR Lorentz Aberration & Doppler,
//! Minkowski Lightcone Horizon, Galactic Spiral Density Wave, Cosmic Web Zel'dovich Morse,
//! CMB HEALPix Sachs-Wolfe Stokes & Spacecraft ECLSS Thermal Equilibrium.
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
use crate::wesl_stdlib::host_types::{Emf64WaveAtom, M64ConstitutiveAtom};

/// Canonical WESL module path for [`WESL_TRIAD_COS_RELATIVISTIC_SRC`].
pub const WESL_TRIAD_COS_RELATIVISTIC_MODULE: &str = "etalon::triads::cos_relativistic";

/// Raw WESL source for `etalon::triads::cos_relativistic`.
pub const WESL_TRIAD_COS_RELATIVISTIC_SRC: &str = include_str!("cos_relativistic.wesl");

/// First canonical catalog `opcode_u8` in `COS-13..24` (`COS-13 = 0x8E = 142`, `COS-24 = 0x99 = 153`).
pub const COS_RELATIVISTIC_BASE_OPCODE_U8: u32 = 142;

/// Ordered list of all 12 relativistic astrophysics, cosmology, and spacecraft thermal archetypes (`COS-13..24`).
pub const COS_RELATIVISTIC_ARCHETYPE_CODES: [&str; 12] = [
    "COS-13", "COS-14", "COS-15", "COS-16", "COS-17", "COS-18", "COS-19", "COS-20", "COS-21",
    "COS-22", "COS-23", "COS-24",
];

/// Stage 1 (`@compute @workgroup_size(64, 1, 1)`) entry point name.
pub const COS_RELATIVISTIC_COMPUTE_ENTRY: &str = "cs_cos_relativistic_dispatch";

/// Stage 2 (3-vertex fullscreen triangle `@vertex`) entry point name.
pub const COS_RELATIVISTIC_VERTEX_ENTRY: &str = "vs_cos_relativistic_fullscreen";

/// Stage 3 (`@fragment` analytical AA + IGN present) entry point name.
pub const COS_RELATIVISTIC_FRAGMENT_ENTRY: &str = "fs_cos_relativistic_present";

/// Composite selector evaluating all 12 `COS-13..24` archetypes simultaneously across the cosmos scene.
pub const COS_RELATIVISTIC_ARCHETYPE_ALL_COMPOSITE: u32 = 12;

/// Override uniform archetype selector per-atom via `(atom.epistemic_flags >> 16) & 0xFF` (`dispatch_flags[3]` bit 0).
pub const COS_RELATIVISTIC_FLAG_PER_ATOM_OPCODE: u32 = 1u32 << 0;

/// Canonical metadata record for each `COS-13..24` archetype dispatched by the triad.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CosRelativisticArchetypeSpec {
    pub local_index: u8,
    pub opcode_u8: u8,
    pub code: &'static str,
    pub canonical_spec_name: &'static str,
    pub domain_kernel_fn: &'static str,
    pub l0_l6_mask: u8,
    pub requires_sanctuary_gate: bool,
}

/// Full metadata table for `COS-13..24` synchronized with `wesl_domains::archetype_table` and `catalog`.
pub const COS_RELATIVISTIC_ARCHETYPE_SPECS: [CosRelativisticArchetypeSpec; 12] = [
    CosRelativisticArchetypeSpec {
        local_index: 0,
        opcode_u8: 0x8E,
        code: "COS-13",
        canonical_spec_name: "etalon.cosmos.emission_reflection_nebula_raymarch",
        domain_kernel_fn: "cos13_nebula_balmer_oiii_emission4",
        l0_l6_mask: STRATUM_L0_CONTINUUM_FIELD,
        requires_sanctuary_gate: false,
    },
    CosRelativisticArchetypeSpec {
        local_index: 1,
        opcode_u8: 0x8F,
        code: "COS-14",
        canonical_spec_name: "etalon.cosmos.supernova_remnant_synchrotron_stokes",
        domain_kernel_fn: "cos14_synchrotron_powerlaw_stokes",
        l0_l6_mask: STRATUM_L0_CONTINUUM_FIELD,
        requires_sanctuary_gate: false,
    },
    CosRelativisticArchetypeSpec {
        local_index: 2,
        opcode_u8: 0x90,
        code: "COS-15",
        canonical_spec_name: "etalon.cosmos.pulsar_magnetosphere_relativistic_jet",
        domain_kernel_fn: "cos15_pulsar_relativistic_beaming",
        l0_l6_mask: STRATUM_L0_CONTINUUM_FIELD,
        requires_sanctuary_gate: false,
    },
    CosRelativisticArchetypeSpec {
        local_index: 3,
        opcode_u8: 0x91,
        code: "COS-16",
        canonical_spec_name: "etalon.cosmos.kerr_newman_geodesic_black_hole",
        domain_kernel_fn: "cos16_kerr_horizon_isco_radii",
        l0_l6_mask: STRATUM_L0_CONTINUUM_FIELD,
        requires_sanctuary_gate: false,
    },
    CosRelativisticArchetypeSpec {
        local_index: 4,
        opcode_u8: 0x92,
        code: "COS-17",
        canonical_spec_name: "etalon.cosmos.wormhole_morris_thorne_metric_portal",
        domain_kernel_fn: "cos17_morris_thorne_wormhole_embed_r",
        l0_l6_mask: STRATUM_L0_CONTINUUM_FIELD,
        requires_sanctuary_gate: false,
    },
    CosRelativisticArchetypeSpec {
        local_index: 5,
        opcode_u8: 0x93,
        code: "COS-18",
        canonical_spec_name: "etalon.cosmos.gravitational_wave_quadrupole_strain",
        domain_kernel_fn: "cos18_gw_quadrupole_plus_cross_strain",
        l0_l6_mask: STRATUM_L0_CONTINUUM_FIELD,
        requires_sanctuary_gate: false,
    },
    CosRelativisticArchetypeSpec {
        local_index: 6,
        opcode_u8: 0x94,
        code: "COS-19",
        canonical_spec_name: "etalon.cosmos.special_relativity_aberration_doppler",
        domain_kernel_fn: "cos19_sr_aberration_doppler",
        l0_l6_mask: STRATUM_L0_CONTINUUM_FIELD,
        requires_sanctuary_gate: false,
    },
    CosRelativisticArchetypeSpec {
        local_index: 7,
        opcode_u8: 0x95,
        code: "COS-20",
        canonical_spec_name: "etalon.cosmos.minkowski_lightcone_causal_horizon_lens",
        domain_kernel_fn: "cos20_minkowski_lightcone_interval",
        l0_l6_mask: STRATUM_L0_CONTINUUM_FIELD,
        requires_sanctuary_gate: false,
    },
    CosRelativisticArchetypeSpec {
        local_index: 8,
        opcode_u8: 0x96,
        code: "COS-21",
        canonical_spec_name: "etalon.cosmos.galactic_spiral_density_wave_dust",
        domain_kernel_fn: "cos21_galactic_spiral_arm_density",
        l0_l6_mask: STRATUM_L0_CONTINUUM_FIELD,
        requires_sanctuary_gate: false,
    },
    CosRelativisticArchetypeSpec {
        local_index: 9,
        opcode_u8: 0x97,
        code: "COS-22",
        canonical_spec_name: "etalon.cosmos.cosmic_web_zeldovich_filament_morse",
        domain_kernel_fn: "cos22_cosmic_web_zeldovich_jacobian",
        l0_l6_mask: STRATUM_L0_CONTINUUM_FIELD,
        requires_sanctuary_gate: false,
    },
    CosRelativisticArchetypeSpec {
        local_index: 10,
        opcode_u8: 0x98,
        code: "COS-23",
        canonical_spec_name: "etalon.cosmos.cmb_sachs_wolfe_healpix_stokes",
        domain_kernel_fn: "cos23_cmb_dipole_temperature_k",
        l0_l6_mask: STRATUM_L0_CONTINUUM_FIELD,
        requires_sanctuary_gate: false,
    },
    CosRelativisticArchetypeSpec {
        local_index: 11,
        opcode_u8: 0x99,
        code: "COS-24",
        canonical_spec_name: "etalon.cosmos.spacecraft_thermal_radiation_eclss",
        domain_kernel_fn: "cos24_spacecraft_radiator_equilibrium_k",
        l0_l6_mask: STRATUM_L0_CONTINUUM_FIELD,
        requires_sanctuary_gate: false,
    },
];

/// 176-byte (`11 x vec4`) 16-byte-aligned Rust POD mirror of
/// `etalon::triads::cos_relativistic::CosRelativisticTriadUniforms`.
///
/// Strictly composed of 16-byte `vec4` lanes (`[f32; 4]` / `[u32; 4]`) with zero unpadded `vec3`
/// alignment traps across WGSL, SPIR-V `std140`/`std430`, and WebGL2 GLSL ES 3.00 UBOs.
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct CosRelativisticTriadUniforms {
    /// `[viewport_width_px, viewport_height_px, frame_index, dither_gain]`
    pub resolution_frame_dither: [f32; 4],
    /// `[time_s, exposure_ev, oklab_contrast, oklab_chroma]`
    pub time_exposure_grade: [f32; 4],
    /// `[obs_pos_x_rg, obs_pos_y_rg, obs_pos_z_rg, fov_scale]`
    pub obs_pos_fov: [f32; 4],
    /// `[obs_beta_x, obs_beta_y, obs_beta_z, cam_aim_yaw_rad]`
    pub obs_beta_aim: [f32; 4],
    /// `[kerr_mass_rg, kerr_spin_a, kerr_charge_q, kerr_disk_temp_k]`
    pub kerr_newman_params: [f32; 4],
    /// `[disk_inner_rg, disk_outer_rg, wormhole_throat_b0, gw_chirp_strain]`
    pub metric_portal_gw: [f32; 4],
    /// `[nebula_ha_em, nebula_oiii_em, nebula_dust_tau, synchrotron_index_p]`
    pub nebula_sync_params: [f32; 4],
    /// `[pulsar_beta_jet, pulsar_period_s, pulsar_cone_width, galaxy_arm_m]`
    pub pulsar_galaxy_params: [f32; 4],
    /// `[galaxy_pitch_tan, galaxy_scale_kpc, zeldovich_growth_d, cmb_dipole_beta]`
    pub cosmology_web_cmb: [f32; 4],
    /// `[spacecraft_solar_wm2, sc_alpha_solar, sc_eps_ir, sc_internal_w_m2]`
    pub spacecraft_eclss_thermal: [f32; 4],
    /// `[archetype_selector_0_12, lens_mode_0_7, tonemap_epistemic_mask, dispatch_flags]`
    pub dispatch_flags: [u32; 4],
}

const _: () = assert!(core::mem::size_of::<CosRelativisticTriadUniforms>() == 176);
const _: () = assert!(core::mem::align_of::<CosRelativisticTriadUniforms>() == 16);

impl CanonicalAbiStruct for CosRelativisticTriadUniforms {
    const WGSL_NAME: &'static str = "CosRelativisticTriadUniforms";
    const EXPECTED_SIZE: usize = 176;
    const EXPECTED_ALIGN: usize = 16;
}

impl Default for CosRelativisticTriadUniforms {
    fn default() -> Self {
        Self::from_viewport(1280.0, 720.0)
    }
}

impl CosRelativisticTriadUniforms {
    /// Constructs calibrated Kerr-Newman, relativistic astrophysics, cosmology, and spacecraft ECLSS defaults.
    pub fn from_viewport(width_px: f32, height_px: f32) -> Self {
        let w = width_px.max(1.0);
        let h = height_px.max(1.0);
        Self {
            resolution_frame_dither: [w, h, 0.0, 0.85],
            time_exposure_grade: [0.0, 0.0, 1.04, 1.05],
            obs_pos_fov: [0.0, 2.2, 14.0, 1.65],
            obs_beta_aim: [0.08, 0.0, 0.22, 0.0],
            kerr_newman_params: [1.0, 0.88, 0.18, 6800.0],
            metric_portal_gw: [0.0, 13.5, 2.2, 0.045],
            nebula_sync_params: [1.35, 1.15, 0.42, 2.4],
            pulsar_galaxy_params: [0.86, 0.45, 0.22, 2.0],
            cosmology_web_cmb: [0.24, 3.8, 0.65, 0.00123],
            spacecraft_eclss_thermal: [1361.0, 0.18, 0.88, 220.0],
            dispatch_flags: [COS_RELATIVISTIC_ARCHETYPE_ALL_COMPOSITE, 0, 0, 0],
        }
    }

    /// Updates viewport width and height in pixels.
    pub fn set_viewport(&mut self, width_px: f32, height_px: f32) {
        self.resolution_frame_dither[0] = width_px.max(1.0);
        self.resolution_frame_dither[1] = height_px.max(1.0);
    }

    /// Selects a single archetype (`0..=11` for `COS-13..24`) or composite (`12`).
    pub fn with_archetype(mut self, selector: u32) -> Self {
        self.dispatch_flags[0] = selector.min(COS_RELATIVISTIC_ARCHETYPE_ALL_COMPOSITE);
        self
    }

    /// Selects the active relativistic / polarimetric / causal / thermal diagnostic lens (`0..=7`).
    pub fn with_lens_mode(mut self, lens_mode: u32) -> Self {
        self.dispatch_flags[1] = lens_mode.min(7);
        self
    }

    /// Sets the special-relativistic observer 3-velocity vector `beta = v / c` (clamped inside unit lightcone).
    pub fn with_observer_velocity_beta(mut self, beta_xyz: [f32; 3]) -> Self {
        let b2 = beta_xyz[0] * beta_xyz[0] + beta_xyz[1] * beta_xyz[1] + beta_xyz[2] * beta_xyz[2];
        let scale = if b2 > 0.990025 {
            0.995 / b2.sqrt()
        } else {
            1.0
        };
        self.obs_beta_aim[0] = beta_xyz[0] * scale;
        self.obs_beta_aim[1] = beta_xyz[1] * scale;
        self.obs_beta_aim[2] = beta_xyz[2] * scale;
        self
    }

    /// Configures Kerr-Newman black hole mass (`r_g`), dimensionless spin `a`, charge `Q`, and disk peak `T_K`.
    pub fn with_kerr_newman(
        mut self,
        mass_rg: f32,
        spin_a: f32,
        charge_q: f32,
        disk_temp_k: f32,
    ) -> Self {
        let a = spin_a.clamp(-0.98, 0.98);
        let q_max = (0.996 - a * a).max(0.0).sqrt();
        self.kerr_newman_params = [
            mass_rg.max(1.0e-3),
            a,
            charge_q.clamp(0.0, q_max),
            disk_temp_k.max(1800.0),
        ];
        self
    }
}

/// Registers `etalon::triads::cos_relativistic` inside an existing [`WeslModuleRegistry`].
pub fn register_cos_relativistic_triad(registry: &mut WeslModuleRegistry) -> Result<(), WeslError> {
    registry.register_or_replace(
        WESL_TRIAD_COS_RELATIVISTIC_MODULE,
        WESL_TRIAD_COS_RELATIVISTIC_SRC,
    )
}

/// Links `etalon::triads::cos_relativistic` with `etalon::anvil::overrides`, `etalon::std::*`,
/// and `etalon::domain::cosmos`.
pub fn link_cos_relativistic_triad(
    flags: &BTreeMap<String, bool>,
) -> Result<LinkedWeslShader, WeslError> {
    let mut registry = WeslModuleRegistry::new();
    register_etalon_domain_modules(&mut registry)?;
    register_cos_relativistic_triad(&mut registry)?;
    registry.link(WESL_TRIAD_COS_RELATIVISTIC_MODULE, flags)
}

/// Verifies [`CosRelativisticTriadUniforms`] (176B), [`M64ConstitutiveAtom`] (64B), and
/// [`Emf64WaveAtom`] (64B) Rust POD layouts against the linked WGSL layout computed by Prism.
#[cfg(feature = "prism-validate")]
pub fn verify_cos_relativistic_layouts() -> Result<Vec<VerifiedStructLayout>, LayoutMismatchError> {
    let linked = link_cos_relativistic_triad(&BTreeMap::new())
        .map_err(|err| LayoutMismatchError::WgslParse(err.to_string()))?;
    let wgsl = &linked.wgsl;

    let mut verified = Vec::with_capacity(3);
    verified.push(verify_wgsl_struct_layout(
        wgsl,
        "CosRelativisticTriadUniforms",
        size_of::<CosRelativisticTriadUniforms>(),
        align_of::<CosRelativisticTriadUniforms>(),
        &[
            (
                "resolution_frame_dither",
                offset_of!(CosRelativisticTriadUniforms, resolution_frame_dither),
            ),
            (
                "time_exposure_grade",
                offset_of!(CosRelativisticTriadUniforms, time_exposure_grade),
            ),
            (
                "obs_pos_fov",
                offset_of!(CosRelativisticTriadUniforms, obs_pos_fov),
            ),
            (
                "obs_beta_aim",
                offset_of!(CosRelativisticTriadUniforms, obs_beta_aim),
            ),
            (
                "kerr_newman_params",
                offset_of!(CosRelativisticTriadUniforms, kerr_newman_params),
            ),
            (
                "metric_portal_gw",
                offset_of!(CosRelativisticTriadUniforms, metric_portal_gw),
            ),
            (
                "nebula_sync_params",
                offset_of!(CosRelativisticTriadUniforms, nebula_sync_params),
            ),
            (
                "pulsar_galaxy_params",
                offset_of!(CosRelativisticTriadUniforms, pulsar_galaxy_params),
            ),
            (
                "cosmology_web_cmb",
                offset_of!(CosRelativisticTriadUniforms, cosmology_web_cmb),
            ),
            (
                "spacecraft_eclss_thermal",
                offset_of!(CosRelativisticTriadUniforms, spacecraft_eclss_thermal),
            ),
            (
                "dispatch_flags",
                offset_of!(CosRelativisticTriadUniforms, dispatch_flags),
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

/// Links and specializes `etalon::triads::cos_relativistic` for a target [`AnvilPipelineOverrides`] profile.
#[cfg(feature = "prism-validate")]
pub fn specialize_cos_relativistic_for_anvil(
    overrides: &AnvilPipelineOverrides,
    flags: &BTreeMap<String, bool>,
) -> Result<SpecializedAnvilOutputs, WeslError> {
    let linked = link_cos_relativistic_triad(flags)?;
    specialize_wesl_for_anvil(&linked.wgsl, overrides)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wesl_domains::catalog::canonical_256_archetype_catalog;

    #[test]
    fn cos_relativistic_catalog_codes_specs_and_pod_roundtrip() {
        assert_eq!(COS_RELATIVISTIC_ARCHETYPE_CODES.len(), 12);
        assert_eq!(COS_RELATIVISTIC_ARCHETYPE_CODES[0], "COS-13");
        assert_eq!(COS_RELATIVISTIC_ARCHETYPE_CODES[11], "COS-24");

        let catalog = canonical_256_archetype_catalog();
        for (idx, spec) in COS_RELATIVISTIC_ARCHETYPE_SPECS.iter().enumerate() {
            let expected = format!("COS-{}", 13 + idx);
            assert_eq!(spec.local_index as usize, idx);
            assert_eq!(spec.code, COS_RELATIVISTIC_ARCHETYPE_CODES[idx]);
            assert_eq!(spec.code, expected);

            let cat_entry = &catalog[COS_RELATIVISTIC_BASE_OPCODE_U8 as usize + idx];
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
                WESL_TRIAD_COS_RELATIVISTIC_SRC.contains(cat_entry.wesl_kernel_fn),
                "triad source must invoke `{}` for `{}`",
                cat_entry.wesl_kernel_fn,
                spec.code
            );
        }

        assert!(
            WESL_TRIAD_COS_RELATIVISTIC_SRC.contains("cos18_kerr_null_geodesic_and_accretion_emf4"),
            "triad source must invoke cos18_kerr_null_geodesic_and_accretion_emf4 for Kerr-Newman accretion"
        );

        assert_eq!(core::mem::size_of::<CosRelativisticTriadUniforms>(), 176);
        assert_eq!(core::mem::align_of::<CosRelativisticTriadUniforms>(), 16);

        let mut u = CosRelativisticTriadUniforms::from_viewport(1920.0, 1080.0)
            .with_archetype(3)
            .with_lens_mode(4)
            .with_observer_velocity_beta([0.6, 0.0, 0.5])
            .with_kerr_newman(1.0, 0.94, 0.25, 7500.0);
        u.set_viewport(2560.0, 1440.0);
        let bytes = u.as_abi_bytes();
        assert_eq!(bytes.len(), 176);
        assert_eq!(
            *bytemuck::from_bytes::<CosRelativisticTriadUniforms>(bytes),
            u
        );
        assert_eq!(u.resolution_frame_dither[0], 2560.0);
        assert_eq!(u.resolution_frame_dither[1], 1440.0);
        assert_eq!(u.dispatch_flags[0], 3);
        assert_eq!(u.dispatch_flags[1], 4);
        assert_eq!(u.kerr_newman_params[1], 0.94);
        assert_eq!(u.kerr_newman_params[2], 0.25);
        assert_eq!(u.kerr_newman_params[3], 7500.0);
    }

    #[cfg(feature = "prism-validate")]
    #[test]
    fn cos_relativistic_prism_struct_layouts_and_multi_backend_validate() {
        use crate::wesl_linker::{validate_linked_multi_backend, MultiBackendValidationConfig};

        let verified = verify_cos_relativistic_layouts()
            .expect("cos_relativistic WGSL structs must match Rust POD layouts");
        assert_eq!(verified.len(), 3);

        assert_eq!(verified[0].struct_name, "CosRelativisticTriadUniforms");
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

        let linked = link_cos_relativistic_triad(&BTreeMap::new())
            .expect("etalon::triads::cos_relativistic must link cleanly");
        assert!(!linked.wgsl.contains("import "));

        let report =
            validate_linked_multi_backend(&linked.wgsl, &MultiBackendValidationConfig::default())
                .expect(
                    "cos_relativistic triad must validate across WGSL, SPIR-V, and GLSL ES 3.00",
                );
        assert_eq!(
            report.entry_points,
            vec![
                COS_RELATIVISTIC_COMPUTE_ENTRY,
                COS_RELATIVISTIC_FRAGMENT_ENTRY,
                COS_RELATIVISTIC_VERTEX_ENTRY,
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
                .any(|s| s.entry_point == COS_RELATIVISTIC_FRAGMENT_ENTRY
                    && s.source.contains("usampler2D")),
            "GLSL ES 3.00 fragment shader must lower readonly storage buffers to usampler2D"
        );
    }

    #[cfg(feature = "prism-validate")]
    #[test]
    fn cos_relativistic_specializes_across_h0_h3_h5_with_glsl_es300() {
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

        let out_h0 = specialize_cos_relativistic_for_anvil(&h0, &flags)
            .expect("H0 specialization including GLSL ES 3.00 must succeed");
        let out_h3 = specialize_cos_relativistic_for_anvil(&h3, &flags)
            .expect("H3 specialization must succeed");
        let out_h5 = specialize_cos_relativistic_for_anvil(&h5, &flags)
            .expect("H5 specialization must succeed");

        let expected_entries = vec![
            COS_RELATIVISTIC_COMPUTE_ENTRY.to_string(),
            COS_RELATIVISTIC_FRAGMENT_ENTRY.to_string(),
            COS_RELATIVISTIC_VERTEX_ENTRY.to_string(),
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
            .find(|ep| ep.entry_point == COS_RELATIVISTIC_FRAGMENT_ENTRY)
            .expect("H0 GLSL ES 3.00 must contain fs_cos_relativistic_present");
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

        let out_h0_again =
            specialize_cos_relativistic_for_anvil(&h0, &flags).expect("H0 repeat specialization");
        assert_eq!(out_h0, out_h0_again);
    }
}
