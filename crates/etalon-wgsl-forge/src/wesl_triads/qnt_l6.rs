//! SOTA Three-Stage GPU Kernel Triad (`etalon::triads::qnt_l6`) covering 100% of
//! `QNT-01..14` (L6 Quantum Physics & Quantum Chemistry: 3D Split-Operator TDSE Wavepacket,
//! Hartree-Fock / DFT Becke-Lebedev LDA+GGA XC Grids, GTO Contracted Orbitals bound to
//! `QuantumOrbitalShell64`, Radical-Pair Spin-Orbit Dynamics, QED Casimir Vacuum Polarization,
//! & GPU Tensor-Network / Statevector Gate Contraction).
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
use crate::wesl_domains::catalog::STRATUM_L6_QUANTUM_PHYSICS;
use crate::wesl_domains::register_etalon_domain_modules;
use crate::wesl_linker::{LinkedWeslShader, WeslError, WeslModuleRegistry};
use crate::wesl_stdlib::abi_compat::CanonicalAbiStruct;
#[cfg(feature = "prism-validate")]
use crate::wesl_stdlib::anvil_bridge::{specialize_wesl_for_anvil, SpecializedAnvilOutputs};
#[cfg(feature = "prism-validate")]
use crate::wesl_stdlib::host_types::{Emf64WaveAtom, M64ConstitutiveAtom, QuantumOrbitalShell64};

/// Canonical WESL module path for [`WESL_TRIAD_QNT_L6_SRC`].
pub const WESL_TRIAD_QNT_L6_MODULE: &str = "etalon::triads::qnt_l6";

/// Raw WESL source for `etalon::triads::qnt_l6`.
pub const WESL_TRIAD_QNT_L6_SRC: &str = include_str!("qnt_l6.wesl");

/// First canonical catalog `opcode_u8` in `QNT-01..14` (`QNT-01 = 0xA8 = 168`, `QNT-14 = 0xB5 = 181`).
pub const QNT_L6_BASE_OPCODE_U8: u32 = 168;

/// Ordered list of all 14 L6 Quantum Physics & Quantum Chemistry archetypes (`QNT-01..14`).
pub const QNT_L6_ARCHETYPE_CODES: [&str; 14] = [
    "QNT-01", "QNT-02", "QNT-03", "QNT-04", "QNT-05", "QNT-06", "QNT-07", "QNT-08", "QNT-09",
    "QNT-10", "QNT-11", "QNT-12", "QNT-13", "QNT-14",
];

/// Stage 1 (`@compute @workgroup_size(64, 1, 1)`) entry point name.
pub const QNT_L6_COMPUTE_ENTRY: &str = "cs_qnt_l6_dispatch";

/// Stage 2 (3-vertex fullscreen triangle `@vertex`) entry point name.
pub const QNT_L6_VERTEX_ENTRY: &str = "vs_qnt_l6_fullscreen";

/// Stage 3 (`@fragment` analytical AA + Oklab complex-phase + IGN present) entry point name.
pub const QNT_L6_FRAGMENT_ENTRY: &str = "fs_qnt_l6_present";

/// Composite selector dispatching all 14 `QNT-01..14` archetypes simultaneously across lanes.
pub const QNT_L6_ARCHETYPE_ALL_COMPOSITE: u32 = 14;

/// Override uniform archetype selector per-atom via `(atom.epistemic_flags >> 16) % 14` (`dispatch_flags[3]` bit 0).
pub const QNT_L6_FLAG_PER_ATOM_OPCODE: u32 = 1u32 << 0;

/// Canonical metadata record for each `QNT-01..14` archetype synchronized with `archetype_table.rs` and `catalog.rs`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct QntL6ArchetypeSpec {
    pub local_index: u8,
    pub opcode_u8: u8,
    pub code: &'static str,
    pub canonical_spec_name: &'static str,
    pub domain_kernel_fn: &'static str,
    pub l0_l6_mask: u8,
    pub requires_sanctuary_gate: bool,
}

/// Canonical 14-entry `QNT-01..14` metadata table.
pub const QNT_L6_ARCHETYPE_SPECS: [QntL6ArchetypeSpec; 14] = [
    QntL6ArchetypeSpec {
        local_index: 0,
        opcode_u8: 0xA8,
        code: "QNT-01",
        canonical_spec_name: "etalon.quantum.gto_basis_orbital_sdfb_eval",
        domain_kernel_fn: "qnt01_cartesian_gto_primitive",
        l0_l6_mask: STRATUM_L6_QUANTUM_PHYSICS,
        requires_sanctuary_gate: false,
    },
    QntL6ArchetypeSpec {
        local_index: 1,
        opcode_u8: 0xA9,
        code: "QNT-02",
        canonical_spec_name: "etalon.quantum.eri_obara_saika_rys_gpu_batch",
        domain_kernel_fn: "qnt02_rys_boys_f0_eri",
        l0_l6_mask: STRATUM_L6_QUANTUM_PHYSICS,
        requires_sanctuary_gate: false,
    },
    QntL6ArchetypeSpec {
        local_index: 2,
        opcode_u8: 0xAA,
        code: "QNT-03",
        canonical_spec_name: "etalon.quantum.roothaan_diis_fock_build",
        domain_kernel_fn: "qnt03_obara_saika_ss_overlap3d",
        l0_l6_mask: STRATUM_L6_QUANTUM_PHYSICS,
        requires_sanctuary_gate: false,
    },
    QntL6ArchetypeSpec {
        local_index: 3,
        opcode_u8: 0xAB,
        code: "QNT-04",
        canonical_spec_name: "etalon.quantum.dft_lebedev_becke_xc_grid",
        domain_kernel_fn: "qnt04_becke_lda_slater_exchange",
        l0_l6_mask: STRATUM_L6_QUANTUM_PHYSICS,
        requires_sanctuary_gate: false,
    },
    QntL6ArchetypeSpec {
        local_index: 4,
        opcode_u8: 0xAC,
        code: "QNT-05",
        canonical_spec_name: "etalon.quantum.electron_density_elf_isosurface",
        domain_kernel_fn: "qnt05_electron_density_isosurface_sdf",
        l0_l6_mask: STRATUM_L6_QUANTUM_PHYSICS,
        requires_sanctuary_gate: false,
    },
    QntL6ArchetypeSpec {
        local_index: 5,
        opcode_u8: 0xAD,
        code: "QNT-06",
        canonical_spec_name: "etalon.quantum.hellmann_feynman_aimd_forces",
        domain_kernel_fn: "qnt06_becke_edgecombe_elf",
        l0_l6_mask: STRATUM_L6_QUANTUM_PHYSICS,
        requires_sanctuary_gate: false,
    },
    QntL6ArchetypeSpec {
        local_index: 6,
        opcode_u8: 0xAE,
        code: "QNT-07",
        canonical_spec_name: "etalon.quantum.brillouin_band_fermi_surface",
        domain_kernel_fn: "qnt07_brillouin_tight_binding_band",
        l0_l6_mask: STRATUM_L6_QUANTUM_PHYSICS,
        requires_sanctuary_gate: false,
    },
    QntL6ArchetypeSpec {
        local_index: 7,
        opcode_u8: 0xAF,
        code: "QNT-08",
        canonical_spec_name: "etalon.quantum.tdse_split_operator_wavepacket",
        domain_kernel_fn: "qnt08_tdse_potential_kick",
        l0_l6_mask: STRATUM_L6_QUANTUM_PHYSICS,
        requires_sanctuary_gate: false,
    },
    QntL6ArchetypeSpec {
        local_index: 8,
        opcode_u8: 0xB0,
        code: "QNT-09",
        canonical_spec_name: "etalon.quantum.wigner_husimi_holo_phase_space",
        domain_kernel_fn: "qnt09_husimi_q_phase_space",
        l0_l6_mask: STRATUM_L6_QUANTUM_PHYSICS,
        requires_sanctuary_gate: false,
    },
    QntL6ArchetypeSpec {
        local_index: 9,
        opcode_u8: 0xB1,
        code: "QNT-10",
        canonical_spec_name: "etalon.quantum.tdgl_superconductor_vortex_lattice",
        domain_kernel_fn: "qnt10_wigner_phase_space_n01",
        l0_l6_mask: STRATUM_L6_QUANTUM_PHYSICS,
        requires_sanctuary_gate: false,
    },
    QntL6ArchetypeSpec {
        local_index: 10,
        opcode_u8: 0xB2,
        code: "QNT-11",
        canonical_spec_name: "etalon.quantum.lindblad_open_decoherence_step",
        domain_kernel_fn: "qnt11_lindblad_qubit_decoherence",
        l0_l6_mask: STRATUM_L6_QUANTUM_PHYSICS,
        requires_sanctuary_gate: false,
    },
    QntL6ArchetypeSpec {
        local_index: 11,
        opcode_u8: 0xB3,
        code: "QNT-12",
        canonical_spec_name: "etalon.quantum.fmo_exciton_radical_pair_spin",
        domain_kernel_fn: "qnt12_fmo_radical_pair_yield",
        l0_l6_mask: STRATUM_L6_QUANTUM_PHYSICS,
        requires_sanctuary_gate: false,
    },
    QntL6ArchetypeSpec {
        local_index: 12,
        opcode_u8: 0xB4,
        code: "QNT-13",
        canonical_spec_name: "etalon.quantum.qforge_statevector_tensor_gate",
        domain_kernel_fn: "qnt13_qforge_qubit_rz_ry_step",
        l0_l6_mask: STRATUM_L6_QUANTUM_PHYSICS,
        requires_sanctuary_gate: false,
    },
    QntL6ArchetypeSpec {
        local_index: 13,
        opcode_u8: 0xB5,
        code: "QNT-14",
        canonical_spec_name: "etalon.quantum.qforge_bloch_stabilizer_holo_lens",
        domain_kernel_fn: "qnt14_bloch_sphere_vector",
        l0_l6_mask: STRATUM_L6_QUANTUM_PHYSICS,
        requires_sanctuary_gate: false,
    },
];

/// 160-byte (`10 x vec4`) 16-byte-aligned Rust POD mirror of
/// `etalon::triads::qnt_l6::QntL6TriadUniforms`.
///
/// Strictly composed of 16-byte `vec4` lanes (`[f32; 4]` / `[u32; 4]`) with zero unpadded `vec3`
/// alignment traps across WGSL, SPIR-V, and WebGL2 GLSL ES 3.00 UBOs.
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct QntL6TriadUniforms {
    /// `[viewport_width_px, viewport_height_px, frame_index, dither_gain]`
    pub resolution_frame_dither: [f32; 4],
    /// `[time_s, exposure_ev, oklab_contrast, oklab_chroma]`
    pub time_exposure_grade: [f32; 4],
    /// `[cam_x_bohr, cam_y_bohr, cam_z_bohr, fov_scale]`
    pub cam_pos_fov: [f32; 4],
    /// `[dt_au, particle_mass_au, barrier_v0_hartree, trap_omega_au]`
    pub tdse_wavepacket_params: [f32; 4],
    /// `[iso_threshold_rho, nuclear_z_eff, orbital_mix_alpha, lattice_a_bohr]`
    pub orbital_dft_params: [f32; 4],
    /// `[b_field_tesla, hyperfine_a_mhz, spin_orbit_mev, radical_rate_k]`
    pub spin_radical_params: [f32; 4],
    /// `[gamma_t1_rate, gamma_phi_rate, qubit_theta_y, qubit_phi_z]`
    pub lindblad_qforge_params: [f32; 4],
    /// `[casimir_plate_nm, vacuum_field_scale, tdgl_kappa_gl, wigner_excited_mix]`
    pub qed_vacuum_tdgl_params: [f32; 4],
    /// `[fermi_ev, hopping_t_ev, xc_gga_mix, wavepacket_k0_x]`
    pub band_xc_kspace_params: [f32; 4],
    /// `[archetype_selector_0_14, lens_mode_0_7, tonemap_epistemic_mask, dispatch_flags]`
    pub dispatch_flags: [u32; 4],
}

const _: () = assert!(core::mem::size_of::<QntL6TriadUniforms>() == 160);
const _: () = assert!(core::mem::align_of::<QntL6TriadUniforms>() == 16);

impl CanonicalAbiStruct for QntL6TriadUniforms {
    const WGSL_NAME: &'static str = "QntL6TriadUniforms";
    const EXPECTED_SIZE: usize = 160;
    const EXPECTED_ALIGN: usize = 16;
}

impl Default for QntL6TriadUniforms {
    fn default() -> Self {
        Self::from_viewport(1280.0, 720.0)
    }
}

impl QntL6TriadUniforms {
    /// Constructs physically calibrated L6 quantum physics & quantum chemistry defaults for a viewport.
    pub fn from_viewport(width_px: f32, height_px: f32) -> Self {
        let w = width_px.max(1.0);
        let h = height_px.max(1.0);
        Self {
            resolution_frame_dither: [w, h, 0.0, 0.85],
            time_exposure_grade: [0.0, 0.0, 1.04, 1.08],
            cam_pos_fov: [0.0, 0.35, 3.8, 1.65],
            tdse_wavepacket_params: [0.04, 1.0, 0.85, 0.75],
            orbital_dft_params: [0.08, 6.0, 0.65, 2.65],
            spin_radical_params: [1.8, 28.0, 1.25, 0.35],
            lindblad_qforge_params: [0.12, 0.24, 0.7853982, 0.5235988],
            qed_vacuum_tdgl_params: [28.0, 1.0, 1.414, 0.45],
            band_xc_kspace_params: [0.0, 1.2, 1.0, 1.15],
            dispatch_flags: [QNT_L6_ARCHETYPE_ALL_COMPOSITE, 0, 0, 0],
        }
    }

    /// Updates viewport width and height in pixels.
    pub fn set_viewport(&mut self, width_px: f32, height_px: f32) {
        self.resolution_frame_dither[0] = width_px.max(1.0);
        self.resolution_frame_dither[1] = height_px.max(1.0);
    }

    /// Selects a single archetype (`0..=13` for `QNT-01..14`) or composite (`14`).
    pub fn with_archetype(mut self, selector: u32) -> Self {
        self.dispatch_flags[0] = selector.min(QNT_L6_ARCHETYPE_ALL_COMPOSITE);
        self
    }

    /// Selects a single archetype by canonical code (`"QNT-01"` .. `"QNT-14"`).
    pub fn from_archetype_code(code: &str, width_px: f32, height_px: f32) -> Option<Self> {
        let idx = QNT_L6_ARCHETYPE_CODES.iter().position(|&c| c == code)?;
        Some(Self::from_viewport(width_px, height_px).with_archetype(idx as u32))
    }

    /// Selects the active diagnostic / quantum observer lens (`0..=7`).
    pub fn with_lens_mode(mut self, lens_mode: u32) -> Self {
        self.dispatch_flags[1] = lens_mode.min(7);
        self
    }

    /// Configures 3D Split-Operator TDSE time-step, particle mass, barrier height, and trap frequency.
    pub fn with_tdse_step(
        mut self,
        dt_au: f32,
        mass_au: f32,
        barrier_v0_hartree: f32,
        trap_omega_au: f32,
    ) -> Self {
        self.tdse_wavepacket_params = [
            dt_au.clamp(1.0e-4, 0.25),
            mass_au.max(0.1),
            barrier_v0_hartree,
            trap_omega_au.max(0.05),
        ];
        self
    }
}

/// 64-byte (`4 x vec4<f32>`) 16-byte-aligned Rust POD mirror of
/// `etalon::triads::qnt_l6::QntL6QuantumState64`.
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct QntL6QuantumState64 {
    /// `[psi_re, psi_im, prob_density, tdse_norm_sq]`
    pub wavepacket_amp_norm: [f32; 4],
    /// `[rho_electron, elf_becke_eta, xc_energy_hartree, hellmann_feynman_force]`
    pub dft_orbital_metrics: [f32; 4],
    /// `[bloch_x, bloch_y, bloch_z, singlet_yield_phi_s]`
    pub spin_bloch_yield: [f32; 4],
    /// `[casimir_u_density, tensor_entanglement, lindblad_purity, band_energy_ev]`
    pub qed_tensor_band: [f32; 4],
}

const _: () = assert!(core::mem::size_of::<QntL6QuantumState64>() == 64);
const _: () = assert!(core::mem::align_of::<QntL6QuantumState64>() == 16);

impl CanonicalAbiStruct for QntL6QuantumState64 {
    const WGSL_NAME: &'static str = "QntL6QuantumState64";
    const EXPECTED_SIZE: usize = 64;
    const EXPECTED_ALIGN: usize = 16;
}

/// Registers `etalon::triads::qnt_l6` inside an existing [`WeslModuleRegistry`].
pub fn register_qnt_l6_triad(registry: &mut WeslModuleRegistry) -> Result<(), WeslError> {
    registry.register_or_replace(WESL_TRIAD_QNT_L6_MODULE, WESL_TRIAD_QNT_L6_SRC)
}

/// Links `etalon::triads::qnt_l6` with `etalon::anvil::overrides`, `etalon::std::*`,
/// and `etalon::domain::quantum`.
pub fn link_qnt_l6_triad(flags: &BTreeMap<String, bool>) -> Result<LinkedWeslShader, WeslError> {
    let mut registry = WeslModuleRegistry::new();
    register_etalon_domain_modules(&mut registry)?;
    register_qnt_l6_triad(&mut registry)?;
    registry.link(WESL_TRIAD_QNT_L6_MODULE, flags)
}

/// Verifies [`QntL6TriadUniforms`] (160B), [`QntL6QuantumState64`] (64B),
/// [`QuantumOrbitalShell64`] (64B), [`M64ConstitutiveAtom`] (64B), and [`Emf64WaveAtom`] (64B)
/// Rust POD layouts against the linked WGSL layout computed by Prism.
#[cfg(feature = "prism-validate")]
pub fn verify_qnt_l6_layouts() -> Result<Vec<VerifiedStructLayout>, LayoutMismatchError> {
    let linked = link_qnt_l6_triad(&BTreeMap::new())
        .map_err(|err| LayoutMismatchError::WgslParse(err.to_string()))?;
    let wgsl = &linked.wgsl;

    let mut verified = Vec::with_capacity(5);
    verified.push(verify_wgsl_struct_layout(
        wgsl,
        "QntL6TriadUniforms",
        size_of::<QntL6TriadUniforms>(),
        align_of::<QntL6TriadUniforms>(),
        &[
            (
                "resolution_frame_dither",
                offset_of!(QntL6TriadUniforms, resolution_frame_dither),
            ),
            (
                "time_exposure_grade",
                offset_of!(QntL6TriadUniforms, time_exposure_grade),
            ),
            ("cam_pos_fov", offset_of!(QntL6TriadUniforms, cam_pos_fov)),
            (
                "tdse_wavepacket_params",
                offset_of!(QntL6TriadUniforms, tdse_wavepacket_params),
            ),
            (
                "orbital_dft_params",
                offset_of!(QntL6TriadUniforms, orbital_dft_params),
            ),
            (
                "spin_radical_params",
                offset_of!(QntL6TriadUniforms, spin_radical_params),
            ),
            (
                "lindblad_qforge_params",
                offset_of!(QntL6TriadUniforms, lindblad_qforge_params),
            ),
            (
                "qed_vacuum_tdgl_params",
                offset_of!(QntL6TriadUniforms, qed_vacuum_tdgl_params),
            ),
            (
                "band_xc_kspace_params",
                offset_of!(QntL6TriadUniforms, band_xc_kspace_params),
            ),
            (
                "dispatch_flags",
                offset_of!(QntL6TriadUniforms, dispatch_flags),
            ),
        ],
    )?);

    verified.push(verify_wgsl_struct_layout(
        wgsl,
        "QntL6QuantumState64",
        size_of::<QntL6QuantumState64>(),
        align_of::<QntL6QuantumState64>(),
        &[
            (
                "wavepacket_amp_norm",
                offset_of!(QntL6QuantumState64, wavepacket_amp_norm),
            ),
            (
                "dft_orbital_metrics",
                offset_of!(QntL6QuantumState64, dft_orbital_metrics),
            ),
            (
                "spin_bloch_yield",
                offset_of!(QntL6QuantumState64, spin_bloch_yield),
            ),
            (
                "qed_tensor_band",
                offset_of!(QntL6QuantumState64, qed_tensor_band),
            ),
        ],
    )?);

    verified.push(verify_wgsl_struct_layout(
        wgsl,
        "QuantumOrbitalShell64",
        size_of::<QuantumOrbitalShell64>(),
        align_of::<QuantumOrbitalShell64>(),
        &[
            (
                "center_bohr_l",
                offset_of!(QuantumOrbitalShell64, center_bohr_l),
            ),
            (
                "exponents_alpha",
                offset_of!(QuantumOrbitalShell64, exponents_alpha),
            ),
            (
                "contraction_coeff",
                offset_of!(QuantumOrbitalShell64, contraction_coeff),
            ),
            (
                "mo_density_meta",
                offset_of!(QuantumOrbitalShell64, mo_density_meta),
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

/// Links and specializes `etalon::triads::qnt_l6` for a target [`AnvilPipelineOverrides`] profile.
#[cfg(feature = "prism-validate")]
pub fn specialize_qnt_l6_for_anvil(
    overrides: &AnvilPipelineOverrides,
    flags: &BTreeMap<String, bool>,
) -> Result<SpecializedAnvilOutputs, WeslError> {
    let linked = link_qnt_l6_triad(flags)?;
    specialize_wesl_for_anvil(&linked.wgsl, overrides)
}

fn cpu_fft4_butterfly_stage(psi: &mut [[f32; 2]; 64], bit_shift: u32, stage_bit: u32) {
    let frac_1_sqrt2 = core::f32::consts::FRAC_1_SQRT_2;
    let mask = 1u32 << stage_bit;
    let mut next = *psi;
    for lid in 0u32..64u32 {
        let local_idx2 = (lid >> bit_shift) & 3;
        let partner = lid ^ (1 << (bit_shift + stage_bit));
        let is_hi = (local_idx2 & mask) != 0;
        let a = psi[lid as usize];
        let b = psi[partner as usize];
        next[lid as usize] = if is_hi {
            [(b[0] - a[0]) * frac_1_sqrt2, (b[1] - a[1]) * frac_1_sqrt2]
        } else {
            [(a[0] + b[0]) * frac_1_sqrt2, (a[1] + b[1]) * frac_1_sqrt2]
        };
    }
    *psi = next;
}

fn cpu_fft4_axis_step(psi: &mut [[f32; 2]; 64], bit_shift: u32, inverse: bool) {
    if !inverse {
        cpu_fft4_butterfly_stage(psi, bit_shift, 1);
        for lid in 0u32..64u32 {
            if ((lid >> bit_shift) & 3) == 3 {
                let c = psi[lid as usize];
                psi[lid as usize] = [c[1], -c[0]];
            }
        }
        cpu_fft4_butterfly_stage(psi, bit_shift, 0);
    } else {
        cpu_fft4_butterfly_stage(psi, bit_shift, 0);
        for lid in 0u32..64u32 {
            if ((lid >> bit_shift) & 3) == 3 {
                let c = psi[lid as usize];
                psi[lid as usize] = [-c[1], c[0]];
            }
        }
        cpu_fft4_butterfly_stage(psi, bit_shift, 1);
    }
}

/// CPU reference oracle mirroring the GPU 3D 4x4x4 Split-Operator TDSE propagator
/// (`qnt_l6.wesl::cs_qnt_l6_dispatch`) and returning the post-propagation norm squared `||psi||^2`.
pub fn evaluate_split_operator_tdse_3d_unitarity_cpu(steps: u32, dt_au: f32) -> f32 {
    let lattice_a = 2.65_f32;
    let dx_bohr = lattice_a * 0.45;
    let mass_au = 1.0_f32;
    let trap_omega = 0.75_f32;
    let v0_hartree = 0.85_f32;
    let k0 = [1.15_f32, 0.25_f32, 0.35_f32];
    let dk = core::f32::consts::TAU / (4.0 * dx_bohr);

    let mut psi = [[0.0f32; 2]; 64];
    let mut v_pot = [0.0f32; 64];
    let mut e_kin = [0.0f32; 64];
    let mut norm0_sq = 0.0_f32;

    for lid in 0u32..64u32 {
        let ix = lid & 3;
        let iy = (lid >> 2) & 3;
        let iz = (lid >> 4) & 3;
        let pos = [
            (ix as f32 - 1.5) * dx_bohr,
            (iy as f32 - 1.5) * dx_bohr,
            (iz as f32 - 1.5) * dx_bohr,
        ];
        let r2 = pos[0] * pos[0] + pos[1] * pos[1] + pos[2] * pos[2];
        v_pot[lid as usize] = 0.5 * mass_au * trap_omega * trap_omega * r2
            + v0_hartree * (-0.5 * (pos[0] * pos[0] + pos[2] * pos[2]) * 2.2).exp();

        let env = (-r2 / 1.7).exp();
        let phase = k0[0] * pos[0] + k0[1] * pos[1] + k0[2] * pos[2];
        let amp = [phase.cos() * env, phase.sin() * env];
        psi[lid as usize] = amp;
        norm0_sq += amp[0] * amp[0] + amp[1] * amp[1];

        let kx_u = ((ix & 1) << 1) | ((ix >> 1) & 1);
        let ky_u = ((iy & 1) << 1) | ((iy >> 1) & 1);
        let kz_u = ((iz & 1) << 1) | ((iz >> 1) & 1);
        let kx = (if kx_u >= 2 {
            kx_u as i32 - 4
        } else {
            kx_u as i32
        }) as f32
            * dk;
        let ky = (if ky_u >= 2 {
            ky_u as i32 - 4
        } else {
            ky_u as i32
        }) as f32
            * dk;
        let kz = (if kz_u >= 2 {
            kz_u as i32 - 4
        } else {
            kz_u as i32
        }) as f32
            * dk;
        e_kin[lid as usize] = 0.5 * (kx * kx + ky * ky + kz * kz) / mass_au;
    }

    let inv_norm0 = 1.0 / norm0_sq.max(1.0e-12).sqrt();
    for amp in &mut psi {
        amp[0] *= inv_norm0;
        amp[1] *= inv_norm0;
    }

    let dt = dt_au.clamp(1.0e-4, 0.25);
    for _ in 0..steps.max(1) {
        // 1. Half potential kick
        for i in 0..64 {
            let theta = -0.5 * v_pot[i] * dt;
            let (s, c) = theta.sin_cos();
            let a = psi[i];
            psi[i] = [a[0] * c - a[1] * s, a[0] * s + a[1] * c];
        }
        // 2. Forward 3D unitary Cooley-Tukey FFT
        cpu_fft4_axis_step(&mut psi, 0, false);
        cpu_fft4_axis_step(&mut psi, 2, false);
        cpu_fft4_axis_step(&mut psi, 4, false);
        // 3. Exact kinetic rotation
        for i in 0..64 {
            let theta = -e_kin[i] * dt;
            let (s, c) = theta.sin_cos();
            let a = psi[i];
            psi[i] = [a[0] * c - a[1] * s, a[0] * s + a[1] * c];
        }
        // 4. Inverse 3D unitary Cooley-Tukey FFT
        cpu_fft4_axis_step(&mut psi, 4, true);
        cpu_fft4_axis_step(&mut psi, 2, true);
        cpu_fft4_axis_step(&mut psi, 0, true);
        // 5. Second half potential kick
        for i in 0..64 {
            let theta = -0.5 * v_pot[i] * dt;
            let (s, c) = theta.sin_cos();
            let a = psi[i];
            psi[i] = [a[0] * c - a[1] * s, a[0] * s + a[1] * c];
        }
    }

    psi.iter().map(|a| a[0] * a[0] + a[1] * a[1]).sum()
}

/// CPU reference oracle verifying unitary 6-qubit `Rz-Ry + CZ` gate contraction (`QNT-13`).
pub fn evaluate_qubit_rz_ry_unitarity_cpu(theta_y: f32, phi_z: f32, steps: u32) -> f32 {
    let mut reg = [[0.0f32; 2]; 64];
    let mut norm0_sq = 0.0f32;
    for lid in 0u32..64u32 {
        let phase = lid as f32 * 0.21 + phi_z;
        let mag = (-0.04 * lid as f32).exp();
        let amp = [phase.cos() * mag, phase.sin() * mag];
        reg[lid as usize] = amp;
        norm0_sq += amp[0] * amp[0] + amp[1] * amp[1];
    }
    let inv_norm = 1.0 / norm0_sq.max(1.0e-12).sqrt();
    for amp in &mut reg {
        amp[0] *= inv_norm;
        amp[1] *= inv_norm;
    }

    for step in 0..steps.max(1) {
        for qb in 0u32..3u32 {
            let stride = 1u32 << qb;
            let (s, c) = (0.5 * (theta_y + qb as f32 * 0.25 + step as f32 * 0.1)).sin_cos();
            let mut next = reg;
            for lid in 0u32..64u32 {
                let partner = lid ^ stride;
                let lo = lid.min(partner) as usize;
                let hi = lid.max(partner) as usize;
                let a0 = reg[lo];
                let a1 = reg[hi];
                let is_one = (lid & stride) != 0;
                let mut updated = if is_one {
                    [a0[0] * s + a1[0] * c, a0[1] * s + a1[1] * c]
                } else {
                    [a0[0] * c - a1[0] * s, a0[1] * c - a1[1] * s]
                };
                if is_one && (lid & 32) != 0 {
                    updated = [-updated[0], -updated[1]];
                }
                next[lid as usize] = updated;
            }
            reg = next;
        }
    }

    reg.iter().map(|a| a[0] * a[0] + a[1] * a[1]).sum()
}

/// CPU reference oracle matching `qnt_l6_eval_dft_lda_gga_xc` (`QNT-04` Slater + PBE-GGA).
pub fn evaluate_dft_pbe_exchange_enhancement_cpu(rho_e: f32, grad_rho_mag: f32) -> (f32, f32) {
    let rho = rho_e.max(1.0e-7);
    let cx = -0.73855877_f32;
    let ex_lda = cx * rho.powf(4.0 / 3.0);
    let k_f_denom = (6.1873355_f32 * rho.powf(4.0 / 3.0)).max(1.0e-6);
    let s = (grad_rho_mag / k_f_denom).clamp(0.0, 8.0);
    let s2 = s * s;
    let kappa = 0.804_f32;
    let mu = 0.21951497_f32;
    let fx_pbe = 1.0 + kappa - kappa / (1.0 + (mu * s2) / kappa);
    (ex_lda * fx_pbe, fx_pbe)
}

/// CPU reference oracle matching `qnt_l6_eval_qed_casimir_vacuum` (`QNT-10` Casimir energy density).
pub fn evaluate_casimir_vacuum_energy_cpu(plate_sep_nm: f32, field_scale: f32) -> f32 {
    let d_um = plate_sep_nm.clamp(2.5, 400.0) * 0.01;
    let d2 = d_um * d_um;
    let d4 = (d2 * d2).max(1.0e-6);
    -(0.01370778 / d4) * field_scale.max(0.05)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wesl_domains::catalog::canonical_256_archetype_catalog;

    #[test]
    fn qnt_l6_catalog_codes_and_pod_roundtrip() {
        assert_eq!(QNT_L6_ARCHETYPE_CODES.len(), 14);
        assert_eq!(QNT_L6_ARCHETYPE_CODES[0], "QNT-01");
        assert_eq!(QNT_L6_ARCHETYPE_CODES[13], "QNT-14");

        let catalog = canonical_256_archetype_catalog();
        for (idx, spec) in QNT_L6_ARCHETYPE_SPECS.iter().enumerate() {
            assert_eq!(spec.local_index as usize, idx);
            assert_eq!(spec.code, QNT_L6_ARCHETYPE_CODES[idx]);
            let expected_code = format!("QNT-{:02}", idx + 1);
            assert_eq!(spec.code, expected_code);

            let cat_entry = &catalog[QNT_L6_BASE_OPCODE_U8 as usize + idx];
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
                WESL_TRIAD_QNT_L6_SRC.contains(spec.domain_kernel_fn),
                "qnt_l6.wesl must invoke `{}` for `{}`",
                spec.domain_kernel_fn,
                spec.code
            );
        }

        assert_eq!(core::mem::size_of::<QntL6TriadUniforms>(), 160);
        assert_eq!(core::mem::align_of::<QntL6TriadUniforms>(), 16);
        assert_eq!(core::mem::size_of::<QntL6QuantumState64>(), 64);
        assert_eq!(core::mem::align_of::<QntL6QuantumState64>(), 16);

        let mut u = QntL6TriadUniforms::from_archetype_code("QNT-08", 1920.0, 1080.0)
            .expect("QNT-08 must resolve")
            .with_lens_mode(5)
            .with_tdse_step(0.025, 1.0, 1.2, 0.9);
        u.set_viewport(2560.0, 1440.0);
        let u_bytes = u.as_abi_bytes();
        assert_eq!(u_bytes.len(), 160);
        assert_eq!(*bytemuck::from_bytes::<QntL6TriadUniforms>(u_bytes), u);
        assert_eq!(u.resolution_frame_dither[0], 2560.0);
        assert_eq!(u.resolution_frame_dither[1], 1440.0);
        assert_eq!(u.dispatch_flags[0], 7);
        assert_eq!(u.dispatch_flags[1], 5);

        let st = QntL6QuantumState64 {
            wavepacket_amp_norm: [0.6, 0.8, 1.0, 1.0],
            dft_orbital_metrics: [0.24, 0.88, -0.32, 1.45],
            spin_bloch_yield: [0.0, 0.70710677, 0.70710677, 0.48],
            qed_tensor_band: [-0.022, 0.36, 0.94, -1.25],
        };
        let st_bytes = st.as_abi_bytes();
        assert_eq!(st_bytes.len(), 64);
        assert_eq!(*bytemuck::from_bytes::<QntL6QuantumState64>(st_bytes), st);
    }

    #[test]
    fn qnt_l6_tdse_3d_and_statevector_cpu_unitarity_conserved() {
        for &steps in &[1u32, 8, 16, 64] {
            let norm_sq = evaluate_split_operator_tdse_3d_unitarity_cpu(steps, 0.04);
            let err = (norm_sq - 1.0).abs();
            let tol = 1.0e-5 * (steps as f32).sqrt();
            assert!(
                err < tol,
                "3D split-operator TDSE violated ||psi||^2 == 1 after {steps} steps: norm_sq={norm_sq}, err={err}, tol={tol}"
            );
        }

        let q_norm_sq = evaluate_qubit_rz_ry_unitarity_cpu(0.7853982, 0.5235988, 12);
        assert!(
            (q_norm_sq - 1.0).abs() < 1.0e-5,
            "6-qubit statevector gate contraction violated ||psi||^2 == 1: {q_norm_sq}"
        );

        let (ex_lda_lim, fx_0) = evaluate_dft_pbe_exchange_enhancement_cpu(0.25, 0.0);
        let (ex_gga, fx_grad) = evaluate_dft_pbe_exchange_enhancement_cpu(0.25, 0.85);
        assert!((fx_0 - 1.0).abs() < 1.0e-6);
        assert!(fx_grad > 1.0 && fx_grad < 1.804);
        assert!(ex_gga < ex_lda_lim);

        let u_close = evaluate_casimir_vacuum_energy_cpu(15.0, 1.0);
        let u_far = evaluate_casimir_vacuum_energy_cpu(30.0, 1.0);
        assert!(u_close < 0.0 && u_far < 0.0);
        assert!(((u_close / u_far) - 16.0).abs() < 1.0e-3);
    }

    #[cfg(feature = "prism-validate")]
    #[test]
    fn qnt_l6_prism_wgsl_struct_layouts_and_multi_backend_validate() {
        use crate::wesl_linker::{validate_linked_multi_backend, MultiBackendValidationConfig};

        let verified =
            verify_qnt_l6_layouts().expect("qnt_l6 WGSL structs must match Rust POD layouts");
        assert_eq!(verified.len(), 5);

        assert_eq!(verified[0].struct_name, "QntL6TriadUniforms");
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

        assert_eq!(verified[1].struct_name, "QntL6QuantumState64");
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

        assert_eq!(verified[2].struct_name, "QuantumOrbitalShell64");
        assert_eq!(verified[2].size, 64);
        assert_eq!(verified[2].align, 16);
        assert_eq!(verified[3].struct_name, "M64ConstitutiveAtom");
        assert_eq!(verified[3].size, 64);
        assert_eq!(verified[4].struct_name, "Emf64WaveAtom");
        assert_eq!(verified[4].size, 64);

        let linked =
            link_qnt_l6_triad(&BTreeMap::new()).expect("etalon::triads::qnt_l6 must link cleanly");
        assert!(!linked.wgsl.contains("import "));
        let report =
            validate_linked_multi_backend(&linked.wgsl, &MultiBackendValidationConfig::default())
                .expect("qnt_l6 triad must validate across WGSL, SPIR-V, and GLSL ES 3.00");
        assert_eq!(
            report.entry_points,
            vec![
                QNT_L6_COMPUTE_ENTRY,
                QNT_L6_FRAGMENT_ENTRY,
                QNT_L6_VERTEX_ENTRY,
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
                .any(|s| s.entry_point == QNT_L6_FRAGMENT_ENTRY && s.source.contains("usampler2D")),
            "GLSL ES 3.00 fragment shader must lower readonly storage buffers to usampler2D"
        );
    }

    #[cfg(feature = "prism-validate")]
    #[test]
    fn qnt_l6_specializes_across_h0_h3_h5_with_webgl2_es300() {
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

        let out_h0 = specialize_qnt_l6_for_anvil(&h0, &flags)
            .expect("H0 specialization including GLSL ES 3.00 must succeed");
        let out_h3 =
            specialize_qnt_l6_for_anvil(&h3, &flags).expect("H3 specialization must succeed");
        let out_h5 =
            specialize_qnt_l6_for_anvil(&h5, &flags).expect("H5 specialization must succeed");

        let expected_entries = vec![
            QNT_L6_COMPUTE_ENTRY.to_string(),
            QNT_L6_FRAGMENT_ENTRY.to_string(),
            QNT_L6_VERTEX_ENTRY.to_string(),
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
            .find(|ep| ep.entry_point == QNT_L6_FRAGMENT_ENTRY)
            .expect("H0 GLSL ES 3.00 must contain fs_qnt_l6_present");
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
            specialize_qnt_l6_for_anvil(&h0, &flags).expect("H0 repeat specialization");
        assert_eq!(out_h0, out_h0_repeat);
    }
}
