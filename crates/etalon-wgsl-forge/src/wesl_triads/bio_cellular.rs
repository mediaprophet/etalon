//! SOTA Three-Stage GPU Kernel Triad (`etalon::triads::bio_cellular`) covering 100% of
//! `BIO-01..16` (Molecular & Sub-Cellular Life Sciences).
//!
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
};
use crate::wesl_domains::register_etalon_domain_modules;
use crate::wesl_linker::{LinkedWeslShader, WeslError, WeslModuleRegistry};
use crate::wesl_stdlib::abi_compat::CanonicalAbiStruct;
#[cfg(feature = "prism-validate")]
use crate::wesl_stdlib::anvil_bridge::{specialize_wesl_for_anvil, SpecializedAnvilOutputs};

/// Canonical WESL module path for [`WESL_TRIAD_BIO_CELLULAR_SRC`].
pub const WESL_TRIAD_BIO_CELLULAR_MODULE: &str = "etalon::triads::bio_cellular";

/// Raw WESL source for `etalon::triads::bio_cellular`.
pub const WESL_TRIAD_BIO_CELLULAR_SRC: &str = include_str!("bio_cellular.wesl");

/// First canonical catalog `opcode_u8` in `BIO-01..16` (`BIO-01 = 0x06`, `BIO-16 = 0x15`).
pub const BIO_CELLULAR_BASE_OPCODE_U8: u32 = 6;

/// Ordered list of all 16 Molecular & Sub-Cellular Life Sciences archetype codes covered by this triad.
pub const BIO_CELLULAR_ARCHETYPE_CODES: [&str; 16] = [
    "BIO-01", "BIO-02", "BIO-03", "BIO-04", "BIO-05", "BIO-06", "BIO-07", "BIO-08", "BIO-09",
    "BIO-10", "BIO-11", "BIO-12", "BIO-13", "BIO-14", "BIO-15", "BIO-16",
];

/// Sorted `@compute @workgroup_size(64, 1, 1)` entry points forming the three-stage triad.
pub const BIO_CELLULAR_TRIAD_ENTRY_POINTS: [&str; 3] = [
    "cs_bio_triad_stage0_gather",
    "cs_bio_triad_stage1_solve",
    "cs_bio_triad_stage2_spectral",
];

/// Interpret `dispatch_meta[0]` as a local `0..=15` BIO index instead of canonical `6..=21`.
pub const BIO_DISPATCH_FLAG_LOCAL_OPCODE_0_15: u32 = 1u32 << 0;

/// Override uniform opcode per-atom using `(atom.epistemic_flags >> 16) & 0xFF`.
pub const BIO_DISPATCH_FLAG_PER_ATOM_OPCODE: u32 = 1u32 << 1;

/// Mark payload as representing a living natural person under BIO-30 Sanctuary protection.
pub const BIO_DISPATCH_FLAG_LIVING_NATURAL_PERSON: u32 = 1u32 << 2;

/// Mark explicit local clinical authorization (subject to `SANCTUARY_VIS_ONLY_GATE`).
pub const BIO_DISPATCH_FLAG_CLINICAL_SESSION_AUTH: u32 = 1u32 << 3;

/// Compute stage within the `etalon::triads::bio_cellular` GPU kernel triad.
#[repr(u32)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BioCellularTriadStage {
    Stage0Gather = 0,
    Stage1Solve = 1,
    Stage2SpectralEmit = 2,
}

impl BioCellularTriadStage {
    /// Returns the WGSL `@compute` entry-point name for this triad stage.
    #[inline]
    pub const fn entry_point(self) -> &'static str {
        match self {
            Self::Stage0Gather => "cs_bio_triad_stage0_gather",
            Self::Stage1Solve => "cs_bio_triad_stage1_solve",
            Self::Stage2SpectralEmit => "cs_bio_triad_stage2_spectral",
        }
    }
}

/// Canonical metadata record for each of the 16 `BIO-01..16` archetypes dispatched by the triad.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct BioCellularArchetypeSpec {
    pub local_index: u8,
    pub opcode_u8: u8,
    pub code: &'static str,
    pub canonical_spec_name: &'static str,
    pub domain_kernel_fn: &'static str,
    pub l0_l6_mask: u8,
    pub requires_sanctuary_gate: bool,
}

/// Full metadata table for `BIO-01..16` synchronized with `wesl_domains::archetype_table` and `catalog`.
pub const BIO_CELLULAR_ARCHETYPE_SPECS: [BioCellularArchetypeSpec; 16] = [
    BioCellularArchetypeSpec {
        local_index: 0,
        opcode_u8: 0x06,
        code: "BIO-01",
        canonical_spec_name: "etalon.bio.ses_connolly_sdfb_bake",
        domain_kernel_fn: "bio01_ses_connolly_smooth_min",
        l0_l6_mask: STRATUM_L3_MOLECULAR_CHEMICAL_KINETICS,
        requires_sanctuary_gate: false,
    },
    BioCellularArchetypeSpec {
        local_index: 1,
        opcode_u8: 0x07,
        code: "BIO-02",
        canonical_spec_name: "etalon.bio.poisson_boltzmann_electrostatics",
        domain_kernel_fn: "bio02_connolly_pb_potential",
        l0_l6_mask: STRATUM_L3_MOLECULAR_CHEMICAL_KINETICS,
        requires_sanctuary_gate: false,
    },
    BioCellularArchetypeSpec {
        local_index: 2,
        opcode_u8: 0x08,
        code: "BIO-03",
        canonical_spec_name: "etalon.bio.ribbon_secondary_cdag_synth",
        domain_kernel_fn: "bio03_ribbon_frenet_helix_radius",
        l0_l6_mask: STRATUM_L3_MOLECULAR_CHEMICAL_KINETICS,
        requires_sanctuary_gate: false,
    },
    BioCellularArchetypeSpec {
        local_index: 3,
        opcode_u8: 0x09,
        code: "BIO-04",
        canonical_spec_name: "etalon.bio.idr_ensemble_conformational_morph",
        domain_kernel_fn: "bio04_idr_conformational_rmsd_blend",
        l0_l6_mask: STRATUM_L3_MOLECULAR_CHEMICAL_KINETICS,
        requires_sanctuary_gate: false,
    },
    BioCellularArchetypeSpec {
        local_index: 4,
        opcode_u8: 0x0A,
        code: "BIO-05",
        canonical_spec_name: "etalon.bio.p64_ligand_pocket_dp4a_score",
        domain_kernel_fn: "bio05_ligand_pocket_lj_coulomb_kcal",
        l0_l6_mask: STRATUM_L3_MOLECULAR_CHEMICAL_KINETICS,
        requires_sanctuary_gate: false,
    },
    BioCellularArchetypeSpec {
        local_index: 5,
        opcode_u8: 0x0B,
        code: "BIO-06",
        canonical_spec_name: "etalon.bio.fret_jablonski_fluorescence_render",
        domain_kernel_fn: "bio06_jablonski_stokes_fluorescence4",
        l0_l6_mask: STRATUM_L3_MOLECULAR_CHEMICAL_KINETICS,
        requires_sanctuary_gate: false,
    },
    BioCellularArchetypeSpec {
        local_index: 6,
        opcode_u8: 0x0C,
        code: "BIO-07",
        canonical_spec_name: "etalon.bio.lipid_bilayer_helfrich_curvature",
        domain_kernel_fn: "bio07_helfrich_membrane_bending_energy",
        l0_l6_mask: STRATUM_L4_CELLULAR_TISSUE_MORPHOGENESIS,
        requires_sanctuary_gate: true,
    },
    BioCellularArchetypeSpec {
        local_index: 7,
        opcode_u8: 0x0D,
        code: "BIO-08",
        canonical_spec_name: "etalon.bio.cryoem_tomogram_isosurface_raymarch",
        domain_kernel_fn: "bio08_cryoem_ctf_contrast",
        l0_l6_mask: STRATUM_L4_CELLULAR_TISSUE_MORPHOGENESIS,
        requires_sanctuary_gate: true,
    },
    BioCellularArchetypeSpec {
        local_index: 8,
        opcode_u8: 0x0E,
        code: "BIO-09",
        canonical_spec_name: "etalon.bio.turing_gray_scott_surface_pde",
        domain_kernel_fn: "bio09_turing_morphogen_activator_inhibitor",
        l0_l6_mask: STRATUM_L4_CELLULAR_TISSUE_MORPHOGENESIS,
        requires_sanctuary_gate: true,
    },
    BioCellularArchetypeSpec {
        local_index: 9,
        opcode_u8: 0x0F,
        code: "BIO-10",
        canonical_spec_name: "etalon.bio.cytoskeleton_actin_mt_strands",
        domain_kernel_fn: "bio10_actin_treadmilling_length",
        l0_l6_mask: STRATUM_L4_CELLULAR_TISSUE_MORPHOGENESIS,
        requires_sanctuary_gate: true,
    },
    BioCellularArchetypeSpec {
        local_index: 10,
        opcode_u8: 0x10,
        code: "BIO-11",
        canonical_spec_name: "etalon.bio.mitotic_spindle_cytokinesis_xpbd",
        domain_kernel_fn: "bio11_mitotic_cytokinesis_furrow_r",
        l0_l6_mask: STRATUM_L4_CELLULAR_TISSUE_MORPHOGENESIS,
        requires_sanctuary_gate: true,
    },
    BioCellularArchetypeSpec {
        local_index: 11,
        opcode_u8: 0x11,
        code: "BIO-12",
        canonical_spec_name: "etalon.bio.mechanotransduction_yaptaz_ecm",
        domain_kernel_fn: "bio12_yaptaz_mechanotransduction_ratio",
        l0_l6_mask: STRATUM_L4_CELLULAR_TISSUE_MORPHOGENESIS,
        requires_sanctuary_gate: true,
    },
    BioCellularArchetypeSpec {
        local_index: 12,
        opcode_u8: 0x12,
        code: "BIO-13",
        canonical_spec_name: "etalon.bio.sprouting_angiogenesis_perfusion",
        domain_kernel_fn: "bio13_angiogenesis_vegf_poiseuille_flow",
        l0_l6_mask: STRATUM_L4_CELLULAR_TISSUE_MORPHOGENESIS,
        requires_sanctuary_gate: true,
    },
    BioCellularArchetypeSpec {
        local_index: 13,
        opcode_u8: 0x13,
        code: "BIO-14",
        canonical_spec_name: "etalon.bio.multispecies_biofilm_eps_quorum",
        domain_kernel_fn: "bio14_biofilm_quorum_ahl_switch",
        l0_l6_mask: STRATUM_L4_CELLULAR_TISSUE_MORPHOGENESIS,
        requires_sanctuary_gate: true,
    },
    BioCellularArchetypeSpec {
        local_index: 14,
        opcode_u8: 0x14,
        code: "BIO-15",
        canonical_spec_name: "etalon.bio.spatial_transcriptomics_velocity",
        domain_kernel_fn: "bio15_rna_velocity_splice_step",
        l0_l6_mask: STRATUM_L4_CELLULAR_TISSUE_MORPHOGENESIS,
        requires_sanctuary_gate: true,
    },
    BioCellularArchetypeSpec {
        local_index: 15,
        opcode_u8: 0x15,
        code: "BIO-16",
        canonical_spec_name: "etalon.bio.chromatin_hic_tad_polymer",
        domain_kernel_fn: "bio16_chromatin_hic_contact_prob",
        l0_l6_mask: STRATUM_L4_CELLULAR_TISSUE_MORPHOGENESIS,
        requires_sanctuary_gate: true,
    },
];

/// 128-byte (`8 x vec4`) 16-byte-aligned Rust POD mirror of `BioCellularTriadUniforms`.
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct BioCellularTriadUniforms {
    /// `[archetype_opcode, requested_iterations, stage_hint_and_frame, dispatch_flags]`
    pub dispatch_meta: [u32; 4],
    /// `[element_count, grid_nx, grid_ny, prng_seed]`
    pub domain_counts_seed: [u32; 4],
    /// `[dt_s, time_s, temperature_k, ionic_debye_kappa]`
    pub time_step_thermo: [f32; 4],
    /// `[solvent_probe_ang, solute_dielectric, solvent_dielectric, forster_r0_nm]`
    pub molecular_probe_elec: [f32; 4],
    /// `[helfrich_kappa_kt, spont_curv_c0, cryoem_defocus_ang, electron_lambda_ang]`
    pub membrane_cryoem_params: [f32; 4],
    /// `[rd_feed_f, rd_kill_k, g_actin_umolar, spindle_contractility]`
    pub morphogen_cytoskel_params: [f32; 4],
    /// `[ecm_stiffness_kpa, pressure_grad_pa, ahl_quorum_kd, tad_insulation_k]`
    pub tissue_ecm_vascular_params: [f32; 4],
    /// `[excite_lambda_nm, stokes_shift_nm, optical_gain, epistemic_uncertainty]`
    pub spectral_light_hero: [f32; 4],
}

const _: () = assert!(core::mem::size_of::<BioCellularTriadUniforms>() == 128);
const _: () = assert!(core::mem::align_of::<BioCellularTriadUniforms>() == 16);

impl CanonicalAbiStruct for BioCellularTriadUniforms {
    const WGSL_NAME: &'static str = "BioCellularTriadUniforms";
    const EXPECTED_SIZE: usize = 128;
    const EXPECTED_ALIGN: usize = 16;
}

impl Default for BioCellularTriadUniforms {
    fn default() -> Self {
        Self::for_opcode_stage(
            BIO_CELLULAR_BASE_OPCODE_U8,
            BioCellularTriadStage::Stage0Gather,
            64,
        )
    }
}

impl BioCellularTriadUniforms {
    /// Constructs biophysical triad uniforms for a canonical `BIO-01..16` opcode (`6..=21`) and stage.
    pub fn for_opcode_stage(
        canonical_opcode_u8: u32,
        stage: BioCellularTriadStage,
        element_count: u32,
    ) -> Self {
        let clamped_op = canonical_opcode_u8.clamp(
            BIO_CELLULAR_BASE_OPCODE_U8,
            BIO_CELLULAR_BASE_OPCODE_U8 + 15,
        );
        Self {
            dispatch_meta: [clamped_op, 0, stage as u32, 0],
            domain_counts_seed: [element_count, 8, 8, 0x51A9_4D01],
            time_step_thermo: [0.002, 0.0, 310.15, 0.104],
            molecular_probe_elec: [1.4, 4.0, 78.4, 5.2],
            membrane_cryoem_params: [20.0, 0.05, 15000.0, 0.0197],
            morphogen_cytoskel_params: [0.037, 0.060, 1.8, 0.62],
            tissue_ecm_vascular_params: [12.0, 450.0, 0.45, 0.78],
            spectral_light_hero: [488.0, 32.0, 1.25, 0.08],
        }
    }

    /// Constructs biophysical triad uniforms from an archetype code (`"BIO-01"` .. `"BIO-16"`).
    pub fn from_archetype_code(
        code: &str,
        stage: BioCellularTriadStage,
        element_count: u32,
    ) -> Option<Self> {
        let idx = BIO_CELLULAR_ARCHETYPE_CODES
            .iter()
            .position(|&c| c == code)?;
        Some(Self::for_opcode_stage(
            BIO_CELLULAR_BASE_OPCODE_U8 + idx as u32,
            stage,
            element_count,
        ))
    }

    /// Updates the triad stage hint and temporal frame index packed in `dispatch_meta[2]`.
    #[inline]
    pub fn set_stage_and_frame(&mut self, stage: BioCellularTriadStage, frame_index: u32) {
        self.dispatch_meta[2] = ((frame_index & 0x3FFF_FFFF) << 2) | (stage as u32 & 3);
    }

    /// Configures the BIO-30 Sanctuary natural-person shield bits in `dispatch_meta[3]`.
    #[inline]
    pub fn set_sanctuary_person_gate(
        &mut self,
        is_living_person: bool,
        explicit_clinical_session: bool,
    ) {
        self.dispatch_meta[3] &=
            !(BIO_DISPATCH_FLAG_LIVING_NATURAL_PERSON | BIO_DISPATCH_FLAG_CLINICAL_SESSION_AUTH);
        if is_living_person {
            self.dispatch_meta[3] |= BIO_DISPATCH_FLAG_LIVING_NATURAL_PERSON;
        }
        if explicit_clinical_session {
            self.dispatch_meta[3] |= BIO_DISPATCH_FLAG_CLINICAL_SESSION_AUTH;
        }
    }

    /// Resolves the `0..=15` index within `BIO-01..16` for uniform dispatch.
    #[inline]
    pub fn archetype_local_index(&self) -> usize {
        if (self.dispatch_meta[3] & BIO_DISPATCH_FLAG_LOCAL_OPCODE_0_15) != 0 {
            (self.dispatch_meta[0] & 15) as usize
        } else {
            self.dispatch_meta[0]
                .clamp(
                    BIO_CELLULAR_BASE_OPCODE_U8,
                    BIO_CELLULAR_BASE_OPCODE_U8 + 15,
                )
                .saturating_sub(BIO_CELLULAR_BASE_OPCODE_U8) as usize
        }
    }
}

/// 64-byte (`4 x vec4`) 16-byte-aligned Rust POD mirror of `BioCellularStateAtom`.
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct BioCellularStateAtom {
    /// `[x, y, z, radius_or_potential_phi]`
    pub pos_or_coord_scalar: [f32; 4],
    /// `[vx_or_gx, vy_or_gy, vz_or_gz, energy_or_curvature]`
    pub vel_or_grad_aux: [f32; 4],
    /// `[primary_conc_u_or_vm, secondary_conc_v_or_s, flux_or_conductance, residual_or_order]`
    pub field_concentrations: [f32; 4],
    /// `[bio_local_idx_0_15, stage_completed_mask, packed_pharmacophore_or_flags, epistemic_and_sanctuary_bits]`
    pub triad_meta_u32: [u32; 4],
}

const _: () = assert!(core::mem::size_of::<BioCellularStateAtom>() == 64);
const _: () = assert!(core::mem::align_of::<BioCellularStateAtom>() == 16);

impl CanonicalAbiStruct for BioCellularStateAtom {
    const WGSL_NAME: &'static str = "BioCellularStateAtom";
    const EXPECTED_SIZE: usize = 64;
    const EXPECTED_ALIGN: usize = 16;
}

/// Registers `etalon::triads::bio_cellular` inside an existing [`WeslModuleRegistry`].
pub fn register_bio_cellular_triad(registry: &mut WeslModuleRegistry) -> Result<(), WeslError> {
    registry.register_or_replace(WESL_TRIAD_BIO_CELLULAR_MODULE, WESL_TRIAD_BIO_CELLULAR_SRC)
}

/// Links `etalon::triads::bio_cellular` together with `etalon::anvil::overrides`,
/// `etalon::std::*`, and `etalon::domain::bio`.
pub fn link_bio_cellular_triad(
    flags: &BTreeMap<String, bool>,
) -> Result<LinkedWeslShader, WeslError> {
    let mut registry = WeslModuleRegistry::new();
    register_etalon_domain_modules(&mut registry)?;
    register_bio_cellular_triad(&mut registry)?;
    registry.link(WESL_TRIAD_BIO_CELLULAR_MODULE, flags)
}

/// Verifies that `BioCellularTriadUniforms` (128B) and `BioCellularStateAtom` (64B) match
/// the linked WGSL layouts computed by Prism's `Layouter`.
#[cfg(feature = "prism-validate")]
pub fn verify_bio_cellular_triad_layouts() -> Result<Vec<VerifiedStructLayout>, LayoutMismatchError>
{
    let linked = link_bio_cellular_triad(&BTreeMap::new())
        .map_err(|err| LayoutMismatchError::WgslParse(err.to_string()))?;
    let wgsl = &linked.wgsl;

    let mut verified = Vec::with_capacity(2);
    verified.push(verify_wgsl_struct_layout(
        wgsl,
        "BioCellularTriadUniforms",
        size_of::<BioCellularTriadUniforms>(),
        align_of::<BioCellularTriadUniforms>(),
        &[
            (
                "dispatch_meta",
                offset_of!(BioCellularTriadUniforms, dispatch_meta),
            ),
            (
                "domain_counts_seed",
                offset_of!(BioCellularTriadUniforms, domain_counts_seed),
            ),
            (
                "time_step_thermo",
                offset_of!(BioCellularTriadUniforms, time_step_thermo),
            ),
            (
                "molecular_probe_elec",
                offset_of!(BioCellularTriadUniforms, molecular_probe_elec),
            ),
            (
                "membrane_cryoem_params",
                offset_of!(BioCellularTriadUniforms, membrane_cryoem_params),
            ),
            (
                "morphogen_cytoskel_params",
                offset_of!(BioCellularTriadUniforms, morphogen_cytoskel_params),
            ),
            (
                "tissue_ecm_vascular_params",
                offset_of!(BioCellularTriadUniforms, tissue_ecm_vascular_params),
            ),
            (
                "spectral_light_hero",
                offset_of!(BioCellularTriadUniforms, spectral_light_hero),
            ),
        ],
    )?);

    verified.push(verify_wgsl_struct_layout(
        wgsl,
        "BioCellularStateAtom",
        size_of::<BioCellularStateAtom>(),
        align_of::<BioCellularStateAtom>(),
        &[
            (
                "pos_or_coord_scalar",
                offset_of!(BioCellularStateAtom, pos_or_coord_scalar),
            ),
            (
                "vel_or_grad_aux",
                offset_of!(BioCellularStateAtom, vel_or_grad_aux),
            ),
            (
                "field_concentrations",
                offset_of!(BioCellularStateAtom, field_concentrations),
            ),
            (
                "triad_meta_u32",
                offset_of!(BioCellularStateAtom, triad_meta_u32),
            ),
        ],
    )?);

    Ok(verified)
}

/// Links and specializes `etalon::triads::bio_cellular` for an [`AnvilPipelineOverrides`] target.
#[cfg(feature = "prism-validate")]
pub fn specialize_bio_cellular_triad_for_anvil(
    overrides: &AnvilPipelineOverrides,
    flags: &BTreeMap<String, bool>,
) -> Result<SpecializedAnvilOutputs, WeslError> {
    let linked = link_bio_cellular_triad(flags)?;
    specialize_wesl_for_anvil(&linked.wgsl, overrides)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wesl_domains::catalog::canonical_256_archetype_catalog;

    #[test]
    fn bio_cellular_pod_layouts_opcodes_and_catalog_match() {
        assert_eq!(core::mem::size_of::<BioCellularTriadUniforms>(), 128);
        assert_eq!(core::mem::align_of::<BioCellularTriadUniforms>(), 16);
        assert_eq!(core::mem::size_of::<BioCellularStateAtom>(), 64);
        assert_eq!(core::mem::align_of::<BioCellularStateAtom>(), 16);

        assert_eq!(BIO_CELLULAR_ARCHETYPE_CODES.len(), 16);
        assert_eq!(BIO_CELLULAR_ARCHETYPE_CODES[0], "BIO-01");
        assert_eq!(BIO_CELLULAR_ARCHETYPE_CODES[15], "BIO-16");

        let catalog = canonical_256_archetype_catalog();
        for (i, spec) in BIO_CELLULAR_ARCHETYPE_SPECS.iter().enumerate() {
            assert_eq!(spec.local_index as usize, i);
            assert_eq!(spec.code, BIO_CELLULAR_ARCHETYPE_CODES[i]);
            let cat_entry = &catalog[BIO_CELLULAR_BASE_OPCODE_U8 as usize + i];
            assert_eq!(cat_entry.opcode_u8, spec.opcode_u8);
            assert_eq!(cat_entry.code, spec.code);
            assert_eq!(cat_entry.canonical_spec_name, spec.canonical_spec_name);
            assert_eq!(cat_entry.wesl_kernel_fn, spec.domain_kernel_fn);
            assert_eq!(cat_entry.l0_l6_mask, spec.l0_l6_mask);
            assert_eq!(
                cat_entry.requires_sanctuary_gate,
                spec.requires_sanctuary_gate
            );

            let mut u = BioCellularTriadUniforms::from_archetype_code(
                spec.code,
                BioCellularTriadStage::Stage1Solve,
                256,
            )
            .expect("all BIO-01..16 codes must resolve");
            assert_eq!(u.archetype_local_index(), i);
            u.set_stage_and_frame(BioCellularTriadStage::Stage2SpectralEmit, 9);
            assert_eq!(u.dispatch_meta[2], (9 << 2) | 2);
            u.set_sanctuary_person_gate(true, false);
            assert_ne!(
                u.dispatch_meta[3] & BIO_DISPATCH_FLAG_LIVING_NATURAL_PERSON,
                0
            );
            assert_eq!(
                u.dispatch_meta[3] & BIO_DISPATCH_FLAG_CLINICAL_SESSION_AUTH,
                0
            );

            let bytes = u.as_abi_bytes();
            assert_eq!(bytes.len(), 128);
            assert_eq!(*bytemuck::from_bytes::<BioCellularTriadUniforms>(bytes), u);
        }

        let st = BioCellularStateAtom {
            pos_or_coord_scalar: [1.2, 2.3, 3.4, -0.45],
            vel_or_grad_aux: [0.1, -0.2, 0.3, 1.8],
            field_concentrations: [0.55, 0.25, 0.12, 0.01],
            triad_meta_u32: [5, 7, 0x1122_3344, 2],
        };
        let st_bytes = st.as_abi_bytes();
        assert_eq!(st_bytes.len(), 64);
        assert_eq!(*bytemuck::from_bytes::<BioCellularStateAtom>(st_bytes), st);
    }

    #[cfg(feature = "prism-validate")]
    #[test]
    fn bio_cellular_prism_wgsl_struct_layouts_match_rust_pods() {
        let verified = verify_bio_cellular_triad_layouts()
            .expect("bio_cellular WGSL structs must match Rust POD layouts");
        assert_eq!(verified.len(), 2);

        assert_eq!(verified[0].struct_name, "BioCellularTriadUniforms");
        assert_eq!(verified[0].size, 128);
        assert_eq!(verified[0].align, 16);
        assert_eq!(
            verified[0]
                .fields
                .iter()
                .map(|f| f.offset)
                .collect::<Vec<_>>(),
            vec![0, 16, 32, 48, 64, 80, 96, 112]
        );

        assert_eq!(verified[1].struct_name, "BioCellularStateAtom");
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
    }

    #[cfg(feature = "prism-validate")]
    #[test]
    fn bio_cellular_triad_validates_wgsl_and_spirv() {
        use crate::wesl_linker::{validate_linked_multi_backend, MultiBackendValidationConfig};

        let linked = link_bio_cellular_triad(&BTreeMap::new())
            .expect("etalon::triads::bio_cellular must link cleanly");
        let cfg = MultiBackendValidationConfig {
            validate_glsl_es300: false,
            ..Default::default()
        };
        let report = validate_linked_multi_backend(&linked.wgsl, &cfg)
            .expect("bio_cellular compute triad must pass WGSL and SPIR-V validation");
        assert_eq!(report.entry_points, BIO_CELLULAR_TRIAD_ENTRY_POINTS);
        assert_eq!(report.binding_count, 7);
        let spirv = report.spirv_words.expect("SPIR-V words must be emitted");
        assert_eq!(spirv.first().copied(), Some(0x0723_0203));
    }

    #[cfg(feature = "prism-validate")]
    #[test]
    fn bio_cellular_triad_specializes_across_h0_h3_h5_with_distinct_spirv() {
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
            specialize_bio_cellular_triad_for_anvil(&h0, &flags).expect("H0 bio triad specialize");
        let out_h3 =
            specialize_bio_cellular_triad_for_anvil(&h3, &flags).expect("H3 bio triad specialize");
        let out_h5 =
            specialize_bio_cellular_triad_for_anvil(&h5, &flags).expect("H5 bio triad specialize");

        let all = [&out_h0, &out_h3, &out_h5];
        let mut spv_hashes = Vec::with_capacity(all.len());
        for out in all {
            assert_eq!(out.spirv_words.first().copied(), Some(0x0723_0203));
            assert_eq!(out.entry_points, BIO_CELLULAR_TRIAD_ENTRY_POINTS);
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

        let out_h5_repeat = specialize_bio_cellular_triad_for_anvil(&h5, &flags)
            .expect("H5 bio triad repeat specialize");
        assert_eq!(out_h5, out_h5_repeat);
    }
}
