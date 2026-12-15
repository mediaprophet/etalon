//! Etalon WESL SOTA Triad (`etalon::triads::flo_dynamics`):
//! 100% of `FLO-01..14` (Flora Morphogenesis, Xylogenesis, Hydraulics, Rhizosphere,
//! Vogel Wind, Turgor & Pyrolysis) host ABI mirrors, WESL linker integration,
//! CPU biophysical reference oracles, and Anvil `H0..H5` specialization checks.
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
    STRATUM_L2_SOFT_BODY_FLUID_CONTINUUM, STRATUM_L3_MOLECULAR_CHEMICAL_KINETICS,
    STRATUM_L4_CELLULAR_TISSUE_MORPHOGENESIS, STRATUM_L5_ECOLOGICAL_GEOMORPHIC_PLANETARY,
};
use crate::wesl_domains::register_etalon_domain_modules;
use crate::wesl_linker::{LinkedWeslShader, WeslError, WeslModuleRegistry};
use crate::wesl_stdlib::abi_compat::CanonicalAbiStruct;
#[cfg(feature = "prism-validate")]
use crate::wesl_stdlib::anvil_bridge::{specialize_wesl_for_anvil, SpecializedAnvilOutputs};

/// Canonical WESL module path for [`WESL_TRIAD_FLO_DYNAMICS_SRC`].
pub const WESL_TRIAD_FLO_DYNAMICS_MODULE: &str = "etalon::triads::flo_dynamics";

/// Raw WESL source for `etalon::triads::flo_dynamics`.
pub const WESL_TRIAD_FLO_DYNAMICS_SRC: &str = include_str!("flo_dynamics.wesl");

/// First canonical catalog `opcode_u8` in `FLO-01..14` (`FLO-01 = 0x46 = 70`, `FLO-14 = 0x53 = 83`).
pub const FLO_DYNAMICS_BASE_OPCODE_U8: u32 = 70;

/// Composite selector dispatching all 14 archetypes across lanes (`counts_seed_flags[1] >= 14`).
pub const FLO_DYNAMICS_ARCHETYPE_ALL_COMPOSITE: u32 = 14;

/// Enables per-node archetype override from `topo_meta_u32.z` bits `16..23` (`counts_seed_flags[3]` bit 1).
pub const FLO_FLAG_PER_NODE_ARCHETYPE: u32 = 1u32 << 1;

/// Activates wildfire pyrolysis / bark char thermal shock (`counts_seed_flags[3]` bit 2).
pub const FLO_FLAG_PYROLYSIS_EVENT: u32 = 1u32 << 2;

/// Activates samara / pappus propagule aerodynamic dispersal (`counts_seed_flags[3]` bit 3).
pub const FLO_FLAG_SAMARA_DISPERSAL: u32 = 1u32 << 3;

/// Ordered archetype codes `FLO-01..14` covered by this three-stage GPU triad.
pub const FLO_DYNAMICS_ARCHETYPE_CODES: [&str; 14] = [
    "FLO-01", "FLO-02", "FLO-03", "FLO-04", "FLO-05", "FLO-06", "FLO-07", "FLO-08", "FLO-09",
    "FLO-10", "FLO-11", "FLO-12", "FLO-13", "FLO-14",
];

/// Sorted `@compute @workgroup_size(64, 1, 1)` entry points forming the three-stage `FLO-01..14` triad.
pub const FLO_DYNAMICS_STAGE_ENTRY_POINTS: [&str; 3] = [
    "cs_flo_dynamics_stage1_morpho_xylogenesis",
    "cs_flo_dynamics_stage2_hydraulics_metabolism",
    "cs_flo_dynamics_stage3_wind_fracture_turgor",
];

/// Compute stage within `etalon::triads::flo_dynamics`.
#[repr(u32)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FloDynamicsTriadStage {
    Stage1MorphoXylogenesis = 0,
    Stage2HydraulicsMetabolism = 1,
    Stage3WindFractureTurgor = 2,
}

impl FloDynamicsTriadStage {
    /// Returns the WGSL `@compute` entry-point name for this triad stage.
    #[inline]
    pub const fn entry_point(self) -> &'static str {
        match self {
            Self::Stage1MorphoXylogenesis => "cs_flo_dynamics_stage1_morpho_xylogenesis",
            Self::Stage2HydraulicsMetabolism => "cs_flo_dynamics_stage2_hydraulics_metabolism",
            Self::Stage3WindFractureTurgor => "cs_flo_dynamics_stage3_wind_fracture_turgor",
        }
    }
}

/// Canonical metadata record for each `FLO-01..14` archetype synchronized with `archetype_table.rs` and `catalog.rs`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct FloDynamicsArchetypeSpec {
    pub local_index: u8,
    pub opcode_u8: u8,
    pub code: &'static str,
    pub canonical_spec_name: &'static str,
    pub domain_kernel_fn: &'static str,
    pub l0_l6_mask: u8,
}

/// Canonical 14-entry `FLO-01..14` metadata table.
pub const FLO_DYNAMICS_ARCHETYPE_SPECS: [FloDynamicsArchetypeSpec; 14] = [
    FloDynamicsArchetypeSpec {
        local_index: 0,
        opcode_u8: 0x46,
        code: "FLO-01",
        canonical_spec_name: "etalon.flora.parametric_lsystem_space_colonize",
        domain_kernel_fn: "flo01_space_colonization_attractor_pull",
        l0_l6_mask: STRATUM_L4_CELLULAR_TISSUE_MORPHOGENESIS,
    },
    FloDynamicsArchetypeSpec {
        local_index: 1,
        opcode_u8: 0x47,
        code: "FLO-02",
        canonical_spec_name: "etalon.flora.allometric_da_vinci_pipe_mesh",
        domain_kernel_fn: "flo02_davinci_pipe_parent_radius",
        l0_l6_mask: STRATUM_L4_CELLULAR_TISSUE_MORPHOGENESIS,
    },
    FloDynamicsArchetypeSpec {
        local_index: 2,
        opcode_u8: 0x48,
        code: "FLO-03",
        canonical_spec_name: "etalon.flora.xylogenesis_cambium_reaction_wood",
        domain_kernel_fn: "flo03_cambium_reaction_wood_ring",
        l0_l6_mask: STRATUM_L4_CELLULAR_TISSUE_MORPHOGENESIS,
    },
    FloDynamicsArchetypeSpec {
        local_index: 3,
        opcode_u8: 0x49,
        code: "FLO-04",
        canonical_spec_name: "etalon.flora.xylem_cohesion_tension_munch_phloem",
        domain_kernel_fn: "flo04_xylem_cavitation_plc",
        l0_l6_mask: STRATUM_L4_CELLULAR_TISSUE_MORPHOGENESIS,
    },
    FloDynamicsArchetypeSpec {
        local_index: 4,
        opcode_u8: 0x4A,
        code: "FLO-05",
        canonical_spec_name: "etalon.flora.farquhar_fvcb_stomatal_sif_emf",
        domain_kernel_fn: "flo05_farquhar_photosynthesis_rate",
        l0_l6_mask: STRATUM_L3_MOLECULAR_CHEMICAL_KINETICS
            | STRATUM_L4_CELLULAR_TISSUE_MORPHOGENESIS,
    },
    FloDynamicsArchetypeSpec {
        local_index: 5,
        opcode_u8: 0x4B,
        code: "FLO-06",
        canonical_spec_name: "etalon.flora.phyllotaxis_golden_spiral_floral_organ",
        domain_kernel_fn: "flo06_vogel_golden_spiral_organ_xy",
        l0_l6_mask: STRATUM_L4_CELLULAR_TISSUE_MORPHOGENESIS,
    },
    FloDynamicsArchetypeSpec {
        local_index: 6,
        opcode_u8: 0x4C,
        code: "FLO-07",
        canonical_spec_name: "etalon.flora.phenology_senescence_pigment_shift",
        domain_kernel_fn: "flo07_senescence_pigment_evolution",
        l0_l6_mask: STRATUM_L3_MOLECULAR_CHEMICAL_KINETICS
            | STRATUM_L4_CELLULAR_TISSUE_MORPHOGENESIS,
    },
    FloDynamicsArchetypeSpec {
        local_index: 7,
        opcode_u8: 0x4D,
        code: "FLO-08",
        canonical_spec_name: "etalon.flora.root_hydrotropism_soil_impedance",
        domain_kernel_fn: "flo08_root_hydrotropism_steer",
        l0_l6_mask: STRATUM_L5_ECOLOGICAL_GEOMORPHIC_PLANETARY,
    },
    FloDynamicsArchetypeSpec {
        local_index: 8,
        opcode_u8: 0x4E,
        code: "FLO-09",
        canonical_spec_name: "etalon.flora.mycorrhizal_hyphae_nutrient_trade",
        domain_kernel_fn: "flo09_mycorrhizal_carbon_phosphorus_exchange",
        l0_l6_mask: STRATUM_L5_ECOLOGICAL_GEOMORPHIC_PLANETARY,
    },
    FloDynamicsArchetypeSpec {
        local_index: 9,
        opcode_u8: 0x4F,
        code: "FLO-10",
        canonical_spec_name: "etalon.flora.seed_samara_pappus_dispersal",
        domain_kernel_fn: "flo10_samara_autorotation_drift",
        l0_l6_mask: STRATUM_L5_ECOLOGICAL_GEOMORPHIC_PLANETARY,
    },
    FloDynamicsArchetypeSpec {
        local_index: 10,
        opcode_u8: 0x50,
        code: "FLO-11",
        canonical_spec_name: "etalon.flora.cosserat_hierarchical_wind_sway",
        domain_kernel_fn: "flo11_cosserat_vogel_streamline_drag",
        l0_l6_mask: STRATUM_L2_SOFT_BODY_FLUID_CONTINUUM,
    },
    FloDynamicsArchetypeSpec {
        local_index: 11,
        opcode_u8: 0x51,
        code: "FLO-12",
        canonical_spec_name: "etalon.flora.branch_fracture_windthrow_rootplate",
        domain_kernel_fn: "flo12_branch_mor_fracture_ratio",
        l0_l6_mask: STRATUM_L2_SOFT_BODY_FLUID_CONTINUUM,
    },
    FloDynamicsArchetypeSpec {
        local_index: 12,
        opcode_u8: 0x52,
        code: "FLO-13",
        canonical_spec_name: "etalon.flora.turgor_wilt_leaf_curl_deformation",
        domain_kernel_fn: "flo13_turgor_wilt_leaf_curl",
        l0_l6_mask: STRATUM_L2_SOFT_BODY_FLUID_CONTINUUM,
    },
    FloDynamicsArchetypeSpec {
        local_index: 13,
        opcode_u8: 0x53,
        code: "FLO-14",
        canonical_spec_name: "etalon.flora.foliage_contact_bend_trail_trample",
        domain_kernel_fn: "flo14_foliage_contact_bend_push",
        l0_l6_mask: STRATUM_L2_SOFT_BODY_FLUID_CONTINUUM,
    },
];

/// 160-byte (`10 x vec4`) 16-byte-aligned Rust POD mirror of `FloDynamicsTriadUniforms`.
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct FloDynamicsTriadUniforms {
    /// `[time_s, dt_s, wind_speed_ms, wind_azimuth_rad]`
    pub sim_time_dt_wind_u: [f32; 4],
    /// `[wind_x_ms, wind_y_ms, wind_z_ms, vpd_kpa]`
    pub wind_vec_gust_vpd: [f32; 4],
    /// `[uv_wm2, par_wm2, nir_wm2, lwir_wm2]`
    pub canopy_irrad_flux: [f32; 4],
    /// `[leaf_temp_k, ci_pa, vcmax25_umol, autumn_progress01]`
    pub photosynth_pheno: [f32; 4],
    /// `[soil_psi_mpa, xylem_p50_mpa, cavitation_slope_a, turgor_loss_point_mpa]`
    pub hydraulics_turgor: [f32; 4],
    /// `[attractor_kill_dist_m, growth_step_m, pipe_exp_n, spiral_scale_c]`
    pub morpho_allometry: [f32; 4],
    /// `[soil_penetration_mpa, root_anchorage_kpa, mycorrhizal_trade_rate, fungal_p_supply_mol]`
    pub rhizosphere_trade: [f32; 4],
    /// `[branch_mor_mpa, collider_radius_m, fire_surface_temp_k, fire_duration_s]`
    pub fracture_contact_fire: [f32; 4],
    /// `[collider_x_m, collider_y_m, collider_z_m, bark_thickness_cm]`
    pub collider_pos_bark: [f32; 4],
    /// `[node_count, archetype_selector_0_14, frame_seed, dispatch_flags]`
    pub counts_seed_flags: [u32; 4],
}

const _: () = assert!(core::mem::size_of::<FloDynamicsTriadUniforms>() == 160);
const _: () = assert!(core::mem::align_of::<FloDynamicsTriadUniforms>() == 16);

impl CanonicalAbiStruct for FloDynamicsTriadUniforms {
    const WGSL_NAME: &'static str = "FloDynamicsTriadUniforms";
    const EXPECTED_SIZE: usize = 160;
    const EXPECTED_ALIGN: usize = 16;
}

impl Default for FloDynamicsTriadUniforms {
    fn default() -> Self {
        Self::canonical_for_count(256)
    }
}

impl FloDynamicsTriadUniforms {
    /// Builds physically calibrated botanical defaults for `node_count` canopy/root elements.
    pub fn canonical_for_count(node_count: u32) -> Self {
        Self {
            sim_time_dt_wind_u: [0.0, 1.0 / 60.0, 6.5, 0.35],
            wind_vec_gust_vpd: [6.1, 0.15, 2.2, 1.45],
            canopy_irrad_flux: [24.0, 410.0, 360.0, 335.0],
            photosynth_pheno: [298.15, 28.0, 68.0, 0.08],
            hydraulics_turgor: [-0.35, -3.2, 2.4, 1.65],
            morpho_allometry: [0.18, 0.12, 2.4, 0.085],
            rhizosphere_trade: [1.4, 48.0, 0.22, 0.45],
            fracture_contact_fire: [58.0, 0.45, 296.15, 1.0],
            collider_pos_bark: [0.0, -5.0, 0.0, 2.4],
            counts_seed_flags: [node_count, FLO_DYNAMICS_ARCHETYPE_ALL_COMPOSITE, 1, 0],
        }
    }

    /// Constructs uniforms targeting a specific `"FLO-01"` .. `"FLO-14"` archetype code.
    pub fn from_archetype_code(code: &str, node_count: u32) -> Option<Self> {
        let idx = FLO_DYNAMICS_ARCHETYPE_CODES
            .iter()
            .position(|&c| c == code)?;
        let mut out = Self::canonical_for_count(node_count);
        out.counts_seed_flags[1] = idx as u32;
        Some(out)
    }

    /// Configures wildfire pyrolysis / bark char thermal stress parameters.
    pub fn with_wildfire_pyrolysis(
        mut self,
        surface_temp_k: f32,
        bark_thickness_cm: f32,
        duration_s: f32,
    ) -> Self {
        self.fracture_contact_fire[2] = surface_temp_k.max(250.0);
        self.fracture_contact_fire[3] = duration_s.max(0.1);
        self.collider_pos_bark[3] = bark_thickness_cm.max(0.05);
        self.counts_seed_flags[3] |= FLO_FLAG_PYROLYSIS_EVENT;
        self
    }
}

/// 160-byte (`10 x vec4`) 16-byte-aligned Rust POD mirror of `FloDynamicsNodeState`.
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct FloDynamicsNodeState {
    /// `[pos_x_m, pos_y_m, pos_z_m, organ_radius_m]`
    pub pos_radius: [f32; 4],
    /// `[vel_x_ms, vel_y_ms, vel_z_ms, internode_len_m]`
    pub vel_length: [f32; 4],
    /// `[attractor_x_m, attractor_y_m, attractor_z_m, cumulative_lai]`
    pub attractor_tropism: [f32; 4],
    /// `[cambium_ring_mm, chl_ug_cm2, carot_ug_cm2, antho_ug_cm2]`
    pub cambium_pigments: [f32; 4],
    /// `[xylem_psi_mpa, cavitation_plc, phloem_sucrose_mol, phloem_turgor_mpa]`
    pub xylem_phloem_state: [f32; 4],
    /// `[a_net_umol, g_stomatal, fungal_p_mol, root_anchorage_nm]`
    pub stomata_rhizo_state: [f32; 4],
    /// `[vogel_b_exp, drag_force_n, mor_fracture_ratio, wilt_curl_deficit]`
    pub vogel_fracture_state: [f32; 4],
    /// `[cambium_temp_k, char_depth_cm, epicormic_viable01, contact_deflect_m]`
    pub pyrolysis_contact_state: [f32; 4],
    /// `[rest_x_m, rest_y_m, rest_z_m, stiffness_young_gpa]`
    pub rest_pos_stiffness: [f32; 4],
    /// `[node_id, parent_idx, packed_order_phyllo_arch_stage, organ_flags_u32]`
    pub topo_meta_u32: [u32; 4],
}

const _: () = assert!(core::mem::size_of::<FloDynamicsNodeState>() == 160);
const _: () = assert!(core::mem::align_of::<FloDynamicsNodeState>() == 16);

impl CanonicalAbiStruct for FloDynamicsNodeState {
    const WGSL_NAME: &'static str = "FloDynamicsNodeState";
    const EXPECTED_SIZE: usize = 160;
    const EXPECTED_ALIGN: usize = 16;
}

impl FloDynamicsNodeState {
    /// Packs `(branch_order, phyllotaxis_idx, local_archetype_0_13, stage_mask)` into `topo_meta_u32[2]`.
    #[inline]
    pub const fn pack_order_phyllo_arch_stage(
        branch_order: u8,
        phyllotaxis_idx: u8,
        local_archetype_0_13: u8,
        stage_mask: u8,
    ) -> u32 {
        (branch_order as u32 & 3)
            | ((phyllotaxis_idx as u32) << 8)
            | ((local_archetype_0_13 as u32) << 16)
            | ((stage_mask as u32) << 24)
    }
}

/// 96-byte (`6 x vec4`) 16-byte-aligned Rust POD mirror of `FloDynamicsVertexOut`.
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct FloDynamicsVertexOut {
    /// `[world_x_m, world_y_m, world_z_m, pipe_radius_m]`
    pub world_pos_radius: [f32; 4],
    /// `[norm_x, norm_y, norm_z, wilt_curl_y_m]`
    pub world_normal_curl: [f32; 4],
    /// `[xylem_psi_mpa, cavitation_plc, a_net_umol, g_stomatal]`
    pub hydraulics_photosynth: [f32; 4],
    /// `[phloem_sucrose_mol, phloem_turgor_mpa, root_anchorage_nm, soil_moisture01]`
    pub phloem_rhizo_metrics: [f32; 4],
    /// `[drag_force_n, combined_failure_ratio, char_depth_cm, epicormic_viable01]`
    pub vogel_fracture_pyro: [f32; 4],
    /// `[archetype_idx_0_13, branch_order, status_flags_u32, tier_assurance_packed]`
    pub telemetry_u32: [u32; 4],
}

const _: () = assert!(core::mem::size_of::<FloDynamicsVertexOut>() == 96);
const _: () = assert!(core::mem::align_of::<FloDynamicsVertexOut>() == 16);

impl CanonicalAbiStruct for FloDynamicsVertexOut {
    const WGSL_NAME: &'static str = "FloDynamicsVertexOut";
    const EXPECTED_SIZE: usize = 96;
    const EXPECTED_ALIGN: usize = 16;
}

/// Registers `etalon::triads::flo_dynamics` inside an existing [`WeslModuleRegistry`].
pub fn register_flo_dynamics_triad(registry: &mut WeslModuleRegistry) -> Result<(), WeslError> {
    registry.register_or_replace(WESL_TRIAD_FLO_DYNAMICS_MODULE, WESL_TRIAD_FLO_DYNAMICS_SRC)
}

/// Links `etalon::triads::flo_dynamics` with `etalon::anvil::overrides`, `etalon::std::*`, and `etalon::domain::flora`.
pub fn link_flo_dynamics_triad(
    flags: &BTreeMap<String, bool>,
) -> Result<LinkedWeslShader, WeslError> {
    let mut registry = WeslModuleRegistry::new();
    register_etalon_domain_modules(&mut registry)?;
    register_flo_dynamics_triad(&mut registry)?;
    registry.link(WESL_TRIAD_FLO_DYNAMICS_MODULE, flags)
}

/// Verifies `FloDynamicsTriadUniforms` (160B), `FloDynamicsNodeState` (160B), and
/// `FloDynamicsVertexOut` (96B) against Prism's linked WGSL `Layouter`.
#[cfg(feature = "prism-validate")]
pub fn verify_flo_dynamics_wgsl_layouts() -> Result<Vec<VerifiedStructLayout>, LayoutMismatchError>
{
    let linked = link_flo_dynamics_triad(&BTreeMap::new())
        .map_err(|err| LayoutMismatchError::WgslParse(err.to_string()))?;
    let wgsl = &linked.wgsl;

    let mut verified = Vec::with_capacity(3);
    verified.push(verify_wgsl_struct_layout(
        wgsl,
        "FloDynamicsTriadUniforms",
        size_of::<FloDynamicsTriadUniforms>(),
        align_of::<FloDynamicsTriadUniforms>(),
        &[
            (
                "sim_time_dt_wind_u",
                offset_of!(FloDynamicsTriadUniforms, sim_time_dt_wind_u),
            ),
            (
                "wind_vec_gust_vpd",
                offset_of!(FloDynamicsTriadUniforms, wind_vec_gust_vpd),
            ),
            (
                "canopy_irrad_flux",
                offset_of!(FloDynamicsTriadUniforms, canopy_irrad_flux),
            ),
            (
                "photosynth_pheno",
                offset_of!(FloDynamicsTriadUniforms, photosynth_pheno),
            ),
            (
                "hydraulics_turgor",
                offset_of!(FloDynamicsTriadUniforms, hydraulics_turgor),
            ),
            (
                "morpho_allometry",
                offset_of!(FloDynamicsTriadUniforms, morpho_allometry),
            ),
            (
                "rhizosphere_trade",
                offset_of!(FloDynamicsTriadUniforms, rhizosphere_trade),
            ),
            (
                "fracture_contact_fire",
                offset_of!(FloDynamicsTriadUniforms, fracture_contact_fire),
            ),
            (
                "collider_pos_bark",
                offset_of!(FloDynamicsTriadUniforms, collider_pos_bark),
            ),
            (
                "counts_seed_flags",
                offset_of!(FloDynamicsTriadUniforms, counts_seed_flags),
            ),
        ],
    )?);

    verified.push(verify_wgsl_struct_layout(
        wgsl,
        "FloDynamicsNodeState",
        size_of::<FloDynamicsNodeState>(),
        align_of::<FloDynamicsNodeState>(),
        &[
            ("pos_radius", offset_of!(FloDynamicsNodeState, pos_radius)),
            ("vel_length", offset_of!(FloDynamicsNodeState, vel_length)),
            (
                "attractor_tropism",
                offset_of!(FloDynamicsNodeState, attractor_tropism),
            ),
            (
                "cambium_pigments",
                offset_of!(FloDynamicsNodeState, cambium_pigments),
            ),
            (
                "xylem_phloem_state",
                offset_of!(FloDynamicsNodeState, xylem_phloem_state),
            ),
            (
                "stomata_rhizo_state",
                offset_of!(FloDynamicsNodeState, stomata_rhizo_state),
            ),
            (
                "vogel_fracture_state",
                offset_of!(FloDynamicsNodeState, vogel_fracture_state),
            ),
            (
                "pyrolysis_contact_state",
                offset_of!(FloDynamicsNodeState, pyrolysis_contact_state),
            ),
            (
                "rest_pos_stiffness",
                offset_of!(FloDynamicsNodeState, rest_pos_stiffness),
            ),
            (
                "topo_meta_u32",
                offset_of!(FloDynamicsNodeState, topo_meta_u32),
            ),
        ],
    )?);

    verified.push(verify_wgsl_struct_layout(
        wgsl,
        "FloDynamicsVertexOut",
        size_of::<FloDynamicsVertexOut>(),
        align_of::<FloDynamicsVertexOut>(),
        &[
            (
                "world_pos_radius",
                offset_of!(FloDynamicsVertexOut, world_pos_radius),
            ),
            (
                "world_normal_curl",
                offset_of!(FloDynamicsVertexOut, world_normal_curl),
            ),
            (
                "hydraulics_photosynth",
                offset_of!(FloDynamicsVertexOut, hydraulics_photosynth),
            ),
            (
                "phloem_rhizo_metrics",
                offset_of!(FloDynamicsVertexOut, phloem_rhizo_metrics),
            ),
            (
                "vogel_fracture_pyro",
                offset_of!(FloDynamicsVertexOut, vogel_fracture_pyro),
            ),
            (
                "telemetry_u32",
                offset_of!(FloDynamicsVertexOut, telemetry_u32),
            ),
        ],
    )?);

    Ok(verified)
}

/// Links and specializes `etalon::triads::flo_dynamics` for an [`AnvilPipelineOverrides`] target.
#[cfg(feature = "prism-validate")]
pub fn specialize_flo_dynamics_for_anvil(
    overrides: &AnvilPipelineOverrides,
    flags: &BTreeMap<String, bool>,
) -> Result<SpecializedAnvilOutputs, WeslError> {
    let linked = link_flo_dynamics_triad(flags)?;
    specialize_wesl_for_anvil(&linked.wgsl, overrides)
}

/// CPU reference oracle matching `flo02_davinci_pipe_parent_radius` (`FLO-02`).
pub fn evaluate_davinci_pipe_radius_cpu(r_child_a: f32, r_child_b: f32, pipe_exp_n: f32) -> f32 {
    let n = pipe_exp_n.clamp(1.5, 3.0);
    let a = r_child_a.max(1.0e-4).powf(n);
    let b = r_child_b.max(1.0e-4).powf(n);
    (a + b).powf(1.0 / n)
}

/// CPU reference oracle matching `flo04_xylem_cavitation_plc` (`FLO-04`).
pub fn evaluate_xylem_cavitation_plc_cpu(
    water_potential_mpa: f32,
    p50_mpa: f32,
    slope_a: f32,
) -> f32 {
    let arg = (slope_a.max(0.1) * (water_potential_mpa - p50_mpa)).clamp(-20.0, 20.0);
    1.0 / (1.0 + arg.exp())
}

/// CPU reference oracle matching `flo11_cosserat_vogel_streamline_drag` (`FLO-11`).
pub fn evaluate_vogel_streamline_drag_cpu(
    wind_speed_ms: f32,
    ref_area_m2: f32,
    vogel_exponent_b: f32,
) -> f32 {
    let u = wind_speed_ms.max(0.0);
    let b = vogel_exponent_b.clamp(-1.2, 0.0);
    0.6125 * ref_area_m2.max(0.0) * u.max(1.0).powf(2.0 + b) * u.min(1.0)
}

/// CPU reference oracle matching `flo12_branch_mor_fracture_ratio` (`FLO-12`).
pub fn evaluate_branch_mor_fracture_cpu(
    bending_moment_nm: f32,
    radius_m: f32,
    mor_mpa: f32,
) -> f32 {
    let r = radius_m.max(1.0e-3);
    let section_mod = 0.785_398 * r * r * r;
    let sigma_mpa = (bending_moment_nm.abs() / section_mod) * 1.0e-6;
    sigma_mpa / mor_mpa.max(1.0)
}

/// CPU reference oracle matching `flo15_pyrolysis_bark_insulation_epicormic`.
pub fn evaluate_pyrolysis_bark_insulation_cpu(
    surface_temp_k: f32,
    bark_thick_cm: f32,
    fire_dur_s: f32,
) -> (f32, f32) {
    let alpha_cm2_s = 0.0013_f32;
    let l_diff = 2.0 * (alpha_cm2_s * fire_dur_s.max(1.0)).sqrt();
    let cambium_k =
        295.0 + (surface_temp_k - 295.0).max(0.0) * (-bark_thick_cm.max(0.1) / l_diff).exp();
    let t = ((cambium_k - 328.0) / 10.0).clamp(0.0, 1.0);
    let smooth = t * t * (3.0 - 2.0 * t);
    (cambium_k, 1.0 - smooth)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wesl_domains::catalog::canonical_256_archetype_catalog;

    #[test]
    fn flo_dynamics_pod_layouts_opcodes_and_catalog_match() {
        assert_eq!(core::mem::size_of::<FloDynamicsTriadUniforms>(), 160);
        assert_eq!(core::mem::align_of::<FloDynamicsTriadUniforms>(), 16);
        assert_eq!(core::mem::size_of::<FloDynamicsNodeState>(), 160);
        assert_eq!(core::mem::align_of::<FloDynamicsNodeState>(), 16);
        assert_eq!(core::mem::size_of::<FloDynamicsVertexOut>(), 96);
        assert_eq!(core::mem::align_of::<FloDynamicsVertexOut>(), 16);

        assert_eq!(FLO_DYNAMICS_ARCHETYPE_CODES.len(), 14);
        assert_eq!(FLO_DYNAMICS_ARCHETYPE_CODES[0], "FLO-01");
        assert_eq!(FLO_DYNAMICS_ARCHETYPE_CODES[13], "FLO-14");

        let catalog = canonical_256_archetype_catalog();
        for (idx, spec) in FLO_DYNAMICS_ARCHETYPE_SPECS.iter().enumerate() {
            assert_eq!(spec.local_index as usize, idx);
            assert_eq!(spec.code, FLO_DYNAMICS_ARCHETYPE_CODES[idx]);
            let cat_entry = &catalog[FLO_DYNAMICS_BASE_OPCODE_U8 as usize + idx];
            assert_eq!(cat_entry.opcode_u8, spec.opcode_u8);
            assert_eq!(cat_entry.code, spec.code);
            assert_eq!(cat_entry.canonical_spec_name, spec.canonical_spec_name);
            assert_eq!(cat_entry.wesl_kernel_fn, spec.domain_kernel_fn);
            assert_eq!(cat_entry.l0_l6_mask, spec.l0_l6_mask);

            let u = FloDynamicsTriadUniforms::from_archetype_code(spec.code, 128)
                .expect("every FLO-01..14 code must resolve");
            assert_eq!(u.counts_seed_flags[1], idx as u32);
            let u_bytes = u.as_abi_bytes();
            assert_eq!(u_bytes.len(), 160);
            assert_eq!(
                *bytemuck::from_bytes::<FloDynamicsTriadUniforms>(u_bytes),
                u
            );
        }

        let u_fire = FloDynamicsTriadUniforms::canonical_for_count(256)
            .with_wildfire_pyrolysis(980.0, 3.2, 45.0);
        assert_ne!(u_fire.counts_seed_flags[3] & FLO_FLAG_PYROLYSIS_EVENT, 0);

        let st = FloDynamicsNodeState {
            pos_radius: [0.0, 4.0, 0.0, 0.12],
            vel_length: [0.2, 0.0, 0.1, 1.2],
            attractor_tropism: [0.4, 5.5, -0.2, 2.1],
            cambium_pigments: [12.5, 42.0, 9.2, 3.0],
            xylem_phloem_state: [-1.1, 0.08, 0.65, 1.35],
            stomata_rhizo_state: [14.5, 0.24, 0.35, 8500.0],
            vogel_fracture_state: [-0.65, 22.0, 0.18, 0.05],
            pyrolysis_contact_state: [305.0, 0.0, 1.0, 0.0],
            rest_pos_stiffness: [0.0, 4.0, 0.0, 9.5],
            topo_meta_u32: [
                7,
                0,
                FloDynamicsNodeState::pack_order_phyllo_arch_stage(2, 13, 10, 0),
                2,
            ],
        };
        let st_bytes = st.as_abi_bytes();
        assert_eq!(st_bytes.len(), 160);
        assert_eq!(*bytemuck::from_bytes::<FloDynamicsNodeState>(st_bytes), st);

        let out_v = FloDynamicsVertexOut {
            world_pos_radius: [0.2, 3.9, 0.1, 0.12],
            world_normal_curl: [0.0, 1.0, 0.0, -0.02],
            hydraulics_photosynth: [-1.1, 0.08, 14.5, 0.24],
            phloem_rhizo_metrics: [0.65, 1.35, 8500.0, 0.52],
            vogel_fracture_pyro: [22.0, 0.18, 0.0, 1.0],
            telemetry_u32: [10, 2, 2, 3],
        };
        let v_bytes = out_v.as_abi_bytes();
        assert_eq!(v_bytes.len(), 96);
        assert_eq!(
            *bytemuck::from_bytes::<FloDynamicsVertexOut>(v_bytes),
            out_v
        );
    }

    #[test]
    fn flo_dynamics_cpu_biophysical_invariants() {
        // 1. FLO-02: Da Vinci pipe area conservation for pipe exponent n = 2.0
        let r_parent = evaluate_davinci_pipe_radius_cpu(0.03, 0.04, 2.0);
        assert!((r_parent - 0.05).abs() < 1.0e-5);

        // 2. FLO-04: Xylem PLC = 0.5 at Psi == P50 and strictly increases as Psi drops
        let plc_at_p50 = evaluate_xylem_cavitation_plc_cpu(-3.0, -3.0, 2.4);
        let plc_wet = evaluate_xylem_cavitation_plc_cpu(-0.5, -3.0, 2.4);
        let plc_drought = evaluate_xylem_cavitation_plc_cpu(-5.5, -3.0, 2.4);
        assert!((plc_at_p50 - 0.5).abs() < 1.0e-5);
        assert!(plc_wet < plc_at_p50 && plc_at_p50 < plc_drought);

        // 3. FLO-11: Vogel streamlining (B < 0) scales sub-quadratically vs rigid bluff body (B == 0)
        let f_rigid = evaluate_vogel_streamline_drag_cpu(20.0, 1.0, 0.0);
        let f_vogel = evaluate_vogel_streamline_drag_cpu(20.0, 1.0, -0.8);
        assert!(f_vogel > 0.0 && f_vogel < f_rigid * 0.25);

        // 4. FLO-12: Branch MOR fracture crosses unity above critical moment
        let mor_safe = evaluate_branch_mor_fracture_cpu(150.0, 0.05, 50.0);
        let mor_fail = evaluate_branch_mor_fracture_cpu(8000.0, 0.05, 50.0);
        assert!(mor_safe < 1.0 && mor_fail > 1.0);

        // 5. Pyrolysis bark insulation: thicker bark protects cambium and preserves epicormic buds
        let (t_thin, viable_thin) = evaluate_pyrolysis_bark_insulation_cpu(950.0, 0.4, 30.0);
        let (t_thick, viable_thick) = evaluate_pyrolysis_bark_insulation_cpu(950.0, 3.5, 30.0);
        assert!(t_thin > t_thick && viable_thick > viable_thin);
    }

    #[cfg(feature = "prism-validate")]
    #[test]
    fn flo_dynamics_wgsl_struct_layouts_match_rust_pods() {
        use crate::wesl_linker::{validate_linked_multi_backend, MultiBackendValidationConfig};

        let verified = verify_flo_dynamics_wgsl_layouts()
            .expect("flo_dynamics WGSL structs must match Rust POD layouts");
        assert_eq!(verified.len(), 3);

        assert_eq!(verified[0].struct_name, "FloDynamicsTriadUniforms");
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

        assert_eq!(verified[1].struct_name, "FloDynamicsNodeState");
        assert_eq!(verified[1].size, 160);
        assert_eq!(verified[1].align, 16);
        assert_eq!(
            verified[1]
                .fields
                .iter()
                .map(|f| f.offset)
                .collect::<Vec<_>>(),
            vec![0, 16, 32, 48, 64, 80, 96, 112, 128, 144]
        );

        assert_eq!(verified[2].struct_name, "FloDynamicsVertexOut");
        assert_eq!(verified[2].size, 96);
        assert_eq!(verified[2].align, 16);
        assert_eq!(
            verified[2]
                .fields
                .iter()
                .map(|f| f.offset)
                .collect::<Vec<_>>(),
            vec![0, 16, 32, 48, 64, 80]
        );

        let linked = link_flo_dynamics_triad(&BTreeMap::new())
            .expect("etalon::triads::flo_dynamics WESL must link cleanly");
        assert!(!linked.wgsl.contains("import "));
        let cfg = MultiBackendValidationConfig {
            validate_glsl_es300: false,
            ..Default::default()
        };
        let report = validate_linked_multi_backend(&linked.wgsl, &cfg)
            .expect("flo_dynamics compute triad must validate across WGSL and SPIR-V");
        assert_eq!(report.entry_points, FLO_DYNAMICS_STAGE_ENTRY_POINTS);
        assert_eq!(report.binding_count, 6);
        let spirv = report.spirv_words.expect("SPIR-V words must be emitted");
        assert_eq!(spirv.first().copied(), Some(0x0723_0203));
    }

    #[cfg(feature = "prism-validate")]
    #[test]
    fn flo_dynamics_specializes_across_h0_h3_h5() {
        use crate::wesl_stdlib::anvil_bridge::ANVIL_OVERRIDE_NAMES;
        use anvil_gpu::{AnvilHwProfile, AssuranceClass, ColabWorkerProfile, EmfSinkOverride};

        let flags = BTreeMap::new();
        let linked = link_flo_dynamics_triad(&flags)
            .expect("etalon::triads::flo_dynamics WESL must link cleanly");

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

        let out_h0 = specialize_wesl_for_anvil(&linked.wgsl, &h0).expect("H0 specialize");
        let out_h3 = specialize_wesl_for_anvil(&linked.wgsl, &h3).expect("H3 specialize");
        let out_h5 = specialize_wesl_for_anvil(&linked.wgsl, &h5).expect("H5 specialize");

        let all = [&out_h0, &out_h3, &out_h5];
        for out in all {
            assert_eq!(out.spirv_words.first().copied(), Some(0x0723_0203));
            assert_eq!(out.pipeline_constants.len(), 18);
            assert_eq!(out.applied_override_keys.len(), 18);
            for name in ANVIL_OVERRIDE_NAMES {
                assert!(
                    out.pipeline_constants.contains_key(name),
                    "missing required Anvil override key `{name}`"
                );
                assert!(
                    out.applied_override_keys.iter().any(|k| k.as_str() == name),
                    "override key `{name}` was not applied"
                );
            }
            assert_eq!(out.entry_points, FLO_DYNAMICS_STAGE_ENTRY_POINTS);
            assert!(out.glsl_es300_sources.is_empty());
        }

        for i in 0..all.len() {
            for j in (i + 1)..all.len() {
                assert_ne!(
                    all[i].spirv_words, all[j].spirv_words,
                    "profiles {:?} and {:?} must specialize to distinct SPIR-V",
                    all[i].hw_profile, all[j].hw_profile
                );
                assert_ne!(
                    all[i].specialized_digest, all[j].specialized_digest,
                    "profiles {:?} and {:?} must yield distinct BLAKE3 digests",
                    all[i].hw_profile, all[j].hw_profile
                );
            }
        }

        let out_h5_repeat =
            specialize_flo_dynamics_for_anvil(&h5, &flags).expect("H5 repeat specialize");
        assert_eq!(out_h5, out_h5_repeat);
    }
}
