//! Etalon WESL SOTA Triad (`etalon::triads::fau_biomech`):
//! 100% of `FAU-01..17` (4-Regime Biomechanics, Comparative Locomotion,
//! Gibsonian Affordance, `.p64` SNN Swarm, Cosserat Groom Strands & Integument Optics)
//! host ABI mirrors, WESL linker integration, and Anvil `H0..H5` specialization checks.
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
use crate::wesl_domains::register_etalon_domain_modules;
use crate::wesl_linker::{LinkedWeslShader, WeslError, WeslModuleRegistry};
use crate::wesl_stdlib::abi_compat::{pack_unorm16x2, unpack_unorm16x2, CanonicalAbiStruct};
#[cfg(feature = "prism-validate")]
use crate::wesl_stdlib::anvil_bridge::{specialize_wesl_for_anvil, SpecializedAnvilOutputs};
use crate::wesl_stdlib::host_types::PgaMotor3D;

/// Canonical WESL module path for [`WESL_TRIAD_FAU_BIOMECH_SRC`].
pub const WESL_TRIAD_FAU_BIOMECH_MODULE: &str = "etalon::triads::fau_biomech";

/// Raw WESL source for `etalon::triads::fau_biomech`.
pub const WESL_TRIAD_FAU_BIOMECH_SRC: &str = include_str!("fau_biomech.wesl");

/// Ordered archetype codes `FAU-01..17` covered by this three-stage GPU triad.
pub const FAU_BIOMECH_ARCHETYPE_CODES: [&str; 17] = [
    "FAU-01", "FAU-02", "FAU-03", "FAU-04", "FAU-05", "FAU-06", "FAU-07", "FAU-08", "FAU-09",
    "FAU-10", "FAU-11", "FAU-12", "FAU-13", "FAU-14", "FAU-15", "FAU-16", "FAU-17",
];

/// Canonical spec mapping for `FAU-01..17` synchronized with `archetype_table.rs`.
pub const FAU_BIOMECH_CANONICAL_SPECS: [(&str, &str); 17] = [
    ("FAU-01", "etalon.fauna.featherstone_aba_endoskeleton"),
    ("FAU-02", "etalon.fauna.cosserat_compliant_ray_endoskeleton"),
    ("FAU-03", "etalon.fauna.exoskeleton_hinge_apodeme_solver"),
    ("FAU-04", "etalon.fauna.hydrostatic_volume_xpbd_voxels"),
    ("FAU-05", "etalon.fauna.pga_motor_skinning_8bone_continuum"),
    (
        "FAU-06",
        "etalon.fauna.aquatic_vortex_anguilliform_thunniform",
    ),
    ("FAU-07", "etalon.fauna.unsteady_blade_flapping_aero"),
    ("FAU-08", "etalon.fauna.fossorial_granular_resistive_force"),
    ("FAU-09", "etalon.fauna.fossil_retrodeformation_procrustes"),
    ("FAU-10", "etalon.fauna.ontogenetic_metamorphosis_allometry"),
    ("FAU-11", "etalon.fauna.gibsonian_affordance_field_eval"),
    ("FAU-12", "etalon.fauna.p64_snn_ethogram_swarm_boids"),
    ("FAU-13", "etalon.fauna.groom_cosserat_strand_dynamics"),
    ("FAU-14", "etalon.fauna.groom_strand_tessellation_lod_cut"),
    ("FAU-15", "etalon.fauna.marschner_medulla_fur_bsdf"),
    ("FAU-16", "etalon.fauna.avian_barbule_diffraction_plumage"),
    ("FAU-17", "etalon.fauna.arthropod_chitin_helicoidal_bragg"),
];

/// Ordered compute entry points for the three-stage `FAU-01..17` GPU triad.
pub const FAU_BIOMECH_STAGE_ENTRY_POINTS: [&str; 3] = [
    "cs_fau_biomech_stage1_kinetics",
    "cs_fau_biomech_stage2_swarm_affordance",
    "cs_fau_biomech_stage3_skin_lod_optics",
];

/// Enables `FAU-09` tectonic fossil retrodeformation unstraining (`counts_regime_flags[3]` bit 0).
pub const FAU_FLAG_FOSSIL_RETRODEFORMATION: u32 = 1u32 << 0;

/// 128-byte (`8 x vec4`) 16-byte-aligned Rust POD mirror of `FauBiomechTriadUniforms`.
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct FauBiomechTriadUniforms {
    /// `[time_s, dt_s, body_mass_kg, ref_mass_kg]`
    pub sim_time_dt_mass: [f32; 4],
    /// `[gravity_y_ms2, fluid_rho_kg_m3, air_rho_kg_m3, granular_stiffness]`
    pub env_gravity_fluid: [f32; 4],
    /// `[tail_freq_hz, tail_amp_m, swim_speed_ms, wing_aoa_rad]`
    pub locomotion_wave: [f32; 4],
    /// `[step_height_m, leg_length_m, slope_rad, sep_radius_m]`
    pub affordance_terrain: [f32; 4],
    /// `[screen_width_px, base_radius_mm, strand_seg_len_m, gravity_droop]`
    pub groom_lod_optics: [f32; 4],
    /// Four-lane optical hero wavelengths in nanometers `[650, 555, 485, 425]`.
    pub light_lambdas_nm: [f32; 4],
    /// `[inv_stretch_x, inv_stretch_y, inv_stretch_z, tectonic_shear_xy]`
    pub fossil_unstrain_scale: [f32; 4],
    /// `[node_count, bone_count, frame_seed, flags_u32]`
    pub counts_regime_flags: [u32; 4],
}

const _: () = assert!(core::mem::size_of::<FauBiomechTriadUniforms>() == 128);
const _: () = assert!(core::mem::align_of::<FauBiomechTriadUniforms>() == 16);

impl CanonicalAbiStruct for FauBiomechTriadUniforms {
    const WGSL_NAME: &'static str = "FauBiomechTriadUniforms";
    const EXPECTED_SIZE: usize = 128;
    const EXPECTED_ALIGN: usize = 16;
}

impl Default for FauBiomechTriadUniforms {
    fn default() -> Self {
        Self::canonical_for_count(256, 64, 1280.0)
    }
}

impl FauBiomechTriadUniforms {
    /// Builds physically calibrated defaults for a node/bone dispatch and screen width.
    pub fn canonical_for_count(node_count: u32, bone_count: u32, screen_width_px: f32) -> Self {
        Self {
            sim_time_dt_mass: [0.0, 1.0 / 60.0, 42.0, 42.0],
            env_gravity_fluid: [-9.80665, 1025.0, 1.225, 2.4e4],
            locomotion_wave: [2.4, 0.22, 1.75, 0.28],
            affordance_terrain: [0.35, 0.85, 0.24, 1.20],
            groom_lod_optics: [screen_width_px.max(1.0), 0.14, 0.025, 0.008],
            light_lambdas_nm: [650.0, 555.0, 485.0, 425.0],
            fossil_unstrain_scale: [1.0, 1.0, 1.0, 0.0],
            counts_regime_flags: [node_count, bone_count.max(1), 1, 0],
        }
    }
}

/// 144-byte (`9 x vec4`) 16-byte-aligned Rust POD mirror of `FauBiomechNodeState`.
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct FauBiomechNodeState {
    /// `[x, y, z, mass_kg]`
    pub pos_mass: [f32; 4],
    /// `[vx, vy, vz, kinetic_energy_j]`
    pub vel_energy: [f32; 4],
    /// `[rest_x, rest_y, rest_z, rest_radius_m]`
    pub rest_pos_radius: [f32; 4],
    /// `[spine_s01_or_stretch, bend_curv_or_det_f, joint_angle_rad, apodeme_arm_mm]`
    pub chain_hydro_params: [f32; 4],
    /// `[wing_vel_or_thrust, area_or_drag, depth_z_or_radius, beta_orient_or_kleiber]`
    pub aero_fossorial_params: [f32; 4],
    /// `[snn_v_mem, snn_spiked, step_affordance, walk_affordance]`
    pub snn_affordance_out: [f32; 4],
    /// Eight 16-bit bone indices packed two per `u32` (`b0|(b1<<16)` ... `b6|(b7<<16)`).
    pub bone_indices_packed: [u32; 4],
    /// Eight `unorm16` skin weights packed two per `u32` matching `pack2x16unorm`.
    pub bone_weights_packed: [u32; 4],
    /// `[node_id, parent_idx, regime_id, strand_flags]`
    pub topo_meta_u32: [u32; 4],
}

const _: () = assert!(core::mem::size_of::<FauBiomechNodeState>() == 144);
const _: () = assert!(core::mem::align_of::<FauBiomechNodeState>() == 16);

impl CanonicalAbiStruct for FauBiomechNodeState {
    const WGSL_NAME: &'static str = "FauBiomechNodeState";
    const EXPECTED_SIZE: usize = 144;
    const EXPECTED_ALIGN: usize = 16;
}

impl FauBiomechNodeState {
    /// Packs eight 16-bit bone indices into `bone_indices_packed`.
    #[inline]
    pub fn pack_eight_bone_indices(indices: [u16; 8]) -> [u32; 4] {
        [
            (indices[0] as u32) | ((indices[1] as u32) << 16),
            (indices[2] as u32) | ((indices[3] as u32) << 16),
            (indices[4] as u32) | ((indices[5] as u32) << 16),
            (indices[6] as u32) | ((indices[7] as u32) << 16),
        ]
    }

    /// Unpacks eight 16-bit bone indices from `bone_indices_packed`.
    #[inline]
    pub fn unpack_eight_bone_indices(packed: [u32; 4]) -> [u16; 8] {
        [
            (packed[0] & 0xFFFF) as u16,
            ((packed[0] >> 16) & 0xFFFF) as u16,
            (packed[1] & 0xFFFF) as u16,
            ((packed[1] >> 16) & 0xFFFF) as u16,
            (packed[2] & 0xFFFF) as u16,
            ((packed[2] >> 16) & 0xFFFF) as u16,
            (packed[3] & 0xFFFF) as u16,
            ((packed[3] >> 16) & 0xFFFF) as u16,
        ]
    }

    /// Packs eight normalized skinning weights into `bone_weights_packed`.
    #[inline]
    pub fn pack_eight_bone_weights(weights: [f32; 8]) -> [u32; 4] {
        [
            pack_unorm16x2(weights[0], weights[1]),
            pack_unorm16x2(weights[2], weights[3]),
            pack_unorm16x2(weights[4], weights[5]),
            pack_unorm16x2(weights[6], weights[7]),
        ]
    }

    /// Unpacks eight normalized skinning weights from `bone_weights_packed`.
    #[inline]
    pub fn unpack_eight_bone_weights(packed: [u32; 4]) -> [f32; 8] {
        let (w0, w1) = unpack_unorm16x2(packed[0]);
        let (w2, w3) = unpack_unorm16x2(packed[1]);
        let (w4, w5) = unpack_unorm16x2(packed[2]);
        let (w6, w7) = unpack_unorm16x2(packed[3]);
        [w0, w1, w2, w3, w4, w5, w6, w7]
    }
}

/// 80-byte (`5 x vec4`) 16-byte-aligned Rust POD mirror of `FauSkinnedVertexOut`.
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct FauSkinnedVertexOut {
    /// `[world_x, world_y, world_z, hydrostat_det_f]`
    pub world_pos_det_f: [f32; 4],
    /// `[norm_x, norm_y, norm_z, area_compensated_strand_radius_mm]`
    pub world_normal_lod_r: [f32; 4],
    /// `[propulsion_or_lift_n, rft_drag_n, kleiber_metabolic_scale, affordance_score]`
    pub biomech_metrics: [f32; 4],
    /// Four-lane integumentary fur/barbule/chitin spectral reflectance `[FAU-15..17]`.
    pub spectral_plumage4: [f32; 4],
    /// `[survives_lod_cut, tess_segments, snn_spike_flag, regime_sanctuary_assurance]`
    pub lod_telemetry_u32: [u32; 4],
}

const _: () = assert!(core::mem::size_of::<FauSkinnedVertexOut>() == 80);
const _: () = assert!(core::mem::align_of::<FauSkinnedVertexOut>() == 16);

impl CanonicalAbiStruct for FauSkinnedVertexOut {
    const WGSL_NAME: &'static str = "FauSkinnedVertexOut";
    const EXPECTED_SIZE: usize = 80;
    const EXPECTED_ALIGN: usize = 16;
}

/// Registers `etalon::triads::fau_biomech` inside an existing [`WeslModuleRegistry`].
pub fn register_fau_biomech_triad(registry: &mut WeslModuleRegistry) -> Result<(), WeslError> {
    registry.register_or_replace(WESL_TRIAD_FAU_BIOMECH_MODULE, WESL_TRIAD_FAU_BIOMECH_SRC)
}

/// Links `etalon::triads::fau_biomech` with `etalon::std::*`, `etalon::anvil::overrides`, and `etalon::domain::fauna`.
pub fn link_fau_biomech_triad(
    flags: &BTreeMap<String, bool>,
) -> Result<LinkedWeslShader, WeslError> {
    let mut registry = WeslModuleRegistry::new();
    register_etalon_domain_modules(&mut registry)?;
    register_fau_biomech_triad(&mut registry)?;
    registry.link(WESL_TRIAD_FAU_BIOMECH_MODULE, flags)
}

/// Verifies that all three Rust POD mirrors (`FauBiomechTriadUniforms`, `FauBiomechNodeState`,
/// `FauSkinnedVertexOut`) match the linked WGSL struct layouts computed by Prism's `Layouter`.
#[cfg(feature = "prism-validate")]
pub fn verify_fau_biomech_wgsl_layouts() -> Result<Vec<VerifiedStructLayout>, LayoutMismatchError> {
    let linked = link_fau_biomech_triad(&BTreeMap::new())
        .map_err(|err| LayoutMismatchError::WgslParse(err.to_string()))?;
    let wgsl = &linked.wgsl;

    let mut verified = Vec::with_capacity(3);
    verified.push(verify_wgsl_struct_layout(
        wgsl,
        "FauBiomechTriadUniforms",
        size_of::<FauBiomechTriadUniforms>(),
        align_of::<FauBiomechTriadUniforms>(),
        &[
            (
                "sim_time_dt_mass",
                offset_of!(FauBiomechTriadUniforms, sim_time_dt_mass),
            ),
            (
                "env_gravity_fluid",
                offset_of!(FauBiomechTriadUniforms, env_gravity_fluid),
            ),
            (
                "locomotion_wave",
                offset_of!(FauBiomechTriadUniforms, locomotion_wave),
            ),
            (
                "affordance_terrain",
                offset_of!(FauBiomechTriadUniforms, affordance_terrain),
            ),
            (
                "groom_lod_optics",
                offset_of!(FauBiomechTriadUniforms, groom_lod_optics),
            ),
            (
                "light_lambdas_nm",
                offset_of!(FauBiomechTriadUniforms, light_lambdas_nm),
            ),
            (
                "fossil_unstrain_scale",
                offset_of!(FauBiomechTriadUniforms, fossil_unstrain_scale),
            ),
            (
                "counts_regime_flags",
                offset_of!(FauBiomechTriadUniforms, counts_regime_flags),
            ),
        ],
    )?);

    verified.push(verify_wgsl_struct_layout(
        wgsl,
        "FauBiomechNodeState",
        size_of::<FauBiomechNodeState>(),
        align_of::<FauBiomechNodeState>(),
        &[
            ("pos_mass", offset_of!(FauBiomechNodeState, pos_mass)),
            ("vel_energy", offset_of!(FauBiomechNodeState, vel_energy)),
            (
                "rest_pos_radius",
                offset_of!(FauBiomechNodeState, rest_pos_radius),
            ),
            (
                "chain_hydro_params",
                offset_of!(FauBiomechNodeState, chain_hydro_params),
            ),
            (
                "aero_fossorial_params",
                offset_of!(FauBiomechNodeState, aero_fossorial_params),
            ),
            (
                "snn_affordance_out",
                offset_of!(FauBiomechNodeState, snn_affordance_out),
            ),
            (
                "bone_indices_packed",
                offset_of!(FauBiomechNodeState, bone_indices_packed),
            ),
            (
                "bone_weights_packed",
                offset_of!(FauBiomechNodeState, bone_weights_packed),
            ),
            (
                "topo_meta_u32",
                offset_of!(FauBiomechNodeState, topo_meta_u32),
            ),
        ],
    )?);

    verified.push(verify_wgsl_struct_layout(
        wgsl,
        "FauSkinnedVertexOut",
        size_of::<FauSkinnedVertexOut>(),
        align_of::<FauSkinnedVertexOut>(),
        &[
            (
                "world_pos_det_f",
                offset_of!(FauSkinnedVertexOut, world_pos_det_f),
            ),
            (
                "world_normal_lod_r",
                offset_of!(FauSkinnedVertexOut, world_normal_lod_r),
            ),
            (
                "biomech_metrics",
                offset_of!(FauSkinnedVertexOut, biomech_metrics),
            ),
            (
                "spectral_plumage4",
                offset_of!(FauSkinnedVertexOut, spectral_plumage4),
            ),
            (
                "lod_telemetry_u32",
                offset_of!(FauSkinnedVertexOut, lod_telemetry_u32),
            ),
        ],
    )?);

    Ok(verified)
}

/// Links and specializes `etalon::triads::fau_biomech` for a concrete [`AnvilPipelineOverrides`] target.
#[cfg(feature = "prism-validate")]
pub fn specialize_fau_biomech_for_anvil(
    overrides: &AnvilPipelineOverrides,
    flags: &BTreeMap<String, bool>,
) -> Result<SpecializedAnvilOutputs, WeslError> {
    let linked = link_fau_biomech_triad(flags)?;
    specialize_wesl_for_anvil(&linked.wgsl, overrides)
}

/// CPU reference oracle matching `fau_eval_hydrostat_xpbd_proj` (`FAU-04`, `det(F) == 1.0`).
pub fn evaluate_hydrostat_xpbd_cpu(
    rest_radius_m: f32,
    stretch_in: f32,
    bulk_modulus_pa: f32,
    dt_s: f32,
) -> (f32, f32, f32) {
    let ls = stretch_in.clamp(0.45, 2.25);
    let lr = 1.0 / ls.sqrt();
    let raw_det = ls * lr * lr;
    let compliance = 1.0 / bulk_modulus_pa.max(1.0e4);
    let alpha_tilde = compliance / (dt_s * dt_s).max(1.0e-6);
    let c_vol = raw_det - 1.0;
    let delta_lambda = -c_vol / (1.0 + 2.0 * lr * lr + alpha_tilde).max(1.0e-5);
    let ls_corr = (ls + delta_lambda * 0.25).clamp(0.45, 2.25);
    let lr_corr = 1.0 / ls_corr.sqrt();
    let det_corr = ls_corr * lr_corr * lr_corr;
    let radius_corr = (rest_radius_m * lr_corr).max(1.0e-4);
    (radius_corr, det_corr, ls_corr)
}

/// CPU reference oracle matching `fau_eval_strouhal_thrust_safe` (`FAU-06`).
pub fn evaluate_strouhal_thrust_cpu(
    tail_freq_hz: f32,
    tail_amp_m: f32,
    swim_speed_ms: f32,
    fin_area_m2: f32,
    fluid_rho: f32,
) -> (f32, f32) {
    let u_swim = swim_speed_ms.max(0.05);
    let tip_speed = tail_freq_hz.max(0.0) * tail_amp_m.max(1.0e-4);
    let st = tip_speed / u_swim;
    let d_st = (st - 0.30) / 0.12;
    let eff = (-0.5 * d_st * d_st).exp();
    let rho_scale = fluid_rho.max(1.0) / 1025.0;
    let thrust_n = 512.0 * rho_scale * fin_area_m2.max(0.0) * (tip_speed * tip_speed) * eff;
    (st, thrust_n)
}

/// CPU reference oracle matching `fau_eval_allometry` (`FAU-10`).
pub fn evaluate_kleiber_allometry_cpu(body_mass_kg: f32, ref_mass_kg: f32) -> [f32; 3] {
    let ratio = (body_mass_kg.max(1.0e-4) / ref_mass_kg.max(1.0e-4)).max(1.0e-5);
    [ratio.powf(1.0 / 3.0), ratio.powf(0.75), ratio.powf(-0.25)]
}

/// CPU reference oracle matching `fau_skin_8bone_pga` (`FAU-05`).
pub fn evaluate_8bone_pga_skin_cpu(
    rest_pos: [f32; 3],
    motors: &[PgaMotor3D],
    bone_indices: [u16; 8],
    bone_weights: [f32; 8],
) -> [f32; 3] {
    assert!(!motors.is_empty());
    let norm_q = |q: [f32; 4]| -> [f32; 4] {
        let m2 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
        if m2 > 1.0e-10 && m2 < 1.0e20 {
            let inv = 1.0 / m2.sqrt();
            [q[0] * inv, q[1] * inv, q[2] * inv, q[3] * inv]
        } else {
            [1.0, 0.0, 0.0, 0.0]
        }
    };
    let b0 = (bone_indices[0] as usize).min(motors.len() - 1);
    let r_ref = norm_q(motors[b0].rotor);
    let mut blend_r = [0.0f32; 4];
    let mut blend_t = [0.0f32; 3];
    let mut w_sum = 0.0f32;

    for k in 0..8 {
        let bk = (bone_indices[k] as usize).min(motors.len() - 1);
        let wk = bone_weights[k];
        let rk = norm_q(motors[bk].rotor);
        let dot_ref = r_ref[0] * rk[0] + r_ref[1] * rk[1] + r_ref[2] * rk[2] + r_ref[3] * rk[3];
        let hemi = if dot_ref >= 0.0 { 1.0 } else { -1.0 };
        for i in 0..4 {
            blend_r[i] += rk[i] * wk * hemi;
        }
        for i in 0..3 {
            blend_t[i] += motors[bk].translator[i] * wk;
        }
        w_sum += wk;
    }

    let unit_r = if w_sum > 1.0e-5 {
        norm_q(blend_r)
    } else {
        r_ref
    };
    let avg_t = if w_sum > 1.0e-5 {
        [blend_t[0] / w_sum, blend_t[1] / w_sum, blend_t[2] / w_sum]
    } else {
        [
            motors[b0].translator[0],
            motors[b0].translator[1],
            motors[b0].translator[2],
        ]
    };

    let qv = [unit_r[1], unit_r[2], unit_r[3]];
    let cross1 = [
        2.0 * (qv[1] * rest_pos[2] - qv[2] * rest_pos[1]),
        2.0 * (qv[2] * rest_pos[0] - qv[0] * rest_pos[2]),
        2.0 * (qv[0] * rest_pos[1] - qv[1] * rest_pos[0]),
    ];
    let cross2 = [
        qv[1] * cross1[2] - qv[2] * cross1[1],
        qv[2] * cross1[0] - qv[0] * cross1[2],
        qv[0] * cross1[1] - qv[1] * cross1[0],
    ];
    [
        rest_pos[0] + unit_r[0] * cross1[0] + cross2[0] + avg_t[0],
        rest_pos[1] + unit_r[0] * cross1[1] + cross2[1] + avg_t[1],
        rest_pos[2] + unit_r[0] * cross1[2] + cross2[2] + avg_t[2],
    ]
}

/// CPU reference oracle matching `fau14_groom_strand_lod_density` (`FAU-14`).
pub fn evaluate_groom_lod_compensation_cpu(
    screen_width_px: f32,
    base_radius_mm: f32,
) -> (f32, f32) {
    let decimate = (screen_width_px / 24.0).clamp(0.125, 1.0);
    let comp_r = base_radius_mm / decimate.sqrt();
    (decimate, comp_r)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fau_biomech_pod_sizes_aligns_and_archetype_table() {
        assert_eq!(core::mem::size_of::<FauBiomechTriadUniforms>(), 128);
        assert_eq!(core::mem::align_of::<FauBiomechTriadUniforms>(), 16);
        assert_eq!(core::mem::size_of::<FauBiomechNodeState>(), 144);
        assert_eq!(core::mem::align_of::<FauBiomechNodeState>(), 16);
        assert_eq!(core::mem::size_of::<FauSkinnedVertexOut>(), 80);
        assert_eq!(core::mem::align_of::<FauSkinnedVertexOut>(), 16);

        assert_eq!(FAU_BIOMECH_ARCHETYPE_CODES.len(), 17);
        assert_eq!(FAU_BIOMECH_ARCHETYPE_CODES[0], "FAU-01");
        assert_eq!(FAU_BIOMECH_ARCHETYPE_CODES[16], "FAU-17");
        for (idx, code) in FAU_BIOMECH_ARCHETYPE_CODES.iter().enumerate() {
            assert_eq!(FAU_BIOMECH_CANONICAL_SPECS[idx].0, *code);
        }

        let u = FauBiomechTriadUniforms::canonical_for_count(512, 32, 1920.0);
        let u_bytes = u.as_abi_bytes();
        assert_eq!(u_bytes.len(), 128);
        assert_eq!(*bytemuck::from_bytes::<FauBiomechTriadUniforms>(u_bytes), u);

        let bone_idx = [0u16, 1, 2, 3, 4, 5, 6, 7];
        let bone_w = [0.25f32, 0.20, 0.15, 0.12, 0.10, 0.08, 0.06, 0.04];
        let node = FauBiomechNodeState {
            pos_mass: [0.1, 0.2, 0.3, 1.5],
            vel_energy: [0.0, 0.0, 1.2, 0.8],
            rest_pos_radius: [0.1, 0.2, 0.3, 0.05],
            chain_hydro_params: [1.0, 1.0, 0.25, 14.0],
            aero_fossorial_params: [4.2, 0.18, 0.25, 0.52],
            snn_affordance_out: [0.3, 0.0, 0.9, 0.8],
            bone_indices_packed: FauBiomechNodeState::pack_eight_bone_indices(bone_idx),
            bone_weights_packed: FauBiomechNodeState::pack_eight_bone_weights(bone_w),
            topo_meta_u32: [0, 0, 0, 0],
        };
        assert_eq!(
            FauBiomechNodeState::unpack_eight_bone_indices(node.bone_indices_packed),
            bone_idx
        );
        let unpacked_w = FauBiomechNodeState::unpack_eight_bone_weights(node.bone_weights_packed);
        for k in 0..8 {
            assert!((unpacked_w[k] - bone_w[k]).abs() < 1.0e-4);
        }
        let n_bytes = node.as_abi_bytes();
        assert_eq!(n_bytes.len(), 144);
        assert_eq!(*bytemuck::from_bytes::<FauBiomechNodeState>(n_bytes), node);

        let out_v = FauSkinnedVertexOut {
            world_pos_det_f: [0.1, 0.2, 0.3, 1.0],
            world_normal_lod_r: [0.0, 1.0, 0.0, 0.14],
            biomech_metrics: [12.0, 1.5, 1.0, 0.85],
            spectral_plumage4: [0.35, 0.28, 0.21, 0.16],
            lod_telemetry_u32: [1, 16, 0, 0],
        };
        let v_bytes = out_v.as_abi_bytes();
        assert_eq!(v_bytes.len(), 80);
        assert_eq!(*bytemuck::from_bytes::<FauSkinnedVertexOut>(v_bytes), out_v);
    }

    #[test]
    fn fau_biomech_cpu_biophysical_invariants() {
        // 1. FAU-04: Hydrostatic XPBD volume preservation det(F) == 1.0 across full stretch range
        for step in 5..=22 {
            let stretch = (step as f32) * 0.1;
            let (r_corr, det_f, _ls) =
                evaluate_hydrostat_xpbd_cpu(0.08, stretch, 2.1e6, 1.0 / 60.0);
            assert!(r_corr > 0.0);
            assert!(
                (det_f - 1.0).abs() < 1.0e-5,
                "det(F)={det_f} drifted from 1.0 at stretch={stretch}"
            );
        }

        // 2. FAU-06: Strouhal thrust finite & peaked near St=0.30
        let (st_low, thrust_low) = evaluate_strouhal_thrust_cpu(1.0, 0.20, 2.0, 0.12, 1025.0);
        let (st_opt, thrust_opt) = evaluate_strouhal_thrust_cpu(3.0, 0.20, 2.0, 0.12, 1025.0);
        assert!((st_low - 0.10).abs() < 1.0e-5);
        assert!((st_opt - 0.30).abs() < 1.0e-5);
        assert!(thrust_opt > thrust_low && thrust_low.is_finite() && thrust_opt.is_finite());

        // 3. FAU-10: Kleiber 8x mass doubles length scale and yields 2^2.25 metabolic scale
        let k_8x = evaluate_kleiber_allometry_cpu(80.0, 10.0);
        assert!((k_8x[0] - 2.0).abs() < 1.0e-4);
        assert!((k_8x[1] - 8.0f32.powf(0.75)).abs() < 1.0e-4);

        // 4. FAU-05: 8-bone PGA skinning invariance under antipodal rotor negation
        let motors_pos = [
            PgaMotor3D {
                rotor: [0.9238795, 0.0, 0.3826834, 0.0],
                translator: [1.0, 0.5, -0.25, 1.0],
            },
            PgaMotor3D {
                rotor: [0.8660254, 0.5, 0.0, 0.0],
                translator: [-0.4, 0.8, 0.15, 1.0],
            },
        ];
        let mut motors_flipped = motors_pos;
        motors_flipped[1].rotor = motors_flipped[1].rotor.map(|x| -x);
        let indices = [0u16, 1, 0, 1, 0, 1, 0, 1];
        let weights = [0.25, 0.25, 0.125, 0.125, 0.0625, 0.0625, 0.0625, 0.0625];
        let p_pos = evaluate_8bone_pga_skin_cpu([0.5, 0.3, -0.2], &motors_pos, indices, weights);
        let p_flip =
            evaluate_8bone_pga_skin_cpu([0.5, 0.3, -0.2], &motors_flipped, indices, weights);
        for axis in 0..3 {
            assert!((p_pos[axis] - p_flip[axis]).abs() < 1.0e-5);
        }

        // 5. FAU-14: Groom strand LOD area conservation (decimate * r_comp^2 == r_base^2)
        let r_base = 0.16f32;
        let (decimate, r_comp) = evaluate_groom_lod_compensation_cpu(8.0, r_base);
        assert!((decimate * r_comp * r_comp - r_base * r_base).abs() < 1.0e-5);
    }

    #[cfg(feature = "prism-validate")]
    #[test]
    fn fau_biomech_wgsl_struct_layouts_match_rust_pods() {
        use crate::wesl_linker::{validate_linked_multi_backend, MultiBackendValidationConfig};

        let verified = verify_fau_biomech_wgsl_layouts()
            .expect("fau_biomech WGSL structs must match Rust POD layouts");
        assert_eq!(verified.len(), 3);

        assert_eq!(verified[0].struct_name, "FauBiomechTriadUniforms");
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

        assert_eq!(verified[1].struct_name, "FauBiomechNodeState");
        assert_eq!(verified[1].size, 144);
        assert_eq!(verified[1].align, 16);
        assert_eq!(
            verified[1]
                .fields
                .iter()
                .map(|f| f.offset)
                .collect::<Vec<_>>(),
            vec![0, 16, 32, 48, 64, 80, 96, 112, 128]
        );

        assert_eq!(verified[2].struct_name, "FauSkinnedVertexOut");
        assert_eq!(verified[2].size, 80);
        assert_eq!(verified[2].align, 16);
        assert_eq!(
            verified[2]
                .fields
                .iter()
                .map(|f| f.offset)
                .collect::<Vec<_>>(),
            vec![0, 16, 32, 48, 64]
        );

        let linked =
            link_fau_biomech_triad(&BTreeMap::new()).expect("fau_biomech WESL must link cleanly");
        assert!(!linked.wgsl.contains("import "));
        let cfg = MultiBackendValidationConfig {
            validate_glsl_es300: false,
            ..Default::default()
        };
        let report = validate_linked_multi_backend(&linked.wgsl, &cfg)
            .expect("fau_biomech compute triad must validate across WGSL and SPIR-V");
        assert_eq!(
            report.entry_points,
            vec![
                "cs_fau_biomech_stage1_kinetics",
                "cs_fau_biomech_stage2_swarm_affordance",
                "cs_fau_biomech_stage3_skin_lod_optics",
            ]
        );
        let spirv = report.spirv_words.expect("SPIR-V words must be emitted");
        assert_eq!(spirv.first().copied(), Some(0x0723_0203));
    }

    #[cfg(feature = "prism-validate")]
    #[test]
    fn fau_biomech_specializes_across_h0_h3_h5() {
        use crate::wesl_stdlib::anvil_bridge::{specialize_wesl_for_anvil, ANVIL_OVERRIDE_NAMES};
        use anvil_gpu::{
            AnvilHwProfile, AnvilPipelineOverrides, AssuranceClass, ColabWorkerProfile,
            EmfSinkOverride,
        };

        let linked =
            link_fau_biomech_triad(&BTreeMap::new()).expect("fau_biomech WESL must link cleanly");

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

        let expected_entries = vec![
            "cs_fau_biomech_stage1_kinetics",
            "cs_fau_biomech_stage2_swarm_affordance",
            "cs_fau_biomech_stage3_skin_lod_optics",
        ];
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
            }
            assert_eq!(out.entry_points, expected_entries);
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
            specialize_fau_biomech_for_anvil(&h5, &BTreeMap::new()).expect("H5 repeat specialize");
        assert_eq!(out_h5, out_h5_repeat);
    }
}
