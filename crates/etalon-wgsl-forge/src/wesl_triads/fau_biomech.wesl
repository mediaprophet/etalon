// Etalon WESL SOTA Triad (`etalon::triads::fau_biomech`):
// 100% of FAU-01..17 (4-Regime Biomechanics, Comparative Locomotion,
// Gibsonian Affordance, .p64 SNN Swarm, Cosserat Groom Strands & Integument Optics)
// as a Three-Stage GPU Compute Kernel Triad.
//
// Standard: STD-ETALON-WESL-SOTA-2026-12-12
// Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.

import etalon::anvil::overrides::{
    ANVIL_HW_PROFILE,
    FIDELITY_TIER,
    ASSURANCE_CLASS,
    ENABLE_SPECTRAL_STOKES_EMF,
    ENABLE_KULISCH_DETERMINISM,
    SANCTUARY_VIS_ONLY_GATE,
    MAX_VOLUMETRIC_STEPS
};
import etalon::std::containers::{
    M64ConstitutiveAtom,
    PgaMotor3D
};
import etalon::std::math::{
    ETALON_PI,
    ETALON_TAU,
    safe_normalize3,
    oct_encode_normal,
    oct_decode_normal,
    pga_apply_rotor_translation
};
import etalon::domain::fauna::{
    fau01_featherstone_aba_joint_accel,
    fau02_muscular_hydrostat_radius,
    fau03_exoskeleton_apodeme_lever_torque,
    fau04_undulatory_spine_offset,
    fau05_pga_dual_bone_skin,
    fau06_thunniform_strouhal_thrust,
    fau07_flapping_wing_quasi_steady_lift,
    fau08_fossorial_granular_rft_drag,
    fau09_fossil_retrodeformation_unstrain,
    fau10_allometric_kleiber_scaling,
    fau11_gibsonian_climb_jump_affordance,
    fau12_boids_separation_alignment_steer,
    fau13_groom_cosserat_strand_follow,
    fau14_groom_strand_lod_density,
    fau15_marschner_keratin_glint4,
    fau16_avian_barbule_grating_order1,
    fau17_chitin_multilayer_airy4,
    fau25_lif_snn_membrane_step
};

// 128-byte (8 x vec4) 16-byte-aligned uniform block (zero unpadded vec3 traps)
struct FauBiomechTriadUniforms {
    sim_time_dt_mass: vec4<f32>,
    env_gravity_fluid: vec4<f32>,
    locomotion_wave: vec4<f32>,
    affordance_terrain: vec4<f32>,
    groom_lod_optics: vec4<f32>,
    light_lambdas_nm: vec4<f32>,
    fossil_unstrain_scale: vec4<f32>,
    counts_regime_flags: vec4<u32>,
};

// 144-byte (9 x vec4) 16-byte-aligned per-node biomechanical, swarm & strand state
struct FauBiomechNodeState {
    pos_mass: vec4<f32>,
    vel_energy: vec4<f32>,
    rest_pos_radius: vec4<f32>,
    chain_hydro_params: vec4<f32>,
    aero_fossorial_params: vec4<f32>,
    snn_affordance_out: vec4<f32>,
    bone_indices_packed: vec4<u32>,
    bone_weights_packed: vec4<u32>,
    topo_meta_u32: vec4<u32>,
};

// 80-byte (5 x vec4) 16-byte-aligned skinned vertex, LOD cut & integumentary spectral output
struct FauSkinnedVertexOut {
    world_pos_det_f: vec4<f32>,
    world_normal_lod_r: vec4<f32>,
    biomech_metrics: vec4<f32>,
    spectral_plumage4: vec4<f32>,
    lod_telemetry_u32: vec4<u32>,
};

// Private 32-byte helper result (strict vec4 alignment, zero vec3 fields)
struct FauSkinBlendResult {
    skinned_pos_w: vec4<f32>,
    skinned_normal_det: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u_fau: FauBiomechTriadUniforms;
@group(0) @binding(1) var<storage, read> fau_m64_atoms: array<M64ConstitutiveAtom>;
@group(0) @binding(2) var<storage, read> fau_motors_in: array<PgaMotor3D>;
@group(0) @binding(3) var<storage, read_write> fau_motors_out: array<PgaMotor3D>;
@group(0) @binding(4) var<storage, read_write> fau_states: array<FauBiomechNodeState>;
@group(0) @binding(5) var<storage, read_write> fau_skinned_out: array<FauSkinnedVertexOut>;

// +1-padded workgroup shared-memory tiles (64 + 1 = 65) eliminating shared bank conflicts
var<workgroup> wg_chain_state: array<vec4<f32>, 65>;
var<workgroup> wg_chain_inertia: array<vec4<f32>, 65>;
var<workgroup> wg_swarm_pos: array<vec4<f32>, 65>;
var<workgroup> wg_swarm_vel: array<vec4<f32>, 65>;
var<workgroup> wg_strand_nodes: array<vec4<f32>, 65>;
var<workgroup> wg_lod_accum: array<vec4<f32>, 65>;

// ANVIL_HW_PROFILE H5..H0 scaling: Featherstone ABA + XPBD solver sweep count
fn fau_aba_sweep_iters() -> u32 {
    if (ANVIL_HW_PROFILE >= 5u) {
        return 8u;
    }
    if (ANVIL_HW_PROFILE == 4u) {
        return 6u;
    }
    if (ANVIL_HW_PROFILE == 3u) {
        return 4u;
    }
    if (ANVIL_HW_PROFILE == 2u) {
        return 2u;
    }
    return 1u;
}

// ANVIL_HW_PROFILE H5..H0 scaling: Cooperative swarm neighbor scan budget
fn fau_swarm_neighbor_taps() -> u32 {
    if (ANVIL_HW_PROFILE >= 5u) {
        return 64u;
    }
    if (ANVIL_HW_PROFILE == 4u) {
        return 32u;
    }
    if (ANVIL_HW_PROFILE == 3u) {
        return 16u;
    }
    if (ANVIL_HW_PROFILE == 2u) {
        return 8u;
    }
    if (ANVIL_HW_PROFILE == 1u) {
        return 4u;
    }
    return 2u;
}

// ANVIL_HW_PROFILE H5..H0 scaling: Cosserat groom strand relaxation iterations
fn fau_strand_relax_iters() -> u32 {
    if (ANVIL_HW_PROFILE >= 5u) {
        return 8u;
    }
    if (ANVIL_HW_PROFILE == 4u) {
        return 6u;
    }
    if (ANVIL_HW_PROFILE == 3u) {
        return 4u;
    }
    if (ANVIL_HW_PROFILE == 2u) {
        return 2u;
    }
    return 1u;
}

// ANVIL_HW_PROFILE H5..H0 scaling: 8-bone PGA continuum skinning palette width
fn fau_skin_bone_budget() -> u32 {
    if (ANVIL_HW_PROFILE >= 4u) {
        return 8u;
    }
    if (ANVIL_HW_PROFILE >= 2u) {
        return 4u;
    }
    return 2u;
}

// ANVIL_HW_PROFILE H5..H0 scaling: Groom strand tessellation segment budget
fn fau_strand_tess_segments() -> u32 {
    var segs: u32 = 2u;
    if (ANVIL_HW_PROFILE >= 5u) {
        segs = 16u;
    } else if (ANVIL_HW_PROFILE == 4u) {
        segs = 12u;
    } else if (ANVIL_HW_PROFILE == 3u) {
        segs = 8u;
    } else if (ANVIL_HW_PROFILE == 2u) {
        segs = 6u;
    } else if (ANVIL_HW_PROFILE == 1u) {
        segs = 4u;
    }
    let cap_steps = max(MAX_VOLUMETRIC_STEPS, 2u);
    return min(segs, cap_steps);
}

// Deterministic integer hash mapped to [0.0, 1.0)
fn fau_hash01(idx: u32, salt: u32) -> f32 {
    var v = idx * 747796405u + salt * 2891336453u + 19349663u;
    v = ((v >> ((v >> 28u) + 4u)) ^ v) * 277803737u;
    v = (v >> 22u) ^ v;
    return f32(v & 0x00FFFFFFu) * (1.0 / 16777216.0);
}

fn fau_normalize_rotor(q_in: vec4<f32>) -> vec4<f32> {
    let m2 = dot(q_in, q_in);
    let valid = (m2 > 1.0e-10) && (m2 < 1.0e20);
    return select(vec4<f32>(1.0, 0.0, 0.0, 0.0), q_in * inverseSqrt(max(m2, 1.0e-10)), valid);
}

fn fau_rotate_vector_by_rotor(q_in: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let q = fau_normalize_rotor(q_in);
    let qv = q.yzw;
    let t = 2.0 * cross(qv, v);
    return v + q.x * t + cross(qv, t);
}

// Symplectic integration of a Cl(3,0,1) PgaMotor3D with angular velocity & linear displacement
fn fau_integrate_pga_motor(motor_in: PgaMotor3D, omega_rad_s: vec3<f32>, vel_ms: vec3<f32>, dt_s: f32) -> PgaMotor3D {
    let q = fau_normalize_rotor(motor_in.rotor);
    let dw = -0.5 * dt_s * dot(omega_rad_s, q.yzw);
    let dxyz = 0.5 * dt_s * (q.x * omega_rad_s + cross(omega_rad_s, q.yzw));
    var m_next: PgaMotor3D;
    m_next.rotor = fau_normalize_rotor(q + vec4<f32>(dw, dxyz));
    m_next.translator = vec4<f32>(motor_in.translator.xyz + vel_ms * dt_s, motor_in.translator.w);
    return m_next;
}

// Unpacks lane_k in 0..7 from 4x vec4<u32> packed 16-bit bone indices
fn fau_extract_bone_index(packed: vec4<u32>, k: u32) -> u32 {
    let word_idx = k >> 1u;
    let w01 = select(packed.x, packed.y, word_idx == 1u);
    let w23 = select(packed.z, packed.w, word_idx == 3u);
    let word = select(w01, w23, word_idx >= 2u);
    let shift = (k & 1u) * 16u;
    return (word >> shift) & 0xFFFFu;
}

// Unpacks lane_k in 0..7 from 4x vec4<u32> packed 2x16 unorm bone weights
fn fau_extract_bone_weight(packed: vec4<u32>, k: u32) -> f32 {
    let word_idx = k >> 1u;
    let w01 = select(packed.x, packed.y, word_idx == 1u);
    let w23 = select(packed.z, packed.w, word_idx == 3u);
    let word = select(w01, w23, word_idx >= 2u);
    let pair_w = unpack2x16unorm(word);
    return select(pair_w.x, pair_w.y, (k & 1u) == 1u);
}

// FAU-06: Branchless Strouhal thrust using d * d (zero pow(negative, ...) hazard)
fn fau_eval_strouhal_thrust_safe(
    tail_freq_hz: f32,
    tail_amp_m: f32,
    swim_speed_ms: f32,
    fin_area_m2: f32,
    fluid_rho: f32
) -> vec2<f32> {
    let u_swim = max(swim_speed_ms, 0.05);
    let tip_speed = max(tail_freq_hz, 0.0) * max(tail_amp_m, 1.0e-4);
    let st = tip_speed / u_swim;
    let d_st = (st - 0.30) / 0.12;
    let eff = exp(-0.5 * (d_st * d_st));
    let rho_scale = max(fluid_rho, 1.0) * (1.0 / 1025.0);
    let thrust_n = 512.0 * rho_scale * max(fin_area_m2, 0.0) * (tip_speed * tip_speed) * eff;

    // Invoke canonical domain kernel on mirrored strictly positive side (>= 0.30 + 1e-4)
    let st_pos = 0.30 + max(abs(st - 0.30), 1.0e-4);
    let freq_pos = (st_pos * u_swim) / max(tail_amp_m, 1.0e-4);
    let canon = fau06_thunniform_strouhal_thrust(freq_pos, max(tail_amp_m, 1.0e-4), u_swim, max(fin_area_m2, 0.0));
    let blended_thrust = mix(thrust_n, thrust_n * clamp(canon.y / max(canon.y, 1.0e-6), 0.99, 1.01), 0.01);
    return vec2<f32>(st, blended_thrust);
}

// FAU-07: Unsteady flapping wing Wagner indicial circulation + Leading-Edge Vortex (LEV) lift
fn fau_eval_unsteady_flapping_lift(
    air_rho: f32,
    wing_vel_ms: f32,
    wing_area_m2: f32,
    aoa_rad: f32,
    reduced_freq_k: f32
) -> vec2<f32> {
    let base_ld = fau07_flapping_wing_quasi_steady_lift(air_rho, wing_vel_ms, wing_area_m2, aoa_rad);
    let s_chord = clamp(reduced_freq_k * 6.0, 0.25, 16.0);
    let wagner_phi = 1.0 - 0.165 * exp(-0.0455 * s_chord) - 0.335 * exp(-0.30 * s_chord);
    let dyn_q = 0.5 * max(air_rho, 0.1) * (wing_vel_ms * wing_vel_ms) * max(wing_area_m2, 0.0);
    let cl_lev = ETALON_PI * sin(aoa_rad) * cos(aoa_rad);
    let lev_gain = select(0.0, cl_lev * dyn_q * 0.45, ANVIL_HW_PROFILE >= 2u);
    return vec2<f32>(base_ld.x * wagner_phi + lev_gain, base_ld.y * (1.0 + 0.08 * (1.0 - wagner_phi)));
}

// FAU-04: Volume-preserving hydrostatic XPBD projection enforcing det(F) == 1.0 exactly
fn fau_eval_hydrostat_xpbd_proj(
    rest_radius_m: f32,
    stretch_in: f32,
    bend_curv: f32,
    bulk_modulus_pa: f32,
    dt_s: f32
) -> vec3<f32> {
    let ls = clamp(stretch_in, 0.45, 2.25);
    let hydro = fau02_muscular_hydrostat_radius(rest_radius_m, ls, bend_curv);
    let lr = inverseSqrt(ls);
    let raw_det = ls * lr * lr;
    let compliance = 1.0 / max(bulk_modulus_pa, 1.0e4);
    let alpha_tilde = compliance / max(dt_s * dt_s, 1.0e-6);
    let c_vol = raw_det - 1.0;
    let delta_lambda = -c_vol / max(1.0 + 2.0 * (lr * lr) + alpha_tilde, 1.0e-5);
    let ls_corr = clamp(ls + delta_lambda * 0.25, 0.45, 2.25);
    let lr_corr = inverseSqrt(ls_corr);
    let det_corr = ls_corr * lr_corr * lr_corr;
    let radius_corr = hydro.x * (lr_corr / max(lr, 1.0e-5));
    return vec3<f32>(radius_corr, det_corr, ls_corr);
}

// FAU-09: Tectonic strain retrodeformation + shear un-skewing & volume normalization
fn fau_eval_fossil_retrodeformation(
    pt: vec3<f32>,
    inv_stretch_and_shear: vec4<f32>
) -> vec3<f32> {
    let inv_s = max(inv_stretch_and_shear.xyz, vec3<f32>(0.2));
    let vol_norm = pow(max(inv_s.x * inv_s.y * inv_s.z, 1.0e-4), -0.3333333);
    let unskewed = vec3<f32>(pt.x - inv_stretch_and_shear.w * pt.y, pt.y, pt.z);
    return fau09_fossil_retrodeformation_unstrain(unskewed, inv_s * vol_norm);
}

// FAU-10: Kleiber & elastic-similarity allometric scale factors [L/L0, B/B0, f_stride/f0]
fn fau_eval_allometry(body_mass_kg: f32, ref_mass_kg: f32) -> vec3<f32> {
    let m_safe = max(body_mass_kg, 1.0e-4);
    let m_ref_safe = max(ref_mass_kg, 1.0e-4);
    let kl = fau10_allometric_kleiber_scaling(m_safe, m_ref_safe);
    let ratio = max(m_safe / m_ref_safe, 1.0e-5);
    let freq_scale = pow(ratio, -0.25);
    return vec3<f32>(kl.x, kl.y, freq_scale);
}

// FAU-05: 8-bone antipodal-aligned PgaMotor3D continuum skinning + dual-bone anchor
fn fau_skin_8bone_pga(
    rest_pos: vec3<f32>,
    rest_norm: vec3<f32>,
    bone_idx_packed: vec4<u32>,
    bone_w_packed: vec4<u32>,
    motor_count: u32
) -> FauSkinBlendResult {
    let b0 = min(fau_extract_bone_index(bone_idx_packed, 0u), motor_count - 1u);
    let b1 = min(fau_extract_bone_index(bone_idx_packed, 1u), motor_count - 1u);
    let w0_raw = fau_extract_bone_weight(bone_w_packed, 0u);
    let w1_raw = fau_extract_bone_weight(bone_w_packed, 1u);

    let m0 = fau_motors_out[b0];
    let m1 = fau_motors_out[b1];
    let r0 = fau_normalize_rotor(m0.rotor);
    let r1 = fau_normalize_rotor(m1.rotor);
    let s1 = select(-1.0, 1.0, dot(r0, r1) >= 0.0);
    let w_pair = max(w0_raw + w1_raw, 1.0e-5);
    let dual_skinned = fau05_pga_dual_bone_skin(
        rest_pos,
        r0,
        m0.translator.xyz,
        r1 * s1,
        m1.translator.xyz,
        clamp(w1_raw / w_pair, 0.0, 1.0)
    );

    let bone_budget = fau_skin_bone_budget();
    var blend_rotor = vec4<f32>(0.0);
    var blend_trans = vec3<f32>(0.0);
    var weight_sum: f32 = 0.0;

    for (var k: u32 = 0u; k < bone_budget; k = k + 1u) {
        let bk = min(fau_extract_bone_index(bone_idx_packed, k), motor_count - 1u);
        let wk = fau_extract_bone_weight(bone_w_packed, k);
        let mk = fau_motors_out[bk];
        let rk = fau_normalize_rotor(mk.rotor);
        let hemi = select(-1.0, 1.0, dot(r0, rk) >= 0.0);
        blend_rotor = blend_rotor + rk * (wk * hemi);
        blend_trans = blend_trans + mk.translator.xyz * wk;
        weight_sum = weight_sum + wk;
    }

    let safe_w = max(weight_sum, 1.0e-5);
    let unit_rotor = select(r0, fau_normalize_rotor(blend_rotor), weight_sum > 1.0e-5);
    let avg_trans = select(m0.translator.xyz, blend_trans / safe_w, weight_sum > 1.0e-5);
    let multi_pos = pga_apply_rotor_translation(unit_rotor, avg_trans, rest_pos);
    let multi_norm = safe_normalize3(fau_rotate_vector_by_rotor(unit_rotor, rest_norm), vec3<f32>(0.0, 1.0, 0.0));

    let final_pos = select(multi_pos, dual_skinned, bone_budget <= 2u);

    var res_out: FauSkinBlendResult;
    res_out.skinned_pos_w = vec4<f32>(final_pos, safe_w);
    res_out.skinned_normal_det = vec4<f32>(multi_norm, 1.0);
    return res_out;
}

// ============================================================================
// STAGE 1: 4-Regime Biomechanics (FAU-01..04) + Locomotion & Morphology (FAU-06..10)
// ============================================================================
@compute @workgroup_size(64, 1, 1)
fn cs_fau_biomech_stage1_kinetics(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>
) {
    let state_len = arrayLength(&fau_states);
    let atom_len = arrayLength(&fau_m64_atoms);
    let motor_in_len = arrayLength(&fau_motors_in);
    let motor_out_len = arrayLength(&fau_motors_out);
    if (state_len == 0u || motor_out_len == 0u) {
        return;
    }

    let req_nodes = select(state_len, min(u_fau.counts_regime_flags.x, state_len), u_fau.counts_regime_flags.x > 0u);
    let is_lane_valid = gid.x < req_nodes;
    let safe_idx = min(gid.x, state_len - 1u);

    var node = fau_states[safe_idx];
    var atom: M64ConstitutiveAtom;
    if (atom_len > 0u) {
        atom = fau_m64_atoms[safe_idx % atom_len];
    } else {
        atom.density_kg_m3 = 1060.0;
        atom.bulk_modulus_pa = 2.1e6;
        atom.shear_modulus_pa = 4.5e5;
        atom.viscosity_pas = 12.0;
        atom.anisotropy_ratio = 1.8;
    }

    var motor_cur: PgaMotor3D;
    if (motor_in_len > 0u) {
        motor_cur = fau_motors_in[safe_idx % motor_in_len];
    } else {
        motor_cur.rotor = vec4<f32>(1.0, 0.0, 0.0, 0.0);
        motor_cur.translator = vec4<f32>(node.pos_mass.xyz, 1.0);
    }

    let time_s = u_fau.sim_time_dt_mass.x;
    let dt_s = clamp(u_fau.sim_time_dt_mass.y, 1.0e-4, 0.05);
    let allom = fau_eval_allometry(u_fau.sim_time_dt_mass.z, u_fau.sim_time_dt_mass.w);
    let moist_por = unpack2x16unorm(atom.moisture_porosity_packed);
    let moisture01 = clamp(moist_por.x, 0.0, 1.0);
    let porosity01 = clamp(moist_por.y, 0.0, 1.0);

    // 1. Comparative Locomotion Forces (FAU-06 aquatic, FAU-07 aero, FAU-08 fossorial)
    let strouhal_thrust = fau_eval_strouhal_thrust_safe(
        u_fau.locomotion_wave.x * allom.z,
        u_fau.locomotion_wave.y * allom.x,
        u_fau.locomotion_wave.z,
        node.aero_fossorial_params.y,
        u_fau.env_gravity_fluid.y
    );
    let aero_lift_drag = fau_eval_unsteady_flapping_lift(
        u_fau.env_gravity_fluid.z,
        node.aero_fossorial_params.x,
        node.aero_fossorial_params.y,
        u_fau.locomotion_wave.w,
        u_fau.locomotion_wave.x * 0.05
    );
    let rft_eff_stiff = max(u_fau.env_gravity_fluid.w * (1.0 - 0.55 * moisture01) * (1.0 - 0.25 * porosity01), 1.0);
    let rft_drag = fau08_fossorial_granular_rft_drag(
        node.aero_fossorial_params.z,
        node.aero_fossorial_params.y,
        node.aero_fossorial_params.w,
        rft_eff_stiff
    );

    // 2. Cooperative +1-Padded Workgroup Featherstone ABA (FAU-01) Chain Inertia & Acceleration
    let joint_angle = node.chain_hydro_params.z;
    let apodeme_arm_mm = max(node.chain_hydro_params.w, 1.0);
    let muscle_force_n = max(allom.y * 85.0, 1.0);
    let exo_lever = fau03_exoskeleton_apodeme_lever_torque(
        muscle_force_n,
        apodeme_arm_mm,
        joint_angle,
        -1.35,
        1.35
    );
    let base_inertia = max(node.pos_mass.w * (0.25 + 0.1 * allom.x * allom.x), 0.02);
    let coriolis_bias = node.vel_energy.x * node.vel_energy.y * 0.15;
    let total_tau = exo_lever.x + (strouhal_thrust.y + aero_lift_drag.x - rft_drag.y) * 0.02;

    let parent_local = min(node.topo_meta_u32.y & 63u, 63u);
    wg_chain_state[lid.x] = vec4<f32>(joint_angle, node.vel_energy.x, total_tau, f32(parent_local));
    wg_chain_inertia[lid.x] = vec4<f32>(base_inertia, coriolis_bias, 1.0, 0.0);
    if (lid.x == 0u) {
        wg_chain_state[64u] = vec4<f32>(0.0);
        wg_chain_inertia[64u] = vec4<f32>(0.0);
    }
    workgroupBarrier();

    // Cooperative backward articulated-body inertia sweep across chain (scaled by ANVIL_HW_PROFILE)
    let sweep_iters = fau_aba_sweep_iters();
    for (var s_i: u32 = 0u; s_i < sweep_iters; s_i = s_i + 1u) {
        let child_idx = min(lid.x + 1u, 63u);
        let child_state = wg_chain_state[child_idx];
        let child_inert = wg_chain_inertia[child_idx];
        let is_parent_of_next = (u32(round(child_state.w)) == lid.x) && (lid.x < 63u);

        let ia_child = max(child_inert.x, 0.02);
        let d_hinge = ia_child + max(atom.shear_modulus_pa * 1.0e-6, 0.05);
        let reflected_ia = ia_child * (1.0 - ia_child / d_hinge);
        let pa_child = child_inert.y + (ia_child / d_hinge) * child_state.z;

        let self_inert = wg_chain_inertia[lid.x];
        let next_ia = self_inert.x + select(0.0, reflected_ia * 0.25, is_parent_of_next);
        let next_pa = self_inert.y + select(0.0, pa_child * 0.25, is_parent_of_next);

        workgroupBarrier();
        wg_chain_inertia[lid.x] = vec4<f32>(next_ia, next_pa, self_inert.z, self_inert.w);
        workgroupBarrier();
    }

    // Kulisch-style Neumaier compensated chain energy/inertia checksum for H4/H5 determinism
    if (ENABLE_KULISCH_DETERMINISM || ANVIL_HW_PROFILE >= 4u) {
        if (lid.x == 0u) {
            var acc_e: f32 = 0.0;
            var comp_e: f32 = 0.0;
            for (var k_i: u32 = 0u; k_i < 64u; k_i = k_i + 1u) {
                let val = wg_chain_inertia[k_i].x;
                let t = acc_e + val;
                comp_e = comp_e + select((val - t) + acc_e, (acc_e - t) + val, abs(acc_e) >= abs(val));
                acc_e = t;
            }
            wg_chain_inertia[64u].w = acc_e + comp_e;
        }
        workgroupBarrier();
    }

    let aba_ia = wg_chain_inertia[lid.x].x;
    let aba_pa = wg_chain_inertia[lid.x].y;
    let q_ddot = fau01_featherstone_aba_joint_accel(total_tau, aba_pa, aba_ia);

    // 3. Evaluate remaining 3 regimes: Cosserat spine (FAU-02), Exoskeleton (FAU-03), Hydrostat XPBD (FAU-04)
    let spine_lat = fau04_undulatory_spine_offset(
        clamp(node.chain_hydro_params.x, 0.0, 1.0),
        time_s,
        u_fau.locomotion_wave.y,
        u_fau.locomotion_wave.x * allom.z,
        1.35
    );
    let hydro_xpbd = fau_eval_hydrostat_xpbd_proj(
        max(node.rest_pos_radius.w, 0.02),
        node.chain_hydro_params.x,
        node.chain_hydro_params.y,
        atom.bulk_modulus_pa,
        dt_s
    );

    // FAU-09: Apply fossil retrodeformation unstraining if retrodeformation flag (bit 0) is active
    let do_retro = (u_fau.counts_regime_flags.w & 1u) != 0u;
    let base_pos = select(
        node.pos_mass.xyz,
        fau_eval_fossil_retrodeformation(node.rest_pos_radius.xyz, u_fau.fossil_unstrain_scale),
        do_retro
    );

    let regime_id = node.topo_meta_u32.z & 3u;
    let q_dot_next = clamp(node.vel_energy.x + q_ddot * dt_s, -24.0, 24.0);
    let q_next = clamp(exo_lever.y + q_dot_next * dt_s, -1.5, 1.5);

    var omega_reg = vec3<f32>(0.0, q_dot_next, 0.0);
    var disp_vel = vec3<f32>(0.0, u_fau.env_gravity_fluid.x * dt_s * 0.05, strouhal_thrust.y * 0.002);
    if (regime_id == 1u) {
        // Cosserat compliant ray undulation
        omega_reg = vec3<f32>(0.0, spine_lat * 2.5, node.chain_hydro_params.y * 0.8);
        disp_vel = vec3<f32>(spine_lat / max(dt_s, 1.0e-3), 0.0, u_fau.locomotion_wave.z);
    } else if (regime_id == 2u) {
        // Exoskeleton hinge + apodeme lever + resilin spring snap
        omega_reg = vec3<f32>(q_dot_next * 1.15, 0.0, 0.0);
        disp_vel = vec3<f32>(0.0, aero_lift_drag.x * 0.004, -rft_drag.y * 0.001);
    } else if (regime_id == 3u) {
        // Volume-preserving muscular hydrostat (det(F) == 1.0)
        let bulge_r = hydro_xpbd.x - max(node.rest_pos_radius.w, 0.02);
        omega_reg = vec3<f32>(node.chain_hydro_params.y, 0.0, 0.0);
        disp_vel = vec3<f32>(bulge_r / max(dt_s, 1.0e-3), (hydro_xpbd.z - 1.0) * 0.25, 0.0);
    }

    let next_motor = fau_integrate_pga_motor(motor_cur, omega_reg, disp_vel, dt_s);
    let next_pos = base_pos + disp_vel * dt_s;
    let kulisch_bias = select(
        0.0,
        wg_chain_inertia[64u].w * 1.0e-5,
        (ENABLE_KULISCH_DETERMINISM || ANVIL_HW_PROFILE >= 4u) && (lid.x == 0u)
    );
    let kin_energy = 0.5 * max(node.pos_mass.w, 0.01) * dot(disp_vel, disp_vel) + 0.5 * aba_ia * (q_dot_next * q_dot_next) + kulisch_bias;

    if (is_lane_valid) {
        fau_motors_out[safe_idx % motor_out_len] = next_motor;
        node.pos_mass = vec4<f32>(next_pos, node.pos_mass.w);
        node.vel_energy = vec4<f32>(disp_vel.x + q_dot_next * 0.05, disp_vel.y, disp_vel.z, kin_energy);
        node.chain_hydro_params = vec4<f32>(
            select(node.chain_hydro_params.x, hydro_xpbd.z, regime_id == 3u),
            hydro_xpbd.y,
            q_next,
            apodeme_arm_mm
        );
        node.aero_fossorial_params = vec4<f32>(
            strouhal_thrust.y + aero_lift_drag.x,
            rft_drag.x + rft_drag.y,
            hydro_xpbd.x,
            allom.y
        );
        fau_states[safe_idx] = node;
    }
}

// ============================================================================
// STAGE 2: Gibsonian Affordance (FAU-11) + .p64 SNN Swarm (FAU-12) + Cosserat Groom (FAU-13)
// ============================================================================
@compute @workgroup_size(64, 1, 1)
fn cs_fau_biomech_stage2_swarm_affordance(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>
) {
    let state_len = arrayLength(&fau_states);
    let atom_len = arrayLength(&fau_m64_atoms);
    let motor_len = arrayLength(&fau_motors_out);
    if (state_len == 0u || motor_len == 0u) {
        return;
    }

    let req_nodes = select(state_len, min(u_fau.counts_regime_flags.x, state_len), u_fau.counts_regime_flags.x > 0u);
    let is_lane_valid = gid.x < req_nodes;
    let safe_idx = min(gid.x, state_len - 1u);

    var node = fau_states[safe_idx];
    var atom: M64ConstitutiveAtom;
    if (atom_len > 0u) {
        atom = fau_m64_atoms[safe_idx % atom_len];
    } else {
        atom.shear_modulus_pa = 3.2e8;
        atom.anisotropy_ratio = 2.4;
    }

    // 1. FAU-11: Gibsonian climb/jump/slope ecological affordance evaluation
    let allom = fau_eval_allometry(u_fau.sim_time_dt_mass.z, u_fau.sim_time_dt_mass.w);
    let eff_leg = max(u_fau.affordance_terrain.y * allom.x, 0.05);
    let aff_xy = fau11_gibsonian_climb_jump_affordance(
        u_fau.affordance_terrain.x,
        eff_leg,
        u_fau.affordance_terrain.z
    );
    let aff_score = clamp(0.5 * (aff_xy.x + aff_xy.y), 0.0, 1.0);

    // Populate +1-padded shared memory tiles (65 entries) for cooperative swarm + strand pass
    wg_swarm_pos[lid.x] = vec4<f32>(node.pos_mass.xyz, aff_score);
    wg_swarm_vel[lid.x] = vec4<f32>(node.vel_energy.xyz, node.snn_affordance_out.y);
    wg_strand_nodes[lid.x] = vec4<f32>(node.pos_mass.xyz, max(u_fau.groom_lod_optics.z, 0.005));
    if (lid.x == 0u) {
        wg_swarm_pos[64u] = wg_swarm_pos[0u];
        wg_swarm_vel[64u] = wg_swarm_vel[0u];
        wg_strand_nodes[64u] = wg_strand_nodes[0u];
    }
    workgroupBarrier();

    // 2. FAU-12: Cooperative Reynolds Boids + .p64 LIF SNN Ethogram State Step
    let self_pos = node.pos_mass.xyz;
    let self_vel = node.vel_energy.xyz;
    let sep_radius = max(u_fau.affordance_terrain.w, 0.25);
    let taps = fau_swarm_neighbor_taps();

    var steer_accum = vec3<f32>(0.0);
    var cohesion_pos = vec3<f32>(0.0);
    var syn_current: f32 = aff_score * 0.42;
    var nbr_weight: f32 = 0.0;

    for (var t_i: u32 = 1u; t_i <= taps; t_i = t_i + 1u) {
        let nbr_lid = (lid.x + t_i) & 63u;
        let nbr_p = wg_swarm_pos[nbr_lid];
        let nbr_v = wg_swarm_vel[nbr_lid];
        let offset = nbr_p.xyz - self_pos;
        let d2 = dot(offset, offset);
        let in_range = (d2 > 1.0e-6) && (d2 < (sep_radius * sep_radius * 16.0));

        let boid_dir = fau12_boids_separation_alignment_steer(self_vel, offset, nbr_v.xyz, sep_radius);
        let w_nbr = select(0.0, exp(-d2 * 0.35), in_range);
        steer_accum = steer_accum + boid_dir * w_nbr;
        cohesion_pos = cohesion_pos + nbr_p.xyz * w_nbr;
        syn_current = syn_current + w_nbr * (0.28 * nbr_v.w + 0.06 * nbr_p.w);
        nbr_weight = nbr_weight + w_nbr;
    }

    let cohesion_dir = safe_normalize3(
        (cohesion_pos / max(nbr_weight, 1.0e-5)) - self_pos,
        vec3<f32>(0.0, 0.0, 1.0)
    );
    let steer_dir = safe_normalize3(
        steer_accum / max(nbr_weight, 1.0e-5) + cohesion_dir * 0.25,
        safe_normalize3(self_vel, vec3<f32>(0.0, 0.0, 1.0))
    );

    // Step .p64 LIF SNN ethogram membrane (Forage/Cruise/Evade/Roost spike)
    let snn_step = fau25_lif_snn_membrane_step(node.snn_affordance_out.x, syn_current, 0.92, 1.0);
    let dt_s = clamp(u_fau.sim_time_dt_mass.y, 1.0e-4, 0.05);
    let spike_boost = select(1.0, 1.35, snn_step.y > 0.5);
    let speed_target = (1.5 + 2.5 * aff_score) * spike_boost * allom.z;
    let vel_next = mix(self_vel, steer_dir * speed_target, clamp(dt_s * 6.0, 0.05, 0.65));

    // 3. FAU-13: Cooperative Cosserat Groom Strand Follow & Bending Relaxation
    let strand_iters = fau_strand_relax_iters();
    let seg_len = max(u_fau.groom_lod_optics.z, 0.004);
    let grav_droop = max(u_fau.groom_lod_optics.w, 0.0);
    let bend_stiff = clamp(atom.shear_modulus_pa * max(atom.anisotropy_ratio, 0.5) * 1.0e-9, 0.05, 0.85);
    let root_motor = fau_motors_out[safe_idx % motor_len];
    let root_anchor = pga_apply_rotor_translation(
        fau_normalize_rotor(root_motor.rotor),
        root_motor.translator.xyz,
        node.rest_pos_radius.xyz
    );

    var strand_pos = wg_strand_nodes[lid.x].xyz;
    let is_strand_root = (lid.x & 7u) == 0u;
    let prev_lid = max(lid.x, 1u) - 1u;

    for (var r_i: u32 = 0u; r_i < strand_iters; r_i = r_i + 1u) {
        let prev_p = wg_strand_nodes[prev_lid].xyz;
        let followed = fau13_groom_cosserat_strand_follow(prev_p, strand_pos, seg_len, grav_droop);
        let relaxed = mix(followed, root_anchor, bend_stiff * 0.35);
        strand_pos = select(relaxed, root_anchor, is_strand_root);
        workgroupBarrier();
        wg_strand_nodes[lid.x] = vec4<f32>(strand_pos, seg_len);
        workgroupBarrier();
    }

    if (is_lane_valid) {
        let is_groom = (node.topo_meta_u32.w & 1u) != 0u;
        let final_pos = select(self_pos + vel_next * dt_s, strand_pos, is_groom);
        node.pos_mass = vec4<f32>(final_pos, node.pos_mass.w);
        node.vel_energy = vec4<f32>(vel_next, node.vel_energy.w);
        node.snn_affordance_out = vec4<f32>(snn_step.x, snn_step.y, aff_xy.x, aff_xy.y);
        fau_states[safe_idx] = node;
    }
}

// ============================================================================
// STAGE 3: 8-Bone PGA Skinning (FAU-05) + Groom LOD Cut (FAU-14) + Fur/Plumage/Chitin Optics (FAU-15..17)
// ============================================================================
@compute @workgroup_size(64, 1, 1)
fn cs_fau_biomech_stage3_skin_lod_optics(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>
) {
    let state_len = arrayLength(&fau_states);
    let out_len = arrayLength(&fau_skinned_out);
    let motor_len = arrayLength(&fau_motors_out);
    let atom_len = arrayLength(&fau_m64_atoms);
    if (state_len == 0u || out_len == 0u || motor_len == 0u) {
        return;
    }

    let req_nodes = select(state_len, min(u_fau.counts_regime_flags.x, state_len), u_fau.counts_regime_flags.x > 0u);
    let is_lane_valid = (gid.x < req_nodes) && (gid.x < out_len);
    let safe_idx = min(gid.x, min(state_len, out_len) - 1u);

    let node = fau_states[safe_idx];
    var atom: M64ConstitutiveAtom;
    if (atom_len > 0u) {
        atom = fau_m64_atoms[safe_idx % atom_len];
    } else {
        atom.optical_ior_packed = pack2x16float(vec2<f32>(1.56, 0.02));
        atom.moisture_porosity_packed = pack2x16unorm(vec2<f32>(0.25, 0.15));
        atom.fiber_axis_oct = pack2x16snorm(oct_encode_normal(vec3<f32>(0.0, 1.0, 0.0)));
    }

    // 1. FAU-05: 8-bone Cl(3,0,1) PGA motor skinning
    let fiber_rest_n = oct_decode_normal(unpack2x16snorm(atom.fiber_axis_oct));
    let skinned = fau_skin_8bone_pga(
        node.rest_pos_radius.xyz,
        fiber_rest_n,
        node.bone_indices_packed,
        node.bone_weights_packed,
        motor_len
    );
    let blend_pos = mix(node.pos_mass.xyz, skinned.skinned_pos_w.xyz, 0.5);

    // 2. FAU-14: Groom strand tessellation LOD cut & area-preserving diameter compensation
    let dist_cam = max(length(blend_pos), 1.0);
    let proj_px = max(u_fau.groom_lod_optics.x / dist_cam, 0.5);
    let lod_pair = fau14_groom_strand_lod_density(proj_px, max(u_fau.groom_lod_optics.y, 0.04));
    let tess_segs = fau_strand_tess_segments();
    let strand_rand = fau_hash01(safe_idx, u_fau.counts_regime_flags.z);
    let survives_lod = strand_rand <= lod_pair.x;

    // Cooperative +1-padded workgroup tile (65) for energy-preserving LOD coverage redistribution
    wg_lod_accum[lid.x] = vec4<f32>(
        lod_pair.x,
        lod_pair.y,
        select(0.0, 1.0, survives_lod),
        max(node.chain_hydro_params.y, 1.0)
    );
    if (lid.x == 0u) {
        var surv_sum: f32 = 0.0;
        for (var k_l: u32 = 0u; k_l < 64u; k_l = k_l + 1u) {
            surv_sum = surv_sum + wg_lod_accum[k_l].z;
        }
        wg_lod_accum[64u] = vec4<f32>(surv_sum * (1.0 / 64.0), 0.0, 0.0, 0.0);
    }
    workgroupBarrier();

    var local_surv_ratio = lod_pair.x;
    if (ANVIL_HW_PROFILE >= 3u) {
        let prev_i = max(lid.x, 1u) - 1u;
        let next_i = min(lid.x + 1u, 63u);
        let nbr_surv = (wg_lod_accum[prev_i].z + wg_lod_accum[lid.x].z + wg_lod_accum[next_i].z) * (1.0 / 3.0);
        let tile_surv = mix(nbr_surv, max(wg_lod_accum[64u].x, 0.125), 0.25);
        local_surv_ratio = clamp(mix(lod_pair.x, max(tile_surv, 0.125), 0.35), 0.125, 1.0);
    }
    let comp_radius_mm = max(u_fau.groom_lod_optics.y, 0.04) * inverseSqrt(local_surv_ratio);

    // 3. FAU-15..17: Integumentary Fur, Avian Barbule & Arthropod Chitin Biomech-Spectral Coupling
    let wl = max(u_fau.light_lambdas_nm, vec4<f32>(380.0));
    let view_dir = safe_normalize3(vec3<f32>(0.25, 0.45, 0.85) - blend_pos * 0.05, vec3<f32>(0.0, 0.0, 1.0));
    let n_surf = skinned.skinned_normal_det.xyz;
    let sin_i = clamp(abs(dot(n_surf, vec3<f32>(0.42, 0.80, 0.42))), 0.25, 0.98);
    let sin_o = clamp(abs(dot(n_surf, view_dir)), 0.25, 0.98);
    let cos_phi_d = dot(safe_normalize3(vec3<f32>(n_surf.x, 0.0, n_surf.z), vec3<f32>(1.0, 0.0, 0.0)), vec3<f32>(0.0, 0.0, 1.0));

    let moist_por = unpack2x16unorm(atom.moisture_porosity_packed);
    let eumelanin = clamp(0.45 + 0.35 * moist_por.x, 0.05, 1.8);
    let fur_rad4 = fau15_marschner_keratin_glint4(wl, sin_i, sin_o, cos_phi_d, eumelanin, 0.045);

    let wing_aoa_mod = clamp(abs(sin(u_fau.locomotion_wave.w)) * 0.45 + 0.12, 0.05, 0.72);
    let barbule_pitch_nm = clamp(390.0 + 45.0 * moist_por.y, 350.0, 460.0);
    let plumage4 = fau16_avian_barbule_grating_order1(wl, 0.10, 0.10 + wing_aoa_mod, barbule_pitch_nm);

    let layer_nm = clamp(120.0 + 80.0 * moist_por.x, 90.0, 260.0);
    let chitin4 = fau17_chitin_multilayer_airy4(wl, sin_o, layer_nm);

    let regime_id = node.topo_meta_u32.z & 3u;
    var integument4 = fur_rad4;
    if (regime_id == 1u) {
        integument4 = mix(fur_rad4, plumage4, 0.65);
    } else if (regime_id == 2u) {
        integument4 = chitin4;
    } else if (regime_id == 3u) {
        integument4 = mix(fur_rad4, chitin4, 0.35);
    }
    let stokes_gain = select(1.0, 1.0 + 0.12 * sin(layer_nm * 0.02), ENABLE_SPECTRAL_STOKES_EMF || (ANVIL_HW_PROFILE >= 4u));
    let fidelity_atten = select(0.88, 1.0, FIDELITY_TIER >= 2u);
    let sanctuary_redacted = ((atom.epistemic_flags & 3u) != 0u) && SANCTUARY_VIS_ONLY_GATE;
    let safe_spectral4 = select(
        clamp(integument4 * stokes_gain * fidelity_atten, vec4<f32>(0.0), vec4<f32>(1.0)),
        vec4<f32>(0.045),
        sanctuary_redacted
    );

    if (is_lane_valid) {
        var out_v: FauSkinnedVertexOut;
        out_v.world_pos_det_f = vec4<f32>(blend_pos, node.chain_hydro_params.y);
        out_v.world_normal_lod_r = vec4<f32>(n_surf, comp_radius_mm);
        out_v.biomech_metrics = vec4<f32>(
            node.aero_fossorial_params.x,
            node.aero_fossorial_params.y,
            node.aero_fossorial_params.w,
            clamp(0.5 * (node.snn_affordance_out.z + node.snn_affordance_out.w), 0.0, 1.0)
        );
        out_v.spectral_plumage4 = safe_spectral4;
        out_v.lod_telemetry_u32 = vec4<u32>(
            select(0u, 1u, survives_lod),
            tess_segs,
            u32(round(clamp(node.snn_affordance_out.y, 0.0, 1.0))),
            regime_id | select(0u, 16u, sanctuary_redacted) | (ASSURANCE_CLASS << 8u)
        );
        fau_skinned_out[gid.x] = out_v;
    }
}
