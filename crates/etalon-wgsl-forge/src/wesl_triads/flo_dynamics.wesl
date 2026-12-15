// Etalon WESL SOTA Triad (`etalon::triads::flo_dynamics`):
// 100% of FLO-01..14 (Flora Morphogenesis, Xylogenesis, Hydraulics, Rhizosphere,
// Vogel Wind, Turgor & Pyrolysis) as a Three-Stage GPU Compute Kernel Triad.
//
// Standard: STD-ETALON-WESL-SOTA-2026-12-12
// Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.

import etalon::anvil::overrides;
import etalon::std::containers::{M64ConstitutiveAtom, PgaMotor3D};
import etalon::std::containers::{EmfEcologicalFlux16};
import etalon::std::math;
import etalon::domain::flora;

const FLO_DYN_INV_64: f32 = 0.015625;
const FLO_DYN_OSMOTIC_RT: f32 = 2.478957;

// 160-byte (10 x vec4) 16-byte-aligned uniform block (zero unpadded vec3 traps)
struct FloDynamicsTriadUniforms {
    sim_time_dt_wind_u: vec4<f32>,
    wind_vec_gust_vpd: vec4<f32>,
    canopy_irrad_flux: vec4<f32>,
    photosynth_pheno: vec4<f32>,
    hydraulics_turgor: vec4<f32>,
    morpho_allometry: vec4<f32>,
    rhizosphere_trade: vec4<f32>,
    fracture_contact_fire: vec4<f32>,
    collider_pos_bark: vec4<f32>,
    counts_seed_flags: vec4<u32>,
};

// 160-byte (10 x vec4) 16-byte-aligned per-node botanical state
struct FloDynamicsNodeState {
    pos_radius: vec4<f32>,
    vel_length: vec4<f32>,
    attractor_tropism: vec4<f32>,
    cambium_pigments: vec4<f32>,
    xylem_phloem_state: vec4<f32>,
    stomata_rhizo_state: vec4<f32>,
    vogel_fracture_state: vec4<f32>,
    pyrolysis_contact_state: vec4<f32>,
    rest_pos_stiffness: vec4<f32>,
    topo_meta_u32: vec4<u32>,
};

// 96-byte (6 x vec4) 16-byte-aligned deformed canopy/root/pyrolysis output
struct FloDynamicsVertexOut {
    world_pos_radius: vec4<f32>,
    world_normal_curl: vec4<f32>,
    hydraulics_photosynth: vec4<f32>,
    phloem_rhizo_metrics: vec4<f32>,
    vogel_fracture_pyro: vec4<f32>,
    telemetry_u32: vec4<u32>,
};

@group(0) @binding(0) var<uniform> u_flo: FloDynamicsTriadUniforms;
@group(0) @binding(1) var<storage, read> flo_m64_atoms: array<M64ConstitutiveAtom>;
@group(0) @binding(2) var<storage, read> flo_motors_in: array<PgaMotor3D>;
@group(0) @binding(3) var<storage, read_write> flo_motors_out: array<PgaMotor3D>;
@group(0) @binding(4) var<storage, read_write> flo_states: array<FloDynamicsNodeState>;
@group(0) @binding(5) var<storage, read_write> flo_outputs: array<FloDynamicsVertexOut>;

// +1-padded 64-lane workgroup shared-memory tiles (64 + 1 = 65) eliminating shared bank conflicts
var<workgroup> wg_flo_pos_rad: array<vec4<f32>, 65>;
var<workgroup> wg_flo_hydro_sugar: array<vec4<f32>, 65>;
var<workgroup> wg_flo_attr_wind: array<vec4<f32>, 65>;
var<workgroup> wg_flo_thermo_char: array<vec4<f32>, 65>;
var<workgroup> wg_flo_meta: array<vec4<u32>, 65>;

// ANVIL_HW_PROFILE H5..H0 scaling: hierarchical Da Vinci pipe & space-colonization sweep count
fn flo_dyn_pipe_relax_iters() -> u32 {
    var iters: u32 = 1u;
    if (ANVIL_HW_PROFILE >= 5u) {
        iters = 8u;
    } else if (ANVIL_HW_PROFILE == 4u) {
        iters = 6u;
    } else if (ANVIL_HW_PROFILE == 3u) {
        iters = 4u;
    } else if (ANVIL_HW_PROFILE == 2u) {
        iters = 2u;
    }
    let scaled = select(iters, max(iters >> 1u, 1u), FIDELITY_TIER <= 1u);
    return min(scaled, max(MAX_VOLUMETRIC_STEPS, 1u));
}

// ANVIL_HW_PROFILE H5..H0 scaling: coupled xylem-phloem-mycorrhizal relaxation sweeps
fn flo_dyn_hydraulic_sweep_iters() -> u32 {
    var iters: u32 = 1u;
    if (ANVIL_HW_PROFILE >= 5u) {
        iters = 12u;
    } else if (ANVIL_HW_PROFILE == 4u) {
        iters = 8u;
    } else if (ANVIL_HW_PROFILE == 3u) {
        iters = 6u;
    } else if (ANVIL_HW_PROFILE == 2u) {
        iters = 4u;
    } else if (ANVIL_HW_PROFILE == 1u) {
        iters = 2u;
    }
    let scaled = select(iters, max(iters >> 1u, 1u), FIDELITY_TIER <= 1u);
    return min(scaled, max(MAX_VOLUMETRIC_STEPS, 1u));
}

// ANVIL_HW_PROFILE H5..H0 scaling: cooperative workgroup neighbor scan taps
fn flo_dyn_neighbor_taps() -> u32 {
    if (ANVIL_HW_PROFILE >= 5u) {
        return 32u;
    }
    if (ANVIL_HW_PROFILE == 4u) {
        return 16u;
    }
    if (ANVIL_HW_PROFILE == 3u) {
        return 8u;
    }
    if (ANVIL_HW_PROFILE == 2u) {
        return 4u;
    }
    if (ANVIL_HW_PROFILE == 1u) {
        return 2u;
    }
    return 1u;
}

// ANVIL_HW_PROFILE H5..H0 scaling: 4-order Vogel aerodynamic wind reconfiguration hierarchy cap
fn flo_dyn_vogel_wind_order_cap() -> u32 {
    if (ANVIL_HW_PROFILE >= 3u) {
        return 4u;
    }
    if (ANVIL_HW_PROFILE == 2u) {
        return 3u;
    }
    if (ANVIL_HW_PROFILE == 1u) {
        return 2u;
    }
    return 1u;
}

fn flo_dyn_resolve_archetype(gid_x: u32, node_meta_z: u32) -> u32 {
    let sel = u_flo.counts_seed_flags.y;
    let use_per_node = (u_flo.counts_seed_flags.w & 2u) != 0u;
    let node_arch = (node_meta_z >> 16u) & 0xFFu;
    let composite_arch = gid_x % 14u;
    let uniform_arch = select(min(sel, 13u), composite_arch, sel >= 14u);
    return select(uniform_arch, min(node_arch, 13u), use_per_node);
}

fn flo_dyn_default_atom() -> M64ConstitutiveAtom {
    var atom: M64ConstitutiveAtom;
    atom.density_kg_m3 = 680.0;
    atom.bulk_modulus_pa = 1.1e9;
    atom.shear_modulus_pa = 7.5e8;
    atom.viscosity_pas = 0.08;
    atom.fiber_axis_oct = pack2x16snorm(oct_encode_normal(vec3<f32>(0.0, 1.0, 0.0)));
    atom.anisotropy_ratio = 6.5;
    atom.moisture_porosity_packed = pack2x16unorm(vec2<f32>(0.52, 0.36));
    atom.thermal_packed = pack2x16float(vec2<f32>(0.18, 2200.0));
    atom.electrochem_packed = pack2x16float(vec2<f32>(-0.45, 0.14));
    atom.damage_fatigue_packed = pack2x16unorm(vec2<f32>(0.02, 0.04));
    atom.optical_ior_packed = pack2x16float(vec2<f32>(1.48, 0.015));
    atom.ontology_qhash_low = 0u;
    atom.ontology_qhash_high = 0u;
    atom.epistemic_flags = 0u;
    atom.temp_kelvin_ita_packed = pack2x16float(vec2<f32>(296.15, 22.0));
    atom.reserved_crc32c = 0u;
    return atom;
}

fn flo_dyn_normalize_rotor(q_in: vec4<f32>) -> vec4<f32> {
    let m2 = dot(q_in, q_in);
    let valid = (m2 > 1.0e-10) && (m2 < 1.0e20);
    return select(vec4<f32>(1.0, 0.0, 0.0, 0.0), q_in * inverseSqrt(max(m2, 1.0e-10)), valid);
}

fn flo_dyn_rotate_vector(q_in: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let q = flo_dyn_normalize_rotor(q_in);
    let qv = q.yzw;
    let t = 2.0 * cross(qv, v);
    return v + q.x * t + cross(qv, t);
}

fn flo_dyn_integrate_pga_motor(
    motor_in: PgaMotor3D,
    omega_rad_s: vec3<f32>,
    vel_ms: vec3<f32>,
    dt_s: f32
) -> PgaMotor3D {
    let q = flo_dyn_normalize_rotor(motor_in.rotor);
    let dw = -0.5 * dt_s * dot(omega_rad_s, q.yzw);
    let dxyz = 0.5 * dt_s * (q.x * omega_rad_s + cross(omega_rad_s, q.yzw));
    var m_next: PgaMotor3D;
    m_next.rotor = flo_dyn_normalize_rotor(q + vec4<f32>(dw, dxyz));
    m_next.translator = vec4<f32>(motor_in.translator.xyz + vel_ms * dt_s, motor_in.translator.w);
    return m_next;
}

// ============================================================================
// STAGE 1: Morphogenesis, Phyllotaxis, Space Colonization, Da Vinci Pipe,
//          Xylogenesis Rings & Rhizosphere Root-Soil Tropism
// ============================================================================
@compute @workgroup_size(64, 1, 1)
fn cs_flo_dynamics_stage1_morpho_xylogenesis(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>
) {
    let state_len = arrayLength(&flo_states);
    let motor_out_len = arrayLength(&flo_motors_out);
    if (state_len == 0u || motor_out_len == 0u) {
        return;
    }

    let req_nodes = select(
        state_len,
        min(u_flo.counts_seed_flags.x, state_len),
        u_flo.counts_seed_flags.x > 0u
    );
    let safe_nodes = max(req_nodes, 1u);
    let is_lane_valid = gid.x < req_nodes;
    let safe_idx = min(gid.x, state_len - 1u);

    var node = flo_states[safe_idx];
    let atom_len = arrayLength(&flo_m64_atoms);
    var atom = flo_dyn_default_atom();
    if (atom_len > 0u) {
        atom = flo_m64_atoms[safe_idx % atom_len];
    }

    let motor_in_len = arrayLength(&flo_motors_in);
    var motor_cur: PgaMotor3D;
    if (motor_in_len > 0u) {
        motor_cur = flo_motors_in[safe_idx % motor_in_len];
    } else {
        motor_cur.rotor = vec4<f32>(1.0, 0.0, 0.0, 0.0);
        motor_cur.translator = vec4<f32>(node.pos_radius.xyz, 1.0);
    }

    let dt_s = clamp(u_flo.sim_time_dt_wind_u.y, 1.0e-4, 0.1);
    let arch_id = flo_dyn_resolve_archetype(gid.x, node.topo_meta_u32.z);
    let branch_order = node.topo_meta_u32.z & 3u;
    let phyllo_idx = (node.topo_meta_u32.z >> 8u) & 0xFFu;
    let is_root = ((node.topo_meta_u32.w & 1u) != 0u) || (arch_id == 7u);
    let is_samara = ((node.topo_meta_u32.w & 4u) != 0u) || (arch_id == 9u);

    let moist_por = unpack2x16unorm(atom.moisture_porosity_packed);
    let moisture01 = clamp(moist_por.x, 0.02, 0.98);
    let porosity01 = clamp(moist_por.y, 0.02, 0.98);
    let fiber_dir = safe_normalize3(
        oct_decode_normal(unpack2x16snorm(atom.fiber_axis_oct)),
        vec3<f32>(0.0, 1.0, 0.0)
    );

    // FLO-06: Vogel golden-spiral organ placement (2.39996323 rad divergence)
    let spiral_c = max(u_flo.morpho_allometry.w, 0.01);
    let spiral_xy = flo06_vogel_golden_spiral_organ_xy(phyllo_idx, spiral_c);
    let base_pos = node.pos_radius.xyz;
    let cur_radius = max(node.pos_radius.w, 0.002);

    // Populate +1-padded workgroup tiles (65 slots) for cooperative morphogenesis & pipe merge
    wg_flo_pos_rad[lid.x] = vec4<f32>(base_pos, cur_radius);
    wg_flo_attr_wind[lid.x] = vec4<f32>(
        node.attractor_tropism.xyz + vec3<f32>(spiral_xy.x * 0.04, 0.0, spiral_xy.y * 0.04),
        max(node.attractor_tropism.w, 0.1)
    );
    wg_flo_hydro_sugar[lid.x] = vec4<f32>(
        moisture01,
        porosity01,
        max(node.xylem_phloem_state.z, 0.05),
        max(node.stomata_rhizo_state.z, 0.02)
    );
    let parent_local = min(node.topo_meta_u32.y & 63u, 63u);
    wg_flo_meta[lid.x] = vec4<u32>(parent_local, branch_order, arch_id, node.topo_meta_u32.w);
    if (lid.x == 0u) {
        let halo_idx = min(safe_idx + 64u, safe_nodes - 1u);
        let halo_st = flo_states[min(halo_idx, state_len - 1u)];
        wg_flo_pos_rad[64u] = vec4<f32>(halo_st.pos_radius.xyz, max(halo_st.pos_radius.w, 0.002));
        wg_flo_attr_wind[64u] = vec4<f32>(halo_st.attractor_tropism.xyz, max(halo_st.attractor_tropism.w, 0.1));
        wg_flo_hydro_sugar[64u] = vec4<f32>(moisture01, porosity01, 0.05, 0.02);
        wg_flo_meta[64u] = halo_st.topo_meta_u32;
    }
    workgroupBarrier();

    // FLO-01: Cooperative space-colonization attractor centroid scan across +1-padded tile
    let taps = flo_dyn_neighbor_taps();
    var attr_accum = vec3<f32>(0.0);
    var attr_w_sum: f32 = 0.0;
    var moist_grad = vec3<f32>(0.0);
    for (var t_i: u32 = 1u; t_i <= taps; t_i = t_i + 1u) {
        let nbr_lid = (lid.x + t_i) & 63u;
        let nbr_pos = wg_flo_pos_rad[nbr_lid].xyz;
        let nbr_attr = wg_flo_attr_wind[nbr_lid].xyz;
        let nbr_moist = wg_flo_hydro_sugar[nbr_lid].x;
        let d_attr = nbr_attr - base_pos;
        let d2 = dot(d_attr, d_attr);
        let w = exp(-clamp(d2 * 0.15, 0.0, 12.0));
        attr_accum = attr_accum + nbr_attr * w;
        attr_w_sum = attr_w_sum + w;
        moist_grad = moist_grad + (nbr_pos - base_pos) * (nbr_moist - moisture01);
    }
    let mean_attr = select(
        node.attractor_tropism.xyz,
        attr_accum / max(attr_w_sum, 1.0e-5),
        attr_w_sum > 1.0e-5
    );
    let kill_dist = max(u_flo.morpho_allometry.x, 0.01);
    let step_len = max(u_flo.morpho_allometry.y, 0.001) * dt_s;
    let colon_step = flo01_space_colonization_attractor_pull(base_pos, mean_attr, kill_dist, step_len);

    // FLO-08: Rhizosphere root hydrotropism / gravitropism & phototropic shoot tropism
    let pen_mpa = max(u_flo.rhizosphere_trade.x * (1.0 - 0.45 * moisture01), 0.05);
    let root_dir = flo08_root_hydrotropism_steer(fiber_dir, moist_grad, pen_mpa);
    let light_up = safe_normalize3(
        vec3<f32>(spiral_xy.x * 0.18, 1.0, spiral_xy.y * 0.18),
        vec3<f32>(0.0, 1.0, 0.0)
    );
    let tropic_dir = safe_normalize3(
        select(mix(fiber_dir, light_up, 0.25), root_dir, is_root),
        vec3<f32>(0.0, 1.0, 0.0)
    );
    let shoot_pos = mix(base_pos, colon_step.xyz, select(0.15, 0.85, colon_step.w > 0.5)) + tropic_dir * (step_len * 0.25);

    // FLO-10: Seed / samara propagule autorotation displacement when dispersal active
    let samara_pos = flo10_samara_autorotation_drift(
        base_pos,
        u_flo.wind_vec_gust_vpd.xyz,
        0.95,
        dt_s
    );
    let grown_pos = select(shoot_pos, samara_pos, is_samara && ((u_flo.counts_seed_flags.w & 8u) != 0u));

    // FLO-02: Cooperative Da Vinci pipe-model parent-child sapwood area conservation
    let pipe_exp_n = clamp(u_flo.morpho_allometry.z, 1.5, 3.0);
    let pipe_iters = flo_dyn_pipe_relax_iters();
    for (var p_i: u32 = 0u; p_i < pipe_iters; p_i = p_i + 1u) {
        let cur_r = max(wg_flo_pos_rad[lid.x].w, 1.0e-4);
        let child_a_lid = min(lid.x + 1u, 63u);
        let child_b_lid = min(lid.x + 2u, 64u);
        let is_parent_a = (wg_flo_meta[child_a_lid].x == lid.x) && (lid.x < 63u);
        let is_parent_b = (wg_flo_meta[child_b_lid].x == lid.x) && (lid.x < 62u);
        let r_a = select(cur_r * 0.70710678, max(wg_flo_pos_rad[child_a_lid].w, 1.0e-4), is_parent_a);
        let r_b = select(cur_r * 0.70710678, max(wg_flo_pos_rad[child_b_lid].w, 1.0e-4), is_parent_b);
        let pipe_r = flo02_davinci_pipe_parent_radius(max(r_a, 1.0e-4), max(r_b, 1.0e-4), pipe_exp_n);
        let next_r = select(cur_r, max(pipe_r, cur_r), is_parent_a || is_parent_b);
        workgroupBarrier();
        wg_flo_pos_rad[lid.x] = vec4<f32>(grown_pos, next_r);
        if (lid.x == 0u) {
            wg_flo_pos_rad[64u] = vec4<f32>(grown_pos, next_r);
        }
        workgroupBarrier();
    }
    let pipe_radius_out = max(wg_flo_pos_rad[lid.x].w, 0.002);

    // FLO-03: Cambium xylogenesis ring & reaction wood eccentricity
    let lean_mag2 = tropic_dir.x * tropic_dir.x + tropic_dir.z * tropic_dir.z;
    let lean_has_horiz = lean_mag2 > 1.0e-10;
    let lean_dir = select(0.0, atan2(tropic_dir.z, select(1.0, tropic_dir.x, lean_has_horiz)), lean_has_horiz);
    let organ_theta = f32(phyllo_idx) * VOGEL_GOLDEN_ANGLE_RAD;
    let lean_mag = clamp(sqrt(lean_mag2), 0.0, 0.6);
    let camb_ring_density = flo03_cambium_reaction_wood_ring(
        max(node.cambium_pigments.x, 0.1),
        organ_theta,
        lean_dir,
        lean_mag
    );
    let sugar_c = max(node.xylem_phloem_state.z, 0.05);
    let ring_growth_mm = 0.015 * dt_s * (0.4 + 0.6 * camb_ring_density) * clamp(sugar_c, 0.1, 2.0);
    let next_ring_mm = node.cambium_pigments.x + ring_growth_mm;

    // FLO-08/09: Root anchorage overturning capacity & mycorrhizal C-P mutualism
    let soil_cohesion_kpa = max(u_flo.rhizosphere_trade.y, 5.0) * (1.0 - 0.35 * porosity01) * (0.65 + 0.35 * moisture01);
    let root_r3 = pipe_radius_out * pipe_radius_out * pipe_radius_out;
    let anchorage_nm = soil_cohesion_kpa * 1.0e3 * (root_r3 * 28.0 + 0.08 * cur_radius);
    let fungal_p = max(node.stomata_rhizo_state.z, u_flo.rhizosphere_trade.w);
    let cp_trade = flo09_mycorrhizal_carbon_phosphorus_exchange(
        sugar_c,
        fungal_p,
        u_flo.rhizosphere_trade.z
    );

    if (is_lane_valid) {
        node.pos_radius = vec4<f32>(grown_pos, pipe_radius_out);
        node.attractor_tropism = vec4<f32>(
            mean_attr,
            max(node.attractor_tropism.w, 0.1)
        );
        node.cambium_pigments = vec4<f32>(
            next_ring_mm,
            node.cambium_pigments.y,
            node.cambium_pigments.z,
            node.cambium_pigments.w
        );
        node.stomata_rhizo_state = vec4<f32>(
            node.stomata_rhizo_state.x,
            node.stomata_rhizo_state.y,
            max(fungal_p + cp_trade.y * dt_s, 0.01),
            anchorage_nm
        );
        node.xylem_phloem_state.z = max(sugar_c - cp_trade.x * dt_s * 0.25, 0.01);
        node.topo_meta_u32.z = (node.topo_meta_u32.z & 0x00FFFFFFu) | (1u << 24u);
        flo_states[safe_idx] = node;
        if (safe_idx < motor_out_len) {
            flo_motors_out[safe_idx] = motor_cur;
        }
    }
}

// ============================================================================
// STAGE 2: Canopy Irradiance, FvCB Photosynthesis & Stomatal Conductance,
//          Cohesion-Tension Xylem Hydraulics, Munch Phloem Translocation,
//          Phenology Senescence & Pyrolysis / Char Insulation
// ============================================================================
@compute @workgroup_size(64, 1, 1)
fn cs_flo_dynamics_stage2_hydraulics_metabolism(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>
) {
    let state_len = arrayLength(&flo_states);
    if (state_len == 0u) {
        return;
    }

    let req_nodes = select(
        state_len,
        min(u_flo.counts_seed_flags.x, state_len),
        u_flo.counts_seed_flags.x > 0u
    );
    let safe_nodes = max(req_nodes, 1u);
    let is_lane_valid = gid.x < req_nodes;
    let safe_idx = min(gid.x, state_len - 1u);

    var node = flo_states[safe_idx];
    let atom_len = arrayLength(&flo_m64_atoms);
    var atom = flo_dyn_default_atom();
    if (atom_len > 0u) {
        atom = flo_m64_atoms[safe_idx % atom_len];
    }

    let dt_s = clamp(u_flo.sim_time_dt_wind_u.y, 1.0e-4, 0.1);
    let arch_id = flo_dyn_resolve_archetype(gid.x, node.topo_meta_u32.z);
    let branch_order = node.topo_meta_u32.z & 3u;
    let moist_por = unpack2x16unorm(atom.moisture_porosity_packed);
    let moisture01 = clamp(moist_por.x, 0.02, 0.98);
    let temp_ita = unpack2x16float(atom.temp_kelvin_ita_packed);
    let atom_temp_k = clamp(temp_ita.x, 220.0, 1400.0);

    // FLO-07: Phenological pigment evolution (clamped <= 0.999 to avoid zero-base pow)
    let chl_init = max(node.cambium_pigments.y, 28.0);
    let antho_max = max(node.cambium_pigments.w, 4.5);
    let autumn_t = clamp(u_flo.photosynth_pheno.w, 0.0, 0.999);
    let pigments3 = flo07_senescence_pigment_evolution(chl_init, antho_max, autumn_t);
    let chl_factor = clamp(pigments3.x / max(chl_init, 1.0), 0.1, 1.2);

    // FLO-05: Beer-Lambert canopy sublayer irradiance & Farquhar FvCB + stomatal conductance
    var top_flux: EmfEcologicalFlux16;
    top_flux.uv_par_nir_lwir_wm2 = max(u_flo.canopy_irrad_flux, vec4<f32>(0.0));
    let sub_flux = flo08_canopy_sublayer_flux(
        top_flux,
        max(node.attractor_tropism.w, 0.1),
        0.74,
        0.78
    );
    let leaf_temp_k = clamp(u_flo.photosynth_pheno.x, 260.0, 335.0);
    let ci_pa = max(u_flo.photosynth_pheno.y, 5.0);
    let p_boost = clamp(0.75 + 0.35 * node.stomata_rhizo_state.z, 0.65, 1.35);
    let vcmax_eff = max(u_flo.photosynth_pheno.z, 10.0) * chl_factor * p_boost;
    let jmax_eff = vcmax_eff * 1.95;
    let fvcb = flo05_farquhar_photosynthesis_rate(sub_flux, leaf_temp_k, ci_pa, vcmax_eff, jmax_eff);

    // Bark pyrolysis, char progression & cambial epicormic viability
    let fire_flag = (u_flo.counts_seed_flags.w & 4u) != 0u;
    let raw_fire_k = max(u_flo.fracture_contact_fire.z, atom_temp_k);
    let surf_temp_k = select(atom_temp_k, raw_fire_k, fire_flag || (raw_fire_k > 315.0));
    let bark_cm = max(u_flo.collider_pos_bark.w, 0.15);
    let fire_dur_s = max(u_flo.fracture_contact_fire.w, 1.0);
    let pyro = flo15_pyrolysis_bark_insulation_epicormic(surf_temp_k, bark_cm, fire_dur_s);
    let char_rate = smoothstep(540.0, 820.0, surf_temp_k) * 0.045;
    let char_depth_cm = min(node.pyrolysis_contact_state.y + char_rate * dt_s, bark_cm);
    let epicormic_viable = pyro.y;

    // Coupled xylem cohesion-tension & Munch phloem translocation in +1-padded 65-slot tile
    let soil_psi_mpa = min(u_flo.hydraulics_turgor.x, -0.02);
    let p50_mpa = min(u_flo.hydraulics_turgor.y, -0.5);
    let cav_slope = max(u_flo.hydraulics_turgor.z, 0.2);
    let tlp_mpa = max(u_flo.hydraulics_turgor.w, 0.6);
    let vpd_kpa = max(u_flo.wind_vec_gust_vpd.w, 0.1);

    let g_stom_init = max(fvcb.y * (1.0 - 0.85 * clamp(node.xylem_phloem_state.y, 0.0, 0.98)) / (1.0 + 0.18 * vpd_kpa), 0.01);
    let sap_mu = max(atom.viscosity_pas, 0.02);

    let parent_local = min(node.topo_meta_u32.y & 63u, 63u);
    wg_flo_pos_rad[lid.x] = vec4<f32>(node.pos_radius.xyz, max(node.pos_radius.w, 0.002));
    wg_flo_hydro_sugar[lid.x] = vec4<f32>(
        min(node.xylem_phloem_state.x, soil_psi_mpa),
        clamp(node.xylem_phloem_state.y, 0.0, 0.99),
        max(node.xylem_phloem_state.z, 0.05),
        max(node.xylem_phloem_state.w, 0.05)
    );
    wg_flo_thermo_char[lid.x] = vec4<f32>(
        fvcb.x,
        g_stom_init,
        max(node.stomata_rhizo_state.z, 0.02),
        epicormic_viable
    );
    wg_flo_meta[lid.x] = vec4<u32>(parent_local, branch_order, arch_id, node.topo_meta_u32.w);
    if (lid.x == 0u) {
        let halo_idx = min(safe_idx + 64u, safe_nodes - 1u);
        let halo_st = flo_states[min(halo_idx, state_len - 1u)];
        wg_flo_pos_rad[64u] = vec4<f32>(halo_st.pos_radius.xyz, max(halo_st.pos_radius.w, 0.002));
        wg_flo_hydro_sugar[64u] = vec4<f32>(soil_psi_mpa, 0.05, 0.4, 0.8);
        wg_flo_thermo_char[64u] = vec4<f32>(fvcb.x, g_stom_init, 0.1, 1.0);
        wg_flo_meta[64u] = halo_st.topo_meta_u32;
    }
    workgroupBarrier();

    let hyd_iters = flo_dyn_hydraulic_sweep_iters();
    let dt_sub = dt_s / f32(max(hyd_iters, 1u));
    let prev_i = select(0u, lid.x - 1u, lid.x > 0u);
    let next_i = min(lid.x + 1u, 63u);

    for (var h_i: u32 = 0u; h_i < hyd_iters; h_i = h_i + 1u) {
        let self_hs = wg_flo_hydro_sugar[lid.x];
        let parent_hs = wg_flo_hydro_sugar[parent_local];
        let prev_hs = wg_flo_hydro_sugar[prev_i];
        let next_hs = wg_flo_hydro_sugar[next_i];

        let height_m = max(wg_flo_pos_rad[lid.x].y, 0.0);
        let parent_h = max(wg_flo_pos_rad[parent_local].y, 0.0);
        let dh = max(height_m - parent_h, 0.0);

        // FLO-04: Cohesion-tension xylem gradient + cavitation PLC + thermal heat-shock embolism
        let k_cond = max(1.0 - self_hs.y, 0.02) * (wg_flo_pos_rad[lid.x].w * 12.0 + 0.15);
        let e_transp = wg_flo_thermo_char[lid.x].y * vpd_kpa * 0.012;
        let psi_target = min(parent_hs.x - 0.00981 * dh - e_transp / max(k_cond, 0.05), soil_psi_mpa);
        let heat_shock_psi = select(0.0, -0.85 * (1.0 - epicormic_viable), pyro.x > 330.0);
        let psi_next = clamp(mix(self_hs.x, psi_target + heat_shock_psi, 0.45), -10.0, -0.01);
        let plc_next = flo04_xylem_cavitation_plc(psi_next, p50_mpa, cav_slope);

        // FLO-04 + FLO-09: Munch pressure-flow phloem translocation + mycorrhizal network trade
        let sugar_load = max(wg_flo_thermo_char[lid.x].x, 0.0) * 0.018 * dt_sub;
        let p_osm_self = FLO_DYN_OSMOTIC_RT * max(self_hs.z, 0.01) * (leaf_temp_k / 298.15);
        let p_osm_parent = FLO_DYN_OSMOTIC_RT * max(parent_hs.z, 0.01) * (leaf_temp_k / 298.15);
        let p_munch_self = p_osm_self + psi_next;
        let p_munch_parent = p_osm_parent + parent_hs.x;
        let visc_eff = sap_mu * (1.0 + 0.35 * self_hs.z * self_hs.z);
        let munch_flux = clamp((p_munch_parent - p_munch_self) / max(visc_eff, 0.02), -2.5, 2.5);
        let net_nbr_sugar = 0.5 * (prev_hs.z + next_hs.z) - self_hs.z;
        let myc_trade = flo09_mycorrhizal_carbon_phosphorus_exchange(
            self_hs.z,
            wg_flo_thermo_char[lid.x].z,
            u_flo.rhizosphere_trade.z
        );
        let sugar_next = clamp(
            self_hs.z + sugar_load + (munch_flux * 0.12 + net_nbr_sugar * 0.08 - myc_trade.x * 0.05) * dt_sub,
            0.01,
            3.5
        );
        let turgor_next = max(p_osm_self + psi_next * 0.55, 0.0);

        workgroupBarrier();
        let updated_hs = vec4<f32>(psi_next, plc_next, sugar_next, turgor_next);
        wg_flo_hydro_sugar[lid.x] = updated_hs;
        if (lid.x == 0u) {
            wg_flo_hydro_sugar[64u] = updated_hs;
        }
        workgroupBarrier();
    }

    // Neumaier/Kulisch compensated conservation checksum in halo slot 64 (H4/H5 or Kulisch flag)
    if (ENABLE_KULISCH_DETERMINISM || (ANVIL_HW_PROFILE >= 4u)) {
        if (lid.x == 0u) {
            var acc = vec4<f32>(0.0);
            var comp = vec4<f32>(0.0);
            for (var k_i: u32 = 0u; k_i < 64u; k_i = k_i + 1u) {
                let x = wg_flo_hydro_sugar[k_i];
                let t = acc + x;
                comp = comp + select((x - t) + acc, (acc - t) + x, abs(acc) >= abs(x));
                acc = t;
            }
            wg_flo_hydro_sugar[64u] = (acc + comp) * FLO_DYN_INV_64;
        }
        workgroupBarrier();
    }

    let final_hs = wg_flo_hydro_sugar[lid.x];
    let g_stom_final = max(fvcb.y * (1.0 - 0.85 * final_hs.y) / (1.0 + 0.18 * vpd_kpa), 0.01);
    let sif_gain = select(1.0, 1.0 + 0.12 * chl_factor, ENABLE_SPECTRAL_STOKES_EMF || (ANVIL_HW_PROFILE >= 4u));
    let a_net_final = fvcb.x * (1.0 - 0.72 * final_hs.y) * sif_gain;
    let wilt_deficit = clamp((tlp_mpa - final_hs.w) / max(tlp_mpa, 0.1), 0.0, 1.0);
    let kulisch_mean_sugar = select(final_hs.z, mix(final_hs.z, wg_flo_hydro_sugar[64u].z, 0.02), ENABLE_KULISCH_DETERMINISM || (ANVIL_HW_PROFILE >= 4u));

    if (is_lane_valid) {
        node.cambium_pigments = vec4<f32>(
            node.cambium_pigments.x,
            pigments3.x,
            pigments3.y,
            pigments3.z
        );
        node.xylem_phloem_state = vec4<f32>(
            final_hs.x,
            final_hs.y,
            kulisch_mean_sugar,
            final_hs.w
        );
        node.stomata_rhizo_state = vec4<f32>(
            a_net_final,
            g_stom_final,
            node.stomata_rhizo_state.z,
            node.stomata_rhizo_state.w * (1.0 - 0.25 * (char_depth_cm / max(bark_cm, 0.1)))
        );
        node.vogel_fracture_state.w = wilt_deficit;
        node.pyrolysis_contact_state = vec4<f32>(
            pyro.x,
            char_depth_cm,
            epicormic_viable,
            node.pyrolysis_contact_state.w
        );
        node.topo_meta_u32.z = node.topo_meta_u32.z | (2u << 24u);
        if (epicormic_viable < 0.25) {
            node.topo_meta_u32.w = node.topo_meta_u32.w | 16u;
        }
        flo_states[safe_idx] = node;
    }
}

// ============================================================================
// STAGE 3: 4-Order Vogel Aerodynamic Reconfiguration, Hierarchical Wind Sway,
//          Branch MOR Fracture & Rootplate Windthrow, Turgor Wilt Curl,
//          Foliage Contact Push & PgaMotor3D Commit
// ============================================================================
@compute @workgroup_size(64, 1, 1)
fn cs_flo_dynamics_stage3_wind_fracture_turgor(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>
) {
    let state_len = arrayLength(&flo_states);
    let motor_out_len = arrayLength(&flo_motors_out);
    let out_len = arrayLength(&flo_outputs);
    if (state_len == 0u || motor_out_len == 0u || out_len == 0u) {
        return;
    }

    let req_nodes = select(
        state_len,
        min(u_flo.counts_seed_flags.x, state_len),
        u_flo.counts_seed_flags.x > 0u
    );
    let safe_nodes = max(req_nodes, 1u);
    let is_lane_valid = (gid.x < req_nodes) && (gid.x < out_len);
    let safe_idx = min(gid.x, min(state_len, out_len) - 1u);

    var node = flo_states[safe_idx];
    let atom_len = arrayLength(&flo_m64_atoms);
    var atom = flo_dyn_default_atom();
    if (atom_len > 0u) {
        atom = flo_m64_atoms[safe_idx % atom_len];
    }

    let motor_in_len = arrayLength(&flo_motors_in);
    var motor_cur = flo_motors_out[safe_idx % motor_out_len];
    if (((node.topo_meta_u32.z & (1u << 24u)) == 0u) && (motor_in_len > 0u)) {
        motor_cur = flo_motors_in[safe_idx % motor_in_len];
    }
    let time_s = u_flo.sim_time_dt_wind_u.x;
    let dt_s = clamp(u_flo.sim_time_dt_wind_u.y, 1.0e-4, 0.1);
    let arch_id = flo_dyn_resolve_archetype(gid.x, node.topo_meta_u32.z);
    let branch_order = node.topo_meta_u32.z & 3u;
    let phyllo_idx = (node.topo_meta_u32.z >> 8u) & 0xFFu;

    let dmg_fat = unpack2x16unorm(atom.damage_fatigue_packed);
    let damage01 = clamp(dmg_fat.x, 0.0, 0.99);
    let fatigue01 = clamp(dmg_fat.y, 0.0, 0.99);
    let moist_por = unpack2x16unorm(atom.moisture_porosity_packed);

    let rest_pos = node.rest_pos_stiffness.xyz;
    let base_stiff_gpa = max(node.rest_pos_stiffness.w, 1.5);
    let bark_cm = max(u_flo.collider_pos_bark.w, 0.15);
    let char_frac = clamp(node.pyrolysis_contact_state.y / bark_cm, 0.0, 1.0);
    let eff_stiff_gpa = max(base_stiff_gpa * (1.0 - 0.45 * char_frac) * (0.85 + 0.15 * node.xylem_phloem_state.w), 0.5);

    // FLO-11: Vogel aerodynamic streamlining drag force (U^(2+B) with B in [-1.2, 0.0])
    let wind_xyz = u_flo.wind_vec_gust_vpd.xyz;
    let wind_speed = max(u_flo.sim_time_dt_wind_u.z, length(wind_xyz));
    let wind_dir = safe_normalize3(wind_xyz, vec3<f32>(cos(u_flo.sim_time_dt_wind_u.w), 0.0, sin(u_flo.sim_time_dt_wind_u.w)));
    let wind_perp = safe_normalize3(cross(vec3<f32>(0.0, 1.0, 0.0), wind_dir), vec3<f32>(0.0, 0.0, 1.0));
    let organ_r = max(node.pos_radius.w, 0.002);
    let seg_len = max(node.vel_length.w, 0.15);
    let ref_area_m2 = max(2.0 * organ_r * seg_len * (1.0 + 0.35 * node.attractor_tropism.w), 0.004);
    let vogel_b = clamp(node.vogel_fracture_state.x, -1.2, 0.0);
    let drag_force_n = flo11_cosserat_vogel_streamline_drag(wind_speed, ref_area_m2, vogel_b);

    // FLO-02 + FLO-11: 4-Order Hierarchical Vogel Wind Reconfiguration (ANVIL_HW_PROFILE scaled)
    let base_sway = flo02_hierarchical_wind_sway(
        node.pos_radius.xyz,
        branch_order,
        phyllo_idx,
        vec2<f32>(wind_dir.x, wind_dir.z) * wind_speed,
        time_s,
        eff_stiff_gpa
    );
    let order_cap = flo_dyn_vogel_wind_order_cap();
    let phase0 = f32(phyllo_idx) * VOGEL_GOLDEN_ANGLE_RAD;
    let h_norm = clamp(max(node.pos_radius.y, 0.0) * 0.12, 0.0, 2.0);
    let drag_flex = drag_force_n / max(eff_stiff_gpa * 120.0, 40.0);

    // Order 1 (H0..H5): Primary trunk cantilever bend + arc-length height drop
    var p_wind = base_sway;
    if (order_cap >= 1u) {
        let trunk_bend = drag_flex * (h_norm * h_norm) * (1.0 + 0.14 * sin(time_s * 1.35 + phase0 * 0.25));
        p_wind = p_wind + wind_dir * trunk_bend;
        p_wind.y = p_wind.y - 0.5 * (trunk_bend * trunk_bend) / max(h_norm * 8.0, 0.5);
    }
    // Order 2 (H1..H5): Primary bough modal sway
    if (order_cap >= 2u && branch_order >= 1u) {
        let bough_sway = sin(time_s * 2.8 + phase0 + h_norm * 1.8) * drag_flex * 0.42;
        p_wind = p_wind + wind_dir * bough_sway;
    }
    // Order 3 (H2..H5): Secondary twig vortex-shedding oscillation
    if (order_cap >= 3u && branch_order >= 2u) {
        let twig_osc = sin(time_s * 6.4 + dot(rest_pos, vec3<f32>(1.9, 1.5, 1.1)) + phase0);
        p_wind = p_wind + wind_dir * (twig_osc * drag_flex * 0.28);
    }
    // Order 4 (H3..H5): High-frequency petiole torsional flutter + lamina twist
    if (order_cap >= 4u && branch_order >= 3u) {
        let flutter = cos(time_s * 16.5 + phase0 * 1.7 + h_norm * 9.0);
        let eddy_gain = select(1.0, 1.0 + 0.25 * sin(time_s * 22.0 + rest_pos.x * 4.5), ANVIL_HW_PROFILE >= 4u);
        p_wind = p_wind + wind_perp * (flutter * drag_flex * 0.18 * eddy_gain);
        p_wind.y = p_wind.y + flutter * 0.008 * min(wind_speed, 14.0) * eddy_gain;
    }

    // FLO-13: Hydraulic turgor wilt & involute leaf curl coupled from Stage 2 phloem/xylem state
    let leaf_uv = vec2<f32>(
        fract(f32(phyllo_idx) * 0.381966 + 0.25),
        clamp(f32(branch_order) * 0.333333, 0.05, 1.0)
    );
    let turgor_mpa = max(node.xylem_phloem_state.w, 0.0);
    let tlp_mpa = max(u_flo.hydraulics_turgor.w, 0.6);
    let curl3 = flo13_turgor_wilt_leaf_curl(leaf_uv, turgor_mpa, tlp_mpa);
    let is_foliar = ((node.topo_meta_u32.w & 2u) != 0u) || (arch_id == 12u) || (branch_order >= 2u);
    let wilt_gain = select(0.22, 1.0, is_foliar);
    let p_turgor = p_wind + vec3<f32>(
        (curl3.x - (leaf_uv.x * 2.0 - 1.0)) * 0.08 * wilt_gain,
        curl3.y * 0.28 * wilt_gain,
        0.0
    );

    // FLO-14: Foliage contact bend / passerby trail trample displacement
    let p_contact = flo14_foliage_contact_bend_push(
        p_turgor,
        u_flo.collider_pos_bark.xyz,
        max(u_flo.fracture_contact_fire.y, 0.0)
    );
    let contact_deflect_m = length(p_contact - p_turgor);

    // FLO-12: Branch Modulus of Rupture (MOR) fracture & windthrow rootplate overturning
    let lever_arm = seg_len * (1.0 + 0.35 * f32(3u - min(branch_order, 3u)));
    let bending_moment_nm = drag_force_n * lever_arm + contact_deflect_m * 45.0;
    let eff_mor_mpa = max(
        u_flo.fracture_contact_fire.x * (1.0 - 0.55 * char_frac) * (1.0 - 0.40 * fatigue01) * (1.0 - 0.25 * damage01),
        1.5
    );
    let mor_ratio = flo12_branch_mor_fracture_ratio(bending_moment_nm, organ_r, eff_mor_mpa);
    let windthrow_ratio = bending_moment_nm / max(node.stomata_rhizo_state.w, 1.0);
    let combined_failure = max(mor_ratio, windthrow_ratio);
    let fractured = combined_failure >= 1.0;

    // Cooperative +1-padded shared tile (65 slots) for coherent canopy eddy momentum smoothing
    let disp_local = p_contact - node.pos_radius.xyz;
    wg_flo_attr_wind[lid.x] = vec4<f32>(disp_local, combined_failure);
    if (lid.x == 0u) {
        let halo_idx = min(safe_idx + 64u, safe_nodes - 1u);
        let halo_st = flo_states[min(halo_idx, state_len - 1u)];
        wg_flo_attr_wind[64u] = vec4<f32>(halo_st.vel_length.xyz * dt_s, halo_st.vogel_fracture_state.z);
    }
    workgroupBarrier();

    var smoothed_disp = disp_local;
    if (ANVIL_HW_PROFILE >= 3u) {
        let prev_i = select(0u, lid.x - 1u, lid.x > 0u);
        let next_i = min(lid.x + 1u, 63u);
        let nbr_disp = 0.5 * (wg_flo_attr_wind[prev_i].xyz + wg_flo_attr_wind[next_i].xyz);
        smoothed_disp = mix(disp_local, nbr_disp, 0.22);
    }

    let droop_collapse = select(0.0, clamp((combined_failure - 1.0) * 0.35 + 0.18, 0.0, 1.25), fractured);
    let deformed_local = node.pos_radius.xyz + smoothed_disp + vec3<f32>(0.0, -droop_collapse, 0.0);

    // Symplectic Cl(3,0,1) PgaMotor3D update encoding bend angular velocity + displacement
    let bend_omega = cross(
        vec3<f32>(0.0, 1.0, 0.0),
        safe_normalize3(smoothed_disp + vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0, 1.0, 0.0))
    ) * (2.5 + 0.35 * drag_force_n);
    let vel_next = smoothed_disp / max(dt_s, 1.0e-4);
    let motor_next = flo_dyn_integrate_pga_motor(motor_cur, bend_omega, vel_next * 0.25, dt_s);
    let world_pos = pga_apply_rotor_translation(motor_next.rotor, motor_next.translator.xyz, deformed_local);

    let fiber_rest = safe_normalize3(
        oct_decode_normal(unpack2x16snorm(atom.fiber_axis_oct)),
        vec3<f32>(0.0, 1.0, 0.0)
    );
    let tilt_normal = safe_normalize3(
        flo_dyn_rotate_vector(motor_next.rotor, fiber_rest) + vec3<f32>(-curl3.y * 0.6, 0.0, -smoothed_disp.z * 0.35),
        vec3<f32>(0.0, 1.0, 0.0)
    );

    let status_flags = (node.topo_meta_u32.w & 0xFFFFFFE7u)
        | select(0u, 8u, fractured)
        | select(0u, 16u, node.pyrolysis_contact_state.z < 0.25);
    let tier_assurance = (ANVIL_HW_PROFILE & 0xFFu)
        | ((FIDELITY_TIER & 0xFFu) << 8u)
        | ((ASSURANCE_CLASS & 0xFFu) << 16u)
        | ((EMF_OUTPUT_SINK_MODE & 0xFFu) << 24u);

    if (is_lane_valid) {
        if (safe_idx < motor_out_len) {
            flo_motors_out[safe_idx] = motor_next;
        }

        node.pos_radius = vec4<f32>(deformed_local, organ_r);
        node.vel_length = vec4<f32>(vel_next, seg_len);
        node.vogel_fracture_state = vec4<f32>(vogel_b, drag_force_n, combined_failure, node.vogel_fracture_state.w);
        node.pyrolysis_contact_state.w = contact_deflect_m;
        node.topo_meta_u32.z = node.topo_meta_u32.z | (4u << 24u);
        node.topo_meta_u32.w = status_flags;
        flo_states[safe_idx] = node;

        var out_v: FloDynamicsVertexOut;
        out_v.world_pos_radius = vec4<f32>(world_pos, organ_r);
        out_v.world_normal_curl = vec4<f32>(tilt_normal, curl3.y);
        out_v.hydraulics_photosynth = vec4<f32>(
            node.xylem_phloem_state.x,
            node.xylem_phloem_state.y,
            node.stomata_rhizo_state.x,
            node.stomata_rhizo_state.y
        );
        out_v.phloem_rhizo_metrics = vec4<f32>(
            node.xylem_phloem_state.z,
            node.xylem_phloem_state.w,
            node.stomata_rhizo_state.w,
            moist_por.x
        );
        out_v.vogel_fracture_pyro = vec4<f32>(
            drag_force_n,
            combined_failure,
            node.pyrolysis_contact_state.y,
            node.pyrolysis_contact_state.z
        );
        out_v.telemetry_u32 = vec4<u32>(
            arch_id,
            branch_order,
            status_flags,
            tier_assurance
        );
        flo_outputs[safe_idx] = out_v;
    }
}
