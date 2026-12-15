// Etalon WESL SOTA Triad Kernel (`etalon::triads::bio_cellular`):
// 100% of BIO-01..16 (Molecular & Sub-Cellular Life Sciences) as Three-Stage GPU Kernel Triads
// Standard: STD-ETALON-WESL-SOTA-2026-12-12
// Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.

import etalon::anvil::overrides;
import etalon::std::containers::{M64ConstitutiveAtom, Emf64WaveAtom, BifurcationContext16};
import etalon::std::{math, emf_core};
import etalon::domain::bio;

// 128-byte (8 x vec4) 16-byte-aligned dispatch & biophysical parameters (zero vec3 traps)
struct BioCellularTriadUniforms {
    dispatch_meta: vec4<u32>,
    domain_counts_seed: vec4<u32>,
    time_step_thermo: vec4<f32>,
    molecular_probe_elec: vec4<f32>,
    membrane_cryoem_params: vec4<f32>,
    morphogen_cytoskel_params: vec4<f32>,
    tissue_ecm_vascular_params: vec4<f32>,
    spectral_light_hero: vec4<f32>,
};

// 64-byte (4 x vec4) 16-byte-aligned molecular/cellular ping-pong state atom (zero vec3 traps)
struct BioCellularStateAtom {
    pos_or_coord_scalar: vec4<f32>,
    vel_or_grad_aux: vec4<f32>,
    field_concentrations: vec4<f32>,
    triad_meta_u32: vec4<u32>,
};

@group(0) @binding(0) var<uniform> u_bio: BioCellularTriadUniforms;
@group(0) @binding(1) var<storage, read> bio_m64_in: array<M64ConstitutiveAtom>;
@group(0) @binding(2) var<storage, read> bio_emf_in: array<Emf64WaveAtom>;
@group(0) @binding(3) var<storage, read> bio_bifurcation_in: array<BifurcationContext16>;
@group(0) @binding(4) var<storage, read_write> bio_state_a: array<BioCellularStateAtom>;
@group(0) @binding(5) var<storage, read_write> bio_state_b: array<BioCellularStateAtom>;
@group(0) @binding(6) var<storage, read_write> bio_out_emf: array<Emf64WaveAtom>;

// +1-padded workgroup shared-memory tiles (64 + 1 = 65) eliminating shared bank conflicts
var<workgroup> wg_bio_pos_phi: array<vec4<f32>, 65>;
var<workgroup> wg_bio_vel_grad: array<vec4<f32>, 65>;
var<workgroup> wg_bio_fields: array<vec4<f32>, 65>;
var<workgroup> wg_bio_meta: array<vec4<u32>, 65>;

fn bio_triad_resolve_local_op(atom_epistemic_flags: u32) -> u32 {
    let use_local_idx = (u_bio.dispatch_meta.w & 1u) != 0u;
    let use_per_atom = (u_bio.dispatch_meta.w & 2u) != 0u;
    let atom_op = (atom_epistemic_flags >> 16u) & 0xFFu;
    let raw_op = select(u_bio.dispatch_meta.x, atom_op, use_per_atom);
    let canonical_clamped = clamp(max(raw_op, 6u) - 6u, 0u, 15u);
    return select(canonical_clamped, raw_op & 15u, use_local_idx);
}

fn bio_triad_tier_iterations(requested: u32) -> u32 {
    var base_iters: u32 = 2u;
    if (ANVIL_HW_PROFILE >= 5u) {
        base_iters = 32u;
    } else if (ANVIL_HW_PROFILE == 4u) {
        base_iters = 24u;
    } else if (ANVIL_HW_PROFILE == 3u) {
        base_iters = 16u;
    } else if (ANVIL_HW_PROFILE == 2u) {
        base_iters = 8u;
    } else if (ANVIL_HW_PROFILE == 1u) {
        base_iters = 4u;
    }
    let fidelity_adj = select(base_iters, max(base_iters >> 1u, 1u), FIDELITY_TIER <= 1u);
    let step_cap = max(MAX_VOLUMETRIC_STEPS, 1u);
    let bounded = min(fidelity_adj, step_cap);
    return select(bounded, min(bounded, max(requested, 1u)), requested > 0u);
}

fn bio_triad_stencil_radius() -> u32 {
    if (ANVIL_HW_PROFILE >= 5u) {
        return 4u;
    }
    if (ANVIL_HW_PROFILE == 4u) {
        return 3u;
    }
    if (ANVIL_HW_PROFILE >= 2u) {
        return 2u;
    }
    return 1u;
}

fn bio_triad_prng4(seed_in: vec3<u32>) -> vec4<f32> {
    var v = seed_in * 1664525u + vec3<u32>(1013904223u);
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    v = v ^ (v >> vec3<u32>(16u));
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    let w_extra = (v.x ^ (v.y * 0x9E3779B9u)) + v.z;
    let inv24 = 1.0 / 16777216.0;
    return vec4<f32>(
        f32(v.x & 0x00FFFFFFu) * inv24,
        f32(v.y & 0x00FFFFFFu) * inv24,
        f32(v.z & 0x00FFFFFFu) * inv24,
        f32(w_extra & 0x00FFFFFFu) * inv24
    );
}

fn bio_triad_dp4a_score_i8(lig_packed: u32, pkt_packed: u32) -> f32 {
    let a0 = extractBits(bitcast<i32>(lig_packed), 0u, 8u);
    let a1 = extractBits(bitcast<i32>(lig_packed), 8u, 8u);
    let a2 = extractBits(bitcast<i32>(lig_packed), 16u, 8u);
    let a3 = extractBits(bitcast<i32>(lig_packed), 24u, 8u);
    let b0 = extractBits(bitcast<i32>(pkt_packed), 0u, 8u);
    let b1 = extractBits(bitcast<i32>(pkt_packed), 8u, 8u);
    let b2 = extractBits(bitcast<i32>(pkt_packed), 16u, 8u);
    let b3 = extractBits(bitcast<i32>(pkt_packed), 24u, 8u);
    let i8_dot = f32(a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3) * (1.0 / 16129.0);
    let snorm_dot = dot(unpack4x8snorm(lig_packed), unpack4x8snorm(pkt_packed));
    return select(snorm_dot, i8_dot, USE_DP4A);
}

fn bio_triad_chebyshev_omega(iter_idx: u32, n_iters: u32, omega_prev: f32) -> f32 {
    let rho = cos(ETALON_PI / max(2.0 * f32(n_iters) + 2.0, 4.0));
    let rho2 = rho * rho;
    let w_next = select(
        1.0 / max(1.0 - 0.25 * rho2 * omega_prev, 0.25),
        1.0 / max(1.0 - 0.5 * rho2, 0.25),
        iter_idx == 1u
    );
    return select(w_next, 1.0, iter_idx == 0u);
}

fn bio_triad_sanctuary_blocked(atom_epistemic_flags: u32) -> bool {
    let is_natural_person = ((atom_epistemic_flags & 3u) != 0u) || ((u_bio.dispatch_meta.w & 4u) != 0u);
    let explicit_clinical = (u_bio.dispatch_meta.w & 8u) != 0u;
    return is_natural_person && (SANCTUARY_VIS_ONLY_GATE || (!explicit_clinical));
}

fn bio_triad_synthesize_coord(idx: u32, atom: M64ConstitutiveAtom) -> vec3<f32> {
    let nx = max(u_bio.domain_counts_seed.y, 8u);
    let ny = max(u_bio.domain_counts_seed.z, 8u);
    let ix = idx % nx;
    let iy = (idx / nx) % ny;
    let iz = idx / (nx * ny);
    let fiber = oct_decode_normal(unpack2x16snorm(atom.fiber_axis_oct));
    let grid_p = vec3<f32>(
        (f32(ix) + 0.5) * 1.35,
        (f32(iy) + 0.5) * 1.35,
        (f32(iz) + 0.5) * 1.35
    );
    return grid_p + fiber * 0.18;
}

fn bio_triad_load_bifurcation(idx: u32, bif_len: u32, atom: M64ConstitutiveAtom) -> BifurcationContext16 {
    if (bif_len > 0u) {
        return bio_bifurcation_in[min(idx, bif_len - 1u)];
    }
    var b: BifurcationContext16;
    b.mask_low = atom.epistemic_flags;
    b.mask_high = atom.ontology_qhash_low;
    b.epistemic_primary = (atom.epistemic_flags >> 2u) & 3u;
    b.confidence_alpha = clamp(1.0 - clamp(u_bio.spectral_light_hero.w, 0.0, 1.0), 0.0, 1.0);
    return b;
}

fn bio_triad_load_emf(idx: u32, emf_len: u32) -> Emf64WaveAtom {
    if (emf_len > 0u) {
        return bio_emf_in[min(idx, emf_len - 1u)];
    }
    var w: Emf64WaveAtom;
    w.stokes_i = vec4<f32>(1.05, 1.15, 1.08, 0.92);
    w.stokes_q = vec4<f32>(0.0);
    w.stokes_u = vec4<f32>(0.0);
    w.log_lambda_stokes_v = vec4<f32>(log(520.0), 0.14, f32(EMF_BAND_ALL_BIOPHYSICAL), 0.0);
    return w;
}

// ============================================================================
// STAGE 0: Cooperative Neighborhood Gather & Constitutive Bake
// ============================================================================
@compute @workgroup_size(64, 1, 1)
fn cs_bio_triad_stage0_gather(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>
) {
    let m64_len = arrayLength(&bio_m64_in);
    let state_a_len = arrayLength(&bio_state_a);
    if (m64_len == 0u || state_a_len == 0u) {
        return;
    }

    let req_count = select(min(m64_len, state_a_len), min(u_bio.domain_counts_seed.x, min(m64_len, state_a_len)), u_bio.domain_counts_seed.x > 0u);
    let active_count = max(req_count, 1u);
    let is_valid = gid.x < req_count;
    let safe_idx = min(gid.x, active_count - 1u);

    let atom = bio_m64_in[min(safe_idx, m64_len - 1u)];
    let prev_state = bio_state_a[safe_idx];
    let emf_in_len = arrayLength(&bio_emf_in);
    let wave_in = bio_triad_load_emf(safe_idx, emf_in_len);
    let bif_len = arrayLength(&bio_bifurcation_in);
    let bif = bio_triad_load_bifurcation(safe_idx, bif_len, atom);
    let op_idx = bio_triad_resolve_local_op(atom.epistemic_flags);
    let inc_lux = clamp(dot(max(wave_in.stokes_i, vec4<f32>(0.0)), vec4<f32>(0.25)), 0.05, 8.0);

    let has_host_state = (prev_state.triad_meta_u32.y & 1u) != 0u;
    let synth_pos = bio_triad_synthesize_coord(safe_idx, atom);
    let base_pos = select(synth_pos, prev_state.pos_or_coord_scalar.xyz, has_host_state);
    let base_vdw = clamp(select(1.70, atom.anisotropy_ratio * 1.55, atom.anisotropy_ratio > 0.1), 0.65, 4.5);
    let base_scalar = select(base_vdw, prev_state.pos_or_coord_scalar.w, has_host_state);

    let moist_por = unpack2x16unorm(atom.moisture_porosity_packed);
    let electro = unpack2x16float(atom.electrochem_packed);
    let thermal = unpack2x16float(atom.thermal_packed);
    let dmg_fat = unpack2x16unorm(atom.damage_fatigue_packed);
    let opt_ior = unpack2x16float(atom.optical_ior_packed);
    let temp_ita = unpack2x16float(atom.temp_kelvin_ita_packed);
    let fiber = oct_decode_normal(unpack2x16snorm(atom.fiber_axis_oct));

    let q_charge = clamp(electro.x, -4.0, 4.0);
    let c_ion = clamp(electro.y, 0.0, 2.0);
    let pharm_packed = pack4x8snorm(vec4<f32>(
        clamp(q_charge * 0.25, -1.0, 1.0),
        clamp(moist_por.x * 2.0 - 1.0, -1.0, 1.0),
        clamp(fiber.x, -1.0, 1.0),
        clamp(1.0 - dmg_fat.x * 2.0, -1.0, 1.0)
    ));

    let init_vel = select(fiber * 0.15, prev_state.vel_or_grad_aux.xyz, has_host_state);
    let init_aux = select(q_charge, prev_state.vel_or_grad_aux.w, has_host_state);
    let init_fields = select(
        vec4<f32>(clamp(moist_por.x, 0.02, 0.98), clamp(moist_por.y, 0.02, 0.98), clamp(c_ion, 0.01, 2.0), clamp(temp_ita.y, -1.0, 1.0)),
        prev_state.field_concentrations,
        has_host_state
    );
    let sanct_bit = select(0u, 1u, bio_triad_sanctuary_blocked(atom.epistemic_flags));
    let ep_tag = (bif.epistemic_primary & 3u) | (sanct_bit << 8u);

    wg_bio_pos_phi[lid.x] = vec4<f32>(base_pos, base_scalar);
    wg_bio_vel_grad[lid.x] = vec4<f32>(init_vel, init_aux);
    wg_bio_fields[lid.x] = init_fields;
    wg_bio_meta[lid.x] = vec4<u32>(op_idx, 1u, pharm_packed, ep_tag);
    if (lid.x == 0u) {
        let halo_idx = min(safe_idx + 64u, active_count - 1u);
        let halo_atom = bio_m64_in[min(halo_idx, m64_len - 1u)];
        let halo_state = bio_state_a[halo_idx];
        let halo_has = (halo_state.triad_meta_u32.y & 1u) != 0u;
        let halo_pos = select(bio_triad_synthesize_coord(halo_idx, halo_atom), halo_state.pos_or_coord_scalar.xyz, halo_has);
        let halo_vdw = clamp(select(1.70, halo_atom.anisotropy_ratio * 1.55, halo_atom.anisotropy_ratio > 0.1), 0.65, 4.5);
        let halo_scalar = select(halo_vdw, halo_state.pos_or_coord_scalar.w, halo_has);
        let halo_electro = unpack2x16float(halo_atom.electrochem_packed);
        let halo_moist = unpack2x16unorm(halo_atom.moisture_porosity_packed);
        let halo_dmg = unpack2x16unorm(halo_atom.damage_fatigue_packed);
        let halo_fiber = oct_decode_normal(unpack2x16snorm(halo_atom.fiber_axis_oct));
        let halo_pharm = pack4x8snorm(vec4<f32>(
            clamp(halo_electro.x * 0.25, -1.0, 1.0),
            clamp(halo_moist.x * 2.0 - 1.0, -1.0, 1.0),
            clamp(halo_fiber.x, -1.0, 1.0),
            clamp(1.0 - halo_dmg.x * 2.0, -1.0, 1.0)
        ));
        wg_bio_pos_phi[64u] = vec4<f32>(halo_pos, halo_scalar);
        wg_bio_vel_grad[64u] = vec4<f32>(halo_fiber * 0.15, clamp(halo_electro.x, -4.0, 4.0));
        wg_bio_fields[64u] = init_fields;
        wg_bio_meta[64u] = vec4<u32>(op_idx, 1u, halo_pharm, ep_tag);
    }
    workgroupBarrier();

    // Cooperative 1D chain + 2D 8x8 neighbor indices inside +1-padded tile
    let prev_i = select(0u, lid.x - 1u, lid.x > 0u);
    let next_i = select(64u, lid.x + 1u, lid.x < 63u);
    let tx = lid.x & 7u;
    let ty = lid.x >> 3u;
    let l2d = ty * 8u + select(0u, tx - 1u, tx > 0u);
    let r2d = ty * 8u + min(tx + 1u, 7u);
    let d2d = select(0u, ty - 1u, ty > 0u) * 8u + tx;
    let u2d = min(ty + 1u, 7u) * 8u + tx;

    let nbr_l_pos = wg_bio_pos_phi[prev_i];
    let nbr_r_pos = wg_bio_pos_phi[next_i];
    let nbr_l_vel = wg_bio_vel_grad[prev_i];
    let nbr_r_vel = wg_bio_vel_grad[next_i];
    let nbr_l_fld = wg_bio_fields[prev_i];
    let nbr_r_fld = wg_bio_fields[next_i];
    let nbr_u_pos = wg_bio_pos_phi[u2d];
    let nbr_d_pos = wg_bio_pos_phi[d2d];
    let nbr_u_fld = wg_bio_fields[u2d];
    let nbr_d_fld = wg_bio_fields[d2d];
    let nbr_l2d_fld = wg_bio_fields[l2d];
    let nbr_r2d_fld = wg_bio_fields[r2d];

    var out_pos_phi = vec4<f32>(base_pos, base_scalar);
    var out_vel_grad = vec4<f32>(init_vel, init_aux);
    var out_fields = init_fields;
    let probe_ang = max(u_bio.molecular_probe_elec.x, 0.35);
    let kappa_debye = max(u_bio.time_step_thermo.w, 0.01);
    let dt_s = max(u_bio.time_step_thermo.x, 1.0e-4);

    switch (op_idx) {
        case 0u: {
            // BIO-01: Connolly SES SDFB Neighborhood Bake
            let probe_pos = base_pos + fiber * (base_vdw + probe_ang * 0.45);
            let d_self = length(probe_pos - base_pos) - base_vdw;
            let d_l = length(probe_pos - nbr_l_pos.xyz) - max(nbr_l_pos.w, 0.65);
            let d_r = length(probe_pos - nbr_r_pos.xyz) - max(nbr_r_pos.w, 0.65);
            let sdf_lr = bio01_ses_connolly_smooth_min(d_l, d_r, probe_ang);
            let ses_sdf = bio01_ses_connolly_smooth_min(d_self, sdf_lr, probe_ang);
            let grad_ses = safe_normalize3(
                (probe_pos - base_pos) + 0.35 * ((probe_pos - nbr_l_pos.xyz) + (probe_pos - nbr_r_pos.xyz)),
                fiber
            );
            out_pos_phi = vec4<f32>(base_pos, ses_sdf);
            out_vel_grad = vec4<f32>(grad_ses, base_vdw);
            out_fields = vec4<f32>(ses_sdf, d_l - d_r, moist_por.x, abs(ses_sdf));
        }
        case 1u: {
            // BIO-02: Poisson-Boltzmann Electrostatics & Connolly Dielectric Interface
            let obs_p = base_pos + vec3<f32>(0.0, 0.0, 1.85);
            let pb = bio02_connolly_pb_potential(
                obs_p,
                vec4<f32>(nbr_l_pos.xyz, base_vdw),
                vec4<f32>(nbr_r_pos.xyz, base_vdw),
                nbr_l_vel.w,
                nbr_r_vel.w,
                kappa_debye
            );
            let eps_in = max(u_bio.molecular_probe_elec.y, 1.0);
            let eps_out = max(u_bio.molecular_probe_elec.z, 2.0);
            let diel_eps = mix(eps_in, eps_out, smoothstep(-0.35, 0.35, pb.x));
            out_pos_phi = vec4<f32>(base_pos, pb.y);
            out_vel_grad = vec4<f32>(safe_normalize3(obs_p - base_pos, vec3<f32>(0.0, 0.0, 1.0)), q_charge);
            out_fields = vec4<f32>(pb.y, diel_eps, pb.x, 0.0);
        }
        case 2u: {
            // BIO-03: Secondary Structure Ribbon Cluster-DAG & Bishop-Frenet Bake (non-Sanctuary upper bits)
            let ss_class = (atom.epistemic_flags >> 4u) & 3u;
            let phase01 = fract(f32(lid.x) * 0.125 + max(temp_ita.y * 0.01, 0.0));
            let rad2 = bio03_ribbon_frenet_helix_radius(ss_class, phase01);
            let tan_vec = safe_normalize3(nbr_r_pos.xyz - nbr_l_pos.xyz, vec3<f32>(1.0, 0.0, 0.0));
            let norm_raw = cross(tan_vec, select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(tan_vec.y) > 0.9));
            let f_norm = safe_normalize3(norm_raw, vec3<f32>(0.0, 1.0, 0.0));
            out_pos_phi = vec4<f32>(base_pos, rad2.x);
            out_vel_grad = vec4<f32>(f_norm, rad2.y);
            out_fields = vec4<f32>(rad2.x, rad2.y, phase01, f32(ss_class));
        }
        case 3u: {
            // BIO-04: IDR Conformational Ensemble & Langevin Starting Coordinates
            let conf_b = base_pos + fiber * 0.42 + vec3<f32>(0.12 * sin(f32(lid.x)), 0.12 * cos(f32(lid.x)), 0.0);
            let de_kt = clamp(thermal.x * 0.05 - 0.5, -6.0, 6.0);
            let blended = bio04_idr_conformational_rmsd_blend(base_pos, conf_b, de_kt);
            let rmsd0 = length(blended - base_pos);
            out_pos_phi = vec4<f32>(blended, rmsd0);
            out_vel_grad = vec4<f32>(init_vel, de_kt);
            out_fields = vec4<f32>(rmsd0, conf_b.x - base_pos.x, conf_b.y - base_pos.y, conf_b.z - base_pos.z);
        }
        case 4u: {
            // BIO-05: P64 Ligand Pocket DP4A Pharmacophore & LJ-Coulomb Gather
            let r_sep = max(length(base_pos - nbr_r_pos.xyz), 0.75);
            let lj_coul = bio05_ligand_pocket_lj_coulomb_kcal(r_sep, 2.2, 0.28, q_charge * nbr_r_vel.w);
            let dp4_score = bio_triad_dp4a_score_i8(pharm_packed, wg_bio_meta[next_i].z);
            out_pos_phi = vec4<f32>(base_pos, lj_coul);
            out_vel_grad = vec4<f32>(safe_normalize3(nbr_r_pos.xyz - base_pos, fiber), dp4_score);
            out_fields = vec4<f32>(lj_coul, dp4_score, r_sep, 0.0);
        }
        case 5u: {
            // BIO-06: Jablonski S0/S1/T1 & FRET Donor-Acceptor Separation Gather
            let r_da_nm = max(length(base_pos - nbr_r_pos.xyz) * 0.85, 0.5);
            let r0_nm = max(u_bio.molecular_probe_elec.w, 1.0);
            let ratio = r_da_nm / r0_nm;
            let r2 = ratio * ratio;
            let fret_eff = 1.0 / (1.0 + r2 * r2 * r2);
            let qy = clamp(1.0 - dmg_fat.y * 0.6, 0.15, 0.96);
            let s1_init = clamp(0.08 * inc_lux * qy, 0.01, 0.85);
            out_pos_phi = vec4<f32>(base_pos, r_da_nm);
            out_vel_grad = vec4<f32>(fiber, fret_eff);
            out_fields = vec4<f32>(s1_init, fret_eff, 0.04, qy);
        }
        case 6u: {
            // BIO-07: Lipid Bilayer Helfrich Curvature & GHK Ion Channel Initialization
            let z_c = base_pos.z;
            let lap_z = (nbr_l2d_fld.x + nbr_r2d_fld.x + nbr_u_fld.x + nbr_d_fld.x - 4.0 * z_c) * 0.15;
            let curv_x = (nbr_l_pos.z - 2.0 * z_c + nbr_r_pos.z);
            let curv_y = (nbr_u_pos.z - 2.0 * z_c + nbr_d_pos.z);
            let mean_h = 0.5 * (curv_x + curv_y);
            let gauss_k = curv_x * curv_y;
            let e_helf = bio07_helfrich_membrane_bending_energy(
                mean_h,
                u_bio.membrane_cryoem_params.y,
                gauss_k,
                max(u_bio.membrane_cryoem_params.x, 4.0)
            );
            let vm_mv = clamp(-68.0 + q_charge * 18.0 + lap_z * 5.0, -90.0, 45.0);
            out_pos_phi = vec4<f32>(base_pos, e_helf);
            out_vel_grad = vec4<f32>(curv_x, curv_y, mean_h, gauss_k);
            out_fields = vec4<f32>(vm_mv, 0.053, 0.596, 0.318);
        }
        case 7u: {
            // BIO-08: Cryo-EM Tomogram Density & CTF Phase-Flip Initialization
            let rho_c = max(atom.density_kg_m3 * 0.001, 0.1) * (0.5 + 0.5 * moist_por.x);
            let grad_rho = vec3<f32>(
                nbr_r2d_fld.x - nbr_l2d_fld.x,
                nbr_u_fld.x - nbr_d_fld.x,
                nbr_r_pos.w - nbr_l_pos.w
            ) * 0.5;
            let s_freq = clamp(0.08 + length(grad_rho) * 0.35, 0.02, 0.45);
            let ctf = bio08_cryoem_ctf_contrast(
                s_freq,
                max(u_bio.membrane_cryoem_params.z, 2000.0),
                max(u_bio.membrane_cryoem_params.w, 0.015)
            );
            out_pos_phi = vec4<f32>(base_pos, rho_c);
            out_vel_grad = vec4<f32>(grad_rho, ctf);
            out_fields = vec4<f32>(rho_c, ctf, s_freq, length(grad_rho));
        }
        case 8u: {
            // BIO-09: Turing Gray-Scott & ATP Reaction-Diffusion Stencil Init
            let u0 = clamp(0.55 + 0.35 * cos(f32(tx) * 0.9 + f32(ty) * 0.7) * moist_por.x, 0.05, 1.0);
            let v0 = clamp(0.22 + 0.25 * sin(f32(tx) * 1.1 - f32(ty) * 0.8) * moist_por.y, 0.02, 0.95);
            let lap_u = (nbr_l2d_fld.x + nbr_r2d_fld.x + nbr_u_fld.x + nbr_d_fld.x - 4.0 * init_fields.x);
            let lap_v = (nbr_l2d_fld.y + nbr_r2d_fld.y + nbr_u_fld.y + nbr_d_fld.y - 4.0 * init_fields.y);
            out_pos_phi = vec4<f32>(base_pos, u0 - v0);
            out_vel_grad = vec4<f32>(lap_u, lap_v, 0.0, 0.0);
            out_fields = vec4<f32>(u0, v0, u0 * v0 * v0, 0.0);
        }
        case 9u: {
            // BIO-10: Cytoskeleton Actin/Microtubule Filament & Treadmilling Gather
            let bond_len = max(length(nbr_r_pos.xyz - base_pos), 0.25);
            let len_next = bio10_actin_treadmilling_length(
                bond_len,
                max(u_bio.morphogen_cytoskel_params.z, 0.1),
                0.12,
                11.6,
                dt_s
            );
            let tang = safe_normalize3(nbr_r_pos.xyz - base_pos, fiber);
            let prev_tang = safe_normalize3(base_pos - nbr_l_pos.xyz, tang);
            let bend_vec = tang - prev_tang;
            out_pos_phi = vec4<f32>(base_pos, len_next);
            out_vel_grad = vec4<f32>(tang, length(bend_vec));
            out_fields = vec4<f32>(len_next, bond_len, max(atom.shear_modulus_pa * 1.0e-5, 0.5), 0.0);
        }
        case 10u: {
            // BIO-11: Mitotic Spindle & Cytokinesis Furrow XPBD Gather
            let z_norm = clamp((f32(lid.x) * (1.0 / 31.5)) - 1.0, -1.0, 1.0);
            let contract01 = clamp(u_bio.morphogen_cytoskel_params.w, 0.05, 0.96);
            let r_furrow = bio11_mitotic_cytokinesis_furrow_r(6.5, z_norm, contract01);
            let pole_dist = length(base_pos - nbr_l_pos.xyz);
            out_pos_phi = vec4<f32>(base_pos, r_furrow);
            out_vel_grad = vec4<f32>(safe_normalize3(nbr_r_pos.xyz - nbr_l_pos.xyz, vec3<f32>(0.0, 0.0, 1.0)), pole_dist);
            out_fields = vec4<f32>(r_furrow, contract01, z_norm, 6.5);
        }
        case 11u: {
            // BIO-12: YAP/TAZ Mechanotransduction & ECM Stiffness Gather
            let ecm_kpa = max(u_bio.tissue_ecm_vascular_params.x, 0.2);
            let area_um2 = clamp(420.0 + moist_por.y * 1600.0, 150.0, 3200.0);
            let yap_ratio = bio12_yaptaz_mechanotransduction_ratio(ecm_kpa, area_um2);
            let traction = clamp(ecm_kpa * 0.08 * (1.0 - dmg_fat.x), 0.05, 12.0);
            out_pos_phi = vec4<f32>(base_pos, yap_ratio);
            out_vel_grad = vec4<f32>(fiber * traction, traction);
            out_fields = vec4<f32>(yap_ratio, traction, ecm_kpa, area_um2);
        }
        case 12u: {
            // BIO-13: Sprouting Angiogenesis VEGF & Poiseuille Perfusion Gather
            let vegf_grad = (nbr_r_pos.xyz - nbr_l_pos.xyz) + vec3<f32>(0.15, 0.25, 0.05);
            let lumen_r = clamp(3.5 + moist_por.y * 6.0, 1.2, 24.0);
            let flow4 = bio13_angiogenesis_vegf_poiseuille_flow(
                vegf_grad,
                lumen_r,
                max(u_bio.tissue_ecm_vascular_params.y, 10.0),
                120.0
            );
            let dll4_init = clamp(0.35 + 0.55 * fract(f32(lid.x) * 0.61803399), 0.05, 0.95);
            out_pos_phi = vec4<f32>(base_pos, flow4.w);
            out_vel_grad = vec4<f32>(flow4.xyz, lumen_r);
            out_fields = vec4<f32>(dll4_init, flow4.w, lumen_r, u_bio.tissue_ecm_vascular_params.y);
        }
        case 13u: {
            // BIO-14: Multispecies Biofilm EPS & AHL Quorum Gather
            let cell_dens = clamp(0.25 + 0.70 * moist_por.x, 0.05, 1.0);
            let ahl0 = clamp(0.20 + 0.65 * (1.0 - dmg_fat.y), 0.02, 1.5);
            let q_sw = bio14_biofilm_quorum_ahl_switch(
                cell_dens,
                ahl0,
                max(u_bio.tissue_ecm_vascular_params.z, 0.05)
            );
            out_pos_phi = vec4<f32>(base_pos, q_sw);
            out_vel_grad = vec4<f32>(fiber, moist_por.y);
            out_fields = vec4<f32>(ahl0, cell_dens, q_sw, moist_por.y);
        }
        case 14u: {
            // BIO-15: Spatial Transcriptomics RNA Velocity Gather
            let unspliced = clamp(1.2 + moist_por.x * 2.8, 0.05, 6.0);
            let spliced = clamp(0.8 + moist_por.y * 2.4, 0.05, 6.0);
            let ds_dt = bio15_rna_velocity_splice_step(unspliced, spliced, 0.62, 0.44);
            out_pos_phi = vec4<f32>(base_pos, ds_dt);
            out_vel_grad = vec4<f32>(fiber * ds_dt, 0.62);
            out_fields = vec4<f32>(unspliced, spliced, ds_dt, 0.44);
        }
        case 15u, default: {
            // BIO-16: Chromatin Hi-C TAD Polymer Gather
            let sep_kb = max(abs(f32(lid.x) - 31.5) * 24.0 + 12.0, 2.0);
            let ctcf_ins = clamp(u_bio.tissue_ecm_vascular_params.w, 0.0, 1.0);
            let p_hic = bio16_chromatin_hic_contact_prob(sep_kb, ctcf_ins);
            out_pos_phi = vec4<f32>(base_pos, p_hic);
            out_vel_grad = vec4<f32>(safe_normalize3(nbr_r_pos.xyz - nbr_l_pos.xyz, fiber), ctcf_ins);
            out_fields = vec4<f32>(p_hic, sep_kb, ctcf_ins, opt_ior.x);
        }
    }

    if (is_valid) {
        var st: BioCellularStateAtom;
        st.pos_or_coord_scalar = out_pos_phi;
        st.vel_or_grad_aux = out_vel_grad;
        st.field_concentrations = out_fields;
        st.triad_meta_u32 = vec4<u32>(op_idx, 1u, pharm_packed, ep_tag);
        bio_state_a[safe_idx] = st;
    }
}

// ============================================================================
// STAGE 1: Cooperative +1-Padded Solver / Multigrid / MD / PDE Relaxation
// Scaled explicitly across ANVIL_HW_PROFILE H5..H0
// ============================================================================
@compute @workgroup_size(64, 1, 1)
fn cs_bio_triad_stage1_solve(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>
) {
    let state_a_len = arrayLength(&bio_state_a);
    let state_b_len = arrayLength(&bio_state_b);
    let m64_len = arrayLength(&bio_m64_in);
    if (state_a_len == 0u || state_b_len == 0u || m64_len == 0u) {
        return;
    }

    let req_count = select(
        min(state_a_len, state_b_len),
        min(u_bio.domain_counts_seed.x, min(state_a_len, state_b_len)),
        u_bio.domain_counts_seed.x > 0u
    );
    let active_count = max(req_count, 1u);
    let is_valid = gid.x < req_count;
    let safe_idx = min(gid.x, active_count - 1u);

    let init_state = bio_state_a[min(safe_idx, state_a_len - 1u)];
    let atom = bio_m64_in[min(safe_idx, m64_len - 1u)];

    wg_bio_pos_phi[lid.x] = init_state.pos_or_coord_scalar;
    wg_bio_vel_grad[lid.x] = init_state.vel_or_grad_aux;
    wg_bio_fields[lid.x] = init_state.field_concentrations;
    wg_bio_meta[lid.x] = init_state.triad_meta_u32;
    if (lid.x == 0u) {
        let halo_idx = min(safe_idx + 64u, active_count - 1u);
        let halo_st = bio_state_a[min(halo_idx, state_a_len - 1u)];
        wg_bio_pos_phi[64u] = halo_st.pos_or_coord_scalar;
        wg_bio_vel_grad[64u] = halo_st.vel_or_grad_aux;
        wg_bio_fields[64u] = halo_st.field_concentrations;
        wg_bio_meta[64u] = halo_st.triad_meta_u32;
    }
    workgroupBarrier();

    let n_iters = bio_triad_tier_iterations(u_bio.dispatch_meta.y);
    let stencil_r = bio_triad_stencil_radius();
    let op_idx = select(
        bio_triad_resolve_local_op(atom.epistemic_flags),
        init_state.triad_meta_u32.x & 15u,
        (init_state.triad_meta_u32.y & 1u) != 0u
    );
    let pharm_packed = init_state.triad_meta_u32.z;
    let ep_tag = init_state.triad_meta_u32.w;

    let prev_i = select(0u, lid.x - 1u, lid.x > 0u);
    let next_i = select(64u, lid.x + 1u, lid.x < 63u);
    let prev2_i = select(0u, lid.x - 2u, lid.x >= 2u);
    let next2_i = min(lid.x + 2u, 64u);
    let tx = lid.x & 7u;
    let ty = lid.x >> 3u;
    let l2d = ty * 8u + select(0u, tx - 1u, tx > 0u);
    let r2d = ty * 8u + min(tx + 1u, 7u);
    let d2d = select(0u, ty - 1u, ty > 0u) * 8u + tx;
    let u2d = min(ty + 1u, 7u) * 8u + tx;

    let dt_sub = max(u_bio.time_step_thermo.x, 1.0e-4) / f32(max(n_iters, 1u));
    let temp_k = max(u_bio.time_step_thermo.z, 100.0);
    let kb_t_scale = clamp(temp_k / 310.15, 0.25, 2.5);
    let kappa_debye = max(u_bio.time_step_thermo.w, 0.01);
    let probe_ang = max(u_bio.molecular_probe_elec.x, 0.35);

    var omega_cheb: f32 = 1.0;

    for (var iter_idx: u32 = 0u; iter_idx < n_iters; iter_idx = iter_idx + 1u) {
        let cur_pos = wg_bio_pos_phi[lid.x];
        let cur_vel = wg_bio_vel_grad[lid.x];
        let cur_fld = wg_bio_fields[lid.x];
        let cur_meta = wg_bio_meta[lid.x];

        let l1_pos = wg_bio_pos_phi[prev_i];
        let r1_pos = wg_bio_pos_phi[next_i];
        let l2_pos = wg_bio_pos_phi[prev2_i];
        let r2_pos = wg_bio_pos_phi[next2_i];
        let l1_vel = wg_bio_vel_grad[prev_i];
        let r1_vel = wg_bio_vel_grad[next_i];
        let l1_fld = wg_bio_fields[prev_i];
        let r1_fld = wg_bio_fields[next_i];

        let l2d_pos = wg_bio_pos_phi[l2d];
        let r2d_pos = wg_bio_pos_phi[r2d];
        let u2d_pos = wg_bio_pos_phi[u2d];
        let d2d_pos = wg_bio_pos_phi[d2d];
        let l2d_fld = wg_bio_fields[l2d];
        let r2d_fld = wg_bio_fields[r2d];
        let u2d_fld = wg_bio_fields[u2d];
        let d2d_fld = wg_bio_fields[d2d];
        let r1_meta = wg_bio_meta[next_i];
        let l1_meta = wg_bio_meta[prev_i];

        omega_cheb = bio_triad_chebyshev_omega(iter_idx, n_iters, omega_cheb);

        var next_pos = cur_pos;
        var next_vel = cur_vel;
        var next_fld = cur_fld;

        switch (op_idx) {
            case 0u: {
                // BIO-01: Multi-pass Connolly SES SDFB Eikonal Reinitialization & Cavity Smoothing
                let d_nbr_1 = bio01_ses_connolly_smooth_min(l1_pos.w, r1_pos.w, probe_ang);
                let d_nbr_2 = bio01_ses_connolly_smooth_min(l2_pos.w, r2_pos.w, probe_ang);
                let d_target = select(d_nbr_1, bio01_ses_connolly_smooth_min(d_nbr_1, d_nbr_2, probe_ang * 0.75), stencil_r >= 2u);
                let grad_est = 0.5 * (r1_pos.w - l1_pos.w);
                let eikonal_corr = 0.12 * (1.0 - abs(grad_est)) * sign(cur_pos.w);
                let phi_new = mix(cur_pos.w, min(cur_pos.w, d_target) + eikonal_corr, 0.35);
                next_pos = vec4<f32>(cur_pos.xyz, phi_new);
                next_vel = vec4<f32>(safe_normalize3(cur_vel.xyz + 0.15 * (l1_vel.xyz + r1_vel.xyz), cur_vel.xyz), cur_vel.w);
                next_fld = vec4<f32>(phi_new, grad_est, cur_fld.z, abs(phi_new - cur_pos.w));
            }
            case 1u: {
                // BIO-02: Chebyshev-Accelerated Multigrid Nonlinear Poisson-Boltzmann Solver
                let eps_self = max(cur_fld.y, 1.0);
                let eps_l = 0.5 * (eps_self + max(l2d_fld.y, 1.0));
                let eps_r = 0.5 * (eps_self + max(r2d_fld.y, 1.0));
                let eps_u = 0.5 * (eps_self + max(u2d_fld.y, 1.0));
                let eps_d = 0.5 * (eps_self + max(d2d_fld.y, 1.0));
                let sum_eps = max(eps_l + eps_r + eps_u + eps_d, 4.0);
                let nbr_wsum = eps_l * l2d_pos.w + eps_r * r2d_pos.w + eps_u * u2d_pos.w + eps_d * d2d_pos.w;
                let psi_c = clamp(cur_pos.w, -6.0, 6.0);
                let kappa2 = kappa_debye * kappa_debye * smoothstep(-0.35, 0.35, cur_fld.z);
                let nonlinear_rhs = 4.0 * ETALON_PI * cur_vel.w - kappa2 * sinh(psi_c);
                let gs_upd = (nbr_wsum + nonlinear_rhs) / max(sum_eps + kappa2, 4.0);
                let psi_next = clamp(mix(cur_pos.w, gs_upd, omega_cheb), -12.0, 12.0);
                next_pos = vec4<f32>(cur_pos.xyz, psi_next);
                next_fld = vec4<f32>(psi_next, eps_self, cur_fld.z, abs(psi_next - cur_pos.w));
            }
            case 2u: {
                // BIO-03: Bishop Parallel-Transport Frame Relaxation for Ribbon Secondary CDAG
                let tan_v = safe_normalize3(r1_pos.xyz - l1_pos.xyz, vec3<f32>(1.0, 0.0, 0.0));
                let avg_n = cur_vel.xyz + 0.45 * (l1_vel.xyz + r1_vel.xyz);
                let proj_n = avg_n - tan_v * dot(avg_n, tan_v);
                let smooth_n = safe_normalize3(proj_n, cur_vel.xyz);
                let twist_err = length(smooth_n - cur_vel.xyz);
                next_vel = vec4<f32>(smooth_n, cur_vel.w);
                next_fld = vec4<f32>(cur_fld.x, cur_fld.y, cur_fld.z, twist_err);
            }
            case 3u: {
                // BIO-04: BAOAB Langevin / Verlet MD Integration & Conformational RMSD Morph
                let rnd = bio_triad_prng4(vec3<u32>(gid.x, u_bio.domain_counts_seed.w, iter_idx));
                let gauss_proxy = (rnd.xyz + vec3<f32>(rnd.w) - vec3<f32>(1.0)) * 0.65;
                let spring_f = (l1_pos.xyz + r1_pos.xyz - 2.0 * cur_pos.xyz) * 4.2;
                let target_b = cur_pos.xyz + vec3<f32>(cur_fld.y, cur_fld.z, cur_fld.w);
                let boltz_f = (bio04_idr_conformational_rmsd_blend(cur_pos.xyz, target_b, cur_vel.w) - cur_pos.xyz) * 2.5;
                let gamma_damp = exp(-3.5 * dt_sub);
                let vel_half = cur_vel.xyz + (spring_f + boltz_f) * (0.5 * dt_sub);
                let pos_half = cur_pos.xyz + vel_half * (0.5 * dt_sub);
                let vel_thermo = vel_half * gamma_damp + gauss_proxy * sqrt(max(1.0 - gamma_damp * gamma_damp, 0.0) * kb_t_scale) * 0.25;
                let pos_new = pos_half + vel_thermo * (0.5 * dt_sub);
                let vel_new = vel_thermo + (spring_f + boltz_f) * (0.5 * dt_sub);
                let disp_rmsd = length(pos_new - cur_pos.xyz);
                next_pos = vec4<f32>(pos_new, cur_pos.w + disp_rmsd);
                next_vel = vec4<f32>(vel_new, cur_vel.w);
                next_fld = vec4<f32>(cur_pos.w + disp_rmsd, cur_fld.y * 0.96, cur_fld.z * 0.96, cur_fld.w * 0.96);
            }
            case 4u: {
                // BIO-05: DP4A Ligand-Pocket Pharmacophore + LJ-Coulomb Docking Pose Relaxation
                let d_vec_r = r1_pos.xyz - cur_pos.xyz;
                let d_vec_l = l1_pos.xyz - cur_pos.xyz;
                let r_r = max(length(d_vec_r), 0.75);
                let r_l = max(length(d_vec_l), 0.75);
                let e_r = bio05_ligand_pocket_lj_coulomb_kcal(r_r, 2.2, 0.28, cur_vel.w);
                let e_l = bio05_ligand_pocket_lj_coulomb_kcal(r_l, 2.2, 0.28, cur_vel.w);
                let dp_r = bio_triad_dp4a_score_i8(pharm_packed, r1_meta.z);
                let dp_l = bio_triad_dp4a_score_i8(pharm_packed, l1_meta.z);
                let total_score = 0.5 * (e_r + e_l) - 2.4 * (dp_r + dp_l);
                let pose_grad = safe_normalize3(d_vec_r * (e_r - 0.5) + d_vec_l * (e_l - 0.5), cur_vel.xyz);
                let step_p = clamp(total_score * 0.005, -0.08, 0.08);
                let next_p = cur_pos.xyz - pose_grad * step_p;
                next_pos = vec4<f32>(next_p, total_score);
                next_vel = vec4<f32>(pose_grad, 0.5 * (dp_r + dp_l));
                next_fld = vec4<f32>(total_score, 0.5 * (dp_r + dp_l), 0.5 * (r_r + r_l), abs(total_score - cur_pos.w));
            }
            case 5u: {
                // BIO-06: Jablonski S0/S1/T1 Rate Kinetics & Cooperative FRET Transfer
                let r_da_nm = max(length(r1_pos.xyz - cur_pos.xyz) * 0.85, 0.5);
                let r0_nm = max(u_bio.molecular_probe_elec.w, 1.0);
                let ratio = r_da_nm / r0_nm;
                let r2 = ratio * ratio;
                let k_fret = 1.0 / max(r2 * r2 * r2, 0.02);
                let s1_pop = clamp(cur_fld.x, 0.0, 1.0);
                let t1_pop = clamp(cur_fld.z, 0.0, 1.0);
                let s0_pop = max(1.0 - s1_pop - t1_pop, 0.0);
                let k_ex = 0.45 * max(u_bio.spectral_light_hero.z, 0.1);
                let k_isc = 0.08;
                let ds1 = k_ex * s0_pop - (1.0 + k_fret + k_isc) * s1_pop;
                let dt1 = k_isc * s1_pop - 0.12 * t1_pop;
                let s1_new = clamp(s1_pop + ds1 * dt_sub * 10.0, 0.0, 1.0);
                let t1_new = clamp(t1_pop + dt1 * dt_sub * 10.0, 0.0, 1.0);
                let fret_eff = k_fret / (1.0 + k_fret);
                next_pos = vec4<f32>(cur_pos.xyz, r_da_nm);
                next_vel = vec4<f32>(cur_vel.xyz, fret_eff);
                next_fld = vec4<f32>(s1_new, fret_eff, t1_new, abs(s1_new - s1_pop));
            }
            case 6u: {
                // BIO-07: Coupled Lipid Bilayer Helfrich Flow & Hodgkin-Huxley Ion-Channel Conductance
                let z_c = cur_pos.z;
                let h_nbr = 0.25 * (l2d_pos.z + r2d_pos.z + u2d_pos.z + d2d_pos.z - 4.0 * z_c);
                let kappa_m = max(u_bio.membrane_cryoem_params.x, 4.0);
                let z_new = z_c - dt_sub * kappa_m * 0.02 * (cur_vel.z - h_nbr);
                let vm = clamp(cur_fld.x, -95.0, 55.0);
                let m_gate = clamp(cur_fld.y, 0.001, 0.999);
                let h_gate = clamp(cur_fld.z, 0.001, 0.999);
                let n_gate = clamp(cur_fld.w, 0.001, 0.999);
                let vm_inf_m = 1.0 / (1.0 + exp(-(vm + 40.0) * 0.12));
                let vm_inf_h = 1.0 / (1.0 + exp((vm + 62.0) * 0.14));
                let vm_inf_n = 1.0 / (1.0 + exp(-(vm + 53.0) * 0.08));
                let m_new = mix(m_gate, vm_inf_m, clamp(dt_sub * 18.0, 0.0, 0.8));
                let h_new = mix(h_gate, vm_inf_h, clamp(dt_sub * 3.5, 0.0, 0.8));
                let n_new = mix(n_gate, vm_inf_n, clamp(dt_sub * 4.5, 0.0, 0.8));
                let i_na = 120.0 * (m_new * m_new * m_new) * h_new * (vm - 50.0);
                let i_k = 36.0 * (n_new * n_new * n_new * n_new) * (vm + 77.0);
                let i_leak = 0.3 * (vm + 54.4);
                let lap_vm = (l2d_fld.x + r2d_fld.x + u2d_fld.x + d2d_fld.x - 4.0 * vm);
                let vm_new = clamp(vm + dt_sub * (15.0 * lap_vm - 0.18 * (i_na + i_k + i_leak)), -95.0, 55.0);
                let e_helf = bio07_helfrich_membrane_bending_energy(h_nbr, u_bio.membrane_cryoem_params.y, cur_vel.w, kappa_m);
                next_pos = vec4<f32>(cur_pos.xy, z_new, e_helf);
                next_vel = vec4<f32>(cur_vel.xy, h_nbr, cur_vel.w);
                next_fld = vec4<f32>(vm_new, m_new, h_new, n_new);
            }
            case 7u: {
                // BIO-08: Cryo-EM Anisotropic Perona-Malik Denoising & CTF Wiener Deconvolution
                let d_l = l2d_fld.x - cur_fld.x;
                let d_r = r2d_fld.x - cur_fld.x;
                let d_u = u2d_fld.x - cur_fld.x;
                let d_d = d2d_fld.x - cur_fld.x;
                let k_edge = 0.12;
                let c_l = exp(-(d_l * d_l) / k_edge);
                let c_r = exp(-(d_r * d_r) / k_edge);
                let c_u = exp(-(d_u * d_u) / k_edge);
                let c_d = exp(-(d_d * d_d) / k_edge);
                let flux_pm = c_l * d_l + c_r * d_r + c_u * d_u + c_d * d_d;
                let ctf_v = cur_fld.y;
                let wiener_w = ctf_v / max(ctf_v * ctf_v + 0.08, 1.0e-4);
                let rho_new = max(cur_fld.x + 0.18 * flux_pm + 0.02 * (wiener_w - 1.0) * cur_fld.x, 0.01);
                let grad_new = vec3<f32>(0.5 * (r2d_fld.x - l2d_fld.x), 0.5 * (u2d_fld.x - d2d_fld.x), 0.5 * (r1_pos.w - l1_pos.w));
                next_pos = vec4<f32>(cur_pos.xyz, rho_new);
                next_vel = vec4<f32>(grad_new, ctf_v);
                next_fld = vec4<f32>(rho_new, ctf_v, cur_fld.z, length(grad_new));
            }
            case 8u: {
                // BIO-09: Coupled Gray-Scott ATP Reaction-Diffusion & Gierer-Meinhardt Morphogen Step
                let lap_u = l2d_fld.x + r2d_fld.x + u2d_fld.x + d2d_fld.x - 4.0 * cur_fld.x;
                let lap_v = l2d_fld.y + r2d_fld.y + u2d_fld.y + d2d_fld.y - 4.0 * cur_fld.y;
                let gs = bio08_reaction_diffusion_step(
                    cur_fld.xy,
                    vec2<f32>(lap_u, lap_v),
                    vec2<f32>(0.16, 0.08),
                    clamp(u_bio.morphogen_cytoskel_params.x, 0.005, 0.12),
                    clamp(u_bio.morphogen_cytoskel_params.y, 0.02, 0.12),
                    clamp(dt_sub * 25.0, 0.01, 0.65)
                );
                let gm = bio09_turing_morphogen_activator_inhibitor(
                    max(gs.x, 0.02),
                    max(gs.y + 0.2, 0.02),
                    vec2<f32>(lap_u, lap_v),
                    clamp(dt_sub * 4.0, 0.002, 0.15)
                );
                let blend_uv = mix(gs, clamp(gm * 0.5, vec2<f32>(0.0), vec2<f32>(1.0)), 0.15);
                next_pos = vec4<f32>(cur_pos.xyz, blend_uv.x - blend_uv.y);
                next_vel = vec4<f32>(lap_u, lap_v, gs.x, gm.x);
                next_fld = vec4<f32>(blend_uv.x, blend_uv.y, blend_uv.x * blend_uv.y * blend_uv.y, abs(blend_uv.x - cur_fld.x));
            }
            case 9u: {
                // BIO-10: Cytoskeleton Actin/MT WLC Flexural Bending & XPBD Treadmilling Relaxation
                let rest_len = bio10_actin_treadmilling_length(
                    max(cur_fld.x, 0.1),
                    max(u_bio.morphogen_cytoskel_params.z, 0.1),
                    0.12,
                    11.6,
                    dt_sub
                );
                let d_r = r1_pos.xyz - cur_pos.xyz;
                let len_r = max(length(d_r), 1.0e-4);
                let corr_dist = (d_r / len_r) * (len_r - rest_len) * 0.32;
                let bend_smooth = (l1_pos.xyz + r1_pos.xyz - 2.0 * cur_pos.xyz) * 0.18;
                let motor_f = cur_vel.xyz * (0.04 * dt_sub);
                let pos_new = cur_pos.xyz + corr_dist + bend_smooth + motor_f;
                let new_tan = safe_normalize3(r1_pos.xyz - pos_new, cur_vel.xyz);
                next_pos = vec4<f32>(pos_new, rest_len);
                next_vel = vec4<f32>(new_tan, length(bend_smooth));
                next_fld = vec4<f32>(rest_len, len_r, cur_fld.z, length(corr_dist));
            }
            case 10u: {
                // BIO-11: Mitotic Spindle & Cytokinesis Furrow XPBD Volume-Conserving Sweeps
                let z_norm = cur_fld.z;
                let contract_cur = clamp(cur_fld.y + 0.08 * dt_sub, 0.05, 0.97);
                let r_target = bio11_mitotic_cytokinesis_furrow_r(cur_fld.w, z_norm, contract_cur);
                let r_avg_nbr = 0.5 * (l1_pos.w + r1_pos.w);
                let r_xpbd = mix(cur_pos.w, 0.7 * r_target + 0.3 * r_avg_nbr, 0.42);
                let pole_pull = (r1_pos.xyz - l1_pos.xyz) * 0.04 * dt_sub;
                next_pos = vec4<f32>(cur_pos.xyz + pole_pull, r_xpbd);
                next_vel = vec4<f32>(cur_vel.xyz, r_xpbd);
                next_fld = vec4<f32>(r_xpbd, contract_cur, z_norm, abs(r_xpbd - cur_pos.w));
            }
            case 11u: {
                // BIO-12: YAP/TAZ Mechanotransduction Motor-Clutch & Nucleocytoplasmic Shuttling
                let yap_eq = bio12_yaptaz_mechanotransduction_ratio(cur_fld.z, cur_fld.w);
                let yap_nbr = 0.25 * (l2d_fld.x + r2d_fld.x + u2d_fld.x + d2d_fld.x);
                let traction_new = mix(cur_fld.y, cur_fld.y * (1.0 + 0.1 * (yap_nbr - cur_fld.x)), 0.35);
                let yap_next = mix(cur_fld.x, mix(yap_eq, yap_nbr, 0.22), clamp(dt_sub * 14.0, 0.05, 0.65));
                next_pos = vec4<f32>(cur_pos.xyz, yap_next);
                next_vel = vec4<f32>(safe_normalize3(cur_vel.xyz, vec3<f32>(0.0, 1.0, 0.0)) * traction_new, traction_new);
                next_fld = vec4<f32>(yap_next, traction_new, cur_fld.z, abs(yap_next - cur_fld.x));
            }
            case 12u: {
                // BIO-13: Sprouting Angiogenesis Dll4-Notch Inhibition & Poiseuille Pressure Network
                let notch_in = 0.5 * (l1_fld.x + r1_fld.x);
                let dll4_eq = 1.0 / (1.0 + 3.2 * notch_in * notch_in);
                let dll4_next = mix(cur_fld.x, dll4_eq, clamp(dt_sub * 12.0, 0.05, 0.55));
                let p_avg = 0.25 * (l2d_fld.y + r2d_fld.y + u2d_fld.y + d2d_fld.y);
                let r_lumen = clamp(cur_fld.z * (1.0 + 0.03 * dt_sub * (dll4_next - 0.4)), 1.0, 26.0);
                let flow4 = bio13_angiogenesis_vegf_poiseuille_flow(
                    cur_vel.xyz + 0.2 * (r1_pos.xyz - l1_pos.xyz),
                    r_lumen,
                    max(abs(p_avg - cur_fld.y) + 25.0, 10.0),
                    120.0
                );
                next_pos = vec4<f32>(cur_pos.xyz + flow4.xyz * (0.04 * dt_sub * dll4_next), flow4.w);
                next_vel = vec4<f32>(flow4.xyz, r_lumen);
                next_fld = vec4<f32>(dll4_next, mix(cur_fld.y, p_avg, 0.45), r_lumen, abs(dll4_next - cur_fld.x));
            }
            case 13u: {
                // BIO-14: Multispecies Biofilm AHL Quorum Diffusion & EPS Matrix Swelling
                let lap_ahl = l2d_fld.x + r2d_fld.x + u2d_fld.x + d2d_fld.x - 4.0 * cur_fld.x;
                let q_sw = bio14_biofilm_quorum_ahl_switch(
                    cur_fld.y,
                    cur_fld.x,
                    max(u_bio.tissue_ecm_vascular_params.z, 0.05)
                );
                let ahl_next = clamp(cur_fld.x + dt_sub * (0.25 * lap_ahl + 0.42 * q_sw - 0.15 * cur_fld.x), 0.0, 2.5);
                let eps_swollen = clamp(cur_fld.w + dt_sub * (0.12 * q_sw - 0.04 * cur_fld.w), 0.02, 0.98);
                next_pos = vec4<f32>(cur_pos.xyz, q_sw);
                next_vel = vec4<f32>(cur_vel.xyz, eps_swollen);
                next_fld = vec4<f32>(ahl_next, cur_fld.y, q_sw, eps_swollen);
            }
            case 14u: {
                // BIO-15: Spatial Transcriptomics RNA Velocity ODE & Niche Smoothing
                let u_cur = cur_fld.x;
                let s_cur = cur_fld.y;
                let beta_sp = cur_vel.w;
                let gamma_dg = cur_fld.w;
                let alpha_tx = 0.85 * (1.0 + 0.15 * sin(f32(lid.x) * 0.35));
                let du_dt = alpha_tx - beta_sp * u_cur;
                let ds_dt = bio15_rna_velocity_splice_step(u_cur, s_cur, beta_sp, gamma_dg);
                let u_niche = 0.25 * (l2d_fld.x + r2d_fld.x + u2d_fld.x + d2d_fld.x);
                let s_niche = 0.25 * (l2d_fld.y + r2d_fld.y + u2d_fld.y + d2d_fld.y);
                let u_next = max(mix(u_cur + du_dt * dt_sub * 6.0, u_niche, 0.10), 0.01);
                let s_next = max(mix(s_cur + ds_dt * dt_sub * 6.0, s_niche, 0.10), 0.01);
                next_pos = vec4<f32>(cur_pos.xyz, ds_dt);
                next_vel = vec4<f32>(cur_vel.xyz, beta_sp);
                next_fld = vec4<f32>(u_next, s_next, ds_dt, gamma_dg);
            }
            case 15u, default: {
                // BIO-16: Chromatin 3D FENE/WLC Polymer Langevin & TAD Loop Extrusion
                let rnd = bio_triad_prng4(vec3<u32>(gid.x, u_bio.domain_counts_seed.w ^ 0xA5A5u, iter_idx));
                let d_l = l1_pos.xyz - cur_pos.xyz;
                let d_r = r1_pos.xyz - cur_pos.xyz;
                let f_bond = (d_l + d_r) * 3.8;
                let tad_anchor = l2_pos.xyz - cur_pos.xyz;
                let tad_w = (1.0 - cur_fld.z) * 0.65;
                let f_loop = select(vec3<f32>(0.0), tad_anchor * tad_w, stencil_r >= 2u);
                let thermal_kick = (rnd.xyz - vec3<f32>(0.5)) * (0.04 * sqrt(kb_t_scale));
                let p_new = cur_pos.xyz + (f_bond + f_loop) * (dt_sub * 0.45) + thermal_kick;
                let sep_kb = max(length(p_new - r1_pos.xyz) * 18.0 + 4.0, 2.0);
                let p_hic = bio16_chromatin_hic_contact_prob(sep_kb, cur_fld.z);
                next_pos = vec4<f32>(p_new, p_hic);
                next_vel = vec4<f32>(safe_normalize3(d_r - d_l, cur_vel.xyz), cur_fld.z);
                next_fld = vec4<f32>(p_hic, sep_kb, cur_fld.z, length(p_new - cur_pos.xyz));
            }
        }

        workgroupBarrier();
        wg_bio_pos_phi[lid.x] = next_pos;
        wg_bio_vel_grad[lid.x] = next_vel;
        wg_bio_fields[lid.x] = next_fld;
        if (lid.x == 0u) {
            wg_bio_pos_phi[64u] = next_pos;
            wg_bio_vel_grad[64u] = next_vel;
            wg_bio_fields[64u] = next_fld;
        }
        workgroupBarrier();
    }

    if (is_valid) {
        var st_out: BioCellularStateAtom;
        st_out.pos_or_coord_scalar = wg_bio_pos_phi[lid.x];
        st_out.vel_or_grad_aux = wg_bio_vel_grad[lid.x];
        st_out.field_concentrations = wg_bio_fields[lid.x];
        st_out.triad_meta_u32 = vec4<u32>(op_idx, cur_state_mask(init_state.triad_meta_u32.y, 2u), pharm_packed, ep_tag);
        bio_state_b[safe_idx] = st_out;
    }
}

fn cur_state_mask(prev_mask: u32, stage_bit: u32) -> u32 {
    return prev_mask | stage_bit;
}

// ============================================================================
// STAGE 2: Spectral EMF-64 Collapse, Stokes Passivity, Kulisch Reduction & BIO-30 Sanctuary Gate
// ============================================================================
@compute @workgroup_size(64, 1, 1)
fn cs_bio_triad_stage2_spectral(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>
) {
    let state_b_len = arrayLength(&bio_state_b);
    let m64_len = arrayLength(&bio_m64_in);
    let emf_out_len = arrayLength(&bio_out_emf);
    if (state_b_len == 0u || m64_len == 0u || emf_out_len == 0u) {
        return;
    }

    let req_count = select(
        min(state_b_len, emf_out_len),
        min(u_bio.domain_counts_seed.x, min(state_b_len, emf_out_len)),
        u_bio.domain_counts_seed.x > 0u
    );
    let active_count = max(req_count, 1u);
    let is_valid = gid.x < req_count;
    let safe_idx = min(gid.x, active_count - 1u);

    let st_b = bio_state_b[min(safe_idx, state_b_len - 1u)];
    let state_a_len = arrayLength(&bio_state_a);
    var st_a = st_b;
    if (state_a_len > 0u) {
        st_a = bio_state_a[min(safe_idx, state_a_len - 1u)];
    }
    let atom = bio_m64_in[min(safe_idx, m64_len - 1u)];
    let emf_in_len = arrayLength(&bio_emf_in);
    let wave_in = bio_triad_load_emf(safe_idx, emf_in_len);
    let bif_len = arrayLength(&bio_bifurcation_in);
    let bif = bio_triad_load_bifurcation(safe_idx, bif_len, atom);

    let op_idx = select(
        bio_triad_resolve_local_op(atom.epistemic_flags),
        st_b.triad_meta_u32.x & 15u,
        (st_b.triad_meta_u32.y & 3u) != 0u
    );
    let frame_idx = f32(u_bio.dispatch_meta.z >> 2u);
    let pixel_xy = vec2<f32>(f32(gid.x & 63u) + 0.5, f32(gid.x >> 6u) + 0.5);
    let hero_wl = emf_stratified_hero_wavelengths4(EMF_STANDPOINT_PHOTOPIC_CIE1931, pixel_xy, frame_idx, 0.25);
    let eco_wl = emf_ecological_agent_wavelengths4(pixel_xy, frame_idx, 0.25);
    let lambdas_nm = select(hero_wl, eco_wl, EMF_OUTPUT_SINK_MODE == EMF_SINK_ECOLOGICAL_BAND_INTEGRALS);

    let gain = max(u_bio.spectral_light_hero.z, 0.05);
    let inc_i4 = max(wave_in.stokes_i, vec4<f32>(0.05)) * gain;

    var raw_rad4 = vec4<f32>(0.0);
    var raw_quv = vec3<f32>(0.0);
    var band_mask: u32 = EMF_BAND_PAR_VISIBLE | EMF_BAND_NIR_RED_EDGE;

    switch (op_idx) {
        case 0u: {
            // BIO-01: Connolly SES SDFB Hydrophilic/Lipophilic Surface Spectral Reflectance
            let ses_phi = st_b.pos_or_coord_scalar.w;
            let cov = 1.0 - smoothstep(-0.35, 0.35, ses_phi);
            let jh = vec3<f32>(-1.2 + 2.4 * cov, 0.8 - 1.6 * st_b.field_concentrations.z, 0.15);
            raw_rad4 = emf_jakob_hanika_reflectance4(jh, lambdas_nm) * inc_i4 * (0.35 + 0.65 * cov);
            raw_quv = st_b.vel_or_grad_aux.xyz * (0.18 * cov);
        }
        case 1u: {
            // BIO-02: Poisson-Boltzmann Electrostatic Potential Map (Anionic Red / Cationic Blue)
            let psi = st_b.pos_or_coord_scalar.w;
            let s_psi = tanh(psi * 0.28);
            let jh = vec3<f32>(s_psi * 2.2, -s_psi * 0.9, 0.25 * s_psi);
            raw_rad4 = emf_jakob_hanika_reflectance4(jh, lambdas_nm) * inc_i4;
            raw_quv = vec3<f32>(0.22 * s_psi, 0.08 * cos(psi), 0.0);
        }
        case 2u: {
            // BIO-03: Ribbon Secondary Structure & Bishop-Frenet Anisotropy
            let ss_class = u32(round(clamp(st_b.field_concentrations.w, 0.0, 3.0)));
            let is_h = ss_class == 1u;
            let is_s = ss_class == 2u;
            let jh = select(select(vec3<f32>(0.2, 0.1, -0.1), vec3<f32>(-2.4, 1.2, 0.3), is_s), vec3<f32>(2.8, -1.6, 0.2), is_h);
            raw_rad4 = emf_jakob_hanika_reflectance4(jh, lambdas_nm) * inc_i4;
            raw_quv = vec3<f32>(st_b.vel_or_grad_aux.x, st_b.vel_or_grad_aux.y, 0.0) * 0.32;
            band_mask |= EMF_BAND_STOKES_POLARIMETRIC;
        }
        case 3u: {
            // BIO-04: IDR Conformational Entropy & Thermal Linewidth Spectrum
            let rmsd_e = clamp(st_b.pos_or_coord_scalar.w * 0.4, 0.0, 1.0);
            let jh = vec3<f32>(-1.4 + 2.8 * rmsd_e, 1.2 - 2.0 * rmsd_e, 0.1);
            raw_rad4 = emf_jakob_hanika_reflectance4(jh, lambdas_nm) * inc_i4;
            raw_quv = vec3<f32>(0.14 * (1.0 - rmsd_e), 0.06 * rmsd_e, 0.0);
        }
        case 4u: {
            // BIO-05: Ligand-Pocket DP4A Pharmacophore Affinity Radiance
            let bind_kcal = st_b.pos_or_coord_scalar.w;
            let aff01 = clamp(-bind_kcal * 0.06, 0.0, 1.0);
            let dp_s = clamp(st_b.vel_or_grad_aux.w * 0.5 + 0.5, 0.0, 1.0);
            let jh = vec3<f32>(-1.8 + 3.2 * aff01, 2.2 * dp_s - 0.8, 0.25);
            raw_rad4 = emf_jakob_hanika_reflectance4(jh, lambdas_nm) * inc_i4 * (0.4 + 0.8 * aff01);
            raw_quv = st_b.vel_or_grad_aux.xyz * (0.12 * dp_s);
        }
        case 5u: {
            // BIO-06: Jablonski Stokes Shift + FRET Donor-Acceptor Spectral Emission4
            let excite_nm = clamp(u_bio.spectral_light_hero.x, 340.0, 660.0);
            let stokes_nm = max(u_bio.spectral_light_hero.y, 12.0);
            let r_da_nm = max(st_b.pos_or_coord_scalar.w, 0.5);
            let r0_nm = max(u_bio.molecular_probe_elec.w, 1.0);
            let s1_pop = clamp(st_b.field_concentrations.x, 0.05, 1.0);
            let jab4 = bio06_jablonski_stokes_fluorescence4(lambdas_nm, excite_nm, stokes_nm, s1_pop);
            let fret4 = bio05_fret_spectral_emission4(lambdas_nm, r_da_nm, r0_nm, excite_nm + stokes_nm, excite_nm + stokes_nm + 58.0);
            raw_rad4 = (jab4 + fret4) * inc_i4 * 0.85;
            raw_quv = st_b.vel_or_grad_aux.xyz * (0.28 * st_b.field_concentrations.y);
            band_mask |= EMF_BAND_UV_A | EMF_BAND_STOKES_POLARIMETRIC;
        }
        case 6u: {
            // BIO-07: Lipid Bilayer Helfrich Birefringence & Membrane Potential Action Signal
            let e_helf = clamp(st_b.pos_or_coord_scalar.w * 0.05, 0.0, 1.0);
            let vm01 = clamp((st_b.field_concentrations.x + 90.0) * (1.0 / 140.0), 0.0, 1.0);
            let jh = vec3<f32>(2.4 * vm01 - 1.2, 1.8 * e_helf - 0.6, 0.12);
            raw_rad4 = emf_jakob_hanika_reflectance4(jh, lambdas_nm) * inc_i4;
            raw_quv = vec3<f32>(0.34 * cos(vm01 * ETALON_PI), 0.34 * sin(vm01 * ETALON_PI), 0.06 * e_helf);
            band_mask |= EMF_BAND_STOKES_POLARIMETRIC;
        }
        case 7u: {
            // BIO-08: Cryo-EM Denoised Coulomb Potential Density & Gradient Normal Map
            let rho = clamp(st_b.pos_or_coord_scalar.w, 0.02, 2.0);
            let ctf_abs = abs(st_b.vel_or_grad_aux.w);
            let grad_n = safe_normalize3(st_b.vel_or_grad_aux.xyz, vec3<f32>(0.0, 0.0, 1.0));
            let jh = vec3<f32>(1.6 * grad_n.x, 1.6 * grad_n.y, 0.5 * rho - 0.2);
            raw_rad4 = emf_jakob_hanika_reflectance4(jh, lambdas_nm) * inc_i4 * (0.3 + 0.7 * ctf_abs);
            raw_quv = grad_n * (0.24 * rho);
        }
        case 8u: {
            // BIO-09: Turing Gray-Scott / ATP Metabolic Reaction-Diffusion Spectral Glow
            let u_atp = clamp(st_b.field_concentrations.x, 0.0, 1.0);
            let v_adp = clamp(st_b.field_concentrations.y, 0.0, 1.0);
            let jh = vec3<f32>(-2.2 * v_adp + 1.1, 2.4 * u_atp - 1.0, 0.15);
            raw_rad4 = emf_jakob_hanika_reflectance4(jh, lambdas_nm) * inc_i4 * (0.35 + 0.85 * u_atp);
            raw_quv = vec3<f32>(0.12 * (u_atp - v_adp), 0.10 * v_adp, 0.0);
        }
        case 9u: {
            // BIO-10: Cytoskeleton Actin/MT Birefringent Strand Polarization
            let len_ratio = clamp(st_b.pos_or_coord_scalar.w / max(st_a.pos_or_coord_scalar.w, 0.25), 0.2, 2.0);
            let jh = vec3<f32>(0.9 * (len_ratio - 1.0), 1.4, 0.18);
            raw_rad4 = emf_jakob_hanika_reflectance4(jh, lambdas_nm) * inc_i4;
            let tang = safe_normalize3(st_b.vel_or_grad_aux.xyz, vec3<f32>(1.0, 0.0, 0.0));
            raw_quv = vec3<f32>(tang.x * tang.x - tang.y * tang.y, 2.0 * tang.x * tang.y, 0.0) * 0.42;
            band_mask |= EMF_BAND_STOKES_POLARIMETRIC;
        }
        case 10u: {
            // BIO-11: Mitotic Spindle & Cytokinesis Furrow Stress Spectrum
            let furrow_c = clamp(1.0 - st_b.pos_or_coord_scalar.w * 0.15, 0.0, 1.0);
            let jh = vec3<f32>(2.1 * furrow_c - 0.8, -1.2 * furrow_c + 0.6, 0.22);
            raw_rad4 = emf_jakob_hanika_reflectance4(jh, lambdas_nm) * inc_i4;
            raw_quv = vec3<f32>(0.26 * furrow_c, 0.14 * st_b.field_concentrations.y, 0.0);
        }
        case 11u: {
            // BIO-12: YAP/TAZ Nuclear Translocation & ECM Traction Spectrum
            let yap_n = clamp((st_b.pos_or_coord_scalar.w - 0.35) * 0.35, 0.0, 1.0);
            let jh = vec3<f32>(-1.6 + 3.2 * yap_n, 1.5 - 2.4 * yap_n, 0.12);
            raw_rad4 = emf_jakob_hanika_reflectance4(jh, lambdas_nm) * inc_i4;
            raw_quv = st_b.vel_or_grad_aux.xyz * 0.05;
        }
        case 12u: {
            // BIO-13: Angiogenesis Microvascular Perfusion & Oxy-Hemoglobin Contrast
            let q_norm = clamp(st_b.pos_or_coord_scalar.w * 0.0001, 0.0, 1.0);
            let dll4 = clamp(st_b.field_concentrations.x, 0.0, 1.0);
            let jh = vec3<f32>(2.6 * q_norm - 0.4, -1.8 * dll4, 0.2);
            raw_rad4 = emf_jakob_hanika_reflectance4(jh, lambdas_nm) * inc_i4;
            raw_quv = vec3<f32>(0.20 * st_b.vel_or_grad_aux.x, 0.20 * st_b.vel_or_grad_aux.y, 0.0);
        }
        case 13u: {
            // BIO-14: Multispecies Biofilm EPS Matrix Hydration & Quorum Bioluminescence
            let q_sw = clamp(st_b.pos_or_coord_scalar.w, 0.0, 1.0);
            let eps_h = clamp(st_b.vel_or_grad_aux.w, 0.0, 1.0);
            let jh = vec3<f32>(-1.8 * q_sw, 2.6 * q_sw - 0.5, 0.25 * eps_h);
            raw_rad4 = emf_jakob_hanika_reflectance4(jh, lambdas_nm) * inc_i4 * (0.3 + 0.9 * q_sw);
            raw_quv = vec3<f32>(0.10 * eps_h, 0.08 * q_sw, 0.04 * q_sw);
            band_mask |= EMF_BAND_SWIR_HYDRATION;
        }
        case 14u: {
            // BIO-15: Spatial Transcriptomics RNA Velocity Vector Spectrum
            let ds_dt = clamp(st_b.field_concentrations.z, -2.0, 2.0);
            let phase = clamp(0.5 + 0.4 * tanh(ds_dt), 0.05, 0.95);
            let jh = vec3<f32>(2.4 * (phase - 0.5), 1.8 * cos(phase * ETALON_PI), 0.15);
            raw_rad4 = emf_jakob_hanika_reflectance4(jh, lambdas_nm) * inc_i4;
            raw_quv = vec3<f32>(0.16 * phase, 0.16 * (1.0 - phase), 0.0);
        }
        case 15u, default: {
            // BIO-16: Chromatin Hi-C Contact & TAD Insulation Topological Spectrum
            let p_hic = clamp(st_b.pos_or_coord_scalar.w * 2.5, 0.0, 1.0);
            let ins_k = clamp(st_b.field_concentrations.z, 0.0, 1.0);
            let jh = vec3<f32>(-1.8 * ins_k + 0.6, 2.2 * p_hic - 0.7, 0.18);
            raw_rad4 = emf_jakob_hanika_reflectance4(jh, lambdas_nm) * inc_i4;
            raw_quv = vec3<f32>(0.22 * ins_k, 0.18 * p_hic, 0.05 * ins_k);
        }
    }

    // Fail-closed BIO-30 Sanctuary Natural-Person Gate
    let is_living_person = ((atom.epistemic_flags & 1u) != 0u) || ((u_bio.dispatch_meta.w & 4u) != 0u);
    let explicit_clinical = (u_bio.dispatch_meta.w & 8u) != 0u;
    let redacted = is_living_person && (SANCTUARY_VIS_ONLY_GATE || (!explicit_clinical));
    let shielded_rad4 = bio30_natural_person_sanctuary_shield(raw_rad4, lambdas_nm, is_living_person, explicit_clinical);

    let ep_tag = (bif.epistemic_primary & 3u) | (select(0u, 1u, redacted) << 8u);
    wg_bio_fields[lid.x] = shielded_rad4;
    wg_bio_vel_grad[lid.x] = vec4<f32>(select(raw_quv, vec3<f32>(0.0), redacted), 1.0);
    wg_bio_meta[lid.x] = vec4<u32>(op_idx, st_b.triad_meta_u32.y | 4u, 0u, ep_tag);
    if (lid.x == 0u) {
        wg_bio_fields[64u] = vec4<f32>(0.0);
        wg_bio_vel_grad[64u] = vec4<f32>(0.0);
        wg_bio_meta[64u] = wg_bio_meta[0u];
    }
    workgroupBarrier();

    // Seam-locked lateral neighbor spectral smoothing (zero cross-branch / zero Sanctuary leakage)
    var final_rad4 = shielded_rad4;
    var final_quv = select(raw_quv, vec3<f32>(0.0), redacted);
    if (ANVIL_HW_PROFILE >= 3u && (!redacted)) {
        let prev_i = select(0u, lid.x - 1u, lid.x > 0u);
        let next_i = min(lid.x + 1u, 63u);
        let w_l = select(0.0, 0.14, wg_bio_meta[prev_i].w == ep_tag);
        let w_r = select(0.0, 0.14, wg_bio_meta[next_i].w == ep_tag);
        let w_s = 1.0 - w_l - w_r;
        final_rad4 = shielded_rad4 * w_s + wg_bio_fields[prev_i] * w_l + wg_bio_fields[next_i] * w_r;
        final_quv = final_quv * w_s + wg_bio_vel_grad[prev_i].xyz * w_l + wg_bio_vel_grad[next_i].xyz * w_r;
    }

    // Kulisch-style deterministic compensated tile reduction in slot 64 (H4/H5 or ENABLE_KULISCH_DETERMINISM)
    if (ENABLE_KULISCH_DETERMINISM || ANVIL_HW_PROFILE >= 4u) {
        if (lid.x == 0u) {
            var acc = vec4<f32>(0.0);
            var comp = vec4<f32>(0.0);
            for (var k_i: u32 = 0u; k_i < 64u; k_i = k_i + 1u) {
                let x = wg_bio_fields[k_i];
                let t = acc + x;
                comp = comp + select((x - t) + acc, (acc - t) + x, abs(acc) >= abs(x));
                acc = t;
            }
            wg_bio_fields[64u] = (acc + comp) * (1.0 / 64.0);
        }
        workgroupBarrier();
        final_rad4 = select(final_rad4, mix(final_rad4, wg_bio_fields[64u], 0.02), !redacted);
    }

    let i_mean = max(dot(final_rad4, vec4<f32>(0.25)), 1.0e-6);
    let passive_quv = emf_enforce_stokes_passivity(i_mean, final_quv);
    let emit_circular_v = ENABLE_SPECTRAL_STOKES_EMF || (ANVIL_HW_PROFILE >= 4u);
    let stokes_out = select(
        select(vec3<f32>(passive_quv.xy, 0.0), passive_quv, emit_circular_v),
        vec3<f32>(0.0),
        redacted
    );

    if (is_valid) {
        var out_atom: Emf64WaveAtom;
        out_atom.stokes_i = max(final_rad4, vec4<f32>(0.0));
        out_atom.stokes_q = vec4<f32>(stokes_out.x);
        out_atom.stokes_u = vec4<f32>(stokes_out.y);
        out_atom.log_lambda_stokes_v = vec4<f32>(
            log(max(lambdas_nm.x, 280.0)),
            log(max(lambdas_nm.w, 280.0)),
            f32(band_mask & EMF_BAND_ALL_BIOPHYSICAL),
            stokes_out.z
        );
        bio_out_emf[safe_idx] = out_atom;
    }
}
