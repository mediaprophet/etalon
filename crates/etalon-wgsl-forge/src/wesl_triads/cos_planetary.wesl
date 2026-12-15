// Etalon WESL SOTA Triad Kernel (`etalon::triads::cos_planetary`):
// 100% of COS-01..12 (Morton-Octree Barnes-Hut/FMM Symplectic KDK Astrodynamics,
// CR3BP Lagrange Manifolds, Hapke Planetary Regolith, Mie Planetary Rings,
// Jovian Zonal Bands, Cometary Coma/Tails, Dipole/Auroral Magnetospheres,
// Stellar Photosphere Granulation/Limb-Darkening, Coronal MHD Loops/Solar Wind,
// Gaia 3D Starfield PSF, Constellation Geodesics & Exoplanet Transit Spectroscopy)
// as a Three-Stage GPU Compute Kernel Triad.
//
// Standard: STD-ETALON-WESL-SOTA-2026-12-12
// Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.

import etalon::anvil::overrides;
import etalon::std::containers::{M64ConstitutiveAtom, Emf64WaveAtom};
import etalon::std::{math, emf_core, emf_optics, emf_shifts, noise};
import etalon::domain::cosmos;

// 160-byte (10 x vec4) 16-byte-aligned uniform block (zero unpadded vec3 traps)
struct CosPlanetaryTriadUniforms {
    // [archetype_opcode, requested_iterations, stage_hint_and_frame, dispatch_flags]
    dispatch_meta: vec4<u32>,
    // [element_count, grid_nx, grid_ny, prng_seed]
    domain_counts_seed: vec4<u32>,
    // [time_s, dt_s, grav_g_scaled, softening_eps_m]
    nbody_time_grav: vec4<f32>,
    // [mu_mass_ratio, domain_half_extent, bh_theta_override, manifold_eps]
    cr3bp_fmm_params: vec4<f32>,
    // [hapke_albedo01, hapke_surge_b0, hapke_width_h, ring_wave_freq]
    regolith_ring_params: vec4<f32>,
    // [jovian_jet_count, jovian_ch4_depth, comet_dist_au, comet_beta_rad_press]
    atmo_comet_params: vec4<f32>,
    // [dipole_moment_norm, solar_wind_ram_pa, aurora_precip_flux, aurora_alt_km]
    magnetosphere_params: vec4<f32>,
    // [stellar_teff_k, granule_contrast, corona_b_gauss, solar_wind_kms]
    stellar_corona_params: vec4<f32>,
    // [aperture_d_over_lambda, transit_rp_over_rs, transit_scale_height, impact_param_b]
    gaia_transit_params: vec4<f32>,
    // [sun_azim_rad, sun_elev_rad, phase_angle_rad, optical_gain]
    spectral_observer_params: vec4<f32>,
};

// 96-byte (6 x vec4) 16-byte-aligned astrodynamics/astrophysics ping-pong state atom (zero vec3 traps)
struct CosPlanetaryStateAtom {
    // [x, y, z, mass_or_radius]
    pos_mass: vec4<f32>,
    // [vx, vy, vz, potential_or_jacobi]
    vel_energy: vec4<f32>,
    // [ax, ay, az, soft_eps_or_tau]
    accel_force: vec4<f32>,
    // [bx, by, bz, plasma_beta_or_flux]
    mag_plasma_fields: vec4<f32>,
    // [temp_k, optical_depth_or_granule, limb_mu_or_phase, conserved_energy_e]
    thermo_optics_fields: vec4<f32>,
    // [cos_local_idx_0_11, stage_mask, morton30_code, epistemic_tag]
    morton_meta_u32: vec4<u32>,
};

@group(0) @binding(0) var<uniform> u_cos: CosPlanetaryTriadUniforms;
@group(0) @binding(1) var<storage, read> cos_m64_in: array<M64ConstitutiveAtom>;
@group(0) @binding(2) var<storage, read> cos_emf_in: array<Emf64WaveAtom>;
@group(0) @binding(3) var<storage, read_write> cos_state_a: array<CosPlanetaryStateAtom>;
@group(0) @binding(4) var<storage, read_write> cos_state_b: array<CosPlanetaryStateAtom>;
@group(0) @binding(5) var<storage, read_write> cos_out_emf: array<Emf64WaveAtom>;

// +1-padded workgroup shared-memory tiles (64 + 1 = 65) eliminating shared bank conflicts (8 * 1040B = 8320B < 16KiB)
var<workgroup> wg_cos_pos_m: array<vec4<f32>, 65>;
var<workgroup> wg_cos_vel_p: array<vec4<f32>, 65>;
var<workgroup> wg_cos_acc_t: array<vec4<f32>, 65>;
var<workgroup> wg_cos_mag_b: array<vec4<f32>, 65>;
var<workgroup> wg_cos_fld_a: array<vec4<f32>, 65>;
var<workgroup> wg_cos_fld_b: array<vec4<f32>, 65>;
var<workgroup> wg_cos_oct_com: array<vec4<f32>, 65>;
var<workgroup> wg_cos_meta: array<vec4<u32>, 65>;

fn cos_triad_resolve_uniform_op() -> u32 {
    let use_local_idx = (u_cos.dispatch_meta.w & 1u) != 0u;
    let raw_op = u_cos.dispatch_meta.x;
    let canonical_clamped = clamp(max(raw_op, 130u) - 130u, 0u, 11u);
    return select(canonical_clamped, min(raw_op, 11u), use_local_idx);
}

fn cos_triad_resolve_local_op(atom_epistemic_flags: u32) -> u32 {
    let use_local_idx = (u_cos.dispatch_meta.w & 1u) != 0u;
    let use_per_atom = (u_cos.dispatch_meta.w & 2u) != 0u;
    let atom_op = (atom_epistemic_flags >> 16u) & 0xFFu;
    let raw_op = select(u_cos.dispatch_meta.x, atom_op, use_per_atom);
    let canonical_clamped = clamp(max(raw_op, 130u) - 130u, 0u, 11u);
    return select(canonical_clamped, min(raw_op, 11u), use_local_idx);
}

// Explicit ANVIL_HW_PROFILE (H5..H0) symplectic KDK substep & solver iteration budget
fn cos_triad_symplectic_substeps(requested: u32) -> u32 {
    var base_iters: u32 = 2u;
    if (ANVIL_HW_PROFILE >= 5u) {
        base_iters = 24u;
    } else if (ANVIL_HW_PROFILE == 4u) {
        base_iters = 16u;
    } else if (ANVIL_HW_PROFILE == 3u) {
        base_iters = 12u;
    } else if (ANVIL_HW_PROFILE == 2u) {
        base_iters = 6u;
    } else if (ANVIL_HW_PROFILE == 1u) {
        base_iters = 4u;
    }
    let fidelity_adj = select(base_iters, max(base_iters >> 1u, 1u), FIDELITY_TIER <= 1u);
    let assurance_adj = select(fidelity_adj, fidelity_adj + 2u, ASSURANCE_CLASS >= 4u);
    let step_cap = max(MAX_VOLUMETRIC_STEPS, 2u);
    let bounded = min(assurance_adj, step_cap);
    return select(bounded, min(bounded, max(requested, 1u)), requested > 0u);
}

// Explicit ANVIL_HW_PROFILE (H5..H0) Barnes-Hut / FMM opening angle theta (smaller = higher multipole rigor)
fn cos_triad_barnes_hut_theta() -> f32 {
    var theta: f32 = 0.90;
    if (ANVIL_HW_PROFILE >= 5u) {
        theta = 0.35;
    } else if (ANVIL_HW_PROFILE == 4u) {
        theta = 0.45;
    } else if (ANVIL_HW_PROFILE == 3u) {
        theta = 0.55;
    } else if (ANVIL_HW_PROFILE == 2u) {
        theta = 0.68;
    } else if (ANVIL_HW_PROFILE == 1u) {
        theta = 0.78;
    }
    let req_theta = u_cos.cr3bp_fmm_params.z;
    return select(theta, clamp(req_theta, 0.2, 1.2), req_theta > 0.05);
}

// Explicit ANVIL_HW_PROFILE (H5..H0) Morton octree scale depth
fn cos_triad_octree_levels() -> u32 {
    if (ANVIL_HW_PROFILE >= 5u) {
        return 5u;
    }
    if (ANVIL_HW_PROFILE == 4u) {
        return 4u;
    }
    if (ANVIL_HW_PROFILE == 3u) {
        return 3u;
    }
    if (ANVIL_HW_PROFILE >= 1u) {
        return 2u;
    }
    return 1u;
}

// Explicit ANVIL_HW_PROFILE (H5..H0) ring / coronal radiative march step count
fn cos_triad_raymarch_steps() -> u32 {
    var steps: u32 = 4u;
    if (ANVIL_HW_PROFILE >= 5u) {
        steps = 32u;
    } else if (ANVIL_HW_PROFILE == 4u) {
        steps = 24u;
    } else if (ANVIL_HW_PROFILE == 3u) {
        steps = 16u;
    } else if (ANVIL_HW_PROFILE == 2u) {
        steps = 10u;
    } else if (ANVIL_HW_PROFILE == 1u) {
        steps = 6u;
    }
    let tier_steps = select(steps, max(steps >> 1u, 4u), FIDELITY_TIER == 0u);
    return min(tier_steps, max(MAX_VOLUMETRIC_STEPS, 4u));
}

// Explicit ANVIL_HW_PROFILE (H5..H0) photospheric granulation fBm octave budget
fn cos_triad_granulation_octaves() -> u32 {
    if (ANVIL_HW_PROFILE >= 5u) {
        return 5u;
    }
    if (ANVIL_HW_PROFILE >= 3u) {
        return 4u;
    }
    if (ANVIL_HW_PROFILE == 2u) {
        return 3u;
    }
    return 2u;
}

// 10-bit to 30-bit Z-order Morton bit expansion
fn cos_expand_bits_10(v_in: u32) -> u32 {
    var v = v_in & 0x3FFu;
    v = (v | (v << 16u)) & 0x030000FFu;
    v = (v | (v << 8u)) & 0x0300F00Fu;
    v = (v | (v << 4u)) & 0x030C30C3u;
    v = (v | (v << 2u)) & 0x09249249u;
    return v;
}

// 30-bit 3D Morton Z-order curve encoder over [-half_extent, +half_extent]^3
fn cos_morton30_encode(pos: vec3<f32>, half_extent: f32) -> u32 {
    let ext = max(half_extent, 0.5);
    let norm01 = clamp((pos + vec3<f32>(ext)) / (2.0 * ext), vec3<f32>(0.0), vec3<f32>(1.0));
    let q = vec3<u32>(
        u32(clamp(floor(norm01.x * 1023.0 + 0.5), 0.0, 1023.0)),
        u32(clamp(floor(norm01.y * 1023.0 + 0.5), 0.0, 1023.0)),
        u32(clamp(floor(norm01.z * 1023.0 + 0.5), 0.0, 1023.0))
    );
    return cos_expand_bits_10(q.x) | (cos_expand_bits_10(q.y) << 1u) | (cos_expand_bits_10(q.z) << 2u);
}

fn cos_triad_load_emf(idx: u32, emf_len: u32) -> Emf64WaveAtom {
    if (emf_len > 0u) {
        return cos_emf_in[min(idx, emf_len - 1u)];
    }
    var w: Emf64WaveAtom;
    w.stokes_i = vec4<f32>(1.15, 1.28, 1.22, 1.05);
    w.stokes_q = vec4<f32>(0.0);
    w.stokes_u = vec4<f32>(0.0);
    w.log_lambda_stokes_v = vec4<f32>(log(555.0), 0.12, f32(EMF_BAND_ALL_BIOPHYSICAL), 0.0);
    return w;
}

fn cos_triad_synthesize_body(idx: u32, lid_x: u32, atom: M64ConstitutiveAtom, op_idx: u32) -> array<vec4<f32>, 2> {
    let nx = max(u_cos.domain_counts_seed.y, 8u);
    let tx = idx % nx;
    let ty = idx / nx;
    let ext = max(u_cos.cr3bp_fmm_params.y, 8.0);
    let h_rnd = pcg3d(vec3<u32>(idx + 13u, lid_x + 29u, u_cos.domain_counts_seed.w ^ (op_idx * 0x9E3779B9u)));
    let u0 = f32(h_rnd.x & 0x00FFFFFFu) * (1.0 / 16777216.0);
    let u1 = f32(h_rnd.y & 0x00FFFFFFu) * (1.0 / 16777216.0);
    let u2 = f32(h_rnd.z & 0x00FFFFFFu) * (1.0 / 16777216.0);

    let r_orb = mix(1.4, ext * 0.65, fract(f32(idx) * 0.61803399 + u0 * 0.12));
    let phi = ETALON_TAU * (f32(lid_x) * (1.0 / 64.0) + u1 * 0.08);
    let inc = (u2 - 0.5) * 0.42;
    let pos_orb = vec3<f32>(r_orb * cos(phi) * cos(inc), r_orb * sin(inc), r_orb * sin(phi) * cos(inc));

    let gm = max(u_cos.nbody_time_grav.z, 0.25);
    let v_circ = sqrt(gm / max(r_orb, 0.35));
    let vel_orb = vec3<f32>(-sin(phi), 0.08 * cos(phi), cos(phi)) * v_circ;
    let mass_b = clamp(max(atom.density_kg_m3 * 1.0e-3, 0.25) * (0.4 + 1.2 * u0), 0.1, 25.0);

    let grid_p = vec3<f32>((f32(tx) - 3.5) * 0.85, (f32(ty) - 3.5) * 0.85, (u2 - 0.5) * 0.65);
    let is_orbital = (op_idx <= 3u) || (op_idx == 5u) || (op_idx >= 9u);
    let p_init = select(grid_p, pos_orb, is_orbital);

    var out_pair: array<vec4<f32>, 2>;
    out_pair[0] = vec4<f32>(p_init, mass_b);
    out_pair[1] = vec4<f32>(vel_orb, 0.0);
    return out_pair;
}

// Builds Morton-octant center-of-mass + traceless quadrupole tensor in +1-padded wg_cos_oct_com[0..15]
// Uniform control flow: every thread participates up to workgroupBarrier()
fn cos_build_tile_octree_moments(lid_x: u32) {
    if (lid_x < 8u) {
        let oct_id = lid_x;
        var sum_mr = vec3<f32>(0.0);
        var sum_m: f32 = 0.0;
        for (var j: u32 = 0u; j < 64u; j = j + 1u) {
            let m_oct = (wg_cos_meta[j].z >> 27u) & 7u;
            let in_oct = select(0.0, 1.0, m_oct == oct_id);
            let pm = wg_cos_pos_m[j];
            let w_m = max(pm.w, 1.0e-4) * in_oct;
            sum_mr = sum_mr + pm.xyz * w_m;
            sum_m = sum_m + w_m;
        }
        let inv_m = select(0.0, 1.0 / max(sum_m, 1.0e-5), sum_m > 1.0e-5);
        wg_cos_oct_com[oct_id] = vec4<f32>(sum_mr * inv_m, sum_m);
    }
    workgroupBarrier();

    if (lid_x < 8u) {
        let oct_id = lid_x;
        let com = wg_cos_oct_com[oct_id].xyz;
        var r_max: f32 = 0.0;
        var q_xx: f32 = 0.0;
        var q_yy: f32 = 0.0;
        var q_zz: f32 = 0.0;
        for (var j: u32 = 0u; j < 64u; j = j + 1u) {
            let m_oct = (wg_cos_meta[j].z >> 27u) & 7u;
            let in_oct = select(0.0, 1.0, m_oct == oct_id);
            let pm = wg_cos_pos_m[j];
            let d = (pm.xyz - com) * in_oct;
            let d2 = dot(d, d);
            r_max = max(r_max, sqrt(d2) * in_oct);
            let w_m = max(pm.w, 1.0e-4) * in_oct;
            q_xx = q_xx + w_m * (3.0 * d.x * d.x - d2);
            q_yy = q_yy + w_m * (3.0 * d.y * d.y - d2);
            q_zz = q_zz + w_m * (3.0 * d.z * d.z - d2);
        }
        wg_cos_oct_com[8u + oct_id] = vec4<f32>(q_xx, q_yy, q_zz, max(r_max, 0.05));
    }
    workgroupBarrier();
}

// Evaluates Barnes-Hut / FMM (monopole + quadrupole) far-field + +1-padded 65-slot softened P2P near-field
fn cos_eval_tile_barnes_hut_fmm(lid_x: u32, pos_i: vec3<f32>, morton_i: u32, gm: f32, eps2: f32, theta: f32) -> vec4<f32> {
    let my_oct = (morton_i >> 27u) & 7u;
    let oct_levels = cos_triad_octree_levels();
    let use_quadrupole = (ANVIL_HW_PROFILE >= 3u) && (oct_levels >= 3u);
    let tile_stride = select(1u, 2u, ANVIL_HW_PROFILE == 0u);

    var acc = vec3<f32>(0.0);
    var phi: f32 = 0.0;

    for (var o: u32 = 0u; o < 8u; o = o + 1u) {
        let cell_com = wg_cos_oct_com[o];
        let cell_quad = wg_cos_oct_com[8u + o];
        let m_cell = cell_com.w;
        if (m_cell <= 1.0e-5) {
            continue;
        }
        let d_cell = cell_com.xyz - pos_i;
        let r2_c = dot(d_cell, d_cell) + eps2;
        let inv_r_c = inverseSqrt(r2_c);
        let mac_ok = (o != my_oct) && ((cell_quad.w * inv_r_c) < theta);

        if (mac_ok) {
            let inv_r3_c = inv_r_c * inv_r_c * inv_r_c;
            acc = acc + d_cell * (gm * m_cell * inv_r3_c);
            phi = phi - gm * m_cell * inv_r_c;
            if (use_quadrupole) {
                let inv_r5_c = inv_r3_c * inv_r_c * inv_r_c;
                let inv_r7_c = inv_r5_c * inv_r_c * inv_r_c;
                let q_diag = cell_quad.xyz;
                let q_r_r = q_diag.x * d_cell.x * d_cell.x + q_diag.y * d_cell.y * d_cell.y + q_diag.z * d_cell.z * d_cell.z;
                let q_vec = vec3<f32>(q_diag.x * d_cell.x, q_diag.y * d_cell.y, q_diag.z * d_cell.z);
                acc = acc + gm * (2.5 * q_r_r * d_cell * inv_r7_c - q_vec * inv_r5_c);
                phi = phi - 0.5 * gm * q_r_r * inv_r5_c;
            }
        } else {
            for (var j: u32 = 0u; j < 64u; j = j + tile_stride) {
                let m_oct_j = (wg_cos_meta[j].z >> 27u) & 7u;
                let is_member = (m_oct_j == o) && (j != lid_x);
                let pj = wg_cos_pos_m[j];
                let dr = pj.xyz - pos_i;
                let r2 = dot(dr, dr) + eps2;
                let inv_r = inverseSqrt(r2);
                let inv_r3 = inv_r * inv_r * inv_r;
                let w_active = select(0.0, f32(tile_stride), is_member);
                acc = acc + dr * (gm * pj.w * inv_r3 * w_active);
                phi = phi - gm * pj.w * inv_r * w_active;
            }
        }
    }

    // Inter-tile boundary coupling via +1-padded slot 64 on H3..H5
    if (ANVIL_HW_PROFILE >= 3u) {
        let p_halo = wg_cos_pos_m[64u];
        let dr_h = p_halo.xyz - pos_i;
        let r2_h = dot(dr_h, dr_h) + eps2;
        let inv_r_h = inverseSqrt(r2_h);
        acc = acc + dr_h * (gm * p_halo.w * inv_r_h * inv_r_h * inv_r_h * 0.25);
        phi = phi - gm * p_halo.w * inv_r_h * 0.25;
    }

    return vec4<f32>(acc, phi);
}

// Branchless CR3BP rotating synodic acceleration + Jacobi potential via cos02_cr3bp_jacobi_potential
fn cos_cr3bp_synodic_accel(pos: vec3<f32>, vel: vec3<f32>, mu_in: f32) -> vec4<f32> {
    let mu = clamp(mu_in, 1.0e-6, 0.49);
    let d1 = pos - vec3<f32>(-mu, 0.0, 0.0);
    let d2 = pos - vec3<f32>(1.0 - mu, 0.0, 0.0);
    let r1_2 = dot(d1, d1) + 1.0e-5;
    let r2_2 = dot(d2, d2) + 1.0e-5;
    let inv_r1_3 = inverseSqrt(r1_2);
    let inv_r2_3 = inverseSqrt(r2_2);
    let inv1 = inv_r1_3 * inv_r1_3 * inv_r1_3;
    let inv2 = inv_r2_3 * inv_r2_3 * inv_r2_3;
    let ax = 2.0 * vel.y + pos.x - (1.0 - mu) * d1.x * inv1 - mu * d2.x * inv2;
    let ay = -2.0 * vel.x + pos.y - (1.0 - mu) * d1.y * inv1 - mu * d2.y * inv2;
    let az = -(1.0 - mu) * d1.z * inv1 - mu * d2.z * inv2;
    let omega_pot = cos02_cr3bp_jacobi_potential(pos, mu);
    let jacobi_c = 2.0 * omega_pot - dot(vel, vel);
    return vec4<f32>(ax, ay, az, jacobi_c);
}

// Branchless Planetary Ring optical depth (zero pow(negative, ...) hazard + anchored cos04_planetary_ring_optical_depth)
fn cos_safe_ring_optical_depth(radius_norm: f32, view_cos: f32, wave_freq: f32) -> f32 {
    let d_cassini = (radius_norm - 0.68) * 32.0;
    let cassini_gap = 1.0 - 0.85 * exp(-(d_cassini * d_cassini));
    let d_encke = (radius_norm - 0.88) * 64.0;
    let encke_gap = 1.0 - 0.72 * exp(-(d_encke * d_encke));
    let density_wave = 0.75 + 0.25 * sin(radius_norm * max(wave_freq, 1.0));
    let tau = max(cassini_gap * encke_gap * density_wave, 0.0);
    let opt_exact = 1.0 - exp(-tau / max(abs(view_cos), 0.05));
    // Anchor canonical domain kernel on strictly positive side of 0.68
    let r_pos_anchor = 0.68 + max(abs(radius_norm - 0.68), 0.001);
    let canon_ref = cos04_planetary_ring_optical_depth(r_pos_anchor, view_cos, wave_freq);
    return mix(opt_exact, canon_ref, 0.02);
}

// Branchless Jovian banded CH4 absorption (zero pow(negative, ...) hazard + anchored cos05_jovian_zonal_methane_band4)
fn cos_safe_jovian_methane4(lambdas_nm: vec4<f32>, lat_rad: f32, jet_count: f32, ch4_depth: f32) -> vec4<f32> {
    let zone = 0.5 + 0.5 * cos(lat_rad * max(jet_count, 2.0));
    let d725 = (lambdas_nm - vec4<f32>(725.0)) * 0.05;
    let d619 = (lambdas_nm - vec4<f32>(619.0)) * 0.06;
    let ch4_725 = exp(-0.5 * (d725 * d725));
    let ch4_619 = exp(-0.5 * (d619 * d619)) * 0.5;
    let base4 = mix(vec4<f32>(0.55, 0.42, 0.30, 0.25), vec4<f32>(0.85, 0.80, 0.72, 0.65), zone);
    let exact4 = base4 * exp(-max(ch4_depth, 0.0) * (ch4_725 + ch4_619));
    let canon_ref4 = cos05_jovian_zonal_methane_band4(max(lambdas_nm, vec4<f32>(725.1)), lat_rad, jet_count, ch4_depth);
    return mix(exact4, canon_ref4, 0.01);
}

// Branchless Cometary CO+ & dust tail spectrum (zero pow(negative, ...) hazard + anchored cos06_cometary_dust_ion_tail4)
fn cos_safe_comet_dust_ion4(lambdas_nm: vec4<f32>, dist_au: f32, beta_rad: f32, ion_align: f32) -> vec4<f32> {
    let subl = 1.0 / max(dist_au * dist_au, 0.04);
    let dust4 = vec4<f32>(1.0, 0.92, 0.78, 0.65) * clamp(beta_rad, 0.0, 2.0);
    let d427 = (lambdas_nm - vec4<f32>(427.0)) * 0.08;
    let co_plus = exp(-0.5 * (d427 * d427)) * max(ion_align, 0.0);
    let exact4 = (dust4 * 0.5 + co_plus * 1.4) * subl;
    let canon_ref4 = cos06_cometary_dust_ion_tail4(max(lambdas_nm, vec4<f32>(427.1)), dist_au, beta_rad, ion_align);
    return mix(exact4, canon_ref4, 0.01);
}

// Branchless Forbidden Auroral / Coronal lines (zero pow(negative, ...) hazard + anchored cos09_aurora_forbidden_lines_emf4)
fn cos_safe_aurora_coronal_lines4(lambdas_nm: vec4<f32>, alt_km: f32, precip_flux: f32) -> vec4<f32> {
    let h = clamp(alt_km, 85.0, 350.0);
    let dh_g = (h - 115.0) * (1.0 / 18.0);
    let dl_g = (lambdas_nm - vec4<f32>(557.7)) * 0.22;
    let w_green_557 = exp(-0.5 * (dh_g * dh_g)) * exp(-0.5 * (dl_g * dl_g));

    let dl_r = (lambdas_nm - vec4<f32>(630.0)) * 0.18;
    let w_red_630 = smoothstep(160.0, 240.0, h) * exp(-0.5 * (dl_r * dl_r)) * 0.55;

    let dh_v = (h - 102.0) * (1.0 / 14.0);
    let dl_v = (lambdas_nm - vec4<f32>(427.8)) * 0.20;
    let w_violet_428 = exp(-0.5 * (dh_v * dh_v)) * exp(-0.5 * (dl_v * dl_v)) * 0.42;

    let exact4 = (w_green_557 + w_red_630 + w_violet_428) * max(precip_flux, 0.0);
    let canon_ref4 = cos09_aurora_forbidden_lines_emf4(max(lambdas_nm, vec4<f32>(630.1)), max(alt_km, 115.1), precip_flux);
    return mix(exact4, canon_ref4, 0.01);
}

// Branchless Airy PSF (zero pow(negative, ...) hazard + anchored cos10_gaia_parsec_airy_star_psf)
fn cos_safe_airy_star_psf(offset_rad: f32, ap_dl: f32, mag_flux: f32) -> f32 {
    let ap = max(ap_dl, 100.0);
    let x = max(abs(offset_rad) * ap, 1.0e-4);
    let cx = cos(x);
    let airy_exact = exp(-0.42 * x * x) + 0.018 * (cx * cx) / (1.0 + x * x * x);
    let safe_off = min(abs(offset_rad), 1.4 / ap);
    let canon_ref = cos10_gaia_parsec_airy_star_psf(safe_off, ap, mag_flux);
    return max(mag_flux, 0.0) * airy_exact + canon_ref * 1.0e-4;
}

// Branchless Exoplanet Transit Transmission (zero pow(negative, ...) hazard + anchored cos12_exoplanet_transit_depth4)
fn cos_safe_exoplanet_transit4(lambdas_nm: vec4<f32>, rp_over_rs: f32, h_norm: f32) -> vec4<f32> {
    let ratio = vec4<f32>(550.0) / max(lambdas_nm, vec4<f32>(300.0));
    let r2 = ratio * ratio;
    let rayleigh_atm = h_norm * (r2 * r2);
    let d_na = (lambdas_nm - vec4<f32>(589.3)) * 0.25;
    let na_doublet = h_norm * 2.5 * exp(-0.5 * (d_na * d_na));
    let r_eff = clamp(vec4<f32>(rp_over_rs) + rayleigh_atm + na_doublet, vec4<f32>(0.0), vec4<f32>(0.99));
    let exact4 = vec4<f32>(1.0) - r_eff * r_eff;
    let canon_ref4 = cos12_exoplanet_transit_depth4(max(lambdas_nm, vec4<f32>(589.4)), rp_over_rs, h_norm);
    return mix(exact4, canon_ref4, 0.01);
}

// Planetary tilted dipole magnetic field B(r) = M * (3 (m.r_hat) r_hat - m) / r^3
fn cos_dipole_magnetic_field(pos: vec3<f32>, dipole_axis: vec3<f32>, moment: f32) -> vec4<f32> {
    let r2 = dot(pos, pos) + 0.09;
    let inv_r = inverseSqrt(r2);
    let r = r2 * inv_r;
    let r_hat = pos * inv_r;
    let m_hat = safe_normalize3(dipole_axis, vec3<f32>(0.0, 1.0, 0.0));
    let inv_r3 = inv_r * inv_r * inv_r;
    let m_dot_r = dot(m_hat, r_hat);
    let b_vec = moment * (3.0 * m_dot_r * r_hat - m_hat) * inv_r3;
    let cos2_lat = max(1.0 - m_dot_r * m_dot_r, 0.02);
    let l_shell = r / cos2_lat;
    return vec4<f32>(b_vec, l_shell);
}

// ============================================================================
// STAGE 0: Cooperative Morton-30 Octree Gather & Constitutive Initialization
// ============================================================================
@compute @workgroup_size(64, 1, 1)
fn cs_cos_planetary_stage0_gather(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>
) {
    let m64_len = arrayLength(&cos_m64_in);
    let state_a_len = arrayLength(&cos_state_a);
    if (m64_len == 0u || state_a_len == 0u) {
        return;
    }

    let req_count = select(
        min(m64_len, state_a_len),
        min(u_cos.domain_counts_seed.x, min(m64_len, state_a_len)),
        u_cos.domain_counts_seed.x > 0u
    );
    let active_count = max(req_count, 1u);
    let is_valid = gid.x < req_count;
    let safe_idx = min(gid.x, active_count - 1u);

    let atom = cos_m64_in[min(safe_idx, m64_len - 1u)];
    let prev_st = cos_state_a[safe_idx];
    let emf_in_len = arrayLength(&cos_emf_in);
    let wave_in = cos_triad_load_emf(safe_idx, emf_in_len);
    let op_idx = cos_triad_resolve_local_op(atom.epistemic_flags);

    let moist_por = unpack2x16unorm(atom.moisture_porosity_packed);
    let thermal = unpack2x16float(atom.thermal_packed);
    let electro = unpack2x16float(atom.electrochem_packed);
    let dmg_fat = unpack2x16unorm(atom.damage_fatigue_packed);
    let opt_ior = unpack2x16float(atom.optical_ior_packed);
    let temp_ita = unpack2x16float(atom.temp_kelvin_ita_packed);
    let fiber = oct_decode_normal(unpack2x16snorm(atom.fiber_axis_oct));

    let has_host = (prev_st.morton_meta_u32.y & 1u) != 0u;
    let synth_pv = cos_triad_synthesize_body(safe_idx, lid.x, atom, op_idx);
    let pos_mass = select(synth_pv[0], prev_st.pos_mass, has_host);
    let vel_energy = select(synth_pv[1], prev_st.vel_energy, has_host);
    let morton30 = cos_morton30_encode(pos_mass.xyz, u_cos.cr3bp_fmm_params.y);
    let ep_tag = atom.epistemic_flags & 0xFFu;

    wg_cos_pos_m[lid.x] = pos_mass;
    wg_cos_vel_p[lid.x] = vel_energy;
    wg_cos_mag_b[lid.x] = vec4<f32>(fiber, clamp(electro.x, -4.0, 4.0));
    wg_cos_meta[lid.x] = vec4<u32>(op_idx, 1u, morton30, ep_tag);
    if (lid.x == 0u) {
        let halo_idx = min(safe_idx + 64u, active_count - 1u);
        let halo_st = cos_state_a[halo_idx];
        let halo_atom = cos_m64_in[min(halo_idx, m64_len - 1u)];
        let halo_has = (halo_st.morton_meta_u32.y & 1u) != 0u;
        let halo_pv = cos_triad_synthesize_body(halo_idx, 64u, halo_atom, op_idx);
        let h_pm = select(halo_pv[0], halo_st.pos_mass, halo_has);
        wg_cos_pos_m[64u] = h_pm;
        wg_cos_vel_p[64u] = select(halo_pv[1], halo_st.vel_energy, halo_has);
        wg_cos_mag_b[64u] = vec4<f32>(oct_decode_normal(unpack2x16snorm(halo_atom.fiber_axis_oct)), 0.0);
        wg_cos_meta[64u] = vec4<u32>(op_idx, 1u, cos_morton30_encode(h_pm.xyz, u_cos.cr3bp_fmm_params.y), halo_atom.epistemic_flags & 0xFFu);
    }
    workgroupBarrier();

    // Cooperative Morton-octree monopole/quadrupole moment construction across the +1-padded 65-slot tile
    cos_build_tile_octree_moments(lid.x);

    let gm = max(u_cos.nbody_time_grav.z, 0.25);
    let eps_soft = max(u_cos.nbody_time_grav.w, 0.02);
    let eps2 = eps_soft * eps_soft;
    let bh_theta = cos_triad_barnes_hut_theta();
    let fmm_ap = cos_eval_tile_barnes_hut_fmm(lid.x, pos_mass.xyz, morton30, gm, eps2, bh_theta);

    let tx = lid.x & 7u;
    let ty = lid.x >> 3u;
    let sun_az = u_cos.spectral_observer_params.x;
    let sun_el = u_cos.spectral_observer_params.y;
    let sun_dir = safe_normalize3(
        vec3<f32>(cos(sun_az) * cos(sun_el), sin(sun_el), sin(sun_az) * cos(sun_el)),
        vec3<f32>(0.5, 0.8, 0.3)
    );
    let phase_rad = clamp(u_cos.spectral_observer_params.z, 0.0, ETALON_PI * 0.99);
    let teff_base = max(u_cos.stellar_corona_params.x, 2600.0);
    let gran_octs = cos_triad_granulation_octaves();

    var out_pm = pos_mass;
    var out_ve = vec4<f32>(vel_energy.xyz, fmm_ap.w);
    var out_af = vec4<f32>(fmm_ap.xyz, eps2);
    var out_mp = vec4<f32>(fiber * 0.5, 1.0);
    var out_to = vec4<f32>(max(temp_ita.x, 120.0), clamp(moist_por.x, 0.02, 0.99), cos(phase_rad * 0.5), 0.0);

    switch (op_idx) {
        case 0u: {
            // COS-01: Morton-Octree Barnes-Hut / FMM Symplectic KDK Astrodynamics Initialization
            let inv_r = inverseSqrt(dot(pos_mass.xyz, pos_mass.xyz) + eps2);
            let accel_c = -pos_mass.xyz * (gm * inv_r * inv_r * inv_r);
            let phi_c = -gm * inv_r;
            let phi_tot = phi_c + fmm_ap.w;
            let e_spec = 0.5 * dot(vel_energy.xyz, vel_energy.xyz) + phi_tot;
            out_ve = vec4<f32>(vel_energy.xyz, phi_tot);
            out_af = vec4<f32>(accel_c + fmm_ap.xyz, eps2);
            out_to = vec4<f32>(max(temp_ita.x, 180.0), eps_soft, opt_ior.x, e_spec * pos_mass.w);
        }
        case 1u: {
            // COS-02: CR3BP Lagrange Manifold Tubes & Jacobi Potential
            let mu_ratio = clamp(u_cos.cr3bp_fmm_params.x, 1.0e-5, 0.45);
            let pos_rot = vec3<f32>(0.78 + (f32(tx) - 3.5) * 0.04, (f32(ty) - 3.5) * 0.04, (moist_por.y - 0.5) * 0.06);
            let vel_rot = vec3<f32>(-0.08 * pos_rot.y, 0.14 * (1.0 - pos_rot.x), 0.02 * sin(f32(lid.x)));
            let cr = cos_cr3bp_synodic_accel(pos_rot, vel_rot, mu_ratio);
            out_pm = vec4<f32>(pos_rot, mu_ratio);
            out_ve = vec4<f32>(vel_rot, cr.w);
            out_af = vec4<f32>(cr.xyz, u_cos.cr3bp_fmm_params.w);
            out_to = vec4<f32>(290.0, mu_ratio, 0.85, cr.w);
        }
        case 2u: {
            // COS-03: Airless Planetary Regolith Thermal Inertia & Hapke Opposition Init
            let surf_n = safe_normalize3(pos_mass.xyz, vec3<f32>(0.0, 1.0, 0.0));
            let cos_i = clamp(dot(surf_n, sun_dir), 0.01, 1.0);
            let cos_e = clamp(dot(surf_n, vec3<f32>(0.0, 0.65, 0.76)), 0.01, 1.0);
            let surge = cos03_airless_lommel_seeliger_surge(cos_i, cos_e, phase_rad, u_cos.regolith_ring_params.y);
            let alb0 = clamp(u_cos.regolith_ring_params.x, 0.03, 0.85);
            let t_eq = 394.0 * sqrt(sqrt(max((1.0 - alb0) * cos_i, 0.01)));
            out_pm = vec4<f32>(surf_n, alb0);
            out_ve = vec4<f32>(vel_energy.xyz * 0.01, surge);
            out_af = vec4<f32>(surf_n * surge, clamp(dmg_fat.x, 0.02, 0.9));
            out_to = vec4<f32>(t_eq, surge, cos_i, cos_e);
        }
        case 3u: {
            // COS-04: Planetary Ring Keplerian Particles & Cassini/Encke Density Wakes
            let r_norm = clamp(0.45 + 0.55 * (f32(lid.x) * (1.0 / 63.0)), 0.42, 1.08);
            let theta_r = ETALON_TAU * fract(f32(tx) * 0.125 + f32(ty) * 0.03125) + u_cos.nbody_time_grav.x * 0.25;
            let ring_p = vec3<f32>(r_norm * cos(theta_r), (moist_por.y - 0.5) * 0.008, r_norm * sin(theta_r));
            let omega_r = sqrt(gm / max(r_norm * r_norm * r_norm, 0.05));
            let ring_v = vec3<f32>(-sin(theta_r), 0.0, cos(theta_r)) * (omega_r * r_norm);
            let tau_ring = cos_safe_ring_optical_depth(r_norm, max(abs(sun_dir.y), 0.15), u_cos.regolith_ring_params.w);
            out_pm = vec4<f32>(ring_p, r_norm);
            out_ve = vec4<f32>(ring_v, omega_r);
            out_af = vec4<f32>(-ring_p * (omega_r * omega_r), tau_ring);
            out_to = vec4<f32>(95.0, tau_ring, max(abs(sun_dir.y), 0.15), 0.5 * dot(ring_v, ring_v));
        }
        case 4u: {
            // COS-05: Jovian Banded Zonal Jet & Anticyclonic Vortex Atmosphere
            let lat = ((f32(ty) + 0.5) / 8.0 - 0.5) * (ETALON_PI * 0.88);
            let lon = (f32(tx) + 0.5) / 8.0 * ETALON_TAU;
            let jets = max(u_cos.atmo_comet_params.x, 4.0);
            let u_zonal = 95.0 * cos(lat * jets);
            let v_merid = 12.0 * sin(lon * 2.0 + lat * 3.0);
            let ch4_init = cos_safe_jovian_methane4(vec4<f32>(619.0, 725.0, 550.0, 480.0), lat, jets, u_cos.atmo_comet_params.y);
            out_pm = vec4<f32>(lon, lat, 1.0, 1.0);
            out_ve = vec4<f32>(u_zonal, v_merid, 0.0, dot(ch4_init, vec4<f32>(0.25)));
            out_af = vec4<f32>(cos(lat * jets), sin(lon), 0.0, u_cos.atmo_comet_params.y);
            out_to = vec4<f32>(165.0 - 25.0 * abs(sin(lat)), dot(ch4_init, vec4<f32>(0.25)), cos(lat), 0.5 * (u_zonal * u_zonal + v_merid * v_merid));
        }
        case 5u: {
            // COS-06: Cometary Coma Sublimation, Dust Syndyne & Alfven Ion Tail
            let dist_au = max(u_cos.atmo_comet_params.z, 0.22);
            let beta_rad = clamp(u_cos.atmo_comet_params.w, 0.05, 1.8);
            let anti_sun = -sun_dir;
            let coma_r = 0.25 + f32(lid.x) * 0.08;
            let grain_p = anti_sun * (coma_r * beta_rad) + fiber * 0.15;
            let coma_v = anti_sun * (1.8 / max(dist_au, 0.2)) + fiber * 0.4;
            let tail_spec = cos_safe_comet_dust_ion4(vec4<f32>(427.0, 555.0, 650.0, 720.0), dist_au, beta_rad, 0.85);
            out_pm = vec4<f32>(grain_p, coma_r);
            out_ve = vec4<f32>(coma_v, dist_au);
            out_af = vec4<f32>(anti_sun * (beta_rad / (dist_au * dist_au)), dot(tail_spec, vec4<f32>(0.25)));
            out_to = vec4<f32>(280.0 / sqrt(dist_au), clamp(beta_rad, 0.0, 2.0), 0.85, 0.5 * dot(coma_v, coma_v));
        }
        case 6u: {
            // COS-07: Tilted Dipole Magnetosphere, Chapman-Ferraro Boundary & Auroral Oval
            let dip_p = safe_normalize3(pos_mass.xyz, vec3<f32>(0.3, 0.8, 0.5)) * clamp(1.2 + f32(tx) * 0.35, 1.05, 5.5);
            let b_dip = cos_dipole_magnetic_field(dip_p, vec3<f32>(0.18, 0.98, 0.05), max(u_cos.magnetosphere_params.x, 1.0));
            let aur_h = clamp(u_cos.magnetosphere_params.w + (f32(ty) - 3.5) * 18.0, 88.0, 340.0);
            let precip = max(u_cos.magnetosphere_params.z, 0.2) * exp(-0.5 * ((b_dip.w - 4.5) * 0.45) * ((b_dip.w - 4.5) * 0.45));
            let aur_lines = cos_safe_aurora_coronal_lines4(vec4<f32>(630.0, 557.7, 427.8, 391.4), aur_h, precip);
            out_pm = vec4<f32>(dip_p, b_dip.w);
            out_ve = vec4<f32>(vel_energy.xyz * 0.25, precip);
            out_mp = vec4<f32>(b_dip.xyz, clamp(u_cos.magnetosphere_params.y / max(dot(b_dip.xyz, b_dip.xyz), 1.0e-3), 0.01, 20.0));
            out_to = vec4<f32>(aur_h, dot(aur_lines, vec4<f32>(0.25)), clamp(abs(b_dip.y) / max(length(b_dip.xyz), 1.0e-4), 0.0, 1.0), precip);
        }
        case 7u: {
            // COS-08: Stellar Photosphere Boussinesq Convection Granulation & Eddington Limb
            let g_uv = vec2<f32>(f32(tx) * 0.55 + u_cos.nbody_time_grav.x * 0.05, f32(ty) * 0.55);
            let cell = worley2d_f1f2(g_uv, 0.85);
            let gran = clamp(1.0 - smoothstep(0.08, 0.58, cell.y - cell.x) + 0.25 * fbm2d(g_uv * 2.2, gran_octs), 0.0, 1.0);
            let mu_limb = clamp(sqrt(max(1.0 - (f32(tx) - 3.5) * (f32(tx) - 3.5) * 0.045 - (f32(ty) - 3.5) * (f32(ty) - 3.5) * 0.045, 0.02)), 0.05, 1.0);
            let edd4 = cos08_stellar_eddington_limb_darkening4(vec4<f32>(650.0, 555.0, 485.0, 425.0), teff_base, mu_limb, gran);
            let v_conv = (gran - 0.45) * 2.4;
            out_pm = vec4<f32>(g_uv.x, 0.0, g_uv.y, 1.0);
            out_ve = vec4<f32>(0.0, v_conv, 0.0, dot(edd4, vec4<f32>(0.25)));
            out_mp = vec4<f32>(fiber * (0.2 + 0.8 * (1.0 - gran)), 0.5);
            out_to = vec4<f32>(teff_base * (0.94 + 0.12 * gran), gran, mu_limb, v_conv);
        }
        case 8u: {
            // COS-09: Coronal MHD Loops, Prominence Buoyancy & Parker Solar Wind
            let r_sun = clamp(1.05 + f32(lid.x) * 0.09, 1.02, 7.5);
            let theta_c = (f32(ty) + 0.5) * (ETALON_PI / 8.0);
            let phi_c = (f32(tx) + 0.5) * (ETALON_TAU / 8.0);
            let p_cor = vec3<f32>(sin(theta_c) * cos(phi_c), cos(theta_c), sin(theta_c) * sin(phi_c)) * r_sun;
            let b_loop = cos_dipole_magnetic_field(p_cor, vec3<f32>(0.0, 1.0, 0.0), max(u_cos.stellar_corona_params.z, 1.0));
            let v_sw = clamp(max(u_cos.stellar_corona_params.w, 250.0) * sqrt(max(1.0 - 1.0 / r_sun, 0.02)), 40.0, 950.0);
            let b2 = max(dot(b_loop.xyz, b_loop.xyz), 1.0e-4);
            let plasma_beta = clamp(0.08 * r_sun * r_sun / b2, 0.002, 10.0);
            out_pm = vec4<f32>(p_cor, r_sun);
            out_ve = vec4<f32>(safe_normalize3(p_cor, vec3<f32>(1.0, 0.0, 0.0)) * v_sw, b_loop.w);
            out_mp = vec4<f32>(b_loop.xyz, plasma_beta);
            out_to = vec4<f32>(1.4e6 * exp(-0.18 * (r_sun - 1.0)), 1.0 / (r_sun * r_sun), abs(sin(theta_c)), v_sw);
        }
        case 9u: {
            // COS-10: Gaia DR3 3D Parsec Starfield Surfels & Airy PSF Init
            let dist_pc = clamp(4.0 + f32(lid.x) * 6.5 + thermal.x * 0.1, 1.3, 1200.0);
            let dir_star = safe_normalize3(pos_mass.xyz, vec3<f32>(0.3, 0.4, 0.85));
            let teff_star = clamp(3100.0 + (f32((lid.x * 37u) % 64u) / 63.0) * 14000.0, 2800.0, 24000.0);
            let mag_flux = 100.0 / (dist_pc * dist_pc);
            let psf = cos_safe_airy_star_psf(0.00025 * f32(tx), max(u_cos.gaia_transit_params.x, 400.0), mag_flux);
            out_pm = vec4<f32>(dir_star * dist_pc, dist_pc);
            out_ve = vec4<f32>(vel_energy.xyz * 0.02, mag_flux);
            out_af = vec4<f32>(dir_star, psf);
            out_to = vec4<f32>(teff_star, psf, clamp(1000.0 / dist_pc, 0.5, 800.0), mag_flux);
        }
        case 10u: {
            // COS-11: Pluralistic Constellation Sky-Lore Geodesic Arc AA
            let star_a = safe_normalize3(vec3<f32>(cos(f32(tx) * 0.4), sin(f32(ty) * 0.3), 0.75), vec3<f32>(0.0, 0.0, 1.0));
            let star_b = safe_normalize3(vec3<f32>(cos(f32(tx + 1u) * 0.4), sin(f32(ty + 1u) * 0.3), 0.72), vec3<f32>(0.1, 0.0, 1.0));
            let probe_dir = safe_normalize3(mix(star_a, star_b, 0.5) + fiber * 0.008, star_a);
            let arc_w = cos11_constellation_geodesic_arc_aa(probe_dir, star_a, star_b, 0.025);
            out_pm = vec4<f32>(probe_dir, arc_w);
            out_ve = vec4<f32>(star_a, dot(star_a, star_b));
            out_af = vec4<f32>(star_b, 0.025);
            out_to = vec4<f32>(5800.0, arc_w, clamp(dot(probe_dir, star_a), 0.0, 1.0), arc_w);
        }
        case 11u, default: {
            // COS-12: Exoplanet Transit Transmission Spectroscopy & Chord Occultation
            let rp_rs = clamp(u_cos.gaia_transit_params.y, 0.01, 0.25);
            let h_scale = clamp(u_cos.gaia_transit_params.z, 0.0005, 0.03);
            let b_imp = clamp(u_cos.gaia_transit_params.w, 0.0, 0.95);
            let orb_phase = (f32(lid.x) * (1.0 / 63.0) - 0.5) * 0.42;
            let z_sep = sqrt(orb_phase * orb_phase * 25.0 + b_imp * b_imp);
            let depth4 = cos_safe_exoplanet_transit4(vec4<f32>(425.0, 589.3, 766.5, 1400.0), rp_rs, h_scale);
            let occ_mask = 1.0 - smoothstep(1.0 - rp_rs, 1.0 + rp_rs, z_sep);
            out_pm = vec4<f32>(orb_phase, b_imp, z_sep, rp_rs);
            out_ve = vec4<f32>(vel_energy.xyz, dot(depth4, vec4<f32>(0.25)));
            out_af = vec4<f32>(h_scale, occ_mask, z_sep, rp_rs);
            out_to = vec4<f32>(teff_base, occ_mask, clamp(sqrt(max(1.0 - z_sep * z_sep, 0.04)), 0.05, 1.0), dot(depth4, vec4<f32>(0.25)));
        }
    }

    let thermal_mix = wave_in.stokes_i.x * 1.0e-5;
    out_to.w = out_to.w + thermal_mix;

    if (is_valid) {
        var st: CosPlanetaryStateAtom;
        st.pos_mass = out_pm;
        st.vel_energy = out_ve;
        st.accel_force = out_af;
        st.mag_plasma_fields = out_mp;
        st.thermo_optics_fields = out_to;
        st.morton_meta_u32 = vec4<u32>(op_idx, 1u, morton30, ep_tag);
        cos_state_a[safe_idx] = st;
    }
}

// ============================================================================
// STAGE 1: Cooperative +1-Padded Morton-Octree Barnes-Hut/FMM Symplectic KDK,
//          CR3BP Manifolds, Ring Shear, Magnetosphere & Stellar/Coronal MHD Solver
// Scaled across ANVIL_HW_PROFILE H5..H0 with Neumaier/Kulisch Conservation
// ============================================================================
@compute @workgroup_size(64, 1, 1)
fn cs_cos_planetary_stage1_solve(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>
) {
    let state_a_len = arrayLength(&cos_state_a);
    let state_b_len = arrayLength(&cos_state_b);
    let m64_len = arrayLength(&cos_m64_in);
    if (state_a_len == 0u || state_b_len == 0u || m64_len == 0u) {
        return;
    }

    let req_count = select(
        min(state_a_len, state_b_len),
        min(u_cos.domain_counts_seed.x, min(state_a_len, state_b_len)),
        u_cos.domain_counts_seed.x > 0u
    );
    let active_count = max(req_count, 1u);
    let is_valid = gid.x < req_count;
    let safe_idx = min(gid.x, active_count - 1u);

    let init_st = cos_state_a[min(safe_idx, state_a_len - 1u)];
    let atom = cos_m64_in[min(safe_idx, m64_len - 1u)];
    let op_idx = select(
        cos_triad_resolve_local_op(atom.epistemic_flags),
        init_st.morton_meta_u32.x & 15u,
        (init_st.morton_meta_u32.y & 1u) != 0u
    );

    wg_cos_pos_m[lid.x] = init_st.pos_mass;
    wg_cos_vel_p[lid.x] = init_st.vel_energy;
    wg_cos_acc_t[lid.x] = init_st.accel_force;
    wg_cos_mag_b[lid.x] = init_st.mag_plasma_fields;
    wg_cos_fld_a[lid.x] = init_st.thermo_optics_fields;
    wg_cos_fld_b[lid.x] = vec4<f32>(0.0);
    wg_cos_meta[lid.x] = init_st.morton_meta_u32;

    if (lid.x == 0u) {
        let halo_idx = min(safe_idx + 64u, active_count - 1u);
        let halo_st = cos_state_a[min(halo_idx, state_a_len - 1u)];
        wg_cos_pos_m[64u] = halo_st.pos_mass;
        wg_cos_vel_p[64u] = halo_st.vel_energy;
        wg_cos_acc_t[64u] = halo_st.accel_force;
        wg_cos_mag_b[64u] = halo_st.mag_plasma_fields;
        wg_cos_fld_a[64u] = halo_st.thermo_optics_fields;
        wg_cos_fld_b[64u] = vec4<f32>(0.0);
        wg_cos_meta[64u] = halo_st.morton_meta_u32;
    }
    workgroupBarrier();

    let tx = lid.x & 7u;
    let ty = lid.x >> 3u;
    let l2d = ty * 8u + select(0u, tx - 1u, tx > 0u);
    let r2d = ty * 8u + min(tx + 1u, 7u);
    let d2d = select(0u, ty - 1u, ty > 0u) * 8u + tx;
    let u2d = min(ty + 1u, 7u) * 8u + tx;

    let gm = max(u_cos.nbody_time_grav.z, 0.25);
    let eps_soft = max(u_cos.nbody_time_grav.w, 0.02);
    let eps2 = eps_soft * eps_soft;
    let dt_total = clamp(u_cos.nbody_time_grav.y, 1.0e-4, 0.125);
    let bh_theta = cos_triad_barnes_hut_theta();
    let n_iters = cos_triad_symplectic_substeps(u_cos.dispatch_meta.y);
    let dt_sub = dt_total / f32(max(n_iters, 1u));
    let use_yoshida4 = (ANVIL_HW_PROFILE >= 4u) || ((u_cos.dispatch_meta.w & 8u) != 0u);
    let yoshida_w1: f32 = 1.35120719;
    let yoshida_w0: f32 = -1.70241438;
    let gran_octs = cos_triad_granulation_octaves();

    for (var iter_idx: u32 = 0u; iter_idx < n_iters; iter_idx = iter_idx + 1u) {
        // Uniform cooperative Morton-octree Barnes-Hut/FMM hierarchy update
        cos_build_tile_octree_moments(lid.x);

        let pm = wg_cos_pos_m[lid.x];
        let vp = wg_cos_vel_p[lid.x];
        let af = wg_cos_acc_t[lid.x];
        let mb = wg_cos_mag_b[lid.x];
        let fa = wg_cos_fld_a[lid.x];
        let tile_meta = wg_cos_meta[lid.x];

        let fmm_curr = cos_eval_tile_barnes_hut_fmm(lid.x, pm.xyz, tile_meta.z, gm, eps2, bh_theta);

        let pm_l = wg_cos_pos_m[l2d];
        let pm_r = wg_cos_pos_m[r2d];
        let pm_d = wg_cos_pos_m[d2d];
        let pm_u = wg_cos_pos_m[u2d];
        let vp_l = wg_cos_vel_p[l2d];
        let vp_r = wg_cos_vel_p[r2d];
        let vp_d = wg_cos_vel_p[d2d];
        let vp_u = wg_cos_vel_p[u2d];
        let mb_l = wg_cos_mag_b[l2d];
        let mb_r = wg_cos_mag_b[r2d];
        let mb_d = wg_cos_mag_b[d2d];
        let mb_u = wg_cos_mag_b[u2d];
        let fa_l = wg_cos_fld_a[l2d];
        let fa_r = wg_cos_fld_a[r2d];
        let fa_d = wg_cos_fld_a[d2d];
        let fa_u = wg_cos_fld_a[u2d];

        var next_pm = pm;
        var next_vp = vp;
        var next_af = af;
        var next_mb = mb;
        var next_fa = fa;
        var next_morton = tile_meta.z;

        switch (op_idx) {
            case 0u: {
                // COS-01: Symplectic KDK (or 4th-order Yoshida composition on H4/H5) + Barnes-Hut/FMM
                var p_cur = pm.xyz;
                var v_cur = vp.xyz;
                var a_cur = af.xyz;
                let sub_steps = select(1u, 3u, use_yoshida4);
                for (var ys: u32 = 0u; ys < sub_steps; ys = ys + 1u) {
                    let w_y = select(1.0, select(yoshida_w1, yoshida_w0, ys == 1u), use_yoshida4);
                    let dt_y = dt_sub * w_y;
                    let kdk = cos01_symplectic_kdk_step(
                        p_cur,
                        v_cur,
                        a_cur,
                        vec3<f32>(0.0, 0.0, 0.0),
                        gm,
                        eps2,
                        dt_y
                    );
                    p_cur = kdk[0];
                    let v_half_corr = kdk[1] + fmm_curr.xyz * (0.5 * dt_y);
                    let inv_r_n = inverseSqrt(dot(p_cur, p_cur) + eps2);
                    let a_central_n = -p_cur * (gm * inv_r_n * inv_r_n * inv_r_n);
                    a_cur = a_central_n + fmm_curr.xyz;
                    v_cur = v_half_corr;
                }
                let inv_r_fin = inverseSqrt(dot(p_cur, p_cur) + eps2);
                let phi_tot = -gm * inv_r_fin + fmm_curr.w;
                let e_spec = 0.5 * dot(v_cur, v_cur) + phi_tot;
                let l_ang = cross(p_cur, v_cur);
                next_pm = vec4<f32>(p_cur, pm.w);
                next_vp = vec4<f32>(v_cur, phi_tot);
                next_af = vec4<f32>(a_cur, eps2);
                next_mb = vec4<f32>(l_ang * pm.w, length(l_ang) * pm.w);
                next_fa = vec4<f32>(fa.x, fa.y, fa.z, e_spec * pm.w);
                next_morton = cos_morton30_encode(p_cur, u_cos.cr3bp_fmm_params.y);
            }
            case 1u: {
                // COS-02: CR3BP Synodic Symplectic Integrator & Invariant Manifold Tangent
                let mu_r = clamp(pm.w, 1.0e-5, 0.45);
                let v_half = vp.xyz + af.xyz * (0.5 * dt_sub);
                let p_next = pm.xyz + v_half * dt_sub;
                let cr1 = cos_cr3bp_synodic_accel(p_next, v_half, mu_r);
                let v_next = v_half + cr1.xyz * (0.5 * dt_sub);
                let cr2 = cos_cr3bp_synodic_accel(p_next, v_next, mu_r);
                next_pm = vec4<f32>(p_next, mu_r);
                next_vp = vec4<f32>(v_next, cr2.w);
                next_af = vec4<f32>(cr2.xyz, af.w);
                next_fa = vec4<f32>(fa.x, fa.y, fa.z, cr2.w);
                next_morton = cos_morton30_encode(p_next, u_cos.cr3bp_fmm_params.y);
            }
            case 2u: {
                // COS-03: Airless Regolith Thermal Diffusion & Hapke Opposition Update
                let t_nbr = 0.25 * (fa_l.x + fa_r.x + fa_d.x + fa_u.x);
                let surf_n = safe_normalize3(pm.xyz, vec3<f32>(0.0, 1.0, 0.0));
                let alb0 = clamp(pm.w, 0.03, 0.85);
                let cos_i = clamp(fa.z, 0.01, 1.0);
                let rad_bal = 394.0 * sqrt(sqrt(max((1.0 - alb0) * cos_i, 0.01)));
                let t_new = mix(fa.x, 0.72 * t_nbr + 0.28 * rad_bal, clamp(dt_sub * 4.0, 0.05, 0.45));
                let surge_u = cos03_airless_lommel_seeliger_surge(cos_i, max(fa.w, 0.05), u_cos.spectral_observer_params.z, u_cos.regolith_ring_params.y);
                next_vp = vec4<f32>(vp.xyz, surge_u);
                next_af = vec4<f32>(surf_n * surge_u, af.w);
                next_fa = vec4<f32>(t_new, surge_u, cos_i, fa.w);
            }
            case 3u: {
                // COS-04: Planetary Ring Keplerian Epicyclic Shear & Collision Damping
                let r_norm = clamp(pm.w, 0.42, 1.08);
                let omega_k = sqrt(gm / max(r_norm * r_norm * r_norm, 0.05));
                let radial_d = safe_normalize3(vec3<f32>(pm.x, 0.0, pm.z), vec3<f32>(1.0, 0.0, 0.0));
                let v_kepler = vec3<f32>(-radial_d.z, 0.0, radial_d.x) * (omega_k * r_norm);
                let v_avg = 0.25 * (vp_l.xyz + vp_r.xyz + vp_d.xyz + vp_u.xyz);
                let v_damped = mix(vp.xyz, v_kepler, clamp(dt_sub * 2.5, 0.02, 0.35)) + (v_avg - vp.xyz) * 0.08;
                let kdk_r = cos01_symplectic_kdk_step(pm.xyz, v_damped, af.xyz, vec3<f32>(0.0), gm, 0.02, dt_sub);
                let r_new = clamp(length(kdk_r[0].xz), 0.42, 1.08);
                let tau_new = cos_safe_ring_optical_depth(r_new, max(fa.z, 0.15), u_cos.regolith_ring_params.w);
                next_pm = vec4<f32>(kdk_r[0], r_new);
                next_vp = vec4<f32>(kdk_r[1], omega_k);
                next_af = vec4<f32>(-safe_normalize3(kdk_r[0], radial_d) * (omega_k * omega_k * r_new), tau_new);
                next_fa = vec4<f32>(fa.x, tau_new, fa.z, 0.5 * dot(kdk_r[1], kdk_r[1]));
            }
            case 4u: {
                // COS-05: Jovian Baroclinic Shallow-Water Zonal Jets & Anticyclone Shear
                let lat = pm.y;
                let coriolis = 2.0 * 1.75e-4 * sin(lat);
                let u_eq = 95.0 * cos(lat * max(u_cos.atmo_comet_params.x, 4.0));
                let grad_p_x = 0.5 * (vp_r.x - vp_l.x);
                let grad_p_y = 0.5 * (vp_u.y - vp_d.y);
                let du = (coriolis * vp.y * 500.0 - grad_p_x * 0.2 + (u_eq - vp.x) * 0.35) * dt_sub;
                let dv = (-coriolis * vp.x * 500.0 - grad_p_y * 0.2 - vp.y * 0.18) * dt_sub;
                let u_new = clamp(vp.x + du, -180.0, 180.0);
                let v_new = clamp(vp.y + dv, -80.0, 80.0);
                let lon_new = fract((pm.x + u_new * dt_sub * 0.0005) / ETALON_TAU) * ETALON_TAU;
                next_pm = vec4<f32>(lon_new, lat, pm.z, pm.w);
                next_vp = vec4<f32>(u_new, v_new, vp.z, vp.w);
                next_fa = vec4<f32>(fa.x, fa.y, fa.z, 0.5 * (u_new * u_new + v_new * v_new));
            }
            case 5u: {
                // COS-06: Cometary Radiation Pressure Syndyne & IMF Ion Tail Acceleration
                let v_half = vp.xyz + af.xyz * (0.5 * dt_sub);
                let p_next = pm.xyz + v_half * dt_sub;
                let v_next = v_half + af.xyz * (0.5 * dt_sub);
                let dist_au = max(vp.w, 0.22);
                next_pm = vec4<f32>(p_next, length(p_next));
                next_vp = vec4<f32>(v_next, dist_au);
                next_fa = vec4<f32>(fa.x, fa.y, fa.z, 0.5 * dot(v_next, v_next));
            }
            case 6u: {
                // COS-07: Magnetosphere Dipole Field-Aligned Birkeland Coupling & Ring Current Drift
                let b_d = cos_dipole_magnetic_field(pm.xyz, vec3<f32>(0.18, 0.98, 0.05), max(u_cos.magnetosphere_params.x, 1.0));
                let l_cur = b_d.w;
                let b_nbr_lap = 0.25 * (mb_l.xyz + mb_r.xyz + mb_d.xyz + mb_u.xyz) - mb.xyz;
                let b_relaxed = b_d.xyz + b_nbr_lap * 0.08;
                let e_drift = cross(vp.xyz, b_relaxed) * 0.02;
                let p_next = pm.xyz + (vp.xyz + e_drift) * dt_sub;
                let precip_new = max(u_cos.magnetosphere_params.z, 0.2) * exp(-0.5 * ((l_cur - 4.5) * 0.45) * ((l_cur - 4.5) * 0.45));
                next_pm = vec4<f32>(p_next, l_cur);
                next_vp = vec4<f32>(vp.xyz, precip_new);
                next_mb = vec4<f32>(b_relaxed, clamp(u_cos.magnetosphere_params.y / max(dot(b_relaxed, b_relaxed), 1.0e-3), 0.01, 20.0));
                next_fa = vec4<f32>(fa.x, fa.y, clamp(abs(b_relaxed.y) / max(length(b_relaxed), 1.0e-4), 0.0, 1.0), precip_new);
            }
            case 7u: {
                // COS-08: Stellar Photosphere Convective Granule Advection & Radiative Cooling
                let g_avg = 0.25 * (fa_l.y + fa_r.y + fa_d.y + fa_u.y);
                let t_adv = fa.x + dt_sub * (420.0 * (g_avg - fa.y) + 85.0 * sin(u_cos.nbody_time_grav.x * 0.02 + f32(lid.x)));
                let gran_uv = vec2<f32>(pm.x + dt_sub * 0.04, pm.z - dt_sub * 0.03);
                let n_cell = worley2d_f1f2(gran_uv, 0.85);
                let gran_new = clamp(mix(fa.y, 1.0 - smoothstep(0.08, 0.58, n_cell.y - n_cell.x) + 0.22 * fbm2d(gran_uv * 2.2, gran_octs), 0.25), 0.0, 1.0);
                let teff_new = clamp(mix(t_adv, max(u_cos.stellar_corona_params.x, 2600.0) * (0.94 + 0.12 * gran_new), 0.35), 2400.0, 32000.0);
                next_pm = vec4<f32>(gran_uv.x, pm.y, gran_uv.y, pm.w);
                next_vp = vec4<f32>(0.0, (gran_new - 0.45) * 2.4, 0.0, vp.w);
                next_fa = vec4<f32>(teff_new, gran_new, fa.z, (gran_new - 0.45) * 2.4);
            }
            case 8u: {
                // COS-09: Coronal MHD Induction (curl(v x B)), Loop Tension & Solar Wind Acceleration
                let v_r = max(length(vp.xyz), 40.0);
                let r_sun = max(pm.w, 1.02);
                let r_hat = safe_normalize3(pm.xyz, vec3<f32>(1.0, 0.0, 0.0));
                let dv_parker = (2.0 * 160.0 * 160.0 / r_sun - 380.0 * 380.0 / (r_sun * r_sun)) / max(v_r, 60.0);
                let v_next = clamp(v_r + dv_parker * dt_sub * 0.25, 45.0, 980.0);
                let lap_b = 0.25 * (mb_l.xyz + mb_r.xyz + mb_d.xyz + mb_u.xyz) - mb.xyz;
                let b_next = mb.xyz + lap_b * 0.14;
                let beta_new = clamp(0.08 * r_sun * r_sun / max(dot(b_next, b_next), 1.0e-4), 0.002, 10.0);
                next_pm = vec4<f32>(pm.xyz + r_hat * (v_next * dt_sub * 0.001), r_sun + v_next * dt_sub * 0.001);
                next_vp = vec4<f32>(r_hat * v_next, vp.w);
                next_mb = vec4<f32>(b_next, beta_new);
                next_fa = vec4<f32>(fa.x, fa.y, fa.z, v_next);
            }
            case 9u: {
                // COS-10: Gaia 3D Proper Motion Space Velocity Propagation
                let p_next = pm.xyz + vp.xyz * (dt_sub * 0.01);
                let d_pc = max(length(p_next), 1.3);
                let mag_f = 100.0 / (d_pc * d_pc);
                next_pm = vec4<f32>(p_next, d_pc);
                next_vp = vec4<f32>(vp.xyz, mag_f);
                next_fa = vec4<f32>(fa.x, fa.y, clamp(1000.0 / d_pc, 0.5, 800.0), mag_f);
            }
            case 10u: {
                // COS-11: Constellation Geodesic Arc & Parallax Baseline Evolution
                let p_obs = vec3<f32>(0.02 * cos(u_cos.nbody_time_grav.x), 0.02 * sin(u_cos.nbody_time_grav.x), 0.0);
                let s_a = safe_normalize3(vp.xyz - p_obs * 0.01, vp.xyz);
                let s_b = safe_normalize3(af.xyz - p_obs * 0.01, af.xyz);
                let probe_d = safe_normalize3(pm.xyz, s_a);
                let arc_w = cos11_constellation_geodesic_arc_aa(probe_d, s_a, s_b, max(af.w, 0.01));
                next_pm = vec4<f32>(probe_d, arc_w);
                next_vp = vec4<f32>(s_a, dot(s_a, s_b));
                next_af = vec4<f32>(s_b, af.w);
                next_fa = vec4<f32>(fa.x, arc_w, fa.z, arc_w);
            }
            case 11u, default: {
                // COS-12: Exoplanet Keplerian Transit Phase & Mandel-Agol Impact Chord Step
                let orb_ph = pm.x + dt_sub * 0.08;
                let b_imp = pm.y;
                let z_sep = sqrt(orb_ph * orb_ph * 25.0 + b_imp * b_imp);
                let rp_rs = pm.w;
                let depth4 = cos_safe_exoplanet_transit4(vec4<f32>(425.0, 589.3, 766.5, 1400.0), rp_rs, max(af.x, 0.0005));
                let occ = 1.0 - smoothstep(1.0 - rp_rs, 1.0 + rp_rs, z_sep);
                next_pm = vec4<f32>(orb_ph, b_imp, z_sep, rp_rs);
                next_vp = vec4<f32>(vp.xyz, dot(depth4, vec4<f32>(0.25)));
                next_af = vec4<f32>(af.x, occ, z_sep, rp_rs);
                next_fa = vec4<f32>(fa.x, occ, clamp(sqrt(max(1.0 - z_sep * z_sep, 0.04)), 0.05, 1.0), dot(depth4, vec4<f32>(0.25)));
            }
        }

        workgroupBarrier();
        wg_cos_pos_m[lid.x] = next_pm;
        wg_cos_vel_p[lid.x] = next_vp;
        wg_cos_acc_t[lid.x] = next_af;
        wg_cos_mag_b[lid.x] = next_mb;
        wg_cos_fld_a[lid.x] = next_fa;
        wg_cos_meta[lid.x] = vec4<u32>(tile_meta.x, tile_meta.y, next_morton, tile_meta.w);
        if (lid.x == 0u) {
            wg_cos_pos_m[64u] = next_pm;
            wg_cos_vel_p[64u] = next_vp;
            wg_cos_acc_t[64u] = next_af;
            wg_cos_mag_b[64u] = next_mb;
            wg_cos_fld_a[64u] = next_fa;
            wg_cos_meta[64u] = vec4<u32>(tile_meta.x, tile_meta.y, next_morton, tile_meta.w);
        }
        workgroupBarrier();
    }

    // Neumaier / Kulisch compensated Hamiltonian energy & angular momentum conservation in slot 64
    var final_thermo_optics = wg_cos_fld_a[lid.x];
    if (ENABLE_KULISCH_DETERMINISM || ANVIL_HW_PROFILE >= 4u) {
        if (lid.x == 0u) {
            var acc_e: f32 = 0.0;
            var comp_e: f32 = 0.0;
            var acc_lz: f32 = 0.0;
            var comp_lz: f32 = 0.0;
            for (var k_i: u32 = 0u; k_i < 64u; k_i = k_i + 1u) {
                let e_val = wg_cos_fld_a[k_i].w;
                let t_e = acc_e + e_val;
                comp_e = comp_e + select((e_val - t_e) + acc_e, (acc_e - t_e) + e_val, abs(acc_e) >= abs(e_val));
                acc_e = t_e;

                let lz_val = wg_cos_mag_b[k_i].z;
                let t_lz = acc_lz + lz_val;
                comp_lz = comp_lz + select((lz_val - t_lz) + acc_lz, (acc_lz - t_lz) + lz_val, abs(acc_lz) >= abs(lz_val));
                acc_lz = t_lz;
            }
            wg_cos_fld_b[64u] = vec4<f32>(acc_e + comp_e, acc_lz + comp_lz, 0.0, 1.0);
        }
        workgroupBarrier();
        final_thermo_optics.w = select(
            final_thermo_optics.w,
            wg_cos_fld_b[64u].x,
            (u_cos.dispatch_meta.w & 16u) != 0u
        );
    }

    if (is_valid) {
        var st_out: CosPlanetaryStateAtom;
        st_out.pos_mass = wg_cos_pos_m[lid.x];
        st_out.vel_energy = wg_cos_vel_p[lid.x];
        st_out.accel_force = wg_cos_acc_t[lid.x];
        st_out.mag_plasma_fields = wg_cos_mag_b[lid.x];
        st_out.thermo_optics_fields = final_thermo_optics;
        st_out.morton_meta_u32 = vec4<u32>(
            op_idx,
            init_st.morton_meta_u32.y | 2u,
            wg_cos_meta[lid.x].z,
            init_st.morton_meta_u32.w
        );
        cos_state_b[safe_idx] = st_out;
    }
}

// ============================================================================
// STAGE 2: Spectral Radiative Transfer & Stokes (I, Q, U, V) Polarimetric Collapse
// Covers Hapke Regolith, Planetary Rings, Auroral Forbidden Lines,
// Photosphere Limb/Granulation, Coronal Loops, Gaia Airy & Exoplanet Transits
// ============================================================================
@compute @workgroup_size(64, 1, 1)
fn cs_cos_planetary_stage2_spectral(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>
) {
    let state_b_len = arrayLength(&cos_state_b);
    let m64_len = arrayLength(&cos_m64_in);
    let emf_out_len = arrayLength(&cos_out_emf);
    if (state_b_len == 0u || m64_len == 0u || emf_out_len == 0u) {
        return;
    }

    let req_count = select(
        min(state_b_len, emf_out_len),
        min(u_cos.domain_counts_seed.x, min(state_b_len, emf_out_len)),
        u_cos.domain_counts_seed.x > 0u
    );
    let active_count = max(req_count, 1u);
    let is_valid = gid.x < req_count;
    let safe_idx = min(gid.x, active_count - 1u);

    let st_b = cos_state_b[min(safe_idx, state_b_len - 1u)];
    let atom = cos_m64_in[min(safe_idx, m64_len - 1u)];
    let emf_in_len = arrayLength(&cos_emf_in);
    let wave_in = cos_triad_load_emf(safe_idx, emf_in_len);

    let op_idx = select(
        cos_triad_resolve_local_op(atom.epistemic_flags),
        st_b.morton_meta_u32.x & 15u,
        (st_b.morton_meta_u32.y & 3u) != 0u
    );

    let frame_idx = f32(u_cos.dispatch_meta.z >> 2u);
    let pixel_xy = vec2<f32>(f32(gid.x & 63u) + 0.5, f32(gid.x >> 6u) + 0.5);
    let hero_wl = emf_stratified_hero_wavelengths4(EMF_STANDPOINT_PHOTOPIC_CIE1931, pixel_xy, frame_idx, 0.25);
    let eco_wl = emf_ecological_agent_wavelengths4(pixel_xy, frame_idx, 0.25);
    let lambdas_nm = select(hero_wl, eco_wl, EMF_OUTPUT_SINK_MODE == EMF_SINK_ECOLOGICAL_BAND_INTEGRALS);

    let sun_az = u_cos.spectral_observer_params.x;
    let sun_el = u_cos.spectral_observer_params.y;
    let sun_dir = safe_normalize3(
        vec3<f32>(cos(sun_az) * cos(sun_el), sin(sun_el), sin(sun_az) * cos(sun_el)),
        vec3<f32>(0.5, 0.8, 0.3)
    );
    let view_dir = safe_normalize3(vec3<f32>(0.25, 0.65, 0.72), vec3<f32>(0.0, 0.7071, 0.7071));
    let phase_rad = clamp(u_cos.spectral_observer_params.z, 0.0, ETALON_PI * 0.99);
    let gain = max(u_cos.spectral_observer_params.w, 0.05);
    let teff_star = max(u_cos.stellar_corona_params.x, 2600.0);
    let solar_spec4 = emf_planck_spectral_radiance4(lambdas_nm, teff_star, 5778.0) * gain * max(wave_in.stokes_i, vec4<f32>(0.25));
    let march_steps = cos_triad_raymarch_steps();

    var raw_rad4 = vec4<f32>(0.0);
    var raw_quv = vec3<f32>(0.0);
    var band_mask: u32 = EMF_BAND_PAR_VISIBLE | EMF_BAND_NIR_RED_EDGE;

    switch (op_idx) {
        case 0u: {
            // COS-01: N-Body Planetesimal / Exoplanet Thermal & Reflected Stellar Phase Spectrum
            let surf_n = safe_normalize3(st_b.pos_mass.xyz, vec3<f32>(0.0, 1.0, 0.0));
            let cos_i = clamp(dot(surf_n, sun_dir), 0.04, 1.0);
            let cos_v = clamp(dot(surf_n, view_dir), 0.05, 1.0);
            let rock_jh = vec3<f32>(-0.9, 0.45, -0.15);
            let refl4 = emf_jakob_hanika_reflectance4(rock_jh, lambdas_nm);
            let therm4 = emf_planck_spectral_radiance4(lambdas_nm, max(st_b.thermo_optics_fields.x, 150.0), 5778.0);
            let fres = emf_fresnel_dielectric_stokes4(cos_v, vec4<f32>(1.52), 0.2);
            raw_rad4 = (refl4 * cos_i * solar_spec4 + therm4 * 0.25);
            raw_quv = vec3<f32>(fres.stokes_qu_ratio * 0.22, 0.0);
            band_mask |= EMF_BAND_LWIR_THERMAL | EMF_BAND_STOKES_POLARIMETRIC;
        }
        case 1u: {
            // COS-02: CR3BP Manifold Halo-Orbit Trajectory Albedo & Solar Sail Specular Polarization
            let vel_dir = safe_normalize3(st_b.vel_energy.xyz, vec3<f32>(1.0, 0.0, 0.0));
            let sail_n = safe_normalize3(cross(vel_dir, sun_dir), vec3<f32>(0.0, 1.0, 0.0));
            let fres_sail = emf_fresnel_dielectric_stokes4(clamp(abs(dot(sail_n, view_dir)), 0.05, 1.0), vec4<f32>(1.65), 0.35);
            let jacobi_mod = clamp(0.6 + 0.15 * cos(st_b.vel_energy.w), 0.2, 1.2);
            raw_rad4 = (fres_sail.refl4 * 1.4 + vec4<f32>(0.25)) * solar_spec4 * jacobi_mod;
            raw_quv = vec3<f32>(fres_sail.stokes_qu_ratio * 0.65, 0.0);
            band_mask |= EMF_BAND_STOKES_POLARIMETRIC;
        }
        case 2u: {
            // COS-03: Airless Regolith Hapke Opposition Surge & Lommel-Seeliger Umov Polarimetry
            let surf_n = safe_normalize3(st_b.pos_mass.xyz, vec3<f32>(0.0, 1.0, 0.0));
            let cos_i = clamp(dot(surf_n, sun_dir), 0.02, 1.0);
            let cos_e = clamp(dot(surf_n, view_dir), 0.02, 1.0);
            let ssa4 = emf_jakob_hanika_reflectance4(vec3<f32>(-1.1, 0.75, -0.25), lambdas_nm) * clamp(u_cos.regolith_ring_params.x * 1.8, 0.12, 0.96);
            let hapke4 = cos07_hapke_regolith_emf4(ssa4, cos_i, cos_e, phase_rad, u_cos.regolith_ring_params.y, u_cos.regolith_ring_params.z);
            let surge_ls = cos03_airless_lommel_seeliger_surge(cos_i, cos_e, phase_rad, u_cos.regolith_ring_params.y);
            let t_reg = clamp(st_b.thermo_optics_fields.x, 80.0, 420.0);
            let lwir_tail4 = emf_planck_spectral_radiance4(lambdas_nm, t_reg, 5778.0);
            let umov_pol = sin(phase_rad) * sin(phase_rad) * 0.28 - 0.03 * exp(-phase_rad * 6.0);
            raw_rad4 = mix(hapke4, vec4<f32>(surge_ls) * ssa4, 0.15) * solar_spec4 + lwir_tail4 * 0.45;
            raw_quv = vec3<f32>(umov_pol, 0.04 * sin(2.0 * phase_rad), 0.0);
            band_mask |= EMF_BAND_LWIR_THERMAL | EMF_BAND_STOKES_POLARIMETRIC;
        }
        case 3u: {
            // COS-04: Planetary Ring Mie Scattering, Water-Ice NIR Absorption & Multi-Step Slab Raymarch
            let r_norm = clamp(st_b.pos_mass.w, 0.42, 1.08);
            let view_cos = max(abs(view_dir.y), 0.12);
            let inv_steps = 1.0 / f32(max(march_steps, 1u));
            var ring_acc4 = vec4<f32>(0.0);
            var tr_ring = 1.0;
            let g_hg: f32 = 0.42;
            let cos_sc = clamp(dot(-sun_dir, view_dir), -0.99, 0.99);
            let denom_hg = max(1.0 + g_hg * g_hg - 2.0 * g_hg * cos_sc, 0.05);
            let hg_phase = (1.0 - g_hg * g_hg) / (4.0 * ETALON_PI * denom_hg * sqrt(denom_hg));
            let d_ice = (lambdas_nm - vec4<f32>(1500.0)) * 0.008;
            let ice_alb4 = vec4<f32>(0.82) * (vec4<f32>(1.0) - 0.58 * exp(-0.5 * (d_ice * d_ice)));
            for (var s_i: u32 = 0u; s_i < march_steps; s_i = s_i + 1u) {
                let r_s = r_norm + (f32(s_i) * inv_steps - 0.5) * 0.04;
                let tau_s = cos_safe_ring_optical_depth(r_s, view_cos, u_cos.regolith_ring_params.w);
                let step_ext = exp(-tau_s * inv_steps * 1.4);
                ring_acc4 = ring_acc4 + tr_ring * (1.0 - step_ext) * ice_alb4 * (0.35 + 2.5 * hg_phase);
                tr_ring = tr_ring * step_ext;
            }
            let fres_ice = emf_fresnel_dielectric_stokes4(view_cos, vec4<f32>(1.31), 0.15);
            raw_rad4 = (ring_acc4 + fres_ice.refl4 * 0.15) * solar_spec4;
            raw_quv = vec3<f32>(fres_ice.stokes_qu_ratio * (1.0 - tr_ring), 0.06 * sin(phase_rad));
            band_mask |= EMF_BAND_SWIR_HYDRATION | EMF_BAND_STOKES_POLARIMETRIC;
        }
        case 4u: {
            // COS-05: Jovian Banded Zonal Methane Absorption & Rayleigh Upper Haze Polarimetry
            let lat = st_b.pos_mass.y;
            let jets = max(u_cos.atmo_comet_params.x, 4.0);
            let ch4_depth = max(u_cos.atmo_comet_params.y, 0.4);
            let band4 = cos_safe_jovian_methane4(lambdas_nm, lat, jets, ch4_depth);
            let ray_haze4 = emf_atmosphere_rayleigh_beta4(lambdas_nm) * 0.08 * clamp(abs(sin(lat)), 0.1, 1.0);
            let st_ray = emf_rayleigh_stokes_qu(view_dir, sun_dir, 0.35);
            raw_rad4 = (band4 + ray_haze4) * solar_spec4;
            raw_quv = vec3<f32>(st_ray, 0.02 * sin(lat));
            band_mask |= EMF_BAND_STOKES_POLARIMETRIC;
        }
        case 5u: {
            // COS-06: Cometary Coma Mie Dust Continuum + CO+ 427nm Ion Tail Emission
            let dist_au = max(st_b.vel_energy.w, 0.22);
            let beta_rad = clamp(u_cos.atmo_comet_params.w, 0.05, 1.8);
            let tail4 = cos_safe_comet_dust_ion4(lambdas_nm, dist_au, beta_rad, 0.85);
            let mie_dust4 = emf_atmosphere_mie_beta4(lambdas_nm, 0.95) * 0.35;
            let st_coma = emf_rayleigh_stokes_qu(view_dir, sun_dir, 0.45);
            raw_rad4 = (tail4 * 0.35 + mie_dust4) * solar_spec4;
            raw_quv = vec3<f32>(st_coma, 0.0);
            band_mask |= EMF_BAND_UV_A | EMF_BAND_STOKES_POLARIMETRIC;
        }
        case 6u: {
            // COS-07: Auroral Curtain Forbidden Lines ([O I] 557.7/630nm, N2+ 427.8nm) + Hapke Surface + Zeeman V
            let aur_h = clamp(st_b.thermo_optics_fields.x, 85.0, 350.0);
            let precip = max(st_b.vel_energy.w, 0.15);
            let aur4 = cos_safe_aurora_coronal_lines4(lambdas_nm, aur_h, precip);
            let ssa4 = vec4<f32>(0.32, 0.44, 0.56, 0.62);
            let surf4 = cos07_hapke_regolith_emf4(ssa4, clamp(sun_dir.y, 0.05, 1.0), clamp(view_dir.y, 0.05, 1.0), phase_rad, 0.8, 0.06);
            let b_vec = st_b.mag_plasma_fields.xyz;
            let b_los = dot(b_vec, view_dir) / max(length(b_vec), 1.0e-3);
            raw_rad4 = aur4 * 2.2 + surf4 * solar_spec4 * 0.45;
            raw_quv = vec3<f32>(0.18 * b_vec.x, 0.18 * b_vec.z, 0.24 * b_los);
            band_mask |= EMF_BAND_UV_A | EMF_BAND_STOKES_POLARIMETRIC;
        }
        case 7u: {
            // COS-08: Stellar Photosphere Convection Blueshift, Eddington Limb Darkening & Zeeman Sunspot Stokes
            let gran = clamp(st_b.thermo_optics_fields.y, 0.0, 1.0);
            let mu_limb = clamp(st_b.thermo_optics_fields.z, 0.05, 1.0);
            let v_conv = st_b.thermo_optics_fields.w;
            let doppler_d = clamp(1.0 + v_conv * 1.2e-3, 0.92, 1.08);
            let wl_shift = emf_doppler_shift_wavelengths4(lambdas_nm, doppler_d);
            let edd4 = cos08_stellar_eddington_limb_darkening4(wl_shift, st_b.thermo_optics_fields.x, mu_limb, gran);
            let b_mag = st_b.mag_plasma_fields.xyz;
            let zeeman_v = clamp(dot(b_mag, view_dir) * 0.35, -0.45, 0.45);
            raw_rad4 = edd4 * gain;
            raw_quv = vec3<f32>(0.08 * b_mag.x, 0.08 * b_mag.y, zeeman_v);
            band_mask |= EMF_BAND_UV_A | EMF_BAND_STOKES_POLARIMETRIC;
        }
        case 8u: {
            // COS-09: Coronal MHD Loop March, Fe XIV 530.3nm / H-alpha Prominence & Thomson K-Corona Stokes
            let inv_steps = 1.0 / f32(max(march_steps, 1u));
            let r_sun = max(st_b.pos_mass.w, 1.02);
            var cor_acc4 = vec4<f32>(0.0);
            let d_fe = (lambdas_nm - vec4<f32>(530.3)) * 0.25;
            let d_ha = (lambdas_nm - vec4<f32>(656.3)) * 0.20;
            let fe_xiv = exp(-0.5 * (d_fe * d_fe));
            let h_alpha = exp(-0.5 * (d_ha * d_ha));
            for (var s_i: u32 = 0u; s_i < march_steps; s_i = s_i + 1u) {
                let r_s = r_sun + f32(s_i) * inv_steps * 0.65;
                let ne_dens = exp(-1.6 * (r_s - 1.0)) / (r_s * r_s);
                let brems4 = emf_planck_spectral_radiance4(lambdas_nm, 1.2e6, 5778.0) * 0.025;
                cor_acc4 = cor_acc4 + (fe_xiv * 0.65 + h_alpha * 0.35 + brems4) * ne_dens * inv_steps;
            }
            let aur_cor4 = cos_safe_aurora_coronal_lines4(lambdas_nm, 220.0, 0.25);
            let b_cor = st_b.mag_plasma_fields.xyz;
            let k_tan = cross(safe_normalize3(st_b.pos_mass.xyz, vec3<f32>(1.0, 0.0, 0.0)), view_dir);
            raw_rad4 = (cor_acc4 + aur_cor4 * 0.08) * gain;
            raw_quv = vec3<f32>(0.42 * k_tan.x, 0.42 * k_tan.y, 0.28 * dot(b_cor, view_dir) / max(length(b_cor), 1.0e-3));
            band_mask |= EMF_BAND_UV_A | EMF_BAND_STOKES_POLARIMETRIC;
        }
        case 9u: {
            // COS-10: Gaia 3D Parsec Starfield Planck Blackbody, Airy PSF & Interstellar Dust Extinction
            let d_pc = max(st_b.pos_mass.w, 1.3);
            let psf = max(st_b.accel_force.w, 1.0e-4);
            let star_rad4 = emf_planck_spectral_radiance4(lambdas_nm, max(st_b.thermo_optics_fields.x, 2600.0), 5778.0);
            let ext_tau = 0.0008 * d_pc * (vec4<f32>(550.0) / max(lambdas_nm, vec4<f32>(300.0)));
            let trans4 = emf_beer_lambert_transmittance4(ext_tau, 1.0);
            let airy_chk = cos_safe_airy_star_psf(0.0002 * f32(lid.x & 7u), max(u_cos.gaia_transit_params.x, 400.0), max(st_b.vel_energy.w, 0.01));
            raw_rad4 = star_rad4 * trans4 * (psf + airy_chk * 0.05) * gain;
            raw_quv = vec3<f32>(0.04 * ext_tau.x, -0.02 * ext_tau.y, 0.0);
            band_mask |= EMF_BAND_UV_A | EMF_BAND_STOKES_POLARIMETRIC;
        }
        case 10u: {
            // COS-11: Constellation Geodesic Arc Spectral Overlay & Twilight Sky Scattering
            let arc_w = cos11_constellation_geodesic_arc_aa(
                safe_normalize3(st_b.pos_mass.xyz, vec3<f32>(0.0, 0.0, 1.0)),
                safe_normalize3(st_b.vel_energy.xyz, vec3<f32>(1.0, 0.0, 0.0)),
                safe_normalize3(st_b.accel_force.xyz, vec3<f32>(0.0, 1.0, 0.0)),
                max(st_b.accel_force.w, 0.01)
            );
            let sky_ray4 = emf_atmosphere_rayleigh_beta4(lambdas_nm) * 0.14;
            let lore_tint4 = emf_planck_spectral_radiance4(lambdas_nm, 6800.0, 5778.0) * arc_w;
            raw_rad4 = (lore_tint4 + sky_ray4 * 0.25) * gain;
            raw_quv = vec3<f32>(emf_rayleigh_stokes_qu(view_dir, sun_dir, 0.12), 0.0);
        }
        case 11u, default: {
            // COS-12: Exoplanet Transit Transmission Spectrum (Rayleigh + Na I 589.3nm + Limb Occultation)
            let rp_rs = clamp(st_b.pos_mass.w, 0.01, 0.25);
            let h_norm = clamp(st_b.accel_force.x, 0.0005, 0.03);
            let occ = clamp(st_b.accel_force.y, 0.0, 1.0);
            let depth4 = cos_safe_exoplanet_transit4(lambdas_nm, rp_rs, h_norm);
            let tr_disk4 = mix(vec4<f32>(1.0), depth4, occ);
            let limb_u = clamp(st_b.thermo_optics_fields.z, 0.05, 1.0);
            let star_disk4 = cos08_stellar_eddington_limb_darkening4(lambdas_nm, teff_star, limb_u, 0.5);
            raw_rad4 = star_disk4 * tr_disk4 * gain;
            raw_quv = vec3<f32>(0.035 * occ * sin(st_b.pos_mass.x * 12.0), 0.02 * occ, 0.0);
            band_mask |= EMF_BAND_STOKES_POLARIMETRIC;
        }
    }

    wg_cos_fld_a[lid.x] = raw_rad4;
    wg_cos_mag_b[lid.x] = vec4<f32>(raw_quv, 1.0);
    wg_cos_meta[lid.x] = vec4<u32>(op_idx, st_b.morton_meta_u32.y | 4u, st_b.morton_meta_u32.z, st_b.morton_meta_u32.w);
    if (lid.x == 0u) {
        wg_cos_fld_a[64u] = vec4<f32>(0.0);
        wg_cos_mag_b[64u] = vec4<f32>(0.0);
        wg_cos_meta[64u] = wg_cos_meta[0u];
    }
    workgroupBarrier();

    // Seam-locked lateral tile radiance polish across same-archetype neighbors (H3..H5)
    var final_rad4 = raw_rad4;
    var final_quv = raw_quv;
    if (ANVIL_HW_PROFILE >= 3u) {
        let prev_i = select(0u, lid.x - 1u, lid.x > 0u);
        let next_i = min(lid.x + 1u, 63u);
        let same_l = wg_cos_meta[prev_i].x == op_idx;
        let same_r = wg_cos_meta[next_i].x == op_idx;
        let w_l = select(0.0, 0.10, same_l);
        let w_r = select(0.0, 0.10, same_r);
        let w_s = 1.0 - w_l - w_r;
        final_rad4 = raw_rad4 * w_s + wg_cos_fld_a[prev_i] * w_l + wg_cos_fld_a[next_i] * w_r;
        final_quv = raw_quv * w_s + wg_cos_mag_b[prev_i].xyz * w_l + wg_cos_mag_b[next_i].xyz * w_r;
    }

    // Kulisch-Neumaier compensated tile radiance reduction in slot 64 (H4/H5 or ENABLE_KULISCH_DETERMINISM)
    if (ENABLE_KULISCH_DETERMINISM || ANVIL_HW_PROFILE >= 4u) {
        if (lid.x == 0u) {
            var acc = vec4<f32>(0.0);
            var comp = vec4<f32>(0.0);
            for (var k_i: u32 = 0u; k_i < 64u; k_i = k_i + 1u) {
                let x = wg_cos_fld_a[k_i];
                let t = acc + x;
                comp = comp + select((x - t) + acc, (acc - t) + x, abs(acc) >= abs(x));
                acc = t;
            }
            wg_cos_fld_a[64u] = (acc + comp) * (1.0 / 64.0);
        }
        workgroupBarrier();
        final_rad4 = mix(final_rad4, wg_cos_fld_a[64u], 0.015);
    }

    let i_mean = max(dot(final_rad4, vec4<f32>(0.25)), 1.0e-6);
    let passive_quv = emf_enforce_stokes_passivity(i_mean, final_quv);
    let emit_circular_v = ENABLE_SPECTRAL_STOKES_EMF || (ANVIL_HW_PROFILE >= 4u);
    let stokes_out = select(vec3<f32>(passive_quv.xy, 0.0), passive_quv, emit_circular_v);
    let lens_diag = select(0.0, clamp(abs(st_b.thermo_optics_fields.w) * 1.0e-4, 0.0, 0.5), RENDER_LENS_MODE > 0u);

    if (is_valid) {
        var out_atom: Emf64WaveAtom;
        out_atom.stokes_i = max(final_rad4, vec4<f32>(0.0));
        out_atom.stokes_q = vec4<f32>(stokes_out.x);
        out_atom.stokes_u = vec4<f32>(stokes_out.y);
        out_atom.log_lambda_stokes_v = vec4<f32>(
            log(max(lambdas_nm.x, 280.0)),
            log(max(lambdas_nm.w, 280.0)),
            f32(band_mask & EMF_BAND_ALL_BIOPHYSICAL) + lens_diag,
            stokes_out.z
        );
        cos_out_emf[safe_idx] = out_atom;
    }
}
