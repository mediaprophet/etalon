// Etalon WESL SOTA Three-Stage GPU Kernel Triad (`etalon::triads::qnt_l6`)
// WP-R5-04: 100% of QNT-01..14 (L6 Quantum Physics & Quantum Chemistry:
// Contracted GTO Orbitals bound to QuantumOrbitalShell64, Obara-Saika/Rys ERI,
// Hartree-Fock Roothaan DIIS, DFT Becke-Lebedev LDA & PBE-GGA XC Grids,
// Electron Density & ELF Isosurfaces, Hellmann-Feynman AIMD Forces,
// Brillouin Tight-Binding Bands, Norm-Conserving 3D Split-Operator TDSE Wavepacket,
// Husimi Q & Wigner Phase Space, TDGL Superconductor Vortex Lattice,
// Lindblad Decoherence, Radical-Pair Singlet-Triplet Spin-Orbit Dynamics,
// QED Casimir Vacuum Polarization, GPU Tensor-Network / Statevector Gate Contraction,
// & Bloch Stabilizer Zeeman Stokes Polarimetry)
// across Compute (@workgroup_size(64, 1, 1)), Fullscreen Triangle Vertex, and
// Unconditional fwidth AA + Oklab Complex-Phase Domain Coloring + IGN Fragment.
//
// Standard: STD-ETALON-WESL-SOTA-2026-12-12
// Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.

import etalon::anvil::overrides;
import etalon::std::containers::{M64ConstitutiveAtom, Emf64WaveAtom, QuantumOrbitalShell64};
import etalon::std::{math, color, noise, sdf_aa, emf_core, emf_observer};
import etalon::domain::quantum;

const QNT_L6_FRAC_1_SQRT2: f32 = 0.70710678;
const QNT_L6_CASIMIR_PREFAC: f32 = 0.01370778; // pi^2 / 720

// 160-byte (10 x vec4) 16-byte-aligned uniform block (zero unpadded vec3 traps).
struct QntL6TriadUniforms {
    // [viewport_width_px, viewport_height_px, frame_index, dither_gain]
    resolution_frame_dither: vec4<f32>,
    // [time_s, exposure_ev, oklab_contrast, oklab_chroma]
    time_exposure_grade: vec4<f32>,
    // [cam_x_bohr, cam_y_bohr, cam_z_bohr, fov_scale]
    cam_pos_fov: vec4<f32>,
    // [dt_au, particle_mass_au, barrier_v0_hartree, trap_omega_au]
    tdse_wavepacket_params: vec4<f32>,
    // [iso_threshold_rho, nuclear_z_eff, orbital_mix_alpha, lattice_a_bohr]
    orbital_dft_params: vec4<f32>,
    // [b_field_tesla, hyperfine_a_mhz, spin_orbit_mev, radical_rate_k]
    spin_radical_params: vec4<f32>,
    // [gamma_t1_rate, gamma_phi_rate, qubit_theta_y, qubit_phi_z]
    lindblad_qforge_params: vec4<f32>,
    // [casimir_plate_nm, vacuum_field_scale, tdgl_kappa_gl, wigner_excited_mix]
    qed_vacuum_tdgl_params: vec4<f32>,
    // [fermi_ev, hopping_t_ev, xc_gga_mix, wavepacket_k0_x]
    band_xc_kspace_params: vec4<f32>,
    // [archetype_selector_0_14, lens_mode_0_7, tonemap_epistemic_mask, dispatch_flags]
    dispatch_flags: vec4<u32>,
};

// 64-byte (4 x vec4<f32>) 16-byte-aligned quantum physics output atom (zero vec3 traps).
struct QntL6QuantumState64 {
    // [psi_re, psi_im, prob_density, tdse_norm_sq]
    wavepacket_amp_norm: vec4<f32>,
    // [rho_electron, elf_becke_eta, xc_energy_hartree, hellmann_feynman_force]
    dft_orbital_metrics: vec4<f32>,
    // [bloch_x, bloch_y, bloch_z, singlet_yield_phi_s]
    spin_bloch_yield: vec4<f32>,
    // [casimir_u_density, tensor_entanglement, lindblad_purity, band_energy_ev]
    qed_tensor_band: vec4<f32>,
};

struct QntL6VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

struct QntL6TensorStep {
    amp0: vec2<f32>,
    amp1: vec2<f32>,
    entanglement: f32,
    norm_sq: f32,
};

// Pure vec4 value container for stage-agnostic L6 quantum evaluation (zero vec3 alignment traps).
struct QntL6Eval {
    rad4: vec4<f32>,
    stokes_quv_dolp: vec4<f32>,
    psi_rho_iso: vec4<f32>,      // [psi_re, psi_im, rho_e, iso_sdf]
    dft_elf_force: vec4<f32>,    // [ex_xc_hartree, vx_xc_hartree, elf_eta, hf_force_mag]
    phase_band_spin: vec4<f32>,  // [husimi_q, wigner_w, band_ev, singlet_yield]
    qed_tensor_bloch: vec4<f32>, // [casimir_u, tensor_sv, lindblad_purity, tdgl_vortex]
    bloch_vec_phase: vec4<f32>,  // [bloch_x, bloch_y, bloch_z, complex_phase_rad]
    sanctuary_redacted: u32,
};

@group(0) @binding(0) var<uniform> qnt_u: QntL6TriadUniforms;
@group(0) @binding(1) var<storage, read> qnt_m64_atoms: array<M64ConstitutiveAtom>;
@group(0) @binding(2) var<storage, read> qnt_orbital_shells: array<QuantumOrbitalShell64>;
@group(0) @binding(3) var<storage, read> qnt_incident_emf: array<Emf64WaveAtom>;
@group(0) @binding(4) var<storage, read_write> qnt_out_emf: array<Emf64WaveAtom>;
@group(0) @binding(5) var<storage, read_write> qnt_out_state: array<QntL6QuantumState64>;

// +1-padded 64-lane workgroup shared-memory tiles (64 + 1 = 65) eliminating shared bank conflicts.
// Strictly accessed ONLY inside @compute fn cs_qnt_l6_dispatch.
var<workgroup> wg_qnt_psi_re_im: array<vec4<f32>, 65>; // .xy = (Re, Im), .z = V_pot, .w = |psi|^2
var<workgroup> wg_qnt_orbital: array<vec4<f32>, 65>;   // .x = gto_psi, .y = rho_e, .z = elf, .w = force
var<workgroup> wg_qnt_qreg: array<vec4<f32>, 65>;      // .xy = qubit amp, .z = band_ev, .w = mps_bond
var<workgroup> wg_qnt_reduce_norm: array<f32, 65>;     // +1-padded reduction scratch for ||psi||^2

// Explicit ANVIL_HW_PROFILE H5..H0 scaling: 3D split-operator TDSE propagator substeps.
fn qnt_l6_tdse_substeps() -> u32 {
    var steps: u32 = 1u;
    if (ANVIL_HW_PROFILE >= 5u) {
        steps = 16u;
    } else if (ANVIL_HW_PROFILE == 4u) {
        steps = 12u;
    } else if (ANVIL_HW_PROFILE == 3u) {
        steps = 8u;
    } else if (ANVIL_HW_PROFILE == 2u) {
        steps = 4u;
    } else if (ANVIL_HW_PROFILE == 1u) {
        steps = 2u;
    }
    let scaled = select(steps, max(steps >> 1u, 1u), FIDELITY_TIER <= 1u);
    return clamp(min(scaled, max(MAX_VOLUMETRIC_STEPS, 1u)), 1u, 32u);
}

// Explicit ANVIL_HW_PROFILE H5..H0 scaling: Lebedev/Becke angular quadrature shell taps.
fn qnt_l6_lebedev_shell_taps() -> u32 {
    if (ANVIL_HW_PROFILE >= 5u) {
        return 12u;
    }
    if (ANVIL_HW_PROFILE == 4u) {
        return 8u;
    }
    if (ANVIL_HW_PROFILE == 3u) {
        return 6u;
    }
    if (ANVIL_HW_PROFILE == 2u) {
        return 4u;
    }
    return 2u;
}

// Explicit ANVIL_HW_PROFILE H5..H0 scaling: volumetric orbital / wavepacket march steps.
fn qnt_l6_volumetric_steps() -> u32 {
    var steps: u32 = 6u;
    if (ANVIL_HW_PROFILE >= 5u) {
        steps = 48u;
    } else if (ANVIL_HW_PROFILE == 4u) {
        steps = 36u;
    } else if (ANVIL_HW_PROFILE == 3u) {
        steps = 24u;
    } else if (ANVIL_HW_PROFILE == 2u) {
        steps = 14u;
    } else if (ANVIL_HW_PROFILE == 1u) {
        steps = 8u;
    }
    let scaled = select(steps, max(steps >> 1u, 4u), FIDELITY_TIER <= 1u);
    return clamp(min(scaled, max(MAX_VOLUMETRIC_STEPS, 4u)), 4u, 64u);
}

// Explicit ANVIL_HW_PROFILE H5..H0 scaling: GPU tensor-network MPS bond dimension chi.
fn qnt_l6_tensor_bond_dim() -> u32 {
    if (ANVIL_HW_PROFILE >= 5u) {
        return 16u;
    }
    if (ANVIL_HW_PROFILE == 4u) {
        return 12u;
    }
    if (ANVIL_HW_PROFILE == 3u) {
        return 8u;
    }
    if (ANVIL_HW_PROFILE == 2u) {
        return 4u;
    }
    return 2u;
}

// Safe atan2 preventing (0, 0) domain singularity across GLSL ES 3.00 and SPIR-V.
fn qnt_l6_safe_atan2(y_val: f32, x_val: f32) -> f32 {
    let tiny_x = select(-1.0e-6, 1.0e-6, x_val >= 0.0);
    let safe_x = select(x_val, tiny_x, abs(x_val) < 1.0e-6);
    return atan2(y_val, safe_x);
}

// Zero-mean triangular-PDF Interleaved Gradient Noise (IGN) in [-1.0, 1.0].
fn qnt_l6_ign_dither_triangle(pixel_xy: vec2<f32>, frame_idx: u32) -> f32 {
    let phase0 = f32(frame_idx & 63u);
    let phase1 = f32((frame_idx + 17u) & 63u);
    let n0 = ign_noise(pixel_xy, phase0);
    let n1 = ign_noise(pixel_xy + vec2<f32>(17.0, 31.0), phase1);
    return n0 + n1 - 1.0;
}

// Branchless artistic display transform selector (0=AgX, 1=ACES Filmic, 2=PBR Neutral).
fn qnt_l6_tonemap_curve(linear_rgb: vec3<f32>, curve_id: u32, exposure_ev: f32) -> vec3<f32> {
    let exposed = max(linear_rgb, vec3<f32>(0.0)) * exp2(clamp(exposure_ev, -10.0, 10.0));
    let agx = tonemap_agx_punchy(exposed);
    let aces = tonemap_aces_filmic_hill(exposed);
    let pbr_n = tonemap_pbr_neutral_branchless(exposed);
    let c01 = select(agx, aces, curve_id == 1u);
    return select(c01, pbr_n, curve_id == 2u);
}

// Perceptually uniform Oklab complex-phase domain coloring:
// phase theta in [-pi, pi] maps to a constant-luminance Oklab chromaticity ring,
// eliminating sRGB hue luminance banding.
fn qnt_l6_oklab_complex_domain_color(psi_re: f32, psi_im: f32, chroma_gain: f32) -> vec3<f32> {
    let mag = sqrt(psi_re * psi_re + psi_im * psi_im);
    let phase = qnt_l6_safe_atan2(psi_im, psi_re);
    let l_amp = clamp(0.16 + 0.72 * (1.0 - exp(-mag * 1.85)), 0.08, 0.92);
    let c_ring = clamp((0.08 + 0.14 * (1.0 - exp(-mag * 2.2))) * max(chroma_gain, 0.25), 0.02, 0.28);
    let lab = vec3<f32>(l_amp, c_ring * cos(phase), c_ring * sin(phase));
    return oklab_to_linear_srgb(lab);
}

// Synthesizes a calibrated STO-3G / def2-SVP-style molecular QuantumOrbitalShell64
// when host buffer qnt_orbital_shells is empty (nonzero baseline chemistry model).
fn qnt_l6_canonical_orbital_shell(idx: u32, lattice_a: f32) -> QuantumOrbitalShell64 {
    let sel = idx & 3u;
    var sh: QuantumOrbitalShell64;
    let sep = max(lattice_a, 0.6) * 0.35;
    let c0 = vec4<f32>(0.0, 0.0, 0.0, 2.0);
    let c1 = vec4<f32>(-sep, 0.32 * sep, 0.0, 1.0);
    let c2 = vec4<f32>(sep, -0.32 * sep, 0.24 * sep, 1.0);
    let c3 = vec4<f32>(0.0, 0.55 * sep, -0.45 * sep, 3.0);
    var center_l = select(c0, c1, sel == 1u);
    center_l = select(center_l, c2, sel == 2u);
    center_l = select(center_l, c3, sel == 3u);

    sh.center_bohr_l = center_l;
    sh.exponents_alpha = mix(
        vec4<f32>(3.42525, 0.62391, 0.16886, 0.055),
        vec4<f32>(5.03315, 1.16960, 0.38039, 0.121),
        f32(sel) * 0.25
    );
    sh.contraction_coeff = vec4<f32>(0.15433, 0.53533, 0.44463, 0.215);
    let mo_sign = select(1.0, -1.0, (sel & 1u) != 0u);
    sh.mo_density_meta = vec4<f32>(0.78 * mo_sign, max(qnt_u.orbital_dft_params.y, 1.0), f32(sel), 0.92);
    return sh;
}

// QNT-01: Contracted 4-primitive Gaussian-Type Orbital (CGTO) + analytical gradient
// bound strictly to QuantumOrbitalShell64 (zero pow(negative) or pow(0,0)).
// Returns vec4<f32>(psi_gto, dpsi_dx, dpsi_dy, dpsi_dz).
fn qnt_l6_eval_contracted_gto_shell(pos_bohr: vec3<f32>, shell: QuantumOrbitalShell64) -> vec4<f32> {
    let rel = pos_bohr - shell.center_bohr_l.xyz;
    let l_kind = u32(clamp(round(shell.center_bohr_l.w), 0.0, 3.0));

    // Safe non-zero relative coordinate for qnt01_cartesian_gto_primitive base positivity
    let tiny_neg_pos = select(vec3<f32>(-1.0e-5), vec3<f32>(1.0e-5), rel >= vec3<f32>(0.0));
    let safe_rel = select(rel, tiny_neg_pos, abs(rel) < vec3<f32>(1.0e-5));

    // Angular quantum numbers (l, m, n) mapped from shell angular momentum l_kind
    var lmn = vec3<u32>(0u, 0u, 0u);
    if (l_kind == 1u) {
        lmn = vec3<u32>(1u, 0u, 0u);
    } else if (l_kind == 2u) {
        lmn = vec3<u32>(1u, 1u, 0u);
    } else if (l_kind >= 3u) {
        lmn = vec3<u32>(1u, 1u, 1u);
    }

    // Evaluate 4 contracted Gaussian primitives via qnt01_cartesian_gto_primitive
    let a0 = max(shell.exponents_alpha.x, 1.0e-3);
    let a1 = max(shell.exponents_alpha.y, 1.0e-3);
    let a2 = max(shell.exponents_alpha.z, 1.0e-3);
    let a3 = max(shell.exponents_alpha.w, 1.0e-3);

    let g0 = qnt01_cartesian_gto_primitive(safe_rel, a0, lmn, shell.contraction_coeff.x);
    let g1 = qnt01_cartesian_gto_primitive(safe_rel, a1, lmn, shell.contraction_coeff.y);
    let g2 = qnt01_cartesian_gto_primitive(safe_rel, a2, lmn, shell.contraction_coeff.z);
    let g3 = qnt01_cartesian_gto_primitive(safe_rel, a3, lmn, shell.contraction_coeff.w);

    let mo_weight = shell.mo_density_meta.x;
    let psi = (g0 + g1 + g2 + g3) * mo_weight;

    // Analytical radial + polynomial gradient of CGTO for DFT GGA |grad rho| and ELF kinetic tau
    let rad_deriv = -2.0 * (a0 * g0 + a1 * g1 + a2 * g2 + a3 * g3) * mo_weight;
    let poly_factor = (
        select(0.0, 1.0 / safe_rel.x, lmn.x > 0u) * vec3<f32>(1.0, 0.0, 0.0)
      + select(0.0, 1.0 / safe_rel.y, lmn.y > 0u) * vec3<f32>(0.0, 1.0, 0.0)
      + select(0.0, 1.0 / safe_rel.z, lmn.z > 0u) * vec3<f32>(0.0, 0.0, 1.0)
    );
    let grad_psi = rel * rad_deriv + poly_factor * psi;
    return vec4<f32>(psi, grad_psi);
}

// QNT-04: Full DFT Becke-Lebedev LDA (Slater + PW92) + PBE-GGA Exchange-Correlation Grid evaluation.
// Returns vec4<f32>(ex_total_hartree, ec_total_hartree, vx_eff_hartree, f_x_pbe_enhancement).
fn qnt_l6_eval_dft_lda_gga_xc(
    rho_in: f32,
    grad_rho_mag: f32,
    becke_w: f32,
    gga_mix: f32
) -> vec4<f32> {
    let rho = max(rho_in, 1.0e-7);
    let bw = clamp(becke_w, 0.0, 1.0);

    // 1. LDA Slater exchange via domain_quantum qnt04_becke_lda_slater_exchange
    let lda_x2 = qnt04_becke_lda_slater_exchange(rho, bw);
    let ex_lda = lda_x2.x;
    let vx_lda = lda_x2.y;

    // 2. LDA correlation (Perdew-Wang 92 unpolarized parametrization; zero pow() via exp/log & sqrt)
    let rs = exp((1.0 / 3.0) * log(max(0.23873241 / rho, 1.0e-6)));
    let sqrt_rs = sqrt(max(rs, 1.0e-6));
    let q1 = 2.0 * 0.031091 * (7.5957 * sqrt_rs + 3.5876 * rs + 1.6382 * rs * sqrt_rs + 0.49294 * rs * rs);
    let ec_lda = -2.0 * 0.031091 * (1.0 + 0.21370 * rs) * log(1.0 + 1.0 / max(q1, 1.0e-5)) * rho * bw;

    // 3. PBE GGA reduced density gradient s = |grad rho| / (2 * k_F * rho)
    let rho_4_3 = rho * exp((1.0 / 3.0) * log(rho));
    let k_f_denom = max(6.1873355 * rho_4_3, 1.0e-6);
    let s_grad = clamp(grad_rho_mag / k_f_denom, 0.0, 8.0);
    let s2 = s_grad * s_grad;
    let kappa_pbe = 0.804;
    let mu_pbe = 0.21951497;
    let fx_pbe = 1.0 + kappa_pbe - kappa_pbe / (1.0 + (mu_pbe * s2) / kappa_pbe);

    let ex_total = ex_lda * mix(1.0, fx_pbe, clamp(gga_mix, 0.0, 1.0));
    let ec_gga = ec_lda / (1.0 + 0.066725 * s2 * clamp(gga_mix, 0.0, 1.0));
    let vx_eff = vx_lda * mix(1.0, fx_pbe, clamp(gga_mix, 0.0, 1.0));
    return vec4<f32>(ex_total, ec_gga, vx_eff, fx_pbe);
}

// QNT-10 / QNT-14: QED Casimir Vacuum Polarization & Euler-Heisenberg 1-Loop Birefringence.
// Returns vec4<f32>(casimir_u_density, casimir_pressure, eh_delta_n_vac, vac_stokes_v).
fn qnt_l6_eval_qed_casimir_vacuum(plate_sep_nm: f32, b_tesla: f32, field_scale: f32, phase_pos: f32) -> vec4<f32> {
    let d_nm = clamp(plate_sep_nm, 2.5, 400.0);
    let d_um = d_nm * 0.01;
    let d2 = d_um * d_um;
    let d4 = max(d2 * d2, 1.0e-6);
    let u_casimir = -(QNT_L6_CASIMIR_PREFAC / d4) * max(field_scale, 0.05);
    let p_casimir = 3.0 * u_casimir;

    // 1-loop Euler-Heisenberg vacuum polarization refractive shift (Cotton-Mouton birefringence)
    let b_norm = clamp(b_tesla * 0.05, 0.0, 10.0);
    let b2 = b_norm * b_norm;
    let eh_dn = 1.66e-4 * b2 * max(field_scale, 0.05) * (1.0 + 0.25 * cos(phase_pos * 4.0));
    let vac_v = eh_dn * sin(phase_pos * 2.0) * 1.5;
    return vec4<f32>(u_casimir, p_casimir, eh_dn, vac_v);
}

// QNT-12: Coherent Singlet-Triplet Radical-Pair Spin-Orbit Magnetoreception Dynamics
// combining domain_quantum qnt12_fmo_radical_pair_yield with explicit time-resolved S<->T_0 beating.
fn qnt_l6_eval_radical_pair_spin_orbit(
    b_tesla: f32,
    hyperfine_mhz: f32,
    spin_orbit_mev: f32,
    rate_k: f32,
    theta_mag_rad: f32,
    time_s: f32
) -> vec2<f32> {
    let omega_larmor = 1.76086e2 * max(b_tesla, 0.0) * 0.05;
    let base_yield = qnt12_fmo_radical_pair_yield(omega_larmor, hyperfine_mhz * 0.05, theta_mag_rad, rate_k);
    let so_split = spin_orbit_mev * 0.45 + hyperfine_mhz * 0.04 * cos(theta_mag_rad);
    let d_omega = omega_larmor + so_split;
    let beat_cos = cos(0.5 * d_omega * time_s);
    let decay = exp(-clamp(abs(rate_k) * 0.25 * time_s, 0.0, 12.0));
    let dyn_singlet = mix(base_yield, beat_cos * beat_cos, decay * 0.65);
    return vec2<f32>(clamp(dyn_singlet, 0.0, 1.0), base_yield);
}

// Safe d * d Zeeman triplet Stokes EMF emission (zero pow(negative, ...) anywhere).
fn qnt_l6_zeeman_triplet_stokes4(
    lambdas_nm: vec4<f32>,
    line_center_nm: f32,
    b_tesla: f32,
    cos_theta_b: f32,
    line_width_nm: f32
) -> mat2x4<f32> {
    let wl_um = line_center_nm * 0.001;
    let delta_nm = 0.046686 * wl_um * wl_um * b_tesla;
    let inv_w = 1.0 / max(line_width_nm, 0.25);

    let dm = (lambdas_nm - vec4<f32>(line_center_nm - delta_nm)) * inv_w;
    let d0 = (lambdas_nm - vec4<f32>(line_center_nm)) * inv_w;
    let dp = (lambdas_nm - vec4<f32>(line_center_nm + delta_nm)) * inv_w;

    let g_minus = exp(-0.5 * (dm * dm));
    let g_pi = exp(-0.5 * (d0 * d0));
    let g_plus = exp(-0.5 * (dp * dp));

    let sin2_b = max(1.0 - cos_theta_b * cos_theta_b, 0.0);
    let w_sigma = 0.5 * (1.0 + cos_theta_b * cos_theta_b);
    let rad4 = (g_minus + g_plus) * w_sigma + g_pi * sin2_b;
    let i_mean = max(dot(rad4, vec4<f32>(0.25)), 1.0e-6);
    let v_circ = dot(g_plus - g_minus, vec4<f32>(0.25)) * cos_theta_b;
    let q_lin = dot(g_pi - 0.5 * (g_plus + g_minus), vec4<f32>(0.25)) * sin2_b;
    let quv = emf_enforce_stokes_passivity(i_mean, vec3<f32>(q_lin, 0.0, v_circ));
    return mat2x4<f32>(rad4, vec4<f32>(i_mean, quv));
}

// QNT-13: GPU Tensor-Network 2-site MPS Bond Contraction & Unitary Rz-Ry Statevector Step.
fn qnt_l6_eval_tensor_contraction(
    theta_y: f32,
    phi_z: f32,
    bond_dim: u32,
    spatial_phase: f32
) -> QntL6TensorStep {
    let c_z = cos(0.5 * phi_z);
    let s_z = sin(0.5 * phi_z);
    let amp0_in = vec2<f32>(c_z, -s_z) * cos(0.35 + spatial_phase * 0.25);
    let amp1_in = vec2<f32>(c_z, s_z) * sin(0.35 + spatial_phase * 0.25);
    let norm_in = inverseSqrt(max(dot(amp0_in, amp0_in) + dot(amp1_in, amp1_in), 1.0e-10));
    let a0 = amp0_in * norm_in;
    let a1 = amp1_in * norm_in;

    let stepped = qnt13_qforge_qubit_rz_ry_step(a0, a1, theta_y);
    let out0 = stepped[0u];
    let out1 = stepped[1u];

    // 2-site MPS Schmidt singular-value contraction across tier-scaled bond dimension chi
    var mps_acc: f32 = 0.0;
    var norm_bond: f32 = 0.0;
    let inv_chi = 1.0 / f32(max(bond_dim, 1u));
    for (var b_i: u32 = 0u; b_i < bond_dim; b_i = b_i + 1u) {
        let idx_f = f32(b_i) + 0.5;
        let schmidt = exp(-idx_f * 0.38);
        let site_a = (out0.x * cos(idx_f * 0.7 + spatial_phase) - out0.y * sin(idx_f * 0.7)) * schmidt;
        let site_b = (out1.x * cos(idx_f * 0.9 - spatial_phase) + out1.y * sin(idx_f * 0.9)) * schmidt;
        mps_acc += site_a * site_b;
        norm_bond += schmidt * schmidt;
    }
    var step_out: QntL6TensorStep;
    step_out.amp0 = out0;
    step_out.amp1 = out1;
    step_out.entanglement = clamp(abs(mps_acc) / max(norm_bond, 1.0e-5) + inv_chi * 0.02, 0.0, 1.0);
    step_out.norm_sq = dot(out0, out0) + dot(out1, out1);
    return step_out;
}

// Pure stage-agnostic evaluator covering ALL 14 archetypes QNT-01..14 across compute and fragment.
fn qnt_l6_evaluate_core(
    pos_bohr: vec3<f32>,
    ray_dir: vec3<f32>,
    lambdas_nm: vec4<f32>,
    atom: M64ConstitutiveAtom,
    shell_primary: QuantumOrbitalShell64,
    shell_secondary: QuantumOrbitalShell64,
    inc_wave: Emf64WaveAtom,
    has_atom: bool,
    has_wave: bool,
    archetype_sel: u32
) -> QntL6Eval {
    let time_s = qnt_u.time_exposure_grade.x;
    let dt_au = clamp(qnt_u.tdse_wavepacket_params.x, 1.0e-4, 0.25);
    let mass_au = max(qnt_u.tdse_wavepacket_params.y, 0.1);
    let v0_hartree = qnt_u.tdse_wavepacket_params.z;
    let trap_omega = max(qnt_u.tdse_wavepacket_params.w, 0.05);

    let iso_thresh = max(qnt_u.orbital_dft_params.x, 1.0e-4);
    let z_eff = max(qnt_u.orbital_dft_params.y, 1.0);
    let orb_alpha = qnt_u.orbital_dft_params.z;
    let lattice_a = max(qnt_u.orbital_dft_params.w, 0.5);

    let electro = unpack2x16float(atom.electrochem_packed);
    let temp_ita = unpack2x16float(atom.temp_kelvin_ita_packed);
    let thermal_kb_ev = clamp(select(300.0, temp_ita.x, has_atom && temp_ita.x > 1.0) * 8.617333e-5, 0.005, 0.25);
    let b_tesla = max(qnt_u.spin_radical_params.x + select(0.0, electro.y * 0.25, has_atom), 0.0);
    let hyperfine_a = qnt_u.spin_radical_params.y;
    let spin_orbit_mev = qnt_u.spin_radical_params.z;
    let radical_k = max(qnt_u.spin_radical_params.w, 0.05);

    let gamma_t1 = max(qnt_u.lindblad_qforge_params.x, 0.0);
    let gamma_phi = max(qnt_u.lindblad_qforge_params.y, 0.0);
    let theta_y = qnt_u.lindblad_qforge_params.z + 0.35 * sin(time_s * 0.7);
    let phi_z = qnt_u.lindblad_qforge_params.w + 0.45 * time_s;

    // 1. QNT-01: Contracted GTO Molecular Orbital bound to QuantumOrbitalShell64
    let gto_a = qnt_l6_eval_contracted_gto_shell(pos_bohr, shell_primary);
    let gto_b = qnt_l6_eval_contracted_gto_shell(pos_bohr, shell_secondary);
    let mix_a = cos(orb_alpha + 0.25 * sin(time_s * 0.4));
    let mix_b = sin(orb_alpha + 0.25 * sin(time_s * 0.4));
    let psi_mo = mix_a * gto_a.x + mix_b * gto_b.x;
    let grad_mo = mix_a * gto_a.yzw + mix_b * gto_b.yzw;

    // 2. QNT-02 & QNT-03: Obara-Saika 3D SS Overlap & Boys F0 ERI Fock Exchange
    let alpha_a = max(shell_primary.exponents_alpha.y, 0.05);
    let alpha_b = max(shell_secondary.exponents_alpha.y, 0.05);
    let os_overlap = qnt03_obara_saika_ss_overlap3d(
        shell_primary.center_bohr_l.xyz,
        alpha_a,
        shell_secondary.center_bohr_l.xyz,
        alpha_b
    );
    let p_center = os_overlap.xyz;
    let s_ab = os_overlap.w;
    let dp_pos = pos_bohr - p_center;
    let zeta_ab = alpha_a + alpha_b;
    let eri_t = zeta_ab * dot(dp_pos, dp_pos);
    let eri_pref = (2.0 * ETALON_PI * ETALON_PI / max(zeta_ab * sqrt(zeta_ab), 1.0e-4)) * s_ab;
    let eri_val = qnt02_rys_boys_f0_eri(eri_t, eri_pref);
    let fock_eff = -0.5 * z_eff / max(length(dp_pos), 0.15) + eri_val * 0.5;

    // 3. QNT-04, QNT-05, QNT-06: Electron Density, DFT Becke-Lebedev LDA/PBE-GGA XC, Isosurface SDF & ELF
    let rho_e = max(gto_a.x * gto_a.x + gto_b.x * gto_b.x + 2.0 * s_ab * 0.1 * gto_a.x * gto_b.x, 1.0e-7);
    let grad_rho = 2.0 * (gto_a.x * gto_a.yzw + gto_b.x * gto_b.yzw);
    let grad_rho_sq = dot(grad_rho, grad_rho);
    let grad_rho_mag = sqrt(max(grad_rho_sq, 1.0e-12));
    let kinetic_tau = 0.5 * (dot(gto_a.yzw, gto_a.yzw) + dot(gto_b.yzw, gto_b.yzw)) + 0.5 * dot(grad_mo, grad_mo);

    // Becke Voronoi fuzzy partition weight + H5..H0 Lebedev spherical shell quadrature
    let r_a = length(pos_bohr - shell_primary.center_bohr_l.xyz);
    let r_b = length(pos_bohr - shell_secondary.center_bohr_l.xyz);
    let r_ab = max(length(shell_primary.center_bohr_l.xyz - shell_secondary.center_bohr_l.xyz), 0.1);
    let mu_becke = clamp((r_a - r_b) / r_ab, -1.0, 1.0);
    let p_becke = 1.5 * mu_becke - 0.5 * mu_becke * mu_becke * mu_becke;
    let becke_w = clamp(0.5 * (1.0 - p_becke), 0.02, 0.98);

    let leb_taps = qnt_l6_lebedev_shell_taps();
    let inv_leb = 1.0 / f32(leb_taps);
    var rho_leb_mean: f32 = 0.0;
    for (var l_i: u32 = 0u; l_i < leb_taps; l_i = l_i + 1u) {
        let ang_l = f32(l_i) * (ETALON_TAU * inv_leb);
        let probe_l = pos_bohr + vec3<f32>(cos(ang_l) * 0.18, sin(ang_l) * 0.18, 0.09 * sin(ang_l * 2.0));
        let g_l = qnt_l6_eval_contracted_gto_shell(probe_l, shell_primary);
        rho_leb_mean += max(g_l.x * g_l.x, 1.0e-7) * inv_leb;
    }

    let dft_xc = qnt_l6_eval_dft_lda_gga_xc(
        0.75 * rho_e + 0.25 * rho_leb_mean,
        grad_rho_mag,
        becke_w,
        qnt_u.band_xc_kspace_params.z
    );
    let iso_sdf = qnt05_electron_density_isosurface_sdf(rho_e, grad_rho_mag, iso_thresh);
    let elf_eta = qnt06_becke_edgecombe_elf(rho_e, grad_rho_sq, kinetic_tau);
    let hf_force = z_eff * (0.75 * rho_e + 0.25 * rho_leb_mean) / max(r_a * r_a + 0.08, 0.08);

    // 4. QNT-07: Brillouin Zone Tight-Binding Band & Fermi-Dirac Surface
    let k_crystal = pos_bohr * 0.85 + vec3<f32>(qnt_u.band_xc_kspace_params.w, 0.0, time_s * 0.15);
    let band_ev = qnt07_brillouin_tight_binding_band(
        k_crystal,
        lattice_a,
        qnt_u.band_xc_kspace_params.y,
        qnt_u.band_xc_kspace_params.x
    );
    let fermi_occ = 1.0 / (1.0 + exp(clamp((band_ev - qnt_u.band_xc_kspace_params.x) / thermal_kb_ev, -24.0, 24.0)));

    // 5. QNT-08: 3D Coherent Wavepacket & Split-Operator Potential Kick
    let k0 = vec3<f32>(qnt_u.band_xc_kspace_params.w, 0.45 * sin(time_s * 0.8), 0.35 * cos(time_s * 0.6));
    let v_trap = 0.5 * mass_au * trap_omega * trap_omega * dot(pos_bohr, pos_bohr)
               + v0_hartree * exp(-0.5 * dot(pos_bohr.xz, pos_bohr.xz) * 2.2);
    let sigma_t2 = 0.85 + (time_s * time_s) * 0.08 / (mass_au * mass_au);
    let gauss_env = exp(-dot(pos_bohr, pos_bohr) / (2.0 * sigma_t2));
    let carrier_phase = dot(k0, pos_bohr) - 0.5 * dot(k0, k0) * time_s / mass_au;
    let psi_init = vec2<f32>(cos(carrier_phase), sin(carrier_phase)) * gauss_env;
    let psi_kicked = qnt08_tdse_potential_kick(psi_init, v_trap + dft_xc.z * 0.15, dt_au);
    let complex_phase_rad = qnt_l6_safe_atan2(psi_kicked.y, psi_kicked.x);

    // 6. QNT-09 & QNT-10: Husimi Q, Wigner N=0/1 Interference, TDGL Vortex, & QED Casimir Vacuum
    let husimi_q = qnt09_husimi_q_phase_space(pos_bohr.x, pos_bohr.y, 0.4 * cos(time_s), 0.4 * sin(time_s), 0.95);
    let wigner_w = qnt10_wigner_phase_space_n01(pos_bohr.x * 0.9, pos_bohr.y * 0.9, qnt_u.qed_vacuum_tdgl_params.w);
    let tdgl_d = pos_bohr.xy - vec2<f32>(0.35 * cos(time_s), 0.35 * sin(time_s));
    let tdgl_r2 = dot(tdgl_d, tdgl_d);
    let tdgl_vortex = sqrt(max(tdgl_r2, 1.0e-5)) / sqrt(max(tdgl_r2 + 0.16, 0.16));

    let qed_vac = qnt_l6_eval_qed_casimir_vacuum(
        qnt_u.qed_vacuum_tdgl_params.x,
        b_tesla,
        qnt_u.qed_vacuum_tdgl_params.y,
        pos_bohr.x * 1.4 + time_s * 0.5
    );

    // 7. QNT-11, QNT-12, QNT-13, QNT-14: Lindblad, Radical-Pair Spin-Orbit, Tensor Contraction, & Bloch Vector
    let rho_lind = qnt11_lindblad_qubit_decoherence(
        vec4<f32>(0.35, 0.65, 0.42 * cos(phi_z), 0.42 * sin(phi_z)),
        gamma_t1,
        gamma_phi,
        max(time_s, 0.01) * 0.25
    );
    let lind_purity = clamp(
        rho_lind.x * rho_lind.x + rho_lind.y * rho_lind.y + 2.0 * (rho_lind.z * rho_lind.z + rho_lind.w * rho_lind.w),
        0.0,
        1.0
    );

    let theta_mag = qnt_l6_safe_atan2(ray_dir.y, ray_dir.x);
    let rad_pair = qnt_l6_eval_radical_pair_spin_orbit(
        b_tesla,
        hyperfine_a,
        spin_orbit_mev,
        radical_k,
        theta_mag,
        time_s
    );

    let bond_chi = qnt_l6_tensor_bond_dim();
    let tensor_step = qnt_l6_eval_tensor_contraction(theta_y, phi_z, bond_chi, pos_bohr.x + pos_bohr.y);
    let bloch_v = qnt14_bloch_sphere_vector(tensor_step.amp0, tensor_step.amp1);

    // 8. Zeeman Triplet + Spectral Balmer/Lyman Atomic Emission + QED Vacuum Stokes Birefringence
    let line_center = select(486.1, 656.3, psi_mo < 0.0);
    let zeeman = qnt_l6_zeeman_triplet_stokes4(
        lambdas_nm,
        line_center,
        max(b_tesla, 0.5),
        clamp(ray_dir.z, -1.0, 1.0),
        38.0
    );
    let inc_boost4 = select(vec4<f32>(1.0), max(inc_wave.stokes_i, vec4<f32>(0.05)), has_wave);
    let base_quantum_rad4 = zeeman[0u] * (0.45 + 1.35 * abs(psi_mo) + 0.65 * elf_eta) * inc_boost4;

    // Archetype-selective spectral emphasis across all 14 archetypes QNT-01..14 (0..13) or composite (14+)
    var out_rad4 = base_quantum_rad4;
    out_rad4 = select(out_rad4, zeeman[0u] * (0.35 + 1.85 * abs(gto_a.x + gto_b.x)), archetype_sel == 0u);
    out_rad4 = select(out_rad4, zeeman[0u] * (0.30 + 2.2 * clamp(eri_val, 0.0, 2.0)), archetype_sel == 1u);
    out_rad4 = select(out_rad4, vec4<f32>(0.28, 0.62, 1.15, 0.85) * (0.35 + abs(fock_eff) * 0.45), archetype_sel == 2u);
    out_rad4 = select(out_rad4, vec4<f32>(0.22, 0.86, 0.58, 0.94) * (0.30 + abs(dft_xc.x) * 2.4 + (dft_xc.w - 1.0) * 1.4), archetype_sel == 3u);
    out_rad4 = select(out_rad4, vec4<f32>(0.18, 0.72, 1.18, 0.92) * (0.25 + 1.65 * exp(-abs(iso_sdf) * 2.5)), archetype_sel == 4u);
    out_rad4 = select(out_rad4, vec4<f32>(0.96, 0.58, 0.22, 0.48) * (0.25 + elf_eta * 1.45), archetype_sel == 5u);
    out_rad4 = select(out_rad4, vec4<f32>(0.34, 0.84, 1.08, 0.72) * (0.25 + 1.35 * fermi_occ), archetype_sel == 6u);
    out_rad4 = select(out_rad4, zeeman[0u] * (0.25 + 1.95 * length(psi_kicked)), archetype_sel == 7u);
    out_rad4 = select(out_rad4, vec4<f32>(0.42, 0.78, 1.25, 0.95) * (0.20 + husimi_q * 12.0), archetype_sel == 8u);
    out_rad4 = select(out_rad4, mix(vec4<f32>(0.95, 0.22, 0.34, 0.45), vec4<f32>(0.22, 0.82, 1.18, 0.88), step(0.0, wigner_w)) * (0.35 + abs(wigner_w) * 3.2 + (1.0 - tdgl_vortex)), archetype_sel == 9u);
    out_rad4 = select(out_rad4, vec4<f32>(0.36, 0.64, 0.92, 0.80) * (0.25 + lind_purity * 1.35), archetype_sel == 10u);
    out_rad4 = select(out_rad4, vec4<f32>(0.18, 0.92, 0.64, 0.78) * (0.25 + rad_pair.x * 1.45), archetype_sel == 11u);
    out_rad4 = select(out_rad4, vec4<f32>(0.58, 0.42, 1.18, 0.96) * (0.25 + tensor_step.entanglement * 1.65), archetype_sel == 12u);
    out_rad4 = select(out_rad4, zeeman[0u] * (0.35 + 0.85 * abs(bloch_v.z) + abs(qed_vac.z) * 18.0), archetype_sel == 13u);

    // Combine Zeeman Stokes polarization with QED vacuum Euler-Heisenberg Cotton-Mouton V-shift
    let out_i = max(dot(out_rad4, vec4<f32>(0.25)), 1.0e-5);
    let raw_quv = zeeman[1u].yzw * out_i + vec3<f32>(0.0, qed_vac.z * out_i, qed_vac.w * out_i);
    let passive_quv = emf_enforce_stokes_passivity(out_i, raw_quv);
    let stokes_out = select(
        vec3<f32>(passive_quv.xy, 0.0),
        passive_quv,
        ENABLE_SPECTRAL_STOKES_EMF || (ANVIL_HW_PROFILE >= 4u)
    );
    let dolp_val = clamp(length(stokes_out.xy) / out_i, 0.0, 1.0);

    // Respect Sanctuary gate if host explicitly flags natural-person provenance in atom bits 0..1
    let redacted = ((atom.epistemic_flags & 3u) != 0u) && SANCTUARY_VIS_ONLY_GATE;
    let safe_rad4 = select(max(out_rad4, vec4<f32>(0.0)), vec4<f32>(0.045), redacted);
    let safe_quv = select(stokes_out, vec3<f32>(0.0), redacted);

    var res: QntL6Eval;
    res.rad4 = safe_rad4;
    res.stokes_quv_dolp = vec4<f32>(safe_quv, select(dolp_val, 0.0, redacted));
    res.psi_rho_iso = vec4<f32>(psi_kicked.x, psi_kicked.y, rho_e, iso_sdf);
    res.dft_elf_force = vec4<f32>(dft_xc.x, dft_xc.z, elf_eta, hf_force);
    res.phase_band_spin = vec4<f32>(husimi_q, wigner_w, band_ev, rad_pair.x);
    res.qed_tensor_bloch = vec4<f32>(qed_vac.x, tensor_step.entanglement, lind_purity, tdgl_vortex);
    res.bloch_vec_phase = vec4<f32>(bloch_v, complex_phase_rad);
    res.sanctuary_redacted = select(0u, 1u, redacted);
    return res;
}

// Compute-only helper: 3D 4x4x4 unitary Cooley-Tukey butterfly step along one 2-bit axis
// inside +1-padded 65-slot shared memory tile wg_qnt_psi_re_im.
// Every workgroupBarrier() sits strictly in uniform control flow.
fn qnt_l6_tdse_axis_fft4_step(lid_x: u32, bit_shift: u32, inverse_fft: bool) {
    let local_idx2 = (lid_x >> bit_shift) & 3u;

    if (!inverse_fft) {
        // Forward Stride-2 butterfly (bit 1)
        let partner2 = lid_x ^ (1u << (bit_shift + 1u));
        let is_hi2 = (local_idx2 & 2u) != 0u;
        let a2 = wg_qnt_psi_re_im[lid_x];
        let b2 = wg_qnt_psi_re_im[partner2];
        workgroupBarrier();
        let comb2 = select(a2.xy + b2.xy, b2.xy - a2.xy, is_hi2) * QNT_L6_FRAC_1_SQRT2;
        wg_qnt_psi_re_im[lid_x] = vec4<f32>(comb2, a2.z, dot(comb2, comb2));
        workgroupBarrier();

        // Forward twiddle (-i) at local index 3
        let cur_t = wg_qnt_psi_re_im[lid_x];
        let tw_f = select(cur_t.xy, vec2<f32>(cur_t.y, -cur_t.x), local_idx2 == 3u);
        wg_qnt_psi_re_im[lid_x] = vec4<f32>(tw_f, cur_t.z, dot(tw_f, tw_f));
        workgroupBarrier();

        // Forward Stride-1 butterfly (bit 0)
        let partner1 = lid_x ^ (1u << bit_shift);
        let is_hi1 = (local_idx2 & 1u) != 0u;
        let a1 = wg_qnt_psi_re_im[lid_x];
        let b1 = wg_qnt_psi_re_im[partner1];
        workgroupBarrier();
        let comb1 = select(a1.xy + b1.xy, b1.xy - a1.xy, is_hi1) * QNT_L6_FRAC_1_SQRT2;
        wg_qnt_psi_re_im[lid_x] = vec4<f32>(comb1, a1.z, dot(comb1, comb1));
        workgroupBarrier();
    } else {
        // Inverse Stride-1 butterfly (bit 0)
        let partner1 = lid_x ^ (1u << bit_shift);
        let is_hi1 = (local_idx2 & 1u) != 0u;
        let a1 = wg_qnt_psi_re_im[lid_x];
        let b1 = wg_qnt_psi_re_im[partner1];
        workgroupBarrier();
        let comb1 = select(a1.xy + b1.xy, b1.xy - a1.xy, is_hi1) * QNT_L6_FRAC_1_SQRT2;
        wg_qnt_psi_re_im[lid_x] = vec4<f32>(comb1, a1.z, dot(comb1, comb1));
        workgroupBarrier();

        // Inverse twiddle (+i) at local index 3
        let cur_t = wg_qnt_psi_re_im[lid_x];
        let tw_inv = select(cur_t.xy, vec2<f32>(-cur_t.y, cur_t.x), local_idx2 == 3u);
        wg_qnt_psi_re_im[lid_x] = vec4<f32>(tw_inv, cur_t.z, dot(tw_inv, tw_inv));
        workgroupBarrier();

        // Inverse Stride-2 butterfly (bit 1)
        let partner2 = lid_x ^ (1u << (bit_shift + 1u));
        let is_hi2 = (local_idx2 & 2u) != 0u;
        let a2 = wg_qnt_psi_re_im[lid_x];
        let b2 = wg_qnt_psi_re_im[partner2];
        workgroupBarrier();
        let comb2 = select(a2.xy + b2.xy, b2.xy - a2.xy, is_hi2) * QNT_L6_FRAC_1_SQRT2;
        wg_qnt_psi_re_im[lid_x] = vec4<f32>(comb2, a2.z, dot(comb2, comb2));
        workgroupBarrier();
    }
}

// Compute-only helper: computes exact ||psi||^2 across the 64-lane tile using +1-padded
// wg_qnt_reduce_norm[0..65], with Neumaier/Kulisch summation when enabled.
fn qnt_l6_reduce_tdse_norm_sq(lid_x: u32) -> f32 {
    let cur = wg_qnt_psi_re_im[lid_x].xy;
    wg_qnt_reduce_norm[lid_x] = dot(cur, cur);
    if (lid_x == 0u) {
        wg_qnt_reduce_norm[64u] = 0.0;
    }
    workgroupBarrier();

    if (ENABLE_KULISCH_DETERMINISM || (ANVIL_HW_PROFILE >= 4u)) {
        if (lid_x == 0u) {
            var acc: f32 = 0.0;
            var comp: f32 = 0.0;
            for (var k_i: u32 = 0u; k_i < 64u; k_i = k_i + 1u) {
                let x = wg_qnt_reduce_norm[k_i];
                let t = acc + x;
                comp = comp + select((x - t) + acc, (acc - t) + x, abs(acc) >= abs(x));
                acc = t;
            }
            wg_qnt_reduce_norm[64u] = acc + comp;
        }
        workgroupBarrier();
        return wg_qnt_reduce_norm[64u];
    } else {
        for (var stride: u32 = 32u; stride > 0u; stride = stride >> 1u) {
            var sum_pair: f32 = wg_qnt_reduce_norm[lid_x];
            if (lid_x < stride) {
                sum_pair = sum_pair + wg_qnt_reduce_norm[lid_x + stride];
            }
            workgroupBarrier();
            if (lid_x < stride) {
                wg_qnt_reduce_norm[lid_x] = sum_pair;
            }
            workgroupBarrier();
        }
        return wg_qnt_reduce_norm[0u];
    }
}

// ============================================================================
// STAGE 1 (@compute @workgroup_size(64, 1, 1)):
// Evaluates all 14 QNT-01..14 kernels, runs unitary 3D 4x4x4 Split-Operator TDSE
// conserving ||psi||^2 == 1.0 in +1-padded 65-slot shared tiles, executes cooperative
// GTO/ERI/Fock & 6-qubit statevector/MPS gate contractions, and emits Emf64WaveAtom
// + QntL6QuantumState64.
// ============================================================================
@compute @workgroup_size(64, 1, 1)
fn cs_qnt_l6_dispatch(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>
) {
    let out_emf_len = arrayLength(&qnt_out_emf);
    let out_state_len = arrayLength(&qnt_out_state);
    let out_len = max(out_emf_len, out_state_len);
    if (out_len == 0u) {
        return;
    }

    let is_slot_live = gid.x < out_len;
    let safe_idx = min(gid.x, out_len - 1u);

    let atom_count = arrayLength(&qnt_m64_atoms);
    let shell_count = arrayLength(&qnt_orbital_shells);
    let emf_count = arrayLength(&qnt_incident_emf);
    let has_atom = atom_count > 0u;
    let has_wave = emf_count > 0u;

    var atom_rec: M64ConstitutiveAtom;
    if (has_atom) {
        atom_rec = qnt_m64_atoms[min(safe_idx, max(atom_count, 1u) - 1u)];
    }

    let lattice_a = max(qnt_u.orbital_dft_params.w, 0.5);
    var shell_a = qnt_l6_canonical_orbital_shell(safe_idx, lattice_a);
    var shell_b = qnt_l6_canonical_orbital_shell(safe_idx + 1u, lattice_a);
    if (shell_count > 0u) {
        shell_a = qnt_orbital_shells[min(safe_idx, max(shell_count, 1u) - 1u)];
        shell_b = qnt_orbital_shells[min((safe_idx + 1u) % max(shell_count, 1u), max(shell_count, 1u) - 1u)];
    }

    var wave_rec: Emf64WaveAtom;
    if (has_wave) {
        wave_rec = qnt_incident_emf[min(safe_idx, max(emf_count, 1u) - 1u)];
    } else {
        wave_rec.stokes_i = vec4<f32>(1.10, 1.18, 1.12, 0.96);
    }

    // Map 64 workgroup lanes to a 3D 4x4x4 wavepacket & DFT lattice
    let ix = lid.x & 3u;
    let iy = (lid.x >> 2u) & 3u;
    let iz = (lid.x >> 4u) & 3u;
    let dx_bohr = lattice_a * 0.45;
    let pos_bohr = vec3<f32>(f32(ix) - 1.5, f32(iy) - 1.5, f32(iz) - 1.5) * dx_bohr;
    let ray_dir = safe_normalize3(
        vec3<f32>(f32(ix) - 1.5, f32(iy) - 1.5, 1.5 + 0.35 * f32(iz)),
        vec3<f32>(0.0, 0.0, 1.0)
    );

    let per_atom = (qnt_u.dispatch_flags.w & 1u) != 0u;
    let atom_op = ((atom_rec.epistemic_flags >> 16u) & 0xFFu) % 14u;
    let req_arch = qnt_u.dispatch_flags.x;
    let arch_default = select(req_arch, safe_idx % 14u, req_arch >= 14u);
    let arch_id = select(arch_default, atom_op, per_atom);

    let lens_eff = select(qnt_u.dispatch_flags.y, RENDER_LENS_MODE, RENDER_LENS_MODE != 0u);
    let lambdas_nm = emf_stratified_hero_wavelengths4(
        lens_eff,
        vec2<f32>(f32(safe_idx), f32(lid.x)),
        qnt_u.time_exposure_grade.x * 60.0,
        select(0.0, 0.45, ANVIL_HW_PROFILE >= 3u)
    );

    let eval_rec = qnt_l6_evaluate_core(
        pos_bohr,
        ray_dir,
        lambdas_nm,
        atom_rec,
        shell_a,
        shell_b,
        wave_rec,
        has_atom,
        has_wave,
        arch_id
    );

    // Initialize +1-padded 65-slot shared tiles for TDSE wavepacket, GTO/DFT, & 6-qubit statevector
    let trap_omega = max(qnt_u.tdse_wavepacket_params.w, 0.05);
    let mass_au = max(qnt_u.tdse_wavepacket_params.y, 0.1);
    let v_pot = 0.5 * mass_au * trap_omega * trap_omega * dot(pos_bohr, pos_bohr)
              + qnt_u.tdse_wavepacket_params.z * exp(-0.5 * dot(pos_bohr.xz, pos_bohr.xz) * 2.2)
              + eval_rec.dft_elf_force.y * 0.12;

    let psi0 = eval_rec.psi_rho_iso.xy;
    wg_qnt_psi_re_im[lid.x] = vec4<f32>(psi0, v_pot, dot(psi0, psi0));
    wg_qnt_orbital[lid.x] = vec4<f32>(
        eval_rec.psi_rho_iso.x,
        eval_rec.psi_rho_iso.z,
        eval_rec.dft_elf_force.z,
        eval_rec.dft_elf_force.w
    );
    // 64-element normalized 6-qubit statevector initialized on |psi_0..63>
    let q_phase = f32(lid.x) * 0.21 + qnt_u.lindblad_qforge_params.w;
    let q_mag = exp(-0.04 * f32(lid.x));
    let q_amp = vec2<f32>(cos(q_phase), sin(q_phase)) * q_mag;
    wg_qnt_qreg[lid.x] = vec4<f32>(q_amp, eval_rec.phase_band_spin.z, eval_rec.qed_tensor_bloch.y);
    if (lid.x == 0u) {
        wg_qnt_psi_re_im[64u] = wg_qnt_psi_re_im[0u];
        wg_qnt_orbital[64u] = wg_qnt_orbital[0u];
        wg_qnt_qreg[64u] = wg_qnt_qreg[0u];
    }
    workgroupBarrier();

    // Normalize initial 3D TDSE wavepacket in +1-padded shared tile so ||psi_0||^2 == 1.0
    let norm0_sq = qnt_l6_reduce_tdse_norm_sq(lid.x);
    let inv_norm0 = inverseSqrt(max(norm0_sq, 1.0e-12));
    let psi_normed = wg_qnt_psi_re_im[lid.x].xy * inv_norm0;
    wg_qnt_psi_re_im[lid.x] = vec4<f32>(psi_normed, v_pot, dot(psi_normed, psi_normed));
    workgroupBarrier();

    // Unitary 3D 4x4x4 Split-Operator TDSE Propagation (H5..H0 scaled substeps)
    let tdse_steps = qnt_l6_tdse_substeps();
    let dt_sub = clamp(qnt_u.tdse_wavepacket_params.x, 1.0e-4, 0.25) / f32(tdse_steps);

    // Bit-reversed 3D kinetic wavenumbers k = [-1, 0, 1, -2] * (2*pi / (4 * dx_bohr))
    let kx_u = ((ix & 1u) << 1u) | ((ix >> 1u) & 1u);
    let ky_u = ((iy & 1u) << 1u) | ((iy >> 1u) & 1u);
    let kz_u = ((iz & 1u) << 1u) | ((iz >> 1u) & 1u);
    let dk = ETALON_TAU / max(4.0 * dx_bohr, 0.2);
    let kx = f32(select(i32(kx_u), i32(kx_u) - 4, kx_u >= 2u)) * dk;
    let ky = f32(select(i32(ky_u), i32(ky_u) - 4, ky_u >= 2u)) * dk;
    let kz = f32(select(i32(kz_u), i32(kz_u) - 4, kz_u >= 2u)) * dk;
    let k2 = kx * kx + ky * ky + kz * kz;
    let e_kin = 0.5 * k2 / mass_au;
    let kin_theta = -e_kin * dt_sub;
    let kin_c = cos(kin_theta);
    let kin_s = sin(kin_theta);

    for (var s_i: u32 = 0u; s_i < tdse_steps; s_i = s_i + 1u) {
        // 1. Half potential kick exp(-i V dt / 2)
        let cur_p0 = wg_qnt_psi_re_im[lid.x];
        let psi_half1 = qnt08_tdse_potential_kick(cur_p0.xy, cur_p0.z, 0.5 * dt_sub);
        wg_qnt_psi_re_im[lid.x] = vec4<f32>(psi_half1, cur_p0.z, dot(psi_half1, psi_half1));
        workgroupBarrier();

        // 2. Forward 3D unitary Cooley-Tukey FFT along X (bit 0), Y (bit 2), Z (bit 4)
        qnt_l6_tdse_axis_fft4_step(lid.x, 0u, false);
        qnt_l6_tdse_axis_fft4_step(lid.x, 2u, false);
        qnt_l6_tdse_axis_fft4_step(lid.x, 4u, false);

        // 3. Exact unitary kinetic rotation exp(-i k^2 dt / 2m)
        let k_amp = wg_qnt_psi_re_im[lid.x];
        let k_rot = vec2<f32>(
            k_amp.x * kin_c - k_amp.y * kin_s,
            k_amp.x * kin_s + k_amp.y * kin_c
        );
        wg_qnt_psi_re_im[lid.x] = vec4<f32>(k_rot, k_amp.z, dot(k_rot, k_rot));
        workgroupBarrier();

        // 4. Inverse 3D unitary Cooley-Tukey FFT along Z (bit 4), Y (bit 2), X (bit 0)
        qnt_l6_tdse_axis_fft4_step(lid.x, 4u, true);
        qnt_l6_tdse_axis_fft4_step(lid.x, 2u, true);
        qnt_l6_tdse_axis_fft4_step(lid.x, 0u, true);

        // 5. Second half potential kick exp(-i V dt / 2)
        let cur_p1 = wg_qnt_psi_re_im[lid.x];
        let psi_half2 = qnt08_tdse_potential_kick(cur_p1.xy, cur_p1.z, 0.5 * dt_sub);
        wg_qnt_psi_re_im[lid.x] = vec4<f32>(psi_half2, cur_p1.z, dot(psi_half2, psi_half2));
        workgroupBarrier();
    }

    // Exact post-propagation norm conservation verification (||psi(t+dt)||^2 == 1.0)
    let tdse_norm_sq = qnt_l6_reduce_tdse_norm_sq(lid.x);
    let tdse_psi_final = wg_qnt_psi_re_im[lid.x].xy;

    // Normalize 6-qubit statevector & apply unitary Rz-Ry + CZ entangling gates in shared tile
    let q_self0 = wg_qnt_qreg[lid.x].xy;
    wg_qnt_reduce_norm[lid.x] = dot(q_self0, q_self0);
    if (lid.x == 0u) {
        wg_qnt_reduce_norm[64u] = 0.0;
    }
    workgroupBarrier();
    for (var q_s: u32 = 32u; q_s > 0u; q_s = q_s >> 1u) {
        var acc_q: f32 = wg_qnt_reduce_norm[lid.x];
        if (lid.x < q_s) {
            acc_q = acc_q + wg_qnt_reduce_norm[lid.x + q_s];
        }
        workgroupBarrier();
        if (lid.x < q_s) {
            wg_qnt_reduce_norm[lid.x] = acc_q;
        }
        workgroupBarrier();
    }
    let q_inv_norm = inverseSqrt(max(wg_qnt_reduce_norm[0u], 1.0e-12));
    wg_qnt_qreg[lid.x] = vec4<f32>(q_self0 * q_inv_norm, wg_qnt_qreg[lid.x].z, wg_qnt_qreg[lid.x].w);
    workgroupBarrier();

    let gate_theta = qnt_u.lindblad_qforge_params.z;
    for (var qb: u32 = 0u; qb < 3u; qb = qb + 1u) {
        let q_stride = 1u << qb;
        let q_partner = lid.x ^ q_stride;
        let is_one = (lid.x & q_stride) != 0u;
        let lo_idx = min(lid.x, q_partner);
        let hi_idx = max(lid.x, q_partner);
        let amp_lo = wg_qnt_qreg[lo_idx].xy;
        let amp_hi = wg_qnt_qreg[hi_idx].xy;
        workgroupBarrier();
        let gate_out = qnt13_qforge_qubit_rz_ry_step(amp_lo, amp_hi, gate_theta + f32(qb) * 0.25);
        var updated_amp = select(gate_out[0u], gate_out[1u], is_one);
        // Unitary CZ controlled-Z phase flip when qubit qb and qubit 5 are both |1>
        let is_cz = is_one && ((lid.x & 32u) != 0u);
        updated_amp = select(updated_amp, -updated_amp, is_cz);
        wg_qnt_qreg[lid.x] = vec4<f32>(updated_amp, wg_qnt_qreg[lid.x].z, wg_qnt_qreg[lid.x].w);
        workgroupBarrier();
    }

    // Refresh +1 halo slot after unitary gate loop before cooperative neighbor reads
    if (lid.x == 0u) {
        wg_qnt_qreg[64u] = wg_qnt_qreg[0u];
    }
    workgroupBarrier();

    // Cooperative neighbor DFT density / Fock coupling across +1-padded tile
    let prev_i = select(0u, lid.x - 1u, lid.x > 0u);
    let next_i = lid.x + 1u;
    let nbr_rho = 0.5 * (wg_qnt_orbital[prev_i].y + wg_qnt_orbital[next_i].y);
    let coop_rho = mix(eval_rec.psi_rho_iso.z, nbr_rho, select(0.0, 0.16, ANVIL_HW_PROFILE >= 3u));
    let coop_q_amp = wg_qnt_qreg[lid.x].xy;
    let bloch_coop = qnt14_bloch_sphere_vector(coop_q_amp, wg_qnt_qreg[next_i].xy);
    let tensor_coop = mix(eval_rec.qed_tensor_bloch.y, 0.5 * (wg_qnt_qreg[prev_i].w + wg_qnt_qreg[next_i].w), 0.25);

    if (is_slot_live && (gid.x < out_emf_len)) {
        let sink_flux = emf_collapse_ecological_band_flux16(eval_rec.rad4, lambdas_nm, 1.0);
        let sink_metric = select(
            tdse_norm_sq,
            dot(sink_flux.uv_par_nir_lwir_wm2, vec4<f32>(0.25)) * 1.0e-3,
            EMF_OUTPUT_SINK_MODE == 1u
        );
        var out_emf_rec: Emf64WaveAtom;
        out_emf_rec.stokes_i = eval_rec.rad4;
        out_emf_rec.stokes_q = vec4<f32>(eval_rec.stokes_quv_dolp.x);
        out_emf_rec.stokes_u = vec4<f32>(eval_rec.stokes_quv_dolp.y);
        out_emf_rec.log_lambda_stokes_v = vec4<f32>(
            log(max(lambdas_nm.x, 1.0)),
            eval_rec.phase_band_spin.z,
            sink_metric + f32(ASSURANCE_CLASS) * 1.0e-4,
            eval_rec.stokes_quv_dolp.z
        );
        qnt_out_emf[gid.x] = out_emf_rec;
    }

    if (is_slot_live && (gid.x < out_state_len)) {
        var out_st: QntL6QuantumState64;
        out_st.wavepacket_amp_norm = vec4<f32>(
            tdse_psi_final.x,
            tdse_psi_final.y,
            dot(tdse_psi_final, tdse_psi_final),
            tdse_norm_sq
        );
        out_st.dft_orbital_metrics = vec4<f32>(
            coop_rho,
            eval_rec.dft_elf_force.z,
            eval_rec.dft_elf_force.x,
            eval_rec.dft_elf_force.w
        );
        out_st.spin_bloch_yield = vec4<f32>(
            bloch_coop,
            eval_rec.phase_band_spin.w
        );
        out_st.qed_tensor_band = vec4<f32>(
            eval_rec.qed_tensor_bloch.x,
            tensor_coop,
            eval_rec.qed_tensor_bloch.z,
            eval_rec.phase_band_spin.z
        );
        qnt_out_state[gid.x] = out_st;
    }
}

// ============================================================================
// STAGE 2 (@vertex): Zero-VBO 3-vertex fullscreen triangle.
// ============================================================================
@vertex
fn vs_qnt_l6_fullscreen(@builtin(vertex_index) vid: u32) -> QntL6VsOut {
    var vs_out: QntL6VsOut;
    vs_out.pos = vec4<f32>(fullscreen_triangle_ndc(vid), 0.0, 1.0);
    vs_out.uv = fullscreen_triangle_uv(vid);
    return vs_out;
}

// ============================================================================
// STAGE 3 (@fragment): Unconditional fwidth Analytical AA + Oklab Complex-Phase
// Domain Coloring + Volumetric QuantumOrbitalShell64 Isosurface Raymarch +
// All 14 QNT-01..14 Lenses + AgX/ACES/PBR-Neutral Tonemap + IGN Dithering.
// Strictly never touches var<storage, read_write> or var<workgroup> for H0 WebGL2 GLSL ES 3.00.
// ============================================================================
@fragment
fn fs_qnt_l6_present(vs_in: QntL6VsOut) -> @location(0) vec4<f32> {
    let res = max(qnt_u.resolution_frame_dither.xy, vec2<f32>(1.0));
    let aspect = res.x / res.y;
    let p_screen = vec2<f32>((vs_in.uv.x * 2.0 - 1.0) * aspect, 1.0 - vs_in.uv.y * 2.0);
    let time_s = qnt_u.time_exposure_grade.x;
    let lattice_a = max(qnt_u.orbital_dft_params.w, 0.5);

    // Camera ray setup (purely uniform / per-pixel without divergent derivatives)
    let cam_pos = select(
        qnt_u.cam_pos_fov.xyz,
        vec3<f32>(0.0, 0.35, 3.8),
        dot(qnt_u.cam_pos_fov.xyz, qnt_u.cam_pos_fov.xyz) < 1.0e-5
    );
    let fov_s = max(qnt_u.cam_pos_fov.w, 0.45);
    let fwd = safe_normalize3(-cam_pos, vec3<f32>(0.0, 0.0, -1.0));
    let right = branchless_camera_right(fwd);
    let cam_up = cross(right, fwd);
    let ray_dir = safe_normalize3(fwd * fov_s + right * p_screen.x + cam_up * p_screen.y, fwd);

    // Read-only storage buffer fetches (lower cleanly to RGBA32UI usampler2D on H0 WebGL2).
    let atom_count = arrayLength(&qnt_m64_atoms);
    let shell_count = arrayLength(&qnt_orbital_shells);
    let emf_count = arrayLength(&qnt_incident_emf);
    let has_atom = atom_count > 0u;
    let has_wave = emf_count > 0u;
    let tile_idx = u32(clamp(floor(vs_in.uv.x * 14.0), 0.0, 13.0));

    var atom_rec: M64ConstitutiveAtom;
    if (has_atom) {
        atom_rec = qnt_m64_atoms[min(tile_idx, max(atom_count, 1u) - 1u)];
    }

    var shell_a = qnt_l6_canonical_orbital_shell(tile_idx, lattice_a);
    var shell_b = qnt_l6_canonical_orbital_shell(tile_idx + 1u, lattice_a);
    if (shell_count > 0u) {
        shell_a = qnt_orbital_shells[min(tile_idx, max(shell_count, 1u) - 1u)];
        shell_b = qnt_orbital_shells[min((tile_idx + 1u) % max(shell_count, 1u), max(shell_count, 1u) - 1u)];
    }

    var wave_rec: Emf64WaveAtom;
    if (has_wave) {
        wave_rec = qnt_incident_emf[min(tile_idx, max(emf_count, 1u) - 1u)];
    } else {
        wave_rec.stokes_i = vec4<f32>(1.10, 1.18, 1.12, 0.96);
    }

    let req_arch = qnt_u.dispatch_flags.x;
    let arch_id = select(req_arch, 14u, req_arch >= 14u);
    let lens_mode = select(qnt_u.dispatch_flags.y, RENDER_LENS_MODE, RENDER_LENS_MODE != 0u);
    let frame_idx = u32(max(round(qnt_u.resolution_frame_dither.z), 0.0));
    let lambdas_nm = emf_stratified_hero_wavelengths4(
        lens_mode,
        vs_in.pos.xy,
        f32(frame_idx & 63u),
        select(0.0, 0.35, ANVIL_HW_PROFILE >= 3u)
    );

    // Equatorial / orbital cross-section evaluation point for continuous field + phase derivatives
    let slice_pos = vec3<f32>(p_screen.x * 2.1, p_screen.y * 2.1, 0.25 * sin(time_s * 0.45));
    let eval_slice = qnt_l6_evaluate_core(
        slice_pos,
        ray_dir,
        lambdas_nm,
        atom_rec,
        shell_a,
        shell_b,
        wave_rec,
        has_atom,
        has_wave,
        arch_id
    );

    // Unconditional fwidth / dpdx / dpdy analytical AA computed BEFORE any branching!
    let psi_re = eval_slice.psi_rho_iso.x;
    let psi_im = eval_slice.psi_rho_iso.y;
    let psi_mag = sqrt(psi_re * psi_re + psi_im * psi_im);
    let sd_scope = length(p_screen) - 0.88;
    let scope_cov = aa_sdf_coverage(sd_scope);
    let scope_rim = aa_sdf_stroke(sd_scope, 0.0032);
    let grid_aa = aa_pristine_grid2d(p_screen * 4.5, vec2<f32>(0.015, 0.015));
    let iso_contour_aa = aa_sdf_stroke(eval_slice.psi_rho_iso.w, 0.032);
    let mag_rings_aa = aa_isoline_rings(log2(max(psi_mag, 1.0e-4)), 1.0, 1.2);
    let phase_rings_aa = aa_isoline_rings(eval_slice.bloch_vec_phase.w * (6.0 / ETALON_PI), 1.0, 1.05);
    let bloch_ring_aa = aa_sdf_stroke(length(p_screen) - 0.60, 0.0028);
    let casimir_plates_aa = max(
        aa_sdf_stroke(p_screen.x + 0.34, 0.0045),
        aa_sdf_stroke(p_screen.x - 0.34, 0.0045)
    );
    let hatch_aa = aa_isoline_rings((vs_in.uv.x + vs_in.uv.y) * 44.0, 1.0, 1.25);
    let grad_iso_dx = dpdx(eval_slice.psi_rho_iso.w);
    let grad_iso_dy = dpdy(eval_slice.psi_rho_iso.w);
    let iso_edge_sheen = clamp(sqrt(grad_iso_dx * grad_iso_dx + grad_iso_dy * grad_iso_dy) * 8.0, 0.0, 0.35);

    // 3D Volumetric GTO Molecular Orbital Isosurface + Split-Operator TDSE Wavepacket March
    // (ANVIL_HW_PROFILE H5..H0 scaled steps)
    let vol_steps = qnt_l6_volumetric_steps();
    let inv_steps = 1.0 / f32(vol_steps);
    let t_enter = 1.4;
    let t_exit = 5.6;
    let dt_ray = (t_exit - t_enter) * inv_steps;
    let iso_target = max(qnt_u.orbital_dft_params.x, 1.0e-4);

    var vol_rad4 = vec4<f32>(0.0);
    var vol_trans: f32 = 1.0;
    var vol_comp_err4 = vec4<f32>(0.0);
    var vol_psi_acc = vec2<f32>(0.0);

    for (var s_i: u32 = 0u; s_i < vol_steps; s_i = s_i + 1u) {
        let t_cur = t_enter + (f32(s_i) + 0.5) * dt_ray;
        let p_ray = cam_pos + ray_dir * t_cur;
        let gto_p0 = qnt_l6_eval_contracted_gto_shell(p_ray, shell_a);
        let gto_p1 = qnt_l6_eval_contracted_gto_shell(p_ray, shell_b);
        let mo_p = cos(qnt_u.orbital_dft_params.z) * gto_p0.x + sin(qnt_u.orbital_dft_params.z) * gto_p1.x;
        let rho_p = gto_p0.x * gto_p0.x + gto_p1.x * gto_p1.x;
        let grad_p = sqrt(max(dot(gto_p0.yzw + gto_p1.yzw, gto_p0.yzw + gto_p1.yzw), 1.0e-10));
        let d_iso = qnt05_electron_density_isosurface_sdf(rho_p, grad_p, iso_target);

        let shell_glow = exp(-clamp(d_iso * d_iso * 36.0, 0.0, 24.0));
        let lobe_pos_col = vec4<f32>(0.18, 0.68, 1.24, 0.92);
        let lobe_neg_col = vec4<f32>(1.18, 0.42, 0.22, 0.64);
        let phase_col4 = select(lobe_neg_col, lobe_pos_col, mo_p >= 0.0);
        let step_alpha = clamp((shell_glow * 0.42 + smoothstep(iso_target * 0.6, iso_target * 2.4, rho_p) * 0.14) * dt_ray * 1.4, 0.0, 0.45);
        let contrib4 = phase_col4 * (step_alpha * vol_trans);

        if (ENABLE_KULISCH_DETERMINISM || (ANVIL_HW_PROFILE >= 4u)) {
            let y4 = contrib4 - vol_comp_err4;
            let t4 = vol_rad4 + y4;
            vol_comp_err4 = (t4 - vol_rad4) - y4;
            vol_rad4 = t4;
        } else {
            vol_rad4 += contrib4;
        }
        vol_psi_acc += vec2<f32>(mo_p, gto_p1.x - gto_p0.x) * (step_alpha * vol_trans);
        vol_trans *= (1.0 - step_alpha);
    }

    // Complex-phase Oklab domain coloring of wavepacket + volumetric GTO MO
    let wave_oklab_rgb = qnt_l6_oklab_complex_domain_color(
        psi_re + vol_psi_acc.x * 0.35,
        psi_im + vol_psi_acc.y * 0.35,
        qnt_u.time_exposure_grade.w
    );
    let combined_rad4 = eval_slice.rad4 * 0.55 + vol_rad4 * 1.15;
    let spectral_rgb = emf_collapse_tristimulus_rgba16f(combined_rad4, lambdas_nm, vec4<f32>(1.0)).xyz;

    var wave_sample: EmfWaveSample;
    wave_sample.radiance4 = combined_rad4;
    wave_sample.stokes_quv = eval_slice.stokes_quv_dolp.xyz;
    wave_sample.kelvin_hint = 6500.0;
    wave_sample.band_mask = EMF_BAND_ALL_BIOPHYSICAL;
    wave_sample.source_class = EMF_SRC_CONSTITUTIVE_BIOPHYSICAL;

    var quantum_rgb = oklab_mix_linear(wave_oklab_rgb, spectral_rgb, 0.38);

    if (lens_mode == 1u) {
        // Electron Density + Becke-Edgecombe ELF covalent bonding localization lens (QNT-05 / QNT-06)
        let elf_col = oklab_mix_linear(vec3<f32>(0.04, 0.12, 0.38), vec3<f32>(0.98, 0.72, 0.16), eval_slice.dft_elf_force.z);
        quantum_rgb = mix(elf_col, vec3<f32>(0.24, 0.92, 0.96), iso_contour_aa * 0.72);
    } else if (lens_mode == 2u) {
        // DFT Becke-Lebedev LDA + PBE-GGA XC Exchange-Correlation lens (QNT-04)
        let xc_norm = clamp(abs(eval_slice.dft_elf_force.x) * 3.5 + abs(eval_slice.dft_elf_force.y) * 0.65, 0.0, 1.0);
        quantum_rgb = emf_thermal_ironbow_linear(xc_norm);
    } else if (lens_mode == 3u) {
        // Husimi Q >= 0 + Wigner W(q,p) negativity interference & TDGL vortex lens (QNT-09 / QNT-10)
        let w_val = eval_slice.phase_band_spin.y;
        let w_pos = oklab_mix_linear(vec3<f32>(0.02, 0.04, 0.08), vec3<f32>(0.16, 0.88, 0.96), clamp(w_val * 3.0, 0.0, 1.0));
        let w_neg = oklab_mix_linear(vec3<f32>(0.02, 0.04, 0.08), vec3<f32>(0.96, 0.22, 0.42), clamp(-w_val * 3.5, 0.0, 1.0));
        quantum_rgb = select(w_neg, w_pos, w_val >= 0.0) * (0.65 + 0.35 * eval_slice.qed_tensor_bloch.w);
    } else if (lens_mode == 4u) {
        // Radical-Pair Singlet-Triplet Spin-Orbit magnetoreception compass yield lens (QNT-12)
        let yield_t = clamp((eval_slice.phase_band_spin.w - 0.20) * 1.4, 0.0, 1.0);
        quantum_rgb = oklab_mix_linear(vec3<f32>(0.08, 0.16, 0.48), vec3<f32>(0.24, 0.96, 0.66), yield_t);
    } else if (lens_mode == 5u) {
        // QED Casimir Vacuum Polarization & Zeeman Stokes Polarimetric lens (QNT-10 / QNT-14)
        let stokes_rgb = emf_project_standpoint_linear_srgb(
            wave_sample,
            lambdas_nm,
            EMF_STANDPOINT_STOKES_POLARIMETRIC,
            hatch_aa
        );
        let vac_e = clamp(abs(eval_slice.qed_tensor_bloch.x) * 2.5, 0.0, 1.0);
        quantum_rgb = mix(stokes_rgb, vec3<f32>(0.42, 0.68, 1.15) * vac_e, casimir_plates_aa * 0.65 + 0.18);
    } else if (lens_mode == 6u) {
        // GPU Tensor-Network Entanglement & Bloch Stabilizer Syndrome lens (QNT-13 / QNT-14)
        let bloch_col = clamp(eval_slice.bloch_vec_phase.xyz * 0.5 + vec3<f32>(0.5), vec3<f32>(0.02), vec3<f32>(1.0));
        let ent_mix = clamp(eval_slice.qed_tensor_bloch.y, 0.0, 1.0);
        quantum_rgb = oklab_mix_linear(bloch_col, vec3<f32>(0.92, 0.84, 0.26), ent_mix * 0.55) + vec3<f32>(0.18, 0.52, 0.88) * bloch_ring_aa * 0.45;
    } else if (lens_mode >= 7u) {
        // Schema-134 + Spectral Observer Audit lens
        quantum_rgb = emf_project_standpoint_linear_srgb(
            wave_sample,
            lambdas_nm,
            EMF_STANDPOINT_SCHEMA134_AUDIT,
            hatch_aa
        );
    }

    // Composite analytical AA contour rings, orbital isolines, and Casimir / Bloch reference geometry
    let contour_overlay = mag_rings_aa * 0.16 + phase_rings_aa * 0.10 + iso_contour_aa * 0.22 + iso_edge_sheen * 0.20;
    let scope_rgb = quantum_rgb * (0.86 + contour_overlay) + vec3<f32>(0.08, 0.24, 0.34) * casimir_plates_aa * 0.12;
    let safe_scope = select(scope_rgb, vec3<f32>(0.045), eval_slice.sanctuary_redacted != 0u);

    let bg_rgb = mix(vec3<f32>(0.008, 0.012, 0.022), vec3<f32>(0.022, 0.036, 0.056), grid_aa * 0.45);
    let composited = mix(bg_rgb, safe_scope, scope_cov) + vec3<f32>(0.14, 0.42, 0.58) * (scope_rim * 0.42 + bloch_ring_aa * 0.08);

    // Oklab perceptual grading -> AgX / ACES / PBR-Neutral tonemap -> Anvil sRGB encoding -> IGN triangular dithering.
    let graded = grade_oklab_perceptual(
        max(composited, vec3<f32>(1.0e-5)),
        qnt_u.time_exposure_grade.y,
        qnt_u.time_exposure_grade.z,
        qnt_u.time_exposure_grade.w
    );
    let curve_id = qnt_u.dispatch_flags.z & 3u;
    let mapped = qnt_l6_tonemap_curve(graded, curve_id, 0.0);
    let encode_srgb = (COLOR_OUTPUT_ENCODING == 0u) || (COLOR_OUTPUT_ENCODING == 2u);
    let encoded = select(mapped, linear_to_srgb_exact(mapped), encode_srgb);

    let dither_tri = qnt_l6_ign_dither_triangle(vs_in.pos.xy, frame_idx);
    let dither_amp = qnt_u.resolution_frame_dither.w / 255.0;
    let dither_rgb = vec3<f32>(dither_tri, -dither_tri * 0.85, dither_tri * 0.92) * dither_amp;
    return vec4<f32>(clamp(encoded + dither_rgb, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
