import etalon::std::math::{ETALON_PI};
import etalon::std::emf_core::{emf_enforce_stokes_passivity};

// QNT-01..02: L6QuantumPhysics Contracted Cartesian Gaussian-Type Orbital (GTO) Primitive Evaluation
// chi(r; alpha, lmn) = x^lx * y^ly * z^lz * exp(-alpha * |r - R|^2)
fn qnt01_cartesian_gto_primitive(rel_bohr: vec3<f32>, alpha_bohr2: f32, lmn: vec3<u32>, norm_coeff: f32) -> f32 {
    let r2 = dot(rel_bohr, rel_bohr);
    let px = select(1.0, pow(abs(rel_bohr.x), f32(lmn.x)) * select(1.0, sign(rel_bohr.x), (lmn.x & 1u) == 1u), lmn.x > 0u);
    let py = select(1.0, pow(abs(rel_bohr.y), f32(lmn.y)) * select(1.0, sign(rel_bohr.y), (lmn.y & 1u) == 1u), lmn.y > 0u);
    let pz = select(1.0, pow(abs(rel_bohr.z), f32(lmn.z)) * select(1.0, sign(rel_bohr.z), (lmn.z & 1u) == 1u), lmn.z > 0u);
    return norm_coeff * px * py * pz * exp(-clamp(alpha_bohr2 * r2, 0.0, 60.0));
}

// QNT-03: 1D Obara-Saika Gaussian Product Center & s-s Overlap Integral Base S_00
fn qnt03_obara_saika_ss_overlap3d(center_a: vec3<f32>, alpha_a: f32, center_b: vec3<f32>, alpha_b: f32) -> vec4<f32> {
    let zeta = max(alpha_a + alpha_b, 1.0e-6);
    let xi = (alpha_a * alpha_b) / zeta;
    let p_center = (center_a * alpha_a + center_b * alpha_b) / zeta;
    let diff = center_a - center_b;
    let ab2 = dot(diff, diff);
    let prefactor = pow(ETALON_PI / zeta, 1.5);
    let s00 = prefactor * exp(-clamp(xi * ab2, 0.0, 60.0));
    return vec4<f32>(p_center, s00);
}

// QNT-05..06: Becke-Edgecombe Electron Localization Function (ELF) in [0, 1]
// ELF = 1 / (1 + (D(r) / D_h(r))^2), where D_h(r) = (3/10)(3*pi^2)^{2/3} rho^{5/3}
fn qnt06_becke_edgecombe_elf(rho_e: f32, grad_rho_sq: f32, kinetic_tau: f32) -> f32 {
    let rho = max(rho_e, 1.0e-7);
    let tau_weizsacker = 0.125 * grad_rho_sq / rho;
    let pauli_d = max(kinetic_tau - tau_weizsacker, 0.0);
    let c_fermi = 2.871234; // (3/10) * (3 * pi^2)^(2/3)
    let dh = c_fermi * pow(rho, 1.6666667);
    let chi = pauli_d / max(dh, 1.0e-8);
    return 1.0 / (1.0 + chi * chi);
}

// QNT-08: Split-Step Time-Dependent Schrodinger Equation (TDSE) Unitary Potential Phase Kick (preserves |psi|^2 norm!)
fn qnt08_tdse_potential_kick(psi_re_im: vec2<f32>, potential_hartree: f32, dt_au: f32) -> vec2<f32> {
    let theta = -potential_hartree * dt_au;
    let c = cos(theta);
    let s = sin(theta);
    return vec2<f32>(psi_re_im.x * c - psi_re_im.y * s, psi_re_im.x * s + psi_re_im.y * c);
}

// QNT-10: Harmonic Oscillator Ground/First-Excited Wigner Phase-Space Quasi-Probability W(q, p) for HOLO 0x0306
fn qnt10_wigner_phase_space_n01(q_au: f32, p_au: f32, excited_mix: f32) -> f32 {
    let r2 = q_au * q_au + p_au * p_au;
    let w0 = (1.0 / ETALON_PI) * exp(-r2);
    let w1 = (1.0 / ETALON_PI) * (2.0 * r2 - 1.0) * exp(-r2);
    return mix(w0, w1, clamp(excited_mix, 0.0, 1.0));
}

// QNT-13..14: Narrowband Atomic Balmer + Zeeman Triplet (sigma-, pi, sigma+) .emf Spectral & Circular Stokes V Emission
fn qnt14_zeeman_triplet_stokes_emf4(
    lambdas_nm: vec4<f32>,
    line_center_nm: f32,
    b_tesla: f32,
    cos_theta_b: f32,
    line_width_nm: f32
) -> array<vec4<f32>, 2> {
    // Lorentz Zeeman shift d_lambda = (e / (4*pi*m_e*c)) * lambda^2 * B ~ 4.6686e-5 * lambda_nm^2 * 1e-3 * B_tesla
    let wl_um = line_center_nm * 0.001;
    let delta_nm = 0.046686 * wl_um * wl_um * b_tesla;
    let inv_w = 1.0 / max(line_width_nm, 0.15);
    let g_minus = exp(-0.5 * pow((lambdas_nm - vec4<f32>(line_center_nm - delta_nm)) * inv_w, vec4<f32>(2.0)));
    let g_pi = exp(-0.5 * pow((lambdas_nm - vec4<f32>(line_center_nm)) * inv_w, vec4<f32>(2.0)));
    let g_plus = exp(-0.5 * pow((lambdas_nm - vec4<f32>(line_center_nm + delta_nm)) * inv_w, vec4<f32>(2.0)));
    let sin2_b = max(1.0 - cos_theta_b * cos_theta_b, 0.0);
    let w_sigma = 0.5 * (1.0 + cos_theta_b * cos_theta_b);
    let rad4 = (g_minus + g_plus) * w_sigma + g_pi * sin2_b;
    let i_mean = max(dot(rad4, vec4<f32>(0.25)), 1.0e-6);
    let v_circ = dot(g_plus - g_minus, vec4<f32>(0.25)) * cos_theta_b;
    let q_lin = dot(g_pi - 0.5 * (g_plus + g_minus), vec4<f32>(0.25)) * sin2_b;
    let quv = emf_enforce_stokes_passivity(i_mean, vec3<f32>(q_lin, 0.0, v_circ));
    return array<vec4<f32>, 2>(rad4, vec4<f32>(i_mean, quv));
}
