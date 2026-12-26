import etalon::std::math::{ETALON_PI, safe_normalize3};
import etalon::std::emf_core::{emf_enforce_stokes_passivity};

fn qnt01_cartesian_gto_primitive(rel_bohr: vec3<f32>, alpha_bohr2: f32, lmn: vec3<u32>, norm_coeff: f32) -> f32 {
    let r2 = dot(rel_bohr, rel_bohr);
    let px = select(1.0, pow(abs(rel_bohr.x), f32(lmn.x)) * select(1.0, sign(rel_bohr.x), (lmn.x & 1u) == 1u), lmn.x > 0u);
    let py = select(1.0, pow(abs(rel_bohr.y), f32(lmn.y)) * select(1.0, sign(rel_bohr.y), (lmn.y & 1u) == 1u), lmn.y > 0u);
    let pz = select(1.0, pow(abs(rel_bohr.z), f32(lmn.z)) * select(1.0, sign(rel_bohr.z), (lmn.z & 1u) == 1u), lmn.z > 0u);
    return norm_coeff * px * py * pz * exp(-clamp(alpha_bohr2 * r2, 0.0, 60.0));
}

fn qnt02_rys_boys_f0_eri(t_arg: f32, prefactor: f32) -> f32 {
    let t = max(t_arg, 0.0);
    let small_f0 = 1.0 - t / 3.0 + (t * t) * 0.1;
    let large_f0 = 0.5 * sqrt(ETALON_PI / max(t, 1.0e-4)) * (1.0 - exp(-min(t, 40.0)));
    return prefactor * select(large_f0, small_f0, t < 0.08);
}

fn qnt03_obara_saika_ss_overlap3d(center_a: vec3<f32>, alpha_a: f32, center_b: vec3<f32>, alpha_b: f32) -> vec4<f32> {
    let zeta = max(alpha_a + alpha_b, 1.0e-6);
    let xi = (alpha_a * alpha_b) / zeta;
    let p_center = (center_a * alpha_a + center_b * alpha_b) / zeta;
    let diff = center_a - center_b;
    let s00 = pow(ETALON_PI / zeta, 1.5) * exp(-clamp(xi * dot(diff, diff), 0.0, 60.0));
    return vec4<f32>(p_center, s00);
}

fn qnt04_becke_lda_slater_exchange(rho_e: f32, becke_cell_weight: f32) -> vec2<f32> {
    let rho = max(rho_e, 1.0e-8);
    let cx = -0.73855877;
    let ex_density = cx * pow(rho, 1.3333333) * clamp(becke_cell_weight, 0.0, 1.0);
    let vx_pot = 1.3333333 * cx * pow(rho, 0.3333333);
    return vec2<f32>(ex_density, vx_pot);
}

fn qnt05_electron_density_isosurface_sdf(rho_e: f32, grad_rho_mag: f32, target_iso: f32) -> f32 {
    return (target_iso - rho_e) / max(grad_rho_mag, 1.0e-4);
}

fn qnt06_becke_edgecombe_elf(rho_e: f32, grad_rho_sq: f32, kinetic_tau: f32) -> f32 {
    let rho = max(rho_e, 1.0e-7);
    let tau_weizsacker = 0.125 * grad_rho_sq / rho;
    let pauli_d = max(kinetic_tau - tau_weizsacker, 0.0);
    let dh = 2.871234 * pow(rho, 1.6666667);
    let chi = pauli_d / max(dh, 1.0e-8);
    return 1.0 / (1.0 + chi * chi);
}

fn qnt07_brillouin_tight_binding_band(k_crystal: vec3<f32>, lattice_a: f32, hopping_t_ev: f32, onsite_e0_ev: f32) -> f32 {
    let ka = k_crystal * max(lattice_a, 0.5);
    return onsite_e0_ev - 2.0 * hopping_t_ev * (cos(ka.x) + cos(ka.y) + cos(ka.z));
}

fn qnt08_tdse_potential_kick(psi_re_im: vec2<f32>, potential_hartree: f32, dt_au: f32) -> vec2<f32> {
    let theta = -potential_hartree * dt_au;
    let c = cos(theta);
    let s = sin(theta);
    return vec2<f32>(psi_re_im.x * c - psi_re_im.y * s, psi_re_im.x * s + psi_re_im.y * c);
}

fn qnt09_husimi_q_phase_space(q_au: f32, p_au: f32, q0_au: f32, p0_au: f32, sigma_q: f32) -> f32 {
    let s2 = max(sigma_q * sigma_q, 1.0e-3);
    let dq = q_au - q0_au;
    let dp = p_au - p0_au;
    return (1.0 / (2.0 * ETALON_PI)) * exp(-0.5 * (dq * dq / s2 + dp * dp * s2));
}

fn qnt10_wigner_phase_space_n01(q_au: f32, p_au: f32, excited_mix: f32) -> f32 {
    let r2 = q_au * q_au + p_au * p_au;
    let w0 = (1.0 / ETALON_PI) * exp(-r2);
    let w1 = (1.0 / ETALON_PI) * (2.0 * r2 - 1.0) * exp(-r2);
    return mix(w0, w1, clamp(excited_mix, 0.0, 1.0));
}

fn qnt11_lindblad_qubit_decoherence(rho_diag_off: vec4<f32>, gamma_t1: f32, gamma_phi: f32, dt: f32) -> vec4<f32> {
    let p1 = clamp(rho_diag_off.y * exp(-max(gamma_t1, 0.0) * max(dt, 0.0)), 0.0, 1.0);
    let p0 = 1.0 - p1;
    let coh_decay = exp(-(0.5 * max(gamma_t1, 0.0) + max(gamma_phi, 0.0)) * max(dt, 0.0));
    return vec4<f32>(p0, p1, rho_diag_off.z * coh_decay, rho_diag_off.w * coh_decay);
}

fn qnt12_fmo_radical_pair_yield(omega_larmor: f32, hyperfine_a: f32, theta_mag_rad: f32, rate_k: f32) -> f32 {
    let eff_split = omega_larmor + hyperfine_a * cos(theta_mag_rad);
    let k2 = max(rate_k * rate_k, 1.0e-6);
    return 0.25 + 0.25 * (k2 / (k2 + eff_split * eff_split));
}

fn qnt13_qforge_qubit_rz_ry_step(amp0_re_im: vec2<f32>, amp1_re_im: vec2<f32>, theta_y: f32) -> array<vec2<f32>, 2> {
    let c = cos(0.5 * theta_y);
    let s = sin(0.5 * theta_y);
    let out0 = amp0_re_im * c - amp1_re_im * s;
    let out1 = amp0_re_im * s + amp1_re_im * c;
    return array<vec2<f32>, 2>(out0, out1);
}

fn qnt14_zeeman_triplet_stokes_emf4(
    lambdas_nm: vec4<f32>,
    line_center_nm: f32,
    b_tesla: f32,
    cos_theta_b: f32,
    line_width_nm: f32
) -> array<vec4<f32>, 2> {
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

fn qnt14_bloch_sphere_vector(amp0_re_im: vec2<f32>, amp1_re_im: vec2<f32>) -> vec3<f32> {
    let bx = 2.0 * (amp0_re_im.x * amp1_re_im.x + amp0_re_im.y * amp1_re_im.y);
    let by = 2.0 * (amp0_re_im.x * amp1_re_im.y - amp0_re_im.y * amp1_re_im.x);
    let bz = dot(amp0_re_im, amp0_re_im) - dot(amp1_re_im, amp1_re_im);
    return safe_normalize3(vec3<f32>(bx, by, bz), vec3<f32>(0.0, 0.0, 1.0));
}
