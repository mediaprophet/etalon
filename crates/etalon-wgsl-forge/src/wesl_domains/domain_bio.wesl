import etalon::anvil::overrides::{SANCTUARY_VIS_ONLY_GATE};
import etalon::std::math::{ETALON_INV_PI};
import etalon::std::emf_core::{emf_jakob_hanika_reflectance4};
import etalon::std::emf_shifts::{emf_planck_spectral_radiance4};

fn bio01_ses_connolly_smooth_min(sdf_a: f32, sdf_b: f32, solvent_probe_ang: f32) -> f32 {
    let k = max(solvent_probe_ang, 0.2);
    let h = clamp(0.5 + 0.5 * (sdf_b - sdf_a) / k, 0.0, 1.0);
    return mix(sdf_b, sdf_a, h) - k * h * (1.0 - h);
}

fn bio02_connolly_pb_potential(
    pos_angstrom: vec3<f32>,
    atom_a_xyzr: vec4<f32>,
    atom_b_xyzr: vec4<f32>,
    charge_a_e: f32,
    charge_b_e: f32,
    kappa_inv_angstrom: f32
) -> vec2<f32> {
    let da = max(length(pos_angstrom - atom_a_xyzr.xyz), 0.25);
    let db = max(length(pos_angstrom - atom_b_xyzr.xyz), 0.25);
    let connolly_sdf = bio01_ses_connolly_smooth_min(da - atom_a_xyzr.w, db - atom_b_xyzr.w, 1.4);
    let phi_kt = 7.14 * (
        (charge_a_e / da) * exp(-kappa_inv_angstrom * da) +
        (charge_b_e / db) * exp(-kappa_inv_angstrom * db)
    );
    return vec2<f32>(connolly_sdf, phi_kt);
}

fn bio03_ribbon_frenet_helix_radius(ss_class_u32: u32, residue_phase01: f32) -> vec2<f32> {
    let is_helix = ss_class_u32 == 1u;
    let is_sheet = ss_class_u32 == 2u;
    let width_ang = select(select(0.45, 2.2, is_sheet), 1.65, is_helix);
    let thick_ang = select(0.45, 0.32, is_helix || is_sheet);
    let arrow_taper = select(1.0, max(1.35 * (1.0 - residue_phase01), 0.15), is_sheet && (residue_phase01 > 0.7));
    return vec2<f32>(width_ang * arrow_taper, thick_ang);
}

fn bio04_idr_conformational_rmsd_blend(conf_a: vec3<f32>, conf_b: vec3<f32>, boltzmann_dE_kt: f32) -> vec3<f32> {
    let w_b = 1.0 / (1.0 + exp(clamp(boltzmann_dE_kt, -15.0, 15.0)));
    return mix(conf_a, conf_b, w_b);
}

fn bio05_fret_spectral_emission4(
    lambdas_nm: vec4<f32>,
    separation_nm: f32,
    forster_r0_nm: f32,
    donor_peak_nm: f32,
    acceptor_peak_nm: f32
) -> vec4<f32> {
    let ratio = max(separation_nm, 0.1) / max(forster_r0_nm, 0.5);
    let r2 = ratio * ratio;
    let eff = 1.0 / (1.0 + r2 * r2 * r2);
    let d_donor = (lambdas_nm - vec4<f32>(donor_peak_nm)) * 0.045;
    let d_acc = (lambdas_nm - vec4<f32>(acceptor_peak_nm)) * 0.040;
    let d_band = exp(-0.5 * (d_donor * d_donor));
    let a_band = exp(-0.5 * (d_acc * d_acc));
    return d_band * (1.0 - eff) + a_band * eff;
}

fn bio05_ligand_pocket_lj_coulomb_kcal(r_ang: f32, r_min_ang: f32, eps_kcal: f32, q_prod_e2: f32) -> f32 {
    let u = clamp(max(r_min_ang, 0.5) / max(r_ang, 0.6), 0.0, 2.2);
    let u6 = pow(u, 6.0);
    let lj = max(eps_kcal, 0.0) * (u6 * u6 - 2.0 * u6);
    let coulomb = 83.0 * q_prod_e2 / max(r_ang * r_ang, 0.36);
    return clamp(lj + coulomb, -50.0, 200.0);
}

fn bio06_jablonski_stokes_fluorescence4(lambdas_nm: vec4<f32>, excite_nm: f32, stokes_shift_nm: f32, quantum_yield: f32) -> vec4<f32> {
    let emit_peak = excite_nm + max(stokes_shift_nm, 5.0);
    let d_em = (lambdas_nm - vec4<f32>(emit_peak)) * 0.038;
    return exp(-0.5 * (d_em * d_em)) * clamp(quantum_yield, 0.0, 1.0);
}

fn bio07_helfrich_membrane_bending_energy(mean_curv_h: f32, spont_curv_c0: f32, gauss_curv_k: f32, kappa_kt: f32) -> f32 {
    let dh = mean_curv_h - spont_curv_c0;
    return 2.0 * max(kappa_kt, 0.0) * dh * dh - 0.8 * max(kappa_kt, 0.0) * gauss_curv_k;
}

fn bio08_reaction_diffusion_step(
    uv_conc: vec2<f32>,
    laplacian_uv: vec2<f32>,
    diff_rates: vec2<f32>,
    feed_f: f32,
    kill_k: f32,
    dt: f32
) -> vec2<f32> {
    let u = clamp(uv_conc.x, 0.0, 1.0);
    let v = clamp(uv_conc.y, 0.0, 1.0);
    let uvv = u * v * v;
    let du = fma(diff_rates.x, laplacian_uv.x, -uvv + feed_f * (1.0 - u));
    let dv = fma(diff_rates.y, laplacian_uv.y, uvv - (feed_f + kill_k) * v);
    return clamp(uv_conc + vec2<f32>(du, dv) * dt, vec2<f32>(0.0), vec2<f32>(1.0));
}

fn bio08_cryoem_ctf_contrast(spatial_freq_inv_ang: f32, defocus_ang: f32, lambda_e_ang: f32) -> f32 {
    let s2 = spatial_freq_inv_ang * spatial_freq_inv_ang;
    let chi = 3.14159265 * lambda_e_ang * defocus_ang * s2;
    return -sin(chi) * exp(-s2 * 18.0);
}

fn bio09_turing_morphogen_activator_inhibitor(act_a: f32, inhibitor_h: f32, lap_ah: vec2<f32>, dt: f32) -> vec2<f32> {
    let a = max(act_a, 1.0e-3);
    let h = max(inhibitor_h, 1.0e-3);
    let da = 0.02 * lap_ah.x + (a * a / h) - a + 0.01;
    let dh = 0.45 * lap_ah.y + a * a - 1.2 * h;
    return max(vec2<f32>(a, h) + vec2<f32>(da, dh) * dt, vec2<f32>(0.0));
}

fn bio10_actin_treadmilling_length(len_um: f32, g_actin_umolar: f32, crit_conc_umolar: f32, k_on: f32, dt: f32) -> f32 {
    let dlen = k_on * (g_actin_umolar - crit_conc_umolar) * 0.0027;
    return max(len_um + dlen * dt, 0.02);
}

fn bio11_mitotic_cytokinesis_furrow_r(base_r_um: f32, z_norm_m1_1: f32, contract_ring01: f32) -> f32 {
    let pinch = clamp(contract_ring01, 0.0, 0.98) * exp(-z_norm_m1_1 * z_norm_m1_1 * 12.0);
    return max(base_r_um * (1.0 - pinch), 0.05);
}

fn bio12_yaptaz_mechanotransduction_ratio(substrate_stiffness_kpa: f32, cell_spread_area_um2: f32) -> f32 {
    let e_term = substrate_stiffness_kpa / max(substrate_stiffness_kpa + 8.0, 1.0);
    let a_term = cell_spread_area_um2 / max(cell_spread_area_um2 + 900.0, 1.0);
    return clamp(0.35 + 2.4 * e_term * a_term, 0.2, 3.5);
}

fn bio13_angiogenesis_vegf_poiseuille_flow(vegf_grad: vec3<f32>, radius_um: f32, dp_pa: f32, length_um: f32) -> vec4<f32> {
    let tip = vegf_grad * inverseSqrt(max(dot(vegf_grad, vegf_grad), 1.0e-6));
    let r = max(radius_um, 1.0);
    let q_flow = (3.14159265 * r * r * r * r * dp_pa) / max(8.0 * 0.0035 * max(length_um, 1.0), 1.0e-4);
    return vec4<f32>(tip, q_flow);
}

fn bio14_biofilm_quorum_ahl_switch(cell_density01: f32, ahl_conc: f32, hill_kd: f32) -> f32 {
    let a2 = ahl_conc * ahl_conc;
    let kd2 = max(hill_kd * hill_kd, 1.0e-4);
    return clamp(cell_density01 * (a2 / (kd2 + a2)), 0.0, 1.0);
}

fn bio15_rna_velocity_splice_step(unspliced_u: f32, spliced_s: f32, beta_splice: f32, gamma_deg: f32) -> f32 {
    return max(beta_splice, 0.0) * max(unspliced_u, 0.0) - max(gamma_deg, 0.0) * max(spliced_s, 0.0);
}

fn bio16_chromatin_hic_contact_prob(genomic_sep_kb: f32, tad_insulation01: f32) -> f32 {
    let s = max(genomic_sep_kb, 1.0);
    return pow(s, -1.08) * (1.0 - 0.75 * clamp(tad_insulation01, 0.0, 1.0));
}

fn bio17_dic_nomarski_shear_intensity(phase_a_rad: f32, phase_b_rad: f32, bias_rad: f32) -> f32 {
    let dphi = 0.5 * (phase_a_rad - phase_b_rad + bias_rad);
    let s_dphi = sin(dphi);
    return s_dphi * s_dphi;
}

fn bio18_histopathology_he_beer_lambert(hematoxylin_od: f32, eosin_od: f32) -> vec3<f32> {
    let od_rgb = vec3<f32>(0.65, 0.70, 0.29) * max(hematoxylin_od, 0.0)
               + vec3<f32>(0.07, 0.99, 0.11) * max(eosin_od, 0.0);
    return exp(-od_rgb * 2.302585);
}

fn bio19_dicom_cinematic_transfer_tf(hu_val: f32, bone_thresh_hu: f32, soft_center_hu: f32) -> vec4<f32> {
    let bone_a = smoothstep(bone_thresh_hu - 80.0, bone_thresh_hu + 180.0, hu_val);
    let d_hu = (hu_val - soft_center_hu) / 55.0;
    let soft_a = exp(-0.5 * (d_hu * d_hu)) * 0.38;
    let rgb = mix(vec3<f32>(0.78, 0.24, 0.20), vec3<f32>(0.94, 0.91, 0.84), bone_a);
    return vec4<f32>(rgb, clamp(max(bone_a, soft_a), 0.0, 1.0));
}

fn bio20_dicom_hounsfield_window(hu_value: f32, window_center_hu: f32, window_width_hu: f32) -> f32 {
    let half_w = max(window_width_hu * 0.5, 1.0);
    return clamp((hu_value - (window_center_hu - half_w)) / (2.0 * half_w), 0.0, 1.0);
}

fn bio20_doppler_ultrasound_freq_shift(carrier_mhz: f32, blood_vel_ms: f32, cos_beam: f32) -> vec2<f32> {
    let df_khz = (2.0 * carrier_mhz * blood_vel_ms * cos_beam) / 1.540;
    let shear_kpa = 3.0 * pow(max(abs(blood_vel_ms) * 2.0, 0.5), 2.0);
    return vec2<f32>(df_khz, shear_kpa);
}

fn bio21_bidomain_ecgi_dipole_potential(obs_mm: vec3<f32>, dipole_pos_mm: vec3<f32>, dipole_moment: vec3<f32>, sigma_ms_mm: f32) -> f32 {
    let r = obs_mm - dipole_pos_mm;
    let r2 = max(dot(r, r), 4.0);
    return dot(dipole_moment, r) / (12.56637 * max(sigma_ms_mm, 1.0e-3) * r2 * sqrt(r2));
}

fn bio22_proton_bragg_peak_dose_gy(depth_cm: f32, range_r0_cm: f32, entrance_dose_gy: f32) -> f32 {
    let rem = range_r0_cm - depth_cm;
    let plateau = select(0.0, 1.0 / pow(max(rem, 0.08), 0.42), rem > -0.15);
    let distal_falloff = 1.0 - smoothstep(-0.05, 0.25, depth_cm - range_r0_cm);
    return max(entrance_dose_gy, 0.0) * plateau * distal_falloff * 0.45;
}

fn bio23_empirical_morph_procrustes_residual(pred_mm: vec3<f32>, landmark_mm: vec3<f32>, sigma_mm: f32) -> f32 {
    let err = length(pred_mm - landmark_mm);
    return err / max(sigma_mm, 0.1);
}

fn bio24_neohookean_tet_energy_det(
    col0: vec3<f32>,
    col1: vec3<f32>,
    col2: vec3<f32>,
    mu_shear_kpa: f32,
    lambda_bulk_kpa: f32
) -> vec2<f32> {
    let det_f = dot(col0, cross(col1, col2));
    let safe_j = max(det_f, 1.0e-4);
    let i1 = dot(col0, col0) + dot(col1, col1) + dot(col2, col2);
    let log_j = log(safe_j);
    let psi = 0.5 * mu_shear_kpa * (i1 - 3.0) - mu_shear_kpa * log_j + 0.5 * lambda_bulk_kpa * log_j * log_j;
    return vec2<f32>(max(psi, 0.0), det_f);
}

fn bio25_pennate_hill_muscle_force(activation01: f32, norm_fiber_len: f32, norm_vel: f32, pennation_rad: f32, f_max_n: f32) -> f32 {
    let d_fl = (norm_fiber_len - 1.0) / 0.45;
    let fl = exp(-(d_fl * d_fl));
    let fv = clamp((1.0 - norm_vel) / max(1.0 + 2.5 * max(norm_vel, -0.35), 0.15), 0.0, 1.6);
    let fp = max(norm_fiber_len - 1.0, 0.0) * max(norm_fiber_len - 1.0, 0.0) * 1.8;
    return max(f_max_n, 0.0) * (clamp(activation01, 0.0, 1.0) * fl * fv + fp) * cos(pennation_rad);
}

fn bio26_skin_melanin_hemoglobin_emf4(
    lambdas_nm: vec4<f32>,
    melanin_fraction: f32,
    hemoglobin_fraction: f32,
    oxygenation_spo2: f32,
    dermis_thickness_mm: f32
) -> vec4<f32> {
    let wl_um = max(lambdas_nm * 0.001, vec4<f32>(0.30));
    let sigma_mel = pow(vec4<f32>(0.55) / wl_um, vec4<f32>(3.33)) * clamp(melanin_fraction, 0.002, 0.45) * 38.0;
    let d_soret = (lambdas_nm - vec4<f32>(420.0)) * 0.055;
    let hb_soret = exp(-0.5 * (d_soret * d_soret)) * 14.0;
    let d_q542 = (lambdas_nm - vec4<f32>(542.0)) * 0.08;
    let d_q577 = (lambdas_nm - vec4<f32>(577.0)) * 0.09;
    let hbo2_q = (
        exp(-0.5 * (d_q542 * d_q542)) +
        exp(-0.5 * (d_q577 * d_q577))
    ) * 3.8;
    let d_q555 = (lambdas_nm - vec4<f32>(555.0)) * 0.055;
    let d_q760 = (lambdas_nm - vec4<f32>(760.0)) * 0.035;
    let hbr_q = exp(-0.5 * (d_q555 * d_q555)) * 4.2 +
                exp(-0.5 * (d_q760 * d_q760)) * 0.65;
    let sigma_hb = (hb_soret + mix(hbr_q, hbo2_q, clamp(oxygenation_spo2, 0.0, 1.0))) * clamp(hemoglobin_fraction, 0.001, 0.12);
    let mu_s_prime = pow(vec4<f32>(0.55) / wl_um, vec4<f32>(1.45)) * 2.2;
    let mu_a = max(sigma_mel + sigma_hb, vec4<f32>(0.015)) * max(dermis_thickness_mm, 0.4);
    let ratio = mu_a / max(mu_s_prime, vec4<f32>(0.05));
    let km_refl = vec4<f32>(1.0) + ratio - sqrt(max(ratio * (ratio + vec4<f32>(2.0)), vec4<f32>(0.0)));
    return clamp(km_refl, vec4<f32>(0.01), vec4<f32>(0.96));
}

fn bio27_skin_dipole_diffusion_bssrdf(r_mm: f32, mfp_mm: vec3<f32>) -> vec3<f32> {
    let d = max(mfp_mm, vec3<f32>(0.05));
    let r = max(r_mm, 0.02);
    return exp(-vec3<f32>(r) / d) / max(vec3<f32>(r) * d * 6.2831853, vec3<f32>(1.0e-4));
}

fn bio28_ocular_cornea_iris_refract(incident_dir: vec3<f32>, cornea_normal: vec3<f32>, pupil_r_mm: f32, iris_hit_r_mm: f32) -> vec4<f32> {
    let eta = 1.0 / 1.376;
    let cosi = -dot(cornea_normal, incident_dir);
    let k = max(1.0 - eta * eta * (1.0 - cosi * cosi), 0.0);
    let refr = eta * incident_dir + (eta * cosi - sqrt(k)) * cornea_normal;
    let in_pupil = step(iris_hit_r_mm, max(pupil_r_mm, 0.5));
    return vec4<f32>(refr, in_pupil);
}

fn bio29_endotherm_lwir_skin_emission4(lambdas_lwir_nm: vec4<f32>, core_temp_k: f32, perfusion01: f32, ambient_k: f32) -> vec4<f32> {
    let t_skin = mix(ambient_k + 2.0, core_temp_k, 0.55 + 0.42 * clamp(perfusion01, 0.0, 1.0));
    return vec4<f32>(0.98) * emf_planck_spectral_radiance4(lambdas_lwir_nm, t_skin, 310.0);
}

fn bio30_natural_person_sanctuary_shield(
    raw_biometric_radiance4: vec4<f32>,
    lambdas_nm: vec4<f32>,
    is_living_natural_person: bool,
    explicit_local_clinical_session: bool
) -> vec4<f32> {
    let anonymized_silhouette = emf_jakob_hanika_reflectance4(vec3<f32>(0.0, 0.0, -0.35), lambdas_nm) * (0.28 * ETALON_INV_PI);
    let block_egress = is_living_natural_person && (SANCTUARY_VIS_ONLY_GATE || (!explicit_local_clinical_session));
    return select(raw_biometric_radiance4, anonymized_silhouette, block_egress);
}
