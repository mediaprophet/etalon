import etalon::anvil::overrides::{SANCTUARY_VIS_ONLY_GATE};
import etalon::std::math::{ETALON_INV_PI};
import etalon::std::emf_core::{emf_jakob_hanika_reflectance4};

// BIO-01..02: Connolly solvent-excluded smooth molecular surface & Debye-Huckel Poisson-Boltzmann potential (kT/e)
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
    let sdfa = da - atom_a_xyzr.w;
    let sdfb = db - atom_b_xyzr.w;
    let probe_k = 1.4;
    let h = clamp(0.5 + 0.5 * (sdfb - sdfa) / probe_k, 0.0, 1.0);
    let connolly_sdf = mix(sdfb, sdfa, h) - probe_k * h * (1.0 - h);
    let bjerrum_ang = 7.14;
    let phi_kt = bjerrum_ang * (
        (charge_a_e / da) * exp(-kappa_inv_angstrom * da) +
        (charge_b_e / db) * exp(-kappa_inv_angstrom * db)
    );
    return vec2<f32>(connolly_sdf, phi_kt);
}

// BIO-05: Forster Resonance Energy Transfer (FRET) efficiency E = 1 / (1 + (r / R0)^6) & donor/acceptor 4-lane spectral shift
fn bio05_fret_spectral_emission4(
    lambdas_nm: vec4<f32>,
    separation_nm: f32,
    forster_r0_nm: f32,
    donor_peak_nm: f32,
    acceptor_peak_nm: f32
) -> vec4<f32> {
    let ratio = max(separation_nm, 0.1) / max(forster_r0_nm, 0.5);
    let r2 = ratio * ratio;
    let r6 = r2 * r2 * r2;
    let eff = 1.0 / (1.0 + r6);
    let d_band = exp(-0.5 * pow((lambdas_nm - vec4<f32>(donor_peak_nm)) * 0.045, vec4<f32>(2.0)));
    let a_band = exp(-0.5 * pow((lambdas_nm - vec4<f32>(acceptor_peak_nm)) * 0.040, vec4<f32>(2.0)));
    return d_band * (1.0 - eff) + a_band * eff;
}

// BIO-08 & Cutaneous 0-Mesh Pathology: Bistable Gray-Scott Laplace-Beltrami reaction-diffusion step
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

// BIO-20..22: Clinical LPS DICOM Hounsfield Unit windowing
fn bio20_dicom_hounsfield_window(hu_value: f32, window_center_hu: f32, window_width_hu: f32) -> f32 {
    let half_w = max(window_width_hu * 0.5, 1.0);
    return clamp((hu_value - (window_center_hu - half_w)) / (2.0 * half_w), 0.0, 1.0);
}

// BIO-24: Viscohyperelastic Neo-Hookean tetrahedral strain energy & Jacobian det(F) > 0 safety barrier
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

// BIO-26..28: Constitutive ITA-calibrated Melanin + Oxy/Deoxy-Hemoglobin 4-lane .emf dermis/epidermis reflectance
fn bio26_skin_melanin_hemoglobin_emf4(
    lambdas_nm: vec4<f32>,
    melanin_fraction: f32,
    hemoglobin_fraction: f32,
    oxygenation_spo2: f32,
    dermis_thickness_mm: f32
) -> vec4<f32> {
    let wl_um = max(lambdas_nm * 0.001, vec4<f32>(0.30));
    let sigma_mel = pow(vec4<f32>(0.55) / wl_um, vec4<f32>(3.33)) * clamp(melanin_fraction, 0.002, 0.45) * 38.0;
    let hb_soret = exp(-0.5 * pow((lambdas_nm - vec4<f32>(420.0)) * 0.055, vec4<f32>(2.0))) * 14.0;
    let hbo2_q = (
        exp(-0.5 * pow((lambdas_nm - vec4<f32>(542.0)) * 0.08, vec4<f32>(2.0))) +
        exp(-0.5 * pow((lambdas_nm - vec4<f32>(577.0)) * 0.09, vec4<f32>(2.0)))
    ) * 3.8;
    let hbr_q = exp(-0.5 * pow((lambdas_nm - vec4<f32>(555.0)) * 0.055, vec4<f32>(2.0))) * 4.2 +
                exp(-0.5 * pow((lambdas_nm - vec4<f32>(760.0)) * 0.035, vec4<f32>(2.0))) * 0.65;
    let spo2 = clamp(oxygenation_spo2, 0.0, 1.0);
    let sigma_hb = (hb_soret + mix(hbr_q, hbo2_q, spo2)) * clamp(hemoglobin_fraction, 0.001, 0.12);
    let mu_s_prime = pow(vec4<f32>(0.55) / wl_um, vec4<f32>(1.45)) * 2.2;
    let mu_a = max(sigma_mel + sigma_hb, vec4<f32>(0.015)) * max(dermis_thickness_mm, 0.4);
    let ratio = mu_a / max(mu_s_prime, vec4<f32>(0.05));
    let km_refl = vec4<f32>(1.0) + ratio - sqrt(max(ratio * (ratio + vec4<f32>(2.0)), vec4<f32>(0.0)));
    return clamp(km_refl, vec4<f32>(0.01), vec4<f32>(0.96));
}

// BIO-30: Fiduciary NaturalPerson Sanctuary Shield (Sphere::Selfhood)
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
