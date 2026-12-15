import etalon::std::math::{ETALON_PI, ETALON_TAU, safe_normalize3};
import etalon::std::emf_core::{emf_enforce_stokes_passivity};
import etalon::std::emf_shifts::{emf_planck_spectral_radiance4, emf_doppler_shift_wavelengths4};

fn cos01_symplectic_kdk_step(
    pos: vec3<f32>,
    vel: vec3<f32>,
    accel0: vec3<f32>,
    attractor_pos: vec3<f32>,
    gm: f32,
    softening_eps2: f32,
    dt: f32
) -> array<vec3<f32>, 2> {
    let v_half = vel + accel0 * (0.5 * dt);
    let pos_next = pos + v_half * dt;
    let r_vec = attractor_pos - pos_next;
    let r2 = dot(r_vec, r_vec) + max(softening_eps2, 1.0e-6);
    let inv_r = inverseSqrt(r2);
    let accel1 = r_vec * (gm * inv_r * inv_r * inv_r);
    let vel_next = v_half + accel1 * (0.5 * dt);
    return array<vec3<f32>, 2>(pos_next, vel_next);
}

fn cos02_cr3bp_jacobi_potential(pos_rot: vec3<f32>, mu_mass_ratio: f32) -> f32 {
    let mu = clamp(mu_mass_ratio, 1.0e-6, 0.5);
    let r1 = length(pos_rot - vec3<f32>(-mu, 0.0, 0.0));
    let r2 = length(pos_rot - vec3<f32>(1.0 - mu, 0.0, 0.0));
    return 0.5 * (pos_rot.x * pos_rot.x + pos_rot.y * pos_rot.y) + (1.0 - mu) / max(r1, 1.0e-4) + mu / max(r2, 1.0e-4);
}

fn cos03_airless_lommel_seeliger_surge(cos_i: f32, cos_e: f32, phase_rad: f32, surge_amp: f32) -> f32 {
    let mu0 = max(cos_i, 1.0e-4);
    let mu = max(cos_e, 1.0e-4);
    let surge = 1.0 + max(surge_amp, 0.0) * exp(-abs(phase_rad) * 8.0);
    return (mu0 / (mu0 + mu)) * surge;
}

fn cos04_planetary_ring_optical_depth(radius_norm: f32, view_cos: f32, wave_freq: f32) -> f32 {
    let cassini_gap = 1.0 - 0.85 * exp(-pow((radius_norm - 0.68) * 32.0, 2.0));
    let density_wave = 0.75 + 0.25 * sin(radius_norm * max(wave_freq, 1.0));
    let tau = max(cassini_gap * density_wave, 0.0);
    return 1.0 - exp(-tau / max(abs(view_cos), 0.05));
}

fn cos05_jovian_zonal_methane_band4(lambdas_nm: vec4<f32>, lat_rad: f32, jet_count: f32, ch4_depth: f32) -> vec4<f32> {
    let zone = 0.5 + 0.5 * cos(lat_rad * max(jet_count, 2.0));
    let ch4_725 = exp(-0.5 * pow((lambdas_nm - vec4<f32>(725.0)) * 0.05, vec4<f32>(2.0)));
    let ch4_619 = exp(-0.5 * pow((lambdas_nm - vec4<f32>(619.0)) * 0.06, vec4<f32>(2.0))) * 0.5;
    let base4 = mix(vec4<f32>(0.55, 0.42, 0.30, 0.25), vec4<f32>(0.85, 0.80, 0.72, 0.65), zone);
    return base4 * exp(-max(ch4_depth, 0.0) * (ch4_725 + ch4_619));
}

fn cos06_cometary_dust_ion_tail4(lambdas_nm: vec4<f32>, dist_au: f32, beta_rad_press: f32, ion_alignment: f32) -> vec4<f32> {
    let sublimation = 1.0 / max(dist_au * dist_au, 0.04);
    let dust4 = vec4<f32>(1.0, 0.92, 0.78, 0.65) * clamp(beta_rad_press, 0.0, 2.0);
    let co_plus = exp(-0.5 * pow((lambdas_nm - vec4<f32>(427.0)) * 0.08, vec4<f32>(2.0))) * max(ion_alignment, 0.0);
    return (dust4 * 0.5 + co_plus * 1.4) * sublimation;
}

fn cos07_hapke_regolith_emf4(
    single_scatter_albedo4: vec4<f32>,
    cos_i: f32,
    cos_e: f32,
    phase_angle_rad: f32,
    surge_b0: f32,
    surge_width_h: f32
) -> vec4<f32> {
    let mu0 = max(cos_i, 1.0e-4);
    let mu = max(cos_e, 1.0e-4);
    let b_opposition = surge_b0 / (1.0 + tan(0.5 * clamp(phase_angle_rad, 0.0, ETALON_PI * 0.99)) / max(surge_width_h, 0.005));
    let p_phase = 1.0 + b_opposition;
    let gamma4 = sqrt(max(vec4<f32>(1.0) - single_scatter_albedo4, vec4<f32>(1.0e-5)));
    let h0 = (vec4<f32>(1.0) + vec4<f32>(2.0 * mu0)) / (vec4<f32>(1.0) + gamma4 * (2.0 * mu0));
    let he = (vec4<f32>(1.0) + vec4<f32>(2.0 * mu)) / (vec4<f32>(1.0) + gamma4 * (2.0 * mu));
    let refl = (single_scatter_albedo4 / (4.0 * ETALON_PI)) * (mu0 / (mu0 + mu)) * (vec4<f32>(p_phase) + h0 * he - vec4<f32>(1.0));
    return clamp(refl, vec4<f32>(0.0), vec4<f32>(1.0));
}

fn cos08_stellar_eddington_limb_darkening4(lambdas_nm: vec4<f32>, teff_k: f32, cos_limb_mu: f32, granule_cell: f32) -> vec4<f32> {
    let mu = clamp(cos_limb_mu, 0.0, 1.0);
    let u_limb = clamp(650.0 / max(lambdas_nm, vec4<f32>(300.0)), vec4<f32>(0.2), vec4<f32>(0.92));
    let limb = vec4<f32>(1.0) - u_limb * (1.0 - mu);
    let t_mod = max(teff_k, 2200.0) * (0.96 + 0.08 * clamp(granule_cell, 0.0, 1.0));
    return emf_planck_spectral_radiance4(lambdas_nm, t_mod, 5778.0) * limb;
}

fn cos09_aurora_forbidden_lines_emf4(lambdas_nm: vec4<f32>, altitude_km: f32, precip_flux: f32) -> vec4<f32> {
    let h = clamp(altitude_km, 85.0, 350.0);
    let w_green_557 = exp(-0.5 * pow((h - 115.0) / 18.0, 2.0))
                    * exp(-0.5 * pow((lambdas_nm - vec4<f32>(557.7)) * 0.22, vec4<f32>(2.0)));
    let w_red_630 = smoothstep(160.0, 240.0, h)
                  * exp(-0.5 * pow((lambdas_nm - vec4<f32>(630.0)) * 0.18, vec4<f32>(2.0))) * 0.55;
    let w_violet_428 = exp(-0.5 * pow((h - 102.0) / 14.0, 2.0))
                     * exp(-0.5 * pow((lambdas_nm - vec4<f32>(427.8)) * 0.20, vec4<f32>(2.0))) * 0.42;
    return (w_green_557 + w_red_630 + w_violet_428) * max(precip_flux, 0.0);
}

fn cos10_gaia_parsec_airy_star_psf(offset_rad: f32, aperture_d_over_lambda: f32, mag_flux: f32) -> f32 {
    let x = max(abs(offset_rad) * max(aperture_d_over_lambda, 100.0), 1.0e-4);
    let airy_approx = exp(-0.42 * x * x) + 0.018 * pow(cos(x), 2.0) / (1.0 + x * x * x);
    return max(mag_flux, 0.0) * airy_approx;
}

fn cos11_constellation_geodesic_arc_aa(star_dir: vec3<f32>, seg_a_dir: vec3<f32>, seg_b_dir: vec3<f32>, width_rad: f32) -> f32 {
    let n_plane = safe_normalize3(cross(seg_a_dir, seg_b_dir), vec3<f32>(0.0, 1.0, 0.0));
    let lat_err = abs(asin(clamp(dot(star_dir, n_plane), -1.0, 1.0)));
    let in_span = step(dot(seg_a_dir, seg_b_dir), min(dot(star_dir, seg_a_dir), dot(star_dir, seg_b_dir)));
    return (1.0 - smoothstep(width_rad * 0.5, width_rad, lat_err)) * in_span;
}

fn cos12_exoplanet_transit_depth4(lambdas_nm: vec4<f32>, rp_over_rs: f32, scale_height_norm: f32) -> vec4<f32> {
    let rayleigh_atm = scale_height_norm * pow(vec4<f32>(550.0) / max(lambdas_nm, vec4<f32>(300.0)), vec4<f32>(4.0));
    let na_doublet = scale_height_norm * 2.5 * exp(-0.5 * pow((lambdas_nm - vec4<f32>(589.3)) * 0.25, vec4<f32>(2.0)));
    let r_eff = clamp(rp_over_rs + rayleigh_atm + na_doublet, vec4<f32>(0.0), vec4<f32>(0.99));
    return vec4<f32>(1.0) - r_eff * r_eff;
}

fn cos13_nebula_balmer_oiii_emission4(lambdas_nm: vec4<f32>, h_alpha_em: f32, oiii_em: f32, dust_tau: f32) -> vec4<f32> {
    let d_ha = (lambdas_nm - vec4<f32>(656.3)) * 0.15;
    let d_oiii = (lambdas_nm - vec4<f32>(500.7)) * 0.16;
    let ha = exp(-0.5 * (d_ha * d_ha)) * max(h_alpha_em, 0.0);
    let oiii = exp(-0.5 * (d_oiii * d_oiii)) * max(oiii_em, 0.0);
    let ext = exp(-max(dust_tau, 0.0) * pow(vec4<f32>(550.0) / max(lambdas_nm, vec4<f32>(300.0)), vec4<f32>(1.3)));
    return (ha + oiii) * ext;
}

fn cos14_synchrotron_powerlaw_stokes(freq_norm: f32, spectral_index_p: f32, b_perp_angle_rad: f32) -> vec4<f32> {
    let p = clamp(spectral_index_p, 1.5, 4.0);
    let intensity = pow(max(freq_norm, 0.05), -0.5 * (p - 1.0));
    let pi_frac = (p + 1.0) / (p + 7.0 / 3.0);
    let q = intensity * pi_frac * cos(2.0 * b_perp_angle_rad);
    let u = intensity * pi_frac * sin(2.0 * b_perp_angle_rad);
    return vec4<f32>(intensity, emf_enforce_stokes_passivity(max(intensity, 1.0e-6), vec3<f32>(q, u, 0.0)));
}

fn cos15_pulsar_relativistic_beaming(beta_jet: f32, cos_view_theta: f32, pulse_phase01: f32, cone_width: f32) -> f32 {
    let b = clamp(beta_jet, 0.0, 0.995);
    let gamma = inverseSqrt(max(1.0 - b * b, 1.0e-4));
    let doppler = 1.0 / max(gamma * (1.0 - b * cos_view_theta), 0.05);
    let d_pulse = sin(ETALON_PI * pulse_phase01) / max(cone_width, 0.02);
    let pulse = exp(-0.5 * (d_pulse * d_pulse));
    return doppler * doppler * doppler * pulse;
}

fn cos16_kerr_horizon_isco_radii(spin_a: f32) -> vec2<f32> {
    let a = clamp(abs(spin_a), 0.0, 0.998);
    let r_plus = 1.0 + sqrt(max(1.0 - a * a, 0.0));
    let z1 = 1.0 + pow(1.0 - a * a, 0.3333333) * (pow(1.0 + a, 0.3333333) + pow(max(1.0 - a, 0.0), 0.3333333));
    let z2 = sqrt(3.0 * a * a + z1 * z1);
    let r_isco = 3.0 + z2 - sqrt(max((3.0 - z1) * (3.0 + z1 + 2.0 * z2), 0.0));
    return vec2<f32>(r_plus, r_isco);
}

fn cos17_morris_thorne_wormhole_embed_r(proper_l: f32, throat_b0: f32) -> vec2<f32> {
    let b0 = max(throat_b0, 0.1);
    let r = sqrt(b0 * b0 + proper_l * proper_l);
    let dz_dr = 1.0 / sqrt(max(r / b0 - 1.0, 1.0e-3));
    return vec2<f32>(r, min(dz_dr, 32.0));
}

fn cos18_kerr_null_geodesic_and_accretion_emf4(
    lambdas_obs_nm: vec4<f32>,
    r_rg: f32,
    spin_a: f32,
    impact_b: f32,
    disk_temp_k: f32,
    beta_orb: f32,
    cos_los: f32
) -> array<vec4<f32>, 2> {
    let r = max(r_rg, 1.35);
    let a = clamp(spin_a, -0.998, 0.998);
    let r2 = r * r;
    let a2 = a * a;
    let delta = max(r2 - 2.0 * r + a2, 1.0e-4);
    let term1 = (r2 + a2) - a * impact_b;
    let radial_pot = term1 * term1 - delta * (impact_b - a) * (impact_b - a);
    let kr_sq = max(radial_pot, 0.0) / (delta * delta);
    let null_residual = select(0.0, (delta * delta * kr_sq - radial_pot) / max(r2 * delta, 1.0), radial_pot >= 0.0);

    let beta = clamp(beta_orb, 0.0, 0.72);
    let lorentz_gamma = inverseSqrt(max(1.0 - beta * beta, 1.0e-4));
    let grav_z = sqrt(max(delta / (r2 + a2 + 2.0 * a2 / r), 0.02));
    let doppler_d = grav_z / max(lorentz_gamma * (1.0 - beta * clamp(cos_los, -0.99, 0.99)), 0.08);
    let lambdas_emit = emf_doppler_shift_wavelengths4(lambdas_obs_nm, doppler_d);
    let d3 = doppler_d * doppler_d * doppler_d;
    let radiance4 = emf_planck_spectral_radiance4(lambdas_emit, max(disk_temp_k, 1500.0), 6500.0) * d3;
    let i_mean = max(dot(radiance4, vec4<f32>(0.25)), 1.0e-6);
    let b_dir = safe_normalize3(
        vec3<f32>(-cos_los, 0.25, sqrt(max(1.0 - cos_los * cos_los, 0.0))),
        vec3<f32>(1.0, 0.0, 0.0)
    );
    let quv = emf_enforce_stokes_passivity(i_mean, vec3<f32>(b_dir.x * 0.62 * i_mean, b_dir.y * 0.62 * i_mean, 0.0));
    return array<vec4<f32>, 2>(radiance4, vec4<f32>(quv, null_residual));
}

fn cos18_gw_quadrupole_plus_cross_strain(chirp_amp: f32, cos_inc: f32, gw_phase_rad: f32) -> vec2<f32> {
    let h_plus = chirp_amp * 0.5 * (1.0 + cos_inc * cos_inc) * cos(gw_phase_rad);
    let h_cross = chirp_amp * cos_inc * sin(gw_phase_rad);
    return vec2<f32>(h_plus, h_cross);
}

fn cos19_sr_aberration_doppler(cos_theta_obs: f32, beta_v_c: f32) -> vec2<f32> {
    let b = clamp(beta_v_c, -0.995, 0.995);
    let gamma = inverseSqrt(max(1.0 - b * b, 1.0e-4));
    let cos_emit = (cos_theta_obs - b) / max(1.0 - b * cos_theta_obs, 1.0e-4);
    let doppler_d = 1.0 / max(gamma * (1.0 - b * cos_theta_obs), 1.0e-3);
    return vec2<f32>(clamp(cos_emit, -1.0, 1.0), doppler_d);
}

fn cos20_minkowski_lightcone_interval(dt_ct: f32, dx_vec: vec3<f32>) -> vec2<f32> {
    let ds2 = -dt_ct * dt_ct + dot(dx_vec, dx_vec);
    let causal_class = select(select(0.0, 1.0, ds2 > 1.0e-4), -1.0, ds2 < -1.0e-4);
    return vec2<f32>(ds2, causal_class);
}

fn cos21_galactic_spiral_arm_density(r_kpc: f32, phi_rad: f32, arm_m: f32, pitch_tan: f32, disk_scale_kpc: f32) -> f32 {
    let r = max(r_kpc, 0.15);
    let log_spiral = arm_m * (phi_rad - log(r) / max(pitch_tan, 0.05));
    let arm_boost = 1.0 + 0.65 * cos(log_spiral);
    return exp(-r / max(disk_scale_kpc, 0.5)) * arm_boost;
}

fn cos22_cosmic_web_zeldovich_jacobian(eig_lambda123: vec3<f32>, growth_d: f32) -> vec2<f32> {
    let f1 = max(1.0 - growth_d * eig_lambda123.x, 0.04);
    let f2 = max(1.0 - growth_d * eig_lambda123.y, 0.04);
    let f3 = max(1.0 - growth_d * eig_lambda123.z, 0.04);
    let overdensity = 1.0 / (f1 * f2 * f3) - 1.0;
    let positive_eigs = step(0.0, eig_lambda123.x) + step(0.0, eig_lambda123.y) + step(0.0, eig_lambda123.z);
    return vec2<f32>(overdensity, positive_eigs);
}

fn cos23_cmb_dipole_temperature_k(dir_galactic: vec3<f32>, dipole_apex: vec3<f32>, beta_peculiar: f32, fluct_uk: f32) -> f32 {
    let b = clamp(beta_peculiar, 0.0, 0.1);
    let gamma = inverseSqrt(max(1.0 - b * b, 1.0e-4));
    let mu = dot(safe_normalize3(dir_galactic, vec3<f32>(0.0, 0.0, 1.0)), safe_normalize3(dipole_apex, vec3<f32>(1.0, 0.0, 0.0)));
    return 2.72548 / max(gamma * (1.0 - b * mu), 0.1) + fluct_uk * 1.0e-6;
}

fn cos24_spacecraft_radiator_equilibrium_k(solar_wm2: f32, alpha_solar: f32, eps_ir: f32, internal_w_m2: f32) -> f32 {
    let absorbed = max(solar_wm2, 0.0) * clamp(alpha_solar, 0.01, 0.99) + max(internal_w_m2, 0.0);
    let sigma_sb = 5.670374e-8;
    return pow(absorbed / max(clamp(eps_ir, 0.05, 0.99) * sigma_sb, 1.0e-10), 0.25);
}
