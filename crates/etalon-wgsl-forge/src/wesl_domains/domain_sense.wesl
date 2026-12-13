import etalon::anvil::overrides::{EMF_OUTPUT_SINK_MODE, SANCTUARY_VIS_ONLY_GATE};
import etalon::std::math::{ETALON_PI, ETALON_TAU};
import etalon::std::color::{oklab_mix_linear};

fn sen01_dual_band_lidar_return(
    range_m: f32,
    water_depth_m: f32,
    turbidity_kd: f32,
    bed_reflectance_532: f32
) -> vec2<f32> {
    let r2 = max(range_m * range_m, 1.0);
    let nir_surface_echo = 0.045 / r2;
    let two_way_atten = exp(-2.0 * max(turbidity_kd, 0.02) * max(water_depth_m, 0.0));
    let green_bathy_echo = (clamp(bed_reflectance_532, 0.01, 0.95) * two_way_atten)
        / max((range_m + 1.333 * water_depth_m) * (range_m + 1.333 * water_depth_m), 1.0);
    return vec2<f32>(nir_surface_echo, green_bathy_echo);
}

fn sen02_insar_deformation_phase(los_displacement_mm: f32, radar_wavelength_mm: f32) -> f32 {
    let cycles = (2.0 * los_displacement_mm) / max(radar_wavelength_mm, 1.0);
    return (fract(cycles + 0.5) - 0.5) * ETALON_TAU;
}

fn sen03_gpr_subsurface_echo(eps_r1: f32, eps_r2: f32, depth_m: f32, sigma_sm: f32) -> vec2<f32> {
    let s1 = sqrt(max(eps_r1, 1.0));
    let s2 = sqrt(max(eps_r2, 1.0));
    let gamma = (s1 - s2) / max(s1 + s2, 1.0e-4);
    let alpha_np = 188.5 * max(sigma_sm, 0.0) / s1;
    let two_way_ns = 2.0 * max(depth_m, 0.0) * s1 * 3.33564;
    return vec2<f32>(gamma * exp(-2.0 * alpha_np * max(depth_m, 0.0)), two_way_ns);
}

fn sen04_sink2_hyperspectral_unmix4(
    measured_refl4: vec4<f32>,
    endmember_veg4: vec4<f32>,
    endmember_soil4: vec4<f32>,
    endmember_water4: vec4<f32>
) -> vec4<f32> {
    let s_veg = max(dot(measured_refl4, endmember_veg4) / max(dot(endmember_veg4, endmember_veg4), 1.0e-4), 0.0);
    let s_soil = max(dot(measured_refl4, endmember_soil4) / max(dot(endmember_soil4, endmember_soil4), 1.0e-4), 0.0);
    let s_wat = max(dot(measured_refl4, endmember_water4) / max(dot(endmember_water4, endmember_water4), 1.0e-4), 0.0);
    let sum_abc = max(s_veg + s_soil + s_wat, 1.0e-5);
    let abundances = vec3<f32>(s_veg, s_soil, s_wat) / sum_abc;
    let recon = endmember_veg4 * abundances.x + endmember_soil4 * abundances.y + endmember_water4 * abundances.z;
    let rmse = sqrt(dot(measured_refl4 - recon, measured_refl4 - recon) * 0.25);
    let authorized = EMF_OUTPUT_SINK_MODE == 2u;
    return select(vec4<f32>(0.0), vec4<f32>(abundances, rmse), authorized);
}

fn sen05_dvs_log_luminance_event(curr_luma: f32, ref_luma: f32, contrast_thresh_c: f32) -> f32 {
    let dl = log(max(curr_luma, 1.0e-4)) - log(max(ref_luma, 1.0e-4));
    let c = max(contrast_thresh_c, 0.05);
    return step(c, dl) - step(c, -dl);
}

fn sen06_zernike_wavefront_aberration(pupil_xy: vec2<f32>, z4_defocus: f32, z7_coma_x: f32, z11_spherical: f32) -> f32 {
    let r2 = clamp(dot(pupil_xy, pupil_xy), 0.0, 1.0);
    let defoc = 1.7320508 * (2.0 * r2 - 1.0) * z4_defocus;
    let coma = 2.8284271 * (3.0 * r2 - 2.0) * pupil_xy.x * z7_coma_x;
    let sph = 2.2360680 * (6.0 * r2 * r2 - 6.0 * r2 + 1.0) * z11_spherical;
    return defoc + coma + sph;
}

fn sen07_microct_radon_attenuation(i0_counts: f32, line_integral_mu: f32, scatter_frac: f32) -> vec2<f32> {
    let trans = exp(-clamp(line_integral_mu, 0.0, 20.0));
    let counts = max(i0_counts, 1.0) * clamp(trans + max(scatter_frac, 0.0), 1.0e-6, 1.0);
    let log_proj = -log(counts / max(i0_counts, 1.0));
    return vec2<f32>(counts, log_proj);
}

fn sen08_enkf_innovation_update(forecast_x: f32, obs_y: f32, var_p: f32, var_r: f32) -> vec2<f32> {
    let gain_k = max(var_p, 0.0) / max(var_p + max(var_r, 1.0e-6), 1.0e-6);
    let analysis_x = forecast_x + gain_k * (obs_y - forecast_x);
    let analysis_p = (1.0 - gain_k) * max(var_p, 0.0);
    return vec2<f32>(analysis_x, analysis_p);
}

fn sen09_fourier_mellin_logpolar_uv(uv: vec2<f32>, center_uv: vec2<f32>, min_r: f32, max_r: f32) -> vec2<f32> {
    let d = uv - center_uv;
    let r = clamp(length(d), max(min_r, 1.0e-4), max(max_r, 1.0e-3));
    let log_u = (log(r) - log(max(min_r, 1.0e-4))) / max(log(max(max_r, 1.0e-3) / max(min_r, 1.0e-4)), 1.0e-4);
    let ang_v = (atan2(d.y, d.x + 1.0e-7) + ETALON_PI) / ETALON_TAU;
    return vec2<f32>(clamp(log_u, 0.0, 1.0), fract(ang_v));
}

fn sen10_stego_aircode_cavity_contrast(depth_gap_mm: f32, lambda_nm: f32,mu_eff_per_mm: f32) -> f32 {
    let atten = exp(-2.0 * max(mu_eff_per_mm, 0.05) * max(depth_gap_mm, 0.0));
    let phase_mod = 0.5 + 0.5 * cos(ETALON_TAU * fract(depth_gap_mm / max(lambda_nm * 1.0e-6, 3.0e-4)));
    return clamp((1.0 - atten) * (0.85 + 0.15 * phase_mod), 0.0, 1.0);
}

fn sen11_gorkov_ultrasonic_potential(pressure_rms_pa: f32, velocity_rms_ms: f32, bead_radius_mm: f32) -> f32 {
    let r_m = max(bead_radius_mm, 0.1) * 0.001;
    let rho0 = 1.225;
    let c0 = 343.0;
    let term_p = (pressure_rms_pa * pressure_rms_pa) / (3.0 * rho0 * c0 * c0);
    let term_v = 0.5 * rho0 * (velocity_rms_ms * velocity_rms_ms);
    return 2.0 * ETALON_PI * r_m * r_m * r_m * (term_p - term_v) * 1.0e6;
}

fn sen12_sanctuary_spatial_veil(
    scene_linear_rgb: vec3<f32>,
    inside_restricted_volume: bool,
    has_local_custodian_grant: bool,
    screen_xy: vec2<f32>
) -> vec4<f32> {
    let must_veil = inside_restricted_volume && (SANCTUARY_VIS_ONLY_GATE || (!has_local_custodian_grant));
    let lattice = 0.5 + 0.5 * sin((screen_xy.x + screen_xy.y) * 0.35);
    let veil_rgb = mix(vec3<f32>(0.03, 0.05, 0.08), vec3<f32>(0.08, 0.16, 0.22), lattice * 0.4);
    return vec4<f32>(select(scene_linear_rgb, veil_rgb, must_veil), select(0.0, 1.0, must_veil));
}

fn sen13_epistemic_josang_gum_lens(
    base_linear_rgb: vec3<f32>,
    bdu: vec3<f32>,
    gum_sigma_norm: f32,
    screen_xy: vec2<f32>
) -> vec3<f32> {
    let sum_bdu = max(bdu.x + bdu.y + bdu.z, 1.0e-5);
    let norm_bdu = max(bdu, vec3<f32>(0.0)) / sum_bdu;
    let uncertainty = clamp(max(norm_bdu.z, gum_sigma_norm), 0.0, 1.0);
    let hatch = step(0.5, fract((screen_xy.x - screen_xy.y) * 0.0625));
    let epistemic_tint = oklab_mix_linear(vec3<f32>(0.08, 0.72, 0.52), vec3<f32>(0.86, 0.44, 0.10), uncertainty);
    return mix(base_linear_rgb, epistemic_tint * (0.55 + 0.45 * hatch), uncertainty * 0.65);
}

fn sen14_kulisch_q32_32_add(acc_hi_lo: vec2<u32>, sample_q16_16_scaled: i32) -> vec2<u32> {
    let sign_ext = select(0u, 0xFFFFFFFFu, sample_q16_16_scaled < 0);
    let add_lo = u32(sample_q16_16_scaled);
    let new_lo = acc_hi_lo.y + add_lo;
    let carry = select(0u, 1u, new_lo < acc_hi_lo.y);
    let new_hi = acc_hi_lo.x + sign_ext + carry;
    return vec2<u32>(new_hi, new_lo);
}
