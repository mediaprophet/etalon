import etalon::std::containers::{EmfEcologicalFlux16};
import etalon::std::emf_shifts::{
    emf_atmosphere_rayleigh_beta4,
    emf_atmosphere_mie_beta4,
    emf_atmosphere_ozone_chappuis4,
    emf_planck_spectral_radiance4
};
import etalon::std::emf_observer::{emf_collapse_ecological_band_flux16};

// ECO-01: Emulated Double-Single (df64 = hi + lo) Planetary ECEF -> Local Tangent ENU Sub-Millimeter Rebasing
fn eco01_df64_sub_rebase(pos_hi: vec3<f32>, pos_lo: vec3<f32>, origin_hi: vec3<f32>, origin_lo: vec3<f32>) -> vec3<f32> {
    let d_hi = pos_hi - origin_hi;
    let err_hi = (pos_hi - (d_hi + origin_hi)) - (origin_hi - (pos_hi - d_hi));
    let d_lo = (pos_lo - origin_lo) + err_hi;
    return d_hi + d_lo;
}

// ECO-04..05: Van Genuchten / Richards Vadose Soil Moisture Retention & Shields Critical Shear Erosion Rate
fn eco05_vadose_shields_erosion(
    matric_head_m: f32,
    flow_depth_m: f32,
    slope_sin: f32,
    grain_d50_m: f32
) -> vec2<f32> {
    let alpha_vg = 1.8;
    let n_vg = 1.45;
    let m_vg = 1.0 - 1.0 / n_vg;
    let se_moisture = pow(1.0 + pow(alpha_vg * abs(min(matric_head_m, 0.0)), n_vg), -m_vg);
    let tau_star = (max(flow_depth_m, 0.0) * max(slope_sin, 0.0)) / max(1.65 * max(grain_d50_m, 1.0e-4), 1.0e-5);
    let excess_shields = max(tau_star - 0.047, 0.0);
    let bedload_rate = pow(excess_shields, 1.5);
    return vec2<f32>(clamp(se_moisture, 0.0, 1.0), bedload_rate);
}

// ECO-08..10: Audusse-Kurganov Positivity-Preserving Wet-Dry Hydrostatic Shallow-Water Equations (SWE) Rusanov Flux
fn eco09_swe_hydrostatic_rusanov_flux(
    h_l: f32,
    hu_l: f32,
    z_l: f32,
    h_r: f32,
    hu_r: f32,
    z_r: f32,
    gravity: f32
) -> vec2<f32> {
    let z_star = max(z_l, z_r);
    let h_l_rec = max(h_l + z_l - z_star, 0.0);
    let h_r_rec = max(h_r + z_r - z_star, 0.0);
    let u_l = select(0.0, hu_l / max(h_l, 1.0e-5), h_l > 1.0e-5);
    let u_r = select(0.0, hu_r / max(h_r, 1.0e-5), h_r > 1.0e-5);
    let q_l = h_l_rec * u_l;
    let q_r = h_r_rec * u_r;
    let c_l = sqrt(gravity * h_l_rec);
    let c_r = sqrt(gravity * h_r_rec);
    let s_max = max(abs(u_l) + c_l, abs(u_r) + c_r);
    let flux_h = 0.5 * (q_l + q_r) - 0.5 * s_max * (h_r_rec - h_l_rec);
    let flux_hu = 0.5 * (q_l * u_l + 0.5 * gravity * h_l_rec * h_l_rec + q_r * u_r + 0.5 * gravity * h_r_rec * h_r_rec)
                - 0.5 * s_max * (q_r - q_l);
    return vec2<f32>(flux_h, flux_hu);
}

// ECO-16..20: Single-Pass 4-Lane .emf Atmospheric Transmittance (Rayleigh lambda^-4 + Mie Aerosol + Chappuis Ozone)
fn eco18_atmospheric_transmittance_emf4(
    lambdas_nm: vec4<f32>,
    zenith_cos: f32,
    turbidity_aod: f32,
    ozone_dobson_scale: f32
) -> vec4<f32> {
    let airmass = 1.0 / max(zenith_cos + 0.15 * pow(max(93.885 - acos(clamp(zenith_cos, -0.2, 1.0)) * 57.29578, 0.5), -1.253), 0.025);
    let beta_r = emf_atmosphere_rayleigh_beta4(lambdas_nm) * 0.11;
    let beta_m = emf_atmosphere_mie_beta4(lambdas_nm, 1.3) * max(turbidity_aod, 0.01) * 0.08;
    let chappuis = emf_atmosphere_ozone_chappuis4(lambdas_nm) * max(ozone_dobson_scale, 0.0);
    return exp(-clamp((beta_r + beta_m + chappuis) * airmass, vec4<f32>(0.0), vec4<f32>(24.0)));
}

// ECO-28: Sink 1 Coupled Bushfire / Wildfire Planck Blackbody Radiative Flux
fn eco28_wildfire_thermal_sink1_flux(
    flame_temp_k: f32,
    soot_volume_frac: f32,
    flame_thickness_m: f32,
    view_solid_angle_sr: f32
) -> EmfEcologicalFlux16 {
    let agent_wl = vec4<f32>(350.0, 589.3, 950.0, 10800.0);
    let wl_um = agent_wl * 0.001;
    let soot_emissivity = vec4<f32>(1.0) - exp(-clamp(7.0 * max(soot_volume_frac, 1.0e-7) * 1.0e6 * max(flame_thickness_m, 0.05) / wl_um, vec4<f32>(0.0), vec4<f32>(12.0)));
    let planck4 = emf_planck_spectral_radiance4(agent_wl, max(flame_temp_k, 300.0), 1200.0) * soot_emissivity * 85.0;
    return emf_collapse_ecological_band_flux16(planck4, agent_wl, view_solid_angle_sr);
}

// ECO-29..32: QAC-64 Spatial Acoustic 3D Leapfrog Pressure Wave Step
fn eco30_qac64_fdtd_pressure_step(
    p_curr: f32,
    p_prev: f32,
    p_neighbors6_sum: f32,
    courant_c2: f32,
    damping_alpha: f32
) -> f32 {
    let lap = p_neighbors6_sum - 6.0 * p_curr;
    let damp = clamp(damping_alpha, 0.0, 0.25);
    return (2.0 - damp) * p_curr - (1.0 - damp) * p_prev + clamp(courant_c2, 0.0, 0.3333) * lap;
}
