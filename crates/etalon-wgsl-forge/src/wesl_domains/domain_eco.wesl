import etalon::std::containers::{EmfEcologicalFlux16};
import etalon::std::math::{ETALON_PI};
import etalon::std::emf_optics::{emf_quan_fry_water_ior4, emf_fresnel_dielectric_stokes4};
import etalon::std::emf_shifts::{
    emf_atmosphere_rayleigh_beta4,
    emf_atmosphere_mie_beta4,
    emf_atmosphere_ozone_chappuis4,
    emf_planck_spectral_radiance4
};
import etalon::std::emf_observer::{emf_collapse_ecological_band_flux16};

fn eco01_df64_sub_rebase(pos_hi: vec3<f32>, pos_lo: vec3<f32>, origin_hi: vec3<f32>, origin_lo: vec3<f32>) -> vec3<f32> {
    let d_hi = pos_hi - origin_hi;
    let err_hi = (pos_hi - (d_hi + origin_hi)) - (origin_hi - (pos_hi - d_hi));
    let d_lo = (pos_lo - origin_lo) + err_hi;
    return d_hi + d_lo;
}

fn eco02_clipmap_ring_morph_uv(world_xz: vec2<f32>, cam_xz: vec2<f32>, ring_half_m: f32) -> vec3<f32> {
    let rel = abs(world_xz - cam_xz) / max(ring_half_m, 1.0);
    let d = max(rel.x, rel.y);
    let morph = smoothstep(0.72, 0.96, d);
    return vec3<f32>(world_xz / max(ring_half_m * 2.0, 1.0), morph);
}

fn eco03_karst_speleothem_calcite_growth(drip_rate_hz: f32, ca_supersat: f32, dist_from_axis_m: f32, radius_m: f32) -> f32 {
    let profile = exp(-0.5 * pow(dist_from_axis_m / max(radius_m, 0.01), 2.0));
    return max(drip_rate_hz, 0.0) * max(ca_supersat, 0.0) * profile * 0.0012;
}

fn eco04_richards_hydraulic_conductivity(se_saturation: f32, k_sat_ms: f32, vg_m: f32) -> f32 {
    let s = clamp(se_saturation, 1.0e-4, 1.0);
    let m = clamp(vg_m, 0.1, 0.9);
    let term = 1.0 - pow(1.0 - pow(s, 1.0 / m), m);
    return max(k_sat_ms, 0.0) * sqrt(s) * term * term;
}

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
    let bedload_rate = pow(max(tau_star - 0.047, 0.0), 1.5);
    return vec2<f32>(clamp(se_moisture, 0.0, 1.0), bedload_rate);
}

fn eco06_mica_mineral_flake_glint(half_vec: vec3<f32>, flake_normal: vec3<f32>, footprint_cone: f32) -> f32 {
    let cos_h = clamp(dot(half_vec, flake_normal), 0.0, 1.0);
    let ang = acos(cos_h);
    return exp(-0.5 * pow(ang / max(footprint_cone, 0.005), 2.0));
}

fn eco07_patina_copper_verdigris_refl4(bare_metal4: vec4<f32>, exposure_years: f32, humidity01: f32) -> vec4<f32> {
    let patina_t = 1.0 - exp(-max(exposure_years, 0.0) * clamp(humidity01, 0.05, 1.0) * 0.18);
    let verdigris4 = vec4<f32>(0.18, 0.54, 0.46, 0.22);
    return mix(bare_metal4, verdigris4, patina_t);
}

fn eco08_puddle_snow_accumulation_mask(world_normal_y: f32, cavity_depth_m: f32, precip_mm: f32, temp_c: f32) -> vec2<f32> {
    let flat_mask = smoothstep(0.82, 0.98, world_normal_y);
    let fill = clamp(precip_mm * 0.05 * flat_mask + max(cavity_depth_m, 0.0) * 2.0, 0.0, 1.0);
    let is_snow = 1.0 - smoothstep(-1.0, 1.5, temp_c);
    return vec2<f32>(fill * (1.0 - is_snow), fill * is_snow);
}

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
    let s_max = max(abs(u_l) + sqrt(gravity * h_l_rec), abs(u_r) + sqrt(gravity * h_r_rec));
    let flux_h = 0.5 * (q_l + q_r) - 0.5 * s_max * (h_r_rec - h_l_rec);
    let flux_hu = 0.5 * (q_l * u_l + 0.5 * gravity * h_l_rec * h_l_rec + q_r * u_r + 0.5 * gravity * h_r_rec * h_r_rec)
                - 0.5 * s_max * (q_r - q_l);
    return vec2<f32>(flux_h, flux_hu);
}

fn eco09_snowpack_albedo_grain_aging4(lambdas_nm: vec4<f32>, grain_radius_um: f32) -> vec4<f32> {
    let ice_abs = vec4<f32>(0.0001, 0.0004, 0.0045, 0.035);
    let k = sqrt(ice_abs * max(grain_radius_um, 40.0) * 0.02);
    return clamp(vec4<f32>(1.0) - k, vec4<f32>(0.15), vec4<f32>(0.99));
}

fn eco10_glacier_birefringence_retardance(lambdas_nm: vec4<f32>, ice_path_mm: f32) -> vec4<f32> {
    let dn_ice = 0.0014;
    let cycles = fract((dn_ice * max(ice_path_mm, 0.0) * 1000.0) / max(lambdas_nm * 0.001, vec4<f32>(0.3)));
    return 0.5 + 0.5 * cos(cycles * 6.2831853);
}

fn eco11_topographic_wetness_index(upslope_area_m2_per_m: f32, slope_rad: f32) -> f32 {
    return log(max(upslope_area_m2_per_m, 1.0) / max(tan(clamp(slope_rad, 0.002, 1.55)), 0.002));
}

fn eco12_manning_river_velocity_ms(depth_h_m: f32, slope_s: f32, manning_n: f32) -> f32 {
    return (pow(max(depth_h_m, 0.0), 0.6666667) * sqrt(max(slope_s, 0.0))) / max(manning_n, 0.01);
}

fn eco13_whitewater_weber_foam_spawn(vel_ms: f32, curvature_inv_m: f32, decay_foam: f32, dt: f32) -> f32 {
    let weber_proxy = vel_ms * vel_ms * max(curvature_inv_m, 0.0) * 0.04;
    return clamp(decay_foam * exp(-1.6 * max(dt, 0.0)) + smoothstep(0.4, 2.2, weber_proxy) * 0.5, 0.0, 1.0);
}

fn eco14_jonswap_omni_spectrum(omega_rad_s: f32, peak_omega: f32, alpha_phillips: f32) -> f32 {
    let w = max(omega_rad_s, 0.05);
    let wp = max(peak_omega, 0.05);
    let pm = (max(alpha_phillips, 1.0e-4) * 96.236 / pow(w, 5.0)) * exp(-1.25 * pow(wp / w, 4.0));
    let r = exp(-0.5 * pow((w - wp) / (0.08 * wp), 2.0));
    return pm * pow(3.3, r);
}

fn eco15_nearshore_shoaling_breaker_height(h0_m: f32, depth_m: f32, period_s: f32) -> vec2<f32> {
    let d = max(depth_m, 0.15);
    let c0 = 1.56 * max(period_s, 1.0);
    let cg = 0.5 * sqrt(9.81 * d);
    let hs = h0_m * sqrt(max(c0 / max(2.0 * cg, 0.2), 0.5));
    let breaking = step(0.78 * d, hs);
    return vec2<f32>(min(hs, 0.78 * d), breaking);
}

fn eco16_water_polarized_brewster_fresnel4(lambdas_nm: vec4<f32>, cos_theta_i: f32, temp_c: f32, salinity_psu: f32) -> vec4<f32> {
    let n_w4 = emf_quan_fry_water_ior4(lambdas_nm, temp_c, salinity_psu);
    return emf_fresnel_dielectric_stokes4(cos_theta_i, n_w4, 0.0).refl4;
}

fn eco17_jerlov_cdom_underwater_atten4(lambdas_nm: vec4<f32>, depth_m: f32, cdom_a440: f32, chl_mg_m3: f32) -> vec4<f32> {
    let pure_w = vec4<f32>(0.015, 0.045, 0.24, 0.45);
    let cdom = max(cdom_a440, 0.0) * exp(-0.014 * (lambdas_nm - vec4<f32>(440.0)));
    let d_chl = (lambdas_nm - vec4<f32>(443.0)) * 0.025;
    let chl = max(chl_mg_m3, 0.0) * 0.04 * exp(-0.5 * (d_chl * d_chl));
    return exp(-clamp((pure_w + cdom + chl) * max(depth_m, 0.0), vec4<f32>(0.0), vec4<f32>(20.0)));
}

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

fn eco18_coral_zooxanthellae_gfp4(lambdas_nm: vec4<f32>, symbiont_density01: f32, gfp_yield: f32) -> vec4<f32> {
    let aragonite = vec4<f32>(0.82);
    let chl_abs = exp(-clamp(symbiont_density01, 0.0, 1.0) * vec4<f32>(1.6, 0.55, 0.75, 1.8));
    let d_gfp = (lambdas_nm - vec4<f32>(509.0)) * 0.05;
    let gfp = exp(-0.5 * (d_gfp * d_gfp)) * clamp(gfp_yield, 0.0, 0.5);
    return clamp(aragonite * chl_abs + gfp, vec4<f32>(0.01), vec4<f32>(0.98));
}

fn eco19_sofar_munk_sound_speed_ms(depth_z_m: f32, axis_depth_m: f32) -> f32 {
    let eta = 2.0 * (max(depth_z_m, 0.0) - max(axis_depth_m, 100.0)) / max(axis_depth_m, 100.0);
    return 1492.0 * (1.0 + 0.00737 * (eta - 1.0 + exp(-clamp(eta, -4.0, 8.0))));
}

fn eco20_minnaert_stream_bubble_freq_hz(bubble_radius_mm: f32, ambient_pressure_kpa: f32) -> f32 {
    let r_m = max(bubble_radius_mm, 0.1) * 0.001;
    let p_pa = max(ambient_pressure_kpa, 50.0) * 1000.0;
    return (1.0 / (2.0 * ETALON_PI * r_m)) * sqrt(3.0 * 1.4 * p_pa / 1000.0);
}

fn eco21_rayleigh_mie_sky_inscatter4(lambdas_nm: vec4<f32>, cos_scatter_gamma: f32, turbidity: f32) -> vec4<f32> {
    let pr = 0.0596831 * (1.0 + cos_scatter_gamma * cos_scatter_gamma);
    let g = 0.76;
    let pm = 0.0795775 * (1.0 - g * g) / pow(max(1.0 + g * g - 2.0 * g * cos_scatter_gamma, 1.0e-3), 1.5);
    return emf_atmosphere_rayleigh_beta4(lambdas_nm) * pr + emf_atmosphere_mie_beta4(lambdas_nm, 1.3) * (pm * max(turbidity, 0.05));
}

fn eco22_bortle_artificial_skyglow4(lambdas_nm: vec4<f32>, bortle_class_1_9: f32, zenith_cos: f32) -> vec4<f32> {
    let gain = pow(2.0, clamp(bortle_class_1_9, 1.0, 9.0) - 4.0) * 0.015;
    let d_led = (lambdas_nm - vec4<f32>(452.0)) * 0.04;
    let d_hps = (lambdas_nm - vec4<f32>(589.0)) * 0.03;
    let led_blue = exp(-0.5 * (d_led * d_led));
    let hps_amber = exp(-0.5 * (d_hps * d_hps));
    return (led_blue * 0.65 + hps_amber) * (gain / max(zenith_cos + 0.12, 0.12));
}

fn eco23_kesler_autoconversion_rain_rate(cloud_water_qc: f32, thresh_q0: f32, k_auto: f32) -> f32 {
    return max(k_auto, 0.0) * max(cloud_water_qc - max(thresh_q0, 0.0), 0.0);
}

fn eco24_cloud_beer_powder_energy(optical_depth_tau: f32, cos_sun_theta: f32) -> f32 {
    let beer = exp(-max(optical_depth_tau, 0.0));
    let powder = 1.0 - exp(-max(optical_depth_tau, 0.0) * 2.0);
    return 2.0 * beer * mix(1.0, powder, clamp(0.5 - 0.5 * cos_sun_theta, 0.0, 1.0));
}

fn eco25_rainbow_descartes_deviation4(lambdas_nm: vec4<f32>, anti_solar_rad: f32) -> vec4<f32> {
    let n4 = emf_quan_fry_water_ior4(lambdas_nm, 15.0, 0.0);
    let cos2_i = clamp((4.0 - n4 * n4) / 3.0, vec4<f32>(0.01), vec4<f32>(0.99));
    let sin_i = sqrt(vec4<f32>(1.0) - cos2_i);
    let bow_rad4 = 4.0 * asin(clamp(sin_i / n4, vec4<f32>(0.0), vec4<f32>(0.999))) - 2.0 * acos(sqrt(cos2_i));
    let d_bow = (vec4<f32>(anti_solar_rad) - bow_rad4) / vec4<f32>(0.0065);
    return exp(-0.5 * (d_bow * d_bow));
}

fn eco26_lightning_stepped_leader_weight(field_vm_kv: f32, breakdown_kv: f32, dielec_eta: f32) -> f32 {
    let excess = max(field_vm_kv - max(breakdown_kv, 10.0), 0.0);
    return pow(excess / max(breakdown_kv, 10.0), clamp(dielec_eta, 1.0, 4.0));
}

fn eco27_rothermel_wildfire_ros_ms(base_ros_ms: f32, wind_ms: f32, slope_tan: f32, fuel_moisture01: f32) -> f32 {
    let phi_w = 0.42 * pow(max(wind_ms, 0.0), 1.35);
    let phi_s = 5.275 * slope_tan * slope_tan;
    let damp_m = clamp(1.0 - 2.59 * fuel_moisture01 + 5.11 * fuel_moisture01 * fuel_moisture01 - 3.52 * pow(fuel_moisture01, 3.0), 0.0, 1.0);
    return max(base_ros_ms, 0.0) * damp_m * (1.0 + phi_w + phi_s);
}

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

fn eco29_mirage_eikonal_ray_deflect_y(temp_k: f32, dtemp_dz_k_m: f32, step_ds_m: f32) -> f32 {
    let t = max(temp_k, 220.0);
    let dn_dz = -(0.000293 * 273.15 / (t * t)) * dtemp_dz_k_m;
    return dn_dz * max(step_ds_m, 0.0);
}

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

fn eco31_aeolian_strouhal_needle_whistle(wind_u_ms: f32, twig_diam_mm: f32, lai: f32) -> vec2<f32> {
    let freq_hz = (0.21 * max(wind_u_ms, 0.0)) / max(twig_diam_mm * 0.001, 0.0005);
    let power_db = 10.0 * log2(max(lai * pow(max(wind_u_ms, 0.1), 3.0), 1.0e-4)) * 0.30103;
    return vec2<f32>(freq_hz, power_db);
}

fn eco32_ecoacoustic_ndsi_index(biophony_power: f32, anthrophony_power: f32) -> f32 {
    let b = max(biophony_power, 0.0);
    let a = max(anthrophony_power, 0.0);
    return (b - a) / max(b + a, 1.0e-6);
}
