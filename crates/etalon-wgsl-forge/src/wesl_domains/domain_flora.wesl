import etalon::std::containers::{EmfEcologicalFlux16};
import etalon::std::math::{ETALON_TAU};

const VOGEL_GOLDEN_ANGLE_RAD: f32 = 2.39996323;

fn flo01_space_colonization_attractor_pull(node_pos: vec3<f32>, attractor_pos: vec3<f32>, kill_dist: f32, step_len: f32) -> vec4<f32> {
    let d = attractor_pos - node_pos;
    let dist = max(length(d), 1.0e-5);
    let is_active = step(max(kill_dist, 1.0e-3), dist);
    return vec4<f32>(node_pos + (d / dist) * max(step_len, 0.001) * is_active, is_active);
}

fn flo02_hierarchical_wind_sway(
    pos_local_m: vec3<f32>,
    branch_order: u32,
    phyllotaxis_idx: u32,
    wind_vel_ms: vec2<f32>,
    time_s: f32,
    stiffness_young_gpa: f32
) -> vec3<f32> {
    let speed = length(wind_vel_ms);
    let dir = wind_vel_ms / max(speed, 1.0e-4);
    let phase_seed = f32(phyllotaxis_idx) * VOGEL_GOLDEN_ANGLE_RAD;
    let h = max(pos_local_m.y, 0.0);
    let flex = 1.0 / max(stiffness_young_gpa, 0.5);
    let trunk_bend = 0.012 * flex * speed * speed * h * h * (0.85 + 0.15 * sin(time_s * 1.4 + phase_seed * 0.1));
    let b1_osc = select(0.0, 0.025 * flex * speed * sin(time_s * 3.8 + phase_seed), branch_order >= 1u);
    let leaf_flutter = select(0.0, 0.008 * speed * sin(ETALON_TAU * 2.6 * time_s + phase_seed * 3.0), branch_order >= 3u);
    let horiz = dir * (trunk_bend + b1_osc) + vec2<f32>(-dir.y, dir.x) * leaf_flutter;
    return pos_local_m + vec3<f32>(horiz.x, -0.22 * abs(trunk_bend) * clamp(h, 0.0, 1.0), horiz.y);
}

fn flo02_davinci_pipe_parent_radius(r_child_a: f32, r_child_b: f32, pipe_exp_n: f32) -> f32 {
    let n = clamp(pipe_exp_n, 1.5, 3.0);
    return pow(pow(max(r_child_a, 0.0), n) + pow(max(r_child_b, 0.0), n), 1.0 / n);
}

fn flo03_cambium_reaction_wood_ring(radial_mm: f32, theta_rad: f32, lean_dir_rad: f32,eccentricity: f32) -> f32 {
    let asym = 1.0 + clamp(eccentricity, 0.0, 0.6) * cos(theta_rad - lean_dir_rad);
    return 0.5 + 0.5 * sin((radial_mm / max(asym, 0.2)) * ETALON_TAU);
}

fn flo04_xylem_cavitation_plc(water_potential_mpa: f32, p50_mpa: f32, slope_a: f32) -> f32 {
    let arg = clamp(max(slope_a, 0.1) * (water_potential_mpa - p50_mpa), -20.0, 20.0);
    return 1.0 / (1.0 + exp(arg));
}

fn flo05_farquhar_photosynthesis_rate(
    sink1_flux: EmfEcologicalFlux16,
    leaf_temp_k: f32,
    ci_pa: f32,
    vcmax25: f32,
    jmax25: f32
) -> vec2<f32> {
    let ppfd = max(sink1_flux.uv_par_nir_lwir_wm2.y, 0.0) * 4.57;
    let dt_c = clamp(leaf_temp_k - 298.15, -25.0, 25.0);
    let temp_gain = exp(0.062 * dt_c) / (1.0 + exp(0.22 * (dt_c - 13.0)));
    let vcmax = max(vcmax25, 5.0) * temp_gain;
    let jmax = max(jmax25, 10.0) * temp_gain;
    let gamma_star_pa = 4.275 * exp(0.045 * dt_c);
    let km_pa = 40.49 * exp(0.058 * dt_c);
    let ci_eff = max(ci_pa, gamma_star_pa);
    let a_c = vcmax * (ci_eff - gamma_star_pa) / max(ci_eff + km_pa, 1.0);
    let j_e = (0.38 * ppfd * jmax) / sqrt(max(0.1444 * ppfd * ppfd + jmax * jmax, 1.0));
    let a_j = (j_e * 0.25) * (ci_eff - gamma_star_pa) / max(ci_eff + 2.0 * gamma_star_pa, 1.0);
    let a_net = min(a_c, a_j) - 0.015 * vcmax;
    let g_stomata = max(0.01 + 9.0 * max(a_net, 0.0) / 380.0, 0.01);
    return vec2<f32>(a_net, g_stomata);
}

fn flo06_vogel_golden_spiral_organ_xy(organ_idx: u32, scale_c: f32) -> vec2<f32> {
    let n = f32(organ_idx);
    let r = max(scale_c, 1.0e-4) * sqrt(n + 0.5);
    let ang = n * VOGEL_GOLDEN_ANGLE_RAD;
    return vec2<f32>(r * cos(ang), r * sin(ang));
}

fn flo07_senescence_pigment_evolution(chl_init: f32, antho_max: f32, autumn_progress01: f32) -> vec3<f32> {
    let t = clamp(autumn_progress01, 0.0, 1.0);
    let chl = max(chl_init, 0.0) * pow(1.0 - t, 2.2);
    let carot = max(chl_init * 0.22, 1.0) * (1.0 - 0.35 * t);
    let antho = max(antho_max, 0.0) * sin(t * 3.14159265);
    return vec3<f32>(chl, carot, antho);
}

fn flo08_canopy_sublayer_flux(
    top_of_canopy_flux: EmfEcologicalFlux16,
    cumulative_lai: f32,
    clumping_omega: f32,
    cos_solar_zenith: f32
) -> EmfEcologicalFlux16 {
    let path_lai = max(cumulative_lai, 0.0) * clamp(clumping_omega, 0.3, 1.0) / max(cos_solar_zenith, 0.08);
    var sub: EmfEcologicalFlux16;
    sub.uv_par_nir_lwir_wm2 = max(top_of_canopy_flux.uv_par_nir_lwir_wm2, vec4<f32>(0.0)) * exp(-vec4<f32>(0.92, 0.72, 0.18, 0.55) * path_lai);
    return sub;
}

fn flo08_root_hydrotropism_steer(tip_dir: vec3<f32>, moisture_grad: vec3<f32>, soil_penetration_mpa: f32) -> vec3<f32> {
    let grav = vec3<f32>(0.0, -1.0, 0.0);
    let resist = 1.0 / (1.0 + max(soil_penetration_mpa, 0.0));
    let v = tip_dir + (grav * 0.35 + moisture_grad * 0.65) * resist;
    return v * inverseSqrt(max(dot(v, v), 1.0e-6));
}

fn flo09_mycorrhizal_carbon_phosphorus_exchange(host_sugar_mol: f32, fungal_p_mol: f32, trade_rate: f32) -> vec2<f32> {
    let k = clamp(trade_rate, 0.0, 0.5);
    let c_to_fungus = max(host_sugar_mol, 0.0) * k * (fungal_p_mol / max(fungal_p_mol + 0.1, 0.1));
    let p_to_plant = max(fungal_p_mol, 0.0) * k * (host_sugar_mol / max(host_sugar_mol + 0.1, 0.1));
    return vec2<f32>(c_to_fungus, p_to_plant);
}

fn flo10_samara_autorotation_drift(pos_m: vec3<f32>, wind_xyz: vec3<f32>, terminal_descent_ms: f32, dt: f32) -> vec3<f32> {
    return pos_m + vec3<f32>(wind_xyz.x, wind_xyz.y - max(terminal_descent_ms, 0.1), wind_xyz.z) * max(dt, 0.0);
}

fn flo11_cosserat_vogel_streamline_drag(wind_speed_ms: f32, ref_area_m2: f32, vogel_exponent_b: f32) -> f32 {
    let u = max(wind_speed_ms, 0.0);
    let b = clamp(vogel_exponent_b, -1.2, 0.0);
    return 0.6125 * max(ref_area_m2, 0.0) * pow(max(u, 1.0), 2.0 + b) * min(u, 1.0);
}

fn flo12_branch_mor_fracture_ratio(bending_moment_nm: f32, radius_m: f32, mor_mpa: f32) -> f32 {
    let r = max(radius_m, 1.0e-3);
    let section_mod = 0.785398 * r * r * r;
    let sigma_mpa = (abs(bending_moment_nm) / section_mod) * 1.0e-6;
    return sigma_mpa / max(mor_mpa, 1.0);
}

fn flo13_turgor_wilt_leaf_curl(leaf_uv: vec2<f32>, turgor_mpa: f32, turgor_loss_point_mpa: f32) -> vec3<f32> {
    let deficit = clamp((turgor_loss_point_mpa - turgor_mpa) / max(turgor_loss_point_mpa, 0.1), 0.0, 1.0);
    let edge_x = leaf_uv.x * 2.0 - 1.0;
    let curl_y = -deficit * (0.18 * leaf_uv.y * leaf_uv.y + 0.12 * edge_x * edge_x);
    return vec3<f32>(edge_x * (1.0 - 0.22 * deficit), curl_y, leaf_uv.y);
}

fn flo14_foliage_contact_bend_push(blade_tip_m: vec3<f32>, collider_pos_m: vec3<f32>, collider_r_m: f32) -> vec3<f32> {
    let d = blade_tip_m - collider_pos_m;
    let horiz = vec2<f32>(d.x, d.z);
    let dist = max(length(horiz), 1.0e-4);
    let overlap = max(collider_r_m - dist, 0.0);
    let push_xz = (horiz / dist) * overlap;
    return blade_tip_m + vec3<f32>(push_xz.x, -overlap * 0.45, push_xz.y);
}

fn flo15_pyrolysis_bark_insulation_epicormic(surface_temp_k: f32, bark_thick_cm: f32, fire_dur_s: f32) -> vec2<f32> {
    let alpha_cm2_s = 0.0013;
    let l_diff = 2.0 * sqrt(alpha_cm2_s * max(fire_dur_s, 1.0));
    let cambium_k = 295.0 + max(surface_temp_k - 295.0, 0.0) * exp(-max(bark_thick_cm, 0.1) / l_diff);
    let epicormic_viable = 1.0 - smoothstep(328.0, 338.0, cambium_k);
    return vec2<f32>(cambium_k, epicormic_viable);
}

fn flo16_canopy_cdag_to_surf_blend(screen_px: f32, dither_noise01: f32) -> f32 {
    let w = smoothstep(56.0, 96.0, screen_px);
    return step(dither_noise01, w);
}

fn flo17_impo_v2_hemi_octa_encode(dir_unit: vec3<f32>) -> vec2<f32> {
    let up = vec3<f32>(dir_unit.x, dir_unit.z, max(dir_unit.y, 0.0));
    let p = up.xy / max(abs(up.x) + abs(up.y) + up.z, 1.0e-5);
    return vec2<f32>(p.x + p.y, p.x - p.y) * 0.5 + vec2<f32>(0.5);
}

fn flo18_meadow_blade_honami_gust(world_xz: vec2<f32>, wind_dir_xz: vec2<f32>, time_s: f32) -> f32 {
    let phase = dot(world_xz, wind_dir_xz) * 0.35 - time_s * 2.4;
    return 0.55 + 0.45 * sin(phase) * cos(phase * 0.5);
}

fn flo19_canopy_sunfleck_spectral_shadow4(lambdas_nm: vec4<f32>, gap_fraction: f32, leaf_trans4: vec4<f32>) -> vec4<f32> {
    let g = clamp(gap_fraction, 0.0, 1.0);
    return vec4<f32>(g) + (1.0 - g) * clamp(leaf_trans4, vec4<f32>(0.0), vec4<f32>(1.0));
}

fn flo20_prospect_leaf_refl_trans4(
    lambdas_nm: vec4<f32>,
    chl_ug_cm2: f32,
    ewt_cm: f32,
    lma_g_cm2: f32,
    mesophyll_n: f32
) -> array<vec4<f32>, 2> {
    let chl_blue = exp(-0.5 * pow((lambdas_nm - vec4<f32>(445.0)) * 0.028, vec4<f32>(2.0)));
    let chl_red = exp(-0.5 * pow((lambdas_nm - vec4<f32>(672.0)) * 0.042, vec4<f32>(2.0)));
    let swir_h2o = exp(-0.5 * pow((lambdas_nm - vec4<f32>(1450.0)) * 0.006, vec4<f32>(2.0))) +
                   exp(-0.5 * pow((lambdas_nm - vec4<f32>(1610.0)) * 0.005, vec4<f32>(2.0))) * 0.65;
    let k_abs = max(chl_ug_cm2, 0.0) * 0.022 * (chl_blue + chl_red)
              + max(ewt_cm, 0.0) * 28.0 * swir_h2o
              + max(lma_g_cm2, 0.0) * 6.5;
    let n_layers = clamp(mesophyll_n, 1.0, 3.0);
    let tau_layer = exp(-clamp(k_abs / n_layers, vec4<f32>(0.002), vec4<f32>(12.0)));
    let r_int = 0.085 * n_layers / (1.0 + 0.085 * (n_layers - 1.0));
    let refl = clamp(vec4<f32>(r_int) * (vec4<f32>(1.0) + tau_layer * tau_layer * 0.82), vec4<f32>(0.01), vec4<f32>(0.52));
    let trans = clamp((vec4<f32>(1.0) - refl) * tau_layer * 0.96, vec4<f32>(0.0), vec4<f32>(0.98) - refl);
    return array<vec4<f32>, 2>(refl, trans);
}

fn flo21_bark_rhytidome_ribbon_curl(fissure_u01: f32, peel_moisture_deficit: f32) -> vec2<f32> {
    let edge = abs(fissure_u01 * 2.0 - 1.0);
    let lift_mm = pow(edge, 2.5) * clamp(peel_moisture_deficit, 0.0, 1.0) * 8.0;
    return vec2<f32>(lift_mm, 1.0 - 0.35 * edge);
}

fn flo22_petal_conical_epidermal_velvet(ndotv: f32, ndotl: f32, cone_aspect: f32) -> f32 {
    let grazing = pow(clamp(1.0 - ndotv, 0.0, 1.0), 2.2) * clamp(cone_aspect, 0.5, 3.0) * 0.35;
    let focus_trap = pow(max(ndotl, 0.0), 0.75) * (1.0 + 0.18 * clamp(cone_aspect, 0.5, 3.0));
    return clamp(focus_trap + grazing, 0.0, 1.5);
}

fn flo23_bryophyte_poikilohydric_albedo4(dry_refl4: vec4<f32>, hydration01: f32) -> vec4<f32> {
    let h = clamp(hydration01, 0.0, 1.0);
    return mix(dry_refl4, dry_refl4 * vec4<f32>(0.52, 0.78, 0.45, 1.15), h);
}

fn flo24_basidiomycete_lamellae_biolum4(lambdas_nm: vec4<f32>, gill_freq: f32, angle_rad: f32, luciferin_flux: f32) -> vec4<f32> {
    let gill = 0.5 + 0.5 * cos(angle_rad * max(gill_freq, 4.0));
    let green_525 = exp(-0.5 * pow((lambdas_nm - vec4<f32>(525.0)) * 0.04, vec4<f32>(2.0)));
    return green_525 * gill * max(luciferin_flux, 0.0);
}

fn flo25_canopy_lod_crossfade_weights(screen_px: f32) -> vec3<f32> {
    let w_cdag = smoothstep(72.0, 108.0, screen_px);
    let w_impo = 1.0 - smoothstep(18.0, 36.0, screen_px);
    let w_surf = max(1.0 - w_cdag - w_impo, 0.0);
    return vec3<f32>(w_cdag, w_surf, w_impo);
}

fn flo25_kelp_pneumatocyst_buoyancy_sway(depth_y_m: f32, surge_phase: f32, current_ms: f32) -> vec2<f32> {
    let lift = max(depth_y_m, 0.0) * 0.15;
    let sway_x = current_ms * 0.35 + 0.25 * sin(surge_phase + depth_y_m * 0.8);
    return vec2<f32>(sway_x, lift);
}

fn flo26_epicuticular_contact_angle_meniscus(contact_deg: f32, drop_vol_mm3: f32) -> vec2<f32> {
    let theta = clamp(contact_deg, 15.0, 170.0) * 0.01745329;
    let r_sphere = pow(max(drop_vol_mm3, 0.01) * 0.75 / 3.14159265, 0.3333333);
    return vec2<f32>(r_sphere * sin(theta), r_sphere * (1.0 - cos(theta)));
}

fn flo27_kino_resin_amber_absorption4(lambdas_nm: vec4<f32>, path_mm: f32) -> vec4<f32> {
    let blue_uv_abs = exp(clamp((560.0 - lambdas_nm) * 0.022, vec4<f32>(-4.0), vec4<f32>(6.0)));
    return exp(-blue_uv_abs * max(path_mm, 0.0) * 0.35);
}

fn flo28_forest_agb_shannon_diversity(dbh_cm: f32, height_m: f32, wood_rho_gcm3: f32, species_p: f32) -> vec2<f32> {
    let agb_kg = 0.0673 * pow(max(wood_rho_gcm3, 0.1) * max(dbh_cm * dbh_cm * height_m, 1.0), 0.976);
    let p = clamp(species_p, 1.0e-5, 1.0);
    return vec2<f32>(agb_kg, -p * log(p));
}
