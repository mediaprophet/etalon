import etalon::std::containers::{EmfEcologicalFlux16};
import etalon::std::math::{ETALON_TAU, pga_apply_rotor_translation, safe_normalize3};
import etalon::std::emf_core::{emf_enforce_stokes_passivity};
import etalon::std::emf_shifts::{emf_airy_thin_film4};

fn fau01_featherstone_aba_joint_accel(tau_nm: f32, coriolis_bias_nm: f32, articulated_inertia: f32) -> f32 {
    return (tau_nm - coriolis_bias_nm) / max(articulated_inertia, 1.0e-4);
}

fn fau02_muscular_hydrostat_radius(rest_radius_m: f32, longitudinal_stretch: f32, bend_curvature: f32) -> vec2<f32> {
    let ls = clamp(longitudinal_stretch, 0.45, 2.25);
    let lr = inverseSqrt(ls);
    let det_f = ls * lr * lr;
    let radius = rest_radius_m * lr * (1.0 + 0.04 * clamp(bend_curvature, -2.0, 2.0));
    return vec2<f32>(max(radius, 1.0e-4), det_f);
}

fn fau03_exoskeleton_apodeme_lever_torque(muscle_force_n: f32, apodeme_arm_mm: f32, joint_angle_rad: f32, stop_min_rad: f32, stop_max_rad: f32) -> vec2<f32> {
    let clamped_ang = clamp(joint_angle_rad, stop_min_rad, stop_max_rad);
    let stop_stiff = (joint_angle_rad - clamped_ang) * 45.0;
    return vec2<f32>(muscle_force_n * (apodeme_arm_mm * 0.001) - stop_stiff, clamped_ang);
}

fn fau04_undulatory_spine_offset(spine_s01: f32, time_s: f32, tail_amp_m: f32, freq_hz: f32, body_waves: f32) -> f32 {
    let s = clamp(spine_s01, 0.0, 1.0);
    let envelope = mix(0.08, 1.0, s * s);
    let phase = ETALON_TAU * (body_waves * s - freq_hz * time_s);
    return tail_amp_m * envelope * sin(phase);
}

fn fau05_pga_dual_bone_skin(rest_pos: vec3<f32>, rot0: vec4<f32>, tr0: vec3<f32>, rot1: vec4<f32>, tr1: vec3<f32>, w1: f32) -> vec3<f32> {
    let p0 = pga_apply_rotor_translation(rot0, tr0, rest_pos);
    let p1 = pga_apply_rotor_translation(rot1, tr1, rest_pos);
    return mix(p0, p1, clamp(w1, 0.0, 1.0));
}

fn fau06_thunniform_strouhal_thrust(tail_freq_hz: f32, tail_amp_m: f32, swim_speed_ms: f32, fin_area_m2: f32) -> vec2<f32> {
    let u = max(swim_speed_ms, 0.05);
    let st = (tail_freq_hz * tail_amp_m) / u;
    let d_st = (st - 0.30) / 0.12;
    let eff = exp(-0.5 * (d_st * d_st));
    let tf_a = tail_freq_hz * tail_amp_m;
    let thrust_n = 512.0 * max(fin_area_m2, 0.0) * (tf_a * tf_a) * eff;
    return vec2<f32>(st, thrust_n);
}

fn fau07_flapping_wing_quasi_steady_lift(air_rho: f32, wing_vel_ms: f32, wing_area_m2: f32, aoa_rad: f32) -> vec2<f32> {
    let cl = 0.22 + 1.58 * sin(2.0 * aoa_rad);
    let cd = 1.46 - 1.36 * cos(2.0 * aoa_rad);
    let q = 0.5 * max(air_rho, 0.1) * wing_vel_ms * wing_vel_ms * max(wing_area_m2, 0.0);
    return vec2<f32>(q * cl, q * cd);
}

fn fau08_fossorial_granular_rft_drag(depth_z_m: f32, limb_area_m2: f32, beta_orient_rad: f32, grain_stiffness: f32) -> vec2<f32> {
    let scale = max(depth_z_m, 0.0) * max(limb_area_m2, 0.0) * max(grain_stiffness, 1.0);
    return vec2<f32>(scale * sin(2.0 * beta_orient_rad), scale * (0.65 + 0.45 * cos(2.0 * beta_orient_rad)));
}

fn fau09_fossil_retrodeformation_unstrain(deformed_pt: vec3<f32>, inv_stretch_diag: vec3<f32>) -> vec3<f32> {
    return deformed_pt * max(inv_stretch_diag, vec3<f32>(0.2));
}

fn fau10_allometric_kleiber_scaling(body_mass_kg: f32, ref_mass_kg: f32) -> vec2<f32> {
    let ratio = max(body_mass_kg, 1.0e-4) / max(ref_mass_kg, 1.0e-4);
    return vec2<f32>(pow(ratio, 0.3333333), pow(ratio, 0.75));
}

fn fau11_gibsonian_climb_jump_affordance(step_height_m: f32, leg_length_m: f32, slope_rad: f32) -> vec2<f32> {
    let ratio = step_height_m / max(leg_length_m, 0.05);
    let step_ok = 1.0 - smoothstep(0.72, 0.92, ratio);
    let walk_ok = 1.0 - smoothstep(0.52, 0.78, slope_rad);
    return vec2<f32>(step_ok, walk_ok);
}

fn fau12_boids_separation_alignment_steer(self_vel: vec3<f32>, neighbor_offset: vec3<f32>, neighbor_vel: vec3<f32>, sep_radius: f32) -> vec3<f32> {
    let d = max(length(neighbor_offset), 1.0e-4);
    let sep_w = max(1.0 - d / max(sep_radius, 0.05), 0.0);
    let sep = (-neighbor_offset / d) * sep_w * 1.5;
    let align = (neighbor_vel - self_vel) * 0.35;
    return safe_normalize3(self_vel + sep + align, vec3<f32>(0.0, 0.0, 1.0));
}

fn fau13_groom_cosserat_strand_follow(prev_node: vec3<f32>, curr_node: vec3<f32>, seg_len_m: f32, gravity_droop: f32) -> vec3<f32> {
    let sagged = curr_node + vec3<f32>(0.0, -max(gravity_droop, 0.0), 0.0);
    let dir = safe_normalize3(sagged - prev_node, vec3<f32>(0.0, -1.0, 0.0));
    return prev_node + dir * max(seg_len_m, 1.0e-4);
}

fn fau14_groom_strand_lod_density(screen_width_px: f32, base_radius_mm: f32) -> vec2<f32> {
    let decimate = clamp(screen_width_px / 24.0, 0.125, 1.0);
    let compensated_r = base_radius_mm * inverseSqrt(decimate);
    return vec2<f32>(decimate, compensated_r);
}

fn fau15_marschner_keratin_glint4(
    lambdas_nm: vec4<f32>,
    sin_theta_i: f32,
    sin_theta_o: f32,
    cos_phi_d: f32,
    eumelanin: f32,
    cuticle_tilt_rad: f32
) -> vec4<f32> {
    let theta_h = 0.5 * (asin(clamp(sin_theta_i, -1.0, 1.0)) + asin(clamp(sin_theta_o, -1.0, 1.0)));
    let beta_r = 0.14;
    let dr_r = (theta_h + cuticle_tilt_rad) / beta_r;
    let dr_tt = (theta_h - 0.5 * cuticle_tilt_rad) / (beta_r * 0.75);
    let dr_trt = (theta_h - 1.5 * cuticle_tilt_rad) / (beta_r * 1.35);
    let lobe_r = exp(-0.5 * (dr_r * dr_r)) * 0.11;
    let lobe_tt = exp(-0.5 * (dr_tt * dr_tt))
                * max(-cos_phi_d, 0.0) * 0.42;
    let lobe_trt = exp(-0.5 * (dr_trt * dr_trt)) * 0.24;
    let wl_um = max(lambdas_nm * 0.001, vec4<f32>(0.32));
    let sigma_mel = pow(vec4<f32>(0.55) / wl_um, vec4<f32>(3.4)) * clamp(eumelanin, 0.0, 2.0);
    let trans1 = exp(-sigma_mel * 0.85);
    return clamp(vec4<f32>(lobe_r) + trans1 * lobe_tt + (trans1 * trans1) * lobe_trt, vec4<f32>(0.0), vec4<f32>(1.0));
}

fn fau16_avian_barbule_grating_order1(lambdas_nm: vec4<f32>, sin_i: f32, sin_o: f32, barbule_pitch_nm: f32) -> vec4<f32> {
    let d_sin = abs(sin_i - sin_o) * max(barbule_pitch_nm, 350.0);
    let d_grat = (lambdas_nm - vec4<f32>(d_sin)) / vec4<f32>(28.0);
    return exp(-0.5 * (d_grat * d_grat));
}

fn fau17_chitin_multilayer_airy4(lambdas_nm: vec4<f32>, cos_theta_i: f32, layer_nm: f32) -> vec4<f32> {
    return emf_airy_thin_film4(cos_theta_i, layer_nm, vec4<f32>(1.56), lambdas_nm);
}

fn fau18_teleost_guanine_platelet_glint4(lambdas_nm: vec4<f32>, cos_theta_i: f32, platelet_tilt: f32) -> vec4<f32> {
    let eff_cos = clamp(cos_theta_i + 0.15 * sin(platelet_tilt), 0.05, 1.0);
    return emf_airy_thin_film4(eff_cos, 95.0, vec4<f32>(1.83), lambdas_nm);
}

fn fau19_cephalopod_chromatophore_iridophore4(lambdas_nm: vec4<f32>, sac_expansion01: f32, irid_spacing_nm: f32) -> vec4<f32> {
    let pigment = mix(vec4<f32>(0.85), vec4<f32>(0.42, 0.12, 0.06, 0.05), clamp(sac_expansion01, 0.0, 1.0));
    let d_irid = (lambdas_nm - vec4<f32>(2.0 * 1.42 * max(irid_spacing_nm, 90.0))) / vec4<f32>(35.0);
    let irid = exp(-0.5 * (d_irid * d_irid));
    return clamp(pigment * (0.45 + 0.55 * irid), vec4<f32>(0.01), vec4<f32>(0.98));
}

fn fau20_bouligand_bragg_stokes(
    lambdas_nm: vec4<f32>,
    cos_theta_i: f32,
    pitch_nm: f32,
    avg_ior: f32,
    birefringence_dn: f32
) -> vec4<f32> {
    let sin2_i = max(1.0 - cos_theta_i * cos_theta_i, 0.0);
    let cos_t = sqrt(max(1.0 - sin2_i / max(avg_ior * avg_ior, 1.0), 0.02));
    let bragg_peak_nm = max(pitch_nm, 180.0) * avg_ior * cos_t;
    let bandwidth_nm = max(pitch_nm * clamp(birefringence_dn, 0.01, 0.25), 14.0);
    let d_bragg = (lambdas_nm - vec4<f32>(bragg_peak_nm)) / vec4<f32>(bandwidth_nm);
    let refl4 = 0.88 * exp(-0.5 * (d_bragg * d_bragg));
    let i_mean = dot(refl4, vec4<f32>(0.25));
    let quv = emf_enforce_stokes_passivity(max(i_mean, 1.0e-5), vec3<f32>(0.0, 0.0, -0.82 * i_mean));
    return vec4<f32>(i_mean, quv);
}

fn fau20_amphibian_mucous_coat_fresnel(cos_theta_i: f32, mucus_thickness_nm: f32, lambdas_nm: vec4<f32>) -> vec4<f32> {
    return emf_airy_thin_film4(cos_theta_i, mucus_thickness_nm, vec4<f32>(1.345), lambdas_nm);
}

fn fau21_raup_shell_nacre_spiral(theta_rad: f32, expansion_w: f32, translation_t: f32, cos_i: f32, lambdas_nm: vec4<f32>) -> vec4<f32> {
    let r_spiral = pow(max(expansion_w, 1.05), theta_rad / ETALON_TAU);
    let nacre4 = emf_airy_thin_film4(cos_i, 380.0, vec4<f32>(1.68), lambdas_nm);
    return vec4<f32>(nacre4.xyz, r_spiral * (1.0 + 0.01 * translation_t));
}

fn fau22_cnidarian_mesoglea_translucency4(lambdas_nm: vec4<f32>, thickness_mm: f32, bell_pulse01: f32) -> vec4<f32> {
    let scatter = pow(vec4<f32>(480.0) / max(lambdas_nm, vec4<f32>(320.0)), vec4<f32>(2.2)) * 0.14;
    return exp(-scatter * max(thickness_mm, 0.2) * (0.8 + 0.4 * bell_pulse01));
}

fn fau23_luciferin_bioluminescence4(lambdas_nm: vec4<f32>, peak_nm: f32, atp_gate01: f32) -> vec4<f32> {
    let d_luc = (lambdas_nm - vec4<f32>(peak_nm)) / vec4<f32>(26.0);
    return exp(-0.5 * (d_luc * d_luc)) * clamp(atp_gate01, 0.0, 1.0);
}

fn fau24_keratin_horn_aniso_ggx(ndoth: f32, tdoth: f32, bdoth: f32, alpha_t: f32, alpha_b: f32) -> f32 {
    let at = max(alpha_t, 0.03);
    let ab = max(alpha_b, 0.03);
    let d_term = (tdoth * tdoth) / (at * at) + (bdoth * bdoth) / (ab * ab) + ndoth * ndoth;
    return 1.0 / max(3.14159265 * at * ab * d_term * d_term, 1.0e-5);
}

fn fau25_lif_snn_membrane_step(v_mem: f32, synaptic_current: f32, tau_decay: f32, v_thresh: f32) -> vec2<f32> {
    let v_next = v_mem * clamp(tau_decay, 0.5, 0.999) + synaptic_current;
    let spiked = step(v_thresh, v_next);
    return vec2<f32>(select(v_next, 0.0, spiked > 0.5), spiked);
}

fn fau25_ommatidia_pseudopupil_mask(view_dir: vec3<f32>, facet_normal: vec3<f32>, acceptance_rad: f32) -> f32 {
    let ang = acos(clamp(dot(view_dir, facet_normal), -1.0, 1.0));
    return 1.0 - exp(-0.5 * pow(ang / max(acceptance_rad, 0.015), 2.0));
}

fn fau26_tapetum_lucidum_eyeshine4(lambdas_nm: vec4<f32>, view_light_cos: f32, peak_nm: f32) -> vec4<f32> {
    let retro = pow(clamp(view_light_cos, 0.0, 1.0), 28.0);
    let d_tap = (lambdas_nm - vec4<f32>(peak_nm)) / vec4<f32>(45.0);
    return exp(-0.5 * (d_tap * d_tap)) * retro;
}

fn fau27_syrinx_two_tone_harmonic(time_s: f32, f_left_hz: f32, f_right_hz: f32, mod_depth: f32) -> f32 {
    let s_l = sin(ETALON_TAU * f_left_hz * time_s);
    let s_r = sin(ETALON_TAU * f_right_hz * time_s);
    return 0.5 * (s_l + s_r) + clamp(mod_depth, 0.0, 0.5) * s_l * s_r;
}

fn fau28_umwelt_tetrachromat_uv_cone4(rad4: vec4<f32>, lambdas_nm: vec4<f32>) -> vec4<f32> {
    let d_uvs = (lambdas_nm - vec4<f32>(370.0)) / vec4<f32>(22.0);
    let d_sws = (lambdas_nm - vec4<f32>(448.0)) / vec4<f32>(26.0);
    let d_mws = (lambdas_nm - vec4<f32>(508.0)) / vec4<f32>(30.0);
    let d_lws = (lambdas_nm - vec4<f32>(570.0)) / vec4<f32>(34.0);
    let uvs = dot(rad4, exp(-0.5 * (d_uvs * d_uvs))) * 0.25;
    let sws = dot(rad4, exp(-0.5 * (d_sws * d_sws))) * 0.25;
    let mws = dot(rad4, exp(-0.5 * (d_mws * d_mws))) * 0.25;
    let lws = dot(rad4, exp(-0.5 * (d_lws * d_lws))) * 0.25;
    return vec4<f32>(uvs, sws, mws, lws);
}

fn fau29_umwelt_trpa1_pit_bolometer(sink1_flux: EmfEcologicalFlux16, baseline_lwir_wm2: f32) -> f32 {
    let delta_wm2 = sink1_flux.uv_par_nir_lwir_wm2.w - baseline_lwir_wm2;
    return clamp(delta_wm2 * 0.025, -1.0, 1.0);
}

fn fau30_umwelt_biosonar_doppler_echo(emit_khz: f32, range_m: f32, target_radial_vel_ms: f32) -> vec2<f32> {
    let delay_ms = (2.0 * max(range_m, 0.05) / 343.0) * 1000.0;
    let recv_khz = emit_khz * (343.0 + target_radial_vel_ms) / max(343.0 - target_radial_vel_ms, 50.0);
    return vec2<f32>(delay_ms, recv_khz - emit_khz);
}

fn fau31_umwelt_ampullae_dipole_uv_cm(sensor_pos_m: vec3<f32>, prey_pos_m: vec3<f32>, dipole_ua_m: vec3<f32>, water_sigma_sm: f32) -> f32 {
    let r = sensor_pos_m - prey_pos_m;
    let r2 = max(dot(r, r), 0.0025);
    let e_mag_vm = length(dipole_ua_m) * 1.0e-6 / (6.2831853 * max(water_sigma_sm, 0.01) * r2 * sqrt(r2));
    return e_mag_vm * 10000.0;
}

fn fau32_sensory_umwelt_response(
    sink1_flux: EmfEcologicalFlux16,
    heading_enu: vec3<f32>,
    geomag_enu: vec3<f32>,
    species_sensory_mask: u32
) -> vec4<f32> {
    let flux = max(sink1_flux.uv_par_nir_lwir_wm2, vec4<f32>(0.0));
    let uv_salience = select(0.0, flux.x / max(flux.x + flux.y * 0.25, 1.0e-4), (species_sensory_mask & 1u) != 0u);
    let lwir_bolometer = select(0.0, clamp((flux.w - 300.0) * 0.008, -1.0, 1.0), (species_sensory_mask & 2u) != 0u);
    let h_dir = safe_normalize3(heading_enu, vec3<f32>(0.0, 1.0, 0.0));
    let b_dir = safe_normalize3(geomag_enu, vec3<f32>(0.0, 0.7071, -0.7071));
    let cos_inc = dot(h_dir, b_dir);
    let cos2_inc = cos_inc * cos_inc;
    let photo_gate = smoothstep(0.02, 1.5, flux.x + 0.35 * flux.y);
    let singlet_yield = select(
        0.0,
        photo_gate * (0.25 + 0.35 * cos2_inc + 0.12 * sin(2.0 * acos(clamp(sqrt(cos2_inc), 0.0, 1.0)))),
        (species_sensory_mask & 4u) != 0u
    );
    return vec4<f32>(uv_salience, lwir_bolometer, singlet_yield, clamp(log2(flux.y + 1.0) * 0.1, 0.0, 1.0));
}

fn fau33_umwelt_chemosensory_plume_conc(downwind_x_m: f32, crosswind_yz_m: vec2<f32>, wind_u_ms: f32, diff_d: f32) -> f32 {
    let x = max(downwind_x_m, 0.05);
    let r2 = dot(crosswind_yz_m, crosswind_yz_m);
    let spread = 4.0 * max(diff_d, 0.01) * x / max(wind_u_ms, 0.1);
    return exp(-r2 / spread) / max(3.14159265 * spread * max(wind_u_ms, 0.1), 1.0e-4);
}

fn fau34_kooijman_deb_reserve_mobilize(reserve_e_j: f32, struct_vol_cm3: f32, kappa_soma: f32, v_cond: f32, maint_km: f32) -> vec2<f32> {
    let l_cm = pow(max(struct_vol_cm3, 1.0e-4), 0.3333333);
    let pc_j_d = max(reserve_e_j, 0.0) * (max(v_cond, 0.01) / l_cm + max(maint_km, 0.001));
    return vec2<f32>(pc_j_d * clamp(kappa_soma, 0.1, 0.99), pc_j_d * (1.0 - clamp(kappa_soma, 0.1, 0.99)));
}
