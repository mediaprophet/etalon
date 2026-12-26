import etalon::std::containers::{EmfEcologicalFlux16};
import etalon::std::emf_optics::{
    emf_cauchy_ior4,
    emf_refract_dispersive4,
    emf_fresnel_dielectric_stokes4,
    emf_fresnel_conductor_spectral4
};
import etalon::std::emf_shifts::{emf_beer_lambert_transmittance4, emf_planck_spectral_radiance4, emf_airy_thin_film4};

fn poi01_complex_conductor_reflectance4(cos_theta_i: f32, eta4: vec4<f32>, kappa4: vec4<f32>) -> vec4<f32> {
    return clamp(emf_fresnel_conductor_spectral4(cos_theta_i, eta4, kappa4, 0.0).refl4, vec4<f32>(0.0), vec4<f32>(1.0));
}

fn poi02_automotive_clearcoat_flake(cos_theta_i: f32, ndoth_flake: f32, clearcoat_ior: f32, flake_roughness: f32) -> vec2<f32> {
    let f0 = pow((clearcoat_ior - 1.0) / max(clearcoat_ior + 1.0, 1.001), 2.0);
    let coat_f = f0 + (1.0 - f0) * pow(clamp(1.0 - cos_theta_i, 0.0, 1.0), 5.0);
    let a2 = pow(clamp(flake_roughness, 0.02, 1.0), 4.0);
    let denom = fma(ndoth_flake * ndoth_flake, a2 - 1.0, 1.0);
    let flake_d = a2 / max(3.14159265 * denom * denom, 1.0e-5);
    return vec2<f32>(coat_f, (1.0 - coat_f) * min(flake_d, 16.0));
}

fn poi03_dispersive_glass_transmittance4(
    incident_dir: vec3<f32>,
    normal_dir: vec3<f32>,
    lambdas_nm: vec4<f32>,
    cauchy_abc: vec3<f32>,
    bulk_sigma_a4: vec4<f32>,
    thickness_m: f32
) -> array<vec4<f32>, 2> {
    let ior4 = emf_cauchy_ior4(lambdas_nm, cauchy_abc.x, cauchy_abc.y, cauchy_abc.z);
    let eta4 = vec4<f32>(1.0) / max(ior4, vec4<f32>(1.001));
    let refr = emf_refract_dispersive4(incident_dir, normal_dir, eta4);
    let fres = emf_fresnel_dielectric_stokes4(abs(dot(incident_dir, normal_dir)), ior4, 0.0);
    let refl4 = mix(fres.refl4, vec4<f32>(1.0), refr.tir_mask4);
    let absorb4 = emf_beer_lambert_transmittance4(max(bulk_sigma_a4, vec4<f32>(0.0)), max(thickness_m, 0.0));
    return array<vec4<f32>, 2>(refl4, (vec4<f32>(1.0) - refl4) * absorb4);
}

fn poi04_jacquard_microfiber_sheen(ndotv: f32, ndoth: f32, sheen_roughness: f32) -> f32 {
    let r = clamp(sheen_roughness, 0.05, 1.0);
    let sin2h = max(1.0 - ndoth * ndoth, 1.0e-4);
    let charlie_d = (2.0 + 1.0 / r) * pow(sin2h, 0.5 / r) * 0.15915494;
    let rim = pow(clamp(1.0 - ndotv, 0.0, 1.0), 2.5);
    return min(charlie_d * (0.35 + 0.65 * rim), 4.0);
}

fn poi05_woven_warp_weft_highlight(uv_thread: vec2<f32>, half_tangent_u: f32, half_bitangent_v: f32, yarn_shininess: f32) -> f32 {
    let cell = fract(uv_thread);
    let is_warp = step(0.5, fract(floor(uv_thread.x) * 0.5 + floor(uv_thread.y) * 0.5));
    let sin_u = clamp((cell.x - 0.5) * 1.8, -0.95, 0.95);
    let sin_v = clamp((cell.y - 0.5) * 1.8, -0.95, 0.95);
    let spec_warp = exp(-pow(abs(half_tangent_u - sin_u) * max(yarn_shininess, 2.0), 2.0));
    let spec_weft = exp(-pow(abs(half_bitangent_v - sin_v) * max(yarn_shininess, 2.0), 2.0));
    return mix(spec_weft, spec_warp, is_warp);
}

fn poi06_porous_concrete_wet_darkening(dry_albedo4: vec4<f32>, porosity: f32, moisture01: f32) -> vec4<f32> {
    let wet = clamp(porosity * moisture01, 0.0, 0.95);
    let lekner = dry_albedo4 * (1.0 - 0.58 * wet) / (vec4<f32>(1.0) - dry_albedo4 * (0.42 * wet));
    return clamp(lekner, vec4<f32>(0.01), vec4<f32>(0.98));
}

fn poi07_retroreflective_cube_corner(view_dir: vec3<f32>, light_dir: vec3<f32>, cone_half_rad: f32) -> f32 {
    let retro_cos = clamp(dot(view_dir, light_dir), -1.0, 1.0);
    let ang = acos(retro_cos);
    return exp(-0.5 * pow(ang / max(cone_half_rad, 0.005), 2.0));
}

fn poi08_uv_photodegradation_weathering_step(
    current_damage01: f32,
    sink1_flux: EmfEcologicalFlux16,
    relative_humidity01: f32,
    quantum_yield_k: f32,
    dt_hours: f32
) -> f32 {
    let uv_wm2 = max(sink1_flux.uv_par_nir_lwir_wm2.x, 0.0);
    let thermal_accel = 1.0 + 0.002 * max(sink1_flux.uv_par_nir_lwir_wm2.w - 300.0, 0.0);
    let moisture_factor = 0.25 + 0.75 * clamp(relative_humidity01, 0.0, 1.0);
    let d_damage = uv_wm2 * max(quantum_yield_k, 0.0) * moisture_factor * thermal_accel * max(dt_hours, 0.0);
    return clamp(current_damage01 + d_damage * (1.0 - current_damage01), 0.0, 1.0);
}

fn poi09_garment_xpbd_seam_delta(p_a: vec3<f32>, p_b: vec3<f32>, rest_len_m: f32, compliance_alpha: f32, dt: f32) -> vec3<f32> {
    let d = p_b - p_a;
    let dist = max(length(d), 1.0e-6);
    let c = dist - max(rest_len_m, 0.0);
    let alpha_tilde = max(compliance_alpha, 0.0) / max(dt * dt, 1.0e-6);
    let dlambda = -c / (2.0 + alpha_tilde);
    return (d / dist) * (-dlambda);
}

fn poi10_cad_sdfb_bijective_region(sdf_outer: f32, sdf_lumen: f32, cut_plane_d: f32) -> vec2<f32> {
    let shell_sdf = max(sdf_outer, -sdf_lumen);
    let cut_sdf = max(shell_sdf, cut_plane_d);
    let is_lumen = (sdf_lumen < 0.002) && (sdf_outer < 0.0);
    let is_cut = (abs(cut_plane_d) < 0.002) && (shell_sdf < 0.0);
    let region_2bit = select(select(1.0, 3.0, is_lumen), 2.0, is_cut);
    return vec2<f32>(cut_sdf, region_2bit);
}

fn poi11_engineering_section_cutaway(
    sdf_body_m: f32,
    world_pos_m: vec3<f32>,
    section_plane_n_d: vec4<f32>,
    hatch_pitch_m: f32
) -> vec3<f32> {
    let d_plane = dot(world_pos_m, section_plane_n_d.xyz) - section_plane_n_d.w;
    let sdf_cut = max(sdf_body_m, d_plane);
    let on_cut_face = (abs(d_plane) < 0.002) && (sdf_body_m < 0.0);
    let region_code = select(select(0.0, 1.0, abs(sdf_body_m) < 0.002), 2.0, on_cut_face);
    let coord = (world_pos_m.x + world_pos_m.y + world_pos_m.z) / max(hatch_pitch_m, 1.0e-3);
    let dist_line = abs(fract(coord) - 0.5);
    let aa_w = max(fwidth(coord), 0.02);
    let iso_hatch = 1.0 - smoothstep(0.08 - aa_w, 0.08 + aa_w, dist_line);
    return vec3<f32>(sdf_cut, region_code, select(0.0, iso_hatch, on_cut_face));
}

fn poi12_exploded_bom_part_offset(part_center_m: vec3<f32>, assembly_origin_m: vec3<f32>, explode_t01: f32, tier_depth: f32) -> vec3<f32> {
    let radial = part_center_m - assembly_origin_m;
    let dir = radial * inverseSqrt(max(dot(radial, radial), 1.0e-6));
    let smooth_t = smoothstep(0.0, 1.0, clamp(explode_t01, 0.0, 1.0));
    return part_center_m + dir * (smooth_t * max(tier_depth, 0.1) * 0.45);
}

fn poi13_fea_von_mises_stress(sigma_xyz: vec3<f32>, tau_xy_yz_zx: vec3<f32>) -> f32 {
    let dxy = sigma_xyz.x - sigma_xyz.y;
    let dyz = sigma_xyz.y - sigma_xyz.z;
    let dzx = sigma_xyz.z - sigma_xyz.x;
    let j2 = 0.5 * (dxy * dxy + dyz * dyz + dzx * dzx) + 3.0 * dot(tau_xy_yz_zx, tau_xy_yz_zx);
    return sqrt(max(j2, 0.0));
}

fn poi14_cfd_thermal_nusselt_flux(reynolds_re: f32, prandtl_pr: f32, delta_temp_k: f32, k_fluid_wm_k: f32, char_len_m: f32) -> f32 {
    let nu = 2.0 + 0.6 * sqrt(max(reynolds_re, 0.0)) * pow(max(prandtl_pr, 0.1), 0.3333333);
    let h_conv = nu * max(k_fluid_wm_k, 1.0e-3) / max(char_len_m, 1.0e-3);
    return h_conv * delta_temp_k;
}

fn poi15_microgrid_mppt_soc_step(soc01: f32, pv_irradiance_wm2: f32, load_w: f32, capacity_wh: f32, panel_area_m2: f32, dt_hours: f32) -> vec2<f32> {
    let pv_w = max(pv_irradiance_wm2, 0.0) * max(panel_area_m2, 0.0) * 0.215;
    let net_w = pv_w - max(load_w, 0.0);
    let next_soc = clamp(soc01 + (net_w * max(dt_hours, 0.0)) / max(capacity_wh, 1.0), 0.0, 1.0);
    return vec2<f32>(next_soc, net_w);
}

fn poi16_pbr_cavity_edge_wear_mask(ambient_occlusion: f32, mean_curvature: f32, wear_amount01: f32) -> f32 {
    let exposed_edge = clamp(mean_curvature * 1.5, 0.0, 1.0) * clamp(ambient_occlusion, 0.0, 1.0);
    return smoothstep(1.0 - clamp(wear_amount01, 0.01, 0.99), 1.0, exposed_edge);
}

fn poi17_anchor_emf_opponent_decode(rgb_linear: vec3<f32>) -> vec3<f32> {
    let luma = dot(rgb_linear, vec3<f32>(0.2126, 0.7152, 0.0722));
    let rg = rgb_linear.x - rgb_linear.y;
    let by = 0.5 * (rgb_linear.x + rgb_linear.y) - rgb_linear.z;
    return vec3<f32>(luma, rg, by);
}

fn poi18_anchor_sauvola_threshold(pixel_luma: f32, local_mean: f32, local_std: f32, k_gain: f32) -> f32 {
    let thresh = local_mean * (1.0 + clamp(k_gain, 0.05, 0.6) * (local_std / 0.5 - 1.0));
    return step(thresh, pixel_luma);
}

fn poi19_anchor_tps_radial_basis(p_uv: vec2<f32>, ctrl_uv: vec2<f32>) -> f32 {
    let r2 = dot(p_uv - ctrl_uv, p_uv - ctrl_uv);
    return select(0.0, r2 * log(max(r2, 1.0e-8)) * 0.5, r2 > 1.0e-8);
}

fn poi20_live_photon_loop_pad_score(measured_delta_rgb: vec3<f32>, expected_challenge_rgb: vec3<f32>, latency_ms: f32) -> f32 {
    let m_len = max(length(measured_delta_rgb), 1.0e-5);
    let e_len = max(length(expected_challenge_rgb), 1.0e-5);
    let corr = clamp(dot(measured_delta_rgb, expected_challenge_rgb) / (m_len * e_len), 0.0, 1.0);
    let latency_ok = 1.0 - smoothstep(24.0, 32.0, max(latency_ms, 0.0));
    return corr * latency_ok;
}

fn poi21_kirchhoff_lwir_emission4(
    lambdas_lwir_nm: vec4<f32>,
    spectral_absorptance4: vec4<f32>,
    von_mises_stress_mpa: f32,
    base_temp_k: f32
) -> vec4<f32> {
    let thermoelastic_dt_k = clamp(von_mises_stress_mpa * 0.035, 0.0, 180.0);
    let emissivity4 = clamp(spectral_absorptance4, vec4<f32>(0.02), vec4<f32>(0.99));
    return emissivity4 * emf_planck_spectral_radiance4(lambdas_lwir_nm, base_temp_k + thermoelastic_dt_k, 310.0);
}

fn poi22_tsdf_voxel_running_fuse(prev_tsdf_w: vec2<f32>, sdf_obs: f32, trunc_m: f32, obs_w: f32) -> vec2<f32> {
    let clamped_sdf = clamp(sdf_obs / max(trunc_m, 1.0e-3), -1.0, 1.0);
    let valid = sdf_obs >= -max(trunc_m, 1.0e-3);
    let w_new = min(prev_tsdf_w.y + select(0.0, obs_w, valid), 64.0);
    let tsdf_new = select(prev_tsdf_w.x, (prev_tsdf_w.x * prev_tsdf_w.y + clamped_sdf * obs_w) / max(w_new, 1.0e-4), valid);
    return vec2<f32>(tsdf_new, w_new);
}

fn poi08_silicon_die_oxide_iridescence4(lambdas_nm: vec4<f32>, cos_theta_i: f32, sio2_thickness_nm: f32) -> vec4<f32> {
    return emf_airy_thin_film4(cos_theta_i, sio2_thickness_nm, vec4<f32>(1.46), lambdas_nm);
}
