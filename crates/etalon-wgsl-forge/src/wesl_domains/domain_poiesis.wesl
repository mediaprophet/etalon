import etalon::std::containers::{EmfEcologicalFlux16};
import etalon::std::emf_optics::{
    emf_cauchy_ior4,
    emf_refract_dispersive4,
    emf_fresnel_dielectric_stokes4,
    emf_fresnel_conductor_spectral4
};
import etalon::std::emf_shifts::{emf_beer_lambert_transmittance4, emf_planck_spectral_radiance4};

// POI-01..02: Complex-IOR Conductor Spectral Fresnel over Measured/Drude-Lorentz (eta(lambda), kappa(lambda))
fn poi01_complex_conductor_reflectance4(
    cos_theta_i: f32,
    eta4: vec4<f32>,
    kappa4: vec4<f32>
) -> vec4<f32> {
    return clamp(emf_fresnel_conductor_spectral4(cos_theta_i, eta4, kappa4, 0.0).refl4, vec4<f32>(0.0), vec4<f32>(1.0));
}

// POI-03: Dispersive Architectural / Optical Crown & Flint Glass with Wavelength-Selective TIR & Beer-Lambert Bulk Tint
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
    let cos_i = abs(dot(incident_dir, normal_dir));
    let fres = emf_fresnel_dielectric_stokes4(cos_i, ior4, 0.0);
    let refl4 = mix(fres.refl4, vec4<f32>(1.0), refr.tir_mask4);
    let absorb4 = emf_beer_lambert_transmittance4(max(bulk_sigma_a4, vec4<f32>(0.0)), max(thickness_m, 0.0));
    let trans4 = (vec4<f32>(1.0) - refl4) * absorb4;
    return array<vec4<f32>, 2>(refl4, trans4);
}

// POI-04..06: Sadeghi / Irawan Anisotropic Woven Warp-Weft Yarn Micro-Cylinder Highlight
fn poi05_woven_warp_weft_highlight(
    uv_thread: vec2<f32>,
    half_tangent_u: f32,
    half_bitangent_v: f32,
    yarn_shininess: f32
) -> f32 {
    let cell = fract(uv_thread);
    let is_warp = step(0.5, fract(floor(uv_thread.x) * 0.5 + floor(uv_thread.y) * 0.5));
    let sin_u = clamp((cell.x - 0.5) * 1.8, -0.95, 0.95);
    let sin_v = clamp((cell.y - 0.5) * 1.8, -0.95, 0.95);
    let spec_warp = exp(-pow(abs(half_tangent_u - sin_u) * max(yarn_shininess, 2.0), 2.0));
    let spec_weft = exp(-pow(abs(half_bitangent_v - sin_v) * max(yarn_shininess, 2.0), 2.0));
    return mix(spec_weft, spec_warp, is_warp);
}

// POI-08: Sink 1 Coupled Polymer/Coating UV-A Photodegradation & Galvanic Humidity Oxidation Rate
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

// POI-10..12: Bijective B-Rep / SDFB Engineering Section Cutaway & ISO Cross-Hatch Mask
// Preserves exact 2-bit topological region: 0 = exterior, 1 = original boundary, 2 = live section cut face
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

// POI-21..22: Kirchhoff LWIR Thermal Stress Emission (epsilon(lambda) == alpha(lambda))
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
