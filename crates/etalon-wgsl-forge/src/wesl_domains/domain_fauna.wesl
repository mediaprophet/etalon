import etalon::std::containers::{EmfEcologicalFlux16};
import etalon::std::math::{ETALON_TAU, safe_normalize3};
import etalon::std::emf_core::{emf_enforce_stokes_passivity};

// FAU-01..04: 4-Regime Fauna Biomechanics — Volume-preserving muscular hydrostat radial expansion
fn fau02_muscular_hydrostat_radius(rest_radius_m: f32, longitudinal_stretch: f32, bend_curvature: f32) -> vec2<f32> {
    let ls = clamp(longitudinal_stretch, 0.45, 2.25);
    let lr = inverseSqrt(ls);
    let det_f = ls * lr * lr;
    let radius = rest_radius_m * lr * (1.0 + 0.04 * clamp(bend_curvature, -2.0, 2.0));
    return vec2<f32>(max(radius, 1.0e-4), det_f);
}

// FAU-04: Undulatory anguilliform/carangiform swimming/slithering lateral travelling wave
fn fau04_undulatory_spine_offset(spine_s01: f32, time_s: f32, tail_amp_m: f32, freq_hz: f32, body_waves: f32) -> f32 {
    let s = clamp(spine_s01, 0.0, 1.0);
    let envelope = mix(0.08, 1.0, s * s);
    let phase = ETALON_TAU * (body_waves * s - freq_hz * time_s);
    return tail_amp_m * envelope * sin(phase);
}

// FAU-15..17: Marschner dual-glint (R, TT, TRT) keratin hair/fur/feather longitudinal scattering lobes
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
    let lobe_r = exp(-0.5 * pow((theta_h + cuticle_tilt_rad) / beta_r, 2.0)) * 0.11;
    let lobe_tt = exp(-0.5 * pow((theta_h - 0.5 * cuticle_tilt_rad) / (beta_r * 0.75), 2.0))
                * max(-cos_phi_d, 0.0) * 0.42;
    let lobe_trt = exp(-0.5 * pow((theta_h - 1.5 * cuticle_tilt_rad) / (beta_r * 1.35), 2.0)) * 0.24;
    let wl_um = max(lambdas_nm * 0.001, vec4<f32>(0.32));
    let sigma_mel = pow(vec4<f32>(0.55) / wl_um, vec4<f32>(3.4)) * clamp(eumelanin, 0.0, 2.0);
    let trans1 = exp(-sigma_mel * 0.85);
    let trans2 = trans1 * trans1;
    return clamp(vec4<f32>(lobe_r) + trans1 * lobe_tt + trans2 * lobe_trt, vec4<f32>(0.0), vec4<f32>(1.0));
}

// FAU-19..21: Bouligand helicoidal cuticle / feather barbule Bragg iridescence & left-circular Stokes V polarization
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
    let refl4 = 0.88 * exp(-0.5 * pow((lambdas_nm - vec4<f32>(bragg_peak_nm)) / vec4<f32>(bandwidth_nm), vec4<f32>(2.0)));
    let i_mean = dot(refl4, vec4<f32>(0.25));
    let quv = emf_enforce_stokes_passivity(max(i_mean, 1.0e-5), vec3<f32>(0.0, 0.0, -0.82 * i_mean));
    return vec4<f32>(i_mean, quv);
}

// FAU-25: Leaky Integrate-and-Fire (LIF) .p64 spiking neural network sensory-motor steering step
fn fau25_lif_snn_membrane_step(v_mem: f32, synaptic_current: f32, tau_decay: f32, v_thresh: f32) -> vec2<f32> {
    let v_next = v_mem * clamp(tau_decay, 0.5, 0.999) + synaptic_current;
    let spiked = step(v_thresh, v_next);
    let v_reset = select(v_next, 0.0, spiked > 0.5);
    return vec2<f32>(v_reset, spiked);
}

// FAU-27..34: Sink 1 Ecological Agent Sensory Umwelt Evaluator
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
    let cos2_inc = pow(dot(h_dir, b_dir), 2.0);
    let photo_gate = smoothstep(0.02, 1.5, flux.x + 0.35 * flux.y);
    let singlet_yield = select(
        0.0,
        photo_gate * (0.25 + 0.35 * cos2_inc + 0.12 * sin(2.0 * acos(clamp(sqrt(cos2_inc), 0.0, 1.0)))),
        (species_sensory_mask & 4u) != 0u
    );
    let total_par_log = clamp(log2(flux.y + 1.0) * 0.1, 0.0, 1.0);
    return vec4<f32>(uv_salience, lwir_bolometer, singlet_yield, total_par_log);
}
