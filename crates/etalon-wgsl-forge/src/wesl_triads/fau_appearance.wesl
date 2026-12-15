// Etalon WESL SOTA Three-Stage GPU Kernel Triad (`etalon::triads::fau_appearance`)
// WP-R3-04: 100% of FAU-18..34 (Pelage, Plumage, Cuticle, Chromatophores, Bioluminescence,
// Bio-Acoustics & Sensory Umwelt) across Compute, Fullscreen Triangle Vertex, and AA/IGN Fragment.
//
// Standard: STD-ETALON-WESL-SOTA-2026-12-12
// Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.

import etalon::anvil::overrides::{
    ANVIL_HW_PROFILE,
    FIDELITY_TIER,
    ASSURANCE_CLASS,
    ENABLE_SPECTRAL_STOKES_EMF,
    ENABLE_KULISCH_DETERMINISM,
    SANCTUARY_VIS_ONLY_GATE,
    MAX_VOLUMETRIC_STEPS,
    RENDER_LENS_MODE,
    COLOR_OUTPUT_ENCODING,
    EMF_OUTPUT_SINK_MODE
};
import etalon::std::containers::{
    M64ConstitutiveAtom,
    Emf64WaveAtom,
    Qac64AcousticAtom,
    EmfEcologicalFlux16
};
import etalon::std::{
    math,
    color,
    noise,
    emf_core,
    emf_shifts,
    emf_observer
};
import etalon::std::emf_optics::{emf_fresnel_dielectric_stokes4};
import etalon::std::pbr::{
    d_ggx_isotropic,
    v_smith_ggx_correlated,
    f_schlick_vec3,
    d_charlie_sheen
};
import etalon::std::sdf_aa::{
    aa_sdf_coverage,
    aa_sdf_stroke,
    aa_isoline_rings,
    aa_pristine_grid2d
};
import etalon::domain::fauna;

// 144-byte (9 x vec4) 16-byte-aligned triad dispatch uniform block (zero unpadded vec3 traps).
struct FauAppearanceTriadUniforms {
    // [viewport_width_px, viewport_height_px, frame_index, dither_gain]
    resolution_frame_dither: vec4<f32>,
    // [time_s, exposure_ev, oklab_contrast, oklab_chroma]
    time_exposure_grade: vec4<f32>,
    // [sun_dir_x, sun_dir_y, sun_dir_z, solar_irradiance_scale]
    light_dir_irradiance: vec4<f32>,
    // [cam_pos_x, cam_pos_y, cam_pos_z, fov_scale]
    cam_pos_fov: vec4<f32>,
    // [eumelanin_conc, sac_expansion_or_pheo, structural_pitch_nm, birefringence_dn]
    integument_optics: vec4<f32>,
    // [atp_biolum_gate, peak_emission_nm, horn_rough_t, horn_rough_b]
    bio_emission_keratin: vec4<f32>,
    // [syrinx_left_hz, syrinx_right_hz, biosonar_emit_khz, target_radial_vel_ms]
    acoustic_waveguide: vec4<f32>,
    // [geomag_b_x, geomag_b_y, geomag_b_z, deb_reserve_e_j]
    geomag_deb_params: vec4<f32>,
    // [archetype_selector_0_17, umwelt_mode_0_7, tonemap_epistemic_mask, sanctuary_flags]
    dispatch_flags: vec4<u32>,
};

struct FauAppearanceVsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

struct FauAppearanceEval {
    rad4: vec4<f32>,
    stokes_quv_dolp: vec4<f32>,
    umwelt4: vec4<f32>,
    acoustic_bands_pa: vec4<f32>,
    acoustic_vel_imp: vec4<f32>,
    acoustic_sh_foa: vec4<f32>,
    acoustic_doppler_haptic: vec4<f32>,
    eco_flux_wm2: vec4<f32>,
    deb_soma_repro_kelvin_bio: vec4<f32>,
    sanctuary_redacted: u32,
};

@group(0) @binding(0) var<uniform> fau_u: FauAppearanceTriadUniforms;
@group(0) @binding(1) var<storage, read> fau_m64_atoms: array<M64ConstitutiveAtom>;
@group(0) @binding(2) var<storage, read> fau_incident_emf: array<Emf64WaveAtom>;
@group(0) @binding(3) var<storage, read_write> fau_out_emf: array<Emf64WaveAtom>;
@group(0) @binding(4) var<storage, read_write> fau_out_qac: array<Qac64AcousticAtom>;

// +1-padded 64-lane workgroup shared-memory tiles (64 + 1 = 65) eliminating shared bank conflicts.
var<workgroup> wg_fau_rad4: array<vec4<f32>, 65>;
var<workgroup> wg_fau_quv_tag: array<vec4<f32>, 65>;
var<workgroup> wg_fau_qac_bands: array<vec4<f32>, 65>;
var<workgroup> wg_fau_meta: array<u32, 65>;

// Tier-scaled volumetric mesoglea & scattering step cap from ANVIL_HW_PROFILE (H5..H0) and MAX_VOLUMETRIC_STEPS.
fn fau_app_volumetric_steps() -> u32 {
    var profile_steps: u32 = 1u;
    if (ANVIL_HW_PROFILE >= 5u) {
        profile_steps = 24u;
    } else if (ANVIL_HW_PROFILE == 4u) {
        profile_steps = 16u;
    } else if (ANVIL_HW_PROFILE == 3u) {
        profile_steps = 8u;
    } else if (ANVIL_HW_PROFILE == 2u) {
        profile_steps = 4u;
    } else if (ANVIL_HW_PROFILE == 1u) {
        profile_steps = 2u;
    }
    let fidelity_scaled = select(profile_steps, max(profile_steps >> 1u, 1u), FIDELITY_TIER <= 1u);
    let max_cap = max(MAX_VOLUMETRIC_STEPS, 1u);
    return clamp(min(fidelity_scaled, max_cap), 1u, 31u);
}

// Tier-scaled bio-acoustic vocal waveguide partial count from ANVIL_HW_PROFILE (H5..H0).
fn fau_app_acoustic_partials() -> u32 {
    if (ANVIL_HW_PROFILE >= 4u) {
        return 6u;
    }
    if (ANVIL_HW_PROFILE >= 3u) {
        return 3u;
    }
    if (ANVIL_HW_PROFILE >= 1u) {
        return 2u;
    }
    return 1u;
}

// Zero-mean triangular-PDF Interleaved Gradient Noise (IGN) sample in [-1.0, 1.0].
fn fau_app_ign_dither_triangle(pixel_xy: vec2<f32>, frame_idx: u32) -> f32 {
    let phase0 = f32(frame_idx & 63u);
    let phase1 = f32((frame_idx + 17u) & 63u);
    let n0 = ign_noise(pixel_xy, phase0);
    let n1 = ign_noise(pixel_xy + vec2<f32>(17.0, 31.0), phase1);
    return n0 + n1 - 1.0;
}

// Fail-closed Natural-Person Sanctuary predicate combining atom provenance and dispatch flags.
fn fau_app_is_sanctuary_redacted(atom_epistemic_flags: u32) -> bool {
    let natural_person = ((atom_epistemic_flags & 3u) != 0u) || ((fau_u.dispatch_flags.w & 1u) != 0u);
    let local_grant = (fau_u.dispatch_flags.w & 2u) != 0u;
    return natural_person && (SANCTUARY_VIS_ONLY_GATE || (!local_grant));
}

// Branchless artistic display transform selector (0=AgX, 1=ACES Filmic, 2=PBR Neutral).
fn fau_app_tonemap_curve(linear_rgb: vec3<f32>, curve_id: u32, exposure_ev: f32) -> vec3<f32> {
    let exposed = max(linear_rgb, vec3<f32>(0.0)) * exp2(clamp(exposure_ev, -10.0, 10.0));
    let agx = tonemap_agx_punchy(exposed);
    let aces = tonemap_aces_filmic_hill(exposed);
    let pbr_n = tonemap_pbr_neutral_branchless(exposed);
    let c01 = select(agx, aces, curve_id == 1u);
    return select(c01, pbr_n, curve_id == 2u);
}

// Pure stage-agnostic evaluator covering ALL 17 archetypes FAU-18..34 plus Marschner pelage (FAU-15),
// avian barbule diffraction plumage (FAU-16), and chitin cuticle (FAU-17).
fn fau_app_evaluate_core(
    surf_pos: vec3<f32>,
    n_world: vec3<f32>,
    tangent_world: vec3<f32>,
    v_world: vec3<f32>,
    l_world: vec3<f32>,
    lambdas_nm: vec4<f32>,
    atom: M64ConstitutiveAtom,
    inc_wave: Emf64WaveAtom,
    has_atom: bool,
    has_wave: bool,
    archetype_sel: u32,
    facet_cell_d: f32
) -> FauAppearanceEval {
    let n = safe_normalize3(n_world, vec3<f32>(0.0, 0.0, 1.0));
    let t_raw = safe_normalize3(tangent_world - n * dot(tangent_world, n), vec3<f32>(1.0, 0.0, 0.0));
    let b_raw = safe_normalize3(cross(n, t_raw), vec3<f32>(0.0, 1.0, 0.0));
    let v = safe_normalize3(v_world, vec3<f32>(0.0, 0.0, 1.0));
    let l = safe_normalize3(l_world, vec3<f32>(0.42, 0.78, 0.45));
    let h = safe_normalize3(v + l, n);

    let time_s = fau_u.time_exposure_grade.x;
    let irr = max(fau_u.light_dir_irradiance.w, 0.0);

    // Unpack Matter-64 constitutive properties safely across H0..H5.
    let raw_temp_ita = unpack2x16float(atom.temp_kelvin_ita_packed);
    let raw_moist_por = unpack2x16unorm(atom.moisture_porosity_packed);
    let raw_opt_ior = unpack2x16float(atom.optical_ior_packed);
    let raw_fiber = oct_decode_normal(unpack2x16snorm(atom.fiber_axis_oct));

    let body_kelvin = select(
        310.15,
        clamp(raw_temp_ita.x, 260.0, 325.0),
        has_atom && (raw_temp_ita.x > 200.0) && (raw_temp_ita.x < 360.0)
    );
    let moisture01 = select(0.32, clamp(raw_moist_por.x, 0.02, 0.98), has_atom);
    let porosity01 = select(0.24, clamp(raw_moist_por.y, 0.02, 0.98), has_atom);
    let chitin_ior = select(1.56, clamp(raw_opt_ior.x, 1.25, 2.15), has_atom && (raw_opt_ior.x > 1.1));
    let fiber_dir = safe_normalize3(select(t_raw, mix(t_raw, raw_fiber, 0.45), has_atom), t_raw);
    let bitan_dir = safe_normalize3(cross(n, fiber_dir), b_raw);

    let wave_rad4 = select(vec4<f32>(1.08, 1.16, 1.12, 0.96), max(inc_wave.stokes_i, vec4<f32>(0.0)), has_wave) * irr;
    let wave_q = select(0.0, dot(inc_wave.stokes_q, vec4<f32>(0.25)), has_wave);
    let wave_u = select(0.0, dot(inc_wave.stokes_u, vec4<f32>(0.25)), has_wave);
    let wave_v = select(0.0, inc_wave.log_lambda_stokes_v.w, has_wave);

    let cos_v = clamp(dot(n, v), 1.0e-4, 1.0);
    let cos_l = clamp(dot(n, l), 0.0, 1.0);
    let n_dot_h = clamp(dot(n, h), 0.0, 1.0);
    let h_dot_v = clamp(dot(h, v), 0.0, 1.0);
    let t_dot_h = dot(fiber_dir, h);
    let b_dot_h = dot(bitan_dir, h);

    let sin_ti = clamp(dot(fiber_dir, l), -0.995, 0.995);
    let sin_to = clamp(dot(fiber_dir, v), -0.995, 0.995);
    let l_az = safe_normalize3(l - fiber_dir * sin_ti, n);
    let v_az = safe_normalize3(v - fiber_dir * sin_to, n);
    let cos_phi_d = clamp(dot(l_az, v_az), -1.0, 1.0);

    // FAU-34: Kooijman Dynamic Energy Budget (DEB) reserve mobilization regulating physiology & signaling.
    let deb_reserve = max(fau_u.geomag_deb_params.w, 120.0);
    let deb_vol_cm3 = clamp(select(42.0, atom.density_kg_m3 * 0.04, has_atom && (atom.density_kg_m3 > 10.0)), 1.0, 4000.0);
    let deb_flux = fau34_kooijman_deb_reserve_mobilize(deb_reserve, deb_vol_cm3, 0.78, 0.045, 0.012);
    let deb_metabolic_drive01 = clamp(deb_flux.y / max(deb_flux.x + deb_flux.y, 1.0e-3) * 4.2, 0.15, 1.0);

    // Pelage (FAU-15), Avian Barbule Plumage (FAU-16), and Insect Chitin Cuticle (FAU-17) foundation.
    let eumelanin = clamp(fau_u.integument_optics.x, 0.05, 1.85);
    let sac_exp = clamp(fau_u.integument_optics.y * (0.65 + 0.35 * deb_metabolic_drive01), 0.0, 1.0);
    let pitch_nm = clamp(fau_u.integument_optics.z, 220.0, 1200.0);
    let dn_biref = clamp(fau_u.integument_optics.w, 0.015, 0.24);

    let pelage_marschner4 = fau15_marschner_keratin_glint4(lambdas_nm, sin_ti, sin_to, cos_phi_d, eumelanin, 0.045);
    let plumage_grating4 = fau16_avian_barbule_grating_order1(lambdas_nm, sin_ti, sin_to, max(pitch_nm, 380.0));
    let cuticle_airy4 = fau17_chitin_multilayer_airy4(lambdas_nm, cos_v, pitch_nm * 0.42);

    // FAU-18: Squamate & teleost guanine crystal platelet BRDF.
    let platelet_tilt = 0.22 * sin(surf_pos.x * 18.0 + surf_pos.y * 14.0 + time_s * 0.35);
    let f18_guanine4 = fau18_teleost_guanine_platelet_glint4(lambdas_nm, cos_v, platelet_tilt);

    // FAU-19: Cephalopod elastic chromatophore pigment sac + reflectin Bragg iridophore stack.
    let irid_spacing = mix(115.0, 225.0, 0.5 + 0.5 * sin(time_s * 1.15 + surf_pos.x * 4.5));
    let f19_ceph4 = fau19_cephalopod_chromatophore_iridophore4(lambdas_nm, sac_exp, irid_spacing);

    // FAU-20: Amphibian wet aqueous mucous Fresnel + Bouligand helicoidal Bragg Stokes.
    let f20_mucus4 = fau20_amphibian_mucous_coat_fresnel(cos_v, mix(140.0, 420.0, moisture01), lambdas_nm);
    let f20_bouligand_stokes4 = fau20_bouligand_bragg_stokes(lambdas_nm, cos_v, pitch_nm, chitin_ior, dn_biref);

    // FAU-21: Raup logarithmic helicospiral shell geometry + aragonite nacre thin-film interference.
    let shell_theta = atan2(surf_pos.y, surf_pos.x + 1.0e-6) + ETALON_PI;
    let f21_raup_nacre4 = fau21_raup_shell_nacre_spiral(shell_theta, 1.48, 0.35, cos_v, lambdas_nm);

    // FAU-22: Cnidarian mesoglea volumetric Rayleigh translucency (tier-scaled steps across H5..H0).
    let bell_pulse = 0.5 + 0.5 * sin(time_s * 2.1 - length(surf_pos.xy) * 3.0);
    let vol_steps = fau_app_volumetric_steps();
    let step_inv = 1.0 / f32(vol_steps);
    var mesoglea_acc4 = vec4<f32>(0.0);
    for (var s_i: u32 = 0u; s_i < vol_steps; s_i = s_i + 1u) {
        let slab_depth_mm = (0.35 + (f32(s_i) + 0.5) * step_inv * 3.6) * (0.75 + 0.5 * porosity01);
        mesoglea_acc4 += fau22_cnidarian_mesoglea_translucency4(lambdas_nm, slab_depth_mm, bell_pulse) * step_inv;
    }
    let f22_mesoglea4 = mesoglea_acc4;

    // FAU-23: ATP-gated oxyluciferin bioluminescence emission (driven by Kooijman DEB FAU-34).
    let atp_gate = clamp(fau_u.bio_emission_keratin.x * (0.45 + 0.55 * deb_metabolic_drive01), 0.0, 1.0);
    let biolum_peak_nm = clamp(fau_u.bio_emission_keratin.y, 440.0, 620.0);
    let f23_biolum4 = fau23_luciferin_bioluminescence4(lambdas_nm, biolum_peak_nm, atp_gate);

    // FAU-24: Anisotropic keratin horn/claw/beak microfacet GGX + Charlie sheen rim.
    let alpha_t = clamp(fau_u.bio_emission_keratin.z, 0.04, 0.92);
    let alpha_b = clamp(fau_u.bio_emission_keratin.w, 0.04, 0.92);
    let f24_d_aniso = fau24_keratin_horn_aniso_ggx(n_dot_h, t_dot_h, b_dot_h, alpha_t, alpha_b);
    let f24_vis = v_smith_ggx_correlated(cos_v, max(cos_l, 1.0e-4), 0.5 * (alpha_t + alpha_b));
    let f24_charlie = d_charlie_sheen(n_dot_h, 0.36);
    let f24_keratin_spec4 = vec4<f32>(clamp(f24_d_aniso * f24_vis * 0.14 + f24_charlie * 0.08, 0.0, 2.2));

    // FAU-25: Compound arthropod ommatidia pseudopupil + LIF photoreceptor membrane step.
    let facet_n = safe_normalize3(n + vec3<f32>(t_raw.xy * (facet_cell_d - 0.35) * 0.45, 0.0), n);
    let f25_pseudopupil = fau25_ommatidia_pseudopupil_mask(v, facet_n, 0.16);
    let f25_snn = fau25_lif_snn_membrane_step(0.42 + 0.35 * facet_cell_d, dot(wave_rad4, vec4<f32>(0.18)), 0.88, 0.92);

    // FAU-26: Tapetum lucidum retroreflective eyeshine spectral lobe.
    let view_light_cos = clamp(dot(v, l), 0.0, 1.0);
    let f26_tapetum4 = fau26_tapetum_lucidum_eyeshine4(lambdas_nm, view_light_cos, 528.0);

    // FAU-27: Avian syrinx / larynx / stridulation dual-membrane vocal waveguide -> Qac64AcousticAtom.
    let f_left_hz = clamp(fau_u.acoustic_waveguide.x, 80.0, 14000.0);
    let f_right_hz = clamp(fau_u.acoustic_waveguide.y, 80.0, 14000.0);
    let partials = fau_app_acoustic_partials();
    var syrinx_wave: f32 = 0.0;
    var syrinx_band_hi: f32 = 0.0;
    for (var p_i: u32 = 1u; p_i <= partials; p_i = p_i + 1u) {
        let harmonic_k = f32(p_i);
        let gain_k = 1.0 / (harmonic_k * harmonic_k);
        let h_sample = fau27_syrinx_two_tone_harmonic(time_s, f_left_hz * harmonic_k, f_right_hz * harmonic_k, 0.28);
        syrinx_wave += h_sample * gain_k;
        syrinx_band_hi += abs(h_sample) * select(0.25, 0.75, p_i >= 3u) * gain_k;
    }
    let vocal_amp_pa = (0.35 + 0.65 * deb_metabolic_drive01) * 0.85;
    let ac_p0 = syrinx_wave * vocal_amp_pa;
    let ac_p1 = fau27_syrinx_two_tone_harmonic(time_s + 0.0005, f_left_hz * 1.5, f_right_hz * 1.5, 0.22) * vocal_amp_pa * 0.72;
    let ac_p2 = syrinx_band_hi * vocal_amp_pa * 0.58;

    // FAU-30: Biosonar CF-FM chirp delay (ms) & radial Doppler shift (kHz).
    let emit_khz = clamp(fau_u.acoustic_waveguide.z, 18.0, 140.0);
    let radial_vel_ms = clamp(fau_u.acoustic_waveguide.w, -25.0, 25.0);
    let range_m = 1.2 + 2.8 * length(surf_pos.xy);
    let f30_sonar = fau30_umwelt_biosonar_doppler_echo(emit_khz, range_m, radial_vel_ms);
    let sonar_carrier = sin(ETALON_TAU * (emit_khz + f30_sonar.y) * 10.0 * time_s - f30_sonar.x * 0.25);
    let ac_p3 = sonar_carrier * exp(-range_m * 0.18) * 0.65;

    // Construct Ecological Flux Sink 1 packet for FAU-29 & FAU-32 Umwelt coupling.
    let surf_emissivity = mix(0.92, 0.98, moisture01);
    let lwir_wl = vec4<f32>(8600.0, 10000.0, 11400.0, 12800.0);
    let thermal_lwir4 = emf_planck_spectral_radiance4(lwir_wl, body_kelvin, 293.15) * surf_emissivity * 365.0;
    let uv_par_nir_rad4 = vec4<f32>(
        wave_rad4.w * 0.22,
        dot(wave_rad4.xyz, vec3<f32>(0.34)),
        dot(pelage_marschner4, vec4<f32>(0.22)) * irr,
        dot(thermal_lwir4, vec4<f32>(0.25))
    );
    var eco_sink1: EmfEcologicalFlux16;
    eco_sink1.uv_par_nir_lwir_wm2 = vec4<f32>(
        uv_par_nir_rad4.x * 38.0,
        uv_par_nir_rad4.y * 280.0,
        uv_par_nir_rad4.z * 210.0,
        uv_par_nir_rad4.w
    );

    // FAU-28: Tetrachromatic UVS/SWS/MWS/LWS oil-droplet cones.
    let f28_tetra4 = fau28_umwelt_tetrachromat_uv_cone4(
        max(wave_rad4 * mix(plumage_grating4, cuticle_airy4, 0.5), vec4<f32>(0.0)),
        lambdas_nm
    );

    // FAU-29: TRPA1 infrared pit-organ bolometer signal against 312 W/m^2 ambient floor.
    let f29_pit_bol = fau29_umwelt_trpa1_pit_bolometer(eco_sink1, 312.0);

    // FAU-31: Ampullae of Lorenzini seawater electric dipole field (uV/cm).
    let prey_pos_m = vec3<f32>(0.45 * cos(time_s * 0.9), 0.35 * sin(time_s * 1.1), 0.35);
    let f31_lorenzini_uv_cm = fau31_umwelt_ampullae_dipole_uv_cm(
        vec3<f32>(surf_pos.xy * 0.65, 0.0),
        prey_pos_m,
        vec3<f32>(18.0, -9.5, 4.0),
        4.5
    );

    // FAU-32 (L6QuantumPhysics): Avian Cry4 cryptochrome radical-pair quantum singlet yield compass.
    let sensory_mask = max(fau_u.dispatch_flags.z >> 4u, 7u);
    let heading_enu = safe_normalize3(vec3<f32>(surf_pos.x, cos_v, surf_pos.y), vec3<f32>(0.0, 1.0, 0.0));
    let geomag_enu = safe_normalize3(fau_u.geomag_deb_params.xyz, vec3<f32>(0.15, 0.68, -0.72));
    let f32_cry4_umwelt = fau32_sensory_umwelt_response(eco_sink1, heading_enu, geomag_enu, sensory_mask);

    // FAU-33: Turbulent chemosensory advection-diffusion odor plume concentration.
    let f33_plume = fau33_umwelt_chemosensory_plume_conc(
        surf_pos.x + 1.4,
        vec2<f32>(surf_pos.y - 0.22 * sin(time_s * 1.6 + surf_pos.x * 3.0), 0.08),
        1.8,
        0.16
    );

    // Combine physical integument reflectance, structural optics, Fresnel Stokes, and bioluminescence.
    let dielectric_fres = emf_fresnel_dielectric_stokes4(h_dot_v, vec4<f32>(chitin_ior), atan2(b_raw.y, b_raw.x + 1.0e-6));
    let schlick_f0 = f_schlick_vec3(h_dot_v, vec3<f32>(0.04));

    let f21_spiral_mod = 0.88 + 0.12 * sin(f21_raup_nacre4.w * 4.0);
    let f21_nacre4 = vec4<f32>(f21_raup_nacre4.xyz, dot(f21_raup_nacre4.xyz, vec3<f32>(0.333333))) * f21_spiral_mod;
    let composite_integument4 =
          pelage_marschner4 * 0.24
        + plumage_grating4 * 0.22
        + cuticle_airy4 * 0.18
        + f18_guanine4 * 0.20
        + f19_ceph4 * 0.26
        + f20_mucus4 * 0.16
        + f21_nacre4 * 0.18
        + f22_mesoglea4 * 0.16;

    // Archetype-selective emphasis across FAU-18..34 (0..16) or composite manifold (17+).
    var mat_refl4 = composite_integument4;
    mat_refl4 = select(mat_refl4, f18_guanine4 * 0.85 + vec4<f32>(0.08), archetype_sel == 0u);
    mat_refl4 = select(mat_refl4, f19_ceph4, archetype_sel == 1u);
    mat_refl4 = select(mat_refl4, mix(f20_mucus4, vec4<f32>(f20_bouligand_stokes4.x), 0.45), archetype_sel == 2u);
    mat_refl4 = select(mat_refl4, f21_nacre4, archetype_sel == 3u);
    mat_refl4 = select(mat_refl4, f22_mesoglea4, archetype_sel == 4u);
    mat_refl4 = select(mat_refl4, pelage_marschner4 * 0.45 + f23_biolum4 * 0.65, archetype_sel == 5u);
    mat_refl4 = select(mat_refl4, pelage_marschner4 * 0.55 + cuticle_airy4 * 0.35 + f24_keratin_spec4 * 0.25, archetype_sel == 6u);
    mat_refl4 = select(mat_refl4, cuticle_airy4 * f25_pseudopupil + vec4<f32>(f25_snn.y * 0.22), archetype_sel == 7u);
    mat_refl4 = select(mat_refl4, pelage_marschner4 * 0.32 + f26_tapetum4 * 0.88, archetype_sel == 8u);
    mat_refl4 = select(mat_refl4, plumage_grating4 * 0.65 + vec4<f32>(abs(ac_p0) * 0.35), archetype_sel == 9u);
    mat_refl4 = select(mat_refl4, f28_tetra4, archetype_sel == 10u);
    mat_refl4 = select(mat_refl4, vec4<f32>(clamp(0.5 + 0.5 * f29_pit_bol, 0.05, 0.98)), archetype_sel == 11u);
    mat_refl4 = select(mat_refl4, vec4<f32>(clamp(0.35 + 0.35 * sonar_carrier, 0.05, 0.95)), archetype_sel == 12u);
    mat_refl4 = select(mat_refl4, vec4<f32>(clamp(f31_lorenzini_uv_cm * 0.04, 0.04, 0.95)), archetype_sel == 13u);
    mat_refl4 = select(mat_refl4, vec4<f32>(f32_cry4_umwelt.z, f32_cry4_umwelt.w, f32_cry4_umwelt.x, 0.45), archetype_sel == 14u);
    mat_refl4 = select(mat_refl4, vec4<f32>(clamp(f33_plume * 1.4, 0.04, 0.95)), archetype_sel == 15u);
    mat_refl4 = select(mat_refl4, composite_integument4 * (0.45 + 0.55 * deb_metabolic_drive01), archetype_sel == 16u);

    let d_iso = d_ggx_isotropic(n_dot_h, alpha_t * alpha_t);
    let fres_mix4 = select(
        vec4<f32>(schlick_f0.x),
        dielectric_fres.refl4,
        ANVIL_HW_PROFILE >= 1u
    );
    let spec_lobe4 = (fres_mix4 * d_iso * f24_vis + f24_keratin_spec4 * 0.35) * cos_l;
    let diff_lobe4 = (vec4<f32>(1.0) - fres_mix4) * clamp(mat_refl4, vec4<f32>(0.01), vec4<f32>(0.98)) * cos_l * ETALON_INV_PI;
    let retro_eye4 = f26_tapetum4 * f25_pseudopupil * 0.45;
    let biolum_emit4 = f23_biolum4 * (0.35 + 0.95 * atp_gate);

    let rad4 = wave_rad4 * (diff_lobe4 + spec_lobe4 + retro_eye4 * 0.25) + biolum_emit4;

    // Stokes/Mueller polarization fusion (linear Q/U from dielectric Fresnel + circular V from Bouligand Bragg).
    let total_i = max(dot(rad4, vec4<f32>(0.25)), 1.0e-5);
    let spec_i = max(dot(wave_rad4 * spec_lobe4, vec4<f32>(0.25)), 0.0);
    let bouligand_v = f20_bouligand_stokes4.w * 0.45 * total_i;
    let raw_quv = vec3<f32>(
        wave_q * 0.25 + dielectric_fres.stokes_qu_ratio.x * spec_i + f20_bouligand_stokes4.y * 0.25,
        wave_u * 0.25 + dielectric_fres.stokes_qu_ratio.y * spec_i + f20_bouligand_stokes4.z * 0.25,
        wave_v * 0.20 + bouligand_v
    );
    let passive_quv = emf_enforce_stokes_passivity(total_i, raw_quv);
    let stokes_out = select(
        vec3<f32>(passive_quv.xy, 0.0),
        passive_quv,
        ENABLE_SPECTRAL_STOKES_EMF || (ANVIL_HW_PROFILE >= 4u)
    );

    // Fail-closed Natural-Person Sanctuary enforcement.
    let redacted = fau_app_is_sanctuary_redacted(atom.epistemic_flags);
    let anon_rad4 = vec4<f32>(0.045, 0.045, 0.045, 0.045);
    let safe_stokes_quv = select(stokes_out, vec3<f32>(0.0), redacted);
    let dolp_val = select(clamp(length(safe_stokes_quv.xy) / total_i, 0.0, 1.0), 0.0, redacted);

    var res: FauAppearanceEval;
    res.rad4 = select(max(rad4, vec4<f32>(0.0)), anon_rad4, redacted);
    res.stokes_quv_dolp = vec4<f32>(safe_stokes_quv, dolp_val);
    res.umwelt4 = select(
        vec4<f32>(f32_cry4_umwelt.x, f29_pit_bol, f32_cry4_umwelt.z, clamp(f31_lorenzini_uv_cm * 0.05 + f33_plume * 0.5, 0.0, 1.0)),
        vec4<f32>(0.0),
        redacted
    );
    res.acoustic_bands_pa = select(vec4<f32>(ac_p0, ac_p1, ac_p2, ac_p3), vec4<f32>(0.0), redacted);
    let z0_medium = select(413.3, 1.48e6, (archetype_sel == 4u) || (archetype_sel == 12u) || (archetype_sel == 13u));
    let particle_vel = select(vec3<f32>(ac_p0, ac_p1, ac_p2) / max(z0_medium, 1.0), vec3<f32>(0.0), redacted);
    res.acoustic_vel_imp = vec4<f32>(particle_vel, z0_medium);
    // 1st-order Ambisonics [W, Y, Z, X] directional vocal radiation.
    let foa_w = 0.70710678 * ac_p0;
    res.acoustic_sh_foa = select(
        vec4<f32>(foa_w, ac_p0 * n.y, ac_p0 * n.z, ac_p0 * n.x),
        vec4<f32>(0.0),
        redacted
    );
    res.acoustic_doppler_haptic = select(
        vec4<f32>(1.0 + f30_sonar.y / max(emit_khz, 1.0), f_left_hz, abs(ac_p0) * 0.5, fract(time_s * f_right_hz * 0.001) * ETALON_TAU),
        vec4<f32>(1.0, 0.0, 0.0, 0.0),
        redacted
    );
    res.eco_flux_wm2 = select(eco_sink1.uv_par_nir_lwir_wm2, vec4<f32>(0.0), redacted);
    res.deb_soma_repro_kelvin_bio = vec4<f32>(
        select(deb_flux, vec2<f32>(0.0), redacted),
        select(body_kelvin, 293.15, redacted),
        select(dot(biolum_emit4, vec4<f32>(0.25)), 0.0, redacted)
    );
    res.sanctuary_redacted = select(0u, 1u, redacted);
    return res;
}

// Stage 1 (@compute): Evaluates all FAU-18..34 biophysical appearance & bio-acoustic waveguide kernels,
// performs +1-padded (65) workgroup cooperative spatial/acoustic coupling, and writes Emf64WaveAtom + Qac64AcousticAtom.
@compute @workgroup_size(64, 1, 1)
fn cs_fau_appearance_dispatch(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>
) {
    let out_emf_len = arrayLength(&fau_out_emf);
    let out_qac_len = arrayLength(&fau_out_qac);
    let out_len = max(out_emf_len, out_qac_len);
    if (out_len == 0u) {
        return;
    }

    let is_slot_live = gid.x < out_len;
    let safe_idx = min(gid.x, out_len - 1u);

    let atom_count = arrayLength(&fau_m64_atoms);
    let emf_count = arrayLength(&fau_incident_emf);
    let has_atom = atom_count > 0u;
    let has_wave = emf_count > 0u;

    var atom_rec: M64ConstitutiveAtom;
    if (has_atom) {
        atom_rec = fau_m64_atoms[min(safe_idx, atom_count - 1u)];
    }

    var wave_rec: Emf64WaveAtom;
    if (has_wave) {
        wave_rec = fau_incident_emf[min(safe_idx, emf_count - 1u)];
    } else {
        wave_rec.stokes_i = vec4<f32>(1.08, 1.16, 1.12, 0.96);
    }

    let lane_f = f32(safe_idx);
    let surf_angle = lane_f * 0.3926991;
    let surf_pos = vec3<f32>(cos(surf_angle) * 0.65, sin(surf_angle) * 0.65, 0.25);
    let n_fiber = oct_decode_normal(unpack2x16snorm(atom_rec.fiber_axis_oct));
    let n_world = safe_normalize3(select(vec3<f32>(surf_pos.x, surf_pos.y, 0.72), mix(vec3<f32>(0.0, 0.2, 0.98), n_fiber, 0.45), has_atom), vec3<f32>(0.0, 0.0, 1.0));
    let t_world = branchless_camera_right(n_world);
    let v_world = safe_normalize3(fau_u.cam_pos_fov.xyz - surf_pos, vec3<f32>(0.0, 0.18, 0.98));
    let l_world = safe_normalize3(fau_u.light_dir_irradiance.xyz, vec3<f32>(0.42, 0.78, 0.45));

    let req_arch = fau_u.dispatch_flags.x;
    let arch_id = select(req_arch, safe_idx % 17u, req_arch >= 17u);
    let lambdas_nm = emf_stratified_hero_wavelengths4(
        fau_u.dispatch_flags.y,
        vec2<f32>(lane_f, f32(lid.x)),
        fau_u.time_exposure_grade.x * 60.0,
        select(0.0, 0.5, ANVIL_HW_PROFILE >= 3u)
    );

    let eval_rec = fau_app_evaluate_core(
        surf_pos,
        n_world,
        t_world,
        v_world,
        l_world,
        lambdas_nm,
        atom_rec,
        wave_rec,
        has_atom,
        has_wave,
        arch_id,
        fract(lane_f * 0.6180339)
    );

    // +1-padded 64-lane workgroup shared-memory tile (index 64u initialized as conflict-free sentinel).
    let lane_tag = (eval_rec.sanctuary_redacted << 8u) | (arch_id & 31u);
    wg_fau_rad4[lid.x] = eval_rec.rad4;
    wg_fau_quv_tag[lid.x] = vec4<f32>(eval_rec.stokes_quv_dolp.xyz, eval_rec.deb_soma_repro_kelvin_bio.w);
    wg_fau_qac_bands[lid.x] = eval_rec.acoustic_bands_pa;
    wg_fau_meta[lid.x] = lane_tag;
    if (lid.x == 0u) {
        wg_fau_rad4[64u] = eval_rec.rad4;
        wg_fau_quv_tag[64u] = wg_fau_quv_tag[0u];
        wg_fau_qac_bands[64u] = eval_rec.acoustic_bands_pa;
        wg_fau_meta[64u] = lane_tag;
    }
    workgroupBarrier();

    var final_rad4 = eval_rec.rad4;
    var final_quv = eval_rec.stokes_quv_dolp.xyz;
    var final_qac_bands = eval_rec.acoustic_bands_pa;

    if ((ANVIL_HW_PROFILE >= 3u) && (eval_rec.sanctuary_redacted == 0u)) {
        let prev_i = select(0u, lid.x - 1u, lid.x > 0u);
        let next_i = min(lid.x + 1u, 63u);
        let prev_ok = (wg_fau_meta[prev_i] >> 8u) == 0u;
        let next_ok = (wg_fau_meta[next_i] >> 8u) == 0u;
        let w_prev = select(0.0, 0.14, prev_ok);
        let w_next = select(0.0, 0.14, next_ok);
        let w_self = 1.0 - w_prev - w_next;

        if (ENABLE_KULISCH_DETERMINISM || (ANVIL_HW_PROFILE >= 5u)) {
            // Two-sum compensated accumulation across cooperative neighbors for deterministic H5/A4 seals.
            let t0 = eval_rec.rad4 * w_self;
            let a1 = wg_fau_rad4[prev_i] * w_prev;
            let s1 = t0 + a1;
            let c1 = select((a1 - s1) + t0, (t0 - s1) + a1, abs(t0) >= abs(a1));
            let a2 = wg_fau_rad4[next_i] * w_next;
            let s2 = s1 + a2;
            let c2 = select((a2 - s2) + s1, (s1 - s2) + a2, abs(s1) >= abs(a2));
            final_rad4 = max(s2 + (c1 + c2), vec4<f32>(0.0));
        } else {
            final_rad4 = eval_rec.rad4 * w_self + wg_fau_rad4[prev_i] * w_prev + wg_fau_rad4[next_i] * w_next;
        }

        let coupled_quv = eval_rec.stokes_quv_dolp.xyz * w_self
            + wg_fau_quv_tag[prev_i].xyz * w_prev
            + wg_fau_quv_tag[next_i].xyz * w_next;
        let mean_i = max(dot(final_rad4, vec4<f32>(0.25)), 1.0e-5);
        final_quv = emf_enforce_stokes_passivity(mean_i, coupled_quv);
        final_qac_bands = eval_rec.acoustic_bands_pa * w_self
            + wg_fau_qac_bands[prev_i] * w_prev
            + wg_fau_qac_bands[next_i] * w_next;
    }

    if (is_slot_live && (gid.x < out_emf_len)) {
        let sink_flux = emf_collapse_ecological_band_flux16(final_rad4, lambdas_nm, 1.0);
        let sink_metric = select(
            eval_rec.umwelt4.z,
            dot(sink_flux.uv_par_nir_lwir_wm2, vec4<f32>(0.25)) * 1.0e-3,
            EMF_OUTPUT_SINK_MODE == 1u
        );
        var out_emf_rec: Emf64WaveAtom;
        out_emf_rec.stokes_i = final_rad4;
        out_emf_rec.stokes_q = vec4<f32>(final_quv.x);
        out_emf_rec.stokes_u = vec4<f32>(final_quv.y);
        out_emf_rec.log_lambda_stokes_v = vec4<f32>(
            log(max(lambdas_nm.x, 1.0)),
            0.145,
            sink_metric + f32(ASSURANCE_CLASS) * 1.0e-4,
            final_quv.z
        );
        fau_out_emf[gid.x] = out_emf_rec;
    }

    if (is_slot_live && (gid.x < out_qac_len)) {
        var out_qac_rec: Qac64AcousticAtom;
        out_qac_rec.pressure_bands_pa = final_qac_bands;
        out_qac_rec.particle_vel_imp = eval_rec.acoustic_vel_imp;
        out_qac_rec.sh_hoa_order1 = eval_rec.acoustic_sh_foa;
        out_qac_rec.doppler_haptic = eval_rec.acoustic_doppler_haptic;
        fau_out_qac[gid.x] = out_qac_rec;
    }
}

// Stage 2 (@vertex): Zero-VBO 3-vertex fullscreen triangle.
@vertex
fn vs_fau_appearance_fullscreen(@builtin(vertex_index) vid: u32) -> FauAppearanceVsOut {
    var vs_out: FauAppearanceVsOut;
    vs_out.pos = vec4<f32>(fullscreen_triangle_ndc(vid), 0.0, 1.0);
    vs_out.uv = fullscreen_triangle_uv(vid);
    return vs_out;
}

// Stage 3 (@fragment): Analytical fwidth AA + all 17 FAU-18..34 / Umwelt projections + Oklab + AgX/ACES/PBR-Neutral + IGN dither.
@fragment
fn fs_fau_appearance_present(vs_in: FauAppearanceVsOut) -> @location(0) vec4<f32> {
    let res = max(fau_u.resolution_frame_dither.xy, vec2<f32>(1.0));
    let aspect = res.x / res.y;
    let p_screen = vec2<f32>((vs_in.uv.x * 2.0 - 1.0) * aspect, 1.0 - vs_in.uv.y * 2.0);
    let time_s = fau_u.time_exposure_grade.x;

    // Unconditional fwidth / dpdx / dpdy analytical AA computed before any branching.
    let sd_specimen = length(p_screen) - 0.78;
    let specimen_cov = aa_sdf_coverage(sd_specimen);
    let specimen_rim = aa_sdf_stroke(sd_specimen, 0.004);
    let bg_grid_aa = aa_pristine_grid2d(p_screen * 4.0, vec2<f32>(0.015, 0.015));

    let ommatidia_cells = worley2d_f1f2(p_screen * 18.0, 0.86);
    let cell_dx = dpdx(ommatidia_cells.x);
    let cell_dy = dpdy(ommatidia_cells.x);
    let cell_fw = max(fwidth(ommatidia_cells.x), 1.0e-5);
    let ommatidia_edge_aa = 1.0 - smoothstep(0.08 - cell_fw, 0.08 + cell_fw, ommatidia_cells.y - ommatidia_cells.x);

    let spiral_r = length(p_screen);
    let spiral_a = atan2(p_screen.y, p_screen.x + 1.0e-6);
    let raup_phase = log(max(spiral_r, 0.035)) * 4.0 - spiral_a * (1.0 / ETALON_TAU) * 6.0;
    let raup_rings_aa = aa_isoline_rings(raup_phase, 1.0, 1.25);

    let acoustic_rings_aa = aa_isoline_rings(spiral_r * 8.0 - time_s * 1.4, 1.0, 1.35);
    let compass_rings_aa = aa_isoline_rings((p_screen.x * 0.7071 + p_screen.y * 0.7071) * 5.0, 1.0, 1.2);
    let sanctuary_hatch_aa = aa_isoline_rings((vs_in.uv.x + vs_in.uv.y) * 44.0, 1.0, 1.3);

    // Construct curved biophysical specimen surface frame with barbule / keratin ridge micro-normal.
    let z_sph = sqrt(max(0.6084 - dot(p_screen, p_screen), 0.002));
    let n_sph = safe_normalize3(vec3<f32>(p_screen.x, p_screen.y, z_sph), vec3<f32>(0.0, 0.0, 1.0));
    let micro_barb = fbm2d(p_screen * 14.0 + vec2<f32>(time_s * 0.05, 0.0), 3u);
    let bump_vec = vec3<f32>(-cell_dx, -cell_dy, 0.0) * 1.2 + vec3<f32>(micro_barb * 0.08, -micro_barb * 0.06, 0.0);
    let n_world = safe_normalize3(n_sph + bump_vec * specimen_cov, n_sph);
    let t_world = safe_normalize3(vec3<f32>(-n_world.y, n_world.x, 0.15 * micro_barb), vec3<f32>(1.0, 0.0, 0.0));

    let cam_pos = select(
        fau_u.cam_pos_fov.xyz,
        vec3<f32>(0.0, 0.0, 2.2),
        dot(fau_u.cam_pos_fov.xyz, fau_u.cam_pos_fov.xyz) < 1.0e-5
    );
    let surf_pos = vec3<f32>(p_screen, z_sph * 0.6);
    let v_world = safe_normalize3(cam_pos - surf_pos, vec3<f32>(0.0, 0.0, 1.0));
    let l_world = safe_normalize3(fau_u.light_dir_irradiance.xyz, vec3<f32>(0.42, 0.78, 0.45));

    let atom_count = arrayLength(&fau_m64_atoms);
    let emf_count = arrayLength(&fau_incident_emf);
    let has_atom = atom_count > 0u;
    let has_wave = emf_count > 0u;
    let tile_sel = u32(clamp(floor(vs_in.uv.x * 17.0), 0.0, 16.0));

    var atom_rec: M64ConstitutiveAtom;
    if (has_atom) {
        atom_rec = fau_m64_atoms[min(tile_sel, atom_count - 1u)];
    }

    var wave_rec: Emf64WaveAtom;
    if (has_wave) {
        wave_rec = fau_incident_emf[min(tile_sel, emf_count - 1u)];
    } else {
        wave_rec.stokes_i = vec4<f32>(1.08, 1.16, 1.12, 0.96);
    }

    let req_arch = fau_u.dispatch_flags.x;
    let arch_id = select(req_arch, tile_sel, req_arch >= 17u);
    let umwelt_mode = select(fau_u.dispatch_flags.y, RENDER_LENS_MODE, RENDER_LENS_MODE != 0u);
    let frame_idx = u32(max(round(fau_u.resolution_frame_dither.z), 0.0));
    let lambdas_nm = emf_stratified_hero_wavelengths4(
        umwelt_mode,
        vs_in.pos.xy,
        f32(frame_idx & 63u),
        select(0.0, 0.35, ANVIL_HW_PROFILE >= 3u)
    );

    let eval_res = fau_app_evaluate_core(
        surf_pos,
        n_world,
        t_world,
        v_world,
        l_world,
        lambdas_nm,
        atom_rec,
        wave_rec,
        has_atom,
        has_wave,
        arch_id,
        ommatidia_cells.x
    );

    var wave_sample: EmfWaveSample;
    wave_sample.radiance4 = eval_res.rad4;
    wave_sample.stokes_quv = eval_res.stokes_quv_dolp.xyz;
    wave_sample.kelvin_hint = eval_res.deb_soma_repro_kelvin_bio.z;
    wave_sample.band_mask = EMF_BAND_ALL_BIOPHYSICAL;
    wave_sample.source_class = EMF_SRC_CONSTITUTIVE_BIOPHYSICAL;

    let photopic_rgb = emf_collapse_tristimulus_rgba16f(eval_res.rad4, lambdas_nm, vec4<f32>(1.0)).xyz;
    var specimen_rgb = photopic_rgb;

    if (umwelt_mode == 1u) {
        // FAU-28: Tetrachromatic UVS/SWS/MWS/LWS + Stokes polarization Umwelt
        specimen_rgb = emf_project_standpoint_linear_srgb(
            wave_sample,
            lambdas_nm,
            EMF_STANDPOINT_POLLINATOR_UV_BG,
            sanctuary_hatch_aa
        );
    } else if (umwelt_mode == 2u) {
        // FAU-29: TRPA1 Pit-Organ LWIR Thermal Bolometer Ironbow
        let lwir_t = clamp((eval_res.eco_flux_wm2.w - 280.0) / 140.0 + 0.35 * eval_res.umwelt4.y, 0.0, 1.0);
        specimen_rgb = emf_thermal_ironbow_linear(lwir_t);
    } else if (umwelt_mode == 3u) {
        // FAU-30 / FAU-27: Biosonar Echo Range-Doppler & Syrinx Harmonic Standing Wave
        let doppler_col = oklab_mix_linear(
            vec3<f32>(0.08, 0.42, 0.92),
            vec3<f32>(0.96, 0.38, 0.14),
            clamp(0.5 + (eval_res.acoustic_doppler_haptic.x - 1.0) * 6.0, 0.0, 1.0)
        );
        specimen_rgb = mix(photopic_rgb * 0.35, doppler_col, 0.45 + 0.55 * acoustic_rings_aa);
    } else if (umwelt_mode == 4u) {
        // FAU-31: Ampullae of Lorenzini Bioelectric Dipole Field Equipotentials
        let e_norm = clamp(eval_res.umwelt4.w, 0.0, 1.0);
        let e_col = oklab_mix_linear(vec3<f32>(0.02, 0.16, 0.28), vec3<f32>(0.16, 0.94, 0.82), e_norm);
        specimen_rgb = e_col * (0.45 + 0.55 * raup_rings_aa);
    } else if (umwelt_mode == 5u) {
        // FAU-32 (L6QuantumPhysics): Avian Cry4 Cryptochrome Radical-Pair Singlet Yield Compass
        let singlet_t = clamp((eval_res.umwelt4.z - 0.18) * 1.8, 0.0, 1.0);
        let cry4_col = oklab_mix_linear(vec3<f32>(0.08, 0.18, 0.46), vec3<f32>(0.32, 0.96, 0.68), singlet_t);
        specimen_rgb = mix(photopic_rgb * 0.55, cry4_col, 0.35 + 0.50 * compass_rings_aa);
    } else if (umwelt_mode == 6u) {
        // FAU-33: Chemosensory Advection-Diffusion Whiff Plume Concentration
        let plume_col = oklab_mix_linear(vec3<f32>(0.03, 0.04, 0.08), vec3<f32>(0.88, 0.68, 0.16), clamp(eval_res.umwelt4.w, 0.0, 1.0));
        specimen_rgb = mix(photopic_rgb * 0.35, plume_col, 0.72);
    } else if (umwelt_mode == 7u) {
        // FAU-34 + Schema-134 / Stokes Audit Lens
        let stokes_vis = emf_project_standpoint_linear_srgb(
            wave_sample,
            lambdas_nm,
            EMF_STANDPOINT_STOKES_POLARIMETRIC,
            sanctuary_hatch_aa
        );
        let deb_ratio = clamp(
            eval_res.deb_soma_repro_kelvin_bio.y / max(eval_res.deb_soma_repro_kelvin_bio.x + eval_res.deb_soma_repro_kelvin_bio.y, 1.0e-4) * 3.0,
            0.0,
            1.0
        );
        specimen_rgb = mix(stokes_vis, vec3<f32>(0.18, 0.85, 0.48) * deb_ratio, 0.35);
    }

    // Blend AA analytical ommatidial facet edges & Raup spiral contour accents.
    let detail_accent = mix(specimen_rgb, specimen_rgb * 1.18 + vec3<f32>(0.04, 0.07, 0.09), ommatidia_edge_aa * 0.28 + raup_rings_aa * 0.12);
    let safe_specimen = select(detail_accent, vec3<f32>(0.045, 0.045, 0.045), eval_res.sanctuary_redacted != 0u);

    let bg_rgb = mix(vec3<f32>(0.012, 0.016, 0.024), vec3<f32>(0.028, 0.042, 0.058), bg_grid_aa * 0.45);
    let composited = mix(bg_rgb, safe_specimen, specimen_cov) + vec3<f32>(0.10, 0.22, 0.30) * specimen_rim * 0.35;

    // Oklab perceptual grading -> AgX/ACES/PBR-Neutral tonemap -> Anvil sRGB encoding -> IGN triangular dithering.
    let graded = grade_oklab_perceptual(
        composited,
        fau_u.time_exposure_grade.y,
        fau_u.time_exposure_grade.z,
        fau_u.time_exposure_grade.w
    );
    let curve_id = fau_u.dispatch_flags.z & 3u;
    let mapped = fau_app_tonemap_curve(graded, curve_id, 0.0);
    let encode_srgb = (COLOR_OUTPUT_ENCODING == 0u) || (COLOR_OUTPUT_ENCODING == 2u);
    let encoded = select(mapped, linear_to_srgb_exact(mapped), encode_srgb);

    let dither_tri = fau_app_ign_dither_triangle(vs_in.pos.xy, frame_idx);
    let dither_amp = fau_u.resolution_frame_dither.w / 255.0;
    let dither_rgb = vec3<f32>(dither_tri, -dither_tri * 0.85, dither_tri * 0.92) * dither_amp;
    return vec4<f32>(clamp(encoded + dither_rgb, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
