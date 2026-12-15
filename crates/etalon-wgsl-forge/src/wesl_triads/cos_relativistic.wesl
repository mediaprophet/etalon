// Etalon WESL SOTA Three-Stage GPU Kernel Triad (`etalon::triads::cos_relativistic`)
// WP-R5-02: 100% of COS-13..24 (Emission/Reflection Nebulae, Synchrotron Stokes, Pulsar Relativistic Jets,
// Adaptive RK4 Kerr-Newman Black Hole + Novikov-Thorne Accretion + Beloborodov H0 Fallback,
// Morris-Thorne Wormhole Portal, GW Quadrupole Strain, SR Lorentz Aberration & Log-Spectral Liouville Doppler,
// Minkowski Lightcone Horizon, Galactic Spiral Density Wave, Zel'dovich Cosmic Web Morse Filaments,
// CMB HEALPix Sachs-Wolfe Stokes & Spacecraft ECLSS Radiative Thermal Equilibrium)
// across Compute (@workgroup_size(64, 1, 1)), Fullscreen Triangle Vertex, and Analytical AA/IGN Fragment.
//
// Standard: STD-ETALON-WESL-SOTA-2026-12-12
// Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.

import etalon::anvil::overrides::{
    ANVIL_HW_PROFILE,
    FIDELITY_TIER,
    ASSURANCE_CLASS,
    USE_DP4A,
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
    Emf64WaveAtom
};
import etalon::std::{
    math,
    color,
    noise,
    sdf_aa,
    emf_core,
    emf_shifts,
    emf_observer
};
import etalon::domain::cosmos;

// 176-byte (11 x vec4) 16-byte-aligned uniform block (zero unpadded vec3 traps).
struct CosRelativisticTriadUniforms {
    // [viewport_width_px, viewport_height_px, frame_index, dither_gain]
    resolution_frame_dither: vec4<f32>,
    // [time_s, exposure_ev, oklab_contrast, oklab_chroma]
    time_exposure_grade: vec4<f32>,
    // [obs_pos_x_rg, obs_pos_y_rg, obs_pos_z_rg, fov_scale]
    obs_pos_fov: vec4<f32>,
    // [obs_beta_x, obs_beta_y, obs_beta_z, cam_aim_yaw_rad]
    obs_beta_aim: vec4<f32>,
    // [kerr_mass_rg, kerr_spin_a, kerr_charge_q, kerr_disk_temp_k]
    kerr_newman_params: vec4<f32>,
    // [disk_inner_rg, disk_outer_rg, wormhole_throat_b0, gw_chirp_strain]
    metric_portal_gw: vec4<f32>,
    // [nebula_ha_em, nebula_oiii_em, nebula_dust_tau, synchrotron_index_p]
    nebula_sync_params: vec4<f32>,
    // [pulsar_beta_jet, pulsar_period_s, pulsar_cone_width, galaxy_arm_m]
    pulsar_galaxy_params: vec4<f32>,
    // [galaxy_pitch_tan, galaxy_scale_kpc, zeldovich_growth_d, cmb_dipole_beta]
    cosmology_web_cmb: vec4<f32>,
    // [spacecraft_solar_wm2, sc_alpha_solar, sc_eps_ir, sc_internal_w_m2]
    spacecraft_eclss_thermal: vec4<f32>,
    // [archetype_selector_0_12, lens_mode_0_7, tonemap_epistemic_mask, dispatch_flags]
    dispatch_flags: vec4<u32>,
};

struct CosRelativisticVsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

// Pure vec4/scalar value containers (zero vec3 alignment hazards).
struct CosKerrDiskSample {
    emit4: vec4<f32>,
    stokes_quv_alpha: vec4<f32>,
    temp_obs_k: f32,
};

struct CosKerrTraceResult {
    radiance4: vec4<f32>,
    stokes_quv_trans: vec4<f32>,
    metric_telemetry4: vec4<f32>,
};

struct CosRelativisticEval {
    rad4: vec4<f32>,
    stokes_quv_dolp: vec4<f32>,
    rel_metric4: vec4<f32>,
    cosmos_diag4: vec4<f32>,
    thermal_cmb4: vec4<f32>,
    sanctuary_redacted: u32,
};

@group(0) @binding(0) var<uniform> cos_u: CosRelativisticTriadUniforms;
@group(0) @binding(1) var<storage, read> cos_m64_atoms: array<M64ConstitutiveAtom>;
@group(0) @binding(2) var<storage, read> cos_incident_emf: array<Emf64WaveAtom>;
@group(0) @binding(3) var<storage, read_write> cos_out_emf: array<Emf64WaveAtom>;

// +1-padded 64-lane workgroup shared-memory tiles (64 + 1 = 65) eliminating shared bank conflicts.
const COS_REL_WG_TILE_LEN: u32 = 65u;
var<workgroup> wg_cos_rad4: array<vec4<f32>, 65>;
var<workgroup> wg_cos_stokes4: array<vec4<f32>, 65>;
var<workgroup> wg_cos_metric4: array<vec4<f32>, 65>;
var<workgroup> wg_cos_meta: array<u32, 65>;

// Explicit ANVIL_HW_PROFILE (H5..H0) Kerr-Newman RK4 step scaling (H0 uses Beloborodov analytical bending).
fn cos_rel_kerr_steps() -> u32 {
    if (ANVIL_HW_PROFILE == 0u) {
        return 0u;
    }
    var base_steps: u32 = 32u;
    if (ANVIL_HW_PROFILE >= 5u) {
        base_steps = 256u;
    } else if (ANVIL_HW_PROFILE == 4u) {
        base_steps = 160u;
    } else if (ANVIL_HW_PROFILE == 3u) {
        base_steps = 96u;
    } else if (ANVIL_HW_PROFILE == 2u) {
        base_steps = 48u;
    }
    let fidelity_adj = select(base_steps, max(base_steps >> 1u, 16u), FIDELITY_TIER <= 1u);
    let max_cap = max(MAX_VOLUMETRIC_STEPS * 2u, 32u);
    return clamp(min(fidelity_adj, max_cap), 16u, 256u);
}

// Explicit ANVIL_HW_PROFILE (H5..H0) volumetric nebula & cosmic-web march budget.
fn cos_rel_volumetric_steps() -> u32 {
    var base_steps: u32 = 4u;
    if (ANVIL_HW_PROFILE >= 5u) {
        base_steps = 32u;
    } else if (ANVIL_HW_PROFILE == 4u) {
        base_steps = 24u;
    } else if (ANVIL_HW_PROFILE == 3u) {
        base_steps = 16u;
    } else if (ANVIL_HW_PROFILE == 2u) {
        base_steps = 10u;
    } else if (ANVIL_HW_PROFILE == 1u) {
        base_steps = 6u;
    }
    let fidelity_adj = select(base_steps, max(base_steps >> 1u, 2u), FIDELITY_TIER <= 1u);
    return clamp(min(fidelity_adj, max(MAX_VOLUMETRIC_STEPS, 2u)), 2u, 48u);
}

// Explicit ANVIL_HW_PROFILE (H5..H0) procedural nebula/turbulence fBm octave budget.
fn cos_rel_noise_octaves() -> u32 {
    if (ANVIL_HW_PROFILE >= 5u) {
        return 5u;
    }
    if (ANVIL_HW_PROFILE == 4u) {
        return 4u;
    }
    if (ANVIL_HW_PROFILE == 3u) {
        return 3u;
    }
    return 2u;
}

// Zero-mean triangular-PDF Interleaved Gradient Noise (IGN) sample in [-1.0, 1.0].
fn cos_rel_ign_dither_triangle(pixel_xy: vec2<f32>, frame_idx: u32) -> f32 {
    let phase0 = f32(frame_idx & 63u);
    let phase1 = f32((frame_idx + 17u) & 63u);
    let n0 = ign_noise(pixel_xy, phase0);
    let n1 = ign_noise(pixel_xy + vec2<f32>(17.0, 31.0), phase1);
    return n0 + n1 - 1.0;
}

// Branchless artistic display transform selector (0=AgX, 1=ACES Filmic, 2=PBR Neutral).
fn cos_rel_tonemap_curve(linear_rgb: vec3<f32>, curve_id: u32, exposure_ev: f32) -> vec3<f32> {
    let exposed = max(linear_rgb, vec3<f32>(0.0)) * exp2(clamp(exposure_ev, -10.0, 10.0));
    let agx = tonemap_agx_punchy(exposed);
    let aces = tonemap_aces_filmic_hill(exposed);
    let pbr_n = tonemap_pbr_neutral_branchless(exposed);
    let c01 = select(agx, aces, curve_id == 1u);
    return select(c01, pbr_n, curve_id == 2u);
}

// COS-19: Special-Relativistic 3D Lorentz Ray Aberration & Doppler Factor D_sr = 1 / [gamma * (1 - beta . n_obs)].
fn cos_rel_lorentz_aberration(ray_dir_obs: vec3<f32>, beta_raw: vec3<f32>) -> vec4<f32> {
    let n_obs = safe_normalize3(ray_dir_obs, vec3<f32>(0.0, 0.0, -1.0));
    let beta2_raw = dot(beta_raw, beta_raw);
    let beta_clamped = select(
        beta_raw,
        beta_raw * (0.995 * inverseSqrt(max(beta2_raw, 1.0e-12))),
        beta2_raw > 0.990025
    );
    let beta2 = dot(beta_clamped, beta_clamped);
    let beta_mag = sqrt(max(beta2, 0.0));
    let beta_axis = safe_normalize3(beta_clamped, vec3<f32>(0.0, 0.0, 1.0));
    let cos_theta_obs = clamp(dot(n_obs, beta_axis), -0.9999, 0.9999);
    let sr_scalar = cos19_sr_aberration_doppler(cos_theta_obs, beta_mag);

    let gamma = inverseSqrt(max(1.0 - beta2, 1.0e-4));
    let b_dot_n = dot(beta_clamped, n_obs);
    let d_sr = max(sr_scalar.y, 1.0 / max(gamma * (1.0 - b_dot_n), 1.0e-4));
    let gamma_coeff = select(0.5, (gamma - 1.0) / max(beta2, 1.0e-8), beta2 > 1.0e-7);
    let coeff = gamma_coeff * b_dot_n - gamma;
    let ray_bary = safe_normalize3((n_obs + beta_clamped * coeff) * d_sr, n_obs);
    return vec4<f32>(ray_bary, d_sr);
}

// COS-19: Log-Spectral EMF-4 Doppler Shift conserving Liouville invariant I_nu / nu^3 = const (D^3 boost).
// Strictly avoids pow() by forming exact D^3 = d * d * d and log-wavelength shift.
fn cos_rel_log_spectral_doppler_emf4(
    lambdas_obs_nm: vec4<f32>,
    temp_emit_k: f32,
    d_tot: f32,
    ref_temp_k: f32
) -> vec4<f32> {
    let d_safe = clamp(d_tot, 0.05, 16.0);
    let wl_obs_um = max(lambdas_obs_nm * 1.0e-3, vec4<f32>(0.08));
    let wl_emit_um = exp(log(wl_obs_um) + vec4<f32>(log(d_safe)));

    let hc_k_um = 14387.77;
    let x_emit = clamp(vec4<f32>(hc_k_um) / (wl_emit_um * max(temp_emit_k, 50.0)), vec4<f32>(0.08), vec4<f32>(58.0));
    let x_ref = clamp(vec4<f32>(hc_k_um) / (wl_obs_um * max(ref_temp_k, 50.0)), vec4<f32>(0.08), vec4<f32>(58.0));

    let num = exp(x_ref) - vec4<f32>(1.0);
    let den = max(exp(x_emit) - vec4<f32>(1.0), vec4<f32>(1.0e-5));
    let ratio_wl = wl_emit_um / wl_obs_um;
    let ratio_wl3 = ratio_wl * ratio_wl * ratio_wl;
    let i_nu_emit = (num / den) / max(ratio_wl3, vec4<f32>(1.0e-6));

    let d3 = d_safe * d_safe * d_safe;
    let active_mask = step(x_emit, vec4<f32>(56.0));
    return max(i_nu_emit * d3 * active_mask, vec4<f32>(0.0));
}

// Background lensed blackbody starfield & interstellar scattering haze.
fn cos_rel_background_cosmos_emf4(dir: vec3<f32>, lambdas_nm: vec4<f32>, portal_tint: f32) -> vec4<f32> {
    let sph = vec2<f32>(atan2(dir.z, dir.x + 1.0e-6), asin(clamp(dir.y, -0.999, 0.999)));
    let grid = sph * 44.0 + vec2<f32>(portal_tint * 11.3, portal_tint * 5.7);
    let cell = floor(grid);
    let f = fract(grid) - vec2<f32>(0.5);
    let h = hash22_unit(cell);
    let offset = (h - vec2<f32>(0.5)) * 0.65;
    let d = length(f - offset);
    let star_lum = exp(-d * d * 210.0) * smoothstep(0.74, 0.99, h.x);
    let star_temp = mix(mix(3800.0, 11800.0, h.y), mix(2800.0, 6200.0, h.y), clamp(portal_tint, 0.0, 1.0));
    let star_rad4 = emf_planck_spectral_radiance4(lambdas_nm, star_temp, 5800.0) * star_lum * 2.1;

    let dust_n = fbm2d(sph * 2.5 + vec2<f32>(portal_tint * 3.1, 0.0), 3u);
    let blue_scatter4 = emf_atmosphere_rayleigh_beta4(lambdas_nm) * 0.028 * smoothstep(-0.2, 0.55, dust_n);
    let warm_dust4 = emf_planck_spectral_radiance4(lambdas_nm, 2900.0, 5800.0) * 0.044 * smoothstep(0.15, 0.72, -dust_n);
    return mix(blue_scatter4, warm_dust4 * 1.6, clamp(portal_tint, 0.0, 1.0)) + warm_dust4 * 0.5 + star_rad4;
}

// COS-13: Volumetric Emission/Reflection Nebula (Balmer H-alpha 656.3nm + [O III] 500.7nm + Angstrom dust).
fn cos_rel_eval_nebula(
    ray_dir: vec3<f32>,
    lambdas_nm: vec4<f32>,
    time_s: f32,
    vol_steps: u32,
    octs: u32,
    ha_gain: f32,
    oiii_gain: f32,
    dust_tau_scale: f32
) -> vec4<f32> {
    let inv_steps = 1.0 / f32(max(vol_steps, 1u));
    var neb_acc4 = vec4<f32>(0.0);
    var trans: f32 = 1.0;

    let rayleigh4 = emf_atmosphere_rayleigh_beta4(lambdas_nm);
    let mie4 = emf_atmosphere_mie_beta4(lambdas_nm, 1.15);

    for (var i: u32 = 0u; i < vol_steps; i = i + 1u) {
        let u = (f32(i) + 0.5) * inv_steps;
        let depth = 1.6 + u * 4.2;
        let p_n = ray_dir * depth + vec3<f32>(time_s * 0.025, -0.15 * u, time_s * 0.015);
        let macro_f = fbm3d(p_n * 1.15, octs);
        let pillar_f = fbm3d(p_n * 2.85 + vec3<f32>(macro_f * 0.75), max(octs - 1u, 1u));
        let shell_r = abs(length(p_n.xy) - 0.88);
        let ionization = max(0.35 + macro_f * 0.75 - shell_r * 0.45, 0.0);
        let core_oiii = max(0.45 + pillar_f * 0.70 - length(p_n.xy) * 0.52, 0.0);
        let dust_col = max(0.42 - macro_f * 0.85, 0.0) * dust_tau_scale * inv_steps * 2.4;

        let step_emit4 = cos13_nebula_balmer_oiii_emission4(
            lambdas_nm,
            ionization * ha_gain * 1.6,
            core_oiii * oiii_gain * 1.8,
            dust_col
        );
        let refl_lum = max(pillar_f * 0.5 + 0.3, 0.0) * exp(-length(p_n.xy) * 1.1);
        let refl4 = (rayleigh4 * 0.42 + mie4 * 0.25) * refl_lum;
        neb_acc4 += trans * (step_emit4 + refl4) * inv_steps * 2.6;
        trans *= exp(-dust_col * 1.35);
    }
    return neb_acc4;
}

// COS-14: Supernova Remnant Synchrotron Power-Law Shock & Passive Stokes [I, Q, U, V].
fn cos_rel_eval_synchrotron(
    surf_xy: vec2<f32>,
    lambdas_nm: vec4<f32>,
    time_s: f32,
    spectral_p: f32,
    octs: u32
) -> array<vec4<f32>, 2> {
    let r = length(surf_xy);
    let ang = atan2(surf_xy.y, surf_xy.x + 1.0e-6);
    let shock_warp = fbm2d(vec2<f32>(cos(ang) * 2.8, sin(ang) * 2.8) + vec2<f32>(time_s * 0.08), octs);
    let r_shell = 0.68 + 0.10 * shock_warp;
    let dr = r - r_shell;
    let filament = exp(-dr * dr * 58.0) + 0.38 * exp(-dr * dr * 11.0);
    let inner_turbulence = max(0.32 + 0.68 * fbm2d(surf_xy * 6.5 - vec2<f32>(time_s * 0.12), max(octs - 1u, 1u)), 0.0) * (1.0 - smoothstep(r_shell - 0.05, r_shell + 0.08, r));

    let freq_norm_ref = 550.0 / max(lambdas_nm.y, 180.0);
    let b_perp_rad = ang + 1.5707963 + 0.45 * shock_warp;
    let stokes_ref = cos14_synchrotron_powerlaw_stokes(freq_norm_ref, spectral_p, b_perp_rad);

    let p_clamped = clamp(spectral_p, 1.5, 4.0);
    let alpha_spec = -0.5 * (p_clamped - 1.0);
    let freq_ratio4 = vec4<f32>(550.0) / clamp(lambdas_nm, vec4<f32>(200.0), vec4<f32>(14000.0));
    let spec4 = exp(vec4<f32>(alpha_spec) * log(max(freq_ratio4, vec4<f32>(0.05))));

    let shell_gain = (filament * 1.45 + inner_turbulence * 0.65) * max(stokes_ref.x, 0.05);
    let rad4 = spec4 * shell_gain;
    let i_mean = max(dot(rad4, vec4<f32>(0.25)), 1.0e-6);
    let ratio_quv = stokes_ref.yzw / max(stokes_ref.x, 1.0e-5);
    let passive_quv = emf_enforce_stokes_passivity(i_mean, ratio_quv * i_mean);
    return array<vec4<f32>, 2>(rad4, vec4<f32>(passive_quv, clamp(length(passive_quv.xy) / i_mean, 0.0, 1.0)));
}

// COS-15: Pulsar Magnetosphere & Relativistic Polar Jet Beaming.
fn cos_rel_eval_pulsar(
    p_screen: vec2<f32>,
    ray_dir: vec3<f32>,
    lambdas_nm: vec4<f32>,
    time_s: f32,
    beta_jet: f32,
    period_s: f32,
    cone_width: f32
) -> array<vec4<f32>, 2> {
    let spin_phase = fract(time_s / max(period_s, 0.04));
    let spin_ang = spin_phase * ETALON_TAU;
    let obliq = 0.52;
    let mag_axis = safe_normalize3(
        vec3<f32>(sin(obliq) * cos(spin_ang), cos(obliq), sin(obliq) * sin(spin_ang)),
        vec3<f32>(0.0, 1.0, 0.0)
    );

    let cos_theta_pos = dot(safe_normalize3(vec3<f32>(p_screen.x, p_screen.y, 0.25), mag_axis), mag_axis);
    let cos_view = dot(-ray_dir, mag_axis);
    let beam_a = cos15_pulsar_relativistic_beaming(beta_jet, cos_view, spin_phase, cone_width);
    let beam_b = cos15_pulsar_relativistic_beaming(beta_jet, -cos_view, fract(spin_phase + 0.5), cone_width);
    let beam_tot = beam_a + beam_b * 0.65;

    // Collimated polar jet corridor along +/- mag_axis in screen plane
    let p3 = vec3<f32>(p_screen.x, p_screen.y, 0.0);
    let perp = p3 - mag_axis * dot(p3, mag_axis);
    let z_along = abs(dot(p3, mag_axis));
    let jet_w = 0.035 + 0.065 * z_along;
    let d_jet = length(perp) / max(jet_w, 0.02);
    let jet_core = exp(-d_jet * d_jet * 2.4) * exp(-z_along * 1.15);

    // Dipolar closed field-line loops r = R_max * sin^2(theta)
    let r_mag = max(length(p_screen), 0.04);
    let sin2_t = max(1.0 - cos_theta_pos * cos_theta_pos, 0.02);
    let field_shell = sin(r_mag * 22.0 / sin2_t);
    let dipole_glow = exp(-r_mag * 3.8) * (0.5 + 0.5 * field_shell) * sin2_t;

    let d_jet_boost = clamp(1.0 + 0.35 * beam_tot, 0.5, 4.5);
    let jet_rad4 = cos_rel_log_spectral_doppler_emf4(lambdas_nm, 11500.0, d_jet_boost, 5800.0) * (jet_core * (0.45 + 0.55 * beam_tot) + dipole_glow * 0.55);
    let i_mean = max(dot(jet_rad4, vec4<f32>(0.25)), 1.0e-6);
    let pol_ang = atan2(mag_axis.y, mag_axis.x + 1.0e-6);
    let quv = emf_enforce_stokes_passivity(i_mean, vec3<f32>(cos(2.0 * pol_ang), sin(2.0 * pol_ang), 0.18) * (i_mean * 0.62));
    return array<vec4<f32>, 2>(jet_rad4, vec4<f32>(quv, clamp(beam_tot, 0.0, 4.0)));
}

// Boyer-Lindquist oblate spheroidal radius r from Cartesian Kerr-Schild coordinates (spin axis +Y).
fn cos_rel_boyer_lindquist_r(pos: vec3<f32>, spin_a_rg: f32) -> f32 {
    let a2 = spin_a_rg * spin_a_rg;
    let r2_euclid = dot(pos, pos);
    let u = r2_euclid - a2;
    let disc = sqrt(max(u * u + 4.0 * a2 * pos.y * pos.y, 0.0));
    return sqrt(max(0.5 * (u + disc), 1.0e-6));
}

// COS-16: Kerr-Newman GR photon deflection + Reissner-Nordstrom charge correction + Lense-Thirring frame-dragging.
fn cos_rel_kerr_newman_accel(pos: vec3<f32>, dir: vec3<f32>, m_rg: f32, spin_a: f32, charge_q: f32) -> vec3<f32> {
    let r_bl = max(cos_rel_boyer_lindquist_r(pos, spin_a * m_rg), 0.45 * m_rg);
    let r2 = r_bl * r_bl;
    let r4 = r2 * r2;
    let h_ang = cross(pos, dir);
    let h2 = dot(h_ang, h_ang);
    let accel_gr = -3.0 * h2 * m_rg * pos / (r4 * r_bl);
    let accel_charge = 2.0 * charge_q * charge_q * m_rg * m_rg * h2 * pos / (r4 * r2);
    let spin_vec = vec3<f32>(0.0, spin_a * m_rg * m_rg, 0.0);
    let accel_lt = 2.0 * cross(dir, cross(spin_vec, pos)) / r4;
    return accel_gr + accel_charge + accel_lt;
}

// Evaluates Novikov-Thorne disk crossing radiance + cos18_kerr_null_geodesic_and_accretion_emf4 + toroidal/spiral EHT Stokes.
fn cos_rel_eval_kerr_disk_crossing(
    hit_p: vec3<f32>,
    ray_dir: vec3<f32>,
    m_rg: f32,
    spin_a: f32,
    r_isco: f32,
    r_outer: f32,
    d_obs_sr: f32,
    impact_b: f32,
    disk_temp_k: f32,
    time_s: f32,
    lambdas_obs_nm: vec4<f32>,
    cam_right: vec3<f32>,
    cam_up: vec3<f32>
) -> CosKerrDiskSample {
    let r_disk = length(hit_p.xz);
    let r_norm = r_disk / m_rg;
    let phi = atan2(hit_p.z, hit_p.x + 1.0e-6);
    let r_pow15 = max(r_norm, 1.1) * sqrt(max(r_norm, 1.1));
    let omega_k = 1.0 / max(r_pow15 + spin_a, 0.25);
    let spiral_uv = vec2<f32>(
        log(max(r_norm, 1.0)) * 6.5,
        phi * 2.0 - time_s * omega_k * 8.5 - 4.2 / max(r_norm * 0.38, 0.5)
    );
    let ring_streaks = 0.72 + 0.28 * sin(r_norm * 4.8 + fbm2d(spiral_uv, 2u) * 3.2);
    let turb = (0.55 + 0.45 * fbm2d(spiral_uv * 1.4, 3u)) * ring_streaks;
    let r_taper_start = min(max(r_outer - 4.0 * m_rg, r_isco), r_outer - 0.5 * m_rg);
    let radial_env = smoothstep(r_isco, r_isco + 0.65 * m_rg, r_disk)
                   * (1.0 - smoothstep(r_taper_start, r_outer, r_disk));

    let v_orb = clamp(0.72 / sqrt(max(r_norm - 0.8, 0.55)), 0.0, 0.72);
    let tangent = safe_normalize3(vec3<f32>(-hit_p.z, 0.0, hit_p.x), vec3<f32>(1.0, 0.0, 0.0));
    let radial_out = safe_normalize3(vec3<f32>(hit_p.x, 0.0, hit_p.z), vec3<f32>(0.0, 0.0, 1.0));
    let cos_los = clamp(-dot(tangent, ray_dir), -0.99, 0.99);
    let gamma_orb = inverseSqrt(max(1.0 - v_orb * v_orb, 0.10));
    let grav_z = sqrt(clamp(1.0 - 2.0 / max(r_norm, 2.04), 0.04, 1.0));
    let d_tot = (grav_z / max(gamma_orb * (1.0 - v_orb * cos_los), 0.18)) * d_obs_sr;

    // Novikov-Thorne radial temperature profile T(r) ~ r^(-3/4) * (1 - sqrt(r_isco / r))^(1/4) without pow()
    let ratio_isco = max(1.0 - sqrt(r_isco / max(r_disk + 0.25 * m_rg, r_isco + 0.02 * m_rg)), 0.02);
    let f_nt = sqrt(sqrt(ratio_isco));
    let r_ratio = max(r_norm / max(r_isco / m_rg, 1.0), 1.0);
    let r_m34 = exp(-0.75 * log(r_ratio));
    let base_temp = max(disk_temp_k, 1800.0);
    let temp_k = base_temp * r_m34 * f_nt * (0.86 + 0.28 * turb);

    // Invoke canonical domain kernel cos18_kerr_null_geodesic_and_accretion_emf4 for accretion null geodesic & Stokes
    let domain_kerr = cos18_kerr_null_geodesic_and_accretion_emf4(
        lambdas_obs_nm,
        r_norm,
        spin_a,
        impact_b / m_rg,
        temp_k,
        v_orb,
        cos_los
    );

    let w_lwir = smoothstep(vec4<f32>(4800.0), vec4<f32>(7500.0), lambdas_obs_nm);
    let plasma_emf4 = cos_rel_log_spectral_doppler_emf4(lambdas_obs_nm, temp_k, d_tot, 5800.0);
    let dust_k = mix(1150.0, 315.0, clamp((r_disk - r_isco) / max(r_outer - r_isco, m_rg), 0.0, 1.0));
    let lwir_dust4 = cos_rel_log_spectral_doppler_emf4(lambdas_obs_nm, dust_k, clamp(d_tot, 0.5, 2.0), 340.0) * 1.45;
    let combined_plasma4 = mix(plasma_emf4, domain_kerr[0], 0.35);
    let emit4 = mix(combined_plasma4, lwir_dust4, w_lwir) * radial_env * turb * 2.15;
    let step_alpha = clamp(radial_env * (0.55 + 0.45 * turb) * 0.88, 0.0, 0.94);

    let b_field = safe_normalize3(tangent * 0.88 - radial_out * 0.47, tangent);
    let e_pol = cross(b_field, ray_dir);
    let pol_ang = atan2(dot(e_pol, cam_up), dot(e_pol, cam_right) + 1.0e-6) + (0.65 * spin_a) / max(r_norm * 0.5, 1.0);
    let emit_i = max(dot(emit4, vec4<f32>(0.25)), 1.0e-6);
    let sync_dolp = 0.68 * radial_env;
    let raw_quv = vec3<f32>(
        cos(2.0 * pol_ang) * sync_dolp * emit_i + domain_kerr[1].x * 0.22,
        sin(2.0 * pol_ang) * sync_dolp * emit_i + domain_kerr[1].y * 0.22,
        0.14 * spin_a * emit_i / max(r_norm * 0.45, 1.0)
    );
    let safe_quv = emf_enforce_stokes_passivity(emit_i, raw_quv);

    var out_rec: CosKerrDiskSample;
    out_rec.emit4 = emit4;
    out_rec.stokes_quv_alpha = vec4<f32>(safe_quv, step_alpha);
    out_rec.temp_obs_k = temp_k * d_tot;
    return out_rec;
}

// COS-16 + COS-19: Adaptive RK4 Kerr-Newman Null-Geodesic (H5..H1) & Single-Pass Beloborodov Analytical Bending (H0).
fn cos_rel_trace_kerr_newman(
    cam_pos_rg: vec3<f32>,
    ray_dir_bary: vec3<f32>,
    d_obs_sr: f32,
    lambdas_obs_nm: vec4<f32>,
    cam_right: vec3<f32>,
    cam_up: vec3<f32>,
    time_s: f32,
    run_full_rk4: bool
) -> CosKerrTraceResult {
    var dir = ray_dir_bary;
    let m_rg = max(cos_u.kerr_newman_params.x, 1.0e-3);
    let spin_raw = clamp(cos_u.kerr_newman_params.y, -0.98, 0.98);
    let charge_q = clamp(cos_u.kerr_newman_params.z, 0.0, sqrt(max(0.996 - spin_raw * spin_raw, 0.0)));
    let spin_a = spin_raw;
    let disk_temp_k = max(cos_u.kerr_newman_params.w, 1800.0);

    let kerr_radii = cos16_kerr_horizon_isco_radii(spin_a);
    let r_plus = m_rg * (1.0 + sqrt(max(1.0 - spin_a * spin_a - charge_q * charge_q, 0.0)));
    let r_isco_base = mix(kerr_radii.y, max(cos_u.metric_portal_gw.x, 1.05), select(0.0, 1.0, cos_u.metric_portal_gw.x > 0.1));
    let r_isco = max(r_isco_base * (1.0 - 0.12 * charge_q * charge_q), 1.05) * m_rg;
    let r_outer = max(cos_u.metric_portal_gw.y * m_rg, r_isco + 2.0 * m_rg);

    var accum_rad4 = vec4<f32>(0.0);
    var accum_quv = vec3<f32>(0.0);
    var transmittance: f32 = 1.0;
    var min_r = length(cam_pos_rg);
    var max_null_res: f32 = 0.0;
    var peak_temp_k: f32 = 2.725;

    let max_steps = cos_rel_kerr_steps();

    if (run_full_rk4 && (max_steps > 0u)) {
        var step_scale: f32 = 0.28;
        var ds_min: f32 = 0.065 * m_rg;
        if (ANVIL_HW_PROFILE >= 5u) {
            step_scale = 0.055;
            ds_min = 0.015 * m_rg;
        } else if (ANVIL_HW_PROFILE == 4u) {
            step_scale = 0.085;
            ds_min = 0.024 * m_rg;
        } else if (ANVIL_HW_PROFILE == 3u) {
            step_scale = 0.135;
            ds_min = 0.036 * m_rg;
        } else if (ANVIL_HW_PROFILE == 2u) {
            step_scale = 0.210;
            ds_min = 0.050 * m_rg;
        }

        var pos = cam_pos_rg;
        let escape_r = max(120.0 * m_rg, length(cam_pos_rg) * 2.5);
        let b_impact_est = length(cam_pos_rg - dir * dot(cam_pos_rg, dir));

        for (var step_i: u32 = 0u; step_i < max_steps; step_i = step_i + 1u) {
            let r_bl = cos_rel_boyer_lindquist_r(pos, spin_a * m_rg);
            min_r = min(min_r, r_bl);

            if (r_bl <= r_plus * 1.015) {
                transmittance = 0.0;
                break;
            }
            if ((r_bl > escape_r && step_i > 8u) || transmittance < 0.006) {
                break;
            }

            let ds = clamp((r_bl - r_plus) * step_scale, ds_min, 2.5 * m_rg);
            let prev_pos = pos;

            // 4th-order Runge-Kutta (RK4) integration of Kerr-Newman null geodesic
            let k1_x = dir;
            let k1_v = cos_rel_kerr_newman_accel(pos, dir, m_rg, spin_a, charge_q);

            let d2 = safe_normalize3(dir + 0.5 * ds * k1_v, dir);
            let k2_x = d2;
            let k2_v = cos_rel_kerr_newman_accel(pos + 0.5 * ds * k1_x, d2, m_rg, spin_a, charge_q);

            let d3 = safe_normalize3(dir + 0.5 * ds * k2_v, dir);
            let k3_x = d3;
            let k3_v = cos_rel_kerr_newman_accel(pos + 0.5 * ds * k2_x, d3, m_rg, spin_a, charge_q);

            let d4 = safe_normalize3(dir + ds * k3_v, dir);
            let k4_x = d4;
            let k4_v = cos_rel_kerr_newman_accel(pos + ds * k3_x, d4, m_rg, spin_a, charge_q);

            let next_pos = pos + (ds / 6.0) * (k1_x + 2.0 * k2_x + 2.0 * k3_x + k4_x);
            let next_dir_raw = dir + (ds / 6.0) * (k1_v + 2.0 * k2_v + 2.0 * k3_v + k4_v);
            max_null_res = max(max_null_res, abs(dot(next_dir_raw, next_dir_raw) - 1.0));
            dir = safe_normalize3(next_dir_raw, dir);

            if ((prev_pos.y * next_pos.y) <= 0.0) {
                let frac = abs(prev_pos.y) / max(abs(prev_pos.y) + abs(next_pos.y), 1.0e-5);
                let hit_p = mix(prev_pos, next_pos, frac);
                let r_disk = length(hit_p.xz);
                if (r_disk >= r_isco && r_disk <= r_outer) {
                    let disk_eval = cos_rel_eval_kerr_disk_crossing(
                        hit_p,
                        dir,
                        m_rg,
                        spin_a,
                        r_isco,
                        r_outer,
                        d_obs_sr,
                        b_impact_est,
                        disk_temp_k,
                        time_s,
                        lambdas_obs_nm,
                        cam_right,
                        cam_up
                    );
                    accum_rad4 += transmittance * disk_eval.emit4;
                    accum_quv += transmittance * disk_eval.stokes_quv_alpha.xyz;
                    transmittance *= (1.0 - disk_eval.stokes_quv_alpha.w);
                    peak_temp_k = max(peak_temp_k, disk_eval.temp_obs_k);
                }
            }
            pos = next_pos;
        }

        let r_photon = r_plus * 1.48;
        let ring_glow = exp(-abs(min_r - r_photon) * (14.0 / m_rg)) * smoothstep(r_plus * 1.01, r_photon, min_r);
        let ring_emf4 = cos_rel_log_spectral_doppler_emf4(lambdas_obs_nm, max(disk_temp_k * 0.85, 4200.0), d_obs_sr, 5800.0) * ring_glow * 1.45;
        let ring_i = dot(ring_emf4, vec4<f32>(0.25));
        let ring_az = atan2(dot(dir, cam_up), dot(dir, cam_right) + 1.0e-6) + 1.05;
        accum_rad4 += ring_emf4;
        accum_quv += vec3<f32>(cos(2.0 * ring_az), sin(2.0 * ring_az), 0.16 * spin_a) * (ring_i * 0.72);
    } else {
        // H0 Browser WASM / WebGL2 Baseline & Non-Kerr Fast Oracle: Beloborodov (2002) Analytical Light-Bending
        let b_vec = cam_pos_rg - dir * dot(cam_pos_rg, dir);
        let b_impact = length(b_vec);
        let az_vec = safe_normalize3(cross(vec3<f32>(0.0, 1.0, 0.0), cam_pos_rg), vec3<f32>(1.0, 0.0, 0.0));
        let b_crit = 5.1961524 * m_rg * (1.0 - 0.16 * spin_a * dot(az_vec, dir) - 0.10 * charge_q * charge_q);
        min_r = b_impact;

        if (b_impact < b_crit) {
            transmittance = 0.0;
        } else {
            let t_plane = -cam_pos_rg.y / select(dir.y, -1.0e-4, abs(dir.y) < 1.0e-4);
            let plane_hit = cam_pos_rg + dir * clamp(t_plane, 0.1 * m_rg, 4.0 * r_outer);
            let r_plane = max(length(plane_hit.xz), b_impact * 0.82);
            let cos_psi = clamp(dot(safe_normalize3(plane_hit, vec3<f32>(1.0, 0.0, 0.0)), safe_normalize3(cam_pos_rg, vec3<f32>(0.0, 0.0, 1.0))), -0.99, 0.99);
            let rs_over_r = clamp((2.0 * m_rg) / max(r_plane, 2.2 * m_rg), 0.0, 0.85);
            let bend_cos = 1.0 - (1.0 - cos_psi) / max(1.0 - rs_over_r, 0.15);
            let r_beloborodov = max(b_impact / max(sqrt(max(1.0 - bend_cos * bend_cos * 0.25, 0.15)), 0.25), r_isco);

            if (r_beloborodov >= r_isco && r_beloborodov <= r_outer && t_plane > 0.0) {
                let hit_p = safe_normalize3(vec3<f32>(plane_hit.x, 0.0, plane_hit.z), vec3<f32>(1.0, 0.0, 0.0)) * r_beloborodov;
                let disk_eval = cos_rel_eval_kerr_disk_crossing(
                    hit_p,
                    dir,
                    m_rg,
                    spin_a,
                    r_isco,
                    r_outer,
                    d_obs_sr,
                    b_impact,
                    disk_temp_k,
                    time_s,
                    lambdas_obs_nm,
                    cam_right,
                    cam_up
                );
                accum_rad4 += disk_eval.emit4;
                accum_quv += disk_eval.stokes_quv_alpha.xyz;
                transmittance = 1.0 - disk_eval.stokes_quv_alpha.w;
                peak_temp_k = max(peak_temp_k, disk_eval.temp_obs_k);
            }
            let ring_boost = exp(-(b_impact - b_crit) / (0.24 * m_rg));
            let ring_rad4 = cos_rel_log_spectral_doppler_emf4(lambdas_obs_nm, max(disk_temp_k * 0.8, 4400.0), d_obs_sr, 5800.0) * ring_boost;
            accum_rad4 += ring_rad4;
        }
    }

    accum_rad4 += transmittance * cos_rel_background_cosmos_emf4(dir, lambdas_obs_nm, 0.0);
    let total_i = max(dot(accum_rad4, vec4<f32>(0.25)), 1.0e-6);
    let passive_quv = emf_enforce_stokes_passivity(total_i, accum_quv);
    let out_quv = select(vec3<f32>(passive_quv.xy, 0.0), passive_quv, ENABLE_SPECTRAL_STOKES_EMF || (ANVIL_HW_PROFILE >= 4u));

    var res: CosKerrTraceResult;
    res.radiance4 = max(accum_rad4, vec4<f32>(0.0));
    res.stokes_quv_trans = vec4<f32>(out_quv, transmittance);
    res.metric_telemetry4 = vec4<f32>(peak_temp_k, min_r, max_null_res, d_obs_sr);
    return res;
}

// COS-17: Morris-Thorne Traversable Wormhole Metric Portal ds^2 = -c^2 dt^2 + dl^2 + (b0^2 + l^2) dOmega^2.
fn cos_rel_eval_wormhole(
    cam_pos: vec3<f32>,
    ray_dir: vec3<f32>,
    lambdas_nm: vec4<f32>,
    throat_b0: f32
) -> array<vec4<f32>, 2> {
    let b0 = max(throat_b0, 0.25);
    let b_vec = cam_pos - ray_dir * dot(cam_pos, ray_dir);
    let b_impact = length(b_vec);
    let proper_l = max(b_impact - b0, 0.0);
    let embed = cos17_morris_thorne_wormhole_embed_r(proper_l, b0);

    let through_throat = b_impact < b0;
    let defl = (b0 * b0) / max(b_impact * b_impact + 0.15 * b0 * b0, 0.08);
    let lens_dir = safe_normalize3(ray_dir - safe_normalize3(b_vec, vec3<f32>(1.0, 0.0, 0.0)) * defl * 0.65, ray_dir);
    let portal_dir = safe_normalize3(reflect(ray_dir, safe_normalize3(b_vec, vec3<f32>(0.0, 1.0, 0.0))), ray_dir);
    let final_dir = select(lens_dir, portal_dir, through_throat);

    let ring_dist = abs(b_impact - b0);
    let einstein_ring = exp(-ring_dist * ring_dist * (36.0 / (b0 * b0)));
    let ring_rad4 = emf_planck_spectral_radiance4(lambdas_nm, 7800.0, 5800.0) * einstein_ring * 1.8;
    let sky_rad4 = cos_rel_background_cosmos_emf4(final_dir, lambdas_nm, select(0.0, 0.92, through_throat));
    return array<vec4<f32>, 2>(sky_rad4 + ring_rad4, vec4<f32>(embed.x, embed.y, b_impact, einstein_ring));
}

// COS-18: Gravitational-Wave Quadrupole Plus & Cross Strain Tensor Distortion.
fn cos_rel_eval_gw_strain(
    p_screen: vec2<f32>,
    time_s: f32,
    chirp_amp: f32
) -> vec4<f32> {
    let r = max(length(p_screen), 0.04);
    let phi = atan2(p_screen.y, p_screen.x + 1.0e-6);
    let cos_inc = clamp(p_screen.y / max(r, 0.1), -0.95, 0.95);
    let gw_phase = time_s * 6.5 - r * 14.0 + 2.0 * phi;
    let h_pc = cos18_gw_quadrupole_plus_cross_strain(chirp_amp * exp(-r * 0.45), cos_inc, gw_phase);
    let disp_x = 0.5 * (h_pc.x * p_screen.x + h_pc.y * p_screen.y);
    let disp_y = 0.5 * (h_pc.y * p_screen.x - h_pc.x * p_screen.y);
    return vec4<f32>(h_pc.x, h_pc.y, disp_x, disp_y);
}

// COS-20: Minkowski Lightcone Causal Interval & Horizon Evaluator.
fn cos_rel_eval_minkowski(
    p_screen: vec2<f32>,
    time_s: f32,
    lambdas_nm: vec4<f32>
) -> array<vec4<f32>, 2> {
    let dt_ct = 0.65 + 0.18 * sin(time_s * 0.85);
    let dx_vec = vec3<f32>(p_screen.x, p_screen.y, 0.12 * cos(time_s * 0.5));
    let ivl = cos20_minkowski_lightcone_interval(dt_ct, dx_vec);
    let null_glow = exp(-ivl.x * ivl.x * 180.0);

    let time_col4 = emf_planck_spectral_radiance4(lambdas_nm, 8400.0, 5800.0) * 0.55;
    let space_col4 = emf_planck_spectral_radiance4(lambdas_nm, 2600.0, 5800.0) * 0.42;
    let null_col4 = emf_planck_spectral_radiance4(lambdas_nm, 6400.0, 5800.0) * (1.85 * null_glow);

    let causal_rad4 = select(space_col4, time_col4, ivl.y < -0.5) + null_col4;
    return array<vec4<f32>, 2>(causal_rad4, vec4<f32>(ivl.x, ivl.y, null_glow, dt_ct));
}

// COS-21: Galactic Spiral Density Wave + H-II Star-Forming Knots + Dust-Lane Absorption.
fn cos_rel_eval_spiral_galaxy(
    p_screen: vec2<f32>,
    lambdas_nm: vec4<f32>,
    time_s: f32,
    arm_m: f32,
    pitch_tan: f32,
    scale_kpc: f32,
    octs: u32
) -> vec4<f32> {
    let tilt_xy = vec2<f32>(p_screen.x, p_screen.y * 1.45);
    let r_kpc = length(tilt_xy) * 14.0;
    let phi = atan2(tilt_xy.y, tilt_xy.x + 1.0e-6) - time_s * 0.08;
    let arm_dens = cos21_galactic_spiral_arm_density(r_kpc, phi, arm_m, pitch_tan, scale_kpc);
    let arm_turb = 0.65 + 0.35 * fbm2d(vec2<f32>(r_kpc * 0.45, phi * 2.0), octs);
    let dust_lane = exp(-max(1.25 - arm_dens, 0.0) * 1.35);

    let bulge_w = exp(-r_kpc * 0.72);
    let bulge4 = emf_planck_spectral_radiance4(lambdas_nm, 3900.0, 5800.0) * bulge_w * 2.4;
    let young_ob4 = emf_planck_spectral_radiance4(lambdas_nm, 11200.0, 5800.0) * arm_dens * arm_turb * dust_lane * 0.85;
    let hii_knots = cos13_nebula_balmer_oiii_emission4(lambdas_nm, max(arm_dens - 1.15, 0.0) * 1.6, max(arm_dens - 1.25, 0.0) * 0.9, 0.35);
    return bulge4 + young_ob4 + hii_knots * 0.75;
}

// COS-22: Cosmic Web Zel'dovich Pancake/Filament/Knot Jacobian & Morse Classification.
fn cos_rel_eval_cosmic_web(
    p_3d: vec3<f32>,
    lambdas_nm: vec4<f32>,
    growth_d: f32,
    octs: u32
) -> array<vec4<f32>, 2> {
    let q = p_3d * 2.2;
    let eps = 0.08;
    let p0 = fbm3d(q, octs);
    let pxp = fbm3d(q + vec3<f32>(eps, 0.0, 0.0), octs);
    let pxm = fbm3d(q - vec3<f32>(eps, 0.0, 0.0), octs);
    let pyp = fbm3d(q + vec3<f32>(0.0, eps, 0.0), octs);
    let pym = fbm3d(q - vec3<f32>(0.0, eps, 0.0), octs);
    let pzp = fbm3d(q + vec3<f32>(0.0, 0.0, eps), octs);
    let pzm = fbm3d(q - vec3<f32>(0.0, 0.0, eps), octs);

    let inv_e2 = 1.0 / (eps * eps);
    let h_xx = (pxp - 2.0 * p0 + pxm) * inv_e2;
    let h_yy = (pyp - 2.0 * p0 + pym) * inv_e2;
    let h_zz = (pzp - 2.0 * p0 + pzm) * inv_e2;
    let eig123 = clamp(vec3<f32>(-h_xx, -h_yy, -h_zz) * 0.045, vec3<f32>(-1.8), vec3<f32>(0.92));

    let zeld = cos22_cosmic_web_zeldovich_jacobian(eig123, clamp(growth_d, 0.1, 1.35));
    let delta_norm = clamp(log(1.0 + max(zeld.x, 0.0)) * 0.32, 0.0, 1.8);
    let is_halo = step(2.5, zeld.y);
    let is_filament = step(1.5, zeld.y) * (1.0 - is_halo);

    let void_rad4 = vec4<f32>(0.015, 0.02, 0.035, 0.04);
    let filament_rad4 = emf_planck_spectral_radiance4(lambdas_nm, 8800.0, 5800.0) * (0.28 + 0.65 * delta_norm);
    let halo_rad4 = emf_planck_spectral_radiance4(lambdas_nm, 13500.0, 5800.0) * (0.65 + 0.95 * delta_norm);
    let web_rad4 = mix(mix(void_rad4, filament_rad4, is_filament), halo_rad4, is_halo);
    return array<vec4<f32>, 2>(web_rad4, vec4<f32>(zeld.x, zeld.y, is_filament, is_halo));
}

// COS-23: CMB Sachs-Wolfe HEALPix Facet Anisotropy + Kinematic Dipole + E/B Stokes Polarization.
fn cos_rel_eval_cmb_healpix(
    ray_dir: vec3<f32>,
    lambdas_nm: vec4<f32>,
    beta_peculiar: f32
) -> array<vec4<f32>, 2> {
    let dir_gal = safe_normalize3(ray_dir, vec3<f32>(0.0, 0.0, 1.0));
    let dipole_apex = safe_normalize3(vec3<f32>(0.48, -0.35, 0.80), vec3<f32>(1.0, 0.0, 0.0));
    // HEALPix-like octahedral projection coordinates on sphere
    let l1_norm = max(abs(dir_gal.x) + abs(dir_gal.y) + abs(dir_gal.z), 1.0e-5);
    let oct_uv = dir_gal.xy / l1_norm;
    let sw_fluct = fbm2d(oct_uv * 9.5, 4u) * 165.0 + 55.0 * sin(dir_gal.x * 14.0) * cos(dir_gal.y * 12.0);
    let t_cmb_k = cos23_cmb_dipole_temperature_k(dir_gal, dipole_apex, beta_peculiar, sw_fluct);

    let dt_norm = clamp((t_cmb_k - 2.72548) * 180.0, -1.0, 1.0);
    let hot4 = emf_planck_spectral_radiance4(lambdas_nm, 4200.0, 5800.0) * 0.85;
    let cold4 = emf_planck_spectral_radiance4(lambdas_nm, 11500.0, 5800.0) * 0.72;
    let cmb_vis4 = mix(cold4, hot4, 0.5 + 0.5 * dt_norm);
    let w_lwir = smoothstep(vec4<f32>(4800.0), vec4<f32>(7500.0), lambdas_nm);
    let cmb_phys4 = emf_planck_spectral_radiance4(lambdas_nm, max(t_cmb_k, 2.7), 300.0) * 0.25;
    let rad4 = mix(cmb_vis4, cmb_phys4, w_lwir);

    let e_mode_ang = atan2(oct_uv.y, oct_uv.x + 1.0e-6) + sw_fluct * 0.012;
    let i_mean = max(dot(rad4, vec4<f32>(0.25)), 1.0e-6);
    let quv = emf_enforce_stokes_passivity(i_mean, vec3<f32>(cos(2.0 * e_mode_ang), sin(2.0 * e_mode_ang), 0.0) * (i_mean * 0.14));
    return array<vec4<f32>, 2>(rad4, vec4<f32>(t_cmb_k, sw_fluct, quv.x, quv.y));
}

// COS-24: Spacecraft Thermal Radiation & ECLSS Radiator vs MLI Gold Kapton Equilibrium.
fn cos_rel_eval_spacecraft_thermal(
    p_screen: vec2<f32>,
    lambdas_nm: vec4<f32>,
    solar_wm2: f32,
    alpha_solar: f32,
    eps_ir: f32,
    internal_w_m2: f32
) -> array<vec4<f32>, 2> {
    let sc_p = p_screen - vec2<f32>(0.52, -0.44);
    let in_radiator = (abs(sc_p.x) < 0.22) && (abs(sc_p.y) < 0.10);
    let in_mli = (abs(sc_p.x) < 0.11) && (abs(sc_p.y + 0.12) < 0.08);
    let solar_cos = clamp(0.65 + 0.35 * sin(sc_p.x * 12.0), 0.05, 1.0);

    let t_rad_k = cos24_spacecraft_radiator_equilibrium_k(solar_wm2 * solar_cos, alpha_solar, eps_ir, internal_w_m2);
    let t_mli_k = cos24_spacecraft_radiator_equilibrium_k(solar_wm2 * solar_cos, 0.38, 0.06, internal_w_m2 * 0.15);
    let t_eq_k = select(t_rad_k, t_mli_k, in_mli);

    let w_lwir = smoothstep(vec4<f32>(4800.0), vec4<f32>(7500.0), lambdas_nm);
    let sc_vis4 = select(vec4<f32>(0.78, 0.82, 0.86, 0.84), vec4<f32>(0.94, 0.68, 0.18, 0.12), in_mli) * solar_cos;
    let sc_lwir4 = emf_planck_spectral_radiance4(lambdas_nm, t_eq_k, 310.0) * select(eps_ir, 0.06, in_mli) * 1.35;
    let sc_rad4 = mix(sc_vis4, sc_lwir4, w_lwir);
    let sc_mask = select(0.0, 1.0, in_radiator || in_mli);
    return array<vec4<f32>, 2>(sc_rad4, vec4<f32>(t_eq_k, t_rad_k, t_mli_k, sc_mask));
}

// Pure stage-agnostic evaluator covering 100% of COS-13..24.
fn cos_rel_evaluate_core(
    p_screen: vec2<f32>,
    cam_pos_rg: vec3<f32>,
    ray_dir_obs: vec3<f32>,
    cam_right: vec3<f32>,
    cam_up: vec3<f32>,
    lambdas_nm: vec4<f32>,
    atom: M64ConstitutiveAtom,
    inc_wave: Emf64WaveAtom,
    has_atom: bool,
    has_wave: bool,
    arch_id: u32
) -> CosRelativisticEval {
    let time_s = cos_u.time_exposure_grade.x;
    let vol_steps = cos_rel_volumetric_steps();
    let noise_octs = cos_rel_noise_octaves();

    let raw_temp_ita = unpack2x16float(atom.temp_kelvin_ita_packed);
    let raw_moist_por = unpack2x16unorm(atom.moisture_porosity_packed);
    let raw_opt_ior = unpack2x16float(atom.optical_ior_packed);
    let raw_fiber = safe_normalize3(oct_decode_normal(unpack2x16snorm(atom.fiber_axis_oct)), vec3<f32>(0.0, 0.0, 1.0));

    let dust_tau = select(
        max(cos_u.nebula_sync_params.z, 0.02),
        clamp(raw_moist_por.y * 1.4, 0.02, 2.5),
        has_atom
    );
    let sc_internal_w = select(
        max(cos_u.spacecraft_eclss_thermal.w, 10.0),
        clamp(raw_temp_ita.x, 40.0, 800.0),
        has_atom && (raw_temp_ita.x > 40.0) && (raw_temp_ita.x < 800.0)
    );
    let sync_p = select(
        clamp(cos_u.nebula_sync_params.w, 1.5, 4.0),
        clamp(raw_opt_ior.x * 1.8, 1.5, 4.0),
        has_atom && (raw_opt_ior.x > 0.8) && (raw_opt_ior.x < 2.2)
    );

    // COS-19: Lorentz ray aberration & observer Doppler boost
    let aberrated = cos_rel_lorentz_aberration(ray_dir_obs, cos_u.obs_beta_aim.xyz);
    let ray_bary = aberrated.xyz;
    let d_obs_sr = aberrated.w;

    // COS-18: GW quadrupole transverse-traceless strain distortion
    let gw_vec4 = cos_rel_eval_gw_strain(p_screen, time_s, max(cos_u.metric_portal_gw.w, 1.0e-4));
    let p_gw = p_screen + gw_vec4.zw;
    let ray_gw = safe_normalize3(ray_bary + cam_right * gw_vec4.z + cam_up * gw_vec4.w, ray_bary);

    // COS-16: Kerr-Newman Adaptive RK4 (H5..H1) or Beloborodov (H0)
    let run_full_kerr = (arch_id == 3u) || (arch_id >= 12u);
    let kerr_res = cos_rel_trace_kerr_newman(
        cam_pos_rg,
        ray_gw,
        d_obs_sr,
        lambdas_nm,
        cam_right,
        cam_up,
        time_s,
        run_full_kerr
    );

    // COS-13..24 specialized subsystems
    let neb4 = cos_rel_eval_nebula(
        ray_gw,
        lambdas_nm,
        time_s,
        vol_steps,
        noise_octs,
        max(cos_u.nebula_sync_params.x, 0.1),
        max(cos_u.nebula_sync_params.y, 0.1),
        dust_tau
    );
    let sync_arr = cos_rel_eval_synchrotron(p_gw, lambdas_nm, time_s, sync_p, noise_octs);
    let pulsar_arr = cos_rel_eval_pulsar(
        p_gw,
        ray_gw,
        lambdas_nm,
        time_s,
        clamp(cos_u.pulsar_galaxy_params.x, 0.05, 0.992),
        max(cos_u.pulsar_galaxy_params.y, 0.08),
        max(cos_u.pulsar_galaxy_params.z, 0.04)
    );
    let wormhole_arr = cos_rel_eval_wormhole(cam_pos_rg, ray_gw, lambdas_nm, max(cos_u.metric_portal_gw.z, 0.5));
    let gw_strain_mag = length(gw_vec4.xy);
    let gw_rad4 = cos_rel_background_cosmos_emf4(ray_gw, lambdas_nm, 0.0)
                + emf_planck_spectral_radiance4(lambdas_nm, 9600.0, 5800.0) * clamp(gw_strain_mag * 18.0, 0.0, 2.5);
    let sr_rad4 = cos_rel_log_spectral_doppler_emf4(lambdas_nm, 5800.0, d_obs_sr, 5800.0)
                * (0.35 + 0.65 * dot(cos_rel_background_cosmos_emf4(ray_bary, lambdas_nm, 0.0), vec4<f32>(0.25)));
    let mink_arr = cos_rel_eval_minkowski(p_gw, time_s, lambdas_nm);
    let gal4 = cos_rel_eval_spiral_galaxy(
        p_gw,
        lambdas_nm,
        time_s,
        max(cos_u.pulsar_galaxy_params.w, 2.0),
        max(cos_u.cosmology_web_cmb.x, 0.1),
        max(cos_u.cosmology_web_cmb.y, 1.0),
        noise_octs
    );
    let web_arr = cos_rel_eval_cosmic_web(
        ray_gw * 2.4 + raw_fiber * 0.15,
        lambdas_nm,
        max(cos_u.cosmology_web_cmb.z, 0.2),
        noise_octs
    );
    let cmb_arr = cos_rel_eval_cmb_healpix(ray_gw, lambdas_nm, clamp(cos_u.cosmology_web_cmb.w, 0.0, 0.08));
    let sc_arr = cos_rel_eval_spacecraft_thermal(
        p_screen,
        lambdas_nm,
        max(cos_u.spacecraft_eclss_thermal.x, 100.0),
        clamp(cos_u.spacecraft_eclss_thermal.y, 0.05, 0.98),
        clamp(cos_u.spacecraft_eclss_thermal.z, 0.05, 0.98),
        sc_internal_w
    );

    // Composite cosmos scene combines Kerr-Newman BH + Nebula + Synchrotron + Pulsar Jet + Spiral Galaxy + Cosmic Web + CMB + Spacecraft Radiator
    let comp_bg4 = cmb_arr[0] * 0.18 + web_arr[0] * 0.25 + neb4 * 0.38 + sync_arr[0] * 0.24 + gal4 * 0.22;
    let comp_fg4 = kerr_res.radiance4 + pulsar_arr[0] * 0.55 + comp_bg4 * kerr_res.stokes_quv_trans.w;
    let comp_sc4 = mix(comp_fg4, sc_arr[0], sc_arr[1].w * 0.85);

    // Branchless archetype selection across COS-13..24 (0..11) or unified composite (12+)
    var out_rad4 = comp_sc4;
    out_rad4 = select(out_rad4, neb4, arch_id == 0u);
    out_rad4 = select(out_rad4, sync_arr[0], arch_id == 1u);
    out_rad4 = select(out_rad4, pulsar_arr[0], arch_id == 2u);
    out_rad4 = select(out_rad4, kerr_res.radiance4, arch_id == 3u);
    out_rad4 = select(out_rad4, wormhole_arr[0], arch_id == 4u);
    out_rad4 = select(out_rad4, gw_rad4, arch_id == 5u);
    out_rad4 = select(out_rad4, sr_rad4, arch_id == 6u);
    out_rad4 = select(out_rad4, mink_arr[0], arch_id == 7u);
    out_rad4 = select(out_rad4, gal4, arch_id == 8u);
    out_rad4 = select(out_rad4, web_arr[0], arch_id == 9u);
    out_rad4 = select(out_rad4, cmb_arr[0], arch_id == 10u);
    out_rad4 = select(out_rad4, mix(comp_bg4 * 0.25, sc_arr[0], sc_arr[1].w), arch_id == 11u);

    let wave_boost4 = select(vec4<f32>(1.0), max(inc_wave.stokes_i, vec4<f32>(0.05)), has_wave);
    let boosted_rad4 = out_rad4 * mix(vec4<f32>(1.0), wave_boost4, 0.28);

    // Merge Stokes polarization (Kerr-Newman EHT spiral + Synchrotron SNR + Pulsar + CMB E-mode) with strict passivity
    var raw_quv = kerr_res.stokes_quv_trans.xyz + sync_arr[1].xyz * 0.35 + pulsar_arr[1].xyz * 0.25 + vec3<f32>(cmb_arr[1].zw, 0.0) * 0.15;
    raw_quv = select(raw_quv, sync_arr[1].xyz, arch_id == 1u);
    raw_quv = select(raw_quv, pulsar_arr[1].xyz, arch_id == 2u);
    raw_quv = select(raw_quv, kerr_res.stokes_quv_trans.xyz, arch_id == 3u);
    raw_quv = select(raw_quv, vec3<f32>(cmb_arr[1].zw, 0.0), arch_id == 10u);

    let out_i = max(dot(boosted_rad4, vec4<f32>(0.25)), 1.0e-5);
    let passive_quv = emf_enforce_stokes_passivity(out_i, raw_quv);
    let stokes_out = select(
        vec3<f32>(passive_quv.xy, 0.0),
        passive_quv,
        ENABLE_SPECTRAL_STOKES_EMF || (ANVIL_HW_PROFILE >= 4u)
    );
    let dolp_val = clamp(length(stokes_out.xy) / out_i, 0.0, 1.0);

    // Optional Sanctuary guard if host atom explicitly sets natural-person provenance bits
    let redacted = has_atom && ((atom.epistemic_flags & 3u) != 0u) && SANCTUARY_VIS_ONLY_GATE;
    let final_rad4 = select(max(boosted_rad4, vec4<f32>(0.0)), vec4<f32>(0.045), redacted);
    let final_quv = select(stokes_out, vec3<f32>(0.0), redacted);

    var res: CosRelativisticEval;
    res.rad4 = final_rad4;
    res.stokes_quv_dolp = vec4<f32>(final_quv, select(dolp_val, 0.0, redacted));
    res.rel_metric4 = vec4<f32>(
        d_obs_sr,
        kerr_res.metric_telemetry4.y,
        kerr_res.metric_telemetry4.z,
        gw_strain_mag
    );
    res.cosmos_diag4 = vec4<f32>(
        mink_arr[1].x,
        mink_arr[1].y,
        web_arr[1].x,
        web_arr[1].y
    );
    res.thermal_cmb4 = vec4<f32>(
        select(kerr_res.metric_telemetry4.x, sc_arr[1].x, arch_id == 11u),
        cmb_arr[1].x,
        sc_arr[1].x,
        wormhole_arr[1].y
    );
    res.sanctuary_redacted = select(0u, 1u, redacted);
    return res;
}

// Compute-only DP4A correlation between constitutive electrochem state and relativistic metric signature.
fn cos_rel_dp4a_correlation(atom_electro_packed: u32, metric_sig4: vec4<f32>) -> f32 {
    let norm_m = clamp(metric_sig4 * 0.25, vec4<f32>(-1.0), vec4<f32>(1.0));
    let packed_m = pack4x8snorm(norm_m);
    let a0 = extractBits(bitcast<i32>(atom_electro_packed), 0u, 8u);
    let a1 = extractBits(bitcast<i32>(atom_electro_packed), 8u, 8u);
    let a2 = extractBits(bitcast<i32>(atom_electro_packed), 16u, 8u);
    let a3 = extractBits(bitcast<i32>(atom_electro_packed), 24u, 8u);
    let b0 = extractBits(bitcast<i32>(packed_m), 0u, 8u);
    let b1 = extractBits(bitcast<i32>(packed_m), 8u, 8u);
    let b2 = extractBits(bitcast<i32>(packed_m), 16u, 8u);
    let b3 = extractBits(bitcast<i32>(packed_m), 24u, 8u);
    let i8_dot = f32(a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3) * (1.0 / 16129.0);
    let snorm_dot = dot(unpack4x8snorm(atom_electro_packed), norm_m);
    return select(snorm_dot, i8_dot, USE_DP4A);
}

// ============================================================================
// STAGE 1 (@compute @workgroup_size(64, 1, 1)):
// Evaluates all COS-13..24 kernels, performs +1-padded (65-slot) workgroup cooperative
// relativistic Stokes & photon-ring exchange (with Kulisch Two-Sum on H5/A4), and writes Emf64WaveAtom.
// ============================================================================
@compute @workgroup_size(64, 1, 1)
fn cs_cos_relativistic_dispatch(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>
) {
    let out_len = arrayLength(&cos_out_emf);
    if (out_len == 0u) {
        return;
    }

    let is_slot_live = gid.x < out_len;
    let safe_idx = min(gid.x, max(out_len, 1u) - 1u);

    let atom_count = arrayLength(&cos_m64_atoms);
    let emf_count = arrayLength(&cos_incident_emf);
    let has_atom = atom_count > 0u;
    let has_wave = emf_count > 0u;

    var atom_rec: M64ConstitutiveAtom;
    if (has_atom) {
        atom_rec = cos_m64_atoms[min(safe_idx, max(atom_count, 1u) - 1u)];
    }

    var wave_rec: Emf64WaveAtom;
    if (has_wave) {
        wave_rec = cos_incident_emf[min(safe_idx, max(emf_count, 1u) - 1u)];
    } else {
        wave_rec.stokes_i = vec4<f32>(1.10, 1.15, 1.08, 0.96);
    }

    let tx = lid.x & 7u;
    let ty = lid.x >> 3u;
    let p_screen = vec2<f32>((f32(tx) - 3.5) * 0.26, (3.5 - f32(ty)) * 0.26);

    let cam_pos = select(
        cos_u.obs_pos_fov.xyz,
        vec3<f32>(0.0, 2.2, 14.0),
        dot(cos_u.obs_pos_fov.xyz, cos_u.obs_pos_fov.xyz) < 1.0e-5
    );
    let aim_yaw = cos_u.obs_beta_aim.w;
    let aim_target = vec3<f32>(sin(aim_yaw) * 0.5, 0.0, cos(aim_yaw) * 0.5 - 0.5);
    let fwd = safe_normalize3(aim_target - cam_pos, safe_normalize3(-cam_pos, vec3<f32>(0.0, 0.0, -1.0)));
    let right = branchless_camera_right(fwd);
    let up = cross(right, fwd);
    let focal = max(cos_u.obs_pos_fov.w, 0.5);
    let ray_dir_obs = safe_normalize3(fwd * focal + right * p_screen.x + up * p_screen.y, fwd);

    let per_atom = (cos_u.dispatch_flags.w & 1u) != 0u;
    let atom_raw_op = (atom_rec.epistemic_flags >> 16u) & 0xFFu;
    let atom_norm_op = select(atom_raw_op, atom_raw_op - 142u, (atom_raw_op >= 142u) && (atom_raw_op <= 153u)) % 12u;
    let req_raw = cos_u.dispatch_flags.x;
    let req_norm = select(req_raw, req_raw - 142u, (req_raw >= 142u) && (req_raw <= 153u));
    let arch_default = select(req_norm, safe_idx % 12u, req_norm >= 12u);
    let arch_id = select(arch_default, atom_norm_op, per_atom);

    let standpoint_mask = (cos_u.dispatch_flags.z >> 4u) & 7u;
    let lane_f = f32(safe_idx);
    let lambdas_nm = emf_stratified_hero_wavelengths4(
        standpoint_mask,
        vec2<f32>(lane_f, f32(lid.x)),
        cos_u.time_exposure_grade.x * 60.0,
        select(0.0, 0.45, ANVIL_HW_PROFILE >= 3u)
    );

    let eval_rec = cos_rel_evaluate_core(
        p_screen,
        cam_pos,
        ray_dir_obs,
        right,
        up,
        lambdas_nm,
        atom_rec,
        wave_rec,
        has_atom,
        has_wave,
        arch_id
    );

    // Populate +1-padded 65-slot shared-memory tiles (index 64u mirrors lane 63u as conflict-free sentinel).
    let lane_tag = (eval_rec.sanctuary_redacted << 8u) | (arch_id & 31u);
    wg_cos_rad4[lid.x] = eval_rec.rad4;
    wg_cos_stokes4[lid.x] = eval_rec.stokes_quv_dolp;
    wg_cos_metric4[lid.x] = eval_rec.rel_metric4;
    wg_cos_meta[lid.x] = lane_tag;
    if (lid.x == 63u) {
        wg_cos_rad4[64u] = eval_rec.rad4;
        wg_cos_stokes4[64u] = eval_rec.stokes_quv_dolp;
        wg_cos_metric4[64u] = eval_rec.rel_metric4;
        wg_cos_meta[64u] = lane_tag;
    }
    workgroupBarrier();

    var final_rad4 = eval_rec.rad4;
    var final_quv = eval_rec.stokes_quv_dolp.xyz;
    var final_metric4 = eval_rec.rel_metric4;

    if ((ANVIL_HW_PROFILE >= 3u) && (eval_rec.sanctuary_redacted == 0u)) {
        let prev_i = select(0u, lid.x - 1u, lid.x > 0u);
        let next_i = lid.x + 1u;
        let prev_ok = (wg_cos_meta[prev_i] >> 8u) == 0u;
        let next_ok = (wg_cos_meta[next_i] >> 8u) == 0u;
        let w_prev = select(0.0, 0.10, prev_ok);
        let w_next = select(0.0, 0.10, next_ok);
        let w_self = 1.0 - w_prev - w_next;

        if (ENABLE_KULISCH_DETERMINISM || (ANVIL_HW_PROFILE >= 5u)) {
            let t0 = eval_rec.rad4 * w_self;
            let a1 = wg_cos_rad4[prev_i] * w_prev;
            let s1 = t0 + a1;
            let c1 = select((a1 - s1) + t0, (t0 - s1) + a1, abs(t0) >= abs(a1));
            let a2 = wg_cos_rad4[next_i] * w_next;
            let s2 = s1 + a2;
            let c2 = select((a2 - s2) + s1, (s1 - s2) + a2, abs(s1) >= abs(a2));
            final_rad4 = max(s2 + (c1 + c2), vec4<f32>(0.0));
        } else {
            final_rad4 = eval_rec.rad4 * w_self + wg_cos_rad4[prev_i] * w_prev + wg_cos_rad4[next_i] * w_next;
        }

        let coupled_quv = eval_rec.stokes_quv_dolp.xyz * w_self
                        + wg_cos_stokes4[prev_i].xyz * w_prev
                        + wg_cos_stokes4[next_i].xyz * w_next;
        let mean_i = max(dot(final_rad4, vec4<f32>(0.25)), 1.0e-5);
        final_quv = emf_enforce_stokes_passivity(mean_i, coupled_quv);
        final_metric4 = eval_rec.rel_metric4 * w_self
                      + wg_cos_metric4[prev_i] * w_prev
                      + wg_cos_metric4[next_i] * w_next;
    }

    let dp4_corr = cos_rel_dp4a_correlation(atom_rec.electrochem_packed, final_metric4);

    if (is_slot_live) {
        let sink_flux = emf_collapse_ecological_band_flux16(final_rad4, lambdas_nm, 1.0);
        let sink_metric = select(
            final_metric4.x,
            dot(sink_flux.uv_par_nir_lwir_wm2, vec4<f32>(0.25)) * 1.0e-3,
            EMF_OUTPUT_SINK_MODE == 1u
        );
        var out_atom: Emf64WaveAtom;
        out_atom.stokes_i = final_rad4;
        out_atom.stokes_q = vec4<f32>(final_quv.x);
        out_atom.stokes_u = vec4<f32>(final_quv.y);
        out_atom.log_lambda_stokes_v = vec4<f32>(
            log(max(lambdas_nm.x, 1.0)),
            eval_rec.thermal_cmb4.x,
            sink_metric + f32(ASSURANCE_CLASS) * 1.0e-4 + dp4_corr * 1.0e-5,
            final_quv.z
        );
        cos_out_emf[gid.x] = out_atom;
    }
}

// ============================================================================
// STAGE 2 (@vertex): Zero-VBO 3-vertex fullscreen triangle.
// ============================================================================
@vertex
fn vs_cos_relativistic_fullscreen(@builtin(vertex_index) vid: u32) -> CosRelativisticVsOut {
    var vs_out: CosRelativisticVsOut;
    vs_out.pos = vec4<f32>(fullscreen_triangle_ndc(vid), 0.0, 1.0);
    vs_out.uv = fullscreen_triangle_uv(vid);
    return vs_out;
}

// ============================================================================
// STAGE 3 (@fragment): Unconditional fwidth AA + 100% COS-13..24 Lenses + Oklab +
// AgX/ACES/PBR-Neutral + IGN Dithering.
// Never touches var<storage, read_write> or var<workgroup> for H0 WebGL2 GLSL ES 3.00 parity.
// ============================================================================
@fragment
fn fs_cos_relativistic_present(vs_in: CosRelativisticVsOut) -> @location(0) vec4<f32> {
    let res = max(cos_u.resolution_frame_dither.xy, vec2<f32>(1.0));
    let aspect = res.x / res.y;
    let p_screen = vec2<f32>((vs_in.uv.x * 2.0 - 1.0) * aspect, 1.0 - vs_in.uv.y * 2.0);
    let time_s = cos_u.time_exposure_grade.x;

    // Unconditional fragment-only fwidth / dpdx / dpdy analytical AA computed before any branching.
    let radial_r = length(p_screen);
    let fw_r = max(fwidth(radial_r), 1.0e-4);
    let photon_ring_aa = aa_sdf_stroke(radial_r - 0.36, 0.012);
    let lightcone_aa = aa_isoline_rings((0.65 - radial_r) * 8.0, 1.0, 1.35);
    let gw_rings_aa = aa_isoline_rings(radial_r * 7.0 - time_s * 1.2, 1.0, 1.25);
    let metric_grid_aa = aa_pristine_grid2d(p_screen * 4.0, vec2<f32>(0.014, 0.014));
    let hatch_aa = aa_isoline_rings((vs_in.uv.x + vs_in.uv.y) * 44.0, 1.0, 1.25);
    let hud_ring_cov = aa_sdf_coverage(radial_r - 0.94);

    let nebula_grad_s = fbm2d(p_screen * 5.0 + vec2<f32>(time_s * 0.02), 2u);
    let neb_dx = dpdx(nebula_grad_s);
    let neb_dy = dpdy(nebula_grad_s);
    let filament_edge_aa = smoothstep(0.02 - fw_r, 0.02 + fw_r, length(vec2<f32>(neb_dx, neb_dy)) * 12.0);

    // Read-only storage buffer fetches (lower cleanly to RGBA32UI usampler2D on H0 WebGL2).
    let atom_count = arrayLength(&cos_m64_atoms);
    let emf_count = arrayLength(&cos_incident_emf);
    let has_atom = atom_count > 0u;
    let has_wave = emf_count > 0u;
    let tile_idx = u32(clamp(floor(vs_in.uv.x * 12.0), 0.0, 11.0));

    var atom_rec: M64ConstitutiveAtom;
    if (has_atom) {
        atom_rec = cos_m64_atoms[min(tile_idx, max(atom_count, 1u) - 1u)];
    }

    var wave_rec: Emf64WaveAtom;
    if (has_wave) {
        wave_rec = cos_incident_emf[min(tile_idx, max(emf_count, 1u) - 1u)];
    } else {
        wave_rec.stokes_i = vec4<f32>(1.10, 1.15, 1.08, 0.96);
    }

    let cam_pos = select(
        cos_u.obs_pos_fov.xyz,
        vec3<f32>(0.0, 2.2, 14.0),
        dot(cos_u.obs_pos_fov.xyz, cos_u.obs_pos_fov.xyz) < 1.0e-5
    );
    let aim_yaw = cos_u.obs_beta_aim.w;
    let aim_target = vec3<f32>(sin(aim_yaw) * 0.5, 0.0, cos(aim_yaw) * 0.5 - 0.5);
    let fwd = safe_normalize3(aim_target - cam_pos, safe_normalize3(-cam_pos, vec3<f32>(0.0, 0.0, -1.0)));
    let right = branchless_camera_right(fwd);
    let up = cross(right, fwd);
    let focal = max(cos_u.obs_pos_fov.w, 0.5);
    let ray_dir_obs = safe_normalize3(fwd * focal + right * p_screen.x + up * p_screen.y, fwd);

    let req_raw = cos_u.dispatch_flags.x;
    let req_norm = select(req_raw, req_raw - 142u, (req_raw >= 142u) && (req_raw <= 153u));
    let arch_id = select(req_norm, 12u, req_norm >= 12u);
    let lens_mode = select(cos_u.dispatch_flags.y, RENDER_LENS_MODE, RENDER_LENS_MODE != 0u);
    let frame_idx = u32(max(round(cos_u.resolution_frame_dither.z), 0.0));
    let lambdas_nm = emf_stratified_hero_wavelengths4(
        lens_mode,
        vs_in.pos.xy,
        f32(frame_idx & 63u),
        select(0.0, 0.35, ANVIL_HW_PROFILE >= 3u)
    );

    let eval_res = cos_rel_evaluate_core(
        p_screen,
        cam_pos,
        ray_dir_obs,
        right,
        up,
        lambdas_nm,
        atom_rec,
        wave_rec,
        has_atom,
        has_wave,
        arch_id
    );

    var wave_samp: EmfWaveSample;
    wave_samp.radiance4 = eval_res.rad4;
    wave_samp.stokes_quv = eval_res.stokes_quv_dolp.xyz;
    wave_samp.kelvin_hint = eval_res.thermal_cmb4.x;
    wave_samp.band_mask = EMF_BAND_ALL_BIOPHYSICAL;
    wave_samp.source_class = EMF_SRC_CONSTITUTIVE_BIOPHYSICAL;

    let photopic_rgb = emf_collapse_tristimulus_rgba16f(eval_res.rad4, lambdas_nm, vec4<f32>(1.0)).xyz;
    var scene_rgb = photopic_rgb;

    if (lens_mode == 1u) {
        // COS-19: SR Doppler boost factor D_tot & Liouville blueshift/redshift lens
        let d_t = clamp((log2(max(eval_res.rel_metric4.x, 0.125)) + 1.5) / 3.5, 0.0, 1.0);
        let doppler_col = oklab_mix_linear(vec3<f32>(0.94, 0.22, 0.08), vec3<f32>(0.18, 0.62, 1.00), d_t);
        scene_rgb = mix(photopic_rgb * 0.35, doppler_col, 0.65);
    } else if (lens_mode == 2u) {
        // COS-24 / Accretion LWIR Thermal Equilibrium Ironbow Lens
        let t_norm = clamp((eval_res.thermal_cmb4.z - 180.0) / 320.0 + (eval_res.thermal_cmb4.x - 1000.0) * 1.0e-4, 0.0, 1.0);
        scene_rgb = emf_thermal_ironbow_linear(t_norm);
    } else if (lens_mode == 3u) {
        // COS-14 / COS-16 / COS-23 Stokes Polarimetric Lens
        scene_rgb = emf_project_standpoint_linear_srgb(
            wave_samp,
            lambdas_nm,
            EMF_STANDPOINT_STOKES_POLARIMETRIC,
            hatch_aa
        );
    } else if (lens_mode == 4u) {
        // COS-16 / COS-17 / COS-18 Relativistic Geodesic, Wormhole Flare & GW Quadrupole Strain Lens
        let res_t = clamp(eval_res.rel_metric4.z * 5.0e3 + eval_res.rel_metric4.w * 24.0, 0.0, 1.0);
        let metric_col = oklab_mix_linear(vec3<f32>(0.08, 0.78, 0.56), vec3<f32>(0.98, 0.36, 0.12), res_t);
        scene_rgb = mix(photopic_rgb * 0.40 + metric_col * 0.45 * metric_grid_aa, vec3<f32>(0.24, 0.68, 1.0), photon_ring_aa * 0.72 + gw_rings_aa * 0.22);
    } else if (lens_mode == 5u) {
        // COS-20 / COS-22 Minkowski Causal Lightcone & Cosmic Web Morse Topology Lens
        let causal_t = clamp(0.5 - 0.5 * eval_res.cosmos_diag4.y, 0.0, 1.0);
        let morse_t = clamp(eval_res.cosmos_diag4.w * 0.333333, 0.0, 1.0);
        let causal_col = oklab_mix_linear(vec3<f32>(0.78, 0.18, 0.24), vec3<f32>(0.12, 0.88, 0.74), causal_t);
        scene_rgb = mix(causal_col, vec3<f32>(0.28, 0.64, 1.0) * morse_t, 0.35) * (0.45 + 0.55 * lightcone_aa);
    } else if (lens_mode == 6u) {
        // COS-23 CMB HEALPix Sachs-Wolfe Temperature Anisotropy Lens
        let cmb_t = clamp((eval_res.thermal_cmb4.y - 2.72548) * 180.0 * 0.5 + 0.5, 0.0, 1.0);
        scene_rgb = oklab_mix_linear(vec3<f32>(0.08, 0.26, 0.92), vec3<f32>(0.98, 0.58, 0.12), cmb_t);
    } else if (lens_mode >= 7u) {
        // Schema-134 Spectral Audit Lens
        scene_rgb = emf_project_standpoint_linear_srgb(
            wave_samp,
            lambdas_nm,
            EMF_STANDPOINT_SCHEMA134_AUDIT,
            hatch_aa
        );
    }

    // Subtle analytical AA metric grid & caustic accent
    let caustic_accent = vec3<f32>(0.03, 0.06, 0.10) * (photon_ring_aa * 0.35 + filament_edge_aa * 0.15);
    let outer_grid = vec3<f32>(0.012, 0.020, 0.032) * metric_grid_aa * (1.0 - hud_ring_cov) * 0.25;
    let composited = scene_rgb + caustic_accent + outer_grid;
    let safe_scene = select(composited, vec3<f32>(0.045), eval_res.sanctuary_redacted != 0u);

    let graded = grade_oklab_perceptual(
        safe_scene,
        cos_u.time_exposure_grade.y,
        cos_u.time_exposure_grade.z,
        cos_u.time_exposure_grade.w
    );
    let curve_id = cos_u.dispatch_flags.z & 3u;
    let mapped = cos_rel_tonemap_curve(graded, curve_id, 0.0);
    let encode_srgb = (COLOR_OUTPUT_ENCODING == 0u) || (COLOR_OUTPUT_ENCODING == 2u);
    let encoded = select(mapped, linear_to_srgb_exact(mapped), encode_srgb);

    let dither_tri = cos_rel_ign_dither_triangle(vs_in.pos.xy, frame_idx);
    let dither_amp = cos_u.resolution_frame_dither.w / 255.0;
    let dither_rgb = vec3<f32>(dither_tri, -dither_tri * 0.85, dither_tri * 0.92) * dither_amp;
    return vec4<f32>(clamp(encoded + dither_rgb, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
