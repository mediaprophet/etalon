// Reference Forged Kernel: COS-16 (Kerr-Newman Adaptive RK4 Null-Geodesic) + COS-19 (Relativistic Aberration & Log-Spectral EMF-4 Doppler)
// Standard: STD-ETALON-WESL-SOTA-2026-12-12
// Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.

import etalon::anvil::overrides::{
    ANVIL_HW_PROFILE,
    ENABLE_SPECTRAL_STOKES_EMF,
    MAX_VOLUMETRIC_STEPS,
    RENDER_LENS_MODE,
    COLOR_OUTPUT_ENCODING
};
import etalon::std::containers::{Emf64WaveAtom};
import etalon::std::math::{
    safe_normalize3,
    branchless_camera_right,
    fullscreen_triangle_ndc,
    fullscreen_triangle_uv
};
import etalon::std::noise::{fbm2d, hash22_unit};
import etalon::std::color::{grade_oklab_perceptual, master_display_output};
import etalon::std::sdf_aa::{aa_isoline_rings, aa_sdf_stroke};
import etalon::std::emf_core::{
    EMF_BAND_ALL_BIOPHYSICAL,
    EMF_SRC_CONSTITUTIVE_BIOPHYSICAL,
    emf_stratified_hero_wavelengths4,
    emf_enforce_stokes_passivity
};
import etalon::std::emf_shifts::{emf_planck_spectral_radiance4, emf_atmosphere_rayleigh_beta4};
import etalon::std::emf_observer::{
    EmfWaveSample,
    emf_project_standpoint_linear_srgb,
    emf_collapse_tristimulus_rgba16f
};

override MAX_KERR_GEODESIC_STEPS: u32 = 256u;

// 112-byte 16-byte-aligned relativistic Kerr parameter block (zero unpadded vec3 traps)
struct KerrRelativisticParams {
    mass_rg: f32,
    spin_a: f32,
    disk_inner_r: f32,
    disk_outer_r: f32,
    disk_temp_k: f32,
    time_s: f32,
    obs_lorentz_gamma: f32,
    fov_scale: f32,
    obs_pos_rg: vec4<f32>,
    obs_beta_vec: vec4<f32>,
    cam_aim_exposure: vec4<f32>,
    resolution_frame: vec4<f32>,
    flags_tonemap: vec4<u32>,
};

struct Cos16VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

struct KerrDiskCrossing {
    emit4: vec4<f32>,
    stokes_quv_alpha: vec4<f32>,
    temp_obs_k: f32,
};

struct KerrTraceResult {
    radiance4: vec4<f32>,
    stokes_quv: vec3<f32>,
    peak_temp_k: f32,
    min_radius_rg: f32,
    null_residual: f32,
    transmittance: f32,
    d_obs_sr: f32,
};

@group(0) @binding(0) var<uniform> kerr: KerrRelativisticParams;
@group(0) @binding(1) var<storage, read_write> kerr_wave_out: array<Emf64WaveAtom>;

// +1-padded 8x8 workgroup shared-memory tiles (stride = 8 + 1 = 9 -> 72 entries)
const COS16_TILE_STRIDE: u32 = 9u;
var<workgroup> cos16_tile_rad4: array<vec4<f32>, 72>;
var<workgroup> cos16_tile_quv: array<vec4<f32>, 72>;

// COS-19: Special-Relativistic Lorentz Ray Aberration & Observer Doppler Factor D_sr = 1 / [gamma * (1 - beta . n_obs)]
fn apply_lorentz_aberration(ray_dir_obs: vec3<f32>) -> vec4<f32> {
    let n_obs = safe_normalize3(ray_dir_obs, vec3<f32>(0.0, 0.0, -1.0));
    let beta_raw = kerr.obs_beta_vec.xyz;
    let beta2_raw = dot(beta_raw, beta_raw);
    let beta_clamped = select(
        beta_raw,
        beta_raw * (0.995 * inverseSqrt(max(beta2_raw, 1.0e-12))),
        beta2_raw > 0.990025
    );
    let beta2 = dot(beta_clamped, beta_clamped);
    let gamma_phys = inverseSqrt(max(1.0 - beta2, 1.0e-4));
    let gamma = max(kerr.obs_lorentz_gamma, gamma_phys);

    let b_dot_n = dot(beta_clamped, n_obs);
    let d_sr = 1.0 / max(gamma * (1.0 - b_dot_n), 1.0e-4);
    let gamma_coeff = select(0.5, (gamma - 1.0) / max(beta2, 1.0e-8), beta2 > 1.0e-7);
    let coeff = gamma_coeff * b_dot_n - gamma;
    let ray_bary = safe_normalize3((n_obs + beta_clamped * coeff) * d_sr, n_obs);
    return vec4<f32>(ray_bary, d_sr);
}

// COS-19: Log-Spectral EMF-4 Doppler Shift conserving Liouville invariant I_nu / nu^3 = const (D^3 boost)
fn evaluate_log_spectral_doppler_emf4(
    lambdas_obs_nm: vec4<f32>,
    temp_emit_k: f32,
    d_tot: f32,
    ref_temp_k: f32
) -> vec4<f32> {
    let d_safe = clamp(d_tot, 0.05, 16.0);
    let wl_obs_um = max(lambdas_obs_nm * 1.0e-3, vec4<f32>(0.08));

    // Exact log-wavelength translation: ln(lambda_emit) = ln(lambda_obs) + ln(D_tot)
    let log_wl_emit_um = log(wl_obs_um) + vec4<f32>(log(d_safe));
    let wl_emit_um = exp(log_wl_emit_um);

    let hc_k_um = 14387.77;
    let x_emit = clamp(vec4<f32>(hc_k_um) / (wl_emit_um * max(temp_emit_k, 50.0)), vec4<f32>(0.08), vec4<f32>(58.0));
    let x_ref = clamp(vec4<f32>(hc_k_um) / (wl_obs_um * max(ref_temp_k, 50.0)), vec4<f32>(0.08), vec4<f32>(58.0));

    let num = exp(x_ref) - vec4<f32>(1.0);
    let den = max(exp(x_emit) - vec4<f32>(1.0), vec4<f32>(1.0e-5));
    let ratio_wl3 = pow(wl_emit_um / wl_obs_um, vec4<f32>(3.0));
    let i_nu_emit = (num / den) / max(ratio_wl3, vec4<f32>(1.0e-6));

    // Liouville invariant: I_nu_obs = D_tot^3 * I_nu_emit (cancels D^3 in ratio_wl3 while shifting T_eff -> D * T_emit)
    let d3 = d_safe * d_safe * d_safe;
    let active_mask = step(x_emit, vec4<f32>(56.0));
    return max(i_nu_emit * d3 * active_mask, vec4<f32>(0.0));
}

// Boyer-Lindquist oblate spheroidal radius r from Cartesian Kerr-Schild coordinates (spin axis +Y)
fn kerr_boyer_lindquist_radius(pos: vec3<f32>, spin_a_rg: f32) -> f32 {
    let a2 = spin_a_rg * spin_a_rg;
    let r2_euclid = dot(pos, pos);
    let u = r2_euclid - a2;
    let disc = sqrt(max(u * u + 4.0 * a2 * pos.y * pos.y, 0.0));
    return sqrt(max(0.5 * (u + disc), 1.0e-6));
}

// General-Relativistic photon deflection + Lense-Thirring frame-dragging geodesic acceleration
fn kerr_geodesic_accel(pos: vec3<f32>, dir: vec3<f32>, m_rg: f32, spin_a: f32) -> vec3<f32> {
    let r_bl = max(kerr_boyer_lindquist_radius(pos, spin_a * m_rg), 0.45 * m_rg);
    let r2 = r_bl * r_bl;
    let r4 = r2 * r2;
    let h_ang = cross(pos, dir);
    let h2 = dot(h_ang, h_ang);
    // -3 M h^2 x / r^5 places Schwarzschild photon sphere at r = 3 M = 1.5 r_s (b_crit = 3*sqrt(3)*M)
    let accel_gr = -3.0 * h2 * m_rg * pos / (r4 * r_bl);
    let spin_vec = vec3<f32>(0.0, spin_a * m_rg * m_rg, 0.0);
    let accel_lt = 2.0 * cross(dir, cross(spin_vec, pos)) / r4;
    return accel_gr + accel_lt;
}

// Background lensed blackbody starfield & interstellar dust nebula
fn kerr_background_emf4(dir: vec3<f32>, lambdas_nm: vec4<f32>) -> vec4<f32> {
    let sph = vec2<f32>(atan2(dir.z, dir.x + 1.0e-6), asin(clamp(dir.y, -0.999, 0.999)));
    let grid = sph * 46.0;
    let cell = floor(grid);
    let f = fract(grid) - vec2<f32>(0.5);
    let h = hash22_unit(cell);
    let offset = (h - vec2<f32>(0.5)) * 0.65;
    let d = length(f - offset);
    let star_lum = exp(-d * d * 210.0) * smoothstep(0.74, 0.99, h.x);
    let star_temp = mix(3800.0, 12000.0, h.y);
    let star_rad4 = emf_planck_spectral_radiance4(lambdas_nm, star_temp, 5800.0) * star_lum * 2.1;

    let nebula = fbm2d(sph * 2.6, 3u);
    let blue_scatter4 = emf_atmosphere_rayleigh_beta4(lambdas_nm) * 0.032 * smoothstep(-0.2, 0.55, nebula);
    let warm_dust4 = emf_planck_spectral_radiance4(lambdas_nm, 2900.0, 5800.0) * 0.048 * smoothstep(0.15, 0.72, -nebula);
    return blue_scatter4 + warm_dust4 + star_rad4;
}

// Evaluates Novikov-Thorne disk crossing radiance + toroidal/spiral magnetic Stokes [Q, U, V]
fn kerr_eval_disk_crossing(
    hit_p: vec3<f32>,
    ray_dir: vec3<f32>,
    m_rg: f32,
    spin_a: f32,
    r_isco: f32,
    r_outer: f32,
    d_obs_sr: f32,
    lambdas_obs_nm: vec4<f32>,
    cam_right: vec3<f32>,
    cam_up: vec3<f32>
) -> KerrDiskCrossing {
    let r_disk = length(hit_p.xz);
    let r_norm = r_disk / m_rg;
    let phi = atan2(hit_p.z, hit_p.x + 1.0e-6);
    let omega_k = 1.0 / (pow(max(r_norm, 1.1), 1.5) + spin_a);
    let spiral_uv = vec2<f32>(
        log(max(r_norm, 1.0)) * 6.5,
        phi * 2.0 - kerr.time_s * omega_k * 8.5 - 4.2 / max(r_norm * 0.38, 0.5)
    );
    let ring_streaks = 0.72 + 0.28 * sin(r_norm * 4.8 + fbm2d(spiral_uv, 2u) * 3.2);
    let turb = (0.55 + 0.45 * fbm2d(spiral_uv * 1.4, 3u)) * ring_streaks;
    let radial_env = smoothstep(r_isco, r_isco + 0.65 * m_rg, r_disk)
                   * (1.0 - smoothstep(r_outer - 4.0 * m_rg, r_outer, r_disk));

    let v_orb = clamp(0.72 / sqrt(max(r_norm - 0.8, 0.55)), 0.0, 0.82);
    let tangent = safe_normalize3(vec3<f32>(-hit_p.z, 0.0, hit_p.x), vec3<f32>(1.0, 0.0, 0.0));
    let radial_out = safe_normalize3(vec3<f32>(hit_p.x, 0.0, hit_p.z), vec3<f32>(0.0, 0.0, 1.0));
    let gamma_orb = inverseSqrt(max(1.0 - v_orb * v_orb, 0.10));
    let grav_z = sqrt(clamp(1.0 - 2.0 / max(r_norm, 2.04), 0.04, 1.0));
    let d_tot = (grav_z / max(gamma_orb * (1.0 + v_orb * dot(tangent, ray_dir)), 0.18)) * d_obs_sr;

    // Novikov-Thorne radial temperature profile T(r) ~ r^(-3/4) * (1 - sqrt(r_isco / r))^(1/4)
    let f_nt = pow(max(1.0 - sqrt(r_isco / max(r_disk + 0.25 * m_rg, r_isco + 0.02 * m_rg)), 0.02), 0.25);
    let base_temp = max(kerr.disk_temp_k, 1800.0);
    let temp_k = base_temp * pow(max(r_norm / max(r_isco / m_rg, 1.0), 1.0), -0.75) * f_nt * (0.86 + 0.28 * turb);

    // Combine relativistic plasma continuum with cool outer dust-torus thermal tail for LWIR standpoint
    let w_lwir = smoothstep(vec4<f32>(4800.0), vec4<f32>(7500.0), lambdas_obs_nm);
    let plasma_emf4 = evaluate_log_spectral_doppler_emf4(lambdas_obs_nm, temp_k, d_tot, 5800.0);
    let dust_k = mix(1150.0, 315.0, clamp((r_disk - r_isco) / max(r_outer - r_isco, m_rg), 0.0, 1.0));
    let lwir_dust4 = evaluate_log_spectral_doppler_emf4(lambdas_obs_nm, dust_k, clamp(d_tot, 0.5, 2.0), 340.0) * 1.45;
    let emit4 = mix(plasma_emf4, lwir_dust4, w_lwir) * radial_env * turb * 2.15;
    let step_alpha = clamp(radial_env * (0.55 + 0.45 * turb) * 0.88, 0.0, 0.94);

    // Toroidal + pitch-spiral magnetic field synchrotron Stokes [Q, U, V] polarization
    let b_field = safe_normalize3(tangent * 0.88 - radial_out * 0.47, tangent);
    let e_pol = cross(b_field, ray_dir);
    let pol_ang = atan2(dot(e_pol, cam_up), dot(e_pol, cam_right) + 1.0e-6) + (0.65 * spin_a) / max(r_norm * 0.5, 1.0);
    let emit_i = max(dot(emit4, vec4<f32>(0.25)), 1.0e-6);
    let sync_dolp = 0.68 * radial_env;
    let raw_quv = vec3<f32>(
        cos(2.0 * pol_ang) * sync_dolp * emit_i,
        sin(2.0 * pol_ang) * sync_dolp * emit_i,
        0.14 * spin_a * emit_i / max(r_norm * 0.45, 1.0)
    );
    let safe_quv = emf_enforce_stokes_passivity(emit_i, raw_quv);

    var out: KerrDiskCrossing;
    out.emit4 = emit4;
    out.stokes_quv_alpha = vec4<f32>(safe_quv, step_alpha);
    out.temp_obs_k = temp_k * d_tot;
    return out;
}

// COS-16: Adaptive RK4 Kerr Null-Geodesic Integrator (H5..H1) + Beloborodov Analytical Bending (H0)
fn trace_kerr_accretion_spectral(
    cam_pos_rg: vec3<f32>,
    ray_dir_obs: vec3<f32>,
    lambdas_obs_nm: vec4<f32>,
    cam_right: vec3<f32>,
    cam_up: vec3<f32>
) -> KerrTraceResult {
    let aberrated = apply_lorentz_aberration(ray_dir_obs);
    var dir = aberrated.xyz;
    let d_obs_sr = aberrated.w;

    let m_rg = max(kerr.mass_rg, 1.0e-3);
    let spin_a = clamp(kerr.spin_a, -0.998, 0.998);
    let r_plus = m_rg * (1.0 + sqrt(max(1.0 - spin_a * spin_a, 0.0)));
    let r_isco = max(select(mix(6.0, 1.45, max(spin_a, 0.0)), kerr.disk_inner_r, kerr.disk_inner_r > 0.1), 1.05) * m_rg;
    let r_outer = max(kerr.disk_outer_r * m_rg, r_isco + 2.0 * m_rg);

    var accum_rad4 = vec4<f32>(0.0);
    var accum_quv = vec3<f32>(0.0);
    var transmittance = 1.0;
    var min_r = length(cam_pos_rg);
    var max_null_res = 0.0;
    var peak_temp_k = 2.725;

    if (ANVIL_HW_PROFILE >= 1u) {
        // Tier-scaled adaptive RK4 step budget (H5: up to 512, H4: 192, H3: 96, H2/H1: 36)
        var max_steps: u32 = 36u;
        var step_scale: f32 = 0.28;
        var ds_min: f32 = 0.055 * m_rg;
        if (ANVIL_HW_PROFILE >= 5u) {
            max_steps = min(max(MAX_KERR_GEODESIC_STEPS, 256u), 512u);
            step_scale = 0.045;
            ds_min = 0.012 * m_rg;
        } else if (ANVIL_HW_PROFILE == 4u) {
            max_steps = min(max(MAX_KERR_GEODESIC_STEPS, MAX_VOLUMETRIC_STEPS), 192u);
            step_scale = 0.085;
            ds_min = 0.022 * m_rg;
        } else if (ANVIL_HW_PROFILE == 3u) {
            max_steps = 96u;
            step_scale = 0.145;
            ds_min = 0.035 * m_rg;
        }

        var pos = cam_pos_rg;
        let escape_r = max(120.0 * m_rg, length(cam_pos_rg) * 2.5);

        for (var step_i: u32 = 0u; step_i < max_steps; step_i = step_i + 1u) {
            let r_bl = kerr_boyer_lindquist_radius(pos, spin_a * m_rg);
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

            // 4th-order Runge-Kutta (RK4) integration of curved Kerr null geodesic
            let k1_x = dir;
            let k1_v = kerr_geodesic_accel(pos, dir, m_rg, spin_a);

            let d2 = safe_normalize3(dir + 0.5 * ds * k1_v, dir);
            let k2_x = d2;
            let k2_v = kerr_geodesic_accel(pos + 0.5 * ds * k1_x, d2, m_rg, spin_a);

            let d3 = safe_normalize3(dir + 0.5 * ds * k2_v, dir);
            let k3_x = d3;
            let k3_v = kerr_geodesic_accel(pos + 0.5 * ds * k2_x, d3, m_rg, spin_a);

            let d4 = safe_normalize3(dir + ds * k3_v, dir);
            let k4_x = d4;
            let k4_v = kerr_geodesic_accel(pos + ds * k3_x, d4, m_rg, spin_a);

            let next_pos = pos + (ds / 6.0) * (k1_x + 2.0 * k2_x + 2.0 * k3_x + k4_x);
            let next_dir_raw = dir + (ds / 6.0) * (k1_v + 2.0 * k2_v + 2.0 * k3_v + k4_v);
            max_null_res = max(max_null_res, abs(dot(next_dir_raw, next_dir_raw) - 1.0));
            dir = safe_normalize3(next_dir_raw, dir);

            // Equatorial Novikov-Thorne accretion disk crossing check (y = 0 plane)
            if ((prev_pos.y * next_pos.y) <= 0.0) {
                let frac = abs(prev_pos.y) / max(abs(prev_pos.y) + abs(next_pos.y), 1.0e-5);
                let hit_p = mix(prev_pos, next_pos, frac);
                let r_disk = length(hit_p.xz);
                if (r_disk >= r_isco && r_disk <= r_outer) {
                    let disk_eval = kerr_eval_disk_crossing(
                        hit_p,
                        dir,
                        m_rg,
                        spin_a,
                        r_isco,
                        r_outer,
                        d_obs_sr,
                        lambdas_obs_nm,
                        cam_right,
                        cam_up
                    );
                    let emit4 = disk_eval.emit4;
                    let quv_a = disk_eval.stokes_quv_alpha;
                    accum_rad4 += transmittance * emit4;
                    accum_quv += transmittance * quv_a.xyz;
                    transmittance *= (1.0 - quv_a.w);
                    peak_temp_k = max(peak_temp_k, disk_eval.temp_obs_k);
                }
            }
            pos = next_pos;
        }

        // Photon-ring asymptotic caustic enhancement around critical photon sphere r_ph ~ 1.5 r_s
        let r_photon = r_plus * 1.48;
        let ring_glow = exp(-abs(min_r - r_photon) * (14.0 / m_rg)) * smoothstep(r_plus * 1.01, r_photon, min_r);
        let ring_emf4 = evaluate_log_spectral_doppler_emf4(lambdas_obs_nm, max(kerr.disk_temp_k * 0.85, 4200.0), d_obs_sr, 5800.0) * ring_glow * 1.45;
        let ring_i = dot(ring_emf4, vec4<f32>(0.25));
        let ring_az = atan2(dot(dir, cam_up), dot(dir, cam_right) + 1.0e-6) + 1.05;
        accum_rad4 += ring_emf4;
        accum_quv += vec3<f32>(cos(2.0 * ring_az), sin(2.0 * ring_az), 0.16 * spin_a) * (ring_i * 0.72);
    } else {
        // H0 Browser WASM / WebGL2 Baseline: Single-pass Beloborodov (2002) Analytical Light-Bending Formula
        let b_vec = cam_pos_rg - dir * dot(cam_pos_rg, dir);
        let b_impact = length(b_vec);
        let az_vec = safe_normalize3(cross(vec3<f32>(0.0, 1.0, 0.0), cam_pos_rg), vec3<f32>(1.0, 0.0, 0.0));
        let b_crit = 5.1961524 * m_rg * (1.0 - 0.16 * spin_a * dot(az_vec, dir));
        min_r = b_impact;

        if (b_impact < b_crit) {
            transmittance = 0.0;
        } else {
            // Beloborodov relation: 1 - cos(alpha) = (1 - cos(psi)) * (1 - r_s / R)
            let t_plane = -cam_pos_rg.y / select(dir.y, -1.0e-4, abs(dir.y) < 1.0e-4);
            let plane_hit = cam_pos_rg + dir * clamp(t_plane, 0.1 * m_rg, 4.0 * r_outer);
            let r_plane = max(length(plane_hit.xz), b_impact * 0.82);
            let cos_psi = clamp(dot(safe_normalize3(plane_hit, vec3<f32>(1.0, 0.0, 0.0)), safe_normalize3(cam_pos_rg, vec3<f32>(0.0, 0.0, 1.0))), -0.99, 0.99);
            let rs_over_r = clamp((2.0 * m_rg) / max(r_plane, 2.2 * m_rg), 0.0, 0.85);
            let bend_cos = 1.0 - (1.0 - cos_psi) / max(1.0 - rs_over_r, 0.15);
            let r_beloborodov = max(b_impact / max(sqrt(max(1.0 - bend_cos * bend_cos * 0.25, 0.15)), 0.25), r_isco);

            if (r_beloborodov >= r_isco && r_beloborodov <= r_outer && t_plane > 0.0) {
                let hit_p = safe_normalize3(vec3<f32>(plane_hit.x, 0.0, plane_hit.z), vec3<f32>(1.0, 0.0, 0.0)) * r_beloborodov;
                let disk_eval = kerr_eval_disk_crossing(
                    hit_p,
                    dir,
                    m_rg,
                    spin_a,
                    r_isco,
                    r_outer,
                    d_obs_sr,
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
            let ring_rad4 = evaluate_log_spectral_doppler_emf4(lambdas_obs_nm, max(kerr.disk_temp_k * 0.8, 4400.0), d_obs_sr, 5800.0) * ring_boost;
            accum_rad4 += ring_rad4;
        }
    }

    accum_rad4 += transmittance * kerr_background_emf4(dir, lambdas_obs_nm);
    let total_i = max(dot(accum_rad4, vec4<f32>(0.25)), 1.0e-6);
    let passive_quv = emf_enforce_stokes_passivity(total_i, accum_quv);

    var res: KerrTraceResult;
    res.radiance4 = max(accum_rad4, vec4<f32>(0.0));
    res.stokes_quv = select(vec3<f32>(passive_quv.xy, 0.0), passive_quv, ENABLE_SPECTRAL_STOKES_EMF || (ANVIL_HW_PROFILE >= 4u));
    res.peak_temp_k = peak_temp_k;
    res.min_radius_rg = min_r;
    res.null_residual = max_null_res;
    res.transmittance = transmittance;
    res.d_obs_sr = d_obs_sr;
    return res;
}

// Canonical 2-argument COS-16 + COS-19 entry helper returning linear RGB + opacity
fn trace_kerr_accretion_system(cam_pos_rg: vec3<f32>, ray_dir_obs: vec3<f32>) -> vec4<f32> {
    let lambdas_nm = vec4<f32>(450.0, 550.0, 650.0, 740.0);
    let fwd = safe_normalize3(kerr.cam_aim_exposure.xyz - cam_pos_rg, vec3<f32>(0.0, 0.0, -1.0));
    let right = branchless_camera_right(fwd);
    let up = cross(right, fwd);
    let traced = trace_kerr_accretion_spectral(cam_pos_rg, ray_dir_obs, lambdas_nm, right, up);
    let tristim = emf_collapse_tristimulus_rgba16f(traced.radiance4, lambdas_nm, vec4<f32>(1.0));
    return vec4<f32>(tristim.xyz, clamp(1.0 - traced.transmittance, 0.0, 1.0));
}

@compute @workgroup_size(8, 8, 1)
fn cs_cos16_kerr_raymarch(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>
) {
    let out_count = arrayLength(&kerr_wave_out);
    if (out_count == 0u) {
        return;
    }

    let w = max(kerr.flags_tonemap.z, 1u);
    let h = max(kerr.flags_tonemap.w, 1u);
    let is_active = (gid.x < w) && (gid.y < h) && ((gid.y * w + gid.x) < out_count);
    let px = min(gid.x, w - 1u);
    let py = min(gid.y, h - 1u);
    let pixel_xy = vec2<f32>(f32(px) + 0.5, f32(py) + 0.5);
    let res = vec2<f32>(f32(w), f32(h));
    let uv = pixel_xy / res;
    let aspect = res.x / res.y;
    let screen = vec2<f32>((uv.x * 2.0 - 1.0) * aspect, 1.0 - uv.y * 2.0);

    let cam_pos = select(
        kerr.obs_pos_rg.xyz,
        vec3<f32>(0.0, 2.2, 14.0),
        dot(kerr.obs_pos_rg.xyz, kerr.obs_pos_rg.xyz) < 1.0e-5
    );
    let fwd = safe_normalize3(kerr.cam_aim_exposure.xyz - cam_pos, safe_normalize3(-cam_pos, vec3<f32>(0.0, 0.0, -1.0)));
    let right = branchless_camera_right(fwd);
    let up = cross(right, fwd);
    let focal = max(kerr.fov_scale, 0.5);
    let ray_dir_obs = safe_normalize3(fwd * focal + right * screen.x + up * screen.y, fwd);

    let lambdas_nm = emf_stratified_hero_wavelengths4(kerr.flags_tonemap.y, pixel_xy, kerr.time_s * 60.0, 0.0);
    let traced = trace_kerr_accretion_spectral(cam_pos, ray_dir_obs, lambdas_nm, right, up);

    // Store spectral radiance and Stokes into +1-padded 8x8 workgroup tile (stride = 9u)
    let tile_idx = lid.y * COS16_TILE_STRIDE + lid.x;
    cos16_tile_rad4[tile_idx] = traced.radiance4;
    cos16_tile_quv[tile_idx] = vec4<f32>(traced.stokes_quv, traced.null_residual);
    workgroupBarrier();

    var final_rad4 = traced.radiance4;
    var final_quv = traced.stokes_quv;
    if (ANVIL_HW_PROFILE >= 4u) {
        let lx0 = select(0u, lid.x - 1u, lid.x > 0u);
        let lx1 = min(lid.x + 1u, 7u);
        let ly0 = select(0u, lid.y - 1u, lid.y > 0u);
        let ly1 = min(lid.y + 1u, 7u);
        let nbr_avg = 0.25 * (
            cos16_tile_rad4[lid.y * COS16_TILE_STRIDE + lx0] +
            cos16_tile_rad4[lid.y * COS16_TILE_STRIDE + lx1] +
            cos16_tile_rad4[ly0 * COS16_TILE_STRIDE + lid.x] +
            cos16_tile_rad4[ly1 * COS16_TILE_STRIDE + lid.x]
        );
        let nbr_quv = 0.25 * (
            cos16_tile_quv[lid.y * COS16_TILE_STRIDE + lx0].xyz +
            cos16_tile_quv[lid.y * COS16_TILE_STRIDE + lx1].xyz +
            cos16_tile_quv[ly0 * COS16_TILE_STRIDE + lid.x].xyz +
            cos16_tile_quv[ly1 * COS16_TILE_STRIDE + lid.x].xyz
        );
        // Subtle energy-conserving photon-ring caustic anti-flicker blend across tile neighbors
        final_rad4 = mix(traced.radiance4, nbr_avg, 0.08);
        let final_i = max(dot(final_rad4, vec4<f32>(0.25)), 1.0e-6);
        final_quv = emf_enforce_stokes_passivity(final_i, mix(traced.stokes_quv, nbr_quv, 0.08));
    }

    if (is_active) {
        let out_idx = gid.y * w + gid.x;
        var out_atom: Emf64WaveAtom;
        out_atom.stokes_i = final_rad4;
        out_atom.stokes_q = vec4<f32>(final_quv.x);
        out_atom.stokes_u = vec4<f32>(final_quv.y);
        out_atom.log_lambda_stokes_v = vec4<f32>(
            log(max(lambdas_nm.x, 1.0)),
            0.145,
            traced.d_obs_sr,
            final_quv.z
        );
        kerr_wave_out[out_idx] = out_atom;
    }
}

@vertex
fn vs_cos16_fullscreen(@builtin(vertex_index) vid: u32) -> Cos16VsOut {
    var out: Cos16VsOut;
    out.pos = vec4<f32>(fullscreen_triangle_ndc(vid), 0.0, 1.0);
    out.uv = fullscreen_triangle_uv(vid);
    return out;
}

@fragment
fn fs_cos16_kerr(in: Cos16VsOut) -> @location(0) vec4<f32> {
    let res = max(kerr.resolution_frame.xy, vec2<f32>(1.0));
    let aspect = res.x / res.y;
    let screen = vec2<f32>((in.uv.x * 2.0 - 1.0) * aspect, 1.0 - in.uv.y * 2.0);
    let standpoint = kerr.flags_tonemap.y;
    let lambdas_nm = emf_stratified_hero_wavelengths4(standpoint, in.pos.xy, kerr.time_s * 60.0, 0.0);

    // Unconditional fwidth AA diagnostic contours computed before any branch
    let fail_hatch = aa_isoline_rings((in.uv.x + in.uv.y) * 48.0, 1.0, 1.35);
    let radial_screen_r = length(screen);
    let metric_grid_aa = aa_isoline_rings(radial_screen_r * 6.0, 1.0, 1.15);

    let cam_pos = select(
        kerr.obs_pos_rg.xyz,
        vec3<f32>(0.0, 2.2, 14.0),
        dot(kerr.obs_pos_rg.xyz, kerr.obs_pos_rg.xyz) < 1.0e-5
    );
    let fwd = safe_normalize3(kerr.cam_aim_exposure.xyz - cam_pos, safe_normalize3(-cam_pos, vec3<f32>(0.0, 0.0, -1.0)));
    let right = branchless_camera_right(fwd);
    let up = cross(right, fwd);
    let focal = max(kerr.fov_scale, 0.5);
    let ray_dir_obs = safe_normalize3(fwd * focal + right * screen.x + up * screen.y, fwd);

    let traced = trace_kerr_accretion_spectral(cam_pos, ray_dir_obs, lambdas_nm, right, up);
    let photon_ring_aa = aa_sdf_stroke(traced.min_radius_rg - max(kerr.mass_rg, 1.0e-3) * 2.95, 0.14);

    var sample: EmfWaveSample;
    sample.radiance4 = traced.radiance4;
    sample.stokes_quv = traced.stokes_quv;
    sample.kelvin_hint = traced.peak_temp_k;
    sample.band_mask = EMF_BAND_ALL_BIOPHYSICAL;
    sample.source_class = EMF_SRC_CONSTITUTIVE_BIOPHYSICAL;

    var scene_rgb = emf_project_standpoint_linear_srgb(sample, lambdas_nm, standpoint, fail_hatch);

    if (RENDER_LENS_MODE == 1u) {
        // Epistemic Relativistic Confidence Lens: displays photon-sphere caustic & null-geodesic residual isolines
        let residual_norm = clamp(traced.null_residual * 5.0e3, 0.0, 1.0);
        let null_col = mix(vec3<f32>(0.12, 0.82, 0.44), vec3<f32>(0.96, 0.42, 0.10), residual_norm);
        scene_rgb = mix(scene_rgb * 0.45 + null_col * 0.35 * metric_grid_aa, vec3<f32>(0.25, 0.65, 1.0), photon_ring_aa * 0.75);
    }

    let graded = grade_oklab_perceptual(scene_rgb, kerr.cam_aim_exposure.w, 1.05, 1.04);
    let encode_srgb = (COLOR_OUTPUT_ENCODING == 0u);
    let out_rgb = master_display_output(
        graded,
        kerr.flags_tonemap.x,
        in.pos.xy,
        kerr.resolution_frame.z,
        kerr.resolution_frame.w,
        encode_srgb
    );
    return vec4<f32>(out_rgb, 1.0);
}
