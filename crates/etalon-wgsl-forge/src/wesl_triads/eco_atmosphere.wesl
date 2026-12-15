// Etalon WESL SOTA Three-Stage GPU Kernel Triad (`etalon::triads::eco_atmosphere`)
// WP-R4-04: 100% of ECO-17..32 (Ocean Caustics/Foam, Spectral Atmosphere, Volumetric Cloud Microphysics,
// Dielectric Lightning, Wildland Fire Rothermel/Blackbody Plume & Outdoor Eco-Acoustics)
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
    Emf64WaveAtom,
    Qac64AcousticAtom,
    EmfEcologicalFlux16
};
import etalon::std::{
    math,
    color,
    noise,
    sdf_aa,
    emf_core,
    emf_optics,
    emf_shifts,
    emf_observer
};
import etalon::domain::eco;

// 160-byte (10 x vec4) 16-byte-aligned uniform block (zero unpadded vec3 traps).
struct EcoAtmosphereTriadUniforms {
    // [viewport_width_px, viewport_height_px, frame_index, dither_gain]
    resolution_frame_dither: vec4<f32>,
    // [time_s, exposure_ev, oklab_contrast, oklab_chroma]
    time_exposure_grade: vec4<f32>,
    // [sun_dir_x, sun_dir_y, sun_dir_z, solar_irradiance_scale]
    sun_dir_irradiance: vec4<f32>,
    // [cam_pos_x, cam_pos_y, cam_pos_z, fov_scale]
    cam_pos_fov: vec4<f32>,
    // [ocean_depth_m, cdom_a440, chl_mg_m3, surf_breaker_h0_m]
    ocean_bio_optics: vec4<f32>,
    // [turbidity_aod, ozone_dobson_scale, bortle_class_1_9, mirage_dtemp_dz]
    atmo_skyglow_mirage: vec4<f32>,
    // [cloud_water_qc, autoconv_thresh_q0, hg_forward_g, cloud_coverage01]
    cloud_microphysics: vec4<f32>,
    // [lightning_field_kv, breakdown_kv, wind_speed_ms, slope_tan]
    storm_wind_slope: vec4<f32>,
    // [wildfire_temp_k, soot_vol_frac, fuel_moisture01, acoustic_humidity01]
    fire_acoustic_env: vec4<f32>,
    // [archetype_selector_0_16, lens_mode_0_7, tonemap_epistemic_mask, dispatch_flags]
    dispatch_flags: vec4<u32>,
};

struct EcoAtmosphereVsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

// Pure vec4 value containers (zero vec3 alignment hazards).
struct EcoOceanSurfaceState {
    normal_height: vec4<f32>,
    foam_caustic_vel_shoal: vec4<f32>,
};

struct EcoAtmoVolumeState {
    sky_cloud_rad4: vec4<f32>,
    cloud_tau_rain_hg_trans: vec4<f32>,
    lightning_stokes_qu_mirage: vec4<f32>,
};

struct EcoWildfirePlumeState {
    flame_smoke_rad4: vec4<f32>,
    smoke_trans_ros_flux_temp: vec4<f32>,
    eco_flux_wm2: vec4<f32>,
};

struct EcoAtmosphereEval {
    rad4: vec4<f32>,
    stokes_quv_dolp: vec4<f32>,
    diag_cloud_fire_mirage_ndsi: vec4<f32>,
    acoustic_bands_pa: vec4<f32>,
    acoustic_vel_imp: vec4<f32>,
    acoustic_sh_foa: vec4<f32>,
    acoustic_doppler_haptic: vec4<f32>,
    eco_flux_wm2: vec4<f32>,
    kelvin_bortle_rain_leader: vec4<f32>,
    sanctuary_redacted: u32,
};

@group(0) @binding(0) var<uniform> eco_u: EcoAtmosphereTriadUniforms;
@group(0) @binding(1) var<storage, read> eco_m64_atoms: array<M64ConstitutiveAtom>;
@group(0) @binding(2) var<storage, read> eco_incident_emf: array<Emf64WaveAtom>;
@group(0) @binding(3) var<storage, read_write> eco_out_emf: array<Emf64WaveAtom>;
@group(0) @binding(4) var<storage, read_write> eco_out_qac: array<Qac64AcousticAtom>;

// +1-padded 64-lane workgroup shared-memory tiles (64 + 1 = 65) eliminating shared bank conflicts.
var<workgroup> wg_eco_rad4: array<vec4<f32>, 65>;
var<workgroup> wg_eco_stokes4: array<vec4<f32>, 65>;
var<workgroup> wg_eco_qac_p4: array<vec4<f32>, 65>;
var<workgroup> wg_eco_qac_prev: array<f32, 65>;
var<workgroup> wg_eco_meta: array<u32, 65>;

// Explicit ANVIL_HW_PROFILE (H5..H0) volumetric step scaling clamped by FIDELITY_TIER and MAX_VOLUMETRIC_STEPS.
fn eco_atmo_volumetric_steps() -> u32 {
    var profile_steps: u32 = 4u;
    if (ANVIL_HW_PROFILE >= 5u) {
        profile_steps = 48u;
    } else if (ANVIL_HW_PROFILE == 4u) {
        profile_steps = 36u;
    } else if (ANVIL_HW_PROFILE == 3u) {
        profile_steps = 24u;
    } else if (ANVIL_HW_PROFILE == 2u) {
        profile_steps = 12u;
    } else if (ANVIL_HW_PROFILE == 1u) {
        profile_steps = 8u;
    }
    let fidelity_scaled = select(profile_steps, max(profile_steps >> 1u, 2u), FIDELITY_TIER <= 1u);
    let max_cap = max(MAX_VOLUMETRIC_STEPS, 2u);
    return clamp(min(fidelity_scaled, max_cap), 2u, 64u);
}

// Tier-scaled cooperative FDTD acoustic relaxation substeps across ANVIL_HW_PROFILE H5..H0.
fn eco_atmo_fdtd_substeps() -> u32 {
    var base_steps: u32 = 1u;
    if (ANVIL_HW_PROFILE >= 5u) {
        base_steps = 8u;
    } else if (ANVIL_HW_PROFILE == 4u) {
        base_steps = 6u;
    } else if (ANVIL_HW_PROFILE == 3u) {
        base_steps = 4u;
    } else if (ANVIL_HW_PROFILE == 2u) {
        base_steps = 3u;
    } else if (ANVIL_HW_PROFILE == 1u) {
        base_steps = 2u;
    }
    return select(base_steps, max(base_steps >> 1u, 1u), FIDELITY_TIER <= 1u);
}

// Tier-scaled procedural FBM octave count across ANVIL_HW_PROFILE H5..H0.
fn eco_atmo_noise_octaves() -> u32 {
    if (ANVIL_HW_PROFILE >= 4u) {
        return 5u;
    }
    if (ANVIL_HW_PROFILE >= 2u) {
        return 3u;
    }
    return 2u;
}

// Zero-mean triangular-PDF Interleaved Gradient Noise (IGN) sample in [-1.0, 1.0].
fn eco_atmo_ign_dither_triangle(pixel_xy: vec2<f32>, frame_idx: u32) -> f32 {
    let phase0 = f32(frame_idx & 63u);
    let phase1 = f32((frame_idx + 19u) & 63u);
    let n0 = ign_noise(pixel_xy, phase0);
    let n1 = ign_noise(pixel_xy + vec2<f32>(17.0, 31.0), phase1);
    return n0 + n1 - 1.0;
}

// Branchless artistic display transform selector (0=AgX, 1=ACES Filmic, 2=PBR Neutral).
fn eco_atmo_tonemap_curve(linear_rgb: vec3<f32>, curve_id: u32, exposure_ev: f32) -> vec3<f32> {
    let exposed = max(linear_rgb, vec3<f32>(0.0)) * exp2(clamp(exposure_ev, -10.0, 10.0));
    let agx = tonemap_agx_punchy(exposed);
    let aces = tonemap_aces_filmic_hill(exposed);
    let pbr_n = tonemap_pbr_neutral_branchless(exposed);
    let c01 = select(agx, aces, curve_id == 1u);
    return select(c01, pbr_n, curve_id == 2u);
}

// Exact Henyey-Greenstein phase function without pow() negative/fractional hazards.
fn eco_atmo_hg_phase(cos_theta: f32, g: f32) -> f32 {
    let gc = clamp(g, -0.88, 0.88);
    let g2 = gc * gc;
    let denom = max(1.0 + g2 - 2.0 * gc * cos_theta, 1.0e-4);
    return (1.0 - g2) / (4.0 * ETALON_PI * denom * sqrt(denom));
}

// Dual-lobe Henyey-Greenstein forward scattering + isotropic/backscatter lobe for cloud water droplets.
fn eco_atmo_dual_hg_phase(cos_theta: f32, g_fwd: f32) -> f32 {
    let p_fwd = eco_atmo_hg_phase(cos_theta, clamp(g_fwd, 0.25, 0.88));
    let p_back = eco_atmo_hg_phase(cos_theta, -0.26);
    return mix(p_fwd, p_back, 0.24);
}

// Dispersive Gerstner/Fourier ocean surface kinematics, breaking crests, foam, and Snell caustics (ECO-13..17).
fn eco_atmo_ocean_wave_state(
    xz: vec2<f32>,
    time_s: f32,
    h0_m: f32,
    depth_m: f32,
    wind_ms: f32,
    octs: u32
) -> EcoOceanSurfaceState {
    let d0 = vec2<f32>(0.857, 0.515);
    let d1 = vec2<f32>(-0.625, 0.781);
    let d2 = vec2<f32>(0.342, -0.940);
    let d3 = vec2<f32>(-0.914, -0.406);

    let shoal2 = eco15_nearshore_shoaling_breaker_height(h0_m, depth_m, 7.2);
    let wind_scale = clamp(0.65 + wind_ms * 0.045, 0.55, 2.2);
    let a0 = min(shoal2.x, 0.42) * 0.68 * wind_scale;
    let a1 = a0 * 0.56;
    let a2 = a0 * 0.30;
    let a3 = a0 * 0.16;

    let k0 = 0.82;
    let k1 = 1.48;
    let k2 = 2.65;
    let k3 = 4.40;

    let w0 = sqrt(9.81 * k0 * tanh(max(k0 * depth_m, 0.2)));
    let w1 = sqrt(9.81 * k1 * tanh(max(k1 * depth_m, 0.2)));
    let w2 = sqrt(9.81 * k2 * tanh(max(k2 * depth_m, 0.2)));
    let w3 = sqrt(9.81 * k3 * tanh(max(k3 * depth_m, 0.2)));

    let p0 = dot(d0, xz) * k0 - w0 * time_s;
    let p1 = dot(d1, xz) * k1 - w1 * time_s;
    let p2 = dot(d2, xz) * k2 - w2 * time_s;
    let p3 = dot(d3, xz) * k3 - w3 * time_s;

    let s0 = sin(p0);
    let c0 = cos(p0);
    let s1 = sin(p1);
    let c1 = cos(p1);
    let s2 = sin(p2);
    let c2 = cos(p2);
    let s3 = sin(p3);
    let c3 = cos(p3);

    let chop = fbm2d(xz * 1.15 + vec2<f32>(time_s * 0.35, -time_s * 0.24), octs) * 0.14 * wind_scale;
    let eta = a0 * s0 + a1 * s1 + a2 * s2 + a3 * s3 + chop;

    let grad_xz = d0 * (a0 * k0 * c0)
                + d1 * (a1 * k1 * c1)
                + d2 * (a2 * k2 * c2)
                + d3 * (a3 * k3 * c3);
    let lap_eta = -(a0 * k0 * k0 * s0 + a1 * k1 * k1 * s1 + a2 * k2 * k2 * s2 + a3 * k3 * k3 * s3);

    let normal = safe_normalize3(vec3<f32>(-grad_xz.x, 1.0, -grad_xz.y), vec3<f32>(0.0, 1.0, 0.0));
    let orbital_vel = a0 * w0 + a1 * w1 + 0.5 * wind_ms;
    let weber_foam = eco13_whitewater_weber_foam_spawn(orbital_vel, max(-lap_eta, 0.0), 0.38, 0.016);
    let lace_fbm = fbm2d(xz * 5.2 - vec2<f32>(time_s * 0.42, time_s * 0.28), max(octs - 1u, 1u));
    let crest_driver = clamp(eta * 0.85 + (1.0 - normal.y) * 1.8 + shoal2.y * 0.35 + lace_fbm * 0.22, 0.0, 1.5);
    let foam01 = clamp(weber_foam * 0.65 + smoothstep(0.45, 0.98, crest_driver) * (0.45 + 0.55 * clamp(lace_fbm + 0.4, 0.0, 1.0)), 0.0, 1.0);

    // Benthic Snell-refracted caustic network combining wave Hessian convergence and Worley ridge cells.
    let c_cells = worley2d_f1f2(xz * 2.35 + grad_xz * 0.42 + vec2<f32>(time_s * 0.18, -time_s * 0.14), 0.88);
    let ridge_c = 1.0 - smoothstep(0.02, 0.26, c_cells.y - c_cells.x);
    let hess_focus = clamp(0.65 / max(1.0 + lap_eta * 0.55, 0.22), 0.25, 2.8);
    let caustic_focus = clamp(hess_focus * (0.45 + 1.35 * ridge_c * ridge_c), 0.1, 3.6);

    var res_out: EcoOceanSurfaceState;
    res_out.normal_height = vec4<f32>(normal, eta);
    res_out.foam_caustic_vel_shoal = vec4<f32>(foam01, caustic_focus, orbital_vel, shoal2.x);
    return res_out;
}

// Multi-scatter Rayleigh/Mie/Ozone sky, Bortle ALAN, mirage refraction, volumetric cloud microphysics,
// primary rainbow, and stepped dielectric lightning (ECO-18, ECO-21..26, ECO-29).
fn eco_atmo_evaluate_cloud_sky_volume(
    rd_in: vec3<f32>,
    sun_dir: vec3<f32>,
    lambdas_nm: vec4<f32>,
    surf_pos: vec3<f32>,
    time_s: f32,
    vol_steps: u32,
    noise_octs: u32,
    turbidity_aod: f32,
    ozone_scale: f32,
    bortle_class: f32,
    mirage_dtemp_dz: f32,
    cloud_qc: f32,
    autoconv_q0: f32,
    hg_fwd_g: f32,
    cloud_cov01: f32,
    field_kv: f32,
    breakdown_kv: f32
) -> EcoAtmoVolumeState {
    // ECO-29: Mirage eikonal ray bending in boundary-layer refractive thermal gradient.
    let air_temp_k = clamp(295.0 + abs(mirage_dtemp_dz) * 1.4, 250.0, 350.0);
    let deflect_y = eco29_mirage_eikonal_ray_deflect_y(air_temp_k, mirage_dtemp_dz, 220.0);
    let grazing_w = exp(-abs(rd_in.y) * 12.0);
    let rd = safe_normalize3(
        vec3<f32>(rd_in.x, rd_in.y + deflect_y * grazing_w, rd_in.z),
        rd_in
    );

    let cos_sun = clamp(dot(rd, sun_dir), -1.0, 1.0);
    let solar_toa4 = emf_planck_spectral_radiance4(lambdas_nm, 5778.0, 5778.0)
                   * 2.45 * max(eco_u.sun_dir_irradiance.w, 0.05);

    // ECO-18 + ECO-21: Multi-layer Rayleigh/Mie/Ozone spectral atmosphere integration.
    let zenith_sun = clamp(sun_dir.y, -0.15, 1.0);
    let zenith_view = clamp(max(abs(rd.y), 0.025), 0.025, 1.0);
    let t_sun4 = eco18_atmospheric_transmittance_emf4(lambdas_nm, max(zenith_sun, 0.015), turbidity_aod, ozone_scale);
    let scatter_dir4 = eco21_rayleigh_mie_sky_inscatter4(lambdas_nm, cos_sun, turbidity_aod);

    let beta_r4 = emf_atmosphere_rayleigh_beta4(lambdas_nm) * 0.095;
    let beta_m4 = emf_atmosphere_mie_beta4(lambdas_nm, 1.25) * max(turbidity_aod, 0.02) * 0.045;
    let beta_o3_4 = emf_atmosphere_ozone_chappuis4(lambdas_nm) * max(ozone_scale, 0.0) * 0.032;

    let inv_steps = 1.0 / f32(max(vol_steps, 1u));
    let ds_km = 30.0 * inv_steps;
    let airmass_view = 1.0 / max(zenith_view + 0.06, 0.06);

    var sky_acc4 = vec4<f32>(0.0);
    var view_trans4 = vec4<f32>(1.0);

    // Volumetric cloud accumulation across same tier-scaled step loop.
    var cloud_rad4 = vec4<f32>(0.0);
    var cloud_trans: f32 = 1.0;
    var tau_acc: f32 = 0.0;
    var rain_acc: f32 = 0.0;

    let w_swir_drop = smoothstep(vec4<f32>(1180.0), vec4<f32>(1480.0), lambdas_nm)
                    * (vec4<f32>(1.0) - smoothstep(vec4<f32>(2500.0), vec4<f32>(4000.0), lambdas_nm));
    let droplet_alb4 = mix(vec4<f32>(0.96), vec4<f32>(0.34), w_swir_drop);
    let hg_dual = eco_atmo_dual_hg_phase(cos_sun, hg_fwd_g);
    let up_ray = clamp(smoothstep(-0.04, 0.08, rd.y), 0.0, 1.0);

    for (var s_i: u32 = 0u; s_i < vol_steps; s_i = s_i + 1u) {
        let u_s = (f32(s_i) + 0.5) * inv_steps;
        let h_km = u_s * 30.0;
        let rho_r = exp(-h_km * 0.125);
        let rho_m = exp(-h_km * 0.833);
        let rho_o3 = max(1.0 - abs(h_km - 22.0) * 0.085, 0.0);
        let beta_layer4 = beta_r4 * rho_r + beta_m4 * rho_m + beta_o3_4 * rho_o3;
        let step_trans4 = exp(-clamp(beta_layer4 * ds_km * airmass_view * 0.14, vec4<f32>(0.0), vec4<f32>(12.0)));
        let t_local_sun4 = mix(t_sun4, vec4<f32>(1.0), u_s * 0.55);
        let ms_iso4 = scatter_dir4 * (0.18 * (1.0 - view_trans4.x));
        sky_acc4 += view_trans4 * solar_toa4 * t_local_sun4 * (scatter_dir4 * rho_r * 0.095 + ms_iso4 * 0.03) * ds_km;
        view_trans4 *= step_trans4;

        // ECO-23 & ECO-24: Volumetric cloud slab microphysics (height u_s mapped inside troposphere 1.5..7.5 km).
        let cloud_alt = 1.6 + u_s * 4.2;
        let p_c = vec3<f32>(
            surf_pos.x * 1.4 + (rd.x / max(abs(rd.y) + 0.22, 0.22)) * cloud_alt * 0.42 + time_s * 0.14,
            cloud_alt * 0.65,
            surf_pos.z * 1.4 + (rd.z / max(abs(rd.y) + 0.22, 0.22)) * cloud_alt * 0.42 + time_s * 0.06
        );
        let anvil_env = smoothstep(0.0, 0.24, u_s) * (1.0 - smoothstep(0.55, 1.0, u_s));
        let macro_n = fbm3d(p_c * 0.55, noise_octs);
        let detail_n = fbm3d(p_c * 2.15 + vec3<f32>(time_s * 0.05), max(noise_octs - 1u, 1u));
        let raw_dens = (macro_n * 0.68 + 0.36 + 0.24 * detail_n) * anvil_env - (1.0 - cloud_cov01) * 0.56;
        let dens = max(raw_dens, 0.0) * up_ray;

        let rain_step = eco23_kesler_autoconversion_rain_rate(dens * cloud_qc, autoconv_q0, 0.0028);
        rain_acc += rain_step * inv_steps * 18.0;

        let lit_n = fbm3d((p_c + sun_dir * 0.85) * 0.55, max(noise_octs - 1u, 1u));
        let lit_dens = max((lit_n * 0.68 + 0.36) * anvil_env - (1.0 - cloud_cov01) * 0.56, 0.0);
        let tau_sun = (dens * 1.3 + lit_dens * 2.4) * 2.6;
        let powder_e = eco24_cloud_beer_powder_energy(tau_sun, cos_sun);
        let ms_powder = eco24_cloud_beer_powder_energy(tau_sun * 0.38, cos_sun);
        let scatter_energy = powder_e * hg_dual + 0.44 * ms_powder * mix(0.28, hg_dual, 0.35);

        let step_tau = dens * inv_steps * 8.5;
        tau_acc += step_tau;
        let step_alpha = 1.0 - exp(-step_tau);
        let cloud_amb4 = sky_acc4 * 0.42 + solar_toa4 * beta_r4 * 0.65;
        let cloud_lit4 = (solar_toa4 * t_sun4 * scatter_energy * 1.65 + cloud_amb4 * 0.55) * droplet_alb4;
        cloud_rad4 += cloud_trans * step_alpha * cloud_lit4;
        cloud_trans *= exp(-step_tau);
    }

    // ECO-22: ALAN Bortle 1..9 artificial skyglow dome.
    let night_w = 1.0 - smoothstep(-0.08, 0.16, sun_dir.y);
    let night_force = select(0.12, 1.0, (eco_u.dispatch_flags.w & 4u) != 0u);
    let bortle4 = eco22_bortle_artificial_skyglow4(lambdas_nm, bortle_class, zenith_view) * max(night_w, night_force);

    // ECO-25: Precipitation streak + primary Descartes rainbow (~42 deg anti-solar) + supernumerary Airy ring.
    let anti_solar_rad = acos(clamp(-cos_sun, -0.999, 0.999));
    let rainbow4 = eco25_rainbow_descartes_deviation4(lambdas_nm, anti_solar_rad);
    let d_airy = (anti_solar_rad - 0.728) * 140.0;
    let airysup = (0.5 + 0.5 * cos(d_airy * 3.1)) * exp(-0.08 * d_airy * d_airy) * step(anti_solar_rad, 0.736);
    let rain_streak = clamp(0.45 + 0.55 * fbm2d(vec2<f32>(rd.x * 46.0, rd.y * 5.0 + time_s * 12.0), 2u), 0.0, 1.0);
    let rain_vis = clamp(rain_acc * 1.6 + 0.10, 0.0, 1.0) * rain_streak;
    let bow_rad4 = (rainbow4 + vec4<f32>(airysup * 0.28)) * solar_toa4 * t_sun4 * rain_vis * 0.78;

    // ECO-26: Dielectric stepped-leader lightning bolt + cloud internal flash glow.
    let leader_w = eco26_lightning_stepped_leader_weight(max(field_kv, breakdown_kv + 0.05), breakdown_kv, 2.2)
                 * smoothstep(breakdown_kv - 4.0, breakdown_kv + 8.0, field_kv);
    let flash_epoch = floor(time_s * 3.5);
    let bolt_jitter = 0.16 * sin(rd.y * 10.5 + flash_epoch * 2.7)
                    + 0.085 * fbm2d(vec2<f32>(rd.y * 15.0, flash_epoch * 6.1), 2u);
    let d_main = abs(rd.x - 0.16 - bolt_jitter) + max(-rd.y, 0.0) * 0.32;
    let fork_offset = 0.18 * max(0.36 - rd.y, 0.0);
    let d_fork = abs(rd.x - 0.16 - bolt_jitter - fork_offset) + max(rd.y - 0.36, 0.0) * 0.85 + max(0.06 - rd.y, 0.0) * 0.85;
    let d_bolt = min(d_main, d_fork * 1.3);
    let bolt_profile = exp(-d_bolt * 78.0) + 0.34 * exp(-d_bolt * 16.0);
    let plasma_spec4 = emf_planck_spectral_radiance4(lambdas_nm, 14000.0, 5778.0);
    let lightning_rad4 = plasma_spec4 * (bolt_profile * leader_w * 3.8);
    let cloud_flash4 = plasma_spec4 * ((1.0 - cloud_trans) * leader_w * 0.72 * exp(-abs(rd.x - 0.16) * 2.8));

    let combined_sky4 = sky_acc4 * cloud_trans + cloud_rad4 + bortle4 * cloud_trans + bow_rad4 + lightning_rad4 + cloud_flash4;
    let sky_i = dot(combined_sky4, vec4<f32>(0.25));
    let rayleigh_qu = emf_rayleigh_stokes_qu(rd, sun_dir, sky_i * 0.72) * mix(0.18, 1.0, cloud_trans);

    var res_out: EcoAtmoVolumeState;
    res_out.sky_cloud_rad4 = combined_sky4;
    res_out.cloud_tau_rain_hg_trans = vec4<f32>(tau_acc, rain_acc, hg_dual, cloud_trans);
    res_out.lightning_stokes_qu_mirage = vec4<f32>(leader_w * (bolt_profile + 0.25), rayleigh_qu, deflect_y);
    return res_out;
}

// Wildland fire Rothermel spread, soot blackbody flame, ember sparks & smoke plume (ECO-27, ECO-28).
fn eco_atmo_evaluate_wildfire_plume(
    surf_pos: vec3<f32>,
    lambdas_nm: vec4<f32>,
    time_s: f32,
    vol_steps: u32,
    noise_octs: u32,
    wind_ms: f32,
    slope_tan: f32,
    fuel_moisture01: f32,
    flame_temp_k: f32,
    soot_vol_frac: f32
) -> EcoWildfirePlumeState {
    // ECO-27: Rothermel wildland fire rate of spread (m/s).
    let ros_ms = eco27_rothermel_wildfire_ros_ms(0.85, max(wind_ms, 0.05), slope_tan, clamp(fuel_moisture01, 0.01, 0.99));

    // ECO-28: Ecological Sink 1 thermal flux (UV/PAR/NIR/LWIR in W/m^2).
    let sink1_flux = eco28_wildfire_thermal_sink1_flux(max(flame_temp_k, 450.0), max(soot_vol_frac, 1.0e-7), 1.65, 1.25);

    let inv_steps = 1.0 / f32(max(vol_steps, 1u));
    let ds = 1.4 * inv_steps;
    let wind_tilt = clamp(wind_ms * 0.065, 0.0, 0.85);
    let front_x = -0.35 + 0.14 * fract(time_s * 0.12 * ros_ms);

    var fire_acc4 = vec4<f32>(0.0);
    var smoke_trans: f32 = 1.0;

    // Carbon soot Angstrom extinction ~ (550 / lambda)^1.65 stripping blue/UV faster than red/NIR/LWIR.
    let wl_ratio = vec4<f32>(550.0) / clamp(lambdas_nm, vec4<f32>(320.0), vec4<f32>(12000.0));
    let soot_sigma_w4 = exp(vec4<f32>(1.65) * log(max(wl_ratio, vec4<f32>(1.0e-4))));
    let w_lwir = smoothstep(vec4<f32>(4800.0), vec4<f32>(7500.0), lambdas_nm);
    let soot_ext4 = mix(soot_sigma_w4, vec4<f32>(0.08), w_lwir);

    for (var s_i: u32 = 0u; s_i < vol_steps; s_i = s_i + 1u) {
        let u_s = (f32(s_i) + 0.5) * inv_steps;
        let alt = u_s * 1.35;
        let p_f = vec3<f32>(
            surf_pos.x - front_x - alt * wind_tilt,
            surf_pos.y + alt * 0.8 - time_s * (0.95 + ros_ms * 0.25),
            surf_pos.z + u_s * 0.9
        );
        let turb = fbm3d(p_f * 2.8, noise_octs);
        let ember_cells = worley2d_f1f2(p_f.xy * 11.0 + vec2<f32>(0.0, -time_s * 2.2), 0.9);
        let ember_spark = 1.0 - smoothstep(0.03, 0.11, ember_cells.x);

        let d_core = length(vec2<f32>((surf_pos.x - front_x - alt * wind_tilt) * 1.8, max(surf_pos.y - 0.05, 0.0) * 1.4)) - (0.34 - u_s * 0.24 + turb * 0.14);
        let flame_dens = max(1.0 - smoothstep(-0.08, 0.16, d_core), 0.0);
        let smoke_dens = max(0.55 + turb * 0.65 - abs(surf_pos.x - front_x - alt * wind_tilt) * 1.1, 0.0) * smoothstep(0.15, 0.75, u_s);

        let local_temp = mix(max(flame_temp_k * 0.55, 650.0), max(flame_temp_k, 1100.0), flame_dens) + ember_spark * 280.0;
        let planck_flame4 = emf_planck_spectral_radiance4(lambdas_nm, local_temp, 5778.0) * (flame_dens * 2.4 + ember_spark * flame_dens * 1.8);
        let soot_tau = clamp(smoke_dens * max(soot_vol_frac * 1.0e6, 0.4) * ds * 1.4, 0.0, 4.0);
        let soot_step_t4 = exp(-soot_ext4 * soot_tau);
        let smoke_scatter4 = vec4<f32>(0.18, 0.15, 0.13, 0.11) * (1.0 - exp(-soot_tau));

        fire_acc4 += smoke_trans * (planck_flame4 * ds * 2.2 + smoke_scatter4 * 0.35);
        smoke_trans *= dot(soot_step_t4, vec4<f32>(0.25));
    }

    var res_out: EcoWildfirePlumeState;
    res_out.flame_smoke_rad4 = fire_acc4;
    res_out.smoke_trans_ros_flux_temp = vec4<f32>(
        smoke_trans,
        ros_ms,
        dot(sink1_flux.uv_par_nir_lwir_wm2, vec4<f32>(0.25)),
        flame_temp_k
    );
    res_out.eco_flux_wm2 = sink1_flux.uv_par_nir_lwir_wm2;
    return res_out;
}

// Pure stage-agnostic core evaluator covering 100% of ECO-17..32.
fn eco_atmo_evaluate_core(
    surf_pos: vec3<f32>,
    ray_dir: vec3<f32>,
    sun_dir: vec3<f32>,
    lambdas_nm: vec4<f32>,
    atom: M64ConstitutiveAtom,
    inc_wave: Emf64WaveAtom,
    has_atom: bool,
    has_wave: bool,
    archetype_sel: u32
) -> EcoAtmosphereEval {
    let time_s = eco_u.time_exposure_grade.x;
    let vol_steps = eco_atmo_volumetric_steps();
    let noise_octs = eco_atmo_noise_octaves();

    let raw_moist_por = unpack2x16unorm(atom.moisture_porosity_packed);
    let raw_temp_ita = unpack2x16float(atom.temp_kelvin_ita_packed);
    let raw_opt_ior = unpack2x16float(atom.optical_ior_packed);
    let raw_fiber = oct_decode_normal(unpack2x16snorm(atom.fiber_axis_oct));

    let moist01 = select(eco_u.fire_acoustic_env.z, clamp(raw_moist_por.x, 0.02, 0.98), has_atom);
    let chl_mg = select(eco_u.ocean_bio_optics.z, clamp(raw_moist_por.y * 8.0, 0.05, 12.0), has_atom);
    let water_temp_c = select(19.5, clamp(raw_temp_ita.x - 273.15, -1.0, 34.0), has_atom && (raw_temp_ita.x > 265.0) && (raw_temp_ita.x < 315.0));

    let ocean_depth_m = max(eco_u.ocean_bio_optics.x, 0.5);
    let cdom_a440 = max(eco_u.ocean_bio_optics.y, 0.01);
    let breaker_h0 = max(eco_u.ocean_bio_optics.w, 0.15);

    let turbidity_aod = max(eco_u.atmo_skyglow_mirage.x, 0.02);
    let ozone_scale = max(eco_u.atmo_skyglow_mirage.y, 0.1);
    let bortle_class = clamp(eco_u.atmo_skyglow_mirage.z, 1.0, 9.0);
    let mirage_dtemp_dz = eco_u.atmo_skyglow_mirage.w;

    let cloud_qc = max(eco_u.cloud_microphysics.x, 0.05);
    let autoconv_q0 = max(eco_u.cloud_microphysics.y, 0.02);
    let hg_fwd_g = clamp(eco_u.cloud_microphysics.z, 0.25, 0.88);
    let cloud_cov01 = clamp(eco_u.cloud_microphysics.w, 0.05, 1.0);

    let field_kv = max(eco_u.storm_wind_slope.x, 1.0);
    let breakdown_kv = max(eco_u.storm_wind_slope.y, 12.0);
    let wind_ms = max(eco_u.storm_wind_slope.z, 0.2);
    let slope_tan = max(eco_u.storm_wind_slope.w, 0.0);

    let flame_temp_k = max(eco_u.fire_acoustic_env.x, 650.0);
    let soot_vol_frac = max(eco_u.fire_acoustic_env.y, 1.0e-7);
    let humidity01 = clamp(eco_u.fire_acoustic_env.w, 0.05, 0.99);

    let rd = safe_normalize3(ray_dir, vec3<f32>(0.0, 0.2, 1.0));
    let l_sun = safe_normalize3(sun_dir, vec3<f32>(0.38, 0.56, 0.74));
    let v_cam = -rd;

    // 1. Ocean Surface, Breaking Foam, Underwater Jerlov/CDOM Volume & Coral Zooxanthellae (ECO-13..18).
    let ocean_xz = surf_pos.xz + vec2<f32>(rd.x, rd.z) * 4.2;
    let wave = eco_atmo_ocean_wave_state(ocean_xz, time_s, breaker_h0, ocean_depth_m, wind_ms, noise_octs);
    let n_wave = safe_normalize3(mix(wave.normal_height.xyz, raw_fiber, select(0.0, 0.12, has_atom)), wave.normal_height.xyz);
    let cos_v_wave = clamp(dot(n_wave, v_cam), 0.004, 1.0);

    let water_ior4 = emf_quan_fry_water_ior4(lambdas_nm, water_temp_c, 35.0);
    let water_brewster4 = eco16_water_polarized_brewster_fresnel4(lambdas_nm, cos_v_wave, water_temp_c, 35.0);
    let fres_water = emf_fresnel_dielectric_stokes4(cos_v_wave, water_ior4, atan2(n_wave.z, n_wave.x + 1.0e-6));
    let disp_water = emf_refract_dispersive4(rd, n_wave, vec4<f32>(1.0) / water_ior4);

    // ECO-17: Jerlov CDOM underwater volumetric spectral attenuation.
    let jerlov_atten4 = eco17_jerlov_cdom_underwater_atten4(lambdas_nm, ocean_depth_m * 0.18, cdom_a440, chl_mg);
    let case2_sigma4 = emf_water_case2_absorption4(lambdas_nm, chl_mg, cdom_a440);

    // ECO-18: Benthic coral aragonite + zooxanthellae chlorophyll + 509 nm GFP fluorescence.
    let gfp_yield = select(0.28, clamp(raw_opt_ior.y * 2.0, 0.05, 0.48), has_atom && (raw_opt_ior.y > 0.01));
    let coral_bsdf4 = eco18_coral_zooxanthellae_gfp4(lambdas_nm, 0.65, gfp_yield);

    // 2. Spectral Atmosphere, Skyglow, Clouds, Rainbows, Lightning & Mirage (ECO-18, ECO-21..26, ECO-29).
    let atmo = eco_atmo_evaluate_cloud_sky_volume(
        rd,
        l_sun,
        lambdas_nm,
        surf_pos,
        time_s,
        vol_steps,
        noise_octs,
        turbidity_aod,
        ozone_scale,
        bortle_class,
        mirage_dtemp_dz,
        cloud_qc,
        autoconv_q0,
        hg_fwd_g,
        cloud_cov01,
        field_kv,
        breakdown_kv
    );

    let refl_sky_dir = reflect(rd, n_wave);
    let refl_ray = safe_normalize3(vec3<f32>(refl_sky_dir.x, max(refl_sky_dir.y, 0.02), refl_sky_dir.z), vec3<f32>(0.0, 0.5, 0.86));
    let sky_t_sun4 = eco18_atmospheric_transmittance_emf4(lambdas_nm, max(l_sun.y, 0.02), turbidity_aod, ozone_scale);
    let sky_refl4 = eco21_rayleigh_mie_sky_inscatter4(lambdas_nm, dot(refl_ray, l_sun), turbidity_aod) * sky_t_sun4 * 1.45;
    let solar_surf4 = emf_planck_spectral_radiance4(lambdas_nm, 5778.0, 5778.0) * sky_t_sun4 * max(eco_u.sun_dir_irradiance.w, 0.05) * 2.4;

    let h_vec = safe_normalize3(v_cam + l_sun, n_wave);
    let n_dot_h = clamp(dot(n_wave, h_vec), 0.0, 1.0);
    let glint_k = exp(28.0 * log(max(n_dot_h, 1.0e-4))) * 2.8 + exp(160.0 * log(max(n_dot_h, 1.0e-4))) * 9.5;
    let glint_rad4 = solar_surf4 * water_brewster4 * glint_k;

    let caustic_light4 = solar_surf4 * jerlov_atten4 * wave.foam_caustic_vel_shoal.y * max(l_sun.y, 0.08);
    let coral_underwater4 = coral_bsdf4 * caustic_light4 * jerlov_atten4 * disp_water.cos_theta_t4 * 0.92;
    let pelagic_scatter4 = solar_surf4 * (vec4<f32>(1.0) - exp(-case2_sigma4 * 0.45)) * jerlov_atten4 * 0.34;
    let foam_mask = wave.foam_caustic_vel_shoal.x;
    let foam_rad4 = (solar_surf4 * max(l_sun.y + 0.25, 0.2) + sky_refl4 * 0.5) * vec4<f32>(0.88) * 0.72;
    let water_vis4 = mix(
        (coral_underwater4 + pelagic_scatter4) * (vec4<f32>(1.0) - water_brewster4) + sky_refl4 * water_brewster4 + glint_rad4,
        foam_rad4,
        foam_mask
    );

    // 3. Wildfire Rothermel Spread, Pyrolysis, Blackbody Flame & Smoke Plume (ECO-27, ECO-28).
    let fire = eco_atmo_evaluate_wildfire_plume(
        surf_pos,
        lambdas_nm,
        time_s,
        vol_steps,
        noise_octs,
        wind_ms,
        slope_tan,
        moist01,
        flame_temp_k,
        soot_vol_frac
    );

    // Composite horizon scene blending ocean/underwater, smoke-attenuated sky/clouds/rainbow/lightning, and wildfire.
    let horiz_w = smoothstep(-0.03, 0.03, rd.y);
    let smoke_att_sky4 = atmo.sky_cloud_rad4 * fire.smoke_trans_ros_flux_temp.x + fire.flame_smoke_rad4;
    let base_scene4 = mix(water_vis4, smoke_att_sky4, horiz_w);
    let wave_boost4 = select(vec4<f32>(1.0), max(inc_wave.stokes_i, vec4<f32>(0.05)), has_wave);
    let composite4 = base_scene4 * mix(vec4<f32>(1.0), wave_boost4, 0.35);

    // 4. Outdoor Eco-Acoustics: SOFAR Munk, Minnaert Bubble, Thunder N-Wave, FDTD Step, Aeolian Strouhal & NDSI (ECO-19, 20, 26, 30, 31, 32).
    let c_sofar_ms = eco19_sofar_munk_sound_speed_ms(ocean_depth_m * 18.0, 1000.0);
    let f_bubble_hz = eco20_minnaert_stream_bubble_freq_hz(clamp(1.2 + foam_mask * 2.8, 0.5, 6.0), 101.325);
    let aeolian2 = eco31_aeolian_strouhal_needle_whistle(max(wind_ms, 0.15), 1.4, 3.8);

    let thunder_amp = atmo.lightning_stokes_qu_mirage.x * 1.85;
    let surf_bubble_p = foam_mask * 0.65 * sin(ETALON_TAU * f_bubble_hz * 0.005 * time_s + surf_pos.x);
    let thunder_p = thunder_amp * sin(ETALON_TAU * 38.0 * time_s - length(surf_pos.xy) * 4.2) * exp(-fract(time_s * 0.7) * 1.8);
    let fire_roar_p = (1.0 - fire.smoke_trans_ros_flux_temp.x) * fire.smoke_trans_ros_flux_temp.y * 0.42 * cos(time_s * 54.0 + surf_pos.y * 3.0);
    let aeolian_p = clamp(aeolian2.y * 0.015, 0.0, 1.2) * sin(ETALON_TAU * aeolian2.x * 0.002 * time_s);

    let p_curr_seed = thunder_p + surf_bubble_p + fire_roar_p + aeolian_p;
    let p_prev_seed = p_curr_seed * 0.92;
    let p_nbr6_seed = (thunder_p + surf_bubble_p * 0.85) * 5.88;
    let atm_damp = 0.025 + (1.0 - humidity01) * 0.04;
    let p_fdtd_init = eco30_qac64_fdtd_pressure_step(p_curr_seed, p_prev_seed, p_nbr6_seed, 0.25, atm_damp);

    let biophony_pow = max(aeolian2.y * 0.04 + abs(surf_bubble_p) * 1.4 + 0.35, 0.02);
    let anthrophony_pow = max(0.08 + (bortle_class - 1.0) * 0.12 + fire.smoke_trans_ros_flux_temp.y * 0.15, 0.01);
    let ndsi_val = eco32_ecoacoustic_ndsi_index(biophony_pow, anthrophony_pow);

    // Branchless archetype emphasis covering all 16 archetypes ECO-17..32 (0..15) or composite (16+).
    var out_rad4 = composite4;
    out_rad4 = select(out_rad4, jerlov_atten4 * caustic_light4 + pelagic_scatter4, archetype_sel == 0u);
    out_rad4 = select(out_rad4, coral_underwater4 * 1.65, archetype_sel == 1u);
    out_rad4 = select(out_rad4, vec4<f32>(clamp((c_sofar_ms - 1480.0) / 80.0, 0.05, 0.98)) * jerlov_atten4, archetype_sel == 2u);
    out_rad4 = select(out_rad4, foam_rad4 * (0.4 + 0.6 * abs(surf_bubble_p)), archetype_sel == 3u);
    out_rad4 = select(out_rad4, atmo.sky_cloud_rad4, archetype_sel == 4u);
    out_rad4 = select(out_rad4, eco22_bortle_artificial_skyglow4(lambdas_nm, bortle_class, max(abs(rd.y), 0.1)) * 4.5, archetype_sel == 5u);
    out_rad4 = select(out_rad4, vec4<f32>(clamp(atmo.cloud_tau_rain_hg_trans.y * 2.2, 0.05, 1.0)) * solar_surf4, archetype_sel == 6u);
    out_rad4 = select(out_rad4, atmo.sky_cloud_rad4, archetype_sel == 7u);
    out_rad4 = select(out_rad4, atmo.sky_cloud_rad4 * 1.15, archetype_sel == 8u);
    out_rad4 = select(out_rad4, atmo.sky_cloud_rad4 + vec4<f32>(atmo.lightning_stokes_qu_mirage.x), archetype_sel == 9u);
    out_rad4 = select(out_rad4, fire.flame_smoke_rad4 * (0.65 + 0.35 * fire.smoke_trans_ros_flux_temp.y), archetype_sel == 10u);
    out_rad4 = select(out_rad4, fire.flame_smoke_rad4 + vec4<f32>(fire.eco_flux_wm2.w * 0.002), archetype_sel == 11u);
    out_rad4 = select(out_rad4, smoke_att_sky4 * (0.75 + 0.25 * abs(atmo.lightning_stokes_qu_mirage.w) * 18.0), archetype_sel == 12u);
    out_rad4 = select(out_rad4, vec4<f32>(clamp(0.5 + p_fdtd_init * 0.35, 0.04, 1.0)) * solar_surf4, archetype_sel == 13u);
    out_rad4 = select(out_rad4, vec4<f32>(clamp(aeolian2.x / 2400.0, 0.05, 1.0), abs(aeolian_p) + 0.1, 0.45, 0.65) * solar_surf4, archetype_sel == 14u);
    out_rad4 = select(out_rad4, vec4<f32>(clamp(0.5 + 0.5 * ndsi_val, 0.05, 0.98), 0.42, 0.72, 0.55), archetype_sel == 15u);

    // Combine polarimetric Stokes (Brewster ocean Fresnel + Rayleigh/Mie sky) with passivity enforcement.
    let out_i = max(dot(out_rad4, vec4<f32>(0.25)), 1.0e-5);
    let ocean_qu = fres_water.stokes_qu_ratio * dot(sky_refl4 * water_brewster4 + glint_rad4, vec4<f32>(0.25)) * (1.0 - foam_mask * 0.85);
    let sky_qu = atmo.lightning_stokes_qu_mirage.yz;
    let raw_qu = mix(ocean_qu, sky_qu, horiz_w);
    let raw_quv = vec3<f32>(raw_qu, select(0.0, 0.025 * out_i * (1.0 - horiz_w), ENABLE_SPECTRAL_STOKES_EMF));
    let safe_quv = emf_enforce_stokes_passivity(out_i, raw_quv);
    let dolp_val = clamp(length(safe_quv.xy) / out_i, 0.0, 1.0);

    // Optional Sanctuary guard if a host explicitly flags natural-person provenance in atom bits 0..1.
    let redacted = ((atom.epistemic_flags & 3u) != 0u) && SANCTUARY_VIS_ONLY_GATE;
    let final_rad4 = select(max(out_rad4, vec4<f32>(0.0)), vec4<f32>(0.045), redacted);
    let final_quv = select(safe_quv, vec3<f32>(0.0), redacted);

    let z0_medium = select(413.3, 1025.0 * c_sofar_ms, (archetype_sel <= 3u) || (horiz_w < 0.35));
    let ac_bands = vec4<f32>(
        p_fdtd_init + thunder_p * 0.5,
        fire_roar_p + surf_bubble_p,
        aeolian_p,
        ndsi_val * 0.25
    );
    let ac_vel = vec3<f32>(ac_bands.x, ac_bands.y, ac_bands.z) / max(z0_medium, 1.0);
    let foa_w = 0.70710678 * p_fdtd_init;

    var res: EcoAtmosphereEval;
    res.rad4 = final_rad4;
    res.stokes_quv_dolp = vec4<f32>(final_quv, select(dolp_val, 0.0, redacted));
    res.diag_cloud_fire_mirage_ndsi = vec4<f32>(
        atmo.cloud_tau_rain_hg_trans.x,
        fire.smoke_trans_ros_flux_temp.y,
        atmo.lightning_stokes_qu_mirage.w,
        ndsi_val
    );
    res.acoustic_bands_pa = select(ac_bands, vec4<f32>(0.0), redacted);
    res.acoustic_vel_imp = vec4<f32>(select(ac_vel, vec3<f32>(0.0), redacted), z0_medium);
    res.acoustic_sh_foa = select(vec4<f32>(foa_w, p_fdtd_init * rd.y, p_fdtd_init * rd.z, p_fdtd_init * rd.x), vec4<f32>(0.0), redacted);
    res.acoustic_doppler_haptic = vec4<f32>(
        1.0 + clamp(wind_ms / max(c_sofar_ms, 340.0), -0.1, 0.1),
        select(aeolian2.x, f_bubble_hz, archetype_sel == 3u),
        ndsi_val,
        fract(time_s * 1.5) * ETALON_TAU
    );
    res.eco_flux_wm2 = select(fire.eco_flux_wm2, vec4<f32>(0.0), redacted);
    res.kelvin_bortle_rain_leader = vec4<f32>(
        mix(water_temp_c + 273.15, mix(268.0, flame_temp_k, clamp(1.0 - fire.smoke_trans_ros_flux_temp.x, 0.0, 1.0)), horiz_w),
        bortle_class,
        atmo.cloud_tau_rain_hg_trans.y,
        atmo.lightning_stokes_qu_mirage.x
    );
    res.sanctuary_redacted = select(0u, 1u, redacted);
    return res;
}

// Compute-only DP4A correlation helper between constitutive atom electrochem state and acoustic band signature.
fn eco_atmo_dp4a_correlation(atom_electro_packed: u32, ac_bands_pa: vec4<f32>) -> f32 {
    let norm_ac = clamp(ac_bands_pa * 0.5, vec4<f32>(-1.0), vec4<f32>(1.0));
    let ac_packed = pack4x8snorm(norm_ac);
    let a0 = extractBits(bitcast<i32>(atom_electro_packed), 0u, 8u);
    let a1 = extractBits(bitcast<i32>(atom_electro_packed), 8u, 8u);
    let a2 = extractBits(bitcast<i32>(atom_electro_packed), 16u, 8u);
    let a3 = extractBits(bitcast<i32>(atom_electro_packed), 24u, 8u);
    let b0 = extractBits(bitcast<i32>(ac_packed), 0u, 8u);
    let b1 = extractBits(bitcast<i32>(ac_packed), 8u, 8u);
    let b2 = extractBits(bitcast<i32>(ac_packed), 16u, 8u);
    let b3 = extractBits(bitcast<i32>(ac_packed), 24u, 8u);
    let i8_dot = f32(a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3) * (1.0 / 16129.0);
    let snorm_dot = dot(unpack4x8snorm(atom_electro_packed), norm_ac);
    return select(snorm_dot, i8_dot, USE_DP4A);
}

// ============================================================================
// STAGE 1 (@compute @workgroup_size(64, 1, 1)):
// Evaluates all ECO-17..32 kernels, performs +1-padded (65-slot) workgroup cooperative
// FDTD acoustic & spectral radiative exchange, and emits Emf64WaveAtom + Qac64AcousticAtom.
// ============================================================================
@compute @workgroup_size(64, 1, 1)
fn cs_eco_atmosphere_dispatch(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>
) {
    let out_emf_len = arrayLength(&eco_out_emf);
    let out_qac_len = arrayLength(&eco_out_qac);
    let out_len = max(out_emf_len, out_qac_len);
    if (out_len == 0u) {
        return;
    }

    let is_slot_live = gid.x < out_len;
    let safe_idx = min(gid.x, max(out_len, 1u) - 1u);

    let atom_count = arrayLength(&eco_m64_atoms);
    let emf_count = arrayLength(&eco_incident_emf);
    let has_atom = atom_count > 0u;
    let has_wave = emf_count > 0u;

    var atom_rec: M64ConstitutiveAtom;
    if (has_atom) {
        atom_rec = eco_m64_atoms[min(safe_idx, max(atom_count, 1u) - 1u)];
    }

    var wave_rec: Emf64WaveAtom;
    if (has_wave) {
        wave_rec = eco_incident_emf[min(safe_idx, max(emf_count, 1u) - 1u)];
    } else {
        wave_rec.stokes_i = vec4<f32>(1.12, 1.18, 1.10, 0.94);
    }

    let lane_f = f32(safe_idx);
    let tx = lid.x & 7u;
    let ty = lid.x >> 3u;
    let surf_pos = vec3<f32>((f32(tx) - 3.5) * 0.28, (f32(ty) - 3.5) * 0.22, 0.25 + 0.05 * sin(lane_f * 0.37));
    let ray_dir = safe_normalize3(
        vec3<f32>((f32(tx) - 3.5) * 0.18, (f32(ty) - 2.5) * 0.24, 1.0),
        vec3<f32>(0.0, 0.2, 1.0)
    );
    let sun_dir = safe_normalize3(eco_u.sun_dir_irradiance.xyz, vec3<f32>(0.38, 0.56, 0.74));

    let per_atom = (eco_u.dispatch_flags.w & 1u) != 0u;
    let atom_op = ((atom_rec.epistemic_flags >> 16u) & 0xFFu) & 15u;
    let req_arch = eco_u.dispatch_flags.x;
    let arch_default = select(req_arch, safe_idx & 15u, req_arch >= 16u);
    let arch_id = select(arch_default, atom_op, per_atom);

    let standpoint_mask = (eco_u.dispatch_flags.z >> 4u) & 7u;
    let lambdas_nm = emf_stratified_hero_wavelengths4(
        standpoint_mask,
        vec2<f32>(lane_f, f32(lid.x)),
        eco_u.time_exposure_grade.x * 60.0,
        select(0.0, 0.45, ANVIL_HW_PROFILE >= 3u)
    );

    let eval_rec = eco_atmo_evaluate_core(
        surf_pos,
        ray_dir,
        sun_dir,
        lambdas_nm,
        atom_rec,
        wave_rec,
        has_atom,
        has_wave,
        arch_id
    );

    var prev_qac_p: f32 = eval_rec.acoustic_bands_pa.x * 0.92;
    if (out_qac_len > 0u) {
        let qac_seed = eco_out_qac[min(safe_idx, max(out_qac_len, 1u) - 1u)];
        prev_qac_p = clamp(qac_seed.pressure_bands_pa.x, -64.0, 64.0);
    }

    let lane_tag = (eval_rec.sanctuary_redacted << 8u) | (arch_id & 31u);
    wg_eco_rad4[lid.x] = eval_rec.rad4;
    wg_eco_stokes4[lid.x] = eval_rec.stokes_quv_dolp;
    wg_eco_qac_p4[lid.x] = eval_rec.acoustic_bands_pa;
    wg_eco_qac_prev[lid.x] = prev_qac_p;
    wg_eco_meta[lid.x] = lane_tag;
    if (lid.x == 0u) {
        wg_eco_rad4[64u] = eval_rec.rad4;
        wg_eco_stokes4[64u] = eval_rec.stokes_quv_dolp;
        wg_eco_qac_p4[64u] = eval_rec.acoustic_bands_pa;
        wg_eco_qac_prev[64u] = prev_qac_p;
        wg_eco_meta[64u] = lane_tag;
    }
    workgroupBarrier();

    // Cooperative +1-padded 6-neighbor FDTD acoustic wave & radiative transfer relaxation across H5..H0.
    let prev_i = select(0u, lid.x - 1u, lid.x > 0u);
    let next_i = select(64u, lid.x + 1u, lid.x < 63u);
    let l2d = ty * 8u + select(0u, tx - 1u, tx > 0u);
    let r2d = ty * 8u + min(tx + 1u, 7u);
    let d2d = select(0u, ty - 1u, ty > 0u) * 8u + tx;
    let u2d = min(ty + 1u, 7u) * 8u + tx;

    let fdtd_steps = eco_atmo_fdtd_substeps();
    let atm_damp = 0.025 + (1.0 - clamp(eco_u.fire_acoustic_env.w, 0.05, 0.99)) * 0.04;

    var coop_rad4 = eval_rec.rad4;
    var coop_stokes = eval_rec.stokes_quv_dolp.xyz;
    var coop_qac4 = eval_rec.acoustic_bands_pa;
    var p_prev = prev_qac_p;

    for (var f_i: u32 = 0u; f_i < fdtd_steps; f_i = f_i + 1u) {
        let cur_rad = wg_eco_rad4[lid.x];
        let cur_qac = wg_eco_qac_p4[lid.x];
        let p_nbr6 = wg_eco_qac_p4[prev_i].x
                   + wg_eco_qac_p4[next_i].x
                   + wg_eco_qac_p4[l2d].x
                   + wg_eco_qac_p4[r2d].x
                   + wg_eco_qac_p4[u2d].x
                   + wg_eco_qac_p4[d2d].x;
        let p_next = clamp(eco30_qac64_fdtd_pressure_step(cur_qac.x, p_prev, p_nbr6, 0.24, atm_damp), -64.0, 64.0);

        let w_nbr = select(0.0, 0.12, (ANVIL_HW_PROFILE >= 2u) && (eval_rec.sanctuary_redacted == 0u));
        let w_self = 1.0 - 2.0 * w_nbr;
        var next_rad = cur_rad * w_self + wg_eco_rad4[prev_i] * w_nbr + wg_eco_rad4[next_i] * w_nbr;

        if (ENABLE_KULISCH_DETERMINISM || (ANVIL_HW_PROFILE >= 5u)) {
            let t0 = cur_rad * w_self;
            let a1 = wg_eco_rad4[prev_i] * w_nbr;
            let s1 = t0 + a1;
            let c1 = select((a1 - s1) + t0, (t0 - s1) + a1, abs(t0) >= abs(a1));
            let a2 = wg_eco_rad4[next_i] * w_nbr;
            let s2 = s1 + a2;
            let c2 = select((a2 - s2) + s1, (s1 - s2) + a2, abs(s1) >= abs(a2));
            next_rad = max(s2 + (c1 + c2), vec4<f32>(0.0));
        }

        let next_qac = vec4<f32>(
            p_next,
            cur_qac.y * w_self + (wg_eco_qac_p4[prev_i].y + wg_eco_qac_p4[next_i].y) * w_nbr,
            cur_qac.z * w_self + (wg_eco_qac_p4[u2d].z + wg_eco_qac_p4[d2d].z) * w_nbr,
            cur_qac.w
        );
        let coupled_quv = wg_eco_stokes4[lid.x].xyz * w_self
                        + wg_eco_stokes4[prev_i].xyz * w_nbr
                        + wg_eco_stokes4[next_i].xyz * w_nbr;
        let mean_i = max(dot(next_rad, vec4<f32>(0.25)), 1.0e-5);
        let passive_quv = emf_enforce_stokes_passivity(mean_i, coupled_quv);

        workgroupBarrier();
        p_prev = cur_qac.x;
        coop_rad4 = next_rad;
        coop_qac4 = next_qac;
        coop_stokes = passive_quv;
        wg_eco_rad4[lid.x] = coop_rad4;
        wg_eco_stokes4[lid.x] = vec4<f32>(coop_stokes, eval_rec.stokes_quv_dolp.w);
        wg_eco_qac_p4[lid.x] = coop_qac4;
        wg_eco_qac_prev[lid.x] = p_prev;
        if (lid.x == 0u) {
            wg_eco_rad4[64u] = coop_rad4;
            wg_eco_stokes4[64u] = vec4<f32>(coop_stokes, eval_rec.stokes_quv_dolp.w);
            wg_eco_qac_p4[64u] = coop_qac4;
            wg_eco_qac_prev[64u] = p_prev;
        }
        workgroupBarrier();
    }

    let dp4_corr = eco_atmo_dp4a_correlation(atom_rec.electrochem_packed, coop_qac4);

    if (is_slot_live && (gid.x < out_emf_len)) {
        let sink_flux = emf_collapse_ecological_band_flux16(coop_rad4, lambdas_nm, 1.0);
        let sink_metric = select(
            eval_rec.diag_cloud_fire_mirage_ndsi.x,
            dot(sink_flux.uv_par_nir_lwir_wm2, vec4<f32>(0.25)) * 1.0e-3,
            EMF_OUTPUT_SINK_MODE == 1u
        );
        var out_emf_rec: Emf64WaveAtom;
        out_emf_rec.stokes_i = coop_rad4;
        out_emf_rec.stokes_q = vec4<f32>(coop_stokes.x);
        out_emf_rec.stokes_u = vec4<f32>(coop_stokes.y);
        out_emf_rec.log_lambda_stokes_v = vec4<f32>(
            log(max(lambdas_nm.x, 1.0)),
            eval_rec.kelvin_bortle_rain_leader.x,
            sink_metric + f32(ASSURANCE_CLASS) * 1.0e-4 + dp4_corr * 1.0e-5,
            coop_stokes.z
        );
        eco_out_emf[gid.x] = out_emf_rec;
    }

    if (is_slot_live && (gid.x < out_qac_len)) {
        let z0_imp = max(eval_rec.acoustic_vel_imp.w, 1.0);
        var out_qac_rec: Qac64AcousticAtom;
        out_qac_rec.pressure_bands_pa = coop_qac4;
        out_qac_rec.particle_vel_imp = vec4<f32>(coop_qac4.xyz / z0_imp, z0_imp);
        out_qac_rec.sh_hoa_order1 = vec4<f32>(
            0.70710678 * coop_qac4.x,
            coop_qac4.x * ray_dir.y,
            coop_qac4.x * ray_dir.z,
            coop_qac4.x * ray_dir.x
        );
        out_qac_rec.doppler_haptic = vec4<f32>(
            eval_rec.acoustic_doppler_haptic.x,
            eval_rec.acoustic_doppler_haptic.y,
            eval_rec.diag_cloud_fire_mirage_ndsi.w,
            eval_rec.acoustic_doppler_haptic.w
        );
        eco_out_qac[gid.x] = out_qac_rec;
    }
}

// ============================================================================
// STAGE 2 (@vertex): Zero-VBO 3-vertex fullscreen triangle.
// ============================================================================
@vertex
fn vs_eco_atmosphere_fullscreen(@builtin(vertex_index) vid: u32) -> EcoAtmosphereVsOut {
    var vs_out: EcoAtmosphereVsOut;
    vs_out.pos = vec4<f32>(fullscreen_triangle_ndc(vid), 0.0, 1.0);
    vs_out.uv = fullscreen_triangle_uv(vid);
    return vs_out;
}

// ============================================================================
// STAGE 3 (@fragment): Analytical fwidth AA + 100% ECO-17..32 Lenses + Oklab + AgX/ACES/PBR-Neutral + IGN Dither.
// Never touches var<storage, read_write> or var<workgroup> for H0 WebGL2 GLSL ES 3.00 parity.
// ============================================================================
@fragment
fn fs_eco_atmosphere_present(vs_in: EcoAtmosphereVsOut) -> @location(0) vec4<f32> {
    let res = max(eco_u.resolution_frame_dither.xy, vec2<f32>(1.0));
    let aspect = res.x / res.y;
    let p_screen = vec2<f32>((vs_in.uv.x * 2.0 - 1.0) * aspect, 1.0 - vs_in.uv.y * 2.0);
    let time_s = eco_u.time_exposure_grade.x;

    let cam_pos = select(
        eco_u.cam_pos_fov.xyz,
        vec3<f32>(0.0, 1.85, -4.5),
        dot(eco_u.cam_pos_fov.xyz, eco_u.cam_pos_fov.xyz) < 1.0e-5
    );
    let fov_s = max(eco_u.cam_pos_fov.w, 0.35);
    let ray_dir = safe_normalize3(
        vec3<f32>(p_screen.x, p_screen.y * 0.72 + 0.06, fov_s),
        vec3<f32>(0.0, 0.06, 1.0)
    );
    let sun_dir = safe_normalize3(eco_u.sun_dir_irradiance.xyz, vec3<f32>(0.38, 0.56, 0.74));

    // Unconditional fwidth / dpdx / dpdy analytical AA computed before any branching.
    let fw_horiz = max(fwidth(ray_dir.y) * 1.5, 1.5e-3);
    let horizon_aa = smoothstep(-fw_horiz, fw_horiz, ray_dir.y + 0.02);
    let sun_cos = dot(ray_dir, sun_dir);
    let fw_sun = max(fwidth(sun_cos), 1.5e-4);
    let sun_disk_aa = smoothstep(0.99935 - fw_sun, 0.99935 + fw_sun, sun_cos) * horizon_aa;

    let caustic_cells = worley2d_f1f2(p_screen * 9.5 + vec2<f32>(time_s * 0.14, -time_s * 0.11), 0.88);
    let caustic_dx = dpdx(caustic_cells.x);
    let caustic_dy = dpdy(caustic_cells.x);
    let caustic_fw = max(fwidth(caustic_cells.y - caustic_cells.x), 1.0e-4);
    let caustic_edge_aa = 1.0 - smoothstep(0.06 - caustic_fw, 0.06 + caustic_fw, caustic_cells.y - caustic_cells.x);

    let acoustic_rings_aa = aa_isoline_rings(length(p_screen - vec2<f32>(0.16, 0.24)) * 7.5 - time_s * 1.6, 1.0, 1.3);
    let schlieren_rings_aa = aa_isoline_rings((p_screen.y + caustic_dx * 2.5 - caustic_dy * 2.5) * 16.0, 1.0, 1.25);
    let grid_aa = aa_pristine_grid2d(p_screen * 4.5, vec2<f32>(0.014, 0.014));
    let tile_div_sdf = abs(fract(vs_in.uv.x * 16.0) - 0.5) - 0.485;
    let tile_border_aa = aa_sdf_stroke(tile_div_sdf, 0.012);
    let hatch_aa = aa_isoline_rings((vs_in.uv.x + vs_in.uv.y) * 44.0, 1.0, 1.25);
    let hud_ring_cov = aa_sdf_coverage(length(p_screen) - 0.92);

    // Read-only storage buffer fetches (lower cleanly to RGBA32UI usampler2D on H0 WebGL2).
    let atom_count = arrayLength(&eco_m64_atoms);
    let emf_count = arrayLength(&eco_incident_emf);
    let has_atom = atom_count > 0u;
    let has_wave = emf_count > 0u;
    let tile_idx = u32(clamp(floor(vs_in.uv.x * 16.0), 0.0, 15.0));

    var atom_rec: M64ConstitutiveAtom;
    if (has_atom) {
        atom_rec = eco_m64_atoms[min(tile_idx, max(atom_count, 1u) - 1u)];
    }

    var wave_rec: Emf64WaveAtom;
    if (has_wave) {
        wave_rec = eco_incident_emf[min(tile_idx, max(emf_count, 1u) - 1u)];
    } else {
        wave_rec.stokes_i = vec4<f32>(1.12, 1.18, 1.10, 0.94);
    }

    let req_arch = eco_u.dispatch_flags.x;
    let arch_id = select(req_arch, 16u, req_arch >= 16u);
    let lens_mode = select(eco_u.dispatch_flags.y, RENDER_LENS_MODE, RENDER_LENS_MODE != 0u);
    let frame_idx = u32(max(round(eco_u.resolution_frame_dither.z), 0.0));
    let lambdas_nm = emf_stratified_hero_wavelengths4(
        lens_mode,
        vs_in.pos.xy,
        f32(frame_idx & 63u),
        select(0.0, 0.35, ANVIL_HW_PROFILE >= 3u)
    );

    let dist_ocean = max((1.65 / max(abs(ray_dir.y) + 0.08, 0.08)), 0.4);
    let surf_pos = cam_pos + ray_dir * min(dist_ocean, 24.0);

    let eval_res = eco_atmo_evaluate_core(
        surf_pos,
        ray_dir,
        sun_dir,
        lambdas_nm,
        atom_rec,
        wave_rec,
        has_atom,
        has_wave,
        arch_id
    );

    let solar_disk_col4 = emf_planck_spectral_radiance4(lambdas_nm, 5778.0, 5778.0) * (sun_disk_aa * 10.5);
    let total_rad4 = eval_res.rad4 + solar_disk_col4 * (1.0 - clamp(eval_res.diag_cloud_fire_mirage_ndsi.x * 0.15, 0.0, 0.85));

    var wave_sample: EmfWaveSample;
    wave_sample.radiance4 = total_rad4;
    wave_sample.stokes_quv = eval_res.stokes_quv_dolp.xyz;
    wave_sample.kelvin_hint = eval_res.kelvin_bortle_rain_leader.x;
    wave_sample.band_mask = EMF_BAND_ALL_BIOPHYSICAL;
    wave_sample.source_class = EMF_SRC_CONSTITUTIVE_BIOPHYSICAL;

    let photopic_rgb = emf_collapse_tristimulus_rgba16f(total_rad4, lambdas_nm, vec4<f32>(1.0)).xyz;
    var scene_rgb = photopic_rgb;

    if (lens_mode == 1u) {
        // Marine / Pollinator UV-Blue optical penetration lens.
        scene_rgb = emf_project_standpoint_linear_srgb(
            wave_sample,
            lambdas_nm,
            EMF_STANDPOINT_POLLINATOR_UV_BG,
            hatch_aa
        );
    } else if (lens_mode == 2u) {
        // ECO-28: Wildfire flame & surface LWIR thermal ironbow lens.
        let lwir_t = clamp((eval_res.kelvin_bortle_rain_leader.x - 270.0) / 850.0 + eval_res.eco_flux_wm2.w * 1.5e-4, 0.0, 1.0);
        scene_rgb = emf_thermal_ironbow_linear(lwir_t);
    } else if (lens_mode == 3u) {
        // ECO-30 / ECO-31 / ECO-32: Outdoor Eco-Acoustic FDTD pressure + NDSI soundscape lens.
        let ndsi_t = clamp(0.5 + 0.5 * eval_res.diag_cloud_fire_mirage_ndsi.w, 0.0, 1.0);
        let ac_col = oklab_mix_linear(vec3<f32>(0.88, 0.24, 0.14), vec3<f32>(0.12, 0.92, 0.64), ndsi_t);
        scene_rgb = mix(photopic_rgb * 0.35, ac_col, 0.35 + 0.55 * acoustic_rings_aa);
    } else if (lens_mode == 4u) {
        // ECO-23 / ECO-24: Cloud Microphysics optical depth & rain autoconversion lens.
        let tau_t = clamp(eval_res.diag_cloud_fire_mirage_ndsi.x * 0.22, 0.0, 1.0);
        let rain_t = clamp(eval_res.kelvin_bortle_rain_leader.z * 2.5, 0.0, 1.0);
        let cloud_col = oklab_mix_linear(vec3<f32>(0.04, 0.08, 0.18), vec3<f32>(0.92, 0.96, 1.00), tau_t);
        scene_rgb = mix(cloud_col, vec3<f32>(0.22, 0.72, 1.05), rain_t * 0.65);
    } else if (lens_mode == 5u) {
        // Polarimetric Stokes sky / ocean Brewster lens.
        scene_rgb = emf_project_standpoint_linear_srgb(
            wave_sample,
            lambdas_nm,
            EMF_STANDPOINT_STOKES_POLARIMETRIC,
            hatch_aa
        );
    } else if (lens_mode == 6u) {
        // ECO-29: Mirage eikonal Schlieren refractive gradient lens.
        let grad_n = clamp(0.5 + eval_res.diag_cloud_fire_mirage_ndsi.z * 24.0, 0.0, 1.0);
        let schlieren_col = oklab_mix_linear(vec3<f32>(0.08, 0.18, 0.54), vec3<f32>(1.00, 0.74, 0.22), grad_n);
        scene_rgb = mix(photopic_rgb * 0.30, schlieren_col, 0.40 + 0.50 * schlieren_rings_aa);
    } else if (lens_mode >= 7u) {
        // Schema-134 + Ecological Band Audit lens.
        scene_rgb = emf_project_standpoint_linear_srgb(
            wave_sample,
            lambdas_nm,
            EMF_STANDPOINT_SCHEMA134_AUDIT,
            hatch_aa
        );
    }

    // Subtle analytical AA caustic accent below horizon and subtle calibration grid outside main ring.
    let water_caustic_accent = vec3<f32>(0.04, 0.14, 0.16) * caustic_edge_aa * (1.0 - horizon_aa) * 0.35;
    let diag_grid_accent = vec3<f32>(0.015, 0.025, 0.035) * grid_aa * (1.0 - hud_ring_cov) * 0.25;
    let strip_hint = select(0.0, tile_border_aa * 0.08, arch_id >= 16u);
    let composited = scene_rgb + water_caustic_accent + diag_grid_accent + vec3<f32>(strip_hint);
    let safe_scene = select(composited, vec3<f32>(0.045), eval_res.sanctuary_redacted != 0u);

    // Oklab perceptual grading -> AgX / ACES / PBR-Neutral tonemap -> Anvil sRGB encoding -> IGN triangular dithering.
    let graded = grade_oklab_perceptual(
        safe_scene,
        eco_u.time_exposure_grade.y,
        eco_u.time_exposure_grade.z,
        eco_u.time_exposure_grade.w
    );
    let curve_id = eco_u.dispatch_flags.z & 3u;
    let mapped = eco_atmo_tonemap_curve(graded, curve_id, 0.0);
    let encode_srgb = (COLOR_OUTPUT_ENCODING == 0u) || (COLOR_OUTPUT_ENCODING == 2u);
    let encoded = select(mapped, linear_to_srgb_exact(mapped), encode_srgb);

    let dither_tri = eco_atmo_ign_dither_triangle(vs_in.pos.xy, frame_idx);
    let dither_amp = eco_u.resolution_frame_dither.w / 255.0;
    let dither_rgb = vec3<f32>(dither_tri, -dither_tri * 0.85, dither_tri * 0.92) * dither_amp;
    return vec4<f32>(clamp(encoded + dither_rgb, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
