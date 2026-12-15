// Etalon WESL SOTA Three-Stage GPU Kernel Triad (`etalon::triads::sen_empirical`)
// WP-R5-03: 100% of SEN-01..14 (Dual-Band Waveform LiDAR, InSAR/SAR SBR Phaseogram,
// FDTD GPR Subsurface Radargram, Hyperspectral Pushbroom & Gas Plume Unmix,
// Neuromorphic DVS Event Twin, Differentiable Zernike Optical Calibration, Micro-CT Radon,
// Cooperative EnKF Assimilation, Fourier-Mellin PUF, AirCode Physical Steganography,
// 40 kHz Gor'kov Ultrasonic Trap, Fail-Closed Sanctuary Veil, Josang/GUM Epistemic Lens,
// and +1-Padded 65-Slot Workgroup Bit-Exact Kulisch Q32.32 Superaccumulator Tree Reduction).
//
// Standard: STD-ETALON-WESL-SOTA-2026-12-12
// Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.

import etalon::anvil::overrides;
import etalon::std::containers::{
    M64ConstitutiveAtom,
    Emf64WaveAtom,
    BifurcationContext16
};
import etalon::std::{
    math,
    color,
    noise,
    sdf_aa,
    emf_core,
    emf_observer
};
import etalon::domain::sense;

// 160-byte (10 x vec4) 16-byte-aligned uniform block (zero unpadded vec3 traps).
struct SenEmpiricalTriadUniforms {
    // [viewport_width_px, viewport_height_px, frame_index, dither_gain]
    resolution_frame_dither: vec4<f32>,
    // [time_s, exposure_ev, oklab_contrast, oklab_chroma]
    time_exposure_grade: vec4<f32>,
    // [lidar_range_m, water_depth_m, turbidity_kd, insar_los_disp_mm]
    lidar_insar_params: vec4<f32>,
    // [radar_wavelength_mm, gpr_eps_r1, gpr_eps_r2, gpr_sigma_sm]
    radar_gpr_params: vec4<f32>,
    // [plume_gas_conc, dvs_contrast_thresh_c, microct_i0_counts, microct_scatter_frac]
    hyperspectral_dvs_params: vec4<f32>,
    // [z4_defocus, z7_coma_x, z11_spherical, sensor_gain_bias]
    calibration_zernike_params: vec4<f32>,
    // [enkf_obs_bias, enkf_obs_var_r, stego_cavity_gap_mm, stego_mu_eff_per_mm]
    enkf_stego_params: vec4<f32>,
    // [gorkov_pressure_rms_pa, gorkov_vel_rms_ms, gorkov_bead_radius_mm, gum_type_b_sigma]
    gorkov_epistemic_params: vec4<f32>,
    // [josang_belief_prior, josang_disbelief_prior, josang_uncertainty_prior, kulisch_quant_scale]
    josang_prior_bdu_scale: vec4<f32>,
    // [archetype_selector_flags, lens_mode_0_7, tonemap_epistemic_flags, sanctuary_and_kulisch_flags]
    dispatch_sanctuary_flags: vec4<u32>,
};

struct SenEmpiricalVsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

// Pure vec4/scalar evaluation payload (zero vec3 alignment traps).
struct SenEmpiricalTriadEval {
    rad4: vec4<f32>,
    stokes_quv_dolp: vec4<f32>,
    lidar_sar_gpr4: vec4<f32>,
    unmix_sink2_or_preview4: vec4<f32>,
    dvs_cal_ct_grad4: vec4<f32>,
    enkf_puf_stego_gorkov4: vec4<f32>,
    josang_bdu_gum4: vec4<f32>,
    kulisch_q_ulp4: vec4<f32>,
    epistemic_primary: u32,
    sanctuary_redacted: u32,
    kulisch_sample_i32: i32,
    active_archetype: u32,
};

@group(0) @binding(0) var<uniform> sen_u: SenEmpiricalTriadUniforms;
@group(0) @binding(1) var<storage, read> sen_m64_atoms: array<M64ConstitutiveAtom>;
@group(0) @binding(2) var<storage, read> sen_incident_emf: array<Emf64WaveAtom>;
@group(0) @binding(3) var<storage, read> sen_bifurcation_ctx: array<BifurcationContext16>;
@group(0) @binding(4) var<storage, read_write> sen_out_emf: array<Emf64WaveAtom>;
@group(0) @binding(5) var<storage, read_write> sen_out_bifurcation: array<BifurcationContext16>;

// +1-padded 64-lane workgroup shared-memory tiles (64 + 1 = 65) eliminating shared bank conflicts.
// Strictly accessed ONLY inside @compute fn cs_sen_empirical_dispatch.
const SEN_EMP_WG_TILE_LEN: u32 = 65u;
var<workgroup> wg_sen_rad4: array<vec4<f32>, 65>;
var<workgroup> wg_sen_enkf_x_p: array<vec2<f32>, 65>;
var<workgroup> wg_sen_kulisch_q32_32: array<vec2<u32>, 65>;
var<workgroup> wg_sen_epistemic_tag: array<u32, 65>;

// ============================================================================
// ANVIL_HW_PROFILE (H5..H0) Explicit Hardware-Tier Scaling
// ============================================================================

fn sen_emp_gpr_fdtd_steps() -> u32 {
    var profile_steps: u32 = 4u;
    if (ANVIL_HW_PROFILE >= 5u) {
        profile_steps = 32u;
    } else if (ANVIL_HW_PROFILE == 4u) {
        profile_steps = 24u;
    } else if (ANVIL_HW_PROFILE == 3u) {
        profile_steps = 16u;
    } else if (ANVIL_HW_PROFILE == 2u) {
        profile_steps = 10u;
    } else if (ANVIL_HW_PROFILE == 1u) {
        profile_steps = 6u;
    }
    let fidelity_adj = select(profile_steps, max(profile_steps >> 1u, 2u), FIDELITY_TIER <= 1u);
    return clamp(min(fidelity_adj, max(MAX_VOLUMETRIC_STEPS, 4u)), 2u, 48u);
}

fn sen_emp_sbr_bounces() -> u32 {
    var bounces: u32 = 1u;
    if (ANVIL_HW_PROFILE >= 5u) {
        bounces = 6u;
    } else if (ANVIL_HW_PROFILE == 4u) {
        bounces = 5u;
    } else if (ANVIL_HW_PROFILE == 3u) {
        bounces = 4u;
    } else if (ANVIL_HW_PROFILE == 2u) {
        bounces = 3u;
    } else if (ANVIL_HW_PROFILE == 1u) {
        bounces = 2u;
    }
    return select(bounces, max(bounces >> 1u, 1u), FIDELITY_TIER == 0u);
}

fn sen_emp_radon_ct_steps() -> u32 {
    var steps: u32 = 4u;
    if (ANVIL_HW_PROFILE >= 5u) {
        steps = 24u;
    } else if (ANVIL_HW_PROFILE == 4u) {
        steps = 18u;
    } else if (ANVIL_HW_PROFILE == 3u) {
        steps = 12u;
    } else if (ANVIL_HW_PROFILE == 2u) {
        steps = 8u;
    } else if (ANVIL_HW_PROFILE == 1u) {
        steps = 6u;
    }
    let scaled = select(steps, max(steps >> 1u, 2u), FIDELITY_TIER <= 1u);
    return clamp(min(scaled, max(MAX_VOLUMETRIC_STEPS, 4u)), 2u, 32u);
}

fn sen_emp_kulisch_subsamples() -> u32 {
    var taps: u32 = 1u;
    if (ANVIL_HW_PROFILE >= 5u) {
        taps = 8u;
    } else if (ANVIL_HW_PROFILE == 4u) {
        taps = 6u;
    } else if (ANVIL_HW_PROFILE == 3u) {
        taps = 4u;
    } else if (ANVIL_HW_PROFILE == 2u) {
        taps = 3u;
    } else if (ANVIL_HW_PROFILE == 1u) {
        taps = 2u;
    }
    let boost = select(taps, max(taps, 4u), ENABLE_KULISCH_DETERMINISM || (ASSURANCE_CLASS >= 3u));
    return clamp(boost, 1u, 8u);
}

fn sen_emp_noise_octaves() -> u32 {
    if (ANVIL_HW_PROFILE >= 5u) {
        return 4u;
    }
    if (ANVIL_HW_PROFILE >= 3u) {
        return 3u;
    }
    return 2u;
}

// ============================================================================
// Pure Utility, 64-Bit Kulisch Combiner, Dual-Number Autodiff & Sanctuary Gate
// ============================================================================

// Associative, commutative 64-bit Q32.32 two's-complement vector addition (hi, lo).
fn sen_emp_kulisch_q32_32_add64(a_hi_lo: vec2<u32>, b_hi_lo: vec2<u32>) -> vec2<u32> {
    let new_lo = a_hi_lo.y + b_hi_lo.y;
    let carry = select(0u, 1u, new_lo < a_hi_lo.y);
    let new_hi = a_hi_lo.x + b_hi_lo.x + carry;
    return vec2<u32>(new_hi, new_lo);
}

// Convert Q32.32 (hi, lo) back to f32 without overflow for diagnostic ULP residual comparison.
fn sen_emp_kulisch_q32_32_to_f32(hi_lo: vec2<u32>) -> f32 {
    let is_neg = (hi_lo.x & 0x80000000u) != 0u;
    let inv_lo = (~hi_lo.y) + 1u;
    let borrow_inv = select(0u, 1u, hi_lo.y == 0u);
    let inv_hi = (~hi_lo.x) + borrow_inv;
    let mag_hi = select(hi_lo.x, inv_hi, is_neg);
    let mag_lo = select(hi_lo.y, inv_lo, is_neg);
    let hi_f = f32(mag_hi) * 65536.0;
    let lo_f = f32(mag_lo) * (1.0 / 65536.0);
    let mag = hi_f + lo_f;
    return select(mag, -mag, is_neg);
}

fn sen_emp_float_to_q16_16_i32(val: f32) -> i32 {
    return i32(clamp(round(val * 65536.0), -134217728.0, 134217728.0));
}

// Forward-mode dual number arithmetic: vec2<f32>(value, derivative).
fn sen_emp_dual_mul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(a.x * b.x, fma(a.x, b.y, a.y * b.x));
}

fn sen_emp_dual_sq(a: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(a.x * a.x, 2.0 * a.x * a.y);
}

fn sen_emp_dual_exp(a: vec2<f32>) -> vec2<f32> {
    let ex = exp(clamp(a.x, -20.0, 20.0));
    return vec2<f32>(ex, ex * a.y);
}

// Zero-mean triangular-PDF Interleaved Gradient Noise (IGN) sample in [-1.0, 1.0].
fn sen_emp_ign_dither_triangle(pixel_xy: vec2<f32>, frame_idx: u32) -> f32 {
    let phase0 = f32(frame_idx & 63u);
    let phase1 = f32((frame_idx + 17u) & 63u);
    let n0 = ign_noise(pixel_xy, phase0);
    let n1 = ign_noise(pixel_xy + vec2<f32>(17.0, 31.0), phase1);
    return n0 + n1 - 1.0;
}

// Fail-closed SEN-12 natural-person / restricted parcel Sanctuary predicate.
fn sen_emp_is_sanctuary_redacted(
    atom_epistemic_flags: u32,
    bif_mask_low: u32
) -> bool {
    let inside_restricted = ((sen_u.dispatch_sanctuary_flags.w & 1u) != 0u)
        || ((atom_epistemic_flags & 3u) != 0u)
        || ((bif_mask_low & 3u) != 0u);
    let has_custodian_grant = (sen_u.dispatch_sanctuary_flags.w & 2u) != 0u;
    return inside_restricted && (SANCTUARY_VIS_ONLY_GATE || (!has_custodian_grant));
}

// ============================================================================
// SEN-01..03: Dual-Band Waveform LiDAR, InSAR/SAR SBR, FDTD GPR Subsurface
// ============================================================================

fn sen_emp_eval_lidar_sar_gpr(
    p_world: vec3<f32>,
    v_world: vec3<f32>,
    atom: M64ConstitutiveAtom,
    time_s: f32
) -> vec4<f32> {
    let moist_por = unpack2x16unorm(atom.moisture_porosity_packed);
    let moist01 = clamp(moist_por.x, 0.02, 0.96);
    let por01 = clamp(moist_por.y, 0.04, 0.92);

    // SEN-01: Dual-band (1064nm NIR + 532nm bathymetric green) waveform LiDAR
    let base_range = max(sen_u.lidar_insar_params.x, 8.0) + p_world.z * 2.5;
    let water_depth = max(sen_u.lidar_insar_params.y, 0.25) * (0.45 + 0.55 * smoothstep(-0.3, 0.4, -p_world.y));
    let kd = max(sen_u.lidar_insar_params.z, 0.04);
    let bed_refl = clamp(0.18 + 0.55 * por01, 0.05, 0.92);
    let lidar_pair = sen01_dual_band_lidar_return(base_range, water_depth, kd, bed_refl);

    let sbr_bounces = sen_emp_sbr_bounces();
    var waveform_energy = 0.0;
    let inv_b = 1.0 / f32(max(sbr_bounces, 1u));
    for (var b_i: u32 = 0u; b_i < sbr_bounces; b_i = b_i + 1u) {
        let gate_phase = (f32(b_i) + 0.5) * inv_b;
        let d_surf = (fract(length(p_world.xy) * 1.4 - time_s * 0.25) - gate_phase * 0.35) * 6.5;
        let d_bed = (fract(length(p_world.xy) * 1.4 - time_s * 0.25) - (0.35 + gate_phase * 0.55)) * 5.2;
        waveform_energy = waveform_energy
            + lidar_pair.x * 18.0 * exp(-0.5 * (d_surf * d_surf)) * inv_b
            + lidar_pair.y * 42.0 * exp(-0.5 * (d_bed * d_bed)) * inv_b;
    }

    // SEN-02: InSAR / SAR Shooting-and-Bouncing Rays (SBR) multi-bounce phaseogram & coherence
    let los_disp = sen_u.lidar_insar_params.w
        + 14.0 * sin(p_world.x * 3.2 + time_s * 0.45) * cos(p_world.y * 2.6)
        + 6.5 * length(p_world.xy);
    let sar_wl_mm = max(sen_u.radar_gpr_params.x, 24.0);
    let wrapped_phase = sen02_insar_deformation_phase(los_disp, sar_wl_mm);

    var sbr_re = 0.0;
    var sbr_im = 0.0;
    var sbr_amp_sum = 0.0;
    let cos_inc = clamp(abs(dot(safe_normalize3(p_world + vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(0.0, 0.0, 1.0)), v_world)), 0.1, 1.0);
    for (var ray_b: u32 = 0u; ray_b < sbr_bounces; ray_b = ray_b + 1u) {
        let bounce_f = f32(ray_b);
        let bounce_att = exp(-0.38 * bounce_f) * (0.45 + 0.55 * cos_inc);
        let bounce_phi = wrapped_phase + bounce_f * 0.62 * sin(p_world.x * 4.0 - p_world.y * 3.0);
        sbr_re = sbr_re + bounce_att * cos(bounce_phi);
        sbr_im = sbr_im + bounce_att * sin(bounce_phi);
        sbr_amp_sum = sbr_amp_sum + bounce_att;
    }
    let sar_coherence = clamp(sqrt(sbr_re * sbr_re + sbr_im * sbr_im) / max(sbr_amp_sum, 1.0e-4), 0.0, 1.0);
    let insar_phase_norm = (atan2(sbr_im, sbr_re + 1.0e-6) + ETALON_PI) / ETALON_TAU;

    // SEN-03: FDTD 1D Yee-cell GPR subsurface permittivity strata & radargram echo
    let eps_r1 = max(sen_u.radar_gpr_params.y, 1.0);
    // Topp polynomial soil permittivity (branchless, zero negative pow)
    let eps_topp = 3.03 + 9.3 * moist01 + 146.0 * (moist01 * moist01) - 76.7 * (moist01 * moist01 * moist01);
    let eps_r2 = max(mix(sen_u.radar_gpr_params.z, eps_topp, 0.45), 1.2);
    let sigma_sm = max(sen_u.radar_gpr_params.w, 0.002);

    let yee_steps = sen_emp_gpr_fdtd_steps();
    let max_depth_m = 4.2;
    let dz = max_depth_m / f32(max(yee_steps, 1u));
    var e_yee = sin(ETALON_TAU * fract(time_s * 1.8 - length(p_world.xy) * 0.8));
    var h_yee = 0.0;
    var gpr_acc = 0.0;
    var gpr_twtt = 0.0;
    let c_courant = 0.48;
    for (var y_i: u32 = 0u; y_i < yee_steps; y_i = y_i + 1u) {
        let z_m = (f32(y_i) + 0.5) * dz;
        let eps_strata = mix(eps_r1, eps_r2, smoothstep(0.6, 2.8, z_m + 0.35 * sin(p_world.x * 3.5)));
        let damp = exp(-sigma_sm * dz * 12.0);
        h_yee = h_yee - c_courant * e_yee;
        e_yee = (e_yee * damp) - (c_courant / sqrt(eps_strata)) * h_yee;
        let echo_pair = sen03_gpr_subsurface_echo(eps_r1, eps_strata, z_m, sigma_sm);
        gpr_acc = gpr_acc + echo_pair.x * e_yee * (1.0 / f32(max(yee_steps, 1u)));
        gpr_twtt = max(gpr_twtt, echo_pair.y);
    }

    return vec4<f32>(
        clamp(waveform_energy, 0.0, 4.0),
        insar_phase_norm,
        sar_coherence,
        clamp(abs(gpr_acc) * 4.5 + gpr_twtt * 0.008, 0.0, 2.5)
    );
}

// ============================================================================
// SEN-04..07: Hyperspectral Twin, DVS Event Camera, Differentiable Zernike Calibration, Micro-CT
// ============================================================================

fn sen_emp_eval_hyperspectral_dvs_cal_ct(
    p_world: vec3<f32>,
    lambdas_nm: vec4<f32>,
    atom: M64ConstitutiveAtom,
    wave: Emf64WaveAtom,
    time_s: f32
) -> mat2x4<f32> {
    let moist_por = unpack2x16unorm(atom.moisture_porosity_packed);
    let veg_hint = clamp(moist_por.x, 0.05, 0.95);
    let soil_hint = clamp(moist_por.y, 0.05, 0.95);

    // SEN-04: Pushbroom hyperspectral measured spectrum + Beer-Lambert gas plume modulation
    let plume_conc = max(sen_u.hyperspectral_dvs_params.x, 0.0);
    let d_plume = length(p_world.xy - vec2<f32>(0.18 * sin(time_s * 0.4), 0.12));
    let plume_tau = plume_conc * exp(-d_plume * d_plume * 4.5);
    let ch4_absorb4 = exp(-plume_tau * vec4<f32>(0.04, 0.08, 0.22, 0.68));

    let endmember_veg4 = vec4<f32>(0.06, 0.16, 0.48, 0.22);
    let endmember_soil4 = vec4<f32>(0.14, 0.24, 0.34, 0.38);
    let endmember_water4 = vec4<f32>(0.09, 0.06, 0.02, 0.01);

    let wave_norm4 = clamp(max(wave.stokes_i, vec4<f32>(0.05)) * 0.28, vec4<f32>(0.02), vec4<f32>(0.95));
    let true_mix = safe_normalize3(vec3<f32>(veg_hint, soil_hint, 0.25), vec3<f32>(0.5, 0.35, 0.15));
    let syn_refl4 = endmember_veg4 * true_mix.x + endmember_soil4 * true_mix.y + endmember_water4 * true_mix.z;
    let measured_refl4 = mix(syn_refl4, wave_norm4, 0.35) * ch4_absorb4;

    // Canonical Sink-2 gated unmix (strictly zero unless EMF_OUTPUT_SINK_MODE == 2u; never bypass on compute egress)
    let sink2_unmix4 = sen04_sink2_hyperspectral_unmix4(
        measured_refl4,
        endmember_veg4,
        endmember_soil4,
        endmember_water4
    );
    let effective_unmix4 = sink2_unmix4;

    // SEN-05: Neuromorphic DVS log-luminance asynchronous event spike (+1 / 0 / -1)
    let luma_base = max(dot(measured_refl4, vec4<f32>(0.2126, 0.7152, 0.0722, 0.05)), 1.0e-3);
    let wave_motion = sin(p_world.x * 11.0 + time_s * 4.2) * cos(p_world.y * 9.0 - time_s * 3.1);
    let curr_luma = max(luma_base * (1.0 + 0.42 * wave_motion), 1.0e-3);
    let ref_luma = max(luma_base * (1.0 + 0.42 * sin(p_world.x * 11.0 + (time_s - 0.033) * 4.2) * cos(p_world.y * 9.0 - (time_s - 0.033) * 3.1)), 1.0e-3);
    let dvs_c = clamp(sen_u.hyperspectral_dvs_params.y, 0.05, 0.65);
    let dvs_spike = sen05_dvs_log_luminance_event(curr_luma, ref_luma, dvs_c);

    // SEN-06: Zernike Optical Lens Aberration PSF + Forward-Mode Dual-Number Differentiable Calibration
    let pupil_xy = clamp(p_world.xy * 0.85, vec2<f32>(-0.95), vec2<f32>(0.95));
    let z4 = sen_u.calibration_zernike_params.x;
    let z7 = sen_u.calibration_zernike_params.y;
    let z11 = sen_u.calibration_zernike_params.z;
    let sensor_gain = max(sen_u.calibration_zernike_params.w, 0.2);

    let w_zernike = sen06_zernike_wavefront_aberration(pupil_xy, z4, z7, z11);
    let r2_p = clamp(dot(pupil_xy, pupil_xy), 0.0, 1.0);
    let dw_dz4 = 1.7320508 * (2.0 * r2_p - 1.0);
    let dw_dz7 = 2.8284271 * (3.0 * r2_p - 2.0) * pupil_xy.x;
    let dw_dz11 = 2.2360680 * (6.0 * r2_p * r2_p - 6.0 * r2_p + 1.0);

    // Propagate dual values through Marechal Strehl exp(-k * W^2) and radiometric model
    let k_marechal = 0.95;
    let w_dual = vec2<f32>(w_zernike, 1.0);
    let w2_dual = sen_emp_dual_sq(w_dual);
    let strehl_dual = sen_emp_dual_exp(vec2<f32>(-k_marechal * w2_dual.x, -k_marechal * w2_dual.y));
    let rad_w_dual = sen_emp_dual_mul(vec2<f32>(sensor_gain * curr_luma, 0.0), strehl_dual);
    let rad_gain_dual = sen_emp_dual_mul(vec2<f32>(sensor_gain, 1.0), vec2<f32>(strehl_dual.x * curr_luma, 0.0));
    let cal_residual = rad_w_dual.x - curr_luma;
    let dloss_dw = cal_residual * rad_w_dual.y;
    let dloss_dz4 = dloss_dw * dw_dz4;
    let dloss_dz7 = dloss_dw * dw_dz7;
    let dloss_dz11 = dloss_dw * dw_dz11;
    let dloss_dgain = cal_residual * rad_gain_dual.y;
    let autodiff_grad_mag = sqrt(
        dloss_dz4 * dloss_dz4
        + dloss_dz7 * dloss_dz7
        + dloss_dz11 * dloss_dz11
        + dloss_dgain * dloss_dgain
    );

    // SEN-07: Micro-CT cone-beam Radon forward line integral across heterogeneous phantom
    let ct_steps = sen_emp_radon_ct_steps();
    let i0_counts = max(sen_u.hyperspectral_dvs_params.z, 100.0);
    let scatter_frac = clamp(sen_u.hyperspectral_dvs_params.w, 0.0, 0.25);
    let atom_density_scale = clamp(select(1.2, atom.density_kg_m3 * 0.001, atom.density_kg_m3 > 10.0), 0.35, 3.8);
    var line_mu = 0.0;
    let ct_ds = 2.0 / f32(max(ct_steps, 1u));
    for (var s_i: u32 = 0u; s_i < ct_steps; s_i = s_i + 1u) {
        let z_ct = -1.0 + (f32(s_i) + 0.5) * ct_ds;
        let r_ct = length(vec3<f32>(p_world.xy, z_ct));
        let core_mask = 1.0 - smoothstep(0.28, 0.36, length(vec3<f32>(p_world.x - 0.12, p_world.y, z_ct)));
        let shell_mask = 1.0 - smoothstep(0.68, 0.78, r_ct);
        let mu_local = (0.38 * shell_mask + 1.45 * core_mask) * atom_density_scale;
        line_mu = line_mu + mu_local * ct_ds;
    }
    let ct_pair = sen07_microct_radon_attenuation(i0_counts, line_mu, scatter_frac);
    let cal_psf_out = strehl_dual.x * (0.65 + 0.35 * sin(lambdas_nm.y * 0.01));

    return mat2x4<f32>(
        effective_unmix4,
        vec4<f32>(dvs_spike, cal_psf_out, ct_pair.y, clamp(autodiff_grad_mag, 0.0, 4.0))
    );
}

// ============================================================================
// SEN-09..11: Fourier-Mellin PUF, AirCode Stego Cavity, 40 kHz Gor'kov Trap
// ============================================================================

fn sen_emp_eval_puf_stego_gorkov(
    p_world: vec3<f32>,
    uv: vec2<f32>,
    lambdas_nm: vec4<f32>,
    atom: M64ConstitutiveAtom,
    time_s: f32
) -> vec4<f32> {
    // SEN-09: Fourier-Mellin log-polar PUF visual anchor invariant correlation
    let lp_uv = sen09_fourier_mellin_logpolar_uv(uv, vec2<f32>(0.5, 0.5), 0.04, 0.72);
    let qhash_seed_a = f32(atom.ontology_qhash_low & 255u) * 0.02454369;
    let qhash_seed_b = f32((atom.ontology_qhash_low >> 8u) & 255u) * 0.02454369;
    let puf_corr = 0.5 + 0.5 * cos(lp_uv.x * ETALON_TAU * 3.0 + qhash_seed_a) * cos(lp_uv.y * ETALON_TAU * 5.0 + qhash_seed_b);

    // SEN-10: Physical steganography AirCode subsurface optical cavity contrast across 4 bands
    let gap_mm = max(sen_u.enkf_stego_params.z, 0.05) * (0.75 + 0.5 * puf_corr);
    let mu_eff = max(sen_u.enkf_stego_params.w, 0.08);
    let bit_gate = select(0.65, 1.0, ((atom.ontology_qhash_high ^ u32(floor(lp_uv.y * 16.0))) & 1u) != 0u);
    let c0 = sen10_stego_aircode_cavity_contrast(gap_mm, lambdas_nm.x, mu_eff);
    let c1 = sen10_stego_aircode_cavity_contrast(gap_mm, lambdas_nm.y, mu_eff);
    let c2 = sen10_stego_aircode_cavity_contrast(gap_mm, lambdas_nm.z, mu_eff);
    let c3 = sen10_stego_aircode_cavity_contrast(gap_mm, lambdas_nm.w, mu_eff);
    let stego_contrast = (c0 + c1 + c2 + c3) * 0.25 * bit_gate;

    // SEN-11: 40 kHz phased-array ultrasonic Gor'kov radiation trap potential
    let k_us = ETALON_TAU * 40000.0 / 343.0;
    let standing_phase = k_us * (p_world.x * 0.024 + p_world.z * 0.018) + time_s * 1.6;
    let p_rms = max(sen_u.gorkov_epistemic_params.x, 40.0) * abs(cos(standing_phase));
    let v_rms = max(sen_u.gorkov_epistemic_params.y, 0.1) * abs(sin(standing_phase));
    let bead_mm = clamp(sen_u.gorkov_epistemic_params.z, 0.2, 6.0);
    let gorkov_uj = sen11_gorkov_ultrasonic_potential(p_rms, v_rms, bead_mm);

    return vec4<f32>(puf_corr, stego_contrast, gorkov_uj, lp_uv.x);
}

// ============================================================================
// Unified Stage-Agnostic Evaluator Covering ALL 14 Archetypes SEN-01..14
// ============================================================================

fn sen_emp_evaluate_core(
    p_world: vec3<f32>,
    n_world: vec3<f32>,
    v_world: vec3<f32>,
    uv: vec2<f32>,
    lambdas_nm: vec4<f32>,
    atom: M64ConstitutiveAtom,
    wave: Emf64WaveAtom,
    bif: BifurcationContext16,
    enkf_ens_var_p: f32,
    arch_sel: u32
) -> SenEmpiricalTriadEval {
    let time_s = sen_u.time_exposure_grade.x;
    let n = safe_normalize3(n_world, vec3<f32>(0.0, 0.0, 1.0));
    let v = safe_normalize3(v_world, vec3<f32>(0.0, 0.0, 1.0));

    let lsg4 = sen_emp_eval_lidar_sar_gpr(p_world, v, atom, time_s);
    let hdcc_mat = sen_emp_eval_hyperspectral_dvs_cal_ct(p_world, lambdas_nm, atom, wave, time_s);
    let unmix4 = hdcc_mat[0];
    let dvs_cal_ct4 = hdcc_mat[1];
    let psg4 = sen_emp_eval_puf_stego_gorkov(p_world, uv, lambdas_nm, atom, time_s);

    // SEN-08: Ensemble Kalman Filter (EnKF) innovation update using ensemble forecast & variance
    let forecast_x = 0.45 * lsg4.x + 0.35 * unmix4.x + 0.20 * psg4.x;
    let obs_y = forecast_x + sen_u.enkf_stego_params.x + 0.08 * sin(p_world.x * 5.0 - time_s * 1.4);
    let var_r = max(sen_u.enkf_stego_params.y, 1.0e-3);
    let enkf_ap = sen08_enkf_innovation_update(forecast_x, obs_y, max(enkf_ens_var_p, 1.0e-4), var_r);
    let innovation_res = obs_y - forecast_x;

    // SEN-13: Josang Subjective Logic (b, d, u) & GUM Type-A + Type-B combined uncertainty
    let type_a_sigma = sqrt(max(enkf_ap.y, 0.0));
    let type_b_sigma = max(sen_u.gorkov_epistemic_params.w, 0.0);
    let gum_sigma_norm = clamp(sqrt(type_a_sigma * type_a_sigma + type_b_sigma * type_b_sigma), 0.0, 1.0);
    let conf_alpha = clamp(bif.confidence_alpha, 0.0, 1.0);
    let prior_b = max(sen_u.josang_prior_bdu_scale.x, 0.0) * (0.4 + 0.6 * conf_alpha);
    let prior_d = max(sen_u.josang_prior_bdu_scale.y, 0.0) * (0.5 + 0.5 * abs(innovation_res));
    let prior_u = max(sen_u.josang_prior_bdu_scale.z, 0.0) + gum_sigma_norm * 0.65;
    let sum_bdu = max(prior_b + prior_d + prior_u, 1.0e-5);
    let bdu = vec3<f32>(prior_b, prior_d, prior_u) / sum_bdu;

    // SEN-12: Fail-closed natural-person / restricted parcel Sanctuary predicate
    let redacted = sen_emp_is_sanctuary_redacted(atom.epistemic_flags, bif.mask_low);

    // SEN-14: Multi-tap deterministic Q32.32 Kulisch accumulation + ULP diff oracle
    let kul_taps = sen_emp_kulisch_subsamples();
    let quant_scale = max(sen_u.josang_prior_bdu_scale.w, 1.0);
    var kul_acc = vec2<u32>(0u, 0u);
    var naive_f32_sum = 0.0;
    let inv_taps = 1.0 / f32(max(kul_taps, 1u));
    for (var k_i: u32 = 0u; k_i < kul_taps; k_i = k_i + 1u) {
        let tap_val = (enkf_ap.x * 0.4 + lsg4.x * 0.25 + dvs_cal_ct4.z * 0.15 + psg4.y * 0.20) * inv_taps
            + 0.01 * sin(f32(k_i) * 1.37 + p_world.x * 2.0);
        let q_i32 = sen_emp_float_to_q16_16_i32(tap_val * quant_scale);
        kul_acc = sen14_kulisch_q32_32_add(kul_acc, q_i32);
        naive_f32_sum = naive_f32_sum + tap_val * quant_scale;
    }
    let kul_f32 = sen_emp_kulisch_q32_32_to_f32(kul_acc);
    let ulp_diff = abs(naive_f32_sum - kul_f32);
    let primary_q_i32 = select(sen_emp_float_to_q16_16_i32((enkf_ap.x + lsg4.x * 0.25) * quant_scale), 0, redacted);

    // Spectral EMF radiance synthesis across all 14 empirical metrology channels
    let opt_ior = unpack2x16float(atom.optical_ior_packed);
    let mat_ior = select(1.48, clamp(opt_ior.x, 1.15, 2.5), opt_ior.x > 1.1);
    let cos_nv = clamp(dot(n, v), 0.05, 1.0);
    let fres = sen_emp_fresnel_schlick_safe(cos_nv, mat_ior);

    let lidar_rad4 = vec4<f32>(0.08, 0.92, 0.24, 0.45) * lsg4.x + vec4<f32>(0.22, 0.18, 0.72, 0.35) * lsg4.z;
    let gpr_rad4 = vec4<f32>(0.85, 0.42, 0.18, 0.12) * lsg4.w;
    let hyp_rad4 = unmix4 * 1.15 + vec4<f32>(0.18, 0.44, 0.88, 0.62) * dvs_cal_ct4.y;
    let puf_rad4 = vec4<f32>(0.32, 0.68, 0.86, 0.54) * psg4.x + vec4<f32>(0.74, 0.56, 0.18, 0.28) * psg4.y;
    let ct_rad4 = vec4<f32>(0.55, 0.72, 0.85, 0.92) * clamp(dvs_cal_ct4.z * 0.45, 0.05, 1.6);

    let composite_rad4 = (lidar_rad4 * 0.35 + gpr_rad4 * 0.22 + hyp_rad4 * 0.32 + puf_rad4 * 0.25 + ct_rad4 * 0.20)
        * (0.75 + 0.35 * fres)
        * max(wave.stokes_i, vec4<f32>(0.25));

    let local_arch = arch_sel & 15u;
    let is_composite = (arch_sel >= 14u) || ((sen_u.dispatch_sanctuary_flags.x & 65536u) != 0u);
    var selected_rad4 = composite_rad4;
    if (!is_composite) {
        selected_rad4 = select(selected_rad4, lidar_rad4, local_arch <= 1u);
        selected_rad4 = select(selected_rad4, gpr_rad4, local_arch == 2u);
        selected_rad4 = select(selected_rad4, hyp_rad4, (local_arch >= 3u) && (local_arch <= 5u));
        selected_rad4 = select(selected_rad4, ct_rad4, (local_arch >= 6u) && (local_arch <= 7u));
        selected_rad4 = select(selected_rad4, puf_rad4, (local_arch >= 8u) && (local_arch <= 10u));
    }

    // Polarimetric Stokes (Q, U, V) constrained by physical passivity I^2 >= Q^2 + U^2 + V^2
    let pol_angle = lsg4.y * ETALON_TAU;
    let raw_quv = vec3<f32>(
        lsg4.z * cos(2.0 * pol_angle) * 0.45,
        lsg4.z * sin(2.0 * pol_angle) * 0.45,
        select(0.0, psg4.y * 0.18, ENABLE_SPECTRAL_STOKES_EMF || (ANVIL_HW_PROFILE >= 4u))
    );
    let safe_rad4 = select(max(selected_rad4, vec4<f32>(0.0)), vec4<f32>(0.045), redacted);
    let mean_i = max(dot(safe_rad4, vec4<f32>(0.25)), 1.0e-5);
    let safe_quv = select(emf_enforce_stokes_passivity(mean_i, raw_quv), vec3<f32>(0.0), redacted);
    let dolp = clamp(length(safe_quv.xy) / mean_i, 0.0, 1.0);

    let uniform_ep = (sen_u.dispatch_sanctuary_flags.z >> 2u) & 3u;
    let ep_primary = select(uniform_ep, bif.epistemic_primary & 3u, (bif.epistemic_primary & 3u) != 0u || (bif.mask_low != 0u));

    var eval_out: SenEmpiricalTriadEval;
    eval_out.rad4 = safe_rad4;
    eval_out.stokes_quv_dolp = vec4<f32>(safe_quv, dolp);
    eval_out.lidar_sar_gpr4 = select(lsg4, vec4<f32>(0.0), redacted);
    eval_out.unmix_sink2_or_preview4 = select(unmix4, vec4<f32>(0.0), redacted);
    eval_out.dvs_cal_ct_grad4 = select(dvs_cal_ct4, vec4<f32>(0.0), redacted);
    eval_out.enkf_puf_stego_gorkov4 = select(vec4<f32>(enkf_ap.x, psg4.x, psg4.y, psg4.z), vec4<f32>(0.0), redacted);
    eval_out.josang_bdu_gum4 = select(
        vec4<f32>(bdu, gum_sigma_norm),
        vec4<f32>(0.0, 0.0, 1.0, 1.0),
        redacted
    );
    eval_out.kulisch_q_ulp4 = select(
        vec4<f32>(
            f32(kul_acc.x & 65535u),
            f32(kul_acc.y & 65535u),
            ulp_diff,
            enkf_ap.y
        ),
        vec4<f32>(0.0),
        redacted
    );
    eval_out.epistemic_primary = ep_primary;
    eval_out.sanctuary_redacted = select(0u, 1u, redacted);
    eval_out.kulisch_sample_i32 = primary_q_i32;
    eval_out.active_archetype = local_arch;
    return eval_out;
}

// Branchless Schlick dielectric Fresnel helper without pow() (uses 5-power multiply).
fn sen_emp_fresnel_schlick_safe(cos_theta: f32, ior: f32) -> f32 {
    let r_num = (ior - 1.0) / max(ior + 1.0, 1.0e-4);
    let r0 = r_num * r_num;
    let m = clamp(1.0 - clamp(cos_theta, 0.0, 1.0), 0.0, 1.0);
    let m2 = m * m;
    return r0 + (1.0 - r0) * (m2 * m2 * m);
}

// ============================================================================
// Stage 1 (@compute): EnKF Assimilation + Cooperative +1-Padded 65-Slot
// Bit-Exact Kulisch Q32.32 Superaccumulator Tree Reduction
// ============================================================================

@compute @workgroup_size(64, 1, 1)
fn cs_sen_empirical_dispatch(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>
) {
    let out_emf_len = arrayLength(&sen_out_emf);
    if (out_emf_len == 0u) {
        return;
    }
    let lane_valid = gid.x < out_emf_len;
    let safe_idx = min(gid.x, out_emf_len - 1u);

    let atom_len = arrayLength(&sen_m64_atoms);
    let emf_in_len = arrayLength(&sen_incident_emf);
    let bif_len = arrayLength(&sen_bifurcation_ctx);
    let out_bif_len = arrayLength(&sen_out_bifurcation);

    var atom: M64ConstitutiveAtom;
    if (atom_len > 0u) {
        atom = sen_m64_atoms[min(safe_idx, atom_len - 1u)];
    } else {
        atom.density_kg_m3 = 1850.0;
        atom.epistemic_flags = sen_u.dispatch_sanctuary_flags.w;
    }

    var wave: Emf64WaveAtom;
    if (emf_in_len > 0u) {
        wave = sen_incident_emf[min(safe_idx, emf_in_len - 1u)];
    } else {
        wave.stokes_i = vec4<f32>(1.05, 1.18, 1.12, 0.96);
    }

    var bif: BifurcationContext16;
    if (bif_len > 0u) {
        bif = sen_bifurcation_ctx[min(safe_idx, bif_len - 1u)];
    } else {
        bif.mask_low = atom.epistemic_flags;
        bif.mask_high = atom.ontology_qhash_low;
        bif.epistemic_primary = (sen_u.dispatch_sanctuary_flags.z >> 2u) & 3u;
        bif.confidence_alpha = 0.85;
    }

    let per_atom_op = (sen_u.dispatch_sanctuary_flags.z & 16u) != 0u;
    let atom_arch = (atom.epistemic_flags >> 16u) & 15u;
    let arch_sel = select(sen_u.dispatch_sanctuary_flags.x, atom_arch, per_atom_op);

    let phase = f32(safe_idx & 63u) * (ETALON_TAU / 64.0);
    let p_world = vec3<f32>(0.36 * cos(phase), 0.30 * sin(phase * 2.0), 0.18 * sin(phase));
    let n_fiber = oct_decode_normal(unpack2x16snorm(atom.fiber_axis_oct));
    let n_world = safe_normalize3(mix(safe_normalize3(p_world, vec3<f32>(0.0, 0.0, 1.0)), n_fiber, 0.35), vec3<f32>(0.0, 0.0, 1.0));
    let v_world = safe_normalize3(vec3<f32>(0.12, 0.18, 1.0), vec3<f32>(0.0, 0.0, 1.0));
    let uv = vec2<f32>((f32(lid.x & 7u) + 0.5) * 0.125, (f32(lid.x >> 3u) + 0.5) * 0.125);
    let lambdas_nm = emf_stratified_hero_wavelengths4(
        EMF_STANDPOINT_PHOTOPIC_CIE1931,
        vec2<f32>(f32(gid.x & 63u) + 0.5, f32(gid.x >> 6u) + 0.5),
        sen_u.resolution_frame_dither.z,
        select(0.0, 0.35, ANVIL_HW_PROFILE >= 3u)
    );

    // Pre-pass forecast scalar for cooperative workgroup EnKF ensemble covariance
    let init_eval = sen_emp_evaluate_core(p_world, n_world, v_world, uv, lambdas_nm, atom, wave, bif, 0.08, arch_sel);
    let forecast_member = select(init_eval.enkf_puf_stego_gorkov4.x, 0.0, init_eval.sanctuary_redacted != 0u);
    let tag_val = (init_eval.epistemic_primary & 3u) | (init_eval.sanctuary_redacted << 8u);

    wg_sen_rad4[lid.x] = init_eval.rad4;
    wg_sen_enkf_x_p[lid.x] = vec2<f32>(forecast_member, forecast_member * forecast_member);
    wg_sen_epistemic_tag[lid.x] = tag_val;
    wg_sen_kulisch_q32_32[lid.x] = sen14_kulisch_q32_32_add(vec2<u32>(0u, 0u), init_eval.kulisch_sample_i32);
    if (lid.x == 63u) {
        wg_sen_rad4[64u] = init_eval.rad4;
        wg_sen_enkf_x_p[64u] = vec2<f32>(0.0, 0.0);
        wg_sen_epistemic_tag[64u] = tag_val;
        wg_sen_kulisch_q32_32[64u] = vec2<u32>(0u, 0u);
    }
    workgroupBarrier();

    // Cooperative 64-lane binary tree reduction for bit-exact Kulisch Q32.32 superaccumulator
    // and EnKF ensemble sample moments (uniform barrier execution across all 64 lanes).
    for (var stride: u32 = 32u; stride > 0u; stride = stride >> 1u) {
        if (lid.x < stride) {
            wg_sen_kulisch_q32_32[lid.x] = sen_emp_kulisch_q32_32_add64(
                wg_sen_kulisch_q32_32[lid.x],
                wg_sen_kulisch_q32_32[lid.x + stride]
            );
            wg_sen_enkf_x_p[lid.x] = wg_sen_enkf_x_p[lid.x] + wg_sen_enkf_x_p[lid.x + stride];
        }
        workgroupBarrier();
    }

    if (lid.x == 0u) {
        wg_sen_kulisch_q32_32[64u] = wg_sen_kulisch_q32_32[0u];
        wg_sen_enkf_x_p[64u] = wg_sen_enkf_x_p[0u] * (1.0 / 64.0);
    }
    workgroupBarrier();

    let wg_kulisch_hi_lo = wg_sen_kulisch_q32_32[64u];
    let ens_mean = wg_sen_enkf_x_p[64u].x;
    let ens_m2 = wg_sen_enkf_x_p[64u].y;
    let ens_var_p = clamp(ens_m2 - ens_mean * ens_mean, 1.0e-4, 4.0);

    // Re-evaluate SEN-08 EnKF update with true cooperative ensemble variance (when H2+ active)
    let eff_var_p = select(0.08, ens_var_p, ANVIL_HW_PROFILE >= 2u);
    let post_enkf = sen08_enkf_innovation_update(
        forecast_member,
        forecast_member + sen_u.enkf_stego_params.x,
        eff_var_p,
        max(sen_u.enkf_stego_params.y, 1.0e-3)
    );

    // Seam-locked lateral cooperative smoothing across +1-padded tile (zero Sanctuary leakage)
    var final_rad4 = init_eval.rad4;
    if ((ANVIL_HW_PROFILE >= 3u) && (init_eval.sanctuary_redacted == 0u)) {
        let prev_i = select(0u, lid.x - 1u, lid.x > 0u);
        let next_i = lid.x + 1u;
        let w_l = select(0.0, 0.14, wg_sen_epistemic_tag[prev_i] == tag_val);
        let w_r = select(0.0, 0.14, wg_sen_epistemic_tag[next_i] == tag_val);
        let w_s = 1.0 - w_l - w_r;
        final_rad4 = init_eval.rad4 * w_s + wg_sen_rad4[prev_i] * w_l + wg_sen_rad4[next_i] * w_r;
    }

    let use_kulisch_seal = ENABLE_KULISCH_DETERMINISM
        || (ASSURANCE_CLASS >= 3u)
        || (ANVIL_HW_PROFILE >= 4u)
        || ((sen_u.dispatch_sanctuary_flags.w & 4u) != 0u);
    let kulisch_mean = sen_emp_kulisch_q32_32_to_f32(wg_kulisch_hi_lo) * (1.0 / 64.0);
    let final_stokes_quv = select(init_eval.stokes_quv_dolp.xyz, vec3<f32>(0.0), init_eval.sanctuary_redacted != 0u);

    if (lane_valid) {
        var out_emf_rec: Emf64WaveAtom;
        out_emf_rec.stokes_i = max(final_rad4, vec4<f32>(0.0));
        out_emf_rec.stokes_q = vec4<f32>(final_stokes_quv.x);
        out_emf_rec.stokes_u = vec4<f32>(final_stokes_quv.y);
        out_emf_rec.log_lambda_stokes_v = vec4<f32>(
            log(max(lambdas_nm.x, 1.0)),
            select(post_enkf.x, kulisch_mean * 1.0e-3, use_kulisch_seal && (init_eval.sanctuary_redacted == 0u)),
            select(init_eval.unmix_sink2_or_preview4.w, 0.0, init_eval.sanctuary_redacted != 0u),
            final_stokes_quv.z
        );
        sen_out_emf[safe_idx] = out_emf_rec;

        if (safe_idx < out_bif_len) {
            var out_bif_rec: BifurcationContext16;
            out_bif_rec.mask_low = select(wg_kulisch_hi_lo.y, 0u, init_eval.sanctuary_redacted != 0u);
            out_bif_rec.mask_high = select(wg_kulisch_hi_lo.x, 0u, init_eval.sanctuary_redacted != 0u);
            out_bif_rec.epistemic_primary = init_eval.epistemic_primary;
            out_bif_rec.confidence_alpha = clamp(1.0 - init_eval.josang_bdu_gum4.w, 0.0, 1.0);
            sen_out_bifurcation[safe_idx] = out_bif_rec;
        }
    }
}

// ============================================================================
// Stage 2 (@vertex): Zero-VBO 3-Vertex Fullscreen Triangle
// ============================================================================

@vertex
fn vs_sen_empirical_fullscreen(@builtin(vertex_index) vid: u32) -> SenEmpiricalVsOut {
    var vs_out: SenEmpiricalVsOut;
    vs_out.pos = vec4<f32>(fullscreen_triangle_ndc(vid), 0.0, 1.0);
    vs_out.uv = fullscreen_triangle_uv(vid);
    return vs_out;
}

// ============================================================================
// Stage 3 (@fragment): Unconditional Analytical AA + All 14 SEN-01..14 Lenses
// + Fail-Closed SEN-12 Sanctuary Veil + Oklab + AgX/ACES/PBR-Neutral + IGN
// Strictly never references var<storage, read_write> or var<workgroup> for H0 WebGL2 parity.
// ============================================================================

@fragment
fn fs_sen_empirical_present(vs_in: SenEmpiricalVsOut) -> @location(0) vec4<f32> {
    let res = max(sen_u.resolution_frame_dither.xy, vec2<f32>(1.0));
    let frame_idx = u32(max(round(sen_u.resolution_frame_dither.z), 0.0));
    let dither_gain = clamp(sen_u.resolution_frame_dither.w, 0.0, 2.0);
    let time_s = sen_u.time_exposure_grade.x;
    let aspect = res.x / res.y;
    let p_screen = vec2<f32>((vs_in.uv.x * 2.0 - 1.0) * aspect, 1.0 - vs_in.uv.y * 2.0);

    // Unconditional fwidth / dpdx / dpdy analytical AA computed prior to all branches.
    let sd_swath = length(p_screen) - 0.78;
    let swath_cov = aa_sdf_coverage(sd_swath);
    let swath_rim = aa_sdf_stroke(sd_swath, 0.0036);
    let reticle_grid_aa = aa_pristine_grid2d(p_screen * 4.5, vec2<f32>(0.014, 0.014));
    let insar_fringe_aa = aa_isoline_rings(length(p_screen) * 7.5 - time_s * 0.35, 1.0, 1.25);
    let gpr_strata_aa = aa_isoline_rings(p_screen.y * 6.0 + 0.35 * sin(p_screen.x * 3.5), 1.0, 1.20);
    let gorkov_nodes_aa = aa_isoline_rings((p_screen.x * 0.8 + p_screen.y * 0.6) * 10.0 + time_s * 0.4, 1.0, 1.25);
    let puf_cells = worley2d_f1f2(p_screen * 15.0, 0.86);
    let puf_dx = dpdx(puf_cells.x);
    let puf_dy = dpdy(puf_cells.x);
    let puf_fw = max(fwidth(puf_cells.x), 1.0e-5);
    let puf_edge_aa = 1.0 - smoothstep(0.06 - puf_fw, 0.06 + puf_fw, puf_cells.y - puf_cells.x);

    let z_dome = sqrt(max(0.6084 - dot(p_screen, p_screen), 0.002));
    let p_world = vec3<f32>(p_screen * 0.88, z_dome * 0.56);
    let micro_relief = fbm2d(p_screen * 12.0 + vec2<f32>(time_s * 0.04, 0.0), sen_emp_noise_octaves());
    let n_base = safe_normalize3(vec3<f32>(p_screen.x, p_screen.y, z_dome), vec3<f32>(0.0, 0.0, 1.0));
    let n_world = safe_normalize3(n_base + vec3<f32>(-puf_dx, -puf_dy, 0.0) * (1.25 * swath_cov) + vec3<f32>(micro_relief * 0.06, -micro_relief * 0.05, 0.0), n_base);
    let v_world = safe_normalize3(vec3<f32>(0.0, 0.12, 2.35) - p_world, vec3<f32>(0.0, 0.0, 1.0));

    // Read-only storage buffer fetches (lowered to RGBA32UI usampler2D on H0 WebGL2)
    let atom_len = arrayLength(&sen_m64_atoms);
    let emf_len = arrayLength(&sen_incident_emf);
    let bif_len = arrayLength(&sen_bifurcation_ctx);
    let slot_idx = u32(clamp(floor(vs_in.uv.x * 14.0), 0.0, 13.0));

    var atom: M64ConstitutiveAtom;
    if (atom_len > 0u) {
        atom = sen_m64_atoms[min(slot_idx, atom_len - 1u)];
    } else {
        atom.density_kg_m3 = 1850.0;
        atom.epistemic_flags = sen_u.dispatch_sanctuary_flags.w;
    }

    var wave: Emf64WaveAtom;
    if (emf_len > 0u) {
        wave = sen_incident_emf[min(slot_idx, emf_len - 1u)];
    } else {
        wave.stokes_i = vec4<f32>(1.05, 1.18, 1.12, 0.96);
    }

    var bif: BifurcationContext16;
    if (bif_len > 0u) {
        bif = sen_bifurcation_ctx[min(slot_idx, bif_len - 1u)];
    } else {
        bif.mask_low = atom.epistemic_flags;
        bif.mask_high = atom.ontology_qhash_low;
        bif.epistemic_primary = (sen_u.dispatch_sanctuary_flags.z >> 2u) & 3u;
        bif.confidence_alpha = 0.85;
    }

    let lambdas_nm = emf_stratified_hero_wavelengths4(
        EMF_STANDPOINT_PHOTOPIC_CIE1931,
        vs_in.pos.xy,
        f32(frame_idx & 63u),
        select(0.0, 0.35, ANVIL_HW_PROFILE >= 3u)
    );

    // Deterministic local 4-member ensemble variance approximation for fragment-stage EnKF
    let ens_spread = 0.04 + 0.08 * abs(sin(p_screen.x * 4.5 + p_screen.y * 3.2));
    let eval_res = sen_emp_evaluate_core(
        p_world,
        n_world,
        v_world,
        vs_in.uv,
        lambdas_nm,
        atom,
        wave,
        bif,
        ens_spread * ens_spread,
        sen_u.dispatch_sanctuary_flags.x
    );

    let photopic_rgb = emf_collapse_tristimulus_rgba16f(eval_res.rad4, lambdas_nm, vec4<f32>(1.0)).xyz;
    var swath_rgb = photopic_rgb;

    let lens_mode = select(sen_u.dispatch_sanctuary_flags.y, RENDER_LENS_MODE, RENDER_LENS_MODE != 0u);
    if (lens_mode == 1u) {
        // SEN-01..03: Dual-band LiDAR + InSAR Phaseogram + FDTD GPR Subsurface Radargram
        let insar_col = oklab_mix_linear(
            vec3<f32>(0.05, 0.24, 0.78),
            vec3<f32>(0.92, 0.34, 0.14),
            eval_res.lidar_sar_gpr4.y
        );
        let lidar_hi = vec3<f32>(0.12, 0.94, 0.44) * clamp(eval_res.lidar_sar_gpr4.x * 0.45, 0.0, 1.5);
        swath_rgb = mix(insar_col * (0.45 + 0.55 * insar_fringe_aa), lidar_hi, 0.38)
            + vec3<f32>(0.85, 0.48, 0.14) * gpr_strata_aa * clamp(eval_res.lidar_sar_gpr4.w * 0.4, 0.0, 0.8);
    } else if (lens_mode == 2u) {
        // SEN-04: Hyperspectral Endmember Unmix (Vegetation=Green, Soil=Ochre, Water=Cyan)
        swath_rgb = vec3<f32>(
            eval_res.unmix_sink2_or_preview4.y * 0.95 + eval_res.unmix_sink2_or_preview4.w * 0.4,
            eval_res.unmix_sink2_or_preview4.x * 1.05 + eval_res.unmix_sink2_or_preview4.y * 0.48,
            eval_res.unmix_sink2_or_preview4.z * 1.15
        );
    } else if (lens_mode == 3u) {
        // SEN-05 / SEN-06: Neuromorphic DVS Events + Differentiable Zernike Calibration Sensitivity
        let dvs_v = eval_res.dvs_cal_ct_grad4.x;
        let on_col = vec3<f32>(0.18, 0.88, 0.96) * max(dvs_v, 0.0);
        let off_col = vec3<f32>(0.96, 0.22, 0.44) * max(-dvs_v, 0.0);
        let grad_col = emf_thermal_ironbow_linear(clamp(eval_res.dvs_cal_ct_grad4.w * 0.65, 0.0, 1.0));
        swath_rgb = mix(grad_col * eval_res.dvs_cal_ct_grad4.y, on_col + off_col, 0.48);
    } else if (lens_mode == 4u) {
        // SEN-07 / SEN-08: Micro-CT Radon Sinogram + EnKF Innovation Residual
        let ct_col = vec3<f32>(clamp(eval_res.dvs_cal_ct_grad4.z * 0.55, 0.0, 1.4));
        let enkf_tint = oklab_mix_linear(
            vec3<f32>(0.10, 0.55, 0.92),
            vec3<f32>(0.95, 0.42, 0.12),
            clamp(eval_res.enkf_puf_stego_gorkov4.x, 0.0, 1.0)
        );
        swath_rgb = mix(ct_col, enkf_tint, 0.45);
    } else if (lens_mode == 5u) {
        // SEN-09 / SEN-10 / SEN-11: Fourier-Mellin PUF + AirCode Stego Cavity + 40 kHz Gor'kov Nodes
        let puf_col = oklab_mix_linear(
            vec3<f32>(0.08, 0.14, 0.36),
            vec3<f32>(0.24, 0.92, 0.72),
            clamp(eval_res.enkf_puf_stego_gorkov4.y, 0.0, 1.0)
        );
        let stego_glow = vec3<f32>(0.96, 0.72, 0.18) * clamp(eval_res.enkf_puf_stego_gorkov4.z, 0.0, 1.0);
        swath_rgb = mix(puf_col, stego_glow, 0.42) * (0.45 + 0.55 * puf_edge_aa)
            + vec3<f32>(0.22, 0.62, 0.96) * gorkov_nodes_aa * 0.32;
    } else if (lens_mode == 6u) {
        // SEN-13: Josang Subjective Logic (b, d, u) & GUM Epistemic Lens
        swath_rgb = sen13_epistemic_josang_gum_lens(
            photopic_rgb,
            eval_res.josang_bdu_gum4.xyz,
            eval_res.josang_bdu_gum4.w,
            vs_in.pos.xy
        );
    } else if (lens_mode >= 7u) {
        // SEN-14: Bit-Exact Kulisch Q32.32 ULP Oracle Diff & Schema-134 Audit
        var wave_smp: EmfWaveSample;
        wave_smp.radiance4 = eval_res.rad4;
        wave_smp.stokes_quv = eval_res.stokes_quv_dolp.xyz;
        wave_smp.kelvin_hint = 294.15;
        wave_smp.band_mask = EMF_BAND_ALL_BIOPHYSICAL;
        wave_smp.source_class = EMF_SRC_CALIBRATED_MEASUREMENT;
        let audit_rgb = emf_project_standpoint_linear_srgb(
            wave_smp,
            lambdas_nm,
            EMF_STANDPOINT_SCHEMA134_AUDIT,
            insar_fringe_aa
        );
        let ulp_norm = clamp(eval_res.kulisch_q_ulp4.z * 25.0, 0.0, 1.0);
        let ulp_heat = emf_thermal_ironbow_linear(ulp_norm);
        swath_rgb = mix(audit_rgb, ulp_heat, 0.55);
    }

    // Subtle analytical metrological contour accent inside valid swath
    swath_rgb = swath_rgb + vec3<f32>(0.04, 0.08, 0.11) * (insar_fringe_aa * 0.18 + puf_edge_aa * 0.14);

    // SEN-12: Fail-closed natural-person Sanctuary spatial veil (zero biometric/parcel egress)
    let inside_restricted = ((sen_u.dispatch_sanctuary_flags.w & 1u) != 0u)
        || ((atom.epistemic_flags & 3u) != 0u)
        || ((bif.mask_low & 3u) != 0u);
    let has_custodian_grant = (sen_u.dispatch_sanctuary_flags.w & 2u) != 0u;
    let veiled4 = sen12_sanctuary_spatial_veil(
        swath_rgb,
        inside_restricted,
        has_custodian_grant,
        vs_in.pos.xy
    );
    let safe_swath_rgb = veiled4.xyz;

    let bg_rgb = mix(vec3<f32>(0.010, 0.014, 0.022), vec3<f32>(0.024, 0.036, 0.052), reticle_grid_aa * 0.45);
    let composited = mix(bg_rgb, safe_swath_rgb, swath_cov) + vec3<f32>(0.10, 0.22, 0.34) * swath_rim * 0.35;

    let graded = grade_oklab_perceptual(
        composited,
        sen_u.time_exposure_grade.y,
        sen_u.time_exposure_grade.z,
        sen_u.time_exposure_grade.w
    );
    let tonemap_mode = sen_u.dispatch_sanctuary_flags.z & 3u;
    let encode_srgb = (COLOR_OUTPUT_ENCODING == 0u) || (COLOR_OUTPUT_ENCODING == 2u);
    let out_rgb = master_display_output(
        graded,
        tonemap_mode,
        vs_in.pos.xy,
        f32(frame_idx & 63u),
        dither_gain,
        encode_srgb
    );
    let dither_tri = sen_emp_ign_dither_triangle(vs_in.pos.xy, frame_idx) * (0.25 / 255.0) * dither_gain;
    return vec4<f32>(clamp(out_rgb + vec3<f32>(dither_tri), vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
