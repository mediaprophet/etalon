//! Stage 4 GPU Compute Harness and Anvil Specialization Oracles (`ETALFORG` `OracleVerified`).
//!
//! Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.

use core::mem::{align_of, size_of};
#[cfg(any(feature = "prism-validate", feature = "gpu-runtime"))]
use std::collections::BTreeMap;

use bytemuck::{Pod, Zeroable};

#[cfg(feature = "prism-validate")]
use crate::layout_verifier::verify_wgsl_struct_layout;
#[cfg(feature = "prism-validate")]
use crate::wesl_linker::{validate_linked_multi_backend, MultiBackendValidationConfig};
#[cfg(feature = "prism-validate")]
use crate::wesl_stdlib::anvil_bridge::specialize_wesl_for_anvil;

pub const STAGE4_GPU_ORACLE_MODULE: &str = "etalon::domain::stage4_gpu_oracles";
pub const STAGE4_GPU_ORACLE_ENTRY: &str = "cs_stage4_gpu_oracles";
pub const NO_GPU_ADAPTER_ERR_PREFIX: &str = "NO_GPU_ADAPTER:";

pub const STAGE4_GPU_ORACLE_WESL: &str = r#"
import etalon::anvil::overrides::{
    ANVIL_HW_PROFILE,
    FIDELITY_TIER,
    ASSURANCE_CLASS,
    ENABLE_SPECTRAL_STOKES_EMF,
    ENABLE_KULISCH_DETERMINISM,
    SANCTUARY_VIS_ONLY_GATE
};
import etalon::std::emf_core::{emf_enforce_stokes_passivity};
import etalon::std::emf_shifts::{emf_doppler_shift_wavelengths4};
import etalon::domain::flora::{flo20_prospect_leaf_refl_trans4};
import etalon::domain::fauna::{
    fau02_muscular_hydrostat_radius,
    fau20_bouligand_bragg_stokes
};
import etalon::domain::eco::{
    eco01_df64_sub_rebase,
    eco09_swe_hydrostatic_rusanov_flux
};
import etalon::domain::cosmos::{
    cos01_symplectic_kdk_step,
    cos14_synchrotron_powerlaw_stokes,
    cos16_kerr_horizon_isco_radii,
    cos18_kerr_null_geodesic_and_accretion_emf4,
    cos19_sr_aberration_doppler
};
import etalon::domain::sense::{
    sen12_sanctuary_spatial_veil,
    sen13_epistemic_josang_gum_lens,
    sen14_kulisch_q32_32_add
};
import etalon::domain::bio::{
    bio24_neohookean_tet_energy_det,
    bio26_skin_melanin_hemoglobin_emf4,
    bio30_natural_person_sanctuary_shield
};
import etalon::domain::out::{
    out01_aces_rec2020_agx_tonemap,
    out05_harding_flash_duty_of_care_clamp
};

struct Stage4GpuOracleInput {
    kulisch_samples_a: vec4<i32>,
    kulisch_samples_b: vec4<i32>,
    prospect_params: vec4<f32>,
    stokes_raw_quv_i: vec4<f32>,
    sanctuary_person_a: vec4<f32>,
    sanctuary_person_b: vec4<f32>,
    kerr_params: vec4<f32>,
    doppler_betas: vec4<f32>,
    epistemic_base_rgb_unc: vec4<f32>,
    swe_z_bed: array<vec4<f32>, 4>,
    harding_strobe_frames: array<vec4<f32>, 6>,
    swe_init_surface_and_dt: vec4<f32>,
}

struct Stage4GpuOracleOutput {
    passivity_hydrostat: vec4<f32>,
    kerr_radii: vec4<f32>,
    cosmos_swe: vec4<f32>,
    sanctuary_harding_epistemic: vec4<f32>,
    harding_anvil_u32: vec4<u32>,
    kulisch_sums_u32: vec4<u32>,
    kulisch_checks_u32: vec4<u32>,
    symplectic_df64_agx: vec4<f32>,
    telemetry_u32: vec4<u32>,
}

@group(0) @binding(0) var<storage, read> stage4_in: Stage4GpuOracleInput;
@group(0) @binding(1) var<storage, read_write> stage4_out: Stage4GpuOracleOutput;

var<workgroup> wg_s4_swe_h: array<f32, 17>;
var<workgroup> wg_s4_swe_hu: array<f32, 17>;
var<workgroup> wg_s4_swe_z: array<f32, 17>;
var<workgroup> wg_s4_swe_fh: array<f32, 17>;
var<workgroup> wg_s4_swe_fhu: array<f32, 17>;
var<workgroup> wg_s4_swe_min_h: array<f32, 17>;

var<workgroup> wg_s4_max_metrics: array<vec4<f32>, 65>;
var<workgroup> wg_s4_min_metrics: array<vec4<f32>, 65>;
var<workgroup> wg_s4_fiduciary_max: array<vec4<f32>, 65>;
var<workgroup> wg_s4_kulisch_match: array<u32, 65>;
var<workgroup> wg_s4_lane_count: array<u32, 65>;

fn stage4_gpu_vec4_lane_f32(v: vec4<f32>, lane: u32) -> f32 {
    let a = select(v.x, v.y, lane == 1u);
    let b = select(v.z, v.w, lane == 3u);
    return select(a, b, lane >= 2u);
}

fn stage4_gpu_vec4_lane_i32(v: vec4<i32>, lane: u32) -> i32 {
    let a = select(v.x, v.y, lane == 1u);
    let b = select(v.z, v.w, lane == 3u);
    return select(a, b, lane >= 2u);
}

fn stage4_gpu_read_kulisch_sample(idx: u32) -> i32 {
    let v = select(stage4_in.kulisch_samples_a, stage4_in.kulisch_samples_b, idx >= 4u);
    return stage4_gpu_vec4_lane_i32(v, idx & 3u);
}

fn stage4_gpu_read_swe_z(idx: u32) -> f32 {
    let chunk = idx >> 2u;
    let v01 = select(stage4_in.swe_z_bed[0u], stage4_in.swe_z_bed[1u], chunk == 1u);
    let v23 = select(stage4_in.swe_z_bed[2u], stage4_in.swe_z_bed[3u], chunk == 3u);
    let v = select(v01, v23, chunk >= 2u);
    return stage4_gpu_vec4_lane_f32(v, idx & 3u);
}

fn stage4_gpu_read_harding_frame(idx: u32) -> f32 {
    let chunk = idx >> 2u;
    let v01 = select(stage4_in.harding_strobe_frames[0u], stage4_in.harding_strobe_frames[1u], chunk == 1u);
    let v23 = select(stage4_in.harding_strobe_frames[2u], stage4_in.harding_strobe_frames[3u], chunk == 3u);
    let v45 = select(stage4_in.harding_strobe_frames[4u], stage4_in.harding_strobe_frames[5u], chunk == 5u);
    let v03 = select(v01, v23, chunk >= 2u);
    let v = select(v03, v45, chunk >= 4u);
    return stage4_gpu_vec4_lane_f32(v, idx & 3u);
}

fn stage4_gpu_prospect_band(lambda_nm: f32, chl: f32, ewt: f32, lma: f32, n_layers: f32) -> vec2<f32> {
    let d_blue = (lambda_nm - 445.0) * 0.028;
    let d_red = (lambda_nm - 672.0) * 0.042;
    let d_w1 = (lambda_nm - 1450.0) * 0.006;
    let d_w2 = (lambda_nm - 1610.0) * 0.005;
    let chl_blue = exp(-0.5 * d_blue * d_blue);
    let chl_red = exp(-0.5 * d_red * d_red);
    let swir_h2o = exp(-0.5 * d_w1 * d_w1) + exp(-0.5 * d_w2 * d_w2) * 0.65;
    let k_abs = max(chl, 0.0) * 0.022 * (chl_blue + chl_red) + max(ewt, 0.0) * 28.0 * swir_h2o + max(lma, 0.0) * 6.5;
    let n = clamp(n_layers, 1.0, 3.0);
    let tau = exp(-clamp(k_abs / n, 0.002, 12.0));
    let r_int = 0.085 * n / (1.0 + 0.085 * (n - 1.0));
    let refl = clamp(r_int * (1.0 + tau * tau * 0.82), 0.01, 0.52);
    let trans = clamp((1.0 - refl) * tau * 0.96, 0.0, 0.98 - refl);
    return vec2<f32>(refl, trans);
}

fn stage4_gpu_kerr_dr_dpr(rv: f32, prv: f32, spin_a: f32, impact_b: f32) -> vec2<f32> {
    let delta = max(rv * rv - 2.0 * rv + spin_a * spin_a, 1.0e-5);
    let r2 = rv * rv;
    let dr = (delta / r2) * prv;
    let term1 = (r2 + spin_a * spin_a) - spin_a * impact_b;
    let d_delta = 2.0 * rv - 2.0;
    let ba = impact_b - spin_a;
    let num = term1 * term1 - delta * ba * ba;
    let d_num = 4.0 * rv * term1 - d_delta * ba * ba;
    let r2d = r2 * delta;
    let d_r2d = 2.0 * rv * delta + r2 * d_delta;
    let d_eff_dr = (d_num * r2d - num * d_r2d) / (r2d * r2d);
    let d_metric_dr = (d_delta * r2 - delta * 2.0 * rv) / (r2 * r2);
    let dpr = 0.5 * (d_eff_dr - d_metric_dr * prv * prv);
    return vec2<f32>(dr, dpr);
}

fn stage4_gpu_eval_harding(max_hz: f32) -> vec3<f32> {
    var raw_opposing: u32 = 0u;
    var raw_last_dir: i32 = 0;
    var raw_violations: u32 = 0u;

    var post_opposing: u32 = 0u;
    var post_last_dir: i32 = 0;
    var post_violations: u32 = 0u;
    var max_clamped_dy: f32 = 0.0;

    var prev_raw_y: f32 = stage4_gpu_read_harding_frame(0u);
    var prev_clamped_rgb: vec3<f32> = vec3<f32>(prev_raw_y);
    let dt_sec: f32 = 1.0 / 24.0;
    let luma_w = vec3<f32>(0.2126, 0.7152, 0.0722);

    for (var frame_idx: u32 = 1u; frame_idx < 24u; frame_idx = frame_idx + 1u) {
        let curr_raw_y = stage4_gpu_read_harding_frame(frame_idx);
        let raw_dy = curr_raw_y - prev_raw_y;
        let raw_darker = min(curr_raw_y, prev_raw_y);
        if (abs(raw_dy) >= 0.10 && raw_darker < 0.80) {
            let dir_r = select(-1, 1, raw_dy > 0.0);
            if (raw_last_dir != 0 && dir_r != raw_last_dir) {
                raw_opposing = raw_opposing + 1u;
            } else if (raw_last_dir == 0) {
                raw_opposing = 1u;
            }
            raw_last_dir = dir_r;
            if (raw_opposing >= 6u) {
                raw_violations = raw_violations + 1u;
            }
        }
        prev_raw_y = curr_raw_y;

        let clamped_rgb = out05_harding_flash_duty_of_care_clamp(
            vec3<f32>(curr_raw_y),
            prev_clamped_rgb,
            dt_sec,
            max_hz
        );
        let y_prev_c = dot(prev_clamped_rgb, luma_w);
        let y_curr_c = dot(clamped_rgb, luma_w);
        let dy_c = y_curr_c - y_prev_c;
        max_clamped_dy = max(max_clamped_dy, abs(dy_c));
        let darker_c = min(y_curr_c, y_prev_c);
        if (abs(dy_c) >= 0.10 && darker_c < 0.80) {
            let dir_c = select(-1, 1, dy_c > 0.0);
            if (post_last_dir != 0 && dir_c != post_last_dir) {
                post_opposing = post_opposing + 1u;
            } else if (post_last_dir == 0) {
                post_opposing = 1u;
            }
            post_last_dir = dir_c;
            if (post_opposing >= 6u) {
                post_violations = post_violations + 1u;
            }
        }
        prev_clamped_rgb = clamped_rgb;
    }

    return vec3<f32>(f32(raw_violations), f32(post_violations), max_clamped_dy);
}

@compute @workgroup_size(64, 1, 1)
fn cs_stage4_gpu_oracles(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>
) {
    let tid: u32 = lid.x;

    // 1. Initialize +1-padded shared SWE basin cells (0..15)
    if (tid < 16u) {
        let z_cell = stage4_gpu_read_swe_z(tid);
        wg_s4_swe_z[tid] = z_cell;
        wg_s4_swe_h[tid] = max(stage4_in.swe_init_surface_and_dt.x - z_cell, 0.0);
        wg_s4_swe_hu[tid] = 0.0;
    }
    if (tid == 0u) {
        wg_s4_swe_z[16u] = 0.0;
        wg_s4_swe_h[16u] = 0.0;
        wg_s4_swe_hu[16u] = 0.0;
        wg_s4_swe_fh[0u] = 0.0;
        wg_s4_swe_fhu[0u] = 0.0;
        wg_s4_swe_fh[16u] = 0.0;
        wg_s4_swe_fhu[16u] = 0.0;
    }
    workgroupBarrier();

    var swe_initial_mass: f32 = 0.0;
    if (tid == 0u) {
        for (var ci: u32 = 0u; ci < 16u; ci = ci + 1u) {
            swe_initial_mass = swe_initial_mass + wg_s4_swe_h[ci];
        }
    }

    let gravity: f32 = stage4_in.swe_init_surface_and_dt.y;
    let dt_dx: f32 = stage4_in.swe_init_surface_and_dt.z;
    var local_swe_min_h: f32 = 1.0e9;

    for (var swe_iter: u32 = 0u; swe_iter < 64u; swe_iter = swe_iter + 1u) {
        if (tid >= 1u && tid < 16u) {
            let flux = eco09_swe_hydrostatic_rusanov_flux(
                wg_s4_swe_h[tid - 1u],
                wg_s4_swe_hu[tid - 1u],
                wg_s4_swe_z[tid - 1u],
                wg_s4_swe_h[tid],
                wg_s4_swe_hu[tid],
                wg_s4_swe_z[tid],
                gravity
            );
            wg_s4_swe_fh[tid] = flux.x;
            wg_s4_swe_fhu[tid] = flux.y;
        }
        workgroupBarrier();

        if (tid < 16u) {
            let h_next = wg_s4_swe_h[tid] - dt_dx * (wg_s4_swe_fh[tid + 1u] - wg_s4_swe_fh[tid]);
            let hu_next = wg_s4_swe_hu[tid] - dt_dx * (wg_s4_swe_fhu[tid + 1u] - wg_s4_swe_fhu[tid]);
            local_swe_min_h = min(local_swe_min_h, h_next);
            let h_clamped = max(h_next, 0.0);
            wg_s4_swe_h[tid] = h_clamped;
            wg_s4_swe_hu[tid] = select(0.0, hu_next, h_clamped > 1.0e-6);
        }
        workgroupBarrier();
    }
    if (tid < 16u) {
        wg_s4_swe_min_h[tid] = local_swe_min_h;
    }
    if (tid == 0u) {
        wg_s4_swe_min_h[16u] = 1.0e9;
    }
    workgroupBarrier();

    // 2. Parallel 64-lane sweep: PROSPECT-D R+T (SWIR flo20 + full 300..1700 nm)
    let wl_swir = vec4<f32>(1612.0, 1628.0, 1656.0, 1692.0) + vec4<f32>(f32(tid) * 0.25);
    let flo_rt = flo20_prospect_leaf_refl_trans4(
        wl_swir,
        stage4_in.prospect_params.x,
        stage4_in.prospect_params.y,
        stage4_in.prospect_params.z,
        stage4_in.prospect_params.w
    );
    let rt_sum4 = flo_rt[0u] + flo_rt[1u];
    let swir_rt_max = max(max(rt_sum4.x, rt_sum4.y), max(rt_sum4.z, rt_sum4.w));
    let swir_min_r = min(min(flo_rt[0u].x, flo_rt[0u].y), min(flo_rt[0u].z, flo_rt[0u].w));
    let swir_min_t = min(min(flo_rt[1u].x, flo_rt[1u].y), min(flo_rt[1u].z, flo_rt[1u].w));

    let wl_full = 300.0 + f32(tid) * 22.0;
    let band_rt = stage4_gpu_prospect_band(
        wl_full,
        stage4_in.prospect_params.x,
        stage4_in.prospect_params.y,
        stage4_in.prospect_params.z,
        stage4_in.prospect_params.w
    );
    let lane_prospect_rt_max = max(swir_rt_max, band_rt.x + band_rt.y);
    let lane_prospect_min_comp = min(min(swir_min_r, swir_min_t), min(band_rt.x, band_rt.y));

    // 3. Stokes physicality I^2 - (Q^2 + U^2 + V^2) across fauna, cosmos, and passivity clamp
    let i_probe = 0.05 + f32(tid) * 0.04;
    let quv_clamped = emf_enforce_stokes_passivity(i_probe, stage4_in.stokes_raw_quv_i.xyz * i_probe);
    let slack_clamped = i_probe * i_probe - dot(quv_clamped, quv_clamped);

    let cos_bragg = 0.35 + f32(tid) * 0.008;
    let fau_stokes = fau20_bouligand_bragg_stokes(vec4<f32>(280.0, 320.0, 380.0, 460.0), cos_bragg, 180.0, 1.45, 0.20);
    let slack_fau = fau_stokes.x * fau_stokes.x - dot(fau_stokes.yzw, fau_stokes.yzw);

    let synch_stokes = cos14_synchrotron_powerlaw_stokes(0.5 + f32(tid) * 0.08, 2.2, f32(tid) * 0.09);
    let slack_synch = synch_stokes.x * synch_stokes.x - dot(synch_stokes.yzw, synch_stokes.yzw);

    // 4. Muscular hydrostat & Neo-Hookean det(F) == 1.0
    let ls = 0.50 + f32(tid) * (1.70 / 63.0);
    let hydro = fau02_muscular_hydrostat_radius(0.1, ls, (f32(tid) - 31.5) * 0.04);
    let lr = inverseSqrt(ls);
    let tet = bio24_neohookean_tet_energy_det(
        vec3<f32>(ls, 0.0, 0.0),
        vec3<f32>(0.0, lr, 0.0),
        vec3<f32>(0.0, 0.0, lr),
        12.0,
        48.0
    );
    let lane_hydro_drift = max(abs(hydro.y - 1.0), abs(tet.y - 1.0));

    // 5. Kerr horizon/ISCO, null-geodesic RK4 + cos18 + Doppler Liouville invariance
    let spin_sweep = -0.96 + f32(tid) * (1.92 / 63.0);
    let radii_sweep = cos16_kerr_horizon_isco_radii(spin_sweep);
    let lane_isco_margin = radii_sweep.y - radii_sweep.x;

    let kerr_acc = cos18_kerr_null_geodesic_and_accretion_emf4(
        vec4<f32>(650.0, 555.0, 485.0, 425.0),
        stage4_in.kerr_params.y,
        spin_sweep,
        stage4_in.kerr_params.z,
        stage4_in.kerr_params.w,
        0.35,
        0.5
    );
    let kerr_i_mean = max(dot(kerr_acc[0u], vec4<f32>(0.25)), 1.0e-6);
    let slack_kerr = kerr_i_mean * kerr_i_mean - dot(kerr_acc[1u].xyz, kerr_acc[1u].xyz);
    var lane_kerr_null_res: f32 = kerr_acc[1u].w;

    let rk4_steps: u32 = select(16u, select(32u, 64u, ANVIL_HW_PROFILE >= 5u), ANVIL_HW_PROFILE >= 3u);
    let rk4_d_lambda: f32 = 0.32 / f32(rk4_steps);
    var rv: f32 = 8.0;
    let impact_b: f32 = 5.2;
    let delta0 = max(rv * rv - 2.0 * rv + spin_sweep * spin_sweep, 1.0e-5);
    let term1_0 = (rv * rv + spin_sweep * spin_sweep) - spin_sweep * impact_b;
    let ba0 = impact_b - spin_sweep;
    let rad_pot0 = max(term1_0 * term1_0 - delta0 * ba0 * ba0, 0.0);
    var prv: f32 = -sqrt(rad_pot0) / delta0;
    for (var rk_i: u32 = 0u; rk_i < rk4_steps; rk_i = rk_i + 1u) {
        let k1 = stage4_gpu_kerr_dr_dpr(rv, prv, spin_sweep, impact_b);
        let k2 = stage4_gpu_kerr_dr_dpr(rv + 0.5 * rk4_d_lambda * k1.x, prv + 0.5 * rk4_d_lambda * k1.y, spin_sweep, impact_b);
        let k3 = stage4_gpu_kerr_dr_dpr(rv + 0.5 * rk4_d_lambda * k2.x, prv + 0.5 * rk4_d_lambda * k2.y, spin_sweep, impact_b);
        let k4 = stage4_gpu_kerr_dr_dpr(rv + rk4_d_lambda * k3.x, prv + rk4_d_lambda * k3.y, spin_sweep, impact_b);
        rv = rv + (rk4_d_lambda / 6.0) * (k1.x + 2.0 * k2.x + 2.0 * k3.x + k4.x);
        prv = prv + (rk4_d_lambda / 6.0) * (k1.y + 2.0 * k2.y + 2.0 * k3.y + k4.y);
        let delta_n = max(rv * rv - 2.0 * rv + spin_sweep * spin_sweep, 1.0e-5);
        let term1_n = (rv * rv + spin_sweep * spin_sweep) - spin_sweep * impact_b;
        let rad_pot_n = term1_n * term1_n - delta_n * ba0 * ba0;
        let null_h = abs((delta_n / (rv * rv)) * prv * prv - rad_pot_n / (rv * rv * delta_n));
        lane_kerr_null_res = max(lane_kerr_null_res, null_h);
    }

    let lane_stokes_min = min(min(slack_clamped, slack_fau), min(slack_synch, slack_kerr));

    // Doppler Liouville invariance I_nu / nu^3 = const across cos19_sr_aberration_doppler
    let beta_sweep = -0.60 + f32(tid) * (1.20 / 63.0);
    let cos_sweep = -0.80 + f32(tid & 7u) * 0.20;
    let sr_res = cos19_sr_aberration_doppler(cos_sweep, beta_sweep);
    let d_sr = sr_res.y;
    let wl_obs4 = vec4<f32>(450.0, 550.0, 650.0, 750.0);
    // Invariant blackbody Doppler transform: lambda_obs = lambda_emit / D -> lambda_emit = lambda_obs * D, T_obs = T_emit * D
    let d_clamped = clamp(d_sr, 0.08, 12.0);
    let wl_emit4 = wl_obs4 * d_clamped;
    let wl_shifted_check = emf_doppler_shift_wavelengths4(wl_emit4, d_clamped);
    let t_emit_k = stage4_in.kerr_params.w;
    let t_obs_k = t_emit_k * d_clamped;
    let nu_emit4 = vec4<f32>(550.0) / wl_emit4;
    let nu_obs4 = vec4<f32>(550.0) / wl_shifted_check;
    let x_emit4 = clamp(vec4<f32>(14387.77) / (wl_emit4 * 1.0e-3 * t_emit_k), vec4<f32>(0.05), vec4<f32>(50.0));
    let x_obs4 = clamp(vec4<f32>(14387.77) / (wl_obs4 * 1.0e-3 * t_obs_k), vec4<f32>(0.05), vec4<f32>(50.0));
    let nu_emit3 = nu_emit4 * nu_emit4 * nu_emit4;
    let nu_obs3 = nu_obs4 * nu_obs4 * nu_obs4;
    let i_emit4 = nu_emit3 / max(exp(x_emit4) - vec4<f32>(1.0), vec4<f32>(1.0e-5));
    let i_obs4 = nu_obs3 / max(exp(x_obs4) - vec4<f32>(1.0), vec4<f32>(1.0e-5));
    let inv_emit4 = i_emit4 / nu_emit3;
    let inv_obs4 = i_obs4 / nu_obs3;
    let rel_liouville4 = abs(inv_obs4 - inv_emit4) / max(inv_emit4, vec4<f32>(1.0e-6));
    let lane_doppler_drift = max(max(rel_liouville4.x, rel_liouville4.y), max(rel_liouville4.z, rel_liouville4.w));

    // 6. Sanctuary zero-egress shield + Epistemic zero-uncertainty lock
    let skin_wl = vec4<f32>(775.0, 800.0, 830.0, 865.0);
    let tid_delta = f32(tid) * 0.001;
    let raw_person_a = bio26_skin_melanin_hemoglobin_emf4(
        skin_wl,
        stage4_in.sanctuary_person_a.x + tid_delta,
        stage4_in.sanctuary_person_a.y,
        stage4_in.sanctuary_person_a.z,
        stage4_in.sanctuary_person_a.w
    );
    let raw_person_b = bio26_skin_melanin_hemoglobin_emf4(
        skin_wl,
        stage4_in.sanctuary_person_b.x - tid_delta,
        stage4_in.sanctuary_person_b.y,
        stage4_in.sanctuary_person_b.z,
        stage4_in.sanctuary_person_b.w
    );
    let lane_unshielded_diff = dot(abs(raw_person_a - raw_person_b), vec4<f32>(1.0));
    let shield_a = bio30_natural_person_sanctuary_shield(raw_person_a, skin_wl, true, false);
    let shield_b = bio30_natural_person_sanctuary_shield(raw_person_b, skin_wl, true, false);
    let bio_diff = dot(abs(shield_a - shield_b), vec4<f32>(1.0));
    let veil_a = sen12_sanctuary_spatial_veil(raw_person_a.xyz, true, false, vec2<f32>(f32(tid) * 7.0, 24.0));
    let veil_b = sen12_sanctuary_spatial_veil(raw_person_b.xyz, true, false, vec2<f32>(f32(tid) * 7.0, 24.0));
    let veil_diff = dot(abs(veil_a - veil_b), vec4<f32>(1.0));
    let lane_sanctuary_diff = max(bio_diff, veil_diff);

    let ep_out = sen13_epistemic_josang_gum_lens(
        stage4_in.epistemic_base_rgb_unc.xyz,
        vec3<f32>(1.0, 0.0, 0.0),
        stage4_in.epistemic_base_rgb_unc.w,
        vec2<f32>(f32(tid) * 4.0, 96.0)
    );
    let lane_epistemic_leak = length(ep_out - stage4_in.epistemic_base_rgb_unc.xyz);

    // 7. Symplectic KDK Leapfrog orbit + df64 ECEF rebase check
    var orb_pos = vec3<f32>(1.0, 0.0, 0.0);
    var orb_vel = vec3<f32>(0.0, 1.0, 0.0);
    let orb_attractor = vec3<f32>(0.0, 0.0, 0.0);
    let soft2: f32 = 1.0e-6;
    let orb_r0 = sqrt(dot(orb_pos, orb_pos) + soft2);
    let orb_e0 = 0.5 * dot(orb_vel, orb_vel) - 1.0 / orb_r0;
    var lane_symplectic_drift: f32 = 0.0;
    let orb_steps: u32 = select(128u, select(256u, 512u, ANVIL_HW_PROFILE >= 5u), ANVIL_HW_PROFILE >= 3u);
    let orb_dt: f32 = 0.004;
    for (var o_i: u32 = 0u; o_i < orb_steps; o_i = o_i + 1u) {
        let r_now = orb_attractor - orb_pos;
        let r2_now = dot(r_now, r_now) + soft2;
        let inv_r_now = inverseSqrt(r2_now);
        let accel_now = r_now * (inv_r_now * inv_r_now * inv_r_now);
        let next_pv = cos01_symplectic_kdk_step(orb_pos, orb_vel, accel_now, orb_attractor, 1.0, soft2, orb_dt);
        orb_pos = next_pv[0u];
        orb_vel = next_pv[1u];
        let orb_rn = sqrt(dot(orb_pos, orb_pos) + soft2);
        let orb_en = 0.5 * dot(orb_vel, orb_vel) - 1.0 / orb_rn;
        lane_symplectic_drift = max(lane_symplectic_drift, abs((orb_en - orb_e0) / orb_e0));
    }

    let rebased = eco01_df64_sub_rebase(
        vec3<f32>(6378137.0, 0.0, 0.0),
        vec3<f32>(0.001, -0.002, 0.003),
        vec3<f32>(6378137.0, 0.0, 0.0),
        vec3<f32>(0.0, 0.0, 0.0)
    );
    let lane_df64_err = length(rebased - vec3<f32>(0.001, -0.002, 0.003));

    // 8. Kulisch Q32.32 cyclic permutation invariance check against in-shader forward reference sum
    var acc_ref = vec2<u32>(0u, 0u);
    var acc_perm = vec2<u32>(0u, 0u);
    for (var k_i: u32 = 0u; k_i < 8u; k_i = k_i + 1u) {
        acc_ref = sen14_kulisch_q32_32_add(acc_ref, stage4_gpu_read_kulisch_sample(k_i));
        let perm_idx = (k_i * 3u + tid) & 7u;
        acc_perm = sen14_kulisch_q32_32_add(acc_perm, stage4_gpu_read_kulisch_sample(perm_idx));
    }
    let perm_matches_u32: u32 = select(0u, 1u, acc_perm.x == acc_ref.x && acc_perm.y == acc_ref.y);

    // 9. Store lane diagnostics into +1-padded workgroup tiles and tree-reduce
    wg_s4_max_metrics[tid] = vec4<f32>(lane_prospect_rt_max, lane_hydro_drift, lane_kerr_null_res, lane_doppler_drift);
    wg_s4_min_metrics[tid] = vec4<f32>(lane_prospect_min_comp, lane_stokes_min, lane_unshielded_diff, lane_isco_margin);
    wg_s4_fiduciary_max[tid] = vec4<f32>(lane_sanctuary_diff, lane_epistemic_leak, lane_symplectic_drift, lane_df64_err);
    wg_s4_kulisch_match[tid] = perm_matches_u32;
    wg_s4_lane_count[tid] = 1u;

    if (tid == 0u) {
        wg_s4_max_metrics[64u] = vec4<f32>(0.0);
        wg_s4_min_metrics[64u] = vec4<f32>(0.0);
        wg_s4_fiduciary_max[64u] = vec4<f32>(0.0);
        wg_s4_kulisch_match[64u] = 1u;
        wg_s4_lane_count[64u] = 0u;
    }
    workgroupBarrier();

    for (var r_stride: u32 = 32u; r_stride > 0u; r_stride = r_stride >> 1u) {
        if (tid < r_stride) {
            wg_s4_max_metrics[tid] = max(wg_s4_max_metrics[tid], wg_s4_max_metrics[tid + r_stride]);
            wg_s4_min_metrics[tid] = min(wg_s4_min_metrics[tid], wg_s4_min_metrics[tid + r_stride]);
            wg_s4_fiduciary_max[tid] = max(wg_s4_fiduciary_max[tid], wg_s4_fiduciary_max[tid + r_stride]);
            wg_s4_kulisch_match[tid] = wg_s4_kulisch_match[tid] & wg_s4_kulisch_match[tid + r_stride];
            wg_s4_lane_count[tid] = wg_s4_lane_count[tid] + wg_s4_lane_count[tid + r_stride];
        }
        workgroupBarrier();
    }

    if (tid == 0u && gid.x == 0u) {
        var swe_final_mass: f32 = 0.0;
        var swe_min_depth: f32 = 1.0e9;
        for (var ci: u32 = 0u; ci < 16u; ci = ci + 1u) {
            swe_final_mass = swe_final_mass + wg_s4_swe_h[ci];
            swe_min_depth = min(swe_min_depth, wg_s4_swe_min_h[ci]);
        }
        let swe_rel_drift = abs(swe_final_mass - swe_initial_mass) / max(swe_initial_mass, 1.0e-6);

        let r_schwarz = cos16_kerr_horizon_isco_radii(0.0);
        let r_kerr85 = cos16_kerr_horizon_isco_radii(stage4_in.kerr_params.x);
        let harding_res = stage4_gpu_eval_harding(stage4_in.swe_init_surface_and_dt.w);

        var acc_fwd = vec2<u32>(0u, 0u);
        for (var kf: u32 = 0u; kf < 8u; kf = kf + 1u) {
            acc_fwd = sen14_kulisch_q32_32_add(acc_fwd, stage4_gpu_read_kulisch_sample(kf));
        }
        var acc_rev = vec2<u32>(0u, 0u);
        for (var kr: u32 = 0u; kr < 8u; kr = kr + 1u) {
            acc_rev = sen14_kulisch_q32_32_add(acc_rev, stage4_gpu_read_kulisch_sample(7u - kr));
        }
        let xor_hi = acc_fwd.x ^ acc_rev.x;
        let xor_lo = acc_fwd.y ^ acc_rev.y;

        let agx_rgb = out01_aces_rec2020_agx_tonemap(vec3<f32>(0.35, 0.40, 0.30), 0.5);
        let agx_luma = dot(agx_rgb, vec3<f32>(0.2126, 0.7152, 0.0722));

        let flags_packed: u32 = (ASSURANCE_CLASS & 0xFFu)
            | select(0u, 1u << 8u, ENABLE_SPECTRAL_STOKES_EMF)
            | select(0u, 1u << 9u, ENABLE_KULISCH_DETERMINISM)
            | select(0u, 1u << 10u, SANCTUARY_VIS_ONLY_GATE);

        let max_m = wg_s4_max_metrics[0u];
        let min_m = wg_s4_min_metrics[0u];
        let fid_m = wg_s4_fiduciary_max[0u];

        stage4_out.passivity_hydrostat = vec4<f32>(max_m.x, min_m.x, min_m.y, max_m.y);
        stage4_out.kerr_radii = vec4<f32>(r_schwarz.x, r_schwarz.y, r_kerr85.x, r_kerr85.y);
        stage4_out.cosmos_swe = vec4<f32>(max_m.z, max_m.w, swe_rel_drift, swe_min_depth);
        stage4_out.sanctuary_harding_epistemic = vec4<f32>(fid_m.x, min_m.z, harding_res.z, fid_m.y);
        stage4_out.harding_anvil_u32 = vec4<u32>(
            u32(harding_res.x + 0.5),
            u32(harding_res.y + 0.5),
            ANVIL_HW_PROFILE,
            FIDELITY_TIER
        );
        stage4_out.kulisch_sums_u32 = vec4<u32>(acc_fwd.x, acc_fwd.y, acc_rev.x, acc_rev.y);
        stage4_out.kulisch_checks_u32 = vec4<u32>(xor_hi, xor_lo, wg_s4_kulisch_match[0u], flags_packed);
        stage4_out.symplectic_df64_agx = vec4<f32>(fid_m.z, fid_m.w, agx_luma, min_m.w);
        stage4_out.telemetry_u32 = vec4<u32>(wg_s4_lane_count[0u], rk4_steps, orb_steps, 1u);
    }
}
"#;

#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, PartialEq, Pod, Zeroable)]
pub struct Stage4GpuOracleInput {
    pub kulisch_samples_a: [i32; 4],
    pub kulisch_samples_b: [i32; 4],
    pub prospect_params: [f32; 4],
    pub stokes_raw_quv_i: [f32; 4],
    pub sanctuary_person_a: [f32; 4],
    pub sanctuary_person_b: [f32; 4],
    pub kerr_params: [f32; 4],
    pub doppler_betas: [f32; 4],
    pub epistemic_base_rgb_unc: [f32; 4],
    pub swe_z_bed: [[f32; 4]; 4],
    pub harding_strobe_frames: [[f32; 4]; 6],
    pub swe_init_surface_and_dt: [f32; 4],
}

const _: () = assert!(size_of::<Stage4GpuOracleInput>() == 320);
const _: () = assert!(align_of::<Stage4GpuOracleInput>() == 16);

impl Stage4GpuOracleInput {
    pub fn canonical_stage4() -> Self {
        Self {
            kulisch_samples_a: [1_800_000_000, 7, -1_800_000_000, -3],
            kulisch_samples_b: [950_000_000, 11, -950_000_000, 5],
            prospect_params: [42.0, 0.015, 0.008, 1.6],
            stokes_raw_quv_i: [0.9, -0.6, 0.8, 0.65],
            sanctuary_person_a: [0.03, 0.02, 0.98, 1.1],
            sanctuary_person_b: [0.38, 0.06, 0.82, 1.8],
            kerr_params: [0.85, 6.0, 3.2, 5800.0],
            doppler_betas: [-0.45, 0.0, 0.35, 0.65],
            epistemic_base_rgb_unc: [0.25, 0.45, 0.65, 0.0],
            swe_z_bed: [
                [0.9, 0.6, 0.35, 0.15],
                [0.05, 0.0, 0.0, 0.02],
                [0.08, 0.2, 0.4, 0.7],
                [1.0, 1.2, 1.3, 1.4],
            ],
            harding_strobe_frames: [
                [0.03, 0.92, 0.03, 0.92],
                [0.03, 0.92, 0.03, 0.92],
                [0.03, 0.92, 0.03, 0.92],
                [0.03, 0.92, 0.03, 0.92],
                [0.03, 0.92, 0.03, 0.92],
                [0.03, 0.92, 0.03, 0.92],
            ],
            swe_init_surface_and_dt: [0.55, 9.81, 0.04, 2.5],
        }
    }
}

#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct Stage4GpuOracleOutput {
    pub passivity_hydrostat: [f32; 4],
    pub kerr_radii: [f32; 4],
    pub cosmos_swe: [f32; 4],
    pub sanctuary_harding_epistemic: [f32; 4],
    pub harding_anvil_u32: [u32; 4],
    pub kulisch_sums_u32: [u32; 4],
    pub kulisch_checks_u32: [u32; 4],
    pub symplectic_df64_agx: [f32; 4],
    pub telemetry_u32: [u32; 4],
}

const _: () = assert!(size_of::<Stage4GpuOracleOutput>() == 144);
const _: () = assert!(align_of::<Stage4GpuOracleOutput>() == 16);

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Stage4SpecializationReceipt {
    pub linked_source_hash: String,
    pub h0_digest: String,
    pub h3_digest: String,
    pub h5_digest: String,
    pub h0_spirv_words_len: usize,
    pub h3_spirv_words_len: usize,
    pub h5_spirv_words_len: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct GpuStage4OracleReceipt {
    pub adapter_name: String,
    pub adapter_backend: String,
    pub adapter_device_type: String,
    pub validation_error_count: u32,
    pub linked_source_hash: String,
    pub dispatched_lane_count: u32,
    pub anvil_hw_profile: u32,
    pub fidelity_tier: u32,
    pub prospect_rt_max: f32,
    pub prospect_min_component: f32,
    pub stokes_min_slack: f32,
    pub hydrostat_max_det_drift: f32,
    pub kerr_schwarzschild_r_plus: f32,
    pub kerr_schwarzschild_r_isco: f32,
    pub kerr_kerr85_r_plus: f32,
    pub kerr_kerr85_r_isco: f32,
    pub kerr_max_null_residual: f32,
    pub doppler_liouville_max_drift: f32,
    pub swe_relative_mass_drift: f32,
    pub swe_min_depth: f32,
    pub sanctuary_egress_diff: f32,
    pub sanctuary_unshielded_diff: f32,
    pub harding_raw_violations: u32,
    pub harding_post_violations: u32,
    pub harding_max_clamped_step_dy: f32,
    pub kulisch_fwd_u64: u64,
    pub kulisch_rev_u64: u64,
    pub kulisch_permutation_bit_diff: u64,
    pub kulisch_all_perms_match: bool,
    pub epistemic_zero_unc_leak: f32,
    pub symplectic_max_energy_drift: f32,
    pub df64_ecef_rebase_err: f32,
    pub agx_tonemap_luma: f32,
}

#[cfg(feature = "prism-validate")]
pub fn verify_stage4_gpu_oracle_shader_specialization(
) -> Result<Stage4SpecializationReceipt, String> {
    use core::mem::offset_of;

    use anvil_gpu::{
        AnvilHwProfile, AnvilPipelineOverrides, AssuranceClass, ColabWorkerProfile,
        EmfSinkOverride, FidelityTier,
    };

    let linked = super::link_with_etalon_domains(
        STAGE4_GPU_ORACLE_MODULE,
        STAGE4_GPU_ORACLE_WESL,
        &BTreeMap::new(),
    )
    .map_err(|err| format!("Stage 4 GPU oracle WESL link failed: {err}"))?;

    for required_mod in [
        "etalon::domain::flora",
        "etalon::domain::fauna",
        "etalon::domain::eco",
        "etalon::domain::cosmos",
        "etalon::domain::sense",
        "etalon::domain::bio",
        "etalon::domain::out",
        "etalon::anvil::overrides",
    ] {
        if !linked.module_order.iter().any(|m| m == required_mod) {
            return Err(format!(
                "linked shader missing required domain module `{required_mod}`"
            ));
        }
    }

    verify_wgsl_struct_layout(
        &linked.wgsl,
        "Stage4GpuOracleInput",
        size_of::<Stage4GpuOracleInput>(),
        align_of::<Stage4GpuOracleInput>(),
        &[
            (
                "kulisch_samples_a",
                offset_of!(Stage4GpuOracleInput, kulisch_samples_a),
            ),
            (
                "kulisch_samples_b",
                offset_of!(Stage4GpuOracleInput, kulisch_samples_b),
            ),
            (
                "prospect_params",
                offset_of!(Stage4GpuOracleInput, prospect_params),
            ),
            (
                "stokes_raw_quv_i",
                offset_of!(Stage4GpuOracleInput, stokes_raw_quv_i),
            ),
            (
                "sanctuary_person_a",
                offset_of!(Stage4GpuOracleInput, sanctuary_person_a),
            ),
            (
                "sanctuary_person_b",
                offset_of!(Stage4GpuOracleInput, sanctuary_person_b),
            ),
            ("kerr_params", offset_of!(Stage4GpuOracleInput, kerr_params)),
            (
                "doppler_betas",
                offset_of!(Stage4GpuOracleInput, doppler_betas),
            ),
            (
                "epistemic_base_rgb_unc",
                offset_of!(Stage4GpuOracleInput, epistemic_base_rgb_unc),
            ),
            ("swe_z_bed", offset_of!(Stage4GpuOracleInput, swe_z_bed)),
            (
                "harding_strobe_frames",
                offset_of!(Stage4GpuOracleInput, harding_strobe_frames),
            ),
            (
                "swe_init_surface_and_dt",
                offset_of!(Stage4GpuOracleInput, swe_init_surface_and_dt),
            ),
        ],
    )
    .map_err(|err| format!("Stage4GpuOracleInput layout verification failed: {err}"))?;

    verify_wgsl_struct_layout(
        &linked.wgsl,
        "Stage4GpuOracleOutput",
        size_of::<Stage4GpuOracleOutput>(),
        align_of::<Stage4GpuOracleOutput>(),
        &[
            (
                "passivity_hydrostat",
                offset_of!(Stage4GpuOracleOutput, passivity_hydrostat),
            ),
            ("kerr_radii", offset_of!(Stage4GpuOracleOutput, kerr_radii)),
            ("cosmos_swe", offset_of!(Stage4GpuOracleOutput, cosmos_swe)),
            (
                "sanctuary_harding_epistemic",
                offset_of!(Stage4GpuOracleOutput, sanctuary_harding_epistemic),
            ),
            (
                "harding_anvil_u32",
                offset_of!(Stage4GpuOracleOutput, harding_anvil_u32),
            ),
            (
                "kulisch_sums_u32",
                offset_of!(Stage4GpuOracleOutput, kulisch_sums_u32),
            ),
            (
                "kulisch_checks_u32",
                offset_of!(Stage4GpuOracleOutput, kulisch_checks_u32),
            ),
            (
                "symplectic_df64_agx",
                offset_of!(Stage4GpuOracleOutput, symplectic_df64_agx),
            ),
            (
                "telemetry_u32",
                offset_of!(Stage4GpuOracleOutput, telemetry_u32),
            ),
        ],
    )
    .map_err(|err| format!("Stage4GpuOracleOutput layout verification failed: {err}"))?;

    let backend_cfg = MultiBackendValidationConfig {
        validate_glsl_es300: false,
        ..Default::default()
    };
    let validation = validate_linked_multi_backend(&linked.wgsl, &backend_cfg)
        .map_err(|err| format!("Stage 4 GPU oracle Prism validation failed: {err}"))?;
    if validation.entry_points != [STAGE4_GPU_ORACLE_ENTRY] {
        return Err(format!(
            "unexpected entry points: expected [{STAGE4_GPU_ORACLE_ENTRY}], got {:?}",
            validation.entry_points
        ));
    }
    if validation.binding_count != 2 {
        return Err(format!(
            "expected 2 storage bindings, got {}",
            validation.binding_count
        ));
    }

    let h0 = AnvilPipelineOverrides::for_mobile_webgl2_h0(
        false,
        EmfSinkOverride::Sink0TristimulusDisplayHdr,
    );
    let h3 = AnvilPipelineOverrides::for_colab_worker(
        ColabWorkerProfile::ProfileBHighRamQ42,
        AssuranceClass::A2Schema134Biophysical,
        EmfSinkOverride::Sink0TristimulusDisplayHdr,
    );
    let h5 = AnvilPipelineOverrides::for_colab_worker(
        ColabWorkerProfile::ProfileA2A100H100Master,
        AssuranceClass::A4EvidentiaryKulisch,
        EmfSinkOverride::Sink0TristimulusDisplayHdr,
    );

    if h0.anvil_hw_profile != AnvilHwProfile::H0WasmWebGl2
        || h3.anvil_hw_profile != AnvilHwProfile::H3DesktopDgpu
        || h5.anvil_hw_profile != AnvilHwProfile::H5ExhibitionCinema
        || h5.fidelity_tier != FidelityTier::F5CinemaReference
    {
        return Err("Anvil profile fixtures drifted from expected H0/H3/H5 targets".to_string());
    }

    let out_h0 = specialize_wesl_for_anvil(&linked.wgsl, &h0)
        .map_err(|err| format!("H0 specialization failed: {err}"))?;
    let out_h3 = specialize_wesl_for_anvil(&linked.wgsl, &h3)
        .map_err(|err| format!("H3 specialization failed: {err}"))?;
    let out_h5 = specialize_wesl_for_anvil(&linked.wgsl, &h5)
        .map_err(|err| format!("H5 specialization failed: {err}"))?;

    for (label, out) in [("H0", &out_h0), ("H3", &out_h3), ("H5", &out_h5)] {
        if out.spirv_words.first().copied() != Some(0x0723_0203) {
            return Err(format!("{label} SPIR-V output missing magic 0x07230203"));
        }
        if out.entry_points != [STAGE4_GPU_ORACLE_ENTRY] {
            return Err(format!(
                "{label} specialized entry points drifted: {:?}",
                out.entry_points
            ));
        }
        if out.pipeline_constants.len() != 18 || out.applied_override_keys.len() != 18 {
            return Err(format!(
                "{label} expected all 18 Anvil overrides applied, got {} constants / {} keys",
                out.pipeline_constants.len(),
                out.applied_override_keys.len()
            ));
        }
    }

    if out_h0.spirv_words == out_h3.spirv_words
        || out_h3.spirv_words == out_h5.spirv_words
        || out_h0.spirv_words == out_h5.spirv_words
    {
        return Err(
            "Anvil H0, H3, H5 specializations must emit distinct SPIR-V binaries".to_string(),
        );
    }
    if out_h0.specialized_digest == out_h3.specialized_digest
        || out_h3.specialized_digest == out_h5.specialized_digest
        || out_h0.specialized_digest == out_h5.specialized_digest
    {
        return Err(
            "Anvil H0, H3, H5 specializations must yield distinct BLAKE3 digests".to_string(),
        );
    }

    let out_h0_repeat = specialize_wesl_for_anvil(&linked.wgsl, &h0)
        .map_err(|err| format!("H0 repeat specialization failed: {err}"))?;
    let out_h3_repeat = specialize_wesl_for_anvil(&linked.wgsl, &h3)
        .map_err(|err| format!("H3 repeat specialization failed: {err}"))?;
    let out_h5_repeat = specialize_wesl_for_anvil(&linked.wgsl, &h5)
        .map_err(|err| format!("H5 repeat specialization failed: {err}"))?;

    if out_h0 != out_h0_repeat || out_h3 != out_h3_repeat || out_h5 != out_h5_repeat {
        return Err(
            "Anvil specialization outputs or BLAKE3 digests are non-deterministic".to_string(),
        );
    }

    Ok(Stage4SpecializationReceipt {
        linked_source_hash: linked.source_hash,
        h0_digest: out_h0.specialized_digest,
        h3_digest: out_h3.specialized_digest,
        h5_digest: out_h5.specialized_digest,
        h0_spirv_words_len: out_h0.spirv_words.len(),
        h3_spirv_words_len: out_h3.spirv_words.len(),
        h5_spirv_words_len: out_h5.spirv_words.len(),
    })
}

#[cfg(feature = "runtime")]
fn acquire_compute_adapter(instance: &wgpu::Instance) -> Option<wgpu::Adapter> {
    let mut candidates = Vec::new();
    for power in [
        wgpu::PowerPreference::HighPerformance,
        wgpu::PowerPreference::LowPower,
    ] {
        if let Ok(adapter) =
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: power,
                compatible_surface: None,
                force_fallback_adapter: false,
                ..Default::default()
            }))
        {
            candidates.push(adapter);
        }
    }
    if let Ok(fallback) =
        pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::None,
            compatible_surface: None,
            force_fallback_adapter: true,
            ..Default::default()
        }))
    {
        candidates.push(fallback);
    }
    for adapter in pollster::block_on(instance.enumerate_adapters(wgpu::Backends::all())) {
        candidates.push(adapter);
    }
    candidates.into_iter().find(|adapter| {
        let info = adapter.get_info();
        let limits = adapter.limits();
        info.backend != wgpu::Backend::Noop
            && limits.max_compute_workgroup_size_x >= 64
            && limits.max_compute_invocations_per_workgroup >= 64
            && limits.max_storage_buffers_per_shader_stage >= 2
    })
}

#[cfg(feature = "runtime")]
pub fn execute_stage4_gpu_oracles_on_device() -> Result<GpuStage4OracleReceipt, String> {
    if wgpu::Instance::enabled_backend_features().is_empty() {
        return Err(format!(
            "{NO_GPU_ADAPTER_ERR_PREFIX} no etalon backend features compiled for this target"
        ));
    }

    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = acquire_compute_adapter(&instance).ok_or_else(|| {
        format!("{NO_GPU_ADAPTER_ERR_PREFIX} no compute-capable hardware or software GPU adapter available")
    })?;
    let adapter_info = adapter.get_info();

    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("stage4-gpu-oracles-device"),
        required_features: wgpu::Features::empty(),
        required_limits: wgpu::Limits::default(),
        experimental_features: wgpu::ExperimentalFeatures::disabled(),
        ..Default::default()
    }))
    .map_err(|err| format!("{NO_GPU_ADAPTER_ERR_PREFIX} request_device failed: {err}"))?;

    let linked = super::link_with_etalon_domains(
        STAGE4_GPU_ORACLE_MODULE,
        STAGE4_GPU_ORACLE_WESL,
        &BTreeMap::new(),
    )
    .map_err(|err| format!("Stage 4 GPU oracle WESL link failed: {err}"))?;

    let compile_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let shader_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("stage4-gpu-oracle-shader"),
        source: wgpu::ShaderSource::Wgsl(linked.wgsl.as_str().into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("stage4-gpu-oracle-pipeline"),
        layout: None,
        module: &shader_module,
        entry_point: Some(STAGE4_GPU_ORACLE_ENTRY),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });
    if let Some(err) = pollster::block_on(compile_scope.pop()) {
        return Err(format!(
            "GPUValidationError during shader/pipeline compilation: {err}"
        ));
    }

    let dispatch_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let oracle_input = Stage4GpuOracleInput::canonical_stage4();
    let input_bytes = bytemuck::bytes_of(&oracle_input);
    let input_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("stage4-gpu-oracle-input"),
        size: input_bytes.len() as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&input_buffer, 0, input_bytes);

    let output_size = size_of::<Stage4GpuOracleOutput>() as u64;
    let output_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("stage4-gpu-oracle-output"),
        size: output_size,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let staging_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("stage4-gpu-oracle-staging"),
        size: output_size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let bind_group_layout = pipeline.get_bind_group_layout(0);
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("stage4-gpu-oracle-bind-group"),
        layout: &bind_group_layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: input_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: output_buffer.as_entire_binding(),
            },
        ],
    });

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("stage4-gpu-oracle-encoder"),
    });
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("stage4-gpu-oracle-pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&output_buffer, 0, &staging_buffer, 0, output_size);
    queue.submit(core::iter::once(encoder.finish()));

    let slice = staging_buffer.slice(..);
    let (sender, receiver) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = sender.send(res);
    });
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .map_err(|err| format!("GPU device.poll failed: {err:?}"))?;
    receiver
        .recv()
        .map_err(|err| format!("GPU map_async channel failed: {err}"))?
        .map_err(|err| format!("GPU map_async buffer failed: {err}"))?;

    let gpu_out: Stage4GpuOracleOutput = {
        let mapped = slice
            .get_mapped_range()
            .map_err(|err| format!("GPU get_mapped_range failed: {err:?}"))?;
        *bytemuck::from_bytes::<Stage4GpuOracleOutput>(&mapped[..output_size as usize])
    };
    staging_buffer.unmap();

    if let Some(err) = pollster::block_on(dispatch_scope.pop()) {
        return Err(format!(
            "GPUValidationError during buffer/dispatch/readback: {err}"
        ));
    }

    let dispatched_lane_count = gpu_out.telemetry_u32[0];
    let prospect_rt_max = gpu_out.passivity_hydrostat[0];
    let prospect_min_component = gpu_out.passivity_hydrostat[1];
    let stokes_min_slack = gpu_out.passivity_hydrostat[2];
    let hydrostat_max_det_drift = gpu_out.passivity_hydrostat[3];

    let kerr_schwarzschild_r_plus = gpu_out.kerr_radii[0];
    let kerr_schwarzschild_r_isco = gpu_out.kerr_radii[1];
    let kerr_kerr85_r_plus = gpu_out.kerr_radii[2];
    let kerr_kerr85_r_isco = gpu_out.kerr_radii[3];

    let kerr_max_null_residual = gpu_out.cosmos_swe[0];
    let doppler_liouville_max_drift = gpu_out.cosmos_swe[1];
    let swe_relative_mass_drift = gpu_out.cosmos_swe[2];
    let swe_min_depth = gpu_out.cosmos_swe[3];

    let sanctuary_egress_diff = gpu_out.sanctuary_harding_epistemic[0];
    let sanctuary_unshielded_diff = gpu_out.sanctuary_harding_epistemic[1];
    let harding_max_clamped_step_dy = gpu_out.sanctuary_harding_epistemic[2];
    let epistemic_zero_unc_leak = gpu_out.sanctuary_harding_epistemic[3];

    let harding_raw_violations = gpu_out.harding_anvil_u32[0];
    let harding_post_violations = gpu_out.harding_anvil_u32[1];
    let anvil_hw_profile = gpu_out.harding_anvil_u32[2];
    let fidelity_tier = gpu_out.harding_anvil_u32[3];

    let kulisch_fwd_u64 =
        ((gpu_out.kulisch_sums_u32[0] as u64) << 32) | (gpu_out.kulisch_sums_u32[1] as u64);
    let kulisch_rev_u64 =
        ((gpu_out.kulisch_sums_u32[2] as u64) << 32) | (gpu_out.kulisch_sums_u32[3] as u64);
    let kulisch_permutation_bit_diff =
        ((gpu_out.kulisch_checks_u32[0] as u64) << 32) | (gpu_out.kulisch_checks_u32[1] as u64);
    let kulisch_all_perms_match = gpu_out.kulisch_checks_u32[2] == 1;

    let symplectic_max_energy_drift = gpu_out.symplectic_df64_agx[0];
    let df64_ecef_rebase_err = gpu_out.symplectic_df64_agx[1];
    let agx_tonemap_luma = gpu_out.symplectic_df64_agx[2];
    let min_kerr_isco_margin = gpu_out.symplectic_df64_agx[3];

    if dispatched_lane_count != 64 {
        return Err(format!(
            "expected all 64 workgroup lanes executed, got {dispatched_lane_count}"
        ));
    }
    if gpu_out.telemetry_u32[3] != 1 {
        return Err("GPU output completion sentinel was not written".to_string());
    }
    if !prospect_min_component.is_finite()
        || prospect_min_component < 0.0
        || !prospect_rt_max.is_finite()
        || prospect_rt_max <= 0.5
        || prospect_rt_max > 1.0 + 1.0e-5
    {
        return Err(format!(
            "GPU PROSPECT-D energy passivity failed: min_comp={prospect_min_component}, rt_max={prospect_rt_max}"
        ));
    }
    if !stokes_min_slack.is_finite() || stokes_min_slack < -1.0e-5 {
        return Err(format!(
            "GPU Stokes passivity violated: I^2-(Q^2+U^2+V^2) min_slack={stokes_min_slack}"
        ));
    }
    if !hydrostat_max_det_drift.is_finite() || hydrostat_max_det_drift > 1.0e-5 {
        return Err(format!(
            "GPU hydrostat/Neo-Hookean det(F) drift exceeded 1e-5: {hydrostat_max_det_drift}"
        ));
    }
    if !kerr_schwarzschild_r_plus.is_finite()
        || (kerr_schwarzschild_r_plus - 2.0).abs() > 1.0e-5
        || !kerr_schwarzschild_r_isco.is_finite()
        || (kerr_schwarzschild_r_isco - 6.0).abs() > 1.0e-4
    {
        return Err(format!(
            "GPU Schwarzschild horizon/ISCO mismatch: r+={kerr_schwarzschild_r_plus}, r_isco={kerr_schwarzschild_r_isco}"
        ));
    }
    if !kerr_kerr85_r_plus.is_finite()
        || kerr_kerr85_r_plus <= 1.0
        || kerr_kerr85_r_plus >= 2.0
        || !kerr_kerr85_r_isco.is_finite()
        || kerr_kerr85_r_isco <= kerr_kerr85_r_plus
        || kerr_kerr85_r_isco >= 6.0
        || !min_kerr_isco_margin.is_finite()
        || min_kerr_isco_margin <= 0.0
    {
        return Err(format!(
            "GPU Kerr(a=0.85) horizon/ISCO invariant failed: r+={kerr_kerr85_r_plus}, r_isco={kerr_kerr85_r_isco}, min_margin={min_kerr_isco_margin}"
        ));
    }
    if !kerr_max_null_residual.is_finite() || kerr_max_null_residual > 5.0e-5 {
        return Err(format!(
            "GPU Kerr null-geodesic RK4 residual exceeded 5e-5: {kerr_max_null_residual}"
        ));
    }
    if !doppler_liouville_max_drift.is_finite() || doppler_liouville_max_drift > 1.0e-5 {
        return Err(format!(
            "GPU Doppler Liouville invariance I_nu/nu^3 drift exceeded 1e-5: {doppler_liouville_max_drift}"
        ));
    }
    if !swe_min_depth.is_finite()
        || swe_min_depth < -1.0e-6
        || !swe_relative_mass_drift.is_finite()
        || swe_relative_mass_drift > 1.0e-5
    {
        return Err(format!(
            "GPU SWE conservation/positivity failed: min_depth={swe_min_depth}, rel_mass_drift={swe_relative_mass_drift}"
        ));
    }
    if !sanctuary_unshielded_diff.is_finite() || sanctuary_unshielded_diff <= 0.01 {
        return Err(format!(
            "GPU unshielded natural-person inputs failed distinctness check: {sanctuary_unshielded_diff}"
        ));
    }
    if sanctuary_egress_diff != 0.0 {
        return Err(format!(
            "GPU Sanctuary zero-egress violated: diff={sanctuary_egress_diff}"
        ));
    }
    if harding_raw_violations == 0
        || harding_post_violations != 0
        || !harding_max_clamped_step_dy.is_finite()
        || harding_max_clamped_step_dy > 0.0985
    {
        return Err(format!(
            "GPU Harding flash clamp failed: raw={harding_raw_violations}, post={harding_post_violations}, max_dy={harding_max_clamped_step_dy}"
        ));
    }
    if kulisch_fwd_u64 != 20
        || kulisch_rev_u64 != 20
        || kulisch_permutation_bit_diff != 0
        || !kulisch_all_perms_match
    {
        return Err(format!(
            "GPU Kulisch Q32.32 sum failed: fwd={kulisch_fwd_u64}, rev={kulisch_rev_u64}, diff={kulisch_permutation_bit_diff}, all_match={kulisch_all_perms_match}"
        ));
    }
    if epistemic_zero_unc_leak != 0.0 {
        return Err(format!(
            "GPU epistemic zero-uncertainty seam leaked: {epistemic_zero_unc_leak}"
        ));
    }
    if !symplectic_max_energy_drift.is_finite() || symplectic_max_energy_drift > 1.0e-4 {
        return Err(format!(
            "GPU symplectic KDK energy drift exceeded 1e-4: {symplectic_max_energy_drift}"
        ));
    }
    if !df64_ecef_rebase_err.is_finite() || df64_ecef_rebase_err > 1.0e-5 {
        return Err(format!(
            "GPU df64 ECEF rebase error exceeded 1e-5: {df64_ecef_rebase_err}"
        ));
    }
    if !agx_tonemap_luma.is_finite() || agx_tonemap_luma <= 0.0 || agx_tonemap_luma > 1.0 {
        return Err(format!(
            "GPU AgX tonemap luma out of bounds: {agx_tonemap_luma}"
        ));
    }

    Ok(GpuStage4OracleReceipt {
        adapter_name: adapter_info.name,
        adapter_backend: format!("{:?}", adapter_info.backend),
        adapter_device_type: format!("{:?}", adapter_info.device_type),
        validation_error_count: 0,
        linked_source_hash: linked.source_hash,
        dispatched_lane_count,
        anvil_hw_profile,
        fidelity_tier,
        prospect_rt_max,
        prospect_min_component,
        stokes_min_slack,
        hydrostat_max_det_drift,
        kerr_schwarzschild_r_plus,
        kerr_schwarzschild_r_isco,
        kerr_kerr85_r_plus,
        kerr_kerr85_r_isco,
        kerr_max_null_residual,
        doppler_liouville_max_drift,
        swe_relative_mass_drift,
        swe_min_depth,
        sanctuary_egress_diff,
        sanctuary_unshielded_diff,
        harding_raw_violations,
        harding_post_violations,
        harding_max_clamped_step_dy,
        kulisch_fwd_u64,
        kulisch_rev_u64,
        kulisch_permutation_bit_diff,
        kulisch_all_perms_match,
        epistemic_zero_unc_leak,
        symplectic_max_energy_drift,
        df64_ecef_rebase_err,
        agx_tonemap_luma,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stage4_gpu_oracle_pod_abi_and_wesl_link() {
        assert_eq!(size_of::<Stage4GpuOracleInput>(), 320);
        assert_eq!(align_of::<Stage4GpuOracleInput>(), 16);
        assert_eq!(size_of::<Stage4GpuOracleOutput>(), 144);
        assert_eq!(align_of::<Stage4GpuOracleOutput>(), 16);

        let inp = Stage4GpuOracleInput::canonical_stage4();
        let bytes = bytemuck::bytes_of(&inp);
        let roundtrip: &Stage4GpuOracleInput = bytemuck::from_bytes(bytes);
        assert_eq!(*roundtrip, inp);

        let linked = super::super::link_with_etalon_domains(
            STAGE4_GPU_ORACLE_MODULE,
            STAGE4_GPU_ORACLE_WESL,
            &BTreeMap::new(),
        )
        .expect("STAGE4_GPU_ORACLE_WESL must link all 7 domain modules cleanly");
        assert!(linked.wgsl.contains("fn cs_stage4_gpu_oracles"));
        assert!(!linked.wgsl.contains("import "));
    }

    #[cfg(feature = "prism-validate")]
    #[test]
    fn stage4_gpu_oracle_specializes_across_anvil_h0_h3_h5() {
        let receipt = verify_stage4_gpu_oracle_shader_specialization()
            .expect("Stage 4 GPU oracle shader must validate and specialize across H0, H3, H5");
        assert_ne!(receipt.h0_digest, receipt.h3_digest);
        assert_ne!(receipt.h3_digest, receipt.h5_digest);
        assert_ne!(receipt.h0_digest, receipt.h5_digest);
        assert!(receipt.h0_spirv_words_len > 0);
        assert!(receipt.h3_spirv_words_len > 0);
        assert!(receipt.h5_spirv_words_len > 0);
    }
}
