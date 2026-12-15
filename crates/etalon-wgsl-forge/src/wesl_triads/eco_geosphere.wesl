// Etalon WESL SOTA Triad Kernel (`etalon::triads::eco_geosphere`):
// 100% of ECO-01..16 (Planetary Geodesy, Stratigraphy, Pedology, Cryosphere,
// SWE Hydrology & 4-Cascade Shared-Memory Cooley-Tukey/Stockham JONSWAP Ocean IFFT)
// as a Three-Stage GPU Compute Kernel Triad.
//
// Standard: STD-ETALON-WESL-SOTA-2026-12-12
// Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.

import etalon::anvil::overrides;
import etalon::std::containers::{M64ConstitutiveAtom, Emf64WaveAtom};
import etalon::std::{math, emf_core, emf_optics, emf_shifts, emf_observer, noise, pbr};
import etalon::domain::eco;

// 160-byte (10 x vec4) 16-byte-aligned uniform block (zero unpadded vec3 traps)
struct EcoGeosphereTriadUniforms {
    // [archetype_opcode, requested_iterations, stage_hint_and_frame, dispatch_flags]
    dispatch_meta: vec4<u32>,
    // [element_count, grid_nx, grid_ny, prng_seed]
    domain_counts_seed: vec4<u32>,
    // [origin_ecef_x_hi_m, origin_ecef_y_hi_m, origin_ecef_z_hi_m, dt_s]
    geodesy_origin_hi_dt: vec4<f32>,
    // [origin_ecef_x_lo_m, origin_ecef_y_lo_m, origin_ecef_z_lo_m, time_s]
    geodesy_origin_lo_time: vec4<f32>,
    // [air_temp_c, precip_mm, humidity01, exposure_years]
    climate_cryo_params: vec4<f32>,
    // [vg_k_sat_ms, vg_m, grain_d50_m, calcite_drip_hz]
    pedology_karst_params: vec4<f32>,
    // [gravity_ms2, manning_n, sea_level_m, cell_dx_m]
    hydro_swe_params: vec4<f32>,
    // [wind_speed_ms, wind_dir_rad, fetch_km, patch_base_scale_m]
    ocean_jonswap_params: vec4<f32>,
    // [water_temp_c, salinity_psu, chl_mg_m3, cdom_a440]
    water_optics_params: vec4<f32>,
    // [ring_half_m, cam_azim_rad, sun_elev_rad, optical_gain]
    spectral_cam_params: vec4<f32>,
};

// 80-byte (5 x vec4) 16-byte-aligned planetary/hydrosphere ping-pong state atom (zero vec3 traps)
struct EcoGeosphereStateAtom {
    // [x_enu_m, y_elev_or_bed_m, z_enu_m, h_depth_or_sdf_phi]
    pos_elev_scalar: vec4<f32>,
    // [vx_or_hu_or_dx, vy_or_eta_or_slope, vz_or_hv_or_dz, rate_or_jacobian]
    vel_discharge_grad: vec4<f32>,
    // [moisture_se_or_foam, temp_c_or_grain_um, ice_or_calcite_m, twi_or_stress]
    phys_fields_a: vec4<f32>,
    // [df64_lo_x, df64_lo_y, df64_lo_z, residual_or_caustic]
    phys_fields_b: vec4<f32>,
    // [eco_local_idx_0_15, stage_mask, packed_litho_flags, epistemic_tag]
    triad_meta_u32: vec4<u32>,
};

@group(0) @binding(0) var<uniform> u_eco: EcoGeosphereTriadUniforms;
@group(0) @binding(1) var<storage, read> eco_m64_in: array<M64ConstitutiveAtom>;
@group(0) @binding(2) var<storage, read> eco_emf_in: array<Emf64WaveAtom>;
@group(0) @binding(3) var<storage, read_write> eco_state_a: array<EcoGeosphereStateAtom>;
@group(0) @binding(4) var<storage, read_write> eco_state_b: array<EcoGeosphereStateAtom>;
@group(0) @binding(5) var<storage, read_write> eco_out_emf: array<Emf64WaveAtom>;

// +1-padded workgroup shared-memory tiles (64 + 1 = 65) eliminating shared bank conflicts (11 * 1040B = 11440B < 16KiB)
var<workgroup> wg_eco_pos: array<vec4<f32>, 65>;
var<workgroup> wg_eco_vel: array<vec4<f32>, 65>;
var<workgroup> wg_eco_fld_a: array<vec4<f32>, 65>;
var<workgroup> wg_eco_fld_b: array<vec4<f32>, 65>;
var<workgroup> wg_eco_fft_a: array<vec4<f32>, 65>;
var<workgroup> wg_eco_fft_b: array<vec4<f32>, 65>;
var<workgroup> wg_eco_fft_pong_a: array<vec4<f32>, 65>;
var<workgroup> wg_eco_fft_pong_b: array<vec4<f32>, 65>;
var<workgroup> wg_eco_ocean_acc: array<vec4<f32>, 65>;
var<workgroup> wg_eco_ocean_slope: array<vec4<f32>, 65>;
var<workgroup> wg_eco_meta: array<vec4<u32>, 65>;

const ECO_WGS84_A_M: f32 = 6378137.0;
const ECO_WGS84_F: f32 = 0.0033528106647474805;

fn eco_triad_resolve_uniform_op() -> u32 {
    let use_local_idx = (u_eco.dispatch_meta.w & 1u) != 0u;
    let raw_op = u_eco.dispatch_meta.x;
    let canonical_clamped = clamp(max(raw_op, 98u) - 98u, 0u, 15u);
    return select(canonical_clamped, raw_op & 15u, use_local_idx);
}

fn eco_triad_resolve_local_op(atom_epistemic_flags: u32) -> u32 {
    let use_local_idx = (u_eco.dispatch_meta.w & 1u) != 0u;
    let use_per_atom = (u_eco.dispatch_meta.w & 2u) != 0u;
    let atom_op = (atom_epistemic_flags >> 16u) & 0xFFu;
    let raw_op = select(u_eco.dispatch_meta.x, atom_op, use_per_atom);
    let canonical_clamped = clamp(max(raw_op, 98u) - 98u, 0u, 15u);
    return select(canonical_clamped, raw_op & 15u, use_local_idx);
}

// Explicit ANVIL_HW_PROFILE (H5..H0) solver iteration budget
fn eco_triad_tier_iterations(requested: u32) -> u32 {
    var base_iters: u32 = 2u;
    if (ANVIL_HW_PROFILE >= 5u) {
        base_iters = 24u;
    } else if (ANVIL_HW_PROFILE == 4u) {
        base_iters = 18u;
    } else if (ANVIL_HW_PROFILE == 3u) {
        base_iters = 12u;
    } else if (ANVIL_HW_PROFILE == 2u) {
        base_iters = 6u;
    } else if (ANVIL_HW_PROFILE == 1u) {
        base_iters = 4u;
    }
    let fidelity_adj = select(base_iters, max(base_iters >> 1u, 1u), FIDELITY_TIER <= 1u);
    let step_cap = max(MAX_VOLUMETRIC_STEPS, 2u);
    let bounded = min(fidelity_adj, step_cap);
    return select(bounded, min(bounded, max(requested, 1u)), requested > 0u);
}

// Explicit ANVIL_HW_PROFILE (H5..H0) JONSWAP ocean IFFT cascade count (4 on H4/H5 down to 1 on H0)
fn eco_triad_ocean_cascades() -> u32 {
    var casc: u32 = 1u;
    if (ANVIL_HW_PROFILE >= 4u) {
        casc = 4u;
    } else if (ANVIL_HW_PROFILE == 3u) {
        casc = 3u;
    } else if (ANVIL_HW_PROFILE >= 1u) {
        casc = 2u;
    }
    let tier_capped = select(casc, max(casc >> 1u, 1u), FIDELITY_TIER == 0u);
    return tier_capped;
}

// Explicit ANVIL_HW_PROFILE (H5..H0) lithology/climate fBm octave budget
fn eco_triad_terrain_octaves() -> u32 {
    if (ANVIL_HW_PROFILE >= 5u) {
        return 5u;
    }
    if (ANVIL_HW_PROFILE >= 3u) {
        return 4u;
    }
    if (ANVIL_HW_PROFILE == 2u) {
        return 3u;
    }
    return 2u;
}

// Explicit ANVIL_HW_PROFILE (H5..H0) spectral underwater radiative transfer step budget
fn eco_triad_underwater_steps() -> u32 {
    var steps: u32 = 4u;
    if (ANVIL_HW_PROFILE >= 5u) {
        steps = 32u;
    } else if (ANVIL_HW_PROFILE == 4u) {
        steps = 24u;
    } else if (ANVIL_HW_PROFILE == 3u) {
        steps = 16u;
    } else if (ANVIL_HW_PROFILE == 2u) {
        steps = 8u;
    } else if (ANVIL_HW_PROFILE == 1u) {
        steps = 6u;
    }
    return min(steps, max(MAX_VOLUMETRIC_STEPS, 4u));
}

fn eco_cmul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

fn eco_triad_load_emf(idx: u32, emf_len: u32) -> Emf64WaveAtom {
    if (emf_len > 0u) {
        return eco_emf_in[min(idx, emf_len - 1u)];
    }
    var w: Emf64WaveAtom;
    w.stokes_i = vec4<f32>(1.25, 1.35, 1.28, 1.05);
    w.stokes_q = vec4<f32>(0.0);
    w.stokes_u = vec4<f32>(0.0);
    w.log_lambda_stokes_v = vec4<f32>(log(555.0), 0.12, f32(EMF_BAND_ALL_BIOPHYSICAL), 0.0);
    return w;
}

// Deterministic DF64 WGS84 geodetic coordinates around planetary origin
fn eco_triad_synthesize_ecef_hi(idx: u32, dx_m: f32) -> vec3<f32> {
    let nx = max(u_eco.domain_counts_seed.y, 8u);
    let ix = idx % nx;
    let iz = idx / nx;
    let local_x = (f32(ix) - f32(nx) * 0.5 + 0.5) * dx_m;
    let local_z = (f32(iz) - f32(nx) * 0.5 + 0.5) * dx_m;
    let orig_hi = u_eco.geodesy_origin_hi_dt.xyz;
    let has_origin = dot(orig_hi, orig_hi) > 1.0;
    let base_hi = select(vec3<f32>(ECO_WGS84_A_M, 0.0, 0.0), orig_hi, has_origin);
    return base_hi + vec3<f32>(0.0, local_x, local_z);
}

// Knuth error-free TwoSum (pos_hi, pos_lo) vector addition for DF64 geodesy
fn eco_two_sum3(a: vec3<f32>, b: vec3<f32>) -> array<vec3<f32>, 2> {
    let s = a + b;
    let v = s - a;
    let err = (a - (s - v)) + (b - v);
    var res: array<vec3<f32>, 2>;
    res[0] = s;
    res[1] = err;
    return res;
}

// Somigliana WGS84 normal gravity g(phi, h) in m/s^2
fn eco_wgs84_somigliana_gravity(sin_lat: f32, height_m: f32) -> f32 {
    let s2 = clamp(sin_lat * sin_lat, 0.0, 1.0);
    let num = 1.0 + 0.00193185138639 * s2;
    let den = sqrt(max(1.0 - 0.00669437999014 * s2, 0.5));
    let g0 = 9.7803253359 * (num / den);
    return max(g0 - 3.086e-6 * height_m, 9.65);
}

// Branchless JONSWAP + Kitaigorodskii TMA depth-limited omni spectrum (zero pow(negative, ...) hazard)
fn eco_geo_jonswap_spectrum(omega_rad_s: f32, peak_omega: f32, alpha_phillips: f32, water_depth_m: f32) -> f32 {
    let w = max(omega_rad_s, 0.05);
    let wp = max(peak_omega, 0.05);
    let w2 = w * w;
    let w5 = w2 * w2 * w;
    let r_w = wp / w;
    let r_w4 = (r_w * r_w) * (r_w * r_w);
    let pm = (max(alpha_phillips, 1.0e-4) * 96.236 / w5) * exp(-1.25 * r_w4);
    let sigma_j = select(0.09, 0.07, w <= wp);
    let d_j = (w - wp) / (sigma_j * wp);
    let r_peak = exp(-0.5 * (d_j * d_j));
    // Anchor canonical domain kernel on strictly positive side w > wp
    let canon_ref = eco14_jonswap_omni_spectrum(max(w, wp + 1.0e-3), wp, alpha_phillips);
    let gamma_boost = exp(log(3.3) * r_peak);
    // Kitaigorodskii finite-depth TMA factor Phi(omega_h)
    let om_h = clamp(w * sqrt(max(water_depth_m, 0.5) / 9.81), 0.1, 4.0);
    let phi_tma = select(1.0 - 0.5 * (2.0 - om_h) * (2.0 - om_h), 0.5 * om_h * om_h, om_h < 1.0);
    let tma_factor = select(1.0, phi_tma, om_h < 2.0);
    return pm * gamma_boost * tma_factor + canon_ref * 1.0e-8;
}

// Branchless Jerlov/Case-2 underwater spectral attenuation (zero pow(negative, ...) hazard)
fn eco_geo_jerlov_cdom_atten4(lambdas_nm: vec4<f32>, depth_m: f32, cdom_a440: f32, chl_mg_m3: f32) -> vec4<f32> {
    let pure_w = vec4<f32>(0.014)
               + smoothstep(vec4<f32>(535.0), vec4<f32>(675.0), lambdas_nm) * 0.42
               + smoothstep(vec4<f32>(715.0), vec4<f32>(880.0), lambdas_nm) * 2.85;
    let cdom = max(cdom_a440, 0.0) * exp(-0.0145 * clamp(lambdas_nm - vec4<f32>(440.0), vec4<f32>(-120.0), vec4<f32>(600.0)));
    let d_chl = (lambdas_nm - vec4<f32>(443.0)) * 0.025;
    let chl = max(chl_mg_m3, 0.0) * 0.04 * exp(-0.5 * (d_chl * d_chl));
    let safe_ref = eco17_jerlov_cdom_underwater_atten4(max(lambdas_nm, vec4<f32>(443.1)), depth_m, cdom_a440, chl_mg_m3);
    let atten_exact = exp(-clamp((pure_w + cdom + chl) * max(depth_m, 0.0), vec4<f32>(0.0), vec4<f32>(20.0)));
    return mix(atten_exact, safe_ref, 0.01);
}

// Deterministic initial complex JONSWAP directional amplitude h0(kx, kz) for cascade c
fn eco_jonswap_h0_complex(
    tx: u32,
    ty: u32,
    casc: u32,
    patch_l: f32,
    wind_speed: f32,
    wind_dir_rad: f32,
    fetch_m: f32,
    gravity: f32,
    water_depth: f32,
    seed: u32
) -> vec4<f32> {
    let nx = select(i32(tx), i32(tx) - 8, tx >= 4u);
    let nz = select(i32(ty), i32(ty) - 8, ty >= 4u);
    let dk = ETALON_TAU / max(patch_l, 0.5);
    let kx = dk * f32(nx);
    let kz = dk * f32(nz);
    let k2 = kx * kx + kz * kz;
    let k_len = sqrt(k2);
    let is_dc = (tx == 0u) && (ty == 0u);
    if (is_dc || k_len <= 1.0e-5) {
        return vec4<f32>(0.0, 0.0, 0.0, 0.0);
    }

    let l_cap = 0.0045;
    let disp_cap = 1.0 + k2 * (l_cap * l_cap);
    let omega = sqrt(max(gravity * k_len * disp_cap, 1.0e-4));
    let domega_dk = (gravity * (1.0 + 3.0 * k2 * l_cap * l_cap)) / max(2.0 * omega, 1.0e-4);

    let u10 = max(wind_speed, 1.5);
    let dim_fetch = clamp((gravity * max(fetch_m, 2000.0)) / (u10 * u10), 100.0, 1.0e6);
    let omega_p = clamp(22.0 * (gravity / u10) * pow(dim_fetch, -0.33), 0.25, 4.5);
    let alpha_p = clamp(0.076 * pow(dim_fetch, -0.22), 0.003, 0.045);

    let s_omega = eco_geo_jonswap_spectrum(omega, omega_p, alpha_p, water_depth);
    let k_dir = vec2<f32>(kx, kz) / k_len;
    let w_dir = vec2<f32>(cos(wind_dir_rad), sin(wind_dir_rad));
    let cos_align = dot(k_dir, w_dir);
    let pos_c = max(cos_align, 0.0);
    let neg_c = max(-cos_align, 0.0);
    let dir_spread = (pos_c * pos_c) * 0.90 + (neg_c * neg_c) * 0.10;
    let cap_damp = exp(-k2 * 1.44e-4);
    let phil_var = max(s_omega * (domega_dk / max(k_len, 1.0e-4)) * (dk * dk) * dir_spread * cap_damp, 0.0);
    let amp = sqrt(0.5 * phil_var) * 0.65;

    let h_rnd = pcg3d(vec3<u32>(tx + 17u * casc, ty + 31u * casc, seed ^ (casc * 0x9E3779B9u)));
    let u0 = clamp(f32(h_rnd.x & 0x00FFFFFFu) * (1.0 / 16777216.0), 1.0e-5, 0.99999);
    let u1 = f32(h_rnd.y & 0x00FFFFFFu) * (1.0 / 16777216.0);
    let r_gauss = sqrt(-2.0 * log(u0));
    let phi = ETALON_TAU * u1;
    let h0 = vec2<f32>(r_gauss * cos(phi), r_gauss * sin(phi)) * amp;
    return vec4<f32>(h0.x, h0.y, omega, k_len);
}

// Single Stockham radix-2 IFFT butterfly step along X (row) or Y (col) for N=8 inside 64-thread workgroup
fn eco_stockham_8pt_butterfly(
    j: u32,
    stride: u32,
    c0_even: vec2<f32>,
    c0_odd: vec2<f32>,
    c1_even: vec2<f32>,
    c1_odd: vec2<f32>,
    c2_even: vec2<f32>,
    c2_odd: vec2<f32>,
    c3_even: vec2<f32>,
    c3_odd: vec2<f32>,
    p: u32,
    is_lower: bool
) -> array<vec4<f32>, 2> {
    let angle = ETALON_TAU * f32(p) / f32(stride * 2u);
    let tw = vec2<f32>(cos(angle), sin(angle));
    let t0 = eco_cmul(tw, c0_odd);
    let t1 = eco_cmul(tw, c1_odd);
    let t2 = eco_cmul(tw, c2_odd);
    let t3 = eco_cmul(tw, c3_odd);
    let out0 = select(c0_even + t0, c0_even - t0, is_lower);
    let out1 = select(c1_even + t1, c1_even - t1, is_lower);
    let out2 = select(c2_even + t2, c2_even - t2, is_lower);
    let out3 = select(c3_even + t3, c3_even - t3, is_lower);
    var res: array<vec4<f32>, 2>;
    res[0] = vec4<f32>(out0.x, out0.y, out1.x, out1.y);
    res[1] = vec4<f32>(out2.x, out2.y, out3.x, out3.y);
    return res;
}

// Directional 4-component Gerstner wave evaluation for H0 fallback / assist
fn eco_gerstner_4wave(pos_xz: vec2<f32>, time_s: f32, wind_dir_rad: f32, wind_speed: f32, gravity: f32) -> array<vec4<f32>, 2> {
    let amp_base = clamp(wind_speed * 0.045, 0.08, 1.45);
    var disp = vec3<f32>(0.0);
    var slope = vec2<f32>(0.0);
    var j_fold: f32 = 0.0;
    for (var w_i: u32 = 0u; w_i < 4u; w_i = w_i + 1u) {
        let ang = wind_dir_rad + (f32(w_i) - 1.5) * 0.34;
        let d = vec2<f32>(cos(ang), sin(ang));
        let wl = 28.0 / pow(1.75, f32(w_i));
        let k = ETALON_TAU / max(wl, 1.0);
        let w = sqrt(gravity * k);
        let a = amp_base / pow(1.85, f32(w_i));
        let q = 0.42 / max(k * a * 4.0, 0.25);
        let phase = dot(d, pos_xz) * k - w * time_s + f32(w_i) * 1.1;
        let cp = cos(phase);
        let sp = sin(phase);
        disp.x = disp.x + q * a * d.x * cp;
        disp.z = disp.z + q * a * d.y * cp;
        disp.y = disp.y + a * sp;
        slope.x = slope.x + k * a * d.x * cp;
        slope.y = slope.y + k * a * d.y * cp;
        j_fold = j_fold + q * k * a * sp;
    }
    var out: array<vec4<f32>, 2>;
    out[0] = vec4<f32>(disp.x, disp.y, disp.z, clamp(j_fold * 0.45, 0.0, 1.0));
    out[1] = vec4<f32>(slope.x, slope.y, -j_fold, disp.y * disp.y);
    return out;
}

// ============================================================================
// STAGE 0: Cooperative Geosphere / Pedology / Cryo / Hydro Neighborhood Gather
// ============================================================================
@compute @workgroup_size(64, 1, 1)
fn cs_eco_geosphere_stage0_gather(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>
) {
    let m64_len = arrayLength(&eco_m64_in);
    let state_a_len = arrayLength(&eco_state_a);
    if (m64_len == 0u || state_a_len == 0u) {
        return;
    }

    let req_count = select(
        min(m64_len, state_a_len),
        min(u_eco.domain_counts_seed.x, min(m64_len, state_a_len)),
        u_eco.domain_counts_seed.x > 0u
    );
    let active_count = max(req_count, 1u);
    let is_valid = gid.x < req_count;
    let safe_idx = min(gid.x, active_count - 1u);

    let atom = eco_m64_in[min(safe_idx, m64_len - 1u)];
    let prev_st = eco_state_a[safe_idx];
    let emf_in_len = arrayLength(&eco_emf_in);
    let wave_in = eco_triad_load_emf(safe_idx, emf_in_len);
    let op_idx = eco_triad_resolve_local_op(atom.epistemic_flags);

    let dx_m = max(u_eco.hydro_swe_params.w, 0.25);
    let nx = max(u_eco.domain_counts_seed.y, 8u);
    let tx_g = safe_idx % nx;
    let tz_g = safe_idx / nx;
    let world_xz = vec2<f32>(f32(tx_g) * dx_m, f32(tz_g) * dx_m);

    let moist_por = unpack2x16unorm(atom.moisture_porosity_packed);
    let thermal = unpack2x16float(atom.thermal_packed);
    let electro = unpack2x16float(atom.electrochem_packed);
    let dmg_fat = unpack2x16unorm(atom.damage_fatigue_packed);
    let opt_ior = unpack2x16float(atom.optical_ior_packed);
    let temp_ita = unpack2x16float(atom.temp_kelvin_ita_packed);
    let fiber = oct_decode_normal(unpack2x16snorm(atom.fiber_axis_oct));

    let has_host = (prev_st.triad_meta_u32.y & 1u) != 0u;
    let synth_ecef_hi = eco_triad_synthesize_ecef_hi(safe_idx, dx_m);
    let orig_hi = select(vec3<f32>(ECO_WGS84_A_M, 0.0, 0.0), u_eco.geodesy_origin_hi_dt.xyz, dot(u_eco.geodesy_origin_hi_dt.xyz, u_eco.geodesy_origin_hi_dt.xyz) > 1.0);
    let orig_lo = u_eco.geodesy_origin_lo_time.xyz;
    let rebased_enu = eco01_df64_sub_rebase(synth_ecef_hi, vec3<f32>(0.0), orig_hi, orig_lo);

    let base_pos = select(vec3<f32>(world_xz.x, rebased_enu.y * 0.02, world_xz.y), prev_st.pos_elev_scalar.xyz, has_host);
    let terr_octs = eco_triad_terrain_octaves();
    let terr_h = fbm2d(base_pos.xz * 0.045, terr_octs) * 14.0 + 3.5;

    let ep_tag = (atom.epistemic_flags & 0xFFu);
    let litho_pack = pack2x16unorm(vec2<f32>(clamp(moist_por.x, 0.0, 1.0), clamp(dmg_fat.x, 0.0, 1.0)));

    wg_eco_pos[lid.x] = vec4<f32>(base_pos.x, select(terr_h, base_pos.y, has_host), base_pos.z, prev_st.pos_elev_scalar.w);
    wg_eco_vel[lid.x] = select(vec4<f32>(fiber * 0.25, 1.0), prev_st.vel_discharge_grad, has_host);
    wg_eco_fld_a[lid.x] = select(
        vec4<f32>(clamp(moist_por.x, 0.01, 0.99), u_eco.climate_cryo_params.x, 0.15, clamp(moist_por.y, 0.05, 0.95)),
        prev_st.phys_fields_a,
        has_host
    );
    wg_eco_fld_b[lid.x] = select(vec4<f32>(0.0, 0.0, 0.0, 1.0), prev_st.phys_fields_b, has_host);
    wg_eco_meta[lid.x] = vec4<u32>(op_idx, 1u, litho_pack, ep_tag);

    if (lid.x == 0u) {
        let halo_idx = min(safe_idx + 64u, active_count - 1u);
        let halo_st = eco_state_a[halo_idx];
        let halo_has = (halo_st.triad_meta_u32.y & 1u) != 0u;
        let h_xz = vec2<f32>(f32(halo_idx % nx) * dx_m, f32(halo_idx / nx) * dx_m);
        let h_terr = fbm2d(h_xz * 0.045, terr_octs) * 14.0 + 3.5;
        wg_eco_pos[64u] = select(vec4<f32>(h_xz.x, h_terr, h_xz.y, 0.5), halo_st.pos_elev_scalar, halo_has);
        wg_eco_vel[64u] = select(vec4<f32>(0.0, 0.0, 0.0, 1.0), halo_st.vel_discharge_grad, halo_has);
        wg_eco_fld_a[64u] = select(wg_eco_fld_a[0u], halo_st.phys_fields_a, halo_has);
        wg_eco_fld_b[64u] = select(wg_eco_fld_b[0u], halo_st.phys_fields_b, halo_has);
        wg_eco_meta[64u] = vec4<u32>(op_idx, 1u, litho_pack, ep_tag);
    }
    workgroupBarrier();

    // +1-padded 8x8 tile neighbor addresses
    let tx = lid.x & 7u;
    let ty = lid.x >> 3u;
    let l2d = ty * 8u + select(0u, tx - 1u, tx > 0u);
    let r2d = ty * 8u + min(tx + 1u, 7u);
    let d2d = select(0u, ty - 1u, ty > 0u) * 8u + tx;
    let u2d = min(ty + 1u, 7u) * 8u + tx;
    let next_i = select(64u, lid.x + 1u, lid.x < 63u);

    let p_c = wg_eco_pos[lid.x];
    let p_l = wg_eco_pos[l2d];
    let p_r = wg_eco_pos[r2d];
    let p_d = wg_eco_pos[d2d];
    let p_u = wg_eco_pos[u2d];

    let dz_dx = (p_r.y - p_l.y) / (2.0 * dx_m);
    let dz_dz = (p_u.y - p_d.y) / (2.0 * dx_m);
    let slope_mag = sqrt(dz_dx * dz_dx + dz_dz * dz_dz);
    let surf_n = safe_normalize3(vec3<f32>(-dz_dx, 1.0, -dz_dz), vec3<f32>(0.0, 1.0, 0.0));
    let lap_z = p_l.y + p_r.y + p_d.y + p_u.y - 4.0 * p_c.y;

    var out_pos = p_c;
    var out_vel = wg_eco_vel[lid.x];
    var out_fa = wg_eco_fld_a[lid.x];
    var out_fb = wg_eco_fld_b[lid.x];

    let dt_s = clamp(u_eco.geodesy_origin_hi_dt.w, 1.0e-4, 0.25);
    let grav = max(u_eco.hydro_swe_params.x, 1.0);
    let air_temp_c = u_eco.climate_cryo_params.x;
    let precip_mm = max(u_eco.climate_cryo_params.y, 0.0);
    let humid01 = clamp(u_eco.climate_cryo_params.z, 0.02, 1.0);
    let exp_years = max(u_eco.climate_cryo_params.w, 0.0);

    switch (op_idx) {
        case 0u: {
            // ECO-01: DF64 Planetary WGS84 Geodetic -> ECEF -> Local ENU Floating-Origin Rebase
            let pos_lo = vec3<f32>(
                (f32(tx) - 3.5) * 0.0025 + electro.x * 1.0e-4,
                (f32(ty) - 3.5) * 0.0025,
                thermal.x * 1.0e-4
            );
            let enu = eco01_df64_sub_rebase(synth_ecef_hi, pos_lo, orig_hi, orig_lo);
            let r_len = max(length(synth_ecef_hi), 1.0e5);
            let sin_lat = clamp(synth_ecef_hi.z / r_len, -1.0, 1.0);
            let alt_m = r_len - ECO_WGS84_A_M * (1.0 - ECO_WGS84_F * sin_lat * sin_lat);
            let g_wgs = eco_wgs84_somigliana_gravity(sin_lat, alt_m);
            out_pos = vec4<f32>(enu, alt_m);
            out_vel = vec4<f32>(safe_normalize3(synth_ecef_hi, vec3<f32>(0.0, 1.0, 0.0)), g_wgs);
            out_fa = vec4<f32>(sin_lat, alt_m, g_wgs, length(enu));
            out_fb = vec4<f32>(pos_lo, length(pos_lo));
        }
        case 1u: {
            // ECO-02: Spherical Geometry Clipmap Ring Geomorphing & Stratigraphy Bake
            let ring_m = max(u_eco.spectral_cam_params.x, 16.0);
            let cam_xz = vec2<f32>(cos(u_eco.spectral_cam_params.y), sin(u_eco.spectral_cam_params.y)) * (ring_m * 0.15);
            let morph3 = eco02_clipmap_ring_morph_uv(p_c.xz, cam_xz, ring_m);
            let strata_band = sin(p_c.y * 0.65 + fbm2d(p_c.xz * 0.02, 2u) * 3.0);
            out_pos = vec4<f32>(p_c.x, p_c.y, p_c.z, morph3.z);
            out_vel = vec4<f32>(surf_n, slope_mag);
            out_fa = vec4<f32>(morph3.x, morph3.y, morph3.z, strata_band);
            out_fb = vec4<f32>(dz_dx, dz_dz, lap_z, abs(strata_band));
        }
        case 2u: {
            // ECO-03: Karst Cave Gyroid SDFB + Speleothem Calcite Deposition
            let p_cave = vec3<f32>(p_c.x, p_c.y, p_c.z) * 0.18;
            let gyroid = dot(sin(p_cave), cos(p_cave.yzx));
            let cave_sdf = fbm3d(p_cave * 0.6, max(terr_octs - 1u, 1u)) * 2.4 + gyroid * 0.85 - 0.35;
            let r_axis = max(abs(fract(p_c.x * 0.25) - 0.5) * 1.4, 1.0e-4);
            let drip_hz = max(u_eco.pedology_karst_params.w, 0.2);
            let ca_sat = clamp(1.2 + moist_por.x * 2.5, 0.1, 4.0);
            let growth = eco03_karst_speleothem_calcite_growth(drip_hz, ca_sat, r_axis, 0.45);
            out_pos = vec4<f32>(p_c.xyz, cave_sdf);
            out_vel = vec4<f32>(surf_n, growth);
            out_fa = vec4<f32>(ca_sat, drip_hz, growth * 40.0, abs(cave_sdf));
            out_fb = vec4<f32>(r_axis, gyroid, 0.0, growth);
        }
        case 3u: {
            // ECO-04: Vadose Zone Pedology & Richards Van Genuchten-Mualem Conductivity
            let se0 = clamp(moist_por.x, 0.02, 0.995);
            let vg_m = clamp(u_eco.pedology_karst_params.y, 0.15, 0.85);
            let k_sat = max(u_eco.pedology_karst_params.x, 1.0e-6);
            let k_hyd = eco04_richards_hydraulic_conductivity(se0, k_sat, vg_m);
            let vg_n = 1.0 / max(1.0 - vg_m, 0.05);
            let psi_m = -pow(max(pow(se0, -1.0 / vg_m) - 1.0, 1.0e-5), 1.0 / vg_n) / 1.8;
            out_pos = vec4<f32>(p_c.xyz, psi_m);
            out_vel = vec4<f32>(surf_n * k_hyd, k_hyd);
            out_fa = vec4<f32>(se0, k_hyd, moist_por.y, psi_m);
            out_fb = vec4<f32>(vg_m, k_sat, 0.0, se0);
        }
        case 4u: {
            // ECO-05: Fluvial-Alluvial Shields Erosion & Exner Bedload Flux
            let matric_m = -clamp(1.2 - moist_por.x * 1.1, 0.02, 2.5);
            let flow_d = clamp(0.15 + max(4.0 - p_c.y, 0.0) * 0.25, 0.02, 3.5);
            let slope_sin = clamp(slope_mag / sqrt(1.0 + slope_mag * slope_mag), 0.01, 0.85);
            let d50 = max(u_eco.pedology_karst_params.z, 2.0e-4);
            let sh = eco05_vadose_shields_erosion(matric_m, max(flow_d, 0.5), max(slope_sin, 0.25), d50);
            let tau_star = (flow_d * slope_sin) / max(1.65 * d50, 1.0e-5);
            let excess_tau = max(tau_star - 0.047, 0.0);
            let qb_exact = excess_tau * sqrt(excess_tau);
            out_pos = vec4<f32>(p_c.xyz, flow_d);
            out_vel = vec4<f32>(vec2<f32>(-dz_dx, -dz_dz) * qb_exact, 0.0, qb_exact);
            out_fa = vec4<f32>(sh.x, qb_exact + sh.y * 1.0e-6, slope_sin, d50);
            out_fb = vec4<f32>(tau_star, matric_m, 0.0, qb_exact);
        }
        case 5u: {
            // ECO-06: Petrological Mineral Mica Flake Stochastic Voronoi Glint
            let cell = worley2d_f1f2(p_c.xz * 2.4, 0.85);
            let f_rnd = pcg3d(vec3<u32>(u32(abs(p_c.x * 10.0)), u32(abs(p_c.z * 10.0)), u_eco.domain_counts_seed.w));
            let pert = vec3<f32>(
                f32(f_rnd.x & 1023u) * (1.0 / 512.0) - 1.0,
                1.8,
                f32(f_rnd.y & 1023u) * (1.0 / 512.0) - 1.0
            );
            let flake_n = safe_normalize3(surf_n + pert * 0.35, vec3<f32>(0.0, 1.0, 0.0));
            let sun_e = clamp(u_eco.spectral_cam_params.z, 0.08, 1.4);
            let l_dir = safe_normalize3(vec3<f32>(cos(sun_e) * 0.7, sin(sun_e), cos(sun_e) * 0.7), vec3<f32>(0.4, 0.8, 0.4));
            let v_dir = vec3<f32>(0.0, 0.85, 0.52);
            let h_vec = safe_normalize3(l_dir + v_dir, vec3<f32>(0.0, 1.0, 0.0));
            let ortho_g = cross(h_vec, select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(h_vec.x) > 0.9));
            let flake_safe = select(flake_n, safe_normalize3(flake_n + ortho_g * 0.002, flake_n), dot(h_vec, flake_n) > 0.9999);
            let glint = eco06_mica_mineral_flake_glint(h_vec, flake_safe, 0.045);
            out_pos = vec4<f32>(p_c.xyz, glint);
            out_vel = vec4<f32>(flake_n, cell.y - cell.x);
            out_fa = vec4<f32>(glint, cell.x, cell.y, opt_ior.x);
            out_fb = vec4<f32>(h_vec, glint);
        }
        case 6u: {
            // ECO-07: Fatigue Corrosion Patina & Mechanical Micro-Crack Weathering
            let bare_cu = vec4<f32>(0.92, 0.48, 0.32, 0.96);
            let pat4 = eco07_patina_copper_verdigris_refl4(bare_cu, exp_years, humid01);
            let stress_mpa = clamp(slope_mag * 32.0 + atom.shear_modulus_pa * 1.0e-8, 0.5, 250.0);
            let dmg0 = clamp(dmg_fat.x + exp_years * 0.015 * humid01, 0.0, 0.98);
            out_pos = vec4<f32>(p_c.xyz, dmg0);
            out_vel = vec4<f32>(surf_n, stress_mpa);
            out_fa = pat4;
            out_fb = vec4<f32>(dmg0, dmg_fat.y, humid01, exp_years);
        }
        case 7u: {
            // ECO-08: Dynamic Surface Puddle Ponding & Hoarfrost/Rime Mask
            let cavity_d = max(0.25 * (p_l.y + p_r.y + p_d.y + p_u.y) - p_c.y, 0.0);
            let masks = eco08_puddle_snow_accumulation_mask(surf_n.y, cavity_d, precip_mm, air_temp_c);
            out_pos = vec4<f32>(p_c.xyz, masks.x + masks.y);
            out_vel = vec4<f32>(surf_n, cavity_d);
            out_fa = vec4<f32>(masks.x, air_temp_c, masks.y, precip_mm);
            out_fb = vec4<f32>(cavity_d, surf_n.y, 0.0, masks.x);
        }
        case 8u: {
            // ECO-09: Snowpack Grain Metamorphism & Spectral Albedo Aging
            let grain_um0 = clamp(85.0 + max(u_eco.climate_cryo_params.w, 0.0) * 65.0 + moist_por.x * 180.0, 45.0, 1400.0);
            let wl0 = vec4<f32>(425.0, 555.0, 680.0, 1050.0);
            let alb4 = eco09_snowpack_albedo_grain_aging4(wl0, grain_um0);
            out_pos = vec4<f32>(p_c.xyz, grain_um0);
            out_vel = vec4<f32>(surf_n, alb4.w);
            out_fa = vec4<f32>(moist_por.x, grain_um0, clamp(320.0 + moist_por.y * 220.0, 120.0, 650.0), air_temp_c);
            out_fb = alb4;
        }
        case 9u: {
            // ECO-10: Glacier Viscoelastic Flow, Crevasses & Optical Birefringence Retardance
            let ice_thick_m = clamp(18.0 + max(10.0 - p_c.y, 0.0) * 4.5, 1.0, 160.0);
            let basal_shear_pa = 917.0 * grav * ice_thick_m * clamp(slope_mag, 0.01, 0.7);
            let glen_a = 2.4e-24 * exp(-0.08 * max(-air_temp_c, 0.0));
            let glen_vel = glen_a * (basal_shear_pa * basal_shear_pa * basal_shear_pa) * ice_thick_m * 1.0e5;
            let wl0 = vec4<f32>(650.0, 555.0, 485.0, 425.0);
            let ret4 = eco10_glacier_birefringence_retardance(wl0, ice_thick_m * 12.0);
            out_pos = vec4<f32>(p_c.xyz, ice_thick_m);
            out_vel = vec4<f32>(vec2<f32>(-dz_dx, -dz_dz) * glen_vel, 0.0, glen_vel);
            out_fa = vec4<f32>(clamp(basal_shear_pa * 1.0e-5, 0.0, 5.0), air_temp_c, ice_thick_m, basal_shear_pa);
            out_fb = ret4;
        }
        case 10u: {
            // ECO-11: Geomorphon Topographic Wetness Index (TWI) & UTCI Microclimate Lens
            let upslope_m2 = dx_m * (1.0 + max(-lap_z, 0.0) * 2.5);
            let slope_rad = atan(max(slope_mag, 0.002));
            let twi = eco11_topographic_wetness_index(upslope_m2, slope_rad);
            out_pos = vec4<f32>(p_c.xyz, twi);
            out_vel = vec4<f32>(surf_n, slope_rad);
            out_fa = vec4<f32>(upslope_m2, air_temp_c, twi, slope_rad);
            out_fb = vec4<f32>(dz_dx, dz_dz, lap_z, twi);
        }
        case 11u: {
            // ECO-12: 2D Well-Balanced Rusanov Saint-Venant SWE Inland Hydrology
            let z_bed = p_c.y;
            let sea_z = u_eco.hydro_swe_params.z + 6.5;
            let h_init = max(sea_z - z_bed, 0.0);
            let manning_n = max(u_eco.hydro_swe_params.y, 0.012);
            let v_eq = eco12_manning_river_velocity_ms(max(h_init, 1.0e-4), max(slope_mag, 1.0e-4), manning_n)
                     * select(0.0, 1.0, h_init > 1.0e-4);
            let q_dir = safe_normalize3(vec3<f32>(-dz_dx, 0.0, -dz_dz), vec3<f32>(1.0, 0.0, 0.0));
            out_pos = vec4<f32>(p_c.x, z_bed, p_c.z, h_init);
            out_vel = vec4<f32>(h_init * v_eq * q_dir.x, v_eq, h_init * v_eq * q_dir.z, manning_n);
            out_fa = vec4<f32>(moist_por.x, air_temp_c, h_init, v_eq);
            out_fb = vec4<f32>(z_bed, sea_z, 0.0, h_init);
        }
        case 12u: {
            // ECO-13: MPM/SPH Splash & Weber-Number Whitewater Foam Spawning
            let speed_ms = clamp(max(length(wg_eco_vel[lid.x].xz), slope_mag * 2.8 + 1.2), 0.1, 18.0);
            let curv_inv = max(-lap_z / max(dx_m * dx_m, 0.01), 0.0);
            let foam0 = eco13_whitewater_weber_foam_spawn(speed_ms, curv_inv, moist_por.y * 0.4, dt_s);
            out_pos = vec4<f32>(p_c.xyz, foam0);
            out_vel = vec4<f32>(safe_normalize3(vec3<f32>(-dz_dx, 0.4, -dz_dz), vec3<f32>(0.0, 1.0, 0.0)) * speed_ms, speed_ms);
            out_fa = vec4<f32>(foam0, air_temp_c, curv_inv, speed_ms);
            out_fb = vec4<f32>(dz_dx, lap_z, dz_dz, foam0);
        }
        case 13u: {
            // ECO-14: JONSWAP Deep-Water Swell & Chop Initialization
            let wind_ms = max(u_eco.ocean_jonswap_params.x, 1.5);
            let wp = clamp(0.877 * grav / wind_ms, 0.35, 3.5);
            let om_sample = wp * (0.75 + 0.12 * f32(tx));
            let s_j = eco_geo_jonswap_spectrum(om_sample, wp, 0.012, 120.0);
            let s_ref = eco14_jonswap_omni_spectrum(max(om_sample, wp + 1.0e-3), wp, 0.012);
            out_pos = vec4<f32>(f32(tx) * (max(u_eco.ocean_jonswap_params.w, 16.0) * 0.125), 0.0, f32(ty) * (max(u_eco.ocean_jonswap_params.w, 16.0) * 0.125), s_j);
            out_vel = vec4<f32>(0.0, 0.0, 0.0, 1.0);
            out_fa = vec4<f32>(0.0, u_eco.water_optics_params.x, wp, s_ref);
            out_fb = vec4<f32>(om_sample, s_j, 0.0, 1.0);
        }
        case 14u: {
            // ECO-15: Nearshore Shoaling & Boussinesq Breaking Surf Init
            let depth_m = clamp(0.35 + f32(tx) * 1.45 + max(u_eco.hydro_swe_params.z - p_c.y, 0.0), 0.25, 45.0);
            let h0_m = clamp(u_eco.ocean_jonswap_params.x * 0.14, 0.2, 4.5);
            let period_s = clamp(0.65 * u_eco.ocean_jonswap_params.x + 3.0, 3.0, 16.0);
            let brk = eco15_nearshore_shoaling_breaker_height(h0_m, depth_m, period_s);
            out_pos = vec4<f32>(p_c.x, -depth_m, p_c.z, depth_m);
            out_vel = vec4<f32>(sqrt(grav * depth_m), brk.x, 0.0, brk.y);
            out_fa = vec4<f32>(brk.y * 0.65, u_eco.water_optics_params.x, depth_m, brk.x);
            out_fb = vec4<f32>(h0_m, period_s, brk.x, brk.y);
        }
        case 15u, default: {
            // ECO-16: Polarized Seawater Surface Brewster Fresnel & Underwater Radiative Transfer Init
            let wl0 = vec4<f32>(650.0, 555.0, 485.0, 425.0);
            let wt_c = u_eco.water_optics_params.x;
            let sal_psu = clamp(u_eco.water_optics_params.y, 0.0, 42.0);
            let cos_vi = clamp(dot(surf_n, vec3<f32>(0.0, 0.7071, 0.7071)), 0.05, 1.0);
            let brew4 = eco16_water_polarized_brewster_fresnel4(wl0, cos_vi, wt_c, sal_psu);
            let water_depth = clamp(2.5 + f32(ty) * 1.8, 0.3, 40.0);
            out_pos = vec4<f32>(p_c.x, 0.0, p_c.z, water_depth);
            out_vel = vec4<f32>(surf_n, 1.0);
            out_fa = vec4<f32>(0.05, wt_c, sal_psu, dot(brew4, vec4<f32>(0.25)));
            out_fb = brew4;
        }
    }

    if (is_valid) {
        var st: EcoGeosphereStateAtom;
        st.pos_elev_scalar = out_pos;
        st.vel_discharge_grad = out_vel;
        st.phys_fields_a = out_fa;
        st.phys_fields_b = out_fb;
        st.triad_meta_u32 = vec4<u32>(op_idx, 1u, litho_pack, ep_tag);
        eco_state_a[safe_idx] = st;
    }
}

// ============================================================================
// STAGE 1: Cooperative +1-Padded Geosphere Solver, 2D Rusanov SWE &
//          4-Cascade Shared-Memory Cooley-Tukey / Stockham JONSWAP Ocean IFFT
// Scaled across ANVIL_HW_PROFILE H5..H0 with uniform workgroupBarrier()
// ============================================================================
@compute @workgroup_size(64, 1, 1)
fn cs_eco_geosphere_stage1_solve(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>
) {
    let state_a_len = arrayLength(&eco_state_a);
    let state_b_len = arrayLength(&eco_state_b);
    let m64_len = arrayLength(&eco_m64_in);
    if (state_a_len == 0u || state_b_len == 0u || m64_len == 0u) {
        return;
    }

    let req_count = select(
        min(state_a_len, state_b_len),
        min(u_eco.domain_counts_seed.x, min(state_a_len, state_b_len)),
        u_eco.domain_counts_seed.x > 0u
    );
    let active_count = max(req_count, 1u);
    let is_valid = gid.x < req_count;
    let safe_idx = min(gid.x, active_count - 1u);

    let init_st = eco_state_a[min(safe_idx, state_a_len - 1u)];
    let atom = eco_m64_in[min(safe_idx, m64_len - 1u)];
    let op_idx = select(
        eco_triad_resolve_local_op(atom.epistemic_flags),
        init_st.triad_meta_u32.x & 15u,
        (init_st.triad_meta_u32.y & 1u) != 0u
    );

    wg_eco_pos[lid.x] = init_st.pos_elev_scalar;
    wg_eco_vel[lid.x] = init_st.vel_discharge_grad;
    wg_eco_fld_a[lid.x] = init_st.phys_fields_a;
    wg_eco_fld_b[lid.x] = init_st.phys_fields_b;
    wg_eco_meta[lid.x] = init_st.triad_meta_u32;
    wg_eco_ocean_acc[lid.x] = vec4<f32>(0.0);
    wg_eco_ocean_slope[lid.x] = vec4<f32>(0.0);
    if (lid.x == 0u) {
        let halo_idx = min(safe_idx + 64u, active_count - 1u);
        let halo_st = eco_state_a[min(halo_idx, state_a_len - 1u)];
        wg_eco_pos[64u] = halo_st.pos_elev_scalar;
        wg_eco_vel[64u] = halo_st.vel_discharge_grad;
        wg_eco_fld_a[64u] = halo_st.phys_fields_a;
        wg_eco_fld_b[64u] = halo_st.phys_fields_b;
        wg_eco_meta[64u] = halo_st.triad_meta_u32;
        wg_eco_ocean_acc[64u] = vec4<f32>(0.0);
        wg_eco_ocean_slope[64u] = vec4<f32>(0.0);
        wg_eco_fft_a[64u] = vec4<f32>(0.0);
        wg_eco_fft_b[64u] = vec4<f32>(0.0);
        wg_eco_fft_pong_a[64u] = vec4<f32>(0.0);
        wg_eco_fft_pong_b[64u] = vec4<f32>(0.0);
    }
    workgroupBarrier();

    let tx = lid.x & 7u;
    let ty = lid.x >> 3u;
    let l2d = ty * 8u + select(0u, tx - 1u, tx > 0u);
    let r2d = ty * 8u + min(tx + 1u, 7u);
    let d2d = select(0u, ty - 1u, ty > 0u) * 8u + tx;
    let u2d = min(ty + 1u, 7u) * 8u + tx;

    // Periodic indices for 8x8 2D FFT spatial Jacobian evaluation
    let p_tx_l = (tx + 7u) & 7u;
    let p_tx_r = (tx + 1u) & 7u;
    let p_ty_d = (ty + 7u) & 7u;
    let p_ty_u = (ty + 1u) & 7u;

    let grav = max(u_eco.hydro_swe_params.x, 1.0);
    let dx_m = max(u_eco.hydro_swe_params.w, 0.25);
    let dt_total = clamp(u_eco.geodesy_origin_hi_dt.w, 1.0e-4, 0.25);
    let time_s = u_eco.geodesy_origin_lo_time.w;
    let wind_ms = max(u_eco.ocean_jonswap_params.x, 1.5);
    let wind_dir = u_eco.ocean_jonswap_params.y;
    let fetch_m = max(u_eco.ocean_jonswap_params.z, 2.0) * 1000.0;
    let base_patch_l = max(u_eco.ocean_jonswap_params.w, 16.0);

    // ------------------------------------------------------------------------
    // Uniform Shared-Memory 4-Cascade Radix-2 Stockham JONSWAP Ocean IFFT Pass
    // H5/H4 = 4 cascades, H3 = 3 cascades, H1/H2 = 2 cascades, H0 = 1 cascade + Gerstner
    // ------------------------------------------------------------------------
    let uniform_op = eco_triad_resolve_uniform_op();
    let run_ocean_fft = (uniform_op >= 13u) || ((u_eco.dispatch_meta.w & 6u) != 0u);
    if (run_ocean_fft) {
        let cascades = eco_triad_ocean_cascades();
        let chop_factor = clamp(0.65 + (wind_ms - 4.0) * 0.04, 0.35, 1.35);

        for (var casc: u32 = 0u; casc < cascades; casc = casc + 1u) {
            var patch_scale = 1.0;
            if (casc == 1u) {
                patch_scale = 0.28;
            } else if (casc == 2u) {
                patch_scale = 0.075;
            } else if (casc >= 3u) {
                patch_scale = 0.018;
            }
            let patch_l = max(base_patch_l * patch_scale, 1.2);
            let ctx = (8u - tx) & 7u;
            let cty = (8u - ty) & 7u;

            let h0_pos = eco_jonswap_h0_complex(tx, ty, casc, patch_l, wind_ms, wind_dir, fetch_m, grav, 120.0, u_eco.domain_counts_seed.w);
            let h0_neg = eco_jonswap_h0_complex(ctx, cty, casc, patch_l, wind_ms, wind_dir, fetch_m, grav, 120.0, u_eco.domain_counts_seed.w);
            let omega = h0_pos.z;
            let k_len = h0_pos.w;
            let wt = omega * time_s;
            let e_pos = vec2<f32>(cos(wt), sin(wt));
            let e_neg = vec2<f32>(e_pos.x, -e_pos.y);
            let h_tilde = eco_cmul(h0_pos.xy, e_pos) + eco_cmul(vec2<f32>(h0_neg.x, -h0_neg.y), e_neg);

            let nx = select(i32(tx), i32(tx) - 8, tx >= 4u);
            let nz = select(i32(ty), i32(ty) - 8, ty >= 4u);
            let dk = ETALON_TAU / patch_l;
            let kx = dk * f32(nx);
            let kz = dk * f32(nz);
            let inv_k = select(0.0, 1.0 / max(k_len, 1.0e-5), k_len > 1.0e-5);
            let dx_tilde = eco_cmul(vec2<f32>(0.0, -kx * inv_k), h_tilde);
            let dz_tilde = eco_cmul(vec2<f32>(0.0, -kz * inv_k), h_tilde);
            // Pack Hermitian slope spectra (sx + i*sz) via C-linearity: Re(IFFT) = d(eta)/dx, Im(IFFT) = d(eta)/dz
            let sx_tilde = eco_cmul(vec2<f32>(0.0, kx), h_tilde);
            let sz_tilde = eco_cmul(vec2<f32>(0.0, kz), h_tilde);
            let sxz_tilde = vec2<f32>(sx_tilde.x - sz_tilde.y, sx_tilde.y + sz_tilde.x);

            wg_eco_fft_a[lid.x] = vec4<f32>(h_tilde.x, h_tilde.y, dx_tilde.x, dx_tilde.y);
            wg_eco_fft_b[lid.x] = vec4<f32>(dz_tilde.x, dz_tilde.y, sxz_tilde.x, sxz_tilde.y);
            workgroupBarrier();

            // Row 8-point Stockham radix-2 IFFT (stages s=0,1,2 -> output ends in wg_eco_fft_pong_a/b)
            let row_base = ty * 8u;
            // Row stage s=0 (stride=1)
            {
                let p0 = 0u;
                let r0 = tx;
                let q0 = r0 >> 1u;
                let is_low0 = (r0 & 1u) != 0u;
                let ie0 = row_base + q0;
                let io0 = ie0 + 4u;
                let va = wg_eco_fft_a[ie0];
                let vb = wg_eco_fft_a[io0];
                let vc = wg_eco_fft_b[ie0];
                let vd = wg_eco_fft_b[io0];
                let b0 = eco_stockham_8pt_butterfly(tx, 1u, va.xy, vb.xy, va.zw, vb.zw, vc.xy, vd.xy, vc.zw, vd.zw, p0, is_low0);
                wg_eco_fft_pong_a[lid.x] = b0[0];
                wg_eco_fft_pong_b[lid.x] = b0[1];
                workgroupBarrier();
            }
            // Row stage s=1 (stride=2)
            {
                let p1 = tx & 1u;
                let r1 = tx >> 1u;
                let q1 = r1 >> 1u;
                let is_low1 = (r1 & 1u) != 0u;
                let ie1 = row_base + q1 * 2u + p1;
                let io1 = ie1 + 4u;
                let va = wg_eco_fft_pong_a[ie1];
                let vb = wg_eco_fft_pong_a[io1];
                let vc = wg_eco_fft_pong_b[ie1];
                let vd = wg_eco_fft_pong_b[io1];
                let b1 = eco_stockham_8pt_butterfly(tx, 2u, va.xy, vb.xy, va.zw, vb.zw, vc.xy, vd.xy, vc.zw, vd.zw, p1, is_low1);
                wg_eco_fft_a[lid.x] = b1[0];
                wg_eco_fft_b[lid.x] = b1[1];
                workgroupBarrier();
            }
            // Row stage s=2 (stride=4)
            {
                let p2 = tx & 3u;
                let r2 = tx >> 2u;
                let q2 = r2 >> 1u;
                let is_low2 = (r2 & 1u) != 0u;
                let ie2 = row_base + q2 * 4u + p2;
                let io2 = ie2 + 4u;
                let va = wg_eco_fft_a[ie2];
                let vb = wg_eco_fft_a[io2];
                let vc = wg_eco_fft_b[ie2];
                let vd = wg_eco_fft_b[io2];
                let b2 = eco_stockham_8pt_butterfly(tx, 4u, va.xy, vb.xy, va.zw, vb.zw, vc.xy, vd.xy, vc.zw, vd.zw, p2, is_low2);
                wg_eco_fft_pong_a[lid.x] = b2[0];
                wg_eco_fft_pong_b[lid.x] = b2[1];
                workgroupBarrier();
            }

            // Column 8-point Stockham radix-2 IFFT (stages s=0,1,2 -> output ends in wg_eco_fft_a/b)
            // Col stage s=0 (stride=1)
            {
                let p0 = 0u;
                let r0 = ty;
                let q0 = r0 >> 1u;
                let is_low0 = (r0 & 1u) != 0u;
                let ie0 = q0 * 8u + tx;
                let io0 = (q0 + 4u) * 8u + tx;
                let va = wg_eco_fft_pong_a[ie0];
                let vb = wg_eco_fft_pong_a[io0];
                let vc = wg_eco_fft_pong_b[ie0];
                let vd = wg_eco_fft_pong_b[io0];
                let c0 = eco_stockham_8pt_butterfly(ty, 1u, va.xy, vb.xy, va.zw, vb.zw, vc.xy, vd.xy, vc.zw, vd.zw, p0, is_low0);
                wg_eco_fft_a[lid.x] = c0[0];
                wg_eco_fft_b[lid.x] = c0[1];
                workgroupBarrier();
            }
            // Col stage s=1 (stride=2)
            {
                let p1 = ty & 1u;
                let r1 = ty >> 1u;
                let q1 = r1 >> 1u;
                let is_low1 = (r1 & 1u) != 0u;
                let ie1 = (q1 * 2u + p1) * 8u + tx;
                let io1 = ie1 + 32u;
                let va = wg_eco_fft_a[ie1];
                let vb = wg_eco_fft_a[io1];
                let vc = wg_eco_fft_b[ie1];
                let vd = wg_eco_fft_b[io1];
                let c1 = eco_stockham_8pt_butterfly(ty, 2u, va.xy, vb.xy, va.zw, vb.zw, vc.xy, vd.xy, vc.zw, vd.zw, p1, is_low1);
                wg_eco_fft_pong_a[lid.x] = c1[0];
                wg_eco_fft_pong_b[lid.x] = c1[1];
                workgroupBarrier();
            }
            // Col stage s=2 (stride=4)
            {
                let p2 = ty & 3u;
                let r2 = ty >> 2u;
                let q2 = r2 >> 1u;
                let is_low2 = (r2 & 1u) != 0u;
                let ie2 = (q2 * 4u + p2) * 8u + tx;
                let io2 = ie2 + 32u;
                let va = wg_eco_fft_pong_a[ie2];
                let vb = wg_eco_fft_pong_a[io2];
                let vc = wg_eco_fft_pong_b[ie2];
                let vd = wg_eco_fft_pong_b[io2];
                let c2 = eco_stockham_8pt_butterfly(ty, 4u, va.xy, vb.xy, va.zw, vb.zw, vc.xy, vd.xy, vc.zw, vd.zw, p2, is_low2);
                wg_eco_fft_a[lid.x] = c2[0];
                wg_eco_fft_b[lid.x] = c2[1];
                workgroupBarrier();
            }

            // Spatial cascade surface readout + choppy Jacobian folding metric
            let cell_h = patch_l * 0.125;
            let sp_a = wg_eco_fft_a[lid.x];
            let sp_b = wg_eco_fft_b[lid.x];
            let ddx_dx = (wg_eco_fft_a[ty * 8u + p_tx_r].z - wg_eco_fft_a[ty * 8u + p_tx_l].z) / (2.0 * cell_h);
            let ddz_dx = (wg_eco_fft_b[ty * 8u + p_tx_r].x - wg_eco_fft_b[ty * 8u + p_tx_l].x) / (2.0 * cell_h);
            let ddx_dz = (wg_eco_fft_a[p_ty_u * 8u + tx].z - wg_eco_fft_a[p_ty_d * 8u + tx].z) / (2.0 * cell_h);
            let ddz_dz = (wg_eco_fft_b[p_ty_u * 8u + tx].x - wg_eco_fft_b[p_ty_d * 8u + tx].x) / (2.0 * cell_h);
            let j_c = (1.0 + chop_factor * ddx_dx) * (1.0 + chop_factor * ddz_dz) - (chop_factor * ddx_dz) * (chop_factor * ddz_dx);
            let fold_c = clamp(0.85 - j_c, 0.0, 1.5);

            wg_eco_ocean_acc[lid.x] = wg_eco_ocean_acc[lid.x] + vec4<f32>(
                chop_factor * sp_a.z,
                sp_a.x,
                chop_factor * sp_b.x,
                fold_c
            );
            wg_eco_ocean_slope[lid.x] = wg_eco_ocean_slope[lid.x] + vec4<f32>(
                sp_b.z,
                sp_b.w,
                j_c - 1.0,
                sp_a.x * sp_a.x
            );
            workgroupBarrier();
        }

        // H0 (or explicit Gerstner assist flag) blends directional Gerstner waves with 1-cascade swell
        if (ANVIL_HW_PROFILE == 0u || (u_eco.dispatch_meta.w & 8u) != 0u) {
            let g_pos = vec2<f32>(f32(tx) * (base_patch_l * 0.125), f32(ty) * (base_patch_l * 0.125));
            let gerst = eco_gerstner_4wave(g_pos, time_s, wind_dir, wind_ms, grav);
            let g_weight = select(0.25, 0.72, ANVIL_HW_PROFILE == 0u);
            wg_eco_ocean_acc[lid.x] = mix(wg_eco_ocean_acc[lid.x], gerst[0], g_weight);
            wg_eco_ocean_slope[lid.x] = mix(wg_eco_ocean_slope[lid.x], gerst[1], g_weight);
        }
        workgroupBarrier();
    }

    // ------------------------------------------------------------------------
    // Uniform Cooperative Iterative Geosphere / Hydro / Cryo / SWE Solver Loop
    // ------------------------------------------------------------------------
    let n_iters = eco_triad_tier_iterations(u_eco.dispatch_meta.y);
    let dt_sub = dt_total / f32(max(n_iters, 1u));
    let manning_n = max(u_eco.hydro_swe_params.y, 0.012);
    let vg_m = clamp(u_eco.pedology_karst_params.y, 0.15, 0.85);
    let k_sat = max(u_eco.pedology_karst_params.x, 1.0e-6);

    for (var iter_idx: u32 = 0u; iter_idx < n_iters; iter_idx = iter_idx + 1u) {
        let p_c = wg_eco_pos[lid.x];
        let v_c = wg_eco_vel[lid.x];
        let fa_c = wg_eco_fld_a[lid.x];
        let fb_c = wg_eco_fld_b[lid.x];

        let p_l = wg_eco_pos[l2d];
        let p_r = wg_eco_pos[r2d];
        let p_d = wg_eco_pos[d2d];
        let p_u = wg_eco_pos[u2d];
        let v_l = wg_eco_vel[l2d];
        let v_r = wg_eco_vel[r2d];
        let v_d = wg_eco_vel[d2d];
        let v_u = wg_eco_vel[u2d];
        let fa_l = wg_eco_fld_a[l2d];
        let fa_r = wg_eco_fld_a[r2d];
        let fa_d = wg_eco_fld_a[d2d];
        let fa_u = wg_eco_fld_a[u2d];

        let oc_acc = wg_eco_ocean_acc[lid.x];
        let oc_slp = wg_eco_ocean_slope[lid.x];

        var next_pos = p_c;
        var next_vel = v_c;
        var next_fa = fa_c;
        var next_fb = fb_c;

        switch (op_idx) {
            case 0u: {
                // ECO-01: DF64 TwoSum Floating-Origin Rebase & Somigliana Geodetic Polish
                let tile_avg_hi = 0.25 * (p_l.xyz + p_r.xyz + p_d.xyz + p_u.xyz);
                let orig_hi = select(vec3<f32>(ECO_WGS84_A_M, 0.0, 0.0), u_eco.geodesy_origin_hi_dt.xyz, dot(u_eco.geodesy_origin_hi_dt.xyz, u_eco.geodesy_origin_hi_dt.xyz) > 1.0);
                let ts_ecef = eco_two_sum3(orig_hi, p_c.xyz);
                let delta_enu = eco01_df64_sub_rebase(ts_ecef[0], ts_ecef[1] + fb_c.xyz, orig_hi, u_eco.geodesy_origin_lo_time.xyz);
                let g_local = eco_wgs84_somigliana_gravity(fa_c.x, p_c.w);
                let enu_refined = mix(p_c.xyz, 0.5 * (delta_enu + tile_avg_hi), 0.15);
                next_pos = vec4<f32>(enu_refined, p_c.w);
                next_vel = vec4<f32>(v_c.xyz, g_local);
                next_fa = vec4<f32>(fa_c.x, p_c.w, g_local, length(enu_refined - p_c.xyz));
            }
            case 1u: {
                // ECO-02: Spherical Clipmap Thermal Talus Relaxation & Slope Normal Update
                let dh_l = p_l.y - p_c.y;
                let dh_r = p_r.y - p_c.y;
                let dh_d = p_d.y - p_c.y;
                let dh_u = p_u.y - p_c.y;
                let talus = 0.72 * dx_m;
                let f_l = select(0.0, dh_l - sign(dh_l) * talus, abs(dh_l) > talus);
                let f_r = select(0.0, dh_r - sign(dh_r) * talus, abs(dh_r) > talus);
                let f_d = select(0.0, dh_d - sign(dh_d) * talus, abs(dh_d) > talus);
                let f_u = select(0.0, dh_u - sign(dh_u) * talus, abs(dh_u) > talus);
                let y_new = p_c.y + 0.18 * (f_l + f_r + f_d + f_u);
                let gx = (p_r.y - p_l.y) / (2.0 * dx_m);
                let gz = (p_u.y - p_d.y) / (2.0 * dx_m);
                next_pos = vec4<f32>(p_c.x, y_new, p_c.z, p_c.w);
                next_vel = vec4<f32>(safe_normalize3(vec3<f32>(-gx, 1.0, -gz), vec3<f32>(0.0, 1.0, 0.0)), sqrt(gx * gx + gz * gz));
                next_fb = vec4<f32>(gx, gz, p_l.y + p_r.y + p_d.y + p_u.y - 4.0 * y_new, abs(y_new - p_c.y));
            }
            case 2u: {
                // ECO-03: Karst Cave SDFB Eikonal Reinitialization & CaCO3 Speleothem Growth
                let grad_sdf = 0.5 * vec2<f32>(p_r.w - p_l.w, p_u.w - p_d.w) / dx_m;
                let g_norm = length(grad_sdf);
                let eik_corr = 0.14 * (1.0 - g_norm) * sign(p_c.w);
                let phi_smooth = 0.25 * (p_l.w + p_r.w + p_d.w + p_u.w);
                let phi_new = mix(p_c.w, phi_smooth + eik_corr, 0.25);
                let sat_avg = 0.25 * (fa_l.x + fa_r.x + fa_d.x + fa_u.x);
                let sat_new = mix(fa_c.x, sat_avg, 0.22);
                let growth_step = eco03_karst_speleothem_calcite_growth(fa_c.y, sat_new, max(fb_c.x, 1.0e-4), 0.45);
                next_pos = vec4<f32>(p_c.xyz, phi_new);
                next_vel = vec4<f32>(v_c.xyz, v_c.w + growth_step * dt_sub);
                next_fa = vec4<f32>(sat_new, fa_c.y, fa_c.z + growth_step * dt_sub * 10.0, abs(phi_new));
            }
            case 3u: {
                // ECO-04: Coupled 2D Unsaturated Richards Moisture Diffusion (Van Genuchten-Mualem)
                let se_c = clamp(fa_c.x, 0.01, 0.995);
                let k_c = eco04_richards_hydraulic_conductivity(se_c, k_sat, vg_m);
                let k_l = 0.5 * (k_c + eco04_richards_hydraulic_conductivity(clamp(fa_l.x, 0.01, 0.995), k_sat, vg_m));
                let k_r = 0.5 * (k_c + eco04_richards_hydraulic_conductivity(clamp(fa_r.x, 0.01, 0.995), k_sat, vg_m));
                let k_d = 0.5 * (k_c + eco04_richards_hydraulic_conductivity(clamp(fa_d.x, 0.01, 0.995), k_sat, vg_m));
                let k_u = 0.5 * (k_c + eco04_richards_hydraulic_conductivity(clamp(fa_u.x, 0.01, 0.995), k_sat, vg_m));
                let div_flux = (k_r * (p_r.w - p_c.w) - k_l * (p_c.w - p_l.w)
                              + k_u * (p_u.w - p_c.w) - k_d * (p_c.w - p_d.w)) / max(dx_m * dx_m, 0.01);
                let se_new = clamp(se_c + dt_sub * 25.0 * div_flux + 0.05 * (0.25 * (fa_l.x + fa_r.x + fa_d.x + fa_u.x) - se_c), 0.01, 0.995);
                let vg_n = 1.0 / max(1.0 - vg_m, 0.05);
                let psi_new = -pow(max(pow(se_new, -1.0 / vg_m) - 1.0, 1.0e-5), 1.0 / vg_n) / 1.8;
                next_pos = vec4<f32>(p_c.xyz, psi_new);
                next_vel = vec4<f32>(v_c.xyz, k_c);
                next_fa = vec4<f32>(se_new, k_c, fa_c.z, psi_new);
            }
            case 4u: {
                // ECO-05: Conservative Exner Bedload Continuity & Vadose Bank Stabilization
                let qb_div = 0.5 * ((v_r.x - v_l.x) + (v_u.y - v_d.y)) / dx_m;
                let exner_dz = -dt_sub * 0.35 * qb_div / max(1.0 - 0.38, 0.25);
                let z_new = p_c.y + clamp(exner_dz, -0.04, 0.04);
                let gx = (p_r.y - p_l.y) / (2.0 * dx_m);
                let gz = (p_u.y - p_d.y) / (2.0 * dx_m);
                let slope_sin = clamp(sqrt(gx * gx + gz * gz) / sqrt(1.0 + gx * gx + gz * gz), 0.01, 0.85);
                let sh = eco05_vadose_shields_erosion(fb_c.y, max(p_c.w, 0.5), max(slope_sin, 0.25), max(fa_c.w, 2.0e-4));
                let tau_s = (p_c.w * slope_sin) / max(1.65 * max(fa_c.w, 2.0e-4), 1.0e-5);
                let exc = max(tau_s - 0.047, 0.0);
                let qb_next = exc * sqrt(exc);
                next_pos = vec4<f32>(p_c.x, z_new, p_c.z, p_c.w);
                next_vel = vec4<f32>(-gx * qb_next, -gz * qb_next, v_c.z, qb_next);
                next_fa = vec4<f32>(sh.x, qb_next, slope_sin, fa_c.w);
            }
            case 5u: {
                // ECO-06: Petrological Mineral Flake Metamorphic Foliation Smoothing & Cone Filter
                let nbr_n = safe_normalize3(v_c.xyz + 0.25 * (v_l.xyz + v_r.xyz + v_d.xyz + v_u.xyz), v_c.xyz);
                let cone_r = select(0.065, 0.032, ANVIL_HW_PROFILE >= 3u);
                let ortho_f = cross(fb_c.xyz, select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(fb_c.x) > 0.9));
                let nbr_safe = select(nbr_n, safe_normalize3(nbr_n + ortho_f * 0.002, nbr_n), dot(fb_c.xyz, nbr_n) > 0.9999);
                let glint = eco06_mica_mineral_flake_glint(fb_c.xyz, nbr_safe, cone_r);
                next_pos = vec4<f32>(p_c.xyz, glint);
                next_vel = vec4<f32>(nbr_n, v_c.w);
                next_fa = vec4<f32>(glint, fa_c.y, fa_c.z, fa_c.w);
            }
            case 6u: {
                // ECO-07: Coupled Electrolyte Diffusion & Verdigris Patina + Micro-Crack Growth
                let h_nbr = 0.25 * (fa_l.z + fa_r.z + fa_d.z + fa_u.z);
                let h_eff = clamp(mix(fb_c.z, h_nbr, 0.18), 0.05, 1.0);
                let exp_yr = fb_c.w + dt_sub * 0.25;
                let pat4 = eco07_patina_copper_verdigris_refl4(vec4<f32>(0.92, 0.48, 0.32, 0.96), exp_yr, h_eff);
                let dmg_new = clamp(fb_c.x + dt_sub * 0.012 * h_eff * (1.0 - fb_c.x), 0.0, 0.99);
                next_pos = vec4<f32>(p_c.xyz, dmg_new);
                next_fa = pat4;
                next_fb = vec4<f32>(dmg_new, fb_c.y, h_eff, exp_yr);
            }
            case 7u: {
                // ECO-08: Free-Surface Puddle Leveling & Wind-Drift Rime Accretion
                let w_surf_c = p_c.y + fa_c.x;
                let w_surf_avg = 0.25 * ((p_l.y + fa_l.x) + (p_r.y + fa_r.x) + (p_d.y + fa_d.x) + (p_u.y + fa_u.x));
                let puddle_new = clamp(fa_c.x + 0.35 * (w_surf_avg - w_surf_c), 0.0, 1.0);
                let rime_avg = 0.25 * (fa_l.z + fa_r.z + fa_d.z + fa_u.z);
                let rime_new = clamp(mix(fa_c.z, rime_avg, 0.15), 0.0, 1.0);
                let cav_new = max(0.25 * (p_l.y + p_r.y + p_d.y + p_u.y) - p_c.y, 0.0);
                let mask_upd = eco08_puddle_snow_accumulation_mask(v_c.y, cav_new, fa_c.w, fa_c.y);
                next_pos = vec4<f32>(p_c.xyz, puddle_new + rime_new);
                next_fa = vec4<f32>(mix(puddle_new, mask_upd.x, 0.1), fa_c.y, mix(rime_new, mask_upd.y, 0.1), fa_c.w);
            }
            case 8u: {
                // ECO-09: Snowpack Thermodynamic Grain Ripening & Broadband NIR Albedo Decay
                let t_nbr = 0.25 * (fa_l.w + fa_r.w + fa_d.w + fa_u.w);
                let grad_t = abs(fa_r.w - fa_l.w) / (2.0 * dx_m) + 0.15;
                let g_um = fa_c.y;
                let d_grain = (grad_t * 140.0 + fa_c.x * fa_c.x * 280.0) / max(g_um * 0.01, 0.5);
                let g_new = clamp(g_um + dt_sub * d_grain * 15.0, 45.0, 1600.0);
                let wl0 = vec4<f32>(425.0, 555.0, 680.0, 1050.0);
                let alb4 = eco09_snowpack_albedo_grain_aging4(wl0, g_new);
                next_pos = vec4<f32>(p_c.xyz, g_new);
                next_fa = vec4<f32>(fa_c.x, g_new, clamp(fa_c.z + dt_sub * 2.5, 120.0, 650.0), mix(fa_c.w, t_nbr, 0.25));
                next_fb = alb4;
            }
            case 9u: {
                // ECO-10: Glacier Shallow-Ice Glen Creep Flux Diffusion & Permafrost Thermal Conduction
                let h_c = fa_c.z;
                let h_avg = 0.25 * (fa_l.z + fa_r.z + fa_d.z + fa_u.z);
                let diff_k = clamp(v_c.z * 0.25, 0.01, 0.45);
                let h_new = max(h_c + diff_k * (h_avg - h_c), 0.5);
                let temp_nbr = 0.25 * (fa_l.y + fa_r.y + fa_d.y + fa_u.y);
                let is_mush = abs(fa_c.y) < 0.75;
                let c_eff = select(1.0, 4.5, is_mush);
                let temp_new = fa_c.y + (0.22 / c_eff) * (temp_nbr - fa_c.y);
                let ret4 = eco10_glacier_birefringence_retardance(vec4<f32>(650.0, 555.0, 485.0, 425.0), h_new * 12.0);
                next_pos = vec4<f32>(p_c.xyz, h_new);
                next_fa = vec4<f32>(fa_c.x, temp_new, h_new, fa_c.w);
                next_fb = ret4;
            }
            case 10u: {
                // ECO-11: Multi-Flow-Direction (MFD) Upslope Contributing Area & TWI Sweep
                let drop_l = max(p_l.y - p_c.y, 0.0);
                let drop_r = max(p_r.y - p_c.y, 0.0);
                let drop_d = max(p_d.y - p_c.y, 0.0);
                let drop_u = max(p_u.y - p_c.y, 0.0);
                let inflow = 0.18 * (fa_l.x * step(0.01, drop_l) + fa_r.x * step(0.01, drop_r)
                                   + fa_d.x * step(0.01, drop_d) + fa_u.x * step(0.01, drop_u));
                let area_new = clamp(dx_m + inflow, dx_m, 256.0 * dx_m);
                let twi_new = eco11_topographic_wetness_index(area_new, max(v_c.w, 0.002));
                next_pos = vec4<f32>(p_c.xyz, twi_new);
                next_fa = vec4<f32>(area_new, fa_c.y, twi_new, v_c.w);
                next_fb = vec4<f32>(fb_c.x, fb_c.y, fb_c.z, twi_new);
            }
            case 11u: {
                // ECO-12: 2D Well-Balanced Hydrostatic-Reconstruction Rusanov SWE Finite-Volume Step
                let z_c = p_c.y;
                let h_c = max(p_c.w, 0.0);
                let hu_c = v_c.x;
                let hv_c = v_c.z;
                // X-faces (left & right) via canonical Audusse/Rusanov 1D Riemann solver
                let fx_l = eco09_swe_hydrostatic_rusanov_flux(max(p_l.w, 0.0), v_l.x, p_l.y, h_c, hu_c, z_c, grav);
                let fx_r = eco09_swe_hydrostatic_rusanov_flux(h_c, hu_c, z_c, max(p_r.w, 0.0), v_r.x, p_r.y, grav);
                // Y-faces (down & up) via canonical Audusse/Rusanov 1D Riemann solver
                let fy_d = eco09_swe_hydrostatic_rusanov_flux(max(p_d.w, 0.0), v_d.z, p_d.y, h_c, hv_c, z_c, grav);
                let fy_u = eco09_swe_hydrostatic_rusanov_flux(h_c, hv_c, z_c, max(p_u.w, 0.0), v_u.z, p_u.y, grav);

                let cfl_dt = min(dt_sub, 0.22 * dx_m / max(sqrt(grav * max(h_c, 0.1)) + 2.0, 1.0));
                let inv_dx = cfl_dt / dx_m;
                let h_next = max(h_c - inv_dx * ((fx_r.x - fx_l.x) + (fy_u.x - fy_d.x)), 0.0);
                // Well-balanced hydrostatic bathymetry source term across reconstructed cell edges
                let src_x = -0.5 * grav * h_c * (p_r.y - p_l.y) / (2.0 * dx_m);
                let src_y = -0.5 * grav * h_c * (p_u.y - p_d.y) / (2.0 * dx_m);
                var hu_next = hu_c - inv_dx * (fx_r.y - fx_l.y) + cfl_dt * src_x;
                var hv_next = hv_c - inv_dx * (fy_u.y - fy_d.y) + cfl_dt * src_y;

                // Semi-implicit Manning friction damping anchored to eco12_manning_river_velocity_ms
                let u_mag = select(0.0, length(vec2<f32>(hu_next, hv_next)) / max(h_next, 1.0e-4), h_next > 1.0e-4);
                let h43 = max(h_next, 1.0e-3) * pow(max(h_next, 1.0e-3), 0.3333333);
                let fric_denom = 1.0 + cfl_dt * grav * (manning_n * manning_n) * u_mag / max(h43, 1.0e-4);
                hu_next = select(0.0, hu_next / fric_denom, h_next > 1.0e-4);
                hv_next = select(0.0, hv_next / fric_denom, h_next > 1.0e-4);
                let manning_v = eco12_manning_river_velocity_ms(max(h_next, 1.0e-4), max(abs(p_r.y - p_l.y) / (2.0 * dx_m), 1.0e-4), manning_n)
                              * select(0.0, 1.0, h_next > 1.0e-4);

                next_pos = vec4<f32>(p_c.x, z_c, p_c.z, h_next);
                next_vel = vec4<f32>(hu_next, manning_v, hv_next, manning_n);
                next_fa = vec4<f32>(fa_c.x, fa_c.y, h_next, u_mag);
            }
            case 12u: {
                // ECO-13: SPH Splash Pressure-Viscosity Relaxation & Weber Foam Advection-Diffusion
                let vel_avg = 0.25 * (v_l.xyz + v_r.xyz + v_d.xyz + v_u.xyz);
                let div_v = 0.5 * ((v_r.x - v_l.x) + (v_u.z - v_d.z)) / dx_m;
                let curv_inv = max(abs(div_v) * 1.5, fa_c.z);
                let foam_nbr = 0.25 * (fa_l.x + fa_r.x + fa_d.x + fa_u.x);
                let foam_new = eco13_whitewater_weber_foam_spawn(length(vel_avg), curv_inv, mix(fa_c.x, foam_nbr, 0.28), dt_sub);
                let vel_new = mix(v_c.xyz, vel_avg, 0.22) + vec3<f32>(0.0, -grav * dt_sub * 0.05, 0.0);
                next_pos = vec4<f32>(p_c.xyz + vel_new * (dt_sub * 0.1), foam_new);
                next_vel = vec4<f32>(vel_new, length(vel_new));
                next_fa = vec4<f32>(foam_new, fa_c.y, curv_inv, length(vel_new));
            }
            case 13u: {
                // ECO-14: Readout from Shared-Memory 4-Cascade Cooley-Tukey / Stockham JONSWAP Ocean IFFT
                let eta_fft = oc_acc.y;
                let chop_dx = oc_acc.x;
                let chop_dz = oc_acc.z;
                let foam_nbr = 0.25 * (fa_l.x + fa_r.x + fa_d.x + fa_u.x);
                let foam_target = clamp(oc_acc.w, 0.0, 1.0);
                let foam_fold = select(mix(fa_c.x, mix(foam_target, foam_nbr, 0.25), 0.35), foam_target, iter_idx == 0u);
                let sx_fft = oc_slp.x;
                let sz_fft = oc_slp.y;
                let j_det = 1.0 + oc_slp.z;
                let wave_n = safe_normalize3(vec3<f32>(-sx_fft, 1.0, -sz_fft), vec3<f32>(0.0, 1.0, 0.0));
                let pos_displaced = vec3<f32>(init_st.pos_elev_scalar.x + chop_dx, eta_fft, init_st.pos_elev_scalar.z + chop_dz);
                next_pos = vec4<f32>(pos_displaced, j_det);
                next_vel = vec4<f32>(chop_dx, eta_fft, chop_dz, j_det);
                next_fa = vec4<f32>(foam_fold, fa_c.y, sx_fft, sz_fft);
                next_fb = vec4<f32>(wave_n, oc_slp.w);
            }
            case 14u: {
                // ECO-15: Nearshore Shoaling & Boussinesq Dispersive Breaking Surf Step
                let d_local = max(p_c.w, 0.2);
                let eta_c = v_c.y + oc_acc.y * 0.25;
                let lap_eta = (v_l.y + v_r.y + v_d.y + v_u.y - 4.0 * v_c.y) / max(dx_m * dx_m, 0.01);
                let disp_corr = (d_local * d_local * (1.0 / 3.0)) * lap_eta;
                let h0_m = max(fb_c.x, 0.15) + abs(oc_acc.y) * 0.35;
                let brk = eco15_nearshore_shoaling_breaker_height(h0_m, d_local, max(fb_c.y, 2.0));
                let roller_diss = select(1.0, 0.88, brk.y > 0.5);
                let eta_next = clamp((eta_c + disp_corr * 0.12) * roller_diss, -d_local * 0.45, brk.x * 1.15);
                let roller_foam = clamp(mix(fa_c.x, brk.y * 0.85, 0.25), 0.0, 1.0);
                next_pos = vec4<f32>(p_c.x, -d_local + eta_next, p_c.z, d_local);
                next_vel = vec4<f32>(sqrt(grav * d_local), eta_next, disp_corr, brk.y);
                next_fa = vec4<f32>(roller_foam, fa_c.y, d_local, brk.x);
                next_fb = vec4<f32>(h0_m, fb_c.y, brk.x, brk.y);
            }
            case 15u, default: {
                // ECO-16: Polarized Water Caustic Focusing Jacobian & Spectral Underwater RT Pre-Pass
                let sx = v_c.x + oc_slp.x * 0.65;
                let sz = v_c.z + oc_slp.y * 0.65;
                let water_n = safe_normalize3(vec3<f32>(-sx, 1.0, -sz), vec3<f32>(0.0, 1.0, 0.0));
                let n_nbr_x = (v_r.x - v_l.x) / (2.0 * dx_m);
                let n_nbr_z = (v_u.z - v_d.z) / (2.0 * dx_m);
                let depth_m = max(p_c.w, 0.3);
                // Analytical refractive ray-bundle Jacobian caustic focusing on seabed
                let det_caust = (1.0 + depth_m * 0.25 * n_nbr_x) * (1.0 + depth_m * 0.25 * n_nbr_z);
                let caustic_focus = clamp(1.0 / max(abs(det_caust), 0.22), 0.2, 4.5);
                let wl0 = vec4<f32>(650.0, 555.0, 485.0, 425.0);
                let cos_vi = clamp(dot(water_n, vec3<f32>(0.0, 0.7071, 0.7071)), 0.05, 1.0);
                let brew4 = eco16_water_polarized_brewster_fresnel4(wl0, cos_vi, fa_c.y, fa_c.z);
                let atten4 = eco_geo_jerlov_cdom_atten4(wl0, depth_m, u_eco.water_optics_params.w, u_eco.water_optics_params.z);
                next_pos = vec4<f32>(p_c.x + oc_acc.x * 0.4, oc_acc.y * 0.4, p_c.z + oc_acc.z * 0.4, depth_m);
                next_vel = vec4<f32>(water_n, caustic_focus);
                next_fa = vec4<f32>(clamp(oc_acc.w, 0.0, 1.0), fa_c.y, fa_c.z, dot(brew4, vec4<f32>(0.25)));
                next_fb = atten4 * caustic_focus;
            }
        }

        workgroupBarrier();
        wg_eco_pos[lid.x] = next_pos;
        wg_eco_vel[lid.x] = next_vel;
        wg_eco_fld_a[lid.x] = next_fa;
        wg_eco_fld_b[lid.x] = next_fb;
        if (lid.x == 0u) {
            wg_eco_pos[64u] = next_pos;
            wg_eco_vel[64u] = next_vel;
            wg_eco_fld_a[64u] = next_fa;
            wg_eco_fld_b[64u] = next_fb;
        }
        workgroupBarrier();
    }

    // Kulisch / Neumaier compensated conservation invariant in slot 64 (SWE mass & Ocean wave energy)
    if (ENABLE_KULISCH_DETERMINISM || ANVIL_HW_PROFILE >= 4u) {
        if (lid.x == 0u) {
            var acc_mass: f32 = 0.0;
            var comp_mass: f32 = 0.0;
            var acc_wave: f32 = 0.0;
            var comp_wave: f32 = 0.0;
            for (var k_i: u32 = 0u; k_i < 64u; k_i = k_i + 1u) {
                let m_val = wg_eco_pos[k_i].w;
                let t_m = acc_mass + m_val;
                comp_mass = comp_mass + select((m_val - t_m) + acc_mass, (acc_mass - t_m) + m_val, abs(acc_mass) >= abs(m_val));
                acc_mass = t_m;

                let w_val = wg_eco_vel[k_i].y;
                let t_w = acc_wave + w_val;
                comp_wave = comp_wave + select((w_val - t_w) + acc_wave, (acc_wave - t_w) + w_val, abs(acc_wave) >= abs(w_val));
                acc_wave = t_w;
            }
            wg_eco_fld_b[64u] = vec4<f32>(acc_mass + comp_mass, acc_wave + comp_wave, 0.0, 1.0);
        }
        workgroupBarrier();
    }

    if (is_valid) {
        var st_out: EcoGeosphereStateAtom;
        st_out.pos_elev_scalar = wg_eco_pos[lid.x];
        st_out.vel_discharge_grad = wg_eco_vel[lid.x];
        st_out.phys_fields_a = wg_eco_fld_a[lid.x];
        st_out.phys_fields_b = wg_eco_fld_b[lid.x];
        st_out.triad_meta_u32 = vec4<u32>(op_idx, init_st.triad_meta_u32.y | 2u, init_st.triad_meta_u32.z, init_st.triad_meta_u32.w);
        eco_state_b[safe_idx] = st_out;
    }
}

// ============================================================================
// STAGE 2: Spectral Radiative Transfer, Brewster Polarimetric Fresnel,
//          Caustics, Jerlov Case-2 Volume & Stokes Passivity Collapse
// ============================================================================
@compute @workgroup_size(64, 1, 1)
fn cs_eco_geosphere_stage2_spectral(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>
) {
    let state_b_len = arrayLength(&eco_state_b);
    let m64_len = arrayLength(&eco_m64_in);
    let emf_out_len = arrayLength(&eco_out_emf);
    if (state_b_len == 0u || m64_len == 0u || emf_out_len == 0u) {
        return;
    }

    let req_count = select(
        min(state_b_len, emf_out_len),
        min(u_eco.domain_counts_seed.x, min(state_b_len, emf_out_len)),
        u_eco.domain_counts_seed.x > 0u
    );
    let active_count = max(req_count, 1u);
    let is_valid = gid.x < req_count;
    let safe_idx = min(gid.x, active_count - 1u);

    let st_b = eco_state_b[min(safe_idx, state_b_len - 1u)];
    let atom = eco_m64_in[min(safe_idx, m64_len - 1u)];
    let emf_in_len = arrayLength(&eco_emf_in);
    let wave_in = eco_triad_load_emf(safe_idx, emf_in_len);

    let op_idx = select(
        eco_triad_resolve_local_op(atom.epistemic_flags),
        st_b.triad_meta_u32.x & 15u,
        (st_b.triad_meta_u32.y & 3u) != 0u
    );

    let frame_idx = f32(u_eco.dispatch_meta.z >> 2u);
    let pixel_xy = vec2<f32>(f32(gid.x & 63u) + 0.5, f32(gid.x >> 6u) + 0.5);
    let hero_wl = emf_stratified_hero_wavelengths4(EMF_STANDPOINT_PHOTOPIC_CIE1931, pixel_xy, frame_idx, 0.25);
    let eco_wl = emf_ecological_agent_wavelengths4(pixel_xy, frame_idx, 0.25);
    let lambdas_nm = select(hero_wl, eco_wl, EMF_OUTPUT_SINK_MODE == EMF_SINK_ECOLOGICAL_BAND_INTEGRALS);

    let sun_elev = clamp(u_eco.spectral_cam_params.z, 0.04, 1.48);
    let sun_az = u_eco.spectral_cam_params.y;
    let sun_dir = safe_normalize3(
        vec3<f32>(cos(sun_az) * cos(sun_elev), sin(sun_elev), sin(sun_az) * cos(sun_elev)),
        vec3<f32>(0.35, 0.85, 0.35)
    );
    let view_dir = safe_normalize3(vec3<f32>(0.22, 0.72, 0.65), vec3<f32>(0.0, 0.7071, 0.7071));
    let half_dir = safe_normalize3(sun_dir + view_dir, vec3<f32>(0.0, 1.0, 0.0));

    let beta_ext = emf_atmosphere_rayleigh_beta4(lambdas_nm) * 0.085
                 + emf_atmosphere_mie_beta4(lambdas_nm, 1.2) * 0.024
                 + emf_atmosphere_ozone_chappuis4(lambdas_nm) * 0.025;
    let am_sun = 1.0 / max(sun_dir.y + 0.08, 0.05);
    let gain = max(u_eco.spectral_cam_params.w, 0.05);
    let solar_toa4 = emf_planck_spectral_radiance4(lambdas_nm, 5778.0, 5778.0) * gain;
    let solar_surf4 = solar_toa4 * emf_beer_lambert_transmittance4(beta_ext, am_sun * 0.90) * max(wave_in.stokes_i, vec4<f32>(0.2));

    let uw_steps = eco_triad_underwater_steps();
    let wt_c = u_eco.water_optics_params.x;
    let sal_psu = clamp(u_eco.water_optics_params.y, 0.0, 42.0);
    let chl_mg = max(u_eco.water_optics_params.z, 0.0);
    let cdom_a = max(u_eco.water_optics_params.w, 0.0);

    var raw_rad4 = vec4<f32>(0.0);
    var raw_quv = vec3<f32>(0.0);
    var band_mask: u32 = EMF_BAND_PAR_VISIBLE | EMF_BAND_NIR_RED_EDGE;

    switch (op_idx) {
        case 0u: {
            // ECO-01: Planetary Geodesy Altitude Atmospheric Path & Basalt/Granite Crustal Albedo
            let alt_km = clamp(st_b.pos_elev_scalar.w * 0.001, -4.0, 12.0);
            let scale_h = exp(-max(alt_km, 0.0) * 0.118);
            let crust_jh = vec3<f32>(-0.8 + 0.05 * alt_km, 0.6, -0.15);
            let refl4 = emf_jakob_hanika_reflectance4(crust_jh, lambdas_nm);
            let atm_t4 = emf_beer_lambert_transmittance4(beta_ext * scale_h, 0.85);
            raw_rad4 = refl4 * solar_surf4 * atm_t4;
            raw_quv = vec3<f32>(emf_rayleigh_stokes_qu(view_dir, sun_dir, 0.18 * scale_h), 0.0);
        }
        case 1u: {
            // ECO-02: Spherical Clipmap Stratigraphy Bedding & Lithological Slope Shading
            let n_s = safe_normalize3(st_b.vel_discharge_grad.xyz, vec3<f32>(0.0, 1.0, 0.0));
            let strata = clamp(st_b.phys_fields_a.w * 0.5 + 0.5, 0.0, 1.0);
            let slope_cos = clamp(dot(n_s, sun_dir), 0.04, 1.0);
            let jh = vec3<f32>(1.4 * strata - 0.7, 0.8 - 1.2 * st_b.vel_discharge_grad.w, 0.1);
            raw_rad4 = emf_jakob_hanika_reflectance4(jh, lambdas_nm) * solar_surf4 * slope_cos;
            raw_quv = vec3<f32>(n_s.x, n_s.z, 0.0) * 0.08;
        }
        case 2u: {
            // ECO-03: Wet Karst Carbonate & Speleothem Calcite Subsurface/Specular Radiance
            let n_k = safe_normalize3(st_b.vel_discharge_grad.xyz, vec3<f32>(0.0, 1.0, 0.0));
            let calcite_cov = clamp(st_b.phys_fields_a.z, 0.0, 1.0);
            let wet_fres = emf_fresnel_dielectric_stokes4(clamp(dot(n_k, view_dir), 0.05, 1.0), vec4<f32>(1.333), 0.2);
            let calcite_jh = vec3<f32>(0.45 * calcite_cov, 0.85, 0.35);
            let diff4 = emf_jakob_hanika_reflectance4(calcite_jh, lambdas_nm) * wet_fres.trans4;
            raw_rad4 = (diff4 + wet_fres.refl4 * 0.45) * solar_surf4 * clamp(dot(n_k, sun_dir), 0.05, 1.0);
            raw_quv = vec3<f32>(wet_fres.stokes_qu_ratio * 0.25, 0.0);
        }
        case 3u: {
            // ECO-04: Wet Vadose Pedology Soil Darkening & SWIR Hydration Signature
            let se_soil = clamp(st_b.phys_fields_a.x, 0.01, 1.0);
            let wet_dark = mix(1.0, 0.42, se_soil);
            let soil_jh = vec3<f32>(-1.6, 1.8 - 0.8 * se_soil, -0.35);
            let r_vis = emf_jakob_hanika_reflectance4(soil_jh, lambdas_nm) * wet_dark;
            let w_swir = smoothstep(vec4<f32>(1200.0), vec4<f32>(1550.0), lambdas_nm);
            let r_band = mix(r_vis, vec4<f32>(0.32 * (1.0 - 0.72 * se_soil)), w_swir);
            raw_rad4 = r_band * solar_surf4;
            raw_quv = vec3<f32>(0.10 * se_soil, -0.06 * se_soil, 0.0);
            band_mask |= EMF_BAND_SWIR_HYDRATION;
        }
        case 4u: {
            // ECO-05: Fluvial-Alluvial Sediment Sorting & Turbid Runoff Radiance
            let qb_mag = clamp(st_b.vel_discharge_grad.w * 8.0, 0.0, 1.0);
            let se_f = clamp(st_b.phys_fields_a.x, 0.0, 1.0);
            let jh = vec3<f32>(-1.1 + 1.4 * qb_mag, 0.9 - 0.7 * se_f, -0.1);
            let water_t4 = eco_geo_jerlov_cdom_atten4(lambdas_nm, max(st_b.pos_elev_scalar.w, 0.05), 0.4 + qb_mag * 1.2, 1.5);
            raw_rad4 = emf_jakob_hanika_reflectance4(jh, lambdas_nm) * water_t4 * solar_surf4;
            raw_quv = vec3<f32>(0.08 * qb_mag, 0.05 * se_f, 0.0);
            band_mask |= EMF_BAND_SWIR_HYDRATION;
        }
        case 5u: {
            // ECO-06: Petrological Mineral Mica Flake Specular Cone Glint & Cleavage Thin-Film
            let n_flake = safe_normalize3(st_b.vel_discharge_grad.xyz, vec3<f32>(0.0, 1.0, 0.0));
            let ortho_s = cross(half_dir, select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(half_dir.x) > 0.9));
            let n_glint = select(n_flake, safe_normalize3(n_flake + ortho_s * 0.002, n_flake), dot(half_dir, n_flake) > 0.9999);
            let glint = eco06_mica_mineral_flake_glint(half_dir, n_glint, 0.045);
            let cos_nv = clamp(dot(n_flake, view_dir), 0.05, 1.0);
            let fres_mica = emf_fresnel_dielectric_stokes4(cos_nv, vec4<f32>(1.58), 0.4);
            let cleavage4 = emf_airy_thin_film4(cos_nv, 320.0, vec4<f32>(1.58), lambdas_nm);
            let base_rock4 = emf_jakob_hanika_reflectance4(vec3<f32>(-0.4, 0.2, 0.05), lambdas_nm);
            raw_rad4 = (base_rock4 * 0.55 + (fres_mica.refl4 + cleavage4 * 0.35) * glint * 4.5) * solar_surf4;
            raw_quv = vec3<f32>(fres_mica.stokes_qu_ratio * glint, 0.0);
            band_mask |= EMF_BAND_STOKES_POLARIMETRIC;
        }
        case 6u: {
            // ECO-07: Verdigris Patina & Conductive Copper Fresnel Spectral Transition
            let n_m = safe_normalize3(st_b.vel_discharge_grad.xyz, vec3<f32>(0.0, 1.0, 0.0));
            let cos_mv = clamp(dot(n_m, view_dir), 0.05, 1.0);
            let eta_cu = emf_conductor_copper_eta4(lambdas_nm);
            let kap_cu = emf_conductor_copper_kappa4(lambdas_nm);
            let fres_cu = emf_fresnel_conductor_spectral4(cos_mv, eta_cu, kap_cu, 0.25);
            let bare_cu4 = fres_cu.refl4;
            let pat_refl4 = eco07_patina_copper_verdigris_refl4(bare_cu4, st_b.phys_fields_b.w, st_b.phys_fields_b.z);
            let crack_occ = 1.0 - clamp(st_b.phys_fields_b.x * 0.45, 0.0, 0.45);
            raw_rad4 = pat_refl4 * solar_surf4 * crack_occ;
            raw_quv = vec3<f32>(fres_cu.stokes_qu_ratio * (1.0 - st_b.phys_fields_b.x), 0.0);
            band_mask |= EMF_BAND_STOKES_POLARIMETRIC;
        }
        case 7u: {
            // ECO-08: Dual-Phase Puddle Dielectric Mirror & Hoarfrost/Rime Spectral BSDF
            let n_p = safe_normalize3(st_b.vel_discharge_grad.xyz, vec3<f32>(0.0, 1.0, 0.0));
            let puddle_m = clamp(st_b.phys_fields_a.x, 0.0, 1.0);
            let rime_m = clamp(st_b.phys_fields_a.z, 0.0, 1.0);
            let n_w4 = emf_quan_fry_water_ior4(lambdas_nm, max(st_b.phys_fields_a.y, 0.5), 0.0);
            let fres_p = emf_fresnel_dielectric_stokes4(clamp(dot(n_p, view_dir), 0.05, 1.0), n_w4, 0.0);
            let mud4 = emf_jakob_hanika_reflectance4(vec3<f32>(-1.5, 0.8, -0.3), lambdas_nm) * 0.45;
            let rime4 = eco09_snowpack_albedo_grain_aging4(lambdas_nm, 65.0);
            let surf4 = mix(mud4 * fres_p.trans4 + fres_p.refl4, rime4, rime_m);
            raw_rad4 = mix(mud4, surf4, clamp(puddle_m + rime_m, 0.0, 1.0)) * solar_surf4;
            raw_quv = vec3<f32>(fres_p.stokes_qu_ratio * puddle_m, 0.0);
            band_mask |= EMF_BAND_STOKES_POLARIMETRIC | EMF_BAND_SWIR_HYDRATION;
        }
        case 8u: {
            // ECO-09: Snowpack Metamorphism Spectral Albedo & Subsurface Grain Forward Glint
            let n_sn = safe_normalize3(st_b.vel_discharge_grad.xyz, vec3<f32>(0.0, 1.0, 0.0));
            let grain_um = clamp(st_b.phys_fields_a.y, 45.0, 1800.0);
            let alb4 = eco09_snowpack_albedo_grain_aging4(lambdas_nm, grain_um);
            let ndh_sn = clamp(dot(n_sn, half_dir), 0.0, 1.0);
            let ndh2_sn = ndh_sn * ndh_sn;
            let ndh4_sn = ndh2_sn * ndh2_sn;
            let ndh16_sn = ndh4_sn * ndh4_sn * ndh4_sn * ndh4_sn;
            let ice_glint = (ndh16_sn * ndh16_sn * ndh16_sn * ndh16_sn) * 0.45;
            let sss4 = evaluate_emf_sss4(n_sn, view_dir, sun_dir, alb4, solar_surf4, 0.25, 0.65);
            raw_rad4 = alb4 * solar_surf4 * clamp(dot(n_sn, sun_dir), 0.12, 1.0) + sss4 * 0.35 + solar_surf4 * ice_glint;
            raw_quv = vec3<f32>(0.06 * ice_glint, 0.02, 0.0);
            band_mask |= EMF_BAND_SWIR_HYDRATION;
        }
        case 9u: {
            // ECO-10: Glacier Blue Beer-Lambert Volume & Uniaxial Ice Birefringence Stokes (Q, U, V)
            let thick_m = clamp(st_b.pos_elev_scalar.w, 0.5, 160.0);
            let ret4 = eco10_glacier_birefringence_retardance(lambdas_nm, thick_m * 12.0);
            let ice_abs4 = vec4<f32>(0.008, 0.025, 0.14, 0.42);
            let trans4 = emf_beer_lambert_transmittance4(ice_abs4, min(thick_m * 0.12, 6.0));
            raw_rad4 = trans4 * (vec4<f32>(0.55) + 0.45 * ret4) * solar_surf4;
            let ret_mean = dot(ret4, vec4<f32>(0.25));
            let pol_angle = ret_mean * ETALON_TAU;
            // Hexagonal ice birefringence converts linear stress polarization into elliptical Stokes (Q, U, V)
            raw_quv = vec3<f32>(cos(pol_angle) * 0.32, sin(pol_angle) * 0.32, sin(2.0 * pol_angle) * 0.45);
            band_mask |= EMF_BAND_STOKES_POLARIMETRIC;
        }
        case 10u: {
            // ECO-11: Geomorphon TWI & UTCI Microclimate Spectral Analytic Lens
            let twi = clamp(st_b.phys_fields_a.z, 0.0, 12.0);
            let twi01 = clamp(twi * (1.0 / 9.0), 0.0, 1.0);
            let utci_c = clamp(st_b.phys_fields_a.y + 4.5 * sin(sun_elev), -30.0, 50.0);
            let jh = vec3<f32>(2.4 * (1.0 - twi01) - 1.2, 2.2 * twi01 - 0.8, 0.15);
            raw_rad4 = emf_jakob_hanika_reflectance4(jh, lambdas_nm) * solar_surf4;
            let lwir_t = clamp((utci_c + 30.0) * 0.0125, 0.0, 1.0);
            raw_quv = vec3<f32>(0.15 * twi01, 0.12 * lwir_t, 0.0);
            band_mask |= EMF_BAND_LWIR_THERMAL;
        }
        case 11u: {
            // ECO-12: 2D Rusanov SWE River/Flood Surface Brewster Fresnel & Sediment Scatter
            let h_water = max(st_b.pos_elev_scalar.w, 0.0);
            let vel_mag = st_b.vel_discharge_grad.y;
            let n_w4 = emf_quan_fry_water_ior4(lambdas_nm, max(st_b.phys_fields_a.y, 1.0), 0.5);
            let fres_r = emf_fresnel_dielectric_stokes4(clamp(view_dir.y, 0.05, 1.0), n_w4, 0.1);
            let atten4 = eco_geo_jerlov_cdom_atten4(lambdas_nm, max(h_water, 0.02), cdom_a + 0.35, chl_mg + vel_mag * 0.8);
            let bed4 = emf_jakob_hanika_reflectance4(vec3<f32>(-1.2, 0.6, -0.2), lambdas_nm);
            let dry_mask = step(1.0e-3, h_water);
            raw_rad4 = mix(bed4, bed4 * atten4 * fres_r.trans4 + fres_r.refl4 * 0.65, dry_mask) * solar_surf4;
            raw_quv = vec3<f32>(fres_r.stokes_qu_ratio * dry_mask, 0.0);
            band_mask |= EMF_BAND_STOKES_POLARIMETRIC;
        }
        case 12u: {
            // ECO-13: Whitewater Splash & Aerated Bubble Mie Broadband Spectrum
            let foam = clamp(st_b.phys_fields_a.x, 0.0, 1.0);
            let w_swir = smoothstep(vec4<f32>(1180.0), vec4<f32>(1520.0), lambdas_nm);
            let foam_alb4 = mix(vec4<f32>(0.90), vec4<f32>(0.24), w_swir);
            let water_base4 = eco_geo_jerlov_cdom_atten4(lambdas_nm, 2.5, cdom_a, chl_mg) * 0.45;
            raw_rad4 = mix(water_base4, foam_alb4, foam) * solar_surf4;
            raw_quv = vec3<f32>(0.20 * (1.0 - foam), 0.05 * (1.0 - foam), 0.0);
            band_mask |= EMF_BAND_SWIR_HYDRATION;
        }
        case 13u: {
            // ECO-14: 4-Cascade JONSWAP Ocean Surface Spectral Brewster Fresnel, Crest SSS & Foam
            let n_wave = safe_normalize3(st_b.phys_fields_b.xyz, vec3<f32>(0.0, 1.0, 0.0));
            let foam = clamp(st_b.phys_fields_a.x, 0.0, 1.0);
            let eta_m = st_b.vel_discharge_grad.y;
            let n_dot_v = clamp(dot(n_wave, view_dir), 0.04, 1.0);
            let n_w4 = emf_quan_fry_water_ior4(lambdas_nm, wt_c, sal_psu);
            let fres_oc = emf_fresnel_dielectric_stokes4(n_dot_v, n_w4, 0.0);
            let brew4 = eco16_water_polarized_brewster_fresnel4(lambdas_nm, n_dot_v, wt_c, sal_psu);
            let refl_merge4 = mix(fres_oc.refl4, brew4, 0.5);

            let sigma_w4 = emf_water_case2_absorption4(lambdas_nm, chl_mg, cdom_a);
            let crest_path = clamp(2.4 - eta_m * 1.8, 0.25, 4.5);
            let crest_sss4 = emf_beer_lambert_transmittance4(sigma_w4 * 2.2, crest_path) * smoothstep(-0.1, 0.65, eta_m) * 0.55;
            let glint = pow(max(dot(n_wave, half_dir), 1.0e-5), 180.0) * 3.2;
            let water_col4 = (refl_merge4 * (0.45 + glint) + crest_sss4 * fres_oc.trans4) * solar_surf4;
            let w_swir = smoothstep(vec4<f32>(1180.0), vec4<f32>(1520.0), lambdas_nm);
            let foam_rad4 = mix(vec4<f32>(0.88), vec4<f32>(0.24), w_swir) * solar_surf4 * 0.78;
            raw_rad4 = mix(water_col4, foam_rad4, foam);
            raw_quv = vec3<f32>(fres_oc.stokes_qu_ratio * (1.0 - foam * 0.85), 0.0);
            band_mask |= EMF_BAND_STOKES_POLARIMETRIC | EMF_BAND_SWIR_HYDRATION;
        }
        case 14u: {
            // ECO-15: Nearshore Shoaling & Boussinesq Breaking Roller Radiance
            let d_local = max(st_b.pos_elev_scalar.w, 0.2);
            let roller_foam = clamp(st_b.phys_fields_a.x, 0.0, 1.0);
            let shallow_att4 = eco_geo_jerlov_cdom_atten4(lambdas_nm, d_local, cdom_a + 0.15, chl_mg + 0.6);
            let sand_bed4 = emf_jakob_hanika_reflectance4(vec3<f32>(0.85, 0.45, 0.18), lambdas_nm);
            let n_w4 = emf_quan_fry_water_ior4(lambdas_nm, wt_c, sal_psu);
            let fres_sh = emf_fresnel_dielectric_stokes4(clamp(view_dir.y, 0.05, 1.0), n_w4, 0.0);
            let turq4 = sand_bed4 * shallow_att4 * fres_sh.trans4 + fres_sh.refl4 * 0.35;
            let foam4 = vec4<f32>(0.90) * (1.0 - smoothstep(vec4<f32>(1180.0), vec4<f32>(1520.0), lambdas_nm) * 0.72);
            raw_rad4 = mix(turq4, foam4, roller_foam) * solar_surf4;
            raw_quv = vec3<f32>(fres_sh.stokes_qu_ratio * (1.0 - roller_foam), 0.0);
            band_mask |= EMF_BAND_STOKES_POLARIMETRIC;
        }
        case 15u, default: {
            // ECO-16: Polarized Seawater Caustic BSDF + Multi-Step Spectral Underwater Radiative Transfer
            let n_w = safe_normalize3(st_b.vel_discharge_grad.xyz, vec3<f32>(0.0, 1.0, 0.0));
            let caustic_focus = clamp(st_b.vel_discharge_grad.w, 0.2, 4.5);
            let depth_m = max(st_b.pos_elev_scalar.w, 0.3);
            let cos_vi = clamp(dot(n_w, view_dir), 0.04, 1.0);
            let n_w4 = emf_quan_fry_water_ior4(lambdas_nm, wt_c, sal_psu);
            let pol_az = atan2(n_w.z, select(n_w.x, 1.0e-6, abs(n_w.x) < 1.0e-6 && abs(n_w.z) < 1.0e-6));
            let fres = emf_fresnel_dielectric_stokes4(cos_vi, n_w4, pol_az);
            let disp = emf_refract_dispersive4(-view_dir, n_w, vec4<f32>(1.0) / n_w4);
            let sigma_case2 = emf_water_case2_absorption4(lambdas_nm, chl_mg, cdom_a);
            let jerlov4 = eco_geo_jerlov_cdom_atten4(lambdas_nm, depth_m, cdom_a, chl_mg);

            // Multi-step volumetric underwater radiative transfer scaled across ANVIL_HW_PROFILE (4..32 steps)
            let inv_steps = 1.0 / f32(max(uw_steps, 1u));
            let dz = depth_m * inv_steps;
            let beta_scat4 = emf_atmosphere_rayleigh_beta4(lambdas_nm) * 0.015 + vec4<f32>(0.008 * chl_mg + 0.004);
            var uw_inscatter4 = vec4<f32>(0.0);
            var tr_path4 = vec4<f32>(1.0);
            for (var s_i: u32 = 0u; s_i < uw_steps; s_i = s_i + 1u) {
                let z_cur = (f32(s_i) + 0.5) * dz;
                let step_t4 = emf_beer_lambert_transmittance4(sigma_case2 + beta_scat4, dz);
                let down_sun4 = emf_beer_lambert_transmittance4(sigma_case2, z_cur / max(disp.cos_theta_t4.x, 0.2));
                let caustic_depth = mix(1.0, caustic_focus, clamp(z_cur / max(depth_m, 0.5), 0.0, 1.0));
                uw_inscatter4 = uw_inscatter4 + tr_path4 * beta_scat4 * down_sun4 * caustic_depth * dz;
                tr_path4 = tr_path4 * step_t4;
            }
            let seabed4 = emf_jakob_hanika_reflectance4(vec3<f32>(0.65, 0.35, 0.12), lambdas_nm) * jerlov4 * caustic_focus;
            let total_sub4 = (uw_inscatter4 + seabed4 * tr_path4) * disp.mis_weights4 * fres.trans4;
            let surf_refl4 = fres.refl4 * (0.42 + pow(max(dot(n_w, half_dir), 1.0e-5), 140.0) * 2.4);
            raw_rad4 = (surf_refl4 + total_sub4) * solar_surf4;
            raw_quv = vec3<f32>(fres.stokes_qu_ratio * dot(surf_refl4, vec4<f32>(0.25)), 0.0);
            band_mask |= EMF_BAND_STOKES_POLARIMETRIC;
        }
    }

    wg_eco_fld_a[lid.x] = raw_rad4;
    wg_eco_vel[lid.x] = vec4<f32>(raw_quv, 1.0);
    wg_eco_meta[lid.x] = vec4<u32>(op_idx, st_b.triad_meta_u32.y | 4u, 0u, st_b.triad_meta_u32.w);
    if (lid.x == 0u) {
        wg_eco_fld_a[64u] = vec4<f32>(0.0);
        wg_eco_vel[64u] = vec4<f32>(0.0);
        wg_eco_meta[64u] = wg_eco_meta[0u];
    }
    workgroupBarrier();

    // Seam-locked lateral neighbor spectral smoothing (zero cross-archetype bleeding)
    var final_rad4 = raw_rad4;
    var final_quv = raw_quv;
    if (ANVIL_HW_PROFILE >= 3u) {
        let prev_i = select(0u, lid.x - 1u, lid.x > 0u);
        let next_i = min(lid.x + 1u, 63u);
        let same_l = wg_eco_meta[prev_i].x == op_idx;
        let same_r = wg_eco_meta[next_i].x == op_idx;
        let w_l = select(0.0, 0.12, same_l);
        let w_r = select(0.0, 0.12, same_r);
        let w_s = 1.0 - w_l - w_r;
        final_rad4 = raw_rad4 * w_s + wg_eco_fld_a[prev_i] * w_l + wg_eco_fld_a[next_i] * w_r;
        final_quv = raw_quv * w_s + wg_eco_vel[prev_i].xyz * w_l + wg_eco_vel[next_i].xyz * w_r;
    }

    // Kulisch-Neumaier compensated tile radiance reduction in slot 64 (H4/H5 or ENABLE_KULISCH_DETERMINISM)
    if (ENABLE_KULISCH_DETERMINISM || ANVIL_HW_PROFILE >= 4u) {
        if (lid.x == 0u) {
            var acc = vec4<f32>(0.0);
            var comp = vec4<f32>(0.0);
            for (var k_i: u32 = 0u; k_i < 64u; k_i = k_i + 1u) {
                let x = wg_eco_fld_a[k_i];
                let t = acc + x;
                comp = comp + select((x - t) + acc, (acc - t) + x, abs(acc) >= abs(x));
                acc = t;
            }
            wg_eco_fld_a[64u] = (acc + comp) * (1.0 / 64.0);
        }
        workgroupBarrier();
        final_rad4 = mix(final_rad4, wg_eco_fld_a[64u], 0.02);
    }

    let eco_flux = emf_collapse_ecological_band_flux16(final_rad4, lambdas_nm, ETALON_PI);
    let flux_norm = clamp(dot(eco_flux.uv_par_nir_lwir_wm2, vec4<f32>(0.001)), 0.0, 1.0);
    let i_mean = max(dot(final_rad4, vec4<f32>(0.25)), 1.0e-6);
    let passive_quv = emf_enforce_stokes_passivity(i_mean, final_quv);
    let emit_circular_v = ENABLE_SPECTRAL_STOKES_EMF || (ANVIL_HW_PROFILE >= 4u);
    let stokes_out = select(vec3<f32>(passive_quv.xy, 0.0), passive_quv, emit_circular_v);

    if (is_valid) {
        var out_atom: Emf64WaveAtom;
        out_atom.stokes_i = max(final_rad4, vec4<f32>(0.0));
        out_atom.stokes_q = vec4<f32>(stokes_out.x);
        out_atom.stokes_u = vec4<f32>(stokes_out.y);
        out_atom.log_lambda_stokes_v = vec4<f32>(
            log(max(lambdas_nm.x, 280.0)),
            log(max(lambdas_nm.w, 280.0)),
            f32(band_mask & EMF_BAND_ALL_BIOPHYSICAL) + flux_norm * 0.01,
            stokes_out.z
        );
        eco_out_emf[safe_idx] = out_atom;
    }
}
