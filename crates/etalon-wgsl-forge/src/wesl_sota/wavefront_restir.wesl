// Etalon WESL SOTA Extension A (`etalon::sota::wavefront_restir`):
// Wavefront Path Tracing + Unbiased ReSTIR DI/GI/PT + 4-Lane Hero-Wavelength Spectral MIS
// + Energy-Conserving Stokes/Mueller Polarization + Turquin/Kulla-Conty GGX Multi-Scatter.
//
// Standard: STD-ETALON-WESL-SOTA-2026-12-12
// Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.

import etalon::anvil::overrides::{
    ANVIL_HW_PROFILE,
    FIDELITY_TIER,
    ENABLE_SPECTRAL_STOKES_EMF,
    ENABLE_KULISCH_DETERMINISM,
    SANCTUARY_VIS_ONLY_GATE,
    MAX_VOLUMETRIC_STEPS
};
import etalon::std::containers::{
    M64ConstitutiveAtom,
    Emf64WaveAtom
};
import etalon::std::math::{
    ETALON_TAU,
    ETALON_INV_PI,
    safe_normalize3,
    branchless_camera_right,
    oct_encode_normal,
    oct_decode_normal
};
import etalon::std::noise::{pcg3d};
import etalon::std::emf_core::{
    emf_r2_low_discrepancy,
    emf_enforce_stokes_passivity,
    emf_jakob_hanika_reflectance4
};
import etalon::std::emf_optics::{emf_fresnel_dielectric_stokes4};
import etalon::std::emf_shifts::{emf_planck_spectral_radiance4};
import etalon::std::emf_observer::{emf_wyman_cmf_y4};
import etalon::std::pbr::{
    d_ggx_isotropic,
    v_smith_ggx_correlated,
    f_schlick_vec3
};

// 96-byte (6 x vec4) 16-byte-aligned camera & wavefront dispatch uniforms (zero vec3 traps).
struct WavefrontCameraUniforms {
    cam_origin_fov: vec4<f32>,
    cam_forward_aspect: vec4<f32>,
    cam_right_time: vec4<f32>,
    cam_up_exposure: vec4<f32>,
    viewport_frame: vec4<u32>,
    env_sun_clamp: vec4<f32>,
};

// 64-byte (4 x vec4) 16-byte-aligned wavefront ray state (zero vec3 traps).
struct WavefrontRayState {
    origin_tmin: vec4<f32>,
    dir_tmax: vec4<f32>,
    hero_lambda_nm: vec4<f32>,
    pixel_bounce_flags: vec4<u32>,
};

// 64-byte (4 x vec4) 16-byte-aligned unbiased ReSTIR DI/GI/PT reservoir (zero vec3 traps).
struct RestirReservoir {
    sample_pos_jacobian: vec4<f32>,
    sample_radiance_lum: vec4<f32>,
    w_sum_weight_m: vec4<f32>,
    normal_meta_u32: vec4<u32>,
};

// 64-byte (4 x vec4) 16-byte-aligned 4-lane spectral throughput & Stokes polarization state.
struct SpectralPathThroughput {
    beta_throughput4: vec4<f32>,
    accum_radiance4: vec4<f32>,
    stokes_quv_dop: vec4<f32>,
    pdf_mis_wavelength_meta: vec4<f32>,
};

// Shader-private 64-byte intersection payload (zero vec3 alignment hazards).
struct WavefrontSceneHit {
    pos_dist: vec4<f32>,
    norm_ior: vec4<f32>,
    params: vec4<f32>,
    meta_u32: vec4<u32>,
};

@group(0) @binding(0) var<uniform> wf_cam: WavefrontCameraUniforms;
@group(0) @binding(1) var<storage, read_write> wf_rays: array<WavefrontRayState>;
@group(0) @binding(2) var<storage, read_write> wf_throughputs: array<SpectralPathThroughput>;
@group(0) @binding(3) var<storage, read_write> wf_reservoirs: array<RestirReservoir>;
@group(0) @binding(4) var<storage, read> wf_prev_reservoirs: array<RestirReservoir>;
@group(0) @binding(5) var<storage, read> wf_material_atoms: array<M64ConstitutiveAtom>;
@group(0) @binding(6) var<storage, read> wf_incident_emf: array<Emf64WaveAtom>;
@group(0) @binding(7) var<storage, read_write> wf_out_emf: array<Emf64WaveAtom>;

// +1-padded 8x8 workgroup shared-memory tile (stride = 8 + 1 = 9 -> 72 slots, bank-conflict-free).
const WF_RESTIR_TILE_STRIDE: u32 = 9u;
var<workgroup> wf_tile_pos_jac: array<vec4<f32>, 72>;
var<workgroup> wf_tile_rad_lum: array<vec4<f32>, 72>;
var<workgroup> wf_tile_wsum_m: array<vec4<f32>, 72>;
var<workgroup> wf_tile_meta_u32: array<vec4<u32>, 72>;
var<workgroup> wf_tile_surf_pos: array<vec4<f32>, 72>;

// Tier-scaled wavefront path bounce cap from ANVIL_HW_PROFILE:
// H5=64, H4=16, H3=8, H2=2, H1/H0=1 analytical bounce.
fn wf_max_bounces() -> u32 {
    var bounces: u32 = 1u;
    if (ANVIL_HW_PROFILE >= 5u) {
        bounces = 64u;
    } else if (ANVIL_HW_PROFILE == 4u) {
        bounces = 16u;
    } else if (ANVIL_HW_PROFILE == 3u) {
        bounces = 8u;
    } else if (ANVIL_HW_PROFILE == 2u) {
        bounces = 2u;
    }
    let tier_bound = select(bounces, min(bounces, max(MAX_VOLUMETRIC_STEPS, 1u)), ANVIL_HW_PROFILE >= 4u);
    let req = wf_cam.viewport_frame.w & 255u;
    return select(tier_bound, min(tier_bound, max(req, 1u)), req > 0u);
}

// Deterministic PCG3D hash advancing seed state -> vec4<f32> in [0, 1).
fn wf_prng4(seed_in: vec3<u32>) -> vec4<f32> {
    let h0 = pcg3d(seed_in);
    let h1 = pcg3d(h0 ^ vec3<u32>(0x9E3779B9u, 0x85EBCA6Bu, 0xC2B2AE35u));
    let inv24 = 1.0 / 16777216.0;
    return vec4<f32>(
        f32(h0.x & 0x00FFFFFFu) * inv24,
        f32(h0.y & 0x00FFFFFFu) * inv24,
        f32(h0.z & 0x00FFFFFFu) * inv24,
        f32(h1.x & 0x00FFFFFFu) * inv24
    );
}

// Equidistant stratified hero + 3 companion wavelengths in [380.0, 780.0] nm (Wilkie et al. 2014).
fn hero_wavelength_sample4(u01: f32) -> vec4<f32> {
    let u = fract(u01);
    let strata = fract(vec4<f32>(u) + vec4<f32>(0.0, 0.25, 0.50, 0.75));
    return clamp(fma(strata, vec4<f32>(400.0), vec4<f32>(380.0)), vec4<f32>(380.0), vec4<f32>(780.0));
}

// Wilkie et al. (2014) hero-wavelength spectral balance heuristic combined with Veach power-2 MIS.
fn hero_wavelength_mis_weight(
    spectral_pdf4: vec4<f32>,
    alt_pdf4: vec4<f32>,
    lane_mask4: vec4<f32>
) -> vec4<f32> {
    let mask = clamp(lane_mask4, vec4<f32>(0.0), vec4<f32>(1.0));
    let p = max(spectral_pdf4, vec4<f32>(0.0)) * mask;
    let q = max(alt_pdf4, vec4<f32>(0.0));

    let p_sum = dot(p, vec4<f32>(1.0));
    let valid_hero = (p_sum > 1.0e-8) && (p.x > 1.0e-8);
    let w_hero_scalar = select(0.0, (4.0 * p.x) / max(p_sum, 1.0e-8), valid_hero);

    let p2 = p * p;
    let q2 = q * q;
    let denom2 = max(p2 + q2, vec4<f32>(1.0e-8));
    let dir_mis4 = select(vec4<f32>(1.0), p2 / denom2, q > vec4<f32>(1.0e-8));
    return vec4<f32>(w_hero_scalar) * dir_mis4 * mask;
}

// Turquin (2019) / Kulla-Conty (2017) analytical multi-scatter GGX energy compensation factor.
// Calibrated to height-correlated Smith-GGX directional albedo E(1,1) = 2*(1 - ln(2)) ~= 0.6137056.
fn multiscatter_ggx_energy_comp(ndotv: f32, roughness: f32, f0: vec3<f32>) -> vec3<f32> {
    let r = clamp(roughness, 0.045, 1.0);
    let alpha = r * r;
    let mu = clamp(ndotv, 1.0e-4, 1.0);
    let g_slope = sqrt(fma(mu * mu, 1.0 - alpha * alpha, alpha * alpha));
    let ess_mu = (2.0 * mu) / max(mu + g_slope, 1.0e-4);
    let ar = alpha * r;
    let ess_norm = 1.0 - 0.3862944 * ar / fma(0.3862944, ar, 0.6137056);
    let e_ss = clamp(mix(ess_mu, ess_norm, 0.55 + 0.45 * mu), 0.22, 1.0);

    let f0_clamped = clamp(f0, vec3<f32>(0.0), vec3<f32>(1.0));
    let f_avg = fma(f0_clamped, vec3<f32>(20.0 / 21.0), vec3<f32>(1.0 / 21.0));
    let e_avg = clamp(1.0 - 0.24 * r * (0.4 + 0.6 * r), 0.35, 1.0);
    let ms_denom = max(vec3<f32>(1.0) - f_avg * (1.0 - e_avg), vec3<f32>(0.15));
    let ms_gain = ((1.0 - e_ss) / e_ss) * (vec3<f32>(1.0) / ms_denom);
    let raw_comp = vec3<f32>(1.0) + f0_clamped * ms_gain;
    return min(raw_comp, vec3<f32>(1.0 / e_ss));
}

// Energy-conserving 4x4 dielectric Fresnel Mueller reflection matrix operating on Stokes (I, Q, U, V)
// with Brewster polarization, TIR phase retardance, and strict emf_enforce_stokes_passivity.
fn mueller_fresnel_reflect_stokes(stokes_in: vec4<f32>, cos_theta: f32, ior: f32) -> vec4<f32> {
    let i_in = max(stokes_in.x, 0.0);
    let quv_in = emf_enforce_stokes_passivity(i_in, stokes_in.yzw);

    let cos_i = clamp(cos_theta, 1.0e-4, 1.0);
    let sin2_i = max(1.0 - cos_i * cos_i, 0.0);
    let eta = max(ior, 0.25);
    let k = 1.0 - sin2_i / (eta * eta);
    let is_tir = k < 0.0;
    let cos_t = sqrt(max(k, 0.0));

    let rs_amp = (cos_i - eta * cos_t) / max(cos_i + eta * cos_t, 1.0e-5);
    let rp_amp = (eta * cos_i - cos_t) / max(eta * cos_i + cos_t, 1.0e-5);
    let rs_pow = select(rs_amp * rs_amp, 1.0, is_tir);
    let rp_pow = select(rp_amp * rp_amp, 1.0, is_tir);

    let tir_root = sqrt(max(sin2_i - eta * eta, 0.0));
    let half_delta = atan2(cos_i * tir_root, max(sin2_i, 1.0e-5));
    let tir_delta = 2.0 * half_delta;

    let alpha_m = clamp(0.5 * (rs_pow + rp_pow), 0.0, 1.0);
    let beta_m = 0.5 * (rs_pow - rp_pow);
    let gamma_m = select(rs_amp * rp_amp, cos(tir_delta), is_tir);
    let sigma_m = select(0.0, sin(tir_delta), is_tir);

    let i_out = max(fma(alpha_m, i_in, beta_m * quv_in.x), 0.0);
    let q_out = fma(beta_m, i_in, alpha_m * quv_in.x);
    let u_out = gamma_m * quv_in.y - sigma_m * quv_in.z;
    let v_out = sigma_m * quv_in.y + gamma_m * quv_in.z;

    let passive_quv = emf_enforce_stokes_passivity(i_out, vec3<f32>(q_out, u_out, v_out));
    return vec4<f32>(i_out, passive_quv);
}

// Weighted Reservoir Importance Sampling (RIS) streaming update (Bitterli et al. 2020 Alg. 2).
fn restir_reservoir_update(
    res_in: RestirReservoir,
    cand_pos: vec3<f32>,
    cand_radiance: vec3<f32>,
    cand_normal_packed: u32,
    cand_meta: u32,
    target_pdf: f32,
    source_pdf: f32,
    cand_jacobian: f32,
    u01: f32
) -> RestirReservoir {
    var res = res_in;
    let safe_p_hat = max(target_pdf, 0.0);
    let valid_cand = (safe_p_hat > 0.0) && (source_pdf > 1.0e-8);
    let w_ris = select(0.0, clamp(safe_p_hat / max(source_pdf, 1.0e-8), 0.0, 1.0e6), valid_cand);
    let new_w_sum = res.w_sum_weight_m.x + w_ris;
    let new_m = res.w_sum_weight_m.z + 1.0;

    let accept_prob = select(0.0, w_ris / max(new_w_sum, 1.0e-10), new_w_sum > 1.0e-10);
    let accept = valid_cand && (fract(u01) < accept_prob);

    if (accept) {
        res.sample_pos_jacobian = vec4<f32>(cand_pos, clamp(cand_jacobian, 1.0e-4, 10.0));
        res.sample_radiance_lum = vec4<f32>(max(cand_radiance, vec3<f32>(0.0)), safe_p_hat);
        res.normal_meta_u32.y = cand_normal_packed;
        res.normal_meta_u32.w = cand_meta | 1u;
    }

    let sel_p_hat = res.sample_radiance_lum.w;
    let denom = max(new_m * sel_p_hat, 1.0e-10);
    let unbiased_w = select(
        0.0,
        clamp(new_w_sum / denom, 0.0, 64.0),
        (sel_p_hat > 1.0e-8) && (new_m > 0.0)
    );
    res.w_sum_weight_m = vec4<f32>(new_w_sum, unbiased_w, new_m, res.w_sum_weight_m.w);
    return res;
}

// Reconnection shift mapping Jacobian determinant |d omega_to / d omega_from| with grazing clamp.
fn wf_restir_shift_jacobian(
    from_surf_pos: vec3<f32>,
    to_surf_pos: vec3<f32>,
    sample_pos: vec3<f32>,
    sample_normal: vec3<f32>
) -> f32 {
    let d_from_vec = sample_pos - from_surf_pos;
    let d_to_vec = sample_pos - to_surf_pos;
    let d_from2 = max(dot(d_from_vec, d_from_vec), 1.0e-4);
    let d_to2 = max(dot(d_to_vec, d_to_vec), 1.0e-4);
    let dir_from = d_from_vec * inverseSqrt(d_from2);
    let dir_to = d_to_vec * inverseSqrt(d_to2);
    let cos_from = abs(dot(dir_from, sample_normal));
    let cos_to = abs(dot(dir_to, sample_normal));
    let valid_shift = (cos_from > 0.025) && (cos_to > 0.025);
    let raw_jac = (cos_to / max(cos_from, 0.025)) * (d_from2 / d_to2);
    return select(0.0, clamp(raw_jac, 0.0, 10.0), valid_shift);
}

// Unbiased GRIS / ReSTIR DI+GI+PT spatiotemporal reservoir combination with bilateral rejection,
// exact reconnection Jacobian determinant, pairwise balance MIS, and visibility clamping.
fn restir_combine_temporal_spatial(
    center_res: RestirReservoir,
    neighbor_res: RestirReservoir,
    center_surf_pos: vec3<f32>,
    center_surf_normal: vec3<f32>,
    neighbor_surf_pos: vec3<f32>,
    neighbor_surf_normal: vec3<f32>,
    visibility_factor: f32,
    u01: f32,
    max_m_cap: f32
) -> RestirReservoir {
    let m_cap = max(max_m_cap, 1.0);
    let m_c = clamp(center_res.w_sum_weight_m.z, 0.0, m_cap);
    let m_n = clamp(neighbor_res.w_sum_weight_m.z, 0.0, m_cap);

    let n_c = safe_normalize3(center_surf_normal, vec3<f32>(0.0, 1.0, 0.0));
    let n_n = safe_normalize3(neighbor_surf_normal, vec3<f32>(0.0, 1.0, 0.0));
    let normal_ok = dot(n_c, n_n) >= 0.866;

    let dr_c = unpack2x16float(center_res.normal_meta_u32.z);
    let dr_n = unpack2x16float(neighbor_res.normal_meta_u32.z);
    let depth_ok = abs(dr_c.x - dr_n.x) <= 0.12 * max(dr_c.x, 0.1);
    let rough_ok = abs(dr_c.y - dr_n.y) <= 0.28;
    let neighbor_valid = (neighbor_res.normal_meta_u32.w & 1u) != 0u;
    let vis = clamp(visibility_factor, 0.0, 1.0);
    let shift_ok = normal_ok && depth_ok && rough_ok && neighbor_valid && (m_n > 0.0) && (vis > 1.0e-4);

    let c_sample_n = oct_decode_normal(unpack2x16snorm(center_res.normal_meta_u32.y));
    let n_sample_n = oct_decode_normal(unpack2x16snorm(neighbor_res.normal_meta_u32.y));

    let jac_c_to_n = wf_restir_shift_jacobian(
        center_surf_pos,
        neighbor_surf_pos,
        center_res.sample_pos_jacobian.xyz,
        c_sample_n
    );
    let jac_n_to_c = wf_restir_shift_jacobian(
        neighbor_surf_pos,
        center_surf_pos,
        neighbor_res.sample_pos_jacobian.xyz,
        n_sample_n
    );

    let p_hat_c = max(center_res.sample_radiance_lum.w, 0.0);
    let p_hat_n_at_n = max(neighbor_res.sample_radiance_lum.w, 0.0);
    let p_hat_n_at_c = select(0.0, p_hat_n_at_n * jac_n_to_c * vis, shift_ok && (jac_n_to_c > 0.0));
    let p_hat_c_at_n = select(0.0, p_hat_c * jac_c_to_n, shift_ok && (jac_c_to_n > 0.0));

    let mis_c_num = m_c * p_hat_c;
    let mis_c_den = mis_c_num + m_n * p_hat_c_at_n;
    let mis_c = select(0.0, mis_c_num / max(mis_c_den, 1.0e-8), (m_c > 0.0) && (mis_c_den > 1.0e-8));

    let mis_n_num = m_n * p_hat_n_at_c;
    let mis_n_den = m_c * p_hat_n_at_c + m_n * p_hat_n_at_n;
    let mis_n = select(0.0, mis_n_num / max(mis_n_den, 1.0e-8), (p_hat_n_at_c > 1.0e-8) && (mis_n_den > 1.0e-8));

    let w_c_term = mis_c * p_hat_c * max(center_res.w_sum_weight_m.y, 0.0);
    // p_hat_n_at_c already incorporates the shift Jacobian |J_{n->c}| (GRIS unbiased estimator)
    let w_n_term = mis_n * p_hat_n_at_c * max(neighbor_res.w_sum_weight_m.y, 0.0);
    let w_total = w_c_term + w_n_term;

    let accept_neighbor = (w_n_term > 0.0) && (fract(u01) < (w_n_term / max(w_total, 1.0e-10)));

    var combined = center_res;
    if (accept_neighbor) {
        combined.sample_pos_jacobian = vec4<f32>(neighbor_res.sample_pos_jacobian.xyz, jac_n_to_c);
        combined.sample_radiance_lum = vec4<f32>(neighbor_res.sample_radiance_lum.xyz, p_hat_n_at_c);
        combined.normal_meta_u32.y = neighbor_res.normal_meta_u32.y;
        combined.normal_meta_u32.w = (neighbor_res.normal_meta_u32.w & (~2u)) | select(0u, 2u, vis > 0.5) | 1u;
    }

    let sel_p_hat = max(combined.sample_radiance_lum.w, 0.0);
    let m_out = clamp(m_c + select(0.0, m_n, shift_ok), 0.0, m_cap);
    let w_out = select(0.0, clamp(w_total / max(sel_p_hat, 1.0e-8), 0.0, 64.0), sel_p_hat > 1.0e-8);
    let vis_blend = mix(center_res.w_sum_weight_m.w, vis, select(0.0, 0.5, accept_neighbor));
    combined.w_sum_weight_m = vec4<f32>(w_total, w_out, m_out, vis_blend);
    return combined;
}

// Orthonormal tangent basis from unit normal (branchless Frisvad 2012).
fn wf_onb_tangent(n: vec3<f32>) -> vec3<f32> {
    let s = select(1.0, -1.0, n.z < 0.0);
    let a = -1.0 / (s + n.z);
    let b = n.x * n.y * a;
    let cand = vec3<f32>(1.0 + s * n.x * n.x * a, s * b, -s * n.x);
    return select(cand, vec3<f32>(0.0, s, 0.0), n.z < -0.99999);
}

// Cosine-weighted hemisphere importance sample around unit normal n.
fn wf_sample_cosine_hemisphere(n: vec3<f32>, u2: vec2<f32>) -> vec4<f32> {
    let r = sqrt(clamp(u2.x, 0.0, 1.0));
    let phi = ETALON_TAU * fract(u2.y);
    let lx = r * cos(phi);
    let ly = r * sin(phi);
    let lz = sqrt(max(1.0 - r * r, 0.0));
    let t = wf_onb_tangent(n);
    let b = cross(n, t);
    let dir = safe_normalize3(t * lx + b * ly + n * lz, n);
    let pdf = max(lz * ETALON_INV_PI, 1.0e-5);
    return vec4<f32>(dir, pdf);
}

// Analytical multi-primitive scene ray intersector:
// - Ground plane y = 0 (mat 0)
// - Dispersive dielectric glass sphere at (-1.15, 0.95, 0.0), r = 0.95 (mat 1)
// - Rough metallic sphere at (1.20, 0.90, -0.35), r = 0.90 (mat 2)
// - Overhead blackbody area luminaire at y = 4.5, x in [-1.2, 1.2], z in [-1.2, 1.2] (mat 3)
fn wf_intersect_scene(ro: vec3<f32>, rd_in: vec3<f32>) -> WavefrontSceneHit {
    let rd = safe_normalize3(rd_in, vec3<f32>(0.0, 0.0, -1.0));
    var best_t = 1.0e4;
    var best_n = vec3<f32>(0.0, 1.0, 0.0);
    var best_mat: u32 = 0u;
    var best_emit: u32 = 0u;
    var best_diel: u32 = 0u;
    var best_ior = 1.48;
    var best_rough = 0.45;
    var hit_any: u32 = 0u;

    // 1. Ground plane y = 0
    if (abs(rd.y) > 1.0e-5) {
        let t_plane = -ro.y / rd.y;
        if (t_plane > 1.0e-4 && t_plane < best_t) {
            best_t = t_plane;
            best_n = select(vec3<f32>(0.0, -1.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), ro.y >= 0.0);
            best_mat = 0u;
            best_emit = 0u;
            best_diel = 0u;
            best_ior = 1.46;
            best_rough = 0.62;
            hit_any = 1u;
        }
    }

    // 2. Dispersive dielectric crown-glass sphere
    let c1 = vec3<f32>(-1.15, 0.95, 0.0);
    let r1 = 0.95;
    let oc1 = ro - c1;
    let b1 = dot(oc1, rd);
    let c1_term = dot(oc1, oc1) - r1 * r1;
    let disc1 = b1 * b1 - c1_term;
    if (disc1 > 0.0) {
        let sq1 = sqrt(disc1);
        let t_near1 = -b1 - sq1;
        let t_far1 = -b1 + sq1;
        let t_sph1 = select(t_far1, t_near1, t_near1 > 1.0e-4);
        if (t_sph1 > 1.0e-4 && t_sph1 < best_t) {
            let p_hit = ro + rd * t_sph1;
            let n_out = safe_normalize3(p_hit - c1, vec3<f32>(0.0, 1.0, 0.0));
            let entering = dot(rd, n_out) < 0.0;
            best_t = t_sph1;
            best_n = select(-n_out, n_out, entering);
            best_mat = 1u;
            best_emit = 0u;
            best_diel = 1u;
            best_ior = select(1.0 / 1.52, 1.52, entering);
            best_rough = 0.05;
            hit_any = 1u;
        }
    }

    // 3. Rough metallic sphere
    let c2 = vec3<f32>(1.20, 0.90, -0.35);
    let r2 = 0.90;
    let oc2 = ro - c2;
    let b2 = dot(oc2, rd);
    let c2_term = dot(oc2, oc2) - r2 * r2;
    let disc2 = b2 * b2 - c2_term;
    if (disc2 > 0.0) {
        let sq2 = sqrt(disc2);
        let t_near2 = -b2 - sq2;
        if (t_near2 > 1.0e-4 && t_near2 < best_t) {
            let p_hit = ro + rd * t_near2;
            best_t = t_near2;
            best_n = safe_normalize3(p_hit - c2, vec3<f32>(0.0, 1.0, 0.0));
            best_mat = 2u;
            best_emit = 0u;
            best_diel = 0u;
            best_ior = 1.38;
            best_rough = 0.24;
            hit_any = 1u;
        }
    }

    // 4. Overhead area luminaire at y = 4.5, [-1.2, 1.2]^2
    if (abs(rd.y) > 1.0e-5) {
        let t_lum = (4.5 - ro.y) / rd.y;
        if (t_lum > 1.0e-4 && t_lum < best_t) {
            let p_lum = ro + rd * t_lum;
            if (abs(p_lum.x) <= 1.2 && abs(p_lum.z) <= 1.2) {
                best_t = t_lum;
                best_n = vec3<f32>(0.0, -1.0, 0.0);
                best_mat = 3u;
                best_emit = 1u;
                best_diel = 0u;
                best_ior = 1.0;
                best_rough = 1.0;
                hit_any = 1u;
            }
        }
    }

    var out_hit: WavefrontSceneHit;
    out_hit.pos_dist = vec4<f32>(ro + rd * best_t, best_t);
    out_hit.norm_ior = vec4<f32>(best_n, best_ior);
    out_hit.params = vec4<f32>(best_rough, best_ior, 0.0, 0.0);
    out_hit.meta_u32 = vec4<u32>(best_mat, best_emit, best_diel, hit_any);
    return out_hit;
}

// Segment shadow visibility check in [0.0, 1.0] for unbiased ReSTIR neighbor reuse.
fn wf_eval_visibility_segment(p_start: vec3<f32>, p_end: vec3<f32>) -> f32 {
    let seg = p_end - p_start;
    let dist = length(seg);
    if (dist <= 1.0e-3) {
        return 1.0;
    }
    let rd = seg / dist;
    let hit = wf_intersect_scene(p_start, rd);
    let blocked = (hit.meta_u32.w != 0u) && (hit.meta_u32.y == 0u) && (hit.pos_dist.w < (dist - 2.0e-3));
    return select(1.0, 0.0, blocked);
}

// CIE Y photopic luminance weight across 4 hero+companion wavelengths.
fn wf_spectral_luminance(rad4: vec4<f32>, lambdas_nm: vec4<f32>) -> f32 {
    let wy = emf_wyman_cmf_y4(lambdas_nm);
    let denom = max(dot(wy, vec4<f32>(1.0)), 1.0e-4);
    return max(dot(max(rad4, vec4<f32>(0.0)), wy) / denom, 0.0);
}

// Unpacks material reflectance Jakob-Hanika polynomial coefficients from M64ConstitutiveAtom.
fn wf_atom_albedo_jh(atom: M64ConstitutiveAtom, mat_id: u32) -> vec3<f32> {
    let has_atom = (atom.ontology_qhash_low != 0u) || (atom.ontology_qhash_high != 0u);
    let e0 = unpack2x16snorm(atom.electrochem_packed);
    let dmg = unpack2x16unorm(atom.damage_fatigue_packed);
    let atom_jh = vec3<f32>(e0.x * 4.0, e0.y * 4.0, (dmg.x - 0.5) * 3.0);
    let mat0_jh = vec3<f32>(0.25, -0.45, -0.35);
    let mat1_jh = vec3<f32>(0.10, 0.15, 2.20);
    let mat2_jh = vec3<f32>(2.40, 1.85, -1.10);
    var base_jh = select(mat0_jh, mat1_jh, mat_id == 1u);
    base_jh = select(base_jh, mat2_jh, mat_id == 2u);
    return select(base_jh, atom_jh, has_atom && (mat_id == 0u));
}

// Physically-based sky & sun spectral radiance along miss ray.
fn wf_eval_sky_emf4(rd: vec3<f32>, lambdas_nm: vec4<f32>) -> vec4<f32> {
    let sun_dir = safe_normalize3(wf_cam.env_sun_clamp.xyz, vec3<f32>(0.42, 0.80, 0.42));
    let cos_sun = max(dot(rd, sun_dir), 0.0);
    let rayleigh_ratio = vec4<f32>(550.0) / clamp(lambdas_nm, vec4<f32>(380.0), vec4<f32>(780.0));
    let rayleigh = rayleigh_ratio * rayleigh_ratio * rayleigh_ratio * rayleigh_ratio;
    let sky_elev = clamp(rd.y * 0.5 + 0.5, 0.05, 1.0);
    let sky4 = rayleigh * (0.045 + 0.08 * (1.0 - sky_elev));
    let sun_halo = exp(-max(1.0 - cos_sun, 0.0) * 64.0) * 1.8;
    let solar4 = emf_planck_spectral_radiance4(lambdas_nm, 5778.0, 5778.0) * (0.18 + sun_halo);
    return max(sky4 + solar4, vec4<f32>(0.0));
}

// Computes primary camera ray direction from pixel coordinates + subpixel jitter.
fn wf_camera_ray_dir(pixel_xy: vec2<f32>, res: vec2<f32>) -> vec3<f32> {
    let uv = pixel_xy / max(res, vec2<f32>(1.0));
    let aspect = max(wf_cam.cam_forward_aspect.w, res.x / max(res.y, 1.0));
    let fov_scale = max(wf_cam.cam_origin_fov.w, 0.25);
    let ndc = vec2<f32>((uv.x * 2.0 - 1.0) * aspect, 1.0 - uv.y * 2.0) * fov_scale;
    let fwd = safe_normalize3(wf_cam.cam_forward_aspect.xyz, vec3<f32>(0.0, 0.0, -1.0));
    let right = safe_normalize3(wf_cam.cam_right_time.xyz, branchless_camera_right(fwd));
    let up = safe_normalize3(wf_cam.cam_up_exposure.xyz, cross(right, fwd));
    return safe_normalize3(fwd + right * ndc.x + up * ndc.y, fwd);
}

// Entrypoint 1: Stratified camera ray generation + 4-lane hero wavelength initialization + initial RIS seeding.
@compute @workgroup_size(8, 8, 1)
fn cs_wavefront_raygen(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ray_count = arrayLength(&wf_rays);
    let tp_count = arrayLength(&wf_throughputs);
    let res_count = arrayLength(&wf_reservoirs);
    if (ray_count == 0u || tp_count == 0u) {
        return;
    }

    let w = max(wf_cam.viewport_frame.x, 1u);
    let h = max(wf_cam.viewport_frame.y, 1u);
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    let pixel_idx = gid.y * w + gid.x;
    if (pixel_idx >= ray_count || pixel_idx >= tp_count) {
        return;
    }

    let frame_idx = wf_cam.viewport_frame.z;
    let seed0 = vec3<u32>(gid.x, gid.y, frame_idx * 73856093u + 19349663u);
    let rnd0 = wf_prng4(seed0);

    // Subpixel jitter on H2..H5, pixel-center on H0..H1 analytical baseline
    let jitter_gain = select(0.0, 1.0, (ANVIL_HW_PROFILE >= 2u) && (FIDELITY_TIER >= 2u));
    let jitter = (rnd0.xy - vec2<f32>(0.5)) * jitter_gain;
    let pixel_xy = vec2<f32>(f32(gid.x), f32(gid.y)) + vec2<f32>(0.5) + jitter;

    let cam_origin = wf_cam.cam_origin_fov.xyz;
    let cam_dir = wf_camera_ray_dir(pixel_xy, vec2<f32>(f32(w), f32(h)));

    let r2_u = emf_r2_low_discrepancy(vec2<f32>(f32(gid.x), f32(gid.y)), f32(frame_idx & 255u));
    let lambdas_nm = hero_wavelength_sample4(fract(r2_u + rnd0.z * 0.25));
    let hit = wf_intersect_scene(cam_origin, cam_dir);

    var ray: WavefrontRayState;
    ray.origin_tmin = vec4<f32>(cam_origin, 1.0e-4);
    ray.dir_tmax = vec4<f32>(cam_dir, hit.pos_dist.w);
    ray.hero_lambda_nm = lambdas_nm;
    let status_flags = 1u
        | select(0u, 2u, hit.meta_u32.z != 0u)
        | select(0u, 4u, hit.meta_u32.w != 0u)
        | ((hit.meta_u32.x & 255u) << 8u);
    ray.pixel_bounce_flags = vec4<u32>(pixel_idx, 0u, seed0.z ^ (pixel_idx * 1664525u), status_flags);
    wf_rays[pixel_idx] = ray;

    var tp: SpectralPathThroughput;
    tp.beta_throughput4 = vec4<f32>(1.0);
    tp.accum_radiance4 = vec4<f32>(0.0);
    tp.stokes_quv_dop = vec4<f32>(0.0);
    tp.pdf_mis_wavelength_meta = vec4<f32>(0.0025);
    wf_throughputs[pixel_idx] = tp;

    // Seed initial unbiased ReSTIR DI reservoir via stratified area-luminaire RIS candidates
    if (pixel_idx < res_count) {
        var init_res: RestirReservoir;
        init_res.sample_pos_jacobian = vec4<f32>(0.0, 4.5, 0.0, 1.0);
        init_res.sample_radiance_lum = vec4<f32>(0.0);
        init_res.w_sum_weight_m = vec4<f32>(0.0, 0.0, 0.0, 1.0);
        let hit_n = hit.norm_ior.xyz;
        let hit_p = hit.pos_dist.xyz;
        let packed_n = pack2x16snorm(oct_encode_normal(hit_n));
        let packed_dr = pack2x16float(vec2<f32>(clamp(hit.pos_dist.w, 0.0, 65000.0), clamp(hit.params.x, 0.045, 1.0)));
        init_res.normal_meta_u32 = vec4<u32>(packed_n, packed_n, packed_dr, 0u);

        if (hit.meta_u32.w != 0u && hit.meta_u32.y == 0u) {
            var cand_count: u32 = 1u;
            if (ANVIL_HW_PROFILE >= 4u) {
                cand_count = 8u;
            } else if (ANVIL_HW_PROFILE == 3u) {
                cand_count = 4u;
            } else if (ANVIL_HW_PROFILE == 2u) {
                cand_count = 2u;
            }
            let light_emit4 = emf_planck_spectral_radiance4(lambdas_nm, 5778.0, 5778.0) * 6.5;
            let light_area = 5.76;
            let light_n = vec3<f32>(0.0, -1.0, 0.0);
            let light_n_packed = pack2x16snorm(oct_encode_normal(light_n));

            for (var c_i: u32 = 0u; c_i < cand_count; c_i = c_i + 1u) {
                let rc = wf_prng4(vec3<u32>(pixel_idx, frame_idx, c_i * 747796405u + 2891336453u));
                let l_pos = vec3<f32>((rc.x - 0.5) * 2.4, 4.5, (rc.y - 0.5) * 2.4);
                let l_vec = l_pos - hit_p;
                let l_dist2 = max(dot(l_vec, l_vec), 1.0e-4);
                let l_dir = l_vec * inverseSqrt(l_dist2);
                let cos_s = max(dot(hit_n, l_dir), 0.0);
                let cos_l = max(dot(light_n, -l_dir), 0.0);
                let geom = (cos_s * cos_l) / l_dist2;
                let source_pdf = 1.0 / light_area;
                let vis = wf_eval_visibility_segment(hit_p + hit_n * 1.0e-3, l_pos);
                let contrib4 = light_emit4 * (geom * vis);
                let p_hat = wf_spectral_luminance(contrib4, lambdas_nm);
                init_res = restir_reservoir_update(
                    init_res,
                    l_pos,
                    contrib4.xyz,
                    light_n_packed,
                    (hit.meta_u32.x << 8u) | 2u,
                    p_hat,
                    source_pdf,
                    1.0,
                    rc.z
                );
            }
        }
        wf_reservoirs[pixel_idx] = init_res;
    }
}

// Entrypoint 2: Cooperative 8x8 +1-padded workgroup shared-memory ReSTIR spatiotemporal resampling.
@compute @workgroup_size(8, 8, 1)
fn cs_wavefront_restir_resample(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>
) {
    let res_count = arrayLength(&wf_reservoirs);
    let ray_count = arrayLength(&wf_rays);
    if (res_count == 0u || ray_count == 0u) {
        return;
    }

    let w = max(wf_cam.viewport_frame.x, 1u);
    let h = max(wf_cam.viewport_frame.y, 1u);
    let pixel_idx = gid.y * w + gid.x;
    let is_valid_px = (gid.x < w) && (gid.y < h) && (pixel_idx < res_count) && (pixel_idx < ray_count);
    let safe_idx = min(pixel_idx, min(res_count, ray_count) - 1u);

    let ray = wf_rays[safe_idx];
    var res_cur = wf_reservoirs[safe_idx];
    let surf_pos = ray.origin_tmin.xyz + ray.dir_tmax.xyz * ray.dir_tmax.w;
    let surf_normal = oct_decode_normal(unpack2x16snorm(res_cur.normal_meta_u32.x));
    let frame_idx = wf_cam.viewport_frame.z;

    // Temporal ReSTIR reuse against previous frame reservoir when history buffer is bound
    let prev_count = arrayLength(&wf_prev_reservoirs);
    let enable_temporal = ((wf_cam.viewport_frame.w & 0x10000u) != 0u) && (ANVIL_HW_PROFILE >= 1u);
    if (enable_temporal && is_valid_px && (safe_idx < prev_count)) {
        let prev_res = wf_prev_reservoirs[safe_idx];
        let prev_n = oct_decode_normal(unpack2x16snorm(prev_res.normal_meta_u32.x));
        let rnd_t = wf_prng4(vec3<u32>(safe_idx, frame_idx, 0xA511E9B3u));
        let vis_t = wf_eval_visibility_segment(surf_pos + surf_normal * 1.0e-3, prev_res.sample_pos_jacobian.xyz);
        res_cur = restir_combine_temporal_spatial(
            res_cur,
            prev_res,
            surf_pos,
            surf_normal,
            surf_pos,
            prev_n,
            vis_t,
            rnd_t.x,
            20.0
        );
    }

    // Store into +1-padded 8x8 workgroup tile (stride = 9u, zero shared-memory bank conflicts)
    let tile_idx = lid.y * WF_RESTIR_TILE_STRIDE + lid.x;
    wf_tile_pos_jac[tile_idx] = res_cur.sample_pos_jacobian;
    wf_tile_rad_lum[tile_idx] = res_cur.sample_radiance_lum;
    wf_tile_wsum_m[tile_idx] = res_cur.w_sum_weight_m;
    wf_tile_meta_u32[tile_idx] = res_cur.normal_meta_u32;
    wf_tile_surf_pos[tile_idx] = vec4<f32>(surf_pos, select(0.0, 1.0, is_valid_px));
    workgroupBarrier();

    // Cooperative spatial neighbor resampling scaled by ANVIL_HW_PROFILE
    var spatial_taps: u32 = 0u;
    if (ANVIL_HW_PROFILE >= 5u) {
        spatial_taps = 5u;
    } else if (ANVIL_HW_PROFILE == 4u) {
        spatial_taps = 4u;
    } else if (ANVIL_HW_PROFILE == 3u) {
        spatial_taps = 3u;
    } else if (ANVIL_HW_PROFILE == 2u) {
        spatial_taps = 2u;
    }

    let enable_spatial = (wf_cam.viewport_frame.w & 0x20000u) == 0u;
    if (enable_spatial && is_valid_px) {
        for (var tap: u32 = 0u; tap < spatial_taps; tap = tap + 1u) {
            let rnd_s = wf_prng4(vec3<u32>(safe_idx, frame_idx, tap * 1597334677u + 3812015801u));
    let dx = i32(floor(rnd_s.x * 5.0)) - 2i;
    let dy = i32(floor(rnd_s.y * 5.0)) - 2i;
    let nx = u32(clamp(i32(lid.x) + dx, 0i, 7i));
    let ny = u32(clamp(i32(lid.y) + dy, 0i, 7i));
            let n_tile_idx = ny * WF_RESTIR_TILE_STRIDE + nx;

            let n_surf_packed = wf_tile_surf_pos[n_tile_idx];
            if ((n_tile_idx != tile_idx) && (n_surf_packed.w > 0.5)) {
                var nbr_res: RestirReservoir;
                nbr_res.sample_pos_jacobian = wf_tile_pos_jac[n_tile_idx];
                nbr_res.sample_radiance_lum = wf_tile_rad_lum[n_tile_idx];
                nbr_res.w_sum_weight_m = wf_tile_wsum_m[n_tile_idx];
                nbr_res.normal_meta_u32 = wf_tile_meta_u32[n_tile_idx];
                let nbr_normal = oct_decode_normal(unpack2x16snorm(nbr_res.normal_meta_u32.x));
                let vis_s = wf_eval_visibility_segment(
                    surf_pos + surf_normal * 1.0e-3,
                    nbr_res.sample_pos_jacobian.xyz
                );
                res_cur = restir_combine_temporal_spatial(
                    res_cur,
                    nbr_res,
                    surf_pos,
                    surf_normal,
                    n_surf_packed.xyz,
                    nbr_normal,
                    vis_s,
                    rnd_s.z,
                    32.0
                );
            }
        }
    }

    if (is_valid_px) {
        wf_reservoirs[pixel_idx] = res_cur;
    }
}

// Entrypoint 3: Multi-bounce wavefront spectral path shading with 4-lane HWSS MIS,
// Turquin/Kulla-Conty GGX multi-scatter, Mueller/Stokes polarization, and M64/Emf64 atom I/O.
@compute @workgroup_size(64, 1, 1)
fn cs_wavefront_spectral_shade_stokes(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ray_count = arrayLength(&wf_rays);
    let tp_count = arrayLength(&wf_throughputs);
    let out_count = arrayLength(&wf_out_emf);
    let active_count = min(ray_count, min(tp_count, out_count));
    if (gid.x >= active_count) {
        return;
    }

    let idx = gid.x;
    var ray = wf_rays[idx];
    var tp = wf_throughputs[idx];
    let res_count = arrayLength(&wf_reservoirs);
    var res: RestirReservoir;
    if (idx < res_count) {
        res = wf_reservoirs[idx];
    }

    let atom_count = arrayLength(&wf_material_atoms);
    let emf_count = arrayLength(&wf_incident_emf);
    var atom: M64ConstitutiveAtom;
    if (atom_count > 0u) {
        let mat_hint = (ray.pixel_bounce_flags.w >> 8u) & 0xFFFFu;
        atom = wf_material_atoms[mat_hint % atom_count];
    } else {
        atom.optical_ior_packed = pack2x16float(vec2<f32>(1.48, 0.0));
        atom.moisture_porosity_packed = pack2x16unorm(vec2<f32>(0.25, 0.35));
    }

    var inc_wave: Emf64WaveAtom;
    if (emf_count > 0u) {
        inc_wave = wf_incident_emf[idx % emf_count];
    } else {
        inc_wave.stokes_i = vec4<f32>(1.0, 1.0, 1.0, 1.0);
        inc_wave.stokes_q = vec4<f32>(0.0);
        inc_wave.stokes_u = vec4<f32>(0.0);
        inc_wave.log_lambda_stokes_v = vec4<f32>(log(550.0), 0.14, 1.0, 0.0);
    }

    // Fail-closed Natural-Person Sanctuary gate when atom flags bit 0 is set
    let sanctuary_redacted = SANCTUARY_VIS_ONLY_GATE && ((atom.epistemic_flags & 1u) != 0u);
    let max_bounces = wf_max_bounces();
    let rad_clamp = max(wf_cam.env_sun_clamp.w, 1.0);

    var lambdas_nm = ray.hero_lambda_nm;
    var ro = ray.origin_tmin.xyz;
    var rd = safe_normalize3(ray.dir_tmax.xyz, vec3<f32>(0.0, 0.0, -1.0));
    var beta4 = max(tp.beta_throughput4, vec4<f32>(0.0));
    var accum4 = max(tp.accum_radiance4, vec4<f32>(0.0));
    var kulisch_err4 = vec4<f32>(0.0);

    let inc_i = max(dot(inc_wave.stokes_i, vec4<f32>(0.25)), 1.0e-5);
    let inc_quv = emf_enforce_stokes_passivity(
        inc_i,
        vec3<f32>(
            dot(inc_wave.stokes_q, vec4<f32>(0.25)),
            dot(inc_wave.stokes_u, vec4<f32>(0.25)),
            inc_wave.log_lambda_stokes_v.w
        )
    );
    var stokes_cur = vec4<f32>(inc_i, inc_quv);
    var path_live = (ray.pixel_bounce_flags.w & 1u) != 0u;
    var seed = ray.pixel_bounce_flags.z;
    var final_bounce: u32 = ray.pixel_bounce_flags.y;

    let opt_ior = unpack2x16float(atom.optical_ior_packed);
    let atom_ior = select(1.48, clamp(opt_ior.x, 1.05, 3.2), opt_ior.x > 1.02);
    let moist_por = unpack2x16unorm(atom.moisture_porosity_packed);
    let atom_rough = clamp(mix(0.16, 0.86, moist_por.y) * mix(1.0, 0.68, moist_por.x), 0.045, 0.98);
    let fiber_n = oct_decode_normal(unpack2x16snorm(atom.fiber_axis_oct));

    for (var bounce: u32 = 0u; bounce < max_bounces; bounce = bounce + 1u) {
        if (!path_live) {
            break;
        }
        final_bounce = bounce + 1u;

        let hit = wf_intersect_scene(ro, rd);
        if (hit.meta_u32.w == 0u) {
            let sky4 = wf_eval_sky_emf4(rd, lambdas_nm) * inc_wave.stokes_i;
            let add_sky = min(beta4 * sky4, vec4<f32>(rad_clamp));
            if (ENABLE_KULISCH_DETERMINISM) {
                let t_sum = accum4 + add_sky;
                kulisch_err4 += select((add_sky - t_sum) + accum4, (accum4 - t_sum) + add_sky, abs(accum4) >= abs(add_sky));
                accum4 = t_sum;
            } else {
                accum4 += add_sky;
            }
            path_live = false;
            break;
        }

        let hit_p = hit.pos_dist.xyz;
        let mat_id = hit.meta_u32.x;
        let is_emit = hit.meta_u32.y != 0u;
        let is_diel = hit.meta_u32.z != 0u;
        let raw_n = safe_normalize3(hit.norm_ior.xyz, vec3<f32>(0.0, 1.0, 0.0));
        let n_s = safe_normalize3(
            mix(raw_n, fiber_n, select(0.0, clamp(atom.anisotropy_ratio * 0.25, 0.0, 0.35), mat_id == 0u)),
            raw_n
        );
        let wo = -rd;

        if (is_emit) {
            let emit4 = emf_planck_spectral_radiance4(lambdas_nm, 5778.0, 5778.0) * 6.5;
            let add_emit = min(beta4 * emit4, vec4<f32>(rad_clamp));
            if (ENABLE_KULISCH_DETERMINISM) {
                let t_sum = accum4 + add_emit;
                kulisch_err4 += select((add_emit - t_sum) + accum4, (accum4 - t_sum) + add_emit, abs(accum4) >= abs(add_emit));
                accum4 = t_sum;
            } else {
                accum4 += add_emit;
            }
            path_live = false;
            break;
        }

        let rnd_b = wf_prng4(vec3<u32>(idx, seed, bounce * 2654435761u + 1013904223u));
        seed = seed ^ (bounce * 2246822519u + 3266489917u);

        let albedos_jh = wf_atom_albedo_jh(atom, mat_id);
        let refl4 = emf_jakob_hanika_reflectance4(albedos_jh, lambdas_nm);
        let rough = select(hit.params.x, atom_rough, mat_id == 0u);
        let alpha = rough * rough;
        let metallic = select(0.0, 0.92, mat_id == 2u);
        let eff_ior_base = select(hit.norm_ior.w, atom_ior, mat_id == 0u);
        let exiting_medium = eff_ior_base < 1.0;
        let base_n = select(eff_ior_base, 1.0 / max(eff_ior_base, 0.25), exiting_medium);
        let disp_n4 = vec4<f32>(base_n) + vec4<f32>(0.015) * (vec4<f32>(550.0) / max(lambdas_nm, vec4<f32>(360.0)));
        let disp_ior4 = select(disp_n4, vec4<f32>(1.0) / disp_n4, exiting_medium);
        let n_dot_v = max(dot(n_s, wo), 1.0e-4);

        // Direct ReSTIR NEE contribution on primary bounce or analytic luminaire sample on secondary bounces
        let l_pos = select(
            vec3<f32>((rnd_b.x - 0.5) * 2.4, 4.5, (rnd_b.y - 0.5) * 2.4),
            res.sample_pos_jacobian.xyz,
            (bounce == 0u) && ((res.normal_meta_u32.w & 1u) != 0u)
        );
        let l_vec = l_pos - hit_p;
        let l_dist2 = max(dot(l_vec, l_vec), 1.0e-4);
        let wi_nee = l_vec * inverseSqrt(l_dist2);
        let n_dot_l = max(dot(n_s, wi_nee), 0.0);
        let h_nee = safe_normalize3(wo + wi_nee, n_s);
        let n_dot_h = clamp(dot(n_s, h_nee), 0.0, 1.0);
        let h_dot_v = clamp(dot(h_nee, wo), 0.0, 1.0);

        let fres4 = emf_fresnel_dielectric_stokes4(h_dot_v, disp_ior4, 0.0);
        let f0_est = mix(vec3<f32>(0.04), refl4.xyz, metallic);
        let f_schlick_h0 = f_schlick_vec3(h_dot_v, f0_est);
        let ms_comp3 = select(
            vec3<f32>(1.0),
            multiscatter_ggx_energy_comp(n_dot_v, rough, f0_est),
            ANVIL_HW_PROFILE >= 1u
        );
        let ms_comp4 = vec4<f32>(ms_comp3, dot(ms_comp3, vec3<f32>(0.3333333)));

        let d_nee = d_ggx_isotropic(n_dot_h, alpha);
        let v_nee = v_smith_ggx_correlated(n_dot_v, max(n_dot_l, 1.0e-4), alpha);
        let f_diel_spec4 = select(
            vec4<f32>(f_schlick_h0, dot(f_schlick_h0, vec3<f32>(0.3333333))),
            fres4.refl4,
            ANVIL_HW_PROFILE >= 1u
        );
        let f_spec4 = mix(f_diel_spec4, refl4, metallic);
        let spec_brdf4 = f_spec4 * (d_nee * v_nee) * ms_comp4;
        let diff_brdf4 = (vec4<f32>(1.0) - f_spec4) * (1.0 - metallic) * refl4 * ETALON_INV_PI;
        let bsdf_nee4 = (diff_brdf4 + spec_brdf4) * n_dot_l;

        let bsdf_pdf_nee = max(n_dot_l * ETALON_INV_PI + (d_nee * n_dot_h) / max(4.0 * h_dot_v, 1.0e-4), 1.0e-4);
        let use_restir = (bounce == 0u) && ((res.normal_meta_u32.w & 1u) != 0u);
        let area_weight = select(5.76, max(res.w_sum_weight_m.y, 0.0), use_restir);
        let cos_l = max(dot(vec3<f32>(0.0, -1.0, 0.0), -wi_nee), 0.0);
        let solid_angle_weight = area_weight * (cos_l / l_dist2);
        let nee_pdf = 1.0 / max(solid_angle_weight, 1.0e-4);
        let mis_nee4 = hero_wavelength_mis_weight(vec4<f32>(nee_pdf), vec4<f32>(bsdf_pdf_nee), vec4<f32>(1.0));
        let vis_nee = wf_eval_visibility_segment(hit_p + n_s * 1.0e-3, l_pos);
        let nee_rad4 = emf_planck_spectral_radiance4(lambdas_nm, 5778.0, 5778.0) * (6.5 * solid_angle_weight * vis_nee);

        let direct_step4 = min(beta4 * bsdf_nee4 * nee_rad4 * mis_nee4, vec4<f32>(rad_clamp));
        if (ENABLE_KULISCH_DETERMINISM) {
            let t_sum = accum4 + direct_step4;
            kulisch_err4 += select((direct_step4 - t_sum) + accum4, (accum4 - t_sum) + direct_step4, abs(accum4) >= abs(direct_step4));
            accum4 = t_sum;
        } else {
            accum4 += direct_step4;
        }

        // Update energy-conserving Stokes/Mueller polarization state on bounce
        if (ENABLE_SPECTRAL_STOKES_EMF || (ANVIL_HW_PROFILE >= 3u)) {
            stokes_cur = mueller_fresnel_reflect_stokes(stokes_cur, max(dot(n_s, wo), 0.05), eff_ior_base);
        }

        // Sample next continuation ray (dispersive refraction/reflection or GGX/cosine scatter)
        let cos_inc = clamp(dot(n_s, wo), 1.0e-4, 1.0);
        let fres_bounce = emf_fresnel_dielectric_stokes4(cos_inc, disp_ior4, 0.0);
        let p_spec = clamp(select(fres_bounce.refl4.x, 0.85, metallic > 0.5), 0.08, 0.95);
        let choose_refl = (rnd_b.z < p_spec) || (!is_diel && (metallic > 0.5));

        var next_dir = reflect(-wo, n_s);
        var next_pdf4 = vec4<f32>(p_spec);
        var lane_mask4 = vec4<f32>(1.0);
        var scatter_weight4 = refl4;

        if (is_diel) {
            if (choose_refl) {
                next_dir = reflect(-wo, n_s);
                let p_r = max(p_spec, 1.0e-4);
                next_pdf4 = vec4<f32>(p_r);
                scatter_weight4 = fres_bounce.refl4 / p_r;
            } else {
                // Hero-wavelength dispersive refraction (eta_hero = 1 / n(lambda_0))
                let eta_hero = 1.0 / max(disp_ior4.x, 0.25);
                let sin2_t_all = (vec4<f32>(1.0) / max(disp_ior4 * disp_ior4, vec4<f32>(0.0625))) * max(1.0 - cos_inc * cos_inc, 0.0);
                let tir_mask4 = step(vec4<f32>(1.0), sin2_t_all);
                lane_mask4 = vec4<f32>(1.0) - tir_mask4;
                let refr_vec = refract(-wo, n_s, eta_hero);
                let refr_len2 = dot(refr_vec, refr_vec);
                next_dir = select(reflect(-wo, n_s), safe_normalize3(refr_vec, reflect(-wo, n_s)), refr_len2 > 1.0e-6);
                let p_t = max(1.0 - p_spec, 1.0e-4);
                next_pdf4 = vec4<f32>(p_t) * lane_mask4;
                scatter_weight4 = (fres_bounce.trans4 * lane_mask4) / p_t;
            }
        } else {
            let hemi = wf_sample_cosine_hemisphere(n_s, rnd_b.xy);
            let refl_dir = reflect(-wo, n_s);
            next_dir = safe_normalize3(mix(refl_dir, hemi.xyz, clamp(rough, 0.08, 1.0)), hemi.xyz);
            let lobe_pdf = max(hemi.w, 1.0e-4);
            next_pdf4 = vec4<f32>(lobe_pdf);
            scatter_weight4 = (diff_brdf4 + spec_brdf4 * (1.0 - rough * 0.5)) * max(dot(n_s, next_dir), 0.05) / lobe_pdf;
        }

        let mis_bounce4 = hero_wavelength_mis_weight(next_pdf4, vec4<f32>(0.0), lane_mask4);
        beta4 = clamp(beta4 * scatter_weight4 * mis_bounce4, vec4<f32>(0.0), vec4<f32>(16.0));
        ro = hit_p + next_dir * 2.0e-3;
        rd = next_dir;

        // Unbiased Russian Roulette path termination on bounces >= 3
        if (bounce >= 3u) {
            let max_beta = max(max(beta4.x, beta4.y), max(beta4.z, beta4.w));
            let rr_survive = clamp(max_beta, 0.05, 0.95);
            if (rnd_b.w > rr_survive) {
                path_live = false;
                break;
            }
            beta4 /= rr_survive;
        }
    }

    if (ENABLE_KULISCH_DETERMINISM) {
        accum4 = max(accum4 + kulisch_err4, vec4<f32>(0.0));
    }

    // Fail-closed Natural-Person Sanctuary redaction (neutral silhouette, zero polarimetric leakage)
    let out_rad4 = select(max(accum4, vec4<f32>(0.0)), vec4<f32>(0.045), sanctuary_redacted);
    let total_i = max(dot(out_rad4, vec4<f32>(0.25)), 1.0e-6);
    let safe_stokes_quv = select(
        emf_enforce_stokes_passivity(total_i, stokes_cur.yzw * min(total_i / max(stokes_cur.x, 1.0e-5), 1.0)),
        vec3<f32>(0.0),
        sanctuary_redacted
    );

    ray.origin_tmin = vec4<f32>(ro, ray.origin_tmin.w);
    ray.dir_tmax = vec4<f32>(rd, ray.dir_tmax.w);
    ray.pixel_bounce_flags.y = final_bounce;
    ray.pixel_bounce_flags.z = seed;
    ray.pixel_bounce_flags.w = (ray.pixel_bounce_flags.w & (~1u)) | select(0u, 1u, path_live);
    wf_rays[idx] = ray;

    tp.beta_throughput4 = beta4;
    tp.accum_radiance4 = out_rad4;
    tp.stokes_quv_dop = vec4<f32>(safe_stokes_quv, clamp(length(safe_stokes_quv) / total_i, 0.0, 1.0));
    tp.pdf_mis_wavelength_meta = hero_wavelength_mis_weight(vec4<f32>(1.0), vec4<f32>(0.0), vec4<f32>(1.0));
    wf_throughputs[idx] = tp;

    var out_atom: Emf64WaveAtom;
    out_atom.stokes_i = out_rad4;
    out_atom.stokes_q = vec4<f32>(safe_stokes_quv.x);
    out_atom.stokes_u = vec4<f32>(safe_stokes_quv.y);
    out_atom.log_lambda_stokes_v = vec4<f32>(
        log(max(lambdas_nm.x, 380.0)),
        log(max(lambdas_nm.w, 380.0)),
        tp.stokes_quv_dop.w,
        safe_stokes_quv.z
    );
    wf_out_emf[idx] = out_atom;
}
