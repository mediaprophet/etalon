// Copyright (c) 2026 Timothy Charles Holborn. Licensed under CC BY-NC-ND 4.0
//
// Tier-3 4D Differential I/P/B temporal_warp, Hamiltonian phase-space
// symplectic kinematics (EI ~ r^4 splines), 4D light fields / plenoptic volumes,
// coupled .emf + acoustic .qac FDTD / Doppler wave propagation, and unified
// hero-wavelength spectral + Stokes polarization transport.
// Pure ASCII WGSL library compatible with prism ValidationFlags::all().

const SS4D_PI: f32 = 3.14159265359;
const SS4D_TAU: f32 = 6.28318530718;
const SS4D_POW_EPS: f32 = 1.0e-6;
const SS4D_DENOM_EPS: f32 = 1.0e-6;
const SS4D_NORM_SQ_EPS: f32 = 1.0e-12;

const I_FRAME: u32 = 0u;
const P_FRAME: u32 = 1u;
const B_FRAME: u32 = 2u;

const SS4D_LAMBDA_MIN_NM: f32 = 380.0;
const SS4D_LAMBDA_MAX_NM: f32 = 780.0;
const SS4D_LAMBDA_SPAN_NM: f32 = 400.0;

alias StokesVec = vec4<f32>;

// ---------------------------------------------------------------------------
// Section 0: Safe scalar & vector guards (zero NaN, safe pow/sqrt/div)
// ---------------------------------------------------------------------------

fn ss4d_safe_div(num: f32, den: f32, eps: f32) -> f32 {
    let e = max(eps, SS4D_DENOM_EPS);
    let sign_den = select(-1.0, 1.0, den >= 0.0);
    return num / (sign_den * max(abs(den), e));
}

fn ss4d_safe_sqrt(val: f32) -> f32 {
    return sqrt(max(val, 0.0));
}

fn ss4d_safe_pow(base: f32, exponent: f32) -> f32 {
    return pow(max(base, SS4D_POW_EPS), exponent);
}

fn ss4d_safe_normalize3(v_in: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let len_sq = dot(v_in, v_in);
    if (len_sq <= SS4D_NORM_SQ_EPS) {
        return fallback;
    }
    return v_in * inverseSqrt(len_sq);
}

fn ss4d_wrap01(val: f32) -> f32 {
    return val - floor(val);
}

// ---------------------------------------------------------------------------
// Section 1: 4D Differential I/P/B Temporal Warp
// ---------------------------------------------------------------------------

struct Tw4dIpbResult {
    color: vec3<f32>,
    history_weight: f32,
    disocclusion: f32,
    frame_kind: u32,
};

fn tw4d_reproject_uv(uv: vec2<f32>, motion_vec: vec2<f32>) -> vec2<f32> {
    return uv - motion_vec;
}

fn tw4d_uv_in_bounds(uv: vec2<f32>) -> bool {
    return uv.x >= 0.0 && uv.x <= 1.0 && uv.y >= 0.0 && uv.y <= 1.0;
}

fn tw4d_depth_consistency(curr_depth: f32, reproj_depth: f32, rel_threshold: f32) -> f32 {
    let finite = (curr_depth == curr_depth) && (abs(curr_depth) <= 1.0e30)
        && (reproj_depth == reproj_depth) && (abs(reproj_depth) <= 1.0e30)
        && (rel_threshold == rel_threshold) && (abs(rel_threshold) <= 1.0e30);
    if (!finite) {
        return 0.0;
    }
    let scale = max(max(abs(curr_depth), abs(reproj_depth)), SS4D_DENOM_EPS);
    let rel_err = abs(curr_depth - reproj_depth) / scale;
    let thresh = max(rel_threshold, SS4D_DENOM_EPS);
    return clamp(1.0 - smoothstep(0.5 * thresh, thresh, rel_err), 0.0, 1.0);
}

fn tw4d_classify_ipb(
    depth_err_prev: f32,
    depth_err_next: f32,
    motion_len: f32,
    scene_cut_thresh: f32,
    bidir_enabled: bool,
) -> u32 {
    let cut = max(scene_cut_thresh, SS4D_DENOM_EPS);
    if (depth_err_prev >= cut || motion_len >= 0.5) {
        return I_FRAME;
    }
    if (bidir_enabled && depth_err_next < cut) {
        return B_FRAME;
    }
    return P_FRAME;
}

fn tw4d_eval_ipb_blend(
    frame_kind: u32,
    curr_color: vec3<f32>,
    prev_color: vec3<f32>,
    next_color: vec3<f32>,
    curr_depth: f32,
    prev_depth: f32,
    next_depth: f32,
    prev_uv_valid: bool,
    next_uv_valid: bool,
    depth_rel_thresh: f32,
    b_temporal_alpha: f32,
    p_history_weight: f32,
) -> Tw4dIpbResult {
    let safe_curr = max(curr_color, vec3<f32>(0.0));
    if (frame_kind == I_FRAME) {
        return Tw4dIpbResult(safe_curr, 0.0, 0.0, I_FRAME);
    }

    let c_prev = select(0.0, tw4d_depth_consistency(curr_depth, prev_depth, depth_rel_thresh), prev_uv_valid);
    let safe_prev = max(prev_color, vec3<f32>(0.0));

    if (frame_kind == P_FRAME) {
        let w_hist = clamp(p_history_weight, 0.0, 0.98) * c_prev;
        let blended = mix(safe_curr, safe_prev, w_hist);
        return Tw4dIpbResult(blended, w_hist, clamp(1.0 - c_prev, 0.0, 1.0), P_FRAME);
    }

    // B_FRAME bidirectional reprojection and occlusion-aware blend
    let c_next = select(0.0, tw4d_depth_consistency(curr_depth, next_depth, depth_rel_thresh), next_uv_valid);
    let safe_next = max(next_color, vec3<f32>(0.0));
    let alpha = clamp(b_temporal_alpha, 0.0, 1.0);
    let raw_w_prev = (1.0 - alpha) * c_prev;
    let raw_w_next = alpha * c_next;
    let w_sum = raw_w_prev + raw_w_next;

    if (w_sum <= SS4D_DENOM_EPS) {
        return Tw4dIpbResult(safe_curr, 0.0, 1.0, B_FRAME);
    }

    let bidir_color = (safe_prev * raw_w_prev + safe_next * raw_w_next) / w_sum;
    let conf = max(c_prev, c_next);
    let w_hist = clamp(p_history_weight, 0.0, 0.98) * conf;
    let blended = mix(safe_curr, bidir_color, w_hist);
    return Tw4dIpbResult(blended, w_hist, clamp(1.0 - conf, 0.0, 1.0), B_FRAME);
}

fn tw4d_beer_lambert_transmittance(sigma_t: vec3<f32>, distance_m: f32) -> vec3<f32> {
    let dist = max(distance_m, 0.0);
    let sigma = max(sigma_t, vec3<f32>(0.0));
    return exp(-sigma * dist);
}

// ---------------------------------------------------------------------------
// Section 2: Hamiltonian Phase-Space Symplectic Kinematics (EI ~ r^4 splines)
// ---------------------------------------------------------------------------

struct HamPhaseState {
    q: f32,
    p: f32,
};

struct HamPhaseState3 {
    q: vec3<f32>,
    p: vec3<f32>,
};

// Circular-section flexural rigidity EI = E * (pi / 4) * r^4.
fn ham_flexural_rigidity_ei(youngs_modulus_pa: f32, radius_m: f32) -> f32 {
    let e_mod = max(youngs_modulus_pa, 0.0);
    let r = max(radius_m, 0.0);
    let r2 = r * r;
    return e_mod * (SS4D_PI * 0.25) * r2 * r2;
}

// Equivalent cantilever segment bending stiffness k = 3 * EI / L^3.
fn ham_spline_stiffness_k(youngs_modulus_pa: f32, radius_m: f32, seg_len_m: f32) -> f32 {
    let ei = ham_flexural_rigidity_ei(youngs_modulus_pa, radius_m);
    let len_safe = max(seg_len_m, SS4D_DENOM_EPS);
    let l3 = max(len_safe * len_safe * len_safe, SS4D_DENOM_EPS);
    return 3.0 * ei / l3;
}

fn ham_harmonic_energy(q: f32, p: f32, mass: f32, stiffness: f32) -> f32 {
    let m_safe = max(mass, SS4D_DENOM_EPS);
    let k_safe = max(stiffness, 0.0);
    return 0.5 * (p * p) / m_safe + 0.5 * k_safe * (q * q);
}

// Symplectic Stormer-Verlet (Kick-Drift-Kick) step preserving phase-space area.
fn ham_stormer_verlet_step(
    q: f32,
    p: f32,
    mass: f32,
    stiffness: f32,
    dt: f32,
) -> HamPhaseState {
    let m_safe = max(mass, SS4D_DENOM_EPS);
    let k_safe = max(stiffness, 0.0);
    let p_half = p - 0.5 * dt * k_safe * q;
    let q_next = q + dt * (p_half / m_safe);
    let p_next = p_half - 0.5 * dt * k_safe * q_next;
    return HamPhaseState(q_next, p_next);
}

fn ham_stormer_verlet_step3(
    q: vec3<f32>,
    p: vec3<f32>,
    mass: f32,
    stiffness: f32,
    dt: f32,
) -> HamPhaseState3 {
    let sx = ham_stormer_verlet_step(q.x, p.x, mass, stiffness, dt);
    let sy = ham_stormer_verlet_step(q.y, p.y, mass, stiffness, dt);
    let sz = ham_stormer_verlet_step(q.z, p.z, mass, stiffness, dt);
    return HamPhaseState3(vec3<f32>(sx.q, sy.q, sz.q), vec3<f32>(sx.p, sy.p, sz.p));
}

fn ham_cubic_hermite_eval(
    p0: vec3<f32>,
    m0: vec3<f32>,
    p1: vec3<f32>,
    m1: vec3<f32>,
    u_param: f32,
) -> vec3<f32> {
    let u = clamp(u_param, 0.0, 1.0);
    let u2 = u * u;
    let u3 = u2 * u;
    let h00 = 2.0 * u3 - 3.0 * u2 + 1.0;
    let h10 = u3 - 2.0 * u2 + u;
    let h01 = -2.0 * u3 + 3.0 * u2;
    let h11 = u3 - u2;
    return p0 * h00 + m0 * h10 + p1 * h01 + m1 * h11;
}

// ---------------------------------------------------------------------------
// Section 3: 4D Light Field / Plenoptic Volume (Two-Plane u, v, s, t)
// ---------------------------------------------------------------------------

struct PlenopticSliceSt {
    s0t0: vec4<f32>,
    s1t0: vec4<f32>,
    s0t1: vec4<f32>,
    s1t1: vec4<f32>,
};

struct PlenopticCell4d {
    u0v0: PlenopticSliceSt,
    u1v0: PlenopticSliceSt,
    u0v1: PlenopticSliceSt,
    u1v1: PlenopticSliceSt,
};

fn plenoptic_param_two_plane(
    ray_origin: vec3<f32>,
    ray_dir: vec3<f32>,
    z_uv: f32,
    z_st: f32,
    uv_bounds: vec4<f32>,
    st_bounds: vec4<f32>,
) -> vec4<f32> {
    let dir_n = ss4d_safe_normalize3(ray_dir, vec3<f32>(0.0, 0.0, 1.0));
    let t_uv = ss4d_safe_div(z_uv - ray_origin.z, dir_n.z, SS4D_DENOM_EPS);
    let t_st = ss4d_safe_div(z_st - ray_origin.z, dir_n.z, SS4D_DENOM_EPS);
    let p_uv = ray_origin.xy + dir_n.xy * t_uv;
    let p_st = ray_origin.xy + dir_n.xy * t_st;
    let u = ss4d_safe_div(p_uv.x - uv_bounds.x, uv_bounds.y - uv_bounds.x, SS4D_DENOM_EPS);
    let v = ss4d_safe_div(p_uv.y - uv_bounds.z, uv_bounds.w - uv_bounds.z, SS4D_DENOM_EPS);
    let s = ss4d_safe_div(p_st.x - st_bounds.x, st_bounds.y - st_bounds.x, SS4D_DENOM_EPS);
    let t = ss4d_safe_div(p_st.y - st_bounds.z, st_bounds.w - st_bounds.z, SS4D_DENOM_EPS);
    return clamp(vec4<f32>(u, v, s, t), vec4<f32>(0.0), vec4<f32>(1.0));
}

fn plenoptic_refocus_uvst(coord: vec4<f32>, focus_alpha: f32) -> vec4<f32> {
    let inv_alpha = ss4d_safe_div(1.0, focus_alpha, SS4D_DENOM_EPS);
    let s_new = coord.x + (coord.z - coord.x) * inv_alpha;
    let t_new = coord.y + (coord.w - coord.y) * inv_alpha;
    return clamp(vec4<f32>(coord.x, coord.y, s_new, t_new), vec4<f32>(0.0), vec4<f32>(1.0));
}

fn plenoptic_interp_bilinear(
    c00: vec4<f32>,
    c10: vec4<f32>,
    c01: vec4<f32>,
    c11: vec4<f32>,
    fx: f32,
    fy: f32,
) -> vec4<f32> {
    let lo = mix(c00, c10, fx);
    let hi = mix(c01, c11, fx);
    return mix(lo, hi, fy);
}

// Quadrilinear (16-tap) interpolation across (u, v, s, t) in [0, 1]^4.
fn plenoptic_eval_4d(frac_uvst: vec4<f32>, cell: PlenopticCell4d) -> vec4<f32> {
    let f = clamp(frac_uvst, vec4<f32>(0.0), vec4<f32>(1.0));
    let b00 = plenoptic_interp_bilinear(cell.u0v0.s0t0, cell.u0v0.s1t0, cell.u0v0.s0t1, cell.u0v0.s1t1, f.z, f.w);
    let b10 = plenoptic_interp_bilinear(cell.u1v0.s0t0, cell.u1v0.s1t0, cell.u1v0.s0t1, cell.u1v0.s1t1, f.z, f.w);
    let b01 = plenoptic_interp_bilinear(cell.u0v1.s0t0, cell.u0v1.s1t0, cell.u0v1.s0t1, cell.u0v1.s1t1, f.z, f.w);
    let b11 = plenoptic_interp_bilinear(cell.u1v1.s0t0, cell.u1v1.s1t0, cell.u1v1.s0t1, cell.u1v1.s1t1, f.z, f.w);
    return plenoptic_interp_bilinear(b00, b10, b01, b11, f.x, f.y);
}

// ---------------------------------------------------------------------------
// Section 4: Coupled .emf + Acoustic .qac FDTD & Doppler Wave Propagation
// ---------------------------------------------------------------------------

struct FdtdCell {
    pressure: f32,
    vel: vec3<f32>,
};

struct FdtdParams {
    c_sound: f32,
    rho_air: f32,
    dt_s: f32,
    dx_m: f32,
    damping: f32,
    wind_vel: vec3<f32>,
};

// For wind-advected stencils, pass c_max >= c_sound + length(wind_vel).
fn fdtd_cfl_number(c_max: f32, dt_s: f32, dx_m: f32, dims: f32) -> f32 {
    let dim_scale = ss4d_safe_sqrt(max(dims, 1.0));
    return max(c_max, 0.0) * max(dt_s, 0.0) * dim_scale / max(dx_m, SS4D_DENOM_EPS);
}

fn fdtd_cfl_is_stable(c_max: f32, dt_s: f32, dx_m: f32, dims: f32) -> bool {
    let valid = (dx_m > 0.0) && (abs(dx_m) <= 1.0e30)
        && (dims >= 1.0) && (abs(dims) <= 1.0e30)
        && (c_max >= 0.0) && (abs(c_max) <= 1.0e30)
        && (dt_s >= 0.0) && (abs(dt_s) <= 1.0e30);
    if (!valid) {
        return false;
    }
    return fdtd_cfl_number(c_max, dt_s, dx_m, dims) <= 1.0;
}

// 1-step staggered Yee FDTD leapfrog stencil update for pressure and velocity.
fn fdtd_update_pressure_vel(
    p_curr: f32,
    v_curr: vec3<f32>,
    p_px: f32,
    p_py: f32,
    p_pz: f32,
    v_mx: f32,
    v_my: f32,
    v_mz: f32,
    params: FdtdParams,
) -> FdtdCell {
    let dx_safe = max(params.dx_m, SS4D_DENOM_EPS);
    let inv_dx = 1.0 / dx_safe;
    let rho_safe = max(params.rho_air, SS4D_DENOM_EPS);
    let c_safe = max(params.c_sound, 0.0);
    let dt_safe = max(params.dt_s, 0.0);
    let damp = clamp(params.damping, 0.0, 1.0);

    let grad_p = vec3<f32>(p_px - p_curr, p_py - p_curr, p_pz - p_curr) * inv_dx;
    let v_next = (v_curr - (dt_safe / rho_safe) * grad_p) * damp;

    let div_v = ((v_next.x - v_mx) + (v_next.y - v_my) + (v_next.z - v_mz)) * inv_dx;
    let adv_p = dot(params.wind_vel, grad_p);
    let bulk_mod = rho_safe * c_safe * c_safe;
    let p_next = (p_curr - dt_safe * (bulk_mod * div_v + adv_p)) * damp;
    return FdtdCell(p_next, v_next);
}

fn acoustic_effective_sound_speed(c_sound: f32, wind_vel: vec3<f32>, ray_dir: vec3<f32>) -> f32 {
    let dir_n = ss4d_safe_normalize3(ray_dir, vec3<f32>(1.0, 0.0, 0.0));
    return c_sound + dot(wind_vel, dir_n);
}

// Classical wind-advected Doppler shift: v_obs, v_src > 0 approach each other.
// Fails closed (returns 0.0) when c_eff <= 0 or source reaches/exceeds Mach 1.
fn acoustic_doppler_shift_hz(
    f_src: f32,
    c_sound: f32,
    wind_vel: vec3<f32>,
    ray_dir: vec3<f32>,
    v_obs: f32,
    v_src: f32,
) -> f32 {
    if (!(c_sound > 0.0) || !(abs(c_sound) <= 1.0e20)) {
        return 0.0;
    }
    let c_eff = acoustic_effective_sound_speed(c_sound, wind_vel, ray_dir);
    let denom = c_eff - v_src;
    if (c_eff <= SS4D_DENOM_EPS || denom <= SS4D_DENOM_EPS) {
        return 0.0;
    }
    let numer = max(c_eff + v_obs, 0.0);
    return max(f_src, 0.0) * (numer / denom);
}

// Photoacoustic + electrostrictive coupling term driving .qac from .emf field.
fn fdtd_emf_acoustic_source(
    e_field_sq: f32,
    electrostriction_coeff: f32,
    gruneisen_gamma: f32,
    absorbed_power_w_m3: f32,
    dt_s: f32,
) -> f32 {
    let p_es = max(electrostriction_coeff, 0.0) * max(e_field_sq, 0.0);
    let p_pa = max(gruneisen_gamma, 0.0) * max(absorbed_power_w_m3, 0.0) * max(dt_s, 0.0);
    return p_es + p_pa;
}

// ---------------------------------------------------------------------------
// Section 5: Unified Hero-Wavelength Spectral + Stokes Polarization Transport
// ---------------------------------------------------------------------------

struct MuellerMatrix {
    cols: mat4x4<f32>,
};

fn mueller_from_rows(r0: vec4<f32>, r1: vec4<f32>, r2: vec4<f32>, r3: vec4<f32>) -> MuellerMatrix {
    return MuellerMatrix(mat4x4<f32>(
        vec4<f32>(r0.x, r1.x, r2.x, r3.x),
        vec4<f32>(r0.y, r1.y, r2.y, r3.y),
        vec4<f32>(r0.z, r1.z, r2.z, r3.z),
        vec4<f32>(r0.w, r1.w, r2.w, r3.w),
    ));
}

fn stokes_is_physically_realizable(s: StokesVec) -> bool {
    let ok = (s.x == s.x) && (abs(s.x) <= 1.0e18)
        && (s.y == s.y) && (abs(s.y) <= 1.0e18)
        && (s.z == s.z) && (abs(s.z) <= 1.0e18)
        && (s.w == s.w) && (abs(s.w) <= 1.0e18);
    if (!ok || s.x < 0.0) {
        return false;
    }
    let pol_sq = s.y * s.y + s.z * s.z + s.w * s.w;
    let i_sq = s.x * s.x;
    let tol = 1.0e-5 * i_sq + 1.0e-12;
    return pol_sq <= i_sq + tol;
}

fn stokes_degree_of_polarization(s: StokesVec) -> f32 {
    if (s.x <= SS4D_DENOM_EPS) {
        return 0.0;
    }
    let pol = ss4d_safe_sqrt(s.y * s.y + s.z * s.z + s.w * s.w);
    return clamp(pol / s.x, 0.0, 1.0);
}

fn stokes_clamp_realizable(s: StokesVec) -> StokesVec {
    let i_val = select(0.0, max(s.x, 0.0), (s.x == s.x) && (abs(s.x) <= 1.0e30));
    let pol_vec = s.yzw;
    let pol_mag = ss4d_safe_sqrt(dot(pol_vec, pol_vec));
    if (i_val <= 0.0 || !(pol_mag > 0.0) || !(pol_mag <= 1.0e30)) {
        return vec4<f32>(i_val, 0.0, 0.0, 0.0);
    }
    if (pol_mag <= i_val) {
        return vec4<f32>(i_val, pol_vec);
    }
    return vec4<f32>(i_val, pol_vec * (i_val / pol_mag));
}

fn mueller_apply(m: MuellerMatrix, s: StokesVec) -> StokesVec {
    return m.cols * s;
}

fn mueller_linear_polarizer(angle_rad: f32) -> MuellerMatrix {
    let c = cos(2.0 * angle_rad);
    let s = sin(2.0 * angle_rad);
    return mueller_from_rows(
        vec4<f32>(0.5, 0.5 * c, 0.5 * s, 0.0),
        vec4<f32>(0.5 * c, 0.5 * c * c, 0.5 * c * s, 0.0),
        vec4<f32>(0.5 * s, 0.5 * c * s, 0.5 * s * s, 0.0),
        vec4<f32>(0.0, 0.0, 0.0, 0.0),
    );
}

fn mueller_ideal_mirror() -> MuellerMatrix {
    return mueller_from_rows(
        vec4<f32>(1.0, 0.0, 0.0, 0.0),
        vec4<f32>(0.0, 1.0, 0.0, 0.0),
        vec4<f32>(0.0, 0.0, -1.0, 0.0),
        vec4<f32>(0.0, 0.0, 0.0, -1.0),
    );
}

fn mueller_linear_retarder(angle_rad: f32, retardance_rad: f32) -> MuellerMatrix {
    let c2 = cos(2.0 * angle_rad);
    let s2 = sin(2.0 * angle_rad);
    let cd = cos(retardance_rad);
    let sd = sin(retardance_rad);
    let c2_sq = c2 * c2;
    let s2_sq = s2 * s2;
    let c2s2 = c2 * s2 * (1.0 - cd);
    return mueller_from_rows(
        vec4<f32>(1.0, 0.0, 0.0, 0.0),
        vec4<f32>(0.0, c2_sq + s2_sq * cd, c2s2, -s2 * sd),
        vec4<f32>(0.0, c2s2, s2_sq + c2_sq * cd, c2 * sd),
        vec4<f32>(0.0, s2 * sd, -c2 * sd, cd),
    );
}

// Dielectric Fresnel reflector Mueller matrix (handles external & TIR phase shift).
fn mueller_fresnel_reflector(cos_theta_i: f32, eta_t_over_i: f32) -> MuellerMatrix {
    let ci = clamp(abs(cos_theta_i), 0.0, 1.0);
    let eta = max(eta_t_over_i, SS4D_DENOM_EPS);
    let sin2_i = max(1.0 - ci * ci, 0.0);
    let sin2_t = sin2_i / (eta * eta);

    var r_s_sq: f32 = 1.0;
    var r_p_sq: f32 = 1.0;
    var delta_sp: f32 = SS4D_PI;

    if (sin2_t < 1.0) {
        let ct = ss4d_safe_sqrt(1.0 - sin2_t);
        let rs = ss4d_safe_div(ci - eta * ct, ci + eta * ct, SS4D_DENOM_EPS);
        let rp = ss4d_safe_div(eta * ci - ct, eta * ci + ct, SS4D_DENOM_EPS);
        r_s_sq = clamp(rs * rs, 0.0, 1.0);
        r_p_sq = clamp(rp * rp, 0.0, 1.0);
        delta_sp = select(0.0, SS4D_PI, rs * rp < 0.0);
    } else {
        // Total internal reflection phase difference between s and p waves.
        let root_term = ss4d_safe_sqrt(sin2_i - eta * eta);
        let tan_half_s = ss4d_safe_div(root_term, max(ci, SS4D_DENOM_EPS), SS4D_DENOM_EPS);
        let tan_half_p = ss4d_safe_div(root_term, max(eta * eta * ci, SS4D_DENOM_EPS), SS4D_DENOM_EPS);
        let phi_s = -2.0 * atan(tan_half_s);
        let phi_p = -2.0 * atan(tan_half_p);
        delta_sp = phi_s - phi_p;
    }

    let a_term = 0.5 * (r_s_sq + r_p_sq);
    let b_term = 0.5 * (r_s_sq - r_p_sq);
    let cross_amp = ss4d_safe_sqrt(r_s_sq * r_p_sq);
    let c_term = cross_amp * cos(delta_sp);
    let s_term = cross_amp * sin(delta_sp);

    return mueller_from_rows(
        vec4<f32>(a_term, b_term, 0.0, 0.0),
        vec4<f32>(b_term, a_term, 0.0, 0.0),
        vec4<f32>(0.0, 0.0, c_term, s_term),
        vec4<f32>(0.0, 0.0, -s_term, c_term),
    );
}

// Equidistant 4-band stratified hero wavelength selection across [380, 780] nm.
fn hero_select_wavelengths_nm(u01: f32) -> vec4<f32> {
    let base = ss4d_wrap01(u01);
    return vec4<f32>(
        SS4D_LAMBDA_MIN_NM + ss4d_wrap01(base) * SS4D_LAMBDA_SPAN_NM,
        SS4D_LAMBDA_MIN_NM + ss4d_wrap01(base + 0.25) * SS4D_LAMBDA_SPAN_NM,
        SS4D_LAMBDA_MIN_NM + ss4d_wrap01(base + 0.50) * SS4D_LAMBDA_SPAN_NM,
        SS4D_LAMBDA_MIN_NM + ss4d_wrap01(base + 0.75) * SS4D_LAMBDA_SPAN_NM,
    );
}

// Hero-wavelength balance-heuristic MIS weight for hero channel pdf4.x.
fn hero_mis_weight4(pdf4: vec4<f32>) -> f32 {
    let p = max(pdf4, vec4<f32>(0.0));
    let p_sum = p.x + p.y + p.z + p.w;
    if (p_sum <= SS4D_DENOM_EPS) {
        return 0.0;
    }
    return p.x / p_sum;
}

fn hero_mis_weights_all4(pdf4: vec4<f32>) -> vec4<f32> {
    let p = max(pdf4, vec4<f32>(0.0));
    let p_sum = p.x + p.y + p.z + p.w;
    if (p_sum <= SS4D_DENOM_EPS) {
        return vec4<f32>(0.0);
    }
    return p / p_sum;
}

// Piecewise Gaussian CIE 1931 XYZ approximation (Wyman-Sloan-Shirley 2013).
fn hero_wavelength_to_cie_xyz(lambda_nm: f32) -> vec3<f32> {
    let t1 = (lambda_nm - 442.0) * select(0.0374, 0.0624, lambda_nm < 442.0);
    let t2 = (lambda_nm - 599.8) * select(0.0323, 0.0264, lambda_nm < 599.8);
    let t3 = (lambda_nm - 501.1) * select(0.0382, 0.0490, lambda_nm < 501.1);
    let x_val = 0.362 * exp(-0.5 * t1 * t1)
        + 1.056 * exp(-0.5 * t2 * t2)
        - 0.065 * exp(-0.5 * t3 * t3);

    let y1 = (lambda_nm - 568.8) * select(0.0247, 0.0213, lambda_nm < 568.8);
    let y2 = (lambda_nm - 530.9) * select(0.0322, 0.0613, lambda_nm < 530.9);
    let y_val = 0.821 * exp(-0.5 * y1 * y1) + 0.286 * exp(-0.5 * y2 * y2);

    let z1 = (lambda_nm - 437.0) * select(0.0278, 0.0845, lambda_nm < 437.0);
    let z2 = (lambda_nm - 459.0) * select(0.0725, 0.0385, lambda_nm < 459.0);
    let z_val = 1.217 * exp(-0.5 * z1 * z1) + 0.681 * exp(-0.5 * z2 * z2);

    return max(vec3<f32>(x_val, y_val, z_val), vec3<f32>(0.0));
}
