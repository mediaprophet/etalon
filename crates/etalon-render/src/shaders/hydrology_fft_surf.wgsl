// Copyright (c) 2026 Timothy Charles Holborn. Licensed under CC BY-NC-ND 4.0
//
// Hydrology Expansion WGSL Library and Spectrum Compute Shader.
// Covers:
// - JONSWAP / TMA depth-limited spectrum (Phillips / Kitaigorodskii attenuation)
// - 3-cascade FFT initial spectrum compute kernel (swell, mid-chop, capillary)
// - Boussinesq plunging surf shoaling and porous sand swash hysteresis
// - Aerated Froude hydraulic jump (Belanger conjugate depth ratio)
// - Tributary confluence sediment plume (CASE-2 clay + tannin CDOM Beer-Lambert)
// - Waterfall mist volume density card helper
// - Dispersive RGB caustics (chromatic Snell IOR: 1.331, 1.334, 1.340)

const HYDRO_PI: f32 = 3.14159265359;
const HYDRO_TWO_PI: f32 = 6.28318530718;
const HYDRO_G: f32 = 9.80665;
const HYDRO_POW_EPS: f32 = 1.0e-6;
const HYDRO_DIV_EPS: f32 = 1.0e-6;

const CAUSTIC_IOR_R: f32 = 1.331;
const CAUSTIC_IOR_G: f32 = 1.334;
const CAUSTIC_IOR_B: f32 = 1.340;
const CAUSTIC_IOR_RGB: vec3<f32> = vec3<f32>(1.331, 1.334, 1.340);
const CAUSTIC_LAMBDA_NM: vec3<f32> = vec3<f32>(650.0, 532.0, 450.0);

struct OceanCascadeBandUniform {
    patch_size_m: f32,
    min_wavelength_m: f32,
    max_wavelength_m: f32,
    wind_speed_m_s: f32,
    fetch_m: f32,
    water_depth_m: f32,
    amplitude_scale: f32,
    choppiness: f32,
};

struct OceanCascadeDispatchUniform {
    wind_dir: vec2<f32>,
    time_s: f32,
    grid_size: u32,
    seed: u32,
    cascade_index: u32,
    _pad0: u32,
    _pad1: u32,
    band: OceanCascadeBandUniform,
};

struct SwashSurfSample {
    displacement: vec3<f32>,
    breaker_foam: f32,
    wetness: f32,
};

struct ConfluencePlumeSample {
    absorption_rgb: vec3<f32>,
    mixing_factor: f32,
    scatter_rgb: vec3<f32>,
    _pad0: f32,
    transmittance_rgb: vec3<f32>,
    _pad1: f32,
    veil_radiance_rgb: vec3<f32>,
    _pad2: f32,
};

@group(0) @binding(0) var<uniform> hydro_cascade: OceanCascadeDispatchUniform;
@group(0) @binding(1) var hydro_spectrum_out: texture_storage_2d<rgba32float, write>;

// Integer PCG32 hash (no sin/fract hashing).
fn hydro_pcg32(state_in: u32) -> u32 {
    let state = state_in * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn hydro_xxhash32_mix(seed: u32, x: u32, y: u32) -> u32 {
    var h = seed + 374761393u + 8u;
    h = h + x * 3266489917u;
    h = ((h << 17u) | (h >> 15u)) * 668265263u;
    h = h + y * 3266489917u;
    h = ((h << 17u) | (h >> 15u)) * 668265263u;
    h = h ^ (h >> 15u);
    h = h * 2246822519u;
    h = h ^ (h >> 13u);
    h = h * 3266489917u;
    return h ^ (h >> 16u);
}

fn hydro_u32_to_unit(v: u32) -> f32 {
    return f32(v >> 8u) * (1.0 / 16777216.0);
}

fn hydro_hash_2d_unit(ix: i32, iy: i32, seed: u32) -> f32 {
    return hydro_u32_to_unit(hydro_xxhash32_mix(seed, bitcast<u32>(ix), bitcast<u32>(iy)));
}

fn hydro_value_noise_2d(p: vec2<f32>, seed: u32) -> f32 {
    let fl = floor(p);
    let f = p - fl;
    let u = f * f * (vec2<f32>(3.0) - 2.0 * f);
    let ix = i32(fl.x);
    let iy = i32(fl.y);
    let a = hydro_hash_2d_unit(ix, iy, seed);
    let b = hydro_hash_2d_unit(ix + 1, iy, seed);
    let c = hydro_hash_2d_unit(ix, iy + 1, seed);
    let d = hydro_hash_2d_unit(ix + 1, iy + 1, seed);
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn hydro_safe_pow(base: f32, exponent: f32) -> f32 {
    return pow(max(base, HYDRO_POW_EPS), exponent);
}

fn hydro_safe_normalize2(v: vec2<f32>) -> vec2<f32> {
    let len = length(v);
    if (len <= HYDRO_DIV_EPS) {
        return vec2<f32>(1.0, 0.0);
    }
    return v / len;
}

fn hydro_safe_normalize3(v: vec3<f32>) -> vec3<f32> {
    let len = length(v);
    if (len <= HYDRO_DIV_EPS) {
        return vec3<f32>(0.0, 1.0, 0.0);
    }
    return v / len;
}

fn hydro_tanh(x: f32) -> f32 {
    let xc = clamp(x, -18.0, 18.0);
    let e2 = exp(2.0 * xc);
    return (e2 - 1.0) / max(e2 + 1.0, HYDRO_DIV_EPS);
}

// Kitaigorodskii / TMA depth attenuation factor Phi(omega_h).
fn tma_kitaigorodskii_factor(omega: f32, water_depth_m: f32) -> f32 {
    let depth = max(water_depth_m, 0.0);
    let omega_h = max(omega, 0.0) * sqrt(max(depth / HYDRO_G, 0.0));
    if (omega_h <= 1.0) {
        return 0.5 * omega_h * omega_h;
    }
    if (omega_h < 2.0) {
        let t = 2.0 - omega_h;
        return 1.0 - 0.5 * t * t;
    }
    return 1.0;
}

// JONSWAP / TMA depth-limited 2D wavenumber wave energy spectrum S(k_vec).
fn jonswap_tma_spectrum(
    k_vec: vec2<f32>,
    wind_dir: vec2<f32>,
    wind_speed_m_s: f32,
    fetch_m: f32,
    water_depth_m: f32,
) -> f32 {
    let k = length(k_vec);
    if (k <= HYDRO_DIV_EPS || wind_speed_m_s <= 1.0e-4 || fetch_m <= 1.0e-3 || water_depth_m <= 1.0e-4) {
        return 0.0;
    }

    let u10 = max(wind_speed_m_s, 1.0e-3);
    let f_hat = clamp(HYDRO_G * fetch_m / max(u10 * u10, 1.0e-4), 10.0, 1.0e6);
    let alpha_j = 0.076 * hydro_safe_pow(f_hat, -0.22);
    let omega_p = 22.0 * (HYDRO_G / u10) * hydro_safe_pow(f_hat, -0.33);

    let kh = k * water_depth_m;
    let th = hydro_tanh(kh);
    let ch = cosh(clamp(kh, 0.0, 18.0));
    let sech2 = 1.0 / max(ch * ch, 1.0);

    let omega = sqrt(max(HYDRO_G * k * max(th, 1.0e-6), 1.0e-12));
    let sigma = select(0.09, 0.07, omega <= omega_p);
    let diff = omega - omega_p;
    let denom_s = max(2.0 * sigma * sigma * omega_p * omega_p, 1.0e-8);
    let r_exp = exp(clamp(-(diff * diff) / denom_s, -60.0, 0.0));
    let gamma = 3.3;
    let peak_enh = hydro_safe_pow(gamma, r_exp);

    let ratio = omega_p / max(omega, 1.0e-5);
    let ratio2 = ratio * ratio;
    let ratio4 = min(ratio2 * ratio2, 64.0);
    let pm_exp = exp(-1.25 * ratio4);
    let omega5 = max(hydro_safe_pow(omega, 5.0), 1.0e-12);
    let s_jonswap_omega = (alpha_j * HYDRO_G * HYDRO_G / omega5) * pm_exp * peak_enh;

    let phi_tma = tma_kitaigorodskii_factor(omega, water_depth_m);
    let dw_dk = HYDRO_G * (th + kh * sech2) / max(2.0 * omega, 1.0e-5);
    let jacobian = dw_dk / max(k, HYDRO_DIV_EPS);

    let k_hat = k_vec / k;
    let w_hat = hydro_safe_normalize2(wind_dir);
    let cos_t = clamp(dot(k_hat, w_hat), -1.0, 1.0);
    let upwind = select(0.05, 1.0, cos_t > 0.0);
    let dir_spread = (2.0 / HYDRO_PI) * upwind * (cos_t * cos_t + 0.02);

    let capillary_damp = exp(-k * k * 1.0e-6);
    return max(s_jonswap_omega * phi_tma * jacobian * dir_spread * capillary_damp, 0.0);
}

// Asymmetric porous sand swash wetness hysteresis (fast soak, slow drain).
fn swash_sand_porosity_wetness(
    prev_wetness: f32,
    submerged: f32,
    dt_s: f32,
    soak_tau_s: f32,
    drain_tau_s: f32,
) -> f32 {
    let w = clamp(prev_wetness, 0.0, 1.0);
    let dt = max(dt_s, 0.0);
    if (submerged > 0.5) {
        let tau_s = max(soak_tau_s, 1.0e-4);
        let alpha = 1.0 - exp(-dt / tau_s);
        return clamp(mix(w, 1.0, alpha), 0.0, 1.0);
    }
    let tau_d = max(drain_tau_s, max(soak_tau_s, 1.0e-4));
    let alpha = 1.0 - exp(-dt / tau_d);
    return clamp(mix(w, 0.0, alpha), 0.0, 1.0);
}

// Boussinesq plunging surf wave height/crest steepening and shoreline swash.
fn boussinesq_plunging_surf(
    phase_rad: f32,
    deep_wave_height_m: f32,
    wavelength_m: f32,
    local_depth_m: f32,
    shore_dir: vec2<f32>,
    prev_wetness: f32,
    dt_s: f32,
    drain_tau_s: f32,
) -> SwashSurfSample {
    let d_hat = hydro_safe_normalize2(shore_dir);
    let h = max(local_depth_m, 0.02);
    let lam = max(wavelength_m, 0.1);
    let h0 = max(deep_wave_height_m, 0.0);

    // Green's law shoaling clamped to McCowan breaking index H/h <= 0.78.
    let shoal_ratio = clamp(hydro_safe_pow(10.0 / h, 0.25), 0.5, 2.2);
    let h_shoaled = h0 * shoal_ratio;
    let breaker_index = h_shoaled / h;
    let breaker_excess = max(breaker_index - 0.78, 0.0);
    let breaker_foam = clamp(1.0 - exp(-2.2 * breaker_excess), 0.0, 1.0);
    let h_eff = min(h_shoaled, 0.78 * h + 0.12 * breaker_excess * h);
    let amp = 0.5 * h_eff;

    // Ursell nonlinearity drives sharper crests and shoreward plunging pitch.
    let ursell = clamp((h_eff * lam * lam) / max(h * h * h, 1.0e-4), 0.0, 40.0);
    let skew = clamp(ursell / (ursell + 8.0), 0.0, 0.88);
    let s1 = sin(phase_rad);
    let c1 = cos(phase_rad);
    let s2 = sin(2.0 * phase_rad - 0.55 * skew);
    let crest_height = amp * (s1 + 0.42 * skew * s2 + 0.18 * skew * max(s1, 0.0) * max(s1, 0.0));

    let plunge_lip = max(c1, 0.0) * max(s1, 0.0) * breaker_foam * h_eff * 0.65;
    let horiz = -d_hat * (amp * 0.45 * c1 + plunge_lip);
    let swash_submerged = select(0.0, 1.0, crest_height + 0.02 > 0.0 && h < 0.35);
    let wetness = swash_sand_porosity_wetness(prev_wetness, swash_submerged, dt_s, 0.25, drain_tau_s);

    var out: SwashSurfSample;
    out.displacement = vec3<f32>(horiz.x, crest_height, horiz.y);
    out.breaker_foam = breaker_foam;
    out.wetness = wetness;
    return out;
}

// Local Froude number Fr = |v| / sqrt(g * h).
fn froude_number(speed_m_s: f32, depth_m: f32) -> f32 {
    let h = max(depth_m, 1.0e-5);
    return max(speed_m_s, 0.0) / sqrt(max(HYDRO_G * h, 1.0e-6));
}

// Belanger conjugate depth ratio h2 / h1 = 0.5 * (sqrt(1 + 8 * Fr^2) - 1).
fn belanger_conjugate_depth_ratio(froude: f32) -> f32 {
    let fr = max(froude, 0.0);
    return 0.5 * (sqrt(max(1.0 + 8.0 * fr * fr, 0.0)) - 1.0);
}

// Hydraulic jump aeration foam fraction: strictly 0 for Fr <= 1, monotonic for Fr > 1.
fn hydraulic_jump_aeration(froude: f32) -> f32 {
    if (froude <= 1.0) {
        return 0.0;
    }
    let ratio = belanger_conjugate_depth_ratio(froude);
    let dh = max(ratio - 1.0, 0.0);
    let head_loss_norm = (dh * dh * dh) / max(4.0 * ratio, HYDRO_DIV_EPS);
    return clamp(1.0 - exp(-0.85 * head_loss_norm - 0.35 * dh), 0.0, 1.0);
}

// Tributary confluence sediment plume mixing (CASE-2 turbid clay + tannin CDOM).
fn confluence_sediment_plume(
    cross_stream_m: f32,
    downstream_m: f32,
    mixing_width_m: f32,
    path_len_m: f32,
    clay_conc_g_l: f32,
    clay_absorption_rgb: vec3<f32>,
    clay_scatter_rgb: vec3<f32>,
    tannin_cdom_440: f32,
    tannin_slope_nm_inv: f32,
    sun_radiance_rgb: vec3<f32>,
    time_s: f32,
    seed: u32,
) -> ConfluencePlumeSample {
    let width = max(mixing_width_m, 0.05) * sqrt(max(1.0 + max(downstream_m, 0.0) * 0.12, 1.0));
    let kh_uv = vec2<f32>(cross_stream_m * 0.35, downstream_m * 0.22 - time_s * 0.45);
    let kh_n = hydro_value_noise_2d(kh_uv, seed) * 2.0 - 1.0;
    let shifted_x = cross_stream_m + kh_n * width * 0.28;
    let mix_t = 0.5 + 0.5 * hydro_tanh(shifted_x / max(width, HYDRO_DIV_EPS));

    let dl = CAUSTIC_LAMBDA_NM - vec3<f32>(440.0);
    let cdom_a = max(tannin_cdom_440, 0.0) * exp(-max(tannin_slope_nm_inv, 0.0) * dl);

    let clay_scale = max(clay_conc_g_l, 0.0);
    let clay_a = max(clay_absorption_rgb, vec3<f32>(0.0)) * clay_scale;
    let clay_b = max(clay_scatter_rgb, vec3<f32>(0.0)) * clay_scale;

    let pure_water_a = vec3<f32>(0.35, 0.06, 0.018);
    let a_total = mix(pure_water_a + cdom_a, pure_water_a + clay_a, mix_t);
    let b_total = mix(vec3<f32>(0.008, 0.012, 0.025), clay_b, mix_t);
    let c_ext = max(a_total + b_total, vec3<f32>(1.0e-5));

    let transmittance = exp(-c_ext * max(path_len_m, 0.0));
    let albedo = b_total / c_ext;
    let veil = max(sun_radiance_rgb, vec3<f32>(0.0)) * albedo * (vec3<f32>(1.0) - transmittance);

    var out: ConfluencePlumeSample;
    out.absorption_rgb = a_total;
    out.mixing_factor = mix_t;
    out.scatter_rgb = b_total;
    out._pad0 = 0.0;
    out.transmittance_rgb = transmittance;
    out._pad1 = 0.0;
    out.veil_radiance_rgb = veil;
    out._pad2 = 0.0;
    return out;
}

// Waterfall mist density card/volume helper with buoyancy and wind advection.
fn waterfall_mist_density(
    world_pos: vec3<f32>,
    impact_origin: vec3<f32>,
    fall_height_m: f32,
    discharge_m3_s: f32,
    wind_vel: vec3<f32>,
    time_s: f32,
    seed: u32,
) -> f32 {
    let rel = world_pos - impact_origin;
    let h_scale = max(fall_height_m, 0.5);
    let q_scale = hydro_safe_pow(max(discharge_m3_s, 0.01), 0.35);
    let base_r = max(1.2 * q_scale + 0.18 * h_scale, 0.5);

    let rise = max(rel.y, 0.0);
    let drift_xz = wind_vel.xz * (rise * 0.25);
    let advected_xz = rel.xz - drift_xz;
    let r2 = dot(advected_xz, advected_xz);
    let expand_r = base_r * (1.0 + 0.22 * rise);
    let radial = exp(-r2 / max(expand_r * expand_r, HYDRO_DIV_EPS));
    let vertical = exp(-max(rel.y - 0.15 * h_scale, 0.0) / max(0.55 * h_scale, 0.5))
        * smoothstep(-0.8, 0.4, rel.y);

    let n_uv = advected_xz * 0.42 - wind_vel.xz * (time_s * 0.25) + vec2<f32>(rel.y * 0.19, -time_s * 0.17);
    let n0 = hydro_value_noise_2d(n_uv, seed);
    let n1 = hydro_value_noise_2d(n_uv * 2.13 + vec2<f32>(3.7, 9.1), seed ^ 0x9E3779B9u);
    let fbm = 0.65 * n0 + 0.35 * n1;
    let puff = smoothstep(0.22, 0.88, fbm);

    return clamp(radial * vertical * puff * min(0.85 * q_scale, 1.5), 0.0, 1.0);
}

fn hydro_refract_vec(inc: vec3<f32>, n: vec3<f32>, eta: f32) -> vec3<f32> {
    let cosi = clamp(dot(-inc, n), -1.0, 1.0);
    let k = 1.0 - eta * eta * (1.0 - cosi * cosi);
    if (k <= 0.0) {
        return reflect(inc, n);
    }
    return eta * inc + (eta * cosi - sqrt(max(k, 0.0))) * n;
}

fn caustic_channel_intensity(
    bed_xz: vec2<f32>,
    sun_dir_down: vec3<f32>,
    surface_normal: vec3<f32>,
    normal_dx: vec3<f32>,
    normal_dz: vec3<f32>,
    water_depth_m: f32,
    ior: f32,
    dx_m: f32,
) -> f32 {
    let eta = 1.0 / max(ior, 1.01);
    let depth = max(water_depth_m, 0.05);
    let eps = max(dx_m, 1.0e-3);

    let r0 = hydro_refract_vec(sun_dir_down, surface_normal, eta);
    let rx = hydro_refract_vec(sun_dir_down, normal_dx, eta);
    let rz = hydro_refract_vec(sun_dir_down, normal_dz, eta);

    let p0 = r0.xz * (depth / max(-r0.y, 0.08));
    let px = rx.xz * (depth / max(-rx.y, 0.08)) + vec2<f32>(eps, 0.0);
    let pz = rz.xz * (depth / max(-rz.y, 0.08)) + vec2<f32>(0.0, eps);

    let du = (px - p0) / eps;
    let dv = (pz - p0) / eps;
    let det = abs(du.x * dv.y - du.y * dv.x);
    let focus = 1.0 / max(det, 0.08);
    let fringe = clamp((focus - 0.85) * 0.65, 0.0, 3.0);

    // Subtle spatial modulation aligned to projected chromatic ray offset.
    let proj_uv = (bed_xz + p0) * 1.15;
    let ripple = hydro_value_noise_2d(proj_uv, 0xCA0571C1u);
    return fringe * mix(0.65, 1.35, ripple);
}

// Dispersive RGB caustics with chromatic Snell IOR offsets (1.331, 1.334, 1.340).
fn dispersive_rgb_caustics_from_normals(
    bed_xz: vec2<f32>,
    sun_dir_to_light: vec3<f32>,
    surface_normal: vec3<f32>,
    normal_dx: vec3<f32>,
    normal_dz: vec3<f32>,
    water_depth_m: f32,
    dx_m: f32,
    extinction_rgb: vec3<f32>,
) -> vec3<f32> {
    let sun_down = hydro_safe_normalize3(-sun_dir_to_light);
    if (sun_down.y >= -0.02) {
        return vec3<f32>(0.0);
    }
    let n0 = hydro_safe_normalize3(surface_normal);
    let nx = hydro_safe_normalize3(normal_dx);
    let nz = hydro_safe_normalize3(normal_dz);

    let cr = caustic_channel_intensity(bed_xz, sun_down, n0, nx, nz, water_depth_m, CAUSTIC_IOR_R, dx_m);
    let cg = caustic_channel_intensity(bed_xz, sun_down, n0, nx, nz, water_depth_m, CAUSTIC_IOR_G, dx_m);
    let cb = caustic_channel_intensity(bed_xz, sun_down, n0, nx, nz, water_depth_m, CAUSTIC_IOR_B, dx_m);

    let trans = exp(-max(extinction_rgb, vec3<f32>(0.0)) * max(water_depth_m, 0.0));
    let depth_fade = smoothstep(0.02, 0.35, water_depth_m);
    return vec3<f32>(cr, cg, cb) * trans * depth_fade;
}

fn caustic_analytic_normal(xz: vec2<f32>, time_s: f32) -> vec3<f32> {
    let k1 = vec2<f32>(1.7, 0.9);
    let k2 = vec2<f32>(-1.3, 1.85);
    let k3 = vec2<f32>(2.9, -1.6);
    let p1 = dot(xz, k1) - time_s * 1.45;
    let p2 = dot(xz, k2) - time_s * 1.85;
    let p3 = dot(xz, k3) + time_s * 2.25;
    let grad = k1 * (0.11 * cos(p1)) + k2 * (0.09 * cos(p2)) + k3 * (0.05 * cos(p3));
    return hydro_safe_normalize3(vec3<f32>(-grad.x, 1.0, -grad.y));
}

fn dispersive_rgb_caustics_analytic(
    bed_xz: vec2<f32>,
    sun_dir_to_light: vec3<f32>,
    water_depth_m: f32,
    time_s: f32,
    extinction_rgb: vec3<f32>,
) -> vec3<f32> {
    let eps = 0.04;
    let n0 = caustic_analytic_normal(bed_xz, time_s);
    let nx = caustic_analytic_normal(bed_xz + vec2<f32>(eps, 0.0), time_s);
    let nz = caustic_analytic_normal(bed_xz + vec2<f32>(0.0, eps), time_s);
    return dispersive_rgb_caustics_from_normals(
        bed_xz,
        sun_dir_to_light,
        n0,
        nx,
        nz,
        water_depth_m,
        eps,
        extinction_rgb,
    );
}

// Initializes Hermitian ocean FFT spectrum slice: xy = h0(k), zw = conj(h0(-k)).
@compute @workgroup_size(8, 8, 1)
fn init_jonswap_tma_cascade(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = hydro_cascade.grid_size;
    if (gid.x >= n || gid.y >= n || n == 0u) {
        return;
    }

    let nf = f32(n);
    let half_n = 0.5 * nf;
    let patch_l = max(hydro_cascade.band.patch_size_m, 0.25);
    let dk = HYDRO_TWO_PI / patch_l;

    let kx = (f32(gid.x) - half_n) * dk;
    let ky = (f32(gid.y) - half_n) * dk;
    let k_vec = vec2<f32>(kx, ky);
    let k_len = length(k_vec);

    var band_mask = 1.0;
    if (k_len > HYDRO_DIV_EPS) {
        let wavelength = HYDRO_TWO_PI / k_len;
        let min_wl = max(hydro_cascade.band.min_wavelength_m, 0.001);
        let max_wl = max(hydro_cascade.band.max_wavelength_m, min_wl + 0.001);
        band_mask = select(0.0, 1.0, wavelength >= min_wl && wavelength <= max_wl);
    } else {
        band_mask = 0.0;
    }

    let s_pos = jonswap_tma_spectrum(
        k_vec,
        hydro_cascade.wind_dir,
        hydro_cascade.band.wind_speed_m_s,
        hydro_cascade.band.fetch_m,
        hydro_cascade.band.water_depth_m,
    );
    let s_neg = jonswap_tma_spectrum(
        -k_vec,
        hydro_cascade.wind_dir,
        hydro_cascade.band.wind_speed_m_s,
        hydro_cascade.band.fetch_m,
        hydro_cascade.band.water_depth_m,
    );

    let amp_scale = max(hydro_cascade.band.amplitude_scale, 0.0) * band_mask;
    let h_pos_mag = amp_scale * sqrt(max(s_pos * dk * dk * 0.5, 0.0));
    let h_neg_mag = amp_scale * sqrt(max(s_neg * dk * dk * 0.5, 0.0));

    // Box-Muller Gaussian pairs seeded by integer PCG32 at k and -k for Hermitian symmetry.
    let cascade_seed = hydro_cascade.seed ^ (hydro_cascade.cascade_index * 2654435761u);
    let base_seed = hydro_xxhash32_mix(cascade_seed, gid.x, gid.y);
    let s0 = hydro_pcg32(base_seed);
    let s1 = hydro_pcg32(s0);

    let neg_x = (n - gid.x) % n;
    let neg_y = (n - gid.y) % n;
    let neg_seed = hydro_xxhash32_mix(cascade_seed, neg_x, neg_y);
    let sn0 = hydro_pcg32(neg_seed);
    let sn1 = hydro_pcg32(sn0);

    let u0 = max(hydro_u32_to_unit(s0), 1.0e-6);
    let u1 = hydro_u32_to_unit(s1);
    let un0 = max(hydro_u32_to_unit(sn0), 1.0e-6);
    let un1 = hydro_u32_to_unit(sn1);

    let r0 = sqrt(max(-2.0 * log(u0), 0.0));
    let rn = sqrt(max(-2.0 * log(un0), 0.0));
    let g0 = vec2<f32>(r0 * cos(HYDRO_TWO_PI * u1), r0 * sin(HYDRO_TWO_PI * u1));
    let g_neg = vec2<f32>(rn * cos(HYDRO_TWO_PI * un1), rn * sin(HYDRO_TWO_PI * un1));

    let h0_pos = g0 * h_pos_mag;
    let h0_neg_conj = vec2<f32>(g_neg.x, -g_neg.y) * h_neg_mag;

    textureStore(hydro_spectrum_out, vec2<i32>(i32(gid.x), i32(gid.y)), vec4<f32>(h0_pos, h0_neg_conj));
}
