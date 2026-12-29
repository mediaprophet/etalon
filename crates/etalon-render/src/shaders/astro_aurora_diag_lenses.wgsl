// Copyright (c) 2026 Timothy Charles Holborn. Licensed under CC BY-NC-ND 4.0
//
// Tier-3 Astronomical, Atmospheric Optics, and Technical/Diagnostic Lenses WGSL Library.
// Pure WGSL library compatible with prism ValidationFlags::all().
// Strictly ASCII. Zero sin/cos/fract hashing. All pow bases guarded >= 1e-6.
// All fwidth calls execute unconditionally on entry with zero non-uniform control flow.

const AAD_PI: f32 = 3.1415926535897932;
const AAD_TWO_PI: f32 = 6.2831853071795865;
const AAD_INV_PI: f32 = 0.3183098861837907;
const AAD_DEG_TO_RAD: f32 = 0.017453292519943295;
const AAD_RAD_TO_DEG: f32 = 57.29577951308232;
const AAD_EPS: f32 = 1.0e-6;
const AAD_NORM_SQ_EPS: f32 = 1.0e-12;
const AAD_INV_2_24: f32 = 0.000000059604644775390625;

const AAD_LENS_NONE: u32 = 0u;
const AAD_LENS_WIREFRAME: u32 = 1u;
const AAD_LENS_HLR: u32 = 2u;
const AAD_LENS_CROSS_SECTION_HATCH: u32 = 3u;
const AAD_LENS_NDVI_FOLIAR: u32 = 4u;
const AAD_LENS_STRUCTURAL_STRESS: u32 = 5u;
const AAD_LENS_EPISTEMIC_MATURITY: u32 = 6u;

const AAD_EPI_EMPIRICAL: u32 = 0u;
const AAD_EPI_MODEL_ESTIMATE: u32 = 1u;
const AAD_EPI_HYPOTHESIS: u32 = 2u;
const AAD_EPI_COUNTERFACTUAL: u32 = 3u;
const AAD_EPI_FICTIONAL: u32 = 4u;

struct AadHapkeParams {
    single_scatter_albedo: f32,
    opposition_b0: f32,
    opposition_h: f32,
    hg_asymmetry: f32,
    earthshine_strength: f32,
    earth_illum_frac: f32,
    regolith_roughness_rad: f32,
    pad0: f32,
};

struct AadRainbowResult {
    rgb: vec3<f32>,
    background_transmission: f32,
};

struct AadJfaCandidate {
    seed_uv: vec2<f32>,
    dist_sq: f32,
    valid: u32,
};

// ---------------------------------------------------------------------------
// Safety guards (NaN / Inf / pow >= 1e-6 / sqrt >= 0 / safe division)
// ---------------------------------------------------------------------------

fn aad_sanitize_f32(val: f32, fallback: f32) -> f32 {
    let ok = (val == val) && (abs(val) <= 1.0e20);
    return select(fallback, val, ok);
}

fn aad_safe_sqrt(val: f32) -> f32 {
    return sqrt(max(aad_sanitize_f32(val, 0.0), 0.0));
}

fn aad_safe_pow(base: f32, exponent: f32) -> f32 {
    let b = clamp(aad_sanitize_f32(base, AAD_EPS), AAD_EPS, 1.0e12);
    let e = clamp(aad_sanitize_f32(exponent, 1.0), -16.0, 16.0);
    return pow(b, e);
}

fn aad_safe_pow3(base: vec3<f32>, exponent: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        aad_safe_pow(base.x, exponent.x),
        aad_safe_pow(base.y, exponent.y),
        aad_safe_pow(base.z, exponent.z)
    );
}

fn aad_safe_div(num: f32, denom: f32, fallback: f32) -> f32 {
    let n = aad_sanitize_f32(num, 0.0);
    let d = aad_sanitize_f32(denom, 0.0);
    let ok = abs(d) > AAD_EPS;
    let safe_d = select(1.0, d, ok);
    return select(fallback, n / safe_d, ok);
}

fn aad_safe_acos(cos_val: f32) -> f32 {
    return acos(clamp(aad_sanitize_f32(cos_val, 0.0), -1.0, 1.0));
}

fn aad_safe_normalize3(v: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let sv = vec3<f32>(
        aad_sanitize_f32(v.x, fallback.x),
        aad_sanitize_f32(v.y, fallback.y),
        aad_sanitize_f32(v.z, fallback.z)
    );
    let len_sq = dot(sv, sv);
    let ok = (len_sq > AAD_NORM_SQ_EPS) && (len_sq <= 1.0e38);
    let safe_len_sq = max(len_sq, AAD_NORM_SQ_EPS);
    return select(fallback, sv * inverseSqrt(safe_len_sq), ok);
}

// ---------------------------------------------------------------------------
// Integer hashing & lattice noise (zero sin/cos/fract hashing)
// ---------------------------------------------------------------------------

fn aad_pcg32(state_in: u32) -> u32 {
    let state = state_in * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn aad_hash2u(x: u32, y: u32, seed: u32) -> u32 {
    let h0 = aad_pcg32(x ^ seed);
    let h1 = aad_pcg32(h0 ^ (y * 0x9E3779B9u + 0x7F4A7C15u));
    return aad_pcg32(h1 ^ 0x85EBCA6Bu);
}

fn aad_hash3u(x: u32, y: u32, z: u32, seed: u32) -> u32 {
    let h0 = aad_hash2u(x, y, seed);
    return aad_pcg32(h0 ^ (z * 0xC2B2AE3Du + 0x27D4EB2Fu));
}

fn aad_u32_to_u01(h: u32) -> f32 {
    return f32(h >> 8u) * AAD_INV_2_24;
}

fn aad_value_noise_2d(p: vec2<f32>, seed: u32) -> f32 {
    let fl = floor(p);
    let f = p - fl;
    let u = f * f * (vec2<f32>(3.0) - 2.0 * f);
    let ix = bitcast<u32>(i32(fl.x));
    let iy = bitcast<u32>(i32(fl.y));
    let c00 = aad_u32_to_u01(aad_hash2u(ix, iy, seed));
    let c10 = aad_u32_to_u01(aad_hash2u(ix + 1u, iy, seed));
    let c01 = aad_u32_to_u01(aad_hash2u(ix, iy + 1u, seed));
    let c11 = aad_u32_to_u01(aad_hash2u(ix + 1u, iy + 1u, seed));
    let nx0 = mix(c00, c10, u.x);
    let nx1 = mix(c01, c11, u.x);
    return mix(nx0, nx1, u.y);
}

fn aad_value_noise_3d(p: vec3<f32>, seed: u32) -> f32 {
    let fl = floor(p);
    let f = p - fl;
    let u = f * f * (vec3<f32>(3.0) - 2.0 * f);
    let ix = bitcast<u32>(i32(fl.x));
    let iy = bitcast<u32>(i32(fl.y));
    let iz = bitcast<u32>(i32(fl.z));
    let n000 = aad_u32_to_u01(aad_hash3u(ix, iy, iz, seed));
    let n100 = aad_u32_to_u01(aad_hash3u(ix + 1u, iy, iz, seed));
    let n010 = aad_u32_to_u01(aad_hash3u(ix, iy + 1u, iz, seed));
    let n110 = aad_u32_to_u01(aad_hash3u(ix + 1u, iy + 1u, iz, seed));
    let n001 = aad_u32_to_u01(aad_hash3u(ix, iy, iz + 1u, seed));
    let n101 = aad_u32_to_u01(aad_hash3u(ix + 1u, iy, iz + 1u, seed));
    let n011 = aad_u32_to_u01(aad_hash3u(ix, iy + 1u, iz + 1u, seed));
    let n111 = aad_u32_to_u01(aad_hash3u(ix + 1u, iy + 1u, iz + 1u, seed));
    let x00 = mix(n000, n100, u.x);
    let x10 = mix(n010, n110, u.x);
    let x01 = mix(n001, n101, u.x);
    let x11 = mix(n011, n111, u.x);
    return mix(mix(x00, x10, u.y), mix(x01, x11, u.y), u.z);
}

fn aad_fbm_2d(p_in: vec2<f32>, seed: u32) -> f32 {
    var p = p_in;
    var sum = 0.0;
    var amp = 0.5;
    var norm = 0.0;
    for (var i = 0u; i < 4u; i = i + 1u) {
        sum = sum + amp * aad_value_noise_2d(p, seed + i * 1013u);
        norm = norm + amp;
        p = vec2<f32>(
            p.x * 1.62 - p.y * 1.24,
            p.x * 1.24 + p.y * 1.62
        ) + vec2<f32>(11.3, 7.1);
        amp = amp * 0.5;
    }
    return aad_safe_div(sum, norm, 0.0);
}

// ---------------------------------------------------------------------------
// Hapke lunar regolith BSDF + Earthshine
// ---------------------------------------------------------------------------

fn aad_hapke_default_params() -> AadHapkeParams {
    return AadHapkeParams(0.12, 1.0, 0.06, -0.25, 0.0025, 0.75, 0.34906585, 0.0);
}

fn aad_hapke_opposition_surge(phase_rad: f32, b0: f32, h_surge: f32) -> f32 {
    let g = clamp(abs(aad_sanitize_f32(phase_rad, 0.0)), 0.0, AAD_PI - 1.0e-3);
    let h = max(aad_sanitize_f32(h_surge, 0.06), 1.0e-4);
    let b = max(aad_sanitize_f32(b0, 1.0), 0.0);
    return b / (1.0 + tan(g * 0.5) / h);
}

fn aad_hapke_h_function(mu: f32, single_scatter_albedo: f32) -> f32 {
    let m = clamp(aad_sanitize_f32(mu, 0.0), 0.0, 1.0);
    let w = clamp(aad_sanitize_f32(single_scatter_albedo, 0.0), 0.0, 0.9999);
    let gamma = aad_safe_sqrt(1.0 - w);
    return (1.0 + 2.0 * m) / max(1.0 + 2.0 * m * gamma, AAD_EPS);
}

fn aad_hapke_hg_phase(phase_rad: f32, hg_asymmetry: f32) -> f32 {
    let xi = clamp(aad_sanitize_f32(hg_asymmetry, -0.25), -0.95, 0.95);
    let g = clamp(abs(aad_sanitize_f32(phase_rad, 0.0)), 0.0, AAD_PI);
    let denom_base = max(1.0 + xi * xi + 2.0 * xi * cos(g), AAD_EPS);
    return (1.0 - xi * xi) / aad_safe_pow(denom_base, 1.5);
}

fn aad_hapke_lunar_reflectance(
    mu0: f32,
    mu: f32,
    phase_rad: f32,
    single_scatter_albedo: f32,
    b0: f32,
    h_surge: f32,
    hg_asymmetry: f32
) -> f32 {
    let m0 = clamp(aad_sanitize_f32(mu0, 0.0), 0.0, 1.0);
    let m = clamp(aad_sanitize_f32(mu, 0.0), 0.0, 1.0);
    if (m0 <= 0.0 || m <= 0.0) {
        return 0.0;
    }
    let w = clamp(aad_sanitize_f32(single_scatter_albedo, 0.0), 0.0, 0.9999);
    let lommel_seeliger = m0 / max(m0 + m, AAD_EPS);
    let surge = aad_hapke_opposition_surge(phase_rad, b0, h_surge);
    let p_g = aad_hapke_hg_phase(phase_rad, hg_asymmetry);
    let h0 = aad_hapke_h_function(m0, w);
    let h1 = aad_hapke_h_function(m, w);
    let bracket = max((1.0 + surge) * p_g + h0 * h1 - 1.0, 0.0);
    return (w * 0.25 * AAD_INV_PI) * lommel_seeliger * bracket;
}

fn aad_lunar_earthshine_rgb(
    normal_w: vec3<f32>,
    earth_dir_w: vec3<f32>,
    mu0: f32,
    earth_illum_frac: f32,
    strength: f32
) -> vec3<f32> {
    let n = aad_safe_normalize3(normal_w, vec3<f32>(0.0, 1.0, 0.0));
    let e_dir = aad_safe_normalize3(earth_dir_w, vec3<f32>(0.0, 1.0, 0.0));
    let n_dot_e = max(dot(n, e_dir), 0.0);
    let night_mask = 1.0 - smoothstep(-0.08, 0.25, aad_sanitize_f32(mu0, 0.0));
    let earth_phase = clamp(aad_sanitize_f32(earth_illum_frac, 0.0), 0.0, 1.0);
    let gain = max(aad_sanitize_f32(strength, 0.0), 0.0);
    let earth_tint = vec3<f32>(0.58, 0.74, 1.0);
    return earth_tint * (n_dot_e * night_mask * earth_phase * gain);
}

fn aad_eval_lunar_radiance(
    normal_w: vec3<f32>,
    sun_dir_w: vec3<f32>,
    view_dir_w: vec3<f32>,
    earth_dir_w: vec3<f32>,
    sun_irradiance_rgb: vec3<f32>,
    params: AadHapkeParams
) -> vec3<f32> {
    let n = aad_safe_normalize3(normal_w, vec3<f32>(0.0, 1.0, 0.0));
    let l = aad_safe_normalize3(sun_dir_w, vec3<f32>(0.0, 1.0, 0.0));
    let v = aad_safe_normalize3(view_dir_w, vec3<f32>(0.0, 0.0, 1.0));
    let mu0 = dot(n, l);
    let mu = dot(n, v);
    let phase_rad = aad_safe_acos(dot(l, v));
    let brdf = aad_hapke_lunar_reflectance(
        mu0,
        mu,
        phase_rad,
        params.single_scatter_albedo,
        params.opposition_b0,
        params.opposition_h,
        params.hg_asymmetry
    );
    let regolith_tint = vec3<f32>(1.04, 0.99, 0.92);
    let direct = sun_irradiance_rgb * regolith_tint * brdf;
    let earthshine = aad_lunar_earthshine_rgb(
        n,
        earth_dir_w,
        mu0,
        params.earth_illum_frac,
        params.earthshine_strength
    );
    return max(direct + earthshine, vec3<f32>(0.0));
}

// ---------------------------------------------------------------------------
// Gaia PSF starfield & integer-seeded atmospheric scintillation
// ---------------------------------------------------------------------------

fn aad_moffat_psf(r_px: f32, alpha_px: f32, beta: f32) -> f32 {
    let a = max(aad_sanitize_f32(alpha_px, 1.0), 0.1);
    let b = max(aad_sanitize_f32(beta, 2.5), 1.15);
    let r = max(aad_sanitize_f32(r_px, 0.0), 0.0);
    let ratio = r / a;
    let norm = (b - 1.0) / max(AAD_PI * a * a, AAD_EPS);
    return norm * aad_safe_pow(1.0 + ratio * ratio, -b);
}

fn aad_airy_core_psf(r_px: f32, scale_px: f32) -> f32 {
    let s = max(aad_sanitize_f32(scale_px, 1.0), 0.1);
    let x = max(aad_sanitize_f32(r_px, 0.0), 0.0) / s;
    let x2 = x * x;
    let small = 1.0
        - x2 * 0.125
        + x2 * x2 * (1.0 / 192.0)
        - x2 * x2 * x2 * (1.0 / 9216.0);
    let xs = max(x, 1.0);
    let asymp = (2.0 / xs) * aad_safe_sqrt(2.0 / (AAD_PI * xs)) * cos(xs - 0.75 * AAD_PI);
    let blend = smoothstep(2.4, 3.3, x);
    let jinc = mix(small, asymp, blend);
    return clamp(jinc * jinc, 0.0, 1.0);
}

fn aad_star_scintillation(star_seed: u32, frame_idx: u32, elev_sin: f32, time_s: f32) -> f32 {
    let elev = clamp(aad_sanitize_f32(elev_sin, 0.5), 0.0, 1.0);
    let airmass = 1.0 / max(elev + 0.025 * exp(-11.0 * elev), 0.08);
    let sigma = clamp(0.06 * aad_safe_pow(airmass, 0.9166667), 0.02, 0.42);
    let t = aad_sanitize_f32(time_s, 0.0) * 6.5;
    let tf = floor(t);
    let frac = t - tf;
    let u = frac * frac * (3.0 - 2.0 * frac);
    let k0 = bitcast<u32>(i32(tf));
    let n0 = aad_u32_to_u01(aad_hash2u(star_seed ^ frame_idx, k0, 0x51A7BEEFu)) * 2.0 - 1.0;
    let n1 = aad_u32_to_u01(aad_hash2u(star_seed ^ frame_idx, k0 + 1u, 0x51A7BEEFu)) * 2.0 - 1.0;
    let n_fast = aad_u32_to_u01(aad_hash2u(star_seed, k0 * 3u + 17u, 0x2F6E2B1u)) * 2.0 - 1.0;
    let flicker = mix(n0, n1, u) * 0.72 + n_fast * 0.28;
    return max(1.0 + sigma * flicker, 0.25);
}

fn aad_blackbody_star_rgb(temp_k: f32) -> vec3<f32> {
    let tk = clamp(aad_sanitize_f32(temp_k, 5778.0), 2000.0, 40000.0) * 0.01;
    var r = 1.0;
    var g = 1.0;
    var b = 1.0;
    if (tk <= 66.0) {
        r = 1.0;
        g = clamp((99.47080258 * log(max(tk, 1.0)) - 161.11956817) / 255.0, 0.0, 1.0);
        if (tk <= 19.0) {
            b = 0.0;
        } else {
            b = clamp((138.51773122 * log(max(tk - 10.0, 1.0)) - 305.04479273) / 255.0, 0.0, 1.0);
        }
    } else {
        r = clamp((329.69872745 * aad_safe_pow(tk - 60.0, -0.13320476)) / 255.0, 0.0, 1.0);
        g = clamp((288.12216953 * aad_safe_pow(tk - 60.0, -0.07551485)) / 255.0, 0.0, 1.0);
        b = 1.0;
    }
    return aad_safe_pow3(vec3<f32>(r, g, b), vec3<f32>(2.2));
}

fn aad_eval_gaia_star_psf(
    ray_dir: vec3<f32>,
    star_dir: vec3<f32>,
    flux_linear: f32,
    temp_k: f32,
    angular_sigma_rad: f32,
    star_seed: u32,
    frame_idx: u32,
    time_s: f32
) -> vec3<f32> {
    let rd = aad_safe_normalize3(ray_dir, vec3<f32>(0.0, 1.0, 0.0));
    let sd = aad_safe_normalize3(star_dir, vec3<f32>(0.0, 1.0, 0.0));
    let ang = aad_safe_acos(dot(rd, sd));
    let sig = max(aad_sanitize_f32(angular_sigma_rad, 0.0012), 1.0e-4);
    let r_rel = ang / sig;
    let moffat = aad_moffat_psf(r_rel, 1.35, 2.8);
    let airy = aad_airy_core_psf(r_rel, 0.65);
    let psf = moffat * 0.55 + airy * 0.45;
    let scint = aad_star_scintillation(star_seed, frame_idx, sd.y, time_s);
    let chromatic = aad_blackbody_star_rgb(temp_k);
    return chromatic * (max(aad_sanitize_f32(flux_linear, 0.0), 0.0) * psf * scint);
}

// ---------------------------------------------------------------------------
// 4D Aurora & mesospheric airglow
// ---------------------------------------------------------------------------

fn aad_asym_gaussian(x: f32, center: f32, sigma_low: f32, sigma_high: f32) -> f32 {
    let d = x - center;
    let s = max(select(sigma_high, sigma_low, d < 0.0), AAD_EPS);
    let z = d / s;
    return exp(-z * z);
}

fn aad_aurora_emission_rgb(altitude_km: f32, solar_kp_index: f32) -> vec3<f32> {
    let alt = aad_sanitize_f32(altitude_km, -1.0);
    let kp = clamp(aad_sanitize_f32(solar_kp_index, 0.0), 0.0, 9.0);
    if (alt <= 0.0 || kp <= 0.0) {
        return vec3<f32>(0.0);
    }
    let kp_norm = kp / 9.0;
    let act_gain = 0.25 + 1.75 * kp_norm;

    // 557.7 nm [OI] green line peaking near 112 km (100-130 km band)
    let oi_5577 = aad_asym_gaussian(alt, 112.0, 12.0, 26.0) * (0.65 + 0.85 * kp_norm);
    // 630.0 nm [OI] red line peaking near 255 km (220-300 km band)
    let oi_6300 = aad_asym_gaussian(alt, 255.0, 34.0, 58.0) * (0.35 + 1.25 * kp_norm);
    // 427.8 nm N2+ violet lower-fringe emission near 96 km
    let n2_4278 = aad_asym_gaussian(alt, 96.0, 8.0, 16.0) * (0.15 + 1.15 * kp_norm * kp_norm);

    let col_green = vec3<f32>(0.14, 0.96, 0.28) * oi_5577;
    let col_red = vec3<f32>(0.95, 0.14, 0.08) * oi_6300;
    let col_violet = vec3<f32>(0.34, 0.12, 0.98) * n2_4278;
    return (col_green + col_red + col_violet) * act_gain;
}

fn aad_eval_4d_aurora_curtain(
    ray_dir: vec3<f32>,
    time_s: f32,
    solar_kp_index: f32,
    latitude_rad: f32,
    seed: u32
) -> vec3<f32> {
    let rd = aad_safe_normalize3(ray_dir, vec3<f32>(0.0, 1.0, 0.0));
    let kp = clamp(aad_sanitize_f32(solar_kp_index, 0.0), 0.0, 9.0);
    if (rd.y <= 0.02 || kp <= 0.1) {
        return vec3<f32>(0.0);
    }
    let lat_deg = abs(aad_sanitize_f32(latitude_rad, 1.15) * AAD_RAD_TO_DEG);
    let oval_center = 69.0 - 2.2 * kp;
    let oval_weight = exp(-((lat_deg - oval_center) * (lat_deg - oval_center)) / 180.0);
    let t = aad_sanitize_f32(time_s, 0.0);
    let inv_y = 1.0 / max(rd.y, 0.08);
    var accum = vec3<f32>(0.0);
    let shell_min = 90.0;
    let shell_max = 310.0;
    let steps = 12u;
    let ds = (shell_max - shell_min) / f32(steps);
    for (var i = 0u; i < steps; i = i + 1u) {
        let alt_km = shell_min + (f32(i) + 0.5) * ds;
        let hit_xz = rd.xz * (alt_km * inv_y * 0.0085);
        let warp = aad_fbm_2d(hit_xz * 0.8 + vec2<f32>(t * 0.035, -t * 0.02), seed);
        let ridge_coord = hit_xz.y * 2.2 + warp * 2.4 + t * 0.04;
        let sheet = 1.0 - abs(aad_value_noise_2d(vec2<f32>(hit_xz.x * 1.4, ridge_coord), seed + 97u) * 2.0 - 1.0);
        let curtain = aad_safe_pow(clamp(sheet, 0.0, 1.0), 4.0);
        let rays = 0.55 + 0.45 * aad_value_noise_3d(vec3<f32>(hit_xz * 3.5, t * 0.18), seed + 313u);
        let emit = aad_aurora_emission_rgb(alt_km, kp);
        accum = accum + emit * (curtain * rays * 0.11);
    }
    let horizon_fade = smoothstep(0.02, 0.18, rd.y);
    return accum * (horizon_fade * oval_weight);
}

fn aad_mesospheric_airglow_rgb(
    ray_dir: vec3<f32>,
    sun_elev_sin: f32,
    time_s: f32,
    seed: u32
) -> vec3<f32> {
    let rd = aad_safe_normalize3(ray_dir, vec3<f32>(0.0, 1.0, 0.0));
    if (rd.y <= 0.0) {
        return vec3<f32>(0.0);
    }
    let night_gate = 1.0 - smoothstep(-0.18, -0.02, aad_sanitize_f32(sun_elev_sin, 0.0));
    let earth_r_km = 6371.0;
    let layer_h_km = 90.0;
    let ratio = earth_r_km / (earth_r_km + layer_h_km);
    let sin_z_sq = max(1.0 - rd.y * rd.y, 0.0);
    // Van Rhijn limb brightening factor capped smoothly near horizon
    let van_rhijn = 1.0 / max(aad_safe_sqrt(1.0 - ratio * ratio * sin_z_sq), 0.18);
    let t = aad_sanitize_f32(time_s, 0.0);
    let ripple = 0.8 + 0.2 * aad_value_noise_2d(rd.xz * 7.0 + vec2<f32>(t * 0.05, t * 0.03), seed + 701u);
    let base_rgb = vec3<f32>(0.0022, 0.0046, 0.0028);
    return base_rgb * (min(van_rhijn, 4.5) * ripple * night_gate);
}

// ---------------------------------------------------------------------------
// Rainbows (42 / 51 deg + Alexander's dark band), 22 deg halos, coronae, glory
// ---------------------------------------------------------------------------

fn aad_wavelength_nm_to_linear_rgb(lambda_nm: f32) -> vec3<f32> {
    let wl = clamp(aad_sanitize_f32(lambda_nm, 550.0), 380.0, 740.0);
    let t1 = (wl - 442.0) * select(0.0374, 0.0624, wl < 442.0);
    let t2 = (wl - 599.8) * select(0.0323, 0.0264, wl < 599.8);
    let t3 = (wl - 501.1) * select(0.0382, 0.0490, wl < 501.1);
    let x = 0.362 * exp(-0.5 * t1 * t1)
        + 1.056 * exp(-0.5 * t2 * t2)
        - 0.065 * exp(-0.5 * t3 * t3);
    let u1 = (wl - 568.8) * select(0.0247, 0.0213, wl < 568.8);
    let u2 = (wl - 530.9) * select(0.0322, 0.0613, wl < 530.9);
    let y = 0.821 * exp(-0.5 * u1 * u1) + 0.286 * exp(-0.5 * u2 * u2);
    let v1 = (wl - 437.0) * select(0.0278, 0.0845, wl < 437.0);
    let v2 = (wl - 459.0) * select(0.0725, 0.0385, wl < 459.0);
    let z = 1.217 * exp(-0.5 * v1 * v1) + 0.681 * exp(-0.5 * v2 * v2);
    let r = 3.2406 * x - 1.5372 * y - 0.4986 * z;
    let g = -0.9689 * x + 1.8758 * y + 0.0415 * z;
    let b = 0.0557 * x - 0.2040 * y + 1.0570 * z;
    return max(vec3<f32>(r, g, b), vec3<f32>(0.0));
}

fn aad_eval_rainbow_rgb(
    ray_dir: vec3<f32>,
    sun_dir: vec3<f32>,
    droplet_density: f32
) -> AadRainbowResult {
    let rd = aad_safe_normalize3(ray_dir, vec3<f32>(0.0, 1.0, 0.0));
    let sd = aad_safe_normalize3(sun_dir, vec3<f32>(0.0, 1.0, 0.0));
    let dens = clamp(aad_sanitize_f32(droplet_density, 0.0), 0.0, 1.0);
    let theta_deg = aad_safe_acos(dot(rd, -sd)) * AAD_RAD_TO_DEG;

    // Primary bow: red outer ~42.4 deg, violet inner ~40.6 deg
    let pri_t = (theta_deg - 40.5) / 1.9;
    let pri_d = (theta_deg - 41.55) / 1.05;
    let pri_env = exp(-(pri_d * pri_d));
    let pri_wl = mix(415.0, 650.0, clamp(pri_t, 0.0, 1.0));
    let pri_rgb = aad_wavelength_nm_to_linear_rgb(pri_wl) * (pri_env * 0.85);

    // Secondary bow: reversed spectrum, red inner ~50.4 deg, violet outer ~53.2 deg
    let sec_t = (theta_deg - 50.2) / 3.0;
    let sec_d = (theta_deg - 51.65) / 1.55;
    let sec_env = exp(-(sec_d * sec_d));
    let sec_wl = mix(650.0, 415.0, clamp(sec_t, 0.0, 1.0));
    let sec_rgb = aad_wavelength_nm_to_linear_rgb(sec_wl) * (sec_env * 0.36);

    // Alexander's dark band between primary (~42.6 deg) and secondary (~50.1 deg)
    let band_in = smoothstep(42.2, 43.8, theta_deg);
    let band_out = 1.0 - smoothstep(48.8, 50.6, theta_deg);
    let dark_band = band_in * band_out;
    let trans = mix(1.0, 0.58, dark_band * dens);

    return AadRainbowResult((pri_rgb + sec_rgb) * dens, trans);
}

fn aad_eval_ice_halo_22_rgb(
    ray_dir: vec3<f32>,
    sun_dir: vec3<f32>,
    cirrus_density: f32
) -> vec3<f32> {
    let rd = aad_safe_normalize3(ray_dir, vec3<f32>(0.0, 1.0, 0.0));
    let sd = aad_safe_normalize3(sun_dir, vec3<f32>(0.0, 1.0, 0.0));
    let dens = clamp(aad_sanitize_f32(cirrus_density, 0.0), 0.0, 1.0);
    let theta_deg = aad_safe_acos(dot(rd, sd)) * AAD_RAD_TO_DEG;

    let inner_edge = smoothstep(21.4, 22.05, theta_deg);
    let outer_tail = exp(-max(theta_deg - 22.05, 0.0) / 1.65);
    let halo_mask = inner_edge * outer_tail;
    let wl = mix(645.0, 465.0, clamp((theta_deg - 21.7) / 2.2, 0.0, 1.0));
    let spectral = mix(aad_wavelength_nm_to_linear_rgb(wl), vec3<f32>(1.0), 0.42);

    // Horizontal parhelia (sundog) intensification at matched elevation
    let elev_diff = abs(rd.y - sd.y);
    let sundog_band = exp(-(elev_diff * elev_diff) / 0.0028);
    let sundog_d = (theta_deg - 22.35) / 1.15;
    let sundog_ang = exp(-(sundog_d * sundog_d));
    let parhelia = sundog_band * sundog_ang * 1.15;

    return spectral * (dens * (halo_mask * 0.55 + parhelia));
}

fn aad_eval_diffraction_corona_rgb(
    ray_dir: vec3<f32>,
    light_dir: vec3<f32>,
    droplet_radius_um: f32,
    cloud_opacity: f32
) -> vec3<f32> {
    let rd = aad_safe_normalize3(ray_dir, vec3<f32>(0.0, 1.0, 0.0));
    let ld = aad_safe_normalize3(light_dir, vec3<f32>(0.0, 1.0, 0.0));
    let r_um = clamp(aad_sanitize_f32(droplet_radius_um, 8.0), 1.5, 40.0);
    let op = clamp(aad_sanitize_f32(cloud_opacity, 0.0), 0.0, 1.0);
    let cos_theta = clamp(dot(rd, ld), -1.0, 1.0);
    let sin_theta = aad_safe_sqrt(1.0 - cos_theta * cos_theta);
    var wavelengths = array<f32, 5>(440.0, 490.0, 540.0, 595.0, 650.0);
    var rgb = vec3<f32>(0.0);
    for (var i = 0u; i < 5u; i = i + 1u) {
        let wl_um = wavelengths[i] * 0.001;
        let x = (AAD_TWO_PI * r_um / wl_um) * sin_theta;
        let ring = aad_airy_core_psf(x, 1.0);
        rgb = rgb + aad_wavelength_nm_to_linear_rgb(wavelengths[i]) * (ring * 0.24);
    }
    return rgb * op;
}

fn aad_eval_antisolar_glory_rgb(
    ray_dir: vec3<f32>,
    sun_dir: vec3<f32>,
    droplet_radius_um: f32,
    cloud_opacity: f32
) -> vec3<f32> {
    let rd = aad_safe_normalize3(ray_dir, vec3<f32>(0.0, 1.0, 0.0));
    let sd = aad_safe_normalize3(sun_dir, vec3<f32>(0.0, 1.0, 0.0));
    let r_um = clamp(aad_sanitize_f32(droplet_radius_um, 10.0), 2.0, 40.0);
    let op = clamp(aad_sanitize_f32(cloud_opacity, 0.0), 0.0, 1.0);
    let theta_rad = aad_safe_acos(dot(rd, -sd));
    let env = exp(-(theta_rad * theta_rad) / 0.0065);
    var wavelengths = array<f32, 5>(450.0, 500.0, 550.0, 605.0, 655.0);
    var rgb = vec3<f32>(0.0);
    for (var i = 0u; i < 5u; i = i + 1u) {
        let wl_um = wavelengths[i] * 0.001;
        let k_r = (AAD_TWO_PI * r_um / wl_um) * theta_rad;
        let ring = 0.5 + 0.5 * cos(k_r - 0.5 * AAD_PI);
        let aureole = aad_airy_core_psf(k_r, 1.0);
        let intensity = aureole * 0.65 + ring * ring * 0.35 * smoothstep(0.015, 0.05, theta_rad);
        rgb = rgb + aad_wavelength_nm_to_linear_rgb(wavelengths[i]) * (intensity * 0.25);
    }
    return rgb * (env * op);
}

// ---------------------------------------------------------------------------
// Technical & Diagnostic Lenses
// ---------------------------------------------------------------------------

// CVD-safe Okabe-Ito 8-swatch palette (linear sRGB)
fn aad_okabe_ito_color(idx: u32) -> vec3<f32> {
    let i = idx & 7u;
    if (i == 0u) { return vec3<f32>(0.000, 0.000, 0.000); }
    if (i == 1u) { return vec3<f32>(0.791, 0.347, 0.000); }
    if (i == 2u) { return vec3<f32>(0.093, 0.456, 0.815); }
    if (i == 3u) { return vec3<f32>(0.000, 0.342, 0.171); }
    if (i == 4u) { return vec3<f32>(0.871, 0.776, 0.054); }
    if (i == 5u) { return vec3<f32>(0.000, 0.168, 0.445); }
    if (i == 6u) { return vec3<f32>(0.665, 0.112, 0.000); }
    return vec3<f32>(0.604, 0.191, 0.386);
}

// Viridis CVD-safe perceptually uniform ramp (linear sRGB)
fn aad_viridis_ramp(t_in: f32) -> vec3<f32> {
    let t = clamp(aad_sanitize_f32(t_in, 0.0), 0.0, 1.0);
    let c0 = vec3<f32>(0.060, 0.002, 0.104);
    let c1 = vec3<f32>(0.050, 0.095, 0.258);
    let c2 = vec3<f32>(0.015, 0.258, 0.268);
    let c3 = vec3<f32>(0.088, 0.448, 0.162);
    let c4 = vec3<f32>(0.425, 0.655, 0.042);
    let c5 = vec3<f32>(0.985, 0.812, 0.018);
    if (t < 0.2) { return mix(c0, c1, t * 5.0); }
    if (t < 0.4) { return mix(c1, c2, (t - 0.2) * 5.0); }
    if (t < 0.6) { return mix(c2, c3, (t - 0.4) * 5.0); }
    if (t < 0.8) { return mix(c3, c4, (t - 0.6) * 5.0); }
    return mix(c4, c5, (t - 0.8) * 5.0);
}

// World-space MSDF 3D typography
fn aad_msdf_median(rgb: vec3<f32>) -> f32 {
    return max(min(rgb.x, rgb.y), min(max(rgb.x, rgb.y), rgb.z));
}

fn aad_msdf_alpha(msdf_sample: vec3<f32>, screen_px_range: f32, edge_threshold: f32) -> f32 {
    let sd = aad_msdf_median(msdf_sample);
    let rng = max(aad_sanitize_f32(screen_px_range, 1.0), 1.0);
    let thresh = clamp(aad_sanitize_f32(edge_threshold, 0.5), 0.05, 0.95);
    let screen_px_dist = rng * (sd - thresh);
    return clamp(screen_px_dist + 0.5, 0.0, 1.0);
}

fn aad_msdf_screen_px_range_auto(uv: vec2<f32>, atlas_size_px: vec2<f32>, px_range: f32) -> f32 {
    let duv = max(fwidth(uv), vec2<f32>(AAD_EPS));
    let unit_range = vec2<f32>(max(px_range, 0.5)) / max(atlas_size_px, vec2<f32>(1.0));
    let screen_tex_size = vec2<f32>(1.0) / duv;
    return max(0.5 * dot(unit_range, screen_tex_size), 1.0);
}

fn aad_msdf_alpha_auto(
    msdf_sample: vec3<f32>,
    uv: vec2<f32>,
    atlas_size_px: vec2<f32>,
    px_range: f32,
    edge_threshold: f32
) -> f32 {
    let duv = max(fwidth(uv), vec2<f32>(AAD_EPS));
    let unit_range = vec2<f32>(max(px_range, 0.5)) / max(atlas_size_px, vec2<f32>(1.0));
    let screen_tex_size = vec2<f32>(1.0) / duv;
    let screen_px_range = max(0.5 * dot(unit_range, screen_tex_size), 1.0);
    return aad_msdf_alpha(msdf_sample, screen_px_range, edge_threshold);
}

// Barycentric wireframes & Hidden-Line Removal (HLR)
fn aad_barycentric_wireframe_alpha(
    bary: vec3<f32>,
    bary_fw: vec3<f32>,
    line_width_px: f32
) -> f32 {
    let d = max(bary_fw, vec3<f32>(AAD_EPS));
    let w = max(aad_sanitize_f32(line_width_px, 1.0), 0.25);
    let edge = smoothstep(d * (w * 0.5), d * (w + 0.75), bary);
    return 1.0 - min(edge.x, min(edge.y, edge.z));
}

fn aad_barycentric_wireframe_alpha_auto(bary: vec3<f32>, line_width_px: f32) -> f32 {
    let fw = fwidth(bary);
    return aad_barycentric_wireframe_alpha(bary, fw, line_width_px);
}

fn aad_hlr_line_alpha(
    bary: vec3<f32>,
    bary_fw: vec3<f32>,
    frag_depth: f32,
    scene_depth: f32,
    depth_bias: f32,
    line_width_px: f32,
    hidden_alpha: f32
) -> f32 {
    let wire = aad_barycentric_wireframe_alpha(bary, bary_fw, line_width_px);
    let is_visible = aad_sanitize_f32(frag_depth, 1.0)
        <= aad_sanitize_f32(scene_depth, 1.0) + max(aad_sanitize_f32(depth_bias, 0.0005), 0.0);
    let depth_gate = select(clamp(hidden_alpha, 0.0, 1.0), 1.0, is_visible);
    return wire * depth_gate;
}

fn aad_hlr_line_alpha_reverse_z(
    bary: vec3<f32>,
    bary_fw: vec3<f32>,
    frag_depth: f32,
    scene_depth: f32,
    depth_bias: f32,
    line_width_px: f32,
    hidden_alpha: f32
) -> f32 {
    let wire = aad_barycentric_wireframe_alpha(bary, bary_fw, line_width_px);
    let is_visible = aad_sanitize_f32(frag_depth, 0.0)
        >= aad_sanitize_f32(scene_depth, 0.0) - max(aad_sanitize_f32(depth_bias, 0.0005), 0.0);
    let depth_gate = select(clamp(hidden_alpha, 0.0, 1.0), 1.0, is_visible);
    return wire * depth_gate;
}

// SDF cross-section cap + dual-angle procedural technical hatching
fn aad_sdf_cross_section_hatch(
    world_pos: vec3<f32>,
    plane_normal: vec3<f32>,
    plane_offset: f32,
    sdf_val: f32,
    hatch_spacing_m: f32,
    hatch_fw: f32,
    cap_color: vec3<f32>,
    ink_color: vec3<f32>
) -> vec4<f32> {
    let n = aad_safe_normalize3(plane_normal, vec3<f32>(0.0, 1.0, 0.0));
    let up_ref = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(n.y) > 0.9);
    let t = aad_safe_normalize3(cross(up_ref, n), vec3<f32>(1.0, 0.0, 0.0));
    let b = cross(n, t);
    let p_plane = world_pos - n * (dot(world_pos, n) - plane_offset);
    let u = dot(p_plane, t);
    let v = dot(p_plane, b);
    let spacing = max(aad_sanitize_f32(hatch_spacing_m, 0.08), 0.002);
    let fw = max(aad_sanitize_f32(hatch_fw, 0.02), AAD_EPS);

    let phase_a = (u + v) * (0.70710678 / spacing);
    let dist_a = abs(fract(phase_a - 0.5) - 0.5);
    let line_a = 1.0 - smoothstep(0.08, 0.08 + fw, dist_a);

    let phase_b = (u - v) * (0.70710678 / (spacing * 1.41421356));
    let dist_b = abs(fract(phase_b - 0.5) - 0.5);
    let deep_mask = smoothstep(0.02, 0.14, -aad_sanitize_f32(sdf_val, 0.0));
    let line_b = (1.0 - smoothstep(0.07, 0.07 + fw, dist_b)) * deep_mask * 0.65;

    let rim_band = 1.0 - smoothstep(0.0, spacing * 0.25, abs(aad_sanitize_f32(sdf_val, 1.0)));
    let ink_mask = clamp(max(max(line_a, line_b), rim_band * 0.9), 0.0, 1.0);
    let inside = select(0.0, 1.0, aad_sanitize_f32(sdf_val, 1.0) <= 0.0);
    return vec4<f32>(mix(cap_color, ink_color, ink_mask), inside);
}

// Jump Flood Algorithm (JFA) selection outline step & resolve
fn aad_jfa_step_candidate(
    current_uv: vec2<f32>,
    current_seed_uv: vec2<f32>,
    best_dist_sq: f32,
    candidate_seed_uv: vec2<f32>,
    candidate_valid: u32
) -> AadJfaCandidate {
    var best_seed = current_seed_uv;
    var best_d2 = max(aad_sanitize_f32(best_dist_sq, 1.0e12), 0.0);
    var is_valid = select(0u, 1u, best_d2 < 1.0e11);
    if (candidate_valid != 0u) {
        let delta = candidate_seed_uv - current_uv;
        let d2 = dot(delta, delta);
        if (d2 < best_d2) {
            best_d2 = d2;
            best_seed = candidate_seed_uv;
            is_valid = 1u;
        }
    }
    return AadJfaCandidate(best_seed, best_d2, is_valid);
}

fn aad_jfa_outline_alpha(
    pixel_uv: vec2<f32>,
    nearest_seed_uv: vec2<f32>,
    seed_valid: u32,
    tex_size_px: vec2<f32>,
    inner_px: f32,
    outer_px: f32,
    inside_mask: f32
) -> f32 {
    if (seed_valid == 0u) {
        return 0.0;
    }
    let sz = max(tex_size_px, vec2<f32>(1.0));
    let dist_px = length((pixel_uv - nearest_seed_uv) * sz);
    let r_in = max(aad_sanitize_f32(inner_px, 0.0), 0.0);
    let r_out = max(aad_sanitize_f32(outer_px, 2.5), r_in + 0.5);
    let outer_edge = 1.0 - smoothstep(r_out - 0.75, r_out + 0.75, dist_px);
    let inner_edge = select(1.0, smoothstep(r_in - 0.5, r_in + 0.5, dist_px), r_in > 0.01);
    let exterior = 1.0 - clamp(aad_sanitize_f32(inside_mask, 0.0), 0.0, 1.0);
    return outer_edge * inner_edge * exterior;
}

// NDVI foliar health (zero-sum safe, strictly clamped [-1, 1]) + CVD-safe ramp
fn aad_compute_ndvi(nir: f32, red: f32) -> f32 {
    let n = aad_sanitize_f32(nir, 0.0);
    let r = aad_sanitize_f32(red, 0.0);
    let denom = n + r;
    if (abs(denom) <= AAD_EPS) {
        return 0.0;
    }
    return clamp((n - r) / denom, -1.0, 1.0);
}

fn aad_ndvi_ramp_cvd(ndvi: f32) -> vec3<f32> {
    let v = clamp(aad_sanitize_f32(ndvi, 0.0), -1.0, 1.0);
    let blue_water = aad_okabe_ito_color(5u);
    let orange_bare = aad_okabe_ito_color(1u);
    if (v < 0.0) {
        return mix(blue_water, orange_bare, smoothstep(-0.6, 0.0, v));
    }
    if (v < 0.2) {
        return mix(orange_bare, aad_viridis_ramp(0.25), smoothstep(0.0, 0.2, v));
    }
    return aad_viridis_ramp(mix(0.25, 1.0, clamp((v - 0.2) / 0.8, 0.0, 1.0)));
}

// Structural stress (von Mises) ramp with yield threshold highlight
fn aad_von_mises_stress_ramp(stress_pa: f32, yield_pa: f32) -> vec3<f32> {
    if (!((stress_pa == stress_pa) && (abs(stress_pa) <= 1.0e20))
        || !((yield_pa == yield_pa) && (abs(yield_pa) <= 1.0e20))
        || !(yield_pa > 0.0)) {
        return vec3<f32>(0.0);
    }
    let util = max(stress_pa, 0.0) / max(yield_pa, AAD_EPS);
    if (util <= 0.85) {
        return aad_viridis_ramp(util / 0.85);
    }
    let warn = aad_okabe_ito_color(6u);
    let fail = aad_okabe_ito_color(7u);
    return mix(warn, fail, smoothstep(0.85, 1.15, util));
}

// Epistemic maturity lens (Okabe-Ito CVD-safe palette)
fn aad_epistemic_maturity_color(maturity_kind: u32) -> vec3<f32> {
    if (maturity_kind == AAD_EPI_EMPIRICAL) { return aad_okabe_ito_color(3u); }
    if (maturity_kind == AAD_EPI_MODEL_ESTIMATE) { return aad_okabe_ito_color(5u); }
    if (maturity_kind == AAD_EPI_HYPOTHESIS) { return aad_okabe_ito_color(1u); }
    if (maturity_kind == AAD_EPI_COUNTERFACTUAL) { return aad_okabe_ito_color(7u); }
    return aad_okabe_ito_color(4u);
}

fn aad_apply_epistemic_lens(
    base_rgb: vec3<f32>,
    maturity_kind: u32,
    confidence: f32,
    world_pos: vec3<f32>,
    isoline_fw: f32
) -> vec4<f32> {
    let conf = clamp(aad_sanitize_f32(confidence, 0.5), 0.0, 1.0);
    let tint = aad_epistemic_maturity_color(maturity_kind);
    let field = length(world_pos) * 2.0;
    let fw = max(aad_sanitize_f32(isoline_fw, 0.02), AAD_EPS);
    let dist_px = abs(fract(field - 0.5) - 0.5) / fw;
    let contour = (1.0 - smoothstep(0.35, 1.35, dist_px)) * (1.0 - conf) * 0.35;
    let rgb = mix(base_rgb, tint, 0.42 + 0.25 * (1.0 - conf)) + tint * contour;
    let alpha = mix(0.38, 1.0, conf);
    return vec4<f32>(rgb, alpha);
}
