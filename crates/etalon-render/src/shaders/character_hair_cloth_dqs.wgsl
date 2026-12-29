// Copyright (c) 2026 Timothy Charles Holborn. Licensed under CC BY-NC-ND 4.0
//
// Characters, Skin, Eyes, Hair/Fur/Plumage, Woven Cloth, DQS + PSD WGSL Library.
// Zero non-ASCII. Zero sin/cos/fract hashing. All pow bases guarded >= 1e-6.

const CH_PI: f32 = 3.1415926535897932;
const CH_TWO_PI: f32 = 6.2831853071795865;
const CH_INV_PI: f32 = 0.3183098861837907;
const CH_EPS: f32 = 1.0e-6;
const CH_NORM_SQ_EPS: f32 = 1.0e-12;
const CH_SKIN_F0: f32 = 0.028;
const CH_MIN_ROUGHNESS: f32 = 0.045;

struct ChSkinParams {
    scatter_rgb: vec3<f32>,
    curvature: f32,
    albedo_rgb: vec3<f32>,
    thickness_m: f32,
    primary_roughness: f32,
    oil_roughness: f32,
    oil_weight: f32,
    pore_ao: f32,
    translucency_strength: f32,
    translucency_power: f32,
    translucency_distortion: f32,
    melanin_scale: f32,
};

struct ChEyeParams {
    iris_radius_uv: f32,
    pupil_radius_uv: f32,
    limbal_width_uv: f32,
    cornea_ior: f32,
    cornea_depth_uv: f32,
    tear_roughness: f32,
    tear_f0: f32,
    sclera_scatter: f32,
    iris_inner_rgb: vec3<f32>,
    limbal_darkening: f32,
    iris_outer_rgb: vec3<f32>,
    caustic_strength: f32,
};

struct ChHairParams {
    sigma_a_rgb: vec3<f32>,
    longitudinal_roughness: f32,
    azimuthal_roughness: f32,
    cuticle_tilt_rad: f32,
    ior: f32,
    glint_scale: f32,
    tip_taper: f32,
    plumage_iridescence: f32,
    iridescence_thickness_nm: f32,
    pad0: f32,
};

struct ChClothParams {
    warp_color_rgb: vec3<f32>,
    sheen_roughness: f32,
    weft_color_rgb: vec3<f32>,
    anisotropy: f32,
    sheen_color_rgb: vec3<f32>,
    sheen_strength: f32,
    yarn_twist_deg: f32,
    knit_density: f32,
    warp_weight: f32,
    diffuse_wrap: f32,
};

struct ChDualQuat {
    real: vec4<f32>,
    dual: vec4<f32>,
};

struct ChPsdDelta {
    pos_delta: vec3<f32>,
    weight: f32,
    nrm_delta: vec3<f32>,
    pad0: f32,
};

struct ChSkinnedVertex {
    position: vec3<f32>,
    normal: vec3<f32>,
};

fn ch_is_finite_f32(x: f32) -> bool {
    return (x == x) && (abs(x) < 3.4e38);
}

fn ch_sanitize_f32(x: f32, fallback: f32) -> f32 {
    return select(fallback, x, ch_is_finite_f32(x));
}

fn ch_sanitize_vec3(v: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        ch_sanitize_f32(v.x, fallback.x),
        ch_sanitize_f32(v.y, fallback.y),
        ch_sanitize_f32(v.z, fallback.z)
    );
}

fn ch_sanitize_vec4(v: vec4<f32>, fallback: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(
        ch_sanitize_f32(v.x, fallback.x),
        ch_sanitize_f32(v.y, fallback.y),
        ch_sanitize_f32(v.z, fallback.z),
        ch_sanitize_f32(v.w, fallback.w)
    );
}

fn ch_safe_pow(base_val: f32, exp_val: f32) -> f32 {
    let b = max(ch_sanitize_f32(base_val, 0.0), CH_EPS);
    let e = ch_sanitize_f32(exp_val, 1.0);
    return ch_sanitize_f32(pow(b, e), 0.0);
}

fn ch_safe_pow3(base_val: vec3<f32>, exp_val: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        ch_safe_pow(base_val.x, exp_val.x),
        ch_safe_pow(base_val.y, exp_val.y),
        ch_safe_pow(base_val.z, exp_val.z)
    );
}

fn ch_safe_div(num: f32, den: f32, fallback: f32) -> f32 {
    if (!ch_is_finite_f32(den) || abs(den) < CH_EPS) {
        return fallback;
    }
    return ch_sanitize_f32(num / den, fallback);
}

fn ch_safe_normalize3(v: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let sv = ch_sanitize_vec3(v, fallback);
    let len_sq = dot(sv, sv);
    if (!ch_is_finite_f32(len_sq) || len_sq < CH_NORM_SQ_EPS) {
        return fallback;
    }
    return sv * inverseSqrt(len_sq);
}

fn ch_safe_normalize4(q: vec4<f32>, fallback: vec4<f32>) -> vec4<f32> {
    let sq = ch_sanitize_vec4(q, fallback);
    let len_sq = dot(sq, sq);
    if (!ch_is_finite_f32(len_sq) || len_sq < CH_NORM_SQ_EPS) {
        return fallback;
    }
    return sq * inverseSqrt(len_sq);
}

fn ch_safe_acos(x: f32) -> f32 {
    return acos(clamp(ch_sanitize_f32(x, 0.0), -1.0, 1.0));
}

fn ch_safe_asin(x: f32) -> f32 {
    return asin(clamp(ch_sanitize_f32(x, 0.0), -1.0, 1.0));
}

fn ch_safe_atan2(y: f32, x: f32) -> f32 {
    let sy = ch_sanitize_f32(y, 0.0);
    let sx = ch_sanitize_f32(x, 1.0);
    if (abs(sx) < CH_EPS && abs(sy) < CH_EPS) {
        return 0.0;
    }
    return ch_sanitize_f32(atan2(sy, sx), 0.0);
}

fn ch_fresnel_schlick(cos_theta: f32, f0: f32) -> f32 {
    let omc = clamp(1.0 - ch_sanitize_f32(cos_theta, 0.0), 0.0, 1.0);
    return f0 + (1.0 - f0) * ch_safe_pow(omc, 5.0);
}

fn ch_ggx_ndf(n_dot_h: f32, roughness: f32) -> f32 {
    let r = clamp(ch_sanitize_f32(roughness, 0.5), CH_MIN_ROUGHNESS, 1.0);
    let a = r * r;
    let a2 = a * a;
    let nh = clamp(ch_sanitize_f32(n_dot_h, 0.0), 0.0, 1.0);
    let d = nh * nh * (a2 - 1.0) + 1.0;
    return a2 / max(CH_PI * d * d, CH_EPS);
}

fn ch_smith_ggx_vis(n_dot_v: f32, n_dot_l: f32, roughness: f32) -> f32 {
    let r = clamp(ch_sanitize_f32(roughness, 0.5), CH_MIN_ROUGHNESS, 1.0);
    let a = r * r;
    let a2 = a * a;
    let nv = clamp(ch_sanitize_f32(n_dot_v, 0.0), CH_EPS, 1.0);
    let nl = clamp(ch_sanitize_f32(n_dot_l, 0.0), CH_EPS, 1.0);
    let g_v = nl * sqrt(max(nv * nv * (1.0 - a2) + a2, CH_EPS));
    let g_l = nv * sqrt(max(nl * nl * (1.0 - a2) + a2, CH_EPS));
    return 0.5 / max(g_v + g_l, CH_EPS);
}

// ---------------------------------------------------------------------------
// 1. SSSS Skin Fallback (H1-H3) and Hybrid ReSTIR SSS (H4-H6)
// ---------------------------------------------------------------------------

// Analytic Jimenez/Penner pre-integrated curvature LUT approximation (H1-H3).
fn ch_skin_preintegrated_lut_rgb(n_dot_l: f32, curvature: f32, scatter_rgb: vec3<f32>) -> vec3<f32> {
    let nl = clamp(ch_sanitize_f32(n_dot_l, 0.0), -1.0, 1.0);
    let curv = clamp(ch_sanitize_f32(curvature, 0.0), 0.0, 4.0);
    let sc = clamp(ch_sanitize_vec3(scatter_rgb, vec3<f32>(1.0, 0.35, 0.18)), vec3<f32>(CH_EPS), vec3<f32>(2.0));
    let w = sc * (0.28 + 0.48 * curv);
    let wrap = clamp((vec3<f32>(nl) + w) / (vec3<f32>(1.0) + w), vec3<f32>(0.0), vec3<f32>(1.0));
    let band_shift = (vec3<f32>(1.0) - wrap) * wrap * curv * sc;
    let red_bleed = exp(-vec3<f32>(nl + 0.35) * vec3<f32>(nl + 0.35) / max(vec3<f32>(0.18) + 0.45 * sc, vec3<f32>(CH_EPS)));
    let profile = clamp(wrap * wrap * (vec3<f32>(3.0) - 2.0 * wrap) + 0.14 * band_shift + 0.09 * curv * sc * red_bleed, vec3<f32>(0.0), vec3<f32>(1.0));
    return profile;
}

// Burley normalized diffusion profile R(r) for Hybrid ReSTIR SSS (H4-H6).
fn ch_burley_diffusion_profile(r_m: f32, d_rgb: vec3<f32>) -> vec3<f32> {
    let r = max(ch_sanitize_f32(r_m, 0.0), CH_EPS);
    let d = max(ch_sanitize_vec3(d_rgb, vec3<f32>(0.00367, 0.00137, 0.00068)), vec3<f32>(CH_EPS));
    let term1 = exp(-vec3<f32>(r) / d);
    let term2 = exp(-vec3<f32>(r) / (3.0 * d));
    let denom = max(8.0 * CH_PI * d * r, vec3<f32>(CH_EPS));
    return clamp((term1 + term2) / denom, vec3<f32>(0.0), vec3<f32>(1.0e5));
}

// Jimenez 6-Gaussian sum-of-Gaussians skin diffusion kernel (radius in mm).
fn ch_jimenez_sum_gaussians_rgb(r_mm: f32) -> vec3<f32> {
    let r2 = max(ch_sanitize_f32(r_mm, 0.0), 0.0);
    let r_sq = r2 * r2;
    let w0 = vec3<f32>(0.233, 0.455, 0.649);
    let w1 = vec3<f32>(0.100, 0.336, 0.344);
    let w2 = vec3<f32>(0.118, 0.198, 0.000);
    let w3 = vec3<f32>(0.113, 0.007, 0.007);
    let w4 = vec3<f32>(0.358, 0.004, 0.000);
    let w5 = vec3<f32>(0.078, 0.000, 0.000);
    let g0 = exp(-r_sq / (2.0 * 0.0064)) / (CH_TWO_PI * 0.0064);
    let g1 = exp(-r_sq / (2.0 * 0.0484)) / (CH_TWO_PI * 0.0484);
    let g2 = exp(-r_sq / (2.0 * 0.1870)) / (CH_TWO_PI * 0.1870);
    let g3 = exp(-r_sq / (2.0 * 0.5670)) / (CH_TWO_PI * 0.5670);
    let g4 = exp(-r_sq / (2.0 * 1.9900)) / (CH_TWO_PI * 1.9900);
    let g5 = exp(-r_sq / (2.0 * 7.4100)) / (CH_TWO_PI * 7.4100);
    return w0 * g0 + w1 * g1 + w2 * g2 + w3 * g3 + w4 * g4 + w5 * g5;
}

fn ch_restir_sss_diffusion_weight(r_m: f32, scatter_d_rgb: vec3<f32>, use_burley: bool) -> vec3<f32> {
    if (use_burley) {
        return ch_burley_diffusion_profile(r_m, scatter_d_rgb);
    }
    return ch_jimenez_sum_gaussians_rgb(r_m * 1000.0);
}

fn ch_restir_sss_sample_pdf(r_m: f32, d_avg: f32) -> f32 {
    let r = max(ch_sanitize_f32(r_m, 0.0), 0.0);
    let d = max(ch_sanitize_f32(d_avg, 0.002), CH_EPS);
    return 0.25 * exp(-r / d) / d + 0.75 * exp(-r / (3.0 * d)) / (3.0 * d);
}

fn ch_skin_back_translucency(n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, params: ChSkinParams) -> vec3<f32> {
    let nn = ch_safe_normalize3(n, vec3<f32>(0.0, 1.0, 0.0));
    let nv = ch_safe_normalize3(v, vec3<f32>(0.0, 0.0, 1.0));
    let nl = ch_safe_normalize3(l, vec3<f32>(0.0, 1.0, 0.0));
    let back_dir = -ch_safe_normalize3(nl + nn * params.translucency_distortion, nl);
    let v_dot_back = clamp(dot(nv, back_dir), 0.0, 1.0);
    let lobe = ch_safe_pow(v_dot_back, max(params.translucency_power, 0.5));
    let sc = max(ch_sanitize_vec3(params.scatter_rgb, vec3<f32>(1.0, 0.3, 0.15)), vec3<f32>(CH_EPS));
    let atten = exp(-max(params.thickness_m, 0.0) / max(sc * 0.025, vec3<f32>(CH_EPS)));
    return sc * lobe * atten * max(params.translucency_strength, 0.0);
}

// ---------------------------------------------------------------------------
// 2. Dual-Lobe Skin Pore Specular (tight F0=0.028 + oil sheen)
// ---------------------------------------------------------------------------

fn ch_skin_dual_lobe_specular(n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, params: ChSkinParams) -> f32 {
    let nn = ch_safe_normalize3(n, vec3<f32>(0.0, 1.0, 0.0));
    let nv = ch_safe_normalize3(v, vec3<f32>(0.0, 0.0, 1.0));
    let nl = ch_safe_normalize3(l, vec3<f32>(0.0, 1.0, 0.0));
    let n_dot_l = clamp(dot(nn, nl), 0.0, 1.0);
    let n_dot_v = clamp(dot(nn, nv), CH_EPS, 1.0);
    if (n_dot_l <= 0.0) {
        return 0.0;
    }
    let h = ch_safe_normalize3(nl + nv, nn);
    let n_dot_h = clamp(dot(nn, h), 0.0, 1.0);
    let v_dot_h = clamp(dot(nv, h), 0.0, 1.0);
    let f_epidermis = ch_fresnel_schlick(v_dot_h, CH_SKIN_F0);
    let d_primary = ch_ggx_ndf(n_dot_h, params.primary_roughness);
    let vis_primary = ch_smith_ggx_vis(n_dot_v, n_dot_l, params.primary_roughness);
    let d_oil = ch_ggx_ndf(n_dot_h, params.oil_roughness);
    let vis_oil = ch_smith_ggx_vis(n_dot_v, n_dot_l, params.oil_roughness);
    let w_oil = clamp(ch_sanitize_f32(params.oil_weight, 0.25), 0.0, 1.0);
    let spec = f_epidermis * ((1.0 - w_oil) * d_primary * vis_primary + w_oil * d_oil * vis_oil);
    let ao = clamp(ch_sanitize_f32(params.pore_ao, 1.0), 0.05, 1.0);
    return ch_sanitize_f32(spec * n_dot_l * ao, 0.0);
}

fn ch_skin_shade_hybrid(
    n: vec3<f32>,
    v: vec3<f32>,
    l: vec3<f32>,
    l_radiance: vec3<f32>,
    params: ChSkinParams,
    tier_h4_h6: bool,
    sss_irradiance_rgb: vec3<f32>,
) -> vec3<f32> {
    let nn = ch_safe_normalize3(n, vec3<f32>(0.0, 1.0, 0.0));
    let nl = ch_safe_normalize3(l, vec3<f32>(0.0, 1.0, 0.0));
    let n_dot_l = dot(nn, nl);
    let albedo = max(ch_sanitize_vec3(params.albedo_rgb, vec3<f32>(0.5)), vec3<f32>(0.0))
        * clamp(ch_sanitize_f32(params.melanin_scale, 1.0), 0.05, 2.0);
    var diffuse_sss = ch_skin_preintegrated_lut_rgb(n_dot_l, params.curvature, params.scatter_rgb) * l_radiance;
    if (tier_h4_h6) {
        let burley_norm = ch_restir_sss_diffusion_weight(0.001, params.scatter_rgb * 0.004, true);
        let norm_w = burley_norm / max(burley_norm + vec3<f32>(1.0), vec3<f32>(CH_EPS));
        diffuse_sss = mix(diffuse_sss, max(ch_sanitize_vec3(sss_irradiance_rgb, diffuse_sss), vec3<f32>(0.0)), norm_w);
    }
    let spec = ch_skin_dual_lobe_specular(nn, v, nl, params) * l_radiance;
    let trans = ch_skin_back_translucency(nn, v, nl, params) * l_radiance * albedo;
    return ch_sanitize_vec3(albedo * CH_INV_PI * diffuse_sss + spec + trans, vec3<f32>(0.0));
}

// ---------------------------------------------------------------------------
// 3. Ocular Micro-Optics (corneal refraction, limbal ring, tear clearcoat)
// ---------------------------------------------------------------------------

fn ch_eye_corneal_refract_iris_uv(uv_centered: vec2<f32>, view_ts: vec3<f32>, params: ChEyeParams) -> vec2<f32> {
    let r_iris = max(ch_sanitize_f32(params.iris_radius_uv, 0.24), CH_EPS);
    let r_sq = dot(uv_centered, uv_centered);
    let dome_z = sqrt(max(r_iris * r_iris - r_sq, 0.0)) / r_iris;
    let n_dome = ch_safe_normalize3(vec3<f32>(uv_centered.x / r_iris, uv_centered.y / r_iris, max(dome_z, 0.15)), vec3<f32>(0.0, 0.0, 1.0));
    let v_in = -ch_safe_normalize3(view_ts, vec3<f32>(0.0, 0.0, 1.0));
    let eta = 1.0 / max(ch_sanitize_f32(params.cornea_ior, 1.376), 1.01);
    let cos_i = -dot(n_dome, v_in);
    let k = 1.0 - eta * eta * (1.0 - cos_i * cos_i);
    if (k <= 0.0) {
        return uv_centered;
    }
    let refr = eta * v_in + (eta * cos_i - sqrt(max(k, 0.0))) * n_dome;
    let z_step = max(abs(refr.z), 0.12);
    let depth = max(ch_sanitize_f32(params.cornea_depth_uv, 0.065), 0.0) * dome_z;
    return uv_centered + refr.xy * (depth / z_step);
}

fn ch_eye_limbal_mask(r_uv: f32, params: ChEyeParams) -> f32 {
    let r_iris = max(ch_sanitize_f32(params.iris_radius_uv, 0.24), CH_EPS);
    let w = max(ch_sanitize_f32(params.limbal_width_uv, 0.025), CH_EPS);
    let d = abs(r_uv - r_iris) / w;
    return exp(-d * d * 2.5);
}

fn ch_eye_tear_film_clearcoat(n_cornea: vec3<f32>, v: vec3<f32>, l: vec3<f32>, tear_roughness: f32, tear_f0: f32) -> f32 {
    let nc = ch_safe_normalize3(n_cornea, vec3<f32>(0.0, 0.0, 1.0));
    let nv = ch_safe_normalize3(v, vec3<f32>(0.0, 0.0, 1.0));
    let nl = ch_safe_normalize3(l, vec3<f32>(0.0, 0.0, 1.0));
    let n_dot_l = clamp(dot(nc, nl), 0.0, 1.0);
    let n_dot_v = clamp(dot(nc, nv), CH_EPS, 1.0);
    if (n_dot_l <= 0.0) {
        return 0.0;
    }
    let h = ch_safe_normalize3(nl + nv, nc);
    let n_dot_h = clamp(dot(nc, h), 0.0, 1.0);
    let v_dot_h = clamp(dot(nv, h), 0.0, 1.0);
    let r = clamp(ch_sanitize_f32(tear_roughness, 0.03), 0.02, 0.25);
    let a = r * r;
    let a2 = a * a;
    let denom = n_dot_h * n_dot_h * (a2 - 1.0) + 1.0;
    let ndf = a2 / max(CH_PI * denom * denom, CH_EPS);
    let f = ch_fresnel_schlick(v_dot_h, clamp(tear_f0, 0.015, 0.06));
    let vis = ch_smith_ggx_vis(n_dot_v, n_dot_l, max(r, CH_MIN_ROUGHNESS));
    return ch_sanitize_f32(f * ndf * vis * n_dot_l, 0.0);
}

fn ch_eye_shade(
    uv_centered: vec2<f32>,
    n_sclera: vec3<f32>,
    n_cornea: vec3<f32>,
    n_iris: vec3<f32>,
    v: vec3<f32>,
    v_ts: vec3<f32>,
    l: vec3<f32>,
    l_radiance: vec3<f32>,
    params: ChEyeParams,
) -> vec3<f32> {
    let r_iris = max(ch_sanitize_f32(params.iris_radius_uv, 0.24), CH_EPS);
    let r_pupil = clamp(ch_sanitize_f32(params.pupil_radius_uv, 0.09), 0.02, r_iris * 0.85);
    let r_outer = length(uv_centered);
    let iris_uv = ch_eye_corneal_refract_iris_uv(uv_centered, v_ts, params);
    let r_refr = length(iris_uv);
    let iris_t = clamp(ch_safe_div(r_refr - r_pupil, r_iris - r_pupil, 0.0), 0.0, 1.0);
    let iris_base = mix(params.iris_inner_rgb, params.iris_outer_rgb, iris_t);
    let pupil_mask = smoothstep(r_pupil - 0.008, r_pupil + 0.008, r_refr);
    let limbal = ch_eye_limbal_mask(r_outer, params);
    let nl = ch_safe_normalize3(l, vec3<f32>(0.0, 0.0, 1.0));
    let ni = ch_safe_normalize3(n_iris, vec3<f32>(0.0, 0.0, 1.0));
    let ns = ch_safe_normalize3(n_sclera, vec3<f32>(0.0, 0.0, 1.0));
    let caustic_bias = clamp(dot(ni, -nl) * 0.5 + 0.5, 0.0, 1.0);
    let iris_lit = iris_base * pupil_mask * (0.35 + max(dot(ni, nl), 0.0) + params.caustic_strength * caustic_bias * caustic_bias);
    let sclera_diff = ch_skin_preintegrated_lut_rgb(dot(ns, nl), 0.35, vec3<f32>(params.sclera_scatter, params.sclera_scatter * 0.32, params.sclera_scatter * 0.16));
    let sclera_lit = vec3<f32>(0.88, 0.85, 0.82) * sclera_diff;
    let is_iris = 1.0 - smoothstep(r_iris - 0.012, r_iris + 0.012, r_outer);
    var surface = mix(sclera_lit, iris_lit, is_iris);
    surface = surface * (1.0 - clamp(params.limbal_darkening, 0.0, 0.95) * limbal);
    let coat = ch_eye_tear_film_clearcoat(n_cornea, v, nl, params.tear_roughness, params.tear_f0);
    return ch_sanitize_vec3((surface * CH_INV_PI + vec3<f32>(coat)) * l_radiance, vec3<f32>(0.0));
}

// ---------------------------------------------------------------------------
// 4. Marschner / Chiang Hair, Fur & Plumage BSDF (R, TT, TRT + tip taper)
// ---------------------------------------------------------------------------

fn ch_hair_mp(cos_ti: f32, cos_to: f32, sin_ti: f32, sin_to: f32, v: f32) -> f32 {
    let vs = max(ch_sanitize_f32(v, 0.05), 1.0e-4);
    let inv_v = 1.0 / vs;
    let a = clamp(cos_ti * cos_to, 0.0, 1.0) * inv_v;
    let b = clamp(sin_ti * sin_to, -1.0, 1.0) * inv_v;
    var log_i0: f32;
    if (a > 3.75) {
        log_i0 = a + log(max(1.0 + 0.25 / (a * a), 1.0e-4)) - 0.5 * log(max(CH_TWO_PI * a, 1.0e-4));
    } else {
        let t = a / 3.75;
        let t2 = t * t;
        let poly = 1.0 + t2 * (3.5156229 + t2 * (3.0899424 + t2 * 1.2067492));
        log_i0 = log(max(poly, 1.0));
    }
    var log_denom: f32;
    if (inv_v > 18.0) {
        log_denom = inv_v + log(vs);
    } else {
        let s = max(0.5 * (exp(inv_v) - exp(-inv_v)), CH_EPS);
        log_denom = log(max(2.0 * vs * s, CH_EPS));
    }
    return ch_sanitize_f32(exp(clamp(log_i0 - b - log_denom, -40.0, 20.0)), 0.0);
}

fn ch_hair_logistic_trimmed(x: f32, s: f32) -> f32 {
    let ss = max(ch_sanitize_f32(s, 0.2), 1.0e-3);
    let xa = clamp(abs(ch_sanitize_f32(x, 0.0)), 0.0, 20.0);
    let e = exp(-xa / ss);
    let pdf = e / max(ss * (1.0 + e) * (1.0 + e), CH_EPS);
    let cdf_pi = 1.0 / (1.0 + exp(-CH_PI / ss));
    let cdf_neg = 1.0 / (1.0 + exp(CH_PI / ss));
    return ch_safe_div(pdf, max(cdf_pi - cdf_neg, CH_EPS), 0.0);
}

fn ch_hair_tip_taper_weight(t_along_strand: f32, base_radius_m: f32, pixel_footprint_m: f32) -> vec2<f32> {
    let t = clamp(ch_sanitize_f32(t_along_strand, 0.0), 0.0, 1.0);
    let taper = 1.0 - t * t * (0.88 - 0.12 * t);
    let r = max(ch_sanitize_f32(base_radius_m, 4.0e-5) * taper, 1.0e-6);
    let px = max(ch_sanitize_f32(pixel_footprint_m, 1.0e-4), 1.0e-6);
    let coverage = clamp((2.0 * r) / px, 0.0, 1.0);
    return vec2<f32>(r, coverage);
}

fn ch_hair_iridescence_rgb(cos_theta_d: f32, thickness_nm: f32, strength: f32) -> vec3<f32> {
    let k = clamp(ch_sanitize_f32(strength, 0.0), 0.0, 1.0);
    if (k <= CH_EPS) {
        return vec3<f32>(1.0);
    }
    let opd_nm = 2.0 * 1.48 * max(thickness_nm, 120.0) * clamp(cos_theta_d, 0.1, 1.0);
    let phase = vec3<f32>(opd_nm) * (CH_TWO_PI / vec3<f32>(650.0, 532.0, 450.0));
    let irid = vec3<f32>(0.5) + 0.5 * cos(phase);
    return mix(vec3<f32>(1.0), irid * 1.4, k);
}

fn ch_hair_eval_bsdf(tangent: vec3<f32>, v: vec3<f32>, l: vec3<f32>, params: ChHairParams) -> vec3<f32> {
    let tg = ch_safe_normalize3(tangent, vec3<f32>(0.0, 1.0, 0.0));
    let nv = ch_safe_normalize3(v, vec3<f32>(0.0, 0.0, 1.0));
    let nl = ch_safe_normalize3(l, vec3<f32>(0.0, 1.0, 0.0));
    let sin_to = clamp(dot(tg, nv), -0.9999, 0.9999);
    let sin_ti = clamp(dot(tg, nl), -0.9999, 0.9999);
    let cos_to = sqrt(max(1.0 - sin_to * sin_to, CH_EPS));
    let cos_ti = sqrt(max(1.0 - sin_ti * sin_ti, CH_EPS));
    let v_perp = nv - tg * sin_to;
    let l_perp = nl - tg * sin_ti;
    let phi = ch_safe_acos(dot(ch_safe_normalize3(v_perp, vec3<f32>(1.0, 0.0, 0.0)), ch_safe_normalize3(l_perp, vec3<f32>(1.0, 0.0, 0.0))));
    let alpha = clamp(ch_sanitize_f32(params.cuticle_tilt_rad, 0.045), -0.25, 0.25);
    let beta_m = clamp(ch_sanitize_f32(params.longitudinal_roughness, 0.28), 0.04, 1.0);
    let beta_n = clamp(ch_sanitize_f32(params.azimuthal_roughness, 0.35), 0.04, 1.0);
    let v_r = (0.726 * beta_m + 0.812 * beta_m * beta_m + 3.7 * ch_safe_pow(beta_m, 20.0));
    let v_r2 = max(v_r * v_r, 1.0e-3);
    let s_az = 0.265 * beta_n + 1.194 * beta_n * beta_n + 5.372 * ch_safe_pow(beta_n, 22.0);
    let ti = ch_safe_asin(sin_ti);
    let to = ch_safe_asin(sin_to);
    let theta_d = 0.5 * abs(to - ti);
    let cos_td = max(cos(theta_d), 0.05);
    let eta = clamp(ch_sanitize_f32(params.ior, 1.55), 1.2, 2.2);
    let sin_td = sin(theta_d);
    let eta_p = sqrt(max(eta * eta - sin_td * sin_td, CH_EPS)) / cos_td;
    let f0 = ch_safe_pow((eta - 1.0) / max(eta + 1.0, CH_EPS), 2.0);
    let f_r = ch_fresnel_schlick(cos_td, f0);
    let sigma = max(ch_sanitize_vec3(params.sigma_a_rgb, vec3<f32>(0.42, 0.72, 1.25)), vec3<f32>(0.0));
    let t_abs = exp(-sigma * (2.0 / max(eta_p * cos_td, 0.15)));
    let m_r = ch_hair_mp(cos(ti - 2.0 * alpha), cos_to, sin(ti - 2.0 * alpha), sin_to, v_r2);
    let m_tt = ch_hair_mp(cos(ti + alpha), cos_to, sin(ti + alpha), sin_to, v_r2 * 0.25);
    let m_trt = ch_hair_mp(cos(ti + 4.0 * alpha), cos_to, sin(ti + 4.0 * alpha), sin_to, v_r2 * 4.0);
    let n_r = 0.25 * cos(0.5 * phi);
    let n_tt = ch_hair_logistic_trimmed(phi - CH_PI, s_az * 0.35);
    let n_trt = ch_hair_logistic_trimmed(phi, s_az) + max(params.glint_scale, 0.0) * ch_hair_logistic_trimmed(abs(phi) - 0.62, s_az * 0.28);
    let a_tt = (1.0 - f_r) * (1.0 - f_r) * t_abs;
    let a_trt = (1.0 - f_r) * (1.0 - f_r) * f_r * t_abs * t_abs;
    let irid = ch_hair_iridescence_rgb(cos_td, params.iridescence_thickness_nm, params.plumage_iridescence);
    let taper_gain = 1.0 - 0.2 * clamp(ch_sanitize_f32(params.tip_taper, 0.0), 0.0, 1.0);
    let bsdf = (vec3<f32>(f_r * m_r * n_r) * irid + a_tt * (m_tt * n_tt) + a_trt * (m_trt * n_trt) * irid) * taper_gain;
    return ch_sanitize_vec3(bsdf, vec3<f32>(0.0));
}

// ---------------------------------------------------------------------------
// 5. Irawan / Sadeghi Woven Cloth & Knit (Charlie sheen + warp/weft aniso)
// ---------------------------------------------------------------------------

fn ch_charlie_ndf(n_dot_h: f32, roughness: f32) -> f32 {
    let r = clamp(ch_sanitize_f32(roughness, 0.5), CH_MIN_ROUGHNESS, 1.0);
    let inv_alpha = 1.0 / r;
    let nh = clamp(ch_sanitize_f32(n_dot_h, 0.0), 0.0, 1.0);
    let cos2h = nh * nh;
    let sin2h = max(1.0 - cos2h, CH_EPS);
    return (2.0 + inv_alpha) * ch_safe_pow(sin2h, 0.5 * inv_alpha) / CH_TWO_PI;
}

fn ch_cloth_visibility_neubelt(n_dot_v: f32, n_dot_l: f32) -> f32 {
    let nv = clamp(ch_sanitize_f32(n_dot_v, 0.0), CH_EPS, 1.0);
    let nl = clamp(ch_sanitize_f32(n_dot_l, 0.0), CH_EPS, 1.0);
    return 1.0 / max(4.0 * (nl + nv - nl * nv), CH_EPS);
}

fn ch_cloth_eval_bsdf(
    n: vec3<f32>,
    t_warp: vec3<f32>,
    b_weft: vec3<f32>,
    v: vec3<f32>,
    l: vec3<f32>,
    weave_uv: vec2<f32>,
    params: ChClothParams,
) -> vec3<f32> {
    let nn = ch_safe_normalize3(n, vec3<f32>(0.0, 1.0, 0.0));
    let tw = ch_safe_normalize3(t_warp - nn * dot(nn, t_warp), vec3<f32>(1.0, 0.0, 0.0));
    let bw = ch_safe_normalize3(b_weft - nn * dot(nn, b_weft), cross(nn, tw));
    let nv = ch_safe_normalize3(v, vec3<f32>(0.0, 0.0, 1.0));
    let nl = ch_safe_normalize3(l, vec3<f32>(0.0, 1.0, 0.0));
    let raw_nl = dot(nn, nl);
    let n_dot_l = clamp(raw_nl, 0.0, 1.0);
    let n_dot_v = clamp(dot(nn, nv), CH_EPS, 1.0);
    let h = ch_safe_normalize3(nl + nv, nn);
    let n_dot_h = clamp(dot(nn, h), 0.0, 1.0);
    let dens = max(ch_sanitize_f32(params.knit_density, 24.0), 1.0);
    let w_phase = 0.5 + 0.5 * cos(weave_uv.x * CH_TWO_PI * dens) * cos(weave_uv.y * CH_TWO_PI * dens);
    let warp_mix = clamp(ch_sanitize_f32(params.warp_weight, 0.5) * 0.6 + 0.4 * w_phase, 0.0, 1.0);
    let base_albedo = mix(params.weft_color_rgb, params.warp_color_rgb, warp_mix);
    let wrap = clamp(ch_sanitize_f32(params.diffuse_wrap, 0.2), 0.0, 1.0);
    let diff = base_albedo * CH_INV_PI * clamp((raw_nl + wrap) / (1.0 + wrap), 0.0, 1.0);
    let twist = ch_sanitize_f32(params.yarn_twist_deg, 18.0) * (CH_PI / 180.0);
    let ct = cos(twist);
    let st = sin(twist);
    let tw_twist = ch_safe_normalize3(tw * ct + bw * st, tw);
    let bw_twist = ch_safe_normalize3(bw * ct - tw * st, bw);
    let aniso = clamp(ch_sanitize_f32(params.anisotropy, 0.5), -0.95, 0.95);
    let r_base = clamp(params.sheen_roughness, CH_MIN_ROUGHNESS, 1.0);
    let ax = max(r_base * r_base * (1.0 + aniso), 0.01);
    let ay = max(r_base * r_base * (1.0 - aniso), 0.01);
    let th = dot(tw_twist, h);
    let bh = dot(bw_twist, h);
    let aniso_den = max((th * th) / (ax * ax) + (bh * bh) / (ay * ay) + n_dot_h * n_dot_h, CH_EPS);
    let aniso_spec = (1.0 / max(CH_PI * ax * ay * aniso_den * aniso_den, CH_EPS)) * n_dot_l;
    let sheen_ndf = ch_charlie_ndf(n_dot_h, params.sheen_roughness);
    let sheen_vis = ch_cloth_visibility_neubelt(n_dot_v, n_dot_l);
    let sheen = params.sheen_color_rgb * max(params.sheen_strength, 0.0) * sheen_ndf * sheen_vis * n_dot_l;
    let yarn_spec = mix(params.weft_color_rgb, params.warp_color_rgb, warp_mix) * clamp(aniso_spec * 0.25, 0.0, 4.0);
    return ch_sanitize_vec3(diff + sheen + yarn_spec, vec3<f32>(0.0));
}

// ---------------------------------------------------------------------------
// 6. Dual-Quaternion Skinning (DQS) + Pose-Space Deformation (PSD)
// ---------------------------------------------------------------------------

fn ch_dq_identity() -> ChDualQuat {
    return ChDualQuat(vec4<f32>(1.0, 0.0, 0.0, 0.0), vec4<f32>(0.0, 0.0, 0.0, 0.0));
}

fn ch_dq_normalize(dq: ChDualQuat) -> ChDualQuat {
    let r = ch_sanitize_vec4(dq.real, vec4<f32>(1.0, 0.0, 0.0, 0.0));
    let d = ch_sanitize_vec4(dq.dual, vec4<f32>(0.0));
    let norm_sq = dot(r, r);
    if (!ch_is_finite_f32(norm_sq) || norm_sq < CH_NORM_SQ_EPS) {
        return ch_dq_identity();
    }
    let inv_norm = inverseSqrt(norm_sq);
    let r_unit = r * inv_norm;
    let d_scaled = d * inv_norm;
    let d_ortho = d_scaled - r_unit * dot(r_unit, d_scaled);
    return ChDualQuat(r_unit, d_ortho);
}

fn ch_dq_rotate_vector(q_real: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let qr = ch_safe_normalize4(q_real, vec4<f32>(1.0, 0.0, 0.0, 0.0));
    let qv = qr.yzw;
    let t = 2.0 * cross(qv, v);
    return v + qr.x * t + cross(qv, t);
}

fn ch_dq_transform_point(dq: ChDualQuat, p: vec3<f32>) -> vec3<f32> {
    let nq = ch_dq_normalize(dq);
    let rot_p = ch_dq_rotate_vector(nq.real, p);
    let r = nq.real;
    let d = nq.dual;
    let tx = 2.0 * (d.y * r.x - d.x * r.y + d.w * r.z - d.z * r.w);
    let ty = 2.0 * (d.z * r.x - d.w * r.y - d.x * r.z + d.y * r.w);
    let tz = 2.0 * (d.w * r.x + d.z * r.y - d.y * r.z - d.x * r.w);
    return ch_sanitize_vec3(rot_p + vec3<f32>(tx, ty, tz), p);
}

// Antipodal hemisphere-aligned 4-bone DQS blend (prevents candy-wrapper collapse).
fn ch_dq_blend4(q0: ChDualQuat, q1: ChDualQuat, q2: ChDualQuat, q3: ChDualQuat, weights: vec4<f32>) -> ChDualQuat {
    let w = max(ch_sanitize_vec4(weights, vec4<f32>(1.0, 0.0, 0.0, 0.0)), vec4<f32>(0.0));
    let w_sum = w.x + w.y + w.z + w.w;
    if (w_sum < CH_EPS) {
        return ch_dq_identity();
    }
    let wn = w / w_sum;
    var anchor_r = q0.real;
    if (wn.x <= 0.0) {
        if (wn.y > 0.0) { anchor_r = q1.real; }
        else if (wn.z > 0.0) { anchor_r = q2.real; }
        else { anchor_r = q3.real; }
    }
    let s0 = select(1.0, -1.0, dot(anchor_r, q0.real) < 0.0);
    let s1 = select(1.0, -1.0, dot(anchor_r, q1.real) < 0.0);
    let s2 = select(1.0, -1.0, dot(anchor_r, q2.real) < 0.0);
    let s3 = select(1.0, -1.0, dot(anchor_r, q3.real) < 0.0);
    let r_sum = q0.real * (wn.x * s0) + q1.real * (wn.y * s1) + q2.real * (wn.z * s2) + q3.real * (wn.w * s3);
    let d_sum = q0.dual * (wn.x * s0) + q1.dual * (wn.y * s1) + q2.dual * (wn.z * s2) + q3.dual * (wn.w * s3);
    return ch_dq_normalize(ChDualQuat(r_sum, d_sum));
}

fn ch_psd_weight_rbf(joint_angle_rad: f32, center_rad: f32, radius_rad: f32) -> f32 {
    let diff = ch_sanitize_f32(joint_angle_rad - center_rad, 0.0);
    let rad = max(ch_sanitize_f32(radius_rad, 0.5), CH_EPS);
    return exp(-(diff * diff) / (rad * rad));
}

fn ch_dqs_psd_skin_vertex(
    rest_pos: vec3<f32>,
    rest_nrm: vec3<f32>,
    d0: ChPsdDelta,
    d1: ChPsdDelta,
    q0: ChDualQuat,
    q1: ChDualQuat,
    q2: ChDualQuat,
    q3: ChDualQuat,
    weights: vec4<f32>,
) -> ChSkinnedVertex {
    let w0 = ch_sanitize_f32(d0.weight, 0.0);
    let w1 = ch_sanitize_f32(d1.weight, 0.0);
    let psd_pos = rest_pos
        + ch_sanitize_vec3(d0.pos_delta, vec3<f32>(0.0)) * w0
        + ch_sanitize_vec3(d1.pos_delta, vec3<f32>(0.0)) * w1;
    let psd_nrm = ch_safe_normalize3(
        rest_nrm
            + ch_sanitize_vec3(d0.nrm_delta, vec3<f32>(0.0)) * w0
            + ch_sanitize_vec3(d1.nrm_delta, vec3<f32>(0.0)) * w1,
        vec3<f32>(0.0, 1.0, 0.0)
    );
    let blended = ch_dq_blend4(q0, q1, q2, q3, weights);
    let skinned_pos = ch_dq_transform_point(blended, psd_pos);
    let skinned_nrm = ch_safe_normalize3(ch_dq_rotate_vector(blended.real, psd_nrm), vec3<f32>(0.0, 1.0, 0.0));
    return ChSkinnedVertex(skinned_pos, skinned_nrm);
}
