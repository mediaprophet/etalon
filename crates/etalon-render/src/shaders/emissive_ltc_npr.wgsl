// Copyright (c) 2026 Timothy Charles Holborn. Licensed under CC BY-NC-ND 4.0
//
// Emissive Lighting v1 (LTC rect/disk/tube + Kelvin blackbody) and
// Stylized/Cartoon NPR pass helpers (single canonical .10d mesh, Decision #8).
// Pure WGSL helper library: zero extra bindings, zero non-ASCII.

const EMISSIVE_PI: f32 = 3.14159265359;
const EMISSIVE_INV_PI: f32 = 0.31830988618;
const EMISSIVE_ROLE_APPEARANCE_ONLY: u32 = 0u;
const EMISSIVE_ROLE_DIRECT_LTC: u32 = 1u;
const EMISSIVE_ROLE_GI_ONLY: u32 = 2u;
const EMISSIVE_ROLE_FULL_COUPLED: u32 = 3u;

fn emissive_safe_normalize(v: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let m2 = dot(v, v);
    let ok = (m2 > 1.0e-10) && (m2 < 1.0e20);
    return select(fallback, v * inverseSqrt(max(m2, 1.0e-10)), ok);
}

fn ltc_is_appearance_only(intensity: f32, role_flags: u32) -> bool {
    return (role_flags == EMISSIVE_ROLE_APPEARANCE_ONLY) || (intensity <= 0.0);
}

// Accurate Planckian locus fit across 1000..=20000 K -> linear Rec.709 RGB (Y = 1.0).
// Uses Kang et al. 2002 CIE 1931 xy spline for 1667..=20000 K with smooth Planck
// spectral ratio blend below 1667 K to avoid harsh gamut clipping at ember temperatures.
fn kelvin_to_linear_rgb(temp_k: f32) -> vec3<f32> {
    let t = clamp(temp_k, 1000.0, 20000.0);
    let t_s = max(t, 1667.0);
    let inv_t = 1.0 / t_s;
    let inv_t2 = inv_t * inv_t;
    let inv_t3 = inv_t2 * inv_t;

    let x_lo = -0.2661239e9 * inv_t3 - 0.2343589e6 * inv_t2 + 0.8776956e3 * inv_t + 0.179910;
    let x_hi = -3.0258469e9 * inv_t3 + 2.1070379e6 * inv_t2 + 0.2226347e3 * inv_t + 0.240390;
    let x = select(x_hi, x_lo, t_s <= 4000.0);
    let x2 = x * x;
    let x3 = x2 * x;

    let y_a = -1.1063814 * x3 - 1.34811020 * x2 + 2.18555832 * x - 0.20219683;
    let y_b = -0.9549476 * x3 - 1.37418593 * x2 + 2.09137015 * x - 0.16748867;
    let y_c =  3.0817580 * x3 - 5.87338670 * x2 + 3.75112997 * x - 0.37001483;
    let y_raw = select(select(y_c, y_b, t_s <= 4000.0), y_a, t_s <= 2222.0);
    let y = max(y_raw, 1.0e-4);

    let big_x = x / y;
    let big_z = (1.0 - x - y) / y;
    let kang_rgb = max(vec3<f32>(
         3.2406 * big_x - 1.5372 - 0.4986 * big_z,
        -0.9689 * big_x + 1.8758 + 0.0415 * big_z,
         0.0557 * big_x - 0.2040 + 1.0570 * big_z
    ), vec3<f32>(0.0));
    let kang_lum = max(dot(kang_rgb, vec3<f32>(0.2126, 0.7152, 0.0722)), 1.0e-4);
    let kang_norm = kang_rgb / kang_lum;

    if (t >= 1667.0) {
        return kang_norm;
    }

    // Smooth Planck spectral ratio extension for deep ember range (1000..1667 K).
    let wl = vec3<f32>(0.645, 0.545, 0.455);
    let hc_k = 14387.77;
    let p_t = vec3<f32>(1.0) / max(exp(clamp(vec3<f32>(hc_k) / (wl * t), vec3<f32>(0.05), vec3<f32>(40.0))) - vec3<f32>(1.0), vec3<f32>(1.0e-6));
    let p_ref = vec3<f32>(1.0) / max(exp(clamp(vec3<f32>(hc_k) / (wl * 6504.0), vec3<f32>(0.05), vec3<f32>(40.0))) - vec3<f32>(1.0), vec3<f32>(1.0e-6));
    let p_rel = max(p_t / max(p_ref, vec3<f32>(1.0e-6)), vec3<f32>(0.0));
    let p_lum = max(dot(p_rel, vec3<f32>(0.2126, 0.7152, 0.0722)), 1.0e-4);
    let p_norm = p_rel / p_lum;
    let blend = smoothstep(1000.0, 1667.0, t);
    return mix(p_norm, kang_norm, blend);
}

// Heitz et al. 2016 rational fit for vector irradiance edge integral.
fn ltc_edge_vector_integral(v1: vec3<f32>, v2: vec3<f32>) -> vec3<f32> {
    let x = clamp(dot(v1, v2), -0.9999, 0.9999);
    let y = abs(x);
    let a = 0.8543985 + (0.4965155 + 0.0145206 * y) * y;
    let b = 3.4175940 + (4.1616724 + y) * y;
    let v = a / b;
    let theta_sintheta = select(
        0.5 * inverseSqrt(max(1.0 - x * x, 1.0e-7)) - v,
        v,
        x > 0.0
    );
    return cross(v1, v2) * theta_sintheta;
}

fn ltc_clip_quad_to_horizon(
    in_pts: array<vec3<f32>, 6>,
    in_count: u32,
    out_pts: ptr<function, array<vec3<f32>, 6>>
) -> u32 {
    var count = 0u;
    let safe_in = min(in_count, 6u);
    if (safe_in < 3u) {
        return 0u;
    }
    var prev = in_pts[safe_in - 1u];
    var prev_in = prev.z >= 0.0;
    for (var i = 0u; i < safe_in; i = i + 1u) {
        let cur = in_pts[i];
        let cur_in = cur.z >= 0.0;
        if (cur_in != prev_in) {
            let denom = prev.z - cur.z;
            let t = select(0.0, prev.z / denom, abs(denom) > 1.0e-6);
            let hit = prev + (cur - prev) * t;
            if (count < 6u) {
                (*out_pts)[count] = vec3<f32>(hit.x, hit.y, 0.0);
                count = count + 1u;
            }
        }
        if (cur_in && count < 6u) {
            (*out_pts)[count] = cur;
            count = count + 1u;
        }
        prev = cur;
        prev_in = cur_in;
    }
    return count;
}

fn ltc_polygon_form_factor(pts: array<vec3<f32>, 6>, count: u32) -> f32 {
    if (count < 3u) {
        return 0.0;
    }
    var vsum = vec3<f32>(0.0);
    for (var i = 0u; i < count; i = i + 1u) {
        let j = select(i + 1u, 0u, i + 1u >= count);
        let v1 = emissive_safe_normalize(pts[i], vec3<f32>(0.0, 0.0, 1.0));
        let v2 = emissive_safe_normalize(pts[j], vec3<f32>(0.0, 0.0, 1.0));
        vsum = vsum + ltc_edge_vector_integral(v1, v2);
    }
    return clamp(abs(vsum.z), 0.0, 1.0);
}

fn ltc_window_atten(dist: f32, influence_radius: f32) -> f32 {
    let ratio = max(dist, 0.0) / max(influence_radius, 0.05);
    let r2 = ratio * ratio;
    let w = clamp(1.0 - r2 * r2, 0.0, 1.0);
    return w * w;
}

fn ltc_schlick_fresnel(cos_t: f32, f0: vec3<f32>) -> vec3<f32> {
    let m = clamp(1.0 - cos_t, 0.0, 1.0);
    let m2 = m * m;
    return f0 + (vec3<f32>(1.0) - f0) * (m2 * m2 * m);
}

// Clipped horizon LTC rectangle emitter evaluation (diffuse + GGX inverse-transform specular).
fn eval_ltc_rect_clipped(
    world_pos: vec3<f32>,
    n: vec3<f32>,
    view_dir: vec3<f32>,
    center: vec3<f32>,
    light_normal: vec3<f32>,
    tangent_u: vec3<f32>,
    bitangent_v: vec3<f32>,
    half_w: f32,
    half_h: f32,
    influence_radius: f32,
    radiance: vec3<f32>,
    roughness: f32,
    metallic: f32,
    base_color: vec3<f32>,
    f0: vec3<f32>
) -> vec3<f32> {
    let ln = emissive_safe_normalize(light_normal, vec3<f32>(0.0, -1.0, 0.0));
    let rel = world_pos - center;
    if (dot(rel, ln) <= -1.0e-4) {
        return vec3<f32>(0.0);
    }
    let lu = emissive_safe_normalize(tangent_u, vec3<f32>(1.0, 0.0, 0.0));
    let lv = emissive_safe_normalize(bitangent_v, vec3<f32>(0.0, 0.0, 1.0));
    let hw = max(half_w, 0.01);
    let hh = max(half_h, 0.01);

    let closest = center + lu * clamp(dot(rel, lu), -hw, hw) + lv * clamp(dot(rel, lv), -hh, hh);
    let atten = ltc_window_atten(length(world_pos - closest), influence_radius);
    if (atten <= 1.0e-5) {
        return vec3<f32>(0.0);
    }

    let v_perp = view_dir - n * dot(view_dir, n);
    let fallback_ax = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(n.x) > 0.9);
    let t1 = emissive_safe_normalize(v_perp, emissive_safe_normalize(cross(fallback_ax, n), vec3<f32>(1.0, 0.0, 0.0)));
    let t2 = cross(n, t1);

    let ex = lu * hw;
    let ey = lv * hh;
    let d0 = (center - ex - ey) - world_pos;
    let d1 = (center + ex - ey) - world_pos;
    let d2 = (center + ex + ey) - world_pos;
    let d3 = (center - ex + ey) - world_pos;

    var quad_local: array<vec3<f32>, 6>;
    quad_local[0] = vec3<f32>(dot(d0, t1), dot(d0, t2), dot(d0, n));
    quad_local[1] = vec3<f32>(dot(d1, t1), dot(d1, t2), dot(d1, n));
    quad_local[2] = vec3<f32>(dot(d2, t1), dot(d2, t2), dot(d2, n));
    quad_local[3] = vec3<f32>(dot(d3, t1), dot(d3, t2), dot(d3, n));
    quad_local[4] = vec3<f32>(0.0);
    quad_local[5] = vec3<f32>(0.0);

    var clipped_h: array<vec3<f32>, 6>;
    let h_count = ltc_clip_quad_to_horizon(quad_local, 4u, &clipped_h);
    if (h_count < 3u) {
        return vec3<f32>(0.0);
    }
    let diff_ff = ltc_polygon_form_factor(clipped_h, h_count);

    let ndotv = clamp(dot(n, view_dir), 1.0e-4, 1.0);
    let sin_t = sqrt(max(1.0 - ndotv * ndotv, 0.0));
    let r_local = vec3<f32>(-sin_t, 0.0, ndotv);
    let rough = clamp(roughness, 0.045, 1.0);
    let rough2 = rough * rough;
    let z_r = emissive_safe_normalize(mix(r_local, vec3<f32>(0.0, 0.0, 1.0), rough2 * rough2), vec3<f32>(0.0, 0.0, 1.0));
    let y_r = vec3<f32>(0.0, 1.0, 0.0);
    let x_r = cross(y_r, z_r);
    let inv_alpha = 1.0 / clamp(rough2, 0.018, 1.0);

    var spec_in: array<vec3<f32>, 6>;
    for (var k = 0u; k < h_count; k = k + 1u) {
        let p = clipped_h[k];
        spec_in[k] = vec3<f32>(dot(p, x_r) * inv_alpha, dot(p, y_r) * inv_alpha, dot(p, z_r));
    }
    var spec_clipped: array<vec3<f32>, 6>;
    let spec_count = ltc_clip_quad_to_horizon(spec_in, h_count, &spec_clipped);
    let spec_ff = ltc_polygon_form_factor(spec_clipped, spec_count);

    let fres = ltc_schlick_fresnel(ndotv, f0);
    let k_d = max(vec3<f32>(1.0) - fres, vec3<f32>(0.0)) * (1.0 - clamp(metallic, 0.0, 1.0));
    return (k_d * base_color * diff_ff + fres * spec_ff) * (radiance * atten);
}

// Analytical LTC-style circular disk emitter (solid-angle form factor + representative-point GGX).
fn eval_ltc_disk_approx(
    world_pos: vec3<f32>,
    n: vec3<f32>,
    view_dir: vec3<f32>,
    center: vec3<f32>,
    light_normal: vec3<f32>,
    disk_radius: f32,
    influence_radius: f32,
    radiance: vec3<f32>,
    roughness: f32,
    metallic: f32,
    base_color: vec3<f32>,
    f0: vec3<f32>
) -> vec3<f32> {
    let ln = emissive_safe_normalize(light_normal, vec3<f32>(0.0, -1.0, 0.0));
    let to_center = center - world_pos;
    let d_sq = dot(to_center, to_center);
    let d = sqrt(max(d_sq, 1.0e-8));
    let l_dir = to_center / d;

    let emitter_cos = max(dot(-l_dir, ln), 0.0);
    if (emitter_cos <= 1.0e-4) {
        return vec3<f32>(0.0);
    }
    let r = max(disk_radius, 0.01);
    let atten = ltc_window_atten(max(d - r, 0.0), influence_radius);
    if (atten <= 1.0e-5) {
        return vec3<f32>(0.0);
    }

    // Horizon-aware solid-angle approximation for a finite disk subtending solid angle Omega.
    let r2 = r * r;
    let ndotl = dot(n, l_dir);
    let sin_half_sq = r2 / max(d_sq + r2, 1.0e-6);
    let horizon_t = clamp((ndotl + sqrt(sin_half_sq)) / max(2.0 * sqrt(sin_half_sq), 1.0e-4), 0.0, 1.0);
    let diff_ff = clamp((r2 * max(ndotl, 0.0) * emitter_cos) / max(d_sq + r2, 1.0e-4) * mix(0.35, 1.0, horizon_t), 0.0, 1.0);

    // Representative-point GGX specular broadening (Karis / LTC-aligned normalization).
    let refl = reflect(-view_dir, n);
    let c_to_ray = dot(to_center, refl) * refl - to_center;
    let c_len = length(c_to_ray);
    let closest_vec = to_center + c_to_ray * clamp(r / max(c_len, 1.0e-4), 0.0, 1.0);
    let l_spec = emissive_safe_normalize(closest_vec, l_dir);
    let ndotv = clamp(dot(n, view_dir), 1.0e-4, 1.0);
    let ndotl_s = max(dot(n, l_spec), 0.0);
    let rough = clamp(roughness, 0.045, 1.0);
    let alpha = rough * rough;
    let alpha_p = clamp(alpha + r / max(2.0 * d, 1.0e-3), 0.04, 1.0);
    let norm = (alpha * alpha) / max(alpha_p * alpha_p, 1.0e-4);
    let h = emissive_safe_normalize(l_spec + view_dir, n);
    let ndoth = max(dot(n, h), 0.0);
    let a2 = alpha_p * alpha_p;
    let denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
    let d_ggx = a2 / max(EMISSIVE_PI * denom * denom, 1.0e-6);
    let k = (rough + 1.0) * (rough + 1.0) * 0.125;
    let g_v = ndotv / (ndotv * (1.0 - k) + k);
    let g_l = ndotl_s / (ndotl_s * (1.0 - k) + k);
    let fres = ltc_schlick_fresnel(max(dot(view_dir, h), 0.0), f0);
    let spec = (d_ggx * g_v * g_l * norm * ndotl_s) / max(4.0 * ndotv * ndotl_s, 1.0e-4);
    let k_d = max(vec3<f32>(1.0) - fres, vec3<f32>(0.0)) * (1.0 - clamp(metallic, 0.0, 1.0));
    let inv_area_falloff = emitter_cos * r2 / max(d_sq + r2, 1.0e-4);

    return (k_d * base_color * diff_ff + fres * spec * inv_area_falloff) * (radiance * atten);
}

// Analytical finite line/tube emitter (Picott/Karis diffuse + closest-point GGX specular).
fn eval_ltc_tube_approx(
    world_pos: vec3<f32>,
    n: vec3<f32>,
    view_dir: vec3<f32>,
    p0: vec3<f32>,
    p1: vec3<f32>,
    tube_radius: f32,
    influence_radius: f32,
    radiance: vec3<f32>,
    roughness: f32,
    metallic: f32,
    base_color: vec3<f32>,
    f0: vec3<f32>
) -> vec3<f32> {
    let seg = p1 - p0;
    let seg_len_sq = dot(seg, seg);
    let r = max(tube_radius, 0.01);
    let v0 = p0 - world_pos;
    let v1 = p1 - world_pos;

    let t_closest = select(0.0, clamp(dot(-v0, seg) / seg_len_sq, 0.0, 1.0), seg_len_sq > 1.0e-8);
    let closest_pt = v0 + seg * t_closest;
    let d_closest = length(closest_pt);
    let atten = ltc_window_atten(max(d_closest - r, 0.0), influence_radius);
    if (atten <= 1.0e-5) {
        return vec3<f32>(0.0);
    }

    // Horizon-clamped finite segment cosine irradiance (Picott 1992 / Karis 2013).
    let d0 = max(length(v0), r);
    let d1 = max(length(v1), r);
    let u0 = v0 / d0;
    let u1 = v1 / d1;
    let nl0 = max(dot(n, u0), 0.0);
    let nl1 = max(dot(n, u1), 0.0);
    let seg_len = sqrt(max(seg_len_sq, 1.0e-8));
    let diff_ff = clamp(
        (2.0 * nl0 / (d0 * d0) + 2.0 * nl1 / (d1 * d1)) * (0.25 * seg_len * r)
        + max(dot(n, closest_pt / max(d_closest, 1.0e-4)), 0.0) * (seg_len * r) / max(d0 * d1 + r * r, 1.0e-4),
        0.0,
        1.0
    );

    // Karis representative point on segment closest to reflection ray R.
    let refl = reflect(-view_dir, n);
    let ld = v1 - v0;
    let r_dot_ld = dot(refl, ld);
    let denom_t = max(seg_len_sq - r_dot_ld * r_dot_ld, 1.0e-6);
    let t_spec = clamp((dot(refl, v0) * r_dot_ld - dot(v0, ld)) / denom_t, 0.0, 1.0);
    var l_spec_vec = v0 + ld * t_spec;
    let c_to_ray = max(0.0, dot(l_spec_vec, refl)) * refl - l_spec_vec;
    l_spec_vec = l_spec_vec + c_to_ray * clamp(r / max(length(c_to_ray), 1.0e-4), 0.0, 1.0);
    let d_spec = max(length(l_spec_vec), r);
    let l_spec = l_spec_vec / d_spec;

    let ndotv = clamp(dot(n, view_dir), 1.0e-4, 1.0);
    let ndotl_s = max(dot(n, l_spec), 0.0);
    let rough = clamp(roughness, 0.045, 1.0);
    let alpha = rough * rough;
    let alpha_p = clamp(alpha + r / max(2.0 * d_spec, 1.0e-3), 0.04, 1.0);
    let norm = (alpha * alpha) / max(alpha_p * alpha_p, 1.0e-4);
    let h = emissive_safe_normalize(l_spec + view_dir, n);
    let ndoth = max(dot(n, h), 0.0);
    let a2 = alpha_p * alpha_p;
    let denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
    let d_ggx = a2 / max(EMISSIVE_PI * denom * denom, 1.0e-6);
    let fres = ltc_schlick_fresnel(max(dot(view_dir, h), 0.0), f0);
    let spec_rad = d_ggx * norm * ndotl_s * (r * seg_len) / max(4.0 * ndotv * (d_spec * d_spec + r * r), 1.0e-4);
    let k_d = max(vec3<f32>(1.0) - fres, vec3<f32>(0.0)) * (1.0 - clamp(metallic, 0.0, 1.0));

    return (k_d * base_color * diff_ff + fres * spec_rad) * (radiance * atten);
}

// ============================================================================
// Stylized / Cartoon NPR Pass Helpers (single canonical .10d mesh, Decision #8)
// ============================================================================

// Matches mesh.wgsl default 3-band thresholds (0.20 / 0.62 / 1.0 at N.L 0.22 / 0.66).
fn stylized_cel_ramp(
    ndotl: f32,
    band_count: u32,
    shadow_tint: vec3<f32>,
    mid_tint: vec3<f32>,
    lit_tint: vec3<f32>
) -> vec3<f32> {
    let ndl = clamp(ndotl, 0.0, 1.0);
    if (band_count <= 1u) {
        let lo = mix(shadow_tint, mid_tint, smoothstep(0.0, 0.5, ndl));
        return mix(lo, lit_tint, smoothstep(0.5, 1.0, ndl)) * mix(0.20, 1.0, ndl);
    }
    var band = 0.20;
    if (band_count == 3u) {
        let s_mid = smoothstep(0.205, 0.235, ndl);
        let s_lit = smoothstep(0.645, 0.675, ndl);
        band = mix(0.20, mix(0.62, 1.0, s_lit), s_mid);
        let tint = mix(shadow_tint, mix(mid_tint, lit_tint, s_lit), s_mid);
        return tint * band;
    }
    let n_f = f32(clamp(band_count, 2u, 16u));
    let q = clamp(floor(ndl * n_f) / max(n_f - 1.0, 1.0), 0.0, 1.0);
    band = mix(0.20, 1.0, q);
    let tint_lo = mix(shadow_tint, mid_tint, clamp(q * 2.0, 0.0, 1.0));
    let tint = mix(tint_lo, lit_tint, clamp((q - 0.5) * 2.0, 0.0, 1.0));
    return tint * band;
}

// Unpacks 4 spare quantized NPR vertex bits: bits [0..2) crease hint, bits [2..4) suppress hint.
fn unpack_npr_spare_bits(packed: u32) -> vec2<u32> {
    return vec2<u32>(packed & 3u, (packed >> 2u) & 3u);
}

// Evaluates stylized ink outline coverage in [0, 1] using the 4 spare quantized vertex bits.
fn eval_npr_ink_outline(
    normal_delta: f32,
    depth_delta: f32,
    ink_crease_hint: u32,
    outline_suppress_hint: u32,
    width_px: f32
) -> f32 {
    let suppress_u = outline_suppress_hint & 3u;
    if (suppress_u >= 3u) {
        return 0.0;
    }
    let suppress_mul = 1.0 - f32(suppress_u) * (1.0 / 3.0);
    let crease_u = ink_crease_hint & 3u;
    let crease_boost = 1.0 + f32(crease_u) * 0.35;
    let w_scale = clamp(width_px, 0.25, 8.0);
    let n_edge = smoothstep(0.22 / crease_boost, 0.58 / crease_boost, max(normal_delta, 0.0) * w_scale);
    let d_edge = smoothstep(0.015, 0.085, max(depth_delta, 0.0) * w_scale);
    return clamp(max(n_edge, d_edge) * suppress_mul, 0.0, 1.0);
}

// Object-tangent procedural cross-hatching (zero screen-space UV swimming).
// Returns brightness multiplier in [0.0, 1.0] (1.0 = clean paper, lower = denser ink).
fn eval_anti_swim_hatching(
    world_pos: vec3<f32>,
    tangent: vec3<f32>,
    bitangent: vec3<f32>,
    lum: f32,
    scale_m: f32
) -> f32 {
    let t_hat = emissive_safe_normalize(tangent, vec3<f32>(1.0, 0.0, 0.0));
    let b_raw = bitangent - t_hat * dot(bitangent, t_hat);
    let b_hat = emissive_safe_normalize(b_raw, vec3<f32>(0.0, 1.0, 0.0));
    let inv_scale = 1.0 / max(scale_m, 1.0e-4);
    let uv = vec2<f32>(dot(world_pos, t_hat), dot(world_pos, b_hat)) * inv_scale;
    let l = clamp(lum, 0.0, 1.0);

    let wobble = 0.08 * sin(uv.y * 1.9 + uv.x * 0.7);
    let s0 = smoothstep(0.32, 0.50, abs(fract(uv.x + wobble) - 0.5) * 2.0);
    let s1 = smoothstep(0.30, 0.48, abs(fract(uv.y - wobble) - 0.5) * 2.0);
    let d_pos = (uv.x + uv.y) * 0.70710678;
    let d_neg = (uv.x - uv.y) * 0.70710678;
    let s2 = smoothstep(0.28, 0.46, abs(fract(d_pos + wobble * 0.6) - 0.5) * 2.0);
    let s3 = smoothstep(0.26, 0.44, abs(fract(d_neg - wobble * 0.6) - 0.5) * 2.0);

    var ink = 1.0;
    if (l < 0.78) { ink = min(ink, mix(s0, 1.0, smoothstep(0.55, 0.78, l))); }
    if (l < 0.56) { ink = min(ink, mix(s1, 1.0, smoothstep(0.36, 0.56, l))); }
    if (l < 0.36) { ink = min(ink, mix(s2, 1.0, smoothstep(0.18, 0.36, l))); }
    if (l < 0.18) { ink = min(ink, mix(s3, 1.0, smoothstep(0.02, 0.18, l))); }
    return clamp(ink, 0.0, 1.0);
}

// Rotated Ben-Day halftone dot screen returning ink/light multiplier in [0.0, 1.0].
fn eval_halftone_dot(screen_uv: vec2<f32>, lum: f32, freq: f32, angle_rad: f32) -> f32 {
    let f = max(freq, 1.0);
    let c = cos(angle_rad);
    let s = sin(angle_rad);
    let rot_uv = vec2<f32>(c * screen_uv.x - s * screen_uv.y, s * screen_uv.x + c * screen_uv.y) * f;
    let cell = fract(rot_uv) - vec2<f32>(0.5);
    let dist = length(cell);
    let radius = clamp(sqrt(max(1.0 - clamp(lum, 0.0, 1.0), 0.0)) * 0.52, 0.0, 0.55);
    return smoothstep(radius - 0.04, radius + 0.04, dist);
}

// Luminance-preserving painterly value quantization while retaining chromatic hue.
fn eval_painterly_stroke_quant(color: vec3<f32>, levels: u32) -> vec3<f32> {
    let c = max(color, vec3<f32>(0.0));
    let lv = f32(clamp(levels, 2u, 32u));
    let lum = dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
    if (lum <= 1.0e-5) {
        return vec3<f32>(0.0);
    }
    let q_lum = round(clamp(lum, 0.0, 1.0) * (lv - 1.0)) / (lv - 1.0);
    let extra = max(lum - 1.0, 0.0);
    return c * ((q_lum + extra) / lum);
}
