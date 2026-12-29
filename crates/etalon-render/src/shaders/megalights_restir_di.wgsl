// Copyright (c) 2026 Timothy Charles Holborn. Licensed under CC BY-NC-ND 4.0
//
// MegaLights / ReSTIR DI, AVSM 4-segment transmittance, PCSS contact-hardening
// shadows, and canopy solar-disk dapple gobo helpers.
// Pure WGSL library: zero bindings, zero non-ASCII, integer PCG32/XXHash32 only.

const MEGALIGHTS_PI: f32 = 3.14159265359;
const MEGALIGHTS_TWO_PI: f32 = 6.28318530718;
const MEGALIGHTS_INV_PI: f32 = 0.31830988618;
const MEGALIGHTS_POW_EPS: f32 = 1.0e-6;
const MEGALIGHTS_INVALID_ID: u32 = 0xffffffffu;

const MEGALIGHTS_ROLE_APPEARANCE_ONLY: u32 = 0u;
const MEGALIGHTS_ROLE_DIRECT_ONLY: u32 = 1u;
const MEGALIGHTS_ROLE_GI_ONLY: u32 = 2u;
const MEGALIGHTS_ROLE_FULL_COUPLED: u32 = 3u;

const MEGALIGHTS_SHAPE_TRIANGLE: u32 = 0u;
const MEGALIGHTS_SHAPE_RECT: u32 = 1u;
const MEGALIGHTS_SHAPE_DISK: u32 = 2u;
const MEGALIGHTS_SHAPE_TUBE: u32 = 3u;

// Solar disk angular diameter ~0.53 deg (half-angle ~0.265 deg).
const SOLAR_DISK_ANGULAR_RAD: f32 = 0.009250245;
const SOLAR_DISK_HALF_ANGLE_RAD: f32 = 0.0046251225;
const SOLAR_DISK_TAN_HALF_ANGLE: f32 = 0.0046251555;

const PCSS_POISSON_16: array<vec2<f32>, 16> = array<vec2<f32>, 16>(
    vec2<f32>(-0.94201624, -0.39906216),
    vec2<f32>(0.94558609, -0.76890725),
    vec2<f32>(-0.09418410, -0.92938870),
    vec2<f32>(0.34495938, 0.29387760),
    vec2<f32>(-0.91588581, 0.45771432),
    vec2<f32>(-0.81544232, -0.87912464),
    vec2<f32>(-0.38277543, 0.27676845),
    vec2<f32>(0.97484398, 0.75648379),
    vec2<f32>(0.44323325, -0.97511554),
    vec2<f32>(0.53742981, -0.47373420),
    vec2<f32>(-0.26496911, -0.41893023),
    vec2<f32>(0.79197514, 0.19090188),
    vec2<f32>(-0.24188840, 0.99706507),
    vec2<f32>(-0.81409955, 0.91437590),
    vec2<f32>(0.19984126, 0.78641367),
    vec2<f32>(0.14383161, -0.14100790)
);

// ---------------------------------------------------------------------------
// Safety guards and integer hashing (PCG32 / XXHash32)
// ---------------------------------------------------------------------------

fn ml_sanitize_f32(x: f32, fallback: f32) -> f32 {
    let ok = (x == x) && (abs(x) <= 1.0e20);
    return select(fallback, x, ok);
}

fn ml_sanitize_vec3(v: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        ml_sanitize_f32(v.x, fallback.x),
        ml_sanitize_f32(v.y, fallback.y),
        ml_sanitize_f32(v.z, fallback.z)
    );
}

fn ml_safe_div(num: f32, den: f32, fallback: f32) -> f32 {
    let n = ml_sanitize_f32(num, 0.0);
    let d = ml_sanitize_f32(den, 0.0);
    let ok = abs(d) > 1.0e-12;
    return select(fallback, n / select(1.0, d, ok), ok);
}

fn ml_safe_pow(base: f32, exponent: f32) -> f32 {
    let b = clamp(ml_sanitize_f32(base, MEGALIGHTS_POW_EPS), MEGALIGHTS_POW_EPS, 1.0e12);
    let e = clamp(ml_sanitize_f32(exponent, 1.0), -16.0, 16.0);
    return pow(b, e);
}

fn ml_safe_normalize(v: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let s = ml_sanitize_vec3(v, fallback);
    let m2 = dot(s, s);
    let ok = (m2 == m2) && (m2 > 1.0e-12) && (m2 <= 1.0e38);
    if (ok) {
        return s * inverseSqrt(m2);
    }
    return fallback;
}

fn ml_luma(c: vec3<f32>) -> f32 {
    let s = max(ml_sanitize_vec3(c, vec3<f32>(0.0)), vec3<f32>(0.0));
    return dot(s, vec3<f32>(0.2126, 0.7152, 0.0722));
}

fn ml_pcg32(state_in: u32) -> u32 {
    let state = state_in * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn ml_pcg32_u01(state: u32) -> f32 {
    return f32(ml_pcg32(state) >> 8u) * (1.0 / 16777216.0);
}

fn ml_xxhash32_mix(seed: u32, val: u32) -> u32 {
    var h = seed + val * 3266489917u;
    h = ((h << 17u) | (h >> 15u)) * 668265263u;
    h = h ^ (h >> 15u);
    h = h * 2246822519u;
    h = h ^ (h >> 13u);
    h = h * 3266489917u;
    return h ^ (h >> 16u);
}

fn ml_xxhash32_3d(ix: i32, iy: i32, iz: i32, seed: u32) -> f32 {
    var h = seed + 374761393u;
    h = ml_xxhash32_mix(h, bitcast<u32>(ix));
    h = ml_xxhash32_mix(h, bitcast<u32>(iy));
    h = ml_xxhash32_mix(h, bitcast<u32>(iz));
    return f32(h >> 8u) * (1.0 / 16777216.0);
}

// Polynomial unit 2D rotation vector (c, s) from u in [0, 1); avoids trig calls.
fn ml_unit_rot_from_u01(u_in: f32) -> vec2<f32> {
    let u = clamp(ml_sanitize_f32(u_in, 0.0), 0.0, 1.0);
    let q = u * 4.0;
    let qi = u32(min(floor(q), 3.0));
    let f = (q - f32(qi)) - 0.5;
    let x = f * (MEGALIGHTS_PI * 0.5);
    let x2 = x * x;
    let s0 = x * (1.0 - x2 * (1.0 / 6.0 - x2 * (1.0 / 120.0)));
    let c0 = 1.0 - x2 * (0.5 - x2 * (1.0 / 24.0 - x2 * (1.0 / 720.0)));
    var v = vec2<f32>(c0, s0);
    if (qi == 1u) { v = vec2<f32>(-s0, c0); }
    if (qi == 2u) { v = vec2<f32>(-c0, -s0); }
    if (qi == 3u) { v = vec2<f32>(s0, -c0); }
    let len_sq = max(dot(v, v), 1.0e-12);
    return v * inverseSqrt(len_sq);
}

// ---------------------------------------------------------------------------
// GPU Emissive Triangle / Card Table (lifts 128-light fixed uniform cap)
// ---------------------------------------------------------------------------

struct EmissiveTableEntry {
    // Triangle: xyz = v0, w = area. Card/Disk/Tube: xyz = center, w = area.
    v0_or_center_area: vec4<f32>,
    // Triangle: xyz = edge1. Card/Disk/Tube: xyz = tangent u, w = half_width or radius.
    e1_or_tangent_u: vec4<f32>,
    // Triangle: xyz = edge2. Card/Disk/Tube: xyz = bitangent v, w = half_height.
    e2_or_bitangent_v: vec4<f32>,
    // xyz = world normal, w = influence radius.
    normal_radius: vec4<f32>,
    // xyz = linear scene radiance, w = total flux (power).
    radiance_power: vec4<f32>,
    // x = shape_kind, y = role_flags, z = proxy_id, w = instance_id.
    meta_u32: vec4<u32>,
};

fn emissive_entry_eligible(entry: EmissiveTableEntry) -> bool {
    if ((entry.meta_u32.y & MEGALIGHTS_ROLE_DIRECT_ONLY) == 0u) {
        return false;
    }
    let area = ml_sanitize_f32(entry.v0_or_center_area.w, 0.0);
    let lum = ml_luma(entry.radiance_power.xyz);
    return (area > 1.0e-8) && (lum > 1.0e-6);
}

// Uniformly samples an emissive entry surface. Returns xyz = world pos, w = area PDF.
fn emissive_entry_sample_point(entry: EmissiveTableEntry, xi_in: vec2<f32>) -> vec4<f32> {
    let xi = clamp(vec2<f32>(
        ml_sanitize_f32(xi_in.x, 0.5),
        ml_sanitize_f32(xi_in.y, 0.5)
    ), vec2<f32>(0.0), vec2<f32>(1.0));
    let area = max(ml_sanitize_f32(entry.v0_or_center_area.w, 0.0), 1.0e-8);
    let inv_area = 1.0 / area;
    let shape_kind = entry.meta_u32.x;
    let base_pos = ml_sanitize_vec3(entry.v0_or_center_area.xyz, vec3<f32>(0.0));
    let u_vec = ml_sanitize_vec3(entry.e1_or_tangent_u.xyz, vec3<f32>(1.0, 0.0, 0.0));
    let v_vec = ml_sanitize_vec3(entry.e2_or_bitangent_v.xyz, vec3<f32>(0.0, 0.0, 1.0));

    if (shape_kind == MEGALIGHTS_SHAPE_TRIANGLE) {
        let su = sqrt(max(xi.x, 0.0));
        let b0 = 1.0 - su;
        let b1 = su * xi.y;
        let pos = base_pos + u_vec * (1.0 - b0 - b1) + v_vec * b1;
        return vec4<f32>(pos, inv_area);
    }
    if (shape_kind == MEGALIGHTS_SHAPE_DISK) {
        let r = sqrt(max(xi.x, 0.0)) * max(ml_sanitize_f32(entry.e1_or_tangent_u.w, 0.0), 1.0e-4);
        let cs = ml_unit_rot_from_u01(xi.y);
        let pos = base_pos + u_vec * (r * cs.x) + v_vec * (r * cs.y);
        return vec4<f32>(pos, inv_area);
    }
    if (shape_kind == MEGALIGHTS_SHAPE_TUBE) {
        let half_len = max(ml_sanitize_f32(entry.e2_or_bitangent_v.w, 0.0), 1.0e-4);
        let rad = max(ml_sanitize_f32(entry.e1_or_tangent_u.w, 0.0), 1.0e-4);
        let cs = ml_unit_rot_from_u01(xi.y);
        let n_dir = ml_safe_normalize(entry.normal_radius.xyz, vec3<f32>(0.0, 1.0, 0.0));
        let pos = base_pos + v_vec * ((xi.x * 2.0 - 1.0) * half_len) + u_vec * (rad * cs.x) + n_dir * (rad * cs.y);
        return vec4<f32>(pos, inv_area);
    }
    // Rect card default.
    let hw = max(ml_sanitize_f32(entry.e1_or_tangent_u.w, 0.0), 1.0e-4);
    let hh = max(ml_sanitize_f32(entry.e2_or_bitangent_v.w, 0.0), 1.0e-4);
    let pos = base_pos + u_vec * ((xi.x * 2.0 - 1.0) * hw) + v_vec * ((xi.y * 2.0 - 1.0) * hh);
    return vec4<f32>(pos, inv_area);
}

// ---------------------------------------------------------------------------
// ReSTIR DI / MegaLights Weighted Reservoir Sampling
// ---------------------------------------------------------------------------

struct DiReservoir {
    light_index: u32,
    sample_uv_packed: u32,
    w_sum: f32,
    m_count: f32,
    w_final: f32,
    p_hat: f32,
    flags: u32,
    pad0: u32,
};

fn reservoir_empty() -> DiReservoir {
    return DiReservoir(MEGALIGHTS_INVALID_ID, 0u, 0.0, 0.0, 0.0, 0.0, 0u, 0u);
}

fn reservoir_pack_uv(uv_in: vec2<f32>) -> u32 {
    let uv = clamp(vec2<f32>(
        ml_sanitize_f32(uv_in.x, 0.0),
        ml_sanitize_f32(uv_in.y, 0.0)
    ), vec2<f32>(0.0), vec2<f32>(1.0));
    let ux = u32(round(uv.x * 65535.0));
    let uy = u32(round(uv.y * 65535.0));
    return (ux & 0xffffu) | ((uy & 0xffffu) << 16u);
}

fn reservoir_unpack_uv(packed: u32) -> vec2<f32> {
    let ux = f32(packed & 0xffffu) * (1.0 / 65535.0);
    let uy = f32((packed >> 16u) & 0xffffu) * (1.0 / 65535.0);
    return vec2<f32>(ux, uy);
}

fn reservoir_update(
    res_in: DiReservoir,
    candidate_light: u32,
    candidate_uv: vec2<f32>,
    ris_weight_in: f32,
    candidate_p_hat_in: f32,
    rng_u01_in: f32
) -> DiReservoir {
    var res = res_in;
    if (candidate_light == MEGALIGHTS_INVALID_ID) {
        return res;
    }
    let ris_weight = ml_sanitize_f32(ris_weight_in, -1.0);
    let candidate_p_hat = max(ml_sanitize_f32(candidate_p_hat_in, 0.0), 0.0);
    if (ris_weight < 0.0) {
        return res;
    }
    res.m_count = ml_sanitize_f32(res.m_count, 0.0) + 1.0;
    let w_sum_new = max(ml_sanitize_f32(res.w_sum, 0.0), 0.0) + ris_weight;
    res.w_sum = w_sum_new;
    if (ris_weight > 0.0 && w_sum_new > 1.0e-12) {
        let u = clamp(ml_sanitize_f32(rng_u01_in, 0.5), 0.0, 0.9999999);
        if (u * w_sum_new < ris_weight) {
            res.light_index = candidate_light;
            res.sample_uv_packed = reservoir_pack_uv(candidate_uv);
            res.p_hat = candidate_p_hat;
            res.flags = 1u;
        }
    }
    return res;
}

fn reservoir_finalize(res_in: DiReservoir) -> DiReservoir {
    var res = res_in;
    let denom = max(ml_sanitize_f32(res.m_count, 0.0), 0.0) * max(ml_sanitize_f32(res.p_hat, 0.0), 0.0);
    let w_val = ml_safe_div(res.w_sum, denom, 0.0);
    res.w_final = max(ml_sanitize_f32(w_val, 0.0), 0.0);
    if (res.light_index == MEGALIGHTS_INVALID_ID || res.w_final <= 0.0) {
        res.flags = 0u;
    }
    return res;
}

fn reservoir_combine(
    dst_in: DiReservoir,
    src_in: DiReservoir,
    jacobian_in: f32,
    p_hat_at_dst_in: f32,
    rng_u01_in: f32,
    m_cap_in: f32
) -> DiReservoir {
    let m_cap = max(ml_sanitize_f32(m_cap_in, 20.0), 1.0);
    var dst = dst_in;
    dst.m_count = min(max(ml_sanitize_f32(dst.m_count, 0.0), 0.0), m_cap);
    dst.w_sum = max(ml_sanitize_f32(dst.w_sum, 0.0), 0.0);

    let src_m = min(max(ml_sanitize_f32(src_in.m_count, 0.0), 0.0), m_cap);
    if (src_m <= 0.0 || src_in.light_index == MEGALIGHTS_INVALID_ID || (src_in.flags & 1u) == 0u) {
        return reservoir_finalize(dst);
    }
    let jacobian = clamp(ml_sanitize_f32(jacobian_in, 0.0), 0.0, 16.0);
    let p_hat_dst = max(ml_sanitize_f32(p_hat_at_dst_in, 0.0), 0.0);
    let src_w = p_hat_dst * max(ml_sanitize_f32(src_in.w_final, 0.0), 0.0) * src_m * jacobian;

    let combined_m = dst.m_count + src_m;
    let combined_w = dst.w_sum + src_w;
    dst.m_count = combined_m;
    dst.w_sum = combined_w;
    if (src_w > 0.0 && combined_w > 1.0e-12) {
        let u = clamp(ml_sanitize_f32(rng_u01_in, 0.5), 0.0, 0.9999999);
        if (u * combined_w < src_w) {
            dst.light_index = src_in.light_index;
            dst.sample_uv_packed = src_in.sample_uv_packed;
            dst.p_hat = p_hat_dst;
            dst.flags = 1u;
        }
    }
    return reservoir_finalize(dst);
}

fn ml_jacobian_area_to_dst(
    src_pos: vec3<f32>,
    dst_pos: vec3<f32>,
    light_pos: vec3<f32>,
    light_n_in: vec3<f32>
) -> f32 {
    let ln = ml_safe_normalize(light_n_in, vec3<f32>(0.0, 1.0, 0.0));
    let vs = light_pos - src_pos;
    let vd = light_pos - dst_pos;
    let ds2 = max(dot(vs, vs), 1.0e-6);
    let dd2 = max(dot(vd, vd), 1.0e-6);
    let ls = vs * inverseSqrt(ds2);
    let ld = vd * inverseSqrt(dd2);
    let cos_s = max(dot(ln, -ls), 0.0);
    let cos_d = max(dot(ln, -ld), 0.0);
    return clamp(ml_safe_div(cos_d * ds2, cos_s * dd2, 0.0), 0.0, 16.0);
}

// Unshadowed RIS target PDF combining diffuse Lambert and GGX lobe estimate.
// Strictly returns 0.0 for appearance_only and gi_only entries.
fn ml_eval_ris_target_pdf(
    world_pos: vec3<f32>,
    surface_n_in: vec3<f32>,
    view_dir_in: vec3<f32>,
    roughness_in: f32,
    albedo_in: vec3<f32>,
    entry: EmissiveTableEntry,
    sample_uv: vec2<f32>
) -> f32 {
    if (!emissive_entry_eligible(entry)) {
        return 0.0;
    }
    let sp = emissive_entry_sample_point(entry, sample_uv);
    let to_light = sp.xyz - world_pos;
    let dist_sq = dot(to_light, to_light);
    if (!(dist_sq > 1.0e-6) || dist_sq > 1.0e18) {
        return 0.0;
    }
    let dist = sqrt(dist_sq);
    let l_dir = to_light / dist;
    let inf_r = max(ml_sanitize_f32(entry.normal_radius.w, 1.0e6), 0.05);
    if (dist >= inf_r) {
        return 0.0;
    }
    let n = ml_safe_normalize(surface_n_in, vec3<f32>(0.0, 1.0, 0.0));
    let v = ml_safe_normalize(view_dir_in, n);
    let ndl = max(dot(n, l_dir), 0.0);
    if (ndl <= 1.0e-5) {
        return 0.0;
    }
    let ln = ml_safe_normalize(entry.normal_radius.xyz, -l_dir);
    let is_tube = entry.meta_u32.x == MEGALIGHTS_SHAPE_TUBE;
    let cos_l = select(max(dot(ln, -l_dir), 0.0), 1.0, is_tube);
    if (cos_l <= 1.0e-5) {
        return 0.0;
    }
    let r_ratio = dist / inf_r;
    let r2 = r_ratio * r_ratio;
    let win = clamp(1.0 - r2 * r2, 0.0, 1.0);
    let atten = (win * win) * cos_l / max(dist_sq, 1.0e-4);

    let rough = clamp(ml_sanitize_f32(roughness_in, 0.5), 0.04, 1.0);
    let h_vec = ml_safe_normalize(v + l_dir, n);
    let ndh = max(dot(n, h_vec), 0.0);
    let a2 = rough * rough * rough * rough;
    let denom = ndh * ndh * (a2 - 1.0) + 1.0;
    let ggx_d = a2 / max(MEGALIGHTS_PI * denom * denom, 1.0e-6);
    let spec_weight = min(ggx_d * 0.25, 12.0);
    let diff_lum = ml_luma(albedo_in) * MEGALIGHTS_INV_PI;
    let emit_lum = ml_luma(entry.radiance_power.xyz);
    return max(emit_lum * (diff_lum + spec_weight) * ndl * atten, 0.0);
}

fn ml_ris_step_table_entry(
    res_in: DiReservoir,
    entry: EmissiveTableEntry,
    entry_index: u32,
    world_pos: vec3<f32>,
    surface_n: vec3<f32>,
    view_dir: vec3<f32>,
    roughness: f32,
    albedo: vec3<f32>,
    source_pdf: f32,
    xi_uv: vec2<f32>,
    xi_sel: f32
) -> DiReservoir {
    if (!emissive_entry_eligible(entry)) {
        return res_in;
    }
    let p_hat = ml_eval_ris_target_pdf(world_pos, surface_n, view_dir, roughness, albedo, entry, xi_uv);
    let w_ris = ml_safe_div(p_hat, max(ml_sanitize_f32(source_pdf, 0.0), 0.0), 0.0);
    return reservoir_update(res_in, entry_index, xi_uv, w_ris, p_hat, xi_sel);
}

// ---------------------------------------------------------------------------
// Adaptive Volumetric Shadow Maps (AVSM) - 4-segment transmittance
// ---------------------------------------------------------------------------

struct AvsmSegment4 {
    depths: vec4<f32>,
    trans: vec4<f32>,
    count: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
};

fn avsm_empty() -> AvsmSegment4 {
    return AvsmSegment4(
        vec4<f32>(1.0e30, 1.0e30, 1.0e30, 1.0e30),
        vec4<f32>(1.0, 1.0, 1.0, 1.0),
        0u, 0u, 0u, 0u
    );
}

fn avsm_insert_node(seg_in: AvsmSegment4, depth_in: f32, opacity_in: f32) -> AvsmSegment4 {
    let d_new = max(ml_sanitize_f32(depth_in, 0.0), 0.0);
    let alpha = clamp(ml_sanitize_f32(opacity_in, 0.0), 0.0, 1.0);
    if (alpha <= 1.0e-6) {
        return seg_in;
    }
    let t_mul = 1.0 - alpha;
    let n = min(seg_in.count, 4u);

    var d5 = array<f32, 5>(
        seg_in.depths.x, seg_in.depths.y, seg_in.depths.z, seg_in.depths.w, 1.0e30
    );
    var t5 = array<f32, 5>(
        seg_in.trans.x, seg_in.trans.y, seg_in.trans.z, seg_in.trans.w, 1.0
    );

    if (n == 0u) {
        return AvsmSegment4(
            vec4<f32>(d_new, 1.0e30, 1.0e30, 1.0e30),
            vec4<f32>(t_mul, 1.0, 1.0, 1.0),
            1u, 0u, 0u, 0u
        );
    }

    var ins = n;
    for (var i: u32 = 0u; i < n; i = i + 1u) {
        if (d5[i] >= d_new) {
            ins = i;
            break;
        }
    }

    var dup_idx: u32 = MEGALIGHTS_INVALID_ID;
    let match_cur = (ins < n) && (abs(d5[ins] - d_new) <= 1.0e-5);
    let match_prev = (ins > 0u) && (abs(d5[ins - 1u] - d_new) <= 1.0e-5);
    if (match_cur && match_prev) {
        dup_idx = select(ins - 1u, ins, abs(d5[ins] - d_new) <= abs(d5[ins - 1u] - d_new));
    } else if (match_cur) {
        dup_idx = ins;
    } else if (match_prev) {
        dup_idx = ins - 1u;
    }

    if (dup_idx != MEGALIGHTS_INVALID_ID) {
        for (var j: u32 = dup_idx; j < n; j = j + 1u) {
            t5[j] = clamp(t5[j] * t_mul, 0.0, 1.0);
        }
        return AvsmSegment4(
            vec4<f32>(d5[0], d5[1], d5[2], d5[3]),
            vec4<f32>(t5[0], t5[1], t5[2], t5[3]),
            n, 0u, 0u, 0u
        );
    }

    var k: u32 = n;
    loop {
        if (k <= ins) {
            break;
        }
        d5[k] = d5[k - 1u];
        t5[k] = clamp(t5[k - 1u] * t_mul, 0.0, 1.0);
        k = k - 1u;
    }
    var prev_t: f32 = 1.0;
    if (ins > 0u) {
        prev_t = t5[ins - 1u];
    }
    d5[ins] = d_new;
    t5[ins] = clamp(prev_t * t_mul, 0.0, 1.0);

    let new_n = n + 1u;
    if (new_n <= 4u) {
        return AvsmSegment4(
            vec4<f32>(d5[0], d5[1], d5[2], d5[3]),
            vec4<f32>(t5[0], t5[1], t5[2], t5[3]),
            new_n, 0u, 0u, 0u
        );
    }

    // Compress 5 sorted nodes to 4 by removing the interior node with min triangle error.
    var drop_idx: u32 = 1u;
    var min_err: f32 = 1.0e30;
    for (var m: u32 = 1u; m < 4u; m = m + 1u) {
        let dx1 = d5[m] - d5[m - 1u];
        let dy1 = t5[m + 1u] - t5[m - 1u];
        let dx2 = d5[m + 1u] - d5[m - 1u];
        let dy2 = t5[m] - t5[m - 1u];
        let err = abs(dx1 * dy1 - dx2 * dy2);
        if (err < min_err) {
            min_err = err;
            drop_idx = m;
        }
    }
    var d4 = array<f32, 4>(1.0e30, 1.0e30, 1.0e30, 1.0e30);
    var t4 = array<f32, 4>(1.0, 1.0, 1.0, 1.0);
    var out_i: u32 = 0u;
    for (var s: u32 = 0u; s < 5u; s = s + 1u) {
        if (s != drop_idx) {
            d4[out_i] = d5[s];
            t4[out_i] = t5[s];
            out_i = out_i + 1u;
        }
    }
    return AvsmSegment4(
        vec4<f32>(d4[0], d4[1], d4[2], d4[3]),
        vec4<f32>(t4[0], t4[1], t4[2], t4[3]),
        4u, 0u, 0u, 0u
    );
}

fn avsm_eval_transmittance(seg: AvsmSegment4, query_depth_in: f32) -> f32 {
    let n = min(seg.count, 4u);
    if (n == 0u) {
        return 1.0;
    }
    let qd = max(ml_sanitize_f32(query_depth_in, 0.0), 0.0);
    var ds = array<f32, 4>(seg.depths.x, seg.depths.y, seg.depths.z, seg.depths.w);
    var ts = array<f32, 4>(seg.trans.x, seg.trans.y, seg.trans.z, seg.trans.w);
    if (qd < ds[0]) {
        return 1.0;
    }
    let last = n - 1u;
    if (qd >= ds[last]) {
        return clamp(ml_sanitize_f32(ts[last], 1.0), 0.0, 1.0);
    }
    for (var i: u32 = 0u; i < last; i = i + 1u) {
        if (qd <= ds[i + 1u]) {
            let span = ds[i + 1u] - ds[i];
            let f = clamp(ml_safe_div(qd - ds[i], span, 1.0), 0.0, 1.0);
            return clamp(mix(ts[i], ts[i + 1u], f), 0.0, 1.0);
        }
    }
    return clamp(ml_sanitize_f32(ts[last], 1.0), 0.0, 1.0);
}

// ---------------------------------------------------------------------------
// PCSS contact-hardening shadows + canopy solar-disk (~0.53 deg) dapple gobo
// ---------------------------------------------------------------------------

fn pcss_penumbra_width(d_rec_in: f32, d_blk_in: f32, light_size_in: f32) -> f32 {
    let d_rec = max(ml_sanitize_f32(d_rec_in, 0.0), 0.0);
    let d_blk = max(ml_sanitize_f32(d_blk_in, 0.0), 0.0);
    let light_size = max(ml_sanitize_f32(light_size_in, 0.0), 0.0);
    if (d_blk <= 1.0e-6 || d_rec <= d_blk || light_size <= 0.0) {
        return 0.0;
    }
    return max(ml_safe_div((d_rec - d_blk) * light_size, d_blk, 0.0), 0.0);
}

fn pcss_sample_offset(sample_idx: u32, rot_cs: vec2<f32>, radius_uv: f32) -> vec2<f32> {
    var disk = PCSS_POISSON_16;
    let s = disk[sample_idx & 15u];
    let r = max(ml_sanitize_f32(radius_uv, 0.0), 0.0);
    return vec2<f32>(
        s.x * rot_cs.x - s.y * rot_cs.y,
        s.x * rot_cs.y + s.y * rot_cs.x
    ) * r;
}

// Returns vec2(avg_blocker_depth, blocker_ratio) from caller-sampled depths.
fn pcss_blocker_search_stats(
    d_rec_in: f32,
    blocker_depths: array<f32, 16>,
    sample_count_in: u32,
    bias_in: f32
) -> vec2<f32> {
    let d_rec = max(ml_sanitize_f32(d_rec_in, 0.0), 0.0);
    let bias = max(ml_sanitize_f32(bias_in, 0.0), 0.0);
    let sc = min(max(sample_count_in, 1u), 16u);
    var sum_d: f32 = 0.0;
    var blk_n: f32 = 0.0;
    var bd = blocker_depths;
    for (var i: u32 = 0u; i < sc; i = i + 1u) {
        let sd = ml_sanitize_f32(bd[i], d_rec);
        if (sd > 0.0 && sd < d_rec - bias) {
            sum_d = sum_d + sd;
            blk_n = blk_n + 1.0;
        }
    }
    if (blk_n <= 0.0) {
        return vec2<f32>(0.0, 0.0);
    }
    return vec2<f32>(sum_d / blk_n, blk_n / f32(sc));
}

fn pcss_eval_pcf_visibility(
    d_rec_in: f32,
    pcf_depths: array<f32, 16>,
    sample_count_in: u32,
    bias_in: f32,
    softness_in: f32
) -> f32 {
    let d_rec = max(ml_sanitize_f32(d_rec_in, 0.0), 0.0);
    let bias = max(ml_sanitize_f32(bias_in, 0.0), 0.0);
    let soft = max(ml_sanitize_f32(softness_in, 1.0e-4), 1.0e-5);
    let sc = min(max(sample_count_in, 1u), 16u);
    var lit: f32 = 0.0;
    var pd = pcf_depths;
    for (var i: u32 = 0u; i < sc; i = i + 1u) {
        let sd = ml_sanitize_f32(pd[i], d_rec);
        lit = lit + smoothstep(d_rec - bias - soft, d_rec - bias + soft, sd);
    }
    return clamp(lit / f32(sc), 0.0, 1.0);
}

fn ml_smooth_lattice_noise_2d(p: vec2<f32>, seed: u32) -> f32 {
    let i = floor(p);
    let f = p - i;
    let u = f * f * (vec2<f32>(3.0) - 2.0 * f);
    let ix = i32(i.x);
    let iy = i32(i.y);
    let n00 = ml_xxhash32_3d(ix, iy, 0i, seed);
    let n10 = ml_xxhash32_3d(ix + 1i, iy, 0i, seed);
    let n01 = ml_xxhash32_3d(ix, iy + 1i, 0i, seed);
    let n11 = ml_xxhash32_3d(ix + 1i, iy + 1i, 0i, seed);
    return mix(mix(n00, n10, u.x), mix(n01, n11, u.x), u.y);
}

// Canopy solar-disk (~0.53 deg) angular dapple gobo transmittance in [0, 1].
fn canopy_solar_disk_dapple_gobo(
    world_pos: vec3<f32>,
    sun_dir_in: vec3<f32>,
    canopy_height_m: f32,
    canopy_density_in: f32,
    leaf_scale_m: f32,
    wind_offset_xz: vec2<f32>,
    seed: u32
) -> f32 {
    let sun_dir = ml_safe_normalize(sun_dir_in, vec3<f32>(0.0, 1.0, 0.0));
    let wp = ml_sanitize_vec3(world_pos, vec3<f32>(0.0));
    let density = clamp(ml_sanitize_f32(canopy_density_in, 0.65), 0.0, 1.0);
    if (density <= 1.0e-4 || sun_dir.y <= 0.02 || wp.y >= canopy_height_m) {
        return 1.0;
    }
    let slant_dist = max((canopy_height_m - wp.y) / max(sun_dir.y, 0.02), 0.0);
    let hit_xz = wp.xz + sun_dir.xz * slant_dist + wind_offset_xz;
    let disk_radius = slant_dist * SOLAR_DISK_TAN_HALF_ANGLE;
    let scale = max(ml_sanitize_f32(leaf_scale_m, 0.35), 0.05);
    let inv_scale = 1.0 / scale;

    // 7-tap hexagonal aperture spanning the ~0.53 deg solar disk.
    var hex_offsets = array<vec2<f32>, 7>(
        vec2<f32>(0.0, 0.0),
        vec2<f32>(1.0, 0.0),
        vec2<f32>(0.5, 0.8660254),
        vec2<f32>(-0.5, 0.8660254),
        vec2<f32>(-1.0, 0.0),
        vec2<f32>(-0.5, -0.8660254),
        vec2<f32>(0.5, -0.8660254)
    );
    var lit_sum: f32 = 0.0;
    let gap_threshold = mix(0.18, 0.82, density);
    for (var i: u32 = 0u; i < 7u; i = i + 1u) {
        let p = (hit_xz + hex_offsets[i] * disk_radius) * inv_scale;
        let crown = ml_smooth_lattice_noise_2d(p * 0.25, seed);
        let leaf = ml_smooth_lattice_noise_2d(p * 1.15, seed ^ 0x9e3779b9u);
        let occl = clamp(crown * 0.55 + leaf * 0.45, 0.0, 1.0);
        let open_tap = 1.0 - smoothstep(gap_threshold - 0.08, gap_threshold + 0.08, occl);
        lit_sum = lit_sum + open_tap;
    }
    return clamp(lit_sum * (1.0 / 7.0), 0.0, 1.0);
}
