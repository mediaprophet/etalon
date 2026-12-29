// Copyright (c) 2026 Timothy Charles Holborn. Licensed under CC BY-NC-ND 4.0
//
// 64-bit VisBuffer pack/unpack + analytical barycentric derivatives,
// Virtual Shadow Map (VSM) dirty-page lookup, Radiance Cascades interval merge,
// and SVGF edge-stopping a-trous spatial weights.
// Pure WGSL library: zero bindings, zero non-ASCII, integer PCG32/XXHash32 only.

const VISBUF_INVALID_ID: u32 = 0xffffffffu;
const VISBUF_POW_EPS: f32 = 1.0e-6;

const VSM_FLAG_RESIDENT: u32 = 1u;
const VSM_FLAG_DIRTY: u32 = 2u;
const VSM_FLAG_STATIC_CACHED: u32 = 4u;
const VSM_FLAG_ALLOCATED: u32 = 8u;

// ---------------------------------------------------------------------------
// Safety guards and integer hashing (PCG32 / XXHash32)
// ---------------------------------------------------------------------------

fn vb_sanitize_f32(x: f32, fallback: f32) -> f32 {
    let ok = (x == x) && (abs(x) <= 1.0e20);
    return select(fallback, x, ok);
}

fn vb_sanitize_vec2(v: vec2<f32>, fallback: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(
        vb_sanitize_f32(v.x, fallback.x),
        vb_sanitize_f32(v.y, fallback.y)
    );
}

fn vb_sanitize_vec3(v: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        vb_sanitize_f32(v.x, fallback.x),
        vb_sanitize_f32(v.y, fallback.y),
        vb_sanitize_f32(v.z, fallback.z)
    );
}

fn vb_safe_div(num: f32, den: f32, fallback: f32) -> f32 {
    let n = vb_sanitize_f32(num, 0.0);
    let d = vb_sanitize_f32(den, 0.0);
    let ok = abs(d) > 1.0e-12;
    return select(fallback, n / select(1.0, d, ok), ok);
}

fn vb_safe_pow(base: f32, exponent: f32) -> f32 {
    let b = clamp(vb_sanitize_f32(base, VISBUF_POW_EPS), VISBUF_POW_EPS, 1.0e12);
    let e = clamp(vb_sanitize_f32(exponent, 1.0), -16.0, 256.0);
    return pow(b, e);
}

fn vb_safe_normalize(v: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let s = vb_sanitize_vec3(v, fallback);
    let m2 = dot(s, s);
    let ok = (m2 == m2) && (m2 > 1.0e-12) && (m2 <= 1.0e38);
    if (ok) {
        return s * inverseSqrt(m2);
    }
    return fallback;
}

fn vb_luma(c: vec3<f32>) -> f32 {
    let s = max(vb_sanitize_vec3(c, vec3<f32>(0.0)), vec3<f32>(0.0));
    return dot(s, vec3<f32>(0.2126, 0.7152, 0.0722));
}

fn vb_pcg32(state_in: u32) -> u32 {
    let state = state_in * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

// ---------------------------------------------------------------------------
// 64-bit VisBuffer pack/unpack and analytical barycentric derivatives
// ---------------------------------------------------------------------------

// Packs (instance_id, tri_id) into vec2<u32>(lo=tri_id, hi=instance_id).
fn visbuf_pack_u64(instance_id: u32, tri_id: u32) -> vec2<u32> {
    return vec2<u32>(tri_id, instance_id);
}

fn visbuf_empty() -> vec2<u32> {
    return vec2<u32>(VISBUF_INVALID_ID, VISBUF_INVALID_ID);
}

fn visbuf_unpack_instance_id(packed: vec2<u32>) -> u32 {
    return packed.y;
}

fn visbuf_unpack_tri_id(packed: vec2<u32>) -> u32 {
    return packed.x;
}

fn visbuf_is_valid(packed: vec2<u32>) -> bool {
    return (packed.x != VISBUF_INVALID_ID) && (packed.y != VISBUF_INVALID_ID);
}

struct VisBufBaryDerivs {
    bary: vec3<f32>,
    ddx_bary: vec3<f32>,
    ddy_bary: vec3<f32>,
    inv_w: f32,
    valid: u32,
};

// Computes perspective-correct barycentrics and analytical screen-space pixel derivatives.
// inv_viewport_half = (2.0 / vp_width, +/-2.0 / vp_height) matching NDC Y orientation.
fn visbuf_barycentrics_and_derivs(
    c0: vec4<f32>,
    c1: vec4<f32>,
    c2: vec4<f32>,
    pixel_ndc: vec2<f32>,
    inv_viewport_half: vec2<f32>
) -> VisBufBaryDerivs {
    let c0_ok = (c0.x == c0.x) && (c0.y == c0.y) && (c0.w == c0.w)
        && (abs(c0.x) <= 1.0e20) && (abs(c0.y) <= 1.0e20) && (abs(c0.w) <= 1.0e20);
    let c1_ok = (c1.x == c1.x) && (c1.y == c1.y) && (c1.w == c1.w)
        && (abs(c1.x) <= 1.0e20) && (abs(c1.y) <= 1.0e20) && (abs(c1.w) <= 1.0e20);
    let c2_ok = (c2.x == c2.x) && (c2.y == c2.y) && (c2.w == c2.w)
        && (abs(c2.x) <= 1.0e20) && (abs(c2.y) <= 1.0e20) && (abs(c2.w) <= 1.0e20);
    let px_ok = (pixel_ndc.x == pixel_ndc.x) && (pixel_ndc.y == pixel_ndc.y)
        && (abs(pixel_ndc.x) <= 1.0e20) && (abs(pixel_ndc.y) <= 1.0e20);
    let w_ok = (abs(c0.w) > 1.0e-6) && (abs(c1.w) > 1.0e-6) && (abs(c2.w) > 1.0e-6);
    if (!c0_ok || !c1_ok || !c2_ok || !px_ok || !w_ok) {
        return VisBufBaryDerivs(
            vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0), vec3<f32>(0.0), 0.0, 0u
        );
    }
    let inv_w = vec3<f32>(1.0 / c0.w, 1.0 / c1.w, 1.0 / c2.w);
    let ndc0 = c0.xy * inv_w.x;
    let ndc1 = c1.xy * inv_w.y;
    let ndc2 = c2.xy * inv_w.z;
    let ndc_ok = (abs(ndc0.x) <= 1.0e15) && (abs(ndc0.y) <= 1.0e15)
        && (abs(ndc1.x) <= 1.0e15) && (abs(ndc1.y) <= 1.0e15)
        && (abs(ndc2.x) <= 1.0e15) && (abs(ndc2.y) <= 1.0e15);
    if (!ndc_ok) {
        return VisBufBaryDerivs(
            vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0), vec3<f32>(0.0), 0.0, 0u
        );
    }

    let e0 = ndc1 - ndc0;
    let e1 = ndc2 - ndc0;
    let det = e0.x * e1.y - e0.y * e1.x;
    if (!(abs(det) > 1.0e-12) || !(abs(det) <= 1.0e32)) {
        return VisBufBaryDerivs(
            vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0), vec3<f32>(0.0), 0.0, 0u
        );
    }
    let inv_det = 1.0 / det;
    let p = pixel_ndc - ndc0;
    let b1_lin = (p.x * e1.y - p.y * e1.x) * inv_det;
    let b2_lin = (e0.x * p.y - e0.y * p.x) * inv_det;
    let b0_lin = 1.0 - b1_lin - b2_lin;
    let bary_lin = vec3<f32>(b0_lin, b1_lin, b2_lin);

    // Linear screen-space derivatives w.r.t. pixel coordinates.
    let dvp = vb_sanitize_vec2(inv_viewport_half, vec2<f32>(0.0));
    let db1_dx = (e1.y * inv_det) * dvp.x;
    let db1_dy = (-e1.x * inv_det) * dvp.y;
    let db2_dx = (-e0.y * inv_det) * dvp.x;
    let db2_dy = (e0.x * inv_det) * dvp.y;
    let d_lin_dx = vec3<f32>(-(db1_dx + db2_dx), db1_dx, db2_dx);
    let d_lin_dy = vec3<f32>(-(db1_dy + db2_dy), db1_dy, db2_dy);

    // Quotient rule for perspective-correct barycentrics k / sum(k).
    let k = bary_lin * inv_w;
    let sum_k = k.x + k.y + k.z;
    if (!(abs(sum_k) > 1.0e-12) || !(abs(sum_k) <= 1.0e32)) {
        return VisBufBaryDerivs(
            vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0), vec3<f32>(0.0), 0.0, 0u
        );
    }
    let inv_sum = 1.0 / sum_k;
    let inv_sum2 = inv_sum * inv_sum;
    let bary_pc = k * inv_sum;

    let dk_dx = d_lin_dx * inv_w;
    let dk_dy = d_lin_dy * inv_w;
    let dsum_dx = dk_dx.x + dk_dx.y + dk_dx.z;
    let dsum_dy = dk_dy.x + dk_dy.y + dk_dy.z;
    let ddx_bary = (dk_dx * sum_k - k * dsum_dx) * inv_sum2;
    let ddy_bary = (dk_dy * sum_k - k * dsum_dy) * inv_sum2;

    return VisBufBaryDerivs(bary_pc, ddx_bary, ddy_bary, sum_k, 1u);
}

fn visbuf_interp_vec2(a0: vec2<f32>, a1: vec2<f32>, a2: vec2<f32>, b: vec3<f32>) -> vec2<f32> {
    return a0 * b.x + a1 * b.y + a2 * b.z;
}

fn visbuf_interp_vec3(a0: vec3<f32>, a1: vec3<f32>, a2: vec3<f32>, b: vec3<f32>) -> vec3<f32> {
    return a0 * b.x + a1 * b.y + a2 * b.z;
}

fn visbuf_interp_uv_grad(
    uv0: vec2<f32>,
    uv1: vec2<f32>,
    uv2: vec2<f32>,
    bd: VisBufBaryDerivs
) -> vec4<f32> {
    let duv_dx = visbuf_interp_vec2(uv0, uv1, uv2, bd.ddx_bary);
    let duv_dy = visbuf_interp_vec2(uv0, uv1, uv2, bd.ddy_bary);
    return vec4<f32>(duv_dx, duv_dy);
}

// ---------------------------------------------------------------------------
// Virtual Shadow Map (VSM) dirty-page lookup & physical page UV mapping
// ---------------------------------------------------------------------------

struct VsmPageEntry {
    phys_page_x: u32,
    phys_page_y: u32,
    flags: u32,
    pad0: u32,
};

struct VsmPageLookup {
    atlas_uv: vec2<f32>,
    phys_page_xy: vec2<u32>,
    resident: u32,
    dirty: u32,
};

fn vsm_encode_page_entry(phys_x: u32, phys_y: u32, flags: u32) -> u32 {
    return (phys_x & 0xfffu) | ((phys_y & 0xfffu) << 12u) | ((flags & 0xffu) << 24u);
}

fn vsm_decode_page_entry(raw_entry: u32) -> VsmPageEntry {
    return VsmPageEntry(
        raw_entry & 0xfffu,
        (raw_entry >> 12u) & 0xfffu,
        (raw_entry >> 24u) & 0xffu,
        0u
    );
}

fn vsm_page_index_1d(virtual_uv_in: vec2<f32>, vpage_grid_dim_in: u32, mip_offset: u32) -> u32 {
    let grid_dim = max(vpage_grid_dim_in, 1u);
    let vuv = clamp(vb_sanitize_vec2(virtual_uv_in, vec2<f32>(0.0)), vec2<f32>(0.0), vec2<f32>(0.999999));
    let px = min(u32(floor(vuv.x * f32(grid_dim))), grid_dim - 1u);
    let py = min(u32(floor(vuv.y * f32(grid_dim))), grid_dim - 1u);
    return mip_offset + py * grid_dim + px;
}

fn vsm_lookup_page_uv(
    virtual_uv_in: vec2<f32>,
    vpage_grid_dim_in: u32,
    phys_atlas_pages_xy: vec2<u32>,
    page_res_px_in: u32,
    raw_entry: u32
) -> VsmPageLookup {
    let entry = vsm_decode_page_entry(raw_entry);
    let is_res = (entry.flags & VSM_FLAG_RESIDENT) != 0u;
    let is_dirty = (entry.flags & VSM_FLAG_DIRTY) != 0u;
    let atlas_ok = (phys_atlas_pages_xy.x > 0u) && (phys_atlas_pages_xy.y > 0u);
    let bounds_ok = atlas_ok && (entry.phys_page_x < phys_atlas_pages_xy.x) && (entry.phys_page_y < phys_atlas_pages_xy.y);
    if (!is_res || !bounds_ok) {
        return VsmPageLookup(vec2<f32>(0.0), vec2<u32>(0u), 0u, select(0u, 1u, is_dirty));
    }
    let grid_dim = max(vpage_grid_dim_in, 1u);
    let vuv = clamp(vb_sanitize_vec2(virtual_uv_in, vec2<f32>(0.0)), vec2<f32>(0.0), vec2<f32>(0.999999));
    let scaled = vuv * f32(grid_dim);
    let intra = scaled - floor(scaled);
    let page_res = max(f32(max(page_res_px_in, 4u)), 4.0);
    let half_tex = 0.5 / page_res;
    let inset_uv = clamp(intra, vec2<f32>(half_tex), vec2<f32>(1.0 - half_tex));
    let atlas_uv = (vec2<f32>(f32(entry.phys_page_x), f32(entry.phys_page_y)) + inset_uv) /
        vec2<f32>(f32(phys_atlas_pages_xy.x), f32(phys_atlas_pages_xy.y));
    return VsmPageLookup(
        atlas_uv,
        vec2<u32>(entry.phys_page_x, entry.phys_page_y),
        1u,
        select(0u, 1u, is_dirty)
    );
}

// ---------------------------------------------------------------------------
// Radiance Cascades bilinear interval merge
// ---------------------------------------------------------------------------

struct RcIntervalSample {
    radiance: vec3<f32>,
    transmittance: f32,
};

fn rc_merge_cascades(
    near_s: RcIntervalSample,
    far_00: RcIntervalSample,
    far_10: RcIntervalSample,
    far_01: RcIntervalSample,
    far_11: RcIntervalSample,
    frac_uv_in: vec2<f32>
) -> RcIntervalSample {
    let f = clamp(vb_sanitize_vec2(frac_uv_in, vec2<f32>(0.5)), vec2<f32>(0.0), vec2<f32>(1.0));
    let r0 = mix(max(vb_sanitize_vec3(far_00.radiance, vec3<f32>(0.0)), vec3<f32>(0.0)),
                 max(vb_sanitize_vec3(far_10.radiance, vec3<f32>(0.0)), vec3<f32>(0.0)), f.x);
    let r1 = mix(max(vb_sanitize_vec3(far_01.radiance, vec3<f32>(0.0)), vec3<f32>(0.0)),
                 max(vb_sanitize_vec3(far_11.radiance, vec3<f32>(0.0)), vec3<f32>(0.0)), f.x);
    let far_rad = mix(r0, r1, f.y);

    let t0 = mix(clamp(vb_sanitize_f32(far_00.transmittance, 1.0), 0.0, 1.0),
                 clamp(vb_sanitize_f32(far_10.transmittance, 1.0), 0.0, 1.0), f.x);
    let t1 = mix(clamp(vb_sanitize_f32(far_01.transmittance, 1.0), 0.0, 1.0),
                 clamp(vb_sanitize_f32(far_11.transmittance, 1.0), 0.0, 1.0), f.x);
    let far_t = mix(t0, t1, f.y);

    let near_r = max(vb_sanitize_vec3(near_s.radiance, vec3<f32>(0.0)), vec3<f32>(0.0));
    let near_t = clamp(vb_sanitize_f32(near_s.transmittance, 1.0), 0.0, 1.0);
    return RcIntervalSample(near_r + near_t * far_rad, near_t * far_t);
}

fn rc_merge_cascades_weighted(
    near_s: RcIntervalSample,
    far_00: RcIntervalSample,
    far_10: RcIntervalSample,
    far_01: RcIntervalSample,
    far_11: RcIntervalSample,
    weights_in: vec4<f32>
) -> RcIntervalSample {
    let w = max(vec4<f32>(
        vb_sanitize_f32(weights_in.x, 0.0),
        vb_sanitize_f32(weights_in.y, 0.0),
        vb_sanitize_f32(weights_in.z, 0.0),
        vb_sanitize_f32(weights_in.w, 0.0)
    ), vec4<f32>(0.0));
    let w_sum = w.x + w.y + w.z + w.w;
    let near_r = max(vb_sanitize_vec3(near_s.radiance, vec3<f32>(0.0)), vec3<f32>(0.0));
    let near_t = clamp(vb_sanitize_f32(near_s.transmittance, 1.0), 0.0, 1.0);
    if (w_sum <= 1.0e-8) {
        return RcIntervalSample(near_r, near_t);
    }
    let wn = w / w_sum;
    let far_rad = max(vb_sanitize_vec3(far_00.radiance, vec3<f32>(0.0)), vec3<f32>(0.0)) * wn.x +
                  max(vb_sanitize_vec3(far_10.radiance, vec3<f32>(0.0)), vec3<f32>(0.0)) * wn.y +
                  max(vb_sanitize_vec3(far_01.radiance, vec3<f32>(0.0)), vec3<f32>(0.0)) * wn.z +
                  max(vb_sanitize_vec3(far_11.radiance, vec3<f32>(0.0)), vec3<f32>(0.0)) * wn.w;
    let far_t = clamp(vb_sanitize_f32(far_00.transmittance, 1.0), 0.0, 1.0) * wn.x +
                clamp(vb_sanitize_f32(far_10.transmittance, 1.0), 0.0, 1.0) * wn.y +
                clamp(vb_sanitize_f32(far_01.transmittance, 1.0), 0.0, 1.0) * wn.z +
                clamp(vb_sanitize_f32(far_11.transmittance, 1.0), 0.0, 1.0) * wn.w;
    return RcIntervalSample(near_r + near_t * far_rad, near_t * far_t);
}

// ---------------------------------------------------------------------------
// SVGF edge-stopping a-trous spatial filter weights
// ---------------------------------------------------------------------------

struct SvgfEdgeParams {
    sigma_depth: f32,
    sigma_normal: f32,
    sigma_luma: f32,
    variance_eps: f32,
};

fn svgf_atrous_kernel_weight(offset_step: i32) -> f32 {
    let a = abs(offset_step);
    if (a == 0i) { return 0.375; }
    if (a == 1i) { return 0.25; }
    if (a == 2i) { return 0.0625; }
    return 0.0;
}

fn svgf_depth_weight(
    z_center: f32,
    z_sample: f32,
    dz_dxy: vec2<f32>,
    offset_px: vec2<f32>,
    sigma_depth_in: f32
) -> f32 {
    let zc = vb_sanitize_f32(z_center, 0.0);
    let zs = vb_sanitize_f32(z_sample, zc);
    let grad = vb_sanitize_vec2(dz_dxy, vec2<f32>(0.0));
    let expected = abs(dot(grad, offset_px));
    let sigma_z = max(vb_sanitize_f32(sigma_depth_in, 1.0), 1.0e-4) * (expected + 1.0e-3);
    let diff = abs(zc - zs);
    return exp(-clamp(diff / max(sigma_z, 1.0e-6), 0.0, 64.0));
}

fn svgf_normal_weight(n_center: vec3<f32>, n_sample: vec3<f32>, sigma_normal_in: f32) -> f32 {
    let nc = vb_safe_normalize(n_center, vec3<f32>(0.0, 0.0, 1.0));
    let ns = vb_safe_normalize(n_sample, vec3<f32>(0.0, 0.0, 1.0));
    let d = clamp(dot(nc, ns), 0.0, 1.0);
    let exp_n = clamp(vb_sanitize_f32(sigma_normal_in, 128.0), 1.0, 256.0);
    return vb_safe_pow(d, exp_n);
}

fn svgf_luma_weight(
    lum_center: f32,
    lum_sample: f32,
    filtered_var: f32,
    sigma_luma_in: f32,
    variance_eps_in: f32
) -> f32 {
    let lc = max(vb_sanitize_f32(lum_center, 0.0), 0.0);
    let ls = max(vb_sanitize_f32(lum_sample, lc), 0.0);
    let v = max(vb_sanitize_f32(filtered_var, 0.0), 0.0);
    let eps = max(vb_sanitize_f32(variance_eps_in, 1.0e-4), 1.0e-6);
    let sig_l = max(vb_sanitize_f32(sigma_luma_in, 4.0), 1.0e-4) * sqrt(v) + eps;
    let diff = abs(lc - ls);
    return exp(-clamp(vb_safe_div(diff, sig_l, 0.0), 0.0, 64.0));
}

fn svgf_edge_stopping_weight(
    kernel_dx: i32,
    kernel_dy: i32,
    step_px: f32,
    z_center: f32,
    z_sample: f32,
    dz_dxy: vec2<f32>,
    n_center: vec3<f32>,
    n_sample: vec3<f32>,
    lum_center: f32,
    lum_sample: f32,
    filtered_var: f32,
    params: SvgfEdgeParams
) -> f32 {
    let kw = svgf_atrous_kernel_weight(kernel_dx) * svgf_atrous_kernel_weight(kernel_dy);
    if (kw <= 0.0) {
        return 0.0;
    }
    let off_px = vec2<f32>(f32(kernel_dx), f32(kernel_dy)) * max(vb_sanitize_f32(step_px, 1.0), 0.0);
    let wz = svgf_depth_weight(z_center, z_sample, dz_dxy, off_px, params.sigma_depth);
    let wn = svgf_normal_weight(n_center, n_sample, params.sigma_normal);
    let wl = svgf_luma_weight(lum_center, lum_sample, filtered_var, params.sigma_luma, params.variance_eps);
    return max(vb_sanitize_f32(kw * wz * wn * wl, 0.0), 0.0);
}
