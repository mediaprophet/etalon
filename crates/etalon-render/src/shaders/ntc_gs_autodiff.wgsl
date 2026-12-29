// Copyright (c) 2026 Timothy Charles Holborn. Licensed under CC BY-NC-ND 4.0

// Pure WGSL library for .p64 NTC latent material MLP decoding (f16 emu),
// ORCA/NRC XXHash32 hash-grid query encoding, 3DGS/4DGS covariance projection
// and temporal slicing, and visbuffer reverse-mode Lambert+GGX autodiff.
// Zero bindings, zero non-ASCII, integer hashing only.

const NTC_POW_EPS: f32 = 1.0e-6;
const NTC_PI: f32 = 3.14159265;
const NTC_INV_PI: f32 = 0.31830989;
const NTC_ACT_RELU: u32 = 0u;
const NTC_ACT_LEAKY_RELU: u32 = 1u;
const NTC_ACT_GELU: u32 = 2u;
const NTC_SH_C0: f32 = 0.28209479;
const NTC_SH_C1: f32 = 0.48860251;

// ---------------------------------------------------------------------------
// Safety guards and exact f16 software decode
// ---------------------------------------------------------------------------

fn ntc_sanitize_f32(x: f32, fallback: f32) -> f32 {
    let ok = (x == x) && (abs(x) <= 1.0e20);
    return select(fallback, x, ok);
}

fn ntc_sanitize_vec3(v: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        ntc_sanitize_f32(v.x, fallback.x),
        ntc_sanitize_f32(v.y, fallback.y),
        ntc_sanitize_f32(v.z, fallback.z)
    );
}

fn ntc_safe_div(num: f32, den: f32, fallback: f32) -> f32 {
    let n = ntc_sanitize_f32(num, 0.0);
    let d = ntc_sanitize_f32(den, 0.0);
    let ok = abs(d) > 1.0e-12;
    return select(fallback, n / select(1.0, d, ok), ok);
}

fn ntc_safe_pow(base: f32, exponent: f32) -> f32 {
    let b = clamp(ntc_sanitize_f32(base, NTC_POW_EPS), NTC_POW_EPS, 1.0e12);
    let e = clamp(ntc_sanitize_f32(exponent, 1.0), -16.0, 64.0);
    return pow(b, e);
}

fn ntc_safe_sqrt(x: f32) -> f32 {
    return sqrt(max(ntc_sanitize_f32(x, 0.0), 0.0));
}

fn ntc_safe_exp(x: f32) -> f32 {
    return exp(clamp(ntc_sanitize_f32(x, 0.0), -40.0, 40.0));
}

fn ntc_safe_normalize(v: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let s = ntc_sanitize_vec3(v, fallback);
    let m2 = dot(s, s);
    let ok = (m2 == m2) && (m2 > 1.0e-12) && (m2 <= 1.0e38);
    if (ok) {
        return s * inverseSqrt(m2);
    }
    return fallback;
}

fn ntc_sigmoid(x: f32) -> f32 {
    return 1.0 / (1.0 + ntc_safe_exp(-x));
}

fn ntc_f16_to_f32(bits_in: u32) -> f32 {
    let bits = bits_in & 0xffffu;
    let sign_bit = (bits & 0x8000u) << 16u;
    let exp_bits = (bits >> 10u) & 0x1fu;
    let frac_bits = bits & 0x3ffu;
    if (exp_bits == 0x1fu) {
        return 0.0;
    }
    if (exp_bits == 0u) {
        if (frac_bits == 0u) {
            return bitcast<f32>(sign_bit);
        }
        let s = select(1.0, -1.0, sign_bit != 0u);
        return s * f32(frac_bits) * 5.96046448e-8;
    }
    let f32_exp = (exp_bits + 112u) << 23u;
    let f32_frac = frac_bits << 13u;
    return ntc_sanitize_f32(bitcast<f32>(sign_bit | f32_exp | f32_frac), 0.0);
}

fn ntc_unpack_f16_at(packed: u32, is_hi: bool) -> f32 {
    let half_bits = select(packed & 0xffffu, (packed >> 16u) & 0xffffu, is_hi);
    return ntc_f16_to_f32(half_bits);
}

// ---------------------------------------------------------------------------
// 1. .p64 Neural Texture Compression (NTC) tiny MLP decoder (f16 emu)
// ---------------------------------------------------------------------------

struct NtcMlpWeightsF16 {
    w1: array<u32, 32>,
    b1: array<u32, 4>,
    w2: array<u32, 32>,
    b2: array<u32, 4>,
    w3: array<u32, 32>,
    b3: array<u32, 4>,
    act_mode: u32,
    latent_scale: f32,
}

struct NtcMaterialSample {
    albedo: vec3<f32>,
    roughness: f32,
    normal_ts: vec3<f32>,
    ao: f32,
}

fn ntc_unpack_latent_i8x4(packed: u32, scale_in: f32) -> vec4<f32> {
    let sc = clamp(ntc_sanitize_f32(scale_in, 1.0), 0.0, 16.0);
    let b0 = i32((packed & 0xffu) << 24u) >> 24u;
    let b1 = i32(((packed >> 8u) & 0xffu) << 24u) >> 24u;
    let b2 = i32(((packed >> 16u) & 0xffu) << 24u) >> 24u;
    let b3 = i32(((packed >> 24u) & 0xffu) << 24u) >> 24u;
    let inv = sc / 127.0;
    return vec4<f32>(f32(b0) * inv, f32(b1) * inv, f32(b2) * inv, f32(b3) * inv);
}

fn ntc_tri_wave_u16(phase_in: u32) -> f32 {
    let p = phase_in & 0xffffu;
    let folded = select(p, 0xffffu - p, (p & 0x8000u) != 0u);
    return (f32(folded) * (2.0 / 32767.0)) - 1.0;
}

fn ntc_uv_int_fourier4(uv: vec2<f32>) -> vec4<f32> {
    let u = ntc_sanitize_f32(uv.x, 0.0);
    let v = ntc_sanitize_f32(uv.y, 0.0);
    let u_wrapped = u - floor(u);
    let v_wrapped = v - floor(v);
    let pu = u32(clamp(u_wrapped, 0.0, 0.999985) * 65536.0) & 0xffffu;
    let pv = u32(clamp(v_wrapped, 0.0, 0.999985) * 65536.0) & 0xffffu;
    return vec4<f32>(
        ntc_tri_wave_u16(pu),
        ntc_tri_wave_u16(pu + 0x4000u),
        ntc_tri_wave_u16(pv * 2u),
        ntc_tri_wave_u16(pv * 2u + 0x4000u)
    );
}

fn ntc_activation(x_in: f32, mode: u32) -> f32 {
    let x = ntc_sanitize_f32(x_in, 0.0);
    if (mode == NTC_ACT_LEAKY_RELU) {
        return select(0.01 * x, x, x >= 0.0);
    }
    if (mode == NTC_ACT_GELU) {
        let xc = clamp(x, -10.0, 10.0);
        let poly = 0.79788456 * (xc + 0.044715 * xc * xc * xc);
        let t = tanh(clamp(poly, -12.0, 12.0));
        return 0.5 * xc * (1.0 + t);
    }
    return max(x, 0.0);
}

fn ntc_eval_mlp_f16_emu(
    latent_packed: u32,
    uv: vec2<f32>,
    weights: NtcMlpWeightsF16
) -> NtcMaterialSample {
    let lat = ntc_unpack_latent_i8x4(latent_packed, weights.latent_scale);
    let feat = ntc_uv_int_fourier4(uv);
    var h0: array<f32, 8> = array<f32, 8>(
        lat.x, lat.y, lat.z, lat.w,
        feat.x, feat.y, feat.z, feat.w
    );
    var w1: array<u32, 32> = weights.w1;
    var b1: array<u32, 4> = weights.b1;
    var w2: array<u32, 32> = weights.w2;
    var b2: array<u32, 4> = weights.b2;
    var w3: array<u32, 32> = weights.w3;
    var b3: array<u32, 4> = weights.b3;

    var h1: array<f32, 8>;
    for (var o: u32 = 0u; o < 8u; o = o + 1u) {
        var acc = ntc_unpack_f16_at(b1[o >> 1u], (o & 1u) != 0u);
        let row = o * 8u;
        for (var k: u32 = 0u; k < 8u; k = k + 1u) {
            let idx = row + k;
            let wv = ntc_unpack_f16_at(w1[idx >> 1u], (idx & 1u) != 0u);
            acc = acc + wv * h0[k];
        }
        h1[o] = ntc_activation(acc, weights.act_mode);
    }

    var h2: array<f32, 8>;
    for (var o: u32 = 0u; o < 8u; o = o + 1u) {
        var acc = ntc_unpack_f16_at(b2[o >> 1u], (o & 1u) != 0u);
        let row = o * 8u;
        for (var k: u32 = 0u; k < 8u; k = k + 1u) {
            let idx = row + k;
            let wv = ntc_unpack_f16_at(w2[idx >> 1u], (idx & 1u) != 0u);
            acc = acc + wv * h1[k];
        }
        h2[o] = ntc_activation(acc, weights.act_mode);
    }

    var raw_out: array<f32, 8>;
    for (var o: u32 = 0u; o < 8u; o = o + 1u) {
        var acc = ntc_unpack_f16_at(b3[o >> 1u], (o & 1u) != 0u);
        let row = o * 8u;
        for (var k: u32 = 0u; k < 8u; k = k + 1u) {
            let idx = row + k;
            let wv = ntc_unpack_f16_at(w3[idx >> 1u], (idx & 1u) != 0u);
            acc = acc + wv * h2[k];
        }
        raw_out[o] = ntc_sanitize_f32(acc, 0.0);
    }

    let albedo = vec3<f32>(
        ntc_sigmoid(raw_out[0]),
        ntc_sigmoid(raw_out[1]),
        ntc_sigmoid(raw_out[2])
    );
    let normal_raw = vec3<f32>(
        raw_out[3],
        raw_out[4],
        max(raw_out[5], 1.0e-4)
    );
    let normal_ts = ntc_safe_normalize(normal_raw, vec3<f32>(0.0, 0.0, 1.0));
    let roughness = clamp(ntc_sigmoid(raw_out[6]), 0.04, 1.0);
    let ao = clamp(ntc_sigmoid(raw_out[7]), 0.0, 1.0);

    return NtcMaterialSample(albedo, roughness, normal_ts, ao);
}

// ---------------------------------------------------------------------------
// 2. ORCA / Neural Radiance Cache (NRC) encoding and XXHash32 hash-grid
// ---------------------------------------------------------------------------

fn nrc_rotl32(x: u32, r: u32) -> u32 {
    return (x << r) | (x >> (32u - r));
}

fn nrc_xxhash32_mix(h_in: u32, val: u32) -> u32 {
    var h = h_in + val * 0xc2b2ae3du;
    h = nrc_rotl32(h, 17u) * 0x27d4eb2fu;
    return h;
}

fn nrc_xxhash32_grid(ix: i32, iy: i32, iz: i32, level: u32, table_size: u32) -> u32 {
    var h: u32 = 0x165667b1u + 16u + level * 0x9e3779b1u;
    h = nrc_xxhash32_mix(h, bitcast<u32>(ix));
    h = nrc_xxhash32_mix(h, bitcast<u32>(iy));
    h = nrc_xxhash32_mix(h, bitcast<u32>(iz));
    h = h ^ (h >> 15u);
    h = h * 0x85ebca77u;
    h = h ^ (h >> 13u);
    h = h * 0xc2b2ae3du;
    h = h ^ (h >> 16u);
    let sz = max(table_size, 1u);
    return h % sz;
}

struct NrcQueryFeatures {
    pos_tri: vec4<f32>,
    dir_sh: vec4<f32>,
    hash_level0: u32,
    hash_level1: u32,
    frac_uvw: vec3<f32>,
    valid: u32,
}

fn nrc_encode_pos_dir_features(
    world_pos: vec3<f32>,
    view_dir: vec3<f32>,
    bounds_min: vec3<f32>,
    bounds_max: vec3<f32>,
    res0_in: f32,
    res1_in: f32,
    table_size: u32
) -> NrcQueryFeatures {
    let p = ntc_sanitize_vec3(world_pos, vec3<f32>(0.0, 0.0, 0.0));
    let bmin = ntc_sanitize_vec3(bounds_min, vec3<f32>(-1.0, -1.0, -1.0));
    let bmax = ntc_sanitize_vec3(bounds_max, vec3<f32>(1.0, 1.0, 1.0));
    let span = max(bmax - bmin, vec3<f32>(1.0e-4, 1.0e-4, 1.0e-4));
    let uvw = clamp((p - bmin) / span, vec3<f32>(0.0, 0.0, 0.0), vec3<f32>(0.999985, 0.999985, 0.999985));

    let r0 = clamp(ntc_sanitize_f32(res0_in, 16.0), 1.0, 65536.0);
    let r1 = clamp(ntc_sanitize_f32(res1_in, 64.0), 1.0, 65536.0);
    let g0 = uvw * r0;
    let g1 = uvw * r1;
    let c0 = vec3<i32>(i32(floor(g0.x)), i32(floor(g0.y)), i32(floor(g0.z)));
    let c1 = vec3<i32>(i32(floor(g1.x)), i32(floor(g1.y)), i32(floor(g1.z)));

    let px = u32(uvw.x * 65536.0) & 0xffffu;
    let py = u32(uvw.y * 65536.0) & 0xffffu;
    let pz = u32(uvw.z * 65536.0) & 0xffffu;
    let pos_tri = vec4<f32>(
        ntc_tri_wave_u16(px),
        ntc_tri_wave_u16(py),
        ntc_tri_wave_u16(pz),
        ntc_tri_wave_u16(px * 4u + py * 2u + pz)
    );

    let d = ntc_safe_normalize(view_dir, vec3<f32>(0.0, 0.0, 1.0));
    let dir_sh = vec4<f32>(NTC_SH_C0, NTC_SH_C1 * d.x, NTC_SH_C1 * d.y, NTC_SH_C1 * d.z);

    let h0 = nrc_xxhash32_grid(c0.x, c0.y, c0.z, 0u, table_size);
    let h1 = nrc_xxhash32_grid(c1.x, c1.y, c1.z, 1u, table_size);
    let frac_uvw = g0 - floor(g0);
    let ok = select(0u, 1u, table_size > 0u);
    return NrcQueryFeatures(pos_tri, dir_sh, h0, h1, frac_uvw, ok);
}

// ---------------------------------------------------------------------------
// 3. 3DGS / 4DGS covariance projection, temporal slice, SH 0-1, blending
// ---------------------------------------------------------------------------

struct Gs2dProjection {
    cov_a: f32,
    cov_b: f32,
    cov_c: f32,
    radius_px: f32,
    valid: u32,
}

struct Gs3dSliceResult {
    mean_3d: vec3<f32>,
    temporal_weight: f32,
    cov_xx: f32,
    cov_xy: f32,
    cov_xz: f32,
    cov_yy: f32,
    cov_yz: f32,
    cov_zz: f32,
    valid: u32,
}

struct GsBlendState {
    accum_rgb: vec3<f32>,
    transmittance: f32,
}

fn gs_eval_sh_band01(
    sh0: vec3<f32>,
    sh_x: vec3<f32>,
    sh_y: vec3<f32>,
    sh_z: vec3<f32>,
    view_dir: vec3<f32>
) -> vec3<f32> {
    let d = ntc_safe_normalize(view_dir, vec3<f32>(0.0, 0.0, 1.0));
    let raw = NTC_SH_C0 * ntc_sanitize_vec3(sh0, vec3<f32>(0.0, 0.0, 0.0))
        + NTC_SH_C1 * (
            d.y * ntc_sanitize_vec3(sh_y, vec3<f32>(0.0, 0.0, 0.0))
            + d.z * ntc_sanitize_vec3(sh_z, vec3<f32>(0.0, 0.0, 0.0))
            + d.x * ntc_sanitize_vec3(sh_x, vec3<f32>(0.0, 0.0, 0.0))
        );
    return max(raw + vec3<f32>(0.5, 0.5, 0.5), vec3<f32>(0.0, 0.0, 0.0));
}

fn gs3d_cov_project_2d(
    cov_row0: vec3<f32>,
    cov_row1: vec3<f32>,
    cov_row2: vec3<f32>,
    cam_pos: vec3<f32>,
    focal_xy: vec2<f32>,
    lowpass_var_in: f32
) -> Gs2dProjection {
    let cp = ntc_sanitize_vec3(cam_pos, vec3<f32>(0.0, 0.0, 1.0));
    if (cp.z <= 1.0e-4) {
        return Gs2dProjection(0.0, 0.0, 0.0, 0.0, 0u);
    }
    let fx = clamp(ntc_sanitize_f32(focal_xy.x, 1.0), 1.0e-3, 1.0e6);
    let fy = clamp(ntc_sanitize_f32(focal_xy.y, 1.0), 1.0e-3, 1.0e6);
    let inv_z = 1.0 / cp.z;
    let inv_z2 = inv_z * inv_z;

    let j0 = vec3<f32>(fx * inv_z, 0.0, -fx * cp.x * inv_z2);
    let j1 = vec3<f32>(0.0, fy * inv_z, -fy * cp.y * inv_z2);

    let r0 = ntc_sanitize_vec3(cov_row0, vec3<f32>(1.0e-4, 0.0, 0.0));
    let r1 = ntc_sanitize_vec3(cov_row1, vec3<f32>(0.0, 1.0e-4, 0.0));
    let r2 = ntc_sanitize_vec3(cov_row2, vec3<f32>(0.0, 0.0, 1.0e-4));

    let sj0 = vec3<f32>(dot(r0, j0), dot(r1, j0), dot(r2, j0));
    let sj1 = vec3<f32>(dot(r0, j1), dot(r1, j1), dot(r2, j1));
    let lp = max(ntc_sanitize_f32(lowpass_var_in, 0.3), 1.0e-4);

    let cov_a = max(dot(j0, sj0) + lp, lp);
    let cov_c = max(dot(j1, sj1) + lp, lp);
    let max_b = 0.999 * ntc_safe_sqrt(cov_a) * ntc_safe_sqrt(cov_c);
    let cov_b = clamp(ntc_sanitize_f32(dot(j0, sj1), 0.0), -max_b, max_b);

    let mid = 0.5 * (cov_a + cov_c);
    let diff = 0.5 * (cov_a - cov_c);
    let disc = ntc_safe_sqrt(diff * diff + cov_b * cov_b);
    let lambda_max = max(mid + disc, 0.0);
    let radius_px = 3.0 * ntc_safe_sqrt(lambda_max);

    return Gs2dProjection(cov_a, cov_b, cov_c, radius_px, 1u);
}

fn gs4d_temporal_slice_eval(
    mean_4d: vec4<f32>,
    cov_xx_xy_xz: vec3<f32>,
    cov_yy_yz_zz: vec3<f32>,
    cov_xt: vec3<f32>,
    sigma_t_in: f32,
    t_frame_in: f32
) -> Gs3dSliceResult {
    let st = ntc_sanitize_f32(sigma_t_in, -1.0);
    let tf = ntc_sanitize_f32(t_frame_in, 0.0);
    if (st <= 1.0e-6 || st > 1.0e18 || !(abs(t_frame_in) <= 1.0e20)) {
        return Gs3dSliceResult(
            vec3<f32>(0.0, 0.0, 0.0), 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0u
        );
    }
    let var_t = st * st;
    let inv_var_t = 1.0 / var_t;
    let mt = ntc_sanitize_f32(mean_4d.w, 0.0);
    let dt = tf - mt;
    let t_arg = -0.5 * dt * dt * inv_var_t;
    let t_weight = ntc_safe_exp(min(t_arg, 0.0));

    let cxt = ntc_sanitize_vec3(cov_xt, vec3<f32>(0.0, 0.0, 0.0));
    let m3 = ntc_sanitize_vec3(mean_4d.xyz, vec3<f32>(0.0, 0.0, 0.0));
    let mean_3d = m3 + cxt * (dt * inv_var_t);

    let s0 = ntc_sanitize_vec3(cov_xx_xy_xz, vec3<f32>(1.0e-4, 0.0, 0.0));
    let s1 = ntc_sanitize_vec3(cov_yy_yz_zz, vec3<f32>(1.0e-4, 0.0, 1.0e-4));

    let cxx = max(s0.x - cxt.x * cxt.x * inv_var_t, 1.0e-6);
    let cyy = max(s1.x - cxt.y * cxt.y * inv_var_t, 1.0e-6);
    let czz = max(s1.z - cxt.z * cxt.z * inv_var_t, 1.0e-6);
    let sx = ntc_safe_sqrt(cxx);
    let sy = ntc_safe_sqrt(cyy);
    let sz = ntc_safe_sqrt(czz);
    let lim_xy = 0.999 * sx * sy;
    let lim_xz = 0.999 * sx * sz;
    let lim_yz = 0.999 * sy * sz;
    var cxy = clamp(ntc_sanitize_f32(s0.y - cxt.x * cxt.y * inv_var_t, 0.0), -lim_xy, lim_xy);
    var cxz = clamp(ntc_sanitize_f32(s0.z - cxt.x * cxt.z * inv_var_t, 0.0), -lim_xz, lim_xz);
    var cyz = clamp(ntc_sanitize_f32(s1.y - cxt.y * cxt.z * inv_var_t, 0.0), -lim_yz, lim_yz);
    for (var k: u32 = 0u; k < 4u; k = k + 1u) {
        let rxy = cxy / max(sx * sy, 1.0e-12);
        let rxz = cxz / max(sx * sz, 1.0e-12);
        let ryz = cyz / max(sy * sz, 1.0e-12);
        let det_r = 1.0 + 2.0 * rxy * rxz * ryz - (rxy * rxy + rxz * rxz + ryz * ryz);
        if (det_r > 1.0e-6) {
            break;
        }
        cxy = cxy * 0.5;
        cxz = cxz * 0.5;
        cyz = cyz * 0.5;
    }

    return Gs3dSliceResult(mean_3d, t_weight, cxx, cxy, cxz, cyy, cyz, czz, 1u);
}

fn gs_front_to_back_blend(
    state: GsBlendState,
    splat_rgb: vec3<f32>,
    splat_alpha_in: f32
) -> GsBlendState {
    let t = clamp(ntc_sanitize_f32(state.transmittance, 0.0), 0.0, 1.0);
    let a = clamp(ntc_sanitize_f32(splat_alpha_in, 0.0), 0.0, 0.99);
    let rgb = max(ntc_sanitize_vec3(splat_rgb, vec3<f32>(0.0, 0.0, 0.0)), vec3<f32>(0.0, 0.0, 0.0));
    let next_rgb = state.accum_rgb + rgb * (t * a);
    let next_t = t * (1.0 - a);
    return GsBlendState(next_rgb, next_t);
}

// ---------------------------------------------------------------------------
// 4. visbuffer_autodiff reverse-mode Lambert + GGX adjoint
// ---------------------------------------------------------------------------

struct AdLambertGgxGrad {
    dl_dalbedo: vec3<f32>,
    dl_droughness: f32,
    rgb: vec3<f32>,
    valid: u32,
}

fn ad_lambert_ggx_grad_albedo_roughness(
    albedo_in: vec3<f32>,
    roughness_in: f32,
    n_in: vec3<f32>,
    v_in: vec3<f32>,
    l_in: vec3<f32>,
    light_rgb_in: vec3<f32>,
    dl_drgb_in: vec3<f32>
) -> AdLambertGgxGrad {
    let n = ntc_safe_normalize(n_in, vec3<f32>(0.0, 0.0, 1.0));
    let v = ntc_safe_normalize(v_in, vec3<f32>(0.0, 0.0, 1.0));
    let l = ntc_safe_normalize(l_in, vec3<f32>(0.0, 0.0, 1.0));
    let raw_nl = dot(n, l);
    let raw_nv = dot(n, v);
    if (raw_nl <= 0.0 || raw_nv <= 0.0) {
        return AdLambertGgxGrad(
            vec3<f32>(0.0, 0.0, 0.0), 0.0, vec3<f32>(0.0, 0.0, 0.0), 0u
        );
    }

    let alb_raw = ntc_sanitize_vec3(albedo_in, vec3<f32>(0.5, 0.5, 0.5));
    let albedo = clamp(alb_raw, vec3<f32>(0.0, 0.0, 0.0), vec3<f32>(1.0, 1.0, 1.0));
    let r_raw = ntc_sanitize_f32(roughness_in, 0.5);
    let r = clamp(r_raw, 0.04, 1.0);
    let light_rgb = max(ntc_sanitize_vec3(light_rgb_in, vec3<f32>(1.0, 1.0, 1.0)), vec3<f32>(0.0, 0.0, 0.0));
    let dl_drgb = ntc_sanitize_vec3(dl_drgb_in, vec3<f32>(0.0, 0.0, 0.0));

    let ndotl = clamp(raw_nl, 1.0e-4, 1.0);
    let ndotv = clamp(raw_nv, 1.0e-4, 1.0);
    let h = ntc_safe_normalize(l + v, n);
    let ndoth = clamp(dot(n, h), 0.0, 1.0);
    let vdoth = clamp(dot(v, h), 0.0, 1.0);

    let a = r * r;
    let a2 = a * a;
    let nh2 = ndoth * ndoth;
    let den = max(nh2 * a2 + (1.0 - nh2), 1.0e-6);
    let inv_den = 1.0 / den;
    let inv_den2 = inv_den * inv_den;
    let ndf = a2 * NTC_INV_PI * inv_den2;
    let dndf_da2 = (den - 2.0 * a2 * nh2) * NTC_INV_PI * inv_den2 * inv_den;
    let da2_dr = 4.0 * r * a;

    let rp1 = r + 1.0;
    let k = (rp1 * rp1) * 0.125;
    let dk_dr = rp1 * 0.25;
    let dl_k = max(ndotl * (1.0 - k) + k, 1.0e-6);
    let dv_k = max(ndotv * (1.0 - k) + k, 1.0e-6);
    let g1_l = ndotl / dl_k;
    let g1_v = ndotv / dv_k;
    let dg1_l_dk = -ndotl * (1.0 - ndotl) / max(dl_k * dl_k, 1.0e-9);
    let dg1_v_dk = -ndotv * (1.0 - ndotv) / max(dv_k * dv_k, 1.0e-9);
    let g_term = g1_l * g1_v;
    let dg_dr = (dg1_l_dk * g1_v + g1_l * dg1_v_dk) * dk_dr;

    let f0 = 0.04;
    let fres = f0 + (1.0 - f0) * ntc_safe_pow(1.0 - vdoth, 5.0);
    let inv_spec_den = 1.0 / max(4.0 * ndotl * ndotv, 1.0e-6);
    let f_spec = ndf * g_term * fres * inv_spec_den;
    let df_spec_dr = (dndf_da2 * da2_dr * g_term + ndf * dg_dr) * fres * inv_spec_den;

    let rad_factor = light_rgb * ndotl;
    let rgb = (albedo * NTC_INV_PI + vec3<f32>(f_spec, f_spec, f_spec)) * rad_factor;
    let alb_unclamped = vec3<f32>(
        select(0.0, 1.0, (alb_raw.x > 0.0) && (alb_raw.x < 1.0)),
        select(0.0, 1.0, (alb_raw.y > 0.0) && (alb_raw.y < 1.0)),
        select(0.0, 1.0, (alb_raw.z > 0.0) && (alb_raw.z < 1.0))
    );
    let dl_dalbedo = dl_drgb * rad_factor * NTC_INV_PI * alb_unclamped;
    let dl_dfspec = dot(dl_drgb, rad_factor);
    let r_unclamped = select(0.0, 1.0, (r_raw > 0.04) && (r_raw < 1.0));
    let dl_droughness = dl_dfspec * df_spec_dr * r_unclamped;

    return AdLambertGgxGrad(dl_dalbedo, dl_droughness, rgb, 1u);
}
