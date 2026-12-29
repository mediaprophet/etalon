// Copyright (c) 2026 Timothy Charles Holborn. Licensed under CC BY-NC-ND 4.0
//
// Unified Integer Seeded-Generation, Procedural Noise & STBN Library (`procedural_noise.wgsl`)
//
// Bit-identical integer hash primitives matching `etalon-render::seeded_noise`:
// - `pcg32_hash` (PCG-RXS-M-XS 32-bit stateless permutation)
// - `xxhash32_u4` (exact XXHash32 over 4 little-endian u32 words, seed = 0)
// - `derive_instance_seed` (quantized canonical world-coordinate instance seed)
// Zero floating-point trig (`sin`/`cos`/`fract`) is used in any hash primitive.
//
// Procedural noise suite:
// - 4D Simplex / OpenSimplex2-style noise (branchless integer-hashed gradients)
// - 3D Worley cellular noise (F1, F2, edge = F2 - F1)
// - 3D Gradient, Ridged fBm, Billow fBm, Standard fBm
// - 3D Domain Warping
// - 3D & 4D Divergence-Free Curl Noise
// - 2D Gabor & 3D Anisotropic Noise
// - Spatio-Temporal Blue Noise (STBN) tile coordinate & R2 temporal helpers

const XXH_PRIME32_1: u32 = 0x9E3779B1u;
const XXH_PRIME32_2: u32 = 0x85EBCA77u;
const XXH_PRIME32_3: u32 = 0xC2B2AE3Du;
const XXH_PRIME32_4: u32 = 0x27D4EB2Fu;
const XXH_PRIME32_5: u32 = 0x165667B1u;

const INV_2_24: f32 = 0.000000059604644775390625; // 1.0 / 16777216.0
const TWO_PI_NOISE: f32 = 6.283185307179586;

// Stateless PCG-RXS-M-XS 32-bit integer hash (bit-identical to Rust `pcg32`).
fn pcg32_hash(input: u32) -> u32 {
    let state = input * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn xxh_rotl32(value: u32, shift: u32) -> u32 {
    return (value << shift) | (value >> (32u - shift));
}

fn xxh_round32(acc: u32, lane: u32) -> u32 {
    let a = acc + lane * XXH_PRIME32_2;
    return xxh_rotl32(a, 13u) * XXH_PRIME32_1;
}

fn xxh_avalanche32(h_in: u32) -> u32 {
    var h = h_in;
    h = h ^ (h >> 15u);
    h = h * XXH_PRIME32_2;
    h = h ^ (h >> 13u);
    h = h * XXH_PRIME32_3;
    h = h ^ (h >> 16u);
    return h;
}

// Exact XXHash32 over 16 little-endian bytes (4 x u32 words, seed = 0).
fn xxhash32_u4(k0: u32, k1: u32, k2: u32, k3: u32) -> u32 {
    let v1 = xxh_round32(XXH_PRIME32_1 + XXH_PRIME32_2, k0);
    let v2 = xxh_round32(XXH_PRIME32_2, k1);
    let v3 = xxh_round32(0u, k2);
    let v4 = xxh_round32(0u - XXH_PRIME32_1, k3);
    let h = xxh_rotl32(v1, 1u)
        + xxh_rotl32(v2, 7u)
        + xxh_rotl32(v3, 12u)
        + xxh_rotl32(v4, 18u)
        + 16u;
    return xxh_avalanche32(h);
}

// Canonical quantized world-coordinate instance seed (pre-floating-origin-rebase).
fn derive_instance_seed(
    realm_hash: u32,
    tile_q_x: i32,
    tile_q_z: i32,
    layer_id: u32,
    archetype_q_hash: u32,
    cell_u32: u32,
) -> u32 {
    let base = xxhash32_u4(bitcast<u32>(tile_q_x), bitcast<u32>(tile_q_z), cell_u32, layer_id);
    let mixed = xxhash32_u4(realm_hash, archetype_q_hash, base, layer_id ^ 0xA5A55A5Au);
    return pcg32_hash(mixed);
}

// Uniform conversion of top 24 bits to [0.0, 1.0).
fn hash_u32_to_unit_f32(h: u32) -> f32 {
    return f32(h >> 8u) * INV_2_24;
}

// Uniform conversion of top 24 bits to [-1.0, 1.0).
fn hash_u32_to_signed_f32(h: u32) -> f32 {
    return hash_u32_to_unit_f32(h) * 2.0 - 1.0;
}

fn hash_2d_u32(p: vec2<i32>, seed: u32) -> u32 {
    return pcg32_hash(xxhash32_u4(bitcast<u32>(p.x), bitcast<u32>(p.y), seed, 0x51F7A2E3u));
}

fn hash_3d_u32(p: vec3<i32>, seed: u32) -> u32 {
    return pcg32_hash(xxhash32_u4(bitcast<u32>(p.x), bitcast<u32>(p.y), bitcast<u32>(p.z), seed));
}

fn hash_4d_u32(p: vec4<i32>, seed: u32) -> u32 {
    let s = pcg32_hash(seed ^ 0x9E3779B1u);
    return pcg32_hash(xxhash32_u4(
        bitcast<u32>(p.x) ^ s,
        bitcast<u32>(p.y),
        bitcast<u32>(p.z),
        bitcast<u32>(p.w),
    ));
}

fn quintic_fade(t: f32) -> f32 {
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
}

fn quintic_fade3(t: vec3<f32>) -> vec3<f32> {
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
}

// 32-direction 4D simplex gradient vector (all entries in {-1, 0, +1}, zero trig).
fn grad4_from_hash(h: u32) -> vec4<f32> {
    let idx = h & 31u;
    let zero_axis = (idx >> 3u) & 3u;
    let s0 = select(-1.0, 1.0, (idx & 1u) != 0u);
    let s1 = select(-1.0, 1.0, (idx & 2u) != 0u);
    let s2 = select(-1.0, 1.0, (idx & 4u) != 0u);
    if (zero_axis == 0u) {
        return vec4<f32>(0.0, s0, s1, s2);
    } else if (zero_axis == 1u) {
        return vec4<f32>(s0, 0.0, s1, s2);
    } else if (zero_axis == 2u) {
        return vec4<f32>(s0, s1, 0.0, s2);
    }
    return vec4<f32>(s0, s1, s2, 0.0);
}

// 12-edge 3D gradient vector (zero trig, branchless).
fn grad3_from_hash(h: u32) -> vec3<f32> {
    let m = h & 15u;
    let u = select(0.0, 1.0, m < 8u);
    let x = select(0.0, select(-1.0, 1.0, (m & 1u) == 0u), u > 0.5 || m >= 12u);
    let s_y = select(-1.0, 1.0, (m & 2u) == 0u);
    let s_z = select(-1.0, 1.0, (m & 4u) == 0u);
    if (m < 4u) {
        return vec3<f32>(select(-1.0, 1.0, (m & 1u) == 0u), s_y, 0.0);
    } else if (m < 8u) {
        return vec3<f32>(select(-1.0, 1.0, (m & 1u) == 0u), 0.0, s_y);
    } else if (m < 12u) {
        return vec3<f32>(0.0, select(-1.0, 1.0, (m & 1u) == 0u), s_y);
    }
    return normalize(vec3<f32>(x, s_y, s_z));
}

fn simplex4_contrib(dx: vec4<f32>, cell: vec4<i32>, seed: u32) -> f32 {
    let t = 0.6 - dot(dx, dx);
    if (t <= 0.0) {
        return 0.0;
    }
    let t2 = t * t;
    let g = grad4_from_hash(hash_4d_u32(cell, seed));
    return (t2 * t2) * dot(g, dx);
}

// 4D Simplex / OpenSimplex2-style continuous noise in approximately [-1.0, 1.0].
fn simplex_noise_4d(v: vec4<f32>, seed: u32) -> f32 {
    let F4 = 0.30901699437494745; // (sqrt(5) - 1) / 4
    let G4 = 0.1381966011250105;  // (5 - sqrt(5)) / 20

    let s = (v.x + v.y + v.z + v.w) * F4;
    let i_f = floor(v + vec4<f32>(s));
    let i = vec4<i32>(i_f);
    let t = (i_f.x + i_f.y + i_f.z + i_f.w) * G4;
    let x0 = v - (i_f - vec4<f32>(t));

    // Rank order of x0 components to select the 5-vertex simplex.
    var r = vec4<i32>(0);
    let c_xy = x0.x > x0.y;
    r.x += select(0, 1, c_xy);
    r.y += select(1, 0, c_xy);
    let c_xz = x0.x > x0.z;
    r.x += select(0, 1, c_xz);
    r.z += select(1, 0, c_xz);
    let c_xw = x0.x > x0.w;
    r.x += select(0, 1, c_xw);
    r.w += select(1, 0, c_xw);
    let c_yz = x0.y > x0.z;
    r.y += select(0, 1, c_yz);
    r.z += select(1, 0, c_yz);
    let c_yw = x0.y > x0.w;
    r.y += select(0, 1, c_yw);
    r.w += select(1, 0, c_yw);
    let c_zw = x0.z > x0.w;
    r.z += select(0, 1, c_zw);
    r.w += select(1, 0, c_zw);

    let i1 = vec4<i32>(
        select(0, 1, r.x >= 3),
        select(0, 1, r.y >= 3),
        select(0, 1, r.z >= 3),
        select(0, 1, r.w >= 3),
    );
    let i2 = vec4<i32>(
        select(0, 1, r.x >= 2),
        select(0, 1, r.y >= 2),
        select(0, 1, r.z >= 2),
        select(0, 1, r.w >= 2),
    );
    let i3 = vec4<i32>(
        select(0, 1, r.x >= 1),
        select(0, 1, r.y >= 1),
        select(0, 1, r.z >= 1),
        select(0, 1, r.w >= 1),
    );

    let x1 = x0 - vec4<f32>(i1) + vec4<f32>(G4);
    let x2 = x0 - vec4<f32>(i2) + vec4<f32>(2.0 * G4);
    let x3 = x0 - vec4<f32>(i3) + vec4<f32>(3.0 * G4);
    let x4 = x0 - vec4<f32>(1.0) + vec4<f32>(4.0 * G4);

    let n0 = simplex4_contrib(x0, i, seed);
    let n1 = simplex4_contrib(x1, i + i1, seed);
    let n2 = simplex4_contrib(x2, i + i2, seed);
    let n3 = simplex4_contrib(x3, i + i3, seed);
    let n4 = simplex4_contrib(x4, i + vec4<i32>(1), seed);

    return clamp(27.0 * (n0 + n1 + n2 + n3 + n4), -1.0, 1.0);
}

// 3D Gradient noise with quintic C2 interpolation in [-1.0, 1.0].
fn gradient_noise_3d(p: vec3<f32>, seed: u32) -> f32 {
    let i_f = floor(p);
    let i = vec3<i32>(i_f);
    let f = p - i_f;
    let u = quintic_fade3(f);

    let n000 = dot(grad3_from_hash(hash_3d_u32(i + vec3<i32>(0, 0, 0), seed)), f - vec3<f32>(0.0, 0.0, 0.0));
    let n100 = dot(grad3_from_hash(hash_3d_u32(i + vec3<i32>(1, 0, 0), seed)), f - vec3<f32>(1.0, 0.0, 0.0));
    let n010 = dot(grad3_from_hash(hash_3d_u32(i + vec3<i32>(0, 1, 0), seed)), f - vec3<f32>(0.0, 1.0, 0.0));
    let n110 = dot(grad3_from_hash(hash_3d_u32(i + vec3<i32>(1, 1, 0), seed)), f - vec3<f32>(1.0, 1.0, 0.0));
    let n001 = dot(grad3_from_hash(hash_3d_u32(i + vec3<i32>(0, 0, 1), seed)), f - vec3<f32>(0.0, 0.0, 1.0));
    let n101 = dot(grad3_from_hash(hash_3d_u32(i + vec3<i32>(1, 0, 1), seed)), f - vec3<f32>(1.0, 0.0, 1.0));
    let n011 = dot(grad3_from_hash(hash_3d_u32(i + vec3<i32>(0, 1, 1), seed)), f - vec3<f32>(0.0, 1.0, 1.0));
    let n111 = dot(grad3_from_hash(hash_3d_u32(i + vec3<i32>(1, 1, 1), seed)), f - vec3<f32>(1.0, 1.0, 1.0));

    let nx00 = mix(n000, n100, u.x);
    let nx10 = mix(n010, n110, u.x);
    let nx01 = mix(n001, n101, u.x);
    let nx11 = mix(n011, n111, u.x);
    let nxy0 = mix(nx00, nx10, u.y);
    let nxy1 = mix(nx01, nx11, u.y);
    return mix(nxy0, nxy1, u.z);
}

// 3D Worley cellular noise returning (F1, F2, edge = F2 - F1).
fn worley_noise_3d(p: vec3<f32>, jitter: f32, seed: u32) -> vec3<f32> {
    let base = vec3<i32>(floor(p));
    let f = p - floor(p);
    let j = clamp(jitter, 0.0, 1.0);
    var f1 = 1e9;
    var f2 = 1e9;
    for (var dz = -1; dz <= 1; dz = dz + 1) {
        for (var dy = -1; dy <= 1; dy = dy + 1) {
            for (var dx = -1; dx <= 1; dx = dx + 1) {
                let offset = vec3<i32>(dx, dy, dz);
                let h0 = hash_3d_u32(base + offset, seed);
                let h1 = pcg32_hash(h0 ^ 0xA24BAED4u);
                let h2 = pcg32_hash(h1 ^ 0x9FB21C65u);
                let rnd = vec3<f32>(
                    hash_u32_to_unit_f32(h0),
                    hash_u32_to_unit_f32(h1),
                    hash_u32_to_unit_f32(h2),
                );
                let feature = vec3<f32>(offset) + mix(vec3<f32>(0.5), rnd, j);
                let d_vec = feature - f;
                let d2 = dot(d_vec, d_vec);
                if (d2 < f1) {
                    f2 = f1;
                    f1 = d2;
                } else if (d2 < f2) {
                    f2 = d2;
                }
            }
        }
    }
    let d1 = sqrt(f1);
    let d2 = sqrt(f2);
    return vec3<f32>(d1, d2, d2 - d1);
}

// Standard 3D fractional Brownian motion (fBm).
fn fbm_standard_3d(p: vec3<f32>, octaves: u32, lacunarity: f32, gain: f32, seed: u32) -> f32 {
    let oct = min(octaves, 8u);
    var freq = 1.0;
    var amp = 0.5;
    var sum = 0.0;
    var norm = 0.0;
    for (var i = 0u; i < oct; i = i + 1u) {
        sum += amp * gradient_noise_3d(p * freq, seed ^ pcg32_hash(i + 1u));
        norm += amp;
        freq *= lacunarity;
        amp *= gain;
    }
    return select(0.0, sum / norm, norm > 0.0);
}

// Ridged multifractal 3D fBm in [0.0, 1.0].
fn fbm_ridged_3d(p: vec3<f32>, octaves: u32, lacunarity: f32, gain: f32, seed: u32) -> f32 {
    let oct = min(octaves, 8u);
    var freq = 1.0;
    var amp = 0.5;
    var weight = 1.0;
    var sum = 0.0;
    var norm = 0.0;
    for (var i = 0u; i < oct; i = i + 1u) {
        var signal = 1.0 - abs(gradient_noise_3d(p * freq, seed ^ pcg32_hash(i + 17u)));
        signal = signal * signal * weight;
        weight = clamp(signal * 2.0, 0.0, 1.0);
        sum += signal * amp;
        norm += amp;
        freq *= lacunarity;
        amp *= gain;
    }
    return select(0.0, clamp(sum / norm, 0.0, 1.0), norm > 0.0);
}

// Billow 3D fBm in [-1.0, 1.0] (cumulus/cotton-cloud lobes).
fn fbm_billow_3d(p: vec3<f32>, octaves: u32, lacunarity: f32, gain: f32, seed: u32) -> f32 {
    let oct = min(octaves, 8u);
    var freq = 1.0;
    var amp = 0.5;
    var sum = 0.0;
    var norm = 0.0;
    for (var i = 0u; i < oct; i = i + 1u) {
        let billow = abs(gradient_noise_3d(p * freq, seed ^ pcg32_hash(i + 41u))) * 2.0 - 1.0;
        sum += amp * billow;
        norm += amp;
        freq *= lacunarity;
        amp *= gain;
    }
    return select(0.0, sum / norm, norm > 0.0);
}

// Two-stage 3D domain warping (integer-seeded decorrelated offsets).
fn domain_warp_3d(p: vec3<f32>, strength: f32, octaves: u32, seed: u32) -> vec3<f32> {
    let q = vec3<f32>(
        fbm_standard_3d(p, octaves, 2.03, 0.5, seed ^ 0x11111111u),
        fbm_standard_3d(p + vec3<f32>(5.2, 1.3, 2.8), octaves, 2.03, 0.5, seed ^ 0x22222222u),
        fbm_standard_3d(p + vec3<f32>(1.7, 9.2, 4.1), octaves, 2.03, 0.5, seed ^ 0x33333333u),
    );
    let r = vec3<f32>(
        fbm_standard_3d(p + q * 2.0 + vec3<f32>(1.7, 9.2, 0.4), octaves, 2.03, 0.5, seed ^ 0x44444444u),
        fbm_standard_3d(p + q * 2.0 + vec3<f32>(8.3, 2.8, 5.1), octaves, 2.03, 0.5, seed ^ 0x55555555u),
        fbm_standard_3d(p + q * 2.0 + vec3<f32>(3.4, 6.7, 2.9), octaves, 2.03, 0.5, seed ^ 0x66666666u),
    );
    return p + r * strength;
}

// Divergence-free 3D Curl noise via central finite differences of 3 scalar potentials.
fn curl_noise_3d(p: vec3<f32>, eps: f32, seed: u32) -> vec3<f32> {
    let e = max(eps, 1.0e-4);
    let inv_2e = 0.5 / e;
    let ex = vec3<f32>(e, 0.0, 0.0);
    let ey = vec3<f32>(0.0, e, 0.0);
    let ez = vec3<f32>(0.0, 0.0, e);

    let s1 = seed ^ 0xA3C59AC3u;
    let s2 = seed ^ 0x3C6EF372u;
    let s3 = seed ^ 0xBB67AE85u;

    let d_z_dy = (gradient_noise_3d(p + ey, s3) - gradient_noise_3d(p - ey, s3)) * inv_2e;
    let d_y_dz = (gradient_noise_3d(p + ez, s2) - gradient_noise_3d(p - ez, s2)) * inv_2e;
    let d_x_dz = (gradient_noise_3d(p + ez, s1) - gradient_noise_3d(p - ez, s1)) * inv_2e;
    let d_z_dx = (gradient_noise_3d(p + ex, s3) - gradient_noise_3d(p - ex, s3)) * inv_2e;
    let d_y_dx = (gradient_noise_3d(p + ex, s2) - gradient_noise_3d(p - ex, s2)) * inv_2e;
    let d_x_dy = (gradient_noise_3d(p + ey, s1) - gradient_noise_3d(p - ey, s1)) * inv_2e;

    return vec3<f32>(d_z_dy - d_y_dz, d_x_dz - d_z_dx, d_y_dx - d_x_dy);
}

// Divergence-free 4D spatio-temporal Curl noise using 4D Simplex potentials.
fn curl_noise_4d(p: vec4<f32>, eps: f32, seed: u32) -> vec3<f32> {
    let e = max(eps, 1.0e-4);
    let inv_2e = 0.5 / e;
    let ex = vec4<f32>(e, 0.0, 0.0, 0.0);
    let ey = vec4<f32>(0.0, e, 0.0, 0.0);
    let ez = vec4<f32>(0.0, 0.0, e, 0.0);

    let s1 = seed ^ 0x6A09E667u;
    let s2 = seed ^ 0x510E527Fu;
    let s3 = seed ^ 0x9B05688Cu;

    let d_z_dy = (simplex_noise_4d(p + ey, s3) - simplex_noise_4d(p - ey, s3)) * inv_2e;
    let d_y_dz = (simplex_noise_4d(p + ez, s2) - simplex_noise_4d(p - ez, s2)) * inv_2e;
    let d_x_dz = (simplex_noise_4d(p + ez, s1) - simplex_noise_4d(p - ez, s1)) * inv_2e;
    let d_z_dx = (simplex_noise_4d(p + ex, s3) - simplex_noise_4d(p - ex, s3)) * inv_2e;
    let d_y_dx = (simplex_noise_4d(p + ex, s2) - simplex_noise_4d(p - ex, s2)) * inv_2e;
    let d_x_dy = (simplex_noise_4d(p + ey, s1) - simplex_noise_4d(p - ey, s1)) * inv_2e;

    return vec3<f32>(d_z_dy - d_y_dz, d_x_dz - d_z_dx, d_y_dx - d_x_dy);
}

// Sparse-convolution anisotropic 2D Gabor noise (deterministic PCG32 impulses).
fn gabor_noise_2d(p: vec2<f32>, dir: vec2<f32>, freq: f32, bandwidth: f32, seed: u32) -> f32 {
    let omega = normalize(dir + vec2<f32>(1.0e-6, 0.0));
    let bw = max(bandwidth, 0.15);
    let cell = vec2<i32>(floor(p));
    let frac = p - floor(p);
    var sum = 0.0;
    for (var dy = -1; dy <= 1; dy = dy + 1) {
        for (var dx = -1; dx <= 1; dx = dx + 1) {
            let offset = vec2<i32>(dx, dy);
            let h0 = hash_2d_u32(cell + offset, seed);
            let h1 = pcg32_hash(h0 ^ 0xD1B54A35u);
            let h2 = pcg32_hash(h1 ^ 0x94D049BBu);
            let impulse = vec2<f32>(offset) + vec2<f32>(
                hash_u32_to_unit_f32(h0),
                hash_u32_to_unit_f32(h1),
            );
            let delta = frac - impulse;
            let gauss = exp(-3.14159265 * bw * bw * dot(delta, delta));
            let phase = TWO_PI_NOISE * (freq * dot(omega, delta) + hash_u32_to_unit_f32(h2));
            let sign_w = select(-1.0, 1.0, (h0 & 1u) != 0u);
            sum += sign_w * gauss * cos(phase);
        }
    }
    return clamp(sum * 0.5, -1.0, 1.0);
}

// Anisotropic stretched 3D gradient noise aligned along `axis`.
fn anisotropic_noise_3d(p: vec3<f32>, axis: vec3<f32>, stretch: f32, seed: u32) -> f32 {
    let a = normalize(axis + vec3<f32>(0.0, 1.0e-6, 0.0));
    let s = max(stretch, 1.0);
    let axial = dot(p, a) * a;
    let radial = p - axial;
    let warped = radial + axial / s;
    return gradient_noise_3d(warped, seed);
}

// Spatio-Temporal Blue Noise (STBN) slice selection.
fn stbn_slice_index(frame_index: u32, slice_count: u32) -> u32 {
    let sc = max(slice_count, 1u);
    return frame_index % sc;
}

// Returns wrapped (x, y, slice) texel coordinates into a tile_size x tile_size x slice_count STBN array.
fn stbn_sample_coord(
    pixel_xy: vec2<u32>,
    frame_index: u32,
    tile_size: u32,
    slice_count: u32,
) -> vec3<u32> {
    let ts = max(tile_size, 1u);
    let slice = stbn_slice_index(frame_index, slice_count);
    // Golden-ratio prime spatial decorrelation shift per slice (integer mod only).
    let sx = (pixel_xy.x + slice * 29u) % ts;
    let sy = (pixel_xy.y + slice * 47u) % ts;
    return vec3<u32>(sx, sy, slice);
}

// Procedural zero-texture STBN fallback using fixed-point R2 + golden-ratio temporal offset in [0, 1).
// Uses pure integer wrapping arithmetic (zero float trig or catastrophic precision loss).
fn stbn_r2_temporal_offset(pixel_xy: vec2<u32>, frame_index: u32) -> f32 {
    let r2_x: u32 = 3242174889u; // floor(2^32 * 0.7548776662466927)
    let r2_y: u32 = 2447445414u; // floor(2^32 * 0.5698402909980532)
    let phi1: u32 = 2654435769u; // floor(2^32 * 0.6180339887498949)
    let acc = pixel_xy.x * r2_x + pixel_xy.y * r2_y + frame_index * phi1;
    return hash_u32_to_unit_f32(acc);
}

// Fetch a precomputed 64x64xK STBN scalar sample from a 2D texture array.
fn stbn_sample_texture_2d_array(
    stbn_tex: texture_2d_array<f32>,
    pixel_xy: vec2<u32>,
    frame_index: u32,
    tile_size: u32,
    slice_count: u32,
) -> f32 {
    let c = stbn_sample_coord(pixel_xy, frame_index, tile_size, slice_count);
    return textureLoad(stbn_tex, vec2<i32>(i32(c.x), i32(c.y)), i32(c.z), 0).r;
}
