// Copyright (c) 2026 Timothy Charles Holborn. Licensed under CC BY-NC-ND 4.0
// Mikkelsen surface-gradient normals, stochastic hex-tiling, DBuffer decals,
// and 3-stage gravity wetness helpers for terrain.wgsl (zero non-ASCII).

struct HexTileSample {
    uv0: vec2<f32>,
    uv1: vec2<f32>,
    uv2: vec2<f32>,
    rot0: vec2<f32>,
    rot1: vec2<f32>,
    rot2: vec2<f32>,
    weights: vec3<f32>,
};

struct GravityWetnessResult {
    albedo_scale: f32,
    roughness_override: f32,
    roughness_blend: f32,
    normal_flatten: f32,
    puddle_factor: f32,
    capillary_factor: f32,
    film_factor: f32,
    stage: u32,
};

struct DBufferDecalResult {
    albedo: vec3<f32>,
    roughness: f32,
    surf_grad: vec3<f32>,
};

fn tsg_pcg_u32(v: u32) -> u32 {
    let state = v * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn tsg_hash2_u32(cell: vec2<i32>, seed: u32) -> vec2<u32> {
    let hx = tsg_pcg_u32(bitcast<u32>(cell.x) ^ tsg_pcg_u32(bitcast<u32>(cell.y) ^ seed));
    let hy = tsg_pcg_u32(hx ^ (bitcast<u32>(cell.y) * 2246822519u + seed));
    return vec2<u32>(hx, hy);
}

fn tsg_hash2_f32(cell: vec2<i32>, seed: u32) -> vec2<f32> {
    let h = tsg_hash2_u32(cell, seed);
    let inv = 1.0 / 16777216.0;
    return vec2<f32>(f32(h.x >> 8u) * inv, f32(h.y >> 8u) * inv);
}

fn tsg_value_noise2d(p: vec2<f32>, seed: u32) -> f32 {
    let i = vec2<i32>(floor(p));
    let f = fract(p);
    let u = f * f * (vec2<f32>(3.0) - 2.0 * f);
    let a = tsg_hash2_f32(i, seed).x;
    let b = tsg_hash2_f32(i + vec2<i32>(1, 0), seed).x;
    let c = tsg_hash2_f32(i + vec2<i32>(0, 1), seed).x;
    let d = tsg_hash2_f32(i + vec2<i32>(1, 1), seed).x;
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn tsg_puddle_noise(world_xz: vec2<f32>, seed: u32) -> f32 {
    let n0 = tsg_value_noise2d(world_xz * 0.14, seed);
    let n1 = tsg_value_noise2d(world_xz * 0.41 + vec2<f32>(17.3, -9.1), seed ^ 0xA511E9B3u);
    return n0 * 0.68 + n1 * 0.32;
}

fn tsg_rot2(v: vec2<f32>, cs: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(v.x * cs.x - v.y * cs.y, v.x * cs.y + v.y * cs.x);
}

fn tsg_unrot2(v: vec2<f32>, cs: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(v.x * cs.x + v.y * cs.y, -v.x * cs.y + v.y * cs.x);
}

fn tsg_safe_normalize(v: vec3<f32>) -> vec3<f32> {
    let len2 = dot(v, v);
    return select(vec3<f32>(0.0, 1.0, 0.0), v * inverseSqrt(max(len2, 1e-12)), len2 > 1e-12);
}

// Mikkelsen surface gradient from world-space normal relative to geometric normal.
fn surface_gradient_from_normal(geo_n: vec3<f32>, world_n: vec3<f32>) -> vec3<f32> {
    let gn = tsg_safe_normalize(geo_n);
    let wn = tsg_safe_normalize(world_n);
    let k = max(dot(gn, wn), 0.05);
    return gn - wn / k;
}

// Reconstructs unit normal from geometric normal and Mikkelsen surface gradient.
fn resolve_surface_gradient_normal(geo_n: vec3<f32>, surf_grad: vec3<f32>) -> vec3<f32> {
    let gn = tsg_safe_normalize(geo_n);
    let g_tan = surf_grad - gn * dot(surf_grad, gn);
    return tsg_safe_normalize(gn - g_tan);
}

// Linearly blends two surface gradients (valid because height derivatives are additive).
fn blend_surface_gradients(g0: vec3<f32>, w0: f32, g1: vec3<f32>, w1: f32) -> vec3<f32> {
    return g0 * w0 + g1 * w1;
}

// World-space surface gradient from a planar XZ tangent-space normal.
fn surface_gradient_planar_y(t_n: vec3<f32>, geo_n: vec3<f32>) -> vec3<f32> {
    let inv_z = 1.0 / max(abs(t_n.z), 0.05);
    let raw = vec3<f32>(-t_n.x * inv_z, 0.0, -t_n.y * inv_z);
    return raw - geo_n * dot(raw, geo_n);
}

// World-space surface gradient from a triplanar X-facing (ZY) tangent-space normal.
fn surface_gradient_triplanar_x(t_n: vec3<f32>, geo_n: vec3<f32>) -> vec3<f32> {
    let inv_z = 1.0 / max(abs(t_n.z), 0.05);
    let raw = vec3<f32>(0.0, -t_n.y * inv_z, -t_n.x * inv_z);
    return raw - geo_n * dot(raw, geo_n);
}

// World-space surface gradient from a triplanar Z-facing (XY) tangent-space normal.
fn surface_gradient_triplanar_z(t_n: vec3<f32>, geo_n: vec3<f32>) -> vec3<f32> {
    let inv_z = 1.0 / max(abs(t_n.z), 0.05);
    let raw = vec3<f32>(-t_n.x * inv_z, -t_n.y * inv_z, 0.0);
    return raw - geo_n * dot(raw, geo_n);
}

// Triangular lattice stochastic hex-tiling with integer PCG hashes and zero seams.
fn hex_tile_weights_and_uvs(uv: vec2<f32>, seed_offset: u32) -> HexTileSample {
    let skewed = vec2<f32>(uv.x - uv.y * 0.577350269, uv.y * 1.154700538);
    let base_cell = vec2<i32>(floor(skewed));
    let frac_s = skewed - floor(skewed);
    let z = 1.0 - frac_s.x - frac_s.y;

    var v0 = vec2<i32>(0, 0);
    var v1 = vec2<i32>(0, 0);
    var v2 = vec2<i32>(0, 0);
    var w = vec3<f32>(0.0);

    if (z > 0.0) {
        v0 = base_cell;
        v1 = base_cell + vec2<i32>(1, 0);
        v2 = base_cell + vec2<i32>(0, 1);
        w = vec3<f32>(z, frac_s.x, frac_s.y);
    } else {
        v0 = base_cell + vec2<i32>(1, 1);
        v1 = base_cell + vec2<i32>(1, 0);
        v2 = base_cell + vec2<i32>(0, 1);
        w = vec3<f32>(-z, 1.0 - frac_s.y, 1.0 - frac_s.x);
    }

    let wc = max(w, vec3<f32>(0.0));
    let w_pow = wc * wc * wc;
    let w_norm = w_pow / max(w_pow.x + w_pow.y + w_pow.z, 1e-6);

    let h0 = tsg_hash2_f32(v0, seed_offset);
    let h1 = tsg_hash2_f32(v1, seed_offset);
    let h2 = tsg_hash2_f32(v2, seed_offset);

    let a0 = (tsg_hash2_f32(v0, seed_offset ^ 0x9E3779B9u).x - 0.5) * 6.283185307;
    let a1 = (tsg_hash2_f32(v1, seed_offset ^ 0x9E3779B9u).x - 0.5) * 6.283185307;
    let a2 = (tsg_hash2_f32(v2, seed_offset ^ 0x9E3779B9u).x - 0.5) * 6.283185307;

    var out: HexTileSample;
    out.rot0 = vec2<f32>(cos(a0), sin(a0));
    out.rot1 = vec2<f32>(cos(a1), sin(a1));
    out.rot2 = vec2<f32>(cos(a2), sin(a2));
    out.uv0 = tsg_rot2(uv, out.rot0) + h0;
    out.uv1 = tsg_rot2(uv, out.rot1) + h1;
    out.uv2 = tsg_rot2(uv, out.rot2) + h2;
    out.weights = w_norm;
    return out;
}

// Seam-free normalized linear 3-tap blend: zero-weight taps contribute exactly 0
// and constant signals are preserved across triangle boundaries.
fn hex_variance_blend_vec3(c0: vec3<f32>, c1: vec3<f32>, c2: vec3<f32>, w: vec3<f32>) -> vec3<f32> {
    let wc = max(w, vec3<f32>(0.0));
    let wn = wc / max(wc.x + wc.y + wc.z, 1e-6);
    return clamp(c0 * wn.x + c1 * wn.y + c2 * wn.z, vec3<f32>(0.0), vec3<f32>(1.0));
}

fn hex_variance_blend_f32(c0: f32, c1: f32, c2: f32, w: vec3<f32>) -> f32 {
    let wc = max(w, vec3<f32>(0.0));
    let wn = wc / max(wc.x + wc.y + wc.z, 1e-6);
    return clamp(c0 * wn.x + c1 * wn.y + c2 * wn.z, 0.0, 1.0);
}

// 3-stage gravity wetness:
// 1) capillary darkening/porosity, 2) micro-roughness water film, 3) flat pooled puddles.
fn eval_gravity_wetness(
    world_pos: vec3<f32>,
    geo_n: vec3<f32>,
    water_level_y: f32,
    wetness_amount: f32,
    puddle_mask: f32,
) -> GravityWetnessResult {
    let wet = clamp(wetness_amount, 0.0, 1.0);
    let h_above = world_pos.y - water_level_y;
    let gn_y = clamp(geo_n.y, 0.0, 1.0);
    let flatness = smoothstep(0.84, 0.985, gn_y);
    let vertical_face = clamp(1.0 - abs(geo_n.y) * 0.65, 0.25, 1.0);
    let shore_band = 1.0 - smoothstep(-0.05, 0.95, h_above);
    let rain_wet = clamp((wet - 1.0) * 2.0, 0.0, 1.0);

    let capillary = clamp(max(shore_band, rain_wet * 0.55 * vertical_face) * min(wet, 1.0), 0.0, 1.0);
    let film = clamp(
        smoothstep(0.28, 0.85, max(shore_band, rain_wet * (0.45 + 0.55 * flatness))) * min(wet, 1.0),
        0.0,
        1.0,
    );
    let shore_pool = (1.0 - smoothstep(-0.02, 0.14, h_above)) * flatness * min(wet, 1.0);
    let mask_pool = clamp(puddle_mask, 0.0, 1.0) * flatness * rain_wet;
    let puddle = smoothstep(0.18, 0.62, max(mask_pool, shore_pool));

    var albedo_scale = mix(1.0, 0.52, capillary);
    albedo_scale = mix(albedo_scale, 0.42, film * 0.65);
    albedo_scale = mix(albedo_scale, 0.36, puddle);

    var roughness_override = mix(0.85, 0.45, capillary);
    roughness_override = mix(roughness_override, 0.12, film);
    roughness_override = mix(roughness_override, 0.045, puddle);

    let roughness_blend = clamp(max(max(capillary * 0.35, film * 0.82), puddle), 0.0, 1.0);
    let normal_flatten = clamp(max(film * 0.48, puddle), 0.0, 1.0);

    var stage = 0u;
    if (puddle > 0.25) {
        stage = 3u;
    } else if (film > 0.25) {
        stage = 2u;
    } else if (capillary > 0.05) {
        stage = 1u;
    }

    var out: GravityWetnessResult;
    out.albedo_scale = albedo_scale;
    out.roughness_override = roughness_override;
    out.roughness_blend = roughness_blend;
    out.normal_flatten = normal_flatten;
    out.puddle_factor = puddle;
    out.capillary_factor = capillary;
    out.film_factor = film;
    out.stage = stage;
    return out;
}

// Gentle wind-driven puddle capillary ripple gradient ready for surface-gradient blending.
fn eval_puddle_ripple_grad(world_xz: vec2<f32>, time_s: f32, puddle_factor: f32) -> vec3<f32> {
    if (puddle_factor <= 0.001) {
        return vec3<f32>(0.0);
    }
    let p0 = world_xz * 3.7 + vec2<f32>(time_s * 0.85, time_s * 0.42);
    let p1 = world_xz * 6.3 + vec2<f32>(-time_s * 0.53, time_s * 0.91);
    let gx = (tsg_value_noise2d(p0 + vec2<f32>(0.08, 0.0), 0x41C64E6Du) - tsg_value_noise2d(p0 - vec2<f32>(0.08, 0.0), 0x41C64E6Du))
        + 0.5 * (tsg_value_noise2d(p1 + vec2<f32>(0.08, 0.0), 0x9B6E3A17u) - tsg_value_noise2d(p1 - vec2<f32>(0.08, 0.0), 0x9B6E3A17u));
    let gz = (tsg_value_noise2d(p0 + vec2<f32>(0.0, 0.08), 0x41C64E6Du) - tsg_value_noise2d(p0 - vec2<f32>(0.0, 0.08), 0x41C64E6Du))
        + 0.5 * (tsg_value_noise2d(p1 + vec2<f32>(0.0, 0.08), 0x9B6E3A17u) - tsg_value_noise2d(p1 - vec2<f32>(0.0, 0.08), 0x9B6E3A17u));
    return vec3<f32>(gx, 0.0, gz) * (0.045 * puddle_factor);
}

// DBuffer decal blend in Mikkelsen surface-gradient space.
fn eval_dbuffer_decal_sg(
    albedo: vec3<f32>,
    roughness: f32,
    sg: vec3<f32>,
    decal_albedo: vec3<f32>,
    decal_roughness: f32,
    decal_sg: vec3<f32>,
    opacity: f32,
    mask: f32,
) -> DBufferDecalResult {
    let w = clamp(opacity * mask, 0.0, 1.0);
    var out: DBufferDecalResult;
    out.albedo = mix(albedo, decal_albedo, w);
    out.roughness = mix(roughness, decal_roughness, w);
    out.surf_grad = blend_surface_gradients(sg, 1.0 - w, decal_sg, w);
    return out;
}
