// Copyright (c) 2026 Timothy Charles Holborn. Licensed under CC BY-NC-ND 4.0

struct VertexAabbUniform {
    aabb_min_pad: vec4<f32>,
    aabb_extent_pad: vec4<f32>,
};

const NPR_INK_CREASE_MASK: u32 = 0x3u;
const NPR_OUTLINE_SUPPRESS_SHIFT: u32 = 2u;
const NPR_OUTLINE_SUPPRESS_MASK: u32 = 0xCu;
const FLAG_TANGENT_SIGN_NEG: u32 = 0x10u;

// Single-FMA local-AABB dequantization for normalized unorm16x3 vertex positions.
fn dequant_pos_unorm16(q: vec3<f32>, aabb: VertexAabbUniform) -> vec3<f32> {
    return fma(q, aabb.aabb_extent_pad.xyz, aabb.aabb_min_pad.xyz);
}

fn dequant_pos_unorm16_u32(q_raw: vec3<u32>, aabb: VertexAabbUniform) -> vec3<f32> {
    return fma(vec3<f32>(q_raw) * (1.0 / 65535.0), aabb.aabb_extent_pad.xyz, aabb.aabb_min_pad.xyz);
}

// Branchless octahedral decode matching CPU encoder sign_not_zero(v >= 0.0 -> +1.0).
fn decode_octahedral_snorm(e: vec2<f32>) -> vec3<f32> {
    if (!(e.x == e.x && e.y == e.y)) {
        return vec3<f32>(0.0, 0.0, 1.0);
    }
    var n = vec3<f32>(e.x, e.y, 1.0 - abs(e.x) - abs(e.y));
    let t = max(-n.z, 0.0);
    n.x = n.x + select(t, -t, n.x >= 0.0);
    n.y = n.y + select(t, -t, n.y >= 0.0);
    let len_sq = dot(n, n);
    if (!(len_sq > 1.0e-12)) {
        return vec3<f32>(0.0, 0.0, 1.0);
    }
    return n * inverseSqrt(len_sq);
}

fn unpack_snorm16_pair(packed: u32) -> vec2<f32> {
    return unpack2x16snorm(packed);
}

fn unpack_unorm16_pair(packed: u32) -> vec2<f32> {
    return unpack2x16unorm(packed);
}

fn unpack_snorm8_pair(packed: u32) -> vec2<f32> {
    return unpack4x8snorm(packed).xy;
}

fn unpack_tangent_sign(flags_and_npr: u32) -> f32 {
    return select(1.0, -1.0, (flags_and_npr & FLAG_TANGENT_SIGN_NEG) != 0u);
}

fn extract_ink_crease_norm(flags_and_npr: u32) -> f32 {
    return f32(flags_and_npr & NPR_INK_CREASE_MASK) * (1.0 / 3.0);
}

fn extract_outline_suppress_norm(flags_and_npr: u32) -> f32 {
    return f32((flags_and_npr & NPR_OUTLINE_SUPPRESS_MASK) >> NPR_OUTLINE_SUPPRESS_SHIFT) * (1.0 / 3.0);
}

// Integer 4x4 blue-noise threshold in [0.0, 1.0); zero trig, matches CPU lod_stack.rs.
fn blue_noise_threshold_4x4_wgsl(px: u32, py: u32, frame_index: u32) -> f32 {
    let idx = ((py & 3u) << 2u) | (px & 3u);
    var ranks = array<u32, 16>(
         0u,  8u,  2u, 10u,
        12u,  4u, 14u,  6u,
         3u, 11u,  1u,  9u,
        15u,  7u, 13u,  5u
    );
    let base = (f32(ranks[idx]) + 0.5) * (1.0 / 16.0);
    let weyl = f32((frame_index * 2654435769u) >> 8u) * (1.0 / 16777216.0);
    return fract(base + weyl);
}

fn bayer_or_blue_noise_crossfade_discard_temporal(
    frag_xy: vec2<f32>,
    fade_alpha: f32,
    frame_index: u32,
) -> bool {
    if (fade_alpha >= 1.0) {
        return false;
    }
    if (fade_alpha <= 0.0) {
        return true;
    }
    let threshold = blue_noise_threshold_4x4_wgsl(u32(frag_xy.x), u32(frag_xy.y), frame_index);
    return !(fade_alpha > threshold);
}

// Returns true when the fragment should be discarded for dithered LOD cross-fade.
fn bayer_or_blue_noise_crossfade_discard(frag_xy: vec2<f32>, fade_alpha: f32) -> bool {
    return bayer_or_blue_noise_crossfade_discard_temporal(frag_xy, fade_alpha, 0u);
}
