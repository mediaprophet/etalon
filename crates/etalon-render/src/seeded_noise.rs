// Copyright (c) 2026 Timothy Charles Holborn. Licensed under CC BY-NC-ND 4.0
//! Integer seeded-generation primitives, STBN tile generation, and cross-backend parity.
//!
//! All hash functions are pure integer modular arithmetic matching `procedural_noise.wgsl`
//! bit-for-bit across CPU, WebGPU, WebGL2, Vulkan, Metal, DX12, and CUDA.

pub const PROCEDURAL_NOISE_WGSL: &str = include_str!("shaders/procedural_noise.wgsl");

const XXH_PRIME32_1: u32 = 0x9E37_79B1;
const XXH_PRIME32_2: u32 = 0x85EB_CA77;
const XXH_PRIME32_3: u32 = 0xC2B2_AE3D;
const XXH_PRIME32_4: u32 = 0x27D4_EB2F;
const XXH_PRIME32_5: u32 = 0x1656_67B1;

const INV_2_24: f32 = 1.0 / 16_777_216.0;
const R2_FIXED_X: u32 = 3_242_174_889;
const R2_FIXED_Y: u32 = 2_447_445_414;
const PHI1_FIXED: u32 = 2_654_435_769;

/// Stateless PCG-RXS-M-XS 32-bit hash matching WGSL `pcg32_hash`.
#[inline]
pub const fn pcg32(input: u32) -> u32 {
    let state = input.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    let word = ((state >> ((state >> 28).wrapping_add(4))) ^ state).wrapping_mul(277_803_737);
    (word >> 22) ^ word
}

/// Canonical 64-bit SplitMix64 mixing function (Sebastiano Vigna).
#[inline]
pub const fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline]
const fn xxh_round32(acc: u32, lane: u32) -> u32 {
    acc.wrapping_add(lane.wrapping_mul(XXH_PRIME32_2))
        .rotate_left(13)
        .wrapping_mul(XXH_PRIME32_1)
}

#[inline]
const fn xxh_avalanche32(mut h: u32) -> u32 {
    h ^= h >> 15;
    h = h.wrapping_mul(XXH_PRIME32_2);
    h ^= h >> 13;
    h = h.wrapping_mul(XXH_PRIME32_3);
    h ^= h >> 16;
    h
}

/// Exact XXHash32 over 4 little-endian `u32` words (16 bytes, seed = 0).
/// Bit-identical to WGSL `xxhash32_u4`.
#[inline]
pub const fn xxhash32_u4(k0: u32, k1: u32, k2: u32, k3: u32) -> u32 {
    let v1 = xxh_round32(XXH_PRIME32_1.wrapping_add(XXH_PRIME32_2), k0);
    let v2 = xxh_round32(XXH_PRIME32_2, k1);
    let v3 = xxh_round32(0, k2);
    let v4 = xxh_round32(0u32.wrapping_sub(XXH_PRIME32_1), k3);
    let h = v1
        .rotate_left(1)
        .wrapping_add(v2.rotate_left(7))
        .wrapping_add(v3.rotate_left(12))
        .wrapping_add(v4.rotate_left(18))
        .wrapping_add(16);
    xxh_avalanche32(h)
}

/// Reference XXHash32 over an arbitrary byte slice for KAT verification.
pub fn xxhash32_bytes(data: &[u8], seed: u32) -> u32 {
    let mut i = 0usize;
    let mut h = if data.len() >= 16 {
        let mut v1 = seed.wrapping_add(XXH_PRIME32_1).wrapping_add(XXH_PRIME32_2);
        let mut v2 = seed.wrapping_add(XXH_PRIME32_2);
        let mut v3 = seed;
        let mut v4 = seed.wrapping_sub(XXH_PRIME32_1);
        while i + 16 <= data.len() {
            let l0 = u32::from_le_bytes([data[i], data[i + 1], data[i + 2], data[i + 3]]);
            let l1 = u32::from_le_bytes([data[i + 4], data[i + 5], data[i + 6], data[i + 7]]);
            let l2 = u32::from_le_bytes([data[i + 8], data[i + 9], data[i + 10], data[i + 11]]);
            let l3 = u32::from_le_bytes([data[i + 12], data[i + 13], data[i + 14], data[i + 15]]);
            v1 = xxh_round32(v1, l0);
            v2 = xxh_round32(v2, l1);
            v3 = xxh_round32(v3, l2);
            v4 = xxh_round32(v4, l3);
            i += 16;
        }
        v1.rotate_left(1)
            .wrapping_add(v2.rotate_left(7))
            .wrapping_add(v3.rotate_left(12))
            .wrapping_add(v4.rotate_left(18))
    } else {
        seed.wrapping_add(XXH_PRIME32_5)
    };
    h = h.wrapping_add(data.len() as u32);
    while i + 4 <= data.len() {
        let k = u32::from_le_bytes([data[i], data[i + 1], data[i + 2], data[i + 3]]);
        h = h
            .wrapping_add(k.wrapping_mul(XXH_PRIME32_3))
            .rotate_left(17)
            .wrapping_mul(XXH_PRIME32_4);
        i += 4;
    }
    while i < data.len() {
        h = h
            .wrapping_add(u32::from(data[i]).wrapping_mul(XXH_PRIME32_5))
            .rotate_left(11)
            .wrapping_mul(XXH_PRIME32_1);
        i += 1;
    }
    xxh_avalanche32(h)
}

/// Canonical quantized world-coordinate 32-bit instance seed (bit-identical to WGSL).
#[inline]
pub const fn derive_instance_seed(
    realm_hash: u32,
    tile_q_x: i32,
    tile_q_z: i32,
    layer_id: u32,
    archetype_q_hash: u32,
    cell_u32: u32,
) -> u32 {
    let base = xxhash32_u4(tile_q_x as u32, tile_q_z as u32, cell_u32, layer_id);
    let mixed = xxhash32_u4(realm_hash, archetype_q_hash, base, layer_id ^ 0xA5A5_5A5A);
    pcg32(mixed)
}

/// Canonical quantized 64-bit instance seed using SplitMix64 for CPU active-ring physics.
#[inline]
pub const fn derive_instance_seed_64(
    realm_hash: u64,
    tile_q_x: i32,
    tile_q_z: i32,
    layer_id: u32,
    archetype_q_hash: u32,
    cell_u32: u32,
) -> u64 {
    let lo = derive_instance_seed(
        realm_hash as u32,
        tile_q_x,
        tile_q_z,
        layer_id,
        archetype_q_hash,
        cell_u32,
    );
    let hi = splitmix64(
        realm_hash
            ^ ((tile_q_x as u32 as u64) << 32)
            ^ (tile_q_z as u32 as u64)
            ^ (layer_id as u64).rotate_left(17),
    );
    splitmix64(hi ^ (lo as u64) ^ (archetype_q_hash as u64).rotate_left(33))
}

/// Uniform conversion of top 24 bits to `[0.0, 1.0)`, matching WGSL `hash_u32_to_unit_f32`.
#[inline]
pub fn hash_u32_to_unit_f32(h: u32) -> f32 {
    ((h >> 8) as f32) * INV_2_24
}

/// Uniform conversion of top 24 bits to `[-1.0, 1.0)`.
#[inline]
pub fn hash_u32_to_signed_f32(h: u32) -> f32 {
    hash_u32_to_unit_f32(h) * 2.0 - 1.0
}

#[inline]
pub const fn stbn_slice_index(frame_index: u32, slice_count: u32) -> u32 {
    let sc = if slice_count == 0 { 1 } else { slice_count };
    frame_index % sc
}

/// Wrapped `(x, y, slice)` coordinate matching WGSL `stbn_sample_coord`.
#[inline]
pub const fn stbn_sample_coord(
    pixel_xy: [u32; 2],
    frame_index: u32,
    tile_size: u32,
    slice_count: u32,
) -> [u32; 3] {
    let ts = if tile_size == 0 { 1 } else { tile_size };
    let slice = stbn_slice_index(frame_index, slice_count);
    let sx = pixel_xy[0].wrapping_add(slice.wrapping_mul(29)) % ts;
    let sy = pixel_xy[1].wrapping_add(slice.wrapping_mul(47)) % ts;
    [sx, sy, slice]
}

/// Fixed-point R2 + golden-ratio temporal offset in `[0.0, 1.0)`, matching WGSL.
#[inline]
pub fn stbn_r2_temporal_offset(pixel_xy: [u32; 2], frame_index: u32) -> f32 {
    let acc = pixel_xy[0]
        .wrapping_mul(R2_FIXED_X)
        .wrapping_add(pixel_xy[1].wrapping_mul(R2_FIXED_Y))
        .wrapping_add(frame_index.wrapping_mul(PHI1_FIXED));
    hash_u32_to_unit_f32(acc)
}

/// Generate a deterministic Spatio-Temporal Blue Noise (STBN) tile stack (`tile_size * tile_size * slices`).
///
/// Each slice is produced by toroidal void-and-cluster greedy placement over a bounded Gaussian
/// kernel (radius 4) coupled to the previous temporal slice so adjacent frames stay anti-correlated.
/// Output values span `0..=255` uniformly.
pub fn generate_stbn_tile_u8(tile_size: usize, slices: usize, seed: u32) -> Vec<u8> {
    if tile_size == 0 || slices == 0 {
        return Vec::new();
    }
    let n = tile_size.saturating_mul(tile_size);
    let radius: isize = 4;
    let sigma2 = 2.0 * 1.5_f32 * 1.5_f32;
    let side = (radius * 2 + 1) as usize;
    let mut kernel = vec![0.0_f32; side * side];
    for dy in -radius..=radius {
        for dx in -radius..=radius {
            let d2 = (dx * dx + dy * dy) as f32;
            kernel[((dy + radius) as usize) * side + (dx + radius) as usize] =
                (-d2 / sigma2).exp();
        }
    }

    let mut out = vec![0u8; n * slices];
    let mut energy = vec![0.0_f32; n];
    let mut placed = vec![false; n];
    let mut prev_norm = vec![0.5_f32; n];

    for s in 0..slices {
        energy.fill(0.0);
        placed.fill(false);

        // Temporal coupling bias: discourage placing early ranks where previous slice was bright.
        if s > 0 {
            for (i, e) in energy.iter_mut().enumerate() {
                *e = (1.0 - prev_norm[i]) * 0.35;
            }
        }

        // Seed deterministic tiny tie-breaking jitter from PCG32 + XXHash32.
        let slice_seed = xxhash32_u4(seed, s as u32, tile_size as u32, 0x57B9_0001);
        for (i, e) in energy.iter_mut().enumerate() {
            let h = pcg32(slice_seed ^ (i as u32));
            *e += hash_u32_to_unit_f32(h) * 1.0e-3;
        }

        let slice_offset = s * n;
        let denom = (n.saturating_sub(1)).max(1) as f32;

        // Place pixel ranks in increasing order using minimum-energy void selection.
        for rank in 0..n {
            let mut best_idx = 0usize;
            let mut best_e = f32::INFINITY;
            for i in 0..n {
                if !placed[i] && energy[i] < best_e {
                    best_e = energy[i];
                    best_idx = i;
                }
            }
            placed[best_idx] = true;
            let val_f = (rank as f32) / denom;
            let val_u8 = (val_f * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
            out[slice_offset + best_idx] = val_u8;
            prev_norm[best_idx] = val_f;

            let bx = (best_idx % tile_size) as isize;
            let by = (best_idx / tile_size) as isize;
            let ts = tile_size as isize;
            for dy in -radius..=radius {
                let ny = (by + dy).rem_euclid(ts) as usize;
                let krow = ((dy + radius) as usize) * side;
                let erow = ny * tile_size;
                for dx in -radius..=radius {
                    let nx = (bx + dx).rem_euclid(ts) as usize;
                    energy[erow + nx] += kernel[krow + (dx + radius) as usize];
                }
            }
        }
    }
    out
}

/// Sample a generated STBN byte stack with wrapped `(x, y, slice)` coordinates.
#[inline]
pub fn stbn_sample_u8(
    tiles: &[u8],
    tile_size: usize,
    slices: usize,
    pixel_xy: [u32; 2],
    frame_index: u32,
) -> Option<u8> {
    if tile_size == 0 || slices == 0 {
        return None;
    }
    let expected = tile_size.checked_mul(tile_size)?.checked_mul(slices)?;
    if tiles.len() < expected {
        return None;
    }
    let c = stbn_sample_coord(pixel_xy, frame_index, tile_size as u32, slices as u32);
    let idx = (c[2] as usize) * tile_size * tile_size + (c[1] as usize) * tile_size + (c[0] as usize);
    Some(tiles[idx])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn xxhash32_matches_known_vectors() {
        assert_eq!(xxhash32_bytes(&[], 0), 0x02CC_5D05);
        assert_eq!(xxhash32_bytes(b"a", 0), 0x550D_7456);
        assert_eq!(xxhash32_bytes(b"abc", 0), 0x32D1_53FF);
        let input16: [u8; 16] = [
            1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0, 4, 0, 0, 0,
        ];
        assert_eq!(xxhash32_u4(1, 2, 3, 4), 0x540B_26BD);
        assert_eq!(xxhash32_u4(1, 2, 3, 4), xxhash32_bytes(&input16, 0));
    }

    #[test]
    fn pcg32_and_splitmix64_known_vectors_and_determinism() {
        assert_eq!(splitmix64(0), 0xE220_A839_7B1D_CDAF);
        assert_eq!(splitmix64(1), 0x910A_2DEC_8902_5CC1);
        assert_eq!(pcg32(0), 0x07BB_2FE2);
        assert_eq!(pcg32(1), 0xA8BE_EA3C);
        assert_ne!(pcg32(0), pcg32(1));

        let s0 = derive_instance_seed(0xC077_E200, -12, 44, 3, 0xBEEF_CAFE, 99);
        let s1 = derive_instance_seed(0xC077_E200, -12, 44, 3, 0xBEEF_CAFE, 99);
        let s2 = derive_instance_seed(0xC077_E200, -12, 45, 3, 0xBEEF_CAFE, 99);
        assert_eq!(s0, s1);
        assert_ne!(s0, s2);

        let u = hash_u32_to_unit_f32(s0);
        assert!((0.0..1.0).contains(&u));
        assert_eq!(hash_u32_to_unit_f32(0), 0.0);
        assert!(hash_u32_to_unit_f32(u32::MAX) < 1.0);
    }

    #[test]
    fn wgsl_procedural_noise_shares_exact_constants_and_validates_prism() {
        assert!(PROCEDURAL_NOISE_WGSL.contains("0x9E3779B1u"));
        assert!(PROCEDURAL_NOISE_WGSL.contains("0x85EBCA77u"));
        assert!(PROCEDURAL_NOISE_WGSL.contains("0xC2B2AE3Du"));
        assert!(PROCEDURAL_NOISE_WGSL.contains("747796405u"));
        assert!(PROCEDURAL_NOISE_WGSL.contains("2891336453u"));
        assert!(PROCEDURAL_NOISE_WGSL.contains("277803737u"));
        assert!(PROCEDURAL_NOISE_WGSL.contains("3242174889u"));
        assert!(PROCEDURAL_NOISE_WGSL.contains("2447445414u"));
        assert!(PROCEDURAL_NOISE_WGSL.contains("2654435769u"));
        assert!(!PROCEDURAL_NOISE_WGSL.contains("sin(dot("));
        assert!(!PROCEDURAL_NOISE_WGSL.contains("fract(sin("));

        let module = prism::front::wgsl::parse_str(PROCEDURAL_NOISE_WGSL)
            .expect("procedural_noise.wgsl must parse in prism");
        let mut validator = prism::valid::Validator::new(
            prism::valid::ValidationFlags::all(),
            prism::valid::Capabilities::all(),
        );
        validator
            .validate(&module)
            .expect("procedural_noise.wgsl must validate in prism");
    }

    #[test]
    fn stbn_tile_generator_is_deterministic_uniform_and_blue_noise_biased() {
        let size = 16;
        let slices = 4;
        let a = generate_stbn_tile_u8(size, slices, 42);
        let b = generate_stbn_tile_u8(size, slices, 42);
        assert_eq!(a.len(), size * size * slices);
        assert_eq!(a, b);
        assert!(generate_stbn_tile_u8(0, 4, 1).is_empty());
        assert!(stbn_sample_u8(&a, size, slices, [3, 5], 2).is_some());

        // Uniform histogram check on slice 0 (4 quartiles should each hold ~25%).
        let n = size * size;
        let mut q = [0usize; 4];
        for &v in &a[..n] {
            q[(v as usize) / 64] += 1;
        }
        for count in q {
            assert!(
                count >= n / 5 && count <= (n * 3) / 10,
                "quartile histogram skewed: {q:?}"
            );
        }

        // Spatial high-pass check: adjacent pixels should repel (higher |delta| than flat 0).
        let mut neighbor_diff = 0u64;
        for y in 0..size {
            for x in 0..size {
                let c = a[y * size + x] as i32;
                let r = a[y * size + ((x + 1) % size)] as i32;
                let d = a[((y + 1) % size) * size + x] as i32;
                neighbor_diff += (c - r).unsigned_abs() as u64 + (c - d).unsigned_abs() as u64;
            }
        }
        let mean_diff = neighbor_diff as f64 / (2 * n) as f64;
        // Uniform white noise expects ~85.33; blue noise exceeds ~95.
        assert!(
            mean_diff > 95.0,
            "STBN neighbor delta too low for blue noise: {mean_diff}"
        );
    }

    #[test]
    fn stbn_r2_offset_is_bounded_and_varies() {
        let o0 = stbn_r2_temporal_offset([0, 0], 0);
        let o1 = stbn_r2_temporal_offset([0, 0], 1);
        let o2 = stbn_r2_temporal_offset([1, 0], 0);
        assert_eq!(o0, 0.0);
        assert!((0.0..1.0).contains(&o1));
        assert!((0.0..1.0).contains(&o2));
        assert_ne!(o1, o2);
    }
}
