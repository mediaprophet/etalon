//! 64-byte cache-aligned Band 3 (`1.0-25.0 km`) horizon tile records and continuous
//! Bayer-prefix instance streaming for up to 16M (`16,777,216`) paged world instances.
//!
//! Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.

use super::FrustumPlane;

/// Default world-space edge length of a Band 3 horizon tile in meters (`256.0 m x 256.0 m`).
pub const HORIZON_TILE_DEFAULT_SIZE_M: f32 = 256.0;
/// Default inner distance boundary of Band 3 horizon streaming in meters.
pub const HORIZON_BAND3_MIN_DIST_M: f32 = 1_000.0;
/// Default outer distance boundary of Band 3 horizon streaming in meters.
pub const HORIZON_BAND3_MAX_DIST_M: f32 = 25_000.0;
/// Instances addressed per 128 MiB slab page (`128 * 131,072 = 16,777,216`).
pub const HORIZON_INSTANCES_PER_PAGE: u32 = 131_072;
/// Maximum number of 128 MiB slab pages addressable in Band 3.
pub const HORIZON_MAX_SLAB_PAGES: u32 = 128;
/// Maximum global instance count addressable across all slab pages (`16M`).
pub const HORIZON_MAX_INSTANCES: u32 = HORIZON_MAX_SLAB_PAGES * HORIZON_INSTANCES_PER_PAGE;

/// Canonical 8x8 Bayer ordered-dither rank table (`0..64`) for low-discrepancy spatial thinning.
#[rustfmt::skip]
pub const BAYER_8X8: [u8; 64] = [
     0, 32,  8, 40,  2, 34, 10, 42,
    48, 16, 56, 24, 50, 18, 58, 26,
    12, 44,  4, 36, 14, 46,  6, 38,
    60, 28, 52, 20, 62, 30, 54, 22,
     3, 35, 11, 43,  1, 33,  9, 41,
    51, 19, 59, 27, 49, 17, 57, 25,
    15, 47,  7, 39, 13, 45,  5, 37,
    63, 31, 55, 23, 61, 29, 53, 21,
];

/// 64-byte cache-aligned Band 3 (`1.0-25.0 km`) world horizon tile record.
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct HorizonTileRecord64 {
    /// `[min_x, min_z, tile_size_m, max_crown_height_m]` (16 bytes).
    pub tile_origin_xz_and_scale: [f32; 4],
    /// `[min_y, max_y, base_density_falloff_m, min_horizon_dist_m]` (16 bytes).
    pub elevation_bounds_and_lod: [f32; 4],
    /// 128 MiB slab page index (`0..127`), up to `16M` instances at `131,072` instances/page.
    pub slab_page_index: u32,
    /// First instance slot inside `slab_page_index`.
    pub first_instance_in_page: u32,
    /// Maximum pre-sorted instance count in this tile (`[0..max_instance_count)`).
    pub max_instance_count: u32,
    /// Bitmask of species archetypes resident in this tile.
    pub species_archetype_mask: u32,
    /// Per-tile torus permutation seed for 8x8 Bayer prefix ordering.
    pub bayer_permutation_seed: u32,
    /// Base layer index in the impostor texture array.
    pub impostor_atlas_base_layer: u16,
    /// Tile state and flags.
    pub tile_flags: u16,
    /// Packed mean canopy albedo/alpha (`RGBA8`).
    pub canopy_mean_rgba8: u32,
    /// Packed mean canopy NIR/SWIR spectral bands.
    pub canopy_nir_swir_packed: u32,
}

const _: [(); 64] = [(); core::mem::size_of::<HorizonTileRecord64>()];
const _: [(); 64] = [(); core::mem::align_of::<HorizonTileRecord64>()];

impl HorizonTileRecord64 {
    /// Resolves the global instance start index `(slab_page_index * 131_072 + first_instance_in_page)`
    /// without `u32` overflow.
    #[inline]
    pub const fn global_instance_start(&self) -> Option<u32> {
        let Some(page_base) = self.slab_page_index.checked_mul(HORIZON_INSTANCES_PER_PAGE) else {
            return None;
        };
        page_base.checked_add(self.first_instance_in_page)
    }

    /// Resolves the exclusive global instance end index without `u32` overflow.
    #[inline]
    pub const fn global_instance_end(&self) -> Option<u32> {
        let Some(start) = self.global_instance_start() else {
            return None;
        };
        start.checked_add(self.max_instance_count)
    }

    /// Resolves the global instance index for `local_rank < max_instance_count` without overflow.
    #[inline]
    pub const fn resolve_global_instance_index(&self, local_rank: u32) -> Option<u32> {
        if local_rank >= self.max_instance_count {
            return None;
        }
        let Some(start) = self.global_instance_start() else {
            return None;
        };
        start.checked_add(local_rank)
    }

    /// Returns the world-space AABB `[min, max]` of this tile, including crown height.
    #[inline]
    pub fn world_bounds(&self) -> ([f32; 3], [f32; 3]) {
        let min_x = self.tile_origin_xz_and_scale[0];
        let min_z = self.tile_origin_xz_and_scale[1];
        let tile_size = self.tile_origin_xz_and_scale[2].max(0.0);
        let max_crown = self.tile_origin_xz_and_scale[3].max(0.0);
        let min_y = self.elevation_bounds_and_lod[0];
        let max_y = self.elevation_bounds_and_lod[1] + max_crown;
        (
            [min_x, min_y, min_z],
            [min_x + tile_size, max_y, min_z + tile_size],
        )
    }
}

/// Zero-heap draw command emitted for each visible Band 3 horizon tile.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct HorizonTileDrawCmd {
    pub tile_index: u32,
    pub slab_page_index: u32,
    pub first_instance_in_page: u32,
    pub prefix_instance_count: u32,
}

/// Monotonically non-increasing continuous density fraction in `[0.0, 1.0]` for distance `distance_m`.
#[inline]
pub fn horizon_density_fraction(
    distance_m: f32,
    min_horizon_dist_m: f32,
    base_density_falloff_m: f32,
    max_horizon_dist_m: f32,
) -> f32 {
    if !distance_m.is_finite() {
        return 0.0;
    }
    if max_horizon_dist_m.is_finite() && distance_m >= max_horizon_dist_m {
        return 0.0;
    }
    let min_dist = if min_horizon_dist_m.is_finite() {
        min_horizon_dist_m.max(0.0)
    } else {
        0.0
    };
    if distance_m <= min_dist {
        return 1.0;
    }
    let d_eff = distance_m - min_dist;
    let falloff = if base_density_falloff_m.is_finite() {
        base_density_falloff_m.max(1.0)
    } else {
        1.0
    };
    let ratio = d_eff / falloff;
    let inv_sq = 1.0 / (1.0 + ratio * ratio);

    let taper = if max_horizon_dist_m.is_finite() && max_horizon_dist_m > min_dist {
        let span = max_horizon_dist_m - min_dist;
        let fade_start = min_dist + 0.75 * span;
        if distance_m <= fade_start {
            1.0
        } else {
            let u = ((distance_m - fade_start) / (0.25 * span)).clamp(0.0, 1.0);
            1.0 - (u * u * (3.0 - 2.0 * u))
        }
    } else {
        1.0
    };

    (inv_sq * taper).clamp(0.0, 1.0)
}

/// Evaluates the monotonic runtime prefix count `[0..prefix_count)` for `tile` at `distance_m`.
#[inline]
pub fn evaluate_horizon_tile_prefix_count(
    tile: &HorizonTileRecord64,
    distance_m: f32,
    max_horizon_dist_m: f32,
) -> u32 {
    let frac = horizon_density_fraction(
        distance_m,
        tile.elevation_bounds_and_lod[3],
        tile.elevation_bounds_and_lod[2],
        max_horizon_dist_m,
    );
    let count = ((tile.max_instance_count as f32) * frac).round();
    if !count.is_finite() || count <= 0.0 {
        0
    } else {
        (count as u32).min(tile.max_instance_count)
    }
}

/// Computes a hierarchical 4-level 8x8 Bayer blue-noise rank key for `(x, z)` inside `tile`.
///
/// Fine octaves sit in the high bits so any prefix `[0..K)` stays spatially stratified across all
/// coarse 8x8 cells without clustering.
#[inline]
pub fn bayer_prefix_rank_key(tile: &HorizonTileRecord64, xz: [f32; 2]) -> u64 {
    let origin_x = tile.tile_origin_xz_and_scale[0];
    let origin_z = tile.tile_origin_xz_and_scale[1];
    let tile_size =
        if tile.tile_origin_xz_and_scale[2].is_finite() && tile.tile_origin_xz_and_scale[2] > 0.0 {
            tile.tile_origin_xz_and_scale[2]
        } else {
            HORIZON_TILE_DEFAULT_SIZE_M
        };
    let u = ((xz[0] - origin_x) / tile_size).clamp(0.0, 0.999_999_9);
    let v = ((xz[1] - origin_z) / tile_size).clamp(0.0, 0.999_999_9);

    let gx = ((u * 4096.0) as u32).min(4095);
    let gz = ((v * 4096.0) as u32).min(4095);

    let seed = tile.bayer_permutation_seed;
    let sx = seed & 7;
    let sz = (seed >> 3) & 7;

    let b3 = BAYER_8X8[((((gz & 7) ^ sz) * 8) + ((gx & 7) ^ sx)) as usize] as u64;
    let b2 = BAYER_8X8[(((((gz >> 3) & 7) ^ sz) * 8) + (((gx >> 3) & 7) ^ sx)) as usize] as u64;
    let b1 = BAYER_8X8[(((((gz >> 6) & 7) ^ sz) * 8) + (((gx >> 6) & 7) ^ sx)) as usize] as u64;
    let b0 = BAYER_8X8[(((((gz >> 9) & 7) ^ sz) * 8) + (((gx >> 9) & 7) ^ sx)) as usize] as u64;

    let mut h = (gx << 12) ^ gz ^ seed;
    h ^= h >> 16;
    h = h.wrapping_mul(0x7FEB_352D);
    h ^= h >> 15;
    h = h.wrapping_mul(0x846C_A68B);
    h ^= h >> 16;

    (b3 << 54) | (b2 << 48) | (b1 << 42) | (b0 << 36) | (h as u64)
}

/// Pre-orders `instances` in-place once at cold build time by hierarchical 8x8 Bayer rank.
pub fn sort_tile_instances_bayer_prefix<T, F>(
    tile: &HorizonTileRecord64,
    instances: &mut [T],
    position_xz: F,
) where
    F: Fn(&T) -> [f32; 2],
{
    instances.sort_unstable_by_key(|item| bayer_prefix_rank_key(tile, position_xz(item)));
}

#[inline]
fn distance_to_aabb(point: [f32; 3], bounds_min: [f32; 3], bounds_max: [f32; 3]) -> f32 {
    let mut dist_sq = 0.0f32;
    for axis in 0..3 {
        let p = point[axis];
        if p < bounds_min[axis] {
            let d = bounds_min[axis] - p;
            dist_sq += d * d;
        } else if p > bounds_max[axis] {
            let d = p - bounds_max[axis];
            dist_sq += d * d;
        }
    }
    dist_sq.sqrt()
}

#[inline]
fn aabb_outside_frustum_planes(
    bounds_min: [f32; 3],
    bounds_max: [f32; 3],
    planes: &[FrustumPlane; 6],
) -> bool {
    if bounds_min
        .iter()
        .chain(bounds_max.iter())
        .any(|v| !v.is_finite())
        || (0..3).any(|axis| bounds_min[axis] > bounds_max[axis])
    {
        return false;
    }

    let center = [
        (bounds_min[0] + bounds_max[0]) * 0.5,
        (bounds_min[1] + bounds_max[1]) * 0.5,
        (bounds_min[2] + bounds_max[2]) * 0.5,
    ];
    let extent = [
        (bounds_max[0] - bounds_min[0]) * 0.5,
        (bounds_max[1] - bounds_min[1]) * 0.5,
        (bounds_max[2] - bounds_min[2]) * 0.5,
    ];

    for plane in planes {
        if !plane.d.is_finite() || plane.normal.iter().any(|v| !v.is_finite()) {
            continue;
        }
        let center_dist = plane.normal[0] * center[0]
            + plane.normal[1] * center[1]
            + plane.normal[2] * center[2]
            + plane.d;
        let support_radius = plane.normal[0].abs() * extent[0]
            + plane.normal[1].abs() * extent[1]
            + plane.normal[2].abs() * extent[2];
        let maximum_distance = center_dist + support_radius;
        let numeric_scale = center_dist.abs() + support_radius + plane.d.abs() + 1.0;
        if maximum_distance.is_finite()
            && numeric_scale.is_finite()
            && maximum_distance < -1.0e-5 * numeric_scale
        {
            return true;
        }
    }
    false
}

/// Zero-heap Band 3 horizon tile frustum culling and monotonic Bayer-prefix draw emission.
pub fn select_visible_horizon_tiles_zero_heap(
    tiles: &[HorizonTileRecord64],
    frustum_planes: &[FrustumPlane; 6],
    camera_pos: [f32; 3],
    max_horizon_dist_m: f32,
    out_draws: &mut [HorizonTileDrawCmd],
) -> usize {
    if out_draws.is_empty() {
        return 0;
    }

    let mut written = 0usize;
    for (tile_index, tile) in tiles.iter().enumerate() {
        if written >= out_draws.len() {
            break;
        }
        if tile.max_instance_count == 0 {
            continue;
        }

        let (bounds_min, bounds_max) = tile.world_bounds();
        let dist_m = distance_to_aabb(camera_pos, bounds_min, bounds_max);
        if !dist_m.is_finite() || (max_horizon_dist_m.is_finite() && dist_m >= max_horizon_dist_m) {
            continue;
        }

        if aabb_outside_frustum_planes(bounds_min, bounds_max, frustum_planes) {
            continue;
        }

        let prefix_count = evaluate_horizon_tile_prefix_count(tile, dist_m, max_horizon_dist_m);
        if prefix_count == 0 {
            continue;
        }

        out_draws[written] = HorizonTileDrawCmd {
            tile_index: tile_index as u32,
            slab_page_index: tile.slab_page_index,
            first_instance_in_page: tile.first_instance_in_page,
            prefix_instance_count: prefix_count,
        };
        written += 1;
    }

    written
}

/// Tier A (Vulkan) / Tier B (WebGPU) 2-pass `atomicMax` visibility-buffer compute rasterizer.
///
/// Pass 1 (`horizon_splat_visbuf`) encodes 14-bit reverse-Z depth in the high bits and
/// `(tile_idx, local_rank)` in the low 18 bits into `vis_depth`.
/// Pass 2 (`horizon_resolve_visbuf`) resolves winning instances into `out_color`.
pub const HORIZON_VISBUF_COMPUTE_WGSL: &str = r#"
struct HorizonVisParams {
    view_proj: mat4x4<f32>,
    camera_pos_and_max_dist: vec4<f32>,
    viewport_and_counts: vec4<u32>,
};

struct HorizonTileGpu {
    tile_origin_xz_and_scale: vec4<f32>,
    elevation_bounds_and_lod: vec4<f32>,
    slab_and_counts: vec4<u32>,
    seed_atlas_canopy: vec4<u32>,
};

@group(0) @binding(0) var<uniform> params: HorizonVisParams;
@group(0) @binding(1) var<storage, read> tile_records: array<HorizonTileGpu>;
@group(0) @binding(2) var<storage, read> draw_cmds: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> instance_positions: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> vis_depth: array<atomic<u32>>;
@group(0) @binding(5) var impostor_atlas: texture_2d_array<f32>;
@group(0) @binding(6) var out_color: texture_storage_2d<rgba8unorm, write>;

@compute @workgroup_size(64)
fn horizon_splat_visbuf(@builtin(global_invocation_id) gid: vec3<u32>) {
    let draw_idx = gid.y;
    if (draw_idx >= params.viewport_and_counts.z || draw_idx >= arrayLength(&draw_cmds)) {
        return;
    }

    let cmd = draw_cmds[draw_idx];
    let tile_idx = cmd.x;
    let slab_page_index = cmd.y;
    let first_in_page = cmd.z;
    let prefix_count = cmd.w;

    let local_rank = gid.x;
    if (local_rank >= prefix_count) {
        return;
    }

    let global_idx = slab_page_index * 131072u + first_in_page + local_rank;
    if (global_idx >= arrayLength(&instance_positions)) {
        return;
    }

    let inst = instance_positions[global_idx];
    let clip = params.view_proj * vec4<f32>(inst.xyz, 1.0);
    if (clip.w <= 0.0) {
        return;
    }

    let ndc = clip.xyz / clip.w;
    if (ndc.x < -1.0 || ndc.x > 1.0 || ndc.y < -1.0 || ndc.y > 1.0 || ndc.z < 0.0 || ndc.z > 1.0) {
        return;
    }

    let width = max(params.viewport_and_counts.x, 1u);
    let height = max(params.viewport_and_counts.y, 1u);
    let px = min(u32(clamp((ndc.x * 0.5 + 0.5) * f32(width), 0.0, f32(width - 1u))), width - 1u);
    let py = min(u32(clamp((0.5 - ndc.y * 0.5) * f32(height), 0.0, f32(height - 1u))), height - 1u);

    let depth_q = max(u32(clamp(ndc.z, 0.0, 1.0) * 16383.0) & 0x3FFFu, 1u);
    let packed_id = ((tile_idx & 0x3FFu) << 8u) | (local_rank & 0xFFu);
    let packed_depth_and_tile = (depth_q << 18u) | packed_id;

    let pixel_idx = py * width + px;
    if (pixel_idx < arrayLength(&vis_depth)) {
        atomicMax(&vis_depth[pixel_idx], packed_depth_and_tile);
    }
}

@compute @workgroup_size(8, 8)
fn horizon_resolve_visbuf(@builtin(global_invocation_id) gid: vec3<u32>) {
    let width = params.viewport_and_counts.x;
    let height = params.viewport_and_counts.y;
    if (gid.x >= width || gid.y >= height) {
        return;
    }

    let pixel_idx = gid.y * width + gid.x;
    if (pixel_idx >= arrayLength(&vis_depth)) {
        return;
    }

    let packed = atomicLoad(&vis_depth[pixel_idx]);
    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    if (packed == 0u) {
        textureStore(out_color, coord, vec4<f32>(0.0, 0.0, 0.0, 0.0));
        return;
    }

    let tile_idx = (packed >> 8u) & 0x3FFu;
    let local_rank = packed & 0xFFu;
    if (tile_idx >= arrayLength(&tile_records)) {
        textureStore(out_color, coord, vec4<f32>(0.0, 0.0, 0.0, 0.0));
        return;
    }

    let tile = tile_records[tile_idx];
    let atlas_layer = tile.seed_atlas_canopy.y & 0xFFFFu;
    let canopy_mean = unpack4x8unorm(tile.seed_atlas_canopy.z);
    let atlas_dims = textureDimensions(impostor_atlas, 0);
    let aw = max(atlas_dims.x, 1u);
    let ah = max(atlas_dims.y, 1u);
    let ax = i32((gid.x + local_rank) % aw);
    let ay = i32((gid.y + (local_rank >> 4u)) % ah);
    let atlas_texel = textureLoad(impostor_atlas, vec2<i32>(ax, ay), i32(atlas_layer), 0);
    let resolved = vec4<f32>(atlas_texel.rgb * canopy_mean.rgb, atlas_texel.a * canopy_mean.a);

    textureStore(out_color, coord, resolved);
}
"#;

/// Tier C (WebGL2) `PointList` fallback shader with zero `@compute` stages and 3 bound textures.
///
/// Fetches packed `HorizonTileRecord64` and instance records from `RGBA32UI` `texture_2d<u32>`
/// data textures via `textureLoad` indexed by `@builtin(vertex_index)`.
pub const HORIZON_WEBGL2_POINTLIST_WGSL: &str = r#"
struct HorizonWebGl2Params {
    view_proj: mat4x4<f32>,
    viewport_and_tex_dims: vec4<u32>,
};

struct HorizonVertexOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) color: vec4<f32>,
    @location(1) uv: vec2<f32>,
};

@group(0) @binding(0) var<uniform> params: HorizonWebGl2Params;
@group(0) @binding(1) var tile_data_tex: texture_2d<u32>;
@group(0) @binding(2) var instance_data_tex: texture_2d<u32>;
@group(0) @binding(3) var impostor_atlas: texture_2d<f32>;
@group(0) @binding(4) var impostor_sampler: sampler;

@vertex
fn vs_main(@builtin(vertex_index) vertex_index: u32) -> HorizonVertexOut {
    var out: HorizonVertexOut;
    out.pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
    out.color = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    out.uv = vec2<f32>(0.0, 0.0);

    let active_count = params.viewport_and_tex_dims.z;
    if (vertex_index >= active_count) {
        return out;
    }

    let inst_tex_w = max(params.viewport_and_tex_dims.y, 1u);
    let ix = i32(vertex_index % inst_tex_w);
    let iy = i32(vertex_index / inst_tex_w);
    let inst_texel = textureLoad(instance_data_tex, vec2<i32>(ix, iy), 0);

    let world_pos = vec3<f32>(
        bitcast<f32>(inst_texel.x),
        bitcast<f32>(inst_texel.y),
        bitcast<f32>(inst_texel.z)
    );
    let tile_idx = inst_texel.w & 0xFFFFu;
    let uv_packed = (inst_texel.w >> 16u) & 0xFFFFu;

    let tile_tex_w = max(params.viewport_and_tex_dims.x, 1u);
    let tile_tail_idx = tile_idx * 4u + 3u;
    let tx = i32(tile_tail_idx % tile_tex_w);
    let ty = i32(tile_tail_idx / tile_tex_w);
    let tile_tail = textureLoad(tile_data_tex, vec2<i32>(tx, ty), 0);
    let canopy_rgba = tile_tail.z;

    let r = f32(canopy_rgba & 0xFFu) / 255.0;
    let g = f32((canopy_rgba >> 8u) & 0xFFu) / 255.0;
    let b = f32((canopy_rgba >> 16u) & 0xFFu) / 255.0;
    let a = f32((canopy_rgba >> 24u) & 0xFFu) / 255.0;

    out.pos = params.view_proj * vec4<f32>(world_pos, 1.0);
    out.color = vec4<f32>(r, g, b, a);
    out.uv = vec2<f32>(
        f32(uv_packed & 0xFFu) / 255.0,
        f32((uv_packed >> 8u) & 0xFFu) / 255.0
    );
    return out;
}

@fragment
fn fs_main(in: HorizonVertexOut) -> @location(0) vec4<f32> {
    let atlas_sample = textureSample(impostor_atlas, impostor_sampler, in.uv);
    let combined = vec4<f32>(atlas_sample.rgb * in.color.rgb, atlas_sample.a * in.color.a);
    if (combined.a < 0.05) {
        discard;
    }
    return combined;
}
"#;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::instance_culling::extract_frustum_planes;

    fn sample_tile(min_x: f32, min_z: f32, max_instances: u32) -> HorizonTileRecord64 {
        HorizonTileRecord64 {
            tile_origin_xz_and_scale: [min_x, min_z, HORIZON_TILE_DEFAULT_SIZE_M, 32.0],
            elevation_bounds_and_lod: [0.0, 40.0, 2_000.0, HORIZON_BAND3_MIN_DIST_M],
            slab_page_index: 0,
            first_instance_in_page: 0,
            max_instance_count: max_instances,
            species_archetype_mask: 0x0000_000F,
            bayer_permutation_seed: 0x1357_9BDF,
            impostor_atlas_base_layer: 0,
            tile_flags: 1,
            canopy_mean_rgba8: 0xFF3A_6B2C,
            canopy_nir_swir_packed: 0x0080_0040,
        }
    }

    #[test]
    fn horizon_tile_record_is_64_bytes_and_aligned() {
        assert_eq!(core::mem::size_of::<HorizonTileRecord64>(), 64);
        assert_eq!(core::mem::align_of::<HorizonTileRecord64>(), 64);

        let tile = sample_tile(1024.0, 2048.0, 12_500);
        let bytes = bytemuck::bytes_of(&tile);
        assert_eq!(bytes.len(), 64);
        let roundtrip: &HorizonTileRecord64 = bytemuck::from_bytes(bytes);
        assert_eq!(*roundtrip, tile);
    }

    #[test]
    fn horizon_visbuf_compute_wgsl_validates() {
        let module = prism::front::wgsl::parse_str(HORIZON_VISBUF_COMPUTE_WGSL)
            .expect("HORIZON_VISBUF_COMPUTE_WGSL must parse");
        let mut validator = prism::valid::Validator::new(
            prism::valid::ValidationFlags::all(),
            prism::valid::Capabilities::all(),
        );
        validator
            .validate(&module)
            .expect("HORIZON_VISBUF_COMPUTE_WGSL must validate");

        let names: Vec<&str> = module
            .entry_points
            .iter()
            .map(|ep| ep.name.as_str())
            .collect();
        assert!(names.contains(&"horizon_splat_visbuf"));
        assert!(names.contains(&"horizon_resolve_visbuf"));
    }

    #[test]
    fn horizon_webgl2_pointlist_wgsl_validates_and_compiles_to_es300() {
        let module = prism::front::wgsl::parse_str(HORIZON_WEBGL2_POINTLIST_WGSL)
            .expect("HORIZON_WEBGL2_POINTLIST_WGSL must parse");
        let mut validator = prism::valid::Validator::new(
            prism::valid::ValidationFlags::all(),
            prism::valid::Capabilities::all(),
        );
        validator
            .validate(&module)
            .expect("HORIZON_WEBGL2_POINTLIST_WGSL must validate");

        assert!(
            !module
                .entry_points
                .iter()
                .any(|ep| ep.stage == prism::ShaderStage::Compute),
            "WebGL2 fallback shader must contain zero @compute stages"
        );

        let vs_sanitized =
            crate::prism_webgl2::sanitize(&module, "vs_main", prism::ShaderStage::Vertex)
                .expect("vs_main must sanitize for WebGL2 ES 300");
        assert!(
            vs_sanitized.combined_texture_units <= 4,
            "expected <= 4 bound textures, got {}",
            vs_sanitized.combined_texture_units
        );
        assert!(
            vs_sanitized.combined_texture_units
                <= crate::prism_webgl2::MAX_WEBGL2_COMBINED_TEXTURE_UNITS
        );

        let fs_sanitized =
            crate::prism_webgl2::sanitize(&module, "fs_main", prism::ShaderStage::Fragment)
                .expect("fs_main must sanitize for WebGL2 ES 300");
        assert!(fs_sanitized.combined_texture_units <= 4);

        let compiled = crate::prism_webgl2::compile_all_entry_points(HORIZON_WEBGL2_POINTLIST_WGSL)
            .expect("GLSL ES 300 translation must succeed");
        assert_eq!(compiled.len(), 2);
        for glsl in &compiled {
            assert!(glsl.source.contains("#version 300 es"));
        }
        let vs_glsl = compiled
            .iter()
            .find(|c| c.stage == prism::ShaderStage::Vertex)
            .expect("vertex shader output missing");
        assert!(vs_glsl.source.contains("texelFetch("));
    }

    #[test]
    fn horizon_tile_16m_global_index_addressing_no_u32_overflow() {
        let mut last_page_tile = sample_tile(0.0, 0.0, HORIZON_INSTANCES_PER_PAGE);
        last_page_tile.slab_page_index = HORIZON_MAX_SLAB_PAGES - 1;
        last_page_tile.first_instance_in_page = 0;

        assert_eq!(
            last_page_tile.global_instance_start(),
            Some(127 * HORIZON_INSTANCES_PER_PAGE)
        );
        assert_eq!(
            last_page_tile.global_instance_end(),
            Some(HORIZON_MAX_INSTANCES)
        );
        assert_eq!(HORIZON_MAX_INSTANCES, 16_777_216);
        assert_eq!(
            last_page_tile.resolve_global_instance_index(HORIZON_INSTANCES_PER_PAGE - 1),
            Some(HORIZON_MAX_INSTANCES - 1)
        );
        assert_eq!(
            last_page_tile.resolve_global_instance_index(HORIZON_INSTANCES_PER_PAGE),
            None
        );

        let mut overflowing_tile = sample_tile(0.0, 0.0, 16);
        overflowing_tile.slab_page_index = u32::MAX / HORIZON_INSTANCES_PER_PAGE + 1;
        assert_eq!(overflowing_tile.global_instance_start(), None);
    }

    #[test]
    fn bayer_prefix_sort_and_monotonic_density_curve() {
        let tile = sample_tile(0.0, 0.0, 100_000);

        // Verify monotonic subset invariant across Band 3 distances: 1.5 km, 5.0 km, 15.0 km, 25.0 km.
        let c_1_5km = evaluate_horizon_tile_prefix_count(&tile, 1_500.0, HORIZON_BAND3_MAX_DIST_M);
        let c_5_0km = evaluate_horizon_tile_prefix_count(&tile, 5_000.0, HORIZON_BAND3_MAX_DIST_M);
        let c_15km = evaluate_horizon_tile_prefix_count(&tile, 15_000.0, HORIZON_BAND3_MAX_DIST_M);
        let c_25km = evaluate_horizon_tile_prefix_count(&tile, 25_000.0, HORIZON_BAND3_MAX_DIST_M);

        assert!(c_1_5km > c_5_0km);
        assert!(c_5_0km > c_15km);
        assert!(c_15km > c_25km);
        assert_eq!(c_25km, 0);

        // Pre-sort one instance per 32 m x 32 m coarse cell (64 cells total).
        let mut pts = Vec::with_capacity(64);
        for cz in 0..8 {
            for cx in 0..8 {
                pts.push((
                    cx + cz * 8,
                    [cx as f32 * 32.0 + 16.0, cz as f32 * 32.0 + 16.0],
                ));
            }
        }
        sort_tile_instances_bayer_prefix(&tile, &mut pts, |p| p.1);

        // The top 16 instances must spread across distinct quadrants (all 4 quadrants represented).
        let mut quadrants = [0u32; 4];
        for &(_, [x, z]) in &pts[..16] {
            let qx = usize::from(x >= 128.0);
            let qz = usize::from(z >= 128.0);
            quadrants[qz * 2 + qx] += 1;
        }
        assert_eq!(quadrants, [4, 4, 4, 4]);
    }

    #[test]
    fn select_visible_horizon_tiles_zero_heap_frustum_and_horizon_culling() {
        let focal = 1.0 / (45.0_f32.to_radians() * 0.5).tan();
        let near = 1.0_f32;
        let far = 30_000.0_f32;
        let view_proj = [
            [focal, 0.0, 0.0, 0.0],
            [0.0, focal, 0.0, 0.0],
            [0.0, 0.0, far / (near - far), -1.0],
            [0.0, 0.0, near * far / (near - far), 0.0],
        ];
        let planes = extract_frustum_planes(&view_proj);
        let camera_pos = [0.0, 10.0, 0.0];

        let tiles = [
            // In front of camera (-Z) at 2.0 km: visible
            sample_tile(-128.0, -2_256.0, 8_000),
            // Behind camera (+Z) at 2.0 km: frustum-culled
            sample_tile(-128.0, 2_000.0, 8_000),
            // Far left of frustum at 2.0 km: frustum-culled
            sample_tile(-10_000.0, -2_256.0, 8_000),
            // Beyond max horizon (26.0 km): distance-culled
            sample_tile(-128.0, -26_256.0, 8_000),
            // In front of camera (-Z) at 6.0 km: visible with smaller prefix than 2.0 km
            sample_tile(-128.0, -6_256.0, 8_000),
        ];

        let mut draws = [HorizonTileDrawCmd::default(); 8];
        let count = select_visible_horizon_tiles_zero_heap(
            &tiles,
            &planes,
            camera_pos,
            HORIZON_BAND3_MAX_DIST_M,
            &mut draws,
        );

        assert_eq!(count, 2);
        assert_eq!(draws[0].tile_index, 0);
        assert_eq!(draws[1].tile_index, 4);
        assert!(draws[0].prefix_instance_count > draws[1].prefix_instance_count);
    }
}
