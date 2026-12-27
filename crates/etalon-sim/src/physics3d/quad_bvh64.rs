//! 64-Byte Quantized 4-Wide BVH (`QuadBvh64`) & Active-Edge Triangle Blocks (`TriangleBlockSoA4`).
//!
//! Copyright (c) 2026 Timothy Charles Holborn — CC BY-NC-ND 4.0.
//!
//! Provides:
//! - IEEE-754 binary16 (`u16`) directed-rounding bounds quantization
//!   ([`round_f32_to_f16_neg_inf`], [`round_f32_to_f16_pos_inf`], [`f16_to_f32`]) ensuring every
//!   compressed 16-bit child AABB strictly encloses its source `f32` AABB.
//! - Cache-line-aligned [`QuadBvh64Node`] (`64 B`, `align(64)`) storing 4 child AABBs and
//!   child/leaf references, built deterministically with 12-bin Surface Area Heuristic (SAH)
//!   splitting and traversed 4-wide using [`SimdF32x4`].
//! - [`TriangleBlockSoA4`] packing 4 triangles in Structure-of-Arrays (SoA) layout with
//!   cook-time dihedral `active_edge_mask` bits so sliding bodies and capsule characters never
//!   snag on internal coplanar tessellation edges while still catching true crease/cliff edges.

use bytemuck::{Pod, Zeroable};
use etalon_render::spatial_math::pga::Motor;
use etalon_render::spatial_math::simd::SimdF32x4;

use crate::physics3d::broadphase_bvh::Aabb3D;

/// Sentinel stored in [`QuadBvh64Node::child_or_prim`] for an unused child slot.
pub const QUAD_BVH64_EMPTY: u32 = u32::MAX;
/// High-bit tag marking a leaf range packed into [`QuadBvh64Node::child_or_prim`].
pub const QUAD_BVH64_LEAF_FLAG: u32 = 0x8000_0000;
/// Maximum number of SAH histogram bins evaluated per split axis.
pub const QUAD_BVH64_SAH_BINS: usize = 12;

/// Bit 0 of [`TriangleBlockSoA4::active_edge_mask`]: edge `v0 -> v1` is convex/boundary active.
pub const TRI_EDGE0_ACTIVE: u8 = 1 << 0;
/// Bit 1 of [`TriangleBlockSoA4::active_edge_mask`]: edge `v1 -> v2` is convex/boundary active.
pub const TRI_EDGE1_ACTIVE: u8 = 1 << 1;
/// Bit 2 of [`TriangleBlockSoA4::active_edge_mask`]: edge `v2 -> v0` is convex/boundary active.
pub const TRI_EDGE2_ACTIVE: u8 = 1 << 2;
/// Bit 3 of [`TriangleBlockSoA4::active_edge_mask`]: vertex `v0` touches an active edge.
pub const TRI_VERT0_ACTIVE: u8 = 1 << 3;
/// Bit 4 of [`TriangleBlockSoA4::active_edge_mask`]: vertex `v1` touches an active edge.
pub const TRI_VERT1_ACTIVE: u8 = 1 << 4;
/// Bit 5 of [`TriangleBlockSoA4::active_edge_mask`]: vertex `v2` touches an active edge.
pub const TRI_VERT2_ACTIVE: u8 = 1 << 5;

const QUAD_BVH64_DEFAULT_LEAF_MAX: usize = 4;

/// Cache-line-aligned 4-wide quantized BVH node (`64` bytes, `align(64)`).
///
/// Stores 4 child AABBs quantized with directed binary16 (`u16`) floor (`min_*`) and
/// ceiling (`max_*`) rounding (`48` bytes) followed by 4 child/leaf indices (`16` bytes).
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct QuadBvh64Node {
    pub min_x: [u16; 4],
    pub min_y: [u16; 4],
    pub min_z: [u16; 4],
    pub max_x: [u16; 4],
    pub max_y: [u16; 4],
    pub max_z: [u16; 4],
    pub child_or_prim: [u32; 4],
}

const _: () = {
    assert!(core::mem::size_of::<QuadBvh64Node>() == 64);
    assert!(core::mem::align_of::<QuadBvh64Node>() == 64);
};

impl Default for QuadBvh64Node {
    #[inline]
    fn default() -> Self {
        const POS_INF_F16: u16 = 0x7C00;
        const NEG_INF_F16: u16 = 0xFC00;
        Self {
            min_x: [POS_INF_F16; 4],
            min_y: [POS_INF_F16; 4],
            min_z: [POS_INF_F16; 4],
            max_x: [NEG_INF_F16; 4],
            max_y: [NEG_INF_F16; 4],
            max_z: [NEG_INF_F16; 4],
            child_or_prim: [QUAD_BVH64_EMPTY; 4],
        }
    }
}

impl QuadBvh64Node {
    /// Decodes the 4 child AABBs as `SimdF32x4` lane arrays `(min_x, min_y, min_z, max_x, max_y, max_z)`.
    #[inline]
    pub fn decode_child_bounds_simd(
        &self,
    ) -> (
        SimdF32x4,
        SimdF32x4,
        SimdF32x4,
        SimdF32x4,
        SimdF32x4,
        SimdF32x4,
    ) {
        (
            SimdF32x4::from_array([
                f16_to_f32(self.min_x[0]),
                f16_to_f32(self.min_x[1]),
                f16_to_f32(self.min_x[2]),
                f16_to_f32(self.min_x[3]),
            ]),
            SimdF32x4::from_array([
                f16_to_f32(self.min_y[0]),
                f16_to_f32(self.min_y[1]),
                f16_to_f32(self.min_y[2]),
                f16_to_f32(self.min_y[3]),
            ]),
            SimdF32x4::from_array([
                f16_to_f32(self.min_z[0]),
                f16_to_f32(self.min_z[1]),
                f16_to_f32(self.min_z[2]),
                f16_to_f32(self.min_z[3]),
            ]),
            SimdF32x4::from_array([
                f16_to_f32(self.max_x[0]),
                f16_to_f32(self.max_x[1]),
                f16_to_f32(self.max_x[2]),
                f16_to_f32(self.max_x[3]),
            ]),
            SimdF32x4::from_array([
                f16_to_f32(self.max_y[0]),
                f16_to_f32(self.max_y[1]),
                f16_to_f32(self.max_y[2]),
                f16_to_f32(self.max_y[3]),
            ]),
            SimdF32x4::from_array([
                f16_to_f32(self.max_z[0]),
                f16_to_f32(self.max_z[1]),
                f16_to_f32(self.max_z[2]),
                f16_to_f32(self.max_z[3]),
            ]),
        )
    }

    /// Writes `aabb` into child `slot` (`0..4`) using conservative directed binary16 rounding.
    #[inline]
    pub fn set_child_aabb(&mut self, slot: usize, aabb: &Aabb3D, child_tag: u32) {
        if slot >= 4 {
            return;
        }
        self.min_x[slot] = round_f32_to_f16_neg_inf(aabb.min[0]);
        self.min_y[slot] = round_f32_to_f16_neg_inf(aabb.min[1]);
        self.min_z[slot] = round_f32_to_f16_neg_inf(aabb.min[2]);
        self.max_x[slot] = round_f32_to_f16_pos_inf(aabb.max[0]);
        self.max_y[slot] = round_f32_to_f16_pos_inf(aabb.max[1]);
        self.max_z[slot] = round_f32_to_f16_pos_inf(aabb.max[2]);
        self.child_or_prim[slot] = child_tag;
    }

    /// Returns the decoded [`Aabb3D`] stored at child `slot` (`0..4`).
    #[inline]
    pub fn child_aabb(&self, slot: usize) -> Aabb3D {
        Aabb3D::new(
            [
                f16_to_f32(self.min_x[slot]),
                f16_to_f32(self.min_y[slot]),
                f16_to_f32(self.min_z[slot]),
            ],
            [
                f16_to_f32(self.max_x[slot]),
                f16_to_f32(self.max_y[slot]),
                f16_to_f32(self.max_z[slot]),
            ],
        )
    }
}

/// Encodes `(first_prim, prim_count)` into a leaf descriptor (`count in 1..=127`, `first < 2^24`).
#[inline]
pub const fn pack_quad_bvh64_leaf(first_prim: usize, prim_count: usize) -> u32 {
    let clamped_count = if prim_count == 0 {
        1
    } else if prim_count > 127 {
        127
    } else {
        prim_count
    };
    QUAD_BVH64_LEAF_FLAG | ((clamped_count as u32) << 24) | ((first_prim as u32) & 0x00FF_FFFF)
}

/// Decodes a child slot tag into either `Some((first_prim, prim_count))` if leaf, or `None` if internal/empty.
#[inline]
pub const fn unpack_quad_bvh64_leaf(tag: u32) -> Option<(usize, usize)> {
    if tag == QUAD_BVH64_EMPTY || (tag & QUAD_BVH64_LEAF_FLAG) == 0 {
        None
    } else {
        let count = ((tag >> 24) & 0x7F) as usize;
        let first = (tag & 0x00FF_FFFF) as usize;
        Some((first, count))
    }
}

/// Decodes an IEEE-754 binary16 (`u16`) bit pattern into `f32`.
#[inline]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = (h >> 10) & 0x1F;
    let mant = (h & 0x03FF) as u32;
    let out_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let shift = mant.leading_zeros() - 21;
            let norm_mant = (mant << (shift + 13)) & 0x007F_FFFF;
            let f_exp = (127 - 14 - shift) << 23;
            sign | f_exp | norm_mant
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (mant << 13)
    } else {
        let f_exp = ((exp as u32) + (127 - 15)) << 23;
        sign | f_exp | (mant << 13)
    };
    f32::from_bits(out_bits)
}

#[inline]
fn round_f32_to_f16_rtz(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp_bits = (bits >> 23) & 0xFF;
    let mant = bits & 0x007F_FFFF;
    if exp_bits == 0xFF {
        return if mant != 0 { 0x7E00 } else { sign | 0x7C00 };
    }
    let exp = (exp_bits as i32) - 127;
    if exp > 15 {
        sign | 0x7BFF
    } else if exp < -24 {
        sign
    } else if exp < -14 {
        let sig = 0x0080_0000u32 | mant;
        let shift = (-1 - exp) as u32;
        sign | ((sig >> shift) as u16)
    } else {
        let h_exp = ((exp + 15) as u16) << 10;
        let h_mant = (mant >> 13) as u16;
        sign | h_exp | h_mant
    }
}

/// Quantizes `x` to IEEE-754 binary16 (`u16`) with directed rounding toward $-\infty$:
/// guarantees `f16_to_f32(round_f32_to_f16_neg_inf(x)) <= x` for every finite `f32`.
#[inline]
pub fn round_f32_to_f16_neg_inf(x: f32) -> u16 {
    if x.is_nan() {
        return 0xFC00;
    }
    if x == f32::NEG_INFINITY {
        return 0xFC00;
    }
    if x == f32::INFINITY {
        return 0x7C00;
    }
    if x == 0.0 {
        return 0x0000;
    }
    let rtz = round_f32_to_f16_rtz(x);
    let d = f16_to_f32(rtz);
    if x < 0.0 && d > x {
        rtz.saturating_add(1)
    } else {
        rtz
    }
}

/// Quantizes `x` to IEEE-754 binary16 (`u16`) with directed rounding toward $+\infty$:
/// guarantees `f16_to_f32(round_f32_to_f16_pos_inf(x)) >= x` for every finite `f32`.
#[inline]
pub fn round_f32_to_f16_pos_inf(x: f32) -> u16 {
    if x.is_nan() {
        return 0x7C00;
    }
    if x == f32::INFINITY {
        return 0x7C00;
    }
    if x == f32::NEG_INFINITY {
        return 0xFC00;
    }
    if x == 0.0 {
        return 0x0000;
    }
    let rtz = round_f32_to_f16_rtz(x);
    let d = f16_to_f32(rtz);
    if x > 0.0 && d < x {
        rtz.saturating_add(1)
    } else {
        rtz
    }
}

/// Zero-heap quantized 4-wide BVH (`QuadBvh64`) built with 12-bin SAH splitting.
#[derive(Clone, Debug)]
pub struct QuadBvh64<const MAX_NODES: usize = 256, const MAX_PRIMS: usize = 256> {
    pub nodes: [QuadBvh64Node; MAX_NODES],
    pub prim_indices: [u32; MAX_PRIMS],
    pub node_count: usize,
    pub prim_count: usize,
}

impl<const MAX_NODES: usize, const MAX_PRIMS: usize> Default for QuadBvh64<MAX_NODES, MAX_PRIMS> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const MAX_NODES: usize, const MAX_PRIMS: usize> QuadBvh64<MAX_NODES, MAX_PRIMS> {
    /// Creates an empty `QuadBvh64`.
    pub fn new() -> Self {
        Self {
            nodes: [QuadBvh64Node::default(); MAX_NODES],
            prim_indices: [0u32; MAX_PRIMS],
            node_count: 0,
            prim_count: 0,
        }
    }

    /// Rebuilds the 4-wide quantized hierarchy over `aabbs` using deterministic 12-bin SAH.
    pub fn build_sah(&mut self, aabbs: &[Aabb3D]) -> usize {
        let n = aabbs.len().min(MAX_PRIMS);
        self.prim_count = n;
        self.node_count =
            build_quad_bvh64_sah_into(&aabbs[..n], &mut self.nodes, &mut self.prim_indices[..n]);
        self.node_count
    }

    /// 4-wide SIMD ray slab traversal returning all hit leaf primitive IDs within `[0.0, max_toi]`.
    pub fn query_ray_candidates(
        &self,
        origin: [f32; 3],
        dir: [f32; 3],
        max_toi: f32,
        out_prims: &mut [u32],
    ) -> usize {
        if self.node_count == 0 || self.prim_count == 0 || out_prims.is_empty() {
            return 0;
        }
        raycast_quad_bvh64_candidates(
            &self.nodes[..self.node_count],
            &self.prim_indices[..self.prim_count],
            origin,
            dir,
            max_toi,
            out_prims,
        )
    }

    /// Collects all primitive IDs whose quantized `f16` child bounds overlap `query_aabb`.
    pub fn overlap_aabb(&self, query_aabb: &Aabb3D, out_prims: &mut [u32]) -> usize {
        if self.node_count == 0 || self.prim_count == 0 || out_prims.is_empty() {
            return 0;
        }
        overlap_quad_bvh64_aabb(
            &self.nodes[..self.node_count],
            &self.prim_indices[..self.prim_count],
            query_aabb,
            out_prims,
        )
    }
}

/// Deterministic 12-bin SAH split on `prim_indices[start..start + count]` with zero heap allocation.
///
/// Returns `(split_offset, left_aabb, right_aabb)` where `split_offset` is relative to `prim_indices`.
fn partition_sah_12bin(
    aabbs: &[Aabb3D],
    prim_indices: &mut [u32],
    start: usize,
    count: usize,
) -> (usize, Aabb3D, Aabb3D) {
    debug_assert!(count >= 2);
    let mut c_min = [f32::INFINITY; 3];
    let mut c_max = [f32::NEG_INFINITY; 3];
    let mut k = 0usize;
    while k < count {
        let p = prim_indices[start + k] as usize;
        let b = aabbs[p];
        let cx = 0.5 * (b.min[0] + b.max[0]);
        let cy = 0.5 * (b.min[1] + b.max[1]);
        let cz = 0.5 * (b.min[2] + b.max[2]);
        c_min[0] = c_min[0].min(cx);
        c_min[1] = c_min[1].min(cy);
        c_min[2] = c_min[2].min(cz);
        c_max[0] = c_max[0].max(cx);
        c_max[1] = c_max[1].max(cy);
        c_max[2] = c_max[2].max(cz);
        k += 1;
    }

    let mut best_cost = f32::INFINITY;
    let mut best_axis = usize::MAX;
    let mut best_split = 0usize;
    let mut best_cmin = 0.0f32;
    let mut best_scale = 0.0f32;

    let mut axis = 0usize;
    while axis < 3 {
        let extent = c_max[axis] - c_min[axis];
        if extent > 1e-8 && extent.is_finite() {
            let scale = (QUAD_BVH64_SAH_BINS as f32) / extent;
            let mut bin_box = [Aabb3D::EMPTY; QUAD_BVH64_SAH_BINS];
            let mut bin_count = [0u32; QUAD_BVH64_SAH_BINS];

            k = 0;
            while k < count {
                let p = prim_indices[start + k] as usize;
                let aabb = aabbs[p];
                let c = 0.5 * (aabb.min[axis] + aabb.max[axis]);
                let mut bin = ((c - c_min[axis]) * scale) as isize;
                if bin < 0 {
                    bin = 0;
                } else if bin >= QUAD_BVH64_SAH_BINS as isize {
                    bin = (QUAD_BVH64_SAH_BINS - 1) as isize;
                }
                let bu = bin as usize;
                bin_box[bu] = bin_box[bu].union(&aabb);
                bin_count[bu] += 1;
                k += 1;
            }

            let mut left_area = [0.0f32; QUAD_BVH64_SAH_BINS - 1];
            let mut left_cnt = [0u32; QUAD_BVH64_SAH_BINS - 1];
            let mut cur_box = Aabb3D::EMPTY;
            let mut cur_cnt = 0u32;
            let mut bi = 0usize;
            while bi < QUAD_BVH64_SAH_BINS - 1 {
                if bin_count[bi] > 0 {
                    cur_box = cur_box.union(&bin_box[bi]);
                    cur_cnt += bin_count[bi];
                }
                left_box_store(&mut left_area[bi], cur_cnt, &cur_box);
                left_cnt[bi] = cur_cnt;
                bi += 1;
            }

            let mut right_area = [0.0f32; QUAD_BVH64_SAH_BINS - 1];
            let mut right_cnt = [0u32; QUAD_BVH64_SAH_BINS - 1];
            cur_box = Aabb3D::EMPTY;
            cur_cnt = 0;
            let mut ri = QUAD_BVH64_SAH_BINS - 1;
            while ri > 0 {
                if bin_count[ri] > 0 {
                    cur_box = cur_box.union(&bin_box[ri]);
                    cur_cnt += bin_count[ri];
                }
                let s_idx = ri - 1;
                left_box_store(&mut right_area[s_idx], cur_cnt, &cur_box);
                right_cnt[s_idx] = cur_cnt;
                ri -= 1;
            }

            let mut si = 0usize;
            while si < QUAD_BVH64_SAH_BINS - 1 {
                if left_cnt[si] > 0 && right_cnt[si] > 0 {
                    let cost = (left_cnt[si] as f32) * left_area[si]
                        + (right_cnt[si] as f32) * right_area[si];
                    if cost < best_cost {
                        best_cost = cost;
                        best_axis = axis;
                        best_split = si;
                        best_cmin = c_min[axis];
                        best_scale = scale;
                    }
                }
                si += 1;
            }
        }
        axis += 1;
    }

    let mut mid = if best_axis < 3 {
        let mut i = start;
        let mut j = start + count;
        while i < j {
            let p = prim_indices[i] as usize;
            let c = 0.5 * (aabbs[p].min[best_axis] + aabbs[p].max[best_axis]);
            let mut bin = ((c - best_cmin) * best_scale) as isize;
            if bin < 0 {
                bin = 0;
            } else if bin >= QUAD_BVH64_SAH_BINS as isize {
                bin = (QUAD_BVH64_SAH_BINS - 1) as isize;
            }
            if (bin as usize) <= best_split {
                i += 1;
            } else {
                j -= 1;
                prim_indices.swap(i, j);
            }
        }
        i
    } else {
        start + count / 2
    };

    if mid <= start || mid >= start + count {
        mid = start + count / 2;
    }

    let left_box = union_aabb_range(aabbs, &prim_indices[start..mid]);
    let right_box = union_aabb_range(aabbs, &prim_indices[mid..start + count]);
    (mid, left_box, right_box)
}

#[inline]
fn left_box_store(out_area: &mut f32, cnt: u32, box3: &Aabb3D) {
    *out_area = if cnt > 0 { box3.surface_area() } else { 0.0 };
}

#[inline]
fn union_aabb_range(aabbs: &[Aabb3D], range: &[u32]) -> Aabb3D {
    let mut u = Aabb3D::EMPTY;
    let mut i = 0usize;
    while i < range.len() {
        u = u.union(&aabbs[range[i] as usize]);
        i += 1;
    }
    u
}

/// Builds a 4-wide quantized `QuadBvh64` tree into caller-supplied slices using deterministic
/// 12-bin SAH partitioning with zero heap allocation. Returns the number of nodes written.
pub fn build_quad_bvh64_sah_into(
    aabbs: &[Aabb3D],
    nodes: &mut [QuadBvh64Node],
    prim_indices: &mut [u32],
) -> usize {
    let n = aabbs.len().min(prim_indices.len());
    if n == 0 || nodes.is_empty() {
        return 0;
    }
    let mut i = 0usize;
    while i < n {
        prim_indices[i] = i as u32;
        i += 1;
    }
    let root_aabb = union_aabb_range(aabbs, &prim_indices[..n]);
    let mut next_node = 0usize;
    let _ = build_quad_node_recursive(
        aabbs,
        prim_indices,
        0,
        n,
        root_aabb,
        nodes,
        &mut next_node,
        0,
    );
    next_node
}

#[allow(clippy::too_many_arguments)]
fn build_quad_node_recursive(
    aabbs: &[Aabb3D],
    prim_indices: &mut [u32],
    start: usize,
    count: usize,
    bounds: Aabb3D,
    nodes: &mut [QuadBvh64Node],
    next_node: &mut usize,
    depth: usize,
) -> u32 {
    if count == 0 {
        return QUAD_BVH64_EMPTY;
    }
    if *next_node >= nodes.len()
        || (count <= QUAD_BVH64_DEFAULT_LEAF_MAX && depth > 0)
        || depth >= 30
    {
        let leaf_cnt = count.min(127);
        return pack_quad_bvh64_leaf(start, leaf_cnt);
    }

    let node_idx = *next_node;
    *next_node += 1;
    nodes[node_idx] = QuadBvh64Node::default();

    // Expand up to 4 children top-down with 12-bin SAH.
    let mut slots: [(usize, usize, Aabb3D); 4] = [(0, 0, Aabb3D::EMPTY); 4];
    slots[0] = (start, count, bounds);
    let mut slot_count = 1usize;

    while slot_count < 4 {
        let mut best_slot = usize::MAX;
        let mut best_score = -1.0f32;
        let mut si = 0usize;
        while si < slot_count {
            let (_, cnt, ref bx) = slots[si];
            if cnt > 1 && (cnt > QUAD_BVH64_DEFAULT_LEAF_MAX || depth == 0) {
                let score = bx.surface_area() * (cnt as f32);
                if score > best_score {
                    best_score = score;
                    best_slot = si;
                }
            }
            si += 1;
        }
        if best_slot == usize::MAX {
            break;
        }
        let (s_start, s_cnt, _) = slots[best_slot];
        let (mid, l_box, r_box) = partition_sah_12bin(aabbs, prim_indices, s_start, s_cnt);
        let l_cnt = mid - s_start;
        let r_cnt = (s_start + s_cnt) - mid;
        slots[best_slot] = (s_start, l_cnt, l_box);
        slots[slot_count] = (mid, r_cnt, r_box);
        slot_count += 1;
    }

    let mut ci = 0usize;
    while ci < slot_count {
        let (c_start, c_cnt, c_box) = slots[ci];
        let child_tag = if c_cnt <= QUAD_BVH64_DEFAULT_LEAF_MAX || *next_node >= nodes.len() {
            pack_quad_bvh64_leaf(c_start, c_cnt.min(127))
        } else {
            build_quad_node_recursive(
                aabbs,
                prim_indices,
                c_start,
                c_cnt,
                c_box,
                nodes,
                next_node,
                depth + 1,
            )
        };
        nodes[node_idx].set_child_aabb(ci, &c_box, child_tag);
        ci += 1;
    }

    node_idx as u32
}

/// 4-wide SIMD ray slab test against [`QuadBvh64Node`]. Returns lane hit mask and entry `t` per lane.
#[inline]
pub fn simd_ray_aabb_4(
    node: &QuadBvh64Node,
    origin: [f32; 3],
    dir: [f32; 3],
    max_toi: f32,
) -> ([bool; 4], [f32; 4]) {
    let (min_x, min_y, min_z, max_x, max_y, max_z) = node.decode_child_bounds_simd();
    let mut t_enter = SimdF32x4::ZERO;
    let mut t_exit = SimdF32x4::splat(max_toi);

    let axis_pairs = [
        (origin[0], dir[0], min_x, max_x),
        (origin[1], dir[1], min_y, max_y),
        (origin[2], dir[2], min_z, max_z),
    ];

    let mut parallel_miss = [false; 4];
    let mut a = 0usize;
    while a < 3 {
        let (o_val, d_val, lo, hi) = axis_pairs[a];
        if d_val.abs() < 1e-8 {
            let lo_arr = lo.to_array();
            let hi_arr = hi.to_array();
            let mut lane = 0usize;
            while lane < 4 {
                if o_val < lo_arr[lane] || o_val > hi_arr[lane] {
                    parallel_miss[lane] = true;
                }
                lane += 1;
            }
        } else {
            let inv_d = SimdF32x4::splat(1.0 / d_val);
            let o_s = SimdF32x4::splat(o_val);
            let t0 = lo.sub(o_s).mul(inv_d);
            let t1 = hi.sub(o_s).mul(inv_d);
            let ax_min = t0.min(t1);
            let ax_max = t0.max(t1);
            t_enter = t_enter.max(ax_min);
            t_exit = t_exit.min(ax_max);
        }
        a += 1;
    }

    let enter_arr = t_enter.to_array();
    let exit_arr = t_exit.to_array();
    let mut hits = [false; 4];
    let mut lane = 0usize;
    while lane < 4 {
        let tag = node.child_or_prim[lane];
        hits[lane] = tag != QUAD_BVH64_EMPTY
            && !parallel_miss[lane]
            && enter_arr[lane] <= exit_arr[lane]
            && enter_arr[lane] <= max_toi
            && exit_arr[lane] >= 0.0;
        lane += 1;
    }
    (hits, enter_arr)
}

/// Traverses a `QuadBvh64Node` slice with 4-wide SIMD ray slab pruning (`HotZeroHeap`).
pub fn raycast_quad_bvh64_candidates(
    nodes: &[QuadBvh64Node],
    prim_indices: &[u32],
    origin: [f32; 3],
    dir: [f32; 3],
    max_toi: f32,
    out_prims: &mut [u32],
) -> usize {
    if nodes.is_empty() || out_prims.is_empty() {
        return 0;
    }
    let mut stack = [0u32; 128];
    let mut sp = 1usize;
    stack[0] = 0;
    let mut written = 0usize;

    while sp > 0 {
        sp -= 1;
        let node_idx = stack[sp] as usize;
        if node_idx >= nodes.len() {
            continue;
        }
        let node = &nodes[node_idx];
        let (hits, t_enter) = simd_ray_aabb_4(node, origin, dir, max_toi);

        // Sort active hits by ascending `t_enter` so closer branches are popped first.
        let mut order: [(usize, f32); 4] = [(0, 0.0); 4];
        let mut order_len = 0usize;
        let mut lane = 0usize;
        while lane < 4 {
            if hits[lane] {
                order[order_len] = (lane, t_enter[lane]);
                order_len += 1;
            }
            lane += 1;
        }
        let mut i = 1usize;
        while i < order_len {
            let key = order[i];
            let mut j = i;
            while j > 0 && order[j - 1].1 > key.1 {
                order[j] = order[j - 1];
                j -= 1;
            }
            order[j] = key;
            i += 1;
        }

        // Push in reverse order (farthest first) onto LIFO stack so nearest pops next.
        let mut idx_rev = order_len;
        while idx_rev > 0 {
            idx_rev -= 1;
            let lane = order[idx_rev].0;
            let tag = node.child_or_prim[lane];
            if let Some((first, count)) = unpack_quad_bvh64_leaf(tag) {
                let end = (first + count).min(prim_indices.len());
                let mut pi = first;
                while pi < end {
                    if written < out_prims.len() {
                        out_prims[written] = prim_indices[pi];
                        written += 1;
                    } else {
                        return written;
                    }
                    pi += 1;
                }
            } else if sp < stack.len() {
                stack[sp] = tag;
                sp += 1;
            }
        }
    }
    written
}

/// Traverses a `QuadBvh64Node` slice checking 4-wide SIMD AABB overlap (`HotZeroHeap`).
pub fn overlap_quad_bvh64_aabb(
    nodes: &[QuadBvh64Node],
    prim_indices: &[u32],
    query: &Aabb3D,
    out_prims: &mut [u32],
) -> usize {
    if nodes.is_empty() || out_prims.is_empty() {
        return 0;
    }
    let qmin_x = SimdF32x4::splat(query.min[0]);
    let qmin_y = SimdF32x4::splat(query.min[1]);
    let qmin_z = SimdF32x4::splat(query.min[2]);
    let qmax_x = SimdF32x4::splat(query.max[0]);
    let qmax_y = SimdF32x4::splat(query.max[1]);
    let qmax_z = SimdF32x4::splat(query.max[2]);

    let mut stack = [0u32; 128];
    let mut sp = 1usize;
    stack[0] = 0;
    let mut written = 0usize;

    while sp > 0 {
        sp -= 1;
        let node_idx = stack[sp] as usize;
        if node_idx >= nodes.len() {
            continue;
        }
        let node = &nodes[node_idx];
        let (min_x, min_y, min_z, max_x, max_y, max_z) = node.decode_child_bounds_simd();

        // Compute intersection depth `[min(qmax, max) - max(qmin, min)]` across 4 SIMD lanes.
        let ox = max_x.min(qmax_x).sub(min_x.max(qmin_x)).to_array();
        let oy = max_y.min(qmax_y).sub(min_y.max(qmin_y)).to_array();
        let oz = max_z.min(qmax_z).sub(min_z.max(qmin_z)).to_array();

        let mut lane = 0usize;
        while lane < 4 {
            let tag = node.child_or_prim[lane];
            if tag != QUAD_BVH64_EMPTY && ox[lane] >= 0.0 && oy[lane] >= 0.0 && oz[lane] >= 0.0 {
                if let Some((first, count)) = unpack_quad_bvh64_leaf(tag) {
                    let end = (first + count).min(prim_indices.len());
                    let mut pi = first;
                    while pi < end {
                        if written < out_prims.len() {
                            out_prims[written] = prim_indices[pi];
                            written += 1;
                        } else {
                            return written;
                        }
                        pi += 1;
                    }
                } else if sp < stack.len() {
                    stack[sp] = tag;
                    sp += 1;
                }
            }
            lane += 1;
        }
    }
    written
}

/// 4-triangle Structure-of-Arrays packet with precomputed face normals and cook-time
/// [`active_edge_mask`] bits preventing sliding snags on internal coplanar edges.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct TriangleBlockSoA4 {
    pub v0x: [f32; 4],
    pub v0y: [f32; 4],
    pub v0z: [f32; 4],
    pub v1x: [f32; 4],
    pub v1y: [f32; 4],
    pub v1z: [f32; 4],
    pub v2x: [f32; 4],
    pub v2y: [f32; 4],
    pub v2z: [f32; 4],
    pub nx: [f32; 4],
    pub ny: [f32; 4],
    pub nz: [f32; 4],
    pub tri_ids: [u32; 4],
    pub active_edge_mask: [u8; 4],
    pub count: u8,
    pub _pad: [u8; 3],
}

impl Default for TriangleBlockSoA4 {
    #[inline]
    fn default() -> Self {
        Self {
            v0x: [0.0; 4],
            v0y: [0.0; 4],
            v0z: [0.0; 4],
            v1x: [0.0; 4],
            v1y: [0.0; 4],
            v1z: [0.0; 4],
            v2x: [0.0; 4],
            v2y: [0.0; 4],
            v2z: [0.0; 4],
            nx: [0.0, 0.0, 0.0, 0.0],
            ny: [1.0, 1.0, 1.0, 1.0],
            nz: [0.0, 0.0, 0.0, 0.0],
            tri_ids: [u32::MAX; 4],
            active_edge_mask: [0; 4],
            count: 0,
            _pad: [0; 3],
        }
    }
}

/// Edge-adjacency scratch record used for zero-heap cooking in [`cook_triangle_blocks_soa4_into`].
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TriEdgeKey {
    pub v_lo: u32,
    pub v_hi: u32,
    pub tri_idx: u32,
    pub opp_vert: u32,
    pub local_edge: u8,
    pub _pad: [u8; 3],
}

/// Result of sliding-safe contact query between a sphere/capsule and a [`TriangleBlockSoA4`].
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TriangleBlockContact {
    pub tri_id: u32,
    pub normal: [f32; 3],
    pub penetration: f32,
    pub point_on_triangle: [f32; 3],
    pub edge_filtered: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TriVoronoiFeature {
    Face,
    Edge(u8),
    Vertex(u8),
}

/// Cooks indexed mesh triangles into [`TriangleBlockSoA4`] packets with zero heap allocation,
/// suppressing internal coplanar and concave edge bits when dihedral angle is at or below
/// `coplanar_angle_threshold_rad` (default heuristic ~`0.087` rad = 5 deg).
///
/// Caller supplies scratch buffers:
/// - `edge_scratch`: at least `triangles.len() * 3` elements,
/// - `tri_masks`: at least `triangles.len()` elements,
/// - `vert_active`: at least `positions.len()` elements,
/// - `out_blocks`: at least `(triangles.len() + 3) / 4` elements.
pub fn cook_triangle_blocks_soa4_into(
    positions: &[[f32; 3]],
    triangles: &[[u32; 3]],
    coplanar_angle_threshold_rad: f32,
    edge_scratch: &mut [TriEdgeKey],
    tri_masks: &mut [u8],
    vert_active: &mut [bool],
    out_blocks: &mut [TriangleBlockSoA4],
) -> usize {
    let t_len = triangles.len();
    if t_len == 0
        || edge_scratch.len() < t_len * 3
        || tri_masks.len() < t_len
        || vert_active.len() < positions.len()
        || out_blocks.is_empty()
    {
        return 0;
    }

    let thresh = coplanar_angle_threshold_rad.max(0.0);
    tri_masks[..t_len].fill(0);
    vert_active[..positions.len()].fill(false);

    // 1. Collect all half-edge keys.
    let mut e_count = 0usize;
    let mut ti = 0usize;
    while ti < t_len {
        let [i0, i1, i2] = triangles[ti];
        let pairs = [(i0, i1, i2, 0u8), (i1, i2, i0, 1u8), (i2, i0, i1, 2u8)];
        let mut ei = 0usize;
        while ei < 3 {
            let (a, b, opp, le) = pairs[ei];
            edge_scratch[e_count] = TriEdgeKey {
                v_lo: a.min(b),
                v_hi: a.max(b),
                tri_idx: ti as u32,
                opp_vert: opp,
                local_edge: le,
                _pad: [0; 3],
            };
            e_count += 1;
            ei += 1;
        }
        ti += 1;
    }

    edge_scratch[..e_count].sort_unstable_by_key(|k| (k.v_lo, k.v_hi, k.tri_idx, k.local_edge));

    // 2. Scan identical-edge runs and set active bits using dihedral angles + convexity.
    let mut r_start = 0usize;
    while r_start < e_count {
        let key_lo = edge_scratch[r_start].v_lo;
        let key_hi = edge_scratch[r_start].v_hi;
        let mut r_end = r_start + 1;
        while r_end < e_count
            && edge_scratch[r_end].v_lo == key_lo
            && edge_scratch[r_end].v_hi == key_hi
        {
            r_end += 1;
        }
        let run_len = r_end - r_start;

        if run_len == 1 {
            let k0 = edge_scratch[r_start];
            tri_masks[k0.tri_idx as usize] |= 1u8 << k0.local_edge;
            if (key_lo as usize) < vert_active.len() {
                vert_active[key_lo as usize] = true;
            }
            if (key_hi as usize) < vert_active.len() {
                vert_active[key_hi as usize] = true;
            }
        } else if run_len == 2 {
            let k0 = edge_scratch[r_start];
            let k1 = edge_scratch[r_start + 1];
            let n0 = tri_face_normal(positions, triangles[k0.tri_idx as usize]);
            let n1 = tri_face_normal(positions, triangles[k1.tri_idx as usize]);
            let cos_ang = dot3(n0, n1).clamp(-1.0, 1.0);
            let ang = cos_ang.acos();
            let p_edge = positions.get(key_lo as usize).copied().unwrap_or([0.0; 3]);
            let p_opp1 = positions
                .get(k1.opp_vert as usize)
                .copied()
                .unwrap_or([0.0; 3]);
            // Opposite vertex below neighbor plane indicates convex ridge/cliff (not concave valley).
            let signed_h = dot3(sub3(p_opp1, p_edge), n0);
            let is_convex = signed_h < -1e-5;
            if is_convex && ang > thresh {
                tri_masks[k0.tri_idx as usize] |= 1u8 << k0.local_edge;
                tri_masks[k1.tri_idx as usize] |= 1u8 << k1.local_edge;
                if (key_lo as usize) < vert_active.len() {
                    vert_active[key_lo as usize] = true;
                }
                if (key_hi as usize) < vert_active.len() {
                    vert_active[key_hi as usize] = true;
                }
            }
        } else {
            let mut ri = r_start;
            while ri < r_end {
                let kr = edge_scratch[ri];
                tri_masks[kr.tri_idx as usize] |= 1u8 << kr.local_edge;
                ri += 1;
            }
            if (key_lo as usize) < vert_active.len() {
                vert_active[key_lo as usize] = true;
            }
            if (key_hi as usize) < vert_active.len() {
                vert_active[key_hi as usize] = true;
            }
        }

        r_start = r_end;
    }

    // 3. Propagate vertex activity bits and pack into TriangleBlockSoA4.
    let block_count = ((t_len + 3) / 4).min(out_blocks.len());
    let mut bi = 0usize;
    while bi < block_count {
        let mut blk = TriangleBlockSoA4::default();
        let base_t = bi * 4;
        let lane_max = (t_len - base_t).min(4);
        blk.count = lane_max as u8;
        let mut lane = 0usize;
        while lane < lane_max {
            let tid = base_t + lane;
            let [i0, i1, i2] = triangles[tid];
            let p0 = positions.get(i0 as usize).copied().unwrap_or([0.0; 3]);
            let p1 = positions.get(i1 as usize).copied().unwrap_or([0.0; 3]);
            let p2 = positions.get(i2 as usize).copied().unwrap_or([0.0; 3]);
            let n = tri_face_normal(positions, [i0, i1, i2]);

            let mut mask = tri_masks[tid] & 0b0000_0111;
            if vert_active.get(i0 as usize).copied().unwrap_or(true) {
                mask |= TRI_VERT0_ACTIVE;
            }
            if vert_active.get(i1 as usize).copied().unwrap_or(true) {
                mask |= TRI_VERT1_ACTIVE;
            }
            if vert_active.get(i2 as usize).copied().unwrap_or(true) {
                mask |= TRI_VERT2_ACTIVE;
            }

            blk.v0x[lane] = p0[0];
            blk.v0y[lane] = p0[1];
            blk.v0z[lane] = p0[2];
            blk.v1x[lane] = p1[0];
            blk.v1y[lane] = p1[1];
            blk.v1z[lane] = p1[2];
            blk.v2x[lane] = p2[0];
            blk.v2y[lane] = p2[1];
            blk.v2z[lane] = p2[2];
            blk.nx[lane] = n[0];
            blk.ny[lane] = n[1];
            blk.nz[lane] = n[2];
            blk.tri_ids[lane] = tid as u32;
            blk.active_edge_mask[lane] = mask;
            lane += 1;
        }
        out_blocks[bi] = blk;
        bi += 1;
    }

    block_count
}

/// Computes `Aabb3D` enclosing triangle `lane` inside a [`TriangleBlockSoA4`].
#[inline]
pub fn triangle_aabb_in_block(block: &TriangleBlockSoA4, lane: usize) -> Aabb3D {
    let min_x = block.v0x[lane].min(block.v1x[lane]).min(block.v2x[lane]);
    let min_y = block.v0y[lane].min(block.v1y[lane]).min(block.v2y[lane]);
    let min_z = block.v0z[lane].min(block.v1z[lane]).min(block.v2z[lane]);
    let max_x = block.v0x[lane].max(block.v1x[lane]).max(block.v2x[lane]);
    let max_y = block.v0y[lane].max(block.v1y[lane]).max(block.v2y[lane]);
    let max_z = block.v0z[lane].max(block.v1z[lane]).max(block.v2z[lane]);
    Aabb3D::new([min_x, min_y, min_z], [max_x, max_y, max_z])
}

/// Computes `Aabb3D` enclosing all active triangles in a [`TriangleBlockSoA4`].
#[inline]
pub fn triangle_block_aabb(block: &TriangleBlockSoA4) -> Aabb3D {
    let n = (block.count as usize).min(4);
    let mut out = Aabb3D::EMPTY;
    let mut lane = 0usize;
    while lane < n {
        out = out.union(&triangle_aabb_in_block(block, lane));
        lane += 1;
    }
    out
}

/// Zero-heap 4-wide SIMD AABB overlap visitor invoking `on_prim` for every overlapping leaf primitive.
pub fn visit_quad_bvh64_aabb<F: FnMut(u32)>(
    nodes: &[QuadBvh64Node],
    prim_indices: &[u32],
    query: &Aabb3D,
    mut on_prim: F,
) {
    if nodes.is_empty() || prim_indices.is_empty() {
        return;
    }
    let qmin_x = SimdF32x4::splat(query.min[0]);
    let qmin_y = SimdF32x4::splat(query.min[1]);
    let qmin_z = SimdF32x4::splat(query.min[2]);
    let qmax_x = SimdF32x4::splat(query.max[0]);
    let qmax_y = SimdF32x4::splat(query.max[1]);
    let qmax_z = SimdF32x4::splat(query.max[2]);

    let mut stack = [0u32; 128];
    let mut sp = 1usize;
    stack[0] = 0;

    while sp > 0 {
        sp -= 1;
        let node_idx = stack[sp] as usize;
        if node_idx >= nodes.len() {
            continue;
        }
        let node = &nodes[node_idx];
        let (min_x, min_y, min_z, max_x, max_y, max_z) = node.decode_child_bounds_simd();
        let ox = max_x.min(qmax_x).sub(min_x.max(qmin_x)).to_array();
        let oy = max_y.min(qmax_y).sub(min_y.max(qmin_y)).to_array();
        let oz = max_z.min(qmax_z).sub(min_z.max(qmin_z)).to_array();

        let mut lane = 0usize;
        while lane < 4 {
            let tag = node.child_or_prim[lane];
            if tag != QUAD_BVH64_EMPTY && ox[lane] >= 0.0 && oy[lane] >= 0.0 && oz[lane] >= 0.0 {
                if let Some((first, count)) = unpack_quad_bvh64_leaf(tag) {
                    let end = (first + count).min(prim_indices.len());
                    let mut pi = first;
                    while pi < end {
                        on_prim(prim_indices[pi]);
                        pi += 1;
                    }
                } else if sp < stack.len() {
                    stack[sp] = tag;
                    sp += 1;
                }
            }
            lane += 1;
        }
    }
}

/// Front-to-back 4-wide SIMD raycast across [`QuadBvh64Node`]s indexing [`TriangleBlockSoA4`] packets.
pub fn raycast_quad_bvh64_blocks(
    nodes: &[QuadBvh64Node],
    prim_indices: &[u32],
    blocks: &[TriangleBlockSoA4],
    origin: [f32; 3],
    dir: [f32; 3],
    max_toi: f32,
) -> Option<(u32, f32, [f32; 3])> {
    if nodes.is_empty()
        || prim_indices.is_empty()
        || blocks.is_empty()
        || !max_toi.is_finite()
        || max_toi < 0.0
    {
        return None;
    }
    let mut stack = [(0u32, 0.0f32); 128];
    let mut sp = 1usize;
    let mut best_toi = max_toi;
    let mut best_hit: Option<(u32, f32, [f32; 3])> = None;

    while sp > 0 {
        sp -= 1;
        let (node_u32, node_enter) = stack[sp];
        let node_idx = node_u32 as usize;
        if node_enter > best_toi || node_idx >= nodes.len() {
            continue;
        }
        let node = &nodes[node_idx];
        let (hits, t_enter) = simd_ray_aabb_4(node, origin, dir, best_toi);

        let mut order: [(usize, f32); 4] = [(0, 0.0); 4];
        let mut order_len = 0usize;
        let mut lane = 0usize;
        while lane < 4 {
            if hits[lane] {
                order[order_len] = (lane, t_enter[lane]);
                order_len += 1;
            }
            lane += 1;
        }
        let mut i = 1usize;
        while i < order_len {
            let key = order[i];
            let mut j = i;
            while j > 0 && order[j - 1].1 > key.1 {
                order[j] = order[j - 1];
                j -= 1;
            }
            order[j] = key;
            i += 1;
        }

        let mut oi = 0usize;
        while oi < order_len {
            let (ln, te) = order[oi];
            if te <= best_toi {
                if let Some((first, count)) = unpack_quad_bvh64_leaf(node.child_or_prim[ln]) {
                    let end = (first + count).min(prim_indices.len());
                    let mut pi = first;
                    while pi < end {
                        let bi = prim_indices[pi] as usize;
                        if let Some(blk) = blocks.get(bi) {
                            if let Some((tid, t, n)) =
                                raycast_triangle_block_soa4(blk, origin, dir, best_toi)
                            {
                                best_toi = t;
                                best_hit = Some((tid, t, n));
                            }
                        }
                        pi += 1;
                    }
                }
            }
            oi += 1;
        }

        let mut idx_rev = order_len;
        while idx_rev > 0 {
            idx_rev -= 1;
            let (ln, te) = order[idx_rev];
            let tag = node.child_or_prim[ln];
            if te <= best_toi && unpack_quad_bvh64_leaf(tag).is_none() && sp < stack.len() {
                stack[sp] = (tag, te);
                sp += 1;
            }
        }
    }

    best_hit
}

/// 4-wide SIMD Möller-Trumbore ray intersection across all active triangles in a [`TriangleBlockSoA4`].
pub fn raycast_triangle_block_soa4(
    block: &TriangleBlockSoA4,
    origin: [f32; 3],
    dir: [f32; 3],
    max_toi: f32,
) -> Option<(u32, f32, [f32; 3])> {
    let n_lanes = (block.count as usize).min(4);
    if n_lanes == 0 {
        return None;
    }
    let ox = SimdF32x4::splat(origin[0]);
    let oy = SimdF32x4::splat(origin[1]);
    let oz = SimdF32x4::splat(origin[2]);
    let dx = SimdF32x4::splat(dir[0]);
    let dy = SimdF32x4::splat(dir[1]);
    let dz = SimdF32x4::splat(dir[2]);

    let v0x = SimdF32x4::from_array(block.v0x);
    let v0y = SimdF32x4::from_array(block.v0y);
    let v0z = SimdF32x4::from_array(block.v0z);
    let e1x = SimdF32x4::from_array(block.v1x).sub(v0x);
    let e1y = SimdF32x4::from_array(block.v1y).sub(v0y);
    let e1z = SimdF32x4::from_array(block.v1z).sub(v0z);
    let e2x = SimdF32x4::from_array(block.v2x).sub(v0x);
    let e2y = SimdF32x4::from_array(block.v2y).sub(v0y);
    let e2z = SimdF32x4::from_array(block.v2z).sub(v0z);

    // h = dir x e2
    let hx = dy.mul(e2z).sub(dz.mul(e2y));
    let hy = dz.mul(e2x).sub(dx.mul(e2z));
    let hz = dx.mul(e2y).sub(dy.mul(e2x));
    let a = e1x.mul(hx).add(e1y.mul(hy)).add(e1z.mul(hz)).to_array();

    let sx = ox.sub(v0x);
    let sy = oy.sub(v0y);
    let sz = oz.sub(v0z);
    let u_num = sx.mul(hx).add(sy.mul(hy)).add(sz.mul(hz)).to_array();

    // q = s x e1
    let qx = sy.mul(e1z).sub(sz.mul(e1y));
    let qy = sz.mul(e1x).sub(sx.mul(e1z));
    let qz = sx.mul(e1y).sub(sy.mul(e1x));
    let v_num = dx.mul(qx).add(dy.mul(qy)).add(dz.mul(qz)).to_array();
    let t_num = e2x.mul(qx).add(e2y.mul(qy)).add(e2z.mul(qz)).to_array();

    let mut best_t = max_toi;
    let mut best_hit: Option<(u32, f32, [f32; 3])> = None;

    let mut lane = 0usize;
    while lane < n_lanes {
        let det = a[lane];
        if det.abs() > 1e-7 {
            let f = 1.0 / det;
            let u = f * u_num[lane];
            if (0.0..=1.0).contains(&u) {
                let v = f * v_num[lane];
                if v >= 0.0 && u + v <= 1.0 {
                    let t = f * t_num[lane];
                    if t >= 0.0 && t <= best_t {
                        best_t = t;
                        let mut n = [block.nx[lane], block.ny[lane], block.nz[lane]];
                        if dot3(n, dir) > 0.0 {
                            n = [-n[0], -n[1], -n[2]];
                        }
                        best_hit = Some((block.tri_ids[lane], t, n));
                    }
                }
            }
        }
        lane += 1;
    }

    best_hit
}

/// Evaluates deepest sphere-vs-[`TriangleBlockSoA4`] contact with active-edge filtering.
///
/// When the closest Voronoi point lies on an **inactive** internal edge/vertex (`mask` bit == 0),
/// the returned contact normal is strictly locked to the triangle's outward face normal so a
/// body sliding across coplanar tessellated triangles experiences zero tangential edge snagging.
pub fn collide_sphere_triangle_block(
    block: &TriangleBlockSoA4,
    center: [f32; 3],
    radius: f32,
) -> Option<TriangleBlockContact> {
    let n_lanes = (block.count as usize).min(4);
    let mut best: Option<TriangleBlockContact> = None;
    let r2 = radius * radius;

    let mut lane = 0usize;
    while lane < n_lanes {
        let a = [block.v0x[lane], block.v0y[lane], block.v0z[lane]];
        let b = [block.v1x[lane], block.v1y[lane], block.v1z[lane]];
        let c = [block.v2x[lane], block.v2y[lane], block.v2z[lane]];
        let face_n = [block.nx[lane], block.ny[lane], block.nz[lane]];
        let mask = block.active_edge_mask[lane];

        let (q, feat) = closest_point_on_triangle_with_feature(center, a, b, c);
        let diff = sub3(center, q);
        let d2 = dot3(diff, diff);
        if d2 < r2 {
            let feature_active = match feat {
                TriVoronoiFeature::Face => false,
                TriVoronoiFeature::Edge(e) => (mask & (1u8 << e)) != 0,
                TriVoronoiFeature::Vertex(v) => (mask & (1u8 << (3 + v))) != 0,
            };

            let contact_opt = if feature_active {
                let d = d2.sqrt();
                let n = if d > 1e-6 {
                    [diff[0] / d, diff[1] / d, diff[2] / d]
                } else {
                    face_n
                };
                let pen = radius - d;
                if pen > 0.0 {
                    Some(TriangleBlockContact {
                        tri_id: block.tri_ids[lane],
                        normal: n,
                        penetration: pen,
                        point_on_triangle: q,
                        edge_filtered: false,
                    })
                } else {
                    None
                }
            } else {
                // Suppress inactive internal edge/vertex slope: project along smooth face normal.
                let signed_plane_dist = dot3(sub3(center, a), face_n);
                let pen = radius - signed_plane_dist;
                if pen > 0.0 && signed_plane_dist > -radius {
                    Some(TriangleBlockContact {
                        tri_id: block.tri_ids[lane],
                        normal: face_n,
                        penetration: pen,
                        point_on_triangle: q,
                        edge_filtered: feat != TriVoronoiFeature::Face,
                    })
                } else {
                    None
                }
            };

            if let Some(cand) = contact_opt {
                if best
                    .map(|prev| cand.penetration > prev.penetration)
                    .unwrap_or(true)
                {
                    best = Some(cand);
                }
            }
        }
        lane += 1;
    }
    best
}

/// Evaluates deepest vertical capsule-vs-[`TriangleBlockSoA4`] contact in world space with
/// active-edge filtering.
pub fn collide_capsule_triangle_block(
    block: &TriangleBlockSoA4,
    capsule_motor: &Motor,
    radius: f32,
    half_height: f32,
) -> Option<TriangleBlockContact> {
    let seg_a = capsule_motor.transform_point([0.0, -half_height, 0.0]);
    let seg_b = capsule_motor.transform_point([0.0, half_height, 0.0]);
    collide_segment_capsule_triangle_block(block, seg_a, seg_b, radius)
}

/// Evaluates deepest arbitrary capsule segment `[seg_a, seg_b]` vs [`TriangleBlockSoA4`] contact
/// with active-edge filtering.
pub fn collide_segment_capsule_triangle_block(
    block: &TriangleBlockSoA4,
    seg_a: [f32; 3],
    seg_b: [f32; 3],
    radius: f32,
) -> Option<TriangleBlockContact> {
    let n_lanes = (block.count as usize).min(4);
    let mut best: Option<TriangleBlockContact> = None;

    let mut lane = 0usize;
    while lane < n_lanes {
        let a = [block.v0x[lane], block.v0y[lane], block.v0z[lane]];
        let b = [block.v1x[lane], block.v1y[lane], block.v1z[lane]];
        let c = [block.v2x[lane], block.v2y[lane], block.v2z[lane]];
        let face_n = [block.nx[lane], block.ny[lane], block.nz[lane]];
        let mask = block.active_edge_mask[lane];

        // Pick closest capsule axis point against triangle plane & vertices/edges.
        let (seg_pt, tri_pt, feat) = closest_segment_to_triangle(seg_a, seg_b, a, b, c, face_n);
        let diff = sub3(seg_pt, tri_pt);
        let d2 = dot3(diff, diff);
        if d2 < radius * radius {
            let feature_active = match feat {
                TriVoronoiFeature::Face => false,
                TriVoronoiFeature::Edge(e) => (mask & (1u8 << e)) != 0,
                TriVoronoiFeature::Vertex(v) => (mask & (1u8 << (3 + v))) != 0,
            };

            let contact_opt = if feature_active {
                let d = d2.sqrt();
                let n = if d > 1e-6 {
                    [diff[0] / d, diff[1] / d, diff[2] / d]
                } else {
                    face_n
                };
                let pen = radius - d;
                if pen > 0.0 {
                    Some(TriangleBlockContact {
                        tri_id: block.tri_ids[lane],
                        normal: n,
                        penetration: pen,
                        point_on_triangle: tri_pt,
                        edge_filtered: false,
                    })
                } else {
                    None
                }
            } else {
                let plane_dist = dot3(diff, face_n);
                let pen = radius - plane_dist;
                if pen > 0.0 && plane_dist > -radius {
                    Some(TriangleBlockContact {
                        tri_id: block.tri_ids[lane],
                        normal: face_n,
                        penetration: pen,
                        point_on_triangle: tri_pt,
                        edge_filtered: feat != TriVoronoiFeature::Face,
                    })
                } else {
                    None
                }
            };

            if let Some(cand) = contact_opt {
                if best
                    .map(|prev| cand.penetration > prev.penetration)
                    .unwrap_or(true)
                {
                    best = Some(cand);
                }
            }
        }
        lane += 1;
    }

    best
}

pub(crate) fn closest_segment_to_triangle(
    seg_a: [f32; 3],
    seg_b: [f32; 3],
    a: [f32; 3],
    b: [f32; 3],
    c: [f32; 3],
    face_n: [f32; 3],
) -> ([f32; 3], [f32; 3], TriVoronoiFeature) {
    // Evaluate endpoints, plane intersection, and segment-vs-edge closest pairs.
    let mut best_seg = seg_a;
    let (mut best_tri, mut best_feat) = closest_point_on_triangle_with_feature(seg_a, a, b, c);
    let mut best_d2 = len_sq3(sub3(best_seg, best_tri));

    let (tb, fb) = closest_point_on_triangle_with_feature(seg_b, a, b, c);
    let d2_b = len_sq3(sub3(seg_b, tb));
    if d2_b < best_d2 {
        best_d2 = d2_b;
        best_seg = seg_b;
        best_tri = tb;
        best_feat = fb;
    }

    // Ray-plane intersection of segment onto triangle plane.
    let da = dot3(sub3(seg_a, a), face_n);
    let db = dot3(sub3(seg_b, a), face_n);
    if (da - db).abs() > 1e-7 {
        let t = (da / (da - db)).clamp(0.0, 1.0);
        let p_mid = [
            seg_a[0] + (seg_b[0] - seg_a[0]) * t,
            seg_a[1] + (seg_b[1] - seg_a[1]) * t,
            seg_a[2] + (seg_b[2] - seg_a[2]) * t,
        ];
        let (tm, fm) = closest_point_on_triangle_with_feature(p_mid, a, b, c);
        let d2_m = len_sq3(sub3(p_mid, tm));
        if d2_m < best_d2 {
            best_d2 = d2_m;
            best_seg = p_mid;
            best_tri = tm;
            best_feat = fm;
        }
    }

    // Check segment vs each of the 3 triangle edges.
    let edges = [(a, b, 0u8), (b, c, 1u8), (c, a, 2u8)];
    let mut ei = 0usize;
    while ei < 3 {
        let (p0, p1, e_id) = edges[ei];
        let (ps, pe) = closest_points_segment_segment(seg_a, seg_b, p0, p1);
        let d2 = len_sq3(sub3(ps, pe));
        if d2 < best_d2 {
            best_d2 = d2;
            best_seg = ps;
            best_tri = pe;
            best_feat = TriVoronoiFeature::Edge(e_id);
        }
        ei += 1;
    }

    (best_seg, best_tri, best_feat)
}

#[inline]
pub(crate) fn closest_point_on_triangle_with_feature(
    p: [f32; 3],
    a: [f32; 3],
    b: [f32; 3],
    c: [f32; 3],
) -> ([f32; 3], TriVoronoiFeature) {
    let ab = sub3(b, a);
    let ac = sub3(c, a);
    let ap = sub3(p, a);

    let d1 = dot3(ab, ap);
    let d2 = dot3(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return (a, TriVoronoiFeature::Vertex(0));
    }

    let bp = sub3(p, b);
    let d3 = dot3(ab, bp);
    let d4 = dot3(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return (b, TriVoronoiFeature::Vertex(1));
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3).max(1e-12);
        return (
            [a[0] + v * ab[0], a[1] + v * ab[1], a[2] + v * ab[2]],
            TriVoronoiFeature::Edge(0),
        );
    }

    let cp = sub3(p, c);
    let d5 = dot3(ab, cp);
    let d6 = dot3(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return (c, TriVoronoiFeature::Vertex(2));
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6).max(1e-12);
        return (
            [a[0] + w * ac[0], a[1] + w * ac[1], a[2] + w * ac[2]],
            TriVoronoiFeature::Edge(2),
        );
    }

    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6)).max(1e-12);
        let bc = sub3(c, b);
        return (
            [b[0] + w * bc[0], b[1] + w * bc[1], b[2] + w * bc[2]],
            TriVoronoiFeature::Edge(1),
        );
    }

    let denom = 1.0 / (va + vb + vc).max(1e-12);
    let v = vb * denom;
    let w = vc * denom;
    (
        [
            a[0] + ab[0] * v + ac[0] * w,
            a[1] + ab[1] * v + ac[1] * w,
            a[2] + ab[2] * v + ac[2] * w,
        ],
        TriVoronoiFeature::Face,
    )
}

#[inline]
fn closest_points_segment_segment(
    p1: [f32; 3],
    q1: [f32; 3],
    p2: [f32; 3],
    q2: [f32; 3],
) -> ([f32; 3], [f32; 3]) {
    let d1 = sub3(q1, p1);
    let d2 = sub3(q2, p2);
    let r = sub3(p1, p2);
    let a = dot3(d1, d1);
    let e = dot3(d2, d2);
    let f = dot3(d2, r);

    let (s, t) = if a <= 1e-10 && e <= 1e-10 {
        (0.0, 0.0)
    } else if a <= 1e-10 {
        (0.0, (f / e).clamp(0.0, 1.0))
    } else {
        let c = dot3(d1, r);
        if e <= 1e-10 {
            ((-c / a).clamp(0.0, 1.0), 0.0)
        } else {
            let b = dot3(d1, d2);
            let denom = a * e - b * b;
            let mut s_val = if denom != 0.0 {
                ((b * f - c * e) / denom).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let mut t_val = (b * s_val + f) / e;
            if t_val < 0.0 {
                t_val = 0.0;
                s_val = (-c / a).clamp(0.0, 1.0);
            } else if t_val > 1.0 {
                t_val = 1.0;
                s_val = ((b - c) / a).clamp(0.0, 1.0);
            }
            (s_val, t_val)
        }
    };

    (
        [p1[0] + d1[0] * s, p1[1] + d1[1] * s, p1[2] + d1[2] * s],
        [p2[0] + d2[0] * t, p2[1] + d2[1] * t, p2[2] + d2[2] * t],
    )
}

#[inline]
fn tri_face_normal(positions: &[[f32; 3]], tri: [u32; 3]) -> [f32; 3] {
    let p0 = positions.get(tri[0] as usize).copied().unwrap_or([0.0; 3]);
    let p1 = positions.get(tri[1] as usize).copied().unwrap_or([0.0; 3]);
    let p2 = positions.get(tri[2] as usize).copied().unwrap_or([0.0; 3]);
    let n = cross3(sub3(p1, p0), sub3(p2, p0));
    let l = len_sq3(n).sqrt();
    if l < 1e-8 {
        [0.0, 1.0, 0.0]
    } else {
        [n[0] / l, n[1] / l, n[2] / l]
    }
}

#[inline]
fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn len_sq3(v: [f32; 3]) -> f32 {
    dot3(v, v)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quad_bvh64_node_size_and_conservative_f16_containment() {
        assert_eq!(core::mem::size_of::<QuadBvh64Node>(), 64);
        assert_eq!(core::mem::align_of::<QuadBvh64Node>(), 64);

        let exact_samples = [
            0.0f32, 1e-7, -1e-7, 0.1234567, -0.1234567, 1.000122, -3.1415927, 1024.37, -1024.37,
            65503.9, 100_000.0, -100_000.0,
        ];
        for &lo in &exact_samples {
            for &hi in &exact_samples {
                if lo <= hi {
                    let aabb = Aabb3D::new([lo, lo, lo], [hi, hi, hi]);
                    let mut node = QuadBvh64Node::default();
                    node.set_child_aabb(0, &aabb, pack_quad_bvh64_leaf(0, 1));
                    let decoded = node.child_aabb(0);
                    assert!(
                        decoded.contains_aabb(&aabb),
                        "f16 AABB {decoded:?} failed to enclose f32 {aabb:?}"
                    );
                }
            }
        }

        let boxes = [
            Aabb3D::new([-2.33, -0.5, -1.11], [-1.21, 0.77, 0.43]),
            Aabb3D::new([0.13, 0.05, 0.02], [1.47, 1.89, 1.33]),
            Aabb3D::new([3.07, -1.03, 2.11], [4.99, 2.01, 3.77]),
            Aabb3D::new([-5.12, 1.15, -4.08], [-3.01, 2.95, -2.04]),
            Aabb3D::new([6.25, -2.5, -3.5], [7.88, -0.25, -1.125]),
            Aabb3D::new([10.0, 0.0, 0.0], [11.5, 1.5, 1.5]),
        ];
        let mut qbvh = QuadBvh64::<32, 32>::new();
        let node_count = qbvh.build_sah(&boxes);
        assert!(node_count >= 1);

        let mut hits = [u32::MAX; 8];
        let hit_cnt = qbvh.query_ray_candidates([0.5, 0.5, -5.0], [0.0, 0.0, 1.0], 20.0, &mut hits);
        assert!(hit_cnt >= 1);
        assert!(hits[..hit_cnt].contains(&1));
    }

    #[test]
    fn triangle_block_soa4_suppresses_coplanar_edge_snags_and_catches_cliff_edges() {
        // Two coplanar floor triangles at y=0 plus a true 90-deg cliff drop edge at x=2:
        // v0=(0,0,0), v1=(2,0,0), v2=(2,0,2), v3=(0,0,2), v4=(2,-2,0), v5=(2,-2,2)
        let positions = [
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [2.0, 0.0, 2.0],
            [0.0, 0.0, 2.0],
            [2.0, -2.0, 0.0],
            [2.0, -2.0, 2.0],
        ];
        // T0: (0,3,2), T1: (0,2,1) share internal diagonal (0,2);
        // T1 edge (1,2) meets vertical cliff wall T2=(1,2,4) & T3=(2,5,4) at 90 deg convex angle.
        let triangles = [[0u32, 3, 2], [0u32, 2, 1], [1u32, 2, 4], [2u32, 5, 4]];
        let mut edge_scratch = [TriEdgeKey::default(); 12];
        let mut tri_masks = [0u8; 4];
        let mut vert_active = [false; 6];
        let mut blocks = [TriangleBlockSoA4::default(); 2];
        let block_cnt = cook_triangle_blocks_soa4_into(
            &positions,
            &triangles,
            0.087,
            &mut edge_scratch,
            &mut tri_masks,
            &mut vert_active,
            &mut blocks,
        );
        assert_eq!(block_cnt, 1);

        let blk = blocks[0];
        // Internal coplanar diagonal edge (0,2) must be suppressed on both T0 (edge 2) and T1 (edge 0).
        assert_eq!(blk.active_edge_mask[0] & TRI_EDGE2_ACTIVE, 0);
        assert_eq!(blk.active_edge_mask[1] & TRI_EDGE0_ACTIVE, 0);
        // True convex 90-deg cliff edge (1,2) on T1 (edge 1) and T2 (edge 0) must be active!
        assert_ne!(blk.active_edge_mask[1] & TRI_EDGE1_ACTIVE, 0);
        assert_ne!(blk.active_edge_mask[2] & TRI_EDGE0_ACTIVE, 0);

        // Sliding sphere crossing directly over the internal coplanar diagonal (1.0, 0.49, 1.0):
        // normal must stay strictly vertical [0, 1, 0] with zero horizontal X/Z snag force.
        let slide_hit = collide_sphere_triangle_block(&blk, [1.0, 0.49, 1.0], 0.5).unwrap();
        assert!(
            slide_hit.normal[0].abs() < 1e-6 && slide_hit.normal[2].abs() < 1e-6,
            "coplanar diagonal snag leaked horizontal normal {:?}",
            slide_hit.normal
        );
        assert!((slide_hit.normal[1] - 1.0).abs() < 1e-5);

        // Sphere contacting outside the true cliff lip at x=2.2, y=0.3, z=1.0 catches active cliff edge.
        let cliff_hit = collide_sphere_triangle_block(&blk, [2.2, 0.3, 1.0], 0.5).unwrap();
        assert!(!cliff_hit.edge_filtered);
        assert!(cliff_hit.normal[0] > 0.3);
    }
}
