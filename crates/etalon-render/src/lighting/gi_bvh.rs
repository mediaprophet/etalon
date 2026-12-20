//! Scalable GI quality ladder & SAH-binned GPU Scene Triangle BVH builder for WP-SOTA-15.
//!
//! Copyright (c) 2026 Timothy Charles Holborn — CC BY-NC-ND 4.0.

use bytemuck::{Pod, Zeroable};

/// Hardware-scaled Global Illumination and Reflections quality ladder (WP-SOTA-15).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum GiQualityTier {
    /// Split-sum cubemap IBL + GTAO bent normals only (lowest overhead, H0/H1 compatible).
    #[default]
    H0H1IblOnly = 0,
    /// Real 3D DDGI octahedral irradiance + Chebyshev visibility probe volume + Hi-Z SSR (H2/H3).
    H2H3DdgiSsr = 1,
    /// Real 3D DDGI + GPU BVH compute RT Reflections, RT Soft Shadows & RT Surfel GI (H4/H5).
    H4H5RtSurfelBvh = 2,
    /// Hardware `EXPERIMENTAL_RAY_QUERY` RT Reflections, RT Soft Shadows & RT Surfel GI when
    /// supported on the adapter, transparently falling back to deterministic `H4H5RtSurfelBvh`.
    H4H5HardwareRayQuery = 3,
}

impl GiQualityTier {
    pub const fn label(self) -> &'static str {
        match self {
            Self::H0H1IblOnly => "H0_H1_ibl_only",
            Self::H2H3DdgiSsr => "H2_H3_ddgi_ssr",
            Self::H4H5RtSurfelBvh => "H4_H5_rt_surfel_bvh",
            Self::H4H5HardwareRayQuery => "H4_H5_hardware_ray_query",
        }
    }

    pub const fn uses_ddgi(self) -> bool {
        !matches!(self, Self::H0H1IblOnly)
    }

    pub const fn uses_ssr(self) -> bool {
        matches!(self, Self::H2H3DdgiSsr)
    }

    pub const fn uses_rt_gi(self) -> bool {
        matches!(self, Self::H4H5RtSurfelBvh | Self::H4H5HardwareRayQuery)
    }
}

/// 96-byte GPU scene triangle payload for DDGI probe ray-tracing and RT Reflections/Surfel GI.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct SceneBvhTriGpu {
    /// `xyz = v0` (world space), `w = metallic`.
    pub v0_metallic: [f32; 4],
    /// `xyz = v1 - v0` (edge 1), `w = roughness`.
    pub e1_roughness: [f32; 4],
    /// `xyz = v2 - v0` (edge 2), `w = ior`.
    pub e2_ior: [f32; 4],
    /// `xyz = geometric unit normal`, `w = double_sided` (`1.0` if double-sided else `0.0`).
    pub normal_flags: [f32; 4],
    /// `rgb = linear base albedo`, `a = alpha`.
    pub albedo_alpha: [f32; 4],
    /// `rgb = linear emissive radiance`, `w = 0.0`.
    pub emissive_pad: [f32; 4],
}

const _: [(); 96] = [(); std::mem::size_of::<SceneBvhTriGpu>()];

/// 32-byte flat BVH node (`tri_count == 0` => internal with children `left_or_first`, `left_or_first + 1`;
/// `tri_count > 0` => leaf covering `tris[left_or_first .. left_or_first + tri_count]`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct SceneBvhNodeGpu {
    pub aabb_min: [f32; 3],
    pub left_or_first: u32,
    pub aabb_max: [f32; 3],
    pub tri_count: u32,
}

const _: [(); 32] = [(); std::mem::size_of::<SceneBvhNodeGpu>()];

/// Built flat SAH-binned BVH ready for direct GPU upload.
#[derive(Clone, Debug)]
pub struct SceneBvhData {
    pub nodes: Vec<SceneBvhNodeGpu>,
    pub tris: Vec<SceneBvhTriGpu>,
    pub scene_min: [f32; 3],
    pub scene_max: [f32; 3],
}

impl SceneBvhData {
    pub fn empty() -> Self {
        Self {
            nodes: vec![SceneBvhNodeGpu::zeroed()],
            tris: vec![SceneBvhTriGpu::zeroed()],
            scene_min: [-1.0; 3],
            scene_max: [1.0; 3],
        }
    }
}

#[derive(Clone, Copy)]
struct BuildItem {
    tri_idx: usize,
    bmin: [f32; 3],
    bmax: [f32; 3],
    centroid: [f32; 3],
}

#[inline]
fn aabb_min3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0].min(b[0]), a[1].min(b[1]), a[2].min(b[2])]
}

#[inline]
fn aabb_max3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0].max(b[0]), a[1].max(b[1]), a[2].max(b[2])]
}

#[inline]
fn surface_area(bmin: [f32; 3], bmax: [f32; 3]) -> f32 {
    let e0 = (bmax[0] - bmin[0]).max(0.0);
    let e1 = (bmax[1] - bmin[1]).max(0.0);
    let e2 = (bmax[2] - bmin[2]).max(0.0);
    2.0 * (e0 * e1 + e1 * e2 + e2 * e0)
}

/// Construct a compact SAH-binned binary BVH over world-space scene triangles.
pub fn build_scene_bvh(input_tris: &[SceneBvhTriGpu]) -> SceneBvhData {
    if input_tris.is_empty() {
        return SceneBvhData::empty();
    }
    let mut items: Vec<BuildItem> = Vec::with_capacity(input_tris.len());
    let mut scene_min = [f32::INFINITY; 3];
    let mut scene_max = [f32::NEG_INFINITY; 3];
    for (i, t) in input_tris.iter().enumerate() {
        let v0 = [t.v0_metallic[0], t.v0_metallic[1], t.v0_metallic[2]];
        let v1 = [
            v0[0] + t.e1_roughness[0],
            v0[1] + t.e1_roughness[1],
            v0[2] + t.e1_roughness[2],
        ];
        let v2 = [
            v0[0] + t.e2_ior[0],
            v0[1] + t.e2_ior[1],
            v0[2] + t.e2_ior[2],
        ];
        let bmin = aabb_min3(aabb_min3(v0, v1), v2);
        let bmax = aabb_max3(aabb_max3(v0, v1), v2);
        if !bmin.iter().chain(bmax.iter()).all(|v| v.is_finite()) {
            continue;
        }
        scene_min = aabb_min3(scene_min, bmin);
        scene_max = aabb_max3(scene_max, bmax);
        items.push(BuildItem {
            tri_idx: i,
            bmin,
            bmax,
            centroid: [
                (v0[0] + v1[0] + v2[0]) * (1.0 / 3.0),
                (v0[1] + v1[1] + v2[1]) * (1.0 / 3.0),
                (v0[2] + v1[2] + v2[2]) * (1.0 / 3.0),
            ],
        });
    }
    if items.is_empty() {
        return SceneBvhData::empty();
    }
    let mut nodes: Vec<SceneBvhNodeGpu> = Vec::with_capacity(items.len() * 2);
    nodes.push(SceneBvhNodeGpu::zeroed());
    let n = items.len();
    subdivide(0, 0, n, &mut items, &mut nodes);
    let ordered_tris: Vec<SceneBvhTriGpu> = items.iter().map(|it| input_tris[it.tri_idx]).collect();
    SceneBvhData {
        nodes,
        tris: ordered_tris,
        scene_min,
        scene_max,
    }
}

fn subdivide(
    node_idx: usize,
    start: usize,
    count: usize,
    items: &mut [BuildItem],
    nodes: &mut Vec<SceneBvhNodeGpu>,
) {
    let mut bmin = [f32::INFINITY; 3];
    let mut bmax = [f32::NEG_INFINITY; 3];
    let mut cmin = [f32::INFINITY; 3];
    let mut cmax = [f32::NEG_INFINITY; 3];
    for it in &items[start..start + count] {
        bmin = aabb_min3(bmin, it.bmin);
        bmax = aabb_max3(bmax, it.bmax);
        cmin = aabb_min3(cmin, it.centroid);
        cmax = aabb_max3(cmax, it.centroid);
    }
    let pad = 1e-4f32;
    let node_min = [bmin[0] - pad, bmin[1] - pad, bmin[2] - pad];
    let node_max = [bmax[0] + pad, bmax[1] + pad, bmax[2] + pad];
    if count <= 4 {
        nodes[node_idx] = SceneBvhNodeGpu {
            aabb_min: node_min,
            left_or_first: start as u32,
            aabb_max: node_max,
            tri_count: count as u32,
        };
        return;
    }

    // 8-bin Surface Area Heuristic split search across X/Y/Z.
    const BINS: usize = 8;
    let mut best_axis = 0usize;
    let mut best_pos = 0.0f32;
    let mut best_cost = f32::INFINITY;
    for axis in 0..3 {
        let extent = cmax[axis] - cmin[axis];
        if extent < 1e-6 {
            continue;
        }
        let mut bin_min = [[f32::INFINITY; 3]; BINS];
        let mut bin_max = [[f32::NEG_INFINITY; 3]; BINS];
        let mut bin_count = [0usize; BINS];
        let scale = (BINS as f32) / extent;
        for it in &items[start..start + count] {
            let bi = (((it.centroid[axis] - cmin[axis]) * scale) as usize).min(BINS - 1);
            bin_count[bi] += 1;
            bin_min[bi] = aabb_min3(bin_min[bi], it.bmin);
            bin_max[bi] = aabb_max3(bin_max[bi], it.bmax);
        }
        let mut left_area = [0.0f32; BINS - 1];
        let mut left_cnt = [0usize; BINS - 1];
        let (mut lmin, mut lmax, mut lsum) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3], 0usize);
        for i in 0..(BINS - 1) {
            if bin_count[i] > 0 {
                lmin = aabb_min3(lmin, bin_min[i]);
                lmax = aabb_max3(lmax, bin_max[i]);
                lsum += bin_count[i];
            }
            left_cnt[i] = lsum;
            left_area[i] = if lsum > 0 {
                surface_area(lmin, lmax)
            } else {
                0.0
            };
        }
        let (mut rmin, mut rmax, mut rsum) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3], 0usize);
        for i in (0..(BINS - 1)).rev() {
            let j = i + 1;
            if bin_count[j] > 0 {
                rmin = aabb_min3(rmin, bin_min[j]);
                rmax = aabb_max3(rmax, bin_max[j]);
                rsum += bin_count[j];
            }
            if left_cnt[i] == 0 || rsum == 0 {
                continue;
            }
            let cost = left_cnt[i] as f32 * left_area[i] + rsum as f32 * surface_area(rmin, rmax);
            if cost < best_cost {
                best_cost = cost;
                best_axis = axis;
                best_pos = cmin[axis] + extent * ((i + 1) as f32 / BINS as f32);
            }
        }
    }

    let mut mid = start;
    if best_cost.is_finite() {
        let mut i = start;
        let mut j = start + count;
        while i < j {
            if items[i].centroid[best_axis] < best_pos {
                i += 1;
            } else {
                j -= 1;
                items.swap(i, j);
            }
        }
        mid = i;
    }
    if mid == start || mid == start + count {
        mid = start + count / 2;
    }
    let left_idx = nodes.len();
    nodes.push(SceneBvhNodeGpu::zeroed());
    nodes.push(SceneBvhNodeGpu::zeroed());
    nodes[node_idx] = SceneBvhNodeGpu {
        aabb_min: node_min,
        left_or_first: left_idx as u32,
        aabb_max: node_max,
        tri_count: 0,
    };
    subdivide(left_idx, start, mid - start, items, nodes);
    subdivide(left_idx + 1, mid, start + count - mid, items, nodes);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_tri(v0: [f32; 3], v1: [f32; 3], v2: [f32; 3], albedo: [f32; 3]) -> SceneBvhTriGpu {
        let e1 = [v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]];
        let e2 = [v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]];
        let cx = e1[1] * e2[2] - e1[2] * e2[1];
        let cy = e1[2] * e2[0] - e1[0] * e2[2];
        let cz = e1[0] * e2[1] - e1[1] * e2[0];
        let len = (cx * cx + cy * cy + cz * cz).sqrt().max(1e-6);
        SceneBvhTriGpu {
            v0_metallic: [v0[0], v0[1], v0[2], 0.0],
            e1_roughness: [e1[0], e1[1], e1[2], 0.8],
            e2_ior: [e2[0], e2[1], e2[2], 1.5],
            normal_flags: [cx / len, cy / len, cz / len, 0.0],
            albedo_alpha: [albedo[0], albedo[1], albedo[2], 1.0],
            emissive_pad: [0.0; 4],
        }
    }

    fn ray_aabb(o: [f32; 3], inv_d: [f32; 3], bmin: [f32; 3], bmax: [f32; 3], tmax: f32) -> bool {
        let mut t0 = 0.001f32;
        let mut t1 = tmax;
        for a in 0..3 {
            let mut ta = (bmin[a] - o[a]) * inv_d[a];
            let mut tb = (bmax[a] - o[a]) * inv_d[a];
            if ta > tb {
                std::mem::swap(&mut ta, &mut tb);
            }
            t0 = t0.max(ta);
            t1 = t1.min(tb);
            if t1 < t0 {
                return false;
            }
        }
        true
    }

    fn trace_tri(o: [f32; 3], d: [f32; 3], tri: &SceneBvhTriGpu, tmax: f32) -> Option<f32> {
        let e1 = [
            tri.e1_roughness[0],
            tri.e1_roughness[1],
            tri.e1_roughness[2],
        ];
        let e2 = [tri.e2_ior[0], tri.e2_ior[1], tri.e2_ior[2]];
        let p = [
            d[1] * e2[2] - d[2] * e2[1],
            d[2] * e2[0] - d[0] * e2[2],
            d[0] * e2[1] - d[1] * e2[0],
        ];
        let det = e1[0] * p[0] + e1[1] * p[1] + e1[2] * p[2];
        if det.abs() < 1e-7 {
            return None;
        }
        let inv = 1.0 / det;
        let tvec = [
            o[0] - tri.v0_metallic[0],
            o[1] - tri.v0_metallic[1],
            o[2] - tri.v0_metallic[2],
        ];
        let u = (tvec[0] * p[0] + tvec[1] * p[1] + tvec[2] * p[2]) * inv;
        if !(0.0..=1.0).contains(&u) {
            return None;
        }
        let q = [
            tvec[1] * e1[2] - tvec[2] * e1[1],
            tvec[2] * e1[0] - tvec[0] * e1[2],
            tvec[0] * e1[1] - tvec[1] * e1[0],
        ];
        let v = (d[0] * q[0] + d[1] * q[1] + d[2] * q[2]) * inv;
        if v < 0.0 || u + v > 1.0 {
            return None;
        }
        let t = (e2[0] * q[0] + e2[1] * q[1] + e2[2] * q[2]) * inv;
        (t > 1e-4 && t < tmax).then_some(t)
    }

    #[test]
    fn sah_scene_bvh_matches_bruteforce_intersection_exactly() {
        let mut tris = Vec::new();
        for i in 0..24 {
            let z = -0.5 - (i as f32) * 0.35;
            let x = ((i % 4) as f32 - 1.5) * 0.8;
            tris.push(make_tri(
                [x - 0.3, -0.5, z],
                [x + 0.3, -0.5, z],
                [x, 0.5, z],
                [0.9, 0.1, 0.1],
            ));
        }
        let bvh = build_scene_bvh(&tris);
        assert!(bvh.nodes.len() > 1);
        assert_eq!(bvh.tris.len(), tris.len());

        for ray_x in [-1.2f32, -0.4, 0.4, 1.2] {
            let o = [ray_x, 0.0, 2.0];
            let d = [0.0, 0.0, -1.0];
            let inv_d = [1e6, 1e6, -1.0];
            let mut brute = f32::INFINITY;
            for t in &tris {
                if let Some(hit) = trace_tri(o, d, t, brute) {
                    brute = hit;
                }
            }
            let mut stack = vec![0usize];
            let mut bvh_hit = f32::INFINITY;
            while let Some(ni) = stack.pop() {
                let node = bvh.nodes[ni];
                if !ray_aabb(o, inv_d, node.aabb_min, node.aabb_max, bvh_hit) {
                    continue;
                }
                if node.tri_count > 0 {
                    let s = node.left_or_first as usize;
                    for t in &bvh.tris[s..s + node.tri_count as usize] {
                        if let Some(hit) = trace_tri(o, d, t, bvh_hit) {
                            bvh_hit = hit;
                        }
                    }
                } else {
                    stack.push(node.left_or_first as usize);
                    stack.push(node.left_or_first as usize + 1);
                }
            }
            assert!(
                (brute - bvh_hit).abs() < 1e-5,
                "brute={brute} bvh={bvh_hit}"
            );
        }
    }
}
