// Copyright (c) 2026 Timothy Charles Holborn. Licensed under CC BY-NC-ND 4.0
//! Zero-Heap Static World Triangle-Mesh BVH Collider (`QuadBvh64` + `TriangleBlockSoA4`).
//!
//! Wires `quad_bvh64` 4-wide quantized SAH BVH traversal into XPBD rigid bodies and character
//! sweeps for arbitrary 3D static worlds (terrain, buildings, multi-layer bridges, overhangs).

use etalon_render::spatial_math::pga::Motor;

use super::trimesh_narrow::{cast_capsule_single_triangle, push_contact_dedup};
use super::{dot3, generalized_inv_mass_pair, sub3, tangent_basis, RigidBody3D, RigidBodyType3D};
use crate::physics3d::broadphase_bvh::Aabb3D;
use crate::physics3d::quad_bvh64::{
    build_quad_bvh64_sah_into, collide_segment_capsule_triangle_block,
    collide_sphere_triangle_block, cook_triangle_blocks_soa4_into, raycast_quad_bvh64_blocks,
    triangle_block_aabb, visit_quad_bvh64_aabb, QuadBvh64Node, TriEdgeKey, TriangleBlockContact,
    TriangleBlockSoA4,
};
use crate::physics3d::query_sweep::ShapeCastHit3D;
use crate::physics3d::shapes::ColliderShape3D;

pub use super::trimesh_narrow::collide_obb_triangle_block;

/// Maximum distinct-normal contacts resolved per dynamic body against a static trimesh substep.
pub(crate) const MAX_TRIMESH_CONTACTS_PER_BODY: usize = 8;

/// Non-owning `#![no_std]` view over a cooked static triangle-mesh `QuadBvh64`.
#[derive(Clone, Copy, Debug)]
pub struct StaticTriMeshBvh<'a> {
    pub nodes: &'a [QuadBvh64Node],
    pub prim_indices: &'a [u32],
    pub blocks: &'a [TriangleBlockSoA4],
    pub friction: f32,
    pub restitution: f32,
}

impl<'a> StaticTriMeshBvh<'a> {
    #[inline]
    pub const fn new(
        nodes: &'a [QuadBvh64Node],
        prim_indices: &'a [u32],
        blocks: &'a [TriangleBlockSoA4],
    ) -> Self {
        Self {
            nodes,
            prim_indices,
            blocks,
            friction: 0.70,
            restitution: 0.10,
        }
    }

    #[inline]
    pub const fn with_material(mut self, friction: f32, restitution: f32) -> Self {
        self.friction = friction;
        self.restitution = restitution;
        self
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty() || self.prim_indices.is_empty() || self.blocks.is_empty()
    }

    /// Invokes `on_block` for every `TriangleBlockSoA4` whose quantized BVH bounds overlap `aabb`.
    #[inline]
    pub fn visit_aabb_blocks<F: FnMut(u32)>(&self, aabb: &Aabb3D, on_block: F) {
        if !self.is_empty() {
            visit_quad_bvh64_aabb(self.nodes, self.prim_indices, aabb, on_block);
        }
    }

    /// Front-to-back 4-wide SIMD raycast returning `(tri_id, toi, unit_normal)`.
    #[inline]
    pub fn raycast(
        &self,
        origin: [f32; 3],
        dir: [f32; 3],
        max_toi: f32,
    ) -> Option<(u32, f32, [f32; 3])> {
        if self.is_empty() {
            return None;
        }
        raycast_quad_bvh64_blocks(
            self.nodes,
            self.prim_indices,
            self.blocks,
            origin,
            dir,
            max_toi,
        )
    }

    /// Deepest sphere-vs-trimesh contact using `QuadBvh64` broadphase pruning.
    pub fn collide_sphere(&self, center: [f32; 3], radius: f32) -> Option<TriangleBlockContact> {
        let query = Aabb3D::from_center_half_extents(center, [radius; 3]);
        let mut best: Option<TriangleBlockContact> = None;
        self.visit_aabb_blocks(&query, |bi| {
            if let Some(blk) = self.blocks.get(bi as usize) {
                if let Some(hit) = collide_sphere_triangle_block(blk, center, radius) {
                    if best.map(|p| hit.penetration > p.penetration).unwrap_or(true) {
                        best = Some(hit);
                    }
                }
            }
        });
        best
    }

    /// Deepest capsule-segment `[seg_a, seg_b]` vs trimesh contact using `QuadBvh64` broadphase.
    pub fn collide_capsule(
        &self,
        seg_a: [f32; 3],
        seg_b: [f32; 3],
        radius: f32,
    ) -> Option<TriangleBlockContact> {
        let query = Aabb3D::new(
            [
                seg_a[0].min(seg_b[0]) - radius,
                seg_a[1].min(seg_b[1]) - radius,
                seg_a[2].min(seg_b[2]) - radius,
            ],
            [
                seg_a[0].max(seg_b[0]) + radius,
                seg_a[1].max(seg_b[1]) + radius,
                seg_a[2].max(seg_b[2]) + radius,
            ],
        );
        let mut best: Option<TriangleBlockContact> = None;
        self.visit_aabb_blocks(&query, |bi| {
            if let Some(blk) = self.blocks.get(bi as usize) {
                if let Some(hit) =
                    collide_segment_capsule_triangle_block(blk, seg_a, seg_b, radius)
                {
                    if best.map(|p| hit.penetration > p.penetration).unwrap_or(true) {
                        best = Some(hit);
                    }
                }
            }
        });
        best
    }

    /// Deepest oriented cuboid (OBB) vs trimesh contact via 13-axis SAT and `QuadBvh64`.
    pub fn collide_obb(
        &self,
        motor: &Motor,
        half_extents: [f32; 3],
    ) -> Option<TriangleBlockContact> {
        let query = ColliderShape3D::Cuboid { half_extents }.world_aabb(motor);
        let mut best: Option<TriangleBlockContact> = None;
        self.visit_aabb_blocks(&query, |bi| {
            if let Some(blk) = self.blocks.get(bi as usize) {
                if let Some(hit) = collide_obb_triangle_block(blk, motor, half_extents) {
                    if best.map(|p| hit.penetration > p.penetration).unwrap_or(true) {
                        best = Some(hit);
                    }
                }
            }
        });
        best
    }

    /// Collects up to `out.len()` distinct-normal contacts for any [`ColliderShape3D`].
    pub fn collect_shape_contacts(
        &self,
        shape: &ColliderShape3D,
        motor: &Motor,
        out: &mut [TriangleBlockContact],
    ) -> usize {
        if self.is_empty() || out.is_empty() {
            return 0;
        }
        let query = shape.world_aabb(motor);
        let mut count = 0usize;
        self.visit_aabb_blocks(&query, |bi| {
            let Some(blk) = self.blocks.get(bi as usize) else {
                return;
            };
            let hit = match *shape {
                ColliderShape3D::Sphere { radius } => {
                    collide_sphere_triangle_block(blk, motor.translation(), radius)
                }
                ColliderShape3D::Capsule {
                    radius,
                    half_height,
                } => {
                    let a = motor.transform_point([0.0, -half_height, 0.0]);
                    let b = motor.transform_point([0.0, half_height, 0.0]);
                    collide_segment_capsule_triangle_block(blk, a, b, radius)
                }
                ColliderShape3D::Cuboid { half_extents } => {
                    collide_obb_triangle_block(blk, motor, half_extents)
                }
                ColliderShape3D::Cylinder {
                    radius,
                    half_height,
                } => collide_obb_triangle_block(blk, motor, [radius, half_height, radius]),
                ColliderShape3D::ConvexHull { .. } | ColliderShape3D::SdfAnalytical { .. } => {
                    collide_obb_triangle_block(blk, motor, shape.local_aabb().half_extents())
                }
            };
            if let Some(c) = hit {
                push_contact_dedup(out, &mut count, c);
            }
        });
        count
    }

    /// Sweeps a vertical capsule (`radius`, `half_height`) along `dir` up to `max_dist` using
    /// `QuadBvh64` broadphase pruning and front-face-safe triangle narrowphase.
    pub fn cast_capsule(
        &self,
        center: [f32; 3],
        radius: f32,
        half_height: f32,
        dir: [f32; 3],
        max_dist: f32,
    ) -> Option<ShapeCastHit3D> {
        if self.is_empty() || !max_dist.is_finite() || max_dist <= 0.0 {
            return None;
        }
        let dl = dot3(dir, dir).sqrt();
        if dl < 1e-8 {
            return None;
        }
        let unit_dir = [dir[0] / dl, dir[1] / dl, dir[2] / dl];
        let ext = [radius, radius + half_height, radius];
        let end_c = [
            center[0] + unit_dir[0] * max_dist,
            center[1] + unit_dir[1] * max_dist,
            center[2] + unit_dir[2] * max_dist,
        ];
        let sweep_aabb = Aabb3D::from_center_half_extents(center, ext)
            .union(&Aabb3D::from_center_half_extents(end_c, ext));

        let mut best_toi = max_dist;
        let mut best_hit: Option<ShapeCastHit3D> = None;
        self.visit_aabb_blocks(&sweep_aabb, |bi| {
            let Some(blk) = self.blocks.get(bi as usize) else {
                return;
            };
            let n_lanes = (blk.count as usize).min(4);
            let mut lane = 0usize;
            while lane < n_lanes {
                if let Some(hit) = cast_capsule_single_triangle(
                    blk,
                    lane,
                    center,
                    radius,
                    half_height,
                    unit_dir,
                    best_toi,
                ) {
                    if hit.toi <= best_toi {
                        best_toi = hit.toi;
                        best_hit = Some(hit);
                    }
                }
                lane += 1;
            }
        });
        best_hit
    }

    /// Sweeps a sphere (`radius`) along `dir` up to `max_dist` using `QuadBvh64` broadphase.
    #[inline]
    pub fn cast_sphere(
        &self,
        center: [f32; 3],
        radius: f32,
        dir: [f32; 3],
        max_dist: f32,
    ) -> Option<ShapeCastHit3D> {
        self.cast_capsule(center, radius, 0.0, dir, max_dist)
    }
}

/// Resolves velocity impulses (normal + Coulomb friction) and XPBD positional depenetration
/// for every active dynamic body overlapping `static_mesh`.
pub(crate) fn resolve_dynamic_bodies_vs_trimesh(
    bodies: &mut [RigidBody3D],
    n_bodies: usize,
    static_mesh: &StaticTriMeshBvh<'_>,
) {
    if static_mesh.is_empty() {
        return;
    }
    const PEN_SLOP: f32 = 0.0001;
    let mut contacts = [TriangleBlockContact {
        tri_id: u32::MAX,
        normal: [0.0, 1.0, 0.0],
        penetration: 0.0,
        point_on_triangle: [0.0; 3],
        edge_filtered: false,
    }; MAX_TRIMESH_CONTACTS_PER_BODY];

    let mut bi = 0usize;
    while bi < n_bodies {
        if bodies[bi].body_type != RigidBodyType3D::Dynamic || bodies[bi].is_sleeping {
            bi += 1;
            continue;
        }
        let shape = bodies[bi].collider_shape;
        let count = static_mesh.collect_shape_contacts(&shape, &bodies[bi].pose, &mut contacts);
        let mut ci = 0usize;
        while ci < count {
            let c = contacts[ci];
            ci += 1;
            let n = c.normal;
            let com = bodies[bi].pose.translation();
            let r = sub3(c.point_on_triangle, com);
            let inv_m = bodies[bi].effective_inv_mass();
            let inv_i = bodies[bi].effective_inv_inertia_world();
            let w_n = generalized_inv_mass_pair(inv_m, inv_i, r, 0.0, [[0.0; 3]; 3], [0.0; 3], n);
            if w_n <= 1e-10 {
                continue;
            }
            let wxr = [
                bodies[bi].angular_velocity[1] * r[2] - bodies[bi].angular_velocity[2] * r[1],
                bodies[bi].angular_velocity[2] * r[0] - bodies[bi].angular_velocity[0] * r[2],
                bodies[bi].angular_velocity[0] * r[1] - bodies[bi].angular_velocity[1] * r[0],
            ];
            let v_pt = [
                bodies[bi].linear_velocity[0] + wxr[0],
                bodies[bi].linear_velocity[1] + wxr[1],
                bodies[bi].linear_velocity[2] + wxr[2],
            ];
            let vn = dot3(v_pt, n);
            let mut applied_jn = 0.0f32;
            if vn < 0.0 {
                let rest = if vn < -0.5 {
                    0.5 * (bodies[bi].restitution + static_mesh.restitution)
                } else {
                    0.0
                };
                let jn = (-(1.0 + rest) * vn / w_n).max(0.0);
                applied_jn = jn;
                bodies[bi].apply_impulse_at_rel_pos([n[0] * jn, n[1] * jn, n[2] * jn], r, false);
                // 2-axis Coulomb friction impulse bounded by `mu * jn`.
                let mu = 0.5 * (bodies[bi].friction + static_mesh.friction);
                let (t1, t2) = tangent_basis(n);
                let vt1 = dot3(v_pt, t1);
                let vt2 = dot3(v_pt, t2);
                let wt1 =
                    generalized_inv_mass_pair(inv_m, inv_i, r, 0.0, [[0.0; 3]; 3], [0.0; 3], t1);
                let wt2 =
                    generalized_inv_mass_pair(inv_m, inv_i, r, 0.0, [[0.0; 3]; 3], [0.0; 3], t2);
                let mut jt1 = if wt1 > 1e-10 { -vt1 / wt1 } else { 0.0 };
                let mut jt2 = if wt2 > 1e-10 { -vt2 / wt2 } else { 0.0 };
                let max_jt = mu * applied_jn;
                let jt_len = (jt1 * jt1 + jt2 * jt2).sqrt();
                if jt_len > max_jt && jt_len > 1e-8 {
                    let s = max_jt / jt_len;
                    jt1 *= s;
                    jt2 *= s;
                }
                let imp_t = [
                    t1[0] * jt1 + t2[0] * jt2,
                    t1[1] * jt1 + t2[1] * jt2,
                    t1[2] * jt1 + t2[2] * jt2,
                ];
                if dot3(imp_t, imp_t) > 1e-12 {
                    bodies[bi].apply_impulse_at_rel_pos(imp_t, r, false);
                }
            }
            if c.penetration > PEN_SLOP {
                let corr = ((c.penetration - PEN_SLOP) * 0.85).min(0.25);
                let dl = corr / w_n;
                bodies[bi].apply_positional_impulse([n[0] * dl, n[1] * dl, n[2] * dl], r);
            }
        }
        bi += 1;
    }
}

/// Zero-heap builder cooking indexed triangles into `TriangleBlockSoA4` and a 4-wide `QuadBvh64`.
/// Returns `(block_count, node_count)`.
#[allow(clippy::too_many_arguments)]
pub fn build_static_trimesh_bvh_into(
    positions: &[[f32; 3]],
    triangles: &[[u32; 3]],
    coplanar_angle_threshold_rad: f32,
    edge_scratch: &mut [TriEdgeKey],
    tri_masks: &mut [u8],
    vert_active: &mut [bool],
    block_aabbs: &mut [Aabb3D],
    out_blocks: &mut [TriangleBlockSoA4],
    out_nodes: &mut [QuadBvh64Node],
    out_prim_indices: &mut [u32],
) -> (usize, usize) {
    let block_count = cook_triangle_blocks_soa4_into(
        positions,
        triangles,
        coplanar_angle_threshold_rad,
        edge_scratch,
        tri_masks,
        vert_active,
        out_blocks,
    );
    if block_count == 0 || block_aabbs.len() < block_count || out_prim_indices.len() < block_count {
        return (0, 0);
    }
    let mut bi = 0usize;
    while bi < block_count {
        block_aabbs[bi] = triangle_block_aabb(&out_blocks[bi]);
        bi += 1;
    }
    let node_count = build_quad_bvh64_sah_into(
        &block_aabbs[..block_count],
        out_nodes,
        &mut out_prim_indices[..block_count],
    );
    (block_count, node_count)
}

/// Owned heap-backed wrapper around a cooked [`StaticTriMeshBvh`] (`std` feature).
#[cfg(feature = "std")]
#[derive(Clone, Debug, Default)]
pub struct OwnedStaticTriMeshBvh {
    pub nodes: std::vec::Vec<QuadBvh64Node>,
    pub prim_indices: std::vec::Vec<u32>,
    pub blocks: std::vec::Vec<TriangleBlockSoA4>,
    pub friction: f32,
    pub restitution: f32,
}

#[cfg(feature = "std")]
impl OwnedStaticTriMeshBvh {
    pub fn from_mesh(
        positions: &[[f32; 3]],
        triangles: &[[u32; 3]],
        coplanar_angle_threshold_rad: f32,
    ) -> Self {
        let t_len = triangles.len();
        if t_len == 0 {
            return Self::default();
        }
        let max_blocks = (t_len + 3) / 4;
        let mut edge_scratch = std::vec![TriEdgeKey::default(); t_len * 3];
        let mut tri_masks = std::vec![0u8; t_len];
        let mut vert_active = std::vec![false; positions.len()];
        let mut block_aabbs = std::vec![Aabb3D::EMPTY; max_blocks];
        let mut blocks = std::vec![TriangleBlockSoA4::default(); max_blocks];
        let mut nodes = std::vec![QuadBvh64Node::default(); max_blocks.max(1)];
        let mut prim_indices = std::vec![0u32; max_blocks];
        let (bc, nc) = build_static_trimesh_bvh_into(
            positions,
            triangles,
            coplanar_angle_threshold_rad,
            &mut edge_scratch,
            &mut tri_masks,
            &mut vert_active,
            &mut block_aabbs,
            &mut blocks,
            &mut nodes,
            &mut prim_indices,
        );
        blocks.truncate(bc);
        nodes.truncate(nc);
        prim_indices.truncate(bc);
        Self {
            nodes,
            prim_indices,
            blocks,
            friction: 0.70,
            restitution: 0.10,
        }
    }

    #[inline]
    pub fn as_view(&self) -> StaticTriMeshBvh<'_> {
        StaticTriMeshBvh {
            nodes: &self.nodes,
            prim_indices: &self.prim_indices,
            blocks: &self.blocks,
            friction: self.friction,
            restitution: self.restitution,
        }
    }
}
