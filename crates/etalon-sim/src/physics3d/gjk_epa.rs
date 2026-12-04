//! Zero-Heap GJK / EPA & Analytical SDF Narrowphase (`gjk_epa.rs`).
//!
//! Provides zero-heap Gilbert-Johnson-Keerthi (GJK) intersection, bounded Expanding Polytope
//! Algorithm (EPA) penetration extraction, analytical SDF gradient contacts, and
//! Sutherland-Hodgman reference/incident support-face clipping for up to 4 contact points.

use etalon_render::spatial_math::pga::Motor;

use crate::physics3d::sdf_collider::SdfPrimitive;
pub use crate::physics3d::shapes::{ColliderShape3D, MAX_CONVEX_HULL_POINTS};

/// Maximum stack-allocated EPA polytope vertices (`HotZeroHeap`).
pub const MAX_EPA_VERTICES: usize = 36;
/// Maximum stack-allocated EPA polytope faces (`HotZeroHeap`).
pub const MAX_EPA_FACES: usize = 64;
/// Maximum contact points emitted per narrowphase manifold.
pub const MAX_NARROWPHASE_POINTS: usize = 4;

const MAX_POLY_VERTS: usize = 16;

/// Minkowski difference support vertex $v = S_A(\mathbf{d}) - S_B(-\mathbf{d})$.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct SupportVertex {
    pub point: [f32; 3],
    pub sup_a: [f32; 3],
    pub sup_b: [f32; 3],
}

#[inline]
fn minkowski_support(
    shape_a: &ColliderShape3D,
    motor_a: &Motor,
    shape_b: &ColliderShape3D,
    motor_b: &Motor,
    dir: [f32; 3],
) -> SupportVertex {
    let neg_dir = [-dir[0], -dir[1], -dir[2]];
    let sup_a = shape_a.support_point_world(motor_a, dir);
    let sup_b = shape_b.support_point_world(motor_b, neg_dir);
    SupportVertex {
        point: sub3(sup_a, sup_b),
        sup_a,
        sup_b,
    }
}

/// Result of a narrowphase contact query between two 3D colliders.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NarrowphaseContact {
    /// Contact normal pointing from collider A toward collider B.
    pub normal: [f32; 3],
    /// Positive penetration depth in meters.
    pub penetration: f32,
    /// Contact point on collider A in world space.
    pub point_a: [f32; 3],
    /// Contact point on collider B in world space.
    pub point_b: [f32; 3],
}

/// One clipped contact point inside a [`NarrowphaseManifold`].
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct NarrowphaseManifoldPoint {
    /// Contact point on collider A in world space.
    pub point_a: [f32; 3],
    /// Contact point on collider B in world space.
    pub point_b: [f32; 3],
    /// Positive penetration depth in meters along the manifold normal.
    pub penetration: f32,
    /// Deterministic feature identifier for warm-start matching.
    pub feature_id: u32,
}

/// Multi-point narrowphase contact manifold (up to 4 clipped points, `HotZeroHeap`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NarrowphaseManifold {
    /// Shared outward contact normal pointing from collider A toward collider B.
    pub normal: [f32; 3],
    /// Clipped contact points (`0..point_count`).
    pub points: [NarrowphaseManifoldPoint; MAX_NARROWPHASE_POINTS],
    /// Number of valid points in `points`.
    pub point_count: usize,
}

impl Default for NarrowphaseManifold {
    #[inline]
    fn default() -> Self {
        Self {
            normal: [0.0, 1.0, 0.0],
            points: [NarrowphaseManifoldPoint::default(); MAX_NARROWPHASE_POINTS],
            point_count: 0,
        }
    }
}

impl NarrowphaseManifold {
    /// Returns the deepest primary [`NarrowphaseContact`] in this manifold.
    #[inline]
    pub fn primary_contact(&self) -> Option<NarrowphaseContact> {
        if self.point_count == 0 {
            return None;
        }
        let mut best_idx = 0usize;
        let mut best_pen = self.points[0].penetration;
        let mut i = 1usize;
        while i < self.point_count {
            if self.points[i].penetration > best_pen {
                best_pen = self.points[i].penetration;
                best_idx = i;
            }
            i += 1;
        }
        let p = self.points[best_idx];
        Some(NarrowphaseContact {
            normal: self.normal,
            penetration: p.penetration,
            point_a: p.point_a,
            point_b: p.point_b,
        })
    }

    #[inline]
    fn from_single(contact: NarrowphaseContact, feature_id: u32) -> Self {
        let mut m = Self {
            normal: contact.normal,
            points: [NarrowphaseManifoldPoint::default(); MAX_NARROWPHASE_POINTS],
            point_count: 1,
        };
        m.points[0] = NarrowphaseManifoldPoint {
            point_a: contact.point_a,
            point_b: contact.point_b,
            penetration: contact.penetration,
            feature_id,
        };
        m
    }
}

/// Zero-heap GJK intersection test on a fixed 4-vertex stack simplex.
pub fn gjk_intersect(
    shape_a: &ColliderShape3D,
    motor_a: &Motor,
    shape_b: &ColliderShape3D,
    motor_b: &Motor,
) -> Option<([SupportVertex; 4], usize)> {
    let mut dir = sub3(motor_b.translation(), motor_a.translation());
    if len_sq3(dir) < 1e-8 {
        dir = [1.0, 0.0, 0.0];
    }

    let mut simplex = [SupportVertex::default(); 4];
    simplex[0] = minkowski_support(shape_a, motor_a, shape_b, motor_b, dir);
    if dot3(simplex[0].point, dir) < 0.0 {
        return None;
    }

    let mut simplex_len = 1usize;
    dir = neg3(simplex[0].point);
    if len_sq3(dir) < 1e-10 {
        return Some((simplex, simplex_len));
    }

    let mut iter = 0usize;
    while iter < 32 {
        iter += 1;
        if len_sq3(dir) < 1e-12 {
            return Some((simplex, simplex_len));
        }
        let search_dir = normalize3_or(dir, [0.0, 1.0, 0.0]);
        let a = minkowski_support(shape_a, motor_a, shape_b, motor_b, search_dir);
        if dot3(a.point, search_dir) < 0.0 {
            return None;
        }
        if simplex_len < 4 {
            simplex[simplex_len] = a;
            simplex_len += 1;
        } else {
            simplex[3] = a;
        }
        if update_gjk_simplex(&mut simplex, &mut simplex_len, &mut dir) {
            return Some((simplex, simplex_len));
        }
    }
    None
}

fn update_gjk_simplex(s: &mut [SupportVertex; 4], len: &mut usize, dir: &mut [f32; 3]) -> bool {
    match *len {
        2 => {
            let (a, b) = (s[1].point, s[0].point);
            let (ab, ao) = (sub3(b, a), neg3(a));
            if dot3(ab, ao) > 0.0 {
                let mut n = cross3(cross3(ab, ao), ab);
                if len_sq3(n) < 1e-10 {
                    n = orthogonal_vec3(ab);
                }
                *dir = n;
            } else {
                s[0] = s[1];
                *len = 1;
                *dir = ao;
            }
            false
        }
        3 => {
            let (a, b, c) = (s[2].point, s[1].point, s[0].point);
            let (ab, ac, ao) = (sub3(b, a), sub3(c, a), neg3(a));
            let abc = cross3(ab, ac);
            if len_sq3(abc) < 1e-12 {
                // Degenerate collinear triangle: reduce to segment and continue cleanly.
                if dot3(ab, ao) >= dot3(ac, ao) {
                    s[0] = s[1];
                    s[1] = s[2];
                } else {
                    s[1] = s[2];
                }
                *len = 2;
                return update_gjk_simplex(s, len, dir);
            }
            if dot3(cross3(abc, ac), ao) > 0.0 {
                if dot3(ac, ao) > 0.0 {
                    s[1] = s[2];
                    *len = 2;
                    let mut n = cross3(cross3(ac, ao), ac);
                    if len_sq3(n) < 1e-10 {
                        n = orthogonal_vec3(ac);
                    }
                    *dir = n;
                } else {
                    s[0] = s[1];
                    s[1] = s[2];
                    *len = 2;
                    return update_gjk_simplex(s, len, dir);
                }
            } else if dot3(cross3(ab, abc), ao) > 0.0 {
                s[0] = s[1];
                s[1] = s[2];
                *len = 2;
                return update_gjk_simplex(s, len, dir);
            } else if dot3(abc, ao) > 0.0 {
                *dir = abc;
            } else {
                s.swap(0, 1);
                *dir = neg3(abc);
            }
            false
        }
        4 => {
            let (a, b, c, d) = (s[3].point, s[2].point, s[1].point, s[0].point);
            let (ao, ab, ac, ad) = (neg3(a), sub3(b, a), sub3(c, a), sub3(d, a));
            let (abc, acd, adb) = (cross3(ab, ac), cross3(ac, ad), cross3(ad, ab));
            if dot3(abc, ao) > 0.0 {
                s[0] = s[1];
                s[1] = s[2];
                s[2] = s[3];
                *len = 3;
                return update_gjk_simplex(s, len, dir);
            }
            if dot3(acd, ao) > 0.0 {
                s[2] = s[3];
                *len = 3;
                return update_gjk_simplex(s, len, dir);
            }
            if dot3(adb, ao) > 0.0 {
                s[1] = s[0];
                s[0] = s[2];
                s[2] = s[3];
                *len = 3;
                return update_gjk_simplex(s, len, dir);
            }
            true
        }
        _ => false,
    }
}

/// Evaluates the primary deepest narrowphase contact between two 3D colliders (`HotZeroHeap`).
pub fn compute_narrowphase_contact(
    shape_a: &ColliderShape3D,
    motor_a: &Motor,
    shape_b: &ColliderShape3D,
    motor_b: &Motor,
) -> Option<NarrowphaseContact> {
    compute_narrowphase_manifold(shape_a, motor_a, shape_b, motor_b)
        .and_then(|manifold| manifold.primary_contact())
}

/// Evaluates up to 4 narrowphase contact points between two 3D colliders (`HotZeroHeap`).
pub fn compute_narrowphase_manifold(
    shape_a: &ColliderShape3D,
    motor_a: &Motor,
    shape_b: &ColliderShape3D,
    motor_b: &Motor,
) -> Option<NarrowphaseManifold> {
    if let (ColliderShape3D::Sphere { radius: ra }, ColliderShape3D::Sphere { radius: rb }) =
        (shape_a, shape_b)
    {
        let (ca, cb) = (motor_a.translation(), motor_b.translation());
        let diff = sub3(cb, ca);
        let dist = len3(diff);
        let sum_r = ra + rb;
        if dist >= sum_r {
            return None;
        }
        let normal = if dist > 1e-6 {
            [diff[0] / dist, diff[1] / dist, diff[2] / dist]
        } else {
            [0.0, 1.0, 0.0]
        };
        return Some(NarrowphaseManifold::from_single(
            NarrowphaseContact {
                normal,
                penetration: sum_r - dist,
                point_a: [
                    ca[0] + normal[0] * (*ra),
                    ca[1] + normal[1] * (*ra),
                    ca[2] + normal[2] * (*ra),
                ],
                point_b: [
                    cb[0] - normal[0] * (*rb),
                    cb[1] - normal[1] * (*rb),
                    cb[2] - normal[2] * (*rb),
                ],
            },
            1,
        ));
    }

    if let ColliderShape3D::SdfAnalytical { primitive } = shape_a {
        return collide_sdf_vs_convex_manifold(primitive, motor_a, shape_b, motor_b, false);
    }
    if let ColliderShape3D::SdfAnalytical { primitive } = shape_b {
        return collide_sdf_vs_convex_manifold(primitive, motor_b, shape_a, motor_a, true);
    }

    let (simplex, simplex_len) = gjk_intersect(shape_a, motor_a, shape_b, motor_b)?;
    let primary = epa_extract_contact(
        shape_a,
        motor_a,
        shape_b,
        motor_b,
        &simplex,
        simplex_len,
    );
    Some(clip_support_faces_manifold(
        shape_a, motor_a, shape_b, motor_b, primary,
    ))
}

fn collide_sdf_vs_convex_manifold(
    sdf: &SdfPrimitive,
    motor_sdf: &Motor,
    convex: &ColliderShape3D,
    motor_convex: &Motor,
    invert_normal: bool,
) -> Option<NarrowphaseManifold> {
    let primary = collide_sdf_vs_convex(sdf, motor_sdf, convex, motor_convex, invert_normal)?;

    if let SdfPrimitive::RoundedBox {
        half_extents,
        bevel_radius,
    } = *sdf
    {
        let sdf_shape = ColliderShape3D::Cuboid {
            half_extents: [
                half_extents[0] + bevel_radius,
                half_extents[1] + bevel_radius,
                half_extents[2] + bevel_radius,
            ],
        };
        let mut manifold = if invert_normal {
            clip_support_faces_manifold(convex, motor_convex, &sdf_shape, motor_sdf, primary)
        } else {
            clip_support_faces_manifold(&sdf_shape, motor_sdf, convex, motor_convex, primary)
        };
        // Refine each clipped point against the exact analytical SDF rounded surface.
        let mut kept = [NarrowphaseManifoldPoint::default(); MAX_NARROWPHASE_POINTS];
        let mut kept_count = 0usize;
        let mut i = 0usize;
        while i < manifold.point_count {
            let pt = manifold.points[i];
            let cvx_pt = if invert_normal { pt.point_a } else { pt.point_b };
            let (signed_dist, sdf_outward) = sdf.evaluate_world(motor_sdf, cvx_pt);
            if signed_dist < 1e-4 {
                let pen = (-signed_dist).max(0.0);
                let sdf_pt = [
                    cvx_pt[0] - sdf_outward[0] * signed_dist,
                    cvx_pt[1] - sdf_outward[1] * signed_dist,
                    cvx_pt[2] - sdf_outward[2] * signed_dist,
                ];
                kept[kept_count] = NarrowphaseManifoldPoint {
                    point_a: if invert_normal { cvx_pt } else { sdf_pt },
                    point_b: if invert_normal { sdf_pt } else { cvx_pt },
                    penetration: pen,
                    feature_id: pt.feature_id,
                };
                kept_count += 1;
            }
            i += 1;
        }
        if kept_count > 0 {
            manifold.points = kept;
            manifold.point_count = kept_count;
            return Some(manifold);
        }
    }

    Some(NarrowphaseManifold::from_single(primary, 1))
}

fn collide_sdf_vs_convex(
    sdf: &SdfPrimitive,
    motor_sdf: &Motor,
    convex: &ColliderShape3D,
    motor_convex: &Motor,
    invert_normal: bool,
) -> Option<NarrowphaseContact> {
    let (center_sdf, center_cvx) = (motor_sdf.translation(), motor_convex.translation());
    let (_, grad_at_center) = sdf.evaluate_world(motor_sdf, center_cvx);

    let search_dir = if len_sq3(grad_at_center) > 1e-8 {
        neg3(grad_at_center)
    } else {
        normalize3_or(sub3(center_sdf, center_cvx), [0.0, -1.0, 0.0])
    };
    let mut pt_on_convex = convex.support_point_world(motor_convex, search_dir);
    let (mut signed_dist, mut sdf_outward_normal) = sdf.evaluate_world(motor_sdf, pt_on_convex);

    // If support tie-breaking landed on a cuboid corner while the SDF center sits over a face,
    // also sample the closest point on the cuboid to `center_sdf`.
    if let ColliderShape3D::Cuboid { half_extents } = *convex {
        let local_sdf_center = motor_convex.reverse().transform_point(center_sdf);
        let clamped_local = [
            local_sdf_center[0].clamp(-half_extents[0], half_extents[0]),
            local_sdf_center[1].clamp(-half_extents[1], half_extents[1]),
            local_sdf_center[2].clamp(-half_extents[2], half_extents[2]),
        ];
        let candidate_world = motor_convex.transform_point(clamped_local);
        let (cand_dist, cand_norm) = sdf.evaluate_world(motor_sdf, candidate_world);
        if cand_dist < signed_dist {
            signed_dist = cand_dist;
            sdf_outward_normal = cand_norm;
            pt_on_convex = candidate_world;
        }
    }

    if signed_dist >= 0.0 {
        return None;
    }

    let penetration = -signed_dist;
    let pt_on_sdf = [
        pt_on_convex[0] - sdf_outward_normal[0] * signed_dist,
        pt_on_convex[1] - sdf_outward_normal[1] * signed_dist,
        pt_on_convex[2] - sdf_outward_normal[2] * signed_dist,
    ];

    if invert_normal {
        Some(NarrowphaseContact {
            normal: neg3(sdf_outward_normal),
            penetration,
            point_a: pt_on_convex,
            point_b: pt_on_sdf,
        })
    } else {
        Some(NarrowphaseContact {
            normal: sdf_outward_normal,
            penetration,
            point_a: pt_on_sdf,
            point_b: pt_on_convex,
        })
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct EpaFace {
    idx: [u16; 3],
    normal: [f32; 3],
    dist: f32,
    active: bool,
}

#[inline]
fn build_outward_face(
    verts: &[SupportVertex; MAX_EPA_VERTICES],
    i0: u16,
    i1: u16,
    i2: u16,
    interior_pt: [f32; 3],
) -> Option<EpaFace> {
    let p0 = verts[i0 as usize].point;
    let p1 = verts[i1 as usize].point;
    let p2 = verts[i2 as usize].point;
    let mut n = cross3(sub3(p1, p0), sub3(p2, p0));
    if len_sq3(n) < 1e-14 {
        return None;
    }
    let mut a1 = i1;
    let mut a2 = i2;
    if dot3(n, sub3(interior_pt, p0)) > 0.0 {
        core::mem::swap(&mut a1, &mut a2);
        n = neg3(n);
    }
    let unit_n = normalize3_or(n, [0.0, 1.0, 0.0]);
    let dist = dot3(unit_n, p0);
    Some(EpaFace {
        idx: [i0, a1, a2],
        normal: unit_n,
        dist,
        active: true,
    })
}

fn expand_simplex_to_tetrahedron(
    shape_a: &ColliderShape3D,
    motor_a: &Motor,
    shape_b: &ColliderShape3D,
    motor_b: &Motor,
    simplex: &[SupportVertex; 4],
    simplex_len: usize,
    verts: &mut [SupportVertex; MAX_EPA_VERTICES],
) -> usize {
    const CARDINAL_DIRS: [[f32; 3]; 6] = [
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
    ];

    let mut count = 0usize;
    let raw_len = simplex_len.min(4);
    let mut si = 0usize;
    while si < raw_len {
        let cand = simplex[si];
        let mut dup = false;
        let mut vi = 0usize;
        while vi < count {
            if len_sq3(sub3(cand.point, verts[vi].point)) < 1e-9 {
                dup = true;
                break;
            }
            vi += 1;
        }
        if !dup {
            verts[count] = cand;
            count += 1;
        }
        si += 1;
    }

    if count == 0 {
        verts[0] = minkowski_support(shape_a, motor_a, shape_b, motor_b, [1.0, 0.0, 0.0]);
        count = 1;
    }

    if count == 1 {
        let mut best_sv = SupportVertex::default();
        let mut best_d2 = 0.0f32;
        let mut di = 0usize;
        while di < CARDINAL_DIRS.len() {
            let sv = minkowski_support(shape_a, motor_a, shape_b, motor_b, CARDINAL_DIRS[di]);
            let d2 = len_sq3(sub3(sv.point, verts[0].point));
            if d2 > best_d2 {
                best_d2 = d2;
                best_sv = sv;
            }
            di += 1;
        }
        if best_d2 <= 1e-8 {
            return count;
        }
        verts[1] = best_sv;
        count = 2;
    }

    if count == 2 {
        let seg = sub3(verts[1].point, verts[0].point);
        let axis = normalize3_or(seg, [1.0, 0.0, 0.0]);
        let u = orthogonal_vec3(axis);
        let v = cross3(axis, u);
        let probes = [
            u,
            neg3(u),
            v,
            neg3(v),
            normalize3_or([u[0] + v[0], u[1] + v[1], u[2] + v[2]], u),
            normalize3_or([u[0] - v[0], u[1] - v[1], u[2] - v[2]], v),
        ];
        let mut best_sv = SupportVertex::default();
        let mut best_area2 = 0.0f32;
        let mut pi = 0usize;
        while pi < probes.len() {
            let sv = minkowski_support(shape_a, motor_a, shape_b, motor_b, probes[pi]);
            let area2 = len_sq3(cross3(seg, sub3(sv.point, verts[0].point)));
            if area2 > best_area2 {
                best_area2 = area2;
                best_sv = sv;
            }
            pi += 1;
        }
        if best_area2 <= 1e-8 {
            return count;
        }
        verts[2] = best_sv;
        count = 3;
    }

    if count == 3 {
        let e1 = sub3(verts[1].point, verts[0].point);
        let e2 = sub3(verts[2].point, verts[0].point);
        let tri_n = cross3(e1, e2);
        if len_sq3(tri_n) <= 1e-10 {
            return 2;
        }
        let n = normalize3_or(tri_n, [0.0, 1.0, 0.0]);
        let sv_pos = minkowski_support(shape_a, motor_a, shape_b, motor_b, n);
        let sv_neg = minkowski_support(shape_a, motor_a, shape_b, motor_b, neg3(n));
        let h_pos = dot3(sub3(sv_pos.point, verts[0].point), n).abs();
        let h_neg = dot3(sub3(sv_neg.point, verts[0].point), n).abs();
        if h_pos.max(h_neg) <= 1e-5 {
            return count;
        }
        verts[3] = if h_pos >= h_neg { sv_pos } else { sv_neg };
        count = 4;
    }

    // Degenerate / coplanar 4-simplex guard.
    if count == 4 {
        let vol = dot3(
            sub3(verts[1].point, verts[0].point),
            cross3(
                sub3(verts[2].point, verts[0].point),
                sub3(verts[3].point, verts[0].point),
            ),
        )
        .abs();
        if vol < 1e-8 {
            let tri_n = cross3(
                sub3(verts[1].point, verts[0].point),
                sub3(verts[2].point, verts[0].point),
            );
            if len_sq3(tri_n) > 1e-10 {
                let n = normalize3_or(tri_n, [0.0, 1.0, 0.0]);
                let sv_pos = minkowski_support(shape_a, motor_a, shape_b, motor_b, n);
                let sv_neg = minkowski_support(shape_a, motor_a, shape_b, motor_b, neg3(n));
                let h_pos = dot3(sub3(sv_pos.point, verts[0].point), n).abs();
                let h_neg = dot3(sub3(sv_neg.point, verts[0].point), n).abs();
                let cand = if h_pos >= h_neg { sv_pos } else { sv_neg };
                if h_pos.max(h_neg) > 1e-5 {
                    verts[3] = cand;
                }
            }
        }
    }

    count
}

/// Bounded zero-heap Expanding Polytope Algorithm (`MAX_EPA_VERTICES = 36`, `MAX_EPA_FACES = 64`).
fn epa_extract_contact(
    shape_a: &ColliderShape3D,
    motor_a: &Motor,
    shape_b: &ColliderShape3D,
    motor_b: &Motor,
    simplex: &[SupportVertex; 4],
    simplex_len: usize,
) -> NarrowphaseContact {
    let mut verts = [SupportVertex::default(); MAX_EPA_VERTICES];
    let mut vert_count = expand_simplex_to_tetrahedron(
        shape_a,
        motor_a,
        shape_b,
        motor_b,
        simplex,
        simplex_len,
        &mut verts,
    );

    if vert_count < 4 {
        return fallback_axis_extract(shape_a, motor_a, shape_b, motor_b);
    }

    let tet_vol = dot3(
        sub3(verts[1].point, verts[0].point),
        cross3(
            sub3(verts[2].point, verts[0].point),
            sub3(verts[3].point, verts[0].point),
        ),
    )
    .abs();
    if tet_vol < 1e-9 {
        return fallback_axis_extract(shape_a, motor_a, shape_b, motor_b);
    }

    let interior_pt = [
        0.25 * (verts[0].point[0] + verts[1].point[0] + verts[2].point[0] + verts[3].point[0]),
        0.25 * (verts[0].point[1] + verts[1].point[1] + verts[2].point[1] + verts[3].point[1]),
        0.25 * (verts[0].point[2] + verts[1].point[2] + verts[2].point[2] + verts[3].point[2]),
    ];

    let mut faces = [EpaFace::default(); MAX_EPA_FACES];
    let init_triples = [(0u16, 1, 2), (0, 3, 1), (0, 2, 3), (1, 3, 2)];
    let mut face_count = 0usize;
    let mut fi_init = 0usize;
    while fi_init < 4 {
        let (a, b, c) = init_triples[fi_init];
        if let Some(f) = build_outward_face(&verts, a, b, c, interior_pt) {
            faces[face_count] = f;
            face_count += 1;
        } else {
            return fallback_axis_extract(shape_a, motor_a, shape_b, motor_b);
        }
        fi_init += 1;
    }

    const EPA_CONVERGE_EPS: f32 = 1e-4;
    const MAX_EPA_ITERS: usize = 32;

    let mut iter = 0usize;
    while iter < MAX_EPA_ITERS {
        iter += 1;

        let mut best_idx = usize::MAX;
        let mut best_dist = f32::MAX;
        let mut fi = 0usize;
        while fi < face_count {
            if faces[fi].active && faces[fi].dist < best_dist {
                best_dist = faces[fi].dist;
                best_idx = fi;
            }
            fi += 1;
        }
        if best_idx == usize::MAX {
            break;
        }

        let best_face = faces[best_idx];
        let sv = minkowski_support(shape_a, motor_a, shape_b, motor_b, best_face.normal);
        let sup_dist = dot3(sv.point, best_face.normal);
        if sup_dist - best_face.dist < EPA_CONVERGE_EPS || vert_count >= MAX_EPA_VERTICES {
            break;
        }

        let mut dup = false;
        let mut vi = 0usize;
        while vi < vert_count {
            if len_sq3(sub3(sv.point, verts[vi].point)) < 1e-10 {
                dup = true;
                break;
            }
            vi += 1;
        }
        if dup {
            break;
        }

        let mut visible = [false; MAX_EPA_FACES];
        let mut visible_count = 0usize;
        let mut active_count = 0usize;
        let vis_eps = 1e-5 * (1.0 + len3(sv.point));
        fi = 0;
        while fi < face_count {
            if faces[fi].active {
                active_count += 1;
                let p0 = verts[faces[fi].idx[0] as usize].point;
                if fi == best_idx || dot3(faces[fi].normal, sub3(sv.point, p0)) > vis_eps {
                    visible[fi] = true;
                    visible_count += 1;
                }
            }
            fi += 1;
        }

        let mut horizon = [(0u16, 0u16); MAX_EPA_FACES * 3];
        let mut horizon_len = 0usize;
        let mut abort_expand = false;

        fi = 0;
        while fi < face_count {
            if visible[fi] {
                let id = faces[fi].idx;
                let edges = [(id[0], id[1]), (id[1], id[2]), (id[2], id[0])];
                let mut ei = 0usize;
                while ei < 3 {
                    let (ea, eb) = edges[ei];
                    let mut hi = 0usize;
                    let mut cancelled = false;
                    while hi < horizon_len {
                        if horizon[hi] == (eb, ea) {
                            horizon[hi] = horizon[horizon_len - 1];
                            horizon_len -= 1;
                            cancelled = true;
                            break;
                        }
                        hi += 1;
                    }
                    if !cancelled {
                        if horizon_len < horizon.len() {
                            horizon[horizon_len] = (ea, eb);
                            horizon_len += 1;
                        } else {
                            abort_expand = true;
                            break;
                        }
                    }
                    ei += 1;
                }
            }
            if abort_expand {
                break;
            }
            fi += 1;
        }

        if abort_expand
            || horizon_len < 3
            || active_count - visible_count + horizon_len > MAX_EPA_FACES
        {
            break;
        }

        let new_v_idx = vert_count as u16;
        let saved_vert = verts[vert_count];
        verts[vert_count] = sv;

        let mut new_faces = [EpaFace::default(); MAX_EPA_FACES];
        let mut new_count = 0usize;
        let mut valid_expansion = true;
        let mut hi = 0usize;
        while hi < horizon_len {
            let (u, v) = horizon[hi];
            if let Some(nf) = build_outward_face(&verts, u, v, new_v_idx, interior_pt) {
                new_faces[new_count] = nf;
                new_count += 1;
            } else {
                valid_expansion = false;
                break;
            }
            hi += 1;
        }

        if !valid_expansion {
            verts[vert_count] = saved_vert;
            break;
        }

        vert_count += 1;
        fi = 0;
        while fi < face_count {
            if visible[fi] {
                faces[fi].active = false;
            }
            fi += 1;
        }

        let mut nfi = 0usize;
        let mut slot = 0usize;
        while nfi < new_count {
            while slot < MAX_EPA_FACES && faces[slot].active {
                slot += 1;
            }
            if slot >= MAX_EPA_FACES {
                break;
            }
            faces[slot] = new_faces[nfi];
            if slot >= face_count {
                face_count = slot + 1;
            }
            nfi += 1;
            slot += 1;
        }
    }

    let mut best_idx = usize::MAX;
    let mut best_dist = f32::MAX;
    let mut fi = 0usize;
    while fi < face_count {
        if faces[fi].active && faces[fi].dist >= -1e-4 && faces[fi].dist < best_dist {
            best_dist = faces[fi].dist;
            best_idx = fi;
        }
        fi += 1;
    }

    if best_idx == usize::MAX {
        return fallback_axis_extract(shape_a, motor_a, shape_b, motor_b);
    }

    let best_face = faces[best_idx];
    let v0 = verts[best_face.idx[0] as usize];
    let v1 = verts[best_face.idx[1] as usize];
    let v2 = verts[best_face.idx[2] as usize];
    let pen = best_face.dist.max(0.0);
    let proj = [
        best_face.normal[0] * best_face.dist,
        best_face.normal[1] * best_face.dist,
        best_face.normal[2] * best_face.dist,
    ];
    let (w0, w1, w2) = barycentric_weights(proj, v0.point, v1.point, v2.point);
    let point_a = [
        w0 * v0.sup_a[0] + w1 * v1.sup_a[0] + w2 * v2.sup_a[0],
        w0 * v0.sup_a[1] + w1 * v1.sup_a[1] + w2 * v2.sup_a[1],
        w0 * v0.sup_a[2] + w1 * v1.sup_a[2] + w2 * v2.sup_a[2],
    ];
    let point_b = [
        w0 * v0.sup_b[0] + w1 * v1.sup_b[0] + w2 * v2.sup_b[0],
        w0 * v0.sup_b[1] + w1 * v1.sup_b[1] + w2 * v2.sup_b[1],
        w0 * v0.sup_b[2] + w1 * v1.sup_b[2] + w2 * v2.sup_b[2],
    ];

    NarrowphaseContact {
        normal: best_face.normal,
        penetration: pen,
        point_a,
        point_b,
    }
}

fn fallback_axis_extract(
    shape_a: &ColliderShape3D,
    motor_a: &Motor,
    shape_b: &ColliderShape3D,
    motor_b: &Motor,
) -> NarrowphaseContact {
    let (ca, cb) = (motor_a.translation(), motor_b.translation());
    let c_diff = sub3(cb, ca);
    let c_dir = normalize3_or(c_diff, [0.0, 1.0, 0.0]);

    const DIRS: [[f32; 3]; 13] = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.70710677, 0.70710677, 0.0],
        [0.70710677, -0.70710677, 0.0],
        [0.70710677, 0.0, 0.70710677],
        [0.70710677, 0.0, -0.70710677],
        [0.0, 0.70710677, 0.70710677],
        [0.0, 0.70710677, -0.70710677],
        [0.57735026, 0.57735026, 0.57735026],
        [0.57735026, 0.57735026, -0.57735026],
        [0.57735026, -0.57735026, 0.57735026],
        [-0.57735026, 0.57735026, 0.57735026],
    ];

    let mut best_pen = f32::MAX;
    let mut best_normal = c_dir;
    let mut best_a = ca;
    let mut best_b = cb;

    let mut check_dir = |d: [f32; 3]| {
        let n = if dot3(d, c_diff) < 0.0 { neg3(d) } else { d };
        let sv = minkowski_support(shape_a, motor_a, shape_b, motor_b, n);
        let pen = dot3(sv.point, n);
        if pen > 0.0 && pen < best_pen {
            best_pen = pen;
            best_normal = n;
            best_a = sv.sup_a;
            best_b = sv.sup_b;
        }
    };

    check_dir(c_dir);
    let mut i = 0usize;
    while i < DIRS.len() {
        check_dir(DIRS[i]);
        i += 1;
    }
    if best_pen == f32::MAX {
        best_pen = 0.005;
    }

    NarrowphaseContact {
        normal: best_normal,
        penetration: best_pen,
        point_a: best_a,
        point_b: best_b,
    }
}

#[derive(Clone, Copy, Debug)]
struct SupportFace {
    verts: [[f32; 3]; MAX_POLY_VERTS],
    count: usize,
    normal: [f32; 3],
}

impl Default for SupportFace {
    #[inline]
    fn default() -> Self {
        Self {
            verts: [[0.0; 3]; MAX_POLY_VERTS],
            count: 0,
            normal: [0.0, 1.0, 0.0],
        }
    }
}

fn extract_support_face(
    shape: &ColliderShape3D,
    motor: &Motor,
    dir_world: [f32; 3],
) -> SupportFace {
    let mut out = SupportFace::default();
    let d_local = normalize3_or(
        motor.reverse().transform_vector(dir_world),
        [0.0, 1.0, 0.0],
    );

    match *shape {
        ColliderShape3D::Cuboid { half_extents } => {
            extract_box_face(motor, half_extents, half_extents, d_local, &mut out);
        }
        ColliderShape3D::SdfAnalytical {
            primitive:
                SdfPrimitive::RoundedBox {
                    half_extents,
                    bevel_radius,
                },
        } => {
            let outer = [
                half_extents[0] + bevel_radius,
                half_extents[1] + bevel_radius,
                half_extents[2] + bevel_radius,
            ];
            extract_box_face(motor, outer, half_extents, d_local, &mut out);
        }
        ColliderShape3D::Cylinder {
            radius,
            half_height,
        } => {
            if d_local[1].abs() > 0.85 {
                let sy = if d_local[1] >= 0.0 {
                    half_height
                } else {
                    -half_height
                };
                let n_local = if d_local[1] >= 0.0 {
                    [0.0, 1.0, 0.0]
                } else {
                    [0.0, -1.0, 0.0]
                };
                out.normal = normalize3_or(motor.transform_vector(n_local), [0.0, 1.0, 0.0]);
                const N_GON: usize = 8;
                let mut k = 0usize;
                while k < N_GON {
                    let angle = if d_local[1] >= 0.0 {
                        -(k as f32) * core::f32::consts::TAU / (N_GON as f32)
                    } else {
                        (k as f32) * core::f32::consts::TAU / (N_GON as f32)
                    };
                    let p_local = [radius * angle.cos(), sy, radius * angle.sin()];
                    out.verts[k] = motor.transform_point(p_local);
                    k += 1;
                }
                out.count = N_GON;
            } else {
                let radial = (d_local[0] * d_local[0] + d_local[2] * d_local[2]).sqrt();
                if radial > 0.85 {
                    let rx = d_local[0] / radial * radius;
                    let rz = d_local[2] / radial * radius;
                    out.normal = normalize3_or(
                        motor.transform_vector([d_local[0] / radial, 0.0, d_local[2] / radial]),
                        [1.0, 0.0, 0.0],
                    );
                    out.verts[0] = motor.transform_point([rx, -half_height, rz]);
                    out.verts[1] = motor.transform_point([rx, half_height, rz]);
                    out.count = 2;
                } else {
                    out.verts[0] = shape.support_point_world(motor, dir_world);
                    out.normal = normalize3_or(dir_world, [0.0, 1.0, 0.0]);
                    out.count = 1;
                }
            }
        }
        ColliderShape3D::ConvexHull {
            ref points,
            point_count,
        } => {
            let count = (point_count as usize).min(MAX_CONVEX_HULL_POINTS);
            if count == 0 {
                return out;
            }
            let mut max_proj = f32::MIN;
            let mut i = 0usize;
            while i < count {
                let p = dot3(points[i], d_local);
                if p > max_proj {
                    max_proj = p;
                }
                i += 1;
            }
            let tol = 1e-3 * (1.0 + max_proj.abs());
            let mut face_pts = [[0.0f32; 3]; MAX_CONVEX_HULL_POINTS];
            let mut face_len = 0usize;
            i = 0;
            while i < count {
                if dot3(points[i], d_local) >= max_proj - tol {
                    let mut dup = false;
                    let mut k = 0usize;
                    while k < face_len {
                        if len_sq3(sub3(points[i], face_pts[k])) < 1e-8 {
                            dup = true;
                            break;
                        }
                        k += 1;
                    }
                    if !dup && face_len < MAX_CONVEX_HULL_POINTS {
                        face_pts[face_len] = points[i];
                        face_len += 1;
                    }
                }
                i += 1;
            }
            if face_len >= 3 {
                let mut centroid = [0.0f32; 3];
                let mut k = 0usize;
                while k < face_len {
                    centroid[0] += face_pts[k][0];
                    centroid[1] += face_pts[k][1];
                    centroid[2] += face_pts[k][2];
                    k += 1;
                }
                let inv = 1.0 / (face_len as f32);
                centroid = [centroid[0] * inv, centroid[1] * inv, centroid[2] * inv];
                let u = orthogonal_vec3(d_local);
                let v = cross3(d_local, u);
                let mut angles = [0.0f32; MAX_CONVEX_HULL_POINTS];
                k = 0;
                while k < face_len {
                    let rel = sub3(face_pts[k], centroid);
                    angles[k] = dot3(rel, v).atan2(dot3(rel, u));
                    k += 1;
                }
                // Insertion sort CCW around `d_local`.
                let mut a = 1usize;
                while a < face_len {
                    let key_ang = angles[a];
                    let key_pt = face_pts[a];
                    let mut b = a;
                    while b > 0 && angles[b - 1] > key_ang {
                        angles[b] = angles[b - 1];
                        face_pts[b] = face_pts[b - 1];
                        b -= 1;
                    }
                    angles[b] = key_ang;
                    face_pts[b] = key_pt;
                    a += 1;
                }
                out.count = face_len.min(MAX_POLY_VERTS);
                k = 0;
                while k < out.count {
                    out.verts[k] = motor.transform_point(face_pts[k]);
                    k += 1;
                }
                out.normal = normalize3_or(motor.transform_vector(d_local), [0.0, 1.0, 0.0]);
            } else {
                out.count = face_len.min(MAX_POLY_VERTS);
                let mut k = 0usize;
                while k < out.count {
                    out.verts[k] = motor.transform_point(face_pts[k]);
                    k += 1;
                }
                out.normal = normalize3_or(motor.transform_vector(d_local), [0.0, 1.0, 0.0]);
            }
        }
        _ => {
            out.verts[0] = shape.support_point_world(motor, dir_world);
            out.normal = normalize3_or(dir_world, [0.0, 1.0, 0.0]);
            out.count = 1;
        }
    }

    out
}

#[inline]
fn extract_box_face(
    motor: &Motor,
    normal_extents: [f32; 3],
    tangent_extents: [f32; 3],
    d_local: [f32; 3],
    out: &mut SupportFace,
) {
    let ax = d_local[0].abs();
    let ay = d_local[1].abs();
    let az = d_local[2].abs();
    let (hx, hy, hz) = (tangent_extents[0], tangent_extents[1], tangent_extents[2]);

    let (local_verts, local_n) = if ax >= ay && ax >= az {
        if d_local[0] >= 0.0 {
            let sx = normal_extents[0];
            (
                [
                    [sx, -hy, -hz],
                    [sx, hy, -hz],
                    [sx, hy, hz],
                    [sx, -hy, hz],
                ],
                [1.0, 0.0, 0.0],
            )
        } else {
            let sx = -normal_extents[0];
            (
                [
                    [sx, -hy, hz],
                    [sx, hy, hz],
                    [sx, hy, -hz],
                    [sx, -hy, -hz],
                ],
                [-1.0, 0.0, 0.0],
            )
        }
    } else if ay >= az {
        if d_local[1] >= 0.0 {
            let sy = normal_extents[1];
            (
                [
                    [-hx, sy, -hz],
                    [-hx, sy, hz],
                    [hx, sy, hz],
                    [hx, sy, -hz],
                ],
                [0.0, 1.0, 0.0],
            )
        } else {
            let sy = -normal_extents[1];
            (
                [
                    [-hx, sy, hz],
                    [-hx, sy, -hz],
                    [hx, sy, -hz],
                    [hx, sy, hz],
                ],
                [0.0, -1.0, 0.0],
            )
        }
    } else if d_local[2] >= 0.0 {
        let sz = normal_extents[2];
        (
            [
                [-hx, -hy, sz],
                [hx, -hy, sz],
                [hx, hy, sz],
                [-hx, hy, sz],
            ],
            [0.0, 0.0, 1.0],
        )
    } else {
        let sz = -normal_extents[2];
        (
            [
                [hx, -hy, sz],
                [-hx, -hy, sz],
                [-hx, hy, sz],
                [hx, hy, sz],
            ],
            [0.0, 0.0, -1.0],
        )
    };

    out.count = 4;
    out.verts[0] = motor.transform_point(local_verts[0]);
    out.verts[1] = motor.transform_point(local_verts[1]);
    out.verts[2] = motor.transform_point(local_verts[2]);
    out.verts[3] = motor.transform_point(local_verts[3]);
    out.normal = normalize3_or(motor.transform_vector(local_n), [0.0, 1.0, 0.0]);
}

/// Clips the incident support polygon against the reference support polygon's side planes
/// using Sutherland-Hodgman clipping and reduces to at most 4 area-maximizing contact points.
fn clip_support_faces_manifold(
    shape_a: &ColliderShape3D,
    motor_a: &Motor,
    shape_b: &ColliderShape3D,
    motor_b: &Motor,
    primary: NarrowphaseContact,
) -> NarrowphaseManifold {
    let face_a = extract_support_face(shape_a, motor_a, primary.normal);
    let face_b = extract_support_face(shape_b, motor_b, neg3(primary.normal));

    if face_a.count < 2 || face_b.count < 2 {
        return NarrowphaseManifold::from_single(primary, 1);
    }

    let align_a = dot3(face_a.normal, primary.normal).abs();
    let align_b = dot3(face_b.normal, primary.normal).abs();

    let (ref_is_a, mut ref_face, inc_face) = if face_a.count >= 3
        && (align_a >= align_b || face_b.count < 3)
    {
        (true, face_a, face_b)
    } else if face_b.count >= 3 {
        (false, face_b, face_a)
    } else {
        return NarrowphaseManifold::from_single(primary, 1);
    };

    // Ensure reference polygon winding is CCW around its outward normal.
    let poly_n = cross3(
        sub3(ref_face.verts[1], ref_face.verts[0]),
        sub3(ref_face.verts[2], ref_face.verts[0]),
    );
    if dot3(poly_n, ref_face.normal) < 0.0 {
        ref_face.verts[..ref_face.count].reverse();
    }

    let mut poly_a = [[0.0f32; 3]; MAX_POLY_VERTS];
    let mut poly_b = [[0.0f32; 3]; MAX_POLY_VERTS];
    let mut poly_len = inc_face.count.min(MAX_POLY_VERTS);
    poly_a[..poly_len].copy_from_slice(&inc_face.verts[..poly_len]);

    let mut edge_idx = 0usize;
    while edge_idx < ref_face.count && poly_len > 0 {
        let v0 = ref_face.verts[edge_idx];
        let v1 = ref_face.verts[(edge_idx + 1) % ref_face.count];
        let edge = sub3(v1, v0);
        let inward = normalize3_or(cross3(ref_face.normal, edge), [0.0, 0.0, 0.0]);
        if len_sq3(inward) > 1e-10 {
            let mut out_len = 0usize;
            let mut j = 0usize;
            while j < poly_len {
                let prev = poly_a[(j + poly_len - 1) % poly_len];
                let curr = poly_a[j];
                let d_prev = dot3(sub3(prev, v0), inward);
                let d_curr = dot3(sub3(curr, v0), inward);
                const CLIP_EPS: f32 = -1e-5;
                if d_curr >= CLIP_EPS {
                    if d_prev < CLIP_EPS {
                        let denom = d_prev - d_curr;
                        let t = if denom.abs() > 1e-9 {
                            (d_prev / denom).clamp(0.0, 1.0)
                        } else {
                            0.5
                        };
                        if out_len < MAX_POLY_VERTS {
                            poly_b[out_len] = [
                                prev[0] + (curr[0] - prev[0]) * t,
                                prev[1] + (curr[1] - prev[1]) * t,
                                prev[2] + (curr[2] - prev[2]) * t,
                            ];
                            out_len += 1;
                        }
                    }
                    if out_len < MAX_POLY_VERTS {
                        poly_b[out_len] = curr;
                        out_len += 1;
                    }
                } else if d_prev >= CLIP_EPS {
                    let denom = d_prev - d_curr;
                    let t = if denom.abs() > 1e-9 {
                        (d_prev / denom).clamp(0.0, 1.0)
                    } else {
                        0.5
                    };
                    if out_len < MAX_POLY_VERTS {
                        poly_b[out_len] = [
                            prev[0] + (curr[0] - prev[0]) * t,
                            prev[1] + (curr[1] - prev[1]) * t,
                            prev[2] + (curr[2] - prev[2]) * t,
                        ];
                        out_len += 1;
                    }
                }
                j += 1;
            }
            poly_len = out_len;
            poly_a[..poly_len].copy_from_slice(&poly_b[..poly_len]);
        }
        edge_idx += 1;
    }

    if poly_len == 0 {
        return NarrowphaseManifold::from_single(primary, 1);
    }

    let ref_origin = ref_face.verts[0];
    let mut cands = [NarrowphaseManifoldPoint::default(); MAX_POLY_VERTS];
    let mut cand_count = 0usize;
    let mut max_cand_pen = 0.0f32;
    let mut k = 0usize;
    while k < poly_len {
        let p = poly_a[k];
        let sep = dot3(sub3(p, ref_origin), ref_face.normal);
        let depth = -sep;
        if depth >= -1e-4 {
            let pen = depth.max(0.0);
            if pen > max_cand_pen {
                max_cand_pen = pen;
            }
            let p_ref = [
                p[0] + ref_face.normal[0] * depth,
                p[1] + ref_face.normal[1] * depth,
                p[2] + ref_face.normal[2] * depth,
            ];
            let (point_a, point_b) = if ref_is_a { (p_ref, p) } else { (p, p_ref) };
            // Deduplicate clipped corners within 1mm.
            let mut dup = false;
            let mut c_idx = 0usize;
            while c_idx < cand_count {
                let mp_existing = midpoint3(cands[c_idx].point_a, cands[c_idx].point_b);
                let mp_new = midpoint3(point_a, point_b);
                if len_sq3(sub3(mp_existing, mp_new)) < 1e-6 {
                    if pen > cands[c_idx].penetration {
                        cands[c_idx] = NarrowphaseManifoldPoint {
                            point_a,
                            point_b,
                            penetration: pen,
                            feature_id: (c_idx as u32) + 1,
                        };
                    }
                    dup = true;
                    break;
                }
                c_idx += 1;
            }
            if !dup && cand_count < MAX_POLY_VERTS {
                cands[cand_count] = NarrowphaseManifoldPoint {
                    point_a,
                    point_b,
                    penetration: pen,
                    feature_id: (cand_count as u32) + 1,
                };
                cand_count += 1;
            }
        }
        k += 1;
    }

    if cand_count == 0 || (max_cand_pen < 1e-6 && primary.penetration > 1e-4) {
        return NarrowphaseManifold::from_single(primary, 1);
    }

    let mut out = NarrowphaseManifold {
        normal: primary.normal,
        points: [NarrowphaseManifoldPoint::default(); MAX_NARROWPHASE_POINTS],
        point_count: 0,
    };
    if cand_count <= MAX_NARROWPHASE_POINTS {
        out.point_count = cand_count;
        let mut i = 0usize;
        while i < cand_count {
            out.points[i] = cands[i];
            out.points[i].feature_id = (i as u32) + 1;
            i += 1;
        }
        return out;
    }

    reduce_candidates_to_4(&cands[..cand_count], primary.normal, &mut out);
    out
}

fn reduce_candidates_to_4(
    cands: &[NarrowphaseManifoldPoint],
    normal: [f32; 3],
    out: &mut NarrowphaseManifold,
) {
    let n = cands.len();
    let pos_of = |pt: &NarrowphaseManifoldPoint| midpoint3(pt.point_a, pt.point_b);

    // 0: deepest penetration point.
    let mut i0 = 0usize;
    let mut best_pen = cands[0].penetration;
    let mut k = 1usize;
    while k < n {
        if cands[k].penetration > best_pen {
            best_pen = cands[k].penetration;
            i0 = k;
        }
        k += 1;
    }
    let p0 = pos_of(&cands[i0]);

    // 1: point farthest from p0.
    let mut i1 = i0;
    let mut best_d2 = -1.0f32;
    k = 0;
    while k < n {
        if k != i0 {
            let d2 = len_sq3(sub3(pos_of(&cands[k]), p0));
            if d2 > best_d2 {
                best_d2 = d2;
                i1 = k;
            }
        }
        k += 1;
    }
    let p1 = pos_of(&cands[i1]);

    // 2: point maximizing signed triangle area with (p0, p1).
    let mut i2 = i1;
    let mut best_area = -1.0f32;
    let e01 = sub3(p1, p0);
    k = 0;
    while k < n {
        if k != i0 && k != i1 {
            let pk = pos_of(&cands[k]);
            let signed = dot3(cross3(e01, sub3(pk, p0)), normal).abs();
            if signed > best_area {
                best_area = signed;
                i2 = k;
            }
        }
        k += 1;
    }
    let p2 = pos_of(&cands[i2]);

    // 3: point maximizing area spread relative to triangle (p0, p1, p2).
    let mut i3 = i2;
    let mut best_quad = -1.0f32;
    let e12 = sub3(p2, p1);
    let e20 = sub3(p0, p2);
    k = 0;
    while k < n {
        if k != i0 && k != i1 && k != i2 {
            let pk = pos_of(&cands[k]);
            let a0 = dot3(cross3(e01, sub3(pk, p0)), normal).abs();
            let a1 = dot3(cross3(e12, sub3(pk, p1)), normal).abs();
            let a2 = dot3(cross3(e20, sub3(pk, p2)), normal).abs();
            let spread = a0.max(a1).max(a2);
            if spread > best_quad {
                best_quad = spread;
                i3 = k;
            }
        }
        k += 1;
    }

    let indices = [i0, i1, i2, i3];
    let mut out_len = 0usize;
    let mut slot = 0usize;
    while slot < 4 {
        let idx = indices[slot];
        let mut seen = false;
        let mut prev = 0usize;
        while prev < slot {
            if indices[prev] == idx {
                seen = true;
                break;
            }
            prev += 1;
        }
        if !seen {
            out.points[out_len] = cands[idx];
            out.points[out_len].feature_id = (out_len as u32) + 1;
            out_len += 1;
        }
        slot += 1;
    }
    out.point_count = out_len;
}

#[inline]
fn barycentric_weights(p: [f32; 3], a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> (f32, f32, f32) {
    let v0 = sub3(b, a);
    let v1 = sub3(c, a);
    let v2 = sub3(p, a);
    let d00 = dot3(v0, v0);
    let d01 = dot3(v0, v1);
    let d11 = dot3(v1, v1);
    let d20 = dot3(v2, v0);
    let d21 = dot3(v2, v1);
    let denom = d00 * d11 - d01 * d01;
    if denom.abs() < 1e-12 {
        return (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0);
    }
    let v = (d11 * d20 - d01 * d21) / denom;
    let w = (d00 * d21 - d01 * d20) / denom;
    let u = 1.0 - v - w;
    let uc = u.clamp(0.0, 1.0);
    let vc = v.clamp(0.0, 1.0);
    let wc = w.clamp(0.0, 1.0);
    let sum = uc + vc + wc;
    if sum > 1e-8 {
        (uc / sum, vc / sum, wc / sum)
    } else {
        (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
    }
}

#[inline]
fn midpoint3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        0.5 * (a[0] + b[0]),
        0.5 * (a[1] + b[1]),
        0.5 * (a[2] + b[2]),
    ]
}

#[inline]
fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn neg3(v: [f32; 3]) -> [f32; 3] {
    [-v[0], -v[1], -v[2]]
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

#[inline]
fn len3(v: [f32; 3]) -> f32 {
    len_sq3(v).sqrt()
}

#[inline]
fn normalize3_or(v: [f32; 3], fallback: [f32; 3]) -> [f32; 3] {
    let l = len3(v);
    if l < 1e-8 {
        fallback
    } else {
        [v[0] / l, v[1] / l, v[2] / l]
    }
}

#[inline]
fn orthogonal_vec3(v: [f32; 3]) -> [f32; 3] {
    if v[0].abs() < 0.9 {
        normalize3_or(cross3(v, [1.0, 0.0, 0.0]), [0.0, 1.0, 0.0])
    } else {
        normalize3_or(cross3(v, [0.0, 1.0, 0.0]), [0.0, 0.0, 1.0])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use etalon_render::spatial_math::pga::{motor_mul, motor_translate, rotor_from_axis_angle};

    #[test]
    fn gjk_and_narrowphase_detect_box_sphere_and_sdf_contacts() {
        let box_shape = ColliderShape3D::Cuboid {
            half_extents: [1.0, 1.0, 1.0],
        };
        let sphere_shape = ColliderShape3D::Sphere { radius: 0.6 };
        let m_box = Motor::identity();
        let m_sphere_hit = motor_translate([1.4, 0.0, 0.0]);
        let m_sphere_miss = motor_translate([2.0, 0.0, 0.0]);

        let c =
            compute_narrowphase_contact(&box_shape, &m_box, &sphere_shape, &m_sphere_hit).unwrap();
        assert!((c.penetration - 0.2).abs() < 0.05);
        assert!(c.normal[0] > 0.9);
        assert!(
            compute_narrowphase_contact(&box_shape, &m_box, &sphere_shape, &m_sphere_miss)
                .is_none()
        );

        let sdf_shape = ColliderShape3D::SdfAnalytical {
            primitive: SdfPrimitive::RoundedBox {
                half_extents: [0.9, 0.9, 0.9],
                bevel_radius: 0.1,
            },
        };
        let sdf_hit =
            compute_narrowphase_contact(&sdf_shape, &m_box, &sphere_shape, &m_sphere_hit).unwrap();
        assert!((sdf_hit.penetration - 0.2).abs() < 0.02);
        assert!(sdf_hit.normal[0] > 0.95);
    }

    #[test]
    fn epa_and_face_clipping_emit_four_point_manifold_for_rotated_boxes() {
        let floor = ColliderShape3D::Cuboid {
            half_extents: [10.0, 0.5, 10.0],
        };
        let crate_box = ColliderShape3D::Cuboid {
            half_extents: [0.5, 0.5, 0.5],
        };
        let m_floor = motor_translate([0.0, -0.5, 0.0]);
        let rot_y = Motor::from_rotor(rotor_from_axis_angle([0.0, 1.0, 0.0], 0.45));
        let m_crate = motor_mul(motor_translate([0.0, 0.47, 0.0]), rot_y).normalize();

        let manifold =
            compute_narrowphase_manifold(&floor, &m_floor, &crate_box, &m_crate).unwrap();
        assert_eq!(manifold.point_count, 4);
        assert!(manifold.normal[1] > 0.99);
        for i in 0..manifold.point_count {
            assert!((manifold.points[i].penetration - 0.03).abs() < 0.005);
        }
    }

    #[test]
    fn epa_resolves_oblique_rotated_box_normal_accurately() {
        let a = ColliderShape3D::Cuboid {
            half_extents: [1.0, 0.5, 1.0],
        };
        let b = ColliderShape3D::Cuboid {
            half_extents: [0.5, 0.5, 0.5],
        };
        let tilt = Motor::from_rotor(rotor_from_axis_angle([0.0, 0.0, 1.0], 0.35));
        let ma = tilt.normalize();
        let expected_n = ma.transform_vector([0.0, 1.0, 0.0]);
        let mb = motor_mul(
            motor_translate([
                expected_n[0] * 0.92,
                expected_n[1] * 0.92,
                expected_n[2] * 0.92,
            ]),
            tilt,
        )
        .normalize();

        let contact = compute_narrowphase_contact(&a, &ma, &b, &mb).unwrap();
        let align = dot3(contact.normal, expected_n);
        assert!(
            align > 0.99,
            "expected normal aligned with {expected_n:?}, got {:?} (dot={align})",
            contact.normal
        );
        assert!((contact.penetration - 0.08).abs() < 0.01);
    }
}
