//! 3D Swept Shape-Casting & Volume Overlap Queries (`query_sweep.rs`).
//!
//! Provides exact zero-heap 3D swept shape and overlap queries:
//! - [`cast_sphere`]: swept sphere time-of-impact query via Minkowski radius inflation,
//! - [`cast_capsule`]: swept vertical capsule time-of-impact query (used by `step_character_3d`),
//! - [`overlap_aabb`]: broadphase + narrowphase AABB overlap query.

use etalon_render::spatial_math::pga::{motor_translate, Motor};

use crate::physics3d::broadphase_bvh::{Aabb3D, BroadphaseBvh};
use crate::physics3d::gjk_epa::compute_narrowphase_contact;
use crate::physics3d::quad_bvh64::{collide_segment_capsule_triangle_block, TriangleBlockSoA4};
use crate::physics3d::query_ray::{normalize3, raycast_collider};
use crate::physics3d::sdf_collider::SdfPrimitive;
use crate::physics3d::shapes::ColliderShape3D;

/// Hit result returned by [`cast_sphere`] and [`cast_capsule`].
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShapeCastHit3D {
    /// Index of the hit collider.
    pub collider_id: u32,
    /// Travel distance along `dir` at initial contact (`0.0 <= toi <= max_dist`).
    pub toi: f32,
    /// Contact point in world space.
    pub point: [f32; 3],
    /// Outward surface normal in world space.
    pub normal: [f32; 3],
}

/// Casts a sphere of `radius` along `dir` up to `max_dist` by inflating target primitives by `radius`.
#[allow(clippy::too_many_arguments)]
pub fn cast_sphere<const MAX_LEAVES: usize>(
    bvh: &BroadphaseBvh<MAX_LEAVES>,
    shapes: &[ColliderShape3D],
    motors: &[Motor],
    center: [f32; 3],
    radius: f32,
    dir: [f32; 3],
    max_dist: f32,
    ignore_collider: Option<u32>,
) -> Option<ShapeCastHit3D> {
    let unit_dir = normalize3(dir);
    let sweep_aabb = Aabb3D::from_center_half_extents(center, [radius; 3]).union(
        &Aabb3D::from_center_half_extents(
            [
                center[0] + unit_dir[0] * max_dist,
                center[1] + unit_dir[1] * max_dist,
                center[2] + unit_dir[2] * max_dist,
            ],
            [radius; 3],
        ),
    );

    let mut candidates = [0u32; 128];
    let cand_count = bvh.overlap_aabb(&sweep_aabb, &mut candidates);

    let mut best_hit: Option<ShapeCastHit3D> = None;
    let mut best_toi = max_dist;

    let mut i = 0usize;
    while i < cand_count {
        let cid = candidates[i];
        i += 1;
        if Some(cid) == ignore_collider {
            continue;
        }
        let idx = cid as usize;
        if idx >= shapes.len() || idx >= motors.len() {
            continue;
        }

        // Inflate target shape by `radius` (Minkowski sum with sphere) and raycast!
        let inflated = match shapes[idx] {
            ColliderShape3D::Sphere { radius: r } => ColliderShape3D::Sphere { radius: r + radius },
            ColliderShape3D::Capsule {
                radius: r,
                half_height,
            } => ColliderShape3D::Capsule {
                radius: r + radius,
                half_height,
            },
            ColliderShape3D::Cuboid { half_extents } => ColliderShape3D::SdfAnalytical {
                primitive: SdfPrimitive::RoundedBox {
                    half_extents,
                    bevel_radius: radius,
                },
            },
            ColliderShape3D::Cylinder {
                radius: r,
                half_height,
            } => ColliderShape3D::Cylinder {
                radius: r + radius,
                half_height: half_height + radius,
            },
            ColliderShape3D::ConvexHull { .. } => {
                let he = shapes[idx].local_aabb().half_extents();
                ColliderShape3D::SdfAnalytical {
                    primitive: SdfPrimitive::RoundedBox {
                        half_extents: he,
                        bevel_radius: radius,
                    },
                }
            }
            ColliderShape3D::SdfAnalytical { primitive } => match primitive {
                SdfPrimitive::Sphere { radius: r } => ColliderShape3D::SdfAnalytical {
                    primitive: SdfPrimitive::Sphere { radius: r + radius },
                },
                SdfPrimitive::RoundedBox {
                    half_extents,
                    bevel_radius,
                } => ColliderShape3D::SdfAnalytical {
                    primitive: SdfPrimitive::RoundedBox {
                        half_extents,
                        bevel_radius: bevel_radius + radius,
                    },
                },
                SdfPrimitive::Capsule {
                    radius: r,
                    half_height,
                } => ColliderShape3D::SdfAnalytical {
                    primitive: SdfPrimitive::Capsule {
                        radius: r + radius,
                        half_height,
                    },
                },
                SdfPrimitive::Torus {
                    major_radius,
                    minor_radius,
                } => ColliderShape3D::SdfAnalytical {
                    primitive: SdfPrimitive::Torus {
                        major_radius,
                        minor_radius: minor_radius + radius,
                    },
                },
                SdfPrimitive::SmoothUnionPair {
                    center_a,
                    radius_a,
                    center_b,
                    radius_b,
                    blend_radius,
                } => ColliderShape3D::SdfAnalytical {
                    primitive: SdfPrimitive::SmoothUnionPair {
                        center_a,
                        radius_a: radius_a + radius,
                        center_b,
                        radius_b: radius_b + radius,
                        blend_radius,
                    },
                },
            },
        };

        if let Some((toi, normal)) =
            raycast_collider(center, unit_dir, best_toi, &inflated, &motors[idx])
        {
            if toi <= best_toi {
                best_toi = toi;
                let sphere_center_at_hit = [
                    center[0] + unit_dir[0] * toi,
                    center[1] + unit_dir[1] * toi,
                    center[2] + unit_dir[2] * toi,
                ];
                best_hit = Some(ShapeCastHit3D {
                    collider_id: cid,
                    toi,
                    point: [
                        sphere_center_at_hit[0] - normal[0] * radius,
                        sphere_center_at_hit[1] - normal[1] * radius,
                        sphere_center_at_hit[2] - normal[2] * radius,
                    ],
                    normal,
                });
            }
        }
    }

    best_hit
}

/// Casts a vertical 3D capsule (`radius`, `half_height`) along `dir` up to `max_dist`
/// using exact GJK segment-to-shape closest-distance queries and conservative advancement.
///
/// Unlike discrete multi-sphere proxies, a thin horizontal bar or sharp edge intersecting the
/// capsule cylinder anywhere along `[-half_height, +half_height]` is detected continuously
/// without tunneling gaps.
#[allow(clippy::too_many_arguments)]
pub fn cast_capsule<const MAX_LEAVES: usize>(
    bvh: &BroadphaseBvh<MAX_LEAVES>,
    shapes: &[ColliderShape3D],
    motors: &[Motor],
    center: [f32; 3],
    radius: f32,
    half_height: f32,
    dir: [f32; 3],
    max_dist: f32,
    ignore_collider: Option<u32>,
) -> Option<ShapeCastHit3D> {
    if !max_dist.is_finite() || max_dist <= 0.0 {
        return None;
    }
    let dir_len = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt();
    if dir_len < 1e-8 {
        return None;
    }
    let unit_dir = [dir[0] / dir_len, dir[1] / dir_len, dir[2] / dir_len];
    let ext = [radius, radius + half_height, radius];
    let sweep_aabb =
        Aabb3D::from_center_half_extents(center, ext).union(&Aabb3D::from_center_half_extents(
            [
                center[0] + unit_dir[0] * max_dist,
                center[1] + unit_dir[1] * max_dist,
                center[2] + unit_dir[2] * max_dist,
            ],
            ext,
        ));

    let mut candidates = [0u32; 128];
    let cand_count = bvh.overlap_aabb(&sweep_aabb, &mut candidates);

    let mut best_hit: Option<ShapeCastHit3D> = None;
    let mut best_toi = max_dist;
    let seg_shape = ColliderShape3D::Capsule {
        radius: 0.0,
        half_height: half_height.max(0.0),
    };
    let full_capsule = ColliderShape3D::Capsule {
        radius: radius.max(1e-4),
        half_height: half_height.max(0.0),
    };

    let mut ci = 0usize;
    while ci < cand_count {
        let cid = candidates[ci];
        ci += 1;
        if Some(cid) == ignore_collider {
            continue;
        }
        let idx = cid as usize;
        if idx >= shapes.len() || idx >= motors.len() {
            continue;
        }

        let target_shape = &shapes[idx];
        let target_motor = &motors[idx];
        let is_nonconvex_sdf = matches!(
            target_shape,
            ColliderShape3D::SdfAnalytical {
                primitive: SdfPrimitive::Torus { .. } | SdfPrimitive::SmoothUnionPair { .. }
            }
        );

        let mut t = 0.0f32;
        let max_iters = if is_nonconvex_sdf { 64 } else { 32 };
        let mut iter = 0usize;
        while iter < max_iters && t <= best_toi {
            iter += 1;
            let cur_center = [
                center[0] + unit_dir[0] * t,
                center[1] + unit_dir[1] * t,
                center[2] + unit_dir[2] * t,
            ];
            let cur_motor = motor_translate(cur_center);

            let (dist, pt_seg, pt_target, mut out_normal) = match *target_shape {
                ColliderShape3D::SdfAnalytical { ref primitive } => closest_segment_to_sdf(
                    cur_center,
                    half_height.max(0.0),
                    primitive,
                    target_motor,
                ),
                ColliderShape3D::Cuboid { half_extents } => closest_segment_to_cuboid(
                    cur_center,
                    half_height.max(0.0),
                    half_extents,
                    target_motor,
                ),
                _ => {
                    let (d, pa, pb, n) = gjk_segment_closest_distance(
                        &seg_shape,
                        &cur_motor,
                        target_shape,
                        target_motor,
                    );
                    (d, pa, pb, n)
                }
            };

            let gap = dist - radius;
            if gap <= 1e-4 {
                if dist <= 1e-4 {
                    if let Some(np) = compute_narrowphase_contact(
                        &full_capsule,
                        &cur_motor,
                        target_shape,
                        target_motor,
                    ) {
                        out_normal = [-np.normal[0], -np.normal[1], -np.normal[2]];
                    }
                }
                let approach = -(unit_dir[0] * out_normal[0]
                    + unit_dir[1] * out_normal[1]
                    + unit_dir[2] * out_normal[2]);
                if t == 0.0 && approach <= 1e-4 {
                    // Already tangent/separating at start (e.g. resting on floor during horizontal slide).
                    break;
                }
                let hit_point = if dist > 1e-5 {
                    pt_target
                } else {
                    [
                        pt_seg[0] - out_normal[0] * radius,
                        pt_seg[1] - out_normal[1] * radius,
                        pt_seg[2] - out_normal[2] * radius,
                    ]
                };
                if t <= best_toi {
                    best_toi = t;
                    best_hit = Some(ShapeCastHit3D {
                        collider_id: cid,
                        toi: t,
                        point: hit_point,
                        normal: out_normal,
                    });
                }
                break;
            }

            let approach = -(unit_dir[0] * out_normal[0]
                + unit_dir[1] * out_normal[1]
                + unit_dir[2] * out_normal[2]);
            if approach <= 1e-6 && !is_nonconvex_sdf {
                break;
            }

            let step = if is_nonconvex_sdf {
                gap.max(1e-4)
            } else {
                (gap / approach).max(1e-4)
            };
            t += step;
        }
    }

    best_hit
}

/// Sweeps a vertical capsule (`radius`, `half_height`) across cooked active-edge
/// [`TriangleBlockSoA4`] packets along `dir` up to `max_dist`, preventing coplanar seam snags.
#[allow(clippy::too_many_arguments)]
pub fn cast_capsule_triangle_blocks(
    blocks: &[TriangleBlockSoA4],
    center: [f32; 3],
    radius: f32,
    half_height: f32,
    dir: [f32; 3],
    max_dist: f32,
) -> Option<ShapeCastHit3D> {
    if blocks.is_empty() || !max_dist.is_finite() || max_dist <= 0.0 {
        return None;
    }
    let dir_len = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt();
    if dir_len < 1e-8 {
        return None;
    }
    let unit_dir = [dir[0] / dir_len, dir[1] / dir_len, dir[2] / dir_len];
    let step_len = (radius * 0.25).clamp(0.01, 0.05);
    let steps = ((max_dist / step_len).ceil() as usize).clamp(1, 256);
    let dt_t = max_dist / (steps as f32);

    let mut s = 0usize;
    while s <= steps {
        let t = (s as f32 * dt_t).min(max_dist);
        let seg_a = [
            center[0] + unit_dir[0] * t,
            center[1] - half_height + unit_dir[1] * t,
            center[2] + unit_dir[2] * t,
        ];
        let seg_b = [
            center[0] + unit_dir[0] * t,
            center[1] + half_height + unit_dir[1] * t,
            center[2] + unit_dir[2] * t,
        ];

        let mut bi = 0usize;
        while bi < blocks.len() {
            if let Some(hit) =
                collide_segment_capsule_triangle_block(&blocks[bi], seg_a, seg_b, radius)
            {
                let approach = -(unit_dir[0] * hit.normal[0]
                    + unit_dir[1] * hit.normal[1]
                    + unit_dir[2] * hit.normal[2]);
                if t == 0.0 && approach <= 1e-4 {
                    bi += 1;
                    continue;
                }
                // Refine interval `[prev_t, t]` via binary search when `s > 0`.
                let mut lo = if s > 0 {
                    ((s - 1) as f32 * dt_t).max(0.0)
                } else {
                    0.0
                };
                let mut hi = t;
                let mut best_tri = hit;
                if s > 0 {
                    let mut ref_it = 0usize;
                    while ref_it < 6 {
                        let mid = 0.5 * (lo + hi);
                        let ma = [
                            center[0] + unit_dir[0] * mid,
                            center[1] - half_height + unit_dir[1] * mid,
                            center[2] + unit_dir[2] * mid,
                        ];
                        let mb = [
                            center[0] + unit_dir[0] * mid,
                            center[1] + half_height + unit_dir[1] * mid,
                            center[2] + unit_dir[2] * mid,
                        ];
                        if let Some(mh) =
                            collide_segment_capsule_triangle_block(&blocks[bi], ma, mb, radius)
                        {
                            hi = mid;
                            best_tri = mh;
                        } else {
                            lo = mid;
                        }
                        ref_it += 1;
                    }
                }
                return Some(ShapeCastHit3D {
                    collider_id: best_tri.tri_id,
                    toi: hi,
                    point: best_tri.point_on_triangle,
                    normal: best_tri.normal,
                });
            }
            bi += 1;
        }
        s += 1;
    }

    None
}

fn closest_segment_to_sdf(
    center: [f32; 3],
    half_height: f32,
    sdf: &SdfPrimitive,
    motor_sdf: &Motor,
) -> (f32, [f32; 3], [f32; 3], [f32; 3]) {
    let mut best_s = 0.0f32;
    let mut best_d = f32::INFINITY;
    const SAMPLES: usize = 8;
    let mut i = 0usize;
    while i <= SAMPLES {
        let s = -half_height + (2.0 * half_height) * (i as f32) / (SAMPLES as f32);
        let p = [center[0], center[1] + s, center[2]];
        let (d, _) = sdf.evaluate_world(motor_sdf, p);
        if d < best_d {
            best_d = d;
            best_s = s;
        }
        i += 1;
    }

    // Golden-section search in local bracket around `best_s`.
    let step = (2.0 * half_height) / (SAMPLES as f32);
    let mut lo = (best_s - step).max(-half_height);
    let mut hi = (best_s + step).min(half_height);
    const INV_PHI: f32 = 0.618_033_98;
    let mut g_it = 0usize;
    while g_it < 10 && (hi - lo) > 1e-5 {
        let m1 = hi - INV_PHI * (hi - lo);
        let m2 = lo + INV_PHI * (hi - lo);
        let (d1, _) = sdf.evaluate_world(motor_sdf, [center[0], center[1] + m1, center[2]]);
        let (d2, _) = sdf.evaluate_world(motor_sdf, [center[0], center[1] + m2, center[2]]);
        if d1 < d2 {
            hi = m2;
        } else {
            lo = m1;
        }
        g_it += 1;
    }

    let opt_s = 0.5 * (lo + hi);
    let pt_seg = [center[0], center[1] + opt_s, center[2]];
    let (d_opt, n_out) = sdf.evaluate_world(motor_sdf, pt_seg);
    let pt_target = [
        pt_seg[0] - n_out[0] * d_opt,
        pt_seg[1] - n_out[1] * d_opt,
        pt_seg[2] - n_out[2] * d_opt,
    ];
    (d_opt.max(0.0), pt_seg, pt_target, n_out)
}

fn closest_segment_to_cuboid(
    center: [f32; 3],
    half_height: f32,
    he: [f32; 3],
    motor_box: &Motor,
) -> (f32, [f32; 3], [f32; 3], [f32; 3]) {
    let inv = motor_box.reverse();
    let p0 = inv.transform_point([center[0], center[1] - half_height, center[2]]);
    let p1 = inv.transform_point([center[0], center[1] + half_height, center[2]]);
    let dp = sub3(p1, p0);

    let mut cuts = [0.0f32; 8];
    cuts[0] = 0.0;
    cuts[1] = 1.0;
    let mut cut_len = 2usize;
    let mut k = 0usize;
    while k < 3 {
        if dp[k].abs() > 1e-8 {
            let s_neg = (-he[k] - p0[k]) / dp[k];
            if s_neg > 0.0 && s_neg < 1.0 {
                cuts[cut_len] = s_neg;
                cut_len += 1;
            }
            let s_pos = (he[k] - p0[k]) / dp[k];
            if s_pos > 0.0 && s_pos < 1.0 {
                cuts[cut_len] = s_pos;
                cut_len += 1;
            }
        }
        k += 1;
    }

    let mut i = 1usize;
    while i < cut_len {
        let val = cuts[i];
        let mut j = i;
        while j > 0 && cuts[j - 1] > val {
            cuts[j] = cuts[j - 1];
            j -= 1;
        }
        cuts[j] = val;
        i += 1;
    }

    let mut best_s = 0.0f32;
    let mut best_d2 = f32::INFINITY;
    let mut seg_idx = 0usize;
    while seg_idx + 1 < cut_len {
        let a = cuts[seg_idx];
        let b = cuts[seg_idx + 1];
        seg_idx += 1;
        if b - a < 1e-8 {
            continue;
        }
        let mid = 0.5 * (a + b);
        let mut quad_a = 0.0f32;
        let mut quad_b = 0.0f32;
        let mut axis = 0usize;
        while axis < 3 {
            let pm = p0[axis] + dp[axis] * mid;
            if pm > he[axis] {
                let c0 = p0[axis] - he[axis];
                quad_a += dp[axis] * dp[axis];
                quad_b += c0 * dp[axis];
            } else if pm < -he[axis] {
                let c0 = p0[axis] + he[axis];
                quad_a += dp[axis] * dp[axis];
                quad_b += c0 * dp[axis];
            }
            axis += 1;
        }
        let s_cand = if quad_a > 1e-12 {
            (-quad_b / quad_a).clamp(a, b)
        } else {
            mid
        };
        let p_c = [
            p0[0] + dp[0] * s_cand,
            p0[1] + dp[1] * s_cand,
            p0[2] + dp[2] * s_cand,
        ];
        let q_c = [
            p_c[0].clamp(-he[0], he[0]),
            p_c[1].clamp(-he[1], he[1]),
            p_c[2].clamp(-he[2], he[2]),
        ];
        let d2 = len_sq3(sub3(p_c, q_c));
        if d2 < best_d2 {
            best_d2 = d2;
            best_s = s_cand;
        }
    }

    let p_best = [
        p0[0] + dp[0] * best_s,
        p0[1] + dp[1] * best_s,
        p0[2] + dp[2] * best_s,
    ];
    let q_best = [
        p_best[0].clamp(-he[0], he[0]),
        p_best[1].clamp(-he[1], he[1]),
        p_best[2].clamp(-he[2], he[2]),
    ];
    let diff = sub3(p_best, q_best);
    let d = len_sq3(diff).sqrt();
    let n_local = if d > 1e-7 {
        [diff[0] / d, diff[1] / d, diff[2] / d]
    } else {
        let mut best_axis = 0usize;
        let mut best_margin = he[0] - p_best[0].abs();
        let mut ax = 1usize;
        while ax < 3 {
            let m = he[ax] - p_best[ax].abs();
            if m < best_margin {
                best_margin = m;
                best_axis = ax;
            }
            ax += 1;
        }
        let mut nl = [0.0f32; 3];
        nl[best_axis] = if p_best[best_axis] >= 0.0 { 1.0 } else { -1.0 };
        nl
    };
    (
        d,
        motor_box.transform_point(p_best),
        motor_box.transform_point(q_best),
        normalize3(motor_box.transform_vector(n_local)),
    )
}

#[derive(Clone, Copy, Default)]
struct DistVertex {
    point: [f32; 3],
    sup_a: [f32; 3],
    sup_b: [f32; 3],
}

fn gjk_segment_closest_distance(
    seg: &ColliderShape3D,
    motor_seg: &Motor,
    target: &ColliderShape3D,
    motor_target: &Motor,
) -> (f32, [f32; 3], [f32; 3], [f32; 3]) {
    let mut dir = sub3(motor_seg.translation(), motor_target.translation());
    if len_sq3(dir) < 1e-10 {
        dir = [0.0, 1.0, 0.0];
    }

    let support_pair = |d: [f32; 3]| -> DistVertex {
        let neg_d = [-d[0], -d[1], -d[2]];
        let sa = seg.support_point_world(motor_seg, d);
        let sb = target.support_point_world(motor_target, neg_d);
        DistVertex {
            point: sub3(sa, sb),
            sup_a: sa,
            sup_b: sb,
        }
    };

    let mut simplex = [DistVertex::default(); 4];
    simplex[0] = support_pair(dir);
    let mut len = 1usize;
    let mut closest_v = simplex[0].point;
    let mut closest_a = simplex[0].sup_a;
    let mut closest_b = simplex[0].sup_b;

    let mut iter = 0usize;
    while iter < 32 {
        iter += 1;
        let d2 = len_sq3(closest_v);
        if d2 < 1e-10 {
            return (0.0, closest_a, closest_b, normalize3(dir));
        }

        let search = [-closest_v[0], -closest_v[1], -closest_v[2]];
        let w = support_pair(search);

        let vw = dot3(closest_v, w.point);
        if d2 - vw <= 1e-8 * d2.max(1e-4) {
            let d = d2.sqrt();
            return (
                d,
                closest_a,
                closest_b,
                [closest_v[0] / d, closest_v[1] / d, closest_v[2] / d],
            );
        }

        let mut dup = false;
        let mut si = 0usize;
        while si < len {
            if len_sq3(sub3(w.point, simplex[si].point)) < 1e-10 {
                dup = true;
                break;
            }
            si += 1;
        }
        if dup {
            let d = d2.sqrt();
            return (
                d,
                closest_a,
                closest_b,
                [closest_v[0] / d, closest_v[1] / d, closest_v[2] / d],
            );
        }

        simplex[len] = w;
        len += 1;

        let (v, pa, pb, inside) = reduce_dist_simplex(&mut simplex, &mut len);
        closest_v = v;
        closest_a = pa;
        closest_b = pb;
        if inside {
            return (0.0, closest_a, closest_b, normalize3(search));
        }
    }

    let d = len_sq3(closest_v).sqrt();
    let n = if d > 1e-6 {
        [closest_v[0] / d, closest_v[1] / d, closest_v[2] / d]
    } else {
        [0.0, 1.0, 0.0]
    };
    (d, closest_a, closest_b, n)
}

fn reduce_dist_simplex(
    s: &mut [DistVertex; 4],
    len: &mut usize,
) -> ([f32; 3], [f32; 3], [f32; 3], bool) {
    match *len {
        1 => (s[0].point, s[0].sup_a, s[0].sup_b, false),
        2 => {
            let a = s[1];
            let b = s[0];
            let ab = sub3(b.point, a.point);
            let ab2 = dot3(ab, ab);
            if ab2 < 1e-12 {
                s[0] = a;
                *len = 1;
                return (a.point, a.sup_a, a.sup_b, false);
            }
            let t = (-dot3(a.point, ab) / ab2).clamp(0.0, 1.0);
            if t <= 1e-6 {
                s[0] = a;
                *len = 1;
                (a.point, a.sup_a, a.sup_b, false)
            } else if t >= 1.0 - 1e-6 {
                *len = 1;
                (b.point, b.sup_a, b.sup_b, false)
            } else {
                let u = 1.0 - t;
                (
                    add_weighted2(a.point, u, b.point, t),
                    add_weighted2(a.sup_a, u, b.sup_a, t),
                    add_weighted2(a.sup_b, u, b.sup_b, t),
                    false,
                )
            }
        }
        3 => {
            let (wa, wb, wc, pt) = origin_closest_triangle(s[2].point, s[1].point, s[0].point);
            let pa = add_weighted3(s[2].sup_a, wa, s[1].sup_a, wb, s[0].sup_a, wc);
            let pb = add_weighted3(s[2].sup_b, wa, s[1].sup_b, wb, s[0].sup_b, wc);
            let verts = [s[0], s[1], s[2]];
            let weights = [wc, wb, wa];
            let mut out_len = 0usize;
            let mut k = 0usize;
            while k < 3 {
                if weights[k] > 1e-7 {
                    s[out_len] = verts[k];
                    out_len += 1;
                }
                k += 1;
            }
            if out_len == 0 {
                s[0] = verts[2];
                out_len = 1;
            }
            *len = out_len;
            (pt, pa, pb, false)
        }
        4 => {
            let faces = [
                (3usize, 2, 1, 0usize),
                (3, 1, 0, 2),
                (3, 0, 2, 1),
                (2, 1, 0, 3),
            ];
            let mut any_visible = false;
            let mut any_nondeg = false;
            let mut best_d2 = f32::INFINITY;
            let mut best_face = (0usize, 1usize, 2usize);
            let mut best_w = (1.0f32, 0.0f32, 0.0f32);
            let mut best_pt = s[3].point;

            let mut fi = 0usize;
            while fi < 4 {
                let (i0, i1, i2, opp) = faces[fi];
                fi += 1;
                let a = s[i0].point;
                let b = s[i1].point;
                let c = s[i2].point;
                let mut n = cross3(sub3(b, a), sub3(c, a));
                if len_sq3(n) > 1e-12 {
                    any_nondeg = true;
                    if dot3(n, sub3(s[opp].point, a)) > 0.0 {
                        n = [-n[0], -n[1], -n[2]];
                    }
                    // Origin lies strictly outside this face if dot(n, -a) > 0.
                    if dot3(n, a) < 0.0 {
                        any_visible = true;
                        let (w0, w1, w2, pt) = origin_closest_triangle(a, b, c);
                        let d2 = len_sq3(pt);
                        if d2 < best_d2 {
                            best_d2 = d2;
                            best_face = (i0, i1, i2);
                            best_w = (w0, w1, w2);
                            best_pt = pt;
                        }
                    }
                }
            }

            if any_nondeg && !any_visible {
                // Origin is inside the tetrahedron.
                let pa = scale_sum4(s[0].sup_a, s[1].sup_a, s[2].sup_a, s[3].sup_a);
                let pb = scale_sum4(s[0].sup_b, s[1].sup_b, s[2].sup_b, s[3].sup_b);
                return ([0.0; 3], pa, pb, true);
            }

            if !any_visible {
                // Degenerate coplanar 4-simplex fallback: pick closest among faces.
                let (i0, i1, i2, _) = faces[0];
                let (w0, w1, w2, pt) =
                    origin_closest_triangle(s[i0].point, s[i1].point, s[i2].point);
                best_face = (i0, i1, i2);
                best_w = (w0, w1, w2);
                best_pt = pt;
            }

            let v0 = s[best_face.0];
            let v1 = s[best_face.1];
            let v2 = s[best_face.2];
            let (w0, w1, w2) = best_w;
            let pa = add_weighted3(v0.sup_a, w0, v1.sup_a, w1, v2.sup_a, w2);
            let pb = add_weighted3(v0.sup_b, w0, v1.sup_b, w1, v2.sup_b, w2);

            let verts = [v2, v1, v0];
            let weights = [w2, w1, w0];
            let mut out_len = 0usize;
            let mut k = 0usize;
            while k < 3 {
                if weights[k] > 1e-7 {
                    s[out_len] = verts[k];
                    out_len += 1;
                }
                k += 1;
            }
            if out_len == 0 {
                s[0] = v0;
                out_len = 1;
            }
            *len = out_len;
            (best_pt, pa, pb, false)
        }
        _ => ([0.0; 3], [0.0; 3], [0.0; 3], false),
    }
}

/// Exact Voronoi closest-point weights `(wa, wb, wc)` on triangle `(a, b, c)` to origin `[0, 0, 0]`.
#[inline]
fn origin_closest_triangle(a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> (f32, f32, f32, [f32; 3]) {
    let ab = sub3(b, a);
    let ac = sub3(c, a);
    let ap = [-a[0], -a[1], -a[2]];

    let d1 = dot3(ab, ap);
    let d2 = dot3(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return (1.0, 0.0, 0.0, a);
    }

    let bp = [-b[0], -b[1], -b[2]];
    let d3 = dot3(ab, bp);
    let d4 = dot3(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return (0.0, 1.0, 0.0, b);
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3).max(1e-12);
        return (1.0 - v, v, 0.0, add_weighted2(a, 1.0 - v, b, v));
    }

    let cp = [-c[0], -c[1], -c[2]];
    let d5 = dot3(ab, cp);
    let d6 = dot3(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return (0.0, 0.0, 1.0, c);
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6).max(1e-12);
        return (1.0 - w, 0.0, w, add_weighted2(a, 1.0 - w, c, w));
    }

    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6)).max(1e-12);
        return (0.0, 1.0 - w, w, add_weighted2(b, 1.0 - w, c, w));
    }

    let denom = 1.0 / (va + vb + vc).max(1e-12);
    let v = vb * denom;
    let w = vc * denom;
    let u = 1.0 - v - w;
    (u, v, w, add_weighted3(a, u, b, v, c, w))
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

#[inline]
fn add_weighted2(a: [f32; 3], wa: f32, b: [f32; 3], wb: f32) -> [f32; 3] {
    [
        a[0] * wa + b[0] * wb,
        a[1] * wa + b[1] * wb,
        a[2] * wa + b[2] * wb,
    ]
}

#[inline]
fn add_weighted3(a: [f32; 3], wa: f32, b: [f32; 3], wb: f32, c: [f32; 3], wc: f32) -> [f32; 3] {
    [
        a[0] * wa + b[0] * wb + c[0] * wc,
        a[1] * wa + b[1] * wb + c[1] * wc,
        a[2] * wa + b[2] * wb + c[2] * wc,
    ]
}

#[inline]
fn scale_sum4(a: [f32; 3], b: [f32; 3], c: [f32; 3], d: [f32; 3]) -> [f32; 3] {
    [
        0.25 * (a[0] + b[0] + c[0] + d[0]),
        0.25 * (a[1] + b[1] + c[1] + d[1]),
        0.25 * (a[2] + b[2] + c[2] + d[2]),
    ]
}

/// Convenience wrapper returning all collider IDs overlapping `query_aabb`.
#[inline]
pub fn overlap_aabb<const MAX_LEAVES: usize>(
    bvh: &BroadphaseBvh<MAX_LEAVES>,
    query_aabb: &Aabb3D,
    out_collider_ids: &mut [u32],
) -> usize {
    bvh.overlap_aabb(query_aabb, out_collider_ids)
}

#[cfg(test)]
mod tests {
    use super::*;
    use etalon_render::spatial_math::pga::motor_translate;

    #[test]
    fn capsule_and_sphere_casts_and_aabb_overlap_succeed() {
        let shapes = [ColliderShape3D::SdfAnalytical {
            primitive: SdfPrimitive::Sphere { radius: 1.0 },
        }];
        let motors = [motor_translate([0.0, 0.0, 5.0])];
        let mut bvh = BroadphaseBvh::<16>::new(0.1);
        bvh.insert(0, shapes[0].world_aabb(&motors[0])).unwrap();

        let c_hit = cast_capsule(
            &bvh,
            &shapes,
            &motors,
            [0.0, 0.0, 0.0],
            0.5,
            0.5,
            [0.0, 0.0, 1.0],
            10.0,
            None,
        )
        .unwrap();
        assert!((c_hit.toi - 3.5).abs() < 1e-2);

        let mut overlaps = [u32::MAX; 4];
        let count = overlap_aabb(
            &bvh,
            &Aabb3D::from_center_half_extents([0.0, 0.0, 5.0], [0.5, 0.5, 0.5]),
            &mut overlaps,
        );
        assert_eq!(count, 1);
        assert_eq!(overlaps[0], 0);
    }

    #[test]
    fn swept_gjk_capsule_cast_catches_mid_shaft_thin_bar() {
        // Tall capsule with half_height=1.0, radius=0.25 -> top/bottom/center proxies would be at y=-1, 0, +1.
        // Place a thin horizontal bar right between proxies at y=0.52 (height 0.02), which 3-sphere misses!
        let shapes = [ColliderShape3D::Cuboid {
            half_extents: [1.0, 0.01, 0.05],
        }];
        let motors = [motor_translate([0.0, 0.52, 3.0])];
        let mut bvh = BroadphaseBvh::<16>::new(0.1);
        bvh.insert(0, shapes[0].world_aabb(&motors[0])).unwrap();

        let hit = cast_capsule(
            &bvh,
            &shapes,
            &motors,
            [0.0, 0.0, 0.0],
            0.25,
            1.0,
            [0.0, 0.0, 1.0],
            10.0,
            None,
        )
        .expect("exact swept GJK capsule cast must hit thin bar at y=0.52");
        // Distance to box Z face at 3.0 - 0.05 = 2.95 minus capsule radius 0.25 -> 2.70 m!
        assert!(
            (hit.toi - 2.70).abs() < 5e-3,
            "expected toi ~ 2.70, got {}",
            hit.toi
        );
        assert!(hit.normal[2] < -0.95);
    }
}
