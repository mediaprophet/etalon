// Copyright (c) 2026 Timothy Charles Holborn. Licensed under CC BY-NC-ND 4.0
//! Narrowphase OBB-vs-triangle SAT, swept capsule-vs-triangle cast, and contact deduplication
//! helpers for [`super::trimesh::StaticTriMeshBvh`].

use etalon_render::spatial_math::pga::Motor;

use crate::physics3d::quad_bvh64::{
    closest_point_on_triangle_with_feature, closest_segment_to_triangle, TriVoronoiFeature,
    TriangleBlockContact, TriangleBlockSoA4,
};
use crate::physics3d::query_sweep::ShapeCastHit3D;

/// Evaluates deepest oriented cuboid (OBB) vs [`TriangleBlockSoA4`] contact via 13-axis SAT.
pub fn collide_obb_triangle_block(
    block: &TriangleBlockSoA4,
    motor: &Motor,
    half_extents: [f32; 3],
) -> Option<TriangleBlockContact> {
    let inv = motor.reverse();
    let n_lanes = (block.count as usize).min(4);
    let mut best: Option<TriangleBlockContact> = None;

    let mut lane = 0usize;
    while lane < n_lanes {
        let a_w = [block.v0x[lane], block.v0y[lane], block.v0z[lane]];
        let b_w = [block.v1x[lane], block.v1y[lane], block.v1z[lane]];
        let c_w = [block.v2x[lane], block.v2y[lane], block.v2z[lane]];
        let fn_w = [block.nx[lane], block.ny[lane], block.nz[lane]];

        let a = inv.transform_point(a_w);
        let b = inv.transform_point(b_w);
        let c = inv.transform_point(c_w);
        let fn_l = inv.transform_vector(fn_w);

        // Reject triangles facing strictly away from the box center (prevents back-side snag).
        if dot3(sub3([0.0; 3], a), fn_l) < -r_along(half_extents, fn_l) {
            lane += 1;
            continue;
        }

        let e0 = sub3(b, a);
        let e1 = sub3(c, b);
        let e2 = sub3(a, c);
        let mut axes = [[0.0f32; 3]; 13];
        axes[0] = [1.0, 0.0, 0.0];
        axes[1] = [0.0, 1.0, 0.0];
        axes[2] = [0.0, 0.0, 1.0];
        axes[3] = fn_l;
        let box_axes = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let tri_edges = [e0, e1, e2];
        let mut ai = 4usize;
        for ba in box_axes {
            for te in tri_edges {
                axes[ai] = cross3(ba, te);
                ai += 1;
            }
        }

        let mut separated = false;
        let mut min_overlap = f32::INFINITY;
        let mut best_axis = fn_l;
        let mut k = 0usize;
        while k < 13 {
            let ax_raw = axes[k];
            let ax_len_sq = dot3(ax_raw, ax_raw);
            k += 1;
            if ax_len_sq < 1e-10 {
                continue;
            }
            let inv_l = ax_len_sq.sqrt().recip();
            let ax = [ax_raw[0] * inv_l, ax_raw[1] * inv_l, ax_raw[2] * inv_l];
            let r = r_along(half_extents, ax);
            let pa = dot3(a, ax);
            let pb = dot3(b, ax);
            let pc = dot3(c, ax);
            let t_min = pa.min(pb).min(pc);
            let t_max = pa.max(pb).max(pc);
            if t_min >= r || t_max <= -r {
                separated = true;
                break;
            }
            // Minimum translation distance (MTD) to push the OBB out of the triangle.
            let push_pos = t_max + r;
            let push_neg = r - t_min;
            let (overlap, signed_ax) = if push_pos <= push_neg {
                (push_pos, ax)
            } else {
                (push_neg, [-ax[0], -ax[1], -ax[2]])
            };
            if overlap < min_overlap {
                min_overlap = overlap;
                best_axis = signed_ax;
            }
        }

        if !separated && min_overlap > 0.0 {
            let (q_l, feat) = closest_point_on_triangle_with_feature([0.0; 3], a, b, c);
            let mask = block.active_edge_mask[lane];
            let active = match feat {
                TriVoronoiFeature::Face => false,
                TriVoronoiFeature::Edge(e) => (mask & (1u8 << e)) != 0,
                TriVoronoiFeature::Vertex(v) => (mask & (1u8 << (3 + v))) != 0,
            };
            let n_l = if active { best_axis } else { fn_l };
            if !active && dot3(n_l, sub3([0.0; 3], q_l)) < -r_along(half_extents, n_l) {
                lane += 1;
                continue;
            }
            let pen = if active {
                min_overlap
            } else {
                let d_face = dot3(sub3([0.0; 3], a), fn_l);
                (r_along(half_extents, fn_l) - d_face).max(0.0)
            };
            if pen <= 0.0 {
                lane += 1;
                continue;
            }
            let n_w = normalize3_or(motor.transform_vector(n_l), fn_w);
            let cand = TriangleBlockContact {
                tri_id: block.tri_ids[lane],
                normal: n_w,
                penetration: pen,
                point_on_triangle: motor.transform_point(q_l),
                edge_filtered: !active && feat != TriVoronoiFeature::Face,
            };
            if best.map(|p| cand.penetration > p.penetration).unwrap_or(true) {
                best = Some(cand);
            }
        }
        lane += 1;
    }
    best
}

/// Sweeps a vertical capsule against a single triangle lane with front-face filtering and bisection.
#[allow(clippy::too_many_arguments)]
pub(crate) fn cast_capsule_single_triangle(
    blk: &TriangleBlockSoA4,
    lane: usize,
    center: [f32; 3],
    radius: f32,
    half_height: f32,
    unit_dir: [f32; 3],
    max_dist: f32,
) -> Option<ShapeCastHit3D> {
    let a = [blk.v0x[lane], blk.v0y[lane], blk.v0z[lane]];
    let b = [blk.v1x[lane], blk.v1y[lane], blk.v1z[lane]];
    let c = [blk.v2x[lane], blk.v2y[lane], blk.v2z[lane]];
    let face_n = [blk.nx[lane], blk.ny[lane], blk.nz[lane]];
    // Back-face cull sweeps moving with the outward normal so capsules under decks never snap up.
    if dot3(face_n, unit_dir) >= -1e-5 {
        return None;
    }
    let mask = blk.active_edge_mask[lane];

    let step_len = (radius * 0.25).clamp(0.015, 0.08);
    let steps = ((max_dist / step_len).ceil() as usize).clamp(1, 256);
    let dt_t = max_dist / (steps as f32);

    let eval_at = |t: f32| -> Option<(f32, [f32; 3], [f32; 3])> {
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
        let (seg_pt, tri_pt, feat) = closest_segment_to_triangle(seg_a, seg_b, a, b, c, face_n);
        let diff = sub3(seg_pt, tri_pt);
        let d2 = dot3(diff, diff);
        if d2 >= radius * radius {
            return None;
        }
        let plane_dist = dot3(diff, face_n);
        if plane_dist < -radius {
            return None;
        }
        let active = match feat {
            TriVoronoiFeature::Face => false,
            TriVoronoiFeature::Edge(e) => (mask & (1u8 << e)) != 0,
            TriVoronoiFeature::Vertex(v) => (mask & (1u8 << (3 + v))) != 0,
        };
        let n = if active {
            let d = d2.sqrt();
            if d > 1e-6 {
                [diff[0] / d, diff[1] / d, diff[2] / d]
            } else {
                face_n
            }
        } else {
            face_n
        };
        if dot3(n, unit_dir) >= -1e-5 {
            return None;
        }
        Some((t, tri_pt, n))
    };

    let mut s = 0usize;
    while s <= steps {
        let t = (s as f32 * dt_t).min(max_dist);
        if let Some((hit_t, tri_pt, n)) = eval_at(t) {
            let mut best = (hit_t, tri_pt, n);
            if s > 0 {
                let mut lo = ((s - 1) as f32 * dt_t).max(0.0);
                let mut hi = hit_t;
                let mut it = 0usize;
                while it < 8 {
                    let mid = 0.5 * (lo + hi);
                    if let Some(mh) = eval_at(mid) {
                        hi = mid;
                        best = mh;
                    } else {
                        lo = mid;
                    }
                    it += 1;
                }
            }
            return Some(ShapeCastHit3D {
                collider_id: blk.tri_ids[lane],
                toi: best.0,
                point: best.1,
                normal: best.2,
            });
        }
        s += 1;
    }
    None
}

/// Keeps up to `out.len()` distinct-normal contacts, replacing shallower duplicates.
pub(crate) fn push_contact_dedup(
    out: &mut [TriangleBlockContact],
    count: &mut usize,
    cand: TriangleBlockContact,
) {
    let mut i = 0usize;
    while i < *count {
        if dot3(out[i].normal, cand.normal) > 0.985 {
            if cand.penetration > out[i].penetration {
                out[i] = cand;
            }
            return;
        }
        i += 1;
    }
    if *count < out.len() {
        out[*count] = cand;
        *count += 1;
    } else {
        let mut min_i = 0usize;
        let mut min_p = out[0].penetration;
        let mut k = 1usize;
        while k < out.len() {
            if out[k].penetration < min_p {
                min_p = out[k].penetration;
                min_i = k;
            }
            k += 1;
        }
        if cand.penetration > min_p {
            out[min_i] = cand;
        }
    }
}

#[inline]
fn r_along(half_extents: [f32; 3], axis: [f32; 3]) -> f32 {
    axis[0].abs() * half_extents[0]
        + axis[1].abs() * half_extents[1]
        + axis[2].abs() * half_extents[2]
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
fn len3(v: [f32; 3]) -> f32 {
    dot3(v, v).sqrt()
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
