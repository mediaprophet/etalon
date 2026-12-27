// Copyright (c) 2026 Timothy Charles Holborn. Licensed under CC BY-NC-ND 4.0
//! Simple Stupid Funnel Algorithm (string-pulling) across ordered 3D portal edges.
//!
//! Computes the shortest smooth polyline through a connected corridor of convex polygons
//! while preserving exact 3D `Y` elevations on ramp crests, concave corners, and multi-layer
//! bridge portals. Zero heap allocations (`#![no_std]`-compatible).

use super::types::{dist_sq_xz, triarea2_xz, NavPortal, Point2D, Point3D};

const VEQUAL_SQ: f32 = 1e-10;

/// Orients an undirected shared edge `(e0, e1)` between polygon `from_center` and its neighbor
/// so that `triarea2_xz(from_center_xz, left_xz, right_xz) >= 0.0`.
#[inline]
pub fn orient_portal_3d(from_center: Point3D, e0: Point3D, e1: Point3D) -> NavPortal {
    let c = [from_center[0], from_center[2]];
    let a = [e0[0], e0[2]];
    let b = [e1[0], e1[2]];
    if triarea2_xz(c, a, b) >= 0.0 {
        NavPortal {
            left: e0,
            right: e1,
        }
    } else {
        NavPortal {
            left: e1,
            right: e0,
        }
    }
}

/// Runs the Simple Stupid Funnel Algorithm (Mononen / Recast string-pulling) over an ordered
/// sequence of oriented portal edges `portals` from `start` to `goal`.
///
/// Writes smooth shortest-path 3D waypoints into `out_waypoints` and returns the count written.
/// Both `start` and `goal` are preserved verbatim at index `0` and `count - 1` (unless output
/// capacity is `< 2`).
pub fn string_pull_funnel_3d(
    start: Point3D,
    goal: Point3D,
    portals: &[NavPortal],
    out_waypoints: &mut [Point3D],
) -> usize {
    if out_waypoints.is_empty() {
        return 0;
    }
    if out_waypoints.len() == 1 || portals.is_empty() {
        out_waypoints[0] = start;
        if out_waypoints.len() >= 2 && dist_sq_xz(start, goal) > VEQUAL_SQ {
            out_waypoints[1] = goal;
            return 2;
        }
        return 1;
    }

    // Virtual start portal `(start, start)` is index 0, `portals[k]` is index `k + 1`,
    // and virtual goal portal `(goal, goal)` is index `total - 1`.
    let total = portals.len() + 2;
    let portal_at = |idx: usize| -> NavPortal {
        if idx == 0 {
            NavPortal {
                left: start,
                right: start,
            }
        } else if idx + 1 == total {
            NavPortal {
                left: goal,
                right: goal,
            }
        } else {
            portals[idx - 1]
        }
    };

    let mut written = 0usize;
    let mut apex = start;
    let mut portal_left = start;
    let mut portal_right = start;
    let mut apex_idx = 0usize;
    let mut left_idx = 0usize;
    let mut right_idx = 0usize;

    out_waypoints[written] = apex;
    written += 1;

    let mut i = 1usize;
    while i < total && written < out_waypoints.len() {
        let p = portal_at(i);
        let left = p.left;
        let right = p.right;
        let apex_xz = [apex[0], apex[2]];
        let pl_xz = [portal_left[0], portal_left[2]];
        let pr_xz = [portal_right[0], portal_right[2]];
        let l_xz = [left[0], left[2]];
        let r_xz = [right[0], right[2]];

        // 1. Tighten right edge of funnel.
        if triarea2_xz(apex_xz, pr_xz, r_xz) <= 0.0 {
            if dist_sq_xz(apex, portal_right) <= VEQUAL_SQ
                || triarea2_xz(apex_xz, pl_xz, r_xz) > 0.0
            {
                portal_right = right;
                right_idx = i;
            } else {
                // Right crossed past left: emit left corner and restart funnel from left apex.
                push_waypoint_dedup(out_waypoints, &mut written, portal_left);
                apex = portal_left;
                apex_idx = left_idx;
                portal_left = apex;
                portal_right = apex;
                left_idx = apex_idx;
                right_idx = apex_idx;
                i = apex_idx + 1;
                continue;
            }
        }

        // Recompute left-side test against the potentially updated apex/right.
        let pr_xz = [portal_right[0], portal_right[2]];

        // 2. Tighten left edge of funnel.
        if triarea2_xz(apex_xz, pl_xz, l_xz) >= 0.0 {
            if dist_sq_xz(apex, portal_left) <= VEQUAL_SQ
                || triarea2_xz(apex_xz, pr_xz, l_xz) < 0.0
            {
                portal_left = left;
                left_idx = i;
            } else {
                // Left crossed past right: emit right corner and restart funnel from right apex.
                push_waypoint_dedup(out_waypoints, &mut written, portal_right);
                apex = portal_right;
                apex_idx = right_idx;
                portal_left = apex;
                portal_right = apex;
                left_idx = apex_idx;
                right_idx = apex_idx;
                i = apex_idx + 1;
                continue;
            }
        }

        i += 1;
    }

    // Ensure goal is emitted as the final waypoint.
    if written < out_waypoints.len() {
        push_waypoint_dedup(out_waypoints, &mut written, goal);
    } else if written > 0 {
        out_waypoints[written - 1] = goal;
    }
    written
}

/// Convenience 2D wrapper around [`string_pull_funnel_3d`] for planar XZ portals.
pub fn string_pull_funnel_2d(
    start: Point2D,
    goal: Point2D,
    portals_2d: &[(Point2D, Point2D)],
    out_waypoints: &mut [Point2D],
) -> usize {
    if out_waypoints.is_empty() {
        return 0;
    }
    if out_waypoints.len() == 1 || portals_2d.is_empty() {
        out_waypoints[0] = start;
        if out_waypoints.len() >= 2
            && (start[0] - goal[0]).powi(2) + (start[1] - goal[1]).powi(2) > VEQUAL_SQ
        {
            out_waypoints[1] = goal;
            return 2;
        }
        return 1;
    }

    let total = portals_2d.len() + 2;
    let portal_at = |idx: usize| -> (Point2D, Point2D) {
        if idx == 0 {
            (start, start)
        } else if idx + 1 == total {
            (goal, goal)
        } else {
            portals_2d[idx - 1]
        }
    };

    let mut written = 0usize;
    let mut apex = start;
    let mut portal_left = start;
    let mut portal_right = start;
    let mut apex_idx = 0usize;
    let mut left_idx = 0usize;
    let mut right_idx = 0usize;

    out_waypoints[written] = apex;
    written += 1;

    let mut i = 1usize;
    while i < total && written < out_waypoints.len() {
        let (left, right) = portal_at(i);

        if triarea2_xz(apex, portal_right, right) <= 0.0 {
            if dist_sq_2d(apex, portal_right) <= VEQUAL_SQ
                || triarea2_xz(apex, portal_left, right) > 0.0
            {
                portal_right = right;
                right_idx = i;
            } else {
                push_wp2d_dedup(out_waypoints, &mut written, portal_left);
                apex = portal_left;
                apex_idx = left_idx;
                portal_left = apex;
                portal_right = apex;
                left_idx = apex_idx;
                right_idx = apex_idx;
                i = apex_idx + 1;
                continue;
            }
        }

        if triarea2_xz(apex, portal_left, left) >= 0.0 {
            if dist_sq_2d(apex, portal_left) <= VEQUAL_SQ
                || triarea2_xz(apex, portal_right, left) < 0.0
            {
                portal_left = left;
                left_idx = i;
            } else {
                push_wp2d_dedup(out_waypoints, &mut written, portal_right);
                apex = portal_right;
                apex_idx = right_idx;
                portal_left = apex;
                portal_right = apex;
                left_idx = apex_idx;
                right_idx = apex_idx;
                i = apex_idx + 1;
                continue;
            }
        }

        i += 1;
    }

    if written < out_waypoints.len() {
        push_wp2d_dedup(out_waypoints, &mut written, goal);
    } else if written > 0 {
        out_waypoints[written - 1] = goal;
    }
    written
}

#[inline]
fn dist_sq_2d(a: Point2D, b: Point2D) -> f32 {
    let dx = b[0] - a[0];
    let dz = b[1] - a[1];
    dx * dx + dz * dz
}

#[inline]
fn push_waypoint_dedup(out: &mut [Point3D], written: &mut usize, wp: Point3D) {
    if *written > 0 && dist_sq_xz(out[*written - 1], wp) <= VEQUAL_SQ {
        // Keep the latest elevation sample if XZ coincides on a vertical ramp vertex.
        return;
    }
    if *written < out.len() {
        out[*written] = wp;
        *written += 1;
    }
}

#[inline]
fn push_wp2d_dedup(out: &mut [Point2D], written: &mut usize, wp: Point2D) {
    if *written > 0 && dist_sq_2d(out[*written - 1], wp) <= VEQUAL_SQ {
        return;
    }
    if *written < out.len() {
        out[*written] = wp;
        *written += 1;
    }
}
