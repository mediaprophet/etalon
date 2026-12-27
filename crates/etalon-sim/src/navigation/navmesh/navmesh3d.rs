// Copyright (c) 2026 Timothy Charles Holborn. Licensed under CC BY-NC-ND 4.0
//! Unbounded-capacity `#![no_std]` 3D multi-layer NavMesh view, caller-bounded A* search,
//! and funnel pathfinding (`no 128-polygon cap`).

use super::funnel::{orient_portal_3d, string_pull_funnel_3d};
use super::types::{
    dist_3d, point_in_convex_3d_height, NavPortal, NavPolygon3D, Point3D, MAX_POLY_VERTICES,
    NO_NEIGHBOR_U32,
};

/// Caller-owned zero-heap A* & funnel scratch buffers sized for arbitrary polygon counts.
pub struct NavMeshQueryScratch<'a> {
    pub g_score: &'a mut [f32],
    pub came_from: &'a mut [u32],
    pub closed: &'a mut [bool],
    pub open: &'a mut [u32],
    pub in_open: &'a mut [bool],
    pub corridor: &'a mut [u32],
    pub portals: &'a mut [NavPortal],
}

/// Non-owning `#![no_std]` 3D multi-layer navigation mesh backed by caller slices.
///
/// Uses `u32` polygon indices and has no hardcoded 128-polygon limit.
#[derive(Clone, Copy, Debug)]
pub struct NavMesh3D<'a> {
    pub polygons: &'a [NavPolygon3D],
}

impl<'a> NavMesh3D<'a> {
    #[inline]
    pub const fn new(polygons: &'a [NavPolygon3D]) -> Self {
        Self { polygons }
    }

    #[inline]
    pub fn polygon_count(&self) -> usize {
        self.polygons.len()
    }

    /// Locates the walkable polygon containing `p` in XZ whose interpolated 3D surface `Y`
    /// is closest to `p[1]` (never snapping upward to an overhead bridge deck when standing
    /// underneath it). Falls back to the nearest 3D polygon centroid if `p` lies slightly outside.
    pub fn find_containing_polygon_3d(&self, p: Point3D) -> Option<(usize, f32)> {
        if self.polygons.is_empty() {
            return None;
        }
        let p_xz = [p[0], p[2]];
        let mut best_inside: Option<(usize, f32, f32)> = None;
        let mut i = 0usize;
        while i < self.polygons.len() {
            if let Some(surface_y) = point_in_convex_3d_height(p_xz, &self.polygons[i]) {
                let dy = (surface_y - p[1]).abs();
                if best_inside.map(|(_, _, best_dy)| dy < best_dy).unwrap_or(true) {
                    best_inside = Some((i, surface_y, dy));
                }
            }
            i += 1;
        }
        if let Some((idx, y, _)) = best_inside {
            return Some((idx, y));
        }

        // Fallback: closest 3D centroid (weights vertical separation to preserve layer locality).
        let mut best_idx = 0usize;
        let mut best_d2 = f32::MAX;
        let mut j = 0usize;
        while j < self.polygons.len() {
            let c = self.polygons[j].center;
            let dx = c[0] - p[0];
            let dy = (c[1] - p[1]) * 2.0;
            let dz = c[2] - p[2];
            let d2 = dx * dx + dy * dy + dz * dz;
            if d2 < best_d2 {
                best_d2 = d2;
                best_idx = j;
            }
            j += 1;
        }
        Some((best_idx, self.polygons[best_idx].center[1]))
    }

    /// Runs zero-heap 3D A* across `self.polygons`, writing the ordered corridor polygon indices
    /// `[start_node, ..., goal_node]` into `scratch.corridor`. Returns corridor length (`0` if unreachable).
    pub fn find_corridor_3d_into(
        &self,
        start: Point3D,
        goal: Point3D,
        scratch: &mut NavMeshQueryScratch<'_>,
    ) -> usize {
        let n = self.polygons.len();
        if n == 0
            || scratch.g_score.len() < n
            || scratch.came_from.len() < n
            || scratch.closed.len() < n
            || scratch.open.len() < n
            || scratch.in_open.len() < n
            || scratch.corridor.is_empty()
        {
            return 0;
        }
        let Some((start_node, _)) = self.find_containing_polygon_3d(start) else {
            return 0;
        };
        let Some((goal_node, _)) = self.find_containing_polygon_3d(goal) else {
            return 0;
        };
        if start_node == goal_node {
            scratch.corridor[0] = start_node as u32;
            return 1;
        }

        scratch.g_score[..n].fill(f32::MAX);
        scratch.came_from[..n].fill(NO_NEIGHBOR_U32);
        scratch.closed[..n].fill(false);
        scratch.in_open[..n].fill(false);

        let mut open_count = 1usize;
        scratch.open[0] = start_node as u32;
        scratch.in_open[start_node] = true;
        scratch.g_score[start_node] = 0.0;

        let mut found = false;
        while open_count > 0 {
            let mut best_pos = 0usize;
            let mut best_f = f32::MAX;
            let mut oi = 0usize;
            while oi < open_count {
                let node = scratch.open[oi] as usize;
                let h = dist_3d(self.polygons[node].center, goal);
                let f = scratch.g_score[node] + h;
                if f < best_f {
                    best_f = f;
                    best_pos = oi;
                }
                oi += 1;
            }

            let current = scratch.open[best_pos] as usize;
            if current == goal_node {
                found = true;
                break;
            }
            open_count -= 1;
            scratch.open[best_pos] = scratch.open[open_count];
            scratch.in_open[current] = false;
            scratch.closed[current] = true;

            let poly = &self.polygons[current];
            let vc = (poly.vertex_count as usize).min(MAX_POLY_VERTICES);
            let mut ei = 0usize;
            while ei < vc {
                let nb = poly.neighbors[ei];
                ei += 1;
                if nb == NO_NEIGHBOR_U32 {
                    continue;
                }
                let nb_idx = nb as usize;
                if nb_idx >= n || scratch.closed[nb_idx] {
                    continue;
                }
                let step = dist_3d(poly.center, self.polygons[nb_idx].center);
                let tent_g = scratch.g_score[current] + step;
                if tent_g < scratch.g_score[nb_idx] {
                    scratch.came_from[nb_idx] = current as u32;
                    scratch.g_score[nb_idx] = tent_g;
                    if !scratch.in_open[nb_idx] && open_count < scratch.open.len() {
                        scratch.open[open_count] = nb;
                        scratch.in_open[nb_idx] = true;
                        open_count += 1;
                    }
                }
            }
        }

        if !found {
            return 0;
        }

        // Reconstruct reversed corridor into `scratch.corridor`, then reverse in place.
        let mut len = 0usize;
        let mut cur = goal_node as u32;
        while cur != NO_NEIGHBOR_U32 && len < scratch.corridor.len() {
            scratch.corridor[len] = cur;
            len += 1;
            if cur == start_node as u32 {
                break;
            }
            cur = scratch.came_from[cur as usize];
        }
        scratch.corridor[..len].reverse();
        if len == 0 || scratch.corridor[0] != start_node as u32 {
            return 0;
        }
        len
    }

    /// Finds the shortest smooth 3D path from `start` to `goal` using A* corridor search
    /// followed by the Simple Stupid Funnel Algorithm. Returns waypoints written.
    pub fn find_path_3d_into(
        &self,
        start: Point3D,
        goal: Point3D,
        scratch: &mut NavMeshQueryScratch<'_>,
        out_waypoints: &mut [Point3D],
    ) -> usize {
        if out_waypoints.is_empty() {
            return 0;
        }
        let corr_len = self.find_corridor_3d_into(start, goal, scratch);
        if corr_len == 0 {
            return 0;
        }
        let (_, start_y) = self
            .find_containing_polygon_3d(start)
            .unwrap_or((scratch.corridor[0] as usize, start[1]));
        let (_, goal_y) = self
            .find_containing_polygon_3d(goal)
            .unwrap_or((scratch.corridor[corr_len - 1] as usize, goal[1]));
        let s3 = [start[0], start_y, start[2]];
        let g3 = [goal[0], goal_y, goal[2]];
        if corr_len == 1 {
            out_waypoints[0] = s3;
            if out_waypoints.len() >= 2 {
                out_waypoints[1] = g3;
                return 2;
            }
            return 1;
        }

        let portal_count = (corr_len - 1).min(scratch.portals.len());
        let mut p_idx = 0usize;
        while p_idx < portal_count {
            let cur_id = scratch.corridor[p_idx] as usize;
            let next_id = scratch.corridor[p_idx + 1] as usize;
            let poly = &self.polygons[cur_id];
            let vc = (poly.vertex_count as usize).min(MAX_POLY_VERTICES);
            let mut found_edge = None;
            let mut ei = 0usize;
            while ei < vc {
                if poly.neighbors[ei] as usize == next_id {
                    found_edge = Some(ei);
                    break;
                }
                ei += 1;
            }
            let Some(edge) = found_edge else {
                return 0;
            };
            let v0 = poly.vertices[edge];
            let v1 = poly.vertices[(edge + 1) % vc];
            scratch.portals[p_idx] = orient_portal_3d(poly.center, v0, v1);
            p_idx += 1;
        }

        string_pull_funnel_3d(s3, g3, &scratch.portals[..portal_count], out_waypoints)
    }
}

/// Owned heap-backed 3D multi-layer navigation mesh (`std` feature).
#[cfg(feature = "std")]
#[derive(Clone, Debug, Default)]
pub struct OwnedNavMesh3D {
    pub polygons: std::vec::Vec<NavPolygon3D>,
}

#[cfg(feature = "std")]
impl OwnedNavMesh3D {
    #[inline]
    pub fn as_view(&self) -> NavMesh3D<'_> {
        NavMesh3D::new(&self.polygons)
    }

    #[inline]
    pub fn polygon_count(&self) -> usize {
        self.polygons.len()
    }

    /// Convenience `std` wrapper running A* + funnel string-pulling with no hardcoded node cap.
    pub fn find_path_3d(&self, start: Point3D, goal: Point3D) -> std::vec::Vec<Point3D> {
        let n = self.polygons.len();
        if n == 0 {
            return std::vec::Vec::new();
        }
        let mut g_score = std::vec![f32::MAX; n];
        let mut came_from = std::vec![NO_NEIGHBOR_U32; n];
        let mut closed = std::vec![false; n];
        let mut open = std::vec![0u32; n];
        let mut in_open = std::vec![false; n];
        let mut corridor = std::vec![0u32; n];
        let mut portals = std::vec![NavPortal::default(); n];
        let mut out = std::vec![[0.0; 3]; n + 2];
        let mut scratch = NavMeshQueryScratch {
            g_score: &mut g_score,
            came_from: &mut came_from,
            closed: &mut closed,
            open: &mut open,
            in_open: &mut in_open,
            corridor: &mut corridor,
            portals: &mut portals,
        };
        let count = self.as_view().find_path_3d_into(start, goal, &mut scratch, &mut out);
        out.truncate(count);
        out
    }

    /// Convenience `std` wrapper returning the ordered corridor polygon indices.
    pub fn find_corridor_3d(&self, start: Point3D, goal: Point3D) -> std::vec::Vec<u32> {
        let n = self.polygons.len();
        if n == 0 {
            return std::vec::Vec::new();
        }
        let mut g_score = std::vec![f32::MAX; n];
        let mut came_from = std::vec![NO_NEIGHBOR_U32; n];
        let mut closed = std::vec![false; n];
        let mut open = std::vec![0u32; n];
        let mut in_open = std::vec![false; n];
        let mut corridor = std::vec![0u32; n];
        let mut portals = std::vec![NavPortal::default(); n];
        let mut scratch = NavMeshQueryScratch {
            g_score: &mut g_score,
            came_from: &mut came_from,
            closed: &mut closed,
            open: &mut open,
            in_open: &mut in_open,
            corridor: &mut corridor,
            portals: &mut portals,
        };
        let count = self.as_view().find_corridor_3d_into(start, goal, &mut scratch);
        corridor.truncate(count);
        corridor
    }
}
