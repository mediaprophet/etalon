// Copyright (c) 2026 Timothy Charles Holborn. Licensed under CC BY-NC-ND 4.0
//! Zero-Heap Convex NavMesh, Funnel String-Pulling & Multi-Layer Builder (`navigation::navmesh`).
//!
//! Provides:
//! - [`ZeroHeapNavMesh`]: backwards-compatible fixed-capacity convex polygon mesh upgraded to
//!   execute the real **Simple Stupid Funnel Algorithm** (string-pulling across portal edges),
//! - [`NavMesh3D`] / [`OwnedNavMesh3D`]: unbounded-capacity multi-layer 3D navigation meshes
//!   using `u32` polygon IDs and full 3D Y elevation preservation (no 128-poly cap),
//! - [`NavMeshBuilder`]: runtime generator filtering `<= 42°` walkable slopes, optional standing
//!   headroom against `QuadBvh64`, and vertical multi-layer bridge separation.

pub mod builder;
pub mod funnel;
pub mod navmesh3d;
pub mod types;

#[cfg(test)]
mod tests;

pub use builder::{NavEdgeKey, NavMeshBuilder};
pub use funnel::{orient_portal_3d, string_pull_funnel_2d, string_pull_funnel_3d};
#[cfg(feature = "std")]
pub use navmesh3d::OwnedNavMesh3D;
pub use navmesh3d::{NavMesh3D, NavMeshQueryScratch};
pub use types::{
    triarea2_xz, NavMeshBuildConfig, NavMeshError, NavPolygon, NavPolygon3D, NavPortal, Point2D,
    Point3D, DEFAULT_MAX_NAVMESH_SLOPE_DEG, DEFAULT_MAX_NAVMESH_SLOPE_RAD, MAX_NAVMESH_NODES,
    MAX_PATH_WAYPOINTS, MAX_POLY_VERTICES, NO_NEIGHBOR_U32,
};

/// Fixed-capacity zero-heap convex polygon navigation mesh (`128` polygons max).
///
/// For worlds exceeding `128` polygons or multi-layer bridges/overhangs, prefer [`NavMesh3D`]
/// and [`NavMeshBuilder`].
#[derive(Debug, Clone, Copy)]
pub struct ZeroHeapNavMesh {
    /// Number of active polygons in the mesh.
    pub node_count: usize,
    /// Fixed-capacity polygon array.
    pub polygons: [NavPolygon; MAX_NAVMESH_NODES],
}

impl Default for ZeroHeapNavMesh {
    fn default() -> Self {
        Self {
            node_count: 0,
            polygons: [NavPolygon::default(); MAX_NAVMESH_NODES],
        }
    }
}

impl ZeroHeapNavMesh {
    /// Finds the index of the polygon containing point `p`, or closest polygon centroid.
    pub fn find_containing_polygon(&self, p: Point2D) -> Option<usize> {
        if self.node_count == 0 {
            return None;
        }
        let limit = self.node_count.min(MAX_NAVMESH_NODES);
        for i in 0..limit {
            let poly = &self.polygons[i];
            let n = (poly.vertex_count as usize).min(MAX_POLY_VERTICES);
            if n < 3 {
                continue;
            }
            if types::point_in_convex_xz(p, &poly.vertices[..n]) {
                return Some(i);
            }
        }
        let mut best_idx = 0;
        let mut min_dist_sq = f32::MAX;
        for i in 0..limit {
            let c = self.polygons[i].center;
            let d_sq = (c[0] - p[0]) * (c[0] - p[0]) + (c[1] - p[1]) * (c[1] - p[1]);
            if d_sq < min_dist_sq {
                min_dist_sq = d_sq;
                best_idx = i;
            }
        }
        Some(best_idx)
    }

    /// Runs zero-heap A* search returning the ordered corridor polygon indices in `out_corridor`.
    pub fn find_corridor(&self, start: Point2D, goal: Point2D, out_corridor: &mut [usize]) -> usize {
        if out_corridor.is_empty() {
            return 0;
        }
        let limit = self.node_count.min(MAX_NAVMESH_NODES);
        let Some(start_node) = self.find_containing_polygon(start) else {
            return 0;
        };
        let Some(goal_node) = self.find_containing_polygon(goal) else {
            return 0;
        };
        if start_node == goal_node {
            out_corridor[0] = start_node;
            return 1;
        }

        let mut g_score = [f32::MAX; MAX_NAVMESH_NODES];
        let mut came_from = [255u8; MAX_NAVMESH_NODES];
        let mut closed_set = [false; MAX_NAVMESH_NODES];
        let mut open_set = [255u8; MAX_NAVMESH_NODES];
        let mut open_count = 1usize;
        open_set[0] = start_node as u8;
        g_score[start_node] = 0.0;
        let mut found = false;

        while open_count > 0 {
            let mut best_open_idx = 0usize;
            let mut lowest_f = f32::MAX;
            for i in 0..open_count {
                let node = open_set[i] as usize;
                let c = self.polygons[node].center;
                let h = ((c[0] - goal[0]) * (c[0] - goal[0]) + (c[1] - goal[1]) * (c[1] - goal[1]))
                    .sqrt();
                let f = g_score[node] + h;
                if f < lowest_f {
                    lowest_f = f;
                    best_open_idx = i;
                }
            }
            let current = open_set[best_open_idx] as usize;
            if current == goal_node {
                found = true;
                break;
            }
            open_count -= 1;
            open_set[best_open_idx] = open_set[open_count];
            closed_set[current] = true;

            let poly = &self.polygons[current];
            let vc = (poly.vertex_count as usize).min(MAX_POLY_VERTICES);
            for edge in 0..vc {
                let neighbor = poly.neighbors[edge];
                if neighbor == 255 {
                    continue;
                }
                let neighbor_idx = neighbor as usize;
                if neighbor_idx >= limit || closed_set[neighbor_idx] {
                    continue;
                }
                let c1 = poly.center;
                let c2 = self.polygons[neighbor_idx].center;
                let edge_dist =
                    ((c2[0] - c1[0]) * (c2[0] - c1[0]) + (c2[1] - c1[1]) * (c2[1] - c1[1])).sqrt();
                let tentative_g = g_score[current] + edge_dist;
                if tentative_g < g_score[neighbor_idx] {
                    came_from[neighbor_idx] = current as u8;
                    g_score[neighbor_idx] = tentative_g;
                    let mut in_open = false;
                    for k in 0..open_count {
                        if open_set[k] == neighbor {
                            in_open = true;
                            break;
                        }
                    }
                    if !in_open && open_count < MAX_NAVMESH_NODES {
                        open_set[open_count] = neighbor;
                        open_count += 1;
                    }
                }
            }
        }

        if !found {
            return 0;
        }
        let mut len = 0usize;
        let mut curr = goal_node as u8;
        while curr != 255 && len < out_corridor.len() {
            out_corridor[len] = curr as usize;
            len += 1;
            if curr == start_node as u8 {
                break;
            }
            curr = came_from[curr as usize];
        }
        out_corridor[..len].reverse();
        if len == 0 || out_corridor[0] != start_node {
            return 0;
        }
        len
    }

    /// Finds the shortest smooth path from `start` to `goal` using A* corridor search followed
    /// by the **Simple Stupid Funnel Algorithm** (string-pulling across shared portal edges).
    ///
    /// Writes waypoints to `out_path` and returns count.
    pub fn find_path(
        &self,
        start: Point2D,
        goal: Point2D,
        out_path: &mut [Point2D; MAX_PATH_WAYPOINTS],
    ) -> usize {
        let mut corridor = [0usize; MAX_NAVMESH_NODES];
        let corr_len = self.find_corridor(start, goal, &mut corridor);
        if corr_len == 0 {
            return 0;
        }
        if corr_len == 1 {
            out_path[0] = start;
            out_path[1] = goal;
            return 2;
        }

        let mut portals = [([0.0f32; 2], [0.0f32; 2]); MAX_NAVMESH_NODES];
        let mut p_count = 0usize;
        for i in 0..(corr_len - 1) {
            let cur_idx = corridor[i];
            let next_idx = corridor[i + 1];
            let poly = &self.polygons[cur_idx];
            let vc = (poly.vertex_count as usize).min(MAX_POLY_VERTICES);
            let mut found_edge = None;
            for e in 0..vc {
                if poly.neighbors[e] as usize == next_idx {
                    found_edge = Some(e);
                    break;
                }
            }
            let Some(edge) = found_edge else {
                return 0;
            };
            let v0 = poly.vertices[edge];
            let v1 = poly.vertices[(edge + 1) % vc];
            let pair = if triarea2_xz(poly.center, v0, v1) >= 0.0 {
                (v0, v1)
            } else {
                (v1, v0)
            };
            portals[p_count] = pair;
            p_count += 1;
        }

        string_pull_funnel_2d(start, goal, &portals[..p_count], out_path)
    }
}
