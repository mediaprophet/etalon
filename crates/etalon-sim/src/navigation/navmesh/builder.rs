// Copyright (c) 2026 Timothy Charles Holborn. Licensed under CC BY-NC-ND 4.0
//! Dynamic runtime `NavMeshBuilder` generating connected walkable 3D multi-layer polygons
//! from terrain and static `.10d` collider triangles using caller-bounded slice storage.

use super::types::{
    NavMeshBuildConfig, NavMeshError, NavPolygon3D, Point3D, MAX_POLY_VERTICES, NO_NEIGHBOR_U32,
};
use crate::physics3d::xpbd_solver::StaticTriMeshBvh;

/// Quantized directed half-edge key used for zero-heap O(E log E) portal adjacency matching.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NavEdgeKey {
    pub x0: i64,
    pub z0: i64,
    pub x1: i64,
    pub z1: i64,
    pub y0: i32,
    pub y1: i32,
    pub poly_idx: u32,
    pub edge_idx: u8,
    pub _pad: [u8; 3],
}

/// Dynamic runtime multi-layer navigation mesh generator.
///
/// Filters upward-facing triangles against `max_slope_rad` (default `42°`), optionally checks
/// standing headroom against a `StaticTriMeshBvh` (`QuadBvh64`), enforces vertical multi-layer
/// step-height separation so bridges never falsely link to underlying terrain, and outputs
/// connected [`NavPolygon3D`] nodes with zero hardcoded 128-polygon cap.
pub struct NavMeshBuilder;

impl NavMeshBuilder {
    /// Builds connected walkable 3D polygons into caller-supplied slices (`#![no_std]`, zero heap).
    ///
    /// - `out_polygons`: caller-bounded polygon buffer (up to `triangles.len()` entries).
    /// - `edge_scratch`: caller-bounded adjacency scratch (must hold at least `walkable_count * 3`
    ///   entries; passing `triangles.len() * 3` always suffices).
    ///
    /// Returns the number of walkable polygons written into `out_polygons`.
    pub fn build_from_triangles_into(
        positions: &[Point3D],
        triangles: &[[u32; 3]],
        config: &NavMeshBuildConfig,
        blocker_bvh: Option<&StaticTriMeshBvh<'_>>,
        edge_scratch: &mut [NavEdgeKey],
        out_polygons: &mut [NavPolygon3D],
    ) -> Result<usize, NavMeshError> {
        let cos_max_slope = config.max_slope_rad.clamp(0.0, core::f32::consts::FRAC_PI_2).cos();
        let min_area2 = (config.min_triangle_area_m2.max(0.0)) * 2.0;
        let weld_eps = config.vertex_weld_eps_m.max(1e-5);
        let inv_weld = 1.0 / weld_eps;
        let max_step = config.max_step_height_m.max(0.0);

        let mut poly_count = 0usize;
        let mut ti = 0usize;
        while ti < triangles.len() {
            let [i0, i1, i2] = triangles[ti];
            let p0 = *positions
                .get(i0 as usize)
                .ok_or(NavMeshError::InvalidVertexIndex {
                    tri_index: ti,
                    vertex_index: i0,
                })?;
            let p1 = *positions
                .get(i1 as usize)
                .ok_or(NavMeshError::InvalidVertexIndex {
                    tri_index: ti,
                    vertex_index: i1,
                })?;
            let p2 = *positions
                .get(i2 as usize)
                .ok_or(NavMeshError::InvalidVertexIndex {
                    tri_index: ti,
                    vertex_index: i2,
                })?;

            // Compute face normal and reject downward-facing / degenerate / too-steep triangles.
            let e1 = sub3(p1, p0);
            let e2 = sub3(p2, p0);
            let n_raw = cross3(e1, e2);
            let area2 = len3(n_raw);
            if area2 < min_area2 || n_raw[1] <= 0.0 {
                ti += 1;
                continue;
            }
            let ny = n_raw[1] / area2;
            if ny < cos_max_slope {
                ti += 1;
                continue;
            }

            let center = [
                (p0[0] + p1[0] + p2[0]) * (1.0 / 3.0),
                (p0[1] + p1[1] + p2[1]) * (1.0 / 3.0),
                (p0[2] + p1[2] + p2[2]) * (1.0 / 3.0),
            ];

            // Optional vertical clearance check against overhead bridge undersides/ceilings.
            if config.check_headroom {
                if let Some(bvh) = blocker_bvh {
                    let ray_origin = [center[0], center[1] + 0.05, center[2]];
                    let ray_len = (config.agent_height_m - 0.05).max(0.05);
                    if bvh.raycast(ray_origin, [0.0, 1.0, 0.0], ray_len).is_some() {
                        ti += 1;
                        continue;
                    }
                }
            }

            if poly_count >= out_polygons.len() {
                return Err(NavMeshError::OutputCapacityExceeded {
                    needed: poly_count + 1,
                    available: out_polygons.len(),
                });
            }

            // Ensure counter-clockwise XZ winding viewed from +Y so `find_containing_polygon`
            // and funnel orientation behave consistently regardless of source triangle winding.
            let mut verts = [p0, p1, p2];
            let cross_xz = (verts[1][0] - verts[0][0]) * (verts[2][2] - verts[0][2])
                - (verts[1][2] - verts[0][2]) * (verts[2][0] - verts[0][0]);
            if cross_xz < 0.0 {
                verts.swap(1, 2);
            }

            let mut poly = NavPolygon3D::default();
            poly.vertex_count = 3;
            poly.vertices[0] = verts[0];
            poly.vertices[1] = verts[1];
            poly.vertices[2] = verts[2];
            poly.center = center;
            poly.layer_id = quantize_layer_id(center[1], config.agent_height_m.max(0.5));
            out_polygons[poly_count] = poly;
            poly_count += 1;
            ti += 1;
        }

        // Collect canonicalized undirected XZ edge keys for adjacency linking.
        let needed_edges = poly_count * 3;
        if edge_scratch.len() < needed_edges {
            return Err(NavMeshError::ScratchCapacityExceeded {
                needed: needed_edges,
                available: edge_scratch.len(),
            });
        }
        let mut e_count = 0usize;
        let mut pi = 0usize;
        while pi < poly_count {
            let poly = &out_polygons[pi];
            let vc = (poly.vertex_count as usize).min(MAX_POLY_VERTICES);
            let mut ei = 0usize;
            while ei < vc {
                let va = poly.vertices[ei];
                let vb = poly.vertices[(ei + 1) % vc];
                let ka = (quantize_coord(va[0], inv_weld), quantize_coord(va[2], inv_weld));
                let kb = (quantize_coord(vb[0], inv_weld), quantize_coord(vb[2], inv_weld));
                let (x0, z0, y0, x1, z1, y1) = if ka <= kb {
                    (ka.0, ka.1, quantize_y_mm(va[1]), kb.0, kb.1, quantize_y_mm(vb[1]))
                } else {
                    (kb.0, kb.1, quantize_y_mm(vb[1]), ka.0, ka.1, quantize_y_mm(va[1]))
                };
                edge_scratch[e_count] = NavEdgeKey {
                    x0,
                    z0,
                    x1,
                    z1,
                    y0,
                    y1,
                    poly_idx: pi as u32,
                    edge_idx: ei as u8,
                    _pad: [0; 3],
                };
                e_count += 1;
                ei += 1;
            }
            pi += 1;
        }

        edge_scratch[..e_count].sort_unstable_by_key(|k| (k.x0, k.z0, k.x1, k.z1, k.y0, k.y1));

        // Link polygons sharing identical XZ portal edges ONLY when endpoint Y separation
        // is within `max_step_height_m` (prevents bridges from linking straight to ground).
        let max_step_mm = (max_step * 1000.0 + 0.5) as i32;
        let mut r_start = 0usize;
        while r_start < e_count {
            let k0 = edge_scratch[r_start];
            let mut r_end = r_start + 1;
            while r_end < e_count
                && edge_scratch[r_end].x0 == k0.x0
                && edge_scratch[r_end].z0 == k0.z0
                && edge_scratch[r_end].x1 == k0.x1
                && edge_scratch[r_end].z1 == k0.z1
            {
                r_end += 1;
            }

            let mut a = r_start;
            while a < r_end {
                let ea = edge_scratch[a];
                let mut best_b: Option<NavEdgeKey> = None;
                let mut best_dy = max_step_mm + 1;
                let mut b = r_start;
                while b < r_end {
                    if b != a {
                        let eb = edge_scratch[b];
                        if eb.poly_idx != ea.poly_idx {
                            let dy0 = (ea.y0 - eb.y0).abs();
                            let dy1 = (ea.y1 - eb.y1).abs();
                            let dy_max = dy0.max(dy1);
                            if dy_max <= max_step_mm && dy_max < best_dy {
                                best_dy = dy_max;
                                best_b = Some(eb);
                            }
                        }
                    }
                    b += 1;
                }
                if let Some(eb) = best_b {
                    let pa = ea.poly_idx as usize;
                    let edge_a = ea.edge_idx as usize;
                    if out_polygons[pa].neighbors[edge_a] == NO_NEIGHBOR_U32 {
                        out_polygons[pa].neighbors[edge_a] = eb.poly_idx;
                    }
                }
                a += 1;
            }

            r_start = r_end;
        }

        Ok(poly_count)
    }

    /// Owned heap-backed convenience builder (`std` feature) accepting arbitrary triangle counts.
    #[cfg(feature = "std")]
    pub fn build_from_triangles(
        positions: &[Point3D],
        triangles: &[[u32; 3]],
        config: &NavMeshBuildConfig,
        blocker_bvh: Option<&StaticTriMeshBvh<'_>>,
    ) -> Result<super::navmesh3d::OwnedNavMesh3D, NavMeshError> {
        let mut out_polygons = std::vec![NavPolygon3D::default(); triangles.len()];
        let mut edge_scratch = std::vec![NavEdgeKey::default(); triangles.len() * 3];
        let count = Self::build_from_triangles_into(
            positions,
            triangles,
            config,
            blocker_bvh,
            &mut edge_scratch,
            &mut out_polygons,
        )?;
        out_polygons.truncate(count);
        Ok(super::navmesh3d::OwnedNavMesh3D {
            polygons: out_polygons,
        })
    }

    /// Combines multiple terrain / static `.10d` collider meshes and builds one unified
    /// multi-layer [`super::OwnedNavMesh3D`] (`std` feature).
    #[cfg(feature = "std")]
    pub fn build_from_meshes(
        meshes: &[(&[Point3D], &[[u32; 3]])],
        config: &NavMeshBuildConfig,
    ) -> Result<super::navmesh3d::OwnedNavMesh3D, NavMeshError> {
        let mut merged_pos = std::vec::Vec::new();
        let mut merged_tris = std::vec::Vec::new();
        for &(pos, tris) in meshes {
            let base = merged_pos.len() as u32;
            merged_pos.extend_from_slice(pos);
            for &[a, b, c] in tris {
                merged_tris.push([a + base, b + base, c + base]);
            }
        }
        if config.check_headroom && !merged_tris.is_empty() {
            let bvh = crate::physics3d::xpbd_solver::OwnedStaticTriMeshBvh::from_mesh(
                &merged_pos,
                &merged_tris,
                0.087,
            );
            let view = bvh.as_view();
            Self::build_from_triangles(&merged_pos, &merged_tris, config, Some(&view))
        } else {
            Self::build_from_triangles(&merged_pos, &merged_tris, config, None)
        }
    }
}

#[inline]
fn quantize_coord(v: f32, inv_eps: f32) -> i64 {
    let s = (v as f64) * (inv_eps as f64);
    if s >= 0.0 {
        (s + 0.5) as i64
    } else {
        (s - 0.5) as i64
    }
}

#[inline]
fn quantize_y_mm(y: f32) -> i32 {
    let s = (y as f64) * 1000.0;
    if s >= 0.0 {
        (s + 0.5) as i32
    } else {
        (s - 0.5) as i32
    }
}

#[inline]
fn quantize_layer_id(y: f32, layer_height_m: f32) -> u16 {
    let idx = (y / layer_height_m).floor() as i32;
    idx.clamp(0, u16::MAX as i32) as u16
}

#[inline]
fn sub3(a: Point3D, b: Point3D) -> Point3D {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn cross3(a: Point3D, b: Point3D) -> Point3D {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn len3(v: Point3D) -> f32 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}
