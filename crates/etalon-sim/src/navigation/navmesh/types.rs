// Copyright (c) 2026 Timothy Charles Holborn. Licensed under CC BY-NC-ND 4.0
//! Core types and configuration constants for 2.5D and 3D multi-layer NavMeshes.

/// Maximum navigation polygons supported per legacy fixed-capacity local sector.
pub const MAX_NAVMESH_NODES: usize = 128;
/// Maximum vertices per convex polygon node.
pub const MAX_POLY_VERTICES: usize = 6;
/// Maximum waypoints returned in a single legacy `ZeroHeapNavMesh` route.
pub const MAX_PATH_WAYPOINTS: usize = 32;
/// Sentinel marking an edge with no adjacent polygon in [`NavPolygon3D`].
pub const NO_NEIGHBOR_U32: u32 = u32::MAX;
/// Default maximum walkable slope angle in degrees (`42°`).
pub const DEFAULT_MAX_NAVMESH_SLOPE_DEG: f32 = 42.0;
/// Default maximum walkable slope angle in radians (`42°`).
pub const DEFAULT_MAX_NAVMESH_SLOPE_RAD: f32 = 0.733_038_3;

/// A 2D point `[x, z]` on the horizontal ground plane.
pub type Point2D = [f32; 2];

/// A 3D point `[x, y, z]` preserving multi-layer elevation.
pub type Point3D = [f32; 3];

/// A single convex polygon in the legacy fixed-capacity [`super::ZeroHeapNavMesh`].
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NavPolygon {
    /// Number of vertices (`3..=6`).
    pub vertex_count: u8,
    /// Counter-clockwise 2D vertices on XZ plane.
    pub vertices: [Point2D; MAX_POLY_VERTICES],
    /// Center centroid `[x, z]`.
    pub center: Point2D,
    /// Neighbor polygon indices corresponding to each edge (`255` = no neighbor / wall).
    pub neighbors: [u8; MAX_POLY_VERTICES],
}

impl Default for NavPolygon {
    fn default() -> Self {
        Self {
            vertex_count: 0,
            vertices: [[0.0, 0.0]; MAX_POLY_VERTICES],
            center: [0.0, 0.0],
            neighbors: [255; MAX_POLY_VERTICES],
        }
    }
}

/// A 3D convex walkable polygon with unbounded `u32` neighbor adjacency for multi-layer meshes.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NavPolygon3D {
    /// Number of vertices (`3..=6`).
    pub vertex_count: u8,
    /// Surface layer tag (assigned monotonically by connected elevation band).
    pub layer_id: u16,
    /// Walkability flags reserved for terrain / bridge / ramp classification.
    pub flags: u8,
    /// Full 3D vertices `[x, y, z]` oriented counter-clockwise when viewed from above (`+Y`).
    pub vertices: [Point3D; MAX_POLY_VERTICES],
    /// Average 3D centroid `[x, y, z]`.
    pub center: Point3D,
    /// Neighbor polygon index per edge (`edge i` spans `vertices[i] -> vertices[(i + 1) % n]`).
    /// `NO_NEIGHBOR_U32` denotes an impassable boundary edge.
    pub neighbors: [u32; MAX_POLY_VERTICES],
}

impl Default for NavPolygon3D {
    fn default() -> Self {
        Self {
            vertex_count: 0,
            layer_id: 0,
            flags: 0,
            vertices: [[0.0; 3]; MAX_POLY_VERTICES],
            center: [0.0; 3],
            neighbors: [NO_NEIGHBOR_U32; MAX_POLY_VERTICES],
        }
    }
}

/// Ordered 3D portal edge pair connecting two adjacent corridor polygons.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct NavPortal {
    pub left: Point3D,
    pub right: Point3D,
}

/// Configuration controlling runtime [`super::NavMeshBuilder`] filtering and connectivity.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NavMeshBuildConfig {
    /// Maximum traversable slope angle relative to `+Y` in radians (default `42°`).
    pub max_slope_rad: f32,
    /// Maximum vertical step difference allowed between adjacent portal vertices (meters).
    pub max_step_height_m: f32,
    /// Minimum vertical standing clearance required above a walkable surface (meters).
    pub agent_height_m: f32,
    /// Minimum horizontal radius clearance check (meters).
    pub agent_radius_m: f32,
    /// Spatial XZ weld tolerance when matching shared portal edges (meters).
    pub vertex_weld_eps_m: f32,
    /// Minimum triangle area in `m²` to reject degenerate slivers.
    pub min_triangle_area_m2: f32,
    /// Enables overhead ceiling/bridge-underside headroom rejection using `QuadBvh64`.
    pub check_headroom: bool,
}

impl Default for NavMeshBuildConfig {
    fn default() -> Self {
        Self {
            max_slope_rad: DEFAULT_MAX_NAVMESH_SLOPE_RAD,
            max_step_height_m: 0.40,
            agent_height_m: 1.80,
            agent_radius_m: 0.35,
            vertex_weld_eps_m: 1e-3,
            min_triangle_area_m2: 1e-5,
            check_headroom: true,
        }
    }
}

/// Error returned when caller-bounded navmesh build slices are insufficient or inputs invalid.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NavMeshError {
    /// Output polygon slice is too small to store all walkable triangles.
    OutputCapacityExceeded { needed: usize, available: usize },
    /// Scratch buffer slice is too small for the edge/hash adjacency pass.
    ScratchCapacityExceeded { needed: usize, available: usize },
    /// Input triangle referenced an out-of-bounds vertex index.
    InvalidVertexIndex { tri_index: usize, vertex_index: u32 },
}

impl core::fmt::Display for NavMeshError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match *self {
            Self::OutputCapacityExceeded { needed, available } => {
                write!(f, "navmesh output capacity exceeded: need {needed}, have {available}")
            }
            Self::ScratchCapacityExceeded { needed, available } => {
                write!(f, "navmesh scratch capacity exceeded: need {needed}, have {available}")
            }
            Self::InvalidVertexIndex {
                tri_index,
                vertex_index,
            } => write!(
                f,
                "navmesh triangle {tri_index} references invalid vertex {vertex_index}"
            ),
        }
    }
}

/// Signed double-area in the XZ plane using the Mononen/Recast funnel convention:
/// `(c.x - a.x) * (b.z - a.z) - (b.x - a.x) * (c.z - a.z)`.
///
/// With `apex = a`, `left = b`, `right = c`, a valid non-inverted funnel satisfies
/// `triarea2_xz(apex, left, right) >= 0.0`.
#[inline]
pub fn triarea2_xz(a: Point2D, b: Point2D, c: Point2D) -> f32 {
    let ax = b[0] - a[0];
    let az = b[1] - a[1];
    let bx = c[0] - a[0];
    let bz = c[1] - a[1];
    bx * az - ax * bz
}

/// Squared XZ distance between two 3D points.
#[inline]
pub(crate) fn dist_sq_xz(a: Point3D, b: Point3D) -> f32 {
    let dx = b[0] - a[0];
    let dz = b[2] - a[2];
    dx * dx + dz * dz
}

/// Full 3D Euclidean distance between two points.
#[inline]
pub(crate) fn dist_3d(a: Point3D, b: Point3D) -> f32 {
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    let dz = b[2] - a[2];
    (dx * dx + dy * dy + dz * dz).sqrt()
}

/// Checks whether a point lies inside a convex XZ polygon using the standard CCW cross test.
#[inline]
pub(crate) fn point_in_convex_xz(p: Point2D, verts_xz: &[Point2D]) -> bool {
    let n = verts_xz.len();
    if n < 3 {
        return false;
    }
    let mut j = 0usize;
    while j < n {
        let v0 = verts_xz[j];
        let v1 = verts_xz[(j + 1) % n];
        let edge_x = v1[0] - v0[0];
        let edge_z = v1[1] - v0[1];
        let to_x = p[0] - v0[0];
        let to_z = p[1] - v0[1];
        if edge_x * to_z - edge_z * to_x < -1e-4 {
            return false;
        }
        j += 1;
    }
    true
}

/// Checks whether a point lies inside a convex 3D polygon projected onto XZ, returning the
/// barycentrically interpolated surface Y height.
#[inline]
pub(crate) fn point_in_convex_3d_height(p_xz: Point2D, poly: &NavPolygon3D) -> Option<f32> {
    let n = (poly.vertex_count as usize).min(MAX_POLY_VERTICES);
    if n < 3 {
        return None;
    }
    let mut all_non_neg = true;
    let mut all_non_pos = true;
    let mut j = 0usize;
    while j < n {
        let v0 = poly.vertices[j];
        let v1 = poly.vertices[(j + 1) % n];
        let cross = (v1[0] - v0[0]) * (p_xz[1] - v0[2]) - (v1[2] - v0[2]) * (p_xz[0] - v0[0]);
        if cross < -1e-4 {
            all_non_neg = false;
        }
        if cross > 1e-4 {
            all_non_pos = false;
        }
        j += 1;
    }
    if !all_non_neg && !all_non_pos {
        return None;
    }
    // Fan-triangulate from vertex 0 and interpolate exact Y over the containing sub-triangle.
    let v0 = poly.vertices[0];
    let mut t = 1usize;
    while t + 1 < n {
        let v1 = poly.vertices[t];
        let v2 = poly.vertices[t + 1];
        let denom =
            (v1[0] - v0[0]) * (v2[2] - v0[2]) - (v1[2] - v0[2]) * (v2[0] - v0[0]);
        if denom.abs() > 1e-7 {
            let w1 =
                ((p_xz[0] - v0[0]) * (v2[2] - v0[2]) - (p_xz[1] - v0[2]) * (v2[0] - v0[0])) / denom;
            let w2 =
                ((v1[0] - v0[0]) * (p_xz[1] - v0[2]) - (v1[2] - v0[2]) * (p_xz[0] - v0[0])) / denom;
            let w0 = 1.0 - w1 - w2;
            if w0 >= -1e-3 && w1 >= -1e-3 && w2 >= -1e-3 {
                return Some(w0 * v0[1] + w1 * v1[1] + w2 * v2[1]);
            }
        }
        t += 1;
    }
    Some(poly.center[1])
}
