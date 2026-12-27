// Copyright (c) 2026 Timothy Charles Holborn. Licensed under CC BY-NC-ND 4.0
//! Unit tests for Simple Stupid Funnel string-pulling, multi-layer 3D NavMeshBuilder,
//! `> 128` polygon scaling, and `> 42°` slope rejection.

use super::*;

fn polyline_len_2d(pts: &[Point2D]) -> f32 {
    pts.windows(2)
        .map(|w| ((w[1][0] - w[0][0]).powi(2) + (w[1][1] - w[0][1]).powi(2)).sqrt())
        .sum()
}

fn polyline_len_3d(pts: &[Point3D]) -> f32 {
    pts.windows(2)
        .map(|w| {
            ((w[1][0] - w[0][0]).powi(2)
                + (w[1][1] - w[0][1]).powi(2)
                + (w[1][2] - w[0][2]).powi(2))
            .sqrt()
        })
        .sum()
}

#[test]
fn test_navmesh_pathfinding() {
    let mut nav = ZeroHeapNavMesh::default();
    nav.node_count = 2;

    nav.polygons[0] = NavPolygon {
        vertex_count: 4,
        vertices: [
            [0.0, 0.0],
            [10.0, 0.0],
            [10.0, 10.0],
            [0.0, 10.0],
            [0.0, 0.0],
            [0.0, 0.0],
        ],
        center: [5.0, 5.0],
        neighbors: [255, 1, 255, 255, 255, 255],
    };

    nav.polygons[1] = NavPolygon {
        vertex_count: 4,
        vertices: [
            [10.0, 0.0],
            [20.0, 0.0],
            [20.0, 10.0],
            [10.0, 10.0],
            [0.0, 0.0],
            [0.0, 0.0],
        ],
        center: [15.0, 5.0],
        neighbors: [255, 255, 255, 0, 255, 255],
    };

    let mut waypoints = [[0.0, 0.0]; MAX_PATH_WAYPOINTS];
    let count = nav.find_path([2.0, 2.0], [18.0, 8.0], &mut waypoints);

    assert_eq!(count, 2, "straight line across shared portal must funnel to 2 points");
    assert_eq!(waypoints[0], [2.0, 2.0]);
    assert_eq!(waypoints[count - 1], [18.0, 8.0]);
}

#[test]
fn l_shaped_concave_corridor_matches_analytical_funnel_length() {
    // Build an L-shaped corridor of 3 quads (10x10 each):
    //   Poly 0: x=[0,10], z=[0,10]   center=(5,5)
    //   Poly 1: x=[10,20], z=[0,10]  center=(15,5)  (corner block)
    //   Poly 2: x=[10,20], z=[10,20] center=(15,15) (vertical leg)
    // Inner concave corner is at (10.0, 10.0).
    let mut nav = ZeroHeapNavMesh::default();
    nav.node_count = 3;
    nav.polygons[0] = NavPolygon {
        vertex_count: 4,
        vertices: [
            [0.0, 0.0],
            [10.0, 0.0],
            [10.0, 10.0],
            [0.0, 10.0],
            [0.0, 0.0],
            [0.0, 0.0],
        ],
        center: [5.0, 5.0],
        neighbors: [255, 1, 255, 255, 255, 255],
    };
    nav.polygons[1] = NavPolygon {
        vertex_count: 4,
        vertices: [
            [10.0, 0.0],
            [20.0, 0.0],
            [20.0, 10.0],
            [10.0, 10.0],
            [0.0, 0.0],
            [0.0, 0.0],
        ],
        center: [15.0, 5.0],
        neighbors: [255, 255, 2, 0, 255, 255],
    };
    nav.polygons[2] = NavPolygon {
        vertex_count: 4,
        vertices: [
            [10.0, 10.0],
            [20.0, 10.0],
            [20.0, 20.0],
            [10.0, 20.0],
            [0.0, 0.0],
            [0.0, 0.0],
        ],
        center: [15.0, 15.0],
        neighbors: [1, 255, 255, 255, 255, 255],
    };

    let start = [1.0, 2.0];
    let goal = [18.0, 19.0];
    let mut waypoints = [[0.0, 0.0]; MAX_PATH_WAYPOINTS];
    let count = nav.find_path(start, goal, &mut waypoints);
    assert_eq!(count, 3, "L-corridor must pull tight to [start, (10,10), goal]");
    assert!((waypoints[1][0] - 10.0).abs() < 1e-4 && (waypoints[1][1] - 10.0).abs() < 1e-4);

    let funnel_len = polyline_len_2d(&waypoints[..count]);
    let expected = ((10.0f32 - 1.0).powi(2) + (10.0f32 - 2.0).powi(2)).sqrt()
        + ((18.0f32 - 10.0).powi(2) + (19.0f32 - 10.0).powi(2)).sqrt();
    let centroid_len = polyline_len_2d(&[start, [15.0, 5.0], goal]);

    assert!(
        (funnel_len - expected).abs() < 1e-3,
        "funnel length {funnel_len} != analytical {expected}"
    );
    assert!(
        funnel_len < centroid_len - 2.0,
        "funnel length {funnel_len} must be strictly shorter than centroid path {centroid_len}"
    );
}

#[cfg(feature = "std")]
#[test]
fn navmesh_builder_handles_over_128_polygons_and_funnel_diagonal() {
    // 10x10 grid = 100 quads = 200 triangles (> MAX_NAVMESH_NODES = 128!).
    let side = 10usize;
    let mut positions = std::vec::Vec::new();
    let mut triangles = std::vec::Vec::new();
    for z in 0..=side {
        for x in 0..=side {
            positions.push([x as f32 * 2.0, 0.0, z as f32 * 2.0]);
        }
    }
    let stride = side + 1;
    for z in 0..side {
        for x in 0..side {
            let v0 = (z * stride + x) as u32;
            let v1 = v0 + 1;
            let v2 = v0 + stride as u32 + 1;
            let v3 = v0 + stride as u32;
            triangles.push([v0, v3, v2]);
            triangles.push([v0, v2, v1]);
        }
    }

    let mesh =
        NavMeshBuilder::build_from_triangles(&positions, &triangles, &NavMeshBuildConfig::default(), None)
            .unwrap();
    assert_eq!(mesh.polygon_count(), 200);
    assert!(mesh.polygon_count() > MAX_NAVMESH_NODES);

    let start = [1.0, 0.0, 1.0];
    let goal = [19.0, 0.0, 19.0];
    let path = mesh.find_path_3d(start, goal);
    assert!(path.len() >= 2);
    let len = polyline_len_3d(&path);
    let exact = ((18.0f32).powi(2) + (18.0f32).powi(2)).sqrt();
    assert!(
        (len - exact).abs() < 0.05,
        "diagonal funnel path length {len} should match straight Euclidean {exact}"
    );
}

#[cfg(feature = "std")]
#[test]
fn navmesh_builder_blocks_slopes_steeper_than_42_degrees() {
    // Platform A: y=0, x=[0,4], z=[0,4]
    // Platform B: y=4, x=[8,12], z=[0,4]
    // Steep ramp connecting A -> B over dx=4, dy=4 => atan(1) = 45° (> 42° blocked!)
    // Also a separate gentle ramp (35°) connected to Platform C must be walkable.
    let tan35 = 35.0f32.to_radians().tan();
    let positions = [
        // Platform A (y=0)
        [0.0, 0.0, 0.0],
        [4.0, 0.0, 0.0],
        [4.0, 0.0, 4.0],
        [0.0, 0.0, 4.0],
        // Platform B (y=4)
        [8.0, 4.0, 0.0],
        [12.0, 4.0, 0.0],
        [12.0, 4.0, 4.0],
        [8.0, 4.0, 4.0],
        // Platform C (gentle 35° ramp from x=0..4, z=4..8)
        [0.0, 4.0 * tan35, 8.0],
        [4.0, 4.0 * tan35, 8.0],
    ];
    let triangles = [
        [0, 3, 2],
        [0, 2, 1],
        // 45° steep ramp A -> B
        [1, 2, 7],
        [1, 7, 4],
        // Platform B
        [4, 7, 6],
        [4, 6, 5],
        // 35° passable ramp from A north edge (z=4) to C (z=8)
        [3, 8, 9],
        [3, 9, 2],
    ];
    let cfg = NavMeshBuildConfig::default();
    let mesh = NavMeshBuilder::build_from_triangles(&positions, &triangles, &cfg, None).unwrap();
    // 2 (A) + 2 (B) + 2 (35° ramp) = 6; the 2 steep 45° triangles MUST be excluded!
    assert_eq!(mesh.polygon_count(), 6);

    // Path from A to B across the 45° cliff must fail (disconnected).
    let blocked_path = mesh.find_path_3d([2.0, 0.0, 2.0], [10.0, 4.0, 2.0]);
    assert!(blocked_path.is_empty(), "45° cliff must block traversal");

    // Path up the 35° ramp must succeed and preserve 3D Y elevation.
    let ok_path = mesh.find_path_3d([2.0, 0.0, 2.0], [2.0, 4.0 * tan35, 7.5]);
    assert!(ok_path.len() >= 2);
    assert!(ok_path[0][1].abs() < 1e-2);
    assert!(ok_path[ok_path.len() - 1][1] > 2.0);
}

#[cfg(feature = "std")]
#[test]
fn navmesh_multi_layer_bridge_separates_ground_and_deck_and_preserves_3d_y() {
    // Ground floor: x=[0,12], z=[0,4], y=0
    // Bridge deck directly overhead: x=[4,8], z=[0,4], y=3.5 (headroom 3.5m >= 1.8m)
    // Ramp leading up to bridge along z=[4,7] from x=[0,4] -> x=[4,8]: dy=3.5 over dx=6 (~30.2°).
    let positions = [
        // Ground strip (0..4, 4..8, 8..12)
        [0.0, 0.0, 0.0],
        [4.0, 0.0, 0.0],
        [8.0, 0.0, 0.0],
        [12.0, 0.0, 0.0],
        [0.0, 0.0, 4.0],
        [4.0, 0.0, 4.0],
        [8.0, 0.0, 4.0],
        [12.0, 0.0, 4.0],
        // Bridge deck at y = 3.5 over x=[4,8], z=[0,4]
        [4.0, 3.5, 0.0],
        [8.0, 3.5, 0.0],
        [4.0, 3.5, 4.0],
        [8.0, 3.5, 4.0],
        // Side approach ramp landing z=[4,7], x=[0,12] ascending cleanly to bridge west edge (4, 3.5)
        [4.0, 0.0, 4.0],
        [4.0, 0.0, 7.0],
        [-2.0, 0.0, 4.0],
        [-2.0, 0.0, 7.0],
        [4.0, 3.5, 7.0],
    ];
    let triangles = [
        // Ground (y=0)
        [0, 4, 5],
        [0, 5, 1],
        [1, 5, 6],
        [1, 6, 2],
        [2, 6, 7],
        [2, 7, 3],
        // Overhead bridge deck (y=3.5)
        [8, 10, 11],
        [8, 11, 9],
        // Approach ramp along x=[-2..4], z=[4..7]
        [14, 15, 16],
        [14, 16, 10],
    ];
    let cfg = NavMeshBuildConfig {
        check_headroom: false,
        ..NavMeshBuildConfig::default()
    };
    let mesh = NavMeshBuilder::build_from_triangles(&positions, &triangles, &cfg, None).unwrap();
    let view = mesh.as_view();

    // Under-bridge query at (6, 0.1, 2) must select ground (y=0), NOT bridge deck (y=3.5).
    let (under_idx, under_y) = view.find_containing_polygon_3d([6.0, 0.1, 2.0]).unwrap();
    let (over_idx, over_y) = view.find_containing_polygon_3d([6.0, 3.6, 2.0]).unwrap();
    assert_ne!(under_idx, over_idx);
    assert!(under_y.abs() < 1e-3, "expected ground y=0, got {under_y}");
    assert!((over_y - 3.5).abs() < 1e-3, "expected deck y=3.5, got {over_y}");

    // Path walking under the bridge stays at y = 0.0 across the entire span.
    let under_path = mesh.find_path_3d([1.0, 0.0, 2.0], [11.0, 0.0, 2.0]);
    assert!(under_path.len() >= 2);
    for wp in &under_path {
        assert!(wp[1].abs() < 1e-3, "under-bridge path snapped upward to y={}", wp[1]);
    }

    // Bridge deck is NOT falsely linked straight down to the ground underneath!
    let direct_vertical = mesh.find_path_3d([6.0, 0.0, 2.0], [6.0, 3.5, 2.0]);
    assert!(
        direct_vertical.is_empty(),
        "bridge deck must not link vertically to underlying ground"
    );
}
