// Copyright (c) 2026 Timothy Charles Holborn. Licensed under CC BY-NC-ND 4.0
//! Integration tests verifying `QuadBvh64` + `StaticTriMeshBvh` wiring into
//! `xpbd_solver` and `character::physics_step`.

use super::*;
use crate::character::{CharacterConfig, CharacterController};
use crate::time::FIXED_DELTA_SECONDS;
use etalon_render::spatial_math::pga::motor_translate;

#[cfg(feature = "std")]
fn build_bridge_over_ground_mesh() -> OwnedStaticTriMeshBvh {
    // Ground floor: x=[-6, 6], z=[-4, 16], y=0.0 (normal +Y)
    // Overhead bridge deck: x=[-3, 3], z=[4, 8], top y=3.0 (+Y) and underside y=2.6 (-Y).
    // Standing capsule height is 1.8m -> 0.8m clearance beneath deck underside!
    let positions = [
        // Ground
        [-6.0, 0.0, -4.0],
        [6.0, 0.0, -4.0],
        [6.0, 0.0, 16.0],
        [-6.0, 0.0, 16.0],
        // Bridge deck top (y=3.0, normal +Y)
        [-3.0, 3.0, 4.0],
        [3.0, 3.0, 4.0],
        [3.0, 3.0, 8.0],
        [-3.0, 3.0, 8.0],
        // Bridge deck underside (y=2.6, normal -Y)
        [-3.0, 2.6, 4.0],
        [3.0, 2.6, 4.0],
        [3.0, 2.6, 8.0],
        [-3.0, 2.6, 8.0],
    ];
    let triangles = [
        // Ground (+Y)
        [0, 3, 2],
        [0, 2, 1],
        // Bridge top (+Y)
        [4, 7, 6],
        [4, 6, 5],
        // Bridge underside (-Y)
        [8, 9, 10],
        [8, 10, 11],
    ];
    OwnedStaticTriMeshBvh::from_mesh(&positions, &triangles, 0.087)
}

#[cfg(feature = "std")]
#[test]
fn character_walks_under_bridge_without_snapping_upward() {
    let owned = build_bridge_over_ground_mesh();
    let mesh = owned.as_view();
    let bvh = BroadphaseBvh::<8>::new(0.1);
    let mut ctrl = CharacterController::new(
        CharacterConfig {
            max_slope_angle: 42.0_f32.to_radians(),
            ..CharacterConfig::default()
        },
        [0.0, 0.0, 0.0],
    );
    ctrl.state.is_grounded = true;

    // Walk forward along +Z straight under the overhead bridge spanning z=[4, 8].
    for step in 0..160 {
        ctrl.step_character_3d_with_trimesh(
            [1.0, 0.0],
            false,
            false,
            false,
            FIXED_DELTA_SECONDS as f32,
            &bvh,
            &[],
            &[],
            None,
            Some(&mesh),
        );
        assert!(
            ctrl.state.position[1] < 0.25,
            "character snapped upward onto bridge deck at step {step}: pos={:?}",
            ctrl.state.position
        );
    }

    assert!(
        ctrl.state.position[2] > 9.0,
        "character should have passed completely under the bridge, got z={}",
        ctrl.state.position[2]
    );
    assert!(ctrl.state.is_grounded);
    assert!(ctrl.state.position[1].abs() < 0.05);
}

#[cfg(feature = "std")]
#[test]
fn character_jump_under_low_bridge_clamps_against_underside_without_snapping_up() {
    let owned = build_bridge_over_ground_mesh();
    let mesh = owned.as_view();
    let bvh = BroadphaseBvh::<8>::new(0.1);
    let mut ctrl = CharacterController::new(CharacterConfig::default(), [0.0, 0.0, 6.0]);
    ctrl.state.is_grounded = true;

    let mut max_head_y = 0.0f32;
    for step in 0..96 {
        ctrl.step_character_3d_with_trimesh(
            [0.0, 0.0],
            false,
            step == 0,
            false,
            FIXED_DELTA_SECONDS as f32,
            &bvh,
            &[],
            &[],
            None,
            Some(&mesh),
        );
        let head_y = ctrl.state.position[1] + ctrl.config.height;
        if head_y > max_head_y {
            max_head_y = head_y;
        }
        assert!(
            ctrl.state.position[1] < 1.5,
            "jumped capsule snapped onto bridge deck at step {step}: pos={:?}",
            ctrl.state.position
        );
    }
    assert!(
        max_head_y <= 2.65,
        "head penetrated through bridge underside (y=2.6): max_head_y={max_head_y}"
    );
}

#[cfg(feature = "std")]
#[test]
fn character_blocked_by_slope_steeper_than_42_degrees_on_trimesh() {
    // Flat floor z=[-4, 2] at y=0, meeting a 45° ramp z=[2, 6], y=[0, 4] (> 42° limit).
    let positions = [
        [-4.0, 0.0, -4.0],
        [4.0, 0.0, -4.0],
        [4.0, 0.0, 2.0],
        [-4.0, 0.0, 2.0],
        [4.0, 4.0, 6.0],
        [-4.0, 4.0, 6.0],
    ];
    let triangles = [[0, 3, 2], [0, 2, 1], [3, 5, 4], [3, 4, 2]];
    let owned = OwnedStaticTriMeshBvh::from_mesh(&positions, &triangles, 0.087);
    let mesh = owned.as_view();
    let bvh = BroadphaseBvh::<8>::new(0.1);
    let mut ctrl = CharacterController::new(
        CharacterConfig {
            max_slope_angle: 42.0_f32.to_radians(),
            ..CharacterConfig::default()
        },
        [0.0, 0.0, 0.0],
    );
    ctrl.state.is_grounded = true;

    for _ in 0..120 {
        ctrl.step_character_3d_with_trimesh(
            [1.0, 0.0],
            true,
            false,
            false,
            FIXED_DELTA_SECONDS as f32,
            &bvh,
            &[],
            &[],
            None,
            Some(&mesh),
        );
    }

    assert!(
        ctrl.state.position[1] < 0.5,
        "character climbed forbidden 45° (>42°) ramp: pos={:?}",
        ctrl.state.position
    );
    assert!(
        ctrl.state.position[2] < 2.2,
        "character passed base of steep 45° ramp: pos={:?}",
        ctrl.state.position
    );
}

#[cfg(feature = "std")]
#[test]
fn xpbd_dynamic_sphere_and_obb_land_on_trimesh_bridge_and_under_ground() {
    let owned = build_bridge_over_ground_mesh();
    let mesh = owned.as_view();

    let mut bodies = [
        // Sphere above the bridge deck (should land on y = 3.0 -> center y = 3.5).
        RigidBody3D::new_dynamic(
            motor_translate([0.0, 4.5, 6.0]),
            2.0,
            ColliderShape3D::Sphere { radius: 0.5 },
        ),
        // OBB cuboid underneath the bridge deck (should land on ground y = 0.0 -> center y = 0.5).
        RigidBody3D::new_dynamic(
            motor_translate([0.0, 1.4, 6.0]),
            2.0,
            ColliderShape3D::Cuboid {
                half_extents: [0.5, 0.5, 0.5],
            },
        ),
    ];
    let mut joints = [];
    let mut manifolds = [ContactManifold3D::default(); 8];
    let mut m_count = 0usize;
    let mut bvh = BroadphaseBvh::<8>::new(0.1);
    let mut cfg = XpbdSolverConfig::default();

    for _ in 0..96 {
        let _ = step_xpbd_world_with_trimesh(
            &mut bodies,
            &mut joints,
            &mut manifolds,
            &mut m_count,
            &mut bvh,
            Some(&mesh),
            [0.0, -9.81, 0.0],
            FIXED_DELTA_SECONDS as f32,
            4,
            &mut cfg,
        );
    }

    let sphere_y = bodies[0].pose.translation()[1];
    let box_y = bodies[1].pose.translation()[1];
    assert!(
        (sphere_y - 3.5).abs() < 0.08,
        "sphere should rest on bridge deck y=3.5, got {sphere_y}"
    );
    assert!(
        (box_y - 0.5).abs() < 0.08,
        "OBB under bridge should rest on ground y=0.5 without snapping up, got {box_y}"
    );
}
