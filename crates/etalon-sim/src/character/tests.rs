//! Unit Tests for Kinematic Character Controller.

use super::config::*;
use crate::time::FIXED_DELTA_SECONDS;
use etalon_render::water_surface::SubmersionState;

#[test]
fn test_character_gravity_and_grounding() {
    let config = CharacterConfig::default();
    let mut controller = CharacterController::new(config, [0.0, 2.0, 0.0]);

    // Probe that returns flat ground at y = 0
    let flat_ground = |_x: f32, _z: f32| (0.0, [0.0, 1.0, 0.0]);

    assert!(!controller.state.is_grounded);

    // Fall under gravity for 1 second (64 steps)
    for _ in 0..64 {
        controller.step(
            [0.0, 0.0],
            false,
            false,
            false,
            FIXED_DELTA_SECONDS as f32,
            flat_ground,
        );
    }

    // Must have hit ground and grounded state set
    assert!(controller.state.is_grounded);
    assert!((controller.state.position[1] - 0.0).abs() < 1e-4);
    assert_eq!(controller.state.velocity[1], 0.0);
}

#[test]
fn test_character_walk_and_jump() {
    let config = CharacterConfig::default();
    let mut controller = CharacterController::new(config, [0.0, 0.0, 0.0]);
    let flat_ground = |_x: f32, _z: f32| (0.0, [0.0, 1.0, 0.0]);

    // Push forward
    for _ in 0..32 {
        controller.step(
            [1.0, 0.0],
            false,
            false,
            false,
            FIXED_DELTA_SECONDS as f32,
            flat_ground,
        );
    }

    assert!(controller.state.velocity[2] > 0.0);
    assert!(controller.state.position[2] > 0.0);

    // Trigger jump
    controller.step(
        [1.0, 0.0],
        false,
        true,
        false,
        FIXED_DELTA_SECONDS as f32,
        flat_ground,
    );
    assert!(!controller.state.is_grounded);
    assert!(controller.state.velocity[1] > 0.0);
}

#[test]
fn test_character_step_into_water_transition() {
    let config = CharacterConfig::default();
    let mut controller = CharacterController::new(config, [0.0, 0.0, 0.0]);
    let flat_ground = |_x: f32, _z: f32| (0.0, [0.0, 1.0, 0.0]);

    // Water surface at y = 0.35m (wading depth of 0.35m)
    let water_surface = |_x: f32, _z: f32| 0.35;

    let trans = controller.step_with_water(
        [1.0, 0.0],
        false,
        false,
        false,
        FIXED_DELTA_SECONDS as f32,
        flat_ground,
        water_surface,
    );

    assert_eq!(trans, Some(SubmersionState::Wading));
    assert_eq!(controller.state.submersion, SubmersionState::Wading);
    assert!(controller.state.wetness > 0.0);
    assert!((controller.state.water_depth - 0.35).abs() < 1e-4);
}

#[test]
fn test_character_3d_capsule_sweep_and_platform_inheritance() {
    use crate::physics3d::{BroadphaseBvh, ColliderShape3D};
    use etalon_render::spatial_math::pga::motor_translate;

    let config = CharacterConfig::default();
    let mut controller = CharacterController::new(config, [0.0, 0.5, 0.0]);

    let shapes = [ColliderShape3D::Cuboid {
        half_extents: [10.0, 0.5, 10.0],
    }];
    let motors = [motor_translate([0.0, -0.5, 0.0])];
    let platform_vels = [[2.0, 0.0, 0.0]];

    let mut bvh = BroadphaseBvh::<16>::new(0.1);
    bvh.insert(0, shapes[0].world_aabb(&motors[0])).unwrap();

    for _ in 0..32 {
        controller.step_character_3d(
            [0.0, 0.0],
            false,
            false,
            false,
            FIXED_DELTA_SECONDS as f32,
            &bvh,
            &shapes,
            &motors,
            Some(&platform_vels),
        );
    }

    assert!(controller.state.is_grounded);
    assert!((controller.state.position[1] - 0.0).abs() < 0.05);
    assert!(controller.state.position[0] > 0.2);
}

#[test]
fn test_character_stair_stepping_and_step_height_limit() {
    use crate::physics3d::{BroadphaseBvh, ColliderShape3D};
    use etalon_render::spatial_math::pga::motor_translate;

    // Floor at y = 0.0, low step at y = 0.25 (climbable), high step at y = 0.65 (blocked)
    let shapes = [
        ColliderShape3D::Cuboid {
            half_extents: [10.0, 0.5, 10.0],
        },
        ColliderShape3D::Cuboid {
            half_extents: [4.0, 0.125, 2.5],
        },
        ColliderShape3D::Cuboid {
            half_extents: [4.0, 0.325, 2.0],
        },
    ];
    let motors = [
        motor_translate([0.0, -0.5, 0.0]),
        motor_translate([0.0, 0.125, 3.5]), // step top y = 0.25 at z = 1.0..6.0
        motor_translate([0.0, 0.325, 8.0]), // step top y = 0.65 at z = 6.0..10.0 (0.40m rise > 0.35m limit)
    ];
    let mut bvh = BroadphaseBvh::<16>::new(0.1);
    for i in 0..3 {
        bvh.insert(i as u32, shapes[i].world_aabb(&motors[i]))
            .unwrap();
    }

    let config = CharacterConfig {
        step_up_height_m: 0.35,
        ..CharacterConfig::default()
    };
    let mut controller = CharacterController::new(config, [0.0, 0.01, 0.0]);
    controller.state.is_grounded = true;
    controller.state.position = [0.0, 0.0, 0.0];

    for _ in 0..96 {
        controller.step_character_3d(
            [1.0, 0.0],
            false,
            false,
            false,
            FIXED_DELTA_SECONDS as f32,
            &bvh,
            &shapes,
            &motors,
            None,
        );
    }

    assert!(controller.state.is_grounded);
    // Climbed the 0.25m step (position[1] >= 0.24) and blocked before the 0.65m step (position[2] < 6.0)
    assert!(
        (controller.state.position[1] - 0.25).abs() < 0.05,
        "expected climb onto y=0.25 step, got y={}",
        controller.state.position[1]
    );
    assert!(
        controller.state.position[2] > 1.2 && controller.state.position[2] < 5.7,
        "expected advance onto tread and block at tall step, got z={}",
        controller.state.position[2]
    );
}

#[test]
fn test_character_downhill_slope_floor_sticking() {
    use crate::physics3d::{BroadphaseBvh, ColliderShape3D};
    use etalon_render::spatial_math::pga::Motor;

    // 22-degree downhill ramp toward +z (positive X rotation pitches +Z downward by right-hand rule)
    let slope_rad = 0.38397f32;
    let half = slope_rad * 0.5;
    let ramp_motor =
        Motor::from_quat_translation([half.cos(), half.sin(), 0.0, 0.0], [0.0, -0.5, 4.0]).unwrap();
    let shapes = [ColliderShape3D::Cuboid {
        half_extents: [6.0, 0.5, 10.0],
    }];
    let motors = [ramp_motor];
    let mut bvh = BroadphaseBvh::<16>::new(0.1);
    bvh.insert(0, shapes[0].world_aabb(&motors[0])).unwrap();

    // Start standing near the top of the ramp at z = 0
    let mut controller = CharacterController::new(
        CharacterConfig {
            stick_to_floor_m: 0.25,
            ..CharacterConfig::default()
        },
        [0.0, 1.5, 0.0],
    );

    // Settle onto ramp first
    for _ in 0..24 {
        controller.step_character_3d(
            [0.0, 0.0],
            false,
            false,
            false,
            FIXED_DELTA_SECONDS as f32,
            &bvh,
            &shapes,
            &motors,
            None,
        );
    }
    assert!(controller.state.is_grounded);
    let start_y = controller.state.position[1];

    // Sprint downhill (+z) and assert ground contact sticks on every single step
    for step_idx in 0..40 {
        controller.step_character_3d(
            [1.0, 0.0],
            true,
            false,
            false,
            FIXED_DELTA_SECONDS as f32,
            &bvh,
            &shapes,
            &motors,
            None,
        );
        assert!(
            controller.state.is_grounded,
            "lost ground sticking while sprinting downhill at step {step_idx}"
        );
    }
    assert!(controller.state.position[2] > 2.5);
    assert!(controller.state.position[1] < start_y - 0.5);
}

#[test]
fn test_character_steep_v_groove_funnel_slide_without_ping_pong() {
    use crate::physics3d::{BroadphaseBvh, ColliderShape3D};
    use etalon_render::spatial_math::pga::Motor;

    fn quat_mul(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
        [
            a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
            a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
            a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
            a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
        ]
    }

    // Compose q_x(+0.25) * q_z(+-1.05) so both walls tilt ~61 deg inward and pitch downhill toward +Z.
    let hx = 0.125f32;
    let hz = 0.525f32;
    let qx = [hx.cos(), hx.sin(), 0.0, 0.0];
    let q_left = quat_mul(qx, [hz.cos(), 0.0, 0.0, -hz.sin()]);
    let q_right = quat_mul(qx, [hz.cos(), 0.0, 0.0, hz.sin()]);

    let tmp_l = Motor::from_quat_translation(q_left, [0.0; 3]).unwrap();
    let tmp_r = Motor::from_quat_translation(q_right, [0.0; 3]).unwrap();
    let n_left = tmp_l.transform_vector([0.0, 1.0, 0.0]);
    let n_right = tmp_r.transform_vector([0.0, 1.0, 0.0]);

    // Shift each slab by -0.25 * n so both top surfaces intersect symmetrically along [0, 0, 0] -> +Z.
    let shapes = [
        ColliderShape3D::Cuboid {
            half_extents: [2.0, 0.25, 10.0],
        },
        ColliderShape3D::Cuboid {
            half_extents: [2.0, 0.25, 10.0],
        },
    ];
    let motors = [
        Motor::from_quat_translation(
            q_left,
            [-n_left[0] * 0.25, -n_left[1] * 0.25, -n_left[2] * 0.25],
        )
        .unwrap(),
        Motor::from_quat_translation(
            q_right,
            [-n_right[0] * 0.25, -n_right[1] * 0.25, -n_right[2] * 0.25],
        )
        .unwrap(),
    ];
    let mut bvh = BroadphaseBvh::<16>::new(0.1);
    bvh.insert(0, shapes[0].world_aabb(&motors[0])).unwrap();
    bvh.insert(1, shapes[1].world_aabb(&motors[1])).unwrap();

    let mut controller = CharacterController::new(CharacterConfig::default(), [0.0, 0.9, 0.0]);
    let mut max_abs_x = 0.0f32;
    let mut prev_z = controller.state.position[2];

    for _ in 0..80 {
        controller.step_character_3d(
            [0.0, 0.0],
            false,
            false,
            false,
            FIXED_DELTA_SECONDS as f32,
            &bvh,
            &shapes,
            &motors,
            None,
        );
        max_abs_x = max_abs_x.max(controller.state.position[0].abs());
        assert!(
            controller.state.position[2] >= prev_z - 1e-4,
            "groove slide reversed backward along +z"
        );
        prev_z = controller.state.position[2];
    }

    assert!(!controller.state.is_grounded);
    assert!(controller.state.position[2] > 0.25);
    assert!(
        max_abs_x < 0.02 && controller.state.velocity[0].abs() < 1e-3,
        "V-groove induced lateral ping-pong: max_abs_x={max_abs_x}, vx={}",
        controller.state.velocity[0]
    );
}

#[test]
fn test_character_moving_platform_motor_frame_carry() {
    use crate::physics3d::{BroadphaseBvh, ColliderShape3D};
    use etalon_render::spatial_math::pga::{motor_translate, Motor};

    let shapes = [ColliderShape3D::Cuboid {
        half_extents: [5.0, 0.5, 5.0],
    }];
    let mut motors = [motor_translate([0.0, -0.5, 0.0])];
    let mut bvh = BroadphaseBvh::<16>::new(0.1);
    let slot = bvh.insert(0, shapes[0].world_aabb(&motors[0])).unwrap();

    let mut controller = CharacterController::new(CharacterConfig::default(), [1.0, 0.5, 0.0]);
    // Settle onto platform
    for _ in 0..24 {
        controller.step_character_3d(
            [0.0, 0.0],
            false,
            false,
            false,
            FIXED_DELTA_SECONDS as f32,
            &bvh,
            &shapes,
            &motors,
            None,
        );
    }
    assert!(controller.state.is_grounded);

    // Move and rotate platform via PGA Motor only (no velocity array)
    let mut angle = 0.0f32;
    let mut px = 0.0f32;
    for _ in 0..20 {
        angle += 0.025;
        px += 0.05;
        let ha = 0.5 * angle;
        motors[0] =
            Motor::from_quat_translation([ha.cos(), 0.0, ha.sin(), 0.0], [px, -0.5, 0.0]).unwrap();
        bvh.update(slot, shapes[0].world_aabb(&motors[0]));
        controller.step_character_3d(
            [0.0, 0.0],
            false,
            false,
            false,
            FIXED_DELTA_SECONDS as f32,
            &bvh,
            &shapes,
            &motors,
            None,
        );
    }

    assert!(controller.state.is_grounded);
    assert!(controller.state.position[0] > 1.2);
    assert!(controller.state.yaw.abs() > 0.25);
}
