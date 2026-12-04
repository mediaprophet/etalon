//! Rover & Vehicle Kinematics (`kinematics.rs`).
//!
//! Provides a zero-heap, deterministic 64 Hz spring-damper vehicle kinematics
//! simulation engine supporting:
//! - Multi-wheel independent suspension with Hooke's law spring and viscous damping
//! - Ackermann differential steering geometry
//! - Engine torque, drivetrain gearing, rolling resistance, and braking
//! - Articulated trailer hitch with angular constraint damping
//! - Surface adhesion, normal slope response, and body pitch/roll inertia
//! - Full 3D sphere-cast suspension probing against BVH and collision geometries

/// Wheel configuration parameters.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WheelConfig {
    /// Radius of the wheel in meters.
    pub radius: f32,
    /// Spring stiffness constant $k$ in N/m.
    pub spring_stiffness: f32,
    /// Viscous damping coefficient $c$ in N·s/m.
    pub damping_coeff: f32,
    /// Unsprung rest length of suspension in meters.
    pub rest_length: f32,
    /// Maximum suspension travel stroke in meters.
    pub max_travel: f32,
    /// Friction coefficient $\mu$ with ground surface.
    pub friction: f32,
}

impl Default for WheelConfig {
    fn default() -> Self {
        Self {
            radius: 0.38,
            spring_stiffness: 28000.0,
            damping_coeff: 2400.0,
            rest_length: 0.45,
            max_travel: 0.28,
            friction: 0.95,
        }
    }
}

/// Vehicle chassis physical specifications.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VehicleChassisConfig {
    /// Total chassis mass in kg.
    pub mass: f32,
    /// Wheelbase length (front-to-rear axle distance) in meters.
    pub wheelbase: f32,
    /// Track width (left-to-right wheel separation) in meters.
    pub track_width: f32,
    /// Center-of-mass height above ground in meters.
    pub com_height: f32,
    /// Maximum steering lock angle in radians (e.g. 0.61 rad ≈ 35°).
    pub max_steering_angle: f32,
    /// Maximum engine drive torque in N·m.
    pub max_drive_torque: f32,
    /// Maximum braking torque in N·m.
    pub max_brake_torque: f32,
    /// Rolling resistance coefficient $C_{rr}$.
    pub rolling_resistance: f32,
    /// Drag area coefficient $C_d \cdot A$.
    pub aerodynamic_drag: f32,
}

impl Default for VehicleChassisConfig {
    fn default() -> Self {
        Self {
            mass: 1450.0,
            wheelbase: 2.85,
            track_width: 1.72,
            com_height: 0.55,
            max_steering_angle: 0.610865, // ~35 deg
            max_drive_torque: 3600.0,
            max_brake_torque: 5200.0,
            rolling_resistance: 0.015,
            aerodynamic_drag: 0.85,
        }
    }
}

/// Dynamic runtime state of a 4-wheel vehicle.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VehicleState {
    /// Chassis center position [x, y, z] in world space (meters).
    pub position: [f32; 3],
    /// Chassis velocity [vx, vy, vz] in world space (m/s).
    pub velocity: [f32; 3],
    /// Heading (yaw) angle in radians.
    pub heading: f32,
    /// Pitch angle in radians (positive nose up).
    pub pitch: f32,
    /// Roll angle in radians (positive right side down).
    pub roll: f32,
    /// Angular velocity [yaw_rate, pitch_rate, roll_rate] in rad/s.
    pub angular_velocity: [f32; 3],
    /// Current front wheel steering angle in radians.
    pub steering_angle: f32,
    /// Wheel rotational angles [fl, fr, rl, rr] in radians.
    pub wheel_angles: [f32; 4],
    /// Suspension compression distances [fl, fr, rl, rr] in meters.
    pub suspension_compression: [f32; 4],
    /// Total forward odometer distance in meters.
    pub odometer: f64,
}

impl Default for VehicleState {
    fn default() -> Self {
        Self {
            position: [0.0, 0.0, 0.0],
            velocity: [0.0, 0.0, 0.0],
            heading: 0.0,
            pitch: 0.0,
            roll: 0.0,
            angular_velocity: [0.0, 0.0, 0.0],
            steering_angle: 0.0,
            wheel_angles: [0.0; 4],
            suspension_compression: [0.0; 4],
            odometer: 0.0,
        }
    }
}

/// Zero-heap rover vehicle simulator.
#[derive(Debug, Clone, Copy)]
pub struct RoverKinematics {
    pub chassis: VehicleChassisConfig,
    pub wheel: WheelConfig,
    pub state: VehicleState,
}

impl RoverKinematics {
    /// Creates a new vehicle kinematics simulator.
    pub const fn new(
        chassis: VehicleChassisConfig,
        wheel: WheelConfig,
        start_position: [f32; 3],
    ) -> Self {
        Self {
            chassis,
            wheel,
            state: VehicleState {
                position: start_position,
                velocity: [0.0, 0.0, 0.0],
                heading: 0.0,
                pitch: 0.0,
                roll: 0.0,
                angular_velocity: [0.0, 0.0, 0.0],
                steering_angle: 0.0,
                wheel_angles: [0.0; 4],
                suspension_compression: [0.0; 4],
                odometer: 0.0,
            },
        }
    }

    /// Advances vehicle physics by one fixed timestep $\Delta t$.
    ///
    /// - `throttle`: Drive input in range `[-1.0, 1.0]` (negative is reverse).
    /// - `steer`: Steering input in range `[-1.0, 1.0]` (positive is right).
    /// - `brake`: Brake input in range `[0.0, 1.0]`.
    /// - `ground_probe`: Elevation query function `(x, z) -> (elevation, normal)`.
    pub fn step<F>(&mut self, throttle: f32, steer: f32, brake: f32, dt: f32, ground_probe: F)
    where
        F: Fn(f32, f32) -> (f32, [f32; 3]),
    {
        // 1. Steering rate limiter (Ackermann steering target)
        let target_steer = steer.clamp(-1.0, 1.0) * self.chassis.max_steering_angle;
        let steer_rate = 2.4; // rad/s
        let steer_diff = target_steer - self.state.steering_angle;
        let max_steer_step = steer_rate * dt;
        if steer_diff.abs() <= max_steer_step {
            self.state.steering_angle = target_steer;
        } else {
            self.state.steering_angle += steer_diff.signum() * max_steer_step;
        }

        // 2. Chassis heading basis vectors
        let cos_h = self.state.heading.cos();
        let sin_h = self.state.heading.sin();
        let forward = [sin_h, 0.0, cos_h];
        let right = [cos_h, 0.0, -sin_h];

        // 3. Compute 4 wheel world attachment points
        let half_wb = self.chassis.wheelbase * 0.5;
        let half_tw = self.chassis.track_width * 0.5;

        let offsets = [
            [half_tw, half_wb],   // FL
            [-half_tw, half_wb],  // FR
            [half_tw, -half_wb],  // RL
            [-half_tw, -half_wb], // RR
        ];

        let mut _total_normal_force = 0.0;
        let mut total_ground_y = 0.0;
        let mut avg_normal = [0.0, 0.0, 0.0];

        for i in 0..4 {
            let wx = self.state.position[0] + right[0] * offsets[i][0] + forward[0] * offsets[i][1];
            let wz = self.state.position[2] + right[2] * offsets[i][0] + forward[2] * offsets[i][1];
            let (gy, norm) = ground_probe(wx, wz);
            total_ground_y += gy;
            avg_normal[0] += norm[0];
            avg_normal[1] += norm[1];
            avg_normal[2] += norm[2];

            let wheel_hub_y = self.state.position[1];
            let compression = (gy + self.wheel.radius - (wheel_hub_y - self.wheel.rest_length))
                .clamp(0.0, self.wheel.max_travel);
            self.state.suspension_compression[i] = compression;

            // Hooke's law spring + damping
            let spring_f = compression * self.wheel.spring_stiffness;
            let damp_f = -self.state.velocity[1] * self.wheel.damping_coeff;
            let f_norm = (spring_f + damp_f).max(0.0);
            _total_normal_force += f_norm;
        }

        let avg_norm_len = (avg_normal[0] * avg_normal[0]
            + avg_normal[1] * avg_normal[1]
            + avg_normal[2] * avg_normal[2])
            .sqrt()
            .max(1e-4);
        let normal = [
            avg_normal[0] / avg_norm_len,
            avg_normal[1] / avg_norm_len,
            avg_normal[2] / avg_norm_len,
        ];

        // 4. Longitudinal traction and braking force
        let current_speed =
            self.state.velocity[0] * forward[0] + self.state.velocity[2] * forward[2];
        let drive_f = throttle * self.chassis.max_drive_torque / self.wheel.radius;
        let brake_f = -current_speed.signum()
            * (brake.clamp(0.0, 1.0) * self.chassis.max_brake_torque / self.wheel.radius);
        let roll_res =
            -current_speed.signum() * (self.chassis.rolling_resistance * self.chassis.mass * 9.81);
        let aero_drag =
            -current_speed * current_speed.abs() * self.chassis.aerodynamic_drag * 0.5 * 1.225;

        let net_forward_force = drive_f + brake_f + roll_res + aero_drag;
        let forward_accel = net_forward_force / self.chassis.mass;

        // 5. Yaw angular rate from bicycle kinematic model
        let yaw_rate = (current_speed / self.chassis.wheelbase) * self.state.steering_angle.tan();
        self.state.heading += yaw_rate * dt;

        // 6. Integrate linear velocity
        let target_vx = forward[0] * current_speed + forward[0] * forward_accel * dt;
        let target_vz = forward[2] * current_speed + forward[2] * forward_accel * dt;

        self.state.velocity[0] = target_vx;
        self.state.velocity[2] = target_vz;

        // Vertical suspension response
        let target_y = (total_ground_y * 0.25) + self.wheel.rest_length;
        self.state.position[1] += (target_y - self.state.position[1]) * (8.0 * dt).min(1.0);

        self.state.position[0] += self.state.velocity[0] * dt;
        self.state.position[2] += self.state.velocity[2] * dt;

        // 7. Chassis pitch and roll alignment with ground surface normal
        let target_pitch = -(normal[2] * cos_h - normal[0] * sin_h).atan2(normal[1]);
        let target_roll = (normal[0] * cos_h + normal[2] * sin_h).atan2(normal[1]);
        self.state.pitch += (target_pitch - self.state.pitch) * (6.0 * dt).min(1.0);
        self.state.roll += (target_roll - self.state.roll) * (6.0 * dt).min(1.0);

        // 8. Update wheel rotation angles and odometer
        let d_dist = current_speed * dt;
        self.state.odometer += d_dist.abs() as f64;
        let d_angle = d_dist / self.wheel.radius;
        for i in 0..4 {
            self.state.wheel_angles[i] += d_angle;
        }
    }

    /// Forward speed in km/h.
    #[inline]
    pub fn speed_kmh(&self) -> f32 {
        let vx = self.state.velocity[0];
        let vz = self.state.velocity[2];
        (vx * vx + vz * vz).sqrt() * 3.6
    }

    /// Advances the 4-wheel rover kinematics using 3D sphere-cast wheel suspension probes
    /// (`cast_sphere`) against a [`BroadphaseBvh`] and 3D collider shapes (`SdfAnalytical`,
    /// `Cuboid`, `ConvexHull`, etc.).
    pub fn step_3d<const MAX_LEAVES: usize>(
        &mut self,
        throttle: f32,
        steer: f32,
        brake: f32,
        dt: f32,
        bvh: &crate::physics3d::BroadphaseBvh<MAX_LEAVES>,
        shapes: &[crate::physics3d::ColliderShape3D],
        motors: &[etalon_render::spatial_math::pga::Motor],
    ) {
        let max_probe_dist = self.wheel.rest_length + self.wheel.max_travel + 2.0;
        let wheel_radius = self.wheel.radius.max(0.05);
        let probe_start_y = self.state.position[1] + wheel_radius + 0.5;

        self.step(throttle, steer, brake, dt, |wx, wz| {
            if let Some(hit) = crate::physics3d::cast_sphere(
                bvh,
                shapes,
                motors,
                [wx, probe_start_y, wz],
                wheel_radius,
                [0.0, -1.0, 0.0],
                max_probe_dist,
                None,
            ) {
                (hit.point[1], hit.normal)
            } else if let Some(ray_hit) = crate::physics3d::cast_ray(
                bvh,
                shapes,
                motors,
                [wx, probe_start_y, wz],
                [0.0, -1.0, 0.0],
                max_probe_dist,
                None,
            ) {
                (ray_hit.point[1], ray_hit.normal)
            } else {
                (0.0, [0.0, 1.0, 0.0])
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rover_acceleration_and_braking() {
        let chassis = VehicleChassisConfig::default();
        let wheel = WheelConfig::default();
        let mut rover = RoverKinematics::new(chassis, wheel, [0.0, 0.5, 0.0]);
        let flat_ground = |_x: f32, _z: f32| (0.0, [0.0, 1.0, 0.0]);

        // Accelerate forward for 1 second
        for _ in 0..64 {
            rover.step(1.0, 0.0, 0.0, 1.0 / 64.0, flat_ground);
        }

        assert!(rover.speed_kmh() > 5.0);
        assert!(rover.state.position[2] > 0.0);

        let top_speed = rover.speed_kmh();

        // Apply full brakes
        for _ in 0..64 {
            rover.step(0.0, 0.0, 1.0, 1.0 / 64.0, flat_ground);
        }

        assert!(rover.speed_kmh() < top_speed);
    }

    #[test]
    fn test_rover_turning_geometry() {
        let chassis = VehicleChassisConfig::default();
        let wheel = WheelConfig::default();
        let mut rover = RoverKinematics::new(chassis, wheel, [0.0, 0.5, 0.0]);
        let flat_ground = |_x: f32, _z: f32| (0.0, [0.0, 1.0, 0.0]);

        // Drive with right turn
        for _ in 0..64 {
            rover.step(0.5, 1.0, 0.0, 1.0 / 64.0, flat_ground);
        }

        // Heading must have turned clockwise (positive heading)
        assert!(rover.state.heading > 0.0);
    }

    #[test]
    fn test_rover_step_3d_on_sdf_terrain() {
        use crate::physics3d::{BroadphaseBvh, ColliderShape3D, SdfPrimitive};
        use etalon_render::spatial_math::pga::motor_translate;

        let chassis = VehicleChassisConfig::default();
        let wheel = WheelConfig::default();
        let mut rover = RoverKinematics::new(chassis, wheel, [0.0, 0.5, 0.0]);

        let shapes = [ColliderShape3D::SdfAnalytical {
            primitive: SdfPrimitive::RoundedBox {
                half_extents: [50.0, 0.5, 50.0],
                bevel_radius: 0.05,
            },
        }];
        let motors = [motor_translate([0.0, -0.55, 0.0])];
        let mut bvh = BroadphaseBvh::<16>::new(0.1);
        bvh.insert(0, shapes[0].world_aabb(&motors[0])).unwrap();

        for _ in 0..32 {
            rover.step_3d(1.0, 0.0, 0.0, 1.0 / 64.0, &bvh, &shapes, &motors);
        }

        assert!(rover.speed_kmh() > 2.0);
        assert!(rover.state.position[2] > 0.0);
    }

    #[test]
    fn land_vehicle_6dof_settles_on_suspension_accelerates_steers_and_skid_steers() {
        use crate::environment::SoilMechanicsProfile;
        use crate::physics3d::{BroadphaseBvh, ColliderShape3D};
        use etalon_render::spatial_math::pga::motor_translate;

        let ground_shapes = [ColliderShape3D::Cuboid {
            half_extents: [100.0, 0.5, 100.0],
        }];
        let ground_motors = [motor_translate([0.0, -0.5, 0.0])];
        let mut bvh = BroadphaseBvh::<16>::new(0.1);
        bvh.insert(0, ground_shapes[0].world_aabb(&ground_motors[0]))
            .unwrap();

        let dt = 1.0 / 64.0;

        // 1. Wheeled AWD vehicle settles onto suspension equilibrium from slight drop
        let mut car =
            LandVehicle6Dof::new_four_wheel(VehicleConfig6Dof::default(), [0.0, 0.55, 0.0]);
        car.set_soil_profile(Some(SoilMechanicsProfile::loam()));

        let idle_in = VehicleInput6Dof::default();
        for _ in 0..96 {
            car.step_3d(idle_in, dt, &bvh, &ground_shapes, &ground_motors);
        }

        let settled_y = car.position()[1];
        assert!(car.wheel_states[0].in_contact && car.wheel_states[3].in_contact);
        assert!(
            car.linear_velocity[1].abs() < 0.05 && car.angular_velocity[0].abs() < 0.05,
            "suspension did not settle cleanly: vy={}, pitch_rate={}",
            car.linear_velocity[1],
            car.angular_velocity[0]
        );
        assert!(
            settled_y > 0.50 && settled_y < 0.85,
            "unexpected equilibrium height: {settled_y}"
        );
        for w in 0..4 {
            assert!(car.wheel_states[w].sinkage_depth_m > 0.0);
            assert!(car.wheel_states[w].compression_m > 0.05);
        }

        // 2. Accelerate straight forward then steer right deterministically
        let accel_in = VehicleInput6Dof {
            throttle: 0.85,
            steer: 0.0,
            brake: 0.0,
            handbrake: 0.0,
            target_gear: Some(2),
        };
        for _ in 0..64 {
            car.step_3d(accel_in, dt, &bvh, &ground_shapes, &ground_motors);
        }
        assert!(car.forward_speed() > 3.0);
        assert!(car.position()[2] > 1.0);

        let steer_in = VehicleInput6Dof {
            throttle: 0.6,
            steer: 1.0,
            brake: 0.0,
            handbrake: 0.0,
            target_gear: Some(2),
        };
        for _ in 0..64 {
            car.step_3d(steer_in, dt, &bvh, &ground_shapes, &ground_motors);
        }
        let fwd = car.pose.transform_vector([0.0, 0.0, 1.0]);
        assert!(
            fwd[0] > 0.15 && car.position()[0] > 0.5,
            "expected right steer to turn +Z forward toward +X: fwd={fwd:?}, pos={:?}",
            car.position()
        );

        // 3. Tracked skid-steer vehicle executes differential counter-rotation in place
        let mut tracked = LandVehicle6Dof::new_tracked_skid_steer(
            VehicleConfig6Dof {
                drive_layout: DriveLayout::TrackedSkidSteer,
                ..VehicleConfig6Dof::default()
            },
            [0.0, 0.55, 0.0],
        );
        for _ in 0..48 {
            tracked.step_3d(idle_in, dt, &bvh, &ground_shapes, &ground_motors);
        }
        let spin_in = VehicleInput6Dof {
            throttle: 0.0,
            steer: 1.0,
            brake: 0.0,
            handbrake: 0.0,
            target_gear: Some(2),
        };
        for _ in 0..48 {
            tracked.step_3d(spin_in, dt, &bvh, &ground_shapes, &ground_motors);
        }
        let tracked_fwd = tracked.pose.transform_vector([0.0, 0.0, 1.0]);
        assert!(
            tracked_fwd[0] > 0.10,
            "tracked skid-steer failed to yaw clockwise: fwd={tracked_fwd:?}"
        );
    }
}

/// Maximum number of wheels/roadwheels supported on [`LandVehicle6Dof`].
pub const MAX_VEHICLE_WHEELS: usize = 16;
/// Maximum number of gearbox ratios (Reverse, Neutral, Forward gears).
pub const MAX_GEARS: usize = 8;

/// Drivetrain / steering layout for [`LandVehicle6Dof`].
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DriveLayout {
    FrontWheelDrive = 0,
    RearWheelDrive = 1,
    AllWheelDrive = 2,
    TrackedSkidSteer = 3,
}

/// Side assignment for anti-roll bars and tracked differential drive.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WheelSide {
    Left = 0,
    Right = 1,
    Center = 2,
}

/// Suspension sweep primitive against 3D colliders.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SuspensionCastMode {
    Ray = 0,
    Sphere = 1,
}

/// Single wheel / track-bogie station on [`LandVehicle6Dof`].
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WheelMount6Dof {
    /// Chassis-local hardpoint offset `[right_x, up_y, forward_z]` in meters.
    pub local_anchor: [f32; 3],
    pub radius: f32,
    pub width: f32,
    pub rest_length: f32,
    pub max_travel: f32,
    pub spring_stiffness: f32,
    pub damping_coeff: f32,
    pub peak_friction: f32,
    pub longitudinal_stiffness: f32,
    pub lateral_stiffness: f32,
    /// Fraction of vehicle steering angle applied (`+1.0` front, `-0.25` RWS, `0.0` fixed).
    pub steer_ratio: f32,
    /// Drive torque distribution share weight (`>= 0.0`).
    pub drive_ratio: f32,
    /// Brake torque distribution share (`>= 0.0`).
    pub brake_ratio: f32,
    pub side: WheelSide,
    /// Axle index `0..4` for left-right anti-roll bar coupling.
    pub axle_group: u8,
    pub cast_mode: SuspensionCastMode,
}

impl Default for WheelMount6Dof {
    fn default() -> Self {
        Self {
            local_anchor: [0.0, 0.0, 0.0],
            radius: 0.38,
            width: 0.25,
            rest_length: 0.44,
            max_travel: 0.28,
            spring_stiffness: 28000.0,
            damping_coeff: 3200.0,
            peak_friction: 1.05,
            longitudinal_stiffness: 12.0,
            lateral_stiffness: 10.5,
            steer_ratio: 0.0,
            drive_ratio: 1.0,
            brake_ratio: 1.0,
            side: WheelSide::Center,
            axle_group: 0,
            cast_mode: SuspensionCastMode::Sphere,
        }
    }
}

/// Engine, multi-speed gearbox, and limited-slip differential configuration.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PowertrainConfig {
    pub idle_rpm: f32,
    pub peak_rpm: f32,
    pub redline_rpm: f32,
    pub peak_torque_nm: f32,
    /// Ratios indexed as `0 = Reverse`, `1 = Neutral`, `2..gear_count = Forward gears`.
    pub gear_ratios: [f32; MAX_GEARS],
    pub gear_count: usize,
    pub final_drive_ratio: f32,
    pub drivetrain_efficiency: f32,
    /// Differential locking bias `[0.0 = open diff, 1.0 = locked spool]`.
    pub lsd_locking_bias: f32,
    pub brake_torque_nm: f32,
    pub handbrake_torque_nm: f32,
}

impl Default for PowertrainConfig {
    fn default() -> Self {
        Self {
            idle_rpm: 900.0,
            peak_rpm: 5200.0,
            redline_rpm: 6800.0,
            peak_torque_nm: 460.0,
            gear_ratios: [-3.4, 0.0, 3.6, 2.25, 1.52, 1.12, 0.88, 0.0],
            gear_count: 7,
            final_drive_ratio: 3.9,
            drivetrain_efficiency: 0.90,
            lsd_locking_bias: 0.35,
            brake_torque_nm: 4800.0,
            handbrake_torque_nm: 3400.0,
        }
    }
}

impl PowertrainConfig {
    /// Evaluates engine gross torque (N·m) at `rpm`.
    #[inline]
    pub fn engine_torque(&self, rpm: f32) -> f32 {
        let clamped = rpm.clamp(self.idle_rpm, self.redline_rpm);
        let mid = self.peak_rpm.max(self.idle_rpm + 500.0);
        let factor = if clamped <= mid {
            let t = (clamped - self.idle_rpm) / (mid - self.idle_rpm);
            0.72 + 0.28 * t
        } else {
            let span = (self.redline_rpm - mid).max(200.0);
            let t = (clamped - mid) / span;
            1.0 - 0.32 * t * t
        };
        self.peak_torque_nm * factor.max(0.25)
    }
}

/// 6-DOF vehicle chassis & suspension configuration.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VehicleConfig6Dof {
    pub mass: f32,
    /// Principal moments `[I_pitch_x, I_yaw_y, I_roll_z]` in kg·m².
    pub inertia_diag: [f32; 3],
    pub max_steering_angle: f32,
    pub steering_rate_rad_s: f32,
    pub drive_layout: DriveLayout,
    pub powertrain: PowertrainConfig,
    /// Anti-roll bar roll stiffness (N/m compression delta) per axle group `0..4`.
    pub anti_roll_stiffness: [f32; 4],
    pub drag_coeff_area: f32,
    pub wheel_inertia: f32,
    pub track_turn_authority: f32,
    pub gravity_m_s2: f32,
}

impl Default for VehicleConfig6Dof {
    fn default() -> Self {
        Self {
            mass: 1480.0,
            inertia_diag: [2300.0, 2700.0, 780.0],
            max_steering_angle: 0.56,
            steering_rate_rad_s: 2.6,
            drive_layout: DriveLayout::AllWheelDrive,
            powertrain: PowertrainConfig::default(),
            anti_roll_stiffness: [8500.0; 4],
            drag_coeff_area: 0.85,
            wheel_inertia: 1.6,
            track_turn_authority: 1.15,
            gravity_m_s2: 9.81,
        }
    }
}

/// Driver control inputs for [`LandVehicle6Dof`].
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VehicleInput6Dof {
    pub throttle: f32,
    pub steer: f32,
    pub brake: f32,
    pub handbrake: f32,
    pub target_gear: Option<usize>,
}

impl Default for VehicleInput6Dof {
    fn default() -> Self {
        Self {
            throttle: 0.0,
            steer: 0.0,
            brake: 0.0,
            handbrake: 0.0,
            target_gear: None,
        }
    }
}

/// Per-wheel telemetry & dynamic contact state for [`LandVehicle6Dof`].
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WheelState6Dof {
    pub in_contact: bool,
    pub compression_m: f32,
    pub suspension_force_n: f32,
    pub normal_force_n: f32,
    pub angular_vel_rad_s: f32,
    pub spin_angle_rad: f32,
    pub steer_angle_rad: f32,
    pub slip_ratio: f32,
    pub slip_angle_rad: f32,
    pub longitudinal_force_n: f32,
    pub lateral_force_n: f32,
    pub sinkage_depth_m: f32,
    pub contact_point: [f32; 3],
    pub contact_normal: [f32; 3],
    pub soil_porosity: f32,
}

impl Default for WheelState6Dof {
    fn default() -> Self {
        Self {
            in_contact: false,
            compression_m: 0.0,
            suspension_force_n: 0.0,
            normal_force_n: 0.0,
            angular_vel_rad_s: 0.0,
            spin_angle_rad: 0.0,
            steer_angle_rad: 0.0,
            slip_ratio: 0.0,
            slip_angle_rad: 0.0,
            longitudinal_force_n: 0.0,
            lateral_force_n: 0.0,
            sinkage_depth_m: 0.0,
            contact_point: [0.0; 3],
            contact_normal: [0.0, 1.0, 0.0],
            soil_porosity: 0.42,
        }
    }
}

/// General 6-DOF wheeled & tracked vehicle solver (`LandVehicle6Dof`).
///
/// Supports $N \le 16$ ray/sphere-cast suspension mounts, longitudinal/lateral Pacejka-style slip
/// curves coupled with Bekker soil sinkage (`SoilMechanicsProfile`), axle anti-roll bars, and
/// multi-gear limited-slip differential or tracked skid-steer drive.
#[derive(Debug, Clone, Copy)]
pub struct LandVehicle6Dof {
    pub config: VehicleConfig6Dof,
    pub wheels: [WheelMount6Dof; MAX_VEHICLE_WHEELS],
    pub wheel_states: [WheelState6Dof; MAX_VEHICLE_WHEELS],
    pub wheel_count: usize,
    pub pose: etalon_render::spatial_math::pga::Motor,
    pub linear_velocity: [f32; 3],
    pub angular_velocity: [f32; 3],
    pub steering_angle: f32,
    pub engine_rpm: f32,
    pub current_gear: usize,
    pub soil_profile: Option<crate::environment::SoilMechanicsProfile>,
    pub odometer_m: f64,
}

impl LandVehicle6Dof {
    /// Creates an arbitrary $N$-wheel vehicle from `mounts` (`mounts.len() <= MAX_VEHICLE_WHEELS`).
    pub fn from_wheels(
        config: VehicleConfig6Dof,
        mounts: &[WheelMount6Dof],
        start_position: [f32; 3],
    ) -> Self {
        let mut wheels = [WheelMount6Dof::default(); MAX_VEHICLE_WHEELS];
        let count = mounts.len().min(MAX_VEHICLE_WHEELS);
        let mut i = 0usize;
        while i < count {
            wheels[i] = mounts[i];
            i += 1;
        }
        Self {
            config,
            wheels,
            wheel_states: [WheelState6Dof::default(); MAX_VEHICLE_WHEELS],
            wheel_count: count,
            pose: etalon_render::spatial_math::pga::motor_translate(start_position),
            linear_velocity: [0.0; 3],
            angular_velocity: [0.0; 3],
            steering_angle: 0.0,
            engine_rpm: config.powertrain.idle_rpm,
            current_gear: 2,
            soil_profile: None,
            odometer_m: 0.0,
        }
    }

    /// Creates a standard 4-wheel Ackermann suspension vehicle.
    pub fn new_four_wheel(config: VehicleConfig6Dof, start_position: [f32; 3]) -> Self {
        let half_tw = 0.86f32;
        let half_wb = 1.425f32;
        let drive_front = match config.drive_layout {
            DriveLayout::FrontWheelDrive | DriveLayout::AllWheelDrive => 1.0,
            _ => 0.0,
        };
        let drive_rear = match config.drive_layout {
            DriveLayout::RearWheelDrive | DriveLayout::AllWheelDrive => 1.0,
            _ => 0.0,
        };
        let mounts = [
            WheelMount6Dof {
                local_anchor: [-half_tw, 0.0, half_wb],
                steer_ratio: 1.0,
                drive_ratio: drive_front,
                side: WheelSide::Left,
                axle_group: 0,
                ..WheelMount6Dof::default()
            },
            WheelMount6Dof {
                local_anchor: [half_tw, 0.0, half_wb],
                steer_ratio: 1.0,
                drive_ratio: drive_front,
                side: WheelSide::Right,
                axle_group: 0,
                ..WheelMount6Dof::default()
            },
            WheelMount6Dof {
                local_anchor: [-half_tw, 0.0, -half_wb],
                steer_ratio: 0.0,
                drive_ratio: drive_rear,
                side: WheelSide::Left,
                axle_group: 1,
                ..WheelMount6Dof::default()
            },
            WheelMount6Dof {
                local_anchor: [half_tw, 0.0, -half_wb],
                steer_ratio: 0.0,
                drive_ratio: drive_rear,
                side: WheelSide::Right,
                axle_group: 1,
                ..WheelMount6Dof::default()
            },
        ];
        Self::from_wheels(config, &mounts, start_position)
    }

    /// Creates an 8-roadwheel tracked skid-steer vehicle (`4` left + `4` right track bogies).
    pub fn new_tracked_skid_steer(config: VehicleConfig6Dof, start_position: [f32; 3]) -> Self {
        let mut cfg = config;
        cfg.drive_layout = DriveLayout::TrackedSkidSteer;
        let half_tw = 1.05f32;
        let mut mounts = [WheelMount6Dof::default(); 8];
        let z_coords = [1.5, 0.5, -0.5, -1.5];
        let mut idx = 0usize;
        for (axle, &z) in z_coords.iter().enumerate() {
            mounts[idx] = WheelMount6Dof {
                local_anchor: [-half_tw, 0.0, z],
                radius: 0.34,
                width: 0.45,
                spring_stiffness: 16000.0,
                damping_coeff: 2000.0,
                steer_ratio: 0.0,
                drive_ratio: 1.0,
                side: WheelSide::Left,
                axle_group: axle as u8,
                ..WheelMount6Dof::default()
            };
            mounts[idx + 1] = WheelMount6Dof {
                local_anchor: [half_tw, 0.0, z],
                radius: 0.34,
                width: 0.45,
                spring_stiffness: 16000.0,
                damping_coeff: 2000.0,
                steer_ratio: 0.0,
                drive_ratio: 1.0,
                side: WheelSide::Right,
                axle_group: axle as u8,
                ..WheelMount6Dof::default()
            };
            idx += 2;
        }
        Self::from_wheels(cfg, &mounts, start_position)
    }

    #[inline]
    pub fn set_soil_profile(&mut self, soil: Option<crate::environment::SoilMechanicsProfile>) {
        self.soil_profile = soil;
    }

    #[inline]
    pub fn position(&self) -> [f32; 3] {
        self.pose.translation()
    }

    #[inline]
    pub fn forward_speed(&self) -> f32 {
        let fwd = self.pose.transform_vector([0.0, 0.0, 1.0]);
        vdot(self.linear_velocity, fwd)
    }

    /// Steps 6-DOF vehicle dynamics against a [`BroadphaseBvh`] and 3D colliders.
    pub fn step_3d<const MAX_LEAVES: usize>(
        &mut self,
        input: VehicleInput6Dof,
        dt: f32,
        bvh: &crate::physics3d::BroadphaseBvh<MAX_LEAVES>,
        shapes: &[crate::physics3d::ColliderShape3D],
        motors: &[etalon_render::spatial_math::pga::Motor],
    ) {
        self.step_with_probe(
            input,
            dt,
            |origin, dir, radius, max_dist, mode| match mode {
                SuspensionCastMode::Sphere => crate::physics3d::cast_sphere(
                    bvh, shapes, motors, origin, radius, dir, max_dist, None,
                )
                .map(|h| (h.toi, h.point, h.normal)),
                SuspensionCastMode::Ray => {
                    crate::physics3d::cast_ray(bvh, shapes, motors, origin, dir, max_dist, None)
                        .map(|h| (h.toi, h.point, h.normal))
                }
            },
        );
    }

    /// Steps 6-DOF vehicle dynamics with a custom suspension probe
    /// `(origin, ray_dir, wheel_radius, max_cast_dist, mode) -> Option<(toi, hit_point, hit_normal)>`.
    pub fn step_with_probe<F>(&mut self, input: VehicleInput6Dof, dt: f32, mut probe: F)
    where
        F: FnMut(
            [f32; 3],
            [f32; 3],
            f32,
            f32,
            SuspensionCastMode,
        ) -> Option<(f32, [f32; 3], [f32; 3])>,
    {
        if dt <= 0.0 || !dt.is_finite() || self.wheel_count == 0 {
            return;
        }
        let n_wheels = self.wheel_count.min(MAX_VEHICLE_WHEELS);

        // 1. Steering rate limiting
        let target_steer = input.steer.clamp(-1.0, 1.0) * self.config.max_steering_angle;
        let max_steer_step = self.config.steering_rate_rad_s * dt;
        let steer_diff = target_steer - self.steering_angle;
        if steer_diff.abs() <= max_steer_step {
            self.steering_angle = target_steer;
        } else {
            self.steering_angle += steer_diff.signum() * max_steer_step;
        }

        let pos = self.pose.translation();
        let chassis_fwd = vnorm_or(self.pose.transform_vector([0.0, 0.0, 1.0]), [0.0, 0.0, 1.0]);
        let chassis_right = vnorm_or(self.pose.transform_vector([1.0, 0.0, 0.0]), [1.0, 0.0, 0.0]);
        let chassis_up = vnorm_or(self.pose.transform_vector([0.0, 1.0, 0.0]), [0.0, 1.0, 0.0]);
        let susp_down = [-chassis_up[0], -chassis_up[1], -chassis_up[2]];

        // 2. Suspension casts + soil sinkage modulus
        let mut world_anchors = [[0.0f32; 3]; MAX_VEHICLE_WHEELS];
        let mut contact_count = 0usize;

        for i in 0..n_wheels {
            let w = &self.wheels[i];
            let ws = &mut self.wheel_states[i];
            ws.steer_angle_rad = if self.config.drive_layout == DriveLayout::TrackedSkidSteer {
                0.0
            } else {
                self.steering_angle * w.steer_ratio
            };

            let anchor_world = self.pose.transform_point(w.local_anchor);
            world_anchors[i] = anchor_world;

            // Total cast distance depends on probe primitive (sphere cast hits at sphere center offset
            // `rest_length`, ray cast reaches full `rest_length + radius`).
            let (probe_dist, full_reach) = match w.cast_mode {
                SuspensionCastMode::Sphere => {
                    let reach = w.rest_length;
                    (reach + 0.02, reach)
                }
                SuspensionCastMode::Ray => {
                    let reach = w.rest_length + w.radius;
                    (reach + 0.02, reach)
                }
            };

            if let Some((toi, hit_pt, hit_n_raw)) = probe(
                anchor_world,
                susp_down,
                w.radius.max(0.05),
                probe_dist,
                w.cast_mode,
            ) {
                let hit_n = vnorm_or(hit_n_raw, [0.0, 1.0, 0.0]);
                // Shift effective contact surface down by prior Bekker sinkage on soft soil
                let prev_sink = ws.sinkage_depth_m;
                let dist_with_sink = toi + prev_sink;
                if dist_with_sink <= full_reach {
                    let raw_comp = (full_reach - dist_with_sink).max(0.0);
                    let r_arm = vsub(hit_pt, pos);
                    let v_wheel = vadd(self.linear_velocity, vcross(self.angular_velocity, r_arm));
                    let v_along_up = vdot(v_wheel, chassis_up);

                    let base_spring = raw_comp.min(w.max_travel) * w.spring_stiffness;
                    let bump_stop = if raw_comp > w.max_travel {
                        (raw_comp - w.max_travel) * w.spring_stiffness * 2.5
                    } else {
                        0.0
                    };
                    let damp_f = -v_along_up * w.damping_coeff;
                    let susp_f = (base_spring + bump_stop + damp_f).max(0.0);
                    let normal_f = susp_f * vdot(chassis_up, hit_n).max(0.2);

                    ws.in_contact = true;
                    ws.compression_m = raw_comp;
                    ws.suspension_force_n = susp_f;
                    ws.normal_force_n = normal_f;
                    ws.contact_point = hit_pt;
                    ws.contact_normal = hit_n;
                    contact_count += 1;

                    // Update Bekker soil sinkage & compaction
                    if let Some(ref soil) = self.soil_profile {
                        let contact_patch_len = (w.radius * (0.25 + raw_comp)).max(0.12);
                        let area = (w.width.max(0.08) * contact_patch_len).max(1e-3);
                        let pressure_kpa = (normal_f * 1e-3) / area;
                        let (new_porosity, _) = crate::environment::evaluate_soil_compaction(
                            pressure_kpa,
                            ws.soil_porosity,
                            soil,
                        );
                        ws.soil_porosity = new_porosity;
                        let bearing = (soil.cohesion_kpa * 12.0
                            + soil.unconfined_compressive_strength_kpa * 1.5)
                            .max(25.0);
                        ws.sinkage_depth_m =
                            ((pressure_kpa / bearing).powf(1.2) * 0.12).clamp(0.0, 0.35);
                    } else {
                        ws.sinkage_depth_m = 0.0;
                    }
                    continue;
                }
            }

            ws.in_contact = false;
            ws.compression_m = 0.0;
            ws.suspension_force_n = 0.0;
            ws.normal_force_n = 0.0;
            ws.longitudinal_force_n = 0.0;
            ws.lateral_force_n = 0.0;
        }

        // 3. Anti-roll bar transfer across paired Left/Right wheels per axle group
        let mut arb_delta = [0.0f32; MAX_VEHICLE_WHEELS];
        for axle in 0..4u8 {
            let k_arb = self.config.anti_roll_stiffness[axle as usize];
            if k_arb <= 0.0 {
                continue;
            }
            let mut left_idx = None;
            let mut right_idx = None;
            for i in 0..n_wheels {
                if self.wheels[i].axle_group == axle {
                    match self.wheels[i].side {
                        WheelSide::Left if left_idx.is_none() => left_idx = Some(i),
                        WheelSide::Right if right_idx.is_none() => right_idx = Some(i),
                        _ => {}
                    }
                }
            }
            if let (Some(l), Some(r)) = (left_idx, right_idx) {
                let comp_l = if self.wheel_states[l].in_contact {
                    self.wheel_states[l].compression_m
                } else {
                    0.0
                };
                let comp_r = if self.wheel_states[r].in_contact {
                    self.wheel_states[r].compression_m
                } else {
                    0.0
                };
                let roll_force = (comp_l - comp_r) * k_arb;
                if self.wheel_states[l].in_contact {
                    arb_delta[l] += roll_force;
                }
                if self.wheel_states[r].in_contact {
                    arb_delta[r] -= roll_force;
                }
            }
        }
        for i in 0..n_wheels {
            if self.wheel_states[i].in_contact {
                self.wheel_states[i].suspension_force_n =
                    (self.wheel_states[i].suspension_force_n + arb_delta[i]).max(0.0);
                self.wheel_states[i].normal_force_n =
                    (self.wheel_states[i].normal_force_n + arb_delta[i]).max(0.0);
            }
        }

        // 4. Powertrain: gearbox + RPM + differential / tracked skid-steer torque split
        let fwd_speed = vdot(self.linear_velocity, chassis_fwd);
        let max_gear = self.config.powertrain.gear_count.clamp(3, MAX_GEARS) - 1;
        if let Some(g) = input.target_gear {
            self.current_gear = g.min(max_gear);
        } else if input.throttle < -0.05 && fwd_speed < 1.2 {
            self.current_gear = 0; // Reverse
        } else if input.throttle > 0.05 && self.current_gear < 2 {
            self.current_gear = 2; // 1st forward
        } else if self.current_gear >= 2 {
            if self.engine_rpm > self.config.powertrain.redline_rpm * 0.90
                && self.current_gear < max_gear
            {
                self.current_gear += 1;
            } else if self.engine_rpm < self.config.powertrain.peak_rpm * 0.42
                && self.current_gear > 2
            {
                self.current_gear -= 1;
            }
        }

        let gear_ratio = self.config.powertrain.gear_ratios[self.current_gear];
        let total_ratio = gear_ratio * self.config.powertrain.final_drive_ratio;

        let mut driven_weight_sum = 0.0f32;
        let mut avg_driven_omega = 0.0f32;
        for i in 0..n_wheels {
            let dr = self.wheels[i].drive_ratio.max(0.0);
            if dr > 0.0 {
                driven_weight_sum += dr;
                avg_driven_omega += dr * self.wheel_states[i].angular_vel_rad_s;
            }
        }
        if driven_weight_sum > 1e-6 {
            avg_driven_omega /= driven_weight_sum;
        }

        let coupled_rpm = (avg_driven_omega * total_ratio * 60.0 / core::f32::consts::TAU).abs();
        self.engine_rpm = coupled_rpm.clamp(
            self.config.powertrain.idle_rpm,
            self.config.powertrain.redline_rpm,
        );

        let throttle_mag = if self.current_gear == 0 {
            (-input.throttle).clamp(0.0, 1.0)
        } else {
            input.throttle.clamp(-1.0, 1.0)
        };
        let eng_tq = self.config.powertrain.engine_torque(self.engine_rpm);
        let gearbox_torque = if self.current_gear == 0 {
            throttle_mag
                * eng_tq
                * gear_ratio
                * self.config.powertrain.final_drive_ratio
                * self.config.powertrain.drivetrain_efficiency
        } else {
            throttle_mag * eng_tq * total_ratio * self.config.powertrain.drivetrain_efficiency
        };

        // 5. Per-wheel tire slip impulse & chassis force/torque accumulation
        let mut total_force = [0.0f32, -self.config.mass * self.config.gravity_m_s2, 0.0];
        let mut total_torque = [0.0f32; 3];
        let per_wheel_mass = self.config.mass / (contact_count.max(1) as f32);

        // Compute limited-slip differential torque split weights
        let mut lsd_weights = [0.0f32; MAX_VEHICLE_WHEELS];
        let mut lsd_weight_sum = 0.0f32;
        if driven_weight_sum > 1e-6 {
            let lsd = self.config.powertrain.lsd_locking_bias.clamp(0.0, 1.0);
            for i in 0..n_wheels {
                let base = self.wheels[i].drive_ratio.max(0.0) / driven_weight_sum;
                let speed_diff_bias =
                    if self.wheel_states[i].angular_vel_rad_s.abs() < avg_driven_omega.abs() {
                        1.0 + 0.6 * lsd
                    } else {
                        1.0 - 0.4 * lsd
                    };
                lsd_weights[i] = base * speed_diff_bias.max(0.1);
                lsd_weight_sum += lsd_weights[i];
            }
        }

        for i in 0..n_wheels {
            let w = &self.wheels[i];
            let ws = &mut self.wheel_states[i];

            // Drive torque allocation
            let wheel_drive_tq = if self.config.drive_layout == DriveLayout::TrackedSkidSteer {
                let side_cmd = match w.side {
                    WheelSide::Left => (input.throttle
                        + input.steer * self.config.track_turn_authority)
                        .clamp(-1.0, 1.0),
                    WheelSide::Right => (input.throttle
                        - input.steer * self.config.track_turn_authority)
                        .clamp(-1.0, 1.0),
                    WheelSide::Center => input.throttle.clamp(-1.0, 1.0),
                };
                let track_count = (n_wheels as f32 * 0.5).max(1.0);
                side_cmd * eng_tq * gear_ratio.abs() * self.config.powertrain.final_drive_ratio
                    / track_count
            } else if lsd_weight_sum > 1e-6 {
                gearbox_torque * (lsd_weights[i] / lsd_weight_sum)
            } else {
                0.0
            };

            let brake_tq = (input.brake.clamp(0.0, 1.0) * self.config.powertrain.brake_torque_nm
                + if w.local_anchor[2] < 0.0 {
                    input.handbrake.clamp(0.0, 1.0) * self.config.powertrain.handbrake_torque_nm
                } else {
                    0.0
                })
                * w.brake_ratio;

            if !ws.in_contact {
                let damp = ws.angular_vel_rad_s * 0.2;
                let net_tq = wheel_drive_tq
                    - ws.angular_vel_rad_s.signum()
                        * brake_tq.min(ws.angular_vel_rad_s.abs() * self.config.wheel_inertia / dt)
                    - damp;
                ws.angular_vel_rad_s += (net_tq / self.config.wheel_inertia.max(0.1)) * dt;
                ws.spin_angle_rad += ws.angular_vel_rad_s * dt;
                ws.slip_ratio = 0.0;
                ws.slip_angle_rad = 0.0;
                continue;
            }

            // Suspension normal impulse on chassis at world anchor
            let susp_vec = [
                ws.contact_normal[0] * ws.suspension_force_n,
                ws.contact_normal[1] * ws.suspension_force_n,
                ws.contact_normal[2] * ws.suspension_force_n,
            ];
            total_force = vadd(total_force, susp_vec);
            total_torque = vadd(total_torque, vcross(vsub(world_anchors[i], pos), susp_vec));

            // Steered wheel coordinate frame projected onto contact tangent plane
            let (s_sin, s_cos) = ws.steer_angle_rad.sin_cos();
            let raw_fwd = [
                chassis_fwd[0] * s_cos + chassis_right[0] * s_sin,
                chassis_fwd[1] * s_cos + chassis_right[1] * s_sin,
                chassis_fwd[2] * s_cos + chassis_right[2] * s_sin,
            ];
            let raw_right = [
                chassis_right[0] * s_cos - chassis_fwd[0] * s_sin,
                chassis_right[1] * s_cos - chassis_fwd[1] * s_sin,
                chassis_right[2] * s_cos - chassis_fwd[2] * s_sin,
            ];
            let t_fwd = vnorm_or(
                vsub(
                    raw_fwd,
                    vscale(ws.contact_normal, vdot(raw_fwd, ws.contact_normal)),
                ),
                chassis_fwd,
            );
            let t_lat = vnorm_or(
                vsub(
                    raw_right,
                    vscale(ws.contact_normal, vdot(raw_right, ws.contact_normal)),
                ),
                chassis_right,
            );

            let r_cp = vsub(ws.contact_point, pos);
            let v_cp = vadd(self.linear_velocity, vcross(self.angular_velocity, r_cp));
            let v_long = vdot(v_cp, t_fwd);
            let v_lat = vdot(v_cp, t_lat);

            // Soft-soil traction cap + bulldozing rolling resistance
            let (mu_eff, rolling_res_n) = if let Some(ref soil) = self.soil_profile {
                let soil_mu =
                    (soil.friction_angle_rad.tan() + soil.cohesion_kpa * 0.008).clamp(0.35, 1.35);
                let bulldoze = ws.normal_force_n * (0.02 + ws.sinkage_depth_m * 1.4);
                (w.peak_friction.min(soil_mu), bulldoze)
            } else {
                (w.peak_friction, ws.normal_force_n * 0.015)
            };
            let max_grip = mu_eff * ws.normal_force_n;

            // Unconditionally stable backward-Euler update for wheel spin angular velocity
            let r_w = w.radius.max(0.05);
            let i_w = self.config.wheel_inertia.max(0.1);
            let ref_speed = v_long
                .abs()
                .max((ws.angular_vel_rad_s * r_w).abs())
                .max(0.6);
            let k_tire_torque = (max_grip * w.longitudinal_stiffness * r_w) / ref_speed;
            let k_tire_spin = k_tire_torque * r_w / i_w;
            let omega_target = v_long / r_w;
            let omega_free = (ws.angular_vel_rad_s
                + (wheel_drive_tq / i_w + k_tire_spin * omega_target) * dt)
                / (1.0 + k_tire_spin * dt);

            // Apply Coulomb friction brake torque without reversing wheel spin sign at zero speed
            let brake_domega = (brake_tq / i_w) * dt;
            ws.angular_vel_rad_s = if omega_free.abs() <= brake_domega {
                0.0
            } else {
                omega_free - omega_free.signum() * brake_domega
            };
            ws.spin_angle_rad += ws.angular_vel_rad_s * dt;

            let wheel_tangential_speed = ws.angular_vel_rad_s * r_w;
            let slip_ratio = ((wheel_tangential_speed - v_long) / ref_speed).clamp(-2.0, 2.0);
            let slip_angle = v_lat.atan2(v_long.abs().max(0.8));
            ws.slip_ratio = slip_ratio;
            ws.slip_angle_rad = slip_angle;

            // Pacejka-style normalized slip curves clamped to friction ellipse + velocity impulse cap
            let roll_scale = (v_long / 0.15).clamp(-1.0, 1.0);
            let roll_cap = per_wheel_mass * v_long.abs() / dt;
            let roll_force = (roll_scale * rolling_res_n).clamp(-roll_cap, roll_cap);
            let mut f_long = max_grip * (w.longitudinal_stiffness * slip_ratio).tanh() - roll_force;
            let mut f_lat = -max_grip * (w.lateral_stiffness * slip_angle).tanh();
            let lat_impulse_cap = per_wheel_mass * v_lat.abs() / dt;
            f_lat = f_lat.clamp(-lat_impulse_cap, lat_impulse_cap);

            let combined = (f_long * f_long + f_lat * f_lat).sqrt();
            if combined > max_grip && combined > 1e-6 {
                let s = max_grip / combined;
                f_long *= s;
                f_lat *= s;
            }

            ws.longitudinal_force_n = f_long;
            ws.lateral_force_n = f_lat;

            let tire_vec = vadd(vscale(t_fwd, f_long), vscale(t_lat, f_lat));
            total_force = vadd(total_force, tire_vec);
            total_torque = vadd(total_torque, vcross(r_cp, tire_vec));
        }

        // 6. Aerodynamic drag & mild rotational damping
        let speed_sq = vdot(self.linear_velocity, self.linear_velocity);
        if speed_sq > 1e-6 {
            let speed = speed_sq.sqrt();
            let drag_mag = 0.5 * 1.225 * self.config.drag_coeff_area * speed_sq;
            let drag = vscale(self.linear_velocity, -drag_mag / speed);
            total_force = vadd(total_force, drag);
        }

        let inv_mass = self.config.mass.max(1.0).recip();
        self.linear_velocity[0] += total_force[0] * inv_mass * dt;
        self.linear_velocity[1] += total_force[1] * inv_mass * dt;
        self.linear_velocity[2] += total_force[2] * inv_mass * dt;

        // Rotate world torque into local body frame to divide by principal inertia diagonal
        let inv_pose = self.pose.reverse();
        let tau_local = inv_pose.transform_vector(total_torque);
        let alpha_local = [
            tau_local[0] / self.config.inertia_diag[0].max(1.0),
            tau_local[1] / self.config.inertia_diag[1].max(1.0),
            tau_local[2] / self.config.inertia_diag[2].max(1.0),
        ];
        let alpha_world = self.pose.transform_vector(alpha_local);
        let ang_damp = (1.0 - 1.5 * dt).max(0.0);
        self.angular_velocity[0] = (self.angular_velocity[0] + alpha_world[0] * dt) * ang_damp;
        self.angular_velocity[1] = (self.angular_velocity[1] + alpha_world[1] * dt) * ang_damp;
        self.angular_velocity[2] = (self.angular_velocity[2] + alpha_world[2] * dt) * ang_damp;

        // 7. Integrate 6-DOF PGA Motor (position + quaternion exponential step)
        let (mut q, mut p) = self.pose.to_quat_translation();
        p[0] += self.linear_velocity[0] * dt;
        p[1] += self.linear_velocity[1] * dt;
        p[2] += self.linear_velocity[2] * dt;

        let dq = q_mul_wxyz(
            [
                0.0,
                0.5 * self.angular_velocity[0] * dt,
                0.5 * self.angular_velocity[1] * dt,
                0.5 * self.angular_velocity[2] * dt,
            ],
            q,
        );
        q = [q[0] + dq[0], q[1] + dq[1], q[2] + dq[2], q[3] + dq[3]];
        let qn = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
        if qn > 1e-12 {
            q = [q[0] / qn, q[1] / qn, q[2] / qn, q[3] / qn];
        } else {
            q = [1.0, 0.0, 0.0, 0.0];
        }
        self.pose = etalon_render::spatial_math::pga::Motor::from_quat_translation(q, p)
            .unwrap_or(self.pose);

        self.odometer_m += f64::from((vdot(self.linear_velocity, chassis_fwd) * dt).abs());
    }
}

#[inline]
fn vdot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn vadd(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn vsub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn vscale(v: [f32; 3], s: f32) -> [f32; 3] {
    [v[0] * s, v[1] * s, v[2] * s]
}

#[inline]
fn vcross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn vnorm_or(v: [f32; 3], fallback: [f32; 3]) -> [f32; 3] {
    let len_sq = vdot(v, v);
    if len_sq > 1e-10 {
        vscale(v, len_sq.sqrt().recip())
    } else {
        fallback
    }
}

#[inline]
fn q_mul_wxyz(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    [
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    ]
}
