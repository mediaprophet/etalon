//! 6-DOF PGA [`Motor`] Joint Constraints (`joints.rs`).
//!
//! Implements zero-heap Extended Position-Based Dynamics (XPBD) joint constraints operating
//! directly on 3D PGA [`Motor`] poses and world-space inverse inertia $\mathbf{I}_w^{-1}$:
//! - [`BallMotorJoint`]: 3-DOF spherical socket constraint locking local anchor points.
//! - [`RevoluteMotorJoint`]: 1-DOF hinge constraint with axis alignment and `[min_angle, max_angle]` limits.
//! - [`FixedMotorJoint`]: 0-DOF rigid weld constraint locking relative PGA [`Motor`] frame.
//! - [`SpringSuspensionJoint`]: Compliant 1-DOF linear spring-damper strut with off-center torque.

use etalon_render::spatial_math::pga::Motor;

use crate::physics3d::xpbd_solver::{mat3_vec, RigidBody3D};

/// Spherical ball-and-socket joint locking two local anchor points in world space.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BallMotorJoint {
    pub body_a: u32,
    pub body_b: u32,
    pub local_anchor_a: [f32; 3],
    pub local_anchor_b: [f32; 3],
    /// XPBD compliance $\alpha \ge 0$ ($0.0$ = infinitely stiff).
    pub compliance: f32,
}

/// 1-DOF revolute hinge joint with angular limits and optional motor drive.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RevoluteMotorJoint {
    pub body_a: u32,
    pub body_b: u32,
    pub local_anchor_a: [f32; 3],
    pub local_anchor_b: [f32; 3],
    /// Local hinge axis on both bodies (unit vector).
    pub local_axis: [f32; 3],
    /// Minimum hinge angle in radians.
    pub min_angle_rad: f32,
    /// Maximum hinge angle in radians.
    pub max_angle_rad: f32,
    /// Target angular velocity in rad/s.
    pub motor_target_vel: f32,
    /// Maximum motor torque in N·m.
    pub max_motor_torque: f32,
    pub compliance: f32,
}

/// Rigid weld joint preserving a fixed relative PGA [`Motor`] offset from `body_a` to `body_b`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FixedMotorJoint {
    pub body_a: u32,
    pub body_b: u32,
    /// Desired local pose of `body_b` in `body_a`'s frame: $M_B = M_A \otimes M_{\text{rel}}$.
    pub relative_motor: Motor,
    pub compliance: f32,
}

/// Compliant linear suspension strut connecting `body_a` (chassis) and `body_b` (wheel/bogie).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpringSuspensionJoint {
    pub body_a: u32,
    pub body_b: u32,
    pub local_anchor_a: [f32; 3],
    pub local_anchor_b: [f32; 3],
    pub rest_length: f32,
    pub stiffness: f32,
    pub damping: f32,
}

/// Unified 6-DOF PGA [`Motor`] joint enum.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MotorJoint3D {
    Ball(BallMotorJoint),
    Revolute(RevoluteMotorJoint),
    Fixed(FixedMotorJoint),
    SpringSuspension(SpringSuspensionJoint),
}

/// Solves a single [`MotorJoint3D`] constraint over `bodies` for substep `dt`.
pub fn solve_motor_joint_xpbd(joint: &MotorJoint3D, bodies: &mut [RigidBody3D], dt: f32) {
    match *joint {
        MotorJoint3D::Ball(ref j) => {
            solve_anchor_distance(
                bodies,
                j.body_a as usize,
                j.body_b as usize,
                j.local_anchor_a,
                j.local_anchor_b,
                0.0,
                j.compliance,
                dt,
            );
        }
        MotorJoint3D::Revolute(ref j) => {
            solve_anchor_distance(
                bodies,
                j.body_a as usize,
                j.body_b as usize,
                j.local_anchor_a,
                j.local_anchor_b,
                0.0,
                j.compliance,
                dt,
            );
            let a = j.body_a as usize;
            let b = j.body_b as usize;
            if a < bodies.len() && b < bodies.len() && a != b {
                let dt_safe = dt.max(1e-5);
                let alpha_tilde = j.compliance.max(0.0) / (dt_safe * dt_safe);

                // 1. Align hinge axes (remove 2 perpendicular rotational DOFs via world I^-1).
                let axis_a = normalize3_or(
                    bodies[a].pose.transform_vector(j.local_axis),
                    [0.0, 1.0, 0.0],
                );
                let axis_b = normalize3_or(
                    bodies[b].pose.transform_vector(j.local_axis),
                    [0.0, 1.0, 0.0],
                );
                let align_err = cross3(axis_b, axis_a);
                let err_len = len3(align_err);
                if err_len > 1e-6 {
                    let u = [
                        align_err[0] / err_len,
                        align_err[1] / err_len,
                        align_err[2] / err_len,
                    ];
                    let inv_ia = bodies[a].effective_inv_inertia_world();
                    let inv_ib = bodies[b].effective_inv_inertia_world();
                    let w_ang = dot3(u, mat3_vec(inv_ia, u)) + dot3(u, mat3_vec(inv_ib, u));
                    if w_ang > 1e-8 {
                        let d_lam = err_len / (w_ang + alpha_tilde);
                        let tau_pos = [u[0] * d_lam, u[1] * d_lam, u[2] * d_lam];
                        bodies[a].apply_angular_positional_impulse([
                            -tau_pos[0],
                            -tau_pos[1],
                            -tau_pos[2],
                        ]);
                        bodies[b].apply_angular_positional_impulse(tau_pos);

                        let rel_w = sub3(bodies[b].angular_velocity, bodies[a].angular_velocity);
                        let w_perp = dot3(rel_w, u);
                        let j_perp = -w_perp / (w_ang + alpha_tilde);
                        let tau_vel = [u[0] * j_perp, u[1] * j_perp, u[2] * j_perp];
                        bodies[a].apply_angular_impulse_world([
                            -tau_vel[0],
                            -tau_vel[1],
                            -tau_vel[2],
                        ]);
                        bodies[b].apply_angular_impulse_world(tau_vel);
                    }
                }

                // 2. Enforce angular limits [min_angle_rad, max_angle_rad].
                let axis_a = normalize3_or(
                    bodies[a].pose.transform_vector(j.local_axis),
                    [0.0, 1.0, 0.0],
                );
                let rel_angle = angle_around_axis(&bodies[a].pose, &bodies[b].pose, axis_a);
                let inv_ia = bodies[a].effective_inv_inertia_world();
                let inv_ib = bodies[b].effective_inv_inertia_world();
                let w_axis =
                    dot3(axis_a, mat3_vec(inv_ia, axis_a)) + dot3(axis_a, mat3_vec(inv_ib, axis_a));

                if w_axis > 1e-8 && (rel_angle < j.min_angle_rad || rel_angle > j.max_angle_rad) {
                    let clamped = rel_angle.clamp(j.min_angle_rad, j.max_angle_rad);
                    let err = rel_angle - clamped;
                    let d_lam = -err / (w_axis + alpha_tilde);
                    let tau_lim = [axis_a[0] * d_lam, axis_a[1] * d_lam, axis_a[2] * d_lam];
                    bodies[a].apply_angular_positional_impulse([
                        -tau_lim[0],
                        -tau_lim[1],
                        -tau_lim[2],
                    ]);
                    bodies[b].apply_angular_positional_impulse(tau_lim);

                    let rel_w = dot3(
                        sub3(bodies[b].angular_velocity, bodies[a].angular_velocity),
                        axis_a,
                    );
                    if (err > 0.0 && rel_w > 0.0) || (err < 0.0 && rel_w < 0.0) {
                        let j_lim = -rel_w / w_axis;
                        let tau_v = [axis_a[0] * j_lim, axis_a[1] * j_lim, axis_a[2] * j_lim];
                        bodies[a].apply_angular_impulse_world([-tau_v[0], -tau_v[1], -tau_v[2]]);
                        bodies[b].apply_angular_impulse_world(tau_v);
                    }
                }

                // 3. Apply motor torque impulse using world-space rotational inverse mass.
                if j.max_motor_torque > 0.0 && w_axis > 1e-8 {
                    let cur_w = dot3(
                        sub3(bodies[b].angular_velocity, bodies[a].angular_velocity),
                        axis_a,
                    );
                    let max_imp = j.max_motor_torque * dt_safe;
                    let j_motor = ((j.motor_target_vel - cur_w) / w_axis).clamp(-max_imp, max_imp);
                    let tau_m = [
                        axis_a[0] * j_motor,
                        axis_a[1] * j_motor,
                        axis_a[2] * j_motor,
                    ];
                    bodies[a].apply_angular_impulse_world([-tau_m[0], -tau_m[1], -tau_m[2]]);
                    bodies[b].apply_angular_impulse_world(tau_m);
                }
            }
        }
        MotorJoint3D::Fixed(ref j) => {
            let a = j.body_a as usize;
            let b = j.body_b as usize;
            if a >= bodies.len() || b >= bodies.len() || a == b {
                return;
            }
            let w_a = bodies[a].effective_inv_mass();
            let w_b = bodies[b].effective_inv_mass();
            let w_sum = w_a + w_b;
            if w_sum <= 0.0 {
                return;
            }
            let stiffness =
                (1.0 / (1.0 + j.compliance.max(0.0) / (dt * dt).max(1e-6))).clamp(0.0, 1.0);
            let target_b = bodies[a].pose.motor_mul(&j.relative_motor).normalize();
            let target_a = bodies[b]
                .pose
                .motor_mul(&j.relative_motor.reverse())
                .normalize();

            let frac_b = w_b / w_sum;
            let frac_a = w_a / w_sum;
            if w_b > 0.0 {
                bodies[b].pose = bodies[b].pose.sclerp(&target_b, stiffness * frac_b);
            }
            if w_a > 0.0 {
                bodies[a].pose = bodies[a].pose.sclerp(&target_a, stiffness * frac_a);
            }

            let offset = sub3(bodies[b].pose.translation(), bodies[a].pose.translation());
            let w_avg = [
                bodies[a].angular_velocity[0] * frac_b + bodies[b].angular_velocity[0] * frac_a,
                bodies[a].angular_velocity[1] * frac_b + bodies[b].angular_velocity[1] * frac_a,
                bodies[a].angular_velocity[2] * frac_b + bodies[b].angular_velocity[2] * frac_a,
            ];
            let v_avg = [
                bodies[a].linear_velocity[0] * frac_b + bodies[b].linear_velocity[0] * frac_a,
                bodies[a].linear_velocity[1] * frac_b + bodies[b].linear_velocity[1] * frac_a,
                bodies[a].linear_velocity[2] * frac_b + bodies[b].linear_velocity[2] * frac_a,
            ];
            let w_cross_off = cross3(w_avg, offset);
            if w_b > 0.0 {
                bodies[b].linear_velocity = [
                    v_avg[0] + w_cross_off[0] * frac_b,
                    v_avg[1] + w_cross_off[1] * frac_b,
                    v_avg[2] + w_cross_off[2] * frac_b,
                ];
                bodies[b].angular_velocity = w_avg;
            }
            if w_a > 0.0 {
                bodies[a].linear_velocity = [
                    v_avg[0] - w_cross_off[0] * frac_a,
                    v_avg[1] - w_cross_off[1] * frac_a,
                    v_avg[2] - w_cross_off[2] * frac_a,
                ];
                bodies[a].angular_velocity = w_avg;
            }
        }
        MotorJoint3D::SpringSuspension(ref j) => {
            let a = j.body_a as usize;
            let b = j.body_b as usize;
            if a >= bodies.len() || b >= bodies.len() || a == b {
                return;
            }
            let pa = bodies[a].pose.transform_point(j.local_anchor_a);
            let pb = bodies[b].pose.transform_point(j.local_anchor_b);
            let diff = sub3(pb, pa);
            let dist = len3(diff);
            if dist < 1e-6 {
                return;
            }
            let dir = [diff[0] / dist, diff[1] / dist, diff[2] / dist];
            let stretch = dist - j.rest_length;

            let ra = sub3(pa, bodies[a].pose.translation());
            let rb = sub3(pb, bodies[b].pose.translation());
            let va = add3(
                bodies[a].linear_velocity,
                cross3(bodies[a].angular_velocity, ra),
            );
            let vb = add3(
                bodies[b].linear_velocity,
                cross3(bodies[b].angular_velocity, rb),
            );
            let rv = sub3(vb, va);
            let v_rel = dot3(rv, dir);

            let force_mag = -j.stiffness * stretch - j.damping * v_rel;
            let impulse = [
                dir[0] * force_mag * dt,
                dir[1] * force_mag * dt,
                dir[2] * force_mag * dt,
            ];
            bodies[a].apply_impulse_at_point([-impulse[0], -impulse[1], -impulse[2]], pa);
            bodies[b].apply_impulse_at_point(impulse, pb);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn solve_anchor_distance(
    bodies: &mut [RigidBody3D],
    a: usize,
    b: usize,
    local_a: [f32; 3],
    local_b: [f32; 3],
    target_dist: f32,
    compliance: f32,
    dt: f32,
) {
    if a >= bodies.len() || b >= bodies.len() || a == b {
        return;
    }

    let pa = bodies[a].pose.transform_point(local_a);
    let pb = bodies[b].pose.transform_point(local_b);
    let diff = sub3(pb, pa);
    let dist = len3(diff);
    let c = dist - target_dist;
    let dir = if dist > 1e-6 {
        [diff[0] / dist, diff[1] / dist, diff[2] / dist]
    } else {
        [0.0, 1.0, 0.0]
    };

    let ra = sub3(pa, bodies[a].pose.translation());
    let rb = sub3(pb, bodies[b].pose.translation());
    let w_a = bodies[a].generalized_inv_mass(ra, dir);
    let w_b = bodies[b].generalized_inv_mass(rb, dir);
    let w_eff = w_a + w_b;
    if w_eff <= 0.0 {
        return;
    }

    let alpha_tilde = compliance.max(0.0) / (dt * dt).max(1e-8);
    if c.abs() >= 1e-6 {
        let delta_lambda = -c / (w_eff + alpha_tilde);
        let dp_b = [
            dir[0] * delta_lambda,
            dir[1] * delta_lambda,
            dir[2] * delta_lambda,
        ];
        if w_a > 0.0 {
            bodies[a].apply_positional_impulse([-dp_b[0], -dp_b[1], -dp_b[2]], ra);
        }
        if w_b > 0.0 {
            bodies[b].apply_positional_impulse(dp_b, rb);
        }
    }

    // 6-DOF velocity projection along constraint space so anchored joints preserve swing energy
    // without drifting radially under gravity.
    let pa_post = bodies[a].pose.transform_point(local_a);
    let pb_post = bodies[b].pose.transform_point(local_b);
    let ra_post = sub3(pa_post, bodies[a].pose.translation());
    let rb_post = sub3(pb_post, bodies[b].pose.translation());
    let va = add3(
        bodies[a].linear_velocity,
        cross3(bodies[a].angular_velocity, ra_post),
    );
    let vb = add3(
        bodies[b].linear_velocity,
        cross3(bodies[b].angular_velocity, rb_post),
    );
    let rv = sub3(vb, va);

    if target_dist.abs() < 1e-6 {
        let rv_len = len3(rv);
        if rv_len > 1e-6 {
            let u = [rv[0] / rv_len, rv[1] / rv_len, rv[2] / rv_len];
            let w_u = bodies[a].generalized_inv_mass(ra_post, u)
                + bodies[b].generalized_inv_mass(rb_post, u);
            if w_u > 1e-8 {
                let d_j = -rv_len / (w_u + alpha_tilde);
                let imp = [u[0] * d_j, u[1] * d_j, u[2] * d_j];
                bodies[a].apply_impulse_at_point([-imp[0], -imp[1], -imp[2]], pa_post);
                bodies[b].apply_impulse_at_point(imp, pb_post);
            }
        }
    } else if dist > 1e-6 {
        let v_n = dot3(rv, dir);
        let w_n = bodies[a].generalized_inv_mass(ra_post, dir)
            + bodies[b].generalized_inv_mass(rb_post, dir);
        if w_n > 1e-8 {
            let d_j = -v_n / (w_n + alpha_tilde);
            let imp = [dir[0] * d_j, dir[1] * d_j, dir[2] * d_j];
            bodies[a].apply_impulse_at_point([-imp[0], -imp[1], -imp[2]], pa_post);
            bodies[b].apply_impulse_at_point(imp, pb_post);
        }
    }
}

#[inline]
fn angle_around_axis(pose_a: &Motor, pose_b: &Motor, axis_world: [f32; 3]) -> f32 {
    let ref_perp = if axis_world[0].abs() < 0.8 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let va = pose_a.transform_vector(ref_perp);
    let vb = pose_b.transform_vector(ref_perp);
    let cross = cross3(va, vb);
    let sin_a = dot3(cross, axis_world);
    let cos_a = dot3(va, vb);
    sin_a.atan2(cos_a)
}

#[inline]
fn add3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::physics3d::shapes::ColliderShape3D;
    use etalon_render::spatial_math::pga::motor_translate;

    #[test]
    fn ball_motor_joint_pulls_separated_anchors_together() {
        let b0 =
            RigidBody3D::new_static(Motor::identity(), ColliderShape3D::Sphere { radius: 0.2 });
        let b1 = RigidBody3D::new_dynamic(
            motor_translate([0.0, -2.0, 0.0]),
            1.0,
            ColliderShape3D::Sphere { radius: 0.2 },
        );
        let mut bodies = [b0, b1];
        let joint = MotorJoint3D::Ball(BallMotorJoint {
            body_a: 0,
            body_b: 1,
            local_anchor_a: [0.0, 0.0, 0.0],
            local_anchor_b: [0.0, 1.0, 0.0],
            compliance: 0.0,
        });

        solve_motor_joint_xpbd(&joint, &mut bodies, 1.0 / 64.0);
        let pos1 = bodies[1].pose.translation();
        assert!(
            (pos1[1] + 1.0).abs() < 1e-4,
            "expected y = -1.0, got {}",
            pos1[1]
        );
    }

    #[test]
    fn off_center_ball_joint_and_spring_suspension_induce_angular_torque() {
        let anchor =
            RigidBody3D::new_static(Motor::identity(), ColliderShape3D::Sphere { radius: 0.2 });
        let beam = RigidBody3D::new_dynamic(
            motor_translate([0.0, -1.0, 0.0]),
            2.0,
            ColliderShape3D::Cuboid {
                half_extents: [1.0, 0.2, 0.2],
            },
        );
        let mut bodies = [anchor, beam];
        let joint = MotorJoint3D::Ball(BallMotorJoint {
            body_a: 0,
            body_b: 1,
            local_anchor_a: [0.0, 0.0, 0.0],
            local_anchor_b: [1.0, 0.0, 0.0],
            compliance: 0.0,
        });

        solve_motor_joint_xpbd(&joint, &mut bodies, 1.0 / 64.0);
        let rotated_x = bodies[1].pose.transform_vector([1.0, 0.0, 0.0]);
        assert!(
            rotated_x[1] > 0.1,
            "off-center ball joint pull must rotate lever arm upward, got {rotated_x:?}"
        );

        let chassis = RigidBody3D::new_dynamic(
            motor_translate([0.0, 2.0, 0.0]),
            10.0,
            ColliderShape3D::Cuboid {
                half_extents: [1.0, 0.3, 1.5],
            },
        );
        let wheel = RigidBody3D::new_static(
            motor_translate([0.8, 0.0, 0.0]),
            ColliderShape3D::Sphere { radius: 0.3 },
        );
        let mut susp_bodies = [chassis, wheel];
        let susp = MotorJoint3D::SpringSuspension(SpringSuspensionJoint {
            body_a: 0,
            body_b: 1,
            local_anchor_a: [0.8, -0.3, 0.0],
            local_anchor_b: [0.0, 0.0, 0.0],
            rest_length: 2.2,
            stiffness: 1200.0,
            damping: 10.0,
        });

        solve_motor_joint_xpbd(&susp, &mut susp_bodies, 1.0 / 64.0);
        assert!(
            susp_bodies[0].angular_velocity[2].abs() > 0.05,
            "off-center spring suspension must generate roll angular velocity, got {:?}",
            susp_bodies[0].angular_velocity
        );
    }
}
