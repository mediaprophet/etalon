//! Articulated Ragdoll Controller (`ragdoll.rs`).
//!
//! Bridges skeletal animation poses (PGA [`Motor`]s) and dynamic XPBD [`RigidBody3D`] bodies,
//! allowing seamless blending or instant switching between:
//! - [`RagdollMode::AnimatedKinematic`]: bones strictly follow animated target [`Motor`]s,
//! - [`RagdollMode::BlendedPowered`]: dynamic bodies are driven toward animated target [`Motor`]s
//!   via PGA `sclerp` proportional-derivative compliance (`physics_blend_weight`),
//! - [`RagdollMode::DynamicRagdoll`]: full passive XPBD ragdoll under gravity, contacts, and joints.

use etalon_render::spatial_math::pga::Motor;

use crate::physics3d::xpbd_solver::{
    mat3_vec, motor_from_quat_translation, RigidBody3D, RigidBodyType3D,
};

/// Anatomical `SKL2`-compatible swing-twist cone limits in radians (`16` bytes, `Pod`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SwingTwistConeLimits {
    pub swing_y_rad: f32,
    pub swing_z_rad: f32,
    pub twist_min_rad: f32,
    pub twist_max_rad: f32,
}

impl Default for SwingTwistConeLimits {
    #[inline]
    fn default() -> Self {
        Self::symmetric(core::f32::consts::FRAC_PI_3, core::f32::consts::FRAC_PI_4)
    }
}

impl SwingTwistConeLimits {
    /// Constructs asymmetric elliptical swing and twist limits in radians.
    #[inline]
    pub const fn new(
        swing_y_rad: f32,
        swing_z_rad: f32,
        twist_min_rad: f32,
        twist_max_rad: f32,
    ) -> Self {
        Self {
            swing_y_rad,
            swing_z_rad,
            twist_min_rad,
            twist_max_rad,
        }
    }

    /// Constructs isotropic cone limits around `twist_axis`.
    #[inline]
    pub const fn symmetric(swing_rad: f32, twist_half_rad: f32) -> Self {
        Self {
            swing_y_rad: swing_rad,
            swing_z_rad: swing_rad,
            twist_min_rad: -twist_half_rad,
            twist_max_rad: twist_half_rad,
        }
    }

    /// Rigid zero-motion limits.
    #[inline]
    pub const fn rigid() -> Self {
        Self::new(0.0, 0.0, 0.0, 0.0)
    }

    /// Projects relative quaternion `q_rel_wxyz` onto this swing-twist cone around `twist_axis`,
    /// returning `(clamped_quat_wxyz, was_clamped)`.
    pub fn clamp_relative_quat(
        &self,
        q_rel_wxyz: [f32; 4],
        twist_axis: [f32; 3],
    ) -> ([f32; 4], bool) {
        let qlen = (q_rel_wxyz[0] * q_rel_wxyz[0]
            + q_rel_wxyz[1] * q_rel_wxyz[1]
            + q_rel_wxyz[2] * q_rel_wxyz[2]
            + q_rel_wxyz[3] * q_rel_wxyz[3])
            .sqrt();
        if qlen <= 1e-8 || !qlen.is_finite() {
            return ([1.0, 0.0, 0.0, 0.0], false);
        }
        let sgn = if q_rel_wxyz[0] < 0.0 {
            -1.0 / qlen
        } else {
            1.0 / qlen
        };
        let q = [
            q_rel_wxyz[0] * sgn,
            q_rel_wxyz[1] * sgn,
            q_rel_wxyz[2] * sgn,
            q_rel_wxyz[3] * sgn,
        ];
        let alen = (twist_axis[0] * twist_axis[0]
            + twist_axis[1] * twist_axis[1]
            + twist_axis[2] * twist_axis[2])
            .sqrt();
        let ax = if alen > 1e-6 {
            [
                twist_axis[0] / alen,
                twist_axis[1] / alen,
                twist_axis[2] / alen,
            ]
        } else {
            [1.0, 0.0, 0.0]
        };
        // Orthogonal basis (ax, u_y, u_z) for elliptical swing cone.
        let hint = if ax[0].abs() < 0.9 {
            [1.0, 0.0, 0.0]
        } else {
            [0.0, 1.0, 0.0]
        };
        let uy_raw = [
            ax[1] * hint[2] - ax[2] * hint[1],
            ax[2] * hint[0] - ax[0] * hint[2],
            ax[0] * hint[1] - ax[1] * hint[0],
        ];
        let uylen = (uy_raw[0] * uy_raw[0] + uy_raw[1] * uy_raw[1] + uy_raw[2] * uy_raw[2])
            .sqrt()
            .max(1e-8);
        let uy = [uy_raw[0] / uylen, uy_raw[1] / uylen, uy_raw[2] / uylen];
        let uz = [
            ax[1] * uy[2] - ax[2] * uy[1],
            ax[2] * uy[0] - ax[0] * uy[2],
            ax[0] * uy[1] - ax[1] * uy[0],
        ];

        // Swing-twist decomposition: q = q_swing * q_twist where vec(q_twist) is parallel to ax.
        let proj = q[1] * ax[0] + q[2] * ax[1] + q[3] * ax[2];
        let tw_norm = (q[0] * q[0] + proj * proj).sqrt();
        let q_twist = if tw_norm > 1e-8 {
            [
                q[0] / tw_norm,
                ax[0] * proj / tw_norm,
                ax[1] * proj / tw_norm,
                ax[2] * proj / tw_norm,
            ]
        } else {
            [1.0, 0.0, 0.0, 0.0]
        };
        // q_swing = q * conj(q_twist)
        let qt_c = [q_twist[0], -q_twist[1], -q_twist[2], -q_twist[3]];
        let q_swing = [
            q[0] * qt_c[0] - q[1] * qt_c[1] - q[2] * qt_c[2] - q[3] * qt_c[3],
            q[0] * qt_c[1] + q[1] * qt_c[0] + q[2] * qt_c[3] - q[3] * qt_c[2],
            q[0] * qt_c[2] - q[1] * qt_c[3] + q[2] * qt_c[0] + q[3] * qt_c[1],
            q[0] * qt_c[3] + q[1] * qt_c[2] - q[2] * qt_c[1] + q[3] * qt_c[0],
        ];

        let mut clamped = false;
        let twist_angle = 2.0 * proj.atan2(q[0].max(1e-8));
        let lo_tw = self.twist_min_rad.min(self.twist_max_rad);
        let hi_tw = self.twist_min_rad.max(self.twist_max_rad);
        let clamped_tw = twist_angle.clamp(lo_tw, hi_tw);
        if (clamped_tw - twist_angle).abs() > 1e-4 {
            clamped = true;
        }
        let (stw, ctw) = (0.5 * clamped_tw).sin_cos();
        let q_twist_out = [ctw, ax[0] * stw, ax[1] * stw, ax[2] * stw];

        let sv_len =
            (q_swing[1] * q_swing[1] + q_swing[2] * q_swing[2] + q_swing[3] * q_swing[3]).sqrt();
        let swing_angle = 2.0 * sv_len.atan2(q_swing[0].abs().max(1e-8));
        let q_swing_out = if sv_len <= 1e-6 || swing_angle <= 1e-6 {
            [1.0, 0.0, 0.0, 0.0]
        } else {
            let dir_y = (q_swing[1] * uy[0] + q_swing[2] * uy[1] + q_swing[3] * uy[2]) / sv_len;
            let dir_z = (q_swing[1] * uz[0] + q_swing[2] * uz[1] + q_swing[3] * uz[2]) / sv_len;
            let max_y = self.swing_y_rad.clamp(0.0, core::f32::consts::PI - 1e-3);
            let max_z = self.swing_z_rad.clamp(0.0, core::f32::consts::PI - 1e-3);
            if max_y <= 1e-6 && max_z <= 1e-6 {
                clamped = true;
                [1.0, 0.0, 0.0, 0.0]
            } else {
                let ry = (swing_angle * dir_y) / max_y.max(1e-5);
                let rz = (swing_angle * dir_z) / max_z.max(1e-5);
                let ell = (ry * ry + rz * rz).sqrt();
                if ell > 1.0 + 1e-4 {
                    clamped = true;
                    let target_ang = swing_angle / ell;
                    let (ssw, csw) = (0.5 * target_ang).sin_cos();
                    let saxis = [
                        uy[0] * dir_y + uz[0] * dir_z,
                        uy[1] * dir_y + uz[1] * dir_z,
                        uy[2] * dir_y + uz[2] * dir_z,
                    ];
                    let sl = (saxis[0] * saxis[0] + saxis[1] * saxis[1] + saxis[2] * saxis[2])
                        .sqrt()
                        .max(1e-8);
                    [
                        csw,
                        saxis[0] / sl * ssw,
                        saxis[1] / sl * ssw,
                        saxis[2] / sl * ssw,
                    ]
                } else {
                    let s_sgn = if q_swing[0] < 0.0 { -1.0 } else { 1.0 };
                    [
                        q_swing[0] * s_sgn,
                        q_swing[1] * s_sgn,
                        q_swing[2] * s_sgn,
                        q_swing[3] * s_sgn,
                    ]
                }
            }
        };

        let out = [
            q_swing_out[0] * q_twist_out[0]
                - q_swing_out[1] * q_twist_out[1]
                - q_swing_out[2] * q_twist_out[2]
                - q_swing_out[3] * q_twist_out[3],
            q_swing_out[0] * q_twist_out[1]
                + q_swing_out[1] * q_twist_out[0]
                + q_swing_out[2] * q_twist_out[3]
                - q_swing_out[3] * q_twist_out[2],
            q_swing_out[0] * q_twist_out[2] - q_swing_out[1] * q_twist_out[3]
                + q_swing_out[2] * q_twist_out[0]
                + q_swing_out[3] * q_twist_out[1],
            q_swing_out[0] * q_twist_out[3] + q_swing_out[1] * q_twist_out[2]
                - q_swing_out[2] * q_twist_out[1]
                + q_swing_out[3] * q_twist_out[0],
        ];
        let olen = (out[0] * out[0] + out[1] * out[1] + out[2] * out[2] + out[3] * out[3])
            .sqrt()
            .max(1e-8);
        (
            [out[0] / olen, out[1] / olen, out[2] / olen, out[3] / olen],
            clamped,
        )
    }
}

/// Powered `SKL2` ragdoll joint PD controller with root-boosted constraint priority and
/// mass-normalized position + velocity springs (`HotZeroHeap`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RagdollJointMotorPd {
    pub parent_body: u32,
    pub child_body: u32,
    /// Twist axis expressed in parent body local space (defaults to `+X`).
    pub twist_axis: [f32; 3],
    pub limits: SwingTwistConeLimits,
    /// Mass-normalized position proportional gain $\omega_0^2$ ($\text{s}^{-2}$).
    pub kp: f32,
    /// Mass-normalized derivative velocity damping gain $2\zeta\omega_0$ ($\text{s}^{-1}$).
    pub kd: f32,
    /// Skeletal hierarchy depth (`0` = root/pelvis, larger values toward distal limbs).
    pub hierarchy_depth: u16,
    /// Root-boosted priority factor: effective multiplier is `1.0 + root_priority_boost / (1.0 + depth)`.
    pub root_priority_boost: f32,
    /// Maximum impulse clamp (N·m·s). `<= 0.0` disables clamping.
    pub max_impulse: f32,
}

impl Default for RagdollJointMotorPd {
    #[inline]
    fn default() -> Self {
        Self {
            parent_body: 0,
            child_body: 1,
            twist_axis: [1.0, 0.0, 0.0],
            limits: SwingTwistConeLimits::default(),
            kp: 180.0,
            kd: 24.0,
            hierarchy_depth: 0,
            root_priority_boost: 1.5,
            max_impulse: 500.0,
        }
    }
}

impl RagdollJointMotorPd {
    /// Root-boosted priority scale decreasing smoothly from skeletal root toward distal extremities.
    #[inline]
    pub fn effective_priority_scale(&self) -> f32 {
        1.0 + self.root_priority_boost.max(0.0) / (1.0 + (self.hierarchy_depth as f32))
    }
}

/// Evaluates a single `SKL2` mass-normalized PD ragdoll motor and projects its relative orientation
/// cleanly inside [`SwingTwistConeLimits`].
pub fn solve_ragdoll_joint_pd(
    joint: &RagdollJointMotorPd,
    target_rel_quat_wxyz: [f32; 4],
    bodies: &mut [RigidBody3D],
    dt: f32,
) -> bool {
    let a = joint.parent_body as usize;
    let b = joint.child_body as usize;
    if a >= bodies.len() || b >= bodies.len() || a == b || !dt.is_finite() || dt <= 0.0 {
        return false;
    }

    let inv_ia = bodies[a].effective_inv_inertia_world();
    let inv_ib = bodies[b].effective_inv_inertia_world();

    let qa = bodies[a].orientation_quat();
    let qb = bodies[b].orientation_quat();
    // Target child world orientation = q_parent * clamp(target_rel)
    let (target_rel_clamped, target_clamped) = joint
        .limits
        .clamp_relative_quat(target_rel_quat_wxyz, joint.twist_axis);
    let q_target_world = quat_norm_wxyz(quat_mul_wxyz(qa, target_rel_clamped));

    // Shortest-arc world rotation error from qb -> q_target_world: q_err = q_target * conj(qb).
    let mut q_err = quat_mul_wxyz(q_target_world, quat_conj_wxyz(qb));
    if q_err[0] < 0.0 {
        q_err = [-q_err[0], -q_err[1], -q_err[2], -q_err[3]];
    }
    let vec_err = [q_err[1], q_err[2], q_err[3]];
    let sin_half =
        (vec_err[0] * vec_err[0] + vec_err[1] * vec_err[1] + vec_err[2] * vec_err[2]).sqrt();
    let priority = joint.effective_priority_scale();

    if sin_half > 1e-6 {
        let angle = 2.0 * sin_half.atan2(q_err[0]);
        let u = [
            vec_err[0] / sin_half,
            vec_err[1] / sin_half,
            vec_err[2] / sin_half,
        ];
        let w_rot = dot3_r(u, mat3_vec(inv_ia, u)) + dot3_r(u, mat3_vec(inv_ib, u));
        if w_rot > 1e-8 {
            let rel_w = [
                bodies[b].angular_velocity[0] - bodies[a].angular_velocity[0],
                bodies[b].angular_velocity[1] - bodies[a].angular_velocity[1],
                bodies[b].angular_velocity[2] - bodies[a].angular_velocity[2],
            ];
            let wn = dot3_r(rel_w, u);
            let m_rot = 1.0 / w_rot;
            let raw_imp =
                m_rot * (joint.kp * priority * angle - joint.kd * priority.sqrt() * wn) * dt;
            let imp = if joint.max_impulse > 0.0 {
                raw_imp.clamp(-joint.max_impulse, joint.max_impulse)
            } else {
                raw_imp
            };
            let tau = [u[0] * imp, u[1] * imp, u[2] * imp];
            bodies[a].apply_angular_impulse_world([-tau[0], -tau[1], -tau[2]]);
            bodies[b].apply_angular_impulse_world(tau);
        }
    } else {
        // Near target orientation: damp residual relative angular velocity across all 3 axes.
        let rel_w = [
            bodies[b].angular_velocity[0] - bodies[a].angular_velocity[0],
            bodies[b].angular_velocity[1] - bodies[a].angular_velocity[1],
            bodies[b].angular_velocity[2] - bodies[a].angular_velocity[2],
        ];
        let w_len = dot3_r(rel_w, rel_w).sqrt();
        if w_len > 1e-6 {
            let u = [rel_w[0] / w_len, rel_w[1] / w_len, rel_w[2] / w_len];
            let w_rot = dot3_r(u, mat3_vec(inv_ia, u)) + dot3_r(u, mat3_vec(inv_ib, u));
            if w_rot > 1e-8 {
                let raw_imp = -(1.0 / w_rot) * joint.kd * priority.sqrt() * w_len * dt;
                let imp = if joint.max_impulse > 0.0 {
                    raw_imp.clamp(-joint.max_impulse, joint.max_impulse)
                } else {
                    raw_imp
                };
                let tau = [u[0] * imp, u[1] * imp, u[2] * imp];
                bodies[a].apply_angular_impulse_world([-tau[0], -tau[1], -tau[2]]);
                bodies[b].apply_angular_impulse_world(tau);
            }
        }
    }

    // Enforce hard SwingTwistConeLimits on current live relative rotation.
    let q_live_rel = quat_norm_wxyz(quat_mul_wxyz(quat_conj_wxyz(qa), qb));
    let (q_clamped_rel, clamped) = joint
        .limits
        .clamp_relative_quat(q_live_rel, joint.twist_axis);
    if clamped {
        let q_b_clamped = quat_norm_wxyz(quat_mul_wxyz(qa, q_clamped_rel));
        let mut dq = quat_mul_wxyz(q_b_clamped, quat_conj_wxyz(qb));
        if dq[0] < 0.0 {
            dq = [-dq[0], -dq[1], -dq[2], -dq[3]];
        }
        let s = (dq[1] * dq[1] + dq[2] * dq[2] + dq[3] * dq[3]).sqrt();
        if s > 1e-6 {
            let lim_angle = 2.0 * s.atan2(dq[0]);
            let u = [dq[1] / s, dq[2] / s, dq[3] / s];
            let w_a = dot3_r(u, mat3_vec(inv_ia, u));
            let w_b = dot3_r(u, mat3_vec(inv_ib, u));
            let w_sum = w_a + w_b;
            if w_sum > 1e-8 {
                let d_lam = lim_angle / w_sum;
                let tau_pos = [u[0] * d_lam, u[1] * d_lam, u[2] * d_lam];
                bodies[a].apply_angular_positional_impulse([-tau_pos[0], -tau_pos[1], -tau_pos[2]]);
                bodies[b].apply_angular_positional_impulse(tau_pos);

                // Cancel outward relative spin trying to escape the cone limit.
                let rel_w = [
                    bodies[b].angular_velocity[0] - bodies[a].angular_velocity[0],
                    bodies[b].angular_velocity[1] - bodies[a].angular_velocity[1],
                    bodies[b].angular_velocity[2] - bodies[a].angular_velocity[2],
                ];
                let escape_w = dot3_r(rel_w, u);
                if escape_w < 0.0 {
                    let j_stop = -escape_w / w_sum;
                    let tau_v = [u[0] * j_stop, u[1] * j_stop, u[2] * j_stop];
                    bodies[a].apply_angular_impulse_world([-tau_v[0], -tau_v[1], -tau_v[2]]);
                    bodies[b].apply_angular_impulse_world(tau_v);
                }
            }
        } else if bodies[b].body_type == RigidBodyType3D::Dynamic {
            let t = bodies[b].pose.translation();
            bodies[b].pose = motor_from_quat_translation(q_b_clamped, t);
        }
    }

    target_clamped || clamped
}

#[inline]
fn dot3_r(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn quat_conj_wxyz(q: [f32; 4]) -> [f32; 4] {
    [q[0], -q[1], -q[2], -q[3]]
}

#[inline]
fn quat_mul_wxyz(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    [
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    ]
}

#[inline]
fn quat_norm_wxyz(q: [f32; 4]) -> [f32; 4] {
    let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if n < 1e-8 {
        [1.0, 0.0, 0.0, 0.0]
    } else {
        [q[0] / n, q[1] / n, q[2] / n, q[3] / n]
    }
}

/// Operational mode of an [`ArticulatedRagdoll`].
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum RagdollMode {
    /// Purely kinematic animation playback (`RigidBodyType3D::KinematicPosition`).
    #[default]
    AnimatedKinematic = 0,
    /// Powered active ragdoll blending animated [`Motor`]s with XPBD physics.
    BlendedPowered = 1,
    /// Unpowered passive physics ragdoll (`RigidBodyType3D::Dynamic`).
    DynamicRagdoll = 2,
}

/// Bone-to-rigid-body mapping entry inside an [`ArticulatedRagdoll`].
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RagdollLimbBinding {
    /// Index of the skeletal bone in the character rig.
    pub bone_index: u16,
    /// Index of the corresponding [`RigidBody3D`] in the physics world.
    pub body_index: u32,
}

impl Default for RagdollLimbBinding {
    #[inline]
    fn default() -> Self {
        Self {
            bone_index: 0,
            body_index: u32::MAX,
        }
    }
}

/// Zero-heap articulated ragdoll controller for up to `MAX_LIMBS` bones.
#[derive(Clone, Copy, Debug)]
pub struct ArticulatedRagdoll<const MAX_LIMBS: usize = 16> {
    pub limbs: [RagdollLimbBinding; MAX_LIMBS],
    pub limb_count: usize,
    pub mode: RagdollMode,
    /// Blend weight in `[0.0, 1.0]` (`0.0 = 100% animation`, `1.0 = 100% dynamic physics`).
    pub physics_blend_weight: f32,
}

impl<const MAX_LIMBS: usize> Default for ArticulatedRagdoll<MAX_LIMBS> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const MAX_LIMBS: usize> ArticulatedRagdoll<MAX_LIMBS> {
    /// Creates an empty ragdoll controller in `AnimatedKinematic` mode.
    pub const fn new() -> Self {
        Self {
            limbs: [RagdollLimbBinding {
                bone_index: 0,
                body_index: u32::MAX,
            }; MAX_LIMBS],
            limb_count: 0,
            mode: RagdollMode::AnimatedKinematic,
            physics_blend_weight: 0.0,
        }
    }

    /// Registers a limb binding between `bone_index` and `body_index`.
    pub fn add_limb(&mut self, bone_index: u16, body_index: u32) -> bool {
        if self.limb_count >= MAX_LIMBS {
            return false;
        }
        self.limbs[self.limb_count] = RagdollLimbBinding {
            bone_index,
            body_index,
        };
        self.limb_count += 1;
        true
    }

    /// Transitions the ragdoll into `new_mode` and updates bound `RigidBody3D::body_type` flags.
    pub fn set_mode(
        &mut self,
        new_mode: RagdollMode,
        blend_weight: f32,
        bodies: &mut [RigidBody3D],
    ) {
        self.mode = new_mode;
        self.physics_blend_weight = match new_mode {
            RagdollMode::AnimatedKinematic => 0.0,
            RagdollMode::BlendedPowered => blend_weight.clamp(0.0, 1.0),
            RagdollMode::DynamicRagdoll => 1.0,
        };

        let target_body_type = match new_mode {
            RagdollMode::AnimatedKinematic => RigidBodyType3D::KinematicPosition,
            RagdollMode::BlendedPowered | RagdollMode::DynamicRagdoll => RigidBodyType3D::Dynamic,
        };

        let mut i = 0usize;
        while i < self.limb_count {
            let b_idx = self.limbs[i].body_index as usize;
            if b_idx < bodies.len() {
                bodies[b_idx].body_type = target_body_type;
                bodies[b_idx].is_sleeping = false;
                bodies[b_idx].sleep_timer = 0.0;
            }
            i += 1;
        }
    }

    /// Synchronizes `animated_motors` and `bodies` after an XPBD physics step, writing the final
    /// blended world-space bone [`Motor`]s into `out_bone_motors`.
    pub fn sync_poses(
        &self,
        animated_motors: &[Motor],
        bodies: &mut [RigidBody3D],
        out_bone_motors: &mut [Motor],
        dt: f32,
    ) {
        let inv_dt = if dt > 1e-6 { 1.0 / dt } else { 0.0 };
        let mut i = 0usize;
        while i < self.limb_count {
            let bone_idx = self.limbs[i].bone_index as usize;
            let body_idx = self.limbs[i].body_index as usize;
            i += 1;
            if bone_idx >= animated_motors.len()
                || bone_idx >= out_bone_motors.len()
                || body_idx >= bodies.len()
            {
                continue;
            }

            let anim_motor = animated_motors[bone_idx];
            match self.mode {
                RagdollMode::AnimatedKinematic => {
                    let prev_pos = bodies[body_idx].pose.translation();
                    let next_pos = anim_motor.translation();
                    bodies[body_idx].linear_velocity = [
                        (next_pos[0] - prev_pos[0]) * inv_dt,
                        (next_pos[1] - prev_pos[1]) * inv_dt,
                        (next_pos[2] - prev_pos[2]) * inv_dt,
                    ];
                    bodies[body_idx].pose = anim_motor;
                    out_bone_motors[bone_idx] = anim_motor;
                }
                RagdollMode::BlendedPowered => {
                    let phys_motor = bodies[body_idx].pose;
                    let blended = anim_motor.sclerp(&phys_motor, self.physics_blend_weight);
                    bodies[body_idx].pose = blended;
                    out_bone_motors[bone_idx] = blended;
                }
                RagdollMode::DynamicRagdoll => {
                    out_bone_motors[bone_idx] = bodies[body_idx].pose;
                }
            }
        }
    }

    /// Steps a chain of [`RagdollJointMotorPd`] actuators with mass-normalized PD springs,
    /// root-boosted constraint priority scaling, and [`SwingTwistConeLimits`] enforcement.
    pub fn solve_powered_joints_pd(
        &self,
        joints: &[RagdollJointMotorPd],
        target_rel_quats: &[[f32; 4]],
        bodies: &mut [RigidBody3D],
        dt: f32,
    ) -> usize {
        if self.mode == RagdollMode::AnimatedKinematic || !dt.is_finite() || dt <= 0.0 {
            return 0;
        }
        let authority = (1.0 - self.physics_blend_weight).clamp(0.0, 1.0);
        let n = joints.len().min(target_rel_quats.len());
        let mut clamped_count = 0usize;
        let mut i = 0usize;
        while i < n {
            let mut j = joints[i];
            if self.mode == RagdollMode::BlendedPowered {
                j.kp *= authority;
                j.kd *= authority;
            } else {
                // Passive DynamicRagdoll disables active drive motors while preserving hard anatomical cone limits.
                j.kp = 0.0;
                j.kd = 0.0;
            }
            if solve_ragdoll_joint_pd(&j, target_rel_quats[i], bodies, dt) {
                clamped_count += 1;
            }
            i += 1;
        }
        clamped_count
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::physics3d::shapes::ColliderShape3D;
    use etalon_render::spatial_math::pga::{motor_translate, rotor_from_axis_angle};

    #[test]
    fn articulated_ragdoll_blends_between_animation_and_xpbd_physics() {
        let mut bodies = [RigidBody3D::new_dynamic(
            motor_translate([0.0, 2.0, 0.0]),
            5.0,
            ColliderShape3D::Capsule {
                radius: 0.1,
                half_height: 0.3,
            },
        )];
        let anim_motors = [motor_translate([0.0, 4.0, 0.0])];
        let mut out_motors = [Motor::identity(); 1];

        let mut ragdoll = ArticulatedRagdoll::<4>::new();
        assert!(ragdoll.add_limb(0, 0));

        ragdoll.set_mode(RagdollMode::BlendedPowered, 0.5, &mut bodies);
        ragdoll.sync_poses(&anim_motors, &mut bodies, &mut out_motors, 1.0 / 64.0);
        let blended_y = out_motors[0].translation()[1];
        assert!(
            (blended_y - 3.0).abs() < 1e-4,
            "expected y=3.0, got {blended_y}"
        );
    }

    #[test]
    fn ragdoll_pd_motor_mass_normalized_root_priority_and_swing_twist_limits() {
        let root_static =
            RigidBody3D::new_static(Motor::identity(), ColliderShape3D::Sphere { radius: 0.2 });
        // Over-rotated child beyond swing limit (115 deg around Z).
        let over_rot = Motor::from_rotor(rotor_from_axis_angle([0.0, 0.0, 1.0], 2.0));
        let mut child_heavy = RigidBody3D::new_dynamic(
            over_rot,
            50.0,
            ColliderShape3D::Capsule {
                radius: 0.12,
                half_height: 0.4,
            },
        );
        child_heavy.angular_velocity = [0.0, 0.0, 4.0];

        let mut bodies = [root_static, child_heavy];
        let mut ragdoll = ArticulatedRagdoll::<4>::new();
        assert!(ragdoll.add_limb(0, 0));
        assert!(ragdoll.add_limb(1, 1));
        ragdoll.set_mode(RagdollMode::BlendedPowered, 0.0, &mut bodies);

        let joint_root = RagdollJointMotorPd {
            parent_body: 0,
            child_body: 1,
            twist_axis: [1.0, 0.0, 0.0],
            limits: SwingTwistConeLimits::new(0.6, 0.6, -0.4, 0.4),
            kp: 180.0,
            kd: 22.0,
            hierarchy_depth: 0,
            root_priority_boost: 2.0,
            max_impulse: 500.0,
        };
        let mut joint_distal = joint_root;
        joint_distal.hierarchy_depth = 3;
        assert!(joint_root.effective_priority_scale() > joint_distal.effective_priority_scale());

        let targets = [[1.0, 0.0, 0.0, 0.0]];
        for _ in 0..32 {
            let _ =
                ragdoll.solve_powered_joints_pd(&[joint_root], &targets, &mut bodies, 1.0 / 64.0);
            bodies[1].integrate_pose(1.0 / 64.0);
        }

        // Cone clamp + mass-normalized PD pulls limb well inside cone bounds toward neutral.
        let tol_limits = SwingTwistConeLimits::new(0.65, 0.65, -0.45, 0.45);
        let q_child = bodies[1].orientation_quat();
        let (_, was_clamped) = tol_limits.clamp_relative_quat(q_child, [1.0, 0.0, 0.0]);
        assert!(
            !was_clamped,
            "PD + SwingTwistConeLimits failed to pull heavy limb inside cone: q={q_child:?}"
        );
    }
}
