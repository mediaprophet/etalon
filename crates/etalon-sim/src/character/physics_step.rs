//! 3D Physics & XPBD Capsule Sweep Coupling (`physics_step.rs`).
//!
//! Couples [`CharacterController`] with 3D physics narrowphase/broadphase:
//! - Exact GJK/segment-swept capsule linear casts (`cast_capsule`) against [`BroadphaseBvh`] and
//!   [`ColliderShape3D`],
//! - Configurable stair auto-stepping up to `step_up_height_m` (or legacy `max_step_height`),
//! - Downhill floor-sticking probe up to `stick_to_floor_m` to prevent ramp hopping,
//! - Iterative 3D multi-plane move-and-slide (`MAX_CLIP_PLANES = 4`) with 2-plane crease
//!   projection (`cross(n_a, n_b)`) so steep V-grooves funnel smoothly without ping-ponging,
//! - Ceiling downward velocity clamping on upward head impacts,
//! - Moving platform velocity & local PGA [`Motor`] frame carry (translation + platform yaw).

use super::config::{lerp_accel, CharacterController};
use crate::physics3d::xpbd_solver::StaticTriMeshBvh;
use crate::physics3d::{cast_capsule, BroadphaseBvh, ColliderShape3D, ShapeCastHit3D};
use etalon_render::spatial_math::pga::Motor;

const MAX_CLIP_PLANES: usize = 4;
const CAPSULE_SKIN: f32 = 0.0015;
/// High-bit tag identifying contacts originating from a static `QuadBvh64` triangle mesh.
pub const TRIMESH_COLLIDER_TAG: u32 = 0x8000_0000;

#[inline]
#[allow(clippy::too_many_arguments)]
fn cast_capsule_world<const MAX_LEAVES: usize>(
    bvh: &BroadphaseBvh<MAX_LEAVES>,
    shapes: &[ColliderShape3D],
    motors: &[Motor],
    static_mesh: Option<&StaticTriMeshBvh<'_>>,
    center: [f32; 3],
    radius: f32,
    half_cyl: f32,
    dir: [f32; 3],
    max_dist: f32,
) -> Option<ShapeCastHit3D> {
    let mut best = cast_capsule(
        bvh, shapes, motors, center, radius, half_cyl, dir, max_dist, None,
    );
    if let Some(mesh) = static_mesh {
        let limit = best.map(|h| h.toi).unwrap_or(max_dist);
        if let Some(mut tri_hit) = mesh.cast_capsule(center, radius, half_cyl, dir, limit) {
            tri_hit.collider_id |= TRIMESH_COLLIDER_TAG;
            if best.map(|b| tri_hit.toi < b.toi).unwrap_or(true) {
                best = Some(tri_hit);
            }
        }
    }
    best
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
    if l > 1e-8 {
        let inv = l.recip();
        [v[0] * inv, v[1] * inv, v[2] * inv]
    } else {
        fallback
    }
}

#[inline]
fn clip_single_plane(v: [f32; 3], n: [f32; 3]) -> [f32; 3] {
    let vn = dot3(v, n);
    if vn < 0.0 {
        [v[0] - n[0] * vn, v[1] - n[1] * vn, v[2] - n[2] * vn]
    } else {
        v
    }
}

/// Projects `vel_orig` onto all accumulated contact planes `planes[0..plane_count]`.
///
/// When two non-coplanar planes conflict (such as a V-groove funnel between two steep walls),
/// solves directly along the intersection crease line `cross(n_i, n_j)` to avoid ping-pong
/// oscillation between opposing walls.
fn clip_velocity_multiplane(
    vel_orig: [f32; 3],
    planes: &[[f32; 3]],
    plane_count: usize,
) -> [f32; 3] {
    if plane_count == 0 {
        return vel_orig;
    }
    if plane_count == 1 {
        return clip_single_plane(vel_orig, planes[0]);
    }

    // 1. Check whether projecting onto any single active plane satisfies all others.
    let mut i = 0usize;
    while i < plane_count {
        let cand = clip_single_plane(vel_orig, planes[i]);
        let mut ok = true;
        let mut j = 0usize;
        while j < plane_count {
            if j != i && dot3(cand, planes[j]) < -1e-4 {
                ok = false;
                break;
            }
            j += 1;
        }
        if ok {
            return cand;
        }
        i += 1;
    }

    // 2. Two opposing/angled planes interact -> slide cleanly along their intersection crease.
    let mut a = 0usize;
    while a < plane_count {
        let mut b = a + 1;
        while b < plane_count {
            let crease_raw = cross3(planes[a], planes[b]);
            let crease_len_sq = dot3(crease_raw, crease_raw);
            if crease_len_sq > 1e-8 {
                let inv_l = crease_len_sq.sqrt().recip();
                let crease = [
                    crease_raw[0] * inv_l,
                    crease_raw[1] * inv_l,
                    crease_raw[2] * inv_l,
                ];
                let d = dot3(vel_orig, crease);
                let v_crease = [crease[0] * d, crease[1] * d, crease[2] * d];
                let mut ok = true;
                let mut k = 0usize;
                while k < plane_count {
                    if k != a && k != b && dot3(v_crease, planes[k]) < -1e-4 {
                        ok = false;
                        break;
                    }
                    k += 1;
                }
                if ok {
                    return v_crease;
                }
            }
            b += 1;
        }
        a += 1;
    }

    [0.0; 3]
}

fn push_unique_plane(planes: &mut [[f32; 3]; MAX_CLIP_PLANES], count: &mut usize, n: [f32; 3]) {
    let unit_n = normalize3_or(n, [0.0, 1.0, 0.0]);
    let mut i = 0usize;
    while i < *count {
        if dot3(planes[i], unit_n) > 0.999 {
            return;
        }
        i += 1;
    }
    if *count < MAX_CLIP_PLANES {
        planes[*count] = unit_n;
        *count += 1;
    }
}

/// Attempts to step the capsule cleanly onto a stair tread up to `step_up`.
#[allow(clippy::too_many_arguments)]
fn try_step_up_stair<const MAX_LEAVES: usize>(
    bvh: &BroadphaseBvh<MAX_LEAVES>,
    shapes: &[ColliderShape3D],
    motors: &[Motor],
    static_mesh: Option<&StaticTriMeshBvh<'_>>,
    start_center: [f32; 3],
    radius: f32,
    half_cyl: f32,
    h_dir: [f32; 3],
    horiz_dist: f32,
    min_progress: f32,
    step_up: f32,
    max_slope_angle: f32,
) -> Option<([f32; 3], ShapeCastHit3D)> {
    if step_up <= 1e-4 || horiz_dist <= 1e-5 {
        return None;
    }

    // 1. Probe vertical headroom (allow stepping under ceilings up to headroom available).
    let up_avail = if let Some(ceil_hit) = cast_capsule_world(
        bvh,
        shapes,
        motors,
        static_mesh,
        start_center,
        radius,
        half_cyl,
        [0.0, 1.0, 0.0],
        step_up,
    ) {
        (ceil_hit.toi - CAPSULE_SKIN).max(0.0)
    } else {
        step_up
    };

    if up_avail <= 1e-3 {
        return None;
    }

    let raised_center = [start_center[0], start_center[1] + up_avail, start_center[2]];

    // 2. Sweep forward at the raised altitude far enough to clear the stair lip onto the flat tread.
    let min_lip_clear = min_progress + radius * 0.85;
    let probe_dist = horiz_dist.max(min_lip_clear);
    let fwd_advance = if let Some(fwd_hit) = cast_capsule_world(
        bvh,
        shapes,
        motors,
        static_mesh,
        raised_center,
        radius,
        half_cyl,
        h_dir,
        probe_dist,
    ) {
        let adv = (fwd_hit.toi - CAPSULE_SKIN).max(0.0);
        if adv <= min_progress + radius * 0.35 {
            return None;
        }
        adv
    } else {
        probe_dist
    };

    let fwd_center = [
        raised_center[0] + h_dir[0] * fwd_advance,
        raised_center[1],
        raised_center[2] + h_dir[2] * fwd_advance,
    ];

    // 3. Cast downward to land cleanly on the elevated step surface.
    let down_hit = cast_capsule_world(
        bvh,
        shapes,
        motors,
        static_mesh,
        fwd_center,
        radius,
        half_cyl,
        [0.0, -1.0, 0.0],
        up_avail + 0.05,
    )?;

    let landed_slope = down_hit.normal[1].clamp(-1.0, 1.0).acos();
    if landed_slope > max_slope_angle {
        return None;
    }

    let landed_center = [
        fwd_center[0],
        fwd_center[1] - (down_hit.toi - CAPSULE_SKIN).max(0.0),
        fwd_center[2],
    ];
    let start_foot_y = start_center[1] - (half_cyl + radius);
    let contact_rise = down_hit.point[1] - start_foot_y;
    let rise = landed_center[1] - start_center[1];
    if rise <= 1e-4 || rise > step_up + 2e-3 || contact_rise > step_up + 2e-3 {
        return None;
    }

    Some((landed_center, down_hit))
}

impl CharacterController {
    /// Advances the character controller in full 3D space against a [`BroadphaseBvh`] and
    /// 3D collider shapes (`SdfAnalytical`, `Cuboid`, `Sphere`, `Capsule`, `ConvexHull`):
    /// - Exact GJK/segment-swept capsule linear casts (`cast_capsule`),
    /// - Iterative multi-plane 3D move-and-slide with crease funneling (`cross(n_a, n_b)`),
    /// - Configurable stair auto-stepping up to `config.effective_step_up_height()`,
    /// - Downhill floor-sticking probe up to `config.stick_to_floor_m`,
    /// - Ceiling downward velocity clamping on upward head impact,
    /// - Moving platform carry via both `platform_velocity` and local [`Motor`] delta frame.
    #[allow(clippy::too_many_arguments)]
    pub fn step_character_3d<const MAX_LEAVES: usize>(
        &mut self,
        wish_dir: [f32; 2],
        sprint: bool,
        jump: bool,
        crouch: bool,
        dt: f32,
        bvh: &BroadphaseBvh<MAX_LEAVES>,
        shapes: &[ColliderShape3D],
        motors: &[Motor],
        body_velocities: Option<&[[f32; 3]]>,
    ) {
        self.step_character_3d_with_trimesh(
            wish_dir,
            sprint,
            jump,
            crouch,
            dt,
            bvh,
            shapes,
            motors,
            body_velocities,
            None,
        );
    }

    /// Advances the character controller against both dynamic [`BroadphaseBvh`] primitives and an
    /// optional static world [`StaticTriMeshBvh`] (`QuadBvh64` + `TriangleBlockSoA4`).
    ///
    /// Handles multi-layer bridges, overhangs, walls, ramps, and stairs strictly in 3D without
    /// snapping upward to any 2D max-Y heightfield.
    #[allow(clippy::too_many_arguments)]
    pub fn step_character_3d_with_trimesh<const MAX_LEAVES: usize>(
        &mut self,
        wish_dir: [f32; 2],
        sprint: bool,
        jump: bool,
        crouch: bool,
        dt: f32,
        bvh: &BroadphaseBvh<MAX_LEAVES>,
        shapes: &[ColliderShape3D],
        motors: &[Motor],
        body_velocities: Option<&[[f32; 3]]>,
        static_mesh: Option<&StaticTriMeshBvh<'_>>,
    ) {
        self.state.is_crouching = crouch;
        let active_height = if crouch {
            self.config.crouch_height
        } else {
            self.config.height
        };
        let radius = self.config.radius.max(0.05);
        let half_cyl = (active_height * 0.5 - radius).max(0.05);
        let step_up = self.config.effective_step_up_height();

        let target_speed = if crouch {
            self.config.walk_speed * 0.5
        } else if sprint {
            self.config.run_speed
        } else {
            self.config.walk_speed
        };

        let was_grounded = self.state.is_grounded;

        // 1. Moving platform carry (prefer local PGA Motor delta frame when platform moved;
        //    preserve `platform_velocity` carry when platform motors remain static).
        let mut platform_carry = [0.0f32; 3];
        if was_grounded && (self.state.grounded_collider_id & TRIMESH_COLLIDER_TAG) == 0 {
            let cid = self.state.grounded_collider_id as usize;
            let mut applied_motor_carry = false;
            if self.state.has_platform_motor && cid < motors.len() {
                let curr_motor = motors[cid];
                let delta_motor = curr_motor.motor_mul(&self.state.platform_motor.reverse());
                let new_foot = delta_motor.transform_point(self.state.position);
                let disp = [
                    new_foot[0] - self.state.position[0],
                    new_foot[1] - self.state.position[1],
                    new_foot[2] - self.state.position[2],
                ];
                let df = delta_motor.transform_vector([0.0, 0.0, 1.0]);
                let delta_yaw = df[0].atan2(df[2]);
                if dot3(disp, disp) > 1e-12 || delta_yaw.abs() > 1e-6 {
                    platform_carry = disp;
                    self.state.yaw += delta_yaw;
                    let rotated_vel = delta_motor.transform_vector([
                        self.state.velocity[0],
                        0.0,
                        self.state.velocity[2],
                    ]);
                    self.state.velocity[0] = rotated_vel[0];
                    self.state.velocity[2] = rotated_vel[2];
                    applied_motor_carry = true;
                }
            }
            if !applied_motor_carry {
                platform_carry = [
                    self.state.platform_velocity[0] * dt,
                    self.state.platform_velocity[1] * dt,
                    self.state.platform_velocity[2] * dt,
                ];
            }
        }

        // 2. Transform wish_dir by current yaw
        let cos_yaw = self.state.yaw.cos();
        let sin_yaw = self.state.yaw.sin();
        let forward = [sin_yaw, 0.0, cos_yaw];
        let right = [cos_yaw, 0.0, -sin_yaw];

        let mut world_wish = [
            forward[0] * wish_dir[0] + right[0] * wish_dir[1],
            0.0,
            forward[2] * wish_dir[0] + right[2] * wish_dir[1],
        ];
        let wish_len = (world_wish[0] * world_wish[0] + world_wish[2] * world_wish[2]).sqrt();
        if wish_len > 1.0 {
            world_wish[0] /= wish_len;
            world_wish[2] /= wish_len;
        }

        let accel = if was_grounded {
            if wish_len > 0.01 {
                self.config.ground_accel
            } else {
                self.config.ground_decel
            }
        } else if wish_len > 0.01 {
            self.config.air_accel
        } else {
            0.0
        };

        self.state.velocity[0] = lerp_accel(
            self.state.velocity[0],
            world_wish[0] * target_speed,
            accel,
            dt,
        );
        self.state.velocity[2] = lerp_accel(
            self.state.velocity[2],
            world_wish[2] * target_speed,
            accel,
            dt,
        );

        // 3. Jump & Gravity
        if was_grounded && jump {
            self.state.velocity[1] = self.config.jump_impulse;
            self.state.is_grounded = false;
            self.state.grounded_collider_id = u32::MAX;
            self.state.has_platform_motor = false;
            self.state.platform_velocity = [0.0; 3];
        } else if !was_grounded {
            self.state.velocity[1] = (self.state.velocity[1] + self.config.gravity * dt)
                .max(self.config.terminal_velocity);
        }

        let mut cap_center = [
            self.state.position[0] + platform_carry[0],
            self.state.position[1] + active_height * 0.5 + platform_carry[1],
            self.state.position[2] + platform_carry[2],
        ];

        let horiz_vel_mag = (self.state.velocity[0] * self.state.velocity[0]
            + self.state.velocity[2] * self.state.velocity[2])
            .sqrt();
        let horiz_dist_planned = horiz_vel_mag * dt;

        // 4. Motion sweep: grounded walk/stair/ramp/stick vs. airborne/steep-slope 3D funnel slide
        if was_grounded && !jump {
            // 4a. Horizontal / ramp advance with stair auto-step & multi-plane wall slide
            let mut rem_frac = 1.0f32;
            let mut planes = [[0.0f32; 3]; MAX_CLIP_PLANES];
            let mut plane_count = 0usize;
            let vel_horiz_orig = [self.state.velocity[0], 0.0, self.state.velocity[2]];
            let mut cur_vel = vel_horiz_orig;
            let mut stepped_ground_hit: Option<ShapeCastHit3D> = None;

            let mut iter = 0usize;
            while iter < MAX_CLIP_PLANES && rem_frac > 1e-4 {
                let step_vec = [
                    cur_vel[0] * dt * rem_frac,
                    cur_vel[1] * dt * rem_frac,
                    cur_vel[2] * dt * rem_frac,
                ];
                let step_len = len3(step_vec);
                if step_len <= 1e-5 {
                    break;
                }
                let s_dir = [
                    step_vec[0] / step_len,
                    step_vec[1] / step_len,
                    step_vec[2] / step_len,
                ];

                if let Some(hit) = cast_capsule_world(
                    bvh, shapes, motors, static_mesh, cap_center, radius, half_cyl, s_dir, step_len,
                ) {
                    let hit_slope = hit.normal[1].clamp(-1.0, 1.0).acos();
                    if iter == 0 && hit_slope > self.config.max_slope_angle && step_up > 1e-4 {
                        let min_prog = (hit.toi - CAPSULE_SKIN).max(0.0);
                        if let Some((stepped_center, step_hit)) = try_step_up_stair(
                            bvh,
                            shapes,
                            motors,
                            static_mesh,
                            cap_center,
                            radius,
                            half_cyl,
                            s_dir,
                            step_len,
                            min_prog,
                            step_up,
                            self.config.max_slope_angle,
                        ) {
                            cap_center = stepped_center;
                            stepped_ground_hit = Some(step_hit);
                            break;
                        }
                    }

                    let safe_toi = (hit.toi - CAPSULE_SKIN).max(0.0);
                    cap_center[0] += s_dir[0] * safe_toi;
                    cap_center[1] += s_dir[1] * safe_toi;
                    cap_center[2] += s_dir[2] * safe_toi;
                    rem_frac *= (1.0 - safe_toi / step_len).max(0.0);

                    let clip_n = if hit.normal[1] >= 0.0 && hit_slope <= self.config.max_slope_angle
                    {
                        // Traversable upward ramp: clip in full 3D so we climb cleanly along slope.
                        hit.normal
                    } else {
                        // Steep wall: project horizontal velocity tangent while grounded.
                        normalize3_or([hit.normal[0], 0.0, hit.normal[2]], hit.normal)
                    };
                    push_unique_plane(&mut planes, &mut plane_count, clip_n);
                    cur_vel = clip_velocity_multiplane(vel_horiz_orig, &planes, plane_count);
                    iter += 1;
                } else {
                    cap_center[0] += step_vec[0];
                    cap_center[1] += step_vec[1];
                    cap_center[2] += step_vec[2];
                    break;
                }
            }

            // 4b. Downhill floor-sticking / ground retention probe
            let stick_probe = self.config.stick_to_floor_m.max(0.06);
            let down_dist = (-self.state.velocity[1] * dt).max(stick_probe);
            let mut active_ground_hit = stepped_ground_hit;
            if let Some(ground_hit) = cast_capsule_world(
                bvh,
                shapes,
                motors,
                static_mesh,
                cap_center,
                radius,
                half_cyl,
                [0.0, -1.0, 0.0],
                down_dist,
            ) {
                let slope_angle = ground_hit.normal[1].clamp(-1.0, 1.0).acos();
                if slope_angle <= self.config.max_slope_angle {
                    cap_center[1] -= (ground_hit.toi - CAPSULE_SKIN).max(0.0);
                    active_ground_hit = Some(ground_hit);
                } else {
                    // Walked onto a steep slope: detach from ground and project velocity onto wall normal
                    cap_center[1] -= (ground_hit.toi - CAPSULE_SKIN).max(0.0);
                    self.state.is_grounded = false;
                    self.state.ground_normal = ground_hit.normal;
                    self.state.grounded_collider_id = u32::MAX;
                    self.state.has_platform_motor = false;
                    self.state.platform_velocity = [0.0; 3];
                    self.state.velocity[1] += self.config.gravity * dt;
                    self.state.velocity = clip_single_plane(self.state.velocity, ground_hit.normal);
                    active_ground_hit = None;
                }
            } else if active_ground_hit.is_none() {
                // True drop-off deeper than stick_to_floor_m: release into airborne state
                cap_center[1] += self.state.velocity[1] * dt;
                self.state.is_grounded = false;
                self.state.grounded_collider_id = u32::MAX;
                self.state.has_platform_motor = false;
                self.state.platform_velocity = [0.0; 3];
            }

            if let Some(gh) = active_ground_hit {
                self.state.is_grounded = true;
                self.state.velocity[1] = 0.0;
                self.state.ground_normal = gh.normal;
                self.update_platform_tracking(gh.collider_id, motors, body_velocities);
            }
        } else {
            // Airborne / jumping / steep-slope V-groove funnel 3D move-and-slide
            let mut rem_frac = 1.0f32;
            let mut planes = [[0.0f32; 3]; MAX_CLIP_PLANES];
            let mut plane_count = 0usize;
            let vel_orig = self.state.velocity;
            let mut cur_vel = vel_orig;
            let mut landed_hit: Option<ShapeCastHit3D> = None;

            let mut iter = 0usize;
            while iter < MAX_CLIP_PLANES && rem_frac > 1e-4 {
                let step_vec = [
                    cur_vel[0] * dt * rem_frac,
                    cur_vel[1] * dt * rem_frac,
                    cur_vel[2] * dt * rem_frac,
                ];
                let step_len = len3(step_vec);
                if step_len <= 1e-5 {
                    break;
                }
                let s_dir = [
                    step_vec[0] / step_len,
                    step_vec[1] / step_len,
                    step_vec[2] / step_len,
                ];

                if let Some(hit) = cast_capsule_world(
                    bvh, shapes, motors, static_mesh, cap_center, radius, half_cyl, s_dir, step_len,
                ) {
                    let safe_toi = (hit.toi - CAPSULE_SKIN).max(0.0);
                    cap_center[0] += s_dir[0] * safe_toi;
                    cap_center[1] += s_dir[1] * safe_toi;
                    cap_center[2] += s_dir[2] * safe_toi;
                    rem_frac *= (1.0 - safe_toi / step_len).max(0.0);

                    let n = normalize3_or(hit.normal, [0.0, 1.0, 0.0]);
                    let hit_slope = n[1].clamp(-1.0, 1.0).acos();
                    if n[1] > 0.0 && hit_slope <= self.config.max_slope_angle && cur_vel[1] <= 0.0 {
                        landed_hit = Some(hit);
                    } else if landed_hit.is_none() {
                        self.state.ground_normal = n;
                    }

                    push_unique_plane(&mut planes, &mut plane_count, n);
                    cur_vel = clip_velocity_multiplane(vel_orig, &planes, plane_count);
                    iter += 1;
                } else {
                    cap_center[0] += step_vec[0];
                    cap_center[1] += step_vec[1];
                    cap_center[2] += step_vec[2];
                    break;
                }
            }

            self.state.velocity = cur_vel;
            if let Some(gh) = landed_hit {
                self.state.is_grounded = true;
                self.state.velocity[1] = 0.0;
                self.state.ground_normal = gh.normal;
                self.update_platform_tracking(gh.collider_id, motors, body_velocities);
            } else {
                self.state.is_grounded = false;
                self.state.grounded_collider_id = u32::MAX;
                self.state.has_platform_motor = false;
                self.state.platform_velocity = [0.0; 3];
            }
        }

        if self.state.is_grounded {
            self.state.stride_distance += horiz_dist_planned;
        }

        self.state.position = [
            cap_center[0],
            cap_center[1] - active_height * 0.5,
            cap_center[2],
        ];
    }

    #[inline]
    fn update_platform_tracking(
        &mut self,
        collider_id: u32,
        motors: &[Motor],
        body_velocities: Option<&[[f32; 3]]>,
    ) {
        self.state.grounded_collider_id = collider_id;
        if (collider_id & TRIMESH_COLLIDER_TAG) != 0 {
            self.state.platform_motor = Motor::identity();
            self.state.has_platform_motor = false;
            self.state.platform_velocity = [0.0; 3];
            return;
        }
        let cid = collider_id as usize;
        if cid < motors.len() {
            self.state.platform_motor = motors[cid];
            self.state.has_platform_motor = true;
        } else {
            self.state.platform_motor = Motor::identity();
            self.state.has_platform_motor = false;
        }
        if let Some(vels) = body_velocities {
            if cid < vels.len() {
                self.state.platform_velocity = vels[cid];
            } else {
                self.state.platform_velocity = [0.0; 3];
            }
        } else {
            self.state.platform_velocity = [0.0; 3];
        }
    }
}

/// Convenience wrapper for [`CharacterController::step_character_3d`].
#[allow(clippy::too_many_arguments)]
pub fn step_character_3d<const MAX_LEAVES: usize>(
    controller: &mut CharacterController,
    wish_dir: [f32; 2],
    sprint: bool,
    jump: bool,
    crouch: bool,
    dt: f32,
    bvh: &BroadphaseBvh<MAX_LEAVES>,
    shapes: &[ColliderShape3D],
    motors: &[Motor],
    body_velocities: Option<&[[f32; 3]]>,
) {
    controller.step_character_3d(
        wish_dir,
        sprint,
        jump,
        crouch,
        dt,
        bvh,
        shapes,
        motors,
        body_velocities,
    );
}

/// Convenience wrapper for [`CharacterController::step_character_3d_with_trimesh`].
#[allow(clippy::too_many_arguments)]
pub fn step_character_3d_with_trimesh<const MAX_LEAVES: usize>(
    controller: &mut CharacterController,
    wish_dir: [f32; 2],
    sprint: bool,
    jump: bool,
    crouch: bool,
    dt: f32,
    bvh: &BroadphaseBvh<MAX_LEAVES>,
    shapes: &[ColliderShape3D],
    motors: &[Motor],
    body_velocities: Option<&[[f32; 3]]>,
    static_mesh: Option<&StaticTriMeshBvh<'_>>,
) {
    controller.step_character_3d_with_trimesh(
        wish_dir,
        sprint,
        jump,
        crouch,
        dt,
        bvh,
        shapes,
        motors,
        body_velocities,
        static_mesh,
    );
}
