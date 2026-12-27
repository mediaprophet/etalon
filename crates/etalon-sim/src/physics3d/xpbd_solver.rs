//! 64 Hz Deterministic XPBD Rigid-Body Solver (`xpbd_solver.rs`).
//!
//! Implements `RigidBody3D` (`Dynamic`, `Static`, `KinematicPosition`, `KinematicVelocity`) with
//! PGA [`Motor`] poses, world-space inverse inertia tensor $\mathbf{I}_w^{-1}$, restitution,
//! 2-axis Coulomb friction, sleeping states, persistent broadphase BVH updates, persistent
//! warm-started 4-point manifolds, and an Extended Position-Based Dynamics (XPBD) + 6-DOF
//! sequential impulse contact solver.

use etalon_render::spatial_math::pga::{blade4_to_quat, quat_to_blade4, Motor};

use crate::physics3d::broadphase_bvh::BroadphaseBvh;
use crate::physics3d::gjk_epa::{compute_narrowphase_manifold, NarrowphaseManifold};
use crate::physics3d::joints::{solve_motor_joint_xpbd, MotorJoint3D};
use crate::physics3d::manifold::{
    ContactManifold3D, ContactPoint3D, MAX_MANIFOLD_POINTS, PERSISTENT_CONTACT_THRESHOLD_SQ,
};
use crate::physics3d::shapes::ColliderShape3D;

pub mod trimesh;
mod trimesh_narrow;
#[cfg(test)]
mod trimesh_tests;

pub use trimesh::{
    build_static_trimesh_bvh_into, collide_obb_triangle_block, StaticTriMeshBvh,
};
#[cfg(feature = "std")]
pub use trimesh::OwnedStaticTriMeshBvh;

const MAX_TRACKED_MANIFOLDS: usize = 256;
const MAX_WORLD_BODIES: usize = 256;

/// World-space 64-bit anchor pose combining `f64` world coordinates with an `f32` unit
/// quaternion orientation (`[w, x, y, z]`) so geodetic scenes `1,000+ km` from `[0, 0, 0]`
/// retain sub-millimetre contact precision when converted to island-origin-relative `Motor`s.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WorldMotor64 {
    pub translation_f64: [f64; 3],
    pub orientation_f32: [f32; 4],
}

impl Default for WorldMotor64 {
    #[inline]
    fn default() -> Self {
        Self::identity()
    }
}

impl WorldMotor64 {
    /// Identity `WorldMotor64` at world origin `[0.0; 3]`.
    #[inline]
    pub const fn identity() -> Self {
        Self {
            translation_f64: [0.0; 3],
            orientation_f32: [1.0, 0.0, 0.0, 0.0],
        }
    }

    /// Creates a pure-translation `WorldMotor64` at `translation_f64`.
    #[inline]
    pub const fn from_translation_f64(translation_f64: [f64; 3]) -> Self {
        Self {
            translation_f64,
            orientation_f32: [1.0, 0.0, 0.0, 0.0],
        }
    }

    /// Creates a `WorldMotor64` from unit quaternion `[w, x, y, z]` and `f64` world translation.
    #[inline]
    pub fn from_quat_translation(orientation_f32: [f32; 4], translation_f64: [f64; 3]) -> Self {
        Self {
            translation_f64,
            orientation_f32: quat_normalize(orientation_f32),
        }
    }

    /// Converts from `etalon_render::skeletal::Motor` (`f64` PGA motor).
    #[inline]
    pub fn from_pga_f64(m: etalon_render::skeletal::Motor) -> Self {
        let (q, t) = m.to_rotation_translation();
        Self::from_quat_translation([q[0] as f32, q[1] as f32, q[2] as f32, q[3] as f32], t)
    }

    /// Converts into `etalon_render::skeletal::Motor` (`f64` PGA motor).
    #[inline]
    pub fn to_pga_f64(&self) -> etalon_render::skeletal::Motor {
        etalon_render::skeletal::Motor::from_rotation_translation(
            [
                self.orientation_f32[0] as f64,
                self.orientation_f32[1] as f64,
                self.orientation_f32[2] as f64,
                self.orientation_f32[3] as f64,
            ],
            self.translation_f64,
        )
    }

    /// Subtracts `island_origin` in `f64` precision before narrowing to a local `f32` PGA [`Motor`].
    #[inline]
    pub fn to_relative_motor(&self, island_origin: [f64; 3]) -> Motor {
        let rel = [
            (self.translation_f64[0] - island_origin[0]) as f32,
            (self.translation_f64[1] - island_origin[1]) as f32,
            (self.translation_f64[2] - island_origin[2]) as f32,
        ];
        motor_from_quat_translation(self.orientation_f32, rel)
    }

    /// Reconstructs a `WorldMotor64` from an island-relative `f32` PGA [`Motor`] and `island_origin`.
    #[inline]
    pub fn from_relative_motor(island_origin: [f64; 3], rel_motor: &Motor) -> Self {
        let (q_wxyz, rel_t) = rel_motor.to_quat_translation();
        Self {
            translation_f64: [
                island_origin[0] + rel_t[0] as f64,
                island_origin[1] + rel_t[1] as f64,
                island_origin[2] + rel_t[2] as f64,
            ],
            orientation_f32: q_wxyz,
        }
    }

    /// Updates `self` in place from a stepped local `rel_motor` relative to `island_origin`.
    #[inline]
    pub fn update_from_relative_motor(&mut self, island_origin: [f64; 3], rel_motor: &Motor) {
        *self = Self::from_relative_motor(island_origin, rel_motor);
    }

    /// Evaluates `local_pt` in high-precision `f64` world space.
    #[inline]
    pub fn transform_point_f64(&self, local_pt: [f32; 3]) -> [f64; 3] {
        let m = Motor::from_quat_translation(self.orientation_f32, [0.0; 3])
            .unwrap_or_else(Motor::identity);
        let r = m.transform_vector(local_pt);
        [
            self.translation_f64[0] + r[0] as f64,
            self.translation_f64[1] + r[1] as f64,
            self.translation_f64[2] + r[2] as f64,
        ]
    }
}

/// Narrowphase contact evaluation for two [`WorldMotor64`] poses converted into pairwise
/// `f32` relative coordinates around their `f64` midpoint (`< 1e-5 m` precision globally).
#[inline]
pub fn compute_narrowphase_world64(
    shape_a: &ColliderShape3D,
    pose_a: &WorldMotor64,
    shape_b: &ColliderShape3D,
    pose_b: &WorldMotor64,
) -> Option<(NarrowphaseManifold, [f64; 3])> {
    let origin = [
        0.5 * (pose_a.translation_f64[0] + pose_b.translation_f64[0]),
        0.5 * (pose_a.translation_f64[1] + pose_b.translation_f64[1]),
        0.5 * (pose_a.translation_f64[2] + pose_b.translation_f64[2]),
    ];
    let rel_a = pose_a.to_relative_motor(origin);
    let rel_b = pose_b.to_relative_motor(origin);
    compute_narrowphase_manifold(shape_a, &rel_a, shape_b, &rel_b).map(|m| (m, origin))
}

/// Configuration and persistent warm-start timing state for XPBD simulation steps.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct XpbdSolverConfig {
    /// Substep duration from the previous frame (`<= 0.0` skips ratio rescaling).
    pub prev_sub_dt: f32,
    /// Enable 3-DOF averaged-manifold centroid tangent + normal-axis twist friction.
    pub enable_twist_friction: bool,
    /// Enable start-of-step resting normal-ward gravity cancellation to stop bounce gain.
    pub enable_resting_gravity_cancellation: bool,
    /// Solve constraint batches ordered by greedy conflict-free graph colors.
    pub enable_graph_coloring: bool,
    /// Lower bound on `sub_dt / prev_sub_dt` warm-start impulse scaling.
    pub min_dt_ratio_clamp: f32,
    /// Upper bound on `sub_dt / prev_sub_dt` warm-start impulse scaling.
    pub max_dt_ratio_clamp: f32,
}

impl Default for XpbdSolverConfig {
    #[inline]
    fn default() -> Self {
        Self {
            prev_sub_dt: 0.0,
            enable_twist_friction: true,
            enable_resting_gravity_cancellation: true,
            enable_graph_coloring: true,
            min_dt_ratio_clamp: 0.25,
            max_dt_ratio_clamp: 2.0,
        }
    }
}

/// Zero-heap $O(N)$ Union-Find simulation island builder (`HotZeroHeap`).
///
/// Enforces the invariant that `Static` and `Kinematic` bodies **never** bridge islands
/// between separate dynamic clusters.
#[derive(Clone, Debug)]
pub struct SimIslandBuilder<const MAX_BODIES: usize = MAX_WORLD_BODIES> {
    pub parent: [u32; MAX_BODIES],
    pub rank: [u8; MAX_BODIES],
    pub island_ids: [u32; MAX_BODIES],
    pub body_count: usize,
    pub island_count: usize,
}

impl<const MAX_BODIES: usize> Default for SimIslandBuilder<MAX_BODIES> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const MAX_BODIES: usize> SimIslandBuilder<MAX_BODIES> {
    /// Initializes an empty `SimIslandBuilder`.
    pub fn new() -> Self {
        let mut parent = [0u32; MAX_BODIES];
        let mut i = 0usize;
        while i < MAX_BODIES {
            parent[i] = i as u32;
            i += 1;
        }
        Self {
            parent,
            rank: [0u8; MAX_BODIES],
            island_ids: [u32::MAX; MAX_BODIES],
            body_count: 0,
            island_count: 0,
        }
    }

    /// Resets DSU state for `body_count` bodies with zero heap allocations.
    pub fn reset(&mut self, body_count: usize) {
        let n = body_count.min(MAX_BODIES);
        self.body_count = n;
        self.island_count = 0;
        let mut i = 0usize;
        while i < n {
            self.parent[i] = i as u32;
            self.rank[i] = 0;
            self.island_ids[i] = u32::MAX;
            i += 1;
        }
    }

    /// Iterative find with path halving/compression.
    #[inline]
    pub fn find(&mut self, x: usize) -> usize {
        if x >= self.body_count {
            return x;
        }
        let mut root = x;
        while (self.parent[root] as usize) != root {
            root = self.parent[root] as usize;
        }
        let mut cur = x;
        while cur != root {
            let next = self.parent[cur] as usize;
            self.parent[cur] = root as u32;
            cur = next;
        }
        root
    }

    /// Unions `a` and `b` ONLY if both are `RigidBodyType3D::Dynamic`.
    /// Shared static floors or kinematic obstacles never merge separate dynamic islands.
    #[inline]
    pub fn union_bodies(&mut self, bodies: &[RigidBody3D], a: usize, b: usize) -> bool {
        if a >= self.body_count
            || b >= self.body_count
            || a >= bodies.len()
            || b >= bodies.len()
            || a == b
        {
            return false;
        }
        if bodies[a].body_type != RigidBodyType3D::Dynamic
            || bodies[b].body_type != RigidBodyType3D::Dynamic
        {
            return false;
        }
        let ra = self.find(a);
        let rb = self.find(b);
        if ra == rb {
            return false;
        }
        if self.rank[ra] < self.rank[rb] {
            self.parent[ra] = rb as u32;
        } else if self.rank[ra] > self.rank[rb] {
            self.parent[rb] = ra as u32;
        } else {
            self.parent[rb] = ra as u32;
            self.rank[ra] = self.rank[ra].saturating_add(1);
        }
        true
    }

    /// Assigns compact island IDs (`0..island_count`) to all `Dynamic` bodies and returns `island_count`.
    /// Static and kinematic bodies receive `u32::MAX`.
    pub fn finalize(&mut self, bodies: &[RigidBody3D]) -> usize {
        let mut root_map = [u32::MAX; MAX_BODIES];
        let n = self.body_count.min(bodies.len());
        let mut count = 0usize;
        let mut i = 0usize;
        while i < n {
            if bodies[i].body_type == RigidBodyType3D::Dynamic {
                let r = self.find(i);
                if root_map[r] == u32::MAX {
                    root_map[r] = count as u32;
                    count += 1;
                }
                self.island_ids[i] = root_map[r];
            } else {
                self.island_ids[i] = u32::MAX;
            }
            i += 1;
        }
        self.island_count = count;
        count
    }

    /// Rebuilds islands in one pass from active contact manifolds and joints.
    pub fn build_from_contacts(
        &mut self,
        bodies: &[RigidBody3D],
        manifolds: &[ContactManifold3D],
        joints: &[MotorJoint3D],
    ) -> usize {
        self.reset(bodies.len());
        let mut mi = 0usize;
        while mi < manifolds.len() {
            let m = &manifolds[mi];
            if m.point_count > 0 {
                let _ = self.union_bodies(bodies, m.body_a as usize, m.body_b as usize);
            }
            mi += 1;
        }
        let mut ji = 0usize;
        while ji < joints.len() {
            let (a, b) = match joints[ji] {
                MotorJoint3D::Ball(ref j) => (j.body_a as usize, j.body_b as usize),
                MotorJoint3D::Revolute(ref j) => (j.body_a as usize, j.body_b as usize),
                MotorJoint3D::Fixed(ref j) => (j.body_a as usize, j.body_b as usize),
                MotorJoint3D::SpringSuspension(ref j) => (j.body_a as usize, j.body_b as usize),
            };
            let _ = self.union_bodies(bodies, a, b);
            ji += 1;
        }
        self.finalize(bodies)
    }
}

/// Zero-heap Union-Find simulation island builder operating over caller-supplied slices.
pub fn build_islands_zero_heap(
    bodies: &[RigidBody3D],
    edges: &[(u32, u32)],
    parent: &mut [u32],
    rank: &mut [u8],
    out_island_ids: &mut [u32],
) -> usize {
    let n = bodies
        .len()
        .min(parent.len())
        .min(rank.len())
        .min(out_island_ids.len());
    let mut i = 0usize;
    while i < n {
        parent[i] = i as u32;
        rank[i] = 0;
        out_island_ids[i] = u32::MAX;
        i += 1;
    }

    let find = |p: &mut [u32], x: usize| -> usize {
        let mut root = x;
        while (p[root] as usize) != root {
            root = p[root] as usize;
        }
        let mut cur = x;
        while cur != root {
            let next = p[cur] as usize;
            p[cur] = root as u32;
            cur = next;
        }
        root
    };

    let mut ei = 0usize;
    while ei < edges.len() {
        let (ia, ib) = (edges[ei].0 as usize, edges[ei].1 as usize);
        ei += 1;
        if ia < n
            && ib < n
            && ia != ib
            && bodies[ia].body_type == RigidBodyType3D::Dynamic
            && bodies[ib].body_type == RigidBodyType3D::Dynamic
        {
            let ra = find(parent, ia);
            let rb = find(parent, ib);
            if ra != rb {
                if rank[ra] < rank[rb] {
                    parent[ra] = rb as u32;
                } else if rank[ra] > rank[rb] {
                    parent[rb] = ra as u32;
                } else {
                    parent[rb] = ra as u32;
                    rank[ra] = rank[ra].saturating_add(1);
                }
            }
        }
    }

    // Reuse `rank`? No, map root -> island id in `out_island_ids` two-pass cleanly without extra alloc.
    let mut count = 0usize;
    let mut ri = 0usize;
    while ri < n {
        if bodies[ri].body_type == RigidBodyType3D::Dynamic {
            let root = find(parent, ri);
            if out_island_ids[root] == u32::MAX {
                out_island_ids[root] = count as u32;
                count += 1;
            }
            out_island_ids[ri] = out_island_ids[root];
        }
        ri += 1;
    }
    count
}

/// Zero-heap greedy constraint graph coloring (`HotZeroHeap`) grouping constraints into
/// independent color batches so no conflicting body appears twice in any single color batch.
#[derive(Clone, Debug)]
pub struct ConstraintColoring<
    const MAX_CONSTRAINTS: usize = MAX_TRACKED_MANIFOLDS,
    const MAX_BODIES: usize = MAX_WORLD_BODIES,
    const MAX_COLORS: usize = 32,
> {
    pub colors: [u8; MAX_CONSTRAINTS],
    pub ordered_indices: [u16; MAX_CONSTRAINTS],
    pub color_offsets: [u16; 33],
    pub color_count: usize,
    pub constraint_count: usize,
}

impl<const MAX_CONSTRAINTS: usize, const MAX_BODIES: usize, const MAX_COLORS: usize> Default
    for ConstraintColoring<MAX_CONSTRAINTS, MAX_BODIES, MAX_COLORS>
{
    fn default() -> Self {
        Self::new()
    }
}

impl<const MAX_CONSTRAINTS: usize, const MAX_BODIES: usize, const MAX_COLORS: usize>
    ConstraintColoring<MAX_CONSTRAINTS, MAX_BODIES, MAX_COLORS>
{
    pub fn new() -> Self {
        Self {
            colors: [0u8; MAX_CONSTRAINTS],
            ordered_indices: [0u16; MAX_CONSTRAINTS],
            color_offsets: [0u16; 33],
            color_count: 0,
            constraint_count: 0,
        }
    }

    /// Assigns conflict-free colors over arbitrary body pairs `(a, b)` ensuring **zero** shared
    /// body IDs within any single color batch.
    pub fn color_pairs(&mut self, edges: &[(u32, u32)]) -> usize {
        self.color_internal(edges, None)
    }

    /// Assigns conflict-free colors over active [`ContactManifold3D`]s ensuring no `Dynamic` body
    /// appears twice in the same color batch.
    pub fn color_manifolds_dynamic(
        &mut self,
        manifolds: &[ContactManifold3D],
        bodies: &[RigidBody3D],
    ) -> usize {
        let mut pairs = [(0u32, 0u32); MAX_CONSTRAINTS];
        let count = manifolds.len().min(MAX_CONSTRAINTS);
        let mut i = 0usize;
        while i < count {
            pairs[i] = (manifolds[i].body_a, manifolds[i].body_b);
            i += 1;
        }
        self.color_internal(&pairs[..count], Some(bodies))
    }

    fn color_internal(&mut self, edges: &[(u32, u32)], bodies: Option<&[RigidBody3D]>) -> usize {
        let n_cons = edges.len().min(MAX_CONSTRAINTS);
        self.constraint_count = n_cons;
        if n_cons == 0 {
            self.color_count = 0;
            self.color_offsets = [0u16; 33];
            return 0;
        }
        let max_c = MAX_COLORS.min(32).max(1);
        let mut body_masks = [0u32; MAX_BODIES];
        let mut counts = [0u16; 32];
        let mut max_used_color = 0usize;

        let mut ci = 0usize;
        while ci < n_cons {
            let (ia, ib) = (edges[ci].0 as usize, edges[ci].1 as usize);
            let conf_a = bodies
                .map(|bs| ia < bs.len() && bs[ia].body_type == RigidBodyType3D::Dynamic)
                .unwrap_or(true)
                && ia < MAX_BODIES;
            let conf_b = bodies
                .map(|bs| ib < bs.len() && bs[ib].body_type == RigidBodyType3D::Dynamic)
                .unwrap_or(true)
                && ib < MAX_BODIES;

            let used = (if conf_a { body_masks[ia] } else { 0 })
                | (if conf_b { body_masks[ib] } else { 0 });

            let mut chosen = max_c - 1;
            let mut c = 0usize;
            while c < max_c {
                if (used & (1u32 << c)) == 0 {
                    chosen = c;
                    break;
                }
                c += 1;
            }
            if conf_a {
                body_masks[ia] |= 1u32 << chosen;
            }
            if conf_b {
                body_masks[ib] |= 1u32 << chosen;
            }
            self.colors[ci] = chosen as u8;
            counts[chosen] = counts[chosen].saturating_add(1);
            if chosen > max_used_color {
                max_used_color = chosen;
            }
            ci += 1;
        }

        let num_colors = max_used_color + 1;
        self.color_count = num_colors;
        self.color_offsets = [0u16; 33];
        let mut run = 0u16;
        let mut c = 0usize;
        while c < num_colors {
            self.color_offsets[c] = run;
            run = run.saturating_add(counts[c]);
            c += 1;
        }
        self.color_offsets[num_colors] = run;

        let mut write_pos = self.color_offsets;
        ci = 0;
        while ci < n_cons {
            let col = self.colors[ci] as usize;
            let pos = write_pos[col] as usize;
            if pos < MAX_CONSTRAINTS {
                self.ordered_indices[pos] = ci as u16;
                write_pos[col] += 1;
            }
            ci += 1;
        }

        num_colors
    }

    /// Returns the constraint indices assigned to `color` (`0..self.color_count`).
    #[inline]
    pub fn batch(&self, color: usize) -> &[u16] {
        if color >= self.color_count {
            return &[];
        }
        let s = self.color_offsets[color] as usize;
        let e = self.color_offsets[color + 1] as usize;
        &self.ordered_indices[s..e]
    }
}

/// Kinematic / dynamic simulation class of a 3D rigid body.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum RigidBodyType3D {
    /// Simulated under forces, gravity, contacts, and joint constraints.
    #[default]
    Dynamic = 0,
    /// Infinite-mass immovable world collider.
    Static = 1,
    /// Driven by target PGA `Motor` positions (e.g. moving platforms or animated kinematic bones).
    KinematicPosition = 2,
    /// Driven by prescribed linear/angular velocities with infinite mass.
    KinematicVelocity = 3,
}

/// 3D rigid body with PGA [`Motor`] pose and physical properties (`HotZeroHeap`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RigidBody3D {
    pub body_type: RigidBodyType3D,
    /// Current world-space PGA [`Motor`] pose.
    pub pose: Motor,
    /// Previous substep world-space PGA [`Motor`] pose (for XPBD velocity update).
    pub prev_pose: Motor,
    /// World-space linear velocity `[vx, vy, vz]` in m/s.
    pub linear_velocity: [f32; 3],
    /// World-space angular velocity `[wx, wy, wz]` in rad/s.
    pub angular_velocity: [f32; 3],
    /// Inverse mass $1 / m$ in $\text{kg}^{-1}$ (`0.0` for `Static` / `Kinematic`).
    pub inv_mass: f32,
    /// Principal local inverse inertia diagonal $[I_{xx}^{-1}, I_{yy}^{-1}, I_{zz}^{-1}]$.
    pub inv_inertia_local: [f32; 3],
    /// Coefficient of restitution $e \in [0.0, 1.0]$.
    pub restitution: f32,
    /// Coefficient of Coulomb friction $\mu \in [0.0, 2.0]$.
    pub friction: f32,
    /// Accumulated external force `[fx, fy, fz]` (Newtons) cleared at the end of each step.
    pub external_force: [f32; 3],
    /// Accumulated external torque `[tx, ty, tz]` (N·m) cleared at the end of each step.
    pub external_torque: [f32; 3],
    /// Associated 3D collision shape.
    pub collider_shape: ColliderShape3D,
    /// True if the body has fallen below the kinetic energy sleep threshold.
    pub is_sleeping: bool,
    /// Seconds spent below the sleep velocity threshold.
    pub sleep_timer: f32,
}

impl Default for RigidBody3D {
    fn default() -> Self {
        Self::new_dynamic(
            Motor::identity(),
            1.0,
            ColliderShape3D::Sphere { radius: 0.5 },
        )
    }
}

impl RigidBody3D {
    /// Creates a dynamic 3D rigid body with automatic box/sphere inertia estimation.
    pub fn new_dynamic(pose: Motor, mass_kg: f32, collider_shape: ColliderShape3D) -> Self {
        let inv_mass = if mass_kg > 1e-6 { 1.0 / mass_kg } else { 0.0 };
        let inv_inertia_local = collider_shape.estimate_inv_inertia_local(mass_kg);
        Self {
            body_type: RigidBodyType3D::Dynamic,
            pose,
            prev_pose: pose,
            linear_velocity: [0.0; 3],
            angular_velocity: [0.0; 3],
            inv_mass,
            inv_inertia_local,
            restitution: 0.25,
            friction: 0.60,
            external_force: [0.0; 3],
            external_torque: [0.0; 3],
            collider_shape,
            is_sleeping: false,
            sleep_timer: 0.0,
        }
    }

    /// Creates a static immovable 3D collider body.
    pub fn new_static(pose: Motor, collider_shape: ColliderShape3D) -> Self {
        Self {
            body_type: RigidBodyType3D::Static,
            pose,
            prev_pose: pose,
            linear_velocity: [0.0; 3],
            angular_velocity: [0.0; 3],
            inv_mass: 0.0,
            inv_inertia_local: [0.0; 3],
            restitution: 0.25,
            friction: 0.70,
            external_force: [0.0; 3],
            external_torque: [0.0; 3],
            collider_shape,
            is_sleeping: true,
            sleep_timer: 10.0,
        }
    }

    /// Effective inverse mass (`0.0` if non-dynamic).
    #[inline]
    pub fn effective_inv_mass(&self) -> f32 {
        if self.body_type == RigidBodyType3D::Dynamic {
            self.inv_mass
        } else {
            0.0
        }
    }

    /// Normalized orientation quaternion `[w, x, y, z]` extracted from `self.pose`.
    #[inline]
    pub fn orientation_quat(&self) -> [f32; 4] {
        quat_normalize(blade4_to_quat(self.pose.r))
    }

    /// World-space $3 \times 3$ rotation matrix $\mathbf{R}$ derived from `self.pose`.
    #[inline]
    pub fn rotation_matrix(&self) -> [[f32; 3]; 3] {
        let [w, x, y, z] = self.orientation_quat();
        let (xx, yy, zz) = (x * x, y * y, z * z);
        let (xy, xz, yz) = (x * y, x * z, y * z);
        let (wx, wy, wz) = (w * x, w * y, w * z);
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ]
    }

    /// World-space inverse inertia tensor $\mathbf{I}_w^{-1} = \mathbf{R}\,\mathbf{I}_{\text{local}}^{-1}\,\mathbf{R}^\top$
    /// (`0` matrix for non-dynamic bodies).
    #[inline]
    pub fn effective_inv_inertia_world(&self) -> [[f32; 3]; 3] {
        if self.body_type != RigidBodyType3D::Dynamic || self.inv_mass <= 0.0 {
            return [[0.0; 3]; 3];
        }
        let r = self.rotation_matrix();
        let d = self.inv_inertia_local;
        let mut out = [[0.0f32; 3]; 3];
        let mut i = 0usize;
        while i < 3 {
            let mut j = 0usize;
            while j < 3 {
                out[i][j] =
                    r[i][0] * d[0] * r[j][0] + r[i][1] * d[1] * r[j][1] + r[i][2] * d[2] * r[j][2];
                j += 1;
            }
            i += 1;
        }
        out
    }

    /// Generalized inverse mass $w = m^{-1} + (\mathbf{r} \times \mathbf{n})^\top \mathbf{I}_w^{-1} (\mathbf{r} \times \mathbf{n})$
    /// for a constraint acting along unit direction `dir` at lever arm `r_world`.
    #[inline]
    pub fn generalized_inv_mass(&self, r_world: [f32; 3], dir: [f32; 3]) -> f32 {
        if self.body_type != RigidBodyType3D::Dynamic || self.inv_mass <= 0.0 {
            return 0.0;
        }
        let r_cross_n = cross3(r_world, dir);
        let inv_i_w = self.effective_inv_inertia_world();
        let i_rn = mat3_vec(inv_i_w, r_cross_n);
        self.inv_mass + dot3(r_cross_n, i_rn)
    }

    /// Applies an instantaneous world-space linear impulse $\mathbf{J}$ (N·s) at the center of mass.
    #[inline]
    pub fn apply_linear_impulse(&mut self, impulse: [f32; 3]) {
        let im = self.effective_inv_mass();
        if im > 0.0 {
            self.is_sleeping = false;
            self.sleep_timer = 0.0;
            self.linear_velocity[0] += impulse[0] * im;
            self.linear_velocity[1] += impulse[1] * im;
            self.linear_velocity[2] += impulse[2] * im;
        }
    }

    /// Applies an instantaneous world-space impulse $\mathbf{J}$ at `world_point`, generating both
    /// linear and angular velocity changes via $\mathbf{I}_w^{-1}$.
    #[inline]
    pub fn apply_impulse_at_point(&mut self, impulse: [f32; 3], world_point: [f32; 3]) {
        if self.body_type != RigidBodyType3D::Dynamic || self.inv_mass <= 0.0 {
            return;
        }
        let com = self.pose.translation();
        let r = [
            world_point[0] - com[0],
            world_point[1] - com[1],
            world_point[2] - com[2],
        ];
        self.is_sleeping = false;
        self.sleep_timer = 0.0;
        self.apply_impulse_at_rel_pos(impulse, r, true);
    }

    #[inline]
    pub(crate) fn apply_impulse_at_rel_pos(
        &mut self,
        impulse: [f32; 3],
        r_world: [f32; 3],
        wake_on_tiny: bool,
    ) {
        if self.body_type != RigidBodyType3D::Dynamic || self.inv_mass <= 0.0 {
            return;
        }
        if wake_on_tiny || dot3(impulse, impulse) > 1e-8 {
            self.is_sleeping = false;
            self.sleep_timer = 0.0;
        }
        self.linear_velocity[0] += impulse[0] * self.inv_mass;
        self.linear_velocity[1] += impulse[1] * self.inv_mass;
        self.linear_velocity[2] += impulse[2] * self.inv_mass;
        let tau = cross3(r_world, impulse);
        let dw = mat3_vec(self.effective_inv_inertia_world(), tau);
        self.angular_velocity[0] += dw[0];
        self.angular_velocity[1] += dw[1];
        self.angular_velocity[2] += dw[2];
    }

    #[inline]
    pub(crate) fn apply_angular_impulse_world(&mut self, tau_impulse: [f32; 3]) {
        if self.body_type != RigidBodyType3D::Dynamic || self.inv_mass <= 0.0 {
            return;
        }
        if dot3(tau_impulse, tau_impulse) > 1e-10 {
            self.is_sleeping = false;
            self.sleep_timer = 0.0;
        }
        let dw = mat3_vec(self.effective_inv_inertia_world(), tau_impulse);
        self.angular_velocity[0] += dw[0];
        self.angular_velocity[1] += dw[1];
        self.angular_velocity[2] += dw[2];
    }

    /// Applies an XPBD 6-DOF positional impulse $\Delta \mathbf{p}$ at lever arm `r_world`,
    /// translating COM by $m^{-1}\Delta\mathbf{p}$ and updating orientation via
    /// $\Delta\mathbf{q} = \frac{1}{2}[0, \mathbf{I}_w^{-1}(\mathbf{r} \times \Delta\mathbf{p})] \otimes \mathbf{q}$.
    #[inline]
    pub(crate) fn apply_positional_impulse(&mut self, delta_p: [f32; 3], r_world: [f32; 3]) {
        if self.body_type != RigidBodyType3D::Dynamic || self.inv_mass <= 0.0 {
            return;
        }
        let t = self.pose.translation();
        let next_t = [
            t[0] + delta_p[0] * self.inv_mass,
            t[1] + delta_p[1] * self.inv_mass,
            t[2] + delta_p[2] * self.inv_mass,
        ];
        let tau = cross3(r_world, delta_p);
        let d_theta = mat3_vec(self.effective_inv_inertia_world(), tau);
        let q = self.orientation_quat();
        let dq = quat_mul(
            [0.0, 0.5 * d_theta[0], 0.5 * d_theta[1], 0.5 * d_theta[2]],
            q,
        );
        let q_next = quat_normalize([q[0] + dq[0], q[1] + dq[1], q[2] + dq[2], q[3] + dq[3]]);
        self.pose = motor_from_quat_translation(q_next, next_t);
    }

    /// Applies an XPBD pure angular positional correction $\Delta\boldsymbol{\tau}$ in world space.
    #[inline]
    pub(crate) fn apply_angular_positional_impulse(&mut self, delta_tau: [f32; 3]) {
        if self.body_type != RigidBodyType3D::Dynamic || self.inv_mass <= 0.0 {
            return;
        }
        let t = self.pose.translation();
        let d_theta = mat3_vec(self.effective_inv_inertia_world(), delta_tau);
        let q = self.orientation_quat();
        let dq = quat_mul(
            [0.0, 0.5 * d_theta[0], 0.5 * d_theta[1], 0.5 * d_theta[2]],
            q,
        );
        let q_next = quat_normalize([q[0] + dq[0], q[1] + dq[1], q[2] + dq[2], q[3] + dq[3]]);
        self.pose = motor_from_quat_translation(q_next, t);
    }

    /// Integrates translation and world-space angular velocity into the PGA [`Motor`] pose over `dt`.
    #[inline]
    pub fn integrate_pose(&mut self, dt: f32) {
        self.prev_pose = self.pose;
        let t = self.pose.translation();
        let next_t = [
            t[0] + self.linear_velocity[0] * dt,
            t[1] + self.linear_velocity[1] * dt,
            t[2] + self.linear_velocity[2] * dt,
        ];

        let mut q = self.orientation_quat();
        let w_len = len3(self.angular_velocity);
        if w_len > 1e-6 {
            let half = 0.5 * w_len * dt;
            let s = half.sin() / w_len;
            let dq = [
                half.cos(),
                self.angular_velocity[0] * s,
                self.angular_velocity[1] * s,
                self.angular_velocity[2] * s,
            ];
            q = quat_normalize(quat_mul(dq, q));
        }
        self.pose = motor_from_quat_translation(q, next_t);
    }

    /// Shifts the rigid body's world position by `delta` using a PGA translation motor.
    #[inline]
    pub fn translate_world(&mut self, delta: [f32; 3]) {
        let t = self.pose.translation();
        let next_t = [t[0] + delta[0], t[1] + delta[1], t[2] + delta[2]];
        self.pose = motor_from_quat_translation(self.orientation_quat(), next_t);
    }
}

/// Steps a slice of [`RigidBody3D`] bodies, contact manifolds, and [`MotorJoint3D`] constraints
/// by one fixed timestep `dt` (typically $1/64 = 0.015625\text{ s}$) using `substeps` XPBD iterations.
pub fn step_xpbd_world<const MAX_LEAVES: usize>(
    bodies: &mut [RigidBody3D],
    joints: &mut [MotorJoint3D],
    manifolds: &mut [ContactManifold3D],
    manifold_count: &mut usize,
    bvh: &mut BroadphaseBvh<MAX_LEAVES>,
    gravity: [f32; 3],
    dt: f32,
    substeps: usize,
) {
    let mut default_cfg = XpbdSolverConfig::default();
    let _ = step_xpbd_world_configured(
        bodies,
        joints,
        manifolds,
        manifold_count,
        bvh,
        gravity,
        dt,
        substeps,
        &mut default_cfg,
    );
}

/// Configured 6-DOF XPBD step featuring:
/// - Warm-start $\Delta t$-ratio impulse clamping (`prev_sub_dt`),
/// - Start-of-step resting normal-ward gravity cancellation on stably supported manifolds,
/// - Conflict-free greedy [`ConstraintColoring`] batches,
/// - 3-DOF averaged-manifold centroid tangent + normal-axis twist friction (`twist_impulse`),
/// - Static/kinematic non-merging [`SimIslandBuilder`] island count telemetry.
///
/// Returns `(island_count, color_count)`.
#[allow(clippy::too_many_arguments)]
pub fn step_xpbd_world_configured<const MAX_LEAVES: usize>(
    bodies: &mut [RigidBody3D],
    joints: &mut [MotorJoint3D],
    manifolds: &mut [ContactManifold3D],
    manifold_count: &mut usize,
    bvh: &mut BroadphaseBvh<MAX_LEAVES>,
    gravity: [f32; 3],
    dt: f32,
    substeps: usize,
    config: &mut XpbdSolverConfig,
) -> (usize, usize) {
    step_xpbd_world_with_trimesh(
        bodies,
        joints,
        manifolds,
        manifold_count,
        bvh,
        None,
        gravity,
        dt,
        substeps,
        config,
    )
}

/// Configured 6-DOF XPBD step coupling dynamic bodies against an optional static world
/// [`StaticTriMeshBvh`] (`QuadBvh64` + `TriangleBlockSoA4`) alongside `BroadphaseBvh`.
///
/// Returns `(island_count, color_count)`.
#[allow(clippy::too_many_arguments)]
pub fn step_xpbd_world_with_trimesh<const MAX_LEAVES: usize>(
    bodies: &mut [RigidBody3D],
    joints: &mut [MotorJoint3D],
    manifolds: &mut [ContactManifold3D],
    manifold_count: &mut usize,
    bvh: &mut BroadphaseBvh<MAX_LEAVES>,
    static_mesh: Option<&StaticTriMeshBvh<'_>>,
    gravity: [f32; 3],
    dt: f32,
    substeps: usize,
    config: &mut XpbdSolverConfig,
) -> (usize, usize) {
    let n_bodies = bodies.len().min(MAX_LEAVES).min(MAX_WORLD_BODIES);
    if n_bodies == 0 || !dt.is_finite() || dt <= 0.0 {
        return (0, 0);
    }
    let steps = substeps.max(1);
    let sub_dt = (dt / (steps as f32)).max(1e-5);
    let warm_dt_clamp = sub_dt.clamp(1e-4, 1.0 / 30.0);
    let dt_ratio = if config.prev_sub_dt > 1e-6 {
        (sub_dt / config.prev_sub_dt).clamp(
            config.min_dt_ratio_clamp.max(0.05),
            config.max_dt_ratio_clamp.max(1.0),
        )
    } else {
        1.0
    };

    // 1. Synchronize persistent BroadphaseBvh fat-AABB leaves in place (no full reset).
    let mut body_slot = [usize::MAX; MAX_LEAVES];
    let mut slot = 0usize;
    while slot < MAX_LEAVES {
        if bvh.leaves[slot].active {
            let cid = bvh.leaves[slot].collider_id as usize;
            if cid < n_bodies && body_slot[cid] == usize::MAX {
                body_slot[cid] = slot;
            } else {
                let _ = bvh.remove(slot);
            }
        }
        slot += 1;
    }
    let mut i = 0usize;
    while i < n_bodies {
        let aabb = bodies[i].collider_shape.world_aabb(&bodies[i].pose);
        if body_slot[i] != usize::MAX {
            let _ = bvh.update(body_slot[i], aabb);
        } else if let Some(new_slot) = bvh.insert(i as u32, aabb) {
            body_slot[i] = new_slot;
        }
        i += 1;
    }

    // 1b. Resting start-of-step normal-ward gravity cancellation on supported manifolds.
    let mut body_eff_gravity = [gravity; MAX_WORLD_BODIES];
    if config.enable_resting_gravity_cancellation {
        let cap = manifolds.len().min(MAX_TRACKED_MANIFOLDS);
        let old_count = (*manifold_count).min(cap);
        let mut best_oppose = [0.0f32; MAX_WORLD_BODIES];
        let mut best_support_n = [[0.0f32; 3]; MAX_WORLD_BODIES];

        let mut mi = 0usize;
        while mi < old_count {
            let m = &manifolds[mi];
            mi += 1;
            let a = m.body_a as usize;
            let b = m.body_b as usize;
            if a >= n_bodies || b >= n_bodies || m.point_count == 0 {
                continue;
            }
            let pt_len = m.point_count.min(MAX_MANIFOLD_POINTS);
            let mut sum_jn = 0.0f32;
            let mut centroid = [0.0f32; 3];
            let mut pi = 0usize;
            while pi < pt_len {
                let w = m.points[pi].normal_impulse.max(0.0);
                sum_jn += w;
                centroid[0] += m.points[pi].world_point[0] * w;
                centroid[1] += m.points[pi].world_point[1] * w;
                centroid[2] += m.points[pi].world_point[2] * w;
                pi += 1;
            }
            if sum_jn <= 1e-6 {
                continue;
            }
            let inv_w = 1.0 / sum_jn;
            centroid = [
                centroid[0] * inv_w,
                centroid[1] * inv_w,
                centroid[2] * inv_w,
            ];
            let mut patch_r = 0.0f32;
            pi = 0;
            while pi < pt_len {
                if m.points[pi].normal_impulse > 1e-6 {
                    let d = len3(sub3(m.points[pi].world_point, centroid));
                    if d > patch_r {
                        patch_r = d;
                    }
                }
                pi += 1;
            }

            let com_a = bodies[a].pose.translation();
            let com_b = bodies[b].pose.translation();
            let ra = sub3(centroid, com_a);
            let rb = sub3(centroid, com_b);
            let rv = relative_velocity_at(&bodies[a], ra, &bodies[b], rb);
            let rel_vn = dot3(rv, m.normal).abs();
            if rel_vn >= 0.08 {
                continue;
            }

            // Check both body endpoints: `normal` pushes A toward `-normal` and B toward `+normal`.
            for (idx, support_n, r_to_patch) in [
                (a, [-m.normal[0], -m.normal[1], -m.normal[2]], ra),
                (b, m.normal, rb),
            ] {
                if bodies[idx].body_type != RigidBodyType3D::Dynamic || bodies[idx].is_sleeping {
                    continue;
                }
                if len3(bodies[idx].angular_velocity) >= 0.25 {
                    continue;
                }
                let g_dot_n = dot3(gravity, support_n);
                if g_dot_n < -0.5 {
                    // Only cancel gravity when COM projects inside the contact support patch
                    // so overhanging bodies continue tipping naturally.
                    let r_n = dot3(r_to_patch, support_n);
                    let r_tan = [
                        r_to_patch[0] - support_n[0] * r_n,
                        r_to_patch[1] - support_n[1] * r_n,
                        r_to_patch[2] - support_n[2] * r_n,
                    ];
                    if len3(r_tan) <= patch_r + 0.03 {
                        let opp = -g_dot_n;
                        if opp > best_oppose[idx] {
                            best_oppose[idx] = opp;
                            best_support_n[idx] = support_n;
                        }
                    }
                }
            }
        }

        let mut bi = 0usize;
        while bi < n_bodies {
            if best_oppose[bi] > 0.0 {
                let sn = best_support_n[bi];
                let gn = dot3(gravity, sn);
                if gn < 0.0 {
                    body_eff_gravity[bi] = [
                        gravity[0] - sn[0] * gn,
                        gravity[1] - sn[1] * gn,
                        gravity[2] - sn[2] * gn,
                    ];
                }
            }
            bi += 1;
        }
    }

    let mut last_island_count = 0usize;
    let mut last_color_count = 0usize;

    // 2. Substep XPBD + 6-DOF Sequential Impulse loop.
    let mut s = 0usize;
    while s < steps {
        // 2a. Integrate external forces/torques + effective gravity and predict poses.
        let mut bi = 0usize;
        while bi < n_bodies {
            let b = &mut bodies[bi];
            if b.body_type == RigidBodyType3D::Dynamic && !b.is_sleeping {
                let im = b.inv_mass;
                let g_eff = if s == 0 {
                    body_eff_gravity[bi]
                } else {
                    gravity
                };
                b.linear_velocity[0] += (g_eff[0] + b.external_force[0] * im) * sub_dt;
                b.linear_velocity[1] += (g_eff[1] + b.external_force[1] * im) * sub_dt;
                b.linear_velocity[2] += (g_eff[2] + b.external_force[2] * im) * sub_dt;

                let alpha_w = mat3_vec(b.effective_inv_inertia_world(), b.external_torque);
                b.angular_velocity[0] += alpha_w[0] * sub_dt;
                b.angular_velocity[1] += alpha_w[1] * sub_dt;
                b.angular_velocity[2] += alpha_w[2] * sub_dt;

                b.integrate_pose(sub_dt);
                if body_slot[bi] != usize::MAX {
                    let _ = bvh.update(body_slot[bi], b.collider_shape.world_aabb(&b.pose));
                }
            } else if b.body_type == RigidBodyType3D::KinematicVelocity {
                b.integrate_pose(sub_dt);
                if body_slot[bi] != usize::MAX {
                    let _ = bvh.update(body_slot[bi], b.collider_shape.world_aabb(&b.pose));
                }
            }
            bi += 1;
        }

        // 2b. Broadphase + 4-point Narrowphase with persistent warm-start manifold matching.
        let mut pairs = [(0u32, 0u32); 256];
        let pair_count = bvh.collect_overlapping_pairs(&mut pairs);

        let cap = manifolds.len().min(MAX_TRACKED_MANIFOLDS);
        let old_count = (*manifold_count).min(cap);
        let mut matched = [false; MAX_TRACKED_MANIFOLDS];
        let mut append_idx = old_count;
        let mut overflow = [ContactManifold3D::default(); 64];
        let mut overflow_count = 0usize;

        let mut p_idx = 0usize;
        while p_idx < pair_count {
            let (ia, ib) = pairs[p_idx];
            p_idx += 1;
            let a = ia as usize;
            let b = ib as usize;
            if a >= n_bodies || b >= n_bodies || a == b {
                continue;
            }
            let w_a_lin = bodies[a].effective_inv_mass();
            let w_b_lin = bodies[b].effective_inv_mass();
            if w_a_lin + w_b_lin <= 0.0 {
                continue;
            }

            let existing_idx = find_manifold_index(&manifolds[..old_count], ia, ib);

            if bodies[a].is_sleeping && bodies[b].is_sleeping {
                if let Some(idx) = existing_idx {
                    matched[idx] = true;
                }
                continue;
            }

            if let Some(np) = compute_narrowphase_manifold(
                &bodies[a].collider_shape,
                &bodies[a].pose,
                &bodies[b].collider_shape,
                &bodies[b].pose,
            ) {
                let speed_a = dot3(bodies[a].linear_velocity, bodies[a].linear_velocity)
                    + dot3(bodies[a].angular_velocity, bodies[a].angular_velocity);
                let speed_b = dot3(bodies[b].linear_velocity, bodies[b].linear_velocity)
                    + dot3(bodies[b].angular_velocity, bodies[b].angular_velocity);
                let max_pen = np
                    .points
                    .iter()
                    .take(np.point_count)
                    .fold(0.0f32, |acc, p| acc.max(p.penetration));

                if bodies[a].body_type == RigidBodyType3D::Dynamic
                    && bodies[a].is_sleeping
                    && (!bodies[b].is_sleeping && (speed_b > 0.01 || max_pen > 0.002))
                {
                    bodies[a].is_sleeping = false;
                    bodies[a].sleep_timer = 0.0;
                }
                if bodies[b].body_type == RigidBodyType3D::Dynamic
                    && bodies[b].is_sleeping
                    && (!bodies[a].is_sleeping && (speed_a > 0.01 || max_pen > 0.002))
                {
                    bodies[b].is_sleeping = false;
                    bodies[b].sleep_timer = 0.0;
                }

                let mut updated = ContactManifold3D::new(ia, ib, np.normal);
                let inv_pose_a = bodies[a].pose.reverse();
                let inv_pose_b = bodies[b].pose.reverse();

                let mut used_old = [false; MAX_MANIFOLD_POINTS];
                let old_m_opt = existing_idx.map(|idx| manifolds[idx]);
                let (normal_aligned, old_swapped) = if let Some(ref om) = old_m_opt {
                    let swapped = om.body_a == ib && om.body_b == ia;
                    let align = if swapped {
                        -dot3(om.normal, np.normal)
                    } else {
                        dot3(om.normal, np.normal)
                    };
                    (align > 0.8, swapped)
                } else {
                    (false, false)
                };

                if let Some(ref om) = old_m_opt {
                    if normal_aligned {
                        let sign = if old_swapped { -1.0 } else { 1.0 };
                        updated.centroid_tangent_impulse = [
                            om.centroid_tangent_impulse[0] * sign,
                            om.centroid_tangent_impulse[1] * sign,
                        ];
                        updated.twist_impulse = om.twist_impulse * sign;
                    }
                }

                let mut k = 0usize;
                let n_pts = np.point_count.min(MAX_MANIFOLD_POINTS);
                while k < n_pts {
                    let c = np.points[k];
                    let la = inv_pose_a.transform_point(c.point_a);
                    let lb = inv_pose_b.transform_point(c.point_b);
                    let wp = midpoint3(c.point_a, c.point_b);

                    let mut warm_n = 0.0f32;
                    let mut warm_t = [0.0f32; 2];

                    if let Some(ref om) = old_m_opt {
                        if normal_aligned {
                            let old_pts = om.point_count.min(MAX_MANIFOLD_POINTS);
                            let mut best_oi = usize::MAX;
                            let mut best_d2 = PERSISTENT_CONTACT_THRESHOLD_SQ;
                            let mut oi = 0usize;
                            while oi < old_pts {
                                if !used_old[oi] {
                                    let op = om.points[oi];
                                    let old_la = if old_swapped { op.local_b } else { op.local_a };
                                    let old_wa = bodies[a].pose.transform_point(old_la);
                                    let d2_a = len_sq3(sub3(old_wa, c.point_a));
                                    let d2_w = len_sq3(sub3(op.world_point, wp));
                                    let d2 = d2_a.min(d2_w);
                                    let feat_hit =
                                        c.feature_id != 0 && op.feature_id == c.feature_id;
                                    if d2 <= best_d2
                                        || (feat_hit && d2 <= PERSISTENT_CONTACT_THRESHOLD_SQ * 4.0)
                                    {
                                        best_d2 = d2;
                                        best_oi = oi;
                                    }
                                }
                                oi += 1;
                            }
                            if best_oi != usize::MAX {
                                used_old[best_oi] = true;
                                warm_n = om.points[best_oi].normal_impulse.max(0.0);
                                warm_t = if old_swapped {
                                    [
                                        -om.points[best_oi].tangent_impulse[0],
                                        -om.points[best_oi].tangent_impulse[1],
                                    ]
                                } else {
                                    om.points[best_oi].tangent_impulse
                                };
                            }
                        }
                    }

                    updated.points[k] = ContactPoint3D {
                        local_a: la,
                        local_b: lb,
                        world_point: wp,
                        penetration: c.penetration,
                        normal_impulse: warm_n,
                        tangent_impulse: warm_t,
                        feature_id: c.feature_id,
                    };
                    k += 1;
                }
                updated.point_count = n_pts;

                if let Some(idx) = existing_idx {
                    manifolds[idx] = updated;
                    matched[idx] = true;
                } else if append_idx < cap {
                    manifolds[append_idx] = updated;
                    matched[append_idx] = true;
                    append_idx += 1;
                } else if overflow_count < overflow.len() {
                    overflow[overflow_count] = updated;
                    overflow_count += 1;
                }
            }
        }

        // Compact unmatched (separated) manifolds while preserving matched ones in place.
        let mut active_m = 0usize;
        let mut scan = 0usize;
        while scan < append_idx {
            if matched[scan] {
                if active_m != scan {
                    manifolds[active_m] = manifolds[scan];
                }
                active_m += 1;
            }
            scan += 1;
        }
        let mut ov = 0usize;
        while ov < overflow_count && active_m < manifolds.len() {
            manifolds[active_m] = overflow[ov];
            active_m += 1;
            ov += 1;
        }
        *manifold_count = active_m;

        // Build islands and greedy conflict-free graph coloring over active manifolds.
        let solve_count = active_m.min(MAX_TRACKED_MANIFOLDS);
        let mut coloring = ConstraintColoring::<MAX_TRACKED_MANIFOLDS, MAX_WORLD_BODIES, 32>::new();
        if config.enable_graph_coloring && solve_count > 0 {
            last_color_count =
                coloring.color_manifolds_dynamic(&manifolds[..solve_count], &bodies[..n_bodies]);
        } else {
            last_color_count = usize::from(solve_count > 0);
        }
        if s + 1 == steps {
            let mut islands = SimIslandBuilder::<MAX_WORLD_BODIES>::new();
            last_island_count =
                islands.build_from_contacts(&bodies[..n_bodies], &manifolds[..solve_count], joints);
        }

        // 2b-i. Warm-start persisted impulses (with delta-time ratio & Coulomb clamping) + cache restitution bias.
        let mut restitution_bias = [[0.0f32; MAX_MANIFOLD_POINTS]; MAX_TRACKED_MANIFOLDS];
        let warm_scale = (if s == 0 { 0.85 } else { 0.95 }) * (if s == 0 { dt_ratio } else { 1.0 });

        let mut mi = 0usize;
        while mi < solve_count {
            let m = &mut manifolds[mi];
            let a = m.body_a as usize;
            let b = m.body_b as usize;
            let n = m.normal;
            let (t1, t2) = tangent_basis(n);
            let mu = 0.5 * (bodies[a].friction + bodies[b].friction);
            let rest = 0.5 * (bodies[a].restitution + bodies[b].restitution);

            let inv_ma = bodies[a].effective_inv_mass();
            let inv_mb = bodies[b].effective_inv_mass();
            let inv_ia = bodies[a].effective_inv_inertia_world();
            let inv_ib = bodies[b].effective_inv_inertia_world();
            let com_a = bodies[a].pose.translation();
            let com_b = bodies[b].pose.translation();

            let pt_len = m.point_count.min(MAX_MANIFOLD_POINTS);
            let mut sum_jn = 0.0f32;
            let mut centroid = [0.0f32; 3];
            let mut wps = [[0.0f32; 3]; MAX_MANIFOLD_POINTS];
            let mut jns = [0.0f32; MAX_MANIFOLD_POINTS];

            let mut pi = 0usize;
            while pi < pt_len {
                let pt = &mut m.points[pi];
                let pa = bodies[a].pose.transform_point(pt.local_a);
                let pb = bodies[b].pose.transform_point(pt.local_b);
                let wp = midpoint3(pa, pb);
                wps[pi] = wp;
                let ra = sub3(wp, com_a);
                let rb = sub3(wp, com_b);

                let rv0 = relative_velocity_at(&bodies[a], ra, &bodies[b], rb);
                let vn0 = dot3(rv0, n);
                restitution_bias[mi][pi] = if vn0 < -0.5 { rest * vn0 } else { 0.0 };

                let w_n = generalized_inv_mass_pair(inv_ma, inv_ia, ra, inv_mb, inv_ib, rb, n);
                let max_warm_jn = if w_n > 1e-8 {
                    (1.0 / w_n) * (20.0 + 40.0 * warm_dt_clamp)
                } else {
                    0.0
                };
                let jn = (pt.normal_impulse * warm_scale).clamp(0.0, max_warm_jn);
                pt.normal_impulse = jn;
                jns[pi] = jn;
                sum_jn += jn;
                centroid[0] += wp[0] * jn;
                centroid[1] += wp[1] * jn;
                centroid[2] += wp[2] * jn;

                if !config.enable_twist_friction {
                    let mut jt1 = pt.tangent_impulse[0] * warm_scale;
                    let mut jt2 = pt.tangent_impulse[1] * warm_scale;
                    let max_jt = mu * jn;
                    let jt_len = (jt1 * jt1 + jt2 * jt2).sqrt();
                    if jt_len > max_jt && jt_len > 1e-8 {
                        let scale = max_jt / jt_len;
                        jt1 *= scale;
                        jt2 *= scale;
                    }
                    pt.tangent_impulse = [jt1, jt2];
                    let warm_imp = [
                        n[0] * jn + t1[0] * jt1 + t2[0] * jt2,
                        n[1] * jn + t1[1] * jt1 + t2[1] * jt2,
                        n[2] * jn + t1[2] * jt1 + t2[2] * jt2,
                    ];
                    if dot3(warm_imp, warm_imp) > 1e-14 {
                        bodies[a].apply_impulse_at_rel_pos(
                            [-warm_imp[0], -warm_imp[1], -warm_imp[2]],
                            ra,
                            false,
                        );
                        bodies[b].apply_impulse_at_rel_pos(warm_imp, rb, false);
                    }
                } else if jn > 1e-10 {
                    let imp_n = [n[0] * jn, n[1] * jn, n[2] * jn];
                    bodies[a].apply_impulse_at_rel_pos(
                        [-imp_n[0], -imp_n[1], -imp_n[2]],
                        ra,
                        false,
                    );
                    bodies[b].apply_impulse_at_rel_pos(imp_n, rb, false);
                }
                pi += 1;
            }

            if config.enable_twist_friction && sum_jn > 1e-8 {
                let inv_jn = 1.0 / sum_jn;
                centroid = [
                    centroid[0] * inv_jn,
                    centroid[1] * inv_jn,
                    centroid[2] * inv_jn,
                ];
                let ra_c = sub3(centroid, com_a);
                let rb_c = sub3(centroid, com_b);

                let mut ct0 = m.centroid_tangent_impulse[0] * warm_scale;
                let mut ct1 = m.centroid_tangent_impulse[1] * warm_scale;
                let max_ct = mu * sum_jn;
                let ct_len = (ct0 * ct0 + ct1 * ct1).sqrt();
                if ct_len > max_ct && ct_len > 1e-8 {
                    let scale = max_ct / ct_len;
                    ct0 *= scale;
                    ct1 *= scale;
                }
                m.centroid_tangent_impulse = [ct0, ct1];
                let warm_ct = [
                    t1[0] * ct0 + t2[0] * ct1,
                    t1[1] * ct0 + t2[1] * ct1,
                    t1[2] * ct0 + t2[2] * ct1,
                ];
                if dot3(warm_ct, warm_ct) > 1e-14 {
                    bodies[a].apply_impulse_at_rel_pos(
                        [-warm_ct[0], -warm_ct[1], -warm_ct[2]],
                        ra_c,
                        false,
                    );
                    bodies[b].apply_impulse_at_rel_pos(warm_ct, rb_c, false);
                }

                let mut sum_d_jn = 0.0f32;
                let mut wi = 0usize;
                while wi < pt_len {
                    sum_d_jn += len3(sub3(wps[wi], centroid)) * jns[wi];
                    wi += 1;
                }
                let max_tw = mu * sum_d_jn;
                let tw = (m.twist_impulse * warm_scale).clamp(-max_tw, max_tw);
                m.twist_impulse = tw;
                if tw.abs() > 1e-12 {
                    let tau_tw = [n[0] * tw, n[1] * tw, n[2] * tw];
                    bodies[a].apply_angular_impulse_world([-tau_tw[0], -tau_tw[1], -tau_tw[2]]);
                    bodies[b].apply_angular_impulse_world(tau_tw);
                }
            } else {
                m.centroid_tangent_impulse = [0.0; 2];
                m.twist_impulse = 0.0;
            }
            mi += 1;
        }

        // 2b-ii. Iterative 6-DOF Projected Gauss-Seidel (PGS) velocity & 3-DOF centroid twist friction solve.
        const VEL_ITERS: usize = 10;
        let mut iter = 0usize;
        while iter < VEL_ITERS {
            let forward = iter % 2 == 0;
            let use_colors = config.enable_graph_coloring && coloring.color_count > 0;
            let batch_total = if use_colors { coloring.color_count } else { 1 };
            let mut b_step = 0usize;
            while b_step < batch_total {
                let color_idx = if forward {
                    b_step
                } else {
                    batch_total - 1 - b_step
                };
                b_step += 1;
                let items_len = if use_colors {
                    coloring.batch(color_idx).len()
                } else {
                    solve_count
                };
                let mut item_i = 0usize;
                while item_i < items_len {
                    let mi = if use_colors {
                        let slot_i = if forward {
                            item_i
                        } else {
                            items_len - 1 - item_i
                        };
                        coloring.batch(color_idx)[slot_i] as usize
                    } else if forward {
                        item_i
                    } else {
                        solve_count - 1 - item_i
                    };
                    item_i += 1;

                    let m = &mut manifolds[mi];
                    let a = m.body_a as usize;
                    let b = m.body_b as usize;
                    if bodies[a].is_sleeping && bodies[b].is_sleeping {
                        continue;
                    }

                    let n = m.normal;
                    let (t1, t2) = tangent_basis(n);
                    let mu = 0.5 * (bodies[a].friction + bodies[b].friction);
                    let inv_ma = bodies[a].effective_inv_mass();
                    let inv_mb = bodies[b].effective_inv_mass();
                    let inv_ia = bodies[a].effective_inv_inertia_world();
                    let inv_ib = bodies[b].effective_inv_inertia_world();
                    let com_a = bodies[a].pose.translation();
                    let com_b = bodies[b].pose.translation();

                    let pt_len = m.point_count.min(MAX_MANIFOLD_POINTS);
                    let mut wps = [[0.0f32; 3]; MAX_MANIFOLD_POINTS];
                    let mut step_p = 0usize;
                    while step_p < pt_len {
                        let pi = if forward { step_p } else { pt_len - 1 - step_p };
                        step_p += 1;

                        let pt = &mut m.points[pi];
                        let pa = bodies[a].pose.transform_point(pt.local_a);
                        let pb = bodies[b].pose.transform_point(pt.local_b);
                        let wp = midpoint3(pa, pb);
                        wps[pi] = wp;
                        let ra = sub3(wp, com_a);
                        let rb = sub3(wp, com_b);

                        // Normal constraint impulse.
                        let w_n =
                            generalized_inv_mass_pair(inv_ma, inv_ia, ra, inv_mb, inv_ib, rb, n);
                        if w_n > 1e-10 {
                            let rv = relative_velocity_at(&bodies[a], ra, &bodies[b], rb);
                            let vn = dot3(rv, n);
                            let d_jn = -(vn + restitution_bias[mi][pi]) / w_n;
                            let old_jn = pt.normal_impulse;
                            let new_jn = (old_jn + d_jn).max(0.0);
                            let apply_jn = new_jn - old_jn;
                            pt.normal_impulse = new_jn;
                            if apply_jn.abs() > 1e-10 {
                                let imp_n = [n[0] * apply_jn, n[1] * apply_jn, n[2] * apply_jn];
                                bodies[a].apply_impulse_at_rel_pos(
                                    [-imp_n[0], -imp_n[1], -imp_n[2]],
                                    ra,
                                    false,
                                );
                                bodies[b].apply_impulse_at_rel_pos(imp_n, rb, false);
                            }
                        }

                        if !config.enable_twist_friction {
                            let rv_t = relative_velocity_at(&bodies[a], ra, &bodies[b], rb);
                            let vt1 = dot3(rv_t, t1);
                            let vt2 = dot3(rv_t, t2);
                            let w_t1 = generalized_inv_mass_pair(
                                inv_ma, inv_ia, ra, inv_mb, inv_ib, rb, t1,
                            );
                            let w_t2 = generalized_inv_mass_pair(
                                inv_ma, inv_ia, ra, inv_mb, inv_ib, rb, t2,
                            );
                            let d_jt1 = if w_t1 > 1e-10 { -vt1 / w_t1 } else { 0.0 };
                            let d_jt2 = if w_t2 > 1e-10 { -vt2 / w_t2 } else { 0.0 };
                            let old_t = pt.tangent_impulse;
                            let mut new_t = [old_t[0] + d_jt1, old_t[1] + d_jt2];
                            let max_f = mu * pt.normal_impulse;
                            let t_mag = (new_t[0] * new_t[0] + new_t[1] * new_t[1]).sqrt();
                            if t_mag > max_f && t_mag > 1e-8 {
                                let scale = max_f / t_mag;
                                new_t[0] *= scale;
                                new_t[1] *= scale;
                            }
                            let apply_t0 = new_t[0] - old_t[0];
                            let apply_t1 = new_t[1] - old_t[1];
                            pt.tangent_impulse = new_t;
                            let imp_t = [
                                t1[0] * apply_t0 + t2[0] * apply_t1,
                                t1[1] * apply_t0 + t2[1] * apply_t1,
                                t1[2] * apply_t0 + t2[2] * apply_t1,
                            ];
                            if dot3(imp_t, imp_t) > 1e-12 {
                                bodies[a].apply_impulse_at_rel_pos(
                                    [-imp_t[0], -imp_t[1], -imp_t[2]],
                                    ra,
                                    false,
                                );
                                bodies[b].apply_impulse_at_rel_pos(imp_t, rb, false);
                            }
                        }
                    }

                    if config.enable_twist_friction && pt_len > 0 {
                        let mut sum_jn = 0.0f32;
                        let mut centroid = [0.0f32; 3];
                        let mut pi = 0usize;
                        while pi < pt_len {
                            let jn = m.points[pi].normal_impulse;
                            sum_jn += jn;
                            centroid[0] += wps[pi][0] * jn;
                            centroid[1] += wps[pi][1] * jn;
                            centroid[2] += wps[pi][2] * jn;
                            pi += 1;
                        }
                        if sum_jn > 1e-8 {
                            let inv_jn = 1.0 / sum_jn;
                            centroid = [
                                centroid[0] * inv_jn,
                                centroid[1] * inv_jn,
                                centroid[2] * inv_jn,
                            ];
                            let ra_c = sub3(centroid, com_a);
                            let rb_c = sub3(centroid, com_b);

                            // 2-axis linear tangent friction at manifold centroid bounded by `mu * sum(lambda_n)`.
                            let rv_t = relative_velocity_at(&bodies[a], ra_c, &bodies[b], rb_c);
                            let vt1 = dot3(rv_t, t1);
                            let vt2 = dot3(rv_t, t2);
                            let w_t1 = generalized_inv_mass_pair(
                                inv_ma, inv_ia, ra_c, inv_mb, inv_ib, rb_c, t1,
                            );
                            let w_t2 = generalized_inv_mass_pair(
                                inv_ma, inv_ia, ra_c, inv_mb, inv_ib, rb_c, t2,
                            );
                            let d_jt1 = if w_t1 > 1e-10 { -vt1 / w_t1 } else { 0.0 };
                            let d_jt2 = if w_t2 > 1e-10 { -vt2 / w_t2 } else { 0.0 };
                            let old_ct = m.centroid_tangent_impulse;
                            let mut new_ct = [old_ct[0] + d_jt1, old_ct[1] + d_jt2];
                            let max_f = mu * sum_jn;
                            let ct_mag = (new_ct[0] * new_ct[0] + new_ct[1] * new_ct[1]).sqrt();
                            if ct_mag > max_f && ct_mag > 1e-8 {
                                let scale = max_f / ct_mag;
                                new_ct[0] *= scale;
                                new_ct[1] *= scale;
                            }
                            let apply_ct0 = new_ct[0] - old_ct[0];
                            let apply_ct1 = new_ct[1] - old_ct[1];
                            m.centroid_tangent_impulse = new_ct;
                            let imp_ct = [
                                t1[0] * apply_ct0 + t2[0] * apply_ct1,
                                t1[1] * apply_ct0 + t2[1] * apply_ct1,
                                t1[2] * apply_ct0 + t2[2] * apply_ct1,
                            ];
                            if dot3(imp_ct, imp_ct) > 1e-12 {
                                bodies[a].apply_impulse_at_rel_pos(
                                    [-imp_ct[0], -imp_ct[1], -imp_ct[2]],
                                    ra_c,
                                    false,
                                );
                                bodies[b].apply_impulse_at_rel_pos(imp_ct, rb_c, false);
                            }

                            // 1-axis normal angular twist friction bounded by `mu * sum(d_i * lambda_{n,i})`.
                            let mut sum_d_jn = 0.0f32;
                            pi = 0;
                            while pi < pt_len {
                                let d_i = len3(sub3(wps[pi], centroid));
                                sum_d_jn += d_i * m.points[pi].normal_impulse;
                                pi += 1;
                            }
                            if sum_d_jn > 1e-8 {
                                let w_twist =
                                    dot3(n, mat3_vec(inv_ia, n)) + dot3(n, mat3_vec(inv_ib, n));
                                if w_twist > 1e-10 {
                                    let rel_wn = dot3(
                                        sub3(
                                            bodies[b].angular_velocity,
                                            bodies[a].angular_velocity,
                                        ),
                                        n,
                                    );
                                    let d_twist = -rel_wn / w_twist;
                                    let old_tw = m.twist_impulse;
                                    let max_tw = mu * sum_d_jn;
                                    let new_tw = (old_tw + d_twist).clamp(-max_tw, max_tw);
                                    let apply_tw = new_tw - old_tw;
                                    m.twist_impulse = new_tw;
                                    if apply_tw.abs() > 1e-12 {
                                        let tau_tw =
                                            [n[0] * apply_tw, n[1] * apply_tw, n[2] * apply_tw];
                                        bodies[a].apply_angular_impulse_world([
                                            -tau_tw[0], -tau_tw[1], -tau_tw[2],
                                        ]);
                                        bodies[b].apply_angular_impulse_world(tau_tw);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            iter += 1;
        }

        // 2b-iii. Multi-pass 6-DOF XPBD positional depenetration (linear + orientation quaternion).
        const POS_ITERS: usize = 4;
        const PEN_SLOP: f32 = 0.0001;
        let mut piter = 0usize;
        while piter < POS_ITERS {
            let forward = piter % 2 == 0;
            let mut step_m = 0usize;
            while step_m < solve_count {
                let mi = if forward {
                    step_m
                } else {
                    solve_count - 1 - step_m
                };
                step_m += 1;

                let m = manifolds[mi];
                let a = m.body_a as usize;
                let b = m.body_b as usize;
                if bodies[a].is_sleeping && bodies[b].is_sleeping {
                    continue;
                }

                let n = m.normal;
                let pt_len = m.point_count.min(MAX_MANIFOLD_POINTS);
                let mut step_p = 0usize;
                while step_p < pt_len {
                    let pi = if forward { step_p } else { pt_len - 1 - step_p };
                    step_p += 1;

                    let pt = m.points[pi];
                    let pa = bodies[a].pose.transform_point(pt.local_a);
                    let pb = bodies[b].pose.transform_point(pt.local_b);
                    let live_pen = dot3(sub3(pa, pb), n);
                    if live_pen <= PEN_SLOP {
                        continue;
                    }

                    let ra = sub3(pa, bodies[a].pose.translation());
                    let rb = sub3(pb, bodies[b].pose.translation());
                    let w_a = bodies[a].generalized_inv_mass(ra, n);
                    let w_b = bodies[b].generalized_inv_mass(rb, n);
                    let w_eff = w_a + w_b;
                    if w_eff <= 1e-10 {
                        continue;
                    }

                    let corr = ((live_pen - PEN_SLOP) * 0.75).min(0.20);
                    let delta_lambda = corr / w_eff;
                    let dp = [
                        n[0] * delta_lambda,
                        n[1] * delta_lambda,
                        n[2] * delta_lambda,
                    ];
                    if w_a > 0.0 {
                        bodies[a].apply_positional_impulse([-dp[0], -dp[1], -dp[2]], ra);
                    }
                    if w_b > 0.0 {
                        bodies[b].apply_positional_impulse(dp, rb);
                    }
                }
            }
            piter += 1;
        }

        // 2c. Solve 6-DOF PGA Motor Joint constraints.
        let mut j_idx = 0usize;
        while j_idx < joints.len() {
            solve_motor_joint_xpbd(&joints[j_idx], bodies, sub_dt);
            j_idx += 1;
        }

        // 2d. Resolve dynamic bodies against static world QuadBvh64 triangle mesh.
        if let Some(mesh) = static_mesh {
            trimesh::resolve_dynamic_bodies_vs_trimesh(bodies, n_bodies, mesh);
        }

        // Refresh BVH fat-AABB entries in place after contact & joint corrections.
        let mut ui = 0usize;
        while ui < n_bodies {
            if bodies[ui].body_type == RigidBodyType3D::Dynamic && !bodies[ui].is_sleeping {
                if body_slot[ui] != usize::MAX {
                    let _ = bvh.update(
                        body_slot[ui],
                        bodies[ui].collider_shape.world_aabb(&bodies[ui].pose),
                    );
                }
            }
            ui += 1;
        }

        s += 1;
    }

    // 3. Clear per-step forces and update sleep timers + prev_sub_dt telemetry.
    config.prev_sub_dt = sub_dt;
    let mut bi = 0usize;
    while bi < n_bodies {
        let b = &mut bodies[bi];
        b.external_force = [0.0; 3];
        b.external_torque = [0.0; 3];
        if b.body_type == RigidBodyType3D::Dynamic {
            let speed_sq = dot3(b.linear_velocity, b.linear_velocity)
                + dot3(b.angular_velocity, b.angular_velocity);
            if speed_sq < 0.0025 {
                b.sleep_timer += dt;
                if b.sleep_timer >= 0.5 {
                    b.is_sleeping = true;
                    b.linear_velocity = [0.0; 3];
                    b.angular_velocity = [0.0; 3];
                }
            } else {
                b.sleep_timer = 0.0;
                b.is_sleeping = false;
            }
        }
        bi += 1;
    }

    (last_island_count, last_color_count)
}

/// Steps [`WorldMotor64`] world-space poses in island-origin-relative `f32` coordinates so
/// geodetic scenes far from world origin retain sub-millimetre contact accuracy (`< 1e-5 m`).
///
/// Returns `(island_count, color_count)`.
#[allow(clippy::too_many_arguments)]
pub fn step_xpbd_world64<const MAX_LEAVES: usize>(
    world_poses: &mut [WorldMotor64],
    bodies: &mut [RigidBody3D],
    joints: &mut [MotorJoint3D],
    manifolds: &mut [ContactManifold3D],
    manifold_count: &mut usize,
    bvh: &mut BroadphaseBvh<MAX_LEAVES>,
    gravity: [f32; 3],
    dt: f32,
    substeps: usize,
    config: &mut XpbdSolverConfig,
) -> (usize, usize) {
    step_xpbd_world64_with_trimesh(
        world_poses,
        bodies,
        joints,
        manifolds,
        manifold_count,
        bvh,
        None,
        gravity,
        dt,
        substeps,
        config,
    )
}

/// Steps [`WorldMotor64`] poses against an optional island-origin-local [`StaticTriMeshBvh`].
///
/// Returns `(island_count, color_count)`.
#[allow(clippy::too_many_arguments)]
pub fn step_xpbd_world64_with_trimesh<const MAX_LEAVES: usize>(
    world_poses: &mut [WorldMotor64],
    bodies: &mut [RigidBody3D],
    joints: &mut [MotorJoint3D],
    manifolds: &mut [ContactManifold3D],
    manifold_count: &mut usize,
    bvh: &mut BroadphaseBvh<MAX_LEAVES>,
    static_mesh: Option<&StaticTriMeshBvh<'_>>,
    gravity: [f32; 3],
    dt: f32,
    substeps: usize,
    config: &mut XpbdSolverConfig,
) -> (usize, usize) {
    let n = bodies.len().min(world_poses.len()).min(MAX_LEAVES);
    if n == 0 {
        return (0, 0);
    }

    let mut origin = [0.0f64; 3];
    let mut dyn_cnt = 0usize;
    let mut i = 0usize;
    while i < n {
        if bodies[i].body_type == RigidBodyType3D::Dynamic {
            origin[0] += world_poses[i].translation_f64[0];
            origin[1] += world_poses[i].translation_f64[1];
            origin[2] += world_poses[i].translation_f64[2];
            dyn_cnt += 1;
        }
        i += 1;
    }
    if dyn_cnt > 0 {
        let inv = 1.0 / (dyn_cnt as f64);
        origin = [origin[0] * inv, origin[1] * inv, origin[2] * inv];
    } else {
        origin = world_poses[0].translation_f64;
    }

    i = 0;
    while i < n {
        let rel = world_poses[i].to_relative_motor(origin);
        bodies[i].pose = rel;
        bodies[i].prev_pose = rel;
        i += 1;
    }

    let counts = step_xpbd_world_with_trimesh(
        &mut bodies[..n],
        joints,
        manifolds,
        manifold_count,
        bvh,
        static_mesh,
        gravity,
        dt,
        substeps,
        config,
    );

    i = 0;
    while i < n {
        world_poses[i].update_from_relative_motor(origin, &bodies[i].pose);
        i += 1;
    }
    counts
}

#[inline]
fn generalized_inv_mass_pair(
    inv_ma: f32,
    inv_ia: [[f32; 3]; 3],
    ra: [f32; 3],
    inv_mb: f32,
    inv_ib: [[f32; 3]; 3],
    rb: [f32; 3],
    dir: [f32; 3],
) -> f32 {
    let mut w = inv_ma + inv_mb;
    if inv_ma > 0.0 {
        let rcn_a = cross3(ra, dir);
        w += dot3(rcn_a, mat3_vec(inv_ia, rcn_a));
    }
    if inv_mb > 0.0 {
        let rcn_b = cross3(rb, dir);
        w += dot3(rcn_b, mat3_vec(inv_ib, rcn_b));
    }
    w
}

#[inline]
fn find_manifold_index(manifolds: &[ContactManifold3D], ia: u32, ib: u32) -> Option<usize> {
    let mut idx = 0usize;
    while idx < manifolds.len() {
        let m = &manifolds[idx];
        if (m.body_a == ia && m.body_b == ib) || (m.body_a == ib && m.body_b == ia) {
            return Some(idx);
        }
        idx += 1;
    }
    None
}

#[inline]
fn relative_velocity_at(
    body_a: &RigidBody3D,
    ra: [f32; 3],
    body_b: &RigidBody3D,
    rb: [f32; 3],
) -> [f32; 3] {
    let wa_x_ra = cross3(body_a.angular_velocity, ra);
    let wb_x_rb = cross3(body_b.angular_velocity, rb);
    [
        (body_b.linear_velocity[0] + wb_x_rb[0]) - (body_a.linear_velocity[0] + wa_x_ra[0]),
        (body_b.linear_velocity[1] + wb_x_rb[1]) - (body_a.linear_velocity[1] + wa_x_ra[1]),
        (body_b.linear_velocity[2] + wb_x_rb[2]) - (body_a.linear_velocity[2] + wa_x_ra[2]),
    ]
}

#[inline]
fn tangent_basis(n: [f32; 3]) -> ([f32; 3], [f32; 3]) {
    let ref_axis = if n[0].abs() < 0.57735 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let t1 = normalize3_or(cross3(n, ref_axis), [1.0, 0.0, 0.0]);
    let t2 = normalize3_or(cross3(n, t1), [0.0, 0.0, 1.0]);
    (t1, t2)
}

#[inline]
pub(crate) fn motor_from_quat_translation(q: [f32; 4], t: [f32; 3]) -> Motor {
    let qn = quat_normalize(q);
    let qd = quat_mul([0.0, 0.5 * t[0], 0.5 * t[1], 0.5 * t[2]], qn);
    Motor {
        r: quat_to_blade4(qn),
        d: quat_to_blade4(qd),
    }
    .normalize()
}

#[inline]
pub(crate) fn quat_mul(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    [
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    ]
}

#[inline]
pub(crate) fn quat_normalize(q: [f32; 4]) -> [f32; 4] {
    let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if n < 1e-8 {
        [1.0, 0.0, 0.0, 0.0]
    } else {
        [q[0] / n, q[1] / n, q[2] / n, q[3] / n]
    }
}

#[inline]
pub(crate) fn mat3_vec(m: [[f32; 3]; 3], v: [f32; 3]) -> [f32; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

#[inline]
fn midpoint3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        0.5 * (a[0] + b[0]),
        0.5 * (a[1] + b[1]),
        0.5 * (a[2] + b[2]),
    ]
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
fn len_sq3(v: [f32; 3]) -> f32 {
    dot3(v, v)
}

#[inline]
fn len3(v: [f32; 3]) -> f32 {
    len_sq3(v).sqrt()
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
    use etalon_render::spatial_math::pga::{motor_translate, rotor_from_axis_angle};

    #[test]
    fn xpbd_dynamic_sphere_lands_on_static_floor() {
        let floor = RigidBody3D::new_static(
            motor_translate([0.0, -0.5, 0.0]),
            ColliderShape3D::Cuboid {
                half_extents: [10.0, 0.5, 10.0],
            },
        );
        let ball = RigidBody3D::new_dynamic(
            motor_translate([0.0, 1.5, 0.0]),
            2.0,
            ColliderShape3D::Sphere { radius: 0.5 },
        );

        let mut bodies = [floor, ball];
        let mut joints = [];
        let mut manifolds = [ContactManifold3D::default(); 8];
        let mut manifold_count = 0;
        let mut bvh = BroadphaseBvh::<16>::new(0.1);

        for _ in 0..64 {
            step_xpbd_world(
                &mut bodies,
                &mut joints,
                &mut manifolds,
                &mut manifold_count,
                &mut bvh,
                [0.0, -9.81, 0.0],
                1.0 / 64.0,
                4,
            );
        }

        let ball_y = bodies[1].pose.translation()[1];
        assert!(
            (ball_y - 0.5).abs() < 0.08,
            "ball should rest at y ~ 0.5, got {ball_y}"
        );
    }

    #[test]
    fn off_center_impulse_and_ledge_drop_induce_physical_angular_torque() {
        // 1. Rotated elongated beam: world inverse inertia must follow R * I_local^-1 * R^T.
        let half_pi = core::f32::consts::FRAC_PI_2;
        let rot_z = Motor::from_rotor(rotor_from_axis_angle([0.0, 0.0, 1.0], half_pi));
        let mut beam = RigidBody3D::new_dynamic(
            rot_z,
            3.0,
            ColliderShape3D::Cuboid {
                half_extents: [1.5, 0.25, 0.25],
            },
        );
        // After +90 deg Z rotation, local X (long axis) aligns with world Y.
        // Local I_xx is tiny, local I_yy is large -> world I_yy^-1 must equal local I_xx^-1,
        // and world I_xx^-1 must equal local I_yy^-1.
        let inv_i_w = beam.effective_inv_inertia_world();
        assert!((inv_i_w[0][0] - beam.inv_inertia_local[1]).abs() < 1e-3);
        assert!((inv_i_w[1][1] - beam.inv_inertia_local[0]).abs() < 1e-3);

        // Apply off-center impulse at top tip [0, +1.5, 0] along +Z -> torque around +X.
        beam.apply_impulse_at_point([0.0, 0.0, 2.0], [0.0, 1.5, 0.0]);
        assert!(
            beam.angular_velocity[0] > 0.5,
            "expected positive angular_velocity.x, got {:?}",
            beam.angular_velocity
        );
        assert!(beam.angular_velocity[1].abs() < 1e-5);
        assert!(beam.angular_velocity[2].abs() < 1e-5);

        // 2. Off-center drop onto a static ledge must generate tipping angular velocity.
        let ledge = RigidBody3D::new_static(
            motor_translate([-1.0, -0.5, 0.0]),
            ColliderShape3D::Cuboid {
                half_extents: [1.0, 0.5, 1.0],
            },
        );
        let overhanging_box = RigidBody3D::new_dynamic(
            motor_translate([0.35, 0.55, 0.0]),
            2.0,
            ColliderShape3D::Cuboid {
                half_extents: [0.5, 0.5, 0.5],
            },
        );
        let mut bodies = [ledge, overhanging_box];
        let mut joints = [];
        let mut manifolds = [ContactManifold3D::default(); 8];
        let mut manifold_count = 0;
        let mut bvh = BroadphaseBvh::<8>::new(0.1);

        for _ in 0..32 {
            step_xpbd_world(
                &mut bodies,
                &mut joints,
                &mut manifolds,
                &mut manifold_count,
                &mut bvh,
                [0.0, -9.81, 0.0],
                1.0 / 64.0,
                4,
            );
        }

        // Ledge supports x <= 0 while COM is at x = 0.35 -> box tips clockwise (negative Z spin).
        assert!(
            bodies[1].angular_velocity[2] < -0.5,
            "expected tipping angular velocity around -Z, got {:?}",
            bodies[1].angular_velocity
        );
    }

    #[test]
    fn stack_of_ten_boxes_settles_stably_with_persistent_warm_start_and_bvh() {
        const BOX_COUNT: usize = 10;
        let mut bodies = [RigidBody3D::default(); 1 + BOX_COUNT];
        bodies[0] = RigidBody3D::new_static(
            motor_translate([0.0, -0.5, 0.0]),
            ColliderShape3D::Cuboid {
                half_extents: [10.0, 0.5, 10.0],
            },
        );
        for i in 0..BOX_COUNT {
            bodies[1 + i] = RigidBody3D::new_dynamic(
                motor_translate([0.0, 0.5 + (i as f32) * 1.002, 0.0]),
                2.0,
                ColliderShape3D::Cuboid {
                    half_extents: [0.5, 0.5, 0.5],
                },
            );
            bodies[1 + i].restitution = 0.0;
            bodies[1 + i].friction = 0.7;
        }

        let mut joints = [];
        let mut manifolds = [ContactManifold3D::default(); 32];
        let mut manifold_count = 0usize;
        let mut bvh = BroadphaseBvh::<16>::new(0.10);

        for _ in 0..192 {
            step_xpbd_world(
                &mut bodies,
                &mut joints,
                &mut manifolds,
                &mut manifold_count,
                &mut bvh,
                [0.0, -9.81, 0.0],
                1.0 / 64.0,
                4,
            );
        }

        assert_eq!(bvh.active_count, 1 + BOX_COUNT);
        assert!(
            manifold_count >= BOX_COUNT,
            "expected persistent manifolds for all stacked interfaces, got {manifold_count}"
        );

        for i in 0..BOX_COUNT {
            let b = &bodies[1 + i];
            let p = b.pose.translation();
            let expected_y = 0.5 + (i as f32);
            let up = b.pose.transform_vector([0.0, 1.0, 0.0]);
            assert!(
                p[0].abs() < 0.05 && p[2].abs() < 0.05,
                "box {i} drifted laterally to {p:?}"
            );
            assert!(
                (p[1] - expected_y).abs() < 0.04,
                "box {i} sank or bounced: y={}, expected {expected_y}",
                p[1]
            );
            assert!(up[1] > 0.98, "box {i} toppled: local up in world = {up:?}");
        }
    }

    #[test]
    fn union_find_islands_never_merge_across_static_or_kinematic_and_coloring_has_zero_conflicts() {
        let shape = ColliderShape3D::Cuboid {
            half_extents: [0.5, 0.5, 0.5],
        };
        let static_floor = RigidBody3D::new_static(motor_translate([0.0, -0.5, 0.0]), shape);
        let mut kinematic_wall = RigidBody3D::new_static(motor_translate([0.0, 2.0, 0.0]), shape);
        kinematic_wall.body_type = RigidBodyType3D::KinematicPosition;

        let dyn_a0 = RigidBody3D::new_dynamic(motor_translate([-5.0, 0.5, 0.0]), 1.0, shape);
        let dyn_a1 = RigidBody3D::new_dynamic(motor_translate([-5.0, 1.5, 0.0]), 1.0, shape);
        let dyn_b0 = RigidBody3D::new_dynamic(motor_translate([5.0, 0.5, 0.0]), 1.0, shape);

        let bodies = [static_floor, kinematic_wall, dyn_a0, dyn_a1, dyn_b0];

        // Manifolds connect: (floor, dyn_a0), (dyn_a0, dyn_a1), (floor, dyn_b0), (kinematic, dyn_a1), (kinematic, dyn_b0).
        // Because bodies[0] (Static) and bodies[1] (KinematicPosition) must NEVER bridge islands,
        // cluster A = {2, 3} and cluster B = {4} must remain 2 strictly distinct islands!
        let mut m0 = ContactManifold3D::new(0, 2, [0.0, 1.0, 0.0]);
        m0.point_count = 1;
        let mut m1 = ContactManifold3D::new(2, 3, [0.0, 1.0, 0.0]);
        m1.point_count = 1;
        let mut m2 = ContactManifold3D::new(0, 4, [0.0, 1.0, 0.0]);
        m2.point_count = 1;
        let mut m3 = ContactManifold3D::new(1, 3, [0.0, -1.0, 0.0]);
        m3.point_count = 1;
        let mut m4 = ContactManifold3D::new(1, 4, [0.0, -1.0, 0.0]);
        m4.point_count = 1;

        let manifolds = [m0, m1, m2, m3, m4];
        let mut islands = SimIslandBuilder::<16>::new();
        let island_count = islands.build_from_contacts(&bodies, &manifolds, &[]);
        assert_eq!(island_count, 2);
        assert_eq!(islands.island_ids[0], u32::MAX);
        assert_eq!(islands.island_ids[1], u32::MAX);
        assert_eq!(islands.island_ids[2], islands.island_ids[3]);
        assert_ne!(islands.island_ids[2], islands.island_ids[4]);

        // Test greedy graph coloring produces 0 body conflicts per color batch.
        let mut coloring = ConstraintColoring::<16, 16, 32>::new();
        let all_edges = [(0, 2), (2, 3), (0, 4), (1, 3), (1, 4), (2, 4)];
        let color_count = coloring.color_pairs(&all_edges);
        assert!(color_count >= 2);
        for c in 0..color_count {
            let batch = coloring.batch(c);
            let mut seen_bodies = [false; 16];
            for &ci in batch {
                let (a, b) = all_edges[ci as usize];
                assert!(
                    !seen_bodies[a as usize],
                    "conflict on body {a} in color {c}"
                );
                assert!(
                    !seen_bodies[b as usize],
                    "conflict on body {b} in color {c}"
                );
                seen_bodies[a as usize] = true;
                seen_bodies[b as usize] = true;
            }
        }
    }

    #[test]
    fn world_motor64_geodetic_earth_radius_retains_sub_millimeter_contact_precision() {
        let shape_floor = ColliderShape3D::Cuboid {
            half_extents: [10.0, 0.5, 10.0],
        };
        let shape_box = ColliderShape3D::Cuboid {
            half_extents: [0.5, 0.5, 0.5],
        };

        // Baseline contact at world origin [0, 0, 0] with exact 0.015 m overlap.
        let m_origin_a = WorldMotor64::from_translation_f64([0.0, -0.5, 0.0]);
        let m_origin_b = WorldMotor64::from_translation_f64([0.0, 0.485, 0.0]);
        let (np_origin, _) =
            compute_narrowphase_world64(&shape_floor, &m_origin_a, &shape_box, &m_origin_b)
                .unwrap();

        // Identical configuration shifted by WGS-84 Earth equatorial radius (6,378.137 km).
        let shift = 6_378_137.0f64;
        let m_geo_a = WorldMotor64::from_translation_f64([shift, -0.5, 0.0]);
        let m_geo_b = WorldMotor64::from_translation_f64([shift, 0.485, 0.0]);
        let (np_geo, _) =
            compute_narrowphase_world64(&shape_floor, &m_geo_a, &shape_box, &m_geo_b).unwrap();

        let pen_o = np_origin.primary_contact().unwrap().penetration;
        let pen_g = np_geo.primary_contact().unwrap().penetration;
        assert!(
            (pen_o - pen_g).abs() < 1e-5,
            "WorldMotor64 penetration drift at 6378km: origin={pen_o}, geodetic={pen_g}"
        );
        assert!((pen_g - 0.015).abs() < 1e-5);

        // Also step dynamic bodies via step_xpbd_world64 at Earth radius and verify resting height.
        let mut world_poses = [
            WorldMotor64::from_translation_f64([shift, -0.5, 0.0]),
            WorldMotor64::from_translation_f64([shift, 0.8, 0.0]),
        ];
        let mut bodies = [
            RigidBody3D::new_static(Motor::identity(), shape_floor),
            RigidBody3D::new_dynamic(
                Motor::identity(),
                2.0,
                ColliderShape3D::Sphere { radius: 0.5 },
            ),
        ];
        let mut joints = [];
        let mut manifolds = [ContactManifold3D::default(); 8];
        let mut m_count = 0usize;
        let mut bvh = BroadphaseBvh::<8>::new(0.1);
        let mut cfg = XpbdSolverConfig::default();

        for _ in 0..64 {
            let _ = step_xpbd_world64(
                &mut world_poses,
                &mut bodies,
                &mut joints,
                &mut manifolds,
                &mut m_count,
                &mut bvh,
                [0.0, -9.81, 0.0],
                1.0 / 64.0,
                4,
                &mut cfg,
            );
        }
        assert!(
            (world_poses[1].translation_f64[1] - 0.5).abs() < 0.05,
            "geodetic sphere height = {}",
            world_poses[1].translation_f64[1]
        );
        assert!(
            (world_poses[1].translation_f64[0] - shift).abs() < 0.01,
            "geodetic X drifted: {}",
            world_poses[1].translation_f64[0]
        );
    }

    #[test]
    fn centroid_twist_friction_and_dt_ratio_warm_clamping() {
        let floor = RigidBody3D::new_static(
            motor_translate([0.0, -0.5, 0.0]),
            ColliderShape3D::Cuboid {
                half_extents: [10.0, 0.5, 10.0],
            },
        );
        let mut spinner = RigidBody3D::new_dynamic(
            motor_translate([0.0, 0.495, 0.0]),
            4.0,
            ColliderShape3D::Cuboid {
                half_extents: [0.5, 0.5, 0.5],
            },
        );
        spinner.friction = 0.8;
        spinner.restitution = 0.0;
        spinner.angular_velocity = [0.0, 6.0, 0.0];

        let mut bodies = [floor, spinner];
        let mut joints = [];
        let mut manifolds = [ContactManifold3D::default(); 8];
        let mut m_count = 0usize;
        let mut bvh = BroadphaseBvh::<8>::new(0.1);
        let mut cfg = XpbdSolverConfig::default();

        // Variable dt stepping checks dt-ratio clamping cleanly while twist friction slows Y spin.
        let mut max_abs_twist = 0.0f32;
        for step_idx in 0..48 {
            let dt = if step_idx % 2 == 0 {
                1.0 / 64.0
            } else {
                1.0 / 128.0
            };
            let _ = step_xpbd_world_configured(
                &mut bodies,
                &mut joints,
                &mut manifolds,
                &mut m_count,
                &mut bvh,
                [0.0, -9.81, 0.0],
                dt,
                4,
                &mut cfg,
            );
            if m_count > 0 {
                max_abs_twist = max_abs_twist.max(manifolds[0].twist_impulse.abs());
            }
        }
        assert!(
            max_abs_twist > 0.0,
            "expected active manifold twist impulse"
        );
        assert!(
            bodies[1].angular_velocity[1].abs() < 3.5,
            "twist friction should damp Y spin from 6.0 rad/s, got {}",
            bodies[1].angular_velocity[1]
        );
    }
}
