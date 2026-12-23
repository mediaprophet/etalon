//! Orbit camera → column-major `view_projection` for the Qualia portal (CPU hot path, zero-heap).

use super::telemetry::CameraUniform;

pub use super::camera_controllers::*;
pub use super::simd::{invert_affine_3x4, invert_rigid_orthonormal, mul_affine_3x4};

pub const CAMERA_NEAR_PLANE: f32 = 0.05;
pub const CAMERA_FAR_PLANE: f32 = 15_000.0;
pub const CAMERA_MIN_ZOOM: f32 = 0.05;
pub const CAMERA_MAX_ZOOM: f32 = 5_000.0;
/// Tangent of the vertical half-FOV used by both projection and AO reconstruction.
pub const CAMERA_TAN_HALF_FOV: f32 = 0.414_213_57;
pub const DEFAULT_MIN_HORIZ_FOV_RAD: f32 = 0.907_571_2;

/// Interactive orbit state driven from JS (`set_camera`, `set_camera_pan`, `set_camera_target`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CameraState {
    pub near_plane: f32,
    pub yaw: f32,
    pub pitch: f32,
    pub zoom: f32,
    pub target: [f32; 3],
    pub sun_dir: [f32; 3],
    pub sun_intensity: f32,
    pub ambient_intensity: f32,
}

impl Default for CameraState {
    fn default() -> Self {
        Self {
            near_plane: CAMERA_NEAR_PLANE,
            yaw: 0.0,
            pitch: 0.25,
            zoom: 3.5,
            target: [0.0, 0.0, 0.0],
            sun_dir: [0.45, 0.8, 0.55],
            sun_intensity: 1.0,
            ambient_intensity: 0.25,
        }
    }
}

impl CameraState {
    /// Builder: sets `near_plane`.
    pub fn with_near_plane(mut self, near: f32) -> Self {
        self.near_plane = near;
        self.clamped()
    }
    #[inline]
    /// Creates `CameraState` with the given state.
    pub fn new(yaw: f32, pitch: f32, zoom: f32) -> Self {
        Self {
            near_plane: CAMERA_NEAR_PLANE,
            yaw,
            pitch,
            zoom,
            target: [0.0, 0.0, 0.0],
            sun_dir: [0.45, 0.8, 0.55],
            sun_intensity: 1.0,
            ambient_intensity: 0.25,
        }
    }

    #[inline]
    /// Builder: `target`.
    pub fn with_target(mut self, target: [f32; 3]) -> Self {
        self.target = target;
        self
    }

    #[inline]
    /// Builder: `lighting`.
    pub fn with_lighting(
        mut self,
        sun_dir: [f32; 3],
        sun_intensity: f32,
        ambient_intensity: f32,
    ) -> Self {
        self.sun_dir = sun_dir;
        self.sun_intensity = sun_intensity;
        self.ambient_intensity = ambient_intensity;
        self
    }

    #[inline]
    /// `CameraState::clamped`.
    pub fn clamped(mut self) -> Self {
        self.near_plane = if self.near_plane.is_finite() {
            self.near_plane.clamp(0.00001, 10.0)
        } else {
            CAMERA_NEAR_PLANE
        };
        const PITCH_LIMIT: f32 = 1.45;
        self.pitch = self.pitch.clamp(-PITCH_LIMIT, PITCH_LIMIT);
        self.zoom = self.zoom.clamp(CAMERA_MIN_ZOOM, CAMERA_MAX_ZOOM);
        self
    }

    /// Build GPU uniform block (128 B) including pre-multiplied view×projection.
    pub fn to_uniform(&self, aspect: f32, tensor_mode: bool) -> CameraUniform {
        let state = self.clamped();
        let eye = orbit_eye_position_target(state.yaw, state.pitch, state.zoom, state.target);
        let mut padding = [0.0_f32; 12];
        padding[1] = eye[0];
        padding[2] = eye[1];
        padding[3] = eye[2];
        padding[4] = state.target[0];
        padding[5] = state.target[1];
        padding[6] = state.target[2];
        padding[7] = state.sun_dir[0];
        padding[8] = state.sun_dir[1];
        padding[9] = state.sun_dir[2];
        padding[10] = state.sun_intensity;
        padding[11] = state.ambient_intensity;
        CameraUniform {
            view_projection: state.view_projection(aspect),
            yaw: state.yaw,
            pitch: state.pitch,
            zoom: state.zoom,
            tensor_mode: if tensor_mode { 1 } else { 0 },
            _padding: padding,
        }
    }
    /// View-projection matrix.
    pub fn view_projection(&self, aspect: f32) -> [[f32; 4]; 4] {
        let state = self.clamped();
        orbit_view_projection_with_near(
            state.yaw,
            state.pitch,
            state.zoom,
            state.target,
            aspect,
            state.near_plane,
        )
    }

    /// Computes effective `Hor+` vertical `tan(fov_y / 2)` enforcing [`DEFAULT_MIN_HORIZ_FOV_RAD`].
    #[inline]
    pub fn effective_tan_half_fov(tan_half_fov_y: f32, aspect: f32) -> f32 {
        effective_tan_half_fov(tan_half_fov_y, aspect)
    }

    /// Orbit `view_projection` with configurable `near`, `far`, and `Hor+` minimum horizontal FOV.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn orbit_view_projection_hor_plus(
        yaw: f32,
        pitch: f32,
        zoom: f32,
        target: [f32; 3],
        aspect: f32,
        near: f32,
        far: f32,
        base_tan_half_fov_y: f32,
        min_horiz_fov_rad: f32,
    ) -> [[f32; 4]; 4] {
        orbit_view_projection_hor_plus(
            yaw,
            pitch,
            zoom,
            target,
            aspect,
            near,
            far,
            base_tan_half_fov_y,
            min_horiz_fov_rad,
        )
    }

    /// Builds `Hor+` view-projection from this `CameraState` with custom `far` and FOV parameters.
    #[inline]
    pub fn view_projection_hor_plus(
        &self,
        aspect: f32,
        far: f32,
        base_tan_half_fov_y: f32,
        min_horiz_fov_rad: f32,
    ) -> [[f32; 4]; 4] {
        let state = self.clamped();
        orbit_view_projection_hor_plus(
            state.yaw,
            state.pitch,
            self.zoom,
            state.target,
            aspect,
            state.near_plane,
            far,
            base_tan_half_fov_y,
            min_horiz_fov_rad,
        )
    }

    /// Orbit Reverse-Z infinite-far `view_projection` (`near -> 1.0`, `inf -> 0.0`) with `Hor+` FOV.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn orbit_view_projection_hor_plus_reverse_z(
        yaw: f32,
        pitch: f32,
        zoom: f32,
        target: [f32; 3],
        aspect: f32,
        near: f32,
        base_tan_half_fov_y: f32,
        min_horiz_fov_rad: f32,
    ) -> [[f32; 4]; 4] {
        orbit_view_projection_hor_plus_reverse_z(
            yaw,
            pitch,
            zoom,
            target,
            aspect,
            near,
            base_tan_half_fov_y,
            min_horiz_fov_rad,
        )
    }
}

/// Runtime projection configuration supporting `Hor+` aspect scaling and configurable far plane.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CameraProjectionConfig {
    pub base_tan_half_fov_y: f32,
    pub min_horiz_fov_rad: f32,
    pub near_plane: f32,
    pub far_plane: f32,
}

impl Default for CameraProjectionConfig {
    fn default() -> Self {
        Self {
            base_tan_half_fov_y: CAMERA_TAN_HALF_FOV,
            min_horiz_fov_rad: DEFAULT_MIN_HORIZ_FOV_RAD,
            near_plane: CAMERA_NEAR_PLANE,
            far_plane: CAMERA_FAR_PLANE,
        }
    }
}

impl CameraProjectionConfig {
    #[inline]
    pub fn effective_tan_half_fov(&self, aspect: f32) -> f32 {
        compute_hor_plus_tan_half_fov(self.base_tan_half_fov_y, self.min_horiz_fov_rad, aspect)
    }

    #[inline]
    pub fn projection_matrix(&self, aspect: f32) -> [[f32; 4]; 4] {
        let safe_aspect = if aspect.is_finite() {
            aspect.max(0.05)
        } else {
            1.0
        };
        let near = if self.near_plane.is_finite() {
            self.near_plane.clamp(1e-5, 10.0)
        } else {
            CAMERA_NEAR_PLANE
        };
        let far = if self.far_plane.is_finite() {
            self.far_plane.max(near + 1.0)
        } else {
            CAMERA_FAR_PLANE.max(near + 1.0)
        };
        perspective_rh_zo(
            self.effective_tan_half_fov(safe_aspect),
            safe_aspect,
            near,
            far,
        )
    }
}

/// Gimbal-lock-free 6-DOF camera pose (`eye` + `orientation_xyzw` unit quaternion + `Hor+` projection).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CameraPose6Dof {
    pub eye: [f32; 3],
    pub orientation_xyzw: [f32; 4],
    pub projection: CameraProjectionConfig,
}

impl Default for CameraPose6Dof {
    fn default() -> Self {
        Self {
            eye: [0.0, 0.0, 3.5],
            orientation_xyzw: [0.0, 0.0, 0.0, 1.0],
            projection: CameraProjectionConfig::default(),
        }
    }
}

impl CameraPose6Dof {
    #[inline]
    pub fn new(eye: [f32; 3], orientation_xyzw: [f32; 4]) -> Self {
        Self {
            eye,
            orientation_xyzw,
            projection: CameraProjectionConfig::default(),
        }
    }

    #[inline]
    pub fn forward(&self) -> [f32; 3] {
        quat_forward_rh(self.orientation_xyzw)
    }

    #[inline]
    pub fn view_matrix(&self) -> [[f32; 4]; 4] {
        quat_view_matrix_rh(self.eye, self.orientation_xyzw)
    }

    #[inline]
    pub fn view_projection(&self, aspect: f32) -> [[f32; 4]; 4] {
        pose_6dof_view_projection(
            self.eye,
            self.orientation_xyzw,
            self.projection.base_tan_half_fov_y,
            self.projection.min_horiz_fov_rad,
            aspect,
            self.projection.near_plane,
            self.projection.far_plane,
        )
    }

    pub fn to_uniform(
        &self,
        aspect: f32,
        sun_dir: [f32; 3],
        sun_intensity: f32,
        ambient_intensity: f32,
        tensor_mode: bool,
    ) -> CameraUniform {
        let fwd = self.forward();
        let target = [
            self.eye[0] + fwd[0],
            self.eye[1] + fwd[1],
            self.eye[2] + fwd[2],
        ];
        let yaw = (-fwd[0]).atan2(-fwd[2]);
        let pitch = (-fwd[1]).clamp(-1.0, 1.0).asin();
        let mut padding = [0.0_f32; 12];
        padding[1] = self.eye[0];
        padding[2] = self.eye[1];
        padding[3] = self.eye[2];
        padding[4] = target[0];
        padding[5] = target[1];
        padding[6] = target[2];
        padding[7] = sun_dir[0];
        padding[8] = sun_dir[1];
        padding[9] = sun_dir[2];
        padding[10] = sun_intensity;
        padding[11] = ambient_intensity;
        CameraUniform {
            view_projection: self.view_projection(aspect),
            yaw,
            pitch,
            zoom: 1.0,
            tensor_mode: if tensor_mode { 1 } else { 0 },
            _padding: padding,
        }
    }
}

/// Computes `Hor+` vertical `tan(fov_y / 2)` so horizontal FOV never collapses below `min_horiz_fov_rad`
/// on narrow portrait viewports.
#[inline]
pub fn compute_hor_plus_tan_half_fov(
    base_tan_half_fov_y: f32,
    min_horiz_fov_rad: f32,
    aspect: f32,
) -> f32 {
    let base = if base_tan_half_fov_y.is_finite() && base_tan_half_fov_y > 0.0 {
        base_tan_half_fov_y
    } else {
        CAMERA_TAN_HALF_FOV
    };
    let min_h = if min_horiz_fov_rad.is_finite() && min_horiz_fov_rad >= 0.0 {
        min_horiz_fov_rad.min(3.0)
    } else {
        DEFAULT_MIN_HORIZ_FOV_RAD
    };
    if aspect.is_finite() && aspect > 0.05 {
        base.max((min_h * 0.5).tan() / aspect).clamp(0.10, 1.57)
    } else if aspect.is_finite() {
        base.max((min_h * 0.5).tan() / 0.05).clamp(0.10, 1.57)
    } else {
        base.clamp(0.10, 1.57)
    }
}

/// Computes `Hor+` vertical `tan(fov_y / 2)` using [`DEFAULT_MIN_HORIZ_FOV_RAD`] (`52 deg`).
#[inline]
pub fn effective_tan_half_fov(tan_half_fov_y: f32, aspect: f32) -> f32 {
    compute_hor_plus_tan_half_fov(tan_half_fov_y, DEFAULT_MIN_HORIZ_FOV_RAD, aspect)
}

#[inline]
fn normalize_quat_xyzw(quat_xyzw: [f32; 4]) -> [f32; 4] {
    if !quat_xyzw.iter().all(|v| v.is_finite()) {
        return [0.0, 0.0, 0.0, 1.0];
    }
    let [qx, qy, qz, qw] = quat_xyzw;
    let len_sq = qx * qx + qy * qy + qz * qz + qw * qw;
    if len_sq < 1e-12 || !len_sq.is_finite() {
        return [0.0, 0.0, 0.0, 1.0];
    }
    let inv = 1.0 / len_sq.sqrt();
    [qx * inv, qy * inv, qz * inv, qw * inv]
}

/// Unit world-space forward vector `R * [0, 0, -1]` for camera orientation `quat_xyzw = [x, y, z, w]`.
#[inline]
pub fn quat_forward_rh(quat_xyzw: [f32; 4]) -> [f32; 3] {
    let [x, y, z, w] = normalize_quat_xyzw(quat_xyzw);
    [
        -2.0 * (x * z + w * y),
        -2.0 * (y * z - w * x),
        -(1.0 - 2.0 * (x * x + y * y)),
    ]
}

/// Right-handed column-major view matrix from 6-DOF `eye` and `quat_xyzw = [x, y, z, w]`
/// (`right = R * [1, 0, 0]`, `up = R * [0, 1, 0]`, `forward = R * [0, 0, -1]`).
#[inline]
pub fn quat_view_matrix_rh(eye: [f32; 3], quat_xyzw: [f32; 4]) -> [[f32; 4]; 4] {
    let [x, y, z, w] = normalize_quat_xyzw(quat_xyzw);
    let right = [
        1.0 - 2.0 * (y * y + z * z),
        2.0 * (x * y + w * z),
        2.0 * (x * z - w * y),
    ];
    let up = [
        2.0 * (x * y - w * z),
        1.0 - 2.0 * (x * x + z * z),
        2.0 * (y * z + w * x),
    ];
    let back = [
        2.0 * (x * z + w * y),
        2.0 * (y * z - w * x),
        1.0 - 2.0 * (x * x + y * y),
    ];
    [
        [right[0], up[0], back[0], 0.0],
        [right[1], up[1], back[1], 0.0],
        [right[2], up[2], back[2], 0.0],
        [-dot(right, eye), -dot(up, eye), -dot(back, eye), 1.0],
    ]
}

/// Column-major 6-DOF `view_projection` combining [`quat_view_matrix_rh`] and `Hor+` [`perspective_rh_zo`].
#[inline]
pub fn pose_6dof_view_projection(
    eye: [f32; 3],
    quat_xyzw: [f32; 4],
    tan_half_fov_y: f32,
    min_horiz_fov_rad: f32,
    aspect: f32,
    near: f32,
    far: f32,
) -> [[f32; 4]; 4] {
    let safe_aspect = if aspect.is_finite() {
        aspect.max(0.05)
    } else {
        1.0
    };
    let safe_near = if near.is_finite() {
        near.clamp(1e-5, 10.0)
    } else {
        CAMERA_NEAR_PLANE
    };
    let safe_far = if far.is_finite() {
        far.max(safe_near + 1.0)
    } else {
        CAMERA_FAR_PLANE.max(safe_near + 1.0)
    };
    let view = quat_view_matrix_rh(eye, quat_xyzw);
    let proj = perspective_rh_zo(
        compute_hor_plus_tan_half_fov(tan_half_fov_y, min_horiz_fov_rad, safe_aspect),
        safe_aspect,
        safe_near,
        safe_far,
    );
    mat4_mul_col(proj, view)
}

/// Orbit view-projection with configurable `near`, `far`, and `Hor+` minimum horizontal FOV.
#[allow(clippy::too_many_arguments)]
pub fn orbit_view_projection_hor_plus(
    yaw: f32,
    pitch: f32,
    zoom: f32,
    target: [f32; 3],
    aspect: f32,
    near: f32,
    far: f32,
    base_tan_half_fov_y: f32,
    min_horiz_fov_rad: f32,
) -> [[f32; 4]; 4] {
    let safe_aspect = if aspect.is_finite() {
        aspect.max(0.05)
    } else {
        1.0
    };
    let safe_near = if near.is_finite() {
        near.clamp(1e-5, 10.0)
    } else {
        CAMERA_NEAR_PLANE
    };
    let safe_far = if far.is_finite() {
        far.max(safe_near + 1.0)
    } else {
        CAMERA_FAR_PLANE.max(safe_near + 1.0)
    };
    let pitch = pitch.clamp(-1.45, 1.45);
    let dist = if zoom.is_finite() {
        zoom.clamp(CAMERA_MIN_ZOOM, safe_far.max(CAMERA_MAX_ZOOM))
    } else {
        3.5
    };
    let cy = yaw.cos();
    let sy = yaw.sin();
    let cp = pitch.cos();
    let sp = pitch.sin();
    let eye = [
        target[0] + dist * cp * sy,
        target[1] + dist * sp,
        target[2] + dist * cp * cy,
    ];
    let view = look_at_rh(eye, target, [0.0, 1.0, 0.0]);
    let proj = perspective_rh_zo(
        compute_hor_plus_tan_half_fov(base_tan_half_fov_y, min_horiz_fov_rad, safe_aspect),
        safe_aspect,
        safe_near,
        safe_far,
    );
    mat4_mul_col(proj, view)
}

/// Column-major 6-DOF Reverse-Z infinite-far `view_projection` (`near -> 1.0`, `inf -> 0.0`) with `Hor+` FOV.
#[inline]
pub fn pose_6dof_view_projection_reverse_z(
    eye: [f32; 3],
    quat_xyzw: [f32; 4],
    tan_half_fov_y: f32,
    min_horiz_fov_rad: f32,
    aspect: f32,
    near: f32,
) -> [[f32; 4]; 4] {
    let safe_aspect = if aspect.is_finite() {
        aspect.max(0.05)
    } else {
        1.0
    };
    let safe_near = if near.is_finite() {
        near.clamp(1e-5, 10_000.0)
    } else {
        CAMERA_NEAR_PLANE
    };
    let view = quat_view_matrix_rh(eye, quat_xyzw);
    let proj = perspective_rh_reverse_z_infinite(
        compute_hor_plus_tan_half_fov(tan_half_fov_y, min_horiz_fov_rad, safe_aspect),
        safe_aspect,
        safe_near,
    );
    mat4_mul_col(proj, view)
}

/// Orbit Reverse-Z infinite-far `view_projection` (`near -> 1.0`, `inf -> 0.0`) with `Hor+` minimum horizontal FOV.
#[allow(clippy::too_many_arguments)]
pub fn orbit_view_projection_hor_plus_reverse_z(
    yaw: f32,
    pitch: f32,
    zoom: f32,
    target: [f32; 3],
    aspect: f32,
    near: f32,
    base_tan_half_fov_y: f32,
    min_horiz_fov_rad: f32,
) -> [[f32; 4]; 4] {
    let safe_aspect = if aspect.is_finite() {
        aspect.max(0.05)
    } else {
        1.0
    };
    let safe_near = if near.is_finite() {
        near.clamp(1e-5, 10_000.0)
    } else {
        CAMERA_NEAR_PLANE
    };
    let pitch = pitch.clamp(-1.45, 1.45);
    let dist = if zoom.is_finite() {
        zoom.max(CAMERA_MIN_ZOOM)
    } else {
        3.5
    };
    let cy = yaw.cos();
    let sy = yaw.sin();
    let cp = pitch.cos();
    let sp = pitch.sin();
    let eye = [
        target[0] + dist * cp * sy,
        target[1] + dist * sp,
        target[2] + dist * cp * cy,
    ];
    let view = look_at_rh(eye, target, [0.0, 1.0, 0.0]);
    let proj = perspective_rh_reverse_z_infinite(
        compute_hor_plus_tan_half_fov(base_tan_half_fov_y, min_horiz_fov_rad, safe_aspect),
        safe_aspect,
        safe_near,
    );
    mat4_mul_col(proj, view)
}

/// Inverts `view_projection` in `f64` precision and unprojects `(px_x, px_y)` in `[0..width, 0..height]`
/// to `(ray_origin_xyz, unit_ray_dir_xyz)` for both standard `[0 -> 1]` and Reverse-Z `[1 -> 0]` projections.
pub fn unproject_screen_ray(
    view_projection: [[f32; 4]; 4],
    px_x: f32,
    px_y: f32,
    width: f32,
    height: f32,
) -> Option<([f32; 3], [f32; 3])> {
    if !width.is_finite()
        || width <= 0.0
        || !height.is_finite()
        || height <= 0.0
        || !px_x.is_finite()
        || !px_y.is_finite()
        || view_projection.iter().flatten().any(|v| !v.is_finite())
    {
        return None;
    }
    let inv = invert_mat4_f64(view_projection)?;
    let ndc_x = (f64::from(px_x) / f64::from(width)) * 2.0 - 1.0;
    let ndc_y = 1.0 - (f64::from(px_y) / f64::from(height)) * 2.0;
    let cw_0 = inv[0][3] * ndc_x + inv[1][3] * ndc_y + inv[3][3];
    let cw_1 = cw_0 + inv[2][3];
    let z_near = if cw_1.abs() > cw_0.abs() + 1e-12 {
        1.0
    } else {
        0.0
    };
    let p0 = unproject_ndc_f64(&inv, ndc_x, ndc_y, z_near)?;
    let p1 = unproject_ndc_f64(&inv, ndc_x, ndc_y, 0.5)?;
    let dx = p1[0] - p0[0];
    let dy = p1[1] - p0[1];
    let dz = p1[2] - p0[2];
    let len = (dx * dx + dy * dy + dz * dz).sqrt();
    if !len.is_finite() || len < 1e-9 {
        return None;
    }
    let origin = [p0[0] as f32, p0[1] as f32, p0[2] as f32];
    let dir = [(dx / len) as f32, (dy / len) as f32, (dz / len) as f32];
    if origin.iter().chain(dir.iter()).any(|v| !v.is_finite()) {
        return None;
    }
    Some((origin, dir))
}

fn unproject_ndc_f64(inv: &[[f64; 4]; 4], x: f64, y: f64, z: f64) -> Option<[f64; 3]> {
    let cx = inv[0][0] * x + inv[1][0] * y + inv[2][0] * z + inv[3][0];
    let cy = inv[0][1] * x + inv[1][1] * y + inv[2][1] * z + inv[3][1];
    let cz = inv[0][2] * x + inv[1][2] * y + inv[2][2] * z + inv[3][2];
    let cw = inv[0][3] * x + inv[1][3] * y + inv[2][3] * z + inv[3][3];
    if !cw.is_finite() || cw.abs() < 1e-12 {
        return None;
    }
    Some([cx / cw, cy / cw, cz / cw])
}

fn invert_mat4_f64(m: [[f32; 4]; 4]) -> Option<[[f64; 4]; 4]> {
    let mut aug = [[0.0_f64; 8]; 4];
    for r in 0..4 {
        for c in 0..4 {
            aug[r][c] = f64::from(m[c][r]);
            aug[r][4 + c] = if r == c { 1.0 } else { 0.0 };
        }
    }
    for col in 0..4 {
        let mut pivot_row = col;
        let mut best = aug[col][col].abs();
        for r in (col + 1)..4 {
            let cand = aug[r][col].abs();
            if cand > best {
                best = cand;
                pivot_row = r;
            }
        }
        if !best.is_finite() || best < 1e-12 {
            return None;
        }
        if pivot_row != col {
            aug.swap(col, pivot_row);
        }
        let inv_piv = 1.0 / aug[col][col];
        for k in 0..8 {
            aug[col][k] *= inv_piv;
        }
        for r in 0..4 {
            if r == col {
                continue;
            }
            let factor = aug[r][col];
            if factor != 0.0 {
                for k in 0..8 {
                    aug[r][k] -= factor * aug[col][k];
                }
            }
        }
    }
    let mut out = [[0.0_f64; 4]; 4];
    for c in 0..4 {
        for r in 0..4 {
            out[c][r] = aug[r][4 + c];
        }
    }
    Some(out)
}

/// Orbit camera eye position — matches the `look_at` used in [`orbit_view_projection`].
#[inline]
pub fn orbit_eye_position(yaw: f32, pitch: f32, zoom: f32) -> [f32; 3] {
    orbit_eye_position_target(yaw, pitch, zoom, [0.0, 0.0, 0.0])
}

/// Orbit camera eye position with pan target center point.
#[inline]
pub fn orbit_eye_position_target(yaw: f32, pitch: f32, zoom: f32, target: [f32; 3]) -> [f32; 3] {
    let pitch = pitch.clamp(-1.45, 1.45);
    let dist = zoom.clamp(CAMERA_MIN_ZOOM, CAMERA_MAX_ZOOM);
    let cy = yaw.cos();
    let sy = yaw.sin();
    let cp = pitch.cos();
    let sp = pitch.sin();
    [
        target[0] + dist * cp * sy,
        target[1] + dist * sp,
        target[2] + dist * cp * cy,
    ]
}

/// Unit world-space direction from the orbit eye toward its target.
#[inline]
pub fn orbit_forward(yaw: f32, pitch: f32) -> [f32; 3] {
    let pitch = pitch.clamp(-1.45, 1.45);
    let cp = pitch.cos();
    [-cp * yaw.sin(), -pitch.sin(), -cp * yaw.cos()]
}

/// Column-major view×projection (WGSL `mat4x4<f32>` compatible) centered at world origin.
pub fn orbit_view_projection(yaw: f32, pitch: f32, zoom: f32, aspect: f32) -> [[f32; 4]; 4] {
    orbit_view_projection_target(yaw, pitch, zoom, [0.0, 0.0, 0.0], aspect)
}

/// Far-to-near index order for a proof canvas tick.
///
/// Larger mean clip-w is farther and is drawn first. This is painter order
/// only: it is not a depth buffer, not occlusion, and not the lit look.
pub fn painter_order_far_to_near(mean_clip_w: &[f32]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..mean_clip_w.len()).collect();
    order.sort_by(|&a, &b| {
        mean_clip_w[b]
            .partial_cmp(&mean_clip_w[a])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    order
}

/// Column-major view×projection centered at arbitrary world-space target center.
pub fn orbit_view_projection_target(
    yaw: f32,
    pitch: f32,
    zoom: f32,
    target: [f32; 3],
    aspect: f32,
) -> [[f32; 4]; 4] {
    orbit_view_projection_with_near(yaw, pitch, zoom, target, aspect, CAMERA_NEAR_PLANE)
}

/// Orbit view-projection with custom near plane.
pub fn orbit_view_projection_with_near(
    yaw: f32,
    pitch: f32,
    zoom: f32,
    target: [f32; 3],
    aspect: f32,
    near: f32,
) -> [[f32; 4]; 4] {
    let pitch = pitch.clamp(-1.45, 1.45);
    let dist = zoom.clamp(CAMERA_MIN_ZOOM, CAMERA_MAX_ZOOM);
    let aspect = aspect.max(0.05);

    let cy = yaw.cos();
    let sy = yaw.sin();
    let cp = pitch.cos();
    let sp = pitch.sin();

    let eye_x = target[0] + dist * cp * sy;
    let eye_y = target[1] + dist * sp;
    let eye_z = target[2] + dist * cp * cy;

    let view = look_at_rh([eye_x, eye_y, eye_z], target, [0.0, 1.0, 0.0]);
    let proj = perspective_rh_zo(
        CAMERA_TAN_HALF_FOV,
        aspect,
        near.clamp(0.00001, 10.0),
        CAMERA_FAR_PLANE,
    );
    mat4_mul_col(proj, view)
}

/// Right-handed look-at view matrix (column-major).
#[inline]
pub fn look_at_rh(eye: [f32; 3], center: [f32; 3], up: [f32; 3]) -> [[f32; 4]; 4] {
    let f = normalize(sub(center, eye));
    let s = normalize(cross(f, up));
    let u = cross(s, f);

    [
        [s[0], u[0], -f[0], 0.0],
        [s[1], u[1], -f[1], 0.0],
        [s[2], u[2], -f[2], 0.0],
        [-dot(s, eye), -dot(u, eye), dot(f, eye), 1.0],
    ]
}

/// Right-handed perspective projection matrix with `[0, 1]` clip depth (WebGPU convention, column-major).
#[inline]
pub fn perspective_rh_zo(tan_half_fov: f32, aspect: f32, near: f32, far: f32) -> [[f32; 4]; 4] {
    let f = 1.0 / tan_half_fov;
    let nf = 1.0 / (near - far);
    [
        [f / aspect, 0.0, 0.0, 0.0],
        [0.0, f, 0.0, 0.0],
        [0.0, 0.0, far * nf, -1.0],
        [0.0, 0.0, far * near * nf, 0.0],
    ]
}

/// Right-handed Reverse-Z infinite-far perspective matrix (`z = -near -> ndc_z = 1.0`, `z -> -inf -> ndc_z = 0.0`, column-major).
#[inline]
pub fn perspective_rh_reverse_z_infinite(
    tan_half_fov_y: f32,
    aspect: f32,
    near: f32,
) -> [[f32; 4]; 4] {
    let safe_tan = if tan_half_fov_y.is_finite() && tan_half_fov_y > 1e-6 {
        tan_half_fov_y
    } else {
        CAMERA_TAN_HALF_FOV
    };
    let safe_aspect = if aspect.is_finite() && aspect > 1e-6 {
        aspect
    } else {
        1.0
    };
    let safe_near = if near.is_finite() && near > 1e-7 {
        near
    } else {
        CAMERA_NEAR_PLANE
    };
    let f = 1.0 / safe_tan;
    [
        [f / safe_aspect, 0.0, 0.0, 0.0],
        [0.0, f, 0.0, 0.0],
        [0.0, 0.0, 0.0, -1.0],
        [0.0, 0.0, safe_near, 0.0],
    ]
}

/// Column-major $4\times 4$ matrix product `a * b`.
#[inline]
pub fn mat4_mul_col(a: [[f32; 4]; 4], b: [[f32; 4]; 4]) -> [[f32; 4]; 4] {
    super::simd::simd_mat4_mul(a, b)
}

/// Extracts 6 normalized inward-pointing frustum planes `[nx, ny, nz, d]` from a column-major
/// view-projection matrix (`[0, w]` depth convention).
#[inline]
pub fn extract_frustum_planes(view_projection: [[f32; 4]; 4]) -> [[f32; 4]; 6] {
    let row = |index: usize| {
        [
            view_projection[0][index],
            view_projection[1][index],
            view_projection[2][index],
            view_projection[3][index],
        ]
    };
    let x = row(0);
    let y = row(1);
    let z = row(2);
    let w = row(3);
    let raw = [
        [w[0] + x[0], w[1] + x[1], w[2] + x[2], w[3] + x[3]],
        [w[0] - x[0], w[1] - x[1], w[2] - x[2], w[3] - x[3]],
        [w[0] + y[0], w[1] + y[1], w[2] + y[2], w[3] + y[3]],
        [w[0] - y[0], w[1] - y[1], w[2] - y[2], w[3] - y[3]],
        z,
        [w[0] - z[0], w[1] - z[1], w[2] - z[2], w[3] - z[3]],
    ];
    std::array::from_fn(|i| {
        let p = raw[i];
        let len = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
        if len > 1e-8 && len.is_finite() {
            let inv = 1.0 / len;
            [p[0] * inv, p[1] * inv, p[2] * inv, p[3] * inv]
        } else {
            [0.0, 0.0, 1.0, f32::INFINITY]
        }
    })
}

/// Returns `true` if a sphere `(center, radius)` intersects or lies inside all 6 normalized frustum planes.
#[inline]
pub fn sphere_in_frustum(planes: &[[f32; 4]; 6], center: [f32; 3], radius: f32) -> bool {
    let r = radius.max(0.0);
    for p in planes {
        let dist = p[0] * center[0] + p[1] * center[1] + p[2] * center[2] + p[3];
        if dist < -r {
            return false;
        }
    }
    true
}

#[inline]
fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn normalize(v: [f32; 3]) -> [f32; 3] {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if len < 1e-6 {
        return [0.0, 0.0, 1.0];
    }
    [v[0] / len, v[1] / len, v[2] / len]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn view_projection_finite_at_defaults() {
        let m = orbit_view_projection(0.0, 0.25, 3.5, 16.0 / 9.0);
        assert!(m[0][0].is_finite());
        assert!(m[3][2].is_finite());
    }

    #[test]
    fn projection_row_norms_recover_fov_and_aspect_under_orbit_rotation() {
        let aspect = 65.0 / 31.0;
        for (yaw, pitch) in [(0.0, 0.0), (0.73, -0.42), (-2.1, 1.3)] {
            let matrix = orbit_view_projection_target(yaw, pitch, 8.0, [3.0, -1.0, 2.0], aspect);
            let horizontal = (0..3)
                .map(|column| matrix[column][0] * matrix[column][0])
                .sum::<f32>()
                .sqrt();
            let vertical = (0..3)
                .map(|column| matrix[column][1] * matrix[column][1])
                .sum::<f32>()
                .sqrt();
            assert!((vertical / horizontal - aspect).abs() < 2e-5);
            assert!((vertical.recip() - CAMERA_TAN_HALF_FOV).abs() < 2e-5);
        }
    }

    #[test]
    fn camera_uniform_is_128_bytes() {
        let u = CameraState::default().to_uniform(1.0, true);
        assert_eq!(std::mem::size_of::<CameraUniform>(), 128);
        let bytes = bytemuck::bytes_of(&u);
        assert_eq!(bytes.len(), 128);
    }

    #[test]
    fn camera_uniform_carries_eye_position() {
        let state = CameraState {
            near_plane: CAMERA_NEAR_PLANE,
            yaw: 0.5,
            pitch: 0.25,
            zoom: 4.0,
            target: [0.0, 0.0, 0.0],
            sun_dir: [0.45, 0.8, 0.55],
            sun_intensity: 1.0,
            ambient_intensity: 0.25,
        };
        let u = state.to_uniform(16.0 / 9.0, true);
        let eye = orbit_eye_position(state.yaw, state.pitch, state.zoom);
        assert!((u._padding[1] - eye[0]).abs() < 1e-5);
        assert!((u._padding[2] - eye[1]).abs() < 1e-5);
        assert!((u._padding[3] - eye[2]).abs() < 1e-5);
    }

    #[test]
    fn camera_pan_shifts_target_and_eye() {
        let state = CameraState::new(0.0, 0.0, 10.0).with_target([100.0, 50.0, -25.0]);
        let eye = orbit_eye_position_target(state.yaw, state.pitch, state.zoom, state.target);
        assert!((eye[0] - 100.0).abs() < 1e-5);
        assert!((eye[1] - 50.0).abs() < 1e-5);
        assert!((eye[2] - (-15.0)).abs() < 1e-5);

        let u = state.to_uniform(1.0, false);
        assert!((u._padding[4] - 100.0).abs() < 1e-5);
        assert!((u._padding[5] - 50.0).abs() < 1e-5);
        assert!((u._padding[6] - (-25.0)).abs() < 1e-5);
    }

    #[test]
    fn camera_lighting_uniform_carrying() {
        let state = CameraState::new(0.0, 0.25, 3.5).with_lighting([0.5, 0.8, 0.2], 1.5, 0.4);
        let u = state.to_uniform(1.0, false);
        assert!((u._padding[7] - 0.5).abs() < 1e-5);
        assert!((u._padding[8] - 0.8).abs() < 1e-5);
        assert!((u._padding[9] - 0.2).abs() < 1e-5);
        assert!((u._padding[10] - 1.5).abs() < 1e-5);
        assert!((u._padding[11] - 0.4).abs() < 1e-5);
    }

    #[test]
    fn painter_order_is_far_before_near_and_not_a_depth_buffer() {
        // Contract for the proof tick only. A later index must not be treated
        // as occlusion; callers still fill solid colour in this order.
        let order = painter_order_far_to_near(&[0.2, 4.0, 1.0, f32::NAN]);
        assert_eq!(order.first().copied(), Some(1));
        assert_eq!(order[1], 2);
        assert_eq!(order[2], 0);
        assert_eq!(order.len(), 4);
    }

    #[test]
    fn test_open_world_metric_camera_frustum_g70() {
        // 1. Zoom preservation up to 2,500.0 m without clamping to 48.0
        let state = CameraState::new(0.0, 0.0, 2_500.0);
        let clamped = state.clamped();
        assert_eq!(clamped.zoom, 2_500.0);

        let eye = orbit_eye_position_target(0.0, 0.0, 2_500.0, [0.0, 0.0, 0.0]);
        assert!((eye[2] - 2_500.0).abs() < 1e-4);

        // 2. Point at 1,200.0 m distance projects inside clip-space 0.0..=1.0 Z
        // Eye is at [0.0, 0.0, 2_500.0], looking at target [0.0, 0.0, 0.0] (along -Z).
        // Target is 2,500.0 m ahead. A point 1,200.0 m in front of the camera is at Z = 2500 - 1200 = 1300.
        let near = 0.25;
        let vp =
            orbit_view_projection_with_near(0.0, 0.0, 2_500.0, [0.0, 0.0, 0.0], 16.0 / 9.0, near);
        let point_world = [0.0_f32, 0.0, 1_300.0, 1.0];

        // Column-major multiplication: clip[r] = sum_c (vp[c][r] * point_world[c])
        let mut clip = [0.0_f32; 4];
        for r in 0..4 {
            for c in 0..4 {
                clip[r] += vp[c][r] * point_world[c];
            }
        }
        assert!(clip[3] > 0.0, "w must be positive in front of camera");
        let ndc_z = clip[2] / clip[3];
        assert!(
            (0.0..=1.0).contains(&ndc_z),
            "1,200.0 m distance point NDC Z ({ndc_z}) must lie inside [0.0, 1.0] clip space for 15 km horizon"
        );
        assert_eq!(CAMERA_FAR_PLANE, 15_000.0);
        assert_eq!(CAMERA_MAX_ZOOM, 5_000.0);

        let planes = extract_frustum_planes(vp);
        assert!(sphere_in_frustum(&planes, [0.0, 0.0, 0.0], 1.0));
        assert!(!sphere_in_frustum(&planes, [0.0, 0.0, 3_000.0], 1.0));
    }

    fn invert_mat4_reference(m: [[f32; 4]; 4]) -> Option<[[f32; 4]; 4]> {
        let mut aug = [[0.0_f64; 8]; 4];
        for r in 0..4 {
            for c in 0..4 {
                aug[r][c] = f64::from(m[c][r]);
                aug[r][4 + c] = if r == c { 1.0 } else { 0.0 };
            }
        }
        for col in 0..4 {
            let mut pivot_row = col;
            let mut best = aug[col][col].abs();
            for r in (col + 1)..4 {
                let cand = aug[r][col].abs();
                if cand > best {
                    best = cand;
                    pivot_row = r;
                }
            }
            if best < 1e-12 {
                return None;
            }
            if pivot_row != col {
                aug.swap(col, pivot_row);
            }
            let inv_piv = 1.0 / aug[col][col];
            for k in 0..8 {
                aug[col][k] *= inv_piv;
            }
            for r in 0..4 {
                if r == col {
                    continue;
                }
                let factor = aug[r][col];
                if factor != 0.0 {
                    for k in 0..8 {
                        aug[r][k] -= factor * aug[col][k];
                    }
                }
            }
        }
        let mut out = [[0.0_f32; 4]; 4];
        for c in 0..4 {
            for r in 0..4 {
                out[c][r] = aug[r][4 + c] as f32;
            }
        }
        Some(out)
    }

    #[test]
    fn rigid_orthonormal_inverse_matches_full_mat4_inverse() {
        let view = look_at_rh([12.5, -4.0, 7.25], [1.0, 2.5, -3.0], [0.0, 1.0, 0.0]);
        let fast = invert_rigid_orthonormal(view);
        let full = invert_mat4_reference(view).expect("rigid view is invertible");
        for c in 0..4 {
            for r in 0..4 {
                assert!(
                    (fast[c][r] - full[c][r]).abs() < 1e-6,
                    "rigid inv[{c}][{r}]: {} != {}",
                    fast[c][r],
                    full[c][r]
                );
            }
        }
        let prod = mul_affine_3x4(view, fast);
        for c in 0..4 {
            for r in 0..4 {
                let expected = if c == r { 1.0 } else { 0.0 };
                assert!((prod[c][r] - expected).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn affine_3x4_inverse_and_mul_match_full_mat4() {
        let a = [
            [1.8, 0.4, -0.2, 0.0],
            [-0.3, 0.75, 0.5, 0.0],
            [0.25, -0.6, 2.2, 0.0],
            [10.0, -5.5, 3.25, 1.0],
        ];
        let b = [
            [0.9, -0.2, 0.1, 0.0],
            [0.15, 1.3, -0.4, 0.0],
            [-0.25, 0.35, 0.85, 0.0],
            [-4.0, 2.0, 7.5, 1.0],
        ];

        let fast_inv = invert_affine_3x4(a).expect("affine matrix is invertible");
        let full_inv = invert_mat4_reference(a).expect("reference inverse exists");
        for c in 0..4 {
            for r in 0..4 {
                assert!(
                    (fast_inv[c][r] - full_inv[c][r]).abs() < 1e-6,
                    "affine inv[{c}][{r}]: {} != {}",
                    fast_inv[c][r],
                    full_inv[c][r]
                );
            }
        }

        let mul_fast = mul_affine_3x4(a, b);
        let mul_full = mat4_mul_col(a, b);
        for c in 0..4 {
            for r in 0..4 {
                assert!(
                    (mul_fast[c][r] - mul_full[c][r]).abs() < 1e-6,
                    "mul[{c}][{r}]: {} != {}",
                    mul_fast[c][r],
                    mul_full[c][r]
                );
            }
        }

        let singular = [
            [1.0, 2.0, 3.0, 0.0],
            [2.0, 4.0, 6.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [1.0, 2.0, 3.0, 1.0],
        ];
        assert!(invert_affine_3x4(singular).is_none());
    }

    #[test]
    fn hor_plus_fov_preserves_desktop_vertical_and_portrait_horizontal_fov() {
        for landscape_aspect in [1.27_f32, 16.0 / 9.0] {
            let desktop_tan = compute_hor_plus_tan_half_fov(
                CAMERA_TAN_HALF_FOV,
                DEFAULT_MIN_HORIZ_FOV_RAD,
                landscape_aspect,
            );
            assert!((desktop_tan - CAMERA_TAN_HALF_FOV).abs() < 1e-6);
        }

        for portrait_aspect in [360.0_f32 / 800.0, 360.0 / 900.0, 0.95] {
            let portrait_tan = compute_hor_plus_tan_half_fov(
                CAMERA_TAN_HALF_FOV,
                DEFAULT_MIN_HORIZ_FOV_RAD,
                portrait_aspect,
            );
            let horiz_fov_rad = 2.0 * (portrait_tan * portrait_aspect).atan();
            assert!(
                horiz_fov_rad + 1e-4 >= DEFAULT_MIN_HORIZ_FOV_RAD,
                "portrait ({portrait_aspect}) horiz fov {horiz_fov_rad} rad < {DEFAULT_MIN_HORIZ_FOV_RAD} rad"
            );
            assert_eq!(
                CameraState::effective_tan_half_fov(CAMERA_TAN_HALF_FOV, portrait_aspect),
                portrait_tan
            );
        }
    }

    #[test]
    fn quat_view_matrix_matches_look_at_and_supports_roll_and_zenith_pitch() {
        let eye = [4.0, 2.5, 10.0];
        let yaw = 0.65_f32;
        let half = yaw * 0.5;
        let quat_yaw = [0.0, half.sin(), 0.0, half.cos()];
        let fwd = quat_forward_rh(quat_yaw);
        let v_quat = quat_view_matrix_rh(eye, quat_yaw);
        let v_look = look_at_rh(
            eye,
            [eye[0] + fwd[0], eye[1] + fwd[1], eye[2] + fwd[2]],
            [0.0, 1.0, 0.0],
        );
        for c in 0..4 {
            for r in 0..4 {
                assert!(
                    (v_quat[c][r] - v_look[c][r]).abs() < 1e-5,
                    "view[{c}][{r}]: {} != {}",
                    v_quat[c][r],
                    v_look[c][r]
                );
            }
        }

        // Pure 90-degree straight-up zenith pitch + 45-degree bank roll has zero gimbal lock.
        let pitch_half = std::f32::consts::FRAC_PI_4;
        let q_pitch90 = [pitch_half.sin(), 0.0, 0.0, pitch_half.cos()];
        let zenith_fwd = quat_forward_rh(q_pitch90);
        assert!((zenith_fwd[1] - 1.0).abs() < 1e-5);
        let vp = pose_6dof_view_projection(
            eye,
            q_pitch90,
            CAMERA_TAN_HALF_FOV,
            DEFAULT_MIN_HORIZ_FOV_RAD,
            0.45,
            0.04,
            50_000.0,
        );
        assert!(vp.iter().flatten().all(|v| v.is_finite()));

        // Degenerate zero quaternion falls back cleanly to identity (-Z forward).
        assert_eq!(quat_forward_rh([0.0, 0.0, 0.0, 0.0]), [0.0, 0.0, -1.0]);
    }

    #[test]
    fn unproject_screen_ray_recovers_center_and_off_axis_world_targets() {
        let eye = [3.0_f32, 1.65, 8.0];
        let yaw = -0.35_f32;
        let quat = [0.0, (yaw * 0.5).sin(), 0.0, (yaw * 0.5).cos()];
        let vp = pose_6dof_view_projection(
            eye,
            quat,
            CAMERA_TAN_HALF_FOV,
            DEFAULT_MIN_HORIZ_FOV_RAD,
            1280.0 / 720.0,
            0.05,
            15_000.0,
        );
        let (origin, dir) =
            unproject_screen_ray(vp, 640.0, 360.0, 1280.0, 720.0).expect("center ray unprojects");
        let fwd = quat_forward_rh(quat);
        for axis in 0..3 {
            assert!((dir[axis] - fwd[axis]).abs() < 1e-5);
            assert!((origin[axis] - (eye[axis] + fwd[axis] * 0.05)).abs() < 1e-3);
        }

        // Project an arbitrary in-frustum 3D point to pixel space and verify unprojected ray hits it.
        let world_pt = [6.5_f32, 0.4, -12.0, 1.0];
        let mut clip = [0.0_f32; 4];
        for r in 0..4 {
            for c in 0..4 {
                clip[r] += vp[c][r] * world_pt[c];
            }
        }
        let px_x = ((clip[0] / clip[3]) * 0.5 + 0.5) * 1280.0;
        let px_y = (0.5 - (clip[1] / clip[3]) * 0.5) * 720.0;
        let (ro, rd) =
            unproject_screen_ray(vp, px_x, px_y, 1280.0, 720.0).expect("off-axis ray unprojects");
        let to_pt = [
            world_pt[0] - ro[0],
            world_pt[1] - ro[1],
            world_pt[2] - ro[2],
        ];
        let dist = (to_pt[0] * to_pt[0] + to_pt[1] * to_pt[1] + to_pt[2] * to_pt[2]).sqrt();
        for axis in 0..3 {
            assert!((to_pt[axis] / dist - rd[axis]).abs() < 1e-4);
        }

        let vp_planetary = pose_6dof_view_projection(
            eye,
            quat,
            CAMERA_TAN_HALF_FOV,
            DEFAULT_MIN_HORIZ_FOV_RAD,
            1280.0 / 720.0,
            0.05,
            400_000_000.0,
        );
        let (_, dir_planetary) = unproject_screen_ray(vp_planetary, 640.0, 360.0, 1280.0, 720.0)
            .expect("planetary far-plane ray unprojects");
        for axis in 0..3 {
            assert!((dir_planetary[axis] - fwd[axis]).abs() < 1e-5);
        }
    }

    #[test]
    fn reverse_z_infinite_maps_near_to_one_lunar_to_positive_depth_and_unprojects_exact_rays() {
        let near = 0.05_f32;
        let proj = perspective_rh_reverse_z_infinite(CAMERA_TAN_HALF_FOV, 16.0 / 9.0, near);
        let transform = |m: [[f32; 4]; 4], p: [f32; 4]| -> [f32; 4] {
            let mut out = [0.0_f32; 4];
            for r in 0..4 {
                for c in 0..4 {
                    out[r] += m[c][r] * p[c];
                }
            }
            out
        };

        // View-space z = -near maps to ndc_z = 1.0.
        let clip_near = transform(proj, [0.0, 0.0, -near, 1.0]);
        assert!(clip_near[3] > 0.0);
        assert!((clip_near[2] / clip_near[3] - 1.0).abs() < 1e-6);

        // View-space z = -400,000 km (lunar distance = 4.0e8 m) stays strictly > 0.0 and monotonically ordered.
        let clip_earth = transform(proj, [0.0, 0.0, -6_371_000.0, 1.0]);
        let clip_moon = transform(proj, [0.0, 0.0, -400_000_000.0, 1.0]);
        let ndc_earth = clip_earth[2] / clip_earth[3];
        let ndc_moon = clip_moon[2] / clip_moon[3];
        assert!(
            ndc_earth > ndc_moon && ndc_moon > 0.0,
            "ndc_earth={ndc_earth}, ndc_moon={ndc_moon}"
        );

        // 6-DOF Reverse-Z and standard [0->1] produce identical unprojected ray origins and directions.
        let eye = [12.0_f32, 3.4, -5.0];
        let yaw = 0.48_f32;
        let pitch = -0.22_f32;
        let qy = [0.0_f32, (yaw * 0.5).sin(), 0.0, (yaw * 0.5).cos()];
        let qx = [(pitch * 0.5).sin(), 0.0, 0.0, (pitch * 0.5).cos()];
        let quat = [
            qy[3] * qx[0] + qy[0] * qx[3] + qy[1] * qx[2] - qy[2] * qx[1],
            qy[3] * qx[1] - qy[0] * qx[2] + qy[1] * qx[3] + qy[2] * qx[0],
            qy[3] * qx[2] + qy[0] * qx[1] - qy[1] * qx[0] + qy[2] * qx[3],
            qy[3] * qx[3] - qy[0] * qx[0] - qy[1] * qx[1] - qy[2] * qx[2],
        ];
        let aspect = 360.0 / 800.0;
        let vp_std = pose_6dof_view_projection(
            eye,
            quat,
            CAMERA_TAN_HALF_FOV,
            DEFAULT_MIN_HORIZ_FOV_RAD,
            aspect,
            near,
            15_000.0,
        );
        let vp_rev = pose_6dof_view_projection_reverse_z(
            eye,
            quat,
            CAMERA_TAN_HALF_FOV,
            DEFAULT_MIN_HORIZ_FOV_RAD,
            aspect,
            near,
        );
        for (px, py) in [(180.0, 400.0), (42.0, 96.0), (315.0, 710.0)] {
            let (o_std, d_std) =
                unproject_screen_ray(vp_std, px, py, 360.0, 800.0).expect("std ray");
            let (o_rev, d_rev) =
                unproject_screen_ray(vp_rev, px, py, 360.0, 800.0).expect("rev-z ray");
            for axis in 0..3 {
                assert!(
                    (o_std[axis] - o_rev[axis]).abs() < 1e-3,
                    "origin[{axis}] std={} rev={}",
                    o_std[axis],
                    o_rev[axis]
                );
                assert!(
                    (d_std[axis] - d_rev[axis]).abs() < 1e-5,
                    "dir[{axis}] std={} rev={}",
                    d_std[axis],
                    d_rev[axis]
                );
            }
        }

        // Orbit Reverse-Z at 400,000 km lunar zoom projects target cleanly and unprojects toward target.
        let vp_lunar_orbit = orbit_view_projection_hor_plus_reverse_z(
            0.3,
            0.2,
            400_000_000.0,
            [0.0, 0.0, 0.0],
            1280.0 / 720.0,
            100.0,
            CAMERA_TAN_HALF_FOV,
            DEFAULT_MIN_HORIZ_FOV_RAD,
        );
        let (o_orb, d_orb) =
            unproject_screen_ray(vp_lunar_orbit, 640.0, 360.0, 1280.0, 720.0).expect("lunar ray");
        let fwd_orb = orbit_forward(0.3, 0.2);
        for axis in 0..3 {
            assert!((d_orb[axis] - fwd_orb[axis]).abs() < 1e-5);
            assert!(o_orb[axis].is_finite());
        }
    }
}
