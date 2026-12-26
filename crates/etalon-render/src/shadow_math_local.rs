//! Local spot/point light shadow atlas projection helpers and test scene-sphere sun fit.

use super::{add, normalize_or};
#[cfg(test)]
use super::{cross, dot, scale};

/// Tile slot in a local spot/point light shadow atlas.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct SpotPointShadowAtlasSlot {
    pub light_view_projection: [[f32; 4]; 4],
    /// Normalized UV rect `(u_offset, v_offset, u_scale, v_scale)` within the shadow atlas.
    pub atlas_uv_rect: [f32; 4],
    /// `x` = light_index, `y` = face_index (0 for spot, 0..5 for point cubemap), `z` = bias, `w` = active (1.0/0.0).
    pub light_and_bias_params: [f32; 4],
}

const _: [(); 96] = [(); std::mem::size_of::<SpotPointShadowAtlasSlot>()];

/// Zero-heap tile allocator for a square spot/point light shadow atlas (e.g. `2048x2048` split into `grid_dim x grid_dim` tiles).
#[derive(Clone, Copy, Debug)]
pub struct ShadowAtlasAllocator<const MAX_SLOTS: usize = 16> {
    pub atlas_resolution: u32,
    pub grid_dim: u32,
    pub allocated_count: usize,
    pub slots: [SpotPointShadowAtlasSlot; MAX_SLOTS],
}

impl<const MAX_SLOTS: usize> ShadowAtlasAllocator<MAX_SLOTS> {
    #[inline]
    pub fn new(atlas_resolution: u32, grid_dim: u32) -> Self {
        Self {
            atlas_resolution: atlas_resolution.max(256),
            grid_dim: grid_dim.max(1),
            allocated_count: 0,
            slots: [bytemuck::Zeroable::zeroed(); MAX_SLOTS],
        }
    }

    #[inline]
    pub fn reset(&mut self) {
        self.allocated_count = 0;
    }

    /// Allocates the next tile in the `grid_dim x grid_dim` shadow atlas for a local light caster.
    #[inline]
    pub fn allocate_slot(
        &mut self,
        light_view_projection: [[f32; 4]; 4],
        light_index: u32,
        face_index: u32,
        receiver_bias: f32,
    ) -> Option<SpotPointShadowAtlasSlot> {
        let max_tiles = (self.grid_dim as usize)
            .saturating_mul(self.grid_dim as usize)
            .min(MAX_SLOTS);
        if self.allocated_count >= max_tiles {
            return None;
        }
        let idx = self.allocated_count;
        self.allocated_count += 1;
        let gx = (idx as u32) % self.grid_dim;
        let gy = (idx as u32) / self.grid_dim;
        let scale = 1.0 / (self.grid_dim as f32);
        let slot = SpotPointShadowAtlasSlot {
            light_view_projection,
            atlas_uv_rect: [gx as f32 * scale, gy as f32 * scale, scale, scale],
            light_and_bias_params: [light_index as f32, face_index as f32, receiver_bias, 1.0],
        };
        self.slots[idx] = slot;
        Some(slot)
    }
}

/// Builds a right-handed `[0, 1]` depth perspective view-projection matrix for a spotlight shadow tile.
#[inline]
pub fn spot_light_view_projection(
    position: [f32; 3],
    direction: [f32; 3],
    outer_cone_cos: f32,
    radius: f32,
) -> [[f32; 4]; 4] {
    let dir = normalize_or(direction, [0.0, -1.0, 0.0]);
    let up = if dir[1].abs() > 0.96 {
        [0.0, 0.0, 1.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let target = add(position, dir);
    let view = crate::spatial_math::camera::look_at_rh(position, target, up);
    let half_angle = outer_cone_cos.clamp(0.05, 0.998).acos();
    let tan_half_fov = (half_angle * 1.04).clamp(0.08, 1.48).tan();
    let far = if radius.is_finite() {
        radius.max(0.5)
    } else {
        12.0
    };
    let near = (far * 0.02).clamp(0.05, 0.25);
    let proj = crate::spatial_math::camera::perspective_rh_zo(tan_half_fov, 1.0, near, far);
    crate::spatial_math::camera::mat4_mul_col(proj, view)
}

/// Builds a right-handed `[0, 1]` depth `90°` perspective view-projection matrix for one of the 6
/// omnidirectional point-light cubemap faces (`0:+X, 1:-X, 2:+Y, 3:-Y, 4:+Z, 5:-Z`).
#[inline]
pub fn point_light_face_view_projection(
    position: [f32; 3],
    face_index: u32,
    radius: f32,
) -> [[f32; 4]; 4] {
    const FACE_DIRS: [[f32; 3]; 6] = [
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
    ];
    const FACE_UPS: [[f32; 3]; 6] = [
        [0.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, -1.0],
        [0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
    ];
    let idx = (face_index as usize).min(5);
    let target = add(position, FACE_DIRS[idx]);
    let view = crate::spatial_math::camera::look_at_rh(position, target, FACE_UPS[idx]);
    let far = if radius.is_finite() {
        radius.max(0.5)
    } else {
        12.0
    };
    let near = (far * 0.02).clamp(0.05, 0.25);
    let proj = crate::spatial_math::camera::perspective_rh_zo(1.0, 1.0, near, far);
    crate::spatial_math::camera::mat4_mul_col(proj, view)
}


/// Build a right-handed, zero-to-one depth projection for a bounded scene sphere. The light-view
/// centre is snapped to shadow texels, preventing sub-texel motion from making the entire shadow
/// edge shimmer. All work is fixed-size and allocation-free.
#[cfg(test)]
pub fn stabilized_sun_view_projection(
    sun_direction: [f32; 3],
    bounds_center: [f32; 3],
    bounds_extent: [f32; 3],
    resolution: u32,
) -> [[f32; 4]; 4] {
    let direction = normalize_or(sun_direction, [0.45, 0.8, 0.55]);
    let radius = (bounds_extent[0]
        .hypot(bounds_extent[1])
        .hypot(bounds_extent[2])
        * 0.5)
        .max(0.25)
        * 1.05;
    let extent = radius.max(0.25);
    let up = if direction[1].abs() > 0.94 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let right = normalize_or(cross(direction, up), [1.0, 0.0, 0.0]);
    let light_up = cross(right, direction);
    let texel_world = 2.0 * extent / resolution.max(1) as f32;
    let center_x = dot(bounds_center, right);
    let center_y = dot(bounds_center, light_up);
    let snapped_x = (center_x / texel_world).round() * texel_world;
    let snapped_y = (center_y / texel_world).round() * texel_world;
    let center = add(
        bounds_center,
        add(
            scale(right, snapped_x - center_x),
            scale(light_up, snapped_y - center_y),
        ),
    );
    // Construct the world-to-shadow transform directly. Building a look-at matrix and
    // multiplying it by the projection reintroduces sub-ULP centre motion after snapping.
    let far = extent * 4.0 + 2.0;
    let near = 0.1;
    let eye_offset = extent * 2.0 + 1.0;
    let mut matrix = [[0.0; 4]; 4];
    for axis in 0..3 {
        matrix[axis][0] = right[axis] / extent;
        matrix[axis][1] = light_up[axis] / extent;
        // Points farther along the light direction are nearer the light eye, so their
        // zero-to-one depth must decrease (wgpu's depth test uses Less).
        matrix[axis][2] = -direction[axis] / (far - near);
    }
    matrix[3][0] = -snapped_x / extent;
    matrix[3][1] = -snapped_y / extent;
    matrix[3][2] = (dot(direction, center) + eye_offset - near) / (far - near);
    matrix[3][3] = 1.0;
    matrix
}

