//! Allocation-free sun-shadow fitting. Kept independent from wgpu resources so its numeric
//! invariants can run in a tiny host test harness even when native GPU linking is unavailable.

pub const SHADOW_RESOLUTION_CANDIDATES: [u32; 3] = [1024, 512, 256];
pub const CSM_4_RESOLUTION_CANDIDATES: [u32; 3] = [2048, 1024, 512];
pub const LOCAL_SHADOW_ATLAS_RESOLUTION_CANDIDATES: [u32; 3] = [2048, 1024, 512];
pub const LOCAL_SHADOW_ATLAS_GRID_DIM: u32 = 4;
pub const MAX_LOCAL_SHADOW_SLOTS: usize = 8;
pub const SHADOW_CASCADE_COUNT: usize = 2;
pub const CSM_4_CASCADE_COUNT: usize = 4;

/// Practical Split Scheme (PSSM) 4-cascade logarithmic/uniform split distances:
/// $$z_i = \lambda \, n \left(\frac{f}{n}\right)^{i/4} + (1 - \lambda)\left(n + (f - n)\frac{i}{4}\right), \quad i \in \{1, 2, 3, 4\}$$
///
/// Purely stack-resident (`HotZeroHeap`).
#[inline]
pub fn compute_csm_4_splits_zero_heap(
    near: f32,
    far: f32,
    lambda: f32,
) -> [f32; CSM_4_CASCADE_COUNT] {
    let n = if near.is_finite() {
        near.max(0.05)
    } else {
        0.1
    };
    let f = if far.is_finite() {
        far.max(n + 4.0)
    } else {
        200.0
    };
    let l = if lambda.is_finite() {
        lambda.clamp(0.0, 1.0)
    } else {
        0.75
    };
    let ratio = f / n;
    std::array::from_fn(|idx| {
        let frac = (idx + 1) as f32 / (CSM_4_CASCADE_COUNT as f32);
        let z_log = n * ratio.powf(frac);
        let z_uni = n + (f - n) * frac;
        l * z_log + (1.0 - l) * z_uni
    })
}

/// Computes the active cascade index (`0..3`), next cascade index (`0..3`), and smooth transition
/// blend weight $\alpha \in [0, 1]$ across the cascade overlap band (`blend_band_fraction`, e.g. `0.10`)
/// to eliminate hard CSM split seams.
#[inline]
pub fn csm_cascade_blend_factor(
    view_depth: f32,
    near: f32,
    splits: &[f32; CSM_4_CASCADE_COUNT],
    blend_band_fraction: f32,
) -> (usize, usize, f32) {
    let d = if view_depth.is_finite() {
        view_depth.max(0.0)
    } else {
        0.0
    };
    let band_frac = if blend_band_fraction.is_finite() {
        blend_band_fraction.clamp(0.01, 0.45)
    } else {
        0.10
    };
    let mut prev_split = near.max(0.05);
    for i in 0..CSM_4_CASCADE_COUNT {
        let split_end = splits[i];
        if d <= split_end || i + 1 == CSM_4_CASCADE_COUNT {
            if i + 1 < CSM_4_CASCADE_COUNT {
                let span = (split_end - prev_split).max(1e-3);
                let band_start = split_end - span * band_frac;
                if d > band_start {
                    let t = ((d - band_start) / (span * band_frac)).clamp(0.0, 1.0);
                    let smooth = t * t * (3.0 - 2.0 * t);
                    return (i, i + 1, smooth);
                }
            }
            return (i, i, 0.0);
        }
        prev_split = split_end;
    }
    (CSM_4_CASCADE_COUNT - 1, CSM_4_CASCADE_COUNT - 1, 0.0)
}

/// Computes 4 texel-snapped orthographic sun view-projection matrices for 4-cascade CSM using a
/// default `45°` vertical FOV (see [`camera_csm_4_sun_view_projections_with_fov`] for live FOV).
#[allow(clippy::too_many_arguments)]
pub fn camera_csm_4_sun_view_projections(
    sun_direction: [f32; 3],
    eye: [f32; 3],
    forward: [f32; 3],
    scene_center: [f32; 3],
    scene_extent: [f32; 3],
    aspect: f32,
    near: f32,
    far: f32,
    lambda: f32,
    resolution: u32,
) -> (
    [[[f32; 4]; 4]; CSM_4_CASCADE_COUNT],
    [f32; CSM_4_CASCADE_COUNT],
) {
    camera_csm_4_sun_view_projections_with_fov(
        sun_direction,
        eye,
        forward,
        scene_center,
        scene_extent,
        aspect,
        near,
        far,
        lambda,
        45.0_f32.to_radians(),
        resolution,
    )
}

/// Computes 4 texel-snapped orthographic sun view-projection matrices for 4-cascade CSM using the
/// active camera vertical field of view (`fov_y_rad`).
#[allow(clippy::too_many_arguments)]
pub fn camera_csm_4_sun_view_projections_with_fov(
    sun_direction: [f32; 3],
    eye: [f32; 3],
    forward: [f32; 3],
    scene_center: [f32; 3],
    scene_extent: [f32; 3],
    aspect: f32,
    near: f32,
    far: f32,
    lambda: f32,
    fov_y_rad: f32,
    resolution: u32,
) -> (
    [[[f32; 4]; 4]; CSM_4_CASCADE_COUNT],
    [f32; CSM_4_CASCADE_COUNT],
) {
    let forward = normalize_or(forward, [0.0, 0.0, -1.0]);
    let aspect = if aspect.is_finite() {
        aspect.max(0.1)
    } else {
        1.0
    };
    let n = if near.is_finite() {
        near.max(0.05)
    } else {
        0.05
    };
    let splits = compute_csm_4_splits_zero_heap(n, far, lambda);
    let mut matrices = [[[0.0; 4]; 4]; CSM_4_CASCADE_COUNT];
    let mut slice_near = n;
    for i in 0..CSM_4_CASCADE_COUNT {
        let slice_far = splits[i];
        let overlap = ((slice_far - slice_near) * 0.10).clamp(0.25, 6.0);
        let eff_near = if i == 0 {
            slice_near
        } else {
            (slice_near - overlap).max(n)
        };
        let eff_far = slice_far + overlap;
        matrices[i] = camera_slice_sun_view_projection_with_fov(
            sun_direction,
            eye,
            forward,
            aspect,
            eff_near,
            eff_far,
            scene_center,
            scene_extent,
            fov_y_rad,
            resolution,
        );
        slice_near = slice_far;
    }
    (matrices, splits)
}

/// Fit near/far camera ranges into stable sun maps. The enclosing sphere is rotation invariant;
/// the transformed scene sphere is included so this single-mesh path does not clip casters merely
/// because they sit outside the receiver frustum. All math is bounded and allocation-free.
pub fn camera_range_sun_view_projections(
    sun_direction: [f32; 3],
    eye: [f32; 3],
    forward: [f32; 3],
    scene_center: [f32; 3],
    scene_extent: [f32; 3],
    aspect: f32,
    split: f32,
    far: f32,
    resolution: u32,
) -> [[[f32; 4]; 4]; SHADOW_CASCADE_COUNT] {
    let forward = normalize_or(forward, [0.0, 0.0, -1.0]);
    let aspect = if aspect.is_finite() {
        aspect.max(0.1)
    } else {
        1.0
    };
    let split = if split.is_finite() {
        split.clamp(4.0, 96.0)
    } else {
        24.0
    };
    let far = if far.is_finite() {
        far.max(split + 1.0)
    } else {
        200.0
    };
    let overlap = (split * 0.08).clamp(0.5, 4.0);
    let ranges = [[0.05, split + overlap], [split - overlap, far]];
    let mut matrices = [[[0.0; 4]; 4]; SHADOW_CASCADE_COUNT];
    for (index, range) in ranges.iter().copied().enumerate() {
        matrices[index] = camera_slice_sun_view_projection(
            sun_direction,
            eye,
            forward,
            aspect,
            range[0],
            range[1],
            scene_center,
            scene_extent,
            resolution,
        );
    }
    matrices
}

fn camera_slice_sun_view_projection(
    sun_direction: [f32; 3],
    eye: [f32; 3],
    camera_forward: [f32; 3],
    aspect: f32,
    near: f32,
    far: f32,
    scene_center: [f32; 3],
    scene_extent: [f32; 3],
    resolution: u32,
) -> [[f32; 4]; 4] {
    camera_slice_sun_view_projection_with_fov(
        sun_direction,
        eye,
        camera_forward,
        aspect,
        near,
        far,
        scene_center,
        scene_extent,
        45.0_f32.to_radians(),
        resolution,
    )
}

#[allow(clippy::too_many_arguments)]
fn camera_slice_sun_view_projection_with_fov(
    sun_direction: [f32; 3],
    eye: [f32; 3],
    camera_forward: [f32; 3],
    aspect: f32,
    near: f32,
    far: f32,
    scene_center: [f32; 3],
    scene_extent: [f32; 3],
    fov_y_rad: f32,
    resolution: u32,
) -> [[f32; 4]; 4] {
    let direction = normalize_or(sun_direction, [0.45, 0.8, 0.55]);
    let light_up_hint = if direction[1].abs() > 0.94 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let light_right = normalize_or(cross(direction, light_up_hint), [1.0, 0.0, 0.0]);
    let light_up = cross(light_right, direction);
    let camera_forward = normalize_or(camera_forward, [0.0, 0.0, -1.0]);
    let camera_up_hint = if camera_forward[1].abs() > 0.94 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let camera_right = normalize_or(cross(camera_forward, camera_up_hint), [1.0, 0.0, 0.0]);
    let camera_up = cross(camera_right, camera_forward);
    let fov = if fov_y_rad.is_finite() {
        fov_y_rad.clamp(0.15, 2.6)
    } else {
        45.0_f32.to_radians()
    };
    let tan_half_fov = (fov * 0.5).tan();
    let mut min_depth = f32::INFINITY;
    let mut max_depth = f32::NEG_INFINITY;

    // Rotation-invariant bounding sphere around the 8 frustum-slice corners prevents
    // shadow-edge swimming whenever the camera yaws or pitches.
    let mut sphere_center = [0.0_f32; 3];
    let mut slice_corners = [[0.0_f32; 3]; 8];
    for corner in 0..8 {
        let distance = if corner & 4 == 0 { near } else { far };
        let horizontal = if corner & 1 == 0 { -1.0 } else { 1.0 };
        let vertical = if corner & 2 == 0 { -1.0 } else { 1.0 };
        let half_height = distance * tan_half_fov;
        let point = add(
            add(eye, scale(camera_forward, distance)),
            add(
                scale(camera_right, horizontal * half_height * aspect),
                scale(camera_up, vertical * half_height),
            ),
        );
        slice_corners[corner] = point;
        sphere_center = add(sphere_center, point);
        let depth = dot(point, direction);
        min_depth = min_depth.min(depth);
        max_depth = max_depth.max(depth);
    }
    sphere_center = scale(sphere_center, 1.0 / 8.0);
    let mut sphere_radius = 0.25_f32;
    for point in &slice_corners {
        let dx = point[0] - sphere_center[0];
        let dy = point[1] - sphere_center[1];
        let dz = point[2] - sphere_center[2];
        sphere_radius = sphere_radius.max((dx * dx + dy * dy + dz * dz).sqrt());
    }
    // Round up slightly for texel-snap headroom.
    let half_extent = ((sphere_radius * 1.04) * 16.0).ceil() / 16.0;

    // Full scene sphere extends light-depth coverage so casters outside the camera slice
    // still cast into it without inflating the cascade's XY texel footprint.
    let scene_radius = (scene_extent[0]
        .hypot(scene_extent[1])
        .hypot(scene_extent[2])
        * 0.5)
        .max(0.25)
        * 1.05
        + 2.0;
    let scene_depth = dot(scene_center, direction);
    min_depth = min_depth.min(scene_depth - scene_radius);
    max_depth = max_depth.max(scene_depth + scene_radius);

    let center_x = dot(sphere_center, light_right);
    let center_y = dot(sphere_center, light_up);
    let texel_world = 2.0 * half_extent / resolution.max(1) as f32;
    let snapped_x = (center_x / texel_world).round() * texel_world;
    let snapped_y = (center_y / texel_world).round() * texel_world;
    let depth_range = (max_depth - min_depth).max(0.25);

    let mut matrix = [[0.0; 4]; 4];
    for axis in 0..3 {
        matrix[axis][0] = light_right[axis] / half_extent;
        matrix[axis][1] = light_up[axis] / half_extent;
        matrix[axis][2] = -direction[axis] / depth_range;
    }
    matrix[3][0] = -snapped_x / half_extent;
    matrix[3][1] = -snapped_y / half_extent;
    matrix[3][2] = max_depth / depth_range;
    matrix[3][3] = 1.0;
    matrix
}

/// Return true only when a model-space AABB is provably outside this orthographic shadow clip.
/// Invalid bounds or non-finite transforms fail open so culling can never remove a possible caster.
pub fn aabb_outside_shadow_clip(
    bounds_min: [f32; 3],
    bounds_max: [f32; 3],
    light_view_projection: [[f32; 4]; 4],
    model: [[f32; 4]; 4],
) -> bool {
    if bounds_min
        .iter()
        .chain(bounds_max.iter())
        .chain(light_view_projection.iter().flatten())
        .chain(model.iter().flatten())
        .any(|value| !value.is_finite())
        || (0..3).any(|axis| bounds_min[axis] > bounds_max[axis])
    {
        return false;
    }

    let mut outside = [true; 6];
    for corner in 0..8 {
        let point = [
            if corner & 1 == 0 {
                bounds_min[0]
            } else {
                bounds_max[0]
            },
            if corner & 2 == 0 {
                bounds_min[1]
            } else {
                bounds_max[1]
            },
            if corner & 4 == 0 {
                bounds_min[2]
            } else {
                bounds_max[2]
            },
        ];
        let world = transform_point(model, [point[0], point[1], point[2], 1.0]);
        let clip = transform_point(light_view_projection, world);
        let [x, y, z, w] = clip;
        if !clip.iter().all(|value| value.is_finite()) || w <= 1e-6 {
            return false;
        }
        outside[0] &= x < -w;
        outside[1] &= x > w;
        outside[2] &= y < -w;
        outside[3] &= y > w;
        outside[4] &= z < 0.0;
        outside[5] &= z > w;
    }
    outside
        .into_iter()
        .any(|all_corners_outside| all_corners_outside)
}

fn transform_point(matrix: [[f32; 4]; 4], point: [f32; 4]) -> [f32; 4] {
    std::array::from_fn(|row| {
        (0..4)
            .map(|column| matrix[column][row] * point[column])
            .sum()
    })
}

fn normalize_or(value: [f32; 3], fallback: [f32; 3]) -> [f32; 3] {
    let length = dot(value, value).sqrt();
    if length.is_finite() && length > 1e-6 {
        scale(value, length.recip())
    } else {
        fallback
    }
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn add(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
fn scale(a: [f32; 3], factor: f32) -> [f32; 3] {
    [a[0] * factor, a[1] * factor, a[2] * factor]
}

#[cfg(test)]
#[path = "shadow_math_tests.rs"]
mod tests;

#[path = "shadow_receiver.rs"]
mod receiver;
pub use receiver::{
    receiver_compare_depth, receiver_plane_gradient, ReceiverPlane, RECEIVER_DEPTH_EPSILON,
};

#[path = "shadow_math_local.rs"]
mod shadow_math_local;
pub use shadow_math_local::{
    point_light_face_view_projection, spot_light_view_projection, ShadowAtlasAllocator,
    SpotPointShadowAtlasSlot,
};
#[cfg(test)]
pub use shadow_math_local::stabilized_sun_view_projection;
