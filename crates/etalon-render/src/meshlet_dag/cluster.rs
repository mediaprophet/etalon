//! Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.
//!
//! GPU `MSHL` v2 meshlet cluster records, screen-space error projection, and cut validation
//! (`WP-SOTA-14`).

use bytemuck::{Pod, Zeroable};

/// Canonical root parent-error sentinel matching `meshlet_cut.wgsl`.
pub const MESHLET_ROOT_ERROR_SENTINEL: f32 = 1.0e30;

/// Cull flag enabling normal-cone backface culling (`sin(half_angle)` in `(0.0, 1.0)`).
pub const MESHLET_FLAG_CONE_CULL: u32 = 1;

/// Cull flag enabling conservative sub-pixel projected diameter culling.
pub const MESHLET_FLAG_SUBPIXEL_CULL: u32 = 2;

/// Validation error for malformed `MeshletClusterGpu` descriptors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MeshletValidationError {
    InvalidSphere,
    InvalidErrorBound,
    NonMonotonicError,
    EmptyCluster,
    SiblingCutMismatch,
}

/// 80-byte GPU meshlet cluster record evaluated by `meshlet_cut.wgsl`.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct MeshletClusterGpu {
    /// Group error bounding sphere `[cx, cy, cz, radius_m]` shared by all siblings in `group_id`.
    pub group_error_sphere: [f32; 4],
    /// Parent group error bounding sphere `[cx, cy, cz, radius_m]` (identical to parent's `group_error_sphere`).
    pub parent_error_sphere: [f32; 4],
    /// `[lod_error_self_m, lod_error_parent_m, sin_half_angle_cutoff, packed_snorm8x3_axis]`.
    /// Cone culling is disabled when `sin_half_angle_cutoff <= 0.0` or `>= 1.0`.
    pub error_params: [f32; 4],
    /// `[first_index, index_count, lod_level, cohort_id]`.
    pub draw_meta: [u32; 4],
    /// `[group_id, parent_group_id, cluster_id, material_slot]`.
    pub dag_meta: [u32; 4],
}

const _: [(); 80] = [(); std::mem::size_of::<MeshletClusterGpu>()];
const _: [(); 16] = [(); std::mem::align_of::<MeshletClusterGpu>()];

impl MeshletClusterGpu {
    /// Fail-closed validation of sphere finiteness, non-empty index range, and strict DAG error
    /// monotonicity (`lod_error_parent_m > lod_error_self_m`, or root sentinel `>= 1e20`).
    pub fn validate(&self) -> Result<(), MeshletValidationError> {
        if !self.group_error_sphere.iter().all(|v| v.is_finite())
            || self.group_error_sphere[3] < 0.0
            || !self.parent_error_sphere.iter().all(|v| v.is_finite())
            || self.parent_error_sphere[3] < 0.0
        {
            return Err(MeshletValidationError::InvalidSphere);
        }
        let err_self = self.error_params[0];
        let err_parent = self.error_params[1];
        if !err_self.is_finite() || err_self < 0.0 || err_parent.is_nan() || err_parent < 0.0 {
            return Err(MeshletValidationError::InvalidErrorBound);
        }
        let is_root = self.dag_meta[1] == u32::MAX;
        if is_root {
            if err_parent < 1.0e20 && !err_parent.is_infinite() {
                return Err(MeshletValidationError::NonMonotonicError);
            }
        } else if !err_parent.is_finite() || err_parent <= err_self {
            return Err(MeshletValidationError::NonMonotonicError);
        }
        if self.draw_meta[1] == 0 || !self.draw_meta[1].is_multiple_of(3) {
            return Err(MeshletValidationError::EmptyCluster);
        }
        Ok(())
    }
}

/// Validates every GPU cluster record and enforces identical parent cut parameters across sibling
/// clusters within each `group_id` so the GPU cut remains strictly watertight.
pub fn validate_meshlet_clusters_monotonic(
    clusters: &[MeshletClusterGpu],
) -> Result<(), MeshletValidationError> {
    let mut sibling_sig: std::collections::HashMap<u32, (u32, [u32; 4], [u32; 4], u32, u32)> =
        std::collections::HashMap::new();
    for c in clusters {
        c.validate()?;
        let sig = (
            c.dag_meta[1],
            c.group_error_sphere.map(f32::to_bits),
            c.parent_error_sphere.map(f32::to_bits),
            c.error_params[0].to_bits(),
            c.error_params[1].to_bits(),
        );
        if let Some(&prev) = sibling_sig.get(&c.dag_meta[0]) {
            if prev != sig {
                return Err(MeshletValidationError::SiblingCutMismatch);
            }
        } else {
            sibling_sig.insert(c.dag_meta[0], sig);
        }
    }
    Ok(())
}

/// 64-byte uniform controlling `meshlet_cut.wgsl`.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct MeshletCutUniform {
    /// `xyz` = camera eye position (m), `w` = `0.5 * viewport_height_px / tan(0.5 * fov_y_rad)`.
    pub camera_pos_and_proj_scale: [f32; 4],
    /// `x` = screen-space error threshold in pixels, `y` = `min_subpixel_px`, `zw` = reserved.
    pub error_params: [f32; 4],
    /// `[cluster_count, uses_first_instance, 0, 0]`.
    pub counts: [u32; 4],
    /// `x` = cull flags (`MESHLET_FLAG_*`), `yzw` = reserved.
    pub reserved: [u32; 4],
}

const _: [(); 64] = [(); std::mem::size_of::<MeshletCutUniform>()];
const _: [(); 16] = [(); std::mem::align_of::<MeshletCutUniform>()];

/// 32-byte GPU readback counters written atomically by `meshlet_cut.wgsl`.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct MeshletCutCountersGpu {
    pub selected_clusters: u32,
    pub selected_triangles: u32,
    pub max_error_px_milli: u32,
    pub total_clusters: u32,
    pub lod_counts: [u32; 4],
}

const _: [(); 32] = [(); std::mem::size_of::<MeshletCutCountersGpu>()];
const _: [(); 16] = [(); std::mem::align_of::<MeshletCutCountersGpu>()];

/// Canonical Anvil hardware tier screen-space geometric error thresholds (pixels).
#[inline]
pub const fn meshlet_error_threshold_px_for_tier(tier: u32) -> f32 {
    match tier {
        0 | 1 => 4.0,
        2 => 2.0,
        3 => 1.0,
        4 => 0.75,
        _ => 0.5,
    }
}

/// Packs `(lod_level, cluster_id)` into `GpuInstanceRecord::_padding` for `mesh.wgsl` `LodHeatmap`.
#[inline]
pub const fn pack_meshlet_lod_tag(lod_level: u32, cluster_id: u32) -> u32 {
    let lod_nibble = if lod_level > 14 { 15 } else { lod_level + 1 };
    (lod_nibble & 0xF) | ((cluster_id & 0xFFFF) << 8)
}

/// Computes perspective projection scale `0.5 * viewport_height_px / tan(0.5 * fov_y_rad)`.
#[inline]
pub fn meshlet_projection_scale(viewport_height_px: f32, fov_y_rad: f32) -> f32 {
    let half_tan = (0.5 * fov_y_rad.clamp(0.05, std::f32::consts::PI - 0.05)).tan();
    0.5 * viewport_height_px.max(1.0) / half_tan.max(1.0e-4)
}

/// Projects a bounding-sphere geometric error (m) to screen-space pixels, matching `meshlet_cut.wgsl`.
#[inline]
pub fn project_meshlet_error_px(
    sphere: [f32; 4],
    error_m: f32,
    camera_pos: [f32; 3],
    proj_scale: f32,
) -> f32 {
    if !error_m.is_finite() || error_m >= 1.0e20 {
        return MESHLET_ROOT_ERROR_SENTINEL;
    }
    if error_m <= 0.0 {
        return 0.0;
    }
    let safe_proj = if proj_scale.is_finite() && proj_scale > 0.0 {
        proj_scale
    } else {
        1.0
    };
    let dx = sphere[0] - camera_pos[0];
    let dy = sphere[1] - camera_pos[1];
    let dz = sphere[2] - camera_pos[2];
    let dist = ((dx * dx + dy * dy + dz * dz).sqrt() - sphere[3].max(0.0)).max(1.0e-3);
    (error_m / dist) * safe_proj
}

#[inline]
fn decode_packed_cone_axis(packed_bits: u32) -> [f32; 3] {
    let ix = ((packed_bits << 24) as i32) >> 24;
    let iy = ((packed_bits << 16) as i32) >> 24;
    let iz = ((packed_bits << 8) as i32) >> 24;
    let s = 1.0 / 127.0;
    [ix as f32 * s, iy as f32 * s, iz as f32 * s]
}

#[inline]
fn is_meshlet_cone_backface(cone_axis: [f32; 3], cone_cutoff: f32, view_dir: [f32; 3]) -> bool {
    if !(cone_cutoff > 0.0 && cone_cutoff < 1.0) {
        return false;
    }
    let axis_len_sq =
        cone_axis[0] * cone_axis[0] + cone_axis[1] * cone_axis[1] + cone_axis[2] * cone_axis[2];
    let view_len_sq =
        view_dir[0] * view_dir[0] + view_dir[1] * view_dir[1] + view_dir[2] * view_dir[2];
    if !(axis_len_sq > 1.0e-6 && view_len_sq > 1.0e-6) {
        return false;
    }
    let inv_a = 1.0 / axis_len_sq.sqrt();
    let inv_v = 1.0 / view_len_sq.sqrt();
    let dot = (cone_axis[0] * view_dir[0]
        + cone_axis[1] * view_dir[1]
        + cone_axis[2] * view_dir[2])
        * inv_a
        * inv_v;
    dot > cone_cutoff
}

#[inline]
fn is_meshlet_subpixel(sphere: [f32; 4], cam_pos: [f32; 3], proj_scale: f32, min_px: f32) -> bool {
    if !(min_px > 0.0 && proj_scale > 0.0) {
        return false;
    }
    let radius = sphere[3].max(0.0);
    let dx = sphere[0] - cam_pos[0];
    let dy = sphere[1] - cam_pos[1];
    let dz = sphere[2] - cam_pos[2];
    let dist = (dx * dx + dy * dy + dz * dz).sqrt();
    if dist <= radius + 1.0e-3 {
        return false;
    }
    let projected_diameter_px = (2.0 * radius / (dist - radius)) * proj_scale;
    projected_diameter_px < min_px
}

/// Deterministic CPU mirror of `meshlet_cut.wgsl` for compute-less or non-`INDIRECT_FIRST_INSTANCE`
/// backends and parity tests.
pub fn cpu_select_meshlet_cut(
    clusters: &[MeshletClusterGpu],
    uniform: &MeshletCutUniform,
) -> (Vec<[u32; 5]>, MeshletCutCountersGpu) {
    let cam = [
        uniform.camera_pos_and_proj_scale[0],
        uniform.camera_pos_and_proj_scale[1],
        uniform.camera_pos_and_proj_scale[2],
    ];
    let proj_scale = uniform.camera_pos_and_proj_scale[3];
    let threshold = uniform.error_params[0].max(0.0);
    let min_subpixel_px = uniform.error_params[1];
    let uses_first = uniform.counts[1] != 0;
    let cull_flags = uniform.reserved[0];

    let mut cmds = Vec::with_capacity(clusters.len());
    let mut counters = MeshletCutCountersGpu {
        total_clusters: clusters.len() as u32,
        ..Default::default()
    };

    for (idx, c) in clusters.iter().enumerate() {
        let err_self =
            project_meshlet_error_px(c.group_error_sphere, c.error_params[0], cam, proj_scale);
        let err_parent =
            project_meshlet_error_px(c.parent_error_sphere, c.error_params[1], cam, proj_scale);

        let mut culled = false;
        if (cull_flags & MESHLET_FLAG_SUBPIXEL_CULL) != 0
            && is_meshlet_subpixel(c.group_error_sphere, cam, proj_scale, min_subpixel_px)
        {
            culled = true;
        }
        if !culled && (cull_flags & MESHLET_FLAG_CONE_CULL) != 0 {
            let cutoff = c.error_params[2];
            if cutoff > 0.0 && cutoff < 1.0 {
                let cone_axis = decode_packed_cone_axis(c.error_params[3].to_bits());
                let dx = c.group_error_sphere[0] - cam[0];
                let dy = c.group_error_sphere[1] - cam[1];
                let dz = c.group_error_sphere[2] - cam[2];
                let dist = (dx * dx + dy * dy + dz * dz).sqrt();
                let radius = c.group_error_sphere[3].max(0.0);
                if dist > radius + 1.0e-3 {
                    let effective_cutoff = cutoff + (radius / dist);
                    let inv_d = 1.0 / dist;
                    if effective_cutoff < 1.0
                        && is_meshlet_cone_backface(
                            cone_axis,
                            effective_cutoff,
                            [dx * inv_d, dy * inv_d, dz * inv_d],
                        )
                    {
                        culled = true;
                    }
                }
            }
        }

        if !culled && err_self <= threshold && err_parent > threshold && c.draw_meta[1] > 0 {
            let first_instance = if uses_first { idx as u32 } else { 0 };
            cmds.push([c.draw_meta[1], 1, c.draw_meta[0], 0, first_instance]);
            counters.selected_clusters = counters.selected_clusters.saturating_add(1);
            counters.selected_triangles = counters
                .selected_triangles
                .saturating_add(c.draw_meta[1] / 3);
            let lod_bucket = (c.draw_meta[2] as usize).min(3);
            counters.lod_counts[lod_bucket] = counters.lod_counts[lod_bucket].saturating_add(1);
            let err_milli = (err_self.clamp(0.0, 1.0e6) * 1000.0).round() as u32;
            counters.max_error_px_milli = counters.max_error_px_milli.max(err_milli);
        } else {
            cmds.push([0, 0, 0, 0, 0]);
        }
    }
    (cmds, counters)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pack_snorm8x3(x: i8, y: i8, z: i8) -> f32 {
        let bits = (x as u8 as u32) | ((y as u8 as u32) << 8) | ((z as u8 as u32) << 16);
        f32::from_bits(bits)
    }

    #[test]
    fn cpu_cut_matches_wgsl_cone_and_subpixel_cull_conventions() {
        let uniform = MeshletCutUniform {
            camera_pos_and_proj_scale: [0.0, 0.0, 0.0, 500.0],
            error_params: [10.0, 2.0, 0.0, 0.0],
            counts: [5, 1, 0, 0],
            reserved: [MESHLET_FLAG_CONE_CULL | MESHLET_FLAG_SUBPIXEL_CULL, 0, 0, 0],
        };
        let base_meta = [0, 36, 0, 0];
        let clusters = [
            // 0: Strictly backfacing cone (axis = -Z, view = -Z, dot = 1.0 > 0.5 + 0.1).
            MeshletClusterGpu {
                group_error_sphere: [0.0, 0.0, -10.0, 1.0],
                parent_error_sphere: [0.0, 0.0, -10.0, 1.0],
                error_params: [0.0, MESHLET_ROOT_ERROR_SENTINEL, 0.5, pack_snorm8x3(0, 0, -127)],
                draw_meta: base_meta,
                dag_meta: [0, u32::MAX, 0, 0],
            },
            // 1: Grazing cone saved by radius/dist slack (dot = 0.6 in (0.5, 0.7]).
            MeshletClusterGpu {
                group_error_sphere: [0.0, 0.0, -10.0, 2.0],
                parent_error_sphere: [0.0, 0.0, -10.0, 2.0],
                error_params: [0.0, MESHLET_ROOT_ERROR_SENTINEL, 0.5, pack_snorm8x3(102, 0, -76)],
                draw_meta: base_meta,
                dag_meta: [1, u32::MAX, 1, 0],
            },
            // 2: Negative cutoff disables culling (never falsely culls).
            MeshletClusterGpu {
                group_error_sphere: [0.0, 0.0, -10.0, 1.0],
                parent_error_sphere: [0.0, 0.0, -10.0, 1.0],
                error_params: [0.0, MESHLET_ROOT_ERROR_SENTINEL, -0.5, pack_snorm8x3(0, 0, -127)],
                draw_meta: base_meta,
                dag_meta: [2, u32::MAX, 2, 0],
            },
            // 3: Front-facing cone (+Z, dot = -1.0) passes cone cull.
            MeshletClusterGpu {
                group_error_sphere: [0.0, 0.0, -10.0, 1.0],
                parent_error_sphere: [0.0, 0.0, -10.0, 1.0],
                error_params: [0.0, MESHLET_ROOT_ERROR_SENTINEL, 0.5, pack_snorm8x3(0, 0, 127)],
                draw_meta: base_meta,
                dag_meta: [3, u32::MAX, 3, 0],
            },
            // 4: Sub-pixel projected diameter (2 * 0.01 / 49.99 * 500 ~= 0.2 px < 2.0 px) culled.
            MeshletClusterGpu {
                group_error_sphere: [0.0, 0.0, -50.0, 0.01],
                parent_error_sphere: [0.0, 0.0, -50.0, 0.01],
                error_params: [0.0, MESHLET_ROOT_ERROR_SENTINEL, 0.0, 0.0],
                draw_meta: base_meta,
                dag_meta: [4, u32::MAX, 4, 0],
            },
        ];

        let (cmds, counters) = cpu_select_meshlet_cut(&clusters, &uniform);
        assert_eq!(cmds[0][1], 0);
        assert_eq!(cmds[1][1], 1);
        assert_eq!(cmds[2][1], 1);
        assert_eq!(cmds[3][1], 1);
        assert_eq!(cmds[4][1], 0);
        assert_eq!(counters.selected_clusters, 3);
    }
}
