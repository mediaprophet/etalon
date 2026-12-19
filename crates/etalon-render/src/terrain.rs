//! Multi-layer height-blended terrain splatting, automatic world-space triplanar cliff mapping,
//! shoreline wetness modulation, and projected world-space decals (`WP-SOTA-09`).
//!
//! Copyright (c) 2026 Timothy Charles Holborn — CC BY-NC-ND 4.0.

use bytemuck::{Pod, Zeroable};

use crate::geo_viewport::tessellation::GeoRenderVertex;

pub const MAX_TERRAIN_LAYERS: usize = 8;
pub const MAX_TERRAIN_DECALS: usize = 16;

/// Packed 32-byte terrain vertex matching `GeoRenderVertex` layout (`pos + normal + splat_uv`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct TerrainVertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
}

impl From<GeoRenderVertex> for TerrainVertex {
    fn from(v: GeoRenderVertex) -> Self {
        Self {
            position: v.pos,
            normal: v.normal,
            uv: v.uv,
        }
    }
}

/// Per-layer shading and height-blend parameters (32 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct TerrainLayerParamsGpu {
    /// `[uv_scale, height_contrast, height_bias, triplanar_strength]`
    pub scale_and_height: [f32; 4],
    /// `[tint_r, tint_g, tint_b, roughness_scale]`
    pub tint_and_roughness: [f32; 4],
}

impl Default for TerrainLayerParamsGpu {
    fn default() -> Self {
        Self {
            scale_and_height: [0.35, 1.0, 0.0, 0.0],
            tint_and_roughness: [1.0, 1.0, 1.0, 1.0],
        }
    }
}

/// Projected world-space decal modifying terrain albedo, roughness, and micro-normal (64 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct TerrainDecalGpu {
    /// `[world_x, world_y, world_z, half_extent_x]`
    pub center_and_radius_x: [f32; 4],
    /// `[cos_yaw, sin_yaw, half_extent_z, half_height_y]`
    pub axis_and_radius_z: [f32; 4],
    /// `[albedo_r, albedo_g, albedo_b, opacity]`
    pub color_and_opacity: [f32; 4],
    /// `[target_roughness, normal_flatten, shape (0=disk, 1=box), edge_softness]`
    pub material_and_shape: [f32; 4],
}

impl TerrainDecalGpu {
    pub fn disk(
        center: [f32; 3],
        radius: f32,
        half_height_y: f32,
        albedo_rgb: [f32; 3],
        opacity: f32,
        target_roughness: f32,
        normal_flatten: f32,
        edge_softness: f32,
    ) -> Self {
        Self {
            center_and_radius_x: [center[0], center[1], center[2], radius.max(0.01)],
            axis_and_radius_z: [1.0, 0.0, radius.max(0.01), half_height_y.max(0.05)],
            color_and_opacity: [
                albedo_rgb[0].clamp(0.0, 1.0),
                albedo_rgb[1].clamp(0.0, 1.0),
                albedo_rgb[2].clamp(0.0, 1.0),
                opacity.clamp(0.0, 1.0),
            ],
            material_and_shape: [
                target_roughness.clamp(0.04, 1.0),
                normal_flatten.clamp(0.0, 1.0),
                0.0,
                edge_softness.clamp(0.02, 0.98),
            ],
        }
    }

    pub fn oriented_box(
        center: [f32; 3],
        half_extents_xz: [f32; 2],
        half_height_y: f32,
        yaw_rad: f32,
        albedo_rgb: [f32; 3],
        opacity: f32,
        target_roughness: f32,
        normal_flatten: f32,
        edge_softness: f32,
    ) -> Self {
        Self {
            center_and_radius_x: [
                center[0],
                center[1],
                center[2],
                half_extents_xz[0].max(0.01),
            ],
            axis_and_radius_z: [
                yaw_rad.cos(),
                yaw_rad.sin(),
                half_extents_xz[1].max(0.01),
                half_height_y.max(0.05),
            ],
            color_and_opacity: [
                albedo_rgb[0].clamp(0.0, 1.0),
                albedo_rgb[1].clamp(0.0, 1.0),
                albedo_rgb[2].clamp(0.0, 1.0),
                opacity.clamp(0.0, 1.0),
            ],
            material_and_shape: [
                target_roughness.clamp(0.04, 1.0),
                normal_flatten.clamp(0.0, 1.0),
                1.0,
                edge_softness.clamp(0.02, 0.98),
            ],
        }
    }
}

/// Complete GPU terrain material & decal uniform buffer (1,344 bytes — well below WebGL2 16 KiB UBO limit).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct TerrainUniformGpu {
    /// `[layer_count, height_blend_depth, cliff_slope_start_cos, cliff_slope_end_cos]`
    pub params0: [f32; 4],
    /// `[cliff_layer_index, water_level_y, wet_band_height, wetness_enabled]`
    pub params1: [f32; 4],
    /// `[wet_albedo_scale, wet_roughness, decal_count, triplanar_sharpness]`
    pub params2: [f32; 4],
    /// `[bounds_min_x, bounds_min_z, inv_size_x, inv_size_z]`
    pub world_bounds: [f32; 4],
    pub layers: [TerrainLayerParamsGpu; MAX_TERRAIN_LAYERS],
    pub decals: [TerrainDecalGpu; MAX_TERRAIN_DECALS],
}

impl Default for TerrainUniformGpu {
    fn default() -> Self {
        Self {
            params0: [
                4.0,
                0.18,
                35.0f32.to_radians().cos(),
                55.0f32.to_radians().cos(),
            ],
            params1: [2.0, 0.0, 0.75, 1.0],
            params2: [0.46, 0.14, 0.0, 4.0],
            world_bounds: [0.0, 0.0, 1.0, 1.0],
            layers: [TerrainLayerParamsGpu::default(); MAX_TERRAIN_LAYERS],
            decals: [TerrainDecalGpu::zeroed(); MAX_TERRAIN_DECALS],
        }
    }
}

/// High-level terrain material configuration compiled into `TerrainUniformGpu`.
#[derive(Clone, Debug)]
pub struct TerrainMaterialConfig {
    pub layer_count: usize,
    pub height_blend_depth: f32,
    pub cliff_slope_start_deg: f32,
    pub cliff_slope_end_deg: f32,
    pub cliff_layer_index: usize,
    pub water_level_y: f32,
    pub wet_band_height: f32,
    pub wetness_enabled: bool,
    pub wet_albedo_scale: f32,
    pub wet_roughness: f32,
    pub triplanar_sharpness: f32,
    pub layers: [TerrainLayerParamsGpu; MAX_TERRAIN_LAYERS],
}

impl Default for TerrainMaterialConfig {
    fn default() -> Self {
        let mut layers = [TerrainLayerParamsGpu::default(); MAX_TERRAIN_LAYERS];
        // Layer 0: Grass / upland meadow
        layers[0].scale_and_height = [0.45, 1.0, 0.0, 0.0];
        // Layer 1: Cobble / gravel transition
        layers[1].scale_and_height = [0.65, 1.25, 0.05, 0.25];
        // Layer 2: Stratified granite cliff rock (full triplanar enabled)
        layers[2].scale_and_height = [0.55, 1.35, 0.08, 1.0];
        // Layer 3: Riverbank silt / damp sediment
        layers[3].scale_and_height = [0.50, 0.90, -0.05, 0.0];
        Self {
            layer_count: 4,
            height_blend_depth: 0.16,
            cliff_slope_start_deg: 34.0,
            cliff_slope_end_deg: 54.0,
            cliff_layer_index: 2,
            water_level_y: 0.0,
            wet_band_height: 0.85,
            wetness_enabled: true,
            wet_albedo_scale: 0.46,
            wet_roughness: 0.14,
            triplanar_sharpness: 4.5,
            layers,
        }
    }
}

impl TerrainMaterialConfig {
    pub fn to_uniform(
        &self,
        bounds_min: [f32; 3],
        bounds_max: [f32; 3],
        decals: &[TerrainDecalGpu],
    ) -> TerrainUniformGpu {
        let layer_count = self.layer_count.clamp(1, MAX_TERRAIN_LAYERS);
        let cliff_layer = self.cliff_layer_index.min(layer_count - 1);
        let start_deg = self.cliff_slope_start_deg.clamp(5.0, 80.0);
        let end_deg = self.cliff_slope_end_deg.clamp(start_deg + 2.0, 88.0);
        let size_x = (bounds_max[0] - bounds_min[0]).abs().max(1e-3);
        let size_z = (bounds_max[2] - bounds_min[2]).abs().max(1e-3);
        let mut decal_arr = [TerrainDecalGpu::zeroed(); MAX_TERRAIN_DECALS];
        let decal_count = decals.len().min(MAX_TERRAIN_DECALS);
        decal_arr[..decal_count].copy_from_slice(&decals[..decal_count]);
        TerrainUniformGpu {
            params0: [
                layer_count as f32,
                self.height_blend_depth.clamp(0.02, 1.0),
                start_deg.to_radians().cos(),
                end_deg.to_radians().cos(),
            ],
            params1: [
                cliff_layer as f32,
                self.water_level_y,
                self.wet_band_height.max(0.05),
                if self.wetness_enabled { 1.0 } else { 0.0 },
            ],
            params2: [
                self.wet_albedo_scale.clamp(0.15, 1.0),
                self.wet_roughness.clamp(0.05, 0.95),
                decal_count as f32,
                self.triplanar_sharpness.clamp(1.0, 12.0),
            ],
            world_bounds: [bounds_min[0], bounds_min[2], 1.0 / size_x, 1.0 / size_z],
            layers: self.layers,
            decals: decal_arr,
        }
    }
}

/// CPU-side terrain mesh input supporting arbitrary heightfields or CDLOD `GeoRenderVertex` meshes.
#[derive(Clone, Debug)]
pub struct TerrainMeshInput {
    pub vertices: Vec<TerrainVertex>,
    pub indices: Vec<u32>,
}

impl TerrainMeshInput {
    pub fn from_geo_vertices(vertices: &[GeoRenderVertex], indices: &[u32]) -> Self {
        Self {
            vertices: vertices.iter().copied().map(TerrainVertex::from).collect(),
            indices: indices.to_vec(),
        }
    }

    /// Generates a regular indexed heightfield grid with central-difference smooth normals.
    pub fn from_heightfield(
        cols: usize,
        rows: usize,
        min_xz: [f32; 2],
        max_xz: [f32; 2],
        mut height_fn: impl FnMut(f32, f32) -> f32,
    ) -> Result<Self, String> {
        if cols < 2 || rows < 2 {
            return Err("terrain heightfield requires at least 2x2 grid".into());
        }
        let mut heights = vec![0.0f32; cols * rows];
        let dx = (max_xz[0] - min_xz[0]) / (cols - 1) as f32;
        let dz = (max_xz[1] - min_xz[1]) / (rows - 1) as f32;
        for r in 0..rows {
            let z = min_xz[1] + r as f32 * dz;
            for c in 0..cols {
                let x = min_xz[0] + c as f32 * dx;
                heights[r * cols + c] = height_fn(x, z);
            }
        }
        let mut vertices = Vec::with_capacity(cols * rows);
        for r in 0..rows {
            let z = min_xz[1] + r as f32 * dz;
            let v = r as f32 / (rows - 1) as f32;
            let r_prev = r.saturating_sub(1);
            let r_next = (r + 1).min(rows - 1);
            let span_z = ((r_next - r_prev) as f32 * dz).max(1e-5);
            for c in 0..cols {
                let x = min_xz[0] + c as f32 * dx;
                let u = c as f32 / (cols - 1) as f32;
                let c_prev = c.saturating_sub(1);
                let c_next = (c + 1).min(cols - 1);
                let span_x = ((c_next - c_prev) as f32 * dx).max(1e-5);
                let dh_dx = (heights[r * cols + c_next] - heights[r * cols + c_prev]) / span_x;
                let dh_dz = (heights[r_next * cols + c] - heights[r_prev * cols + c]) / span_z;
                let nx = -dh_dx;
                let ny = 1.0f32;
                let nz = -dh_dz;
                let inv_len = 1.0 / (nx * nx + ny * ny + nz * nz).sqrt().max(1e-6);
                vertices.push(TerrainVertex {
                    position: [x, heights[r * cols + c], z],
                    normal: [nx * inv_len, ny * inv_len, nz * inv_len],
                    uv: [u, v],
                });
            }
        }
        let mut indices = Vec::with_capacity((cols - 1) * (rows - 1) * 6);
        for r in 0..(rows - 1) {
            for c in 0..(cols - 1) {
                let i00 = (r * cols + c) as u32;
                let i10 = (r * cols + c + 1) as u32;
                let i01 = ((r + 1) * cols + c) as u32;
                let i11 = ((r + 1) * cols + c + 1) as u32;
                // Counter-clockwise winding viewed from +Y
                indices.extend_from_slice(&[i00, i01, i10, i10, i01, i11]);
            }
        }
        Ok(Self { vertices, indices })
    }

    pub fn bounds(&self) -> Option<([f32; 3], [f32; 3])> {
        let first = self.vertices.first()?.position;
        let mut min = first;
        let mut max = first;
        for v in &self.vertices {
            for a in 0..3 {
                min[a] = min[a].min(v.position[a]);
                max[a] = max[a].max(v.position[a]);
            }
        }
        Some((min, max))
    }
}

/// CPU-side multi-layer PBR texture arrays uploaded to `texture_2d_array<f32>` (up to 8 layers).
#[derive(Clone, Debug)]
pub struct TerrainLayerTextures {
    pub width: u32,
    pub height: u32,
    /// Per-layer RGBA8 (sRGB RGB albedo + linear A height map).
    pub albedo_height_rgba8: Vec<Vec<u8>>,
    /// Per-layer RGBA8 (tangent-space normal map, Z-up `[128, 128, 255]`).
    pub normal_rgba8: Vec<Vec<u8>>,
    /// Per-layer RGBA8 (`R=AO`, `G=Roughness`, `B=Metallic`, `A=255`).
    pub orm_rgba8: Vec<Vec<u8>>,
}

impl TerrainLayerTextures {
    pub fn validate(&self) -> Result<usize, String> {
        let count = self.albedo_height_rgba8.len();
        if count == 0 || count > MAX_TERRAIN_LAYERS {
            return Err(format!(
                "terrain layer count {count} out of range 1..={MAX_TERRAIN_LAYERS}"
            ));
        }
        if self.normal_rgba8.len() != count || self.orm_rgba8.len() != count {
            return Err("terrain albedo, normal, and ORM layer counts must match".into());
        }
        if self.width == 0 || self.height == 0 {
            return Err("terrain layer texture dimensions must be non-zero".into());
        }
        let expected = (self.width as usize)
            .checked_mul(self.height as usize)
            .and_then(|px| px.checked_mul(4))
            .ok_or_else(|| "terrain layer byte size overflow".to_string())?;
        for i in 0..count {
            if self.albedo_height_rgba8[i].len() != expected
                || self.normal_rgba8[i].len() != expected
                || self.orm_rgba8[i].len() != expected
            {
                return Err(format!(
                    "terrain layer {i} byte length does not match {}x{}x4 ({expected} bytes)",
                    self.width, self.height
                ));
            }
        }
        Ok(count)
    }
}

/// Pure CPU reference of height-blended weight computation for verification & unit testing.
pub fn compute_height_blend_weights(
    splat_weights: &[f32],
    heights: &[f32],
    blend_depth: f32,
) -> Vec<f32> {
    let n = splat_weights.len().min(heights.len());
    let depth = blend_depth.max(0.01);
    let mut scores = vec![0.0f32; n];
    let mut max_score = f32::NEG_INFINITY;
    for i in 0..n {
        if splat_weights[i] > 1e-4 {
            let s = heights[i] + splat_weights[i];
            scores[i] = s;
            if s > max_score {
                max_score = s;
            }
        }
    }
    if !max_score.is_finite() {
        return vec![0.0; n];
    }
    let threshold = max_score - depth;
    let mut out = vec![0.0f32; n];
    let mut sum = 0.0f32;
    for i in 0..n {
        if splat_weights[i] > 1e-4 {
            let w = (scores[i] - threshold).max(0.0);
            out[i] = w;
            sum += w;
        }
    }
    if sum > 1e-6 {
        for w in &mut out {
            *w /= sum;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn terrain_gpu_abi_sizes_and_alignment() {
        assert_eq!(std::mem::size_of::<TerrainVertex>(), 32);
        assert_eq!(std::mem::size_of::<TerrainLayerParamsGpu>(), 32);
        assert_eq!(std::mem::size_of::<TerrainDecalGpu>(), 64);
        assert_eq!(std::mem::size_of::<TerrainUniformGpu>(), 1344);
        assert!(std::mem::size_of::<TerrainUniformGpu>() < 16_384);
    }

    #[test]
    fn height_blend_sharpens_higher_microsurface_crisp_transitions() {
        let w = compute_height_blend_weights(&[0.5, 0.5], &[0.85, 0.25], 0.15);
        assert!((w[0] + w[1] - 1.0).abs() < 1e-5);
        assert!(
            w[0] > 0.99,
            "higher cobble height should dominate over low soil at equal splat weight: {w:?}"
        );

        let equal = compute_height_blend_weights(&[0.5, 0.5], &[0.5, 0.5], 0.18);
        assert!((equal[0] - 0.5).abs() < 1e-5);
        assert!((equal[1] - 0.5).abs() < 1e-5);
    }

    #[test]
    fn heightfield_generator_computes_steep_cliff_normals() {
        let mesh = TerrainMeshInput::from_heightfield(9, 9, [-4.0, -4.0], [4.0, 4.0], |x, _z| {
            if x > 0.0 {
                (x * 2.5).min(4.0)
            } else {
                0.0
            }
        })
        .expect("heightfield");
        assert_eq!(mesh.vertices.len(), 81);
        assert_eq!(mesh.indices.len(), 8 * 8 * 6);
        let cliff_vertex = mesh
            .vertices
            .iter()
            .find(|v| (v.position[0] - 1.0).abs() < 0.01 && v.position[2].abs() < 0.01)
            .expect("cliff sample");
        assert!(
            cliff_vertex.normal[1] < 0.5,
            "cliff slope normal.y should be steep (<0.5), got {:?}",
            cliff_vertex.normal
        );
    }
}
