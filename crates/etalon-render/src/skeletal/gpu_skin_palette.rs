// Copyright (c) 2026 Timothy Charles Holborn. Licensed under CC BY-NC-ND 4.0

//! Large GPU Skinning Palette (`>= 2,048` joints) layout and packing helpers (`REQ-RIG-01`).
//!
//! Pairs with `@group(1) @binding(2)`:
//! - WebGPU / Native (`max_storage_buffer_binding_size > 0`): `var<storage, read> skinning_motors: array<GpuSkinMotor>`
//! - WebGL2 (`max_storage_buffer_binding_size == 0`): `var bone_palette_tex: texture_2d<f32>` (`Rgba32Float`, `256x32` = 4,096 joints, 2 texels `[r, d]` per joint).

use super::gpu_skin_uniform::GpuSkinMotor32;
use super::Motor;

/// Minimum active scene joint capacity required by `REQ-RIG-01` (`>= 50` skeletal actors).
pub const MIN_REQUIRED_SKIN_PALETTE_JOINTS: usize = 2_048;

/// Default maximum joint capacity fitting a single `256x32` `Rgba32Float` bone palette texture
/// (`8,192` texels / `2` texels per dual-quaternion motor = `4,096` joints).
pub const MAX_GPU_SKIN_PALETTE_JOINTS: usize = 4_096;

/// Canonical WebGL2 `Rgba32Float` bone palette texture width (texels; must be even).
pub const BONE_PALETTE_TEX_WIDTH: u32 = 256;

/// Canonical WebGL2 `Rgba32Float` bone palette texture height (`256 * 32 / 2 = 4,096` joints).
pub const BONE_PALETTE_TEX_HEIGHT: u32 = 32;

/// Active backend backing store for `@group(1) @binding(2)` skinning palettes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SkinPaletteBackendKind {
    /// Resizable read-only storage buffer (`array<GpuSkinMotor>`).
    WebGpuStorageBuffer,
    /// `Rgba32Float` 2D texture sampled via `textureLoad` (0 sampler units).
    WebGl2Rgba32fTexture,
}

/// Validated GPU allocation descriptor for a `>= 2,048`-joint skinning palette.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LargeSkinPaletteDescriptor {
    pub joint_capacity: u32,
    pub backend: SkinPaletteBackendKind,
    pub byte_len: u64,
    pub tex_width: u32,
    pub tex_height: u32,
}

impl LargeSkinPaletteDescriptor {
    /// Plans a GPU skinning palette for `requested_joints` against adapter limits.
    /// Never silently truncates to 128 joints: returns `Err(...)` if the adapter cannot
    /// accommodate the requested joint count.
    pub fn plan_for_limits(
        requested_joints: usize,
        max_storage_buffer_binding_size: u64,
        max_texture_dimension_2d: u32,
    ) -> Result<Self, String> {
        let target_joints = requested_joints.max(MIN_REQUIRED_SKIN_PALETTE_JOINTS);
        let motor_bytes = core::mem::size_of::<GpuSkinMotor32>() as u64;

        if max_storage_buffer_binding_size > 0 {
            let needed_bytes = (target_joints as u64)
                .checked_mul(motor_bytes)
                .ok_or_else(|| "skinning palette byte length overflow".to_string())?;
            if needed_bytes > max_storage_buffer_binding_size {
                return Err(format!(
                    "adapter maxStorageBufferBindingSize ({max_storage_buffer_binding_size} B) cannot allocate {target_joints} joints ({needed_bytes} B)"
                ));
            }
            let cap_u32 = u32::try_from(target_joints)
                .map_err(|_| "skinning joint count exceeds u32::MAX".to_string())?;
            return Ok(Self {
                joint_capacity: cap_u32,
                backend: SkinPaletteBackendKind::WebGpuStorageBuffer,
                byte_len: needed_bytes,
                tex_width: 0,
                tex_height: 0,
            });
        }

        if max_texture_dimension_2d < BONE_PALETTE_TEX_WIDTH {
            return Err(format!(
                "adapter maxTextureDimension2D ({max_texture_dimension_2d}) is below required bone palette texture width ({BONE_PALETTE_TEX_WIDTH})"
            ));
        }
        let tex_width = BONE_PALETTE_TEX_WIDTH;
        let texels_needed = target_joints
            .checked_mul(2)
            .ok_or_else(|| "bone palette texel count overflow".to_string())?;
        let min_rows = texels_needed.div_ceil(tex_width as usize);
        let tex_height = u32::try_from(min_rows.max(BONE_PALETTE_TEX_HEIGHT as usize))
            .map_err(|_| "bone palette texture height exceeds u32::MAX".to_string())?;
        if tex_height > max_texture_dimension_2d {
            return Err(format!(
                "adapter maxTextureDimension2D ({max_texture_dimension_2d}) cannot allocate {tex_width}x{tex_height} bone palette texture for {target_joints} joints"
            ));
        }
        let total_texels = u64::from(tex_width) * u64::from(tex_height);
        let capacity = (total_texels / 2) as u32;
        Ok(Self {
            joint_capacity: capacity,
            backend: SkinPaletteBackendKind::WebGl2Rgba32fTexture,
            byte_len: total_texels * 16,
            tex_width,
            tex_height,
        })
    }
}

/// Returns the `(r_texel_xy, d_texel_xy)` integer coordinates for `joint_index` inside an
/// `Rgba32Float` bone palette texture of width `tex_width` (matching `mesh_webgl2_fast.wgsl`).
#[inline]
pub const fn bone_palette_texel_coords(joint_index: u32, tex_width: u32) -> ([u32; 2], [u32; 2]) {
    let w = if tex_width >= 2 { tex_width } else { 2 };
    let t0 = joint_index.saturating_mul(2);
    let t1 = t0.saturating_add(1);
    ([t0 % w, t0 / w], [t1 % w, t1 / w])
}

/// Packs `GpuSkinMotor32` joint motors into a tightly packed `tex_width * tex_height`
/// `Rgba32Float` texel array (`2` texels `[r, d]` per joint; unused joints filled with identity).
pub fn pack_motors_rgba32f_texels(
    motors: &[GpuSkinMotor32],
    tex_width: u32,
    tex_height: u32,
) -> Result<Vec<[f32; 4]>, String> {
    if tex_width < 2 || tex_width % 2 != 0 || tex_height == 0 {
        return Err(format!(
            "invalid bone palette texture dimensions {tex_width}x{tex_height} (width must be even >= 2)"
        ));
    }
    let total_texels = (tex_width as usize)
        .checked_mul(tex_height as usize)
        .ok_or_else(|| "bone palette texel count overflow".to_string())?;
    let max_joints = total_texels / 2;
    if motors.len() > max_joints {
        return Err(format!(
            "joint count {} exceeds {}x{} bone palette texture capacity ({max_joints} joints)",
            motors.len(),
            tex_width,
            tex_height
        ));
    }
    let id = GpuSkinMotor32::identity();
    let mut texels = vec![[0.0f32; 4]; total_texels];
    for joint in 0..max_joints {
        let m = motors.get(joint).copied().unwrap_or(id);
        let base = joint * 2;
        texels[base] = m.r;
        texels[base + 1] = m.d;
    }
    Ok(texels)
}

/// Converts `f64` PGA `Motor` slices directly into packed `Rgba32Float` bone palette texels.
pub fn pack_motors_f64_rgba32f_texels(
    motors: &[Motor],
    tex_width: u32,
    tex_height: u32,
) -> Result<Vec<[f32; 4]>, String> {
    let gpu_motors: Vec<GpuSkinMotor32> = motors.iter().map(GpuSkinMotor32::from_motor).collect();
    pack_motors_rgba32f_texels(&gpu_motors, tex_width, tex_height)
}

/// Constructs the `@group(1)` bind-group layout entry for `@binding(binding)` (`2` by default):
/// read-only storage buffer on WebGPU/Native or non-filterable `Rgba32Float` 2D texture on WebGL2.
#[cfg(feature = "gpu")]
pub fn bone_palette_bind_group_layout_entry(
    binding: u32,
    use_storage_buffer: bool,
) -> etalon::BindGroupLayoutEntry {
    if use_storage_buffer {
        etalon::BindGroupLayoutEntry {
            binding,
            visibility: etalon::ShaderStages::VERTEX,
            ty: etalon::BindingType::Buffer {
                ty: etalon::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: core::num::NonZeroU64::new(
                    core::mem::size_of::<GpuSkinMotor32>() as u64,
                ),
            },
            count: None,
        }
    } else {
        etalon::BindGroupLayoutEntry {
            binding,
            visibility: etalon::ShaderStages::VERTEX,
            ty: etalon::BindingType::Texture {
                sample_type: etalon::TextureSampleType::Float { filterable: false },
                view_dimension: etalon::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn large_skin_palette_plans_2048_and_4096_joints_on_webgpu_and_webgl2() {
        let webgpu = LargeSkinPaletteDescriptor::plan_for_limits(2_048, 128 * 1024 * 1024, 8192)
            .expect("WebGPU 2048-joint palette must plan");
        assert_eq!(webgpu.backend, SkinPaletteBackendKind::WebGpuStorageBuffer);
        assert_eq!(webgpu.joint_capacity, 2_048);
        assert_eq!(webgpu.byte_len, 2_048 * 32);

        let webgl2 = LargeSkinPaletteDescriptor::plan_for_limits(2_048, 0, 4096)
            .expect("WebGL2 2048-joint palette must plan");
        assert_eq!(webgl2.backend, SkinPaletteBackendKind::WebGl2Rgba32fTexture);
        assert_eq!(webgl2.tex_width, 256);
        assert_eq!(webgl2.tex_height, 32);
        assert_eq!(webgl2.joint_capacity, 4_096);
        assert_eq!(webgl2.byte_len, 256 * 32 * 16);

        // Fail loudly when adapter truly cannot allocate requested palette (no silent 128-joint clamp).
        assert!(LargeSkinPaletteDescriptor::plan_for_limits(2_048, 16_384, 4096).is_err());
        assert!(LargeSkinPaletteDescriptor::plan_for_limits(2_048, 0, 128).is_err());
    }

    #[test]
    fn pack_motors_rgba32f_roundtrips_2048_joints_without_truncation() {
        let mut motors = Vec::with_capacity(2_048);
        for i in 0..2_048u32 {
            motors.push(GpuSkinMotor32 {
                r: [1.0, 0.0, 0.0, i as f32 * 1e-4],
                d: [0.0, i as f32 * 0.01, -0.5, 0.25],
            });
        }
        let texels = pack_motors_rgba32f_texels(&motors, 256, 32)
            .expect("packing 2048 motors into 256x32 must succeed");
        assert_eq!(texels.len(), 256 * 32);

        for &idx in &[0u32, 127, 128, 1024, 2047] {
            let ([x0, y0], [x1, y1]) = bone_palette_texel_coords(idx, 256);
            let r = texels[(y0 * 256 + x0) as usize];
            let d = texels[(y1 * 256 + x1) as usize];
            assert_eq!(r, motors[idx as usize].r);
            assert_eq!(d, motors[idx as usize].d);
        }
    }
}
