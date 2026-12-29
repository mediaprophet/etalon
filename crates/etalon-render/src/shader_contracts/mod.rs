// Copyright (c) 2026 Timothy Charles Holborn. Licensed under CC BY-NC-ND 4.0
//! Audited WGSL shader ABI contracts and bind-group descriptors for `etalon-render`.

pub mod audit_22;
#[cfg(test)]
mod tests;

pub use crate::seeded_noise::PROCEDURAL_NOISE_WGSL;
pub use audit_22::{
    find_audited_shader, find_audited_shader_by_iri, AUDITED_22_SHADERS,
    AUDITED_22_SHADER_COUNT,
};

use crate::anvil_runtime::AnvilRuntimeProfile;

/// Shader stage for an audited entry point.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShaderStageKind {
    Vertex,
    Fragment,
    Compute,
}

/// Resource kind bound at a `@group`/`@binding` slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShaderBindingKind {
    Uniform,
    StorageRead,
    StorageReadWrite,
    Texture2d,
    Texture2dArray,
    TextureCube,
    TextureDepth2d,
    TextureDepth2dArray,
    StorageTexture2dWrite,
    StorageTexture3dRead,
    Sampler,
    SamplerComparison,
}

/// Resource I/O classification used by `FrameGraph` and `RenderCapabilityRegistry`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShaderResourceIo {
    LibraryPure,
    GraphicsReadOnly,
    GraphicsReadSampled,
    ComputeBufferTransform,
    ComputeImageFilter,
    ComputeVolumetricRead,
    ComputeIndirectEmit,
}

/// Observed integration status in `etalon-render` and `qualiaDB`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShaderWiringStatus {
    Wired,
    PartiallyWired,
    Unwired,
    LibraryInclude,
}

/// Single `@group`/`@binding` slot descriptor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShaderBindingDesc {
    pub group: u32,
    pub binding: u32,
    pub name: &'static str,
    pub kind: ShaderBindingKind,
}

/// Single shader entry point descriptor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShaderEntryPointDesc {
    pub name: &'static str,
    pub stage: ShaderStageKind,
    pub workgroup_size: Option<[u32; 3]>,
}

/// Complete audited ABI contract for one WGSL shader module.
#[derive(Clone, Copy, Debug)]
pub struct ShaderContractDescriptor {
    pub shader_file: &'static str,
    pub capability_iri: &'static str,
    pub wgsl_source: &'static str,
    pub bindings: &'static [ShaderBindingDesc],
    pub entry_points: &'static [ShaderEntryPointDesc],
    pub resource_io: ShaderResourceIo,
    pub min_anvil_tier: AnvilRuntimeProfile,
    pub requires_compute: bool,
    pub requires_storage_textures: bool,
    pub requires_ray_query: bool,
    pub wiring_status: ShaderWiringStatus,
    pub wiring_notes: &'static str,
}

impl ShaderContractDescriptor {
    /// Returns true if any binding is a storage buffer or storage texture.
    pub const fn uses_storage(&self) -> bool {
        let mut i = 0;
        while i < self.bindings.len() {
            match self.bindings[i].kind {
                ShaderBindingKind::StorageRead
                | ShaderBindingKind::StorageReadWrite
                | ShaderBindingKind::StorageTexture2dWrite
                | ShaderBindingKind::StorageTexture3dRead => return true,
                _ => {}
            }
            i += 1;
        }
        false
    }

    /// Returns true if the contract declares a compute entry point.
    pub const fn has_compute_entry(&self) -> bool {
        let mut i = 0;
        while i < self.entry_points.len() {
            if matches!(self.entry_points[i].stage, ShaderStageKind::Compute) {
                return true;
            }
            i += 1;
        }
        false
    }
}
