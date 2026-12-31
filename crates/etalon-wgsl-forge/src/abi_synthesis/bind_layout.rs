// Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.

use serde::{Deserialize, Serialize};

use super::schema::{AbiAddressSpace, AbiStructSchema, AbiSynthesisError};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ShaderStageFlags(pub u32);

impl ShaderStageFlags {
    pub const VERTEX: Self = Self(1 << 0);
    pub const FRAGMENT: Self = Self(1 << 1);
    pub const COMPUTE: Self = Self(1 << 2);
    pub const VERTEX_FRAGMENT: Self = Self(Self::VERTEX.0 | Self::FRAGMENT.0);
    pub const ALL: Self = Self(Self::VERTEX.0 | Self::FRAGMENT.0 | Self::COMPUTE.0);

    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BindingTypeDesc {
    UniformBuffer,
    StorageBuffer { read_only: bool },
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct BindGroupLayoutEntryDesc {
    pub binding: u32,
    pub visibility: ShaderStageFlags,
    pub ty: BindingTypeDesc,
    pub min_binding_size: u64,
    pub struct_name: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct BindGroupLayoutDesc {
    pub label: String,
    pub entries: Vec<BindGroupLayoutEntryDesc>,
}

pub fn build_bind_group_layout_desc(
    schema: &AbiStructSchema,
    binding: u32,
    visibility: ShaderStageFlags,
) -> Result<BindGroupLayoutDesc, AbiSynthesisError> {
    let layout = schema.compute_layout()?;
    let ty = match schema.address_space {
        AbiAddressSpace::Uniform => BindingTypeDesc::UniformBuffer,
        AbiAddressSpace::Storage { read_only } => BindingTypeDesc::StorageBuffer { read_only },
    };
    Ok(BindGroupLayoutDesc {
        label: format!("{}_bgl", layout.name),
        entries: vec![BindGroupLayoutEntryDesc {
            binding,
            visibility,
            ty,
            min_binding_size: layout.size as u64,
            struct_name: layout.name,
        }],
    })
}

pub fn build_multi_bind_group_layout_desc(
    label: impl Into<String>,
    schemas: &[(u32, ShaderStageFlags, &AbiStructSchema)],
) -> Result<BindGroupLayoutDesc, AbiSynthesisError> {
    let mut entries = Vec::with_capacity(schemas.len());
    for &(binding, visibility, schema) in schemas {
        let layout = schema.compute_layout()?;
        let ty = match schema.address_space {
            AbiAddressSpace::Uniform => BindingTypeDesc::UniformBuffer,
            AbiAddressSpace::Storage { read_only } => BindingTypeDesc::StorageBuffer { read_only },
        };
        entries.push(BindGroupLayoutEntryDesc {
            binding,
            visibility,
            ty,
            min_binding_size: layout.size as u64,
            struct_name: layout.name,
        });
    }
    Ok(BindGroupLayoutDesc {
        label: label.into(),
        entries,
    })
}
