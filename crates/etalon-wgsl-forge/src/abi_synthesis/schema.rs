// Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.

use std::borrow::Cow;
use std::collections::BTreeSet;

use thiserror::Error;

#[cfg(feature = "prism-validate")]
use crate::layout_verifier::LayoutMismatchError;

pub const fn round_up(value: usize, align: usize) -> usize {
    if align <= 1 {
        return value;
    }
    let rem = value % align;
    if rem == 0 {
        value
    } else {
        value + (align - rem)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AbiAddressSpace {
    Uniform,
    Storage { read_only: bool },
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum AbiScalarOrVec {
    F32,
    F16,
    U32,
    I32,
    Vec2F32,
    Vec3F32,
    Vec4F32,
    Vec4U32,
    Vec4I32,
    Vec2F16,
    Snorm10_10_10_2,
    Mat4F32,
    Array {
        elem: Box<AbiScalarOrVec>,
        len: usize,
    },
    NestedStruct(Box<AbiStructSchema>),
}

impl AbiScalarOrVec {
    pub fn array(elem: AbiScalarOrVec, len: usize) -> Self {
        Self::Array {
            elem: Box::new(elem),
            len,
        }
    }

    pub fn nested(schema: AbiStructSchema) -> Self {
        Self::NestedStruct(Box::new(schema))
    }

    pub fn requires_f16(&self) -> bool {
        match self {
            Self::F16 | Self::Vec2F16 => true,
            Self::Array { elem, .. } => elem.requires_f16(),
            Self::NestedStruct(s) => s.fields.iter().any(|f| f.ty.requires_f16()),
            _ => false,
        }
    }

    pub fn base_align_and_size(
        &self,
        space: AbiAddressSpace,
    ) -> Result<(usize, usize), AbiSynthesisError> {
        match self {
            Self::F32 | Self::U32 | Self::I32 | Self::Snorm10_10_10_2 => Ok((4, 4)),
            Self::F16 => Ok((2, 2)),
            Self::Vec2F16 => Ok((4, 4)),
            Self::Vec2F32 => Ok((8, 8)),
            Self::Vec3F32 => Ok((16, 12)),
            Self::Vec4F32 | Self::Vec4U32 | Self::Vec4I32 => Ok((16, 16)),
            Self::Mat4F32 => Ok((16, 64)),
            Self::Array { elem, len } => {
                if *len == 0 {
                    return Err(AbiSynthesisError::ZeroLengthArray);
                }
                if matches!(elem.as_ref(), Self::Array { .. }) {
                    return Err(AbiSynthesisError::InvalidSchema(
                        "nested arrays are rejected in ABI schemas; wrap inner array in a struct"
                            .to_string(),
                    ));
                }
                let (e_align, e_size) = elem.base_align_and_size(space)?;
                let (align, stride) = match space {
                    AbiAddressSpace::Uniform => (round_up(e_align, 16), round_up(e_size, 16)),
                    AbiAddressSpace::Storage { .. } => (e_align, round_up(e_size, e_align)),
                };
                let total = stride
                    .checked_mul(*len)
                    .ok_or(AbiSynthesisError::LayoutOverflow)?;
                Ok((align, total))
            }
            Self::NestedStruct(inner) => {
                let inner_layout = inner.compute_layout_in_space(space)?;
                if inner_layout.rust_align != inner_layout.wgsl_align {
                    return Err(AbiSynthesisError::InvalidAlignment {
                        name: format!(
                            "nested struct `{}` (rust_align={} != wgsl_align={})",
                            inner_layout.name, inner_layout.rust_align, inner_layout.wgsl_align
                        ),
                        align: inner_layout.rust_align,
                    });
                }
                match space {
                    AbiAddressSpace::Uniform => Ok((
                        round_up(inner_layout.wgsl_align, 16),
                        round_up(inner_layout.size, 16),
                    )),
                    AbiAddressSpace::Storage { .. } => {
                        Ok((inner_layout.wgsl_align, inner_layout.size))
                    }
                }
            }
        }
    }

    pub fn array_stride(&self, space: AbiAddressSpace) -> Result<usize, AbiSynthesisError> {
        match self {
            Self::Array { elem, len } => {
                if *len == 0 {
                    return Err(AbiSynthesisError::ZeroLengthArray);
                }
                let (e_align, e_size) = elem.base_align_and_size(space)?;
                Ok(match space {
                    AbiAddressSpace::Uniform => round_up(e_size, 16),
                    AbiAddressSpace::Storage { .. } => round_up(e_size, e_align),
                })
            }
            _ => Err(AbiSynthesisError::InvalidSchema(
                "array_stride requested for non-array type".to_string(),
            )),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct AbiField {
    pub name: Cow<'static, str>,
    pub ty: AbiScalarOrVec,
    pub explicit_align: Option<usize>,
}

impl AbiField {
    pub fn new(name: impl Into<Cow<'static, str>>, ty: AbiScalarOrVec) -> Self {
        Self {
            name: name.into(),
            ty,
            explicit_align: None,
        }
    }

    pub fn with_align(mut self, align: usize) -> Self {
        self.explicit_align = Some(align);
        self
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct AbiStructSchema {
    pub name: Cow<'static, str>,
    pub address_space: AbiAddressSpace,
    pub host_align: Option<usize>,
    pub fields: Vec<AbiField>,
}

impl AbiStructSchema {
    pub fn uniform(name: impl Into<Cow<'static, str>>, fields: Vec<AbiField>) -> Self {
        Self {
            name: name.into(),
            address_space: AbiAddressSpace::Uniform,
            host_align: Some(16),
            fields,
        }
    }

    pub fn storage(
        name: impl Into<Cow<'static, str>>,
        read_only: bool,
        fields: Vec<AbiField>,
    ) -> Self {
        Self {
            name: name.into(),
            address_space: AbiAddressSpace::Storage { read_only },
            host_align: None,
            fields,
        }
    }

    pub fn with_host_align(mut self, align: usize) -> Self {
        self.host_align = Some(align);
        self
    }

    pub fn compute_layout(&self) -> Result<ComputedStructLayout, AbiSynthesisError> {
        self.compute_layout_in_space(self.address_space)
    }

    pub(crate) fn compute_layout_in_space(
        &self,
        space: AbiAddressSpace,
    ) -> Result<ComputedStructLayout, AbiSynthesisError> {
        validate_ident(&self.name, "struct")?;
        if self.fields.is_empty() {
            return Err(AbiSynthesisError::EmptyStruct(self.name.to_string()));
        }

        let mut seen = BTreeSet::new();
        let mut cursor = 0usize;
        let mut max_align = match space {
            AbiAddressSpace::Uniform => 1usize,
            AbiAddressSpace::Storage { .. } => 1usize,
        };
        let mut requires_f16 = false;
        let mut computed_fields = Vec::with_capacity(self.fields.len());

        for field in &self.fields {
            validate_ident(&field.name, "field")?;
            if !seen.insert(field.name.as_ref()) {
                return Err(AbiSynthesisError::DuplicateField {
                    struct_name: self.name.to_string(),
                    field_name: field.name.to_string(),
                });
            }

            let nested_target = match &field.ty {
                AbiScalarOrVec::NestedStruct(inner) => Some(inner.as_ref()),
                AbiScalarOrVec::Array { elem, .. } => match elem.as_ref() {
                    AbiScalarOrVec::NestedStruct(inner) => Some(inner.as_ref()),
                    _ => None,
                },
                _ => None,
            };
            if let Some(inner) = nested_target {
                let inner_layout = inner.compute_layout_in_space(space)?;
                if inner_layout.rust_align != inner_layout.wgsl_align {
                    return Err(AbiSynthesisError::InvalidAlignment {
                        name: format!(
                            "{}.{} -> {} (rust_align={} != wgsl_align={})",
                            self.name,
                            field.name,
                            inner_layout.name,
                            inner_layout.rust_align,
                            inner_layout.wgsl_align
                        ),
                        align: inner_layout.rust_align,
                    });
                }
            }

            let (base_align, size) = field.ty.base_align_and_size(space)?;
            let field_align = match field.explicit_align {
                Some(a) => {
                    if a == 0 || !a.is_power_of_two() || a < base_align {
                        return Err(AbiSynthesisError::InvalidAlignment {
                            name: field.name.to_string(),
                            align: a,
                        });
                    }
                    a
                }
                None => base_align,
            };

            let aligned_offset = round_up(cursor, field_align);
            let pad_before = aligned_offset - cursor;
            if pad_before % 4 == 2 {
                requires_f16 = true;
            }
            if field.ty.requires_f16() {
                requires_f16 = true;
            }

            let elem_stride = match &field.ty {
                AbiScalarOrVec::Array { .. } => Some(field.ty.array_stride(space)?),
                _ => None,
            };

            let nested_inner_size = match &field.ty {
                AbiScalarOrVec::NestedStruct(inner) => {
                    Some(inner.compute_layout_in_space(space)?.size)
                }
                _ => None,
            };

            let field_end = aligned_offset
                .checked_add(size)
                .ok_or(AbiSynthesisError::LayoutOverflow)?;
            cursor = field_end;
            max_align = max_align.max(field_align);

            computed_fields.push(ComputedFieldLayout {
                name: field.name.to_string(),
                ty: field.ty.clone(),
                offset: aligned_offset,
                size,
                align: field_align,
                pad_before,
                elem_stride,
                nested_inner_size,
            });
        }

        let wgsl_align = match space {
            AbiAddressSpace::Uniform => round_up(max_align, 16),
            AbiAddressSpace::Storage { .. } => max_align,
        };
        let total_size = round_up(cursor, wgsl_align);
        let trailing_pad = total_size - cursor;
        if trailing_pad % 4 == 2 {
            requires_f16 = true;
        }

        let rust_align = match self.host_align {
            Some(a) => {
                if a == 0
                    || !a.is_power_of_two()
                    || a < wgsl_align
                    || a % wgsl_align != 0
                    || round_up(total_size, a) != total_size
                {
                    return Err(AbiSynthesisError::InvalidAlignment {
                        name: self.name.to_string(),
                        align: a,
                    });
                }
                a
            }
            None => match space {
                AbiAddressSpace::Uniform => wgsl_align.max(16),
                AbiAddressSpace::Storage { .. } => wgsl_align,
            },
        };

        Ok(ComputedStructLayout {
            name: self.name.to_string(),
            address_space: space,
            wgsl_align,
            rust_align,
            size: total_size,
            trailing_pad,
            requires_f16,
            fields: computed_fields,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ComputedFieldLayout {
    pub name: String,
    pub ty: AbiScalarOrVec,
    pub offset: usize,
    pub size: usize,
    pub align: usize,
    pub pad_before: usize,
    pub elem_stride: Option<usize>,
    pub nested_inner_size: Option<usize>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ComputedStructLayout {
    pub name: String,
    pub address_space: AbiAddressSpace,
    pub wgsl_align: usize,
    pub rust_align: usize,
    pub size: usize,
    pub trailing_pad: usize,
    pub requires_f16: bool,
    pub fields: Vec<ComputedFieldLayout>,
}

impl ComputedStructLayout {
    pub fn field_offset(&self, name: &str) -> Option<usize> {
        self.fields.iter().find(|f| f.name == name).map(|f| f.offset)
    }
}

#[derive(Error, Debug, Clone, PartialEq, Eq)]
pub enum AbiSynthesisError {
    #[error("invalid {kind} identifier `{name}`")]
    InvalidIdentifier { kind: &'static str, name: String },
    #[error("ABI struct `{0}` must contain at least one field")]
    EmptyStruct(String),
    #[error("duplicate field `{field_name}` in ABI struct `{struct_name}`")]
    DuplicateField {
        struct_name: String,
        field_name: String,
    },
    #[error("invalid alignment `{align}` on `{name}`")]
    InvalidAlignment { name: String, align: usize },
    #[error("zero-length array in ABI schema")]
    ZeroLengthArray,
    #[error("ABI layout size overflow")]
    LayoutOverflow,
    #[error("invalid ABI schema: {0}")]
    InvalidSchema(String),
    #[error("cannot emit odd padding of {0} bytes in WGSL")]
    UnsupportedPadding(usize),
    #[cfg(feature = "prism-validate")]
    #[error("WGSL layout verification failed: {0}")]
    LayoutMismatch(#[from] LayoutMismatchError),
    #[error("Prism WGSL validation failed: {0}")]
    WgslValidation(String),
}

fn validate_ident(name: &str, kind: &'static str) -> Result<(), AbiSynthesisError> {
    let mut chars = name.chars();
    let ok_first = matches!(chars.next(), Some(c) if c == '_' || c.is_ascii_alphabetic());
    let ok_rest = chars.all(|c| c == '_' || c.is_ascii_alphanumeric());
    if !ok_first || !ok_rest {
        return Err(AbiSynthesisError::InvalidIdentifier {
            kind,
            name: name.to_string(),
        });
    }
    Ok(())
}

pub(crate) fn uniform_array_wrapper_name(parent: &str, field: &str) -> String {
    format!("{parent}_{field}_Elem")
}
