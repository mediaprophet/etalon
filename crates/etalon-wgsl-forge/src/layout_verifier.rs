//! Prism-backed WGSL struct layout verification against Rust host POD layouts.
//!
//! Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.
//!
//! Parses WGSL source via `prism::front::wgsl`, runs `prism::proc::Layouter` on
//! `Module::to_ctx()`, and checks Rust `size_of`, `align_of`, and `offset_of!`
//! against the WGSL `TypeInner::Struct` span, alignment, and member offsets.

use thiserror::Error;

/// Verified layout of a single struct field in WGSL memory layout.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifiedFieldLayout {
    pub name: String,
    pub offset: usize,
}

/// Verified WGSL struct layout matching Rust host memory layout.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifiedStructLayout {
    pub struct_name: String,
    pub size: usize,
    pub align: usize,
    pub fields: Vec<VerifiedFieldLayout>,
}

/// Errors produced when Rust host struct layout diverges from WGSL struct layout.
#[derive(Error, Debug, Clone, PartialEq, Eq)]
pub enum LayoutMismatchError {
    #[error("WGSL parse error:\n{0}")]
    WgslParse(String),
    #[error("Prism layouter error: {0}")]
    Layouter(String),
    #[error("WGSL struct `{0}` not found")]
    StructNotFound(String),
    #[error("WGSL type `{0}` is not a struct")]
    NotAStruct(String),
    #[error(
        "struct `{struct_name}` size mismatch: Rust is {rust_size} bytes, WGSL is {wgsl_size} bytes"
    )]
    SizeMismatch {
        struct_name: String,
        rust_size: usize,
        wgsl_size: usize,
    },
    #[error(
        "struct `{struct_name}` alignment mismatch: Rust is {rust_align} bytes, WGSL is {wgsl_align} bytes"
    )]
    AlignmentMismatch {
        struct_name: String,
        rust_align: usize,
        wgsl_align: usize,
    },
    #[error("struct `{struct_name}` is missing expected WGSL field `{field_name}`")]
    MissingField {
        struct_name: String,
        field_name: String,
    },
    #[error(
        "struct `{struct_name}` field `{field_name}` offset mismatch: Rust offset is {rust_offset} bytes, WGSL offset is {wgsl_offset} bytes"
    )]
    FieldOffsetMismatch {
        struct_name: String,
        field_name: String,
        rust_offset: usize,
        wgsl_offset: usize,
    },
}

/// Verifies that a Rust struct's size, alignment, and field byte offsets match
/// the WGSL struct `struct_name` computed by Prism's `Layouter`.
#[cfg(feature = "prism-validate")]
pub fn verify_wgsl_struct_layout(
    wgsl_src: &str,
    struct_name: &str,
    rust_size: usize,
    rust_align: usize,
    expected_fields: &[(&str, usize)],
) -> Result<VerifiedStructLayout, LayoutMismatchError> {
    let module = prism::front::wgsl::parse_str(wgsl_src)
        .map_err(|err| LayoutMismatchError::WgslParse(err.emit_to_string(wgsl_src)))?;

    let mut layouter = prism::proc::Layouter::default();
    layouter
        .update(module.to_ctx())
        .map_err(|err| LayoutMismatchError::Layouter(err.to_string()))?;

    let (ty_handle, ty) = module
        .types
        .iter()
        .find(|(_, ty)| ty.name.as_deref() == Some(struct_name))
        .ok_or_else(|| LayoutMismatchError::StructNotFound(struct_name.to_string()))?;

    let prism::TypeInner::Struct { members, span } = &ty.inner else {
        return Err(LayoutMismatchError::NotAStruct(struct_name.to_string()));
    };

    let type_layout = layouter[ty_handle];
    let wgsl_size = (*span).max(type_layout.size) as usize;
    // `prism::proc::Alignment` exposes multiplication by `u32` to read its power-of-two byte value.
    let wgsl_align = (type_layout.alignment * 1u32) as usize;

    if rust_size != wgsl_size {
        return Err(LayoutMismatchError::SizeMismatch {
            struct_name: struct_name.to_string(),
            rust_size,
            wgsl_size,
        });
    }

    if rust_align != wgsl_align {
        return Err(LayoutMismatchError::AlignmentMismatch {
            struct_name: struct_name.to_string(),
            rust_align,
            wgsl_align,
        });
    }

    for &(field_name, rust_offset) in expected_fields {
        let member = members
            .iter()
            .find(|m| m.name.as_deref() == Some(field_name))
            .ok_or_else(|| LayoutMismatchError::MissingField {
                struct_name: struct_name.to_string(),
                field_name: field_name.to_string(),
            })?;
        let wgsl_offset = member.offset as usize;
        if rust_offset != wgsl_offset {
            return Err(LayoutMismatchError::FieldOffsetMismatch {
                struct_name: struct_name.to_string(),
                field_name: field_name.to_string(),
                rust_offset,
                wgsl_offset,
            });
        }
    }

    let fields = members
        .iter()
        .map(|member| VerifiedFieldLayout {
            name: member.name.clone().unwrap_or_default(),
            offset: member.offset as usize,
        })
        .collect();

    Ok(VerifiedStructLayout {
        struct_name: struct_name.to_string(),
        size: wgsl_size,
        align: wgsl_align,
        fields,
    })
}

/// Asserts at runtime (e.g., in unit tests) that a Rust `#[repr(C)]` struct matches
/// the size, alignment, and field offsets of the named WGSL struct.
#[cfg(feature = "prism-validate")]
#[macro_export]
macro_rules! assert_wgsl_struct_layout {
    ($wgsl_src:expr, $rust_ty:ty, $wgsl_name:expr, [$($field:ident),* $(,)?]) => {{
        match $crate::layout_verifier::verify_wgsl_struct_layout(
            $wgsl_src,
            $wgsl_name,
            ::core::mem::size_of::<$rust_ty>(),
            ::core::mem::align_of::<$rust_ty>(),
            &[$((::core::stringify!($field), ::core::mem::offset_of!($rust_ty, $field))),*],
        ) {
            Ok(verified) => verified,
            Err(err) => panic!(
                "WGSL struct layout assertion failed for `{}` / `{}`: {err}",
                ::core::stringify!($rust_ty),
                $wgsl_name
            ),
        }
    }};
}

#[cfg(feature = "prism-validate")]
pub use crate::assert_wgsl_struct_layout;

#[cfg(all(test, feature = "prism-validate"))]
mod tests {
    use super::*;

    #[repr(C, align(16))]
    #[derive(Clone, Copy)]
    struct CameraUniform {
        view_proj: [[f32; 4]; 4],
        eye_pos: [f32; 3],
        exposure: f32,
        viewport: [f32; 2],
        frame_index: u32,
        flags: u32,
    }

    const CAMERA_WGSL: &str = r#"
struct CameraUniform {
    view_proj: mat4x4<f32>,
    eye_pos: vec3<f32>,
    exposure: f32,
    viewport: vec2<f32>,
    frame_index: u32,
    flags: u32,
};
"#;

    #[test]
    fn matching_rust_and_wgsl_struct_passes_verification() {
        let verified = assert_wgsl_struct_layout!(
            CAMERA_WGSL,
            CameraUniform,
            "CameraUniform",
            [view_proj, eye_pos, exposure, viewport, frame_index, flags]
        );
        assert_eq!(verified.size, 96);
        assert_eq!(verified.align, 16);
        assert_eq!(verified.fields[0].offset, 0);
        assert_eq!(verified.fields[1].offset, 64);
        assert_eq!(verified.fields[2].offset, 76);
        assert_eq!(verified.fields[3].offset, 80);
        assert_eq!(verified.fields[4].offset, 88);
        assert_eq!(verified.fields[5].offset, 92);
    }

    #[test]
    fn size_drift_112b_vs_224b_returns_size_mismatch_error() {
        #[repr(C, align(16))]
        struct RustPacked112 {
            a: [[f32; 4]; 7],
        }

        const WGSL_224: &str = r#"
struct FrameData224 {
    a: array<vec4<f32>, 7>,
    b: array<vec4<f32>, 7>,
};
"#;

        assert_eq!(core::mem::size_of::<RustPacked112>(), 112);
        let err = verify_wgsl_struct_layout(
            WGSL_224,
            "FrameData224",
            core::mem::size_of::<RustPacked112>(),
            core::mem::align_of::<RustPacked112>(),
            &[("a", core::mem::offset_of!(RustPacked112, a))],
        )
        .unwrap_err();
        assert_eq!(
            err,
            LayoutMismatchError::SizeMismatch {
                struct_name: "FrameData224".to_string(),
                rust_size: 112,
                wgsl_size: 224,
            }
        );
    }

    #[test]
    fn alignment_and_field_offset_drift_are_detected() {
        #[repr(C)]
        struct NaiveUnalignedRust {
            first: f32,
            pos: [f32; 3],
            tail: [f32; 4],
        }

        const WGSL_VEC3_PAD: &str = r#"
struct PaddedStruct {
    first: f32,
    pos: vec3<f32>,
    tail: vec4<f32>,
};
"#;

        let align_err = verify_wgsl_struct_layout(
            WGSL_VEC3_PAD,
            "PaddedStruct",
            48,
            core::mem::align_of::<NaiveUnalignedRust>(),
            &[("first", 0)],
        )
        .unwrap_err();
        assert_eq!(
            align_err,
            LayoutMismatchError::AlignmentMismatch {
                struct_name: "PaddedStruct".to_string(),
                rust_align: 4,
                wgsl_align: 16,
            }
        );

        #[repr(C, align(16))]
        struct WrongOffsetRust {
            first: f32,
            pos: [f32; 3],
            tail: [f32; 4],
            _pad: [f32; 4],
        }

        // In Rust, `pos` sits at offset 4; in WGSL, `vec3<f32>` requires 16-byte alignment (offset 16).
        let offset_err = verify_wgsl_struct_layout(
            WGSL_VEC3_PAD,
            "PaddedStruct",
            core::mem::size_of::<WrongOffsetRust>(),
            core::mem::align_of::<WrongOffsetRust>(),
            &[
                ("first", core::mem::offset_of!(WrongOffsetRust, first)),
                ("pos", core::mem::offset_of!(WrongOffsetRust, pos)),
                ("tail", core::mem::offset_of!(WrongOffsetRust, tail)),
            ],
        )
        .unwrap_err();
        assert_eq!(
            offset_err,
            LayoutMismatchError::FieldOffsetMismatch {
                struct_name: "PaddedStruct".to_string(),
                field_name: "pos".to_string(),
                rust_offset: 4,
                wgsl_offset: 16,
            }
        );
    }

    #[test]
    fn missing_struct_and_missing_field_return_clear_errors() {
        let missing_struct =
            verify_wgsl_struct_layout(CAMERA_WGSL, "DoesNotExist", 16, 16, &[]).unwrap_err();
        assert_eq!(
            missing_struct,
            LayoutMismatchError::StructNotFound("DoesNotExist".to_string())
        );

        let missing_field = verify_wgsl_struct_layout(
            CAMERA_WGSL,
            "CameraUniform",
            core::mem::size_of::<CameraUniform>(),
            core::mem::align_of::<CameraUniform>(),
            &[("nonexistent", 0)],
        )
        .unwrap_err();
        assert_eq!(
            missing_field,
            LayoutMismatchError::MissingField {
                struct_name: "CameraUniform".to_string(),
                field_name: "nonexistent".to_string(),
            }
        );
    }
}
