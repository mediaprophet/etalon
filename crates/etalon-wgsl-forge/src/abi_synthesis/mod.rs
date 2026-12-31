// Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.

pub mod bind_layout;
pub mod cpu_gpu_parity;
pub mod rust_emit;
pub mod schema;
pub mod wgsl_emit;

pub use bind_layout::{
    build_bind_group_layout_desc, build_multi_bind_group_layout_desc, BindGroupLayoutDesc,
    BindGroupLayoutEntryDesc, BindingTypeDesc, ShaderStageFlags,
};
pub use cpu_gpu_parity::{
    compare_buffers, ParityBackend, ParityError, ParityHarnessCase, ParityReport, ParityTolerance,
};
pub use rust_emit::emit_rust_struct;
pub use schema::{
    round_up, AbiAddressSpace, AbiField, AbiScalarOrVec, AbiStructSchema, AbiSynthesisError,
    ComputedFieldLayout, ComputedStructLayout,
};
pub use wgsl_emit::{emit_wgsl_struct, emit_wgsl_with_binding};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EmittedAbiBundle {
    pub rust_src: String,
    pub wgsl_src: String,
    pub bind_group_layout_desc: BindGroupLayoutDesc,
    pub layout: ComputedStructLayout,
}

pub fn synthesize_abi_bundle(
    schema: &AbiStructSchema,
    binding: u32,
    visibility: ShaderStageFlags,
) -> Result<EmittedAbiBundle, AbiSynthesisError> {
    let layout = schema.compute_layout()?;
    let rust_src = emit_rust_struct(schema)?;
    let wgsl_src = emit_wgsl_struct(schema)?;
    let bind_group_layout_desc = build_bind_group_layout_desc(schema, binding, visibility)?;
    Ok(EmittedAbiBundle {
        rust_src,
        wgsl_src,
        bind_group_layout_desc,
        layout,
    })
}

#[cfg(feature = "prism-validate")]
pub fn verify_schema_with_prism(
    schema: &AbiStructSchema,
) -> Result<crate::layout_verifier::VerifiedStructLayout, AbiSynthesisError> {
    let layout = schema.compute_layout()?;
    let wgsl_src = emit_wgsl_with_binding(schema, 0, 0)?;

    let module = prism::front::wgsl::parse_str(&wgsl_src)
        .map_err(|err| AbiSynthesisError::WgslValidation(err.emit_to_string(&wgsl_src)))?;
    let mut validator = prism::valid::Validator::new(
        prism::valid::ValidationFlags::all(),
        prism::valid::Capabilities::all(),
    );
    validator
        .validate(&module)
        .map_err(|err| AbiSynthesisError::WgslValidation(format!("{err:?}")))?;

    let expected_offsets: Vec<(&str, usize)> = layout
        .fields
        .iter()
        .map(|f| (f.name.as_str(), f.offset))
        .collect();
    let verified = crate::layout_verifier::verify_wgsl_struct_layout(
        &wgsl_src,
        &layout.name,
        layout.size,
        layout.wgsl_align,
        &expected_offsets,
    )?;
    Ok(verified)
}

#[cfg(all(test, feature = "prism-validate"))]
mod tests {
    use super::*;
    use crate::layout_verifier::{verify_wgsl_struct_layout, LayoutMismatchError};

    #[test]
    fn vec3_alignment_and_padding_match_wgsl_14_4_1() {
        let tight = AbiStructSchema::uniform(
            "TightVec3",
            vec![
                AbiField::new("pos", AbiScalarOrVec::Vec3F32),
                AbiField::new("scale", AbiScalarOrVec::F32),
            ],
        );
        let bundle_tight = synthesize_abi_bundle(&tight, 0, ShaderStageFlags::VERTEX).unwrap();
        assert_eq!(bundle_tight.layout.size, 16);
        assert_eq!(bundle_tight.layout.wgsl_align, 16);
        assert_eq!(bundle_tight.layout.field_offset("pos"), Some(0));
        assert_eq!(bundle_tight.layout.field_offset("scale"), Some(12));
        assert!(bundle_tight.rust_src.contains("#[repr(C, align(16))]"));
        verify_schema_with_prism(&tight).unwrap();

        let padded = AbiStructSchema::uniform(
            "PaddedVec3",
            vec![
                AbiField::new("tag", AbiScalarOrVec::F32),
                AbiField::new("pos", AbiScalarOrVec::Vec3F32),
                AbiField::new("color", AbiScalarOrVec::Vec3F32),
                AbiField::new("tail", AbiScalarOrVec::F32),
            ],
        );
        let bundle = synthesize_abi_bundle(&padded, 1, ShaderStageFlags::FRAGMENT).unwrap();
        assert_eq!(bundle.layout.field_offset("tag"), Some(0));
        assert_eq!(bundle.layout.field_offset("pos"), Some(16));
        assert_eq!(bundle.layout.field_offset("color"), Some(32));
        assert_eq!(bundle.layout.field_offset("tail"), Some(44));
        assert_eq!(bundle.layout.size, 48);
        assert!(bundle.wgsl_src.contains("_pad0: u32"));
        assert!(bundle.rust_src.contains("_pad0: u32"));
        assert_eq!(
            bundle.bind_group_layout_desc.entries[0].min_binding_size,
            48
        );
        verify_schema_with_prism(&padded).unwrap();
    }

    #[test]
    fn nested_uniform_and_array_stride_rounding_pass_prism() {
        let inner = AbiStructSchema::uniform(
            "InnerScalar",
            vec![
                AbiField::new("a", AbiScalarOrVec::F32),
                AbiField::new("b", AbiScalarOrVec::U32),
            ],
        );
        let outer = AbiStructSchema::uniform(
            "OuterUniform",
            vec![
                AbiField::new("header", AbiScalarOrVec::F32),
                AbiField::new("nested", AbiScalarOrVec::nested(inner)),
                AbiField::new("weights", AbiScalarOrVec::array(AbiScalarOrVec::F32, 3)),
                AbiField::new("xform", AbiScalarOrVec::Mat4F32),
                AbiField::new("packed_n", AbiScalarOrVec::Snorm10_10_10_2),
            ],
        );
        let bundle = synthesize_abi_bundle(&outer, 2, ShaderStageFlags::COMPUTE).unwrap();
        assert_eq!(bundle.layout.field_offset("nested"), Some(16));
        assert_eq!(bundle.layout.field_offset("weights"), Some(32));
        assert_eq!(bundle.layout.field_offset("xform"), Some(80));
        assert_eq!(bundle.layout.field_offset("packed_n"), Some(144));
        assert_eq!(bundle.layout.size, 160);
        assert!(bundle.wgsl_src.contains("OuterUniform_weights_Elem"));
        verify_schema_with_prism(&outer).unwrap();
    }

    #[test]
    fn f16_vec2f16_and_i32_storage_schema_pass_prism() {
        let schema = AbiStructSchema::storage(
            "CompactVertex",
            true,
            vec![
                AbiField::new("uv", AbiScalarOrVec::Vec2F16),
                AbiField::new("temp", AbiScalarOrVec::F16),
                AbiField::new("id", AbiScalarOrVec::I32),
                AbiField::new("vel", AbiScalarOrVec::Vec2F32),
                AbiField::new("packed_normal", AbiScalarOrVec::Snorm10_10_10_2),
            ],
        );
        let bundle = synthesize_abi_bundle(&schema, 0, ShaderStageFlags::VERTEX).unwrap();
        assert!(bundle.layout.requires_f16);
        assert!(bundle.wgsl_src.starts_with("enable f16;"));
        assert_eq!(bundle.layout.field_offset("uv"), Some(0));
        assert_eq!(bundle.layout.field_offset("temp"), Some(4));
        assert_eq!(bundle.layout.field_offset("id"), Some(8));
        assert_eq!(bundle.layout.field_offset("vel"), Some(16));
        assert_eq!(bundle.layout.field_offset("packed_normal"), Some(24));
        assert_eq!(bundle.layout.size, 32);
        verify_schema_with_prism(&schema).unwrap();
    }

    #[test]
    fn negative_layout_mismatch_is_rejected() {
        let schema = AbiStructSchema::uniform(
            "MismatchCheck",
            vec![
                AbiField::new("a", AbiScalarOrVec::F32),
                AbiField::new("b", AbiScalarOrVec::Vec3F32),
            ],
        );
        let bundle = synthesize_abi_bundle(&schema, 0, ShaderStageFlags::FRAGMENT).unwrap();
        let err = verify_wgsl_struct_layout(
            &bundle.wgsl_src,
            "MismatchCheck",
            bundle.layout.size,
            bundle.layout.wgsl_align,
            &[("a", 0), ("b", 4)],
        )
        .unwrap_err();
        assert_eq!(
            err,
            LayoutMismatchError::FieldOffsetMismatch {
                struct_name: "MismatchCheck".to_string(),
                field_name: "b".to_string(),
                rust_offset: 4,
                wgsl_offset: 16,
            }
        );

        let size_err = verify_wgsl_struct_layout(
            &bundle.wgsl_src,
            "MismatchCheck",
            16,
            bundle.layout.wgsl_align,
            &[],
        )
        .unwrap_err();
        assert_eq!(
            size_err,
            LayoutMismatchError::SizeMismatch {
                struct_name: "MismatchCheck".to_string(),
                rust_size: 16,
                wgsl_size: 32,
            }
        );
    }
}
