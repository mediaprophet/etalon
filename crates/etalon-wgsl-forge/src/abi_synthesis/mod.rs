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

    #[test]
    fn small_and_nested_storage_structs_match_exact_wgsl_size_and_align() {
        let small = AbiStructSchema::storage(
            "Small",
            true,
            vec![
                AbiField::new("x", AbiScalarOrVec::F32),
                AbiField::new("y", AbiScalarOrVec::F32),
            ],
        );
        let small_bundle = synthesize_abi_bundle(&small, 0, ShaderStageFlags::COMPUTE).unwrap();
        assert_eq!(small_bundle.layout.size, 8);
        assert_eq!(small_bundle.layout.wgsl_align, 4);
        assert_eq!(small_bundle.layout.rust_align, 4);
        assert!(small_bundle.rust_src.contains("#[repr(C, align(4))]"));
        assert!(small_bundle.rust_src.contains("size_of::<Small>() == 8"));
        assert!(small_bundle.rust_src.contains("align_of::<Small>() == 4"));
        verify_schema_with_prism(&small).unwrap();

        let outer = AbiStructSchema::storage(
            "OuterSmall",
            true,
            vec![
                AbiField::new("inner", AbiScalarOrVec::nested(small.clone())),
                AbiField::new("z", AbiScalarOrVec::F32),
            ],
        );
        let outer_bundle = synthesize_abi_bundle(&outer, 1, ShaderStageFlags::COMPUTE).unwrap();
        assert_eq!(outer_bundle.layout.size, 12);
        assert_eq!(outer_bundle.layout.wgsl_align, 4);
        assert_eq!(outer_bundle.layout.rust_align, 4);
        assert_eq!(outer_bundle.layout.field_offset("inner"), Some(0));
        assert_eq!(outer_bundle.layout.field_offset("z"), Some(8));
        assert!(outer_bundle.rust_src.contains("#[repr(C, align(4))]"));
        assert!(outer_bundle.rust_src.contains("size_of::<OuterSmall>() == 12"));
        verify_schema_with_prism(&outer).unwrap();

        let bad_align = small.with_host_align(16);
        assert!(matches!(
            bad_align.compute_layout(),
            Err(AbiSynthesisError::InvalidAlignment { name, align: 16 }) if name == "Small"
        ));
    }

    #[test]
    fn storage_vec3_array_emits_padded_rust_wrapper_and_passes_prism() {
        let schema = AbiStructSchema::storage(
            "Vec3ArrayBuf",
            false,
            vec![AbiField::new(
                "pts",
                AbiScalarOrVec::array(AbiScalarOrVec::Vec3F32, 2),
            )],
        );
        let bundle = synthesize_abi_bundle(&schema, 0, ShaderStageFlags::COMPUTE).unwrap();
        assert_eq!(bundle.layout.size, 32);
        assert_eq!(bundle.layout.wgsl_align, 16);
        assert_eq!(bundle.layout.rust_align, 16);
        assert!(bundle.wgsl_src.contains("array<vec3<f32>, 2>"));
        assert!(bundle.rust_src.contains("pub struct Vec3ArrayBuf_pts_Elem"));
        assert!(bundle.rust_src.contains("pub value: [f32; 3],"));
        assert!(bundle.rust_src.contains("pub _pad0: u32,"));
        assert!(bundle.rust_src.contains("pub pts: [Vec3ArrayBuf_pts_Elem; 2],"));
        assert!(bundle.rust_src.contains("size_of::<Vec3ArrayBuf_pts_Elem>() == 16"));
        assert!(bundle.rust_src.contains("size_of::<Vec3ArrayBuf>() == 32"));
        verify_schema_with_prism(&schema).unwrap();
    }

    #[test]
    fn nested_arrays_are_rejected_fail_closed() {
        let nested_uniform = AbiStructSchema::uniform(
            "BadNestedUniform",
            vec![AbiField::new(
                "m",
                AbiScalarOrVec::array(AbiScalarOrVec::array(AbiScalarOrVec::F32, 2), 3),
            )],
        );
        assert!(matches!(
            nested_uniform.compute_layout(),
            Err(AbiSynthesisError::InvalidSchema(_))
        ));

        let nested_storage = AbiStructSchema::storage(
            "BadNestedStorage",
            true,
            vec![AbiField::new(
                "m",
                AbiScalarOrVec::array(AbiScalarOrVec::array(AbiScalarOrVec::F32, 2), 3),
            )],
        );
        assert!(matches!(
            nested_storage.compute_layout(),
            Err(AbiSynthesisError::InvalidSchema(_))
        ));
    }

    #[test]
    fn nested_structs_with_overaligned_host_align_fail_closed() {
        use crate::semantic_capsules::{cohort_descriptor_schema, matter64_record_schema};

        let cohort_batch = AbiStructSchema::storage(
            "CohortBatch",
            true,
            vec![
                AbiField::new("count", AbiScalarOrVec::U32),
                AbiField::new("head", AbiScalarOrVec::nested(cohort_descriptor_schema())),
            ],
        );
        let err = cohort_batch.compute_layout().unwrap_err();
        assert!(
            matches!(&err, AbiSynthesisError::InvalidAlignment { name, align: 16 } if name.contains("head") && name.contains("CohortDescriptor")),
            "unexpected error for CohortBatch: {err:?}"
        );

        let cohort_tail = AbiStructSchema::storage(
            "CohortWithTail",
            true,
            vec![
                AbiField::new("head", AbiScalarOrVec::nested(cohort_descriptor_schema())),
                AbiField::new("tail", AbiScalarOrVec::U32),
            ],
        );
        assert!(matches!(
            cohort_tail.compute_layout(),
            Err(AbiSynthesisError::InvalidAlignment { name, align: 16 })
                if name.contains("head") && name.contains("CohortDescriptor")
        ));

        let cohort_arr = AbiStructSchema::storage(
            "CohortArrBuf",
            true,
            vec![
                AbiField::new("count", AbiScalarOrVec::U32),
                AbiField::new(
                    "items",
                    AbiScalarOrVec::array(AbiScalarOrVec::nested(cohort_descriptor_schema()), 2),
                ),
            ],
        );
        assert!(matches!(
            cohort_arr.compute_layout(),
            Err(AbiSynthesisError::InvalidAlignment { name, align: 16 })
                if name.contains("items") && name.contains("CohortDescriptor")
        ));

        let matter_node = AbiStructSchema::storage(
            "MatterNode",
            true,
            vec![
                AbiField::new("id", AbiScalarOrVec::U32),
                AbiField::new("matter", AbiScalarOrVec::nested(matter64_record_schema())),
            ],
        );
        assert!(matches!(
            matter_node.compute_layout(),
            Err(AbiSynthesisError::InvalidAlignment { name, align: 64 })
                if name.contains("matter") && name.contains("Matter64Record")
        ));

        let inner_u32b = AbiStructSchema::uniform(
            "InnerU32B",
            vec![
                AbiField::new("a", AbiScalarOrVec::Vec4F32),
                AbiField::new("b", AbiScalarOrVec::Vec4F32),
            ],
        )
        .with_host_align(32);
        let outer_u = AbiStructSchema::uniform(
            "OuterU",
            vec![
                AbiField::new("tag", AbiScalarOrVec::Vec4F32),
                AbiField::new("inner", AbiScalarOrVec::nested(inner_u32b)),
            ],
        );
        assert!(matches!(
            outer_u.compute_layout(),
            Err(AbiSynthesisError::InvalidAlignment { name, align: 32 })
                if name.contains("inner") && name.contains("InnerU32B")
        ));

        let small = AbiStructSchema::storage(
            "SmallHostAlignCheck",
            true,
            vec![
                AbiField::new("x", AbiScalarOrVec::F32),
                AbiField::new("y", AbiScalarOrVec::F32),
            ],
        );
        assert!(matches!(
            small.clone().with_host_align(2).compute_layout(),
            Err(AbiSynthesisError::InvalidAlignment { align: 2, .. })
        ));
        assert!(matches!(
            small.clone().with_host_align(3).compute_layout(),
            Err(AbiSynthesisError::InvalidAlignment { align: 3, .. })
        ));

        let matched_outer = AbiStructSchema::storage(
            "MatchedNestedBuf",
            true,
            vec![
                AbiField::new("count", AbiScalarOrVec::U32),
                AbiField::new("inner", AbiScalarOrVec::nested(small)),
            ],
        );
        let bundle = synthesize_abi_bundle(&matched_outer, 0, ShaderStageFlags::COMPUTE).unwrap();
        assert_eq!(bundle.layout.size, 12);
        assert_eq!(bundle.layout.wgsl_align, 4);
        assert_eq!(bundle.layout.rust_align, 4);
        verify_schema_with_prism(&matched_outer).unwrap();
    }
}
