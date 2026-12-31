// Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.

use std::collections::BTreeSet;
use std::fmt::Write;

use super::schema::{
    round_up, uniform_array_wrapper_name, AbiAddressSpace, AbiScalarOrVec, AbiStructSchema,
    AbiSynthesisError, ComputedStructLayout,
};

pub fn emit_wgsl_struct(schema: &AbiStructSchema) -> Result<String, AbiSynthesisError> {
    let layout = schema.compute_layout()?;
    let mut out = String::new();
    if layout.requires_f16 {
        writeln!(out, "enable f16;").unwrap();
    }
    let mut emitted = BTreeSet::new();
    emit_wgsl_recursive(schema, &layout, &mut emitted, &mut out)?;
    Ok(out)
}

pub fn emit_wgsl_with_binding(
    schema: &AbiStructSchema,
    group: u32,
    binding: u32,
) -> Result<String, AbiSynthesisError> {
    let mut out = emit_wgsl_struct(schema)?;
    match schema.address_space {
        AbiAddressSpace::Uniform => {
            writeln!(
                out,
                "@group({group}) @binding({binding}) var<uniform> abi_buf: {};",
                schema.name
            )
            .unwrap();
        }
        AbiAddressSpace::Storage { read_only: true } => {
            writeln!(
                out,
                "@group({group}) @binding({binding}) var<storage, read> abi_buf: array<{}>;",
                schema.name
            )
            .unwrap();
        }
        AbiAddressSpace::Storage { read_only: false } => {
            writeln!(
                out,
                "@group({group}) @binding({binding}) var<storage, read_write> abi_buf: array<{}>;",
                schema.name
            )
            .unwrap();
        }
    }
    Ok(out)
}

fn emit_wgsl_recursive(
    schema: &AbiStructSchema,
    layout: &ComputedStructLayout,
    emitted: &mut BTreeSet<String>,
    out: &mut String,
) -> Result<(), AbiSynthesisError> {
    for field in &layout.fields {
        match &field.ty {
            AbiScalarOrVec::NestedStruct(inner) => {
                let inner_layout = inner.compute_layout_in_space(layout.address_space)?;
                emit_wgsl_recursive(inner, &inner_layout, emitted, out)?;
            }
            AbiScalarOrVec::Array { elem, .. } => {
                if let AbiScalarOrVec::NestedStruct(inner) = elem.as_ref() {
                    let inner_layout = inner.compute_layout_in_space(layout.address_space)?;
                    emit_wgsl_recursive(inner, &inner_layout, emitted, out)?;
                }
                if matches!(layout.address_space, AbiAddressSpace::Uniform) {
                    let (e_align, e_size) = elem.base_align_and_size(layout.address_space)?;
                    let stride = field.elem_stride.unwrap_or_else(|| round_up(e_size, 16));
                    if stride > e_size || e_align < 16 {
                        let wrap_name = uniform_array_wrapper_name(&layout.name, &field.name);
                        if emitted.insert(wrap_name.clone()) {
                            emit_wgsl_wrapper(&wrap_name, elem, e_size, stride, out)?;
                        }
                    }
                }
            }
            _ => {}
        }
    }

    if !emitted.insert(layout.name.clone()) {
        return Ok(());
    }

    writeln!(out, "struct {} {{", layout.name).unwrap();
    let mut pad_idx = 0usize;
    let is_uniform = matches!(layout.address_space, AbiAddressSpace::Uniform);

    for (idx, field) in layout.fields.iter().enumerate() {
        if field.pad_before > 0 {
            emit_wgsl_pad(field.pad_before, &mut pad_idx, out)?;
        }
        let wgsl_ty = wgsl_field_type(&layout.name, &field.name, &field.ty, layout.address_space)?;
        let need_align_attr = schema.fields[idx].explicit_align.is_some()
            || (is_uniform && matches!(field.ty, AbiScalarOrVec::NestedStruct(_)));
        if need_align_attr {
            writeln!(
                out,
                "    @align({}) {}: {wgsl_ty},",
                field.align, field.name
            )
            .unwrap();
        } else {
            writeln!(out, "    {}: {wgsl_ty},", field.name).unwrap();
        }

        if let Some(inner_size) = field.nested_inner_size {
            if field.size > inner_size {
                emit_wgsl_pad(field.size - inner_size, &mut pad_idx, out)?;
            }
        }
    }

    if layout.trailing_pad > 0 {
        emit_wgsl_pad(layout.trailing_pad, &mut pad_idx, out)?;
    }

    writeln!(out, "}};").unwrap();
    Ok(())
}

fn emit_wgsl_wrapper(
    wrap_name: &str,
    elem: &AbiScalarOrVec,
    elem_size: usize,
    stride: usize,
    out: &mut String,
) -> Result<(), AbiSynthesisError> {
    let inner_ty = wgsl_scalar_type(elem)?;
    writeln!(out, "struct {wrap_name} {{").unwrap();
    writeln!(out, "    @align(16) value: {inner_ty},").unwrap();
    let mut pad_idx = 0usize;
    if stride > elem_size {
        emit_wgsl_pad(stride - elem_size, &mut pad_idx, out)?;
    }
    writeln!(out, "}};").unwrap();
    Ok(())
}

fn emit_wgsl_pad(
    bytes: usize,
    pad_idx: &mut usize,
    out: &mut String,
) -> Result<(), AbiSynthesisError> {
    if bytes % 2 != 0 {
        return Err(AbiSynthesisError::UnsupportedPadding(bytes));
    }
    let mut rem = bytes;
    if rem % 4 == 2 {
        writeln!(out, "    _pad{pad_idx}: f16,").unwrap();
        *pad_idx += 1;
        rem -= 2;
    }
    while rem >= 4 {
        writeln!(out, "    _pad{pad_idx}: u32,").unwrap();
        *pad_idx += 1;
        rem -= 4;
    }
    Ok(())
}

fn wgsl_field_type(
    parent: &str,
    field: &str,
    ty: &AbiScalarOrVec,
    space: AbiAddressSpace,
) -> Result<String, AbiSynthesisError> {
    match ty {
        AbiScalarOrVec::Array { elem, len } => {
            if matches!(space, AbiAddressSpace::Uniform) {
                let (e_align, e_size) = elem.base_align_and_size(space)?;
                if round_up(e_size, 16) > e_size || e_align < 16 {
                    let wrap = uniform_array_wrapper_name(parent, field);
                    return Ok(format!("array<{wrap}, {len}>"));
                }
            }
            let inner = wgsl_scalar_type(elem)?;
            Ok(format!("array<{inner}, {len}>"))
        }
        _ => wgsl_scalar_type(ty),
    }
}

fn wgsl_scalar_type(ty: &AbiScalarOrVec) -> Result<String, AbiSynthesisError> {
    Ok(match ty {
        AbiScalarOrVec::F32 => "f32".to_string(),
        AbiScalarOrVec::F16 => "f16".to_string(),
        AbiScalarOrVec::U32 | AbiScalarOrVec::Snorm10_10_10_2 => "u32".to_string(),
        AbiScalarOrVec::I32 => "i32".to_string(),
        AbiScalarOrVec::Vec2F32 => "vec2<f32>".to_string(),
        AbiScalarOrVec::Vec3F32 => "vec3<f32>".to_string(),
        AbiScalarOrVec::Vec4F32 => "vec4<f32>".to_string(),
        AbiScalarOrVec::Vec4U32 => "vec4<u32>".to_string(),
        AbiScalarOrVec::Vec4I32 => "vec4<i32>".to_string(),
        AbiScalarOrVec::Vec2F16 => "vec2<f16>".to_string(),
        AbiScalarOrVec::Mat4F32 => "mat4x4<f32>".to_string(),
        AbiScalarOrVec::NestedStruct(inner) => inner.name.to_string(),
        AbiScalarOrVec::Array { elem, len } => {
            format!("array<{}, {len}>", wgsl_scalar_type(elem)?)
        }
    })
}
