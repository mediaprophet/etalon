// Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.

use std::collections::BTreeSet;
use std::fmt::Write;

use super::schema::{
    round_up, uniform_array_wrapper_name, AbiAddressSpace, AbiScalarOrVec, AbiStructSchema,
    AbiSynthesisError, ComputedStructLayout,
};

pub fn emit_rust_struct(schema: &AbiStructSchema) -> Result<String, AbiSynthesisError> {
    let layout = schema.compute_layout()?;
    let mut out = String::new();
    let mut emitted = BTreeSet::new();
    emit_rust_recursive(schema, &layout, &mut emitted, &mut out)?;
    Ok(out)
}

fn emit_rust_recursive(
    _schema: &AbiStructSchema,
    layout: &ComputedStructLayout,
    emitted: &mut BTreeSet<String>,
    out: &mut String,
) -> Result<(), AbiSynthesisError> {
    for field in &layout.fields {
        match &field.ty {
            AbiScalarOrVec::NestedStruct(inner) => {
                let inner_layout = inner.compute_layout_in_space(layout.address_space)?;
                emit_rust_recursive(inner, &inner_layout, emitted, out)?;
            }
            AbiScalarOrVec::Array { elem, .. } => {
                if let AbiScalarOrVec::NestedStruct(inner) = elem.as_ref() {
                    let inner_layout = inner.compute_layout_in_space(layout.address_space)?;
                    emit_rust_recursive(inner, &inner_layout, emitted, out)?;
                }
                let (e_align, e_size) = elem.base_align_and_size(layout.address_space)?;
                let is_uniform = matches!(layout.address_space, AbiAddressSpace::Uniform);
                let stride = field.elem_stride.unwrap_or_else(|| {
                    if is_uniform {
                        round_up(e_size, 16)
                    } else {
                        round_up(e_size, e_align)
                    }
                });
                let needs_wrap = stride > e_size
                    || e_size % e_align != 0
                    || (is_uniform && !elem_is_16b_aligned(elem, layout.address_space)?);
                if needs_wrap {
                    let wrap_name = uniform_array_wrapper_name(&layout.name, &field.name);
                    if emitted.insert(wrap_name.clone()) {
                        let wrap_align = if is_uniform {
                            round_up(e_align, 16)
                        } else {
                            e_align
                        };
                        emit_rust_wrapper(&wrap_name, elem, e_size, stride, wrap_align, out)?;
                    }
                }
            }
            _ => {}
        }
    }

    if !emitted.insert(layout.name.clone()) {
        return Ok(());
    }

    let struct_align = layout.rust_align;
    writeln!(out, "#[repr(C, align({struct_align}))]").unwrap();
    writeln!(
        out,
        "#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]"
    )
    .unwrap();
    writeln!(out, "pub struct {} {{", layout.name).unwrap();

    let mut pad_idx = 0usize;
    for field in &layout.fields {
        if field.pad_before > 0 {
            emit_rust_pad(field.pad_before, &mut pad_idx, out)?;
        }
        let rust_ty = rust_field_type(&layout.name, &field.name, &field.ty, layout.address_space)?;
        writeln!(out, "    pub {}: {rust_ty},", field.name).unwrap();

        if let Some(inner_size) = field.nested_inner_size {
            if field.size > inner_size {
                emit_rust_pad(field.size - inner_size, &mut pad_idx, out)?;
            }
        }
    }

    if layout.trailing_pad > 0 {
        emit_rust_pad(layout.trailing_pad, &mut pad_idx, out)?;
    }

    writeln!(out, "}}").unwrap();
    writeln!(out, "const _: () = {{").unwrap();
    writeln!(
        out,
        "    assert!(core::mem::size_of::<{}>() == {});",
        layout.name, layout.size
    )
    .unwrap();
    writeln!(
        out,
        "    assert!(core::mem::align_of::<{}>() == {struct_align});",
        layout.name
    )
    .unwrap();
    writeln!(out, "}};").unwrap();
    Ok(())
}

fn emit_rust_wrapper(
    wrap_name: &str,
    elem: &AbiScalarOrVec,
    elem_size: usize,
    stride: usize,
    wrap_align: usize,
    out: &mut String,
) -> Result<(), AbiSynthesisError> {
    let inner_ty = rust_scalar_type(elem)?;
    writeln!(out, "#[repr(C, align({wrap_align}))]").unwrap();
    writeln!(
        out,
        "#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]"
    )
    .unwrap();
    writeln!(out, "pub struct {wrap_name} {{").unwrap();
    writeln!(out, "    pub value: {inner_ty},").unwrap();
    let mut pad_idx = 0usize;
    if stride > elem_size {
        emit_rust_pad(stride - elem_size, &mut pad_idx, out)?;
    }
    writeln!(out, "}}").unwrap();
    writeln!(out, "const _: () = {{").unwrap();
    writeln!(out, "    assert!(core::mem::size_of::<{wrap_name}>() == {stride});").unwrap();
    writeln!(out, "    assert!(core::mem::align_of::<{wrap_name}>() == {wrap_align});").unwrap();
    writeln!(out, "}};").unwrap();
    Ok(())
}

fn emit_rust_pad(
    bytes: usize,
    pad_idx: &mut usize,
    out: &mut String,
) -> Result<(), AbiSynthesisError> {
    if bytes % 2 != 0 {
        return Err(AbiSynthesisError::UnsupportedPadding(bytes));
    }
    let mut rem = bytes;
    if rem % 4 == 2 {
        writeln!(out, "    pub _pad{pad_idx}: u16,").unwrap();
        *pad_idx += 1;
        rem -= 2;
    }
    while rem >= 4 {
        writeln!(out, "    pub _pad{pad_idx}: u32,").unwrap();
        *pad_idx += 1;
        rem -= 4;
    }
    Ok(())
}

fn elem_is_16b_aligned(
    elem: &AbiScalarOrVec,
    space: AbiAddressSpace,
) -> Result<bool, AbiSynthesisError> {
    let (align, size) = elem.base_align_and_size(space)?;
    Ok(align >= 16 && size % 16 == 0)
}

fn rust_field_type(
    parent: &str,
    field: &str,
    ty: &AbiScalarOrVec,
    space: AbiAddressSpace,
) -> Result<String, AbiSynthesisError> {
    match ty {
        AbiScalarOrVec::Array { elem, len } => {
            let (e_align, e_size) = elem.base_align_and_size(space)?;
            let is_uniform = matches!(space, AbiAddressSpace::Uniform);
            let stride = if is_uniform {
                round_up(e_size, 16)
            } else {
                round_up(e_size, e_align)
            };
            let needs_wrap =
                stride > e_size || e_size % e_align != 0 || (is_uniform && !elem_is_16b_aligned(elem, space)?);
            if needs_wrap {
                let wrap = uniform_array_wrapper_name(parent, field);
                return Ok(format!("[{wrap}; {len}]"));
            }
            let inner = rust_scalar_type(elem)?;
            Ok(format!("[{inner}; {len}]"))
        }
        _ => rust_scalar_type(ty),
    }
}

fn rust_scalar_type(ty: &AbiScalarOrVec) -> Result<String, AbiSynthesisError> {
    Ok(match ty {
        AbiScalarOrVec::F32 => "f32".to_string(),
        AbiScalarOrVec::F16 => "u16".to_string(),
        AbiScalarOrVec::U32 | AbiScalarOrVec::Snorm10_10_10_2 => "u32".to_string(),
        AbiScalarOrVec::I32 => "i32".to_string(),
        AbiScalarOrVec::Vec2F32 => "[f32; 2]".to_string(),
        AbiScalarOrVec::Vec3F32 => "[f32; 3]".to_string(),
        AbiScalarOrVec::Vec4F32 => "[f32; 4]".to_string(),
        AbiScalarOrVec::Vec4U32 => "[u32; 4]".to_string(),
        AbiScalarOrVec::Vec4I32 => "[i32; 4]".to_string(),
        AbiScalarOrVec::Vec2F16 => "[u16; 2]".to_string(),
        AbiScalarOrVec::Mat4F32 => "[[f32; 4]; 4]".to_string(),
        AbiScalarOrVec::NestedStruct(inner) => inner.name.to_string(),
        AbiScalarOrVec::Array { elem, len } => format!("[{}; {len}]", rust_scalar_type(elem)?),
    })
}
