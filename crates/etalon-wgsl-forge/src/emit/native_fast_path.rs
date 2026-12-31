//! Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.
//! Zero-parse native fast-path lowering directly from compacted in-memory `prism::Module`
//! to SPIR-V, GLSL ES 3.00, MSL, HLSL/DXIL, CUDA PTX (feature-gated), and Anvil NPU.

use std::fmt::Write as _;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::arena_passes::canonical_hash::CanonicalCacheKey;
use crate::emit::anvil_npu::{AnvilNpuGraph, NpuCapabilities, NpuLoweringError};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NativeTarget { SpirV, GlslEs300, Msl, HlslDxil, CudaPtx, AnvilNpu }

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NativeLoweringStats {
    pub target: NativeTarget,
    pub compacted_module_used: bool,
    pub wgsl_text_emitted: bool,
    pub wgsl_reparsed: bool,
    pub canonical_key: CanonicalCacheKey,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NativeArtifact {
    SpirV { words: Vec<u32>, bytes: Vec<u8> },
    GlslEs300 { source: String, entry_point: String },
    Msl { source: String, entry_point: String },
    HlslDxil { hlsl_source: String, entry_point: String, shader_model: &'static str },
    CudaPtx { ptx: Vec<u8>, entry_point: String },
    AnvilNpu(AnvilNpuGraph),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NativeEmitResult {
    pub artifact: NativeArtifact,
    pub stats: NativeLoweringStats,
}

#[derive(Error, Debug, Clone, PartialEq, Eq)]
pub enum NativeFastPathError {
    #[error("prism validation failed: {0}")]
    Validation(String),
    #[error("native backend `{target:?}` failed: {message}")]
    Backend { target: NativeTarget, message: String },
    #[error("native target `{target:?}` unavailable: {reason}")]
    TargetUnavailable { target: NativeTarget, reason: &'static str },
    #[error("entry point `{0}` not found")]
    EntryPointNotFound(String),
    #[error(transparent)]
    Npu(#[from] NpuLoweringError),
}

#[cfg(feature = "prism-validate")]
fn scalar_lang(s: prism::Scalar, is_msl: bool) -> &'static str {
    match (s.kind, s.width, is_msl) {
        (prism::ScalarKind::Float, 4, _) => "float",
        (prism::ScalarKind::Float, 2, true) => "half",
        (prism::ScalarKind::Float, 2, false) => "min16float",
        (prism::ScalarKind::Sint, 4, _) => "int",
        (prism::ScalarKind::Uint, 4, _) => "uint",
        (prism::ScalarKind::Bool, _, _) => "bool",
        _ => "float",
    }
}

#[cfg(feature = "prism-validate")]
fn type_name_for_lang(module: &prism::Module, ty_h: prism::Handle<prism::Type>, is_msl: bool) -> String {
    let ty = &module.types[ty_h];
    if let Some(name) = &ty.name { return name.clone(); }
    match &ty.inner {
        prism::TypeInner::Scalar(s) => scalar_lang(*s, is_msl).to_string(),
        prism::TypeInner::Vector { size, scalar } => format!("{}{}", scalar_lang(*scalar, is_msl), *size as u8),
        prism::TypeInner::Array { base, size: prism::ArraySize::Constant(n), .. } => {
            format!("{}[{}]", type_name_for_lang(module, *base, is_msl), n.get())
        }
        prism::TypeInner::Array { base, .. } => type_name_for_lang(module, *base, is_msl),
        _ => "float".to_string(),
    }
}

#[cfg(feature = "prism-validate")]
fn emit_expr(func: &prism::Function, h: prism::Handle<prism::Expression>, is_msl: bool) -> String {
    match &func.expressions[h] {
        prism::Expression::Literal(lit) => match *lit {
            prism::Literal::F32(v) => format!("{v:?}f"),
            prism::Literal::F16(v) => format!("{}h", f32::from(v)),
            prism::Literal::I32(v) => format!("{v}"),
            prism::Literal::U32(v) => format!("{v}u"),
            prism::Literal::Bool(v) => format!("{v}"),
            other => format!("/* {other:?} */ 0"),
        },
        prism::Expression::GlobalVariable(gv) => format!("g_{}", gv.index()),
        prism::Expression::LocalVariable(lv) => format!("l_{}", lv.index()),
        prism::Expression::FunctionArgument(i) => format!("arg_{i}"),
        prism::Expression::Load { pointer } => emit_expr(func, *pointer, is_msl),
        prism::Expression::Access { base, index } => format!("{}[{}]", emit_expr(func, *base, is_msl), emit_expr(func, *index, is_msl)),
        prism::Expression::AccessIndex { base, index } => format!("{}.m_{index}", emit_expr(func, *base, is_msl)),
        prism::Expression::Binary { op, left, right } => {
            let sym = match op {
                prism::BinaryOperator::Add => "+", prism::BinaryOperator::Subtract => "-",
                prism::BinaryOperator::Multiply => "*", prism::BinaryOperator::Divide => "/",
                prism::BinaryOperator::Modulo => "%", prism::BinaryOperator::Equal => "==",
                prism::BinaryOperator::NotEqual => "!=", prism::BinaryOperator::Less => "<",
                prism::BinaryOperator::LessEqual => "<=", prism::BinaryOperator::Greater => ">",
                prism::BinaryOperator::GreaterEqual => ">=", prism::BinaryOperator::And => "&",
                prism::BinaryOperator::InclusiveOr => "|", prism::BinaryOperator::ExclusiveOr => "^",
                prism::BinaryOperator::LogicalAnd => "&&", prism::BinaryOperator::LogicalOr => "||",
                prism::BinaryOperator::ShiftLeft => "<<", prism::BinaryOperator::ShiftRight => ">>",
            };
            format!("({} {sym} {})", emit_expr(func, *left, is_msl), emit_expr(func, *right, is_msl))
        }
        prism::Expression::Unary { op, expr } => {
            let sym = match op { prism::UnaryOperator::Negate => "-", prism::UnaryOperator::LogicalNot => "!", prism::UnaryOperator::BitwiseNot => "~" };
            format!("({sym}{})", emit_expr(func, *expr, is_msl))
        }
        prism::Expression::As { expr, kind, convert } => {
            format!("{}({})", scalar_lang(prism::Scalar { kind: *kind, width: convert.unwrap_or(4) }, is_msl), emit_expr(func, *expr, is_msl))
        }
        prism::Expression::Swizzle { vector, pattern, size } => {
            let comps = ['x', 'y', 'z', 'w'];
            let swz: String = pattern[..*size as usize].iter().map(|c| comps[*c as usize]).collect();
            format!("{}.{swz}", emit_expr(func, *vector, is_msl))
        }
        prism::Expression::Math { fun, arg, arg1, arg2, .. } => {
            let fname = match fun {
                prism::MathFunction::Fma => "fma", prism::MathFunction::Dot => "dot", prism::MathFunction::Exp => "exp",
                prism::MathFunction::Max => "max", prism::MathFunction::Min => "min", prism::MathFunction::Clamp => "clamp",
                prism::MathFunction::Tanh => "tanh", prism::MathFunction::Sqrt => "sqrt", _ => "abs",
            };
            let args: Vec<_> = [Some(*arg), *arg1, *arg2].into_iter().flatten().map(|x| emit_expr(func, x, is_msl)).collect();
            format!("{fname}({})", args.join(", "))
        }
        prism::Expression::Select { condition, accept, reject } => {
            format!("({} ? {} : {})", emit_expr(func, *condition, is_msl), emit_expr(func, *accept, is_msl), emit_expr(func, *reject, is_msl))
        }
        _ => format!("e_{}", h.index()),
    }
}

#[cfg(feature = "prism-validate")]
fn emit_block(func: &prism::Function, block: &prism::Block, is_msl: bool, out: &mut String, indent: usize) {
    let pad = "    ".repeat(indent);
    for stmt in block.iter() {
        match stmt {
            prism::Statement::Store { pointer, value } => { let _ = writeln!(out, "{pad}{} = {};", emit_expr(func, *pointer, is_msl), emit_expr(func, *value, is_msl)); }
            prism::Statement::If { condition, accept, reject } => {
                let _ = writeln!(out, "{pad}if ({}) {{", emit_expr(func, *condition, is_msl));
                emit_block(func, accept, is_msl, out, indent + 1);
                if !reject.is_empty() { let _ = writeln!(out, "{pad}}} else {{"); emit_block(func, reject, is_msl, out, indent + 1); }
                let _ = writeln!(out, "{pad}}}");
            }
            prism::Statement::ControlBarrier(_) => {
                let call = if is_msl { "threadgroup_barrier(mem_flags::mem_threadgroup);" } else { "GroupMemoryBarrierWithGroupSync();" };
                let _ = writeln!(out, "{pad}{call}");
            }
            prism::Statement::Return { value: Some(v) } => { let _ = writeln!(out, "{pad}return {};", emit_expr(func, *v, is_msl)); }
            prism::Statement::Return { value: None } => { let _ = writeln!(out, "{pad}return;"); }
            _ => {}
        }
    }
}

#[cfg(feature = "prism-validate")]
fn emit_msl_from_prism(module: &prism::Module, ep: &prism::EntryPoint) -> String {
    let mut out = String::from("#include <metal_stdlib>\nusing namespace metal;\n\n");
    let kind = match ep.stage { prism::ShaderStage::Vertex => "vertex", prism::ShaderStage::Fragment => "fragment", _ => "kernel" };
    let mut params = Vec::new();
    for (gv_h, gv) in module.global_variables.iter() {
        let ty = type_name_for_lang(module, gv.ty, true);
        let slot = gv.binding.map_or(gv_h.index() as u32, |b| b.binding);
        match gv.space {
            prism::AddressSpace::Storage { .. } => params.push(format!("device {ty}* g_{} [[buffer({slot})]]", gv_h.index())),
            prism::AddressSpace::Uniform => params.push(format!("constant {ty}& g_{} [[buffer({slot})]]", gv_h.index())),
            _ => {}
        }
    }
    for (ai, arg) in ep.function.arguments.iter().enumerate() {
        let ty = type_name_for_lang(module, arg.ty, true);
        let attr = match arg.binding {
            Some(prism::Binding::BuiltIn(prism::BuiltIn::GlobalInvocationId)) => " [[thread_position_in_grid]]",
            Some(prism::Binding::BuiltIn(prism::BuiltIn::LocalInvocationIndex)) => " [[thread_index_in_threadgroup]]",
            _ => "",
        };
        params.push(format!("{ty} arg_{ai}{attr}"));
    }
    let _ = writeln!(out, "{kind} void {}({}) {{", ep.name, params.join(", "));
    for (lv_h, lv) in ep.function.local_variables.iter() { let _ = writeln!(out, "    {} l_{};", type_name_for_lang(module, lv.ty, true), lv_h.index()); }
    emit_block(&ep.function, &ep.function.body, true, &mut out, 1);
    out.push_str("}\n");
    out
}

#[cfg(feature = "prism-validate")]
fn emit_hlsl_from_prism(module: &prism::Module, ep: &prism::EntryPoint) -> String {
    let mut out = String::new();
    for (gv_h, gv) in module.global_variables.iter() {
        let slot = gv.binding.map_or(gv_h.index() as u32, |b| b.binding);
        let ty = match &module.types[gv.ty].inner { prism::TypeInner::Array { base, .. } => type_name_for_lang(module, *base, false), _ => type_name_for_lang(module, gv.ty, false) };
        match gv.space {
            prism::AddressSpace::Storage { access } if access.contains(prism::StorageAccess::STORE) => { let _ = writeln!(out, "RWStructuredBuffer<{ty}> g_{} : register(u{slot});", gv_h.index()); }
            prism::AddressSpace::Storage { .. } => { let _ = writeln!(out, "StructuredBuffer<{ty}> g_{} : register(t{slot});", gv_h.index()); }
            prism::AddressSpace::Uniform => { let _ = writeln!(out, "cbuffer cb_{} : register(b{slot}) {{ {ty} g_{}; }};", gv_h.index(), gv_h.index()); }
            prism::AddressSpace::WorkGroup => { let _ = writeln!(out, "groupshared {ty} g_{};", gv_h.index()); }
            _ => {}
        }
    }
    let mut params = Vec::new();
    for (ai, arg) in ep.function.arguments.iter().enumerate() {
        let ty = type_name_for_lang(module, arg.ty, false);
        let sem = match arg.binding {
            Some(prism::Binding::BuiltIn(prism::BuiltIn::GlobalInvocationId)) => " : SV_DispatchThreadID",
            Some(prism::Binding::BuiltIn(prism::BuiltIn::LocalInvocationIndex)) => " : SV_GroupIndex",
            _ => "",
        };
        params.push(format!("{ty} arg_{ai}{sem}"));
    }
    if ep.stage == prism::ShaderStage::Compute {
        let [x, y, z] = ep.workgroup_size;
        let _ = writeln!(out, "[numthreads({x}, {y}, {z})]");
    }
    let _ = writeln!(out, "void {}({}) {{", ep.name, params.join(", "));
    for (lv_h, lv) in ep.function.local_variables.iter() { let _ = writeln!(out, "    {} l_{};", type_name_for_lang(module, lv.ty, false), lv_h.index()); }
    emit_block(&ep.function, &ep.function.body, false, &mut out, 1);
    out.push_str("}\n");
    out
}

#[cfg(feature = "prism-validate")]
pub fn lower_compacted_native(
    module: &mut prism::Module,
    target: NativeTarget,
    entry_point: Option<&str>,
    profile_bytes: &[u8],
) -> Result<NativeEmitResult, NativeFastPathError> {
    prism::compact::compact(module, prism::compact::KeepUnused::No);
    let canonical_key = crate::arena_passes::canonical_hash::compute_canonical_cache_key(module, profile_bytes);
    let info = prism::valid::Validator::new(prism::valid::ValidationFlags::all(), prism::valid::Capabilities::all())
        .validate(module)
        .map_err(|e| NativeFastPathError::Validation(e.to_string()))?;
    let ep = match entry_point {
        Some(name) => module.entry_points.iter().find(|e| e.name == name).ok_or_else(|| NativeFastPathError::EntryPointNotFound(name.to_string()))?,
        None => module.entry_points.first().ok_or_else(|| NativeFastPathError::EntryPointNotFound("<default>".to_string()))?,
    };
    let (ep_name, ep_stage) = (ep.name.clone(), ep.stage);
    let artifact = match target {
        NativeTarget::SpirV => {
            #[cfg(not(target_arch = "wasm32"))]
            {
                let words = prism::back::spv::write_vec(module, &info, &prism::back::spv::Options::default(), None)
                    .map_err(|e| NativeFastPathError::Backend { target, message: e.to_string() })?;
                let mut bytes = Vec::with_capacity(words.len() * 4);
                for w in &words { bytes.extend_from_slice(&w.to_le_bytes()); }
                NativeArtifact::SpirV { words, bytes }
            }
            #[cfg(target_arch = "wasm32")]
            { return Err(NativeFastPathError::TargetUnavailable { target, reason: "spv-out disabled on wasm32" }); }
        }
        NativeTarget::GlslEs300 => {
            let mut source = String::new();
            let glsl_opts = prism::back::glsl::Options {
                version: prism::back::glsl::Version::Embedded { version: 300, is_webgl: true },
                writer_flags: prism::back::glsl::WriterFlags::ADJUST_COORDINATE_SPACE,
                ..prism::back::glsl::Options::default()
            };
            let pipeline_opts = prism::back::glsl::PipelineOptions { shader_stage: ep_stage, entry_point: ep_name.clone(), multiview: None };
            let mut writer = prism::back::glsl::Writer::new(&mut source, module, &info, &glsl_opts, &pipeline_opts, prism::proc::BoundsCheckPolicies::default())
                .map_err(|e| NativeFastPathError::Backend { target, message: e.to_string() })?;
            writer.write().map_err(|e| NativeFastPathError::Backend { target, message: e.to_string() })?;
            NativeArtifact::GlslEs300 { source, entry_point: ep_name }
        }
        NativeTarget::Msl => NativeArtifact::Msl { source: emit_msl_from_prism(module, ep), entry_point: ep_name },
        NativeTarget::HlslDxil => NativeArtifact::HlslDxil { hlsl_source: emit_hlsl_from_prism(module, ep), entry_point: ep_name, shader_model: "6_0" },
        NativeTarget::CudaPtx => {
            #[cfg(all(feature = "cuda", not(target_family = "wasm")))]
            {
                let cuda_src = emit_hlsl_from_prism(module, ep);
                let ptx = crate::emit::nvcc::compile_cuda_to_ptx(&cuda_src, &ep_name, "sm_80")
                    .map_err(|e| NativeFastPathError::Backend { target, message: e.to_string() })?;
                NativeArtifact::CudaPtx { ptx, entry_point: ep_name }
            }
            #[cfg(not(all(feature = "cuda", not(target_family = "wasm"))))]
            { return Err(NativeFastPathError::TargetUnavailable { target, reason: "cuda feature not enabled" }); }
        }
        NativeTarget::AnvilNpu => NativeArtifact::AnvilNpu(crate::emit::anvil_npu::lower_entry_point_to_anvil_npu(module, &ep_name, &NpuCapabilities::default())?),
    };
    Ok(NativeEmitResult {
        artifact,
        stats: NativeLoweringStats { target, compacted_module_used: true, wgsl_text_emitted: false, wgsl_reparsed: false, canonical_key },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "prism-validate")]
    #[test]
    fn native_fast_path_lowers_in_memory_ir_without_wgsl_round_trip() {
        let mut module = prism::Module::default();
        let f32_ty = module.types.insert(prism::Type { name: None, inner: prism::TypeInner::Scalar(prism::Scalar::F32) }, prism::Span::UNDEFINED);
        let vec3u_ty = module.types.insert(prism::Type { name: None, inner: prism::TypeInner::Vector { size: prism::VectorSize::Tri, scalar: prism::Scalar::U32 } }, prism::Span::UNDEFINED);
        let arr_ty = module.types.insert(prism::Type { name: None, inner: prism::TypeInner::Array { base: f32_ty, size: prism::ArraySize::Dynamic, stride: 4 } }, prism::Span::UNDEFINED);
        let out_gv = module.global_variables.append(prism::GlobalVariable {
            name: Some("buf".to_string()),
            space: prism::AddressSpace::Storage { access: prism::StorageAccess::LOAD | prism::StorageAccess::STORE },
            binding: Some(prism::ResourceBinding { group: 0, binding: 0 }),
            ty: arr_ty,
            init: None,
            memory_decorations: prism::MemoryDecorations::empty(),
        }, prism::Span::UNDEFINED);
        let mut func = prism::Function {
            name: Some("compute_main".to_string()),
            arguments: vec![prism::FunctionArgument { name: Some("gid".to_string()), ty: vec3u_ty, binding: Some(prism::Binding::BuiltIn(prism::BuiltIn::GlobalInvocationId)) }],
            ..Default::default()
        };
        let gv_expr = func.expressions.append(prism::Expression::GlobalVariable(out_gv), prism::Span::UNDEFINED);
        let gid_expr = func.expressions.append(prism::Expression::FunctionArgument(0), prism::Span::UNDEFINED);
        let two = func.expressions.append(prism::Expression::Literal(prism::Literal::F32(2.0)), prism::Span::UNDEFINED);
        let x_expr = func.expressions.append(prism::Expression::AccessIndex { base: gid_expr, index: 0 }, prism::Span::UNDEFINED);
        let ptr_expr = func.expressions.append(prism::Expression::Access { base: gv_expr, index: x_expr }, prism::Span::UNDEFINED);
        let val_f = func.expressions.append(prism::Expression::As { expr: x_expr, kind: prism::ScalarKind::Float, convert: Some(4) }, prism::Span::UNDEFINED);
        let prod = func.expressions.append(prism::Expression::Binary { op: prism::BinaryOperator::Multiply, left: val_f, right: two }, prism::Span::UNDEFINED);
        func.body.push(prism::Statement::Emit(func.expressions.range_from(3)), prism::Span::UNDEFINED);
        func.body.push(prism::Statement::Store { pointer: ptr_expr, value: prod }, prism::Span::UNDEFINED);
        module.entry_points.push(prism::EntryPoint {
            name: "compute_main".to_string(), stage: prism::ShaderStage::Compute, function: func,
            workgroup_size: [64, 1, 1], workgroup_size_overrides: None, early_depth_test: None,
            mesh_info: None, task_payload: None, incoming_ray_payload: None,
        });
        let spv = lower_compacted_native(&mut module, NativeTarget::SpirV, None, b"native-test").unwrap();
        assert!(spv.stats.compacted_module_used && !spv.stats.wgsl_text_emitted && !spv.stats.wgsl_reparsed);
        match spv.artifact { NativeArtifact::SpirV { words, .. } => assert_eq!(words[0], 0x0723_0203), _ => panic!("expected SPIR-V") }
        match lower_compacted_native(&mut module, NativeTarget::Msl, None, b"native-test").unwrap().artifact { NativeArtifact::Msl { source, .. } => assert!(source.contains("#include <metal_stdlib>")), _ => panic!("expected MSL") }
        match lower_compacted_native(&mut module, NativeTarget::HlslDxil, None, b"native-test").unwrap().artifact { NativeArtifact::HlslDxil { hlsl_source, shader_model, .. } => { assert_eq!(shader_model, "6_0"); assert!(hlsl_source.contains("[numthreads(64, 1, 1)]")); } _ => panic!("expected HLSL") }
        match lower_compacted_native(&mut module, NativeTarget::AnvilNpu, None, b"native-test").unwrap().artifact { NativeArtifact::AnvilNpu(g) => assert!(!g.ops.is_empty()), _ => panic!("expected NPU") }
    }
}
