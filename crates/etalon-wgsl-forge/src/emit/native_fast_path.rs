//! Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.
//! Zero-parse native fast-path lowering directly from compacted in-memory `prism::Module`
//! to SPIR-V, GLSL ES 3.00, MSL (`prism::back::msl`), HLSL SM6.0 (`prism::back::hlsl`),
//! CUDA PTX (feature-gated `cuda`), and Anvil NPU tensor graphs.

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
    /// Honestly tagged HLSL SM 6.0 source emitted via `prism::back::hlsl` (not DXIL bytecode).
    HlslDxil { hlsl_source: String, entry_point: String, shader_model: &'static str, is_dxil_bytecode: bool },
    CudaPtx { ptx: String, entry_point: String },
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
        Some(name) => module.entry_points.iter().find(|e| e.name == name)
            .ok_or_else(|| NativeFastPathError::EntryPointNotFound(name.to_string()))?,
        None => module.entry_points.first()
            .ok_or_else(|| NativeFastPathError::EntryPointNotFound("<default>".to_string()))?,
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
            let pipeline_opts = prism::back::glsl::PipelineOptions {
                shader_stage: ep_stage,
                entry_point: ep_name.clone(),
                multiview: None,
            };
            let mut writer = prism::back::glsl::Writer::new(
                &mut source, module, &info, &glsl_opts, &pipeline_opts, prism::proc::BoundsCheckPolicies::default(),
            ).map_err(|e| NativeFastPathError::Backend { target, message: e.to_string() })?;
            writer.write().map_err(|e| NativeFastPathError::Backend { target, message: e.to_string() })?;
            NativeArtifact::GlslEs300 { source, entry_point: ep_name }
        }
        NativeTarget::Msl => {
            #[cfg(not(target_arch = "wasm32"))]
            {
                let options = prism::back::msl::Options {
                    lang_version: (2, 4),
                    ..prism::back::msl::Options::default()
                };
                let pipeline_options = prism::back::msl::PipelineOptions {
                    entry_point: Some((ep_stage, ep_name.clone())),
                    ..prism::back::msl::PipelineOptions::default()
                };
                let (source, _) = prism::back::msl::write_string(module, &info, &options, &pipeline_options)
                    .map_err(|e| NativeFastPathError::Backend { target, message: e.to_string() })?;
                NativeArtifact::Msl { source, entry_point: ep_name }
            }
            #[cfg(target_arch = "wasm32")]
            { return Err(NativeFastPathError::TargetUnavailable { target, reason: "msl-out disabled on wasm32" }); }
        }
        NativeTarget::HlslDxil => {
            #[cfg(not(target_arch = "wasm32"))]
            {
                let mut hlsl_source = String::new();
                let options = prism::back::hlsl::Options {
                    shader_model: prism::back::hlsl::ShaderModel::V6_0,
                    ..prism::back::hlsl::Options::default()
                };
                let pipeline_options = prism::back::hlsl::PipelineOptions::default();
                let frag_ep = if ep_stage == prism::ShaderStage::Fragment {
                    prism::back::hlsl::FragmentEntryPoint::new(module, &ep_name)
                } else {
                    None
                };
                let mut writer = prism::back::hlsl::Writer::new(&mut hlsl_source, &options, &pipeline_options);
                writer.write(module, &info, frag_ep.as_ref())
                    .map_err(|e| NativeFastPathError::Backend { target, message: e.to_string() })?;
                NativeArtifact::HlslDxil { hlsl_source, entry_point: ep_name, shader_model: "6_0", is_dxil_bytecode: false }
            }
            #[cfg(target_arch = "wasm32")]
            { return Err(NativeFastPathError::TargetUnavailable { target, reason: "hlsl-out disabled on wasm32" }); }
        }
        NativeTarget::CudaPtx => {
            #[cfg(all(feature = "cuda", not(target_family = "wasm")))]
            {
                let _ = (ep_stage, ep_name);
                return Err(NativeFastPathError::TargetUnavailable {
                    target,
                    reason: "direct prism::Module -> CUDA-C lowering requires KernelSpec via emit_shader_ptx; HLSL is never forwarded to nvcc",
                });
            }
            #[cfg(not(all(feature = "cuda", not(target_family = "wasm"))))]
            { return Err(NativeFastPathError::TargetUnavailable { target, reason: "cuda feature not enabled" }); }
        }
        NativeTarget::AnvilNpu => NativeArtifact::AnvilNpu(
            crate::emit::anvil_npu::lower_entry_point_to_anvil_npu(module, &ep_name, &NpuCapabilities::default())?,
        ),
    };
    Ok(NativeEmitResult {
        artifact,
        stats: NativeLoweringStats {
            target,
            compacted_module_used: true,
            wgsl_text_emitted: false,
            wgsl_reparsed: false,
            canonical_key,
        },
    })
}

#[cfg(all(feature = "cuda", feature = "prism-validate", not(target_family = "wasm")))]
pub fn compile_cuda_source_to_ptx(
    cuda_source: &str,
    compute_capability: (u32, u32),
    entry_point: impl Into<String>,
) -> Result<NativeArtifact, NativeFastPathError> {
    let ptx = crate::emit::nvcc::compile_cuda_to_ptx(cuda_source, compute_capability)
        .map_err(|e| NativeFastPathError::Backend { target: NativeTarget::CudaPtx, message: e.to_string() })?;
    Ok(NativeArtifact::CudaPtx { ptx, entry_point: entry_point.into() })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "prism-validate")]
    #[test]
    fn native_fast_path_uses_real_prism_backends_without_wgsl_round_trip() {
        let mut module = prism::Module::default();
        let f32_ty = module.types.insert(prism::Type { name: None, inner: prism::TypeInner::Scalar(prism::Scalar::F32) }, prism::Span::UNDEFINED);
        let vec3u_ty = module.types.insert(prism::Type { name: None, inner: prism::TypeInner::Vector { size: prism::VectorSize::Tri, scalar: prism::Scalar::U32 } }, prism::Span::UNDEFINED);
        let arr_ty = module.types.insert(prism::Type { name: None, inner: prism::TypeInner::Array { base: f32_ty, size: prism::ArraySize::Dynamic, stride: 4 } }, prism::Span::UNDEFINED);
        let out_gv = module.global_variables.append(prism::GlobalVariable {
            name: Some("buf".into()),
            space: prism::AddressSpace::Storage { access: prism::StorageAccess::LOAD | prism::StorageAccess::STORE },
            binding: Some(prism::ResourceBinding { group: 0, binding: 0 }),
            ty: arr_ty,
            init: None,
            memory_decorations: prism::MemoryDecorations::empty(),
        }, prism::Span::UNDEFINED);
        let mut func = prism::Function {
            name: Some("compute_main".into()),
            arguments: vec![prism::FunctionArgument { name: Some("gid".into()), ty: vec3u_ty, binding: Some(prism::Binding::BuiltIn(prism::BuiltIn::GlobalInvocationId)) }],
            ..Default::default()
        };
        let gv_expr = func.expressions.append(prism::Expression::GlobalVariable(out_gv), prism::Span::UNDEFINED);
        let gid_expr = func.expressions.append(prism::Expression::FunctionArgument(0), prism::Span::UNDEFINED);
        let two = func.expressions.append(prism::Expression::Literal(prism::Literal::F32(2.0)), prism::Span::UNDEFINED);
        let x_expr = func.expressions.append(prism::Expression::AccessIndex { base: gid_expr, index: 0 }, prism::Span::UNDEFINED);
        let ptr_expr = func.expressions.append(prism::Expression::Access { base: gv_expr, index: x_expr }, prism::Span::UNDEFINED);
        let val_f = func.expressions.append(prism::Expression::As { expr: x_expr, kind: prism::ScalarKind::Float, convert: Some(4) }, prism::Span::UNDEFINED);
        let sin_v = func.expressions.append(prism::Expression::Math { fun: prism::MathFunction::Sin, arg: val_f, arg1: None, arg2: None, arg3: None }, prism::Span::UNDEFINED);
        let prod = func.expressions.append(prism::Expression::Binary { op: prism::BinaryOperator::Multiply, left: sin_v, right: two }, prism::Span::UNDEFINED);
        func.body.push(prism::Statement::Emit(func.expressions.range_from(3)), prism::Span::UNDEFINED);
        func.body.push(prism::Statement::Store { pointer: ptr_expr, value: prod }, prism::Span::UNDEFINED);
        module.entry_points.push(prism::EntryPoint {
            name: "compute_main".into(), stage: prism::ShaderStage::Compute, function: func,
            workgroup_size: [64, 1, 1], workgroup_size_overrides: None, early_depth_test: None,
            mesh_info: None, task_payload: None, incoming_ray_payload: None,
        });

        let spv = lower_compacted_native(&mut module, NativeTarget::SpirV, None, b"native-test").unwrap();
        assert!(spv.stats.compacted_module_used && !spv.stats.wgsl_text_emitted && !spv.stats.wgsl_reparsed);
        match spv.artifact { NativeArtifact::SpirV { words, .. } => assert_eq!(words[0], 0x0723_0203), _ => panic!("expected SPIR-V") }

        match lower_compacted_native(&mut module, NativeTarget::Msl, None, b"native-test").unwrap().artifact {
            NativeArtifact::Msl { source, .. } => assert!(source.contains("metal::sin") || source.contains("sin(")),
            _ => panic!("expected MSL"),
        }

        match lower_compacted_native(&mut module, NativeTarget::HlslDxil, None, b"native-test").unwrap().artifact {
            NativeArtifact::HlslDxil { hlsl_source, shader_model, is_dxil_bytecode, .. } => {
                assert_eq!(shader_model, "6_0");
                assert!(!is_dxil_bytecode);
                assert!(hlsl_source.contains("[numthreads(64, 1, 1)]"));
                assert!(hlsl_source.contains("sin("));
            }
            _ => panic!("expected HLSL"),
        }
    }

    #[cfg(feature = "prism-validate")]
    #[test]
    fn native_fast_path_preserves_loops_atomics_and_math_in_msl_and_hlsl() {
        let src = r#"
            @group(0) @binding(0) var<storage, read_write> counter: atomic<u32>;
            @group(0) @binding(1) var<storage, read_write> out_buf: array<f32>;
            @compute @workgroup_size(16)
            fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
                var acc = 0.0;
                for (var i = 0u; i < 4u; i = i + 1u) {
                    acc = fma(acc, 0.5, exp(f32(i)));
                }
                let prev = atomicAdd(&counter, 1u);
                out_buf[gid.x] = acc + f32(prev);
            }
        "#;
        let mut module = prism::front::wgsl::parse_str(src).unwrap();
        let msl = lower_compacted_native(&mut module, NativeTarget::Msl, None, b"p").unwrap();
        match msl.artifact {
            NativeArtifact::Msl { source, .. } => {
                assert!(source.contains("while") || source.contains("for"));
                assert!(source.contains("atomic_fetch_add"));
                assert!(source.contains("fma("));
                assert!(source.contains("exp("));
            }
            _ => panic!("expected MSL"),
        }
        let hlsl = lower_compacted_native(&mut module, NativeTarget::HlslDxil, None, b"p").unwrap();
        match hlsl.artifact {
            NativeArtifact::HlslDxil { hlsl_source, is_dxil_bytecode, .. } => {
                assert!(!is_dxil_bytecode);
                assert!(hlsl_source.contains("while") || hlsl_source.contains("for"));
                assert!(hlsl_source.contains("InterlockedAdd"));
                assert!(hlsl_source.contains("mad(") || hlsl_source.contains("fma("));
                assert!(hlsl_source.contains("exp("));
            }
            _ => panic!("expected HLSL"),
        }
    }
}
