//! Pure IR, multi-target shader emission, and hardware certification for Etalon.
#![allow(
    clippy::disallowed_types,
    clippy::manual_clamp,
    clippy::manual_range_patterns,
    clippy::wrong_self_convention
)]

pub mod abi_synthesis;
pub mod anvil_profile;
pub mod arena_passes;
pub mod autodiff;
pub mod autotune;
pub mod cache;
pub mod certifier;
pub mod certify;
pub mod certified_wesl_graph;
pub mod cuda_exec_owner;
pub mod egraph;
pub mod emit;
pub mod fx_schema_layout;
pub mod geometry_specs;
pub mod ir;
pub mod ir_builtins;
pub mod layout_verifier;
pub mod p64_operator_wgsl;
pub mod production_ir;
pub mod production_lowering;
pub mod production_quality;
pub mod routing;
pub mod schedule;
pub mod semantic_capsules;
pub mod specialization_matrix;
pub mod token_crest;
pub mod wesl_domains;
pub mod wesl_linker;
pub mod wesl_sota;
pub mod wesl_stdlib;
pub mod wesl_triads;

#[cfg(test)]
mod tests;

pub use abi_synthesis::{
    synthesize_abi_bundle, AbiAddressSpace, AbiField, AbiScalarOrVec, AbiStructSchema,
    AbiSynthesisError, BindGroupLayoutDesc, BindGroupLayoutEntryDesc, BindingTypeDesc,
    EmittedAbiBundle, ParityBackend, ParityError, ParityHarnessCase, ParityReport,
    ParityTolerance, ShaderStageFlags,
};
pub use anvil_profile::{
    AnvilCapabilityProfile, InstructionWeightBudget, InstructionWeightDecision, LoweringFallback,
    MAX_L1_ICACHE_BYTES, MIN_L1_ICACHE_BYTES,
};
pub use arena_passes::{
    CanonicalCacheKey, DebugMarkerScope, DebugSourceMap, DiagnosticAnnotation,
    DiagnosticSeverity, InterpolatorPackError, InterpolatorPackOptions, InterpolatorPackPlan,
    PackedInterpolatorFormat, PackedInterpolatorSlot, SlmAliasingError, SlmAliasingPlan,
    SlmAllocation, SlmLifetimeInterval, SymbolId, UniformityError, UniformityLevel,
    UniformityReport, UniformityStrategy, UniformityTransformKind, CANONICAL_HASH_SCHEMA_V1,
    SLM_CAP_16KB, SLM_CAP_32KB,
};
#[cfg(feature = "prism-validate")]
pub use arena_passes::{
    analyze_and_lower_uniformity, analyze_and_prune_interpolators, canonical_ir_bytes,
    compact_and_hash, compute_canonical_cache_key, compute_canonical_ir_hash, plan_slm_aliasing,
    verify_no_nonuniform_implicit_samples,
};
pub use autotune::{
    generate_search_candidates, tune_with, CandidateEvaluation, CandidateFailure, CandidateResult,
    TuningConfig, TuningResult,
};
pub use cache::{
    compute_cache_key, AdapterIdentity, CertificationManifest, HardwareProfile, ManifestCache,
    TimingSource, TimingSummary, TuningManifest, ValidationLevel, CACHE_SCHEMA_V2,
};
pub use certify::{
    certify_kernel, compare_f32, gemv_cpu, matmul_cpu, validate_native, validate_wgsl,
    ComparisonReport, OracleTolerance, ValidationReport,
};
#[cfg(all(feature = "cuda", not(target_family = "wasm")))]
pub use emit::{compile_cuda_to_ptx, emit_shader_ptx};
#[cfg(feature = "prism-validate")]
pub use emit::{lower_compacted_native, lower_entry_point_to_anvil_npu, lower_prism_module_to_anvil_npu};
pub use egraph::{
    optimize_with_egraph, CanonicalDag, DagBuilder, EClassId, EConst, EGraphArena, EGraphConfig,
    EGraphLimits, EGraphReport, EGraphStopReason, ENode, ExtractedOp, ExtractionCost,
    RewriteLegality,
};
pub use emit::{
    compile_hlsl_to_spirv, compile_hlsl_to_spirv_cached, dxc_cache_key, emit_cuda_c,
    emit_cuda_kernel, emit_hlsl, emit_hlsl_wave_kernel, emit_kernel, emit_msl, emit_msl_kernel,
    emit_shader, emit_wgsl, emit_wgsl_kernel, matmul_tc_f16_16x16_wgsl, matmul_tc_i8_16x16x32_wgsl,
    matmul_tc_wgsl, matmul_tc_wgsl_tiled, should_use_coopmat, AnvilNpuGraph, CoopMatShape,
    GeneratedShader, NativeArtifact, NativeEmitResult, NativeFastPathError, NativeLoweringStats,
    NativeTarget, NpuCapabilities, NpuDtype, NpuLoweringError, NpuOpKind, NpuOpNode, NpuTensorDesc,
    TargetBackend, DXC_CACHE_SCHEMA_V2, MATMUL_TC_TILED_ENTRY, TILE, WGPU_COOPMAT_BLOCKED,
};
pub use ir::{
    BufferAccess, BufferElement, BufferSpec, DType, ForgeError, Intrinsic, IntrinsicClass,
    KernelSpec, Op, P64GpuWords64, ScalarType, SharedLen, SharedMemorySpec, SubgroupReduceOp,
    TensorViewDesc,
};
pub use ir_builtins::BuiltinKernel;
#[cfg(feature = "prism-validate")]
pub use layout_verifier::verify_wgsl_struct_layout;
pub use layout_verifier::{LayoutMismatchError, VerifiedFieldLayout, VerifiedStructLayout};
pub use production_ir::contract::{CoordFrame, PhysicalUnit, SiExponents};
pub use routing::{
    emit_routed_shader, CudaRouteSupport, CudaUnavailableReason, RouteCapabilities,
    RoutePreference, RouteReason, RoutedShader,
};
pub use schedule::{AdapterConstraints, Schedule, ScheduleSpace, TileConfig, WorkgroupSize};
pub use specialization_matrix::{
    CompiledVariant, DispatchAction, SpecializationDelta, SpecializationMatrix, SpecializationTier,
};
#[cfg(feature = "prism-validate")]
pub use wesl_linker::{
    validate_linked_multi_backend, GlslEntryPointOutput, MultiBackendValidationConfig,
    MultiBackendValidationReport,
};
pub use wesl_linker::{LinkedWeslShader, WeslError, WeslModuleRegistry, WeslPackage};

pub const FORGE_SCHEMA_VERSION: &str = "0.0.1-etalon";
pub const FORGE_SCHEMA_VERSION_NUM: u32 = 1;
pub const WGPU_API_VERSION: &str = "30.0.0-etalon";
pub const PRISM_API_VERSION: &str = "30.0.0-etalon";
pub const CUDARC_API_VERSION: &str = "0.12";
pub const FORGE_CACHE_MAGIC: [u8; 8] = *b"ETALFORG";

#[cfg(all(feature = "runtime", not(target_family = "wasm")))]
pub mod numerical;
