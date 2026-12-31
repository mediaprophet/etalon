//! Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.
//! Modular side-table passes over `prism::Module` without modifying core `prism` IR enums.

pub mod canonical_hash;
pub mod interpolator_pack;
pub mod slm_aliasing;
pub mod source_map;
pub mod uniformity_lattice;

pub use canonical_hash::{CanonicalCacheKey, CANONICAL_HASH_SCHEMA_V1};
#[cfg(feature = "prism-validate")]
pub use canonical_hash::{
    canonical_ir_bytes, compact_and_hash, compute_canonical_cache_key, compute_canonical_ir_hash,
};
#[cfg(feature = "prism-validate")]
pub use interpolator_pack::analyze_and_prune_interpolators;
pub use interpolator_pack::{
    InterpolatorPackError, InterpolatorPackOptions, InterpolatorPackPlan,
    PackedInterpolatorFormat, PackedInterpolatorSlot,
};
#[cfg(feature = "prism-validate")]
pub use slm_aliasing::plan_slm_aliasing;
pub use slm_aliasing::{
    SlmAliasingError, SlmAliasingPlan, SlmAllocation, SlmLifetimeInterval, SLM_CAP_16KB,
    SLM_CAP_32KB,
};
pub use source_map::{
    DebugMarkerScope, DebugSourceMap, DiagnosticAnnotation, DiagnosticSeverity, SymbolId,
};
#[cfg(feature = "prism-validate")]
pub use uniformity_lattice::{analyze_and_lower_uniformity, verify_no_nonuniform_implicit_samples};
pub use uniformity_lattice::{
    UniformityError, UniformityLevel, UniformityReport, UniformityStrategy,
    UniformityTransformKind,
};
