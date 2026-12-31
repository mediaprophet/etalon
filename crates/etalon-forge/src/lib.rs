//! Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.
//! Canonical facade crate re-exporting `etalon-wgsl-forge` while preserving `etalon_wgsl_forge` compatibility.

pub use etalon_wgsl_forge;
pub use etalon_wgsl_forge::*;

#[cfg(test)]
mod tests {
    #[test]
    fn facade_reexports_arena_and_specialization_apis() {
        let _ = crate::FORGE_SCHEMA_VERSION_NUM;
        let _ = crate::arena_passes::slm_aliasing::SLM_CAP_16KB;
        let _ = crate::arena_passes::slm_aliasing::SLM_CAP_32KB;
        let _ = crate::specialization_matrix::SpecializationTier::Tier1DynamicUniform;
        let _ = crate::emit::native_fast_path::NativeTarget::SpirV;
        let _ = crate::etalon_wgsl_forge::FORGE_CACHE_MAGIC;
    }
}
