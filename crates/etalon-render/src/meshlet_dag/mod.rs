//! Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.
//!
//! Hierarchical Meshlet Cluster DAG (`MSHL` v2) GPU cut contracts and frozen 32-byte
//! `CohortDescriptor` structural deformation ABI (`WP-SOTA-14`).

pub mod cluster;
pub mod cohort;
#[cfg(test)]
mod tests;

pub use cluster::{
    cpu_select_meshlet_cut, meshlet_error_threshold_px_for_tier, meshlet_projection_scale,
    pack_meshlet_lod_tag, project_meshlet_error_px, validate_meshlet_clusters_monotonic,
    MeshletClusterGpu, MeshletCutCountersGpu, MeshletCutUniform, MeshletValidationError,
    MESHLET_ROOT_ERROR_SENTINEL,
};
pub use cohort::{
    euler_bernoulli_cantilever_deflection_m, euler_bernoulli_cantilever_state_m,
    euler_bernoulli_deformed_vertex_pos_m, CohortDeformUniform, CohortDescriptor,
    CohortRestVertexGpu, CohortValidationError, COHORT_FLAG_ACOUSTIC_EMITTER,
    COHORT_FLAG_THERMAL_ACTIVE, COHORT_FLAG_WIND_COUPLED, COHORT_KNOWN_FLAGS,
};
