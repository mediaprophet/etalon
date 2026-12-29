// Copyright (c) 2026 Timothy Charles Holborn. Licensed under CC BY-NC-ND 4.0
//! Formal ABI & bind-group audit table for all 22 unwired/partially audited WGSL shaders
//! enumerated in `RENDERING-PLAYER-AND-VIBESCRIPT-EFFECTS-PLAN.md` Section 2.2.

use crate::anvil_runtime::AnvilRuntimeProfile;
use crate::shaders;

use super::{
    ShaderBindingDesc as B, ShaderBindingKind as K, ShaderContractDescriptor,
    ShaderEntryPointDesc as E, ShaderResourceIo as Io, ShaderStageKind as S,
    ShaderWiringStatus as W,
};

pub const AUDITED_22_SHADER_COUNT: usize = 22;

const fn b(group: u32, binding: u32, name: &'static str, kind: K) -> B {
    B { group, binding, name, kind }
}

const fn ep(name: &'static str, stage: S, workgroup_size: Option<[u32; 3]>) -> E {
    E { name, stage, workgroup_size }
}

const SWE_B: &[B] = &[
    b(0, 0, "params", K::Uniform),
    b(0, 1, "state_curr", K::Texture2d),
    b(0, 2, "bed_topo", K::Texture2d),
    b(0, 3, "state_next", K::StorageTexture2dWrite),
];
const SWE_E: &[E] = &[ep("swe_step_main", S::Compute, Some([16, 16, 1]))];

const PRECIP_B: &[B] = &[
    b(0, 0, "precip", K::Uniform),
    b(0, 1, "particles", K::StorageReadWrite),
    b(0, 2, "scene_depth", K::TextureDepth2d),
    b(0, 3, "depth_sampler", K::Sampler),
];
const PRECIP_E: &[E] = &[
    ep("precip_simulate_main", S::Compute, Some([64, 1, 1])),
    ep("precip_render_vs", S::Vertex, None),
    ep("precip_render_fs", S::Fragment, None),
];

const SGGX_B: &[B] = &[b(0, 0, "sggx", K::Uniform)];
const EPISTEMIC_B: &[B] = &[b(0, 3, "epistemic_params", K::Uniform)];
const EPISTEMIC_E: &[E] = &[ep("fragment_main", S::Fragment, None)];

const ACOUSTIC_B: &[B] = &[
    b(0, 0, "config", K::Uniform),
    b(0, 1, "acoustic_volume", K::StorageTexture3dRead),
    b(0, 2, "ray_queries", K::StorageRead),
    b(0, 3, "ray_results", K::StorageReadWrite),
];
const ACOUSTIC_E: &[E] = &[ep("main", S::Compute, Some([64, 1, 1]))];

const SURFEL_B: &[B] = &[
    b(0, 0, "camera", K::Uniform),
    b(0, 1, "blue_noise_tex", K::Texture2d),
];
const SURFEL_E: &[E] = &[ep("vs_surfel", S::Vertex, None), ep("fs_surfel", S::Fragment, None)];

const DEFERRED_B: &[B] = &[
    b(0, 0, "camera", K::Uniform),
    b(0, 1, "cluster_grid", K::StorageRead),
    b(0, 2, "light_data", K::StorageRead),
    b(0, 3, "blue_noise_tex", K::Texture2d),
    b(0, 4, "clamp_sampler", K::Sampler),
    b(1, 0, "gbuffer0", K::Texture2d),
    b(1, 1, "gbuffer1", K::Texture2d),
    b(1, 2, "depth_buffer", K::TextureDepth2d),
    b(2, 0, "resolve_out", K::StorageTexture2dWrite),
];
const DEFERRED_E: &[E] = &[ep("cs_deferred_resolve", S::Compute, Some([8, 8, 1]))];

const VBD_B: &[B] = &[
    b(0, 0, "cfg", K::Uniform),
    b(0, 1, "positions", K::StorageRead),
    b(0, 2, "topology", K::StorageRead),
    b(0, 3, "leaf_ids", K::StorageRead),
    b(0, 4, "nodes", K::StorageReadWrite),
    b(0, 5, "rows", K::StorageReadWrite),
];
const VBD_E: &[E] = &[
    ep("refit_leaves", S::Compute, Some([64, 1, 1])),
    ep("refit_level", S::Compute, Some([64, 1, 1])),
    ep("collect_contacts", S::Compute, Some([64, 1, 1])),
];

const FOLIAGE_B: &[B] = &[
    b(0, 0, "uniforms", K::Uniform),
    b(0, 1, "patches", K::StorageRead),
    b(0, 2, "blade_vertices", K::StorageReadWrite),
    b(0, 3, "draw_indirect_args", K::StorageReadWrite),
    b(1, 0, "grass_scatter", K::Uniform),
    b(1, 1, "terrain_samples", K::StorageRead),
    b(1, 2, "out_grass_blades", K::StorageReadWrite),
    b(1, 3, "grass_indirect_cmd", K::StorageReadWrite),
];
const FOLIAGE_E: &[E] = &[
    ep("foliage_cull_and_generate", S::Compute, Some([64, 1, 1])),
    ep("biome_grass_scatter_indirect", S::Compute, Some([64, 1, 1])),
];

const INST_CULL_B: &[B] = &[
    b(0, 0, "u_cull", K::Uniform),
    b(0, 1, "instances", K::StorageRead),
    b(0, 2, "assets", K::StorageRead),
    b(0, 3, "draw_commands", K::StorageReadWrite),
    b(0, 4, "visible_mesh_instances", K::StorageReadWrite),
    b(0, 5, "visible_holo_instances", K::StorageReadWrite),
    b(0, 6, "visible_surfel_instances", K::StorageReadWrite),
    b(0, 7, "counters", K::StorageReadWrite),
    b(0, 8, "hzb_pyramid", K::Texture2d),
];
const INST_CULL_E: &[E] = &[ep("main", S::Compute, Some([64, 1, 1]))];

const WARP_B: &[B] = &[
    b(0, 0, "uniforms", K::Uniform),
    b(0, 1, "history_color_tex", K::Texture2d),
    b(0, 2, "history_depth_tex", K::TextureDepth2d),
    b(0, 3, "current_depth_tex", K::TextureDepth2d),
    b(0, 4, "motion_vector_tex", K::Texture2d),
    b(0, 5, "delta_quins", K::StorageRead),
    b(0, 6, "tile_dirty_bits", K::StorageReadWrite),
    b(0, 7, "warped_color_out", K::StorageTexture2dWrite),
];
const WARP_E: &[E] = &[ep("cs_temporal_warp", S::Compute, Some([16, 16, 1]))];

const THERMAL_B: &[B] = &[
    b(0, 0, "env", K::Uniform),
    b(0, 1, "matter_in", K::StorageRead),
    b(0, 2, "matter_out", K::StorageReadWrite),
    b(0, 3, "optical_in", K::StorageRead),
    b(0, 4, "topology_in", K::StorageRead),
    b(0, 5, "wave_in", K::StorageRead),
    b(0, 6, "wave_out", K::StorageReadWrite),
];
const THERMAL_E: &[E] = &[ep("cs_thermal_emf_step", S::Compute, Some([64, 1, 1]))];

const TILE_B: &[B] = &[
    b(0, 0, "uniforms", K::Uniform),
    b(0, 1, "tile_dirty_bits", K::StorageRead),
    b(0, 2, "indirect_dispatch_args", K::StorageReadWrite),
    b(0, 3, "compacted_tile_queue", K::StorageReadWrite),
];
const TILE_E: &[E] = &[ep("cs_compact_tiles", S::Compute, Some([256, 1, 1]))];

const EMF_VOL_B: &[B] = &[b(0, 0, "params", K::Uniform), b(1, 0, "field", K::StorageRead)];
const EMF_VOL_E: &[E] = &[ep("vertex_main", S::Vertex, None), ep("fragment_main", S::Fragment, None)];

const OPP_B: &[B] = &[
    b(0, 0, "params", K::Uniform),
    b(0, 1, "emf_in", K::StorageRead),
    b(0, 2, "bayer_raw", K::StorageRead),
    b(0, 3, "emf_out", K::StorageReadWrite),
    b(0, 4, "opponent_out", K::StorageReadWrite),
];
const OPP_E: &[E] = &[ep("cs_emf_opponent_decode", S::Compute, Some([8, 8, 1]))];

const SAUVOLA_B: &[B] = &[
    b(0, 0, "params", K::Uniform),
    b(0, 1, "emf_in", K::StorageRead),
    b(0, 2, "opponent_in", K::StorageRead),
    b(0, 3, "emf_out", K::StorageReadWrite),
    b(0, 4, "norm_out", K::StorageReadWrite),
];
const SAUVOLA_E: &[E] = &[ep("cs_sauvola_retinex", S::Compute, Some([8, 8, 1]))];

const MELLIN_B: &[B] = &[
    b(0, 0, "params", K::Uniform),
    b(0, 1, "emf_in", K::StorageRead),
    b(0, 2, "log_polar_spectrum", K::StorageReadWrite),
    b(0, 3, "lattice_estimate_out", K::StorageReadWrite),
];
const MELLIN_E: &[E] = &[
    ep("cs_log_polar_spectrum", S::Compute, Some([8, 8, 1])),
    ep("cs_estimate_lattice_stretch", S::Compute, Some([64, 1, 1])),
];

const TPS_B: &[B] = &[
    b(0, 0, "params", K::Uniform),
    b(0, 1, "control_points", K::StorageRead),
    b(0, 2, "emf_in", K::StorageRead),
    b(0, 3, "emf_warped", K::StorageReadWrite),
    b(0, 4, "pilot_samples", K::StorageRead),
    b(0, 5, "d4_scores_out", K::StorageReadWrite),
];
const TPS_E: &[E] = &[
    ep("cs_tps_dewarp", S::Compute, Some([8, 8, 1])),
    ep("cs_d4_sync_correlate", S::Compute, Some([64, 1, 1])),
];

const HUBER_B: &[B] = &[
    b(0, 0, "params", K::Uniform),
    b(0, 1, "emf_in", K::StorageRead),
    b(0, 2, "raw_llrs", K::StorageRead),
    b(0, 3, "clamped_llrs", K::StorageReadWrite),
    b(0, 4, "s4_sobel_out", K::StorageReadWrite),
];
const HUBER_E: &[E] = &[
    ep("cs_huber_scratch_erasure", S::Compute, Some([64, 1, 1])),
    ep("cs_s4_azimuthal_sobel_subtract", S::Compute, Some([8, 8, 1])),
];

const PROJECTOR_B: &[B] = &[
    b(0, 0, "camera", K::Uniform),
    b(0, 1, "observer", K::Uniform),
    b(1, 0, "tensors", K::StorageRead),
];
const PROJECTOR_E: &[E] = &[
    ep("vertex_main", S::Vertex, None),
    ep("picking_fragment_main", S::Fragment, None),
    ep("fragment_main", S::Fragment, None),
];

const SLAB_B: &[B] = &[
    b(0, 0, "camera", K::Uniform),
    b(0, 1, "observer", K::Uniform),
    b(0, 2, "sun_shadow_csm", K::TextureDepth2dArray),
    b(0, 3, "local_shadow_atlas", K::TextureDepth2d),
    b(0, 4, "sun_shadow_sampler", K::SamplerComparison),
    b(0, 5, "sun_shadow", K::Uniform),
    b(0, 6, "dynamic_ao_map", K::Texture2d),
    b(0, 7, "dynamic_ao_surface", K::Texture2d),
    b(0, 8, "dynamic_ao", K::Uniform),
    b(0, 9, "atmosphere", K::Uniform),
    b(0, 10, "ibl_irradiance_cube", K::TextureCube),
    b(0, 11, "ibl_specular_cube", K::TextureCube),
    b(0, 12, "ibl_brdf_lut", K::Texture2d),
    b(0, 13, "ibl_sampler", K::Sampler),
    b(0, 14, "scene_lights", K::Uniform),
    b(0, 15, "cluster_masks", K::Uniform),
    b(0, 16, "local_shadow_uniform", K::Uniform),
    b(1, 0, "wind", K::Uniform),
    b(1, 1, "slab_albedo_array", K::Texture2dArray),
    b(1, 2, "slab_normal_array", K::Texture2dArray),
    b(1, 3, "slab_sampler", K::Sampler),
];
const SLAB_E: &[E] = &[ep("vertex_main", S::Vertex, None), ep("fragment_main", S::Fragment, None)];

#[allow(clippy::too_many_arguments)]
const fn desc(
    shader_file: &'static str,
    capability_iri: &'static str,
    wgsl_source: &'static str,
    bindings: &'static [B],
    entry_points: &'static [E],
    resource_io: Io,
    min_anvil_tier: AnvilRuntimeProfile,
    requires_compute: bool,
    requires_storage_textures: bool,
    requires_ray_query: bool,
    wiring_status: W,
    wiring_notes: &'static str,
) -> ShaderContractDescriptor {
    ShaderContractDescriptor {
        shader_file, capability_iri, wgsl_source, bindings, entry_points,
        resource_io, min_anvil_tier, requires_compute, requires_storage_textures,
        requires_ray_query, wiring_status, wiring_notes,
    }
}

pub const AUDITED_22_SHADERS: [ShaderContractDescriptor; AUDITED_22_SHADER_COUNT] = [
    desc("swe_solver.wgsl", "https://ns.civics.au/render/fx#swe-solver", shaders::SWE_SOLVER_WGSL,
        SWE_B, SWE_E, Io::ComputeImageFilter, AnvilRuntimeProfile::H2, true, true, false, W::Unwired,
        "2.5D Saint-Venant SWE kernel; constant exported only, not yet scheduled in PortalGpu."),
    desc("precipitation.wgsl", "https://ns.civics.au/render/fx#precipitation", shaders::PRECIPITATION_WGSL,
        PRECIP_B, PRECIP_E, Io::ComputeBufferTransform, AnvilRuntimeProfile::H2, true, false, false, W::Unwired,
        "Depth-occluded rain/snow/sleet compute + billboard pass; scheduled for R3b-D."),
    desc("sggx_microflake.wgsl", "https://ns.civics.au/render/fx#sggx-microflake", shaders::SGGX_MICROFLAKE_WGSL,
        SGGX_B, &[], Io::LibraryPure, AnvilRuntimeProfile::H0, false, false, false, W::LibraryInclude,
        "Library shader registered in etalon_render_wesl_registry; inlined into distant canopy BRDF."),
    desc("epistemic.wgsl", "https://ns.civics.au/render/fx#epistemic-lens", shaders::EPISTEMIC_WGSL,
        EPISTEMIC_B, EPISTEMIC_E, Io::GraphicsReadOnly, AnvilRuntimeProfile::H0, false, false, false, W::PartiallyWired,
        "Fragment-only lens (sparse @binding(3)) registered in WESL registry; diagnostic lens lands R5-C."),
    desc("acoustic_voxel_cone.wgsl", "https://ns.civics.au/render/fx#acoustic-voxel-cone", shaders::ACOUSTIC_VOXEL_CONE_WGSL,
        ACOUSTIC_B, ACOUSTIC_E, Io::ComputeVolumetricRead, AnvilRuntimeProfile::H3, true, true, false, W::Unwired,
        "32^3 toroidal rgba8uint acoustic cone marcher; awaits R3b-D .qac audio field bus."),
    desc("surfel_instanced.wgsl", "https://ns.civics.au/render/fx#surfel-instanced", shaders::SURFEL_INSTANCED_WGSL,
        SURFEL_B, SURFEL_E, Io::GraphicsReadSampled, AnvilRuntimeProfile::H1, false, false, false, W::Unwired,
        "SURF1 instanced elliptical splat pipeline; deferred G-buffer OIT wired in R3b-B."),
    desc("deferred_resolve.wgsl", "https://ns.civics.au/render/fx#deferred-resolve", shaders::DEFERRED_RESOLVE_WGSL,
        DEFERRED_B, DEFERRED_E, Io::ComputeImageFilter, AnvilRuntimeProfile::H2, true, true, false, W::PartiallyWired,
        "Hero-wavelength spectral resolve with CPU oracle; not yet driving PortalGpu main pass."),
    desc("vbd_spatial_filter.wgsl", "https://ns.civics.au/render/fx#vbd-spatial-filter", shaders::VBD_SPATIAL_FILTER_WGSL,
        VBD_B, VBD_E, Io::ComputeBufferTransform, AnvilRuntimeProfile::H3, true, false, false, W::PartiallyWired,
        "Non-wasm BVH refit & contact broadphase in etalon-render::vbd_spatial_filter; unwired in qualiaDB."),
    desc("foliage_lod.wgsl", "https://ns.civics.au/render/fx#foliage-lod", shaders::FOLIAGE_LOD_WGSL,
        FOLIAGE_B, FOLIAGE_E, Io::ComputeIndirectEmit, AnvilRuntimeProfile::H2, true, false, false, W::PartiallyWired,
        "biome_grass_scatter_indirect wired; foliage_cull_and_generate unwired; integer hashes upgraded in R1-E."),
    desc("instance_cull_indirect.wgsl", "https://ns.civics.au/render/fx#instance-cull-indirect", shaders::INSTANCE_CULL_INDIRECT_WGSL,
        INST_CULL_B, INST_CULL_E, Io::ComputeIndirectEmit, AnvilRuntimeProfile::H2, true, false, false, W::PartiallyWired,
        "3-stream PGA/HZB indirect cull pipeline present; generalized procedural scatter arrives R3a-D."),
    desc("temporal_warp.wgsl", "https://ns.civics.au/render/fx#temporal-warp", shaders::TEMPORAL_WARP_WGSL,
        WARP_B, WARP_E, Io::ComputeImageFilter, AnvilRuntimeProfile::H2, true, true, false, W::Unwired,
        "Differential P-frame 2.5D warp + Beer-Lambert attenuation; scheduled for R5-B."),
    desc("thermal_emf.wgsl", "https://ns.civics.au/render/fx#thermal-emf", shaders::THERMAL_EMF_WGSL,
        THERMAL_B, THERMAL_E, Io::ComputeBufferTransform, AnvilRuntimeProfile::H2, true, false, false, W::PartiallyWired,
        "Closed-loop .emf<->.m64 thermal step with CPU oracle; closed loop wiring lands R4-D."),
    desc("spectral.wgsl", "https://ns.civics.au/render/fx#spectral-cmf", shaders::SPECTRAL_WGSL,
        &[], &[], Io::LibraryPure, AnvilRuntimeProfile::H0, false, false, false, W::LibraryInclude,
        "Shared sigma->CIE XYZ->linear sRGB library prepended to ambient, projector, holographic."),
    desc("tile_compaction.wgsl", "https://ns.civics.au/render/fx#tile-compaction", shaders::TILE_COMPACTION_WGSL,
        TILE_B, TILE_E, Io::ComputeIndirectEmit, AnvilRuntimeProfile::H2, true, false, false, W::Unwired,
        "Prefix-sum dirty 16x16 tile compactor for sparse differential shading; scheduled R5-B."),
    desc("emf_volumetric.wgsl", "https://ns.civics.au/render/fx#emf-volumetric", shaders::EMF_VOLUMETRIC_WGSL,
        EMF_VOL_B, EMF_VOL_E, Io::GraphicsReadSampled, AnvilRuntimeProfile::H1, false, false, false, W::Wired,
        "Wired in EmfPipeline across etalon-render and qualiaDB portal EMF slice renderer."),
    desc("emf_opponent_decode.wgsl", "https://ns.civics.au/render/fx#emf-opponent-decode", shaders::EMF_OPPONENT_DECODE_WGSL,
        OPP_B, OPP_E, Io::ComputeBufferTransform, AnvilRuntimeProfile::H2, true, false, false, W::PartiallyWired,
        "Token-crest forensic Bayer/EMF->opponent decode kernel; not wired in PortalGpu."),
    desc("sauvola_retinex.wgsl", "https://ns.civics.au/render/fx#sauvola-retinex", shaders::SAUVOLA_RETINEX_WGSL,
        SAUVOLA_B, SAUVOLA_E, Io::ComputeBufferTransform, AnvilRuntimeProfile::H2, true, false, false, W::PartiallyWired,
        "Token-crest MSR + Sauvola quotient normalization kernel; not wired in PortalGpu."),
    desc("fourier_mellin_sync.wgsl", "https://ns.civics.au/render/fx#fourier-mellin-sync", shaders::FOURIER_MELLIN_SYNC_WGSL,
        MELLIN_B, MELLIN_E, Io::ComputeBufferTransform, AnvilRuntimeProfile::H2, true, false, false, W::PartiallyWired,
        "Token-crest log-polar autocorrelation lattice sync kernel; not wired in PortalGpu."),
    desc("tps_dewarp_d4.wgsl", "https://ns.civics.au/render/fx#tps-dewarp-d4", shaders::TPS_DEWARP_D4_WGSL,
        TPS_B, TPS_E, Io::ComputeBufferTransform, AnvilRuntimeProfile::H2, true, false, false, W::PartiallyWired,
        "Token-crest TPS dewarp + D4 8-state pilot correlator; not wired in PortalGpu."),
    desc("huber_scratch_erasure.wgsl", "https://ns.civics.au/render/fx#huber-scratch-erasure", shaders::HUBER_SCRATCH_ERASURE_WGSL,
        HUBER_B, HUBER_E, Io::ComputeBufferTransform, AnvilRuntimeProfile::H2, true, false, false, W::PartiallyWired,
        "Token-crest Huber/Tukey LLR erasure + S4 Sobel subtraction; not wired in PortalGpu."),
    desc("projector.wgsl", "https://ns.civics.au/render/fx#tensor-projector", shaders::PROJECTOR_WGSL,
        PROJECTOR_B, PROJECTOR_E, Io::GraphicsReadSampled, AnvilRuntimeProfile::H1, false, false, false, W::Wired,
        "Prepends spectral.wgsl; wired in PortalGpu 10D tensor node + R32Uint picking pass."),
    desc("slab_mesh.wgsl", "https://ns.civics.au/render/fx#slab-mesh", shaders::SLAB_MESH_WGSL,
        SLAB_B, SLAB_E, Io::GraphicsReadSampled, AnvilRuntimeProfile::H0, false, false, false, W::PartiallyWired,
        "Prepends shadow_receiver.wgsl; 0 SSBOs & 9 texture units (WebGL2-safe); full slab loop in R3a."),
];

pub fn find_audited_shader(shader_file: &str) -> Option<&'static ShaderContractDescriptor> {
    AUDITED_22_SHADERS.iter().find(|d| d.shader_file == shader_file)
}

pub fn find_audited_shader_by_iri(iri: &str) -> Option<&'static ShaderContractDescriptor> {
    AUDITED_22_SHADERS.iter().find(|d| d.capability_iri == iri)
}
