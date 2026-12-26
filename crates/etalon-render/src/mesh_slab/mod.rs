//! Unified Multi-Modal GPU Mesh Slab & `.10d` Living Container Residency (`MeshSlabArenaGpu`).
//!
//! Implements Epic 2 of the Superior Game Engine Master Plan:
//! - Zero-heap `SlabRangeAllocator<MAX_RANGES>` sub-allocator for GPU vertex/index buffers.
//! - Multi-modal `ResidentAssetEntry` tracking 4 LOD tiers across B-Rep meshes, Holographic
//!   Proxy-Lens SDFs, `.10d` `MAGIC_SURF` Gaussian surfels, `SGGX` microflake canopies, and
//!   `.10d` `MAGIC_IMPO` hemi-octahedral impostors.
//! - Direct GPU upload of `.10d` `MAGIC_PROC` `ProceduralSynthesisHeader` (`P`,
//!   64 bytes) for GPU-evaluated Voronoi micro-relief, smooth-minimum SDFs, Huxley allometry,
//!   logarithmic spirals, and PGA motor harmonic oscillations.

use bytemuck::{Pod, Zeroable};

/// Representation kind for a `SubmeshSlice` LOD slot (`0..=4`).
pub const REP_KIND_MESH_BREP: u32 = 0;
pub const REP_KIND_HOLOGRAPHIC_SDF_PROXY: u32 = 1;
pub const REP_KIND_SURFEL_CLOUD: u32 = 2;
pub const REP_KIND_SGGX_CANOPY: u32 = 3;
pub const REP_KIND_OCTAHEDRAL_IMPOSTOR: u32 = 4;

/// Sentinel index for an absent `.10d` `PROC1` or `EONT1` header slot.
pub const INVALID_HEADER_SLOT: u16 = 0xFFFF;

/// Maximum resident assets tracked by the zero-heap slab table in portable mode.
pub const MAX_SLAB_RESIDENT_ASSETS: usize = 512;
/// Maximum resident `.10d` `PROC1` synthesis headers in the GPU storage buffer.
pub const MAX_SLAB_PROC_HEADERS: usize = 256;

/// Typed representation archetype for a LOD tier in `ResidentAssetEntry`.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AssetRepresentationKind {
    MeshBRep = REP_KIND_MESH_BREP,
    HolographicSdfProxy = REP_KIND_HOLOGRAPHIC_SDF_PROXY,
    SurfelCloud = REP_KIND_SURFEL_CLOUD,
    SggxCanopy = REP_KIND_SGGX_CANOPY,
    OctahedralImpostor = REP_KIND_OCTAHEDRAL_IMPOSTOR,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct SubmeshSlice {
    pub first_index: u32,
    pub index_count: u32,
    pub base_vertex: i32,
    /// `0 = MeshBRep`, `1 = HolographicSdfProxy`, `2 = SurfelCloud`, `3 = SggxCanopy`, `4 = OctahedralImpostor`.
    pub rep_kind: u32,
    pub aabb_min: [f32; 4],
    pub aabb_max: [f32; 4],
}

const _: [(); 48] = [(); std::mem::size_of::<SubmeshSlice>()];

pub type SubmeshSliceGpu = SubmeshSlice;

/// 256-byte multi-modal resident asset entry tracking 4 LOD tiers and `.10d` `PROC`/`EONT`/`SURF`/`IMPO` bindings.
///
/// Matches `ResidentAssetEntryGpu` in `instance_cull_indirect.wgsl` byte-for-byte.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct ResidentAssetEntry {
    /// 4-tier LOD slices (`LOD0` near .. `LOD3` far).
    pub lod_slices: [SubmeshSlice; 4],
    /// `.10d` `MAGIC_IMPO` hemi-octahedral impostor atlas UV transform (`xy = offset`, `zw = scale`).
    pub impostor_atlas_uv: [f32; 4],
    /// Local bounding sphere `[center_x, center_y, center_z, radius]`.
    pub bounding_sphere: [f32; 4],
    /// Offset into the `.10d` `MAGIC_SURF` surfel storage buffer.
    pub surfel_slice_offset: u32,
    /// Number of Gaussian covariance surfels for this asset.
    pub surfel_count: u32,
    /// Offset into the `.10d` `HOLO` SDF brick pool.
    pub sdf_brick_offset: u32,
    /// Canonical asset identifier.
    pub asset_id: u32,
    /// `.10d` `MAGIC_PROC` `ProceduralSynthesisHeader` slot (`0xFFFF` if none).
    pub proc_header_index: u16,
    /// `.10d` `MAGIC_EONT` `EntityOntologyMiniHeader` slot (`0xFFFF` if none).
    pub eont_header_index: u16,
    /// `.10d` `MAGIC_IMPO` hemi-octahedral impostor atlas layer.
    pub impostor_atlas_layer: u16,
    /// Bit flags (bit 0 = active, bit 1 = casts shadow, bit 2 = skinned).
    pub flags: u16,
    /// Vertex span allocated in `vertex_buffer` for cleanup on `free_asset`.
    pub total_vertex_offset: u32,
    pub total_vertex_count: u32,
}

const _: [(); 256] = [(); std::mem::size_of::<ResidentAssetEntry>()];

pub type ResidentAssetEntryGpu = ResidentAssetEntry;

impl Default for ResidentAssetEntry {
    fn default() -> Self {
        Self {
            lod_slices: [SubmeshSlice::default(); 4],
            impostor_atlas_uv: [0.0, 0.0, 1.0, 1.0],
            bounding_sphere: [0.0, 0.0, 0.0, 1.0],
            surfel_slice_offset: 0,
            surfel_count: 0,
            sdf_brick_offset: 0,
            asset_id: 0,
            proc_header_index: INVALID_HEADER_SLOT,
            eont_header_index: INVALID_HEADER_SLOT,
            impostor_atlas_layer: 0,
            flags: 0,
            total_vertex_offset: 0,
            total_vertex_count: 0,
        }
    }
}

/// 64-byte interleaved vertex record inside `MeshSlabArenaGpu::vertex_buffer`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct MeshSlabVertex {
    pub position: [f32; 3],
    pub uv0_x: f32,
    pub normal: [f32; 3],
    pub uv0_y: f32,
    pub tangent: [f32; 4],
    pub color: [f32; 4],
}

const _: [(); 64] = [(); std::mem::size_of::<MeshSlabVertex>()];

/// 24-byte skeletal skinning vertex attribute record (`JOINTS_0` + `WEIGHTS_0`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct SkinAttrVertex {
    pub joints: [u16; 4],
    pub weights: [f32; 4],
}

const _: [(); 24] = [(); std::mem::size_of::<SkinAttrVertex>()];

/// Capacity configuration for `MeshSlabArenaGpu`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MeshSlabArenaDescriptor {
    pub max_vertices: u32,
    pub max_indices: u32,
    pub max_assets: u32,
    pub max_proc_headers: u32,
    pub max_indirect_commands: u32,
}

impl Default for MeshSlabArenaDescriptor {
    fn default() -> Self {
        Self {
            max_vertices: 65_536,
            max_indices: 196_608,
            max_assets: MAX_SLAB_RESIDENT_ASSETS as u32,
            max_proc_headers: MAX_SLAB_PROC_HEADERS as u32,
            max_indirect_commands: 2_048,
        }
    }
}

mod range;
pub use range::*;
mod residency;
pub use residency::*;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wgsl_resident_asset_entry_matches_rust_256b_layout() {
        let module = prism::front::wgsl::parse_str(crate::shaders::INSTANCE_CULL_INDIRECT_WGSL)
            .expect("instance_cull_indirect.wgsl must parse");
        let mut validator = prism::valid::Validator::new(
            prism::valid::ValidationFlags::all(),
            prism::valid::Capabilities::all(),
        );
        validator
            .validate(&module)
            .expect("instance_cull_indirect.wgsl must validate");

        let mut layouter = prism::proc::Layouter::default();
        layouter
            .update(module.to_ctx())
            .expect("prism layouter update must succeed");

        let (slice_handle, slice_ty) = module
            .types
            .iter()
            .find(|(_, ty)| ty.name.as_deref() == Some("SubmeshSliceGpu"))
            .expect("SubmeshSliceGpu struct present");
        assert_eq!(layouter[slice_handle].size, 48);
        assert_eq!(std::mem::size_of::<SubmeshSlice>(), 48);
        let prism::TypeInner::Struct {
            members: slice_members,
            span: slice_span,
        } = &slice_ty.inner
        else {
            panic!("expected struct for SubmeshSliceGpu");
        };
        assert_eq!(*slice_span, 48);

        let slice_offset = |name: &str| -> u32 {
            slice_members
                .iter()
                .find(|m| m.name.as_deref() == Some(name))
                .unwrap_or_else(|| panic!("missing SubmeshSliceGpu member {name}"))
                .offset
        };
        assert_eq!(
            slice_offset("first_index") as usize,
            std::mem::offset_of!(SubmeshSlice, first_index)
        );
        assert_eq!(
            slice_offset("index_count") as usize,
            std::mem::offset_of!(SubmeshSlice, index_count)
        );
        assert_eq!(
            slice_offset("base_vertex") as usize,
            std::mem::offset_of!(SubmeshSlice, base_vertex)
        );
        assert_eq!(
            slice_offset("rep_kind") as usize,
            std::mem::offset_of!(SubmeshSlice, rep_kind)
        );
        assert_eq!(
            slice_offset("aabb_min") as usize,
            std::mem::offset_of!(SubmeshSlice, aabb_min)
        );
        assert_eq!(
            slice_offset("aabb_max") as usize,
            std::mem::offset_of!(SubmeshSlice, aabb_max)
        );

        let (entry_handle, entry_ty) = module
            .types
            .iter()
            .find(|(_, ty)| ty.name.as_deref() == Some("ResidentAssetEntryGpu"))
            .expect("ResidentAssetEntryGpu struct present");
        assert_eq!(layouter[entry_handle].size, 256);
        assert_eq!(std::mem::size_of::<ResidentAssetEntry>(), 256);
        let prism::TypeInner::Struct {
            members: entry_members,
            span: entry_span,
        } = &entry_ty.inner
        else {
            panic!("expected struct for ResidentAssetEntryGpu");
        };
        assert_eq!(*entry_span, 256);

        let entry_offset = |name: &str| -> u32 {
            entry_members
                .iter()
                .find(|m| m.name.as_deref() == Some(name))
                .unwrap_or_else(|| panic!("missing ResidentAssetEntryGpu member {name}"))
                .offset
        };
        assert_eq!(
            entry_offset("lods") as usize,
            std::mem::offset_of!(ResidentAssetEntry, lod_slices)
        );
        assert_eq!(
            entry_offset("impostor_atlas_uv") as usize,
            std::mem::offset_of!(ResidentAssetEntry, impostor_atlas_uv)
        );
        assert_eq!(
            entry_offset("bounding_sphere") as usize,
            std::mem::offset_of!(ResidentAssetEntry, bounding_sphere)
        );
        assert_eq!(
            entry_offset("surfel_slice_offset") as usize,
            std::mem::offset_of!(ResidentAssetEntry, surfel_slice_offset)
        );
        assert_eq!(
            entry_offset("surfel_count") as usize,
            std::mem::offset_of!(ResidentAssetEntry, surfel_count)
        );
        assert_eq!(
            entry_offset("sdf_brick_offset") as usize,
            std::mem::offset_of!(ResidentAssetEntry, sdf_brick_offset)
        );
        assert_eq!(
            entry_offset("asset_id") as usize,
            std::mem::offset_of!(ResidentAssetEntry, asset_id)
        );
        assert_eq!(
            entry_offset("packed_header_indices") as usize,
            std::mem::offset_of!(ResidentAssetEntry, proc_header_index)
        );
        assert_eq!(
            entry_offset("packed_header_indices") as usize + 2,
            std::mem::offset_of!(ResidentAssetEntry, eont_header_index)
        );
        assert_eq!(
            entry_offset("packed_impostor_and_flags") as usize,
            std::mem::offset_of!(ResidentAssetEntry, impostor_atlas_layer)
        );
        assert_eq!(
            entry_offset("packed_impostor_and_flags") as usize + 2,
            std::mem::offset_of!(ResidentAssetEntry, flags)
        );
        assert_eq!(
            entry_offset("total_vertex_offset") as usize,
            std::mem::offset_of!(ResidentAssetEntry, total_vertex_offset)
        );
        assert_eq!(
            entry_offset("total_vertex_count") as usize,
            std::mem::offset_of!(ResidentAssetEntry, total_vertex_count)
        );
    }
}
