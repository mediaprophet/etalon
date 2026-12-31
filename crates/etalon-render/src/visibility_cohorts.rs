//! Visibility-buffer payload packing, `O(VertexFormats)` geometry PSO deduplication,
//! and tile-based material cohort compute binning.
//!
//! Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.

use std::collections::{BTreeMap, BTreeSet};
use std::mem::{align_of, offset_of, size_of};

use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::meshlet_dag::CohortDescriptor;

pub const EMPTY_MATERIAL_ID: u32 = u32::MAX;
pub const MAX_PACKED_INSTANCE_ID: u32 = (1 << 24) - 1;
pub const MAX_PACKED_PRIMITIVE_ID: u32 = (1 << 24) - 1;
pub const MAX_PACKED_MATERIAL_ID: u32 = u16::MAX as u32;
pub const DEFAULT_COHORT_WORKGROUP_THREADS: u32 = 64;
pub const DEFAULT_TILE_DIM: u32 = 16;

/// Scatter pass contract: zero `material_counts` and `offset_cursor`, run `bin_tile_counts`,
/// run `build_cohort_batches`, seed per-material cursors from `batches[m].pixel_offset`, and
/// scatter active pixel indices into contiguous slices of length `batches[m].pixel_count`.
pub const VISIBILITY_BIN_WGSL: &str = r#"
struct VisibilityPixel {
    instance_id: u32,
    primitive_id: u32,
    material_id: u32,
}

struct CohortDispatchBatch {
    material_id: u32,
    pixel_count: u32,
    workgroups_x: u32,
    pixel_offset: u32,
}

struct VisibilityBinParams {
    image_width: u32,
    image_height: u32,
    max_materials: u32,
    threads_per_workgroup: u32,
}

@group(0) @binding(0) var<uniform> params: VisibilityBinParams;
@group(0) @binding(1) var<storage, read> vis_pixels: array<VisibilityPixel>;
@group(0) @binding(2) var<storage, read_write> material_counts: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> batches: array<CohortDispatchBatch>;
@group(0) @binding(4) var<storage, read_write> offset_cursor: atomic<u32>;

const EMPTY_MAT: u32 = 0xffffffffu;

@compute @workgroup_size(8, 8, 1)
fn bin_tile_counts(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (params.image_width == 0u || gid.x >= params.image_width || gid.y >= params.image_height) { return; }
    if (gid.y > 0xffffffffu / params.image_width) { return; }
    let row_base = gid.y * params.image_width;
    if (gid.x > 0xffffffffu - row_base) { return; }
    let idx = row_base + gid.x;
    if (idx >= arrayLength(&vis_pixels)) { return; }
    let vis = vis_pixels[idx];
    if (vis.material_id == EMPTY_MAT || vis.material_id >= params.max_materials || vis.material_id >= arrayLength(&material_counts)) { return; }
    atomicAdd(&material_counts[vis.material_id], 1u);
}

@compute @workgroup_size(64, 1, 1)
fn build_cohort_batches(@builtin(global_invocation_id) gid: vec3<u32>) {
    let mat_id = gid.x;
    if (mat_id >= params.max_materials || mat_id >= arrayLength(&material_counts) || mat_id >= arrayLength(&batches)) { return; }
    let count = atomicLoad(&material_counts[mat_id]);
    let threads = max(params.threads_per_workgroup, 1u);
    if (count > 0u) {
        let workgroups = (count - 1u) / threads + 1u;
        let offset = atomicAdd(&offset_cursor, count);
        batches[mat_id] = CohortDispatchBatch(mat_id, count, workgroups, offset);
    } else {
        batches[mat_id] = CohortDispatchBatch(mat_id, 0u, 0u, 0u);
    }
}
"#;

#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum VisibilityCohortError {
    #[error("packed field `{field}` value {value} exceeds max {max}")]
    PackOverflow { field: &'static str, value: u32, max: u32 },
    #[error("invalid material id {material_id} (max {max_material_id})")]
    InvalidMaterialId { material_id: u32, max_material_id: u32 },
    #[error("empty material sentinel cannot be registered for geometry draw")]
    EmptyMaterialDraw,
    #[error("invalid visibility bin config: {reason}")]
    InvalidConfig { reason: &'static str },
    #[error("tile pixel count {actual} exceeds max {max}")]
    TilePixelOverflow { actual: usize, max: usize },
    #[error("arithmetic overflow while computing {context}")]
    ArithmeticOverflow { context: &'static str },
    #[error("missing cohort descriptor for material id {material_id}")]
    MissingCohortDescriptor { material_id: u32 },
    #[error("duplicate cohort descriptor for material id {material_id}")]
    DuplicateCohortMaterial { material_id: u32 },
    #[error("invalid cohort descriptor for material id {material_id}")]
    InvalidCohortDescriptor { material_id: u32 },
    #[error("prism validation failed: {0}")]
    PrismValidation(String),
    #[error("missing expected WGSL struct `{struct_name}`")]
    MissingShaderStruct { struct_name: &'static str },
    #[error("layout mismatch for `{struct_name}`: {detail}")]
    LayoutMismatch { struct_name: &'static str, detail: String },
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Pod, Zeroable, Serialize, Deserialize)]
pub struct VisibilityPayload { pub instance_id: u32, pub primitive_id: u32, pub material_id: u32 }
const _: [(); 12] = [(); size_of::<VisibilityPayload>()];
const _: [(); 4] = [(); align_of::<VisibilityPayload>()];

impl VisibilityPayload {
    pub const EMPTY: Self = Self { instance_id: 0, primitive_id: 0, material_id: EMPTY_MATERIAL_ID };
    #[inline] pub const fn new(instance_id: u32, primitive_id: u32, material_id: u32) -> Self { Self { instance_id, primitive_id, material_id } }
    #[inline] pub const fn is_empty(self) -> bool { self.material_id == EMPTY_MATERIAL_ID }

    pub fn pack_u64(self) -> Result<u64, VisibilityCohortError> {
        if self.instance_id > MAX_PACKED_INSTANCE_ID {
            return Err(VisibilityCohortError::PackOverflow { field: "instance_id", value: self.instance_id, max: MAX_PACKED_INSTANCE_ID });
        }
        if self.primitive_id > MAX_PACKED_PRIMITIVE_ID {
            return Err(VisibilityCohortError::PackOverflow { field: "primitive_id", value: self.primitive_id, max: MAX_PACKED_PRIMITIVE_ID });
        }
        if self.material_id > MAX_PACKED_MATERIAL_ID {
            return Err(VisibilityCohortError::PackOverflow { field: "material_id", value: self.material_id, max: MAX_PACKED_MATERIAL_ID });
        }
        Ok(((self.instance_id as u64) << 40) | ((self.primitive_id as u64) << 16) | (self.material_id as u64))
    }

    #[inline]
    pub const fn unpack_u64(packed: u64) -> Self {
        Self { instance_id: ((packed >> 40) & 0x00ff_ffff) as u32, primitive_id: ((packed >> 16) & 0x00ff_ffff) as u32, material_id: (packed & 0xffff) as u32 }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct VertexFormatId(pub u32);
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct GeometryPsoHandle(pub u32);

#[derive(Clone, Debug, Default)]
pub struct GeometryPsoRegistry {
    psos_by_format: BTreeMap<VertexFormatId, GeometryPsoHandle>,
    distinct_materials: BTreeSet<u32>,
    total_draws: u64,
}

impl GeometryPsoRegistry {
    pub fn new() -> Self { Self::default() }
    pub fn register_draw(&mut self, vertex_format: VertexFormatId, material_id: u32) -> Result<GeometryPsoHandle, VisibilityCohortError> {
        if material_id == EMPTY_MATERIAL_ID { return Err(VisibilityCohortError::EmptyMaterialDraw); }
        let next_id = u32::try_from(self.psos_by_format.len())
            .map_err(|_| VisibilityCohortError::ArithmeticOverflow { context: "geometry PSO handle id" })?;
        let next_draws = self.total_draws.checked_add(1)
            .ok_or(VisibilityCohortError::ArithmeticOverflow { context: "geometry draw counter" })?;
        let handle = *self.psos_by_format.entry(vertex_format).or_insert(GeometryPsoHandle(next_id));
        self.distinct_materials.insert(material_id);
        self.total_draws = next_draws;
        Ok(handle)
    }
    #[inline] pub fn unique_pso_count(&self) -> usize { self.psos_by_format.len() }
    #[inline] pub fn distinct_material_count(&self) -> usize { self.distinct_materials.len() }
    #[inline] pub fn total_draw_count(&self) -> u64 { self.total_draws }
    #[inline] pub fn handle_for(&self, fmt: VertexFormatId) -> Option<GeometryPsoHandle> { self.psos_by_format.get(&fmt).copied() }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Pod, Zeroable, Serialize, Deserialize)]
pub struct CohortDispatchBatch { pub material_id: u32, pub pixel_count: u32, pub workgroups_x: u32, pub pixel_offset: u32 }
const _: [(); 16] = [(); size_of::<CohortDispatchBatch>()];
const _: [(); 4] = [(); align_of::<CohortDispatchBatch>()];

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Pod, Zeroable, Serialize, Deserialize)]
pub struct VisibilityBinParams { pub image_width: u32, pub image_height: u32, pub max_materials: u32, pub threads_per_workgroup: u32 }
const _: [(); 16] = [(); size_of::<VisibilityBinParams>()];
const _: [(); 4] = [(); align_of::<VisibilityBinParams>()];

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TileMaterialBin {
    pub tile_x: u32,
    pub tile_y: u32,
    pub material_id: u32,
    pub pixel_indices: Vec<u32>,
    pub cohort_batch: CohortDispatchBatch,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VisibilityBinConfig {
    pub tile_width: u32,
    pub tile_height: u32,
    pub max_material_id: u32,
    pub max_pixels_per_tile: usize,
    pub threads_per_workgroup: u32,
}

impl Default for VisibilityBinConfig {
    fn default() -> Self {
        Self {
            tile_width: DEFAULT_TILE_DIM, tile_height: DEFAULT_TILE_DIM,
            max_material_id: MAX_PACKED_MATERIAL_ID,
            max_pixels_per_tile: (DEFAULT_TILE_DIM * DEFAULT_TILE_DIM) as usize,
            threads_per_workgroup: DEFAULT_COHORT_WORKGROUP_THREADS,
        }
    }
}

impl VisibilityBinConfig {
    pub fn validate(&self) -> Result<usize, VisibilityCohortError> {
        if self.tile_width == 0 || self.tile_height == 0 {
            return Err(VisibilityCohortError::InvalidConfig { reason: "tile dimensions must be non-zero" });
        }
        if self.threads_per_workgroup == 0 {
            return Err(VisibilityCohortError::InvalidConfig { reason: "threads_per_workgroup must be non-zero" });
        }
        if self.max_material_id == EMPTY_MATERIAL_ID {
            return Err(VisibilityCohortError::InvalidConfig { reason: "max_material_id must not equal EMPTY_MATERIAL_ID" });
        }
        let tile_area = self.tile_width.checked_mul(self.tile_height)
            .and_then(|v| usize::try_from(v).ok())
            .ok_or(VisibilityCohortError::ArithmeticOverflow { context: "tile pixel capacity" })?;
        if tile_area > self.max_pixels_per_tile {
            return Err(VisibilityCohortError::TilePixelOverflow { actual: tile_area, max: self.max_pixels_per_tile });
        }
        Ok(tile_area)
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VisibilityBinResult {
    pub bins: Vec<TileMaterialBin>,
    pub batches: Vec<CohortDispatchBatch>,
    pub active_pixel_count: u32,
    pub skipped_empty_pixels: u32,
}

pub fn bin_visibility_tile(
    tile_x: u32, tile_y: u32, pixels: &[VisibilityPayload], config: &VisibilityBinConfig,
) -> Result<VisibilityBinResult, VisibilityCohortError> {
    let pixel_cap = config.validate()?.min(config.max_pixels_per_tile);
    if pixels.len() > pixel_cap {
        return Err(VisibilityCohortError::TilePixelOverflow { actual: pixels.len(), max: pixel_cap });
    }
    let mut grouped: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    let (mut active_pixel_count, mut skipped_empty_pixels) = (0u32, 0u32);
    for (idx, pixel) in pixels.iter().copied().enumerate() {
        if pixel.is_empty() {
            skipped_empty_pixels = skipped_empty_pixels.checked_add(1)
                .ok_or(VisibilityCohortError::ArithmeticOverflow { context: "skipped pixel counter" })?;
            continue;
        }
        if pixel.material_id > config.max_material_id {
            return Err(VisibilityCohortError::InvalidMaterialId { material_id: pixel.material_id, max_material_id: config.max_material_id });
        }
        let pixel_idx = u32::try_from(idx).map_err(|_| VisibilityCohortError::ArithmeticOverflow { context: "pixel index" })?;
        grouped.entry(pixel.material_id).or_default().push(pixel_idx);
        active_pixel_count = active_pixel_count.checked_add(1)
            .ok_or(VisibilityCohortError::ArithmeticOverflow { context: "active pixel counter" })?;
    }
    let (mut bins, mut batches, mut cursor) = (Vec::with_capacity(grouped.len()), Vec::with_capacity(grouped.len()), 0u32);
    for (material_id, pixel_indices) in grouped {
        let pixel_count = u32::try_from(pixel_indices.len())
            .map_err(|_| VisibilityCohortError::ArithmeticOverflow { context: "bin pixel count" })?;
        let batch = CohortDispatchBatch {
            material_id, pixel_count, workgroups_x: pixel_count.div_ceil(config.threads_per_workgroup), pixel_offset: cursor,
        };
        cursor = cursor.checked_add(pixel_count)
            .ok_or(VisibilityCohortError::ArithmeticOverflow { context: "pixel offset cursor" })?;
        bins.push(TileMaterialBin { tile_x, tile_y, material_id, pixel_indices, cohort_batch: batch });
        batches.push(batch);
    }
    Ok(VisibilityBinResult { bins, batches, active_pixel_count, skipped_empty_pixels })
}

pub fn match_cohort_descriptors<'a>(
    batches: &[CohortDispatchBatch], cohorts: &'a [CohortDescriptor],
) -> Result<Vec<(CohortDispatchBatch, &'a CohortDescriptor)>, VisibilityCohortError> {
    let mut by_material = BTreeMap::new();
    for cohort in cohorts {
        if cohort.matter_id == EMPTY_MATERIAL_ID {
            return Err(VisibilityCohortError::InvalidCohortDescriptor { material_id: cohort.matter_id });
        }
        cohort.validate().map_err(|_| VisibilityCohortError::InvalidCohortDescriptor { material_id: cohort.matter_id })?;
        if by_material.insert(cohort.matter_id, cohort).is_some() {
            return Err(VisibilityCohortError::DuplicateCohortMaterial { material_id: cohort.matter_id });
        }
    }
    let mut linked = Vec::with_capacity(batches.len());
    for &batch in batches {
        let desc = by_material.get(&batch.material_id).copied()
            .ok_or(VisibilityCohortError::MissingCohortDescriptor { material_id: batch.material_id })?;
        linked.push((batch, desc));
    }
    Ok(linked)
}

struct ExpectedStructAbi { name: &'static str, size: u32, align: u32, members: &'static [(&'static str, u32)] }

const EXPECTED_WGSL_STRUCTS: &[ExpectedStructAbi] = &[
    ExpectedStructAbi {
        name: "VisibilityPixel", size: size_of::<VisibilityPayload>() as u32, align: align_of::<VisibilityPayload>() as u32,
        members: &[("instance_id", offset_of!(VisibilityPayload, instance_id) as u32), ("primitive_id", offset_of!(VisibilityPayload, primitive_id) as u32), ("material_id", offset_of!(VisibilityPayload, material_id) as u32)],
    },
    ExpectedStructAbi {
        name: "CohortDispatchBatch", size: size_of::<CohortDispatchBatch>() as u32, align: align_of::<CohortDispatchBatch>() as u32,
        members: &[("material_id", offset_of!(CohortDispatchBatch, material_id) as u32), ("pixel_count", offset_of!(CohortDispatchBatch, pixel_count) as u32), ("workgroups_x", offset_of!(CohortDispatchBatch, workgroups_x) as u32), ("pixel_offset", offset_of!(CohortDispatchBatch, pixel_offset) as u32)],
    },
    ExpectedStructAbi {
        name: "VisibilityBinParams", size: size_of::<VisibilityBinParams>() as u32, align: align_of::<VisibilityBinParams>() as u32,
        members: &[("image_width", offset_of!(VisibilityBinParams, image_width) as u32), ("image_height", offset_of!(VisibilityBinParams, image_height) as u32), ("max_materials", offset_of!(VisibilityBinParams, max_materials) as u32), ("threads_per_workgroup", offset_of!(VisibilityBinParams, threads_per_workgroup) as u32)],
    },
];

pub fn validate_visibility_bin_wgsl() -> Result<(), VisibilityCohortError> { validate_wgsl_source(VISIBILITY_BIN_WGSL) }

fn validate_wgsl_source(src: &str) -> Result<(), VisibilityCohortError> {
    let module = prism::front::wgsl::parse_str(src).map_err(|e| VisibilityCohortError::PrismValidation(e.to_string()))?;
    prism::valid::Validator::new(prism::valid::ValidationFlags::all(), prism::valid::Capabilities::default())
        .validate(&module).map_err(|e| VisibilityCohortError::PrismValidation(e.to_string()))?;
    let mut layouter = prism::proc::Layouter::default();
    layouter.update(module.to_ctx()).map_err(|e| VisibilityCohortError::PrismValidation(e.to_string()))?;
    let mut found = BTreeSet::new();
    for (handle, ty) in module.types.iter() {
        let Some(spec) = ty.name.as_deref().and_then(|n| EXPECTED_WGSL_STRUCTS.iter().find(|s| s.name == n)) else { continue };
        let layout = layouter[handle];
        let expected_align = prism::proc::Alignment::new(spec.align)
            .ok_or_else(|| VisibilityCohortError::LayoutMismatch { struct_name: spec.name, detail: format!("non-pow2 align {}", spec.align) })?;
        if layout.size != spec.size || layout.alignment != expected_align {
            return Err(VisibilityCohortError::LayoutMismatch {
                struct_name: spec.name,
                detail: format!("size rust={} wgsl={}, align rust={} wgsl={}", spec.size, layout.size, spec.align, layout.alignment),
            });
        }
        let prism::TypeInner::Struct { members, .. } = &ty.inner else {
            return Err(VisibilityCohortError::LayoutMismatch { struct_name: spec.name, detail: "not a struct".into() });
        };
        if members.len() != spec.members.len() {
            return Err(VisibilityCohortError::LayoutMismatch {
                struct_name: spec.name, detail: format!("member count rust={} wgsl={}", spec.members.len(), members.len()),
            });
        }
        for (m, &(exp_name, exp_off)) in members.iter().zip(spec.members) {
            if m.name.as_deref() != Some(exp_name) || m.offset != exp_off {
                return Err(VisibilityCohortError::LayoutMismatch {
                    struct_name: spec.name, detail: format!("member rust=({exp_name}@{exp_off}) wgsl=({:?}@{})", m.name, m.offset),
                });
            }
        }
        found.insert(spec.name);
    }
    for spec in EXPECTED_WGSL_STRUCTS {
        if !found.contains(spec.name) { return Err(VisibilityCohortError::MissingShaderStruct { struct_name: spec.name }); }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::meshlet_dag::COHORT_FLAG_WIND_COUPLED;

    #[test]
    fn visibility_payload_abi_and_pack_roundtrip() {
        let p = VisibilityPayload::new(42_001, 1_234_567, 777);
        assert_eq!(*bytemuck::from_bytes::<VisibilityPayload>(bytemuck::bytes_of(&p)), p);
        assert_eq!(VisibilityPayload::unpack_u64(p.pack_u64().unwrap()), p);
        assert!(VisibilityPayload::EMPTY.is_empty());
        assert!(matches!(VisibilityPayload::new(MAX_PACKED_INSTANCE_ID + 1, 0, 0).pack_u64(), Err(VisibilityCohortError::PackOverflow { field: "instance_id", .. })));
        assert!(matches!(VisibilityPayload::new(0, MAX_PACKED_PRIMITIVE_ID + 1, 0).pack_u64(), Err(VisibilityCohortError::PackOverflow { field: "primitive_id", .. })));
        assert!(matches!(VisibilityPayload::new(0, 0, MAX_PACKED_MATERIAL_ID + 1).pack_u64(), Err(VisibilityCohortError::PackOverflow { field: "material_id", .. })));
    }

    #[test]
    fn geometry_pso_registry_is_o_vertex_formats() {
        let mut reg = GeometryPsoRegistry::new();
        let formats = [VertexFormatId(1), VertexFormatId(2), VertexFormatId(3)];
        for material_id in 0..1_000u32 { reg.register_draw(formats[(material_id as usize) % 3], material_id).unwrap(); }
        assert_eq!((reg.unique_pso_count(), reg.distinct_material_count(), reg.total_draw_count()), (3, 1_000, 1_000));
        assert_eq!(reg.register_draw(formats[0], EMPTY_MATERIAL_ID), Err(VisibilityCohortError::EmptyMaterialDraw));
    }

    #[test]
    fn bin_visibility_tile_groups_and_rejects_invalid() {
        let cfg = VisibilityBinConfig { tile_width: 4, tile_height: 4, max_material_id: 100, max_pixels_per_tile: 64, threads_per_workgroup: 2 };
        let pixels = vec![VisibilityPayload::new(1, 10, 7), VisibilityPayload::EMPTY, VisibilityPayload::new(2, 11, 3), VisibilityPayload::new(3, 12, 7), VisibilityPayload::new(4, 13, 7)];
        let res = bin_visibility_tile(2, 5, &pixels, &cfg).unwrap();
        assert_eq!((res.active_pixel_count, res.skipped_empty_pixels), (4, 1));
        assert_eq!(res.batches, vec![
            CohortDispatchBatch { material_id: 3, pixel_count: 1, workgroups_x: 1, pixel_offset: 0 },
            CohortDispatchBatch { material_id: 7, pixel_count: 3, workgroups_x: 2, pixel_offset: 1 },
        ]);
        assert!(matches!(bin_visibility_tile(0, 0, &[VisibilityPayload::new(0, 0, 101)], &cfg), Err(VisibilityCohortError::InvalidMaterialId { material_id: 101, max_material_id: 100 })));
        assert!(matches!(bin_visibility_tile(0, 0, &vec![VisibilityPayload::EMPTY; 17], &cfg), Err(VisibilityCohortError::TilePixelOverflow { actual: 17, max: 16 })));
        let mut zero_wg = cfg;
        zero_wg.threads_per_workgroup = 0;
        assert!(matches!(bin_visibility_tile(0, 0, &pixels, &zero_wg), Err(VisibilityCohortError::InvalidConfig { .. })));
    }

    #[test]
    fn visibility_bin_wgsl_validates_abi_and_rejects_bad_cohorts_or_structs() {
        validate_visibility_bin_wgsl().unwrap();
        assert!(matches!(validate_wgsl_source("@compute @workgroup_size(1) fn noop() {}"), Err(VisibilityCohortError::MissingShaderStruct { .. })));
        let bad_offset = "struct VisibilityPixel { instance_id: u32, primitive_id: u32, @align(16) material_id: u32 } struct CohortDispatchBatch { material_id: u32, pixel_count: u32, workgroups_x: u32, pixel_offset: u32 } struct VisibilityBinParams { image_width: u32, image_height: u32, max_materials: u32, threads_per_workgroup: u32 } @compute @workgroup_size(1) fn noop() {}";
        assert!(matches!(validate_wgsl_source(bad_offset), Err(VisibilityCohortError::LayoutMismatch { struct_name: "VisibilityPixel", .. })));
        #[cfg(not(target_arch = "wasm32"))]
        {
            let module = prism::front::wgsl::parse_str(VISIBILITY_BIN_WGSL).unwrap();
            let info = prism::valid::Validator::new(prism::valid::ValidationFlags::all(), prism::valid::Capabilities::default()).validate(&module).unwrap();
            assert!(!prism::back::spv::write_vec(&module, &info, &prism::back::spv::Options::default(), None).unwrap().is_empty());
        }
        let batch = CohortDispatchBatch { material_id: 7, pixel_count: 3, workgroups_x: 1, pixel_offset: 0 };
        let c1 = CohortDescriptor::from_circular_cantilever(0, 16, 0.005, 7, 1.0e9, 0.1, COHORT_FLAG_WIND_COUPLED);
        let c_empty = CohortDescriptor::from_circular_cantilever(0, 16, 0.005, EMPTY_MATERIAL_ID, 1.0e9, 0.1, COHORT_FLAG_WIND_COUPLED);
        assert_eq!(match_cohort_descriptors(&[batch], &[c1]).unwrap()[0].1.matter_id, 7);
        assert!(matches!(match_cohort_descriptors(&[batch], &[]), Err(VisibilityCohortError::MissingCohortDescriptor { material_id: 7 })));
        assert!(matches!(match_cohort_descriptors(&[batch], &[c1, c1]), Err(VisibilityCohortError::DuplicateCohortMaterial { material_id: 7 })));
        assert!(matches!(match_cohort_descriptors(&[], &[c_empty]), Err(VisibilityCohortError::InvalidCohortDescriptor { material_id: EMPTY_MATERIAL_ID })));
    }
}
