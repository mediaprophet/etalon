//! Copyright (c) 2026-2027 Timothy Charles Holborn. CC BY-NC-ND 4.0.
//! TileLang-style `128-byte` XOR bank-conflict-free Shared Local Memory (`SLM`) core-matrix
//! swizzle planner and 32-bank conflict verifier (`D06-03`, `D06-26`, `D19-26`).

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::anvil_profile::AnvilCapabilityProfile;
use crate::arena_passes::SlmAliasingPlan;

pub const SLM_NUM_BANKS: u32 = 32;
pub const SLM_BANK_WIDTH_BYTES: u32 = 4;
pub const SLM_SWIZZLE_128B_BYTES: u32 = 128;
pub const SLM_CORE_ATOM_BYTES: u32 = 16;
pub const PORTABLE_MAX_SLM_BYTES: u32 = 49_152;

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CoreMatrixBackend {
    CudaMmaSync,
    HopperWgmma,
    BlackwellTcgen05,
    VulkanCoopMat,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SlmSwizzleTileRequest {
    pub name: String,
    pub rows: u32,
    pub row_bytes: u32,
    pub barrier_epoch_start: u32,
    pub barrier_epoch_end: u32,
    pub backend: CoreMatrixBackend,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SlmSwizzledTileAllocation {
    pub name: String,
    pub base_offset_bytes: u32,
    pub rows: u32,
    pub stride_bytes: u32,
    pub size_bytes: u32,
    pub backend: CoreMatrixBackend,
    pub wgmma_descriptor_bits: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SlmSwizzleLayoutPlan {
    pub effective_slm_cap_bytes: u32,
    pub unaliased_bytes: u32,
    pub aliased_bytes: u32,
    pub allocations: Vec<SlmSwizzledTileAllocation>,
}

#[derive(Error, Debug, Clone, PartialEq, Eq)]
pub enum SlmSwizzleError {
    #[error("invalid swizzle tile `{name}`: rows={rows}, row_bytes={row_bytes}")]
    InvalidTileDimensions { name: String, rows: u32, row_bytes: u32 },
    #[error("swizzle stride {stride_bytes} B must be a non-zero multiple of 128 B (col_bytes={col_bytes})")]
    InvalidStrideOrColumn { col_bytes: u32, stride_bytes: u32 },
    #[error("aliased swizzled SLM {aliased_bytes} B exceeds budget {cap_bytes} B")]
    SlmBudgetExceeded { aliased_bytes: u32, cap_bytes: u32 },
    #[error("detected {conflicts} shared-memory 32-bank conflicts across warp lanes")]
    BankConflictDetected { conflicts: u32 },
    #[error("WGSL validation error: {0}")]
    WgslValidation(String),
}

#[inline]
pub const fn align_up_128b(bytes: u32) -> u32 {
    let rem = bytes % SLM_SWIZZLE_128B_BYTES;
    if rem == 0 { bytes } else { bytes.saturating_add(SLM_SWIZZLE_128B_BYTES - rem) }
}

/// Computes the `128-byte` XOR bank-conflict-free SLM byte offset (`Swizzle<3, 4, 3>`).
/// Maps `(row, col_bytes)` inside a `128 B`-strided tile by XORing `(row & 7) << 4` into `col_bytes`.
#[inline]
pub const fn swizzle_128b_byte_offset(row: u32, col_bytes: u32, stride_bytes: u32) -> u32 {
    let xor_mask = (row & 7) << 4;
    row.saturating_mul(stride_bytes).saturating_add(col_bytes ^ xor_mask)
}

pub const fn checked_swizzle_128b_byte_offset(
    row: u32,
    col_bytes: u32,
    stride_bytes: u32,
) -> Result<u32, SlmSwizzleError> {
    if stride_bytes == 0
        || !stride_bytes.is_multiple_of(SLM_SWIZZLE_128B_BYTES)
        || col_bytes >= stride_bytes
        || !col_bytes.is_multiple_of(SLM_BANK_WIDTH_BYTES)
    {
        return Err(SlmSwizzleError::InvalidStrideOrColumn { col_bytes, stride_bytes });
    }
    Ok(swizzle_128b_byte_offset(row, col_bytes, stride_bytes))
}

#[inline]
pub const fn slm_bank_index(byte_offset: u32) -> u32 {
    (byte_offset >> 2) & (SLM_NUM_BANKS - 1)
}

/// Encodes a Hopper `wgmma` / Blackwell `tcgen05` 64-bit shared-memory matrix descriptor
/// with `layout_type = 1` (`128B` XOR swizzle in bits `[63:62]`).
#[inline]
pub const fn encode_wgmma_smem_desc_128b(base_offset_bytes: u32, stride_bytes: u32) -> u64 {
    let start_addr_16b = ((base_offset_bytes >> 4) & 0x3FFF) as u64;
    let lbo_16b = ((SLM_SWIZZLE_128B_BYTES * 8) >> 4) as u64 & 0x3FFF;
    let sbo_16b = ((stride_bytes * 8) >> 4) as u64 & 0x3FFF;
    start_addr_16b | (lbo_16b << 16) | (sbo_16b << 32) | (1u64 << 62)
}

/// Counts hardware 32-bank conflicts for a 32-lane warp access of `access_bytes` (`4` or `16`).
/// A `16-byte` (`128-bit`) warp load executes in 4 hardware `128-byte` wavefront phases of 8 lanes;
/// a `4-byte` (`32-bit`) warp load executes in 1 wavefront phase across all 32 lanes.
pub fn count_warp_32bank_conflicts(lane_offsets: &[u32; 32], access_bytes: u32) -> u32 {
    let words_per_lane = (access_bytes / 4).clamp(1, 4);
    let lanes_per_phase = (32 / words_per_lane) as usize;
    let mut total_conflicts = 0u32;
    for phase_base in (0..32).step_by(lanes_per_phase) {
        let mut bank_words: [Vec<u32>; 32] = std::array::from_fn(|_| Vec::new());
        for &base in &lane_offsets[phase_base..phase_base + lanes_per_phase] {
            for w in 0..words_per_lane {
                let addr = base.saturating_add(w * 4);
                let bank = slm_bank_index(addr) as usize;
                let word_addr = addr >> 2;
                if !bank_words[bank].contains(&word_addr) {
                    bank_words[bank].push(word_addr);
                }
            }
        }
        for words in &bank_words {
            if words.len() > 1 {
                total_conflicts += (words.len() - 1) as u32;
            }
        }
    }
    total_conflicts
}

/// Exhaustively verifies `0` 32-bank shared-memory conflicts across all 32 warp lanes for
/// `ldmatrix.x4` row-major, `ldmatrix.x4.trans` column-major, `cp.async` `16B` HBM->SLM stores,
/// and 32-lane `4B` core-matrix reads over `stride_bytes` (multiple of `128 B`).
pub fn verify_zero_32bank_conflicts_128b(stride_bytes: u32) -> Result<(), SlmSwizzleError> {
    if stride_bytes == 0 || !stride_bytes.is_multiple_of(SLM_SWIZZLE_128B_BYTES) {
        return Err(SlmSwizzleError::InvalidStrideOrColumn { col_bytes: 0, stride_bytes });
    }
    let ldmatrix_x4: [u32; 32] = std::array::from_fn(|l| {
        let row = (l as u32) & 15;
        let col_bytes = ((l as u32) >> 4) * SLM_CORE_ATOM_BYTES;
        swizzle_128b_byte_offset(row, col_bytes, stride_bytes)
    });
    let ldmatrix_trans: [u32; 32] = std::array::from_fn(|l| {
        let lu = l as u32;
        let row = (lu & 7) + ((lu >> 4) * 8);
        let col_bytes = ((lu >> 3) & 1) * SLM_CORE_ATOM_BYTES;
        swizzle_128b_byte_offset(row, col_bytes, stride_bytes)
    });
    let cp_async_store: [u32; 32] = std::array::from_fn(|l| {
        let linear = (l as u32) * SLM_CORE_ATOM_BYTES;
        swizzle_128b_byte_offset(linear / stride_bytes, linear % stride_bytes, stride_bytes)
    });
    let scalar_32lane: [u32; 32] = std::array::from_fn(|l| {
        let lu = l as u32;
        swizzle_128b_byte_offset(lu >> 2, (lu & 3) * 4, stride_bytes)
    });

    for (pat, width) in [
        (&ldmatrix_x4, 16u32),
        (&ldmatrix_trans, 16u32),
        (&cp_async_store, 16u32),
        (&scalar_32lane, 4u32),
    ] {
        let conflicts = count_warp_32bank_conflicts(pat, width);
        if conflicts != 0 {
            return Err(SlmSwizzleError::BankConflictDetected { conflicts });
        }
    }
    Ok(())
}

pub fn plan_swizzled_slm_tiles(
    requests: &[SlmSwizzleTileRequest],
    profile: &AnvilCapabilityProfile,
) -> Result<SlmSwizzleLayoutPlan, SlmSwizzleError> {
    let effective_cap = profile.slm_bytes.min(PORTABLE_MAX_SLM_BYTES);
    let mut specs = Vec::with_capacity(requests.len());
    let mut unaliased_bytes = 0u32;

    for (idx, req) in requests.iter().enumerate() {
        if req.rows == 0 || req.row_bytes == 0 || req.barrier_epoch_start > req.barrier_epoch_end {
            return Err(SlmSwizzleError::InvalidTileDimensions {
                name: req.name.clone(),
                rows: req.rows,
                row_bytes: req.row_bytes,
            });
        }
        let stride_bytes = align_up_128b(req.row_bytes).max(SLM_SWIZZLE_128B_BYTES);
        verify_zero_32bank_conflicts_128b(stride_bytes)?;
        let size_bytes = align_up_128b(req.rows.saturating_mul(stride_bytes));
        unaliased_bytes = align_up_128b(unaliased_bytes).saturating_add(size_bytes);
        specs.push((idx, stride_bytes, size_bytes));
    }

    specs.sort_by(|a, b| {
        b.2.cmp(&a.2)
            .then_with(|| requests[a.0].barrier_epoch_start.cmp(&requests[b.0].barrier_epoch_start))
            .then_with(|| a.0.cmp(&b.0))
    });

    let mut placed: Vec<(usize, u32, u32, u32)> = Vec::with_capacity(specs.len());
    let mut aliased_bytes = 0u32;
    for (orig_idx, stride_bytes, size_bytes) in specs {
        let req = &requests[orig_idx];
        let mut forbidden: Vec<(u32, u32)> = placed
            .iter()
            .filter(|&&(o_idx, _, _, _)| {
                let o = &requests[o_idx];
                !(req.barrier_epoch_end < o.barrier_epoch_start || o.barrier_epoch_end < req.barrier_epoch_start)
            })
            .map(|&(_, s, e, _)| (s, e))
            .collect();
        forbidden.sort_unstable();
        let mut cand = 0u32;
        for (s, e) in forbidden {
            cand = align_up_128b(cand);
            if cand.saturating_add(size_bytes) <= s {
                break;
            }
            if cand < e {
                cand = e;
            }
        }
        cand = align_up_128b(cand);
        let end = cand.saturating_add(size_bytes);
        aliased_bytes = aliased_bytes.max(end);
        placed.push((orig_idx, cand, end, stride_bytes));
    }

    if aliased_bytes > effective_cap {
        return Err(SlmSwizzleError::SlmBudgetExceeded { aliased_bytes, cap_bytes: effective_cap });
    }

    placed.sort_by_key(|p| p.0);
    let allocations = placed
        .into_iter()
        .map(|(orig_idx, base_offset_bytes, end, stride_bytes)| {
            let req = &requests[orig_idx];
            SlmSwizzledTileAllocation {
                name: req.name.clone(),
                base_offset_bytes,
                rows: req.rows,
                stride_bytes,
                size_bytes: end - base_offset_bytes,
                backend: req.backend,
                wgmma_descriptor_bits: encode_wgmma_smem_desc_128b(base_offset_bytes, stride_bytes),
            }
        })
        .collect();

    Ok(SlmSwizzleLayoutPlan {
        effective_slm_cap_bytes: effective_cap,
        unaliased_bytes,
        aliased_bytes,
        allocations,
    })
}

pub fn verify_aliasing_plan_against_profile(
    aliasing: &SlmAliasingPlan,
    profile: &AnvilCapabilityProfile,
) -> Result<u32, SlmSwizzleError> {
    let cap = profile.slm_bytes.min(PORTABLE_MAX_SLM_BYTES);
    if aliasing.aliased_bytes > cap {
        return Err(SlmSwizzleError::SlmBudgetExceeded {
            aliased_bytes: aliasing.aliased_bytes,
            cap_bytes: cap,
        });
    }
    Ok(aliasing.aliased_bytes)
}

pub fn emit_wgsl_swizzled_tile_copy(rows: u32, stride_bytes: u32) -> Result<String, SlmSwizzleError> {
    verify_zero_32bank_conflicts_128b(stride_bytes)?;
    let words = (rows.saturating_mul(stride_bytes)) / 4;
    let wgsl = format!(
        "@group(0) @binding(0) var<storage, read> src_tile: array<u32>;\n\
         @group(0) @binding(1) var<storage, read_write> dst_tile: array<u32>;\n\
         var<workgroup> slm_tile: array<u32, {words}>;\n\
         fn forge_swizzle_128b_word(row: u32, col_bytes: u32, stride_bytes: u32) -> u32 {{\n\
           let swz: u32 = col_bytes ^ ((row & 7u) << 4u);\n\
           return (row * stride_bytes + swz) >> 2u;\n\
         }}\n\
         @compute @workgroup_size(64, 1, 1)\n\
         fn cs_swizzled_slm_stage(@builtin(local_invocation_index) lid: u32) {{\n\
           let stride_words: u32 = {stride_bytes}u >> 2u;\n\
           var idx: u32 = lid;\n\
           while (idx < {words}u) {{\n\
             let r: u32 = idx / stride_words;\n\
             let cb: u32 = (idx % stride_words) << 2u;\n\
             slm_tile[forge_swizzle_128b_word(r, cb, {stride_bytes}u)] = src_tile[idx];\n\
             idx = idx + 64u;\n\
           }}\n\
           workgroupBarrier();\n\
           var out_i: u32 = lid;\n\
           while (out_i < {words}u) {{\n\
             let r2: u32 = out_i / stride_words;\n\
             let cb2: u32 = (out_i % stride_words) << 2u;\n\
             dst_tile[out_i] = slm_tile[forge_swizzle_128b_word(r2, cb2, {stride_bytes}u)];\n\
             out_i = out_i + 64u;\n\
           }}\n\
         }}\n"
    );
    #[cfg(feature = "prism-validate")]
    {
        let module = prism::front::wgsl::parse_str(&wgsl)
            .map_err(|e| SlmSwizzleError::WgslValidation(e.emit_to_string(&wgsl)))?;
        prism::valid::Validator::new(prism::valid::ValidationFlags::all(), prism::valid::Capabilities::empty())
            .validate(&module)
            .map_err(|e| SlmSwizzleError::WgslValidation(e.to_string()))?;
        let plan = crate::arena_passes::plan_slm_aliasing(&module, PORTABLE_MAX_SLM_BYTES)
            .map_err(|e| SlmSwizzleError::WgslValidation(e.to_string()))?;
        verify_aliasing_plan_against_profile(&plan, &AnvilCapabilityProfile::rdna_class())?;
    }
    Ok(wgsl)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn proves_zero_32bank_conflicts_across_all_32_warp_lanes_and_enforces_48kb_slm_cap() {
        for stride in [128u32, 256, 384, 512] {
            let unswizzled: [u32; 32] = std::array::from_fn(|l| {
                let row = (l as u32) & 15;
                let col_bytes = ((l as u32) >> 4) * 16;
                row * stride + col_bytes
            });
            assert!(count_warp_32bank_conflicts(&unswizzled, 16) > 0);
            verify_zero_32bank_conflicts_128b(stride).unwrap();
        }

        let rdna = AnvilCapabilityProfile::rdna_class();
        let tiles = vec![
            SlmSwizzleTileRequest {
                name: "a_stage0".into(), rows: 64, row_bytes: 128,
                barrier_epoch_start: 0, barrier_epoch_end: 1, backend: CoreMatrixBackend::HopperWgmma,
            },
            SlmSwizzleTileRequest {
                name: "b_stage0".into(), rows: 64, row_bytes: 128,
                barrier_epoch_start: 0, barrier_epoch_end: 1, backend: CoreMatrixBackend::HopperWgmma,
            },
            SlmSwizzleTileRequest {
                name: "epilogue_tile".into(), rows: 64, row_bytes: 256,
                barrier_epoch_start: 2, barrier_epoch_end: 3, backend: CoreMatrixBackend::BlackwellTcgen05,
            },
        ];
        let layout = plan_swizzled_slm_tiles(&tiles, &rdna).unwrap();
        assert_eq!(layout.unaliased_bytes, 32_768);
        assert_eq!(layout.aliased_bytes, 16_384);
        assert!(layout.aliased_bytes <= rdna.slm_bytes && layout.aliased_bytes <= PORTABLE_MAX_SLM_BYTES);
        assert_eq!(layout.allocations[0].wgmma_descriptor_bits >> 62, 1);

        let wgsl = emit_wgsl_swizzled_tile_copy(32, 128).unwrap();
        assert!(wgsl.contains("forge_swizzle_128b_word"));

        let over = vec![SlmSwizzleTileRequest {
            name: "too_large".into(), rows: 256, row_bytes: 256,
            barrier_epoch_start: 0, barrier_epoch_end: 1, backend: CoreMatrixBackend::VulkanCoopMat,
        }];
        assert!(matches!(plan_swizzled_slm_tiles(&over, &rdna), Err(SlmSwizzleError::SlmBudgetExceeded { .. })));
    }
}
