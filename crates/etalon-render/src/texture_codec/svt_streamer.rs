//! Anvil hardware-tier SVT budget enforcement, GPU mip-feedback decoder, LRU page cache,
//! and mipmapped GPU indirection page-table baker.
//!
//! Copyright (c) 2026 Timothy Charles Holborn — CC BY-NC-ND 4.0.

use super::svt_pyramid::{SvtPyramidSpec, SvtTileAddress};
use std::collections::{BTreeMap, HashMap};

/// Border gutter width (in texels on each side) surrounding every physical atlas tile so GPU
/// bilinear filtering never bleeds across adjacent physical slots (`128 + 2*4 = 136` stride).
pub const SVT_TILE_GUTTER: u32 = 4;

/// Anvil hardware capability tier governing Sparse Virtual Texturing residency budgets.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum AnvilSvtTier {
    H0,
    H1,
    H2,
    H3,
    H4,
    H5,
    H6,
}

impl AnvilSvtTier {
    pub const fn label(self) -> &'static str {
        match self {
            Self::H0 => "H0",
            Self::H1 => "H1",
            Self::H2 => "H2",
            Self::H3 => "H3",
            Self::H4 => "H4",
            Self::H5 => "H5",
            Self::H6 => "H6",
        }
    }

    pub const fn budget(self) -> AnvilSvtTierBudget {
        match self {
            Self::H0 => AnvilSvtTierBudget {
                tier: self,
                max_virtual_dim: 512,
                pool_mib: 16,
                atlas_cols: 4,
                atlas_rows: 4,
            },
            Self::H1 => AnvilSvtTierBudget {
                tier: self,
                max_virtual_dim: 1024,
                pool_mib: 32,
                atlas_cols: 6,
                atlas_rows: 6,
            },
            Self::H2 => AnvilSvtTierBudget {
                tier: self,
                max_virtual_dim: 2048,
                pool_mib: 64,
                atlas_cols: 8,
                atlas_rows: 8,
            },
            Self::H3 => AnvilSvtTierBudget {
                tier: self,
                max_virtual_dim: 4096,
                pool_mib: 128,
                atlas_cols: 12,
                atlas_rows: 12,
            },
            Self::H4 => AnvilSvtTierBudget {
                tier: self,
                max_virtual_dim: 8192,
                pool_mib: 256,
                atlas_cols: 16,
                atlas_rows: 16,
            },
            Self::H5 | Self::H6 => AnvilSvtTierBudget {
                tier: self,
                max_virtual_dim: 16_384,
                pool_mib: 512,
                atlas_cols: 20,
                atlas_rows: 20,
            },
        }
    }
}

/// Physical page-pool and max-virtual-resolution budget for an Anvil hardware tier.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AnvilSvtTierBudget {
    pub tier: AnvilSvtTier,
    pub max_virtual_dim: u32,
    pub pool_mib: u32,
    pub atlas_cols: u16,
    pub atlas_rows: u16,
}

impl AnvilSvtTierBudget {
    /// Minimum allowed mip level so streamed texel resolution never exceeds `max_virtual_dim`.
    pub fn min_allowed_mip(&self, spec: &SvtPyramidSpec) -> u8 {
        let mut mip = 0u8;
        while mip + 1 < spec.mip_count {
            let (w, h) = spec.mip_dimensions(mip);
            if w <= self.max_virtual_dim && h <= self.max_virtual_dim {
                break;
            }
            mip += 1;
        }
        mip
    }

    /// Physical atlas `(cols, rows)` slot grid scaled by tier (always `<= 255x255` for `Rgba8Unorm`).
    pub const fn atlas_grid(&self) -> (u16, u16) {
        (self.atlas_cols, self.atlas_rows)
    }

    /// Total physical slot capacity for this tier's atlas grid.
    pub const fn atlas_slot_capacity(&self) -> usize {
        (self.atlas_cols as usize) * (self.atlas_rows as usize)
    }

    /// Maximum physical RGBA8 tiles admissible within `pool_mib` for `tile_size`.
    pub fn max_physical_slots(&self, tile_size: u32, max_atlas_slots: usize) -> usize {
        let stride = u64::from(tile_size.saturating_add(SVT_TILE_GUTTER * 2));
        let tile_bytes = stride * stride * 4;
        if tile_bytes == 0 {
            return 1;
        }
        let budget_bytes = u64::from(self.pool_mib) * 1024 * 1024;
        ((budget_bytes / tile_bytes) as usize).clamp(1, max_atlas_slots.max(1))
    }
}

/// Deduplicated GPU mip-feedback tile request decoded from the `Rgba16Uint` feedback pass.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SvtFeedbackRequest {
    pub virtual_tex_id: u16,
    pub tile_x: u16,
    pub tile_y: u16,
    pub requested_mip: u8,
    pub pixel_hits: u32,
}

/// Decode a GPU `Rgba16Uint` feedback buffer into deduplicated tile requests sorted by priority.
pub fn decode_gpu_feedback_rgba16u(
    bytes: &[u8],
    width: u32,
    height: u32,
    row_stride_bytes: usize,
) -> Vec<SvtFeedbackRequest> {
    let mut counts: BTreeMap<(u16, u8, u16, u16), u32> = BTreeMap::new();
    let row_bytes = (width as usize) * 8;
    if row_stride_bytes < row_bytes {
        return Vec::new();
    }
    for y in 0..height as usize {
        let row_off = y * row_stride_bytes;
        if row_off + row_bytes > bytes.len() {
            break;
        }
        for x in 0..width as usize {
            let p = row_off + x * 8;
            let vtex = u16::from_le_bytes([bytes[p], bytes[p + 1]]);
            if vtex == 0 {
                continue;
            }
            let tx = u16::from_le_bytes([bytes[p + 2], bytes[p + 3]]);
            let ty = u16::from_le_bytes([bytes[p + 4], bytes[p + 5]]);
            let mip = u16::from_le_bytes([bytes[p + 6], bytes[p + 7]]).min(255) as u8;
            *counts.entry((vtex, mip, tx, ty)).or_insert(0) += 1;
        }
    }
    let mut out: Vec<SvtFeedbackRequest> = counts
        .into_iter()
        .map(|((vtex, mip, tx, ty), hits)| SvtFeedbackRequest {
            virtual_tex_id: vtex,
            tile_x: tx,
            tile_y: ty,
            requested_mip: mip,
            pixel_hits: hits,
        })
        .collect();
    // Coarser mips first, then higher screen coverage so critical coarse tiles win admission.
    out.sort_by(|a, b| {
        b.requested_mip
            .cmp(&a.requested_mip)
            .then_with(|| b.pixel_hits.cmp(&a.pixel_hits))
            .then_with(|| a.virtual_tex_id.cmp(&b.virtual_tex_id))
            .then_with(|| a.tile_y.cmp(&b.tile_y))
            .then_with(|| a.tile_x.cmp(&b.tile_x))
    });
    out
}

/// Physical tile slot assignment inside the bounded GPU page atlas.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SvtPageSlot {
    pub phys_slot_x: u16,
    pub phys_slot_y: u16,
    pub resident_mip: u8,
}

#[derive(Clone, Copy, Debug)]
struct CacheEntry {
    slot_index: usize,
    last_used_frame: u64,
    pinned_tail: bool,
}

/// Live per-frame Sparse Virtual Texturing residency and streaming telemetry.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct SvtStreamTelemetry {
    pub svt_requested_tiles: u64,
    pub svt_resident_tiles: u64,
    pub svt_total_virtual_tiles: u64,
    pub svt_bytes_streamed: u64,
    pub svt_tier_max_dim: u32,
    pub svt_atlas_capacity_slots: u64,
    pub svt_min_mip: u8,
    pub svt_max_mip: u8,
    pub svt_evictions: u64,
    pub svt_coarse_tail_fallbacks: u64,
}

/// Page table mapping `(virtual_tex_id, udim, mip, tile_x, tile_y)` to physical atlas slots
/// with automatic fallback strictly to the pinned coarse mip tail (never `1x1` neutral).
#[derive(Clone, Debug, Default)]
pub struct SvtPageTable {
    entries: HashMap<SvtTileAddress, SvtPageSlot>,
    coarse_tails: HashMap<u16, (u8, SvtPageSlot)>,
}

impl SvtPageTable {
    pub fn insert(&mut self, addr: SvtTileAddress, slot: SvtPageSlot, is_coarse_tail: bool) {
        self.entries.insert(addr, slot);
        if is_coarse_tail {
            self.coarse_tails
                .insert(addr.virtual_tex_id, (addr.mip, slot));
        }
    }

    pub fn remove(&mut self, addr: &SvtTileAddress) {
        self.entries.remove(addr);
    }

    pub fn remove_virtual_texture(&mut self, virtual_tex_id: u16) {
        self.entries
            .retain(|k, _| k.virtual_tex_id != virtual_tex_id);
        self.coarse_tails.remove(&virtual_tex_id);
    }

    /// Resolve a virtual tile address; walks up coarser mips and falls back strictly to the
    /// pinned resident coarse tail rather than returning a missing/neutral texture.
    pub fn resolve(
        &self,
        addr: SvtTileAddress,
        spec: &SvtPyramidSpec,
    ) -> Option<(SvtPageSlot, bool)> {
        if let Some(&slot) = self.entries.get(&addr) {
            return Some((slot, false));
        }
        let mut cur_mip = addr.mip;
        let mut cx = addr.tile_x;
        let mut cy = addr.tile_y;
        while cur_mip + 1 < spec.mip_count {
            cur_mip += 1;
            let (ptx, pty) = spec.tiles_at_mip(cur_mip);
            cx = (cx / 2).min(ptx.saturating_sub(1) as u16);
            cy = (cy / 2).min(pty.saturating_sub(1) as u16);
            let parent = SvtTileAddress {
                virtual_tex_id: addr.virtual_tex_id,
                udim_tile: addr.udim_tile,
                mip: cur_mip,
                tile_x: cx,
                tile_y: cy,
            };
            if let Some(&slot) = self.entries.get(&parent) {
                return Some((slot, true));
            }
        }
        self.coarse_tails
            .get(&addr.virtual_tex_id)
            .map(|&(_, slot)| (slot, true))
    }

    /// Bake a mipmapped `Rgba8Unorm` GPU indirection table for `virtual_tex_id`.
    /// Base dimensions are padded via `spec.indirection_base_dimensions()` so every GPU mip
    /// level `m` has `(lw, lh) >= spec.tiles_at_mip(m)` even on NPOT virtual textures.
    pub fn bake_gpu_indirection(
        &self,
        virtual_tex_id: u16,
        spec: &SvtPyramidSpec,
    ) -> Vec<(u32, u32, Vec<u8>)> {
        let (ind_w, ind_h, levels) = spec.indirection_base_dimensions();
        let mut out = Vec::with_capacity(usize::from(levels));
        for mip in 0..levels {
            let lw = (ind_w >> u32::from(mip)).max(1);
            let lh = (ind_h >> u32::from(mip)).max(1);
            let (tiles_x, tiles_y) = spec.tiles_at_mip(mip);
            let mut data = vec![0u8; (lw as usize) * (lh as usize) * 4];
            for ty in 0..lh {
                let rty = ty.min(tiles_y.saturating_sub(1)) as u16;
                for tx in 0..lw {
                    let rtx = tx.min(tiles_x.saturating_sub(1)) as u16;
                    let addr = SvtTileAddress {
                        virtual_tex_id,
                        udim_tile: 0,
                        mip,
                        tile_x: rtx,
                        tile_y: rty,
                    };
                    let idx = ((ty as usize) * (lw as usize) + (tx as usize)) * 4;
                    if let Some((slot, _)) = self.resolve(addr, spec) {
                        data[idx] = slot.phys_slot_x.min(255) as u8;
                        data[idx + 1] = slot.phys_slot_y.min(255) as u8;
                        data[idx + 2] = slot.resident_mip;
                        data[idx + 3] = 255;
                    }
                }
            }
            out.push((lw, lh, data));
        }
        out
    }

    pub fn resident_count(&self) -> usize {
        self.entries.len()
    }
}

/// Bounded LRU physical page pool backed by a `pool_cols x pool_rows` GPU tile atlas.
#[derive(Clone, Debug)]
pub struct SvtPhysicalPageCache {
    pool_cols: u16,
    capacity: usize,
    frame_clock: u64,
    entries: HashMap<SvtTileAddress, CacheEntry>,
    slot_owners: Vec<Option<SvtTileAddress>>,
    pub page_table: SvtPageTable,
    pub total_evictions: u64,
}

impl SvtPhysicalPageCache {
    pub fn new(pool_cols: u16, pool_rows: u16) -> Self {
        let cols = pool_cols.max(1);
        let rows = pool_rows.max(1);
        let capacity = usize::from(cols) * usize::from(rows);
        Self {
            pool_cols: cols,
            capacity,
            frame_clock: 0,
            entries: HashMap::new(),
            slot_owners: vec![None; capacity],
            page_table: SvtPageTable::default(),
            total_evictions: 0,
        }
    }

    pub fn begin_frame(&mut self) {
        self.frame_clock = self.frame_clock.saturating_add(1);
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn resident_count(&self) -> usize {
        self.entries.len()
    }

    pub fn slot_coords(&self, slot_index: usize) -> (u16, u16) {
        let cols = usize::from(self.pool_cols);
        ((slot_index % cols) as u16, (slot_index / cols) as u16)
    }

    /// Touch or admit a virtual tile into the physical cache. Returns `(slot, newly_admitted)`.
    /// When full, evicts the least-recently-used non-pinned tile.
    pub fn touch_or_admit(
        &mut self,
        addr: SvtTileAddress,
        pinned_tail: bool,
    ) -> Option<(SvtPageSlot, bool)> {
        if let Some(entry) = self.entries.get_mut(&addr) {
            entry.last_used_frame = self.frame_clock;
            if pinned_tail {
                entry.pinned_tail = true;
            }
            let slot_index = entry.slot_index;
            let (sx, sy) = self.slot_coords(slot_index);
            return Some((
                SvtPageSlot {
                    phys_slot_x: sx,
                    phys_slot_y: sy,
                    resident_mip: addr.mip,
                },
                false,
            ));
        }

        let target_slot = if let Some(free) = self.slot_owners.iter().position(Option::is_none) {
            free
        } else {
            let victim = self
                .entries
                .iter()
                .filter(|(_, e)| !e.pinned_tail)
                .min_by_key(|(k, e)| (e.last_used_frame, *k))
                .map(|(k, e)| (*k, e.slot_index))?;
            self.entries.remove(&victim.0);
            self.page_table.remove(&victim.0);
            self.slot_owners[victim.1] = None;
            self.total_evictions = self.total_evictions.saturating_add(1);
            victim.1
        };

        let (sx, sy) = self.slot_coords(target_slot);
        let slot = SvtPageSlot {
            phys_slot_x: sx,
            phys_slot_y: sy,
            resident_mip: addr.mip,
        };
        self.slot_owners[target_slot] = Some(addr);
        self.entries.insert(
            addr,
            CacheEntry {
                slot_index: target_slot,
                last_used_frame: self.frame_clock,
                pinned_tail,
            },
        );
        self.page_table.insert(addr, slot, pinned_tail);
        Some((slot, true))
    }

    /// Evict all resident tiles (including pinned coarse tails) belonging to `virtual_tex_id`.
    pub fn evict_virtual_texture(&mut self, virtual_tex_id: u16) {
        self.entries.retain(|addr, entry| {
            if addr.virtual_tex_id == virtual_tex_id {
                if let Some(slot) = self.slot_owners.get_mut(entry.slot_index) {
                    *slot = None;
                }
                false
            } else {
                true
            }
        });
        self.page_table.remove_virtual_texture(virtual_tex_id);
    }
}

#[cfg(test)]
#[path = "svt_streamer_tests.rs"]
mod tests;
