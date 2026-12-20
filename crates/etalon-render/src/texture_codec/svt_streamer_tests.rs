//! Unit tests for Anvil tier SVT atlas budgets, LRU cache, feedback decoder, and GPU indirection baker.

use super::*;
use crate::texture_codec::Ktx2ColorSpace;

#[test]
fn anvil_tier_budgets_scale_virtual_mip_and_physical_atlas_grid() {
    let spec_4k = SvtPyramidSpec::new(4096, 4096, 128, 1, 1, Ktx2ColorSpace::Srgb).unwrap();
    assert_eq!(AnvilSvtTier::H0.budget().min_allowed_mip(&spec_4k), 3); // 512
    assert_eq!(AnvilSvtTier::H1.budget().min_allowed_mip(&spec_4k), 2); // 1024
    assert_eq!(AnvilSvtTier::H2.budget().min_allowed_mip(&spec_4k), 1); // 2048
    assert_eq!(AnvilSvtTier::H3.budget().min_allowed_mip(&spec_4k), 0); // 4096
    assert_eq!(AnvilSvtTier::H5.budget().min_allowed_mip(&spec_4k), 0);

    // Physical atlas slot capacity strictly increases across tiers.
    assert!(
        AnvilSvtTier::H0.budget().atlas_slot_capacity()
            < AnvilSvtTier::H3.budget().atlas_slot_capacity()
    );
    assert!(
        AnvilSvtTier::H3.budget().atlas_slot_capacity()
            < AnvilSvtTier::H5.budget().atlas_slot_capacity()
    );

    let spec_16k = SvtPyramidSpec::new(16_384, 16_384, 128, 1, 1, Ktx2ColorSpace::Srgb).unwrap();
    assert_eq!(AnvilSvtTier::H3.budget().min_allowed_mip(&spec_16k), 2); // 4096
    assert_eq!(AnvilSvtTier::H4.budget().min_allowed_mip(&spec_16k), 1); // 8192
    assert_eq!(AnvilSvtTier::H5.budget().min_allowed_mip(&spec_16k), 0); // 16384
}

#[test]
fn lru_cache_pins_coarse_tail_and_bakes_gpu_indirection_levels() {
    let spec = SvtPyramidSpec::new(512, 512, 128, 1, 1, Ktx2ColorSpace::Srgb).unwrap();
    let tail_mip = spec.coarse_tail_mip();
    let mut cache = SvtPhysicalPageCache::new(2, 1); // 2 slots total
    cache.begin_frame();
    let tail_addr = SvtTileAddress {
        virtual_tex_id: 1,
        udim_tile: 0,
        mip: tail_mip,
        tile_x: 0,
        tile_y: 0,
    };
    let (tail_slot, admitted) = cache.touch_or_admit(tail_addr, true).unwrap();
    assert!(admitted);

    let fine_a = SvtTileAddress {
        virtual_tex_id: 1,
        udim_tile: 0,
        mip: 0,
        tile_x: 0,
        tile_y: 0,
    };
    assert!(cache.touch_or_admit(fine_a, false).unwrap().1);

    cache.begin_frame();
    let fine_b = SvtTileAddress {
        virtual_tex_id: 1,
        udim_tile: 0,
        mip: 0,
        tile_x: 1,
        tile_y: 0,
    };
    let (fine_b_slot, admitted_b) = cache.touch_or_admit(fine_b, false).unwrap();
    assert!(admitted_b);
    assert_eq!(cache.total_evictions, 1);

    // Bake mipmapped GPU indirection table: mip 0 (4x4), mip 1 (2x2), mip 2 (1x1)
    let levels = cache.page_table.bake_gpu_indirection(1, &spec);
    assert_eq!(levels.len(), 3);
    assert_eq!((levels[0].0, levels[0].1), (4, 4));
    assert_eq!((levels[1].0, levels[1].1), (2, 2));
    assert_eq!((levels[2].0, levels[2].1), (1, 1));
    // Evicted (0, 0) at mip 0 resolves directly to pinned coarse tail slot (never 0/neutral)
    assert_eq!(
        &levels[0].2[0..4],
        &[
            tail_slot.phys_slot_x as u8,
            tail_slot.phys_slot_y as u8,
            tail_slot.resident_mip,
            255
        ]
    );
    // Resident (1, 0) at mip 0 resolves directly to fine_b_slot at mip 0
    assert_eq!(
        &levels[0].2[4..8],
        &[
            fine_b_slot.phys_slot_x as u8,
            fine_b_slot.phys_slot_y as u8,
            0,
            255
        ]
    );
}

#[test]
fn gpu_feedback_decoder_deduplicates_and_skips_background() {
    let mut buf = vec![0u8; 4 * 8];
    for px in [1usize, 2] {
        let o = px * 8;
        buf[o..o + 2].copy_from_slice(&1u16.to_le_bytes());
        buf[o + 2..o + 4].copy_from_slice(&3u16.to_le_bytes());
        buf[o + 4..o + 6].copy_from_slice(&2u16.to_le_bytes());
        buf[o + 6..o + 8].copy_from_slice(&1u16.to_le_bytes());
    }
    let o = 3 * 8;
    buf[o..o + 2].copy_from_slice(&1u16.to_le_bytes());
    buf[o + 6..o + 8].copy_from_slice(&4u16.to_le_bytes());
    let reqs = decode_gpu_feedback_rgba16u(&buf, 4, 1, 32);
    assert_eq!(reqs.len(), 2);
    assert_eq!(reqs[0].requested_mip, 4);
    assert_eq!(reqs[1].requested_mip, 1);
    assert_eq!(reqs[1].pixel_hits, 2);
}

#[test]
fn npot_384x128_indirection_preserves_exact_mip0_and_mip1_tiles() {
    // 384x128 with tile_size=128 -> mip 0: 3x1 tiles, mip 1: ceil(192/128)=2x1 tiles, mip 2: 1x1!
    let spec = SvtPyramidSpec::new(384, 128, 128, 1, 1, Ktx2ColorSpace::Srgb).unwrap();
    assert_eq!(spec.tiles_at_mip(0), (3, 1));
    assert_eq!(spec.tiles_at_mip(1), (2, 1));
    assert_eq!(spec.tiles_at_mip(2), (1, 1));
    assert_eq!(spec.indirection_base_dimensions(), (4, 1, 3));

    let mut cache = SvtPhysicalPageCache::new(4, 2);
    cache.begin_frame();
    let tail = SvtTileAddress {
        virtual_tex_id: 1,
        udim_tile: 0,
        mip: spec.coarse_tail_mip(),
        tile_x: 0,
        tile_y: 0,
    };
    let (tail_slot, _) = cache.touch_or_admit(tail, true).unwrap();
    let m1_t1 = SvtTileAddress {
        virtual_tex_id: 1,
        udim_tile: 0,
        mip: 1,
        tile_x: 1,
        tile_y: 0,
    };
    let (m1_t1_slot, _) = cache.touch_or_admit(m1_t1, false).unwrap();
    let m0_t2 = SvtTileAddress {
        virtual_tex_id: 1,
        udim_tile: 0,
        mip: 0,
        tile_x: 2,
        tile_y: 0,
    };
    let (m0_t2_slot, _) = cache.touch_or_admit(m0_t2, false).unwrap();

    let levels = cache.page_table.bake_gpu_indirection(1, &spec);
    assert_eq!(levels.len(), 3);
    // POT-padded GPU mip dimensions: 4x1 -> 2x1 -> 1x1 (exact fit for 3x1, 2x1, 1x1!)
    assert_eq!((levels[0].0, levels[0].1), (4, 1));
    assert_eq!((levels[1].0, levels[1].1), (2, 1));
    assert_eq!((levels[2].0, levels[2].1), (1, 1));

    // mip 0 tx=2 resolves to m0_t2_slot; mip 0 tx=0 falls back to pinned tail
    assert_eq!(
        &levels[0].2[0..4],
        &[
            tail_slot.phys_slot_x as u8,
            tail_slot.phys_slot_y as u8,
            tail_slot.resident_mip,
            255
        ]
    );
    assert_eq!(
        &levels[0].2[8..12],
        &[
            m0_t2_slot.phys_slot_x as u8,
            m0_t2_slot.phys_slot_y as u8,
            0,
            255
        ]
    );
    // mip 1 tx=1 (second tile of 192x64!) MUST resolve distinctly to m1_t1_slot, NOT clamped to tx=0!
    assert_eq!(
        &levels[1].2[0..4],
        &[
            tail_slot.phys_slot_x as u8,
            tail_slot.phys_slot_y as u8,
            tail_slot.resident_mip,
            255
        ]
    );
    assert_eq!(
        &levels[1].2[4..8],
        &[
            m1_t1_slot.phys_slot_x as u8,
            m1_t1_slot.phys_slot_y as u8,
            1,
            255
        ]
    );
}
