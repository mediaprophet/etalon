//! Unit tests for tiled SVT KTX2 pyramids, gutter slicing, UDIM addressing, and fail-closed validation.
//!
//! Copyright (c) 2026 Timothy Charles Holborn — CC BY-NC-ND 4.0.

use super::*;

#[test]
fn svt_ktx2_pyramid_roundtrips_metadata_and_slices_with_neighbor_gutter() {
    let spec = SvtPyramidSpec::new(256, 256, 64, 2, 1, Ktx2ColorSpace::Srgb).unwrap();
    let mut base = vec![0u8; 256 * 256 * 4];
    for y in 0..256u32 {
        for x in 0..256u32 {
            let i = ((y * 256 + x) * 4) as usize;
            base[i] = (x & 0xFF) as u8;
            base[i + 1] = (y & 0xFF) as u8;
            base[i + 2] = ((x ^ y) & 0xFF) as u8;
            base[i + 3] = 255;
        }
    }
    let ktx2 = build_svt_ktx2_from_rgba8(&spec, &base).unwrap();
    let parsed = parse_svt_ktx2_spec(&ktx2).unwrap();
    assert_eq!(parsed, spec);
    assert_eq!(parsed.coarse_tail_mip(), 2);

    // Global zero-gutter slice at global tile (2, 1) -> texel (128, 64)
    let mut tile = vec![0u8; 64 * 64 * 4];
    let (vw, vh) = slice_svt_ktx2_tile_rgba8(&ktx2, 0, 2, 1, &mut tile).unwrap();
    assert_eq!((vw, vh), (64, 64));
    assert_eq!(&tile[0..4], &[128, 64, 128 ^ 64, 255]);

    // UDIM-local OOB tile_x=2 inside 128px-wide UDIM cell (only local tiles 0..=1 exist) MUST fail closed!
    let mut gutter_tile = vec![0u8; 72 * 72 * 4];
    assert_eq!(
        slice_svt_ktx2_tile_with_gutter_rgba8(&ktx2, 0, 0, 2, 1, 4, &mut gutter_tile),
        Err(SvtPyramidError::TileOutOfRange)
    );

    // UDIM 1001 right-border tile (udim=0, local=(1, 1), x=64..127):
    // left gutter reads x=60..63, right gutter clamps strictly to x=127 (zero bleed from UDIM 1002 x=128!)
    let (gvw, gvh) =
        slice_svt_ktx2_tile_with_gutter_rgba8(&ktx2, 0, 0, 1, 1, 4, &mut gutter_tile).unwrap();
    assert_eq!((gvw, gvh), (64, 64));
    assert_eq!(&gutter_tile[0..4], &[60, 60, 60 ^ 60, 255]);
    let orig = (4 * 72 + 4) * 4;
    assert_eq!(&gutter_tile[orig..orig + 4], &[64, 64, 64 ^ 64, 255]);
    let right_gutter = (4 * 72 + 71) * 4;
    assert_eq!(
        &gutter_tile[right_gutter..right_gutter + 4],
        &[127, 64, 127 ^ 64, 255]
    );

    // UDIM 1002 left-border tile (udim=1, local=(0, 1), x=128..191):
    // left gutter clamps strictly to x=128 (zero bleed from UDIM 1001 x=127!), right gutter reads x=192..195.
    let mut udim_tile = vec![0u8; 72 * 72 * 4];
    slice_svt_ktx2_tile_with_gutter_rgba8(&ktx2, 1, 0, 0, 1, 4, &mut udim_tile).unwrap();
    let left_gutter = (4 * 72) * 4;
    assert_eq!(
        &udim_tile[left_gutter..left_gutter + 4],
        &[128, 64, 128 ^ 64, 255]
    );
    let right_gutter_1002 = (4 * 72 + 68) * 4;
    assert_eq!(
        &udim_tile[right_gutter_1002..right_gutter_1002 + 4],
        &[192, 64, 192 ^ 64, 255]
    );

    // Reject supercompression_scheme != 0 cleanly
    let mut bad_sc = ktx2.clone();
    bad_sc[44..48].copy_from_slice(&2u32.to_le_bytes()); // Zstd
    assert!(parse_svt_ktx2_spec(&bad_sc).is_err());

    // Reject face_count != 1 cleanly
    let mut bad_faces = ktx2;
    bad_faces[36..40].copy_from_slice(&6u32.to_le_bytes());
    assert!(parse_svt_ktx2_spec(&bad_faces).is_err());
}

#[test]
fn npot_partial_edge_tile_preserves_left_and_top_neighbor_gutters() {
    // 384x128 with tile_size=128 -> mip 1 is 192x64 -> tile (1, 0) starts at x=128 with valid_w=64!
    let spec = SvtPyramidSpec::new(384, 128, 128, 1, 1, Ktx2ColorSpace::Linear).unwrap();
    let mut mips = Vec::new();
    for mip in 0..spec.mip_count {
        let (mw, mh) = spec.mip_dimensions(mip);
        let mut buf = vec![0u8; (mw as usize) * (mh as usize) * 4];
        for y in 0..mh {
            for x in 0..mw {
                let i = ((y * mw + x) * 4) as usize;
                buf[i] = (x & 0xFF) as u8;
                buf[i + 1] = (y & 0xFF) as u8;
                buf[i + 2] = mip;
                buf[i + 3] = 255;
            }
        }
        mips.push(buf);
    }
    let refs: Vec<&[u8]> = mips.iter().map(Vec::as_slice).collect();
    let ktx2 = build_svt_ktx2_from_mips(&spec, &refs).unwrap();

    let stride = 128 + 8;
    let mut out = vec![0u8; stride * stride * 4];
    let (vw, vh) = slice_svt_ktx2_tile_with_gutter_rgba8(&ktx2, 0, 1, 1, 0, 4, &mut out).unwrap();
    assert_eq!((vw, vh), (64, 64));
    // Left gutter (col=0..3, row=4) MUST read true left neighbor x=124..127 (NOT clamped to 128!)
    let left_g = (4 * stride) * 4;
    assert_eq!(&out[left_g..left_g + 4], &[124, 0, 1, 255]);
    // Interior origin (col=4, row=4) is x=128
    let origin = (4 * stride + 4) * 4;
    assert_eq!(&out[origin..origin + 4], &[128, 0, 1, 255]);
    // Right edge & padding (col=68, row=4 -> x=192) clamps to max_x=191
    let right_g = (4 * stride + 68) * 4;
    assert_eq!(&out[right_g..right_g + 4], &[191, 0, 1, 255]);
}

#[test]
fn uastc_transcode_planner_respects_hardware_capabilities() {
    assert_eq!(
        plan_uastc_transcode_target(true, false, true),
        SvtTargetFormat::Bc7Srgb
    );
    assert_eq!(
        plan_uastc_transcode_target(false, true, false),
        SvtTargetFormat::Astc4x4Unorm
    );
    assert_eq!(
        plan_uastc_transcode_target(false, false, true),
        SvtTargetFormat::Rgba8Srgb
    );
}

#[test]
fn svt_ktx2_compressed_bc7_and_astc_pyramids_roundtrip_blocks_and_rgba8_tiles() {
    use super::super::transcode::CompressedBlockFormat;

    // 128x128 virtual texture, 64px tiles (32x32 blocks at mip 0, 16x16 blocks per tile).
    let spec = SvtPyramidSpec::new(128, 128, 64, 1, 1, Ktx2ColorSpace::Srgb).unwrap();

    // Valid BC7 mode-6 constant-color block (bit 6 set = 0x40, solid purple-ish RGBA endpoints).
    let mut bc7_block_a = [0u8; 16];
    bc7_block_a[0] = 0x40; // mode 6
    bc7_block_a[1] = 0xAA;
    bc7_block_a[2] = 0x55;
    bc7_block_a[3] = 0xCC;

    // Valid ASTC 4x4 void-extent solid block (0xFC, 0xFD, 0xFF, 0xFF, ... + RGBA16 color).
    let mut astc_block_a = [0u8; 16];
    astc_block_a[0..8].copy_from_slice(&[0xFC, 0xFD, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF]);
    astc_block_a[8..10].copy_from_slice(&0x8000u16.to_le_bytes()); // R ~ 128
    astc_block_a[10..12].copy_from_slice(&0x4000u16.to_le_bytes()); // G ~ 64
    astc_block_a[12..14].copy_from_slice(&0xC000u16.to_le_bytes()); // B ~ 192
    astc_block_a[14..16].copy_from_slice(&0xFFFFu16.to_le_bytes()); // A = 255

    for (fmt, seed_block) in [
        (CompressedBlockFormat::Bc7Rgba, bc7_block_a),
        (CompressedBlockFormat::Astc4x4, astc_block_a),
    ] {
        let mut owned_mips = Vec::new();
        for mip in 0..spec.mip_count {
            let (mw, mh) = spec.mip_dimensions(mip);
            let bx = mw.div_ceil(4) as usize;
            let by = mh.div_ceil(4) as usize;
            let mut buf = vec![0u8; bx * by * 16];
            for idx in 0..(bx * by) {
                let mut blk = seed_block;
                if matches!(fmt, CompressedBlockFormat::Bc7Rgba) {
                    blk[15] = (idx & 0xFF) as u8;
                }
                buf[idx * 16..(idx + 1) * 16].copy_from_slice(&blk);
            }
            owned_mips.push(buf);
        }
        let refs: Vec<&[u8]> = owned_mips.iter().map(Vec::as_slice).collect();
        let ktx2 = build_svt_ktx2_compressed_from_mips(&spec, fmt, &refs).unwrap();

        assert_eq!(parse_svt_ktx2_spec(&ktx2).unwrap(), spec);
        assert_eq!(inspect_svt_ktx2_block_format(&ktx2).unwrap(), Some(fmt));

        // 1. Raw 4x4 block tile slicing with 4px (1-block) gutter -> (64 + 8)/4 = 18x18 blocks = 5184 bytes.
        let mut out_blocks = vec![0u8; 18 * 18 * 16];
        let (out_fmt, vw, vh, written) =
            slice_svt_ktx2_global_tile_with_gutter_blocks(&ktx2, 0, 1, 1, 4, &mut out_blocks)
                .unwrap();
        assert_eq!(out_fmt, fmt);
        assert_eq!((vw, vh), (64, 64));
        assert_eq!(written, 18 * 18 * 16);

        // Reject unaligned gutter_px % 4 != 0 fail-closed.
        assert_eq!(
            slice_svt_ktx2_global_tile_with_gutter_blocks(&ktx2, 0, 0, 0, 3, &mut out_blocks),
            Err(SvtPyramidError::InvalidTileSize)
        );

        // 2. Decoded RGBA8 tile slicing from compressed BC7/ASTC pyramid.
        let mut out_rgba = vec![0u8; 72 * 72 * 4];
        let (rvw, rvh) =
            slice_svt_ktx2_global_tile_with_gutter_rgba8(&ktx2, 0, 1, 1, 4, &mut out_rgba).unwrap();
        assert_eq!((rvw, rvh), (64, 64));
        if matches!(fmt, CompressedBlockFormat::Astc4x4) {
            // Void-extent block should decode cleanly to near (128, 64, 192, 255).
            let orig = (4 * 72 + 4) * 4;
            assert!((out_rgba[orig] as i32 - 128).abs() <= 2);
            assert!((out_rgba[orig + 1] as i32 - 64).abs() <= 2);
            assert!((out_rgba[orig + 2] as i32 - 192).abs() <= 2);
            assert_eq!(out_rgba[orig + 3], 255);
        }
    }
}
