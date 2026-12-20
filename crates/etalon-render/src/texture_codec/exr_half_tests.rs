//! Unit tests for pure-Rust OpenEXR 2.0 HALF (RGBA16F) encoder/decoder and edge cases.

use super::*;

#[test]
fn exr_half_scanline_and_tiled_roundtrip_bit_exact() {
    let hdr_vals = [0.0f32, 0.25, 0.5, 1.0, 2.5, 12.75, 65504.0, 0.000_976_562_5];
    let mut bits = Vec::with_capacity(4 * 4 * 4);
    for i in 0..(4 * 4 * 4) {
        bits.push(f32_to_f16_bits(hdr_vals[i % hdr_vals.len()]));
    }
    let scan = encode_exr_half_rgba_scanline(4, 4, &bits).unwrap();
    let dec_scan = decode_exr_half_rgba(&scan).unwrap();
    assert!(!dec_scan.is_tiled);
    assert_eq!(dec_scan.width, 4);
    assert_eq!(dec_scan.height, 4);
    assert_eq!(dec_scan.rgba16f_bits, bits);

    let tiled = encode_exr_half_rgba_tiled(4, 4, 2, 2, &bits).unwrap();
    let dec_tiled = decode_exr_half_rgba(&tiled).unwrap();
    assert!(dec_tiled.is_tiled);
    assert_eq!(dec_tiled.tile_size, Some((2, 2)));
    assert_eq!(dec_tiled.rgba16f_bits, bits);

    let srgb = exr_half_to_rgba8_srgb(&dec_tiled);
    assert_eq!(srgb.len(), 4 * 4 * 4);
}

#[test]
fn f16_special_values_and_subnormal_rounding_match_ieee754() {
    // Signed zero
    assert_eq!(f32_to_f16_bits(-0.0f32), 0x8000);
    assert!(f16_bits_to_f32(0x8000).is_sign_negative() && f16_bits_to_f32(0x8000) == 0.0);

    // +Inf, -Inf, NaN
    assert_eq!(f32_to_f16_bits(f32::INFINITY), 0x7C00);
    assert_eq!(f32_to_f16_bits(f32::NEG_INFINITY), 0xFC00);
    assert!(f16_bits_to_f32(0x7C00).is_infinite() && f16_bits_to_f32(0x7C00).is_sign_positive());
    assert!(f16_bits_to_f32(0xFC00).is_infinite() && f16_bits_to_f32(0xFC00).is_sign_negative());
    let nan_h = f32_to_f16_bits(f32::NAN);
    assert!(f16_bits_to_f32(nan_h).is_nan());

    // Smallest positive subnormal 2^-24 == 0x0001
    let min_sub = 2.0f32.powi(-24);
    assert_eq!(f32_to_f16_bits(min_sub), 0x0001);
    assert_eq!(f16_bits_to_f32(0x0001), min_sub);

    // Exact halfway 2^-25 rounds to even (0x0000)
    assert_eq!(f32_to_f16_bits(2.0f32.powi(-25)), 0x0000);

    // Subnormal-to-normal carry: 0x03FF (6.097555e-5) + 0.5 ULP carries to 0x0400 (2^-14)
    let sub_max = f16_bits_to_f32(0x03FF);
    assert_eq!(f32_to_f16_bits(sub_max), 0x03FF);
    let carry_val = sub_max + 2.0f32.powi(-25);
    assert_eq!(f32_to_f16_bits(carry_val), 0x0400);
    assert_eq!(f16_bits_to_f32(0x0400), 2.0f32.powi(-14));
}

#[test]
fn exr_half_rejects_malformed_flags_overflow_offsets_duplicate_channels_and_chunks() {
    assert_eq!(
        decode_exr_half_rgba(&[0u8; 4]),
        Err(ExrHalfError::TruncatedHeader)
    );
    assert_eq!(
        decode_exr_half_rgba(&[0u8; 16]),
        Err(ExrHalfError::InvalidMagic)
    );

    let bits = vec![f32_to_f16_bits(1.0); 2 * 2 * 4];
    let valid_scan = encode_exr_half_rgba_scanline(2, 2, &bits).unwrap();

    // Reject DEEP (0x800) and MULTIPART (0x1000) flags
    for bad_flag in [0x800u32, 0x1000u32, 0x400u32] {
        let mut mutated = valid_scan.clone();
        mutated[4..8].copy_from_slice(&(2u32 | bad_flag).to_le_bytes());
        assert_eq!(
            decode_exr_half_rgba(&mutated),
            Err(ExrHalfError::UnsupportedVersion)
        );
    }

    // Reject u64::MAX overflowing offset table entry cleanly (no panic!)
    let mut overflow_scan = valid_scan.clone();
    // Locate end of header (double NUL before offset table) and corrupt first offset to u64::MAX
    let hdr_end = overflow_scan
        .windows(2)
        .enumerate()
        .skip(8)
        .find_map(|(i, w)| (w == [0, 0]).then_some(i + 2));
    assert!(hdr_end.is_some());
    let off_table = overflow_scan.len() - (2 * (8 + 2 * 8)) - 2 * 8;
    overflow_scan[off_table..off_table + 8].copy_from_slice(&u64::MAX.to_le_bytes());
    assert_eq!(
        decode_exr_half_rgba(&overflow_scan),
        Err(ExrHalfError::OutOfBoundsChunk)
    );

    // Reject duplicate scanline y_coord
    let mut dup_y = valid_scan.clone();
    let second_chunk_off =
        u64::from_le_bytes(dup_y[off_table + 8..off_table + 16].try_into().unwrap()) as usize;
    dup_y[second_chunk_off..second_chunk_off + 4].copy_from_slice(&0i32.to_le_bytes());
    assert_eq!(
        decode_exr_half_rgba(&dup_y),
        Err(ExrHalfError::InvalidChunkPayload)
    );

    // Reject duplicate "R" channel in chlist
    let mut dup_ch = valid_scan;
    if let Some(pos) = dup_ch.windows(2).position(|w| w == b"A\0") {
        dup_ch[pos] = b'R';
    }
    assert_eq!(
        decode_exr_half_rgba(&dup_ch),
        Err(ExrHalfError::UnsupportedChannelLayout)
    );
}

#[test]
fn exr_half_rejects_tiled_overflow_duplicate_tiles_duplicate_attrs_and_scanline_tiles_attr() {
    let bits = vec![f32_to_f16_bits(0.5); 4 * 4 * 4];
    let valid_tiled = encode_exr_half_rgba_tiled(4, 4, 2, 2, &bits).unwrap();
    // 2x2 tiles -> 4 chunks, each 20B hdr + 2*2*8=32B = 52B -> offset table is 4*8 = 32B before chunks
    let tile_off_table = valid_tiled.len() - 4 * (20 + 32) - 4 * 8;

    // 1. Tiled u64::MAX chunk offset -> fail closed OutOfBoundsChunk (no panic!)
    let mut bad_off = valid_tiled.clone();
    bad_off[tile_off_table..tile_off_table + 8].copy_from_slice(&u64::MAX.to_le_bytes());
    assert_eq!(
        decode_exr_half_rgba(&bad_off),
        Err(ExrHalfError::OutOfBoundsChunk)
    );

    // 2. Tiled duplicate (tx, ty) coordinates -> fail closed InvalidChunkPayload
    let mut dup_tile = valid_tiled.clone();
    let second_tile_off = u64::from_le_bytes(
        dup_tile[tile_off_table + 8..tile_off_table + 16]
            .try_into()
            .unwrap(),
    ) as usize;
    dup_tile[second_tile_off..second_tile_off + 8].copy_from_slice(&[0u8; 8]); // (tx=0, ty=0) duplicate
    assert_eq!(
        decode_exr_half_rgba(&dup_tile),
        Err(ExrHalfError::InvalidChunkPayload)
    );

    // 3. Clearing OPENEXR_FLAG_TILED on a file that has a `tiles` attribute -> InvalidTileDescriptor
    let mut scanline_with_tiles = valid_tiled;
    scanline_with_tiles[4..8].copy_from_slice(&2u32.to_le_bytes());
    assert_eq!(
        decode_exr_half_rgba(&scanline_with_tiles),
        Err(ExrHalfError::InvalidTileDescriptor)
    );

    // 4. Duplicate `compression` attribute in header -> MalformedAttribute
    let valid_scan = encode_exr_half_rgba_scanline(2, 2, &vec![0u16; 2 * 2 * 4]).unwrap();
    let comp_attr = b"compression\0compression\0\x01\x00\x00\x00\x00";
    let mut dup_attr = Vec::with_capacity(valid_scan.len() + comp_attr.len());
    dup_attr.extend_from_slice(&valid_scan[..8]);
    dup_attr.extend_from_slice(comp_attr);
    dup_attr.extend_from_slice(&valid_scan[8..]);
    assert_eq!(
        decode_exr_half_rgba(&dup_attr),
        Err(ExrHalfError::MalformedAttribute)
    );
}
