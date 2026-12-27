//! Unit and qualification tests for compressed texture block decoding and KTX2 transcoding.

use super::super::ktx2::KTX2_IDENTIFIER;
use super::*;

#[test]
fn test_decode_bc1_block_endpoints_and_interpolations() {
    // c0 = pure red (0xF800), c1 = pure green (0x07E0)
    // c0 > c1, so palette has:
    // [0] = red
    // [1] = green
    // [2] = 2/3 red + 1/3 green
    // [3] = 1/3 red + 2/3 green
    let mut block = [0u8; 8];
    block[0..2].copy_from_slice(&0xF800u16.to_le_bytes());
    block[2..4].copy_from_slice(&0x07E0u16.to_le_bytes());
    // Assign pixel 0 -> code 0, pixel 1 -> code 1, pixel 2 -> code 2, pixel 3 -> code 3
    // index bits: 0b11_10_01_00 = 0xE4
    block[4] = 0xE4;

    let mut out_pixels = [[0u8; 4]; 16];
    decode_bc1_block(&block, &mut out_pixels);

    // Pixel 0: red
    assert_eq!(out_pixels[0], [255, 0, 0, 255]);
    // Pixel 1: green
    assert_eq!(out_pixels[1], [0, 255, 0, 255]);
    // Pixel 2: 2/3 red + 1/3 green
    assert!(out_pixels[2][0] > 160 && out_pixels[2][1] > 70);
    // Pixel 3: 1/3 red + 2/3 green
    assert!(out_pixels[3][0] > 70 && out_pixels[3][1] > 160);
}

#[test]
fn test_decode_bc3_block_alpha_and_color() {
    let mut block = [0u8; 16];
    // Alpha: a0 = 200, a1 = 100
    block[0] = 200;
    block[1] = 100;
    // Color: c0 = blue (0x001F), c1 = black (0x0000)
    block[8..10].copy_from_slice(&0x001Fu16.to_le_bytes());
    block[10..12].copy_from_slice(&0x0000u16.to_le_bytes());

    let mut out_pixels = [[0u8; 4]; 16];
    decode_bc3_block(&block, &mut out_pixels);

    // First pixel alpha should be a0 (200)
    assert_eq!(out_pixels[0][3], 200);
    // Color should have blue channel
    assert_eq!(out_pixels[0][2], 255);
}

#[test]
fn test_decode_compressed_image_to_rgba8_grid() {
    let width = 8;
    let height = 8;
    // 8x8 requires 2x2 = 4 BC1 blocks of 8 bytes = 32 bytes
    let mut blocks = vec![0u8; 32];
    for chunk in blocks.chunks_exact_mut(8) {
        chunk[0..2].copy_from_slice(&0xF800u16.to_le_bytes()); // red
        chunk[2..4].copy_from_slice(&0xF800u16.to_le_bytes()); // red
    }

    let mut output = vec![0u8; width * height * 4];
    decode_compressed_image_to_rgba8(
        &blocks,
        width as u32,
        height as u32,
        CompressedBlockFormat::Bc1Rgba,
        &mut output,
    )
    .expect("decode 8x8 bc1 grid");

    // All pixels should be pure opaque red
    for px in output.chunks_exact(4) {
        assert_eq!(px, [255, 0, 0, 255]);
    }
}

#[test]
fn test_transcode_ktx2_into_uncompressed_bc1() {
    let width = 4u32;
    let height = 4u32;
    let mut bytes = vec![0u8; 144];
    bytes[..12].copy_from_slice(&KTX2_IDENTIFIER);
    // vk_format = 131 (VK_FORMAT_BC1_RGB_UNORM_BLOCK)
    bytes[12..16].copy_from_slice(&131u32.to_le_bytes());
    // type_size = 1
    bytes[16..20].copy_from_slice(&1u32.to_le_bytes());
    // pixel_width = 4
    bytes[20..24].copy_from_slice(&width.to_le_bytes());
    // pixel_height = 4
    bytes[24..28].copy_from_slice(&height.to_le_bytes());
    // face_count = 1
    bytes[36..40].copy_from_slice(&1u32.to_le_bytes());
    // level_count = 1
    bytes[40..44].copy_from_slice(&1u32.to_le_bytes());
    // supercompression_scheme = 0 (None)
    bytes[44..48].copy_from_slice(&0u32.to_le_bytes());
    // dfd_byte_offset = 104
    bytes[48..52].copy_from_slice(&104u32.to_le_bytes());
    // dfd_byte_length = 28
    bytes[52..56].copy_from_slice(&28u32.to_le_bytes());

    // Level index 0 (at offset 80): offset = 136, byte_length = 8, uncompressed = 8
    bytes[80..88].copy_from_slice(&136u64.to_le_bytes());
    bytes[88..96].copy_from_slice(&8u64.to_le_bytes());
    bytes[96..104].copy_from_slice(&8u64.to_le_bytes());

    // DFD header at offset 104
    bytes[104..108].copy_from_slice(&28u32.to_le_bytes());
    bytes[112..116].copy_from_slice(&((24u32 << 16) | 2).to_le_bytes());

    // Payload at 136: pure red BC1 block
    bytes[136..138].copy_from_slice(&0xF800u16.to_le_bytes());
    bytes[138..140].copy_from_slice(&0xF800u16.to_le_bytes());

    let mut output = vec![0u8; 4 * 4 * 4];
    let mut scratch = vec![0u8; 64];

    let info = transcode_ktx2_into(
        &bytes,
        TranscodeTargetFormat::Rgba8,
        &mut output,
        &mut scratch,
    )
    .expect("transcode ktx2 bc1");

    assert_eq!(info.width, 4);
    assert_eq!(info.height, 4);
    assert_eq!(info.output_bytes, 64);

    for px in output.chunks_exact(4) {
        assert_eq!(px, [255, 0, 0, 255]);
    }
}

/// Encodes a spec-valid 16-byte UASTC LDR solid-color block (mode 8, Huffman code `0x17`, 5 bits).
fn uastc_solid_block(r: u8, g: u8, b: u8, a: u8) -> [u8; 16] {
    let bits: u128 = 0x17u128
        | (u128::from(r) << 5)
        | (u128::from(g) << 13)
        | (u128::from(b) << 21)
        | (u128::from(a) << 29);
    bits.to_le_bytes()
}

/// Builds a spec-valid 4x4 UASTC LDR KTX2 file (transfer: `1` = linear, `2` = sRGB).
fn build_uastc_4x4_ktx2(block: [u8; 16], transfer: u32, zstd_compress: bool) -> Vec<u8> {
    let payload: Vec<u8> = if zstd_compress {
        ruzstd::encoding::compress_to_vec(&block[..], ruzstd::encoding::CompressionLevel::Fastest)
    } else {
        block.to_vec()
    };
    let dfd_ofs = 104usize;
    let dfd_len = 44usize;
    let level_ofs = dfd_ofs + dfd_len; // 148, 4-byte aligned
    let mut bytes = vec![0u8; level_ofs + payload.len()];
    bytes[..12].copy_from_slice(&KTX2_IDENTIFIER);
    bytes[12..16].copy_from_slice(&0u32.to_le_bytes()); // vkFormat = VK_FORMAT_UNDEFINED
    bytes[16..20].copy_from_slice(&1u32.to_le_bytes()); // typeSize = 1
    bytes[20..24].copy_from_slice(&4u32.to_le_bytes()); // pixelWidth = 4
    bytes[24..28].copy_from_slice(&4u32.to_le_bytes()); // pixelHeight = 4
    bytes[36..40].copy_from_slice(&1u32.to_le_bytes()); // faceCount = 1
    bytes[40..44].copy_from_slice(&1u32.to_le_bytes()); // levelCount = 1
    let scheme = if zstd_compress { 2u32 } else { 0u32 };
    bytes[44..48].copy_from_slice(&scheme.to_le_bytes());
    bytes[48..52].copy_from_slice(&(dfd_ofs as u32).to_le_bytes());
    bytes[52..56].copy_from_slice(&(dfd_len as u32).to_le_bytes());

    // Level 0 index entry at offset 80.
    bytes[80..88].copy_from_slice(&(level_ofs as u64).to_le_bytes());
    bytes[88..96].copy_from_slice(&(payload.len() as u64).to_le_bytes());
    bytes[96..104].copy_from_slice(&16u64.to_le_bytes());

    // 44-byte UASTC DFD (colorModel = 166, transfer = 1|2, 4x4 block, 16 B plane, channel = RGBA = 3).
    bytes[dfd_ofs..dfd_ofs + 4].copy_from_slice(&44u32.to_le_bytes());
    bytes[dfd_ofs + 8..dfd_ofs + 12].copy_from_slice(&((40u32 << 16) | 2).to_le_bytes());
    let dfd_bits = 166u32 | (1u32 << 8) | (transfer << 16);
    bytes[dfd_ofs + 12..dfd_ofs + 16].copy_from_slice(&dfd_bits.to_le_bytes());
    bytes[dfd_ofs + 16..dfd_ofs + 20].copy_from_slice(&0x0000_0303u32.to_le_bytes());
    bytes[dfd_ofs + 20..dfd_ofs + 24].copy_from_slice(&16u32.to_le_bytes());
    let sample0 = (127u32 << 16) | (3u32 << 24);
    bytes[dfd_ofs + 28..dfd_ofs + 32].copy_from_slice(&sample0.to_le_bytes());
    bytes[dfd_ofs + 40..dfd_ofs + 44].copy_from_slice(&u32::MAX.to_le_bytes());

    bytes[level_ofs..].copy_from_slice(&payload);
    bytes
}

struct LsbBitWriter {
    bytes: Vec<u8>,
    buf: u64,
    bits: u32,
}

impl LsbBitWriter {
    fn new() -> Self {
        Self {
            bytes: Vec::new(),
            buf: 0,
            bits: 0,
        }
    }

    fn put(&mut self, val: u32, n: u32) {
        self.buf |= (u64::from(val) & ((1u64 << n) - 1)) << self.bits;
        self.bits += n;
        while self.bits >= 8 {
            self.bytes.push((self.buf & 0xFF) as u8);
            self.buf >>= 8;
            self.bits -= 8;
        }
    }

    fn write_single_symbol_huffman(&mut self, symbol: u32) {
        // total_used_syms = symbol + 1 (14 bits), num_codelength_codes = 19 (5 bits).
        // SORTED_CODELENGTH_CODES[4] == 0 (code length 0), SORTED_CODELENGTH_CODES[18] == 1 (code length 1).
        self.put(symbol + 1, 14);
        self.put(19, 5);
        for i in 0..19u32 {
            let len = if i == 4 || i == 18 { 1 } else { 0 };
            self.put(len, 3);
        }
        // Code length table has symbol 0 -> bit 0, symbol 1 -> bit 1.
        for _ in 0..symbol {
            self.put(0, 1);
        }
        self.put(1, 1);
    }

    fn finish(mut self) -> Vec<u8> {
        if self.bits > 0 {
            self.bytes.push((self.buf & 0xFF) as u8);
        }
        self.bytes
    }
}

/// Builds a spec-valid 4x4 opaque ETC1S / BasisLZ KTX2 container whose single endpoint has
/// grayscale 5-bit base `(16 + color5_delta) & 31`, intensity table 0 (`[-8, -2, 2, 8]`), and
/// all selectors = 3 (`+8`). For `color5_delta = 0`, every texel decodes to `[140, 140, 140, 255]`.
fn build_etc1s_basislz_4x4_ktx2(color5_delta: u32) -> Vec<u8> {
    let mut ep_w = LsbBitWriter::new();
    ep_w.write_single_symbol_huffman(0); // m0
    ep_w.write_single_symbol_huffman(color5_delta); // m1 (used for prev=16)
    ep_w.write_single_symbol_huffman(0); // m2
    ep_w.write_single_symbol_huffman(0); // im (inten_delta = 0)
    ep_w.put(1, 1); // grayscale = true
    ep_w.put(0, 1); // inten_delta -> 0
    ep_w.put(0, 1); // color delta -> color5_delta
    let endpoints_data = ep_w.finish();

    let mut sel_w = LsbBitWriter::new();
    sel_w.put(0, 1); // global = false
    sel_w.put(0, 1); // hybrid = false
    sel_w.put(1, 1); // used_raw = true
    for _ in 0..4 {
        sel_w.put(0xFF, 8); // all 4 rows selector = 3 (+8)
    }
    let selectors_data = sel_w.finish();

    let mut tbl_w = LsbBitWriter::new();
    tbl_w.write_single_symbol_huffman(3); // endpoint_pred_model -> pred 3 (explicit delta)
    tbl_w.write_single_symbol_huffman(0); // delta_endpoint_model -> 0
    tbl_w.write_single_symbol_huffman(0); // selector_model -> 0
    tbl_w.write_single_symbol_huffman(0); // selector_history_buf_rle_model -> 0
    tbl_w.put(1, 13); // selector_history_buf_size = 1
    let tables_data = tbl_w.finish();

    let slice_data = [0u8; 4];

    let dfd_ofs = 104usize;
    let dfd_len = 44usize;
    let sgd_ofs = 152usize; // 8-byte aligned after dfd_end = 148 (4 zero pad bytes)
    let sgd_len = 40 + endpoints_data.len() + selectors_data.len() + tables_data.len();
    let level_ofs = sgd_ofs + sgd_len; // zero padding between SGD and supercompressed level

    let mut bytes = vec![0u8; level_ofs + slice_data.len()];
    bytes[..12].copy_from_slice(&KTX2_IDENTIFIER);
    bytes[12..16].copy_from_slice(&0u32.to_le_bytes()); // vkFormat = 0
    bytes[16..20].copy_from_slice(&1u32.to_le_bytes()); // typeSize = 1
    bytes[20..24].copy_from_slice(&4u32.to_le_bytes()); // pixelWidth = 4
    bytes[24..28].copy_from_slice(&4u32.to_le_bytes()); // pixelHeight = 4
    bytes[36..40].copy_from_slice(&1u32.to_le_bytes()); // faceCount = 1
    bytes[40..44].copy_from_slice(&1u32.to_le_bytes()); // levelCount = 1
    bytes[44..48].copy_from_slice(&1u32.to_le_bytes()); // supercompression = BasisLZ (1)
    bytes[48..52].copy_from_slice(&(dfd_ofs as u32).to_le_bytes());
    bytes[52..56].copy_from_slice(&(dfd_len as u32).to_le_bytes());
    bytes[64..72].copy_from_slice(&(sgd_ofs as u64).to_le_bytes());
    bytes[72..80].copy_from_slice(&(sgd_len as u64).to_le_bytes());

    // Level 0 entry: uncompressedByteLength MUST be 0 for BasisLZ.
    bytes[80..88].copy_from_slice(&(level_ofs as u64).to_le_bytes());
    bytes[88..96].copy_from_slice(&(slice_data.len() as u64).to_le_bytes());
    bytes[96..104].copy_from_slice(&0u64.to_le_bytes());

    // 44-byte ETC1S opaque DFD (colorModel = 163, transfer = sRGB = 2).
    bytes[dfd_ofs..dfd_ofs + 4].copy_from_slice(&44u32.to_le_bytes());
    bytes[dfd_ofs + 8..dfd_ofs + 12].copy_from_slice(&((40u32 << 16) | 2).to_le_bytes());
    let dfd_bits = 163u32 | (1u32 << 8) | (2u32 << 16);
    bytes[dfd_ofs + 12..dfd_ofs + 16].copy_from_slice(&dfd_bits.to_le_bytes());
    bytes[dfd_ofs + 16..dfd_ofs + 20].copy_from_slice(&0x0000_0303u32.to_le_bytes());
    bytes[dfd_ofs + 28..dfd_ofs + 32].copy_from_slice(&(63u32 << 16).to_le_bytes());
    bytes[dfd_ofs + 40..dfd_ofs + 44].copy_from_slice(&u32::MAX.to_le_bytes());

    // BasisLZ SGD header (20 B) + 1 image descriptor (20 B) + palettes + tables.
    bytes[sgd_ofs..sgd_ofs + 2].copy_from_slice(&1u16.to_le_bytes()); // endpointCount
    bytes[sgd_ofs + 2..sgd_ofs + 4].copy_from_slice(&1u16.to_le_bytes()); // selectorCount
    bytes[sgd_ofs + 4..sgd_ofs + 8].copy_from_slice(&(endpoints_data.len() as u32).to_le_bytes());
    bytes[sgd_ofs + 8..sgd_ofs + 12].copy_from_slice(&(selectors_data.len() as u32).to_le_bytes());
    bytes[sgd_ofs + 12..sgd_ofs + 16].copy_from_slice(&(tables_data.len() as u32).to_le_bytes());
    // Image descriptor 0 at sgd_ofs + 20: flags=0, rgbOfs=0, rgbLen=4, alphaOfs=0, alphaLen=0.
    bytes[sgd_ofs + 28..sgd_ofs + 32].copy_from_slice(&(slice_data.len() as u32).to_le_bytes());

    let mut cur = sgd_ofs + 40;
    bytes[cur..cur + endpoints_data.len()].copy_from_slice(&endpoints_data);
    cur += endpoints_data.len();
    bytes[cur..cur + selectors_data.len()].copy_from_slice(&selectors_data);
    cur += selectors_data.len();
    bytes[cur..cur + tables_data.len()].copy_from_slice(&tables_data);

    bytes[level_ofs..].copy_from_slice(&slice_data);
    bytes
}

#[test]
fn test_transcode_ktx2_uastc_uncompressed_and_zstd_to_rgba8_and_gpu_blocks() {
    let expected = [40u8, 180, 90, 255];
    let block = uastc_solid_block(expected[0], expected[1], expected[2], expected[3]);
    for zstd_compress in [false, true] {
        let ktx2 = build_uastc_4x4_ktx2(block, 2, zstd_compress);
        let mut rgba = vec![0u8; 4 * 4 * 4];
        let mut scratch = [];
        let info = transcode_ktx2_into(&ktx2, TranscodeTargetFormat::Rgba8, &mut rgba, &mut scratch)
            .expect("UASTC KTX2 must transcode to RGBA8");
        assert_eq!((info.width, info.height, info.output_bytes), (4, 4, 64));
        assert_eq!(info.color_space, Ktx2ColorSpace::Srgb);
        for px in rgba.chunks_exact(4) {
            assert_eq!(px, expected);
        }

        // Direct hardware block transcode targets (BC7, ASTC 4x4, ETC2 RGBA, BC3, BC1).
        for (fmt, expected_len) in [
            (CompressedBlockFormat::Bc7Rgba, 16usize),
            (CompressedBlockFormat::Astc4x4, 16),
            (CompressedBlockFormat::Etc2Rgba, 16),
            (CompressedBlockFormat::Bc3Rgba, 16),
            (CompressedBlockFormat::Bc1Rgba, 8),
        ] {
            let mut blk_out = vec![0u8; expected_len];
            let binfo = transcode_ktx2_into(
                &ktx2,
                TranscodeTargetFormat::PassthroughCompressed(fmt),
                &mut blk_out,
                &mut scratch,
            )
            .expect("UASTC KTX2 must transcode to compressed GPU blocks");
            assert_eq!(binfo.output_bytes, expected_len);
            if matches!(fmt, CompressedBlockFormat::Bc7Rgba | CompressedBlockFormat::Astc4x4) {
                let mut decoded = vec![0u8; 64];
                decode_compressed_image_to_rgba8(&blk_out, 4, 4, fmt, &mut decoded)
                    .expect("transcoded BC7/ASTC block must decode cleanly");
                for px in decoded.chunks_exact(4) {
                    assert_eq!(px, expected);
                }
            }
        }
    }
}

#[test]
fn test_transcode_ktx2_etc1s_basislz_to_rgba8_and_bc7() {
    let ktx2 = build_etc1s_basislz_4x4_ktx2(0);
    let mut rgba = vec![0u8; 64];
    let mut scratch = [];
    let info = transcode_ktx2_into(&ktx2, TranscodeTargetFormat::Rgba8, &mut rgba, &mut scratch)
        .expect("ETC1S BasisLZ KTX2 must transcode to RGBA8");
    assert_eq!((info.width, info.height, info.output_bytes), (4, 4, 64));
    assert_eq!(info.color_space, Ktx2ColorSpace::Srgb);
    for px in rgba.chunks_exact(4) {
        assert_eq!(px, [140, 140, 140, 255]);
    }

    let mut bc7 = vec![0u8; 16];
    let binfo = transcode_ktx2_into(
        &ktx2,
        TranscodeTargetFormat::PassthroughCompressed(CompressedBlockFormat::Bc7Rgba),
        &mut bc7,
        &mut scratch,
    )
    .expect("ETC1S BasisLZ KTX2 must transcode to BC7");
    assert_eq!(binfo.output_bytes, 16);
}

#[test]
fn test_transcode_ktx2_zstd_supercompressed_bc1_works_cross_platform() {
    let mut raw_bc1 = [0u8; 8];
    raw_bc1[0..2].copy_from_slice(&0x07E0u16.to_le_bytes()); // pure green
    raw_bc1[2..4].copy_from_slice(&0x07E0u16.to_le_bytes());
    let compressed =
        ruzstd::encoding::compress_to_vec(&raw_bc1[..], ruzstd::encoding::CompressionLevel::Fastest);

    let level_ofs = 132usize; // 80 header + 24 level + 28 DFD (zero pad for supercompressed)
    let mut bytes = vec![0u8; level_ofs + compressed.len()];
    bytes[..12].copy_from_slice(&KTX2_IDENTIFIER);
    bytes[12..16].copy_from_slice(&131u32.to_le_bytes()); // BC1_RGB_UNORM
    bytes[16..20].copy_from_slice(&1u32.to_le_bytes());
    bytes[20..24].copy_from_slice(&4u32.to_le_bytes());
    bytes[24..28].copy_from_slice(&4u32.to_le_bytes());
    bytes[36..40].copy_from_slice(&1u32.to_le_bytes());
    bytes[40..44].copy_from_slice(&1u32.to_le_bytes());
    bytes[44..48].copy_from_slice(&2u32.to_le_bytes()); // Zstd
    bytes[48..52].copy_from_slice(&104u32.to_le_bytes());
    bytes[52..56].copy_from_slice(&28u32.to_le_bytes());
    bytes[80..88].copy_from_slice(&(level_ofs as u64).to_le_bytes());
    bytes[88..96].copy_from_slice(&(compressed.len() as u64).to_le_bytes());
    bytes[96..104].copy_from_slice(&8u64.to_le_bytes());
    bytes[104..108].copy_from_slice(&28u32.to_le_bytes());
    bytes[112..116].copy_from_slice(&((24u32 << 16) | 2).to_le_bytes());
    bytes[level_ofs..].copy_from_slice(&compressed);

    let mut output = vec![0u8; 64];
    let mut scratch = vec![0u8; 64];
    let info = transcode_ktx2_into(&bytes, TranscodeTargetFormat::Rgba8, &mut output, &mut scratch)
        .expect("Zstd-supercompressed BC1 KTX2 must decode via pure-Rust ruzstd");
    assert_eq!((info.width, info.height, info.output_bytes), (4, 4, 64));
    for px in output.chunks_exact(4) {
        assert_eq!(px, [0, 255, 0, 255]);
    }
}

#[test]
fn test_transcode_ktx2_fail_closed_on_corrupt_zipbomb_and_unknown_scheme() {
    // 1. Corrupt UASTC block (reserved mode 19 -> first byte 0x45) must fail closed.
    let mut bad_uastc_block = [0u8; 16];
    bad_uastc_block[0] = 0x45;
    let corrupt_uastc = build_uastc_4x4_ktx2(bad_uastc_block, 1, false);
    let mut out = vec![0u8; 64];
    let mut scratch = vec![0u8; 64];
    assert!(transcode_ktx2_into(&corrupt_uastc, TranscodeTargetFormat::Rgba8, &mut out, &mut scratch).is_err());

    // 2. Unknown supercompression scheme 99 must fail closed.
    let mut bad_scheme = build_uastc_4x4_ktx2(uastc_solid_block(10, 20, 30, 255), 2, false);
    bad_scheme[44..48].copy_from_slice(&99u32.to_le_bytes());
    assert!(transcode_ktx2_into(&bad_scheme, TranscodeTargetFormat::Rgba8, &mut out, &mut scratch).is_err());

    // 3. Truncated Zstd payload must fail closed.
    let mut truncated_zstd = build_uastc_4x4_ktx2(uastc_solid_block(10, 20, 30, 255), 2, true);
    truncated_zstd.truncate(truncated_zstd.len() - 4);
    assert!(transcode_ktx2_into(&truncated_zstd, TranscodeTargetFormat::Rgba8, &mut out, &mut scratch).is_err());

    // 4. Zip-bomb check: Zstd stream expanding beyond declared cap must fail closed.
    let big = vec![0xABu8; 256];
    let comp_big =
        ruzstd::encoding::compress_to_vec(&big[..], ruzstd::encoding::CompressionLevel::Fastest);
    let mut small_out = [0u8; 16];
    assert_eq!(
        decompress_zstd_into(&comp_big, &mut small_out),
        Err(TranscodeError::DecompressionFailed)
    );
    assert_eq!(
        decompress_zstd_exact(&comp_big, 256, 64),
        Err(TranscodeError::DecompressionFailed)
    );
}

