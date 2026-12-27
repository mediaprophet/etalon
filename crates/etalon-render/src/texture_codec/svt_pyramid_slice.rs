// Copyright (c) 2026 Timothy Charles Holborn. Licensed under CC BY-NC-ND 4.0

//! Single-tile and neighbor-gutter KTX2 SVT pyramid slicing (UDIM-aware, RGBA8 & compressed 4x4 blocks).

use super::super::ktx2::Ktx2Document;
use super::super::transcode::{decode_compressed_image_to_rgba8, CompressedBlockFormat};
use super::{parse_svt_ktx2_doc, SvtPyramidError};

fn extract_level_payload<'a>(
    doc: &Ktx2Document<'a>,
    mip: u8,
) -> Result<std::borrow::Cow<'a, [u8]>, SvtPyramidError> {
    let level = doc
        .level(usize::from(mip))
        .ok_or(SvtPyramidError::MipOutOfRange)?;
    match doc.supercompression_scheme {
        0 => Ok(std::borrow::Cow::Borrowed(level.bytes)),
        #[cfg(not(target_arch = "wasm32"))]
        2 => {
            let expected =
                usize::try_from(level.uncompressed_byte_length).map_err(|_| SvtPyramidError::UnsupportedFormat)?;
            let mut decoded = vec![0u8; expected];
            zstd::bulk::decompress_to_buffer(level.bytes, &mut decoded)
                .map_err(|_| SvtPyramidError::InvalidBasePayloadLength)?;
            Ok(std::borrow::Cow::Owned(decoded))
        }
        _ => Err(SvtPyramidError::UnsupportedFormat),
    }
}

fn decode_level_to_rgba8<'a>(
    doc: &Ktx2Document<'a>,
    block_format: Option<CompressedBlockFormat>,
    mip: u8,
    mw: u32,
    mh: u32,
) -> Result<std::borrow::Cow<'a, [u8]>, SvtPyramidError> {
    let payload = extract_level_payload(doc, mip)?;
    let expected_rgba = (mw as usize) * (mh as usize) * 4;
    match block_format {
        None => {
            if payload.len() != expected_rgba {
                return Err(SvtPyramidError::InvalidBasePayloadLength);
            }
            Ok(payload)
        }
        Some(fmt) => {
            let expected_blocks =
                (mw.div_ceil(4) as usize) * (mh.div_ceil(4) as usize) * fmt.bytes_per_block();
            if payload.len() != expected_blocks {
                return Err(SvtPyramidError::InvalidBasePayloadLength);
            }
            let mut rgba = vec![0u8; expected_rgba];
            decode_compressed_image_to_rgba8(&payload, mw, mh, fmt, &mut rgba)
                .map_err(|_| SvtPyramidError::InvalidBasePayloadLength)?;
            Ok(std::borrow::Cow::Owned(rgba))
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn copy_clamped_tile_with_gutter(
    level_bytes: &[u8],
    mw: u32,
    tile_size: u32,
    base_x: u32,
    base_y: u32,
    min_x: u32,
    max_x: u32,
    min_y: u32,
    max_y: u32,
    gutter: u32,
    out_rgba8: &mut [u8],
) -> Result<(u32, u32), SvtPyramidError> {
    let stride = tile_size.saturating_add(gutter.saturating_mul(2)) as usize;
    let needed = stride * stride * 4;
    if out_rgba8.len() < needed {
        return Err(SvtPyramidError::OutputBufferTooSmall);
    }
    let valid_w = (max_x - base_x + 1).min(tile_size);
    let valid_h = (max_y - base_y + 1).min(tile_size);
    let g_i = gutter as i64;
    let (bx_i, by_i) = (base_x as i64, base_y as i64);
    let (min_x_i, max_x_i) = (min_x as i64, max_x as i64);
    let (min_y_i, max_y_i) = (min_y as i64, max_y as i64);
    let mw_us = mw as usize;

    for row in 0..stride {
        let local_y = row as i64 - g_i;
        let src_y = (by_i + local_y).clamp(min_y_i, max_y_i) as usize;
        let src_row_off = src_y * mw_us * 4;
        let dst_row_off = row * stride * 4;
        for col in 0..stride {
            let local_x = col as i64 - g_i;
            let src_x = (bx_i + local_x).clamp(min_x_i, max_x_i) as usize;
            let s = src_row_off + src_x * 4;
            let d = dst_row_off + col * 4;
            out_rgba8[d..d + 4].copy_from_slice(&level_bytes[s..s + 4]);
        }
    }
    Ok((valid_w, valid_h))
}

fn udim_cell_span(total_dim: u32, cell_index: u32, cell_count: u32) -> (u32, u32) {
    if cell_count <= 1 || total_dim < cell_count {
        return (0, total_dim);
    }
    let start = (total_dim * cell_index) / cell_count;
    let end = (total_dim * (cell_index + 1)) / cell_count;
    (start, end.saturating_sub(start).max(1))
}

/// Slice a single UDIM-local `(tile_x, tile_y)` tile at mip `mip` with `gutter` border pixels
/// populated strictly from neighboring texels within that same UDIM sheet cell. Supports both
/// uncompressed RGBA8 and compressed KTX2 (BC7/ASTC/BC3/BC1/ETC2) pyramids via block decoding.
pub fn slice_svt_ktx2_tile_with_gutter_rgba8(
    bytes: &[u8],
    udim_tile: u16,
    mip: u8,
    tile_x: u32,
    tile_y: u32,
    gutter: u32,
    out_rgba8: &mut [u8],
) -> Result<(u32, u32), SvtPyramidError> {
    let (spec, block_format, doc) = parse_svt_ktx2_doc(bytes)?;
    if mip >= spec.mip_count {
        return Err(SvtPyramidError::MipOutOfRange);
    }
    let udim_cols = u32::from(spec.udim_cols);
    let udim_rows = u32::from(spec.udim_rows);
    let udim_total = udim_cols * udim_rows;
    if u32::from(udim_tile) >= udim_total {
        return Err(SvtPyramidError::InvalidUdimGrid);
    }
    let (mw, mh) = spec.mip_dimensions(mip);
    let udim_col = u32::from(udim_tile) % udim_cols;
    let udim_row = u32::from(udim_tile) / udim_cols;
    let (udim_x0, sheet_w) = udim_cell_span(mw, udim_col, udim_cols);
    let (udim_y0, sheet_h) = udim_cell_span(mh, udim_row, udim_rows);
    let local_x_off = tile_x.saturating_mul(spec.tile_size);
    let local_y_off = tile_y.saturating_mul(spec.tile_size);
    if local_x_off >= sheet_w || local_y_off >= sheet_h {
        return Err(SvtPyramidError::TileOutOfRange);
    }
    let base_x = udim_x0 + local_x_off;
    let base_y = udim_y0 + local_y_off;
    let rgba_level = decode_level_to_rgba8(&doc, block_format, mip, mw, mh)?;
    copy_clamped_tile_with_gutter(
        &rgba_level,
        mw,
        spec.tile_size,
        base_x,
        base_y,
        udim_x0,
        udim_x0 + sheet_w - 1,
        udim_y0,
        udim_y0 + sheet_h - 1,
        gutter,
        out_rgba8,
    )
}

/// Slice a global sheet-space `(tile_x, tile_y)` tile at mip `mip` with `gutter` border pixels
/// into RGBA8 (supporting RGBA8 and compressed KTX2 BC7/ASTC/BC3/BC1/ETC2 pyramids).
pub fn slice_svt_ktx2_global_tile_with_gutter_rgba8(
    bytes: &[u8],
    mip: u8,
    tile_x: u32,
    tile_y: u32,
    gutter: u32,
    out_rgba8: &mut [u8],
) -> Result<(u32, u32), SvtPyramidError> {
    let (spec, block_format, doc) = parse_svt_ktx2_doc(bytes)?;
    if mip >= spec.mip_count {
        return Err(SvtPyramidError::MipOutOfRange);
    }
    let (mw, mh) = spec.mip_dimensions(mip);
    let base_x = tile_x.saturating_mul(spec.tile_size);
    let base_y = tile_y.saturating_mul(spec.tile_size);
    if base_x >= mw || base_y >= mh {
        return Err(SvtPyramidError::TileOutOfRange);
    }
    let rgba_level = decode_level_to_rgba8(&doc, block_format, mip, mw, mh)?;
    let udim_cols = u32::from(spec.udim_cols);
    let udim_rows = u32::from(spec.udim_rows);
    let (min_x, max_x) = if udim_cols > 1 && mw / udim_cols >= spec.tile_size {
        let cell = ((base_x * udim_cols) / mw).min(udim_cols - 1);
        let (x0, sw) = udim_cell_span(mw, cell, udim_cols);
        (x0, x0 + sw - 1)
    } else {
        (0, mw - 1)
    };
    let (min_y, max_y) = if udim_rows > 1 && mh / udim_rows >= spec.tile_size {
        let cell = ((base_y * udim_rows) / mh).min(udim_rows - 1);
        let (y0, sh) = udim_cell_span(mh, cell, udim_rows);
        (y0, y0 + sh - 1)
    } else {
        (0, mh - 1)
    };
    copy_clamped_tile_with_gutter(
        &rgba_level,
        mw,
        spec.tile_size,
        base_x,
        base_y,
        min_x,
        max_x,
        min_y,
        max_y,
        gutter,
        out_rgba8,
    )
}

/// Slice a raw 4x4 block-compressed global sheet-space `(tile_x, tile_y)` tile at mip `mip` with
/// 4px-aligned `gutter_px` border padding directly into `out_blocks` (zero lossy re-compression).
/// Returns `(block_format, valid_w_px, valid_h_px, written_bytes)`.
pub fn slice_svt_ktx2_global_tile_with_gutter_blocks(
    bytes: &[u8],
    mip: u8,
    tile_x: u32,
    tile_y: u32,
    gutter_px: u32,
    out_blocks: &mut [u8],
) -> Result<(CompressedBlockFormat, u32, u32, usize), SvtPyramidError> {
    let (spec, block_format, doc) = parse_svt_ktx2_doc(bytes)?;
    let fmt = block_format.ok_or(SvtPyramidError::UnsupportedFormat)?;
    if mip >= spec.mip_count {
        return Err(SvtPyramidError::MipOutOfRange);
    }
    if gutter_px % 4 != 0 || spec.tile_size % 4 != 0 {
        return Err(SvtPyramidError::InvalidTileSize);
    }
    let (mw, mh) = spec.mip_dimensions(mip);
    let base_x = tile_x.saturating_mul(spec.tile_size);
    let base_y = tile_y.saturating_mul(spec.tile_size);
    if base_x >= mw || base_y >= mh {
        return Err(SvtPyramidError::TileOutOfRange);
    }

    let bpb = fmt.bytes_per_block();
    let mip_bx = mw.div_ceil(4);
    let mip_by = mh.div_ceil(4);
    let payload = extract_level_payload(&doc, mip)?;
    let expected = (mip_bx as usize) * (mip_by as usize) * bpb;
    if payload.len() != expected {
        return Err(SvtPyramidError::InvalidBasePayloadLength);
    }

    let tile_blocks = spec.tile_size / 4;
    let gutter_blocks = gutter_px / 4;
    let stride_blocks = tile_blocks.saturating_add(gutter_blocks.saturating_mul(2)) as usize;
    let written = stride_blocks * stride_blocks * bpb;
    if out_blocks.len() < written {
        return Err(SvtPyramidError::OutputBufferTooSmall);
    }

    let udim_cols = u32::from(spec.udim_cols);
    let udim_rows = u32::from(spec.udim_rows);
    let (min_bx, max_bx) = if udim_cols > 1 && mw / udim_cols >= spec.tile_size {
        let cell = ((base_x * udim_cols) / mw).min(udim_cols - 1);
        let (x0, sw) = udim_cell_span(mw, cell, udim_cols);
        (x0 / 4, ((x0 + sw).div_ceil(4)).saturating_sub(1))
    } else {
        (0, mip_bx.saturating_sub(1))
    };
    let (min_by, max_by) = if udim_rows > 1 && mh / udim_rows >= spec.tile_size {
        let cell = ((base_y * udim_rows) / mh).min(udim_rows - 1);
        let (y0, sh) = udim_cell_span(mh, cell, udim_rows);
        (y0 / 4, ((y0 + sh).div_ceil(4)).saturating_sub(1))
    } else {
        (0, mip_by.saturating_sub(1))
    };

    let base_bx = (base_x / 4) as i64;
    let base_by = (base_y / 4) as i64;
    let gb = gutter_blocks as i64;
    let (min_bx_i, max_bx_i) = (min_bx as i64, max_bx as i64);
    let (min_by_i, max_by_i) = (min_by as i64, max_by as i64);

    for row in 0..stride_blocks {
        let src_by = (base_by + (row as i64) - gb).clamp(min_by_i, max_by_i) as usize;
        for col in 0..stride_blocks {
            let src_bx = (base_bx + (col as i64) - gb).clamp(min_bx_i, max_bx_i) as usize;
            let src_off = (src_by * (mip_bx as usize) + src_bx) * bpb;
            let dst_off = (row * stride_blocks + col) * bpb;
            out_blocks[dst_off..dst_off + bpb].copy_from_slice(&payload[src_off..src_off + bpb]);
        }
    }

    let valid_w = (mw - base_x).min(spec.tile_size);
    let valid_h = (mh - base_y).min(spec.tile_size);
    Ok((fmt, valid_w, valid_h, written))
}

/// Slice a single global sheet-space `(tile_x, tile_y)` tile at mip `mip` with zero gutter padding.
pub fn slice_svt_ktx2_tile_rgba8(
    bytes: &[u8],
    mip: u8,
    tile_x: u32,
    tile_y: u32,
    out_rgba8: &mut [u8],
) -> Result<(u32, u32), SvtPyramidError> {
    slice_svt_ktx2_global_tile_with_gutter_rgba8(bytes, mip, tile_x, tile_y, 0, out_rgba8)
}
