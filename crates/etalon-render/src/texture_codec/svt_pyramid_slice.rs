//! Single-tile and neighbor-gutter KTX2 SVT pyramid slicing (UDIM-aware, single-parse).
//!
//! Copyright (c) 2026 Timothy Charles Holborn — CC BY-NC-ND 4.0.

use super::{parse_svt_ktx2_doc, SvtPyramidError};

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
/// populated strictly from neighboring texels within that same UDIM sheet cell (zero cross-UDIM
/// bleed). Returns `TileOutOfRange` if `tile_x * tile_size >= sheet_w` or `tile_y * tile_size >= sheet_h`.
pub fn slice_svt_ktx2_tile_with_gutter_rgba8(
    bytes: &[u8],
    udim_tile: u16,
    mip: u8,
    tile_x: u32,
    tile_y: u32,
    gutter: u32,
    out_rgba8: &mut [u8],
) -> Result<(u32, u32), SvtPyramidError> {
    let (spec, doc) = parse_svt_ktx2_doc(bytes)?;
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
    let level = doc
        .level(usize::from(mip))
        .ok_or(SvtPyramidError::MipOutOfRange)?;
    if level.bytes.len() != (mw as usize) * (mh as usize) * 4 {
        return Err(SvtPyramidError::InvalidBasePayloadLength);
    }
    copy_clamped_tile_with_gutter(
        level.bytes,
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

/// Slice a global sheet-space `(tile_x, tile_y)` tile at mip `mip` with `gutter` border pixels.
/// When a tile lies inside a single UDIM sheet cell (`sheet_w >= tile_size`), clamps gutters
/// strictly within that UDIM cell so multi-UDIM sheets never bleed across cell boundaries.
pub fn slice_svt_ktx2_global_tile_with_gutter_rgba8(
    bytes: &[u8],
    mip: u8,
    tile_x: u32,
    tile_y: u32,
    gutter: u32,
    out_rgba8: &mut [u8],
) -> Result<(u32, u32), SvtPyramidError> {
    let (spec, doc) = parse_svt_ktx2_doc(bytes)?;
    if mip >= spec.mip_count {
        return Err(SvtPyramidError::MipOutOfRange);
    }
    let (mw, mh) = spec.mip_dimensions(mip);
    let base_x = tile_x.saturating_mul(spec.tile_size);
    let base_y = tile_y.saturating_mul(spec.tile_size);
    if base_x >= mw || base_y >= mh {
        return Err(SvtPyramidError::TileOutOfRange);
    }
    let level = doc
        .level(usize::from(mip))
        .ok_or(SvtPyramidError::MipOutOfRange)?;
    if level.bytes.len() != (mw as usize) * (mh as usize) * 4 {
        return Err(SvtPyramidError::InvalidBasePayloadLength);
    }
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
        level.bytes,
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
