//! Pure-Rust lossless 16-bit IEEE-754 HALF (RGBA16F) OpenEXR 2.0 encoder and decoder.
//!
//! Supports uncompressed scanline and tiled OpenEXR 2.0 images with strict fail-closed bounds
//! validation and zero C dependencies for H5/H6 HDR and spectral mastering layers.
//!
//! Copyright (c) 2026 Timothy Charles Holborn — CC BY-NC-ND 4.0.

/// Standard OpenEXR 2.0 4-byte file signature (`0x76, 0x2F, 0x31, 0x01`).
pub const OPENEXR_MAGIC: [u8; 4] = [0x76, 0x2F, 0x31, 0x01];
const OPENEXR_VERSION_2: u8 = 2;
const OPENEXR_FLAG_TILED: u32 = 0x200;
const EXR_PIXEL_TYPE_HALF: u32 = 1;
const EXR_COMPRESSION_NONE: u8 = 0;
const EXR_MAX_DIM: u32 = 16_384;

/// Decoded lossless 16-bit half-float RGBA OpenEXR image.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ExrHalfImage {
    pub width: u32,
    pub height: u32,
    pub is_tiled: bool,
    pub tile_size: Option<(u32, u32)>,
    /// Row-major RGBA IEEE-754 binary16 bit patterns (`width * height * 4` entries).
    pub rgba16f_bits: Vec<u16>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ExrHalfError {
    TruncatedHeader,
    InvalidMagic,
    UnsupportedVersion,
    MalformedAttribute,
    UnsupportedCompression,
    UnsupportedChannelLayout,
    InvalidDataWindow,
    InvalidTileDescriptor,
    OutOfBoundsChunk,
    InvalidChunkPayload,
    InvalidInputLength,
}

impl core::fmt::Display for ExrHalfError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "OpenEXR 2.0 HALF codec error: {self:?}")
    }
}

impl std::error::Error for ExrHalfError {}

#[path = "exr_f16.rs"]
mod exr_f16;
use exr_f16::write_common_exr_header;
pub use exr_f16::{exr_half_to_rgba8_srgb, f16_bits_to_f32, f32_to_f16_bits};

/// Encode lossless 16-bit HALF RGBA pixels as a canonical scanline OpenEXR 2.0 file.
pub fn encode_exr_half_rgba_scanline(
    width: u32,
    height: u32,
    rgba16f_bits: &[u16],
) -> Result<Vec<u8>, ExrHalfError> {
    if width == 0 || height == 0 || width > EXR_MAX_DIM || height > EXR_MAX_DIM {
        return Err(ExrHalfError::InvalidDataWindow);
    }
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|p| p.checked_mul(4))
        .ok_or(ExrHalfError::InvalidDataWindow)?;
    if rgba16f_bits.len() != expected {
        return Err(ExrHalfError::InvalidInputLength);
    }
    let mut out = Vec::with_capacity(256 + expected * 2 + (height as usize) * 16);
    write_common_exr_header(&mut out, width, height, None);
    let offset_table_start = out.len();
    out.resize(offset_table_start + (height as usize) * 8, 0);
    let line_data_bytes = (width as usize) * 4 * 2;
    for y in 0..height {
        let chunk_offset = out.len() as u64;
        let off_slot = offset_table_start + (y as usize) * 8;
        out[off_slot..off_slot + 8].copy_from_slice(&chunk_offset.to_le_bytes());
        out.extend_from_slice(&(y as i32).to_le_bytes());
        out.extend_from_slice(&(line_data_bytes as u32).to_le_bytes());
        let row_base = (y as usize) * (width as usize) * 4;
        for ch_idx in [3usize, 2, 1, 0] {
            for x in 0..width as usize {
                out.extend_from_slice(&rgba16f_bits[row_base + x * 4 + ch_idx].to_le_bytes());
            }
        }
    }
    Ok(out)
}

/// Encode lossless 16-bit HALF RGBA pixels as a canonical tiled OpenEXR 2.0 file (`ONE_LEVEL`).
pub fn encode_exr_half_rgba_tiled(
    width: u32,
    height: u32,
    tile_w: u32,
    tile_h: u32,
    rgba16f_bits: &[u16],
) -> Result<Vec<u8>, ExrHalfError> {
    if width == 0 || height == 0 || width > EXR_MAX_DIM || height > EXR_MAX_DIM {
        return Err(ExrHalfError::InvalidDataWindow);
    }
    if tile_w == 0 || tile_h == 0 || tile_w > EXR_MAX_DIM || tile_h > EXR_MAX_DIM {
        return Err(ExrHalfError::InvalidTileDescriptor);
    }
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|p| p.checked_mul(4))
        .ok_or(ExrHalfError::InvalidDataWindow)?;
    if rgba16f_bits.len() != expected {
        return Err(ExrHalfError::InvalidInputLength);
    }
    let mut out = Vec::new();
    write_common_exr_header(&mut out, width, height, Some((tile_w, tile_h)));
    let (tiles_x, tiles_y) = (width.div_ceil(tile_w), height.div_ceil(tile_h));
    let offset_table_start = out.len();
    out.resize(
        offset_table_start + (tiles_x as usize) * (tiles_y as usize) * 8,
        0,
    );
    for ty in 0..tiles_y {
        for tx in 0..tiles_x {
            let off_slot = offset_table_start + ((ty * tiles_x + tx) as usize) * 8;
            let chunk_offset = out.len() as u64;
            out[off_slot..off_slot + 8].copy_from_slice(&chunk_offset.to_le_bytes());
            let (x0, y0) = (tx * tile_w, ty * tile_h);
            let (tw, th) = ((width - x0).min(tile_w), (height - y0).min(tile_h));
            out.extend_from_slice(&(tx as i32).to_le_bytes());
            out.extend_from_slice(&(ty as i32).to_le_bytes());
            out.extend_from_slice(&0i32.to_le_bytes());
            out.extend_from_slice(&0i32.to_le_bytes());
            out.extend_from_slice(&((tw as usize * th as usize * 8) as u32).to_le_bytes());
            for dy in 0..th {
                let row_base = ((y0 + dy) as usize) * (width as usize) * 4;
                for ch_idx in [3usize, 2, 1, 0] {
                    for dx in 0..tw {
                        let v = rgba16f_bits[row_base + ((x0 + dx) as usize) * 4 + ch_idx];
                        out.extend_from_slice(&v.to_le_bytes());
                    }
                }
            }
        }
    }
    Ok(out)
}

fn read_cstr<'a>(bytes: &'a [u8], cursor: &mut usize) -> Result<&'a str, ExrHalfError> {
    let rem = bytes
        .get(*cursor..)
        .ok_or(ExrHalfError::MalformedAttribute)?;
    let nul = rem
        .iter()
        .position(|&b| b == 0)
        .ok_or(ExrHalfError::MalformedAttribute)?;
    let s = core::str::from_utf8(&rem[..nul]).map_err(|_| ExrHalfError::MalformedAttribute)?;
    *cursor += nul + 1;
    Ok(s)
}

fn parse_channel_indices(payload: &[u8]) -> Result<Vec<usize>, ExrHalfError> {
    let mut cursor = 0usize;
    let mut mapping = Vec::new();
    let mut seen_mask = 0u8;
    while cursor < payload.len() {
        if payload[cursor] == 0 {
            break;
        }
        let name = read_cstr(payload, &mut cursor)?;
        let Some(end) = cursor.checked_add(16) else {
            return Err(ExrHalfError::MalformedAttribute);
        };
        if end > payload.len() {
            return Err(ExrHalfError::MalformedAttribute);
        }
        let pixel_type = u32::from_le_bytes(payload[cursor..cursor + 4].try_into().unwrap());
        let x_samp = i32::from_le_bytes(payload[cursor + 8..cursor + 12].try_into().unwrap());
        let y_samp = i32::from_le_bytes(payload[cursor + 12..cursor + 16].try_into().unwrap());
        cursor = end;
        if pixel_type != EXR_PIXEL_TYPE_HALF || x_samp != 1 || y_samp != 1 {
            return Err(ExrHalfError::UnsupportedChannelLayout);
        }
        let rgba_idx = match name {
            "R" => 0,
            "G" => 1,
            "B" => 2,
            "A" => 3,
            _ => return Err(ExrHalfError::UnsupportedChannelLayout),
        };
        let bit = 1u8 << rgba_idx;
        if (seen_mask & bit) != 0 {
            return Err(ExrHalfError::UnsupportedChannelLayout);
        }
        seen_mask |= bit;
        mapping.push(rgba_idx);
    }
    if mapping.len() != 4 || seen_mask != 0b1111 {
        return Err(ExrHalfError::UnsupportedChannelLayout);
    }
    Ok(mapping)
}

/// Fail-closed pure-Rust OpenEXR 2.0 `HALF` RGBA decoder (scanline or tiled, uncompressed).
pub fn decode_exr_half_rgba(bytes: &[u8]) -> Result<ExrHalfImage, ExrHalfError> {
    if bytes.len() < 8 {
        return Err(ExrHalfError::TruncatedHeader);
    }
    if bytes[0..4] != OPENEXR_MAGIC {
        return Err(ExrHalfError::InvalidMagic);
    }
    let version_field = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
    // Reject unsupported version numbers and flags (DEEP 0x800, MULTIPART 0x1000, LONG_NAMES 0x400).
    if (version_field & !OPENEXR_FLAG_TILED) != u32::from(OPENEXR_VERSION_2) {
        return Err(ExrHalfError::UnsupportedVersion);
    }
    let is_tiled = (version_field & OPENEXR_FLAG_TILED) != 0;

    let mut cursor = 8usize;
    let mut channels: Option<Vec<usize>> = None;
    let mut compression: Option<u8> = None;
    let mut data_window: Option<(i32, i32, i32, i32)> = None;
    let mut tile_size: Option<(u32, u32)> = None;

    while cursor < bytes.len() {
        if bytes[cursor] == 0 {
            cursor = cursor
                .checked_add(1)
                .ok_or(ExrHalfError::MalformedAttribute)?;
            break;
        }
        let name = read_cstr(bytes, &mut cursor)?;
        let _ty = read_cstr(bytes, &mut cursor)?;
        let len_end = cursor
            .checked_add(4)
            .ok_or(ExrHalfError::MalformedAttribute)?;
        if len_end > bytes.len() {
            return Err(ExrHalfError::MalformedAttribute);
        }
        let attr_len = u32::from_le_bytes(bytes[cursor..len_end].try_into().unwrap()) as usize;
        cursor = len_end;
        let payload_end = cursor
            .checked_add(attr_len)
            .ok_or(ExrHalfError::MalformedAttribute)?;
        if payload_end > bytes.len() {
            return Err(ExrHalfError::MalformedAttribute);
        }
        let payload = &bytes[cursor..payload_end];
        cursor = payload_end;
        match name {
            "channels" => {
                if channels.is_some() {
                    return Err(ExrHalfError::MalformedAttribute);
                }
                channels = Some(parse_channel_indices(payload)?);
            }
            "compression" => {
                if compression.is_some() || payload.len() != 1 {
                    return Err(ExrHalfError::MalformedAttribute);
                }
                compression = Some(payload[0]);
            }
            "dataWindow" => {
                if data_window.is_some() || payload.len() != 16 {
                    return Err(ExrHalfError::InvalidDataWindow);
                }
                let x_min = i32::from_le_bytes(payload[0..4].try_into().unwrap());
                let y_min = i32::from_le_bytes(payload[4..8].try_into().unwrap());
                let x_max = i32::from_le_bytes(payload[8..12].try_into().unwrap());
                let y_max = i32::from_le_bytes(payload[12..16].try_into().unwrap());
                data_window = Some((x_min, y_min, x_max, y_max));
            }
            "tiles" => {
                if !is_tiled || tile_size.is_some() || payload.len() != 9 {
                    return Err(ExrHalfError::InvalidTileDescriptor);
                }
                let tw = u32::from_le_bytes(payload[0..4].try_into().unwrap());
                let th = u32::from_le_bytes(payload[4..8].try_into().unwrap());
                if tw == 0 || th == 0 || (payload[8] & 0x0F) != 0 {
                    return Err(ExrHalfError::InvalidTileDescriptor);
                }
                tile_size = Some((tw, th));
            }
            _ => {}
        }
    }

    if compression != Some(EXR_COMPRESSION_NONE) {
        return Err(ExrHalfError::UnsupportedCompression);
    }
    let ch_map = channels.ok_or(ExrHalfError::UnsupportedChannelLayout)?;
    let (x_min, y_min, x_max, y_max) = data_window.ok_or(ExrHalfError::InvalidDataWindow)?;
    if x_max < x_min || y_max < y_min {
        return Err(ExrHalfError::InvalidDataWindow);
    }
    let width_i64 = i64::from(x_max) - i64::from(x_min) + 1;
    let height_i64 = i64::from(y_max) - i64::from(y_min) + 1;
    if width_i64 <= 0
        || height_i64 <= 0
        || width_i64 > i64::from(EXR_MAX_DIM)
        || height_i64 > i64::from(EXR_MAX_DIM)
    {
        return Err(ExrHalfError::InvalidDataWindow);
    }
    let (width, height) = (width_i64 as u32, height_i64 as u32);
    let pixel_count = (width as usize)
        .checked_mul(height as usize)
        .and_then(|p| p.checked_mul(4))
        .ok_or(ExrHalfError::InvalidDataWindow)?;
    let mut out = vec![0u16; pixel_count];

    if !is_tiled {
        let table_bytes = (height as usize)
            .checked_mul(8)
            .ok_or(ExrHalfError::OutOfBoundsChunk)?;
        let table_end = cursor
            .checked_add(table_bytes)
            .ok_or(ExrHalfError::OutOfBoundsChunk)?;
        if table_end > bytes.len() {
            return Err(ExrHalfError::OutOfBoundsChunk);
        }
        let expected_line = (width as usize)
            .checked_mul(8)
            .ok_or(ExrHalfError::InvalidChunkPayload)?;
        let mut seen_rows = vec![false; height as usize];
        for row_idx in 0..height as usize {
            let off_pos = cursor + row_idx * 8;
            let off_u64 = u64::from_le_bytes(bytes[off_pos..off_pos + 8].try_into().unwrap());
            let off = usize::try_from(off_u64).map_err(|_| ExrHalfError::OutOfBoundsChunk)?;
            let hdr_end = off.checked_add(8).ok_or(ExrHalfError::OutOfBoundsChunk)?;
            if hdr_end > bytes.len() {
                return Err(ExrHalfError::OutOfBoundsChunk);
            }
            let y_coord = i32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());
            let data_size =
                u32::from_le_bytes(bytes[off + 4..hdr_end].try_into().unwrap()) as usize;
            let chunk_end = hdr_end
                .checked_add(data_size)
                .ok_or(ExrHalfError::OutOfBoundsChunk)?;
            if data_size != expected_line || chunk_end > bytes.len() {
                return Err(ExrHalfError::InvalidChunkPayload);
            }
            if y_coord < y_min || y_coord > y_max {
                return Err(ExrHalfError::InvalidChunkPayload);
            }
            let y = (i64::from(y_coord) - i64::from(y_min)) as usize;
            if seen_rows[y] {
                return Err(ExrHalfError::InvalidChunkPayload);
            }
            seen_rows[y] = true;
            let mut src = hdr_end;
            let row_base = y * (width as usize) * 4;
            for &ch_idx in &ch_map {
                for x in 0..width as usize {
                    out[row_base + x * 4 + ch_idx] =
                        u16::from_le_bytes([bytes[src], bytes[src + 1]]);
                    src += 2;
                }
            }
        }
    } else {
        let (tile_w, tile_h) = tile_size.ok_or(ExrHalfError::InvalidTileDescriptor)?;
        let tiles_x = width.div_ceil(tile_w) as usize;
        let tiles_y = height.div_ceil(tile_h) as usize;
        let tile_count = tiles_x
            .checked_mul(tiles_y)
            .ok_or(ExrHalfError::OutOfBoundsChunk)?;
        let table_bytes = tile_count
            .checked_mul(8)
            .ok_or(ExrHalfError::OutOfBoundsChunk)?;
        let table_end = cursor
            .checked_add(table_bytes)
            .ok_or(ExrHalfError::OutOfBoundsChunk)?;
        if table_end > bytes.len() {
            return Err(ExrHalfError::OutOfBoundsChunk);
        }
        let mut seen_tiles = vec![false; tile_count];
        let rd_i32 = |p: usize| i32::from_le_bytes(bytes[p..p + 4].try_into().unwrap());
        for t_idx in 0..tile_count {
            let off_pos = cursor + t_idx * 8;
            let off_u64 = u64::from_le_bytes(bytes[off_pos..off_pos + 8].try_into().unwrap());
            let off = usize::try_from(off_u64).map_err(|_| ExrHalfError::OutOfBoundsChunk)?;
            let hdr_end = off.checked_add(20).ok_or(ExrHalfError::OutOfBoundsChunk)?;
            if hdr_end > bytes.len() {
                return Err(ExrHalfError::OutOfBoundsChunk);
            }
            let (tx, ty, lx, ly) = (
                rd_i32(off),
                rd_i32(off + 4),
                rd_i32(off + 8),
                rd_i32(off + 12),
            );
            let data_size =
                u32::from_le_bytes(bytes[off + 16..hdr_end].try_into().unwrap()) as usize;
            if tx < 0 || ty < 0 || lx != 0 || ly != 0 {
                return Err(ExrHalfError::InvalidChunkPayload);
            }
            let (tx_u, ty_u) = (tx as usize, ty as usize);
            if tx_u >= tiles_x || ty_u >= tiles_y {
                return Err(ExrHalfError::InvalidChunkPayload);
            }
            let flat_tile = ty_u * tiles_x + tx_u;
            if seen_tiles[flat_tile] {
                return Err(ExrHalfError::InvalidChunkPayload);
            }
            seen_tiles[flat_tile] = true;
            let (x0, y0) = (
                (tx as u32).saturating_mul(tile_w),
                (ty as u32).saturating_mul(tile_h),
            );
            let (tw, th) = (
                (width - x0).min(tile_w) as usize,
                (height - y0).min(tile_h) as usize,
            );
            let expected_tile = tw
                .checked_mul(th)
                .and_then(|p| p.checked_mul(8))
                .ok_or(ExrHalfError::InvalidChunkPayload)?;
            let chunk_end = hdr_end
                .checked_add(data_size)
                .ok_or(ExrHalfError::OutOfBoundsChunk)?;
            if data_size != expected_tile || chunk_end > bytes.len() {
                return Err(ExrHalfError::InvalidChunkPayload);
            }
            let mut src = hdr_end;
            for dy in 0..th {
                let row_base = ((y0 as usize) + dy) * (width as usize) * 4;
                for &ch_idx in &ch_map {
                    for dx in 0..tw {
                        out[row_base + ((x0 as usize) + dx) * 4 + ch_idx] =
                            u16::from_le_bytes([bytes[src], bytes[src + 1]]);
                        src += 2;
                    }
                }
            }
        }
    }

    Ok(ExrHalfImage {
        width,
        height,
        is_tiled,
        tile_size,
        rgba16f_bits: out,
    })
}

#[cfg(test)]
#[path = "exr_half_tests.rs"]
mod tests;
