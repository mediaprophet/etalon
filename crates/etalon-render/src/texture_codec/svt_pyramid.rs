// Copyright (c) 2026 Timothy Charles Holborn. Licensed under CC BY-NC-ND 4.0

//! Tiled Sparse Virtual Texture (SVT) KTX2 pyramid specification, builder, and single-tile slicer.
//! Supports uncompressed RGBA8 as well as compressed 4x4 block formats (BC7, ASTC 4x4, BC3, BC1, ETC2).

use super::ktx2::{Ktx2ColorSpace, Ktx2Document, Ktx2Error};
use super::ktx2_rgba8::{VK_FORMAT_R8G8B8A8_SRGB, VK_FORMAT_R8G8B8A8_UNORM};
use super::transcode::CompressedBlockFormat;

pub const SVT_MAX_VIRTUAL_DIM: u32 = 16_384;
pub const SVT_KVD_TILE_SIZE: &str = "qualia.svt.tile_size";
pub const SVT_KVD_VIRTUAL_WIDTH: &str = "qualia.svt.virtual_width";
pub const SVT_KVD_VIRTUAL_HEIGHT: &str = "qualia.svt.virtual_height";
pub const SVT_KVD_UDIM_COLS: &str = "qualia.svt.udim_cols";
pub const SVT_KVD_UDIM_ROWS: &str = "qualia.svt.udim_rows";

pub const VK_FORMAT_BC1_RGBA_UNORM_BLOCK: u32 = 133;
pub const VK_FORMAT_BC1_RGBA_SRGB_BLOCK: u32 = 134;
pub const VK_FORMAT_BC3_UNORM_BLOCK: u32 = 137;
pub const VK_FORMAT_BC3_SRGB_BLOCK: u32 = 138;
pub const VK_FORMAT_BC7_UNORM_BLOCK: u32 = 145;
pub const VK_FORMAT_BC7_SRGB_BLOCK: u32 = 146;
pub const VK_FORMAT_ETC2_R8G8B8A8_UNORM_BLOCK: u32 = 155;
pub const VK_FORMAT_ETC2_R8G8B8A8_SRGB_BLOCK: u32 = 156;
pub const VK_FORMAT_ASTC_4X4_UNORM_BLOCK: u32 = 157;
pub const VK_FORMAT_ASTC_4X4_SRGB_BLOCK: u32 = 158;

/// Deterministic address of a single virtual texture tile across UDIM sheets and mip levels.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct SvtTileAddress {
    pub virtual_tex_id: u16,
    pub udim_tile: u16,
    pub mip: u8,
    pub tile_x: u16,
    pub tile_y: u16,
}

/// Target GPU texture format selected when planning UASTC -> GPU block or RGBA8 upload.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SvtTargetFormat {
    Bc7Srgb,
    Bc7Unorm,
    Astc4x4Srgb,
    Astc4x4Unorm,
    Rgba8Srgb,
    Rgba8Unorm,
}

impl SvtTargetFormat {
    pub const fn bytes_per_pixel_num_den(self) -> (u32, u32) {
        match self {
            Self::Bc7Srgb | Self::Bc7Unorm | Self::Astc4x4Srgb | Self::Astc4x4Unorm => (1, 1),
            Self::Rgba8Srgb | Self::Rgba8Unorm => (4, 1),
        }
    }
}

/// Select the preferred GPU upload target format based on adapter BC/ASTC capabilities.
pub const fn plan_uastc_transcode_target(
    supports_bc: bool,
    supports_astc: bool,
    srgb: bool,
) -> SvtTargetFormat {
    match (supports_bc, supports_astc, srgb) {
        (true, _, true) => SvtTargetFormat::Bc7Srgb,
        (true, _, false) => SvtTargetFormat::Bc7Unorm,
        (false, true, true) => SvtTargetFormat::Astc4x4Srgb,
        (false, true, false) => SvtTargetFormat::Astc4x4Unorm,
        (false, false, true) => SvtTargetFormat::Rgba8Srgb,
        (false, false, false) => SvtTargetFormat::Rgba8Unorm,
    }
}

/// Structural error returned when building, parsing, or slicing tiled SVT KTX2 pyramids.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SvtPyramidError {
    InvalidVirtualDimensions,
    InvalidTileSize,
    InvalidUdimGrid,
    InvalidMipCount,
    InvalidBasePayloadLength,
    MissingMetadataKey,
    MalformedMetadata,
    Ktx2(Ktx2Error),
    UnsupportedFormat,
    MipOutOfRange,
    TileOutOfRange,
    OutputBufferTooSmall,
    DownsampleFailed,
}

impl core::fmt::Display for SvtPyramidError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "SVT KTX2 pyramid error: {self:?}")
    }
}

impl std::error::Error for SvtPyramidError {}

impl From<Ktx2Error> for SvtPyramidError {
    fn from(value: Ktx2Error) -> Self {
        Self::Ktx2(value)
    }
}

/// Canonical virtual texture pyramid descriptor stored in KTX2 key-value metadata.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SvtPyramidSpec {
    pub virtual_width: u32,
    pub virtual_height: u32,
    pub tile_size: u32,
    pub udim_cols: u16,
    pub udim_rows: u16,
    pub mip_count: u8,
    pub color_space: Ktx2ColorSpace,
}

impl SvtPyramidSpec {
    pub fn new(
        virtual_width: u32,
        virtual_height: u32,
        tile_size: u32,
        udim_cols: u16,
        udim_rows: u16,
        color_space: Ktx2ColorSpace,
    ) -> Result<Self, SvtPyramidError> {
        let max_dim = virtual_width.max(virtual_height);
        let mip_count = if max_dim == 0 {
            0
        } else {
            (32 - max_dim.leading_zeros()) as u8
        };
        let spec = Self {
            virtual_width,
            virtual_height,
            tile_size,
            udim_cols,
            udim_rows,
            mip_count,
            color_space,
        };
        spec.validate()?;
        Ok(spec)
    }

    pub fn validate(&self) -> Result<(), SvtPyramidError> {
        if self.virtual_width == 0
            || self.virtual_height == 0
            || self.virtual_width > SVT_MAX_VIRTUAL_DIM
            || self.virtual_height > SVT_MAX_VIRTUAL_DIM
        {
            return Err(SvtPyramidError::InvalidVirtualDimensions);
        }
        if !matches!(self.tile_size, 64 | 128 | 256) {
            return Err(SvtPyramidError::InvalidTileSize);
        }
        if self.udim_cols == 0 || self.udim_rows == 0 {
            return Err(SvtPyramidError::InvalidUdimGrid);
        }
        let max_dim = self.virtual_width.max(self.virtual_height);
        let max_mips = (32 - max_dim.leading_zeros()) as u8;
        if self.mip_count == 0 || self.mip_count > max_mips {
            return Err(SvtPyramidError::InvalidMipCount);
        }
        Ok(())
    }

    pub fn mip_dimensions(&self, mip: u8) -> (u32, u32) {
        let shift = u32::from(mip).min(31);
        (
            (self.virtual_width >> shift).max(1),
            (self.virtual_height >> shift).max(1),
        )
    }

    pub fn tiles_at_mip(&self, mip: u8) -> (u32, u32) {
        let (w, h) = self.mip_dimensions(mip);
        (
            w.div_ceil(self.tile_size).max(1),
            h.div_ceil(self.tile_size).max(1),
        )
    }

    /// Power-of-two padded GPU indirection texture base dimensions `(width, height, mip_levels)`.
    pub fn indirection_base_dimensions(&self) -> (u32, u32, u8) {
        let (base_tx, base_ty) = self.tiles_at_mip(0);
        let ind_w = base_tx.max(1).next_power_of_two();
        let ind_h = base_ty.max(1).next_power_of_two();
        let max_dim = ind_w.max(ind_h);
        let levels = (max_dim.ilog2() + 1).min(u32::from(self.mip_count)) as u8;
        (ind_w, ind_h, levels)
    }

    /// Coarse mip level whose entire extent fits inside a single tile (always pinned resident).
    pub fn coarse_tail_mip(&self) -> u8 {
        for m in 0..self.mip_count {
            let (tx, ty) = self.tiles_at_mip(m);
            if tx == 1 && ty == 1 {
                return m;
            }
        }
        self.mip_count.saturating_sub(1)
    }

    pub fn total_virtual_tiles(&self) -> u64 {
        let mut total = 0u64;
        for m in 0..self.mip_count {
            let (tx, ty) = self.tiles_at_mip(m);
            total = total.saturating_add(u64::from(tx) * u64::from(ty));
        }
        total
    }

    pub fn udim_tile_index(&self, u: f32, v: f32) -> u16 {
        let col = (u.floor().max(0.0) as u16).min(self.udim_cols.saturating_sub(1));
        let row = (v.floor().max(0.0) as u16).min(self.udim_rows.saturating_sub(1));
        row.saturating_mul(self.udim_cols).saturating_add(col)
    }
}

/// Maps a KTX2 `vkFormat` to `(Ktx2ColorSpace, Option<CompressedBlockFormat>)` for SVT pyramids.
pub const fn svt_vk_format_info(
    vk_format: u32,
) -> Result<(Ktx2ColorSpace, Option<CompressedBlockFormat>), SvtPyramidError> {
    match vk_format {
        VK_FORMAT_R8G8B8A8_SRGB => Ok((Ktx2ColorSpace::Srgb, None)),
        VK_FORMAT_R8G8B8A8_UNORM => Ok((Ktx2ColorSpace::Linear, None)),
        131 | 133 => Ok((Ktx2ColorSpace::Linear, Some(CompressedBlockFormat::Bc1Rgba))),
        132 | 134 => Ok((Ktx2ColorSpace::Srgb, Some(CompressedBlockFormat::Bc1Rgba))),
        VK_FORMAT_BC3_UNORM_BLOCK => {
            Ok((Ktx2ColorSpace::Linear, Some(CompressedBlockFormat::Bc3Rgba)))
        }
        VK_FORMAT_BC3_SRGB_BLOCK => {
            Ok((Ktx2ColorSpace::Srgb, Some(CompressedBlockFormat::Bc3Rgba)))
        }
        VK_FORMAT_BC7_UNORM_BLOCK => {
            Ok((Ktx2ColorSpace::Linear, Some(CompressedBlockFormat::Bc7Rgba)))
        }
        VK_FORMAT_BC7_SRGB_BLOCK => {
            Ok((Ktx2ColorSpace::Srgb, Some(CompressedBlockFormat::Bc7Rgba)))
        }
        147 | 151 | VK_FORMAT_ETC2_R8G8B8A8_UNORM_BLOCK => {
            Ok((Ktx2ColorSpace::Linear, Some(CompressedBlockFormat::Etc2Rgba)))
        }
        148 | 152 | VK_FORMAT_ETC2_R8G8B8A8_SRGB_BLOCK => {
            Ok((Ktx2ColorSpace::Srgb, Some(CompressedBlockFormat::Etc2Rgba)))
        }
        VK_FORMAT_ASTC_4X4_UNORM_BLOCK => {
            Ok((Ktx2ColorSpace::Linear, Some(CompressedBlockFormat::Astc4x4)))
        }
        VK_FORMAT_ASTC_4X4_SRGB_BLOCK => {
            Ok((Ktx2ColorSpace::Srgb, Some(CompressedBlockFormat::Astc4x4)))
        }
        _ => Err(SvtPyramidError::UnsupportedFormat),
    }
}

/// Returns the canonical Vulkan `vkFormat` for a compressed 4x4 block format and color space.
pub const fn svt_vk_format_for_compressed(
    block_format: CompressedBlockFormat,
    color_space: Ktx2ColorSpace,
) -> u32 {
    let srgb = matches!(color_space, Ktx2ColorSpace::Srgb);
    match (block_format, srgb) {
        (CompressedBlockFormat::Bc1Rgba, true) => VK_FORMAT_BC1_RGBA_SRGB_BLOCK,
        (CompressedBlockFormat::Bc1Rgba, false) => VK_FORMAT_BC1_RGBA_UNORM_BLOCK,
        (CompressedBlockFormat::Bc3Rgba, true) => VK_FORMAT_BC3_SRGB_BLOCK,
        (CompressedBlockFormat::Bc3Rgba, false) => VK_FORMAT_BC3_UNORM_BLOCK,
        (CompressedBlockFormat::Bc7Rgba, true) => VK_FORMAT_BC7_SRGB_BLOCK,
        (CompressedBlockFormat::Bc7Rgba, false) => VK_FORMAT_BC7_UNORM_BLOCK,
        (CompressedBlockFormat::Etc2Rgba, true) => VK_FORMAT_ETC2_R8G8B8A8_SRGB_BLOCK,
        (CompressedBlockFormat::Etc2Rgba, false) => VK_FORMAT_ETC2_R8G8B8A8_UNORM_BLOCK,
        (CompressedBlockFormat::Astc4x4, true) => VK_FORMAT_ASTC_4X4_SRGB_BLOCK,
        (CompressedBlockFormat::Astc4x4, false) => VK_FORMAT_ASTC_4X4_UNORM_BLOCK,
    }
}

#[path = "svt_pyramid_encode.rs"]
mod encode;
pub use encode::{
    build_svt_ktx2_compressed_from_mips, build_svt_ktx2_from_mips, build_svt_ktx2_from_rgba8,
};

/// Parse KTX2 key-value metadata to extract and validate `(SvtPyramidSpec, Option<CompressedBlockFormat>, Ktx2Document)`.
pub(super) fn parse_svt_ktx2_doc(
    bytes: &[u8],
) -> Result<(SvtPyramidSpec, Option<CompressedBlockFormat>, Ktx2Document<'_>), SvtPyramidError> {
    let doc = Ktx2Document::parse(bytes)?;
    if doc.pixel_depth != 0 || doc.layer_count_field != 0 || doc.face_count != 1 {
        return Err(SvtPyramidError::UnsupportedFormat);
    }
    match doc.supercompression_scheme {
        0 => {}
        #[cfg(not(target_arch = "wasm32"))]
        2 => {
            // Require genuine Zstd frame magic on level 0 so malformed headers fail closed.
            let Some(l0) = doc.level(0) else {
                return Err(SvtPyramidError::UnsupportedFormat);
            };
            if l0.bytes.len() < 4 || l0.bytes[0..4] != [0x28, 0xB5, 0x2F, 0xFD] {
                return Err(SvtPyramidError::UnsupportedFormat);
            }
        }
        _ => return Err(SvtPyramidError::UnsupportedFormat),
    }
    let (color_space, block_format) = svt_vk_format_info(doc.vk_format)?;
    let kvd = doc.key_value_data();
    let (mut tile_size, mut virtual_width, mut virtual_height) = (None, None, None);
    let (mut udim_cols, mut udim_rows) = (None, None);
    let mut cursor = 0usize;
    while cursor < kvd.len() {
        let len_end = cursor.checked_add(4).ok_or(SvtPyramidError::MalformedMetadata)?;
        if len_end > kvd.len() {
            return Err(SvtPyramidError::MalformedMetadata);
        }
        let kv_len = u32::from_le_bytes(kvd[cursor..len_end].try_into().unwrap()) as usize;
        cursor = len_end;
        let kv_end = cursor.checked_add(kv_len).ok_or(SvtPyramidError::MalformedMetadata)?;
        if kv_len == 0 || kv_end > kvd.len() {
            return Err(SvtPyramidError::MalformedMetadata);
        }
        let kv = &kvd[cursor..kv_end];
        let nul = kv.iter().position(|&b| b == 0).ok_or(SvtPyramidError::MalformedMetadata)?;
        let key = core::str::from_utf8(&kv[..nul]).map_err(|_| SvtPyramidError::MalformedMetadata)?;
        let val_raw = &kv[nul + 1..];
        let val = core::str::from_utf8(val_raw.strip_suffix(&[0]).unwrap_or(val_raw))
            .map_err(|_| SvtPyramidError::MalformedMetadata)?;
        fn set_once<T: core::str::FromStr>(slot: &mut Option<T>, val: &str) -> Result<(), SvtPyramidError> {
            if slot.is_some() {
                return Err(SvtPyramidError::MalformedMetadata);
            }
            *slot = Some(val.parse().map_err(|_| SvtPyramidError::MalformedMetadata)?);
            Ok(())
        }
        match key {
            SVT_KVD_TILE_SIZE => set_once(&mut tile_size, val)?,
            SVT_KVD_VIRTUAL_WIDTH => set_once(&mut virtual_width, val)?,
            SVT_KVD_VIRTUAL_HEIGHT => set_once(&mut virtual_height, val)?,
            SVT_KVD_UDIM_COLS => set_once(&mut udim_cols, val)?,
            SVT_KVD_UDIM_ROWS => set_once(&mut udim_rows, val)?,
            _ => {}
        }
        cursor = kv_end.checked_add(3).map(|v| v & !3).ok_or(SvtPyramidError::MalformedMetadata)?;
    }

    let spec = SvtPyramidSpec {
        virtual_width: virtual_width.ok_or(SvtPyramidError::MissingMetadataKey)?,
        virtual_height: virtual_height.ok_or(SvtPyramidError::MissingMetadataKey)?,
        tile_size: tile_size.ok_or(SvtPyramidError::MissingMetadataKey)?,
        udim_cols: udim_cols.ok_or(SvtPyramidError::MissingMetadataKey)?,
        udim_rows: udim_rows.ok_or(SvtPyramidError::MissingMetadataKey)?,
        mip_count: doc.level_count() as u8,
        color_space,
    };
    if doc.pixel_width != spec.virtual_width || doc.pixel_height != spec.virtual_height {
        return Err(SvtPyramidError::InvalidVirtualDimensions);
    }
    spec.validate()?;
    Ok((spec, block_format, doc))
}

pub fn parse_svt_ktx2_spec(bytes: &[u8]) -> Result<SvtPyramidSpec, SvtPyramidError> {
    parse_svt_ktx2_doc(bytes).map(|(spec, _, _)| spec)
}

/// Returns `Ok(Some(block_format))` for compressed BC7/ASTC/BC3/BC1/ETC2 SVT pyramids, or `Ok(None)` for RGBA8.
pub fn inspect_svt_ktx2_block_format(
    bytes: &[u8],
) -> Result<Option<CompressedBlockFormat>, SvtPyramidError> {
    parse_svt_ktx2_doc(bytes).map(|(_, block_format, _)| block_format)
}

#[path = "svt_pyramid_slice.rs"]
mod slice;
pub use slice::{
    slice_svt_ktx2_global_tile_with_gutter_blocks, slice_svt_ktx2_global_tile_with_gutter_rgba8,
    slice_svt_ktx2_tile_rgba8, slice_svt_ktx2_tile_with_gutter_rgba8,
};

#[cfg(test)]
#[path = "svt_pyramid_tests.rs"]
mod tests;
