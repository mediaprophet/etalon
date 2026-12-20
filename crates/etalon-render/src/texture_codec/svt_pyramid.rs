//! Tiled Sparse Virtual Texture (SVT) KTX2 pyramid specification, builder, and single-tile slicer.
//!
//! Copyright (c) 2026 Timothy Charles Holborn — CC BY-NC-ND 4.0.

use super::cpu_mips::{downsample_rgba8_level_into, CpuTextureMipSemantic};
use super::ktx2::{Ktx2ColorSpace, Ktx2Document, Ktx2Error, KTX2_IDENTIFIER};
use super::ktx2_rgba8::{VK_FORMAT_R8G8B8A8_SRGB, VK_FORMAT_R8G8B8A8_UNORM};

pub const SVT_MAX_VIRTUAL_DIM: u32 = 16_384;
pub const SVT_KVD_TILE_SIZE: &str = "qualia.svt.tile_size";
pub const SVT_KVD_VIRTUAL_WIDTH: &str = "qualia.svt.virtual_width";
pub const SVT_KVD_VIRTUAL_HEIGHT: &str = "qualia.svt.virtual_height";
pub const SVT_KVD_UDIM_COLS: &str = "qualia.svt.udim_cols";
pub const SVT_KVD_UDIM_ROWS: &str = "qualia.svt.udim_rows";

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
/// Uncompressed RGBA8 KTX2 pyramids slice directly on CPU without linking BasisU; callers with
/// external UASTC transcoders use this policy to choose the target compressed or RGBA8 format.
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
    /// Padding to `next_power_of_two()` guarantees `(ind_w >> m).max(1) >= tiles_at_mip(m).0`
    /// across all mip levels for arbitrary NPOT virtual textures (e.g. `384x128` with `tile=128`).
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

fn build_rgba8_dfd(srgb: bool) -> [u8; 92] {
    let mut dfd = [0u8; 92];
    dfd[0..4].copy_from_slice(&92u32.to_le_bytes());
    dfd[8..12].copy_from_slice(&(2u32 | (88u32 << 16)).to_le_bytes());
    let transfer = if srgb { 2u32 } else { 1u32 };
    dfd[12..16].copy_from_slice(&(1u32 | (1u32 << 8) | (transfer << 16)).to_le_bytes());
    dfd[20..24].copy_from_slice(&4u32.to_le_bytes());
    for (i, ch) in [0u32, 1, 2, 15].iter().enumerate() {
        let off = 28 + i * 16;
        let sample_word = ((i as u32) * 8) | (7u32 << 16) | (*ch << 24);
        dfd[off..off + 4].copy_from_slice(&sample_word.to_le_bytes());
        dfd[off + 12..off + 16].copy_from_slice(&255u32.to_le_bytes());
    }
    dfd
}

fn encode_kvd(spec: &SvtPyramidSpec) -> Vec<u8> {
    let pairs = [
        (SVT_KVD_TILE_SIZE, spec.tile_size.to_string()),
        (SVT_KVD_UDIM_COLS, spec.udim_cols.to_string()),
        (SVT_KVD_UDIM_ROWS, spec.udim_rows.to_string()),
        (SVT_KVD_VIRTUAL_HEIGHT, spec.virtual_height.to_string()),
        (SVT_KVD_VIRTUAL_WIDTH, spec.virtual_width.to_string()),
    ];
    let mut out = Vec::new();
    for (k, v) in pairs {
        let payload_len = k.len() + 1 + v.len() + 1;
        out.extend_from_slice(&(payload_len as u32).to_le_bytes());
        out.extend_from_slice(k.as_bytes());
        out.push(0);
        out.extend_from_slice(v.as_bytes());
        out.push(0);
        while out.len() % 4 != 0 {
            out.push(0);
        }
    }
    out
}

/// Build a canonical KTX2 container carrying `qualia.svt.*` key-value metadata and explicit RGBA8 mip slices.
pub fn build_svt_ktx2_from_mips(
    spec: &SvtPyramidSpec,
    mip_levels: &[&[u8]],
) -> Result<Vec<u8>, SvtPyramidError> {
    spec.validate()?;
    if mip_levels.len() != usize::from(spec.mip_count) {
        return Err(SvtPyramidError::InvalidMipCount);
    }
    for (mip, bytes) in mip_levels.iter().enumerate() {
        let (w, h) = spec.mip_dimensions(mip as u8);
        let expected = (w as usize)
            .checked_mul(h as usize)
            .and_then(|p| p.checked_mul(4))
            .ok_or(SvtPyramidError::InvalidVirtualDimensions)?;
        if bytes.len() != expected {
            return Err(SvtPyramidError::InvalidBasePayloadLength);
        }
    }

    let srgb = spec.color_space == Ktx2ColorSpace::Srgb;
    let vk_format = if srgb {
        VK_FORMAT_R8G8B8A8_SRGB
    } else {
        VK_FORMAT_R8G8B8A8_UNORM
    };
    let dfd = build_rgba8_dfd(srgb);
    let kvd = encode_kvd(spec);

    let level_count = mip_levels.len();
    let header_len = 80usize;
    let level_index_len = level_count * 24;
    let dfd_offset = header_len + level_index_len;
    let kvd_offset = dfd_offset + dfd.len();
    let data_start = (kvd_offset + kvd.len() + 3) & !3;

    // KTX2 stores levels coarsest-to-finest in the file body while indexing 0..level_count finest-to-coarsest.
    let mut offsets = vec![0u64; level_count];
    let mut cursor = data_start;
    for mip in (0..level_count).rev() {
        cursor = (cursor + 3) & !3;
        offsets[mip] = cursor as u64;
        cursor += mip_levels[mip].len();
    }

    let mut out = vec![0u8; cursor];
    out[0..12].copy_from_slice(&KTX2_IDENTIFIER);
    out[12..16].copy_from_slice(&vk_format.to_le_bytes());
    out[16..20].copy_from_slice(&1u32.to_le_bytes()); // typeSize
    out[20..24].copy_from_slice(&spec.virtual_width.to_le_bytes());
    out[24..28].copy_from_slice(&spec.virtual_height.to_le_bytes());
    out[28..32].copy_from_slice(&0u32.to_le_bytes()); // pixelDepth
    out[32..36].copy_from_slice(&0u32.to_le_bytes()); // layerCount
    out[36..40].copy_from_slice(&1u32.to_le_bytes()); // faceCount
    out[40..44].copy_from_slice(&(level_count as u32).to_le_bytes());
    out[44..48].copy_from_slice(&0u32.to_le_bytes()); // supercompressionScheme = None
    out[48..52].copy_from_slice(&(dfd_offset as u32).to_le_bytes());
    out[52..56].copy_from_slice(&(dfd.len() as u32).to_le_bytes());
    out[56..60].copy_from_slice(&(kvd_offset as u32).to_le_bytes());
    out[60..64].copy_from_slice(&(kvd.len() as u32).to_le_bytes());
    // sgdByteOffset / sgdByteLength remain 0.

    for mip in 0..level_count {
        let entry = header_len + mip * 24;
        let len = mip_levels[mip].len() as u64;
        out[entry..entry + 8].copy_from_slice(&offsets[mip].to_le_bytes());
        out[entry + 8..entry + 16].copy_from_slice(&len.to_le_bytes());
        out[entry + 16..entry + 24].copy_from_slice(&len.to_le_bytes());
    }
    out[dfd_offset..dfd_offset + dfd.len()].copy_from_slice(&dfd);
    out[kvd_offset..kvd_offset + kvd.len()].copy_from_slice(&kvd);
    for mip in (0..level_count).rev() {
        let start = offsets[mip] as usize;
        out[start..start + mip_levels[mip].len()].copy_from_slice(mip_levels[mip]);
    }
    Ok(out)
}

/// Build a full-mip tiled SVT KTX2 pyramid directly from a base-level RGBA8 image.
pub fn build_svt_ktx2_from_rgba8(
    spec: &SvtPyramidSpec,
    base_rgba8: &[u8],
) -> Result<Vec<u8>, SvtPyramidError> {
    spec.validate()?;
    let expected = (spec.virtual_width as usize)
        .checked_mul(spec.virtual_height as usize)
        .and_then(|p| p.checked_mul(4))
        .ok_or(SvtPyramidError::InvalidVirtualDimensions)?;
    if base_rgba8.len() != expected {
        return Err(SvtPyramidError::InvalidBasePayloadLength);
    }

    let semantic = match spec.color_space {
        Ktx2ColorSpace::Srgb => CpuTextureMipSemantic::Color,
        Ktx2ColorSpace::Linear | Ktx2ColorSpace::Unknown => CpuTextureMipSemantic::LinearData,
    };
    let mut owned_mips: Vec<Vec<u8>> = Vec::with_capacity(usize::from(spec.mip_count));
    owned_mips.push(base_rgba8.to_vec());
    for mip in 1..spec.mip_count {
        let (pw, ph) = spec.mip_dimensions(mip - 1);
        let (cw, ch) = spec.mip_dimensions(mip);
        let mut next = vec![0u8; (cw as usize) * (ch as usize) * 4];
        downsample_rgba8_level_into(&owned_mips[(mip - 1) as usize], pw, ph, semantic, &mut next)
            .map_err(|_| SvtPyramidError::DownsampleFailed)?;
        owned_mips.push(next);
    }
    let refs: Vec<&[u8]> = owned_mips.iter().map(Vec::as_slice).collect();
    build_svt_ktx2_from_mips(spec, &refs)
}

/// Parse KTX2 key-value metadata to extract and validate an `SvtPyramidSpec`.
fn parse_svt_ktx2_doc(bytes: &[u8]) -> Result<(SvtPyramidSpec, Ktx2Document<'_>), SvtPyramidError> {
    let doc = Ktx2Document::parse(bytes)?;
    if doc.supercompression_scheme != 0
        || doc.pixel_depth != 0
        || doc.layer_count_field != 0
        || doc.face_count != 1
    {
        return Err(SvtPyramidError::UnsupportedFormat);
    }
    let color_space = match doc.vk_format {
        VK_FORMAT_R8G8B8A8_SRGB => Ktx2ColorSpace::Srgb,
        VK_FORMAT_R8G8B8A8_UNORM => Ktx2ColorSpace::Linear,
        _ => return Err(SvtPyramidError::UnsupportedFormat),
    };
    let kvd = doc.key_value_data();
    let (mut tile_size, mut virtual_width, mut virtual_height) = (None, None, None);
    let (mut udim_cols, mut udim_rows) = (None, None);
    let mut cursor = 0usize;
    while cursor < kvd.len() {
        let len_end = cursor
            .checked_add(4)
            .ok_or(SvtPyramidError::MalformedMetadata)?;
        if len_end > kvd.len() {
            return Err(SvtPyramidError::MalformedMetadata);
        }
        let kv_len = u32::from_le_bytes(kvd[cursor..len_end].try_into().unwrap()) as usize;
        cursor = len_end;
        let kv_end = cursor
            .checked_add(kv_len)
            .ok_or(SvtPyramidError::MalformedMetadata)?;
        if kv_len == 0 || kv_end > kvd.len() {
            return Err(SvtPyramidError::MalformedMetadata);
        }
        let kv = &kvd[cursor..kv_end];
        let nul = kv
            .iter()
            .position(|&b| b == 0)
            .ok_or(SvtPyramidError::MalformedMetadata)?;
        let key =
            core::str::from_utf8(&kv[..nul]).map_err(|_| SvtPyramidError::MalformedMetadata)?;
        let val_raw = &kv[nul + 1..];
        let val = core::str::from_utf8(val_raw.strip_suffix(&[0]).unwrap_or(val_raw))
            .map_err(|_| SvtPyramidError::MalformedMetadata)?;
        fn set_once<T: core::str::FromStr>(
            slot: &mut Option<T>,
            val: &str,
        ) -> Result<(), SvtPyramidError> {
            if slot.is_some() {
                return Err(SvtPyramidError::MalformedMetadata);
            }
            *slot = Some(
                val.parse()
                    .map_err(|_| SvtPyramidError::MalformedMetadata)?,
            );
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
        cursor = kv_end
            .checked_add(3)
            .map(|v| v & !3)
            .ok_or(SvtPyramidError::MalformedMetadata)?;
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
    Ok((spec, doc))
}

pub fn parse_svt_ktx2_spec(bytes: &[u8]) -> Result<SvtPyramidSpec, SvtPyramidError> {
    parse_svt_ktx2_doc(bytes).map(|(spec, _)| spec)
}

#[path = "svt_pyramid_slice.rs"]
mod slice;
pub use slice::{
    slice_svt_ktx2_global_tile_with_gutter_rgba8, slice_svt_ktx2_tile_rgba8,
    slice_svt_ktx2_tile_with_gutter_rgba8,
};

#[cfg(test)]
#[path = "svt_pyramid_tests.rs"]
mod tests;
