// Copyright (c) 2026 Timothy Charles Holborn. Licensed under CC BY-NC-ND 4.0

//! KTX2 SVT pyramid container encoding (RGBA8 and 4x4 block-compressed BC7/ASTC/BC3/BC1/ETC2).

use super::super::cpu_mips::{downsample_rgba8_level_into, CpuTextureMipSemantic};
use super::super::ktx2::{Ktx2ColorSpace, KTX2_IDENTIFIER};
use super::super::ktx2_rgba8::{VK_FORMAT_R8G8B8A8_SRGB, VK_FORMAT_R8G8B8A8_UNORM};
use super::super::transcode::CompressedBlockFormat;
use super::{
    svt_vk_format_for_compressed, SvtPyramidError, SvtPyramidSpec, SVT_KVD_TILE_SIZE,
    SVT_KVD_UDIM_COLS, SVT_KVD_UDIM_ROWS, SVT_KVD_VIRTUAL_HEIGHT, SVT_KVD_VIRTUAL_WIDTH,
};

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

fn build_compressed_4x4_dfd(block_format: CompressedBlockFormat, srgb: bool) -> [u8; 44] {
    let mut dfd = [0u8; 44];
    let block_bytes = block_format.bytes_per_block() as u32;
    let color_model = match block_format {
        CompressedBlockFormat::Bc1Rgba => 128u32,
        CompressedBlockFormat::Bc3Rgba => 130u32,
        CompressedBlockFormat::Bc7Rgba => 134u32,
        CompressedBlockFormat::Etc2Rgba => 161u32,
        CompressedBlockFormat::Astc4x4 => 162u32,
    };
    let transfer = if srgb { 2u32 } else { 1u32 };
    dfd[0..4].copy_from_slice(&44u32.to_le_bytes());
    dfd[8..12].copy_from_slice(&(2u32 | (40u32 << 16)).to_le_bytes());
    dfd[12..16].copy_from_slice(&(color_model | (1u32 << 8) | (transfer << 16)).to_le_bytes());
    dfd[16..20].copy_from_slice(&[3, 3, 0, 0]);
    dfd[20..24].copy_from_slice(&block_bytes.to_le_bytes());
    let bit_len = (block_bytes * 8 - 1) & 0xFF;
    dfd[28..32].copy_from_slice(&(bit_len << 16).to_le_bytes());
    dfd[40..44].copy_from_slice(&u32::MAX.to_le_bytes());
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

fn assemble_svt_ktx2_container(
    spec: &SvtPyramidSpec,
    vk_format: u32,
    dfd: &[u8],
    level_align: usize,
    mip_levels: &[&[u8]],
) -> Vec<u8> {
    let kvd = encode_kvd(spec);
    let level_count = mip_levels.len();
    let header_len = 80usize;
    let level_index_len = level_count * 24;
    let dfd_offset = header_len + level_index_len;
    let kvd_offset = dfd_offset + dfd.len();
    let align_mask = level_align.max(4) - 1;
    let data_start = (kvd_offset + kvd.len() + align_mask) & !align_mask;

    let mut offsets = vec![0u64; level_count];
    let mut cursor = data_start;
    for mip in (0..level_count).rev() {
        cursor = (cursor + align_mask) & !align_mask;
        offsets[mip] = cursor as u64;
        cursor += mip_levels[mip].len();
    }

    let mut out = vec![0u8; cursor];
    out[0..12].copy_from_slice(&KTX2_IDENTIFIER);
    out[12..16].copy_from_slice(&vk_format.to_le_bytes());
    out[16..20].copy_from_slice(&1u32.to_le_bytes());
    out[20..24].copy_from_slice(&spec.virtual_width.to_le_bytes());
    out[24..28].copy_from_slice(&spec.virtual_height.to_le_bytes());
    out[36..40].copy_from_slice(&1u32.to_le_bytes());
    out[40..44].copy_from_slice(&(level_count as u32).to_le_bytes());
    out[48..52].copy_from_slice(&(dfd_offset as u32).to_le_bytes());
    out[52..56].copy_from_slice(&(dfd.len() as u32).to_le_bytes());
    out[56..60].copy_from_slice(&(kvd_offset as u32).to_le_bytes());
    out[60..64].copy_from_slice(&(kvd.len() as u32).to_le_bytes());

    for mip in 0..level_count {
        let entry = header_len + mip * 24;
        let len = mip_levels[mip].len() as u64;
        out[entry..entry + 8].copy_from_slice(&offsets[mip].to_le_bytes());
        out[entry + 8..entry + 16].copy_from_slice(&len.to_le_bytes());
        out[entry + 16..entry + 24].copy_from_slice(&len.to_le_bytes());
    }
    out[dfd_offset..dfd_offset + dfd.len()].copy_from_slice(dfd);
    out[kvd_offset..kvd_offset + kvd.len()].copy_from_slice(&kvd);
    for mip in (0..level_count).rev() {
        let start = offsets[mip] as usize;
        out[start..start + mip_levels[mip].len()].copy_from_slice(mip_levels[mip]);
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
    Ok(assemble_svt_ktx2_container(spec, vk_format, &dfd, 4, mip_levels))
}

/// Build a canonical compressed KTX2 SVT pyramid carrying `qualia.svt.*` metadata and explicit
/// 4x4 block-compressed mip slices (BC7, ASTC 4x4, BC3, BC1, or ETC2).
pub fn build_svt_ktx2_compressed_from_mips(
    spec: &SvtPyramidSpec,
    block_format: CompressedBlockFormat,
    mip_levels: &[&[u8]],
) -> Result<Vec<u8>, SvtPyramidError> {
    spec.validate()?;
    if mip_levels.len() != usize::from(spec.mip_count) {
        return Err(SvtPyramidError::InvalidMipCount);
    }
    let bpb = block_format.bytes_per_block();
    for (mip, bytes) in mip_levels.iter().enumerate() {
        let (w, h) = spec.mip_dimensions(mip as u8);
        let expected = (w.div_ceil(4) as usize)
            .checked_mul(h.div_ceil(4) as usize)
            .and_then(|n| n.checked_mul(bpb))
            .ok_or(SvtPyramidError::InvalidVirtualDimensions)?;
        if bytes.len() != expected {
            return Err(SvtPyramidError::InvalidBasePayloadLength);
        }
    }
    let srgb = spec.color_space == Ktx2ColorSpace::Srgb;
    let vk_format = svt_vk_format_for_compressed(block_format, spec.color_space);
    let dfd = build_compressed_4x4_dfd(block_format, srgb);
    Ok(assemble_svt_ktx2_container(
        spec,
        vk_format,
        &dfd,
        bpb.max(4),
        mip_levels,
    ))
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
