// Copyright (c) 2026 Timothy Charles Holborn. Licensed under CC BY-NC-ND 4.0
//! Pure-Rust Basis Universal (UASTC / ETC1S) KTX2 transcoder and bounded Zstandard (`ruzstd`)
//! supercompression decoder shared identically across native and `wasm32-unknown-unknown`.

use super::super::ktx2::{Ktx2ColorSpace, Ktx2Document, Ktx2Supercompression};
use super::{
    CompressedBlockFormat, TranscodeError, TranscodeTargetFormat, TranscodedTextureInfo,
};

/// Returns `true` when `document` carries a Basis Universal payload (`vk_format == 0` UASTC LDR
/// or `Ktx2Supercompression::BasisLz` ETC1S).
#[inline]
pub const fn is_basis_universal_ktx2(document: &Ktx2Document<'_>) -> bool {
    document.vk_format == 0
        || matches!(document.supercompression(), Ktx2Supercompression::BasisLz)
}

/// Decompresses a Zstandard frame into `out`, enforcing exact length parity and rejecting
/// zip-bomb streams that produce more than `out.len()` bytes or truncated streams that produce
/// fewer bytes. Runs identically on native and `wasm32-unknown-unknown` via pure-Rust `ruzstd`.
pub fn decompress_zstd_into(compressed: &[u8], out: &mut [u8]) -> Result<usize, TranscodeError> {
    use ruzstd::io::Read as _;

    if compressed.is_empty() || out.is_empty() {
        return Err(TranscodeError::DecompressionFailed);
    }
    let mut decoder = ruzstd::decoding::StreamingDecoder::new(compressed)
        .map_err(|_| TranscodeError::DecompressionFailed)?;
    let mut total = 0usize;
    while total < out.len() {
        match decoder.read(&mut out[total..]) {
            Ok(0) => break,
            Ok(n) => total += n,
            Err(_) => return Err(TranscodeError::DecompressionFailed),
        }
    }
    if total != out.len() {
        return Err(TranscodeError::DecompressionFailed);
    }
    let mut extra = [0u8; 1];
    match decoder.read(&mut extra) {
        Ok(0) => Ok(total),
        _ => Err(TranscodeError::DecompressionFailed),
    }
}

/// Decompresses a Zstandard frame into a bounded `Vec<u8>` of exact `expected_len` bytes,
/// capping allocations against untrusted headers (`expected_len <= max_cap`) and growing
/// incrementally so a malformed tiny payload cannot trigger an upfront multi-gigabyte allocation.
pub fn decompress_zstd_exact(
    compressed: &[u8],
    expected_len: usize,
    max_cap: usize,
) -> Result<Vec<u8>, TranscodeError> {
    use ruzstd::io::Read as _;

    if compressed.is_empty() || expected_len == 0 || expected_len > max_cap {
        return Err(TranscodeError::DecompressionFailed);
    }
    let mut decoder = ruzstd::decoding::StreamingDecoder::new(compressed)
        .map_err(|_| TranscodeError::DecompressionFailed)?;
    const INITIAL_CHUNK: usize = 64 * 1024;
    let mut out: Vec<u8> = Vec::new();
    let mut total = 0usize;
    loop {
        if total == out.len() {
            if total == expected_len {
                let mut extra = [0u8; 1];
                match decoder.read(&mut extra) {
                    Ok(0) => break,
                    _ => return Err(TranscodeError::DecompressionFailed),
                }
            }
            let next_len = expected_len.min(INITIAL_CHUNK.max(total.saturating_mul(2)));
            out.try_reserve_exact(next_len - out.len())
                .map_err(|_| TranscodeError::DecompressionFailed)?;
            out.resize(next_len, 0);
        }
        match decoder.read(&mut out[total..]) {
            Ok(0) => break,
            Ok(n) => total += n,
            Err(_) => return Err(TranscodeError::DecompressionFailed),
        }
    }
    if total != expected_len {
        return Err(TranscodeError::DecompressionFailed);
    }
    out.truncate(total);
    Ok(out)
}

/// Maps `TranscodeTargetFormat` to the corresponding `basisu::TargetFormat`.
#[inline]
pub const fn basis_target_for_transcode(target: TranscodeTargetFormat) -> basisu::TargetFormat {
    match target {
        TranscodeTargetFormat::Rgba8 => basisu::TargetFormat::Rgba32,
        TranscodeTargetFormat::PassthroughCompressed(CompressedBlockFormat::Bc1Rgba) => {
            basisu::TargetFormat::Bc1Rgb
        }
        TranscodeTargetFormat::PassthroughCompressed(CompressedBlockFormat::Bc3Rgba) => {
            basisu::TargetFormat::Bc3Rgba
        }
        TranscodeTargetFormat::PassthroughCompressed(CompressedBlockFormat::Bc7Rgba) => {
            basisu::TargetFormat::Bc7Rgba
        }
        TranscodeTargetFormat::PassthroughCompressed(CompressedBlockFormat::Etc2Rgba) => {
            basisu::TargetFormat::Etc2Rgba
        }
        TranscodeTargetFormat::PassthroughCompressed(CompressedBlockFormat::Astc4x4) => {
            basisu::TargetFormat::Astc4x4Rgba
        }
    }
}

/// Transcodes mip `level` of a Basis Universal KTX2 container (UASTC LDR uncompressed/Zstd or
/// ETC1S BasisLZ) into caller-provided `output`.
pub fn transcode_basis_ktx2_level_into(
    bytes: &[u8],
    level: u32,
    target: TranscodeTargetFormat,
    output: &mut [u8],
) -> Result<TranscodedTextureInfo, TranscodeError> {
    let document = Ktx2Document::parse(bytes).map_err(|_| TranscodeError::InvalidContainer)?;
    if !is_basis_universal_ktx2(&document) {
        return Err(TranscodeError::UnsupportedFormat(document.vk_format));
    }
    let transcoder = basisu::Transcoder::new(bytes).map_err(|_| TranscodeError::InvalidContainer)?;
    if !matches!(
        transcoder.source_format(),
        basisu::SourceFormat::UastcLdr | basisu::SourceFormat::Etc1s
    ) {
        return Err(TranscodeError::UnsupportedFormat(document.vk_format));
    }
    let basis_target = basis_target_for_transcode(target);
    let info = transcoder
        .image_level_info(level)
        .map_err(|_| TranscodeError::InvalidContainer)?;
    let needed = transcoder
        .output_size(level, basis_target)
        .map_err(|_| TranscodeError::DimensionOverflow)?;
    if output.len() < needed {
        return Err(TranscodeError::OutputBufferTooSmall);
    }
    transcoder
        .transcode_into(
            level,
            basis_target,
            basisu::DecodeFlags::NONE,
            &mut output[..needed],
        )
        .map_err(|err| match err {
            basisu::Error::OutputTooSmall { .. } => TranscodeError::OutputBufferTooSmall,
            basisu::Error::ImageTooLarge => TranscodeError::DimensionOverflow,
            basisu::Error::InvalidData | basisu::Error::Truncated => {
                TranscodeError::InvalidContainer
            }
            _ => TranscodeError::DecompressionFailed,
        })?;
    Ok(TranscodedTextureInfo {
        width: info.width,
        height: info.height,
        output_bytes: needed,
        color_space: document.dfd_color_space(),
    })
}

/// Transcodes mip `level` of a Basis Universal KTX2 container to `target`, allocating a bounded
/// output buffer (`<= max_output_bytes`). Returns `(width, height, transcoded_bytes, color_space)`.
pub fn transcode_basis_ktx2_level_to_target(
    bytes: &[u8],
    level: u32,
    target: basisu::TargetFormat,
    max_output_bytes: usize,
) -> Result<(u32, u32, Vec<u8>, Ktx2ColorSpace), TranscodeError> {
    let document = Ktx2Document::parse(bytes).map_err(|_| TranscodeError::InvalidContainer)?;
    if !is_basis_universal_ktx2(&document) {
        return Err(TranscodeError::UnsupportedFormat(document.vk_format));
    }
    let transcoder = basisu::Transcoder::new(bytes).map_err(|_| TranscodeError::InvalidContainer)?;
    if !matches!(
        transcoder.source_format(),
        basisu::SourceFormat::UastcLdr | basisu::SourceFormat::Etc1s
    ) {
        return Err(TranscodeError::UnsupportedFormat(document.vk_format));
    }
    let info = transcoder
        .image_level_info(level)
        .map_err(|_| TranscodeError::InvalidContainer)?;
    let needed = transcoder
        .output_size(level, target)
        .map_err(|_| TranscodeError::DimensionOverflow)?;
    if needed == 0 || needed > max_output_bytes {
        return Err(TranscodeError::DimensionOverflow);
    }
    let mut out = vec![0u8; needed];
    transcoder
        .transcode_into(level, target, basisu::DecodeFlags::NONE, &mut out)
        .map_err(|err| match err {
            basisu::Error::OutputTooSmall { .. } => TranscodeError::OutputBufferTooSmall,
            basisu::Error::ImageTooLarge => TranscodeError::DimensionOverflow,
            basisu::Error::InvalidData | basisu::Error::Truncated => {
                TranscodeError::InvalidContainer
            }
            _ => TranscodeError::DecompressionFailed,
        })?;
    Ok((info.width, info.height, out, document.dfd_color_space()))
}
