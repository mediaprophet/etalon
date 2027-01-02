use core::ops::Range;

use super::layout::{
    P64LayerScheduleEntry, P64WeightHeader, P64_DEFAULT_PAGE_SIZE, P64_FLAG_LAYER_PACK,
};
use super::reader::{P64Error, P64OverflowContext};

/// Scale `P64TensorEntry::{blob_offset, alt_blob_offset}` and `P64LayerScheduleEntry::{blob_begin, blob_end}`
/// by `P64WeightHeader::page_size` (`16 KiB` default -> `64 TiB` ceiling).
/// Mutually exclusive with [`P64_FLAG_LAYER_PACK`].
pub const P64_FLAG_PAGE_INDEXED_OFFSETS: u16 = 1 << 7;

/// `P64WeightHeader::reserved[0..4]` stores `routing_sig_page_idx: u32` (LE) and
/// `reserved[4..8]` stores `routing_sig_byte_len: u32` (`4_096`, `8_192`, or `16_384`).
pub const P64_FLAG_ROUTING_SIG_PAGE: u16 = 1 << 8;

/// Mask of all defined P64 v4 header flags (bits `0..=8`).
pub const P64_KNOWN_V4_FLAGS_MASK: u16 = 0x01FF;

/// Maximum addressable byte offset (`70,368,744,161,280 B` = `64 TiB` - `16 KiB`) at default `16 KiB` page size.
pub const P64_MAX_64TIB_DEFAULT_PAGE_BYTES: u64 =
    (u32::MAX as u64) * (P64_DEFAULT_PAGE_SIZE as u64);

// PEFT & orthogonal specialist tensor roles (`0x30..=0x37`).
pub const P64_ROLE_OLORA_A: u16 = 0x30;
pub const P64_ROLE_OLORA_B: u16 = 0x31;
pub const P64_ROLE_DORA_MAGNITUDE: u16 = 0x32;
pub const P64_ROLE_DORA_BASE_COL_NORM_SQ: u16 = 0x33;
pub const P64_ROLE_VERA_DIAG_D: u16 = 0x34;
pub const P64_ROLE_VERA_DIAG_B: u16 = 0x35;
pub const P64_ROLE_RTOFT_SKEW_GEN: u16 = 0x36;
pub const P64_ROLE_BOFT_BUTTERFLY: u16 = 0x37;

/// Fail-closed header check rejecting simultaneous `PAGE_INDEXED_OFFSETS` and `LAYER_PACK`,
/// or an invalid non-power-of-two / `< 256 B` page size.
#[inline]
pub const fn validate_page_indexed_header(header: &P64WeightHeader) -> Result<(), P64Error> {
    if (header.flags & P64_FLAG_PAGE_INDEXED_OFFSETS != 0)
        && (header.flags & P64_FLAG_LAYER_PACK != 0)
    {
        return Err(P64Error::MutuallyExclusiveOffsetFlags);
    }
    if !header.has_valid_page_size() {
        return Err(P64Error::InvalidPageSize);
    }
    Ok(())
}

/// Resolve a 32-bit raw offset (`byte` offset or `page` index) and `blob_size_bytes` into a
/// checked 64-bit byte range (`0..=64 TiB` at `16 KiB` pages).
#[inline]
pub fn resolve_p64_blob_range_u64(
    header: &P64WeightHeader,
    raw_offset_field: u32,
    blob_size_bytes: u32,
) -> Result<Range<u64>, P64Error> {
    validate_page_indexed_header(header)?;
    let scale = if (header.flags & P64_FLAG_PAGE_INDEXED_OFFSETS) != 0 {
        header.page_size as u64
    } else {
        1u64
    };
    let start = (raw_offset_field as u64)
        .checked_mul(scale)
        .ok_or(P64Error::ArithmeticOverflow(P64OverflowContext::TensorBlob))?;
    let end = start
        .checked_add(blob_size_bytes as u64)
        .ok_or(P64Error::ArithmeticOverflow(P64OverflowContext::TensorBlob))?;
    Ok(start..end)
}

/// Resolve a tensor blob range into host `usize`, cleanly guarding 32-bit targets (`wasm32`)
/// against offsets exceeding `usize::MAX`.
#[inline]
pub fn resolve_p64_blob_range_usize(
    header: &P64WeightHeader,
    raw_offset_field: u32,
    blob_size_bytes: u32,
) -> Result<Range<usize>, P64Error> {
    let range_u64 = resolve_p64_blob_range_u64(header, raw_offset_field, blob_size_bytes)?;
    let start = usize::try_from(range_u64.start)
        .map_err(|_| P64Error::ArithmeticOverflow(P64OverflowContext::TensorBlob))?;
    let end = usize::try_from(range_u64.end)
        .map_err(|_| P64Error::ArithmeticOverflow(P64OverflowContext::TensorBlob))?;
    Ok(start..end)
}

/// Resolve a `P64LayerScheduleEntry` `[blob_begin, blob_end)` range into 64-bit byte offsets.
#[inline]
pub fn resolve_p64_schedule_range_u64(
    header: &P64WeightHeader,
    entry: &P64LayerScheduleEntry,
) -> Result<Range<u64>, P64Error> {
    validate_page_indexed_header(header)?;
    let scale = if (header.flags & P64_FLAG_PAGE_INDEXED_OFFSETS) != 0 {
        header.page_size as u64
    } else {
        1u64
    };
    let begin = (entry.blob_begin as u64).checked_mul(scale).ok_or(
        P64Error::ArithmeticOverflow(P64OverflowContext::ScheduleTable),
    )?;
    let end = (entry.blob_end as u64).checked_mul(scale).ok_or(
        P64Error::ArithmeticOverflow(P64OverflowContext::ScheduleTable),
    )?;
    if begin > end {
        return Err(P64Error::ScheduleBounds);
    }
    Ok(begin..end)
}

/// Encode `P64RoutingSignature` page locator into `header.reserved[0..8]` and set [`P64_FLAG_ROUTING_SIG_PAGE`].
#[inline]
pub fn encode_routing_sig_page(
    header: &mut P64WeightHeader,
    routing_sig_page_idx: u32,
    routing_sig_byte_len: u32,
) -> Result<(), P64Error> {
    if !matches!(routing_sig_byte_len, 4_096 | 8_192 | 16_384) {
        return Err(P64Error::RoutingSignatureBounds);
    }
    validate_page_indexed_header(header)?;
    header.flags |= P64_FLAG_ROUTING_SIG_PAGE;
    header.reserved[0..4].copy_from_slice(&routing_sig_page_idx.to_le_bytes());
    header.reserved[4..8].copy_from_slice(&routing_sig_byte_len.to_le_bytes());
    Ok(())
}

/// Resolve the embedded `P64RoutingSignature` byte range when [`P64_FLAG_ROUTING_SIG_PAGE`] is set.
#[inline]
pub fn resolve_routing_sig_range_u64(
    header: &P64WeightHeader,
) -> Result<Option<Range<u64>>, P64Error> {
    if (header.flags & P64_FLAG_ROUTING_SIG_PAGE) == 0 {
        return Ok(None);
    }
    validate_page_indexed_header(header)?;
    let page_idx = u32::from_le_bytes([
        header.reserved[0],
        header.reserved[1],
        header.reserved[2],
        header.reserved[3],
    ]);
    let byte_len = u32::from_le_bytes([
        header.reserved[4],
        header.reserved[5],
        header.reserved[6],
        header.reserved[7],
    ]);
    if !matches!(byte_len, 4_096 | 8_192 | 16_384) {
        return Err(P64Error::RoutingSignatureBounds);
    }
    let start = (page_idx as u64)
        .checked_mul(header.page_size as u64)
        .ok_or(P64Error::RoutingSignatureBounds)?;
    let end = start
        .checked_add(byte_len as u64)
        .ok_or(P64Error::RoutingSignatureBounds)?;
    Ok(Some(start..end))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::p64::integrity::{crc32c, IntegrityMode};
    use crate::p64::layout::{
        P64TensorEntry, P64_FLAG_LITTLE_ENDIAN, P64_MAGIC, P64_ROLE_FFN_UP, P64_VERSION,
    };
    use crate::p64::P64View;
    use alloc::vec;

    fn base_header(flags: u16, page_size: u32) -> P64WeightHeader {
        P64WeightHeader {
            magic: P64_MAGIC,
            version: P64_VERSION,
            flags,
            role_table_offset: 0,
            tensor_table_offset: 128,
            tokenizer_offset: 192,
            hparams_offset: 64,
            string_table_offset: 128,
            checksum_offset: 192,
            manifold_table_offset: 128,
            tensor_count: 0,
            page_size,
            reserved: [0u8; 20],
        }
    }

    #[test]
    fn scales_to_64_tib_and_rejects_layer_pack_collision() {
        assert_eq!(P64_FLAG_PAGE_INDEXED_OFFSETS, 1 << 7);
        assert_eq!(P64_FLAG_ROUTING_SIG_PAGE, 1 << 8);
        assert_eq!(P64_MAX_64TIB_DEFAULT_PAGE_BYTES, 70_368_744_161_280);

        let hdr = base_header(P64_FLAG_LITTLE_ENDIAN | P64_FLAG_PAGE_INDEXED_OFFSETS, 16_384);
        let range = resolve_p64_blob_range_u64(&hdr, u32::MAX, 16_384).unwrap();
        assert_eq!(range.start, 70_368_744_161_280);
        assert_eq!(range.end, 70_368_744_177_664);

        // Above 4 GiB offset calculation succeeds cleanly without u32 truncation.
        let over_4gib = resolve_p64_blob_range_u64(&hdr, 300_000, 65_536).unwrap();
        assert_eq!(over_4gib, 4_915_200_000..4_915_265_536);

        let bad = base_header(
            P64_FLAG_LITTLE_ENDIAN | P64_FLAG_PAGE_INDEXED_OFFSETS | P64_FLAG_LAYER_PACK,
            16_384,
        );
        assert_eq!(
            validate_page_indexed_header(&bad),
            Err(P64Error::MutuallyExclusiveOffsetFlags)
        );
        assert_eq!(
            resolve_p64_blob_range_u64(&bad, 1, 64),
            Err(P64Error::MutuallyExclusiveOffsetFlags)
        );
    }

    #[test]
    fn p64_view_parses_page_indexed_tensors_and_rejects_layer_pack_combo() {
        let page_size = 256u32;
        let mut buf = vec![0u8; 768];
        let mut hdr = P64WeightHeader {
            magic: P64_MAGIC,
            version: P64_VERSION,
            flags: P64_FLAG_LITTLE_ENDIAN | P64_FLAG_PAGE_INDEXED_OFFSETS,
            role_table_offset: 0,
            hparams_offset: 64,
            tensor_table_offset: 128,
            string_table_offset: 192,
            manifold_table_offset: 256,
            tokenizer_offset: 320,
            checksum_offset: 320,
            tensor_count: 1,
            page_size,
            reserved: [0u8; 20],
        };
        hdr.write_le(&mut buf[0..64]);
        buf[192..200].copy_from_slice(b"w0\0\0\0\0\0\0");
        let entry = P64TensorEntry {
            name_offset: 0,
            role_id: P64_ROLE_FFN_UP,
            dtype: 0,
            manifold_idx: 0,
            rank: 2,
            dimensions: [4, 4, 1, 1],
            blob_offset: 2, // Page index 2 -> byte offset 512!
            blob_size: 64,
            source_offset: 0,
            source_name_hash: 0x42,
            alt_dtype: 0,
            precision_views_mask: 0,
            alt_blob_offset: 0,
        };
        entry.write_le(&mut buf[128..192]);
        buf[512..576].fill(0xA5);
        let meta_crc = crc32c(&buf[..320]);
        let blob_crc = crc32c(&buf[512..576]);
        buf[320..324].copy_from_slice(&meta_crc.to_le_bytes());
        buf[324..328].copy_from_slice(&blob_crc.to_le_bytes());

        let view = P64View::parse(&buf, IntegrityMode::Full).unwrap();
        let t0 = view.tensor(0).unwrap();
        assert_eq!(t0.name_bytes(), b"w0");
        assert_eq!(t0.blob(), &[0xA5u8; 64]);
        assert_eq!(view.tensor_blob_range_u64(0).unwrap(), 512..576);

        // Combining PAGE_INDEXED_OFFSETS with LAYER_PACK must fail closed immediately in P64View::parse.
        hdr.flags |= P64_FLAG_LAYER_PACK;
        hdr.write_le(&mut buf[0..64]);
        let meta_crc_bad = crc32c(&buf[..320]);
        buf[320..324].copy_from_slice(&meta_crc_bad.to_le_bytes());
        assert_eq!(
            P64View::parse(&buf, IntegrityMode::Full).unwrap_err(),
            P64Error::MutuallyExclusiveOffsetFlags
        );
    }
}
