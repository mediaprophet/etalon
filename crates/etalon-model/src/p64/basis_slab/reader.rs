use crate::p64::integrity::crc32c;

use super::layout::{
    combined_entry_crc32c, BasisSignatureVerifier, BasisSlabError, P64BasisLayerEntry,
    P64BasisSlabHeader, P64B_FLAG_DUAL_FP32_Q16, P64B_FLAG_LITTLE_ENDIAN, P64B_KNOWN_FLAGS_MASK,
    P64_BASIS_LAYER_ENTRY_BYTES, P64_BASIS_SLAB_ALIGN_BYTES, P64_BASIS_SLAB_HEADER_BYTES,
    P64_BASIS_SLAB_MAGIC, P64_BASIS_SLAB_MAX_TOL_Q16, P64_BASIS_SLAB_VERSION,
};

#[derive(Clone, Copy, Debug)]
pub struct P64BasisLayerView<'a> {
    entry: P64BasisLayerEntry,
    fp32_bytes: &'a [u8],
    q16_bytes: &'a [u8],
}

impl<'a> P64BasisLayerView<'a> {
    #[inline]
    pub const fn entry(&self) -> &P64BasisLayerEntry {
        &self.entry
    }
    #[inline]
    pub const fn fp32_bytes(&self) -> &'a [u8] {
        self.fp32_bytes
    }
    #[inline]
    pub const fn q16_bytes(&self) -> &'a [u8] {
        self.q16_bytes
    }

    pub fn read_fp32(&self, row: usize, col: usize) -> Option<f32> {
        let rows = self.entry.basis_rows as usize;
        let cols = self.entry.cols as usize;
        if row >= rows || col >= cols {
            return None;
        }
        let idx = row.checked_mul(cols)?.checked_add(col)?.checked_mul(4)?;
        let slice = self.fp32_bytes.get(idx..idx + 4)?;
        Some(f32::from_le_bytes(slice.try_into().ok()?))
    }

    pub fn read_q16(&self, row: usize, col: usize) -> Option<i32> {
        let rows = self.entry.basis_rows as usize;
        let cols = self.entry.cols as usize;
        if row >= rows || col >= cols {
            return None;
        }
        let idx = row.checked_mul(cols)?.checked_add(col)?.checked_mul(4)?;
        let slice = self.q16_bytes.get(idx..idx + 4)?;
        Some(i32::from_le_bytes(slice.try_into().ok()?))
    }

    pub fn decode_fp32_into(&self, out: &mut [f32]) -> Result<(), BasisSlabError> {
        let total = (self.entry.basis_rows as usize)
            .checked_mul(self.entry.cols as usize)
            .ok_or(BasisSlabError::ArithmeticOverflow)?;
        if out.len() < total {
            return Err(BasisSlabError::BufferTooSmall);
        }
        for (i, slot) in out[..total].iter_mut().enumerate() {
            let off = i * 4;
            *slot = f32::from_le_bytes(self.fp32_bytes[off..off + 4].try_into().unwrap());
        }
        Ok(())
    }

    pub fn decode_q16_into(&self, out: &mut [i32]) -> Result<(), BasisSlabError> {
        let total = (self.entry.basis_rows as usize)
            .checked_mul(self.entry.cols as usize)
            .ok_or(BasisSlabError::ArithmeticOverflow)?;
        if out.len() < total {
            return Err(BasisSlabError::BufferTooSmall);
        }
        for (i, slot) in out[..total].iter_mut().enumerate() {
            let off = i * 4;
            *slot = i32::from_le_bytes(self.q16_bytes[off..off + 4].try_into().unwrap());
        }
        Ok(())
    }

    /// Zero-heap exact `i128` `Q16.16` basis orthonormality check over little-endian wire bytes.
    pub fn check_q16_orthonormality(
        &self,
        layer_entry_idx: usize,
        tol_q16: i32,
    ) -> Result<(), BasisSlabError> {
        if tol_q16 < 0 || tol_q16 > (P64_BASIS_SLAB_MAX_TOL_Q16 as i32) {
            return Err(BasisSlabError::InvalidTolerance(tol_q16 as u8));
        }
        let rows = self.entry.basis_rows as usize;
        let cols = self.entry.cols as usize;
        let tol_q32 = (tol_q16 as u128) << 16;
        let one_q32 = 1i128 << 32;
        for i in 0..rows {
            let ri_off = i * cols * 4;
            for j in i..rows {
                let rj_off = j * cols * 4;
                let mut dot_q32 = 0i128;
                for c in 0..cols {
                    let a = i32::from_le_bytes(
                        self.q16_bytes[ri_off + c * 4..ri_off + c * 4 + 4]
                            .try_into()
                            .unwrap(),
                    ) as i128;
                    let b = i32::from_le_bytes(
                        self.q16_bytes[rj_off + c * 4..rj_off + c * 4 + 4]
                            .try_into()
                            .unwrap(),
                    ) as i128;
                    let prod = a.checked_mul(b).ok_or(BasisSlabError::ArithmeticOverflow)?;
                    dot_q32 = dot_q32
                        .checked_add(prod)
                        .ok_or(BasisSlabError::ArithmeticOverflow)?;
                }
                let target = if i == j { one_q32 } else { 0i128 };
                if dot_q32.abs_diff(target) > tol_q32 {
                    return Err(BasisSlabError::BasisNotOrthonormal {
                        layer_entry: layer_entry_idx,
                        row_a: i,
                        row_b: j,
                    });
                }
            }
        }
        Ok(())
    }
}

/// Validated zero-copy view over a signed `.p64b` basis slab.
#[derive(Clone, Debug)]
pub struct P64BasisSlabView<'a> {
    bytes: &'a [u8],
    header: P64BasisSlabHeader,
}

impl<'a> P64BasisSlabView<'a> {
    /// Parse, CRC-check, and invoke `verifier` over the signed `.p64b` container without heap allocation.
    pub fn parse<V: BasisSignatureVerifier>(
        bytes: &'a [u8],
        verifier: &V,
    ) -> Result<Self, BasisSlabError> {
        if bytes.len() < P64_BASIS_SLAB_HEADER_BYTES {
            return Err(BasisSlabError::TruncatedHeader);
        }
        if bytes.len() % P64_BASIS_SLAB_ALIGN_BYTES != 0 {
            return Err(BasisSlabError::UnalignedSlabSize);
        }
        let header = P64BasisSlabHeader::read_le(bytes)?;
        if header.magic != P64_BASIS_SLAB_MAGIC {
            return Err(BasisSlabError::InvalidMagic);
        }
        if header.version != P64_BASIS_SLAB_VERSION {
            return Err(BasisSlabError::UnsupportedVersion(header.version));
        }
        let req_flags = P64B_FLAG_LITTLE_ENDIAN | P64B_FLAG_DUAL_FP32_Q16;
        if (header.flags & req_flags) != req_flags || (header.flags & !P64B_KNOWN_FLAGS_MASK) != 0 {
            return Err(BasisSlabError::UnsupportedFlags(header.flags));
        }
        if header.reserved0 != [0u8; 2] {
            return Err(BasisSlabError::NonZeroReserved);
        }
        if header.trunk_sha256 == [0u8; 32] || header.signer_pk_digest == [0u8; 32] {
            return Err(BasisSlabError::ZeroDigest);
        }
        if header.max_tol_q16 == 0 || header.max_tol_q16 > P64_BASIS_SLAB_MAX_TOL_Q16 {
            return Err(BasisSlabError::InvalidTolerance(header.max_tol_q16));
        }
        if header.total_file_bytes != (bytes.len() as u64) {
            return Err(BasisSlabError::InvalidOffsets);
        }

        let table_off = usize::try_from(header.layer_table_offset)
            .map_err(|_| BasisSlabError::InvalidOffsets)?;
        let data_off =
            usize::try_from(header.data_blob_offset).map_err(|_| BasisSlabError::InvalidOffsets)?;
        let sig_off =
            usize::try_from(header.signature_offset).map_err(|_| BasisSlabError::InvalidOffsets)?;
        let sig_len = header.signature_len as usize;
        let layer_count = header.layer_count as usize;

        if table_off != P64_BASIS_SLAB_HEADER_BYTES
            || data_off % P64_BASIS_SLAB_ALIGN_BYTES != 0
            || sig_off % P64_BASIS_SLAB_ALIGN_BYTES != 0
            || sig_len == 0
        {
            return Err(BasisSlabError::InvalidOffsets);
        }
        let table_end = layer_count
            .checked_mul(P64_BASIS_LAYER_ENTRY_BYTES)
            .and_then(|n| table_off.checked_add(n))
            .ok_or(BasisSlabError::ArithmeticOverflow)?;
        let sig_end = sig_off
            .checked_add(sig_len)
            .ok_or(BasisSlabError::ArithmeticOverflow)?;
        if table_end > data_off
            || data_off > sig_off
            || sig_end > bytes.len()
            || bytes.len() - sig_end >= P64_BASIS_SLAB_ALIGN_BYTES
        {
            return Err(BasisSlabError::InvalidOffsets);
        }
        if bytes[table_end..data_off].iter().any(|&b| b != 0)
            || bytes[sig_end..].iter().any(|&b| b != 0)
        {
            return Err(BasisSlabError::NonZeroReserved);
        }

        if crc32c(&bytes[P64_BASIS_SLAB_HEADER_BYTES..sig_off]) != header.payload_crc32c {
            return Err(BasisSlabError::PayloadChecksumMismatch);
        }

        // Mandatory signature verification across header + directory + dual basis payload.
        verifier.verify_basis_signature(
            &bytes[..sig_off],
            &bytes[sig_off..sig_end],
            &header.signer_pk_digest,
        )?;

        let mut cursor = data_off;
        let mut prev_key: Option<(u16, u16)> = None;
        for idx in 0..layer_count {
            let e_off = table_off + idx * P64_BASIS_LAYER_ENTRY_BYTES;
            let entry = P64BasisLayerEntry::read_le(&bytes[e_off..e_off + 64])?;
            if entry.entry_flags != 0 || entry.reserved != [0u8; 8] {
                return Err(BasisSlabError::NonZeroReserved);
            }
            if entry.basis_rows == 0 || entry.cols == 0 {
                return Err(BasisSlabError::InvalidLayerDimensions(idx));
            }
            let key = (entry.layer_index, entry.projection_role);
            if let Some(prev) = prev_key {
                if key <= prev {
                    return Err(BasisSlabError::DuplicateOrUnsortedLayer(idx));
                }
            }
            prev_key = Some(key);

            let expected_len = (entry.basis_rows as u64)
                .checked_mul(entry.cols as u64)
                .and_then(|n| n.checked_mul(4))
                .ok_or(BasisSlabError::ArithmeticOverflow)?;
            if entry.fp32_byte_len != expected_len || entry.q16_byte_len != expected_len {
                return Err(BasisSlabError::InvalidLayerDimensions(idx));
            }

            let fp32_off = usize::try_from(entry.fp32_offset)
                .map_err(|_| BasisSlabError::OverlappingOrOutOfBoundsBlob(idx))?;
            let q16_off = usize::try_from(entry.q16_offset)
                .map_err(|_| BasisSlabError::OverlappingOrOutOfBoundsBlob(idx))?;
            let byte_len = usize::try_from(expected_len)
                .map_err(|_| BasisSlabError::OverlappingOrOutOfBoundsBlob(idx))?;
            if fp32_off % P64_BASIS_SLAB_ALIGN_BYTES != 0
                || q16_off % P64_BASIS_SLAB_ALIGN_BYTES != 0
            {
                return Err(BasisSlabError::UnalignedLayerBlob(idx));
            }
            let fp32_end = fp32_off
                .checked_add(byte_len)
                .ok_or(BasisSlabError::ArithmeticOverflow)?;
            let q16_end = q16_off
                .checked_add(byte_len)
                .ok_or(BasisSlabError::ArithmeticOverflow)?;
            if fp32_off < cursor || fp32_end > q16_off || q16_end > sig_off {
                return Err(BasisSlabError::OverlappingOrOutOfBoundsBlob(idx));
            }
            let fp32_slice = &bytes[fp32_off..fp32_end];
            let q16_slice = &bytes[q16_off..q16_end];
            if crc32c(fp32_slice) != entry.fp32_crc32c
                || crc32c(q16_slice) != entry.q16_crc32c
                || combined_entry_crc32c(fp32_slice, q16_slice) != entry.entry_crc32c
            {
                return Err(BasisSlabError::EntryChecksumMismatch(idx));
            }
            cursor = q16_end;
        }

        Ok(Self { bytes, header })
    }

    #[inline]
    pub const fn bytes(&self) -> &'a [u8] {
        self.bytes
    }
    #[inline]
    pub const fn header(&self) -> &P64BasisSlabHeader {
        &self.header
    }
    #[inline]
    pub const fn layer_count(&self) -> usize {
        self.header.layer_count as usize
    }

    pub fn signature_bytes(&self) -> &'a [u8] {
        let start = self.header.signature_offset as usize;
        let end = start + (self.header.signature_len as usize);
        &self.bytes[start..end]
    }

    pub fn layer_view(&self, index: usize) -> Result<P64BasisLayerView<'a>, BasisSlabError> {
        if index >= self.layer_count() {
            return Err(BasisSlabError::IndexOutOfBounds);
        }
        let e_off = P64_BASIS_SLAB_HEADER_BYTES + index * P64_BASIS_LAYER_ENTRY_BYTES;
        let entry = P64BasisLayerEntry::read_le(&self.bytes[e_off..e_off + 64])?;
        let fp32_off = entry.fp32_offset as usize;
        let q16_off = entry.q16_offset as usize;
        let len = entry.fp32_byte_len as usize;
        Ok(P64BasisLayerView {
            entry,
            fp32_bytes: &self.bytes[fp32_off..fp32_off + len],
            q16_bytes: &self.bytes[q16_off..q16_off + len],
        })
    }

    pub fn find_layer_role(
        &self,
        layer_index: u16,
        projection_role: u16,
    ) -> Result<Option<P64BasisLayerView<'a>>, BasisSlabError> {
        let target = (layer_index, projection_role);
        let mut lo = 0usize;
        let mut hi = self.layer_count();
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let view = self.layer_view(mid)?;
            let key = (view.entry.layer_index, view.entry.projection_role);
            if key == target {
                return Ok(Some(view));
            } else if key < target {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        Ok(None)
    }
}
