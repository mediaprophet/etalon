use alloc::vec;
use alloc::vec::Vec;

use crate::p64::integrity::crc32c;
use crate::p64::layout::checked_align_up;

use super::layout::{
    combined_entry_crc32c, BasisSlabError, P64BasisLayerEntry, P64BasisSlabHeader,
    P64B_FLAG_DUAL_FP32_Q16, P64B_FLAG_LITTLE_ENDIAN, P64B_KNOWN_FLAGS_MASK,
    P64_BASIS_LAYER_ENTRY_BYTES, P64_BASIS_SLAB_ALIGN_BYTES, P64_BASIS_SLAB_HEADER_BYTES,
    P64_BASIS_SLAB_MAGIC, P64_BASIS_SLAB_MAX_TOL_Q16, P64_BASIS_SLAB_VERSION,
};

/// Zero-dependency `#![no_std]` signing callback for `.p64b` emission.
pub trait BasisSignatureSigner {
    fn signer_pk_digest(&self) -> [u8; 32];
    fn signature_byte_len(&self) -> usize;
    fn sign_basis_payload(
        &self,
        signed_bytes: &[u8],
        out_signature: &mut [u8],
    ) -> Result<(), BasisSlabError>;
}

#[derive(Clone, Copy, Debug)]
pub struct BasisLayerWriteInput<'a> {
    pub layer_index: u16,
    pub projection_role: u16,
    pub basis_rows: u16,
    pub cols: u32,
    pub fp32_rows: &'a [f32],
    /// Optional caller-supplied `Q16.16` matrix; when `None`, quantized & `i128` LSB-polished from `fp32_rows`.
    pub q16_rows: Option<&'a [i32]>,
}

#[derive(Clone, Copy, Debug)]
pub struct BasisSlabWriteSpec {
    pub flags: u16,
    pub host_arch: u8,
    pub max_tol_q16: u8,
    pub epoch: u64,
    pub trunk_sha256: [u8; 32],
}

#[inline]
fn round_f32_to_q16(val: f32) -> i32 {
    let scaled = (val as f64) * 65_536.0;
    let rounded = if scaled >= 0.0 {
        (scaled + 0.5) as i64
    } else {
        (scaled - 0.5) as i64
    };
    rounded.clamp((i32::MIN + 1) as i64, i32::MAX as i64) as i32
}

fn dot_q32_slice(a: &[i32], b: &[i32]) -> Result<i128, BasisSlabError> {
    let mut acc = 0i128;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let p = (x as i128)
            .checked_mul(y as i128)
            .ok_or(BasisSlabError::ArithmeticOverflow)?;
        acc = acc
            .checked_add(p)
            .ok_or(BasisSlabError::ArithmeticOverflow)?;
    }
    Ok(acc)
}

/// Quantize an orthonormal `FP32` basis `[rows, cols]` into `Q16.16` `i32` with 2-sweep integer
/// `i128` coordinate-descent LSB polish (guaranteeing tight `tol_q16 <= 16` admission).
pub fn quantize_fp32_basis_to_q16_polished(
    fp32_rows: &[f32],
    rows: usize,
    cols: usize,
    out_q16: &mut [i32],
) -> Result<(), BasisSlabError> {
    if rows == 0 || cols == 0 {
        return Err(BasisSlabError::InvalidLayerDimensions(0));
    }
    let total = rows
        .checked_mul(cols)
        .ok_or(BasisSlabError::ArithmeticOverflow)?;
    if fp32_rows.len() != total || out_q16.len() < total {
        return Err(BasisSlabError::BufferTooSmall);
    }
    for i in 0..total {
        if !fp32_rows[i].is_finite() {
            return Err(BasisSlabError::InvalidLayerDimensions(0));
        }
        out_q16[i] = round_f32_to_q16(fp32_rows[i]);
    }

    let one_q32 = 1i128 << 32;
    let target_lsb_q32 = 1u128 << 16;
    for _sweep in 0..2 {
        for i in 0..rows {
            // Off-diagonal orthogonalization polish against prior rows 0..i.
            for j in 0..i {
                for _step in 0..64 {
                    let (left, right) = out_q16.split_at_mut(i * cols);
                    let rj = &left[j * cols..(j + 1) * cols];
                    let ri = &mut right[..cols];
                    let dot = dot_q32_slice(ri, rj)?;
                    if dot.unsigned_abs() <= target_lsb_q32 {
                        break;
                    }
                    let mut best_c = None;
                    let mut best_after = dot.unsigned_abs();
                    for c in 0..cols {
                        let b = rj[c] as i128;
                        if b == 0 {
                            continue;
                        }
                        let delta: i32 = if (dot > 0 && b > 0) || (dot < 0 && b < 0) {
                            -1
                        } else {
                            1
                        };
                        let after = (dot + (delta as i128) * b).unsigned_abs();
                        if after < best_after {
                            best_after = after;
                            best_c = Some((c, delta));
                        }
                    }
                    let Some((c, delta)) = best_c else { break };
                    ri[c] = ri[c].saturating_add(delta);
                }
            }
            // Diagonal unit-norm polish on row i.
            for _step in 0..64 {
                let ri = &mut out_q16[i * cols..(i + 1) * cols];
                let norm_q32 = dot_q32_slice(ri, ri)?;
                let diff = norm_q32 - one_q32;
                if diff.unsigned_abs() <= target_lsb_q32 {
                    break;
                }
                let mut best_c = None;
                let mut best_after = diff.unsigned_abs();
                for c in 0..cols {
                    let v = ri[c] as i128;
                    if v == 0 {
                        continue;
                    }
                    let delta: i32 = if (diff > 0 && v > 0) || (diff < 0 && v < 0) {
                        -1
                    } else {
                        1
                    };
                    let d = delta as i128;
                    let after = (diff + 2 * v * d + d * d).unsigned_abs();
                    if after < best_after {
                        best_after = after;
                        best_c = Some((c, delta));
                    }
                }
                let Some((c, delta)) = best_c else { break };
                ri[c] = ri[c].saturating_add(delta);
            }
        }
    }
    Ok(())
}

/// Serialize a deterministic `64 B`-aligned `.p64b` container emitting dual `FP32` and `Q16.16`
/// basis matrices sorted by `(layer_index, projection_role)` and authenticated by `signer`.
pub fn encode_basis_slab_vec<S: BasisSignatureSigner>(
    spec: &BasisSlabWriteSpec,
    layers: &[BasisLayerWriteInput<'_>],
    signer: &S,
) -> Result<Vec<u8>, BasisSlabError> {
    let signer_pk_digest = signer.signer_pk_digest();
    let sig_len = signer.signature_byte_len();
    if spec.trunk_sha256 == [0u8; 32] || signer_pk_digest == [0u8; 32] {
        return Err(BasisSlabError::ZeroDigest);
    }
    if spec.max_tol_q16 == 0 || spec.max_tol_q16 > P64_BASIS_SLAB_MAX_TOL_Q16 {
        return Err(BasisSlabError::InvalidTolerance(spec.max_tol_q16));
    }
    let flags = spec.flags | P64B_FLAG_LITTLE_ENDIAN | P64B_FLAG_DUAL_FP32_Q16;
    if (flags & !P64B_KNOWN_FLAGS_MASK) != 0 || sig_len == 0 {
        return Err(BasisSlabError::UnsupportedFlags(flags));
    }

    let mut order: Vec<usize> = (0..layers.len()).collect();
    order.sort_by_key(|&idx| (layers[idx].layer_index, layers[idx].projection_role));
    for w in order.windows(2) {
        let a = (layers[w[0]].layer_index, layers[w[0]].projection_role);
        let b = (layers[w[1]].layer_index, layers[w[1]].projection_role);
        if a == b {
            return Err(BasisSlabError::DuplicateOrUnsortedLayer(w[1]));
        }
    }

    let table_off = P64_BASIS_SLAB_HEADER_BYTES;
    let table_bytes = layers
        .len()
        .checked_mul(P64_BASIS_LAYER_ENTRY_BYTES)
        .ok_or(BasisSlabError::ArithmeticOverflow)?;
    let data_off = checked_align_up(
        table_off
            .checked_add(table_bytes)
            .ok_or(BasisSlabError::ArithmeticOverflow)?,
        P64_BASIS_SLAB_ALIGN_BYTES,
    )
    .ok_or(BasisSlabError::ArithmeticOverflow)?;

    let mut cursor = data_off;
    for &src_idx in &order {
        let layer = &layers[src_idx];
        if layer.basis_rows == 0 || layer.cols == 0 {
            return Err(BasisSlabError::InvalidLayerDimensions(src_idx));
        }
        let elems = (layer.basis_rows as usize)
            .checked_mul(layer.cols as usize)
            .ok_or(BasisSlabError::ArithmeticOverflow)?;
        if layer.fp32_rows.len() != elems {
            return Err(BasisSlabError::InvalidLayerDimensions(src_idx));
        }
        if let Some(q16) = layer.q16_rows {
            if q16.len() != elems {
                return Err(BasisSlabError::InvalidLayerDimensions(src_idx));
            }
        }
        let mat_bytes = elems
            .checked_mul(4)
            .ok_or(BasisSlabError::ArithmeticOverflow)?;
        let fp32_end = cursor
            .checked_add(mat_bytes)
            .ok_or(BasisSlabError::ArithmeticOverflow)?;
        let q16_off = checked_align_up(fp32_end, P64_BASIS_SLAB_ALIGN_BYTES)
            .ok_or(BasisSlabError::ArithmeticOverflow)?;
        let q16_end = q16_off
            .checked_add(mat_bytes)
            .ok_or(BasisSlabError::ArithmeticOverflow)?;
        cursor = checked_align_up(q16_end, P64_BASIS_SLAB_ALIGN_BYTES)
            .ok_or(BasisSlabError::ArithmeticOverflow)?;
    }

    let sig_off = cursor;
    let total_bytes = checked_align_up(
        sig_off
            .checked_add(sig_len)
            .ok_or(BasisSlabError::ArithmeticOverflow)?,
        P64_BASIS_SLAB_ALIGN_BYTES,
    )
    .ok_or(BasisSlabError::ArithmeticOverflow)?;

    let mut out = vec![0u8; total_bytes];
    let mut write_cursor = data_off;
    let mut q16_scratch = Vec::new();

    for (sorted_idx, &src_idx) in order.iter().enumerate() {
        let layer = &layers[src_idx];
        let rows = layer.basis_rows as usize;
        let cols = layer.cols as usize;
        let elems = rows * cols;
        let mat_bytes = elems * 4;

        let fp32_off = write_cursor;
        for (i, &val) in layer.fp32_rows.iter().enumerate() {
            if !val.is_finite() {
                return Err(BasisSlabError::InvalidLayerDimensions(src_idx));
            }
            let pos = fp32_off + i * 4;
            out[pos..pos + 4].copy_from_slice(&val.to_le_bytes());
        }
        let q16_off = checked_align_up(fp32_off + mat_bytes, P64_BASIS_SLAB_ALIGN_BYTES).unwrap();
        let q16_slice: &[i32] = match layer.q16_rows {
            Some(s) => s,
            None => {
                q16_scratch.resize(elems, 0i32);
                quantize_fp32_basis_to_q16_polished(layer.fp32_rows, rows, cols, &mut q16_scratch)?;
                &q16_scratch
            }
        };
        for (i, &val) in q16_slice.iter().enumerate() {
            let pos = q16_off + i * 4;
            out[pos..pos + 4].copy_from_slice(&val.to_le_bytes());
        }

        let fp32_crc = crc32c(&out[fp32_off..fp32_off + mat_bytes]);
        let q16_crc = crc32c(&out[q16_off..q16_off + mat_bytes]);
        let entry_crc = combined_entry_crc32c(
            &out[fp32_off..fp32_off + mat_bytes],
            &out[q16_off..q16_off + mat_bytes],
        );
        let entry = P64BasisLayerEntry {
            layer_index: layer.layer_index,
            projection_role: layer.projection_role,
            basis_rows: layer.basis_rows,
            entry_flags: 0,
            cols: layer.cols,
            entry_crc32c: entry_crc,
            fp32_offset: fp32_off as u64,
            fp32_byte_len: mat_bytes as u64,
            q16_offset: q16_off as u64,
            q16_byte_len: mat_bytes as u64,
            fp32_crc32c: fp32_crc,
            q16_crc32c: q16_crc,
            reserved: [0u8; 8],
        };
        let e_off = table_off + sorted_idx * P64_BASIS_LAYER_ENTRY_BYTES;
        entry.write_le(&mut out[e_off..e_off + P64_BASIS_LAYER_ENTRY_BYTES])?;
        write_cursor = checked_align_up(q16_off + mat_bytes, P64_BASIS_SLAB_ALIGN_BYTES).unwrap();
    }

    let payload_crc = crc32c(&out[P64_BASIS_SLAB_HEADER_BYTES..sig_off]);
    let header = P64BasisSlabHeader {
        magic: P64_BASIS_SLAB_MAGIC,
        version: P64_BASIS_SLAB_VERSION,
        flags,
        layer_count: u32::try_from(layers.len()).map_err(|_| BasisSlabError::ArithmeticOverflow)?,
        host_arch: spec.host_arch,
        max_tol_q16: spec.max_tol_q16,
        reserved0: [0u8; 2],
        layer_table_offset: table_off as u64,
        data_blob_offset: data_off as u64,
        signature_offset: sig_off as u64,
        total_file_bytes: total_bytes as u64,
        epoch: spec.epoch,
        trunk_sha256: spec.trunk_sha256,
        signer_pk_digest,
        payload_crc32c: payload_crc,
        signature_len: u32::try_from(sig_len).map_err(|_| BasisSlabError::ArithmeticOverflow)?,
    };
    header.write_le(&mut out[..P64_BASIS_SLAB_HEADER_BYTES])?;

    let (signed_part, sig_and_pad) = out.split_at_mut(sig_off);
    signer.sign_basis_payload(signed_part, &mut sig_and_pad[..sig_len])?;
    Ok(out)
}
