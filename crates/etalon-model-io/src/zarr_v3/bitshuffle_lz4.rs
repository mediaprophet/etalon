// Copyright (c) 2026-2027 Timothy Charles Holborn — CC BY-NC-ND 4.0.

use super::ZarrV3Error;

const BITSHUFFLE_BLOCK_ELEMS: usize = 1024;
const LZ4_HASH_BITS: usize = 12;
const LZ4_HASH_SIZE: usize = 1 << LZ4_HASH_BITS;
const LZ4_MIN_MATCH: usize = 4;
const LZ4_LAST_LITERALS: usize = 5;
const LZ4_MF_LIMIT: usize = 12;

pub fn bitshuffle_transpose(
    src: &[u8],
    elem_size: usize,
    dst: &mut [u8],
) -> Result<(), ZarrV3Error> {
    validate_shuffle_args(src.len(), dst.len(), elem_size)?;
    let n_elems = src.len() / elem_size;
    let mut elem_off = 0usize;
    while elem_off + 8 <= n_elems {
        let rem = n_elems - elem_off;
        let blk_elems = if rem >= BITSHUFFLE_BLOCK_ELEMS {
            BITSHUFFLE_BLOCK_ELEMS
        } else {
            rem & !7
        };
        let groups = blk_elems / 8;
        let src_base = elem_off * elem_size;
        let dst_base = elem_off * elem_size;
        for b in 0..elem_size {
            for bit in 0..8 {
                let plane_off = dst_base + (b * 8 + bit) * groups;
                for g in 0..groups {
                    let mut packed = 0u8;
                    let g_src = src_base + g * 8 * elem_size + b;
                    for e in 0..8 {
                        packed |= ((src[g_src + e * elem_size] >> bit) & 1) << e;
                    }
                    dst[plane_off + g] = packed;
                }
            }
        }
        elem_off += blk_elems;
    }
    let tail_byte = elem_off * elem_size;
    if tail_byte < src.len() {
        dst[tail_byte..].copy_from_slice(&src[tail_byte..]);
    }
    Ok(())
}

pub fn bitshuffle_untranspose(
    src: &[u8],
    elem_size: usize,
    dst: &mut [u8],
) -> Result<(), ZarrV3Error> {
    validate_shuffle_args(src.len(), dst.len(), elem_size)?;
    let n_elems = src.len() / elem_size;
    let mut elem_off = 0usize;
    while elem_off + 8 <= n_elems {
        let rem = n_elems - elem_off;
        let blk_elems = if rem >= BITSHUFFLE_BLOCK_ELEMS {
            BITSHUFFLE_BLOCK_ELEMS
        } else {
            rem & !7
        };
        let groups = blk_elems / 8;
        let src_base = elem_off * elem_size;
        let dst_base = elem_off * elem_size;
        dst[dst_base..dst_base + blk_elems * elem_size].fill(0);
        for b in 0..elem_size {
            for bit in 0..8 {
                let plane_off = src_base + (b * 8 + bit) * groups;
                for g in 0..groups {
                    let packed = src[plane_off + g];
                    let g_dst = dst_base + g * 8 * elem_size + b;
                    for e in 0..8 {
                        dst[g_dst + e * elem_size] |= ((packed >> e) & 1) << bit;
                    }
                }
            }
        }
        elem_off += blk_elems;
    }
    let tail_byte = elem_off * elem_size;
    if tail_byte < src.len() {
        dst[tail_byte..].copy_from_slice(&src[tail_byte..]);
    }
    Ok(())
}

pub fn byteshuffle_encode(src: &[u8], elem_size: usize, dst: &mut [u8]) -> Result<(), ZarrV3Error> {
    validate_shuffle_args(src.len(), dst.len(), elem_size)?;
    let n_elems = src.len() / elem_size;
    for i in 0..n_elems {
        for b in 0..elem_size {
            dst[b * n_elems + i] = src[i * elem_size + b];
        }
    }
    Ok(())
}

pub fn byteshuffle_decode(src: &[u8], elem_size: usize, dst: &mut [u8]) -> Result<(), ZarrV3Error> {
    validate_shuffle_args(src.len(), dst.len(), elem_size)?;
    let n_elems = src.len() / elem_size;
    for i in 0..n_elems {
        for b in 0..elem_size {
            dst[i * elem_size + b] = src[b * n_elems + i];
        }
    }
    Ok(())
}

fn validate_shuffle_args(
    src_len: usize,
    dst_len: usize,
    elem_size: usize,
) -> Result<(), ZarrV3Error> {
    if !matches!(elem_size, 1 | 2 | 4 | 8) || src_len != dst_len || src_len % elem_size != 0 {
        return Err(ZarrV3Error::InvalidCodecConfig);
    }
    Ok(())
}

pub fn lz4_compress_block(src: &[u8]) -> Vec<u8> {
    if src.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(src.len() + src.len() / 255 + 16);
    if src.len() < LZ4_MF_LIMIT + 1 {
        emit_lz4_literals(&mut out, src);
        return out;
    }

    let mut dict = vec![usize::MAX; LZ4_HASH_SIZE];
    let mut anchor = 0usize;
    let mut ip = 0usize;
    let match_limit = src.len() - LZ4_LAST_LITERALS;
    let mflimit = src.len() - LZ4_MF_LIMIT;

    while ip <= mflimit {
        let h = lz4_hash4(&src[ip..ip + 4]);
        let cand = dict[h];
        dict[h] = ip;
        if cand != usize::MAX && ip - cand <= 65_535 && src[cand..cand + 4] == src[ip..ip + 4] {
            let lit_len = ip - anchor;
            let mut m_len = LZ4_MIN_MATCH;
            while ip + m_len < match_limit && src[cand + m_len] == src[ip + m_len] {
                m_len += 1;
            }
            let extra_match = m_len - LZ4_MIN_MATCH;
            let token_lit = lit_len.min(15) as u8;
            let token_mat = extra_match.min(15) as u8;
            out.push((token_lit << 4) | token_mat);
            if lit_len >= 15 {
                push_lz4_len(&mut out, lit_len - 15);
            }
            out.extend_from_slice(&src[anchor..ip]);
            let offset = (ip - cand) as u16;
            out.extend_from_slice(&offset.to_le_bytes());
            if extra_match >= 15 {
                push_lz4_len(&mut out, extra_match - 15);
            }
            ip += m_len;
            anchor = ip;
            if ip <= mflimit {
                dict[lz4_hash4(&src[ip - 2..ip + 2])] = ip - 2;
            }
        } else {
            ip += 1 + ((ip - anchor) >> 5);
        }
    }
    emit_lz4_literals(&mut out, &src[anchor..]);
    out
}

fn emit_lz4_literals(out: &mut Vec<u8>, lits: &[u8]) {
    let token_lit = lits.len().min(15) as u8;
    out.push(token_lit << 4);
    if lits.len() >= 15 {
        push_lz4_len(out, lits.len() - 15);
    }
    out.extend_from_slice(lits);
}

fn push_lz4_len(out: &mut Vec<u8>, mut rem: usize) {
    while rem >= 255 {
        out.push(255);
        rem -= 255;
    }
    out.push(rem as u8);
}

fn lz4_hash4(b: &[u8]) -> usize {
    let v = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
    ((v.wrapping_mul(2_654_435_761)) >> (32 - LZ4_HASH_BITS)) as usize
}

pub fn lz4_decompress_block(src: &[u8], expected_len: usize) -> Result<Vec<u8>, ZarrV3Error> {
    if expected_len == 0 {
        return if src.is_empty() {
            Ok(Vec::new())
        } else {
            Err(ZarrV3Error::CorruptLz4Block)
        };
    }
    let mut out = Vec::with_capacity(expected_len);
    let mut pos = 0usize;
    while pos < src.len() {
        let token = src[pos];
        pos += 1;
        let mut lit_len = usize::from(token >> 4);
        if lit_len == 15 {
            lit_len = read_lz4_ext_len(src, &mut pos, lit_len)?;
        }
        let lit_end = pos
            .checked_add(lit_len)
            .ok_or(ZarrV3Error::CorruptLz4Block)?;
        if lit_end > src.len() || out.len() + lit_len > expected_len {
            return Err(ZarrV3Error::CorruptLz4Block);
        }
        out.extend_from_slice(&src[pos..lit_end]);
        pos = lit_end;
        if pos == src.len() {
            break;
        }
        if pos + 2 > src.len() {
            return Err(ZarrV3Error::CorruptLz4Block);
        }
        let offset = usize::from(u16::from_le_bytes([src[pos], src[pos + 1]]));
        pos += 2;
        if offset == 0 || offset > out.len() {
            return Err(ZarrV3Error::CorruptLz4Block);
        }
        let mut match_len = usize::from(token & 0x0F) + LZ4_MIN_MATCH;
        if (token & 0x0F) == 15 {
            match_len = read_lz4_ext_len(src, &mut pos, match_len)?;
        }
        if out.len() + match_len > expected_len {
            return Err(ZarrV3Error::CorruptLz4Block);
        }
        let match_start = out.len() - offset;
        for i in 0..match_len {
            let b = out[match_start + i];
            out.push(b);
        }
    }
    if out.len() != expected_len {
        return Err(ZarrV3Error::CorruptLz4Block);
    }
    Ok(out)
}

fn read_lz4_ext_len(src: &[u8], pos: &mut usize, mut base: usize) -> Result<usize, ZarrV3Error> {
    loop {
        let b = *src.get(*pos).ok_or(ZarrV3Error::CorruptLz4Block)?;
        *pos += 1;
        base = base
            .checked_add(usize::from(b))
            .ok_or(ZarrV3Error::CorruptLz4Block)?;
        if b != 255 {
            return Ok(base);
        }
    }
}

pub fn bitshuffle_lz4_encode(src: &[u8], elem_size: usize) -> Result<Vec<u8>, ZarrV3Error> {
    let mut shuffled = vec![0u8; src.len()];
    bitshuffle_transpose(src, elem_size, &mut shuffled)?;
    Ok(lz4_compress_block(&shuffled))
}

pub fn bitshuffle_lz4_decode(
    compressed: &[u8],
    uncompressed_len: usize,
    elem_size: usize,
) -> Result<Vec<u8>, ZarrV3Error> {
    let shuffled = lz4_decompress_block(compressed, uncompressed_len)?;
    let mut out = vec![0u8; uncompressed_len];
    bitshuffle_untranspose(&shuffled, elem_size, &mut out)?;
    Ok(out)
}

pub fn byteshuffle_lz4_encode(src: &[u8], elem_size: usize) -> Result<Vec<u8>, ZarrV3Error> {
    let mut shuffled = vec![0u8; src.len()];
    byteshuffle_encode(src, elem_size, &mut shuffled)?;
    Ok(lz4_compress_block(&shuffled))
}

pub fn byteshuffle_lz4_decode(
    compressed: &[u8],
    uncompressed_len: usize,
    elem_size: usize,
) -> Result<Vec<u8>, ZarrV3Error> {
    let shuffled = lz4_decompress_block(compressed, uncompressed_len)?;
    let mut out = vec![0u8; uncompressed_len];
    byteshuffle_decode(&shuffled, elem_size, &mut out)?;
    Ok(out)
}
