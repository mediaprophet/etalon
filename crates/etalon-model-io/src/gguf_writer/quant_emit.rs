// Copyright (c) 2026-2027 Timothy Charles Holborn — CC BY-NC-ND 4.0.

use super::GgufWriterError;

const KVALUES_MXFP4: [f32; 16] = [
    0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 0.0, -1.0, -2.0, -3.0, -4.0, -6.0, -8.0, -12.0,
];

#[allow(non_camel_case_types)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GgufQuantType {
    F32,
    F16,
    Bf16,
    Q8_0,
    Q4_K,
    Mxfp4,
    Ternary158,
}

impl GgufQuantType {
    pub const fn ggml_type_id(self) -> u32 {
        match self {
            Self::F32 => 0,
            Self::F16 => 1,
            Self::Q8_0 => 8,
            Self::Q4_K => 12,
            Self::Bf16 => 30,
            Self::Mxfp4 => 39,
            Self::Ternary158 => 1158,
        }
    }

    pub const fn from_ggml_id(id: u32) -> Option<Self> {
        match id {
            0 => Some(Self::F32),
            1 => Some(Self::F16),
            8 => Some(Self::Q8_0),
            12 => Some(Self::Q4_K),
            30 => Some(Self::Bf16),
            39 => Some(Self::Mxfp4),
            1158 => Some(Self::Ternary158),
            _ => None,
        }
    }
}

fn shape_n0_rows(dims: &[u64]) -> Result<(usize, usize, usize), GgufWriterError> {
    if dims.is_empty() || dims.len() > 4 || dims.contains(&0) {
        return Err(GgufWriterError::InvalidShape);
    }
    let n0 = usize::try_from(dims[0]).map_err(|_| GgufWriterError::ArithmeticOverflow)?;
    let mut rows = 1usize;
    for &d in &dims[1..] {
        rows = rows
            .checked_mul(usize::try_from(d).map_err(|_| GgufWriterError::ArithmeticOverflow)?)
            .ok_or(GgufWriterError::ArithmeticOverflow)?;
    }
    let total = n0.checked_mul(rows).ok_or(GgufWriterError::ArithmeticOverflow)?;
    Ok((n0, rows, total))
}

pub fn expected_tensor_bytes(quant: GgufQuantType, dims: &[u64]) -> Result<usize, GgufWriterError> {
    let (n0, rows, total) = shape_n0_rows(dims)?;
    if quant == GgufQuantType::Ternary158 {
        return 4usize.checked_add(total.div_ceil(5)).ok_or(GgufWriterError::ArithmeticOverflow);
    }
    let row_bytes = match quant {
        GgufQuantType::F32 => n0.checked_mul(4),
        GgufQuantType::F16 | GgufQuantType::Bf16 => n0.checked_mul(2),
        GgufQuantType::Q8_0 => n0.div_ceil(32).checked_mul(34),
        GgufQuantType::Q4_K => n0.div_ceil(256).checked_mul(144),
        GgufQuantType::Mxfp4 => n0.div_ceil(32).checked_mul(17),
        GgufQuantType::Ternary158 => unreachable!(),
    }
    .ok_or(GgufWriterError::ArithmeticOverflow)?;
    row_bytes.checked_mul(rows).ok_or(GgufWriterError::ArithmeticOverflow)
}

pub fn quantize_tensor_f32(
    quant: GgufQuantType,
    dims: &[u64],
    weights: &[f32],
) -> Result<Vec<u8>, GgufWriterError> {
    let out_bytes = expected_tensor_bytes(quant, dims)?;
    let (n0, rows, total_elems) = shape_n0_rows(dims)?;
    if weights.len() != total_elems {
        return Err(GgufWriterError::PayloadSizeMismatch {
            expected: total_elems,
            actual: weights.len(),
        });
    }
    if weights.iter().any(|w| !w.is_finite()) {
        return Err(GgufWriterError::NonFiniteWeight);
    }
    let mut out = vec![0u8; out_bytes];
    match quant {
        GgufQuantType::F32 => {
            for (d, &w) in out.chunks_exact_mut(4).zip(weights) {
                d.copy_from_slice(&w.to_le_bytes());
            }
        }
        GgufQuantType::F16 => {
            for (d, &w) in out.chunks_exact_mut(2).zip(weights) {
                d.copy_from_slice(&f32_to_f16_bits(w).to_le_bytes());
            }
        }
        GgufQuantType::Bf16 => {
            for (d, &w) in out.chunks_exact_mut(2).zip(weights) {
                d.copy_from_slice(&f32_to_bf16_bits(w).to_le_bytes());
            }
        }
        GgufQuantType::Q8_0 => {
            for (r, dst) in out.chunks_exact_mut(n0.div_ceil(32) * 34).take(rows).enumerate() {
                encode_row_q8_0(&weights[r * n0..(r + 1) * n0], dst);
            }
        }
        GgufQuantType::Q4_K => {
            for (r, dst) in out.chunks_exact_mut(n0.div_ceil(256) * 144).take(rows).enumerate() {
                encode_row_q4_k(&weights[r * n0..(r + 1) * n0], dst);
            }
        }
        GgufQuantType::Mxfp4 => {
            for (r, dst) in out.chunks_exact_mut(n0.div_ceil(32) * 17).take(rows).enumerate() {
                encode_row_mxfp4(&weights[r * n0..(r + 1) * n0], dst);
            }
        }
        GgufQuantType::Ternary158 => encode_ternary_158(weights, &mut out),
    }
    Ok(out)
}

fn encode_row_q8_0(row: &[f32], dst: &mut [u8]) {
    let n_blocks = row.len().div_ceil(32);
    for b in 0..n_blocks {
        let s = b * 32;
        let e = (s + 32).min(row.len());
        let mut amax = 0.0f32;
        for &v in &row[s..e] {
            amax = amax.max(v.abs());
        }
        let d_bits = f32_to_f16_bits(amax / 127.0);
        let d_actual = f16_bits_to_f32(d_bits);
        let inv_d = if d_actual > 0.0 { 1.0 / d_actual } else { 0.0 };
        let bs = b * 34;
        dst[bs..bs + 2].copy_from_slice(&d_bits.to_le_bytes());
        for j in 0..(e - s) {
            let q = (row[s + j] * inv_d).round().clamp(-127.0, 127.0) as i8;
            dst[bs + 2 + j] = q as u8;
        }
    }
}

fn encode_row_q4_k(row: &[f32], dst: &mut [u8]) {
    let n_blocks = row.len().div_ceil(256);
    for b in 0..n_blocks {
        let base = b * 256;
        let blk = &mut dst[b * 144..(b + 1) * 144];
        let mut raw_d = [0.0f32; 8];
        let mut raw_m = [0.0f32; 8];
        let mut max_d = 0.0f32;
        let mut max_m = 0.0f32;

        for j in 0..8 {
            let s = base + j * 32;
            let e = (s + 32).min(row.len());
            if s < e {
                let mut mn = 0.0f32;
                let mut mx = 0.0f32;
                for &v in &row[s..e] {
                    mn = mn.min(v);
                    mx = mx.max(v);
                }
                raw_d[j] = (mx - mn) / 15.0;
                raw_m[j] = -mn;
                max_d = max_d.max(raw_d[j]);
                max_m = max_m.max(raw_m[j]);
            }
        }

        let d_bits = f32_to_f16_bits(max_d / 63.0);
        let dmin_bits = f32_to_f16_bits(max_m / 63.0);
        let d_val = f16_bits_to_f32(d_bits);
        let dmin_val = f16_bits_to_f32(dmin_bits);
        blk[0..2].copy_from_slice(&d_bits.to_le_bytes());
        blk[2..4].copy_from_slice(&dmin_bits.to_le_bytes());

        let q6 = |v: f32, step: f32| -> u8 {
            if step > 0.0 { (v / step).round().clamp(0.0, 63.0) as u8 } else { 0 }
        };
        let mut sc = [0u8; 8];
        let mut m = [0u8; 8];
        for j in 0..8 {
            sc[j] = q6(raw_d[j], d_val);
            m[j] = q6(raw_m[j], dmin_val);
        }
        for i in 0..4 {
            blk[4 + i] = (sc[i] & 0x3F) | ((sc[i + 4] >> 4) << 6);
            blk[8 + i] = (m[i] & 0x3F) | ((m[i + 4] >> 4) << 6);
            blk[12 + i] = (sc[i + 4] & 0x0F) | ((m[i + 4] & 0x0F) << 4);
        }

        let q4 = |idx: usize, d_s: f32, m_s: f32| -> u8 {
            if idx < row.len() && d_s > 0.0 {
                ((row[idx] + m_s) / d_s).round().clamp(0.0, 15.0) as u8
            } else {
                0
            }
        };
        let qs = &mut blk[16..144];
        for pair in 0..4 {
            let (j_lo, j_hi) = (pair * 2, pair * 2 + 1);
            let (d_lo, m_lo) = (d_val * sc[j_lo] as f32, dmin_val * m[j_lo] as f32);
            let (d_hi, m_hi) = (d_val * sc[j_hi] as f32, dmin_val * m[j_hi] as f32);
            for l in 0..32 {
                let lo = q4(base + j_lo * 32 + l, d_lo, m_lo);
                let hi = q4(base + j_hi * 32 + l, d_hi, m_hi);
                qs[pair * 32 + l] = (lo & 0x0F) | (hi << 4);
            }
        }
    }
}

fn encode_row_mxfp4(row: &[f32], dst: &mut [u8]) {
    for b in 0..row.len().div_ceil(32) {
        let (s, e_end, bs) = (b * 32, (b * 32 + 32).min(row.len()), b * 17);
        let amax = row[s..e_end].iter().fold(0.0f32, |a, &v| a.max(v.abs()));
        if amax == 0.0 {
            dst[bs..bs + 17].fill(0);
            continue;
        }
        let mut e_byte = (((amax / 12.0).log2().ceil() as i32) + 128).clamp(0, 254) as u8;
        if 12.0 * mxfp4_scale(e_byte) < amax && e_byte < 254 {
            e_byte += 1;
        }
        let d = mxfp4_scale(e_byte);
        dst[bs] = e_byte;
        for j in 0..16 {
            let lo = row.get(s + j).map_or(0, |&v| nearest_mxfp4_code(v, d));
            let hi = row.get(s + j + 16).map_or(0, |&v| nearest_mxfp4_code(v, d));
            dst[bs + 1 + j] = (lo & 0x0F) | (hi << 4);
        }
    }
}

fn mxfp4_scale(e: u8) -> f32 {
    f32::from_bits(if e < 2 { 0x0020_0000u32 << u32::from(e) } else { u32::from(e - 1) << 23 })
}

fn nearest_mxfp4_code(val: f32, d: f32) -> u8 {
    let (mut best, mut best_err) = (0u8, f32::INFINITY);
    for (idx, &kv) in KVALUES_MXFP4.iter().enumerate() {
        if idx != 8 {
            let err = (kv * d - val).abs();
            if err < best_err {
                (best_err, best) = (err, idx as u8);
            }
        }
    }
    best
}

fn encode_ternary_158(weights: &[f32], dst: &mut [u8]) {
    let absmean = if weights.is_empty() {
        0.0
    } else {
        weights.iter().map(|w| w.abs()).sum::<f32>() / (weights.len() as f32)
    };
    dst[..4].copy_from_slice(&absmean.to_le_bytes());
    for (bi, chunk) in weights.chunks(5).enumerate() {
        let (mut packed, mut mul) = (0u16, 1u16);
        for &w in chunk {
            let trit = if absmean > 0.0 { (w / absmean).round().clamp(-1.0, 1.0) as i8 } else { 0 };
            packed += ((trit + 1) as u16) * mul;
            mul *= 3;
        }
        dst[4 + bi] = packed as u8;
    }
}

pub fn dequantize_ternary_158(blob: &[u8], out: &mut [f32]) -> Result<(), GgufWriterError> {
    let needed = 4usize
        .checked_add(out.len().div_ceil(5))
        .ok_or(GgufWriterError::ArithmeticOverflow)?;
    if blob.len() < needed {
        return Err(GgufWriterError::PayloadSizeMismatch {
            expected: needed,
            actual: blob.len(),
        });
    }
    let scale = f32::from_le_bytes(blob[..4].try_into().unwrap());
    let mut idx = 0usize;
    for &byte in &blob[4..] {
        let mut b = byte;
        for _ in 0..5 {
            if idx >= out.len() {
                return Ok(());
            }
            out[idx] = scale * ((b % 3) as f32 - 1.0);
            b /= 3;
            idx += 1;
        }
    }
    Ok(())
}

pub fn dequantize_tensor_f32(
    quant: GgufQuantType,
    dims: &[u64],
    raw: &[u8],
) -> Result<Vec<f32>, GgufWriterError> {
    let expected = expected_tensor_bytes(quant, dims)?;
    if raw.len() != expected {
        return Err(GgufWriterError::PayloadSizeMismatch {
            expected,
            actual: raw.len(),
        });
    }
    let n0 = dims[0] as usize;
    let rows: usize = dims[1..].iter().map(|&d| d as usize).product::<usize>().max(1);
    let mut out = vec![0.0f32; n0 * rows];
    match quant {
        GgufQuantType::F32 => {
            for (d, c) in out.iter_mut().zip(raw.chunks_exact(4)) {
                *d = f32::from_le_bytes(c.try_into().unwrap());
            }
        }
        GgufQuantType::F16 => {
            for (d, c) in out.iter_mut().zip(raw.chunks_exact(2)) {
                *d = f16_bits_to_f32(u16::from_le_bytes([c[0], c[1]]));
            }
        }
        GgufQuantType::Bf16 => {
            for (d, c) in out.iter_mut().zip(raw.chunks_exact(2)) {
                *d = f32::from_bits(u32::from(u16::from_le_bytes([c[0], c[1]])) << 16);
            }
        }
        GgufQuantType::Q8_0 => {
            let stride = n0.div_ceil(32) * 34;
            for r in 0..rows {
                let row_raw = &raw[r * stride..(r + 1) * stride];
                for b in 0..n0.div_ceil(32) {
                    let scale = f16_bits_to_f32(u16::from_le_bytes([row_raw[b * 34], row_raw[b * 34 + 1]]));
                    for j in 0..32.min(n0 - b * 32) {
                        out[r * n0 + b * 32 + j] = (row_raw[b * 34 + 2 + j] as i8 as f32) * scale;
                    }
                }
            }
        }
        GgufQuantType::Q4_K => {
            let stride = n0.div_ceil(256) * 144;
            for r in 0..rows {
                let row_raw = &raw[r * stride..(r + 1) * stride];
                for b in 0..n0.div_ceil(256) {
                    let blk = &row_raw[b * 144..(b + 1) * 144];
                    let d = f16_bits_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                    let dmin = f16_bits_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
                    let sc_b: [u8; 12] = blk[4..16].try_into().unwrap();
                    let unpack = |j: usize| -> (f32, f32) {
                        let (s, m) = if j < 4 {
                            (sc_b[j] & 63, sc_b[j + 4] & 63)
                        } else {
                            (
                                (sc_b[j + 4] & 0x0F) | ((sc_b[j - 4] >> 6) << 4),
                                (sc_b[j + 4] >> 4) | ((sc_b[j] >> 6) << 4),
                            )
                        };
                        (d * s as f32, dmin * m as f32)
                    };
                    for pair in 0..4 {
                        let (d1, m1) = unpack(pair * 2);
                        let (d2, m2) = unpack(pair * 2 + 1);
                        for l in 0..32 {
                            let i1 = b * 256 + pair * 64 + l;
                            if i1 < n0 {
                                out[r * n0 + i1] = d1 * (blk[16 + pair * 32 + l] & 0x0F) as f32 - m1;
                            }
                            let i2 = i1 + 32;
                            if i2 < n0 {
                                out[r * n0 + i2] = d2 * (blk[16 + pair * 32 + l] >> 4) as f32 - m2;
                            }
                        }
                    }
                }
            }
        }
        GgufQuantType::Mxfp4 => {
            let stride = n0.div_ceil(32) * 17;
            for r in 0..rows {
                let row_raw = &raw[r * stride..(r + 1) * stride];
                for b in 0..n0.div_ceil(32) {
                    let d = mxfp4_scale(row_raw[b * 17]);
                    for j in 0..16 {
                        let byte = row_raw[b * 17 + 1 + j];
                        if b * 32 + j < n0 {
                            out[r * n0 + b * 32 + j] = KVALUES_MXFP4[(byte & 0x0F) as usize] * d;
                        }
                        if b * 32 + 16 + j < n0 {
                            out[r * n0 + b * 32 + 16 + j] = KVALUES_MXFP4[(byte >> 4) as usize] * d;
                        }
                    }
                }
            }
        }
        GgufQuantType::Ternary158 => dequantize_ternary_158(raw, &mut out)?,
    }
    Ok(out)
}

pub fn f32_to_bf16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
        return 0x7FC0;
    }
    (bits.wrapping_add(0x7FFFu32 + ((bits >> 16) & 1)) >> 16) as u16
}

pub fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp == 255 {
        return sign | if mant != 0 { 0x7E00 } else { 0x7C00 };
    }
    let new_exp = exp - 112;
    if new_exp >= 31 {
        return sign | 0x7C00;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let full = mant | 0x0080_0000;
        let shift = (14 - new_exp) as u32;
        return sign | (((full + (1u32 << (shift - 1)) - 1 + ((full >> shift) & 1)) >> shift) as u16);
    }
    let rounded = mant + 0x0FFF + ((mant >> 13) & 1);
    if (rounded & 0x0080_0000) != 0 {
        if new_exp + 1 >= 31 { sign | 0x7C00 } else { sign | (((new_exp + 1) as u16) << 10) }
    } else {
        sign | ((new_exp as u16) << 10) | ((rounded >> 13) as u16)
    }
}

pub fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x03FF) as u32;
    let f_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let (mut m, mut e) = (mant, 113u32);
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | (e << 23) | ((m & 0x03FF) << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (mant << 13)
    } else {
        sign | ((exp + 112) << 23) | (mant << 13)
    };
    f32::from_bits(f_bits)
}
