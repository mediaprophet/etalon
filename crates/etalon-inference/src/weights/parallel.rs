//! Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.
use super::*;
use etalon_model::ggml::{
    GGML_TYPE_BF16, GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_FP8_E4M3, GGML_TYPE_IQ4_NL,
    GGML_TYPE_IQ4_XS, GGML_TYPE_MXFP4, GGML_TYPE_Q4_0, GGML_TYPE_Q4_K, GGML_TYPE_Q4_K_SOA,
    GGML_TYPE_Q5_0, GGML_TYPE_Q5_1, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0,
};
use rayon::prelude::*;

const MAX_FALLBACK_WIDTH: usize = 65_536;
const CHUNKS: usize = 512;
const TOP_K: usize = 128;
const ROWS_PER_CHUNK: usize = 2048;

const MXFP4_VALUES: [f32; 16] = [
    0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 0.0, -1.0, -2.0, -3.0, -4.0, -6.0, -8.0, -12.0,
];
const IQ4_VALUES: [f32; 16] = [
    -127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0, 1.0, 13.0, 25.0, 38.0, 53.0, 69.0,
    89.0, 113.0,
];

#[inline]
pub(super) fn supports_fused_dot(kind: u32) -> bool {
    matches!(
        kind,
        GGML_TYPE_F32
            | GGML_TYPE_F16
            | GGML_TYPE_BF16
            | GGML_TYPE_FP8_E4M3
            | GGML_TYPE_Q4_0
            | GGML_TYPE_Q5_0
            | GGML_TYPE_Q5_1
            | GGML_TYPE_MXFP4
            | GGML_TYPE_Q8_0
            | GGML_TYPE_Q4_K
            | GGML_TYPE_Q5_K
            | GGML_TYPE_Q4_K_SOA
            | GGML_TYPE_Q6_K
            | GGML_TYPE_IQ4_NL
            | GGML_TYPE_IQ4_XS
    )
}

#[inline]
fn f16_f32(lo: u8, hi: u8) -> f32 {
    half::f16::from_le_bytes([lo, hi]).to_f32()
}

#[inline]
fn fp8_e4m3_to_f32(byte: u8) -> f32 {
    let sign = if (byte & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = ((byte >> 3) & 0x0F) as i32;
    let mant = (byte & 0x07) as f32;
    if exp == 0 {
        sign * (1.0 / 64.0) * (mant / 8.0)
    } else if exp == 15 && (byte & 0x07) == 0x07 {
        0.0
    } else {
        sign * f32::from_bits(((exp + 120) as u32) << 23) * (1.0 + mant / 8.0)
    }
}

#[inline]
fn get_scale_min_k4(j: usize, scales: &[u8; 12]) -> (u8, u8) {
    if j < 4 {
        (scales[j] & 63, scales[j + 4] & 63)
    } else {
        (
            (scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4),
            (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4),
        )
    }
}

pub(super) fn fused_dot_row(
    raw: &[u8],
    kind: u32,
    width: usize,
    input: &[f32],
) -> Result<f32, TrunkNvmeError> {
    if input.len() < width {
        return Err(TrunkNvmeError::OutputTooSmall);
    }
    let x = &input[..width];
    match kind {
        GGML_TYPE_F32 => {
            if width.checked_mul(4).is_none_or(|need| raw.len() < need) {
                return Err(TrunkNvmeError::Dequantization);
            }
            let mut acc = [0.0f32; 8];
            let mut i = 0usize;
            while i + 8 <= width {
                for lane in 0..8 {
                    let o = (i + lane) * 4;
                    let w = f32::from_le_bytes([raw[o], raw[o + 1], raw[o + 2], raw[o + 3]]);
                    acc[lane] += w * x[i + lane];
                }
                i += 8;
            }
            let mut sum =
                (acc[0] + acc[1]) + (acc[2] + acc[3]) + (acc[4] + acc[5]) + (acc[6] + acc[7]);
            while i < width {
                let o = i * 4;
                sum += f32::from_le_bytes([raw[o], raw[o + 1], raw[o + 2], raw[o + 3]]) * x[i];
                i += 1;
            }
            Ok(sum)
        }
        GGML_TYPE_F16 => {
            if width.checked_mul(2).is_none_or(|need| raw.len() < need) {
                return Err(TrunkNvmeError::Dequantization);
            }
            let mut sum = 0.0f32;
            for (i, &xi) in x.iter().enumerate() {
                sum += f16_f32(raw[i * 2], raw[i * 2 + 1]) * xi;
            }
            Ok(sum)
        }
        GGML_TYPE_BF16 => {
            if width.checked_mul(2).is_none_or(|need| raw.len() < need) {
                return Err(TrunkNvmeError::Dequantization);
            }
            let mut sum = 0.0f32;
            for (i, &xi) in x.iter().enumerate() {
                let bits = u16::from_le_bytes([raw[i * 2], raw[i * 2 + 1]]);
                sum += f32::from_bits((bits as u32) << 16) * xi;
            }
            Ok(sum)
        }
        GGML_TYPE_FP8_E4M3 => {
            if raw.len() < width {
                return Err(TrunkNvmeError::Dequantization);
            }
            let mut sum = 0.0f32;
            for (i, &xi) in x.iter().enumerate() {
                sum += fp8_e4m3_to_f32(raw[i]) * xi;
            }
            Ok(sum)
        }
        GGML_TYPE_Q4_0 => dot_q4_0(raw, width, x),
        GGML_TYPE_Q5_0 => dot_q5_0(raw, width, x),
        GGML_TYPE_Q5_1 => dot_q5_1(raw, width, x),
        GGML_TYPE_MXFP4 => dot_mxfp4(raw, width, x),
        GGML_TYPE_Q8_0 => dot_q8_0(raw, width, x),
        GGML_TYPE_Q4_K => dot_q4_k(raw, width, x),
        GGML_TYPE_Q5_K => dot_q5_k(raw, width, x),
        GGML_TYPE_Q4_K_SOA => dot_q4_k_soa(raw, width, x),
        GGML_TYPE_Q6_K => dot_q6_k(raw, width, x),
        GGML_TYPE_IQ4_NL => dot_iq4_nl(raw, width, x),
        GGML_TYPE_IQ4_XS => dot_iq4_xs(raw, width, x),
        _ => Err(TrunkNvmeError::Dequantization),
    }
}

fn dot_q4_0(raw: &[u8], width: usize, x: &[f32]) -> Result<f32, TrunkNvmeError> {
    const BE: usize = 32;
    const BB: usize = 18;
    let blocks = width.div_ceil(BE);
    if raw.len() < blocks * BB {
        return Err(TrunkNvmeError::Dequantization);
    }
    let mut sum = 0.0f32;
    for b in 0..blocks {
        let bs = b * BB;
        let d = f16_f32(raw[bs], raw[bs + 1]);
        let base = b * BE;
        let mut bsum = 0.0f32;
        for j in 0..16 {
            let lo = base + j;
            if lo >= width {
                break;
            }
            let byte = raw[bs + 2 + j];
            bsum += (((byte & 0x0F) as i32 - 8) as f32) * x[lo];
            let hi = lo + 16;
            if hi < width {
                bsum += ((((byte >> 4) & 0x0F) as i32 - 8) as f32) * x[hi];
            }
        }
        sum += bsum * d;
    }
    Ok(sum)
}

fn dot_q5_0(raw: &[u8], width: usize, x: &[f32]) -> Result<f32, TrunkNvmeError> {
    const BE: usize = 32;
    const BB: usize = 22;
    let blocks = width.div_ceil(BE);
    if raw.len() < blocks * BB {
        return Err(TrunkNvmeError::Dequantization);
    }
    let mut sum = 0.0f32;
    for b in 0..blocks {
        let bs = b * BB;
        let d = f16_f32(raw[bs], raw[bs + 1]);
        let qh = u32::from_le_bytes([raw[bs + 2], raw[bs + 3], raw[bs + 4], raw[bs + 5]]);
        let qs = &raw[bs + 6..bs + 22];
        let base = b * BE;
        let mut bsum = 0.0f32;
        for (j, &byte) in qs.iter().enumerate() {
            let xh0 = ((qh >> j) << 4) & 0x10;
            let xh1 = ((qh >> (j + 16)) & 1) << 4;
            let lo = base + j;
            if lo < width {
                bsum += (((byte & 0x0F) as u32 | xh0) as i32 - 16) as f32 * x[lo];
            }
            let hi = lo + 16;
            if hi < width {
                bsum += (((byte >> 4) as u32 | xh1) as i32 - 16) as f32 * x[hi];
            }
        }
        sum += bsum * d;
    }
    Ok(sum)
}

fn dot_q5_1(raw: &[u8], width: usize, x: &[f32]) -> Result<f32, TrunkNvmeError> {
    const BE: usize = 32;
    const BB: usize = 24;
    let blocks = width.div_ceil(BE);
    if raw.len() < blocks * BB {
        return Err(TrunkNvmeError::Dequantization);
    }
    let mut sum = 0.0f32;
    for b in 0..blocks {
        let bs = b * BB;
        let d = f16_f32(raw[bs], raw[bs + 1]);
        let m = f16_f32(raw[bs + 2], raw[bs + 3]);
        let qh = u32::from_le_bytes([raw[bs + 4], raw[bs + 5], raw[bs + 6], raw[bs + 7]]);
        let qs = &raw[bs + 8..bs + 24];
        let base = b * BE;
        let (mut qsum, mut xsum) = (0.0f32, 0.0f32);
        for (j, &byte) in qs.iter().enumerate() {
            let xh0 = ((qh >> j) << 4) & 0x10;
            let xh1 = ((qh >> (j + 16)) & 1) << 4;
            let lo = base + j;
            if lo < width {
                qsum += ((byte & 0x0F) as u32 | xh0) as f32 * x[lo];
                xsum += x[lo];
            }
            let hi = lo + 16;
            if hi < width {
                qsum += ((byte >> 4) as u32 | xh1) as f32 * x[hi];
                xsum += x[hi];
            }
        }
        sum += qsum * d + xsum * m;
    }
    Ok(sum)
}

fn dot_mxfp4(raw: &[u8], width: usize, x: &[f32]) -> Result<f32, TrunkNvmeError> {
    const BE: usize = 32;
    const BB: usize = 17;
    let blocks = width.div_ceil(BE);
    if raw.len() < blocks * BB {
        return Err(TrunkNvmeError::Dequantization);
    }
    let mut sum = 0.0f32;
    for b in 0..blocks {
        let bs = b * BB;
        let e = raw[bs];
        let d = f32::from_bits(if e < 2 {
            0x0020_0000u32 << u32::from(e)
        } else {
            u32::from(e - 1) << 23
        });
        let base = b * BE;
        let mut bsum = 0.0f32;
        for (j, &byte) in raw[bs + 1..bs + 17].iter().enumerate() {
            let lo = base + j;
            if lo < width {
                bsum += MXFP4_VALUES[(byte & 0x0F) as usize] * x[lo];
            }
            let hi = lo + 16;
            if hi < width {
                bsum += MXFP4_VALUES[(byte >> 4) as usize] * x[hi];
            }
        }
        sum += bsum * d;
    }
    Ok(sum)
}

fn dot_q8_0(raw: &[u8], width: usize, x: &[f32]) -> Result<f32, TrunkNvmeError> {
    const BE: usize = 32;
    const BB: usize = 34;
    let blocks = width.div_ceil(BE);
    if raw.len() < blocks * BB {
        return Err(TrunkNvmeError::Dequantization);
    }
    let mut sum = 0.0f32;
    for b in 0..blocks {
        let bs = b * BB;
        let d = f16_f32(raw[bs], raw[bs + 1]);
        let base = b * BE;
        let elems = BE.min(width - base);
        let mut bsum = 0.0f32;
        for j in 0..elems {
            bsum += (raw[bs + 2 + j] as i8 as f32) * x[base + j];
        }
        sum += bsum * d;
    }
    Ok(sum)
}

fn dot_q4_k(raw: &[u8], width: usize, x: &[f32]) -> Result<f32, TrunkNvmeError> {
    const BE: usize = 256;
    const BB: usize = 144;
    let blocks = width.div_ceil(BE);
    if raw.len() < blocks * BB {
        return Err(TrunkNvmeError::Dequantization);
    }
    let mut sum = 0.0f32;
    let mut xi = 0usize;
    for b in 0..blocks {
        let blk = &raw[b * BB..(b + 1) * BB];
        let d = f16_f32(blk[0], blk[1]);
        let dmin = f16_f32(blk[2], blk[3]);
        let scales: [u8; 12] = blk[4..16].try_into().unwrap_or([0; 12]);
        let qs = &blk[16..144];
        let block_elems = BE.min(width - b * BE);
        let (mut q_off, mut is, mut j) = (0usize, 0usize, 0usize);
        while j < block_elems && xi < width {
            let (sc1, m1) = get_scale_min_k4(is, &scales);
            let (sc2, m2) = get_scale_min_k4(is + 1, &scales);
            let (d1, mn1) = (d * sc1 as f32, dmin * m1 as f32);
            let (d2, mn2) = (d * sc2 as f32, dmin * m2 as f32);
            let (mut qsum, mut xsum) = (0.0f32, 0.0f32);
            for l in 0..32 {
                if xi >= width || j >= block_elems {
                    break;
                }
                qsum += (qs[q_off + l] & 0x0F) as f32 * x[xi];
                xsum += x[xi];
                xi += 1;
                j += 1;
            }
            sum += d1 * qsum - mn1 * xsum;
            let (mut qsum, mut xsum) = (0.0f32, 0.0f32);
            for l in 0..32 {
                if xi >= width || j >= block_elems {
                    break;
                }
                qsum += (qs[q_off + l] >> 4) as f32 * x[xi];
                xsum += x[xi];
                xi += 1;
                j += 1;
            }
            sum += d2 * qsum - mn2 * xsum;
            q_off += 32;
            is += 2;
        }
    }
    Ok(sum)
}

fn dot_q5_k(raw: &[u8], width: usize, x: &[f32]) -> Result<f32, TrunkNvmeError> {
    const BE: usize = 256;
    const BB: usize = 176;
    let blocks = width.div_ceil(BE);
    if raw.len() < blocks * BB {
        return Err(TrunkNvmeError::Dequantization);
    }
    let mut sum = 0.0f32;
    let mut xi = 0usize;
    for b in 0..blocks {
        let blk = &raw[b * BB..(b + 1) * BB];
        let d = f16_f32(blk[0], blk[1]);
        let dmin = f16_f32(blk[2], blk[3]);
        let scales: [u8; 12] = blk[4..16].try_into().unwrap_or([0; 12]);
        let qh = &blk[16..48];
        let qs = &blk[48..176];
        let block_elems = BE.min(width - b * BE);
        let (mut q_off, mut is, mut j) = (0usize, 0usize, 0usize);
        while j < block_elems {
            let (sc0, mn0) = get_scale_min_k4(is, &scales);
            let (sc1, mn1) = get_scale_min_k4(is + 1, &scales);
            let (d0, m0) = (d * sc0 as f32, dmin * mn0 as f32);
            let (d1, m1) = (d * sc1 as f32, dmin * mn1 as f32);
            let (mut qsum, mut xsum) = (0.0f32, 0.0f32);
            for l in 0..32 {
                if j >= block_elems {
                    break;
                }
                let high = ((qh[l] >> is) & 1) << 4;
                qsum += ((qs[q_off + l] & 0x0F) | high) as f32 * x[xi];
                xsum += x[xi];
                xi += 1;
                j += 1;
            }
            sum += d0 * qsum - m0 * xsum;
            let (mut qsum, mut xsum) = (0.0f32, 0.0f32);
            for l in 0..32 {
                if j >= block_elems {
                    break;
                }
                let high = ((qh[l] >> (is + 1)) & 1) << 4;
                qsum += ((qs[q_off + l] >> 4) | high) as f32 * x[xi];
                xsum += x[xi];
                xi += 1;
                j += 1;
            }
            sum += d1 * qsum - m1 * xsum;
            q_off += 32;
            is += 2;
        }
    }
    Ok(sum)
}

fn dot_q4_k_soa(raw: &[u8], width: usize, x: &[f32]) -> Result<f32, TrunkNvmeError> {
    const BE: usize = 256;
    const BB: usize = 160;
    let blocks = width.div_ceil(BE);
    if raw.len() < blocks * BB {
        return Err(TrunkNvmeError::Dequantization);
    }
    let mut sum = 0.0f32;
    let mut xi = 0usize;
    for b in 0..blocks {
        let blk = &raw[b * BB..(b + 1) * BB];
        let qs = &blk[0..128];
        let mut q_off = 0usize;
        for g in 0..4 {
            let (sub0, sub1) = (g * 2, g * 2 + 1);
            let d0 = f16_f32(blk[128 + sub0 * 2], blk[129 + sub0 * 2]);
            let m0 = f16_f32(blk[144 + sub0 * 2], blk[145 + sub0 * 2]);
            let d1 = f16_f32(blk[128 + sub1 * 2], blk[129 + sub1 * 2]);
            let m1 = f16_f32(blk[144 + sub1 * 2], blk[145 + sub1 * 2]);
            let (mut qsum, mut xsum) = (0.0f32, 0.0f32);
            for l in 0..32 {
                if xi >= width {
                    return Ok(sum + d0 * qsum - m0 * xsum);
                }
                qsum += (qs[q_off + l] & 0x0F) as f32 * x[xi];
                xsum += x[xi];
                xi += 1;
            }
            sum += d0 * qsum - m0 * xsum;
            let (mut qsum, mut xsum) = (0.0f32, 0.0f32);
            for l in 0..32 {
                if xi >= width {
                    return Ok(sum + d1 * qsum - m1 * xsum);
                }
                qsum += (qs[q_off + l] >> 4) as f32 * x[xi];
                xsum += x[xi];
                xi += 1;
            }
            sum += d1 * qsum - m1 * xsum;
            q_off += 32;
        }
    }
    Ok(sum)
}

fn dot_q6_k(raw: &[u8], width: usize, x: &[f32]) -> Result<f32, TrunkNvmeError> {
    const BE: usize = 256;
    const BB: usize = 210;
    let blocks = width.div_ceil(BE);
    if raw.len() < blocks * BB {
        return Err(TrunkNvmeError::Dequantization);
    }
    let mut sum = 0.0f32;
    for b in 0..blocks {
        let blk = &raw[b * BB..(b + 1) * BB];
        let ql = &blk[0..128];
        let qh = &blk[128..192];
        let scales = &blk[192..208];
        let d = f16_f32(blk[208], blk[209]);
        let block_base = b * BE;
        let mut bsum = 0.0f32;
        for half in 0..2 {
            let (ql_off, qh_off, sc_off, y_off) = (half * 64, half * 32, half * 8, block_base + half * 128);
            for l in 0..32 {
                let is = l / 16;
                let hv = qh[qh_off + l];
                let q1 = ((ql[ql_off + l] & 0x0F) | ((hv & 3) << 4)) as i8 - 32;
                let q2 = ((ql[ql_off + l + 32] & 0x0F) | (((hv >> 2) & 3) << 4)) as i8 - 32;
                let q3 = ((ql[ql_off + l] >> 4) | (((hv >> 4) & 3) << 4)) as i8 - 32;
                let q4 = ((ql[ql_off + l + 32] >> 4) | (((hv >> 6) & 3) << 4)) as i8 - 32;
                let s0 = scales[sc_off + is] as i8 as f32;
                let s2 = scales[sc_off + is + 2] as i8 as f32;
                let s4 = scales[sc_off + is + 4] as i8 as f32;
                let s6 = scales[sc_off + is + 6] as i8 as f32;
                if y_off + l < width { bsum += s0 * q1 as f32 * x[y_off + l]; }
                if y_off + l + 32 < width { bsum += s2 * q2 as f32 * x[y_off + l + 32]; }
                if y_off + l + 64 < width { bsum += s4 * q3 as f32 * x[y_off + l + 64]; }
                if y_off + l + 96 < width { bsum += s6 * q4 as f32 * x[y_off + l + 96]; }
            }
        }
        sum += bsum * d;
    }
    Ok(sum)
}

fn dot_iq4_nl(raw: &[u8], width: usize, x: &[f32]) -> Result<f32, TrunkNvmeError> {
    const BE: usize = 32;
    const BB: usize = 18;
    let blocks = width.div_ceil(BE);
    if raw.len() < blocks * BB {
        return Err(TrunkNvmeError::Dequantization);
    }
    let mut sum = 0.0f32;
    for b in 0..blocks {
        let bs = b * BB;
        let d = f16_f32(raw[bs], raw[bs + 1]);
        let base = b * BE;
        let mut bsum = 0.0f32;
        for l in 0..16 {
            let p = raw[bs + 2 + l];
            let lo = base + l;
            if lo < width { bsum += IQ4_VALUES[(p & 0x0F) as usize] * x[lo]; }
            let hi = lo + 16;
            if hi < width { bsum += IQ4_VALUES[(p >> 4) as usize] * x[hi]; }
        }
        sum += bsum * d;
    }
    Ok(sum)
}

fn dot_iq4_xs(raw: &[u8], width: usize, x: &[f32]) -> Result<f32, TrunkNvmeError> {
    const BE: usize = 256;
    const BB: usize = 136;
    let blocks = width.div_ceil(BE);
    if raw.len() < blocks * BB {
        return Err(TrunkNvmeError::Dequantization);
    }
    let mut sum = 0.0f32;
    for b in 0..blocks {
        let blk = &raw[b * BB..(b + 1) * BB];
        let master = f16_f32(blk[0], blk[1]);
        let scales_h = u16::from_le_bytes([blk[2], blk[3]]);
        let scales_l = &blk[4..8];
        let qs = &blk[8..136];
        let base = b * BE;
        for g in 0..8 {
            let low = (scales_l[g / 2] >> (4 * (g % 2))) & 0x0F;
            let high = ((scales_h >> (2 * g)) & 0x03) as u8;
            let scale = master * (((low | (high << 4)) as i32 - 32) as f32);
            let q_base = g * 16;
            let y_base = base + g * 32;
            let mut gsum = 0.0f32;
            for l in 0..16 {
                let p = qs[q_base + l];
                let lo = y_base + l;
                if lo < width { gsum += IQ4_VALUES[(p & 0x0F) as usize] * x[lo]; }
                let hi = lo + 16;
                if hi < width { gsum += IQ4_VALUES[(p >> 4) as usize] * x[hi]; }
            }
            sum += gsum * scale;
        }
    }
    Ok(sum)
}

pub(super) struct ParallelScratch {
    workers: Vec<f32>,
    max_row_width: usize,
    worker_count: usize,
    partials: Vec<StreamedArgmax>,
}

impl ParallelScratch {
    pub(super) fn new() -> Self {
        Self {
            workers: Vec::new(),
            max_row_width: 0,
            worker_count: 0,
            partials: Vec::new(),
        }
    }

    pub(super) fn required_bytes() -> Result<usize, TrunkNvmeError> {
        Self::required_bytes_for_width(0)
    }

    pub(super) fn required_bytes_for_width(max_row_width: usize) -> Result<usize, TrunkNvmeError> {
        rayon::current_num_threads()
            .max(1)
            .checked_mul(max_row_width)
            .and_then(|n| n.checked_mul(4))
            .and_then(|n| n.checked_add(CHUNKS * TOP_K * core::mem::size_of::<StreamedArgmax>()))
            .ok_or(TrunkNvmeError::OffsetOverflow)
    }

    pub(super) fn prepare(&mut self, byte_budget: usize) -> Result<(), TrunkNvmeError> {
        self.prepare_for_width(0, byte_budget)
    }

    pub(super) fn prepare_for_width(
        &mut self,
        max_row_width: usize,
        byte_budget: usize,
    ) -> Result<(), TrunkNvmeError> {
        if max_row_width > MAX_FALLBACK_WIDTH {
            return Err(TrunkNvmeError::RawScratchTooSmall);
        }
        let workers = rayon::current_num_threads().max(1);
        let floats = workers
            .checked_mul(max_row_width)
            .ok_or(TrunkNvmeError::OffsetOverflow)?;
        let bytes = floats
            .checked_mul(4)
            .and_then(|n| n.checked_add(CHUNKS * TOP_K * core::mem::size_of::<StreamedArgmax>()))
            .ok_or(TrunkNvmeError::OffsetOverflow)?;
        if bytes > byte_budget {
            return Err(TrunkNvmeError::RawScratchTooSmall);
        }
        let mut worker_storage = Vec::new();
        if floats > 0 {
            worker_storage
                .try_reserve_exact(floats)
                .map_err(|_| TrunkNvmeError::RawScratchTooSmall)?;
            worker_storage.resize(floats, 0.0);
        }
        let mut partials = Vec::new();
        partials
            .try_reserve_exact(CHUNKS * TOP_K)
            .map_err(|_| TrunkNvmeError::RawScratchTooSmall)?;
        partials.resize(CHUNKS * TOP_K, empty());
        self.workers = worker_storage;
        self.max_row_width = max_row_width;
        self.worker_count = workers;
        self.partials = partials;
        Ok(())
    }

    pub(super) fn gemv(
        &mut self,
        bytes: &[u8],
        kind: u32,
        width: usize,
        row_bytes: usize,
        input: &[f32],
        output: &mut [f32],
    ) -> Result<bool, TrunkNvmeError> {
        if self.worker_count == 0 || output.is_empty() {
            return Ok(false);
        }
        let rows_per_worker = output.len().div_ceil(self.worker_count);
        if supports_fused_dot(kind) {
            output
                .par_chunks_mut(rows_per_worker)
                .enumerate()
                .try_for_each(|(worker, out)| {
                    for (index, slot) in out.iter_mut().enumerate() {
                        let start = (worker * rows_per_worker + index) * row_bytes;
                        *slot = fused_dot_row(&bytes[start..start + row_bytes], kind, width, input)?;
                    }
                    Ok::<(), TrunkNvmeError>(())
                })?;
            return Ok(true);
        }
        if self.max_row_width == 0 || width > self.max_row_width || self.workers.is_empty() {
            return Ok(false);
        }
        let stride = self.max_row_width;
        output
            .par_chunks_mut(rows_per_worker)
            .zip(self.workers.par_chunks_mut(stride))
            .enumerate()
            .try_for_each(|(worker, (out, scratch))| {
                for (index, slot) in out.iter_mut().enumerate() {
                    let start = (worker * rows_per_worker + index) * row_bytes;
                    etalon_model::ggml::dequantize_row_into(
                        &bytes[start..start + row_bytes],
                        kind,
                        width,
                        &mut scratch[..width],
                    )
                    .map_err(|_| TrunkNvmeError::Dequantization)?;
                    *slot = dot_f32(&scratch[..width], input);
                }
                Ok::<(), TrunkNvmeError>(())
            })?;
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn topk(
        &mut self,
        bytes: &[u8],
        kind: u32,
        width: usize,
        row_bytes: usize,
        input: &[f32],
        rows: usize,
        out: &mut [StreamedArgmax],
    ) -> Result<bool, TrunkNvmeError> {
        let k = out.len();
        if k == 0 || rows == 0 {
            return Ok(true);
        }
        let chunks = rows.div_ceil(ROWS_PER_CHUNK);
        if k > TOP_K || chunks > CHUNKS || self.worker_count == 0 {
            return Ok(false);
        }
        let chunks_per_worker = chunks.div_ceil(self.worker_count);
        let partials = &mut self.partials[..chunks * k];
        partials.fill(empty());
        if supports_fused_dot(kind) {
            partials
                .par_chunks_mut(chunks_per_worker * k)
                .enumerate()
                .try_for_each(|(worker, locals)| {
                    for (local_index, local) in locals.chunks_mut(k).enumerate() {
                        let chunk = worker * chunks_per_worker + local_index;
                        for row in chunk * ROWS_PER_CHUNK..((chunk + 1) * ROWS_PER_CHUNK).min(rows)
                        {
                            let start = row * row_bytes;
                            let logit =
                                fused_dot_row(&bytes[start..start + row_bytes], kind, width, input)?;
                            insert(
                                local,
                                StreamedArgmax {
                                    token_id: row as u32,
                                    logit,
                                },
                            );
                        }
                    }
                    Ok::<(), TrunkNvmeError>(())
                })?;
        } else {
            if self.max_row_width == 0 || width > self.max_row_width || self.workers.is_empty() {
                return Ok(false);
            }
            let stride = self.max_row_width;
            partials
                .par_chunks_mut(chunks_per_worker * k)
                .zip(self.workers.par_chunks_mut(stride))
                .enumerate()
                .try_for_each(|(worker, (locals, scratch))| {
                    for (local_index, local) in locals.chunks_mut(k).enumerate() {
                        let chunk = worker * chunks_per_worker + local_index;
                        for row in chunk * ROWS_PER_CHUNK..((chunk + 1) * ROWS_PER_CHUNK).min(rows)
                        {
                            let start = row * row_bytes;
                            etalon_model::ggml::dequantize_row_into(
                                &bytes[start..start + row_bytes],
                                kind,
                                width,
                                &mut scratch[..width],
                            )
                            .map_err(|_| TrunkNvmeError::Dequantization)?;
                            insert(
                                local,
                                StreamedArgmax {
                                    token_id: row as u32,
                                    logit: dot_f32(&scratch[..width], input),
                                },
                            );
                        }
                    }
                    Ok::<(), TrunkNvmeError>(())
                })?;
        }
        for &candidate in partials.iter() {
            if candidate.logit != f32::NEG_INFINITY {
                insert(out, candidate);
            }
        }
        Ok(true)
    }
}

fn empty() -> StreamedArgmax {
    StreamedArgmax {
        token_id: 0,
        logit: f32::NEG_INFINITY,
    }
}

pub(super) fn insert(out: &mut [StreamedArgmax], candidate: StreamedArgmax) {
    if candidate.logit <= out[out.len() - 1].logit {
        return;
    }
    let mut slot = out.len();
    while slot > 0 && candidate.logit > out[slot - 1].logit {
        slot -= 1;
    }
    if slot == out.len() {
        return;
    }
    for index in (slot + 1..out.len()).rev() {
        out[index] = out[index - 1];
    }
    out[slot] = candidate;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fused_dot_row_matches_dequantize_then_dot_for_all_ggml_formats() {
        let width = 260usize;
        let input: Vec<f32> = (0..width).map(|i| ((i as f32) * 0.17).sin() * 0.75).collect();
        let kinds = [
            GGML_TYPE_F32,
            GGML_TYPE_F16,
            GGML_TYPE_BF16,
            GGML_TYPE_FP8_E4M3,
            GGML_TYPE_Q4_0,
            GGML_TYPE_Q5_0,
            GGML_TYPE_Q5_1,
            GGML_TYPE_MXFP4,
            GGML_TYPE_Q8_0,
            GGML_TYPE_Q4_K,
            GGML_TYPE_Q5_K,
            GGML_TYPE_Q4_K_SOA,
            GGML_TYPE_Q6_K,
            GGML_TYPE_IQ4_NL,
            GGML_TYPE_IQ4_XS,
        ];
        for kind in kinds {
            assert!(supports_fused_dot(kind));
            let row_bytes = etalon_model::ggml::ggml_row_bytes(kind, width).unwrap();
            let mut raw = vec![0u8; row_bytes];
            for (i, byte) in raw.iter_mut().enumerate() {
                *byte = (i.wrapping_mul(37).wrapping_add(13)) as u8;
            }
            let scale = half::f16::from_f32(0.125).to_le_bytes();
            match kind {
                GGML_TYPE_F32 => {
                    for i in 0..width {
                        let v = ((i as f32) * 0.11).cos().to_le_bytes();
                        raw[i * 4..i * 4 + 4].copy_from_slice(&v);
                    }
                }
                GGML_TYPE_F16 => {
                    for i in 0..width {
                        let v = half::f16::from_f32(((i as f32) * 0.11).cos()).to_le_bytes();
                        raw[i * 2..i * 2 + 2].copy_from_slice(&v);
                    }
                }
                GGML_TYPE_BF16 => {
                    for i in 0..width {
                        let bits = ((((i as f32) * 0.11).cos()).to_bits() >> 16) as u16;
                        raw[i * 2..i * 2 + 2].copy_from_slice(&bits.to_le_bytes());
                    }
                }
                GGML_TYPE_Q4_0 | GGML_TYPE_Q5_0 | GGML_TYPE_Q5_1 | GGML_TYPE_Q8_0
                | GGML_TYPE_IQ4_NL => {
                    let bb = etalon_model::ggml::ggml_block_layout(kind).unwrap().block_bytes;
                    for b in 0..width.div_ceil(32) {
                        raw[b * bb..b * bb + 2].copy_from_slice(&scale);
                        if kind == GGML_TYPE_Q5_1 {
                            raw[b * bb + 2..b * bb + 4].copy_from_slice(&scale);
                        }
                    }
                }
                GGML_TYPE_Q4_K | GGML_TYPE_Q5_K | GGML_TYPE_IQ4_XS => {
                    let bb = etalon_model::ggml::ggml_block_layout(kind).unwrap().block_bytes;
                    for b in 0..width.div_ceil(256) {
                        raw[b * bb..b * bb + 2].copy_from_slice(&scale);
                        if kind != GGML_TYPE_IQ4_XS {
                            raw[b * bb + 2..b * bb + 4].copy_from_slice(&scale);
                        }
                    }
                }
                GGML_TYPE_Q4_K_SOA => {
                    for b in 0..width.div_ceil(256) {
                        let off = b * 160;
                        for j in 0..16 {
                            raw[off + 128 + j * 2..off + 130 + j * 2].copy_from_slice(&scale);
                        }
                    }
                }
                GGML_TYPE_Q6_K => {
                    for b in 0..width.div_ceil(256) {
                        raw[b * 210 + 208..b * 210 + 210].copy_from_slice(&scale);
                    }
                }
                _ => {}
            }
            let mut deq = vec![0.0f32; width];
            etalon_model::ggml::dequantize_row_into(&raw, kind, width, &mut deq).unwrap();
            let expected = dot_f32(&deq, &input);
            let actual = fused_dot_row(&raw, kind, width, &input).unwrap();
            let tol = 1e-4 * expected.abs().max(1.0);
            assert!(
                (actual - expected).abs() <= tol,
                "kind {kind}: fused {actual} != ref {expected}"
            );
            assert!(fused_dot_row(&raw[..row_bytes - 1], kind, width, &input).is_err());
        }
        assert!(!supports_fused_dot(9999));
    }

    #[test]
    fn parallel_scratch_sizes_to_requested_row_width() {
        let base = ParallelScratch::required_bytes().unwrap();
        let sized = ParallelScratch::required_bytes_for_width(256).unwrap();
        let legacy_64k = ParallelScratch::required_bytes_for_width(MAX_FALLBACK_WIDTH).unwrap();
        assert!(base < sized);
        assert!(sized < legacy_64k);
        let mut scratch = ParallelScratch::new();
        assert!(scratch.prepare_for_width(256, sized - 1).is_err());
        scratch.prepare_for_width(256, sized).unwrap();
        assert_eq!(scratch.max_row_width, 256);
        let mut empty_out: [StreamedArgmax; 0] = [];
        assert_eq!(scratch.topk(&[], etalon_model::ggml::GGML_TYPE_F32, 4, 16, &[0.0; 4], 1, &mut empty_out), Ok(true));
        let mut one_out = [empty()];
        assert_eq!(scratch.topk(&[], etalon_model::ggml::GGML_TYPE_F32, 4, 16, &[0.0; 4], 0, &mut one_out), Ok(true));
    }
}

