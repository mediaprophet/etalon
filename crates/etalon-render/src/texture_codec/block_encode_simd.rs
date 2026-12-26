//! Original native `HotZeroHeap` cross-ISA SIMD compressed texture block encoders.
//!
//! Copyright (c) 2026 Timothy Charles Holborn — CC BY-NC-ND 4.0.

use super::transcode::{clamp_u8, unpack_rgb565, EAC_ALPHA_MODIFIERS, ETC1_MODIFIERS};
use crate::spatial_math::simd::{SimdF32x4, SimdU32x4};

/// Errors returned by zero-heap block-compressed image encoders.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockEncodeError {
    ZeroDimensions,
    DimensionOverflow,
    InputBufferTooSmall { expected: usize, actual: usize },
    OutputBufferTooSmall { expected: usize, actual: usize },
}

impl core::fmt::Display for BlockEncodeError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::ZeroDimensions => write!(f, "texture encode: zero dimensions"),
            Self::DimensionOverflow => write!(f, "texture encode: dimension overflow"),
            Self::InputBufferTooSmall { expected, actual } => {
                write!(
                    f,
                    "texture encode: input buffer too small ({actual} < {expected})"
                )
            }
            Self::OutputBufferTooSmall { expected, actual } => {
                write!(
                    f,
                    "texture encode: output buffer too small ({actual} < {expected})"
                )
            }
        }
    }
}

impl std::error::Error for BlockEncodeError {}

/// Byte length required for a 16-byte-per-block (`BC3`, `BC5`, `EAC RG11`, `ETC2 RGBA8`) 2D image.
#[inline]
pub const fn compressed_16b_byte_len(width: u32, height: u32) -> Option<usize> {
    if width == 0 || height == 0 {
        return None;
    }
    let Some(bx) = width.checked_add(3) else {
        return None;
    };
    let Some(by) = height.checked_add(3) else {
        return None;
    };
    let blocks_x = (bx / 4) as usize;
    let blocks_y = (by / 4) as usize;
    let Some(total_blocks) = blocks_x.checked_mul(blocks_y) else {
        return None;
    };
    total_blocks.checked_mul(16)
}

#[inline]
fn validate_image_buffers(
    width: u32,
    height: u32,
    input_len: usize,
    input_stride: usize,
    out_len: usize,
) -> Result<(u32, u32, usize), BlockEncodeError> {
    if width == 0 || height == 0 {
        return Err(BlockEncodeError::ZeroDimensions);
    }
    let expected_in = (width as usize)
        .checked_mul(height as usize)
        .and_then(|px| px.checked_mul(input_stride))
        .ok_or(BlockEncodeError::DimensionOverflow)?;
    if input_len < expected_in {
        return Err(BlockEncodeError::InputBufferTooSmall {
            expected: expected_in,
            actual: input_len,
        });
    }
    let expected_out =
        compressed_16b_byte_len(width, height).ok_or(BlockEncodeError::DimensionOverflow)?;
    if out_len < expected_out {
        return Err(BlockEncodeError::OutputBufferTooSmall {
            expected: expected_out,
            actual: out_len,
        });
    }
    Ok((width.div_ceil(4), height.div_ceil(4), expected_out))
}

#[inline]
fn load_rows_u8(texels: &[u8; 16]) -> [SimdF32x4; 4] {
    [
        SimdF32x4::new(
            texels[0] as f32,
            texels[1] as f32,
            texels[2] as f32,
            texels[3] as f32,
        ),
        SimdF32x4::new(
            texels[4] as f32,
            texels[5] as f32,
            texels[6] as f32,
            texels[7] as f32,
        ),
        SimdF32x4::new(
            texels[8] as f32,
            texels[9] as f32,
            texels[10] as f32,
            texels[11] as f32,
        ),
        SimdF32x4::new(
            texels[12] as f32,
            texels[13] as f32,
            texels[14] as f32,
            texels[15] as f32,
        ),
    ]
}

#[inline]
fn load_rows_u16(texels: &[u16; 16]) -> [SimdF32x4; 4] {
    [
        SimdF32x4::new(
            texels[0] as f32,
            texels[1] as f32,
            texels[2] as f32,
            texels[3] as f32,
        ),
        SimdF32x4::new(
            texels[4] as f32,
            texels[5] as f32,
            texels[6] as f32,
            texels[7] as f32,
        ),
        SimdF32x4::new(
            texels[8] as f32,
            texels[9] as f32,
            texels[10] as f32,
            texels[11] as f32,
        ),
        SimdF32x4::new(
            texels[12] as f32,
            texels[13] as f32,
            texels[14] as f32,
            texels[15] as f32,
        ),
    ]
}

#[inline]
fn minmax_rows(rows: &[SimdF32x4; 4]) -> (f32, f32) {
    let mn = rows[0].min(rows[1]).min(rows[2].min(rows[3]));
    let mx = rows[0].max(rows[1]).max(rows[2].max(rows[3]));
    let min_v = mn.0[0].min(mn.0[1]).min(mn.0[2].min(mn.0[3]));
    let max_v = mx.0[0].max(mx.0[1]).max(mx.0[2].max(mx.0[3]));
    (min_v, max_v)
}

#[inline]
fn assign_8level_palette_simd(rows: &[SimdF32x4; 4], pal: &[f32; 8]) -> (f32, [u8; 16]) {
    let mut indices = [0u8; 16];
    let mut total_sse = 0.0_f32;
    let pal_vecs = [
        SimdF32x4::splat(pal[0]),
        SimdF32x4::splat(pal[1]),
        SimdF32x4::splat(pal[2]),
        SimdF32x4::splat(pal[3]),
        SimdF32x4::splat(pal[4]),
        SimdF32x4::splat(pal[5]),
        SimdF32x4::splat(pal[6]),
        SimdF32x4::splat(pal[7]),
    ];

    for (r, &row) in rows.iter().enumerate() {
        let mut best_err = SimdF32x4::splat(f32::MAX);
        let mut best_idx = SimdU32x4::ZERO;
        for (k, &pv) in pal_vecs.iter().enumerate() {
            let d = row.sub(pv);
            let e = d.mul(d);
            for lane in 0..4 {
                if e.0[lane] < best_err.0[lane] {
                    best_err.0[lane] = e.0[lane];
                    best_idx.0[lane] = k as u32;
                }
            }
        }
        total_sse += best_err.hadd();
        let base = r * 4;
        indices[base] = best_idx.0[0] as u8;
        indices[base + 1] = best_idx.0[1] as u8;
        indices[base + 2] = best_idx.0[2] as u8;
        indices[base + 3] = best_idx.0[3] as u8;
    }
    (total_sse, indices)
}

#[inline]
fn pack_48bit_le_3bit(indices: &[u8; 16]) -> [u8; 6] {
    let mut lo = SimdU32x4::ZERO;
    let mut hi = SimdU32x4::ZERO;
    for k in 0..4 {
        lo.0[k] = (indices[k * 2] as u32 & 7) | ((indices[k * 2 + 1] as u32 & 7) << 3);
        hi.0[k] = (indices[8 + k * 2] as u32 & 7) | ((indices[8 + k * 2 + 1] as u32 & 7) << 3);
    }
    let lo24 = lo.0[0] | lo.shl(6).0[1] | lo.shl(12).0[2] | lo.shl(18).0[3];
    let hi24 = hi.0[0] | hi.shl(6).0[1] | hi.shl(12).0[2] | hi.shl(18).0[3];
    [
        (lo24 & 0xFF) as u8,
        ((lo24 >> 8) & 0xFF) as u8,
        ((lo24 >> 16) & 0xFF) as u8,
        (hi24 & 0xFF) as u8,
        ((hi24 >> 8) & 0xFF) as u8,
        ((hi24 >> 16) & 0xFF) as u8,
    ]
}

#[inline]
fn pack_48bit_be_3bit_col_major(row_major_indices: &[u8; 16]) -> [u8; 6] {
    let mut bits = 0u64;
    for i in 0..16 {
        let x = i / 4;
        let y = i % 4;
        let idx = (row_major_indices[y * 4 + x] as u64) & 7;
        bits |= idx << (45 - i * 3);
    }
    let be = bits.to_be_bytes();
    [be[2], be[3], be[4], be[5], be[6], be[7]]
}

#[inline]
fn bc4_palette_f32(e0: u8, e1: u8) -> [f32; 8] {
    let mut pal = [e0 as f32, e1 as f32, 0.0, 0.0, 0.0, 0.0, 0.0, 255.0];
    if e0 > e1 {
        for j in 1..=6 {
            pal[1 + j] = (((7 - j) * e0 as usize + j * e1 as usize) / 7) as f32;
        }
    } else {
        for j in 1..=4 {
            pal[1 + j] = (((5 - j) * e0 as usize + j * e1 as usize) / 5) as f32;
        }
    }
    pal
}

/// Encode a single 4x4 UNORM8 channel block (`[u8; 16]`, row-major) into an 8-byte BC4 block
/// using `SimdF32x4` / `SimdU32x4` acceleration with zero heap allocations.
pub fn encode_bc4_channel_block(texels: &[u8; 16]) -> [u8; 8] {
    let rows = load_rows_u8(texels);
    let (min_f, max_f) = minmax_rows(&rows);
    let min_v = min_f as u8;
    let max_v = max_f as u8;
    if min_v == max_v {
        let mut block = [0u8; 8];
        block[0] = min_v;
        block[1] = min_v;
        return block;
    }

    let mut best_sse = f32::MAX;
    let mut best_e0 = max_v;
    let mut best_e1 = min_v;
    let mut best_idx = [0u8; 16];

    let mut eval_pair = |e0: u8, e1: u8| {
        let pal = bc4_palette_f32(e0, e1);
        let (sse, idxs) = assign_8level_palette_simd(&rows, &pal);
        if sse < best_sse {
            best_sse = sse;
            best_e0 = e0;
            best_e1 = e1;
            best_idx = idxs;
        }
    };

    // 1. 6-step mode (e0 > e1) from min/max + least-squares coordinate refinement.
    eval_pair(max_v, min_v);
    let mut cur_e0 = max_v;
    let mut cur_e1 = min_v;
    const BC4_6STEP_W: [f32; 8] = [
        0.0,
        1.0,
        1.0 / 7.0,
        2.0 / 7.0,
        3.0 / 7.0,
        4.0 / 7.0,
        5.0 / 7.0,
        6.0 / 7.0,
    ];
    for _ in 0..2 {
        let pal = bc4_palette_f32(cur_e0, cur_e1);
        let (_, idxs) = assign_8level_palette_simd(&rows, &pal);
        let mut saa = 0.0_f32;
        let mut sab = 0.0_f32;
        let mut sbb = 0.0_f32;
        let mut sax = 0.0_f32;
        let mut sbx = 0.0_f32;
        for r in 0..4 {
            let w_vec = SimdF32x4::new(
                BC4_6STEP_W[idxs[r * 4] as usize],
                BC4_6STEP_W[idxs[r * 4 + 1] as usize],
                BC4_6STEP_W[idxs[r * 4 + 2] as usize],
                BC4_6STEP_W[idxs[r * 4 + 3] as usize],
            );
            let a_vec = SimdF32x4::ONE.sub(w_vec);
            saa += a_vec.dot(a_vec);
            sab += a_vec.dot(w_vec);
            sbb += w_vec.dot(w_vec);
            sax += a_vec.dot(rows[r]);
            sbx += w_vec.dot(rows[r]);
        }
        let det = saa * sbb - sab * sab;
        if det <= 1.0e-5 {
            break;
        }
        let mut ne0 = ((sbb * sax - sab * sbx) / det).round().clamp(0.0, 255.0) as u8;
        let mut ne1 = ((saa * sbx - sab * sax) / det).round().clamp(0.0, 255.0) as u8;
        if ne0 < ne1 {
            core::mem::swap(&mut ne0, &mut ne1);
        }
        if ne0 > ne1 {
            eval_pair(ne0, ne1);
            cur_e0 = ne0;
            cur_e1 = ne1;
        }
    }

    // 2. 4-step + 0/255 mode (e0 <= e1) for sharp coverage / silhouette edges.
    let mut ilo = 255u8;
    let mut ihi = 0u8;
    let mut has_interior = false;
    for &v in texels {
        if v > 0 && v < 255 {
            ilo = ilo.min(v);
            ihi = ihi.max(v);
            has_interior = true;
        }
    }
    if has_interior && ilo <= ihi {
        eval_pair(ilo, ihi);
    }

    let packed = pack_48bit_le_3bit(&best_idx);
    [
        best_e0, best_e1, packed[0], packed[1], packed[2], packed[3], packed[4], packed[5],
    ]
}

/// Encode a single 4x4 `[R, G]` UNORM8 tile into a 16-byte BC5 block (`Bc5RgUnorm`).
#[inline]
pub fn encode_bc5_block(rg_texels: &[[u8; 2]; 16]) -> [u8; 16] {
    let mut r = [0u8; 16];
    let mut g = [0u8; 16];
    for i in 0..16 {
        r[i] = rg_texels[i][0];
        g[i] = rg_texels[i][1];
    }
    let rb = encode_bc4_channel_block(&r);
    let gb = encode_bc4_channel_block(&g);
    let mut out = [0u8; 16];
    out[0..8].copy_from_slice(&rb);
    out[8..16].copy_from_slice(&gb);
    out
}

/// Encode a tightly packed `[R, G]` UNORM8 image (`width * height * 2` bytes) into BC5 blocks.
pub fn encode_bc5_image_into(
    rg8: &[u8],
    width: u32,
    height: u32,
    out: &mut [u8],
) -> Result<usize, BlockEncodeError> {
    let (blocks_x, blocks_y, out_bytes) =
        validate_image_buffers(width, height, rg8.len(), 2, out.len())?;
    let mut tile = [[0u8; 2]; 16];
    let mut offset = 0usize;
    for by in 0..blocks_y {
        for bx in 0..blocks_x {
            for py in 0..4 {
                let y = (by * 4 + py).min(height - 1) as usize;
                for px in 0..4 {
                    let x = (bx * 4 + px).min(width - 1) as usize;
                    let src = (y * width as usize + x) * 2;
                    tile[py as usize * 4 + px as usize] = [rg8[src], rg8[src + 1]];
                }
            }
            let block = encode_bc5_block(&tile);
            out[offset..offset + 16].copy_from_slice(&block);
            offset += 16;
        }
    }
    Ok(out_bytes)
}

/// Encode `[R, G]` channels directly from a tightly packed RGBA8 image (`width * height * 4` bytes)
/// into BC5 blocks (zero intermediate allocation).
pub fn encode_bc5_from_rgba8_into(
    rgba8: &[u8],
    width: u32,
    height: u32,
    out: &mut [u8],
) -> Result<usize, BlockEncodeError> {
    let (blocks_x, blocks_y, out_bytes) =
        validate_image_buffers(width, height, rgba8.len(), 4, out.len())?;
    let mut tile = [[0u8; 2]; 16];
    let mut offset = 0usize;
    for by in 0..blocks_y {
        for bx in 0..blocks_x {
            for py in 0..4 {
                let y = (by * 4 + py).min(height - 1) as usize;
                for px in 0..4 {
                    let x = (bx * 4 + px).min(width - 1) as usize;
                    let src = (y * width as usize + x) * 4;
                    tile[py as usize * 4 + px as usize] = [rgba8[src], rgba8[src + 1]];
                }
            }
            let block = encode_bc5_block(&tile);
            out[offset..offset + 16].copy_from_slice(&block);
            offset += 16;
        }
    }
    Ok(out_bytes)
}

#[inline]
fn pack_rgb565(rgb: [f32; 3]) -> u16 {
    let r = (rgb[0] * (31.0 / 255.0)).round().clamp(0.0, 31.0) as u16;
    let g = (rgb[1] * (63.0 / 255.0)).round().clamp(0.0, 63.0) as u16;
    let b = (rgb[2] * (31.0 / 255.0)).round().clamp(0.0, 31.0) as u16;
    (r << 11) | (g << 5) | b
}

#[inline]
fn bc1_4color_palette_f32(c0: u16, c1: u16) -> [[f32; 3]; 4] {
    let p0 = unpack_rgb565(c0);
    let p1 = unpack_rgb565(c1);
    let f0 = [p0[0] as f32, p0[1] as f32, p0[2] as f32];
    let f1 = [p1[0] as f32, p1[1] as f32, p1[2] as f32];
    if c0 == c1 {
        return [f0, f0, f0, f0];
    }
    let f2 = [
        ((2 * p0[0] as u16 + p1[0] as u16) / 3) as f32,
        ((2 * p0[1] as u16 + p1[1] as u16) / 3) as f32,
        ((2 * p0[2] as u16 + p1[2] as u16) / 3) as f32,
    ];
    let f3 = [
        ((p0[0] as u16 + 2 * p1[0] as u16) / 3) as f32,
        ((p0[1] as u16 + 2 * p1[1] as u16) / 3) as f32,
        ((p0[2] as u16 + 2 * p1[2] as u16) / 3) as f32,
    ];
    [f0, f1, f2, f3]
}

#[inline]
fn eval_bc3_color_simd(
    r_rows: &[SimdF32x4; 4],
    g_rows: &[SimdF32x4; 4],
    b_rows: &[SimdF32x4; 4],
    c0: u16,
    c1: u16,
) -> (u16, u16, f32, [u8; 16]) {
    let (e0, e1) = if c0 < c1 { (c1, c0) } else { (c0, c1) };
    let pal = bc1_4color_palette_f32(e0, e1);
    if e0 == e1 {
        let pr = SimdF32x4::splat(pal[0][0]);
        let pg = SimdF32x4::splat(pal[0][1]);
        let pb = SimdF32x4::splat(pal[0][2]);
        let mut sse = 0.0_f32;
        for row in 0..4 {
            let dr = r_rows[row].sub(pr);
            let dg = g_rows[row].sub(pg);
            let db = b_rows[row].sub(pb);
            let e = dr.mul(dr).add(dg.mul(dg)).add(db.mul(db));
            sse += e.hadd();
        }
        return (e0, e1, sse, [0u8; 16]);
    }
    let pr = [
        SimdF32x4::splat(pal[0][0]),
        SimdF32x4::splat(pal[1][0]),
        SimdF32x4::splat(pal[2][0]),
        SimdF32x4::splat(pal[3][0]),
    ];
    let pg = [
        SimdF32x4::splat(pal[0][1]),
        SimdF32x4::splat(pal[1][1]),
        SimdF32x4::splat(pal[2][1]),
        SimdF32x4::splat(pal[3][1]),
    ];
    let pb = [
        SimdF32x4::splat(pal[0][2]),
        SimdF32x4::splat(pal[1][2]),
        SimdF32x4::splat(pal[2][2]),
        SimdF32x4::splat(pal[3][2]),
    ];

    let mut total_sse = 0.0_f32;
    let mut idxs = [0u8; 16];
    for row in 0..4 {
        let mut best_e = SimdF32x4::splat(f32::MAX);
        let mut best_k = SimdU32x4::ZERO;
        for k in 0..4 {
            let dr = r_rows[row].sub(pr[k]);
            let dg = g_rows[row].sub(pg[k]);
            let db = b_rows[row].sub(pb[k]);
            let e = dr.mul_add(dr, dg.mul_add(dg, db.mul(db)));
            for lane in 0..4 {
                if e.0[lane] < best_e.0[lane] {
                    best_e.0[lane] = e.0[lane];
                    best_k.0[lane] = k as u32;
                }
            }
        }
        total_sse += best_e.hadd();
        let base = row * 4;
        idxs[base] = best_k.0[0] as u8;
        idxs[base + 1] = best_k.0[1] as u8;
        idxs[base + 2] = best_k.0[2] as u8;
        idxs[base + 3] = best_k.0[3] as u8;
    }
    (e0, e1, total_sse, idxs)
}

fn encode_bc3_color_block(rgba: &[[u8; 4]; 16]) -> [u8; 8] {
    let mut r_rows = [SimdF32x4::ZERO; 4];
    let mut g_rows = [SimdF32x4::ZERO; 4];
    let mut b_rows = [SimdF32x4::ZERO; 4];
    for row in 0..4 {
        let s = row * 4;
        r_rows[row] = SimdF32x4::new(
            rgba[s][0] as f32,
            rgba[s + 1][0] as f32,
            rgba[s + 2][0] as f32,
            rgba[s + 3][0] as f32,
        );
        g_rows[row] = SimdF32x4::new(
            rgba[s][1] as f32,
            rgba[s + 1][1] as f32,
            rgba[s + 2][1] as f32,
            rgba[s + 3][1] as f32,
        );
        b_rows[row] = SimdF32x4::new(
            rgba[s][2] as f32,
            rgba[s + 1][2] as f32,
            rgba[s + 2][2] as f32,
            rgba[s + 3][2] as f32,
        );
    }

    let (min_r, max_r) = minmax_rows(&r_rows);
    let (min_g, max_g) = minmax_rows(&g_rows);
    let (min_b, max_b) = minmax_rows(&b_rows);

    let mut best_c0 = pack_rgb565([max_r, max_g, max_b]);
    let mut best_c1 = pack_rgb565([min_r, min_g, min_b]);
    if (max_r - min_r) == 0.0 && (max_g - min_g) == 0.0 && (max_b - min_b) == 0.0 {
        let mut out = [0u8; 8];
        out[0..2].copy_from_slice(&best_c0.to_le_bytes());
        out[2..4].copy_from_slice(&best_c0.to_le_bytes());
        return out;
    }

    let (c0_bb, c1_bb, mut best_sse, mut best_idx) =
        eval_bc3_color_simd(&r_rows, &g_rows, &b_rows, best_c0, best_c1);
    best_c0 = c0_bb;
    best_c1 = c1_bb;

    // Bounding-box inset endpoints (1/16 inward inset).
    let inset_r = (max_r - min_r) * (1.0 / 16.0);
    let inset_g = (max_g - min_g) * (1.0 / 16.0);
    let inset_b = (max_b - min_b) * (1.0 / 16.0);
    let (ic0, ic1, inset_sse, iidx) = eval_bc3_color_simd(
        &r_rows,
        &g_rows,
        &b_rows,
        pack_rgb565([max_r - inset_r, max_g - inset_g, max_b - inset_b]),
        pack_rgb565([min_r + inset_r, min_g + inset_g, min_b + inset_b]),
    );
    if inset_sse < best_sse {
        best_sse = inset_sse;
        best_c0 = ic0;
        best_c1 = ic1;
        best_idx = iidx;
    }

    // Principal-axis power iteration over centered 3x3 covariance.
    const INV_16: f32 = 1.0 / 16.0;
    let mean_r =
        (r_rows[0].hadd() + r_rows[1].hadd() + r_rows[2].hadd() + r_rows[3].hadd()) * INV_16;
    let mean_g =
        (g_rows[0].hadd() + g_rows[1].hadd() + g_rows[2].hadd() + g_rows[3].hadd()) * INV_16;
    let mean_b =
        (b_rows[0].hadd() + b_rows[1].hadd() + b_rows[2].hadd() + b_rows[3].hadd()) * INV_16;
    let mr = SimdF32x4::splat(mean_r);
    let mg = SimdF32x4::splat(mean_g);
    let mb = SimdF32x4::splat(mean_b);

    let (mut crr, mut crg, mut crb, mut cgg, mut cgb, mut cbb) =
        (0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32);
    for row in 0..4 {
        let dr = r_rows[row].sub(mr);
        let dg = g_rows[row].sub(mg);
        let db = b_rows[row].sub(mb);
        crr += dr.dot(dr);
        crg += dr.dot(dg);
        crb += dr.dot(db);
        cgg += dg.dot(dg);
        cgb += dg.dot(db);
        cbb += db.dot(db);
    }
    let mut ax = max_r - min_r;
    let mut ay = max_g - min_g;
    let mut az = max_b - min_b;
    let diag = (ax * ax + ay * ay + az * az).sqrt();
    if diag > 1.0e-5 {
        ax /= diag;
        ay /= diag;
        az /= diag;
    } else {
        ax = 1.0;
        ay = 0.0;
        az = 0.0;
    }
    for _ in 0..6 {
        let nx = crr * ax + crg * ay + crb * az;
        let ny = crg * ax + cgg * ay + cgb * az;
        let nz = crb * ax + cgb * ay + cbb * az;
        let norm = (nx * nx + ny * ny + nz * nz).sqrt();
        if norm > 1.0e-6 {
            ax = nx / norm;
            ay = ny / norm;
            az = nz / norm;
        }
    }
    let vax = SimdF32x4::splat(ax);
    let vay = SimdF32x4::splat(ay);
    let vaz = SimdF32x4::splat(az);
    let mut t_rows = [SimdF32x4::ZERO; 4];
    for row in 0..4 {
        let dr = r_rows[row].sub(mr);
        let dg = g_rows[row].sub(mg);
        let db = b_rows[row].sub(mb);
        t_rows[row] = dr.mul_add(vax, dg.mul_add(vay, db.mul(vaz)));
    }
    let (t_min, t_max) = minmax_rows(&t_rows);
    let pa0 = [
        (mean_r + t_max * ax).clamp(0.0, 255.0),
        (mean_g + t_max * ay).clamp(0.0, 255.0),
        (mean_b + t_max * az).clamp(0.0, 255.0),
    ];
    let pa1 = [
        (mean_r + t_min * ax).clamp(0.0, 255.0),
        (mean_g + t_min * ay).clamp(0.0, 255.0),
        (mean_b + t_min * az).clamp(0.0, 255.0),
    ];
    let (pc0, pc1, psse, pidx) = eval_bc3_color_simd(
        &r_rows,
        &g_rows,
        &b_rows,
        pack_rgb565(pa0),
        pack_rgb565(pa1),
    );
    if psse < best_sse {
        best_sse = psse;
        best_c0 = pc0;
        best_c1 = pc1;
        best_idx = pidx;
    }

    // 2-step least-squares endpoint refinement in SimdF32x4.
    const BC1_W: [f32; 4] = [0.0, 1.0, 1.0 / 3.0, 2.0 / 3.0];
    for _ in 0..2 {
        if best_c0 == best_c1 {
            break;
        }
        let mut saa = 0.0_f32;
        let mut sab = 0.0_f32;
        let mut sbb = 0.0_f32;
        let (mut sar, mut sbr) = (0.0_f32, 0.0_f32);
        let (mut sag, mut sbg) = (0.0_f32, 0.0_f32);
        let (mut sab_b, mut sbb_b) = (0.0_f32, 0.0_f32);
        for row in 0..4 {
            let w_vec = SimdF32x4::new(
                BC1_W[best_idx[row * 4] as usize],
                BC1_W[best_idx[row * 4 + 1] as usize],
                BC1_W[best_idx[row * 4 + 2] as usize],
                BC1_W[best_idx[row * 4 + 3] as usize],
            );
            let a_vec = SimdF32x4::ONE.sub(w_vec);
            saa += a_vec.dot(a_vec);
            sab += a_vec.dot(w_vec);
            sbb += w_vec.dot(w_vec);
            sar += a_vec.dot(r_rows[row]);
            sbr += w_vec.dot(r_rows[row]);
            sag += a_vec.dot(g_rows[row]);
            sbg += w_vec.dot(g_rows[row]);
            sab_b += a_vec.dot(b_rows[row]);
            sbb_b += w_vec.dot(b_rows[row]);
        }
        let det = saa * sbb - sab * sab;
        if det <= 1.0e-5 {
            break;
        }
        let inv_det = 1.0 / det;
        let ne0 = [
            ((sbb * sar - sab * sbr) * inv_det).clamp(0.0, 255.0),
            ((sbb * sag - sab * sbg) * inv_det).clamp(0.0, 255.0),
            ((sbb * sab_b - sab * sbb_b) * inv_det).clamp(0.0, 255.0),
        ];
        let ne1 = [
            ((saa * sbr - sab * sar) * inv_det).clamp(0.0, 255.0),
            ((saa * sbg - sab * sag) * inv_det).clamp(0.0, 255.0),
            ((saa * sbb_b - sab * sab_b) * inv_det).clamp(0.0, 255.0),
        ];
        let (lc0, lc1, lsse, lidx) = eval_bc3_color_simd(
            &r_rows,
            &g_rows,
            &b_rows,
            pack_rgb565(ne0),
            pack_rgb565(ne1),
        );
        if lsse < best_sse {
            best_sse = lsse;
            best_c0 = lc0;
            best_c1 = lc1;
            best_idx = lidx;
        } else {
            break;
        }
    }

    let mut selector_rows = SimdU32x4::ZERO;
    for r in 0..4 {
        let base = r * 4;
        selector_rows.0[r] = (best_idx[base] as u32 & 3)
            | ((best_idx[base + 1] as u32 & 3) << 2)
            | ((best_idx[base + 2] as u32 & 3) << 4)
            | ((best_idx[base + 3] as u32 & 3) << 6);
    }
    let selector_u32 = selector_rows.0[0]
        | selector_rows.shl(8).0[1]
        | selector_rows.shl(16).0[2]
        | selector_rows.shl(24).0[3];
    let mut out = [0u8; 8];
    out[0..2].copy_from_slice(&best_c0.to_le_bytes());
    out[2..4].copy_from_slice(&best_c1.to_le_bytes());
    out[4..8].copy_from_slice(&selector_u32.to_le_bytes());
    out
}

/// Encode a single 4x4 RGBA8 tile into a 16-byte BC3 block (`Bc3RgbaUnorm`).
#[inline]
pub fn encode_bc3_block(rgba_texels: &[[u8; 4]; 16]) -> [u8; 16] {
    let mut alphas = [0u8; 16];
    for i in 0..16 {
        alphas[i] = rgba_texels[i][3];
    }
    let alpha_block = encode_bc4_channel_block(&alphas);
    let color_block = encode_bc3_color_block(rgba_texels);
    let mut out = [0u8; 16];
    out[0..8].copy_from_slice(&alpha_block);
    out[8..16].copy_from_slice(&color_block);
    out
}

/// Encode a tightly packed RGBA8 image (`width * height * 4` bytes) into BC3 blocks.
pub fn encode_bc3_image_into(
    rgba8: &[u8],
    width: u32,
    height: u32,
    out: &mut [u8],
) -> Result<usize, BlockEncodeError> {
    let (blocks_x, blocks_y, out_bytes) =
        validate_image_buffers(width, height, rgba8.len(), 4, out.len())?;
    let mut tile = [[0u8; 4]; 16];
    let mut offset = 0usize;
    for by in 0..blocks_y {
        for bx in 0..blocks_x {
            for py in 0..4 {
                let y = (by * 4 + py).min(height - 1) as usize;
                for px in 0..4 {
                    let x = (bx * 4 + px).min(width - 1) as usize;
                    let src = (y * width as usize + x) * 4;
                    tile[py as usize * 4 + px as usize] =
                        [rgba8[src], rgba8[src + 1], rgba8[src + 2], rgba8[src + 3]];
                }
            }
            let block = encode_bc3_block(&tile);
            out[offset..offset + 16].copy_from_slice(&block);
            offset += 16;
        }
    }
    Ok(out_bytes)
}

#[inline]
fn eac11_palette_f32(base: u8, mult: u8, table_idx: usize) -> [f32; 8] {
    let step = if mult == 0 { 1 } else { mult as i32 * 8 };
    let b = base as i32 * 8 + 4;
    let mut pal = [0.0_f32; 8];
    for k in 0..8 {
        let v = (b + EAC_ALPHA_MODIFIERS[table_idx][k] as i32 * step).clamp(0, 2047);
        pal[k] = v as f32;
    }
    pal
}

/// Encode a single 4x4 11-bit linear `[0..=2047]` channel block (row-major) into an 8-byte
/// big-endian EAC R11 UNORM block per Khronos OpenGL ES 3.0 §C.2.2.
pub fn encode_eac_r11_channel_block(texels_11bit: &[u16; 16]) -> [u8; 8] {
    let mut clamped = [0u16; 16];
    for i in 0..16 {
        clamped[i] = texels_11bit[i].min(2047);
    }
    let rows = load_rows_u16(&clamped);
    let (min_f, max_f) = minmax_rows(&rows);
    let lo = min_f as i32;
    let hi = max_f as i32;

    if lo == hi {
        let base = (lo / 8).clamp(0, 255) as u8;
        let residual = lo - (base as i32 * 8 + 4);
        for (tbl, mods) in EAC_ALPHA_MODIFIERS.iter().enumerate() {
            for (idx, &m) in mods.iter().enumerate() {
                if m as i32 == residual {
                    let packed = pack_48bit_be_3bit_col_major(&[idx as u8; 16]);
                    return [
                        base, tbl as u8, packed[0], packed[1], packed[2], packed[3], packed[4],
                        packed[5],
                    ];
                }
            }
        }
    }

    let span = hi - lo;
    let mut best = (f32::MAX, 0u8, 1u8, 0usize, [0u8; 16]);

    let eval_cand = |best: &mut (f32, u8, u8, usize, [u8; 16]), base: i32, mult: u8, tbl: usize| {
        let b = base.clamp(0, 255) as u8;
        let pal = eac11_palette_f32(b, mult, tbl);
        let (sse, idxs) = assign_8level_palette_simd(&rows, &pal);
        if sse < best.0 {
            *best = (sse, b, mult, tbl, idxs);
        }
    };

    for (tbl, mods) in EAC_ALPHA_MODIFIERS.iter().enumerate() {
        let m_min = mods[3] as i32;
        let m_max = mods[7] as i32;
        let w = (m_max - m_min).max(1);
        let mut mults = [u8::MAX; 4];
        let mut mult_count = 0usize;
        if span <= 40 {
            mults[mult_count] = 0;
            mult_count += 1;
        }
        let m0 = ((span as f32 / (8.0 * w as f32)).round() as i32).clamp(1, 15) as u8;
        mults[mult_count] = m0;
        mult_count += 1;
        if m0 > 1 {
            mults[mult_count] = m0 - 1;
            mult_count += 1;
        }
        if m0 < 15 {
            mults[mult_count] = m0 + 1;
            mult_count += 1;
        }
        for &mult in &mults[..mult_count] {
            let step = if mult == 0 { 1 } else { mult as i32 * 8 };
            let b_mid =
                (((lo + hi) as f32 * 0.5 - 4.0 - (m_min + m_max) as f32 * 0.5 * step as f32) / 8.0)
                    .round() as i32;
            eval_cand(&mut best, b_mid, mult, tbl);
            if lo == 0 {
                let b_lo = ((-4.0 - (m_min * step) as f32) / 8.0).round() as i32;
                eval_cand(&mut best, b_lo, mult, tbl);
            }
            if hi == 2047 {
                let b_hi = ((2047.0 - 4.0 - (m_max * step) as f32) / 8.0).round() as i32;
                eval_cand(&mut best, b_hi, mult, tbl);
            }
        }
    }

    let b0 = best.1 as i32;
    let m0 = best.2;
    let t0 = best.3;
    for db in [-2, -1, 1, 2] {
        eval_cand(&mut best, b0 + db, m0, t0);
    }

    let (_, best_base, best_mult, best_tbl, best_idx) = best;
    let packed = pack_48bit_be_3bit_col_major(&best_idx);
    [
        best_base,
        ((best_mult & 0x0F) << 4) | (best_tbl as u8 & 0x0F),
        packed[0],
        packed[1],
        packed[2],
        packed[3],
        packed[4],
        packed[5],
    ]
}

/// Encode a 4x4 tile of 11-bit linear `[R, G]` pairs (`[0..=2047]`) into a 16-byte EAC RG11 block.
#[inline]
pub fn encode_eac_rg11_block(rg_texels_11bit: &[[u16; 2]; 16]) -> [u8; 16] {
    let mut r = [0u16; 16];
    let mut g = [0u16; 16];
    for i in 0..16 {
        r[i] = rg_texels_11bit[i][0];
        g[i] = rg_texels_11bit[i][1];
    }
    let rb = encode_eac_r11_channel_block(&r);
    let gb = encode_eac_r11_channel_block(&g);
    let mut out = [0u8; 16];
    out[0..8].copy_from_slice(&rb);
    out[8..16].copy_from_slice(&gb);
    out
}

/// Encode a 2D array of 11-bit `[R, G]` pairs (`[0..=2047]`) into EAC RG11 blocks.
pub fn encode_eac_rg11_image_into(
    rg11: &[[u16; 2]],
    width: u32,
    height: u32,
    out: &mut [u8],
) -> Result<usize, BlockEncodeError> {
    let (blocks_x, blocks_y, out_bytes) =
        validate_image_buffers(width, height, rg11.len(), 1, out.len())?;
    let mut tile = [[0u16; 2]; 16];
    let mut offset = 0usize;
    for by in 0..blocks_y {
        for bx in 0..blocks_x {
            for py in 0..4 {
                let y = (by * 4 + py).min(height - 1) as usize;
                for px in 0..4 {
                    let x = (bx * 4 + px).min(width - 1) as usize;
                    tile[py as usize * 4 + px as usize] = rg11[y * width as usize + x];
                }
            }
            let block = encode_eac_rg11_block(&tile);
            out[offset..offset + 16].copy_from_slice(&block);
            offset += 16;
        }
    }
    Ok(out_bytes)
}

/// Encode a tightly packed `[R, G]` UNORM8 image (`width * height * 2` bytes) into EAC RG11
/// blocks by promoting 8-bit values to 11-bit `[0..=2047]`.
pub fn encode_eac_rg11_from_rg8_into(
    rg8: &[u8],
    width: u32,
    height: u32,
    out: &mut [u8],
) -> Result<usize, BlockEncodeError> {
    let (blocks_x, blocks_y, out_bytes) =
        validate_image_buffers(width, height, rg8.len(), 2, out.len())?;
    let mut tile = [[0u16; 2]; 16];
    let mut offset = 0usize;
    for by in 0..blocks_y {
        for bx in 0..blocks_x {
            for py in 0..4 {
                let y = (by * 4 + py).min(height - 1) as usize;
                for px in 0..4 {
                    let x = (bx * 4 + px).min(width - 1) as usize;
                    let src = (y * width as usize + x) * 2;
                    tile[py as usize * 4 + px as usize] = [
                        ((rg8[src] as u16) * 2047 + 127) / 255,
                        ((rg8[src + 1] as u16) * 2047 + 127) / 255,
                    ];
                }
            }
            let block = encode_eac_rg11_block(&tile);
            out[offset..offset + 16].copy_from_slice(&block);
            offset += 16;
        }
    }
    Ok(out_bytes)
}

#[inline]
fn eac_alpha_palette_f32(base: u8, mult: u8, table_idx: usize) -> [f32; 8] {
    let m = mult as i32;
    let b = base as i32;
    let mut pal = [0.0_f32; 8];
    for k in 0..8 {
        let mod_v = EAC_ALPHA_MODIFIERS[table_idx][k] as i32;
        pal[k] = clamp_u8(b + mod_v * m) as f32;
    }
    pal
}

fn encode_eac_alpha_block(alphas: &[u8; 16]) -> [u8; 8] {
    let rows = load_rows_u8(alphas);
    let (min_f, max_f) = minmax_rows(&rows);
    let lo = min_f as i32;
    let hi = max_f as i32;

    if lo == hi {
        // Table 13 index 4 has modifier == 0, invariant across hardware and decoder.
        let packed = pack_48bit_be_3bit_col_major(&[4u8; 16]);
        return [
            lo as u8,
            (1u8 << 4) | 13u8,
            packed[0],
            packed[1],
            packed[2],
            packed[3],
            packed[4],
            packed[5],
        ];
    }

    let span = hi - lo;
    let mut best = (f32::MAX, lo as u8, 1u8, 0usize, [0u8; 16]);

    let eval_cand = |best: &mut (f32, u8, u8, usize, [u8; 16]), base: i32, mult: u8, tbl: usize| {
        let b = base.clamp(0, 255) as u8;
        let pal = eac_alpha_palette_f32(b, mult, tbl);
        let (sse, idxs) = assign_8level_palette_simd(&rows, &pal);
        if sse < best.0 {
            *best = (sse, b, mult, tbl, idxs);
        }
    };

    for (tbl, mods) in EAC_ALPHA_MODIFIERS.iter().enumerate() {
        let m_min = mods[3] as i32;
        let m_max = mods[7] as i32;
        let w = (m_max - m_min).max(1);
        let m0 = ((span as f32 / w as f32).round() as i32).clamp(1, 15) as u8;
        let candidates = [m0.saturating_sub(1).max(1), m0, (m0 + 1).min(15)];
        for &mult in &candidates {
            let b_mid = ((lo + hi) as f32 * 0.5 - (m_min + m_max) as f32 * 0.5 * mult as f32)
                .round() as i32;
            eval_cand(&mut best, b_mid, mult, tbl);
            if lo == 0 {
                eval_cand(&mut best, -(m_min * mult as i32), mult, tbl);
            }
            if hi == 255 {
                eval_cand(&mut best, 255 - m_max * mult as i32, mult, tbl);
            }
        }
    }

    let b0 = best.1 as i32;
    let m0 = best.2;
    let t0 = best.3;
    for db in [-2, -1, 1, 2] {
        eval_cand(&mut best, b0 + db, m0, t0);
    }

    let (_, best_base, best_mult, best_tbl, best_idx) = best;
    let packed = pack_48bit_be_3bit_col_major(&best_idx);
    [
        best_base,
        ((best_mult & 0x0F) << 4) | (best_tbl as u8 & 0x0F),
        packed[0],
        packed[1],
        packed[2],
        packed[3],
        packed[4],
        packed[5],
    ]
}

#[inline]
fn eval_etc2_subblock_simd(
    sub_r: [SimdF32x4; 2],
    sub_g: [SimdF32x4; 2],
    sub_b: [SimdF32x4; 2],
    base_rgb: [i32; 3],
) -> (usize, f32, [u8; 8], [u8; 8]) {
    let mut best_sse = f32::MAX;
    let mut best_cw = 0usize;
    let mut best_msb = [0u8; 8];
    let mut best_lsb = [0u8; 8];

    for (cw, mods) in ETC1_MODIFIERS.iter().enumerate() {
        let m0 = mods[0] as i32;
        let m1 = mods[1] as i32;
        const BITS: [(u8, u8); 4] = [(1, 1), (1, 0), (0, 0), (0, 1)];
        let deltas = [-m1, -m0, m0, m1];
        let mut pal_r = [SimdF32x4::ZERO; 4];
        let mut pal_g = [SimdF32x4::ZERO; 4];
        let mut pal_b = [SimdF32x4::ZERO; 4];
        for k in 0..4 {
            let d = deltas[k];
            pal_r[k] = SimdF32x4::splat(clamp_u8(base_rgb[0] + d) as f32);
            pal_g[k] = SimdF32x4::splat(clamp_u8(base_rgb[1] + d) as f32);
            pal_b[k] = SimdF32x4::splat(clamp_u8(base_rgb[2] + d) as f32);
        }

        let mut sse = 0.0_f32;
        let mut msb = [0u8; 8];
        let mut lsb = [0u8; 8];
        for half in 0..2 {
            let mut best_e = SimdF32x4::splat(f32::MAX);
            let mut best_k = SimdU32x4::ZERO;
            for k in 0..4 {
                let dr = sub_r[half].sub(pal_r[k]);
                let dg = sub_g[half].sub(pal_g[k]);
                let db = sub_b[half].sub(pal_b[k]);
                let e = dr.mul_add(dr, dg.mul_add(dg, db.mul(db)));
                for lane in 0..4 {
                    if e.0[lane] < best_e.0[lane] {
                        best_e.0[lane] = e.0[lane];
                        best_k.0[lane] = k as u32;
                    }
                }
            }
            sse += best_e.hadd();
            for lane in 0..4 {
                let (m_bit, l_bit) = BITS[best_k.0[lane] as usize];
                msb[half * 4 + lane] = m_bit;
                lsb[half * 4 + lane] = l_bit;
            }
        }
        if sse < best_sse {
            best_sse = sse;
            best_cw = cw;
            best_msb = msb;
            best_lsb = lsb;
        }
    }
    (best_cw, best_sse, best_msb, best_lsb)
}

fn encode_etc2_rgb_block(rgba: &[[u8; 4]; 16]) -> [u8; 8] {
    let mut best_total_sse = f32::MAX;
    let mut best_header = [0u8; 4];
    let mut best_msb_plane = 0u16;
    let mut best_lsb_plane = 0u16;

    for flip in [false, true] {
        // Partition column-major indices 0..16 into two 8-texel subblocks.
        let mut sub_col_idx = [[0usize; 8]; 2];
        let mut sub_len = [0usize; 2];
        let mut sub_r = [[SimdF32x4::ZERO; 2]; 2];
        let mut sub_g = [[SimdF32x4::ZERO; 2]; 2];
        let mut sub_b = [[SimdF32x4::ZERO; 2]; 2];
        for i in 0..16 {
            let x = i / 4;
            let y = i % 4;
            let s = if flip {
                usize::from(y >= 2)
            } else {
                usize::from(x >= 2)
            };
            let slot = sub_len[s];
            sub_col_idx[s][slot] = i;
            let px = rgba[y * 4 + x];
            sub_r[s][slot / 4].0[slot % 4] = px[0] as f32;
            sub_g[s][slot / 4].0[slot % 4] = px[1] as f32;
            sub_b[s][slot / 4].0[slot % 4] = px[2] as f32;
            sub_len[s] += 1;
        }

        let mut mean = [[0.0_f32; 3]; 2];
        for s in 0..2 {
            mean[s][0] = (sub_r[s][0].hadd() + sub_r[s][1].hadd()) * 0.125;
            mean[s][1] = (sub_g[s][0].hadd() + sub_g[s][1].hadd()) * 0.125;
            mean[s][2] = (sub_b[s][0].hadd() + sub_b[s][1].hadd()) * 0.125;
        }

        // Mode A: Individual 4+4 bits per channel.
        let mut ind_c4 = [[0u8; 3]; 2];
        let mut ind_base = [[0i32; 3]; 2];
        for s in 0..2 {
            for c in 0..3 {
                let q = (mean[s][c] / 17.0).round().clamp(0.0, 15.0) as u8;
                ind_c4[s][c] = q;
                ind_base[s][c] = ((q << 4) | q) as i32;
            }
        }
        let (cw0_i, sse0_i, msb0_i, lsb0_i) =
            eval_etc2_subblock_simd(sub_r[0], sub_g[0], sub_b[0], ind_base[0]);
        let (cw1_i, sse1_i, msb1_i, lsb1_i) =
            eval_etc2_subblock_simd(sub_r[1], sub_g[1], sub_b[1], ind_base[1]);
        let ind_sse = sse0_i + sse1_i;
        if ind_sse < best_total_sse {
            best_total_sse = ind_sse;
            best_header = [
                (ind_c4[0][0] << 4) | ind_c4[1][0],
                (ind_c4[0][1] << 4) | ind_c4[1][1],
                (ind_c4[0][2] << 4) | ind_c4[1][2],
                ((cw0_i as u8) << 5) | ((cw1_i as u8) << 2) | u8::from(flip),
            ];
            let mut mp = 0u16;
            let mut lp = 0u16;
            for k in 0..8 {
                let i0 = sub_col_idx[0][k];
                let i1 = sub_col_idx[1][k];
                mp |= (msb0_i[k] as u16) << i0;
                lp |= (lsb0_i[k] as u16) << i0;
                mp |= (msb1_i[k] as u16) << i1;
                lp |= (lsb1_i[k] as u16) << i1;
            }
            best_msb_plane = mp;
            best_lsb_plane = lp;
        }

        // Mode B: Differential 5+3 bits per channel (clamped so b0 + d3 stays in [0, 31]).
        let mut b0_5 = [0i32; 3];
        let mut d_3 = [0i32; 3];
        let mut diff_base = [[0i32; 3]; 2];
        for c in 0..3 {
            let p0 = (mean[0][c] * (31.0 / 255.0)).round().clamp(0.0, 31.0) as i32;
            let p1 = (mean[1][c] * (31.0 / 255.0)).round().clamp(0.0, 31.0) as i32;
            let d = (p1 - p0).clamp(-4, 3).clamp(-p0, 31 - p0);
            let q1 = p0 + d;
            b0_5[c] = p0;
            d_3[c] = d;
            diff_base[0][c] = (p0 << 3) | (p0 >> 2);
            diff_base[1][c] = (q1 << 3) | (q1 >> 2);
        }
        let (cw0_d, sse0_d, msb0_d, lsb0_d) =
            eval_etc2_subblock_simd(sub_r[0], sub_g[0], sub_b[0], diff_base[0]);
        let (cw1_d, sse1_d, msb1_d, lsb1_d) =
            eval_etc2_subblock_simd(sub_r[1], sub_g[1], sub_b[1], diff_base[1]);
        let diff_sse = sse0_d + sse1_d;
        if diff_sse < best_total_sse {
            best_total_sse = diff_sse;
            best_header = [
                ((b0_5[0] as u8) << 3) | ((d_3[0] as u8) & 0x07),
                ((b0_5[1] as u8) << 3) | ((d_3[1] as u8) & 0x07),
                ((b0_5[2] as u8) << 3) | ((d_3[2] as u8) & 0x07),
                ((cw0_d as u8) << 5) | ((cw1_d as u8) << 2) | 2u8 | u8::from(flip),
            ];
            let mut mp = 0u16;
            let mut lp = 0u16;
            for k in 0..8 {
                let i0 = sub_col_idx[0][k];
                let i1 = sub_col_idx[1][k];
                mp |= (msb0_d[k] as u16) << i0;
                lp |= (lsb0_d[k] as u16) << i0;
                mp |= (msb1_d[k] as u16) << i1;
                lp |= (lsb1_d[k] as u16) << i1;
            }
            best_msb_plane = mp;
            best_lsb_plane = lp;
        }
    }

    let mp_be = best_msb_plane.to_be_bytes();
    let lp_be = best_lsb_plane.to_be_bytes();
    [
        best_header[0],
        best_header[1],
        best_header[2],
        best_header[3],
        mp_be[0],
        mp_be[1],
        lp_be[0],
        lp_be[1],
    ]
}

/// Encode a single 4x4 RGBA8 tile into a 16-byte ETC2 RGBA8 block (`Etc2Rgba8Unorm`).
#[inline]
pub fn encode_etc2_rgba8_block(rgba_texels: &[[u8; 4]; 16]) -> [u8; 16] {
    let mut alphas = [0u8; 16];
    for i in 0..16 {
        alphas[i] = rgba_texels[i][3];
    }
    let alpha_block = encode_eac_alpha_block(&alphas);
    let rgb_block = encode_etc2_rgb_block(rgba_texels);
    let mut out = [0u8; 16];
    out[0..8].copy_from_slice(&alpha_block);
    out[8..16].copy_from_slice(&rgb_block);
    out
}

/// Encode a tightly packed RGBA8 image (`width * height * 4` bytes) into ETC2 RGBA8 blocks.
pub fn encode_etc2_rgba8_image_into(
    rgba8: &[u8],
    width: u32,
    height: u32,
    out: &mut [u8],
) -> Result<usize, BlockEncodeError> {
    let (blocks_x, blocks_y, out_bytes) =
        validate_image_buffers(width, height, rgba8.len(), 4, out.len())?;
    let mut tile = [[0u8; 4]; 16];
    let mut offset = 0usize;
    for by in 0..blocks_y {
        for bx in 0..blocks_x {
            for py in 0..4 {
                let y = (by * 4 + py).min(height - 1) as usize;
                for px in 0..4 {
                    let x = (bx * 4 + px).min(width - 1) as usize;
                    let src = (y * width as usize + x) * 4;
                    tile[py as usize * 4 + px as usize] =
                        [rgba8[src], rgba8[src + 1], rgba8[src + 2], rgba8[src + 3]];
                }
            }
            let block = encode_etc2_rgba8_block(&tile);
            out[offset..offset + 16].copy_from_slice(&block);
            offset += 16;
        }
    }
    Ok(out_bytes)
}

/// Compute Peak Signal-to-Noise Ratio (dB) across `active_channels` per texel in byte slices
/// with stride `channel_stride` (e.g., `channel_stride=2, active_channels=2` for RG8, or `4, 4` for RGBA8).
pub fn psnr_u8_channels(
    reference: &[u8],
    reconstructed: &[u8],
    channel_stride: usize,
    active_channels: usize,
) -> f64 {
    if channel_stride == 0 || active_channels == 0 || active_channels > channel_stride {
        return 0.0;
    }
    let texels = (reference.len() / channel_stride).min(reconstructed.len() / channel_stride);
    if texels == 0 {
        return 0.0;
    }
    let mut sse = 0.0_f64;
    for t in 0..texels {
        let base = t * channel_stride;
        for c in 0..active_channels {
            let d = reference[base + c] as f64 - reconstructed[base + c] as f64;
            sse += d * d;
        }
    }
    let mse = sse / (texels * active_channels) as f64;
    if mse <= 0.0 {
        f64::INFINITY
    } else {
        10.0 * ((255.0_f64 * 255.0_f64) / mse).log10()
    }
}

/// Compute PSNR (dB) for 11-bit linear `[R, G]` pairs (`[0..=2047]`).
pub fn psnr_u11_pairs(reference: &[[u16; 2]], reconstructed: &[[u16; 2]]) -> f64 {
    let n = reference.len().min(reconstructed.len());
    if n == 0 {
        return 0.0;
    }
    let mut sse = 0.0_f64;
    for i in 0..n {
        let dr = reference[i][0].min(2047) as f64 - reconstructed[i][0].min(2047) as f64;
        let dg = reference[i][1].min(2047) as f64 - reconstructed[i][1].min(2047) as f64;
        sse += dr * dr + dg * dg;
    }
    let mse = sse / (n * 2) as f64;
    if mse <= 0.0 {
        f64::INFINITY
    } else {
        10.0 * ((2047.0_f64 * 2047.0_f64) / mse).log10()
    }
}

/// Compute RGBA8 PSNR (dB).
#[inline]
pub fn psnr_rgba8(reference: &[u8], reconstructed: &[u8]) -> f64 {
    psnr_u8_channels(reference, reconstructed, 4, 4)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::texture_codec::transcode::{
        decode_bc3_block, decode_bc5_image_into, decode_compressed_image_to_rgba8,
        decode_eac_rg11_block, decode_eac_rg11_image_into, decode_etc2_eac_rgba_block,
        CompressedBlockFormat,
    };

    #[test]
    fn bc5_depth_coverage_and_oct_normal_achieve_high_psnr() {
        let w = 64u32;
        let h = 64u32;
        let mut rg8 = vec![0u8; (w * h * 2) as usize];
        for y in 0..h {
            for x in 0..w {
                let dx = (x as f32 - 31.5) / 24.0;
                let dy = (y as f32 - 31.5) / 24.0;
                let r2 = dx * dx + dy * dy;
                let (d, cov) = if r2 <= 1.0 {
                    let depth =
                        0.2 + 0.7 * (0.5 + 0.5 * (x as f32 * 0.12).sin() * (y as f32 * 0.12).cos());
                    let c = if r2 < 0.85 {
                        1.0
                    } else {
                        ((1.0 - r2) / 0.15).max(0.0)
                    };
                    (depth, c)
                } else {
                    (0.0, 0.0)
                };
                let idx = ((y * w + x) * 2) as usize;
                rg8[idx] = (d * 255.0).round() as u8;
                rg8[idx + 1] = (cov * 255.0).round() as u8;
            }
        }
        let mut encoded = vec![0u8; compressed_16b_byte_len(w, h).unwrap()];
        let written = encode_bc5_image_into(&rg8, w, h, &mut encoded).unwrap();
        assert_eq!(written, encoded.len());

        let mut decoded = vec![0u8; rg8.len()];
        decode_bc5_image_into(&encoded, w, h, &mut decoded).unwrap();
        let psnr = psnr_u8_channels(&rg8, &decoded, 2, 2);
        assert!(
            psnr >= 42.0,
            "BC5 depth+coverage PSNR {psnr:.2} dB < 42.0 dB"
        );

        // Octahedral normal smooth field roundtrip
        let mut oct_rg = vec![0u8; (w * h * 2) as usize];
        for y in 0..h {
            for x in 0..w {
                let nx = (x as f32 / (w - 1) as f32) * 0.8 + 0.1;
                let ny = (y as f32 / (h - 1) as f32) * 0.8 + 0.1;
                let idx = ((y * w + x) * 2) as usize;
                oct_rg[idx] = (nx * 255.0).round() as u8;
                oct_rg[idx + 1] = (ny * 255.0).round() as u8;
            }
        }
        encode_bc5_image_into(&oct_rg, w, h, &mut encoded).unwrap();
        decode_bc5_image_into(&encoded, w, h, &mut decoded).unwrap();
        let oct_psnr = psnr_u8_channels(&oct_rg, &decoded, 2, 2);
        assert!(
            oct_psnr >= 46.0,
            "BC5 oct_normal PSNR {oct_psnr:.2} dB < 46.0 dB"
        );
    }

    #[test]
    fn eac_rg11_depth_coverage_achieves_34db_and_exact_constants() {
        // Exact 11-bit constant roundtrip across extremes
        for v in [0u16, 1, 4, 127, 1023, 2044, 2047] {
            let block_in = [[v, 2047 - v]; 16];
            let enc = encode_eac_rg11_block(&block_in);
            let mut dec = [[0u16; 2]; 16];
            decode_eac_rg11_block(&enc, &mut dec);
            assert_eq!(
                dec, block_in,
                "constant 11-bit value {v} must round-trip exactly"
            );
        }

        let w = 64u32;
        let h = 64u32;
        let mut rg11 = vec![[0u16; 2]; (w * h) as usize];
        for y in 0..h {
            for x in 0..w {
                let dx = (x as f32 - 31.5) / 24.0;
                let dy = (y as f32 - 31.5) / 24.0;
                let r2 = dx * dx + dy * dy;
                let (d, cov) = if r2 <= 1.0 {
                    let depth =
                        0.2 + 0.7 * (0.5 + 0.5 * (x as f32 * 0.12).sin() * (y as f32 * 0.12).cos());
                    let c = if r2 < 0.85 {
                        1.0
                    } else {
                        ((1.0 - r2) / 0.15).max(0.0)
                    };
                    (depth, c)
                } else {
                    (0.0, 0.0)
                };
                rg11[(y * w + x) as usize] =
                    [(d * 2047.0).round() as u16, (cov * 2047.0).round() as u16];
            }
        }
        let mut encoded = vec![0u8; compressed_16b_byte_len(w, h).unwrap()];
        let written = encode_eac_rg11_image_into(&rg11, w, h, &mut encoded).unwrap();
        assert_eq!(written, encoded.len());

        let mut decoded = vec![[0u16; 2]; rg11.len()];
        decode_eac_rg11_image_into(&encoded, w, h, &mut decoded).unwrap();
        let psnr = psnr_u11_pairs(&rg11, &decoded);
        assert!(
            psnr >= 34.0,
            "EAC RG11 depth+coverage PSNR {psnr:.2} dB < 34.0 dB"
        );
    }

    #[test]
    fn bc3_and_etc2_rgba8_roundtrip_cleanly() {
        let w = 32u32;
        let h = 32u32;
        let mut rgba = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let i = ((y * w + x) * 4) as usize;
                rgba[i] = ((x as f32 / 31.0) * 220.0 + 16.0).round() as u8;
                rgba[i + 1] = ((y as f32 / 31.0) * 200.0 + 24.0).round() as u8;
                rgba[i + 2] = (128.0 + 90.0 * ((x + y) as f32 * 0.15).sin()).round() as u8;
                rgba[i + 3] = (200.0 + 55.0 * (x as f32 * 0.1).cos()).round() as u8;
            }
        }

        let mut bc3 = vec![0u8; compressed_16b_byte_len(w, h).unwrap()];
        encode_bc3_image_into(&rgba, w, h, &mut bc3).unwrap();
        let mut dec_bc3 = vec![0u8; rgba.len()];
        decode_compressed_image_to_rgba8(&bc3, w, h, CompressedBlockFormat::Bc3Rgba, &mut dec_bc3)
            .unwrap();
        let bc3_psnr = psnr_rgba8(&rgba, &dec_bc3);
        assert!(
            bc3_psnr >= 34.0,
            "BC3 multi-gradient PSNR {bc3_psnr:.2} dB < 34.0 dB"
        );

        let mut etc2 = vec![0u8; compressed_16b_byte_len(w, h).unwrap()];
        encode_etc2_rgba8_image_into(&rgba, w, h, &mut etc2).unwrap();
        let mut dec_etc2 = vec![0u8; rgba.len()];
        decode_compressed_image_to_rgba8(
            &etc2,
            w,
            h,
            CompressedBlockFormat::Etc2Rgba,
            &mut dec_etc2,
        )
        .unwrap();
        let etc2_psnr = psnr_rgba8(&rgba, &dec_etc2);
        assert!(
            etc2_psnr >= 32.0,
            "ETC2 RGBA8 multi-gradient PSNR {etc2_psnr:.2} dB < 32.0 dB"
        );

        // Correlated shaded surface atlas (typical standpoint / PBR albedo lighting ramp)
        let mut shaded = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let shade =
                    0.35 + 0.65 * (0.5 + 0.5 * (x as f32 * 0.12).sin() * (y as f32 * 0.12).cos());
                let i = ((y * w + x) * 4) as usize;
                shaded[i] = (230.0 * shade).round() as u8;
                shaded[i + 1] = (170.0 * shade).round() as u8;
                shaded[i + 2] = (110.0 * shade).round() as u8;
                shaded[i + 3] = (200.0 + 50.0 * (x as f32 * 0.1).cos()).round() as u8;
            }
        }
        encode_bc3_image_into(&shaded, w, h, &mut bc3).unwrap();
        decode_compressed_image_to_rgba8(&bc3, w, h, CompressedBlockFormat::Bc3Rgba, &mut dec_bc3)
            .unwrap();
        let shaded_bc3_psnr = psnr_rgba8(&shaded, &dec_bc3);
        assert!(
            shaded_bc3_psnr >= 38.0,
            "BC3 shaded atlas PSNR {shaded_bc3_psnr:.2} dB < 38.0 dB"
        );

        encode_etc2_rgba8_image_into(&shaded, w, h, &mut etc2).unwrap();
        decode_compressed_image_to_rgba8(
            &etc2,
            w,
            h,
            CompressedBlockFormat::Etc2Rgba,
            &mut dec_etc2,
        )
        .unwrap();
        let shaded_etc2_psnr = psnr_rgba8(&shaded, &dec_etc2);
        assert!(
            shaded_etc2_psnr >= 38.0,
            "ETC2 RGBA8 shaded atlas PSNR {shaded_etc2_psnr:.2} dB < 38.0 dB"
        );

        // Constant block exact alpha & non-degenerate BC3 c0 >= c1 invariant
        let solid = [[66u8, 132, 198, 211]; 16];
        let b3 = encode_bc3_block(&solid);
        let mut out3 = [[0u8; 4]; 16];
        decode_bc3_block(&b3, &mut out3);
        assert!(out3.iter().all(|p| p[3] == 211));
        let e2 = encode_etc2_rgba8_block(&solid);
        let mut out2 = [[0u8; 4]; 16];
        decode_etc2_eac_rgba_block(&e2, &mut out2);
        assert!(out2.iter().all(|p| p[3] == 211));
    }

    #[test]
    fn non_multiple_dimensions_and_invalid_buffers_fail_closed() {
        let rgba = vec![128u8; 5 * 3 * 4];
        let mut out = vec![0u8; compressed_16b_byte_len(5, 3).unwrap()];
        assert_eq!(out.len(), 2 * 16);
        assert_eq!(encode_bc3_image_into(&rgba, 5, 3, &mut out), Ok(32));
        assert_eq!(encode_etc2_rgba8_image_into(&rgba, 5, 3, &mut out), Ok(32));
        assert_eq!(
            encode_bc3_image_into(&rgba, 0, 3, &mut out),
            Err(BlockEncodeError::ZeroDimensions)
        );
        assert_eq!(
            encode_bc3_image_into(&rgba, 5, 3, &mut out[..16]),
            Err(BlockEncodeError::OutputBufferTooSmall {
                expected: 32,
                actual: 16
            })
        );
    }
}
