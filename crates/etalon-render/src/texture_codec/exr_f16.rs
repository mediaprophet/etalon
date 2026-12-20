//! IEEE-754 binary16 (HALF) conversion and sRGB display mapping helpers for OpenEXR 2.0.
//!
//! Copyright (c) 2026 Timothy Charles Holborn — CC BY-NC-ND 4.0.

use super::ExrHalfImage;

/// Exact IEEE-754 binary32 -> binary16 conversion (round-to-nearest-even).
pub fn f32_to_f16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;

    if exp == 255 {
        return if frac == 0 {
            sign | 0x7C00
        } else {
            sign | 0x7E00 | ((frac >> 13) as u16)
        };
    }
    let half_exp = exp - 127 + 15;
    if half_exp >= 31 {
        return sign | 0x7C00;
    }
    if half_exp <= 0 {
        if half_exp < -10 {
            return sign;
        }
        let mant = frac | 0x0080_0000;
        let shift = (14 - half_exp) as u32;
        let rounded = (mant + ((1u32 << (shift - 1)) - 1) + ((mant >> shift) & 1)) >> shift;
        return sign | (rounded as u16);
    }
    let rounded_frac = frac + 0x0000_0FFF + ((frac >> 13) & 1);
    if (rounded_frac & 0x0080_0000) != 0 {
        let next_exp = half_exp + 1;
        if next_exp >= 31 {
            return sign | 0x7C00;
        }
        return sign | ((next_exp as u16) << 10);
    }
    sign | ((half_exp as u16) << 10) | ((rounded_frac >> 13) as u16)
}

/// Exact IEEE-754 binary16 -> binary32 conversion.
pub fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1F);
    let frac = u32::from(bits & 0x03FF);

    let f32_bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut m = frac;
            let mut e = 127 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (frac << 13)
    } else {
        sign | ((exp + 127 - 15) << 23) | (frac << 13)
    };
    f32::from_bits(f32_bits)
}

/// Convert linear half-float OpenEXR pixels to sRGB RGBA8 for portable GPU upload.
pub fn exr_half_to_rgba8_srgb(image: &ExrHalfImage) -> Vec<u8> {
    image
        .rgba16f_bits
        .iter()
        .enumerate()
        .map(|(i, &bits)| {
            let lin = f16_bits_to_f32(bits).clamp(0.0, 1.0);
            let mapped = if i % 4 == 3 {
                lin
            } else if lin <= 0.003_130_8 {
                lin * 12.92
            } else {
                1.055 * lin.powf(1.0 / 2.4) - 0.055
            };
            (mapped.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
        })
        .collect()
}

fn push_attr(out: &mut Vec<u8>, name: &str, ty: &str, payload: &[u8]) {
    out.extend_from_slice(name.as_bytes());
    out.push(0);
    out.extend_from_slice(ty.as_bytes());
    out.push(0);
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    out.extend_from_slice(payload);
}

fn build_rgba_channels_attr() -> Vec<u8> {
    let mut ch = Vec::new();
    for name in ["A", "B", "G", "R"] {
        ch.extend_from_slice(name.as_bytes());
        ch.push(0);
        ch.extend_from_slice(&super::EXR_PIXEL_TYPE_HALF.to_le_bytes());
        ch.extend_from_slice(&[0u8; 4]);
        ch.extend_from_slice(&1i32.to_le_bytes());
        ch.extend_from_slice(&1i32.to_le_bytes());
    }
    ch.push(0);
    ch
}

fn build_box2i(width: u32, height: u32) -> [u8; 16] {
    let mut b = [0u8; 16];
    b[0..4].copy_from_slice(&0i32.to_le_bytes());
    b[4..8].copy_from_slice(&0i32.to_le_bytes());
    b[8..12].copy_from_slice(&((width - 1) as i32).to_le_bytes());
    b[12..16].copy_from_slice(&((height - 1) as i32).to_le_bytes());
    b
}

pub(super) fn write_common_exr_header(
    out: &mut Vec<u8>,
    width: u32,
    height: u32,
    tiled: Option<(u32, u32)>,
) {
    out.extend_from_slice(&super::OPENEXR_MAGIC);
    let version = u32::from(super::OPENEXR_VERSION_2)
        | if tiled.is_some() {
            super::OPENEXR_FLAG_TILED
        } else {
            0
        };
    out.extend_from_slice(&version.to_le_bytes());
    let ch = build_rgba_channels_attr();
    push_attr(out, "channels", "chlist", &ch);
    push_attr(
        out,
        "compression",
        "compression",
        &[super::EXR_COMPRESSION_NONE],
    );
    let box2i = build_box2i(width, height);
    push_attr(out, "dataWindow", "box2i", &box2i);
    push_attr(out, "displayWindow", "box2i", &box2i);
    push_attr(out, "lineOrder", "lineOrder", &[0u8]);
    push_attr(out, "pixelAspectRatio", "float", &1.0f32.to_le_bytes());
    push_attr(out, "screenWindowCenter", "v2f", &[0u8; 8]);
    push_attr(out, "screenWindowWidth", "float", &1.0f32.to_le_bytes());
    if let Some((tw, th)) = tiled {
        let mut td = [0u8; 9];
        td[0..4].copy_from_slice(&tw.to_le_bytes());
        td[4..8].copy_from_slice(&th.to_le_bytes());
        td[8] = 0;
        push_attr(out, "tiles", "tiledesc", &td);
    }
    out.push(0);
}
