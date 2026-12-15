//! Etalon Studio Story Previs 6-Channel OpenEXR 2.0 Guide Encoder/Decoder.
//!
//! Copyright (c) 2026 Timothy Charles Holborn — CC BY-NC-ND 4.0.

use bytemuck::{Pod, Zeroable};

pub const OPENEXR_MAGIC: [u8; 4] = [0x76, 0x2F, 0x31, 0x01];
pub const OPENEXR_VERSION_SCANLINE: u32 = 2;
pub const SANCTUARY_POSE_BIT31: u32 = 0x8000_0000;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct PrevisPixelGuide64 {
    pub beauty_proxy_rgba: [f32; 4],
    pub depth_normal_octa: [f32; 4],
    pub motion_pose_mask: [f32; 4],
    pub cryptomatte_ids: [u32; 4],
}

impl PrevisPixelGuide64 {
    pub fn from_raw_aov(
        beauty_rgba: [f32; 4],
        linear_depth_m: f32,
        world_normal: [f32; 3],
        motion_uv: [f32; 2],
        pose_class_mask: u32,
        confidence: f32,
        asset_id: u32,
        material_id: u32,
        is_protected_natural_person: bool,
    ) -> Self {
        let sanctuary_masked =
            is_protected_natural_person || (pose_class_mask & SANCTUARY_POSE_BIT31) != 0;
        if sanctuary_masked {
            return Self {
                beauty_proxy_rgba: [0.0, 0.0, 0.0, 1.0],
                depth_normal_octa: [0.0, 0.0, 0.0, 1.0],
                motion_pose_mask: [0.0, 0.0, 0.0, 0.0],
                cryptomatte_ids: [0, 0, 0, 1],
            };
        }

        let octa = octa_encode_unit_normal(world_normal);
        Self {
            beauty_proxy_rgba: [
                beauty_rgba[0].max(0.0),
                beauty_rgba[1].max(0.0),
                beauty_rgba[2].max(0.0),
                beauty_rgba[3].clamp(0.0, 1.0),
            ],
            depth_normal_octa: [linear_depth_m.max(0.0), octa[0], octa[1], 0.0],
            motion_pose_mask: [
                motion_uv[0],
                motion_uv[1],
                (pose_class_mask & 0x7FFF_FFFF) as f32,
                confidence.clamp(0.0, 1.0),
            ],
            cryptomatte_ids: [
                murmur3_hash32(asset_id),
                murmur3_hash32(material_id),
                pose_class_mask & 0x7FFF_FFFF,
                0,
            ],
        }
    }

    pub fn is_sanctuary_scrubbed(&self) -> bool {
        self.depth_normal_octa[3] >= 0.5
    }
}

pub fn octa_encode_unit_normal(n: [f32; 3]) -> [f32; 2] {
    let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt().max(1.0e-6);
    let nx = n[0] / len;
    let ny = n[1] / len;
    let nz = n[2] / len;
    let l1 = (nx.abs() + ny.abs() + nz.abs()).max(1.0e-6);
    let mut ox = nx / l1;
    let mut oy = ny / l1;
    if nz < 0.0 {
        let tx = (1.0 - oy.abs()) * if ox >= 0.0 { 1.0 } else { -1.0 };
        let ty = (1.0 - ox.abs()) * if oy >= 0.0 { 1.0 } else { -1.0 };
        ox = tx;
        oy = ty;
    }
    [ox, oy]
}

pub fn octa_decode_unit_normal(octa: [f32; 2]) -> [f32; 3] {
    let mut nx = octa[0];
    let mut ny = octa[1];
    let nz = 1.0 - nx.abs() - ny.abs();
    if nz < 0.0 {
        let ox = nx;
        let oy = ny;
        nx = (1.0 - oy.abs()) * if ox >= 0.0 { 1.0 } else { -1.0 };
        ny = (1.0 - ox.abs()) * if oy >= 0.0 { 1.0 } else { -1.0 };
    }
    let len = (nx * nx + ny * ny + nz * nz).sqrt().max(1.0e-6);
    [nx / len, ny / len, nz / len]
}

pub fn murmur3_hash32(key: u32) -> u32 {
    let mut h = key ^ 0x9E37_79B9;
    h ^= h >> 16;
    h = h.wrapping_mul(0x85EB_CA6B);
    h ^= h >> 13;
    h = h.wrapping_mul(0xC2B2_AE35);
    h ^ (h >> 16)
}

pub fn check_180_degree_line_of_action(
    actor_a_xy: [f32; 2],
    actor_b_xy: [f32; 2],
    prev_cam_xy: [f32; 2],
    next_cam_xy: [f32; 2],
) -> bool {
    let ax = actor_b_xy[0] - actor_a_xy[0];
    let ay = actor_b_xy[1] - actor_a_xy[1];
    let s0 = ax * (prev_cam_xy[1] - actor_a_xy[1]) - ay * (prev_cam_xy[0] - actor_a_xy[0]);
    let s1 = ax * (next_cam_xy[1] - actor_a_xy[1]) - ay * (next_cam_xy[0] - actor_a_xy[0]);
    s0 * s1 >= -1.0e-5
}

const EXR_AOV_CHANNELS: [&str; 10] = [
    "B",
    "CryptoAsset",
    "DepthZ",
    "G",
    "MotionX",
    "MotionY",
    "NormalOctX",
    "NormalOctY",
    "PoseMask",
    "R",
];

fn push_cstr(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(s.as_bytes());
    buf.push(0);
}

fn push_exr_attr(buf: &mut Vec<u8>, name: &str, attr_type: &str, payload: &[u8]) {
    push_cstr(buf, name);
    push_cstr(buf, attr_type);
    buf.extend_from_slice(&(payload.len() as i32).to_le_bytes());
    buf.extend_from_slice(payload);
}

pub fn encode_openexr2_aov6_guides(
    width: u32,
    height: u32,
    pixels: &[PrevisPixelGuide64],
) -> Result<Vec<u8>, String> {
    if width == 0 || height == 0 {
        return Err("OpenEXR dimensions must be non-zero".to_string());
    }
    let expected = (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| "OpenEXR pixel count overflow".to_string())?;
    if pixels.len() != expected {
        return Err(format!(
            "OpenEXR pixel count mismatch: expected {expected}, got {}",
            pixels.len()
        ));
    }

    let mut out = Vec::with_capacity(512 + expected * EXR_AOV_CHANNELS.len() * 4);
    out.extend_from_slice(&OPENEXR_MAGIC);
    out.extend_from_slice(&OPENEXR_VERSION_SCANLINE.to_le_bytes());

    let mut ch_payload = Vec::new();
    for ch_name in EXR_AOV_CHANNELS {
        push_cstr(&mut ch_payload, ch_name);
        ch_payload.extend_from_slice(&2i32.to_le_bytes()); // FLOAT (32-bit IEEE-754)
        ch_payload.push(1); // pLinear = 1
        ch_payload.extend_from_slice(&[0u8; 3]); // reserved
        ch_payload.extend_from_slice(&1i32.to_le_bytes()); // xSampling
        ch_payload.extend_from_slice(&1i32.to_le_bytes()); // ySampling
    }
    ch_payload.push(0); // end of channel list
    push_exr_attr(&mut out, "channels", "chlist", &ch_payload);
    push_exr_attr(&mut out, "compression", "compression", &[0u8]); // NO_COMPRESSION

    let mut box2i = Vec::with_capacity(16);
    box2i.extend_from_slice(&0i32.to_le_bytes());
    box2i.extend_from_slice(&0i32.to_le_bytes());
    box2i.extend_from_slice(&((width as i32) - 1).to_le_bytes());
    box2i.extend_from_slice(&((height as i32) - 1).to_le_bytes());
    push_exr_attr(&mut out, "dataWindow", "box2i", &box2i);
    push_exr_attr(&mut out, "displayWindow", "box2i", &box2i);
    push_exr_attr(&mut out, "lineOrder", "lineOrder", &[0u8]); // INCREASING_Y
    push_exr_attr(&mut out, "pixelAspectRatio", "float", &1.0f32.to_le_bytes());
    push_exr_attr(
        &mut out,
        "screenWindowCenter",
        "v2f",
        &[0.0f32.to_le_bytes(), 0.0f32.to_le_bytes()].concat(),
    );
    push_exr_attr(
        &mut out,
        "screenWindowWidth",
        "float",
        &1.0f32.to_le_bytes(),
    );
    out.push(0); // end of OpenEXR header

    let scanline_payload_bytes = (width as usize) * EXR_AOV_CHANNELS.len() * 4;
    let scanline_chunk_bytes = 8 + scanline_payload_bytes;
    let offset_table_bytes = (height as usize) * 8;
    let first_chunk_offset = (out.len() + offset_table_bytes) as u64;

    for y in 0..(height as usize) {
        let off = first_chunk_offset + (y as u64) * (scanline_chunk_bytes as u64);
        out.extend_from_slice(&off.to_le_bytes());
    }

    let w = width as usize;
    for y in 0..(height as usize) {
        out.extend_from_slice(&(y as i32).to_le_bytes());
        out.extend_from_slice(&(scanline_payload_bytes as i32).to_le_bytes());
        let row = &pixels[y * w..(y + 1) * w];

        for ch_idx in 0..EXR_AOV_CHANNELS.len() {
            for px in row {
                let val: f32 = match ch_idx {
                    0 => px.beauty_proxy_rgba[2],
                    1 => f32::from_bits(px.cryptomatte_ids[0] & 0x7F7F_FFFF),
                    2 => px.depth_normal_octa[0],
                    3 => px.beauty_proxy_rgba[1],
                    4 => px.motion_pose_mask[0],
                    5 => px.motion_pose_mask[1],
                    6 => px.depth_normal_octa[1],
                    7 => px.depth_normal_octa[2],
                    8 => px.motion_pose_mask[2],
                    _ => px.beauty_proxy_rgba[0],
                };
                out.extend_from_slice(&val.to_le_bytes());
            }
        }
    }

    Ok(out)
}

pub fn decode_openexr2_header_channels(
    exr_bytes: &[u8],
) -> Result<(u32, u32, Vec<String>), String> {
    if exr_bytes.len() < 32 || exr_bytes[0..4] != OPENEXR_MAGIC {
        return Err("Invalid OpenEXR 2.0 magic header".to_string());
    }
    let ver = u32::from_le_bytes([exr_bytes[4], exr_bytes[5], exr_bytes[6], exr_bytes[7]]);
    if (ver & 0xFF) != OPENEXR_VERSION_SCANLINE {
        return Err(format!("Unsupported OpenEXR version: {ver}"));
    }

    let mut cursor = 8usize;
    let mut channels = Vec::new();
    let mut width = 0u32;
    let mut height = 0u32;

    while cursor < exr_bytes.len() {
        if exr_bytes[cursor] == 0 {
            break;
        }
        let name_end = exr_bytes[cursor..]
            .iter()
            .position(|&b| b == 0)
            .ok_or_else(|| "Untruncated OpenEXR attr name".to_string())?
            + cursor;
        let attr_name = core::str::from_utf8(&exr_bytes[cursor..name_end])
            .map_err(|_| "Invalid UTF-8 attr name".to_string())?;
        cursor = name_end + 1;

        let type_end = exr_bytes[cursor..]
            .iter()
            .position(|&b| b == 0)
            .ok_or_else(|| "Untruncated OpenEXR attr type".to_string())?
            + cursor;
        cursor = type_end + 1;

        if cursor + 4 > exr_bytes.len() {
            return Err("Truncated OpenEXR attr size".to_string());
        }
        let size = i32::from_le_bytes([
            exr_bytes[cursor],
            exr_bytes[cursor + 1],
            exr_bytes[cursor + 2],
            exr_bytes[cursor + 3],
        ]) as usize;
        cursor += 4;
        if cursor + size > exr_bytes.len() {
            return Err("Truncated OpenEXR attr payload".to_string());
        }
        let payload = &exr_bytes[cursor..cursor + size];
        cursor += size;

        if attr_name == "channels" {
            let mut c = 0usize;
            while c < payload.len() && payload[c] != 0 {
                let c_end = payload[c..]
                    .iter()
                    .position(|&b| b == 0)
                    .ok_or_else(|| "Malformed chlist".to_string())?
                    + c;
                let cname = core::str::from_utf8(&payload[c..c_end])
                    .map_err(|_| "Invalid chlist UTF-8".to_string())?;
                channels.push(cname.to_string());
                c = c_end + 1 + 16;
            }
        } else if attr_name == "dataWindow" && payload.len() == 16 {
            let x_min = i32::from_le_bytes([payload[0], payload[1], payload[2], payload[3]]);
            let y_min = i32::from_le_bytes([payload[4], payload[5], payload[6], payload[7]]);
            let x_max = i32::from_le_bytes([payload[8], payload[9], payload[10], payload[11]]);
            let y_max = i32::from_le_bytes([payload[12], payload[13], payload[14], payload[15]]);
            width = (x_max - x_min + 1).max(0) as u32;
            height = (y_max - y_min + 1).max(0) as u32;
        }
    }

    Ok((width, height, channels))
}

const MAX_OPENEXR_PIXELS: usize = 67_108_864;

#[derive(Clone, Debug, PartialEq)]
pub struct DecodedOpenExrImage {
    pub width: u32,
    pub height: u32,
    pub channels: Vec<String>,
    pub rgba: Vec<[f32; 4]>,
    pub depth_z: Option<Vec<f32>>,
    pub normal_oct: Option<Vec<[f32; 2]>>,
    pub motion_xy: Option<Vec<[f32; 2]>>,
    pub pose_mask: Option<Vec<f32>>,
    pub crypto_asset: Option<Vec<f32>>,
    pub non_finite_count: usize,
}

struct ExrChannelDescriptor {
    name: String,
    pixel_type: i32,
    byte_size: usize,
}

#[inline]
fn half_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x03FF);
    let f32_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e_val: i32 = 127 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e_val -= 1;
            }
            m &= 0x03FF;
            sign | ((e_val as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        if mant == 0 {
            sign | 0x7F80_0000
        } else {
            sign | 0x7FC0_0000 | (mant << 13)
        }
    } else {
        let e32 = exp + (127 - 15);
        sign | (e32 << 23) | (mant << 13)
    };
    f32::from_bits(f32_bits)
}

pub fn decode_openexr2_scanline_image(bytes: &[u8]) -> Result<DecodedOpenExrImage, String> {
    if bytes.len() < 32 || bytes[0..4] != OPENEXR_MAGIC {
        return Err("Invalid OpenEXR 2.0 magic header".to_string());
    }
    let ver = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    if (ver & 0xFF) != OPENEXR_VERSION_SCANLINE {
        return Err(format!("Unsupported OpenEXR version: {}", ver & 0xFF));
    }
    if (ver & 0x1A00) != 0 {
        return Err("Tiled, deep, or multipart OpenEXR is unsupported".to_string());
    }
    if (ver & 0xFFFF_E100) != 0 {
        return Err(format!("Unsupported OpenEXR version flags: {ver:#010x}"));
    }

    let mut cursor = 8usize;
    let mut header_terminated = false;
    let mut channels: Vec<ExrChannelDescriptor> = Vec::new();
    let mut seen_channels_attr = false;
    let mut compression: Option<u8> = None;
    let mut data_window: Option<(i32, i32, i32, i32)> = None;

    while cursor < bytes.len() {
        if bytes[cursor] == 0 {
            cursor += 1;
            header_terminated = true;
            break;
        }
        let name_end = bytes[cursor..]
            .iter()
            .position(|&b| b == 0)
            .ok_or_else(|| "Unterminated OpenEXR attribute name".to_string())?
            + cursor;
        if name_end == cursor {
            return Err("Empty OpenEXR attribute name".to_string());
        }
        let attr_name = core::str::from_utf8(&bytes[cursor..name_end])
            .map_err(|_| "Invalid UTF-8 OpenEXR attribute name".to_string())?;
        cursor = name_end + 1;

        let type_end = bytes[cursor..]
            .iter()
            .position(|&b| b == 0)
            .ok_or_else(|| "Unterminated OpenEXR attribute type".to_string())?
            + cursor;
        if type_end == cursor {
            return Err("Empty OpenEXR attribute type".to_string());
        }
        let _attr_type = core::str::from_utf8(&bytes[cursor..type_end])
            .map_err(|_| "Invalid UTF-8 OpenEXR attribute type".to_string())?;
        cursor = type_end + 1;

        if cursor + 4 > bytes.len() {
            return Err("Truncated OpenEXR attribute size".to_string());
        }
        let size_i32 = i32::from_le_bytes([
            bytes[cursor],
            bytes[cursor + 1],
            bytes[cursor + 2],
            bytes[cursor + 3],
        ]);
        if size_i32 < 0 {
            return Err("Negative OpenEXR attribute size".to_string());
        }
        let size = size_i32 as usize;
        cursor += 4;
        let payload_end = cursor
            .checked_add(size)
            .ok_or_else(|| "OpenEXR attribute size overflow".to_string())?;
        if payload_end > bytes.len() {
            return Err("Truncated OpenEXR attribute payload".to_string());
        }
        let payload = &bytes[cursor..payload_end];
        cursor = payload_end;

        if attr_name == "channels" {
            if seen_channels_attr {
                return Err("Duplicate OpenEXR channels attribute".to_string());
            }
            seen_channels_attr = true;
            let mut c = 0usize;
            let mut list_terminated = false;
            while c < payload.len() {
                if payload[c] == 0 {
                    c += 1;
                    list_terminated = true;
                    break;
                }
                let c_end = payload[c..]
                    .iter()
                    .position(|&b| b == 0)
                    .ok_or_else(|| "Malformed OpenEXR chlist".to_string())?
                    + c;
                if c_end == c {
                    return Err("Empty OpenEXR channel name".to_string());
                }
                let cname = core::str::from_utf8(&payload[c..c_end])
                    .map_err(|_| "Invalid UTF-8 OpenEXR channel name".to_string())?
                    .to_string();
                if channels.iter().any(|existing| existing.name == cname) {
                    return Err(format!("Duplicate OpenEXR channel `{cname}`"));
                }
                let meta_off = c_end + 1;
                if meta_off + 16 > payload.len() {
                    return Err("Truncated OpenEXR channel descriptor".to_string());
                }
                let pixel_type = i32::from_le_bytes([
                    payload[meta_off],
                    payload[meta_off + 1],
                    payload[meta_off + 2],
                    payload[meta_off + 3],
                ]);
                let x_sampling = i32::from_le_bytes([
                    payload[meta_off + 8],
                    payload[meta_off + 9],
                    payload[meta_off + 10],
                    payload[meta_off + 11],
                ]);
                let y_sampling = i32::from_le_bytes([
                    payload[meta_off + 12],
                    payload[meta_off + 13],
                    payload[meta_off + 14],
                    payload[meta_off + 15],
                ]);
                if x_sampling != 1 || y_sampling != 1 {
                    return Err("Subsampled OpenEXR channels unsupported".to_string());
                }
                let byte_size = match pixel_type {
                    0 => 4,
                    1 => 2,
                    2 => 4,
                    other => return Err(format!("Unsupported OpenEXR pixel_type: {other}")),
                };
                channels.push(ExrChannelDescriptor {
                    name: cname,
                    pixel_type,
                    byte_size,
                });
                c = meta_off + 16;
            }
            if !list_terminated || c != payload.len() {
                return Err("Malformed OpenEXR chlist terminator".to_string());
            }
        } else if attr_name == "compression" {
            if payload.len() != 1 {
                return Err("Malformed OpenEXR compression attribute".to_string());
            }
            compression = Some(payload[0]);
        } else if attr_name == "dataWindow" {
            if payload.len() != 16 {
                return Err("Malformed OpenEXR dataWindow attribute".to_string());
            }
            let x_min = i32::from_le_bytes([payload[0], payload[1], payload[2], payload[3]]);
            let y_min = i32::from_le_bytes([payload[4], payload[5], payload[6], payload[7]]);
            let x_max = i32::from_le_bytes([payload[8], payload[9], payload[10], payload[11]]);
            let y_max = i32::from_le_bytes([payload[12], payload[13], payload[14], payload[15]]);
            data_window = Some((x_min, y_min, x_max, y_max));
        } else if attr_name == "lineOrder" && (payload.len() != 1 || payload[0] > 2) {
            return Err("Invalid OpenEXR lineOrder attribute".to_string());
        }
    }

    if !header_terminated {
        return Err("Unterminated OpenEXR header".to_string());
    }
    if compression != Some(0) {
        return Err(format!(
            "Unsupported OpenEXR compression {:?} (expected 0 NO_COMPRESSION)",
            compression
        ));
    }
    let (x_min, y_min, x_max, y_max) =
        data_window.ok_or_else(|| "OpenEXR missing dataWindow attribute".to_string())?;
    if x_max < x_min || y_max < y_min {
        return Err("Invalid OpenEXR dataWindow bounds".to_string());
    }
    let width_i64 = i64::from(x_max) - i64::from(x_min) + 1;
    let height_i64 = i64::from(y_max) - i64::from(y_min) + 1;
    let width_u32 =
        u32::try_from(width_i64).map_err(|_| "OpenEXR width exceeds u32".to_string())?;
    let height_u32 =
        u32::try_from(height_i64).map_err(|_| "OpenEXR height exceeds u32".to_string())?;
    let width = width_u32 as usize;
    let height = height_u32 as usize;
    let pixel_count = width
        .checked_mul(height)
        .ok_or_else(|| "OpenEXR pixel dimensions overflow".to_string())?;
    if pixel_count == 0 || pixel_count > MAX_OPENEXR_PIXELS {
        return Err(format!(
            "OpenEXR pixel dimensions {width}x{height} out of bounds"
        ));
    }
    if channels.is_empty() {
        return Err("OpenEXR missing channels attribute".to_string());
    }

    let r_idx = channels.iter().position(|c| c.name == "R");
    let g_idx = channels.iter().position(|c| c.name == "G");
    let b_idx = channels.iter().position(|c| c.name == "B");
    let has_rgb = r_idx.is_some() && g_idx.is_some() && b_idx.is_some();
    let y_idx = if has_rgb {
        None
    } else {
        channels.iter().position(|c| c.name == "Y")
    };
    if !has_rgb && y_idx.is_none() {
        return Err("OpenEXR missing canonical R/G/B beauty channels".to_string());
    }
    let a_idx = channels.iter().position(|c| c.name == "A");
    let depth_idx = channels
        .iter()
        .position(|c| c.name == "DepthZ")
        .or_else(|| channels.iter().position(|c| c.name == "Z"));
    let normal_oct_x_idx = channels.iter().position(|c| c.name == "NormalOctX");
    let normal_oct_y_idx = channels.iter().position(|c| c.name == "NormalOctY");
    let has_normal_oct = normal_oct_x_idx.is_some() && normal_oct_y_idx.is_some();
    let motion_x_idx = channels.iter().position(|c| c.name == "MotionX");
    let motion_y_idx = channels.iter().position(|c| c.name == "MotionY");
    let has_motion_xy = motion_x_idx.is_some() && motion_y_idx.is_some();
    let pose_mask_idx = channels.iter().position(|c| c.name == "PoseMask");
    let crypto_asset_idx = channels.iter().position(|c| c.name == "CryptoAsset");

    let offset_table_bytes = height
        .checked_mul(8)
        .ok_or_else(|| "OpenEXR offset table overflow".to_string())?;
    let min_chunk_offset = cursor
        .checked_add(offset_table_bytes)
        .ok_or_else(|| "OpenEXR offset table end overflow".to_string())?;
    if min_chunk_offset > bytes.len() {
        return Err("Truncated OpenEXR scanline offset table".to_string());
    }

    let bytes_per_pixel = channels
        .iter()
        .try_fold(0usize, |acc, c| acc.checked_add(c.byte_size))
        .ok_or_else(|| "OpenEXR bytes per pixel overflow".to_string())?;
    let expected_row_bytes = width
        .checked_mul(bytes_per_pixel)
        .ok_or_else(|| "OpenEXR scanline byte size overflow".to_string())?;

    let mut rgba = vec![[0.0f32, 0.0, 0.0, 1.0]; pixel_count];
    let mut depth_z = depth_idx.map(|_| vec![0.0f32; pixel_count]);
    let mut normal_oct = if has_normal_oct {
        Some(vec![[0.0f32, 0.0]; pixel_count])
    } else {
        None
    };
    let mut motion_xy = if has_motion_xy {
        Some(vec![[0.0f32, 0.0]; pixel_count])
    } else {
        None
    };
    let mut pose_mask = pose_mask_idx.map(|_| vec![0.0f32; pixel_count]);
    let mut crypto_asset = crypto_asset_idx.map(|_| vec![0.0f32; pixel_count]);
    let mut seen_rows = vec![false; height];
    let mut non_finite_count = 0usize;

    for row_slot in 0..height {
        let off_pos = cursor + row_slot * 8;
        let chunk_off_u64 = u64::from_le_bytes([
            bytes[off_pos],
            bytes[off_pos + 1],
            bytes[off_pos + 2],
            bytes[off_pos + 3],
            bytes[off_pos + 4],
            bytes[off_pos + 5],
            bytes[off_pos + 6],
            bytes[off_pos + 7],
        ]);
        let chunk_off = usize::try_from(chunk_off_u64)
            .map_err(|_| "OpenEXR scanline offset exceeds addressable memory".to_string())?;
        let chunk_hdr_end = chunk_off
            .checked_add(8)
            .ok_or_else(|| "OpenEXR scanline header overflow".to_string())?;
        if chunk_off < min_chunk_offset || chunk_hdr_end > bytes.len() {
            return Err("OpenEXR scanline offset out of bounds".to_string());
        }

        let y_coord = i32::from_le_bytes([
            bytes[chunk_off],
            bytes[chunk_off + 1],
            bytes[chunk_off + 2],
            bytes[chunk_off + 3],
        ]);
        let payload_len = i32::from_le_bytes([
            bytes[chunk_off + 4],
            bytes[chunk_off + 5],
            bytes[chunk_off + 6],
            bytes[chunk_off + 7],
        ]);
        if y_coord < y_min || y_coord > y_max {
            return Err("OpenEXR scanline y_coord outside dataWindow".to_string());
        }
        let row = (i64::from(y_coord) - i64::from(y_min)) as usize;
        if seen_rows[row] {
            return Err("Duplicate OpenEXR scanline index".to_string());
        }
        seen_rows[row] = true;

        if payload_len < 0 || (payload_len as usize) != expected_row_bytes {
            return Err(format!(
                "OpenEXR scanline payload size mismatch: expected {expected_row_bytes}, got {payload_len}"
            ));
        }
        let data_start = chunk_hdr_end;
        let data_end = data_start
            .checked_add(expected_row_bytes)
            .ok_or_else(|| "OpenEXR scanline payload end overflow".to_string())?;
        if data_end > bytes.len() {
            return Err("Truncated OpenEXR scanline pixel data".to_string());
        }

        let row_slice = &bytes[data_start..data_end];
        let row_base = row * width;
        let mut ch_off = 0usize;
        for (ch_i, ch) in channels.iter().enumerate() {
            let ch_bytes = width * ch.byte_size;
            let ch_data = &row_slice[ch_off..ch_off + ch_bytes];
            let target_lane = if has_rgb {
                if Some(ch_i) == r_idx {
                    Some(0usize)
                } else if Some(ch_i) == g_idx {
                    Some(1usize)
                } else if Some(ch_i) == b_idx {
                    Some(2usize)
                } else if Some(ch_i) == a_idx {
                    Some(3usize)
                } else {
                    None
                }
            } else if Some(ch_i) == a_idx {
                Some(3usize)
            } else {
                None
            };
            let is_luma = Some(ch_i) == y_idx;
            let is_depth = Some(ch_i) == depth_idx;
            let normal_oct_lane = if has_normal_oct {
                if Some(ch_i) == normal_oct_x_idx {
                    Some(0usize)
                } else if Some(ch_i) == normal_oct_y_idx {
                    Some(1usize)
                } else {
                    None
                }
            } else {
                None
            };
            let motion_xy_lane = if has_motion_xy {
                if Some(ch_i) == motion_x_idx {
                    Some(0usize)
                } else if Some(ch_i) == motion_y_idx {
                    Some(1usize)
                } else {
                    None
                }
            } else {
                None
            };
            let is_pose_mask = Some(ch_i) == pose_mask_idx;
            let is_crypto_asset = Some(ch_i) == crypto_asset_idx;

            for x in 0..width {
                let val: f32 = match ch.pixel_type {
                    2 => {
                        let v = f32::from_le_bytes([
                            ch_data[x * 4],
                            ch_data[x * 4 + 1],
                            ch_data[x * 4 + 2],
                            ch_data[x * 4 + 3],
                        ]);
                        if !v.is_finite() {
                            non_finite_count += 1;
                        }
                        v
                    }
                    1 => {
                        let bits = u16::from_le_bytes([ch_data[x * 2], ch_data[x * 2 + 1]]);
                        let v = half_bits_to_f32(bits);
                        if !v.is_finite() {
                            non_finite_count += 1;
                        }
                        v
                    }
                    _ => {
                        let u = u32::from_le_bytes([
                            ch_data[x * 4],
                            ch_data[x * 4 + 1],
                            ch_data[x * 4 + 2],
                            ch_data[x * 4 + 3],
                        ]);
                        u as f32
                    }
                };
                if let Some(lane) = target_lane {
                    rgba[row_base + x][lane] = val;
                } else if is_luma {
                    rgba[row_base + x][0] = val;
                    rgba[row_base + x][1] = val;
                    rgba[row_base + x][2] = val;
                }
                if is_depth {
                    if let Some(ref mut dz) = depth_z {
                        dz[row_base + x] = val;
                    }
                }
                if let Some(lane) = normal_oct_lane {
                    if let Some(ref mut no) = normal_oct {
                        no[row_base + x][lane] = val;
                    }
                }
                if let Some(lane) = motion_xy_lane {
                    if let Some(ref mut mxy) = motion_xy {
                        mxy[row_base + x][lane] = val;
                    }
                }
                if is_pose_mask {
                    if let Some(ref mut pm) = pose_mask {
                        pm[row_base + x] = val;
                    }
                }
                if is_crypto_asset {
                    if let Some(ref mut ca) = crypto_asset {
                        ca[row_base + x] = val;
                    }
                }
            }
            ch_off += ch_bytes;
        }
    }

    if seen_rows.iter().any(|&seen| !seen) {
        return Err("Missing OpenEXR scanline row".to_string());
    }

    Ok(DecodedOpenExrImage {
        width: width_u32,
        height: height_u32,
        channels: channels.into_iter().map(|c| c.name).collect(),
        rgba,
        depth_z,
        normal_oct,
        motion_xy,
        pose_mask,
        crypto_asset,
        non_finite_count,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_custom_scanline_exr(
        x_min: i32,
        y_min: i32,
        width: u32,
        height: u32,
        channel_specs: &[(&str, i32)],
        scanline_payloads: &[Vec<u8>],
    ) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&OPENEXR_MAGIC);
        out.extend_from_slice(&OPENEXR_VERSION_SCANLINE.to_le_bytes());

        let mut ch_payload = Vec::new();
        for &(name, ptype) in channel_specs {
            push_cstr(&mut ch_payload, name);
            ch_payload.extend_from_slice(&ptype.to_le_bytes());
            ch_payload.push(1);
            ch_payload.extend_from_slice(&[0u8; 3]);
            ch_payload.extend_from_slice(&1i32.to_le_bytes());
            ch_payload.extend_from_slice(&1i32.to_le_bytes());
        }
        ch_payload.push(0);
        push_exr_attr(&mut out, "channels", "chlist", &ch_payload);
        push_exr_attr(&mut out, "compression", "compression", &[0u8]);

        let mut box2i = Vec::with_capacity(16);
        box2i.extend_from_slice(&x_min.to_le_bytes());
        box2i.extend_from_slice(&y_min.to_le_bytes());
        box2i.extend_from_slice(&(x_min + (width as i32) - 1).to_le_bytes());
        box2i.extend_from_slice(&(y_min + (height as i32) - 1).to_le_bytes());
        push_exr_attr(&mut out, "dataWindow", "box2i", &box2i);
        push_exr_attr(&mut out, "displayWindow", "box2i", &box2i);
        push_exr_attr(&mut out, "lineOrder", "lineOrder", &[0u8]);
        out.push(0);

        let offset_table_start = out.len();
        out.resize(offset_table_start + (height as usize) * 8, 0);

        for (y_off, row_payload) in scanline_payloads.iter().enumerate() {
            let chunk_off = out.len() as u64;
            let entry_pos = offset_table_start + y_off * 8;
            out[entry_pos..entry_pos + 8].copy_from_slice(&chunk_off.to_le_bytes());
            out.extend_from_slice(&(y_min + y_off as i32).to_le_bytes());
            out.extend_from_slice(&(row_payload.len() as i32).to_le_bytes());
            out.extend_from_slice(row_payload);
        }
        out
    }

    #[test]
    fn openexr2_aov6_round_trip_preserves_rgba_and_depth_z_and_detects_nan() {
        let pixels = vec![
            PrevisPixelGuide64::from_raw_aov(
                [0.25, 0.50, 0.75, 1.0],
                3.25,
                [0.0, 0.0, 1.0],
                [0.02, -0.01],
                3,
                0.95,
                101,
                202,
                false,
            ),
            PrevisPixelGuide64::from_raw_aov(
                [1.25, 0.125, 0.0625, 1.0],
                12.5,
                [0.0, 1.0, 0.0],
                [0.0, 0.04],
                4,
                0.8,
                303,
                404,
                false,
            ),
            PrevisPixelGuide64::from_raw_aov(
                [0.05, 0.10, 0.20, 1.0],
                0.75,
                [1.0, 0.0, 0.0],
                [-0.03, 0.01],
                5,
                1.0,
                505,
                606,
                false,
            ),
            PrevisPixelGuide64::from_raw_aov(
                [0.80, 0.60, 0.40, 1.0],
                42.0,
                [0.0, 0.0, -1.0],
                [0.01, 0.02],
                6,
                0.99,
                707,
                808,
                false,
            ),
        ];

        let encoded = encode_openexr2_aov6_guides(2, 2, &pixels).expect("encode AOV6 EXR");
        let decoded = decode_openexr2_scanline_image(&encoded).expect("decode AOV6 EXR");

        assert_eq!((decoded.width, decoded.height), (2, 2));
        assert_eq!(decoded.non_finite_count, 0);
        assert!(decoded.channels.contains(&"DepthZ".to_string()));
        assert!(decoded.channels.contains(&"R".to_string()));
        assert!(decoded.channels.contains(&"G".to_string()));
        assert!(decoded.channels.contains(&"B".to_string()));
        let depth_z = decoded.depth_z.as_ref().expect("DepthZ decoded");
        let normal_oct = decoded.normal_oct.as_ref().expect("NormalOctX/Y decoded");
        let motion_xy = decoded.motion_xy.as_ref().expect("MotionX/Y decoded");
        let pose_mask = decoded.pose_mask.as_ref().expect("PoseMask decoded");
        let crypto_asset = decoded.crypto_asset.as_ref().expect("CryptoAsset decoded");
        assert_eq!(depth_z.len(), 4);
        assert_eq!(normal_oct.len(), 4);
        assert_eq!(motion_xy.len(), 4);
        assert_eq!(pose_mask.len(), 4);
        assert_eq!(crypto_asset.len(), 4);

        for (idx, px) in pixels.iter().enumerate() {
            assert_eq!(decoded.rgba[idx][0], px.beauty_proxy_rgba[0]);
            assert_eq!(decoded.rgba[idx][1], px.beauty_proxy_rgba[1]);
            assert_eq!(decoded.rgba[idx][2], px.beauty_proxy_rgba[2]);
            assert_eq!(decoded.rgba[idx][3], 1.0);
            assert_eq!(depth_z[idx], px.depth_normal_octa[0]);
            assert_eq!(normal_oct[idx][0], px.depth_normal_octa[1]);
            assert_eq!(normal_oct[idx][1], px.depth_normal_octa[2]);
            assert_eq!(motion_xy[idx][0], px.motion_pose_mask[0]);
            assert_eq!(motion_xy[idx][1], px.motion_pose_mask[1]);
            assert_eq!(pose_mask[idx], px.motion_pose_mask[2]);
            assert_eq!(
                crypto_asset[idx].to_bits(),
                px.cryptomatte_ids[0] & 0x7F7F_FFFF
            );
        }

        let mut nan_pixels = pixels.clone();
        nan_pixels[1].beauty_proxy_rgba[0] = f32::NAN;
        nan_pixels[2].depth_normal_octa[0] = f32::INFINITY;
        let nan_encoded =
            encode_openexr2_aov6_guides(2, 2, &nan_pixels).expect("encode NaN AOV6 EXR");
        let nan_decoded =
            decode_openexr2_scanline_image(&nan_encoded).expect("decode preserves NaN/Inf");
        assert_eq!(nan_decoded.non_finite_count, 2);
        assert!(nan_decoded.rgba[1][0].is_nan());
        assert!(nan_decoded.depth_z.as_ref().unwrap()[2].is_infinite());
    }

    #[test]
    fn openexr2_scanline_decodes_half_uint_float_and_rejects_corrupt_headers() {
        // Alphabetical channel order: A (HALF), B (HALF), DepthZ (FLOAT), G (HALF), ObjectId (UINT), R (HALF)
        let specs = [
            ("A", 1),
            ("B", 1),
            ("DepthZ", 2),
            ("G", 1),
            ("ObjectId", 0),
            ("R", 1),
        ];
        // 2x1 at non-zero dataWindow origin (10, 20)
        // Pixel 0: R=1.5 (0x3E00), G=-0.5 (0xB800), B=min subnormal 2^-24 (0x0001), A=0.5 (0x3800), DepthZ=5.5f32, ObjectId=42
        // Pixel 1: R=+Inf (0x7C00), G=qNaN (0x7E01), B=0.0 (0x0000), A=1.0 (0x3C00), DepthZ=-1.25f32, ObjectId=99
        let mut row = Vec::new();
        for h in [0x3800u16, 0x3C00u16] {
            row.extend_from_slice(&h.to_le_bytes()); // A
        }
        for h in [0x0001u16, 0x0000u16] {
            row.extend_from_slice(&h.to_le_bytes()); // B
        }
        for z in [5.5f32, -1.25f32] {
            row.extend_from_slice(&z.to_le_bytes()); // DepthZ
        }
        for h in [0xB800u16, 0x7E01u16] {
            row.extend_from_slice(&h.to_le_bytes()); // G
        }
        for id in [42u32, 99u32] {
            row.extend_from_slice(&id.to_le_bytes()); // ObjectId
        }
        for h in [0x3E00u16, 0x7C00u16] {
            row.extend_from_slice(&h.to_le_bytes()); // R
        }

        let exr = build_custom_scanline_exr(10, 20, 2, 1, &specs, &[row]);
        let decoded = decode_openexr2_scanline_image(&exr).expect("decode HALF+UINT+FLOAT EXR");
        assert_eq!((decoded.width, decoded.height), (2, 1));
        assert_eq!(decoded.non_finite_count, 2);
        assert_eq!(decoded.rgba[0][0], 1.5);
        assert_eq!(decoded.rgba[0][1], -0.5);
        assert_eq!(decoded.rgba[0][2], 2.0f32.powi(-24));
        assert_eq!(decoded.rgba[0][3], 0.5);
        assert!(decoded.rgba[1][0].is_infinite() && decoded.rgba[1][0].is_sign_positive());
        assert!(decoded.rgba[1][1].is_nan());
        assert_eq!(decoded.rgba[1][2], 0.0);
        assert_eq!(decoded.rgba[1][3], 1.0);
        assert!(decoded.normal_oct.is_none());
        assert!(decoded.motion_xy.is_none());
        assert!(decoded.pose_mask.is_none());
        assert!(decoded.crypto_asset.is_none());
        assert_eq!(decoded.depth_z.unwrap(), vec![5.5, -1.25]);

        // Fail closed on bad magic, compressed payload, and truncated offset table
        let mut bad_magic = exr.clone();
        bad_magic[0] ^= 0xFF;
        assert!(decode_openexr2_scanline_image(&bad_magic).is_err());

        let mut compressed = exr.clone();
        let comp_pos = compressed
            .windows(11)
            .position(|w| w == b"compression")
            .unwrap();
        // attr_name("compression\0") + attr_type("compression\0") + size(4B) + val(1B)
        let val_pos = comp_pos + 12 + 12 + 4;
        compressed[val_pos] = 3; // ZIP_COMPRESSION
        assert!(decode_openexr2_scanline_image(&compressed).is_err());

        let truncated = &exr[..exr.len() - 4];
        assert!(decode_openexr2_scanline_image(truncated).is_err());
    }
}
