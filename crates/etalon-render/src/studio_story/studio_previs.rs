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
