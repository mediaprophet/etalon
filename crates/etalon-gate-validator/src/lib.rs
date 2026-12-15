//! Fail-closed broadcast QC, OpenEXR 2.0, WAV PCM, Haar DWT Anchor92 watermark,
//! and Sanctuary zero-egress pixel diff validator.
//!
//! Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.

use core::fmt;
use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;

use etalon_render::studio_story::gate_story_v3::{
    evaluate_harding_itur_bt1702_sequence, evaluate_itur_bs1770_loudness,
    extract_haar_dwt_anchor92_watermark, verify_gate_story_v3, AudioLoudnessReport,
    BroadcastQcConfig, HardingFlashReport,
};
use etalon_render::studio_story::studio_previs::{
    PrevisPixelGuide64, OPENEXR_MAGIC, OPENEXR_VERSION_SCANLINE, SANCTUARY_POSE_BIT31,
};
use serde::{Deserialize, Serialize};

const MAX_EXR_AXIS: usize = 16_384;
const MAX_EXR_TOTAL_BYTES: usize = 512 * 1024 * 1024;
const MAX_EXR_HEADER_ATTRS: usize = 256;
const MAX_EXR_CHANNELS: usize = 64;
const MAX_WAV_SAMPLES: usize = 128 * 1024 * 1024;

const EXR_FLAG_LONG_NAMES: u32 = 0x0400;
const EXR_FLAG_TILED: u32 = 0x0200;
const EXR_FLAG_DEEP: u32 = 0x0800;
const EXR_FLAG_MULTIPART: u32 = 0x1000;

const WAVE_FORMAT_PCM: u16 = 0x0001;
const WAVE_FORMAT_IEEE_FLOAT: u16 = 0x0003;
const WAVE_FORMAT_EXTENSIBLE: u16 = 0xFFFE;

const KSDATAFORMAT_SUBTYPE_PCM: [u8; 16] = [
    0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
];
const KSDATAFORMAT_SUBTYPE_IEEE_FLOAT: [u8; 16] = [
    0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
];

const SANCTUARY_SCRUBBED_CHANNELS: [&str; 10] = [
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

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GateError {
    InvalidInput(String),
    Io(String),
}

impl fmt::Display for GateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(msg) => write!(f, "invalid input: {msg}"),
            Self::Io(msg) => write!(f, "I/O error: {msg}"),
        }
    }
}

impl std::error::Error for GateError {}

fn default_fps() -> f32 {
    24.0
}

fn default_max_flash_hz() -> f32 {
    3.0
}

fn default_target_lufs() -> f32 {
    -23.0
}

fn default_lufs_tolerance_lu() -> f32 {
    1.0
}

fn default_max_true_peak_dbtp() -> f32 {
    -1.0
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GateValidationRequest {
    pub exr_paths: Vec<PathBuf>,
    pub wav_path: Option<PathBuf>,
    #[serde(default = "default_fps")]
    pub fps: f32,
    #[serde(default = "default_max_flash_hz")]
    pub max_flash_hz: f32,
    #[serde(default = "default_target_lufs")]
    pub target_lufs: f32,
    #[serde(default = "default_lufs_tolerance_lu")]
    pub lufs_tolerance_lu: f32,
    #[serde(default = "default_max_true_peak_dbtp")]
    pub max_true_peak_dbtp: f32,
    #[serde(default)]
    pub expected_watermark_hex: Option<String>,
    #[serde(default)]
    pub sanctuary_compare_exr_paths: Vec<PathBuf>,
}

impl Default for GateValidationRequest {
    fn default() -> Self {
        Self {
            exr_paths: Vec::new(),
            wav_path: None,
            fps: default_fps(),
            max_flash_hz: default_max_flash_hz(),
            target_lufs: default_target_lufs(),
            lufs_tolerance_lu: default_lufs_tolerance_lu(),
            max_true_peak_dbtp: default_max_true_peak_dbtp(),
            expected_watermark_hex: None,
            sanctuary_compare_exr_paths: Vec::new(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpenExrChannelSpec {
    pub name: String,
    pub pixel_type: u32,
    pub width_bytes: usize,
    pub p_linear: u8,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpenExr2Header {
    pub version: u32,
    pub width: u32,
    pub height: u32,
    pub data_window: [i32; 4],
    pub display_window: [i32; 4],
    pub compression: u8,
    pub line_order: u8,
    pub channels: Vec<OpenExrChannelSpec>,
    pub header_end_offset: usize,
    pub sanctuary_tainted_attr: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DecodedExrFrame {
    pub header: OpenExr2Header,
    pub rgba: Vec<[f32; 4]>,
    pub float_planes: BTreeMap<String, Vec<f32>>,
    pub uint_planes: BTreeMap<String, Vec<u32>>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DecodedWavAudio {
    pub samples_interleaved: Vec<f32>,
    pub channels: usize,
    pub sample_rate_hz: u32,
    pub bits_per_sample: u16,
    pub format_tag: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct HardingReportReceipt {
    pub frame_count: usize,
    pub max_flash_hz: f32,
    pub opposing_transition_count: u32,
    pub nan_or_inf_pixels: u64,
    pub out_of_rec2020_gamut_pixels: u64,
    pub harding_safe: bool,
    pub finite_clean: bool,
}

impl HardingReportReceipt {
    fn failed() -> Self {
        Self {
            frame_count: 0,
            max_flash_hz: 0.0,
            opposing_transition_count: 0,
            nan_or_inf_pixels: 0,
            out_of_rec2020_gamut_pixels: 0,
            harding_safe: false,
            finite_clean: false,
        }
    }

    fn from_report(r: HardingFlashReport) -> (Self, bool) {
        let finite = r.max_flash_hz.is_finite();
        let receipt = Self {
            frame_count: r.frame_count,
            max_flash_hz: if finite { r.max_flash_hz } else { 0.0 },
            opposing_transition_count: r.opposing_transition_count,
            nan_or_inf_pixels: r.nan_or_inf_pixels,
            out_of_rec2020_gamut_pixels: r.out_of_rec2020_gamut_pixels,
            harding_safe: r.harding_safe && finite,
            finite_clean: r.finite_clean && finite,
        };
        (receipt, finite)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct AudioReportReceipt {
    pub integrated_lufs: f32,
    pub true_peak_dbtp: f32,
    pub loudness_compliant: bool,
}

impl AudioReportReceipt {
    fn failed() -> Self {
        Self {
            integrated_lufs: -70.0,
            true_peak_dbtp: -120.0,
            loudness_compliant: false,
        }
    }

    fn from_report(r: AudioLoudnessReport) -> (Self, bool) {
        let finite = r.integrated_lufs.is_finite() && r.true_peak_dbtp.is_finite();
        let receipt = Self {
            integrated_lufs: if r.integrated_lufs.is_finite() {
                r.integrated_lufs
            } else {
                -70.0
            },
            true_peak_dbtp: if r.true_peak_dbtp.is_finite() {
                r.true_peak_dbtp
            } else {
                -120.0
            },
            loudness_compliant: r.loudness_compliant && finite,
        };
        (receipt, finite)
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WatermarkGateReceipt {
    pub requested: bool,
    pub expected_hex: Option<String>,
    pub extracted_hex: Option<String>,
    pub passed: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SanctuaryZeroEgressReceipt {
    pub passed: bool,
    pub compared_pair_count: usize,
    pub tainted_frame_count: usize,
    pub unscrubbed_tainted_pixels: u64,
    pub max_pixel_diff: f32,
    pub total_l1_pixel_diff: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GateValidationReceipt {
    pub schema: String,
    pub passed: bool,
    pub status: String,
    pub frame_count: usize,
    pub width: u32,
    pub height: u32,
    pub openexr_header_valid: bool,
    pub openexr_scanline_valid: bool,
    pub openexr_pixels_finite: bool,
    pub sequence_dimensions_consistent: bool,
    pub wav_valid: bool,
    pub wav_sample_rate_hz: u32,
    pub wav_channels: usize,
    pub wav_bits_per_sample: u16,
    pub exr_blake3_digests: Vec<String>,
    pub wav_blake3_digest: Option<String>,
    pub receipt_blake3_digest: String,
    pub harding: HardingReportReceipt,
    pub audio: AudioReportReceipt,
    pub gate_story_v3_all_passed: bool,
    pub watermark: WatermarkGateReceipt,
    pub sanctuary: SanctuaryZeroEgressReceipt,
    pub failure_reasons: Vec<String>,
}

struct ByteCursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> ByteCursor<'a> {
    fn new(bytes: &'a [u8], pos: usize) -> Self {
        Self { bytes, pos }
    }

    fn take(&mut self, len: usize) -> Result<&'a [u8], String> {
        let end = self
            .pos
            .checked_add(len)
            .ok_or_else(|| "byte offset overflow".to_string())?;
        let slice = self
            .bytes
            .get(self.pos..end)
            .ok_or_else(|| "unexpected EOF".to_string())?;
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }

    fn read_u32_le(&mut self) -> Result<u32, String> {
        let b: [u8; 4] = self
            .take(4)?
            .try_into()
            .map_err(|_| "truncated u32".to_string())?;
        Ok(u32::from_le_bytes(b))
    }

    fn read_i32_le(&mut self) -> Result<i32, String> {
        let b: [u8; 4] = self
            .take(4)?
            .try_into()
            .map_err(|_| "truncated i32".to_string())?;
        Ok(i32::from_le_bytes(b))
    }

    fn read_cstr(&mut self, max_len: usize) -> Result<&'a str, String> {
        let tail = self
            .bytes
            .get(self.pos..)
            .ok_or_else(|| "cursor out of bounds".to_string())?;
        let nul = tail
            .iter()
            .take(max_len + 1)
            .position(|&b| b == 0)
            .ok_or_else(|| "unterminated or oversized OpenEXR name".to_string())?;
        let raw = self.take(nul + 1)?;
        core::str::from_utf8(&raw[..nul])
            .map_err(|_| "invalid UTF-8 in OpenEXR header string".to_string())
    }
}

pub fn parse_watermark_hex(raw: &str) -> Result<u64, String> {
    let trimmed = raw.trim();
    let hex = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
        .unwrap_or(trimmed);
    if hex.is_empty() || hex.len() > 16 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(format!(
            "expected 1..=16 hexadecimal digits for 64-bit Anchor92 watermark, got `{raw}`"
        ));
    }
    u64::from_str_radix(hex, 16).map_err(|e| format!("failed to parse watermark hex `{raw}`: {e}"))
}

fn parse_box2i(payload: &[u8], label: &str) -> Result<[i32; 4], String> {
    if payload.len() != 16 {
        return Err(format!(
            "OpenEXR `{label}` attribute must be 16 bytes, got {}",
            payload.len()
        ));
    }
    let x_min = i32::from_le_bytes([payload[0], payload[1], payload[2], payload[3]]);
    let y_min = i32::from_le_bytes([payload[4], payload[5], payload[6], payload[7]]);
    let x_max = i32::from_le_bytes([payload[8], payload[9], payload[10], payload[11]]);
    let y_max = i32::from_le_bytes([payload[12], payload[13], payload[14], payload[15]]);
    if x_max < x_min || y_max < y_min {
        return Err(format!(
            "OpenEXR `{label}` has inverted bounds [{x_min}, {y_min}, {x_max}, {y_max}]"
        ));
    }
    Ok([x_min, y_min, x_max, y_max])
}

pub fn verify_openexr2_header(bytes: &[u8]) -> Result<OpenExr2Header, String> {
    if bytes.len() < 16 {
        return Err("OpenEXR file too small for magic and header".to_string());
    }
    if bytes[0..4] != OPENEXR_MAGIC {
        return Err("Invalid OpenEXR 2.0 magic header".to_string());
    }

    let ver = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    if (ver & 0xFF) != OPENEXR_VERSION_SCANLINE {
        return Err(format!("Unsupported OpenEXR version: {}", ver & 0xFF));
    }
    if (ver & EXR_FLAG_TILED) != 0 || (ver & EXR_FLAG_DEEP) != 0 || (ver & EXR_FLAG_MULTIPART) != 0
    {
        return Err(format!(
            "OpenEXR header flags 0x{ver:08x} are not single-part flat scanline"
        ));
    }
    let allowed_mask = 0xFF | EXR_FLAG_LONG_NAMES;
    if (ver & !allowed_mask) != 0 {
        return Err(format!("Unsupported OpenEXR version flags: 0x{ver:08x}"));
    }

    let max_name_len = if (ver & EXR_FLAG_LONG_NAMES) != 0 {
        255
    } else {
        31
    };

    let mut cursor = ByteCursor::new(bytes, 8);
    let mut attrs: BTreeMap<String, (String, Vec<u8>)> = BTreeMap::new();
    loop {
        let name = cursor.read_cstr(max_name_len)?;
        if name.is_empty() {
            break;
        }
        let attr_type = cursor.read_cstr(max_name_len)?;
        if attr_type.is_empty() {
            return Err(format!("OpenEXR attribute `{name}` has empty type name"));
        }
        let size_i32 = cursor.read_i32_le()?;
        if size_i32 < 0 {
            return Err(format!(
                "OpenEXR attribute `{name}` has negative size {size_i32}"
            ));
        }
        let payload = cursor.take(size_i32 as usize)?.to_vec();
        if attrs.len() >= MAX_EXR_HEADER_ATTRS {
            return Err("Excessive OpenEXR header attributes".to_string());
        }
        if attrs
            .insert(name.to_string(), (attr_type.to_string(), payload))
            .is_some()
        {
            return Err(format!("Duplicate OpenEXR attribute `{name}`"));
        }
    }

    let header_end_offset = cursor.pos;
    let require_attr = |name: &str, expected_type: &str| -> Result<&[u8], String> {
        match attrs.get(name) {
            Some((actual_type, payload)) if actual_type == expected_type => Ok(payload.as_slice()),
            Some((actual_type, _)) => Err(format!(
                "OpenEXR attribute `{name}` has type `{actual_type}`, expected `{expected_type}`"
            )),
            None => Err(format!("Missing required OpenEXR attribute `{name}`")),
        }
    };

    let compression_bytes = require_attr("compression", "compression")?;
    if compression_bytes.len() != 1 {
        return Err("OpenEXR `compression` attribute must be 1 byte".to_string());
    }
    let compression = compression_bytes[0];
    if compression != 0 {
        return Err(format!(
            "Unsupported OpenEXR compression mode {compression}; expected 0 (NO_COMPRESSION)"
        ));
    }

    let line_order_bytes = require_attr("lineOrder", "lineOrder")?;
    if line_order_bytes.len() != 1 || line_order_bytes[0] > 1 {
        return Err("OpenEXR `lineOrder` must be 0 (INCREASING_Y) or 1 (DECREASING_Y)".to_string());
    }
    let line_order = line_order_bytes[0];

    let data_window = parse_box2i(require_attr("dataWindow", "box2i")?, "dataWindow")?;
    let display_window = parse_box2i(require_attr("displayWindow", "box2i")?, "displayWindow")?;

    let width_i64 = i64::from(data_window[2]) - i64::from(data_window[0]) + 1;
    let height_i64 = i64::from(data_window[3]) - i64::from(data_window[1]) + 1;
    if !(1..=MAX_EXR_AXIS as i64).contains(&width_i64)
        || !(1..=MAX_EXR_AXIS as i64).contains(&height_i64)
    {
        return Err(format!(
            "OpenEXR dataWindow dimensions {width_i64}x{height_i64} outside 1..={MAX_EXR_AXIS}"
        ));
    }
    let width = width_i64 as u32;
    let height = height_i64 as u32;

    let aspect_bytes = require_attr("pixelAspectRatio", "float")?;
    if aspect_bytes.len() != 4 {
        return Err("OpenEXR `pixelAspectRatio` must be 4 bytes".to_string());
    }
    let aspect = f32::from_le_bytes([
        aspect_bytes[0],
        aspect_bytes[1],
        aspect_bytes[2],
        aspect_bytes[3],
    ]);
    if !aspect.is_finite() || aspect <= 0.0 {
        return Err("OpenEXR `pixelAspectRatio` must be finite and positive".to_string());
    }

    let sw_center = require_attr("screenWindowCenter", "v2f")?;
    if sw_center.len() != 8 {
        return Err("OpenEXR `screenWindowCenter` must be 8 bytes".to_string());
    }
    let sw_cx = f32::from_le_bytes([sw_center[0], sw_center[1], sw_center[2], sw_center[3]]);
    let sw_cy = f32::from_le_bytes([sw_center[4], sw_center[5], sw_center[6], sw_center[7]]);
    if !sw_cx.is_finite() || !sw_cy.is_finite() {
        return Err("OpenEXR `screenWindowCenter` must be finite".to_string());
    }

    let sw_width_bytes = require_attr("screenWindowWidth", "float")?;
    if sw_width_bytes.len() != 4 {
        return Err("OpenEXR `screenWindowWidth` must be 4 bytes".to_string());
    }
    let sw_width = f32::from_le_bytes([
        sw_width_bytes[0],
        sw_width_bytes[1],
        sw_width_bytes[2],
        sw_width_bytes[3],
    ]);
    if !sw_width.is_finite() || sw_width < 0.0 {
        return Err("OpenEXR `screenWindowWidth` must be finite and non-negative".to_string());
    }

    let chlist_bytes = require_attr("channels", "chlist")?;
    let mut ch_cursor = ByteCursor::new(chlist_bytes, 0);
    let mut channels = Vec::new();
    let mut prev_name: Option<String> = None;
    let mut has_r = false;
    let mut has_g = false;
    let mut has_b = false;

    loop {
        let ch_name = ch_cursor.read_cstr(max_name_len)?;
        if ch_name.is_empty() {
            break;
        }
        if let Some(prev) = &prev_name {
            if prev.as_str() >= ch_name {
                return Err(format!(
                    "OpenEXR channel list not strictly sorted/unique: `{prev}` before `{ch_name}`"
                ));
            }
        }
        prev_name = Some(ch_name.to_string());
        if channels.len() >= MAX_EXR_CHANNELS {
            return Err("OpenEXR channel count exceeds bounded maximum".to_string());
        }

        let pixel_type = ch_cursor.read_u32_le()?;
        let width_bytes = match pixel_type {
            0 => 4usize, // UINT
            1 => 2usize, // HALF
            2 => 4usize, // FLOAT
            _ => {
                return Err(format!(
                    "Unsupported OpenEXR pixel type {pixel_type} on channel `{ch_name}`"
                ));
            }
        };
        let p_linear = ch_cursor.read_u8()?;
        let _reserved = ch_cursor.take(3)?;
        let x_sampling = ch_cursor.read_i32_le()?;
        let y_sampling = ch_cursor.read_i32_le()?;
        if x_sampling != 1 || y_sampling != 1 {
            return Err(format!(
                "Subsampled OpenEXR channel `{ch_name}` ({x_sampling}x{y_sampling}) is unsupported"
            ));
        }

        match ch_name {
            "R" => {
                if pixel_type != 1 && pixel_type != 2 {
                    return Err("OpenEXR channel `R` must be HALF or FLOAT".to_string());
                }
                has_r = true;
            }
            "G" => {
                if pixel_type != 1 && pixel_type != 2 {
                    return Err("OpenEXR channel `G` must be HALF or FLOAT".to_string());
                }
                has_g = true;
            }
            "B" => {
                if pixel_type != 1 && pixel_type != 2 {
                    return Err("OpenEXR channel `B` must be HALF or FLOAT".to_string());
                }
                has_b = true;
            }
            "A" => {
                if pixel_type != 1 && pixel_type != 2 {
                    return Err("OpenEXR channel `A` must be HALF or FLOAT".to_string());
                }
            }
            _ => {}
        }

        channels.push(OpenExrChannelSpec {
            name: ch_name.to_string(),
            pixel_type,
            width_bytes,
            p_linear,
        });
    }

    if ch_cursor.pos != chlist_bytes.len() {
        return Err("Trailing bytes after OpenEXR channel list terminator".to_string());
    }
    if !has_r || !has_g || !has_b {
        return Err("OpenEXR file must include R, G, and B float/half channels".to_string());
    }

    let bytes_per_pixel: usize = channels.iter().try_fold(0usize, |acc, c| {
        acc.checked_add(c.width_bytes)
            .ok_or_else(|| "OpenEXR pixel stride overflow".to_string())
    })?;
    let total_pixels = (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| "OpenEXR pixel count overflow".to_string())?;
    let total_pixel_bytes = total_pixels
        .checked_mul(bytes_per_pixel)
        .ok_or_else(|| "OpenEXR payload byte size overflow".to_string())?;
    if total_pixel_bytes > MAX_EXR_TOTAL_BYTES {
        return Err(format!(
            "OpenEXR payload ({total_pixel_bytes} bytes) exceeds limit ({MAX_EXR_TOTAL_BYTES})"
        ));
    }

    let offset_table_bytes = (height as usize)
        .checked_mul(8)
        .ok_or_else(|| "OpenEXR offset table overflow".to_string())?;
    let table_end = header_end_offset
        .checked_add(offset_table_bytes)
        .ok_or_else(|| "OpenEXR offset table end overflow".to_string())?;
    if table_end > bytes.len() {
        return Err("Truncated OpenEXR scanline offset table".to_string());
    }

    let sanctuary_tainted_attr = [
        "sanctuaryTainted",
        "sanctuary_tainted",
        "sanctuary_scrubbed",
    ]
    .iter()
    .any(|key| match attrs.get(*key) {
        Some((kind, payload)) if kind == "int" && payload.len() == 4 => {
            i32::from_le_bytes([payload[0], payload[1], payload[2], payload[3]]) != 0
        }
        Some((_, payload)) => payload.iter().any(|&b| b != 0),
        None => false,
    });

    Ok(OpenExr2Header {
        version: ver,
        width,
        height,
        data_window,
        display_window,
        compression,
        line_order,
        channels,
        header_end_offset,
        sanctuary_tainted_attr,
    })
}

#[inline]
fn decode_ieee754_half(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = (bits >> 10) & 0x1F;
    let mant = bits & 0x03FF;
    if exp == 0 {
        if mant == 0 {
            f32::from_bits(sign)
        } else {
            let sign_f = if sign != 0 { -1.0f32 } else { 1.0f32 };
            sign_f * (mant as f32) * (1.0f32 / 16_777_216.0f32)
        }
    } else if exp == 31 {
        if mant == 0 {
            f32::from_bits(sign | 0x7F80_0000)
        } else {
            f32::NAN
        }
    } else {
        f32::from_bits(sign | (((exp as u32) + 112) << 23) | ((mant as u32) << 13))
    }
}

pub fn read_openexr2_scanline_rgba(bytes: &[u8]) -> Result<DecodedExrFrame, String> {
    let header = verify_openexr2_header(bytes)?;
    let width = header.width as usize;
    let height = header.height as usize;
    let pixel_count = width * height;
    let table_start = header.header_end_offset;
    let table_end = table_start + height * 8;
    let offset_table = &bytes[table_start..table_end];

    let row_data_bytes: usize = header.channels.iter().map(|c| width * c.width_bytes).sum();
    let chunk_total_bytes = 8usize
        .checked_add(row_data_bytes)
        .ok_or_else(|| "OpenEXR scanline chunk size overflow".to_string())?;

    let mut float_planes: BTreeMap<String, Vec<f32>> = BTreeMap::new();
    let mut uint_planes: BTreeMap<String, Vec<u32>> = BTreeMap::new();
    for ch in &header.channels {
        if ch.pixel_type == 0 {
            uint_planes.insert(ch.name.clone(), vec![0u32; pixel_count]);
        } else {
            float_planes.insert(ch.name.clone(), vec![0.0f32; pixel_count]);
        }
    }

    let descending = header.line_order == 1;
    let mut prev_pos: Option<usize> = None;

    for (row_idx, off_bytes) in offset_table.chunks_exact(8).enumerate() {
        let raw_off = u64::from_le_bytes([
            off_bytes[0],
            off_bytes[1],
            off_bytes[2],
            off_bytes[3],
            off_bytes[4],
            off_bytes[5],
            off_bytes[6],
            off_bytes[7],
        ]);
        let pos = usize::try_from(raw_off)
            .map_err(|_| "OpenEXR scanline offset exceeds address space".to_string())?;
        let chunk_end = pos
            .checked_add(chunk_total_bytes)
            .filter(|&end| end <= bytes.len())
            .ok_or_else(|| format!("Truncated OpenEXR scanline chunk at row {row_idx}"))?;

        if pos < table_end {
            return Err(format!(
                "OpenEXR scanline offset {pos} overlaps header/offset table"
            ));
        }
        if let Some(prior) = prev_pos {
            if descending {
                if chunk_end > prior {
                    return Err(
                        "OpenEXR scanlines violate DECREASING_Y order or overlap".to_string()
                    );
                }
            } else if pos < prior + chunk_total_bytes {
                return Err("OpenEXR scanlines violate INCREASING_Y order or overlap".to_string());
            }
        }
        prev_pos = Some(pos);

        let mut scan = ByteCursor::new(bytes, pos);
        let y_coord = scan.read_i32_le()?;
        let expected_y = i64::from(header.data_window[1]) + (row_idx as i64);
        if i64::from(y_coord) != expected_y {
            return Err(format!(
                "OpenEXR scanline y-coordinate {y_coord} does not match expected {expected_y}"
            ));
        }
        let payload_len_i32 = scan.read_i32_le()?;
        if payload_len_i32 < 0 || (payload_len_i32 as usize) != row_data_bytes {
            return Err(format!(
                "OpenEXR scanline payload size {payload_len_i32} does not match expected {row_data_bytes}"
            ));
        }

        let row_offset = row_idx * width;
        for ch in &header.channels {
            let raw_ch = scan.take(width * ch.width_bytes)?;
            match ch.pixel_type {
                0 => {
                    let dst = uint_planes
                        .get_mut(&ch.name)
                        .ok_or_else(|| format!("Missing UINT buffer `{}`", ch.name))?;
                    for (x, sample) in raw_ch.chunks_exact(4).enumerate() {
                        dst[row_offset + x] =
                            u32::from_le_bytes([sample[0], sample[1], sample[2], sample[3]]);
                    }
                }
                1 => {
                    let dst = float_planes
                        .get_mut(&ch.name)
                        .ok_or_else(|| format!("Missing HALF buffer `{}`", ch.name))?;
                    for (x, sample) in raw_ch.chunks_exact(2).enumerate() {
                        let v = decode_ieee754_half(u16::from_le_bytes([sample[0], sample[1]]));
                        if !v.is_finite() {
                            return Err(format!(
                                "Non-finite OpenEXR sample in channel `{}` at row {row_idx}, col {x}",
                                ch.name
                            ));
                        }
                        dst[row_offset + x] = v;
                    }
                }
                2 => {
                    let dst = float_planes
                        .get_mut(&ch.name)
                        .ok_or_else(|| format!("Missing FLOAT buffer `{}`", ch.name))?;
                    for (x, sample) in raw_ch.chunks_exact(4).enumerate() {
                        let v = f32::from_le_bytes([sample[0], sample[1], sample[2], sample[3]]);
                        if !v.is_finite() {
                            return Err(format!(
                                "Non-finite OpenEXR sample in channel `{}` at row {row_idx}, col {x}",
                                ch.name
                            ));
                        }
                        dst[row_offset + x] = v;
                    }
                }
                other => {
                    return Err(format!("Unsupported OpenEXR pixel type {other}"));
                }
            }
        }
    }

    let r_plane = float_planes
        .get("R")
        .ok_or_else(|| "Missing `R` plane".to_string())?;
    let g_plane = float_planes
        .get("G")
        .ok_or_else(|| "Missing `G` plane".to_string())?;
    let b_plane = float_planes
        .get("B")
        .ok_or_else(|| "Missing `B` plane".to_string())?;
    let a_plane = float_planes.get("A");

    let mut rgba = Vec::with_capacity(pixel_count);
    for i in 0..pixel_count {
        let a = a_plane.map_or(1.0f32, |p| p[i]);
        rgba.push([r_plane[i], g_plane[i], b_plane[i], a]);
    }

    Ok(DecodedExrFrame {
        header,
        rgba,
        float_planes,
        uint_planes,
    })
}

pub fn read_wav_pcm_f32(bytes: &[u8]) -> Result<DecodedWavAudio, String> {
    if bytes.len() < 12 {
        return Err("WAV file too small for RIFF/WAVE header".to_string());
    }
    if &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err("Invalid RIFF/WAVE magic header".to_string());
    }

    let riff_size = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) as usize;
    if riff_size < 4 {
        return Err("Invalid RIFF chunk size".to_string());
    }
    let riff_end = 8usize
        .checked_add(riff_size)
        .filter(|&end| end <= bytes.len())
        .ok_or_else(|| "Truncated RIFF WAV payload".to_string())?;

    struct FmtHeader {
        effective_format: u16,
        channels: usize,
        sample_rate_hz: u32,
        block_align: usize,
        bits_per_sample: u16,
    }

    let mut fmt: Option<FmtHeader> = None;
    let mut decoded_samples: Option<Vec<f32>> = None;
    let mut offset = 12usize;

    while offset + 8 <= riff_end {
        let chunk_id = &bytes[offset..offset + 4];
        let chunk_size = u32::from_le_bytes([
            bytes[offset + 4],
            bytes[offset + 5],
            bytes[offset + 6],
            bytes[offset + 7],
        ]) as usize;
        let payload_start = offset + 8;
        let payload_end = payload_start
            .checked_add(chunk_size)
            .filter(|&end| end <= riff_end)
            .ok_or_else(|| "Truncated WAV subchunk".to_string())?;
        let payload = &bytes[payload_start..payload_end];

        if chunk_id == b"fmt " {
            if fmt.is_some() {
                return Err("Duplicate WAV `fmt ` chunk".to_string());
            }
            if payload.len() < 16 {
                return Err("Truncated WAV `fmt ` chunk".to_string());
            }
            let format_tag = u16::from_le_bytes([payload[0], payload[1]]);
            let channels = u16::from_le_bytes([payload[2], payload[3]]) as usize;
            let sample_rate_hz =
                u32::from_le_bytes([payload[4], payload[5], payload[6], payload[7]]);
            let block_align = u16::from_le_bytes([payload[12], payload[13]]) as usize;
            let bits_per_sample = u16::from_le_bytes([payload[14], payload[15]]);

            let effective_format = match format_tag {
                WAVE_FORMAT_PCM => WAVE_FORMAT_PCM,
                WAVE_FORMAT_IEEE_FLOAT => WAVE_FORMAT_IEEE_FLOAT,
                WAVE_FORMAT_EXTENSIBLE => {
                    if payload.len() < 40 {
                        return Err("Truncated WAVE_FORMAT_EXTENSIBLE `fmt ` chunk".to_string());
                    }
                    let subformat: [u8; 16] = payload[24..40]
                        .try_into()
                        .map_err(|_| "Invalid WAV subformat GUID".to_string())?;
                    if subformat == KSDATAFORMAT_SUBTYPE_PCM {
                        WAVE_FORMAT_PCM
                    } else if subformat == KSDATAFORMAT_SUBTYPE_IEEE_FLOAT {
                        WAVE_FORMAT_IEEE_FLOAT
                    } else {
                        return Err("Unsupported WAVE_FORMAT_EXTENSIBLE subformat GUID".to_string());
                    }
                }
                other => {
                    return Err(format!("Unsupported WAV audio format tag 0x{other:04x}"));
                }
            };

            if channels == 0 || channels > 32 {
                return Err(format!("Unsupported WAV channel count {channels}"));
            }
            if sample_rate_hz == 0 || sample_rate_hz > 384_000 {
                return Err(format!("Unsupported WAV sample rate {sample_rate_hz} Hz"));
            }

            let valid_bits = match effective_format {
                WAVE_FORMAT_PCM => matches!(bits_per_sample, 16 | 24 | 32),
                WAVE_FORMAT_IEEE_FLOAT => bits_per_sample == 32,
                _ => false,
            };
            if !valid_bits {
                return Err(format!(
                    "Unsupported WAV bits-per-sample {bits_per_sample} for format {effective_format}"
                ));
            }
            let expected_align = channels * ((bits_per_sample as usize) / 8);
            if block_align == 0 || block_align != expected_align {
                return Err(format!(
                    "WAV block_align {block_align} does not match channels*bytes ({expected_align})"
                ));
            }

            fmt = Some(FmtHeader {
                effective_format,
                channels,
                sample_rate_hz,
                block_align,
                bits_per_sample,
            });
        } else if chunk_id == b"data" {
            let hdr = fmt
                .as_ref()
                .ok_or_else(|| "WAV `data` chunk appeared before `fmt ` chunk".to_string())?;
            if decoded_samples.is_some() {
                return Err("Duplicate WAV `data` chunk".to_string());
            }
            if payload.is_empty() || payload.len() % hdr.block_align != 0 {
                return Err("WAV `data` chunk is empty or misaligned to block_align".to_string());
            }

            let bytes_per_sample = (hdr.bits_per_sample as usize) / 8;
            let sample_count = payload.len() / bytes_per_sample;
            if sample_count > MAX_WAV_SAMPLES {
                return Err(format!(
                    "WAV sample count {sample_count} exceeds limit {MAX_WAV_SAMPLES}"
                ));
            }

            let mut samples = Vec::with_capacity(sample_count);
            match (hdr.effective_format, hdr.bits_per_sample) {
                (WAVE_FORMAT_PCM, 16) => {
                    for s in payload.chunks_exact(2) {
                        let raw = i16::from_le_bytes([s[0], s[1]]);
                        samples.push((raw as f32) / 32768.0f32);
                    }
                }
                (WAVE_FORMAT_PCM, 24) => {
                    for s in payload.chunks_exact(3) {
                        let sign = if (s[2] & 0x80) != 0 { 0xFFu8 } else { 0x00u8 };
                        let raw = i32::from_le_bytes([s[0], s[1], s[2], sign]);
                        samples.push((raw as f64 / 8_388_608.0f64) as f32);
                    }
                }
                (WAVE_FORMAT_PCM, 32) => {
                    for s in payload.chunks_exact(4) {
                        let raw = i32::from_le_bytes([s[0], s[1], s[2], s[3]]);
                        samples.push((raw as f64 / 2_147_483_648.0f64) as f32);
                    }
                }
                (WAVE_FORMAT_IEEE_FLOAT, 32) => {
                    for (idx, s) in payload.chunks_exact(4).enumerate() {
                        let v = f32::from_le_bytes([s[0], s[1], s[2], s[3]]);
                        if !v.is_finite() {
                            return Err(format!("Non-finite float32 WAV sample at index {idx}"));
                        }
                        samples.push(v);
                    }
                }
                _ => {
                    return Err("Unsupported WAV PCM sample encoding".to_string());
                }
            }

            decoded_samples = Some(samples);
        }

        let pad = chunk_size & 1;
        offset = payload_end.saturating_add(pad).min(riff_end);
    }

    let hdr = fmt.ok_or_else(|| "Missing WAV `fmt ` chunk".to_string())?;
    let samples_interleaved =
        decoded_samples.ok_or_else(|| "Missing WAV `data` chunk".to_string())?;

    Ok(DecodedWavAudio {
        samples_interleaved,
        channels: hdr.channels,
        sample_rate_hz: hdr.sample_rate_hz,
        bits_per_sample: hdr.bits_per_sample,
        format_tag: hdr.effective_format,
    })
}

fn evaluate_sanctuary_gate(
    frames: &[DecodedExrFrame],
    compare_frames: &[DecodedExrFrame],
) -> (SanctuaryZeroEgressReceipt, Vec<String>) {
    let mut reasons = Vec::new();
    let mut tainted_frame_count = 0usize;
    let mut unscrubbed_tainted_pixels = 0u64;
    let mut max_pixel_diff = 0.0f32;
    let mut total_l1_pixel_diff = 0.0f64;

    if frames.is_empty() {
        reasons.push("Sanctuary gate: no decoded EXR frames provided".to_string());
        return (
            SanctuaryZeroEgressReceipt {
                passed: false,
                compared_pair_count: 0,
                tainted_frame_count: 0,
                unscrubbed_tainted_pixels: 0,
                max_pixel_diff: 0.0,
                total_l1_pixel_diff: 0.0,
            },
            reasons,
        );
    }

    for (f_idx, frame) in frames.iter().enumerate() {
        let px_count = frame.rgba.len();
        let pose_float = frame.float_planes.get("PoseMask");
        let pose_uint = frame.uint_planes.get("PoseMask");

        let mut tainted_indices = Vec::new();
        if frame.header.sanctuary_tainted_attr {
            tainted_indices.extend(0..px_count);
        } else {
            for p_idx in 0..px_count {
                let float_bit31 = pose_float.is_some_and(|p| p[p_idx] >= 2_147_483_648.0f32);
                let uint_bit31 = pose_uint.is_some_and(|p| (p[p_idx] & SANCTUARY_POSE_BIT31) != 0);
                if float_bit31 || uint_bit31 {
                    tainted_indices.push(p_idx);
                }
            }
        }

        if !tainted_indices.is_empty() {
            tainted_frame_count += 1;
            for p_idx in tainted_indices {
                let mut pixel_egress_l1 = 0.0f64;
                let mut pixel_max = 0.0f32;
                for ch_name in SANCTUARY_SCRUBBED_CHANNELS {
                    if let Some(plane) = frame.float_planes.get(ch_name) {
                        let v = plane[p_idx].abs();
                        pixel_egress_l1 += v as f64;
                        pixel_max = pixel_max.max(v);
                    } else if let Some(plane) = frame.uint_planes.get(ch_name) {
                        if plane[p_idx] != 0 {
                            pixel_egress_l1 += 1.0;
                            pixel_max = pixel_max.max(1.0);
                        }
                    }
                }
                if pixel_max > 0.0 {
                    unscrubbed_tainted_pixels += 1;
                    max_pixel_diff = max_pixel_diff.max(pixel_max);
                    total_l1_pixel_diff += pixel_egress_l1;
                }
            }
        }

        // Verify PrevisPixelGuide64 Sanctuary shield invariance on actual frame radiance samples
        let sample_a = frame.rgba[0];
        let sample_b = frame.rgba.last().copied().unwrap_or(sample_a);
        let alt_b = if sample_a == sample_b {
            [
                (sample_a[0] + 0.37).fract(),
                (sample_a[1] + 0.53).fract(),
                (sample_a[2] + 0.71).fract(),
                1.0,
            ]
        } else {
            sample_b
        };
        let guide_a = PrevisPixelGuide64::from_raw_aov(
            sample_a,
            4.0,
            [0.0, 0.0, 1.0],
            [0.02, -0.01],
            11,
            0.95,
            101,
            201,
            true,
        );
        let guide_b = PrevisPixelGuide64::from_raw_aov(
            alt_b,
            9.5,
            [0.6, 0.8, 0.0],
            [-0.04, 0.03],
            SANCTUARY_POSE_BIT31 | 29,
            0.88,
            303,
            404,
            false,
        );
        if !guide_a.is_sanctuary_scrubbed() || !guide_b.is_sanctuary_scrubbed() {
            reasons.push(format!(
                "Sanctuary gate: PrevisPixelGuide64 failed sanctuary scrub invariant at frame {f_idx}"
            ));
        }
        let guide_diff: f32 = guide_a
            .beauty_proxy_rgba
            .iter()
            .zip(guide_b.beauty_proxy_rgba.iter())
            .chain(
                guide_a
                    .depth_normal_octa
                    .iter()
                    .zip(guide_b.depth_normal_octa.iter()),
            )
            .chain(
                guide_a
                    .motion_pose_mask
                    .iter()
                    .zip(guide_b.motion_pose_mask.iter()),
            )
            .map(|(a, b)| (a - b).abs())
            .sum();
        if guide_diff != 0.0 || guide_a.cryptomatte_ids != guide_b.cryptomatte_ids {
            max_pixel_diff = max_pixel_diff.max(guide_diff.max(1.0));
            total_l1_pixel_diff += guide_diff as f64;
            reasons.push(format!(
                "Sanctuary gate: PrevisPixelGuide64 zero-egress leak diff={guide_diff} at frame {f_idx}"
            ));
        }
    }

    if unscrubbed_tainted_pixels > 0 {
        reasons.push(format!(
            "Sanctuary gate failed: {unscrubbed_tainted_pixels} tainted pixel(s) exhibited non-zero egress (max_diff={max_pixel_diff:.6})"
        ));
    }

    let compared_pair_count = compare_frames.len();
    if !compare_frames.is_empty() {
        if compare_frames.len() != frames.len() {
            reasons.push(format!(
                "Sanctuary gate: compare frame count {} does not match primary EXR count {}",
                compare_frames.len(),
                frames.len()
            ));
        } else {
            for (idx, (a, b)) in frames.iter().zip(compare_frames.iter()).enumerate() {
                if (a.header.width, a.header.height) != (b.header.width, b.header.height) {
                    reasons.push(format!(
                        "Sanctuary gate: dimension mismatch on compare frame {idx} ({}x{} vs {}x{})",
                        a.header.width, a.header.height, b.header.width, b.header.height
                    ));
                    continue;
                }
                if a.float_planes.len() != b.float_planes.len()
                    || a.uint_planes.len() != b.uint_planes.len()
                {
                    reasons.push(format!(
                        "Sanctuary gate: channel set mismatch on compare frame {idx}"
                    ));
                    continue;
                }
                for (ch_name, plane_a) in &a.float_planes {
                    let Some(plane_b) = b.float_planes.get(ch_name) else {
                        reasons.push(format!(
                            "Sanctuary gate: missing channel `{ch_name}` in compare frame {idx}"
                        ));
                        continue;
                    };
                    for (&va, &vb) in plane_a.iter().zip(plane_b.iter()) {
                        let d = (va - vb).abs();
                        if d > 0.0 {
                            max_pixel_diff = max_pixel_diff.max(d);
                            total_l1_pixel_diff += d as f64;
                        }
                    }
                }
                for (ch_name, plane_a) in &a.uint_planes {
                    let Some(plane_b) = b.uint_planes.get(ch_name) else {
                        reasons.push(format!(
                            "Sanctuary gate: missing UINT channel `{ch_name}` in compare frame {idx}"
                        ));
                        continue;
                    };
                    for (&ua, &ub) in plane_a.iter().zip(plane_b.iter()) {
                        if ua != ub {
                            max_pixel_diff = max_pixel_diff.max(1.0);
                            total_l1_pixel_diff += 1.0;
                        }
                    }
                }
            }
            if max_pixel_diff > 0.0 || total_l1_pixel_diff > 0.0 {
                reasons.push(format!(
                    "Sanctuary zero-egress pixel diff gate failed across {compared_pair_count} pair(s): max_diff={max_pixel_diff:.6}, l1_diff={total_l1_pixel_diff:.6}"
                ));
            }
        }
    }

    let passed = unscrubbed_tainted_pixels == 0
        && max_pixel_diff == 0.0
        && total_l1_pixel_diff == 0.0
        && reasons.is_empty();

    (
        SanctuaryZeroEgressReceipt {
            passed,
            compared_pair_count,
            tainted_frame_count,
            unscrubbed_tainted_pixels,
            max_pixel_diff,
            total_l1_pixel_diff,
        },
        reasons,
    )
}

pub fn validate_gate_request(
    req: &GateValidationRequest,
) -> Result<GateValidationReceipt, GateError> {
    if req.exr_paths.is_empty() {
        return Err(GateError::InvalidInput(
            "at least one `--exr` frame path is required".to_string(),
        ));
    }
    let wav_path = req.wav_path.as_ref().ok_or_else(|| {
        GateError::InvalidInput("required `--wav` audio path is missing".to_string())
    })?;
    if !req.fps.is_finite() || req.fps <= 0.0 {
        return Err(GateError::InvalidInput(format!(
            "fps must be finite and > 0.0, got {}",
            req.fps
        )));
    }
    if !req.max_flash_hz.is_finite() || req.max_flash_hz <= 0.0 {
        return Err(GateError::InvalidInput(format!(
            "max_flash_hz must be finite and > 0.0, got {}",
            req.max_flash_hz
        )));
    }
    if !req.target_lufs.is_finite() {
        return Err(GateError::InvalidInput(format!(
            "target_lufs must be finite, got {}",
            req.target_lufs
        )));
    }
    if !req.lufs_tolerance_lu.is_finite() || req.lufs_tolerance_lu <= 0.0 {
        return Err(GateError::InvalidInput(format!(
            "lufs_tolerance_lu must be finite and > 0.0, got {}",
            req.lufs_tolerance_lu
        )));
    }
    if !req.max_true_peak_dbtp.is_finite() {
        return Err(GateError::InvalidInput(format!(
            "max_true_peak_dbtp must be finite, got {}",
            req.max_true_peak_dbtp
        )));
    }
    if !req.sanctuary_compare_exr_paths.is_empty()
        && req.sanctuary_compare_exr_paths.len() != req.exr_paths.len()
    {
        return Err(GateError::InvalidInput(format!(
            "sanctuary compare EXR count ({}) must match EXR frame count ({})",
            req.sanctuary_compare_exr_paths.len(),
            req.exr_paths.len()
        )));
    }

    let expected_wm_u64 = match &req.expected_watermark_hex {
        Some(hex) => Some(parse_watermark_hex(hex).map_err(GateError::InvalidInput)?),
        None => None,
    };

    let mut exr_raw_blobs = Vec::with_capacity(req.exr_paths.len());
    let mut exr_blake3_digests = Vec::with_capacity(req.exr_paths.len());
    for p in &req.exr_paths {
        let bytes = fs::read(p)
            .map_err(|e| GateError::Io(format!("failed to read EXR `{}`: {e}", p.display())))?;
        exr_blake3_digests.push(blake3::hash(&bytes).to_hex().to_string());
        exr_raw_blobs.push((p, bytes));
    }

    let wav_bytes = fs::read(wav_path)
        .map_err(|e| GateError::Io(format!("failed to read WAV `{}`: {e}", wav_path.display())))?;
    let wav_blake3_digest = Some(blake3::hash(&wav_bytes).to_hex().to_string());

    let mut compare_raw_blobs = Vec::with_capacity(req.sanctuary_compare_exr_paths.len());
    for p in &req.sanctuary_compare_exr_paths {
        let bytes = fs::read(p).map_err(|e| {
            GateError::Io(format!(
                "failed to read Sanctuary compare EXR `{}`: {e}",
                p.display()
            ))
        })?;
        compare_raw_blobs.push((p, bytes));
    }

    let mut failure_reasons = Vec::new();
    let mut openexr_header_valid = true;
    let mut openexr_scanline_valid = true;
    let mut openexr_pixels_finite = true;
    let mut sequence_dimensions_consistent = true;
    let mut decoded_frames = Vec::with_capacity(exr_raw_blobs.len());
    let mut seq_dims: Option<(u32, u32)> = None;

    for (idx, (path, bytes)) in exr_raw_blobs.iter().enumerate() {
        if let Err(err) = verify_openexr2_header(bytes) {
            openexr_header_valid = false;
            openexr_scanline_valid = false;
            failure_reasons.push(format!(
                "EXR[{idx}] `{}` header invalid: {err}",
                path.display()
            ));
            continue;
        }
        match read_openexr2_scanline_rgba(bytes) {
            Ok(frame) => {
                let dims = (frame.header.width, frame.header.height);
                match seq_dims {
                    None => seq_dims = Some(dims),
                    Some(expected) if expected != dims => {
                        sequence_dimensions_consistent = false;
                        failure_reasons.push(format!(
                            "EXR[{idx}] `{}` dimensions {}x{} differ from frame 0 {}x{}",
                            path.display(),
                            dims.0,
                            dims.1,
                            expected.0,
                            expected.1
                        ));
                    }
                    Some(_) => {}
                }
                decoded_frames.push(frame);
            }
            Err(err) => {
                openexr_scanline_valid = false;
                if err.contains("Non-finite OpenEXR sample") {
                    openexr_pixels_finite = false;
                }
                failure_reasons.push(format!(
                    "EXR[{idx}] `{}` scanline readback failed: {err}",
                    path.display()
                ));
            }
        }
    }

    let mut decoded_compare_frames = Vec::with_capacity(compare_raw_blobs.len());
    for (idx, (path, bytes)) in compare_raw_blobs.iter().enumerate() {
        match read_openexr2_scanline_rgba(bytes) {
            Ok(frame) => decoded_compare_frames.push(frame),
            Err(err) => {
                if err.contains("Non-finite OpenEXR sample") {
                    openexr_pixels_finite = false;
                }
                failure_reasons.push(format!(
                    "Sanctuary compare EXR[{idx}] `{}` invalid: {err}",
                    path.display()
                ));
            }
        }
    }

    let decoded_wav = match read_wav_pcm_f32(&wav_bytes) {
        Ok(wav) => Some(wav),
        Err(err) => {
            failure_reasons.push(format!("WAV `{}` invalid: {err}", wav_path.display()));
            None
        }
    };
    let wav_valid = decoded_wav.is_some();

    let cfg = BroadcastQcConfig {
        fps: req.fps,
        max_harding_flash_hz: req.max_flash_hz,
        target_lufs: req.target_lufs,
        lufs_tolerance_lu: req.lufs_tolerance_lu,
        max_true_peak_dbtp: req.max_true_peak_dbtp,
    };

    let frames_rgba: Vec<Vec<[f32; 4]>> = decoded_frames.iter().map(|f| f.rgba.clone()).collect();
    let all_exr_decoded = openexr_header_valid
        && openexr_scanline_valid
        && openexr_pixels_finite
        && sequence_dimensions_consistent
        && decoded_frames.len() == req.exr_paths.len();

    let (harding, audio, gate_story_v3_all_passed) = match (all_exr_decoded, &decoded_wav) {
        (true, Some(wav)) => {
            let qc = verify_gate_story_v3(
                &frames_rgba,
                &wav.samples_interleaved,
                wav.channels,
                wav.sample_rate_hz,
                &cfg,
            );
            let (h_rec, h_fin) = HardingReportReceipt::from_report(qc.harding);
            let (a_rec, a_fin) = AudioReportReceipt::from_report(qc.audio);
            if !h_rec.finite_clean {
                openexr_pixels_finite = false;
                failure_reasons.push(format!(
                    "gate_story_v3 detected {} non-finite pixel(s)",
                    h_rec.nan_or_inf_pixels
                ));
            }
            if !h_rec.harding_safe {
                failure_reasons.push(format!(
                    "ITU-R BT.1702 Harding flash gate failed: {:.3} Hz >= {:.3} Hz ceiling",
                    h_rec.max_flash_hz, req.max_flash_hz
                ));
            }
            if !a_rec.loudness_compliant {
                failure_reasons.push(format!(
                    "ITU-R BS.1770-4 loudness gate failed: {:.2} LUFS (target {:.2} +/- {:.2} LUFS), true peak {:.2} dBTP (limit <= {:.2} dBTP)",
                    a_rec.integrated_lufs,
                    req.target_lufs,
                    req.lufs_tolerance_lu,
                    a_rec.true_peak_dbtp,
                    req.max_true_peak_dbtp
                ));
            }
            (h_rec, a_rec, qc.all_gates_passed && h_fin && a_fin)
        }
        (false, Some(wav)) => {
            let a_raw = evaluate_itur_bs1770_loudness(
                &wav.samples_interleaved,
                wav.channels,
                wav.sample_rate_hz,
                cfg.target_lufs,
                cfg.lufs_tolerance_lu,
                cfg.max_true_peak_dbtp,
            );
            let (a_rec, _) = AudioReportReceipt::from_report(a_raw);
            if !a_rec.loudness_compliant {
                failure_reasons.push(format!(
                    "ITU-R BS.1770-4 loudness gate failed: {:.2} LUFS (target {:.2} +/- {:.2} LUFS), true peak {:.2} dBTP (limit <= {:.2} dBTP)",
                    a_rec.integrated_lufs,
                    req.target_lufs,
                    req.lufs_tolerance_lu,
                    a_rec.true_peak_dbtp,
                    req.max_true_peak_dbtp
                ));
            }
            (HardingReportReceipt::failed(), a_rec, false)
        }
        (true, None) => {
            let h_raw = evaluate_harding_itur_bt1702_sequence(
                &frames_rgba,
                cfg.fps,
                cfg.max_harding_flash_hz,
            );
            let (h_rec, _) = HardingReportReceipt::from_report(h_raw);
            if !h_rec.finite_clean {
                openexr_pixels_finite = false;
                failure_reasons.push(format!(
                    "gate_story_v3 detected {} non-finite pixel(s)",
                    h_rec.nan_or_inf_pixels
                ));
            }
            if !h_rec.harding_safe {
                failure_reasons.push(format!(
                    "ITU-R BT.1702 Harding flash gate failed: {:.3} Hz >= {:.3} Hz ceiling",
                    h_rec.max_flash_hz, req.max_flash_hz
                ));
            }
            (h_rec, AudioReportReceipt::failed(), false)
        }
        (false, None) => (
            HardingReportReceipt::failed(),
            AudioReportReceipt::failed(),
            false,
        ),
    };

    let watermark = match expected_wm_u64 {
        None => WatermarkGateReceipt {
            requested: false,
            expected_hex: None,
            extracted_hex: None,
            passed: true,
        },
        Some(expected_u64) => {
            let expected_hex_norm = format!("0x{expected_u64:016x}");
            if all_exr_decoded && !decoded_frames.is_empty() {
                let f0 = &decoded_frames[0];
                match extract_haar_dwt_anchor92_watermark(
                    f0.header.width as usize,
                    f0.header.height as usize,
                    &f0.rgba,
                ) {
                    Ok(extracted_u64) => {
                        let extracted_hex = format!("0x{extracted_u64:016x}");
                        let matched = extracted_u64 == expected_u64;
                        if !matched {
                            failure_reasons.push(format!(
                                "Haar DWT Anchor92 watermark mismatch: expected {expected_hex_norm}, extracted {extracted_hex}"
                            ));
                        }
                        WatermarkGateReceipt {
                            requested: true,
                            expected_hex: Some(expected_hex_norm),
                            extracted_hex: Some(extracted_hex),
                            passed: matched,
                        }
                    }
                    Err(err) => {
                        failure_reasons.push(format!(
                            "Haar DWT Anchor92 watermark extraction failed: {err}"
                        ));
                        WatermarkGateReceipt {
                            requested: true,
                            expected_hex: Some(expected_hex_norm),
                            extracted_hex: None,
                            passed: false,
                        }
                    }
                }
            } else {
                failure_reasons.push(
                    "Haar DWT Anchor92 watermark requested but frame 0 could not be decoded"
                        .to_string(),
                );
                WatermarkGateReceipt {
                    requested: true,
                    expected_hex: Some(expected_hex_norm),
                    extracted_hex: None,
                    passed: false,
                }
            }
        }
    };

    let (sanctuary, sanctuary_reasons) = if all_exr_decoded
        && decoded_compare_frames.len() == req.sanctuary_compare_exr_paths.len()
    {
        evaluate_sanctuary_gate(&decoded_frames, &decoded_compare_frames)
    } else {
        (
            SanctuaryZeroEgressReceipt {
                passed: false,
                compared_pair_count: req.sanctuary_compare_exr_paths.len(),
                tainted_frame_count: 0,
                unscrubbed_tainted_pixels: 0,
                max_pixel_diff: 0.0,
                total_l1_pixel_diff: 0.0,
            },
            vec![
                "Sanctuary zero-egress gate failed closed due to undecodable EXR frame(s)"
                    .to_string(),
            ],
        )
    };
    failure_reasons.extend(sanctuary_reasons);

    let passed = openexr_header_valid
        && openexr_scanline_valid
        && openexr_pixels_finite
        && sequence_dimensions_consistent
        && wav_valid
        && gate_story_v3_all_passed
        && watermark.passed
        && sanctuary.passed
        && failure_reasons.is_empty();

    let status = if passed {
        "passed".to_string()
    } else {
        "failed".to_string()
    };

    let (width, height) = seq_dims.unwrap_or((0, 0));
    let (wav_sample_rate_hz, wav_channels, wav_bits_per_sample) = match &decoded_wav {
        Some(w) => (w.sample_rate_hz, w.channels, w.bits_per_sample),
        None => (0, 0, 0),
    };

    let mut receipt_hasher = blake3::Hasher::new_derive_key("etalon:gate-validator:receipt:v1");
    receipt_hasher.update(&[u8::from(passed)]);
    receipt_hasher.update(&(req.exr_paths.len() as u64).to_le_bytes());
    for dig in &exr_blake3_digests {
        receipt_hasher.update(dig.as_bytes());
    }
    if let Some(wdig) = &wav_blake3_digest {
        receipt_hasher.update(wdig.as_bytes());
    }
    receipt_hasher.update(&harding.max_flash_hz.to_le_bytes());
    receipt_hasher.update(&audio.integrated_lufs.to_le_bytes());
    receipt_hasher.update(&audio.true_peak_dbtp.to_le_bytes());
    receipt_hasher.update(&sanctuary.max_pixel_diff.to_le_bytes());
    let receipt_blake3_digest = receipt_hasher.finalize().to_hex().to_string();

    Ok(GateValidationReceipt {
        schema: "etalon.gate-validator.receipt/v1".to_string(),
        passed,
        status,
        frame_count: req.exr_paths.len(),
        width,
        height,
        openexr_header_valid,
        openexr_scanline_valid,
        openexr_pixels_finite,
        sequence_dimensions_consistent,
        wav_valid,
        wav_sample_rate_hz,
        wav_channels,
        wav_bits_per_sample,
        exr_blake3_digests,
        wav_blake3_digest,
        receipt_blake3_digest,
        harding,
        audio,
        gate_story_v3_all_passed,
        watermark,
        sanctuary,
        failure_reasons,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::sync::atomic::{AtomicU64, Ordering};
    use etalon_render::studio_story::gate_story_v3::embed_haar_dwt_anchor92_watermark;
    use etalon_render::studio_story::studio_previs::encode_openexr2_aov6_guides;

    static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

    struct TempTestDir(PathBuf);

    impl TempTestDir {
        fn new(label: &str) -> Self {
            let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "etalon_gate_validator_{label}_{}_{seq}",
                std::process::id()
            ));
            fs::create_dir_all(&dir).expect("create temp test dir");
            Self(dir)
        }

        fn path(&self) -> &std::path::Path {
            &self.0
        }
    }

    impl Drop for TempTestDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn encode_wav_pcm16(channels: u16, sample_rate_hz: u32, interleaved: &[f32]) -> Vec<u8> {
        let data_bytes = interleaved.len() * 2;
        let riff_size = 36 + data_bytes;
        let mut out = Vec::with_capacity(44 + data_bytes);
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&(riff_size as u32).to_le_bytes());
        out.extend_from_slice(b"WAVE");
        out.extend_from_slice(b"fmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes()); // PCM
        out.extend_from_slice(&channels.to_le_bytes());
        out.extend_from_slice(&sample_rate_hz.to_le_bytes());
        let byte_rate = sample_rate_hz * u32::from(channels) * 2;
        let block_align = channels * 2;
        out.extend_from_slice(&byte_rate.to_le_bytes());
        out.extend_from_slice(&block_align.to_le_bytes());
        out.extend_from_slice(&16u16.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&(data_bytes as u32).to_le_bytes());
        for &s in interleaved {
            let clamped = s.clamp(-1.0, 0.9999695);
            let q = (clamped * 32768.0).round() as i16;
            out.extend_from_slice(&q.to_le_bytes());
        }
        out
    }

    fn encode_wav_f32(channels: u16, sample_rate_hz: u32, interleaved: &[f32]) -> Vec<u8> {
        let data_bytes = interleaved.len() * 4;
        let riff_size = 36 + data_bytes;
        let mut out = Vec::with_capacity(44 + data_bytes);
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&(riff_size as u32).to_le_bytes());
        out.extend_from_slice(b"WAVE");
        out.extend_from_slice(b"fmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&3u16.to_le_bytes()); // IEEE_FLOAT
        out.extend_from_slice(&channels.to_le_bytes());
        out.extend_from_slice(&sample_rate_hz.to_le_bytes());
        let byte_rate = sample_rate_hz * u32::from(channels) * 4;
        let block_align = channels * 4;
        out.extend_from_slice(&byte_rate.to_le_bytes());
        out.extend_from_slice(&block_align.to_le_bytes());
        out.extend_from_slice(&32u16.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&(data_bytes as u32).to_le_bytes());
        for &s in interleaved {
            out.extend_from_slice(&s.to_le_bytes());
        }
        out
    }

    fn encode_exr_rgba_float(width: u32, height: u32, pixels: &[[f32; 4]]) -> Vec<u8> {
        let guides: Vec<PrevisPixelGuide64> = pixels
            .iter()
            .map(|&px| {
                PrevisPixelGuide64::from_raw_aov(
                    px,
                    4.0,
                    [0.0, 0.0, 1.0],
                    [0.0, 0.0],
                    1,
                    1.0,
                    1,
                    1,
                    false,
                )
            })
            .collect();
        encode_openexr2_aov6_guides(width, height, &guides).expect("encode OpenEXR 2.0")
    }

    fn encode_standard_4ch_exr(width: u32, height: u32, pixels: &[[f32; 4]]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&OPENEXR_MAGIC);
        out.extend_from_slice(&OPENEXR_VERSION_SCANLINE.to_le_bytes());

        let mut ch = Vec::new();
        for name in ["A", "B", "G", "R"] {
            ch.extend_from_slice(name.as_bytes());
            ch.push(0);
            ch.extend_from_slice(&2i32.to_le_bytes()); // FLOAT
            ch.push(1);
            ch.extend_from_slice(&[0u8; 3]);
            ch.extend_from_slice(&1i32.to_le_bytes());
            ch.extend_from_slice(&1i32.to_le_bytes());
        }
        ch.push(0);

        let push_attr = |buf: &mut Vec<u8>, name: &str, ty: &str, val: &[u8]| {
            buf.extend_from_slice(name.as_bytes());
            buf.push(0);
            buf.extend_from_slice(ty.as_bytes());
            buf.push(0);
            buf.extend_from_slice(&(val.len() as i32).to_le_bytes());
            buf.extend_from_slice(val);
        };
        push_attr(&mut out, "channels", "chlist", &ch);
        push_attr(&mut out, "compression", "compression", &[0]);
        let mut box2i = Vec::with_capacity(16);
        box2i.extend_from_slice(&0i32.to_le_bytes());
        box2i.extend_from_slice(&0i32.to_le_bytes());
        box2i.extend_from_slice(&((width as i32) - 1).to_le_bytes());
        box2i.extend_from_slice(&((height as i32) - 1).to_le_bytes());
        push_attr(&mut out, "dataWindow", "box2i", &box2i);
        push_attr(&mut out, "displayWindow", "box2i", &box2i);
        push_attr(&mut out, "lineOrder", "lineOrder", &[0]);
        push_attr(&mut out, "pixelAspectRatio", "float", &1.0f32.to_le_bytes());
        push_attr(&mut out, "screenWindowCenter", "v2f", &[0u8; 8]);
        push_attr(
            &mut out,
            "screenWindowWidth",
            "float",
            &1.0f32.to_le_bytes(),
        );
        out.push(0);

        let row_bytes = (width as usize) * 4 * 4;
        let first_off = out.len() + (height as usize) * 8;
        for y in 0..(height as usize) {
            out.extend_from_slice(&((first_off + y * (8 + row_bytes)) as u64).to_le_bytes());
        }
        for y in 0..(height as usize) {
            out.extend_from_slice(&(y as i32).to_le_bytes());
            out.extend_from_slice(&(row_bytes as i32).to_le_bytes());
            let row = &pixels[y * (width as usize)..(y + 1) * (width as usize)];
            for c_idx in [3usize, 2, 1, 0] {
                for px in row {
                    out.extend_from_slice(&px[c_idx].to_le_bytes());
                }
            }
        }
        out
    }

    fn calibrated_23_lufs_stereo_pcm(sr: u32, seconds: f32) -> Vec<f32> {
        let frames = ((sr as f32) * seconds) as usize;
        let amp = 0.0766f32;
        let mut pcm = Vec::with_capacity(frames * 2);
        for i in 0..frames {
            let s = ((i as f32) * core::f32::consts::TAU * 440.0 / (sr as f32)).sin() * amp;
            pcm.push(s);
            pcm.push(s);
        }
        pcm
    }

    #[test]
    fn valid_exr_and_calibrated_23_lufs_wav_pass_all_gates_with_json_receipt() {
        let tmp = TempTestDir::new("pass");
        let width = 16u32;
        let height = 16u32;
        let wm_digest = 0x5145_4350_4332_5041u64;

        let mut frame0_px = vec![[0.25f32, 0.25, 0.25, 1.0]; (width * height) as usize];
        embed_haar_dwt_anchor92_watermark(
            width as usize,
            height as usize,
            &mut frame0_px,
            wm_digest,
            0.004,
        )
        .expect("embed Anchor92 watermark");

        let mut exr_paths = Vec::with_capacity(24);
        for idx in 0..24 {
            let p = tmp.path().join(format!("frame_{idx:03}.exr"));
            let exr_bytes = if idx == 0 {
                encode_exr_rgba_float(width, height, &frame0_px)
            } else {
                let steady = vec![[0.25f32, 0.25, 0.25, 1.0]; (width * height) as usize];
                encode_exr_rgba_float(width, height, &steady)
            };
            fs::write(&p, exr_bytes).expect("write EXR");
            exr_paths.push(p);
        }

        let pcm = calibrated_23_lufs_stereo_pcm(48_000, 1.0);
        let wav_path = tmp.path().join("calibrated_23lufs.wav");
        fs::write(&wav_path, encode_wav_pcm16(2, 48_000, &pcm)).expect("write WAV");

        let req = GateValidationRequest {
            exr_paths,
            wav_path: Some(wav_path),
            expected_watermark_hex: Some(format!("{wm_digest:016x}")),
            ..GateValidationRequest::default()
        };

        let receipt = validate_gate_request(&req).expect("validation runs");
        assert!(receipt.passed, "expected all gates to pass: {receipt:?}");
        assert_eq!(receipt.status, "passed");
        assert!(receipt.openexr_header_valid);
        assert!(receipt.openexr_scanline_valid);
        assert!(receipt.openexr_pixels_finite);
        assert!(receipt.wav_valid);
        assert!(receipt.harding.harding_safe);
        assert!(receipt.harding.max_flash_hz < 3.0);
        assert!(receipt.audio.loudness_compliant);
        assert!((receipt.audio.integrated_lufs - (-23.0)).abs() <= 1.0);
        assert!(receipt.audio.true_peak_dbtp <= -1.0);
        assert!(receipt.watermark.passed);
        assert_eq!(
            receipt.watermark.extracted_hex.as_deref(),
            Some("0x5145435043325041")
        );
        assert!(receipt.sanctuary.passed);
        assert!(receipt.failure_reasons.is_empty());

        let json_str = serde_json::to_string_pretty(&receipt).expect("serialize JSON receipt");
        let parsed: GateValidationReceipt =
            serde_json::from_str(&json_str).expect("deserialize JSON receipt");
        assert_eq!(parsed, receipt);
    }

    #[test]
    fn twelve_hz_strobe_fails_harding_gate() {
        let tmp = TempTestDir::new("harding_fail");
        let width = 16u32;
        let height = 16u32;

        let mut exr_paths = Vec::with_capacity(25);
        for idx in 0..25 {
            let v = if idx % 2 == 0 { 0.02f32 } else { 0.92f32 };
            let px = vec![[v, v, v, 1.0]; (width * height) as usize];
            let p = tmp.path().join(format!("strobe_{idx:03}.exr"));
            fs::write(&p, encode_exr_rgba_float(width, height, &px)).expect("write strobe EXR");
            exr_paths.push(p);
        }

        let pcm = calibrated_23_lufs_stereo_pcm(48_000, 1.0);
        let wav_path = tmp.path().join("calibrated.wav");
        fs::write(&wav_path, encode_wav_pcm16(2, 48_000, &pcm)).expect("write WAV");

        let req = GateValidationRequest {
            exr_paths,
            wav_path: Some(wav_path),
            ..GateValidationRequest::default()
        };

        let receipt = validate_gate_request(&req).expect("validation evaluates strobe");
        assert!(!receipt.passed);
        assert_eq!(receipt.status, "failed");
        assert!(!receipt.harding.harding_safe);
        assert!(
            receipt.harding.max_flash_hz >= 11.5,
            "expected ~12 Hz strobe detection, got {}",
            receipt.harding.max_flash_hz
        );
        assert!(receipt.audio.loudness_compliant);
        assert!(receipt
            .failure_reasons
            .iter()
            .any(|r| r.contains("Harding flash gate failed")));
    }

    #[test]
    fn overloud_audio_fails_bs1770_gate() {
        let tmp = TempTestDir::new("audio_fail");
        let width = 16u32;
        let height = 16u32;

        let px = vec![[0.25f32, 0.25, 0.25, 1.0]; (width * height) as usize];
        let exr_path = tmp.path().join("steady.exr");
        fs::write(&exr_path, encode_exr_rgba_float(width, height, &px)).expect("write EXR");

        let sr = 48_000u32;
        let mut loud_pcm = Vec::with_capacity((sr as usize) * 2);
        for i in 0..(sr as usize) {
            let s = ((i as f32) * core::f32::consts::TAU * 440.0 / (sr as f32)).sin() * 0.70;
            loud_pcm.push(s);
            loud_pcm.push(s);
        }
        let wav_path = tmp.path().join("loud_f32.wav");
        fs::write(&wav_path, encode_wav_f32(2, sr, &loud_pcm)).expect("write f32 WAV");

        let req = GateValidationRequest {
            exr_paths: vec![exr_path],
            wav_path: Some(wav_path),
            ..GateValidationRequest::default()
        };

        let receipt = validate_gate_request(&req).expect("validation evaluates overloud WAV");
        assert!(!receipt.passed);
        assert_eq!(receipt.status, "failed");
        assert!(receipt.wav_valid);
        assert!(receipt.harding.harding_safe);
        assert!(!receipt.audio.loudness_compliant);
        assert!(receipt.audio.integrated_lufs > -10.0);
        assert!(receipt
            .failure_reasons
            .iter()
            .any(|r| r.contains("BS.1770-4")));
    }

    #[test]
    fn corrupted_exr_header_fails_closed() {
        assert!(verify_openexr2_header(b"NOT_AN_EXR_FILE_0123456789").is_err());

        let valid = encode_standard_4ch_exr(16, 16, &vec![[0.2, 0.2, 0.2, 1.0]; 256]);
        assert!(verify_openexr2_header(&valid).is_ok());

        // Corrupt version flag to deep-data (0x0802) -> must reject
        let mut deep_corrupt = valid.clone();
        deep_corrupt[4..8].copy_from_slice(&0x0000_0802u32.to_le_bytes());
        assert!(verify_openexr2_header(&deep_corrupt).is_err());

        let tmp = TempTestDir::new("corrupt_exr");
        let bad_exr_path = tmp.path().join("corrupted.exr");
        fs::write(&bad_exr_path, &deep_corrupt).expect("write corrupted EXR");

        let pcm = calibrated_23_lufs_stereo_pcm(48_000, 1.0);
        let wav_path = tmp.path().join("calibrated.wav");
        fs::write(&wav_path, encode_wav_pcm16(2, 48_000, &pcm)).expect("write WAV");

        let req = GateValidationRequest {
            exr_paths: vec![bad_exr_path],
            wav_path: Some(wav_path),
            ..GateValidationRequest::default()
        };

        let receipt = validate_gate_request(&req).expect("corrupted EXR returns failed receipt");
        assert!(!receipt.passed);
        assert_eq!(receipt.status, "failed");
        assert!(!receipt.openexr_header_valid);
        assert!(!receipt.openexr_scanline_valid);
        assert!(!receipt.gate_story_v3_all_passed);
        assert!(!receipt.failure_reasons.is_empty());
    }

    #[test]
    fn nan_exr_pixel_and_sanctuary_leak_fail_closed() {
        let tmp = TempTestDir::new("nan_sanctuary");
        let mut nan_px = vec![[0.2f32, 0.2, 0.2, 1.0]; 16 * 16];
        nan_px[10][1] = f32::NAN;
        let nan_exr = encode_standard_4ch_exr(16, 16, &nan_px);
        assert!(verify_openexr2_header(&nan_exr).is_ok());
        assert!(read_openexr2_scanline_rgba(&nan_exr).is_err());

        let nan_path = tmp.path().join("nan_pixel.exr");
        fs::write(&nan_path, &nan_exr).expect("write NaN EXR");
        let pcm = calibrated_23_lufs_stereo_pcm(48_000, 1.0);
        let wav_path = tmp.path().join("calibrated.wav");
        fs::write(&wav_path, encode_wav_pcm16(2, 48_000, &pcm)).expect("write WAV");

        let nan_receipt = validate_gate_request(&GateValidationRequest {
            exr_paths: vec![nan_path],
            wav_path: Some(wav_path.clone()),
            ..GateValidationRequest::default()
        })
        .expect("NaN EXR returns failed receipt");
        assert!(!nan_receipt.passed);
        assert!(!nan_receipt.openexr_pixels_finite);

        // Sanctuary zero-egress pixel diff: two scrubbed distinct persons -> 0.0 diff (pass)
        let person_a: Vec<PrevisPixelGuide64> = (0..256)
            .map(|_| {
                PrevisPixelGuide64::from_raw_aov(
                    [0.82, 0.31, 0.19, 1.0],
                    3.2,
                    [0.0, 1.0, 0.0],
                    [0.05, -0.02],
                    SANCTUARY_POSE_BIT31 | 7,
                    0.99,
                    111,
                    222,
                    true,
                )
            })
            .collect();
        let person_b: Vec<PrevisPixelGuide64> = (0..256)
            .map(|_| {
                PrevisPixelGuide64::from_raw_aov(
                    [0.14, 0.77, 0.52, 1.0],
                    7.4,
                    [1.0, 0.0, 0.0],
                    [-0.03, 0.08],
                    SANCTUARY_POSE_BIT31 | 19,
                    0.91,
                    333,
                    444,
                    true,
                )
            })
            .collect();

        let exr_a = tmp.path().join("sanctuary_a.exr");
        let exr_b = tmp.path().join("sanctuary_b.exr");
        let exr_leak = tmp.path().join("sanctuary_leak.exr");
        fs::write(
            &exr_a,
            encode_openexr2_aov6_guides(16, 16, &person_a).expect("encode a"),
        )
        .expect("write a");
        fs::write(
            &exr_b,
            encode_openexr2_aov6_guides(16, 16, &person_b).expect("encode b"),
        )
        .expect("write b");
        fs::write(
            &exr_leak,
            encode_exr_rgba_float(16, 16, &vec![[0.5, 0.3, 0.2, 1.0]; 256]),
        )
        .expect("write leak");

        let clean_sanc = validate_gate_request(&GateValidationRequest {
            exr_paths: vec![exr_a.clone()],
            wav_path: Some(wav_path.clone()),
            sanctuary_compare_exr_paths: vec![exr_b],
            ..GateValidationRequest::default()
        })
        .expect("clean sanctuary pair");
        assert!(clean_sanc.passed);
        assert!(clean_sanc.sanctuary.passed);
        assert_eq!(clean_sanc.sanctuary.max_pixel_diff, 0.0);

        let leaked_sanc = validate_gate_request(&GateValidationRequest {
            exr_paths: vec![exr_a.clone()],
            wav_path: Some(wav_path.clone()),
            sanctuary_compare_exr_paths: vec![exr_leak],
            ..GateValidationRequest::default()
        })
        .expect("leaked sanctuary pair");
        assert!(!leaked_sanc.passed);
        assert!(!leaked_sanc.sanctuary.passed);
        assert!(leaked_sanc.sanctuary.max_pixel_diff > 0.0);

        // Wrong expected watermark must fail closed even when EXR + WAV pass
        let bad_wm = validate_gate_request(&GateValidationRequest {
            exr_paths: vec![exr_a],
            wav_path: Some(wav_path),
            expected_watermark_hex: Some("0xdeadbeefcafebabe".to_string()),
            ..GateValidationRequest::default()
        })
        .expect("watermark mismatch returns failed receipt");
        assert!(!bad_wm.passed);
        assert!(!bad_wm.watermark.passed);

        // IEEE-754 binary16 decoder sanity checks
        assert_eq!(decode_ieee754_half(0x3C00), 1.0);
        assert_eq!(decode_ieee754_half(0x3800), 0.5);
        assert!(!decode_ieee754_half(0x7C00).is_finite());
        assert!(decode_ieee754_half(0x7E00).is_nan());
    }
}
