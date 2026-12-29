//! Etalon Output Adaptation Suite (`OUT-01` through `OUT-06`).
//!
//! Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.
//!
//! Provides:
//! - [`OUTPUT_ADAPTATION_WGSL`]: SOTA multi-entry-point WGSL shader (`vs_output_adaptation`,
//!   `fs_output_adaptation`, `cs_output_adaptation_pass`) supporting all 6 output adaptation modes.
//! - [`OutputAdaptationMode`] & 128-byte 16-byte-aligned [`OutputAdaptationUniforms`] (`bytemuck::Pod`).
//! - Software/CPU reference evaluator mirroring every mode bit-faithfully for deterministic verification.
//! - [`validate_output_adaptation_shader_prism`]: Multi-backend Prism validation across WGSL,
//!   Prism IR, SPIR-V, WebGL2 GLSL ES 3.00, and struct ABI layout verification.

use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Canonical WGSL shader implementing `OUT-01` through `OUT-06`.
pub const OUTPUT_ADAPTATION_WGSL: &str = include_str!("shaders/output_adaptation_out01_06.wgsl");

/// Input color encoding is linear CIE 1931 XYZ (D65); if unset (and `REC2020` unset), input is linear sRGB.
pub const OUTPUT_FLAG_INPUT_IS_CIE_XYZ: u32 = 1u32 << 0;
/// Destination attachment performs hardware sRGB OETF conversion (shader outputs linear BT.709 under SDR).
pub const OUTPUT_FLAG_SURFACE_IS_SRGB_HW: u32 = 1u32 << 1;
/// Enables zero-mean triangular-PDF Interleaved Gradient Noise (IGN) dithering.
pub const OUTPUT_FLAG_ENABLE_DITHER: u32 = 1u32 << 2;
/// Input color encoding is already linear ITU-R BT.2020 (when `INPUT_IS_CIE_XYZ` is unset).
pub const OUTPUT_FLAG_INPUT_IS_REC2020: u32 = 1u32 << 3;
/// Transfer mask shift inside `mode_flags[3]` (`0 = SDR`, `1 = ST-2084 PQ`, `2 = BT.2100 HLG`).
pub const OUTPUT_TRANSFER_SHIFT: u32 = 4;
/// Marks the `ANVIL_HW_PROFILE` tier (`bits 8..10`) as explicitly set (otherwise defaults to `H3`).
pub const OUTPUT_FLAG_HW_PROFILE_EXPLICIT: u32 = 1u32 << 6;
/// Bit shift for `ANVIL_HW_PROFILE` (`0..=5`) inside `mode_flags[3]`.
pub const OUTPUT_HW_PROFILE_SHIFT: u32 = 8;

const OA_PI: f32 = 3.14159265359;
const OA_TAU: f32 = 6.28318530718;
const OA_INV_PI: f32 = 0.31830988618;

/// Output adaptation pipeline mode (`OUT-01`..`OUT-06`).
#[repr(u32)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum OutputAdaptationMode {
    /// `OUT-01`: Linear `CIE XYZ -> Rec.2020` + ST-2084 PQ / HLG / AgX / ACES / PBR-Neutral + IGN dither.
    #[default]
    Out01Rec2020Hdr = 0,
    /// `OUT-02`: Equidistant / orthographic fulldome fisheye ray-projection remap.
    Out02FulldomeFisheye = 1,
    /// `OUT-03`: Multi-view plenoptic quilt / SLM angular-spectrum phase light-field tile synthesis.
    Out03PlenopticQuilt = 2,
    /// `OUT-04`: Radial foveated XR gaze-centered warp + lateral chromatic dispersion pre-compensation.
    Out04FoveatedXr = 3,
    /// `OUT-05`: Real temporal ITU-R BT.1702 Harding `< 3.0 Hz` luminance & saturated-red flash regulator.
    Out05HardingTemporal = 4,
    /// `OUT-06`: WebGL2 1-TU Morton 2x2 packed EMF compat atlas sampling path.
    Out06WebGl2Atlas = 5,
    /// `OUT-07`: Multi-frustum / multi-display seam-safe adaptation (`output_adaptation_out07.wgsl`).
    Out07MultiFrustumDisplay = 6,
}

impl OutputAdaptationMode {
    /// Returns the integer mode selector written to `OutputAdaptationUniforms::mode_flags[0]`.
    #[must_use]
    pub const fn as_u32(self) -> u32 {
        self as u32
    }

    /// Parses an integer mode selector into [`OutputAdaptationMode`].
    #[must_use]
    pub const fn from_u32(value: u32) -> Option<Self> {
        match value {
            0 => Some(Self::Out01Rec2020Hdr),
            1 => Some(Self::Out02FulldomeFisheye),
            2 => Some(Self::Out03PlenopticQuilt),
            3 => Some(Self::Out04FoveatedXr),
            4 => Some(Self::Out05HardingTemporal),
            5 => Some(Self::Out06WebGl2Atlas),
            6 => Some(Self::Out07MultiFrustumDisplay),
            _ => None,
        }
    }
}

/// Output display EOTF / OETF transfer function.
#[repr(u32)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum OutputTransferCurve {
    /// Standard dynamic range (sRGB OETF or linear Rec.709 when `OUTPUT_FLAG_SURFACE_IS_SRGB_HW` is set).
    #[default]
    Sdr = 0,
    /// SMPTE ST-2084 Perceptual Quantizer (HDR10, 0..10,000 nits in Rec.2020).
    St2084Pq = 1,
    /// ITU-R BT.2100 Hybrid Log-Gamma (HLG, Rec.2020).
    HlgBt2100 = 2,
}

/// Wide-gamut tone mapping curve executed in linear Rec.2020.
#[repr(u32)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum OutputTonemapCurve {
    /// AgX wide-gamut curve with highlight desaturation roll-off.
    #[default]
    Agx = 0,
    /// Stephen Hill ACES Filmic RRT+ODT curve.
    AcesFilmic = 1,
    /// Khronos PBR-Neutral hue-preserving display transform.
    PbrNeutral = 2,
    /// Linear pass-through (used for calibrated HDR/diagnostic bypass).
    Bypass = 3,
}

/// 128-byte (`8 x vec4`) 16-byte-aligned Rust POD mirror of WGSL `OutputAdaptationUniforms`.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct OutputAdaptationUniforms {
    /// `[mode_u32, submode_u32, tonemap_curve_u32, color_flags_u32]`
    pub mode_flags: [u32; 4],
    /// `[viewport_width_px, viewport_height_px, inv_viewport_width_px, inv_viewport_height_px]`
    pub viewport_px_inv: [f32; 4],
    /// `[exposure_scale, dither_strength, hdr_reference_white_nits, frame_index_f32]`
    pub exposure_dither_nits_frame: [f32; 4],
    /// `[wb_r, wb_g, wb_b, hdr_peak_nits]`
    pub white_balance_and_peak: [f32; 4],
    /// `[dome_fov_rad, dome_tilt_rad, quilt_cols, quilt_rows]`
    pub fisheye_quilt_params: [f32; 4],
    /// `[view_cone_rad, slm_wavelength_um, gaze_uv_x, gaze_uv_y]`
    pub quilt_slm_fovea_params: [f32; 4],
    /// `[fovea_inner_radius, fovea_periphery_compression, chromatic_dispersion_r_b, fovea_edge_falloff]`
    pub fovea_chromatic_params: [f32; 4],
    /// `[dt_sec, max_flash_hz, atlas_tile_id, atlas_tiles_per_side_log2]`
    pub harding_and_atlas_params: [f32; 4],
}

const _: () = assert!(core::mem::size_of::<OutputAdaptationUniforms>() == 128);
const _: () = assert!(core::mem::align_of::<OutputAdaptationUniforms>() == 16);

impl Default for OutputAdaptationUniforms {
    fn default() -> Self {
        Self::from_viewport(OutputAdaptationMode::Out01Rec2020Hdr, 1280, 720)
    }
}

impl OutputAdaptationUniforms {
    /// Constructs a deterministic uniform block configured for `mode` and viewport dimensions.
    #[must_use]
    pub fn from_viewport(mode: OutputAdaptationMode, width_px: u32, height_px: u32) -> Self {
        let w = (width_px.max(1)) as f32;
        let h = (height_px.max(1)) as f32;
        Self {
            mode_flags: [
                mode.as_u32(),
                0,
                OutputTonemapCurve::Agx as u32,
                OUTPUT_FLAG_INPUT_IS_CIE_XYZ | OUTPUT_FLAG_ENABLE_DITHER,
            ],
            viewport_px_inv: [w, h, 1.0 / w, 1.0 / h],
            exposure_dither_nits_frame: [1.0, 1.0, 100.0, 0.0],
            white_balance_and_peak: [1.0, 1.0, 1.0, 1000.0],
            fisheye_quilt_params: [OA_PI, 0.0, 8.0, 6.0],
            quilt_slm_fovea_params: [0.785_398_2, 0.532, 0.5, 0.5],
            fovea_chromatic_params: [0.18, 0.65, 0.012, 0.0],
            harding_and_atlas_params: [1.0 / 24.0, 2.5, 0.0, 2.0],
        }
    }

    /// Returns the parsed [`OutputAdaptationMode`], if valid.
    #[must_use]
    pub const fn mode(&self) -> Option<OutputAdaptationMode> {
        OutputAdaptationMode::from_u32(self.mode_flags[0])
    }

    /// Sets the mode-specific submode (`OUT-01` transfer, `OUT-02` orthographic, `OUT-03` SLM phase, etc.).
    #[must_use]
    pub const fn with_submode(mut self, submode: u32) -> Self {
        self.mode_flags[1] = submode;
        self
    }

    /// Configures output transfer function (`SDR` / `ST-2084 PQ` / `HLG`) in both `color_flags` and `OUT-01` submode.
    #[must_use]
    pub const fn with_transfer(mut self, transfer: OutputTransferCurve) -> Self {
        let cleared = self.mode_flags[3] & !(3u32 << OUTPUT_TRANSFER_SHIFT);
        self.mode_flags[3] = cleared | ((transfer as u32) << OUTPUT_TRANSFER_SHIFT);
        if self.mode_flags[0] == OutputAdaptationMode::Out01Rec2020Hdr as u32 {
            self.mode_flags[1] = transfer as u32;
        }
        self
    }

    /// Configures the wide-gamut tone mapping curve.
    #[must_use]
    pub const fn with_tonemap(mut self, curve: OutputTonemapCurve) -> Self {
        self.mode_flags[2] = curve as u32;
        self
    }

    /// Replaces color-space / dithering flags while preserving encoded transfer and Anvil profile bits.
    #[must_use]
    pub const fn with_color_flags(mut self, base_flags: u32) -> Self {
        let preserve = self.mode_flags[3]
            & ((3u32 << OUTPUT_TRANSFER_SHIFT)
                | OUTPUT_FLAG_HW_PROFILE_EXPLICIT
                | (7u32 << OUTPUT_HW_PROFILE_SHIFT));
        self.mode_flags[3] = (base_flags & 0x0F) | preserve;
        self
    }

    /// Encodes the Anvil hardware profile tier `H0..H5` (`0..=5`) into the color flags lane.
    #[must_use]
    pub const fn with_anvil_hw_profile(mut self, hw_profile: u32) -> Self {
        let clamped = if hw_profile > 5 { 5 } else { hw_profile };
        let cleared = self.mode_flags[3] & !(7u32 << OUTPUT_HW_PROFILE_SHIFT);
        self.mode_flags[3] =
            cleared | OUTPUT_FLAG_HW_PROFILE_EXPLICIT | (clamped << OUTPUT_HW_PROFILE_SHIFT);
        self
    }

    /// Resolves the effective Anvil hardware profile tier (`0..=5`, defaulting to `3`).
    #[must_use]
    pub const fn anvil_hw_profile(&self) -> u32 {
        let flags = self.mode_flags[3];
        if (flags & OUTPUT_FLAG_HW_PROFILE_EXPLICIT) != 0 {
            let encoded = (flags >> OUTPUT_HW_PROFILE_SHIFT) & 7;
            if encoded > 5 {
                5
            } else {
                encoded
            }
        } else {
            3
        }
    }

    /// Sets linear exposure, dither strength, reference white nits, peak nits, and frame index.
    #[must_use]
    pub const fn with_hdr_and_dither(
        mut self,
        exposure_scale: f32,
        dither_strength: f32,
        reference_white_nits: f32,
        peak_nits: f32,
        frame_index: u32,
    ) -> Self {
        self.exposure_dither_nits_frame = [
            exposure_scale,
            dither_strength,
            reference_white_nits,
            frame_index as f32,
        ];
        self.white_balance_and_peak[3] = peak_nits;
        self
    }

    /// Configures `OUT-02` fulldome fisheye parameters (`orthographic = false` -> equidistant).
    #[must_use]
    pub const fn with_fisheye(mut self, fov_rad: f32, tilt_rad: f32, orthographic: bool) -> Self {
        self.mode_flags[0] = OutputAdaptationMode::Out02FulldomeFisheye as u32;
        self.mode_flags[1] = if orthographic { 1 } else { 0 };
        self.fisheye_quilt_params[0] = fov_rad;
        self.fisheye_quilt_params[1] = tilt_rad;
        self
    }

    /// Configures `OUT-03` plenoptic quilt / SLM light-field synthesis parameters.
    #[must_use]
    pub const fn with_plenoptic_quilt(
        mut self,
        cols: u32,
        rows: u32,
        view_cone_rad: f32,
        slm_phase_mode: bool,
        slm_wavelength_um: f32,
    ) -> Self {
        self.mode_flags[0] = OutputAdaptationMode::Out03PlenopticQuilt as u32;
        self.mode_flags[1] = if slm_phase_mode { 1 } else { 0 };
        self.fisheye_quilt_params[2] = cols as f32;
        self.fisheye_quilt_params[3] = rows as f32;
        self.quilt_slm_fovea_params[0] = view_cone_rad;
        self.quilt_slm_fovea_params[1] = slm_wavelength_um;
        self
    }

    /// Configures `OUT-04` radial foveated XR gaze warp and chromatic dispersion pre-compensation.
    #[must_use]
    pub const fn with_foveated_xr(
        mut self,
        gaze_uv: [f32; 2],
        inner_radius: f32,
        periphery_compression: f32,
        chromatic_dispersion_r_b: f32,
        edge_falloff: f32,
    ) -> Self {
        self.mode_flags[0] = OutputAdaptationMode::Out04FoveatedXr as u32;
        self.mode_flags[1] = 0;
        self.quilt_slm_fovea_params[2] = gaze_uv[0];
        self.quilt_slm_fovea_params[3] = gaze_uv[1];
        self.fovea_chromatic_params = [
            inner_radius,
            periphery_compression,
            chromatic_dispersion_r_b,
            edge_falloff,
        ];
        self
    }

    /// Configures `OUT-05` temporal ITU-R BT.1702 Harding `< 3.0 Hz` regulator parameters.
    #[must_use]
    pub const fn with_harding_regulator(
        mut self,
        dt_sec: f32,
        max_flash_hz: f32,
        regulate_saturated_red: bool,
    ) -> Self {
        self.mode_flags[0] = OutputAdaptationMode::Out05HardingTemporal as u32;
        self.mode_flags[1] = if regulate_saturated_red { 0 } else { 1 };
        self.harding_and_atlas_params[0] = dt_sec;
        self.harding_and_atlas_params[1] = max_flash_hz;
        self
    }

    /// Configures `OUT-06` WebGL2 1-TU Morton 2x2 packed atlas parameters.
    #[must_use]
    pub const fn with_webgl2_atlas(
        mut self,
        tile_id: u32,
        tiles_per_side_log2: u32,
        diagnostic_preview: bool,
    ) -> Self {
        self.mode_flags[0] = OutputAdaptationMode::Out06WebGl2Atlas as u32;
        self.mode_flags[1] = if diagnostic_preview { 1 } else { 0 };
        self.harding_and_atlas_params[2] = tile_id as f32;
        self.harding_and_atlas_params[3] = tiles_per_side_log2 as f32;
        self
    }
}

/// Errors produced by [`validate_output_adaptation_shader_prism`].
#[derive(Error, Debug)]
pub enum OutputAdaptationValidationError {
    #[error("multi-backend WESL/Prism validation failed: {0}")]
    MultiBackend(#[from] etalon_wgsl_forge::WeslError),
    #[error("WebGL2 GLSL ES 3.00 sanitization failed for `{entry_point}`: {message}")]
    WebGl2Sanitize {
        entry_point: &'static str,
        message: String,
    },
    #[error("WGSL struct ABI layout mismatch: {0}")]
    StructLayout(#[from] etalon_wgsl_forge::LayoutMismatchError),
    #[error("direct Prism SPIR-V validation failed: {0}")]
    DirectSpirv(String),
    #[error("missing expected shader entry point or artifact: {0}")]
    MissingArtifact(&'static str),
}

/// Multi-backend Prism verification report for [`OUTPUT_ADAPTATION_WGSL`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OutputAdaptationPrismReport {
    pub entry_points: Vec<String>,
    pub spirv_word_count: usize,
    pub webgl2_vertex_glsl: String,
    pub webgl2_fragment_glsl: String,
    pub uniforms_struct_size: usize,
    pub uniforms_struct_align: usize,
    pub source_hash: String,
}

/// Validates [`OUTPUT_ADAPTATION_WGSL`] across Prism `wgsl-in`, IR validator, `spv-out`,
/// WebGL2 `glsl-out` ES 3.00 (`vs_output_adaptation` & `fs_output_adaptation`), and host POD layout.
pub fn validate_output_adaptation_shader_prism(
) -> Result<OutputAdaptationPrismReport, OutputAdaptationValidationError> {
    #[allow(unused_mut)]
    let mut multi_cfg = etalon_wgsl_forge::MultiBackendValidationConfig::default();
    #[cfg(target_arch = "wasm32")]
    {
        multi_cfg.validate_spirv = false;
    }
    let report =
        etalon_wgsl_forge::validate_linked_multi_backend(OUTPUT_ADAPTATION_WGSL, &multi_cfg)?;

    #[cfg(not(target_arch = "wasm32"))]
    let spirv_words: Vec<u32> = {
        let words = report
            .spirv_words
            .as_ref()
            .ok_or(OutputAdaptationValidationError::MissingArtifact(
                "spirv_words",
            ))?;
        if words.first().copied() != Some(0x0723_0203) {
            return Err(OutputAdaptationValidationError::DirectSpirv(
                "SPIR-V binary missing magic 0x07230203".to_string(),
            ));
        }

        // Verify direct WGSL -> Prism IR -> SPIR-V without override lowering dependencies.
        let parsed = prism::front::wgsl::parse_str(OUTPUT_ADAPTATION_WGSL).map_err(|e| {
            OutputAdaptationValidationError::DirectSpirv(e.emit_to_string(OUTPUT_ADAPTATION_WGSL))
        })?;
        let info = prism::valid::Validator::new(
            prism::valid::ValidationFlags::all(),
            prism::valid::Capabilities::all(),
        )
        .validate(&parsed)
        .map_err(|e| OutputAdaptationValidationError::DirectSpirv(format!("{e:?}")))?;
        let direct_spv = prism::back::spv::write_vec(
            &parsed,
            &info,
            &prism::back::spv::Options::default(),
            None,
        )
        .map_err(|e| OutputAdaptationValidationError::DirectSpirv(e.to_string()))?;
        if direct_spv.first().copied() != Some(0x0723_0203) {
            return Err(OutputAdaptationValidationError::DirectSpirv(
                "direct SPIR-V missing magic 0x07230203".to_string(),
            ));
        }
        words.clone()
    };
    #[cfg(target_arch = "wasm32")]
    let spirv_words: Vec<u32> = {
        let parsed = prism::front::wgsl::parse_str(OUTPUT_ADAPTATION_WGSL).map_err(|e| {
            OutputAdaptationValidationError::DirectSpirv(e.emit_to_string(OUTPUT_ADAPTATION_WGSL))
        })?;
        let _info = prism::valid::Validator::new(
            prism::valid::ValidationFlags::all(),
            prism::valid::Capabilities::all(),
        )
        .validate(&parsed)
        .map_err(|e| OutputAdaptationValidationError::DirectSpirv(format!("{e:?}")))?;
        Vec::new()
    };

    // Verify WebGL2 sanitizer + GLSL ES 3.00 emission for vertex & fragment stages.
    let webgl2_vs = crate::prism_webgl2::bridge::compile_wgsl_to_glsl_es300(
        OUTPUT_ADAPTATION_WGSL,
        "vs_output_adaptation",
        prism::ShaderStage::Vertex,
    )
    .map_err(|e| OutputAdaptationValidationError::WebGl2Sanitize {
        entry_point: "vs_output_adaptation",
        message: e.to_string(),
    })?;
    let webgl2_fs = crate::prism_webgl2::bridge::compile_wgsl_to_glsl_es300(
        OUTPUT_ADAPTATION_WGSL,
        "fs_output_adaptation",
        prism::ShaderStage::Fragment,
    )
    .map_err(|e| OutputAdaptationValidationError::WebGl2Sanitize {
        entry_point: "fs_output_adaptation",
        message: e.to_string(),
    })?;
    if !webgl2_vs.source.starts_with("#version 300 es")
        || !webgl2_fs.source.starts_with("#version 300 es")
        || !webgl2_fs.emulated_storage_bindings.is_empty()
    {
        return Err(OutputAdaptationValidationError::WebGl2Sanitize {
            entry_point: "fs_output_adaptation",
            message: "WebGL2 GLSL ES 3.00 emission header or binding check failed".to_string(),
        });
    }

    let layout = etalon_wgsl_forge::verify_wgsl_struct_layout(
        OUTPUT_ADAPTATION_WGSL,
        "OutputAdaptationUniforms",
        core::mem::size_of::<OutputAdaptationUniforms>(),
        core::mem::align_of::<OutputAdaptationUniforms>(),
        &[
            (
                "mode_flags",
                core::mem::offset_of!(OutputAdaptationUniforms, mode_flags),
            ),
            (
                "viewport_px_inv",
                core::mem::offset_of!(OutputAdaptationUniforms, viewport_px_inv),
            ),
            (
                "exposure_dither_nits_frame",
                core::mem::offset_of!(OutputAdaptationUniforms, exposure_dither_nits_frame),
            ),
            (
                "white_balance_and_peak",
                core::mem::offset_of!(OutputAdaptationUniforms, white_balance_and_peak),
            ),
            (
                "fisheye_quilt_params",
                core::mem::offset_of!(OutputAdaptationUniforms, fisheye_quilt_params),
            ),
            (
                "quilt_slm_fovea_params",
                core::mem::offset_of!(OutputAdaptationUniforms, quilt_slm_fovea_params),
            ),
            (
                "fovea_chromatic_params",
                core::mem::offset_of!(OutputAdaptationUniforms, fovea_chromatic_params),
            ),
            (
                "harding_and_atlas_params",
                core::mem::offset_of!(OutputAdaptationUniforms, harding_and_atlas_params),
            ),
        ],
    )?;

    Ok(OutputAdaptationPrismReport {
        entry_points: report.entry_points,
        spirv_word_count: spirv_words.len(),
        webgl2_vertex_glsl: webgl2_vs.source,
        webgl2_fragment_glsl: webgl2_fs.source,
        uniforms_struct_size: layout.size,
        uniforms_struct_align: layout.align,
        source_hash: report.source_hash,
    })
}

/// Software RGBA32F 2D texture for deterministic CPU reference evaluation of [`OUTPUT_ADAPTATION_WGSL`].
#[derive(Clone, Debug, PartialEq)]
pub struct CpuTexture2d {
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<[f32; 4]>,
}

impl CpuTexture2d {
    /// Creates a new `width x height` texture from row-major RGBA pixels.
    #[must_use]
    pub fn new(width: u32, height: u32, pixels: Vec<[f32; 4]>) -> Self {
        let w = width.max(1);
        let h = height.max(1);
        assert_eq!(
            pixels.len(),
            (w as usize) * (h as usize),
            "pixel buffer length must equal width * height"
        );
        Self {
            width: w,
            height: h,
            pixels,
        }
    }

    /// Creates a uniform solid-color `width x height` texture.
    #[must_use]
    pub fn filled(width: u32, height: u32, rgba: [f32; 4]) -> Self {
        let w = width.max(1);
        let h = height.max(1);
        Self {
            width: w,
            height: h,
            pixels: vec![rgba; (w as usize) * (h as usize)],
        }
    }

    /// Bilinearly samples `uv` in `[0, 1]^2` with clamp-to-edge texel-center coordinates.
    #[must_use]
    pub fn sample_bilinear_clamped(&self, uv: [f32; 2]) -> [f32; 4] {
        let w = self.width as f32;
        let h = self.height as f32;
        let u = uv[0].clamp(0.0, 1.0);
        let v = uv[1].clamp(0.0, 1.0);

        let fx = (u * w - 0.5).clamp(0.0, (w - 1.0).max(0.0));
        let fy = (v * h - 0.5).clamp(0.0, (h - 1.0).max(0.0));

        let x0 = fx.floor() as u32;
        let y0 = fy.floor() as u32;
        let x1 = (x0 + 1).min(self.width - 1);
        let y1 = (y0 + 1).min(self.height - 1);
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;

        let p00 = self.pixels[(y0 * self.width + x0) as usize];
        let p10 = self.pixels[(y0 * self.width + x1) as usize];
        let p01 = self.pixels[(y1 * self.width + x0) as usize];
        let p11 = self.pixels[(y1 * self.width + x1) as usize];

        let mut out = [0.0f32; 4];
        for c in 0..4 {
            let top = p00[c] + (p10[c] - p00[c]) * tx;
            let bot = p01[c] + (p11[c] - p01[c]) * tx;
            out[c] = top + (bot - top) * ty;
        }
        out
    }
}

#[inline]
fn fract_wgsl(x: f32) -> f32 {
    x - x.floor()
}

#[inline]
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn smoothstep_f32(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn safe_atan2(y: f32, x: f32) -> f32 {
    if x.abs() < 1.0e-7 && y.abs() < 1.0e-7 {
        0.0
    } else {
        y.atan2(x)
    }
}

#[inline]
fn safe_normalize3(v: [f32; 3], fallback: [f32; 3]) -> [f32; 3] {
    let m2 = dot3(v, v);
    if m2 > 1.0e-10 && m2 < 1.0e20 {
        let inv = 1.0 / m2.sqrt();
        [v[0] * inv, v[1] * inv, v[2] * inv]
    } else {
        fallback
    }
}

/// D65 linear sRGB (BT.709) -> CIE 1931 XYZ.
#[must_use]
pub fn linear_srgb_to_cie_xyz(rgb: [f32; 3]) -> [f32; 3] {
    let c = rgb.map(|x| x.max(0.0));
    [
        dot3(c, [0.412_456_4, 0.357_576_1, 0.180_437_5]),
        dot3(c, [0.212_672_9, 0.715_152_2, 0.072_175_0]),
        dot3(c, [0.019_333_9, 0.119_192_0, 0.950_304_1]),
    ]
}

/// CIE 1931 XYZ (D65) -> linear ITU-R BT.2020.
#[must_use]
pub fn cie_xyz_to_rec2020(xyz: [f32; 3]) -> [f32; 3] {
    let c = xyz.map(|x| x.max(0.0));
    [
        dot3(c, [1.716_651_2, -0.355_670_8, -0.253_366_3]).max(0.0),
        dot3(c, [-0.666_684_4, 1.616_481_2, 0.015_768_5]).max(0.0),
        dot3(c, [0.017_639_9, -0.042_770_6, 0.942_103_1]).max(0.0),
    ]
}

/// Linear ITU-R BT.2020 -> linear sRGB (BT.709).
#[must_use]
pub fn rec2020_to_linear_srgb(rec2020: [f32; 3]) -> [f32; 3] {
    let c = rec2020.map(|x| x.max(0.0));
    [
        dot3(c, [1.660_491_0, -0.587_641_1, -0.072_849_9]).max(0.0),
        dot3(c, [-0.124_550_5, 1.132_899_9, -0.008_349_4]).max(0.0),
        dot3(c, [-0.018_150_8, -0.100_578_9, 1.118_729_7]).max(0.0),
    ]
}

/// IEC 61966-2-1 sRGB EOTF (sRGB -> linear).
#[must_use]
pub fn srgb_to_linear(c_in: [f32; 3]) -> [f32; 3] {
    c_in.map(|v| {
        let c = v.clamp(0.0, 1.0);
        if c <= 0.04045 {
            c / 12.92
        } else {
            ((c + 0.055) / 1.055).powf(2.4)
        }
    })
}

/// IEC 61966-2-1 sRGB OETF (linear -> sRGB).
#[must_use]
pub fn linear_to_srgb(linear: [f32; 3]) -> [f32; 3] {
    linear.map(|v| {
        let c = v.max(0.0);
        if c <= 0.003_130_8 {
            (c * 12.92).clamp(0.0, 1.0)
        } else {
            (1.055 * c.powf(1.0 / 2.4) - 0.055).clamp(0.0, 1.0)
        }
    })
}

/// SMPTE ST-2084 (PQ) inverse EOTF / OETF (`L_norm in [0, 1]` corresponding to `0..10,000 nits`).
#[must_use]
pub fn linear_to_pq_st2084(l_norm_in: [f32; 3]) -> [f32; 3] {
    l_norm_in.map(|v| {
        let l_norm = v.clamp(0.0, 1.0);
        if l_norm <= 0.0 {
            return 0.0;
        }
        let ym1 = l_norm.powf(0.159_301_757_812_5);
        let num = 18.851_562_5 * ym1 + 0.835_937_5;
        let den = 18.687_5 * ym1 + 1.0;
        (num / den.max(1.0e-7)).powf(78.843_75).clamp(0.0, 1.0)
    })
}

/// SMPTE ST-2084 (PQ) EOTF (`N in [0, 1]` -> normalized linear `[0, 1]` corresponding to `0..10,000 nits`).
#[must_use]
pub fn pq_st2084_to_linear(pq_in: [f32; 3]) -> [f32; 3] {
    pq_in.map(|v| {
        let n = v.clamp(0.0, 1.0);
        if n <= 0.0 {
            return 0.0;
        }
        let p = n.powf(1.0 / 78.843_75);
        let num = (p - 0.835_937_5).max(0.0);
        if num <= 0.0 {
            return 0.0;
        }
        let den = (18.851_562_5 - 18.687_5 * p).max(1.0e-7);
        (num / den).powf(1.0 / 0.159_301_757_812_5).clamp(0.0, 1.0)
    })
}

/// ITU-R BT.2100 Hybrid Log-Gamma (HLG) OETF (`[0, 1]` -> `[0, 1]`).
#[must_use]
pub fn linear_to_hlg_bt2100(e_in: [f32; 3]) -> [f32; 3] {
    e_in.map(|v| {
        let e = v.clamp(0.0, 1.0);
        if e <= (1.0 / 12.0) {
            (3.0 * e).sqrt().clamp(0.0, 1.0)
        } else {
            (0.178_832_77 * (12.0 * e - 0.284_668_92).max(1.0e-6).ln() + 0.559_910_73)
                .clamp(0.0, 1.0)
        }
    })
}

/// ITU-R BT.2100 Hybrid Log-Gamma (HLG) inverse OETF (`[0, 1]` -> `[0, 1]`).
#[must_use]
pub fn hlg_bt2100_to_linear(ep_in: [f32; 3]) -> [f32; 3] {
    ep_in.map(|v| {
        let ep = v.clamp(0.0, 1.0);
        if ep <= 0.5 {
            ((ep * ep) / 3.0).clamp(0.0, 1.0)
        } else {
            (((ep - 0.559_910_73) / 0.178_832_77).exp() + 0.284_668_92) / 12.0
        }
        .clamp(0.0, 1.0)
    })
}

/// Khronos PBR-Neutral tone map matching `oa_tonemap_pbr_neutral`.
#[must_use]
pub fn tonemap_pbr_neutral(c_in: [f32; 3]) -> [f32; 3] {
    let c0 = c_in.map(|v| v.max(0.0));
    let min_ch = c0[0].min(c0[1]).min(c0[2]);
    let offset = if min_ch < 0.08 {
        min_ch - 6.25 * min_ch * min_ch
    } else {
        0.04
    };
    let color = c0.map(|v| (v - offset).max(0.0));
    let peak = color[0].max(color[1]).max(color[2]);
    let start_compression = 0.76;
    if peak < start_compression {
        return color;
    }
    let d = 1.0 - start_compression;
    let safe_peak = peak.max(start_compression + 1.0e-5);
    let new_peak = 1.0 - (d * d) / (safe_peak + d - start_compression);
    let scaled = color.map(|v| v * (new_peak / safe_peak));
    let gray_mix = 1.0 - 1.0 / (0.15 * (safe_peak - new_peak) + 1.0);
    scaled.map(|v| v + (new_peak - v) * gray_mix)
}

/// AgX tone map matching `oa_tonemap_agx`.
#[must_use]
pub fn tonemap_agx(c_in: [f32; 3]) -> [f32; 3] {
    let v = c_in.map(|x| x.max(1.0e-6));
    let agx_in = [
        dot3(v, [0.842_479_06, 0.078_433_60, 0.079_223_75]),
        dot3(v, [0.042_328_24, 0.878_468_64, 0.079_166_13]),
        dot3(v, [0.042_375_65, 0.078_433_60, 0.879_142_97]),
    ];
    let curved = agx_in.map(|c| {
        let ev = ((c.max(1.0e-6).log2() + 12.47393) / 16.5).clamp(0.0, 1.0);
        let x2 = ev * ev;
        let x4 = x2 * x2;
        (15.5 * (x4 * x2) - 40.14 * (x4 * ev) + 31.96 * x4 - 6.868 * (x2 * ev)
            + 0.4298 * x2
            + 0.1191 * ev
            - 0.00232)
            .clamp(0.0, 1.0)
    });
    let agx_out = [
        dot3(curved, [1.196_879_01, -0.098_020_88, -0.099_029_74]),
        dot3(curved, [-0.052_896_85, 1.151_903_13, -0.098_961_18]),
        dot3(curved, [-0.052_971_64, -0.098_043_45, 1.151_073_67]),
    ];
    srgb_to_linear(agx_out)
}

/// Stephen Hill ACES Filmic RRT+ODT fit matching `oa_tonemap_aces_filmic`.
#[must_use]
pub fn tonemap_aces_filmic(c_in: [f32; 3]) -> [f32; 3] {
    let v = c_in.map(|x| x.max(0.0));
    let aces_in = [
        dot3(v, [0.59719, 0.35458, 0.04823]),
        dot3(v, [0.07600, 0.90834, 0.01566]),
        dot3(v, [0.02840, 0.13383, 0.83777]),
    ];
    let rrt = aces_in.map(|c| {
        let a = c * (c + 0.024_578_6) - 0.000_090_537;
        let b = (c * (0.983_729 * c + 0.432_951_0) + 0.238_081).max(1.0e-6);
        a / b
    });
    [
        dot3(rrt, [1.60475, -0.53108, -0.07367]).clamp(0.0, 1.0),
        dot3(rrt, [-0.10208, 1.10813, -0.00605]).clamp(0.0, 1.0),
        dot3(rrt, [-0.00327, -0.07276, 1.07602]).clamp(0.0, 1.0),
    ]
}

fn ign_noise(pixel_xy: [f32; 2], phase_u: u32) -> f32 {
    let phase_f = (phase_u & 63) as f32;
    let shift = 5.588_238 * fract_wgsl(phase_f * 0.015625) * 64.0;
    let px = pixel_xy[0] + shift;
    let py = pixel_xy[1] + shift;
    fract_wgsl(52.982_918_9 * fract_wgsl(px * 0.067_110_56 + py * 0.005_837_15))
}

/// Zero-mean triangular-PDF Interleaved Gradient Noise (IGN) dither matching `oa_ign_triangular_dither`.
#[must_use]
pub fn ign_triangular_dither(pixel_xy: [f32; 2], frame_index: f32, strength: f32) -> [f32; 3] {
    let f_idx = frame_index.max(0.0).floor() as u32;
    let n0 = ign_noise(pixel_xy, f_idx);
    let n1 = ign_noise([pixel_xy[0] + 17.0, pixel_xy[1] + 31.0], f_idx + 17);
    let tri = (n0 + n1 - 1.0) * (strength.max(0.0) / 255.0);
    [tri, -tri * 0.85, tri * 0.92]
}

/// `OUT-02` fulldome equidistant / orthographic ray projection matching `oa_fulldome_sample_uv`.
#[must_use]
pub fn fulldome_fisheye_ray(
    ndc_xy: [f32; 2],
    fov_rad: f32,
    orthographic: bool,
    tilt_rad: f32,
) -> ([f32; 3], f32) {
    let r = (ndc_xy[0] * ndc_xy[0] + ndc_xy[1] * ndc_xy[1]).sqrt();
    let half_fov = 0.5 * fov_rad.clamp(0.01, OA_PI);
    let r_clamped = r.clamp(0.0, 1.0);
    let theta = if orthographic {
        (r_clamped * half_fov.sin()).clamp(0.0, 1.0).asin()
    } else {
        r_clamped * half_fov
    };
    let phi = safe_atan2(ndc_xy[1], ndc_xy[0]);
    let sin_t = theta.sin();
    let dir0 = safe_normalize3(
        [sin_t * phi.cos(), sin_t * phi.sin(), theta.cos()],
        [0.0, 0.0, 1.0],
    );
    let ct = tilt_rad.cos();
    let st = tilt_rad.sin();
    let dir = [
        dir0[0],
        ct * dir0[1] - st * dir0[2],
        st * dir0[1] + ct * dir0[2],
    ];
    let inside = if r <= 1.0 { 1.0 } else { 0.0 };
    (dir, inside)
}

/// `OUT-03` plenoptic quilt tile local UV, normalized view angle (`rad`), and view norm (`[-0.5, 0.5]`).
#[must_use]
pub fn plenoptic_quilt_tile_uv(
    uv: [f32; 2],
    cols: u32,
    rows: u32,
    view_cone_rad: f32,
) -> ([f32; 2], f32, f32) {
    let c = cols.max(1) as f32;
    let r = rows.max(1) as f32;
    let total_views = (c * r - 1.0).max(1.0);
    let u = uv[0].clamp(0.0, 0.999_999);
    let v = uv[1].clamp(0.0, 0.999_999);
    let sx = u * c;
    let sy = v * r;
    let tx = sx.floor().min(c - 1.0);
    let ty = sy.floor().min(r - 1.0);
    let local_uv = [fract_wgsl(sx), fract_wgsl(sy)];
    let view_idx = ty * c + tx;
    let view_norm = (view_idx / total_views).clamp(0.0, 1.0) - 0.5;
    let theta_view = view_norm * view_cone_rad.clamp(0.01, 2.2);
    (local_uv, theta_view, view_norm)
}

/// `OUT-04` radial foveated XR gaze-centered warp + lateral chromatic dispersion pre-compensated UVs.
#[must_use]
pub fn foveated_xr_chromatic_uvs(
    uv: [f32; 2],
    gaze_uv: [f32; 2],
    inner_radius: f32,
    periphery_compression: f32,
    chromatic_dispersion_r_b: f32,
) -> ([f32; 2], [f32; 2], [f32; 2]) {
    let gaze = [gaze_uv[0].clamp(0.0, 1.0), gaze_uv[1].clamp(0.0, 1.0)];
    let dx = uv[0] - gaze[0];
    let dy = uv[1] - gaze[1];
    let dist = (dx * dx + dy * dy).sqrt();
    let dir = if dist > 1.0e-6 {
        let inv = 1.0 / (dx * dx + dy * dy).max(1.0e-12).sqrt();
        [dx * inv, dy * inv]
    } else {
        [0.0, 0.0]
    };
    let inner_r = inner_radius.max(0.02);
    let comp = periphery_compression.clamp(0.0, 2.0);
    let excess = (dist - inner_r).max(0.0);
    let warped_r = dist + excess * excess * comp;
    let ca = chromatic_dispersion_r_b.clamp(-0.08, 0.08);
    let r2 = dist * dist;

    let uv_r = [
        (gaze[0] + dir[0] * (warped_r * (1.0 - ca * r2))).clamp(0.0, 1.0),
        (gaze[1] + dir[1] * (warped_r * (1.0 - ca * r2))).clamp(0.0, 1.0),
    ];
    let uv_g = [
        (gaze[0] + dir[0] * warped_r).clamp(0.0, 1.0),
        (gaze[1] + dir[1] * warped_r).clamp(0.0, 1.0),
    ];
    let uv_b = [
        (gaze[0] + dir[0] * (warped_r * (1.0 + ca * r2))).clamp(0.0, 1.0),
        (gaze[1] + dir[1] * (warped_r * (1.0 + ca * r2))).clamp(0.0, 1.0),
    ];
    (uv_r, uv_g, uv_b)
}

/// `OUT-05` temporal ITU-R BT.1702 Harding `< 3.0 Hz` luminance & saturated-red flash slew-rate regulator.
#[must_use]
pub fn harding_regulate_temporal_rec2020(
    curr_disp_2020: [f32; 3],
    prev_disp_2020: [f32; 3],
    dt_sec: f32,
    max_flash_hz: f32,
    regulate_saturated_red: bool,
) -> [f32; 3] {
    let w = [0.262_700_2, 0.677_998_1, 0.059_301_7];
    let y_lin_curr = dot3(curr_disp_2020, w).max(0.0);
    let y_lin_prev = dot3(prev_disp_2020, w).max(0.0);

    let y_rel_curr = if y_lin_curr > 0.0 {
        (y_lin_curr / (1.0 + y_lin_curr)).powf(1.0 / 2.2)
    } else {
        0.0
    };
    let y_rel_prev = if y_lin_prev > 0.0 {
        (y_lin_prev / (1.0 + y_lin_prev)).powf(1.0 / 2.2)
    } else {
        0.0
    };

    let safe_hz = max_flash_hz.clamp(0.5, 2.90);
    let safe_dt = dt_sec.max(1.0e-4);
    let max_step = (0.19 * safe_hz * safe_dt).clamp(0.008, 0.085);

    let y_rel_clamped = y_rel_curr.clamp(
        (y_rel_prev - max_step).max(0.0),
        (y_rel_prev + max_step).min(0.995),
    );
    let needs_rel_clamp = (y_rel_curr - y_rel_prev).abs() > max_step;

    let p = if y_rel_clamped > 0.0 {
        y_rel_clamped.powf(2.2)
    } else {
        0.0
    };
    let y_lin_from_rel = p / (1.0 - p).max(1.0e-4);
    let y_lin_target = if needs_rel_clamp {
        y_lin_from_rel
    } else {
        y_lin_curr
    };
    let y_lin_clamped = y_lin_target.clamp((y_lin_prev - max_step).max(0.0), y_lin_prev + max_step);

    let needs_luma_clamp = needs_rel_clamp || (y_lin_curr - y_lin_prev).abs() > max_step;
    let luma_regulated = if needs_luma_clamp {
        let scale = (y_lin_clamped / y_lin_curr.max(1.0e-5)).clamp(0.0, 32.0);
        curr_disp_2020.map(|c| c * scale)
    } else {
        curr_disp_2020
    };

    let sum_c = (luma_regulated[0] + luma_regulated[1] + luma_regulated[2]).max(1.0e-4);
    let sum_p = (prev_disp_2020[0] + prev_disp_2020[1] + prev_disp_2020[2]).max(1.0e-4);
    let is_sat_red = (luma_regulated[0] / sum_c) >= 0.80 || (prev_disp_2020[0] / sum_p) >= 0.80;
    let rg_curr = luma_regulated[0] - luma_regulated[1];
    let rg_prev = prev_disp_2020[0] - prev_disp_2020[1];
    let rg_diff = (rg_curr - rg_prev).abs();
    let max_red_step = (0.38 * safe_hz * safe_dt).clamp(0.015, 0.175);
    if regulate_saturated_red && is_sat_red && rg_diff > max_red_step {
        let t_red = (max_red_step / rg_diff.max(1.0e-5)).clamp(0.0, 1.0);
        [
            prev_disp_2020[0] + (luma_regulated[0] - prev_disp_2020[0]) * t_red,
            prev_disp_2020[1] + (luma_regulated[1] - prev_disp_2020[1]) * t_red,
            prev_disp_2020[2] + (luma_regulated[2] - prev_disp_2020[2]) * t_red,
        ]
    } else {
        luma_regulated
    }
}

/// Morton Z-order 2D encoder (`x, y` in `u16` -> interleaved Morton index).
#[must_use]
pub const fn morton_encode_2d(xy: [u32; 2]) -> u32 {
    let mut x = xy[0] & 0x0000_FFFF;
    let mut y = xy[1] & 0x0000_FFFF;
    x = (x | (x << 8)) & 0x00FF_00FF;
    x = (x | (x << 4)) & 0x0F0F_0F0F;
    x = (x | (x << 2)) & 0x3333_3333;
    x = (x | (x << 1)) & 0x5555_5555;
    y = (y | (y << 8)) & 0x00FF_00FF;
    y = (y | (y << 4)) & 0x0F0F_0F0F;
    y = (y | (y << 2)) & 0x3333_3333;
    y = (y | (y << 1)) & 0x5555_5555;
    x | (y << 1)
}

/// Morton Z-order 2D decoder matching `oa_morton_tile_origin_uv`.
#[must_use]
pub const fn morton_decode_2d(tile_id: u32) -> [u32; 2] {
    let mut x = tile_id & 0x5555_5555;
    let mut y = (tile_id >> 1) & 0x5555_5555;
    x = (x | (x >> 1)) & 0x3333_3333;
    x = (x | (x >> 2)) & 0x0F0F_0F0F;
    x = (x | (x >> 4)) & 0x00FF_00FF;
    x = (x | (x >> 8)) & 0x0000_FFFF;
    y = (y | (y >> 1)) & 0x3333_3333;
    y = (y | (y >> 2)) & 0x0F0F_0F0F;
    y = (y | (y >> 4)) & 0x00FF_00FF;
    y = (y | (y >> 8)) & 0x0000_FFFF;
    [x, y]
}

fn oct_encode_normal(n_in: [f32; 3]) -> [f32; 2] {
    let n = safe_normalize3(n_in, [0.0, 0.0, 1.0]);
    let inv_l1 = 1.0 / (n[0].abs() + n[1].abs() + n[2].abs()).max(1.0e-6);
    let p = [n[0] * inv_l1, n[1] * inv_l1];
    if n[2] >= 0.0 {
        p
    } else {
        [
            (1.0 - p[1].abs()) * if p[0] >= 0.0 { 1.0 } else { -1.0 },
            (1.0 - p[0].abs()) * if p[1] >= 0.0 { 1.0 } else { -1.0 },
        ]
    }
}

fn oct_decode_normal(e: [f32; 2]) -> [f32; 3] {
    let vz = 1.0 - e[0].abs() - e[1].abs();
    let t = (-vz).max(0.0);
    let vx = e[0] + if e[0] >= 0.0 { -t } else { t };
    let vy = e[1] + if e[1] >= 0.0 { -t } else { t };
    safe_normalize3([vx, vy, vz], [0.0, 0.0, 1.0])
}

/// Packs one tile's 2x2 sub-quadrants into an `OUT-06` Morton atlas texture matching `etalon::out::webgl2_single_tu_compat_atlas`.
#[allow(clippy::too_many_arguments)]
pub fn pack_webgl2_morton_tile(
    atlas: &mut CpuTexture2d,
    tile_id: u32,
    tiles_per_side_log2: u32,
    emf_basis_c012: [f32; 3],
    roughness: f32,
    normal: [f32; 3],
    nir_850: f32,
    swir_1610: f32,
    ior_a: f32,
    ior_b_um2: f32,
    lwir_emissivity: f32,
    schema134_mask: u32,
    ao: f32,
    sss_thickness: f32,
    stokes_dolp: f32,
    confidence: f32,
) {
    let side = 1u32 << tiles_per_side_log2.min(8);
    let [tx, ty] = morton_decode_2d(tile_id);
    if tx >= side || ty >= side {
        return;
    }
    let tile_w = (atlas.width / side).max(2);
    let tile_h = (atlas.height / side).max(2);
    let sub_w = (tile_w / 2).max(1);
    let sub_h = (tile_h / 2).max(1);

    let oct = oct_encode_normal(normal);
    let q0 = [
        ((emf_basis_c012[0] + 8.0) / 16.0).clamp(0.0, 1.0),
        ((emf_basis_c012[1] + 8.0) / 16.0).clamp(0.0, 1.0),
        ((emf_basis_c012[2] + 8.0) / 16.0).clamp(0.0, 1.0),
        roughness.clamp(0.04, 1.0),
    ];
    let q1 = [
        (oct[0] * 0.5 + 0.5).clamp(0.0, 1.0),
        (oct[1] * 0.5 + 0.5).clamp(0.0, 1.0),
        nir_850.clamp(0.0, 1.0),
        swir_1610.clamp(0.0, 1.0),
    ];
    let q2 = [
        ((ior_a - 1.0) / 1.6).clamp(0.0, 1.0),
        (ior_b_um2 / 0.05).clamp(0.0, 1.0),
        lwir_emissivity.clamp(0.0, 1.0),
        ((schema134_mask.min(127)) as f32 / 127.0).clamp(0.0, 1.0),
    ];
    let q3 = [
        ao.clamp(0.0, 1.0),
        sss_thickness.clamp(0.0, 1.0),
        stokes_dolp.clamp(0.0, 1.0),
        confidence.clamp(0.0, 1.0),
    ];

    let x_base = tx * tile_w;
    let y_base = ty * tile_h;
    let quads = [
        (0, 0, q0),
        (sub_w, 0, q1),
        (0, sub_h, q2),
        (sub_w, sub_h, q3),
    ];
    for (ox, oy, val) in quads {
        for py in 0..sub_h {
            let gy = (y_base + oy + py).min(atlas.height - 1);
            for px in 0..sub_w {
                let gx = (x_base + ox + px).min(atlas.width - 1);
                atlas.pixels[(gy * atlas.width + gx) as usize] = val;
            }
        }
    }
}

fn input_to_rec2020(raw_rgb: [f32; 3], flags: u32) -> [f32; 3] {
    if (flags & OUTPUT_FLAG_INPUT_IS_CIE_XYZ) != 0 {
        cie_xyz_to_rec2020(raw_rgb)
    } else if (flags & OUTPUT_FLAG_INPUT_IS_REC2020) != 0 {
        raw_rgb.map(|c| c.max(0.0))
    } else {
        cie_xyz_to_rec2020(linear_srgb_to_cie_xyz(raw_rgb))
    }
}

fn grade_and_tonemap_rec2020(
    rec2020_in: [f32; 3],
    exposure_scale: f32,
    wb_gains: [f32; 3],
    curve_id: u32,
) -> [f32; 3] {
    let e = exposure_scale.max(0.0);
    let bal = [
        (rec2020_in[0] * e * wb_gains[0].max(0.0)).max(0.0),
        (rec2020_in[1] * e * wb_gains[1].max(0.0)).max(0.0),
        (rec2020_in[2] * e * wb_gains[2].max(0.0)).max(0.0),
    ];
    match curve_id {
        0 => tonemap_agx(bal),
        1 => tonemap_aces_filmic(bal),
        2 => tonemap_pbr_neutral(bal),
        _ => bal,
    }
}

fn encode_display(
    graded_2020: [f32; 3],
    flags: u32,
    transfer_mode: u32,
    ref_white_nits: f32,
    peak_nits: f32,
    dither_strength: f32,
    frame_index: f32,
    pixel_xy: [f32; 2],
) -> [f32; 3] {
    let safe_ref = ref_white_nits.max(1.0);
    let safe_peak = peak_nits.max(100.0);
    let encoded = match transfer_mode {
        1 => linear_to_pq_st2084(graded_2020.map(|c| c * (safe_ref / 10000.0))),
        2 => linear_to_hlg_bt2100(graded_2020.map(|c| c * (safe_ref / safe_peak))),
        _ => {
            let sdr_lin = rec2020_to_linear_srgb(graded_2020);
            if (flags & OUTPUT_FLAG_SURFACE_IS_SRGB_HW) != 0 {
                sdr_lin.map(|c| c.clamp(0.0, 1.0))
            } else {
                linear_to_srgb(sdr_lin)
            }
        }
    };
    if (flags & OUTPUT_FLAG_ENABLE_DITHER) != 0 {
        let d = ign_triangular_dither(pixel_xy, frame_index, dither_strength);
        [
            (encoded[0] + d[0]).clamp(0.0, 1.0),
            (encoded[1] + d[1]).clamp(0.0, 1.0),
            (encoded[2] + d[2]).clamp(0.0, 1.0),
        ]
    } else {
        encoded
    }
}

fn decode_prev_to_rec2020(
    prev_raw: [f32; 3],
    flags: u32,
    transfer_mode: u32,
    ref_white_nits: f32,
    peak_nits: f32,
) -> [f32; 3] {
    let safe_ref = ref_white_nits.max(1.0);
    let safe_peak = peak_nits.max(100.0);
    match transfer_mode {
        1 => pq_st2084_to_linear(prev_raw).map(|c| c * (10000.0 / safe_ref)),
        2 => hlg_bt2100_to_linear(prev_raw).map(|c| c * (safe_peak / safe_ref)),
        _ => {
            let srgb_lin = if (flags & OUTPUT_FLAG_SURFACE_IS_SRGB_HW) != 0 {
                prev_raw.map(|c| c.max(0.0))
            } else {
                srgb_to_linear(prev_raw)
            };
            cie_xyz_to_rec2020(linear_srgb_to_cie_xyz(srgb_lin))
        }
    }
}

/// CPU reference evaluator mirroring [`OUTPUT_ADAPTATION_WGSL`] `evaluate_output_adaptation` per pixel.
#[must_use]
pub fn evaluate_output_adaptation_pixel(
    current: &CpuTexture2d,
    prev: &CpuTexture2d,
    uniforms: &OutputAdaptationUniforms,
    uv_in: [f32; 2],
    pixel_xy: [f32; 2],
    aa_uv_fw: f32,
) -> [f32; 4] {
    let uv = [uv_in[0].clamp(0.0, 1.0), uv_in[1].clamp(0.0, 1.0)];
    let mode_id = uniforms.mode_flags[0];
    let submode_id = uniforms.mode_flags[1];
    let tonemap_id = uniforms.mode_flags[2];
    let flags = uniforms.mode_flags[3];
    let hw_profile = uniforms.anvil_hw_profile();

    let flag_xfer = ((flags >> OUTPUT_TRANSFER_SHIFT) & 3).min(2);
    let transfer_mode = if mode_id == 0 {
        submode_id.min(2).max(flag_xfer)
    } else {
        flag_xfer
    };

    let exposure_scale = uniforms.exposure_dither_nits_frame[0];
    let dither_strength = uniforms.exposure_dither_nits_frame[1];
    let ref_white_nits = uniforms.exposure_dither_nits_frame[2];
    let frame_index = uniforms.exposure_dither_nits_frame[3];
    let wb_gains = [
        uniforms.white_balance_and_peak[0],
        uniforms.white_balance_and_peak[1],
        uniforms.white_balance_and_peak[2],
    ];
    let peak_nits = uniforms.white_balance_and_peak[3];

    let mut graded_2020 = [0.0f32; 3];
    let mut out_alpha = 1.0f32;

    match mode_id {
        0 | 6 => {
            let src = current.sample_bilinear_clamped(uv);
            let r2020 = input_to_rec2020([src[0], src[1], src[2]], flags);
            graded_2020 = grade_and_tonemap_rec2020(r2020, exposure_scale, wb_gains, tonemap_id);
            out_alpha = src[3];
        }
        1 => {
            let w = uniforms.viewport_px_inv[0].max(1.0);
            let h = uniforms.viewport_px_inv[1].max(1.0);
            let min_dim = w.min(h).max(1.0);
            let aspect_x = w / min_dim;
            let aspect_y = h / min_dim;
            let ndc_xy = [
                (uv[0] * 2.0 - 1.0) * aspect_x,
                (uv[1] * 2.0 - 1.0) * aspect_y,
            ];
            let r = (ndc_xy[0] * ndc_xy[0] + ndc_xy[1] * ndc_xy[1]).sqrt();
            let edge_aa = (aa_uv_fw * aspect_x.max(aspect_y) * 2.0).max(1.0e-4);
            let inside_dome = 1.0 - smoothstep_f32(1.0 - edge_aa, 1.0 + edge_aa, r);

            let (dir, _) = fulldome_fisheye_ray(
                ndc_xy,
                uniforms.fisheye_quilt_params[0],
                submode_id == 1,
                uniforms.fisheye_quilt_params[1],
            );
            let lon = safe_atan2(dir[0], dir[2]);
            let lat = dir[1].clamp(-1.0, 1.0).asin();
            let s_uv = [
                fract_wgsl(0.5 + lon / OA_TAU),
                (0.5 - lat * OA_INV_PI).clamp(0.0, 1.0),
            ];
            let raw_dome = if hw_profile >= 4 {
                let eps = (aa_uv_fw * 0.35).max(1.0e-4);
                let offsets = [
                    [eps, 0.25 * eps],
                    [-eps, -0.25 * eps],
                    [-0.25 * eps, eps],
                    [0.25 * eps, -eps],
                ];
                let mut acc = [0.0f32; 3];
                for o in offsets {
                    let p = current.sample_bilinear_clamped([
                        (s_uv[0] + o[0]).clamp(0.0, 1.0),
                        (s_uv[1] + o[1]).clamp(0.0, 1.0),
                    ]);
                    acc[0] += p[0] * 0.25;
                    acc[1] += p[1] * 0.25;
                    acc[2] += p[2] * 0.25;
                }
                acc
            } else {
                let p = current.sample_bilinear_clamped(s_uv);
                [p[0], p[1], p[2]]
            };
            let r2020 = input_to_rec2020(raw_dome, flags).map(|c| c * inside_dome);
            graded_2020 = grade_and_tonemap_rec2020(r2020, exposure_scale, wb_gains, tonemap_id)
                .map(|c| c * inside_dome);
            out_alpha = inside_dome;
        }
        2 => {
            let cols = uniforms.fisheye_quilt_params[2].max(1.0).floor().max(1.0) as u32;
            let rows = uniforms.fisheye_quilt_params[3].max(1.0).floor().max(1.0) as u32;
            let (local_uv, theta_view, view_norm) =
                plenoptic_quilt_tile_uv(uv, cols, rows, uniforms.quilt_slm_fovea_params[0]);
            let depth_hint = prev.sample_bilinear_clamped(local_uv)[0].clamp(0.0, 1.0);
            let parallax_dx = theta_view.sin() * (0.045 * (depth_hint - 0.5) - 0.025);
            let sample_uv = [
                (local_uv[0] + parallax_dx).clamp(0.0, 1.0),
                local_uv[1].clamp(0.0, 1.0),
            ];
            let p = current.sample_bilinear_clamped(sample_uv);
            let mut view_rgb = [p[0], p[1], p[2]];
            if submode_id == 1 {
                let wl_um = uniforms.quilt_slm_fovea_params[1].max(0.25);
                let fx = (local_uv[0] - 0.5) * (0.90 / wl_um);
                let fy = (local_uv[1] - 0.5) * (0.90 / wl_um);
                let u_f = fx * wl_um;
                let v_f = fy * wl_um;
                let rad2 = (1.0 - (u_f * u_f + v_f * v_f)).max(0.0);
                let kz = (rad2.sqrt() / wl_um) * 1000.0;
                let z_mm = 1.0 + view_norm * 4.0;
                let phase = fract_wgsl(kz * z_mm) * OA_TAU;
                let carrier = 0.5 + 0.5 * phase.cos();
                view_rgb = view_rgb.map(|c| c * carrier);
            }
            let r2020 = input_to_rec2020(view_rgb, flags);
            graded_2020 = grade_and_tonemap_rec2020(r2020, exposure_scale, wb_gains, tonemap_id);
        }
        3 => {
            let gaze = [
                uniforms.quilt_slm_fovea_params[2].clamp(0.0, 1.0),
                uniforms.quilt_slm_fovea_params[3].clamp(0.0, 1.0),
            ];
            let ca = if submode_id == 1 || hw_profile == 0 {
                0.0
            } else {
                uniforms.fovea_chromatic_params[2]
            };
            let (uv_r, uv_g, uv_b) = foveated_xr_chromatic_uvs(
                uv,
                gaze,
                uniforms.fovea_chromatic_params[0],
                uniforms.fovea_chromatic_params[1],
                ca,
            );
            let sr = current.sample_bilinear_clamped(uv_r);
            let sg = current.sample_bilinear_clamped(uv_g);
            let sb = current.sample_bilinear_clamped(uv_b);
            let r2020_r = input_to_rec2020([sr[0], sr[1], sr[2]], flags)[0];
            let r2020_g = input_to_rec2020([sg[0], sg[1], sg[2]], flags)[1];
            let r2020_b = input_to_rec2020([sb[0], sb[1], sb[2]], flags)[2];

            let dx = uv[0] - gaze[0];
            let dy = uv[1] - gaze[1];
            let dist = (dx * dx + dy * dy).sqrt();
            let falloff = uniforms.fovea_chromatic_params[3].clamp(0.0, 1.0);
            let vignette = 1.0 - smoothstep_f32(0.85, 1.15, dist) * falloff;
            let fovea_2020 = [
                r2020_r.max(0.0) * vignette,
                r2020_g.max(0.0) * vignette,
                r2020_b.max(0.0) * vignette,
            ];
            graded_2020 =
                grade_and_tonemap_rec2020(fovea_2020, exposure_scale, wb_gains, tonemap_id);
        }
        4 => {
            let c_raw = current.sample_bilinear_clamped(uv);
            let p_raw = prev.sample_bilinear_clamped(uv);
            let curr_2020 = input_to_rec2020([c_raw[0], c_raw[1], c_raw[2]], flags);
            let curr_disp_2020 =
                grade_and_tonemap_rec2020(curr_2020, exposure_scale, wb_gains, tonemap_id);
            let prev_disp_2020 = decode_prev_to_rec2020(
                [p_raw[0], p_raw[1], p_raw[2]],
                flags,
                transfer_mode,
                ref_white_nits,
                peak_nits,
            );
            graded_2020 = harding_regulate_temporal_rec2020(
                curr_disp_2020,
                prev_disp_2020,
                uniforms.harding_and_atlas_params[0],
                uniforms.harding_and_atlas_params[1],
                submode_id == 0,
            );
        }
        _ => {
            let tile_id = uniforms.harding_and_atlas_params[2].round().max(0.0) as u32;
            let side_log2 = (uniforms.harding_and_atlas_params[3].round().max(0.0) as u32).min(8);
            let side = (1u32 << side_log2) as f32;
            let tile_span = 1.0 / side.max(1.0);
            let sub_span = tile_span * 0.5;
            let [tx, ty] = morton_decode_2d(tile_id);
            let base_uv = [tx as f32 / side.max(1.0), ty as f32 / side.max(1.0)];
            let atlas_w = (current.width.max(2)) as f32;
            let atlas_h = (current.height.max(2)) as f32;
            let gutter_u = 0.5 / (atlas_w * sub_span).max(2.0);
            let gutter_v = 0.5 / (atlas_h * sub_span).max(2.0);
            let uv_clamped = [
                fract_wgsl(uv[0]).clamp(gutter_u, 1.0 - gutter_u) * sub_span,
                fract_wgsl(uv[1]).clamp(gutter_v, 1.0 - gutter_v) * sub_span,
            ];

            let q0 = current
                .sample_bilinear_clamped([base_uv[0] + uv_clamped[0], base_uv[1] + uv_clamped[1]]);
            let q1 = current.sample_bilinear_clamped([
                base_uv[0] + sub_span + uv_clamped[0],
                base_uv[1] + uv_clamped[1],
            ]);
            let q2 = current.sample_bilinear_clamped([
                base_uv[0] + uv_clamped[0],
                base_uv[1] + sub_span + uv_clamped[1],
            ]);
            let q3 = current.sample_bilinear_clamped([
                base_uv[0] + sub_span + uv_clamped[0],
                base_uv[1] + sub_span + uv_clamped[1],
            ]);

            let c012 = [q0[0] * 16.0 - 8.0, q0[1] * 16.0 - 8.0, q0[2] * 16.0 - 8.0];
            let roughness = q0[3].clamp(0.04, 1.0);
            let normal = oct_decode_normal([q1[0] * 2.0 - 1.0, q1[1] * 2.0 - 1.0]);
            let ao = q3[0].clamp(0.0, 1.0);
            let dolp = q3[2].clamp(0.0, 1.0);
            let conf = q3[3].clamp(0.0, 1.0);
            let nir_850 = q1[2].clamp(0.0, 1.0);
            let lwir_emis = q2[2].clamp(0.0, 1.0);

            let wl = [650.0f32, 555.0, 485.0, 425.0];
            let mut refl4 = [0.0f32; 4];
            let mut wx = [0.0f32; 4];
            let mut wy = [0.0f32; 4];
            let mut wz = [0.0f32; 4];
            for i in 0..4 {
                let u = ((wl[i] - 380.0) * 0.0025).clamp(0.0, 1.0);
                let f = u * (c012[0] * u + c012[1]) + c012[2];
                refl4[i] = (f / (f * f + 1.0).sqrt()) * 0.5 + 0.5;
                let dx1 = (wl[i] - 599.8) / 43.2;
                let dx2 = (wl[i] - 442.0) / 32.0;
                let dx3 = (wl[i] - 501.1) / 20.4;
                wx[i] = (1.056 * (-0.5 * dx1 * dx1).exp() + 0.362 * (-0.5 * dx2 * dx2).exp()
                    - 0.065 * (-0.5 * dx3 * dx3).exp())
                .max(0.0);
                let dy1 = (wl[i] - 568.8) / 46.9;
                let dy2 = (wl[i] - 530.9) / 16.3;
                wy[i] =
                    (0.821 * (-0.5 * dy1 * dy1).exp() + 0.286 * (-0.5 * dy2 * dy2).exp()).max(0.0);
                let dz1 = (wl[i] - 437.0) / 11.8;
                let dz2 = (wl[i] - 459.0) / 26.0;
                wz[i] =
                    (1.217 * (-0.5 * dz1 * dz1).exp() + 0.681 * (-0.5 * dz2 * dz2).exp()).max(0.0);
            }
            let light_dir = safe_normalize3([0.4, 0.8, 0.3], [0.0, 1.0, 0.0]);
            let ndotl = dot3(normal, light_dir).max(0.08);
            let scale = ndotl * ao * (1.0 + 0.12 * dolp);
            let norm_x = wx.iter().sum::<f32>().max(1.0e-4);
            let norm_y = wy.iter().sum::<f32>().max(1.0e-4);
            let norm_z = wz.iter().sum::<f32>().max(1.0e-4);
            let mut xyz = [0.0f32; 3];
            for i in 0..4 {
                let rad = (refl4[i] * scale).max(0.0);
                xyz[0] += rad * wx[i];
                xyz[1] += rad * wy[i];
                xyz[2] += rad * wz[i];
            }
            xyz[0] *= 0.95047 / norm_x;
            xyz[1] *= 1.00000 / norm_y;
            xyz[2] *= 1.08883 / norm_z;

            let conf_gain = 0.35 + (1.0 - 0.35) * conf;
            let shaded_2020 = cie_xyz_to_rec2020(xyz).map(|c| c * conf_gain);
            let atlas_2020 = if submode_id == 1 {
                let mix_r = roughness + (0.5 * (nir_850 + lwir_emis) - roughness) * 0.35;
                let diag_rgb = [
                    (normal[0] * 0.5 + 0.5) * ao,
                    (normal[1] * 0.5 + 0.5) * ao,
                    mix_r * ao,
                ];
                cie_xyz_to_rec2020(linear_srgb_to_cie_xyz(diag_rgb))
            } else {
                shaded_2020
            };
            graded_2020 =
                grade_and_tonemap_rec2020(atlas_2020, exposure_scale, wb_gains, tonemap_id);
        }
    }

    let final_rgb = encode_display(
        graded_2020,
        flags,
        transfer_mode,
        ref_white_nits,
        peak_nits,
        dither_strength,
        frame_index,
        pixel_xy,
    );
    [final_rgb[0], final_rgb[1], final_rgb[2], out_alpha]
}

/// Evaluates the full viewport specified by `uniforms.viewport_px_inv` mirroring `cs_output_adaptation_pass`.
#[must_use]
pub fn evaluate_output_adaptation_image(
    current: &CpuTexture2d,
    prev: &CpuTexture2d,
    uniforms: &OutputAdaptationUniforms,
) -> CpuTexture2d {
    let width = uniforms.viewport_px_inv[0].round().max(1.0) as u32;
    let height = uniforms.viewport_px_inv[1].round().max(1.0) as u32;
    let inv_w = 1.0 / width as f32;
    let inv_h = 1.0 / height as f32;
    let aa_uv_fw = inv_w.max(inv_h).max(1.0e-5);
    let mut out = Vec::with_capacity((width as usize) * (height as usize));
    for y in 0..height {
        for x in 0..width {
            let px = [x as f32 + 0.5, y as f32 + 0.5];
            let uv = [px[0] * inv_w, px[1] * inv_h];
            out.push(evaluate_output_adaptation_pixel(
                current, prev, uniforms, uv, px, aa_uv_fw,
            ));
        }
    }
    CpuTexture2d::new(width, height, out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::studio_story::gate_story_v3::evaluate_harding_itur_bt1702_sequence;

    #[test]
    fn prism_multi_backend_and_webgl2_validation_passes() {
        let report = validate_output_adaptation_shader_prism().expect(
            "OUTPUT_ADAPTATION_WGSL must pass WGSL, SPIR-V, WebGL2 ES 3.00, and ABI checks",
        );
        assert_eq!(
            report.entry_points,
            vec![
                "cs_output_adaptation_pass",
                "fs_output_adaptation",
                "vs_output_adaptation",
            ]
        );
        assert!(report.spirv_word_count > 100);
        assert!(report.webgl2_vertex_glsl.starts_with("#version 300 es"));
        assert!(report.webgl2_fragment_glsl.starts_with("#version 300 es"));
        assert!(report
            .webgl2_fragment_glsl
            .contains("precision highp float;"));
        assert_eq!(report.uniforms_struct_size, 128);
        assert_eq!(report.uniforms_struct_align, 16);
    }

    #[test]
    fn out01_pq_eotf_round_trip_and_rec2020_hdr_accuracy() {
        // 1. Verify SMPTE ST-2084 PQ OETF -> EOTF round-trip accuracy < 1e-4 across full nit range.
        for step in 0..=100 {
            let l_norm = (step as f32) / 100.0;
            let pq = linear_to_pq_st2084([l_norm, l_norm * 0.5, (l_norm * 0.25).min(1.0)]);
            let decoded = pq_st2084_to_linear(pq);
            let expected = [l_norm, l_norm * 0.5, (l_norm * 0.25).min(1.0)];
            for c in 0..3 {
                let err = (decoded[c] - expected[c]).abs();
                assert!(
                    err < 1.0e-4,
                    "ST-2084 PQ round-trip error {err} exceeded 1e-4 at L={l_norm} ch={c}"
                );
            }
        }

        // 2. Verify ITU-R BT.2100 HLG OETF -> inverse EOTF round-trip accuracy < 1e-4.
        for step in 0..=64 {
            let e = (step as f32) / 64.0;
            let hlg = linear_to_hlg_bt2100([e, e * 0.3, e * 0.1]);
            let decoded = hlg_bt2100_to_linear(hlg);
            let expected = [e, e * 0.3, e * 0.1];
            for c in 0..3 {
                assert!((decoded[c] - expected[c]).abs() < 1.0e-4);
            }
        }

        // 3. Verify OUT-01 CIE XYZ -> Rec.2020 -> PQ / AgX / ACES / PBR-Neutral + IGN dithering.
        let rec2020_red_xyz = [0.6370, 0.2627, 0.0000];
        let tex_xyz = CpuTexture2d::filled(
            4,
            4,
            [
                rec2020_red_xyz[0],
                rec2020_red_xyz[1],
                rec2020_red_xyz[2],
                1.0,
            ],
        );
        let dummy_prev = CpuTexture2d::filled(4, 4, [0.0; 4]);

        let pq_uniforms =
            OutputAdaptationUniforms::from_viewport(OutputAdaptationMode::Out01Rec2020Hdr, 4, 4)
                .with_color_flags(OUTPUT_FLAG_INPUT_IS_CIE_XYZ)
                .with_tonemap(OutputTonemapCurve::Bypass)
                .with_transfer(OutputTransferCurve::St2084Pq)
                .with_hdr_and_dither(1.0, 0.0, 100.0, 10000.0, 0);
        let pq_out = evaluate_output_adaptation_image(&tex_xyz, &dummy_prev, &pq_uniforms);
        let px_pq = pq_out.pixels[0];
        let recovered_nits_norm = pq_st2084_to_linear([px_pq[0], px_pq[1], px_pq[2]]);
        assert!(
            (recovered_nits_norm[0] - 0.01).abs() < 1.0e-4 && recovered_nits_norm[1] < 1.0e-3,
            "OUT-01 CIE XYZ pure Rec.2020 red must map cleanly through PQ EOTF: {recovered_nits_norm:?}"
        );

        for curve in [
            OutputTonemapCurve::Agx,
            OutputTonemapCurve::AcesFilmic,
            OutputTonemapCurve::PbrNeutral,
        ] {
            let sdr_u = OutputAdaptationUniforms::from_viewport(
                OutputAdaptationMode::Out01Rec2020Hdr,
                4,
                4,
            )
            .with_color_flags(OUTPUT_FLAG_INPUT_IS_CIE_XYZ | OUTPUT_FLAG_ENABLE_DITHER)
            .with_tonemap(curve)
            .with_transfer(OutputTransferCurve::Sdr)
            .with_hdr_and_dither(1.5, 1.0, 100.0, 1000.0, 3);
            let out_img = evaluate_output_adaptation_image(&tex_xyz, &dummy_prev, &sdr_u);
            assert!(out_img.pixels.iter().all(|p| p[0] > p[1] && p[0] > p[2]));
        }
    }

    #[test]
    fn out02_fulldome_equidistant_and_orthographic_fisheye_remap() {
        let mut equirect = vec![[0.0f32; 4]; 32 * 16];
        for y in 0..16 {
            for x in 0..32 {
                let u = (x as f32 + 0.5) / 32.0;
                let v = (y as f32 + 0.5) / 16.0;
                equirect[y * 32 + x] = [u, v, 0.25, 1.0];
            }
        }
        let tex = CpuTexture2d::new(32, 16, equirect);
        let dummy = CpuTexture2d::filled(4, 4, [0.0; 4]);

        let (dir_center, inside_c) = fulldome_fisheye_ray([0.0, 0.0], OA_PI, false, 0.0);
        assert!((dir_center[2] - 1.0).abs() < 1.0e-6 && inside_c == 1.0);
        let (dir_eq_mid, _) = fulldome_fisheye_ray([0.5, 0.0], OA_PI, false, 0.0);
        let (dir_orth_mid, _) = fulldome_fisheye_ray([0.5, 0.0], OA_PI, true, 0.0);
        assert!(
            dir_eq_mid[0] > dir_orth_mid[0],
            "at r=0.5 with 180 deg FOV, equidistant sin(45) must exceed orthographic sin(30)"
        );
        let (_, outside) = fulldome_fisheye_ray([1.15, 0.0], OA_PI, false, 0.0);
        assert_eq!(outside, 0.0);

        let u_dome = OutputAdaptationUniforms::from_viewport(
            OutputAdaptationMode::Out02FulldomeFisheye,
            16,
            16,
        )
        .with_color_flags(OUTPUT_FLAG_INPUT_IS_REC2020 | OUTPUT_FLAG_SURFACE_IS_SRGB_HW)
        .with_tonemap(OutputTonemapCurve::Bypass)
        .with_fisheye(OA_PI, 0.0, false);
        let out_dome = evaluate_output_adaptation_image(&tex, &dummy, &u_dome);
        // Corner pixel at (0.5, 0.5) -> r ~ sqrt(2) > 1.0 must be masked outside dome.
        assert_eq!(out_dome.pixels[0][3], 0.0);
        assert_eq!(out_dome.pixels[0][0], 0.0);
        // Center pixel near (8, 8) must be inside dome with alpha ~ 1.0.
        let center_px = out_dome.pixels[8 * 16 + 8];
        assert!(center_px[3] > 0.99 && center_px[0] > 0.35);
    }

    #[test]
    fn out03_plenoptic_quilt_synthesizes_parallax_and_slm_phase() {
        let mut scene_px = vec![[0.0f32; 4]; 32 * 32];
        for y in 0..32 {
            for x in 0..32 {
                let u = (x as f32 + 0.5) / 32.0;
                scene_px[y * 32 + x] = [u, 0.4, 0.2, 1.0];
            }
        }
        let tex = CpuTexture2d::new(32, 32, scene_px);
        let depth = CpuTexture2d::filled(32, 32, [0.9, 0.0, 0.0, 1.0]);

        let quilt_u = OutputAdaptationUniforms::from_viewport(
            OutputAdaptationMode::Out03PlenopticQuilt,
            64,
            48,
        )
        .with_color_flags(OUTPUT_FLAG_INPUT_IS_REC2020 | OUTPUT_FLAG_SURFACE_IS_SRGB_HW)
        .with_tonemap(OutputTonemapCurve::Bypass)
        .with_plenoptic_quilt(4, 3, 0.785_398_2, false, 0.532);

        // Compare same local UV `(0.5, 0.5)` inside leftmost view (tile 0) vs rightmost view (tile 11).
        let left_px = evaluate_output_adaptation_pixel(
            &tex,
            &depth,
            &quilt_u,
            [0.5 / 4.0, 0.5 / 3.0],
            [8.0, 8.0],
            0.02,
        );
        let right_px = evaluate_output_adaptation_pixel(
            &tex,
            &depth,
            &quilt_u,
            [3.5 / 4.0, 2.5 / 3.0],
            [56.0, 40.0],
            0.02,
        );
        assert!(
            (left_px[0] - right_px[0]).abs() > 0.005,
            "leftmost and rightmost quilt views must exhibit distinct parallax shift: left={left_px:?}, right={right_px:?}"
        );

        let slm_u = quilt_u.with_plenoptic_quilt(4, 3, 0.785_398_2, true, 0.532);
        let slm_px = evaluate_output_adaptation_pixel(
            &tex,
            &depth,
            &slm_u,
            [0.5 / 4.0, 0.5 / 3.0],
            [8.0, 8.0],
            0.02,
        );
        assert!(slm_px[0] >= 0.0 && slm_px[0] <= 1.0);
    }

    #[test]
    fn out04_foveated_xr_preserves_fovea_and_applies_chromatic_dispersion_precomp() {
        let mut stripe = vec![[0.0f32; 4]; 64 * 64];
        for y in 0..64 {
            for x in 0..64 {
                let u = (x as f32 + 0.5) / 64.0;
                stripe[y * 64 + x] = [u, u * 0.8, 1.0 - u, 1.0];
            }
        }
        let tex = CpuTexture2d::new(64, 64, stripe);
        let dummy = CpuTexture2d::filled(4, 4, [0.0; 4]);

        let gaze = [0.5, 0.5];
        let (r_c, g_c, b_c) = foveated_xr_chromatic_uvs(gaze, gaze, 0.18, 0.65, 0.03);
        assert!(
            (r_c[0] - 0.5).abs() < 1e-6
                && (g_c[0] - 0.5).abs() < 1e-6
                && (b_c[0] - 0.5).abs() < 1e-6
        );

        let periph = [0.85, 0.5];
        let (r_p, g_p, b_p) = foveated_xr_chromatic_uvs(periph, gaze, 0.18, 0.65, 0.03);
        assert!(
            r_p[0] < g_p[0] && g_p[0] < b_p[0],
            "positive lateral CA pre-comp must separate R < G < B radially: r={r_p:?}, g={g_p:?}, b={b_p:?}"
        );
        assert!(
            g_p[0] > periph[0],
            "peripheral compression must warp radius outward beyond 0.85"
        );

        let xr_u =
            OutputAdaptationUniforms::from_viewport(OutputAdaptationMode::Out04FoveatedXr, 64, 64)
                .with_color_flags(OUTPUT_FLAG_INPUT_IS_REC2020 | OUTPUT_FLAG_SURFACE_IS_SRGB_HW)
                .with_tonemap(OutputTonemapCurve::Bypass)
                .with_foveated_xr(gaze, 0.18, 0.65, 0.03, 0.0);
        let xr_no_ca = xr_u.with_submode(1);
        let px_ca =
            evaluate_output_adaptation_pixel(&tex, &dummy, &xr_u, periph, [54.0, 32.0], 0.015);
        let px_noca =
            evaluate_output_adaptation_pixel(&tex, &dummy, &xr_no_ca, periph, [54.0, 32.0], 0.015);
        assert!(
            (px_ca[0] - px_noca[0]).abs() > 1.0e-3 || (px_ca[2] - px_noca[2]).abs() > 1.0e-3,
            "chromatic dispersion pre-compensation must alter peripheral R/B channels vs submode=1"
        );
    }

    #[test]
    fn out05_harding_temporal_clamps_12hz_luminance_and_saturated_red_strobe_below_3hz() {
        // 1. 24 fps 12 Hz luminance strobe (0.03 <-> 0.92) must fail raw BT.1702 gate and pass after OUT-05.
        let mut raw_frames: Vec<Vec<[f32; 4]>> = Vec::with_capacity(24);
        for f in 0..24 {
            let v = if f % 2 == 0 { 0.03 } else { 0.92 };
            raw_frames.push(vec![[v, v, v, 1.0]; 16]);
        }
        let raw_report = evaluate_harding_itur_bt1702_sequence(&raw_frames, 24.0, 3.0);
        assert!(
            !raw_report.harding_safe && raw_report.max_flash_hz >= 11.0,
            "raw 12 Hz strobe must be caught by BT.1702 detector: {raw_report:?}"
        );

        let harding_u = OutputAdaptationUniforms::from_viewport(
            OutputAdaptationMode::Out05HardingTemporal,
            4,
            4,
        )
        .with_color_flags(OUTPUT_FLAG_INPUT_IS_REC2020 | OUTPUT_FLAG_SURFACE_IS_SRGB_HW)
        .with_tonemap(OutputTonemapCurve::Bypass)
        .with_harding_regulator(1.0 / 24.0, 2.5, true);

        let mut regulated_frames: Vec<Vec<[f32; 4]>> = Vec::with_capacity(24);
        let mut prev_tex = CpuTexture2d::new(4, 4, raw_frames[0].clone());
        regulated_frames.push(raw_frames[0].clone());
        for frame in raw_frames.iter().skip(1) {
            let curr_tex = CpuTexture2d::new(4, 4, frame.clone());
            let out_tex = evaluate_output_adaptation_image(&curr_tex, &prev_tex, &harding_u);
            regulated_frames.push(out_tex.pixels.clone());
            prev_tex = out_tex;
        }

        let safe_report = evaluate_harding_itur_bt1702_sequence(&regulated_frames, 24.0, 3.0);
        assert!(
            safe_report.harding_safe && safe_report.max_flash_hz < 3.0,
            "OUT-05 must clamp 12 Hz strobe strictly below 3.0 Hz: {safe_report:?}"
        );

        // 2. 12 Hz isoluminant saturated-red flash ([0.95, 0.01, 0.01] <-> [0.01, 0.365, 0.01] linear sRGB) must also clamp |d(R-G)| < 0.20.
        let harding_srgb_u = harding_u.with_color_flags(OUTPUT_FLAG_SURFACE_IS_SRGB_HW);
        let mut prev_red = CpuTexture2d::filled(4, 4, [0.95, 0.01, 0.01, 1.0]);
        for f in 1..24 {
            let next_c = if f % 2 == 0 {
                [0.95, 0.01, 0.01, 1.0]
            } else {
                [0.01, 0.365, 0.01, 1.0]
            };
            let curr_red = CpuTexture2d::filled(4, 4, next_c);
            let out_red = evaluate_output_adaptation_image(&curr_red, &prev_red, &harding_srgb_u);
            let rg_prev = prev_red.pixels[0][0] - prev_red.pixels[0][1];
            let rg_out = out_red.pixels[0][0] - out_red.pixels[0][1];
            assert!(
                (rg_out - rg_prev).abs() < 0.20,
                "OUT-05 saturated-red step |d(R-G)|={} must remain < 0.20 at frame {f}",
                (rg_out - rg_prev).abs()
            );
            prev_red = out_red;
        }
    }

    #[test]
    fn out06_webgl2_single_tu_morton_atlas_sampling() {
        let side_log2 = 2u32; // 4 x 4 Morton tiles
        let mut atlas = CpuTexture2d::filled(64, 64, [0.0; 4]);
        // Pack Morton tile 5 (`(x=1, y=1)`): reddish spectral reflectance, upward normal, high AO.
        let tile_id = morton_encode_2d([1, 1]);
        assert_eq!(tile_id, 3);
        pack_webgl2_morton_tile(
            &mut atlas,
            tile_id,
            side_log2,
            [-2.2, 4.5, -1.6],
            0.35,
            [0.0, 0.92, 0.39],
            0.65,
            0.22,
            1.45,
            0.008,
            0.94,
            127,
            0.95,
            0.12,
            0.15,
            1.0,
        );
        // Pack Morton tile 6 (`(x=0, y=2)`): bluish-green spectral reflectance.
        let tile_blue = morton_encode_2d([0, 2]);
        pack_webgl2_morton_tile(
            &mut atlas,
            tile_blue,
            side_log2,
            [-3.5, -1.2, 1.8],
            0.55,
            [0.2, 0.95, 0.24],
            0.42,
            0.15,
            1.33,
            0.004,
            0.96,
            127,
            0.88,
            0.08,
            0.05,
            1.0,
        );

        let dummy = CpuTexture2d::filled(4, 4, [0.0; 4]);
        let u_warm =
            OutputAdaptationUniforms::from_viewport(OutputAdaptationMode::Out06WebGl2Atlas, 16, 16)
                .with_color_flags(OUTPUT_FLAG_ENABLE_DITHER)
                .with_tonemap(OutputTonemapCurve::Agx)
                .with_webgl2_atlas(tile_id, side_log2, false);
        let u_cool = u_warm.with_webgl2_atlas(tile_blue, side_log2, false);

        let px_warm =
            evaluate_output_adaptation_pixel(&atlas, &dummy, &u_warm, [0.5, 0.5], [8.5, 8.5], 0.06);
        let px_cool =
            evaluate_output_adaptation_pixel(&atlas, &dummy, &u_cool, [0.5, 0.5], [8.5, 8.5], 0.06);
        assert!(
            px_warm[0] > px_warm[2],
            "warm tile must produce red-dominant output: {px_warm:?}"
        );
        assert!(
            px_cool[2] > px_cool[0],
            "cool tile must produce blue-dominant output: {px_cool:?}"
        );

        let u_diag = u_warm.with_webgl2_atlas(tile_id, side_log2, true);
        let px_diag =
            evaluate_output_adaptation_pixel(&atlas, &dummy, &u_diag, [0.5, 0.5], [8.5, 8.5], 0.06);
        assert!(px_diag
            .iter()
            .all(|v| v.is_finite() && (0.0..=1.0).contains(v)));
    }
}
