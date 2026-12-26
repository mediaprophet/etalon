//! Optical `EmfCellRecord64` WGSL compute pipeline, temporal `LlrRingBuffer`, and CPU reference kernels.
//!
//! Copyright (c) 2026 Timothy Charles Holborn — CC BY-NC-ND 4.0.

pub mod llr_ring_buffer;

pub use llr_ring_buffer::{
    f16_to_f32, f32_to_f16, LlrRingBuffer, LLR_FRAME_SLOTS, LLR_RING_CAPACITY, MAX_LLR_MAGNITUDE,
};

use bytemuck::{Pod, Zeroable};
use llr_ring_buffer::sanitize_llr;

/// Bayer RGGB / `EmfCellRecord64` -> CMYK-safe `(L*, b*)` + specular highlight isolation WGSL kernel.
pub const EMF_OPPONENT_DECODE_WGSL: &str = include_str!("../shaders/emf_opponent_decode.wgsl");
/// Multi-scale Retinex + local Sauvola quotient normalization WGSL kernel.
pub const SAUVOLA_RETINEX_WGSL: &str = include_str!("../shaders/sauvola_retinex.wgsl");
/// Borderless log-polar Fourier-Mellin autocorrelation lattice estimator WGSL kernel.
pub const FOURIER_MELLIN_SYNC_WGSL: &str = include_str!("../shaders/fourier_mellin_sync.wgsl");
/// Thin-Plate-Spline dewarping + `0xF9AD` (`0x19AB` balanced coset) `D_4` 8-state sync WGSL kernel.
pub const TPS_DEWARP_D4_WGSL: &str = include_str!("../shaders/tps_dewarp_d4.wgsl");
/// Huber/Tukey anisotropic scratch-erasure (`LLR = 0.0`) + `S4` azimuthal Sobel subtraction WGSL kernel.
pub const HUBER_SCRATCH_ERASURE_WGSL: &str = include_str!("../shaders/huber_scratch_erasure.wgsl");

/// Bundled `include_str!` sources for the 5 optical anchor-vision WGSL compute kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AnchorVisionShaderSources {
    pub emf_opponent_decode: &'static str,
    pub sauvola_retinex: &'static str,
    pub fourier_mellin_sync: &'static str,
    pub tps_dewarp_d4: &'static str,
    pub huber_scratch_erasure: &'static str,
}

/// Embedded shader table `(name, wgsl_source)` for batch validation and pipeline registration.
pub const ANCHOR_VISION_SHADERS: [(&str, &str); 5] = [
    ("emf_opponent_decode", EMF_OPPONENT_DECODE_WGSL),
    ("sauvola_retinex", SAUVOLA_RETINEX_WGSL),
    ("fourier_mellin_sync", FOURIER_MELLIN_SYNC_WGSL),
    ("tps_dewarp_d4", TPS_DEWARP_D4_WGSL),
    ("huber_scratch_erasure", HUBER_SCRATCH_ERASURE_WGSL),
];

/// Return all 5 embedded WGSL compute shader sources (`include_str!`).
#[inline]
pub const fn embed_shader_sources() -> AnchorVisionShaderSources {
    AnchorVisionShaderSources {
        emf_opponent_decode: EMF_OPPONENT_DECODE_WGSL,
        sauvola_retinex: SAUVOLA_RETINEX_WGSL,
        fourier_mellin_sync: FOURIER_MELLIN_SYNC_WGSL,
        tps_dewarp_d4: TPS_DEWARP_D4_WGSL,
        huber_scratch_erasure: HUBER_SCRATCH_ERASURE_WGSL,
    }
}

/// Canonical 64-byte `EmfCellRecord64` matching WGSL `4 x vec4<f32>` storage layout.
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct EmfCellRecord64 {
    pub e_field: [f32; 3],
    pub b_field: [f32; 3],
    pub poynting_flux: f32,
    pub wavelength_nm: f32,
    pub refractive_n: f32,
    pub extinction_k: f32,
    pub coherence_phase: f32,
    pub stokes_q: f32,
    pub stokes_u: f32,
    pub stokes_v: f32,
    pub spectral_sigma: f32,
    pub confidence_alpha: f32,
}

impl Default for EmfCellRecord64 {
    fn default() -> Self {
        Self {
            e_field: [0.0; 3],
            b_field: [0.0; 3],
            poynting_flux: 0.0,
            wavelength_nm: 0.0,
            refractive_n: 1.0,
            extinction_k: 0.0,
            coherence_phase: 0.0,
            stokes_q: 0.0,
            stokes_u: 0.0,
            stokes_v: 0.0,
            spectral_sigma: 0.0,
            confidence_alpha: 1.0,
        }
    }
}

const _: () = {
    assert!(core::mem::size_of::<EmfCellRecord64>() == 64);
    assert!(core::mem::align_of::<EmfCellRecord64>() == 64);
    assert!(core::mem::offset_of!(EmfCellRecord64, e_field) == 0);
    assert!(core::mem::offset_of!(EmfCellRecord64, b_field) == 12);
    assert!(core::mem::offset_of!(EmfCellRecord64, poynting_flux) == 24);
    assert!(core::mem::offset_of!(EmfCellRecord64, wavelength_nm) == 28);
    assert!(core::mem::offset_of!(EmfCellRecord64, refractive_n) == 32);
    assert!(core::mem::offset_of!(EmfCellRecord64, extinction_k) == 36);
    assert!(core::mem::offset_of!(EmfCellRecord64, coherence_phase) == 40);
    assert!(core::mem::offset_of!(EmfCellRecord64, stokes_q) == 44);
    assert!(core::mem::offset_of!(EmfCellRecord64, stokes_u) == 48);
    assert!(core::mem::offset_of!(EmfCellRecord64, stokes_v) == 52);
    assert!(core::mem::offset_of!(EmfCellRecord64, spectral_sigma) == 56);
    assert!(core::mem::offset_of!(EmfCellRecord64, confidence_alpha) == 60);
};

/// Uniform parameters for `emf_opponent_decode.wgsl`.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct OpponentDecodeParams {
    pub width: u32,
    pub height: u32,
    pub bayer_pattern: u32,
    pub input_mode: u32,
    pub specular_dolp_thresh: f32,
    pub specular_luma_thresh: f32,
    pub cmyk_chroma_limit: f32,
    pub min_confidence: f32,
    pub white_point_xyz: [f32; 4],
}

impl Default for OpponentDecodeParams {
    fn default() -> Self {
        Self {
            width: 0,
            height: 0,
            bayer_pattern: 0,
            input_mode: 0,
            specular_dolp_thresh: 0.35,
            specular_luma_thresh: 0.92,
            cmyk_chroma_limit: 0.85,
            min_confidence: 0.0,
            white_point_xyz: [0.95047, 1.0, 1.08883, 1.0],
        }
    }
}

/// Uniform parameters for `sauvola_retinex.wgsl`.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct SauvolaRetinexParams {
    pub width: u32,
    pub height: u32,
    pub radius_small: u32,
    pub radius_medium: u32,
    pub radius_large: u32,
    pub sauvola_radius: u32,
    pub sauvola_k: f32,
    pub dynamic_range_r: f32,
    pub sigma_floor: f32,
    pub log_eps: f32,
    pub retinex_gain: f32,
    pub b_star_gain: f32,
}

impl Default for SauvolaRetinexParams {
    fn default() -> Self {
        Self {
            width: 0,
            height: 0,
            radius_small: 2,
            radius_medium: 5,
            radius_large: 10,
            sauvola_radius: 4,
            sauvola_k: 0.05,
            dynamic_range_r: 0.25,
            sigma_floor: 1.0e-3,
            log_eps: 1.0e-3,
            retinex_gain: 1.0,
            b_star_gain: 1.0,
        }
    }
}

/// Uniform parameters for `fourier_mellin_sync.wgsl`.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct FourierMellinParams {
    pub width: u32,
    pub height: u32,
    pub num_rho: u32,
    pub num_theta: u32,
    pub roi_center_x: f32,
    pub roi_center_y: f32,
    pub roi_radius: f32,
    pub min_freq_cycles: f32,
    pub max_freq_cycles: f32,
    pub ref_lattice_freq: f32,
    pub sample_stride: u32,
    pub reserved: u32,
}

/// Control point for `tps_dewarp_d4.wgsl`.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct TpsControlPoint {
    pub target_xy: [f32; 4],
    pub weights: [f32; 4],
}

/// Uniform parameters for `tps_dewarp_d4.wgsl`.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct TpsDewarpParams {
    pub width: u32,
    pub height: u32,
    pub control_count: u32,
    pub sync_topology: u32,
    pub affine_x: [f32; 4],
    pub affine_y: [f32; 4],
    pub pilot_origin_step: [f32; 4],
    pub min_sync_margin: f32,
    pub pad0: f32,
    pub pad1: f32,
    pub pad2: f32,
}

/// Uniform parameters for `huber_scratch_erasure.wgsl`.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct HuberErasureParams {
    pub width: u32,
    pub height: u32,
    pub slot_count: u32,
    pub crest_sectors: u32,
    pub huber_delta: f32,
    pub tukey_cutoff: f32,
    pub anisotropy_thresh: f32,
    pub max_llr: f32,
    pub scale_floor: f32,
    pub crest_center_x: f32,
    pub crest_center_y: f32,
    pub erasure_deadband: f32,
    pub macro_grad_x: f32,
    pub macro_grad_y: f32,
    pub llr_gain: f32,
    pub reserved: f32,
}

impl Default for HuberErasureParams {
    fn default() -> Self {
        Self {
            width: 16,
            height: 16,
            slot_count: 256,
            crest_sectors: 64,
            huber_delta: 1.5,
            tukey_cutoff: 4.0,
            anisotropy_thresh: 2.5,
            max_llr: MAX_LLR_MAGNITUDE,
            scale_floor: 1.0e-3,
            crest_center_x: 8.0,
            crest_center_y: 8.0,
            erasure_deadband: 1.0e-5,
            macro_grad_x: 0.0,
            macro_grad_y: 0.0,
            llr_gain: 1.0,
            reserved: 0.0,
        }
    }
}

const _: () = {
    assert!(core::mem::size_of::<OpponentDecodeParams>() == 48);
    assert!(core::mem::size_of::<SauvolaRetinexParams>() == 48);
    assert!(core::mem::size_of::<FourierMellinParams>() == 48);
    assert!(core::mem::size_of::<TpsControlPoint>() == 32);
    assert!(core::mem::size_of::<TpsDewarpParams>() == 80);
    assert!(core::mem::size_of::<HuberErasureParams>() == 64);
};

/// Errors emitted by safe-boundary `anchor_vision` validators and CPU reference kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AnchorVisionError {
    InvalidDimensions,
    BufferLengthMismatch {
        name: &'static str,
        expected: usize,
        actual: usize,
    },
    InvalidParameter(&'static str),
}

impl core::fmt::Display for AnchorVisionError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InvalidDimensions => write!(f, "anchor_vision: invalid grid dimensions"),
            Self::BufferLengthMismatch {
                name,
                expected,
                actual,
            } => write!(
                f,
                "anchor_vision: buffer {name} length {actual} < expected {expected}"
            ),
            Self::InvalidParameter(name) => write!(f, "anchor_vision: invalid parameter {name}"),
        }
    }
}

impl std::error::Error for AnchorVisionError {}

#[inline]
fn validate_grid(width: usize, height: usize) -> Result<usize, AnchorVisionError> {
    if width == 0 || height == 0 {
        return Err(AnchorVisionError::InvalidDimensions);
    }
    width
        .checked_mul(height)
        .ok_or(AnchorVisionError::InvalidDimensions)
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    if edge1 <= edge0 {
        return if x >= edge1 { 1.0 } else { 0.0 };
    }
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn wavelength_to_cie_xyz_cpu(lambda_nm: f32) -> [f32; 3] {
    let l = lambda_nm.clamp(380.0, 750.0);
    let x1 = 1.056 * (-0.5 * ((l - 599.8) / 43.2).powi(2)).exp();
    let x2 = 0.362 * (-0.5 * ((l - 442.0) / 32.0).powi(2)).exp();
    let x3 = -0.065 * (-0.5 * ((l - 501.1) / 20.4).powi(2)).exp();
    let y1 = 0.821 * (-0.5 * ((l - 568.8) / 46.9).powi(2)).exp();
    let y2 = 0.286 * (-0.5 * ((l - 530.9) / 16.3).powi(2)).exp();
    let z1 = 1.217 * (-0.5 * ((l - 437.0) / 11.8).powi(2)).exp();
    let z2 = 0.681 * (-0.5 * ((l - 459.0) / 26.0).powi(2)).exp();
    [
        (x1 + x2 + x3).max(0.0),
        (y1 + y2).max(0.0),
        (z1 + z2).max(0.0),
    ]
}

#[inline]
fn linear_srgb_to_xyz_cpu(rgb: [f32; 3]) -> [f32; 3] {
    let x = 0.412_456_4 * rgb[0] + 0.357_576_1 * rgb[1] + 0.180_437_5 * rgb[2];
    let y = 0.212_672_9 * rgb[0] + 0.715_152_2 * rgb[1] + 0.072_175_0 * rgb[2];
    let z = 0.019_333_9 * rgb[0] + 0.119_192_0 * rgb[1] + 0.950_304_1 * rgb[2];
    [x.max(0.0), y.max(0.0), z.max(0.0)]
}

#[inline]
fn lab_f_cpu(t: f32) -> f32 {
    let c = t.max(0.0);
    if c > 0.008_856_452 {
        c.cbrt()
    } else {
        7.787_037 * c + 0.137_931_03
    }
}

/// CPU reference matching `cs_emf_opponent_decode` in `shaders/emf_opponent_decode.wgsl`.
pub fn emf_opponent_decode_cell(
    cell: &EmfCellRecord64,
    params: &OpponentDecodeParams,
) -> (EmfCellRecord64, [f32; 4]) {
    let alpha = cell.confidence_alpha;
    if !alpha.is_finite() || alpha <= 0.0 || alpha <= params.min_confidence {
        return (
            EmfCellRecord64 {
                confidence_alpha: 0.0,
                ..EmfCellRecord64::default()
            },
            [0.0; 4],
        );
    }

    let mut out_cell = *cell;
    let e = cell.e_field;
    let e_sq = e[0] * e[0] + e[1] * e[1] + e[2] * e[2];
    let raw_irrad = if cell.poynting_flux.is_finite() {
        cell.poynting_flux.max(0.0)
    } else {
        0.0
    };
    let flux = raw_irrad.max(if e_sq.is_finite() {
        e_sq * 0.002_654_418_7
    } else {
        0.0
    });

    let xyz = if params.input_mode == 1 || (cell.wavelength_nm <= 1.0 && e_sq > 0.0) {
        linear_srgb_to_xyz_cpu([e[0].max(0.0), e[1].max(0.0), e[2].max(0.0)])
    } else {
        let lambda = if cell.wavelength_nm.is_finite() && cell.wavelength_nm > 1.0 {
            cell.wavelength_nm
        } else {
            380.0 + cell.spectral_sigma.fract().clamp(0.0, 1.0) * 370.0
        };
        let base = wavelength_to_cie_xyz_cpu(lambda);
        [base[0] * flux, base[1] * flux, base[2] * flux]
    };

    let irradiance = flux.max(xyz[1]);
    let wp = [
        params.white_point_xyz[0].max(1.0e-5),
        params.white_point_xyz[1].max(1.0e-5),
        params.white_point_xyz[2].max(1.0e-5),
    ];
    let fx = lab_f_cpu(xyz[0] / wp[0]);
    let fy = lab_f_cpu(xyz[1] / wp[1]);
    let fz = lab_f_cpu(xyz[2] / wp[2]);

    let l_norm = ((116.0 * fy - 16.0) / 100.0).clamp(0.0, 1.0);
    let a_norm = ((500.0 * (fx - fy)) / 128.0).clamp(-1.0, 1.0);
    let b_norm = ((200.0 * (fy - fz)) / 128.0).clamp(-1.0, 1.0);

    let cmyk_chroma = (a_norm * a_norm + b_norm * b_norm).sqrt();
    let cmyk_excess = (a_norm.abs() - params.cmyk_chroma_limit).max(0.0);
    let cmyk_safe_gain = (1.0 - cmyk_excess * 1.5).clamp(0.2, 1.0);

    let sq = if cell.stokes_q.is_finite() {
        cell.stokes_q
    } else {
        0.0
    };
    let su = if cell.stokes_u.is_finite() {
        cell.stokes_u
    } else {
        0.0
    };
    let sv = if cell.stokes_v.is_finite() {
        cell.stokes_v
    } else {
        0.0
    };
    let pol_lin = (sq * sq + su * su).sqrt();
    let pol_tot = (sq * sq + su * su + sv * sv).sqrt();
    let dolp = (pol_lin / (irradiance + 1.0e-5)).clamp(0.0, 1.0);
    let dop = (pol_tot / (irradiance + 1.0e-5)).clamp(0.0, 1.0);

    let dielectric_fresnel = cell.refractive_n.max(1.0) > 1.15 && cell.extinction_k.max(0.0) < 0.1;
    let pol_specular = smoothstep(
        params.specular_dolp_thresh,
        (params.specular_dolp_thresh + 0.35).min(1.0),
        dolp.max(dop * 0.9),
    );
    let luma_specular = smoothstep(params.specular_luma_thresh, 1.0, l_norm)
        * (1.0 - cmyk_chroma * 3.0).clamp(0.0, 1.0);
    let fresnel_boost = if dielectric_fresnel { 1.0 } else { 0.7 };
    let specular_mask = (pol_specular * fresnel_boost)
        .max(luma_specular)
        .clamp(0.0, 1.0);
    let eff_confidence = (alpha * cmyk_safe_gain * (1.0 - 0.9 * specular_mask)).clamp(0.0, 1.0);
    let b_cmyk_safe = b_norm * cmyk_safe_gain;

    out_cell.poynting_flux = irradiance;
    out_cell.spectral_sigma = b_cmyk_safe;
    out_cell.confidence_alpha = eff_confidence;

    (
        out_cell,
        [l_norm, b_cmyk_safe, specular_mask, eff_confidence],
    )
}

/// CPU reference matching `cs_sauvola_retinex` in `shaders/sauvola_retinex.wgsl`.
#[allow(clippy::too_many_arguments)]
pub fn sauvola_retinex_normalize(
    luma_in: &[f32],
    b_star_in: &[f32],
    confidence_in: &[f32],
    params: &SauvolaRetinexParams,
    out_msr_luma: &mut [f32],
    out_sauvola_q: &mut [f32],
    out_b_star: &mut [f32],
) -> Result<(), AnchorVisionError> {
    let n = validate_grid(params.width as usize, params.height as usize)?;
    if !params.sauvola_k.is_finite()
        || !params.dynamic_range_r.is_finite()
        || params.dynamic_range_r <= 0.0
        || !params.sigma_floor.is_finite()
        || params.sigma_floor < 0.0
        || !params.log_eps.is_finite()
        || params.log_eps <= 0.0
    {
        return Err(AnchorVisionError::InvalidParameter("sauvola_retinex"));
    }
    for (name, len) in [
        ("luma_in", luma_in.len()),
        ("b_star_in", b_star_in.len()),
        ("confidence_in", confidence_in.len()),
        ("out_msr_luma", out_msr_luma.len()),
        ("out_sauvola_q", out_sauvola_q.len()),
        ("out_b_star", out_b_star.len()),
    ] {
        if len < n {
            return Err(AnchorVisionError::BufferLengthMismatch {
                name,
                expected: n,
                actual: len,
            });
        }
    }

    let w = params.width as usize;
    let h = params.height as usize;
    let eps = params.log_eps.max(1.0e-4);

    let gaussian_mean = |cx: isize, cy: isize, radius_u: u32| -> (f32, f32) {
        let r = (radius_u.min(12)) as isize;
        let sigma = ((r as f32) * 0.5).max(0.65);
        let inv_2s2 = 1.0 / (2.0 * sigma * sigma);
        let stride = if r > 6 { 2isize } else { 1isize };
        let mut sum_l = 0.0f32;
        let mut sum_b = 0.0f32;
        let mut sum_w = 0.0f32;
        let mut dy = -r;
        while dy <= r {
            let ny = (cy + dy).clamp(0, (h - 1) as isize) as usize;
            let mut dx = -r;
            while dx <= r {
                let nx = (cx + dx).clamp(0, (w - 1) as isize) as usize;
                let idx = ny * w + nx;
                let conf = if confidence_in[idx].is_finite() {
                    confidence_in[idx].clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let l = if luma_in[idx].is_finite() {
                    luma_in[idx].max(0.0)
                } else {
                    0.0
                };
                let b = if b_star_in[idx].is_finite() {
                    b_star_in[idx]
                } else {
                    0.0
                };
                let d2 = (dx * dx + dy * dy) as f32;
                let wt = (-d2 * inv_2s2).exp() * conf;
                sum_l += wt * l;
                sum_b += wt * b;
                sum_w += wt;
                dx += stride;
            }
            dy += stride;
        }
        if sum_w <= 1.0e-6 {
            (0.0, 0.0)
        } else {
            (sum_l / sum_w, sum_b / sum_w)
        }
    };

    for cy in 0..h {
        for cx in 0..w {
            let idx = cy * w + cx;
            let conf = if confidence_in[idx].is_finite() {
                confidence_in[idx].clamp(0.0, 1.0)
            } else {
                0.0
            };
            if conf <= 0.0 {
                out_msr_luma[idx] = 0.0;
                out_sauvola_q[idx] = 0.0;
                out_b_star[idx] = 0.0;
                continue;
            }

            let center_l = if luma_in[idx].is_finite() {
                luma_in[idx].max(0.0)
            } else {
                0.0
            };
            let center_b = if b_star_in[idx].is_finite() {
                b_star_in[idx]
            } else {
                0.0
            };

            let m0 = gaussian_mean(cx as isize, cy as isize, params.radius_small.max(1));
            let m1 = gaussian_mean(cx as isize, cy as isize, params.radius_medium.max(2));
            let m2 = gaussian_mean(cx as isize, cy as isize, params.radius_large.max(4));

            let log_l = (center_l + eps).ln();
            let r0 = log_l - (m0.0.max(0.0) + eps).ln();
            let r1 = log_l - (m1.0.max(0.0) + eps).ln();
            let r2 = log_l - (m2.0.max(0.0) + eps).ln();
            out_msr_luma[idx] = ((r0 + r1 + r2) / 3.0) * params.retinex_gain;
            out_b_star[idx] = (center_b - 0.5 * (m1.1 + m2.1)) * params.b_star_gain;

            let sr = params.sauvola_radius.min(8) as isize;
            let mut sum_l = 0.0f32;
            let mut sum_l2 = 0.0f32;
            let mut sum_w = 0.0f32;
            for dy in -sr..=sr {
                let ny = (cy as isize + dy).clamp(0, (h - 1) as isize) as usize;
                for dx in -sr..=sr {
                    let nx = (cx as isize + dx).clamp(0, (w - 1) as isize) as usize;
                    let nidx = ny * w + nx;
                    let w_nb = if confidence_in[nidx].is_finite() {
                        confidence_in[nidx].clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    let l_nb = if luma_in[nidx].is_finite() {
                        luma_in[nidx].max(0.0)
                    } else {
                        0.0
                    };
                    sum_l += w_nb * l_nb;
                    sum_l2 += w_nb * l_nb * l_nb;
                    sum_w += w_nb;
                }
            }

            if sum_w > 1.0e-6 {
                let mu = sum_l / sum_w;
                let var_l = ((sum_l2 / sum_w) - mu * mu).max(0.0);
                let sigma = var_l.sqrt();
                let rel_sigma = sigma / mu.max(params.sigma_floor);
                let threshold =
                    mu * (1.0 + params.sauvola_k * ((rel_sigma / params.dynamic_range_r) - 1.0));
                out_sauvola_q[idx] = (center_l / threshold.max(eps)) - 1.0;
            } else {
                out_sauvola_q[idx] = 0.0;
            }
        }
    }

    Ok(())
}

#[inline]
fn median8_cpu(mut a: [f32; 8]) -> f32 {
    for i in 1..8 {
        let key = a[i];
        let mut j = i;
        while j > 0 && a[j - 1] > key {
            a[j] = a[j - 1];
            j -= 1;
        }
        a[j] = key;
    }
    0.5 * (a[3] + a[4])
}

#[inline]
fn huber_tukey_weight_u(u: f32, delta: f32, tukey_c: f32) -> f32 {
    if !u.is_finite() || u >= tukey_c {
        return 0.0;
    }
    if u <= delta {
        return 1.0;
    }
    let w_huber = delta / u.max(1.0e-6);
    let span = (tukey_c - delta).max(1.0e-4);
    let ratio = (u - delta) / span;
    let t = 1.0 - ratio * ratio;
    w_huber * t * t
}

fn validate_huber_params(params: &HuberErasureParams) -> Result<(), AnchorVisionError> {
    if !params.huber_delta.is_finite()
        || params.huber_delta <= 0.0
        || !params.tukey_cutoff.is_finite()
        || params.tukey_cutoff <= 0.0
        || !params.anisotropy_thresh.is_finite()
        || params.anisotropy_thresh <= 0.0
        || !params.max_llr.is_finite()
        || params.max_llr <= 0.0
        || !params.scale_floor.is_finite()
        || params.scale_floor <= 0.0
        || !params.llr_gain.is_finite()
    {
        return Err(AnchorVisionError::InvalidParameter("huber_erasure"));
    }
    Ok(())
}

/// Huber/Tukey scratch-erasure clamping directly over slot LLR arrays with precomputed
/// reference envelopes, local scales, and orthogonal `LH2`/`HL2` residuals.
///
/// Outlier scratched slots and non-finite inputs clamp explicitly to `0.0` (known erasure).
/// Returns the number of slots clamped to `0.0`.
pub fn huber_clamp_scratch_llrs(
    raw_llrs: &[f32],
    local_refs: &[f32],
    local_scales: &[f32],
    orth_residuals: &[f32],
    params: &HuberErasureParams,
    clamped_out: &mut [f32],
) -> Result<usize, AnchorVisionError> {
    validate_huber_params(params)?;
    let n = params.slot_count as usize;
    if n == 0 {
        return Err(AnchorVisionError::InvalidDimensions);
    }
    for (name, len) in [
        ("raw_llrs", raw_llrs.len()),
        ("local_refs", local_refs.len()),
        ("local_scales", local_scales.len()),
        ("orth_residuals", orth_residuals.len()),
        ("clamped_out", clamped_out.len()),
    ] {
        if len < n {
            return Err(AnchorVisionError::BufferLengthMismatch {
                name,
                expected: n,
                actual: len,
            });
        }
    }

    let mut erased = 0usize;
    for i in 0..n {
        let raw = raw_llrs[i];
        let ref_v = local_refs[i];
        let sc = local_scales[i];
        let orth = orth_residuals[i];
        if !raw.is_finite()
            || !ref_v.is_finite()
            || !sc.is_finite()
            || !orth.is_finite()
            || raw.abs() < params.erasure_deadband
        {
            clamped_out[i] = 0.0;
            erased += 1;
            continue;
        }
        let scale = sc.abs().max(params.scale_floor);
        let mag_res = (raw.abs() - ref_v.abs()).max(0.0);
        let u = (mag_res / scale).max(orth.abs());
        let w = huber_tukey_weight_u(u, params.huber_delta, params.tukey_cutoff);
        if w <= 0.0 {
            clamped_out[i] = 0.0;
            erased += 1;
        } else {
            let v = sanitize_llr(raw * w * params.llr_gain).clamp(-params.max_llr, params.max_llr);
            clamped_out[i] = v;
        }
    }
    Ok(erased)
}

/// CPU reference matching `cs_huber_scratch_erasure` in `shaders/huber_scratch_erasure.wgsl`
/// using 8-neighbor median + MAD and orthogonal `HH`/anisotropy scratch rejection.
pub fn huber_clamp_scratch_llrs_grid(
    emf_grid: &[EmfCellRecord64],
    raw_llrs: &[f32],
    params: &HuberErasureParams,
    clamped_out: &mut [f32],
) -> Result<usize, AnchorVisionError> {
    validate_huber_params(params)?;
    let grid_n = validate_grid(params.width as usize, params.height as usize)?;
    let slot_n = params.slot_count as usize;
    if slot_n == 0 || slot_n > grid_n {
        return Err(AnchorVisionError::InvalidDimensions);
    }
    for (name, len, req) in [
        ("emf_grid", emf_grid.len(), grid_n),
        ("raw_llrs", raw_llrs.len(), slot_n),
        ("clamped_out", clamped_out.len(), slot_n),
    ] {
        if len < req {
            return Err(AnchorVisionError::BufferLengthMismatch {
                name,
                expected: req,
                actual: len,
            });
        }
    }

    let w = params.width as usize;
    let h = params.height as usize;
    let cell_scalar = |ix: isize, iy: isize| -> f32 {
        let cx = ix.clamp(0, (w - 1) as isize) as usize;
        let cy = iy.clamp(0, (h - 1) as isize) as usize;
        let cell = &emf_grid[cy * w + cx];
        if !cell.confidence_alpha.is_finite() || cell.confidence_alpha <= 0.0 {
            return 0.0;
        }
        let e = cell.e_field;
        let rgb_luma = 0.212_672_9 * e[0] + 0.715_152_2 * e[1] + 0.072_175_0 * e[2];
        let flux = if cell.poynting_flux.is_finite() {
            cell.poynting_flux
        } else {
            0.0
        };
        let base_v = if flux.abs() > 0.0 { flux } else { rgb_luma };
        let sq = if cell.stokes_q.is_finite() {
            cell.stokes_q
        } else {
            0.0
        };
        base_v + 0.1 * sq
    };
    let load_llr = |ix: isize, iy: isize| -> f32 {
        let cx = ix.clamp(0, (w - 1) as isize) as usize;
        let cy = iy.clamp(0, (h - 1) as isize) as usize;
        let idx = cy * w + cx;
        if idx >= slot_n {
            return 0.0;
        }
        let v = raw_llrs[idx];
        if v.is_finite() {
            v
        } else {
            0.0
        }
    };

    let mut erased = 0usize;
    for idx in 0..slot_n {
        let raw = raw_llrs[idx];
        let conf = emf_grid[idx].confidence_alpha;
        if !raw.is_finite() || !conf.is_finite() || conf <= 0.0 {
            clamped_out[idx] = 0.0;
            erased += 1;
            continue;
        }
        let x = (idx % w) as isize;
        let y = (idx / w) as isize;

        let v_nw = cell_scalar(x - 1, y - 1);
        let v_n = cell_scalar(x, y - 1);
        let v_ne = cell_scalar(x + 1, y - 1);
        let v_w = cell_scalar(x - 1, y);
        let v_e = cell_scalar(x + 1, y);
        let v_sw = cell_scalar(x - 1, y + 1);
        let v_s = cell_scalar(x, y + 1);
        let v_se = cell_scalar(x + 1, y + 1);

        let grad_h = (v_e - v_w).abs();
        let grad_v = (v_s - v_n).abs();
        let hh_orth = (0.25 * (v_se - v_sw - v_ne + v_nw)).abs();
        let local_v_scale = median8_cpu([
            v_nw.abs(),
            v_n.abs(),
            v_ne.abs(),
            v_w.abs(),
            v_e.abs(),
            v_sw.abs(),
            v_s.abs(),
            v_se.abs(),
        ])
        .max(params.scale_floor);
        let hh_z = hh_orth / local_v_scale;
        let aniso_ratio = grad_h.max(grad_v) / (grad_h.min(grad_v) + params.scale_floor);

        let nb_abs = [
            load_llr(x - 1, y - 1).abs(),
            load_llr(x, y - 1).abs(),
            load_llr(x + 1, y - 1).abs(),
            load_llr(x - 1, y).abs(),
            load_llr(x + 1, y).abs(),
            load_llr(x - 1, y + 1).abs(),
            load_llr(x, y + 1).abs(),
            load_llr(x + 1, y + 1).abs(),
        ];
        let nb_med = median8_cpu(nb_abs);
        let nb_mad = 1.4826
            * median8_cpu([
                (nb_abs[0] - nb_med).abs(),
                (nb_abs[1] - nb_med).abs(),
                (nb_abs[2] - nb_med).abs(),
                (nb_abs[3] - nb_med).abs(),
                (nb_abs[4] - nb_med).abs(),
                (nb_abs[5] - nb_med).abs(),
                (nb_abs[6] - nb_med).abs(),
                (nb_abs[7] - nb_med).abs(),
            ]);
        let local_scale = (nb_mad + 0.25 * nb_med).max(params.scale_floor);

        let mag_residual = (raw.abs() - nb_med).max(0.0);
        let u = (mag_residual / local_scale).max(hh_z);
        let wt = huber_tukey_weight_u(u, params.huber_delta, params.tukey_cutoff);
        let is_anisotropic_scratch = aniso_ratio > params.anisotropy_thresh
            && raw.abs() > nb_med + params.tukey_cutoff * local_scale * 0.5;
        if wt <= 0.0 || is_anisotropic_scratch || raw.abs() < params.erasure_deadband {
            clamped_out[idx] = 0.0;
            erased += 1;
        } else {
            clamped_out[idx] =
                sanitize_llr(raw * wt * params.llr_gain).clamp(-params.max_llr, params.max_llr);
        }
    }
    Ok(erased)
}

/// CPU reference matching `cs_s4_azimuthal_sobel_subtract` in `shaders/huber_scratch_erasure.wgsl`.
///
/// Computes 3x3 Sobel gradients, removes the macro directional lighting gradient (either caller
/// override or interior mean Sobel vector), and evaluates differential outer-bevel radial and
/// azimuthal normal subtraction `[gx_detrended, gy_detrended, radial_diff, azimuthal_diff]`.
pub fn s4_azimuthal_sobel_subtract(
    field: &[f32],
    width: usize,
    height: usize,
    crest_center: [f32; 2],
    macro_grad_override: Option<[f32; 2]>,
    out_sobel: &mut [[f32; 4]],
) -> Result<(), AnchorVisionError> {
    let n = validate_grid(width, height)?;
    if field.len() < n {
        return Err(AnchorVisionError::BufferLengthMismatch {
            name: "field",
            expected: n,
            actual: field.len(),
        });
    }
    if out_sobel.len() < n {
        return Err(AnchorVisionError::BufferLengthMismatch {
            name: "out_sobel",
            expected: n,
            actual: out_sobel.len(),
        });
    }
    if !crest_center[0].is_finite() || !crest_center[1].is_finite() {
        return Err(AnchorVisionError::InvalidParameter("crest_center"));
    }

    let sample = |ix: isize, iy: isize| -> f32 {
        let cx = ix.clamp(0, (width - 1) as isize) as usize;
        let cy = iy.clamp(0, (height - 1) as isize) as usize;
        let v = field[cy * width + cx];
        if v.is_finite() {
            v
        } else {
            0.0
        }
    };
    let sobel_at = |ix: isize, iy: isize| -> [f32; 2] {
        let tl = sample(ix - 1, iy - 1);
        let tc = sample(ix, iy - 1);
        let tr = sample(ix + 1, iy - 1);
        let ml = sample(ix - 1, iy);
        let mr = sample(ix + 1, iy);
        let bl = sample(ix - 1, iy + 1);
        let bc = sample(ix, iy + 1);
        let br = sample(ix + 1, iy + 1);
        let gx = ((tr + 2.0 * mr + br) - (tl + 2.0 * ml + bl)) * 0.125;
        let gy = ((bl + 2.0 * bc + br) - (tl + 2.0 * tc + tr)) * 0.125;
        [gx, gy]
    };

    let macro_grad = match macro_grad_override {
        Some(g) => {
            if !g[0].is_finite() || !g[1].is_finite() {
                return Err(AnchorVisionError::InvalidParameter("macro_grad"));
            }
            g
        }
        None => {
            let mut sum_x = 0.0f32;
            let mut sum_y = 0.0f32;
            let mut count = 0usize;
            let x_range = if width >= 3 { 1..(width - 1) } else { 0..width };
            let y_range = if height >= 3 {
                1..(height - 1)
            } else {
                0..height
            };
            for y in y_range {
                for x in x_range.clone() {
                    let g = sobel_at(x as isize, y as isize);
                    sum_x += g[0];
                    sum_y += g[1];
                    count += 1;
                }
            }
            if count > 0 {
                [sum_x / (count as f32), sum_y / (count as f32)]
            } else {
                [0.0, 0.0]
            }
        }
    };

    for y in 0..height {
        for x in 0..width {
            let g = sobel_at(x as isize, y as isize);
            let gx_detrended = g[0] - macro_grad[0];
            let gy_detrended = g[1] - macro_grad[1];

            let rx = (x as f32) - crest_center[0];
            let ry = (y as f32) - crest_center[1];
            let r = (rx * rx + ry * ry).sqrt();
            let er = if r > 1.0e-4 {
                [rx / r, ry / r]
            } else {
                [1.0, 0.0]
            };
            let et = [-er[1], er[0]];

            let ox = ((x as f32) + er[0]).round() as isize;
            let oy = ((y as f32) + er[1]).round() as isize;
            let g_outer = sobel_at(ox, oy);
            let g_diff = [g[0] - g_outer[0], g[1] - g_outer[1]];
            let radial_diff = g_diff[0] * er[0] + g_diff[1] * er[1];
            let azimuthal_diff = g_diff[0] * et[0] + g_diff[1] * et[1];

            out_sobel[y * width + x] = [gx_detrended, gy_detrended, radial_diff, azimuthal_diff];
        }
    }

    Ok(())
}

/// CPU reference matching `cs_d4_sync_correlate` in `shaders/tps_dewarp_d4.wgsl`.
///
/// Supports `topology = 0` (`0x19AB` balanced coset), `1` (`0xEE6D` Hilbert), `2` (`0xF9AD` Ring16).
pub fn d4_sync_correlate_cpu(
    topology: u32,
    samples: &[f32; 16],
    min_sync_margin: f32,
) -> ([f32; 8], usize, f32, f32, bool) {
    const SYNC_ROOT_16: u32 = 0xF9AD;
    const SYNC_COSET_4X4_BALANCED: u32 = 0x19AB;
    const SYNC_HILBERT_4X4: u32 = 0xEE6D;

    let d4_forward_4x4 = |r: u32, c: u32, state_idx: u32| -> (u32, u32) {
        let mirrored = (state_idx & 4) != 0;
        let rot = state_idx & 3;
        let mc = if mirrored { 3 - c } else { c };
        match rot {
            0 => (r, mc),
            1 => (mc, 3 - r),
            2 => (3 - r, 3 - mc),
            _ => (3 - mc, r),
        }
    };

    let mut scores = [0.0f32; 8];
    for (state_idx, slot) in scores.iter_mut().enumerate() {
        let s_u = state_idx as u32;
        let mut acc = 0.0f32;
        for (chip_idx, &raw_s) in samples.iter().enumerate() {
            let s = if raw_s.is_finite() { raw_s } else { 0.0 };
            let p = if topology == 2 {
                let shift = (s_u & 3) * 4;
                let mir_idx = ((chip_idx as u32) + 16 - shift) & 15;
                let src_idx = if (s_u & 4) != 0 {
                    15 - mir_idx
                } else {
                    mir_idx
                };
                if ((SYNC_ROOT_16 >> (15 - src_idx)) & 1) != 0 {
                    1.0
                } else {
                    -1.0
                }
            } else {
                let base_pat = if topology == 1 {
                    SYNC_HILBERT_4X4
                } else {
                    SYNC_COSET_4X4_BALANCED
                };
                let mut found = 0.0f32;
                for sr in 0..4 {
                    for sc in 0..4 {
                        let (dr, dc) = d4_forward_4x4(sr, sc, s_u);
                        if (dr * 4 + dc) as usize == chip_idx {
                            let bit_pos = sr * 4 + sc;
                            found = if ((base_pat >> (15 - bit_pos)) & 1) != 0 {
                                1.0
                            } else {
                                -1.0
                            };
                        }
                    }
                }
                found
            };
            acc += s * p;
        }
        *slot = acc;
    }

    let mut best_idx = 0usize;
    let mut best_score = scores[0];
    let mut second_best = f32::NEG_INFINITY;
    for (i, &sc) in scores.iter().enumerate().skip(1) {
        if sc > best_score {
            second_best = best_score;
            best_score = sc;
            best_idx = i;
        } else if sc > second_best {
            second_best = sc;
        }
    }
    let margin = best_score - second_best;
    let locked = best_score > 0.0 && margin > min_sync_margin;
    (scores, best_idx, best_score, margin, locked)
}

/// CPU reference matching `cs_log_polar_spectrum` + `cs_estimate_lattice_stretch`
/// in `shaders/fourier_mellin_sync.wgsl`.
///
/// Returns `[scale_warp, scale_weft, rotation_rad, anisotropy_ratio]`.
pub fn fourier_mellin_estimate_cpu(
    emf_in: &[EmfCellRecord64],
    params: &FourierMellinParams,
    spectrum_scratch: &mut [[f32; 4]],
) -> Result<[f32; 4], AnchorVisionError> {
    let n = validate_grid(params.width as usize, params.height as usize)?;
    if emf_in.len() < n {
        return Err(AnchorVisionError::BufferLengthMismatch {
            name: "emf_in",
            expected: n,
            actual: emf_in.len(),
        });
    }
    if params.num_rho == 0
        || params.num_theta < 2
        || !params.roi_radius.is_finite()
        || params.roi_radius <= 0.0
        || !params.min_freq_cycles.is_finite()
        || !params.max_freq_cycles.is_finite()
        || !params.ref_lattice_freq.is_finite()
        || params.ref_lattice_freq <= 0.0
    {
        return Err(AnchorVisionError::InvalidParameter("fourier_mellin"));
    }
    let spec_n = (params.num_rho as usize)
        .checked_mul(params.num_theta as usize)
        .ok_or(AnchorVisionError::InvalidDimensions)?;
    if spectrum_scratch.len() < spec_n {
        return Err(AnchorVisionError::BufferLengthMismatch {
            name: "spectrum_scratch",
            expected: spec_n,
            actual: spectrum_scratch.len(),
        });
    }

    let w = params.width as usize;
    let h = params.height as usize;
    let r_roi = params.roi_radius.max(4.0);
    let stride = params.sample_stride.max(1) as usize;
    let x_min = ((params.roi_center_x - r_roi).floor() as isize).max(0) as usize;
    let x_max = ((params.roi_center_x + r_roi).ceil() as isize).min((w - 1) as isize) as usize;
    let y_min = ((params.roi_center_y - r_roi).floor() as isize).max(0) as usize;
    let y_max = ((params.roi_center_y + r_roi).ceil() as isize).min((h - 1) as isize) as usize;

    let cell_sig = |idx: usize| -> (f32, f32) {
        let cell = &emf_in[idx];
        let alpha = if cell.confidence_alpha.is_finite() {
            cell.confidence_alpha.clamp(0.0, 1.0)
        } else {
            0.0
        };
        if alpha <= 0.0 {
            return (0.0, 0.0);
        }
        let e = cell.e_field;
        let rgb_luma =
            0.212_672_9 * e[0].max(0.0) + 0.715_152_2 * e[1].max(0.0) + 0.072_175_0 * e[2].max(0.0);
        let flux = if cell.poynting_flux.is_finite() {
            cell.poynting_flux.max(0.0)
        } else {
            0.0
        };
        let sig = if flux > 0.0 { flux } else { rgb_luma }
            + 0.25
                * if cell.spectral_sigma.is_finite() {
                    cell.spectral_sigma
                } else {
                    0.0
                };
        (sig, alpha)
    };

    let mut sum_v = 0.0f32;
    let mut sum_w = 0.0f32;
    for py in (y_min..=y_max).step_by(stride) {
        let dy = (py as f32) - params.roi_center_y;
        for px in (x_min..=x_max).step_by(stride) {
            let dx = (px as f32) - params.roi_center_x;
            let dist = (dx * dx + dy * dy).sqrt();
            if dist <= r_roi {
                let hann = 0.5 * (1.0 + (core::f32::consts::PI * dist / r_roi).cos());
                let (sig, alpha) = cell_sig(py * w + px);
                let wt = hann * alpha;
                sum_v += wt * sig;
                sum_w += wt;
            }
        }
    }
    let mean_v = if sum_w > 1.0e-6 { sum_v / sum_w } else { 0.0 };
    let norm = sum_w.max(1.0);

    let f_min = params.min_freq_cycles.max(0.5);
    let f_max = params.max_freq_cycles.max(f_min * 1.1);
    let log_f_min = f_min.ln();
    let log_f_max = f_max.ln();

    for theta_idx in 0..params.num_theta {
        let theta = ((theta_idx as f32) / (params.num_theta as f32)) * core::f32::consts::PI;
        let cos_t = theta.cos();
        let sin_t = theta.sin();
        for rho_idx in 0..params.num_rho {
            let t_rho = if params.num_rho > 1 {
                (rho_idx as f32) / ((params.num_rho - 1) as f32)
            } else {
                0.0
            };
            let radial_freq = (log_f_min + (log_f_max - log_f_min) * t_rho).exp();
            let kx = (core::f32::consts::TAU * radial_freq / (2.0 * r_roi)) * cos_t;
            let ky = (core::f32::consts::TAU * radial_freq / (2.0 * r_roi)) * sin_t;

            let mut re = 0.0f32;
            let mut im = 0.0f32;
            for py in (y_min..=y_max).step_by(stride) {
                let dy = (py as f32) - params.roi_center_y;
                for px in (x_min..=x_max).step_by(stride) {
                    let dx = (px as f32) - params.roi_center_x;
                    let dist = (dx * dx + dy * dy).sqrt();
                    if dist <= r_roi {
                        let hann = 0.5 * (1.0 + (core::f32::consts::PI * dist / r_roi).cos());
                        let (sig, alpha) = cell_sig(py * w + px);
                        let centered = (sig - mean_v) * hann * alpha;
                        let phase = kx * dx + ky * dy;
                        re += centered * phase.cos();
                        im -= centered * phase.sin();
                    }
                }
            }
            let power = (re * re + im * im) / (norm * norm);
            let out_idx = (theta_idx as usize) * (params.num_rho as usize) + (rho_idx as usize);
            spectrum_scratch[out_idx] = [power, re / norm, im / norm, radial_freq];
        }
    }

    let n_theta = params.num_theta as usize;
    let n_rho = params.num_rho as usize;
    let half_theta = (n_theta / 2).max(1);
    let mut best_score = -1.0f32;
    let mut best_theta_idx = 0usize;
    let mut best_f_warp = params.ref_lattice_freq;
    let mut best_f_weft = params.ref_lattice_freq;

    for t in 0..half_theta {
        let t_ortho = (t + half_theta) % n_theta;
        let mut warp_peak = -1.0f32;
        let mut warp_freq = params.ref_lattice_freq;
        let mut weft_peak = -1.0f32;
        let mut weft_freq = params.ref_lattice_freq;

        for r in 0..n_rho {
            let sw = spectrum_scratch[t * n_rho + r];
            let so = spectrum_scratch[t_ortho * n_rho + r];
            if sw[0] > warp_peak {
                warp_peak = sw[0];
                warp_freq = sw[3].max(1.0e-4);
            }
            if so[0] > weft_peak {
                weft_peak = so[0];
                weft_freq = so[3].max(1.0e-4);
            }
        }

        let pair_score = (warp_peak.max(0.0) * weft_peak.max(0.0)).sqrt();
        if pair_score > best_score {
            best_score = pair_score;
            best_theta_idx = t;
            best_f_warp = warp_freq;
            best_f_weft = weft_freq;
        }
    }

    let ref_f = params.ref_lattice_freq.max(1.0e-4);
    let scale_warp = ref_f / best_f_warp.max(1.0e-4);
    let scale_weft = ref_f / best_f_weft.max(1.0e-4);
    let anisotropy_ratio = scale_warp / scale_weft.max(1.0e-5);
    let rotation_rad = ((best_theta_idx as f32) / (n_theta as f32)) * core::f32::consts::PI;

    Ok([scale_warp, scale_weft, rotation_rad, anisotropy_ratio])
}

#[cfg(test)]
mod tests {
    use super::*;

    struct XorShift64(u64);

    impl XorShift64 {
        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }

        fn next_uniform_open(&mut self) -> f32 {
            let u = ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32);
            u.clamp(1.0e-6, 1.0 - 1.0e-6)
        }

        fn next_normal(&mut self) -> f32 {
            let u1 = self.next_uniform_open();
            let u2 = self.next_uniform_open();
            (-2.0 * u1.ln()).sqrt() * (core::f32::consts::TAU * u2).cos()
        }
    }

    #[test]
    fn all_five_wgsl_shaders_validate_with_prism_and_64b_record_abi() {
        let bundled = embed_shader_sources();
        assert_eq!(bundled.emf_opponent_decode, EMF_OPPONENT_DECODE_WGSL);
        assert_eq!(bundled.sauvola_retinex, SAUVOLA_RETINEX_WGSL);
        assert_eq!(bundled.fourier_mellin_sync, FOURIER_MELLIN_SYNC_WGSL);
        assert_eq!(bundled.tps_dewarp_d4, TPS_DEWARP_D4_WGSL);
        assert_eq!(bundled.huber_scratch_erasure, HUBER_SCRATCH_ERASURE_WGSL);

        for &(name, src) in &ANCHOR_VISION_SHADERS {
            let module = prism::front::wgsl::parse_str(src).unwrap_or_else(|err| {
                panic!("WGSL parse failed for {name}: {}", err.emit_to_string(src))
            });

            // Validate under both full capabilities and strict baseline WebGPU capabilities,
            // plus SPIR-V codegen and exact 64-byte EmfCellRecord64 / uniform ABI spans.
            let info = prism::valid::Validator::new(
                prism::valid::ValidationFlags::all(),
                prism::valid::Capabilities::all(),
            )
            .validate(&module)
            .unwrap_or_else(|err| panic!("prism validation failed (all caps) for {name}: {err:?}"));

            prism::valid::Validator::new(
                prism::valid::ValidationFlags::all(),
                prism::valid::Capabilities::empty(),
            )
            .validate(&module)
            .unwrap_or_else(|err| {
                panic!("prism validation failed (baseline caps) for {name}: {err:?}")
            });

            let spv_words = prism::back::spv::write_vec(
                &module,
                &info,
                &prism::back::spv::Options::default(),
                None,
            )
            .unwrap_or_else(|err| panic!("SPIR-V emission failed for {name}: {err:?}"));
            assert!(!spv_words.is_empty());

            // Verify EmfCellRecord64 is exact 4 x vec4<f32> (64-byte stride) in every shader.
            let (_, ty) = module
                .types
                .iter()
                .find(|(_, t)| t.name.as_deref() == Some("EmfCellRecord64"))
                .unwrap_or_else(|| panic!("missing EmfCellRecord64 in {name}"));
            let prism::TypeInner::Struct { members, span } = &ty.inner else {
                panic!("EmfCellRecord64 must be a struct in {name}");
            };
            assert_eq!(*span, 64, "EmfCellRecord64 span mismatch in {name}");
            assert_eq!(
                members.len(),
                4,
                "EmfCellRecord64 must be 4 x vec4<f32> in {name}"
            );
            for (idx, m) in members.iter().enumerate() {
                assert_eq!(
                    m.offset,
                    (idx as u32) * 16,
                    "EmfCellRecord64 lane offset in {name}"
                );
            }
        }

        let check_struct_span = |src: &str, struct_name: &str, expected_span: u32| {
            let module = prism::front::wgsl::parse_str(src).unwrap();
            let (_, ty) = module
                .types
                .iter()
                .find(|(_, t)| t.name.as_deref() == Some(struct_name))
                .unwrap();
            let prism::TypeInner::Struct { span, .. } = &ty.inner else {
                panic!("expected struct {struct_name}");
            };
            assert_eq!(*span, expected_span, "{struct_name} ABI span mismatch");
        };
        check_struct_span(EMF_OPPONENT_DECODE_WGSL, "OpponentDecodeParams", 48);
        check_struct_span(SAUVOLA_RETINEX_WGSL, "SauvolaRetinexParams", 48);
        check_struct_span(FOURIER_MELLIN_SYNC_WGSL, "FourierMellinParams", 48);
        check_struct_span(TPS_DEWARP_D4_WGSL, "TpsControlPoint", 32);
        check_struct_span(TPS_DEWARP_D4_WGSL, "TpsDewarpParams", 80);
        check_struct_span(HUBER_SCRATCH_ERASURE_WGSL, "HuberErasureParams", 64);
    }

    #[test]
    fn llr_ring_buffer_five_frame_snr_gain_and_zero_heap() {
        assert!(!core::mem::needs_drop::<LlrRingBuffer>());
        assert_eq!(
            core::mem::size_of::<LlrRingBuffer>(),
            core::mem::size_of::<[[f32; LLR_FRAME_SLOTS]; LLR_RING_CAPACITY]>()
                + 2 * core::mem::size_of::<usize>()
        );

        let mut rng = XorShift64(0x9E37_79B9_7F4A_7C15);
        let mut expected_bits = [0u8; LLR_FRAME_SLOTS];
        for (i, slot) in expected_bits.iter_mut().enumerate() {
            *slot = ((i.wrapping_mul(37) ^ (i >> 2)) & 1) as u8;
        }

        // High per-frame noise (sigma = 0.72) yields ~100 raw bit flips across 5 single frames,
        // while 5-frame ring accumulation boosts SNR and recovers 256/256 signs cleanly.
        let sigma = 0.72f32;
        let mut ring = LlrRingBuffer::new();
        assert!(ring.is_empty());

        let mut single_frame_errors = 0usize;
        for frame_idx in 0..5 {
            let mut frame = [0.0f32; LLR_FRAME_SLOTS];
            for i in 0..LLR_FRAME_SLOTS {
                let tx = if expected_bits[i] == 0 { 1.0 } else { -1.0 };
                let y = tx + sigma * rng.next_normal();
                let llr = 2.0 * y / (sigma * sigma);
                frame[i] = llr;
                let hard_bit = if llr >= 0.0 { 0 } else { 1 };
                if hard_bit != expected_bits[i] {
                    single_frame_errors += 1;
                }
            }
            if frame_idx % 2 == 0 {
                ring.push_frame(&frame);
            } else {
                let mut f16_frame = [0u16; LLR_FRAME_SLOTS];
                for (dst, &v) in f16_frame.iter_mut().zip(frame.iter()) {
                    *dst = f32_to_f16(v);
                }
                ring.push_frame_f16(&f16_frame);
            }
        }
        assert!(
            single_frame_errors > 10,
            "expected noisy single frames before accumulation"
        );
        assert_eq!(ring.len(), 5);

        let summed = ring.summed_llrs();
        let summed_f16 = ring.summed_llrs_f16();
        let mut recovered_errors = 0usize;
        let mut mean_abs_single = 0.0f32;
        let latest = ring.latest_frame().unwrap();
        let mut mean_abs_summed = 0.0f32;
        for i in 0..LLR_FRAME_SLOTS {
            let expected_sign = if expected_bits[i] == 0 { 1.0 } else { -1.0 };
            if summed[i] * expected_sign <= 0.0 {
                recovered_errors += 1;
            }
            assert!((f16_to_f32(summed_f16[i]) - summed[i]).abs() < 0.05);
            mean_abs_single += latest[i].abs();
            mean_abs_summed += summed[i].abs();
        }
        assert_eq!(
            recovered_errors, 0,
            "5-frame accumulation should eliminate bit errors"
        );
        assert!(mean_abs_summed > mean_abs_single * 3.0);

        // Verify wraparound + NaN sanitization + clear().
        let mut nan_frame = [4.0f32; LLR_FRAME_SLOTS];
        nan_frame[0] = f32::NAN;
        nan_frame[1] = f32::INFINITY;
        nan_frame[2] = f32::NEG_INFINITY;
        ring.push_frame(&nan_frame);
        assert_eq!(ring.len(), 5);
        assert_eq!(ring.latest_frame().unwrap()[0], 0.0);
        assert_eq!(ring.latest_frame().unwrap()[1], MAX_LLR_MAGNITUDE);
        assert_eq!(ring.latest_frame().unwrap()[2], -MAX_LLR_MAGNITUDE);

        ring.clear();
        assert!(ring.is_empty());
        assert_eq!(ring.summed_llrs(), [0.0f32; LLR_FRAME_SLOTS]);
    }

    #[test]
    fn huber_clamp_scratch_llrs_clamps_outliers_to_exact_zero_erasure() {
        let mut raw = [0.0f32; 256];
        let refs = [8.0f32; 256];
        let scales = [2.0f32; 256];
        let mut orth = [0.1f32; 256];
        let mut emf_grid = [EmfCellRecord64 {
            poynting_flux: 1.0,
            confidence_alpha: 1.0,
            ..EmfCellRecord64::default()
        }; 256];

        for (i, slot) in raw.iter_mut().enumerate() {
            *slot = if (i & 1) == 0 { 8.0 } else { -8.0 };
        }

        // Inject vertical stripe scratch + impulsive spikes + NaN + zero-confidence cell.
        let scratch_slots = [19, 35, 51, 67, 83, 120, 121, 200];
        for &s in &scratch_slots {
            raw[s] = -95.0;
            orth[s] = 6.5;
            emf_grid[s].poynting_flux = 15.0;
        }
        raw[10] = f32::NAN;
        emf_grid[11].confidence_alpha = 0.0;

        let params = HuberErasureParams::default();
        let mut out_direct = [0.0f32; 256];
        let erased_direct =
            huber_clamp_scratch_llrs(&raw, &refs, &scales, &orth, &params, &mut out_direct)
                .unwrap();
        assert!(erased_direct > scratch_slots.len());
        for &s in &scratch_slots {
            assert_eq!(out_direct[s], 0.0);
            assert_eq!(out_direct[s].to_bits(), 0);
        }
        assert_eq!(out_direct[10], 0.0);
        assert_eq!(out_direct[0], 8.0);
        assert_eq!(out_direct[1], -8.0);

        let mut out_grid = [0.0f32; 256];
        let erased_grid =
            huber_clamp_scratch_llrs_grid(&emf_grid, &raw, &params, &mut out_grid).unwrap();
        assert!(erased_grid >= scratch_slots.len() + 2);
        for &s in &scratch_slots {
            assert_eq!(
                out_grid[s], 0.0,
                "grid slot {s} must clamp to exact 0.0 erasure"
            );
        }
        assert_eq!(out_grid[10], 0.0);
        assert_eq!(out_grid[11], 0.0);
        assert!((out_grid[0] - 8.0).abs() < 0.25);
        assert!((out_grid[1] + 8.0).abs() < 0.25);
    }

    #[test]
    fn s4_azimuthal_sobel_subtract_cancels_linear_directional_lighting_gradients() {
        let w = 24usize;
        let h = 24usize;
        let n = w * h;
        let mut pure_linear = vec![0.0f32; n];
        let gx = 0.42f32;
        let gy = -0.31f32;
        let dc = 5.25f32;

        for y in 0..h {
            for x in 0..w {
                pure_linear[y * w + x] = dc + gx * (x as f32) + gy * (y as f32);
            }
        }

        let mut out_linear = vec![[0.0f32; 4]; n];
        s4_azimuthal_sobel_subtract(&pure_linear, w, h, [12.0, 12.0], None, &mut out_linear)
            .unwrap();

        for y in 2..(h - 2) {
            for x in 2..(w - 2) {
                let s = out_linear[y * w + x];
                assert!(
                    s[0].abs() < 1.0e-5,
                    "gx_detrended residual {} at ({x},{y})",
                    s[0]
                );
                assert!(
                    s[1].abs() < 1.0e-5,
                    "gy_detrended residual {} at ({x},{y})",
                    s[1]
                );
                assert!(
                    s[2].abs() < 1.0e-5,
                    "radial_diff residual {} at ({x},{y})",
                    s[2]
                );
                assert!(
                    s[3].abs() < 1.0e-5,
                    "azimuthal_diff residual {} at ({x},{y})",
                    s[3]
                );
            }
        }

        // Now add a localized S4 ridge/groove signal on top of the linear gradient and verify preservation.
        let mut with_crest = pure_linear.clone();
        with_crest[12 * w + 12] += 1.2;
        with_crest[12 * w + 14] -= 1.2;
        let mut out_clean = vec![[0.0f32; 4]; n];
        let mut clean_only = vec![0.0f32; n];
        clean_only[12 * w + 12] = 1.2;
        clean_only[12 * w + 14] = -1.2;
        let mut out_crest = vec![[0.0f32; 4]; n];

        s4_azimuthal_sobel_subtract(
            &clean_only,
            w,
            h,
            [11.5, 11.5],
            Some([0.0, 0.0]),
            &mut out_clean,
        )
        .unwrap();
        s4_azimuthal_sobel_subtract(
            &with_crest,
            w,
            h,
            [11.5, 11.5],
            Some([gx, gy]),
            &mut out_crest,
        )
        .unwrap();

        for y in 2..(h - 2) {
            for x in 2..(w - 2) {
                let a = out_clean[y * w + x];
                let b = out_crest[y * w + x];
                for lane in 0..4 {
                    assert!(
                        (a[lane] - b[lane]).abs() < 1.0e-4,
                        "crest mismatch lane {lane} at ({x},{y}): {} vs {}",
                        a[lane],
                        b[lane]
                    );
                }
            }
        }
    }

    #[test]
    fn sauvola_retinex_and_opponent_decode_preserve_signal_under_fade_foxing_and_glare() {
        let w = 16usize;
        let h = 16usize;
        let n = w * h;
        let mut luma = vec![0.0f32; n];
        let mut b_star = vec![0.0f32; n];
        let conf = vec![1.0f32; n];

        for y in 0..h {
            for x in 0..w {
                // Smooth sun-fade gradient + foxing yellow-brown shift + localized +/- modulation.
                let fade = 0.35 + 0.55 * (x as f32 / (w as f32));
                let foxing_b = 0.25 + 0.3 * (y as f32 / (h as f32));
                let carrier = if (x ^ y) & 1 == 0 { 1.15 } else { 0.85 };
                luma[y * w + x] = fade * carrier;
                b_star[y * w + x] = foxing_b + if (x + y) & 1 == 0 { 0.12 } else { -0.12 };
            }
        }

        let params = SauvolaRetinexParams {
            width: w as u32,
            height: h as u32,
            ..SauvolaRetinexParams::default()
        };
        let mut msr = vec![0.0f32; n];
        let mut sauvola_q = vec![0.0f32; n];
        let mut detrended_b = vec![0.0f32; n];
        sauvola_retinex_normalize(
            &luma,
            &b_star,
            &conf,
            &params,
            &mut msr,
            &mut sauvola_q,
            &mut detrended_b,
        )
        .unwrap();

        for y in 2..(h - 2) {
            for x in 2..(w - 2) {
                let idx = y * w + x;
                let expected_sign = if (x ^ y) & 1 == 0 { 1.0 } else { -1.0 };
                assert!(
                    msr[idx] * expected_sign > 0.0,
                    "MSR sign flipped at ({x},{y}): {}",
                    msr[idx]
                );
                assert!(
                    sauvola_q[idx] * expected_sign > 0.0,
                    "Sauvola quotient sign flipped at ({x},{y}): {}",
                    sauvola_q[idx]
                );
                let b_sign = if (x + y) & 1 == 0 { 1.0 } else { -1.0 };
                assert!(
                    detrended_b[idx] * b_sign > 0.0,
                    "Foxing-detrended b* sign flipped at ({x},{y}): {}",
                    detrended_b[idx]
                );
            }
        }

        // Specular glare cell with high dielectric Fresnel polarization attenuates confidence cleanly.
        let clean_cell = EmfCellRecord64 {
            e_field: [0.3, 0.4, 0.7],
            poynting_flux: 0.45,
            refractive_n: 1.45,
            extinction_k: 0.01,
            stokes_q: 0.02,
            confidence_alpha: 1.0,
            ..EmfCellRecord64::default()
        };
        let glare_cell = EmfCellRecord64 {
            stokes_q: 0.40,
            ..clean_cell
        };
        let opp_params = OpponentDecodeParams {
            input_mode: 1,
            ..OpponentDecodeParams::default()
        };
        let (_, clean_opp) = emf_opponent_decode_cell(&clean_cell, &opp_params);
        let (_, glare_opp) = emf_opponent_decode_cell(&glare_cell, &opp_params);
        assert!(glare_opp[2] > clean_opp[2]);
        assert!(glare_opp[3] < clean_opp[3] * 0.4);
    }

    #[test]
    fn d4_sync_correlate_cpu_resolves_all_8_states_across_topologies() {
        for topology in [0u32, 1u32, 2u32] {
            let base: u32 = match topology {
                0 => 0x19AB,
                1 => 0xEE6D,
                _ => 0xF9AD,
            };
            for state_idx in 0..8usize {
                let s_u = state_idx as u32;
                let mut oriented = [0.0f32; 16];
                if topology == 2 {
                    let shift = (s_u & 3) * 4;
                    let mirrored = (s_u & 4) != 0;
                    for i in 0..16u32 {
                        let bit = if ((base >> (15 - i)) & 1) != 0 {
                            1.0
                        } else {
                            -1.0
                        };
                        let mir = if mirrored { 15 - i } else { i };
                        let dst = ((mir + shift) & 15) as usize;
                        oriented[dst] = bit;
                    }
                } else {
                    let mirrored = (s_u & 4) != 0;
                    let rot = s_u & 3;
                    for r in 0..4u32 {
                        for c in 0..4u32 {
                            let bit = if ((base >> (15 - (r * 4 + c))) & 1) != 0 {
                                1.0
                            } else {
                                -1.0
                            };
                            let mc = if mirrored { 3 - c } else { c };
                            let (dr, dc) = match rot {
                                0 => (r, mc),
                                1 => (mc, 3 - r),
                                2 => (3 - r, 3 - mc),
                                _ => (3 - mc, r),
                            };
                            oriented[(dr * 4 + dc) as usize] = bit;
                        }
                    }
                }

                let (_, best_idx, best_score, margin, locked) =
                    d4_sync_correlate_cpu(topology, &oriented, 8.0);
                assert_eq!(best_idx, state_idx);
                assert!((best_score - 16.0).abs() < 1.0e-5);
                assert!(locked);
                if topology == 0 {
                    assert!((margin - 16.0).abs() < 1.0e-5);
                } else {
                    assert!(margin >= 11.9);
                }
            }
        }
    }

    #[test]
    fn fourier_mellin_recovers_anisotropic_weft_warp_stretch_and_rotation_without_corners() {
        let w = 48usize;
        let h = 48usize;
        let mut cells = vec![
            EmfCellRecord64 {
                confidence_alpha: 1.0,
                ..EmfCellRecord64::default()
            };
            w * h
        ];

        let rot = 0.49f32;
        let f_warp = 6.0f32;
        let f_weft = 10.0f32;
        let cx = 23.5f32;
        let cy = 23.5f32;
        let roi_r = 18.0f32;
        let cos_r = rot.cos();
        let sin_r = rot.sin();

        // Borderless woven pattern: outer corners deliberately zeroed/erased!
        for y in 0..h {
            for x in 0..w {
                let dx = (x as f32) - cx;
                let dy = (y as f32) - cy;
                let u = dx * cos_r + dy * sin_r;
                let v = -dx * sin_r + dy * cos_r;
                let wave = 0.5
                    + 0.25 * (core::f32::consts::TAU * f_warp * u / (2.0 * roi_r)).cos()
                    + 0.25 * (core::f32::consts::TAU * f_weft * v / (2.0 * roi_r)).cos();
                let idx = y * w + x;
                cells[idx].poynting_flux = wave;
                if x < 4 || x >= w - 4 || y < 4 || y >= h - 4 {
                    cells[idx].confidence_alpha = 0.0;
                    cells[idx].poynting_flux = 999.0;
                }
            }
        }

        let params = FourierMellinParams {
            width: w as u32,
            height: h as u32,
            num_rho: 24,
            num_theta: 32,
            roi_center_x: cx,
            roi_center_y: cy,
            roi_radius: roi_r,
            min_freq_cycles: 3.0,
            max_freq_cycles: 14.0,
            ref_lattice_freq: 8.0,
            sample_stride: 1,
            reserved: 0,
        };
        let mut scratch = vec![[0.0f32; 4]; (params.num_rho * params.num_theta) as usize];
        let est = fourier_mellin_estimate_cpu(&cells, &params, &mut scratch).unwrap();
        let expected_warp = 8.0 / f_warp;
        let expected_weft = 8.0 / f_weft;
        assert!(
            (est[0] - expected_warp).abs() < 0.15,
            "scale_warp {} vs {expected_warp}",
            est[0]
        );
        assert!(
            (est[1] - expected_weft).abs() < 0.12,
            "scale_weft {} vs {expected_weft}",
            est[1]
        );
        assert!((est[2] - rot).abs() < 0.12, "rotation {} vs {rot}", est[2]);
        assert!((est[3] - (expected_warp / expected_weft)).abs() < 0.25);
    }

    #[test]
    fn safe_boundary_rejects_invalid_inputs() {
        let mut out = [0.0f32; 4];
        let bad_params = HuberErasureParams {
            slot_count: 8,
            ..HuberErasureParams::default()
        };
        assert_eq!(
            huber_clamp_scratch_llrs(
                &[1.0; 8],
                &[1.0; 8],
                &[1.0; 8],
                &[0.0; 8],
                &bad_params,
                &mut out
            ),
            Err(AnchorVisionError::BufferLengthMismatch {
                name: "clamped_out",
                expected: 8,
                actual: 4
            })
        );
        let nan_params = HuberErasureParams {
            huber_delta: f32::NAN,
            ..HuberErasureParams::default()
        };
        assert_eq!(
            huber_clamp_scratch_llrs(
                &[1.0; 256],
                &[1.0; 256],
                &[1.0; 256],
                &[0.0; 256],
                &nan_params,
                &mut [0.0; 256]
            ),
            Err(AnchorVisionError::InvalidParameter("huber_erasure"))
        );
        assert_eq!(
            s4_azimuthal_sobel_subtract(&[0.0; 4], 0, 2, [0.0, 0.0], None, &mut [[0.0; 4]; 4]),
            Err(AnchorVisionError::InvalidDimensions)
        );
    }
}
