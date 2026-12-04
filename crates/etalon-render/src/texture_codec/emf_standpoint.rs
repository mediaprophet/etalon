//! Canonical `EmfObserverStandpoint` lazy `HotZeroHeap` projector and direct block compression bridge.
//!
//! Copyright (c) 2026 Timothy Charles Holborn — CC BY-NC-ND 4.0.

use super::block_encode_simd::{
    compressed_16b_byte_len, encode_bc3_block, encode_etc2_rgba8_block, BlockEncodeError,
};
pub use crate::emf::{
    validate_standpoint_epistemic_admission, EmfBandValidityMask, EmfEpistemicSourceClass,
    EpistemicBandViolation,
};
use crate::spatial_math::simd::SimdF32x4;
use crate::spectral::{
    evaluate_cie1931_wyman_xyz, evaluate_spectral_reflectance, normalize_wavelength,
    JakobHanikaCoeffs,
};
use crate::vegetation::leaf_biophysics::{pack_lwir_emissivity_dt, unpack_lwir_emissivity_dt};

/// Re-exported canonical Schema 134 band validity mask for standpoint gating.
pub type BandValidityMask = EmfBandValidityMask;

/// Target RGB display primary gamut and transfer function for photopic projection.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DisplayGamut {
    Srgb,
    DisplayP3,
    Rec2020,
}

/// Decoupled observer standpoint selecting the physical sensing transformation applied to
/// retained multi-band `(E0, E1, E2)` EMF surface planes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum EmfObserverStandpoint {
    /// Human CIE 1931 2-degree photopic observer under a correlated Planckian illuminant,
    /// converted to `target_gamut` with hardware-matched OETF.
    HumanPhotopicCie1931 {
        target_gamut: DisplayGamut,
        exposure_ev: f32,
        illuminant_temp_k: f32,
    },
    /// Human mesopic vision blending CIE 1931 photopic cones with CIE 1951 scotopic rods
    /// (`507 nm` Purkinje sensitivity shift).
    HumanMesopicPurkinje {
        scotopic_rod_weight: f32,
        exposure_ev: f32,
    },
    /// Trichromatic pollinator photoreceptor false-color projection:
    /// `UV_350 -> B`, `440 nm -> G`, `540 nm -> R`. Fails closed if `UV_A | PAR_VISIBLE` is absent.
    PollinatorUvBlueGreen { exposure_ev: f32 },
    /// Scientific vegetation & hydration false-color projection computing
    /// `NDVI = (NIR - Red) / (NIR + Red)` and SWIR hydration response. Fails closed without `NIR | SWIR`.
    MultispectralNdviSwir,
    /// Calibrated thermal long-wave infrared Planck blackbody radiance at `10 um` using
    /// unpacked `E1.w` emissivity and `delta_T_K`. Fails closed without `LWIR_THERMAL`.
    ThermalLwIrPlanck {
        ambient_kelvin: f32,
        min_k: f32,
        max_k: f32,
    },
    /// Polarimetric Stokes Degree & Angle of Linear Polarization `(DoLP, AoLP)` from `E2.(x, y)`.
    /// Fails closed without `STOKES_POLARIMETRIC`.
    PolarimetricDoLpAoLp,
    /// Headless non-visual sensor mode (SPARQL / LiDAR / RF / Fire telemetry): zero RGBA output.
    HeadlessEmfSensor,
}

impl EmfObserverStandpoint {
    /// Returns the Schema 134 band mask strictly required by this observer standpoint.
    #[inline]
    pub const fn required_bands(&self) -> EmfBandValidityMask {
        match self {
            Self::HumanPhotopicCie1931 { .. } | Self::HumanMesopicPurkinje { .. } => {
                EmfBandValidityMask::PAR_VISIBLE
            }
            Self::PollinatorUvBlueGreen { .. } => EmfBandValidityMask(
                EmfBandValidityMask::UV_A.0 | EmfBandValidityMask::PAR_VISIBLE.0,
            ),
            Self::MultispectralNdviSwir => EmfBandValidityMask(
                EmfBandValidityMask::NIR_RED_EDGE.0 | EmfBandValidityMask::SWIR_HYDRATION.0,
            ),
            Self::ThermalLwIrPlanck { .. } => EmfBandValidityMask::LWIR_THERMAL,
            Self::PolarimetricDoLpAoLp => EmfBandValidityMask::STOKES_POLARIMETRIC,
            Self::HeadlessEmfSensor => EmfBandValidityMask::NONE,
        }
    }
}

/// Output pixel or compressed-block slice format produced by standpoint projection.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StandpointCompressionTarget {
    RawRgba8,
    Bc3RgbaUnorm,
    Etc2Rgba8Unorm,
}

/// Borrowed view over retained multi-band `(E0, E1, E2)` EMF surface planes (`HotZeroHeap`).
#[derive(Clone, Copy, Debug)]
pub struct EmfSurfacePlanesView<'a> {
    pub width: u32,
    pub height: u32,
    /// `E0`: `[c0, c1, c2, tau_vis]` (Jakob-Hanika continuous visible polynomial + transmittance).
    pub e0: &'a [[f32; 4]],
    /// `E1`: `[uv_350_refl, nir_850_refl, swir_1600_refl, lwir_emissivity_packed_dt]`.
    pub e1: &'a [[f32; 4]],
    /// `E2`: `[q_over_i, u_over_i, alpha_l_db_m, alpha_c_db_m]`.
    pub e2: &'a [[f32; 4]],
    /// Optional geometric coverage alpha multiplier in `[0.0, 1.0]`.
    pub coverage: Option<&'a [f32]>,
    pub band_validity_mask: EmfBandValidityMask,
    pub epistemic_source_class: EmfEpistemicSourceClass,
}

impl<'a> EmfSurfacePlanesView<'a> {
    /// Constructs a surface-plane view with default `CalibratedMeasurement` provenance and opaque coverage.
    #[inline]
    pub const fn new(
        width: u32,
        height: u32,
        e0: &'a [[f32; 4]],
        e1: &'a [[f32; 4]],
        e2: &'a [[f32; 4]],
        band_validity_mask: EmfBandValidityMask,
    ) -> Self {
        Self {
            width,
            height,
            e0,
            e1,
            e2,
            coverage: None,
            band_validity_mask,
            epistemic_source_class: EmfEpistemicSourceClass::CalibratedMeasurement,
        }
    }

    #[inline]
    pub const fn with_coverage(mut self, coverage: &'a [f32]) -> Self {
        self.coverage = Some(coverage);
        self
    }

    #[inline]
    pub const fn with_epistemic_source_class(
        mut self,
        epistemic_source_class: EmfEpistemicSourceClass,
    ) -> Self {
        self.epistemic_source_class = epistemic_source_class;
        self
    }

    #[inline]
    fn validate(&self) -> Result<usize, StandpointProjectionError> {
        if self.width == 0 || self.height == 0 {
            return Err(StandpointProjectionError::InvalidDimensions);
        }
        let n = (self.width as usize)
            .checked_mul(self.height as usize)
            .ok_or(StandpointProjectionError::InvalidDimensions)?;
        if self.e0.len() < n {
            return Err(StandpointProjectionError::PlaneLengthMismatch {
                plane: "E0",
                expected: n,
                actual: self.e0.len(),
            });
        }
        if self.e1.len() < n {
            return Err(StandpointProjectionError::PlaneLengthMismatch {
                plane: "E1",
                expected: n,
                actual: self.e1.len(),
            });
        }
        if self.e2.len() < n {
            return Err(StandpointProjectionError::PlaneLengthMismatch {
                plane: "E2",
                expected: n,
                actual: self.e2.len(),
            });
        }
        if let Some(cov) = self.coverage {
            if cov.len() < n {
                return Err(StandpointProjectionError::PlaneLengthMismatch {
                    plane: "coverage",
                    expected: n,
                    actual: cov.len(),
                });
            }
        }
        Ok(n)
    }
}

/// Errors returned by `EmfObserverStandpoint` projection and compression paths.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StandpointProjectionError {
    EpistemicAdmission(EpistemicBandViolation),
    InvalidDimensions,
    PlaneLengthMismatch {
        plane: &'static str,
        expected: usize,
        actual: usize,
    },
    InvalidStandpointParameters(&'static str),
    OutputBufferTooSmall {
        expected: usize,
        actual: usize,
    },
    BlockEncode(BlockEncodeError),
}

impl From<EpistemicBandViolation> for StandpointProjectionError {
    #[inline]
    fn from(v: EpistemicBandViolation) -> Self {
        Self::EpistemicAdmission(v)
    }
}

impl From<BlockEncodeError> for StandpointProjectionError {
    #[inline]
    fn from(e: BlockEncodeError) -> Self {
        Self::BlockEncode(e)
    }
}

impl core::fmt::Display for StandpointProjectionError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::EpistemicAdmission(v) => write!(f, "standpoint failed closed: {v}"),
            Self::InvalidDimensions => write!(f, "standpoint projection: invalid image dimensions"),
            Self::PlaneLengthMismatch {
                plane,
                expected,
                actual,
            } => write!(
                f,
                "standpoint projection: plane {plane} length {actual} < {expected}"
            ),
            Self::InvalidStandpointParameters(msg) => {
                write!(f, "standpoint projection: invalid parameters: {msg}")
            }
            Self::OutputBufferTooSmall { expected, actual } => {
                write!(
                    f,
                    "standpoint projection: output buffer {actual} < {expected}"
                )
            }
            Self::BlockEncode(e) => write!(f, "standpoint compression: {e}"),
        }
    }
}

impl std::error::Error for StandpointProjectionError {}

/// Returns required output byte capacity for `(width, height)`, `standpoint`, and `target`.
///
/// Always returns `Some(0)` for `EmfObserverStandpoint::HeadlessEmfSensor`.
#[inline]
pub const fn required_standpoint_output_bytes(
    standpoint: &EmfObserverStandpoint,
    target: StandpointCompressionTarget,
    width: u32,
    height: u32,
) -> Option<usize> {
    if width == 0 || height == 0 {
        return None;
    }
    if matches!(standpoint, EmfObserverStandpoint::HeadlessEmfSensor) {
        return Some(0);
    }
    match target {
        StandpointCompressionTarget::RawRgba8 => {
            match (width as usize).checked_mul(height as usize) {
                Some(px) => px.checked_mul(4),
                None => None,
            }
        }
        StandpointCompressionTarget::Bc3RgbaUnorm | StandpointCompressionTarget::Etc2Rgba8Unorm => {
            compressed_16b_byte_len(width, height)
        }
    }
}

const SPECTRAL_NODE_COUNT: usize = 16;
const SPECTRAL_NODES_NM: [f32; SPECTRAL_NODE_COUNT] = [
    392.5, 417.5, 442.5, 467.5, 492.5, 517.5, 542.5, 567.5, 592.5, 617.5, 642.5, 667.5, 692.5,
    717.5, 742.5, 767.5,
];
// Calibrated against a 6504 K Planckian radiator so flat 1.0 reflectance hits CIE D65 [0.95047, 1.0, 1.08883].
const XYZ_D65_NORM: [f32; 3] = [0.235_013_57, 0.239_323_28, 0.235_023_28];
const ILLUM_6504_Y_REF: f32 = 4.178_453_4;
const PLANCK_C2_NM_K: f32 = 1.438_776_9e7;
const PLANCK_10UM_C2_OVER_LAM_K: f32 = 1_438.776_9;

#[inline]
fn planck_relative_vis(lambda_nm: f32, temp_k: f32) -> f32 {
    let t = temp_k.clamp(1200.0, 25_000.0);
    let r = lambda_nm / 550.0;
    let r5 = r * r * r * r * r;
    let x = (PLANCK_C2_NM_K / (lambda_nm * t)).min(80.0);
    let x_ref = (PLANCK_C2_NM_K / (550.0 * t)).min(80.0);
    (x_ref.exp() - 1.0) / (r5 * (x.exp() - 1.0).max(1.0e-12))
}

#[inline]
fn scotopic_v_prime(lambda_nm: f32) -> f32 {
    // CIE 1951 scotopic sensitivity peak ~ 507 nm.
    let sigma = if lambda_nm < 507.0 { 29.0 } else { 35.0 };
    let z = (lambda_nm - 507.0) / sigma;
    (-0.5 * z * z).exp()
}

struct PreparedSpectralWeights {
    wx: [f32; SPECTRAL_NODE_COUNT],
    wy: [f32; SPECTRAL_NODE_COUNT],
    wz: [f32; SPECTRAL_NODE_COUNT],
    ws: [f32; SPECTRAL_NODE_COUNT],
}

impl PreparedSpectralWeights {
    fn for_illuminant(temp_k: f32, exposure_ev: f32) -> Self {
        let exposure = 2.0_f32.powf(exposure_ev.clamp(-12.0, 12.0));
        let mut p_vals = [0.0_f32; SPECTRAL_NODE_COUNT];
        let mut cmf = [[0.0_f32; 3]; SPECTRAL_NODE_COUNT];
        let mut y_illum = 0.0_f32;
        let mut scot_sum = 0.0_f32;

        for k in 0..SPECTRAL_NODE_COUNT {
            let lam = SPECTRAL_NODES_NM[k];
            let p = planck_relative_vis(lam, temp_k);
            let c = evaluate_cie1931_wyman_xyz(lam);
            p_vals[k] = p;
            cmf[k] = c;
            y_illum += p * c[1];
        }

        // Preserve illuminant Y ratio around 6504 K while normalizing across spectral sample sum.
        let y_scale = if y_illum > 1.0e-6 {
            (ILLUM_6504_Y_REF / y_illum) * exposure
        } else {
            exposure
        };

        let mut ws_raw = [0.0_f32; SPECTRAL_NODE_COUNT];
        for k in 0..SPECTRAL_NODE_COUNT {
            let s = p_vals[k] * scotopic_v_prime(SPECTRAL_NODES_NM[k]);
            ws_raw[k] = s;
            scot_sum += s;
        }
        let s_scale = if scot_sum > 1.0e-6 {
            exposure / scot_sum
        } else {
            0.0
        };

        let mut wx = [0.0_f32; SPECTRAL_NODE_COUNT];
        let mut wy = [0.0_f32; SPECTRAL_NODE_COUNT];
        let mut wz = [0.0_f32; SPECTRAL_NODE_COUNT];
        let mut ws = [0.0_f32; SPECTRAL_NODE_COUNT];
        for k in 0..SPECTRAL_NODE_COUNT {
            let w = p_vals[k] * y_scale;
            wx[k] = w * cmf[k][0] * XYZ_D65_NORM[0];
            wy[k] = w * cmf[k][1] * XYZ_D65_NORM[1];
            wz[k] = w * cmf[k][2] * XYZ_D65_NORM[2];
            ws[k] = ws_raw[k] * s_scale;
        }
        Self { wx, wy, wz, ws }
    }
}

#[inline]
fn eval_e0_xyz_scotopic(e0: [f32; 4], weights: &PreparedSpectralWeights) -> (SimdF32x4, f32) {
    let coeffs = JakobHanikaCoeffs::new(e0[0], e0[1], e0[2]);
    let mut sum_x = 0.0_f32;
    let mut sum_y = 0.0_f32;
    let mut sum_z = 0.0_f32;
    let mut sum_s = 0.0_f32;
    let c0 = SimdF32x4::splat(coeffs.c0);
    let c1 = SimdF32x4::splat(coeffs.c1);
    let c2 = SimdF32x4::splat(coeffs.c2);
    let half = SimdF32x4::splat(0.5);

    let mut base = 0usize;
    while base < SPECTRAL_NODE_COUNT {
        let u = SimdF32x4::new(
            normalize_wavelength(SPECTRAL_NODES_NM[base]),
            normalize_wavelength(SPECTRAL_NODES_NM[base + 1]),
            normalize_wavelength(SPECTRAL_NODES_NM[base + 2]),
            normalize_wavelength(SPECTRAL_NODES_NM[base + 3]),
        );
        let f = c0.mul_add(u.mul(u), c1.mul_add(u, c2));
        let mut r = SimdF32x4::ZERO;
        for lane in 0..4 {
            let fl = f.0[lane];
            r.0[lane] = 0.5 + half.0[lane] * (fl / (1.0 + fl * fl).sqrt());
        }
        let vx = SimdF32x4::new(
            weights.wx[base],
            weights.wx[base + 1],
            weights.wx[base + 2],
            weights.wx[base + 3],
        );
        let vy = SimdF32x4::new(
            weights.wy[base],
            weights.wy[base + 1],
            weights.wy[base + 2],
            weights.wy[base + 3],
        );
        let vz = SimdF32x4::new(
            weights.wz[base],
            weights.wz[base + 1],
            weights.wz[base + 2],
            weights.wz[base + 3],
        );
        let vs = SimdF32x4::new(
            weights.ws[base],
            weights.ws[base + 1],
            weights.ws[base + 2],
            weights.ws[base + 3],
        );
        sum_x += r.dot(vx);
        sum_y += r.dot(vy);
        sum_z += r.dot(vz);
        sum_s += r.dot(vs);
        base += 4;
    }

    (SimdF32x4::new(sum_x, sum_y, sum_z, 0.0), sum_s)
}

#[inline]
fn gamut_matrix(gamut: DisplayGamut) -> [SimdF32x4; 3] {
    match gamut {
        DisplayGamut::Srgb => [
            SimdF32x4::new(3.240_454_2, -1.537_138_5, -0.498_531_4, 0.0),
            SimdF32x4::new(-0.969_266_0, 1.876_010_8, 0.041_556_0, 0.0),
            SimdF32x4::new(0.055_643_4, -0.204_025_9, 1.057_225_2, 0.0),
        ],
        DisplayGamut::DisplayP3 => [
            SimdF32x4::new(2.493_180_8, -0.931_265_5, -0.402_659_7, 0.0),
            SimdF32x4::new(-0.829_503_1, 1.762_694_1, 0.023_625_1, 0.0),
            SimdF32x4::new(0.035_853_6, -0.076_189_0, 0.957_092_6, 0.0),
        ],
        DisplayGamut::Rec2020 => [
            SimdF32x4::new(1.716_510_7, -0.355_641_7, -0.253_345_5, 0.0),
            SimdF32x4::new(-0.666_693_0, 1.616_502_2, 0.015_768_8, 0.0),
            SimdF32x4::new(0.017_643_6, -0.042_779_8, 0.942_305_1, 0.0),
        ],
    }
}

#[inline]
fn oetf_srgb_scalar(c: f32) -> f32 {
    let x = c.clamp(0.0, 1.0);
    if x <= 0.003_130_8 {
        x * 12.92
    } else {
        1.055 * x.powf(1.0 / 2.4) - 0.055
    }
}

#[inline]
fn oetf_rec2020_scalar(c: f32) -> f32 {
    let x = c.clamp(0.0, 1.0);
    if x < 0.018_1 {
        4.5 * x
    } else {
        1.099 * x.powf(0.45) - 0.099
    }
}

#[inline]
fn linear_rgb_to_rgba8(rgb: [f32; 3], alpha: f32, gamut: DisplayGamut) -> [u8; 4] {
    let encode = match gamut {
        DisplayGamut::Srgb | DisplayGamut::DisplayP3 => oetf_srgb_scalar,
        DisplayGamut::Rec2020 => oetf_rec2020_scalar,
    };
    let encoded = SimdF32x4::new(
        encode(rgb[0]),
        encode(rgb[1]),
        encode(rgb[2]),
        alpha.clamp(0.0, 1.0),
    );
    encoded.pack_rgba_u8x4()
}

#[inline]
fn xyz_to_gamut_rgba8(xyz: SimdF32x4, alpha: f32, gamut: DisplayGamut) -> [u8; 4] {
    let mat = gamut_matrix(gamut);
    let rgb = [
        xyz.dot3(mat[0]).max(0.0),
        xyz.dot3(mat[1]).max(0.0),
        xyz.dot3(mat[2]).max(0.0),
    ];
    linear_rgb_to_rgba8(rgb, alpha, gamut)
}

#[inline]
fn decode_lwir_e1_w(raw_w: f32) -> (f32, f32) {
    if raw_w >= 8_388_608.0 && raw_w <= 16_777_215.0 {
        return unpack_lwir_emissivity_dt(raw_w);
    }
    if raw_w > 0.0 && raw_w <= 1.0 {
        return (raw_w, 0.0);
    }
    if raw_w.is_finite() && raw_w.abs() <= 1000.0 && raw_w != 0.0 {
        return (0.96, raw_w);
    }
    unpack_lwir_emissivity_dt(raw_w)
}

#[inline]
fn planck_10um_relative(temp_k: f32) -> f32 {
    let t = temp_k.max(1.0);
    let x = (PLANCK_10UM_C2_OVER_LAM_K / t).min(80.0);
    1.0 / (x.exp() - 1.0).max(1.0e-12)
}

#[inline]
fn ironbow_palette(t: f32) -> [f32; 3] {
    let s = t.clamp(0.0, 1.0);
    const STOPS: [[f32; 3]; 5] = [
        [0.02, 0.01, 0.12],
        [0.42, 0.05, 0.45],
        [0.88, 0.24, 0.08],
        [0.98, 0.72, 0.10],
        [1.00, 0.99, 0.92],
    ];
    let scaled = s * 4.0;
    let i = (scaled.floor() as usize).min(3);
    let f = scaled - i as f32;
    let a = SimdF32x4::from_vec3(STOPS[i], 0.0);
    let b = SimdF32x4::from_vec3(STOPS[i + 1], 0.0);
    a.mul_add(SimdF32x4::splat(1.0 - f), b.mul(SimdF32x4::splat(f)))
        .to_vec3()
}

#[inline]
fn hsv_to_linear_rgb(h: f32, s: f32, v: f32) -> [f32; 3] {
    let hue = h.rem_euclid(1.0) * 6.0;
    let sector = (hue.floor() as i32).rem_euclid(6);
    let f = hue - hue.floor();
    let p = v * (1.0 - s);
    let q = v * (1.0 - s * f);
    let t = v * (1.0 - s * (1.0 - f));
    match sector {
        0 => [v, t, p],
        1 => [q, v, p],
        2 => [p, v, t],
        3 => [p, q, v],
        4 => [t, p, v],
        _ => [v, p, q],
    }
}

struct StandpointContext {
    standpoint: EmfObserverStandpoint,
    spectral: Option<PreparedSpectralWeights>,
    l_min: f32,
    inv_l_span: f32,
}

impl StandpointContext {
    fn new(standpoint: &EmfObserverStandpoint) -> Result<Self, StandpointProjectionError> {
        let mut spectral = None;
        let mut l_min = 0.0_f32;
        let mut inv_l_span = 1.0_f32;

        match *standpoint {
            EmfObserverStandpoint::HumanPhotopicCie1931 {
                exposure_ev,
                illuminant_temp_k,
                ..
            } => {
                if !exposure_ev.is_finite()
                    || !illuminant_temp_k.is_finite()
                    || illuminant_temp_k <= 0.0
                {
                    return Err(StandpointProjectionError::InvalidStandpointParameters(
                        "non-finite exposure or illuminant temperature",
                    ));
                }
                spectral = Some(PreparedSpectralWeights::for_illuminant(
                    illuminant_temp_k,
                    exposure_ev,
                ));
            }
            EmfObserverStandpoint::HumanMesopicPurkinje {
                scotopic_rod_weight,
                exposure_ev,
            } => {
                if !scotopic_rod_weight.is_finite() || !exposure_ev.is_finite() {
                    return Err(StandpointProjectionError::InvalidStandpointParameters(
                        "non-finite mesopic weight or exposure",
                    ));
                }
                spectral = Some(PreparedSpectralWeights::for_illuminant(6504.0, exposure_ev));
            }
            EmfObserverStandpoint::PollinatorUvBlueGreen { exposure_ev } => {
                if !exposure_ev.is_finite() {
                    return Err(StandpointProjectionError::InvalidStandpointParameters(
                        "non-finite pollinator exposure",
                    ));
                }
            }
            EmfObserverStandpoint::ThermalLwIrPlanck {
                ambient_kelvin,
                min_k,
                max_k,
            } => {
                if !ambient_kelvin.is_finite()
                    || !min_k.is_finite()
                    || !max_k.is_finite()
                    || min_k <= 0.0
                    || max_k <= min_k
                {
                    return Err(StandpointProjectionError::InvalidStandpointParameters(
                        "thermal bounds require finite ambient_kelvin and 0 < min_k < max_k",
                    ));
                }
                l_min = planck_10um_relative(min_k);
                let l_max = planck_10um_relative(max_k);
                let span = (l_max - l_min).max(1.0e-12);
                inv_l_span = 1.0 / span;
            }
            EmfObserverStandpoint::MultispectralNdviSwir
            | EmfObserverStandpoint::PolarimetricDoLpAoLp
            | EmfObserverStandpoint::HeadlessEmfSensor => {}
        }

        Ok(Self {
            standpoint: *standpoint,
            spectral,
            l_min,
            inv_l_span,
        })
    }

    #[inline]
    fn project_texel(&self, e0: [f32; 4], e1: [f32; 4], e2: [f32; 4], alpha: f32) -> [u8; 4] {
        let a = alpha.clamp(0.0, 1.0);
        match self.standpoint {
            EmfObserverStandpoint::HumanPhotopicCie1931 { target_gamut, .. } => {
                let w = self.spectral.as_ref().unwrap();
                let (xyz, _) = eval_e0_xyz_scotopic(e0, w);
                xyz_to_gamut_rgba8(xyz, a, target_gamut)
            }
            EmfObserverStandpoint::HumanMesopicPurkinje {
                scotopic_rod_weight,
                ..
            } => {
                let w = self.spectral.as_ref().unwrap();
                let (xyz_p, rod_y) = eval_e0_xyz_scotopic(e0, w);
                let rod_w = scotopic_rod_weight.clamp(0.0, 1.0);
                let scotopic_xyz = SimdF32x4::new(0.85 * rod_y, 0.96 * rod_y, 1.38 * rod_y, 0.0);
                let mesopic = xyz_p
                    .mul(SimdF32x4::splat(1.0 - rod_w))
                    .add(scotopic_xyz.mul(SimdF32x4::splat(rod_w)));
                xyz_to_gamut_rgba8(mesopic, a, DisplayGamut::Srgb)
            }
            EmfObserverStandpoint::PollinatorUvBlueGreen { exposure_ev } => {
                let exp = 2.0_f32.powf(exposure_ev.clamp(-12.0, 12.0));
                let coeffs = JakobHanikaCoeffs::new(e0[0], e0[1], e0[2]);
                let uv_350 = e1[0].clamp(0.0, 1.0);
                let b_440 = evaluate_spectral_reflectance(&coeffs, 440.0);
                let g_540 = evaluate_spectral_reflectance(&coeffs, 540.0);
                // Bee trichromatic receptor false-color mapping: UV_350 -> B, 440nm -> G, 540nm -> R.
                let rgb = [
                    (g_540 * exp).clamp(0.0, 1.0),
                    (b_440 * exp).clamp(0.0, 1.0),
                    (uv_350 * exp).clamp(0.0, 1.0),
                ];
                linear_rgb_to_rgba8(rgb, a, DisplayGamut::Srgb)
            }
            EmfObserverStandpoint::MultispectralNdviSwir => {
                let coeffs = JakobHanikaCoeffs::new(e0[0], e0[1], e0[2]);
                let red = evaluate_spectral_reflectance(&coeffs, 660.0).clamp(0.0, 1.0);
                let nir = e1[1].clamp(0.0, 1.0);
                let swir = e1[2].clamp(0.0, 1.0);
                let ndvi = ((nir - red) / (nir + red + 1.0e-5)).clamp(-1.0, 1.0);
                let hydration = ((nir - swir) / (nir + swir + 1.0e-5)).clamp(0.0, 1.0);

                let rgb = if ndvi >= 0.0 {
                    let veg = (ndvi / 0.85).clamp(0.0, 1.0);
                    let dry = (1.0 - hydration).clamp(0.0, 1.0);
                    let healthy = SimdF32x4::new(0.08, 0.72, 0.24, 0.0);
                    let dry_stress = SimdF32x4::new(0.84, 0.44, 0.12, 0.0);
                    let base = SimdF32x4::new(0.32, 0.30, 0.28, 0.0);
                    let canopy = healthy
                        .mul(SimdF32x4::splat(1.0 - 0.75 * dry))
                        .add(dry_stress.mul(SimdF32x4::splat(0.75 * dry)));
                    base.mul(SimdF32x4::splat(1.0 - veg))
                        .add(canopy.mul(SimdF32x4::splat(veg)))
                        .to_vec3()
                } else {
                    let water = (-ndvi).clamp(0.0, 1.0);
                    let mineral = SimdF32x4::new(0.34, 0.32, 0.30, 0.0);
                    let slate = SimdF32x4::new(0.10, 0.28, 0.56, 0.0);
                    mineral
                        .mul(SimdF32x4::splat(1.0 - water))
                        .add(slate.mul(SimdF32x4::splat(water)))
                        .to_vec3()
                };
                linear_rgb_to_rgba8(rgb, a, DisplayGamut::Srgb)
            }
            EmfObserverStandpoint::ThermalLwIrPlanck { ambient_kelvin, .. } => {
                let (eps, dt_k) = decode_lwir_e1_w(e1[3]);
                let temp_k = (ambient_kelvin + dt_k).max(1.0);
                let rad = eps.clamp(0.05, 1.0) * planck_10um_relative(temp_k);
                let norm = ((rad - self.l_min) * self.inv_l_span).clamp(0.0, 1.0);
                let rgb = ironbow_palette(norm);
                linear_rgb_to_rgba8(rgb, a, DisplayGamut::Srgb)
            }
            EmfObserverStandpoint::PolarimetricDoLpAoLp => {
                let q = e2[0];
                let u = e2[1];
                let dolp = (q * q + u * u).sqrt().clamp(0.0, 1.0);
                let aolp = 0.5 * u.atan2(q);
                let hue = (aolp * core::f32::consts::FRAC_1_PI).rem_euclid(1.0);
                let val = 0.25 + 0.75 * dolp;
                let rgb = hsv_to_linear_rgb(hue, dolp, val);
                linear_rgb_to_rgba8(rgb, a, DisplayGamut::Srgb)
            }
            EmfObserverStandpoint::HeadlessEmfSensor => [0, 0, 0, 0],
        }
    }
}

/// Lazily projects retained multi-band `(E0, E1, E2)` surface planes into tightly packed
/// sRGB/target-gamut `RGBA8` (`width * height * 4` bytes) with zero heap allocations (`HotZeroHeap`).
///
/// Fails closed if `band_validity_mask` or `epistemic_source_class` cannot satisfy `standpoint`.
/// Returns `Ok(0)` for `EmfObserverStandpoint::HeadlessEmfSensor`.
pub fn project_emf_planes_to_rgba8_into(
    planes: &EmfSurfacePlanesView<'_>,
    standpoint: &EmfObserverStandpoint,
    out_rgba8: &mut [u8],
) -> Result<usize, StandpointProjectionError> {
    let n = planes.validate()?;
    validate_standpoint_epistemic_admission(
        planes.epistemic_source_class,
        planes.band_validity_mask,
        standpoint.required_bands(),
    )?;

    let ctx = StandpointContext::new(standpoint)?;
    if matches!(standpoint, EmfObserverStandpoint::HeadlessEmfSensor) {
        return Ok(0);
    }

    let needed = n
        .checked_mul(4)
        .ok_or(StandpointProjectionError::InvalidDimensions)?;
    if out_rgba8.len() < needed {
        return Err(StandpointProjectionError::OutputBufferTooSmall {
            expected: needed,
            actual: out_rgba8.len(),
        });
    }

    for i in 0..n {
        let alpha = planes.coverage.map_or(1.0, |cov| cov[i]);
        let px = ctx.project_texel(planes.e0[i], planes.e1[i], planes.e2[i], alpha);
        let dst = i * 4;
        out_rgba8[dst..dst + 4].copy_from_slice(&px);
    }
    Ok(needed)
}

/// Lazily projects retained multi-band `(E0, E1, E2)` surface planes and encodes directly into
/// `RawRgba8`, `Bc3RgbaUnorm`, or `Etc2Rgba8Unorm` in `out` with zero heap allocations (`HotZeroHeap`).
///
/// Fails closed if `band_validity_mask` / `epistemic_source_class` lacks required bands.
/// Returns `Ok(0)` for `EmfObserverStandpoint::HeadlessEmfSensor`.
pub fn project_and_compress_standpoint_slice_into(
    planes: &EmfSurfacePlanesView<'_>,
    standpoint: &EmfObserverStandpoint,
    target: StandpointCompressionTarget,
    out: &mut [u8],
) -> Result<usize, StandpointProjectionError> {
    if matches!(target, StandpointCompressionTarget::RawRgba8) {
        return project_emf_planes_to_rgba8_into(planes, standpoint, out);
    }

    let _n = planes.validate()?;
    validate_standpoint_epistemic_admission(
        planes.epistemic_source_class,
        planes.band_validity_mask,
        standpoint.required_bands(),
    )?;

    let ctx = StandpointContext::new(standpoint)?;
    if matches!(standpoint, EmfObserverStandpoint::HeadlessEmfSensor) {
        return Ok(0);
    }

    let out_bytes = compressed_16b_byte_len(planes.width, planes.height)
        .ok_or(StandpointProjectionError::InvalidDimensions)?;
    if out.len() < out_bytes {
        return Err(StandpointProjectionError::OutputBufferTooSmall {
            expected: out_bytes,
            actual: out.len(),
        });
    }

    let blocks_x = planes.width.div_ceil(4);
    let blocks_y = planes.height.div_ceil(4);
    let w_usize = planes.width as usize;
    let mut tile = [[0u8; 4]; 16];
    let mut offset = 0usize;

    for by in 0..blocks_y {
        for bx in 0..blocks_x {
            for py in 0..4 {
                let y = (by * 4 + py).min(planes.height - 1) as usize;
                for px in 0..4 {
                    let x = (bx * 4 + px).min(planes.width - 1) as usize;
                    let idx = y * w_usize + x;
                    let alpha = planes.coverage.map_or(1.0, |cov| cov[idx]);
                    tile[py as usize * 4 + px as usize] =
                        ctx.project_texel(planes.e0[idx], planes.e1[idx], planes.e2[idx], alpha);
                }
            }
            let block = match target {
                StandpointCompressionTarget::Bc3RgbaUnorm => encode_bc3_block(&tile),
                StandpointCompressionTarget::Etc2Rgba8Unorm => encode_etc2_rgba8_block(&tile),
                StandpointCompressionTarget::RawRgba8 => unreachable!(),
            };
            out[offset..offset + 16].copy_from_slice(&block);
            offset += 16;
        }
    }

    Ok(out_bytes)
}

const VIS_FIT_BINS: usize = 12;
const VIS_FIT_LAMBDAS: [f32; VIS_FIT_BINS] = [
    395.000_0, 428.636_4, 462.272_7, 495.909_1, 529.545_5, 563.181_8, 596.818_2, 630.454_5,
    664.090_9, 697.727_3, 731.363_6, 765.000_0,
];

/// Stack-allocated multi-band EMF spectral & polarimetric voxel/texel accumulator (`HotZeroHeap`).
///
/// Retains UV-A, PAR visible (fitted onto Jakob-Hanika continuous basis `E0`), NIR red-edge,
/// SWIR hydration, LWIR thermal, Stokes `(Q/I, U/I)`, and RF attenuation into `(E0, E1, E2)`
/// without collapsing non-visible carriers at load time.
#[derive(Clone, Copy, Debug)]
pub struct EmfSpectralPlaneAccumulator {
    vis_weighted_e: [f64; VIS_FIT_BINS],
    vis_weight_w: [f64; VIS_FIT_BINS],
    vis_total_e: f64,
    uv_e: f64,
    uv_w: f64,
    nir_e: f64,
    nir_w: f64,
    swir_e: f64,
    swir_w: f64,
    lwir_e: f64,
    lwir_w: f64,
    lwir_explicit: Option<(f32, f32)>,
    rf_l_sum: f64,
    rf_c_sum: f64,
    rf_w: f64,
    stokes_i: f64,
    stokes_q: f64,
    stokes_u: f64,
    has_stokes: bool,
    tau_vis: f32,
    band_mask: EmfBandValidityMask,
}

impl Default for EmfSpectralPlaneAccumulator {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl EmfSpectralPlaneAccumulator {
    #[inline]
    pub const fn new() -> Self {
        Self {
            vis_weighted_e: [0.0; VIS_FIT_BINS],
            vis_weight_w: [0.0; VIS_FIT_BINS],
            vis_total_e: 0.0,
            uv_e: 0.0,
            uv_w: 0.0,
            nir_e: 0.0,
            nir_w: 0.0,
            swir_e: 0.0,
            swir_w: 0.0,
            lwir_e: 0.0,
            lwir_w: 0.0,
            lwir_explicit: None,
            rf_l_sum: 0.0,
            rf_c_sum: 0.0,
            rf_w: 0.0,
            stokes_i: 0.0,
            stokes_q: 0.0,
            stokes_u: 0.0,
            has_stokes: false,
            tau_vis: 1.0,
            band_mask: EmfBandValidityMask::NONE,
        }
    }

    /// Deposits a spectral sample at `wavelength_nm` with non-negative weight/radiance `energy`.
    #[inline]
    pub fn accumulate_wavelength_sample(&mut self, wavelength_nm: f64, energy: f64) {
        if !wavelength_nm.is_finite() || wavelength_nm <= 0.0 || !energy.is_finite() || energy < 0.0
        {
            return;
        }
        if wavelength_nm < 400.0 {
            if wavelength_nm >= 10.0 {
                let prox = (-0.5 * ((wavelength_nm - 350.0) / 45.0).powi(2))
                    .exp()
                    .max(0.1);
                self.uv_e += energy * prox;
                self.uv_w += prox;
                self.band_mask |= EmfBandValidityMask::UV_A;
            }
        } else if wavelength_nm <= 780.0 {
            self.band_mask |= EmfBandValidityMask::PAR_VISIBLE;
            self.vis_total_e += energy;
            for (b, &lam_b) in VIS_FIT_LAMBDAS.iter().enumerate() {
                let d = (wavelength_nm - f64::from(lam_b)) / 32.0;
                let k = (-0.5 * d * d).exp();
                if k > 0.05 {
                    self.vis_weighted_e[b] += energy * k;
                    self.vis_weight_w[b] += k;
                }
            }
        } else if wavelength_nm <= 1150.0 {
            let prox = (-0.5 * ((wavelength_nm - 850.0) / 140.0).powi(2))
                .exp()
                .max(0.1);
            self.nir_e += energy * prox;
            self.nir_w += prox;
            self.band_mask |= EmfBandValidityMask::NIR_RED_EDGE;
        } else if wavelength_nm <= 2600.0 {
            let prox = (-0.5 * ((wavelength_nm - 1600.0) / 350.0).powi(2))
                .exp()
                .max(0.1);
            self.swir_e += energy * prox;
            self.swir_w += prox;
            self.band_mask |= EmfBandValidityMask::SWIR_HYDRATION;
        } else if wavelength_nm <= 30_000.0 {
            let prox = (-0.5 * ((wavelength_nm - 10_000.0) / 4_000.0).powi(2))
                .exp()
                .max(0.1);
            self.lwir_e += energy * prox;
            self.lwir_w += prox;
            self.band_mask |= EmfBandValidityMask::LWIR_THERMAL;
        } else {
            self.band_mask |= EmfBandValidityMask::RF_ATTENUATION;
            if wavelength_nm >= 1.0e8 {
                self.rf_l_sum += energy;
            } else {
                self.rf_c_sum += energy;
            }
            self.rf_w += 1.0;
        }
    }

    /// Deposits carrier-frequency sample (converts vacuum `c / carrier_hz` to nm).
    #[inline]
    pub fn accumulate_carrier_hz(&mut self, carrier_hz: f64, energy: f64) {
        if !carrier_hz.is_finite() || carrier_hz <= 0.0 {
            return;
        }
        const C_NM_PER_S: f64 = 299_792_458.0 * 1.0e9;
        self.accumulate_wavelength_sample(C_NM_PER_S / carrier_hz, energy);
    }

    /// Deposits a 6-band normalized display `spectral_sigma` (`[0.0, 6.0)`) when raw Hz are absent.
    #[inline]
    pub fn accumulate_spectral_sigma(&mut self, spectral_sigma: f64, energy: f64) {
        if !spectral_sigma.is_finite()
            || spectral_sigma <= 0.0
            || !energy.is_finite()
            || energy < 0.0
        {
            return;
        }
        let band = spectral_sigma.floor() as i32;
        let s = (spectral_sigma - spectral_sigma.floor()).clamp(0.0, 0.999_999);
        match band {
            0 => self.accumulate_wavelength_sample(400.0 + 300.0 * s, energy),
            1 => {
                self.band_mask |= EmfBandValidityMask::RF_ATTENUATION;
                self.rf_l_sum += energy;
                self.rf_w += 1.0;
            }
            2 => {
                if s < 0.45 {
                    self.accumulate_wavelength_sample(1600.0, energy);
                } else {
                    self.accumulate_wavelength_sample(10_000.0, energy);
                }
            }
            3 => self.accumulate_wavelength_sample(350.0, energy),
            _ => {}
        }
    }

    /// Deposits an equal-energy visible white sample across `395..765 nm` (for scalar/achromatic visible fields).
    #[inline]
    pub fn accumulate_neutral_visible(&mut self, energy: f64) {
        if !energy.is_finite() || energy <= 0.0 {
            return;
        }
        self.band_mask |= EmfBandValidityMask::PAR_VISIBLE;
        self.vis_total_e += energy;
        let per_bin = energy / (VIS_FIT_BINS as f64);
        for b in 0..VIS_FIT_BINS {
            self.vis_weighted_e[b] += per_bin;
            self.vis_weight_w[b] += 1.0;
        }
    }

    /// Returns the maximum single-band optical radiant sample energy currently accumulated for slice scaling.
    #[inline]
    pub fn peak_optical_energy(&self) -> f64 {
        let mut peak = 0.0_f64;
        for b in 0..VIS_FIT_BINS {
            if self.vis_weight_w[b] > 0.0 {
                peak = peak.max((self.vis_weighted_e[b] / self.vis_weight_w[b]).max(0.0));
            }
        }
        if self.uv_w > 0.0 {
            peak = peak.max((self.uv_e / self.uv_w).max(0.0));
        }
        if self.nir_w > 0.0 {
            peak = peak.max((self.nir_e / self.nir_w).max(0.0));
        }
        if self.swir_w > 0.0 {
            peak = peak.max((self.swir_e / self.swir_w).max(0.0));
        }
        peak
    }

    /// Accumulates Stokes `(I, Q, U)` parameters and sets `STOKES_POLARIMETRIC`.
    #[inline]
    pub fn accumulate_stokes(&mut self, stokes_i: f64, stokes_q: f64, stokes_u: f64) {
        if !stokes_i.is_finite() || !stokes_q.is_finite() || !stokes_u.is_finite() {
            return;
        }
        self.stokes_i += stokes_i.max(0.0);
        self.stokes_q += stokes_q;
        self.stokes_u += stokes_u;
        self.has_stokes = true;
        self.band_mask |= EmfBandValidityMask::STOKES_POLARIMETRIC;
    }

    /// Explicitly sets calibrated LWIR emissivity and surface `delta_t_k`.
    #[inline]
    pub fn set_lwir_emissivity_dt(&mut self, emissivity: f32, delta_t_k: f32) {
        self.lwir_explicit = Some((emissivity.clamp(0.0, 1.0), delta_t_k));
        self.band_mask |= EmfBandValidityMask::LWIR_THERMAL;
    }

    /// Overrides diffuse PAR transmittance / opacity lane `E0.w`.
    #[inline]
    pub fn set_tau_vis(&mut self, tau_vis: f32) {
        self.tau_vis = tau_vis.clamp(0.0, 1.0);
    }

    #[inline]
    pub const fn band_mask(&self) -> EmfBandValidityMask {
        self.band_mask
    }

    /// Finalizes accumulated samples into canonical `([f32; 4], [f32; 4], [f32; 4], EmfBandValidityMask)`.
    ///
    /// Pass `optical_ref_scale > 0.0` to normalize multi-band reflectances `(UV, VIS, NIR, SWIR)`
    /// against a common physical peak reference across the spatial slice (preserving relative
    /// cross-band ratios such as NDVI `(NIR - Red) / (NIR + Red)` and UV floral guides!).
    pub fn finish(
        &self,
        optical_ref_scale: f64,
    ) -> ([f32; 4], [f32; 4], [f32; 4], EmfBandValidityMask) {
        let mut vis_bins = [0.0_f64; VIS_FIT_BINS];
        let mut vis_peak = 0.0_f64;
        for b in 0..VIS_FIT_BINS {
            if self.vis_weight_w[b] > 0.0 {
                vis_bins[b] = (self.vis_weighted_e[b] / self.vis_weight_w[b]).max(0.0);
                vis_peak = vis_peak.max(vis_bins[b]);
            }
        }

        let uv_mean = if self.uv_w > 0.0 {
            (self.uv_e / self.uv_w).max(0.0)
        } else {
            0.0
        };
        let nir_mean = if self.nir_w > 0.0 {
            (self.nir_e / self.nir_w).max(0.0)
        } else {
            0.0
        };
        let swir_mean = if self.swir_w > 0.0 {
            (self.swir_e / self.swir_w).max(0.0)
        } else {
            0.0
        };
        let shared_scale = if optical_ref_scale > 0.0 && optical_ref_scale.is_finite() {
            optical_ref_scale
        } else {
            vis_peak
                .max(uv_mean)
                .max(nir_mean)
                .max(swir_mean)
                .max(1.0e-12)
        };

        let e0_rgb = if self.band_mask.contains(EmfBandValidityMask::PAR_VISIBLE) {
            fit_jakob_hanika_vis_bins(&vis_bins, &self.vis_weight_w, shared_scale)
        } else {
            [0.0, 0.0, -4.0]
        };

        let uv_refl = if self.band_mask.contains(EmfBandValidityMask::UV_A) {
            (uv_mean / shared_scale).clamp(0.0, 1.0) as f32
        } else {
            0.0
        };
        let nir_refl = if self.band_mask.contains(EmfBandValidityMask::NIR_RED_EDGE) {
            (nir_mean / shared_scale).clamp(0.0, 1.0) as f32
        } else {
            0.0
        };
        let swir_refl = if self.band_mask.contains(EmfBandValidityMask::SWIR_HYDRATION) {
            (swir_mean / shared_scale).clamp(0.0, 1.0) as f32
        } else {
            0.0
        };
        let lwir_packed = if let Some((eps, dt)) = self.lwir_explicit {
            pack_lwir_emissivity_dt(eps, dt)
        } else if self.band_mask.contains(EmfBandValidityMask::LWIR_THERMAL) && self.lwir_w > 0.0 {
            let lwir_mean = (self.lwir_e / self.lwir_w).max(0.0);
            let dt =
                ((lwir_mean / shared_scale.max(1.0e-12)) * 28.0 - 4.0).clamp(-32.0, 95.0) as f32;
            pack_lwir_emissivity_dt(0.96, dt)
        } else {
            0.0
        };

        let (q_over_i, u_over_i) = if self.has_stokes && self.stokes_i > 1.0e-18 {
            let mut q = (self.stokes_q / self.stokes_i) as f32;
            let mut u = (self.stokes_u / self.stokes_i) as f32;
            let mag = (q * q + u * u).sqrt();
            if mag > 1.0 {
                q /= mag;
                u /= mag;
            }
            (q, u)
        } else {
            (0.0, 0.0)
        };

        let alpha_l = if self.rf_w > 0.0 {
            (self.rf_l_sum / self.rf_w).max(0.0) as f32
        } else {
            0.0
        };
        let alpha_c = if self.rf_w > 0.0 {
            (self.rf_c_sum / self.rf_w).max(0.0) as f32
        } else {
            0.0
        };

        (
            [e0_rgb[0], e0_rgb[1], e0_rgb[2], self.tau_vis],
            [uv_refl, nir_refl, swir_refl, lwir_packed],
            [q_over_i, u_over_i, alpha_l, alpha_c],
            self.band_mask,
        )
    }
}

fn solve_linear_3x3_f64(a: [[f64; 3]; 3], b: [f64; 3]) -> Option<[f64; 3]> {
    let det = a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
        - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
        + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]);
    if det.abs() < 1.0e-12 || !det.is_finite() {
        return None;
    }
    let inv = 1.0 / det;
    let d0 = b[0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
        - a[0][1] * (b[1] * a[2][2] - a[1][2] * b[2])
        + a[0][2] * (b[1] * a[2][1] - a[1][1] * b[2]);
    let d1 = a[0][0] * (b[1] * a[2][2] - a[1][2] * b[2])
        - b[0] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
        + a[0][2] * (a[1][0] * b[2] - b[1] * a[2][0]);
    let d2 = a[0][0] * (a[1][1] * b[2] - b[1] * a[2][1])
        - a[0][1] * (a[1][0] * b[2] - b[1] * a[2][0])
        + b[0] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]);
    Some([d0 * inv, d1 * inv, d2 * inv])
}

fn fit_jakob_hanika_vis_bins(
    vis_bins: &[f64; VIS_FIT_BINS],
    vis_weights: &[f64; VIS_FIT_BINS],
    ref_scale: f64,
) -> [f32; 3] {
    let mut ata = [[1.0e-4, 0.0, 0.0], [0.0, 1.0e-4, 0.0], [0.0, 0.0, 1.0e-4]];
    let mut atb = [0.0_f64; 3];
    let inv_scale = 1.0 / ref_scale.max(1.0e-12);

    for i in 0..VIS_FIT_BINS {
        let e = vis_bins[i];
        let w = if vis_weights[i] > 0.0 {
            0.35 + 1.65 * (e * inv_scale).clamp(0.0, 1.0)
        } else {
            0.08
        };
        let r = ((e * inv_scale) * 0.90 + 0.005).clamp(0.005, 0.995);
        let f_target = (2.0 * r - 1.0) / (2.0 * (r * (1.0 - r)).sqrt());
        let u = f64::from(normalize_wavelength(VIS_FIT_LAMBDAS[i]));
        let phi = [u * u, u, 1.0];
        for r_i in 0..3 {
            atb[r_i] += w * phi[r_i] * f_target;
            for c_i in 0..3 {
                ata[r_i][c_i] += w * phi[r_i] * phi[c_i];
            }
        }
    }

    match solve_linear_3x3_f64(ata, atb) {
        Some([c0, c1, c2]) => [c0 as f32, c1 as f32, c2 as f32],
        None => [0.0, 0.0, 0.0],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::texture_codec::transcode::{
        decode_compressed_image_to_rgba8, CompressedBlockFormat,
    };
    use crate::vegetation::leaf_biophysics::{
        LeafEconomicsProfile, LeafEmfSurfaceSpectrum, LeafOpticalBiophysicsParams,
    };

    fn make_biophysical_planes(w: u32, h: u32) -> (Vec<[f32; 4]>, Vec<[f32; 4]>, Vec<[f32; 4]>) {
        let n = (w * h) as usize;
        let mut e0 = Vec::with_capacity(n);
        let mut e1 = Vec::with_capacity(n);
        let mut e2 = Vec::with_capacity(n);
        let mut p = LeafOpticalBiophysicsParams::from_economics_and_turgor(
            &LeafEconomicsProfile::eucalyptus_sclerophyll(),
            1.2,
        );
        for y in 0..h {
            for x in 0..w {
                let u = x as f32 / (w.saturating_sub(1).max(1)) as f32;
                let v = y as f32 / (h.saturating_sub(1).max(1)) as f32;
                p.leaf_temp_offset_k = -2.0 + 14.0 * u;
                p.equivalent_water_cm = 0.004 + 0.025 * (1.0 - v);
                let spec = LeafEmfSurfaceSpectrum::synthesize(&p, 0.4 + 0.5 * v, 1.2 * u);
                e0.push(spec.e0_visible_basis);
                e1.push(spec.e1_bio_optical);
                e2.push(spec.e2_polarimetric_rf);
            }
        }
        (e0, e1, e2)
    }

    #[test]
    fn fail_closed_on_missing_bands_and_inferred_vis_only() {
        let (e0, e1, e2) = make_biophysical_planes(4, 4);
        let mut out = vec![0u8; 4 * 4 * 4];

        let vis_only =
            EmfSurfacePlanesView::new(4, 4, &e0, &e1, &e2, EmfBandValidityMask::VIS_ONLY);
        assert!(project_emf_planes_to_rgba8_into(
            &vis_only,
            &EmfObserverStandpoint::HumanPhotopicCie1931 {
                target_gamut: DisplayGamut::Srgb,
                exposure_ev: 0.0,
                illuminant_temp_k: 6504.0,
            },
            &mut out,
        )
        .is_ok());

        for non_vis in [
            EmfObserverStandpoint::PollinatorUvBlueGreen { exposure_ev: 0.0 },
            EmfObserverStandpoint::MultispectralNdviSwir,
            EmfObserverStandpoint::ThermalLwIrPlanck {
                ambient_kelvin: 295.0,
                min_k: 280.0,
                max_k: 340.0,
            },
            EmfObserverStandpoint::PolarimetricDoLpAoLp,
        ] {
            let err = project_emf_planes_to_rgba8_into(&vis_only, &non_vis, &mut out).unwrap_err();
            assert!(matches!(
                err,
                StandpointProjectionError::EpistemicAdmission(_)
            ));
        }

        // Having NIR without SWIR must still fail closed on MultispectralNdviSwir.
        let nir_no_swir = EmfSurfacePlanesView::new(
            4,
            4,
            &e0,
            &e1,
            &e2,
            EmfBandValidityMask::PAR_VISIBLE | EmfBandValidityMask::NIR_RED_EDGE,
        );
        assert!(matches!(
            project_emf_planes_to_rgba8_into(
                &nir_no_swir,
                &EmfObserverStandpoint::MultispectralNdviSwir,
                &mut out,
            ),
            Err(StandpointProjectionError::EpistemicAdmission(
                EpistemicBandViolation::MissingRequiredBands { .. }
            ))
        ));

        // InferredMetamericVisibleOnly must fail closed even with ALL_BIOPHYSICAL mask bits set.
        let forged_inferred =
            EmfSurfacePlanesView::new(4, 4, &e0, &e1, &e2, EmfBandValidityMask::ALL_BIOPHYSICAL)
                .with_epistemic_source_class(EmfEpistemicSourceClass::InferredMetamericVisibleOnly);
        assert!(matches!(
            project_emf_planes_to_rgba8_into(
                &forged_inferred,
                &EmfObserverStandpoint::ThermalLwIrPlanck {
                    ambient_kelvin: 295.0,
                    min_k: 280.0,
                    max_k: 340.0,
                },
                &mut out,
            ),
            Err(StandpointProjectionError::EpistemicAdmission(
                EpistemicBandViolation::NonVisibleBandDisallowedForInferredSource { .. }
            ))
        ));
    }

    #[test]
    fn all_seven_standpoints_gamuts_and_compressed_targets_work() {
        let (e0, e1, e2) = make_biophysical_planes(8, 8);
        let planes =
            EmfSurfacePlanesView::new(8, 8, &e0, &e1, &e2, EmfBandValidityMask::ALL_BIOPHYSICAL);
        let mut rgba_srgb = vec![0u8; 8 * 8 * 4];
        let mut rgba_p3 = vec![0u8; 8 * 8 * 4];
        let mut rgba_2020 = vec![0u8; 8 * 8 * 4];

        project_emf_planes_to_rgba8_into(
            &planes,
            &EmfObserverStandpoint::HumanPhotopicCie1931 {
                target_gamut: DisplayGamut::Srgb,
                exposure_ev: 0.5,
                illuminant_temp_k: 6504.0,
            },
            &mut rgba_srgb,
        )
        .unwrap();
        project_emf_planes_to_rgba8_into(
            &planes,
            &EmfObserverStandpoint::HumanPhotopicCie1931 {
                target_gamut: DisplayGamut::DisplayP3,
                exposure_ev: 0.5,
                illuminant_temp_k: 6504.0,
            },
            &mut rgba_p3,
        )
        .unwrap();
        project_emf_planes_to_rgba8_into(
            &planes,
            &EmfObserverStandpoint::HumanPhotopicCie1931 {
                target_gamut: DisplayGamut::Rec2020,
                exposure_ev: 0.5,
                illuminant_temp_k: 6504.0,
            },
            &mut rgba_2020,
        )
        .unwrap();
        assert_ne!(rgba_srgb, rgba_p3);
        assert_ne!(rgba_p3, rgba_2020);

        let mut rgba_mesopic = vec![0u8; 8 * 8 * 4];
        project_emf_planes_to_rgba8_into(
            &planes,
            &EmfObserverStandpoint::HumanMesopicPurkinje {
                scotopic_rod_weight: 0.85,
                exposure_ev: 0.0,
            },
            &mut rgba_mesopic,
        )
        .unwrap();
        assert_ne!(rgba_mesopic, rgba_srgb);

        let mut rgba_bee = vec![0u8; 8 * 8 * 4];
        project_emf_planes_to_rgba8_into(
            &planes,
            &EmfObserverStandpoint::PollinatorUvBlueGreen { exposure_ev: 0.5 },
            &mut rgba_bee,
        )
        .unwrap();
        assert_ne!(rgba_bee, rgba_srgb);

        let mut rgba_ndvi = vec![0u8; 8 * 8 * 4];
        project_emf_planes_to_rgba8_into(
            &planes,
            &EmfObserverStandpoint::MultispectralNdviSwir,
            &mut rgba_ndvi,
        )
        .unwrap();
        assert_ne!(rgba_ndvi[..4], [0, 0, 0, 0]);

        let mut rgba_lwir = vec![0u8; 8 * 8 * 4];
        project_emf_planes_to_rgba8_into(
            &planes,
            &EmfObserverStandpoint::ThermalLwIrPlanck {
                ambient_kelvin: 295.0,
                min_k: 285.0,
                max_k: 325.0,
            },
            &mut rgba_lwir,
        )
        .unwrap();
        assert_ne!(&rgba_lwir[..4], &rgba_lwir[28..32]);

        let mut rgba_pol = vec![0u8; 8 * 8 * 4];
        project_emf_planes_to_rgba8_into(
            &planes,
            &EmfObserverStandpoint::PolarimetricDoLpAoLp,
            &mut rgba_pol,
        )
        .unwrap();
        assert_ne!(&rgba_pol[..4], &rgba_pol[60 * 4..61 * 4]);

        // HeadlessEmfSensor writes 0 RGBA bytes even into empty slice.
        assert_eq!(
            required_standpoint_output_bytes(
                &EmfObserverStandpoint::HeadlessEmfSensor,
                StandpointCompressionTarget::Bc3RgbaUnorm,
                8,
                8,
            ),
            Some(0)
        );
        let written_headless = project_and_compress_standpoint_slice_into(
            &planes,
            &EmfObserverStandpoint::HeadlessEmfSensor,
            StandpointCompressionTarget::Bc3RgbaUnorm,
            &mut [],
        )
        .unwrap();
        assert_eq!(written_headless, 0);

        // Zero-heap project+compress directly to BC3 & ETC2 RGBA8 and roundtrip decode.
        let mut bc3 = vec![0u8; 4 * 16];
        let written_bc3 = project_and_compress_standpoint_slice_into(
            &planes,
            &EmfObserverStandpoint::ThermalLwIrPlanck {
                ambient_kelvin: 295.0,
                min_k: 285.0,
                max_k: 325.0,
            },
            StandpointCompressionTarget::Bc3RgbaUnorm,
            &mut bc3,
        )
        .unwrap();
        assert_eq!(written_bc3, 64);
        let mut dec_bc3 = vec![0u8; 8 * 8 * 4];
        decode_compressed_image_to_rgba8(&bc3, 8, 8, CompressedBlockFormat::Bc3Rgba, &mut dec_bc3)
            .unwrap();
        assert!(super::super::block_encode_simd::psnr_rgba8(&rgba_lwir, &dec_bc3) >= 34.0);

        let mut etc2 = vec![0u8; 4 * 16];
        let written_etc2 = project_and_compress_standpoint_slice_into(
            &planes,
            &EmfObserverStandpoint::MultispectralNdviSwir,
            StandpointCompressionTarget::Etc2Rgba8Unorm,
            &mut etc2,
        )
        .unwrap();
        assert_eq!(written_etc2, 64);
        let mut dec_etc2 = vec![0u8; 8 * 8 * 4];
        decode_compressed_image_to_rgba8(
            &etc2,
            8,
            8,
            CompressedBlockFormat::Etc2Rgba,
            &mut dec_etc2,
        )
        .unwrap();
        assert!(super::super::block_encode_simd::psnr_rgba8(&rgba_ndvi, &dec_etc2) >= 34.0);
    }

    #[test]
    fn spectral_plane_accumulator_retains_all_bands_without_cutoff() {
        let mut acc = EmfSpectralPlaneAccumulator::new();
        acc.accumulate_wavelength_sample(350.0, 0.45);
        acc.accumulate_wavelength_sample(650.0, 0.85);
        acc.accumulate_wavelength_sample(850.0, 0.90);
        acc.accumulate_wavelength_sample(1600.0, 0.25);
        acc.set_lwir_emissivity_dt(0.97, 8.5);
        acc.accumulate_stokes(10.0, 5.0, -3.0);

        let (e0, e1, e2, mask) = acc.finish(1.0);
        assert!(mask
            .contains(EmfBandValidityMask::ALL_BIOPHYSICAL ^ EmfBandValidityMask::RF_ATTENUATION));
        assert!(e1[0] > 0.35 && e1[1] > 0.75 && e1[2] < 0.35);
        let (eps, dt) = unpack_lwir_emissivity_dt(e1[3]);
        assert!((eps - 0.97).abs() < 1e-2 && (dt - 8.5).abs() < 0.1);
        assert!((e2[0] - 0.5).abs() < 1e-5 && (e2[1] + 0.3).abs() < 1e-5);

        let (e0_arr, e1_arr, e2_arr) = ([e0], [e1], [e2]);
        let view = EmfSurfacePlanesView::new(1, 1, &e0_arr, &e1_arr, &e2_arr, mask);
        let mut vis_rgba = [0u8; 4];
        project_emf_planes_to_rgba8_into(
            &view,
            &EmfObserverStandpoint::HumanPhotopicCie1931 {
                target_gamut: DisplayGamut::Srgb,
                exposure_ev: 0.0,
                illuminant_temp_k: 6504.0,
            },
            &mut vis_rgba,
        )
        .unwrap();
        assert!(
            vis_rgba[0] > vis_rgba[2],
            "650nm visible peak must read redder than blue: {vis_rgba:?}"
        );
    }
}
