//! Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.
//!
//! WP-SOTA-16: Fauna Sensorium & Assistive Cross-Spectrum Observer Lenses (`ObserverLensMode`
//! 0..=5), frozen 64-byte `ObserverLensUniform` ABI (arbitrary Hz without 380-780 nm clamping),
//! and deterministic CPU reference transfers.

use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};

pub const LENS_FLAG_CVD_OKABE_ITO: u32 = 1 << 0;
pub const LENS_FLAG_PRESERVE_RADIOMETRIC_SCALE: u32 = 1 << 1;
pub const LENS_FLAG_SHOW_POLARIZATION_ANGLE: u32 = 1 << 2;
pub const LENS_KNOWN_FLAGS: u32 = LENS_FLAG_CVD_OKABE_ITO
    | LENS_FLAG_PRESERVE_RADIOMETRIC_SCALE
    | LENS_FLAG_SHOW_POLARIZATION_ANGLE;

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ObserverLensMode {
    HumanPhotopic = 0,
    PollinatorAvianUv = 1,
    ThermalLwir = 2,
    StokesPolarization = 3,
    GeomagneticInclination = 4,
    AssistiveCrossSpectrum = 5,
}

impl ObserverLensMode {
    #[inline]
    pub const fn from_u32(raw: u32) -> Option<Self> {
        match raw {
            0 => Some(Self::HumanPhotopic),
            1 => Some(Self::PollinatorAvianUv),
            2 => Some(Self::ThermalLwir),
            3 => Some(Self::StokesPolarization),
            4 => Some(Self::GeomagneticInclination),
            5 => Some(Self::AssistiveCrossSpectrum),
            _ => None,
        }
    }

    pub const ALL: [Self; 6] = [
        Self::HumanPhotopic,
        Self::PollinatorAvianUv,
        Self::ThermalLwir,
        Self::StokesPolarization,
        Self::GeomagneticInclination,
        Self::AssistiveCrossSpectrum,
    ];
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ObserverLensError {
    UnknownMode(u32),
    UnknownFlags(u32),
    NonFiniteField,
    InvalidFrequencyBand,
    InvalidTemperatureRange,
    NonPositiveGainOrExposure,
    InvalidStokesDisplayParams,
}

/// Frozen 64-byte GPU uniform; frequency bounds admit arbitrary non-negative Hz without clamping.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct ObserverLensUniform {
    pub mode: u32,
    pub flags: u32,
    pub target_band_min_hz: f32,
    pub target_band_max_hz: f32,
    pub temp_min_k: f32,
    pub temp_max_k: f32,
    pub uv_sensitivity_gain: f32,
    pub exposure_scale: f32,
    pub geomagnetic_field_ut: [f32; 4],
    pub stokes_display_params: [f32; 4],
}

const _: [(); 64] = [(); core::mem::size_of::<ObserverLensUniform>()];
const _: [(); 16] = [(); core::mem::align_of::<ObserverLensUniform>()];

impl ObserverLensUniform {
    pub fn for_mode(mode: ObserverLensMode) -> Self {
        let (min_hz, max_hz, flags) = match mode {
            ObserverLensMode::HumanPhotopic => (
                3.843_493e14,
                7.889_275e14,
                LENS_FLAG_PRESERVE_RADIOMETRIC_SCALE,
            ),
            ObserverLensMode::PollinatorAvianUv => (
                7.494_811e14,
                9.993_082e14,
                LENS_FLAG_PRESERVE_RADIOMETRIC_SCALE,
            ),
            ObserverLensMode::ThermalLwir => (
                2.141_375e13,
                3.747_406e13,
                LENS_FLAG_PRESERVE_RADIOMETRIC_SCALE,
            ),
            ObserverLensMode::StokesPolarization => (
                3.843_493e14,
                9.993_082e14,
                LENS_FLAG_SHOW_POLARIZATION_ANGLE,
            ),
            ObserverLensMode::GeomagneticInclination => (0.0, 100.0, 0),
            ObserverLensMode::AssistiveCrossSpectrum => (20.0, 2.4e9, LENS_FLAG_CVD_OKABE_ITO),
        };
        Self {
            mode: mode as u32,
            flags,
            target_band_min_hz: min_hz,
            target_band_max_hz: max_hz,
            temp_min_k: 270.0,
            temp_max_k: 350.0,
            uv_sensitivity_gain: 1.6,
            exposure_scale: 1.0,
            geomagnetic_field_ut: [22.0, -53.0, 4.0, -1.15],
            stokes_display_params: [1.0, 0.85, 1.0, 0.0],
        }
    }

    pub fn validate(&self) -> Result<ObserverLensMode, ObserverLensError> {
        let mode = ObserverLensMode::from_u32(self.mode)
            .ok_or(ObserverLensError::UnknownMode(self.mode))?;
        if (self.flags & !LENS_KNOWN_FLAGS) != 0 {
            return Err(ObserverLensError::UnknownFlags(
                self.flags & !LENS_KNOWN_FLAGS,
            ));
        }
        let finite = self.target_band_min_hz.is_finite()
            && self.target_band_max_hz.is_finite()
            && self.temp_min_k.is_finite()
            && self.temp_max_k.is_finite()
            && self.uv_sensitivity_gain.is_finite()
            && self.exposure_scale.is_finite()
            && self.geomagnetic_field_ut.iter().all(|v| v.is_finite())
            && self.stokes_display_params.iter().all(|v| v.is_finite());
        if !finite {
            return Err(ObserverLensError::NonFiniteField);
        }
        if self.target_band_min_hz < 0.0 || self.target_band_max_hz <= self.target_band_min_hz {
            return Err(ObserverLensError::InvalidFrequencyBand);
        }
        if self.temp_min_k <= 0.0 || self.temp_max_k <= self.temp_min_k {
            return Err(ObserverLensError::InvalidTemperatureRange);
        }
        if self.uv_sensitivity_gain <= 0.0 || self.exposure_scale <= 0.0 {
            return Err(ObserverLensError::NonPositiveGainOrExposure);
        }
        if self.stokes_display_params[0] <= 0.0
            || !(0.0..=1.0).contains(&self.stokes_display_params[1])
            || self.stokes_display_params[2] < 0.0
            || !(0.0..=1.0).contains(&self.stokes_display_params[3])
        {
            return Err(ObserverLensError::InvalidStokesDisplayParams);
        }
        Ok(mode)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ObserverSampleInput {
    pub linear_rgb: [f32; 3],
    pub uv_300_400_nm: f32,
    pub temperature_k: f32,
    pub lwir_emissivity: f32,
    pub stokes: [f32; 4],
    pub magnetic_vec_ut: [f32; 3],
    pub aux_band_intensity: f32,
}

fn eval_ramp(stops: &[[f32; 3]], t_in: f32) -> [f32; 3] {
    let t = if t_in.is_finite() {
        t_in.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let scaled = t * ((stops.len() - 1) as f32);
    let idx = (scaled.floor() as usize).min(stops.len() - 2);
    let f = scaled - (idx as f32);
    let (a, b) = (stops[idx], stops[idx + 1]);
    [
        a[0] + (b[0] - a[0]) * f,
        a[1] + (b[1] - a[1]) * f,
        a[2] + (b[2] - a[2]) * f,
    ]
}

/// Colorblind-safe Okabe-Ito 8-stop palette in linear RGB for `t in [0, 1]`.
pub fn okabe_ito_ramp(t_in: f32) -> [f32; 3] {
    const STOPS: [[f32; 3]; 8] = [
        [0.015, 0.015, 0.025],
        [0.000, 0.165, 0.445],
        [0.095, 0.480, 0.780],
        [0.000, 0.340, 0.175],
        [0.620, 0.215, 0.410],
        [0.680, 0.115, 0.000],
        [0.780, 0.345, 0.000],
        [0.880, 0.780, 0.065],
    ];
    eval_ramp(&STOPS, t_in)
}

/// Monotonically brightening radiometric ironbow ramp in linear RGB for LWIR `t in [0, 1]`.
pub fn ironbow_lwir_ramp(t_in: f32) -> [f32; 3] {
    const STOPS: [[f32; 3]; 5] = [
        [0.020, 0.010, 0.085],
        [0.320, 0.045, 0.360],
        [0.720, 0.140, 0.180],
        [0.950, 0.480, 0.040],
        [1.000, 0.960, 0.780],
    ];
    eval_ramp(&STOPS, t_in)
}

/// Linear `DoLP = sqrt(S1^2+S2^2)/max(S0, 1e-6)` clamped `[0,1]` and `AoLP = 0.5*atan2(S2, S1)`.
#[inline]
pub fn compute_stokes_dolp_aolp(stokes: [f32; 4]) -> (f32, f32) {
    if !stokes.iter().all(|v| v.is_finite()) || stokes[0] <= 1.0e-6 {
        return (0.0, 0.0);
    }
    let lin_pol = (stokes[1] * stokes[1] + stokes[2] * stokes[2]).sqrt();
    (
        (lin_pol / stokes[0].max(1.0e-6)).clamp(0.0, 1.0),
        0.5 * stokes[2].atan2(stokes[1]),
    )
}

/// Total Degree of Polarization `DoP = sqrt(S1^2+S2^2+S3^2)/max(S0, 1e-6)` clamped `[0,1]`.
#[inline]
pub fn compute_stokes_dop(stokes: [f32; 4]) -> f32 {
    if !stokes.iter().all(|v| v.is_finite()) || stokes[0] <= 1.0e-6 {
        return 0.0;
    }
    let pol = (stokes[1] * stokes[1] + stokes[2] * stokes[2] + stokes[3] * stokes[3]).sqrt();
    (pol / stokes[0].max(1.0e-6)).clamp(0.0, 1.0)
}

pub fn evaluate_observer_lens(
    uniform: &ObserverLensUniform,
    sample: &ObserverSampleInput,
) -> Result<[f32; 3], ObserverLensError> {
    let mode = uniform.validate()?;
    let pos = |v: f32| if v.is_finite() { v.max(0.0) } else { 0.0 };
    let exp = uniform.exposure_scale;

    let raw = match mode {
        ObserverLensMode::HumanPhotopic => [
            pos(sample.linear_rgb[0]) * exp,
            pos(sample.linear_rgb[1]) * exp,
            pos(sample.linear_rgb[2]) * exp,
        ],
        ObserverLensMode::PollinatorAvianUv => {
            let uv = pos(sample.uv_300_400_nm) * uniform.uv_sensitivity_gain;
            let (g, b) = (pos(sample.linear_rgb[1]), pos(sample.linear_rgb[2]));
            [
                uv * 1.15 * exp,
                (0.45 * g + 0.15 * b) * exp,
                (0.55 * b + 0.65 * uv) * exp,
            ]
        }
        ObserverLensMode::ThermalLwir => {
            let eps = if sample.lwir_emissivity.is_finite() {
                sample.lwir_emissivity.clamp(0.0, 1.0)
            } else {
                0.0
            };
            let temp_k = if sample.temperature_k.is_finite() {
                sample.temperature_k.max(1.0)
            } else {
                uniform.temp_min_k
            };
            let (m0, m1) = (
                (uniform.temp_min_k / 300.0).powi(4),
                (uniform.temp_max_k / 300.0).powi(4),
            );
            let t = ((eps * (temp_k / 300.0).powi(4) - m0) / (m1 - m0).max(1.0e-5)).clamp(0.0, 1.0);
            let c = ironbow_lwir_ramp(t);
            [c[0] * exp, c[1] * exp, c[2] * exp]
        }
        ObserverLensMode::StokesPolarization => {
            let (dolp, aolp) = compute_stokes_dolp_aolp(sample.stokes);
            let amp = (dolp * uniform.stokes_display_params[0]).clamp(0.0, 1.5);
            let cw = if (uniform.flags & LENS_FLAG_SHOW_POLARIZATION_ANGLE) != 0 {
                uniform.stokes_display_params[1]
            } else {
                0.0
            };
            let (c2, s2) = ((2.0 * aolp).cos(), (2.0 * aolp).sin());
            let hue = [0.5 + 0.5 * c2, 0.5 + 0.5 * s2, 0.5 - 0.5 * c2];
            [
                amp * ((1.0 - cw) + cw * hue[0]) * exp,
                amp * ((1.0 - cw) + cw * hue[1]) * exp,
                amp * ((1.0 - cw) + cw * hue[2]) * exp,
            ]
        }
        ObserverLensMode::GeomagneticInclination => {
            let b = sample
                .magnetic_vec_ut
                .map(|v| if v.is_finite() { v } else { 0.0 });
            let horiz = (b[0] * b[0] + b[2] * b[2]).sqrt();
            let mag = (b[0] * b[0] + b[1] * b[1] + b[2] * b[2]).sqrt();
            let align = (b[1].atan2(horiz.max(1.0e-6)) - uniform.geomagnetic_field_ut[3])
                .cos()
                .clamp(0.0, 1.0);
            let s = (mag / 50.0).clamp(0.0, 2.0);
            [
                (0.04 + 0.14 * (1.0 - align)) * exp,
                (0.18 + 0.72 * align * s) * exp,
                (0.25 + 0.55 * (1.0 - align) * s) * exp,
            ]
        }
        ObserverLensMode::AssistiveCrossSpectrum => {
            let c = okabe_ito_ramp(sample.aux_band_intensity);
            [c[0] * exp, c[1] * exp, c[2] * exp]
        }
    };
    Ok(raw.map(pos))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn luma(rgb: [f32; 3]) -> f32 {
        0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
    }

    fn l1_diff(a: [f32; 3], b: [f32; 3]) -> f32 {
        ((a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs()) / 3.0
    }

    #[test]
    fn uniform_abi_and_arbitrary_hz_validation_without_visible_clamping() {
        assert_eq!(core::mem::size_of::<ObserverLensUniform>(), 64);
        assert_eq!(core::mem::align_of::<ObserverLensUniform>(), 16);
        for (lo, hi) in [
            (0.0, 100.0),
            (20.0, 20_000.0),
            (2.4e9, 2.5e9),
            (2.14e13, 3.75e13),
            (7.5e14, 1.0e15),
            (3.0e16, 3.0e18),
        ] {
            let mut u = ObserverLensUniform::for_mode(ObserverLensMode::AssistiveCrossSpectrum);
            u.target_band_min_hz = lo;
            u.target_band_max_hz = hi;
            assert_eq!(u.validate(), Ok(ObserverLensMode::AssistiveCrossSpectrum));
            assert_eq!((u.target_band_min_hz, u.target_band_max_hz), (lo, hi));
        }
        let mut bad = ObserverLensUniform::for_mode(ObserverLensMode::HumanPhotopic);
        bad.mode = 99;
        assert_eq!(bad.validate(), Err(ObserverLensError::UnknownMode(99)));
        bad = ObserverLensUniform::for_mode(ObserverLensMode::AssistiveCrossSpectrum);
        bad.target_band_min_hz = 500.0;
        bad.target_band_max_hz = 500.0;
        assert_eq!(bad.validate(), Err(ObserverLensError::InvalidFrequencyBand));
        bad = ObserverLensUniform::for_mode(ObserverLensMode::ThermalLwir);
        bad.temp_max_k = f32::NAN;
        assert_eq!(bad.validate(), Err(ObserverLensError::NonFiniteField));
    }

    #[test]
    fn fauna_sensorium_probe_quantitative_separation_and_physical_contrasts() {
        let base = ObserverSampleInput {
            linear_rgb: [0.35, 0.42, 0.28],
            uv_300_400_nm: 0.55,
            temperature_k: 320.0,
            lwir_emissivity: 0.94,
            stokes: [1.0, 0.45, 0.25, 0.0],
            magnetic_vec_ut: [22.0, -52.0, 6.0],
            aux_band_intensity: 0.78,
        };
        let outs: Vec<[f32; 3]> = ObserverLensMode::ALL
            .iter()
            .map(|&m| evaluate_observer_lens(&ObserverLensUniform::for_mode(m), &base).unwrap())
            .collect();
        for i in 0..outs.len() {
            assert!(outs[i].iter().all(|v| v.is_finite() && *v >= 0.0));
            for j in (i + 1)..outs.len() {
                assert!(l1_diff(outs[i], outs[j]) >= 0.08);
            }
        }

        let uv_u = ObserverLensUniform::for_mode(ObserverLensMode::PollinatorAvianUv);
        let uv_petal = ObserverSampleInput {
            linear_rgb: [0.65, 0.60, 0.45],
            uv_300_400_nm: 0.80,
            ..base
        };
        let white_ctrl = ObserverSampleInput {
            linear_rgb: [0.70, 0.70, 0.70],
            uv_300_400_nm: 0.05,
            ..base
        };
        assert!(
            luma(evaluate_observer_lens(&uv_u, &uv_petal).unwrap())
                >= 1.3 * luma(evaluate_observer_lens(&uv_u, &white_ctrl).unwrap())
        );

        let lwir_u = ObserverLensUniform::for_mode(ObserverLensMode::ThermalLwir);
        let black = ObserverSampleInput {
            temperature_k: 335.0,
            lwir_emissivity: 0.94,
            ..base
        };
        let white = ObserverSampleInput {
            temperature_k: 308.0,
            lwir_emissivity: 0.93,
            ..base
        };
        assert!(
            luma(evaluate_observer_lens(&lwir_u, &black).unwrap())
                >= 1.25 * luma(evaluate_observer_lens(&lwir_u, &white).unwrap())
        );

        let stokes_u = ObserverLensUniform::for_mode(ObserverLensMode::StokesPolarization);
        let water = ObserverSampleInput {
            stokes: [1.0, 0.92, 0.0, 0.0],
            ..base
        };
        let floor = ObserverSampleInput {
            stokes: [1.0, 0.05, 0.01, 0.0],
            ..base
        };
        assert!(
            compute_stokes_dolp_aolp(water.stokes).0
                >= 2.0 * compute_stokes_dolp_aolp(floor.stokes).0
        );
        assert_eq!(compute_stokes_dolp_aolp([1.0, 0.0, 0.0, 0.8]).0, 0.0);
        assert!((compute_stokes_dop([1.0, 0.0, 0.0, 0.8]) - 0.8).abs() < 1.0e-6);
        assert!(
            luma(evaluate_observer_lens(&stokes_u, &water).unwrap())
                >= 2.0 * luma(evaluate_observer_lens(&stokes_u, &floor).unwrap())
        );

        let edge = ObserverSampleInput {
            linear_rgb: [0.0; 3],
            uv_300_400_nm: 0.0,
            temperature_k: 270.0,
            lwir_emissivity: 0.0,
            stokes: [0.0; 4],
            magnetic_vec_ut: [0.0; 3],
            aux_band_intensity: 0.0,
        };
        for m in ObserverLensMode::ALL {
            assert!(
                evaluate_observer_lens(&ObserverLensUniform::for_mode(m), &edge)
                    .unwrap()
                    .iter()
                    .all(|v| v.is_finite())
            );
        }
    }
}
