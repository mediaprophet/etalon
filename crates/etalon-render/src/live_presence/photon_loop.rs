//! Causal `< 30 ms` `.emf` screen-light challenge ("Live Photon Loop").
//!
//! Copyright (c) 2026 Timothy Charles Holborn — CC BY-NC-ND 4.0.

use serde::{Deserialize, Serialize};

use crate::anchor_vision::{emf_opponent_decode_cell, EmfCellRecord64, OpponentDecodeParams};

pub const PHOTON_SEQUENCE_LEN: usize = 16;
pub const DEFAULT_MAX_CAUSAL_LATENCY_MS: f32 = 30.0;
pub const DEEPFAKE_INFERENCE_LAG_THRESHOLD_MS: f32 = 50.0;
pub const MIN_PHOTON_CORRELATION: f32 = 0.85;
pub const MIN_SUBSURFACE_HEMOGLOBIN_RATIO: f32 = 0.12;
pub const MAX_SUBSURFACE_HEMOGLOBIN_RATIO: f32 = 0.88;
pub const MIN_CORNEAL_STOKES_I: f32 = 0.05;
pub const MIN_CORNEAL_DOLP: f32 = 0.03;
pub const MIN_CORNEAL_STOKES_V_RATIO: f32 = 0.005;
pub const MAX_CORNEAL_DOP: f32 = 0.985;

const MIN_SEQUENCE_ENERGY: f64 = 1.0e-6;

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PhotonChallengeNonce {
    pub nonce: [u8; 16],
    pub issued_at_us: u64,
    pub max_causal_latency_ms: f32,
    pub border_opponent_lb_sequence: [f32; PHOTON_SEQUENCE_LEN],
}

impl Default for PhotonChallengeNonce {
    fn default() -> Self {
        Self::new([0u8; 16], 0)
    }
}

impl PhotonChallengeNonce {
    pub fn new(nonce: [u8; 16], issued_at_us: u64) -> Self {
        Self {
            nonce,
            issued_at_us,
            max_causal_latency_ms: DEFAULT_MAX_CAUSAL_LATENCY_MS,
            border_opponent_lb_sequence: derive_border_lb_sequence(&nonce, issued_at_us),
        }
    }

    pub fn with_sequence(
        nonce: [u8; 16],
        issued_at_us: u64,
        border_opponent_lb_sequence: [f32; PHOTON_SEQUENCE_LEN],
    ) -> Self {
        Self {
            nonce,
            issued_at_us,
            max_causal_latency_ms: DEFAULT_MAX_CAUSAL_LATENCY_MS,
            border_opponent_lb_sequence,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PhotonLoopObservation {
    pub captured_at_us: u64,
    pub corneal_stokes_glint: [f32; 4],
    pub subsurface_hemoglobin_ratio: f32,
    pub observed_lb_sequence: [f32; PHOTON_SEQUENCE_LEN],
    pub hardware_sensor_attested: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PhotonLoopThresholds {
    pub max_causal_latency_ms: f32,
    pub deepfake_lag_ms: f32,
    pub min_sequence_correlation: f32,
    pub min_subsurface_hemoglobin_ratio: f32,
    pub max_subsurface_hemoglobin_ratio: f32,
    pub min_corneal_stokes_i: f32,
    pub min_corneal_dolp: f32,
    pub min_corneal_stokes_v_ratio: f32,
    pub max_corneal_dop: f32,
}

impl Default for PhotonLoopThresholds {
    fn default() -> Self {
        Self {
            max_causal_latency_ms: DEFAULT_MAX_CAUSAL_LATENCY_MS,
            deepfake_lag_ms: DEEPFAKE_INFERENCE_LAG_THRESHOLD_MS,
            min_sequence_correlation: MIN_PHOTON_CORRELATION,
            min_subsurface_hemoglobin_ratio: MIN_SUBSURFACE_HEMOGLOBIN_RATIO,
            max_subsurface_hemoglobin_ratio: MAX_SUBSURFACE_HEMOGLOBIN_RATIO,
            min_corneal_stokes_i: MIN_CORNEAL_STOKES_I,
            min_corneal_dolp: MIN_CORNEAL_DOLP,
            min_corneal_stokes_v_ratio: MIN_CORNEAL_STOKES_V_RATIO,
            max_corneal_dop: MAX_CORNEAL_DOP,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum PhotonLoopRejectionReason {
    NonFiniteSignal,
    InvalidChallengeParameters,
    UnattestedCameraSensor,
    NonCausalTimestamp,
    SyntheticInferenceLagExceeded,
    CausalLatencyExceeded,
    FlatOrStaticResponse,
    InsufficientSequenceCorrelation,
    SubsurfaceScatteringOutOfBounds,
    InvalidCornealStokesVector,
    FlatScreenReplayDetected,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PhotonLoopVerdict {
    pub passed: bool,
    pub causal_latency_ms: f32,
    pub sequence_ncc: f32,
    pub corneal_dolp: f32,
    pub corneal_circular_pol_ratio: f32,
    pub subsurface_hemoglobin_ratio: f32,
    pub hardware_sensor_attested: bool,
    pub rejection_reason: Option<PhotonLoopRejectionReason>,
}

impl PhotonLoopVerdict {
    #[inline]
    pub const fn is_live_verified(&self) -> bool {
        self.passed && self.rejection_reason.is_none()
    }
}

#[inline]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Derive a zero-mean CMYK-safe Opponent `L*b*` border modulation sequence from `(nonce, issued_at_us)`.
pub fn derive_border_lb_sequence(
    nonce: &[u8; 16],
    issued_at_us: u64,
) -> [f32; PHOTON_SEQUENCE_LEN] {
    let lo = u64::from_le_bytes([
        nonce[0], nonce[1], nonce[2], nonce[3], nonce[4], nonce[5], nonce[6], nonce[7],
    ]);
    let hi = u64::from_le_bytes([
        nonce[8], nonce[9], nonce[10], nonce[11], nonce[12], nonce[13], nonce[14], nonce[15],
    ]);
    let mut state = lo ^ hi.rotate_left(17) ^ issued_at_us.wrapping_mul(0xD6E8_FEB8_6659_FD93);
    if state == 0 {
        state = 0x4242_A5A5_1357_2468;
    }

    let mut seq = [0.0f32; PHOTON_SEQUENCE_LEN];
    let mut sum = 0.0f32;
    for slot in &mut seq {
        let r = splitmix64(&mut state);
        let unit = ((r >> 11) as f64) / ((1u64 << 53) as f64);
        let val = ((unit * 2.0 - 1.0) * 0.18) as f32;
        *slot = val;
        sum += val;
    }
    let mean = sum / (PHOTON_SEQUENCE_LEN as f32);
    let mut energy = 0.0f32;
    for slot in &mut seq {
        *slot -= mean;
        energy += (*slot) * (*slot);
    }
    if energy < 0.02 {
        for (idx, slot) in seq.iter_mut().enumerate() {
            let sign = if idx % 2 == 0 { 1.0 } else { -1.0 };
            *slot = sign * 0.12;
        }
    }
    seq
}

#[inline]
fn lab_inv_f(t: f32) -> f32 {
    if t > 0.206_896_55 {
        t * t * t
    } else {
        (t - 0.137_931_03) / 7.787_037
    }
}

/// Project a `PhotonChallengeNonce` sequence into 16 `EmfCellRecord64` screen-border emitter cells.
pub fn synthesize_border_emf_challenge_cells(
    challenge: &PhotonChallengeNonce,
) -> [EmfCellRecord64; PHOTON_SEQUENCE_LEN] {
    let mut cells = [EmfCellRecord64::default(); PHOTON_SEQUENCE_LEN];
    let wp = [0.95047_f32, 1.0_f32, 1.08883_f32];
    let fy = (65.0_f32 + 16.0_f32) / 116.0_f32;
    for (idx, &lb) in challenge.border_opponent_lb_sequence.iter().enumerate() {
        let clamped = if lb.is_finite() {
            lb.clamp(-0.35, 0.35)
        } else {
            0.0
        };
        let b_star = clamped * 128.0;
        let fz = (fy - b_star / 200.0).max(0.05);
        let x = wp[0] * lab_inv_f(fy);
        let y = wp[1] * lab_inv_f(fy);
        let z = wp[2] * lab_inv_f(fz);
        let r = (3.240_454_2 * x - 1.537_138_5 * y - 0.498_531_4 * z).max(0.0);
        let g = (-0.969_266 * x + 1.876_010_8 * y + 0.041_556 * z).max(0.0);
        let b = (0.055_643_4 * x - 0.204_025_9 * y + 1.057_225_2 * z).max(0.0);

        let mut cell = EmfCellRecord64::default();
        cell.e_field = [r, g, b];
        cell.poynting_flux = y;
        cell.wavelength_nm = 0.0;
        cell.refractive_n = 1.38;
        cell.spectral_sigma = clamped;
        cell.confidence_alpha = 1.0;
        cells[idx] = cell;
    }
    cells
}

/// Extract a `PhotonLoopObservation` from a corneal `EmfCellRecord64` and 16 facial ROI cells.
pub fn observation_from_emf_cells(
    captured_at_us: u64,
    corneal_cell: &EmfCellRecord64,
    facial_roi_cells: &[EmfCellRecord64; PHOTON_SEQUENCE_LEN],
    subsurface_hemoglobin_ratio: f32,
    hardware_sensor_attested: bool,
) -> PhotonLoopObservation {
    let params = OpponentDecodeParams::default();
    let mut observed_lb_sequence = [0.0f32; PHOTON_SEQUENCE_LEN];
    for (idx, cell) in facial_roi_cells.iter().enumerate() {
        let (_out_cell, lb_out) = emf_opponent_decode_cell(cell, &params);
        observed_lb_sequence[idx] = lb_out[1];
    }
    PhotonLoopObservation {
        captured_at_us,
        corneal_stokes_glint: [
            corneal_cell.poynting_flux,
            corneal_cell.stokes_q,
            corneal_cell.stokes_u,
            corneal_cell.stokes_v,
        ],
        subsurface_hemoglobin_ratio,
        observed_lb_sequence,
        hardware_sensor_attested,
    }
}

fn zero_mean_ncc(
    expected: &[f32; PHOTON_SEQUENCE_LEN],
    observed: &[f32; PHOTON_SEQUENCE_LEN],
) -> Result<f32, PhotonLoopRejectionReason> {
    let mut mean_x = 0.0f64;
    let mut mean_y = 0.0f64;
    for i in 0..PHOTON_SEQUENCE_LEN {
        mean_x += expected[i] as f64;
        mean_y += observed[i] as f64;
    }
    mean_x /= PHOTON_SEQUENCE_LEN as f64;
    mean_y /= PHOTON_SEQUENCE_LEN as f64;

    let mut num = 0.0f64;
    let mut var_x = 0.0f64;
    let mut var_y = 0.0f64;
    for i in 0..PHOTON_SEQUENCE_LEN {
        let dx = (expected[i] as f64) - mean_x;
        let dy = (observed[i] as f64) - mean_y;
        num += dx * dy;
        var_x += dx * dx;
        var_y += dy * dy;
    }
    if var_x <= MIN_SEQUENCE_ENERGY {
        return Err(PhotonLoopRejectionReason::InvalidChallengeParameters);
    }
    if var_y <= MIN_SEQUENCE_ENERGY {
        return Err(PhotonLoopRejectionReason::FlatOrStaticResponse);
    }
    let denom = (var_x * var_y).sqrt();
    if denom <= 0.0 || !denom.is_finite() {
        return Err(PhotonLoopRejectionReason::FlatOrStaticResponse);
    }
    Ok((num / denom).clamp(-1.0, 1.0) as f32)
}

fn evaluate_corneal_stokes(
    stokes: [f32; 4],
    thresholds: &PhotonLoopThresholds,
) -> Result<(f32, f32), PhotonLoopRejectionReason> {
    let i = stokes[0] as f64;
    let q = stokes[1] as f64;
    let u = stokes[2] as f64;
    let v = stokes[3] as f64;

    if i <= 0.0 || i < thresholds.min_corneal_stokes_i as f64 {
        return Err(PhotonLoopRejectionReason::InvalidCornealStokesVector);
    }
    let pol_lin = (q * q + u * u).sqrt();
    let pol_tot = (q * q + u * u + v * v).sqrt();
    let dolp = (pol_lin / i) as f32;
    let dop = (pol_tot / i) as f32;
    let circ_ratio = (v.abs() / i) as f32;

    if dop > 1.001 {
        return Err(PhotonLoopRejectionReason::InvalidCornealStokesVector);
    }
    if dolp < thresholds.min_corneal_dolp
        || circ_ratio < thresholds.min_corneal_stokes_v_ratio
        || dop > thresholds.max_corneal_dop
    {
        return Err(PhotonLoopRejectionReason::FlatScreenReplayDetected);
    }
    Ok((dolp, circ_ratio))
}

fn all_finite(
    nonce: &PhotonChallengeNonce,
    obs: &PhotonLoopObservation,
    thr: &PhotonLoopThresholds,
) -> bool {
    nonce.max_causal_latency_ms.is_finite()
        && nonce
            .border_opponent_lb_sequence
            .iter()
            .all(|v| v.is_finite())
        && obs.corneal_stokes_glint.iter().all(|v| v.is_finite())
        && obs.subsurface_hemoglobin_ratio.is_finite()
        && obs.observed_lb_sequence.iter().all(|v| v.is_finite())
        && thr.max_causal_latency_ms.is_finite()
        && thr.deepfake_lag_ms.is_finite()
        && thr.min_sequence_correlation.is_finite()
        && thr.min_subsurface_hemoglobin_ratio.is_finite()
        && thr.max_subsurface_hemoglobin_ratio.is_finite()
        && thr.min_corneal_stokes_i.is_finite()
        && thr.min_corneal_dolp.is_finite()
        && thr.min_corneal_stokes_v_ratio.is_finite()
        && thr.max_corneal_dop.is_finite()
}

pub fn verify_photon_loop_challenge(
    nonce: &PhotonChallengeNonce,
    observation: &PhotonLoopObservation,
) -> PhotonLoopVerdict {
    verify_photon_loop_challenge_with_thresholds(
        nonce,
        observation,
        &PhotonLoopThresholds::default(),
    )
}

pub fn verify_photon_loop_challenge_with_thresholds(
    nonce: &PhotonChallengeNonce,
    observation: &PhotonLoopObservation,
    thresholds: &PhotonLoopThresholds,
) -> PhotonLoopVerdict {
    let fail = |causal_latency_ms: f32,
                sequence_ncc: f32,
                corneal_dolp: f32,
                corneal_circular_pol_ratio: f32,
                reason: PhotonLoopRejectionReason| PhotonLoopVerdict {
        passed: false,
        causal_latency_ms,
        sequence_ncc,
        corneal_dolp,
        corneal_circular_pol_ratio,
        subsurface_hemoglobin_ratio: observation.subsurface_hemoglobin_ratio,
        hardware_sensor_attested: observation.hardware_sensor_attested,
        rejection_reason: Some(reason),
    };

    if !all_finite(nonce, observation, thresholds) {
        return fail(
            f32::INFINITY,
            0.0,
            0.0,
            0.0,
            PhotonLoopRejectionReason::NonFiniteSignal,
        );
    }

    if nonce.max_causal_latency_ms <= 0.0
        || thresholds.max_causal_latency_ms <= 0.0
        || thresholds.min_sequence_correlation <= 0.0
        || thresholds.min_sequence_correlation > 1.0
    {
        return fail(
            0.0,
            0.0,
            0.0,
            0.0,
            PhotonLoopRejectionReason::InvalidChallengeParameters,
        );
    }

    let (causal_latency_ms, causal_order_ok) = if observation.captured_at_us < nonce.issued_at_us {
        let neg = -(((nonce.issued_at_us - observation.captured_at_us) as f64 / 1000.0) as f32);
        (neg, false)
    } else {
        let pos = ((observation.captured_at_us - nonce.issued_at_us) as f64 / 1000.0) as f32;
        (pos, true)
    };

    let ncc_res = zero_mean_ncc(
        &nonce.border_opponent_lb_sequence,
        &observation.observed_lb_sequence,
    );
    let sequence_ncc = ncc_res.unwrap_or(0.0);

    let stokes_res = evaluate_corneal_stokes(observation.corneal_stokes_glint, thresholds);
    let (corneal_dolp, corneal_circular_pol_ratio) = match stokes_res {
        Ok(pair) => pair,
        Err(_) => {
            let i = observation.corneal_stokes_glint[0];
            if i > 0.0 {
                let q = observation.corneal_stokes_glint[1];
                let u = observation.corneal_stokes_glint[2];
                let v = observation.corneal_stokes_glint[3];
                ((q * q + u * u).sqrt() / i, v.abs() / i)
            } else {
                (0.0, 0.0)
            }
        }
    };

    if !observation.hardware_sensor_attested {
        return fail(
            causal_latency_ms,
            sequence_ncc,
            corneal_dolp,
            corneal_circular_pol_ratio,
            PhotonLoopRejectionReason::UnattestedCameraSensor,
        );
    }

    if !causal_order_ok {
        return fail(
            causal_latency_ms,
            sequence_ncc,
            corneal_dolp,
            corneal_circular_pol_ratio,
            PhotonLoopRejectionReason::NonCausalTimestamp,
        );
    }

    let latency_f64 = (observation.captured_at_us - nonce.issued_at_us) as f64 / 1000.0;
    let budget_ms = (nonce.max_causal_latency_ms as f64)
        .min(thresholds.max_causal_latency_ms as f64)
        .min(DEFAULT_MAX_CAUSAL_LATENCY_MS as f64);

    if latency_f64 >= thresholds.deepfake_lag_ms as f64 {
        return fail(
            causal_latency_ms,
            sequence_ncc,
            corneal_dolp,
            corneal_circular_pol_ratio,
            PhotonLoopRejectionReason::SyntheticInferenceLagExceeded,
        );
    }
    if !latency_f64.is_finite() || latency_f64 >= budget_ms {
        return fail(
            causal_latency_ms,
            sequence_ncc,
            corneal_dolp,
            corneal_circular_pol_ratio,
            PhotonLoopRejectionReason::CausalLatencyExceeded,
        );
    }

    if let Err(err) = ncc_res {
        return fail(
            causal_latency_ms,
            sequence_ncc,
            corneal_dolp,
            corneal_circular_pol_ratio,
            err,
        );
    }
    if sequence_ncc < thresholds.min_sequence_correlation {
        return fail(
            causal_latency_ms,
            sequence_ncc,
            corneal_dolp,
            corneal_circular_pol_ratio,
            PhotonLoopRejectionReason::InsufficientSequenceCorrelation,
        );
    }

    let hb = observation.subsurface_hemoglobin_ratio;
    if hb < thresholds.min_subsurface_hemoglobin_ratio
        || hb > thresholds.max_subsurface_hemoglobin_ratio
    {
        return fail(
            causal_latency_ms,
            sequence_ncc,
            corneal_dolp,
            corneal_circular_pol_ratio,
            PhotonLoopRejectionReason::SubsurfaceScatteringOutOfBounds,
        );
    }

    if let Err(err) = stokes_res {
        return fail(
            causal_latency_ms,
            sequence_ncc,
            corneal_dolp,
            corneal_circular_pol_ratio,
            err,
        );
    }

    PhotonLoopVerdict {
        passed: true,
        causal_latency_ms,
        sequence_ncc,
        corneal_dolp,
        corneal_circular_pol_ratio,
        subsurface_hemoglobin_ratio: hb,
        hardware_sensor_attested: true,
        rejection_reason: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn valid_live_pair() -> (PhotonChallengeNonce, PhotonLoopObservation) {
        let nonce = PhotonChallengeNonce::new([0x3A; 16], 1_000_000);
        let mut observed = nonce.border_opponent_lb_sequence;
        for (idx, v) in observed.iter_mut().enumerate() {
            let micro = if idx % 2 == 0 { 0.004 } else { -0.004 };
            *v = *v * 0.85 + micro;
        }
        let obs = PhotonLoopObservation {
            captured_at_us: 1_018_500,
            corneal_stokes_glint: [0.82, 0.24, 0.14, 0.036],
            subsurface_hemoglobin_ratio: 0.44,
            observed_lb_sequence: observed,
            hardware_sensor_attested: true,
        };
        (nonce, obs)
    }

    #[test]
    fn live_photon_loop_passes_within_30ms_causal_and_physical_bounds() {
        let (nonce, obs) = valid_live_pair();
        let verdict = verify_photon_loop_challenge(&nonce, &obs);
        assert!(verdict.is_live_verified());
        assert!((verdict.causal_latency_ms - 18.5).abs() < 0.01);
        assert!(verdict.sequence_ncc >= MIN_PHOTON_CORRELATION);
        assert!(verdict.corneal_dolp >= MIN_CORNEAL_DOLP);
        assert!(verdict.corneal_circular_pol_ratio >= MIN_CORNEAL_STOKES_V_RATIO);
    }

    #[test]
    fn deepfake_inference_lag_50ms_and_boundary_30ms_fail_closed() {
        let (nonce, mut obs) = valid_live_pair();

        obs.captured_at_us = nonce.issued_at_us + 50_000;
        let v50 = verify_photon_loop_challenge(&nonce, &obs);
        assert!(!v50.is_live_verified());
        assert_eq!(
            v50.rejection_reason,
            Some(PhotonLoopRejectionReason::SyntheticInferenceLagExceeded)
        );

        obs.captured_at_us = nonce.issued_at_us + 85_000;
        let v85 = verify_photon_loop_challenge(&nonce, &obs);
        assert!(!v85.is_live_verified());
        assert_eq!(
            v85.rejection_reason,
            Some(PhotonLoopRejectionReason::SyntheticInferenceLagExceeded)
        );

        obs.captured_at_us = nonce.issued_at_us + 30_000;
        let v30 = verify_photon_loop_challenge(&nonce, &obs);
        assert!(!v30.is_live_verified());
        assert_eq!(
            v30.rejection_reason,
            Some(PhotonLoopRejectionReason::CausalLatencyExceeded)
        );

        // Even if a caller attempts to widen max_causal_latency_ms above 30 ms, the 30 ms cap holds.
        let mut weakened_nonce = nonce;
        weakened_nonce.max_causal_latency_ms = 120.0;
        obs.captured_at_us = weakened_nonce.issued_at_us + 35_000;
        assert_eq!(
            verify_photon_loop_challenge(&weakened_nonce, &obs).rejection_reason,
            Some(PhotonLoopRejectionReason::CausalLatencyExceeded)
        );

        obs.captured_at_us = nonce.issued_at_us - 10;
        assert_eq!(
            verify_photon_loop_challenge(&nonce, &obs).rejection_reason,
            Some(PhotonLoopRejectionReason::NonCausalTimestamp)
        );
    }

    #[test]
    fn flat_screen_replay_virtual_camera_and_spoofed_subsurface_fail_closed() {
        let (nonce, base_obs) = valid_live_pair();

        // 1. Flat 2D unpolarized screen replay (Q = U = V = 0).
        let mut flat_unpol = base_obs;
        flat_unpol.corneal_stokes_glint = [0.80, 0.0, 0.0, 0.0];
        assert_eq!(
            verify_photon_loop_challenge(&nonce, &flat_unpol).rejection_reason,
            Some(PhotonLoopRejectionReason::FlatScreenReplayDetected)
        );

        // 2. Flat linear LCD polarizer replay lacking corneal circular/elliptical V component.
        let mut flat_lcd = base_obs;
        flat_lcd.corneal_stokes_glint = [0.80, 0.55, 0.12, 0.0];
        assert_eq!(
            verify_photon_loop_challenge(&nonce, &flat_lcd).rejection_reason,
            Some(PhotonLoopRejectionReason::FlatScreenReplayDetected)
        );

        // 3. Unphysical Stokes vector violating Mueller cone.
        let mut unphysical = base_obs;
        unphysical.corneal_stokes_glint = [0.50, 0.60, 0.50, 0.10];
        assert_eq!(
            verify_photon_loop_challenge(&nonce, &unphysical).rejection_reason,
            Some(PhotonLoopRejectionReason::InvalidCornealStokesVector)
        );

        // 4. Virtual camera without Anvil NP64 hardware sensor attestation.
        let mut virtual_cam = base_obs;
        virtual_cam.hardware_sensor_attested = false;
        assert_eq!(
            verify_photon_loop_challenge(&nonce, &virtual_cam).rejection_reason,
            Some(PhotonLoopRejectionReason::UnattestedCameraSensor)
        );

        // 5. Silicone/plastic mask or emissive RGB screen failing subsurface hemoglobin ratio.
        let mut synthetic_skin = base_obs;
        synthetic_skin.subsurface_hemoglobin_ratio = 0.04;
        assert_eq!(
            verify_photon_loop_challenge(&nonce, &synthetic_skin).rejection_reason,
            Some(PhotonLoopRejectionReason::SubsurfaceScatteringOutOfBounds)
        );
        synthetic_skin.subsurface_hemoglobin_ratio = 0.96;
        assert_eq!(
            verify_photon_loop_challenge(&nonce, &synthetic_skin).rejection_reason,
            Some(PhotonLoopRejectionReason::SubsurfaceScatteringOutOfBounds)
        );

        // 6. Uncorrelated or frozen static frame.
        let mut frozen = base_obs;
        frozen.observed_lb_sequence = [0.25; PHOTON_SEQUENCE_LEN];
        assert_eq!(
            verify_photon_loop_challenge(&nonce, &frozen).rejection_reason,
            Some(PhotonLoopRejectionReason::FlatOrStaticResponse)
        );

        let mut wrong_seq = base_obs;
        wrong_seq.observed_lb_sequence = derive_border_lb_sequence(&[0x9F; 16], 9_999_999);
        assert_eq!(
            verify_photon_loop_challenge(&nonce, &wrong_seq).rejection_reason,
            Some(PhotonLoopRejectionReason::InsufficientSequenceCorrelation)
        );
    }

    #[test]
    fn emf_cell_projection_round_trip_correlates_with_challenge() {
        let nonce = PhotonChallengeNonce::new([0x7E; 16], 5_000_000);
        let border_cells = synthesize_border_emf_challenge_cells(&nonce);
        let mut corneal = EmfCellRecord64::default();
        corneal.poynting_flux = 0.78;
        corneal.stokes_q = 0.22;
        corneal.stokes_u = 0.11;
        corneal.stokes_v = 0.031;

        let obs = observation_from_emf_cells(5_014_200, &corneal, &border_cells, 0.41, true);
        let verdict = verify_photon_loop_challenge(&nonce, &obs);
        assert!(verdict.is_live_verified(), "verdict: {verdict:?}");
    }
}
