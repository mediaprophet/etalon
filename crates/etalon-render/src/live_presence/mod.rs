//! Causal screen-light challenge and physical live-presence verification.
//!
//! Copyright (c) 2026 Timothy Charles Holborn — CC BY-NC-ND 4.0.

pub mod photon_loop;

pub use photon_loop::{
    derive_border_lb_sequence, observation_from_emf_cells, synthesize_border_emf_challenge_cells,
    verify_photon_loop_challenge, verify_photon_loop_challenge_with_thresholds,
    PhotonChallengeNonce, PhotonLoopObservation, PhotonLoopRejectionReason,
    PhotonLoopThresholds, PhotonLoopVerdict, DEEPFAKE_INFERENCE_LAG_THRESHOLD_MS,
    DEFAULT_MAX_CAUSAL_LATENCY_MS, MAX_CORNEAL_DOP, MAX_SUBSURFACE_HEMOGLOBIN_RATIO,
    MIN_CORNEAL_DOLP, MIN_CORNEAL_STOKES_I, MIN_CORNEAL_STOKES_V_RATIO, MIN_PHOTON_CORRELATION,
    MIN_SUBSURFACE_HEMOGLOBIN_RATIO, PHOTON_SEQUENCE_LEN,
};
