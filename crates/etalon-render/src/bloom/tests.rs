use super::{
    bloom_vram_bytes, hdr_composite_available, resolve_temporal_bloom_tonemap, BloomUniformBlock,
    CompositeParamsGpu, BLOOM_STAGE_UNIFORM_COUNT, KAWASE_OFFSETS,
};
use crate::output_adaptation::OutputTonemapCurve;

#[test]
fn bloom_output_uniform_includes_white_balance_gains_with_wgsl_alignment() {
    assert_eq!(std::mem::size_of::<CompositeParamsGpu>(), 32);
    assert_eq!(std::mem::size_of::<BloomUniformBlock>(), 48);
    assert_eq!(BLOOM_STAGE_UNIFORM_COUNT, 6);
    assert_eq!(KAWASE_OFFSETS, [1.0, 2.0, 4.0, 8.0]);
}

#[test]
fn exposure_capability_requires_the_active_composite_path() {
    assert!(hdr_composite_available(true, true, true, true));
    assert!(!hdr_composite_available(false, true, true, true));
    assert!(!hdr_composite_available(true, false, true, true));
    assert!(!hdr_composite_available(true, true, false, true));
    assert!(!hdr_composite_available(true, true, true, false));
}

#[test]
fn bloom_budget_counts_hdr_ping_pong_dummy_and_six_stage_uniform_buffers() {
    assert_eq!(bloom_vram_bytes(1920, 1080), Some(24_883_496));
    assert_eq!(bloom_vram_bytes(1, 1), Some(320));
}

#[test]
fn bloom_target_budget_rejects_size_overflow() {
    assert_eq!(bloom_vram_bytes(u32::MAX, u32::MAX), None);
}

#[test]
fn temporal_bloom_look_profile_forwards_sdr_curves_and_preserves_wide_gamut() {
    assert_eq!(
        resolve_temporal_bloom_tonemap(0.0, OutputTonemapCurve::Agx),
        Some(OutputTonemapCurve::Agx)
    );
    assert_eq!(
        resolve_temporal_bloom_tonemap(0.0, OutputTonemapCurve::AcesFilmic),
        Some(OutputTonemapCurve::AcesFilmic)
    );
    assert_eq!(
        resolve_temporal_bloom_tonemap(0.35, OutputTonemapCurve::Agx),
        Some(OutputTonemapCurve::PbrNeutral)
    );
    assert_eq!(
        resolve_temporal_bloom_tonemap(1.0, OutputTonemapCurve::Agx),
        None
    );
    assert_eq!(
        resolve_temporal_bloom_tonemap(2.0, OutputTonemapCurve::Agx),
        None
    );
    assert_eq!(
        resolve_temporal_bloom_tonemap(3.0, OutputTonemapCurve::Agx),
        None
    );
}

