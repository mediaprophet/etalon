use std::string::String;

use super::*;
use crate::ContractError;

const VALID_SHA256: [u8; 64] = *b"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

#[test]
fn qbdl_page_alignment_and_chunk_descriptor_validation() {
    assert_eq!(QBDL_PAGE_ALIGN_BYTES, 4096);
    assert_eq!(BUNDLE_FLAG_PAGE_ALIGN_4096, 0x0001);
    assert_eq!(
        ONTOLOGICAL_INDEX_ENTRY_KEY,
        "manifest/ontological_index.cborld"
    );
    assert_eq!(ONTOLOGICAL_INDEX_KIND, "ontological_index");

    assert_eq!(align_up_4096(0), Some(0));
    assert_eq!(align_up_4096(1), Some(4096));
    assert_eq!(align_up_4096(64), Some(4096));
    assert_eq!(align_up_4096(4096), Some(4096));
    assert_eq!(align_up_4096(4097), Some(8192));
    assert_eq!(align_up_4096(u64::MAX), None);

    let chunk = AlignedCaptureChunkDescriptor::new(
        "did:q42:z6MkCotterBendRiver01",
        0,
        "sensors/emf_field_t0.emf",
        4096,
        16384,
        VALID_SHA256,
    )
    .expect("aligned chunk");
    assert_eq!(chunk.byte_offset(), 4096);
    assert_eq!(chunk.byte_length(), 16384);
    assert_eq!(chunk.tier(), 0);
    assert_eq!(chunk.parcel_key(), "sensors/emf_field_t0.emf");
    assert_eq!(chunk.sha256_hex_str().len(), 64);

    // Unaligned offset fails closed
    assert_eq!(
        AlignedCaptureChunkDescriptor::new(
            "did:q42:z6MkCotterBendRiver01",
            1,
            "sensors/bad.emf",
            64,
            1024,
            VALID_SHA256,
        ),
        Err(ContractError::InvalidAlignment)
    );
    // Zero length fails closed
    assert_eq!(
        AlignedCaptureChunkDescriptor::new(
            "did:q42:z6MkCotterBendRiver01",
            1,
            "sensors/empty.emf",
            4096,
            0,
            VALID_SHA256,
        ),
        Err(ContractError::InvalidExtent)
    );
    // Tier > 4 fails closed
    assert_eq!(
        AlignedCaptureChunkDescriptor::new(
            "did:q42:z6MkCotterBendRiver01",
            5,
            "sensors/tier5.emf",
            4096,
            512,
            VALID_SHA256,
        ),
        Err(ContractError::OutOfBounds)
    );
    // Non-hex digest fails closed
    let mut bad_hex = VALID_SHA256;
    bad_hex[0] = b'z';
    assert_eq!(
        AlignedCaptureChunkDescriptor::new(
            "did:q42:z6MkCotterBendRiver01",
            0,
            "sensors/badhash.emf",
            4096,
            512,
            bad_hex,
        ),
        Err(ContractError::InvalidValue)
    );
}

#[test]
fn full_spectrum_arbitrary_hz_wavebands_cover_dc_to_uv_and_acoustics() {
    let mag_dc = WavebandCoverageDescriptor::new(
        WaveDomain::ElectromagneticEmf,
        0.0,
        0.0,
        WaveRepresentation::VectorField3Axis,
        "urn:rig:smartphone:mag-3axis-ut",
    )
    .expect("0 Hz DC magnetometer");
    assert_eq!(mag_dc.min_freq_hz(), 0.0);
    assert_eq!(mag_dc.max_freq_hz(), 0.0);

    let rf_csi = WavebandCoverageDescriptor::rf_csi_wifi_ble_5g("urn:rig:rf:csi-wifi-ble-5g")
        .expect("2.4-5.8 GHz CSI");
    assert_eq!(rf_csi.min_freq_hz(), 2.4e9);
    assert_eq!(rf_csi.max_freq_hz(), 5.8e9);

    let uv_300_400 =
        WavebandCoverageDescriptor::uv_spectral_300_400_nm("urn:rig:cmos:uv-300-400nm")
            .expect("300-400 nm UV");
    assert!(uv_300_400.min_freq_hz() >= 7.49e14);
    assert!(uv_300_400.max_freq_hz() <= 1.01e15);

    let uv_from_nm = WavebandCoverageDescriptor::from_wavelength_nm(
        300.0,
        400.0,
        WaveRepresentation::SpectralRadiance,
        "urn:rig:cmos:uv-from-nm",
    )
    .expect("300-400 nm via wavelength helper");
    assert!(uv_from_nm.min_freq_hz() > 7.49e14 && uv_from_nm.max_freq_hz() < 1.0e15);

    let lwir = WavebandCoverageDescriptor::lwir_thermal_3_15_um("urn:rig:cmos:lwir-3-15um")
        .expect("LWIR thermal");
    assert_eq!(lwir.min_freq_hz(), 2.0e13);
    assert_eq!(lwir.max_freq_hz(), 1.0e14);

    let infra = WavebandCoverageDescriptor::acoustic_infrasound("urn:rig:qac:infrasound")
        .expect("infrasound");
    assert_eq!(infra.wave_domain(), WaveDomain::MechanicalAcousticQac);
    assert!(infra.max_freq_hz() <= 20.0);

    let audible =
        WavebandCoverageDescriptor::acoustic_audible("urn:rig:qac:audible").expect("audible");
    assert_eq!(audible.min_freq_hz(), 20.0);
    assert_eq!(audible.max_freq_hz(), 20_000.0);

    let ultra = WavebandCoverageDescriptor::acoustic_ultrasound("urn:rig:qac:ultrasound")
        .expect("ultrasound");
    assert!(ultra.min_freq_hz() >= 20_000.0);
    assert_eq!(ultra.max_freq_hz(), 200_000.0);

    // Reject negative, NaN, inverted, empty provenance, and cross-domain mismatches
    assert_eq!(
        WavebandCoverageDescriptor::new(
            WaveDomain::ElectromagneticEmf,
            -1.0,
            10.0,
            WaveRepresentation::VectorField3Axis,
            "urn:rig:bad",
        ),
        Err(ContractError::InvalidBand)
    );
    assert_eq!(
        WavebandCoverageDescriptor::new(
            WaveDomain::ElectromagneticEmf,
            f64::NAN,
            10.0,
            WaveRepresentation::VectorField3Axis,
            "urn:rig:bad",
        ),
        Err(ContractError::InvalidBand)
    );
    assert_eq!(
        WavebandCoverageDescriptor::new(
            WaveDomain::ElectromagneticEmf,
            500.0,
            100.0,
            WaveRepresentation::VectorField3Axis,
            "urn:rig:bad",
        ),
        Err(ContractError::InvalidBand)
    );
    assert_eq!(
        WavebandCoverageDescriptor::new(
            WaveDomain::ElectromagneticEmf,
            20.0,
            20_000.0,
            WaveRepresentation::AcousticPressureWave,
            "urn:rig:domain-leak",
        ),
        Err(ContractError::InvalidBand)
    );
    assert_eq!(
        WavebandCoverageDescriptor::new(
            WaveDomain::MechanicalAcousticQac,
            2.4e9,
            5.8e9,
            WaveRepresentation::ChannelStateInformation,
            "urn:rig:domain-leak",
        ),
        Err(ContractError::InvalidBand)
    );
    assert_eq!(
        WavebandCoverageDescriptor::new(
            WaveDomain::ElectromagneticEmf,
            0.0,
            10.0,
            WaveRepresentation::VectorField3Axis,
            "   ",
        ),
        Err(ContractError::InvalidIdentifier)
    );
}

#[test]
fn transduction_link_separates_emf_and_qac_fail_closed() {
    let link = TransductionLink::new(
        "urn:stream:emf:ble-audio-rf-01",
        "urn:stream:qac:mems-mic-array-01",
        "electrodynamic-mems-transducer",
    )
    .expect("valid transduction link");
    assert_eq!(link.emf_uri(), "urn:stream:emf:ble-audio-rf-01");
    assert_eq!(link.qac_uri(), "urn:stream:qac:mems-mic-array-01");
    assert_eq!(link.transducer_kind(), "electrodynamic-mems-transducer");

    // Identical URIs fail closed
    assert_eq!(
        TransductionLink::new("urn:stream:same", "urn:stream:same", "piezo"),
        Err(ContractError::InvalidValue)
    );
    // Empty URIs or kind fail closed
    assert_eq!(
        TransductionLink::new("", "urn:stream:qac:1", "piezo"),
        Err(ContractError::InvalidIdentifier)
    );
    assert_eq!(
        TransductionLink::new("urn:stream:emf:1", " ", "piezo"),
        Err(ContractError::InvalidIdentifier)
    );
    assert_eq!(
        TransductionLink::new("urn:stream:emf:1", "urn:stream:qac:1", ""),
        Err(ContractError::InvalidIdentifier)
    );
}

#[test]
fn rig_profile_writes_frozen_ontological_index_json_and_enforces_maturity_gate() {
    let mut rig: SensorCaptureRigProfile<'_, 8, 2, 2> = SensorCaptureRigProfile::new(
        "urn:rig:field-smartphone-01",
        "did:q42:z6MkChronicleCotterBend01",
        CommonsMaturityTier::M2,
        false,
        false,
    )
    .expect("valid M2 rig");

    rig.push_waveband(WavebandCoverageDescriptor::magnetometer_dc_ut("urn:rig:mag").unwrap())
        .unwrap();
    rig.push_waveband(WavebandCoverageDescriptor::gnss_multi_band("urn:rig:gnss").unwrap())
        .unwrap();
    rig.push_waveband(WavebandCoverageDescriptor::uwb_impulse_radar("urn:rig:uwb").unwrap())
        .unwrap();
    rig.push_waveband(WavebandCoverageDescriptor::rf_csi_wifi_ble_5g("urn:rig:csi").unwrap())
        .unwrap();
    rig.push_waveband(WavebandCoverageDescriptor::uv_spectral_300_400_nm("urn:rig:uv").unwrap())
        .unwrap();
    rig.push_waveband(WavebandCoverageDescriptor::lwir_thermal_3_15_um("urn:rig:lwir").unwrap())
        .unwrap();
    rig.push_waveband(WavebandCoverageDescriptor::barometer_pressure("urn:rig:baro").unwrap())
        .unwrap();
    rig.push_waveband(WavebandCoverageDescriptor::acoustic_ultrasound("urn:rig:mic").unwrap())
        .unwrap();

    rig.push_transduction_link(
        TransductionLink::new("urn:rig:csi", "urn:rig:mic", "piezo-acoustic-transducer").unwrap(),
    )
    .unwrap();
    rig.push_chunk(
        AlignedCaptureChunkDescriptor::new(
            "did:q42:z6MkChronicleCotterBend01",
            0,
            "captures/field_tier0.emf",
            4096,
            8192,
            VALID_SHA256,
        )
        .unwrap(),
    )
    .unwrap();

    assert_eq!(rig.validate_maturity_gate(), Ok(()));

    let mut json = String::new();
    rig.write_ontological_index_json(&mut json)
        .expect("serialize ontological index json");

    for required_key in [
        "\"@context\":[\"https://ns.civics.au/qualiadb/hmc-index#\",\"https://ns.civics.au/qualiadb/core#\"]",
        "\"schema_version\":1",
        "\"chronicle_did\":\"did:q42:z6MkChronicleCotterBend01\"",
        "\"maturity_tier\":\"M2\"",
        "\"attested_solely_by_probabilistic_agent\":false",
        "\"uses_legacy_hex_color_fallback\":false",
        "\"entities\":[]",
        "\"meronymy_links\":[]",
        "\"tier_chunk_table\":[",
        "\"parcel_key\":\"captures/field_tier0.emf\"",
        "\"structural_cohorts\":[]",
        "\"waveband_coverage\":[",
        "\"wave_domain\":\"electromagnetic-emf\"",
        "\"wave_domain\":\"mechanical-acoustic-qac\"",
        "\"transduction_links\":[",
        "\"transducer_kind\":\"piezo-acoustic-transducer\"",
    ] {
        assert!(
            json.contains(required_key),
            "missing frozen key `{}` in JSON: {}",
            required_key,
            json
        );
    }
    assert!(json.starts_with('{') && json.ends_with('}'));

    // M0/M1 allow agent-seeded provisional sketches
    let m0_agent: SensorCaptureRigProfile<'_, 1, 1, 1> = SensorCaptureRigProfile::new(
        "urn:rig:sketch",
        "did:q42:z6MkProvisional",
        CommonsMaturityTier::M0,
        true,
        true,
    )
    .unwrap();
    assert_eq!(m0_agent.validate_maturity_gate(), Ok(()));

    // M2/M3 fail closed if attested solely by probabilistic agent OR using legacy hex fallback
    let m2_agent: SensorCaptureRigProfile<'_, 1, 1, 1> = SensorCaptureRigProfile::new(
        "urn:rig:bad-agent",
        "did:q42:z6MkBadM2",
        CommonsMaturityTier::M2,
        true,
        false,
    )
    .unwrap();
    assert_eq!(
        m2_agent.validate_maturity_gate(),
        Err(ContractError::InvalidQuality)
    );
    let mut blocked_json = String::new();
    assert!(m2_agent
        .write_ontological_index_json(&mut blocked_json)
        .is_err());

    let m3_hex: SensorCaptureRigProfile<'_, 1, 1, 1> = SensorCaptureRigProfile::new(
        "urn:rig:bad-hex",
        "did:q42:z6MkBadM3",
        CommonsMaturityTier::M3,
        false,
        true,
    )
    .unwrap();
    assert_eq!(
        m3_hex.validate_maturity_gate(),
        Err(ContractError::InvalidQuality)
    );
}
