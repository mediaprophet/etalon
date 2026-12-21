//! Zero-heap `#![no_std]` multi-sensor `.hmc` capture contracts, 4 KB-aligned
//! `QBDL` v1 chunk descriptors, arbitrary-Hz `WavebandCoverageDescriptor`,
//! `TransductionLink` (`qrel:transducesWaveBetween`), and `SensorCaptureRigProfile`.

use core::fmt;

use crate::ContractError;

pub const QBDL_PAGE_ALIGN_BYTES: u64 = 4096;
pub const BUNDLE_FLAG_PAGE_ALIGN_4096: u16 = 0x0001;
pub const ONTOLOGICAL_INDEX_ENTRY_KEY: &str = "manifest/ontological_index.cborld";
pub const ONTOLOGICAL_INDEX_KIND: &str = "ontological_index";
pub const ONTOLOGICAL_INDEX_SCHEMA_VERSION: u32 = 1;
pub const SPEED_OF_LIGHT_M_S: f64 = 299_792_458.0;

/// Round `offset` up to the next 4 KB (`QBDL_PAGE_ALIGN_BYTES`) boundary.
pub const fn align_up_4096(offset: u64) -> Option<u64> {
    let mask = QBDL_PAGE_ALIGN_BYTES - 1;
    match offset.checked_add(mask) {
        Some(sum) => Some(sum & !mask),
        None => None,
    }
}

/// Validated 4 KB page-aligned chunk entry inside a `QBDL` v1 `.hmc` Chronicle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AlignedCaptureChunkDescriptor<'a> {
    uri: &'a str,
    tier: u8,
    parcel_key: &'a str,
    byte_offset: u64,
    byte_length: u64,
    sha256_hex: [u8; 64],
}

impl<'a> AlignedCaptureChunkDescriptor<'a> {
    pub fn new(
        uri: &'a str,
        tier: u8,
        parcel_key: &'a str,
        byte_offset: u64,
        byte_length: u64,
        sha256_hex: [u8; 64],
    ) -> Result<Self, ContractError> {
        if uri.trim().is_empty() || parcel_key.trim().is_empty() {
            return Err(ContractError::InvalidIdentifier);
        }
        if tier > 4 {
            return Err(ContractError::OutOfBounds);
        }
        if byte_offset % QBDL_PAGE_ALIGN_BYTES != 0 {
            return Err(ContractError::InvalidAlignment);
        }
        if byte_length == 0 {
            return Err(ContractError::InvalidExtent);
        }
        if byte_offset.checked_add(byte_length).is_none() {
            return Err(ContractError::ArithmeticOverflow);
        }
        if !sha256_hex.iter().all(u8::is_ascii_hexdigit) {
            return Err(ContractError::InvalidValue);
        }
        Ok(Self {
            uri,
            tier,
            parcel_key,
            byte_offset,
            byte_length,
            sha256_hex,
        })
    }

    pub const fn uri(&self) -> &'a str {
        self.uri
    }
    pub const fn tier(&self) -> u8 {
        self.tier
    }
    pub const fn parcel_key(&self) -> &'a str {
        self.parcel_key
    }
    pub const fn byte_offset(&self) -> u64 {
        self.byte_offset
    }
    pub const fn byte_length(&self) -> u64 {
        self.byte_length
    }
    pub const fn sha256_hex(&self) -> &[u8; 64] {
        &self.sha256_hex
    }
    pub fn sha256_hex_str(&self) -> &str {
        core::str::from_utf8(&self.sha256_hex).unwrap_or("")
    }
}

/// Physical wave domain strictly separating Maxwellian `.emf` from mechanical `.qac`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WaveDomain {
    ElectromagneticEmf,
    MechanicalAcousticQac,
}

impl WaveDomain {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ElectromagneticEmf => "electromagnetic-emf",
            Self::MechanicalAcousticQac => "mechanical-acoustic-qac",
        }
    }
}

/// Representation modality of a captured waveband channel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WaveRepresentation {
    VectorField3Axis,
    ChannelStateInformation,
    ImpulseRadar,
    GnssCarrierPhase,
    SpectralRadiance,
    BarometricPressure,
    AcousticPressureWave,
    SeismicSubstrateVibration,
}

impl WaveRepresentation {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::VectorField3Axis => "vector-field-3axis",
            Self::ChannelStateInformation => "channel-state-information",
            Self::ImpulseRadar => "impulse-radar",
            Self::GnssCarrierPhase => "gnss-carrier-phase",
            Self::SpectralRadiance => "spectral-radiance",
            Self::BarometricPressure => "barometric-pressure",
            Self::AcousticPressureWave => "acoustic-pressure-wave",
            Self::SeismicSubstrateVibration => "seismic-substrate-vibration",
        }
    }

    pub const fn matches_domain(self, domain: WaveDomain) -> bool {
        match self {
            Self::VectorField3Axis
            | Self::ChannelStateInformation
            | Self::ImpulseRadar
            | Self::GnssCarrierPhase
            | Self::SpectralRadiance => matches!(domain, WaveDomain::ElectromagneticEmf),
            Self::BarometricPressure
            | Self::AcousticPressureWave
            | Self::SeismicSubstrateVibration => {
                matches!(domain, WaveDomain::MechanicalAcousticQac)
            }
        }
    }
}

/// Arbitrary-Hz full-spectrum coverage entry (`qhmc:WavebandCoverageDescriptor`).
/// Supports 0 Hz DC geomagnetic fields through UV/LWIR `.emf` and infrasonic through
/// ultrasonic/seismic `.qac` without clamping `.emf` to human visible light.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WavebandCoverageDescriptor<'a> {
    wave_domain: WaveDomain,
    min_freq_hz: f64,
    max_freq_hz: f64,
    representation: WaveRepresentation,
    provenance_uri: &'a str,
}

impl<'a> WavebandCoverageDescriptor<'a> {
    pub fn new(
        wave_domain: WaveDomain,
        min_freq_hz: f64,
        max_freq_hz: f64,
        representation: WaveRepresentation,
        provenance_uri: &'a str,
    ) -> Result<Self, ContractError> {
        if !min_freq_hz.is_finite()
            || !max_freq_hz.is_finite()
            || min_freq_hz < 0.0
            || max_freq_hz < min_freq_hz
            || !representation.matches_domain(wave_domain)
        {
            return Err(ContractError::InvalidBand);
        }
        if provenance_uri.trim().is_empty() {
            return Err(ContractError::InvalidIdentifier);
        }
        Ok(Self {
            wave_domain,
            min_freq_hz,
            max_freq_hz,
            representation,
            provenance_uri,
        })
    }

    /// Construct an electromagnetic waveband from vacuum wavelength bounds in nanometers.
    pub fn from_wavelength_nm(
        min_wavelength_nm: f64,
        max_wavelength_nm: f64,
        representation: WaveRepresentation,
        provenance_uri: &'a str,
    ) -> Result<Self, ContractError> {
        if !min_wavelength_nm.is_finite()
            || !max_wavelength_nm.is_finite()
            || min_wavelength_nm <= 0.0
            || max_wavelength_nm < min_wavelength_nm
        {
            return Err(ContractError::InvalidBand);
        }
        Self::new(
            WaveDomain::ElectromagneticEmf,
            SPEED_OF_LIGHT_M_S / (max_wavelength_nm * 1e-9),
            SPEED_OF_LIGHT_M_S / (min_wavelength_nm * 1e-9),
            representation,
            provenance_uri,
        )
    }

    pub fn magnetometer_dc_ut(uri: &'a str) -> Result<Self, ContractError> {
        Self::new(
            WaveDomain::ElectromagneticEmf,
            0.0,
            100.0,
            WaveRepresentation::VectorField3Axis,
            uri,
        )
    }
    pub fn gnss_multi_band(uri: &'a str) -> Result<Self, ContractError> {
        Self::new(
            WaveDomain::ElectromagneticEmf,
            1.176_45e9,
            1.575_42e9,
            WaveRepresentation::GnssCarrierPhase,
            uri,
        )
    }
    pub fn uwb_impulse_radar(uri: &'a str) -> Result<Self, ContractError> {
        Self::new(
            WaveDomain::ElectromagneticEmf,
            3.1e9,
            10.6e9,
            WaveRepresentation::ImpulseRadar,
            uri,
        )
    }
    pub fn rf_csi_wifi_ble_5g(uri: &'a str) -> Result<Self, ContractError> {
        Self::new(
            WaveDomain::ElectromagneticEmf,
            2.4e9,
            5.8e9,
            WaveRepresentation::ChannelStateInformation,
            uri,
        )
    }
    pub fn uv_spectral_300_400_nm(uri: &'a str) -> Result<Self, ContractError> {
        Self::new(
            WaveDomain::ElectromagneticEmf,
            7.5e14,
            1.0e15,
            WaveRepresentation::SpectralRadiance,
            uri,
        )
    }
    pub fn lwir_thermal_3_15_um(uri: &'a str) -> Result<Self, ContractError> {
        Self::new(
            WaveDomain::ElectromagneticEmf,
            2.0e13,
            1.0e14,
            WaveRepresentation::SpectralRadiance,
            uri,
        )
    }
    pub fn barometer_pressure(uri: &'a str) -> Result<Self, ContractError> {
        Self::new(
            WaveDomain::MechanicalAcousticQac,
            0.0,
            20.0,
            WaveRepresentation::BarometricPressure,
            uri,
        )
    }
    pub fn acoustic_infrasound(uri: &'a str) -> Result<Self, ContractError> {
        Self::new(
            WaveDomain::MechanicalAcousticQac,
            0.1,
            20.0,
            WaveRepresentation::AcousticPressureWave,
            uri,
        )
    }
    pub fn acoustic_audible(uri: &'a str) -> Result<Self, ContractError> {
        Self::new(
            WaveDomain::MechanicalAcousticQac,
            20.0,
            20_000.0,
            WaveRepresentation::AcousticPressureWave,
            uri,
        )
    }
    pub fn acoustic_ultrasound(uri: &'a str) -> Result<Self, ContractError> {
        Self::new(
            WaveDomain::MechanicalAcousticQac,
            20_000.0,
            200_000.0,
            WaveRepresentation::AcousticPressureWave,
            uri,
        )
    }
    pub fn seismic_substrate(uri: &'a str) -> Result<Self, ContractError> {
        Self::new(
            WaveDomain::MechanicalAcousticQac,
            0.01,
            500.0,
            WaveRepresentation::SeismicSubstrateVibration,
            uri,
        )
    }

    pub const fn wave_domain(&self) -> WaveDomain {
        self.wave_domain
    }
    pub const fn min_freq_hz(&self) -> f64 {
        self.min_freq_hz
    }
    pub const fn max_freq_hz(&self) -> f64 {
        self.max_freq_hz
    }
    pub const fn representation(&self) -> WaveRepresentation {
        self.representation
    }
    pub const fn provenance_uri(&self) -> &'a str {
        self.provenance_uri
    }
}

/// Directional wave-domain transduction link (`qrel:transducesWaveBetween`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TransductionLink<'a> {
    emf_uri: &'a str,
    qac_uri: &'a str,
    transducer_kind: &'a str,
}

impl<'a> TransductionLink<'a> {
    pub fn new(
        emf_uri: &'a str,
        qac_uri: &'a str,
        transducer_kind: &'a str,
    ) -> Result<Self, ContractError> {
        if emf_uri.trim().is_empty()
            || qac_uri.trim().is_empty()
            || transducer_kind.trim().is_empty()
        {
            return Err(ContractError::InvalidIdentifier);
        }
        if emf_uri == qac_uri {
            return Err(ContractError::InvalidValue);
        }
        Ok(Self {
            emf_uri,
            qac_uri,
            transducer_kind,
        })
    }

    pub const fn emf_uri(&self) -> &'a str {
        self.emf_uri
    }
    pub const fn qac_uri(&self) -> &'a str {
        self.qac_uri
    }
    pub const fn transducer_kind(&self) -> &'a str {
        self.transducer_kind
    }
}

/// Commons maturity tier (`M0`–`M3`) governing human attestation and spectral gates.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum CommonsMaturityTier {
    M0,
    M1,
    M2,
    M3,
}

impl CommonsMaturityTier {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::M0 => "M0",
            Self::M1 => "M1",
            Self::M2 => "M2",
            Self::M3 => "M3",
        }
    }
}

/// Fixed-capacity zero-heap multi-sensor capture rig profile (`qdb:SensorCaptureRigProfile`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SensorCaptureRigProfile<
    'a,
    const MAX_BANDS: usize,
    const MAX_LINKS: usize,
    const MAX_CHUNKS: usize,
> {
    rig_uri: &'a str,
    chronicle_did: &'a str,
    maturity_tier: CommonsMaturityTier,
    attested_solely_by_probabilistic_agent: bool,
    uses_legacy_hex_color_fallback: bool,
    wavebands: [Option<WavebandCoverageDescriptor<'a>>; MAX_BANDS],
    waveband_len: usize,
    transduction_links: [Option<TransductionLink<'a>>; MAX_LINKS],
    transduction_len: usize,
    chunks: [Option<AlignedCaptureChunkDescriptor<'a>>; MAX_CHUNKS],
    chunk_len: usize,
}

impl<'a, const MAX_BANDS: usize, const MAX_LINKS: usize, const MAX_CHUNKS: usize>
    SensorCaptureRigProfile<'a, MAX_BANDS, MAX_LINKS, MAX_CHUNKS>
{
    pub fn new(
        rig_uri: &'a str,
        chronicle_did: &'a str,
        maturity_tier: CommonsMaturityTier,
        attested_solely_by_probabilistic_agent: bool,
        uses_legacy_hex_color_fallback: bool,
    ) -> Result<Self, ContractError> {
        if rig_uri.trim().is_empty() || chronicle_did.trim().is_empty() {
            return Err(ContractError::InvalidIdentifier);
        }
        Ok(Self {
            rig_uri,
            chronicle_did,
            maturity_tier,
            attested_solely_by_probabilistic_agent,
            uses_legacy_hex_color_fallback,
            wavebands: [None; MAX_BANDS],
            waveband_len: 0,
            transduction_links: [None; MAX_LINKS],
            transduction_len: 0,
            chunks: [None; MAX_CHUNKS],
            chunk_len: 0,
        })
    }

    pub const fn rig_uri(&self) -> &'a str {
        self.rig_uri
    }
    pub const fn chronicle_did(&self) -> &'a str {
        self.chronicle_did
    }
    pub const fn maturity_tier(&self) -> CommonsMaturityTier {
        self.maturity_tier
    }
    pub const fn waveband_len(&self) -> usize {
        self.waveband_len
    }
    pub const fn transduction_len(&self) -> usize {
        self.transduction_len
    }
    pub const fn chunk_len(&self) -> usize {
        self.chunk_len
    }

    pub fn push_waveband(
        &mut self,
        band: WavebandCoverageDescriptor<'a>,
    ) -> Result<(), ContractError> {
        if self.waveband_len >= MAX_BANDS {
            return Err(ContractError::OutOfBounds);
        }
        self.wavebands[self.waveband_len] = Some(band);
        self.waveband_len += 1;
        Ok(())
    }

    pub fn push_transduction_link(
        &mut self,
        link: TransductionLink<'a>,
    ) -> Result<(), ContractError> {
        if self.transduction_len >= MAX_LINKS {
            return Err(ContractError::OutOfBounds);
        }
        self.transduction_links[self.transduction_len] = Some(link);
        self.transduction_len += 1;
        Ok(())
    }

    pub fn push_chunk(
        &mut self,
        chunk: AlignedCaptureChunkDescriptor<'a>,
    ) -> Result<(), ContractError> {
        if self.chunk_len >= MAX_CHUNKS {
            return Err(ContractError::OutOfBounds);
        }
        self.chunks[self.chunk_len] = Some(chunk);
        self.chunk_len += 1;
        Ok(())
    }

    /// Fail-closed M0–M3 commons maturity gate.
    pub const fn validate_maturity_gate(&self) -> Result<(), ContractError> {
        if matches!(
            self.maturity_tier,
            CommonsMaturityTier::M2 | CommonsMaturityTier::M3
        ) && (self.attested_solely_by_probabilistic_agent || self.uses_legacy_hex_color_fallback)
        {
            return Err(ContractError::InvalidQuality);
        }
        Ok(())
    }

    /// Emit the frozen `qhmc:OntologicalIndex` JSON without heap allocation.
    pub fn write_ontological_index_json(&self, out: &mut dyn fmt::Write) -> fmt::Result {
        if self.validate_maturity_gate().is_err() {
            return Err(fmt::Error);
        }
        out.write_str("{\"@context\":[\"https://ns.civics.au/qualiadb/hmc-index#\",\"https://ns.civics.au/qualiadb/core#\"],\"schema_version\":")?;
        write!(out, "{}", ONTOLOGICAL_INDEX_SCHEMA_VERSION)?;
        out.write_str(",\"chronicle_did\":")?;
        write_json_str(out, self.chronicle_did)?;
        out.write_str(",\"maturity_tier\":")?;
        write_json_str(out, self.maturity_tier.as_str())?;
        write!(
            out,
            ",\"attested_solely_by_probabilistic_agent\":{},\"uses_legacy_hex_color_fallback\":{}",
            self.attested_solely_by_probabilistic_agent, self.uses_legacy_hex_color_fallback
        )?;
        out.write_str(",\"entities\":[],\"meronymy_links\":[],\"tier_chunk_table\":[")?;
        for i in 0..self.chunk_len {
            if let Some(c) = self.chunks[i] {
                if i > 0 {
                    out.write_str(",")?;
                }
                out.write_str("{\"uri\":")?;
                write_json_str(out, c.uri())?;
                write!(out, ",\"tier\":{}", c.tier())?;
                out.write_str(",\"parcel_key\":")?;
                write_json_str(out, c.parcel_key())?;
                write!(
                    out,
                    ",\"byte_offset\":{},\"byte_length\":{}",
                    c.byte_offset(),
                    c.byte_length()
                )?;
                out.write_str(",\"sha256_hex\":")?;
                write_json_str(out, c.sha256_hex_str())?;
                out.write_str("}")?;
            }
        }
        out.write_str("],\"structural_cohorts\":[],\"waveband_coverage\":[")?;
        for i in 0..self.waveband_len {
            if let Some(b) = self.wavebands[i] {
                if i > 0 {
                    out.write_str(",")?;
                }
                out.write_str("{\"wave_domain\":")?;
                write_json_str(out, b.wave_domain().as_str())?;
                write!(
                    out,
                    ",\"min_freq_hz\":{},\"max_freq_hz\":{}",
                    b.min_freq_hz(),
                    b.max_freq_hz()
                )?;
                out.write_str(",\"representation\":")?;
                write_json_str(out, b.representation().as_str())?;
                out.write_str(",\"provenance_uri\":")?;
                write_json_str(out, b.provenance_uri())?;
                out.write_str("}")?;
            }
        }
        out.write_str("],\"transduction_links\":[")?;
        for i in 0..self.transduction_len {
            if let Some(l) = self.transduction_links[i] {
                if i > 0 {
                    out.write_str(",")?;
                }
                out.write_str("{\"emf_uri\":")?;
                write_json_str(out, l.emf_uri())?;
                out.write_str(",\"qac_uri\":")?;
                write_json_str(out, l.qac_uri())?;
                out.write_str(",\"transducer_kind\":")?;
                write_json_str(out, l.transducer_kind())?;
                out.write_str("}")?;
            }
        }
        out.write_str("]}")
    }
}

fn write_json_str(out: &mut dyn fmt::Write, value: &str) -> fmt::Result {
    out.write_str("\"")?;
    for ch in value.chars() {
        match ch {
            '"' => out.write_str("\\\"")?,
            '\\' => out.write_str("\\\\")?,
            '\n' => out.write_str("\\n")?,
            '\r' => out.write_str("\\r")?,
            '\t' => out.write_str("\\t")?,
            c if (c as u32) < 0x20 => write!(out, "\\u{:04x}", c as u32)?,
            c => out.write_char(c)?,
        }
    }
    out.write_str("\"")
}

#[cfg(test)]
#[path = "hmc_capture_tests.rs"]
mod tests;
