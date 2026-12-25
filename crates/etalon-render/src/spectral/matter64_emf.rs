//! Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.
//!
//! Frozen cross-agent `.m64` (`Matter64Record`, 64 B) and `.emf` (`EmfWaveState`, 80 B)
//! wave-matter ABI, arbitrary-interval 8-band spectral conservation validation, calibrated
//! physical presets, and radiative-thermal energy-conserving reference solvers (`WP-SOTA-12B`).

use bytemuck::{Pod, Zeroable};

/// Stefan-Boltzmann constant $\sigma$ in $\text{W}\cdot\text{m}^{-2}\cdot\text{K}^{-4}$ (SI 2019).
pub const STEFAN_BOLTZMANN_W_M2_K4: f64 = 5.670_374_419e-8;

/// First radiation constant $c_1 = 2 h c^2$ in $\text{W}\cdot\mu\text{m}^4\cdot\text{m}^{-2}\cdot\text{sr}^{-1}$.
pub const PLANCK_C1_W_UM4_M2_SR: f64 = 1.191_042_972e8;

/// Second radiation constant $c_2 = h c / k_B$ in $\mu\text{m}\cdot\text{K}$.
pub const PLANCK_C2_UM_K: f64 = 14_387.768_77;

/// Standard ambient reference temperature ($20\,^\circ\text{C}$ in Kelvin).
pub const DEFAULT_AMBIENT_TEMP_K: f32 = 293.15;

/// Strict fail-closed per-band conservation tolerance for $|\rho_b + \tau_b + \alpha_b - 1.0|$.
pub const SPECTRAL_CONSERVATION_TOLERANCE: f32 = 1.0e-5;

/// Strict fail-closed Kirchhoff emissivity parity tolerance $|\varepsilon_{\text{LWIR}} - \alpha_7|$.
pub const KIRCHHOFF_PARITY_TOLERANCE: f32 = 1.0e-4;

/// Strict fail-closed reciprocal coupling parameter match tolerance.
pub const RECIPROCAL_COUPLING_TOLERANCE: f32 = 1.0e-5;

/// Node flag: surface receives incident radiation and ambient convection.
pub const THERMAL_NODE_FLAG_EXPOSED_SURFACE: u32 = 1 << 0;

/// Node flag: node is conductively coupled to `coupled_node_index`.
pub const THERMAL_NODE_FLAG_COUPLED_NEIGHBOR: u32 = 1 << 1;

/// Known valid `ThermalNodeTopology::flags` mask.
pub const THERMAL_NODE_KNOWN_FLAGS: u32 =
    THERMAL_NODE_FLAG_EXPOSED_SURFACE | THERMAL_NODE_FLAG_COUPLED_NEIGHBOR;

/// Sentinel indicating no coupled neighbor node.
pub const THERMAL_NODE_UNCOUPLED: u32 = u32::MAX;

/// Canonical 64-byte `.m64` physical matter record aligned to a single cache line.
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct Matter64Record {
    pub mass_density: f32,            // rho: kg / m^3
    pub youngs_modulus: f32,          // E: Pa
    pub shear_modulus: f32,           // G: Pa
    pub poisson_ratio: f32,           // nu: dimensionless (-1 < nu <= 0.5)
    pub moisture_turgor_ratio: f32,   // 0.0 (bone dry) .. 1.0 (full turgor)
    pub thermal_capacity: f32,        // c_p: J / (kg * K)
    pub thermal_conductivity: f32,    // k: W / (m * K)
    pub yield_strength: f32,          // Pa
    pub biochemical_marker_id: u32,   // Saponin / resin / oil profile ID
    pub dielectric_permittivity: f32, // Relative eps_r >= 1.0
    pub acoustic_velocity_shear: f32, // m / s
    pub acoustic_velocity_bulk: f32,  // m / s
    pub damping_loss_factor: f32,     // eta: dimensionless loss factor
    pub porosity: f32,                // Pore volume fraction [0, 1]
    pub temperature_k: f32,           // Current thermodynamic temperature T (K, default 293.15)
    pub thermal_emissivity_lwir: f32, // Kirchhoff LWIR emissivity eps_LWIR (>3-15 um, [0, 1])
}

const _: () = assert!(core::mem::size_of::<Matter64Record>() == 64);
const _: () = assert!(core::mem::align_of::<Matter64Record>() == 64);

impl Default for Matter64Record {
    fn default() -> Self {
        Self {
            mass_density: 1_000.0,
            youngs_modulus: 1.0e9,
            shear_modulus: 3.8e8,
            poisson_ratio: 0.30,
            moisture_turgor_ratio: 0.0,
            thermal_capacity: 1_000.0,
            thermal_conductivity: 1.0,
            yield_strength: 1.0e7,
            biochemical_marker_id: 0,
            dielectric_permittivity: 2.5,
            acoustic_velocity_shear: 600.0,
            acoustic_velocity_bulk: 1_500.0,
            damping_loss_factor: 0.02,
            porosity: 0.0,
            temperature_k: DEFAULT_AMBIENT_TEMP_K,
            thermal_emissivity_lwir: 0.90,
        }
    }
}

/// Canonical 80-byte `.emf` full-spectrum electromagnetic wave state record.
///
/// Dimensional unit contract under the closed-loop thermal solver:
/// - `spectral_radiance[0..6]`: reflected band irradiance in $\text{W}\cdot\text{m}^{-2}$.
/// - `spectral_radiance[6..8]`: Kirchhoff-weighted Planck spectral radiance in
///   $\text{W}\cdot\text{m}^{-2}\cdot\text{sr}^{-1}\cdot\mu\text{m}^{-1}$ at the active
///   [`WavebandProfile`]'s band 6 and band 7 center wavelengths.
/// - `polarization_stokes[0]` ($S_0$): total hemispherical outgoing exitance in
///   $\text{W}\cdot\text{m}^{-2}$, combining reflected irradiance across all 8 bands with
///   band-integrated hemispherical Planck exitance $\pi \cdot \Delta\lambda_b \cdot L_b$ for
///   thermal emission bands 6 and 7.
/// - `refractive_index_real`: optical real refractive index $n(\lambda) \ge 1.0$ (never
///   overwritten from static DC dielectric permittivity $\sqrt{\varepsilon_r}$).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct EmfWaveState {
    pub spectral_radiance: [f32; 8],
    pub polarization_stokes: [f32; 4],
    pub phase_coherence: f32,
    pub scattering_albedo: f32,
    pub extinction_coeff: f32,
    pub refractive_index_real: f32,
    pub absorbed_power_w_m2: f32,
    pub solar_band_absorptance: f32,
    pub thermal_lwir_emissivity: f32,
    pub waveband_profile_id: u32,
}

const _: () = assert!(core::mem::size_of::<EmfWaveState>() == 80);
const _: () = assert!(core::mem::align_of::<EmfWaveState>() == 16);

impl Default for EmfWaveState {
    fn default() -> Self {
        Self {
            spectral_radiance: [0.0; 8],
            polarization_stokes: [0.0; 4],
            phase_coherence: 0.0,
            scattering_albedo: 0.0,
            extinction_coeff: 0.0,
            refractive_index_real: 1.0,
            absorbed_power_w_m2: 0.0,
            solar_band_absorptance: 0.0,
            thermal_lwir_emissivity: 0.0,
            waveband_profile_id: WavebandProfile::BROADBAND_SOLAR_THERMAL.profile_id,
        }
    }
}

/// Arbitrary-interval 8-band spectral waveband descriptor in micrometres (unrestricted to visible).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WavebandProfile {
    pub profile_id: u32,
    pub bands_um: [(f32, f32); 8],
}

impl WavebandProfile {
    /// Default broadband solar + thermal IR profile covering UV (`0.28 um`) through LWIR (`14 um`).
    pub const BROADBAND_SOLAR_THERMAL: Self = Self {
        profile_id: 0,
        bands_um: [
            (0.28, 0.38), // 0: UV
            (0.38, 0.49), // 1: Vis-B
            (0.49, 0.58), // 2: Vis-G
            (0.58, 0.78), // 3: Vis-R
            (0.78, 1.40), // 4: NIR
            (1.40, 2.50), // 5: SWIR
            (3.00, 5.00), // 6: MWIR (center 4.0 um, width 2.0 um)
            (8.00, 14.0), // 7: LWIR (center 11.0 um, width 6.0 um)
        ],
    };

    /// Standard AM1.5 clear-sky solar irradiance distribution totaling exact `1,000.0 W/m^2` across
    /// bands `0..6` (with directed excess thermal bands `6..8` zeroed; diffuse sky LWIR is coupled
    /// via `sky_temp_k`).
    pub const AM15_SOLAR_1000_W_M2: [f32; 8] = [
        50.0,  // UV
        140.0, // Vis-B
        130.0, // Vis-G
        200.0, // Vis-R
        320.0, // NIR
        160.0, // SWIR
        0.0,   // MWIR directed excess
        0.0,   // LWIR directed excess
    ];

    /// Construct a custom arbitrary-interval profile (e.g. UV-C, THz, microwave/RF) fail-closed.
    pub fn custom(
        profile_id: u32,
        bands_um: [(f32, f32); 8],
    ) -> Result<Self, SpectralConservationError> {
        let profile = Self {
            profile_id,
            bands_um,
        };
        profile.validate()?;
        Ok(profile)
    }

    pub fn validate(&self) -> Result<(), SpectralConservationError> {
        for (band, &(lo, hi)) in self.bands_um.iter().enumerate() {
            if !lo.is_finite() || !hi.is_finite() || lo <= 0.0 || hi <= lo {
                return Err(SpectralConservationError::InvalidWavebandInterval { band, lo, hi });
            }
        }
        Ok(())
    }

    /// Center wavelengths and bandwidths `[center6, delta6, center7, delta7]` in micrometres.
    #[inline]
    pub const fn thermal_band_params(&self) -> [f32; 4] {
        let (lo6, hi6) = self.bands_um[6];
        let (lo7, hi7) = self.bands_um[7];
        [0.5 * (lo6 + hi6), hi6 - lo6, 0.5 * (lo7 + hi7), hi7 - lo7]
    }
}

/// Fail-closed validation errors for spectral conservation, wave-state, topology, and environment.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SpectralConservationError {
    NonFiniteCoefficient { band: usize },
    CoefficientOutOfRange { band: usize, value: f32 },
    EnergyConservationViolation { band: usize, sum: f32 },
    InvalidWavebandInterval { band: usize, lo: f32, hi: f32 },
    InvalidMatterParameter { field: &'static str, value: f32 },
    InvalidWaveField { field: &'static str, value: f32 },
    UnphysicalStokes { s0: f32, pol_norm_sq: f32 },
    InvalidTopology { node: usize, field: &'static str },
    AsymmetricCoupling { node: usize, neighbor: usize },
    InvalidEnvironment { field: &'static str, value: f32 },
    KirchhoffMismatch { node: usize },
    SliceLengthMismatch,
    EmptyNodes,
    InvalidStepCount,
}

/// Per-band reflectance ($\rho$), transmittance ($\tau$), and absorptance ($\alpha$) satisfying
/// exact energy conservation $\rho_b + \tau_b + \alpha_b = 1$ for every waveband $b \in 0..8$.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct SpectralOpticalBands {
    pub rho_band: [f32; 8],
    pub tau_band: [f32; 8],
    pub alpha_band: [f32; 8],
}

const _: () = assert!(core::mem::size_of::<SpectralOpticalBands>() == 96);
const _: () = assert!(core::mem::align_of::<SpectralOpticalBands>() == 16);

impl SpectralOpticalBands {
    /// Construct and fail-closed validate an 8-band optical coefficient triple.
    pub fn try_new(
        rho_band: [f32; 8],
        tau_band: [f32; 8],
        alpha_band: [f32; 8],
    ) -> Result<Self, SpectralConservationError> {
        let bands = Self {
            rho_band,
            tau_band,
            alpha_band,
        };
        bands.validate()?;
        Ok(bands)
    }

    /// Strict fail-closed validation: rejects non-finite, negative, `> 1`, or energy-creating sums.
    pub fn validate(&self) -> Result<(), SpectralConservationError> {
        for b in 0..8 {
            let r = self.rho_band[b];
            let t = self.tau_band[b];
            let a = self.alpha_band[b];
            if !r.is_finite() || !t.is_finite() || !a.is_finite() {
                return Err(SpectralConservationError::NonFiniteCoefficient { band: b });
            }
            for v in [r, t, a] {
                if !(0.0..=1.0).contains(&v) {
                    return Err(SpectralConservationError::CoefficientOutOfRange {
                        band: b,
                        value: v,
                    });
                }
            }
            let sum = r + t + a;
            if (sum - 1.0).abs() > SPECTRAL_CONSERVATION_TOLERANCE {
                return Err(SpectralConservationError::EnergyConservationViolation {
                    band: b,
                    sum,
                });
            }
        }
        Ok(())
    }

    /// Emergent linear sRGB reflectance derived directly from visible bands `[Vis-R, Vis-G, Vis-B]`.
    #[inline]
    pub const fn visible_linear_rgb(&self) -> [f32; 3] {
        [self.rho_band[3], self.rho_band[2], self.rho_band[1]]
    }

    /// Irradiance-weighted solar absorptance $\alpha_{\text{solar}}$ across bands `0..6`.
    pub fn solar_band_absorptance(&self, incident_irradiance: &[f32; 8]) -> f32 {
        let mut num = 0.0f64;
        let mut den = 0.0f64;
        for b in 0..6 {
            let e = f64::from(incident_irradiance[b].max(0.0));
            num += f64::from(self.alpha_band[b]) * e;
            den += e;
        }
        if den <= 1.0e-12 {
            0.0
        } else {
            (num / den) as f32
        }
    }

    /// Irradiance-weighted solar reflectance proxy $\rho_{\text{solar}}$ across bands `0..6`.
    pub fn solar_band_reflectance(&self, incident_irradiance: &[f32; 8]) -> f32 {
        let mut num = 0.0f64;
        let mut den = 0.0f64;
        for b in 0..6 {
            let e = f64::from(incident_irradiance[b].max(0.0));
            num += f64::from(self.rho_band[b]) * e;
            den += e;
        }
        if den <= 1.0e-12 {
            0.0
        } else {
            (num / den) as f32
        }
    }

    /// Kirchhoff's law thermal LWIR emissivity $\varepsilon_{\text{LWIR}} = \alpha_{\text{LWIR}}$.
    #[inline]
    pub const fn lwir_emissivity(&self) -> f32 {
        self.alpha_band[7]
    }
}

impl Matter64Record {
    /// Fail-closed validation of all 15 thermodynamic, electromagnetic, acoustic, and mechanical
    /// floating-point constitutive fields.
    pub fn validate(&self) -> Result<(), SpectralConservationError> {
        let checks: &[(&'static str, f32, bool)] = &[
            ("mass_density", self.mass_density, self.mass_density > 0.0),
            (
                "youngs_modulus",
                self.youngs_modulus,
                self.youngs_modulus >= 0.0,
            ),
            (
                "shear_modulus",
                self.shear_modulus,
                self.shear_modulus >= 0.0,
            ),
            (
                "poisson_ratio",
                self.poisson_ratio,
                self.poisson_ratio > -1.0 && self.poisson_ratio <= 0.5,
            ),
            (
                "moisture_turgor_ratio",
                self.moisture_turgor_ratio,
                (0.0..=1.0).contains(&self.moisture_turgor_ratio),
            ),
            (
                "thermal_capacity",
                self.thermal_capacity,
                self.thermal_capacity > 0.0,
            ),
            (
                "thermal_conductivity",
                self.thermal_conductivity,
                self.thermal_conductivity > 0.0,
            ),
            (
                "yield_strength",
                self.yield_strength,
                self.yield_strength >= 0.0,
            ),
            (
                "dielectric_permittivity",
                self.dielectric_permittivity,
                self.dielectric_permittivity >= 1.0,
            ),
            (
                "acoustic_velocity_shear",
                self.acoustic_velocity_shear,
                self.acoustic_velocity_shear >= 0.0,
            ),
            (
                "acoustic_velocity_bulk",
                self.acoustic_velocity_bulk,
                self.acoustic_velocity_bulk >= 0.0,
            ),
            (
                "damping_loss_factor",
                self.damping_loss_factor,
                self.damping_loss_factor >= 0.0,
            ),
            (
                "porosity",
                self.porosity,
                (0.0..=1.0).contains(&self.porosity),
            ),
            (
                "temperature_k",
                self.temperature_k,
                (1.0..=10_000.0).contains(&self.temperature_k),
            ),
            (
                "thermal_emissivity_lwir",
                self.thermal_emissivity_lwir,
                (0.0..=1.0).contains(&self.thermal_emissivity_lwir),
            ),
        ];
        for &(field, value, valid) in checks {
            if !value.is_finite() || !valid {
                return Err(SpectralConservationError::InvalidMatterParameter { field, value });
            }
        }
        Ok(())
    }
}

impl EmfWaveState {
    /// Strict fail-closed validation of spectral radiances, physical Stokes vector, coherence,
    /// optical refractive index, and absorptance/emissivity bounds.
    pub fn validate(&self) -> Result<(), SpectralConservationError> {
        for &v in &self.spectral_radiance {
            if !v.is_finite() || v < 0.0 {
                return Err(SpectralConservationError::InvalidWaveField {
                    field: "spectral_radiance",
                    value: v,
                });
            }
        }
        for &s in &self.polarization_stokes {
            if !s.is_finite() {
                return Err(SpectralConservationError::InvalidWaveField {
                    field: "polarization_stokes",
                    value: s,
                });
            }
        }
        let [s0, s1, s2, s3] = self.polarization_stokes;
        let pol_sq = f64::from(s1) * f64::from(s1)
            + f64::from(s2) * f64::from(s2)
            + f64::from(s3) * f64::from(s3);
        let s0_f64 = f64::from(s0);
        if s0 < 0.0 || pol_sq > s0_f64 * s0_f64 + 1.0e-3 * s0_f64.max(1.0) {
            return Err(SpectralConservationError::UnphysicalStokes {
                s0,
                pol_norm_sq: pol_sq as f32,
            });
        }
        let checks: &[(&'static str, f32, bool)] = &[
            (
                "phase_coherence",
                self.phase_coherence,
                (0.0..=1.0).contains(&self.phase_coherence),
            ),
            (
                "scattering_albedo",
                self.scattering_albedo,
                (0.0..=1.0).contains(&self.scattering_albedo),
            ),
            (
                "extinction_coeff",
                self.extinction_coeff,
                self.extinction_coeff >= 0.0,
            ),
            (
                "refractive_index_real",
                self.refractive_index_real,
                self.refractive_index_real >= 1.0,
            ),
            (
                "absorbed_power_w_m2",
                self.absorbed_power_w_m2,
                self.absorbed_power_w_m2 >= 0.0,
            ),
            (
                "solar_band_absorptance",
                self.solar_band_absorptance,
                (0.0..=1.0).contains(&self.solar_band_absorptance),
            ),
            (
                "thermal_lwir_emissivity",
                self.thermal_lwir_emissivity,
                (0.0..=1.0).contains(&self.thermal_lwir_emissivity),
            ),
        ];
        for &(field, value, valid) in checks {
            if !value.is_finite() || !valid {
                return Err(SpectralConservationError::InvalidWaveField { field, value });
            }
        }
        Ok(())
    }
}

/// Per-node geometry and conduction coupling descriptor for `thermal_emf.wgsl` (48 B).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct ThermalNodeTopology {
    pub thickness_m: f32,
    pub area_m2: f32,
    pub volume_m3: f32,
    pub cos_solar_incidence: f32,
    pub h_conv_w_m2_k: f32,
    pub h_internal_w_m2_k: f32,
    pub coupled_node_index: u32,
    pub flags: u32,
    pub coupling_area_m2: f32,
    pub pad0: u32,
    pub pad1: u32,
    pub pad2: u32,
}

const _: () = assert!(core::mem::size_of::<ThermalNodeTopology>() == 48);
const _: () = assert!(core::mem::align_of::<ThermalNodeTopology>() == 16);

impl ThermalNodeTopology {
    /// Fail-closed validation of a single node's geometry, flags, and neighbor index.
    pub fn validate(
        &self,
        node_index: usize,
        node_count: usize,
    ) -> Result<(), SpectralConservationError> {
        if self.flags & !THERMAL_NODE_KNOWN_FLAGS != 0 {
            return Err(SpectralConservationError::InvalidTopology {
                node: node_index,
                field: "flags",
            });
        }
        let checks: &[(&'static str, f32, bool)] = &[
            ("thickness_m", self.thickness_m, self.thickness_m > 0.0),
            ("area_m2", self.area_m2, self.area_m2 >= 0.0),
            ("volume_m3", self.volume_m3, self.volume_m3 > 0.0),
            (
                "cos_solar_incidence",
                self.cos_solar_incidence,
                (0.0..=1.0).contains(&self.cos_solar_incidence),
            ),
            (
                "h_conv_w_m2_k",
                self.h_conv_w_m2_k,
                self.h_conv_w_m2_k >= 0.0,
            ),
            (
                "h_internal_w_m2_k",
                self.h_internal_w_m2_k,
                self.h_internal_w_m2_k >= 0.0,
            ),
            (
                "coupling_area_m2",
                self.coupling_area_m2,
                self.coupling_area_m2 >= 0.0,
            ),
        ];
        for &(field, value, valid) in checks {
            if !value.is_finite() || !valid {
                return Err(SpectralConservationError::InvalidTopology {
                    node: node_index,
                    field,
                });
            }
        }
        if (self.flags & THERMAL_NODE_FLAG_COUPLED_NEIGHBOR) != 0 {
            let nbr = self.coupled_node_index as usize;
            if nbr >= node_count || nbr == node_index {
                return Err(SpectralConservationError::InvalidTopology {
                    node: node_index,
                    field: "coupled_node_index",
                });
            }
            if self.h_internal_w_m2_k <= 0.0 {
                return Err(SpectralConservationError::InvalidTopology {
                    node: node_index,
                    field: "h_internal_w_m2_k",
                });
            }
            if self.coupling_area_m2 <= 0.0 {
                return Err(SpectralConservationError::InvalidTopology {
                    node: node_index,
                    field: "coupling_area_m2",
                });
            }
        }
        Ok(())
    }
}

/// Fail-closed validation guaranteeing exact reciprocal symmetric conduction pairs across all nodes
/// ($\Delta Q_{i \to j} + \Delta Q_{j \to i} = 0$).
pub fn validate_reciprocal_topology(
    topology: &[ThermalNodeTopology],
) -> Result<(), SpectralConservationError> {
    if topology.is_empty() {
        return Err(SpectralConservationError::EmptyNodes);
    }
    let n = topology.len();
    for (i, topo) in topology.iter().enumerate() {
        topo.validate(i, n)?;
    }
    for (i, topo) in topology.iter().enumerate() {
        if (topo.flags & THERMAL_NODE_FLAG_COUPLED_NEIGHBOR) != 0 {
            let j = topo.coupled_node_index as usize;
            let other = topology[j];
            let reciprocal = (other.flags & THERMAL_NODE_FLAG_COUPLED_NEIGHBOR) != 0
                && other.coupled_node_index as usize == i
                && (topo.coupling_area_m2 - other.coupling_area_m2).abs()
                    <= RECIPROCAL_COUPLING_TOLERANCE
                && (topo.h_internal_w_m2_k - other.h_internal_w_m2_k).abs()
                    <= RECIPROCAL_COUPLING_TOLERANCE;
            if !reciprocal {
                return Err(SpectralConservationError::AsymmetricCoupling {
                    node: i,
                    neighbor: j,
                });
            }
        }
    }
    Ok(())
}

/// `ThermalEnvUniform::pad0` bit 0: enable wind-coupled mixed natural+forced convection `h_c(u)`.
pub const THERMAL_ENV_FLAG_WIND_CONVECTION: u32 = 1 << 0;
/// `ThermalEnvUniform::pad0` bit 1: enable Magnus/Jarvis evaporative/stomatal latent heat flux `LE`.
pub const THERMAL_ENV_FLAG_LATENT_EVAP: u32 = 1 << 1;

/// Uniform environment driving the GPU `thermal_emf.wgsl` radiative-thermal compute pass (112 B).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct ThermalEnvUniform {
    pub incident_irradiance_lo: [f32; 4], // Bands 0..3 (W / m^2)
    pub incident_irradiance_hi: [f32; 4], // Bands 4..7 (W / m^2; 6..7 are directed excess thermal)
    pub ambient_temp_k: f32,
    pub sky_temp_k: f32,
    pub dt_s: f32,
    pub node_count: u32,
    pub waveband_profile_id: u32,
    /// Coupling flags (`THERMAL_ENV_FLAG_WIND_CONVECTION | THERMAL_ENV_FLAG_LATENT_EVAP`; `0` = legacy calm).
    pub pad0: u32,
    pub pad1: u32,
    pub pad2: u32,
    /// `[lambda6_center_um, delta_lambda6_um, lambda7_center_um, delta_lambda7_um]` from the
    /// active [`WavebandProfile`].
    pub thermal_band_params: [f32; 4],
    /// `[wind_speed_m_s, relative_humidity, plume_height_m, h_min_w_m2_k]` (`WP-SOTA-16`).
    pub wind_and_humidity: [f32; 4],
    /// `[r_a0_s_m, k_u_s_m, stomatal_r_s_m, moisture_evap_scale]` (`WP-SOTA-16`).
    pub evap_params: [f32; 4],
}

const _: () = assert!(core::mem::size_of::<ThermalEnvUniform>() == 112);
const _: () = assert!(core::mem::align_of::<ThermalEnvUniform>() == 16);

impl ThermalEnvUniform {
    pub const fn new_solar_1000(
        ambient_temp_k: f32,
        sky_temp_k: f32,
        dt_s: f32,
        node_count: u32,
    ) -> Self {
        let e = WavebandProfile::AM15_SOLAR_1000_W_M2;
        Self {
            incident_irradiance_lo: [e[0], e[1], e[2], e[3]],
            incident_irradiance_hi: [e[4], e[5], e[6], e[7]],
            ambient_temp_k,
            sky_temp_k,
            dt_s,
            node_count,
            waveband_profile_id: WavebandProfile::BROADBAND_SOLAR_THERMAL.profile_id,
            pad0: 0,
            pad1: 0,
            pad2: 0,
            thermal_band_params: WavebandProfile::BROADBAND_SOLAR_THERMAL.thermal_band_params(),
            wind_and_humidity: [0.0, 0.45, 2.0, 1.0],
            evap_params: [80.0, 0.5, 40.0, 1.0],
        }
    }

    /// Enables `WP-SOTA-16` wind-coupled forced convection and/or Magnus/Jarvis evaporative cooling.
    #[allow(clippy::too_many_arguments)]
    pub const fn with_wind_and_evap(
        mut self,
        wind_speed_m_s: f32,
        relative_humidity: f32,
        plume_height_m: f32,
        h_min_w_m2_k: f32,
        r_a0: f32,
        k_u: f32,
        stomatal_r_s: f32,
        flags: u32,
    ) -> Self {
        self.pad0 = flags;
        self.wind_and_humidity = [
            wind_speed_m_s,
            relative_humidity,
            plume_height_m,
            h_min_w_m2_k,
        ];
        self.evap_params = [r_a0, k_u, stomatal_r_s, 1.0];
        self
    }

    /// Bind an arbitrary validated [`WavebandProfile`] so Planck emission uses its configured bands.
    pub fn with_waveband_profile(
        mut self,
        profile: &WavebandProfile,
    ) -> Result<Self, SpectralConservationError> {
        profile.validate()?;
        self.waveband_profile_id = profile.profile_id;
        self.thermal_band_params = profile.thermal_band_params();
        Ok(self)
    }

    pub const fn incident_bands(&self) -> [f32; 8] {
        [
            self.incident_irradiance_lo[0],
            self.incident_irradiance_lo[1],
            self.incident_irradiance_lo[2],
            self.incident_irradiance_lo[3],
            self.incident_irradiance_hi[0],
            self.incident_irradiance_hi[1],
            self.incident_irradiance_hi[2],
            self.incident_irradiance_hi[3],
        ]
    }

    /// Fail-closed validation of temperatures, timestep, incident irradiance, and band parameters.
    pub fn validate(&self) -> Result<(), SpectralConservationError> {
        for &e in &self.incident_bands() {
            if !e.is_finite() || e < 0.0 {
                return Err(SpectralConservationError::InvalidEnvironment {
                    field: "incident_irradiance",
                    value: e,
                });
            }
        }
        let checks: &[(&'static str, f32, bool)] = &[
            (
                "ambient_temp_k",
                self.ambient_temp_k,
                self.ambient_temp_k > 0.0,
            ),
            ("sky_temp_k", self.sky_temp_k, self.sky_temp_k > 0.0),
            ("dt_s", self.dt_s, self.dt_s > 0.0),
            (
                "thermal_band_params[0]",
                self.thermal_band_params[0],
                self.thermal_band_params[0] > 0.0,
            ),
            (
                "thermal_band_params[1]",
                self.thermal_band_params[1],
                self.thermal_band_params[1] > 0.0,
            ),
            (
                "thermal_band_params[2]",
                self.thermal_band_params[2],
                self.thermal_band_params[2] > 0.0,
            ),
            (
                "thermal_band_params[3]",
                self.thermal_band_params[3],
                self.thermal_band_params[3] > 0.0,
            ),
            (
                "wind_speed_m_s",
                self.wind_and_humidity[0],
                self.wind_and_humidity[0] >= 0.0,
            ),
            (
                "relative_humidity",
                self.wind_and_humidity[1],
                (0.0..=1.0).contains(&self.wind_and_humidity[1]),
            ),
            (
                "plume_height_m",
                self.wind_and_humidity[2],
                self.wind_and_humidity[2] >= 0.0,
            ),
            (
                "h_min_w_m2_k",
                self.wind_and_humidity[3],
                (0.0..=250.0).contains(&self.wind_and_humidity[3]),
            ),
            ("evap_r_a0", self.evap_params[0], self.evap_params[0] > 0.0),
            ("evap_k_u", self.evap_params[1], self.evap_params[1] >= 0.0),
            (
                "evap_stomatal_r_s",
                self.evap_params[2],
                self.evap_params[2] >= 0.0,
            ),
            (
                "evap_moisture_scale",
                self.evap_params[3],
                self.evap_params[3] >= 0.0,
            ),
        ];
        const KNOWN_FLAGS: u32 = THERMAL_ENV_FLAG_WIND_CONVECTION | THERMAL_ENV_FLAG_LATENT_EVAP;
        if (self.pad0 & !KNOWN_FLAGS) != 0 {
            return Err(SpectralConservationError::InvalidEnvironment {
                field: "flags",
                value: self.pad0 as f32,
            });
        }
        for &(field, value, valid) in checks {
            if !value.is_finite() || !valid {
                return Err(SpectralConservationError::InvalidEnvironment { field, value });
            }
        }
        Ok(())
    }
}

/// Fail-closed validation of an entire thermal-EMF node bundle (matter, optical, wave, topology,
/// environment, and Kirchhoff emissivity parity).
pub fn validate_thermal_emf_inputs(
    matter: &[Matter64Record],
    optical: &[SpectralOpticalBands],
    waves: &[EmfWaveState],
    topology: &[ThermalNodeTopology],
    env: &ThermalEnvUniform,
) -> Result<(), SpectralConservationError> {
    if matter.is_empty() {
        return Err(SpectralConservationError::EmptyNodes);
    }
    if matter.len() != optical.len()
        || matter.len() != waves.len()
        || matter.len() != topology.len()
    {
        return Err(SpectralConservationError::SliceLengthMismatch);
    }
    env.validate()?;
    validate_reciprocal_topology(topology)?;
    for i in 0..matter.len() {
        matter[i].validate()?;
        optical[i].validate()?;
        waves[i].validate()?;
        let lwir = optical[i].lwir_emissivity();
        if (matter[i].thermal_emissivity_lwir - lwir).abs() > KIRCHHOFF_PARITY_TOLERANCE
            || (waves[i].thermal_lwir_emissivity - lwir).abs() > KIRCHHOFF_PARITY_TOLERANCE
        {
            return Err(SpectralConservationError::KirchhoffMismatch { node: i });
        }
    }
    Ok(())
}

/// Calibrated physical `.m64` + `.emf` material preset pairing constitutive mechanics, thermal
/// capacity/conductivity, and strict energy-conserving 8-band spectral optical coefficients.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WaveMatterPreset {
    pub name: &'static str,
    pub matter: Matter64Record,
    pub optical: SpectralOpticalBands,
    pub initial_wave: EmfWaveState,
    pub roughness: f32,
    pub metallic: f32,
}

impl WaveMatterPreset {
    fn build(
        name: &'static str,
        matter: Matter64Record,
        rho: [f32; 8],
        tau: [f32; 8],
        roughness: f32,
        metallic: f32,
        refractive_index_real: f32,
        extinction_coeff: f32,
    ) -> Self {
        let mut alpha = [0.0f32; 8];
        for b in 0..8 {
            alpha[b] = (1.0 - rho[b] - tau[b]).clamp(0.0, 1.0);
        }
        let optical = SpectralOpticalBands::try_new(rho, tau, alpha)
            .expect("calibrated preset must satisfy rho + tau + alpha == 1");
        let mut m = matter;
        m.thermal_emissivity_lwir = optical.lwir_emissivity();
        let solar_alpha = optical.solar_band_absorptance(&WavebandProfile::AM15_SOLAR_1000_W_M2);
        let solar_rho = optical.solar_band_reflectance(&WavebandProfile::AM15_SOLAR_1000_W_M2);
        let [lam6, dlam6, lam7, dlam7] =
            WavebandProfile::BROADBAND_SOLAR_THERMAL.thermal_band_params();
        let mwir_rad =
            planck_band_radiance_w_m2_sr_um(lam6, m.temperature_k) * optical.alpha_band[6];
        let lwir_rad =
            planck_band_radiance_w_m2_sr_um(lam7, m.temperature_k) * m.thermal_emissivity_lwir;
        let pi = core::f32::consts::PI;
        let s0_w_m2 = pi * (dlam6 * mwir_rad + dlam7 * lwir_rad);
        let initial_wave = EmfWaveState {
            spectral_radiance: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, mwir_rad, lwir_rad],
            polarization_stokes: [s0_w_m2, 0.0, 0.0, 0.0],
            phase_coherence: 0.0,
            scattering_albedo: solar_rho,
            extinction_coeff,
            refractive_index_real,
            absorbed_power_w_m2: 0.0,
            solar_band_absorptance: solar_alpha,
            thermal_lwir_emissivity: m.thermal_emissivity_lwir,
            waveband_profile_id: WavebandProfile::BROADBAND_SOLAR_THERMAL.profile_id,
        };
        Self {
            name,
            matter: m,
            optical,
            initial_wave,
            roughness,
            metallic,
        }
    }

    /// Carbon-black enamel over 2700 kg/m^3 aluminum-alloy panel ($\alpha_{\text{solar}} \approx 0.95$,
    /// visible $\rho \approx 0.04$, $\varepsilon_{\text{LWIR}} = 0.94$).
    pub fn carbon_black_enamel_panel() -> Self {
        Self::build(
            "carbon_black_enamel_panel",
            Matter64Record {
                mass_density: 2_700.0,
                youngs_modulus: 69.0e9,
                shear_modulus: 26.0e9,
                poisson_ratio: 0.33,
                moisture_turgor_ratio: 0.0,
                thermal_capacity: 900.0,
                thermal_conductivity: 180.0,
                yield_strength: 2.75e8,
                biochemical_marker_id: 0,
                dielectric_permittivity: 3.8,
                acoustic_velocity_shear: 3_100.0,
                acoustic_velocity_bulk: 6_320.0,
                damping_loss_factor: 0.004,
                porosity: 0.0,
                temperature_k: DEFAULT_AMBIENT_TEMP_K,
                thermal_emissivity_lwir: 0.94,
            },
            [0.04, 0.04, 0.04, 0.04, 0.06, 0.06, 0.06, 0.06],
            [0.0; 8],
            0.22,
            0.05,
            1.56,
            0.42,
        )
    }

    /// Titanium-dioxide white enamel over identical aluminum-alloy substrate
    /// ($\alpha_{\text{solar}} \approx 0.18$, visible $\rho \approx 0.88$, $\varepsilon_{\text{LWIR}} = 0.93$).
    pub fn titanium_white_enamel_panel() -> Self {
        Self::build(
            "titanium_white_enamel_panel",
            Matter64Record {
                mass_density: 2_700.0,
                youngs_modulus: 69.0e9,
                shear_modulus: 26.0e9,
                poisson_ratio: 0.33,
                moisture_turgor_ratio: 0.0,
                thermal_capacity: 900.0,
                thermal_conductivity: 180.0,
                yield_strength: 2.75e8,
                biochemical_marker_id: 0,
                dielectric_permittivity: 4.2,
                acoustic_velocity_shear: 3_100.0,
                acoustic_velocity_bulk: 6_320.0,
                damping_loss_factor: 0.004,
                porosity: 0.0,
                temperature_k: DEFAULT_AMBIENT_TEMP_K,
                thermal_emissivity_lwir: 0.93,
            },
            [0.16, 0.87, 0.88, 0.89, 0.86, 0.72, 0.08, 0.07],
            [0.0; 8],
            0.22,
            0.05,
            1.54,
            0.01,
        )
    }

    /// Liquid water interior thermal mass ($\rho = 998$, $c_p = 4184$, $k = 0.60$, $\varepsilon_{\text{LWIR}} = 0.96$,
    /// optical $n = 1.333$).
    pub fn liquid_water_interior() -> Self {
        Self::build(
            "liquid_water_interior",
            Matter64Record {
                mass_density: 998.0,
                youngs_modulus: 2.2e9,
                shear_modulus: 0.0,
                poisson_ratio: 0.499,
                moisture_turgor_ratio: 1.0,
                thermal_capacity: 4_184.0,
                thermal_conductivity: 0.60,
                yield_strength: 0.0,
                biochemical_marker_id: 0,
                dielectric_permittivity: 80.1,
                acoustic_velocity_shear: 0.0,
                acoustic_velocity_bulk: 1_482.0,
                damping_loss_factor: 0.01,
                porosity: 0.0,
                temperature_k: DEFAULT_AMBIENT_TEMP_K,
                thermal_emissivity_lwir: 0.96,
            },
            [0.04, 0.04, 0.04, 0.04, 0.03, 0.02, 0.03, 0.04],
            [0.65, 0.88, 0.86, 0.62, 0.12, 0.01, 0.0, 0.0],
            0.05,
            0.0,
            1.333,
            0.001,
        )
    }

    /// Enclosed dry air cabin interior ($\rho = 1.204$, $c_p = 1005$, $k = 0.0257$).
    pub fn air_cabin_interior() -> Self {
        Self::build(
            "air_cabin_interior",
            Matter64Record {
                mass_density: 1.204,
                youngs_modulus: 1.42e5,
                shear_modulus: 0.0,
                poisson_ratio: 0.0,
                moisture_turgor_ratio: 0.45,
                thermal_capacity: 1_005.0,
                thermal_conductivity: 0.0257,
                yield_strength: 0.0,
                biochemical_marker_id: 0,
                dielectric_permittivity: 1.00059,
                acoustic_velocity_shear: 0.0,
                acoustic_velocity_bulk: 343.2,
                damping_loss_factor: 0.001,
                porosity: 1.0,
                temperature_k: DEFAULT_AMBIENT_TEMP_K,
                thermal_emissivity_lwir: 0.05,
            },
            [0.0; 8],
            [0.98, 0.99, 0.99, 0.99, 0.98, 0.96, 0.95, 0.95],
            1.0,
            0.0,
            1.00029,
            0.0,
        )
    }

    /// Granite bedrock ($\rho = 2650$, $c_p = 790$, $k = 2.9$, $\varepsilon_{\text{LWIR}} = 0.92$).
    pub fn granite_rock() -> Self {
        Self::build(
            "granite_rock",
            Matter64Record {
                mass_density: 2_650.0,
                youngs_modulus: 50.0e9,
                shear_modulus: 20.0e9,
                poisson_ratio: 0.25,
                moisture_turgor_ratio: 0.02,
                thermal_capacity: 790.0,
                thermal_conductivity: 2.9,
                yield_strength: 1.3e8,
                biochemical_marker_id: 0,
                dielectric_permittivity: 6.5,
                acoustic_velocity_shear: 3_100.0,
                acoustic_velocity_bulk: 5_950.0,
                damping_loss_factor: 0.015,
                porosity: 0.02,
                temperature_k: DEFAULT_AMBIENT_TEMP_K,
                thermal_emissivity_lwir: 0.92,
            },
            [0.14, 0.24, 0.25, 0.27, 0.30, 0.28, 0.10, 0.08],
            [0.0; 8],
            0.82,
            0.0,
            1.55,
            0.05,
        )
    }

    /// Eucalypt fibrous bark ($\rho = 620$, $c_p = 1550$, $k = 0.14$, $\varepsilon_{\text{LWIR}} = 0.95$).
    pub fn eucalypt_bark() -> Self {
        Self::build(
            "eucalypt_bark",
            Matter64Record {
                mass_density: 620.0,
                youngs_modulus: 4.5e9,
                shear_modulus: 0.6e9,
                poisson_ratio: 0.35,
                moisture_turgor_ratio: 0.28,
                thermal_capacity: 1_550.0,
                thermal_conductivity: 0.14,
                yield_strength: 2.8e7,
                biochemical_marker_id: 17,
                dielectric_permittivity: 3.1,
                acoustic_velocity_shear: 980.0,
                acoustic_velocity_bulk: 2_700.0,
                damping_loss_factor: 0.08,
                porosity: 0.42,
                temperature_k: DEFAULT_AMBIENT_TEMP_K,
                thermal_emissivity_lwir: 0.95,
            },
            [0.06, 0.12, 0.16, 0.22, 0.42, 0.26, 0.06, 0.05],
            [0.0; 8],
            0.88,
            0.0,
            1.48,
            0.08,
        )
    }

    /// Living chlorophyll foliage leaf with high NIR reflectance & transmittance and high LWIR emissivity.
    pub fn foliage_leaf() -> Self {
        Self::build(
            "foliage_leaf",
            Matter64Record {
                mass_density: 820.0,
                youngs_modulus: 0.4e9,
                shear_modulus: 0.12e9,
                poisson_ratio: 0.40,
                moisture_turgor_ratio: 0.82,
                thermal_capacity: 3_200.0,
                thermal_conductivity: 0.38,
                yield_strength: 6.0e6,
                biochemical_marker_id: 42,
                dielectric_permittivity: 28.0,
                acoustic_velocity_shear: 380.0,
                acoustic_velocity_bulk: 1_100.0,
                damping_loss_factor: 0.14,
                porosity: 0.25,
                temperature_k: DEFAULT_AMBIENT_TEMP_K,
                thermal_emissivity_lwir: 0.97,
            },
            [0.04, 0.06, 0.16, 0.07, 0.48, 0.22, 0.04, 0.03],
            [0.01, 0.02, 0.12, 0.03, 0.44, 0.18, 0.0, 0.0],
            0.48,
            0.0,
            1.42,
            0.03,
        )
    }

    /// Non-chlorophyll chitin-glucan fungal sporocarp (warm cream/ochre, high moisture turgor).
    pub fn fungal_chitin_sporocarp() -> Self {
        Self::build(
            "fungal_chitin_sporocarp",
            Matter64Record {
                mass_density: 940.0,
                youngs_modulus: 0.028e9,
                shear_modulus: 0.009e9,
                poisson_ratio: 0.44,
                moisture_turgor_ratio: 0.90,
                thermal_capacity: 3_680.0,
                thermal_conductivity: 0.48,
                yield_strength: 1.8e6,
                biochemical_marker_id: 58,
                dielectric_permittivity: 42.0,
                acoustic_velocity_shear: 170.0,
                acoustic_velocity_bulk: 1_320.0,
                damping_loss_factor: 0.22,
                porosity: 0.34,
                temperature_k: DEFAULT_AMBIENT_TEMP_K,
                thermal_emissivity_lwir: 0.96,
            },
            [0.05, 0.28, 0.36, 0.44, 0.46, 0.24, 0.05, 0.04],
            [0.01, 0.05, 0.09, 0.14, 0.18, 0.08, 0.0, 0.0],
            0.42,
            0.0,
            1.44,
            0.02,
        )
    }

    /// Poikilohydric lichen or bryophyte cushion thallus (high roughness, porous cortex).
    pub fn lichen_bryophyte_thallus() -> Self {
        Self::build(
            "lichen_bryophyte_thallus",
            Matter64Record {
                mass_density: 540.0,
                youngs_modulus: 0.08e9,
                shear_modulus: 0.025e9,
                poisson_ratio: 0.38,
                moisture_turgor_ratio: 0.55,
                thermal_capacity: 2_450.0,
                thermal_conductivity: 0.22,
                yield_strength: 2.2e6,
                biochemical_marker_id: 59,
                dielectric_permittivity: 14.0,
                acoustic_velocity_shear: 210.0,
                acoustic_velocity_bulk: 780.0,
                damping_loss_factor: 0.26,
                porosity: 0.52,
                temperature_k: DEFAULT_AMBIENT_TEMP_K,
                thermal_emissivity_lwir: 0.95,
            },
            [0.06, 0.18, 0.26, 0.22, 0.38, 0.28, 0.06, 0.05],
            [0.0, 0.02, 0.04, 0.03, 0.12, 0.06, 0.0, 0.0],
            0.86,
            0.0,
            1.46,
            0.04,
        )
    }

    /// Buoyant alginate-coated kelp or marine macrophyte blade.
    pub fn aquatic_kelp_macrophyte() -> Self {
        Self::build(
            "aquatic_kelp_macrophyte",
            Matter64Record {
                mass_density: 1_025.0,
                youngs_modulus: 0.045e9,
                shear_modulus: 0.014e9,
                poisson_ratio: 0.46,
                moisture_turgor_ratio: 0.96,
                thermal_capacity: 3_920.0,
                thermal_conductivity: 0.56,
                yield_strength: 3.5e6,
                biochemical_marker_id: 60,
                dielectric_permittivity: 68.0,
                acoustic_velocity_shear: 120.0,
                acoustic_velocity_bulk: 1_490.0,
                damping_loss_factor: 0.30,
                porosity: 0.18,
                temperature_k: DEFAULT_AMBIENT_TEMP_K,
                thermal_emissivity_lwir: 0.97,
            },
            [0.03, 0.05, 0.11, 0.12, 0.32, 0.10, 0.03, 0.03],
            [0.02, 0.04, 0.14, 0.16, 0.24, 0.05, 0.0, 0.0],
            0.08,
            0.0,
            1.38,
            0.02,
        )
    }

    /// CAM water-storage succulent hydrenchyma tissue.
    pub fn succulent_hydrenchyma() -> Self {
        Self::build(
            "succulent_hydrenchyma",
            Matter64Record {
                mass_density: 960.0,
                youngs_modulus: 0.065e9,
                shear_modulus: 0.021e9,
                poisson_ratio: 0.45,
                moisture_turgor_ratio: 0.94,
                thermal_capacity: 3_850.0,
                thermal_conductivity: 0.52,
                yield_strength: 2.6e6,
                biochemical_marker_id: 61,
                dielectric_permittivity: 58.0,
                acoustic_velocity_shear: 150.0,
                acoustic_velocity_bulk: 1_410.0,
                damping_loss_factor: 0.20,
                porosity: 0.14,
                temperature_k: DEFAULT_AMBIENT_TEMP_K,
                thermal_emissivity_lwir: 0.97,
            },
            [0.08, 0.16, 0.24, 0.18, 0.52, 0.20, 0.04, 0.03],
            [0.01, 0.03, 0.10, 0.08, 0.22, 0.06, 0.0, 0.0],
            0.58,
            0.0,
            1.43,
            0.02,
        )
    }

    /// Look up a named preset by canonical slug.
    pub fn by_name(name: &str) -> Option<Self> {
        match name {
            "carbon_black_enamel_panel" => Some(Self::carbon_black_enamel_panel()),
            "titanium_white_enamel_panel" => Some(Self::titanium_white_enamel_panel()),
            "liquid_water_interior" => Some(Self::liquid_water_interior()),
            "air_cabin_interior" => Some(Self::air_cabin_interior()),
            "granite_rock" => Some(Self::granite_rock()),
            "eucalypt_bark" => Some(Self::eucalypt_bark()),
            "foliage_leaf" => Some(Self::foliage_leaf()),
            "fungal_chitin_sporocarp" => Some(Self::fungal_chitin_sporocarp()),
            "lichen_bryophyte_thallus" => Some(Self::lichen_bryophyte_thallus()),
            "aquatic_kelp_macrophyte" => Some(Self::aquatic_kelp_macrophyte()),
            "succulent_hydrenchyma" => Some(Self::succulent_hydrenchyma()),
            _ => None,
        }
    }
}

/// Planck blackbody spectral radiance $B_\lambda(\lambda, T)$ in
/// $\text{W}\cdot\text{m}^{-2}\cdot\text{sr}^{-1}\cdot\mu\text{m}^{-1}$.
pub fn planck_band_radiance_w_m2_sr_um(wavelength_um: f32, temp_k: f32) -> f32 {
    let lam = f64::from(wavelength_um.max(0.05));
    let t = f64::from(temp_k.max(1.0));
    let exponent = (PLANCK_C2_UM_K / (lam * t)).min(80.0);
    let denom = exponent.exp() - 1.0;
    if denom <= 1.0e-18 {
        return 0.0;
    }
    let lam5 = lam * lam * lam * lam * lam;
    (PLANCK_C1_W_UM4_M2_SR / (lam5 * denom)) as f32
}

/// Scientific ironbow LWIR false-color palette mapping normalized thermal signal `[0, 1]` to linear RGB.
pub fn ironbow_lwir_linear_rgb(t: f32) -> [f32; 3] {
    const STOPS: [[f32; 3]; 6] = [
        [0.015, 0.010, 0.085], // 0.0: deep cool indigo
        [0.140, 0.018, 0.340], // 0.2: violet
        [0.520, 0.045, 0.240], // 0.4: crimson-magenta
        [0.860, 0.210, 0.025], // 0.6: hot orange
        [0.980, 0.680, 0.055], // 0.8: bright yellow-gold
        [1.000, 0.980, 0.880], // 1.0: incandescent white
    ];
    let x = t.clamp(0.0, 1.0) * 5.0;
    let idx = (x.floor() as usize).min(4);
    let f = x - idx as f32;
    let a = STOPS[idx];
    let b = STOPS[idx + 1];
    [
        a[0] + (b[0] - a[0]) * f,
        a[1] + (b[1] - a[1]) * f,
        a[2] + (b[2] - a[2]) * f,
    ]
}

fn eval_node_heat_rate_w(
    i: usize,
    temps_k: &[f64],
    matter: &[Matter64Record],
    optical: &[SpectralOpticalBands],
    topology: &[ThermalNodeTopology],
    env: &ThermalEnvUniform,
) -> (f64, f64, f64, f64) {
    let e_bands = env.incident_bands();
    let m = matter[i];
    let opt = optical[i];
    let topo = topology[i];
    let exposed = (topo.flags & THERMAL_NODE_FLAG_EXPOSED_SURFACE) != 0;
    let coupled = (topo.flags & THERMAL_NODE_FLAG_COUPLED_NEIGHBOR) != 0;
    let cos_t = if exposed {
        f64::from(topo.cos_solar_incidence)
    } else {
        0.0
    };

    let mut p_abs = 0.0f64;
    let mut p_refl = 0.0f64;
    let mut p_trans = 0.0f64;
    for b in 0..8 {
        let inc_cos = f64::from(e_bands[b]) * cos_t;
        p_refl += f64::from(opt.rho_band[b]) * inc_cos;
        p_trans += f64::from(opt.tau_band[b]) * inc_cos;
        p_abs += f64::from(opt.alpha_band[b]) * inc_cos;
    }

    let t_s = temps_k[i];
    let eps_lwir = f64::from(opt.alpha_band[7]);
    let t_sky = f64::from(env.sky_temp_k);
    let t_amb = f64::from(env.ambient_temp_k);

    let q_rad_net = if exposed {
        p_abs + eps_lwir * STEFAN_BOLTZMANN_W_M2_K4 * (t_sky.powi(4) - t_s.powi(4))
    } else {
        0.0
    };
    let h_eff = if (env.pad0 & THERMAL_ENV_FLAG_WIND_CONVECTION) != 0 {
        f64::from(crate::correlated_wind::convective_heat_transfer_h(
            t_s as f32,
            env.ambient_temp_k,
            env.wind_and_humidity[0],
            env.wind_and_humidity[3],
        ))
    } else {
        f64::from(topo.h_conv_w_m2_k)
    };
    let q_conv = if exposed { -h_eff * (t_s - t_amb) } else { 0.0 };
    let q_latent = if exposed
        && (env.pad0 & THERMAL_ENV_FLAG_LATENT_EVAP) != 0
        && m.moisture_turgor_ratio > 1.0e-4
    {
        let le = crate::correlated_wind::evaporative_latent_flux_w_m2(
            t_s as f32,
            env.ambient_temp_k,
            env.wind_and_humidity[1],
            env.wind_and_humidity[0],
            env.evap_params[0],
            env.evap_params[1],
            env.evap_params[2],
        );
        -f64::from(le * m.moisture_turgor_ratio.clamp(0.0, 1.0) * env.evap_params[3].max(0.0))
    } else {
        0.0
    };
    let mut q_total_w = (q_rad_net + q_conv + q_latent) * f64::from(topo.area_m2);

    if coupled {
        let j = topo.coupled_node_index as usize;
        let mj = matter[j];
        let tj = topology[j];
        let r_i = f64::from(topo.thickness_m) / (2.0 * f64::from(m.thermal_conductivity));
        let r_j = f64::from(tj.thickness_m) / (2.0 * f64::from(mj.thermal_conductivity));
        let u_eff = 1.0 / (r_i + r_j + 1.0 / f64::from(topo.h_internal_w_m2_k));
        q_total_w += u_eff * f64::from(topo.coupling_area_m2) * (temps_k[j] - t_s);
    }

    (q_total_w, p_abs, p_refl, p_trans)
}

/// Exact double-precision step reference solver mirroring `thermal_emf.wgsl` for GPU parity checks.
/// Fails closed with typed [`SpectralConservationError`] on invalid inputs (zero panics).
pub fn solve_thermal_emf_reference(
    matter_init: &[Matter64Record],
    optical: &[SpectralOpticalBands],
    waves_init: &[EmfWaveState],
    topology: &[ThermalNodeTopology],
    env: ThermalEnvUniform,
    steps: u32,
) -> Result<(Vec<Matter64Record>, Vec<EmfWaveState>, f64), SpectralConservationError> {
    if steps == 0 {
        return Err(SpectralConservationError::InvalidStepCount);
    }
    validate_thermal_emf_inputs(matter_init, optical, waves_init, topology, &env)?;

    let e_bands = env.incident_bands();
    let [lam6, dlam6, lam7, dlam7] = env.thermal_band_params;
    let n = matter_init.len();
    let mut cur = matter_init.to_vec();
    let mut next = cur.clone();
    let mut waves = waves_init.to_vec();
    let mut next_waves = waves.clone();
    let mut max_pair_residual_j = 0.0f64;

    for _ in 0..steps {
        let temps: Vec<f64> = cur.iter().map(|m| f64::from(m.temperature_k)).collect();
        let mut cond_q_w = vec![0.0f64; n];

        for i in 0..n {
            let m = cur[i];
            let opt = optical[i];
            let topo = topology[i];
            let exposed = (topo.flags & THERMAL_NODE_FLAG_EXPOSED_SURFACE) != 0;
            let cos_t = if exposed {
                f64::from(topo.cos_solar_incidence)
            } else {
                0.0
            };

            let (q_total_w, p_abs, p_refl_total, _p_trans) =
                eval_node_heat_rate_w(i, &temps, &cur, optical, topology, &env);

            if (topo.flags & THERMAL_NODE_FLAG_COUPLED_NEIGHBOR) != 0 {
                let j = topo.coupled_node_index as usize;
                let r_i = f64::from(topo.thickness_m) / (2.0 * f64::from(m.thermal_conductivity));
                let r_j = f64::from(topology[j].thickness_m)
                    / (2.0 * f64::from(cur[j].thermal_conductivity));
                let u_eff = 1.0 / (r_i + r_j + 1.0 / f64::from(topo.h_internal_w_m2_k));
                cond_q_w[i] = u_eff * f64::from(topo.coupling_area_m2) * (temps[j] - temps[i]);
            }

            let thermal_mass_j_k = (f64::from(m.mass_density)
                * f64::from(topo.volume_m3)
                * f64::from(m.thermal_capacity))
            .max(1.0e-6);
            let t_next = (temps[i] + (q_total_w * f64::from(env.dt_s)) / thermal_mass_j_k)
                .clamp(50.0, 6_000.0) as f32;

            let mut m_out = m;
            m_out.temperature_k = t_next;
            next[i] = m_out;

            let mut e_solar_sum = 0.0f64;
            let mut rho_solar_sum = 0.0f64;
            let mut alpha_solar_sum = 0.0f64;
            let mut spec_rad = [0.0f32; 8];
            for b in 0..6 {
                let inc = f64::from(e_bands[b]);
                spec_rad[b] = (f64::from(opt.rho_band[b]) * inc * cos_t) as f32;
                e_solar_sum += inc;
                rho_solar_sum += f64::from(opt.rho_band[b]) * inc;
                alpha_solar_sum += f64::from(opt.alpha_band[b]) * inc;
            }
            let mwir_rad = planck_band_radiance_w_m2_sr_um(lam6, t_next) * opt.alpha_band[6];
            let lwir_rad = planck_band_radiance_w_m2_sr_um(lam7, t_next) * opt.alpha_band[7];
            spec_rad[6] = mwir_rad;
            spec_rad[7] = lwir_rad;

            // Dimensionally consistent S0 [W/m^2] = reflected flux [W/m^2] + hemispherical
            // band-integrated thermal exitance pi * delta_lambda * B_lambda [W/m^2].
            let thermal_exitance_w_m2 = core::f64::consts::PI
                * (f64::from(dlam6) * f64::from(mwir_rad) + f64::from(dlam7) * f64::from(lwir_rad));
            let s0_w_m2 = (p_refl_total + thermal_exitance_w_m2) as f32;

            let alpha_solar = if e_solar_sum > 1.0e-12 {
                (alpha_solar_sum / e_solar_sum) as f32
            } else {
                0.0
            };
            let rho_solar = if e_solar_sum > 1.0e-12 {
                (rho_solar_sum / e_solar_sum) as f32
            } else {
                0.0
            };

            let w_prev = waves[i];
            next_waves[i] = EmfWaveState {
                spectral_radiance: spec_rad,
                polarization_stokes: [s0_w_m2, 0.0, 0.0, 0.0],
                phase_coherence: w_prev.phase_coherence,
                scattering_albedo: rho_solar,
                extinction_coeff: w_prev.extinction_coeff,
                refractive_index_real: w_prev.refractive_index_real,
                absorbed_power_w_m2: p_abs as f32,
                solar_band_absorptance: alpha_solar,
                thermal_lwir_emissivity: opt.alpha_band[7],
                waveband_profile_id: env.waveband_profile_id,
            };
        }

        for i in 0..n {
            if (topology[i].flags & THERMAL_NODE_FLAG_COUPLED_NEIGHBOR) != 0 {
                let j = topology[i].coupled_node_index as usize;
                let pair_j = (cond_q_w[i] + cond_q_w[j]).abs() * f64::from(env.dt_s);
                max_pair_residual_j = max_pair_residual_j.max(pair_j);
            }
        }
        core::mem::swap(&mut cur, &mut next);
        core::mem::swap(&mut waves, &mut next_waves);
    }

    Ok((cur, waves, max_pair_residual_j))
}

/// Continuous-time `f64` 4th-order Runge-Kutta reference integrator (10x sub-stepped) to report
/// genuine time-discretization accuracy of the GPU Euler solver.
pub fn solve_thermal_emf_rk4_continuous(
    matter_init: &[Matter64Record],
    optical: &[SpectralOpticalBands],
    waves_init: &[EmfWaveState],
    topology: &[ThermalNodeTopology],
    env: ThermalEnvUniform,
    total_duration_s: f64,
    rk4_steps: u32,
) -> Result<Vec<f64>, SpectralConservationError> {
    if rk4_steps == 0 || !total_duration_s.is_finite() || total_duration_s <= 0.0 {
        return Err(SpectralConservationError::InvalidStepCount);
    }
    validate_thermal_emf_inputs(matter_init, optical, waves_init, topology, &env)?;
    let n = matter_init.len();
    let h = total_duration_s / f64::from(rk4_steps);
    let mut y: Vec<f64> = matter_init
        .iter()
        .map(|m| f64::from(m.temperature_k))
        .collect();
    let caps: Vec<f64> = (0..n)
        .map(|i| {
            (f64::from(matter_init[i].mass_density)
                * f64::from(topology[i].volume_m3)
                * f64::from(matter_init[i].thermal_capacity))
            .max(1.0e-6)
        })
        .collect();

    let deriv = |state: &[f64]| -> Vec<f64> {
        (0..n)
            .map(|i| {
                let (q, _, _, _) =
                    eval_node_heat_rate_w(i, state, matter_init, optical, topology, &env);
                q / caps[i]
            })
            .collect()
    };

    for _ in 0..rk4_steps {
        let k1 = deriv(&y);
        let y2: Vec<f64> = (0..n).map(|i| y[i] + 0.5 * h * k1[i]).collect();
        let k2 = deriv(&y2);
        let y3: Vec<f64> = (0..n).map(|i| y[i] + 0.5 * h * k2[i]).collect();
        let k3 = deriv(&y3);
        let y4: Vec<f64> = (0..n).map(|i| y[i] + h * k3[i]).collect();
        let k4 = deriv(&y4);
        for i in 0..n {
            y[i] = (y[i] + (h / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]))
                .clamp(50.0, 6_000.0);
        }
    }
    Ok(y)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_coupled_pair() -> (
        [Matter64Record; 2],
        [SpectralOpticalBands; 2],
        [EmfWaveState; 2],
        [ThermalNodeTopology; 2],
        ThermalEnvUniform,
    ) {
        let panel = WaveMatterPreset::carbon_black_enamel_panel();
        let water = WaveMatterPreset::liquid_water_interior();
        let topo = [
            ThermalNodeTopology {
                thickness_m: 0.002,
                area_m2: 0.25,
                volume_m3: 0.0005,
                cos_solar_incidence: 1.0,
                h_conv_w_m2_k: 10.0,
                h_internal_w_m2_k: 45.0,
                coupled_node_index: 1,
                flags: THERMAL_NODE_FLAG_EXPOSED_SURFACE | THERMAL_NODE_FLAG_COUPLED_NEIGHBOR,
                coupling_area_m2: 0.25,
                pad0: 0,
                pad1: 0,
                pad2: 0,
            },
            ThermalNodeTopology {
                thickness_m: 0.025,
                area_m2: 0.25,
                volume_m3: 0.00625,
                cos_solar_incidence: 0.0,
                h_conv_w_m2_k: 0.0,
                h_internal_w_m2_k: 45.0,
                coupled_node_index: 0,
                flags: THERMAL_NODE_FLAG_COUPLED_NEIGHBOR,
                coupling_area_m2: 0.25,
                pad0: 0,
                pad1: 0,
                pad2: 0,
            },
        ];
        let env = ThermalEnvUniform::new_solar_1000(DEFAULT_AMBIENT_TEMP_K, 278.15, 5.0, 2);
        (
            [panel.matter, water.matter],
            [panel.optical, water.optical],
            [panel.initial_wave, water.initial_wave],
            topo,
            env,
        )
    }

    #[test]
    fn frozen_abi_sizes_alignments_and_offsets_match_spec() {
        assert_eq!(core::mem::size_of::<Matter64Record>(), 64);
        assert_eq!(core::mem::align_of::<Matter64Record>(), 64);
        assert_eq!(core::mem::offset_of!(Matter64Record, mass_density), 0);
        assert_eq!(core::mem::offset_of!(Matter64Record, thermal_capacity), 20);
        assert_eq!(
            core::mem::offset_of!(Matter64Record, thermal_conductivity),
            24
        );
        assert_eq!(
            core::mem::offset_of!(Matter64Record, biochemical_marker_id),
            32
        );
        assert_eq!(core::mem::offset_of!(Matter64Record, temperature_k), 56);
        assert_eq!(
            core::mem::offset_of!(Matter64Record, thermal_emissivity_lwir),
            60
        );

        assert_eq!(core::mem::size_of::<EmfWaveState>(), 80);
        assert_eq!(core::mem::align_of::<EmfWaveState>(), 16);
        assert_eq!(core::mem::offset_of!(EmfWaveState, spectral_radiance), 0);
        assert_eq!(core::mem::offset_of!(EmfWaveState, polarization_stokes), 32);
        assert_eq!(core::mem::offset_of!(EmfWaveState, phase_coherence), 48);
        assert_eq!(core::mem::offset_of!(EmfWaveState, absorbed_power_w_m2), 64);
        assert_eq!(
            core::mem::offset_of!(EmfWaveState, solar_band_absorptance),
            68
        );
        assert_eq!(
            core::mem::offset_of!(EmfWaveState, thermal_lwir_emissivity),
            72
        );
        assert_eq!(core::mem::offset_of!(EmfWaveState, waveband_profile_id), 76);
        assert_eq!(core::mem::size_of::<ThermalEnvUniform>(), 112);
    }

    #[test]
    fn matter64_validate_rejects_nan_inf_and_out_of_range_constitutive_fields() {
        let base = Matter64Record::default();
        assert!(base.validate().is_ok());

        let mut bad_eps = base;
        bad_eps.dielectric_permittivity = 0.5;
        assert!(matches!(
            bad_eps.validate(),
            Err(SpectralConservationError::InvalidMatterParameter {
                field: "dielectric_permittivity",
                ..
            })
        ));

        let mut bad_nu = base;
        bad_nu.poisson_ratio = 0.6;
        assert!(matches!(
            bad_nu.validate(),
            Err(SpectralConservationError::InvalidMatterParameter {
                field: "poisson_ratio",
                ..
            })
        ));

        let mut bad_nu_lo = base;
        bad_nu_lo.poisson_ratio = -1.0;
        assert!(bad_nu_lo.validate().is_err());

        let mut nan_e = base;
        nan_e.youngs_modulus = f32::NAN;
        assert!(nan_e.validate().is_err());

        let mut inf_g = base;
        inf_g.shear_modulus = f32::INFINITY;
        assert!(inf_g.validate().is_err());

        let mut neg_yield = base;
        neg_yield.yield_strength = -1.0;
        assert!(neg_yield.validate().is_err());

        let mut neg_vs = base;
        neg_vs.acoustic_velocity_shear = -10.0;
        assert!(neg_vs.validate().is_err());

        let mut neg_vb = base;
        neg_vb.acoustic_velocity_bulk = -10.0;
        assert!(neg_vb.validate().is_err());

        let mut neg_eta = base;
        neg_eta.damping_loss_factor = -0.01;
        assert!(neg_eta.validate().is_err());
    }

    #[test]
    fn stokes_s0_dimensional_consistency_optical_n_preservation_and_custom_wavebands() {
        let (matter, optical, waves, topo, env) = sample_coupled_pair();
        let (_m_out, w_out, pair_res) =
            solve_thermal_emf_reference(&matter, &optical, &waves, &topo, env, 10).unwrap();
        assert!(pair_res < 1e-12);
        // Water optical refractive index n=1.333 must NOT be overwritten by sqrt(80.1)=8.95!
        assert!((w_out[1].refractive_index_real - 1.333).abs() < 1e-6);
        assert!((w_out[0].refractive_index_real - 1.56).abs() < 1e-6);

        // Dimensional consistency of Stokes S0 [W/m^2]:
        let [_, dlam6, _, dlam7] = env.thermal_band_params;
        let refl_sum: f32 = w_out[0].spectral_radiance[0..6].iter().sum();
        let emit_flux = core::f32::consts::PI
            * (dlam6 * w_out[0].spectral_radiance[6] + dlam7 * w_out[0].spectral_radiance[7]);
        assert!(
            (w_out[0].polarization_stokes[0] - (refl_sum + emit_flux)).abs() < 1e-3,
            "S0 must equal reflected irradiance + pi*delta_lambda*L_thermal in W/m^2"
        );

        // Custom waveband profile shifts Planck emission wavelength away from 4/11 um.
        let far_ir_profile = WavebandProfile::custom(
            9,
            [
                (0.28, 0.38),
                (0.38, 0.49),
                (0.49, 0.58),
                (0.58, 0.78),
                (0.78, 1.40),
                (1.40, 2.50),
                (15.0, 25.0),
                (40.0, 60.0),
            ],
        )
        .unwrap();
        let custom_env = env.with_waveband_profile(&far_ir_profile).unwrap();
        let (_, w_custom, _) =
            solve_thermal_emf_reference(&matter, &optical, &waves, &topo, custom_env, 10).unwrap();
        assert_eq!(w_custom[0].waveband_profile_id, 9);
        assert!(
            (w_custom[0].spectral_radiance[7] - w_out[0].spectral_radiance[7]).abs() > 5.0,
            "custom 50 um band Planck emission must differ sharply from 11 um LWIR"
        );

        // Directed thermal bands inc_hi.zw and transmittance tau strictly conserve 8-band energy.
        let mut ext_env = env;
        ext_env.incident_irradiance_hi[2] = 120.0;
        ext_env.incident_irradiance_hi[3] = 80.0;
        let leaf = WaveMatterPreset::foliage_leaf();
        let temps = [f64::from(leaf.matter.temperature_k)];
        let single_topo = [ThermalNodeTopology {
            coupled_node_index: THERMAL_NODE_UNCOUPLED,
            flags: THERMAL_NODE_FLAG_EXPOSED_SURFACE,
            h_internal_w_m2_k: 0.0,
            coupling_area_m2: 0.0,
            ..topo[0]
        }];
        let (_, p_abs, p_refl, p_trans) = eval_node_heat_rate_w(
            0,
            &temps,
            &[leaf.matter],
            &[leaf.optical],
            &single_topo,
            &ext_env,
        );
        let inc_total: f64 = ext_env.incident_bands().iter().map(|&v| f64::from(v)).sum();
        assert!(p_trans > 100.0);
        assert!((p_refl + p_trans + p_abs - inc_total).abs() < 1e-3);
    }

    #[test]
    fn reference_solver_fails_closed_on_invalid_topology_env_and_kirchhoff_mismatch() {
        let (matter, optical, waves, topo, env) = sample_coupled_pair();

        // dt_s <= 0
        let mut bad_dt = env;
        bad_dt.dt_s = 0.0;
        assert!(matches!(
            solve_thermal_emf_reference(&matter, &optical, &waves, &topo, bad_dt, 1),
            Err(SpectralConservationError::InvalidEnvironment { field: "dt_s", .. })
        ));

        // OOB neighbor
        let mut bad_oob = topo;
        bad_oob[0].coupled_node_index = 99;
        assert!(matches!(
            solve_thermal_emf_reference(&matter, &optical, &waves, &bad_oob, env, 1),
            Err(SpectralConservationError::InvalidTopology {
                node: 0,
                field: "coupled_node_index"
            })
        ));

        // Self neighbor
        let mut bad_self = topo;
        bad_self[0].coupled_node_index = 0;
        assert!(matches!(
            solve_thermal_emf_reference(&matter, &optical, &waves, &bad_self, env, 1),
            Err(SpectralConservationError::InvalidTopology {
                node: 0,
                field: "coupled_node_index"
            })
        ));

        // One-way coupling
        let mut one_way = topo;
        one_way[1].flags = 0;
        assert!(matches!(
            solve_thermal_emf_reference(&matter, &optical, &waves, &one_way, env, 1),
            Err(SpectralConservationError::AsymmetricCoupling {
                node: 0,
                neighbor: 1
            })
        ));

        // Asymmetric coupling area
        let mut asym_area = topo;
        asym_area[1].coupling_area_m2 = 0.50;
        assert!(matches!(
            solve_thermal_emf_reference(&matter, &optical, &waves, &asym_area, env, 1),
            Err(SpectralConservationError::AsymmetricCoupling {
                node: 0,
                neighbor: 1
            })
        ));

        // Kirchhoff mismatch on ingest
        let mut bad_k = matter;
        bad_k[0].thermal_emissivity_lwir = 0.20;
        assert!(matches!(
            solve_thermal_emf_reference(&bad_k, &optical, &waves, &topo, env, 1),
            Err(SpectralConservationError::KirchhoffMismatch { node: 0 })
        ));

        // Slice length mismatch returns Err (never panics)
        assert_eq!(
            solve_thermal_emf_reference(&matter[..1], &optical, &waves, &topo, env, 1),
            Err(SpectralConservationError::SliceLengthMismatch)
        );
    }

    #[test]
    fn multi_kingdom_wave_matter_presets_validate_and_conserve_energy() {
        for slug in [
            "fungal_chitin_sporocarp",
            "lichen_bryophyte_thallus",
            "aquatic_kelp_macrophyte",
            "succulent_hydrenchyma",
        ] {
            let p = WaveMatterPreset::by_name(slug).expect("preset registered");
            assert_eq!(p.name, slug);
            p.matter.validate().expect("matter valid");
            p.optical.validate().expect("optical valid");
            p.initial_wave.validate().expect("initial wave valid");
            let lwir = p.optical.lwir_emissivity();
            assert!((p.matter.thermal_emissivity_lwir - lwir).abs() <= KIRCHHOFF_PARITY_TOLERANCE);
            assert!(
                (p.initial_wave.thermal_lwir_emissivity - lwir).abs() <= KIRCHHOFF_PARITY_TOLERANCE
            );
        }
        let fungi = WaveMatterPreset::fungal_chitin_sporocarp();
        let rgb = fungi.optical.visible_linear_rgb();
        assert!(
            rgb[0] > rgb[1] && rgb[1] > rgb[2],
            "fungal chitin sporocarp must be warm cream/ochre, not chlorophyll green"
        );
    }
}
