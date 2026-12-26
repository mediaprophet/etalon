use bytemuck::{Pod, Zeroable};

use super::{AquaConfigError, AquaRegime, BioGeoOpticalConstituents};

pub const DEFAULT_HERO_WAVELENGTHS_NM: [f32; 4] = [650.0, 555.0, 485.0, 425.0];
pub const SPEED_OF_LIGHT_M_S: f32 = 299_792_458.0;

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum EmfSpectrumBand {
    #[default]
    PhotopicVisible = 0,
    RadioMicrowave = 1,
    ThermalInfrared = 2,
    UltravioletFluorescence = 3,
}

impl EmfSpectrumBand {
    pub const fn from_id(id: u32) -> Self {
        match id {
            0 => Self::PhotopicVisible,
            1 => Self::RadioMicrowave,
            2 => Self::ThermalInfrared,
            _ => Self::UltravioletFluorescence,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct AquaEnvironmentUniform {
    /// `[cdom_tannin_g_m3, tripton_clay_g_m3, chlorophyll_mg_m3, dissolved_air_fraction]`
    pub constituents: [f32; 4],
    /// `[water_temp_c, salinity_psu, env_air_ior, atm_pressure_kpa]`
    pub thermo_env: [f32; 4],
    /// `[emf_band_id, stokes_polarizer_gain, stokes_analyzer_angle_rad, fizeau_drag_gain]`
    pub emf_control: [f32; 4],
    /// `[thin_film_nm, thin_film_ior, bioluminescence_gain, ice_cover]`
    pub surface_films: [f32; 4],
    /// `[rain_intensity, wind_speed_m_s, wind_gustiness, wind_angle_rad]`
    pub weather: [f32; 4],
    /// `[cascade_gain, plunge_pool_y, plunge_pool_radius_m, bathymetry_depth_scale]`
    pub hydraulics: [f32; 4],
    /// 4 stratified hero EMF wavelengths in nanometers `[380.0, 750.0]`.
    pub hero_wavelengths_nm: [f32; 4],
    /// `[tributary_turbidity_g_m3, tributary_cdom_g_m3, confluence_offset_m, confluence_sharpness]`
    pub confluence: [f32; 4],
    pub reserved: [[f32; 4]; 8],
}

const _: () = {
    assert!(core::mem::size_of::<AquaEnvironmentUniform>() == 256);
};

impl Default for AquaEnvironmentUniform {
    fn default() -> Self {
        Self::for_regime(AquaRegime::Auto)
    }
}

impl AquaEnvironmentUniform {
    pub const fn for_regime(regime: AquaRegime) -> Self {
        let bio = regime.optics_preset();
        let aeration = match regime {
            AquaRegime::Rapids => 0.88,
            AquaRegime::Surf => 0.72,
            AquaRegime::RushingWater => 0.56,
            AquaRegime::RunningWater => 0.25,
            AquaRegime::Ocean => 0.22,
            _ => 0.08,
        };
        let (wind_speed, gustiness) = match regime {
            AquaRegime::Ocean => (9.5, 0.55),
            AquaRegime::Surf => (8.0, 0.50),
            AquaRegime::Waves => (6.5, 0.62),
            AquaRegime::River | AquaRegime::Auto => (2.8, 0.40),
            _ => (1.6, 0.25),
        };
        Self {
            constituents: [
                bio.cdom_tannin_conc,
                bio.tripton_clay_silt_conc,
                bio.chlorophyll_conc,
                aeration,
            ],
            thermo_env: [bio.water_temp_c, bio.salinity_psu, 1.000_293, 101.325],
            emf_control: [0.0, 0.0, 0.0, 1.0],
            surface_films: [0.0, 1.46, 0.0, 0.0],
            weather: [0.0, wind_speed, gustiness, 0.52],
            hydraulics: [1.0, -1.0e6, 0.0, 1.0],
            hero_wavelengths_nm: DEFAULT_HERO_WAVELENGTHS_NM,
            confluence: [0.0, 0.0, 0.0, 0.0],
            reserved: [[0.0; 4]; 8],
        }
    }

    pub const fn eucalyptus_blackwater() -> Self {
        let bio = BioGeoOpticalConstituents::eucalyptus_blackwater();
        let mut out = Self::for_regime(AquaRegime::River);
        out.constituents = [
            bio.cdom_tannin_conc,
            bio.tripton_clay_silt_conc,
            bio.chlorophyll_conc,
            0.03,
        ];
        out.thermo_env[0] = bio.water_temp_c;
        out.surface_films[0] = 280.0;
        out
    }

    pub const fn alluvial_clay_flood() -> Self {
        let bio = BioGeoOpticalConstituents::gold_mining_damaged_river();
        let mut out = Self::for_regime(AquaRegime::RushingWater);
        out.constituents = [
            bio.cdom_tannin_conc,
            bio.tripton_clay_silt_conc,
            bio.chlorophyll_conc,
            0.35,
        ];
        out.thermo_env[0] = bio.water_temp_c;
        out
    }

    pub const fn intact_armored_stream() -> Self {
        let bio = BioGeoOpticalConstituents::intact_armored_stream();
        let mut out = Self::for_regime(AquaRegime::Creek);
        out.constituents = [
            bio.cdom_tannin_conc,
            bio.tripton_clay_silt_conc,
            bio.chlorophyll_conc,
            0.12,
        ];
        out.thermo_env[0] = bio.water_temp_c;
        out
    }

    pub const fn bioluminescent_surf() -> Self {
        let mut out = Self::for_regime(AquaRegime::Surf);
        out.surface_films[2] = 1.0;
        out
    }

    pub const fn alpine_border_ice() -> Self {
        let mut out = Self::for_regime(AquaRegime::RunningWater);
        out.thermo_env[0] = 0.5;
        out.surface_films[3] = 0.65;
        out
    }

    pub const fn monsoon_storm() -> Self {
        let mut out = Self::for_regime(AquaRegime::Waves);
        out.weather = [0.92, 14.5, 0.78, 0.64];
        out
    }

    pub fn with_emf_band(
        mut self,
        band: EmfSpectrumBand,
        stokes_polarizer_gain: f32,
        analyzer_angle_rad: f32,
    ) -> Result<Self, AquaConfigError> {
        if !stokes_polarizer_gain.is_finite() || !analyzer_angle_rad.is_finite() {
            return Err(AquaConfigError::NonFiniteParameter);
        }
        self.emf_control[0] = (band as u32) as f32;
        self.emf_control[1] = stokes_polarizer_gain.clamp(0.0, 1.0);
        self.emf_control[2] = analyzer_angle_rad;
        Ok(self)
    }

    pub fn with_weather(
        mut self,
        rain_intensity: f32,
        wind_speed_m_s: f32,
        wind_gustiness: f32,
        wind_angle_rad: f32,
    ) -> Result<Self, AquaConfigError> {
        if !rain_intensity.is_finite()
            || !wind_speed_m_s.is_finite()
            || !wind_gustiness.is_finite()
            || !wind_angle_rad.is_finite()
        {
            return Err(AquaConfigError::NonFiniteParameter);
        }
        self.weather = [
            rain_intensity.clamp(0.0, 1.0),
            wind_speed_m_s.max(0.0),
            wind_gustiness.clamp(0.0, 1.0),
            wind_angle_rad,
        ];
        Ok(self)
    }

    pub fn with_cascade(
        mut self,
        cascade_gain: f32,
        plunge_pool_y: f32,
        plunge_pool_radius_m: f32,
    ) -> Result<Self, AquaConfigError> {
        if !cascade_gain.is_finite()
            || !plunge_pool_y.is_finite()
            || !plunge_pool_radius_m.is_finite()
        {
            return Err(AquaConfigError::NonFiniteParameter);
        }
        self.hydraulics[0] = cascade_gain.max(0.0);
        self.hydraulics[1] = plunge_pool_y;
        self.hydraulics[2] = plunge_pool_radius_m.max(0.0);
        Ok(self)
    }

    pub fn with_surface_films(
        mut self,
        thin_film_nm: f32,
        bioluminescence_gain: f32,
        ice_cover: f32,
    ) -> Result<Self, AquaConfigError> {
        if !thin_film_nm.is_finite() || !bioluminescence_gain.is_finite() || !ice_cover.is_finite()
        {
            return Err(AquaConfigError::NonFiniteParameter);
        }
        self.surface_films[0] = thin_film_nm.clamp(0.0, 1200.0);
        self.surface_films[2] = bioluminescence_gain.max(0.0);
        self.surface_films[3] = ice_cover.clamp(0.0, 1.0);
        Ok(self)
    }

    pub fn with_confluence(
        mut self,
        tributary_turbidity_g_m3: f32,
        tributary_cdom_g_m3: f32,
        confluence_offset_m: f32,
        confluence_sharpness: f32,
    ) -> Result<Self, AquaConfigError> {
        if !tributary_turbidity_g_m3.is_finite()
            || !tributary_cdom_g_m3.is_finite()
            || !confluence_offset_m.is_finite()
            || !confluence_sharpness.is_finite()
        {
            return Err(AquaConfigError::NonFiniteParameter);
        }
        self.confluence = [
            tributary_turbidity_g_m3.max(0.0),
            tributary_cdom_g_m3.max(0.0),
            confluence_offset_m,
            confluence_sharpness.max(0.0),
        ];
        Ok(self)
    }
}

/// Quan & Fry (1995) empirical dispersive refractive index of natural water $n_w(\lambda, T, S)$.
#[inline]
pub fn quan_fry_water_ior(lambda_nm: f32, temp_c: f32, salinity_psu: f32) -> f32 {
    let l = lambda_nm.clamp(350.0, 800.0);
    let t = temp_c.clamp(-2.0, 40.0);
    let s = salinity_psu.clamp(0.0, 45.0);
    let t2 = t * t;
    let inv_l = 1.0 / l;
    let inv_l2 = inv_l * inv_l;
    let inv_l3 = inv_l2 * inv_l;
    1.31405 + (1.779e-4 - 1.05e-6 * t + 1.6e-8 * t2) * s - 2.02e-6 * t2
        + (15.868 + 0.01155 * s - 0.00423 * t) * inv_l
        - 4382.0 * inv_l2
        + 1.1455e6 * inv_l3
}

/// Spectral dispersion derivative $\partial n_w / \partial \lambda$ in $\text{nm}^{-1}$.
#[inline]
pub fn quan_fry_dispersion_slope_per_nm(lambda_nm: f32, temp_c: f32, salinity_psu: f32) -> f32 {
    let l = lambda_nm.clamp(350.0, 800.0);
    let t = temp_c.clamp(-2.0, 40.0);
    let s = salinity_psu.clamp(0.0, 45.0);
    let inv_l2 = 1.0 / (l * l);
    let inv_l3 = inv_l2 / l;
    let inv_l4 = inv_l2 * inv_l2;
    -(15.868 + 0.01155 * s - 0.00423 * t) * inv_l2 + 8764.0 * inv_l3 - 3.4365e6 * inv_l4
}

/// Fresnel-Fizeau moving-dielectric drag coefficient $\alpha_F(\lambda) = 1 - 1/n^2 - (\lambda/n)(dn/d\lambda)$.
#[inline]
pub fn fizeau_drag_coefficient(lambda_nm: f32, temp_c: f32, salinity_psu: f32) -> f32 {
    let n = quan_fry_water_ior(lambda_nm, temp_c, salinity_psu);
    let dn_dl = quan_fry_dispersion_slope_per_nm(lambda_nm, temp_c, salinity_psu);
    1.0 - 1.0 / (n * n) - (lambda_nm / n) * dn_dl
}

/// Effective EMF wavelength under moving-fluid Fizeau drag and acoustic/capillary dispersion scaling.
#[inline]
pub fn fizeau_shifted_wavelength_nm(
    lambda_nm: f32,
    temp_c: f32,
    salinity_psu: f32,
    flow_dot_ray_m_s: f32,
    effective_phase_scale: f32,
) -> f32 {
    let n = quan_fry_water_ior(lambda_nm, temp_c, salinity_psu);
    let alpha = fizeau_drag_coefficient(lambda_nm, temp_c, salinity_psu);
    let v_phase = SPEED_OF_LIGHT_M_S / n;
    let delta_frac = -(alpha * flow_dot_ray_m_s * effective_phase_scale) / v_phase;
    (lambda_nm * (1.0 + delta_frac.clamp(-0.18, 0.18))).clamp(380.0, 750.0)
}

/// Exact Maxwell s/p Fresnel power reflectances `(r_s, r_p)` and reflected Stokes vector `[I, Q, U, V]`.
#[inline]
pub fn maxwell_fresnel_stokes(cos_theta_i: f32, n_env: f32, n_water: f32) -> (f32, f32, [f32; 4]) {
    let ci = cos_theta_i.clamp(0.0, 1.0);
    let n1 = n_env.max(1.0e-4);
    let n2 = n_water.max(1.0e-4);
    let sin2_i = (1.0 - ci * ci).max(0.0);
    let ratio = n1 / n2;
    let sin2_t = ratio * ratio * sin2_i;
    if sin2_t >= 1.0 {
        return (1.0, 1.0, [1.0, 0.0, 0.0, 0.0]);
    }
    let ct = (1.0 - sin2_t).max(0.0).sqrt();
    let rs_num = n1 * ci - n2 * ct;
    let rs_den = (n1 * ci + n2 * ct).max(1.0e-6);
    let rp_num = n2 * ci - n1 * ct;
    let rp_den = (n2 * ci + n1 * ct).max(1.0e-6);
    let r_s = ((rs_num / rs_den) * (rs_num / rs_den)).clamp(0.0, 1.0);
    let r_p = ((rp_num / rp_den) * (rp_num / rp_den)).clamp(0.0, 1.0);
    let stokes_i = 0.5 * (r_s + r_p);
    let stokes_q = 0.5 * (r_s - r_p);
    (r_s, r_p, [stokes_i, stokes_q, 0.0, 0.0])
}
