use core::f32::consts::TAU;

use super::{BioGeoOpticalConstituents, GerstnerWave, SimdGerstnerSpectrum};

pub const FLOW_ANGLE_BIAS: f32 = 10.0;

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum AquaRegime {
    #[default]
    Auto = 0,
    Creek = 1,
    River = 2,
    RunningWater = 3,
    RushingWater = 4,
    Rapids = 5,
    Waves = 6,
    Ocean = 7,
    Surf = 8,
    Underwater = 9,
}

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum AquaQualityTier {
    Lower = 0,
    #[default]
    Balanced = 1,
    Cinematic = 2,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AquaConfigError {
    InvalidRegimeId(u32),
    UnknownRegimeName,
    NonFiniteParameter,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WaterUniformPod {
    pub colour_alpha: [f32; 4],
    pub wave: [f32; 4],
    pub quality: [f32; 4],
    pub viewport: [f32; 4],
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AquaSurfacePreset {
    pub regime: AquaRegime,
    pub colour_alpha: [f32; 4],
    pub wave_amplitude: f32,
    pub wave_frequency: f32,
    pub reflection: f32,
    pub foam: f32,
    pub shore_response: f32,
}

impl AquaQualityTier {
    pub const fn from_u32(tier: u32) -> Self {
        match tier {
            0 => Self::Lower,
            1 => Self::Balanced,
            _ => Self::Cinematic,
        }
    }

    pub const fn factors(self) -> (f32, f32, f32) {
        match self {
            Self::Lower => (0.20, 0.45, 0.55),
            Self::Balanced => (0.65, 0.80, 0.85),
            Self::Cinematic => (1.00, 1.00, 1.00),
        }
    }
}

impl AquaRegime {
    pub const ALL: [Self; 10] = [
        Self::Auto,
        Self::Creek,
        Self::River,
        Self::RunningWater,
        Self::RushingWater,
        Self::Rapids,
        Self::Waves,
        Self::Ocean,
        Self::Surf,
        Self::Underwater,
    ];

    pub const fn from_id(id: u32) -> Result<Self, AquaConfigError> {
        match id {
            0 => Ok(Self::Auto),
            1 => Ok(Self::Creek),
            2 => Ok(Self::River),
            3 => Ok(Self::RunningWater),
            4 => Ok(Self::RushingWater),
            5 => Ok(Self::Rapids),
            6 => Ok(Self::Waves),
            7 => Ok(Self::Ocean),
            8 => Ok(Self::Surf),
            9 => Ok(Self::Underwater),
            other => Err(AquaConfigError::InvalidRegimeId(other)),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Creek => "creek",
            Self::River => "river",
            Self::RunningWater => "running_water",
            Self::RushingWater => "rushing_water",
            Self::Rapids => "rapids",
            Self::Waves => "waves",
            Self::Ocean => "ocean",
            Self::Surf => "surf",
            Self::Underwater => "underwater",
        }
    }

    pub fn parse(name: &str) -> Result<Self, AquaConfigError> {
        match name.trim() {
            "auto" | "default" => Ok(Self::Auto),
            "creek" | "stream" | "brook" => Ok(Self::Creek),
            "river" => Ok(Self::River),
            "running" | "running_water" | "running-water" => Ok(Self::RunningWater),
            "rushing" | "rushing_water" | "rushing-water" | "torrent" => Ok(Self::RushingWater),
            "rapids" | "whitewater" => Ok(Self::Rapids),
            "waves" | "lake_waves" | "bay" => Ok(Self::Waves),
            "ocean" | "ocean_water" | "ocean-water" | "sea" => Ok(Self::Ocean),
            "surf" | "breakers" | "shorebreak" => Ok(Self::Surf),
            "underwater" | "under-water" | "under_water" | "submerged" => Ok(Self::Underwater),
            _ => Err(AquaConfigError::UnknownRegimeName),
        }
    }

    pub const fn surface_preset(self) -> AquaSurfacePreset {
        match self {
            Self::Auto => AquaSurfacePreset {
                regime: self,
                colour_alpha: [0.08, 0.34, 0.52, 0.72],
                wave_amplitude: 0.025,
                wave_frequency: 2.0,
                reflection: 0.42,
                foam: 0.60,
                shore_response: 0.72,
            },
            Self::Creek => AquaSurfacePreset {
                regime: self,
                colour_alpha: [0.14, 0.38, 0.34, 0.56],
                wave_amplitude: 0.012,
                wave_frequency: 3.4,
                reflection: 0.36,
                foam: 0.38,
                shore_response: 0.82,
            },
            Self::River => AquaSurfacePreset {
                regime: self,
                colour_alpha: [0.09, 0.29, 0.27, 0.74],
                wave_amplitude: 0.028,
                wave_frequency: 1.9,
                reflection: 0.46,
                foam: 0.48,
                shore_response: 0.76,
            },
            Self::RunningWater => AquaSurfacePreset {
                regime: self,
                colour_alpha: [0.11, 0.39, 0.42, 0.68],
                wave_amplitude: 0.024,
                wave_frequency: 2.9,
                reflection: 0.40,
                foam: 0.58,
                shore_response: 0.80,
            },
            Self::RushingWater => AquaSurfacePreset {
                regime: self,
                colour_alpha: [0.16, 0.44, 0.48, 0.78],
                wave_amplitude: 0.048,
                wave_frequency: 3.6,
                reflection: 0.34,
                foam: 0.82,
                shore_response: 0.90,
            },
            Self::Rapids => AquaSurfacePreset {
                regime: self,
                colour_alpha: [0.22, 0.49, 0.52, 0.86],
                wave_amplitude: 0.085,
                wave_frequency: 4.2,
                reflection: 0.30,
                foam: 0.98,
                shore_response: 1.00,
            },
            Self::Waves => AquaSurfacePreset {
                regime: self,
                colour_alpha: [0.07, 0.33, 0.54, 0.76],
                wave_amplitude: 0.075,
                wave_frequency: 1.45,
                reflection: 0.52,
                foam: 0.56,
                shore_response: 0.74,
            },
            Self::Ocean => AquaSurfacePreset {
                regime: self,
                colour_alpha: [0.03, 0.22, 0.46, 0.86],
                wave_amplitude: 0.160,
                wave_frequency: 0.85,
                reflection: 0.60,
                foam: 0.68,
                shore_response: 0.78,
            },
            Self::Surf => AquaSurfacePreset {
                regime: self,
                colour_alpha: [0.06, 0.38, 0.50, 0.82],
                wave_amplitude: 0.135,
                wave_frequency: 1.15,
                reflection: 0.50,
                foam: 0.94,
                shore_response: 1.00,
            },
            Self::Underwater => AquaSurfacePreset {
                regime: self,
                colour_alpha: [0.04, 0.36, 0.58, 0.78],
                wave_amplitude: 0.065,
                wave_frequency: 1.30,
                reflection: 0.65,
                foam: 0.32,
                shore_response: 0.45,
            },
        }
    }

    pub const fn optics_preset(self) -> BioGeoOpticalConstituents {
        match self {
            Self::Creek => BioGeoOpticalConstituents::intact_armored_stream(),
            Self::River => BioGeoOpticalConstituents {
                cdom_tannin_conc: 3.2,
                tripton_clay_silt_conc: 1.4,
                chlorophyll_conc: 0.9,
                salinity_psu: 0.0,
                water_temp_c: 17.0,
            },
            Self::RunningWater => BioGeoOpticalConstituents {
                cdom_tannin_conc: 0.8,
                tripton_clay_silt_conc: 0.45,
                chlorophyll_conc: 0.25,
                salinity_psu: 0.0,
                water_temp_c: 14.0,
            },
            Self::RushingWater => BioGeoOpticalConstituents {
                cdom_tannin_conc: 0.6,
                tripton_clay_silt_conc: 2.8,
                chlorophyll_conc: 0.15,
                salinity_psu: 0.0,
                water_temp_c: 12.0,
            },
            Self::Rapids => BioGeoOpticalConstituents {
                cdom_tannin_conc: 0.5,
                tripton_clay_silt_conc: 6.5,
                chlorophyll_conc: 0.10,
                salinity_psu: 0.0,
                water_temp_c: 11.0,
            },
            Self::Waves => BioGeoOpticalConstituents {
                cdom_tannin_conc: 0.45,
                tripton_clay_silt_conc: 0.30,
                chlorophyll_conc: 0.40,
                salinity_psu: 18.0,
                water_temp_c: 18.0,
            },
            Self::Ocean | Self::Underwater => BioGeoOpticalConstituents {
                cdom_tannin_conc: 0.12,
                tripton_clay_silt_conc: 0.08,
                chlorophyll_conc: 0.22,
                salinity_psu: 35.0,
                water_temp_c: 19.0,
            },
            Self::Surf => BioGeoOpticalConstituents {
                cdom_tannin_conc: 0.25,
                tripton_clay_silt_conc: 1.80,
                chlorophyll_conc: 0.35,
                salinity_psu: 34.5,
                water_temp_c: 20.0,
            },
            Self::Auto => BioGeoOpticalConstituents {
                cdom_tannin_conc: 0.8,
                tripton_clay_silt_conc: 0.5,
                chlorophyll_conc: 0.3,
                salinity_psu: 0.0,
                water_temp_c: 18.0,
            },
        }
    }

    pub fn gerstner_preset(self, sea_level: f32, flow_angle_rad: f32) -> SimdGerstnerSpectrum {
        let angle = if flow_angle_rad.is_finite() {
            flow_angle_rad
        } else {
            0.6435011
        };
        let (dx, dz) = (angle.cos(), angle.sin());
        let (cx, cz) = (-dz, dx);
        let preset = self.surface_preset();
        let amp = preset.wave_amplitude;
        let base_len = (6.2831855 / preset.wave_frequency.max(0.2)).clamp(0.6, 48.0);
        let steep = match self {
            Self::Ocean | Self::Surf => 0.52,
            Self::Waves | Self::Rapids => 0.40,
            Self::RushingWater => 0.32,
            _ => 0.20,
        };
        let mut spectrum = SimdGerstnerSpectrum {
            waves: [GerstnerWave::default(); 8],
            active_waves: 4,
            sea_level,
        };
        spectrum.waves[0] = GerstnerWave {
            direction: [dx, dz],
            amplitude: amp * 0.52,
            wavelength: base_len,
            steepness: steep,
            phase: 0.0,
        };
        spectrum.waves[1] = GerstnerWave {
            direction: [dx * 0.84 + cx * 0.54, dz * 0.84 + cz * 0.54],
            amplitude: amp * 0.28,
            wavelength: base_len * 0.61,
            steepness: steep * 0.8,
            phase: 1.15,
        };
        spectrum.waves[2] = GerstnerWave {
            direction: [dx * 0.72 - cx * 0.69, dz * 0.72 - cz * 0.69],
            amplitude: amp * 0.14,
            wavelength: base_len * 0.37,
            steepness: steep * 0.6,
            phase: 2.35,
        };
        spectrum.waves[3] = GerstnerWave {
            direction: [cx, cz],
            amplitude: amp * 0.06,
            wavelength: base_len * 0.21,
            steepness: steep * 0.4,
            phase: 0.65,
        };
        spectrum
    }

    pub fn build_uniform(
        self,
        tier: AquaQualityTier,
        flow_angle_rad: Option<f32>,
    ) -> Result<WaterUniformPod, AquaConfigError> {
        let preset = self.surface_preset();
        let (r_scale, f_scale, s_scale) = tier.factors();
        let wave_w = match flow_angle_rad {
            Some(angle) => encode_flow_angle(angle)?,
            None => 0.08,
        };
        Ok(WaterUniformPod {
            colour_alpha: preset.colour_alpha,
            wave: [0.0, preset.wave_amplitude, preset.wave_frequency, wave_w],
            quality: [
                encode_quality_and_regime(tier, self),
                (preset.reflection * r_scale).clamp(0.0, 1.0),
                (preset.foam * f_scale).clamp(0.0, 1.0),
                (preset.shore_response * s_scale).clamp(0.0, 1.0),
            ],
            viewport: [1.0, 1.0, 0.0005, 0.0],
        })
    }
}

pub const fn encode_quality_and_regime(tier: AquaQualityTier, regime: AquaRegime) -> f32 {
    (tier as u32 + (regime as u32) * 4) as f32
}

pub fn decode_quality_and_regime(
    packed: f32,
) -> Result<(AquaQualityTier, AquaRegime), AquaConfigError> {
    if !packed.is_finite() || packed < 0.0 {
        return Err(AquaConfigError::NonFiniteParameter);
    }
    let regime_raw = (packed * 0.25 + 0.001).floor() as u32;
    let regime = AquaRegime::from_id(regime_raw)?;
    let rem = (packed - (regime_raw * 4) as f32).round().clamp(0.0, 2.0) as u32;
    Ok((AquaQualityTier::from_u32(rem), regime))
}

pub fn encode_flow_angle(angle_rad: f32) -> Result<f32, AquaConfigError> {
    if !angle_rad.is_finite() {
        return Err(AquaConfigError::NonFiniteParameter);
    }
    Ok(FLOW_ANGLE_BIAS + angle_rad.rem_euclid(TAU))
}

pub fn decode_flow_direction(wave_w: f32) -> [f32; 2] {
    if wave_w.is_finite() && wave_w >= FLOW_ANGLE_BIAS {
        let angle = wave_w - FLOW_ANGLE_BIAS;
        [angle.cos(), angle.sin()]
    } else {
        [0.80, 0.60]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn legacy_quality_tiers_decode_to_auto_regime() {
        assert_eq!(
            decode_quality_and_regime(0.0).unwrap(),
            (AquaQualityTier::Lower, AquaRegime::Auto)
        );
        assert_eq!(
            decode_quality_and_regime(1.0).unwrap(),
            (AquaQualityTier::Balanced, AquaRegime::Auto)
        );
        assert_eq!(
            decode_quality_and_regime(2.0).unwrap(),
            (AquaQualityTier::Cinematic, AquaRegime::Auto)
        );
    }

    #[test]
    fn all_ten_regimes_and_tiers_roundtrip_and_parse() {
        let tiers = [
            AquaQualityTier::Lower,
            AquaQualityTier::Balanced,
            AquaQualityTier::Cinematic,
        ];
        for regime in AquaRegime::ALL {
            assert_eq!(AquaRegime::parse(regime.as_str()).unwrap(), regime);
            let iop = regime.optics_preset().synthesize_iop();
            assert!(iop.ior_spectrum[0] > 1.30 && iop.ior_spectrum[2] > iop.ior_spectrum[0]);
            let (h, n) = regime
                .gerstner_preset(0.0, 0.4)
                .sample_surface(2.5, -1.5, 1.2);
            assert!(h.is_finite());
            let n_len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
            assert!((n_len - 1.0).abs() < 1.0e-4);

            for tier in tiers {
                let packed = encode_quality_and_regime(tier, regime);
                assert_eq!(decode_quality_and_regime(packed).unwrap(), (tier, regime));
                let uniform = regime.build_uniform(tier, Some(-0.75)).unwrap();
                assert_eq!(core::mem::size_of_val(&uniform), 64);
                let dir = decode_flow_direction(uniform.wave[3]);
                let len = (dir[0] * dir[0] + dir[1] * dir[1]).sqrt();
                assert!((len - 1.0).abs() < 1.0e-5);
            }
        }
        assert_eq!(
            AquaRegime::parse("under-water").unwrap(),
            AquaRegime::Underwater
        );
        assert_eq!(
            AquaRegime::parse("running-water").unwrap(),
            AquaRegime::RunningWater
        );
        assert_eq!(
            AquaRegime::parse("rushing-water").unwrap(),
            AquaRegime::RushingWater
        );
        assert_eq!(AquaRegime::parse("ocean-water").unwrap(), AquaRegime::Ocean);
    }

    #[test]
    fn invalid_and_non_finite_parameters_fail_closed() {
        assert_eq!(
            AquaRegime::from_id(10),
            Err(AquaConfigError::InvalidRegimeId(10))
        );
        assert_eq!(
            AquaRegime::parse("lava"),
            Err(AquaConfigError::UnknownRegimeName)
        );
        assert_eq!(
            encode_flow_angle(f32::NAN),
            Err(AquaConfigError::NonFiniteParameter)
        );
        assert_eq!(
            decode_quality_and_regime(f32::INFINITY),
            Err(AquaConfigError::NonFiniteParameter)
        );
        assert_eq!(
            decode_quality_and_regime(-1.0),
            Err(AquaConfigError::NonFiniteParameter)
        );
    }

    #[test]
    fn water_wgsl_validates_with_prism_and_compiles_to_webgl2_es300() {
        let module = prism::front::wgsl::parse_str(crate::shaders::WATER_WGSL).unwrap();
        prism::valid::Validator::new(
            prism::valid::ValidationFlags::all(),
            prism::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap();

        let vert = crate::prism_webgl2::compile_wgsl_to_glsl_es300(
            crate::shaders::WATER_WGSL,
            "vertex_main",
            prism::ShaderStage::Vertex,
        )
        .unwrap();
        let frag = crate::prism_webgl2::compile_wgsl_to_glsl_es300(
            crate::shaders::WATER_WGSL,
            "fragment_main",
            prism::ShaderStage::Fragment,
        )
        .unwrap();
        assert!(vert.source.contains("#version 300 es"));
        assert!(frag.source.contains("#version 300 es"));
    }

    #[test]
    fn emf_dispersion_fizeau_drag_and_brewster_stokes_obey_maxwell_optics() {
        use crate::water_surface::{
            fizeau_drag_coefficient, fizeau_shifted_wavelength_nm, maxwell_fresnel_stokes,
            quan_fry_water_ior, AquaEnvironmentUniform, EmfSpectrumBand,
        };

        // Normal dispersion: blue IOR > green IOR > red IOR, and seawater IOR > freshwater IOR.
        let n_red_fresh = quan_fry_water_ior(650.0, 20.0, 0.0);
        let n_green_fresh = quan_fry_water_ior(532.0, 20.0, 0.0);
        let n_blue_fresh = quan_fry_water_ior(425.0, 20.0, 0.0);
        let n_green_sea = quan_fry_water_ior(532.0, 20.0, 35.0);
        assert!(n_blue_fresh > n_green_fresh && n_green_fresh > n_red_fresh);
        assert!(n_green_sea > n_green_fresh);

        // Fizeau moving-fluid drag coefficient for water is ~0.44..0.46 (> 0) and shifts wavelength oppositely for +/- flow.
        let alpha_f = fizeau_drag_coefficient(532.0, 18.0, 0.0);
        assert!(alpha_f > 0.42 && alpha_f < 0.49, "alpha_f={alpha_f}");
        let l_with = fizeau_shifted_wavelength_nm(532.0, 18.0, 0.0, 4.0, 1.0e6);
        let l_against = fizeau_shifted_wavelength_nm(532.0, 18.0, 0.0, -4.0, 1.0e6);
        assert!(l_with < 532.0 && l_against > 532.0);

        // Brewster's angle theta_B = atan(n_water / n_env): TM reflectance R_p vanishes and Stokes polarization Q == I.
        let n_env = 1.000_293;
        let theta_b = (n_green_fresh / n_env).atan();
        let (r_s, r_p, stokes) = maxwell_fresnel_stokes(theta_b.cos(), n_env, n_green_fresh);
        assert!(r_p < 1.0e-5, "R_p at Brewster angle must vanish: {r_p}");
        assert!(
            r_s > 0.07,
            "R_s at Brewster angle must remain positive: {r_s}"
        );
        assert!((stokes[0] - stokes[1]).abs() < 1.0e-5);

        let env = AquaEnvironmentUniform::eucalyptus_blackwater()
            .with_emf_band(EmfSpectrumBand::ThermalInfrared, 0.8, 0.5)
            .unwrap()
            .with_weather(0.7, 8.0, 0.5, 1.0)
            .unwrap()
            .with_cascade(1.2, -2.5, 4.0)
            .unwrap();
        assert_eq!(core::mem::size_of_val(&env), 256);
    }

    #[test]
    fn rocks_bridge_piers_and_submerged_boulders_deflect_flow_and_shed_wakes() {
        use crate::water_surface::{
            evaluate_obstacle_hydrodynamics, AquaDynamicsUniform, AquaObstacle, AquaWake,
        };

        let mut dyn_u = AquaDynamicsUniform::default();
        let pier = AquaObstacle::bridge_pier([0.0, 0.0], 2.0, 0.8, 2.4, [1.0, 0.0]).unwrap();
        let submerged_rock = AquaObstacle::boulder([10.0, 0.0], -0.25, 1.0).unwrap();
        dyn_u.set_obstacles(&[pier, submerged_rock]);
        let wake = AquaWake::kelvin_wake([-4.0, 2.0], [2.5, 0.0], 0.6, 0.08, 1.0).unwrap();
        dyn_u.set_wakes(&[wake]);
        assert_eq!(core::mem::size_of_val(&dyn_u), 512);

        // Upstream nose of bridge pier: positive Bernoulli bow-wave rise and reduced normal flow.
        let upstream = evaluate_obstacle_hydrodynamics(&dyn_u, [-2.6, 0.0], 0.0, [3.0, 0.0], 1.0);
        assert!(
            upstream.surface_elevation_delta_m > 0.01,
            "upstream bow wave must rise: {}",
            upstream.surface_elevation_delta_m
        );

        // Lateral shoulder of bridge pier: Venturi tangential speedup > ambient 3.0 m/s.
        let shoulder = evaluate_obstacle_hydrodynamics(&dyn_u, [0.0, 1.05], 0.0, [3.0, 0.0], 1.0);
        assert!(
            shoulder.deflected_velocity_xz[0] > 3.15,
            "pier flank must accelerate via potential-flow Venturi effect: {:?}",
            shoulder.deflected_velocity_xz
        );

        // Downstream wake behind bridge pier: aerated vortex wake foam generated.
        let lee = evaluate_obstacle_hydrodynamics(&dyn_u, [3.2, 0.15], 0.0, [3.0, 0.0], 1.0);
        assert!(
            lee.foam_generation > 0.05,
            "downstream wake foam={}",
            lee.foam_generation
        );

        // Submerged boulder crown: water-pillow dome elevation > 0 while flow continues over top.
        let crown = evaluate_obstacle_hydrodynamics(&dyn_u, [10.0, 0.0], 0.0, [3.0, 0.0], 1.0);
        assert!(crown.surface_elevation_delta_m > 0.02);
        assert!(crown.deflected_velocity_xz[0] > 1.0);
    }
}
