//! SOTA Three-Stage GPU Kernel Triad for `ECO-17..32` (Ocean Caustics/Foam,
//! Spectral Atmosphere, Volumetric Cloud Microphysics, Dielectric Lightning,
//! Wildland Fire Rothermel/Blackbody Plume & Outdoor Eco-Acoustics).
//!
//! Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.

#[cfg(feature = "prism-validate")]
use core::mem::{align_of, offset_of, size_of};
use std::collections::BTreeMap;

#[cfg(feature = "prism-validate")]
use anvil_gpu::AnvilPipelineOverrides;
use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};

#[cfg(feature = "prism-validate")]
use crate::layout_verifier::{
    verify_wgsl_struct_layout, LayoutMismatchError, VerifiedStructLayout,
};
use crate::wesl_domains::register_etalon_domain_modules;
use crate::wesl_linker::{LinkedWeslShader, WeslError, WeslModuleRegistry};
use crate::wesl_stdlib::abi_compat::CanonicalAbiStruct;
#[cfg(feature = "prism-validate")]
use crate::wesl_stdlib::anvil_bridge::{specialize_wesl_for_anvil, SpecializedAnvilOutputs};
#[cfg(feature = "prism-validate")]
use crate::wesl_stdlib::host_types::{Emf64WaveAtom, M64ConstitutiveAtom, Qac64AcousticAtom};

/// Canonical WESL module path for [`WESL_TRIAD_ECO_ATMOSPHERE_SRC`].
pub const WESL_TRIAD_ECO_ATMOSPHERE_MODULE: &str = "etalon::triads::eco_atmosphere";

/// Raw WESL source for `etalon::triads::eco_atmosphere`.
pub const WESL_TRIAD_ECO_ATMOSPHERE_SRC: &str = include_str!("eco_atmosphere.wesl");

/// Ordered list of all 16 oceanic, atmospheric, combustion, and eco-acoustic archetypes (`ECO-17..32`).
pub const ECO_ATMOSPHERE_ARCHETYPE_CODES: [&str; 16] = [
    "ECO-17", "ECO-18", "ECO-19", "ECO-20", "ECO-21", "ECO-22", "ECO-23", "ECO-24", "ECO-25",
    "ECO-26", "ECO-27", "ECO-28", "ECO-29", "ECO-30", "ECO-31", "ECO-32",
];

/// Stage 1 (`@compute @workgroup_size(64, 1, 1)`) entry point name.
pub const ECO_ATMOSPHERE_COMPUTE_ENTRY: &str = "cs_eco_atmosphere_dispatch";

/// Stage 2 (3-vertex fullscreen triangle `@vertex`) entry point name.
pub const ECO_ATMOSPHERE_VERTEX_ENTRY: &str = "vs_eco_atmosphere_fullscreen";

/// Stage 3 (`@fragment` analytical AA + IGN present) entry point name.
pub const ECO_ATMOSPHERE_FRAGMENT_ENTRY: &str = "fs_eco_atmosphere_present";

/// Composite selector dispatching all 16 `ECO-17..32` archetypes simultaneously across the scene.
pub const ECO_ATMOSPHERE_ARCHETYPE_ALL_COMPOSITE: u32 = 16;

/// Override uniform archetype selector per-atom via `(atom.epistemic_flags >> 16) & 0xF` (`dispatch_flags[3]` bit 0).
pub const ECO_ATMOSPHERE_FLAG_PER_ATOM_OPCODE: u32 = 1u32 << 0;

/// Emphasize dielectric lightning thunder shockwave impulse (`dispatch_flags[3]` bit 1).
pub const ECO_ATMOSPHERE_FLAG_THUNDER_IMPULSE: u32 = 1u32 << 1;

/// Force full night-time ALAN Bortle skyglow dome weighting (`dispatch_flags[3]` bit 2).
pub const ECO_ATMOSPHERE_FLAG_NIGHT_BORTLE: u32 = 1u32 << 2;

/// 160-byte (`10 x vec4`) 16-byte-aligned Rust POD mirror of
/// `etalon::triads::eco_atmosphere::EcoAtmosphereTriadUniforms`.
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct EcoAtmosphereTriadUniforms {
    /// `[viewport_width_px, viewport_height_px, frame_index, dither_gain]`
    pub resolution_frame_dither: [f32; 4],
    /// `[time_s, exposure_ev, oklab_contrast, oklab_chroma]`
    pub time_exposure_grade: [f32; 4],
    /// `[sun_dir_x, sun_dir_y, sun_dir_z, solar_irradiance_scale]`
    pub sun_dir_irradiance: [f32; 4],
    /// `[cam_pos_x, cam_pos_y, cam_pos_z, fov_scale]`
    pub cam_pos_fov: [f32; 4],
    /// `[ocean_depth_m, cdom_a440, chl_mg_m3, surf_breaker_h0_m]`
    pub ocean_bio_optics: [f32; 4],
    /// `[turbidity_aod, ozone_dobson_scale, bortle_class_1_9, mirage_dtemp_dz]`
    pub atmo_skyglow_mirage: [f32; 4],
    /// `[cloud_water_qc, autoconv_thresh_q0, hg_forward_g, cloud_coverage01]`
    pub cloud_microphysics: [f32; 4],
    /// `[lightning_field_kv, breakdown_kv, wind_speed_ms, slope_tan]`
    pub storm_wind_slope: [f32; 4],
    /// `[wildfire_temp_k, soot_vol_frac, fuel_moisture01, acoustic_humidity01]`
    pub fire_acoustic_env: [f32; 4],
    /// `[archetype_selector_0_16, lens_mode_0_7, tonemap_epistemic_mask, dispatch_flags]`
    pub dispatch_flags: [u32; 4],
}

const _: () = assert!(core::mem::size_of::<EcoAtmosphereTriadUniforms>() == 160);
const _: () = assert!(core::mem::align_of::<EcoAtmosphereTriadUniforms>() == 16);

impl CanonicalAbiStruct for EcoAtmosphereTriadUniforms {
    const WGSL_NAME: &'static str = "EcoAtmosphereTriadUniforms";
    const EXPECTED_SIZE: usize = 160;
    const EXPECTED_ALIGN: usize = 16;
}

impl Default for EcoAtmosphereTriadUniforms {
    fn default() -> Self {
        Self::from_viewport(1280.0, 720.0)
    }
}

impl EcoAtmosphereTriadUniforms {
    /// Constructs calibrated oceanic, atmospheric, combustion, and eco-acoustic defaults for a viewport.
    pub fn from_viewport(width_px: f32, height_px: f32) -> Self {
        let w = width_px.max(1.0);
        let h = height_px.max(1.0);
        Self {
            resolution_frame_dither: [w, h, 0.0, 0.85],
            time_exposure_grade: [0.0, 0.0, 1.04, 1.05],
            sun_dir_irradiance: [0.38, 0.56, 0.74, 1.15],
            cam_pos_fov: [0.0, 1.85, -4.5, 1.25],
            ocean_bio_optics: [12.0, 0.14, 0.72, 1.15],
            atmo_skyglow_mirage: [0.16, 1.0, 4.0, -0.045],
            cloud_microphysics: [0.85, 0.25, 0.76, 0.58],
            storm_wind_slope: [185.0, 140.0, 8.5, 0.22],
            fire_acoustic_env: [1420.0, 1.4e-6, 0.12, 0.55],
            dispatch_flags: [ECO_ATMOSPHERE_ARCHETYPE_ALL_COMPOSITE, 0, 0, 0],
        }
    }

    /// Updates viewport width and height in pixels.
    pub fn set_viewport(&mut self, width_px: f32, height_px: f32) {
        self.resolution_frame_dither[0] = width_px.max(1.0);
        self.resolution_frame_dither[1] = height_px.max(1.0);
    }

    /// Selects either an individual archetype index (`0..=15` for `ECO-17..32`) or composite (`16`).
    pub fn with_archetype(mut self, selector: u32) -> Self {
        self.dispatch_flags[0] = selector.min(ECO_ATMOSPHERE_ARCHETYPE_ALL_COMPOSITE);
        self
    }

    /// Selects an analytical diagnostic/standpoint lens (`0` photopic through `7` Schema-134 audit).
    pub fn with_lens_mode(mut self, lens_mode: u32) -> Self {
        self.dispatch_flags[1] = lens_mode.min(7);
        self
    }

    /// Configures night-time Bortle ALAN skyglow dome weighting and Bortle class (`1.0..=9.0`).
    pub fn with_night_bortle_mode(mut self, enabled: bool, bortle_class: f32) -> Self {
        self.atmo_skyglow_mirage[2] = bortle_class.clamp(1.0, 9.0);
        if enabled {
            self.dispatch_flags[3] |= ECO_ATMOSPHERE_FLAG_NIGHT_BORTLE;
        } else {
            self.dispatch_flags[3] &= !ECO_ATMOSPHERE_FLAG_NIGHT_BORTLE;
        }
        self
    }
}

/// Registers `etalon::triads::eco_atmosphere` inside an existing [`WeslModuleRegistry`].
pub fn register_eco_atmosphere(registry: &mut WeslModuleRegistry) -> Result<(), WeslError> {
    registry.register_or_replace(
        WESL_TRIAD_ECO_ATMOSPHERE_MODULE,
        WESL_TRIAD_ECO_ATMOSPHERE_SRC,
    )
}

/// Links `etalon::triads::eco_atmosphere` with `etalon::std::*`, `etalon::anvil::overrides`,
/// and `etalon::domain::eco`.
pub fn link_eco_atmosphere(flags: &BTreeMap<String, bool>) -> Result<LinkedWeslShader, WeslError> {
    let mut registry = WeslModuleRegistry::new();
    register_etalon_domain_modules(&mut registry)?;
    register_eco_atmosphere(&mut registry)?;
    registry.link(WESL_TRIAD_ECO_ATMOSPHERE_MODULE, flags)
}

/// Verifies [`EcoAtmosphereTriadUniforms`], [`M64ConstitutiveAtom`], [`Emf64WaveAtom`], and
/// [`Qac64AcousticAtom`] Rust POD layouts against the linked WGSL layout computed by Prism.
#[cfg(feature = "prism-validate")]
pub fn verify_eco_atmosphere_layouts() -> Result<Vec<VerifiedStructLayout>, LayoutMismatchError> {
    let linked = link_eco_atmosphere(&BTreeMap::new())
        .map_err(|err| LayoutMismatchError::WgslParse(err.to_string()))?;
    let wgsl = &linked.wgsl;

    let mut verified = Vec::with_capacity(4);
    verified.push(verify_wgsl_struct_layout(
        wgsl,
        "EcoAtmosphereTriadUniforms",
        size_of::<EcoAtmosphereTriadUniforms>(),
        align_of::<EcoAtmosphereTriadUniforms>(),
        &[
            (
                "resolution_frame_dither",
                offset_of!(EcoAtmosphereTriadUniforms, resolution_frame_dither),
            ),
            (
                "time_exposure_grade",
                offset_of!(EcoAtmosphereTriadUniforms, time_exposure_grade),
            ),
            (
                "sun_dir_irradiance",
                offset_of!(EcoAtmosphereTriadUniforms, sun_dir_irradiance),
            ),
            (
                "cam_pos_fov",
                offset_of!(EcoAtmosphereTriadUniforms, cam_pos_fov),
            ),
            (
                "ocean_bio_optics",
                offset_of!(EcoAtmosphereTriadUniforms, ocean_bio_optics),
            ),
            (
                "atmo_skyglow_mirage",
                offset_of!(EcoAtmosphereTriadUniforms, atmo_skyglow_mirage),
            ),
            (
                "cloud_microphysics",
                offset_of!(EcoAtmosphereTriadUniforms, cloud_microphysics),
            ),
            (
                "storm_wind_slope",
                offset_of!(EcoAtmosphereTriadUniforms, storm_wind_slope),
            ),
            (
                "fire_acoustic_env",
                offset_of!(EcoAtmosphereTriadUniforms, fire_acoustic_env),
            ),
            (
                "dispatch_flags",
                offset_of!(EcoAtmosphereTriadUniforms, dispatch_flags),
            ),
        ],
    )?);

    verified.push(verify_wgsl_struct_layout(
        wgsl,
        "M64ConstitutiveAtom",
        size_of::<M64ConstitutiveAtom>(),
        align_of::<M64ConstitutiveAtom>(),
        &[
            (
                "density_kg_m3",
                offset_of!(M64ConstitutiveAtom, density_kg_m3),
            ),
            (
                "bulk_modulus_pa",
                offset_of!(M64ConstitutiveAtom, bulk_modulus_pa),
            ),
            (
                "shear_modulus_pa",
                offset_of!(M64ConstitutiveAtom, shear_modulus_pa),
            ),
            (
                "viscosity_pas",
                offset_of!(M64ConstitutiveAtom, viscosity_pas),
            ),
            (
                "fiber_axis_oct",
                offset_of!(M64ConstitutiveAtom, fiber_axis_oct),
            ),
            (
                "anisotropy_ratio",
                offset_of!(M64ConstitutiveAtom, anisotropy_ratio),
            ),
            (
                "moisture_porosity_packed",
                offset_of!(M64ConstitutiveAtom, moisture_porosity_packed),
            ),
            (
                "thermal_packed",
                offset_of!(M64ConstitutiveAtom, thermal_packed),
            ),
            (
                "electrochem_packed",
                offset_of!(M64ConstitutiveAtom, electrochem_packed),
            ),
            (
                "damage_fatigue_packed",
                offset_of!(M64ConstitutiveAtom, damage_fatigue_packed),
            ),
            (
                "optical_ior_packed",
                offset_of!(M64ConstitutiveAtom, optical_ior_packed),
            ),
            (
                "ontology_qhash_low",
                offset_of!(M64ConstitutiveAtom, ontology_qhash_low),
            ),
            (
                "ontology_qhash_high",
                offset_of!(M64ConstitutiveAtom, ontology_qhash_high),
            ),
            (
                "epistemic_flags",
                offset_of!(M64ConstitutiveAtom, epistemic_flags),
            ),
            (
                "temp_kelvin_ita_packed",
                offset_of!(M64ConstitutiveAtom, temp_kelvin_ita_packed),
            ),
            (
                "reserved_crc32c",
                offset_of!(M64ConstitutiveAtom, reserved_crc32c),
            ),
        ],
    )?);

    verified.push(verify_wgsl_struct_layout(
        wgsl,
        "Emf64WaveAtom",
        size_of::<Emf64WaveAtom>(),
        align_of::<Emf64WaveAtom>(),
        &[
            ("stokes_i", offset_of!(Emf64WaveAtom, stokes_i)),
            ("stokes_q", offset_of!(Emf64WaveAtom, stokes_q)),
            ("stokes_u", offset_of!(Emf64WaveAtom, stokes_u)),
            (
                "log_lambda_stokes_v",
                offset_of!(Emf64WaveAtom, log_lambda_stokes_v),
            ),
        ],
    )?);

    verified.push(verify_wgsl_struct_layout(
        wgsl,
        "Qac64AcousticAtom",
        size_of::<Qac64AcousticAtom>(),
        align_of::<Qac64AcousticAtom>(),
        &[
            (
                "pressure_bands_pa",
                offset_of!(Qac64AcousticAtom, pressure_bands_pa),
            ),
            (
                "particle_vel_imp",
                offset_of!(Qac64AcousticAtom, particle_vel_imp),
            ),
            (
                "sh_hoa_order1",
                offset_of!(Qac64AcousticAtom, sh_hoa_order1),
            ),
            (
                "doppler_haptic",
                offset_of!(Qac64AcousticAtom, doppler_haptic),
            ),
        ],
    )?);

    Ok(verified)
}

/// Links and specializes `etalon::triads::eco_atmosphere` for a target [`AnvilPipelineOverrides`] profile.
#[cfg(feature = "prism-validate")]
pub fn specialize_eco_atmosphere_for_anvil(
    overrides: &AnvilPipelineOverrides,
    flags: &BTreeMap<String, bool>,
) -> Result<SpecializedAnvilOutputs, WeslError> {
    let linked = link_eco_atmosphere(flags)?;
    specialize_wesl_for_anvil(&linked.wgsl, overrides)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wesl_domains::catalog::canonical_256_archetype_catalog;

    #[test]
    fn eco_atmosphere_catalog_codes_and_pod_roundtrip() {
        assert_eq!(ECO_ATMOSPHERE_ARCHETYPE_CODES.len(), 16);
        assert_eq!(ECO_ATMOSPHERE_ARCHETYPE_CODES[0], "ECO-17");
        assert_eq!(ECO_ATMOSPHERE_ARCHETYPE_CODES[15], "ECO-32");

        let catalog = canonical_256_archetype_catalog();
        for (idx, &code) in ECO_ATMOSPHERE_ARCHETYPE_CODES.iter().enumerate() {
            let expected = format!("ECO-{}", 17 + idx);
            assert_eq!(code, expected);
            let entry = catalog
                .iter()
                .find(|d| d.code == code)
                .unwrap_or_else(|| panic!("missing catalog entry for `{code}`"));
            assert!(
                WESL_TRIAD_ECO_ATMOSPHERE_SRC.contains(entry.wesl_kernel_fn),
                "triad source must invoke `{}` for `{code}`",
                entry.wesl_kernel_fn
            );
        }

        assert!(WESL_TRIAD_ECO_ATMOSPHERE_SRC.contains("eco18_atmospheric_transmittance_emf4"));
        assert!(WESL_TRIAD_ECO_ATMOSPHERE_SRC.contains("eco13_whitewater_weber_foam_spawn"));
        assert!(WESL_TRIAD_ECO_ATMOSPHERE_SRC.contains("eco15_nearshore_shoaling_breaker_height"));
        assert!(WESL_TRIAD_ECO_ATMOSPHERE_SRC.contains("eco16_water_polarized_brewster_fresnel4"));

        assert_eq!(core::mem::size_of::<EcoAtmosphereTriadUniforms>(), 160);
        assert_eq!(core::mem::align_of::<EcoAtmosphereTriadUniforms>(), 16);

        let mut u = EcoAtmosphereTriadUniforms::from_viewport(1920.0, 1080.0)
            .with_archetype(7)
            .with_lens_mode(3)
            .with_night_bortle_mode(true, 6.5);
        u.set_viewport(2560.0, 1440.0);
        let bytes = u.as_abi_bytes();
        assert_eq!(bytes.len(), 160);
        assert_eq!(
            *bytemuck::from_bytes::<EcoAtmosphereTriadUniforms>(bytes),
            u
        );
        assert_eq!(u.resolution_frame_dither[0], 2560.0);
        assert_eq!(u.resolution_frame_dither[1], 1440.0);
        assert_eq!(u.dispatch_flags[0], 7);
        assert_eq!(u.dispatch_flags[1], 3);
        assert_eq!(u.atmo_skyglow_mirage[2], 6.5);
        assert_eq!(
            u.dispatch_flags[3] & ECO_ATMOSPHERE_FLAG_NIGHT_BORTLE,
            ECO_ATMOSPHERE_FLAG_NIGHT_BORTLE
        );
    }

    #[cfg(feature = "prism-validate")]
    #[test]
    fn eco_atmosphere_prism_struct_layouts_and_multi_backend_validate() {
        use crate::wesl_linker::{validate_linked_multi_backend, MultiBackendValidationConfig};

        let verified = verify_eco_atmosphere_layouts()
            .expect("eco_atmosphere WGSL structs must match Rust POD layouts");
        assert_eq!(verified.len(), 4);

        assert_eq!(verified[0].struct_name, "EcoAtmosphereTriadUniforms");
        assert_eq!(verified[0].size, 160);
        assert_eq!(verified[0].align, 16);
        assert_eq!(
            verified[0]
                .fields
                .iter()
                .map(|f| f.offset)
                .collect::<Vec<_>>(),
            vec![0, 16, 32, 48, 64, 80, 96, 112, 128, 144]
        );
        assert_eq!(verified[1].struct_name, "M64ConstitutiveAtom");
        assert_eq!(verified[1].size, 64);
        assert_eq!(verified[2].struct_name, "Emf64WaveAtom");
        assert_eq!(verified[2].size, 64);
        assert_eq!(verified[3].struct_name, "Qac64AcousticAtom");
        assert_eq!(verified[3].size, 64);

        let linked = link_eco_atmosphere(&BTreeMap::new())
            .expect("etalon::triads::eco_atmosphere must link cleanly");
        let report =
            validate_linked_multi_backend(&linked.wgsl, &MultiBackendValidationConfig::default())
                .expect("eco_atmosphere triad must validate across WGSL, SPIR-V, and GLSL ES 3.00");
        assert_eq!(
            report.entry_points,
            vec![
                ECO_ATMOSPHERE_COMPUTE_ENTRY,
                ECO_ATMOSPHERE_FRAGMENT_ENTRY,
                ECO_ATMOSPHERE_VERTEX_ENTRY,
            ]
        );
        assert_eq!(report.binding_count, 5);
        assert_eq!(
            report.spirv_words.as_ref().and_then(|w| w.first().copied()),
            Some(0x0723_0203)
        );
        assert_eq!(report.glsl_es300_sources.len(), 2);
        for glsl in &report.glsl_es300_sources {
            assert!(glsl.source.starts_with("#version 300 es"));
        }
        assert!(
            report
                .glsl_es300_sources
                .iter()
                .any(|s| s.entry_point == ECO_ATMOSPHERE_FRAGMENT_ENTRY
                    && s.source.contains("usampler2D")),
            "GLSL ES 3.00 fragment shader must lower readonly storage buffers to usampler2D"
        );
    }

    #[cfg(feature = "prism-validate")]
    #[test]
    fn eco_atmosphere_specializes_across_h0_h3_h5_with_glsl_es300() {
        use crate::wesl_stdlib::anvil_bridge::ANVIL_OVERRIDE_NAMES;
        use anvil_gpu::{
            AnvilHwProfile, AnvilPipelineOverrides, AssuranceClass, ColabWorkerProfile,
            EmfSinkOverride, FidelityTier,
        };

        let flags = BTreeMap::new();
        let h0 = AnvilPipelineOverrides::for_mobile_webgl2_h0(
            false,
            EmfSinkOverride::Sink0TristimulusDisplayHdr,
        );
        let h3 = AnvilPipelineOverrides::for_colab_worker(
            ColabWorkerProfile::ProfileBHighRamQ42,
            AssuranceClass::A2Schema134Biophysical,
            EmfSinkOverride::Sink0TristimulusDisplayHdr,
        );
        let h5 = AnvilPipelineOverrides::for_colab_worker(
            ColabWorkerProfile::ProfileA2A100H100Master,
            AssuranceClass::A4EvidentiaryKulisch,
            EmfSinkOverride::Sink0TristimulusDisplayHdr,
        );

        assert_eq!(h0.anvil_hw_profile, AnvilHwProfile::H0WasmWebGl2);
        assert_eq!(h3.anvil_hw_profile, AnvilHwProfile::H3DesktopDgpu);
        assert_eq!(h5.anvil_hw_profile, AnvilHwProfile::H5ExhibitionCinema);
        assert_eq!(h5.fidelity_tier, FidelityTier::F5CinemaReference);

        let out_h0 = specialize_eco_atmosphere_for_anvil(&h0, &flags)
            .expect("H0 specialization including GLSL ES 3.00 must succeed");
        let out_h3 = specialize_eco_atmosphere_for_anvil(&h3, &flags)
            .expect("H3 specialization must succeed");
        let out_h5 = specialize_eco_atmosphere_for_anvil(&h5, &flags)
            .expect("H5 specialization must succeed");

        let expected_entries = vec![
            ECO_ATMOSPHERE_COMPUTE_ENTRY.to_string(),
            ECO_ATMOSPHERE_FRAGMENT_ENTRY.to_string(),
            ECO_ATMOSPHERE_VERTEX_ENTRY.to_string(),
        ];
        let all = [&out_h0, &out_h3, &out_h5];
        for out in all {
            assert_eq!(out.spirv_words.first().copied(), Some(0x0723_0203));
            assert_eq!(out.entry_points, expected_entries);
            assert_eq!(out.pipeline_constants.len(), 18);
            assert_eq!(out.applied_override_keys.len(), 18);
            for name in ANVIL_OVERRIDE_NAMES {
                assert!(out.pipeline_constants.contains_key(name));
            }
        }

        assert_eq!(out_h0.glsl_es300_sources.len(), 2);
        for glsl in &out_h0.glsl_es300_sources {
            assert!(glsl.source.starts_with("#version 300 es"));
            assert!(glsl.source.contains("precision highp float;"));
        }
        let fs_glsl = out_h0
            .glsl_es300_sources
            .iter()
            .find(|ep| ep.entry_point == ECO_ATMOSPHERE_FRAGMENT_ENTRY)
            .expect("H0 GLSL ES 3.00 must contain fs_eco_atmosphere_present");
        assert!(
            fs_glsl.source.contains("usampler2D"),
            "fragment var<storage, read> buffers must lower to RGBA32UI usampler2D on WebGL2"
        );
        assert!(out_h3.glsl_es300_sources.is_empty());
        assert!(out_h5.glsl_es300_sources.is_empty());

        for i in 0..all.len() {
            for j in (i + 1)..all.len() {
                assert_ne!(
                    all[i].spirv_words, all[j].spirv_words,
                    "profiles {:?} and {:?} must specialize to distinct SPIR-V binaries",
                    all[i].hw_profile, all[j].hw_profile
                );
                assert_ne!(
                    all[i].specialized_digest, all[j].specialized_digest,
                    "profiles {:?} and {:?} must yield distinct BLAKE3 digests",
                    all[i].hw_profile, all[j].hw_profile
                );
            }
        }

        let out_h0_repeat =
            specialize_eco_atmosphere_for_anvil(&h0, &flags).expect("H0 repeat specialization");
        assert_eq!(out_h0, out_h0_repeat);
    }
}
