//! SOTA Three-Stage GPU Kernel Triad for `FAU-18..34` (Pelage, Plumage, Cuticle,
//! Chromatophores, Bioluminescence, Bio-Acoustics & Sensory Umwelt).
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

/// Canonical WESL module path for [`WESL_TRIAD_FAU_APPEARANCE_SRC`].
pub const WESL_TRIAD_FAU_APPEARANCE_MODULE: &str = "etalon::triads::fau_appearance";

/// Raw WESL source for `etalon::triads::fau_appearance`.
pub const WESL_TRIAD_FAU_APPEARANCE_SRC: &str = include_str!("fau_appearance.wesl");

/// Ordered list of all 17 fauna appearance, bio-acoustic, and sensory Umwelt archetypes (`FAU-18..34`).
pub const FAU_APPEARANCE_ARCHETYPE_CODES: [&str; 17] = [
    "FAU-18", "FAU-19", "FAU-20", "FAU-21", "FAU-22", "FAU-23", "FAU-24", "FAU-25", "FAU-26",
    "FAU-27", "FAU-28", "FAU-29", "FAU-30", "FAU-31", "FAU-32", "FAU-33", "FAU-34",
];

/// Stage 1 (`@compute @workgroup_size(64, 1, 1)`) entry point name.
pub const FAU_APPEARANCE_COMPUTE_ENTRY: &str = "cs_fau_appearance_dispatch";

/// Stage 2 (3-vertex fullscreen triangle `@vertex`) entry point name.
pub const FAU_APPEARANCE_VERTEX_ENTRY: &str = "vs_fau_appearance_fullscreen";

/// Stage 3 (`@fragment` analytical AA + IGN present) entry point name.
pub const FAU_APPEARANCE_FRAGMENT_ENTRY: &str = "fs_fau_appearance_present";

/// Composite selector dispatching all 17 `FAU-18..34` archetypes spatially across lanes/tiles.
pub const FAU_APPEARANCE_ARCHETYPE_ALL_COMPOSITE: u32 = 17;

/// Natural-Person Sanctuary gate bit (`dispatch_flags[3]` bit 0).
pub const FAU_APPEARANCE_SANCTUARY_NATURAL_PERSON_FLAG: u32 = 1u32 << 0;

/// Explicit local clinical/veterinary authorization bit (`dispatch_flags[3]` bit 1).
pub const FAU_APPEARANCE_SANCTUARY_LOCAL_GRANT_FLAG: u32 = 1u32 << 1;

/// 144-byte (`9 x vec4`) 16-byte-aligned Rust POD mirror of
/// `etalon::triads::fau_appearance::FauAppearanceTriadUniforms`.
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct FauAppearanceTriadUniforms {
    /// `[viewport_width_px, viewport_height_px, frame_index, dither_gain]`
    pub resolution_frame_dither: [f32; 4],
    /// `[time_s, exposure_ev, oklab_contrast, oklab_chroma]`
    pub time_exposure_grade: [f32; 4],
    /// `[sun_dir_x, sun_dir_y, sun_dir_z, solar_irradiance_scale]`
    pub light_dir_irradiance: [f32; 4],
    /// `[cam_pos_x, cam_pos_y, cam_pos_z, fov_scale]`
    pub cam_pos_fov: [f32; 4],
    /// `[eumelanin_conc, sac_expansion01, structural_pitch_nm, birefringence_dn]`
    pub integument_optics: [f32; 4],
    /// `[atp_biolum_gate, peak_emission_nm, horn_rough_t, horn_rough_b]`
    pub bio_emission_keratin: [f32; 4],
    /// `[syrinx_left_hz, syrinx_right_hz, biosonar_emit_khz, target_radial_vel_ms]`
    pub acoustic_waveguide: [f32; 4],
    /// `[geomag_b_x, geomag_b_y, geomag_b_z, deb_reserve_e_j]`
    pub geomag_deb_params: [f32; 4],
    /// `[archetype_selector_0_17, umwelt_mode_0_7, tonemap_epistemic_mask, sanctuary_flags]`
    pub dispatch_flags: [u32; 4],
}

const _: () = assert!(core::mem::size_of::<FauAppearanceTriadUniforms>() == 144);
const _: () = assert!(core::mem::align_of::<FauAppearanceTriadUniforms>() == 16);

impl CanonicalAbiStruct for FauAppearanceTriadUniforms {
    const WGSL_NAME: &'static str = "FauAppearanceTriadUniforms";
    const EXPECTED_SIZE: usize = 144;
    const EXPECTED_ALIGN: usize = 16;
}

impl Default for FauAppearanceTriadUniforms {
    fn default() -> Self {
        Self::from_viewport(1280.0, 720.0)
    }
}

impl FauAppearanceTriadUniforms {
    /// Constructs biophysical defaults for a viewport in pixels with composite `FAU-18..34` coverage.
    pub fn from_viewport(width_px: f32, height_px: f32) -> Self {
        let w = width_px.max(1.0);
        let h = height_px.max(1.0);
        Self {
            resolution_frame_dither: [w, h, 0.0, 0.85],
            time_exposure_grade: [0.0, 0.0, 1.04, 1.06],
            light_dir_irradiance: [0.42, 0.78, 0.45, 1.15],
            cam_pos_fov: [0.0, 0.25, 2.4, 1.25],
            integument_optics: [0.48, 0.52, 420.0, 0.065],
            bio_emission_keratin: [0.65, 488.0, 0.22, 0.48],
            acoustic_waveguide: [1420.0, 1880.0, 48.0, 3.2],
            geomag_deb_params: [0.15, 0.68, -0.72, 1850.0],
            dispatch_flags: [FAU_APPEARANCE_ARCHETYPE_ALL_COMPOSITE, 0, 7u32 << 4, 0],
        }
    }

    /// Updates viewport width and height in pixels.
    pub fn set_viewport(&mut self, width_px: f32, height_px: f32) {
        self.resolution_frame_dither[0] = width_px.max(1.0);
        self.resolution_frame_dither[1] = height_px.max(1.0);
    }

    /// Selects either a single archetype index (`0..=16` for `FAU-18..34`) or composite (`17`).
    pub fn with_archetype(mut self, selector: u32) -> Self {
        self.dispatch_flags[0] = selector.min(FAU_APPEARANCE_ARCHETYPE_ALL_COMPOSITE);
        self
    }

    /// Selects the active sensory Umwelt projection lens (`0` photopic through `7` DEB/Stokes audit).
    pub fn with_umwelt_mode(mut self, umwelt_mode: u32) -> Self {
        self.dispatch_flags[1] = umwelt_mode.min(7);
        self
    }

    /// Configures Natural-Person Sanctuary redaction and local authorization bits.
    pub fn with_sanctuary_gate(mut self, natural_person: bool, local_grant: bool) -> Self {
        let mut flags = self.dispatch_flags[3]
            & !(FAU_APPEARANCE_SANCTUARY_NATURAL_PERSON_FLAG
                | FAU_APPEARANCE_SANCTUARY_LOCAL_GRANT_FLAG);
        if natural_person {
            flags |= FAU_APPEARANCE_SANCTUARY_NATURAL_PERSON_FLAG;
        }
        if local_grant {
            flags |= FAU_APPEARANCE_SANCTUARY_LOCAL_GRANT_FLAG;
        }
        self.dispatch_flags[3] = flags;
        self
    }
}

/// Registers `etalon::triads::fau_appearance` inside an existing [`WeslModuleRegistry`].
pub fn register_fau_appearance(registry: &mut WeslModuleRegistry) -> Result<(), WeslError> {
    registry.register_or_replace(
        WESL_TRIAD_FAU_APPEARANCE_MODULE,
        WESL_TRIAD_FAU_APPEARANCE_SRC,
    )
}

/// Links `etalon::triads::fau_appearance` with `etalon::std::*`, `etalon::anvil::overrides`,
/// and `etalon::domain::fauna`.
pub fn link_fau_appearance(flags: &BTreeMap<String, bool>) -> Result<LinkedWeslShader, WeslError> {
    let mut registry = WeslModuleRegistry::new();
    register_etalon_domain_modules(&mut registry)?;
    register_fau_appearance(&mut registry)?;
    registry.link(WESL_TRIAD_FAU_APPEARANCE_MODULE, flags)
}

/// Verifies [`FauAppearanceTriadUniforms`], [`M64ConstitutiveAtom`], [`Emf64WaveAtom`], and
/// [`Qac64AcousticAtom`] Rust POD layouts against the linked WGSL layout computed by Prism.
#[cfg(feature = "prism-validate")]
pub fn verify_fau_appearance_layouts() -> Result<Vec<VerifiedStructLayout>, LayoutMismatchError> {
    let linked = link_fau_appearance(&BTreeMap::new())
        .map_err(|err| LayoutMismatchError::WgslParse(err.to_string()))?;
    let wgsl = &linked.wgsl;

    let mut verified = Vec::with_capacity(4);
    verified.push(verify_wgsl_struct_layout(
        wgsl,
        "FauAppearanceTriadUniforms",
        size_of::<FauAppearanceTriadUniforms>(),
        align_of::<FauAppearanceTriadUniforms>(),
        &[
            (
                "resolution_frame_dither",
                offset_of!(FauAppearanceTriadUniforms, resolution_frame_dither),
            ),
            (
                "time_exposure_grade",
                offset_of!(FauAppearanceTriadUniforms, time_exposure_grade),
            ),
            (
                "light_dir_irradiance",
                offset_of!(FauAppearanceTriadUniforms, light_dir_irradiance),
            ),
            (
                "cam_pos_fov",
                offset_of!(FauAppearanceTriadUniforms, cam_pos_fov),
            ),
            (
                "integument_optics",
                offset_of!(FauAppearanceTriadUniforms, integument_optics),
            ),
            (
                "bio_emission_keratin",
                offset_of!(FauAppearanceTriadUniforms, bio_emission_keratin),
            ),
            (
                "acoustic_waveguide",
                offset_of!(FauAppearanceTriadUniforms, acoustic_waveguide),
            ),
            (
                "geomag_deb_params",
                offset_of!(FauAppearanceTriadUniforms, geomag_deb_params),
            ),
            (
                "dispatch_flags",
                offset_of!(FauAppearanceTriadUniforms, dispatch_flags),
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

/// Links and specializes `etalon::triads::fau_appearance` for a target [`AnvilPipelineOverrides`] profile.
#[cfg(feature = "prism-validate")]
pub fn specialize_fau_appearance_for_anvil(
    overrides: &AnvilPipelineOverrides,
    flags: &BTreeMap<String, bool>,
) -> Result<SpecializedAnvilOutputs, WeslError> {
    let linked = link_fau_appearance(flags)?;
    specialize_wesl_for_anvil(&linked.wgsl, overrides)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wesl_domains::catalog::canonical_256_archetype_catalog;

    #[test]
    fn fau_appearance_catalog_codes_and_pod_roundtrip() {
        assert_eq!(FAU_APPEARANCE_ARCHETYPE_CODES.len(), 17);
        assert_eq!(FAU_APPEARANCE_ARCHETYPE_CODES[0], "FAU-18");
        assert_eq!(FAU_APPEARANCE_ARCHETYPE_CODES[16], "FAU-34");

        let catalog = canonical_256_archetype_catalog();
        for (idx, &code) in FAU_APPEARANCE_ARCHETYPE_CODES.iter().enumerate() {
            let expected = format!("FAU-{}", 18 + idx);
            assert_eq!(code, expected);
            let entry = catalog
                .iter()
                .find(|d| d.code == code)
                .unwrap_or_else(|| panic!("missing catalog entry for `{code}`"));
            assert!(
                WESL_TRIAD_FAU_APPEARANCE_SRC.contains(entry.wesl_kernel_fn),
                "triad source must invoke `{}` for `{code}`",
                entry.wesl_kernel_fn
            );
        }

        assert_eq!(core::mem::size_of::<FauAppearanceTriadUniforms>(), 144);
        assert_eq!(core::mem::align_of::<FauAppearanceTriadUniforms>(), 16);

        let mut u = FauAppearanceTriadUniforms::from_viewport(1920.0, 1080.0)
            .with_archetype(14)
            .with_umwelt_mode(5)
            .with_sanctuary_gate(true, false);
        u.set_viewport(2560.0, 1440.0);
        let bytes = u.as_abi_bytes();
        assert_eq!(bytes.len(), 144);
        assert_eq!(
            *bytemuck::from_bytes::<FauAppearanceTriadUniforms>(bytes),
            u
        );
        assert_eq!(u.resolution_frame_dither[0], 2560.0);
        assert_eq!(u.resolution_frame_dither[1], 1440.0);
        assert_eq!(u.dispatch_flags[0], 14);
        assert_eq!(u.dispatch_flags[1], 5);
        assert_eq!(
            u.dispatch_flags[3] & FAU_APPEARANCE_SANCTUARY_NATURAL_PERSON_FLAG,
            FAU_APPEARANCE_SANCTUARY_NATURAL_PERSON_FLAG
        );
    }

    #[cfg(feature = "prism-validate")]
    #[test]
    fn fau_appearance_prism_struct_layouts_and_multi_backend_validate() {
        use crate::wesl_linker::{validate_linked_multi_backend, MultiBackendValidationConfig};

        let verified = verify_fau_appearance_layouts()
            .expect("fau_appearance WGSL structs must match Rust POD layouts");
        assert_eq!(verified.len(), 4);

        assert_eq!(verified[0].struct_name, "FauAppearanceTriadUniforms");
        assert_eq!(verified[0].size, 144);
        assert_eq!(verified[0].align, 16);
        assert_eq!(
            verified[0]
                .fields
                .iter()
                .map(|f| f.offset)
                .collect::<Vec<_>>(),
            vec![0, 16, 32, 48, 64, 80, 96, 112, 128]
        );
        assert_eq!(verified[1].struct_name, "M64ConstitutiveAtom");
        assert_eq!(verified[1].size, 64);
        assert_eq!(verified[2].struct_name, "Emf64WaveAtom");
        assert_eq!(verified[2].size, 64);
        assert_eq!(verified[3].struct_name, "Qac64AcousticAtom");
        assert_eq!(verified[3].size, 64);

        let linked = link_fau_appearance(&BTreeMap::new())
            .expect("etalon::triads::fau_appearance must link cleanly");
        let report =
            validate_linked_multi_backend(&linked.wgsl, &MultiBackendValidationConfig::default())
                .expect("fau_appearance triad must validate across WGSL, SPIR-V, and GLSL ES 3.00");
        assert_eq!(
            report.entry_points,
            vec![
                "cs_fau_appearance_dispatch",
                "fs_fau_appearance_present",
                "vs_fau_appearance_fullscreen",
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
                .any(|s| s.entry_point == "fs_fau_appearance_present"
                    && s.source.contains("usampler2D")),
            "GLSL ES 3.00 fragment shader must lower readonly storage buffers to usampler2D"
        );
    }

    #[cfg(feature = "prism-validate")]
    #[test]
    fn fau_appearance_specializes_across_h0_h3_h5_with_glsl_es300() {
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

        let out_h0 = specialize_fau_appearance_for_anvil(&h0, &flags)
            .expect("H0 specialization including GLSL ES 3.00 must succeed");
        let out_h3 = specialize_fau_appearance_for_anvil(&h3, &flags)
            .expect("H3 specialization must succeed");
        let out_h5 = specialize_fau_appearance_for_anvil(&h5, &flags)
            .expect("H5 specialization must succeed");

        let expected_entries = vec![
            FAU_APPEARANCE_COMPUTE_ENTRY.to_string(),
            FAU_APPEARANCE_FRAGMENT_ENTRY.to_string(),
            FAU_APPEARANCE_VERTEX_ENTRY.to_string(),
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
            .find(|ep| ep.entry_point == FAU_APPEARANCE_FRAGMENT_ENTRY)
            .expect("H0 GLSL ES 3.00 must contain fs_fau_appearance_present");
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
            specialize_fau_appearance_for_anvil(&h0, &flags).expect("H0 repeat specialization");
        assert_eq!(out_h0, out_h0_repeat);
    }
}
