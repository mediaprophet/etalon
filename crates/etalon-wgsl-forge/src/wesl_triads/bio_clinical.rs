//! SOTA Three-Stage GPU Kernel Triad for `BIO-17..30`:
//! Microscopy, Clinical Imaging, Multi-Organ Anatomy, Spectral BSSRDF, Ocular, LWIR & Sanctuary Shield.
//!
//! Standard: `STD-ETALON-WESL-SOTA-2026-12-12`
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

/// Canonical WESL module path for [`WESL_TRIAD_BIO_CLINICAL_SRC`].
pub const WESL_TRIAD_BIO_CLINICAL_MODULE: &str = "etalon::triads::bio_clinical";

/// Raw WESL source for `etalon::triads::bio_clinical`.
pub const WESL_TRIAD_BIO_CLINICAL_SRC: &str = include_str!("bio_clinical.wesl");

/// Ordered list of all 14 clinical, microscopy, anatomical, BSSRDF, thermal, and Sanctuary archetypes covered by this triad.
pub const BIO_CLINICAL_ARCHETYPE_CODES: [&str; 14] = [
    "BIO-17", "BIO-18", "BIO-19", "BIO-20", "BIO-21", "BIO-22", "BIO-23", "BIO-24", "BIO-25",
    "BIO-26", "BIO-27", "BIO-28", "BIO-29", "BIO-30",
];

/// Stage 1 (`@compute @workgroup_size(64, 1, 1)`) entry point name.
pub const BIO_CLINICAL_COMPUTE_ENTRY: &str = "cs_bio_clinical_dispatch";

/// Stage 2 (3-vertex fullscreen triangle `@vertex`) entry point name.
pub const BIO_CLINICAL_VERTEX_ENTRY: &str = "vs_bio_clinical_fullscreen";

/// Stage 3 (`@fragment` analytical AA + IGN present) entry point name.
pub const BIO_CLINICAL_FRAGMENT_ENTRY: &str = "fs_bio_clinical_present";

/// Enables composite multi-archetype triad synthesis in `mode_sanctuary_flags.x` (bit 16).
pub const BIO_CLINICAL_FLAG_COMPOSITE_TRIAD: u32 = 1u32 << 16;

/// Marks subject data as belonging to a living natural person (`mode_sanctuary_flags.z` bit 0).
pub const BIO_SANCTUARY_NATURAL_PERSON: u32 = 1u32 << 0;

/// Marks an explicit authorized local clinical session (`mode_sanctuary_flags.z` bit 1).
pub const BIO_SANCTUARY_EXPLICIT_LOCAL_CLINICAL: u32 = 1u32 << 1;

/// 128-byte (`8 x vec4`) 16-byte-aligned Rust POD mirror of `etalon::triads::bio_clinical::BioClinicalTriadUniforms`.
///
/// Contains strictly `vec4` lanes (`[f32; 4]` / `[u32; 4]`) with zero unpadded `vec3` alignment traps
/// across WGSL, SPIR-V, and WebGL2 GLSL ES 3.00 UBOs.
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct BioClinicalTriadUniforms {
    /// `[viewport_width_px, viewport_height_px, time_s, frame_index]`
    pub resolution_time_frame: [f32; 4],
    /// `[cam_x, cam_y, cam_z, exposure_ev]`
    pub cam_pos_exposure: [f32; 4],
    /// `[light_x, light_y, light_z, incident_radiance]`
    pub light_dir_intensity: [f32; 4],
    /// `[dic_bias_rad, he_hematoxylin_od, he_eosin_od, confocal_fluo_excite_nm]`
    pub microscopy_stain_params: [f32; 4],
    /// `[dicom_window_center_hu, dicom_window_width_hu, doppler_carrier_mhz, proton_range_r0_cm]`
    pub clinical_imaging_params: [f32; 4],
    /// `[mu_shear_kpa, pennate_activation01, melanin_eu_fraction, oxy_hb_spo2]`
    pub biomech_tissue_params: [f32; 4],
    /// `[dermis_scatter_scale, ocular_pupil_r_mm, core_temp_kelvin, epistemic_sigma]`
    pub biophotonics_thermal_params: [f32; 4],
    /// `[archetype_selector_mask, tonemap_and_dither_flags, sanctuary_flags, atom_base_index]`
    pub mode_sanctuary_flags: [u32; 4],
}

const _: () = assert!(core::mem::size_of::<BioClinicalTriadUniforms>() == 128);
const _: () = assert!(core::mem::align_of::<BioClinicalTriadUniforms>() == 16);

impl CanonicalAbiStruct for BioClinicalTriadUniforms {
    const WGSL_NAME: &'static str = "BioClinicalTriadUniforms";
    const EXPECTED_SIZE: usize = 128;
    const EXPECTED_ALIGN: usize = 16;
}

impl Default for BioClinicalTriadUniforms {
    fn default() -> Self {
        Self::from_viewport(1280.0, 720.0)
    }
}

impl BioClinicalTriadUniforms {
    /// Constructs calibrated clinical/biophysical triad uniforms for a viewport size in pixels.
    ///
    /// Defaults to fail-closed natural-person Sanctuary protection (`BIO_SANCTUARY_NATURAL_PERSON`)
    /// until explicitly cleared or paired with an authorized local clinical session flag.
    pub fn from_viewport(width_px: f32, height_px: f32) -> Self {
        Self {
            resolution_time_frame: [width_px.max(1.0), height_px.max(1.0), 0.0, 0.0],
            cam_pos_exposure: [0.0, 0.15, 2.35, 0.0],
            light_dir_intensity: [0.48, 0.74, 0.46, 1.85],
            microscopy_stain_params: [0.7853982, 1.15, 0.85, 488.0],
            clinical_imaging_params: [40.0, 400.0, 5.0, 14.5],
            biomech_tissue_params: [18.0, 0.68, 0.065, 0.97],
            biophotonics_thermal_params: [1.0, 2.2, 310.15, 0.12],
            mode_sanctuary_flags: [
                BIO_CLINICAL_FLAG_COMPOSITE_TRIAD | 10u32,
                0,
                BIO_SANCTUARY_NATURAL_PERSON,
                0,
            ],
        }
    }

    /// Updates `mode_sanctuary_flags.z` with explicit Sanctuary natural-person / clinical session bits.
    pub fn with_sanctuary_flags(mut self, sanctuary_flags: u32) -> Self {
        self.mode_sanctuary_flags[2] = sanctuary_flags;
        self
    }

    /// Selects a primary archetype index `0..=13` (`BIO-17..=BIO-30`) and optional composite synthesis.
    pub fn with_archetype_index(mut self, bio_index_0_to_13: u32, composite_mode: bool) -> Self {
        let clamped = bio_index_0_to_13.min(13);
        let composite_bit = if composite_mode {
            BIO_CLINICAL_FLAG_COMPOSITE_TRIAD
        } else {
            0
        };
        self.mode_sanctuary_flags[0] = clamped | composite_bit;
        self
    }
}

/// Registers `etalon::triads::bio_clinical` in an existing [`WeslModuleRegistry`].
pub fn register_bio_clinical_triad(registry: &mut WeslModuleRegistry) -> Result<(), WeslError> {
    registry.register_or_replace(WESL_TRIAD_BIO_CLINICAL_MODULE, WESL_TRIAD_BIO_CLINICAL_SRC)
}

/// Links `etalon::triads::bio_clinical` with `etalon::std::*`, `etalon::anvil::overrides`,
/// and `etalon::domain::bio`.
pub fn link_bio_clinical_triad(
    flags: &BTreeMap<String, bool>,
) -> Result<LinkedWeslShader, WeslError> {
    let mut registry = WeslModuleRegistry::new();
    register_etalon_domain_modules(&mut registry)?;
    register_bio_clinical_triad(&mut registry)?;
    registry.link(WESL_TRIAD_BIO_CLINICAL_MODULE, flags)
}

/// Verifies [`BioClinicalTriadUniforms`] size, alignment, and member offsets against Prism's WGSL `Layouter`.
#[cfg(feature = "prism-validate")]
pub fn verify_bio_clinical_triad_uniforms_layout(
) -> Result<VerifiedStructLayout, LayoutMismatchError> {
    let linked = link_bio_clinical_triad(&BTreeMap::new())
        .map_err(|err| LayoutMismatchError::WgslParse(err.to_string()))?;

    verify_wgsl_struct_layout(
        &linked.wgsl,
        "BioClinicalTriadUniforms",
        size_of::<BioClinicalTriadUniforms>(),
        align_of::<BioClinicalTriadUniforms>(),
        &[
            (
                "resolution_time_frame",
                offset_of!(BioClinicalTriadUniforms, resolution_time_frame),
            ),
            (
                "cam_pos_exposure",
                offset_of!(BioClinicalTriadUniforms, cam_pos_exposure),
            ),
            (
                "light_dir_intensity",
                offset_of!(BioClinicalTriadUniforms, light_dir_intensity),
            ),
            (
                "microscopy_stain_params",
                offset_of!(BioClinicalTriadUniforms, microscopy_stain_params),
            ),
            (
                "clinical_imaging_params",
                offset_of!(BioClinicalTriadUniforms, clinical_imaging_params),
            ),
            (
                "biomech_tissue_params",
                offset_of!(BioClinicalTriadUniforms, biomech_tissue_params),
            ),
            (
                "biophotonics_thermal_params",
                offset_of!(BioClinicalTriadUniforms, biophotonics_thermal_params),
            ),
            (
                "mode_sanctuary_flags",
                offset_of!(BioClinicalTriadUniforms, mode_sanctuary_flags),
            ),
        ],
    )
}

/// Links and specializes `etalon::triads::bio_clinical` for a target [`AnvilPipelineOverrides`] profile.
#[cfg(feature = "prism-validate")]
pub fn specialize_bio_clinical_triad_for_anvil(
    overrides: &AnvilPipelineOverrides,
    flags: &BTreeMap<String, bool>,
) -> Result<SpecializedAnvilOutputs, WeslError> {
    let linked = link_bio_clinical_triad(flags)?;
    specialize_wesl_for_anvil(&linked.wgsl, overrides)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wesl_domains::catalog::canonical_256_archetype_catalog;
    #[cfg(feature = "prism-validate")]
    use crate::wesl_linker::{validate_linked_multi_backend, MultiBackendValidationConfig};

    #[test]
    fn bio_clinical_archetype_codes_and_uniforms_pod_roundtrip() {
        assert_eq!(BIO_CLINICAL_ARCHETYPE_CODES.len(), 14);
        assert_eq!(BIO_CLINICAL_ARCHETYPE_CODES[0], "BIO-17");
        assert_eq!(BIO_CLINICAL_ARCHETYPE_CODES[13], "BIO-30");

        let catalog = canonical_256_archetype_catalog();
        for (offset, expected_code) in BIO_CLINICAL_ARCHETYPE_CODES.iter().enumerate() {
            let expected = format!("BIO-{}", 17 + offset);
            assert_eq!(*expected_code, expected);
            assert!(
                catalog.iter().any(|entry| entry.code == *expected_code),
                "missing `{expected_code}` from canonical 256-archetype catalog"
            );
        }

        assert_eq!(core::mem::size_of::<BioClinicalTriadUniforms>(), 128);
        assert_eq!(core::mem::align_of::<BioClinicalTriadUniforms>(), 16);

        let u = BioClinicalTriadUniforms::from_viewport(1920.0, 1080.0)
            .with_sanctuary_flags(
                BIO_SANCTUARY_NATURAL_PERSON | BIO_SANCTUARY_EXPLICIT_LOCAL_CLINICAL,
            )
            .with_archetype_index(10, true);
        let bytes = u.as_abi_bytes();
        assert_eq!(bytes.len(), 128);
        let roundtrip: &BioClinicalTriadUniforms = bytemuck::from_bytes(bytes);
        assert_eq!(*roundtrip, u);
        assert_eq!(u.resolution_time_frame[0], 1920.0);
        assert_eq!(u.resolution_time_frame[1], 1080.0);
        assert_eq!(
            u.mode_sanctuary_flags[0],
            10u32 | BIO_CLINICAL_FLAG_COMPOSITE_TRIAD
        );
        assert_eq!(
            u.mode_sanctuary_flags[2],
            BIO_SANCTUARY_NATURAL_PERSON | BIO_SANCTUARY_EXPLICIT_LOCAL_CLINICAL
        );
    }

    #[cfg(feature = "prism-validate")]
    #[test]
    fn bio_clinical_uniforms_wgsl_layout_matches_rust_pod() {
        let verified = verify_bio_clinical_triad_uniforms_layout().expect(
            "BioClinicalTriadUniforms WGSL struct layout must match 128-byte Rust POD mirror",
        );
        assert_eq!(verified.struct_name, "BioClinicalTriadUniforms");
        assert_eq!(verified.size, 128);
        assert_eq!(verified.align, 16);
        assert_eq!(
            verified.fields.iter().map(|f| f.offset).collect::<Vec<_>>(),
            vec![0, 16, 32, 48, 64, 80, 96, 112]
        );
    }

    #[cfg(feature = "prism-validate")]
    #[test]
    fn bio_clinical_triad_specializes_h0_h3_h5_and_emits_webgl2_es300() {
        use anvil_gpu::{AnvilHwProfile, AssuranceClass, ColabWorkerProfile, EmfSinkOverride};

        let flags = BTreeMap::new();
        let linked = link_bio_clinical_triad(&flags)
            .expect("etalon::triads::bio_clinical must link cleanly");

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
            AssuranceClass::A3FiduciaryClinical,
            EmfSinkOverride::Sink0TristimulusDisplayHdr,
        );

        assert_eq!(h0.anvil_hw_profile, AnvilHwProfile::H0WasmWebGl2);
        assert_eq!(h3.anvil_hw_profile, AnvilHwProfile::H3DesktopDgpu);
        assert_eq!(h5.anvil_hw_profile, AnvilHwProfile::H5ExhibitionCinema);

        let out_h0 = specialize_wesl_for_anvil(&linked.wgsl, &h0)
            .expect("H0 WebGL2 bio_clinical specialization must succeed");
        let out_h3 = specialize_wesl_for_anvil(&linked.wgsl, &h3)
            .expect("H3 dGPU bio_clinical specialization must succeed");
        let out_h5 = specialize_wesl_for_anvil(&linked.wgsl, &h5)
            .expect("H5 Cinema bio_clinical specialization must succeed");

        let expected_entries = vec![
            BIO_CLINICAL_COMPUTE_ENTRY.to_string(),
            BIO_CLINICAL_FRAGMENT_ENTRY.to_string(),
            BIO_CLINICAL_VERTEX_ENTRY.to_string(),
        ];

        let all = [&out_h0, &out_h3, &out_h5];
        for out in all {
            assert_eq!(out.spirv_words.first().copied(), Some(0x0723_0203));
            assert_eq!(out.entry_points, expected_entries);
            assert!(out
                .applied_override_keys
                .contains(&"ANVIL_HW_PROFILE".to_string()));
        }

        // Only H0WasmWebGl2 emits WebGL2 GLSL ES 3.00 outputs (vertex + fragment, skipping compute).
        assert_eq!(out_h0.glsl_es300_sources.len(), 2);
        for glsl in &out_h0.glsl_es300_sources {
            assert!(glsl.source.starts_with("#version 300 es"));
            assert!(glsl.source.contains("precision highp float;"));
        }
        let fs_glsl = out_h0
            .glsl_es300_sources
            .iter()
            .find(|ep| ep.entry_point == BIO_CLINICAL_FRAGMENT_ENTRY)
            .expect("H0 GLSL ES 3.00 must contain fs_bio_clinical_present");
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
                    "profiles {:?} and {:?} must specialize to distinct SPIR-V",
                    all[i].hw_profile, all[j].hw_profile
                );
                assert_ne!(
                    all[i].specialized_digest, all[j].specialized_digest,
                    "profiles {:?} and {:?} must yield distinct BLAKE3 digests",
                    all[i].hw_profile, all[j].hw_profile
                );
            }
        }

        let out_h0_repeat = specialize_bio_clinical_triad_for_anvil(&h0, &flags)
            .expect("H0 deterministic repeat specialization must succeed");
        assert_eq!(out_h0, out_h0_repeat);
    }

    #[cfg(feature = "prism-validate")]
    #[test]
    fn bio_clinical_triad_passes_multi_backend_validation() {
        let linked = link_bio_clinical_triad(&BTreeMap::new())
            .expect("etalon::triads::bio_clinical must link cleanly");
        let report =
            validate_linked_multi_backend(&linked.wgsl, &MultiBackendValidationConfig::default())
                .expect("bio_clinical triad must validate across WGSL, SPIR-V, and GLSL ES 3.00");
        assert_eq!(report.binding_count, 4);
        assert_eq!(report.entry_points.len(), 3);
        assert!(report.spirv_words.is_some());
        assert_eq!(report.glsl_es300_sources.len(), 2);
    }
}
