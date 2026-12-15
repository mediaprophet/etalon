//! SOTA Three-Stage GPU Kernel Triad for `SEN-01..14`:
//! Dual-Band Waveform LiDAR, InSAR/SAR SBR Phaseogram, FDTD GPR Subsurface Radargram,
//! Hyperspectral Pushbroom Twin, Neuromorphic DVS, Differentiable Zernike Calibration,
//! Micro-CT Radon, Cooperative EnKF Assimilation, Fourier-Mellin PUF, AirCode Steganography,
//! 40 kHz Gor'kov Ultrasonic Trap, Fail-Closed Sanctuary Veil, Josang/GUM Epistemic Lens,
//! and Cooperative `+1`-Padded 65-Slot Workgroup Bit-Exact Kulisch Q32.32 Superaccumulator.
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
#[cfg(feature = "prism-validate")]
use crate::wesl_stdlib::host_types::{BifurcationContext16, Emf64WaveAtom, M64ConstitutiveAtom};

/// Canonical WESL module path for [`WESL_TRIAD_SEN_EMPIRICAL_SRC`].
pub const WESL_TRIAD_SEN_EMPIRICAL_MODULE: &str = "etalon::triads::sen_empirical";

/// Raw WESL source for `etalon::triads::sen_empirical`.
pub const WESL_TRIAD_SEN_EMPIRICAL_SRC: &str = include_str!("sen_empirical.wesl");

/// Ordered list of all 14 empirical sensing, calibration, fiduciary, Sanctuary, and Kulisch archetypes (`SEN-01..14`).
pub const SEN_EMPIRICAL_ARCHETYPE_CODES: [&str; 14] = [
    "SEN-01", "SEN-02", "SEN-03", "SEN-04", "SEN-05", "SEN-06", "SEN-07", "SEN-08", "SEN-09",
    "SEN-10", "SEN-11", "SEN-12", "SEN-13", "SEN-14",
];

/// Stage 1 (`@compute @workgroup_size(64, 1, 1)`) entry point name.
pub const SEN_EMPIRICAL_COMPUTE_ENTRY: &str = "cs_sen_empirical_dispatch";

/// Stage 2 (3-vertex fullscreen triangle `@vertex`) entry point name.
pub const SEN_EMPIRICAL_VERTEX_ENTRY: &str = "vs_sen_empirical_fullscreen";

/// Stage 3 (`@fragment` unconditional analytical AA + IGN present) entry point name.
pub const SEN_EMPIRICAL_FRAGMENT_ENTRY: &str = "fs_sen_empirical_present";

/// Enables composite multi-archetype triad synthesis across all 14 `SEN-01..14` channels (`dispatch_sanctuary_flags[0]` bit 16).
pub const SEN_EMPIRICAL_FLAG_COMPOSITE_TRIAD: u32 = 1u32 << 16;

/// Routes per-atom archetype opcode from `(atom.epistemic_flags >> 16) & 0xF` (`dispatch_sanctuary_flags[2]` bit 4).
pub const SEN_EMPIRICAL_FLAG_PER_ATOM_OPCODE: u32 = 1u32 << 4;

/// Marks subject/parcel telemetry as inside a restricted natural-person Sanctuary volume (`dispatch_sanctuary_flags[3]` bit 0).
pub const SEN_SANCTUARY_RESTRICTED_VOLUME: u32 = 1u32 << 0;

/// Marks an explicit authorized local custodian grant (`dispatch_sanctuary_flags[3]` bit 1).
pub const SEN_SANCTUARY_LOCAL_CUSTODIAN_GRANT: u32 = 1u32 << 1;

/// Forces Kulisch Q32.32 superaccumulator mean sealing in output metadata (`dispatch_sanctuary_flags[3]` bit 2).
pub const SEN_FLAG_FORCE_KULISCH_TREE: u32 = 1u32 << 2;

/// 160-byte (`10 x vec4`) 16-byte-aligned Rust POD mirror of
/// `etalon::triads::sen_empirical::SenEmpiricalTriadUniforms`.
///
/// Uses strictly 16-byte-aligned `[f32; 4]` / `[u32; 4]` lanes with zero unpadded `vec3` alignment traps
/// across WGSL, SPIR-V, and WebGL2 GLSL ES 3.00 UBOs.
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct SenEmpiricalTriadUniforms {
    /// `[viewport_width_px, viewport_height_px, frame_index, dither_gain]`
    pub resolution_frame_dither: [f32; 4],
    /// `[time_s, exposure_ev, oklab_contrast, oklab_chroma]`
    pub time_exposure_grade: [f32; 4],
    /// `[lidar_range_m, water_depth_m, turbidity_kd, insar_los_disp_mm]`
    pub lidar_insar_params: [f32; 4],
    /// `[radar_wavelength_mm, gpr_eps_r1, gpr_eps_r2, gpr_sigma_sm]`
    pub radar_gpr_params: [f32; 4],
    /// `[plume_gas_conc, dvs_contrast_thresh_c, microct_i0_counts, microct_scatter_frac]`
    pub hyperspectral_dvs_params: [f32; 4],
    /// `[z4_defocus, z7_coma_x, z11_spherical, sensor_gain_bias]`
    pub calibration_zernike_params: [f32; 4],
    /// `[enkf_obs_bias, enkf_obs_var_r, stego_cavity_gap_mm, stego_mu_eff_per_mm]`
    pub enkf_stego_params: [f32; 4],
    /// `[gorkov_pressure_rms_pa, gorkov_vel_rms_ms, gorkov_bead_radius_mm, gum_type_b_sigma]`
    pub gorkov_epistemic_params: [f32; 4],
    /// `[josang_belief_prior, josang_disbelief_prior, josang_uncertainty_prior, kulisch_quant_scale]`
    pub josang_prior_bdu_scale: [f32; 4],
    /// `[archetype_selector_flags, lens_mode_0_7, tonemap_epistemic_flags, sanctuary_and_kulisch_flags]`
    pub dispatch_sanctuary_flags: [u32; 4],
}

const _: () = assert!(core::mem::size_of::<SenEmpiricalTriadUniforms>() == 160);
const _: () = assert!(core::mem::align_of::<SenEmpiricalTriadUniforms>() == 16);

impl CanonicalAbiStruct for SenEmpiricalTriadUniforms {
    const WGSL_NAME: &'static str = "SenEmpiricalTriadUniforms";
    const EXPECTED_SIZE: usize = 160;
    const EXPECTED_ALIGN: usize = 16;
}

impl Default for SenEmpiricalTriadUniforms {
    fn default() -> Self {
        Self::from_viewport(1280.0, 720.0)
    }
}

impl SenEmpiricalTriadUniforms {
    /// Constructs calibrated empirical sensing, metrology, calibration, and Sanctuary defaults for a viewport.
    ///
    /// Defaults to fail-closed natural-person Sanctuary protection (`SEN_SANCTUARY_RESTRICTED_VOLUME`)
    /// until explicitly cleared or paired with an authorized custodian grant.
    pub fn from_viewport(width_px: f32, height_px: f32) -> Self {
        let w = width_px.max(1.0);
        let h = height_px.max(1.0);
        Self {
            resolution_frame_dither: [w, h, 0.0, 0.85],
            time_exposure_grade: [0.0, 0.0, 1.04, 1.04],
            lidar_insar_params: [180.0, 6.5, 0.14, 12.0],
            radar_gpr_params: [56.0, 1.0, 9.2, 0.018],
            hyperspectral_dvs_params: [0.35, 0.18, 4096.0, 0.04],
            calibration_zernike_params: [0.12, -0.06, 0.04, 1.04],
            enkf_stego_params: [0.035, 0.04, 0.28, 0.42],
            gorkov_epistemic_params: [620.0, 1.45, 1.8, 0.08],
            josang_prior_bdu_scale: [0.76, 0.12, 0.12, 1024.0],
            dispatch_sanctuary_flags: [
                SEN_EMPIRICAL_FLAG_COMPOSITE_TRIAD | 13u32,
                0,
                0,
                SEN_SANCTUARY_RESTRICTED_VOLUME | SEN_FLAG_FORCE_KULISCH_TREE,
            ],
        }
    }

    /// Updates viewport width and height in pixels.
    pub fn set_viewport(&mut self, width_px: f32, height_px: f32) {
        self.resolution_frame_dither[0] = width_px.max(1.0);
        self.resolution_frame_dither[1] = height_px.max(1.0);
    }

    /// Selects a primary archetype index `0..=13` (`SEN-01..=SEN-14`) and optional composite synthesis.
    pub fn with_archetype_index(mut self, sen_index_0_to_13: u32, composite_mode: bool) -> Self {
        let clamped = sen_index_0_to_13.min(13);
        let composite_bit = if composite_mode {
            SEN_EMPIRICAL_FLAG_COMPOSITE_TRIAD
        } else {
            0
        };
        self.dispatch_sanctuary_flags[0] = clamped | composite_bit;
        self
    }

    /// Selects a diagnostic / fiduciary lens mode (`0`..=`7`).
    pub fn with_lens_mode(mut self, lens_mode: u32) -> Self {
        self.dispatch_sanctuary_flags[1] = lens_mode.min(7);
        self
    }

    /// Updates `dispatch_sanctuary_flags[3]` with explicit Sanctuary and Kulisch control bits.
    pub fn with_sanctuary_flags(mut self, sanctuary_flags: u32) -> Self {
        self.dispatch_sanctuary_flags[3] = sanctuary_flags;
        self
    }

    /// Sets the fixed-point Kulisch Q32.32 quantization scale factor (`>= 1.0`).
    pub fn with_kulisch_scale(mut self, quant_scale: f32) -> Self {
        self.josang_prior_bdu_scale[3] = quant_scale.max(1.0);
        self
    }
}

/// Registers `etalon::triads::sen_empirical` inside an existing [`WeslModuleRegistry`].
pub fn register_sen_empirical_triad(registry: &mut WeslModuleRegistry) -> Result<(), WeslError> {
    registry.register_or_replace(
        WESL_TRIAD_SEN_EMPIRICAL_MODULE,
        WESL_TRIAD_SEN_EMPIRICAL_SRC,
    )
}

/// Links `etalon::triads::sen_empirical` with `etalon::std::*`, `etalon::anvil::overrides`,
/// and `etalon::domain::sense`.
pub fn link_sen_empirical_triad(
    flags: &BTreeMap<String, bool>,
) -> Result<LinkedWeslShader, WeslError> {
    let mut registry = WeslModuleRegistry::new();
    register_etalon_domain_modules(&mut registry)?;
    register_sen_empirical_triad(&mut registry)?;
    registry.link(WESL_TRIAD_SEN_EMPIRICAL_MODULE, flags)
}

/// Verifies [`SenEmpiricalTriadUniforms`], [`M64ConstitutiveAtom`], [`Emf64WaveAtom`], and
/// [`BifurcationContext16`] Rust POD layouts against Prism's WGSL `Layouter`.
#[cfg(feature = "prism-validate")]
pub fn verify_sen_empirical_triad_layouts() -> Result<Vec<VerifiedStructLayout>, LayoutMismatchError>
{
    let linked = link_sen_empirical_triad(&BTreeMap::new())
        .map_err(|err| LayoutMismatchError::WgslParse(err.to_string()))?;
    let wgsl = &linked.wgsl;

    let mut verified = Vec::with_capacity(4);
    verified.push(verify_wgsl_struct_layout(
        wgsl,
        "SenEmpiricalTriadUniforms",
        size_of::<SenEmpiricalTriadUniforms>(),
        align_of::<SenEmpiricalTriadUniforms>(),
        &[
            (
                "resolution_frame_dither",
                offset_of!(SenEmpiricalTriadUniforms, resolution_frame_dither),
            ),
            (
                "time_exposure_grade",
                offset_of!(SenEmpiricalTriadUniforms, time_exposure_grade),
            ),
            (
                "lidar_insar_params",
                offset_of!(SenEmpiricalTriadUniforms, lidar_insar_params),
            ),
            (
                "radar_gpr_params",
                offset_of!(SenEmpiricalTriadUniforms, radar_gpr_params),
            ),
            (
                "hyperspectral_dvs_params",
                offset_of!(SenEmpiricalTriadUniforms, hyperspectral_dvs_params),
            ),
            (
                "calibration_zernike_params",
                offset_of!(SenEmpiricalTriadUniforms, calibration_zernike_params),
            ),
            (
                "enkf_stego_params",
                offset_of!(SenEmpiricalTriadUniforms, enkf_stego_params),
            ),
            (
                "gorkov_epistemic_params",
                offset_of!(SenEmpiricalTriadUniforms, gorkov_epistemic_params),
            ),
            (
                "josang_prior_bdu_scale",
                offset_of!(SenEmpiricalTriadUniforms, josang_prior_bdu_scale),
            ),
            (
                "dispatch_sanctuary_flags",
                offset_of!(SenEmpiricalTriadUniforms, dispatch_sanctuary_flags),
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
        "BifurcationContext16",
        size_of::<BifurcationContext16>(),
        align_of::<BifurcationContext16>(),
        &[
            ("mask_low", offset_of!(BifurcationContext16, mask_low)),
            ("mask_high", offset_of!(BifurcationContext16, mask_high)),
            (
                "epistemic_primary",
                offset_of!(BifurcationContext16, epistemic_primary),
            ),
            (
                "confidence_alpha",
                offset_of!(BifurcationContext16, confidence_alpha),
            ),
        ],
    )?);

    Ok(verified)
}

/// Links and specializes `etalon::triads::sen_empirical` for a target [`AnvilPipelineOverrides`] profile.
#[cfg(feature = "prism-validate")]
pub fn specialize_sen_empirical_triad_for_anvil(
    overrides: &AnvilPipelineOverrides,
    flags: &BTreeMap<String, bool>,
) -> Result<SpecializedAnvilOutputs, WeslError> {
    let linked = link_sen_empirical_triad(flags)?;
    specialize_wesl_for_anvil(&linked.wgsl, overrides)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wesl_domains::catalog::canonical_256_archetype_catalog;

    #[test]
    fn sen_empirical_archetype_codes_and_uniforms_pod_roundtrip() {
        assert_eq!(SEN_EMPIRICAL_ARCHETYPE_CODES.len(), 14);
        assert_eq!(SEN_EMPIRICAL_ARCHETYPE_CODES[0], "SEN-01");
        assert_eq!(SEN_EMPIRICAL_ARCHETYPE_CODES[13], "SEN-14");

        let catalog = canonical_256_archetype_catalog();
        for (offset, expected_code) in SEN_EMPIRICAL_ARCHETYPE_CODES.iter().enumerate() {
            let expected = format!("SEN-{:02}", 1 + offset);
            assert_eq!(*expected_code, expected);
            let entry = catalog
                .iter()
                .find(|entry| entry.code == *expected_code)
                .unwrap_or_else(|| {
                    panic!("missing `{expected_code}` from canonical 256-archetype catalog")
                });
            assert!(
                WESL_TRIAD_SEN_EMPIRICAL_SRC.contains(entry.wesl_kernel_fn),
                "sen_empirical triad must invoke `{}` for `{expected_code}`",
                entry.wesl_kernel_fn
            );
        }

        assert_eq!(core::mem::size_of::<SenEmpiricalTriadUniforms>(), 160);
        assert_eq!(core::mem::align_of::<SenEmpiricalTriadUniforms>(), 16);

        let mut u = SenEmpiricalTriadUniforms::from_viewport(1920.0, 1080.0)
            .with_archetype_index(13, true)
            .with_lens_mode(6)
            .with_sanctuary_flags(
                SEN_SANCTUARY_RESTRICTED_VOLUME | SEN_SANCTUARY_LOCAL_CUSTODIAN_GRANT,
            )
            .with_kulisch_scale(4096.0);
        u.set_viewport(2560.0, 1440.0);

        let bytes = u.as_abi_bytes();
        assert_eq!(bytes.len(), 160);
        let roundtrip: &SenEmpiricalTriadUniforms = bytemuck::from_bytes(bytes);
        assert_eq!(*roundtrip, u);
        assert_eq!(u.resolution_frame_dither[0], 2560.0);
        assert_eq!(u.resolution_frame_dither[1], 1440.0);
        assert_eq!(
            u.dispatch_sanctuary_flags[0],
            13u32 | SEN_EMPIRICAL_FLAG_COMPOSITE_TRIAD
        );
        assert_eq!(u.dispatch_sanctuary_flags[1], 6);
        assert_eq!(
            u.dispatch_sanctuary_flags[3],
            SEN_SANCTUARY_RESTRICTED_VOLUME | SEN_SANCTUARY_LOCAL_CUSTODIAN_GRANT
        );
        assert_eq!(u.josang_prior_bdu_scale[3], 4096.0);

        let default_u = SenEmpiricalTriadUniforms::default();
        assert_ne!(
            default_u.dispatch_sanctuary_flags[3] & SEN_SANCTUARY_RESTRICTED_VOLUME,
            0,
            "default uniforms must maintain fail-closed Sanctuary protection"
        );
        assert_eq!(
            default_u.dispatch_sanctuary_flags[3] & SEN_SANCTUARY_LOCAL_CUSTODIAN_GRANT,
            0
        );
    }

    #[cfg(feature = "prism-validate")]
    #[test]
    fn sen_empirical_prism_struct_layouts_and_multi_backend_validate() {
        use crate::wesl_linker::{validate_linked_multi_backend, MultiBackendValidationConfig};

        let verified = verify_sen_empirical_triad_layouts()
            .expect("sen_empirical WGSL structs must match Rust POD layouts");
        assert_eq!(verified.len(), 4);

        assert_eq!(verified[0].struct_name, "SenEmpiricalTriadUniforms");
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
        assert_eq!(verified[3].struct_name, "BifurcationContext16");
        assert_eq!(verified[3].size, 16);

        let linked = link_sen_empirical_triad(&BTreeMap::new())
            .expect("etalon::triads::sen_empirical must link cleanly");
        assert!(!linked.wgsl.contains("import "));
        let report =
            validate_linked_multi_backend(&linked.wgsl, &MultiBackendValidationConfig::default())
                .expect("sen_empirical triad must validate across WGSL, SPIR-V, and GLSL ES 3.00");
        assert_eq!(
            report.entry_points,
            vec![
                SEN_EMPIRICAL_COMPUTE_ENTRY,
                SEN_EMPIRICAL_FRAGMENT_ENTRY,
                SEN_EMPIRICAL_VERTEX_ENTRY,
            ]
        );
        assert_eq!(report.binding_count, 6);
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
                .any(|s| s.entry_point == SEN_EMPIRICAL_FRAGMENT_ENTRY
                    && s.source.contains("usampler2D")),
            "GLSL ES 3.00 fragment shader must lower readonly storage buffers to usampler2D"
        );
    }

    #[cfg(feature = "prism-validate")]
    #[test]
    fn sen_empirical_triad_specializes_h0_h3_h5_and_emits_webgl2_es300() {
        use crate::wesl_stdlib::anvil_bridge::ANVIL_OVERRIDE_NAMES;
        use anvil_gpu::{
            AnvilHwProfile, AssuranceClass, ColabWorkerProfile, EmfSinkOverride, FidelityTier,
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
            EmfSinkOverride::Sink2OfflineHyperspectralCube,
        );

        assert_eq!(h0.anvil_hw_profile, AnvilHwProfile::H0WasmWebGl2);
        assert_eq!(h3.anvil_hw_profile, AnvilHwProfile::H3DesktopDgpu);
        assert_eq!(h5.anvil_hw_profile, AnvilHwProfile::H5ExhibitionCinema);
        assert_eq!(h5.fidelity_tier, FidelityTier::F5CinemaReference);

        let out_h0 = specialize_sen_empirical_triad_for_anvil(&h0, &flags)
            .expect("H0 WebGL2 sen_empirical specialization must succeed");
        let out_h3 = specialize_sen_empirical_triad_for_anvil(&h3, &flags)
            .expect("H3 dGPU sen_empirical specialization must succeed");
        let out_h5 = specialize_sen_empirical_triad_for_anvil(&h5, &flags)
            .expect("H5 Cinema Kulisch sen_empirical specialization must succeed");

        let expected_entries = vec![
            SEN_EMPIRICAL_COMPUTE_ENTRY.to_string(),
            SEN_EMPIRICAL_FRAGMENT_ENTRY.to_string(),
            SEN_EMPIRICAL_VERTEX_ENTRY.to_string(),
        ];

        let all = [&out_h0, &out_h3, &out_h5];
        for out in all {
            assert_eq!(out.spirv_words.first().copied(), Some(0x0723_0203));
            assert_eq!(out.entry_points, expected_entries);
            assert_eq!(out.pipeline_constants.len(), 18);
            assert_eq!(out.applied_override_keys.len(), 18);
            for name in ANVIL_OVERRIDE_NAMES {
                assert!(out.pipeline_constants.contains_key(name));
                assert!(out.applied_override_keys.iter().any(|k| k.as_str() == name));
            }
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
            .find(|ep| ep.entry_point == SEN_EMPIRICAL_FRAGMENT_ENTRY)
            .expect("H0 GLSL ES 3.00 must contain fs_sen_empirical_present");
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

        let out_h0_repeat = specialize_sen_empirical_triad_for_anvil(&h0, &flags)
            .expect("H0 deterministic repeat specialization must succeed");
        assert_eq!(out_h0, out_h0_repeat);
    }
}
