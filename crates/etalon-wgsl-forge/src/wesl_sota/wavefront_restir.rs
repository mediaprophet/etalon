//! SOTA Extension A (`etalon::sota::wavefront_restir`) host ABI mirrors, WESL linker helpers,
//! and Anvil hardware-profile specialization verification.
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
use crate::wesl_linker::{LinkedWeslShader, WeslError, WeslModuleRegistry};
use crate::wesl_stdlib::abi_compat::CanonicalAbiStruct;
#[cfg(feature = "prism-validate")]
use crate::wesl_stdlib::anvil_bridge::{specialize_wesl_for_anvil, SpecializedAnvilOutputs};
use crate::wesl_stdlib::register_etalon_stdlib;

/// Canonical WESL module path for [`WESL_SOTA_WAVEFRONT_RESTIR_SRC`].
pub const WESL_SOTA_WAVEFRONT_RESTIR_MODULE: &str = "etalon::sota::wavefront_restir";

/// Raw WESL source for `etalon::sota::wavefront_restir`.
pub const WESL_SOTA_WAVEFRONT_RESTIR_SRC: &str = include_str!("wavefront_restir.wesl");

/// Enables temporal ReSTIR reservoir reuse against `wf_prev_reservoirs` (`viewport_frame.w` bit 16).
pub const WF_CAMERA_FLAG_TEMPORAL_REUSE: u32 = 1u32 << 16;

/// Disables cooperative 8x8 `+1`-padded tile spatial neighbor reuse (`viewport_frame.w` bit 17).
pub const WF_CAMERA_FLAG_DISABLE_SPATIAL_REUSE: u32 = 1u32 << 17;

/// 96-byte (`6 x vec4`) 16-byte-aligned Rust POD mirror of `WavefrontCameraUniforms`.
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct WavefrontCameraUniforms {
    /// `[cam_origin_x, cam_origin_y, cam_origin_z, tan_half_fov]`
    pub cam_origin_fov: [f32; 4],
    /// `[cam_forward_x, cam_forward_y, cam_forward_z, aspect_ratio]`
    pub cam_forward_aspect: [f32; 4],
    /// `[cam_right_x, cam_right_y, cam_right_z, time_s]`
    pub cam_right_time: [f32; 4],
    /// `[cam_up_x, cam_up_y, cam_up_z, exposure_ev]`
    pub cam_up_exposure: [f32; 4],
    /// `[width_px, height_px, frame_index, requested_bounces_and_flags]`
    pub viewport_frame: [u32; 4],
    /// `[sun_dir_x, sun_dir_y, sun_dir_z, radiance_firefly_clamp]`
    pub env_sun_clamp: [f32; 4],
}

const _: () = assert!(core::mem::size_of::<WavefrontCameraUniforms>() == 96);
const _: () = assert!(core::mem::align_of::<WavefrontCameraUniforms>() == 16);

impl Default for WavefrontCameraUniforms {
    fn default() -> Self {
        Self::from_viewport(1280, 720)
    }
}

impl WavefrontCameraUniforms {
    /// Constructs a calibrated camera uniform block looking toward the origin for `(width, height)`.
    pub fn from_viewport(width_px: u32, height_px: u32) -> Self {
        let w = width_px.max(1);
        let h = height_px.max(1);
        let aspect = (w as f32) / (h as f32);
        Self {
            cam_origin_fov: [0.0, 1.35, 5.2, 0.57735026],
            cam_forward_aspect: [0.0, -0.08, -0.9967949, aspect],
            cam_right_time: [1.0, 0.0, 0.0, 0.0],
            cam_up_exposure: [0.0, 0.9967949, -0.08, 0.0],
            viewport_frame: [w, h, 0, WF_CAMERA_FLAG_TEMPORAL_REUSE],
            env_sun_clamp: [0.42, 0.80, 0.42, 16.0],
        }
    }
}

/// 64-byte (`4 x vec4`) 16-byte-aligned Rust POD mirror of `WavefrontRayState`.
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct WavefrontRayState {
    /// `[origin_x, origin_y, origin_z, t_min]`
    pub origin_tmin: [f32; 4],
    /// `[dir_x, dir_y, dir_z, t_max]`
    pub dir_tmax: [f32; 4],
    /// Four equidistant stratified hero + companion wavelengths in `[380.0, 780.0]` nm.
    pub hero_lambda_nm: [f32; 4],
    /// `[pixel_idx, bounce_depth, prng_seed, status_and_material_flags]`
    pub pixel_bounce_flags: [u32; 4],
}

const _: () = assert!(core::mem::size_of::<WavefrontRayState>() == 64);
const _: () = assert!(core::mem::align_of::<WavefrontRayState>() == 16);

impl CanonicalAbiStruct for WavefrontRayState {
    const WGSL_NAME: &'static str = "WavefrontRayState";
    const EXPECTED_SIZE: usize = 64;
    const EXPECTED_ALIGN: usize = 16;
}

/// 64-byte (`4 x vec4`) 16-byte-aligned Rust POD mirror of `RestirReservoir`.
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct RestirReservoir {
    /// `[sample_pos_x, sample_pos_y, sample_pos_z, reconnection_shift_jacobian]`
    pub sample_pos_jacobian: [f32; 4],
    /// `[sample_rad_0, sample_rad_1, sample_rad_2, target_pdf_p_hat]`
    pub sample_radiance_lum: [f32; 4],
    /// `[w_sum, unbiased_weight_W, sample_count_M, visibility_confidence]`
    pub w_sum_weight_m: [f32; 4],
    /// `[packed_surf_normal, packed_sample_normal, packed_depth_rough_f16x2, validity_mat_flags]`
    pub normal_meta_u32: [u32; 4],
}

const _: () = assert!(core::mem::size_of::<RestirReservoir>() == 64);
const _: () = assert!(core::mem::align_of::<RestirReservoir>() == 16);

impl CanonicalAbiStruct for RestirReservoir {
    const WGSL_NAME: &'static str = "RestirReservoir";
    const EXPECTED_SIZE: usize = 64;
    const EXPECTED_ALIGN: usize = 16;
}

/// 64-byte (`4 x vec4`) 16-byte-aligned Rust POD mirror of `SpectralPathThroughput`.
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct SpectralPathThroughput {
    /// Four-lane spectral path throughput `beta(lambda_0..lambda_3)`.
    pub beta_throughput4: [f32; 4],
    /// Four-lane accumulated spectral radiance `L(lambda_0..lambda_3)`.
    pub accum_radiance4: [f32; 4],
    /// `[stokes_q, stokes_u, stokes_v, degree_of_polarization]`
    pub stokes_quv_dop: [f32; 4],
    /// Four-lane hero-wavelength MIS weights / spectral PDF metadata.
    pub pdf_mis_wavelength_meta: [f32; 4],
}

const _: () = assert!(core::mem::size_of::<SpectralPathThroughput>() == 64);
const _: () = assert!(core::mem::align_of::<SpectralPathThroughput>() == 16);

impl CanonicalAbiStruct for SpectralPathThroughput {
    const WGSL_NAME: &'static str = "SpectralPathThroughput";
    const EXPECTED_SIZE: usize = 64;
    const EXPECTED_ALIGN: usize = 16;
}

/// Registers `etalon::sota::wavefront_restir` inside an existing [`WeslModuleRegistry`].
pub fn register_wavefront_restir(registry: &mut WeslModuleRegistry) -> Result<(), WeslError> {
    registry.register_or_replace(
        WESL_SOTA_WAVEFRONT_RESTIR_MODULE,
        WESL_SOTA_WAVEFRONT_RESTIR_SRC,
    )
}

/// Links `etalon::sota::wavefront_restir` together with `etalon::std::*` and `etalon::anvil::overrides`.
pub fn link_wavefront_restir(
    flags: &BTreeMap<String, bool>,
) -> Result<LinkedWeslShader, WeslError> {
    let mut registry = WeslModuleRegistry::new();
    register_etalon_stdlib(&mut registry)?;
    register_wavefront_restir(&mut registry)?;
    registry.link(WESL_SOTA_WAVEFRONT_RESTIR_MODULE, flags)
}

/// Verifies that all four Rust POD mirrors (`WavefrontCameraUniforms`, `WavefrontRayState`,
/// `RestirReservoir`, `SpectralPathThroughput`) match the linked WGSL layouts computed by Prism.
#[cfg(feature = "prism-validate")]
pub fn verify_wavefront_restir_wgsl_layouts(
) -> Result<Vec<VerifiedStructLayout>, LayoutMismatchError> {
    let linked = link_wavefront_restir(&BTreeMap::new())
        .map_err(|err| LayoutMismatchError::WgslParse(err.to_string()))?;
    let wgsl = &linked.wgsl;

    let mut verified = Vec::with_capacity(4);
    verified.push(verify_wgsl_struct_layout(
        wgsl,
        "WavefrontCameraUniforms",
        size_of::<WavefrontCameraUniforms>(),
        align_of::<WavefrontCameraUniforms>(),
        &[
            (
                "cam_origin_fov",
                offset_of!(WavefrontCameraUniforms, cam_origin_fov),
            ),
            (
                "cam_forward_aspect",
                offset_of!(WavefrontCameraUniforms, cam_forward_aspect),
            ),
            (
                "cam_right_time",
                offset_of!(WavefrontCameraUniforms, cam_right_time),
            ),
            (
                "cam_up_exposure",
                offset_of!(WavefrontCameraUniforms, cam_up_exposure),
            ),
            (
                "viewport_frame",
                offset_of!(WavefrontCameraUniforms, viewport_frame),
            ),
            (
                "env_sun_clamp",
                offset_of!(WavefrontCameraUniforms, env_sun_clamp),
            ),
        ],
    )?);

    verified.push(verify_wgsl_struct_layout(
        wgsl,
        "WavefrontRayState",
        size_of::<WavefrontRayState>(),
        align_of::<WavefrontRayState>(),
        &[
            ("origin_tmin", offset_of!(WavefrontRayState, origin_tmin)),
            ("dir_tmax", offset_of!(WavefrontRayState, dir_tmax)),
            (
                "hero_lambda_nm",
                offset_of!(WavefrontRayState, hero_lambda_nm),
            ),
            (
                "pixel_bounce_flags",
                offset_of!(WavefrontRayState, pixel_bounce_flags),
            ),
        ],
    )?);

    verified.push(verify_wgsl_struct_layout(
        wgsl,
        "RestirReservoir",
        size_of::<RestirReservoir>(),
        align_of::<RestirReservoir>(),
        &[
            (
                "sample_pos_jacobian",
                offset_of!(RestirReservoir, sample_pos_jacobian),
            ),
            (
                "sample_radiance_lum",
                offset_of!(RestirReservoir, sample_radiance_lum),
            ),
            (
                "w_sum_weight_m",
                offset_of!(RestirReservoir, w_sum_weight_m),
            ),
            (
                "normal_meta_u32",
                offset_of!(RestirReservoir, normal_meta_u32),
            ),
        ],
    )?);

    verified.push(verify_wgsl_struct_layout(
        wgsl,
        "SpectralPathThroughput",
        size_of::<SpectralPathThroughput>(),
        align_of::<SpectralPathThroughput>(),
        &[
            (
                "beta_throughput4",
                offset_of!(SpectralPathThroughput, beta_throughput4),
            ),
            (
                "accum_radiance4",
                offset_of!(SpectralPathThroughput, accum_radiance4),
            ),
            (
                "stokes_quv_dop",
                offset_of!(SpectralPathThroughput, stokes_quv_dop),
            ),
            (
                "pdf_mis_wavelength_meta",
                offset_of!(SpectralPathThroughput, pdf_mis_wavelength_meta),
            ),
        ],
    )?);

    Ok(verified)
}

/// Links and specializes `etalon::sota::wavefront_restir` for a concrete [`AnvilPipelineOverrides`] target.
#[cfg(feature = "prism-validate")]
pub fn specialize_wavefront_restir_for_anvil(
    overrides: &AnvilPipelineOverrides,
    flags: &BTreeMap<String, bool>,
) -> Result<SpecializedAnvilOutputs, WeslError> {
    let linked = link_wavefront_restir(flags)?;
    specialize_wesl_for_anvil(&linked.wgsl, overrides)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wavefront_restir_pod_sizes_aligns_and_bytemuck_roundtrips() {
        assert_eq!(core::mem::size_of::<WavefrontCameraUniforms>(), 96);
        assert_eq!(core::mem::align_of::<WavefrontCameraUniforms>(), 16);
        assert_eq!(core::mem::size_of::<WavefrontRayState>(), 64);
        assert_eq!(core::mem::align_of::<WavefrontRayState>(), 16);
        assert_eq!(core::mem::size_of::<RestirReservoir>(), 64);
        assert_eq!(core::mem::align_of::<RestirReservoir>(), 16);
        assert_eq!(core::mem::size_of::<SpectralPathThroughput>(), 64);
        assert_eq!(core::mem::align_of::<SpectralPathThroughput>(), 16);

        let cam = WavefrontCameraUniforms::from_viewport(1920, 1080);
        let cam_bytes = bytemuck::bytes_of(&cam);
        assert_eq!(cam_bytes.len(), 96);
        assert_eq!(
            *bytemuck::from_bytes::<WavefrontCameraUniforms>(cam_bytes),
            cam
        );
        assert_eq!(cam.viewport_frame[0], 1920);
        assert_eq!(cam.viewport_frame[1], 1080);

        let ray = WavefrontRayState {
            origin_tmin: [0.0, 1.35, 5.2, 1.0e-4],
            dir_tmax: [0.0, 0.0, -1.0, 1.0e4],
            hero_lambda_nm: [430.0, 530.0, 630.0, 730.0],
            pixel_bounce_flags: [42, 0, 0x1234_5678, 1],
        };
        let ray_bytes = ray.as_abi_bytes();
        assert_eq!(ray_bytes.len(), 64);
        assert_eq!(*bytemuck::from_bytes::<WavefrontRayState>(ray_bytes), ray);

        let res = RestirReservoir {
            sample_pos_jacobian: [0.2, 4.5, -0.3, 1.0],
            sample_radiance_lum: [1.2, 1.1, 0.9, 1.08],
            w_sum_weight_m: [5.76, 5.76, 1.0, 1.0],
            normal_meta_u32: [0x1111_2222, 0x3333_4444, 0x3C00_4000, 3],
        };
        let res_bytes = res.as_abi_bytes();
        assert_eq!(res_bytes.len(), 64);
        assert_eq!(*bytemuck::from_bytes::<RestirReservoir>(res_bytes), res);

        let tp = SpectralPathThroughput {
            beta_throughput4: [1.0; 4],
            accum_radiance4: [0.25, 0.30, 0.28, 0.19],
            stokes_quv_dop: [0.04, -0.02, 0.0, 0.18],
            pdf_mis_wavelength_meta: [1.0; 4],
        };
        let tp_bytes = tp.as_abi_bytes();
        assert_eq!(tp_bytes.len(), 64);
        assert_eq!(
            *bytemuck::from_bytes::<SpectralPathThroughput>(tp_bytes),
            tp
        );
    }

    #[cfg(feature = "prism-validate")]
    #[test]
    fn wavefront_restir_wgsl_struct_layouts_match_rust_pods() {
        let verified = verify_wavefront_restir_wgsl_layouts()
            .expect("wavefront_restir WGSL structs must match Rust POD layouts");
        assert_eq!(verified.len(), 4);

        assert_eq!(verified[0].struct_name, "WavefrontCameraUniforms");
        assert_eq!(verified[0].size, 96);
        assert_eq!(verified[0].align, 16);
        assert_eq!(
            verified[0]
                .fields
                .iter()
                .map(|f| f.offset)
                .collect::<Vec<_>>(),
            vec![0, 16, 32, 48, 64, 80]
        );

        assert_eq!(verified[1].struct_name, "WavefrontRayState");
        assert_eq!(verified[1].size, 64);
        assert_eq!(verified[1].align, 16);
        assert_eq!(
            verified[1]
                .fields
                .iter()
                .map(|f| f.offset)
                .collect::<Vec<_>>(),
            vec![0, 16, 32, 48]
        );

        assert_eq!(verified[2].struct_name, "RestirReservoir");
        assert_eq!(verified[2].size, 64);
        assert_eq!(verified[2].align, 16);
        assert_eq!(
            verified[2]
                .fields
                .iter()
                .map(|f| f.offset)
                .collect::<Vec<_>>(),
            vec![0, 16, 32, 48]
        );

        assert_eq!(verified[3].struct_name, "SpectralPathThroughput");
        assert_eq!(verified[3].size, 64);
        assert_eq!(verified[3].align, 16);
        assert_eq!(
            verified[3]
                .fields
                .iter()
                .map(|f| f.offset)
                .collect::<Vec<_>>(),
            vec![0, 16, 32, 48]
        );
    }

    #[cfg(feature = "prism-validate")]
    #[test]
    fn wavefront_restir_specializes_across_h0_h2_h3_h5_profiles() {
        use anvil_gpu::{AnvilHwProfile, AssuranceClass, ColabWorkerProfile, EmfSinkOverride};

        let flags = BTreeMap::new();
        let h0 = AnvilPipelineOverrides::for_mobile_webgl2_h0(
            false,
            EmfSinkOverride::Sink0TristimulusDisplayHdr,
        );
        let h2 = AnvilPipelineOverrides::from_pci(
            0x8086,
            0xA788,
            AssuranceClass::A2Schema134Biophysical,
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
        assert_eq!(h2.anvil_hw_profile, AnvilHwProfile::H2DesktopIgpu);
        assert_eq!(h3.anvil_hw_profile, AnvilHwProfile::H3DesktopDgpu);
        assert_eq!(h5.anvil_hw_profile, AnvilHwProfile::H5ExhibitionCinema);

        let out_h0 =
            specialize_wavefront_restir_for_anvil(&h0, &flags).expect("H0 wavefront specialize");
        let out_h2 =
            specialize_wavefront_restir_for_anvil(&h2, &flags).expect("H2 wavefront specialize");
        let out_h3 =
            specialize_wavefront_restir_for_anvil(&h3, &flags).expect("H3 wavefront specialize");
        let out_h5 =
            specialize_wavefront_restir_for_anvil(&h5, &flags).expect("H5 wavefront specialize");

        let expected_entries = vec![
            "cs_wavefront_raygen",
            "cs_wavefront_restir_resample",
            "cs_wavefront_spectral_shade_stokes",
        ];
        let all = [&out_h0, &out_h2, &out_h3, &out_h5];
        for out in all {
            assert_eq!(out.spirv_words.first().copied(), Some(0x0723_0203));
            assert_eq!(out.entry_points, expected_entries);
            assert!(out.glsl_es300_sources.is_empty());
            assert!(out
                .applied_override_keys
                .contains(&"ANVIL_HW_PROFILE".to_string()));
        }

        for i in 0..all.len() {
            for j in (i + 1)..all.len() {
                assert_ne!(
                    all[i].spirv_words, all[j].spirv_words,
                    "profiles {:?} and {:?} must produce distinct SPIR-V binaries",
                    all[i].hw_profile, all[j].hw_profile
                );
                assert_ne!(
                    all[i].specialized_digest, all[j].specialized_digest,
                    "profiles {:?} and {:?} must produce distinct BLAKE3 digests",
                    all[i].hw_profile, all[j].hw_profile
                );
            }
        }

        let out_h5_repeat =
            specialize_wavefront_restir_for_anvil(&h5, &flags).expect("H5 repeat specialize");
        assert_eq!(out_h5, out_h5_repeat);
    }
}
