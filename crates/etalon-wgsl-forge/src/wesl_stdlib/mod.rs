pub mod abi_compat;
pub mod anvil_bridge;
pub mod emf_sinks;
pub mod host_types;
pub mod showcase;

use std::collections::BTreeMap;

use crate::wesl_linker::{LinkedWeslShader, WeslError, WeslModuleRegistry, WeslPackage};

pub const WESL_OVERRIDES_MODULE: &str = "etalon::anvil::overrides";
pub const WESL_CONTAINERS_MODULE: &str = "etalon::std::containers";
pub const WESL_MATH_MODULE: &str = "etalon::std::math";
pub const WESL_NOISE_MODULE: &str = "etalon::std::noise";
pub const WESL_COLOR_MODULE: &str = "etalon::std::color";
pub const WESL_EMF_CORE_MODULE: &str = "etalon::std::emf_core";
pub const WESL_EMF_OPTICS_MODULE: &str = "etalon::std::emf_optics";
pub const WESL_EMF_SHIFTS_MODULE: &str = "etalon::std::emf_shifts";
pub const WESL_EMF_OBSERVER_MODULE: &str = "etalon::std::emf_observer";
pub const WESL_EMF_MODULE: &str = "etalon::std::emf";
pub const WESL_PBR_MODULE: &str = "etalon::std::pbr";
pub const WESL_SDF_AA_MODULE: &str = "etalon::std::sdf_aa";
pub const WESL_WEBGL2_ATLAS_MODULE: &str = "etalon::out::webgl2_single_tu_compat_atlas";
pub const WESL_ARTISTIC_DEBUG_MODULE: &str = "etalon::std::artistic_debug";
pub const WESL_HOLOGRAPHIC_MODULE: &str = "etalon::std::holographic";
pub const WESL_GLASS_BLUR_SEPARABLE_MODULE: &str = "etalon::std::glass_blur_separable";
pub const WESL_DDGI_BLEND_MODULE: &str = "etalon::std::ddgi_blend";
pub const WESL_QMSH_V2_UNPACK_MODULE: &str = "etalon::std::qmsh_v2_unpack";

pub const WESL_OVERRIDES_SRC: &str = include_str!("overrides.wesl");
pub const WESL_CONTAINERS_SRC: &str = include_str!("containers.wesl");
pub const WESL_MATH_SRC: &str = include_str!("math.wesl");
pub const WESL_NOISE_SRC: &str = include_str!("noise.wesl");
pub const WESL_COLOR_SRC: &str = include_str!("color.wesl");
pub const WESL_EMF_CORE_SRC: &str = include_str!("emf_core.wesl");
pub const WESL_EMF_OPTICS_SRC: &str = include_str!("emf_optics.wesl");
pub const WESL_EMF_SHIFTS_SRC: &str = include_str!("emf_shifts.wesl");
pub const WESL_EMF_OBSERVER_SRC: &str = include_str!("emf_observer.wesl");
pub const WESL_EMF_SRC: &str = include_str!("emf.wesl");
pub const WESL_PBR_SRC: &str = include_str!("pbr.wesl");
pub const WESL_SDF_AA_SRC: &str = include_str!("sdf_aa.wesl");
pub const WESL_WEBGL2_ATLAS_SRC: &str = include_str!("webgl2_atlas.wesl");
pub const WESL_ARTISTIC_DEBUG_SRC: &str = include_str!("artistic_debug.wesl");
pub const WESL_HOLOGRAPHIC_SRC: &str = include_str!("holographic.wesl");
pub const WESL_GLASS_BLUR_SEPARABLE_SRC: &str = include_str!("glass_blur_separable.wesl");
pub const WESL_DDGI_BLEND_SRC: &str = include_str!("ddgi_blend.wesl");
pub const WESL_QMSH_V2_UNPACK_SRC: &str = include_str!("qmsh_v2_unpack.wesl");

pub fn register_etalon_stdlib(registry: &mut WeslModuleRegistry) -> Result<(), WeslError> {
    registry.register_or_replace(WESL_OVERRIDES_MODULE, WESL_OVERRIDES_SRC)?;
    registry.register_or_replace(WESL_CONTAINERS_MODULE, WESL_CONTAINERS_SRC)?;
    registry.register_or_replace(WESL_MATH_MODULE, WESL_MATH_SRC)?;
    registry.register_or_replace(WESL_NOISE_MODULE, WESL_NOISE_SRC)?;
    registry.register_or_replace(WESL_COLOR_MODULE, WESL_COLOR_SRC)?;
    registry.register_or_replace(WESL_EMF_CORE_MODULE, WESL_EMF_CORE_SRC)?;
    registry.register_or_replace(WESL_EMF_OPTICS_MODULE, WESL_EMF_OPTICS_SRC)?;
    registry.register_or_replace(WESL_EMF_SHIFTS_MODULE, WESL_EMF_SHIFTS_SRC)?;
    registry.register_or_replace(WESL_EMF_OBSERVER_MODULE, WESL_EMF_OBSERVER_SRC)?;
    registry.register_or_replace(WESL_EMF_MODULE, WESL_EMF_SRC)?;
    registry.register_or_replace(WESL_PBR_MODULE, WESL_PBR_SRC)?;
    registry.register_or_replace(WESL_SDF_AA_MODULE, WESL_SDF_AA_SRC)?;
    registry.register_or_replace(WESL_WEBGL2_ATLAS_MODULE, WESL_WEBGL2_ATLAS_SRC)?;
    registry.register_or_replace(WESL_ARTISTIC_DEBUG_MODULE, WESL_ARTISTIC_DEBUG_SRC)?;
    registry.register_or_replace(WESL_HOLOGRAPHIC_MODULE, WESL_HOLOGRAPHIC_SRC)?;
    registry.register_or_replace(
        WESL_GLASS_BLUR_SEPARABLE_MODULE,
        WESL_GLASS_BLUR_SEPARABLE_SRC,
    )?;
    registry.register_or_replace(WESL_DDGI_BLEND_MODULE, WESL_DDGI_BLEND_SRC)?;
    registry.register_or_replace(WESL_QMSH_V2_UNPACK_MODULE, WESL_QMSH_V2_UNPACK_SRC)?;
    Ok(())
}

pub fn etalon_stdlib_package() -> Result<WeslPackage, WeslError> {
    let mut pkg = WeslPackage::new("etalon");
    pkg.register(WESL_OVERRIDES_MODULE, WESL_OVERRIDES_SRC)?;
    pkg.register(WESL_CONTAINERS_MODULE, WESL_CONTAINERS_SRC)?;
    pkg.register(WESL_MATH_MODULE, WESL_MATH_SRC)?;
    pkg.register(WESL_NOISE_MODULE, WESL_NOISE_SRC)?;
    pkg.register(WESL_COLOR_MODULE, WESL_COLOR_SRC)?;
    pkg.register(WESL_ARTISTIC_DEBUG_MODULE, WESL_ARTISTIC_DEBUG_SRC)?;
    pkg.register(WESL_EMF_CORE_MODULE, WESL_EMF_CORE_SRC)?;
    pkg.register(WESL_EMF_OPTICS_MODULE, WESL_EMF_OPTICS_SRC)?;
    pkg.register(WESL_EMF_SHIFTS_MODULE, WESL_EMF_SHIFTS_SRC)?;
    pkg.register(WESL_EMF_OBSERVER_MODULE, WESL_EMF_OBSERVER_SRC)?;
    pkg.register(WESL_EMF_MODULE, WESL_EMF_SRC)?;
    pkg.register(WESL_PBR_MODULE, WESL_PBR_SRC)?;
    pkg.register(WESL_SDF_AA_MODULE, WESL_SDF_AA_SRC)?;
    pkg.register(WESL_WEBGL2_ATLAS_MODULE, WESL_WEBGL2_ATLAS_SRC)?;
    pkg.register(WESL_HOLOGRAPHIC_MODULE, WESL_HOLOGRAPHIC_SRC)?;
    pkg.register(
        WESL_GLASS_BLUR_SEPARABLE_MODULE,
        WESL_GLASS_BLUR_SEPARABLE_SRC,
    )?;
    pkg.register(WESL_DDGI_BLEND_MODULE, WESL_DDGI_BLEND_SRC)?;
    pkg.register(WESL_QMSH_V2_UNPACK_MODULE, WESL_QMSH_V2_UNPACK_SRC)?;
    Ok(pkg)
}

pub fn link_with_etalon_stdlib(
    entry_name: &str,
    entry_source: &str,
    flags: &BTreeMap<String, bool>,
) -> Result<LinkedWeslShader, WeslError> {
    let mut registry = WeslModuleRegistry::new();
    register_etalon_stdlib(&mut registry)?;
    registry.link_source(entry_name, entry_source, flags)
}

#[cfg(all(test, feature = "prism-validate"))]
mod tests {
    use super::emf_sinks::*;
    use super::host_types::*;
    use super::*;
    use crate::wesl_linker::{validate_linked_multi_backend, MultiBackendValidationConfig};

    #[test]
    fn all_sixteen_stdlib_structs_and_emf_prefitters_match_prism_layouter() {
        let verified = verify_all_wesl_stdlib_layouts()
            .expect("all 15 base WESL structs must match Rust POD layouts");
        assert_eq!(verified.len(), 15);
        let flux_layout = verify_emf_ecological_flux_layout()
            .expect("16th struct EmfEcologicalFlux16 must match Rust POD layout");
        assert_eq!(flux_layout.size, 16);
        assert_eq!(core::mem::size_of::<EmfEcologicalFlux16>(), 16);
        assert_eq!(core::mem::size_of::<ArtisticDebugUniforms>(), 96);
        assert_eq!(core::mem::size_of::<M64ConstitutiveAtom>(), 64);
        assert_eq!(core::mem::size_of::<Emf64WaveAtom>(), 64);
        assert_eq!(core::mem::size_of::<EmfCellRecord64>(), 64);
        assert_eq!(core::mem::size_of::<EmfSurfaceSpectrum64>(), 64);
        assert_eq!(core::mem::size_of::<SpectralPacket>(), 64);
        assert_eq!(core::mem::size_of::<EmfMediumProfile>(), 48);
        assert_eq!(core::mem::size_of::<Qac64AcousticAtom>(), 64);
        assert_eq!(core::mem::size_of::<PgaMotor3D>(), 32);
        assert_eq!(core::mem::size_of::<BifurcationContext16>(), 16);
        assert_eq!(core::mem::size_of::<GaussianSurfel10D>(), 48);
        assert_eq!(core::mem::size_of::<ImpostorRecord64>(), 64);
        assert_eq!(core::mem::size_of::<InstanceOverride8>(), 8);
        assert_eq!(core::mem::size_of::<PrevisGuidePacket64>(), 64);
        assert_eq!(core::mem::size_of::<QuantumOrbitalShell64>(), 64);

        let quartz = EmfMediumProfile::fit_cauchy_from_ior_samples(
            &[(400.0, 1.4701), (550.0, 1.4599), (700.0, 1.4553)],
            0.02,
            293.15,
        );
        let n_400 = quartz.cauchy_sellmeier[0]
            + quartz.cauchy_sellmeier[1] / (400.0 * 400.0)
            + quartz.cauchy_sellmeier[2] / (400.0f32.powi(4));
        let n_700 = quartz.cauchy_sellmeier[0]
            + quartz.cauchy_sellmeier[1] / (700.0 * 700.0)
            + quartz.cauchy_sellmeier[2] / (700.0f32.powi(4));
        assert!(n_400 > n_700 && (n_400 - 1.4701).abs() < 1.0e-3);

        let leaf_emf = EmfSurfaceSpectrum64::fit_from_emf_spd(
            &[(440.0, 0.06), (550.0, 0.16), (670.0, 0.05)],
            0.12,
            0.04,
            0.48,
            0.22,
            0.96,
            2.5,
            EMF_BAND_ALL_BIOPHYSICAL,
            1,
        );
        assert_eq!(leaf_emf.schema134_provenance[0], EMF_BAND_ALL_BIOPHYSICAL);
        assert!(leaf_emf.e1_bio_optical[3] >= (1u32 << 23) as f32);
    }

    #[test]
    fn three_tier_emf_boundary_collapse_sinks_and_metamerism_oracle_pass() {
        // 1. Verify 75-90% VRAM savings via 3-tier EmfConsumerSinkMode routing
        let disp_route = EmfConsumerSinkMode::TristimulusDisplayHdr.route(0);
        let agent_route = EmfConsumerSinkMode::EcologicalBandIntegrals.route(0);
        let sci_route = EmfConsumerSinkMode::OfflineScientificHyperspectralExport.route(64);
        assert_eq!(disp_route.bytes_per_element, 8); // Rgba16Float = 8B vs 64-band f32 = 256B (96.8% VRAM savings!)
        assert_eq!(agent_route.bytes_per_element, 16); // [UV, PAR, NIR, LWIR] W/m^2 per entity probe
        assert_eq!(sci_route.bytes_per_element, 256);

        // 2. Verify Sink 1 @compute Biosphere/Physics agent shader links & validates cleanly across WGSL + SPIR-V
        let compute_agent_src = r#"
import etalon::anvil::overrides;
import etalon::std::containers::{EmfSurfaceSpectrum64, EmfEcologicalFlux16};
import etalon::std::emf_core::{emf_stratified_hero_wavelengths4, emf_eval_multiband_reflectance4};
import etalon::std::emf_shifts::{emf_planck_spectral_radiance4};
import etalon::std::emf_observer::{emf_collapse_ecological_band_flux16};

@group(0) @binding(0) var<storage, read> surfaces: array<EmfSurfaceSpectrum64>;
@group(0) @binding(1) var<storage, read_write> out_flux: array<EmfEcologicalFlux16>;

@compute @workgroup_size(64, 1, 1)
fn cs_agent_flux(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let surf = surfaces[idx];
    let wl = emf_stratified_hero_wavelengths4(0u, vec2<f32>(f32(idx), 0.0), 0.0, 0.0);
    let refl4 = emf_eval_multiband_reflectance4(surf.e0_visible_basis, surf.e1_bio_optical, wl);
    let solar_lwir4 = emf_planck_spectral_radiance4(wl, 5778.0, 5778.0) * 0.42;
    out_flux[idx] = emf_collapse_ecological_band_flux16(refl4 * solar_lwir4, wl, 3.14159265);
}
"#;
        let mut agent_flags = BTreeMap::new();
        EmfConsumerSinkMode::EcologicalBandIntegrals.populate_wesl_flags(&mut agent_flags, false);
        let linked_cs = link_with_etalon_stdlib(
            "etalon::test::emf_agent_sink1",
            compute_agent_src,
            &agent_flags,
        )
        .expect("Sink 1 @compute ecological band-integral WESL must link");
        let cs_cfg = MultiBackendValidationConfig {
            validate_glsl_es300: false,
            ..Default::default()
        };
        let cs_rep = validate_linked_multi_backend(&linked_cs.wgsl, &cs_cfg)
            .expect("Sink 1 @compute ecological band-integral WESL must pass WGSL + SPIR-V");
        assert_eq!(cs_rep.entry_points, vec!["cs_agent_flux"]);

        // 2b. Mobile WebGL2 Sink 1 Fragment-FBO Pass (no @compute, var<storage, read> -> RGBA32UI usampler2D -> Log2-RGBA8 FBO)
        let mobile_fbo_agent_src = r#"
import etalon::anvil::overrides;
import etalon::std::containers::{EmfSurfaceSpectrum64};
import etalon::std::math::{fullscreen_triangle_ndc};
import etalon::std::emf_core::{emf_stratified_hero_wavelengths4, emf_eval_multiband_reflectance4};
import etalon::std::emf_shifts::{emf_planck_spectral_radiance4};
import etalon::std::emf_observer::{
    emf_collapse_ecological_band_flux16,
    emf_pack_ecological_flux_rgba8
};

@group(0) @binding(0) var<storage, read> surfaces: array<EmfSurfaceSpectrum64>;

@vertex
fn vs_agent_fbo(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
    return vec4<f32>(fullscreen_triangle_ndc(vid), 0.0, 1.0);
}

@fragment
fn fs_agent_fbo(@builtin(position) frag_pos: vec4<f32>) -> @location(0) vec4<f32> {
    let idx = u32(max(frag_pos.x, 0.0));
    let surf = surfaces[idx];
    let wl = emf_stratified_hero_wavelengths4(0u, frag_pos.xy, 0.0, 0.0);
    let refl4 = emf_eval_multiband_reflectance4(surf.e0_visible_basis, surf.e1_bio_optical, wl);
    let solar_lwir4 = emf_planck_spectral_radiance4(wl, 5778.0, 5778.0) * 0.42;
    let flux16 = emf_collapse_ecological_band_flux16(refl4 * solar_lwir4, wl, 3.14159265);
    return emf_pack_ecological_flux_rgba8(flux16);
}
"#;
        let mut mobile_agent_flags = BTreeMap::new();
        EmfConsumerSinkMode::EcologicalBandIntegrals
            .populate_wesl_flags(&mut mobile_agent_flags, true);
        let linked_mobile_fbo = link_with_etalon_stdlib(
            "etalon::test::emf_agent_sink1_webgl2_fbo",
            mobile_fbo_agent_src,
            &mobile_agent_flags,
        )
        .expect("Mobile WebGL2 Sink 1 Fragment-FBO WESL must link");
        let mobile_fbo_rep = validate_linked_multi_backend(
            &linked_mobile_fbo.wgsl,
            &MultiBackendValidationConfig::default(),
        )
        .expect("Mobile WebGL2 Sink 1 Fragment-FBO WESL must compile to GLSL ES 3.00 with RGBA32UI usampler2D");
        assert_eq!(mobile_fbo_rep.glsl_es300_sources.len(), 2);
        assert!(
            mobile_fbo_rep
                .glsl_es300_sources
                .iter()
                .any(|s| s.source.contains("usampler2D")),
            "var<storage, read> must lower to RGBA32UI usampler2D for mobile WebGL2"
        );

        let mobile_caps_no_float = EmfMobileWebGl2Capabilities::default();
        assert_eq!(
            EmfConsumerSinkMode::TristimulusDisplayHdr
                .route_for_webgl2_mobile(mobile_caps_no_float, 0)
                .vram_contract,
            EmfVramContract::WebGl2SwapchainRgba8Dithered
        );
        assert_eq!(
            EmfConsumerSinkMode::EcologicalBandIntegrals
                .route_for_webgl2_mobile(mobile_caps_no_float, 0)
                .vram_contract,
            EmfVramContract::WebGl2FboEcologicalFluxLogRgba8 {
                storage_usampler2d_units: 1
            }
        );

        // 3. Metameric Pair Oracle: Dry Eucalyptus leaf litter vs weathered iron-oxide soil
        let (eucalyptus, iron_soil) = build_metameric_eucalyptus_and_iron_soil_pair();
        let noon = |wl: f32| -> f32 {
            let x: f32 = 1.438777e7 / (wl * 5778.0);
            let xref: f32 = 1.438777e7 / (555.0 * 5778.0);
            ((555.0 / wl).powi(5)) * ((xref.exp() - 1.0) / (x.exp() - 1.0))
        };
        // Bushfire smoke + low-angle twilight Rayleigh/Mie attenuation strips short blue/green wavelengths
        let bushfire_smoke = |wl: f32| -> f32 {
            let scatter_tau = 3.8 * (550.0 / wl).powf(2.4);
            noon(wl) * (-scatter_tau).exp()
        };

        let euc_noon = integrate_surface_xyz_under_spd(&eucalyptus, noon);
        let soil_noon = integrate_surface_xyz_under_spd(&iron_soil, noon);
        let noon_dist = ((euc_noon[0] - soil_noon[0]).powi(2)
            + (euc_noon[1] - soil_noon[1]).powi(2)
            + (euc_noon[2] - soil_noon[2]).powi(2))
        .sqrt();

        let euc_smoke = integrate_surface_xyz_under_spd(&eucalyptus, bushfire_smoke);
        let soil_smoke = integrate_surface_xyz_under_spd(&iron_soil, bushfire_smoke);
        let smoke_x_ratio_shift = (soil_smoke[0] / euc_smoke[0].max(1.0e-5) - 1.0).abs();

        let euc_nir = eval_emf_surface_reflectance(&eucalyptus, 850.0);
        let soil_nir = eval_emf_surface_reflectance(&iron_soil, 850.0);

        assert!(
            noon_dist < 0.015,
            "Metameric pair must match closely under noon sunlight (dist={noon_dist})"
        );
        assert!(
            smoke_x_ratio_shift > 0.06,
            "Metameric pair must diverge in red tristimulus response under bushfire smoke (ratio_shift={smoke_x_ratio_shift})"
        );
        assert!(
            euc_nir > soil_nir * 2.4,
            "Eucalyptus NIR red-edge plateau ({euc_nir}) must exceed iron-oxide soil ({soil_nir}) by >2.4x"
        );
    }

    #[test]
    fn full_wesl_emf_four_layer_pipeline_links_and_validates_multi_backend() {
        let entry = r#"
import etalon::anvil::overrides;
import etalon::std::containers::{ArtisticDebugUniforms};
import etalon::std::math::{fullscreen_triangle_ndc, fullscreen_triangle_uv, safe_normalize3};
import etalon::std::emf_core::{
    EMF_BAND_ALL_BIOPHYSICAL, EMF_SRC_CONSTITUTIVE_BIOPHYSICAL,
    emf_stratified_hero_wavelengths4, emf_make_dielectric_medium, emf_eval_multiband_reflectance4,
    emf_pack_lwir_emissivity_dt
};
import etalon::std::emf_optics::{emf_medium_ior4, emf_refract_dispersive4, emf_fresnel_dielectric_stokes4};
import etalon::std::emf_shifts::{emf_beer_lambert_transmittance4, emf_airy_thin_film4, emf_planck_spectral_radiance4};
import etalon::std::emf_observer::{
    EmfWaveSample, emf_project_standpoint_linear_srgb,
    emf_collapse_tristimulus_rgba16f, emf_pack_hdr_rgbm8, emf_unpack_hdr_rgbm8
};
import etalon::std::pbr::{evaluate_emf_cook_torrance4, evaluate_emf_sss4};
import etalon::std::color::{grade_oklab_perceptual, master_display_output};

@group(0) @binding(0) var<uniform> dbg: ArtisticDebugUniforms;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    var out: VsOut;
    out.pos = vec4<f32>(fullscreen_triangle_ndc(vid), 0.0, 1.0);
    out.uv = fullscreen_triangle_uv(vid);
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let standpoint = dbg.tonemap_epistemic_flags.y;
    let wl = emf_stratified_hero_wavelengths4(standpoint, in.pos.xy, dbg.resolution_time.z, 0.0);
    let med = emf_make_dielectric_medium(1.452, 4200.0, 0.0, vec3<f32>(-2.0, 1.5, -0.5), 0.25, 298.0);
    let ior4 = emf_medium_ior4(med, wl);
    let n = safe_normalize3(vec3<f32>(in.uv.x - 0.5, 0.8, in.uv.y - 0.5), vec3<f32>(0.0, 1.0, 0.0));
    let v = vec3<f32>(0.0, 0.0, 1.0);
    let l = safe_normalize3(vec3<f32>(0.4, 0.8, 0.5), vec3<f32>(0.0, 1.0, 0.0));
    let disp = emf_refract_dispersive4(-v, n, vec4<f32>(1.0) / ior4);
    let fres = emf_fresnel_dielectric_stokes4(max(dot(n, v), 0.0), ior4, 0.35);
    let e0 = vec4<f32>(-6.2, 4.8, -1.4, 0.18);
    let e1 = vec4<f32>(0.05, 0.52, 0.24, emf_pack_lwir_emissivity_dt(0.96, 4.0));
    let refl4 = emf_eval_multiband_reflectance4(e0, e1, wl);
    let sun4 = emf_planck_spectral_radiance4(wl, 5778.0, 5778.0) * 2.2;
    let brdf = evaluate_emf_cook_torrance4(n, v, l, refl4, fres, sun4, 0.22, 0.0, 1.0);
    let beer = emf_beer_lambert_transmittance4(vec4<f32>(0.45, 0.12, 0.04, 0.08), 1.4) * disp.mis_weights4 * 0.25;
    let film = emf_airy_thin_film4(max(dot(n, v), 0.0), 380.0, ior4, wl);
    let sss4 = evaluate_emf_sss4(n, v, l, refl4, sun4, 0.35, 0.65);

    var sample: EmfWaveSample;
    sample.radiance4 = brdf.radiance4 + beer * 0.2 + film * 0.15 + sss4;
    sample.stokes_quv = vec3<f32>(brdf.stokes_qu, 0.0);
    sample.kelvin_hint = 297.15;
    sample.band_mask = EMF_BAND_ALL_BIOPHYSICAL;
    sample.source_class = EMF_SRC_CONSTITUTIVE_BIOPHYSICAL;

    let tristim16 = emf_collapse_tristimulus_rgba16f(sample.radiance4, wl, vec4<f32>(1.0));
    let rgbm_rt = emf_unpack_hdr_rgbm8(emf_pack_hdr_rgbm8(tristim16.xyz));
    let lin_rgb = mix(emf_project_standpoint_linear_srgb(sample, wl, standpoint, 0.5), rgbm_rt, 0.05);
    let graded = grade_oklab_perceptual(lin_rgb, dbg.exposure_contrast_chroma_grain.x, dbg.exposure_contrast_chroma_grain.y, dbg.exposure_contrast_chroma_grain.z);
    let out_rgb = master_display_output(graded, dbg.tonemap_epistemic_flags.x, in.pos.xy, dbg.resolution_time.z * 60.0, dbg.exposure_contrast_chroma_grain.w, true);
    return vec4<f32>(out_rgb, 1.0);
}
"#;
        let mut flags = BTreeMap::new();
        flags.insert("OBSERVER_GAMUT_REC2020".to_string(), false);
        let linked = link_with_etalon_stdlib("etalon::test::emf_four_layer", entry, &flags)
            .expect("4-layer WESL EMF stdlib must link cleanly");
        let report =
            validate_linked_multi_backend(&linked.wgsl, &MultiBackendValidationConfig::default())
                .expect(
                "linked 4-layer WESL EMF stdlib must pass WGSL, SPIR-V, and WebGL2 GLSL ES 3.00",
            );
        assert_eq!(report.entry_points, vec!["fs_main", "vs_main"]);
        assert!(report.spirv_words.is_some());
        assert_eq!(report.glsl_es300_sources.len(), 2);

        flags.insert("OBSERVER_GAMUT_REC2020".to_string(), true);
        flags.insert("OBSERVER_FORCE_AVIAN_UV".to_string(), true);
        let linked_uv = link_with_etalon_stdlib("etalon::test::emf_avian_uv", entry, &flags)
            .expect("WESL @if observer specialization must link cleanly");
        validate_linked_multi_backend(&linked_uv.wgsl, &MultiBackendValidationConfig::default())
            .expect("specialized Avian UV + Rec.2020 WESL variant must validate");
    }

    #[test]
    fn all_six_flagship_showcase_shaders_validate_multi_backend() {
        let flags = BTreeMap::new();
        let bundle = showcase::build_validated_showcase_bundle(None, &flags).expect(
            "all 6 flagship WESL showcase shaders must pass WGSL, SPIR-V, and GLSL ES 3.00",
        );
        assert_eq!(bundle.len(), 6);
        let dump_dir =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/wesl_linked");
        let glsl_dir = dump_dir.join("webgl2_es300");
        std::fs::create_dir_all(&glsl_dir).unwrap();
        for entry in &bundle {
            let vs = entry
                .glsl_es300_vs
                .as_ref()
                .expect("missing GLSL ES 300 VS");
            let fs = entry
                .glsl_es300_fs
                .as_ref()
                .expect("missing GLSL ES 300 FS");
            let mobile_fs = entry
                .glsl_es300_mobile_fs
                .as_ref()
                .expect("missing mobile GLSL ES 300 FS");
            assert!(vs.starts_with("#version 300 es") && fs.starts_with("#version 300 es"));
            assert!(
                fs.contains("precision highp float;")
                    && mobile_fs.contains("precision highp float;")
            );
            std::fs::write(dump_dir.join(format!("{}.wgsl", entry.slug)), &entry.wgsl).unwrap();
            std::fs::write(glsl_dir.join(format!("{}.vert.es300.glsl", entry.slug)), vs).unwrap();
            std::fs::write(glsl_dir.join(format!("{}.frag.es300.glsl", entry.slug)), fs).unwrap();
            std::fs::write(
                glsl_dir.join(format!("{}.mobile.frag.es300.glsl", entry.slug)),
                mobile_fs,
            )
            .unwrap();
        }
    }

    #[test]
    fn ns_wp1_consolidated_wesl_leaves_link_and_validate_multi_backend() {
        let mut registry = WeslModuleRegistry::new();
        register_etalon_stdlib(&mut registry).expect("stdlib registration must succeed");

        assert!(WESL_HOLOGRAPHIC_SRC.contains("const HOLO_MAX_STEPS: u32 = 31u;"));
        assert!(WESL_HOLOGRAPHIC_SRC.contains("@interpolate(flat) prim_type: u32"));
        assert!(WESL_HOLOGRAPHIC_SRC.contains("@interpolate(flat) prim_radius: f32"));
        assert!(WESL_HOLOGRAPHIC_SRC.contains("if (cw > 0.001)"));
        assert!(!WESL_HOLOGRAPHIC_SRC.contains("pow(d, 2.0)"));

        for standalone in [false, true] {
            let mut flags = BTreeMap::new();
            flags.insert("HOLO_STANDALONE".to_string(), standalone);
            let linked = registry
                .link(WESL_HOLOGRAPHIC_MODULE, &flags)
                .expect("holographic.wesl must link");
            let report = validate_linked_multi_backend(
                &linked.wgsl,
                &MultiBackendValidationConfig::default(),
            )
            .expect("holographic.wesl must pass WGSL, SPIR-V, and GLSL ES 300");
            assert!(report.spirv_words.is_some());
            assert_eq!(report.glsl_es300_sources.len(), 2);
            assert!(report
                .glsl_es300_sources
                .iter()
                .all(|s| s.source.starts_with("#version 300 es")));
        }

        let empty = BTreeMap::new();
        let blur_linked = registry
            .link(WESL_GLASS_BLUR_SEPARABLE_MODULE, &empty)
            .expect("glass_blur_separable.wesl must link");
        let blur_rep =
            validate_linked_multi_backend(&blur_linked.wgsl, &MultiBackendValidationConfig::default())
                .expect("glass_blur_separable.wesl must validate across WGSL and SPIR-V");
        assert!(blur_rep.spirv_words.is_some());
        assert_eq!(
            blur_rep.entry_points,
            vec!["hud_glass_blur_horiz", "hud_glass_blur_vert"]
        );

        for skip_vis in [false, true] {
            let mut flags = BTreeMap::new();
            flags.insert("DDGI_SKIP_VISIBILITY".to_string(), skip_vis);
            let ddgi_linked = registry
                .link(WESL_DDGI_BLEND_MODULE, &flags)
                .expect("ddgi_blend.wesl must link");
            let ddgi_rep = validate_linked_multi_backend(
                &ddgi_linked.wgsl,
                &MultiBackendValidationConfig::default(),
            )
            .expect("ddgi_blend.wesl must validate across WGSL and SPIR-V");
            assert!(ddgi_rep.spirv_words.is_some());
            assert_eq!(
                ddgi_rep.entry_points.len(),
                if skip_vis { 1 } else { 2 }
            );
        }

        for lane32 in [false, true] {
            let mut flags = BTreeMap::new();
            flags.insert("QMSH_LANE_32".to_string(), lane32);
            let qmsh_linked = registry
                .link(WESL_QMSH_V2_UNPACK_MODULE, &flags)
                .expect("qmsh_v2_unpack.wesl must link");
            let expected_wg = if lane32 {
                "@workgroup_size(32, 1, 1)"
            } else {
                "@workgroup_size(64, 1, 1)"
            };
            assert!(qmsh_linked.wgsl.contains(expected_wg));
            let qmsh_rep = validate_linked_multi_backend(
                &qmsh_linked.wgsl,
                &MultiBackendValidationConfig::default(),
            )
            .expect("qmsh_v2_unpack.wesl must validate across WGSL and SPIR-V");
            assert!(qmsh_rep.spirv_words.is_some());
            assert_eq!(qmsh_rep.entry_points, vec!["cs_qmsh_v2_unpack"]);
        }
    }
}
