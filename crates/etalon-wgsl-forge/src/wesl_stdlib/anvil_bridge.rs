//! Anvil hardware-profile specialization bridge and 64-byte `ArtisticDisplayDebugUniforms` mirror.
//!
//! Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.
//!
//! Bridges `anvil_gpu::AnvilPipelineOverrides` into Prism pipeline constants (`BTreeMap<String, f64>`
//! / `prism::back::PipelineConstants`), runs `prism::back::pipeline_constants::process_overrides`
//! against linked WESL/WGSL shaders, emits specialized SPIR-V and (`H0WasmWebGl2`) WebGL2
//! GLSL ES 3.00 outputs, and seals a deterministic BLAKE3 digest per specialized target.

#[cfg(feature = "prism-validate")]
use core::mem::{align_of, offset_of, size_of};
use std::collections::BTreeMap;

use anvil_gpu::AnvilPipelineOverrides;
use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};

#[cfg(feature = "prism-validate")]
use crate::layout_verifier::{
    verify_wgsl_struct_layout, LayoutMismatchError, VerifiedStructLayout,
};
#[cfg(feature = "prism-validate")]
use crate::wesl_linker::{GlslEntryPointOutput, WeslError, WeslModuleRegistry};

/// Canonical WESL module path for [`WESL_ARTISTIC_DEBUG_SRC`].
pub const WESL_ARTISTIC_DEBUG_MODULE: &str = "etalon::std::artistic_debug";

/// Raw WESL source for `etalon::std::artistic_debug`.
pub const WESL_ARTISTIC_DEBUG_SRC: &str = include_str!("artistic_debug.wesl");

/// Exact ordered list of all 18 `etalon::anvil::overrides` pipeline constants.
pub const ANVIL_OVERRIDE_NAMES: [&str; 18] = [
    "ANVIL_HW_PROFILE",
    "FIDELITY_TIER",
    "ASSURANCE_CLASS",
    "WORKGROUP_SIZE",
    "WORKGROUP_SIZE_X",
    "WORKGROUP_SIZE_Y",
    "SIMD_WIDTH",
    "SIMD_SUBGROUP_WIDTH",
    "USE_DP4A",
    "USE_COOP_MATRIX",
    "USE_HW_RT",
    "ENABLE_SPECTRAL_STOKES_EMF",
    "ENABLE_KULISCH_DETERMINISM",
    "SANCTUARY_VIS_ONLY_GATE",
    "MAX_VOLUMETRIC_STEPS",
    "RENDER_LENS_MODE",
    "COLOR_OUTPUT_ENCODING",
    "EMF_OUTPUT_SINK_MODE",
];

/// 64-byte (`4 x vec4<f32>`) 16-byte-aligned Rust POD mirror of `etalon::std::artistic_debug::ArtisticDisplayDebugUniforms`.
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct ArtisticDisplayDebugUniforms {
    /// `[exposure_ev, tonemap_curve_id, oklab_contrast, oklab_chroma]`
    pub exposure_curve_contrast_chroma: [f32; 4],
    /// `[roughness_bias, sss_strength, sun_elevation_rad, fbm_warp_strength]`
    pub roughness_sss_sun_warp: [f32; 4],
    /// `[spring_damping, dither_gain, diagnostic_lens_mode, time_s]`
    pub spring_dither_lens_time: [f32; 4],
    /// `[viewport_width_px, viewport_height_px, inv_viewport_width_px, inv_viewport_height_px]`
    pub viewport_wh_inv_wh: [f32; 4],
}

const _: () = assert!(core::mem::size_of::<ArtisticDisplayDebugUniforms>() == 64);
const _: () = assert!(core::mem::align_of::<ArtisticDisplayDebugUniforms>() == 16);

impl Default for ArtisticDisplayDebugUniforms {
    fn default() -> Self {
        Self::from_viewport(1280.0, 720.0)
    }
}

impl ArtisticDisplayDebugUniforms {
    /// Construct uniforms for a viewport size in pixels with neutral SOTA defaults (AgX, Oklab 1.0/1.0).
    pub fn from_viewport(width_px: f32, height_px: f32) -> Self {
        let w = width_px.max(1.0);
        let h = height_px.max(1.0);
        Self {
            exposure_curve_contrast_chroma: [0.0, 0.0, 1.0, 1.0],
            roughness_sss_sun_warp: [0.0, 0.55, 0.42, 1.0],
            spring_dither_lens_time: [6.0, 0.85, 0.0, 0.0],
            viewport_wh_inv_wh: [w, h, 1.0 / w, 1.0 / h],
        }
    }

    /// Update viewport width/height and precomputed reciprocal dimensions.
    pub fn set_viewport(&mut self, width_px: f32, height_px: f32) {
        let w = width_px.max(1.0);
        let h = height_px.max(1.0);
        self.viewport_wh_inv_wh = [w, h, 1.0 / w, 1.0 / h];
    }

    pub const fn exposure(&self) -> f32 {
        self.exposure_curve_contrast_chroma[0]
    }

    pub fn tonemap_curve_id(&self) -> u32 {
        self.exposure_curve_contrast_chroma[1].max(0.0).round() as u32
    }

    pub const fn oklab_contrast(&self) -> f32 {
        self.exposure_curve_contrast_chroma[2]
    }

    pub const fn oklab_chroma(&self) -> f32 {
        self.exposure_curve_contrast_chroma[3]
    }

    pub const fn roughness_bias(&self) -> f32 {
        self.roughness_sss_sun_warp[0]
    }

    pub const fn sss_strength(&self) -> f32 {
        self.roughness_sss_sun_warp[1]
    }

    pub const fn sun_elevation_rad(&self) -> f32 {
        self.roughness_sss_sun_warp[2]
    }

    pub const fn fbm_warp_strength(&self) -> f32 {
        self.roughness_sss_sun_warp[3]
    }

    pub const fn spring_damping(&self) -> f32 {
        self.spring_dither_lens_time[0]
    }

    pub const fn dither_gain(&self) -> f32 {
        self.spring_dither_lens_time[1]
    }

    pub fn diagnostic_lens_mode(&self) -> u32 {
        self.spring_dither_lens_time[2].max(0.0).round() as u32
    }

    pub const fn time_s(&self) -> f32 {
        self.spring_dither_lens_time[3]
    }
}

/// Convert all 18 [`AnvilPipelineOverrides`] specialization parameters into a deterministic
/// `BTreeMap<String, f64>` keyed by `etalon::anvil::overrides` constant names.
pub fn anvil_overrides_to_pipeline_constants(
    overrides: &AnvilPipelineOverrides,
) -> BTreeMap<String, f64> {
    overrides
        .key_value_pairs()
        .into_iter()
        .map(|(name, value)| (name.to_string(), value))
        .collect()
}

/// Convert [`AnvilPipelineOverrides`] into `prism::back::PipelineConstants`.
#[cfg(feature = "prism-validate")]
pub fn anvil_overrides_to_prism_constants(
    overrides: &AnvilPipelineOverrides,
) -> prism::back::PipelineConstants {
    overrides
        .key_value_pairs()
        .into_iter()
        .map(|(name, value)| (name.to_string(), value))
        .collect()
}

/// Verify [`ArtisticDisplayDebugUniforms`] Rust POD size, alignment, and member offsets against
/// the linked WGSL layout of `etalon::std::artistic_debug::ArtisticDisplayDebugUniforms` via Prism.
#[cfg(feature = "prism-validate")]
pub fn verify_artistic_debug_uniforms_layout() -> Result<VerifiedStructLayout, LayoutMismatchError>
{
    let mut registry = WeslModuleRegistry::new();
    super::register_etalon_stdlib(&mut registry)
        .map_err(|err| LayoutMismatchError::WgslParse(err.to_string()))?;
    registry
        .register_or_replace(WESL_ARTISTIC_DEBUG_MODULE, WESL_ARTISTIC_DEBUG_SRC)
        .map_err(|err| LayoutMismatchError::WgslParse(err.to_string()))?;
    let linked = registry
        .link(WESL_ARTISTIC_DEBUG_MODULE, &BTreeMap::new())
        .map_err(|err| LayoutMismatchError::WgslParse(err.to_string()))?;

    verify_wgsl_struct_layout(
        &linked.wgsl,
        "ArtisticDisplayDebugUniforms",
        size_of::<ArtisticDisplayDebugUniforms>(),
        align_of::<ArtisticDisplayDebugUniforms>(),
        &[
            (
                "exposure_curve_contrast_chroma",
                offset_of!(ArtisticDisplayDebugUniforms, exposure_curve_contrast_chroma),
            ),
            (
                "roughness_sss_sun_warp",
                offset_of!(ArtisticDisplayDebugUniforms, roughness_sss_sun_warp),
            ),
            (
                "spring_dither_lens_time",
                offset_of!(ArtisticDisplayDebugUniforms, spring_dither_lens_time),
            ),
            (
                "viewport_wh_inv_wh",
                offset_of!(ArtisticDisplayDebugUniforms, viewport_wh_inv_wh),
            ),
        ],
    )
}

/// Hardware-specialized shader outputs produced by [`specialize_wesl_for_anvil`].
#[cfg(feature = "prism-validate")]
#[derive(Debug, Clone, PartialEq)]
pub struct SpecializedAnvilOutputs {
    pub hw_profile: anvil_gpu::AnvilHwProfile,
    pub fidelity_tier: anvil_gpu::FidelityTier,
    pub assurance_class: anvil_gpu::AssuranceClass,
    pub source_hash: String,
    pub specialized_digest: String,
    pub entry_points: Vec<String>,
    pub pipeline_constants: BTreeMap<String, f64>,
    pub applied_override_keys: Vec<String>,
    pub spirv_words: Vec<u32>,
    pub glsl_es300_sources: Vec<GlslEntryPointOutput>,
}

/// Parse linked WGSL via Prism, validate IR, inject live [`AnvilPipelineOverrides`] via
/// `prism::back::pipeline_constants::process_overrides`, emit specialized SPIR-V and
/// (for [`anvil_gpu::AnvilHwProfile::H0WasmWebGl2`]) WebGL2 GLSL ES 3.00 sources, and seal
/// a deterministic BLAKE3 digest over the specialized artifacts.
#[cfg(feature = "prism-validate")]
pub fn specialize_wesl_for_anvil(
    linked_wgsl: &str,
    overrides: &AnvilPipelineOverrides,
) -> Result<SpecializedAnvilOutputs, WeslError> {
    let module = prism::front::wgsl::parse_str(linked_wgsl)
        .map_err(|err| WeslError::WgslParse(err.emit_to_string(linked_wgsl)))?;

    let mut validator = prism::valid::Validator::new(
        prism::valid::ValidationFlags::all(),
        prism::valid::Capabilities::all(),
    );
    let module_info = validator
        .validate(&module)
        .map_err(|err| WeslError::WgslValidation(format!("{err:?}")))?;

    let pipeline_constants = anvil_overrides_to_pipeline_constants(overrides);
    let mut prism_constants = prism::back::PipelineConstants::default();
    let mut applied_override_keys = Vec::new();
    for (_, ov) in module.overrides.iter() {
        let key = if let Some(id) = ov.id {
            let id_str = id.to_string();
            if pipeline_constants.contains_key(&id_str) {
                Some(id_str)
            } else {
                ov.name
                    .as_ref()
                    .filter(|n| pipeline_constants.contains_key(n.as_str()))
                    .cloned()
            }
        } else {
            ov.name
                .as_ref()
                .filter(|n| pipeline_constants.contains_key(n.as_str()))
                .cloned()
        };
        if let Some(matched_key) = key {
            if let Some(&val) = pipeline_constants.get(&matched_key) {
                prism_constants.insert(matched_key.clone(), val);
                applied_override_keys.push(matched_key);
            }
        }
    }
    applied_override_keys.sort();
    applied_override_keys.dedup();

    let (spv_module, spv_info) = if !module.overrides.is_empty() {
        prism::back::pipeline_constants::process_overrides(
            &module,
            &module_info,
            None,
            &prism_constants,
        )
        .map_err(|err| WeslError::WgslValidation(format!("override lowering failed: {err}")))?
    } else {
        (
            std::borrow::Cow::Borrowed(&module),
            std::borrow::Cow::Borrowed(&module_info),
        )
    };

    #[cfg(not(target_arch = "wasm32"))]
    let spirv_words = {
        let spv_options = prism::back::spv::Options {
            lang_version: (1, 0),
            ..prism::back::spv::Options::default()
        };
        prism::back::spv::write_vec(&spv_module, &spv_info, &spv_options, None)
            .map_err(|err| WeslError::SpirvEmit(err.to_string()))?
    };
    #[cfg(target_arch = "wasm32")]
    let spirv_words: Vec<u32> = {
        let _ = (&spv_module, &spv_info);
        Vec::new()
    };

    let mut glsl_es300_sources = Vec::new();
    if overrides.anvil_hw_profile == anvil_gpu::AnvilHwProfile::H0WasmWebGl2 {
        let glsl_options = prism::back::glsl::Options {
            version: prism::back::glsl::Version::Embedded {
                version: 300,
                is_webgl: true,
            },
            writer_flags: prism::back::glsl::WriterFlags::ADJUST_COORDINATE_SPACE,
            binding_map: prism::back::glsl::BindingMap::default(),
            zero_initialize_workgroup_memory: false,
            emulate_readonly_storage_with_textures: true,
        };

        for ep in &module.entry_points {
            if ep.stage.compute_like() {
                continue;
            }
            let (ep_module, ep_info) =
                if !module.overrides.is_empty() || module.entry_points.len() > 1 {
                    prism::back::pipeline_constants::process_overrides(
                        &module,
                        &module_info,
                        Some((ep.stage, ep.name.as_str())),
                        &prism_constants,
                    )
                    .map_err(|err| WeslError::GlslEmit {
                        entry_point: ep.name.clone(),
                        stage: format!("{:?}", ep.stage),
                        reason: format!("override lowering failed: {err}"),
                    })?
                } else {
                    (
                        std::borrow::Cow::Borrowed(&module),
                        std::borrow::Cow::Borrowed(&module_info),
                    )
                };

            let pipeline_options = prism::back::glsl::PipelineOptions {
                shader_stage: ep.stage,
                entry_point: ep.name.clone(),
                multiview: None,
            };
            let mut glsl_source = String::new();
            let mut writer = prism::back::glsl::Writer::new(
                &mut glsl_source,
                &ep_module,
                &ep_info,
                &glsl_options,
                &pipeline_options,
                prism::proc::BoundsCheckPolicies::default(),
            )
            .map_err(|err| WeslError::GlslEmit {
                entry_point: ep.name.clone(),
                stage: format!("{:?}", ep.stage),
                reason: err.to_string(),
            })?;
            writer.write().map_err(|err| WeslError::GlslEmit {
                entry_point: ep.name.clone(),
                stage: format!("{:?}", ep.stage),
                reason: err.to_string(),
            })?;

            glsl_es300_sources.push(GlslEntryPointOutput {
                entry_point: ep.name.clone(),
                stage: ep.stage,
                source: glsl_source,
            });
        }
    }

    let mut entry_points: Vec<String> = module
        .entry_points
        .iter()
        .map(|ep| ep.name.clone())
        .collect();
    entry_points.sort();

    let source_hash = blake3::hash(linked_wgsl.as_bytes()).to_hex().to_string();
    let specialized_digest = compute_specialized_digest(
        overrides,
        &source_hash,
        &pipeline_constants,
        &entry_points,
        &spirv_words,
        &glsl_es300_sources,
    );

    Ok(SpecializedAnvilOutputs {
        hw_profile: overrides.anvil_hw_profile,
        fidelity_tier: overrides.fidelity_tier,
        assurance_class: overrides.assurance_class,
        source_hash,
        specialized_digest,
        entry_points,
        pipeline_constants,
        applied_override_keys,
        spirv_words,
        glsl_es300_sources,
    })
}

#[cfg(feature = "prism-validate")]
fn compute_specialized_digest(
    overrides: &AnvilPipelineOverrides,
    source_hash: &str,
    pipeline_constants: &BTreeMap<String, f64>,
    entry_points: &[String],
    spirv_words: &[u32],
    glsl_es300_sources: &[GlslEntryPointOutput],
) -> String {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"etalon::anvil_bridge::specialized_v1\0");
    hasher.update(&[
        overrides.anvil_hw_profile as u8,
        overrides.fidelity_tier as u8,
        overrides.assurance_class as u8,
        overrides.emf_output_sink_mode as u8,
    ]);
    hasher.update(&(source_hash.len() as u64).to_le_bytes());
    hasher.update(source_hash.as_bytes());

    hasher.update(&(pipeline_constants.len() as u64).to_le_bytes());
    for (k, v) in pipeline_constants {
        hasher.update(&(k.len() as u64).to_le_bytes());
        hasher.update(k.as_bytes());
        hasher.update(&v.to_bits().to_le_bytes());
    }

    hasher.update(&(entry_points.len() as u64).to_le_bytes());
    for ep in entry_points {
        hasher.update(&(ep.len() as u64).to_le_bytes());
        hasher.update(ep.as_bytes());
    }

    hasher.update(&(spirv_words.len() as u64).to_le_bytes());
    for &word in spirv_words {
        hasher.update(&word.to_le_bytes());
    }

    hasher.update(&(glsl_es300_sources.len() as u64).to_le_bytes());
    for glsl in glsl_es300_sources {
        hasher.update(&(glsl.entry_point.len() as u64).to_le_bytes());
        hasher.update(glsl.entry_point.as_bytes());
        let stage_tag: u8 = match glsl.stage {
            prism::ShaderStage::Vertex => 0,
            prism::ShaderStage::Fragment => 1,
            prism::ShaderStage::Compute => 2,
            prism::ShaderStage::Task => 3,
            prism::ShaderStage::Mesh => 4,
            prism::ShaderStage::RayGeneration => 5,
            prism::ShaderStage::AnyHit => 6,
            prism::ShaderStage::ClosestHit => 7,
            prism::ShaderStage::Miss => 8,
        };
        hasher.update(&[stage_tag]);
        hasher.update(&(glsl.source.len() as u64).to_le_bytes());
        hasher.update(glsl.source.as_bytes());
    }

    hasher.finalize().to_hex().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use anvil_gpu::{AssuranceClass, ColabWorkerProfile, EmfSinkOverride};

    #[test]
    fn artistic_debug_uniforms_pod_size_and_align() {
        assert_eq!(core::mem::size_of::<ArtisticDisplayDebugUniforms>(), 64);
        assert_eq!(core::mem::align_of::<ArtisticDisplayDebugUniforms>(), 16);

        let u = ArtisticDisplayDebugUniforms::from_viewport(1920.0, 1080.0);
        let bytes = bytemuck::bytes_of(&u);
        assert_eq!(bytes.len(), 64);
        let roundtrip: &ArtisticDisplayDebugUniforms = bytemuck::from_bytes(bytes);
        assert_eq!(*roundtrip, u);
        assert_eq!(u.viewport_wh_inv_wh[0], 1920.0);
        assert_eq!(u.viewport_wh_inv_wh[1], 1080.0);
        assert!((u.viewport_wh_inv_wh[2] - 1.0 / 1920.0).abs() < 1.0e-8);
        assert!((u.viewport_wh_inv_wh[3] - 1.0 / 1080.0).abs() < 1.0e-8);
        assert_eq!(u.tonemap_curve_id(), 0);
        assert_eq!(u.diagnostic_lens_mode(), 0);
    }

    #[test]
    fn anvil_overrides_to_pipeline_constants_emits_all_18_keys() {
        let profiles = [
            AnvilPipelineOverrides::for_mobile_webgl2_h0(
                false,
                EmfSinkOverride::Sink2OfflineHyperspectralCube,
            ),
            AnvilPipelineOverrides::from_pci(
                0x8086,
                0xA788,
                AssuranceClass::A2Schema134Biophysical,
                EmfSinkOverride::Sink0TristimulusDisplayHdr,
            ),
            AnvilPipelineOverrides::for_colab_worker(
                ColabWorkerProfile::ProfileBHighRamQ42,
                AssuranceClass::A2Schema134Biophysical,
                EmfSinkOverride::Sink1EcologicalBandIntegrals,
            ),
            AnvilPipelineOverrides::for_colab_worker(
                ColabWorkerProfile::ProfileA2A100H100Master,
                AssuranceClass::A4EvidentiaryKulisch,
                EmfSinkOverride::Sink0TristimulusDisplayHdr,
            ),
        ];

        for ov in &profiles {
            let map = anvil_overrides_to_pipeline_constants(ov);
            assert_eq!(map.len(), 18, "all 18 override keys must be emitted");
            for name in ANVIL_OVERRIDE_NAMES {
                assert!(
                    map.contains_key(name),
                    "missing required etalon::anvil::overrides key `{name}`"
                );
            }
        }

        let h0_map = anvil_overrides_to_pipeline_constants(&profiles[0]);
        assert_eq!(h0_map["ANVIL_HW_PROFILE"], 0.0);
        assert_eq!(h0_map["MAX_VOLUMETRIC_STEPS"], 24.0);
        assert_eq!(h0_map["COLOR_OUTPUT_ENCODING"], 2.0);
        assert_eq!(h0_map["EMF_OUTPUT_SINK_MODE"], 0.0);
        assert_eq!(h0_map["SANCTUARY_VIS_ONLY_GATE"], 1.0);

        let h5_map = anvil_overrides_to_pipeline_constants(&profiles[3]);
        assert_eq!(h5_map["ANVIL_HW_PROFILE"], 5.0);
        assert_eq!(h5_map["FIDELITY_TIER"], 5.0);
        assert_eq!(h5_map["ENABLE_KULISCH_DETERMINISM"], 1.0);
        assert_eq!(h5_map["MAX_VOLUMETRIC_STEPS"], 128.0);
    }

    #[cfg(feature = "prism-validate")]
    #[test]
    fn artistic_debug_uniforms_wgsl_layout_matches_rust_pod() {
        let verified = verify_artistic_debug_uniforms_layout()
            .expect("ArtisticDisplayDebugUniforms WGSL layout must match 64-byte Rust POD mirror");
        assert_eq!(verified.size, 64);
        assert_eq!(verified.align, 16);
        assert_eq!(verified.fields.len(), 4);
        assert_eq!(verified.fields[0].offset, 0);
        assert_eq!(verified.fields[1].offset, 16);
        assert_eq!(verified.fields[2].offset, 32);
        assert_eq!(verified.fields[3].offset, 48);
    }

    #[cfg(feature = "prism-validate")]
    #[test]
    fn h0_h2_h3_h5_profiles_produce_distinct_specialized_outputs() {
        use anvil_gpu::{AnvilHwProfile, FidelityTier};

        let shader_src = r#"
import etalon::anvil::overrides;
import etalon::std::math::{fullscreen_triangle_ndc, fullscreen_triangle_uv};
import etalon::std::artistic_debug::{
    ArtisticDisplayDebugUniforms,
    ign_dither_triangle,
    apply_artistic_tonemap,
    artistic_debug_present_rgb,
    artistic_debug_volumetric_steps,
    artistic_debug_effective_lens,
    artistic_debug_ndc_uv
};

@group(0) @binding(0) var<uniform> dbg: ArtisticDisplayDebugUniforms;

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
    let px_uv = artistic_debug_ndc_uv(in.pos.xy, dbg);
    let steps = artistic_debug_volumetric_steps(96u);
    let lens = artistic_debug_effective_lens(dbg);
    let tier_scale = 1.0 + f32(ANVIL_HW_PROFILE) * 0.02 + f32(FIDELITY_TIER) * 0.01;
    let stokes_gain = select(0.0, 0.14, ENABLE_SPECTRAL_STOKES_EMF);
    let kulisch_bias = select(0.0, 0.002, ENABLE_KULISCH_DETERMINISM);

    var acc = vec3<f32>(0.0);
    let inv_steps = 1.0 / f32(max(steps, 1u));
    for (var i: u32 = 0u; i < steps; i = i + 1u) {
        let t = (f32(i) + 0.5) * inv_steps;
        let sample_rgb = vec3<f32>(px_uv.x * t, in.uv.y * (1.0 - t), 0.25 + stokes_gain) * tier_scale;
        acc += sample_rgb * inv_steps;
    }

    let tm_agx = apply_artistic_tonemap(acc + vec3<f32>(kulisch_bias), 0u, dbg.exposure_curve_contrast_chroma.x);
    let tm_aces = apply_artistic_tonemap(acc, 1u, dbg.exposure_curve_contrast_chroma.x);
    let tm_pbr = apply_artistic_tonemap(acc, 2u, dbg.exposure_curve_contrast_chroma.x);
    let blended = mix(tm_agx, mix(tm_aces, tm_pbr, 0.5), select(0.0, 0.25, lens > 0u));
    let presented = artistic_debug_present_rgb(blended, dbg, in.pos.xy, 7u);
    let dither_check = ign_dither_triangle(in.pos.xy, 7u) * (0.25 / 255.0);
    return vec4<f32>(clamp(presented + vec3<f32>(dither_check), vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
"#;

        let mut registry = WeslModuleRegistry::new();
        super::super::register_etalon_stdlib(&mut registry).unwrap();
        registry
            .register_or_replace(WESL_ARTISTIC_DEBUG_MODULE, WESL_ARTISTIC_DEBUG_SRC)
            .unwrap();
        let linked = registry
            .link_source(
                "etalon::test::anvil_specialization",
                shader_src,
                &BTreeMap::new(),
            )
            .expect("artistic_debug test shader must link cleanly");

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
        assert_eq!(h5.fidelity_tier, FidelityTier::F5CinemaReference);

        let out_h0 = specialize_wesl_for_anvil(&linked.wgsl, &h0).expect("H0 specialize");
        let out_h2 = specialize_wesl_for_anvil(&linked.wgsl, &h2).expect("H2 specialize");
        let out_h3 = specialize_wesl_for_anvil(&linked.wgsl, &h3).expect("H3 specialize");
        let out_h5 = specialize_wesl_for_anvil(&linked.wgsl, &h5).expect("H5 specialize");

        let all = [&out_h0, &out_h2, &out_h3, &out_h5];
        for out in all {
            assert_eq!(out.spirv_words.first().copied(), Some(0x0723_0203));
            assert_eq!(out.pipeline_constants.len(), 18);
            assert_eq!(out.applied_override_keys.len(), 18);
            assert_eq!(out.entry_points, vec!["fs_main", "vs_main"]);
        }

        // Only H0WasmWebGl2 emits WebGL2 GLSL ES 3.00 outputs.
        assert_eq!(out_h0.glsl_es300_sources.len(), 2);
        for glsl in &out_h0.glsl_es300_sources {
            assert!(glsl.source.starts_with("#version 300 es"));
            assert!(glsl.source.contains("precision highp float;"));
        }
        assert!(out_h2.glsl_es300_sources.is_empty());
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

        // Verify deterministic BLAKE3 digest reproducibility.
        let out_h0_again = specialize_wesl_for_anvil(&linked.wgsl, &h0).expect("H0 repeat");
        assert_eq!(out_h0, out_h0_again);
    }
}
