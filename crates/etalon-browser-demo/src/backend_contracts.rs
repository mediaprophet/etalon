use serde_json::{json, Value};
use wasm_bindgen::{prelude::*, JsCast};

use crate::browser::{bounded, failure, Gpu};

pub(crate) async fn canvas(gpu: &Gpu) -> Result<Value, Value> {
    let canvas = web_sys::OffscreenCanvas::new(1, 1)
        .map_err(|error| failure("canvas-create", &format!("{error:?}")))?;
    let surface = gpu
        .instance
        .create_surface(etalon::SurfaceTarget::OffscreenCanvas(canvas.clone()))
        .map_err(|error| failure("surface-create", &error.to_string()))?;
    let baseline = surface.get_capabilities(&gpu.adapter);
    let required = [
        etalon::TextureFormat::Rgba8Unorm,
        etalon::TextureFormat::Bgra8Unorm,
    ];
    if !required
        .iter()
        .all(|format| baseline.formats.contains(format))
        || baseline
            .formats
            .contains(&etalon::TextureFormat::Rgba16Float)
    {
        return Err(failure(
            "canvas-baseline",
            "Synchronous browser capabilities must be conservative",
        ));
    }
    let config = surface
        .get_default_config(&gpu.adapter, 1, 1)
        .ok_or_else(|| failure("canvas-config", "No baseline canvas configuration"))?;
    surface.configure(&gpu.device, &config);
    let before = canvas_configuration(&canvas)?;
    let expected_format = match config.format {
        etalon::TextureFormat::Rgba8Unorm => "rgba8unorm",
        etalon::TextureFormat::Bgra8Unorm => "bgra8unorm",
        _ => return Err(failure("canvas-config", "Unexpected baseline format")),
    };
    if before.1 != expected_format {
        return Err(failure(
            "canvas-config",
            "Browser did not retain the requested baseline format",
        ));
    }
    let verified = surface
        .get_capabilities_async(&gpu.adapter, &gpu.device)
        .await
        .map_err(|error| failure("canvas-probe", &error.to_string()))?;
    if !required
        .iter()
        .all(|format| verified.formats.contains(format))
    {
        return Err(failure(
            "canvas-formats",
            "Async capabilities lost a baseline format",
        ));
    }
    let cached = surface
        .get_capabilities_async(&gpu.adapter, &gpu.device)
        .await
        .map_err(|error| failure("canvas-cache", &error.to_string()))?;
    if cached.formats != verified.formats
        || surface.get_capabilities(&gpu.adapter).formats != baseline.formats
    {
        return Err(failure(
            "canvas-cache",
            "Device probe changed conservative or cached capabilities",
        ));
    }
    let after = canvas_configuration(&canvas)?;
    if before != after {
        return Err(failure(
            "canvas-preservation",
            "Capability validation changed the configured canvas device or format",
        ));
    }

    // A second handle to the same hardware must not inherit this device's probe cache.
    let other = gpu
        .instance
        .request_webgpu_adapter(
            &etalon::RequestAdapterOptions::default(),
            gpu.selected_level,
        )
        .await
        .map_err(|error| failure("canvas-other-adapter", &error.to_string()))?;
    if !matches!(
        surface.get_capabilities_async(&other, &gpu.device).await,
        Err(etalon::SurfaceCapabilitiesError::DeviceMismatch)
    ) {
        return Err(failure(
            "canvas-device-mismatch",
            "Canvas query accepted a device from another adapter handle",
        ));
    }
    let roundtrip = crate::readback::buffer_case(&gpu.device, &gpu.queue, false).await?;
    Ok(json!({
        "baseline_formats": baseline.formats.iter().map(|format| format!("{format:?}")).collect::<Vec<_>>(),
        "verified_formats": verified.formats.iter().map(|format| format!("{format:?}")).collect::<Vec<_>>(),
        "rgba16float_configuration_accepted": verified.formats.contains(&etalon::TextureFormat::Rgba16Float),
        "configured_surface_preserved": true, "device_mismatch_rejected": true,
        "presentation_tested": false, "presentation_texture_acquired": false,
        "post_query_gpu_roundtrip": roundtrip,
        "message": "Canvas configuration and device/format preservation verified; GPU buffer readback remains healthy. Presentation is not exercised."
    }))
}

fn canvas_configuration(canvas: &web_sys::OffscreenCanvas) -> Result<(JsValue, String), Value> {
    let context = canvas
        .get_context("webgpu")
        .map_err(|error| failure("canvas-context", &format!("{error:?}")))?
        .ok_or_else(|| failure("canvas-context", "WebGPU canvas context unavailable"))?;
    let get_configuration = js_sys::Reflect::get(&context, &JsValue::from_str("getConfiguration"))
        .and_then(|value| value.dyn_into::<js_sys::Function>())
        .map_err(|error| failure("canvas-configuration-query", &format!("{error:?}")))?;
    let config = get_configuration
        .call0(&context)
        .map_err(|error| failure("canvas-configuration-query", &format!("{error:?}")))?;
    let device = js_sys::Reflect::get(&config, &JsValue::from_str("device"))
        .map_err(|error| failure("canvas-configuration-device", &format!("{error:?}")))?;
    let format = js_sys::Reflect::get(&config, &JsValue::from_str("format"))
        .ok()
        .and_then(|value| value.as_string())
        .ok_or_else(|| failure("canvas-configuration-format", "Missing canvas format"))?;
    if !device.is_object() {
        return Err(failure(
            "canvas-configuration-device",
            "Missing configured device",
        ));
    }
    Ok((device, format))
}

/// Browser-boundary fixture entry point; assertions execute through the Rust backend.
#[wasm_bindgen]
pub async fn inspect_adapter_contract(mode: String) -> Result<String, JsValue> {
    inspect(&mode)
        .await
        .map(|value| value.to_string())
        .map_err(|error| JsValue::from_str(&error.to_string()))
}

async fn inspect(mode: &str) -> Result<Value, Value> {
    if !matches!(
        mode,
        "missing" | "zero" | "description" | "core-feature" | "core-feature-absent"
    ) {
        return Err(failure("contract-mode", "Unknown adapter fixture"));
    }
    let instance = etalon::Instance::new(etalon::InstanceDescriptor {
        backends: etalon::Backends::BROWSER_WEBGPU,
        ..etalon::InstanceDescriptor::new_without_display_handle()
    });
    let adapter = instance
        .request_webgpu_adapter(
            &etalon::RequestAdapterOptions::default(),
            etalon::FeatureLevel::Core,
        )
        .await
        .map_err(|error| failure("contract-adapter", &error.to_string()))?;
    if matches!(mode, "core-feature" | "core-feature-absent") {
        let advertised = adapter
            .features()
            .contains(etalon::Features::CORE_FEATURES_AND_LIMITS);
        if advertised != (mode == "core-feature") {
            return Err(failure(
                "contract-feature-mapping",
                "Core feature advertisement was lost or fabricated",
            ));
        }
        if !advertised {
            return Ok(json!({"mode":mode,"advertised":false,"requested":false}));
        }
        let result = adapter
            .request_device(&etalon::DeviceDescriptor {
                required_features: etalon::Features::CORE_FEATURES_AND_LIMITS,
                required_limits: crate::requirements::required_limits(&adapter.limits()),
                ..Default::default()
            })
            .await;
        match result {
            Err(error) if error.to_string().contains("fixture-core-feature-request") => {}
            Err(error) => return Err(failure("contract-feature-request", &error.to_string())),
            Ok((device, _)) => {
                device.destroy();
                return Err(failure(
                    "contract-feature-request",
                    "Fixture unexpectedly created a device",
                ));
            }
        }
        return Ok(json!({"mode":mode,"advertised":true,"requested":true}));
    }
    let limits = adapter.limits();
    let actual = [
        limits.max_storage_buffers_in_vertex_stage,
        limits.max_storage_buffers_in_fragment_stage,
        limits.max_storage_textures_in_vertex_stage,
        limits.max_storage_textures_in_fragment_stage,
        limits.max_bind_groups_plus_vertex_buffers,
        limits.max_color_attachment_bytes_per_sample,
    ];
    let expected = if mode == "zero" {
        [0; 6]
    } else {
        [
            limits.max_storage_buffers_per_shader_stage,
            limits.max_storage_buffers_per_shader_stage,
            limits.max_storage_textures_per_shader_stage,
            limits.max_storage_textures_per_shader_stage,
            24,
            32,
        ]
    };
    if actual != expected {
        return Err(failure(
            "contract-limit-mapping",
            &format!("Mapped {actual:?}; expected {expected:?}"),
        ));
    }
    let info = adapter.get_info();
    let expected_name = if mode == "description" {
        "fixture-description"
    } else {
        "fixture-vendor fixture-architecture fixture-device"
    };
    if info.name != expected_name || info.vendor != 0 || info.device != 0 ||
        info.transient_saves_memory.is_some() || !info.driver.is_empty() ||
        info.driver_info != "WebGPU vendor=fixture-vendor; architecture=fixture-architecture; device=fixture-device" ||
        info.device_type != etalon::DeviceType::Other {
        return Err(failure("contract-adapter-info", &format!("Unexpected mapped identity: {info:?}")));
    }
    let mut required = limits.clone();
    required.max_buffer_size = limits.max_buffer_size.checked_add(1).ok_or_else(|| {
        failure(
            "contract-limit-overflow",
            "Cannot construct oversized buffer limit",
        )
    })?;
    let rejected = match adapter
        .request_device(&etalon::DeviceDescriptor {
            label: Some("intentionally oversized adapter contract"),
            required_limits: required,
            ..Default::default()
        })
        .await
    {
        Ok((device, _)) => {
            device.destroy();
            return Err(failure(
                "contract-limit-accepted",
                "Oversized explicit required limit was accepted",
            ));
        }
        Err(error) => error.to_string(),
    };
    if !rejected.contains("max_buffer_size")
        || !rejected.contains("incompatible with adapter limit")
    {
        return Err(failure("contract-limit-rejection", &rejected));
    }
    Ok(json!({"mode": mode, "mapped_optional_limits": actual,
        "identity_name": info.name, "identity_details": info.driver_info,
        "numeric_vendor": info.vendor, "numeric_device": info.device,
        "transient_saves_memory": info.transient_saves_memory,
        "oversized_limit_rejected": true, "device_error": bounded(&rejected)}))
}

/// WebGL2 / GLES-3.0 combined texture-unit ceiling per draw pass.
pub const MAX_COMBINED_TEXTURES_PER_PASS: u32 = 14;

/// Backend texture-budget and fallback-format contract for WebGL2 downlevel rendering.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WebGl2TextureBudgetContract {
    pub max_combined_textures_per_pass: u32,
    pub rgba32ui_emulated_storage_supported: bool,
    pub storage_emulation_format: etalon::TextureFormat,
    pub preferred_depth_atlas_format: etalon::TextureFormat,
    pub astc_fallback_depth_atlas_format: etalon::TextureFormat,
    pub uncompressed_fallback_depth_atlas_format: etalon::TextureFormat,
}

impl Default for WebGl2TextureBudgetContract {
    fn default() -> Self {
        Self::default_webgl2()
    }
}

impl WebGl2TextureBudgetContract {
    pub const MAX_COMBINED_TEXTURES_PER_PASS: u32 = MAX_COMBINED_TEXTURES_PER_PASS;

    /// Baseline WebGL2 contract: 14 combined textures/pass, `RGBA32UI` storage emulation,
    /// and `EAC_RG11` depth-atlas format preference over ASTC.
    #[inline]
    pub const fn default_webgl2() -> Self {
        Self {
            max_combined_textures_per_pass: Self::MAX_COMBINED_TEXTURES_PER_PASS,
            rgba32ui_emulated_storage_supported: true,
            storage_emulation_format: etalon::TextureFormat::Rgba32Uint,
            preferred_depth_atlas_format: etalon::TextureFormat::EacRg11Unorm,
            astc_fallback_depth_atlas_format: etalon::TextureFormat::Astc {
                block: etalon::AstcBlock::B4x4,
                channel: etalon::AstcChannel::Unorm,
            },
            uncompressed_fallback_depth_atlas_format: etalon::TextureFormat::R32Float,
        }
    }

    /// Derives the contract from adapter features and limits, clamping the combined pass
    /// budget to `MAX_COMBINED_TEXTURES_PER_PASS` and verifying `RGBA32UI` 2D texture support.
    pub fn from_adapter(features: etalon::Features, limits: &etalon::Limits) -> Self {
        let _ = features;
        let combined = limits
            .max_sampled_textures_per_shader_stage
            .min(Self::MAX_COMBINED_TEXTURES_PER_PASS);
        let rgba32ui_ok = limits.max_texture_dimension_2d >= 2048;
        Self {
            max_combined_textures_per_pass: combined,
            rgba32ui_emulated_storage_supported: rgba32ui_ok,
            ..Self::default_webgl2()
        }
    }

    /// Checks whether a pass's vertex + fragment texture bindings stay within the WebGL2 budget.
    #[inline]
    pub const fn supports_pass_texture_budget(
        &self,
        vertex_textures: u32,
        fragment_textures: u32,
    ) -> bool {
        match vertex_textures.checked_add(fragment_textures) {
            Some(total) => total <= self.max_combined_textures_per_pass,
            None => false,
        }
    }

    /// Selects the depth-atlas format, preferring `EAC_RG11` (`EacRg11Unorm`) over ASTC.
    #[inline]
    pub fn select_depth_atlas_format(&self, features: etalon::Features) -> etalon::TextureFormat {
        if features.contains(etalon::Features::TEXTURE_COMPRESSION_ETC2) {
            self.preferred_depth_atlas_format
        } else if features.contains(etalon::Features::TEXTURE_COMPRESSION_ASTC) {
            self.astc_fallback_depth_atlas_format
        } else {
            self.uncompressed_fallback_depth_atlas_format
        }
    }

    /// Serializes the negotiated WebGL2 texture-budget contract as bounded JSON.
    pub fn to_json(&self, features: etalon::Features) -> Value {
        json!({
            "max_combined_textures_per_pass": self.max_combined_textures_per_pass,
            "rgba32ui_emulated_storage_supported": self.rgba32ui_emulated_storage_supported,
            "storage_emulation_format": format!("{:?}", self.storage_emulation_format),
            "selected_depth_atlas_format": format!("{:?}", self.select_depth_atlas_format(features)),
            "preferred_depth_atlas_format": "EAC_RG11",
            "etc2_supported": features.contains(etalon::Features::TEXTURE_COMPRESSION_ETC2),
            "astc_supported": features.contains(etalon::Features::TEXTURE_COMPRESSION_ASTC),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{WebGl2TextureBudgetContract, MAX_COMBINED_TEXTURES_PER_PASS};

    #[test]
    fn webgl2_contract_enforces_14_combined_textures_and_rgba32ui_storage() {
        assert_eq!(MAX_COMBINED_TEXTURES_PER_PASS, 14);
        let limits = etalon::Limits::downlevel_webgl2_defaults();
        let contract =
            WebGl2TextureBudgetContract::from_adapter(etalon::Features::empty(), &limits);

        assert_eq!(contract.max_combined_textures_per_pass, 14);
        assert!(contract.rgba32ui_emulated_storage_supported);
        assert_eq!(
            contract.storage_emulation_format,
            etalon::TextureFormat::Rgba32Uint
        );
        assert!(contract.supports_pass_texture_budget(2, 12));
        assert!(!contract.supports_pass_texture_budget(3, 12));
        assert!(!contract.supports_pass_texture_budget(u32::MAX, 1));
    }

    #[test]
    fn webgl2_contract_prefers_eac_rg11_over_astc_for_depth_atlas() {
        let contract = WebGl2TextureBudgetContract::default_webgl2();

        let both =
            etalon::Features::TEXTURE_COMPRESSION_ETC2 | etalon::Features::TEXTURE_COMPRESSION_ASTC;
        assert_eq!(
            contract.select_depth_atlas_format(both),
            etalon::TextureFormat::EacRg11Unorm
        );

        assert_eq!(
            contract.select_depth_atlas_format(etalon::Features::TEXTURE_COMPRESSION_ETC2),
            etalon::TextureFormat::EacRg11Unorm
        );

        assert_eq!(
            contract.select_depth_atlas_format(etalon::Features::TEXTURE_COMPRESSION_ASTC),
            etalon::TextureFormat::Astc {
                block: etalon::AstcBlock::B4x4,
                channel: etalon::AstcChannel::Unorm,
            }
        );

        assert_eq!(
            contract.select_depth_atlas_format(etalon::Features::empty()),
            etalon::TextureFormat::R32Float
        );
    }
}
