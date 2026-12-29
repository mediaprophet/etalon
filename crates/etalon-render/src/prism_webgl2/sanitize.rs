//! Prism IR sanitizer for WebGL2 (GLSL ES 300) compatibility.
//!
//! WGSL shaders authored for the WebGPU backend may contain constructs that
//! prism's `glsl-out` backend cannot emit directly or that produce invalid
//! GLSL ES 300. This module validates the prism IR and rewrites or rejects
//! incompatible constructs before code generation.
//!
//! ## Sanitization passes
//!
//! 1. **Stage validation** — in `WebGl2Es300` profile only vertex and fragment
//!    entry points are allowed (compute requires `Gles31Compute`).
//! 2. **Type demotion / rejection** — f64 is not available in GLSL ES 300.
//! 3. **Binding validation** — uniform buffers must fit within the WebGL2
//!    `MAX_UNIFORM_BLOCK_SIZE` (typically 16 KB per block on mobile).
//! 4. **Combined texture unit budget** — sampled textures plus emulated
//!    read-only storage (`RGBA32UI` `usampler2D`) bindings must stay within
//!    `MAX_WEBGL2_COMBINED_TEXTURE_UNITS` (14).

use prism::valid::{ModuleInfo, ValidationFlags, Validator};
use prism::{AddressSpace, ImageClass, Module, ScalarKind, ShaderStage, StorageAccess, TypeInner};

/// Maximum uniform block size for WebGL2 (16 KB — conservative mobile limit).
pub const MAX_UNIFORM_BLOCK_SIZE: usize = 16 * 1024;

/// Maximum combined WebGL2 texture units (sampled textures + emulated read-only storage `usampler2D`),
/// matching WebGL2 minimum `MAX_TEXTURE_IMAGE_UNITS` and `etalon-hal::gles::MAX_TEXTURE_SLOTS` (16).
pub const MAX_WEBGL2_COMBINED_TEXTURE_UNITS: usize = 16;

/// Target profile controlling shader sanitization rules.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SanitizeProfile {
    /// Strict WebGL2 / GLSL ES 300 mode: rejects `@compute` stages and enforces
    /// combined sampled-texture + emulated storage-texture unit budgets.
    #[default]
    WebGl2Es300,
    /// OpenGL ES 3.1+ opt-in profile allowing compute shaders and native SSBOs.
    Gles31Compute,
}

/// Sanitization error categories.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SanitizeError {
    /// f64 type found in shader — GLSL ES 300 has no double precision.
    UnsupportedF64,
    /// A binding exceeds the uniform block size limit.
    UniformBlockTooLarge { binding: u32, size_bytes: usize },
    /// Entry point stage not supported.
    UnsupportedStage(String),
    /// Compute shader stage is unsupported in WebGL2 / GLSL ES 300.
    ComputeUnsupportedInWebGl2,
    /// Combined sampled-texture + emulated read-only storage texture count exceeds WebGL2 limit.
    TooManyCombinedTextureUnits { used: usize, limit: usize },
    /// Prism validation failed.
    ValidationFailed(String),
    /// Workgroup variable in a vertex/fragment shader.
    WorkgroupInVertexOrFragment,
}

impl std::fmt::Display for SanitizeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnsupportedF64 => write!(f, "f64 is not available in GLSL ES 300"),
            Self::UniformBlockTooLarge {
                binding,
                size_bytes,
            } => write!(
                f,
                "uniform block at binding={binding} is {size_bytes} bytes, exceeds {MAX_UNIFORM_BLOCK_SIZE}"
            ),
            Self::UnsupportedStage(s) => write!(f, "unsupported shader stage: {s}"),
            Self::ComputeUnsupportedInWebGl2 => {
                write!(f, "compute shaders are not supported in WebGL2 / GLSL ES 300")
            }
            Self::TooManyCombinedTextureUnits { used, limit } => write!(
                f,
                "shader uses {used} combined texture units (sampled + emulated storage), exceeds WebGL2 limit of {limit}"
            ),
            Self::ValidationFailed(s) => write!(f, "prism validation failed: {s}"),
            Self::WorkgroupInVertexOrFragment => {
                write!(
                    f,
                    "workgroup variables are not allowed in vertex/fragment shaders"
                )
            }
        }
    }
}

impl std::error::Error for SanitizeError {}

/// Result of sanitizing a prism module for WebGL2.
#[derive(Debug)]
pub struct SanitizedModule {
    /// The validated module info (from prism's validator).
    pub info: ModuleInfo,
    /// The stage of the entry point being sanitized.
    pub stage: ShaderStage,
    /// The entry point name.
    pub entry_point: String,
    /// Profile used during sanitization.
    pub profile: SanitizeProfile,
    /// Number of combined sampled + emulated read-only storage texture units used by the module.
    pub combined_texture_units: usize,
}

/// Sanitize a prism module for WebGL2 / GLSL ES 300 compatibility (default [`SanitizeProfile::WebGl2Es300`]).
pub fn sanitize(
    module: &Module,
    entry_point: &str,
    stage: ShaderStage,
) -> Result<SanitizedModule, SanitizeError> {
    sanitize_with_profile(module, entry_point, stage, SanitizeProfile::WebGl2Es300)
}

/// Sanitize a prism module under an explicit [`SanitizeProfile`].
///
/// This function:
/// 1. Validates shader stage compatibility with `profile`
/// 2. Runs prism's validator on the module
/// 3. Checks for unsupported types (`f64`)
/// 4. Validates uniform block sizes and workgroup variables
/// 5. Enforces the WebGL2 combined sampled-texture + emulated storage-texture budget
pub fn sanitize_with_profile(
    module: &Module,
    entry_point: &str,
    stage: ShaderStage,
    profile: SanitizeProfile,
) -> Result<SanitizedModule, SanitizeError> {
    match stage {
        ShaderStage::Vertex | ShaderStage::Fragment => {}
        ShaderStage::Compute => {
            if matches!(profile, SanitizeProfile::WebGl2Es300) {
                return Err(SanitizeError::ComputeUnsupportedInWebGl2);
            }
        }
        other => return Err(SanitizeError::UnsupportedStage(format!("{other:?}"))),
    }

    // Validate the module with prism.
    let mut validator = Validator::new(ValidationFlags::all(), prism::valid::Capabilities::all());
    let info = validator
        .validate(module)
        .map_err(|e| SanitizeError::ValidationFailed(format!("{e:?}")))?;

    // Check for f64 types — GLSL ES 300 has no double precision.
    for (_, ty) in module.types.iter() {
        if check_no_f64(&ty.inner, module).is_some() {
            return Err(SanitizeError::UnsupportedF64);
        }
    }

    // Validate uniform block sizes and workgroup variables.
    for (_, var) in module.global_variables.iter() {
        check_uniform_block_size(module, var)?;

        if !matches!(stage, ShaderStage::Compute) && matches!(var.space, AddressSpace::WorkGroup) {
            return Err(SanitizeError::WorkgroupInVertexOrFragment);
        }
    }

    let combined_texture_units = count_combined_texture_units(module);
    if matches!(profile, SanitizeProfile::WebGl2Es300)
        && combined_texture_units > MAX_WEBGL2_COMBINED_TEXTURE_UNITS
    {
        return Err(SanitizeError::TooManyCombinedTextureUnits {
            used: combined_texture_units,
            limit: MAX_WEBGL2_COMBINED_TEXTURE_UNITS,
        });
    }

    Ok(SanitizedModule {
        info,
        stage,
        entry_point: entry_point.to_string(),
        profile,
        combined_texture_units,
    })
}

/// Count combined WebGL2 texture image units consumed by sampled textures and
/// emulated read-only storage buffers (`var<storage, read>` -> `highp usampler2D`).
pub(crate) fn count_combined_texture_units(module: &Module) -> usize {
    let mut total = 0usize;
    for (_, var) in module.global_variables.iter() {
        total = total.saturating_add(global_texture_unit_count(module, var));
    }
    total
}

fn global_texture_unit_count(module: &Module, var: &prism::GlobalVariable) -> usize {
    if let AddressSpace::Storage { access } = var.space {
        if !access.contains(StorageAccess::STORE) {
            return 1;
        }
        return 0;
    }

    match module.types[var.ty].inner {
        TypeInner::Image { class, .. } => usize::from(matches!(
            class,
            ImageClass::Sampled { .. } | ImageClass::Depth { .. } | ImageClass::External
        )),
        TypeInner::BindingArray { base, size } => {
            let is_sampled = matches!(
                module.types[base].inner,
                TypeInner::Image {
                    class: ImageClass::Sampled { .. }
                        | ImageClass::Depth { .. }
                        | ImageClass::External,
                    ..
                }
            );
            if is_sampled {
                match size {
                    prism::ArraySize::Constant(c) => c.get() as usize,
                    prism::ArraySize::Dynamic | prism::ArraySize::Pending(_) => 1,
                }
            } else {
                0
            }
        }
        _ => 0,
    }
}

/// Recursively check if a type contains f64. Returns `Some(UnsupportedF64)` if found.
fn check_no_f64(inner: &TypeInner, module: &Module) -> Option<SanitizeError> {
    match inner {
        TypeInner::Scalar(s) if s.kind == ScalarKind::Float && s.width == 8 => {
            Some(SanitizeError::UnsupportedF64)
        }
        TypeInner::Vector { scalar, .. } | TypeInner::Matrix { scalar, .. } => {
            if scalar.kind == ScalarKind::Float && scalar.width == 8 {
                Some(SanitizeError::UnsupportedF64)
            } else {
                None
            }
        }
        TypeInner::Struct { members, .. } => {
            for member in members.iter() {
                let ty = &module.types[member.ty];
                if check_no_f64(&ty.inner, module).is_some() {
                    return Some(SanitizeError::UnsupportedF64);
                }
            }
            None
        }
        TypeInner::Array { base, .. } => {
            let ty = &module.types[*base];
            check_no_f64(&ty.inner, module)
        }
        _ => None,
    }
}

/// Check that a uniform buffer does not exceed the WebGL2 limit.
fn check_uniform_block_size(
    module: &Module,
    var: &prism::GlobalVariable,
) -> Result<(), SanitizeError> {
    if !matches!(var.space, AddressSpace::Uniform) {
        return Ok(());
    }

    let ty = &module.types[var.ty];
    let size = compute_type_size(&ty.inner, module);
    if size > MAX_UNIFORM_BLOCK_SIZE {
        let binding = var.binding.map(|b| b.binding).unwrap_or(0);
        return Err(SanitizeError::UniformBlockTooLarge {
            binding,
            size_bytes: size,
        });
    }
    Ok(())
}

/// Recursively compute the byte size of a prism type (std140 layout).
fn compute_type_size(inner: &TypeInner, module: &Module) -> usize {
    match inner {
        TypeInner::Scalar(s) => match s.kind {
            ScalarKind::Float => 4,
            ScalarKind::Sint | ScalarKind::Uint => 4,
            ScalarKind::Bool => 4,
            _ => 4,
        },
        TypeInner::Vector { size, scalar } => {
            let elem = if scalar.width == 8 { 8 } else { 4 };
            match size {
                prism::VectorSize::Bi => elem * 2,
                prism::VectorSize::Tri => elem * 3,
                prism::VectorSize::Quad => elem * 4,
            }
        }
        TypeInner::Matrix { columns, .. } => {
            let cols = match columns {
                prism::VectorSize::Bi => 2,
                prism::VectorSize::Tri => 3,
                prism::VectorSize::Quad => 4,
            };
            cols * 16
        }
        TypeInner::Array { base, size, .. } => {
            let elem_size = compute_type_size(&module.types[*base].inner, module);
            // std140: array elements are aligned to vec4 (16 bytes)
            let stride = ((elem_size + 15) / 16) * 16;
            let count = match size {
                prism::ArraySize::Constant(c) => c.get() as usize,
                prism::ArraySize::Dynamic => 1,
                prism::ArraySize::Pending(_) => 1,
            };
            stride * count
        }
        TypeInner::Struct { members, .. } => {
            let mut total = 0;
            for member in members.iter() {
                let ty = &module.types[member.ty];
                let member_size = compute_type_size(&ty.inner, module);
                total = ((total + 15) / 16) * 16;
                total += member_size;
            }
            total
        }
        _ => 16,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_wgsl(src: &str) -> Module {
        prism::front::wgsl::parse_str(src).expect("WGSL parse failed")
    }

    #[test]
    fn simple_vertex_shader_passes_sanitization() {
        let src = r#"
@vertex
fn vs_main(@location(0) pos: vec2<f32>) -> @builtin(position) vec4<f32> {
    return vec4<f32>(pos, 0.0, 1.0);
}
"#;
        let module = parse_wgsl(src);
        let result = sanitize(&module, "vs_main", ShaderStage::Vertex);
        assert!(
            result.is_ok(),
            "simple vertex shader should pass: {:?}",
            result
        );
    }

    #[test]
    fn fragment_shader_passes_sanitization() {
        let src = r#"
@fragment
fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    return vec4<f32>(uv.x, uv.y, 0.0, 1.0);
}
"#;
        let module = parse_wgsl(src);
        let result = sanitize(&module, "fs_main", ShaderStage::Fragment);
        assert!(result.is_ok(), "fragment shader should pass: {:?}", result);
    }

    #[test]
    fn uniform_buffer_within_limit_passes() {
        let src = r#"
struct Camera {
    view: mat4x4<f32>,
    proj: mat4x4<f32>,
};
@group(0) @binding(0) var<uniform> camera: Camera;

@vertex
fn vs_main(@location(0) pos: vec3<f32>) -> @builtin(position) vec4<f32> {
    return camera.proj * camera.view * vec4<f32>(pos, 1.0);
}
"#;
        let module = parse_wgsl(src);
        let result = sanitize(&module, "vs_main", ShaderStage::Vertex);
        assert!(
            result.is_ok(),
            "two mat4s (128 bytes) should pass: {:?}",
            result
        );
    }

    #[test]
    fn compute_shader_rejected_in_default_webgl2_profile() {
        let src = r#"
@group(0) @binding(0) var<storage, read_write> data: array<f32>;

@compute @workgroup_size(64)
fn cs_main(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= 100u { return; }
    data[id.x] = data[id.x] * 2.0;
}
"#;
        let module = parse_wgsl(src);
        let result = sanitize(&module, "cs_main", ShaderStage::Compute);
        assert_eq!(
            result.unwrap_err(),
            SanitizeError::ComputeUnsupportedInWebGl2
        );
    }

    #[test]
    fn compute_shader_passes_with_gles31_compute_profile() {
        let src = r#"
@group(0) @binding(0) var<storage, read_write> data: array<f32>;

@compute @workgroup_size(64)
fn cs_main(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= 100u { return; }
    data[id.x] = data[id.x] * 2.0;
}
"#;
        let module = parse_wgsl(src);
        let result = sanitize_with_profile(
            &module,
            "cs_main",
            ShaderStage::Compute,
            SanitizeProfile::Gles31Compute,
        );
        assert!(
            result.is_ok(),
            "compute shader should pass under Gles31Compute profile: {:?}",
            result
        );
    }

    #[test]
    fn combined_texture_units_within_limit_passes() {
        let mut src = String::new();
        for i in 0..10 {
            src.push_str(&format!("@group(0) @binding({i}) var t{i}: texture_2d<f32>;\n"));
        }
        for i in 10..16 {
            src.push_str(&format!(
                "@group(0) @binding({i}) var<storage, read> s{i}: array<vec4<u32>>;\n"
            ));
        }
        src.push_str(
            "@group(1) @binding(0) var samp: sampler;\n\
             @fragment fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {\n\
             let c = textureSample(t0, samp, uv); let _v = s10[0u]; return c; }\n",
        );
        let module = parse_wgsl(&src);
        let result = sanitize(&module, "fs_main", ShaderStage::Fragment);
        assert!(result.is_ok(), "16 combined texture units should pass: {:?}", result);
        assert_eq!(result.unwrap().combined_texture_units, 16);
    }

    #[test]
    fn combined_texture_units_exceeding_limit_rejected() {
        let mut src = String::new();
        for i in 0..10 {
            src.push_str(&format!("@group(0) @binding({i}) var t{i}: texture_2d<f32>;\n"));
        }
        for i in 10..17 {
            src.push_str(&format!(
                "@group(0) @binding({i}) var<storage, read> s{i}: array<vec4<u32>>;\n"
            ));
        }
        src.push_str(
            "@group(1) @binding(0) var samp: sampler;\n\
             @fragment fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {\n\
             let c = textureSample(t0, samp, uv); let _v = s10[0u]; return c; }\n",
        );
        let module = parse_wgsl(&src);
        let result = sanitize(&module, "fs_main", ShaderStage::Fragment);
        assert_eq!(
            result.unwrap_err(),
            SanitizeError::TooManyCombinedTextureUnits {
                used: 17,
                limit: MAX_WEBGL2_COMBINED_TEXTURE_UNITS,
            }
        );
    }

    #[test]
    fn invalid_wgsl_fails_validation() {
        let src = "fn broken(";
        let result = prism::front::wgsl::parse_str(src);
        assert!(result.is_err(), "invalid WGSL should fail to parse");
    }
}
