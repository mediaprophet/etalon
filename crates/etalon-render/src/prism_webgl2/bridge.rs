//! Prism bridge: WGSL source → prism IR → GLSL ES 300 compilation.
//!
//! This module wraps prism's `glsl-out` backend, providing a clean API for
//! compiling WGSL shaders to WebGL2-compatible GLSL ES 300. It integrates
//! with `sanitize` to validate the IR before code generation and enables
//! `emulate_readonly_storage_with_textures` so `var<storage, read>` lowers to
//! `RGBA32UI` `usampler2D` data textures with deterministic binding slots.
//!
//! ## Pipeline
//!
//! 1. Parse WGSL source → `prism::Module`
//! 2. Sanitize the module (`sanitize::sanitize`)
//! 3. Assign deterministic resource bindings (`build_webgl2_binding_map`)
//! 4. Generate GLSL ES 300 via `prism::back::glsl::Writer`

use prism::back::glsl::{Options, PipelineOptions, ReflectionInfo, Version, Writer, WriterFlags};
use prism::front::wgsl;
use prism::proc::BoundsCheckPolicies;
use prism::{
    AddressSpace, ImageClass, Module, ResourceBinding, ShaderStage, StorageAccess, TypeInner,
};
use std::collections::BTreeMap;

use super::sanitize::{sanitize_with_profile, SanitizeError, SanitizeProfile};

/// GLSL ES 300 compilation error.
#[derive(Debug)]
pub enum CompileError {
    /// WGSL parsing failed.
    WgslParse(String),
    /// Sanitization failed — the shader is not WebGL2-compatible.
    Sanitize(SanitizeError),
    /// GLSL code generation failed.
    GlslEmit(String),
}

impl std::fmt::Display for CompileError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::WgslParse(s) => write!(f, "WGSL parse error: {s}"),
            Self::Sanitize(e) => write!(f, "sanitization error: {e}"),
            Self::GlslEmit(s) => write!(f, "GLSL emission error: {s}"),
        }
    }
}

impl std::error::Error for CompileError {}

impl From<SanitizeError> for CompileError {
    fn from(e: SanitizeError) -> Self {
        Self::Sanitize(e)
    }
}

/// Binding metadata for a read-only storage buffer lowered to an `RGBA32UI` `usampler2D`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EmulatedStorageBinding {
    /// Original WGSL `@group` / `@binding` coordinates, when present.
    pub resource_binding: Option<ResourceBinding>,
    /// Assigned deterministic WebGL2 texture unit (`GL_TEXTURE0 + texture_unit`).
    pub texture_unit: u8,
    /// Generated GLSL `highp usampler2D` uniform name.
    pub texture_name: String,
    /// Generated GLSL `int` texture width uniform name.
    pub width_uniform: String,
    /// Generated GLSL `uint` byte-size uniform name.
    pub byte_size_uniform: String,
}

/// Clip-space depth convention for GLES / WebGL2 vertex projection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClipSpaceDepthConvention {
    /// Native `[0, 1]` clip-space depth via `ARB_clip_control` / `EXT_clip_control` / GL 4.5+.
    ZeroToOne,
    /// Default GLES / WebGL2 `[-1, 1]` clip-space depth; `[0, 1]` reverse-Z projections
    /// require remapping depth into `[-1, 1]`.
    NegativeOneToOne,
}

impl ClipSpaceDepthConvention {
    /// Returns `true` when `[0, 1]` clip depth must be remapped into `[-1, 1]`.
    #[must_use]
    pub const fn needs_negative_one_to_one_remap(self) -> bool {
        matches!(self, Self::NegativeOneToOne)
    }
}

/// Returns the GLES / WebGL2 clip-space depth convention for a given `clip_control_zero_to_one` flag.
#[must_use]
pub const fn clip_space_depth_convention(
    clip_control_zero_to_one: bool,
) -> ClipSpaceDepthConvention {
    if clip_control_zero_to_one {
        ClipSpaceDepthConvention::ZeroToOne
    } else {
        ClipSpaceDepthConvention::NegativeOneToOne
    }
}

/// Queries the GLES / WebGL2 clip-space depth convention from adapter [`etalon_types::DownlevelFlags`].
#[cfg(feature = "gpu")]
#[must_use]
pub const fn clip_space_depth_convention_for_downlevel(
    downlevel_flags: etalon_types::DownlevelFlags,
) -> ClipSpaceDepthConvention {
    clip_space_depth_convention(
        downlevel_flags.contains(etalon_types::DownlevelFlags::CLIP_CONTROL_ZERO_TO_ONE),
    )
}

/// Returns `true` when callers on GLES / WebGL2 must remap `[0, 1]` depth to `[-1, 1]`.
#[cfg(feature = "gpu")]
#[must_use]
pub const fn downlevel_requires_depth_remap(downlevel_flags: etalon_types::DownlevelFlags) -> bool {
    clip_space_depth_convention_for_downlevel(downlevel_flags).needs_negative_one_to_one_remap()
}

/// Compiled GLSL ES 300 shader output.
#[derive(Debug, Clone)]
pub struct CompiledGlsl {
    /// The GLSL ES 300 source string.
    pub source: String,
    /// The shader stage.
    pub stage: ShaderStage,
    /// The entry point name in the original WGSL.
    pub entry_point: String,
    /// Deterministic mapping from WGSL `@group`/`@binding` coordinates to WebGL2 slots (`u8`).
    pub binding_map: BTreeMap<ResourceBinding, u8>,
    /// Emulated read-only storage buffers (`var<storage, read>`) lowered to `RGBA32UI` `usampler2D`.
    pub emulated_storage_bindings: Vec<EmulatedStorageBinding>,
}

/// Construct a deterministic WebGL2 binding map across uniform blocks, samplers,
/// sampled/depth textures, and emulated read-only storage (`RGBA32UI`) textures.
#[must_use]
pub fn build_webgl2_binding_map(module: &Module) -> BTreeMap<ResourceBinding, u8> {
    let mut globals: Vec<(ResourceBinding, &prism::GlobalVariable)> = module
        .global_variables
        .iter()
        .filter_map(|(_, var)| var.binding.map(|br| (br, var)))
        .collect();
    globals.sort_by_key(|(br, _)| (br.group, br.binding));

    let mut binding_map = BTreeMap::new();
    let mut uniform_slot = 0u8;
    let mut sampler_slot = 0u8;
    let mut texture_slot = 0u8;
    let mut image_slot = 0u8;
    let mut storage_slot = 0u8;

    for (br, var) in globals {
        let counter = match var.space {
            AddressSpace::Uniform => &mut uniform_slot,
            AddressSpace::Storage { access } => {
                if !access.contains(StorageAccess::STORE) {
                    &mut texture_slot
                } else {
                    &mut storage_slot
                }
            }
            AddressSpace::Handle => classify_handle_counter(
                &module.types[var.ty].inner,
                module,
                &mut sampler_slot,
                &mut texture_slot,
                &mut image_slot,
            ),
            _ => continue,
        };
        binding_map.insert(br, *counter);
        *counter = counter.saturating_add(1);
    }

    binding_map
}

fn classify_handle_counter<'a>(
    inner: &TypeInner,
    module: &Module,
    sampler_slot: &'a mut u8,
    texture_slot: &'a mut u8,
    image_slot: &'a mut u8,
) -> &'a mut u8 {
    match *inner {
        TypeInner::Sampler { .. } => sampler_slot,
        TypeInner::Image {
            class: ImageClass::Storage { .. },
            ..
        } => image_slot,
        TypeInner::Image { .. } => texture_slot,
        TypeInner::BindingArray { base, .. } => classify_handle_counter(
            &module.types[base].inner,
            module,
            sampler_slot,
            texture_slot,
            image_slot,
        ),
        _ => texture_slot,
    }
}

fn collect_emulated_storage_bindings(
    module: &Module,
    binding_map: &BTreeMap<ResourceBinding, u8>,
    reflection: &ReflectionInfo,
) -> Vec<EmulatedStorageBinding> {
    let mut bindings: Vec<EmulatedStorageBinding> = reflection
        .emulated_storage_mapping
        .iter()
        .map(|(handle, mapping)| {
            let resource_binding = module.global_variables[*handle].binding;
            let texture_unit = resource_binding
                .as_ref()
                .and_then(|br| binding_map.get(br).copied())
                .unwrap_or(0);
            EmulatedStorageBinding {
                resource_binding,
                texture_unit,
                texture_name: mapping.texture_name.clone(),
                width_uniform: mapping.width_uniform.clone(),
                byte_size_uniform: mapping.byte_size_uniform.clone(),
            }
        })
        .collect();
    bindings.sort_by(|a, b| {
        (
            a.texture_unit,
            a.resource_binding.map(|br| (br.group, br.binding)),
            &a.texture_name,
        )
            .cmp(&(
                b.texture_unit,
                b.resource_binding.map(|br| (br.group, br.binding)),
                &b.texture_name,
            ))
    });
    bindings
}

fn compile_parsed_entry_point(
    module: &Module,
    entry_point: &str,
    stage: ShaderStage,
    profile: SanitizeProfile,
    binding_overrides: Option<&BTreeMap<ResourceBinding, u8>>,
    pipeline_constants: Option<&prism::back::PipelineConstants>,
) -> Result<CompiledGlsl, CompileError> {
    let lowered_depth = super::depth_load::lower_depth_texture_loads(module);
    let module = lowered_depth.as_ref();
    let sanitized = sanitize_with_profile(module, entry_point, stage, profile)?;

    // Build deterministic binding slots on the full module prior to entry-point
    // override compaction so Vertex and Fragment stages share identical slot assignments.
    let binding_map = match binding_overrides {
        Some(explicit) => explicit.clone(),
        None => build_webgl2_binding_map(module),
    };

    let empty_constants = prism::back::PipelineConstants::default();
    let constants = pipeline_constants.unwrap_or(&empty_constants);
    let (lowered_module, lowered_info) = if !module.overrides.is_empty() || !constants.is_empty() {
        prism::back::pipeline_constants::process_overrides(
            module,
            &sanitized.info,
            Some((stage, entry_point)),
            constants,
        )
        .map_err(|e| CompileError::GlslEmit(format!("pipeline override lowering failed: {e}")))?
    } else {
        (
            std::borrow::Cow::Borrowed(module),
            std::borrow::Cow::Borrowed(&sanitized.info),
        )
    };

    let options = Options {
        version: Version::Embedded {
            version: 300,
            is_webgl: true,
        },
        zero_initialize_workgroup_memory: false,
        binding_map: binding_map.clone(),
        writer_flags: WriterFlags::empty(),
        emulate_readonly_storage_with_textures: true,
    };
    let pipeline = PipelineOptions {
        shader_stage: stage,
        entry_point: entry_point.to_string(),
        multiview: None,
    };

    let mut output = String::new();
    let mut writer = Writer::new(
        &mut output,
        &lowered_module,
        &lowered_info,
        &options,
        &pipeline,
        BoundsCheckPolicies::default(),
    )
    .map_err(|e| CompileError::GlslEmit(format!("{e}")))?;

    let reflection = writer
        .write()
        .map_err(|e| CompileError::GlslEmit(format!("{e}")))?;

    let emulated_storage_bindings =
        collect_emulated_storage_bindings(&lowered_module, &binding_map, &reflection);

    Ok(CompiledGlsl {
        source: output,
        stage,
        entry_point: entry_point.to_string(),
        binding_map,
        emulated_storage_bindings,
    })
}

/// Compile a WGSL shader to GLSL ES 300 for a specific entry point and stage.
///
/// Enables read-only storage buffer emulation (`emulate_readonly_storage_with_textures: true`),
/// lowers WGSL `override` pipeline constants, and assigns deterministic WebGL2 binding slots
/// via [`build_webgl2_binding_map`].
pub fn compile_wgsl_to_glsl_es300(
    wgsl_src: &str,
    entry_point: &str,
    stage: ShaderStage,
) -> Result<CompiledGlsl, CompileError> {
    let module = wgsl::parse_str(wgsl_src).map_err(|e| CompileError::WgslParse(format!("{e}")))?;
    compile_parsed_entry_point(
        &module,
        entry_point,
        stage,
        SanitizeProfile::WebGl2Es300,
        None,
        None,
    )
}

/// Compile a WGSL shader to GLSL ES 300 using an explicit binding map (`ResourceBinding -> u8`).
///
/// When `binding_overrides` is `None`, slots are assigned deterministically via
/// [`build_webgl2_binding_map`].
pub fn compile_wgsl_to_glsl_es300_with_bindings(
    wgsl_src: &str,
    entry_point: &str,
    stage: ShaderStage,
    binding_overrides: Option<BTreeMap<ResourceBinding, u8>>,
) -> Result<CompiledGlsl, CompileError> {
    let module = wgsl::parse_str(wgsl_src).map_err(|e| CompileError::WgslParse(format!("{e}")))?;
    compile_parsed_entry_point(
        &module,
        entry_point,
        stage,
        SanitizeProfile::WebGl2Es300,
        binding_overrides.as_ref(),
        None,
    )
}

/// Compile a WGSL shader to GLSL ES 300 with explicit Anvil `H0` pipeline override constants.
pub fn compile_wgsl_to_glsl_es300_with_overrides(
    wgsl_src: &str,
    entry_point: &str,
    stage: ShaderStage,
    binding_overrides: Option<BTreeMap<ResourceBinding, u8>>,
    pipeline_constants: &prism::back::PipelineConstants,
) -> Result<CompiledGlsl, CompileError> {
    let module = wgsl::parse_str(wgsl_src).map_err(|e| CompileError::WgslParse(format!("{e}")))?;
    compile_parsed_entry_point(
        &module,
        entry_point,
        stage,
        SanitizeProfile::WebGl2Es300,
        binding_overrides.as_ref(),
        Some(pipeline_constants),
    )
}

/// Compile all entry points in a WGSL module to GLSL ES 300.
///
/// Returns a vector of compiled shaders, one per entry point.
pub fn compile_all_entry_points(wgsl_src: &str) -> Result<Vec<CompiledGlsl>, CompileError> {
    let module = wgsl::parse_str(wgsl_src).map_err(|e| CompileError::WgslParse(format!("{e}")))?;
    let binding_map = build_webgl2_binding_map(&module);

    let mut results = Vec::with_capacity(module.entry_points.len());
    for ep in &module.entry_points {
        results.push(compile_parsed_entry_point(
            &module,
            ep.name.as_str(),
            ep.stage,
            SanitizeProfile::WebGl2Es300,
            Some(&binding_map),
            None,
        )?);
    }

    Ok(results)
}

/// Generate a std140-aligned uniform buffer layout from a WGSL struct.
///
/// This is used by the host side to pack uniform data before uploading
/// to WebGL2. The layout follows std140 rules:
/// - scalars: 4 bytes
/// - vec2: 8 bytes (aligned 8)
/// - vec3: 12 bytes (aligned 16)
/// - vec4: 16 bytes (aligned 16)
/// - mat4x4: 64 bytes (16 bytes per column, aligned 16)
/// - arrays: each element aligned to vec4 (16 bytes)
/// - structs: aligned to vec4 (16 bytes), size rounded up to 16
pub fn std140_layout(wgsl_struct_src: &str) -> Result<Vec<Std140Member>, CompileError> {
    // Parse as a full module with a dummy entry point.
    let full_src = format!(
        "{wgsl_struct_src}\n@vertex fn _dummy() -> @builtin(position) vec4<f32> {{ return vec4<f32>(0.0); }}"
    );
    let module = wgsl::parse_str(&full_src).map_err(|e| CompileError::WgslParse(format!("{e}")))?;

    // Find the struct type.
    let mut layout = Vec::new();

    for (_, ty) in module.types.iter() {
        if let prism::TypeInner::Struct {
            members: struct_members,
            ..
        } = &ty.inner
        {
            let mut offset = 0u32;
            for member in struct_members {
                let (size, align) = std140_size_align(&member.ty, &module);
                // Align offset
                offset = ((offset + align - 1) / align) * align;
                layout.push(Std140Member {
                    name: member.name.clone().unwrap_or_default(),
                    offset,
                    size,
                    align,
                });
                offset += size;
            }
            // Round up struct size to alignment of largest member (at least 16 for std140)
            let struct_align = layout.iter().map(|m| m.align).max().unwrap_or(16).max(16);
            let _ = struct_align;
            let _struct_size = ((offset + struct_align - 1) / struct_align) * struct_align;
            break;
        }
    }

    Ok(layout)
}

/// A std140-aligned uniform buffer member.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Std140Member {
    /// Field name in the WGSL struct.
    pub name: String,
    /// Byte offset within the uniform buffer.
    pub offset: u32,
    /// Byte size of the member.
    pub size: u32,
    /// Byte alignment of the member.
    pub align: u32,
}

fn std140_size_align(ty: &prism::Handle<prism::Type>, module: &prism::Module) -> (u32, u32) {
    let type_inner = &module.types[*ty];

    match &type_inner.inner {
        prism::TypeInner::Scalar(s) => {
            let size = if s.width == 8 { 8 } else { 4 };
            (size, size)
        }
        prism::TypeInner::Vector { size, scalar } => {
            let elem = if scalar.width == 8 { 8 } else { 4 };
            match size {
                prism::VectorSize::Bi => (elem * 2, elem * 2),
                prism::VectorSize::Tri => (elem * 3, 16), // vec3 is aligned to vec4 in std140
                prism::VectorSize::Quad => (elem * 4, elem * 4),
            }
        }
        prism::TypeInner::Matrix {
            columns, scalar, ..
        } => {
            let _elem = if scalar.width == 8 { 8 } else { 4 };
            let cols = match columns {
                prism::VectorSize::Bi => 2,
                prism::VectorSize::Tri => 3,
                prism::VectorSize::Quad => 4,
            };
            // std140: matCxR is an array of C vec4s (16 bytes each)
            (cols as u32 * 16, 16)
        }
        prism::TypeInner::Array { base, size, .. } => {
            let (elem_size, _) = std140_size_align(base, module);
            let stride = ((elem_size + 15) / 16) * 16; // Round up to 16
            let count = match size {
                prism::ArraySize::Constant(c) => c.get() as u32,
                prism::ArraySize::Dynamic => 1,
                prism::ArraySize::Pending(_) => 1,
            };
            (stride * count, stride)
        }
        prism::TypeInner::Struct { members, .. } => {
            let mut total = 0u32;
            let mut max_align = 16u32;
            for member in members {
                let (size, align) = std140_size_align(&member.ty, module);
                max_align = max_align.max(align);
                total = ((total + align - 1) / align) * align;
                total += size;
            }
            let struct_size = ((total + 15) / 16) * 16;
            (struct_size, max_align.max(16))
        }
        _ => (16, 16),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compile_simple_vertex_shader() {
        let wgsl = r#"
@vertex
fn vs_main(@location(0) pos: vec2<f32>) -> @builtin(position) vec4<f32> {
    return vec4<f32>(pos, 0.0, 1.0);
}
"#;
        let result = compile_wgsl_to_glsl_es300(wgsl, "vs_main", ShaderStage::Vertex);
        assert!(result.is_ok(), "compilation should succeed: {:?}", result);
        let glsl = result.unwrap();
        assert!(
            glsl.source.contains("#version 300 es") || glsl.source.contains("#version"),
            "GLSL should contain version directive: {}",
            glsl.source
        );
    }

    #[test]
    fn compile_fragment_shader() {
        let wgsl = r#"
@fragment
fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    return vec4<f32>(uv.x, uv.y, 0.0, 1.0);
}
"#;
        let result = compile_wgsl_to_glsl_es300(wgsl, "fs_main", ShaderStage::Fragment);
        assert!(
            result.is_ok(),
            "fragment compilation should succeed: {:?}",
            result
        );
    }

    #[test]
    fn compile_uniform_buffer_vertex_shader() {
        let wgsl = r#"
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
        let result = compile_wgsl_to_glsl_es300(wgsl, "vs_main", ShaderStage::Vertex);
        assert!(
            result.is_ok(),
            "uniform buffer shader should compile: {:?}",
            result
        );
    }

    #[test]
    fn compile_compute_shader_not_supported_in_glsl_es300() {
        let wgsl = r#"
@group(0) @binding(0) var<storage, read_write> data: array<f32>;

@compute @workgroup_size(64)
fn cs_main(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= 100u { return; }
    data[id.x] = data[id.x] * 2.0;
}
"#;
        let result = compile_wgsl_to_glsl_es300(wgsl, "cs_main", ShaderStage::Compute);
        assert!(
            matches!(
                result,
                Err(CompileError::Sanitize(
                    SanitizeError::ComputeUnsupportedInWebGl2
                ))
            ),
            "compute shaders are not supported in GLSL ES 300: {result:?}",
        );
    }

    #[test]
    fn compile_all_entry_points_in_multi_shader() {
        let wgsl = r#"
@vertex
fn vs_main(@location(0) pos: vec2<f32>) -> @builtin(position) vec4<f32> {
    return vec4<f32>(pos, 0.0, 1.0);
}

@fragment
fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    return vec4<f32>(uv.x, uv.y, 0.0, 1.0);
}
"#;
        let results = compile_all_entry_points(wgsl);
        assert!(
            results.is_ok(),
            "multi-entry-point compilation should succeed: {:?}",
            results
        );
        let shaders = results.unwrap();
        assert_eq!(shaders.len(), 2, "should have 2 entry points");
        assert!(shaders.iter().any(|s| s.stage == ShaderStage::Vertex));
        assert!(shaders.iter().any(|s| s.stage == ShaderStage::Fragment));
    }

    #[test]
    fn invalid_wgsl_produces_parse_error() {
        let result = compile_wgsl_to_glsl_es300("fn broken(", "broken", ShaderStage::Vertex);
        assert!(matches!(result, Err(CompileError::WgslParse(_))));
    }

    #[test]
    fn std140_layout_for_camera_struct() {
        let wgsl = r#"
struct Camera {
    view: mat4x4<f32>,
    proj: mat4x4<f32>,
};
"#;
        let layout = std140_layout(wgsl);
        assert!(layout.is_ok(), "std140 layout should succeed: {:?}", layout);
        let members = layout.unwrap();
        assert_eq!(members.len(), 2, "Camera should have 2 members");
        assert_eq!(members[0].name, "view");
        assert_eq!(members[0].offset, 0);
        assert_eq!(members[0].size, 64, "mat4x4 is 64 bytes");
        assert_eq!(members[1].name, "proj");
        assert_eq!(members[1].offset, 64, "proj should be at offset 64");
    }

    #[test]
    fn std140_layout_vec3_alignment() {
        let wgsl = r#"
struct Data {
    a: vec3<f32>,
    b: f32,
};
"#;
        let layout = std140_layout(wgsl);
        assert!(layout.is_ok());
        let members = layout.unwrap();
        assert_eq!(members[0].name, "a");
        assert_eq!(members[0].offset, 0);
        assert_eq!(members[0].size, 12, "vec3 is 12 bytes");
        assert_eq!(members[0].align, 16, "vec3 aligns to 16 in std140");
        // 'b' should be at offset 12 (within the vec4 padding of 'a')
        assert_eq!(members[1].name, "b");
        assert_eq!(
            members[1].offset, 12,
            "f32 after vec3 should be at offset 12"
        );
    }

    // ── VC2: GLSL ES 300 invariant verification ───────────────────────────

    #[test]
    fn vc2_no_noperspective_in_generated_glsl() {
        // GLSL ES 300 does not support `noperspective` interpolation.
        // prism's glsl-out should never emit it. Verify by compiling a
        // vertex shader with varying outputs and checking the GLSL source.
        let wgsl = r#"
struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color: vec3<f32>,
};

@vertex
fn vs_main(@location(0) in_pos: vec2<f32>,
           @location(1) in_uv: vec2<f32>,
           @location(2) in_color: vec3<f32>) -> VsOut {
    var out: VsOut;
    out.pos = vec4<f32>(in_pos, 0.0, 1.0);
    out.uv = in_uv;
    out.color = in_color;
    return out;
}
"#;
        let result = compile_wgsl_to_glsl_es300(wgsl, "vs_main", ShaderStage::Vertex);
        assert!(result.is_ok(), "vertex shader should compile: {:?}", result);
        let glsl = result.unwrap();
        assert!(
            !glsl.source.contains("noperspective"),
            "GLSL ES 300 must not contain 'noperspective': {}",
            glsl.source
        );
    }

    #[test]
    fn vc2_all_ubos_match_std140_alignment() {
        // Verify that a struct with mixed types produces correct std140 offsets.
        let wgsl = r#"
struct Uniforms {
    mvp: mat4x4<f32>,
    offset: vec3<f32>,
    scale: f32,
    flags: u32,
    padding: vec2<f32>,
};
"#;
        let layout = std140_layout(wgsl);
        assert!(layout.is_ok(), "std140 layout should succeed: {:?}", layout);
        let members = layout.unwrap();

        // mat4x4: offset 0, size 64, align 16
        assert_eq!(members[0].name, "mvp");
        assert_eq!(members[0].offset, 0);
        assert_eq!(members[0].align, 16);

        // vec3: offset 64, size 12, align 16
        assert_eq!(members[1].name, "offset");
        assert_eq!(members[1].offset, 64);
        assert_eq!(members[1].align, 16);

        // f32: offset 76 (within vec3's 16-byte slot), size 4, align 4
        assert_eq!(members[2].name, "scale");
        assert_eq!(members[2].offset, 76);

        // u32: next 16-byte boundary = 80, size 4, align 4
        assert_eq!(members[3].name, "flags");
        assert_eq!(members[3].offset, 80);
        assert_eq!(members[3].align, 4);

        // vec2: offset 88, size 8, align 8
        assert_eq!(members[4].name, "padding");
        assert_eq!(members[4].offset, 88);
        assert_eq!(members[4].align, 8);
    }

    #[test]
    fn emulate_readonly_storage_vertex_shader_emits_usampler2d_and_texel_fetch() {
        let wgsl = r#"
@group(0) @binding(0) var<storage, read> instances: array<vec4<u32>>;

@vertex
fn vs_main(@builtin(instance_index) idx: u32) -> @builtin(position) vec4<f32> {
    let v = instances[idx];
    return vec4<f32>(f32(v.x), f32(v.y), f32(v.z), f32(v.w));
}
"#;
        let glsl = compile_wgsl_to_glsl_es300(wgsl, "vs_main", ShaderStage::Vertex)
            .expect("readonly storage vertex shader should compile to GLSL ES 300");
        assert!(
            glsl.source.contains("#version 300 es"),
            "missing ES 300 header:\n{}",
            glsl.source
        );
        assert!(
            glsl.source.contains("uniform highp usampler2D "),
            "expected emulated usampler2D uniform:\n{}",
            glsl.source
        );
        assert!(
            glsl.source.contains("texelFetch("),
            "expected texelFetch helper:\n{}",
            glsl.source
        );
        assert!(
            !glsl.source.contains("layout(std430"),
            "std430 SSBO block must not be emitted in ES 300:\n{}",
            glsl.source
        );
        assert_eq!(
            glsl.binding_map
                .get(&ResourceBinding {
                    group: 0,
                    binding: 0,
                })
                .copied(),
            Some(0)
        );
        assert_eq!(glsl.emulated_storage_bindings.len(), 1);
        let emulated = &glsl.emulated_storage_bindings[0];
        assert_eq!(
            emulated.resource_binding,
            Some(ResourceBinding {
                group: 0,
                binding: 0,
            })
        );
        assert_eq!(emulated.texture_unit, 0);
        assert!(glsl.source.contains(&emulated.texture_name));
        assert!(glsl.source.contains(&emulated.width_uniform));
        assert!(glsl.source.contains(&emulated.byte_size_uniform));
    }

    #[test]
    fn emulate_readonly_storage_fragment_shader_mixed_with_sampled_texture() {
        let wgsl = r#"
@group(0) @binding(0) var<uniform> params: vec4<f32>;
@group(0) @binding(1) var albedo: texture_2d<f32>;
@group(0) @binding(2) var albedo_sampler: sampler;
@group(0) @binding(3) var<storage, read> instances: array<vec4<u32>>;

@fragment
fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    let raw = instances[0u];
    let c = textureSample(albedo, albedo_sampler, uv);
    return c * params + vec4<f32>(f32(raw.x), 0.0, 0.0, 1.0);
}
"#;
        let glsl = compile_wgsl_to_glsl_es300(wgsl, "fs_main", ShaderStage::Fragment)
            .expect("mixed fragment shader should compile to GLSL ES 300");
        assert!(glsl.source.contains("#version 300 es"));
        assert!(glsl.source.contains("uniform highp usampler2D "));
        assert!(glsl.source.contains("texelFetch("));
        assert!(!glsl.source.contains("layout(std430"));
        assert_eq!(
            glsl.binding_map.get(&ResourceBinding {
                group: 0,
                binding: 0
            }),
            Some(&0)
        );
        assert_eq!(
            glsl.binding_map.get(&ResourceBinding {
                group: 0,
                binding: 1
            }),
            Some(&0)
        );
        assert_eq!(
            glsl.binding_map.get(&ResourceBinding {
                group: 0,
                binding: 2
            }),
            Some(&0)
        );
        assert_eq!(
            glsl.binding_map.get(&ResourceBinding {
                group: 0,
                binding: 3
            }),
            Some(&1)
        );
        assert_eq!(glsl.emulated_storage_bindings.len(), 1);
        assert_eq!(glsl.emulated_storage_bindings[0].texture_unit, 1);
    }

    #[test]
    fn compile_with_explicit_binding_overrides() {
        let wgsl = r#"
@group(0) @binding(0) var<storage, read> instances: array<vec4<u32>>;

@fragment
fn fs_main() -> @location(0) vec4<f32> {
    let v = instances[0u];
    return vec4<f32>(f32(v.x), 0.0, 0.0, 1.0);
}
"#;
        let mut overrides = BTreeMap::new();
        let rb = ResourceBinding {
            group: 0,
            binding: 0,
        };
        overrides.insert(rb, 5);
        let glsl = compile_wgsl_to_glsl_es300_with_bindings(
            wgsl,
            "fs_main",
            ShaderStage::Fragment,
            Some(overrides),
        )
        .expect("override compilation should succeed");
        assert_eq!(glsl.binding_map.get(&rb).copied(), Some(5));
        assert_eq!(glsl.emulated_storage_bindings.len(), 1);
        assert_eq!(glsl.emulated_storage_bindings[0].texture_unit, 5);
    }

    #[test]
    fn rejects_combined_texture_units_over_webgl2_budget() {
        let mut wgsl = String::new();
        for i in 0..10 {
            wgsl.push_str(&format!(
                "@group(0) @binding({i}) var t{i}: texture_2d<f32>;\n"
            ));
        }
        for i in 10..15 {
            wgsl.push_str(&format!(
                "@group(0) @binding({i}) var<storage, read> s{i}: array<vec4<u32>>;\n"
            ));
        }
        wgsl.push_str(
            r#"
@group(1) @binding(0) var samp: sampler;

@fragment
fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    let v = s10[0u];
    return textureSample(t0, samp, uv) + vec4<f32>(f32(v.x), 0.0, 0.0, 1.0);
}
"#,
        );
        let result = compile_wgsl_to_glsl_es300(&wgsl, "fs_main", ShaderStage::Fragment);
        assert!(matches!(
            result,
            Err(CompileError::Sanitize(
                SanitizeError::TooManyCombinedTextureUnits {
                    used: 15,
                    limit: 14,
                }
            ))
        ));
    }

    #[test]
    fn clip_space_depth_convention_query_helpers() {
        assert_eq!(
            clip_space_depth_convention(true),
            ClipSpaceDepthConvention::ZeroToOne
        );
        assert!(!clip_space_depth_convention(true).needs_negative_one_to_one_remap());
        assert_eq!(
            clip_space_depth_convention(false),
            ClipSpaceDepthConvention::NegativeOneToOne
        );
        assert!(clip_space_depth_convention(false).needs_negative_one_to_one_remap());

        #[cfg(feature = "gpu")]
        {
            use etalon_types::DownlevelFlags;

            assert_eq!(
                clip_space_depth_convention_for_downlevel(DownlevelFlags::CLIP_CONTROL_ZERO_TO_ONE),
                ClipSpaceDepthConvention::ZeroToOne
            );
            assert!(!downlevel_requires_depth_remap(
                DownlevelFlags::CLIP_CONTROL_ZERO_TO_ONE
            ));
            assert_eq!(
                clip_space_depth_convention_for_downlevel(DownlevelFlags::empty()),
                ClipSpaceDepthConvention::NegativeOneToOne
            );
            assert!(downlevel_requires_depth_remap(DownlevelFlags::empty()));
        }
    }
}
