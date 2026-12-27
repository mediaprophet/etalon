// Copyright (c) 2026 Timothy Charles Holborn. Licensed under CC BY-NC-ND 4.0

//! Safe runtime WGSL -> GLSL ES 300 + `RGBA32UI` storage-emulation compiler helpers for WebGL2.

use prism::back::PipelineConstants;
use prism::front::wgsl;
use prism::{ResourceBinding, ShaderStage};
use std::collections::BTreeMap;

use super::bridge::{
    build_webgl2_binding_map, compile_wgsl_to_glsl_es300_with_overrides, CompileError,
    CompiledGlsl, EmulatedStorageBinding,
};

/// Paired Vertex + Fragment GLSL ES 300 shaders compiled from one WGSL module with
/// shared deterministic WebGL2 binding slots and `RGBA32UI` `usampler2D` storage emulation.
#[derive(Debug, Clone)]
pub struct RuntimeWebGl2ShaderBundle {
    pub vertex: CompiledGlsl,
    pub fragment: CompiledGlsl,
    pub binding_map: BTreeMap<ResourceBinding, u8>,
    pub emulated_storage_bindings: Vec<EmulatedStorageBinding>,
}

fn build_pipeline_constants(overrides: Option<&[(&str, f64)]>) -> PipelineConstants {
    let mut map = PipelineConstants::default();
    if let Some(pairs) = overrides {
        for &(name, value) in pairs {
            map.insert(name.to_string(), value);
        }
    }
    map
}

/// Compile a single WGSL entry point into WebGL2 GLSL ES 300 with `RGBA32UI` read-only storage
/// buffer emulation and optional WGSL `override` specialization constants.
pub fn compile_runtime_webgl2_stage(
    wgsl_source: &str,
    entry_point: &str,
    stage: ShaderStage,
    overrides: Option<&[(&str, f64)]>,
) -> Result<CompiledGlsl, CompileError> {
    let module =
        wgsl::parse_str(wgsl_source).map_err(|e| CompileError::WgslParse(format!("{e}")))?;
    let binding_map = build_webgl2_binding_map(&module);
    let constants = build_pipeline_constants(overrides);
    compile_wgsl_to_glsl_es300_with_overrides(
        wgsl_source,
        entry_point,
        stage,
        Some(binding_map),
        &constants,
    )
}

/// Compile a paired Vertex + Fragment WGSL render shader into WebGL2 GLSL ES 300 with shared
/// deterministic binding slots, `RGBA32UI` storage emulation metadata, and optional `override`
/// specialization constants (such as `("u_encode_srgb", 1.0)`).
pub fn compile_runtime_webgl2_render_shader(
    wgsl_source: &str,
    vs_entry: &str,
    fs_entry: &str,
    overrides: Option<&[(&str, f64)]>,
) -> Result<RuntimeWebGl2ShaderBundle, CompileError> {
    let module =
        wgsl::parse_str(wgsl_source).map_err(|e| CompileError::WgslParse(format!("{e}")))?;
    let binding_map = build_webgl2_binding_map(&module);
    let constants = build_pipeline_constants(overrides);

    let vertex = compile_wgsl_to_glsl_es300_with_overrides(
        wgsl_source,
        vs_entry,
        ShaderStage::Vertex,
        Some(binding_map.clone()),
        &constants,
    )?;
    let fragment = compile_wgsl_to_glsl_es300_with_overrides(
        wgsl_source,
        fs_entry,
        ShaderStage::Fragment,
        Some(binding_map.clone()),
        &constants,
    )?;

    let mut emulated_storage_bindings = vertex.emulated_storage_bindings.clone();
    for binding in &fragment.emulated_storage_bindings {
        if !emulated_storage_bindings.contains(binding) {
            emulated_storage_bindings.push(binding.clone());
        }
    }
    emulated_storage_bindings.sort_by(|a, b| {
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

    Ok(RuntimeWebGl2ShaderBundle {
        vertex,
        fragment,
        binding_map,
        emulated_storage_bindings,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runtime_webgl2_compiler_emits_es300_and_rgba32ui_emulation_for_mesh_webgl2_fast() {
        let bundle = compile_runtime_webgl2_render_shader(
            crate::shaders::MESH_WEBGL2_FAST_WGSL,
            "vertex_main",
            "fragment_main",
            Some(&[
                ("SKIP_ABSENT_MATERIAL_MAPS", 0.0),
                ("u_encode_srgb", 1.0),
            ]),
        )
        .expect("mesh_webgl2_fast must compile via runtime WebGL2 helper");

        assert!(bundle.vertex.source.starts_with("#version 300 es"));
        assert!(bundle.fragment.source.starts_with("#version 300 es"));
        assert!(
            bundle.vertex.source.contains("usampler2D"),
            "read-only mesh_instances storage buffer must lower to RGBA32UI usampler2D"
        );
        assert!(
            !bundle.emulated_storage_bindings.is_empty(),
            "mesh_instances storage binding must be reported in emulated_storage_bindings"
        );
        assert_eq!(bundle.vertex.binding_map, bundle.fragment.binding_map);
    }
}
