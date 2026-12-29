// Copyright (c) 2026 Timothy Charles Holborn. Licensed under CC BY-NC-ND 4.0
//! Prism parse/validation and contract-integrity tests across all 22 audited shaders.

use std::collections::HashSet;

use super::{
    find_audited_shader, find_audited_shader_by_iri, ShaderStageKind, AUDITED_22_SHADERS,
    AUDITED_22_SHADER_COUNT, PROCEDURAL_NOISE_WGSL,
};

fn validate_wgsl_source(label: &str, source: &str) -> prism::Module {
    let module = prism::front::wgsl::parse_str(source)
        .unwrap_or_else(|e| panic!("{label} failed prism WGSL parse: {e}"));
    let mut validator = prism::valid::Validator::new(
        prism::valid::ValidationFlags::all(),
        prism::valid::Capabilities::all(),
    );
    validator
        .validate(&module)
        .unwrap_or_else(|e| panic!("{label} failed prism validation: {e:?}"));
    module
}

fn to_prism_stage(stage: ShaderStageKind) -> prism::ShaderStage {
    match stage {
        ShaderStageKind::Vertex => prism::ShaderStage::Vertex,
        ShaderStageKind::Fragment => prism::ShaderStage::Fragment,
        ShaderStageKind::Compute => prism::ShaderStage::Compute,
    }
}

#[test]
fn all_22_audited_shaders_are_unique_and_complete() {
    assert_eq!(AUDITED_22_SHADERS.len(), AUDITED_22_SHADER_COUNT);
    let mut files = HashSet::new();
    let mut iris = HashSet::new();
    for desc in &AUDITED_22_SHADERS {
        assert!(files.insert(desc.shader_file), "duplicate shader {}", desc.shader_file);
        assert!(iris.insert(desc.capability_iri), "duplicate iri {}", desc.capability_iri);
        assert!(
            desc.capability_iri.starts_with("https://ns.civics.au/render/fx#"),
            "non-canonical IRI {}",
            desc.capability_iri
        );
        assert!(find_audited_shader(desc.shader_file).is_some());
        assert!(find_audited_shader_by_iri(desc.capability_iri).is_some());
        assert_eq!(desc.requires_compute, desc.has_compute_entry());
    }
}

#[test]
fn all_22_audited_shaders_and_procedural_noise_validate_in_prism() {
    validate_wgsl_source("procedural_noise.wgsl", PROCEDURAL_NOISE_WGSL);

    for desc in &AUDITED_22_SHADERS {
        let module = validate_wgsl_source(desc.shader_file, desc.wgsl_source);

        // Verify declared entry points match parsed prism module exactly.
        assert_eq!(
            module.entry_points.len(),
            desc.entry_points.len(),
            "{}: entry point count mismatch",
            desc.shader_file
        );
        for ep_desc in desc.entry_points {
            let found = module
                .entry_points
                .iter()
                .find(|ep| ep.name == ep_desc.name)
                .unwrap_or_else(|| {
                    panic!(
                        "{}: declared entry point `{}` missing in parsed WGSL",
                        desc.shader_file, ep_desc.name
                    )
                });
            assert_eq!(
                found.stage,
                to_prism_stage(ep_desc.stage),
                "{}: stage mismatch on `{}`",
                desc.shader_file,
                ep_desc.name
            );
            if let Some(wg) = ep_desc.workgroup_size {
                assert_eq!(
                    found.workgroup_size, wg,
                    "{}: workgroup_size mismatch on `{}`",
                    desc.shader_file, ep_desc.name
                );
            }
        }

        // Verify every declared @group/@binding exists in module global variables.
        for b in desc.bindings {
            let matched = module.global_variables.iter().any(|(_, gv)| {
                gv.binding
                    .as_ref()
                    .is_some_and(|rb| rb.group == b.group && rb.binding == b.binding)
            });
            assert!(
                matched,
                "{}: declared binding ({}, {}) `{}` missing in prism module",
                desc.shader_file, b.group, b.binding, b.name
            );
        }
    }
}

#[test]
fn foliage_lod_has_no_trig_hashes() {
    let foliage = find_audited_shader("foliage_lod.wgsl").expect("foliage_lod.wgsl audited");
    assert!(!foliage.wgsl_source.contains("sin(dot("));
    assert!(!foliage.wgsl_source.contains("fract(sin("));
    assert!(foliage.wgsl_source.contains("foliage_pcg32"));
    assert!(foliage.wgsl_source.contains("foliage_xxhash32_u4"));
}

#[test]
fn unknown_shader_lookup_returns_none() {
    assert!(find_audited_shader("nonexistent.wgsl").is_none());
    assert!(find_audited_shader_by_iri("https://ns.civics.au/render/fx#missing").is_none());
}
