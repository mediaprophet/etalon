pub mod archetype_table;
pub mod catalog;
pub mod gpu_oracles;
pub mod oracles;

use std::collections::BTreeMap;

use crate::wesl_linker::{LinkedWeslShader, WeslError, WeslModuleRegistry};
use crate::wesl_stdlib::register_etalon_stdlib;

pub const WESL_DOMAIN_OUT_MODULE: &str = "etalon::domain::out";
pub const WESL_DOMAIN_BIO_MODULE: &str = "etalon::domain::bio";
pub const WESL_DOMAIN_FAUNA_MODULE: &str = "etalon::domain::fauna";
pub const WESL_DOMAIN_FLORA_MODULE: &str = "etalon::domain::flora";
pub const WESL_DOMAIN_ECO_MODULE: &str = "etalon::domain::eco";
pub const WESL_DOMAIN_COSMOS_MODULE: &str = "etalon::domain::cosmos";
pub const WESL_DOMAIN_SENSE_MODULE: &str = "etalon::domain::sense";
pub const WESL_DOMAIN_QUANTUM_MODULE: &str = "etalon::domain::quantum";
pub const WESL_DOMAIN_POIESIS_MODULE: &str = "etalon::domain::poiesis";
pub const WESL_DOMAIN_STUDIO_MODULE: &str = "etalon::domain::studio";
pub const WESL_DOMAIN_VECTOR_MODULE: &str = "etalon::domain::vector";

pub const WESL_DOMAIN_OUT_SRC: &str = include_str!("out_mastering.wesl");
pub const WESL_DOMAIN_BIO_SRC: &str = include_str!("domain_bio.wesl");
pub const WESL_DOMAIN_FAUNA_SRC: &str = include_str!("domain_fauna.wesl");
pub const WESL_DOMAIN_FLORA_SRC: &str = include_str!("domain_flora.wesl");
pub const WESL_DOMAIN_ECO_SRC: &str = include_str!("domain_eco.wesl");
pub const WESL_DOMAIN_COSMOS_SRC: &str = include_str!("domain_cosmos.wesl");
pub const WESL_DOMAIN_SENSE_SRC: &str = include_str!("domain_sense.wesl");
pub const WESL_DOMAIN_QUANTUM_SRC: &str = include_str!("domain_quantum.wesl");
pub const WESL_DOMAIN_POIESIS_SRC: &str = include_str!("domain_poiesis.wesl");
pub const WESL_DOMAIN_STUDIO_SRC: &str = include_str!("domain_studio.wesl");
pub const WESL_DOMAIN_VECTOR_SRC: &str = include_str!("domain_vector.wesl");

pub const ALL_WESL_DOMAIN_MODULES: [(&str, &str); 11] = [
    (WESL_DOMAIN_OUT_MODULE, WESL_DOMAIN_OUT_SRC),
    (WESL_DOMAIN_BIO_MODULE, WESL_DOMAIN_BIO_SRC),
    (WESL_DOMAIN_FAUNA_MODULE, WESL_DOMAIN_FAUNA_SRC),
    (WESL_DOMAIN_FLORA_MODULE, WESL_DOMAIN_FLORA_SRC),
    (WESL_DOMAIN_ECO_MODULE, WESL_DOMAIN_ECO_SRC),
    (WESL_DOMAIN_COSMOS_MODULE, WESL_DOMAIN_COSMOS_SRC),
    (WESL_DOMAIN_SENSE_MODULE, WESL_DOMAIN_SENSE_SRC),
    (WESL_DOMAIN_QUANTUM_MODULE, WESL_DOMAIN_QUANTUM_SRC),
    (WESL_DOMAIN_POIESIS_MODULE, WESL_DOMAIN_POIESIS_SRC),
    (WESL_DOMAIN_STUDIO_MODULE, WESL_DOMAIN_STUDIO_SRC),
    (WESL_DOMAIN_VECTOR_MODULE, WESL_DOMAIN_VECTOR_SRC),
];

pub const WESL_REF_BIO27_MODULE: &str = "etalon::domain::ref_bio27_tissue";
pub const WESL_REF_FLO11_20_MODULE: &str = "etalon::domain::ref_flo11_20_foliar";
pub const WESL_REF_COS16_19_MODULE: &str = "etalon::domain::ref_cos16_19_kerr";

pub const WESL_REF_BIO27_SRC: &str = include_str!("ref_bio27_tissue.wesl");
pub const WESL_REF_FLO11_20_SRC: &str = include_str!("ref_flo11_20_foliar.wesl");
pub const WESL_REF_COS16_19_SRC: &str = include_str!("ref_cos16_19_kerr.wesl");

pub const ALL_WESL_REFERENCE_KERNELS: [(&str, &str); 3] = [
    (WESL_REF_BIO27_MODULE, WESL_REF_BIO27_SRC),
    (WESL_REF_FLO11_20_MODULE, WESL_REF_FLO11_20_SRC),
    (WESL_REF_COS16_19_MODULE, WESL_REF_COS16_19_SRC),
];

pub fn register_etalon_domain_modules(registry: &mut WeslModuleRegistry) -> Result<(), WeslError> {
    register_etalon_stdlib(registry)?;
    for (name, src) in ALL_WESL_DOMAIN_MODULES {
        registry.register_or_replace(name, src)?;
    }
    for (name, src) in ALL_WESL_REFERENCE_KERNELS {
        registry.register_or_replace(name, src)?;
    }
    Ok(())
}

pub fn link_with_etalon_domains(
    entry_name: &str,
    entry_source: &str,
    flags: &BTreeMap<String, bool>,
) -> Result<LinkedWeslShader, WeslError> {
    let mut registry = WeslModuleRegistry::new();
    register_etalon_domain_modules(&mut registry)?;
    registry.link_source(entry_name, entry_source, flags)
}

#[cfg(all(test, feature = "prism-validate"))]
mod tests {
    use std::collections::BTreeSet;

    use super::catalog::{
        canonical_256_archetype_catalog, seal_domain_forge_certificate, ALL_DOMAIN_STRATA,
        STRATUM_L6_QUANTUM_PHYSICS,
    };
    use super::oracles::run_all_stage4_domain_oracles;
    use super::*;
    use crate::wesl_linker::{validate_linked_multi_backend, MultiBackendValidationConfig};
    use crate::FORGE_CACHE_MAGIC;

    fn parse_fn_signature(module_src: &str, fn_name: &str) -> (Vec<String>, String) {
        let needle = format!("fn {fn_name}(");
        let start = module_src
            .find(&needle)
            .unwrap_or_else(|| panic!("missing fn {fn_name} in domain module"));
        let after_open = &module_src[start + needle.len()..];
        let close_paren = after_open
            .find(')')
            .unwrap_or_else(|| panic!("malformed parameter list for {fn_name}"));
        let params_raw = &after_open[..close_paren];
        let mut param_types = Vec::new();
        for raw in params_raw.split(',') {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                continue;
            }
            let (_, ty) = trimmed
                .split_once(':')
                .unwrap_or_else(|| panic!("missing ':' in param {trimmed} of {fn_name}"));
            param_types.push(ty.trim().to_string());
        }
        let after_close = &after_open[close_paren + 1..];
        let arrow = after_close
            .find("->")
            .unwrap_or_else(|| panic!("missing return type on {fn_name}"));
        let after_arrow = &after_close[arrow + 2..];
        let brace = after_arrow
            .find('{')
            .unwrap_or_else(|| panic!("missing body brace on {fn_name}"));
        let ret_ty = after_arrow[..brace].trim().to_string();
        (param_types, ret_ty)
    }

    fn arg_expr_for_type(ty: &str) -> &'static str {
        match ty {
            "f32" => "0.42",
            "i32" => "3",
            "u32" => "3u",
            "bool" => "true",
            "vec2<f32>" => "in.uv",
            "vec2<u32>" => "vec2<u32>(3u, 5u)",
            "vec3<f32>" => "vec3<f32>(in.uv, 0.5)",
            "vec3<u32>" => "vec3<u32>(1u, 2u, 3u)",
            "vec4<f32>" => "vec4<f32>(640.0, 545.0, 475.0, 415.0)",
            "EmfEcologicalFlux16" => "sink1",
            other => panic!("unhandled WESL test argument type: {other}"),
        }
    }

    fn reduce_return_expr(var_name: &str, ret_ty: &str) -> String {
        match ret_ty {
            "f32" => var_name.to_string(),
            "u32" => format!("f32({var_name}) * 1.0e-4"),
            "vec2<f32>" => format!("({var_name}.x + {var_name}.y)"),
            "vec2<u32>" => format!("f32({var_name}.x + {var_name}.y) * 1.0e-4"),
            "vec3<f32>" => format!("({var_name}.x + {var_name}.y + {var_name}.z)"),
            "vec4<f32>" => format!("({var_name}.x + {var_name}.y + {var_name}.z + {var_name}.w)"),
            "vec4<u32>" => format!("f32({var_name}.x + {var_name}.w) * 1.0e-4"),
            "EmfEcologicalFlux16" => format!("{var_name}.uv_par_nir_lwir_wm2.x * 1.0e-3"),
            "PrevisMrtAovOutput64" => format!("{var_name}.beauty_proxy_rgba.x"),
            t if t.starts_with("array<vec2<f32>,") => format!("{var_name}[0].x"),
            t if t.starts_with("array<vec3<f32>,") => format!("{var_name}[0].x"),
            t if t.starts_with("array<vec4<f32>,") => format!("{var_name}[0].x"),
            other => panic!("unhandled WESL test return type: {other}"),
        }
    }

    #[test]
    fn canonical_256_catalog_and_stage4_oracles_seal_deterministic_certificate() {
        let catalog = canonical_256_archetype_catalog();
        assert_eq!(catalog.len(), 256);
        assert_eq!(catalog.first().unwrap().opcode_u8, 0x00);
        assert_eq!(catalog.last().unwrap().opcode_u8, 0xFF);
        assert_eq!(catalog[0].code, "OUT-01");
        assert_eq!(
            catalog[0].canonical_spec_name,
            "etalon.out.aces_spectral_gamut_tonemap"
        );
        assert_eq!(catalog[255].code, "VEC-24");
        assert_eq!(
            catalog[255].canonical_spec_name,
            "etalon.vec.epistemic_citation_aura_disclosure"
        );

        let unique_specs: BTreeSet<&str> = catalog.iter().map(|a| a.canonical_spec_name).collect();
        let unique_kernels: BTreeSet<&str> = catalog.iter().map(|a| a.wesl_kernel_fn).collect();
        assert_eq!(
            unique_specs.len(),
            256,
            "all 256 canonical spec names must be distinct"
        );
        assert_eq!(
            unique_kernels.len(),
            256,
            "all 256 WESL kernel functions must be 1:1 distinct"
        );

        let qnt_count = catalog
            .iter()
            .filter(|a| (a.l0_l6_mask & STRATUM_L6_QUANTUM_PHYSICS) != 0)
            .count();
        assert_eq!(
            qnt_count, 15,
            "14 QNT-01..14 + FAU-32 avian cryptochrome = 15 L6 archetypes"
        );

        let cert_a = seal_domain_forge_certificate();
        let cert_b = seal_domain_forge_certificate();
        assert_eq!(cert_a.magic, FORGE_CACHE_MAGIC);
        assert_eq!(cert_a.archetype_count, 256);
        assert_eq!(cert_a.domain_count, 11);
        assert_eq!(cert_a.catalog_crc32c, cert_b.catalog_crc32c);
        assert_eq!(cert_a.wesl_sources_crc32c, cert_b.wesl_sources_crc32c);
        assert_ne!(cert_a.catalog_crc32c, 0);

        let summary = run_all_stage4_domain_oracles()
            .expect("all 8 Stage 4 physics/fiduciary oracles must pass");
        assert!(summary.energy_passivity_max_sum <= 1.0 + 1.0e-5);
        assert!(summary.stokes_min_slack >= -1.0e-5);
        assert_eq!(summary.kulisch_permutation_bit_diff, 0);
        assert_eq!(summary.sanctuary_egress_leak_norm, 0.0);
        assert_eq!(summary.harding_post_clamp_violations, 0);
    }

    #[test]
    fn all_256_archetype_wesl_kernels_individually_invoke_and_lower_to_spirv_and_webgl2_es300() {
        let catalog = canonical_256_archetype_catalog();
        let mut verified_count = 0usize;

        for stratum in ALL_DOMAIN_STRATA {
            let entries: Vec<_> = catalog.iter().filter(|e| e.stratum == stratum).collect();
            assert_eq!(entries.len(), stratum.archetype_count());
            let mod_path = stratum.wesl_module();
            let mod_src = ALL_WESL_DOMAIN_MODULES
                .iter()
                .find(|(m, _)| *m == mod_path)
                .map(|(_, s)| *s)
                .expect("registered domain source");

            let import_list = entries
                .iter()
                .map(|e| e.wesl_kernel_fn)
                .collect::<Vec<_>>()
                .join(", ");

            let mut calls_wgsl = String::new();
            for (idx, entry) in entries.iter().enumerate() {
                let (params, ret_ty) = parse_fn_signature(mod_src, entry.wesl_kernel_fn);
                let args = params
                    .iter()
                    .map(|t| arg_expr_for_type(t))
                    .collect::<Vec<_>>()
                    .join(", ");
                let var_name = format!("r_{idx}");
                calls_wgsl.push_str(&format!(
                    "    let {var_name} = {}({args});\n",
                    entry.wesl_kernel_fn
                ));
                let reduced = reduce_return_expr(&var_name, &ret_ty);
                calls_wgsl.push_str(&format!("    acc = acc + ({reduced}) * 1.0e-4;\n"));
                verified_count += 1;
            }

            let harness = format!(
                r#"
import etalon::std::math::{{fullscreen_triangle_ndc, fullscreen_triangle_uv}};
import etalon::std::containers::{{EmfEcologicalFlux16}};
import {mod_path}::{{{import_list}}};

struct VsOut {{
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
}}

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {{
    var o: VsOut;
    o.pos = vec4<f32>(fullscreen_triangle_ndc(vid), 0.0, 1.0);
    o.uv = fullscreen_triangle_uv(vid);
    return o;
}}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {{
    var sink1: EmfEcologicalFlux16;
    sink1.uv_par_nir_lwir_wm2 = vec4<f32>(20.0, 310.0, 280.0, 340.0);
    var acc: f32 = 0.0;
{calls_wgsl}
    return vec4<f32>(acc, acc * 0.5, acc * 0.25, 1.0);
}}
"#
            );

            let entry_name = format!(
                "etalon::test::domain_256_{}",
                stratum.prefix().to_lowercase()
            );
            let linked = link_with_etalon_domains(&entry_name, &harness, &BTreeMap::new())
                .unwrap_or_else(|e| panic!("failed to link {}: {e}", stratum.prefix()));
            let cfg = MultiBackendValidationConfig::default();
            let report = validate_linked_multi_backend(&linked.wgsl, &cfg).unwrap_or_else(|e| {
                panic!(
                    "failed WGSL/SPIR-V/WebGL2 GLSL ES 3.00 validation for {}: {e}",
                    stratum.prefix()
                )
            });
            assert_eq!(report.entry_points.len(), 2);
            assert_eq!(report.glsl_es300_sources.len(), 2);
            for glsl in &report.glsl_es300_sources {
                assert!(glsl.source.starts_with("#version 300 es"));
            }
        }

        assert_eq!(verified_count, 256);
    }

    #[test]
    fn all_eleven_wesl_domain_modules_link_and_pass_wgsl_spirv_and_mobile_webgl2_es300() {
        let umbrella_src = r#"
import etalon::std::math::{fullscreen_triangle_ndc, fullscreen_triangle_uv};
import etalon::std::containers::{EmfEcologicalFlux16};
import etalon::std::emf_observer::{emf_collapse_tristimulus_rgba16f};
import etalon::domain::out::{out02_fulldome_fisheye_ray, out05_harding_flash_duty_of_care_clamp};
import etalon::domain::bio::{bio24_neohookean_tet_energy_det, bio26_skin_melanin_hemoglobin_emf4, bio30_natural_person_sanctuary_shield};
import etalon::domain::fauna::{fau02_muscular_hydrostat_radius, fau20_bouligand_bragg_stokes, fau32_sensory_umwelt_response};
import etalon::domain::flora::{flo05_farquhar_photosynthesis_rate, flo20_prospect_leaf_refl_trans4};
import etalon::domain::eco::{eco01_df64_sub_rebase, eco09_swe_hydrostatic_rusanov_flux, eco18_atmospheric_transmittance_emf4};
import etalon::domain::cosmos::{cos18_kerr_null_geodesic_and_accretion_emf4};
import etalon::domain::sense::{sen12_sanctuary_spatial_veil, sen13_epistemic_josang_gum_lens, sen14_kulisch_q32_32_add};
import etalon::domain::quantum::{qnt01_cartesian_gto_primitive, qnt06_becke_edgecombe_elf, qnt14_zeeman_triplet_stokes_emf4};
import etalon::domain::poiesis::{poi03_dispersive_glass_transmittance4, poi08_uv_photodegradation_weathering_step, poi11_engineering_section_cutaway};
import etalon::domain::studio::{stu06_pack_previs_guide_packet64, stu09_line_of_action_side_sign, stu21_oklab_shot_continuity_match, stu27_harding_flash_violation_flag};
import etalon::domain::vector::{vec05_oklab_coons_patch_linear, vec07_hdr16f_vector_over_video, vec10_msdf_glyph_coverage_aa, vec24_provenance_disclosure_aura};

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@vertex
fn vs_domains(@builtin(vertex_index) vid: u32) -> VsOut {
    var o: VsOut;
    let rebased = eco01_df64_sub_rebase(vec3<f32>(6378137.0, 0.0, 0.0), vec3<f32>(0.001), vec3<f32>(6378137.0, 0.0, 0.0), vec3<f32>(0.0));
    o.pos = vec4<f32>(fullscreen_triangle_ndc(vid) + rebased.xy * 1.0e-6, 0.0, 1.0);
    o.uv = fullscreen_triangle_uv(vid);
    return o;
}

@fragment
fn fs_domains(in: VsOut) -> @location(0) vec4<f32> {
    let wl = vec4<f32>(650.0, 555.0, 485.0, 425.0);
    let dome = out02_fulldome_fisheye_ray(in.uv * 2.0 - vec2<f32>(1.0), 3.14159);
    let tet = bio24_neohookean_tet_energy_det(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), 12.0, 48.0);
    let skin4 = bio26_skin_melanin_hemoglobin_emf4(wl, 0.08, 0.02, 0.97, 1.2);
    let shielded4 = bio30_natural_person_sanctuary_shield(skin4, wl, true, false);
    let hydro = fau02_muscular_hydrostat_radius(0.1, 1.2, 0.0);
    let bragg = fau20_bouligand_bragg_stokes(wl, 0.7, 360.0, 1.54, 0.06);

    var sink1: EmfEcologicalFlux16;
    sink1.uv_par_nir_lwir_wm2 = vec4<f32>(18.0, 320.0, 290.0, 340.0);
    let umwelt = fau32_sensory_umwelt_response(sink1, dome.xyz, vec3<f32>(0.0, 0.7, -0.7), 7u);
    let fvcb = flo05_farquhar_photosynthesis_rate(sink1, 298.15, 28.0, 65.0, 120.0);
    let leaf_rt = flo20_prospect_leaf_refl_trans4(wl, 42.0, 0.015, 0.008, 1.6);
    let swe = eco09_swe_hydrostatic_rusanov_flux(0.5, 0.1, 0.0, 0.4, 0.0, 0.05, 9.81);
    let sky_t4 = eco18_atmospheric_transmittance_emf4(wl, 0.6, 0.1, 1.0);
    let kerr = cos18_kerr_null_geodesic_and_accretion_emf4(wl, 6.0, 0.9, 3.2, 5800.0, 0.35, 0.5);

    let kul = sen14_kulisch_q32_32_add(vec2<u32>(0u, 10u), 5);
    let gto = qnt01_cartesian_gto_primitive(vec3<f32>(0.3, 0.2, 0.1), 1.2, vec3<u32>(1u, 0u, 0u), 1.0);
    let elf = qnt06_becke_edgecombe_elf(0.25, 0.01, 0.18);
    let zeeman = qnt14_zeeman_triplet_stokes_emf4(wl, 656.28, 2.5, 0.7, 1.5);
    let glass_rt = poi03_dispersive_glass_transmittance4(vec3<f32>(0.0, 0.0, -1.0), vec3<f32>(0.0, 0.0, 1.0), wl, vec3<f32>(1.51, 4200.0, 0.0), vec4<f32>(0.02), 0.01);
    let uv_dmg = poi08_uv_photodegradation_weathering_step(0.1, sink1, 0.65, 1.0e-5, 1.0);
    let cut = poi11_engineering_section_cutaway(-0.05, vec3<f32>(in.uv, 0.0), vec4<f32>(1.0, 0.0, 0.0, 0.5), 0.05);

    let combined_rad4 = (shielded4 + leaf_rt[0] + glass_rt[0] + zeeman[0] * 0.1 + kerr[0] * 0.05) * sky_t4;
    let previs = stu06_pack_previs_guide_packet64(4.0, dome.xyz, vec2<f32>(0.5, -0.2), 3u, 0.4, 11u, 22u, combined_rad4, wl);
    let axis_ok = stu09_line_of_action_side_sign(vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 0.0), vec2<f32>(0.5, -2.0), vec2<f32>(0.6, -1.8));
    let matched = stu21_oklab_shot_continuity_match(previs.beauty_proxy_rgba.xyz, vec3<f32>(0.5, 0.0, 0.0), vec3<f32>(0.2), vec3<f32>(0.52, 0.01, -0.01), vec3<f32>(0.2), 0.5);
    let h_flag = stu27_harding_flash_violation_flag(0.2, 0.25, 2u);
    let safe_rgb = out05_harding_flash_duty_of_care_clamp(matched, matched * 0.96, 0.01667, 2.5);

    let coons = vec05_oklab_coons_patch_linear(in.uv, safe_rgb, safe_rgb * 0.9, safe_rgb * 1.05, safe_rgb);
    let glyph_a = vec10_msdf_glyph_coverage_aa(vec3<f32>(in.uv.x, in.uv.y, 0.52), 4.0);
    let aura = vec24_provenance_disclosure_aura(in.uv, 1.0, 0.5);
    let veiled = sen12_sanctuary_spatial_veil(coons, false, true, in.uv * 512.0);
    let ep_rgb = sen13_epistemic_josang_gum_lens(veiled.xyz, vec3<f32>(0.8, 0.1, 0.1), 0.08, in.uv * 512.0);

    let scalar_guard = (tet.y + hydro.y + bragg.x + umwelt.z + fvcb.x * 0.001 + swe.x + f32(kul.y) * 0.001 + gto + elf + uv_dmg + cut.z + axis_ok + h_flag) * 1.0e-6;
    let hdr_base = emf_collapse_tristimulus_rgba16f(combined_rad4, wl, vec4<f32>(1.0));
    return vec07_hdr16f_vector_over_video(vec4<f32>(ep_rgb + hdr_base.xyz * 0.1 + vec3<f32>(scalar_guard), 1.0), aura * glyph_a);
}
"#;
        let linked = link_with_etalon_domains(
            "etalon::test::all_eleven_domains_umbrella",
            umbrella_src,
            &BTreeMap::new(),
        )
        .expect("umbrella shader importing all 11 WESL domains must link cleanly");

        let cfg = MultiBackendValidationConfig::default();
        let report = validate_linked_multi_backend(&linked.wgsl, &cfg).expect(
            "all 11 WESL domains must validate across WGSL, SPIR-V, and WebGL2 GLSL ES 3.00",
        );
        assert_eq!(report.entry_points.len(), 2);
        assert_eq!(report.glsl_es300_sources.len(), 2);
        for glsl in &report.glsl_es300_sources {
            assert!(glsl.source.starts_with("#version 300 es"));
        }
    }

    #[test]
    fn all_three_reference_kernels_link_and_specialize_across_anvil_h0_and_h5() {
        use crate::wesl_stdlib::anvil_bridge::specialize_wesl_for_anvil;
        use anvil_gpu::{
            AnvilPipelineOverrides, AssuranceClass, ColabWorkerProfile, EmfSinkOverride,
        };

        let h0 = AnvilPipelineOverrides::for_mobile_webgl2_h0(
            false,
            EmfSinkOverride::Sink0TristimulusDisplayHdr,
        );
        let h5 = AnvilPipelineOverrides::for_colab_worker(
            ColabWorkerProfile::ProfileA2A100H100Master,
            AssuranceClass::A3FiduciaryClinical,
            EmfSinkOverride::Sink0TristimulusDisplayHdr,
        );
        let flags = BTreeMap::new();
        for (mod_name, src) in ALL_WESL_REFERENCE_KERNELS {
            let linked = link_with_etalon_domains(mod_name, src, &flags)
                .unwrap_or_else(|e| panic!("reference kernel `{mod_name}` failed WESL link: {e}"));
            let out_h0 = specialize_wesl_for_anvil(&linked.wgsl, &h0).unwrap_or_else(|e| {
                panic!("reference kernel `{mod_name}` failed H0 specialization: {e}")
            });
            let out_h5 = specialize_wesl_for_anvil(&linked.wgsl, &h5).unwrap_or_else(|e| {
                panic!("reference kernel `{mod_name}` failed H5 specialization: {e}")
            });
            assert!(!out_h0.spirv_words.is_empty(), "{mod_name} H0 SPIR-V empty");
            assert!(!out_h5.spirv_words.is_empty(), "{mod_name} H5 SPIR-V empty");
            assert_ne!(
                out_h0.specialized_digest, out_h5.specialized_digest,
                "{mod_name} H0 and H5 specialized digests must differ"
            );
        }
    }
}
