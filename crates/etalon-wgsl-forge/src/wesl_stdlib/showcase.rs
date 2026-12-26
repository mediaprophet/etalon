use std::collections::BTreeMap;
#[cfg(feature = "prism-validate")]
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::wesl_linker::{LinkedWeslShader, WeslError, WeslModuleRegistry};
use crate::wesl_stdlib::register_etalon_stdlib;

pub const SHOWCASE_BIOSPHERE_OCEAN_MODULE: &str = "etalon::showcase::biosphere_ocean_sky";
pub const SHOWCASE_ORGANIC_PBR_SSS_MODULE: &str = "etalon::showcase::living_organic_pbr_sss";
pub const SHOWCASE_KERR_COSMOS_MODULE: &str = "etalon::showcase::relativistic_kerr_cosmos";
pub const SHOWCASE_QUANTUM_HOLO_MODULE: &str = "etalon::showcase::quantum_holo_orbital";
pub const SHOWCASE_SYNTH_PREVIS_CAD_MODULE: &str = "etalon::showcase::synth_story_previs_cad";
pub const SHOWCASE_STUDIO_VECTOR_QC_MODULE: &str = "etalon::showcase::studio_vector_grade_qc";

pub const SHOWCASE_BIOSPHERE_OCEAN_SRC: &str = include_str!("showcase/biosphere_ocean_sky.wesl");
pub const SHOWCASE_ORGANIC_PBR_SSS_SRC: &str = include_str!("showcase/living_organic_pbr_sss.wesl");
pub const SHOWCASE_KERR_COSMOS_SRC: &str = include_str!("showcase/relativistic_kerr_cosmos.wesl");
pub const SHOWCASE_QUANTUM_HOLO_SRC: &str = include_str!("showcase/quantum_holo_orbital.wesl");
pub const SHOWCASE_SYNTH_PREVIS_CAD_SRC: &str =
    include_str!("showcase/synth_story_previs_cad.wesl");
pub const SHOWCASE_STUDIO_VECTOR_QC_SRC: &str =
    include_str!("showcase/studio_vector_grade_qc.wesl");

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LinkedShowcaseEntry {
    pub slug: String,
    pub title: String,
    pub domain_ids: String,
    pub module_path: String,
    pub source_hash: String,
    pub module_order: Vec<String>,
    pub wgsl: String,
    pub mobile_wgsl: String,
    pub glsl_es300_vs: Option<String>,
    pub glsl_es300_fs: Option<String>,
    pub glsl_es300_mobile_fs: Option<String>,
}

pub const SHOWCASE_CATALOG: &[(&str, &str, &str, &str, &str)] = &[
    (
        "biosphere_ocean_sky",
        "Biosphere Ocean & Multi-Scatter Oklab Twilight",
        "ECO-16 + ECO-21 (L0/L5)",
        SHOWCASE_BIOSPHERE_OCEAN_MODULE,
        SHOWCASE_BIOSPHERE_OCEAN_SRC,
    ),
    (
        "living_organic_pbr_sss",
        "Biophysical Cook-Torrance PBR, ITA SSS & Iridescence",
        "BIO-27 + FAU-17 + FLO-20 (L2/L4)",
        SHOWCASE_ORGANIC_PBR_SSS_MODULE,
        SHOWCASE_ORGANIC_PBR_SSS_SRC,
    ),
    (
        "relativistic_kerr_cosmos",
        "Kerr Spinning Black Hole Geodesic & Doppler Torus",
        "COS-16 + COS-19 (L0/L5)",
        SHOWCASE_KERR_COSMOS_MODULE,
        SHOWCASE_KERR_COSMOS_SRC,
    ),
    (
        "quantum_holo_orbital",
        "L6QuantumPhysics HOLO 3d/4f Orbital & Wigner Rings",
        "QNT-01 + QNT-05 + QNT-09 (L6)",
        SHOWCASE_QUANTUM_HOLO_MODULE,
        SHOWCASE_QUANTUM_HOLO_SRC,
    ),
    (
        "synth_story_previs_cad",
        "Poiesis CAD Bijective Cutaway & Synth 6-Ch Previs AOVs",
        "POI-10 + STU-05..07 (L0/L1)",
        SHOWCASE_SYNTH_PREVIS_CAD_MODULE,
        SHOWCASE_SYNTH_PREVIS_CAD_SRC,
    ),
    (
        "studio_vector_grade_qc",
        "Studio SDF Plots, Sankey, Harding QC & AgX/ACES Wedge",
        "VEC-12/13 + STU-20/27 (L0)",
        SHOWCASE_STUDIO_VECTOR_QC_MODULE,
        SHOWCASE_STUDIO_VECTOR_QC_SRC,
    ),
];

pub fn register_showcase_modules(registry: &mut WeslModuleRegistry) -> Result<(), WeslError> {
    register_etalon_stdlib(registry)?;
    for (_, _, _, mod_path, src) in SHOWCASE_CATALOG {
        registry.register_or_replace(*mod_path, *src)?;
    }
    Ok(())
}

pub fn link_all_showcase_shaders(
    flags: &BTreeMap<String, bool>,
) -> Result<Vec<(String, LinkedWeslShader)>, WeslError> {
    let mut registry = WeslModuleRegistry::new();
    register_showcase_modules(&mut registry)?;
    let mut out = Vec::with_capacity(SHOWCASE_CATALOG.len());
    for (slug, _, _, mod_path, _) in SHOWCASE_CATALOG {
        let linked = registry.link(mod_path, flags)?;
        out.push(((*slug).to_string(), linked));
    }
    Ok(out)
}

#[cfg(feature = "prism-validate")]
pub fn build_validated_showcase_bundle(
    wesl_disk_dir: Option<&Path>,
    flags: &BTreeMap<String, bool>,
) -> Result<Vec<LinkedShowcaseEntry>, WeslError> {
    use crate::wesl_linker::{validate_linked_multi_backend, MultiBackendValidationConfig};

    let mut registry = WeslModuleRegistry::new();
    register_showcase_modules(&mut registry)?;

    if let Some(root) = wesl_disk_dir {
        let std_overrides = [
            ("etalon::anvil::overrides", "overrides.wesl"),
            ("etalon::std::containers", "containers.wesl"),
            ("etalon::std::math", "math.wesl"),
            ("etalon::std::noise", "noise.wesl"),
            ("etalon::std::color", "color.wesl"),
            ("etalon::std::emf_core", "emf_core.wesl"),
            ("etalon::std::emf_optics", "emf_optics.wesl"),
            ("etalon::std::emf_shifts", "emf_shifts.wesl"),
            ("etalon::std::emf_observer", "emf_observer.wesl"),
            ("etalon::std::emf", "emf.wesl"),
            ("etalon::std::pbr", "pbr.wesl"),
            ("etalon::std::sdf_aa", "sdf_aa.wesl"),
        ];
        for (mod_path, rel) in std_overrides {
            let p = root.join(rel);
            if let Ok(disk_src) = std::fs::read_to_string(&p) {
                registry.register_or_replace(mod_path, disk_src)?;
            }
        }
        for (slug, _, _, mod_path, _) in SHOWCASE_CATALOG {
            let p = root.join("showcase").join(format!("{slug}.wesl"));
            if let Ok(disk_src) = std::fs::read_to_string(&p) {
                registry.register_or_replace(*mod_path, disk_src)?;
            }
        }
    }

    let webgl2_canvas_cfg = MultiBackendValidationConfig {
        adjust_coordinate_space: false,
        ..Default::default()
    };

    let mut mobile_flags = flags.clone();
    mobile_flags.insert("MOBILE_WEBGL2_PROFILE".to_string(), true);

    let mut entries = Vec::with_capacity(SHOWCASE_CATALOG.len());
    for (slug, title, domain_ids, mod_path, _) in SHOWCASE_CATALOG {
        let linked = registry.link(mod_path, flags)?;
        let report = validate_linked_multi_backend(&linked.wgsl, &webgl2_canvas_cfg)?;
        let linked_mobile = registry.link(mod_path, &mobile_flags)?;
        let report_mobile = validate_linked_multi_backend(&linked_mobile.wgsl, &webgl2_canvas_cfg)?;

        let glsl_vs = report
            .glsl_es300_sources
            .iter()
            .find(|e| e.entry_point == "vs_main")
            .map(|e| e.source.clone());
        let glsl_fs = report
            .glsl_es300_sources
            .iter()
            .find(|e| e.entry_point == "fs_main")
            .map(|e| e.source.clone());
        let glsl_mobile_fs = report_mobile
            .glsl_es300_sources
            .iter()
            .find(|e| e.entry_point == "fs_main")
            .map(|e| e.source.clone());
        entries.push(LinkedShowcaseEntry {
            slug: (*slug).to_string(),
            title: (*title).to_string(),
            domain_ids: (*domain_ids).to_string(),
            module_path: (*mod_path).to_string(),
            source_hash: linked.source_hash,
            module_order: linked.module_order,
            wgsl: linked.wgsl,
            mobile_wgsl: linked_mobile.wgsl,
            glsl_es300_vs: glsl_vs,
            glsl_es300_fs: glsl_fs,
            glsl_es300_mobile_fs: glsl_mobile_fs,
        });
    }
    Ok(entries)
}
