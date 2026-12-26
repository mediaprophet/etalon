use std::collections::BTreeMap;
use std::path::PathBuf;

use etalon_wgsl_forge::wesl_stdlib::showcase::build_validated_showcase_bundle;

fn main() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let wesl_dir = manifest_dir.join("src/wesl_stdlib");
    let out_dir = manifest_dir.join("../../target/wesl_linked");
    std::fs::create_dir_all(&out_dir).expect("create target/wesl_linked");

    let mut flags = BTreeMap::new();
    flags.insert("ENABLE_SSS_LAYER".to_string(), true);

    let bundle = build_validated_showcase_bundle(Some(&wesl_dir), &flags)
        .expect("WESL studio bundle must link and pass Prism multi-backend validation");

    for entry in &bundle {
        let wgsl_path = out_dir.join(format!("{}.wgsl", entry.slug));
        std::fs::write(&wgsl_path, &entry.wgsl).expect("write linked wgsl");
    }

    let json_bytes = serde_json::to_vec_pretty(&bundle).expect("serialize studio bundle json");
    let json_path = out_dir.join("studio_bundle.json");
    std::fs::write(&json_path, json_bytes).expect("write studio_bundle.json");
    println!(
        "Exported {} Prism-validated WESL shaders to {}",
        bundle.len(),
        json_path.display()
    );
}
