use prism::compact::KeepUnused;
use prism_test::*;

const DIR_IN: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/in");
const DIR_OUT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/out");

#[allow(unused_variables)]
fn check_targets(input: &Input, module: &mut prism::Module, source_code: Option<&str>) {
    let params = input.read_parameters(DIR_IN);
    let name = input.file_name.display().to_string();

    let targets = params.targets.unwrap();

    let mut capabilities = params.capabilities.unwrap_or_default();
    {
        let mut allowed_capabilities = prism::valid::Capabilities::all();
        if targets.contains(Targets::GLSL) {
            allowed_capabilities &= prism::back::glsl::supported_capabilities();
        }
        if targets.contains(Targets::HLSL) {
            allowed_capabilities &= prism::back::hlsl::supported_capabilities();
        }
        if targets.contains(Targets::SPIRV) {
            allowed_capabilities &= prism::back::spv::supported_capabilities();
        }
        if targets.contains(Targets::WGSL) {
            allowed_capabilities &= prism::back::wgsl::supported_capabilities();
        }
        if targets.contains(Targets::METAL) {
            allowed_capabilities &= prism::back::msl::supported_capabilities();
        }
        if capabilities == prism::valid::Capabilities::all() {
            capabilities = allowed_capabilities;
        } else {
            let diff = capabilities - allowed_capabilities;
            if !diff.is_empty() {
                panic!(
                    "Invalid capabilities for backends on shader {name}: used {diff:?} which aren't supported by one of the targets.
Note: this is an issue with snapshot configuration, not code. If you added a new capability, add it to `supported_capabilities()` in each backend where it is supported"
                );
            }
        }
    }

    {
        if targets.contains(Targets::IR) {
            let config = ron::ser::PrettyConfig::default().new_line("\n".to_string());
            let string = ron::ser::to_string_pretty(module, config).unwrap();
            input.write_output_file("ir", "ron", string, DIR_OUT);
        }
    }

    let validation_flags = if targets.contains(Targets::NO_VALIDATION) {
        prism::valid::ValidationFlags::empty()
    } else {
        prism::valid::ValidationFlags::all()
    };

    let info = prism::valid::Validator::new(validation_flags, capabilities)
        .validate(module)
        .unwrap_or_else(|err| {
            panic!("Prism module validation failed on test `{name}`:\n{err:?}");
        });

    let info = {
        // Our backends often generate temporary names based on handle indices,
        // which means that adding or removing unused arena entries can affect
        // the output even though they have no semantic effect. Such
        // meaningless changes add noise to snapshot diffs, making accurate
        // patch review difficult. Compacting the modules before generating
        // snapshots makes the output independent of unused arena entries.
        prism::compact::compact(module, KeepUnused::No);

        {
            if targets.contains(Targets::IR) {
                let config = ron::ser::PrettyConfig::default().new_line("\n".to_string());
                let string = ron::ser::to_string_pretty(module, config).unwrap();
                input.write_output_file("ir", "compact.ron", string, DIR_OUT);
            }
        }

        prism::valid::Validator::new(validation_flags, capabilities)
            .validate(module)
            .unwrap_or_else(|err| {
                panic!("Post-compaction module validation failed on test '{name}':\n<{err:?}")
            })
    };

    let shared_info = WriterSharedOptions {
        mesh_output_validation: params.mesh_output_validation,
        task_limits: params.task_limits,
        bounds_checks_policies: params.bounds_check_policies,
    };

    {
        if targets.contains(Targets::ANALYSIS) {
            let config = ron::ser::PrettyConfig::default().new_line("\n".to_string());
            let string = ron::ser::to_string_pretty(&info, config).unwrap();
            input.write_output_file("analysis", "info.ron", string, DIR_OUT);
        }
    }

    if targets.contains(Targets::SPIRV) {
        let mut debug_info = None;
        if let Some(source_code) = source_code {
            debug_info = Some(prism::back::spv::DebugInfo {
                source_code,
                file_name: &name,
                // etalon#6266: we technically know all the information here to
                // produce the valid language but it's not too important for
                // validation purposes
                language: prism::back::spv::SourceLanguage::Unknown,
            })
        }

        write_output_spv(
            input,
            module,
            &info,
            debug_info,
            &params.spv,
            &params.pipeline_constants,
            &shared_info,
        );
    }

    if targets.contains(Targets::METAL) {
        write_output_msl(
            input,
            module,
            &info,
            &params.msl,
            &params.msl_pipeline,
            &params.pipeline_constants,
            &shared_info,
        );
    }

    if targets.contains(Targets::GLSL) {
        for ep in module.entry_points.iter() {
            if params.glsl_exclude_list.contains(&ep.name) {
                continue;
            }
            write_output_glsl(
                input,
                module,
                &info,
                ep.stage,
                &ep.name,
                &params.glsl,
                params.bounds_check_policies,
                params.glsl_multiview,
                &params.pipeline_constants,
            );
        }
    }

    if targets.contains(Targets::DOT) {
        let string = prism::back::dot::write(module, Some(&info), Default::default()).unwrap();
        input.write_output_file("dot", "dot", string, DIR_OUT);
    }

    if targets.contains(Targets::HLSL) {
        let frag_module;
        let mut frag_ep = None;
        if let Some(ref module_spec) = params.fragment_module {
            let full_path = input.input_directory(DIR_IN).join(&module_spec.path);

            assert_eq!(
                full_path.extension().unwrap().to_string_lossy(),
                "wgsl",
                "Currently all fragment modules must be in WGSL"
            );

            let frag_src = std::fs::read_to_string(full_path).unwrap();

            frag_module =
                prism::front::wgsl::parse_str(&frag_src).expect("Failed to parse fragment module");

            frag_ep = Some(
                prism::back::hlsl::FragmentEntryPoint::new(&frag_module, &module_spec.entry_point)
                    .expect("Could not find fragment entry point"),
            );
        }

        write_output_hlsl(
            input,
            module,
            &info,
            &params.hlsl,
            &params.pipeline_constants,
            frag_ep,
            &shared_info,
        );
    }

    if targets.contains(Targets::WGSL) {
        write_output_wgsl(input, module, &info, &params.wgsl);
    }
}

fn spirv_cross_stage_name(stage: prism::ShaderStage) -> &'static str {
    match stage {
        prism::ShaderStage::Vertex => "vert",
        prism::ShaderStage::Fragment => "frag",
        prism::ShaderStage::Compute => "comp",
        prism::ShaderStage::Task => "task",
        prism::ShaderStage::Mesh => "mesh",
        prism::ShaderStage::RayGeneration => "rgen",
        prism::ShaderStage::Miss => "rmiss",
        prism::ShaderStage::AnyHit => "rahit",
        prism::ShaderStage::ClosestHit => "rchit",
    }
}

fn run_spirv_cross(
    spv_binary: &[u32],
    entry_point: &str,
    stage: prism::ShaderStage,
) -> Result<String, String> {
    use std::io::Write;
    use std::process::{Command, Stdio};

    let stage_name = spirv_cross_stage_name(stage);
    let bytes: &[u8] = bytemuck::cast_slice(spv_binary);

    let mut child = Command::new("spirv-cross")
        .args([
            "-V",
            "--version",
            "460",
            "--entry",
            entry_point,
            "--stage",
            stage_name,
            "-",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect(
            "Failed to execute spirv-cross. Install it via the Vulkan SDK \
             or from https://github.com/KhronosGroup/SPIRV-Cross",
        );

    child.stdin.take().unwrap().write_all(bytes).unwrap();

    let output = child.wait_with_output().unwrap();
    let stderr = String::from_utf8_lossy(&output.stderr).replace("\r\n", "\n");
    let stdout = String::from_utf8_lossy(&output.stdout).replace("\r\n", "\n");

    if !output.status.success() {
        let mut commented = String::from("// spirv-cross error:\n");
        for line in stderr.lines() {
            commented.push_str(&format!("// {line}\n"));
        }
        Err(commented)
    } else {
        Ok(stdout)
    }
}

/// Writes GLSL output generated by SPIRV-Cross for the given SPIR-V binary.
///
/// Behavior:
/// - For multiple entry points, each GLSL output is prefixed with a comment block
///   indicating the entry point name and shader stage (e.g., `// Entry point: "main" (frag) //`).
/// - For a single entry point, no header is added (cleaner output for single-shader files).
/// - On SPIRV-Cross failure, stderr is captured as commented lines in the output file,
///   and the function continues to write remaining entry points. This ensures test
///   snapshots are always generated even when translation fails.
/// - For a module with no entry points, a comment is written instead of an empty file.
fn write_spirv_cross_glsl(
    input: &Input,
    spv_binary: &[u32],
    entry_points: &[(String, prism::ShaderStage)],
    extension: &str,
) {
    let multiple = entry_points.len() > 1;
    let mut output = String::new();

    if entry_points.is_empty() {
        output.push_str("// No entry points; nothing to translate.\n");
    }

    for (i, (name, stage)) in entry_points.iter().enumerate() {
        if multiple {
            if i > 0 {
                output.push('\n');
            }
            let stage_name = spirv_cross_stage_name(*stage);
            let inner = format!(" Entry point: \"{name}\" ({stage_name}) ");
            let width = inner.len() + "//".len() * 2;
            let bar: String = "/".repeat(width);
            output.push_str(&bar);
            output.push('\n');
            output.push_str(&format!("//{inner}//"));
            output.push('\n');
            output.push_str(&bar);
            output.push('\n');
        }

        match run_spirv_cross(spv_binary, name, *stage) {
            Ok(glsl) => output.push_str(&glsl),
            Err(err) => output.push_str(&err),
        }
    }

    input.write_output_file("spv", extension, output, DIR_OUT);
}

fn write_output_spv(
    input: &Input,
    module: &prism::Module,
    info: &prism::valid::ModuleInfo,
    debug_info: Option<prism::back::spv::DebugInfo>,
    params: &SpirvOutParameters,
    pipeline_constants: &prism::back::PipelineConstants,
    shared_options: &WriterSharedOptions,
) {
    use prism::back::spv;

    let options = params.to_options(shared_options, debug_info);

    let (module, info) =
        prism::back::pipeline_constants::process_overrides(module, info, None, pipeline_constants)
            .expect("override evaluation failed");

    if params.separate_entry_points {
        for ep in module.entry_points.iter() {
            let pipeline_options = spv::PipelineOptions {
                entry_point: ep.name.clone(),
                shader_stage: ep.stage,
            };
            let spv_binary = write_output_spv_inner(
                input,
                &module,
                &info,
                &options,
                Some(&pipeline_options),
                &format!("{}.spvasm", ep.name),
            );
            write_spirv_cross_glsl(
                input,
                &spv_binary,
                &[(ep.name.clone(), ep.stage)],
                &format!("{}.spvasm.glsl", ep.name),
            );
        }
    } else {
        let spv_binary = write_output_spv_inner(input, &module, &info, &options, None, "spvasm");
        let entry_points: Vec<(String, prism::ShaderStage)> = module
            .entry_points
            .iter()
            .map(|ep| (ep.name.clone(), ep.stage))
            .collect();
        write_spirv_cross_glsl(input, &spv_binary, &entry_points, "spvasm.glsl");
    }
}

fn write_output_spv_inner(
    input: &Input,
    module: &prism::Module,
    info: &prism::valid::ModuleInfo,
    options: &prism::back::spv::Options<'_>,
    pipeline_options: Option<&prism::back::spv::PipelineOptions>,
    extension: &str,
) -> Vec<u32> {
    use prism::back::spv;
    use rspirv::binary::Disassemble;
    println!("Generating SPIR-V for {:?}", input.file_name);
    let spv = spv::write_vec(module, info, options, pipeline_options).unwrap();
    let dis = rspirv::dr::load_words(spv.clone())
        .expect("Produced invalid SPIR-V")
        .disassemble();
    // HACK escape CR/LF if source code is in side.
    let dis = if options.debug_info.is_some() {
        let dis = dis.replace("\\r", "\r");
        dis.replace("\\n", "\n")
    } else {
        dis
    };
    input.write_output_file("spv", extension, dis, DIR_OUT);
    spv
}

fn write_output_msl(
    input: &Input,
    module: &prism::Module,
    info: &prism::valid::ModuleInfo,
    options: &prism::back::msl::Options,
    pipeline_options: &prism::back::msl::PipelineOptions,
    pipeline_constants: &prism::back::PipelineConstants,
    shared_options: &WriterSharedOptions,
) {
    use prism::back::msl;

    println!("generating MSL");

    let (module, info) =
        prism::back::pipeline_constants::process_overrides(module, info, None, pipeline_constants)
            .expect("override evaluation failed");

    let mut options = options.clone();
    options.bounds_check_policies = shared_options.bounds_checks_policies;
    options.mesh_shader_primitive_indices_clamp = shared_options.mesh_output_validation;
    options.task_dispatch_limits = shared_options.task_limits;
    let (string, tr_info) = msl::write_string(&module, &info, &options, pipeline_options)
        .unwrap_or_else(|err| panic!("Metal write failed: {err}"));

    for (ep, result) in module.entry_points.iter().zip(tr_info.entry_point_names) {
        if let Err(error) = result {
            panic!("Failed to translate '{}': {}", ep.name, error);
        }
    }

    input.write_output_file("msl", "metal", string, DIR_OUT);
}

#[allow(clippy::too_many_arguments)]
fn write_output_glsl(
    input: &Input,
    module: &prism::Module,
    info: &prism::valid::ModuleInfo,
    stage: prism::ShaderStage,
    ep_name: &str,
    options: &prism::back::glsl::Options,
    bounds_check_policies: prism::proc::BoundsCheckPolicies,
    multiview: Option<core::num::NonZeroU32>,
    pipeline_constants: &prism::back::PipelineConstants,
) {
    use prism::back::glsl;

    println!("generating GLSL");

    let pipeline_options = glsl::PipelineOptions {
        shader_stage: stage,
        entry_point: ep_name.to_string(),
        multiview,
    };

    let mut buffer = String::new();
    let (module, info) =
        prism::back::pipeline_constants::process_overrides(module, info, None, pipeline_constants)
            .expect("override evaluation failed");
    let mut writer = glsl::Writer::new(
        &mut buffer,
        &module,
        &info,
        options,
        &pipeline_options,
        bounds_check_policies,
    )
    .expect("GLSL init failed");
    writer.write().expect("GLSL write failed");

    let extension = format!("{ep_name}.{stage:?}.glsl");
    input.write_output_file("glsl", &extension, buffer, DIR_OUT);
}

fn write_output_hlsl(
    input: &Input,
    module: &prism::Module,
    info: &prism::valid::ModuleInfo,
    options: &prism::back::hlsl::Options,
    pipeline_constants: &prism::back::PipelineConstants,
    frag_ep: Option<prism::back::hlsl::FragmentEntryPoint>,
    shared_info: &WriterSharedOptions,
) {
    use prism::back::hlsl;

    println!("generating HLSL");

    let (module, info) =
        prism::back::pipeline_constants::process_overrides(module, info, None, pipeline_constants)
            .expect("override evaluation failed");

    let mut options = options.clone();
    options.mesh_shader_primitive_indices_clamp = shared_info.mesh_output_validation;
    options.task_dispatch_limits = shared_info.task_limits;

    let mut buffer = String::new();
    let pipeline_options = Default::default();
    let mut writer = hlsl::Writer::new(&mut buffer, &options, &pipeline_options);
    let reflection_info = writer
        .write(&module, &info, frag_ep.as_ref())
        .expect("HLSL write failed");

    input.write_output_file("hlsl", "hlsl", buffer, DIR_OUT);

    // We need a config file for validation script
    // This file contains an info about profiles (shader stages) contains inside generated shader
    // This info will be passed to dxc
    let mut config = hlsl_snapshots::Config::empty();
    for (index, ep) in module.entry_points.iter().enumerate() {
        let name = match reflection_info.entry_point_names[index] {
            Ok(ref name) => name,
            Err(_) => continue,
        };
        match ep.stage {
            prism::ShaderStage::Vertex => &mut config.vertex,
            prism::ShaderStage::Fragment => &mut config.fragment,
            prism::ShaderStage::Compute => &mut config.compute,
            prism::ShaderStage::Task => &mut config.task,
            prism::ShaderStage::Mesh => &mut config.mesh,
            prism::ShaderStage::RayGeneration
            | prism::ShaderStage::AnyHit
            | prism::ShaderStage::ClosestHit
            | prism::ShaderStage::Miss => unreachable!(),
        }
        .push(hlsl_snapshots::ConfigItem {
            entry_point: name.clone(),
            target_profile: format!(
                "{}_{}",
                prism::back::hlsl::shader_stage_to_hlsl_str(ep.stage),
                options.shader_model.to_str()
            ),
        });
    }

    config
        .to_file(input.output_path("hlsl", "ron", DIR_OUT))
        .unwrap();
}

fn write_output_wgsl(
    input: &Input,
    module: &prism::Module,
    info: &prism::valid::ModuleInfo,
    params: &WgslOutParameters,
) {
    use prism::back::wgsl;

    println!("generating WGSL");

    let string = wgsl::write_string(module, info, params.into()).expect("WGSL write failed");

    input.write_output_file("wgsl", "wgsl", string, DIR_OUT);
}

// While we _can_ run this test under miri, it is extremely slow (>5 minutes),
// and prism isn't the primary target for miri testing, so we disable it.
#[cfg_attr(miri, ignore)]
#[test]
fn convert_snapshots_wgsl() {
    let _ = env_logger::try_init();

    for input in Input::files_in_dir("wgsl", &["wgsl"], DIR_IN) {
        let source = input.read_source(DIR_IN, true);
        // crlf will make the large split output different on different platform
        let source = source.replace('\r', "");

        let params = input.read_parameters(DIR_IN);

        let mut frontend = prism::front::wgsl::Frontend::new_with_options((&params.wgsl_in).into());
        match frontend.parse(&source) {
            Ok(mut module) => check_targets(&input, &mut module, Some(&source)),
            Err(e) => panic!(
                "{}",
                e.emit_to_string_with_path(
                    &source,
                    &input.input_path(DIR_IN).display().to_string()
                )
            ),
        }
    }
}

// miri doesn't allow us to shell out to `spirv-as`
#[cfg_attr(miri, ignore)]
#[test]
fn convert_snapshots_spv() {
    use std::process::Command;

    let _ = env_logger::try_init();

    for input in Input::files_in_dir("spv", &["spvasm"], DIR_IN) {
        println!("Assembling '{}'", input.file_name.display());

        let command = Command::new("spirv-as")
            .arg(input.input_path(DIR_IN))
            .arg("-o")
            .arg("-")
            .output()
            .expect(
                "Failed to execute spirv-as. It can be installed \
            by installing the Vulkan SDK and adding it to your path.",
            );

        println!("Processing '{}'", input.file_name.display());

        if !command.status.success() {
            panic!(
                "spirv-as failed: {}\n{}",
                String::from_utf8_lossy(&command.stdout),
                String::from_utf8_lossy(&command.stderr)
            );
        }

        let params = input.read_parameters(DIR_IN);

        let mut module =
            prism::front::spv::parse_u8_slice(&command.stdout, &(&params.spv_in).into()).unwrap();

        check_targets(&input, &mut module, None);
    }
}

// While we _can_ run this test under miri, it is extremely slow (>5 minutes),
// and prism isn't the primary target for miri testing, so we disable it.
#[cfg_attr(miri, ignore)]
#[test]
fn convert_snapshots_glsl() {
    let _ = env_logger::try_init();

    for input in Input::files_in_dir("glsl", &["vert", "frag", "comp"], DIR_IN) {
        let input = Input {
            keep_input_extension: true,
            ..input
        };
        let file_name = &input.file_name;

        let stage = match file_name.extension().and_then(|s| s.to_str()).unwrap() {
            "vert" => prism::ShaderStage::Vertex,
            "frag" => prism::ShaderStage::Fragment,
            "comp" => prism::ShaderStage::Compute,
            ext => panic!("Unknown extension for glsl file {ext}"),
        };

        let mut parser = prism::front::glsl::Frontend::default();
        let mut module = parser
            .parse(
                &prism::front::glsl::Options {
                    stage,
                    defines: Default::default(),
                },
                &input.read_source(DIR_IN, true),
            )
            .unwrap();

        check_targets(&input, &mut module, None);
    }
}
