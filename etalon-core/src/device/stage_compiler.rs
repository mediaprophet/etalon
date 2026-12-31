/*! The [`StageCompiler`] type, for validating and compiling programmable stages. */

use alloc::{
    borrow::Cow,
    string::{String, ToString as _},
    sync::Arc,
    vec::Vec,
};

use crate::{
    binding_model::PipelineLayout,
    device::{
        resource::{CachedHalModule, CompiledStageCacheKey},
        Device,
    },
    hal_label,
    pipeline::{self, CreatePipelineError, ShaderModuleState},
    resource::ParentDevice as _,
    validation,
};

/// Validate interfaces after overrides and retain stage modules until pipeline creation.
pub(super) struct StageCompiler<'d> {
    device: &'d Arc<Device>,

    /// The primitive topology for render and mesh pipelines. `None` on compute pipelines.
    primitive_topology: Option<wgt::PrimitiveTopology>,

    /// Resource usage accumulated across all of the pipeline's stages.
    pub resources: validation::PipelineResources,

    /// The outputs of the most recently compiled stage.
    pub io: validation::StageIo,

    /// Stages checked against their Prism module's interface.
    pub validated: wgt::ShaderStages,
}

/// A validated stage owning a cached HAL module handle or borrowing a passthrough module.
pub(super) struct CompiledStage<'a> {
    module: StageModule<'a>,
    pub entry_point: String,
    constants: Cow<'a, prism::back::PipelineConstants>,
    zero_initialize_workgroup_memory: bool,
}

/// A device-cached generated module or borrowed passthrough module.
enum StageModule<'a> {
    Cached(Arc<CachedHalModule>),
    Passthrough(&'a dyn hal::DynShaderModule),
}

fn hash_pipeline_constants(constants: &prism::back::PipelineConstants) -> [u8; 32] {
    let mut keys: Vec<&String> = constants.keys().collect();
    keys.sort_unstable();
    let mut hasher = blake3::Hasher::new();
    for key in keys {
        hasher.update(&(key.len() as u32).to_le_bytes());
        hasher.update(key.as_bytes());
        let val = constants[key];
        let norm = if val == 0.0 { 0.0f64.to_bits() } else { val.to_bits() };
        hasher.update(&norm.to_le_bytes());
    }
    *hasher.finalize().as_bytes()
}

impl<'d> StageCompiler<'d> {
    /// Begin validating a pipeline's stages.
    ///
    /// If `layout` is `None`, derive the pipeline's layout from its stages.
    /// The first stage's inputs are `inputs`.
    pub fn new(
        device: &'d Arc<Device>,
        layout: Option<Arc<PipelineLayout>>,
        inputs: validation::StageIo,
        primitive_topology: Option<wgt::PrimitiveTopology>,
    ) -> Self {
        let layout = match layout {
            Some(layout) => validation::BindingLayoutSource::Provided(layout),
            None => validation::BindingLayoutSource::new_derived(&device.limits),
        };
        Self {
            device,
            primitive_topology,
            resources: validation::PipelineResources::new(layout),
            io: inputs,
            validated: wgt::ShaderStages::empty(),
        }
    }

    /// Apply overrides, validate interfaces, and compile a stage.
    /// Passthrough modules require an explicit layout because their interfaces cannot be checked.
    pub fn compile<'a>(
        &mut self,
        desc: &'a pipeline::ProgrammableStageDescriptor<'_>,
        stage: validation::ShaderStageForValidation,
    ) -> Result<CompiledStage<'a>, CreatePipelineError>
    where
        'd: 'a,
    {
        let stage_bit = stage.to_wgt_bit();
        let stage_err = |error| CreatePipelineError::Stage {
            stage: stage_bit,
            error,
        };

        let shader_module = &desc.module;
        let state = shader_module
            .state()
            .map_err(Into::into)
            .map_err(stage_err)?;
        shader_module.same_device(self.device)?;

        let entry_point = shader_module
            .finalize_entry_point_name(stage.to_prism(), desc.entry_point.as_deref())
            .map_err(stage_err)?;

        match *state {
            ShaderModuleState::PrismModule {
                ref shader,
                runtime_checks,
            } => {
                let (module, info) = prism::back::pipeline_constants::process_overrides(
                    &shader.module,
                    &shader.info,
                    Some((stage.to_prism(), &entry_point)),
                    &desc.constants,
                )
                .map_err(|error| CreatePipelineError::PipelineConstants {
                    stage: stage_bit,
                    message: error.to_string(),
                })?;

                let interface =
                    validation::Interface::new(&module, &info, self.device.limits.clone());
                self.io = interface
                    .check_stage(
                        &mut self.resources,
                        &entry_point,
                        stage,
                        core::mem::take(&mut self.io),
                        self.primitive_topology,
                    )
                    .map_err(stage_err)?;
                self.validated |= stage_bit;

                let weak_module = Arc::downgrade(shader_module);
                let cache_key = CompiledStageCacheKey::new(
                    alloc::sync::Weak::as_ptr(&weak_module) as usize,
                    stage_bit,
                    entry_point.clone(),
                    hash_pipeline_constants(&desc.constants),
                    runtime_checks,
                );
                let cached = match self.device.get_cached_stage_module(&cache_key) {
                    Some(hit) => hit,
                    None => {
                        let hal_shader = hal::ShaderInput::Prism(hal::PrismShader {
                            module: Cow::Owned(module.into_owned()),
                            info: info.into_owned(),
                            debug_source: shader.debug_source.clone(),
                        });
                        let hal_desc = hal::ShaderModuleDescriptor {
                            label: hal_label(
                                Some(shader_module.label.as_str()).filter(|label| !label.is_empty()),
                                self.device.instance_flags,
                            ),
                            runtime_checks,
                        };
                        let raw = unsafe {
                            self.device
                                .raw()
                                .create_shader_module(&hal_desc, hal_shader)
                        }
                        .map_err(|error| match error {
                            hal::ShaderError::Device(error) => {
                                CreatePipelineError::Device(self.device.handle_hal_error(error))
                            }
                            hal::ShaderError::Compilation(message) => {
                                CreatePipelineError::Internal {
                                    stage: stage_bit,
                                    message,
                                }
                            }
                        })?;
                        let hal_mod = Arc::new(CachedHalModule::new(raw));
                        self.device.insert_cached_stage_module(
                            cache_key,
                            weak_module,
                            Arc::clone(&hal_mod),
                        );
                        hal_mod
                    }
                };

                Ok(CompiledStage {
                    module: StageModule::Cached(cached),
                    entry_point,
                    constants: Cow::Owned(Default::default()),
                    zero_initialize_workgroup_memory: desc.zero_initialize_workgroup_memory,
                })
            }
            ShaderModuleState::Passthrough { ref raw, .. } => {
                if let validation::BindingLayoutSource::Derived(_) = self.resources.layout {
                    return Err(CreatePipelineError::Implicit(
                        pipeline::ImplicitLayoutError::Passthrough(stage_bit),
                    ));
                }
                Ok(CompiledStage {
                    module: StageModule::Passthrough(&**raw),
                    entry_point,
                    constants: Cow::Borrowed(&desc.constants),
                    zero_initialize_workgroup_memory: desc.zero_initialize_workgroup_memory,
                })
            }
        }
    }
}

impl CompiledStage<'_> {
    pub fn to_hal(&self) -> hal::ProgrammableStage<'_, dyn hal::DynShaderModule> {
        let module = match self.module {
            StageModule::Cached(ref cached) => cached.raw().as_ref(),
            StageModule::Passthrough(raw) => raw,
        };
        hal::ProgrammableStage {
            module,
            entry_point: &self.entry_point,
            constants: &self.constants,
            zero_initialize_workgroup_memory: self.zero_initialize_workgroup_memory,
        }
    }
}
