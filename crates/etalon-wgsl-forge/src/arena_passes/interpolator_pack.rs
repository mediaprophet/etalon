//! Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.
//! Fragment interpolator pruning and scalar/vector `@location` packing planner.

use std::collections::{BTreeMap, BTreeSet};
use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PackedInterpolatorFormat {
    F16, Vec2F16, Vec4F16, Snorm10_10_10_2,
    UnchangedF32, UnchangedVec2F32, UnchangedVec3F32, UnchangedVec4F32, UnchangedInt,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PackedInterpolatorSlot {
    pub original_location: u32,
    pub packed_location: u32,
    pub component_offset: u32,
    pub component_count: u32,
    pub format: PackedInterpolatorFormat,
    pub member_name: Option<String>,
    pub original_bytes: u32,
    pub packed_bytes: u32,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct InterpolatorPackPlan {
    pub entry_point: String,
    pub original_scalar_count: u32,
    pub packed_scalar_count: u32,
    pub original_location_count: u32,
    pub packed_location_count: u32,
    pub pruned_locations: Vec<u32>,
    pub packed_slots: Vec<PackedInterpolatorSlot>,
    pub saved_bytes_per_vertex: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct InterpolatorPackOptions {
    pub allow_f16: bool,
    pub allow_snorm10_10_10_2: bool,
    pub preserve_full_precision_positions: bool,
}

impl Default for InterpolatorPackOptions {
    fn default() -> Self {
        Self { allow_f16: true, allow_snorm10_10_10_2: true, preserve_full_precision_positions: true }
    }
}

#[derive(Error, Debug, Clone, PartialEq, Eq)]
pub enum InterpolatorPackError {
    #[error("no fragment entry point found in module")]
    MissingFragmentEntryPoint,
    #[error("prism layouter error: {0}")]
    Layouter(String),
    #[error("unsupported interpolator type at @location({location}): {reason}")]
    InvalidLocationType { location: u32, reason: String },
}

fn align_up(value: u32, align: u32) -> u32 {
    if align <= 1 { return value; }
    let rem = value % align;
    if rem == 0 { value } else { value.saturating_add(align - rem) }
}

#[cfg(feature = "prism-validate")]
struct LiveInput {
    location: u32,
    member_name: Option<String>,
    interpolation: Option<prism::Interpolation>,
    sampling: Option<prism::Sampling>,
    scalar_kind: prism::ScalarKind,
    scalar_width: u8,
    components: u32,
}

#[cfg(feature = "prism-validate")]
fn visit_block_roots(block: &prism::Block, stack: &mut Vec<prism::Handle<prism::Expression>>) {
    for stmt in block.iter() {
        match stmt {
            prism::Statement::Block(b) => visit_block_roots(b, stack),
            prism::Statement::If { condition, accept, reject } => {
                stack.push(*condition); visit_block_roots(accept, stack); visit_block_roots(reject, stack);
            }
            prism::Statement::Switch { selector, cases } => {
                stack.push(*selector);
                for c in cases { visit_block_roots(&c.body, stack); }
            }
            prism::Statement::Loop { body, continuing, break_if } => {
                visit_block_roots(body, stack); visit_block_roots(continuing, stack);
                if let Some(b) = break_if { stack.push(*b); }
            }
            prism::Statement::Return { value: Some(v) } => stack.push(*v),
            prism::Statement::Store { pointer, value } => { stack.push(*pointer); stack.push(*value); }
            prism::Statement::ImageStore { image, coordinate, array_index, value } => {
                stack.extend([*image, *coordinate, *value]);
                if let Some(a) = array_index { stack.push(*a); }
            }
            prism::Statement::Atomic { pointer, fun, value, .. } => {
                stack.push(*pointer);
                if let prism::AtomicFunction::Exchange { compare: Some(cmp) } = fun { stack.push(*cmp); }
                stack.push(*value);
            }
            prism::Statement::ImageAtomic { image, coordinate, array_index, fun, value } => {
                stack.extend([*image, *coordinate, *value]);
                if let Some(a) = array_index { stack.push(*a); }
                if let prism::AtomicFunction::Exchange { compare: Some(cmp) } = fun { stack.push(*cmp); }
            }
            prism::Statement::WorkGroupUniformLoad { pointer, .. } => stack.push(*pointer),
            prism::Statement::Call { arguments, .. } | prism::Statement::DebugPrintf { arguments, .. } => {
                stack.extend(arguments.iter().copied());
            }
            prism::Statement::SubgroupBallot { predicate: Some(p), .. } => stack.push(*p),
            prism::Statement::SubgroupGather { mode, argument, .. } => {
                if let prism::GatherMode::Broadcast(h) | prism::GatherMode::Shuffle(h)
                | prism::GatherMode::ShuffleDown(h) | prism::GatherMode::ShuffleUp(h)
                | prism::GatherMode::ShuffleXor(h) | prism::GatherMode::QuadBroadcast(h) = mode {
                    stack.push(*h);
                }
                stack.push(*argument);
            }
            prism::Statement::SubgroupCollectiveOperation { argument, .. } => stack.push(*argument),
            prism::Statement::RayQuery { query, fun } => {
                stack.push(*query);
                match fun {
                    prism::RayQueryFunction::Initialize { acceleration_structure, descriptor } => {
                        stack.extend([*acceleration_structure, *descriptor]);
                    }
                    prism::RayQueryFunction::GenerateIntersection { hit_t } => stack.push(*hit_t),
                    _ => {}
                }
            }
            prism::Statement::CooperativeStore { target, data } => {
                stack.push(*target);
                stack.push(data.pointer);
                stack.push(data.stride);
            }
            prism::Statement::RayPipelineFunction(prism::RayPipelineFunction::TraceRay {
                acceleration_structure, descriptor, payload,
            }) => {
                stack.extend([*acceleration_structure, *descriptor, *payload]);
            }
            _ => {}
        }
    }
}

#[cfg(feature = "prism-validate")]
fn collect_used_arg_and_members(
    func: &prism::Function,
    used_args: &mut BTreeSet<u32>,
    used_members: &mut BTreeSet<(u32, usize)>,
) {
    let mut seen = vec![false; func.expressions.len()];
    let mut stack = Vec::new();
    visit_block_roots(&func.body, &mut stack);
    while let Some(h) = stack.pop() {
        if h.index() >= seen.len() || seen[h.index()] { continue; }
        seen[h.index()] = true;
        match &func.expressions[h] {
            prism::Expression::FunctionArgument(a) => { used_args.insert(*a); }
            prism::Expression::AccessIndex { base, index } => {
                if let prism::Expression::FunctionArgument(a) = func.expressions[*base] {
                    used_members.insert((a, *index as usize));
                } else { stack.push(*base); }
            }
            prism::Expression::Access { base, index } | prism::Expression::Binary { left: base, right: index, .. } => {
                stack.push(*base); stack.push(*index);
            }
            prism::Expression::Compose { components, .. } => stack.extend(components.iter().copied()),
            prism::Expression::Splat { value: x, .. }
            | prism::Expression::Swizzle { vector: x, .. }
            | prism::Expression::Load { pointer: x }
            | prism::Expression::Unary { expr: x, .. }
            | prism::Expression::Derivative { expr: x, .. }
            | prism::Expression::Relational { argument: x, .. }
            | prism::Expression::As { expr: x, .. }
            | prism::Expression::ArrayLength(x)
            | prism::Expression::RayQueryVertexPositions { query: x, .. }
            | prism::Expression::RayQueryGetIntersection { query: x, .. } => stack.push(*x),
            prism::Expression::Select { condition, accept, reject }
            | prism::Expression::CooperativeMultiplyAdd { a: condition, b: accept, c: reject } => {
                stack.extend([*condition, *accept, *reject]);
            }
            prism::Expression::CooperativeLoad { data, .. } => {
                stack.push(data.pointer); stack.push(data.stride);
            }
            prism::Expression::Math { arg, arg1, arg2, arg3, .. } => {
                stack.extend([Some(*arg), *arg1, *arg2, *arg3].into_iter().flatten());
            }
            prism::Expression::ImageQuery { image, query } => {
                stack.push(*image);
                match query {
                    prism::ImageQuery::Size { level: Some(l) } => stack.push(*l),
                    _ => {}
                }
            }
            prism::Expression::ImageSample { image, sampler, coordinate, array_index, depth_ref, level, .. } => {
                stack.extend([*image, *sampler, *coordinate]);
                stack.extend([*array_index, *depth_ref].into_iter().flatten());
                match level {
                    prism::SampleLevel::Exact(x) | prism::SampleLevel::Bias(x) => stack.push(*x),
                    prism::SampleLevel::Gradient { x, y } => stack.extend([*x, *y]),
                    _ => {}
                }
            }
            prism::Expression::ImageLoad { image, coordinate, array_index, sample, level } => {
                stack.extend([*image, *coordinate]);
                stack.extend([*array_index, *sample, *level].into_iter().flatten());
            }
            _ => {}
        }
    }
}

#[cfg(feature = "prism-validate")]
fn inspect_scalar_or_vec(ty: &prism::TypeInner, location: u32) -> Result<(prism::ScalarKind, u8, u32), InterpolatorPackError> {
    match ty {
        prism::TypeInner::Scalar(s) => Ok((s.kind, s.width, 1)),
        prism::TypeInner::Vector { size, scalar } => Ok((scalar.kind, scalar.width, *size as u32)),
        _ => Err(InterpolatorPackError::InvalidLocationType { location, reason: "expected scalar or vector fragment input".into() }),
    }
}

#[cfg(feature = "prism-validate")]
fn is_direction_like(name: Option<&str>) -> bool {
    name.is_some_and(|raw| {
        let l = raw.to_ascii_lowercase();
        l.contains("normal") || l.contains("tangent") || l.contains("dir")
    })
}

#[cfg(feature = "prism-validate")]
fn remap_function_args(
    func: &mut prism::Function,
    arg_remap: &BTreeMap<u32, u32>,
    member_remap: &BTreeMap<(u32, usize), u32>,
) {
    let mut old_arg_of_expr = BTreeMap::new();
    for (h, expr) in func.expressions.iter() {
        if let prism::Expression::FunctionArgument(a) = *expr { old_arg_of_expr.insert(h.index(), a); }
    }
    for (_, expr) in func.expressions.iter_mut() {
        if let prism::Expression::FunctionArgument(a) = expr {
            if let Some(&new_a) = arg_remap.get(a) { *a = new_a; }
        } else if let prism::Expression::AccessIndex { base, index } = expr {
            if let Some(&old_a) = old_arg_of_expr.get(&base.index()) {
                if let Some(&new_idx) = member_remap.get(&(old_a, *index as usize)) { *index = new_idx; }
            }
        }
    }
}

#[cfg(feature = "prism-validate")]
pub fn analyze_and_prune_interpolators(
    module: &mut prism::Module,
    options: InterpolatorPackOptions,
) -> Result<Vec<InterpolatorPackPlan>, InterpolatorPackError> {
    let mut layouter = prism::proc::Layouter::default();
    layouter.update(module.to_ctx()).map_err(|e| InterpolatorPackError::Layouter(e.to_string()))?;

    let frag_indices: Vec<usize> = module.entry_points.iter().enumerate()
        .filter(|(_, ep)| ep.stage == prism::ShaderStage::Fragment)
        .map(|(i, _)| i).collect();
    if frag_indices.is_empty() { return Err(InterpolatorPackError::MissingFragmentEntryPoint); }

    let mut plans = Vec::with_capacity(frag_indices.len());
    for ep_idx in frag_indices {
        let (ep_name, live, pruned, orig_scalars, orig_locs, arg_remap, member_remap, new_structs) = {
            let ep = &module.entry_points[ep_idx];
            let (mut used_args, mut used_members) = (BTreeSet::new(), BTreeSet::new());
            collect_used_arg_and_members(&ep.function, &mut used_args, &mut used_members);
            let (mut live, mut pruned, mut orig_s, mut orig_l) = (Vec::new(), Vec::new(), 0u32, 0u32);
            let (mut arg_remap, mut member_remap, mut new_structs) = (BTreeMap::new(), BTreeMap::new(), Vec::new());
            let mut next_arg = 0u32;
            for (ai, arg) in ep.function.arguments.iter().enumerate() {
                let au = ai as u32;
                let whole = used_args.contains(&au);
                if let Some(prism::Binding::Location { location, interpolation, sampling, .. }) = arg.binding {
                    let (kind, width, comps) = inspect_scalar_or_vec(&module.types[arg.ty].inner, location)?;
                    orig_s += comps; orig_l += 1;
                    if whole {
                        arg_remap.insert(au, next_arg); next_arg += 1;
                        live.push(LiveInput { location, member_name: arg.name.clone(), interpolation, sampling, scalar_kind: kind, scalar_width: width, components: comps });
                    } else { pruned.push(location); }
                    continue;
                }
                if let prism::TypeInner::Struct { members, .. } = &module.types[arg.ty].inner {
                    let (mut kept, mut offset, mut max_align) = (Vec::new(), 0u32, 1u32);
                    for (mi, m) in members.iter().enumerate() {
                        let used = whole || used_members.contains(&(au, mi));
                        let m_layout = layouter[m.ty];
                        let m_align = (m_layout.alignment * 1u32).max(1);
                        let m_size = m_layout.size;
                        if let Some(prism::Binding::Location { location, interpolation, sampling, .. }) = m.binding {
                            let (kind, width, comps) = inspect_scalar_or_vec(&module.types[m.ty].inner, location)?;
                            orig_s += comps; orig_l += 1;
                            if used {
                                member_remap.insert((au, mi), kept.len() as u32);
                                offset = align_up(offset, m_align);
                                let mut c = m.clone(); c.offset = offset; offset = offset.saturating_add(m_size);
                                max_align = max_align.max(m_align);
                                kept.push(c);
                                live.push(LiveInput { location, member_name: m.name.clone(), interpolation, sampling, scalar_kind: kind, scalar_width: width, components: comps });
                            } else { pruned.push(location); }
                        } else {
                            member_remap.insert((au, mi), kept.len() as u32);
                            offset = align_up(offset, m_align);
                            let mut c = m.clone(); c.offset = offset; offset = offset.saturating_add(m_size);
                            max_align = max_align.max(m_align);
                            kept.push(c);
                        }
                    }
                    if !kept.is_empty() {
                        arg_remap.insert(au, next_arg); next_arg += 1;
                        if kept.len() < members.len() {
                            new_structs.push((au, prism::Type {
                                name: module.types[arg.ty].name.as_ref().map(|n| format!("{n}_pruned_{ep_idx}")),
                                inner: prism::TypeInner::Struct { members: kept, span: align_up(offset, max_align) },
                            }));
                        }
                    }
                } else { arg_remap.insert(au, next_arg); next_arg += 1; }
            }
            (ep.name.clone(), live, pruned, orig_s, orig_l, arg_remap, member_remap, new_structs)
        };
        let mut inserted = BTreeMap::new();
        for (old_a, ty) in new_structs { inserted.insert(old_a, module.types.insert(ty, prism::Span::UNDEFINED)); }
        if !pruned.is_empty() {
            let ep = &mut module.entry_points[ep_idx];
            let mut new_args = Vec::with_capacity(arg_remap.len());
            for (old_i, mut arg) in std::mem::take(&mut ep.function.arguments).into_iter().enumerate() {
                let old_u = old_i as u32;
                if arg_remap.contains_key(&old_u) {
                    if let Some(&ty) = inserted.get(&old_u) { arg.ty = ty; }
                    new_args.push(arg);
                }
            }
            ep.function.arguments = new_args;
            remap_function_args(&mut ep.function, &arg_remap, &member_remap);
        }
        let (packed_slots, next_loc, orig_bytes, packed_bytes, packed_scalars) = pack_live_inputs(&live, options);
        plans.push(InterpolatorPackPlan {
            entry_point: ep_name, original_scalar_count: orig_scalars, packed_scalar_count: packed_scalars,
            original_location_count: orig_locs, packed_location_count: next_loc, pruned_locations: pruned,
            packed_slots, saved_bytes_per_vertex: orig_bytes.saturating_sub(packed_bytes),
        });
    }
    Ok(plans)
}

#[cfg(feature = "prism-validate")]
fn pack_live_inputs(live: &[LiveInput], options: InterpolatorPackOptions) -> (Vec<PackedInterpolatorSlot>, u32, u32, u32, u32) {
    let mut slots: Vec<PackedInterpolatorSlot> = Vec::new();
    let (mut next_loc, mut orig_b, mut pack_b, mut pack_s) = (0u32, 0u32, 0u32, 0u32);
    let mut open_f16: Option<(usize, u32, Option<prism::Interpolation>, Option<prism::Sampling>)> = None;
    for inp in live {
        let ob = inp.components * u32::from(inp.scalar_width);
        orig_b += ob;
        let is_f32 = inp.scalar_kind == prism::ScalarKind::Float && inp.scalar_width == 4;
        let is_flat = inp.interpolation == Some(prism::Interpolation::Flat);
        let is_pos = options.preserve_full_precision_positions
            && inp.member_name.as_deref().is_some_and(|n| n.to_ascii_lowercase().contains("pos"));
        if is_f32 && !is_flat && !is_pos && options.allow_snorm10_10_10_2 && matches!(inp.components, 3 | 4) && is_direction_like(inp.member_name.as_deref()) {
            let loc = next_loc; next_loc += 1; pack_b += 4; pack_s += 1;
            slots.push(PackedInterpolatorSlot { original_location: inp.location, packed_location: loc, component_offset: 0, component_count: inp.components, format: PackedInterpolatorFormat::Snorm10_10_10_2, member_name: inp.member_name.clone(), original_bytes: ob, packed_bytes: 4 });
        } else if is_f32 && !is_flat && !is_pos && options.allow_f16 {
            match inp.components {
                1 => {
                    if let Some((prev_idx, loc, interp, samp)) = open_f16 {
                        if interp == inp.interpolation && samp == inp.sampling {
                            slots[prev_idx].format = PackedInterpolatorFormat::Vec2F16;
                            pack_b += 2; pack_s += 1; open_f16 = None;
                            slots.push(PackedInterpolatorSlot { original_location: inp.location, packed_location: loc, component_offset: 1, component_count: 1, format: PackedInterpolatorFormat::Vec2F16, member_name: inp.member_name.clone(), original_bytes: ob, packed_bytes: 2 });
                            continue;
                        }
                    }
                    let loc = next_loc; next_loc += 1; pack_b += 2; pack_s += 1;
                    let idx = slots.len();
                    open_f16 = Some((idx, loc, inp.interpolation, inp.sampling));
                    slots.push(PackedInterpolatorSlot { original_location: inp.location, packed_location: loc, component_offset: 0, component_count: 1, format: PackedInterpolatorFormat::F16, member_name: inp.member_name.clone(), original_bytes: ob, packed_bytes: 2 });
                }
                2 => {
                    let loc = next_loc; next_loc += 1; pack_b += 4; pack_s += 1;
                    slots.push(PackedInterpolatorSlot { original_location: inp.location, packed_location: loc, component_offset: 0, component_count: 2, format: PackedInterpolatorFormat::Vec2F16, member_name: inp.member_name.clone(), original_bytes: ob, packed_bytes: 4 });
                }
                _ => {
                    let loc = next_loc; next_loc += 1; pack_b += 8; pack_s += 2;
                    slots.push(PackedInterpolatorSlot { original_location: inp.location, packed_location: loc, component_offset: 0, component_count: inp.components, format: PackedInterpolatorFormat::Vec4F16, member_name: inp.member_name.clone(), original_bytes: ob, packed_bytes: 8 });
                }
            }
        } else {
            let loc = next_loc; next_loc += 1;
            let format = match (inp.scalar_kind, inp.components) {
                (prism::ScalarKind::Float, 1) => PackedInterpolatorFormat::UnchangedF32,
                (prism::ScalarKind::Float, 2) => PackedInterpolatorFormat::UnchangedVec2F32,
                (prism::ScalarKind::Float, 3) => PackedInterpolatorFormat::UnchangedVec3F32,
                (prism::ScalarKind::Float, _) => PackedInterpolatorFormat::UnchangedVec4F32,
                _ => PackedInterpolatorFormat::UnchangedInt,
            };
            pack_b += ob; pack_s += inp.components;
            slots.push(PackedInterpolatorSlot { original_location: inp.location, packed_location: loc, component_offset: 0, component_count: inp.components, format, member_name: inp.member_name.clone(), original_bytes: ob, packed_bytes: ob });
        }
    }
    (slots, next_loc, orig_b, pack_b, pack_s)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "prism-validate")]
    #[test]
    fn prunes_unused_and_packs_f16_and_snorm_consistently() {
        let src = r#"
            struct FragIn {
                @builtin(position) pos: vec4<f32>,
                @location(0) normal: vec3<f32>,
                @location(1) rough: f32,
                @location(2) metal: f32,
                @location(3) unused_extra: vec4<f32>,
            }
            @fragment
            fn fs_main(in: FragIn) -> @location(0) vec4<f32> {
                return vec4<f32>(in.normal * in.rough + vec3<f32>(in.metal) + in.pos.xyz, 1.0);
            }
        "#;
        let mut module = prism::front::wgsl::parse_str(src).unwrap();
        let plans = analyze_and_prune_interpolators(&mut module, InterpolatorPackOptions::default()).unwrap();
        assert_eq!(plans[0].pruned_locations, vec![3]);
        let pair: Vec<_> = plans[0].packed_slots.iter().filter(|s| s.original_location == 1 || s.original_location == 2).collect();
        assert_eq!(pair.len(), 2);
        assert_eq!(pair[0].packed_location, pair[1].packed_location);
        assert_eq!(pair[0].format, PackedInterpolatorFormat::Vec2F16);
        assert_eq!(pair[1].format, PackedInterpolatorFormat::Vec2F16);
        assert!(plans[0].saved_bytes_per_vertex > 0);
        prism::valid::Validator::new(prism::valid::ValidationFlags::all(), prism::valid::Capabilities::all()).validate(&module).unwrap();
    }

    #[cfg(feature = "prism-validate")]
    #[test]
    fn subgroup_gather_mode_operand_keeps_interpolator_live() {
        let mut module = prism::Module::default();
        let f32_ty = module.types.insert(prism::Type { name: None, inner: prism::TypeInner::Scalar(prism::Scalar::F32) }, prism::Span::UNDEFINED);
        let u32_ty = module.types.insert(prism::Type { name: None, inner: prism::TypeInner::Scalar(prism::Scalar::U32) }, prism::Span::UNDEFINED);
        let vec4_ty = module.types.insert(prism::Type { name: None, inner: prism::TypeInner::Vector { size: prism::VectorSize::Quad, scalar: prism::Scalar::F32 } }, prism::Span::UNDEFINED);
        let mut func = prism::Function {
            name: Some("fs_main".into()),
            arguments: vec![
                prism::FunctionArgument { name: Some("val".into()), ty: f32_ty, binding: Some(prism::Binding::Location { location: 0, interpolation: Some(prism::Interpolation::Perspective), sampling: None, blend_src: None, per_primitive: false }) },
                prism::FunctionArgument { name: Some("lane".into()), ty: u32_ty, binding: Some(prism::Binding::Location { location: 1, interpolation: Some(prism::Interpolation::Flat), sampling: None, blend_src: None, per_primitive: false }) },
            ],
            result: Some(prism::FunctionResult { ty: vec4_ty, binding: Some(prism::Binding::Location { location: 0, interpolation: None, sampling: None, blend_src: None, per_primitive: false }) }),
            ..Default::default()
        };
        let val_e = func.expressions.append(prism::Expression::FunctionArgument(0), prism::Span::UNDEFINED);
        let lane_e = func.expressions.append(prism::Expression::FunctionArgument(1), prism::Span::UNDEFINED);
        let res_e = func.expressions.append(prism::Expression::SubgroupOperationResult { ty: f32_ty }, prism::Span::UNDEFINED);
        let out_e = func.expressions.append(prism::Expression::Splat { size: prism::VectorSize::Quad, value: res_e }, prism::Span::UNDEFINED);
        func.body.push(prism::Statement::SubgroupGather { mode: prism::GatherMode::Shuffle(lane_e), argument: val_e, result: res_e }, prism::Span::UNDEFINED);
        func.body.push(prism::Statement::Emit(prism::Range::new_from_bounds(out_e, out_e)), prism::Span::UNDEFINED);
        func.body.push(prism::Statement::Return { value: Some(out_e) }, prism::Span::UNDEFINED);
        module.entry_points.push(prism::EntryPoint {
            name: "fs_main".into(), stage: prism::ShaderStage::Fragment, function: func,
            workgroup_size: [0; 3], workgroup_size_overrides: None, early_depth_test: None,
            mesh_info: None, task_payload: None, incoming_ray_payload: None,
        });
        let plans = analyze_and_prune_interpolators(&mut module, InterpolatorPackOptions::default()).unwrap();
        assert!(plans[0].pruned_locations.is_empty());
    }

    #[cfg(feature = "prism-validate")]
    #[test]
    fn atomic_compare_exchange_operand_keeps_interpolator_live() {
        let mut module = prism::Module::default();
        let u32_ty = module.types.insert(prism::Type { name: None, inner: prism::TypeInner::Scalar(prism::Scalar::U32) }, prism::Span::UNDEFINED);
        let at_ty = module.types.insert(prism::Type { name: None, inner: prism::TypeInner::Atomic(prism::Scalar::U32) }, prism::Span::UNDEFINED);
        let gv = module.global_variables.append(prism::GlobalVariable { name: Some("cell".into()), space: prism::AddressSpace::Storage { access: prism::StorageAccess::LOAD | prism::StorageAccess::STORE }, binding: Some(prism::ResourceBinding { group: 0, binding: 0 }), ty: at_ty, init: None, memory_decorations: prism::MemoryDecorations::empty() }, prism::Span::UNDEFINED);
        let mut func = prism::Function { name: Some("fs_main".into()), arguments: vec![prism::FunctionArgument { name: Some("expected".into()), ty: u32_ty, binding: Some(prism::Binding::Location { location: 0, interpolation: Some(prism::Interpolation::Flat), sampling: None, blend_src: None, per_primitive: false }) }], ..Default::default() };
        let ptr_e = func.expressions.append(prism::Expression::GlobalVariable(gv), prism::Span::UNDEFINED);
        let cmp_e = func.expressions.append(prism::Expression::FunctionArgument(0), prism::Span::UNDEFINED);
        let val_e = func.expressions.append(prism::Expression::Literal(prism::Literal::U32(1)), prism::Span::UNDEFINED);
        func.body.push(prism::Statement::Atomic { pointer: ptr_e, fun: prism::AtomicFunction::Exchange { compare: Some(cmp_e) }, value: val_e, result: None }, prism::Span::UNDEFINED);
        module.entry_points.push(prism::EntryPoint { name: "fs_main".into(), stage: prism::ShaderStage::Fragment, function: func, workgroup_size: [0; 3], workgroup_size_overrides: None, early_depth_test: None, mesh_info: None, task_payload: None, incoming_ray_payload: None });
        assert!(analyze_and_prune_interpolators(&mut module, InterpolatorPackOptions::default()).unwrap()[0].pruned_locations.is_empty());
    }
}
