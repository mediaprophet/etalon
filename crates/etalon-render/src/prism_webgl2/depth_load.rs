//! WebGL2 ES 3.00 lowering for non-comparison `textureLoad` from `texture_depth_2d`.
//!
//! `prism`'s GLSL writer rejects `ImageLoad` on `ImageClass::Depth`, whereas
//! `froxel_composite.wgsl` only reads exact texels via `textureLoad` and never
//! samples/compares the depth texture. This pass rewrites such depth globals in
//! a cloned `prism::Module` (leaving `prism` untouched) to float-sampled images
//! and extracts `.x` via `Expression::AccessIndex { index: 0 }` immediately
//! after each `ImageLoad`.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};

use prism::{
    Block, Expression, Function, GatherMode, GlobalVariable, Handle, ImageClass, Module, Range,
    RayQueryFunction, SampleLevel, ScalarKind, Statement, Type, TypeInner,
};

pub(super) fn lower_depth_texture_loads<'a>(module: &'a Module) -> Cow<'a, Module> {
    let candidates = find_depth_load_only_globals(module);
    if candidates.is_empty() {
        return Cow::Borrowed(module);
    }

    let mut cloned = module.clone();
    for gv in &candidates {
        let Some((dim, arrayed)) = depth_image_shape(&cloned, *gv) else {
            continue;
        };
        let sampled_ty = cloned.types.insert(
            Type {
                name: None,
                inner: TypeInner::Image {
                    dim,
                    arrayed,
                    class: ImageClass::Sampled {
                        kind: ScalarKind::Float,
                        multi: false,
                    },
                },
            },
            prism::Span::UNDEFINED,
        );
        cloned.global_variables[*gv].ty = sampled_ty;
    }

    for (_, func) in cloned.functions.iter_mut() {
        rewrite_function_depth_loads(func, &candidates);
    }
    for ep in &mut cloned.entry_points {
        rewrite_function_depth_loads(&mut ep.function, &candidates);
    }

    Cow::Owned(cloned)
}

fn depth_image_shape(
    module: &Module,
    gv: Handle<GlobalVariable>,
) -> Option<(prism::ImageDimension, bool)> {
    match module.types[module.global_variables[gv].ty].inner {
        TypeInner::Image {
            dim,
            arrayed,
            class: ImageClass::Depth { multi: false },
        } => Some((dim, arrayed)),
        _ => None,
    }
}

fn find_depth_load_only_globals(module: &Module) -> BTreeSet<Handle<GlobalVariable>> {
    let depth_globals: BTreeSet<Handle<GlobalVariable>> = module
        .global_variables
        .iter()
        .filter_map(|(h, _)| depth_image_shape(module, h).map(|_| h))
        .collect();
    if depth_globals.is_empty() {
        return BTreeSet::new();
    }

    let mut loaded = BTreeSet::new();
    let mut sampled = BTreeSet::new();
    let scan = |func: &Function, loaded: &mut BTreeSet<_>, sampled: &mut BTreeSet<_>| {
        for (_, expr) in func.expressions.iter() {
            match *expr {
                Expression::ImageLoad { image, .. } => {
                    if let Expression::GlobalVariable(gv) = func.expressions[image] {
                        if depth_globals.contains(&gv) {
                            loaded.insert(gv);
                        }
                    }
                }
                Expression::ImageSample { image, .. } => {
                    if let Expression::GlobalVariable(gv) = func.expressions[image] {
                        if depth_globals.contains(&gv) {
                            sampled.insert(gv);
                        }
                    }
                }
                _ => {}
            }
        }
    };

    for (_, func) in module.functions.iter() {
        scan(func, &mut loaded, &mut sampled);
    }
    for ep in &module.entry_points {
        scan(&ep.function, &mut loaded, &mut sampled);
    }

    loaded.difference(&sampled).copied().collect()
}

fn rewrite_function_depth_loads(func: &mut Function, globals: &BTreeSet<Handle<GlobalVariable>>) {
    let load_set: BTreeSet<Handle<Expression>> = func
        .expressions
        .iter()
        .filter_map(|(h, expr)| match *expr {
            Expression::ImageLoad { image, .. } => match func.expressions[image] {
                Expression::GlobalVariable(gv) if globals.contains(&gv) => Some(h),
                _ => None,
            },
            _ => None,
        })
        .collect();
    if load_set.is_empty() {
        return;
    }

    // Rebuild the expression arena so each `.x` AccessIndex sits immediately after its
    // ImageLoad handle, preserving strict ascending handle order for prism::valid::Validator.
    let old_arena = std::mem::take(&mut func.expressions);
    let mut old_to_use = BTreeMap::new();
    let mut old_to_raw = BTreeMap::new();
    for (old_h, expr) in old_arena.iter() {
        let span = old_arena.get_span(old_h);
        let mut new_expr = expr.clone();
        replace_expr_refs(&mut new_expr, &old_to_use);
        let new_h = func.expressions.append(new_expr, span);
        old_to_raw.insert(old_h, new_h);
        if load_set.contains(&old_h) {
            let extract_h = func.expressions.append(
                Expression::AccessIndex {
                    base: new_h,
                    index: 0,
                },
                span,
            );
            old_to_use.insert(old_h, extract_h);
        } else {
            old_to_use.insert(old_h, new_h);
        }
    }

    let mut body = std::mem::take(&mut func.body);
    rewrite_block(&mut body, &old_to_use, &old_to_raw);
    func.body = body;
}

fn remap_handle(
    h: &mut Handle<Expression>,
    remap: &BTreeMap<Handle<Expression>, Handle<Expression>>,
) {
    if let Some(&next) = remap.get(h) {
        *h = next;
    }
}

fn replace_expr_refs(
    expr: &mut Expression,
    remap: &BTreeMap<Handle<Expression>, Handle<Expression>>,
) {
    match expr {
        Expression::Compose { components, .. } => {
            for c in components.iter_mut() {
                remap_handle(c, remap);
            }
        }
        Expression::Access { base, index } => {
            remap_handle(base, remap);
            remap_handle(index, remap);
        }
        Expression::AccessIndex { base, .. }
        | Expression::Swizzle { vector: base, .. }
        | Expression::Splat { value: base, .. }
        | Expression::Load { pointer: base }
        | Expression::Unary { expr: base, .. }
        | Expression::Derivative { expr: base, .. }
        | Expression::Relational { argument: base, .. }
        | Expression::As { expr: base, .. }
        | Expression::ArrayLength(base)
        | Expression::RayQueryGetIntersection { query: base, .. }
        | Expression::RayQueryVertexPositions { query: base, .. } => {
            remap_handle(base, remap);
        }
        Expression::Binary { left, right, .. } => {
            remap_handle(left, remap);
            remap_handle(right, remap);
        }
        Expression::Select {
            condition,
            accept,
            reject,
        } => {
            remap_handle(condition, remap);
            remap_handle(accept, remap);
            remap_handle(reject, remap);
        }
        Expression::ImageSample {
            image,
            sampler,
            coordinate,
            array_index,
            offset,
            level,
            depth_ref,
            ..
        } => {
            remap_handle(image, remap);
            remap_handle(sampler, remap);
            remap_handle(coordinate, remap);
            if let Some(e) = array_index.as_mut() {
                remap_handle(e, remap);
            }
            if let Some(e) = offset.as_mut() {
                remap_handle(e, remap);
            }
            match level {
                SampleLevel::Exact(e) | SampleLevel::Bias(e) => remap_handle(e, remap),
                SampleLevel::Gradient { x, y } => {
                    remap_handle(x, remap);
                    remap_handle(y, remap);
                }
                SampleLevel::Auto | SampleLevel::Zero => {}
            }
            if let Some(e) = depth_ref.as_mut() {
                remap_handle(e, remap);
            }
        }
        Expression::ImageLoad {
            image,
            coordinate,
            array_index,
            sample,
            level,
        } => {
            remap_handle(image, remap);
            remap_handle(coordinate, remap);
            if let Some(e) = array_index.as_mut() {
                remap_handle(e, remap);
            }
            if let Some(e) = sample.as_mut() {
                remap_handle(e, remap);
            }
            if let Some(e) = level.as_mut() {
                remap_handle(e, remap);
            }
        }
        Expression::ImageQuery { image, query } => {
            remap_handle(image, remap);
            if let prism::ImageQuery::Size { level: Some(e) } = query {
                remap_handle(e, remap);
            }
        }
        Expression::Math {
            arg,
            arg1,
            arg2,
            arg3,
            ..
        } => {
            remap_handle(arg, remap);
            if let Some(e) = arg1.as_mut() {
                remap_handle(e, remap);
            }
            if let Some(e) = arg2.as_mut() {
                remap_handle(e, remap);
            }
            if let Some(e) = arg3.as_mut() {
                remap_handle(e, remap);
            }
        }
        Expression::CooperativeLoad { data, .. } => {
            remap_handle(&mut data.pointer, remap);
            remap_handle(&mut data.stride, remap);
        }
        Expression::CooperativeMultiplyAdd { a, b, c } => {
            remap_handle(a, remap);
            remap_handle(b, remap);
            remap_handle(c, remap);
        }
        Expression::Literal(_)
        | Expression::Constant(_)
        | Expression::Override(_)
        | Expression::ZeroValue(_)
        | Expression::FunctionArgument(_)
        | Expression::GlobalVariable(_)
        | Expression::LocalVariable(_)
        | Expression::CallResult(_)
        | Expression::AtomicResult { .. }
        | Expression::WorkGroupUniformLoadResult { .. }
        | Expression::RayQueryProceedResult
        | Expression::SubgroupBallotResult
        | Expression::SubgroupOperationResult { .. } => {}
    }
}

fn remap_emit_range(
    range: Range<Expression>,
    old_to_raw: &BTreeMap<Handle<Expression>, Handle<Expression>>,
    old_to_use: &BTreeMap<Handle<Expression>, Handle<Expression>>,
) -> Option<Range<Expression>> {
    let mut first = None;
    let mut last = None;
    for old_h in range {
        let lo = old_to_raw[&old_h];
        let hi = old_to_use[&old_h];
        if first.is_none() {
            first = Some(lo);
        }
        last = Some(hi);
    }
    match (first, last) {
        (Some(s), Some(e)) => Some(Range::new_from_bounds(s, e)),
        _ => None,
    }
}

fn rewrite_block(
    block: &mut Block,
    remap: &BTreeMap<Handle<Expression>, Handle<Expression>>,
    old_to_raw: &BTreeMap<Handle<Expression>, Handle<Expression>>,
) {
    let old = std::mem::take(block);
    for (stmt, span) in old.span_into_iter() {
        match stmt {
            Statement::Emit(range) => {
                if let Some(new_range) = remap_emit_range(range, old_to_raw, remap) {
                    block.push(Statement::Emit(new_range), span);
                }
            }
            Statement::Block(mut inner) => {
                rewrite_block(&mut inner, remap, old_to_raw);
                block.push(Statement::Block(inner), span);
            }
            Statement::If {
                mut condition,
                mut accept,
                mut reject,
            } => {
                remap_handle(&mut condition, remap);
                rewrite_block(&mut accept, remap, old_to_raw);
                rewrite_block(&mut reject, remap, old_to_raw);
                block.push(
                    Statement::If {
                        condition,
                        accept,
                        reject,
                    },
                    span,
                );
            }
            Statement::Switch {
                mut selector,
                mut cases,
            } => {
                remap_handle(&mut selector, remap);
                for case in &mut cases {
                    rewrite_block(&mut case.body, remap, old_to_raw);
                }
                block.push(Statement::Switch { selector, cases }, span);
            }
            Statement::Loop {
                mut body,
                mut continuing,
                mut break_if,
            } => {
                rewrite_block(&mut body, remap, old_to_raw);
                rewrite_block(&mut continuing, remap, old_to_raw);
                if let Some(e) = break_if.as_mut() {
                    remap_handle(e, remap);
                }
                block.push(
                    Statement::Loop {
                        body,
                        continuing,
                        break_if,
                    },
                    span,
                );
            }
            Statement::Return { mut value } => {
                if let Some(e) = value.as_mut() {
                    remap_handle(e, remap);
                }
                block.push(Statement::Return { value }, span);
            }
            Statement::Store {
                mut pointer,
                mut value,
            } => {
                remap_handle(&mut pointer, remap);
                remap_handle(&mut value, remap);
                block.push(Statement::Store { pointer, value }, span);
            }
            Statement::ImageStore {
                mut image,
                mut coordinate,
                mut array_index,
                mut value,
            } => {
                remap_handle(&mut image, remap);
                remap_handle(&mut coordinate, remap);
                if let Some(e) = array_index.as_mut() {
                    remap_handle(e, remap);
                }
                remap_handle(&mut value, remap);
                block.push(
                    Statement::ImageStore {
                        image,
                        coordinate,
                        array_index,
                        value,
                    },
                    span,
                );
            }
            Statement::Atomic {
                mut pointer,
                fun,
                mut value,
                result,
            } => {
                remap_handle(&mut pointer, remap);
                remap_handle(&mut value, remap);
                block.push(
                    Statement::Atomic {
                        pointer,
                        fun,
                        value,
                        result,
                    },
                    span,
                );
            }
            Statement::ImageAtomic {
                mut image,
                mut coordinate,
                mut array_index,
                fun,
                mut value,
            } => {
                remap_handle(&mut image, remap);
                remap_handle(&mut coordinate, remap);
                if let Some(e) = array_index.as_mut() {
                    remap_handle(e, remap);
                }
                remap_handle(&mut value, remap);
                block.push(
                    Statement::ImageAtomic {
                        image,
                        coordinate,
                        array_index,
                        fun,
                        value,
                    },
                    span,
                );
            }
            Statement::WorkGroupUniformLoad {
                mut pointer,
                result,
            } => {
                remap_handle(&mut pointer, remap);
                block.push(Statement::WorkGroupUniformLoad { pointer, result }, span);
            }
            Statement::Call {
                function,
                mut arguments,
                result,
            } => {
                for a in &mut arguments {
                    remap_handle(a, remap);
                }
                block.push(
                    Statement::Call {
                        function,
                        arguments,
                        result,
                    },
                    span,
                );
            }
            Statement::RayQuery { mut query, mut fun } => {
                remap_handle(&mut query, remap);
                if let RayQueryFunction::Initialize {
                    acceleration_structure,
                    descriptor,
                } = &mut fun
                {
                    remap_handle(acceleration_structure, remap);
                    remap_handle(descriptor, remap);
                }
                block.push(Statement::RayQuery { query, fun }, span);
            }
            Statement::SubgroupBallot {
                result,
                mut predicate,
            } => {
                if let Some(e) = predicate.as_mut() {
                    remap_handle(e, remap);
                }
                block.push(Statement::SubgroupBallot { result, predicate }, span);
            }
            Statement::SubgroupGather {
                mut mode,
                mut argument,
                result,
            } => {
                remap_handle(&mut argument, remap);
                match &mut mode {
                    GatherMode::Broadcast(idx) | GatherMode::Shuffle(idx) => {
                        remap_handle(idx, remap);
                    }
                    GatherMode::ShuffleDown(d)
                    | GatherMode::ShuffleUp(d)
                    | GatherMode::ShuffleXor(d) => {
                        remap_handle(d, remap);
                    }
                    GatherMode::BroadcastFirst
                    | GatherMode::QuadBroadcast(_)
                    | GatherMode::QuadSwap(_) => {}
                }
                block.push(
                    Statement::SubgroupGather {
                        mode,
                        argument,
                        result,
                    },
                    span,
                );
            }
            Statement::SubgroupCollectiveOperation {
                op,
                collective_op,
                mut argument,
                result,
            } => {
                remap_handle(&mut argument, remap);
                block.push(
                    Statement::SubgroupCollectiveOperation {
                        op,
                        collective_op,
                        argument,
                        result,
                    },
                    span,
                );
            }
            Statement::CooperativeStore {
                mut target,
                mut data,
            } => {
                remap_handle(&mut target, remap);
                remap_handle(&mut data.pointer, remap);
                remap_handle(&mut data.stride, remap);
                block.push(Statement::CooperativeStore { target, data }, span);
            }
            other => block.push(other, span),
        }
    }
}
