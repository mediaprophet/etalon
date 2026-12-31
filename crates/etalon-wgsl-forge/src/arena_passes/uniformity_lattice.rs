//! Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.
//! CFG uniformity lattice (`Uniform < SubgroupUniform < Varying`) and auto-lowering of
//! non-uniform implicit-derivative `textureSample()` calls.

use std::collections::{BTreeMap, BTreeSet};
use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UniformityLevel { Uniform, SubgroupUniform, Varying }

impl UniformityLevel {
    pub const fn join(self, other: Self) -> Self {
        match (self, other) {
            (Self::Varying, _) | (_, Self::Varying) => Self::Varying,
            (Self::SubgroupUniform, _) | (_, Self::SubgroupUniform) => Self::SubgroupUniform,
            (Self::Uniform, Self::Uniform) => Self::Uniform,
        }
    }
    pub const fn is_uniform(self) -> bool { matches!(self, Self::Uniform) }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UniformityStrategy { #[default] HoistDerivativesToSampleGrad, ExplicitSampleLevelZero }

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UniformityTransformKind {
    HoistedGrad { function_index: usize, sample_expr: usize, coord_expr: usize, dpdx_expr: usize, dpdy_expr: usize },
    ExplicitLevelZero { function_index: usize, sample_expr: usize },
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct UniformityReport {
    pub entry_points_analyzed: usize,
    pub divergent_branch_count: usize,
    pub rewritten_samples: Vec<UniformityTransformKind>,
    pub expression_levels: BTreeMap<(usize, usize), UniformityLevel>,
}

#[derive(Error, Debug, Clone, PartialEq, Eq)]
pub enum UniformityError {
    #[error("non-uniform implicit textureSample remains in function {function_index} expr {expr_index}")]
    RemainingNonUniformSample { function_index: usize, expr_index: usize },
}

#[cfg(feature = "prism-validate")]
type ExprH = prism::Handle<prism::Expression>;

#[cfg(feature = "prism-validate")]
fn builtin_uniformity(b: prism::BuiltIn) -> UniformityLevel {
    match b {
        prism::BuiltIn::WorkGroupId | prism::BuiltIn::NumWorkGroups => UniformityLevel::Uniform,
        prism::BuiltIn::SubgroupSize | prism::BuiltIn::NumSubgroups => UniformityLevel::SubgroupUniform,
        _ => UniformityLevel::Varying,
    }
}

#[cfg(feature = "prism-validate")]
fn arg_uniformity(module: &prism::Module, arg: &prism::FunctionArgument) -> UniformityLevel {
    match arg.binding {
        Some(prism::Binding::BuiltIn(b)) => builtin_uniformity(b),
        Some(prism::Binding::Location { .. }) => UniformityLevel::Varying,
        None => (arg.ty.index() < module.types.len()).then(|| &module.types[arg.ty]).and_then(|t| match &t.inner {
            prism::TypeInner::Struct { members, .. } => Some(members.iter().fold(UniformityLevel::Uniform, |acc, m| {
                acc.join(match m.binding { Some(prism::Binding::BuiltIn(b)) => builtin_uniformity(b), _ => UniformityLevel::Varying })
            })),
            _ => None,
        }).unwrap_or(UniformityLevel::Varying),
    }
}

#[cfg(feature = "prism-validate")]
fn expr_level(module: &prism::Module, func: &prism::Function, levels: &[UniformityLevel], locals: &[UniformityLevel], h: ExprH) -> UniformityLevel {
    let get = |x: ExprH| levels.get(x.index()).copied().unwrap_or(UniformityLevel::Varying);
    match &func.expressions[h] {
        prism::Expression::Literal(_) | prism::Expression::Constant(_) | prism::Expression::Override(_)
        | prism::Expression::ZeroValue(_) | prism::Expression::WorkGroupUniformLoadResult { .. } => UniformityLevel::Uniform,
        prism::Expression::SubgroupBallotResult | prism::Expression::SubgroupOperationResult { .. } => UniformityLevel::SubgroupUniform,
        prism::Expression::FunctionArgument(i) => func.arguments.get(*i as usize).map_or(UniformityLevel::Varying, |a| arg_uniformity(module, a)),
        prism::Expression::GlobalVariable(gv) => match module.global_variables[*gv].space {
            prism::AddressSpace::Uniform | prism::AddressSpace::Handle | prism::AddressSpace::Immediate => UniformityLevel::Uniform,
            prism::AddressSpace::WorkGroup => UniformityLevel::SubgroupUniform,
            prism::AddressSpace::Private | prism::AddressSpace::Storage { .. } | prism::AddressSpace::Function
            | prism::AddressSpace::TaskPayload | prism::AddressSpace::IncomingRayPayload | prism::AddressSpace::RayPayload => UniformityLevel::Varying,
        },
        prism::Expression::LocalVariable(lv) => locals.get(lv.index()).copied().unwrap_or(UniformityLevel::Uniform),
        prism::Expression::Compose { components, .. } => components.iter().fold(UniformityLevel::Uniform, |a, c| a.join(get(*c))),
        prism::Expression::Access { base, index } | prism::Expression::Binary { left: base, right: index, .. } => get(*base).join(get(*index)),
        prism::Expression::AccessIndex { base, .. } | prism::Expression::Splat { value: base, .. } | prism::Expression::Swizzle { vector: base, .. }
        | prism::Expression::Load { pointer: base } | prism::Expression::Unary { expr: base, .. } | prism::Expression::Relational { argument: base, .. }
        | prism::Expression::As { expr: base, .. } | prism::Expression::ImageQuery { image: base, .. } => get(*base),
        prism::Expression::Select { condition, accept, reject } => get(*condition).join(get(*accept)).join(get(*reject)),
        prism::Expression::Derivative { expr, .. } => UniformityLevel::Varying.join(get(*expr)),
        prism::Expression::Math { arg, arg1, arg2, arg3, .. } => [Some(*arg), *arg1, *arg2, *arg3].into_iter().flatten().fold(UniformityLevel::Uniform, |a, x| a.join(get(x))),
        prism::Expression::ImageSample { image, sampler, coordinate, array_index, depth_ref, .. } => [Some(*image), Some(*sampler), Some(*coordinate), *array_index, *depth_ref].into_iter().flatten().fold(UniformityLevel::Uniform, |a, x| a.join(get(x))),
        prism::Expression::ImageLoad { image, coordinate, array_index, sample, level } => [Some(*image), Some(*coordinate), *array_index, *sample, *level].into_iter().flatten().fold(UniformityLevel::Uniform, |a, x| a.join(get(x))),
        _ => UniformityLevel::Varying,
    }
}

#[cfg(feature = "prism-validate")]
fn solve_uniformity(module: &prism::Module, func: &prism::Function, entry_ctrl: UniformityLevel) -> (Vec<UniformityLevel>, usize) {
    let mut levels = vec![UniformityLevel::Uniform; func.expressions.len()];
    let mut locals = vec![UniformityLevel::Uniform; func.local_variables.len()];
    let mut div_count = 0usize;
    fn walk(b: &prism::Block, ctrl: UniformityLevel, f: &prism::Function, lvls: &[UniformityLevel], locs: &mut [UniformityLevel], div: &mut usize) {
        let get = |x: ExprH| lvls.get(x.index()).copied().unwrap_or(UniformityLevel::Varying);
        for st in b.iter() {
            match st {
                prism::Statement::Block(inner) => walk(inner, ctrl, f, lvls, locs, div),
                prism::Statement::Store { pointer, value } => {
                    let mut root = *pointer;
                    while let Ok(e) = f.expressions.try_get(root) {
                        match e {
                            prism::Expression::Access { base, .. } | prism::Expression::AccessIndex { base, .. } => root = *base,
                            prism::Expression::LocalVariable(lv) => { locs[lv.index()] = locs[lv.index()].join(ctrl.join(get(*value))); break; }
                            _ => break,
                        }
                    }
                }
                prism::Statement::If { condition, accept, reject } => {
                    let nc = ctrl.join(get(*condition)); if !nc.is_uniform() { *div += 1; }
                    walk(accept, nc, f, lvls, locs, div); walk(reject, nc, f, lvls, locs, div);
                }
                prism::Statement::Switch { selector, cases } => {
                    let nc = ctrl.join(get(*selector)); if !nc.is_uniform() { *div += 1; }
                    for c in cases { walk(&c.body, nc, f, lvls, locs, div); }
                }
                prism::Statement::Loop { body, continuing, break_if } => {
                    let nc = break_if.map_or(UniformityLevel::Varying, |bi| ctrl.join(get(bi))); if !nc.is_uniform() { *div += 1; }
                    walk(body, nc, f, lvls, locs, div); walk(continuing, nc, f, lvls, locs, div);
                }
                _ => {}
            }
        }
    }
    for _ in 0..16 {
        let prev = locals.clone();
        let mut changed = false;
        for (h, _) in func.expressions.iter() {
            let m = levels[h.index()].join(expr_level(module, func, &levels, &locals, h));
            if m != levels[h.index()] { levels[h.index()] = m; changed = true; }
        }
        div_count = 0;
        walk(&func.body, entry_ctrl, func, &levels, &mut locals, &mut div_count);
        if !changed && locals == prev { break; }
    }
    (levels, div_count)
}

#[cfg(feature = "prism-validate")]
fn hoistable(func: &prism::Function, h: ExprH, u: &BTreeSet<usize>, mut_l: &BTreeSet<usize>, d: usize) -> bool {
    if d > 32 { return false; }
    if u.contains(&h.index()) { return true; }
    match &func.expressions[h] {
        prism::Expression::Literal(_) | prism::Expression::Constant(_) | prism::Expression::Override(_)
        | prism::Expression::ZeroValue(_) | prism::Expression::FunctionArgument(_) | prism::Expression::GlobalVariable(_) => true,
        prism::Expression::LocalVariable(lv) => !mut_l.contains(&lv.index()),
        prism::Expression::Compose { components, .. } => components.iter().all(|c| hoistable(func, *c, u, mut_l, d + 1)),
        prism::Expression::Access { base, index } | prism::Expression::Binary { left: base, right: index, .. } => hoistable(func, *base, u, mut_l, d + 1) && hoistable(func, *index, u, mut_l, d + 1),
        prism::Expression::AccessIndex { base, .. } | prism::Expression::Splat { value: base, .. } | prism::Expression::Swizzle { vector: base, .. }
        | prism::Expression::Unary { expr: base, .. } | prism::Expression::As { expr: base, .. } | prism::Expression::Relational { argument: base, .. } => hoistable(func, *base, u, mut_l, d + 1),
        prism::Expression::Select { condition, accept, reject } => [condition, accept, reject].into_iter().all(|x| hoistable(func, *x, u, mut_l, d + 1)),
        prism::Expression::Math { arg, arg1, arg2, arg3, .. } => [Some(*arg), *arg1, *arg2, *arg3].into_iter().flatten().all(|x| hoistable(func, x, u, mut_l, d + 1)),
        _ => false,
    }
}

#[cfg(feature = "prism-validate")]
fn map_expr_handles(expr: &mut prism::Expression, f: &mut dyn FnMut(&mut ExprH)) {
    match expr {
        prism::Expression::Compose { components, .. } => { for c in components { f(c); } }
        prism::Expression::Access { base, index } | prism::Expression::Binary { left: base, right: index, .. } => { f(base); f(index); }
        prism::Expression::AccessIndex { base, .. } | prism::Expression::Splat { value: base, .. } | prism::Expression::Swizzle { vector: base, .. }
        | prism::Expression::Load { pointer: base } | prism::Expression::Unary { expr: base, .. } | prism::Expression::Derivative { expr: base, .. }
        | prism::Expression::Relational { argument: base, .. } | prism::Expression::As { expr: base, .. }
        | prism::Expression::ImageQuery { image: base, .. } | prism::Expression::ArrayLength(base) => f(base),
        prism::Expression::Select { condition, accept, reject } => { f(condition); f(accept); f(reject); }
        prism::Expression::Math { arg, arg1, arg2, arg3, .. } => { f(arg); for opt in [arg1, arg2, arg3].into_iter().flatten() { f(opt); } }
        prism::Expression::ImageSample { image, sampler, coordinate, array_index, level, depth_ref, .. } => {
            f(image); f(sampler); f(coordinate);
            if let Some(a) = array_index { f(a); }
            if let Some(d) = depth_ref { f(d); }
            match level { prism::SampleLevel::Exact(x) | prism::SampleLevel::Bias(x) => f(x), prism::SampleLevel::Gradient { x, y } => { f(x); f(y); } _ => {} }
        }
        prism::Expression::ImageLoad { image, coordinate, array_index, sample, level } => {
            f(image); f(coordinate);
            for opt in [array_index, sample, level].into_iter().flatten() { f(opt); }
        }
        _ => {}
    }
}

#[cfg(feature = "prism-validate")]
fn map_stmt_handles(stmt: &mut prism::Statement, handles: &[ExprH], insert_at: usize, delta: usize, out: &mut Vec<prism::Statement>) {
    let shift = |h: &mut ExprH| { if h.index() >= insert_at { *h = handles[h.index() + delta]; } };
    let range_of = |lo: usize, hi: usize| prism::Range::new_from_bounds(handles[lo], handles[hi]);
    match stmt {
        prism::Statement::Emit(range) => {
            if let Some((first, last)) = range.first_and_last() {
                let (lo, hi) = (first.index(), last.index());
                if hi < insert_at { out.push(stmt.clone()); }
                else if lo >= insert_at { out.push(prism::Statement::Emit(range_of(lo + delta, hi + delta))); }
                else {
                    out.push(prism::Statement::Emit(range_of(lo, insert_at - 1)));
                    out.push(prism::Statement::Emit(range_of(insert_at + delta, hi + delta)));
                }
            }
            return;
        }
        prism::Statement::Block(b) => rewrite_block(b, handles, insert_at, delta),
        prism::Statement::If { condition, accept, reject } => { shift(condition); rewrite_block(accept, handles, insert_at, delta); rewrite_block(reject, handles, insert_at, delta); }
        prism::Statement::Switch { selector, cases } => { shift(selector); for c in cases { rewrite_block(&mut c.body, handles, insert_at, delta); } }
        prism::Statement::Loop { body, continuing, break_if } => { rewrite_block(body, handles, insert_at, delta); rewrite_block(continuing, handles, insert_at, delta); if let Some(b) = break_if { shift(b); } }
        prism::Statement::Return { value: Some(v) } => shift(v),
        prism::Statement::Store { pointer, value } | prism::Statement::WorkGroupUniformLoad { pointer, result: value } => { shift(pointer); shift(value); }
        prism::Statement::ImageStore { image, coordinate, array_index, value } => { shift(image); shift(coordinate); if let Some(a) = array_index { shift(a); } shift(value); }
        prism::Statement::Atomic { pointer, value, result, .. } => { shift(pointer); shift(value); if let Some(r) = result { shift(r); } }
        prism::Statement::Call { arguments, result, .. } => { for a in arguments { shift(a); } if let Some(r) = result { shift(r); } }
        _ => {}
    }
    out.push(stmt.clone());
}

#[cfg(feature = "prism-validate")]
fn rewrite_block(block: &mut prism::Block, handles: &[ExprH], insert_at: usize, delta: usize) {
    let mut rebuilt = Vec::with_capacity(block.len());
    for (mut st, _) in std::mem::take(block).span_into_iter() { map_stmt_handles(&mut st, handles, insert_at, delta, &mut rebuilt); }
    *block = prism::Block::from_vec(rebuilt);
}

#[cfg(feature = "prism-validate")]
fn splice_hoisted(
    func: &mut prism::Function,
    prefix: &mut Vec<prism::Statement>,
    pending: &mut prism::Statement,
    remaining: &mut Vec<prism::Statement>,
    insert_at: usize,
    hoisted: &[(prism::Expression, BTreeMap<usize, usize>)],
) -> (Vec<ExprH>, prism::Range<prism::Expression>) {
    let delta = hoisted.len();
    let old_exprs: Vec<_> = func.expressions.iter().map(|(h, e)| (e.clone(), func.expressions.get_span(h))).collect();
    let mut rebuilt = prism::Arena::new();
    let mut handles: Vec<ExprH> = Vec::with_capacity(old_exprs.len() + delta);
    let mut old_handles: Vec<ExprH> = Vec::with_capacity(old_exprs.len() + delta);
    for _ in 0..old_exprs.len() + delta { old_handles.push(rebuilt.append(prism::Expression::Literal(prism::Literal::U32(0)), prism::Span::UNDEFINED)); }
    let mut final_arena = prism::Arena::new();
    for (mut e, s) in old_exprs.iter().take(insert_at).cloned() {
        map_expr_handles(&mut e, &mut |h| { if h.index() >= insert_at { *h = old_handles[h.index() + delta]; } });
        handles.push(final_arena.append(e, s));
    }
    for (e, overrides) in hoisted {
        let mut expr = e.clone();
        map_expr_handles(&mut expr, &mut |h| {
            if let Some(&ni) = overrides.get(&h.index()) { *h = handles[ni]; }
            else if h.index() >= insert_at { *h = old_handles[h.index() + delta]; }
        });
        handles.push(final_arena.append(expr, prism::Span::UNDEFINED));
    }
    for (mut e, s) in old_exprs.into_iter().skip(insert_at) {
        map_expr_handles(&mut e, &mut |h| { if h.index() >= insert_at { *h = old_handles[h.index() + delta]; } });
        handles.push(final_arena.append(e, s));
    }
    func.expressions = final_arena;
    for (mut h, name) in std::mem::take(&mut func.named_expressions) {
        if h.index() >= insert_at { h = handles[h.index() + delta]; }
        func.named_expressions.insert(h, name);
    }
    for (_, lv) in func.local_variables.iter_mut() {
        if let Some(init) = &mut lv.init { if init.index() >= insert_at { *init = handles[init.index() + delta]; } }
    }
    let remap_vec = |vec: &mut Vec<prism::Statement>| {
        let mut out = Vec::with_capacity(vec.len());
        for mut st in std::mem::take(vec) { map_stmt_handles(&mut st, &handles, insert_at, delta, &mut out); }
        *vec = out;
    };
    remap_vec(prefix);
    remap_vec(remaining);
    let mut pout = Vec::new();
    map_stmt_handles(pending, &handles, insert_at, delta, &mut pout);
    if let Some(first) = pout.into_iter().next() { *pending = first; }
    let emit_range = prism::Range::new_from_bounds(handles[insert_at], handles[insert_at + delta - 1]);
    (handles, emit_range)
}

#[cfg(feature = "prism-validate")]
fn collect_branch(b: &prism::Block, f: &prism::Function, mut_l: &mut BTreeSet<usize>, samples: &mut Vec<usize>) {
    for st in b.iter() {
        match st {
            prism::Statement::Emit(r) => for h in r.clone() {
                if matches!(f.expressions[h], prism::Expression::ImageSample { gather: None, level: prism::SampleLevel::Auto | prism::SampleLevel::Bias(_), .. }) { samples.push(h.index()); }
            },
            prism::Statement::Store { pointer, .. } => {
                let mut root = *pointer;
                while let Ok(e) = f.expressions.try_get(root) {
                    match e {
                        prism::Expression::Access { base, .. } | prism::Expression::AccessIndex { base, .. } => root = *base,
                        prism::Expression::LocalVariable(lv) => { mut_l.insert(lv.index()); break; }
                        _ => break,
                    }
                }
            }
            prism::Statement::Block(inner) => collect_branch(inner, f, mut_l, samples),
            prism::Statement::If { accept, reject, .. } => { collect_branch(accept, f, mut_l, samples); collect_branch(reject, f, mut_l, samples); }
            prism::Statement::Switch { cases, .. } => for c in cases { collect_branch(&c.body, f, mut_l, samples); },
            prism::Statement::Loop { body, continuing, .. } => { collect_branch(body, f, mut_l, samples); collect_branch(continuing, f, mut_l, samples); },
            _ => {}
        }
    }
}

#[cfg(feature = "prism-validate")]
fn build_hoisted_coord_and_derivs(func: &prism::Function, coord: ExprH, u: &BTreeSet<usize>, insert_at: usize) -> (Vec<(prism::Expression, BTreeMap<usize, usize>)>, usize, usize, usize) {
    let mut out = Vec::new();
    let mut map = BTreeMap::new();
    fn visit(func: &prism::Function, h: ExprH, u: &BTreeSet<usize>, insert_at: usize, map: &mut BTreeMap<usize, usize>, out: &mut Vec<(prism::Expression, BTreeMap<usize, usize>)>) -> usize {
        if u.contains(&h.index()) || func.expressions[h].needs_pre_emit() { return h.index(); }
        if let Some(&ni) = map.get(&h.index()) { return ni; }
        let mut expr = func.expressions[h].clone();
        let mut ov = BTreeMap::new();
        map_expr_handles(&mut expr, &mut |sub| { ov.insert(sub.index(), visit(func, *sub, u, insert_at, map, out)); });
        let ni = insert_at + out.len();
        map.insert(h.index(), ni);
        out.push((expr, ov));
        ni
    }
    let uc = visit(func, coord, u, insert_at, &mut map, &mut out);
    let dx = insert_at + out.len();
    let mut dov = BTreeMap::new();
    dov.insert(coord.index(), uc);
    out.push((prism::Expression::Derivative { axis: prism::DerivativeAxis::X, ctrl: prism::DerivativeControl::None, expr: coord }, dov.clone()));
    let dy = insert_at + out.len();
    out.push((prism::Expression::Derivative { axis: prism::DerivativeAxis::Y, ctrl: prism::DerivativeControl::None, expr: coord }, dov));
    (out, uc, dx, dy)
}

#[cfg(feature = "prism-validate")]
fn rewrite_fn(types: &prism::UniqueArena<prism::Type>, globals: &prism::Arena<prism::GlobalVariable>, func: &mut prism::Function, fn_idx: usize, levels: &[UniformityLevel], allow_deriv: bool, strategy: UniformityStrategy, entry_ctrl: UniformityLevel, rewritten: &mut Vec<UniformityTransformKind>) {
    let get = |x: ExprH| levels.get(x.index()).copied().unwrap_or(UniformityLevel::Varying);
    let can_grad = |f: &prism::Function, img: ExprH| match f.expressions[img] {
        prism::Expression::GlobalVariable(gv) => matches!(types[globals[gv].ty].inner, prism::TypeInner::Image { dim: prism::ImageDimension::D2 | prism::ImageDimension::D3 | prism::ImageDimension::Cube, class: prism::ImageClass::Sampled { multi: false, .. }, .. }),
        _ => false,
    };
    let mut u_emit = BTreeSet::new();
    let mut new_stmts = Vec::with_capacity(func.body.len());
    let mut pending_queue: std::collections::VecDeque<prism::Statement> = std::mem::take(&mut func.body).span_into_iter().map(|(s, _)| s).collect();
    while let Some(mut stmt) = pending_queue.pop_front() {
        let ctrl = match &stmt {
            prism::Statement::If { condition, .. } => entry_ctrl.join(get(*condition)),
            prism::Statement::Switch { selector, .. } => entry_ctrl.join(get(*selector)),
            prism::Statement::Loop { break_if, .. } => break_if.map_or(UniformityLevel::Varying, |b| entry_ctrl.join(get(b))),
            _ => entry_ctrl,
        };
        if let prism::Statement::Emit(range) = &stmt {
            for h in range.clone() {
                if ctrl.is_uniform() { u_emit.insert(h.index()); }
                else if let prism::Expression::ImageSample { gather: None, level: lvl @ (prism::SampleLevel::Auto | prism::SampleLevel::Bias(_)), .. } = &mut func.expressions[h] {
                    *lvl = prism::SampleLevel::Zero; rewritten.push(UniformityTransformKind::ExplicitLevelZero { function_index: fn_idx, sample_expr: h.index() });
                }
            }
            new_stmts.push(stmt); continue;
        }
        if !ctrl.is_uniform() && matches!(stmt, prism::Statement::If { .. } | prism::Statement::Switch { .. } | prism::Statement::Loop { .. }) {
            let (mut mutated, mut targets) = (BTreeSet::new(), Vec::new());
            match &stmt {
                prism::Statement::If { accept, reject, .. } => { collect_branch(accept, func, &mut mutated, &mut targets); collect_branch(reject, func, &mut mutated, &mut targets); }
                prism::Statement::Switch { cases, .. } => for c in cases { collect_branch(&c.body, func, &mut mutated, &mut targets); },
                prism::Statement::Loop { body, continuing, .. } => { collect_branch(body, func, &mut mutated, &mut targets); collect_branch(continuing, func, &mut mutated, &mut targets); },
                _ => {}
            }
            targets.sort_unstable();
            for ti in 0..targets.len() {
                let insert_at = targets[ti];
                let Some((sh, _)) = func.expressions.iter().nth(insert_at) else { continue; };
                let prism::Expression::ImageSample { image, coordinate, depth_ref, .. } = func.expressions[sh] else { continue; };
                if allow_deriv && strategy == UniformityStrategy::HoistDerivativesToSampleGrad && depth_ref.is_none() && can_grad(func, image) && hoistable(func, coordinate, &u_emit, &mutated, 0) {
                    let (hoisted, uc, dx, dy) = build_hoisted_coord_and_derivs(func, coordinate, &u_emit, insert_at);
                    let delta = hoisted.len();
                    let mut rem: Vec<_> = pending_queue.drain(..).collect();
                    let (handles, emit_range) = splice_hoisted(func, &mut new_stmts, &mut stmt, &mut rem, insert_at, &hoisted);
                    pending_queue.extend(rem);
                    u_emit = u_emit.iter().map(|&i| if i >= insert_at { i + delta } else { i }).collect();
                    for h in emit_range.clone() { u_emit.insert(h.index()); }
                    for later in &mut targets[ti + 1..] { if *later >= insert_at { *later += delta; } }
                    let new_sh = handles[insert_at + delta];
                    if let prism::Expression::ImageSample { level, .. } = &mut func.expressions[new_sh] {
                        *level = prism::SampleLevel::Gradient { x: handles[dx], y: handles[dy] };
                    }
                    new_stmts.push(prism::Statement::Emit(emit_range));
                    rewritten.push(UniformityTransformKind::HoistedGrad { function_index: fn_idx, sample_expr: new_sh.index(), coord_expr: uc, dpdx_expr: dx, dpdy_expr: dy });
                } else {
                    if let prism::Expression::ImageSample { level, .. } = &mut func.expressions[sh] { *level = prism::SampleLevel::Zero; }
                    rewritten.push(UniformityTransformKind::ExplicitLevelZero { function_index: fn_idx, sample_expr: insert_at });
                }
            }
        }
        new_stmts.push(stmt);
    }
    func.body = prism::Block::from_vec(new_stmts);
}

#[cfg(feature = "prism-validate")]
pub fn analyze_and_lower_uniformity(module: &mut prism::Module, strategy: UniformityStrategy) -> Result<UniformityReport, UniformityError> {
    let mut report = UniformityReport::default();
    let (types, globals) = (module.types.clone(), module.global_variables.clone());
    let mut fn_ctrl: BTreeMap<usize, UniformityLevel> = BTreeMap::new();
    for (ep_idx, ep) in module.entry_points.iter().enumerate() {
        report.entry_points_analyzed += 1;
        let (levels, div) = solve_uniformity(module, &ep.function, UniformityLevel::Uniform);
        report.divergent_branch_count += div;
        for (ei, &l) in levels.iter().enumerate() { report.expression_levels.insert((module.functions.len() + ep_idx, ei), l); }
        collect_call_ctrl(&ep.function.body, UniformityLevel::Uniform, &levels, &mut fn_ctrl);
    }
    for ep_idx in 0..module.entry_points.len() {
        let key = module.functions.len() + ep_idx;
        let levels: Vec<_> = (0..module.entry_points[ep_idx].function.expressions.len()).map(|ei| report.expression_levels.get(&(key, ei)).copied().unwrap_or(UniformityLevel::Uniform)).collect();
        let allow_d = module.entry_points[ep_idx].stage == prism::ShaderStage::Fragment;
        rewrite_fn(&types, &globals, &mut module.entry_points[ep_idx].function, key, &levels, allow_d, strategy, UniformityLevel::Uniform, &mut report.rewritten_samples);
    }
    let fn_handles: Vec<_> = module.functions.iter().map(|(h, _)| h).collect();
    for h in fn_handles {
        let ec = fn_ctrl.get(&h.index()).copied().unwrap_or(UniformityLevel::Uniform);
        let (levels, div) = solve_uniformity(module, &module.functions[h], ec);
        report.divergent_branch_count += div;
        for (ei, &l) in levels.iter().enumerate() { report.expression_levels.insert((h.index(), ei), l); }
        rewrite_fn(&types, &globals, &mut module.functions[h], h.index(), &levels, false, strategy, ec, &mut report.rewritten_samples);
    }
    Ok(report)
}

#[cfg(feature = "prism-validate")]
fn collect_call_ctrl(block: &prism::Block, ctrl: UniformityLevel, levels: &[UniformityLevel], out: &mut BTreeMap<usize, UniformityLevel>) {
    let get = |x: ExprH| levels.get(x.index()).copied().unwrap_or(UniformityLevel::Varying);
    for st in block.iter() {
        match st {
            prism::Statement::Block(b) => collect_call_ctrl(b, ctrl, levels, out),
            prism::Statement::If { condition, accept, reject } => { let nc = ctrl.join(get(*condition)); collect_call_ctrl(accept, nc, levels, out); collect_call_ctrl(reject, nc, levels, out); }
            prism::Statement::Switch { selector, cases } => { let nc = ctrl.join(get(*selector)); for c in cases { collect_call_ctrl(&c.body, nc, levels, out); } }
            prism::Statement::Loop { body, continuing, break_if } => { let nc = break_if.map_or(UniformityLevel::Varying, |b| ctrl.join(get(b))); collect_call_ctrl(body, nc, levels, out); collect_call_ctrl(continuing, nc, levels, out); }
            prism::Statement::Call { function, .. } => { out.entry(function.index()).and_modify(|e| *e = e.join(ctrl)).or_insert(ctrl); }
            _ => {}
        }
    }
}

#[cfg(feature = "prism-validate")]
pub fn verify_no_nonuniform_implicit_samples(module: &prism::Module) -> Result<(), UniformityError> {
    fn check(b: &prism::Block, f: &prism::Function, lvls: &[UniformityLevel], ctrl: UniformityLevel, fn_idx: usize) -> Result<(), UniformityError> {
        let get = |x: ExprH| lvls.get(x.index()).copied().unwrap_or(UniformityLevel::Varying);
        for st in b.iter() { match st {
            prism::Statement::Emit(r) if !ctrl.is_uniform() => for h in r.clone() { if matches!(f.expressions[h], prism::Expression::ImageSample { gather: None, level: prism::SampleLevel::Auto | prism::SampleLevel::Bias(_), .. }) { return Err(UniformityError::RemainingNonUniformSample { function_index: fn_idx, expr_index: h.index() }); } },
            prism::Statement::Block(inner) => check(inner, f, lvls, ctrl, fn_idx)?,
            prism::Statement::If { condition, accept, reject } => { let nc = ctrl.join(get(*condition)); check(accept, f, lvls, nc, fn_idx)?; check(reject, f, lvls, nc, fn_idx)?; }
            prism::Statement::Switch { selector, cases } => { let nc = ctrl.join(get(*selector)); for c in cases { check(&c.body, f, lvls, nc, fn_idx)?; } }
            prism::Statement::Loop { body, continuing, break_if } => { let nc = break_if.map_or(UniformityLevel::Varying, |bi| ctrl.join(get(bi))); check(body, f, lvls, nc, fn_idx)?; check(continuing, f, lvls, nc, fn_idx)?; }
            _ => {}
        }}
        Ok(())
    }
    for (i, ep) in module.entry_points.iter().enumerate() { let (lvls, _) = solve_uniformity(module, &ep.function, UniformityLevel::Uniform); check(&ep.function.body, &ep.function, &lvls, UniformityLevel::Uniform, module.functions.len() + i)?; }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(feature = "prism-validate")]
    #[test]
    fn hoists_dpdx_dpdy_in_divergent_fragment_branch() {
        let src = "@group(0) @binding(0) var tex: texture_2d<f32>; @group(0) @binding(1) var samp: sampler; @fragment fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> { var out_c = vec4<f32>(0.0); if (uv.x > 0.5) { out_c = textureSample(tex, samp, uv); } return out_c; }";
        let mut module = prism::front::wgsl::parse_str(src).unwrap();
        let report = analyze_and_lower_uniformity(&mut module, UniformityStrategy::HoistDerivativesToSampleGrad).unwrap();
        assert!(report.divergent_branch_count >= 1 && report.rewritten_samples.iter().any(|k| matches!(k, UniformityTransformKind::HoistedGrad { .. })));
        verify_no_nonuniform_implicit_samples(&module).unwrap();
        prism::valid::Validator::new(prism::valid::ValidationFlags::all(), prism::valid::Capabilities::all()).validate(&module).unwrap();
    }
    #[cfg(feature = "prism-validate")]
    #[test]
    fn divergent_branch_fuzz_suite_zero_uniformity_rejections() {
        for seed in 0u32..32u32 {
            let t = 0.1 + (seed as f32) * 0.025;
            let src = if seed % 2 == 0 {
                format!("@group(0) @binding(0) var tex: texture_2d<f32>; @group(0) @binding(1) var samp: sampler; @fragment fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {{ var a = vec4<f32>(0.0); switch (i32(uv.x * 4.0)) {{ case 0: {{ a = textureSample(tex, samp, uv); }} case 1: {{ a = textureSampleBias(tex, samp, uv, {t:.3}); }} default: {{ a = textureSample(tex, samp, uv * 0.5); }} }} return a; }}")
            } else {
                format!("@group(0) @binding(0) var tex: texture_2d<f32>; @group(0) @binding(1) var samp: sampler; @fragment fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {{ var a = vec4<f32>(0.0); if (uv.y > {t:.3}) {{ if (uv.x > 0.25) {{ a = textureSample(tex, samp, uv); }} else {{ a = textureSample(tex, samp, vec2<f32>(uv.y, uv.x)); }} }} return a; }}")
            };
            let mut module = prism::front::wgsl::parse_str(&src).unwrap();
            let strategy = if seed % 3 == 0 { UniformityStrategy::ExplicitSampleLevelZero } else { UniformityStrategy::HoistDerivativesToSampleGrad };
            assert!(!analyze_and_lower_uniformity(&mut module, strategy).unwrap().rewritten_samples.is_empty());
            verify_no_nonuniform_implicit_samples(&module).unwrap();
            prism::valid::Validator::new(prism::valid::ValidationFlags::all(), prism::valid::Capabilities::all()).validate(&module).unwrap();
        }
    }
}
