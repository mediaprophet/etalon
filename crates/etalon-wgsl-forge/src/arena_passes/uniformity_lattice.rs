//! Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.
//! CFG uniformity lattice (`Uniform < SubgroupUniform < Varying`) and auto-lowering of
//! non-uniform implicit-derivative `textureSample()` calls.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UniformityLevel { Uniform, SubgroupUniform, Varying }

impl UniformityLevel {
    pub const fn join(self, other: Self) -> Self {
        match (self, other) { (Self::Varying, _) | (_, Self::Varying) => Self::Varying, (Self::SubgroupUniform, _) | (_, Self::SubgroupUniform) => Self::SubgroupUniform, (Self::Uniform, Self::Uniform) => Self::Uniform }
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
fn builtin_u(b: prism::BuiltIn) -> UniformityLevel {
    match b {
        prism::BuiltIn::WorkGroupId | prism::BuiltIn::NumWorkGroups => UniformityLevel::Uniform,
        prism::BuiltIn::SubgroupSize | prism::BuiltIn::NumSubgroups => UniformityLevel::SubgroupUniform,
        _ => UniformityLevel::Varying,
    }
}

#[cfg(feature = "prism-validate")]
fn arg_u(module: &prism::Module, arg: &prism::FunctionArgument) -> UniformityLevel {
    match arg.binding {
        Some(prism::Binding::BuiltIn(b)) => builtin_u(b),
        Some(prism::Binding::Location { .. }) => UniformityLevel::Varying,
        None => (arg.ty.index() < module.types.len()).then(|| &module.types[arg.ty]).and_then(|t| match &t.inner {
            prism::TypeInner::Struct { members, .. } => Some(members.iter().fold(UniformityLevel::Uniform, |acc, m| acc.join(match m.binding { Some(prism::Binding::BuiltIn(b)) => builtin_u(b), _ => UniformityLevel::Varying }))),
            _ => None,
        }).unwrap_or(UniformityLevel::Varying),
    }
}

#[cfg(feature = "prism-validate")]
fn expr_level(m: &prism::Module, f: &prism::Function, lvls: &[UniformityLevel], locs: &[UniformityLevel], h: ExprH) -> UniformityLevel {
    let g = |x: ExprH| lvls.get(x.index()).copied().unwrap_or(UniformityLevel::Varying);
    match &f.expressions[h] {
        prism::Expression::Literal(_) | prism::Expression::Constant(_) | prism::Expression::Override(_) | prism::Expression::ZeroValue(_) | prism::Expression::WorkGroupUniformLoadResult { .. } => UniformityLevel::Uniform,
        prism::Expression::SubgroupBallotResult | prism::Expression::SubgroupOperationResult { .. } => UniformityLevel::SubgroupUniform,
        prism::Expression::FunctionArgument(i) => f.arguments.get(*i as usize).map_or(UniformityLevel::Varying, |a| arg_u(m, a)),
        prism::Expression::GlobalVariable(gv) => match m.global_variables[*gv].space { prism::AddressSpace::Uniform | prism::AddressSpace::Handle | prism::AddressSpace::Immediate => UniformityLevel::Uniform, prism::AddressSpace::WorkGroup => UniformityLevel::SubgroupUniform, _ => UniformityLevel::Varying },
        prism::Expression::LocalVariable(lv) => locs.get(lv.index()).copied().unwrap_or(UniformityLevel::Uniform),
        prism::Expression::Compose { components, .. } => components.iter().fold(UniformityLevel::Uniform, |a, c| a.join(g(*c))),
        prism::Expression::Access { base, index } | prism::Expression::Binary { left: base, right: index, .. } => g(*base).join(g(*index)),
        prism::Expression::AccessIndex { base, .. } | prism::Expression::Splat { value: base, .. } | prism::Expression::Swizzle { vector: base, .. } | prism::Expression::Load { pointer: base } | prism::Expression::Unary { expr: base, .. } | prism::Expression::Relational { argument: base, .. } | prism::Expression::As { expr: base, .. } | prism::Expression::ImageQuery { image: base, .. } | prism::Expression::ArrayLength(base) => g(*base),
        prism::Expression::Select { condition: a, accept: b, reject: c } | prism::Expression::CooperativeMultiplyAdd { a, b, c } => g(*a).join(g(*b)).join(g(*c)),
        prism::Expression::Derivative { expr, .. } => UniformityLevel::Varying.join(g(*expr)),
        prism::Expression::Math { arg, arg1, arg2, arg3, .. } => [Some(*arg), *arg1, *arg2, *arg3].into_iter().flatten().fold(UniformityLevel::Uniform, |a, x| a.join(g(x))),
        prism::Expression::ImageSample { image, sampler, coordinate, array_index, depth_ref, .. } => [Some(*image), Some(*sampler), Some(*coordinate), *array_index, *depth_ref].into_iter().flatten().fold(UniformityLevel::Uniform, |a, x| a.join(g(x))),
        prism::Expression::ImageLoad { image, coordinate, array_index, sample, level } => [Some(*image), Some(*coordinate), *array_index, *sample, *level].into_iter().flatten().fold(UniformityLevel::Uniform, |a, x| a.join(g(x))),
        _ => UniformityLevel::Varying,
    }
}

#[cfg(feature = "prism-validate")]
fn block_may_exit(b: &prism::Block) -> bool {
    b.iter().any(|st| match st {
        prism::Statement::Return { .. } | prism::Statement::Kill => true,
        prism::Statement::Block(inner) => block_may_exit(inner),
        prism::Statement::If { accept, reject, .. } => block_may_exit(accept) || block_may_exit(reject),
        prism::Statement::Switch { cases, .. } => cases.iter().any(|c| block_may_exit(&c.body)),
        prism::Statement::Loop { body, continuing, .. } => block_may_exit(body) || block_may_exit(continuing),
        _ => false,
    })
}

#[cfg(feature = "prism-validate")]
fn solve_uniformity(m: &prism::Module, f: &prism::Function, entry_ctrl: UniformityLevel) -> (Vec<UniformityLevel>, usize) {
    let mut lvls = vec![UniformityLevel::Uniform; f.expressions.len()];
    let mut locs = vec![UniformityLevel::Uniform; f.local_variables.len()];
    let (mut div_count, mut converged) = (0usize, false);
    fn walk(b: &prism::Block, mut ctrl: UniformityLevel, f: &prism::Function, lvls: &[UniformityLevel], locs: &mut [UniformityLevel], div: &mut usize) -> bool {
        let g = |x: ExprH| lvls.get(x.index()).copied().unwrap_or(UniformityLevel::Varying);
        let mut exited = false;
        for st in b.iter() { match st {
            prism::Statement::Block(inner) => if walk(inner, ctrl, f, lvls, locs, div) { exited = true; },
            prism::Statement::Store { pointer, value } => {
                let mut root = *pointer;
                while let Ok(e) = f.expressions.try_get(root) { match e {
                    prism::Expression::Access { base, .. } | prism::Expression::AccessIndex { base, .. } => root = *base,
                    prism::Expression::LocalVariable(lv) => { locs[lv.index()] = locs[lv.index()].join(ctrl.join(g(*value))); break; }
                    _ => break,
                }}
            }
            prism::Statement::If { condition, accept, reject } => {
                let nc = ctrl.join(g(*condition)); if !nc.is_uniform() { *div += 1; }
                let (ea, er) = (walk(accept, nc, f, lvls, locs, div), walk(reject, nc, f, lvls, locs, div));
                if ea || er { if !nc.is_uniform() { ctrl = ctrl.join(nc); } exited = true; }
            }
            prism::Statement::Switch { selector, cases } => {
                let nc = ctrl.join(g(*selector)); if !nc.is_uniform() { *div += 1; }
                let any_e = cases.iter().fold(false, |acc, c| acc | walk(&c.body, nc, f, lvls, locs, div));
                if any_e { if !nc.is_uniform() { ctrl = ctrl.join(nc); } exited = true; }
            }
            prism::Statement::Loop { body, continuing, break_if } => {
                let nc = break_if.map_or(UniformityLevel::Varying, |bi| ctrl.join(g(bi))); if !nc.is_uniform() { *div += 1; }
                let (e1, e2) = (walk(body, nc, f, lvls, locs, div), walk(continuing, nc, f, lvls, locs, div));
                if e1 || e2 { if !nc.is_uniform() { ctrl = ctrl.join(nc); } exited = true; }
            }
            prism::Statement::Return { .. } | prism::Statement::Kill => { exited = true; }
            _ => {}
        }}
        exited
    }
    for _ in 0..16 {
        let (prev, mut changed) = (locs.clone(), false);
        for (h, _) in f.expressions.iter() { let merged = lvls[h.index()].join(expr_level(m, f, &lvls, &locs, h)); if merged != lvls[h.index()] { lvls[h.index()] = merged; changed = true; } }
        div_count = 0; let _ = walk(&f.body, entry_ctrl, f, &lvls, &mut locs, &mut div_count);
        if !changed && locs == prev { converged = true; break; }
    }
    if !converged { lvls.fill(UniformityLevel::Varying); }
    (lvls, div_count)
}

#[cfg(feature = "prism-validate")]
fn hoistable(f: &prism::Function, h: ExprH, u: &BTreeSet<usize>, mut_l: &BTreeSet<usize>, d: usize) -> bool {
    if d > 32 { return false; }
    if u.contains(&h.index()) { return true; }
    match &f.expressions[h] {
        prism::Expression::Literal(_) | prism::Expression::Constant(_) | prism::Expression::Override(_) | prism::Expression::ZeroValue(_) | prism::Expression::FunctionArgument(_) | prism::Expression::GlobalVariable(_) => true,
        prism::Expression::LocalVariable(lv) => !mut_l.contains(&lv.index()),
        prism::Expression::Compose { components, .. } => components.iter().all(|c| hoistable(f, *c, u, mut_l, d + 1)),
        prism::Expression::Access { base, index } | prism::Expression::Binary { left: base, right: index, .. } => hoistable(f, *base, u, mut_l, d + 1) && hoistable(f, *index, u, mut_l, d + 1),
        prism::Expression::AccessIndex { base, .. } | prism::Expression::Splat { value: base, .. } | prism::Expression::Swizzle { vector: base, .. } | prism::Expression::Unary { expr: base, .. } | prism::Expression::As { expr: base, .. } | prism::Expression::Relational { argument: base, .. } => hoistable(f, *base, u, mut_l, d + 1),
        prism::Expression::Select { condition, accept, reject } => [condition, accept, reject].into_iter().all(|x| hoistable(f, *x, u, mut_l, d + 1)),
        prism::Expression::Math { arg, arg1, arg2, arg3, .. } => [Some(*arg), *arg1, *arg2, *arg3].into_iter().flatten().all(|x| hoistable(f, x, u, mut_l, d + 1)),
        _ => false,
    }
}

#[cfg(feature = "prism-validate")]
fn map_expr_handles(expr: &mut prism::Expression, f: &mut dyn FnMut(&mut ExprH)) {
    match expr {
        prism::Expression::Compose { components, .. } => for c in components { f(c); },
        prism::Expression::Access { base, index } | prism::Expression::Binary { left: base, right: index, .. } => { f(base); f(index); }
        prism::Expression::AccessIndex { base, .. } | prism::Expression::Splat { value: base, .. } | prism::Expression::Swizzle { vector: base, .. } | prism::Expression::Load { pointer: base } | prism::Expression::Unary { expr: base, .. } | prism::Expression::Derivative { expr: base, .. } | prism::Expression::Relational { argument: base, .. } | prism::Expression::As { expr: base, .. } | prism::Expression::ArrayLength(base) | prism::Expression::RayQueryVertexPositions { query: base, .. } | prism::Expression::RayQueryGetIntersection { query: base, .. } => f(base),
        prism::Expression::ImageQuery { image, query } => { f(image); if let prism::ImageQuery::Size { level: Some(l) } = query { f(l); } }
        prism::Expression::Select { condition: a, accept: b, reject: c } | prism::Expression::CooperativeMultiplyAdd { a, b, c } => { f(a); f(b); f(c); }
        prism::Expression::CooperativeLoad { data, .. } => { f(&mut data.pointer); f(&mut data.stride); }
        prism::Expression::Math { arg, arg1, arg2, arg3, .. } => { f(arg); for opt in [arg1, arg2, arg3].into_iter().flatten() { f(opt); } }
        prism::Expression::ImageSample { image, sampler, coordinate, array_index, level, depth_ref, .. } => {
            f(image); f(sampler); f(coordinate); if let Some(a) = array_index { f(a); } if let Some(d) = depth_ref { f(d); }
            match level { prism::SampleLevel::Exact(x) | prism::SampleLevel::Bias(x) => f(x), prism::SampleLevel::Gradient { x, y } => { f(x); f(y); } _ => {} }
        }
        prism::Expression::ImageLoad { image, coordinate, array_index, sample, level } => { f(image); f(coordinate); for opt in [array_index, sample, level].into_iter().flatten() { f(opt); } }
        _ => {}
    }
}

#[cfg(feature = "prism-validate")]
fn map_stmt_handles(stmt: &mut prism::Statement, handles: &[ExprH], insert_at: usize, delta: usize, out: &mut Vec<prism::Statement>) {
    let shift = |h: &mut ExprH| { if h.index() >= insert_at { *h = handles[h.index() + delta]; } };
    let rof = |lo: usize, hi: usize| prism::Range::new_from_bounds(handles[lo], handles[hi]);
    match stmt {
        prism::Statement::Emit(range) => {
            if let Some((first, last)) = range.first_and_last() {
                let (lo, hi) = (first.index(), last.index());
                if hi < insert_at { out.push(stmt.clone()); } else if lo >= insert_at { out.push(prism::Statement::Emit(rof(lo + delta, hi + delta))); }
                else { out.push(prism::Statement::Emit(rof(lo, insert_at - 1))); out.push(prism::Statement::Emit(rof(insert_at + delta, hi + delta))); }
            }
            return;
        }
        prism::Statement::Block(b) => rewrite_block(b, handles, insert_at, delta),
        prism::Statement::If { condition, accept, reject } => { shift(condition); rewrite_block(accept, handles, insert_at, delta); rewrite_block(reject, handles, insert_at, delta); }
        prism::Statement::Switch { selector, cases } => { shift(selector); for c in cases { rewrite_block(&mut c.body, handles, insert_at, delta); } }
        prism::Statement::Loop { body, continuing, break_if } => { rewrite_block(body, handles, insert_at, delta); rewrite_block(continuing, handles, insert_at, delta); if let Some(b) = break_if { shift(b); } }
        prism::Statement::Return { value: Some(v) } => shift(v),
        prism::Statement::Store { pointer, value } | prism::Statement::WorkGroupUniformLoad { pointer, result: value } => { shift(pointer); shift(value); }
        prism::Statement::ImageStore { image, coordinate, array_index, value } | prism::Statement::ImageAtomic { image, coordinate, array_index, value, .. } => { shift(image); shift(coordinate); if let Some(a) = array_index { shift(a); } shift(value); }
        prism::Statement::Atomic { pointer, value, result, .. } => { shift(pointer); shift(value); if let Some(r) = result { shift(r); } }
        prism::Statement::Call { arguments, result, .. } => { for a in arguments { shift(a); } if let Some(r) = result { shift(r); } }
        prism::Statement::DebugPrintf { arguments, .. } => for a in arguments { shift(a); },
        prism::Statement::SubgroupBallot { result, predicate } => { shift(result); if let Some(p) = predicate { shift(p); } }
        prism::Statement::SubgroupGather { mode, argument, result } => {
            if let prism::GatherMode::Broadcast(h) | prism::GatherMode::Shuffle(h) | prism::GatherMode::ShuffleDown(h) | prism::GatherMode::ShuffleUp(h) | prism::GatherMode::ShuffleXor(h) | prism::GatherMode::QuadBroadcast(h) = mode { shift(h); }
            shift(argument); shift(result);
        }
        prism::Statement::SubgroupCollectiveOperation { argument, result, .. } => { shift(argument); shift(result); }
        prism::Statement::CooperativeStore { target, data } => { shift(target); shift(&mut data.pointer); shift(&mut data.stride); }
        prism::Statement::RayQuery { query, fun } => {
            shift(query);
            match fun { prism::RayQueryFunction::Initialize { acceleration_structure, descriptor } => { shift(acceleration_structure); shift(descriptor); } prism::RayQueryFunction::Proceed { result } => shift(result), prism::RayQueryFunction::GenerateIntersection { hit_t } => shift(hit_t), _ => {} }
        }
        prism::Statement::RayPipelineFunction(prism::RayPipelineFunction::TraceRay { acceleration_structure, descriptor, payload }) => { shift(acceleration_structure); shift(descriptor); shift(payload); }
        _ => {}
    }
    out.push(stmt.clone());
}

#[cfg(feature = "prism-validate")]
fn rewrite_block(b: &mut prism::Block, handles: &[ExprH], insert_at: usize, delta: usize) {
    let mut rebuilt = Vec::with_capacity(b.len());
    for (mut st, _) in std::mem::take(b).span_into_iter() { map_stmt_handles(&mut st, handles, insert_at, delta, &mut rebuilt); }
    *b = prism::Block::from_vec(rebuilt);
}

#[cfg(feature = "prism-validate")]
fn splice_hoisted(f: &mut prism::Function, prefix: &mut Vec<prism::Statement>, pending: &mut prism::Statement, rem: &mut Vec<prism::Statement>, insert_at: usize, hoisted: &[(prism::Expression, BTreeMap<usize, usize>)]) -> (Vec<ExprH>, prism::Range<prism::Expression>) {
    let delta = hoisted.len();
    let old: Vec<_> = f.expressions.iter().map(|(h, e)| (e.clone(), f.expressions.get_span(h))).collect();
    let (mut dummy, mut old_h, mut handles, mut out_a) = (prism::Arena::new(), Vec::with_capacity(old.len() + delta), Vec::with_capacity(old.len() + delta), prism::Arena::new());
    for _ in 0..old.len() + delta { old_h.push(dummy.append(prism::Expression::Literal(prism::Literal::U32(0)), prism::Span::UNDEFINED)); }
    for (mut e, s) in old.iter().take(insert_at).cloned() { map_expr_handles(&mut e, &mut |h| if h.index() >= insert_at { *h = old_h[h.index() + delta]; }); handles.push(out_a.append(e, s)); }
    for (e, ov) in hoisted {
        let mut ex = e.clone();
        map_expr_handles(&mut ex, &mut |h| if let Some(&ni) = ov.get(&h.index()) { *h = handles[ni]; } else if h.index() >= insert_at { *h = old_h[h.index() + delta]; });
        handles.push(out_a.append(ex, prism::Span::UNDEFINED));
    }
    for (mut e, s) in old.into_iter().skip(insert_at) { map_expr_handles(&mut e, &mut |h| if h.index() >= insert_at { *h = old_h[h.index() + delta]; }); handles.push(out_a.append(e, s)); }
    f.expressions = out_a;
    for (mut h, name) in std::mem::take(&mut f.named_expressions) { if h.index() >= insert_at { h = handles[h.index() + delta]; } f.named_expressions.insert(h, name); }
    for (_, lv) in f.local_variables.iter_mut() { if let Some(init) = &mut lv.init { if init.index() >= insert_at { *init = handles[init.index() + delta]; } } }
    let rvec = |v: &mut Vec<prism::Statement>| { let mut o = Vec::with_capacity(v.len()); for mut st in std::mem::take(v) { map_stmt_handles(&mut st, &handles, insert_at, delta, &mut o); } *v = o; };
    rvec(prefix); rvec(rem);
    let mut po = Vec::new(); map_stmt_handles(pending, &handles, insert_at, delta, &mut po);
    if let Some(first) = po.into_iter().next() { *pending = first; }
    (handles.clone(), prism::Range::new_from_bounds(handles[insert_at], handles[insert_at + delta - 1]))
}

#[cfg(feature = "prism-validate")]
fn collect_branch(b: &prism::Block, f: &prism::Function, mut_l: &mut BTreeSet<usize>, samples: &mut Vec<usize>) {
    for st in b.iter() { match st {
        prism::Statement::Emit(r) => for h in r.clone() { if matches!(f.expressions[h], prism::Expression::ImageSample { gather: None, level: prism::SampleLevel::Auto | prism::SampleLevel::Bias(_), .. }) { samples.push(h.index()); } },
        prism::Statement::Store { pointer, .. } => {
            let mut root = *pointer;
            while let Ok(e) = f.expressions.try_get(root) { match e {
                prism::Expression::Access { base, .. } | prism::Expression::AccessIndex { base, .. } => root = *base,
                prism::Expression::LocalVariable(lv) => { mut_l.insert(lv.index()); break; }
                _ => break,
            }}
        }
        prism::Statement::Block(i) => collect_branch(i, f, mut_l, samples),
        prism::Statement::If { accept, reject, .. } => { collect_branch(accept, f, mut_l, samples); collect_branch(reject, f, mut_l, samples); }
        prism::Statement::Switch { cases, .. } => for c in cases { collect_branch(&c.body, f, mut_l, samples); },
        prism::Statement::Loop { body, continuing, .. } => { collect_branch(body, f, mut_l, samples); collect_branch(continuing, f, mut_l, samples); }
        _ => {}
    }}
}

#[cfg(feature = "prism-validate")]
fn build_hoisted(f: &prism::Function, coord: ExprH, u: &BTreeSet<usize>, insert_at: usize) -> (Vec<(prism::Expression, BTreeMap<usize, usize>)>, usize, usize, usize) {
    let (mut out, mut map) = (Vec::new(), BTreeMap::new());
    fn visit(f: &prism::Function, h: ExprH, u: &BTreeSet<usize>, ins: usize, map: &mut BTreeMap<usize, usize>, out: &mut Vec<(prism::Expression, BTreeMap<usize, usize>)>) -> usize {
        if u.contains(&h.index()) || f.expressions[h].needs_pre_emit() { return h.index(); }
        if let Some(&ni) = map.get(&h.index()) { return ni; }
        let mut ex = f.expressions[h].clone(); let mut ov = BTreeMap::new();
        map_expr_handles(&mut ex, &mut |sub| { ov.insert(sub.index(), visit(f, *sub, u, ins, map, out)); });
        let ni = ins + out.len(); map.insert(h.index(), ni); out.push((ex, ov)); ni
    }
    let uc = visit(f, coord, u, insert_at, &mut map, &mut out);
    let dx = insert_at + out.len(); let mut dov = BTreeMap::new(); dov.insert(coord.index(), uc);
    out.push((prism::Expression::Derivative { axis: prism::DerivativeAxis::X, ctrl: prism::DerivativeControl::None, expr: coord }, dov.clone()));
    let dy = insert_at + out.len();
    out.push((prism::Expression::Derivative { axis: prism::DerivativeAxis::Y, ctrl: prism::DerivativeControl::None, expr: coord }, dov));
    (out, uc, dx, dy)
}

#[cfg(feature = "prism-validate")]
fn lower_nested_blk(blk: &prism::Block, func: &mut prism::Function, levels: &[UniformityLevel], ctrl: UniformityLevel, fn_idx: usize, rewritten: &mut Vec<UniformityTransformKind>) {
    let g = |x: ExprH| levels.get(x.index()).copied().unwrap_or(UniformityLevel::Varying);
    let mut cur = ctrl;
    for st in blk.iter() { match st {
        prism::Statement::Emit(r) if !cur.is_uniform() => for h in r.clone() {
            if let prism::Expression::ImageSample { gather: None, level: lvl @ (prism::SampleLevel::Auto | prism::SampleLevel::Bias(_)), .. } = &mut func.expressions[h] {
                *lvl = prism::SampleLevel::Zero; rewritten.push(UniformityTransformKind::ExplicitLevelZero { function_index: fn_idx, sample_expr: h.index() });
            }
        },
        prism::Statement::Block(i) => lower_nested_blk(i, func, levels, cur, fn_idx, rewritten),
        prism::Statement::If { condition, accept, reject } => { let nc = cur.join(g(*condition)); lower_nested_blk(accept, func, levels, nc, fn_idx, rewritten); lower_nested_blk(reject, func, levels, nc, fn_idx, rewritten); if !nc.is_uniform() && (block_may_exit(accept) || block_may_exit(reject)) { cur = cur.join(nc); } }
        prism::Statement::Switch { selector, cases } => { let nc = cur.join(g(*selector)); for c in cases { lower_nested_blk(&c.body, func, levels, nc, fn_idx, rewritten); } if !nc.is_uniform() && cases.iter().any(|c| block_may_exit(&c.body)) { cur = cur.join(nc); } }
        prism::Statement::Loop { body, continuing, break_if } => { let nc = break_if.map_or(UniformityLevel::Varying, |bi| cur.join(g(bi))); lower_nested_blk(body, func, levels, nc, fn_idx, rewritten); lower_nested_blk(continuing, func, levels, nc, fn_idx, rewritten); }
        _ => {}
    }}
}

#[cfg(feature = "prism-validate")]
fn rewrite_fn(types: &prism::UniqueArena<prism::Type>, globals: &prism::Arena<prism::GlobalVariable>, func: &mut prism::Function, fn_idx: usize, levels: &[UniformityLevel], allow_d: bool, strategy: UniformityStrategy, entry_ctrl: UniformityLevel, rewritten: &mut Vec<UniformityTransformKind>) {
    let get = |x: ExprH| levels.get(x.index()).copied().unwrap_or(UniformityLevel::Varying);
    let can_grad = |f: &prism::Function, img: ExprH| matches!(f.expressions[img], prism::Expression::GlobalVariable(gv) if matches!(types[globals[gv].ty].inner, prism::TypeInner::Image { dim: prism::ImageDimension::D2 | prism::ImageDimension::D3 | prism::ImageDimension::Cube, class: prism::ImageClass::Sampled { multi: false, .. }, .. }));
    let (mut u_emit, mut new_stmts, mut ctrl) = (BTreeSet::new(), Vec::with_capacity(func.body.len()), entry_ctrl);
    let mut pq: VecDeque<prism::Statement> = std::mem::take(&mut func.body).span_into_iter().map(|(s, _)| s).collect();
    while let Some(mut stmt) = pq.pop_front() {
        if let prism::Statement::Block(b) = stmt { for s in b.span_into_iter().map(|(s, _)| s).collect::<Vec<_>>().into_iter().rev() { pq.push_front(s); } continue; }
        let (may_exit, bctrl) = match &stmt {
            prism::Statement::If { condition, accept, reject } => (block_may_exit(accept) || block_may_exit(reject), ctrl.join(get(*condition))),
            prism::Statement::Switch { selector, cases } => (cases.iter().any(|c| block_may_exit(&c.body)), ctrl.join(get(*selector))),
            prism::Statement::Loop { body, continuing, break_if } => (block_may_exit(body) || block_may_exit(continuing), break_if.map_or(UniformityLevel::Varying, |b| ctrl.join(get(b)))),
            _ => (false, ctrl),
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
        let is_branch = matches!(stmt, prism::Statement::If { .. } | prism::Statement::Switch { .. } | prism::Statement::Loop { .. });
        if is_branch && !bctrl.is_uniform() {
            let (mut mutated, mut targets) = (BTreeSet::new(), Vec::new());
            match &stmt {
                prism::Statement::If { accept, reject, .. } => { collect_branch(accept, func, &mut mutated, &mut targets); collect_branch(reject, func, &mut mutated, &mut targets); }
                prism::Statement::Switch { cases, .. } => for c in cases { collect_branch(&c.body, func, &mut mutated, &mut targets); },
                prism::Statement::Loop { body, continuing, .. } => { collect_branch(body, func, &mut mutated, &mut targets); collect_branch(continuing, func, &mut mutated, &mut targets); },
                _ => {}
            }
            targets.sort_unstable();
            for ti in 0..targets.len() {
                let ins = targets[ti];
                let Some((sh, _)) = func.expressions.iter().nth(ins) else { continue; };
                let prism::Expression::ImageSample { image, coordinate, depth_ref, .. } = func.expressions[sh] else { continue; };
                if ctrl.is_uniform() && allow_d && strategy == UniformityStrategy::HoistDerivativesToSampleGrad && depth_ref.is_none() && can_grad(func, image) && hoistable(func, coordinate, &u_emit, &mutated, 0) {
                    let (hoisted, uc, dx, dy) = build_hoisted(func, coordinate, &u_emit, ins);
                    let delta = hoisted.len();
                    let mut rem: Vec<_> = pq.drain(..).collect();
                    let (handles, er) = splice_hoisted(func, &mut new_stmts, &mut stmt, &mut rem, ins, &hoisted);
                    pq.extend(rem);
                    u_emit = u_emit.iter().map(|&i| if i >= ins { i + delta } else { i }).collect();
                    for h in er.clone() { u_emit.insert(h.index()); }
                    for later in &mut targets[ti + 1..] { if *later >= ins { *later += delta; } }
                    let nsh = handles[ins + delta];
                    if let prism::Expression::ImageSample { level, .. } = &mut func.expressions[nsh] { *level = prism::SampleLevel::Gradient { x: handles[dx], y: handles[dy] }; }
                    new_stmts.push(prism::Statement::Emit(er));
                    rewritten.push(UniformityTransformKind::HoistedGrad { function_index: fn_idx, sample_expr: nsh.index(), coord_expr: uc, dpdx_expr: dx, dpdy_expr: dy });
                } else {
                    if let prism::Expression::ImageSample { level, .. } = &mut func.expressions[sh] { *level = prism::SampleLevel::Zero; }
                    rewritten.push(UniformityTransformKind::ExplicitLevelZero { function_index: fn_idx, sample_expr: ins });
                }
            }
            if may_exit { ctrl = ctrl.join(bctrl); }
        } else if is_branch && bctrl.is_uniform() {
            match &stmt {
                prism::Statement::If { accept, reject, .. } => { lower_nested_blk(accept, func, levels, bctrl, fn_idx, rewritten); lower_nested_blk(reject, func, levels, bctrl, fn_idx, rewritten); }
                prism::Statement::Switch { cases, .. } => for c in cases { lower_nested_blk(&c.body, func, levels, bctrl, fn_idx, rewritten); },
                prism::Statement::Loop { body, continuing, .. } => { lower_nested_blk(body, func, levels, bctrl, fn_idx, rewritten); lower_nested_blk(continuing, func, levels, bctrl, fn_idx, rewritten); },
                _ => {}
            }
        }
        new_stmts.push(stmt);
    }
    func.body = prism::Block::from_vec(new_stmts);
}

#[cfg(feature = "prism-validate")]
fn compute_transitive_fn_ctrl(m: &prism::Module, ep_levels: &[Vec<UniformityLevel>]) -> BTreeMap<usize, UniformityLevel> {
    fn walk_calls(b: &prism::Block, mut ctrl: UniformityLevel, lvls: &[UniformityLevel], out: &mut BTreeMap<usize, UniformityLevel>) -> bool {
        let g = |x: ExprH| lvls.get(x.index()).copied().unwrap_or(UniformityLevel::Varying);
        let mut ch = false;
        for st in b.iter() { match st {
            prism::Statement::Block(i) => ch |= walk_calls(i, ctrl, lvls, out),
            prism::Statement::If { condition, accept, reject } => { let nc = ctrl.join(g(*condition)); ch |= walk_calls(accept, nc, lvls, out) | walk_calls(reject, nc, lvls, out); if !nc.is_uniform() && (block_may_exit(accept) || block_may_exit(reject)) { ctrl = ctrl.join(nc); } }
            prism::Statement::Switch { selector, cases } => { let nc = ctrl.join(g(*selector)); for c in cases { ch |= walk_calls(&c.body, nc, lvls, out); } if !nc.is_uniform() && cases.iter().any(|c| block_may_exit(&c.body)) { ctrl = ctrl.join(nc); } }
            prism::Statement::Loop { body, continuing, break_if } => { let nc = break_if.map_or(UniformityLevel::Varying, |bi| ctrl.join(g(bi))); ch |= walk_calls(body, nc, lvls, out) | walk_calls(continuing, nc, lvls, out); }
            prism::Statement::Call { function, .. } => { let prev = out.get(&function.index()).copied().unwrap_or(UniformityLevel::Uniform); let merged = prev.join(ctrl); if merged != prev || !out.contains_key(&function.index()) { out.insert(function.index(), merged); ch = true; } }
            _ => {}
        }}
        ch
    }
    let mut fn_ctrl = BTreeMap::new();
    for (i, ep) in m.entry_points.iter().enumerate() { let _ = walk_calls(&ep.function.body, UniformityLevel::Uniform, &ep_levels[i], &mut fn_ctrl); }
    for _ in 0..=m.functions.len() {
        let mut changed = false;
        for (h, f) in m.functions.iter() { let ec = fn_ctrl.get(&h.index()).copied().unwrap_or(UniformityLevel::Uniform); let (lvls, _) = solve_uniformity(m, f, ec); changed |= walk_calls(&f.body, ec, &lvls, &mut fn_ctrl); }
        if !changed { break; }
    }
    fn_ctrl
}

#[cfg(feature = "prism-validate")]
pub fn analyze_and_lower_uniformity(module: &mut prism::Module, strategy: UniformityStrategy) -> Result<UniformityReport, UniformityError> {
    let mut report = UniformityReport::default();
    let (types, globals) = (module.types.clone(), module.global_variables.clone());
    let mut ep_levels = Vec::with_capacity(module.entry_points.len());
    for (i, ep) in module.entry_points.iter().enumerate() {
        report.entry_points_analyzed += 1;
        let (lvls, div) = solve_uniformity(module, &ep.function, UniformityLevel::Uniform);
        report.divergent_branch_count += div;
        for (ei, &l) in lvls.iter().enumerate() { report.expression_levels.insert((module.functions.len() + i, ei), l); }
        ep_levels.push(lvls);
    }
    let fn_ctrl = compute_transitive_fn_ctrl(module, &ep_levels);
    for i in 0..module.entry_points.len() {
        let allow_d = module.entry_points[i].stage == prism::ShaderStage::Fragment;
        rewrite_fn(&types, &globals, &mut module.entry_points[i].function, module.functions.len() + i, &ep_levels[i], allow_d, strategy, UniformityLevel::Uniform, &mut report.rewritten_samples);
    }
    for h in module.functions.iter().map(|(h, _)| h).collect::<Vec<_>>() {
        let ec = fn_ctrl.get(&h.index()).copied().unwrap_or(UniformityLevel::Uniform);
        let (lvls, div) = solve_uniformity(module, &module.functions[h], ec);
        report.divergent_branch_count += div;
        for (ei, &l) in lvls.iter().enumerate() { report.expression_levels.insert((h.index(), ei), l); }
        rewrite_fn(&types, &globals, &mut module.functions[h], h.index(), &lvls, false, strategy, ec, &mut report.rewritten_samples);
    }
    Ok(report)
}

#[cfg(feature = "prism-validate")]
pub fn verify_no_nonuniform_implicit_samples(module: &prism::Module) -> Result<(), UniformityError> {
    fn check(b: &prism::Block, f: &prism::Function, lvls: &[UniformityLevel], mut ctrl: UniformityLevel, fn_idx: usize) -> Result<(), UniformityError> {
        let g = |x: ExprH| lvls.get(x.index()).copied().unwrap_or(UniformityLevel::Varying);
        for st in b.iter() { match st {
            prism::Statement::Emit(r) if !ctrl.is_uniform() => for h in r.clone() { if matches!(f.expressions[h], prism::Expression::ImageSample { gather: None, level: prism::SampleLevel::Auto | prism::SampleLevel::Bias(_), .. }) { return Err(UniformityError::RemainingNonUniformSample { function_index: fn_idx, expr_index: h.index() }); } },
            prism::Statement::Block(i) => check(i, f, lvls, ctrl, fn_idx)?,
            prism::Statement::If { condition, accept, reject } => { let nc = ctrl.join(g(*condition)); check(accept, f, lvls, nc, fn_idx)?; check(reject, f, lvls, nc, fn_idx)?; if !nc.is_uniform() && (block_may_exit(accept) || block_may_exit(reject)) { ctrl = ctrl.join(nc); } }
            prism::Statement::Switch { selector, cases } => { let nc = ctrl.join(g(*selector)); for c in cases { check(&c.body, f, lvls, nc, fn_idx)?; } if !nc.is_uniform() && cases.iter().any(|c| block_may_exit(&c.body)) { ctrl = ctrl.join(nc); } }
            prism::Statement::Loop { body, continuing, break_if } => { let nc = break_if.map_or(UniformityLevel::Varying, |bi| ctrl.join(g(bi))); check(body, f, lvls, nc, fn_idx)?; check(continuing, f, lvls, nc, fn_idx)?; }
            _ => {}
        }}
        Ok(())
    }
    let ep_levels: Vec<_> = module.entry_points.iter().map(|ep| solve_uniformity(module, &ep.function, UniformityLevel::Uniform).0).collect();
    let fn_ctrl = compute_transitive_fn_ctrl(module, &ep_levels);
    for (i, ep) in module.entry_points.iter().enumerate() { check(&ep.function.body, &ep.function, &ep_levels[i], UniformityLevel::Uniform, module.functions.len() + i)?; }
    for (h, f) in module.functions.iter() { let ec = fn_ctrl.get(&h.index()).copied().unwrap_or(UniformityLevel::Uniform); let (lvls, _) = solve_uniformity(module, f, ec); check(&f.body, f, &lvls, ec, h.index())?; }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(feature = "prism-validate")]
    #[test]
    fn lowers_early_return_discard_and_transitive_helper_calls() {
        let cases = [
            "@group(0) @binding(0) var tex: texture_2d<f32>; @group(0) @binding(1) var samp: sampler; @fragment fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> { if (uv.x < 0.1) { return vec4<f32>(0.0); } return textureSample(tex, samp, uv); }",
            "@group(0) @binding(0) var tex: texture_2d<f32>; @group(0) @binding(1) var samp: sampler; @fragment fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> { if (uv.x < 0.1) { discard; } return textureSample(tex, samp, uv); }",
            "@group(0) @binding(0) var tex: texture_2d<f32>; @group(0) @binding(1) var samp: sampler; fn leaf(uv: vec2<f32>) -> vec4<f32> { return textureSample(tex, samp, uv); } fn mid(uv: vec2<f32>) -> vec4<f32> { return leaf(uv); } @fragment fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> { if (uv.x > 0.5) { return mid(uv); } return vec4<f32>(0.0); }",
        ];
        for src in cases {
            let mut module = prism::front::wgsl::parse_str(src).unwrap();
            assert!(!analyze_and_lower_uniformity(&mut module, UniformityStrategy::HoistDerivativesToSampleGrad).unwrap().rewritten_samples.is_empty());
            verify_no_nonuniform_implicit_samples(&module).unwrap();
            prism::valid::Validator::new(prism::valid::ValidationFlags::all(), prism::valid::Capabilities::all()).validate(&module).unwrap();
        }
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
