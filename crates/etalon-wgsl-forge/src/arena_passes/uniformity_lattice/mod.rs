//! Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.
//! CFG uniformity lattice (`Uniform < SubgroupUniform < Varying`) and auto-lowering of
//! non-uniform implicit-derivative `textureSample()` calls.

use std::collections::BTreeMap;
use serde::{Deserialize, Serialize};
use thiserror::Error;

#[cfg(feature = "prism-validate")]
mod rewrite;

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
pub(crate) type ExprH = prism::Handle<prism::Expression>;

#[cfg(feature = "prism-validate")]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ExitUniformity {
    pub(crate) ret: Option<UniformityLevel>,
    pub(crate) kill: Option<UniformityLevel>,
    pub(crate) brk: Option<UniformityLevel>,
    pub(crate) cont: Option<UniformityLevel>,
}

#[cfg(feature = "prism-validate")]
pub(crate) fn join_opt(a: Option<UniformityLevel>, b: Option<UniformityLevel>) -> Option<UniformityLevel> {
    match (a, b) { (Some(x), Some(y)) => Some(x.join(y)), (Some(x), None) | (None, Some(x)) => Some(x), (None, None) => None }
}

#[cfg(feature = "prism-validate")]
impl ExitUniformity {
    pub(crate) fn join(self, other: Self) -> Self { Self { ret: join_opt(self.ret, other.ret), kill: join_opt(self.kill, other.kill), brk: join_opt(self.brk, other.brk), cont: join_opt(self.cont, other.cont) } }
    pub(crate) fn non_loop_exit(self) -> Option<UniformityLevel> { join_opt(self.ret, self.kill) }
    pub(crate) fn without_loop(self) -> Self { Self { ret: self.ret, kill: self.kill, brk: None, cont: None } }
}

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
        prism::Expression::AccessIndex { base, .. } | prism::Expression::Splat { value: base, .. } | prism::Expression::Swizzle { vector: base, .. } | prism::Expression::Load { pointer: base } | prism::Expression::Unary { expr: base, .. } | prism::Expression::Relational { argument: base, .. } | prism::Expression::As { expr: base, .. } | prism::Expression::ArrayLength(base) => g(*base),
        prism::Expression::ImageQuery { image, query } => match query { prism::ImageQuery::Size { level: Some(l) } => g(*image).join(g(*l)), _ => g(*image) },
        prism::Expression::Select { condition: a, accept: b, reject: c } | prism::Expression::CooperativeMultiplyAdd { a, b, c } => g(*a).join(g(*b)).join(g(*c)),
        prism::Expression::Derivative { expr, .. } => UniformityLevel::Varying.join(g(*expr)),
        prism::Expression::Math { arg, arg1, arg2, arg3, .. } => [Some(*arg), *arg1, *arg2, *arg3].into_iter().flatten().fold(UniformityLevel::Uniform, |a, x| a.join(g(x))),
        prism::Expression::ImageSample { image, sampler, coordinate, array_index, offset, level, depth_ref, .. } => {
            let base = [Some(*image), Some(*sampler), Some(*coordinate), *array_index, *offset, *depth_ref].into_iter().flatten().fold(UniformityLevel::Uniform, |a, x| a.join(g(x)));
            match level { prism::SampleLevel::Auto | prism::SampleLevel::Zero => base, prism::SampleLevel::Exact(x) | prism::SampleLevel::Bias(x) => base.join(g(*x)), prism::SampleLevel::Gradient { x, y } => base.join(g(*x)).join(g(*y)) }
        }
        prism::Expression::ImageLoad { image, coordinate, array_index, sample, level } => [Some(*image), Some(*coordinate), *array_index, *sample, *level].into_iter().flatten().fold(UniformityLevel::Uniform, |a, x| a.join(g(x))),
        _ => UniformityLevel::Varying,
    }
}

#[cfg(feature = "prism-validate")]
pub(crate) fn loop_uniformity_header(body: &prism::Block, continuing: &prism::Block, break_if: Option<ExprH>, lvls: &[UniformityLevel], ctrl: UniformityLevel, fn_kill: &BTreeMap<usize, UniformityLevel>) -> (UniformityLevel, UniformityLevel, ExitUniformity) {
    let g = |x: ExprH| lvls.get(x.index()).copied().unwrap_or(UniformityLevel::Varying);
    let (mut header, mut cont_ctrl, mut combined) = (break_if.map_or(ctrl, |bi| ctrl.join(g(bi))), UniformityLevel::Uniform, ExitUniformity::default());
    for _ in 0..3 {
        let (be, body_taint) = block_exit_uniformity(body, lvls, header, fn_kill);
        let body_end = header.join(body_taint);
        cont_ctrl = join_opt(be.non_loop_exit(), join_opt(be.brk, be.cont)).map_or(body_end, |t| body_end.join(t));
        let (ce, cont_taint) = block_exit_uniformity(continuing, lvls, cont_ctrl, fn_kill);
        let cont_end = cont_ctrl.join(cont_taint);
        combined = be.join(ce);
        if let Some(bi) = break_if {
            combined.brk = join_opt(combined.brk, Some(cont_end.join(g(bi))));
        }
        let next = join_opt(combined.non_loop_exit(), join_opt(combined.brk, combined.cont)).map_or(cont_end, |t| cont_end.join(t));
        if next == header { break; }
        header = next;
    }
    (header, cont_ctrl, combined)
}

#[cfg(feature = "prism-validate")]
pub(crate) fn block_exit_uniformity(b: &prism::Block, lvls: &[UniformityLevel], ctrl: UniformityLevel, fn_kill: &BTreeMap<usize, UniformityLevel>) -> (ExitUniformity, UniformityLevel) {
    let g = |x: ExprH| lvls.get(x.index()).copied().unwrap_or(UniformityLevel::Varying);
    let (mut exit, mut taint, mut cur) = (ExitUniformity::default(), UniformityLevel::Uniform, ctrl);
    for st in b.iter() { match st {
        prism::Statement::Block(inner) => {
            let (ex, ti) = block_exit_uniformity(inner, lvls, cur, fn_kill);
            exit = exit.join(ex); taint = taint.join(ti);
            if let Some(t) = join_opt(ex.non_loop_exit(), join_opt(ex.brk, ex.cont)) { taint = taint.join(t); }
            cur = ctrl.join(taint);
        }
        prism::Statement::If { condition, accept, reject } => {
            let nc = cur.join(g(*condition));
            let (ea, ta) = block_exit_uniformity(accept, lvls, nc, fn_kill);
            let (er, tr) = block_exit_uniformity(reject, lvls, nc, fn_kill);
            let ex = ea.join(er); exit = exit.join(ex); taint = taint.join(ta).join(tr);
            if let Some(t) = join_opt(ex.non_loop_exit(), join_opt(ex.brk, ex.cont)) { taint = taint.join(t); }
            cur = ctrl.join(taint);
        }
        prism::Statement::Switch { selector, cases } => {
            let nc = cur.join(g(*selector));
            let (mut ex, mut fall_taint, mut sw_taint) = (ExitUniformity::default(), UniformityLevel::Uniform, UniformityLevel::Uniform);
            for c in cases {
                let (ec, tc) = block_exit_uniformity(&c.body, lvls, nc.join(fall_taint), fn_kill);
                ex = ex.join(ec); sw_taint = sw_taint.join(tc);
                fall_taint = if c.fall_through { join_opt(ec.non_loop_exit(), join_opt(ec.brk, ec.cont)).map_or(fall_taint.join(tc), |t| fall_taint.join(tc).join(t)) } else { UniformityLevel::Uniform };
            }
            exit = exit.join(ExitUniformity { brk: None, ..ex }); taint = taint.join(sw_taint);
            if let Some(t) = join_opt(ex.non_loop_exit(), ex.cont) { taint = taint.join(t); }
            cur = ctrl.join(taint);
        }
        prism::Statement::Loop { body, continuing, break_if } => {
            let (hdr, _, ex) = loop_uniformity_header(body, continuing, *break_if, lvls, cur, fn_kill);
            let loop_taint = join_opt(ex.non_loop_exit(), ex.brk).unwrap_or(hdr);
            let mut out = ex.without_loop();
            if (ex.non_loop_exit().is_none() && ex.brk.is_none()) || loop_taint != UniformityLevel::Uniform { out.kill = join_opt(out.kill, Some(loop_taint)); }
            exit = exit.join(out); taint = taint.join(loop_taint); cur = ctrl.join(taint);
        }
        prism::Statement::Return { .. } => { exit.ret = join_opt(exit.ret, Some(cur)); taint = taint.join(cur); }
        prism::Statement::Kill => { exit.kill = join_opt(exit.kill, Some(cur)); taint = taint.join(cur); }
        prism::Statement::Break => { exit.brk = join_opt(exit.brk, Some(cur)); taint = taint.join(cur); }
        prism::Statement::Continue => { exit.cont = join_opt(exit.cont, Some(cur)); taint = taint.join(cur); }
        prism::Statement::Call { function, .. } => if let Some(&kl) = fn_kill.get(&function.index()) {
            let t = cur.join(kl); exit.kill = join_opt(exit.kill, Some(t)); taint = taint.join(t); cur = ctrl.join(taint);
        },
        _ => {}
    }}
    (exit, taint)
}

#[cfg(feature = "prism-validate")]
pub(crate) fn compute_fn_kill_map(m: &prism::Module) -> BTreeMap<usize, UniformityLevel> {
    let mut fn_kill: BTreeMap<usize, UniformityLevel> = BTreeMap::new();
    for _ in 0..=m.functions.len() {
        let mut changed = false;
        for (h, f) in m.functions.iter() {
            let (lvls, _) = solve_uniformity(m, f, UniformityLevel::Uniform, &fn_kill);
            if let Some(kl) = block_exit_uniformity(&f.body, &lvls, UniformityLevel::Uniform, &fn_kill).0.kill {
                let prev = fn_kill.get(&h.index()).copied();
                let next = prev.map_or(kl, |p| p.join(kl));
                if prev != Some(next) { fn_kill.insert(h.index(), next); changed = true; }
            }
        }
        if !changed { break; }
    }
    fn_kill
}

#[cfg(feature = "prism-validate")]
pub(crate) fn solve_uniformity(
    m: &prism::Module,
    f: &prism::Function,
    entry_ctrl: UniformityLevel,
    fn_kill: &BTreeMap<usize, UniformityLevel>,
) -> (Vec<UniformityLevel>, usize) {
    let mut lvls = vec![UniformityLevel::Uniform; f.expressions.len()];
    let mut locs = vec![UniformityLevel::Uniform; f.local_variables.len()];
    let (mut div_count, mut converged) = (0usize, false);
    fn walk(
        b: &prism::Block,
        ctrl: UniformityLevel,
        f: &prism::Function,
        lvls: &[UniformityLevel],
        locs: &mut [UniformityLevel],
        div: &mut usize,
        fn_kill: &BTreeMap<usize, UniformityLevel>,
    ) -> (ExitUniformity, UniformityLevel) {
        let g = |x: ExprH| lvls.get(x.index()).copied().unwrap_or(UniformityLevel::Varying);
        let (mut exit, mut taint, mut cur) = (ExitUniformity::default(), UniformityLevel::Uniform, ctrl);
        for st in b.iter() {
            match st {
                prism::Statement::Block(inner) => {
                    let (ex, ti) = walk(inner, cur, f, lvls, locs, div, fn_kill);
                    exit = exit.join(ex); taint = taint.join(ti);
                    if let Some(t) = join_opt(ex.non_loop_exit(), join_opt(ex.brk, ex.cont)) { taint = taint.join(t); }
                    cur = ctrl.join(taint);
                }
                prism::Statement::Store { pointer, value } => {
                    let mut root = *pointer;
                    while let Ok(e) = f.expressions.try_get(root) {
                        match e {
                            prism::Expression::Access { base, .. } | prism::Expression::AccessIndex { base, .. } => root = *base,
                            prism::Expression::LocalVariable(lv) => {
                                locs[lv.index()] = locs[lv.index()].join(cur.join(g(*value)));
                                break;
                            }
                            _ => break,
                        }
                    }
                }
                prism::Statement::If { condition, accept, reject } => {
                    let nc = cur.join(g(*condition));
                    if !nc.is_uniform() { *div += 1; }
                    let (ea, ta) = walk(accept, nc, f, lvls, locs, div, fn_kill);
                    let (er, tr) = walk(reject, nc, f, lvls, locs, div, fn_kill);
                    let ex = ea.join(er); exit = exit.join(ex); taint = taint.join(ta).join(tr);
                    if let Some(t) = join_opt(ex.non_loop_exit(), join_opt(ex.brk, ex.cont)) { taint = taint.join(t); }
                    cur = ctrl.join(taint);
                }
                prism::Statement::Switch { selector, cases } => {
                    let nc = cur.join(g(*selector));
                    if !nc.is_uniform() { *div += 1; }
                    let (mut ex, mut fall_taint, mut sw_taint) = (ExitUniformity::default(), UniformityLevel::Uniform, UniformityLevel::Uniform);
                    for c in cases {
                        let (ec, tc) = walk(&c.body, nc.join(fall_taint), f, lvls, locs, div, fn_kill);
                        ex = ex.join(ec); sw_taint = sw_taint.join(tc);
                        fall_taint = if c.fall_through { join_opt(ec.non_loop_exit(), join_opt(ec.brk, ec.cont)).map_or(fall_taint.join(tc), |t| fall_taint.join(tc).join(t)) } else { UniformityLevel::Uniform };
                    }
                    exit = exit.join(ExitUniformity { brk: None, ..ex }); taint = taint.join(sw_taint);
                    if let Some(t) = join_opt(ex.non_loop_exit(), ex.cont) { taint = taint.join(t); }
                    cur = ctrl.join(taint);
                }
                prism::Statement::Loop { body, continuing, break_if } => {
                    let (hdr, cont_c, lex) = loop_uniformity_header(body, continuing, *break_if, lvls, cur, fn_kill);
                    if !hdr.is_uniform() { *div += 1; }
                    let ex = walk(body, hdr, f, lvls, locs, div, fn_kill).0
                        .join(walk(continuing, cont_c, f, lvls, locs, div, fn_kill).0);
                    exit = exit.join(ex.without_loop());
                    taint = taint.join(join_opt(ex.non_loop_exit(), join_opt(ex.brk, lex.brk)).unwrap_or(hdr));
                    cur = ctrl.join(taint);
                }
                prism::Statement::Return { .. } => { exit.ret = join_opt(exit.ret, Some(cur)); taint = taint.join(cur); }
                prism::Statement::Kill => { exit.kill = join_opt(exit.kill, Some(cur)); taint = taint.join(cur); }
                prism::Statement::Break => { exit.brk = join_opt(exit.brk, Some(cur)); taint = taint.join(cur); }
                prism::Statement::Continue => { exit.cont = join_opt(exit.cont, Some(cur)); taint = taint.join(cur); }
                prism::Statement::Call { function, .. } => if let Some(&kl) = fn_kill.get(&function.index()) {
                    let t = cur.join(kl); exit.kill = join_opt(exit.kill, Some(t)); taint = taint.join(t); cur = ctrl.join(taint);
                },
                _ => {}
            }
        }
        (exit, taint)
    }
    for _ in 0..16 {
        let (prev, mut changed) = (locs.clone(), false);
        for (h, _) in f.expressions.iter() {
            let merged = lvls[h.index()].join(expr_level(m, f, &lvls, &locs, h));
            if merged != lvls[h.index()] { lvls[h.index()] = merged; changed = true; }
        }
        div_count = 0;
        let _ = walk(&f.body, entry_ctrl, f, &lvls, &mut locs, &mut div_count, fn_kill);
        if !changed && locs == prev { converged = true; break; }
    }
    if !converged { lvls.fill(UniformityLevel::Varying); }
    (lvls, div_count)
}

#[cfg(feature = "prism-validate")]
fn compute_transitive_fn_ctrl(
    m: &prism::Module,
    ep_levels: &[Vec<UniformityLevel>],
    fn_kill: &BTreeMap<usize, UniformityLevel>,
) -> BTreeMap<usize, UniformityLevel> {
    fn walk_calls(
        b: &prism::Block,
        ctrl: UniformityLevel,
        lvls: &[UniformityLevel],
        fn_kill: &BTreeMap<usize, UniformityLevel>,
        out: &mut BTreeMap<usize, UniformityLevel>,
    ) -> (ExitUniformity, UniformityLevel, bool) {
        let g = |x: ExprH| lvls.get(x.index()).copied().unwrap_or(UniformityLevel::Varying);
        let (mut exit, mut taint, mut cur, mut ch) = (ExitUniformity::default(), UniformityLevel::Uniform, ctrl, false);
        for st in b.iter() {
            match st {
                prism::Statement::Block(i) => {
                    let (ex, ti, c) = walk_calls(i, cur, lvls, fn_kill, out);
                    ch |= c; exit = exit.join(ex); taint = taint.join(ti);
                    if let Some(t) = join_opt(ex.non_loop_exit(), join_opt(ex.brk, ex.cont)) { taint = taint.join(t); }
                    cur = ctrl.join(taint);
                }
                prism::Statement::If { condition, accept, reject } => {
                    let nc = cur.join(g(*condition));
                    let (ea, ta, ca) = walk_calls(accept, nc, lvls, fn_kill, out);
                    let (er, tr, cr) = walk_calls(reject, nc, lvls, fn_kill, out);
                    let ex = ea.join(er); ch |= ca | cr; exit = exit.join(ex); taint = taint.join(ta).join(tr);
                    if let Some(t) = join_opt(ex.non_loop_exit(), join_opt(ex.brk, ex.cont)) { taint = taint.join(t); }
                    cur = ctrl.join(taint);
                }
                prism::Statement::Switch { selector, cases } => {
                    let nc = cur.join(g(*selector));
                    let (mut ex, mut fall_taint, mut sw_taint) = (ExitUniformity::default(), UniformityLevel::Uniform, UniformityLevel::Uniform);
                    for c in cases {
                        let (ec, tc, cc) = walk_calls(&c.body, nc.join(fall_taint), lvls, fn_kill, out);
                        ch |= cc; ex = ex.join(ec); sw_taint = sw_taint.join(tc);
                        fall_taint = if c.fall_through { join_opt(ec.non_loop_exit(), join_opt(ec.brk, ec.cont)).map_or(fall_taint.join(tc), |t| fall_taint.join(tc).join(t)) } else { UniformityLevel::Uniform };
                    }
                    exit = exit.join(ExitUniformity { brk: None, ..ex }); taint = taint.join(sw_taint);
                    if let Some(t) = join_opt(ex.non_loop_exit(), ex.cont) { taint = taint.join(t); }
                    cur = ctrl.join(taint);
                }
                prism::Statement::Loop { body, continuing, break_if } => {
                    let (hdr, cont_c, lex) = loop_uniformity_header(body, continuing, *break_if, lvls, cur, fn_kill);
                    let (eb, _, cb) = walk_calls(body, hdr, lvls, fn_kill, out);
                    let (ec, _, cc) = walk_calls(continuing, cont_c, lvls, fn_kill, out);
                    let ex = eb.join(ec); ch |= cb | cc; exit = exit.join(ex.without_loop());
                    taint = taint.join(join_opt(ex.non_loop_exit(), join_opt(ex.brk, lex.brk)).unwrap_or(hdr));
                    cur = ctrl.join(taint);
                }
                prism::Statement::Return { .. } => { exit.ret = join_opt(exit.ret, Some(cur)); taint = taint.join(cur); }
                prism::Statement::Kill => { exit.kill = join_opt(exit.kill, Some(cur)); taint = taint.join(cur); }
                prism::Statement::Break => { exit.brk = join_opt(exit.brk, Some(cur)); taint = taint.join(cur); }
                prism::Statement::Continue => { exit.cont = join_opt(exit.cont, Some(cur)); taint = taint.join(cur); }
                prism::Statement::Call { function, .. } => {
                    let prev = out.get(&function.index()).copied().unwrap_or(UniformityLevel::Uniform);
                    let merged = prev.join(cur);
                    if merged != prev || !out.contains_key(&function.index()) { out.insert(function.index(), merged); ch = true; }
                    if let Some(&kl) = fn_kill.get(&function.index()) {
                        let t = cur.join(kl); exit.kill = join_opt(exit.kill, Some(t)); taint = taint.join(t); cur = ctrl.join(taint);
                    }
                }
                _ => {}
            }
        }
        (exit, taint, ch)
    }
    let mut fn_ctrl = BTreeMap::new();
    for (i, ep) in m.entry_points.iter().enumerate() {
        let _ = walk_calls(&ep.function.body, UniformityLevel::Uniform, &ep_levels[i], fn_kill, &mut fn_ctrl);
    }
    for _ in 0..=m.functions.len() {
        let mut changed = false;
        for (h, f) in m.functions.iter() {
            let ec = fn_ctrl.get(&h.index()).copied().unwrap_or(UniformityLevel::Uniform);
            let (lvls, _) = solve_uniformity(m, f, ec, fn_kill);
            changed |= walk_calls(&f.body, ec, &lvls, fn_kill, &mut fn_ctrl).2;
        }
        if !changed { break; }
    }
    fn_ctrl
}

#[cfg(feature = "prism-validate")]
pub fn analyze_and_lower_uniformity(module: &mut prism::Module, strategy: UniformityStrategy) -> Result<UniformityReport, UniformityError> {
    let mut report = UniformityReport::default();
    let (types, globals) = (module.types.clone(), module.global_variables.clone());
    let fn_kill = compute_fn_kill_map(module);
    let mut ep_levels = Vec::with_capacity(module.entry_points.len());
    for (i, ep) in module.entry_points.iter().enumerate() {
        report.entry_points_analyzed += 1;
        let (lvls, div) = solve_uniformity(module, &ep.function, UniformityLevel::Uniform, &fn_kill);
        report.divergent_branch_count += div;
        for (ei, &l) in lvls.iter().enumerate() { report.expression_levels.insert((module.functions.len() + i, ei), l); }
        ep_levels.push(lvls);
    }
    let fn_ctrl = compute_transitive_fn_ctrl(module, &ep_levels, &fn_kill);
    for i in 0..module.entry_points.len() {
        let allow_d = module.entry_points[i].stage == prism::ShaderStage::Fragment;
        let mut lvls = ep_levels[i].clone();
        rewrite::rewrite_fn(&types, &globals, &mut module.entry_points[i].function, module.functions.len() + i, &mut lvls, allow_d, strategy, UniformityLevel::Uniform, &fn_kill, &mut report.rewritten_samples);
    }
    for h in module.functions.iter().map(|(h, _)| h).collect::<Vec<_>>() {
        let ec = fn_ctrl.get(&h.index()).copied().unwrap_or(UniformityLevel::Uniform);
        let (mut lvls, div) = solve_uniformity(module, &module.functions[h], ec, &fn_kill);
        report.divergent_branch_count += div;
        for (ei, &l) in lvls.iter().enumerate() { report.expression_levels.insert((h.index(), ei), l); }
        rewrite::rewrite_fn(&types, &globals, &mut module.functions[h], h.index(), &mut lvls, false, strategy, ec, &fn_kill, &mut report.rewritten_samples);
    }
    Ok(report)
}

#[cfg(feature = "prism-validate")]
pub fn verify_no_nonuniform_implicit_samples(module: &prism::Module) -> Result<(), UniformityError> {
    fn check(b: &prism::Block, f: &prism::Function, lvls: &[UniformityLevel], ctrl: UniformityLevel, fn_idx: usize, fn_kill: &BTreeMap<usize, UniformityLevel>) -> Result<(ExitUniformity, UniformityLevel), UniformityError> {
        let g = |x: ExprH| lvls.get(x.index()).copied().unwrap_or(UniformityLevel::Varying);
        let (mut exit, mut taint, mut cur) = (ExitUniformity::default(), UniformityLevel::Uniform, ctrl);
        for st in b.iter() {
            match st {
                prism::Statement::Emit(r) if !cur.is_uniform() => for h in r.clone() {
                    if matches!(f.expressions[h], prism::Expression::ImageSample { gather: None, level: prism::SampleLevel::Auto | prism::SampleLevel::Bias(_), .. }) {
                        return Err(UniformityError::RemainingNonUniformSample { function_index: fn_idx, expr_index: h.index() });
                    }
                },
                prism::Statement::Block(i) => {
                    let (ex, ti) = check(i, f, lvls, cur, fn_idx, fn_kill)?;
                    exit = exit.join(ex); taint = taint.join(ti);
                    if let Some(t) = join_opt(ex.non_loop_exit(), join_opt(ex.brk, ex.cont)) { taint = taint.join(t); }
                    cur = ctrl.join(taint);
                }
                prism::Statement::If { condition, accept, reject } => {
                    let nc = cur.join(g(*condition));
                    let (ea, ta) = check(accept, f, lvls, nc, fn_idx, fn_kill)?;
                    let (er, tr) = check(reject, f, lvls, nc, fn_idx, fn_kill)?;
                    let ex = ea.join(er); exit = exit.join(ex); taint = taint.join(ta).join(tr);
                    if let Some(t) = join_opt(ex.non_loop_exit(), join_opt(ex.brk, ex.cont)) { taint = taint.join(t); }
                    cur = ctrl.join(taint);
                }
                prism::Statement::Switch { selector, cases } => {
                    let nc = cur.join(g(*selector));
                    let (mut ex, mut fall_taint, mut sw_taint) = (ExitUniformity::default(), UniformityLevel::Uniform, UniformityLevel::Uniform);
                    for c in cases {
                        let (ec, tc) = check(&c.body, f, lvls, nc.join(fall_taint), fn_idx, fn_kill)?;
                        ex = ex.join(ec); sw_taint = sw_taint.join(tc);
                        fall_taint = if c.fall_through { join_opt(ec.non_loop_exit(), join_opt(ec.brk, ec.cont)).map_or(fall_taint.join(tc), |t| fall_taint.join(tc).join(t)) } else { UniformityLevel::Uniform };
                    }
                    exit = exit.join(ExitUniformity { brk: None, ..ex }); taint = taint.join(sw_taint);
                    if let Some(t) = join_opt(ex.non_loop_exit(), ex.cont) { taint = taint.join(t); }
                    cur = ctrl.join(taint);
                }
                prism::Statement::Loop { body, continuing, break_if } => {
                    let (hdr, cont_c, lex) = loop_uniformity_header(body, continuing, *break_if, lvls, cur, fn_kill);
                    let ex = check(body, f, lvls, hdr, fn_idx, fn_kill)?.0.join(check(continuing, f, lvls, cont_c, fn_idx, fn_kill)?.0);
                    exit = exit.join(ex.without_loop());
                    taint = taint.join(join_opt(ex.non_loop_exit(), join_opt(ex.brk, lex.brk)).unwrap_or(hdr));
                    cur = ctrl.join(taint);
                }
                prism::Statement::Return { .. } => { exit.ret = join_opt(exit.ret, Some(cur)); taint = taint.join(cur); }
                prism::Statement::Kill => { exit.kill = join_opt(exit.kill, Some(cur)); taint = taint.join(cur); }
                prism::Statement::Break => { exit.brk = join_opt(exit.brk, Some(cur)); taint = taint.join(cur); }
                prism::Statement::Continue => { exit.cont = join_opt(exit.cont, Some(cur)); taint = taint.join(cur); }
                prism::Statement::Call { function, .. } => if let Some(&kl) = fn_kill.get(&function.index()) {
                    let t = cur.join(kl); exit.kill = join_opt(exit.kill, Some(t)); taint = taint.join(t); cur = ctrl.join(taint);
                },
                _ => {}
            }
        }
        Ok((exit, taint))
    }
    let fn_kill = compute_fn_kill_map(module);
    let ep_levels: Vec<_> = module.entry_points.iter().map(|ep| solve_uniformity(module, &ep.function, UniformityLevel::Uniform, &fn_kill).0).collect();
    let fn_ctrl = compute_transitive_fn_ctrl(module, &ep_levels, &fn_kill);
    for (i, ep) in module.entry_points.iter().enumerate() { check(&ep.function.body, &ep.function, &ep_levels[i], UniformityLevel::Uniform, module.functions.len() + i, &fn_kill)?; }
    for (h, f) in module.functions.iter() {
        let ec = fn_ctrl.get(&h.index()).copied().unwrap_or(UniformityLevel::Uniform);
        let (lvls, _) = solve_uniformity(module, f, ec, &fn_kill);
        check(&f.body, f, &lvls, ec, h.index(), &fn_kill)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests;
