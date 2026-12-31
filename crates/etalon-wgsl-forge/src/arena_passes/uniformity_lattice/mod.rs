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
pub(crate) fn loop_uniformity_header(body: &prism::Block, continuing: &prism::Block, break_if: Option<ExprH>, lvls: &[UniformityLevel], ctrl: UniformityLevel, fn_kill: &BTreeMap<usize, UniformityLevel>) -> (UniformityLevel, UniformityLevel, ExitUniformity) {
    let g = |x: ExprH| lvls.get(x.index()).copied().unwrap_or(UniformityLevel::Varying);
    let (mut header, mut cont_ctrl, mut combined) = (break_if.map_or(UniformityLevel::Varying, |bi| ctrl.join(g(bi))), UniformityLevel::Uniform, ExitUniformity::default());
    for _ in 0..2 {
        let be = block_exit_uniformity(body, lvls, header, fn_kill);
        cont_ctrl = join_opt(be.non_loop_exit(), join_opt(be.brk, be.cont)).map_or(header, |t| header.join(t));
        combined = be.join(block_exit_uniformity(continuing, lvls, cont_ctrl, fn_kill));
        let next = join_opt(combined.non_loop_exit(), join_opt(combined.brk, combined.cont)).map_or(header, |t| header.join(t));
        if next == header { break; }
        header = next;
    }
    (header, cont_ctrl, combined)
}

#[cfg(feature = "prism-validate")]
pub(crate) fn block_exit_uniformity(b: &prism::Block, lvls: &[UniformityLevel], mut ctrl: UniformityLevel, fn_kill: &BTreeMap<usize, UniformityLevel>) -> ExitUniformity {
    let g = |x: ExprH| lvls.get(x.index()).copied().unwrap_or(UniformityLevel::Varying);
    let mut exit = ExitUniformity::default();
    for st in b.iter() { match st {
        prism::Statement::Block(inner) => { let ex = block_exit_uniformity(inner, lvls, ctrl, fn_kill); exit = exit.join(ex); if let Some(t) = join_opt(ex.non_loop_exit(), join_opt(ex.brk, ex.cont)) { ctrl = ctrl.join(t); } }
        prism::Statement::If { condition, accept, reject } => {
            let nc = ctrl.join(g(*condition));
            let ex = block_exit_uniformity(accept, lvls, nc, fn_kill).join(block_exit_uniformity(reject, lvls, nc, fn_kill));
            exit = exit.join(ex); if let Some(t) = join_opt(ex.non_loop_exit(), join_opt(ex.brk, ex.cont)) { ctrl = ctrl.join(t); }
        }
        prism::Statement::Switch { selector, cases } => {
            let nc = ctrl.join(g(*selector));
            let (mut ex, mut fall_taint) = (ExitUniformity::default(), UniformityLevel::Uniform);
            for c in cases {
                let ec = block_exit_uniformity(&c.body, lvls, nc.join(fall_taint), fn_kill);
                ex = ex.join(ec);
                fall_taint = if c.fall_through { join_opt(ec.non_loop_exit(), join_opt(ec.brk, ec.cont)).map_or(fall_taint, |t| fall_taint.join(t)) } else { UniformityLevel::Uniform };
            }
            exit = exit.join(ExitUniformity { brk: None, ..ex }); if let Some(t) = join_opt(ex.non_loop_exit(), ex.cont) { ctrl = ctrl.join(t); }
        }
        prism::Statement::Loop { body, continuing, break_if } => {
            let (_, _, ex) = loop_uniformity_header(body, continuing, *break_if, lvls, ctrl, fn_kill);
            exit = exit.join(ex.without_loop()); if let Some(t) = join_opt(ex.non_loop_exit(), ex.brk) { ctrl = ctrl.join(t); }
        }
        prism::Statement::Return { .. } => { exit.ret = join_opt(exit.ret, Some(ctrl)); }
        prism::Statement::Kill => { exit.kill = join_opt(exit.kill, Some(ctrl)); }
        prism::Statement::Break => { exit.brk = join_opt(exit.brk, Some(ctrl)); }
        prism::Statement::Continue => { exit.cont = join_opt(exit.cont, Some(ctrl)); }
        prism::Statement::Call { function, .. } => if let Some(&kl) = fn_kill.get(&function.index()) { let t = ctrl.join(kl); exit.kill = join_opt(exit.kill, Some(t)); ctrl = ctrl.join(t); },
        _ => {}
    }}
    exit
}

#[cfg(feature = "prism-validate")]
pub(crate) fn compute_fn_kill_map(m: &prism::Module) -> BTreeMap<usize, UniformityLevel> {
    let mut fn_kill: BTreeMap<usize, UniformityLevel> = BTreeMap::new();
    for _ in 0..=m.functions.len() {
        let mut changed = false;
        for (h, f) in m.functions.iter() {
            let (lvls, _) = solve_uniformity(m, f, UniformityLevel::Uniform, &fn_kill);
            if let Some(kl) = block_exit_uniformity(&f.body, &lvls, UniformityLevel::Uniform, &fn_kill).kill {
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
        mut ctrl: UniformityLevel,
        f: &prism::Function,
        lvls: &[UniformityLevel],
        locs: &mut [UniformityLevel],
        div: &mut usize,
        fn_kill: &BTreeMap<usize, UniformityLevel>,
    ) -> ExitUniformity {
        let g = |x: ExprH| lvls.get(x.index()).copied().unwrap_or(UniformityLevel::Varying);
        let mut exit = ExitUniformity::default();
        for st in b.iter() {
            match st {
                prism::Statement::Block(inner) => {
                    let ex = walk(inner, ctrl, f, lvls, locs, div, fn_kill);
                    exit = exit.join(ex);
                    if let Some(t) = join_opt(ex.non_loop_exit(), join_opt(ex.brk, ex.cont)) { ctrl = ctrl.join(t); }
                }
                prism::Statement::Store { pointer, value } => {
                    let mut root = *pointer;
                    while let Ok(e) = f.expressions.try_get(root) {
                        match e {
                            prism::Expression::Access { base, .. } | prism::Expression::AccessIndex { base, .. } => root = *base,
                            prism::Expression::LocalVariable(lv) => {
                                locs[lv.index()] = locs[lv.index()].join(ctrl.join(g(*value)));
                                break;
                            }
                            _ => break,
                        }
                    }
                }
                prism::Statement::If { condition, accept, reject } => {
                    let nc = ctrl.join(g(*condition));
                    if !nc.is_uniform() { *div += 1; }
                    let ex = walk(accept, nc, f, lvls, locs, div, fn_kill)
                        .join(walk(reject, nc, f, lvls, locs, div, fn_kill));
                    exit = exit.join(ex);
                    if let Some(t) = join_opt(ex.non_loop_exit(), join_opt(ex.brk, ex.cont)) { ctrl = ctrl.join(t); }
                }
                prism::Statement::Switch { selector, cases } => {
                    let nc = ctrl.join(g(*selector));
                    if !nc.is_uniform() { *div += 1; }
                    let (mut ex, mut fall_taint) = (ExitUniformity::default(), UniformityLevel::Uniform);
                    for c in cases {
                        let ec = walk(&c.body, nc.join(fall_taint), f, lvls, locs, div, fn_kill);
                        ex = ex.join(ec);
                        fall_taint = if c.fall_through { join_opt(ec.non_loop_exit(), join_opt(ec.brk, ec.cont)).map_or(fall_taint, |t| fall_taint.join(t)) } else { UniformityLevel::Uniform };
                    }
                    exit = exit.join(ExitUniformity { brk: None, ..ex });
                    if let Some(t) = join_opt(ex.non_loop_exit(), ex.cont) { ctrl = ctrl.join(t); }
                }
                prism::Statement::Loop { body, continuing, break_if } => {
                    let (hdr, cont_c, _) = loop_uniformity_header(body, continuing, *break_if, lvls, ctrl, fn_kill);
                    if !hdr.is_uniform() { *div += 1; }
                    let ex = walk(body, hdr, f, lvls, locs, div, fn_kill)
                        .join(walk(continuing, cont_c, f, lvls, locs, div, fn_kill));
                    exit = exit.join(ex.without_loop());
                    if let Some(t) = join_opt(ex.non_loop_exit(), ex.brk) { ctrl = ctrl.join(t); }
                }
                prism::Statement::Return { .. } => { exit.ret = join_opt(exit.ret, Some(ctrl)); }
                prism::Statement::Kill => { exit.kill = join_opt(exit.kill, Some(ctrl)); }
                prism::Statement::Break => { exit.brk = join_opt(exit.brk, Some(ctrl)); }
                prism::Statement::Continue => { exit.cont = join_opt(exit.cont, Some(ctrl)); }
                prism::Statement::Call { function, .. } => {
                    if let Some(&kl) = fn_kill.get(&function.index()) {
                        let t = ctrl.join(kl);
                        exit.kill = join_opt(exit.kill, Some(t));
                        ctrl = ctrl.join(t);
                    }
                }
                _ => {}
            }
        }
        exit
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
        mut ctrl: UniformityLevel,
        lvls: &[UniformityLevel],
        fn_kill: &BTreeMap<usize, UniformityLevel>,
        out: &mut BTreeMap<usize, UniformityLevel>,
    ) -> (ExitUniformity, bool) {
        let g = |x: ExprH| lvls.get(x.index()).copied().unwrap_or(UniformityLevel::Varying);
        let (mut exit, mut ch) = (ExitUniformity::default(), false);
        for st in b.iter() {
            match st {
                prism::Statement::Block(i) => {
                    let (ex, c) = walk_calls(i, ctrl, lvls, fn_kill, out);
                    ch |= c; exit = exit.join(ex);
                    if let Some(t) = join_opt(ex.non_loop_exit(), join_opt(ex.brk, ex.cont)) { ctrl = ctrl.join(t); }
                }
                prism::Statement::If { condition, accept, reject } => {
                    let nc = ctrl.join(g(*condition));
                    let (ea, ca) = walk_calls(accept, nc, lvls, fn_kill, out);
                    let (er, cr) = walk_calls(reject, nc, lvls, fn_kill, out);
                    let ex = ea.join(er); ch |= ca | cr; exit = exit.join(ex);
                    if let Some(t) = join_opt(ex.non_loop_exit(), join_opt(ex.brk, ex.cont)) { ctrl = ctrl.join(t); }
                }
                prism::Statement::Switch { selector, cases } => {
                    let nc = ctrl.join(g(*selector));
                    let (mut ex, mut fall_taint) = (ExitUniformity::default(), UniformityLevel::Uniform);
                    for c in cases {
                        let (ec, cc) = walk_calls(&c.body, nc.join(fall_taint), lvls, fn_kill, out);
                        ch |= cc; ex = ex.join(ec);
                        fall_taint = if c.fall_through { join_opt(ec.non_loop_exit(), join_opt(ec.brk, ec.cont)).map_or(fall_taint, |t| fall_taint.join(t)) } else { UniformityLevel::Uniform };
                    }
                    exit = exit.join(ExitUniformity { brk: None, ..ex });
                    if let Some(t) = join_opt(ex.non_loop_exit(), ex.cont) { ctrl = ctrl.join(t); }
                }
                prism::Statement::Loop { body, continuing, break_if } => {
                    let (hdr, cont_c, _) = loop_uniformity_header(body, continuing, *break_if, lvls, ctrl, fn_kill);
                    let (eb, cb) = walk_calls(body, hdr, lvls, fn_kill, out);
                    let (ec, cc) = walk_calls(continuing, cont_c, lvls, fn_kill, out);
                    let ex = eb.join(ec); ch |= cb | cc; exit = exit.join(ex.without_loop());
                    if let Some(t) = join_opt(ex.non_loop_exit(), ex.brk) { ctrl = ctrl.join(t); }
                }
                prism::Statement::Return { .. } => { exit.ret = join_opt(exit.ret, Some(ctrl)); }
                prism::Statement::Kill => { exit.kill = join_opt(exit.kill, Some(ctrl)); }
                prism::Statement::Break => { exit.brk = join_opt(exit.brk, Some(ctrl)); }
                prism::Statement::Continue => { exit.cont = join_opt(exit.cont, Some(ctrl)); }
                prism::Statement::Call { function, .. } => {
                    let prev = out.get(&function.index()).copied().unwrap_or(UniformityLevel::Uniform);
                    let merged = prev.join(ctrl);
                    if merged != prev || !out.contains_key(&function.index()) {
                        out.insert(function.index(), merged);
                        ch = true;
                    }
                    if let Some(&kl) = fn_kill.get(&function.index()) {
                        let t = ctrl.join(kl);
                        exit.kill = join_opt(exit.kill, Some(t));
                        ctrl = ctrl.join(t);
                    }
                }
                _ => {}
            }
        }
        (exit, ch)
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
            changed |= walk_calls(&f.body, ec, &lvls, fn_kill, &mut fn_ctrl).1;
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
    fn check(b: &prism::Block, f: &prism::Function, lvls: &[UniformityLevel], mut ctrl: UniformityLevel, fn_idx: usize, fn_kill: &BTreeMap<usize, UniformityLevel>) -> Result<ExitUniformity, UniformityError> {
        let g = |x: ExprH| lvls.get(x.index()).copied().unwrap_or(UniformityLevel::Varying);
        let mut exit = ExitUniformity::default();
        for st in b.iter() {
            match st {
                prism::Statement::Emit(r) if !ctrl.is_uniform() => for h in r.clone() {
                    if matches!(f.expressions[h], prism::Expression::ImageSample { gather: None, level: prism::SampleLevel::Auto | prism::SampleLevel::Bias(_), .. }) {
                        return Err(UniformityError::RemainingNonUniformSample { function_index: fn_idx, expr_index: h.index() });
                    }
                },
                prism::Statement::Block(i) => {
                    let ex = check(i, f, lvls, ctrl, fn_idx, fn_kill)?;
                    exit = exit.join(ex);
                    if let Some(t) = join_opt(ex.non_loop_exit(), join_opt(ex.brk, ex.cont)) { ctrl = ctrl.join(t); }
                }
                prism::Statement::If { condition, accept, reject } => {
                    let nc = ctrl.join(g(*condition));
                    let ex = check(accept, f, lvls, nc, fn_idx, fn_kill)?.join(check(reject, f, lvls, nc, fn_idx, fn_kill)?);
                    exit = exit.join(ex);
                    if let Some(t) = join_opt(ex.non_loop_exit(), join_opt(ex.brk, ex.cont)) { ctrl = ctrl.join(t); }
                }
                prism::Statement::Switch { selector, cases } => {
                    let nc = ctrl.join(g(*selector));
                    let (mut ex, mut fall_taint) = (ExitUniformity::default(), UniformityLevel::Uniform);
                    for c in cases {
                        let ec = check(&c.body, f, lvls, nc.join(fall_taint), fn_idx, fn_kill)?;
                        ex = ex.join(ec);
                        fall_taint = if c.fall_through { join_opt(ec.non_loop_exit(), join_opt(ec.brk, ec.cont)).map_or(fall_taint, |t| fall_taint.join(t)) } else { UniformityLevel::Uniform };
                    }
                    exit = exit.join(ExitUniformity { brk: None, ..ex });
                    if let Some(t) = join_opt(ex.non_loop_exit(), ex.cont) { ctrl = ctrl.join(t); }
                }
                prism::Statement::Loop { body, continuing, break_if } => {
                    let (hdr, cont_c, _) = loop_uniformity_header(body, continuing, *break_if, lvls, ctrl, fn_kill);
                    let ex = check(body, f, lvls, hdr, fn_idx, fn_kill)?.join(check(continuing, f, lvls, cont_c, fn_idx, fn_kill)?);
                    exit = exit.join(ex.without_loop());
                    if let Some(t) = join_opt(ex.non_loop_exit(), ex.brk) { ctrl = ctrl.join(t); }
                }
                prism::Statement::Return { .. } => { exit.ret = join_opt(exit.ret, Some(ctrl)); }
                prism::Statement::Kill => { exit.kill = join_opt(exit.kill, Some(ctrl)); }
                prism::Statement::Break => { exit.brk = join_opt(exit.brk, Some(ctrl)); }
                prism::Statement::Continue => { exit.cont = join_opt(exit.cont, Some(ctrl)); }
                prism::Statement::Call { function, .. } => {
                    if let Some(&kl) = fn_kill.get(&function.index()) {
                        let t = ctrl.join(kl);
                        exit.kill = join_opt(exit.kill, Some(t));
                        ctrl = ctrl.join(t);
                    }
                }
                _ => {}
            }
        }
        Ok(exit)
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
mod tests {
    use super::*;
    #[cfg(feature = "prism-validate")]
    #[test]
    fn round3_uniformity_regressions_all_pass_validation() {
        let cases = [
            // (a) sequential divergent ifs where first hoists before second
            "@group(0) @binding(0) var tex: texture_2d<f32>; @group(0) @binding(1) var samp: sampler; @fragment fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> { var a = vec4<f32>(0.0); if (uv.x > 0.25) { a = textureSample(tex, samp, uv); } if (uv.y > 0.5) { a = a + textureSample(tex, samp, uv * 0.5); } return a; }",
            // (b) non-uniform early return nested inside uniform if
            "@group(0) @binding(0) var tex: texture_2d<f32>; @group(0) @binding(1) var samp: sampler; @group(0) @binding(2) var<uniform> uniform_flag: u32; @fragment fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> { if (uniform_flag > 0u) { if (uv.x > 0.5) { return vec4<f32>(0.0); } } return textureSample(tex, samp, uv); }",
            // (c) divergent break inside loop before textureSample
            "@group(0) @binding(0) var tex: texture_2d<f32>; @group(0) @binding(1) var samp: sampler; @fragment fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> { var i = 0u; loop { if (uv.x > 0.5) { break; } i = i + 1u; if (i > 2u) { break; } } return textureSample(tex, samp, uv); }",
            // (d) helper maybe_discard called before textureSample
            "@group(0) @binding(0) var tex: texture_2d<f32>; @group(0) @binding(1) var samp: sampler; fn maybe_discard(x: f32) { if (x > 0.5) { discard; } } @fragment fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> { maybe_discard(uv.x); return textureSample(tex, samp, uv); }",
            // (e) uniform break_if + divergent break + textureSample in both body and continuing
            "@group(0) @binding(0) var tex: texture_2d<f32>; @group(0) @binding(1) var samp: sampler; @group(0) @binding(2) var<uniform> flag: u32; @fragment fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> { var acc = vec4<f32>(0.0); loop { acc = acc + textureSample(tex, samp, uv); if (uv.x > 0.5) { break; } continuing { acc = acc + textureSample(tex, samp, uv * 0.5); break if flag > 0u; } } return acc; }",
        ];
        for src in cases {
            let mut m = prism::front::wgsl::parse_str(src).unwrap();
            assert!(!analyze_and_lower_uniformity(&mut m, UniformityStrategy::HoistDerivativesToSampleGrad).unwrap().rewritten_samples.is_empty());
            verify_no_nonuniform_implicit_samples(&m).unwrap();
            prism::valid::Validator::new(prism::valid::ValidationFlags::all(), prism::valid::Capabilities::all()).validate(&m).unwrap();
        }
    }

    #[cfg(feature = "prism-validate")]
    #[test]
    fn hoisting_remaps_atomic_compare_exchange_handle() {
        let src = "@group(0) @binding(0) var tex: texture_2d<f32>; @group(0) @binding(1) var samp: sampler; @group(0) @binding(2) var<storage, read_write> cell: atomic<u32>; @fragment fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> { var out_c = vec4<f32>(0.0); if (uv.x > 0.5) { out_c = textureSample(tex, samp, uv); } let cmp = u32(uv.y * 4.0); _ = atomicCompareExchangeWeak(&cell, cmp, 1u); return out_c; }";
        let mut m = prism::front::wgsl::parse_str(src).unwrap();
        assert!(!analyze_and_lower_uniformity(&mut m, UniformityStrategy::HoistDerivativesToSampleGrad).unwrap().rewritten_samples.is_empty());
        verify_no_nonuniform_implicit_samples(&m).unwrap();
        prism::valid::Validator::new(prism::valid::ValidationFlags::all(), prism::valid::Capabilities::all()).validate(&m).unwrap();
    }
}
