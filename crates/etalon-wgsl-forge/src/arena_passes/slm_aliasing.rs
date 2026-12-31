//! Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.
//! Callgraph-aware, barrier-separated `var<workgroup>` SLM lifetime analysis and offset aliasing.

use std::collections::{BTreeMap, BTreeSet};
use serde::{Deserialize, Serialize};
use thiserror::Error;

pub const SLM_CAP_16KB: u32 = 16 * 1024;
pub const SLM_CAP_32KB: u32 = 32 * 1024;
const MAX_CALL_DEPTH: usize = 64;
const PINNED_EPOCH_SPAN: u32 = u32::MAX / 2;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SlmLifetimeInterval {
    pub var_id: u32,
    pub name: Option<String>,
    pub first_use: u32,
    pub last_use: u32,
    pub barrier_epoch: u32,
    pub last_barrier_epoch: u32,
    pub size_bytes: u32,
    pub align_bytes: u32,
}

impl SlmLifetimeInterval {
    pub fn is_barrier_disjoint(&self, other: &Self) -> bool {
        self.last_barrier_epoch < other.barrier_epoch
            || other.last_barrier_epoch < self.barrier_epoch
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SlmAllocation {
    pub var_id: u32,
    pub name: Option<String>,
    pub offset_bytes: u32,
    pub size_bytes: u32,
    pub align_bytes: u32,
    pub aliased_with: Vec<u32>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SlmAliasingPlan {
    pub device_cap_bytes: u32,
    pub unaliased_bytes: u32,
    pub aliased_bytes: u32,
    pub saved_bytes: u32,
    pub intervals: Vec<SlmLifetimeInterval>,
    pub allocations: Vec<SlmAllocation>,
}

impl SlmAliasingPlan {
    pub fn offset_of(&self, name: &str) -> Option<u32> {
        self.allocations.iter().find(|a| a.name.as_deref() == Some(name)).map(|a| a.offset_bytes)
    }
}

#[derive(Error, Debug, Clone, PartialEq, Eq)]
pub enum SlmAliasingError {
    #[error("aliased SLM requirement {required_bytes} bytes exceeds device cap {cap_bytes} bytes")]
    BudgetExceeded { required_bytes: u32, cap_bytes: u32 },
    #[error("prism layouter error: {0}")]
    Layouter(String),
    #[error("workgroup variable {var_id} has unsupported type: {reason}")]
    UnsupportedVarType { var_id: u32, reason: String },
    #[error("call graph depth {depth} exceeds limit {limit}")]
    CallDepthExceeded { depth: usize, limit: usize },
}

fn align_up(value: u32, align: u32) -> u32 {
    if align <= 1 { return value; }
    let rem = value % align;
    if rem == 0 { value } else { value.saturating_add(align - rem) }
}

#[cfg(feature = "prism-validate")]
fn root_workgroup_global(func: &prism::Function, h: prism::Handle<prism::Expression>) -> Option<usize> {
    let mut cur = h;
    for _ in 0..64 {
        match func.expressions.try_get(cur).ok()? {
            prism::Expression::GlobalVariable(gv) => return Some(gv.index()),
            prism::Expression::Access { base, .. }
            | prism::Expression::AccessIndex { base, .. }
            | prism::Expression::Load { pointer: base } => cur = *base,
            _ => return None,
        }
    }
    None
}

#[cfg(feature = "prism-validate")]
fn callee_has_barrier(module: &prism::Module, fn_h: prism::Handle<prism::Function>, depth: usize) -> Result<bool, SlmAliasingError> {
    if depth > MAX_CALL_DEPTH {
        return Err(SlmAliasingError::CallDepthExceeded { depth, limit: MAX_CALL_DEPTH });
    }
    fn scan(module: &prism::Module, b: &prism::Block, depth: usize) -> Result<bool, SlmAliasingError> {
        for st in b.iter() {
            match st {
                prism::Statement::ControlBarrier(flags) if flags.contains(prism::Barrier::WORK_GROUP) => return Ok(true),
                prism::Statement::WorkGroupUniformLoad { .. } => return Ok(true),
                prism::Statement::Block(inner) if scan(module, inner, depth)? => return Ok(true),
                prism::Statement::If { accept, reject, .. } if scan(module, accept, depth)? || scan(module, reject, depth)? => return Ok(true),
                prism::Statement::Switch { cases, .. } => {
                    for c in cases { if scan(module, &c.body, depth)? { return Ok(true); } }
                }
                prism::Statement::Loop { body, continuing, .. } if scan(module, body, depth)? || scan(module, continuing, depth)? => return Ok(true),
                prism::Statement::Call { function, .. } if callee_has_barrier(module, *function, depth + 1)? => return Ok(true),
                _ => {}
            }
        }
        Ok(false)
    }
    match module.functions.try_get(fn_h) {
        Ok(func) => scan(module, &func.body, depth),
        Err(_) => Ok(false),
    }
}

#[cfg(feature = "prism-validate")]
struct LifetimeWalker<'m> {
    module: &'m prism::Module,
    wg_globals: BTreeSet<usize>,
    pinned_globals: BTreeSet<usize>,
    seq: u32,
    epoch: u32,
    may_return_in_fn: bool,
    first_use: BTreeMap<usize, u32>,
    last_use: BTreeMap<usize, u32>,
    first_epoch: BTreeMap<usize, u32>,
    last_epoch: BTreeMap<usize, u32>,
}

#[cfg(feature = "prism-validate")]
impl<'m> LifetimeWalker<'m> {
    fn new(module: &'m prism::Module, wg_globals: BTreeSet<usize>) -> Self {
        Self {
            module, wg_globals, pinned_globals: BTreeSet::new(), seq: 0, epoch: 0, may_return_in_fn: false,
            first_use: BTreeMap::new(), last_use: BTreeMap::new(),
            first_epoch: BTreeMap::new(), last_epoch: BTreeMap::new(),
        }
    }

    fn record_var(&mut self, var_idx: usize, touched: Option<&mut BTreeSet<usize>>) {
        if !self.wg_globals.contains(&var_idx) { return; }
        let (s, e) = (self.seq, self.epoch);
        self.first_use.entry(var_idx).or_insert(s);
        self.last_use.entry(var_idx).and_modify(|v| *v = (*v).max(s)).or_insert(s);
        self.first_epoch.entry(var_idx).and_modify(|v| *v = (*v).min(e)).or_insert(e);
        self.last_epoch.entry(var_idx).and_modify(|v| *v = (*v).max(e)).or_insert(e);
        if let Some(set) = touched { set.insert(var_idx); }
    }

    fn pin_var(&mut self, var_idx: usize) {
        if self.wg_globals.contains(&var_idx) {
            self.pinned_globals.insert(var_idx);
        }
    }

    fn scan_expr(&mut self, func: &prism::Function, h: prism::Handle<prism::Expression>, seen: &mut BTreeSet<usize>, touched: Option<&mut BTreeSet<usize>>) {
        if !seen.insert(h.index()) { return; }
        let Ok(expr) = func.expressions.try_get(h) else { return; };
        let mut t = touched;
        match expr {
            prism::Expression::GlobalVariable(gv) => self.record_var(gv.index(), t.as_deref_mut()),
            prism::Expression::Compose { components, .. } => { for c in components { self.scan_expr(func, *c, seen, t.as_deref_mut()); } }
            prism::Expression::Access { base, index } | prism::Expression::Binary { left: base, right: index, .. } => {
                self.scan_expr(func, *base, seen, t.as_deref_mut());
                self.scan_expr(func, *index, seen, t.as_deref_mut());
            }
            prism::Expression::AccessIndex { base, .. } | prism::Expression::Splat { value: base, .. }
            | prism::Expression::Swizzle { vector: base, .. } | prism::Expression::Load { pointer: base }
            | prism::Expression::Unary { expr: base, .. } | prism::Expression::As { expr: base, .. }
            | prism::Expression::Relational { argument: base, .. } | prism::Expression::ArrayLength(base) => {
                self.scan_expr(func, *base, seen, t);
            }
            prism::Expression::Select { condition, accept, reject } => {
                self.scan_expr(func, *condition, seen, t.as_deref_mut());
                self.scan_expr(func, *accept, seen, t.as_deref_mut());
                self.scan_expr(func, *reject, seen, t.as_deref_mut());
            }
            prism::Expression::Math { arg, arg1, arg2, arg3, .. } => {
                self.scan_expr(func, *arg, seen, t.as_deref_mut());
                for opt in [arg1, arg2, arg3].into_iter().flatten() { self.scan_expr(func, *opt, seen, t.as_deref_mut()); }
            }
            prism::Expression::CooperativeLoad { data, .. } => {
                self.scan_expr(func, data.pointer, seen, t.as_deref_mut());
                self.scan_expr(func, data.stride, seen, t.as_deref_mut());
            }
            prism::Expression::CooperativeMultiplyAdd { a, b, c } => { self.scan_expr(func, *a, seen, t.as_deref_mut()); self.scan_expr(func, *b, seen, t.as_deref_mut()); self.scan_expr(func, *c, seen, t.as_deref_mut()); }
            prism::Expression::SubgroupBallotResult | prism::Expression::SubgroupOperationResult { .. } => {}
            _ => {}
        }
    }

    fn pin_arm_vars(&mut self, vars: &BTreeSet<usize>, branch_start: u32, join_epoch: u32) {
        for &v in vars {
            self.first_epoch.entry(v).and_modify(|e| *e = (*e).min(branch_start)).or_insert(branch_start);
            self.last_epoch.entry(v).and_modify(|e| *e = (*e).max(join_epoch)).or_insert(join_epoch);
        }
    }

    fn walk_block(&mut self, func: &prism::Function, block: &prism::Block, depth: usize, touched_out: &mut BTreeSet<usize>) -> Result<(), SlmAliasingError> {
        if depth > MAX_CALL_DEPTH {
            return Err(SlmAliasingError::CallDepthExceeded { depth, limit: MAX_CALL_DEPTH });
        }
        for stmt in block.iter() {
            self.seq = self.seq.saturating_add(1);
            match stmt {
                prism::Statement::Emit(range) => {
                    let mut seen = BTreeSet::new();
                    for h in range.clone() { self.scan_expr(func, h, &mut seen, Some(touched_out)); }
                }
                prism::Statement::Block(b) => self.walk_block(func, b, depth + 1, touched_out)?,
                prism::Statement::If { condition, accept, reject } => {
                    let mut seen = BTreeSet::new();
                    self.scan_expr(func, *condition, &mut seen, Some(touched_out));
                    let (branch_start, saved_ret) = (self.epoch, self.may_return_in_fn);
                    let (mut ta, mut tr) = (BTreeSet::new(), BTreeSet::new());
                    self.walk_block(func, accept, depth + 1, &mut ta)?;
                    let (accept_end, ret_a) = (self.epoch, self.may_return_in_fn);
                    self.epoch = branch_start;
                    self.may_return_in_fn = saved_ret;
                    self.walk_block(func, reject, depth + 1, &mut tr)?;
                    let (reject_end, ret_r) = (self.epoch, self.may_return_in_fn);
                    let join_epoch = if ret_a || ret_r { branch_start } else { accept_end.min(reject_end) };
                    self.epoch = join_epoch;
                    self.may_return_in_fn = saved_ret || ret_a || ret_r;
                    if accept_end != reject_end || ret_a || ret_r {
                        self.pin_arm_vars(&ta, branch_start, join_epoch);
                        self.pin_arm_vars(&tr, branch_start, join_epoch);
                    }
                    touched_out.extend(ta); touched_out.extend(tr);
                }
                prism::Statement::Switch { selector, cases } => {
                    let mut seen = BTreeSet::new();
                    self.scan_expr(func, *selector, &mut seen, Some(touched_out));
                    let (branch_start, saved_ret) = (self.epoch, self.may_return_in_fn);
                    let (mut min_epoch, mut max_epoch, mut any_ret, mut has_default) = (u32::MAX, branch_start, false, false);
                    let mut arm_vars = Vec::with_capacity(cases.len());
                    for case in cases {
                        if matches!(case.value, prism::SwitchValue::Default) { has_default = true; }
                        self.epoch = branch_start;
                        self.may_return_in_fn = saved_ret;
                        let mut tc = BTreeSet::new();
                        self.walk_block(func, &case.body, depth + 1, &mut tc)?;
                        min_epoch = min_epoch.min(self.epoch);
                        max_epoch = max_epoch.max(self.epoch);
                        any_ret |= self.may_return_in_fn;
                        arm_vars.push(tc);
                    }
                    let join_epoch = if !any_ret && has_default && !cases.is_empty() { min_epoch } else { branch_start };
                    self.epoch = join_epoch;
                    self.may_return_in_fn = saved_ret || any_ret;
                    for tc in arm_vars {
                        if max_epoch != join_epoch || any_ret { self.pin_arm_vars(&tc, branch_start, join_epoch); }
                        touched_out.extend(tc);
                    }
                }
                prism::Statement::Loop { body, continuing, break_if } => {
                    let (loop_start_epoch, saved_ret) = (self.epoch, self.may_return_in_fn);
                    let mut loop_touched = BTreeSet::new();
                    self.walk_block(func, body, depth + 1, &mut loop_touched)?;
                    self.walk_block(func, continuing, depth + 1, &mut loop_touched)?;
                    if let Some(bi) = break_if {
                        let mut seen = BTreeSet::new();
                        self.scan_expr(func, *bi, &mut seen, Some(&mut loop_touched));
                    }
                    self.epoch = loop_start_epoch;
                    self.may_return_in_fn = saved_ret || self.may_return_in_fn;
                    self.pin_arm_vars(&loop_touched, loop_start_epoch, loop_start_epoch);
                    touched_out.extend(loop_touched);
                }
                prism::Statement::ControlBarrier(flags) => {
                    if flags.contains(prism::Barrier::WORK_GROUP) && !self.may_return_in_fn {
                        self.epoch = self.epoch.saturating_add(1);
                    }
                }
                prism::Statement::WorkGroupUniformLoad { pointer, .. } => {
                    let mut seen = BTreeSet::new();
                    self.scan_expr(func, *pointer, &mut seen, Some(touched_out));
                    if !self.may_return_in_fn {
                        self.epoch = self.epoch.saturating_add(1);
                    }
                }
                prism::Statement::Store { pointer, value } => {
                    let mut seen = BTreeSet::new();
                    self.scan_expr(func, *pointer, &mut seen, Some(touched_out));
                    self.scan_expr(func, *value, &mut seen, Some(touched_out));
                }
                prism::Statement::Atomic { pointer, fun, value, .. } => {
                    let mut seen = BTreeSet::new();
                    self.scan_expr(func, *pointer, &mut seen, Some(touched_out));
                    if let prism::AtomicFunction::Exchange { compare: Some(cmp) } = fun { self.scan_expr(func, *cmp, &mut seen, Some(touched_out)); }
                    self.scan_expr(func, *value, &mut seen, Some(touched_out));
                }
                prism::Statement::Return { value } => {
                    if let Some(v) = value { let mut seen = BTreeSet::new(); self.scan_expr(func, *v, &mut seen, Some(touched_out)); }
                    self.may_return_in_fn = true;
                }
                prism::Statement::ImageStore { image, coordinate, array_index, value } => {
                    let mut seen = BTreeSet::new();
                    self.scan_expr(func, *image, &mut seen, Some(touched_out)); self.scan_expr(func, *coordinate, &mut seen, Some(touched_out));
                    if let Some(a) = array_index { self.scan_expr(func, *a, &mut seen, Some(touched_out)); }
                    self.scan_expr(func, *value, &mut seen, Some(touched_out));
                }
                prism::Statement::ImageAtomic { image, coordinate, array_index, fun, value } => {
                    let mut seen = BTreeSet::new();
                    self.scan_expr(func, *image, &mut seen, Some(touched_out)); self.scan_expr(func, *coordinate, &mut seen, Some(touched_out));
                    if let Some(a) = array_index { self.scan_expr(func, *a, &mut seen, Some(touched_out)); }
                    if let prism::AtomicFunction::Exchange { compare: Some(cmp) } = fun { self.scan_expr(func, *cmp, &mut seen, Some(touched_out)); }
                    self.scan_expr(func, *value, &mut seen, Some(touched_out));
                }
                prism::Statement::CooperativeStore { target, data } => {
                    let mut seen = BTreeSet::new();
                    self.scan_expr(func, *target, &mut seen, Some(touched_out)); self.scan_expr(func, data.pointer, &mut seen, Some(touched_out)); self.scan_expr(func, data.stride, &mut seen, Some(touched_out));
                }
                prism::Statement::Call { function, arguments, .. } => {
                    let mut seen = BTreeSet::new();
                    let has_wg_ptr_param = self.module.functions.try_get(*function).ok().is_some_and(|callee| {
                        callee.arguments.iter().any(|arg| matches!(self.module.types[arg.ty].inner, prism::TypeInner::Pointer { space: prism::AddressSpace::WorkGroup, .. }))
                    });
                    let has_barrier = callee_has_barrier(self.module, *function, depth + 1)?;
                    for arg in arguments {
                        self.scan_expr(func, *arg, &mut seen, Some(touched_out));
                        if has_wg_ptr_param || has_barrier { if let Some(gv) = root_workgroup_global(func, *arg) { self.pin_var(gv); } }
                    }
                    if let Ok(callee) = self.module.functions.try_get(*function) {
                        let (saved_ret, saved_epoch) = (self.may_return_in_fn, self.epoch);
                        if !saved_ret { self.may_return_in_fn = false; }
                        let mut ct = BTreeSet::new();
                        self.walk_block(callee, &callee.body, depth + 1, &mut ct)?;
                        let callee_ret = self.may_return_in_fn;
                        self.may_return_in_fn = saved_ret;
                        if (saved_ret || callee_ret) && self.epoch > saved_epoch {
                            self.epoch = saved_epoch;
                            self.pin_arm_vars(&ct, saved_epoch, saved_epoch);
                        }
                        touched_out.extend(ct);
                    }
                }
                prism::Statement::SubgroupCollectiveOperation { argument, .. } => {
                    let mut seen = BTreeSet::new();
                    self.scan_expr(func, *argument, &mut seen, Some(touched_out));
                }
                prism::Statement::SubgroupGather { mode, argument, .. } => {
                    let mut seen = BTreeSet::new();
                    if let prism::GatherMode::Broadcast(h) | prism::GatherMode::Shuffle(h)
                    | prism::GatherMode::ShuffleDown(h) | prism::GatherMode::ShuffleUp(h)
                    | prism::GatherMode::ShuffleXor(h) | prism::GatherMode::QuadBroadcast(h) = mode {
                        self.scan_expr(func, *h, &mut seen, Some(touched_out));
                    }
                    self.scan_expr(func, *argument, &mut seen, Some(touched_out));
                }
                prism::Statement::SubgroupBallot { predicate: Some(p), .. } => {
                    let mut seen = BTreeSet::new();
                    self.scan_expr(func, *p, &mut seen, Some(touched_out));
                }
                _ => {}
            }
        }
        Ok(())
    }
}

#[cfg(feature = "prism-validate")]
pub fn plan_slm_aliasing(module: &prism::Module, device_cap_bytes: u32) -> Result<SlmAliasingPlan, SlmAliasingError> {
    let mut layouter = prism::proc::Layouter::default();
    layouter.update(module.to_ctx()).map_err(|e| SlmAliasingError::Layouter(e.to_string()))?;

    let mut wg_globals = BTreeSet::new();
    let mut var_sizes: BTreeMap<usize, (u32, u32, Option<String>)> = BTreeMap::new();
    for (handle, gv) in module.global_variables.iter() {
        if gv.space != prism::AddressSpace::WorkGroup { continue; }
        let layout = layouter[gv.ty];
        let align = (layout.alignment * 1u32).max(1);
        let size = align_up(layout.size, align);
        if size == 0 {
            return Err(SlmAliasingError::UnsupportedVarType { var_id: handle.index() as u32, reason: "zero-sized or unsized workgroup variable".into() });
        }
        wg_globals.insert(handle.index());
        var_sizes.insert(handle.index(), (size, align, gv.name.clone()));
    }

    let mut walker = LifetimeWalker::new(module, wg_globals.clone());
    for ep in &module.entry_points {
        if ep.stage == prism::ShaderStage::Compute {
            let mut ep_touched = BTreeSet::new();
            walker.walk_block(&ep.function, &ep.function.body, 0, &mut ep_touched)?;
            walker.epoch = walker.epoch.saturating_add(1);
        }
    }

    let mut intervals = Vec::with_capacity(wg_globals.len());
    let mut unaliased_bytes = 0u32;
    for (&var_idx, &(size_bytes, align_bytes, ref name)) in &var_sizes {
        unaliased_bytes = align_up(unaliased_bytes, align_bytes).saturating_add(size_bytes);
        let (fu, lu, mut fe, mut le) = (
            walker.first_use.get(&var_idx).copied().unwrap_or(0),
            walker.last_use.get(&var_idx).copied().unwrap_or(0),
            walker.first_epoch.get(&var_idx).copied().unwrap_or(0),
            walker.last_epoch.get(&var_idx).copied().unwrap_or(0),
        );
        if walker.pinned_globals.contains(&var_idx) {
            fe = 0; le = PINNED_EPOCH_SPAN;
        }
        intervals.push(SlmLifetimeInterval { var_id: var_idx as u32, name: name.clone(), first_use: fu, last_use: lu, barrier_epoch: fe, last_barrier_epoch: le, size_bytes, align_bytes });
    }

    let mut order: Vec<usize> = (0..intervals.len()).collect();
    order.sort_by(|&a, &b| intervals[b].size_bytes.cmp(&intervals[a].size_bytes).then_with(|| intervals[a].barrier_epoch.cmp(&intervals[b].barrier_epoch)).then_with(|| intervals[a].var_id.cmp(&intervals[b].var_id)));

    let mut placed: Vec<(usize, u32, u32)> = Vec::with_capacity(intervals.len());
    let mut aliased_bytes = 0u32;
    for idx in order {
        let iv = &intervals[idx];
        let mut forbidden: Vec<(u32, u32)> = placed.iter().filter(|(o, _, _)| !iv.is_barrier_disjoint(&intervals[*o])).map(|(_, off, end)| (*off, *end)).collect();
        forbidden.sort_unstable();
        let mut candidate = 0u32;
        for (start, end) in forbidden {
            candidate = align_up(candidate, iv.align_bytes);
            if candidate.saturating_add(iv.size_bytes) <= start { break; }
            if candidate < end { candidate = end; }
        }
        candidate = align_up(candidate, iv.align_bytes);
        let end = candidate.saturating_add(iv.size_bytes);
        aliased_bytes = aliased_bytes.max(end);
        placed.push((idx, candidate, end));
    }
    if aliased_bytes > device_cap_bytes {
        return Err(SlmAliasingError::BudgetExceeded { required_bytes: aliased_bytes, cap_bytes: device_cap_bytes });
    }
    let mut allocations = Vec::with_capacity(placed.len());
    for &(idx, offset_bytes, end) in &placed {
        let iv = &intervals[idx];
        let aliased_with = placed.iter().filter(|&&(o, os, oe)| o != idx && offset_bytes < oe && os < end).map(|&(o, _, _)| intervals[o].var_id).collect();
        allocations.push(SlmAllocation { var_id: iv.var_id, name: iv.name.clone(), offset_bytes, size_bytes: iv.size_bytes, align_bytes: iv.align_bytes, aliased_with });
    }
    allocations.sort_by_key(|a| a.var_id);
    Ok(SlmAliasingPlan { device_cap_bytes, unaliased_bytes, aliased_bytes, saved_bytes: unaliased_bytes.saturating_sub(aliased_bytes), intervals, allocations })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "prism-validate")]
    #[test]
    fn aliases_barrier_separated_workgroup_slabs_to_zero() {
        let src = "var<workgroup> phase_a: array<f32, 2048>; var<workgroup> phase_b: array<f32, 2048>; @group(0) @binding(0) var<storage, read_write> out_buf: array<f32>; fn write_phase_a(i: u32, v: f32) { phase_a[i] = v; } @compute @workgroup_size(64) fn main(@builtin(local_invocation_index) idx: u32) { write_phase_a(idx, f32(idx)); out_buf[idx] = phase_a[idx]; workgroupBarrier(); phase_b[idx] = out_buf[idx] * 2.0; out_buf[idx] = phase_b[idx]; }";
        let plan = plan_slm_aliasing(&prism::front::wgsl::parse_str(src).unwrap(), SLM_CAP_16KB).unwrap();
        assert_eq!((plan.unaliased_bytes, plan.aliased_bytes, plan.offset_of("phase_a"), plan.offset_of("phase_b")), (16 * 1024, 8 * 1024, Some(0), Some(0)));
    }
    #[cfg(feature = "prism-validate")]
    #[test]
    fn asymmetric_if_barrier_does_not_alias() {
        let src = "var<workgroup> a: array<f32, 1024>; var<workgroup> b: array<f32, 1024>; @group(0) @binding(0) var<uniform> cond: u32; @group(0) @binding(1) var<storage, read_write> out_buf: array<f32>; @compute @workgroup_size(64) fn main(@builtin(local_invocation_index) i: u32) { a[i] = f32(i); if (cond > 0u) { workgroupBarrier(); } b[i] = a[i]; out_buf[i] = b[i]; }";
        let plan = plan_slm_aliasing(&prism::front::wgsl::parse_str(src).unwrap(), SLM_CAP_16KB).unwrap();
        assert_eq!(plan.aliased_bytes, 8 * 1024); assert_ne!(plan.offset_of("a"), plan.offset_of("b"));
    }
    #[cfg(feature = "prism-validate")]
    #[test]
    fn asymmetric_switch_barrier_does_not_alias() {
        let src = "var<workgroup> a: array<f32, 1024>; var<workgroup> b: array<f32, 1024>; @group(0) @binding(0) var<uniform> sel: u32; @group(0) @binding(1) var<storage, read_write> out_buf: array<f32>; @compute @workgroup_size(64) fn main(@builtin(local_invocation_index) i: u32) { a[i] = f32(i); switch (sel) { case 0u: { workgroupBarrier(); } default: {} } b[i] = a[i]; out_buf[i] = b[i]; }";
        let plan = plan_slm_aliasing(&prism::front::wgsl::parse_str(src).unwrap(), SLM_CAP_16KB).unwrap();
        assert_eq!(plan.aliased_bytes, 8 * 1024); assert_ne!(plan.offset_of("a"), plan.offset_of("b"));
    }
    #[cfg(feature = "prism-validate")]
    #[test]
    fn wg_ptr_param_callee_with_barrier_pins_global() {
        let src = "var<workgroup> a: array<f32, 1024>; var<workgroup> b: array<f32, 1024>; @group(0) @binding(0) var<storage, read_write> out_buf: array<f32>; fn helper(p: ptr<workgroup, array<f32, 1024>>, i: u32) { (*p)[i] = f32(i); workgroupBarrier(); } @compute @workgroup_size(64) fn main(@builtin(local_invocation_index) i: u32) { helper(&a, i); b[i] = 1.0; out_buf[i] = a[i] + b[i]; }";
        let plan = plan_slm_aliasing(&prism::front::wgsl::parse_str(src).unwrap(), SLM_CAP_16KB).unwrap();
        assert_eq!(plan.aliased_bytes, 8 * 1024); assert_ne!(plan.offset_of("a"), plan.offset_of("b"));
    }
    #[cfg(feature = "prism-validate")]
    #[test]
    fn maybe_barrier_early_return_does_not_alias() {
        let src = "var<workgroup> a: array<f32, 1024>; var<workgroup> b: array<f32, 1024>; @group(0) @binding(0) var<uniform> flag: u32; @group(0) @binding(1) var<storage, read_write> out_buf: array<f32>; fn maybe_barrier() { if (flag == 0u) { return; } workgroupBarrier(); } @compute @workgroup_size(64) fn main(@builtin(local_invocation_index) i: u32) { a[i] = f32(i); maybe_barrier(); b[i] = a[i]; out_buf[i] = b[i]; }";
        let plan = plan_slm_aliasing(&prism::front::wgsl::parse_str(src).unwrap(), SLM_CAP_16KB).unwrap();
        assert_eq!(plan.aliased_bytes, 8 * 1024); assert_ne!(plan.offset_of("a"), plan.offset_of("b"));
    }
    #[cfg(feature = "prism-validate")]
    #[test]
    fn caller_early_return_before_do_barrier_does_not_alias() {
        let src = "var<workgroup> a: array<f32, 1024>; var<workgroup> b: array<f32, 1024>; @group(0) @binding(0) var<uniform> flag: u32; @group(0) @binding(1) var<storage, read_write> out_buf: array<f32>; fn do_barrier() { workgroupBarrier(); } @compute @workgroup_size(64) fn main(@builtin(local_invocation_index) i: u32) { a[i] = f32(i); if (flag == 0u) { return; } do_barrier(); b[i] = a[i]; out_buf[i] = b[i]; }";
        let plan = plan_slm_aliasing(&prism::front::wgsl::parse_str(src).unwrap(), SLM_CAP_16KB).unwrap();
        assert_eq!(plan.aliased_bytes, 8 * 1024); assert_ne!(plan.offset_of("a"), plan.offset_of("b"));
    }
    #[cfg(feature = "prism-validate")]
    #[test]
    fn rejects_overlapping_slm_exceeding_device_cap() {
        let src = "var<workgroup> slab_a: array<f32, 2560>; var<workgroup> slab_b: array<f32, 2560>; @group(0) @binding(0) var<storage, read_write> out_buf: array<f32>; @compute @workgroup_size(64) fn main(@builtin(local_invocation_index) idx: u32) { slab_a[idx] = f32(idx); slab_b[idx] = f32(idx + 1u); out_buf[idx] = slab_a[idx] + slab_b[idx]; }";
        assert!(matches!(plan_slm_aliasing(&prism::front::wgsl::parse_str(src).unwrap(), SLM_CAP_16KB), Err(SlmAliasingError::BudgetExceeded { .. })));
    }
}
