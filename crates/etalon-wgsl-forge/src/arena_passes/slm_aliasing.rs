//! Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.
//! Callgraph-aware, barrier-separated `var<workgroup>` SLM lifetime analysis and offset aliasing.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use thiserror::Error;

pub const SLM_CAP_16KB: u32 = 16 * 1024;
pub const SLM_CAP_32KB: u32 = 32 * 1024;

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
        self.allocations
            .iter()
            .find(|a| a.name.as_deref() == Some(name))
            .map(|a| a.offset_bytes)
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
}

fn align_up(value: u32, align: u32) -> u32 {
    if align <= 1 {
        return value;
    }
    let rem = value % align;
    if rem == 0 {
        value
    } else {
        value.saturating_add(align - rem)
    }
}

#[cfg(feature = "prism-validate")]
struct LifetimeWalker<'m> {
    module: &'m prism::Module,
    wg_globals: BTreeSet<usize>,
    seq: u32,
    epoch: u32,
    first_use: BTreeMap<usize, u32>,
    last_use: BTreeMap<usize, u32>,
    first_epoch: BTreeMap<usize, u32>,
    last_epoch: BTreeMap<usize, u32>,
}

#[cfg(feature = "prism-validate")]
impl<'m> LifetimeWalker<'m> {
    fn new(module: &'m prism::Module, wg_globals: BTreeSet<usize>) -> Self {
        Self {
            module,
            wg_globals,
            seq: 0,
            epoch: 0,
            first_use: BTreeMap::new(),
            last_use: BTreeMap::new(),
            first_epoch: BTreeMap::new(),
            last_epoch: BTreeMap::new(),
        }
    }

    fn record_var(&mut self, var_idx: usize) {
        if !self.wg_globals.contains(&var_idx) {
            return;
        }
        let s = self.seq;
        let e = self.epoch;
        self.first_use.entry(var_idx).or_insert(s);
        self.last_use
            .entry(var_idx)
            .and_modify(|v| *v = (*v).max(s))
            .or_insert(s);
        self.first_epoch
            .entry(var_idx)
            .and_modify(|v| *v = (*v).min(e))
            .or_insert(e);
        self.last_epoch
            .entry(var_idx)
            .and_modify(|v| *v = (*v).max(e))
            .or_insert(e);
    }

    fn scan_expr(&mut self, func: &prism::Function, h: prism::Handle<prism::Expression>, seen: &mut BTreeSet<usize>) {
        if !seen.insert(h.index()) {
            return;
        }
        let Some(expr) = func.expressions.try_get(h).ok() else {
            return;
        };
        match expr {
            prism::Expression::GlobalVariable(gv) => self.record_var(gv.index()),
            prism::Expression::Compose { components, .. } => {
                for c in components {
                    self.scan_expr(func, *c, seen);
                }
            }
            prism::Expression::Access { base, index } => {
                self.scan_expr(func, *base, seen);
                self.scan_expr(func, *index, seen);
            }
            prism::Expression::AccessIndex { base, .. } => self.scan_expr(func, *base, seen),
            prism::Expression::Splat { value, .. } => self.scan_expr(func, *value, seen),
            prism::Expression::Swizzle { vector, .. } => self.scan_expr(func, *vector, seen),
            prism::Expression::Load { pointer } => self.scan_expr(func, *pointer, seen),
            prism::Expression::Unary { expr: inner, .. } => self.scan_expr(func, *inner, seen),
            prism::Expression::Binary { left, right, .. } => {
                self.scan_expr(func, *left, seen);
                self.scan_expr(func, *right, seen);
            }
            prism::Expression::Select { condition, accept, reject } => {
                self.scan_expr(func, *condition, seen);
                self.scan_expr(func, *accept, seen);
                self.scan_expr(func, *reject, seen);
            }
            prism::Expression::As { expr: inner, .. } => self.scan_expr(func, *inner, seen),
            prism::Expression::Relational { argument, .. } => self.scan_expr(func, *argument, seen),
            prism::Expression::Math { arg, arg1, arg2, arg3, .. } => {
                self.scan_expr(func, *arg, seen);
                for opt in [arg1, arg2, arg3].into_iter().flatten() {
                    self.scan_expr(func, *opt, seen);
                }
            }
            prism::Expression::ArrayLength(inner) => self.scan_expr(func, *inner, seen),
            _ => {}
        }
    }

    fn walk_block(&mut self, func: &prism::Function, block: &prism::Block, depth: usize) {
        if depth > 64 {
            return;
        }
        for stmt in block.iter() {
            self.seq = self.seq.saturating_add(1);
            match stmt {
                prism::Statement::Emit(range) => {
                    let mut seen = BTreeSet::new();
                    for h in range.clone() {
                        self.scan_expr(func, h, &mut seen);
                    }
                }
                prism::Statement::Block(b) => self.walk_block(func, b, depth + 1),
                prism::Statement::If { condition, accept, reject } => {
                    let mut seen = BTreeSet::new();
                    self.scan_expr(func, *condition, &mut seen);
                    let branch_start = self.epoch;
                    self.walk_block(func, accept, depth + 1);
                    let accept_end = self.epoch;
                    self.epoch = branch_start;
                    self.walk_block(func, reject, depth + 1);
                    self.epoch = self.epoch.max(accept_end);
                }
                prism::Statement::Switch { selector, cases } => {
                    let mut seen = BTreeSet::new();
                    self.scan_expr(func, *selector, &mut seen);
                    let base_epoch = self.epoch;
                    let mut max_epoch = base_epoch;
                    for case in cases {
                        self.epoch = base_epoch;
                        self.walk_block(func, &case.body, depth + 1);
                        max_epoch = max_epoch.max(self.epoch);
                    }
                    self.epoch = max_epoch;
                }
                prism::Statement::Loop { body, continuing, break_if } => {
                    let loop_start_epoch = self.epoch;
                    let touched_before: BTreeSet<usize> = self.last_epoch.keys().copied().collect();
                    let snapshot_last: BTreeMap<usize, u32> = self.last_epoch.clone();
                    self.walk_block(func, body, depth + 1);
                    self.walk_block(func, continuing, depth + 1);
                    if let Some(bi) = break_if {
                        let mut seen = BTreeSet::new();
                        self.scan_expr(func, *bi, &mut seen);
                    }
                    let loop_end_epoch = self.epoch;
                    for (&var_idx, &last_e) in &snapshot_last {
                        if let Some(&now_e) = self.last_epoch.get(&var_idx) {
                            if now_e != last_e {
                                self.first_epoch
                                    .entry(var_idx)
                                    .and_modify(|v| *v = (*v).min(loop_start_epoch));
                                self.last_epoch.insert(var_idx, loop_end_epoch);
                            }
                        }
                    }
                    for var_idx in self.last_epoch.keys().copied().collect::<Vec<_>>() {
                        if !touched_before.contains(&var_idx) {
                            self.first_epoch
                                .entry(var_idx)
                                .and_modify(|v| *v = (*v).min(loop_start_epoch));
                            self.last_epoch.insert(var_idx, loop_end_epoch);
                        }
                    }
                }
                prism::Statement::ControlBarrier(flags) => {
                    if flags.contains(prism::Barrier::WORK_GROUP) {
                        self.epoch = self.epoch.saturating_add(1);
                    }
                }
                prism::Statement::WorkGroupUniformLoad { pointer, .. } => {
                    let mut seen = BTreeSet::new();
                    self.scan_expr(func, *pointer, &mut seen);
                    self.epoch = self.epoch.saturating_add(1);
                }
                prism::Statement::Store { pointer, value } => {
                    let mut seen = BTreeSet::new();
                    self.scan_expr(func, *pointer, &mut seen);
                    self.scan_expr(func, *value, &mut seen);
                }
                prism::Statement::Atomic { pointer, value, .. } => {
                    let mut seen = BTreeSet::new();
                    self.scan_expr(func, *pointer, &mut seen);
                    self.scan_expr(func, *value, &mut seen);
                }
                prism::Statement::Return { value } => {
                    if let Some(v) = value {
                        let mut seen = BTreeSet::new();
                        self.scan_expr(func, *v, &mut seen);
                    }
                }
                prism::Statement::ImageStore { image, coordinate, array_index, value } => {
                    let mut seen = BTreeSet::new();
                    self.scan_expr(func, *image, &mut seen);
                    self.scan_expr(func, *coordinate, &mut seen);
                    if let Some(a) = array_index {
                        self.scan_expr(func, *a, &mut seen);
                    }
                    self.scan_expr(func, *value, &mut seen);
                }
                prism::Statement::Call { function, arguments, .. } => {
                    let mut seen = BTreeSet::new();
                    for arg in arguments {
                        self.scan_expr(func, *arg, &mut seen);
                    }
                    if let Ok(callee) = self.module.functions.try_get(*function) {
                        self.walk_block(callee, &callee.body, depth + 1);
                    }
                }
                _ => {}
            }
        }
    }
}

#[cfg(feature = "prism-validate")]
pub fn plan_slm_aliasing(
    module: &prism::Module,
    device_cap_bytes: u32,
) -> Result<SlmAliasingPlan, SlmAliasingError> {
    let mut layouter = prism::proc::Layouter::default();
    layouter
        .update(module.to_ctx())
        .map_err(|e| SlmAliasingError::Layouter(e.to_string()))?;

    let mut wg_globals = BTreeSet::new();
    let mut var_sizes: BTreeMap<usize, (u32, u32, Option<String>)> = BTreeMap::new();
    for (handle, gv) in module.global_variables.iter() {
        if gv.space != prism::AddressSpace::WorkGroup {
            continue;
        }
        let layout = layouter[gv.ty];
        let align = (layout.alignment * 1u32).max(1);
        let size = align_up(layout.size, align);
        if size == 0 {
            return Err(SlmAliasingError::UnsupportedVarType {
                var_id: handle.index() as u32,
                reason: "zero-sized or unsized workgroup variable".to_string(),
            });
        }
        wg_globals.insert(handle.index());
        var_sizes.insert(handle.index(), (size, align, gv.name.clone()));
    }

    let mut walker = LifetimeWalker::new(module, wg_globals.clone());
    for ep in &module.entry_points {
        if ep.stage == prism::ShaderStage::Compute {
            walker.walk_block(&ep.function, &ep.function.body, 0);
            walker.epoch = walker.epoch.saturating_add(1);
        }
    }

    let mut intervals = Vec::with_capacity(wg_globals.len());
    let mut unaliased_bytes = 0u32;
    for (&var_idx, &(size_bytes, align_bytes, ref name)) in &var_sizes {
        unaliased_bytes = align_up(unaliased_bytes, align_bytes).saturating_add(size_bytes);
        let (first_use, last_use, barrier_epoch, last_barrier_epoch) =
            if let (Some(&fu), Some(&lu), Some(&fe), Some(&le)) = (
                walker.first_use.get(&var_idx),
                walker.last_use.get(&var_idx),
                walker.first_epoch.get(&var_idx),
                walker.last_epoch.get(&var_idx),
            ) {
                (fu, lu, fe, le)
            } else {
                (0, 0, 0, 0)
            };
        intervals.push(SlmLifetimeInterval {
            var_id: var_idx as u32,
            name: name.clone(),
            first_use,
            last_use,
            barrier_epoch,
            last_barrier_epoch,
            size_bytes,
            align_bytes,
        });
    }

    let mut order: Vec<usize> = (0..intervals.len()).collect();
    order.sort_by(|&a, &b| {
        intervals[b]
            .size_bytes
            .cmp(&intervals[a].size_bytes)
            .then_with(|| intervals[a].barrier_epoch.cmp(&intervals[b].barrier_epoch))
            .then_with(|| intervals[a].var_id.cmp(&intervals[b].var_id))
    });

    let mut placed: Vec<(usize, u32, u32)> = Vec::with_capacity(intervals.len());
    let mut aliased_bytes = 0u32;
    for idx in order {
        let iv = &intervals[idx];
        let mut forbidden: Vec<(u32, u32)> = placed
            .iter()
            .filter(|(other_idx, _, _)| !iv.is_barrier_disjoint(&intervals[*other_idx]))
            .map(|(_, off, end)| (*off, *end))
            .collect();
        forbidden.sort_unstable();
        let mut candidate = 0u32;
        for (start, end) in forbidden {
            candidate = align_up(candidate, iv.align_bytes);
            let cand_end = candidate.saturating_add(iv.size_bytes);
            if cand_end <= start {
                break;
            }
            if candidate < end {
                candidate = end;
            }
        }
        candidate = align_up(candidate, iv.align_bytes);
        let end = candidate.saturating_add(iv.size_bytes);
        aliased_bytes = aliased_bytes.max(end);
        placed.push((idx, candidate, end));
    }

    if aliased_bytes > device_cap_bytes {
        return Err(SlmAliasingError::BudgetExceeded {
            required_bytes: aliased_bytes,
            cap_bytes: device_cap_bytes,
        });
    }

    let mut allocations = Vec::with_capacity(placed.len());
    for &(idx, offset_bytes, end) in &placed {
        let iv = &intervals[idx];
        let aliased_with = placed
            .iter()
            .filter(|&&(other_idx, o_start, o_end)| {
                other_idx != idx && offset_bytes < o_end && o_start < end
            })
            .map(|&(other_idx, _, _)| intervals[other_idx].var_id)
            .collect();
        allocations.push(SlmAllocation {
            var_id: iv.var_id,
            name: iv.name.clone(),
            offset_bytes,
            size_bytes: iv.size_bytes,
            align_bytes: iv.align_bytes,
            aliased_with,
        });
    }
    allocations.sort_by_key(|a| a.var_id);

    Ok(SlmAliasingPlan {
        device_cap_bytes,
        unaliased_bytes,
        aliased_bytes,
        saved_bytes: unaliased_bytes.saturating_sub(aliased_bytes),
        intervals,
        allocations,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "prism-validate")]
    #[test]
    fn aliases_barrier_separated_workgroup_slabs_to_zero() {
        let src = r#"
            var<workgroup> phase_a: array<f32, 2048>;
            var<workgroup> phase_b: array<f32, 2048>;
            @group(0) @binding(0) var<storage, read_write> out_buf: array<f32>;

            fn write_phase_a(i: u32, v: f32) {
                phase_a[i] = v;
            }

            @compute @workgroup_size(64)
            fn main(@builtin(local_invocation_index) idx: u32) {
                write_phase_a(idx, f32(idx));
                out_buf[idx] = phase_a[idx];
                workgroupBarrier();
                phase_b[idx] = out_buf[idx] * 2.0;
                out_buf[idx] = phase_b[idx];
            }
        "#;
        let module = prism::front::wgsl::parse_str(src).unwrap();
        let plan = plan_slm_aliasing(&module, SLM_CAP_16KB).unwrap();
        assert_eq!(plan.unaliased_bytes, 16 * 1024);
        assert_eq!(plan.aliased_bytes, 8 * 1024);
        assert_eq!(plan.saved_bytes, 8 * 1024);
        assert_eq!(plan.offset_of("phase_a"), Some(0));
        assert_eq!(plan.offset_of("phase_b"), Some(0));
    }

    #[cfg(feature = "prism-validate")]
    #[test]
    fn rejects_overlapping_slm_exceeding_device_cap() {
        let src = r#"
            var<workgroup> slab_a: array<f32, 2560>;
            var<workgroup> slab_b: array<f32, 2560>;
            @group(0) @binding(0) var<storage, read_write> out_buf: array<f32>;

            @compute @workgroup_size(64)
            fn main(@builtin(local_invocation_index) idx: u32) {
                slab_a[idx] = f32(idx);
                slab_b[idx] = f32(idx + 1u);
                out_buf[idx] = slab_a[idx] + slab_b[idx];
            }
        "#;
        let module = prism::front::wgsl::parse_str(src).unwrap();
        let err = plan_slm_aliasing(&module, SLM_CAP_16KB).unwrap_err();
        assert!(matches!(err, SlmAliasingError::BudgetExceeded { .. }));
    }
}
