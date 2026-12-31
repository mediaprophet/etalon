//! Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.
//! Anvil VGPR-driven interval checkpoint planner for reverse-mode autodiff.

use std::collections::BTreeSet;

use crate::anvil_profile::AnvilCapabilityProfile;

use super::{AutodiffError, CheckpointPlan, CheckpointSegment, DiffGraph, NodeId};

pub const BASE_VJP_VGPRS: u16 = 12;
pub const OP_SCRATCH_VGPRS: u16 = 0;
pub const RDNA_TARGET_VGPR_BUDGET: u16 = 40;
pub const RDNA_VGPR_POOL_PER_SIMD: u16 = 256;
pub const RDNA_VGPR_GRANULARITY: u16 = 4;
pub const RDNA_MAX_WAVES_PER_SIMD: u16 = 16;

pub(crate) struct SegmentLiveness {
    pub needed: Vec<bool>,
    pub last_fwd_use: Vec<Option<usize>>,
    pub min_rev_use: Vec<Option<usize>>,
}

pub fn default_vgpr_budget(profile: &AnvilCapabilityProfile) -> u16 {
    if !profile.is_valid() {
        return 0;
    }
    if profile.tbdr_tile_budget == 0
        && profile.subgroup_width >= 32
        && profile.max_vgprs_per_thread >= RDNA_TARGET_VGPR_BUDGET
        && profile.max_vgprs_per_thread <= 64
    {
        RDNA_TARGET_VGPR_BUDGET
    } else {
        profile.max_vgprs_per_thread
    }
}

pub fn estimate_waves_per_simd(vgprs_per_thread: u16, profile: &AnvilCapabilityProfile) -> u16 {
    if vgprs_per_thread == 0 {
        return RDNA_MAX_WAVES_PER_SIMD;
    }
    let pool = if profile.max_vgprs_per_thread > 64 {
        profile.max_vgprs_per_thread.saturating_mul(4).max(RDNA_VGPR_POOL_PER_SIMD)
    } else {
        RDNA_VGPR_POOL_PER_SIMD
    };
    let aligned = vgprs_per_thread.div_ceil(RDNA_VGPR_GRANULARITY).saturating_mul(RDNA_VGPR_GRANULARITY);
    if aligned == 0 {
        return RDNA_MAX_WAVES_PER_SIMD;
    }
    (pool / aligned).min(RDNA_MAX_WAVES_PER_SIMD)
}

pub(crate) fn compute_consumers(graph: &DiffGraph) -> Vec<Vec<usize>> {
    let mut consumers = vec![Vec::new(); graph.nodes.len()];
    for (idx, op) in graph.nodes.iter().enumerate() {
        op.visit_operands(|id| consumers[id.index()].push(idx));
    }
    consumers
}

fn build_segments(node_count: usize, seg_count: usize) -> Vec<CheckpointSegment> {
    if node_count == 0 {
        return Vec::new();
    }
    let m = seg_count.clamp(1, node_count);
    let (base, rem) = (node_count / m, node_count % m);
    let (mut segments, mut start) = (Vec::with_capacity(m), 0);
    for k in 0..m {
        let end = start + base + usize::from(k < rem);
        if start < end {
            segments.push(CheckpointSegment { start, end });
        }
        start = end;
    }
    segments
}

pub(crate) fn compute_segment_liveness(
    graph: &DiffGraph,
    seg: CheckpointSegment,
    saved_mask: &[bool],
) -> SegmentLiveness {
    let mut needed = vec![false; seg.end];
    for i in seg.start..seg.end {
        if graph.nodes[i].is_leaf() {
            continue;
        }
        if !saved_mask[i] && graph.nodes[i].needs_primal_output_in_vjp() {
            needed[i] = true;
        }
        graph.nodes[i].visit_operands(|op| {
            let idx = op.index();
            if !graph.nodes[idx].is_leaf() && !saved_mask[idx] {
                needed[idx] = true;
            }
        });
    }
    for j in (0..seg.end).rev() {
        if needed[j] {
            graph.nodes[j].visit_operands(|op| { let idx = op.index(); if !graph.nodes[idx].is_leaf() && !saved_mask[idx] { needed[idx] = true; } });
        }
    }
    let (mut last_fwd_use, mut min_rev_use) = (vec![None; seg.end], vec![None; seg.end]);
    for i in seg.start..seg.end {
        if needed[i] && graph.nodes[i].needs_primal_output_in_vjp() { min_rev_use[i] = Some(i); }
        graph.nodes[i].visit_operands(|op| { let idx = op.index(); if needed[idx] { min_rev_use[idx] = Some(min_rev_use[idx].map_or(i, |cur| cur.min(i))); } });
    }
    for j in 0..seg.end {
        if needed[j] {
            graph.nodes[j].visit_operands(|op| { let idx = op.index(); if needed[idx] { last_fwd_use[idx] = Some(j); } });
        }
    }
    SegmentLiveness { needed, last_fwd_use, min_rev_use }
}

fn simulate_peak_slots_and_recompute(
    graph: &DiffGraph,
    consumers: &[Vec<usize>],
    segments: &[CheckpointSegment],
    saved_mask: &[bool],
) -> (usize, usize) {
    let n = graph.nodes.len();
    let in_grad_slots = graph.num_inputs;
    let mut is_out = vec![false; n];
    for o in &graph.outputs {
        is_out[o.index()] = true;
    }
    let (mut saved_total, mut fwd_last_use) = (0usize, vec![None; n]);
    for (i, cons) in consumers.iter().enumerate() {
        if !graph.nodes[i].is_leaf() {
            if saved_mask[i] {
                saved_total += 1;
            }
            fwd_last_use[i] = cons.iter().copied().max();
        }
    }

    let (mut fwd_live_saved, mut fwd_temp_count, mut peak_slots) = (0usize, 0usize, 0usize);
    let mut fwd_temp_live = vec![false; n];
    for i in 0..n {
        if !graph.nodes[i].is_leaf() {
            if saved_mask[i] {
                fwd_live_saved += 1;
            } else {
                fwd_temp_live[i] = true;
                fwd_temp_count += 1;
            }
        }
        peak_slots = peak_slots.max(fwd_live_saved + fwd_temp_count);
        graph.nodes[i].visit_operands(|op| {
            let idx = op.index();
            if fwd_temp_live[idx] && fwd_last_use[idx] == Some(i) {
                fwd_temp_live[idx] = false;
                fwd_temp_count -= 1;
            }
        });
    }

    let (mut saved_alive, mut adj_live, mut adj_count) = (saved_total, vec![false; n], 0usize);
    for &o in &graph.outputs {
        let idx = o.index();
        if !graph.nodes[idx].is_leaf() && !adj_live[idx] {
            adj_live[idx] = true;
            adj_count += 1;
        }
    }
    peak_slots = peak_slots.max(saved_alive + adj_count + in_grad_slots);

    let (mut recompute_ops, mut recon_live) = (0usize, vec![false; n]);
    for seg in segments.iter().rev() {
        let lv = compute_segment_liveness(graph, *seg, saved_mask);
        recon_live.fill(false);
        let mut recon_count = 0usize;
        for j in 0..seg.end {
            if !lv.needed[j] {
                continue;
            }
            recompute_ops += 1;
            recon_live[j] = true;
            recon_count += 1;
            peak_slots = peak_slots.max(saved_alive + recon_count + adj_count + in_grad_slots);
            graph.nodes[j].visit_operands(|op| {
                let idx = op.index();
                if recon_live[idx] && lv.min_rev_use[idx].is_none() && lv.last_fwd_use[idx] == Some(j) {
                    recon_live[idx] = false;
                    recon_count -= 1;
                }
            });
        }
        for i in (seg.start..seg.end).rev() {
            if (adj_live[i] || is_out[i]) && !graph.nodes[i].is_leaf() {
                graph.nodes[i].visit_operands(|op| { let idx = op.index(); if !graph.nodes[idx].is_leaf() && !adj_live[idx] { adj_live[idx] = true; adj_count += 1; } });
            }
            peak_slots = peak_slots.max(saved_alive + recon_count + adj_count + in_grad_slots);
            if recon_live[i] && lv.min_rev_use[i].is_none_or(|m| m >= i) { recon_live[i] = false; recon_count -= 1; }
            graph.nodes[i].visit_operands(|op| { let idx = op.index(); if recon_live[idx] && lv.min_rev_use[idx] == Some(i) { recon_live[idx] = false; recon_count -= 1; } });
            if saved_mask[i] { saved_alive -= 1; }
            if adj_live[i] { adj_live[i] = false; adj_count -= 1; }
        }
    }
    (peak_slots, recompute_ops)
}

#[inline]
fn vgprs_for_slots(peak_slots: usize) -> u16 {
    BASE_VJP_VGPRS
        .saturating_add(OP_SCRATCH_VGPRS)
        .saturating_add(peak_slots.min(u16::MAX as usize) as u16)
}

fn build_plan(
    graph: &DiffGraph,
    consumers: &[Vec<usize>],
    segments: Vec<CheckpointSegment>,
    saved_mask: &[bool],
    profile: &AnvilCapabilityProfile,
    max_vgpr_budget: u16,
) -> CheckpointPlan {
    let (peak_slots, recompute_ops) =
        simulate_peak_slots_and_recompute(graph, consumers, &segments, saved_mask);
    let est_vgprs = vgprs_for_slots(peak_slots);
    let (mut saved_nodes, mut recompute_nodes) = (Vec::new(), Vec::new());
    for (i, op) in graph.nodes.iter().enumerate() {
        if !op.is_leaf() {
            if saved_mask[i] { saved_nodes.push(NodeId(i as u32)); } else { recompute_nodes.push(NodeId(i as u32)); }
        }
    }
    CheckpointPlan {
        recompute_nodes,
        saved_nodes,
        segments,
        max_vgpr_budget,
        estimated_peak_vgprs: est_vgprs,
        estimated_waves_per_simd: estimate_waves_per_simd(est_vgprs, profile),
        estimated_recompute_ops: recompute_ops,
        spills_to_global: est_vgprs > max_vgpr_budget,
    }
}

/// Builds an informational full-tape plan for before/after telemetry; may set `spills_to_global`.
pub fn plan_uncheckpointed(
    graph: &DiffGraph,
    profile: &AnvilCapabilityProfile,
) -> Result<CheckpointPlan, AutodiffError> {
    graph.validate()?;
    let consumers = compute_consumers(graph);
    let saved_mask: Vec<bool> = graph.nodes.iter().map(|op| !op.is_leaf()).collect();
    let segs = vec![CheckpointSegment { start: 0, end: graph.nodes.len() }];
    Ok(build_plan(graph, &consumers, segs, &saved_mask, profile, default_vgpr_budget(profile)))
}

pub fn plan_checkpoints(
    graph: &DiffGraph,
    profile: &AnvilCapabilityProfile,
) -> Result<CheckpointPlan, AutodiffError> {
    plan_checkpoints_with_budget(graph, profile, default_vgpr_budget(profile))
}

pub fn plan_checkpoints_with_budget(
    graph: &DiffGraph,
    profile: &AnvilCapabilityProfile,
    max_vgpr_budget: u16,
) -> Result<CheckpointPlan, AutodiffError> {
    graph.validate()?;
    if max_vgpr_budget <= BASE_VJP_VGPRS {
        return Err(AutodiffError::VgprBudgetExceeded {
            required: BASE_VJP_VGPRS.saturating_add(1),
            budget: max_vgpr_budget,
        });
    }
    let n = graph.nodes.len();
    let consumers = compute_consumers(graph);
    let full = plan_uncheckpointed(graph, profile)?;
    if full.estimated_peak_vgprs <= max_vgpr_budget {
        let mut p = full;
        p.max_vgpr_budget = max_vgpr_budget;
        p.spills_to_global = false;
        return Ok(p);
    }

    let isqrt = (n as f64).sqrt().ceil() as usize;
    let mut seg_candidates = BTreeSet::new();
    for c in [1usize, 2, 3, 4, 6, 8, 10, 12, 16, 24, 32, isqrt, isqrt.saturating_mul(2), n / 4, n / 2, n] {
        if c >= 1 && c <= n {
            seg_candidates.insert(c);
        }
    }
    let limit = if n > 512 { 16 } else { usize::MAX };
    let (mut seg_of, mut best_feasible, mut min_seen) = (vec![0usize; n], None::<CheckpointPlan>, full.estimated_peak_vgprs);

    for m in seg_candidates.into_iter().take(limit) {
        let segments = build_segments(n, m);
        for (k, seg) in segments.iter().enumerate() {
            seg_of[seg.start..seg.end].fill(k);
        }
        let mut frontier: Vec<(usize, usize)> = graph
            .nodes
            .iter()
            .enumerate()
            .filter_map(|(i, op)| {
                if op.is_leaf() { return None; }
                let cross = consumers[i].iter().filter(|&&c| seg_of[c] > seg_of[i]).count();
                (cross > 0).then_some((cross, i))
            })
            .collect();
        frontier.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let f_len = frontier.len();
        let mut keep_counts = BTreeSet::new();
        for k in [f_len, f_len * 3 / 4, f_len / 2, f_len / 4, f_len / 8, 8, 4, 2, 1, 0] {
            if k <= f_len {
                keep_counts.insert(k);
            }
        }
        for keep in keep_counts {
            let mut saved_mask = vec![false; n];
            for &(_, idx) in frontier.iter().take(keep) {
                saved_mask[idx] = true;
            }
            let cand = build_plan(graph, &consumers, segments.clone(), &saved_mask, profile, max_vgpr_budget);
            min_seen = min_seen.min(cand.estimated_peak_vgprs);
            if cand.estimated_peak_vgprs <= max_vgpr_budget {
                let key = (cand.estimated_recompute_ops, cand.estimated_peak_vgprs, cand.saved_nodes.len());
                if best_feasible.as_ref().is_none_or(|cur| key < (cur.estimated_recompute_ops, cur.estimated_peak_vgprs, cur.saved_nodes.len())) {
                    best_feasible = Some(cand);
                }
            }
        }
    }
    best_feasible.ok_or(AutodiffError::VgprBudgetExceeded {
        required: min_seen,
        budget: max_vgpr_budget,
    })
}

pub fn validate_plan(graph: &DiffGraph, plan: &CheckpointPlan) -> Result<Vec<bool>, AutodiffError> {
    graph.validate()?;
    let n = graph.nodes.len();
    if plan.segments.is_empty() && n > 0 {
        return Err(AutodiffError::InvalidCheckpointPlan("empty segments".to_string()));
    }
    let mut cursor = 0usize;
    for seg in &plan.segments {
        if seg.start != cursor || seg.end <= seg.start || seg.end > n {
            return Err(AutodiffError::InvalidCheckpointPlan(format!("invalid segment [{}..{}] at {cursor}", seg.start, seg.end)));
        }
        cursor = seg.end;
    }
    if cursor != n {
        return Err(AutodiffError::InvalidCheckpointPlan("segments do not cover all nodes".to_string()));
    }
    let (mut seen, mut saved_mask) = (vec![0u8; n], vec![false; n]);
    for (tag, list, is_saved) in [(1u8, &plan.saved_nodes, true), (2u8, &plan.recompute_nodes, false)] {
        for id in list {
            let idx = id.index();
            if idx >= n || graph.nodes[idx].is_leaf() || seen[idx] != 0 {
                return Err(AutodiffError::InvalidCheckpointPlan(format!("invalid or duplicate node {idx}")));
            }
            seen[idx] = tag;
            saved_mask[idx] = is_saved;
        }
    }
    if let Some((idx, _)) = graph.nodes.iter().enumerate().find(|(i, op)| !op.is_leaf() && seen[*i] == 0) {
        return Err(AutodiffError::InvalidCheckpointPlan(format!("non-leaf node {idx} omitted from checkpoint plan")));
    }
    let (peak_slots, recompute_ops) =
        simulate_peak_slots_and_recompute(graph, &compute_consumers(graph), &plan.segments, &saved_mask);
    let expected_vgprs = vgprs_for_slots(peak_slots);
    let expected_spills = expected_vgprs > plan.max_vgpr_budget;
    if plan.estimated_peak_vgprs != expected_vgprs
        || plan.estimated_recompute_ops != recompute_ops
        || plan.spills_to_global != expected_spills
    {
        return Err(AutodiffError::InvalidCheckpointPlan(format!(
            "plan estimate mismatch: peak={} (expected {expected_vgprs}), recompute={} (expected {recompute_ops}), spills={} (expected {expected_spills})",
            plan.estimated_peak_vgprs, plan.estimated_recompute_ops, plan.spills_to_global
        )));
    }
    if expected_spills {
        return Err(AutodiffError::VgprBudgetExceeded {
            required: expected_vgprs,
            budget: plan.max_vgpr_budget,
        });
    }
    Ok(saved_mask)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::autodiff::{differentiate, emit_wgsl_derivative, AdjointMode, DiffGraphBuilder, DiffOp};

    fn build_deep_thermal_chain(steps: usize, denom_input: bool) -> DiffGraph {
        let mut b = DiffGraphBuilder::new();
        let (mut t, t_amb) = (b.input(), b.input());
        let denom = if denom_input { b.input() } else { b.constant(2.0) };
        let (k_rad, k_conv, dt, four, one) = (b.constant(5.670374419e-8), b.constant(0.08), b.constant(0.005), b.constant(4.0), b.constant(1.0));
        for _ in 0..steps {
            let (t4, a4) = (b.pow(t, four), b.pow(t_amb, four));
            let (diff4, dt_amb) = (b.sub(t4, a4), b.sub(t, t_amb));
            let (rad, conv) = (b.mul(k_rad, diff4), b.mul(k_conv, dt_amb));
            let flux = b.add(rad, conv);
            let delta = b.mul(dt, flux);
            let next = b.sub(t, delta);
            t = b.mul(next, one);
        }
        let err = b.sub(t, t_amb);
        let err2 = b.mul(err, err);
        let loss = b.div(err2, denom);
        b.finish(vec![loss]).unwrap()
    }

    #[test]
    fn rdna_checkpoint_plan_achieves_target_vgpr_and_wave_occupancy() {
        let g = build_deep_thermal_chain(10, true);
        let rdna = AnvilCapabilityProfile::rdna_class();
        let unchk = plan_uncheckpointed(&g, &rdna).unwrap();
        let chk = plan_checkpoints(&g, &rdna).unwrap();
        let inputs = [320.0, 290.0, 2.0];
        let full = differentiate(&g, AdjointMode::ReverseVjp, &inputs, &[1.0], None).unwrap();
        let chkp = differentiate(&g, AdjointMode::ReverseVjp, &inputs, &[1.0], Some(&chk)).unwrap();
        for k in 0..3 {
            let mut seed = [0.0; 3];
            seed[k] = 1.0;
            let jvp = differentiate(&g, AdjointMode::ForwardJvp, &inputs, &seed, None).unwrap();
            assert!((full.derivatives[k] - chkp.derivatives[k]).abs() <= 1.0e-12);
            assert!((full.derivatives[k] - jvp.derivatives[0]).abs() <= 1.0e-12);
        }
        let wgsl = emit_wgsl_derivative(&g, AdjointMode::ReverseVjp, "cs_thermal_vjp", Some(&chk)).unwrap();
        assert!(wgsl.contains("fn cs_thermal_vjp"));
        assert!(chkp.peak_live_slots + (BASE_VJP_VGPRS as usize) <= chk.estimated_peak_vgprs as usize);
        println!(
            "RDNA thermal-10 telemetry: unchk_vgprs={} unchk_waves={} unchk_saved={} unchk_spills={} | chk_vgprs={} chk_waves={} chk_saved={} chk_recompute={} chk_runtime_slots={} chk_spills={}",
            unchk.estimated_peak_vgprs, unchk.estimated_waves_per_simd, unchk.saved_nodes.len(), unchk.spills_to_global,
            chk.estimated_peak_vgprs, chk.estimated_waves_per_simd, chk.saved_nodes.len(), chk.recompute_nodes.len(),
            chkp.peak_live_slots, chk.spills_to_global
        );
        assert!(unchk.estimated_peak_vgprs >= 90 && unchk.estimated_waves_per_simd == 2 && unchk.spills_to_global);
        assert!(chk.estimated_peak_vgprs <= RDNA_TARGET_VGPR_BUDGET && chk.estimated_waves_per_simd >= 6 && !chk.spills_to_global);
        assert!(!chk.recompute_nodes.is_empty() && chk.saved_nodes.len() < unchk.saved_nodes.len());
        assert_eq!(chk, plan_checkpoints(&g, &rdna).unwrap());
    }

    #[test]
    fn rejects_tight_budget_cyclic_overbudget_forged_and_counts_in_grads() {
        let g = build_deep_thermal_chain(8, false);
        let rdna = AnvilCapabilityProfile::rdna_class();
        assert!(matches!(plan_checkpoints_with_budget(&g, &rdna, 10), Err(AutodiffError::VgprBudgetExceeded { .. })));
        let unchk = plan_uncheckpointed(&g, &rdna).unwrap();
        assert!(matches!(validate_plan(&g, &unchk), Err(AutodiffError::VgprBudgetExceeded { .. })));

        let mut forged = plan_checkpoints(&g, &rdna).unwrap();
        forged.estimated_peak_vgprs = 1;
        forged.spills_to_global = false;
        assert!(matches!(validate_plan(&g, &forged), Err(AutodiffError::InvalidCheckpointPlan(_))));

        let cyclic = DiffGraph { num_inputs: 1, nodes: vec![DiffOp::Neg(NodeId(0))], outputs: vec![NodeId(0)] };
        assert!(matches!(validate_plan(&cyclic, &forged), Err(AutodiffError::CycleDetected { .. })));

        let mut b = DiffGraphBuilder::new();
        let mut acc = b.input();
        for _ in 1..32 {
            let x = b.input();
            acc = b.add(acc, x);
        }
        let wide = b.finish(vec![acc]).unwrap();
        assert!(matches!(plan_checkpoints_with_budget(&wide, &rdna, 40), Err(AutodiffError::VgprBudgetExceeded { .. })));
        let wide_plan = plan_checkpoints_with_budget(&wide, &rdna, 64).unwrap();
        let res = differentiate(&wide, AdjointMode::ReverseVjp, &[1.0; 32], &[1.0], Some(&wide_plan)).unwrap();
        assert!(res.peak_live_slots + (BASE_VJP_VGPRS as usize) <= wide_plan.estimated_peak_vgprs as usize);
        assert!(wide_plan.estimated_peak_vgprs >= BASE_VJP_VGPRS + 32);
    }
}
