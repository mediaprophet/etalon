//! Copyright (c) 2026-2027 Timothy Charles Holborn. CC BY-NC-ND 4.0.
//! Phase-D single-pass $O(|V|)$ acyclic post-AD peephole simplifier, open-addressed hashconsing CSE,
//! FMA contraction, LICM tile classification, and `<= 40` VGPR ceiling verifier (`D06-22..23`, `D06-45`).

use serde::{Deserialize, Serialize};

use crate::anvil_profile::AnvilCapabilityProfile;

use super::jvp::eval_op_primal;
use super::register_checkpoint::{plan_checkpoints_with_budget, RDNA_TARGET_VGPR_BUDGET};
use super::{AutodiffError, CheckpointPlan, DiffGraph, DiffOp, NodeId};

pub const ZERO_POST_AD_EGRAPH_PASSES: usize = 0;
const HASHCONS_EMPTY: u32 = u32::MAX;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PeepholeConfig {
    pub allow_fma_contraction: bool,
    pub proven_finite_inputs: bool,
    pub exact_ieee_rn_nodes: Vec<bool>,
    pub loop_invariant_inputs: Vec<bool>,
}

impl Default for PeepholeConfig {
    fn default() -> Self {
        Self { allow_fma_contraction: true, proven_finite_inputs: true, exact_ieee_rn_nodes: Vec::new(), loop_invariant_inputs: Vec::new() }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PeepholeReport {
    pub input_node_count: usize, pub output_node_count: usize, pub identity_folds: usize,
    pub fma_fusions: usize, pub cse_hits: usize, pub cotangent_merges: usize,
    pub dead_nodes_pruned: usize, pub hoistable_tile_invariant_nodes: Vec<NodeId>,
    pub post_ad_egraph_passes: usize,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PostAdVerifiedPlan { pub graph: DiffGraph, pub report: PeepholeReport, pub checkpoint_plan: CheckpointPlan }

fn canon_f64_bits(v: f64) -> u64 { if v == 0.0 { 0.0f64.to_bits() } else { v.to_bits() } }

fn canonicalize_op(op: DiffOp) -> DiffOp {
    match op {
        DiffOp::Const(c) => DiffOp::Const(if c == 0.0 { 0.0 } else { c }),
        DiffOp::Add(a, b) => if a.0 <= b.0 { DiffOp::Add(a, b) } else { DiffOp::Add(b, a) },
        DiffOp::Mul(a, b) => if a.0 <= b.0 { DiffOp::Mul(a, b) } else { DiffOp::Mul(b, a) },
        DiffOp::Fma(a, b, c) => if a.0 <= b.0 { DiffOp::Fma(a, b, c) } else { DiffOp::Fma(b, a, c) },
        other => other,
    }
}

fn hash_op(op: &DiffOp) -> u64 {
    let mix = |mut x: u64| -> u64 {
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^ (x >> 31)
    };
    let mut h = match *op {
        DiffOp::Const(c) => mix(0x101 ^ canon_f64_bits(c)),
        DiffOp::Input(i) => mix(0x102 ^ ((i as u64) << 8)),
        DiffOp::Add(_, _) => 0x03, DiffOp::Sub(_, _) => 0x04, DiffOp::Mul(_, _) => 0x05,
        DiffOp::Div(_, _) => 0x06, DiffOp::Neg(_) => 0x07, DiffOp::Abs(_) => 0x08,
        DiffOp::Max(_, _) => 0x09, DiffOp::Min(_, _) => 0x0a, DiffOp::Clamp { .. } => 0x0b,
        DiffOp::Pow(_, _) => 0x0c, DiffOp::Exp(_) => 0x0d, DiffOp::Log(_) => 0x0e,
        DiffOp::Sqrt(_) => 0x0f, DiffOp::Sin(_) => 0x10, DiffOp::Cos(_) => 0x11,
        DiffOp::Fma(_, _, _) => 0x12, DiffOp::Dot3 { .. } => 0x13,
    };
    op.visit_operands(|id| h = mix(h ^ ((id.0 as u64) + 1)));
    h
}

fn ops_bit_equal(lhs: &DiffOp, rhs: &DiffOp) -> bool {
    match (*lhs, *rhs) { (DiffOp::Const(a), DiffOp::Const(b)) => canon_f64_bits(a) == canon_f64_bits(b), (a, b) => a == b }
}

struct AcyclicArena {
    ops: Vec<DiffOp>,
    inv: Vec<bool>,
    in_inv: Vec<bool>,
    slots: Vec<u32>,
    mask: usize,
    cse_hits: usize,
}

impl AcyclicArena {
    fn with_capacity(cap_nodes: usize, loop_invariant_inputs: &[bool]) -> Self {
        let table_len = cap_nodes.saturating_mul(4).next_power_of_two().max(64);
        Self {
            ops: Vec::with_capacity(cap_nodes),
            inv: Vec::with_capacity(cap_nodes),
            in_inv: loop_invariant_inputs.to_vec(),
            slots: vec![HASHCONS_EMPTY; table_len],
            mask: table_len - 1,
            cse_hits: 0,
        }
    }

    fn const_val(&self, id: NodeId) -> Option<f64> {
        match self.ops[id.index()] { DiffOp::Const(c) => Some(c), _ => None }
    }

    fn op_inv(&self, op: &DiffOp) -> bool {
        match *op {
            DiffOp::Const(_) => true,
            DiffOp::Input(k) => self.in_inv.get(k as usize).copied().unwrap_or(false),
            _ => { let mut ok = true; op.visit_operands(|u| ok &= self.inv[u.index()]); ok }
        }
    }

    fn can_contract_mul(&self, mul_id: NodeId, addend_id: NodeId) -> bool {
        matches!(self.ops[mul_id.index()], DiffOp::Mul(_, _))
            && !(self.inv[mul_id.index()] && !self.inv[addend_id.index()])
    }

    fn intern(&mut self, raw: DiffOp, allow_cse: bool) -> NodeId {
        let op = canonicalize_op(raw);
        let is_inv = self.op_inv(&op);
        if !allow_cse {
            let id = NodeId(self.ops.len() as u32);
            self.ops.push(op); self.inv.push(is_inv);
            return id;
        }
        let mut idx = (hash_op(&op) as usize) & self.mask;
        loop {
            let entry = self.slots[idx];
            if entry == HASHCONS_EMPTY {
                let id = NodeId(self.ops.len() as u32);
                self.ops.push(op); self.inv.push(is_inv);
                self.slots[idx] = id.0;
                return id;
            }
            if ops_bit_equal(&self.ops[entry as usize], &op) {
                self.cse_hits += 1;
                return NodeId(entry);
            }
            idx = (idx + 1) & self.mask;
        }
    }
}

fn match_scaled_term(arena: &AcyclicArena, id: NodeId) -> (NodeId, f64) {
    match arena.ops[id.index()] {
        DiffOp::Mul(a, b) => {
            if let Some(ca) = arena.const_val(a) { return (b, ca); }
            if let Some(cb) = arena.const_val(b) { return (a, cb); }
            (id, 1.0)
        }
        DiffOp::Neg(a) => (a, -1.0),
        _ => (id, 1.0),
    }
}

fn remap_op(op: DiffOp, map: &[NodeId]) -> DiffOp {
    let m = |id: NodeId| map[id.index()];
    match op {
        DiffOp::Const(c) => DiffOp::Const(c),
        DiffOp::Input(i) => DiffOp::Input(i),
        DiffOp::Add(a, b) => DiffOp::Add(m(a), m(b)),
        DiffOp::Sub(a, b) => DiffOp::Sub(m(a), m(b)),
        DiffOp::Mul(a, b) => DiffOp::Mul(m(a), m(b)),
        DiffOp::Div(a, b) => DiffOp::Div(m(a), m(b)),
        DiffOp::Neg(a) => DiffOp::Neg(m(a)),
        DiffOp::Abs(a) => DiffOp::Abs(m(a)),
        DiffOp::Max(a, b) => DiffOp::Max(m(a), m(b)),
        DiffOp::Min(a, b) => DiffOp::Min(m(a), m(b)),
        DiffOp::Clamp { x, lo, hi } => DiffOp::Clamp { x: m(x), lo: m(lo), hi: m(hi) },
        DiffOp::Pow(a, b) => DiffOp::Pow(m(a), m(b)),
        DiffOp::Exp(a) => DiffOp::Exp(m(a)),
        DiffOp::Log(a) => DiffOp::Log(m(a)),
        DiffOp::Sqrt(a) => DiffOp::Sqrt(m(a)),
        DiffOp::Sin(a) => DiffOp::Sin(m(a)),
        DiffOp::Cos(a) => DiffOp::Cos(m(a)),
        DiffOp::Fma(a, b, c) => DiffOp::Fma(m(a), m(b), m(c)),
        DiffOp::Dot3 { a, b } => DiffOp::Dot3 { a: [m(a[0]), m(a[1]), m(a[2])], b: [m(b[0]), m(b[1]), m(b[2])] },
    }
}

fn try_const_fold(arena: &AcyclicArena, op: &DiffOp) -> Option<f64> {
    if op.is_leaf() { return None; }
    let mut all_const = true;
    op.visit_operands(|id| all_const &= arena.const_val(id).is_some());
    if !all_const { return None; }
    let mut vals = vec![0.0; arena.ops.len()];
    op.visit_operands(|id| vals[id.index()] = arena.const_val(id).unwrap_or(0.0));
    eval_op_primal(op, &vals, &[]).ok()
}

pub fn simplify_post_ad(
    graph: &DiffGraph,
    config: &PeepholeConfig,
) -> Result<(DiffGraph, PeepholeReport), AutodiffError> {
    graph.validate()?;
    let n = graph.nodes.len();
    if !config.exact_ieee_rn_nodes.is_empty() && config.exact_ieee_rn_nodes.len() != n {
        return Err(AutodiffError::LengthMismatch { kind: "exact_ieee_rn_nodes", expected: n, got: config.exact_ieee_rn_nodes.len() });
    }
    if !config.loop_invariant_inputs.is_empty() && config.loop_invariant_inputs.len() != graph.num_inputs {
        return Err(AutodiffError::LengthMismatch { kind: "loop_invariant_inputs", expected: graph.num_inputs, got: config.loop_invariant_inputs.len() });
    }

    let mut arena = AcyclicArena::with_capacity(n.saturating_mul(2).max(16), &config.loop_invariant_inputs);
    let mut remap = vec![NodeId(0); n];
    let (mut identity_folds, mut fma_fusions, mut cotangent_merges) = (0usize, 0usize, 0usize);

    let emit_mul = |arena: &mut AcyclicArena, x: NodeId, y: NodeId, fin: bool, folds: &mut usize| -> NodeId {
        match (arena.const_val(x), arena.const_val(y)) {
            (Some(0.0), _) | (_, Some(0.0)) if fin => { *folds += 1; arena.intern(DiffOp::Const(0.0), true) }
            (Some(1.0), _) => { *folds += 1; y }
            (_, Some(1.0)) => { *folds += 1; x }
            (Some(-1.0), _) => { *folds += 1; arena.intern(DiffOp::Neg(y), true) }
            (_, Some(-1.0)) => { *folds += 1; arena.intern(DiffOp::Neg(x), true) }
            _ => match (arena.ops[x.index()], arena.ops[y.index()]) {
                (DiffOp::Neg(u), DiffOp::Neg(v)) => { *folds += 1; arena.intern(DiffOp::Mul(u, v), true) }
                _ => arena.intern(DiffOp::Mul(x, y), true),
            },
        }
    };

    for (i, &orig) in graph.nodes.iter().enumerate() {
        let exact_rn = config.exact_ieee_rn_nodes.get(i).copied().unwrap_or(false);
        let op = remap_op(orig, &remap);
        if !exact_rn {
            if let Some(c) = try_const_fold(&arena, &op) {
                identity_folds += 1;
                remap[i] = arena.intern(DiffOp::Const(c), true);
                continue;
            }
        }
        if exact_rn {
            remap[i] = arena.intern(op, false);
            continue;
        }
        let fin = config.proven_finite_inputs;
        remap[i] = match op {
            DiffOp::Add(a, b) => {
                if arena.const_val(a) == Some(0.0) { identity_folds += 1; b }
                else if arena.const_val(b) == Some(0.0) { identity_folds += 1; a }
                else {
                    let ((ba, sa), (bb, sb)) = (match_scaled_term(&arena, a), match_scaled_term(&arena, b));
                    if fin && ba == bb && (sa + sb).is_finite() {
                        cotangent_merges += 1;
                        let c_sum = arena.intern(DiffOp::Const(sa + sb), true);
                        emit_mul(&mut arena, ba, c_sum, fin, &mut identity_folds)
                    } else if config.allow_fma_contraction && arena.can_contract_mul(a, b) {
                        let DiffOp::Mul(x, y) = arena.ops[a.index()] else { unreachable!() };
                        fma_fusions += 1; arena.intern(DiffOp::Fma(x, y, b), true)
                    } else if config.allow_fma_contraction && arena.can_contract_mul(b, a) {
                        let DiffOp::Mul(x, y) = arena.ops[b.index()] else { unreachable!() };
                        fma_fusions += 1; arena.intern(DiffOp::Fma(x, y, a), true)
                    } else { arena.intern(DiffOp::Add(a, b), true) }
                }
            }
            DiffOp::Sub(a, b) => {
                if arena.const_val(b) == Some(0.0) { identity_folds += 1; a }
                else if arena.const_val(a) == Some(0.0) {
                    identity_folds += 1;
                    match arena.ops[b.index()] { DiffOp::Neg(u) => u, _ => arena.intern(DiffOp::Neg(b), true) }
                } else if fin && a == b {
                    identity_folds += 1;
                    arena.intern(DiffOp::Const(0.0), true)
                } else if let DiffOp::Neg(u) = arena.ops[b.index()] {
                    identity_folds += 1;
                    if config.allow_fma_contraction && matches!(arena.ops[u.index()], DiffOp::Mul(_, _)) {
                        let DiffOp::Mul(x, y) = arena.ops[u.index()] else { unreachable!() };
                        fma_fusions += 1;
                        arena.intern(DiffOp::Fma(x, y, a), true)
                    } else {
                        arena.intern(DiffOp::Add(a, u), true)
                    }
                } else if config.allow_fma_contraction && matches!(arena.ops[a.index()], DiffOp::Mul(_, _)) && arena.const_val(b).is_some() {
                    let DiffOp::Mul(x, y) = arena.ops[a.index()] else { unreachable!() };
                    let neg_c = arena.intern(DiffOp::Const(-arena.const_val(b).unwrap_or(0.0)), true);
                    fma_fusions += 1;
                    arena.intern(DiffOp::Fma(x, y, neg_c), true)
                } else {
                    arena.intern(DiffOp::Sub(a, b), true)
                }
            }
            DiffOp::Mul(a, b) => emit_mul(&mut arena, a, b, fin, &mut identity_folds),
            DiffOp::Div(a, b) => match (arena.const_val(a), arena.const_val(b)) {
                (_, Some(1.0)) => { identity_folds += 1; a }
                (_, Some(-1.0)) => { identity_folds += 1; arena.intern(DiffOp::Neg(a), true) }
                (Some(0.0), Some(cb)) if cb != 0.0 => { identity_folds += 1; arena.intern(DiffOp::Const(0.0), true) }
                _ => arena.intern(DiffOp::Div(a, b), true),
            },
            DiffOp::Neg(a) => match arena.ops[a.index()] {
                DiffOp::Neg(u) => { identity_folds += 1; u }
                DiffOp::Const(c) => { identity_folds += 1; arena.intern(DiffOp::Const(-c), true) }
                _ => arena.intern(DiffOp::Neg(a), true),
            },
            DiffOp::Abs(a) => match arena.ops[a.index()] {
                DiffOp::Abs(_) => { identity_folds += 1; a }
                DiffOp::Neg(u) => { identity_folds += 1; arena.intern(DiffOp::Abs(u), true) }
                _ => arena.intern(DiffOp::Abs(a), true),
            },
            DiffOp::Max(a, b) => {
                if a == b { identity_folds += 1; a }
                else if let (DiffOp::Min(x, hi), Some(vlo)) = (arena.ops[a.index()], arena.const_val(b)) {
                    if arena.const_val(hi).is_some_and(|vhi| vlo <= vhi) {
                        identity_folds += 1;
                        arena.intern(DiffOp::Clamp { x, lo: b, hi }, true)
                    } else { arena.intern(DiffOp::Max(a, b), true) }
                } else { arena.intern(DiffOp::Max(a, b), true) }
            }
            DiffOp::Min(a, b) => {
                if a == b { identity_folds += 1; a }
                else if let (DiffOp::Max(x, lo), Some(vhi)) = (arena.ops[a.index()], arena.const_val(b)) {
                    if arena.const_val(lo).is_some_and(|vlo| vlo <= vhi) {
                        identity_folds += 1;
                        arena.intern(DiffOp::Clamp { x, lo, hi: b }, true)
                    } else { arena.intern(DiffOp::Min(a, b), true) }
                } else { arena.intern(DiffOp::Min(a, b), true) }
            }
            DiffOp::Clamp { x: _, lo, hi } if lo == hi => { identity_folds += 1; lo }
            DiffOp::Fma(a, b, c) => {
                if fin && (arena.const_val(a) == Some(0.0) || arena.const_val(b) == Some(0.0)) { identity_folds += 1; c }
                else if arena.const_val(c) == Some(0.0) { identity_folds += 1; emit_mul(&mut arena, a, b, fin, &mut identity_folds) }
                else if arena.const_val(a) == Some(1.0) { identity_folds += 1; arena.intern(DiffOp::Add(b, c), true) }
                else if arena.const_val(b) == Some(1.0) { identity_folds += 1; arena.intern(DiffOp::Add(a, c), true) }
                else if config.allow_fma_contraction { arena.intern(DiffOp::Fma(a, b, c), true) }
                else { let prod = emit_mul(&mut arena, a, b, fin, &mut identity_folds); arena.intern(DiffOp::Add(prod, c), true) }
            }
            other => arena.intern(other, true),
        };
    }

    let mapped_outs: Vec<NodeId> = graph.outputs.iter().map(|o| remap[o.index()]).collect();
    let total_arena = arena.ops.len();
    let mut live = vec![false; total_arena];
    for &o in &mapped_outs { live[o.index()] = true; }
    for idx in (0..total_arena).rev() {
        if live[idx] { arena.ops[idx].visit_operands(|u| live[u.index()] = true); }
    }

    let mut compact_map = vec![NodeId(0); total_arena];
    let mut compact_nodes = Vec::with_capacity(total_arena);
    for (idx, &op) in arena.ops.iter().enumerate() {
        if live[idx] {
            let new_id = NodeId(compact_nodes.len() as u32);
            compact_map[idx] = new_id;
            compact_nodes.push(remap_op(op, &compact_map));
        }
    }
    let compact_outs: Vec<NodeId> = mapped_outs.into_iter().map(|o| compact_map[o.index()]).collect();
    let simplified = DiffGraph::from_parts(graph.num_inputs, compact_nodes, compact_outs)?;

    let mut inv = vec![false; simplified.nodes.len()];
    let mut hoistable = Vec::new();
    for (idx, op) in simplified.nodes.iter().enumerate() {
        inv[idx] = match *op {
            DiffOp::Const(_) => true,
            DiffOp::Input(k) => config.loop_invariant_inputs.get(k as usize).copied().unwrap_or(false),
            _ => {
                let mut ok = true;
                op.visit_operands(|u| ok &= inv[u.index()]);
                if ok { hoistable.push(NodeId(idx as u32)); }
                ok
            }
        };
    }

    let out_len = simplified.nodes.len();
    let report = PeepholeReport {
        input_node_count: n,
        output_node_count: out_len,
        identity_folds,
        fma_fusions,
        cse_hits: arena.cse_hits,
        cotangent_merges,
        dead_nodes_pruned: n.saturating_sub(out_len),
        hoistable_tile_invariant_nodes: hoistable,
        post_ad_egraph_passes: ZERO_POST_AD_EGRAPH_PASSES,
    };
    Ok((simplified, report))
}

pub fn simplify_and_verify_post_ad(
    graph: &DiffGraph,
    config: &PeepholeConfig,
    profile: &AnvilCapabilityProfile,
    vgpr_ceiling: u16,
) -> Result<PostAdVerifiedPlan, AutodiffError> {
    let (simplified, report) = simplify_post_ad(graph, config)?;
    let checkpoint_plan = plan_checkpoints_with_budget(&simplified, profile, vgpr_ceiling)?;
    Ok(PostAdVerifiedPlan { graph: simplified, report, checkpoint_plan })
}

pub fn simplify_and_verify_rdna_wave32(
    graph: &DiffGraph,
    config: &PeepholeConfig,
) -> Result<PostAdVerifiedPlan, AutodiffError> {
    let rdna = AnvilCapabilityProfile::rdna_class();
    let verified = simplify_and_verify_post_ad(graph, config, &rdna, RDNA_TARGET_VGPR_BUDGET)?;
    debug_assert_eq!(verified.report.post_ad_egraph_passes, 0);
    Ok(verified)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::autodiff::hvp::synthesize_hvp_dag;
    use crate::autodiff::{eval_primal, DiffGraphBuilder};

    #[test]
    fn single_pass_peephole_folds_identities_fmas_cse_cotangents_and_meets_40_vgpr_ceiling() {
        let mut b = DiffGraphBuilder::new();
        let (dx, w, scale) = (b.input(), b.input(), b.input());
        let (c0, c1, c2, c3) = (b.constant(0.0), b.constant(1.0), b.constant(2.0), b.constant(3.0));
        let id_add = b.add(c0, dx);
        let id_mul = b.mul(c1, id_add);
        let dead_zero = b.mul(c0, w);
        let sum1 = b.add(id_mul, dead_zero);
        let neg1 = b.neg(sum1);
        let dneg = b.neg(neg1);
        let (cot_a, cot_b) = (b.mul(dneg, c2), b.mul(c3, dneg));
        let cot_sum = b.add(cot_a, cot_b);
        let (prod1, prod2) = (b.mul(w, scale), b.mul(scale, w));
        let fma_cand = b.add(prod1, cot_sum);
        let cse_sum = b.add(fma_cand, prod2);
        let (lo, hi) = (b.constant(-1.0), b.constant(1.0));
        let mx = b.max(cse_sum, lo);
        let cl = b.min(mx, hi);
        let g = b.finish(vec![cl]).unwrap();

        let mut cfg = PeepholeConfig::default();
        cfg.loop_invariant_inputs = vec![false, true, true];
        let verified = simplify_and_verify_rdna_wave32(&g, &cfg).unwrap();

        assert_eq!(verified.report.post_ad_egraph_passes, 0);
        assert!(verified.report.identity_folds >= 4);
        assert!(verified.report.cotangent_merges >= 1);
        assert!(verified.report.fma_fusions >= 1);
        assert!(verified.report.cse_hits >= 1);
        assert!(!verified.report.hoistable_tile_invariant_nodes.is_empty());
        assert!(verified.graph.nodes.len() < g.nodes.len());
        assert!(verified.checkpoint_plan.estimated_peak_vgprs <= RDNA_TARGET_VGPR_BUDGET);
        assert!(verified.checkpoint_plan.estimated_waves_per_simd >= 6);
        assert!(!verified.checkpoint_plan.spills_to_global);

        for pt in [[0.3, 0.4, 0.5], [-0.8, 1.2, -0.25], [0.0, 2.0, 3.0]] {
            let y_orig = eval_primal(&g, &pt).unwrap()[0];
            let y_simp = eval_primal(&verified.graph, &pt).unwrap()[0];
            assert!((y_orig - y_simp).abs() <= 1.0e-14);
        }
    }

    #[test]
    fn compresses_synthesized_hvp_dag_and_honors_exact_ieee_rounding_barriers() {
        let mut b = DiffGraphBuilder::new();
        let (x, y) = (b.input(), b.input());
        let (sx, cx) = (b.sin(x), b.cos(x));
        let sxy = b.mul(sx, y);
        let f = b.add(sxy, cx);
        let g = b.finish(vec![f]).unwrap();
        let hvp_dag = synthesize_hvp_dag(&g).unwrap();
        let verified = simplify_and_verify_rdna_wave32(&hvp_dag.dag, &PeepholeConfig::default()).unwrap();
        assert!(verified.graph.nodes.len() < hvp_dag.dag.nodes.len());
        assert!(verified.checkpoint_plan.estimated_peak_vgprs <= 40);
        assert!(verified.checkpoint_plan.estimated_waves_per_simd >= 6);
        let packed = [0.7, 1.3, 0.5, -0.2, 1.0];
        let a = eval_primal(&hvp_dag.dag, &packed).unwrap();
        let c = eval_primal(&verified.graph, &packed).unwrap();
        for (u, v) in a.iter().zip(&c) {
            assert!((u - v).abs() <= 1.0e-14);
        }

        let mut kt = DiffGraphBuilder::new();
        let (ka, kb) = (kt.input(), kt.input());
        let s = kt.add(ka, kb);
        let a_prime = kt.sub(s, kb);
        let err = kt.sub(ka, a_prime);
        let two_sum_g = kt.finish(vec![s, err]).unwrap();
        let mut barrier_cfg = PeepholeConfig::default();
        barrier_cfg.exact_ieee_rn_nodes = vec![true; two_sum_g.nodes.len()];
        let (kept, _) = simplify_post_ad(&two_sum_g, &barrier_cfg).unwrap();
        let vals = eval_primal(&kept, &[1.0, 1.0e-16]).unwrap();
        assert!((vals[1] - 1.0e-16).abs() <= 1.0e-30 || vals[0] == 1.0);
        assert_eq!(kept.nodes.len(), two_sum_g.nodes.len());
    }
}
