//! Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.
//! Bounded equality saturation over pure compute DAGs guided by `AnvilCapabilityProfile`.

pub mod arena;
pub mod cost_extract;
pub mod rules_algebra;
pub mod rules_optics;

use serde::{Deserialize, Serialize};

use crate::anvil_profile::{
    AnvilCapabilityProfile, InstructionWeightBudget, InstructionWeightDecision, LoweringFallback,
};
use crate::ir::ForgeError;
use crate::production_ir::contract::ArithmeticModel;

pub use arena::{
    EClassId, EConst, EGraphArena, EGraphLimits, EGraphStopReason, ENode, DEFAULT_MAX_ECLASSES,
    DEFAULT_MAX_ITERATIONS, DEFAULT_MAX_NODES, HARD_MAX_ECLASSES, HARD_MAX_ITERATIONS,
    HARD_MAX_NODES,
};
pub use cost_extract::{extract_optimal, CanonicalDag, DagBuilder, ExtractedOp, ExtractionCost};
pub use rules_algebra::{apply_algebra_rules, RewriteLegality};
pub use rules_optics::apply_optics_rules;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EGraphConfig {
    pub limits: EGraphLimits,
    pub legality: RewriteLegality,
    pub profile: AnvilCapabilityProfile,
    pub weight_budget: Option<InstructionWeightBudget>,
    pub enable_optics_rules: bool,
}

impl Default for EGraphConfig {
    fn default() -> Self {
        Self {
            limits: EGraphLimits::default(),
            legality: RewriteLegality::strict(ArithmeticModel::IeeeF32),
            profile: AnvilCapabilityProfile::default(),
            weight_budget: None,
            enable_optics_rules: true,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EGraphReport {
    pub dag: CanonicalDag,
    pub canonical_hash: [u8; 32],
    pub stop_reason: EGraphStopReason,
    pub iterations_run: usize,
    pub eclass_count: usize,
    pub node_count: usize,
    pub estimated_cost: ExtractionCost,
    pub weight_decision: InstructionWeightDecision,
    pub icache_guard_triggered: bool,
    pub allow_inlining: bool,
    pub preserve_subroutines: bool,
    pub lowering_fallback: LoweringFallback,
}

pub fn optimize_with_egraph(
    input: &CanonicalDag,
    config: &EGraphConfig,
) -> Result<EGraphReport, ForgeError> {
    input.validate()?;
    if !config.profile.is_valid() {
        return Err(ForgeError::Validation(
            "invalid AnvilCapabilityProfile for e-graph optimization".to_string(),
        ));
    }

    let limits = config.limits.clamped();
    if input.nodes.len() > limits.max_nodes {
        return Err(ForgeError::Validation(format!(
            "input DAG has {} nodes, exceeding e-graph max_nodes {}",
            input.nodes.len(),
            limits.max_nodes
        )));
    }
    let mut arena = EGraphArena::new(limits);
    let mut ids = Vec::with_capacity(input.nodes.len());
    for op in &input.nodes {
        let node = match *op {
            ExtractedOp::Var(v) => ENode::Var(v),
            ExtractedOp::Const(c) => ENode::Const(EConst(c)),
            ExtractedOp::Add(a, b) => ENode::Add(ids[a], ids[b]),
            ExtractedOp::Sub(a, b) => ENode::Sub(ids[a], ids[b]),
            ExtractedOp::Mul(a, b) => ENode::Mul(ids[a], ids[b]),
            ExtractedOp::Div(a, b) => ENode::Div(ids[a], ids[b]),
            ExtractedOp::Neg(a) => ENode::Neg(ids[a]),
            ExtractedOp::Fma(a, b, c) => ENode::Fma(ids[a], ids[b], ids[c]),
            ExtractedOp::Pow(a, b) => ENode::Pow(ids[a], ids[b]),
            ExtractedOp::Sqrt(a) => ENode::Sqrt(ids[a]),
            ExtractedOp::Rsqrt(a) => ENode::Rsqrt(ids[a]),
            ExtractedOp::Dot(a, b) => ENode::Dot(ids[a], ids[b]),
            ExtractedOp::MatMul(a, b) => ENode::MatMul(ids[a], ids[b]),
            ExtractedOp::MatVec(a, b) => ENode::MatVec(ids[a], ids[b]),
            ExtractedOp::Sin(a) => ENode::Sin(ids[a]),
            ExtractedOp::Cos(a) => ENode::Cos(ids[a]),
            ExtractedOp::Normalize(a) => ENode::Normalize(ids[a]),
            ExtractedOp::CallSubroutine { id, arg } => ENode::CallSubroutine { id, arg: ids[arg] },
            ExtractedOp::UnrolledLoop { id, trips, body } => ENode::UnrolledLoop { id, trips, body: ids[body] },
            ExtractedOp::DynamicLoop { id, trips_override_id, body } => ENode::DynamicLoop { id, trips_override_id, body: ids[body] },
        };
        let id = arena.add(node).map_err(|stop| {
            ForgeError::Validation(format!(
                "input DAG exceeds e-graph arena limits: {stop:?}"
            ))
        })?;
        ids.push(id);
    }

    let root = ids[input.root];
    let mut stop_reason = EGraphStopReason::IterationLimit;
    let mut iterations_run = 0usize;

    for iter in 0..limits.max_iterations {
        iterations_run = iter + 1;
        let alg_changed = match apply_algebra_rules(&mut arena, config.legality) {
            Ok(c) => c,
            Err(stop) => {
                stop_reason = stop;
                let _ = arena.rebuild();
                break;
            }
        };
        let opt_changed = if config.enable_optics_rules {
            match apply_optics_rules(&mut arena, config.legality) {
                Ok(c) => c,
                Err(stop) => {
                    stop_reason = stop;
                    let _ = arena.rebuild();
                    break;
                }
            }
        } else {
            false
        };
        if let Err(stop) = arena.rebuild() {
            stop_reason = stop;
            break;
        }
        if !alg_changed && !opt_changed {
            stop_reason = EGraphStopReason::Saturated;
            break;
        }
        if iter + 1 == limits.max_iterations {
            stop_reason = EGraphStopReason::IterationLimit;
        }
    }

    let budget = config
        .weight_budget
        .unwrap_or_else(|| config.profile.instruction_weight_budget())
        .clamped();
    let (dag, estimated_cost, weight_decision) =
        extract_optimal(&arena, root, &config.profile, &budget)?;
    let canonical_hash = dag.blake3_hash();

    Ok(EGraphReport {
        dag,
        canonical_hash,
        stop_reason,
        iterations_run,
        eclass_count: arena.eclass_count(),
        node_count: arena.node_count(),
        estimated_cost,
        weight_decision,
        icache_guard_triggered: weight_decision.icache_guard_triggered,
        allow_inlining: weight_decision.allow_inlining,
        preserve_subroutines: weight_decision.preserve_subroutines,
        lowering_fallback: weight_decision.fallback,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::production_ir::contract::{Assumption, AssumptionKind};

    fn strict_cfg() -> EGraphConfig {
        EGraphConfig {
            profile: AnvilCapabilityProfile::rdna_class(),
            ..EGraphConfig::default()
        }
    }

    #[test]
    fn fma_and_reassoc_respect_legality_guards() {
        let mut b = DagBuilder::new();
        let x = b.var(0);
        let y = b.var(1);
        let z = b.var(2);
        let xy = b.mul(x, y);
        let sum = b.add(xy, z);
        let dag = b.finish(sum);

        let strict_report = optimize_with_egraph(&dag, &strict_cfg()).unwrap();
        assert!(!strict_report
            .dag
            .nodes
            .iter()
            .any(|op| matches!(op, ExtractedOp::Fma(_, _, _))));

        let mut fma_cfg = strict_cfg();
        fma_cfg.legality = RewriteLegality::from_assumptions(
            ArithmeticModel::IeeeF32,
            &[Assumption {
                id: "fma_contract".to_string(),
                kind: AssumptionKind::FloatingPoint,
                statement: "allow fma".to_string(),
            }],
        );
        let fma_report = optimize_with_egraph(&dag, &fma_cfg).unwrap();
        assert!(fma_report
            .dag
            .nodes
            .iter()
            .any(|op| matches!(op, ExtractedOp::Fma(_, _, _))));
        assert_ne!(strict_report.canonical_hash, fma_report.canonical_hash);
    }

    #[test]
    fn matrix_chain_reassociates_only_with_fp_reassoc() {
        let mut b = DagBuilder::new();
        let m1 = b.var(0);
        let m2 = b.var(1);
        let v = b.var(2);
        let m12 = b.mat_mul(m1, m2);
        let mv = b.mat_vec(m12, v);
        let dag = b.finish(mv);

        let strict_report = optimize_with_egraph(&dag, &strict_cfg()).unwrap();
        assert!(strict_report
            .dag
            .nodes
            .iter()
            .any(|op| matches!(op, ExtractedOp::MatMul(_, _))));

        let mut reassoc_cfg = strict_cfg();
        reassoc_cfg.legality = RewriteLegality::from_assumptions(
            ArithmeticModel::IeeeF32,
            &[Assumption {
                id: "fp_reassoc".to_string(),
                kind: AssumptionKind::FloatingPoint,
                statement: "allow reassoc".to_string(),
            }],
        );
        let opt_report = optimize_with_egraph(&dag, &reassoc_cfg).unwrap();
        assert!(!opt_report
            .dag
            .nodes
            .iter()
            .any(|op| matches!(op, ExtractedOp::MatMul(_, _))));
    }

    #[test]
    fn schlick_pow5_and_pow2_rewrite_deterministically() {
        let mut b = DagBuilder::new();
        let x = b.var(0);
        let five = b.const_f32(5.0);
        let p5 = b.pow(x, five);
        let dag = b.finish(p5);

        let mut cfg = strict_cfg();
        cfg.legality.fp_reassoc = true;
        let r1 = optimize_with_egraph(&dag, &cfg).unwrap();
        let r2 = optimize_with_egraph(&dag, &cfg).unwrap();
        assert_eq!(r1.canonical_hash, r2.canonical_hash);
        assert!(!r1
            .dag
            .nodes
            .iter()
            .any(|op| matches!(op, ExtractedOp::Pow(_, _))));
    }

    #[test]
    fn oversized_unrolled_loop_triggers_icache_guard_and_tier2_fallback() {
        let mut b = DagBuilder::new();
        let x = b.var(0);
        let y = b.var(1);
        let mul = b.mul(x, y);
        let sub = b.subroutine(7, mul);
        let loop_root = b.unrolled_loop(3, 4_096, sub);
        let dag = b.finish(loop_root);

        let report = optimize_with_egraph(&dag, &strict_cfg()).unwrap();
        assert!(report.icache_guard_triggered);
        assert!(!report.allow_inlining);
        assert!(report.preserve_subroutines);
        assert_eq!(
            report.lowering_fallback,
            LoweringFallback::Tier2OverrideDynamicLoop
        );
        assert!(report.dag.nodes.iter().any(|op| matches!(op, ExtractedOp::DynamicLoop { .. })));
        assert!(report.dag.nodes.iter().any(|op| matches!(op, ExtractedOp::CallSubroutine { id: 7, .. })));
        assert_eq!(report.estimated_cost.instruction_weight, report.dag.instruction_weight());
        assert!(report.weight_decision.estimated_units > 3_072);
    }

    #[test]
    fn node_limit_and_iteration_limit_terminate_deterministically() {
        let mut b = DagBuilder::new();
        let (a, c, d, e) = (b.var(0), b.var(1), b.var(2), b.var(3));
        let (ab, cd) = (b.add(a, c), b.add(d, e));
        let root = b.add(ab, cd); let dag = b.finish(root);

        let mut node_cfg = strict_cfg();
        node_cfg.legality.fp_reassoc = true;
        node_cfg.limits = EGraphLimits { max_nodes: 8, max_eclasses: 64, max_iterations: 32 };
        let (n1, n2) = (optimize_with_egraph(&dag, &node_cfg).unwrap(), optimize_with_egraph(&dag, &node_cfg).unwrap());
        assert_eq!(n1.stop_reason, EGraphStopReason::NodeLimit);
        assert_eq!(n1.canonical_hash, n2.canonical_hash);

        let mut iter_cfg = strict_cfg();
        iter_cfg.legality.fp_reassoc = true;
        iter_cfg.limits = EGraphLimits { max_nodes: 4_096, max_eclasses: 2_048, max_iterations: 1 };
        let (i1, i2) = (optimize_with_egraph(&dag, &iter_cfg).unwrap(), optimize_with_egraph(&dag, &iter_cfg).unwrap());
        assert_eq!(i1.stop_reason, EGraphStopReason::IterationLimit);
        assert_eq!(i1.canonical_hash, i2.canonical_hash);
    }

    #[test]
    fn identities_optics_and_invalid_inputs_behave_fail_closed() {
        let mut b = DagBuilder::new();
        let x = b.var(0);
        let neg_zero = b.const_f32(-0.0);
        let one = b.const_f32(1.0);
        let two = b.const_f32(2.0);
        let x_plus_neg_zero = b.add(x, neg_zero);
        let x_times_1 = b.mul(x_plus_neg_zero, one);
        let sq = b.pow(x_times_1, two);
        let dag = b.finish(sq);
        let r = optimize_with_egraph(&dag, &strict_cfg()).unwrap();
        assert_eq!(r.stop_reason, EGraphStopReason::Saturated);
        assert!(!r.dag.nodes.iter().any(|op| matches!(op, ExtractedOp::Pow(_, _) | ExtractedOp::Add(_, _))));
        assert!(r.dag.nodes.iter().any(|op| matches!(op, ExtractedOp::Mul(_, _))));

        let mut bz = DagBuilder::new();
        let xv = bz.var(0);
        let zp = bz.const_f32(0.0);
        let add_pz = bz.add(xv, zp);
        let dag_pz = bz.finish(add_pz);
        let strict_pz = optimize_with_egraph(&dag_pz, &strict_cfg()).unwrap();
        assert!(strict_pz.dag.nodes.iter().any(|op| matches!(op, ExtractedOp::Add(_, _))));
        let mut reassoc_pz_cfg = strict_cfg();
        reassoc_pz_cfg.legality.fp_reassoc = true;
        let reassoc_pz = optimize_with_egraph(&dag_pz, &reassoc_pz_cfg).unwrap();
        assert_eq!(reassoc_pz.dag.nodes.len(), 1);

        let mut b2 = DagBuilder::new();
        let u = b2.var(0);
        let z2 = b2.const_f32(0.0);
        let uz = b2.mul(u, z2);
        let dag_uz = b2.finish(uz);
        let strict_uz = optimize_with_egraph(&dag_uz, &strict_cfg()).unwrap();
        assert!(strict_uz.dag.nodes.iter().any(|op| matches!(op, ExtractedOp::Mul(_, _))));
        let mut real_cfg = strict_cfg();
        real_cfg.legality.real_algebra_assumed = true;
        let real_uz = optimize_with_egraph(&dag_uz, &real_cfg).unwrap();
        assert_eq!(real_uz.dag.nodes.len(), 1);
        assert!(matches!(real_uz.dag.nodes[0], ExtractedOp::Const(0)));

        let mut b3 = DagBuilder::new();
        let (a, c, d) = (b3.var(0), b3.var(1), b3.var(2));
        let cd = b3.mul(c, d);
        let sub = b3.sub(a, cd);
        let dag_sub = b3.finish(sub);
        let strict_sub = optimize_with_egraph(&dag_sub, &strict_cfg()).unwrap();
        assert!(!strict_sub.dag.nodes.iter().any(|op| matches!(op, ExtractedOp::Fma(_, _, _))));
        let mut fma_cfg = strict_cfg();
        fma_cfg.legality.fma_contract = true;
        let fma_sub = optimize_with_egraph(&dag_sub, &fma_cfg).unwrap();
        assert!(fma_sub.dag.nodes.iter().any(|op| matches!(op, ExtractedOp::Fma(_, _, _))));

        let mut b4 = DagBuilder::new();
        let t = b4.var(0);
        let s = b4.push(ExtractedOp::Sin(t));
        let co = b4.push(ExtractedOp::Cos(t));
        let s2 = b4.mul(s, s);
        let c2 = b4.mul(co, co);
        let pyth = b4.add(s2, c2);
        let dag_pyth = b4.finish(pyth);
        let strict_pyth = optimize_with_egraph(&dag_pyth, &strict_cfg()).unwrap();
        assert!(strict_pyth.dag.nodes.iter().any(|op| matches!(op, ExtractedOp::Sin(_))));
        let mut trig_cfg = strict_cfg();
        trig_cfg.legality.real_algebra_assumed = true;
        trig_cfg.legality.fp_reassoc = true;
        let opt_pyth = optimize_with_egraph(&dag_pyth, &trig_cfg).unwrap();
        assert_eq!(opt_pyth.dag.nodes.len(), 1);
        assert!(matches!(opt_pyth.dag.nodes[0], ExtractedOp::Const(bits) if bits == 1.0f32.to_bits()));

        assert!(optimize_with_egraph(&CanonicalDag { nodes: Vec::new(), root: 0 }, &strict_cfg()).is_err());
        assert!(optimize_with_egraph(&CanonicalDag { nodes: vec![ExtractedOp::Add(0, 0)], root: 0 }, &strict_cfg()).is_err());
    }

    #[test]
    fn compound_loop_body_weight_and_zero_trip_cycle_and_override_ids() {
        let mut b = DagBuilder::new();
        let mut acc = b.var(0);
        let inc = b.var(1);
        for _ in 0..100 {
            acc = b.add(acc, inc);
        }
        let l1 = b.unrolled_loop(7, 50, acc);
        let l2 = b.unrolled_loop(7, 51, acc);
        let root = b.add(l1, l2);
        let dag = b.finish(root);
        assert!(dag.instruction_weight() >= 5_000);
        let report = optimize_with_egraph(&dag, &strict_cfg()).unwrap();
        assert!(report.icache_guard_triggered);
        assert_eq!(report.estimated_cost.instruction_weight, report.dag.instruction_weight());
        let oids: Vec<u32> = report
            .dag
            .nodes
            .iter()
            .filter_map(|op| match *op {
                ExtractedOp::DynamicLoop { trips_override_id, .. } => Some(trips_override_id),
                _ => None,
            })
            .collect();
        assert_eq!(oids.len(), 2);
        assert_ne!(oids[0], oids[1]);

        let mut arena = EGraphArena::new(EGraphLimits::default());
        let va = arena.add(ENode::Var(0)).unwrap();
        let vb = arena.add(ENode::Var(1)).unwrap();
        let m = arena.add(ENode::Mul(va, vb)).unwrap();
        let zloop = arena.add(ENode::UnrolledLoop { id: 1, trips: 0, body: m }).unwrap();
        assert!(arena.union(m, zloop));
        arena.rebuild().unwrap();
        let (out, _, _) = extract_optimal(&arena, m, &AnvilCapabilityProfile::rdna_class(), &AnvilCapabilityProfile::rdna_class().instruction_weight_budget()).unwrap();
        assert!(out.validate().is_ok());
    }

    #[test]
    fn filtered_predicate_integer_models_and_rsqrt_reassoc_guards() {
        let mut filtered = RewriteLegality::strict(ArithmeticModel::FilteredPredicate);
        filtered.fp_reassoc = true;
        filtered.fma_contract = true;
        filtered.real_algebra_assumed = true;
        filtered.domain_nonzero_finite = true;
        assert!(!filtered.allows_reassoc());
        assert!(!filtered.allows_zero_mul());
        assert!(!filtered.allows_cancel_div());
        assert!(!filtered.allows_float_consts());

        let mut int_leg = RewriteLegality::strict(ArithmeticModel::IntegerI32);
        int_leg.domain_nonzero_finite = true;
        int_leg.real_algebra_assumed = true;
        assert!(!int_leg.allows_cancel_div());
        assert!(!int_leg.allows_float_consts());

        let mut b = DagBuilder::new();
        let v = b.var(0);
        let vv = b.dot(v, v);
        let rs = b.push(ExtractedOp::Rsqrt(vv));
        let norm_mul = b.mul(v, rs);
        let dag = b.finish(norm_mul);
        let mut no_reassoc = strict_cfg();
        no_reassoc.legality.domain_nonzero_finite = true;
        let r_strict = optimize_with_egraph(&dag, &no_reassoc).unwrap();
        assert!(!r_strict.dag.nodes.iter().any(|op| matches!(op, ExtractedOp::Normalize(_))));
        let mut with_reassoc = no_reassoc;
        with_reassoc.legality.fp_reassoc = true;
        let r_opt = optimize_with_egraph(&dag, &with_reassoc).unwrap();
        assert!(r_opt.dag.nodes.iter().any(|op| matches!(op, ExtractedOp::Normalize(_))));

        for model in [ArithmeticModel::IntegerI32, ArithmeticModel::IntegerU32] {
            let mut icfg = strict_cfg();
            icfg.legality = RewriteLegality::strict(model);
            let (mut bm, mut ba) = (DagBuilder::new(), DagBuilder::new());
            let (mx, mc) = (bm.var(0), bm.push(ExtractedOp::Const(0x3f80_0000)));
            let mi = bm.mul(mx, mc);
            assert!(optimize_with_egraph(&bm.finish(mi), &icfg).unwrap().dag.nodes.iter().any(|op| matches!(op, ExtractedOp::Mul(_, _))));
            let (ax, ac) = (ba.var(0), ba.push(ExtractedOp::Const(0x8000_0000)));
            let ai = ba.add(ax, ac);
            assert!(optimize_with_egraph(&ba.finish(ai), &icfg).unwrap().dag.nodes.iter().any(|op| matches!(op, ExtractedOp::Add(_, _))));
        }
        let raw: InstructionWeightBudget = serde_json::from_str(
            r#"{"l1_icache_bytes":1048576,"max_weight_units":4294967295,"inline_limit_units":4294967295}"#,
        ).unwrap();
        let mut bl = DagBuilder::new();
        let (lx, ly) = (bl.var(0), bl.var(1));
        let lm = bl.mul(lx, ly);
        let lr = bl.unrolled_loop(1, 9_000, lm);
        let mut bcfg = strict_cfg();
        bcfg.weight_budget = Some(raw);
        let brep = optimize_with_egraph(&bl.finish(lr), &bcfg).unwrap();
        assert!(brep.icache_guard_triggered && brep.weight_decision.max_weight_units == 65_536 / 8);
    }
}
