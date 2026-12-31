//! Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.
//! Legality-guarded algebraic rewrite rules reusing `production_ir` arithmetic assumptions.

use serde::{Deserialize, Serialize};

use crate::production_ir::contract::{
    ArithmeticModel, Assumption, AssumptionKind, ProductionContract,
};

use super::arena::{EClassId, EConst, EGraphArena, EGraphStopReason, ENode};

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct RewriteLegality {
    pub arithmetic: ArithmeticModel,
    pub fp_reassoc: bool,
    pub fma_contract: bool,
    pub domain_nonzero_finite: bool,
    pub real_algebra_assumed: bool,
}

impl RewriteLegality {
    pub const fn strict(arithmetic: ArithmeticModel) -> Self {
        Self {
            arithmetic,
            fp_reassoc: false,
            fma_contract: false,
            domain_nonzero_finite: false,
            real_algebra_assumed: false,
        }
    }

    pub fn from_assumptions(arithmetic: ArithmeticModel, assumptions: &[Assumption]) -> Self {
        let fp_reassoc = assumptions.iter().any(|a| a.id == "fp_reassoc");
        let fma_contract = assumptions.iter().any(|a| a.id == "fma_contract");
        let domain_nonzero_finite = assumptions.iter().any(|a| a.id == "domain_nonzero_finite");
        let real_algebra_assumed = assumptions
            .iter()
            .any(|a| a.kind == AssumptionKind::RealAlgebra);
        Self {
            arithmetic,
            fp_reassoc,
            fma_contract,
            domain_nonzero_finite,
            real_algebra_assumed,
        }
    }

    pub fn from_contract(contract: &ProductionContract) -> Self {
        Self::from_assumptions(contract.arithmetic, &contract.assumptions)
    }

    pub const fn is_filtered(self) -> bool {
        matches!(self.arithmetic, ArithmeticModel::FilteredPredicate)
    }

    pub const fn is_integer(self) -> bool {
        matches!(
            self.arithmetic,
            ArithmeticModel::IntegerI32 | ArithmeticModel::IntegerU32
        )
    }

    pub const fn allows_float_consts(self) -> bool {
        !self.is_filtered() && !self.is_integer()
    }

    pub const fn allows_reassoc(self) -> bool {
        !self.is_filtered() && (self.is_integer() || self.fp_reassoc)
    }

    pub const fn allows_fma(self) -> bool {
        !self.is_filtered() && self.fma_contract
    }

    pub const fn allows_commute_add(self) -> bool {
        !self.is_filtered()
    }

    pub const fn allows_commute_mul(self) -> bool {
        !self.is_filtered()
    }

    pub const fn allows_identities(self) -> bool {
        !self.is_filtered()
    }

    pub const fn allows_signed_zero_fold(self) -> bool {
        !self.is_filtered() && (self.is_integer() || self.real_algebra_assumed || self.fp_reassoc)
    }

    pub const fn allows_zero_mul(self) -> bool {
        !self.is_filtered() && (self.is_integer() || self.real_algebra_assumed)
    }

    pub const fn allows_cancel_div(self) -> bool {
        self.allows_float_consts() && self.domain_nonzero_finite && self.real_algebra_assumed
    }
}

pub(crate) enum AlgebraAction {
    UnionClass { class: EClassId, target: EClassId },
    AddAndUnion { class: EClassId, node: ENode },
}

pub fn apply_algebra_rules(
    arena: &mut EGraphArena,
    legality: RewriteLegality,
) -> Result<bool, EGraphStopReason> {
    let snapshot = arena.snapshot_nodes();
    let mut actions = Vec::new();
    let mut fma_triples: Vec<(EClassId, EClassId, EClassId, EClassId)> = Vec::new();

    for &(cid, node) in &snapshot {
        match node {
            ENode::Add(a, b) => {
                if legality.allows_identities() {
                    if (legality.allows_float_consts() && is_neg_zero(arena, b))
                        || (legality.allows_signed_zero_fold() && is_pos_zero(arena, b))
                    {
                        actions.push(AlgebraAction::UnionClass {
                            class: cid,
                            target: a,
                        });
                    }
                    if (legality.allows_float_consts() && is_neg_zero(arena, a))
                        || (legality.allows_signed_zero_fold() && is_pos_zero(arena, a))
                    {
                        actions.push(AlgebraAction::UnionClass {
                            class: cid,
                            target: b,
                        });
                    }
                }
                if legality.allows_commute_add() && a != b {
                    actions.push(AlgebraAction::AddAndUnion {
                        class: cid,
                        node: ENode::Add(b, a),
                    });
                }
                if legality.allows_reassoc() {
                    collect_add_reassoc(arena, cid, a, b, &mut actions)?;
                }
                if legality.allows_fma() {
                    collect_fma(arena, cid, a, b, &mut fma_triples);
                    collect_fma(arena, cid, b, a, &mut fma_triples);
                }
            }
            ENode::Mul(a, b) => {
                if legality.allows_identities() && legality.allows_float_consts() {
                    if is_one(arena, b) {
                        actions.push(AlgebraAction::UnionClass {
                            class: cid,
                            target: a,
                        });
                    }
                    if is_one(arena, a) {
                        actions.push(AlgebraAction::UnionClass {
                            class: cid,
                            target: b,
                        });
                    }
                }
                if legality.allows_zero_mul() {
                    if is_pos_zero(arena, b) {
                        actions.push(AlgebraAction::UnionClass {
                            class: cid,
                            target: b,
                        });
                    } else if is_pos_zero(arena, a) {
                        actions.push(AlgebraAction::UnionClass {
                            class: cid,
                            target: a,
                        });
                    }
                }
                if legality.allows_commute_mul() && a != b {
                    actions.push(AlgebraAction::AddAndUnion {
                        class: cid,
                        node: ENode::Mul(b, a),
                    });
                }
                if legality.allows_reassoc() {
                    collect_mul_reassoc(arena, cid, a, b, &mut actions)?;
                }
            }
            ENode::Neg(a) if legality.allows_identities() => {
                if let Some(nodes) = arena.classes().get(&arena.find(a)) {
                    for &inner in nodes {
                        if let ENode::Neg(x) = inner {
                            actions.push(AlgebraAction::UnionClass {
                                class: cid,
                                target: x,
                            });
                        }
                    }
                }
            }
            ENode::Div(a, b) if legality.allows_cancel_div() && arena.find(a) == arena.find(b) => {
                actions.push(AlgebraAction::AddAndUnion {
                    class: cid,
                    node: ENode::Const(EConst::from_f32(1.0)),
                });
            }
            ENode::MatVec(m, v) if legality.allows_reassoc() => {
                let m_nodes: Vec<ENode> = arena
                    .classes()
                    .get(&arena.find(m))
                    .map(|s| s.iter().copied().collect())
                    .unwrap_or_default();
                for inner in m_nodes {
                    if let ENode::MatMul(m1, m2) = inner {
                        let m2v = arena.add(ENode::MatVec(m2, v))?;
                        actions.push(AlgebraAction::AddAndUnion {
                            class: cid,
                            node: ENode::MatVec(m1, m2v),
                        });
                    }
                }
            }
            ENode::MatMul(a, b) if legality.allows_reassoc() => {
                collect_matmul_reassoc(arena, cid, a, b, &mut actions)?;
            }
            _ => {}
        }
    }

    let mut changed = false;
    for action in actions {
        match action {
            AlgebraAction::UnionClass { class, target } => {
                if arena.union(class, target) {
                    changed = true;
                }
            }
            AlgebraAction::AddAndUnion { class, node } => {
                if arena.add_and_union(class, node)? {
                    changed = true;
                }
            }
        }
    }
    for (cid, a, b, c) in fma_triples {
        if arena.add_and_union(cid, ENode::Fma(a, b, c))? {
            changed = true;
        }
    }
    Ok(changed)
}

fn is_pos_zero(arena: &EGraphArena, class: EClassId) -> bool {
    arena.find_const_in(class).is_some_and(EConst::is_pos_zero)
}

fn is_neg_zero(arena: &EGraphArena, class: EClassId) -> bool {
    arena
        .find_const_in(class)
        .is_some_and(|c| c.0 == 0x8000_0000)
}

fn is_one(arena: &EGraphArena, class: EClassId) -> bool {
    arena.find_const_in(class).is_some_and(EConst::is_one)
}

fn collect_fma(
    arena: &EGraphArena,
    cid: EClassId,
    prod_class: EClassId,
    acc_class: EClassId,
    out: &mut Vec<(EClassId, EClassId, EClassId, EClassId)>,
) {
    if let Some(nodes) = arena.classes().get(&arena.find(prod_class)) {
        for &node in nodes {
            if let ENode::Mul(x, y) = node {
                out.push((cid, x, y, acc_class));
            }
        }
    }
}

fn class_nodes(arena: &EGraphArena, class: EClassId) -> Vec<ENode> {
    arena
        .classes()
        .get(&arena.find(class))
        .map(|s| s.iter().copied().collect())
        .unwrap_or_default()
}

fn collect_add_reassoc(
    arena: &mut EGraphArena,
    cid: EClassId,
    left: EClassId,
    right: EClassId,
    out: &mut Vec<AlgebraAction>,
) -> Result<(), EGraphStopReason> {
    for node in class_nodes(arena, left) {
        if let ENode::Add(a, b) = node {
            let bc = arena.add(ENode::Add(b, right))?;
            out.push(AlgebraAction::AddAndUnion {
                class: cid,
                node: ENode::Add(a, bc),
            });
        }
    }
    for node in class_nodes(arena, right) {
        if let ENode::Add(b, c) = node {
            let ab = arena.add(ENode::Add(left, b))?;
            out.push(AlgebraAction::AddAndUnion {
                class: cid,
                node: ENode::Add(ab, c),
            });
        }
    }
    Ok(())
}

fn collect_mul_reassoc(
    arena: &mut EGraphArena,
    cid: EClassId,
    left: EClassId,
    right: EClassId,
    out: &mut Vec<AlgebraAction>,
) -> Result<(), EGraphStopReason> {
    for node in class_nodes(arena, left) {
        if let ENode::Mul(a, b) = node {
            let bc = arena.add(ENode::Mul(b, right))?;
            out.push(AlgebraAction::AddAndUnion {
                class: cid,
                node: ENode::Mul(a, bc),
            });
        }
    }
    for node in class_nodes(arena, right) {
        if let ENode::Mul(b, c) = node {
            let ab = arena.add(ENode::Mul(left, b))?;
            out.push(AlgebraAction::AddAndUnion {
                class: cid,
                node: ENode::Mul(ab, c),
            });
        }
    }
    Ok(())
}

fn collect_matmul_reassoc(
    arena: &mut EGraphArena,
    cid: EClassId,
    left: EClassId,
    right: EClassId,
    out: &mut Vec<AlgebraAction>,
) -> Result<(), EGraphStopReason> {
    let left_nodes: Vec<ENode> = arena
        .classes()
        .get(&arena.find(left))
        .map(|s| s.iter().copied().collect())
        .unwrap_or_default();
    for node in left_nodes {
        if let ENode::MatMul(a, b) = node {
            let bc = arena.add(ENode::MatMul(b, right))?;
            out.push(AlgebraAction::AddAndUnion {
                class: cid,
                node: ENode::MatMul(a, bc),
            });
        }
    }
    Ok(())
}
