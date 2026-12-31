//! Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.
//! Anvil-scored DAG cost extraction and L1 I-cache `InstructionWeightBudget` enforcement.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::anvil_profile::{
    AnvilCapabilityProfile, InstructionWeightBudget, InstructionWeightDecision,
};
use crate::ir::ForgeError;

use super::arena::{EClassId, EConst, EGraphArena, ENode};

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ExtractedOp {
    Var(u32),
    Const(u32),
    Add(usize, usize),
    Sub(usize, usize),
    Mul(usize, usize),
    Div(usize, usize),
    Neg(usize),
    Fma(usize, usize, usize),
    Pow(usize, usize),
    Sqrt(usize),
    Rsqrt(usize),
    Dot(usize, usize),
    MatMul(usize, usize),
    MatVec(usize, usize),
    Sin(usize),
    Cos(usize),
    Normalize(usize),
    CallSubroutine { id: u32, arg: usize },
    UnrolledLoop { id: u32, trips: u32, body: usize },
    DynamicLoop { id: u32, trips_override_id: u32, body: usize },
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CanonicalDag {
    pub nodes: Vec<ExtractedOp>,
    pub root: usize,
}

impl CanonicalDag {
    pub fn validate(&self) -> Result<(), ForgeError> {
        if self.nodes.is_empty() {
            return Err(ForgeError::Validation("e-graph input DAG must not be empty".to_string()));
        }
        if self.root >= self.nodes.len() {
            return Err(ForgeError::Validation(format!(
                "e-graph root {} out of bounds for {} nodes",
                self.root,
                self.nodes.len()
            )));
        }
        for (idx, op) in self.nodes.iter().enumerate() {
            let valid = match *op {
                ExtractedOp::Var(_) | ExtractedOp::Const(_) => true,
                ExtractedOp::Add(a, b)
                | ExtractedOp::Sub(a, b)
                | ExtractedOp::Mul(a, b)
                | ExtractedOp::Div(a, b)
                | ExtractedOp::Pow(a, b)
                | ExtractedOp::Dot(a, b)
                | ExtractedOp::MatMul(a, b)
                | ExtractedOp::MatVec(a, b) => a < idx && b < idx,
                ExtractedOp::Neg(a)
                | ExtractedOp::Sqrt(a)
                | ExtractedOp::Rsqrt(a)
                | ExtractedOp::Sin(a)
                | ExtractedOp::Cos(a)
                | ExtractedOp::Normalize(a)
                | ExtractedOp::CallSubroutine { arg: a, .. }
                | ExtractedOp::UnrolledLoop { body: a, .. }
                | ExtractedOp::DynamicLoop { body: a, .. } => a < idx,
                ExtractedOp::Fma(a, b, c) => a < idx && b < idx && c < idx,
            };
            if !valid {
                return Err(ForgeError::Validation(format!(
                    "e-graph node {idx} has non-topological child reference"
                )));
            }
        }
        Ok(())
    }

    pub fn instruction_weight(&self) -> u32 {
        let mut weights = Vec::with_capacity(self.nodes.len());
        for op in &self.nodes {
            let w = match *op {
                ExtractedOp::Var(_) | ExtractedOp::Const(_) => 0u32,
                ExtractedOp::Neg(_)
                | ExtractedOp::Add(_, _)
                | ExtractedOp::Sub(_, _)
                | ExtractedOp::Mul(_, _)
                | ExtractedOp::Fma(_, _, _) => 1,
                ExtractedOp::Rsqrt(_) => 2,
                ExtractedOp::Sqrt(_) => 3,
                ExtractedOp::Div(_, _)
                | ExtractedOp::Dot(_, _)
                | ExtractedOp::Sin(_)
                | ExtractedOp::Cos(_) => 4,
                ExtractedOp::Normalize(_) => 5,
                ExtractedOp::Pow(_, _) | ExtractedOp::MatVec(_, _) => 8,
                ExtractedOp::MatMul(_, _) => 24,
                ExtractedOp::CallSubroutine { .. } => 2,
                ExtractedOp::UnrolledLoop { trips, body, .. } => {
                    let body_w = weights.get(body).copied().unwrap_or(1).max(1);
                    trips.saturating_mul(body_w)
                }
                ExtractedOp::DynamicLoop { .. } => 6,
            };
            weights.push(w);
        }
        let mut total = 0u32;
        for (idx, op) in self.nodes.iter().enumerate() {
            match *op {
                ExtractedOp::UnrolledLoop { body, .. } => {
                    total = total.saturating_add(weights[idx].saturating_sub(weights[body]));
                }
                _ => total = total.saturating_add(weights[idx]),
            }
        }
        total
    }

    pub fn blake3_hash(&self) -> [u8; 32] {
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"etalon-egraph-dag-v1");
        hasher.update(&(self.nodes.len() as u64).to_le_bytes());
        hasher.update(&(self.root as u64).to_le_bytes());
        for op in &self.nodes {
            encode_op(&mut hasher, op);
        }
        *hasher.finalize().as_bytes()
    }
}

fn enc_u32(h: &mut blake3::Hasher, tag: u8, v: u32) {
    h.update(&[tag]);
    h.update(&v.to_le_bytes());
}

fn enc_un(h: &mut blake3::Hasher, tag: u8, a: usize) {
    h.update(&[tag]);
    h.update(&(a as u64).to_le_bytes());
}

fn enc_bin(h: &mut blake3::Hasher, tag: u8, a: usize, b: usize) {
    h.update(&[tag]);
    h.update(&(a as u64).to_le_bytes());
    h.update(&(b as u64).to_le_bytes());
}

fn encode_op(h: &mut blake3::Hasher, op: &ExtractedOp) {
    match *op {
        ExtractedOp::Var(v) => enc_u32(h, 1, v),
        ExtractedOp::Const(c) => enc_u32(h, 2, c),
        ExtractedOp::Add(a, b) => enc_bin(h, 3, a, b),
        ExtractedOp::Sub(a, b) => enc_bin(h, 4, a, b),
        ExtractedOp::Mul(a, b) => enc_bin(h, 5, a, b),
        ExtractedOp::Div(a, b) => enc_bin(h, 6, a, b),
        ExtractedOp::Neg(a) => enc_un(h, 7, a),
        ExtractedOp::Fma(a, b, c) => {
            enc_bin(h, 8, a, b);
            h.update(&(c as u64).to_le_bytes());
        }
        ExtractedOp::Pow(a, b) => enc_bin(h, 9, a, b),
        ExtractedOp::Sqrt(a) => enc_un(h, 10, a),
        ExtractedOp::Rsqrt(a) => enc_un(h, 11, a),
        ExtractedOp::Dot(a, b) => enc_bin(h, 12, a, b),
        ExtractedOp::MatMul(a, b) => enc_bin(h, 13, a, b),
        ExtractedOp::MatVec(a, b) => enc_bin(h, 14, a, b),
        ExtractedOp::Sin(a) => enc_un(h, 15, a),
        ExtractedOp::Cos(a) => enc_un(h, 16, a),
        ExtractedOp::Normalize(a) => enc_un(h, 17, a),
        ExtractedOp::CallSubroutine { id, arg } => {
            enc_u32(h, 18, id);
            h.update(&(arg as u64).to_le_bytes());
        }
        ExtractedOp::UnrolledLoop { id, trips, body } => {
            enc_u32(h, 19, id);
            h.update(&trips.to_le_bytes());
            h.update(&(body as u64).to_le_bytes());
        }
        ExtractedOp::DynamicLoop { id, trips_override_id, body } => {
            enc_u32(h, 20, id);
            h.update(&trips_override_id.to_le_bytes());
            h.update(&(body as u64).to_le_bytes());
        }
    }
}

#[derive(Default)]
pub struct DagBuilder {
    nodes: Vec<ExtractedOp>,
}

impl DagBuilder {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn push(&mut self, op: ExtractedOp) -> usize {
        let idx = self.nodes.len();
        self.nodes.push(op);
        idx
    }
    pub fn var(&mut self, id: u32) -> usize {
        self.push(ExtractedOp::Var(id))
    }
    pub fn const_f32(&mut self, value: f32) -> usize {
        self.push(ExtractedOp::Const(EConst::from_f32(value).0))
    }
    pub fn add(&mut self, a: usize, b: usize) -> usize {
        self.push(ExtractedOp::Add(a, b))
    }
    pub fn sub(&mut self, a: usize, b: usize) -> usize {
        self.push(ExtractedOp::Sub(a, b))
    }
    pub fn mul(&mut self, a: usize, b: usize) -> usize {
        self.push(ExtractedOp::Mul(a, b))
    }
    pub fn div(&mut self, a: usize, b: usize) -> usize {
        self.push(ExtractedOp::Div(a, b))
    }
    pub fn neg(&mut self, a: usize) -> usize {
        self.push(ExtractedOp::Neg(a))
    }
    pub fn pow(&mut self, a: usize, b: usize) -> usize {
        self.push(ExtractedOp::Pow(a, b))
    }
    pub fn dot(&mut self, a: usize, b: usize) -> usize {
        self.push(ExtractedOp::Dot(a, b))
    }
    pub fn mat_mul(&mut self, a: usize, b: usize) -> usize {
        self.push(ExtractedOp::MatMul(a, b))
    }
    pub fn mat_vec(&mut self, m: usize, v: usize) -> usize {
        self.push(ExtractedOp::MatVec(m, v))
    }
    pub fn unrolled_loop(&mut self, id: u32, trips: u32, body: usize) -> usize {
        self.push(ExtractedOp::UnrolledLoop { id, trips, body })
    }
    pub fn subroutine(&mut self, id: u32, arg: usize) -> usize {
        self.push(ExtractedOp::CallSubroutine { id, arg })
    }
    pub fn finish(self, root: usize) -> CanonicalDag {
        CanonicalDag { nodes: self.nodes, root }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ExtractionCost {
    pub weighted_score: u64,
    pub instruction_weight: u32,
    pub estimated_vgprs: u16,
    pub slm_penalty: u32,
}

fn node_local_cost(
    node: ENode,
    children: &[ExtractionCost],
    profile: &AnvilCapabilityProfile,
) -> ExtractionCost {
    let f16_alu = if profile.has_f16 { 8u64 } else { 10u64 };
    let mat_discount = profile.has_subgroup_matrix || profile.has_coopmat;
    let tbdr_slm_factor = if profile.tbdr_tile_budget > 0 { 2u32 } else { 1u32 };

    let (base_score, iw, vgprs, slm_pen) = match node {
        ENode::Var(_) | ENode::Const(_) => (1u64, 0u32, 1u16, 0u32),
        ENode::Neg(_) | ENode::Add(_, _) | ENode::Sub(_, _) | ENode::Mul(_, _) => (f16_alu, 1, 1, 0),
        ENode::Fma(_, _, _) => (f16_alu.saturating_sub(1).max(1), 1, 1, 0),
        ENode::Div(_, _) => (36, 4, 2, 0),
        ENode::Sqrt(_) => (28, 3, 2, 0),
        ENode::Rsqrt(_) => (20, 2, 2, 0),
        ENode::Sin(_) | ENode::Cos(_) => (38, 4, 2, 0),
        ENode::Pow(_, _) => (90, 8, 3, 0),
        ENode::Normalize(_) => (44, 5, 3, 0),
        ENode::Dot(_, _) => (30, 4, 2, 0),
        ENode::MatVec(_, _) => (if mat_discount { 48 } else { 64 }, 8, 4, 0),
        ENode::MatMul(_, _) => {
            let slm = if profile.slm_bytes <= 16_384 { 40u32 } else { 16u32 }
                .saturating_mul(tbdr_slm_factor);
            (if mat_discount { 120 } else { 180 }, 24, 8, slm)
        }
        ENode::CallSubroutine { .. } => (12, 2, 2, 0),
        ENode::UnrolledLoop { trips, .. } => {
            let body_iw = children.first().map_or(1, |c| c.instruction_weight.max(1));
            (u64::from(trips).saturating_mul(6), trips.saturating_mul(body_iw), 4, 0)
        }
        ENode::DynamicLoop { .. } => (24, 6, 3, 0),
    };

    let mut score = base_score.saturating_add(u64::from(slm_pen));
    let mut total_iw = iw;
    let mut max_child_vgprs = 0u16;
    let mut total_slm = slm_pen;
    for child in children {
        score = score.saturating_add(child.weighted_score);
        if !matches!(node, ENode::UnrolledLoop { .. }) {
            total_iw = total_iw.saturating_add(child.instruction_weight);
        }
        max_child_vgprs = max_child_vgprs.max(child.estimated_vgprs);
        total_slm = total_slm.saturating_add(child.slm_penalty);
    }
    let total_vgprs = max_child_vgprs.saturating_add(vgprs);
    if total_vgprs > profile.max_vgprs_per_thread {
        let excess = u64::from(total_vgprs - profile.max_vgprs_per_thread);
        score = score.saturating_add(excess.saturating_mul(64));
    }
    ExtractionCost {
        weighted_score: score,
        instruction_weight: total_iw,
        estimated_vgprs: total_vgprs,
        slm_penalty: total_slm,
    }
}

pub fn extract_optimal(
    arena: &EGraphArena,
    root: EClassId,
    profile: &AnvilCapabilityProfile,
    budget: &InstructionWeightBudget,
) -> Result<(CanonicalDag, ExtractionCost, InstructionWeightDecision), ForgeError> {
    let root_id = arena.find(root);
    let mut best: BTreeMap<EClassId, (ExtractionCost, ENode)> = BTreeMap::new();
    let max_rounds = arena.eclass_count().saturating_add(2);
    let mut child_costs = Vec::with_capacity(3);

    for _ in 0..max_rounds {
        let mut changed = false;
        for (&cid, nodes) in arena.classes() {
            for &node in nodes {
                child_costs.clear();
                let mut ready = true;
                node.for_each_child(|c| {
                    if let Some((cost, _)) = best.get(&arena.find(c)) {
                        child_costs.push(*cost);
                    } else {
                        ready = false;
                    }
                });
                if !ready {
                    continue;
                }
                let candidate_cost = node_local_cost(node, &child_costs, profile);
                if best.get(&cid).is_none_or(|(prev, _)| candidate_cost < *prev) {
                    best.insert(cid, (candidate_cost, node));
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }

    let root_cost = best
        .get(&root_id)
        .map(|(cost, _)| *cost)
        .ok_or_else(|| ForgeError::Validation("e-graph extraction failed to reach root".to_string()))?;

    let mut builder_nodes = Vec::new();
    let mut memo = BTreeMap::new();
    let mut visiting = BTreeSet::new();
    let dag_root = emit_dag(arena, root_id, &best, &mut memo, &mut visiting, &mut builder_nodes)?;

    let mut dag = CanonicalDag { nodes: builder_nodes, root: dag_root };
    let dag_iw = dag.instruction_weight();
    let decision = budget.evaluate(dag_iw.max(root_cost.instruction_weight));

    if decision.icache_guard_triggered {
        for op in &mut dag.nodes {
            if let ExtractedOp::UnrolledLoop { id, body, .. } = *op {
                *op = ExtractedOp::DynamicLoop { id, trips_override_id: id, body };
            }
        }
    }
    dag.validate()?;
    Ok((dag, root_cost, decision))
}

fn emit_dag(
    arena: &EGraphArena,
    cid: EClassId,
    best: &BTreeMap<EClassId, (ExtractionCost, ENode)>,
    memo: &mut BTreeMap<EClassId, usize>,
    visiting: &mut BTreeSet<EClassId>,
    out: &mut Vec<ExtractedOp>,
) -> Result<usize, ForgeError> {
    let root = arena.find(cid);
    if let Some(&idx) = memo.get(&root) {
        return Ok(idx);
    }
    if !visiting.insert(root) {
        return Err(ForgeError::Validation(
            "e-graph extraction detected cycle in best-cost selection".to_string(),
        ));
    }
    let &(_, node) = best
        .get(&root)
        .ok_or_else(|| ForgeError::Validation("missing e-class in cost table".to_string()))?;
    let mut e = |c: EClassId| emit_dag(arena, c, best, memo, visiting, out);
    let op = match node {
        ENode::Var(v) => ExtractedOp::Var(v),
        ENode::Const(c) => ExtractedOp::Const(c.0),
        ENode::Add(a, b) => ExtractedOp::Add(e(a)?, e(b)?),
        ENode::Sub(a, b) => ExtractedOp::Sub(e(a)?, e(b)?),
        ENode::Mul(a, b) => ExtractedOp::Mul(e(a)?, e(b)?),
        ENode::Div(a, b) => ExtractedOp::Div(e(a)?, e(b)?),
        ENode::Neg(a) => ExtractedOp::Neg(e(a)?),
        ENode::Fma(a, b, c) => ExtractedOp::Fma(e(a)?, e(b)?, e(c)?),
        ENode::Pow(a, b) => ExtractedOp::Pow(e(a)?, e(b)?),
        ENode::Sqrt(a) => ExtractedOp::Sqrt(e(a)?),
        ENode::Rsqrt(a) => ExtractedOp::Rsqrt(e(a)?),
        ENode::Dot(a, b) => ExtractedOp::Dot(e(a)?, e(b)?),
        ENode::MatMul(a, b) => ExtractedOp::MatMul(e(a)?, e(b)?),
        ENode::MatVec(a, b) => ExtractedOp::MatVec(e(a)?, e(b)?),
        ENode::Sin(a) => ExtractedOp::Sin(e(a)?),
        ENode::Cos(a) => ExtractedOp::Cos(e(a)?),
        ENode::Normalize(a) => ExtractedOp::Normalize(e(a)?),
        ENode::CallSubroutine { id, arg } => ExtractedOp::CallSubroutine { id, arg: e(arg)? },
        ENode::UnrolledLoop { id, trips, body } => {
            ExtractedOp::UnrolledLoop { id, trips, body: e(body)? }
        }
        ENode::DynamicLoop { id, trips_override_id, body } => {
            ExtractedOp::DynamicLoop { id, trips_override_id, body: e(body)? }
        }
    };
    visiting.remove(&root);
    let idx = out.len();
    out.push(op);
    memo.insert(root, idx);
    Ok(idx)
}
