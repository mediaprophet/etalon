//! Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.
//! Arena-IR automatic differentiation (forward JVP, reverse VJP, VGPR checkpointing).

pub mod activity;
pub mod hvp;
pub mod jvp;
pub mod peephole;
pub mod register_checkpoint;
pub mod vjp;
pub mod warp_reduce;

use serde::{Deserialize, Serialize};
use thiserror::Error;

pub use jvp::eval_jvp;
pub use register_checkpoint::{
    default_vgpr_budget, estimate_waves_per_simd, plan_checkpoints, plan_checkpoints_with_budget,
    plan_uncheckpointed, validate_plan, BASE_VJP_VGPRS, OP_SCRATCH_VGPRS, RDNA_TARGET_VGPR_BUDGET,
};
pub use vjp::{eval_vjp, eval_vjp_checkpointed};

pub const MAX_DIFF_NODES: usize = 4096;

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AdjointMode {
    ForwardJvp,
    ReverseVjp,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct NodeId(pub u32);

impl NodeId {
    #[inline]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum DiffOp {
    Const(f64),
    Input(u32),
    Add(NodeId, NodeId),
    Sub(NodeId, NodeId),
    Mul(NodeId, NodeId),
    Div(NodeId, NodeId),
    Neg(NodeId),
    Abs(NodeId),
    Max(NodeId, NodeId),
    Min(NodeId, NodeId),
    Clamp { x: NodeId, lo: NodeId, hi: NodeId },
    Pow(NodeId, NodeId),
    Exp(NodeId),
    Log(NodeId),
    Sqrt(NodeId),
    Sin(NodeId),
    Cos(NodeId),
    Fma(NodeId, NodeId, NodeId),
    Dot3 { a: [NodeId; 3], b: [NodeId; 3] },
}

impl DiffOp {
    pub fn visit_operands(&self, mut f: impl FnMut(NodeId)) {
        match *self {
            Self::Const(_) | Self::Input(_) => {}
            Self::Neg(a)
            | Self::Abs(a)
            | Self::Exp(a)
            | Self::Log(a)
            | Self::Sqrt(a)
            | Self::Sin(a)
            | Self::Cos(a) => f(a),
            Self::Add(a, b)
            | Self::Sub(a, b)
            | Self::Mul(a, b)
            | Self::Div(a, b)
            | Self::Max(a, b)
            | Self::Min(a, b)
            | Self::Pow(a, b) => {
                f(a);
                f(b);
            }
            Self::Clamp { x, lo, hi } => {
                f(x);
                f(lo);
                f(hi);
            }
            Self::Fma(a, b, c) => {
                f(a);
                f(b);
                f(c);
            }
            Self::Dot3 { a, b } => a.into_iter().chain(b).for_each(f),
        }
    }

    #[inline]
    pub const fn is_leaf(&self) -> bool {
        matches!(self, Self::Const(_) | Self::Input(_))
    }

    #[inline]
    pub const fn needs_primal_output_in_vjp(&self) -> bool {
        matches!(
            self,
            Self::Div(_, _) | Self::Exp(_) | Self::Sqrt(_) | Self::Pow(_, _)
        )
    }
}

#[derive(Error, Debug, Clone, PartialEq, Eq)]
pub enum AutodiffError {
    #[error("diff graph exceeds max node limit {limit}: got {count}")]
    TooManyNodes { count: usize, limit: usize },
    #[error("diff graph has no outputs")]
    EmptyOutputs,
    #[error("invalid node handle {handle} (node count {node_count})")]
    InvalidNodeHandle { handle: usize, node_count: usize },
    #[error("invalid input index {index} (input count {num_inputs})")]
    InvalidInputIndex { index: usize, num_inputs: usize },
    #[error("cycle detected at node {node}")]
    CycleDetected { node: usize },
    #[error("non-topological edge from node {node} to operand {operand}")]
    NonTopologicalEdge { node: usize, operand: usize },
    #[error("length mismatch for {kind}: expected {expected}, got {got}")]
    LengthMismatch {
        kind: &'static str,
        expected: usize,
        got: usize,
    },
    #[error("non-finite value in {context}")]
    NonFinite { context: &'static str },
    #[error("domain error in {op}: {detail}")]
    DomainError {
        op: &'static str,
        detail: &'static str,
    },
    #[error("VGPR budget {budget} cannot fit minimum required {required} VGPRs without spilling")]
    VgprBudgetExceeded { required: u16, budget: u16 },
    #[error("invalid checkpoint plan: {0}")]
    InvalidCheckpointPlan(String),
    #[error("invalid WGSL entry point identifier `{0}`")]
    InvalidEntryPoint(String),
    #[error("WGSL parse error: {0}")]
    WgslParse(String),
    #[error("WGSL validation error: {0}")]
    WgslValidation(String),
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DiffGraph {
    pub num_inputs: usize,
    pub nodes: Vec<DiffOp>,
    pub outputs: Vec<NodeId>,
}

impl DiffGraph {
    pub fn from_parts(
        num_inputs: usize,
        nodes: Vec<DiffOp>,
        outputs: Vec<NodeId>,
    ) -> Result<Self, AutodiffError> {
        let g = Self {
            num_inputs,
            nodes,
            outputs,
        };
        g.validate()?;
        Ok(g)
    }

    pub fn validate(&self) -> Result<(), AutodiffError> {
        let count = self.nodes.len();
        if count > MAX_DIFF_NODES {
            return Err(AutodiffError::TooManyNodes {
                count,
                limit: MAX_DIFF_NODES,
            });
        }
        if self.outputs.is_empty() {
            return Err(AutodiffError::EmptyOutputs);
        }
        for op in &self.nodes {
            match *op {
                DiffOp::Const(c) if !c.is_finite() => {
                    return Err(AutodiffError::NonFinite {
                        context: "const node",
                    });
                }
                DiffOp::Input(i) if (i as usize) >= self.num_inputs => {
                    return Err(AutodiffError::InvalidInputIndex {
                        index: i as usize,
                        num_inputs: self.num_inputs,
                    });
                }
                _ => {
                    let mut bad = None;
                    op.visit_operands(|id| {
                        if bad.is_none() && id.index() >= count {
                            bad = Some(id.index());
                        }
                    });
                    if let Some(handle) = bad {
                        return Err(AutodiffError::InvalidNodeHandle {
                            handle,
                            node_count: count,
                        });
                    }
                }
            }
        }
        for out in &self.outputs {
            if out.index() >= count {
                return Err(AutodiffError::InvalidNodeHandle {
                    handle: out.index(),
                    node_count: count,
                });
            }
        }
        detect_cycles(&self.nodes)?;
        for (idx, op) in self.nodes.iter().enumerate() {
            let mut forward = None;
            op.visit_operands(|id| {
                if forward.is_none() && id.index() >= idx {
                    forward = Some(id.index());
                }
            });
            if let Some(operand) = forward {
                return Err(AutodiffError::NonTopologicalEdge { node: idx, operand });
            }
        }
        Ok(())
    }
}

fn detect_cycles(nodes: &[DiffOp]) -> Result<(), AutodiffError> {
    let mut state = vec![0u8; nodes.len()];
    let mut stack = Vec::new();
    for start in 0..nodes.len() {
        if state[start] != 0 {
            continue;
        }
        stack.push((start, false));
        while let Some((node, exiting)) = stack.pop() {
            if exiting {
                state[node] = 2;
                continue;
            }
            if state[node] == 2 {
                continue;
            }
            if state[node] == 1 {
                return Err(AutodiffError::CycleDetected { node });
            }
            state[node] = 1;
            stack.push((node, true));
            let mut cycle = None;
            nodes[node].visit_operands(|op| {
                let target = op.index();
                if state[target] == 1 {
                    cycle = Some(target);
                } else if state[target] == 0 {
                    stack.push((target, false));
                }
            });
            if let Some(c) = cycle {
                return Err(AutodiffError::CycleDetected { node: c });
            }
        }
    }
    Ok(())
}

#[derive(Clone, Debug, Default)]
pub struct DiffGraphBuilder {
    num_inputs: usize,
    nodes: Vec<DiffOp>,
}

macro_rules! builder_unops {
    ($($name:ident => $variant:ident),+ $(,)?) => {
        $(pub fn $name(&mut self, a: NodeId) -> NodeId { self.push(DiffOp::$variant(a)) })+
    };
}
macro_rules! builder_binops {
    ($($name:ident => $variant:ident),+ $(,)?) => {
        $(pub fn $name(&mut self, a: NodeId, b: NodeId) -> NodeId { self.push(DiffOp::$variant(a, b)) })+
    };
}

impl DiffGraphBuilder {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn input(&mut self) -> NodeId {
        let idx = self.num_inputs;
        self.num_inputs += 1;
        self.push(DiffOp::Input(idx as u32))
    }

    pub fn constant(&mut self, value: f64) -> NodeId {
        self.push(DiffOp::Const(value))
    }

    pub fn push(&mut self, op: DiffOp) -> NodeId {
        let id = NodeId(self.nodes.len() as u32);
        self.nodes.push(op);
        id
    }

    builder_unops!(neg => Neg, abs => Abs, exp => Exp, log => Log, sqrt => Sqrt, sin => Sin, cos => Cos);
    builder_binops!(add => Add, sub => Sub, mul => Mul, div => Div, max => Max, min => Min, pow => Pow);

    pub fn clamp(&mut self, x: NodeId, lo: NodeId, hi: NodeId) -> NodeId {
        self.push(DiffOp::Clamp { x, lo, hi })
    }

    pub fn fma(&mut self, a: NodeId, b: NodeId, c: NodeId) -> NodeId {
        self.push(DiffOp::Fma(a, b, c))
    }

    pub fn dot3(&mut self, a: [NodeId; 3], b: [NodeId; 3]) -> NodeId {
        self.push(DiffOp::Dot3 { a, b })
    }

    pub fn finish(self, outputs: Vec<NodeId>) -> Result<DiffGraph, AutodiffError> {
        DiffGraph::from_parts(self.num_inputs, self.nodes, outputs)
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CheckpointSegment {
    pub start: usize,
    pub end: usize,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CheckpointPlan {
    pub recompute_nodes: Vec<NodeId>,
    pub saved_nodes: Vec<NodeId>,
    pub segments: Vec<CheckpointSegment>,
    pub max_vgpr_budget: u16,
    pub estimated_peak_vgprs: u16,
    pub estimated_waves_per_simd: u16,
    pub estimated_recompute_ops: usize,
    pub spills_to_global: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DerivativeResult {
    pub mode: AdjointMode,
    pub primals: Vec<f64>,
    pub derivatives: Vec<f64>,
    pub peak_live_slots: usize,
    pub recompute_evals: usize,
}

#[inline]
pub(crate) fn ensure_finite(value: f64, context: &'static str) -> Result<f64, AutodiffError> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(AutodiffError::NonFinite { context })
    }
}

pub(crate) fn validate_inputs(graph: &DiffGraph, inputs: &[f64]) -> Result<(), AutodiffError> {
    graph.validate()?;
    if inputs.len() != graph.num_inputs {
        return Err(AutodiffError::LengthMismatch {
            kind: "inputs",
            expected: graph.num_inputs,
            got: inputs.len(),
        });
    }
    for &x in inputs {
        ensure_finite(x, "input")?;
    }
    Ok(())
}

pub(crate) use jvp::eval_op_primal;

pub fn eval_primal(graph: &DiffGraph, inputs: &[f64]) -> Result<Vec<f64>, AutodiffError> {
    validate_inputs(graph, inputs)?;
    let mut values = Vec::with_capacity(graph.nodes.len());
    for op in &graph.nodes {
        values.push(eval_op_primal(op, &values, inputs)?);
    }
    Ok(graph.outputs.iter().map(|o| values[o.index()]).collect())
}

pub fn differentiate(
    graph: &DiffGraph,
    mode: AdjointMode,
    inputs: &[f64],
    seeds: &[f64],
    checkpoint_plan: Option<&CheckpointPlan>,
) -> Result<DerivativeResult, AutodiffError> {
    match mode {
        AdjointMode::ForwardJvp => eval_jvp(graph, inputs, seeds),
        AdjointMode::ReverseVjp => match checkpoint_plan {
            Some(plan) => eval_vjp_checkpointed(graph, inputs, seeds, plan),
            None => eval_vjp(graph, inputs, seeds),
        },
    }
}

pub fn emit_wgsl_derivative(
    graph: &DiffGraph,
    mode: AdjointMode,
    entry_point: &str,
    checkpoint_plan: Option<&CheckpointPlan>,
) -> Result<String, AutodiffError> {
    jvp::emit_wgsl_derivative_impl(graph, mode, entry_point, checkpoint_plan)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_cycles_oob_and_non_finite() {
        let mk = |ni, n, o| DiffGraph::from_parts(ni, n, o);
        assert!(matches!(
            mk(1, vec![DiffOp::Add(NodeId(1), NodeId(0)), DiffOp::Neg(NodeId(0))], vec![NodeId(0)]),
            Err(AutodiffError::CycleDetected { .. })
        ));
        assert!(matches!(
            mk(1, vec![DiffOp::Neg(NodeId(0))], vec![NodeId(0)]),
            Err(AutodiffError::CycleDetected { .. })
        ));
        assert!(matches!(
            mk(1, vec![DiffOp::Neg(NodeId(9))], vec![NodeId(0)]),
            Err(AutodiffError::InvalidNodeHandle { handle: 9, .. })
        ));
        assert!(matches!(
            mk(1, vec![DiffOp::Input(0)], vec![NodeId(3)]),
            Err(AutodiffError::InvalidNodeHandle { handle: 3, .. })
        ));
        assert!(matches!(
            mk(1, vec![DiffOp::Input(2)], vec![NodeId(0)]),
            Err(AutodiffError::InvalidInputIndex { index: 2, .. })
        ));
        assert!(matches!(
            mk(0, vec![DiffOp::Const(f64::NAN)], vec![NodeId(0)]),
            Err(AutodiffError::NonFinite { .. })
        ));
        assert!(matches!(
            mk(1, vec![DiffOp::Neg(NodeId(1)), DiffOp::Input(0)], vec![NodeId(0)]),
            Err(AutodiffError::NonTopologicalEdge { .. })
        ));
        let ok = mk(1, vec![DiffOp::Input(0)], vec![NodeId(0)]).unwrap();
        for bad in ["", "_", "__priv", "return", "fn", "1abc"] {
            assert!(matches!(
                emit_wgsl_derivative(&ok, AdjointMode::ForwardJvp, bad, None),
                Err(AutodiffError::InvalidEntryPoint(_))
            ));
        }
    }
}
