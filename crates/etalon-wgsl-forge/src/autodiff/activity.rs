//! Copyright (c) 2026-2027 Timothy Charles Holborn. CC BY-NC-ND 4.0.
//! Pre-AD Enzyme-style differential activity, `#[no_grad]`, and `ToBeRecorded` (`TBR`) analysis.

use serde::{Deserialize, Serialize};

use super::jvp::eval_op_primal;
use super::{
    ensure_finite, validate_inputs, AdjointMode, AutodiffError, DerivativeResult, DiffGraph,
    DiffOp, NodeId,
};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActivityConfig {
    pub trainable_inputs: Vec<bool>,
    pub differentiable_outputs: Vec<bool>,
    pub no_grad_nodes: Vec<bool>,
}

impl ActivityConfig {
    pub fn all_active(graph: &DiffGraph) -> Self {
        Self {
            trainable_inputs: vec![true; graph.num_inputs],
            differentiable_outputs: vec![true; graph.outputs.len()],
            no_grad_nodes: vec![false; graph.nodes.len()],
        }
    }

    pub fn with_trainable_inputs(graph: &DiffGraph, trainable_inputs: Vec<bool>) -> Self {
        Self {
            trainable_inputs,
            differentiable_outputs: vec![true; graph.outputs.len()],
            no_grad_nodes: vec![false; graph.nodes.len()],
        }
    }

    pub fn mark_no_grad(&mut self, nodes: &[NodeId]) -> Result<(), AutodiffError> {
        let count = self.no_grad_nodes.len();
        for &id in nodes {
            if id.index() >= count {
                return Err(AutodiffError::InvalidNodeHandle { handle: id.index(), node_count: count });
            }
            self.no_grad_nodes[id.index()] = true;
        }
        Ok(())
    }

    pub fn with_no_grad(mut self, nodes: &[NodeId]) -> Result<Self, AutodiffError> {
        self.mark_no_grad(nodes)?;
        Ok(self)
    }

    pub fn with_active_outputs(mut self, differentiable_outputs: Vec<bool>) -> Self {
        self.differentiable_outputs = differentiable_outputs;
        self
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActivityReport {
    pub active_val: Vec<bool>,
    pub useful_adj: Vec<bool>,
    pub active: Vec<bool>,
    pub to_be_recorded: Vec<bool>,
    pub tbr_nodes: Vec<NodeId>,
    pub naive_saved_count: usize,
    pub tbr_saved_count: usize,
    pub vgprs_freed: usize,
}

impl ActivityReport {
    #[inline]
    pub fn is_active(&self, id: NodeId) -> bool {
        self.active.get(id.index()).copied().unwrap_or(false)
    }

    #[inline]
    pub fn is_tbr(&self, id: NodeId) -> bool {
        self.to_be_recorded.get(id.index()).copied().unwrap_or(false)
    }
}

#[inline]
fn is_const_eq(graph: &DiffGraph, id: NodeId, target: f64) -> bool {
    matches!(graph.nodes[id.index()], DiffOp::Const(c) if c == target)
}

fn visit_differential_edges(graph: &DiffGraph, op: &DiffOp, mut f: impl FnMut(NodeId, bool)) {
    match *op {
        DiffOp::Const(_) | DiffOp::Input(_) => {}
        DiffOp::Neg(a) | DiffOp::Abs(a) | DiffOp::Exp(a) | DiffOp::Log(a) | DiffOp::Sqrt(a) | DiffOp::Sin(a) | DiffOp::Cos(a) => f(a, true),
        DiffOp::Add(a, b) | DiffOp::Sub(a, b) | DiffOp::Max(a, b) | DiffOp::Min(a, b) => { f(a, true); f(b, true); }
        DiffOp::Mul(a, b) => { f(a, !is_const_eq(graph, b, 0.0)); f(b, !is_const_eq(graph, a, 0.0)); }
        DiffOp::Div(a, b) => { f(a, true); f(b, !is_const_eq(graph, a, 0.0)); }
        DiffOp::Clamp { x, lo, hi } => { f(x, true); f(lo, true); f(hi, true); }
        DiffOp::Pow(a, b) => {
            f(a, !is_const_eq(graph, b, 0.0));
            f(b, !is_const_eq(graph, a, 1.0) && !is_const_eq(graph, a, 0.0));
        }
        DiffOp::Fma(a, b, c) => {
            f(a, !is_const_eq(graph, b, 0.0));
            f(b, !is_const_eq(graph, a, 0.0));
            f(c, true);
        }
        DiffOp::Dot3 { a, b } => {
            for k in 0..3 {
                f(a[k], !is_const_eq(graph, b[k], 0.0));
                f(b[k], !is_const_eq(graph, a[k], 0.0));
            }
        }
    }
}

pub fn analyze_activity(graph: &DiffGraph, config: &ActivityConfig) -> Result<ActivityReport, AutodiffError> {
    graph.validate()?;
    let n = graph.nodes.len();
    for (kind, got, expected) in [
        ("trainable_inputs", config.trainable_inputs.len(), graph.num_inputs),
        ("differentiable_outputs", config.differentiable_outputs.len(), graph.outputs.len()),
        ("no_grad_nodes", config.no_grad_nodes.len(), n),
    ] {
        if got != expected {
            return Err(AutodiffError::LengthMismatch { kind, expected, got });
        }
    }

    let mut active_val = vec![false; n];
    for (v, op) in graph.nodes.iter().enumerate() {
        if config.no_grad_nodes[v] {
            continue;
        }
        active_val[v] = match *op {
            DiffOp::Const(_) => false,
            DiffOp::Input(i) => config.trainable_inputs[i as usize],
            _ => {
                let mut flows = false;
                visit_differential_edges(graph, op, |u, nz| flows |= nz && active_val[u.index()]);
                flows
            }
        };
    }

    let mut useful_adj = vec![false; n];
    for (o_idx, &out_id) in graph.outputs.iter().enumerate() {
        if config.differentiable_outputs[o_idx] && !config.no_grad_nodes[out_id.index()] {
            useful_adj[out_id.index()] = true;
        }
    }
    for w in (0..n).rev() {
        if !useful_adj[w] || config.no_grad_nodes[w] {
            continue;
        }
        visit_differential_edges(graph, &graph.nodes[w], |u, nz| {
            if nz && !config.no_grad_nodes[u.index()] {
                useful_adj[u.index()] = true;
            }
        });
    }

    let active: Vec<bool> = active_val.iter().zip(&useful_adj).map(|(&av, &ua)| av && ua).collect();
    let mut to_be_recorded = vec![false; n];
    let mut mark = |id: NodeId| {
        if !graph.nodes[id.index()].is_leaf() {
            to_be_recorded[id.index()] = true;
        }
    };
    for (w, op) in graph.nodes.iter().enumerate() {
        if !active[w] {
            continue;
        }
        let wid = NodeId(w as u32);
        match *op {
            DiffOp::Const(_) | DiffOp::Input(_) | DiffOp::Add(_, _) | DiffOp::Sub(_, _) | DiffOp::Neg(_) => {}
            DiffOp::Mul(a, b) | DiffOp::Fma(a, b, _) => {
                if active[a.index()] { mark(b); }
                if active[b.index()] { mark(a); }
            }
            DiffOp::Div(a, b) => {
                if active[a.index()] || active[b.index()] { mark(b); }
                if active[b.index()] { mark(wid); }
            }
            DiffOp::Abs(a) | DiffOp::Log(a) | DiffOp::Sin(a) | DiffOp::Cos(a) => {
                if active[a.index()] { mark(a); }
            }
            DiffOp::Exp(a) | DiffOp::Sqrt(a) => {
                if active[a.index()] { mark(wid); }
            }
            DiffOp::Max(a, b) | DiffOp::Min(a, b) => {
                if active[a.index()] || active[b.index()] { mark(a); mark(b); }
            }
            DiffOp::Clamp { x, lo, hi } => {
                if active[x.index()] || active[lo.index()] || active[hi.index()] {
                    mark(x); mark(lo); mark(hi);
                }
            }
            DiffOp::Pow(a, b) => {
                if active[a.index()] || active[b.index()] { mark(a); mark(b); }
                if active[b.index()] { mark(wid); }
            }
            DiffOp::Dot3 { a, b } => {
                for k in 0..3 {
                    if active[a[k].index()] { mark(b[k]); }
                    if active[b[k].index()] { mark(a[k]); }
                }
            }
        }
    }

    let naive_saved_count = graph.nodes.iter().filter(|op| !op.is_leaf()).count();
    let tbr_nodes: Vec<NodeId> = to_be_recorded
        .iter()
        .enumerate()
        .filter_map(|(i, &rec)| rec.then_some(NodeId(i as u32)))
        .collect();
    let tbr_saved_count = tbr_nodes.len();
    Ok(ActivityReport {
        active_val,
        useful_adj,
        active,
        to_be_recorded,
        tbr_nodes,
        naive_saved_count,
        tbr_saved_count,
        vgprs_freed: naive_saved_count.saturating_sub(tbr_saved_count),
    })
}

pub fn eval_vjp_with_activity(
    graph: &DiffGraph,
    inputs: &[f64],
    cotangents: &[f64],
    config: &ActivityConfig,
) -> Result<(DerivativeResult, ActivityReport), AutodiffError> {
    validate_inputs(graph, inputs)?;
    if cotangents.len() != graph.outputs.len() {
        return Err(AutodiffError::LengthMismatch { kind: "cotangents", expected: graph.outputs.len(), got: cotangents.len() });
    }
    for &c in cotangents {
        ensure_finite(c, "cotangent seed")?;
    }
    let report = analyze_activity(graph, config)?;
    let n = graph.nodes.len();
    let mut fwd = Vec::with_capacity(n);
    for op in &graph.nodes {
        fwd.push(eval_op_primal(op, &fwd, inputs)?);
    }
    let primals: Vec<f64> = graph.outputs.iter().map(|o| fwd[o.index()]).collect();
    let tbr_tape: Vec<Option<f64>> = (0..n)
        .map(|i| match graph.nodes[i] {
            DiffOp::Const(c) => Some(c),
            DiffOp::Input(k) => Some(inputs[k as usize]),
            _ if report.to_be_recorded[i] => Some(fwd[i]),
            _ => None,
        })
        .collect();
    drop(fwd);

    let load = |id: NodeId| -> Result<f64, AutodiffError> {
        tbr_tape[id.index()].ok_or_else(|| AutodiffError::InvalidCheckpointPlan(format!("TBR omitted primal {}", id.index())))
    };
    let (mut adj, mut in_grads) = (vec![0.0; n], vec![0.0; graph.num_inputs]);
    for (o_idx, (&out_id, &seed)) in graph.outputs.iter().zip(cotangents).enumerate() {
        if config.differentiable_outputs[o_idx] && report.active[out_id.index()] {
            adj[out_id.index()] = ensure_finite(adj[out_id.index()] + seed, "output cotangent")?;
        }
    }
    let acc = |dst: NodeId, d: f64, adj: &mut [f64]| -> Result<(), AutodiffError> {
        if report.active[dst.index()] {
            adj[dst.index()] = ensure_finite(adj[dst.index()] + d, "adjoint accumulation")?;
        }
        Ok(())
    };

    for i in (0..n).rev() {
        let a_bar = adj[i];
        if !report.active[i] || a_bar == 0.0 {
            continue;
        }
        let wid = NodeId(i as u32);
        match graph.nodes[i] {
            DiffOp::Const(_) => {}
            DiffOp::Input(k) => in_grads[k as usize] = ensure_finite(in_grads[k as usize] + a_bar, "input gradient")?,
            DiffOp::Add(a, b) => { acc(a, a_bar, &mut adj)?; acc(b, a_bar, &mut adj)?; }
            DiffOp::Sub(a, b) => { acc(a, a_bar, &mut adj)?; acc(b, -a_bar, &mut adj)?; }
            DiffOp::Neg(a) => acc(a, -a_bar, &mut adj)?,
            DiffOp::Mul(a, b) => {
                if report.active[a.index()] { acc(a, a_bar * load(b)?, &mut adj)?; }
                if report.active[b.index()] { acc(b, a_bar * load(a)?, &mut adj)?; }
            }
            DiffOp::Div(a, b) => {
                let vb = load(b)?;
                if vb == 0.0 { return Err(AutodiffError::DomainError { op: "div", detail: "division by zero" }); }
                if report.active[a.index()] { acc(a, a_bar * ensure_finite(1.0 / vb, "div d_a")?, &mut adj)?; }
                if report.active[b.index()] { acc(b, a_bar * ensure_finite(-load(wid)? / vb, "div d_b")?, &mut adj)?; }
            }
            DiffOp::Abs(a) => {
                let va = load(a)?;
                acc(a, a_bar * if va > 0.0 { 1.0 } else if va < 0.0 { -1.0 } else { 0.0 }, &mut adj)?;
            }
            DiffOp::Max(a, b) => acc(if load(a)? >= load(b)? { a } else { b }, a_bar, &mut adj)?,
            DiffOp::Min(a, b) => acc(if load(a)? <= load(b)? { a } else { b }, a_bar, &mut adj)?,
            DiffOp::Clamp { x, lo, hi } => {
                let (vx, vlo, vhi) = (load(x)?, load(lo)?, load(hi)?);
                if vlo > vhi { return Err(AutodiffError::DomainError { op: "clamp", detail: "lo > hi" }); }
                acc(if vx < vlo { lo } else if vx > vhi { hi } else { x }, a_bar, &mut adj)?;
            }
            DiffOp::Pow(a, b) => {
                let (va, vb) = (load(a)?, load(b)?);
                if va == 0.0 {
                    if vb < 1.0 { return Err(AutodiffError::DomainError { op: "pow", detail: "singular derivative at 0" }); }
                    if report.active[a.index()] && vb == 1.0 { acc(a, a_bar, &mut adj)?; }
                } else {
                    if report.active[a.index()] { acc(a, a_bar * ensure_finite(vb * va.powf(vb - 1.0), "pow d_base")?, &mut adj)?; }
                    if report.active[b.index()] { acc(b, a_bar * ensure_finite(load(wid)? * va.ln(), "pow d_exp")?, &mut adj)?; }
                }
            }
            DiffOp::Exp(a) => acc(a, a_bar * load(wid)?, &mut adj)?,
            DiffOp::Log(a) => {
                let va = load(a)?;
                if va <= 0.0 { return Err(AutodiffError::DomainError { op: "log", detail: "non-positive operand" }); }
                acc(a, a_bar * ensure_finite(1.0 / va, "log d_a")?, &mut adj)?;
            }
            DiffOp::Sqrt(a) => {
                let pw = load(wid)?;
                if pw <= 0.0 { return Err(AutodiffError::DomainError { op: "sqrt", detail: "non-positive derivative domain" }); }
                acc(a, a_bar * ensure_finite(1.0 / (2.0 * pw), "sqrt d_a")?, &mut adj)?;
            }
            DiffOp::Sin(a) => acc(a, a_bar * load(a)?.cos(), &mut adj)?,
            DiffOp::Cos(a) => acc(a, a_bar * (-load(a)?.sin()), &mut adj)?,
            DiffOp::Fma(a, b, c) => {
                if report.active[a.index()] { acc(a, a_bar * load(b)?, &mut adj)?; }
                if report.active[b.index()] { acc(b, a_bar * load(a)?, &mut adj)?; }
                acc(c, a_bar, &mut adj)?;
            }
            DiffOp::Dot3 { a, b } => {
                for k in 0..3 {
                    if report.active[a[k].index()] { acc(a[k], a_bar * load(b[k])?, &mut adj)?; }
                    if report.active[b[k].index()] { acc(b[k], a_bar * load(a[k])?, &mut adj)?; }
                }
            }
        }
    }

    let active_in_count = config.trainable_inputs.iter().filter(|&&f| f).count();
    let active_node_count = report.active.iter().filter(|&&f| f).count();
    Ok((
        DerivativeResult {
            mode: AdjointMode::ReverseVjp,
            primals,
            derivatives: in_grads,
            peak_live_slots: report.tbr_saved_count + active_node_count + active_in_count,
            recompute_evals: 0,
        },
        report,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::autodiff::{eval_vjp, DiffGraphBuilder};

    #[test]
    fn tbr_omits_primal_multiplied_by_frozen_q42_mask_and_prunes_no_grad() {
        let mut b = DiffGraphBuilder::new();
        let (x, q42_mask, frozen_w, stop_x) = (b.input(), b.input(), b.input(), b.input());
        let c_two = b.constant(2.0);
        let x_lin = b.add(x, c_two);
        let v = b.exp(x_lin);
        let masked = b.mul(v, q42_mask);
        let frozen_sq = b.mul(frozen_w, frozen_w);
        let ng_branch = b.sin(stop_x);
        let sum1 = b.add(masked, frozen_sq);
        let out = b.add(sum1, ng_branch);
        let dead_active = b.cos(x);
        let g = b.finish(vec![out, dead_active]).unwrap();

        let cfg = ActivityConfig::with_trainable_inputs(&g, vec![true, false, false, true])
            .with_no_grad(&[ng_branch])
            .unwrap()
            .with_active_outputs(vec![true, false]);

        let inputs = [0.75, 1.0, 3.5, 0.4];
        let (act_res, rep) = eval_vjp_with_activity(&g, &inputs, &[1.0, 0.0], &cfg).unwrap();
        let full = eval_vjp(&g, &inputs, &[1.0, 0.0]).unwrap();

        assert!(rep.is_active(v) && !rep.is_active(q42_mask) && !rep.is_tbr(x_lin));
        assert!(!rep.is_active(frozen_sq) && !rep.is_active(ng_branch) && !rep.is_active(dead_active));
        assert!((act_res.derivatives[0] - full.derivatives[0]).abs() <= 1.0e-15);
        assert_eq!(&act_res.derivatives[1..], &[0.0, 0.0, 0.0]);
        assert!(rep.vgprs_freed >= 5);

        let mut b2 = DiffGraphBuilder::new();
        let (p, mask) = (b2.input(), b2.input());
        let lin = b2.add(p, p);
        let prod = b2.mul(lin, mask);
        let g2 = b2.finish(vec![prod]).unwrap();
        let rep2 = analyze_activity(&g2, &ActivityConfig::with_trainable_inputs(&g2, vec![true, false])).unwrap();
        assert!(!rep2.is_tbr(lin), "Mul(v, u) must NOT record v when Active[u] == false");
        assert_eq!((rep2.tbr_saved_count, rep2.vgprs_freed), (0, 2));
    }
}
