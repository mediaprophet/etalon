//! Copyright (c) 2026-2027 Timothy Charles Holborn. CC BY-NC-ND 4.0.
//! Linear-time $O(|V|)$ Forward-over-Reverse (`FoR`) dual-number HVP evaluator, SSA DAG builder,
//! and `.10d` eikonal / Laplacian / mean-curvature second-order operators (`D06-10`).

use serde::{Deserialize, Serialize};

use super::{
    ensure_finite, eval_primal, eval_vjp, validate_inputs, AutodiffError, DiffGraph,
    DiffGraphBuilder, DiffOp, NodeId,
};

#[derive(Copy, Clone, Debug, Default, PartialEq)]
struct Dual64 { re: f64, du: f64 }

impl Dual64 {
    const fn c(re: f64) -> Self { Self { re, du: 0.0 } }
    fn ok(re: f64, du: f64, ctx: &'static str) -> Result<Self, AutodiffError> {
        Ok(Self { re: ensure_finite(re, ctx)?, du: ensure_finite(du, ctx)? })
    }
    fn add(self, r: Self) -> Result<Self, AutodiffError> { Self::ok(self.re + r.re, self.du + r.du, "dual add") }
    fn sub(self, r: Self) -> Result<Self, AutodiffError> { Self::ok(self.re - r.re, self.du - r.du, "dual sub") }
    fn mul(self, r: Self) -> Result<Self, AutodiffError> { Self::ok(self.re * r.re, self.du * r.re + self.re * r.du, "dual mul") }
    fn neg(self) -> Self { Self { re: -self.re, du: -self.du } }
    fn div(self, r: Self) -> Result<Self, AutodiffError> {
        if r.re == 0.0 { return Err(AutodiffError::DomainError { op: "div", detail: "division by zero" }); }
        let q = self.re / r.re;
        Self::ok(q, (self.du - q * r.du) / r.re, "dual div")
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HvpResult { pub primals: Vec<f64>, pub gradients: Vec<f64>, pub hvp: Vec<f64> }

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EikonalCurvatureReport {
    pub field_value: f64,
    pub spatial_grad: Vec<f64>,
    pub grad_norm: f64,
    pub eikonal_residual: f64,
    pub eikonal_grad_all_inputs: Vec<f64>,
    pub laplacian: f64,
    pub divergence_unit_normal: f64,
    pub mean_curvature: f64,
}

#[derive(Clone, Debug)]
pub struct SynthesizedHvpDag { pub dag: DiffGraph, pub num_primal_inputs: usize, pub num_primal_outputs: usize }

impl SynthesizedHvpDag {
    pub fn eval(&self, inputs: &[f64], tangents: &[f64], cotangents: &[f64]) -> Result<HvpResult, AutodiffError> {
        let (m, k) = (self.num_primal_inputs, self.num_primal_outputs);
        for (kind, got, expected) in [("inputs", inputs.len(), m), ("tangents", tangents.len(), m), ("cotangents", cotangents.len(), k)] {
            if got != expected { return Err(AutodiffError::LengthMismatch { kind, expected, got }); }
        }
        let mut packed = Vec::with_capacity(2 * m + k);
        packed.extend_from_slice(inputs); packed.extend_from_slice(tangents); packed.extend_from_slice(cotangents);
        let all = eval_primal(&self.dag, &packed)?;
        Ok(HvpResult { primals: all[..k].to_vec(), gradients: all[k..k + m].to_vec(), hvp: all[k + m..k + 2 * m].to_vec() })
    }
}

/// Branchless overflow-free and kink-exact softplus: `m + ln(exp(x - m) + exp(-m))` (`m = max(x, 0)`).
pub fn push_stable_softplus(b: &mut DiffGraphBuilder, x: NodeId) -> NodeId {
    let zero = b.constant(0.0);
    let m = b.max(x, zero);
    let (xm, nm) = (b.sub(x, m), b.neg(m));
    let (e1, e2) = (b.exp(xm), b.exp(nm));
    let sum = b.add(e1, e2);
    let lg = b.log(sum);
    b.add(m, lg)
}

fn eval_dual_op(op: &DiffOp, v: &[Dual64], ins: &[f64], tans: &[f64]) -> Result<Dual64, AutodiffError> {
    match *op {
        DiffOp::Const(c) => Ok(Dual64::c(c)),
        DiffOp::Input(i) => Ok(Dual64 { re: ins[i as usize], du: tans[i as usize] }),
        DiffOp::Add(a, b) => v[a.index()].add(v[b.index()]),
        DiffOp::Sub(a, b) => v[a.index()].sub(v[b.index()]),
        DiffOp::Mul(a, b) => v[a.index()].mul(v[b.index()]),
        DiffOp::Div(a, b) => v[a.index()].div(v[b.index()]),
        DiffOp::Neg(a) => Ok(v[a.index()].neg()),
        DiffOp::Abs(a) => {
            let x = v[a.index()];
            Ok(if x.re > 0.0 { x } else if x.re < 0.0 { x.neg() } else { Dual64::c(0.0) })
        }
        DiffOp::Max(a, b) => Ok(if v[a.index()].re >= v[b.index()].re { v[a.index()] } else { v[b.index()] }),
        DiffOp::Min(a, b) => Ok(if v[a.index()].re <= v[b.index()].re { v[a.index()] } else { v[b.index()] }),
        DiffOp::Clamp { x, lo, hi } => {
            let (vx, vlo, vhi) = (v[x.index()], v[lo.index()], v[hi.index()]);
            if vlo.re > vhi.re { return Err(AutodiffError::DomainError { op: "clamp", detail: "lo > hi" }); }
            Ok(if vx.re < vlo.re { vlo } else if vx.re > vhi.re { vhi } else { vx })
        }
        DiffOp::Pow(a, b) => {
            let (va, vb) = (v[a.index()], v[b.index()]);
            if va.re < 0.0 || (va.re == 0.0 && vb.re <= 0.0) {
                return Err(AutodiffError::DomainError { op: "pow", detail: "invalid base/exponent" });
            }
            let p = ensure_finite(va.re.powf(vb.re), "pow primal")?;
            let du = if va.re == 0.0 {
                if vb.re < 1.0 { return Err(AutodiffError::DomainError { op: "pow", detail: "singular derivative at 0" }); }
                if vb.re == 1.0 { va.du } else { 0.0 }
            } else {
                vb.re * va.re.powf(vb.re - 1.0) * va.du + p * va.re.ln() * vb.du
            };
            Dual64::ok(p, du, "dual pow")
        }
        DiffOp::Exp(a) => { let e = ensure_finite(v[a.index()].re.exp(), "exp")?; Dual64::ok(e, e * v[a.index()].du, "dual exp") }
        DiffOp::Log(a) => {
            let va = v[a.index()];
            if va.re <= 0.0 { return Err(AutodiffError::DomainError { op: "log", detail: "non-positive operand" }); }
            Dual64::ok(va.re.ln(), va.du / va.re, "dual log")
        }
        DiffOp::Sqrt(a) => {
            let va = v[a.index()];
            if va.re < 0.0 { return Err(AutodiffError::DomainError { op: "sqrt", detail: "negative operand" }); }
            let s = va.re.sqrt();
            let du = if s == 0.0 {
                if va.du == 0.0 { 0.0 } else { return Err(AutodiffError::DomainError { op: "sqrt", detail: "non-positive derivative domain" }); }
            } else { va.du / (2.0 * s) };
            Dual64::ok(s, du, "dual sqrt")
        }
        DiffOp::Sin(a) => { let va = v[a.index()]; Dual64::ok(va.re.sin(), va.re.cos() * va.du, "dual sin") }
        DiffOp::Cos(a) => { let va = v[a.index()]; Dual64::ok(va.re.cos(), -va.re.sin() * va.du, "dual cos") }
        DiffOp::Fma(a, b, c) => v[a.index()].mul(v[b.index()])?.add(v[c.index()]),
        DiffOp::Dot3 { a, b } => v[a[0].index()].mul(v[b[0].index()])?.add(v[a[1].index()].mul(v[b[1].index()])?)?.add(v[a[2].index()].mul(v[b[2].index()])?),
    }
}

pub fn eval_hvp(graph: &DiffGraph, inputs: &[f64], tangents: &[f64], cotangents: &[f64]) -> Result<HvpResult, AutodiffError> {
    validate_inputs(graph, inputs)?;
    if tangents.len() != graph.num_inputs {
        return Err(AutodiffError::LengthMismatch { kind: "tangents", expected: graph.num_inputs, got: tangents.len() });
    }
    if cotangents.len() != graph.outputs.len() {
        return Err(AutodiffError::LengthMismatch { kind: "cotangents", expected: graph.outputs.len(), got: cotangents.len() });
    }
    for &t in tangents { ensure_finite(t, "tangent seed")?; }
    for &c in cotangents { ensure_finite(c, "cotangent seed")?; }

    let n = graph.nodes.len();
    let mut vals = Vec::with_capacity(n);
    for op in &graph.nodes {
        vals.push(eval_dual_op(op, &vals, inputs, tangents)?);
    }
    let (mut adj, mut in_adj) = (vec![Dual64::default(); n], vec![Dual64::default(); graph.num_inputs]);
    for (o, &seed) in graph.outputs.iter().zip(cotangents) {
        adj[o.index()] = adj[o.index()].add(Dual64::c(seed))?;
    }
    let acc = |id: NodeId, d: Dual64, adj: &mut [Dual64]| -> Result<(), AutodiffError> {
        adj[id.index()] = adj[id.index()].add(d)?;
        Ok(())
    };
    for i in (0..n).rev() {
        let ai = adj[i];
        if ai.re == 0.0 && ai.du == 0.0 { continue; }
        let zi = vals[i];
        match graph.nodes[i] {
            DiffOp::Const(_) => {}
            DiffOp::Input(k) => in_adj[k as usize] = in_adj[k as usize].add(ai)?,
            DiffOp::Add(a, b) => { acc(a, ai, &mut adj)?; acc(b, ai, &mut adj)?; }
            DiffOp::Sub(a, b) => { acc(a, ai, &mut adj)?; acc(b, ai.neg(), &mut adj)?; }
            DiffOp::Neg(a) => acc(a, ai.neg(), &mut adj)?,
            DiffOp::Mul(a, b) => { acc(a, ai.mul(vals[b.index()])?, &mut adj)?; acc(b, ai.mul(vals[a.index()])?, &mut adj)?; }
            DiffOp::Div(a, b) => {
                let zb = vals[b.index()];
                acc(a, ai.div(zb)?, &mut adj)?;
                acc(b, ai.mul(zi.neg())?.div(zb)?, &mut adj)?;
            }
            DiffOp::Abs(a) => {
                let va = vals[a.index()].re;
                acc(a, ai.mul(Dual64::c(if va > 0.0 { 1.0 } else if va < 0.0 { -1.0 } else { 0.0 }))?, &mut adj)?;
            }
            DiffOp::Max(a, b) => acc(if vals[a.index()].re >= vals[b.index()].re { a } else { b }, ai, &mut adj)?,
            DiffOp::Min(a, b) => acc(if vals[a.index()].re <= vals[b.index()].re { a } else { b }, ai, &mut adj)?,
            DiffOp::Clamp { x, lo, hi } => {
                let (vx, vlo, vhi) = (vals[x.index()].re, vals[lo.index()].re, vals[hi.index()].re);
                acc(if vx < vlo { lo } else if vx > vhi { hi } else { x }, ai, &mut adj)?;
            }
            DiffOp::Pow(a, b) => {
                let (za, zb) = (vals[a.index()], vals[b.index()]);
                if za.re == 0.0 {
                    if zb.re < 1.0 || (zb.re > 1.0 && zb.re < 2.0 && za.du != 0.0) {
                        return Err(AutodiffError::DomainError { op: "pow", detail: "singular second derivative at 0" });
                    }
                    let pa = if zb.re == 1.0 { Dual64::c(1.0) } else if zb.re == 2.0 && zb.du == 0.0 { Dual64 { re: 0.0, du: 2.0 * za.du } } else { Dual64::c(0.0) };
                    acc(a, ai.mul(pa)?, &mut adj)?;
                } else {
                    let pow_m1 = eval_dual_op(&DiffOp::Pow(NodeId(0), NodeId(1)), &[za, zb.sub(Dual64::c(1.0))?], &[], &[])?;
                    let ln_a = Dual64::ok(za.re.ln(), za.du / za.re, "pow ln_a")?;
                    acc(a, ai.mul(zb.mul(pow_m1)?)?, &mut adj)?;
                    acc(b, ai.mul(zi.mul(ln_a)?)?, &mut adj)?;
                }
            }
            DiffOp::Exp(a) => acc(a, ai.mul(zi)?, &mut adj)?,
            DiffOp::Log(a) => acc(a, ai.div(vals[a.index()])?, &mut adj)?,
            DiffOp::Sqrt(a) => {
                if vals[a.index()].re <= 0.0 { return Err(AutodiffError::DomainError { op: "sqrt", detail: "non-positive derivative domain" }); }
                acc(a, ai.div(zi.mul(Dual64::c(2.0))?)?, &mut adj)?;
            }
            DiffOp::Sin(a) => { let va = vals[a.index()]; acc(a, ai.mul(Dual64::ok(va.re.cos(), -va.re.sin() * va.du, "sin")?)?, &mut adj)?; }
            DiffOp::Cos(a) => { let va = vals[a.index()]; acc(a, ai.mul(Dual64::ok(-va.re.sin(), -va.re.cos() * va.du, "cos")?)?, &mut adj)?; }
            DiffOp::Fma(a, b, c) => { acc(a, ai.mul(vals[b.index()])?, &mut adj)?; acc(b, ai.mul(vals[a.index()])?, &mut adj)?; acc(c, ai, &mut adj)?; }
            DiffOp::Dot3 { a, b } => for k in 0..3 { acc(a[k], ai.mul(vals[b[k].index()])?, &mut adj)?; acc(b[k], ai.mul(vals[a[k].index()])?, &mut adj)?; },
        }
    }
    Ok(HvpResult { primals: graph.outputs.iter().map(|o| vals[o.index()].re).collect(), gradients: in_adj.iter().map(|d| d.re).collect(), hvp: in_adj.iter().map(|d| d.du).collect() })
}

pub fn synthesize_hvp_dag(graph: &DiffGraph) -> Result<SynthesizedHvpDag, AutodiffError> {
    graph.validate()?;
    let (m, k, n) = (graph.num_inputs, graph.outputs.len(), graph.nodes.len());
    let mut b = DiffGraphBuilder::new();
    let x_in: Vec<NodeId> = (0..m).map(|_| b.input()).collect();
    let v_in: Vec<NodeId> = (0..m).map(|_| b.input()).collect();
    let cot_in: Vec<NodeId> = (0..k).map(|_| b.input()).collect();
    let (c0, c1, c2, cmin) = (b.constant(0.0), b.constant(1.0), b.constant(2.0), b.constant(f64::MIN_POSITIVE));

    let add1 = |b: &mut DiffGraphBuilder, x: NodeId, y: NodeId| if x == c0 { y } else if y == c0 { x } else { b.add(x, y) };
    let mul1 = |b: &mut DiffGraphBuilder, x: NodeId, y: NodeId| if x == c0 || y == c0 { c0 } else if x == c1 { y } else if y == c1 { x } else { b.mul(x, y) };
    let d_add = |b: &mut DiffGraphBuilder, u: (NodeId, NodeId), w: (NodeId, NodeId)| (add1(b, u.0, w.0), add1(b, u.1, w.1));
    let d_mul = |b: &mut DiffGraphBuilder, u: (NodeId, NodeId), w: (NodeId, NodeId)| {
        let (re, t1, t2) = (mul1(b, u.0, w.0), mul1(b, u.1, w.0), mul1(b, u.0, w.1));
        (re, add1(b, t1, t2))
    };
    let d_div = |b: &mut DiffGraphBuilder, u: (NodeId, NodeId), w: (NodeId, NodeId)| {
        let q = b.div(u.0, w.0);
        let qw = mul1(b, q, w.1);
        let num = if qw == c0 { u.1 } else { b.sub(u.1, qw) };
        (q, b.div(num, w.0))
    };
    let d_neg = |b: &mut DiffGraphBuilder, u: (NodeId, NodeId)| (if u.0 == c0 { c0 } else { b.neg(u.0) }, if u.1 == c0 { c0 } else { b.neg(u.1) });
    let step_gt0 = |b: &mut DiffGraphBuilder, d: NodeId| { let pos = b.max(d, c0); let den = b.max(pos, cmin); b.div(pos, den) };
    let abs_sign = |b: &mut DiffGraphBuilder, u0: NodeId| { let au = b.abs(u0); let den = b.max(au, cmin); (au, b.div(u0, den)) };

    let mut pd: Vec<(NodeId, NodeId)> = Vec::with_capacity(n);
    for op in &graph.nodes {
        let z = match *op {
            DiffOp::Const(c) => (b.constant(c), c0),
            DiffOp::Input(i) => (x_in[i as usize], v_in[i as usize]),
            DiffOp::Add(u, w) => d_add(&mut b, pd[u.index()], pd[w.index()]),
            DiffOp::Sub(u, w) => (b.sub(pd[u.index()].0, pd[w.index()].0), b.sub(pd[u.index()].1, pd[w.index()].1)),
            DiffOp::Mul(u, w) => d_mul(&mut b, pd[u.index()], pd[w.index()]),
            DiffOp::Div(u, w) => d_div(&mut b, pd[u.index()], pd[w.index()]),
            DiffOp::Neg(u) => d_neg(&mut b, pd[u.index()]),
            DiffOp::Abs(u) => { let zu = pd[u.index()]; let (au, s) = abs_sign(&mut b, zu.0); (au, mul1(&mut b, s, zu.1)) }
            DiffOp::Max(u, w) => {
                let (zu, zw) = (pd[u.index()], pd[w.index()]);
                let df = b.sub(zw.0, zu.0);
                let lt = step_gt0(&mut b, df);
                let ge = b.sub(c1, lt);
                let (t_u, t_w, mx) = (mul1(&mut b, ge, zu.1), mul1(&mut b, lt, zw.1), b.max(zu.0, zw.0));
                (mx, add1(&mut b, t_u, t_w))
            }
            DiffOp::Min(u, w) => {
                let (zu, zw) = (pd[u.index()], pd[w.index()]);
                let df = b.sub(zu.0, zw.0);
                let gt = step_gt0(&mut b, df);
                let le = b.sub(c1, gt);
                let (t_u, t_w, mn) = (mul1(&mut b, le, zu.1), mul1(&mut b, gt, zw.1), b.min(zu.0, zw.0));
                (mn, add1(&mut b, t_u, t_w))
            }
            DiffOp::Clamp { x, lo, hi } => {
                let (zx, zlo, zhi) = (pd[x.index()], pd[lo.index()], pd[hi.index()]);
                let (d_lo, d_hi) = (b.sub(zlo.0, zx.0), b.sub(zx.0, zhi.0));
                let (ilo, ihi) = (step_gt0(&mut b, d_lo), step_gt0(&mut b, d_hi));
                let out_band = b.add(ilo, ihi);
                let imid = b.sub(c1, out_band);
                let (t_lo, t_hi, t_m) = (mul1(&mut b, ilo, zlo.1), mul1(&mut b, ihi, zhi.1), mul1(&mut b, imid, zx.1));
                let t_hm = add1(&mut b, t_hi, t_m);
                let dt = add1(&mut b, t_lo, t_hm);
                (b.clamp(zx.0, zlo.0, zhi.0), dt)
            }
            DiffOp::Pow(u, w) => {
                let (zu, zw) = (pd[u.index()], pd[w.index()]);
                let (p, wm1) = (b.pow(zu.0, zw.0), b.sub(zw.0, c1));
                let pwm1 = b.pow(zu.0, wm1);
                let w_pwm1 = b.mul(zw.0, pwm1);
                let t1 = mul1(&mut b, w_pwm1, zu.1);
                let t2 = if zw.1 == c0 { c0 } else { let lnu = b.log(zu.0); let pln = b.mul(p, lnu); mul1(&mut b, pln, zw.1) };
                (p, add1(&mut b, t1, t2))
            }
            DiffOp::Exp(u) => { let e = b.exp(pd[u.index()].0); (e, mul1(&mut b, e, pd[u.index()].1)) }
            DiffOp::Log(u) => (b.log(pd[u.index()].0), b.div(pd[u.index()].1, pd[u.index()].0)),
            DiffOp::Sqrt(u) => { let s = b.sqrt(pd[u.index()].0); let two_s = b.mul(c2, s); (s, b.div(pd[u.index()].1, two_s)) }
            DiffOp::Sin(u) => { let cu = b.cos(pd[u.index()].0); (b.sin(pd[u.index()].0), mul1(&mut b, cu, pd[u.index()].1)) }
            DiffOp::Cos(u) => { let su = b.sin(pd[u.index()].0); let m_su = mul1(&mut b, su, pd[u.index()].1); let ns = d_neg(&mut b, (c0, m_su)).1; (b.cos(pd[u.index()].0), ns) }
            DiffOp::Fma(u, w, y) => { let p = d_mul(&mut b, pd[u.index()], pd[w.index()]); d_add(&mut b, p, pd[y.index()]) }
            DiffOp::Dot3 { a, b: r } => {
                let (p0, p1, p2) = (d_mul(&mut b, pd[a[0].index()], pd[r[0].index()]), d_mul(&mut b, pd[a[1].index()], pd[r[1].index()]), d_mul(&mut b, pd[a[2].index()], pd[r[2].index()]));
                let s01 = d_add(&mut b, p0, p1);
                d_add(&mut b, s01, p2)
            }
        };
        pd.push(z);
    }

    let (mut adj, mut in_adj) = (vec![(c0, c0); n], vec![(c0, c0); m]);
    for (o, &cot) in graph.outputs.iter().zip(&cot_in) {
        adj[o.index()] = d_add(&mut b, adj[o.index()], (cot, c0));
    }
    let is_c = |id: NodeId| matches!(graph.nodes[id.index()], DiffOp::Const(_));
    for i in (0..n).rev() {
        let ai = adj[i];
        if ai == (c0, c0) { continue; }
        let zi = pd[i];
        let mut push_adj = |b: &mut DiffGraphBuilder, dst: NodeId, delta: (NodeId, NodeId)| {
            if !is_c(dst) { adj[dst.index()] = d_add(b, adj[dst.index()], delta); }
        };
        match graph.nodes[i] {
            DiffOp::Const(_) => {}
            DiffOp::Input(idx) => in_adj[idx as usize] = d_add(&mut b, in_adj[idx as usize], ai),
            DiffOp::Add(u, w) => { push_adj(&mut b, u, ai); push_adj(&mut b, w, ai); }
            DiffOp::Sub(u, w) => { push_adj(&mut b, u, ai); let na = d_neg(&mut b, ai); push_adj(&mut b, w, na); }
            DiffOp::Neg(u) => { let na = d_neg(&mut b, ai); push_adj(&mut b, u, na); }
            DiffOp::Mul(u, w) => {
                if !is_c(u) { let d = d_mul(&mut b, ai, pd[w.index()]); push_adj(&mut b, u, d); }
                if !is_c(w) { let d = d_mul(&mut b, ai, pd[u.index()]); push_adj(&mut b, w, d); }
            }
            DiffOp::Div(u, w) => {
                let zw = pd[w.index()];
                if !is_c(u) { let d = d_div(&mut b, ai, zw); push_adj(&mut b, u, d); }
                if !is_c(w) { let nzi = d_neg(&mut b, zi); let p = d_mul(&mut b, ai, nzi); let d = d_div(&mut b, p, zw); push_adj(&mut b, w, d); }
            }
            DiffOp::Abs(u) => if !is_c(u) { let (_, s) = abs_sign(&mut b, pd[u.index()].0); let d = d_mul(&mut b, ai, (s, c0)); push_adj(&mut b, u, d); },
            DiffOp::Max(u, w) => {
                let df = b.sub(pd[w.index()].0, pd[u.index()].0);
                let lt = step_gt0(&mut b, df);
                let ge = b.sub(c1, lt);
                let (du, dw) = (d_mul(&mut b, ai, (ge, c0)), d_mul(&mut b, ai, (lt, c0)));
                push_adj(&mut b, u, du); push_adj(&mut b, w, dw);
            }
            DiffOp::Min(u, w) => {
                let df = b.sub(pd[u.index()].0, pd[w.index()].0);
                let gt = step_gt0(&mut b, df);
                let le = b.sub(c1, gt);
                let (du, dw) = (d_mul(&mut b, ai, (le, c0)), d_mul(&mut b, ai, (gt, c0)));
                push_adj(&mut b, u, du); push_adj(&mut b, w, dw);
            }
            DiffOp::Clamp { x, lo, hi } => {
                let (d_lo, d_hi) = (b.sub(pd[lo.index()].0, pd[x.index()].0), b.sub(pd[x.index()].0, pd[hi.index()].0));
                let (ilo, ihi) = (step_gt0(&mut b, d_lo), step_gt0(&mut b, d_hi));
                let out_b = b.add(ilo, ihi);
                let imid = b.sub(c1, out_b);
                let (dx, dlo, dhi) = (d_mul(&mut b, ai, (imid, c0)), d_mul(&mut b, ai, (ilo, c0)), d_mul(&mut b, ai, (ihi, c0)));
                push_adj(&mut b, x, dx); push_adj(&mut b, lo, dlo); push_adj(&mut b, hi, dhi);
            }
            DiffOp::Pow(u, w) => {
                let (zu, zw) = (pd[u.index()], pd[w.index()]);
                if !is_c(u) {
                    let wm1 = b.sub(zw.0, c1);
                    let (pwm1_re, wm2) = (b.pow(zu.0, wm1), b.sub(wm1, c1));
                    let pwm2 = b.pow(zu.0, wm2);
                    let wm1_p2 = b.mul(wm1, pwm2);
                    let t1 = mul1(&mut b, wm1_p2, zu.1);
                    let pwm1_du = if zw.1 == c0 { t1 } else { let lnu = b.log(zu.0); let pln = b.mul(pwm1_re, lnu); let t2 = mul1(&mut b, pln, zw.1); add1(&mut b, t1, t2) };
                    let dbase = d_mul(&mut b, zw, (pwm1_re, pwm1_du));
                    let du = d_mul(&mut b, ai, dbase);
                    push_adj(&mut b, u, du);
                }
                if !is_c(w) {
                    let (lnu, dlnu) = (b.log(zu.0), b.div(zu.1, zu.0));
                    let dexp = d_mul(&mut b, zi, (lnu, dlnu));
                    let dw = d_mul(&mut b, ai, dexp);
                    push_adj(&mut b, w, dw);
                }
            }
            DiffOp::Exp(u) => if !is_c(u) { let d = d_mul(&mut b, ai, zi); push_adj(&mut b, u, d); },
            DiffOp::Log(u) => if !is_c(u) { let d = d_div(&mut b, ai, pd[u.index()]); push_adj(&mut b, u, d); },
            DiffOp::Sqrt(u) => if !is_c(u) { let tz = d_mul(&mut b, (c2, c0), zi); let d = d_div(&mut b, ai, tz); push_adj(&mut b, u, d); },
            DiffOp::Sin(u) => if !is_c(u) { let zu = pd[u.index()]; let (cu, su) = (b.cos(zu.0), b.sin(zu.0)); let m = mul1(&mut b, su, zu.1); let cd = (cu, d_neg(&mut b, (c0, m)).1); let d = d_mul(&mut b, ai, cd); push_adj(&mut b, u, d); },
            DiffOp::Cos(u) => if !is_c(u) { let zu = pd[u.index()]; let (su, cu) = (b.sin(zu.0), b.cos(zu.0)); let nsu = b.neg(su); let m = mul1(&mut b, cu, zu.1); let sd = (nsu, d_neg(&mut b, (c0, m)).1); let d = d_mul(&mut b, ai, sd); push_adj(&mut b, u, d); },
            DiffOp::Fma(u, w, y) => {
                if !is_c(u) { let d = d_mul(&mut b, ai, pd[w.index()]); push_adj(&mut b, u, d); }
                if !is_c(w) { let d = d_mul(&mut b, ai, pd[u.index()]); push_adj(&mut b, w, d); }
                push_adj(&mut b, y, ai);
            }
            DiffOp::Dot3 { a, b: r } => for l in 0..3 {
                if !is_c(a[l]) { let d = d_mul(&mut b, ai, pd[r[l].index()]); push_adj(&mut b, a[l], d); }
                if !is_c(r[l]) { let d = d_mul(&mut b, ai, pd[a[l].index()]); push_adj(&mut b, r[l], d); }
            },
        }
    }

    let mut outs = Vec::with_capacity(k + 2 * m);
    outs.extend(graph.outputs.iter().map(|o| pd[o.index()].0));
    outs.extend(in_adj.iter().map(|d| d.0));
    outs.extend(in_adj.iter().map(|d| d.1));
    Ok(SynthesizedHvpDag { dag: b.finish(outs)?, num_primal_inputs: m, num_primal_outputs: k })
}

pub fn eval_eikonal_and_curvature(graph: &DiffGraph, inputs: &[f64], spatial_dims: usize) -> Result<EikonalCurvatureReport, AutodiffError> {
    if spatial_dims == 0 || spatial_dims > graph.num_inputs {
        return Err(AutodiffError::DomainError { op: "eikonal", detail: "invalid spatial_dims" });
    }
    if graph.outputs.len() != 1 {
        return Err(AutodiffError::LengthMismatch { kind: "scalar_field_output", expected: 1, got: graph.outputs.len() });
    }
    let vjp = eval_vjp(graph, inputs, &[1.0])?;
    let spatial_grad = vjp.derivatives[..spatial_dims].to_vec();
    let grad_norm = spatial_grad.iter().map(|g| g * g).sum::<f64>().sqrt();
    let mut unit_tangent = vec![0.0; graph.num_inputs];
    if grad_norm > 1.0e-30 {
        for j in 0..spatial_dims { unit_tangent[j] = spatial_grad[j] / grad_norm; }
    }
    let dir_hvp = eval_hvp(graph, inputs, &unit_tangent, &[1.0])?;
    let eikonal_grad_all_inputs = if grad_norm > 1.0e-30 { dir_hvp.hvp.clone() } else { vec![0.0; graph.num_inputs] };
    let n_h_n: f64 = (0..spatial_dims).map(|j| unit_tangent[j] * dir_hvp.hvp[j]).sum();
    let (mut laplacian, mut basis) = (0.0, vec![0.0; graph.num_inputs]);
    for j in 0..spatial_dims {
        basis[j] = 1.0;
        laplacian = ensure_finite(laplacian + eval_hvp(graph, inputs, &basis, &[1.0])?.hvp[j], "laplacian")?;
        basis[j] = 0.0;
    }
    let divergence_unit_normal = if grad_norm > 1.0e-30 { ensure_finite((laplacian - n_h_n) / grad_norm, "divergence_unit_normal")? } else { 0.0 };
    Ok(EikonalCurvatureReport {
        field_value: vjp.primals[0], spatial_grad, grad_norm, eikonal_residual: grad_norm - 1.0,
        eikonal_grad_all_inputs, laplacian, divergence_unit_normal,
        mean_curvature: divergence_unit_normal / ((spatial_dims.saturating_sub(1)).max(1) as f64),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hvp_and_synthesized_dag_match_central_fd_and_survive_x0_kink_and_x100() {
        let mut b = DiffGraphBuilder::new();
        let (x, y, z) = (b.input(), b.input(), b.input());
        let sp = push_stable_softplus(&mut b, x);
        let (sy, sqy, cz) = (b.sin(y), b.sqrt(y), b.cos(z));
        let prod = b.mul(sp, sy);
        let frac = b.div(prod, z);
        let out = b.fma(frac, sqy, cz);
        let g = b.finish(vec![out]).unwrap();
        let syn = synthesize_hvp_dag(&g).unwrap();

        let (x0, v, h) = ([0.85, 1.35, 1.7], [0.6, -0.4, 0.9], 1.0e-6);
        let (res, sres) = (eval_hvp(&g, &x0, &v, &[1.0]).unwrap(), syn.eval(&x0, &v, &[1.0]).unwrap());
        let xp: Vec<f64> = x0.iter().zip(&v).map(|(a, d)| a + h * d).collect();
        let xm: Vec<f64> = x0.iter().zip(&v).map(|(a, d)| a - h * d).collect();
        let (gp, gm) = (eval_vjp(&g, &xp, &[1.0]).unwrap().derivatives, eval_vjp(&g, &xm, &[1.0]).unwrap().derivatives);
        for i in 0..3 {
            let fd = (gp[i] - gm[i]) / (2.0 * h);
            assert!((res.hvp[i] - fd).abs() <= 1.0e-5 * fd.abs().max(1.0));
            assert!((sres.hvp[i] - res.hvp[i]).abs() <= 1.0e-12);
        }

        let mut bk = DiffGraphBuilder::new();
        let kx = bk.input();
        let spk = push_stable_softplus(&mut bk, kx);
        let (lo, hi) = (bk.constant(-2.0), bk.constant(150.0));
        let (akx, cl_spk) = (bk.abs(kx), bk.clamp(spk, lo, hi));
        let kout = bk.add(akx, cl_spk);
        let gk = bk.finish(vec![kout]).unwrap();
        let syn_k = synthesize_hvp_dag(&gk).unwrap();
        for &pt in &[0.0, 100.0, -100.0] {
            let (r, sr) = (eval_hvp(&gk, &[pt], &[1.0], &[1.0]).unwrap(), syn_k.eval(&[pt], &[1.0], &[1.0]).unwrap());
            assert!(r.primals[0].is_finite() && r.gradients[0].is_finite() && r.hvp[0].is_finite());
            assert!((r.hvp[0] - sr.hvp[0]).abs() <= 1.0e-12);
        }
        assert!((eval_hvp(&gk, &[0.0], &[1.0], &[1.0]).unwrap().hvp[0] - 0.25).abs() <= 1.0e-12);
    }

    #[test]
    fn eikonal_and_mean_curvature_match_analytical_sphere_and_central_fd() {
        let mut b = DiffGraphBuilder::new();
        let (x, y, z, rad) = (b.input(), b.input(), b.input(), b.input());
        let c05 = b.constant(0.5);
        let d3 = b.dot3([x, y, z], [x, y, z]);
        let r = b.sqrt(d3);
        let (r2, rad2) = (b.mul(r, r), b.mul(rad, rad));
        let diff = b.sub(r2, rad2);
        let sdf = b.mul(c05, diff);
        let g = b.finish(vec![sdf]).unwrap();
        let pt = [1.2, -0.9, 2.0, 1.5];
        let rep = eval_eikonal_and_curvature(&g, &pt, 3).unwrap();
        let radius = (pt[0] * pt[0] + pt[1] * pt[1] + pt[2] * pt[2]).sqrt();
        assert!((rep.laplacian - 3.0).abs() <= 1.0e-12);
        assert!((rep.divergence_unit_normal - 2.0 / radius).abs() <= 1.0e-12);
        assert!((rep.mean_curvature - 1.0 / radius).abs() <= 1.0e-12);
        let h = 1.0e-6;
        for i in 0..4 {
            let (mut xp, mut xm) = (pt, pt);
            xp[i] += h;
            xm[i] -= h;
            let fd = (eval_eikonal_and_curvature(&g, &xp, 3).unwrap().eikonal_residual
                - eval_eikonal_and_curvature(&g, &xm, 3).unwrap().eikonal_residual) / (2.0 * h);
            assert!((rep.eikonal_grad_all_inputs[i] - fd).abs() <= 1.0e-5 * fd.abs().max(1.0));
        }
    }
}
