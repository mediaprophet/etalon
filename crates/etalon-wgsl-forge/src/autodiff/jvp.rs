//! Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.
//! Forward-mode JVP evaluator, shared analytical partial table, and WGSL emitter.

use std::fmt::Write as _;

use super::{
    ensure_finite, validate_inputs, AdjointMode, AutodiffError, CheckpointPlan, DerivativeResult,
    DiffGraph, DiffOp, NodeId,
};

pub(crate) fn load_primal(
    graph: &DiffGraph,
    id: NodeId,
    inputs: &[f64],
    primary: &[Option<f64>],
    secondary: &[Option<f64>],
) -> Result<f64, AutodiffError> {
    let idx = id.index();
    match graph.nodes[idx] {
        DiffOp::Const(c) => Ok(c),
        DiffOp::Input(k) => Ok(inputs[k as usize]),
        _ => primary[idx]
            .or(secondary[idx])
            .ok_or_else(|| AutodiffError::InvalidCheckpointPlan(format!("missing primal for node {idx}"))),
    }
}

pub(crate) fn populate_operands(
    graph: &DiffGraph,
    op: &DiffOp,
    inputs: &[f64],
    primary: &[Option<f64>],
    secondary: &[Option<f64>],
    scratch: &mut [f64],
) -> Result<(), AutodiffError> {
    let mut err = None;
    op.visit_operands(|id| {
        if err.is_none() {
            match load_primal(graph, id, inputs, primary, secondary) {
                Ok(v) => scratch[id.index()] = v,
                Err(e) => err = Some(e),
            }
        }
    });
    err.map_or(Ok(()), Err)
}

pub(crate) fn eval_op_primal(
    op: &DiffOp,
    values: &[f64],
    inputs: &[f64],
) -> Result<f64, AutodiffError> {
    let val = match *op {
        DiffOp::Const(c) => c,
        DiffOp::Input(i) => inputs[i as usize],
        DiffOp::Add(a, b) => values[a.index()] + values[b.index()],
        DiffOp::Sub(a, b) => values[a.index()] - values[b.index()],
        DiffOp::Mul(a, b) => values[a.index()] * values[b.index()],
        DiffOp::Div(a, b) => {
            let vb = values[b.index()];
            if vb == 0.0 { return Err(AutodiffError::DomainError { op: "div", detail: "division by zero" }); }
            values[a.index()] / vb
        }
        DiffOp::Neg(a) => -values[a.index()],
        DiffOp::Abs(a) => values[a.index()].abs(),
        DiffOp::Max(a, b) => values[a.index()].max(values[b.index()]),
        DiffOp::Min(a, b) => values[a.index()].min(values[b.index()]),
        DiffOp::Clamp { x, lo, hi } => {
            let (vlo, vhi) = (values[lo.index()], values[hi.index()]);
            if vlo > vhi { return Err(AutodiffError::DomainError { op: "clamp", detail: "lo > hi" }); }
            values[x.index()].clamp(vlo, vhi)
        }
        DiffOp::Pow(a, b) => {
            let (va, vb) = (values[a.index()], values[b.index()]);
            if va < 0.0 || (va == 0.0 && vb <= 0.0) { return Err(AutodiffError::DomainError { op: "pow", detail: "invalid base/exponent" }); }
            va.powf(vb)
        }
        DiffOp::Exp(a) => values[a.index()].exp(),
        DiffOp::Log(a) => {
            let va = values[a.index()];
            if va <= 0.0 { return Err(AutodiffError::DomainError { op: "log", detail: "non-positive operand" }); }
            va.ln()
        }
        DiffOp::Sqrt(a) => {
            let va = values[a.index()];
            if va < 0.0 { return Err(AutodiffError::DomainError { op: "sqrt", detail: "negative operand" }); }
            va.sqrt()
        }
        DiffOp::Sin(a) => values[a.index()].sin(),
        DiffOp::Cos(a) => values[a.index()].cos(),
        DiffOp::Fma(a, b, c) => values[a.index()].mul_add(values[b.index()], values[c.index()]),
        DiffOp::Dot3 { a, b } => (0..3).map(|k| values[a[k].index()] * values[b[k].index()]).sum(),
    };
    ensure_finite(val, "primal op")
}

pub(crate) fn visit_partials(
    op: &DiffOp,
    primal: f64,
    get_val: impl Fn(NodeId) -> f64,
    mut emit: impl FnMut(NodeId, f64) -> Result<(), AutodiffError>,
) -> Result<(), AutodiffError> {
    match *op {
        DiffOp::Const(_) | DiffOp::Input(_) => {}
        DiffOp::Add(a, b) => {
            emit(a, 1.0)?;
            emit(b, 1.0)?;
        }
        DiffOp::Sub(a, b) => {
            emit(a, 1.0)?;
            emit(b, -1.0)?;
        }
        DiffOp::Mul(a, b) => {
            emit(a, get_val(b))?;
            emit(b, get_val(a))?;
        }
        DiffOp::Div(a, b) => {
            let vb = get_val(b);
            if vb == 0.0 {
                return Err(AutodiffError::DomainError { op: "div", detail: "division by zero" });
            }
            emit(a, ensure_finite(1.0 / vb, "div d_a")?)?;
            emit(b, ensure_finite(-primal / vb, "div d_b")?)?;
        }
        DiffOp::Neg(a) => emit(a, -1.0)?,
        DiffOp::Abs(a) => {
            let va = get_val(a);
            let s = if va > 0.0 { 1.0 } else if va < 0.0 { -1.0 } else { 0.0 };
            emit(a, s)?;
        }
        DiffOp::Max(a, b) => emit(if get_val(a) >= get_val(b) { a } else { b }, 1.0)?,
        DiffOp::Min(a, b) => emit(if get_val(a) <= get_val(b) { a } else { b }, 1.0)?,
        DiffOp::Clamp { x, lo, hi } => {
            let (vx, vlo, vhi) = (get_val(x), get_val(lo), get_val(hi));
            if vlo > vhi {
                return Err(AutodiffError::DomainError { op: "clamp", detail: "lo > hi" });
            }
            emit(if vx < vlo { lo } else if vx > vhi { hi } else { x }, 1.0)?;
        }
        DiffOp::Pow(a, b) => {
            let (va, vb) = (get_val(a), get_val(b));
            if va < 0.0 || (va == 0.0 && vb <= 0.0) {
                return Err(AutodiffError::DomainError { op: "pow", detail: "invalid base/exponent" });
            }
            if va == 0.0 {
                if vb < 1.0 {
                    return Err(AutodiffError::DomainError { op: "pow", detail: "singular derivative at 0" });
                }
                emit(a, if vb == 1.0 { 1.0 } else { 0.0 })?;
            } else {
                emit(a, ensure_finite(vb * va.powf(vb - 1.0), "pow d_base")?)?;
                emit(b, ensure_finite(primal * va.ln(), "pow d_exp")?)?;
            }
        }
        DiffOp::Exp(a) => emit(a, primal)?,
        DiffOp::Log(a) => {
            let va = get_val(a);
            if va <= 0.0 {
                return Err(AutodiffError::DomainError { op: "log", detail: "non-positive operand" });
            }
            emit(a, ensure_finite(1.0 / va, "log d_a")?)?;
        }
        DiffOp::Sqrt(a) => {
            let va = get_val(a);
            if va <= 0.0 {
                return Err(AutodiffError::DomainError { op: "sqrt", detail: "non-positive derivative domain" });
            }
            emit(a, ensure_finite(1.0 / (2.0 * primal), "sqrt d_a")?)?;
        }
        DiffOp::Sin(a) => emit(a, get_val(a).cos())?,
        DiffOp::Cos(a) => emit(a, -get_val(a).sin())?,
        DiffOp::Fma(a, b, c) => {
            emit(a, get_val(b))?;
            emit(b, get_val(a))?;
            emit(c, 1.0)?;
        }
        DiffOp::Dot3 { a, b } => {
            for k in 0..3 {
                emit(a[k], get_val(b[k]))?;
                emit(b[k], get_val(a[k]))?;
            }
        }
    }
    Ok(())
}

pub fn eval_jvp(
    graph: &DiffGraph,
    inputs: &[f64],
    tangents: &[f64],
) -> Result<DerivativeResult, AutodiffError> {
    validate_inputs(graph, inputs)?;
    if tangents.len() != graph.num_inputs {
        return Err(AutodiffError::LengthMismatch {
            kind: "tangents",
            expected: graph.num_inputs,
            got: tangents.len(),
        });
    }
    for &t in tangents {
        ensure_finite(t, "tangent seed")?;
    }
    let n = graph.nodes.len();
    let mut values = Vec::with_capacity(n);
    let mut tvals = Vec::with_capacity(n);
    for op in &graph.nodes {
        let p = eval_op_primal(op, &values, inputs)?;
        let dt = match *op {
            DiffOp::Const(_) => 0.0,
            DiffOp::Input(i) => tangents[i as usize],
            _ => {
                let mut acc = 0.0;
                visit_partials(op, p, |id| values[id.index()], |id, partial| {
                    let t_op = tvals[id.index()];
                    if t_op != 0.0 {
                        acc = ensure_finite(acc + partial * t_op, "tangent op")?;
                    }
                    Ok(())
                })?;
                acc
            }
        };
        values.push(p);
        tvals.push(ensure_finite(dt, "tangent op")?);
    }
    Ok(DerivativeResult {
        mode: AdjointMode::ForwardJvp,
        primals: graph.outputs.iter().map(|o| values[o.index()]).collect(),
        derivatives: graph.outputs.iter().map(|o| tvals[o.index()]).collect(),
        peak_live_slots: n.saturating_mul(2),
        recompute_evals: 0,
    })
}

pub(crate) fn fmt_f32(v: f64) -> Result<String, AutodiffError> {
    let f = v as f32;
    if !f.is_finite() {
        return Err(AutodiffError::NonFinite { context: "WGSL literal" });
    }
    Ok(if f.is_sign_negative() { format!("({f:.8e}f)") } else { format!("{f:.8e}f") })
}

pub(crate) fn wgsl_primal_expr(
    op: &DiffOp,
    ref_node: &impl Fn(NodeId) -> String,
) -> Result<String, AutodiffError> {
    Ok(match *op {
        DiffOp::Const(c) => fmt_f32(c)?,
        DiffOp::Input(i) => format!("inputs_buf[in_base + {i}u]"),
        DiffOp::Add(a, b) => format!("({} + {})", ref_node(a), ref_node(b)),
        DiffOp::Sub(a, b) => format!("({} - {})", ref_node(a), ref_node(b)),
        DiffOp::Mul(a, b) => format!("({} * {})", ref_node(a), ref_node(b)),
        DiffOp::Div(a, b) => {
            let vb = ref_node(b);
            format!("select(0.0, ({} / {vb}), ({vb} != 0.0))", ref_node(a))
        }
        DiffOp::Neg(a) => format!("(-{})", ref_node(a)),
        DiffOp::Abs(a) => format!("abs({})", ref_node(a)),
        DiffOp::Max(a, b) => format!("max({}, {})", ref_node(a), ref_node(b)),
        DiffOp::Min(a, b) => format!("min({}, {})", ref_node(a), ref_node(b)),
        DiffOp::Clamp { x, lo, hi } => {
            let (vlo, vhi) = (ref_node(lo), ref_node(hi));
            format!("clamp({}, min({vlo}, {vhi}), max({vlo}, {vhi}))", ref_node(x))
        }
        DiffOp::Pow(a, b) => {
            let (va, vb) = (ref_node(a), ref_node(b));
            format!("select(0.0, pow(max({va}, 1.0e-30), {vb}), ({va} > 0.0))")
        }
        DiffOp::Exp(a) => format!("exp({})", ref_node(a)),
        DiffOp::Log(a) => {
            let va = ref_node(a);
            format!("select(0.0, log(max({va}, 1.0e-30)), ({va} > 0.0))")
        }
        DiffOp::Sqrt(a) => {
            let va = ref_node(a);
            format!("select(0.0, sqrt(max({va}, 0.0)), ({va} >= 0.0))")
        }
        DiffOp::Sin(a) => format!("sin({})", ref_node(a)),
        DiffOp::Cos(a) => format!("cos({})", ref_node(a)),
        DiffOp::Fma(a, b, c) => format!("fma({}, {}, {})", ref_node(a), ref_node(b), ref_node(c)),
        DiffOp::Dot3 { a, b } => format!(
            "({}*{} + {}*{} + {}*{})",
            ref_node(a[0]), ref_node(b[0]),
            ref_node(a[1]), ref_node(b[1]),
            ref_node(a[2]), ref_node(b[2]),
        ),
    })
}

fn is_valid_wgsl_ident(name: &str) -> bool {
    const RESERVED: &[&str] = &[
        "alias", "break", "case", "const", "const_assert", "continue", "continuing", "default",
        "diagnostic", "discard", "else", "enable", "false", "fn", "for", "if", "let", "loop",
        "override", "requires", "return", "struct", "switch", "true", "var", "while",
    ];
    if name.is_empty() || name == "_" || name.starts_with("__") || RESERVED.contains(&name) {
        return false;
    }
    let mut chars = name.chars();
    matches!(chars.next(), Some(c) if c.is_ascii_alphabetic() || c == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

pub(crate) fn emit_wgsl_derivative_impl(
    graph: &DiffGraph,
    mode: AdjointMode,
    entry_point: &str,
    checkpoint_plan: Option<&CheckpointPlan>,
) -> Result<String, AutodiffError> {
    graph.validate()?;
    if !is_valid_wgsl_ident(entry_point) {
        return Err(AutodiffError::InvalidEntryPoint(entry_point.to_string()));
    }
    if let Some(p) = checkpoint_plan {
        let _ = super::register_checkpoint::validate_plan(graph, p)?;
    }
    let mut s = String::with_capacity(2048);
    let _ = writeln!(s, "// mode: {mode:?} nodes: {}", graph.nodes.len());
    if let Some(p) = checkpoint_plan {
        let _ = writeln!(
            s,
            "// checkpoint saved: {} recompute: {} est_vgprs: {} est_waves: {} spills: {}",
            p.saved_nodes.len(), p.recompute_nodes.len(), p.estimated_peak_vgprs,
            p.estimated_waves_per_simd, p.spills_to_global
        );
    }
    let _ = writeln!(
        s,
        "struct AutodiffParams {{ count: u32, _pad0: u32, _pad1: u32, _pad2: u32 }}\n\
         @group(0) @binding(0) var<storage, read> inputs_buf: array<f32>;\n\
         @group(0) @binding(1) var<storage, read> seeds_buf: array<f32>;\n\
         @group(0) @binding(2) var<storage, read_write> primals_buf: array<f32>;\n\
         @group(0) @binding(3) var<storage, read_write> derivs_buf: array<f32>;\n\
         @group(0) @binding(4) var<uniform> params: AutodiffParams;\n\
         @compute @workgroup_size(64, 1, 1)\n\
         fn {entry_point}(@builtin(global_invocation_id) gid: vec3<u32>) {{\n\
           if (gid.x >= params.count) {{ return; }}\n\
           let in_base: u32 = gid.x * {}u;\n\
           let out_base: u32 = gid.x * {}u;",
        graph.num_inputs,
        graph.outputs.len()
    );
    match mode {
        AdjointMode::ForwardJvp => emit_jvp_wgsl_body(&mut s, graph)?,
        AdjointMode::ReverseVjp => super::vjp::emit_vjp_wgsl_body(&mut s, graph, checkpoint_plan)?,
    }
    let _ = writeln!(s, "}}");
    #[cfg(feature = "prism-validate")]
    {
        let module = prism::front::wgsl::parse_str(&s)
            .map_err(|e| AutodiffError::WgslParse(e.emit_to_string(&s)))?;
        prism::valid::Validator::new(
            prism::valid::ValidationFlags::all(),
            prism::valid::Capabilities::empty(),
        )
        .validate(&module)
        .map_err(|e| AutodiffError::WgslValidation(format!("{e}")))?;
    }
    Ok(s)
}

fn emit_jvp_wgsl_body(s: &mut String, graph: &DiffGraph) -> Result<(), AutodiffError> {
    let rp = |id: NodeId| format!("p{}", id.index());
    let rt = |id: NodeId| format!("t{}", id.index());
    for (i, op) in graph.nodes.iter().enumerate() {
        let pe = wgsl_primal_expr(op, &rp)?;
        let te = match *op {
            DiffOp::Const(_) => "0.0".to_string(),
            DiffOp::Input(k) => format!("seeds_buf[in_base + {k}u]"),
            DiffOp::Add(a, b) => format!("({} + {})", rt(a), rt(b)),
            DiffOp::Sub(a, b) => format!("({} - {})", rt(a), rt(b)),
            DiffOp::Mul(a, b) => format!("({}*{} + {}*{})", rt(a), rp(b), rp(a), rt(b)),
            DiffOp::Div(a, b) => format!("select(0.0, (({} - p{i} * {}) / {}), ({} != 0.0))", rt(a), rt(b), rp(b), rp(b)),
            DiffOp::Neg(a) => format!("(-{})", rt(a)),
            DiffOp::Abs(a) => format!("(select(-1.0, 1.0, ({} > 0.0)) * select(0.0, {}, ({} != 0.0)))", rp(a), rt(a), rp(a)),
            DiffOp::Max(a, b) => format!("select({}, {}, ({} >= {}))", rt(b), rt(a), rp(a), rp(b)),
            DiffOp::Min(a, b) => format!("select({}, {}, ({} <= {}))", rt(b), rt(a), rp(a), rp(b)),
            DiffOp::Clamp { x, lo, hi } => format!("select(select({}, {}, ({} <= {})), {}, ({} < {}))", rt(hi), rt(x), rp(x), rp(hi), rt(lo), rp(x), rp(lo)),
            DiffOp::Pow(a, b) => format!("select(select(0.0, {}, ({} == 0.0 && {} == 1.0)), ({} * pow(max({}, 1.0e-30), {} - 1.0) * {} + p{i} * log(max({}, 1.0e-30)) * {}), ({} > 0.0))", rt(a), rp(a), rp(b), rp(b), rp(a), rp(b), rt(a), rp(a), rt(b), rp(a)),
            DiffOp::Exp(a) => format!("(p{i} * {})", rt(a)),
            DiffOp::Log(a) => format!("select(0.0, ({} / max({}, 1.0e-30)), ({} > 0.0))", rt(a), rp(a), rp(a)),
            DiffOp::Sqrt(a) => format!("select(0.0, ({} / (2.0 * max(p{i}, 1.0e-30))), ({} > 0.0))", rt(a), rp(a)),
            DiffOp::Sin(a) => format!("(cos({}) * {})", rp(a), rt(a)),
            DiffOp::Cos(a) => format!("(-sin({}) * {})", rp(a), rt(a)),
            DiffOp::Fma(a, b, c) => format!("({}*{} + {}*{} + {})", rt(a), rp(b), rp(a), rt(b), rt(c)),
            DiffOp::Dot3 { a, b } => format!("({}*{} + {}*{} + {}*{} + {}*{} + {}*{} + {}*{})", rt(a[0]), rp(b[0]), rp(a[0]), rt(b[0]), rt(a[1]), rp(b[1]), rp(a[1]), rt(b[1]), rt(a[2]), rp(b[2]), rp(a[2]), rt(b[2])),
        };
        let _ = writeln!(s, "  let p{i}: f32 = {pe};\n  let t{i}: f32 = {te};");
    }
    for (o, id) in graph.outputs.iter().enumerate() {
        let _ = writeln!(s, "  primals_buf[out_base + {o}u] = p{};\n  derivs_buf[out_base + {o}u] = t{};", id.index(), id.index());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::autodiff::{eval_primal, DiffGraphBuilder};

    #[test]
    fn forward_jvp_matches_finite_diff_across_all_ops() {
        let mut b = DiffGraphBuilder::new();
        let (x, y, z) = (b.input(), b.input(), b.input());
        let (c, lo, hi) = (b.constant(1.75), b.constant(-1.0), b.constant(2.5));
        let (add, mul) = (b.add(x, y), b.mul(x, z));
        let (sub, div) = (b.sub(add, c), b.div(mul, y));
        let neg = b.neg(sub);
        let abs = b.abs(neg);
        let mx = b.max(abs, x);
        let mn = b.min(mx, hi);
        let cl = b.clamp(mn, lo, hi);
        let (pw, ex, lg, sq) = (b.pow(y, z), b.exp(x), b.log(y), b.sqrt(y));
        let (sn, cs, fm) = (b.sin(z), b.cos(x), b.fma(cl, pw, ex));
        let dot = b.dot3([lg, sq, sn], [cs, fm, div]);
        let g = b.finish(vec![dot, add, sub, mul, div, neg, abs, mx, mn, cl, pw, ex, lg, sq, sn, cs, fm]).unwrap();
        let (inputs, h) = ([0.65, 1.45, 1.2], 1.0e-6);
        for dir in 0..inputs.len() {
            let mut seed = vec![0.0; inputs.len()];
            seed[dir] = 1.0;
            let res = eval_jvp(&g, &inputs, &seed).unwrap();
            let (mut xp, mut xm) = (inputs, inputs);
            xp[dir] += h;
            xm[dir] -= h;
            let (yp, ym) = (eval_primal(&g, &xp).unwrap(), eval_primal(&g, &xm).unwrap());
            for o in 0..g.outputs.len() {
                let fd = (yp[o] - ym[o]) / (2.0 * h);
                assert!((res.derivatives[o] - fd).abs() <= 1.0e-5 * fd.abs().max(1.0));
            }
        }
    }

    #[test]
    fn forward_jvp_domain_and_non_finite_guards_fail_closed() {
        let mut b = DiffGraphBuilder::new();
        let (x, y) = (b.input(), b.input());
        let d = b.div(x, y);
        let gd = b.finish(vec![d]).unwrap();
        assert!(matches!(eval_jvp(&gd, &[1.0, 0.0], &[1.0, 0.0]), Err(AutodiffError::DomainError { op: "div", .. })));

        let mut b2 = DiffGraphBuilder::new();
        let a = b2.input();
        let lg = b2.log(a);
        let gl = b2.finish(vec![lg]).unwrap();
        assert!(matches!(eval_jvp(&gl, &[0.0], &[1.0]), Err(AutodiffError::DomainError { op: "log", .. })));

        let mut b3 = DiffGraphBuilder::new();
        let s = b3.input();
        let sq = b3.sqrt(s);
        let gs = b3.finish(vec![sq]).unwrap();
        assert!(matches!(eval_jvp(&gs, &[0.0], &[1.0]), Err(AutodiffError::DomainError { op: "sqrt", .. })));
        assert!(matches!(eval_jvp(&gs, &[-0.1], &[1.0]), Err(AutodiffError::DomainError { op: "sqrt", .. })));
        assert!(matches!(eval_jvp(&gs, &[f64::NAN], &[1.0]), Err(AutodiffError::NonFinite { .. })));

        let mut b4 = DiffGraphBuilder::new();
        let (p, e) = (b4.input(), b4.input());
        let pw = b4.pow(p, e);
        let gp = b4.finish(vec![pw]).unwrap();
        assert!(matches!(eval_jvp(&gp, &[-1.0, 2.0], &[1.0, 0.0]), Err(AutodiffError::DomainError { op: "pow", .. })));
        assert!(matches!(eval_jvp(&gp, &[0.0, 0.5], &[1.0, 0.0]), Err(AutodiffError::DomainError { op: "pow", .. })));

        let mut b5 = DiffGraphBuilder::new();
        let (cx, clo, chi) = (b5.input(), b5.constant(2.0), b5.constant(1.0));
        let cc = b5.clamp(cx, clo, chi);
        let gc = b5.finish(vec![cc]).unwrap();
        assert!(matches!(eval_jvp(&gc, &[1.5], &[1.0]), Err(AutodiffError::DomainError { op: "clamp", .. })));

        assert!(matches!(eval_jvp(&gd, &[1.0e-310, 1.0e-310], &[0.0, 0.0]), Err(AutodiffError::NonFinite { .. })));
        assert!(matches!(eval_jvp(&gl, &[1.0e-310], &[0.0]), Err(AutodiffError::NonFinite { .. })));
        assert!(matches!(crate::autodiff::eval_vjp(&gd, &[1.0e-310, 1.0e-310], &[1.0]), Err(AutodiffError::NonFinite { .. })));
        assert!(matches!(crate::autodiff::eval_vjp(&gl, &[1.0e-310], &[1.0]), Err(AutodiffError::NonFinite { .. })));
    }
}
