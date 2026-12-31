//! Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.
//! Reverse-mode adjoint (VJP) evaluator with checkpointed recomputation and WGSL emission.

use std::fmt::Write as _;

use super::jvp::{
    eval_op_primal, fmt_f32, load_primal, populate_operands, visit_partials, wgsl_primal_expr,
};
use super::register_checkpoint::{compute_segment_liveness, validate_plan};
use super::{
    ensure_finite, validate_inputs, AdjointMode, AutodiffError, CheckpointPlan, CheckpointSegment,
    DerivativeResult, DiffGraph, DiffOp, NodeId,
};

fn add_adj(slot: &mut Option<f64>, delta: f64) -> Result<(), AutodiffError> {
    *slot = Some(ensure_finite(slot.unwrap_or(0.0) + delta, "adjoint accumulation")?);
    Ok(())
}

fn validate_cotangents(graph: &DiffGraph, cotangents: &[f64]) -> Result<(), AutodiffError> {
    if cotangents.len() != graph.outputs.len() {
        return Err(AutodiffError::LengthMismatch { kind: "cotangents", expected: graph.outputs.len(), got: cotangents.len() });
    }
    for &c in cotangents {
        ensure_finite(c, "cotangent seed")?;
    }
    Ok(())
}

fn accum_grad_slot(
    graph: &DiffGraph,
    id: NodeId,
    d: f64,
    adj: &mut [Option<f64>],
    adj_count: &mut usize,
    in_grads: &mut [f64],
) -> Result<(), AutodiffError> {
    let idx = id.index();
    match graph.nodes[idx] {
        DiffOp::Const(_) => Ok(()),
        DiffOp::Input(k) => {
            let slot = &mut in_grads[k as usize];
            *slot = ensure_finite(*slot + d, "input gradient")?;
            Ok(())
        }
        _ => {
            if adj[idx].is_none() {
                *adj_count += 1;
            }
            add_adj(&mut adj[idx], d)
        }
    }
}

pub fn eval_vjp(
    graph: &DiffGraph,
    inputs: &[f64],
    cotangents: &[f64],
) -> Result<DerivativeResult, AutodiffError> {
    validate_inputs(graph, inputs)?;
    validate_cotangents(graph, cotangents)?;
    let n = graph.nodes.len();
    let mut values = Vec::with_capacity(n);
    for op in &graph.nodes {
        values.push(eval_op_primal(op, &values, inputs)?);
    }
    let mut adj = vec![0.0; n];
    let mut in_grads = vec![0.0; graph.num_inputs];
    for (o, &seed) in graph.outputs.iter().zip(cotangents) {
        adj[o.index()] = ensure_finite(adj[o.index()] + seed, "output cotangent")?;
    }
    for i in (0..n).rev() {
        let a = adj[i];
        if a == 0.0 {
            continue;
        }
        match graph.nodes[i] {
            DiffOp::Const(_) => {}
            DiffOp::Input(k) => {
                let slot = &mut in_grads[k as usize];
                *slot = ensure_finite(*slot + a, "input gradient")?;
            }
            ref op => {
                visit_partials(op, values[i], |id| values[id.index()], |id, partial| {
                    let slot = &mut adj[id.index()];
                    *slot = ensure_finite(*slot + a * partial, "adjoint accumulation")?;
                    Ok(())
                })?;
            }
        }
    }
    Ok(DerivativeResult {
        mode: AdjointMode::ReverseVjp,
        primals: graph.outputs.iter().map(|o| values[o.index()]).collect(),
        derivatives: in_grads,
        peak_live_slots: n.saturating_mul(2).saturating_add(graph.num_inputs),
        recompute_evals: 0,
    })
}

pub fn eval_vjp_checkpointed(
    graph: &DiffGraph,
    inputs: &[f64],
    cotangents: &[f64],
    plan: &CheckpointPlan,
) -> Result<DerivativeResult, AutodiffError> {
    validate_inputs(graph, inputs)?;
    validate_cotangents(graph, cotangents)?;
    let saved_mask = validate_plan(graph, plan)?;
    let (n, in_grad_slots) = (graph.nodes.len(), graph.num_inputs);

    let mut last_fwd_consumer = vec![None; n];
    for (idx, op) in graph.nodes.iter().enumerate() {
        op.visit_operands(|id| last_fwd_consumer[id.index()] = Some(idx));
    }
    let (mut saved, mut fwd_temp) = (vec![None; n], vec![None; n]);
    let mut primals = vec![0.0; graph.outputs.len()];
    let (mut saved_count, mut temp_count, mut peak_live_slots) = (0usize, 0usize, 0usize);
    let mut scratch = vec![0.0; n];

    for i in 0..n {
        let op = &graph.nodes[i];
        let val = match *op {
            DiffOp::Const(c) => ensure_finite(c, "const")?,
            DiffOp::Input(k) => inputs[k as usize],
            _ => {
                populate_operands(graph, op, inputs, &saved, &fwd_temp, &mut scratch)?;
                eval_op_primal(op, &scratch, inputs)?
            }
        };
        if !op.is_leaf() {
            if saved_mask[i] {
                saved[i] = Some(val);
                saved_count += 1;
            } else {
                fwd_temp[i] = Some(val);
                temp_count += 1;
            }
        }
        for (o_idx, o_id) in graph.outputs.iter().enumerate() {
            if o_id.index() == i {
                primals[o_idx] = val;
            }
        }
        peak_live_slots = peak_live_slots.max(saved_count + temp_count);
        op.visit_operands(|id| {
            let idx = id.index();
            if fwd_temp[idx].is_some() && last_fwd_consumer[idx] == Some(i) {
                fwd_temp[idx] = None;
                temp_count -= 1;
            }
        });
    }

    let (mut adj, mut adj_count, mut in_grads) = (vec![None; n], 0usize, vec![0.0; in_grad_slots]);
    for (o, &seed) in graph.outputs.iter().zip(cotangents) {
        accum_grad_slot(graph, *o, seed, &mut adj, &mut adj_count, &mut in_grads)?;
    }
    peak_live_slots = peak_live_slots.max(saved_count + adj_count + in_grad_slots);

    let (mut recompute_evals, mut recon) = (0usize, vec![None; n]);
    for seg in plan.segments.iter().rev() {
        let lv = compute_segment_liveness(graph, *seg, &saved_mask);
        recon.fill(None);
        let mut recon_count = 0usize;
        for j in 0..seg.end {
            if !lv.needed[j] {
                continue;
            }
            let op = &graph.nodes[j];
            populate_operands(graph, op, inputs, &saved, &recon, &mut scratch)?;
            recon[j] = Some(eval_op_primal(op, &scratch, inputs)?);
            recompute_evals += 1;
            recon_count += 1;
            peak_live_slots = peak_live_slots.max(saved_count + recon_count + adj_count + in_grad_slots);
            op.visit_operands(|id| {
                let idx = id.index();
                if recon[idx].is_some() && lv.min_rev_use[idx].is_none() && lv.last_fwd_use[idx] == Some(j) {
                    recon[idx] = None;
                    recon_count -= 1;
                }
            });
        }
        for i in (seg.start..seg.end).rev() {
            if let Some(a) = adj[i] {
                if a != 0.0 && !graph.nodes[i].is_leaf() {
                    let op = &graph.nodes[i];
                    let p_i = if op.needs_primal_output_in_vjp() {
                        load_primal(graph, NodeId(i as u32), inputs, &saved, &recon)?
                    } else {
                        f64::NAN
                    };
                    populate_operands(graph, op, inputs, &saved, &recon, &mut scratch)?;
                    visit_partials(op, p_i, |id| scratch[id.index()], |id, partial| {
                        accum_grad_slot(graph, id, a * partial, &mut adj, &mut adj_count, &mut in_grads)
                    })?;
                }
            }
            peak_live_slots = peak_live_slots.max(saved_count + recon_count + adj_count + in_grad_slots);
            if recon[i].is_some() && lv.min_rev_use[i].is_none_or(|m| m >= i) {
                recon[i] = None;
                recon_count -= 1;
            }
            graph.nodes[i].visit_operands(|id| {
                let idx = id.index();
                if recon[idx].is_some() && lv.min_rev_use[idx] == Some(i) {
                    recon[idx] = None;
                    recon_count -= 1;
                }
            });
            if saved[i].take().is_some() {
                saved_count -= 1;
            }
            if adj[i].take().is_some() {
                adj_count -= 1;
            }
        }
    }

    Ok(DerivativeResult {
        mode: AdjointMode::ReverseVjp,
        primals,
        derivatives: in_grads,
        peak_live_slots,
        recompute_evals,
    })
}

fn grad_target_name(graph: &DiffGraph, id: NodeId) -> Option<String> {
    let idx = id.index();
    match graph.nodes[idx] {
        DiffOp::Const(_) => None,
        DiffOp::Input(k) => Some(format!("g{k}")),
        _ => Some(format!("a{idx}")),
    }
}

fn wgsl_node_ref(
    graph: &DiffGraph,
    saved_mask: &[bool],
    seg_idx: usize,
    id: NodeId,
) -> Result<String, AutodiffError> {
    let idx = id.index();
    match graph.nodes[idx] {
        DiffOp::Const(c) => fmt_f32(c),
        DiffOp::Input(k) => Ok(format!("inputs_buf[in_base + {k}u]")),
        _ if saved_mask[idx] => Ok(format!("sv{idx}")),
        _ => Ok(format!("rp{seg_idx}_{idx}")),
    }
}

pub(crate) fn emit_vjp_wgsl_body(
    s: &mut String,
    graph: &DiffGraph,
    checkpoint_plan: Option<&CheckpointPlan>,
) -> Result<(), AutodiffError> {
    let n = graph.nodes.len();
    let (saved_mask, segments) = match checkpoint_plan {
        Some(p) => (validate_plan(graph, p)?, p.segments.clone()),
        None => (
            graph.nodes.iter().map(|op| !op.is_leaf()).collect(),
            vec![CheckpointSegment { start: 0, end: n }],
        ),
    };
    for k in 0..graph.num_inputs {
        let _ = writeln!(s, "  var g{k}: f32 = 0.0;");
    }
    for (i, op) in graph.nodes.iter().enumerate() {
        if saved_mask[i] {
            let _ = writeln!(s, "  var sv{i}: f32 = 0.0;");
        }
        if !op.is_leaf() {
            let _ = writeln!(s, "  var a{i}: f32 = 0.0;");
        }
    }
    for (o, id) in graph.outputs.iter().enumerate() {
        if let Some(dst) = grad_target_name(graph, *id) {
            let _ = writeln!(s, "  {dst} += seeds_buf[out_base + {o}u];");
        }
    }
    let _ = writeln!(s, "  {{");
    let rf = |id: NodeId| format!("fw{}", id.index());
    for (i, op) in graph.nodes.iter().enumerate() {
        let _ = writeln!(s, "    let fw{i}: f32 = {};", wgsl_primal_expr(op, &rf)?);
        if saved_mask[i] {
            let _ = writeln!(s, "    sv{i} = fw{i};");
        }
    }
    for (o, id) in graph.outputs.iter().enumerate() {
        let _ = writeln!(s, "    primals_buf[out_base + {o}u] = fw{};", id.index());
    }
    let _ = writeln!(s, "  }}");

    for (seg_idx, seg) in segments.iter().enumerate().rev() {
        let lv = compute_segment_liveness(graph, *seg, &saved_mask);
        let _ = writeln!(s, "  {{");
        let mut refs = Vec::with_capacity(n);
        for i in 0..n {
            refs.push(wgsl_node_ref(graph, &saved_mask, seg_idx, NodeId(i as u32))?);
        }
        let rr = |id: NodeId| refs[id.index()].clone();
        for (j, is_needed) in lv.needed.iter().enumerate().take(seg.end) {
            if *is_needed {
                let _ = writeln!(s, "    let rp{seg_idx}_{j}: f32 = {};", wgsl_primal_expr(&graph.nodes[j], &rr)?);
            }
        }
        let acc = |s: &mut String, id: NodeId, rhs: &str| {
            if let Some(dst) = grad_target_name(graph, id) {
                let _ = writeln!(s, "    {dst} += {rhs};");
            }
        };
        for i in (seg.start..seg.end).rev() {
            let (p_i, ai) = (&refs[i], format!("a{i}"));
            match graph.nodes[i] {
                DiffOp::Const(_) | DiffOp::Input(_) => {}
                DiffOp::Add(a, b) => { acc(s, a, &ai); acc(s, b, &ai); }
                DiffOp::Sub(a, b) => { acc(s, a, &ai); acc(s, b, &format!("(-{ai})")); }
                DiffOp::Mul(a, b) => { acc(s, a, &format!("{ai}*{}", refs[b.index()])); acc(s, b, &format!("{ai}*{}", refs[a.index()])); }
                DiffOp::Div(a, b) => {
                    let vb = &refs[b.index()];
                    let _ = writeln!(s, "    if ({vb} != 0.0) {{");
                    acc(s, a, &format!("{ai}/{vb}")); acc(s, b, &format!("(-{ai}*{p_i}/{vb})"));
                    let _ = writeln!(s, "    }}");
                }
                DiffOp::Neg(a) => acc(s, a, &format!("(-{ai})")),
                DiffOp::Abs(a) => { let va = &refs[a.index()]; acc(s, a, &format!("{ai}*select(-1.0,1.0,({va}>0.0))*select(0.0,1.0,({va}!=0.0))")); }
                DiffOp::Max(a, b) => { let _ = writeln!(s, "    if ({} >= {}) {{", refs[a.index()], refs[b.index()]); acc(s, a, &ai); let _ = writeln!(s, "    }} else {{"); acc(s, b, &ai); let _ = writeln!(s, "    }}"); }
                DiffOp::Min(a, b) => { let _ = writeln!(s, "    if ({} <= {}) {{", refs[a.index()], refs[b.index()]); acc(s, a, &ai); let _ = writeln!(s, "    }} else {{"); acc(s, b, &ai); let _ = writeln!(s, "    }}"); }
                DiffOp::Clamp { x, lo, hi } => {
                    let _ = writeln!(s, "    if ({} < {}) {{", refs[x.index()], refs[lo.index()]); acc(s, lo, &ai);
                    let _ = writeln!(s, "    }} else if ({} > {}) {{", refs[x.index()], refs[hi.index()]); acc(s, hi, &ai);
                    let _ = writeln!(s, "    }} else {{"); acc(s, x, &ai); let _ = writeln!(s, "    }}");
                }
                DiffOp::Pow(a, b) => {
                    let (va, vb) = (&refs[a.index()], &refs[b.index()]);
                    let _ = writeln!(s, "    if ({va} > 0.0) {{");
                    acc(s, a, &format!("{ai}*{vb}*pow(max({va},1.0e-30),{vb}-1.0)")); acc(s, b, &format!("{ai}*{p_i}*log(max({va},1.0e-30))"));
                    let _ = writeln!(s, "    }} else if ({va} == 0.0 && {vb} == 1.0) {{"); acc(s, a, &ai);
                    let _ = writeln!(s, "    }}");
                }
                DiffOp::Exp(a) => acc(s, a, &format!("{ai}*{p_i}")),
                DiffOp::Log(a) => { let va = &refs[a.index()]; let _ = writeln!(s, "    if ({va} > 0.0) {{"); acc(s, a, &format!("{ai}/{va}")); let _ = writeln!(s, "    }}"); }
                DiffOp::Sqrt(a) => { let va = &refs[a.index()]; let _ = writeln!(s, "    if ({va} > 0.0) {{"); acc(s, a, &format!("{ai}/(2.0*max({p_i},1.0e-30))")); let _ = writeln!(s, "    }}"); }
                DiffOp::Sin(a) => acc(s, a, &format!("{ai}*cos({})", refs[a.index()])),
                DiffOp::Cos(a) => acc(s, a, &format!("(-{ai}*sin({}))", refs[a.index()])),
                DiffOp::Fma(a, b, c) => { acc(s, a, &format!("{ai}*{}", refs[b.index()])); acc(s, b, &format!("{ai}*{}", refs[a.index()])); acc(s, c, &ai); }
                DiffOp::Dot3 { a, b } => for k in 0..3 { acc(s, a[k], &format!("{ai}*{}", refs[b[k].index()])); acc(s, b[k], &format!("{ai}*{}", refs[a[k].index()])); },
            }
        }
        let _ = writeln!(s, "  }}");
    }
    for k in 0..graph.num_inputs {
        let _ = writeln!(s, "  derivs_buf[in_base + {k}u] = g{k};");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::anvil_profile::AnvilCapabilityProfile;
    use crate::autodiff::{emit_wgsl_derivative, eval_jvp, eval_primal, plan_checkpoints, DiffGraphBuilder, BASE_VJP_VGPRS};

    fn check_fd_jvp_and_vjp(g: &DiffGraph, inputs: &[f64], tol: f64) {
        let (h, seed_out) = (1.0e-6, vec![1.0; g.outputs.len()]);
        let plan = plan_checkpoints(g, &AnvilCapabilityProfile::rdna_class()).unwrap();
        let full = eval_vjp(g, inputs, &seed_out).unwrap();
        let chkp = eval_vjp_checkpointed(g, inputs, &seed_out, &plan).unwrap();
        assert_eq!(full.peak_live_slots, g.nodes.len() * 2 + g.num_inputs);
        assert!(chkp.peak_live_slots + (BASE_VJP_VGPRS as usize) <= plan.estimated_peak_vgprs as usize);
        for k in 0..inputs.len() {
            assert!((full.derivatives[k] - chkp.derivatives[k]).abs() <= 1.0e-12, "chkp k={k}: {} vs {}", chkp.derivatives[k], full.derivatives[k]);
            let (mut xp, mut xm) = (inputs.to_vec(), inputs.to_vec());
            xp[k] += h;
            xm[k] -= h;
            let fd: f64 = eval_primal(g, &xp).unwrap().into_iter().zip(eval_primal(g, &xm).unwrap()).map(|(p, m)| (p - m) / (2.0 * h)).sum();
            let mut seed = vec![0.0; inputs.len()];
            seed[k] = 1.0;
            let jvp_sum: f64 = eval_jvp(g, inputs, &seed).unwrap().derivatives.into_iter().sum();
            assert!((full.derivatives[k] - fd).abs() <= tol * fd.abs().max(1.0));
            assert!((jvp_sum - fd).abs() <= tol * fd.abs().max(1.0));
        }
    }

    #[test]
    fn div_output_and_bsdf_thermal_match_fd_and_emit_valid_wgsl() {
        let mut d = DiffGraphBuilder::new();
        let (a, b_in) = (d.input(), d.input());
        let q = d.div(a, b_in);
        let div_g = d.finish(vec![q]).unwrap();
        check_fd_jvp_and_vjp(&div_g, &[6.0, 2.0], 1.0e-6);

        let mut b = DiffGraphBuilder::new();
        let (nh, nv, nl, lh) = (b.input(), b.input(), b.input(), b.input());
        let (rough, metal, albedo, target) = (b.input(), b.input(), b.input(), b.input());
        let (c04, c045, c1, c5, pi) = (b.constant(0.04), b.constant(0.045), b.constant(1.0), b.constant(5.0), b.constant(std::f64::consts::PI));
        let (c05, c1e4, c1e7, c1e5) = (b.constant(0.5), b.constant(1.0e-4), b.constant(1.0e-7), b.constant(1.0e-5));
        let rc = b.clamp(rough, c045, c1);
        let alpha = b.mul(rc, rc);
        let (alpha2, om_lh) = (b.mul(alpha, alpha), b.sub(c1, lh));
        let (a2, m5) = (b.max(alpha2, c1e4), b.pow(om_lh, c5));
        let alb_m = b.sub(albedo, c04);
        let f0 = b.fma(alb_m, metal, c04);
        let omf0 = b.sub(c1, f0);
        let f = b.fma(omf0, m5, f0);
        let (nh2, a2m1) = (b.mul(nh, nh), b.sub(a2, c1));
        let fg = b.fma(nh2, a2m1, c1);
        let fg2 = b.mul(fg, fg);
        let pifg2 = b.mul(pi, fg2);
        let den_d = b.max(pifg2, c1e7);
        let (d_ggx, om) = (b.div(a2, den_d), b.sub(c1, a2));
        let (nv2, nl2) = (b.mul(nv, nv), b.mul(nl, nl));
        let (rv_in, rl_in) = (b.fma(nv2, om, a2), b.fma(nl2, om, a2));
        let (rv, rl) = (b.sqrt(rv_in), b.sqrt(rl_in));
        let nvrl = b.mul(nv, rl);
        let vis_in = b.fma(nl, rv, nvrl);
        let vis_den = b.max(vis_in, c1e5);
        let vis = b.div(c05, vis_den);
        let (omf, omm, inv_pi) = (b.sub(c1, f), b.sub(c1, metal), b.div(c1, pi));
        let diff_k = b.mul(omm, albedo);
        let kd_alb = b.mul(omf, diff_k);
        let dvis = b.mul(d_ggx, vis);
        let spec = b.mul(f, dvis);
        let brdf = b.fma(kd_alb, inv_pi, spec);
        let pred = b.mul(brdf, nl);
        let err = b.sub(pred, target);
        let err2 = b.mul(err, err);
        let loss = b.mul(c05, err2);
        let bsdf = b.finish(vec![loss]).unwrap();
        check_fd_jvp_and_vjp(&bsdf, &[0.86, 0.72, 0.78, 0.91, 0.34, 0.28, 0.62, 0.18], 1.0e-5);

        let mut t = DiffGraphBuilder::new();
        let (ts, ta, ti, eps, th, kc, hc, sol) = (t.input(), t.input(), t.input(), t.input(), t.input(), t.input(), t.input(), t.input());
        let (sig, c4, half, floor_t) = (t.constant(5.670374419e-8), t.constant(4.0), t.constant(0.5), t.constant(1.0e-4));
        let (ts4, ta4) = (t.pow(ts, c4), t.pow(ta, c4));
        let (tdiff4, es) = (t.sub(ts4, ta4), t.mul(eps, sig));
        let (qrad, dt_a) = (t.mul(es, tdiff4), t.sub(ts, ta));
        let (qconv, dt_i) = (t.mul(hc, dt_a), t.sub(ts, ti));
        let (kc_dt, th_s) = (t.mul(kc, dt_i), t.max(th, floor_t));
        let (qcond, qr_qc) = (t.div(kc_dt, th_s), t.add(qrad, qconv));
        let qsum = t.add(qr_qc, qcond);
        let net = t.sub(sol, qsum);
        let net2 = t.mul(net, net);
        let tloss = t.mul(half, net2);
        let therm = t.finish(vec![tloss]).unwrap();
        check_fd_jvp_and_vjp(&therm, &[335.0, 293.0, 305.0, 0.88, 0.025, 1.4, 12.0, 680.0], 1.0e-4);

        let plan = plan_checkpoints(&bsdf, &AnvilCapabilityProfile::rdna_class()).unwrap();
        assert!(emit_wgsl_derivative(&bsdf, AdjointMode::ForwardJvp, "cs_bsdf_jvp", None).unwrap().contains("fn cs_bsdf_jvp"));
        assert!(emit_wgsl_derivative(&bsdf, AdjointMode::ReverseVjp, "cs_bsdf_vjp", Some(&plan)).unwrap().contains("fn cs_bsdf_vjp"));
    }

    #[test]
    fn vjp_checkpointed_matches_uncheckpointed_on_all_ops() {
        let mut b = DiffGraphBuilder::new();
        let (x, y, z) = (b.input(), b.input(), b.input());
        let (lo, hi, k) = (b.constant(-1.0), b.constant(2.5), b.constant(1.25));
        let (a1, a3) = (b.add(x, y), b.mul(x, z));
        let (a2, a4) = (b.sub(a1, k), b.div(a3, y));
        let neg2 = b.neg(a2);
        let a5 = b.abs(neg2);
        let mx = b.max(a5, x);
        let mn = b.min(mx, hi);
        let (a6, pw, ex) = (b.clamp(mn, lo, hi), b.pow(y, z), b.exp(x));
        let (a7, lg, sq, sn, cs) = (b.fma(a6, pw, ex), b.log(y), b.sqrt(y), b.sin(z), b.cos(x));
        let out = b.dot3([lg, sq, sn], [cs, a7, a4]);
        let g = b.finish(vec![out]).unwrap();
        check_fd_jvp_and_vjp(&g, &[0.65, 1.45, 1.2], 1.0e-5);
        let good = plan_checkpoints(&g, &AnvilCapabilityProfile::rdna_class()).unwrap();
        assert!(emit_wgsl_derivative(&g, AdjointMode::ForwardJvp, "cs_all_ops_jvp", None).unwrap().contains("fn cs_all_ops_jvp"));
        assert!(emit_wgsl_derivative(&g, AdjointMode::ReverseVjp, "cs_all_ops_vjp", Some(&good)).unwrap().contains("fn cs_all_ops_vjp"));
        let mut bad = good;
        bad.saved_nodes.clear();
        assert!(matches!(eval_vjp_checkpointed(&g, &[0.65, 1.45, 1.2], &[1.0], &bad), Err(AutodiffError::InvalidCheckpointPlan(_))));
    }
}
