// Copyright (c) 2026-2027 Timothy Charles Holborn — CC BY-NC-ND 4.0.

use serde::{Deserialize, Serialize};

use super::{
    align_up_u64, ForgeMacroNode, ForgeTensorGraph, ForgeTensorOp, HornGradMode, NodeId,
    SonicRoundingMode, TensorGraphError, TensorId, DEFAULT_TENSOR_ARENA_ALIGN, MAX_NODE_INPUTS,
};

pub const CUBLASLT_STATIC_WORKSPACE_BYTES: u64 = 33_554_432;

#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum GemmOperandSource {
    UpstreamGradOut,
    PrimalInputA,
    PrimalInputB,
}

#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CublasLtGemmBinding {
    pub target_grad: TensorId,
    pub lhs_source: GemmOperandSource,
    pub rhs_source: GemmOperandSource,
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub trans_lhs: bool,
    pub trans_rhs: bool,
    pub alpha: f32,
    pub beta: f32,
    pub workspace_max_bytes: u64,
    pub pointer_alignment: u64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum VjpKernelTemplate {
    CublasLtDequantGemmBwd { grad_a: Option<CublasLtGemmBinding>, grad_b: Option<CublasLtGemmBinding> },
    PagedOLoRaSegBwd { saved_z_envelope_bytes: u64, active_rank: u16, r_max_envelope: u16, cartridge_slot: u16 },
    FlashAttnVarlenLseBwd { saved_lse_bytes: u64, recompute_scores_in_sram: bool },
    ChunkedGdnWyBoundaryBwd { chunk_size: u16, num_chunks: u32, saved_boundary_state_bytes: u64 },
    DroplessMoeGroupedBwd { tile_m: u16, pad_up_exact: bool },
    DualLseCrossEntropyFusedBwd { saved_dual_lse_bytes: u64, effective_z_loss_coeff: f32, logit_softcap: f32, lambda_shacl: f32 },
    ForgeLogLogicHornBwd { mode: HornGradMode, propagate_premise_body: bool, min_premise_weight: f32 },
    ImplicitSdfIftCopysignBwd { saved_loop_steps: u8, grazing_clamp_eps: f32 },
    RevolveWaveAdjointBwd { checkpoint_slots: u16, total_steps: u32 },
    FusedResidualRmsNormBwd { saved_inv_rms_bytes: u64, delta_attn_sources: u8 },
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SynthesizedVjpNode {
    pub forward_node: NodeId,
    pub grad_output: TensorId,
    pub active_input_grads: [Option<TensorId>; MAX_NODE_INPUTS],
    pub saved_auxiliary_bytes: u64,
    pub template: VjpKernelTemplate,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SynthesizedVjpPlan {
    pub active_tensors: Vec<bool>,
    pub reverse_nodes: Vec<SynthesizedVjpNode>,
    pub pruned_forward_nodes: usize,
    pub pruned_parameter_grads: usize,
}

fn input_edge_differentiable(node: &ForgeMacroNode, input_slot: usize) -> bool {
    if node.no_grad {
        return false;
    }
    match node.op {
        ForgeTensorOp::DpClipAndNoise { .. } | ForgeTensorOp::OptimizerEpilogue { .. } => false,
        ForgeTensorOp::ForgeLogLogicHorn { mode: HornGradMode::ModusPonens, .. } => input_slot == 0,
        _ => true,
    }
}

fn build_gemm_bindings(
    m: u32,
    n: u32,
    k: u32,
    trans_a: bool,
    trans_b: bool,
    alpha: f32,
    a_id: Option<TensorId>,
    b_id: Option<TensorId>,
) -> (Option<CublasLtGemmBinding>, Option<CublasLtGemmBinding>) {
    use GemmOperandSource::{PrimalInputA as A, PrimalInputB as B, UpstreamGradOut as DY};
    let mk_bind = |target_grad, bm, bn, bk, lhs_source, rhs_source, trans_lhs, trans_rhs| CublasLtGemmBinding {
        target_grad,
        lhs_source,
        rhs_source,
        m: bm,
        n: bn,
        k: bk,
        trans_lhs,
        trans_rhs,
        alpha,
        beta: 0.0,
        workspace_max_bytes: CUBLASLT_STATIC_WORKSPACE_BYTES,
        pointer_alignment: DEFAULT_TENSOR_ARENA_ALIGN,
    };
    let grad_a = a_id.map(|tid| match (trans_a, trans_b) {
        (false, false) => mk_bind(tid, m, k, n, DY, B, false, true),
        (false, true) => mk_bind(tid, m, k, n, DY, B, false, false),
        (true, false) => mk_bind(tid, k, m, n, B, DY, false, true),
        (true, true) => mk_bind(tid, k, m, n, B, DY, true, true),
    });
    let grad_b = b_id.map(|tid| match (trans_a, trans_b) {
        (false, false) => mk_bind(tid, k, n, m, A, DY, true, false),
        (false, true) => mk_bind(tid, n, k, m, DY, A, true, false),
        (true, false) => mk_bind(tid, k, n, m, A, DY, false, false),
        (true, true) => mk_bind(tid, n, k, m, DY, A, true, true),
    });
    (grad_a, grad_b)
}

pub fn synthesize_macro_vjp(graph: &ForgeTensorGraph) -> Result<SynthesizedVjpPlan, TensorGraphError> {
    let num_t = graph.tensors.len();
    let mut active_val = vec![false; num_t];
    for (idx, t) in graph.tensors.iter().enumerate() {
        t.validate()?;
        active_val[idx] = t.requires_grad && !t.no_grad_barrier;
    }
    for node in &graph.nodes {
        let out_idx = node.output.0 as usize;
        if !node.no_grad && !graph.tensors[out_idx].no_grad_barrier {
            if node.inputs().iter().enumerate().any(|(s, tid)| input_edge_differentiable(node, s) && active_val[tid.0 as usize]) {
                active_val[out_idx] = true;
            }
        }
    }

    let mut useful_adj = vec![false; num_t];
    for &loss_tid in &graph.loss_outputs {
        if !graph.tensors[loss_tid.0 as usize].no_grad_barrier {
            useful_adj[loss_tid.0 as usize] = true;
        }
    }
    for node in graph.nodes.iter().rev() {
        if useful_adj[node.output.0 as usize] && !node.no_grad {
            for (s, &tid) in node.inputs().iter().enumerate() {
                if input_edge_differentiable(node, s) && !graph.tensors[tid.0 as usize].no_grad_barrier {
                    useful_adj[tid.0 as usize] = true;
                }
            }
        }
    }

    let active_tensors: Vec<bool> = (0..num_t).map(|i| active_val[i] && useful_adj[i]).collect();
    let pruned_parameter_grads = graph.tensors.iter().enumerate().filter(|&(i, t)| t.is_parameter && !active_tensors[i]).count();

    let mut reverse_nodes = Vec::new();
    let mut pruned_forward_nodes = 0usize;

    for node in graph.nodes.iter().rev() {
        if matches!(node.op, ForgeTensorOp::DpClipAndNoise { .. } | ForgeTensorOp::OptimizerEpilogue { .. }) {
            continue;
        }
        if node.no_grad || !active_tensors[node.output.0 as usize] {
            pruned_forward_nodes += 1;
            continue;
        }
        let mut active_input_grads = [None; MAX_NODE_INPUTS];
        let mut any_input_active = false;
        for (s, &tid) in node.inputs().iter().enumerate() {
            if input_edge_differentiable(node, s) && active_tensors[tid.0 as usize] {
                active_input_grads[s] = Some(tid);
                any_input_active = true;
            }
        }
        if !any_input_active {
            pruned_forward_nodes += 1;
            continue;
        }

        let (saved_auxiliary_bytes, template) = match node.op {
            ForgeTensorOp::DequantGemm { m, n, k, trans_a, trans_b, epilogue_scale } => {
                let (grad_a, grad_b) = build_gemm_bindings(
                    m, n, k, trans_a, trans_b, epilogue_scale * node.output_scale_factor, active_input_grads[0], active_input_grads[1],
                );
                (0, VjpKernelTemplate::CublasLtDequantGemmBwd { grad_a, grad_b })
            }
            ForgeTensorOp::PagedOLoRaSegGemm { tokens, active_rank, r_max_envelope, cartridge_slot, .. } => {
                let elem_bytes = u64::from(graph.tensor(node.output).dtype.element_bits()).div_ceil(8).max(2);
                let saved_z = align_up_u64(u64::from(tokens) * u64::from(r_max_envelope) * elem_bytes, DEFAULT_TENSOR_ARENA_ALIGN);
                (saved_z, VjpKernelTemplate::PagedOLoRaSegBwd { saved_z_envelope_bytes: saved_z, active_rank, r_max_envelope, cartridge_slot })
            }
            ForgeTensorOp::FlashAttnVarlen { total_tokens, num_heads, .. } => {
                let lse = align_up_u64(u64::from(total_tokens) * u64::from(num_heads) * 4, DEFAULT_TENSOR_ARENA_ALIGN);
                (lse, VjpKernelTemplate::FlashAttnVarlenLseBwd { saved_lse_bytes: lse, recompute_scores_in_sram: true })
            }
            ForgeTensorOp::ChunkedGdnWy { total_tokens, num_heads, head_dim, chunk_size } => {
                let num_chunks = total_tokens.div_ceil(u32::from(chunk_size.max(1)));
                let sb = align_up_u64(
                    u64::from(num_chunks) * u64::from(num_heads) * u64::from(head_dim) * u64::from(head_dim) * 4,
                    DEFAULT_TENSOR_ARENA_ALIGN,
                );
                (sb, VjpKernelTemplate::ChunkedGdnWyBoundaryBwd { chunk_size, num_chunks, saved_boundary_state_bytes: sb })
            }
            ForgeTensorOp::DroplessMoeGemm { tile_m, rounding, .. } => {
                (0, VjpKernelTemplate::DroplessMoeGroupedBwd { tile_m, pad_up_exact: rounding == SonicRoundingMode::PadUpDroplessExact })
            }
            ForgeTensorOp::ChunkedDualLseCrossEntropy { tokens, lambda_shacl, z_loss_coeff, logit_softcap, .. } => {
                let eff_z = if logit_softcap > 0.0 { 0.0 } else { z_loss_coeff };
                let sb = align_up_u64(u64::from(tokens) * 16, DEFAULT_TENSOR_ARENA_ALIGN);
                (sb, VjpKernelTemplate::DualLseCrossEntropyFusedBwd { saved_dual_lse_bytes: sb, effective_z_loss_coeff: eff_z, logit_softcap, lambda_shacl })
            }
            ForgeTensorOp::ForgeLogLogicHorn { arity, mode, .. } => (
                0,
                VjpKernelTemplate::ForgeLogLogicHornBwd {
                    mode,
                    propagate_premise_body: mode == HornGradMode::ModusTollens,
                    min_premise_weight: 0.15 / f32::from(arity.max(1)),
                },
            ),
            ForgeTensorOp::ImplicitSdfIft { grazing_clamp_eps, .. } => {
                (0, VjpKernelTemplate::ImplicitSdfIftCopysignBwd { saved_loop_steps: 0, grazing_clamp_eps: grazing_clamp_eps.max(1.0e-3) })
            }
            ForgeTensorOp::RevolveWaveStep { checkpoint_slots, total_steps, .. } => {
                (0, VjpKernelTemplate::RevolveWaveAdjointBwd { checkpoint_slots, total_steps })
            }
            ForgeTensorOp::FusedResidualRmsNormFp8 { tokens, delta_attn_sources, .. } => {
                let inv_rms = align_up_u64(u64::from(tokens) * 4, DEFAULT_TENSOR_ARENA_ALIGN);
                (inv_rms, VjpKernelTemplate::FusedResidualRmsNormBwd { saved_inv_rms_bytes: inv_rms, delta_attn_sources })
            }
            ForgeTensorOp::DpClipAndNoise { .. } | ForgeTensorOp::OptimizerEpilogue { .. } => unreachable!(),
        };

        reverse_nodes.push(SynthesizedVjpNode {
            forward_node: node.id,
            grad_output: node.output,
            active_input_grads,
            saved_auxiliary_bytes,
            template,
        });
    }

    Ok(SynthesizedVjpPlan { active_tensors, reverse_nodes, pruned_forward_nodes, pruned_parameter_grads })
}

fn matmul_op_f64(lhs: &[f64], rhs: &[f64], m: usize, n: usize, k: usize, trans_lhs: bool, trans_rhs: bool, alpha: f64) -> Vec<f64> {
    let mut out = vec![0.0; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut sum = 0.0;
            for p in 0..k {
                let a = if trans_lhs { lhs[p * m + i] } else { lhs[i * k + p] };
                let b = if trans_rhs { rhs[j * k + p] } else { rhs[p * n + j] };
                sum += a * b;
            }
            out[i * n + j] = alpha * sum;
        }
    }
    out
}

pub fn eval_gemm_vjp_f64(
    a: &[f64],
    b: &[f64],
    dy: &[f64],
    m: u32,
    n: u32,
    k: u32,
    trans_a: bool,
    trans_b: bool,
    alpha: f32,
) -> (Vec<f64>, Vec<f64>) {
    let (ga, gb) = build_gemm_bindings(m, n, k, trans_a, trans_b, alpha, Some(TensorId(0)), Some(TensorId(1)));
    let resolve = |src: GemmOperandSource| match src {
        GemmOperandSource::UpstreamGradOut => dy,
        GemmOperandSource::PrimalInputA => a,
        GemmOperandSource::PrimalInputB => b,
    };
    let (ba, bb) = (ga.unwrap(), gb.unwrap());
    let da = matmul_op_f64(resolve(ba.lhs_source), resolve(ba.rhs_source), ba.m as usize, ba.n as usize, ba.k as usize, ba.trans_lhs, ba.trans_rhs, f64::from(ba.alpha));
    let db = matmul_op_f64(resolve(bb.lhs_source), resolve(bb.rhs_source), bb.m as usize, bb.n as usize, bb.k as usize, bb.trans_lhs, bb.trans_rhs, f64::from(bb.alpha));
    (da, db)
}

pub fn dual_lse_loss_and_grad_f64(
    raw_logits: &[f64],
    valid_mask: &[bool],
    target: usize,
    lambda_shacl: f64,
    z_loss_coeff: f64,
    logit_softcap: f64,
) -> (f64, Vec<f64>) {
    assert_eq!(raw_logits.len(), valid_mask.len());
    let mut z = Vec::with_capacity(raw_logits.len());
    let mut dz_draw = Vec::with_capacity(raw_logits.len());
    for &x in raw_logits {
        if logit_softcap > 0.0 {
            let t = (x / logit_softcap).tanh();
            z.push(logit_softcap * t);
            dz_draw.push(1.0 - t * t);
        } else {
            z.push(x);
            dz_draw.push(1.0);
        }
    }
    let m_all = z.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let lse_all = m_all + z.iter().map(|&v| (v - m_all).exp()).sum::<f64>().ln();

    let mut m_val = f64::NEG_INFINITY;
    let mut has_valid = false;
    for (&v, &ok) in z.iter().zip(valid_mask) {
        if ok {
            has_valid = true;
            m_val = m_val.max(v);
        }
    }
    let d_val: f64 = if has_valid {
        z.iter().zip(valid_mask).filter(|&(_, &ok)| ok).map(|(&v, _)| (v - m_val).exp()).sum()
    } else {
        0.0
    };
    let lse_val = if has_valid && d_val > 0.0 { m_val + d_val.ln() } else { lse_all };
    let eff_z = if logit_softcap > 0.0 { 0.0 } else { z_loss_coeff };
    let eff_lam = if has_valid && d_val > 0.0 { lambda_shacl } else { 0.0 };
    let loss = (lse_all - z[target]) + eff_lam * (lse_all - lse_val).max(0.0) + eff_z * lse_all * lse_all;

    let grads = (0..z.len())
        .map(|j| {
            let p_all = (z[j] - lse_all).exp();
            let p_val = if has_valid && valid_mask[j] && d_val > 0.0 { (z[j] - lse_val).exp() } else { 0.0 };
            let ind_y = if j == target { 1.0 } else { 0.0 };
            ((1.0 + eff_lam + 2.0 * eff_z * lse_all) * p_all - ind_y - eff_lam * p_val) * dz_draw[j]
        })
        .collect();
    (loss, grads)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor_graph::{ForgeTensorDType, ForgeTensorDesc};

    #[test]
    fn gemm_and_dual_lse_vjps_match_central_finite_differences_and_prune_frozen_trunk() {
        let (m, n, k, eps) = (3u32, 4u32, 5u32, 1.0e-6);
        let a_base: Vec<f64> = (0..(m * k)).map(|i| (i as f64) * 0.13 - 0.7).collect();
        let b_base: Vec<f64> = (0..(k * n)).map(|i| (i as f64) * 0.11 - 0.5).collect();
        let dy: Vec<f64> = (0..(m * n)).map(|i| (i as f64) * 0.17 - 0.4).collect();
        for &ta in &[false, true] {
            for &tb in &[false, true] {
                let (da, db) = eval_gemm_vjp_f64(&a_base, &b_base, &dy, m, n, k, ta, tb, 0.75);
                for idx in 0..a_base.len() {
                    let (mut ap, mut am) = (a_base.clone(), a_base.clone());
                    ap[idx] += eps;
                    am[idx] -= eps;
                    let yp = matmul_op_f64(&ap, &b_base, m as usize, n as usize, k as usize, ta, tb, 0.75);
                    let ym = matmul_op_f64(&am, &b_base, m as usize, n as usize, k as usize, ta, tb, 0.75);
                    let fd: f64 = yp.iter().zip(&ym).zip(&dy).map(|((p, q), g)| (p - q) * g / (2.0 * eps)).sum();
                    assert!((da[idx] - fd).abs() < 1.0e-9);
                }
                for idx in 0..b_base.len() {
                    let (mut bp, mut bm) = (b_base.clone(), b_base.clone());
                    bp[idx] += eps;
                    bm[idx] -= eps;
                    let yp = matmul_op_f64(&a_base, &bp, m as usize, n as usize, k as usize, ta, tb, 0.75);
                    let ym = matmul_op_f64(&a_base, &bm, m as usize, n as usize, k as usize, ta, tb, 0.75);
                    let fd: f64 = yp.iter().zip(&ym).zip(&dy).map(|((p, q), g)| (p - q) * g / (2.0 * eps)).sum();
                    assert!((db[idx] - fd).abs() < 1.0e-9);
                }
            }
        }

        let logits = [1.4, -0.7, 2.3, 0.5, -1.9];
        let mask = [true, false, true, false, true];
        for &softcap in &[0.0, 30.0] {
            let (_, grad) = dual_lse_loss_and_grad_f64(&logits, &mask, 2, 0.4, 1.0e-4, softcap);
            for i in 0..logits.len() {
                let (mut lp, mut lm) = (logits, logits);
                lp[i] += eps;
                lm[i] -= eps;
                let (fp, _) = dual_lse_loss_and_grad_f64(&lp, &mask, 2, 0.4, 1.0e-4, softcap);
                let (fm, _) = dual_lse_loss_and_grad_f64(&lm, &mask, 2, 0.4, 1.0e-4, softcap);
                assert!((grad[i] - (fp - fm) / (2.0 * eps)).abs() < 1.0e-8);
            }
        }

        let mut g = ForgeTensorGraph::new();
        let x = g.add_tensor(ForgeTensorDesc::new("x", &[128, 64], ForgeTensorDType::Bf16, false).unwrap()).unwrap();
        let mut wt = ForgeTensorDesc::new("w_trunk", &[64, 64], ForgeTensorDType::Bf16, false).unwrap();
        wt.is_parameter = true;
        let w = g.add_tensor(wt).unwrap();
        let h = g.add_tensor(ForgeTensorDesc::new("h", &[128, 64], ForgeTensorDType::Bf16, false).unwrap()).unwrap();
        g.add_node(ForgeTensorOp::DequantGemm { m: 128, n: 64, k: 64, trans_a: false, trans_b: false, epilogue_scale: 1.0 }, &[x, w], h, Some(0), 0, false).unwrap();
        let mut lw_desc = ForgeTensorDesc::new("lora", &[64, 64], ForgeTensorDType::Bf16, true).unwrap();
        lw_desc.is_parameter = true;
        lw_desc.cartridge_slot = 0;
        let lw = g.add_tensor(lw_desc).unwrap();
        let y = g.add_tensor(ForgeTensorDesc::new("y", &[128, 64], ForgeTensorDType::Bf16, false).unwrap()).unwrap();
        g.add_node(ForgeTensorOp::PagedOLoRaSegGemm { tokens: 128, d_in: 64, d_out: 64, active_rank: 8, r_max_envelope: 64, cartridge_slot: 0 }, &[h, lw], y, Some(0), 0, false).unwrap();
        g.mark_loss(y).unwrap();
        let plan = synthesize_macro_vjp(&g).unwrap();
        assert_eq!((plan.pruned_parameter_grads, plan.pruned_forward_nodes, plan.reverse_nodes.len()), (1, 1, 1));
    }
}
