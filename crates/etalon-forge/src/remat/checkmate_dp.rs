// Copyright (c) 2026-2027 Timothy Charles Holborn — CC BY-NC-ND 4.0.

use core::fmt;
use std::time::Instant;
use serde::{Deserialize, Serialize};

use super::{DeviceRoofProfile, MacroContainerKind, RematPolicy};
use crate::tensor_graph::{
    align_up_u64, ForgeTensorDType, ForgeTensorGraph, ForgeTensorOp, DEFAULT_TENSOR_ARENA_ALIGN,
};

pub const MAX_DACE_MACRO_CONTAINERS: usize = 256;
pub const MAX_REMAT_SOLVER_BUDGET_US: u64 = 6_400;
const DP_CAPACITY_QUANTA: usize = 512;

#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DaCeMacroContainer {
    pub id: u16,
    pub kind: MacroContainerKind,
    pub arena_bytes: u64,
    pub recompute_flops: u64,
    pub recompute_hbm_bytes: u64,
    pub segment_depth: u16,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CheckmateRematPlan {
    pub policies: Vec<RematPolicy>,
    pub total_saved_arena_bytes: u64,
    pub essential_saved_bytes: u64,
    pub total_recompute_time_ms: f64,
    pub solver_elapsed_us: u64,
    pub saved_count: usize,
    pub recomputed_count: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RematError {
    TooManyMacroContainers { count: usize, limit: usize },
    InsufficientRegion4Budget { required_essential_bytes: u64, budget_bytes: u64 },
}

impl fmt::Display for RematError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for RematError {}

#[derive(Copy, Clone, PartialEq, Eq)]
enum ContainerPin {
    AlwaysRecomputeSram,
    EssentialSave(RematPolicy),
    FlexibleDpCandidate,
}

fn classify_container(c: &DaCeMacroContainer) -> ContainerPin {
    match c.kind {
        MacroContainerKind::RmsNormView
        | MacroContainerKind::RopeRotation
        | MacroContainerKind::SwiGluActivation
        | MacroContainerKind::Fp8CastView => ContainerPin::AlwaysRecomputeSram,
        MacroContainerKind::FlashAttnLseFp32
        | MacroContainerKind::ChunkedGdnBoundaryState
        | MacroContainerKind::DualLseAccumulator => {
            ContainerPin::EssentialSave(RematPolicy::SaveArena)
        }
        MacroContainerKind::RevolveWaveGrid { slots } => {
            ContainerPin::EssentialSave(RematPolicy::RevolveBinomial { slots })
        }
        MacroContainerKind::GemmInputActivation | MacroContainerKind::GenericIntermediate => {
            ContainerPin::FlexibleDpCandidate
        }
    }
}

pub fn solve_checkmate_dp(
    containers: &[DaCeMacroContainer],
    roof: DeviceRoofProfile,
    m_r4_max_bytes: u64,
) -> Result<CheckmateRematPlan, RematError> {
    let start = Instant::now();
    if containers.len() > MAX_DACE_MACRO_CONTAINERS {
        return Err(RematError::TooManyMacroContainers {
            count: containers.len(),
            limit: MAX_DACE_MACRO_CONTAINERS,
        });
    }

    let n = containers.len();
    let mut policies = vec![RematPolicy::RecomputeFused; n];
    let mut essential_saved_bytes = 0u64;
    let mut flex_indices = Vec::with_capacity(n);
    let mut flex_total_bytes = 0u64;

    for (idx, c) in containers.iter().enumerate() {
        let aligned = align_up_u64(c.arena_bytes, DEFAULT_TENSOR_ARENA_ALIGN);
        match classify_container(c) {
            ContainerPin::AlwaysRecomputeSram => {
                policies[idx] = RematPolicy::RecomputeFused;
            }
            ContainerPin::EssentialSave(pol) => {
                policies[idx] = pol;
                essential_saved_bytes = essential_saved_bytes.saturating_add(aligned);
            }
            ContainerPin::FlexibleDpCandidate => {
                flex_indices.push(idx);
                flex_total_bytes = flex_total_bytes.saturating_add(aligned);
            }
        }
    }

    if essential_saved_bytes > m_r4_max_bytes {
        return Err(RematError::InsufficientRegion4Budget {
            required_essential_bytes: essential_saved_bytes,
            budget_bytes: m_r4_max_bytes,
        });
    }

    let rem_budget = m_r4_max_bytes - essential_saved_bytes;

    if flex_total_bytes <= rem_budget {
        for &idx in &flex_indices {
            policies[idx] = RematPolicy::SaveArena;
        }
    } else if !flex_indices.is_empty() && rem_budget >= DEFAULT_TENSOR_ARENA_ALIGN {
        let quantum = align_up_u64(
            rem_budget.div_ceil(DP_CAPACITY_QUANTA as u64).max(DEFAULT_TENSOR_ARENA_ALIGN),
            DEFAULT_TENSOR_ARENA_ALIGN,
        );
        let max_q = (rem_budget / quantum) as usize;
        let k_len = flex_indices.len();
        let stride = max_q + 1;
        let mut dp = vec![0u64; (k_len + 1) * stride];
        let mut take = vec![false; k_len * stride];

        for (step, &c_idx) in flex_indices.iter().enumerate() {
            let c = &containers[c_idx];
            let aligned = align_up_u64(c.arena_bytes, DEFAULT_TENSOR_ARENA_ALIGN);
            let weight_q = aligned.div_ceil(quantum) as usize;
            let base_ns = roof.remat_cost_nanos(c.recompute_flops, c.recompute_hbm_bytes);
            let chain_mult = u64::from(c.segment_depth.max(1));
            let kind_boost = if c.kind == MacroContainerKind::GemmInputActivation { 4 } else { 1 };
            let benefit = base_ns.saturating_mul(chain_mult).saturating_mul(kind_boost).max(1);

            for q in 0..=max_q {
                let prev = dp[step * stride + q];
                let mut best = prev;
                if weight_q <= q {
                    let cand = dp[step * stride + (q - weight_q)].saturating_add(benefit);
                    if cand > best {
                        best = cand;
                        take[step * stride + q] = true;
                    }
                }
                dp[(step + 1) * stride + q] = best;
            }
        }

        let mut cur_q = max_q;
        let mut used_flex_bytes = 0u64;
        for step in (0..k_len).rev() {
            if take[step * stride + cur_q] {
                let c_idx = flex_indices[step];
                let aligned = align_up_u64(containers[c_idx].arena_bytes, DEFAULT_TENSOR_ARENA_ALIGN);
                let weight_q = aligned.div_ceil(quantum) as usize;
                if used_flex_bytes.saturating_add(aligned) <= rem_budget {
                    policies[c_idx] = RematPolicy::SaveArena;
                    used_flex_bytes += aligned;
                }
                cur_q = cur_q.saturating_sub(weight_q);
            }
        }
    }

    let mut total_saved_arena_bytes = 0u64;
    let mut total_recompute_sec = 0.0f64;
    let mut saved_count = 0usize;
    let mut recomputed_count = 0usize;

    for (idx, c) in containers.iter().enumerate() {
        match policies[idx] {
            RematPolicy::SaveArena | RematPolicy::RevolveBinomial { .. } => {
                total_saved_arena_bytes = total_saved_arena_bytes
                    .saturating_add(align_up_u64(c.arena_bytes, DEFAULT_TENSOR_ARENA_ALIGN));
                saved_count += 1;
            }
            RematPolicy::RecomputeFused => {
                total_recompute_sec +=
                    roof.remat_cost_seconds(c.recompute_flops, c.recompute_hbm_bytes);
                recomputed_count += 1;
            }
        }
    }

    let solver_elapsed_us = start.elapsed().as_micros() as u64;

    Ok(CheckmateRematPlan {
        policies,
        total_saved_arena_bytes,
        essential_saved_bytes,
        total_recompute_time_ms: total_recompute_sec * 1.0e3,
        solver_elapsed_us,
        saved_count,
        recomputed_count,
    })
}

pub fn extract_dace_containers_from_graph(
    graph: &ForgeTensorGraph,
) -> Result<Vec<DaCeMacroContainer>, RematError> {
    if graph.nodes.len() > MAX_DACE_MACRO_CONTAINERS {
        return Err(RematError::TooManyMacroContainers {
            count: graph.nodes.len(),
            limit: MAX_DACE_MACRO_CONTAINERS,
        });
    }
    let mut out = Vec::with_capacity(graph.nodes.len());
    for (idx, node) in graph.nodes.iter().enumerate() {
        let out_tensor = graph.tensor(node.output);
        let default_bytes = out_tensor.aligned_byte_size();
        let (kind, arena_bytes) = match node.op {
            ForgeTensorOp::FusedResidualRmsNormFp8 { emit_fp8, .. } => (
                if emit_fp8 || matches!(out_tensor.dtype, ForgeTensorDType::Fp8E4m3 | ForgeTensorDType::Fp8E5m2) {
                    MacroContainerKind::Fp8CastView
                } else {
                    MacroContainerKind::RmsNormView
                },
                default_bytes,
            ),
            ForgeTensorOp::DequantGemm { .. } | ForgeTensorOp::DroplessMoeGemm { .. } => {
                let in_bytes = node
                    .inputs()
                    .first()
                    .map_or(default_bytes, |&tid| graph.tensor(tid).aligned_byte_size());
                (MacroContainerKind::GemmInputActivation, in_bytes)
            }
            ForgeTensorOp::PagedOLoRaSegGemm { r_max_envelope, .. } => {
                let env_bytes = out_tensor.olora_envelope_byte_size(r_max_envelope);
                (MacroContainerKind::GemmInputActivation, env_bytes)
            }
            ForgeTensorOp::FlashAttnVarlen { total_tokens, num_heads, .. } => (
                MacroContainerKind::FlashAttnLseFp32,
                align_up_u64(u64::from(total_tokens) * u64::from(num_heads) * 4, DEFAULT_TENSOR_ARENA_ALIGN),
            ),
            ForgeTensorOp::ChunkedGdnWy { total_tokens, num_heads, head_dim, chunk_size } => {
                let chunks = total_tokens.div_ceil(u32::from(chunk_size.max(1)));
                let state_bytes = align_up_u64(
                    u64::from(chunks) * u64::from(num_heads) * u64::from(head_dim) * u64::from(head_dim) * 4,
                    DEFAULT_TENSOR_ARENA_ALIGN,
                );
                (MacroContainerKind::ChunkedGdnBoundaryState, state_bytes)
            }
            ForgeTensorOp::ChunkedDualLseCrossEntropy { tokens, .. } => (
                MacroContainerKind::DualLseAccumulator,
                align_up_u64(u64::from(tokens) * 16, DEFAULT_TENSOR_ARENA_ALIGN),
            ),
            ForgeTensorOp::RevolveWaveStep { grid_dim, checkpoint_slots, .. } => {
                let cells = u64::from(grid_dim[0]) * u64::from(grid_dim[1]) * u64::from(grid_dim[2]);
                let slot_bytes = align_up_u64(cells * 16, DEFAULT_TENSOR_ARENA_ALIGN);
                (
                    MacroContainerKind::RevolveWaveGrid { slots: checkpoint_slots },
                    slot_bytes * u64::from(checkpoint_slots),
                )
            }
            _ => (MacroContainerKind::GenericIntermediate, default_bytes),
        };
        let in_hbm: u64 = node.inputs().iter().map(|&t| graph.tensor(t).aligned_byte_size()).sum();
        out.push(DaCeMacroContainer {
            id: idx as u16,
            kind,
            arena_bytes,
            recompute_flops: node.op.estimated_flops(),
            recompute_hbm_bytes: in_hbm.saturating_add(default_bytes),
            segment_depth: node.layer_group.unwrap_or(1).saturating_add(1),
        });
    }
    Ok(out)
}

pub fn solve_checkmate_remat_for_graph(
    graph: &ForgeTensorGraph,
    roof: DeviceRoofProfile,
    m_r4_max_bytes: u64,
) -> Result<CheckmateRematPlan, RematError> {
    let containers = extract_dace_containers_from_graph(graph)?;
    solve_checkmate_dp(&containers, roof, m_r4_max_bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checkmate_dp_solves_256_macro_containers_under_6_4_ms_and_pins_policies() {
        let mut containers = Vec::with_capacity(MAX_DACE_MACRO_CONTAINERS);
        for i in 0..MAX_DACE_MACRO_CONTAINERS {
            let (kind, bytes, flops) = match i % 7 {
                0 => (MacroContainerKind::RmsNormView, 4 * 1024 * 1024, 24_000_000),
                1 => (MacroContainerKind::RopeRotation, 4 * 1024 * 1024, 16_000_000),
                2 => (MacroContainerKind::SwiGluActivation, 8 * 1024 * 1024, 32_000_000),
                3 => (MacroContainerKind::Fp8CastView, 2 * 1024 * 1024, 8_000_000),
                4 => (MacroContainerKind::FlashAttnLseFp32, 256 * 1024, 50_000_000_000),
                5 => (MacroContainerKind::ChunkedGdnBoundaryState, 512 * 1024, 12_000_000_000),
                _ => (MacroContainerKind::GemmInputActivation, 4 * 1024 * 1024, 68_000_000_000),
            };
            containers.push(DaCeMacroContainer {
                id: i as u16,
                kind,
                arena_bytes: bytes,
                recompute_flops: flops,
                recompute_hbm_bytes: bytes * 2,
                segment_depth: ((i / 7) + 1) as u16,
            });
        }

        let budget = 128 * 1024 * 1024u64;
        let plan = solve_checkmate_dp(&containers, DeviceRoofProfile::h3_desktop_dgpu(), budget).unwrap();
        assert!(plan.solver_elapsed_us < MAX_REMAT_SOLVER_BUDGET_US);
        assert!(plan.total_saved_arena_bytes <= budget);

        for (c, &pol) in containers.iter().zip(&plan.policies) {
            match c.kind {
                MacroContainerKind::RmsNormView
                | MacroContainerKind::RopeRotation
                | MacroContainerKind::SwiGluActivation
                | MacroContainerKind::Fp8CastView => assert_eq!(pol, RematPolicy::RecomputeFused),
                MacroContainerKind::FlashAttnLseFp32
                | MacroContainerKind::ChunkedGdnBoundaryState => assert_eq!(pol, RematPolicy::SaveArena),
                _ => {}
            }
        }
        let saved_gemms = containers
            .iter()
            .zip(&plan.policies)
            .filter(|(c, &p)| c.kind == MacroContainerKind::GemmInputActivation && p == RematPolicy::SaveArena)
            .count();
        assert!(saved_gemms >= 20);
    }
}
