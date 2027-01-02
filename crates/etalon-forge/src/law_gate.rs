// Copyright (c) 2026-2027 Timothy Charles Holborn — CC BY-NC-ND 4.0.

use core::fmt;
use serde::{Deserialize, Serialize};

use crate::tensor_graph::{
    ForgeTensorDType, ForgeTensorGraph, ForgeTensorOp, NodeId, PcGradScope, SonicRoundingMode,
    TensorGraphError, TAPE_FLAG_DETERMINISTIC_V1_TREE, TAPE_FLAG_DP_CSPRNG_NOISE,
};
use crate::{CoordFrame, PhysicalUnit};

pub const CTRL_FLAG_CAUTIOUS_MASK: u32 = 1 << 0;
pub const CTRL_FLAG_FICTION_PERMITTED: u32 = 1 << 3;
pub const CTRL_FLAG_DP_PRIVATE_RNG: u32 = 1 << 4;
pub const DEFAULT_DP_MIN_DISTINCT_PERSONS: u32 = 1_024;
pub const DP_CAUTIOUS_SIGMA_CEILING: f32 = 0.5;

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LawKind {
    #[default]
    Physical,
    Fictional,
}

impl LawKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Physical => "physical",
            Self::Fictional => "fictional",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "physical" => Some(Self::Physical),
            "fictional" => Some(Self::Fictional),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LawDeclarationDesc {
    pub name: String,
    pub kind: LawKind,
    pub lhs_unit: PhysicalUnit,
    pub rhs_unit: PhysicalUnit,
    pub lhs_frame: Option<CoordFrame>,
    pub rhs_frame: Option<CoordFrame>,
    pub residual_scale: f32,
}

#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LawGatePolicy {
    pub fiction_permitted: bool,
    pub dp_enabled: bool,
    pub dp_min_distinct_persons: u32,
    pub dp_cautious_sigma_ceiling: f32,
    pub tier_v2_or_rlvr_deterministic: bool,
    pub hw_slm_bytes: u32,
}

impl Default for LawGatePolicy {
    fn default() -> Self {
        Self {
            fiction_permitted: false,
            dp_enabled: false,
            dp_min_distinct_persons: DEFAULT_DP_MIN_DISTINCT_PERSONS,
            dp_cautious_sigma_ceiling: DP_CAUTIOUS_SIGMA_CEILING,
            tier_v2_or_rlvr_deterministic: false,
            hw_slm_bytes: 49_152,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum LawGateError {
    TensorGraphInvalid(TensorGraphError),
    FictionalLawForbidden { law_name: String },
    DimensionalMismatch { context: String, lhs: PhysicalUnit, rhs: PhysicalUnit },
    CoordFrameMismatch { context: String, lhs: CoordFrame, rhs: CoordFrame },
    DeadZeroScaleBypass { context: String },
    LowBitSymbolicLogicForbidden { node: NodeId, dtype: ForgeTensorDType },
    MutuallyExclusiveDeterministicAndDpNoise { node: NodeId },
    MissingDpClipAndNoiseBeforeOptimizer { optimizer_node: NodeId },
    OptimizerPrecedesDpClipAndNoise { optimizer_node: NodeId, dp_node: NodeId },
    DpInPlaceOverwriteRequired { dp_node: NodeId },
    DpInvalidNoiseParameters { dp_node: NodeId, clip_norm_c: f32, noise_sigma: f32 },
    DpInsufficientDistinctPersons { dp_node: NodeId, distinct_persons: u32, required: u32 },
    CautiousMaskForbiddenAtHighDpNoise { optimizer_node: NodeId, noise_sigma: f32 },
    UnclippedBatchPcGradViolatesPersonDp { optimizer_node: NodeId },
    NonDeterministicMoeTileDrop { node: NodeId },
}

impl fmt::Display for LawGateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for LawGateError {}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LawGateReport {
    pub laws_verified: usize,
    pub nodes_verified: usize,
    pub dp_gate_active: bool,
}

#[inline]
pub fn sanitize_control_flags_for_dp(mut control_flags: u32, dp_enabled: bool, noise_sigma: f32) -> u32 {
    if dp_enabled {
        control_flags |= CTRL_FLAG_DP_PRIVATE_RNG;
        if !noise_sigma.is_finite() || noise_sigma >= DP_CAUTIOUS_SIGMA_CEILING {
            control_flags &= !CTRL_FLAG_CAUTIOUS_MASK;
        }
    }
    control_flags
}

pub fn verify_law_declaration(law: &LawDeclarationDesc, policy: &LawGatePolicy) -> Result<(), LawGateError> {
    if law.kind == LawKind::Fictional && !policy.fiction_permitted {
        return Err(LawGateError::FictionalLawForbidden { law_name: law.name.clone() });
    }
    if !law.residual_scale.is_finite() || law.residual_scale == 0.0 {
        return Err(LawGateError::DeadZeroScaleBypass { context: format!("law:{}", law.name) });
    }
    if law.lhs_unit.checked_add_compat(law.rhs_unit).is_err() {
        return Err(LawGateError::DimensionalMismatch {
            context: format!("law:{}", law.name),
            lhs: law.lhs_unit,
            rhs: law.rhs_unit,
        });
    }
    if let (Some(lf), Some(rf)) = (law.lhs_frame, law.rhs_frame) {
        if lf.checked_frame_compat(rf).is_err() {
            return Err(LawGateError::CoordFrameMismatch {
                context: format!("law:{}", law.name),
                lhs: lf,
                rhs: rf,
            });
        }
    }
    Ok(())
}

pub fn verify_graph_and_laws(
    graph: &ForgeTensorGraph,
    laws: &[LawDeclarationDesc],
    policy: &LawGatePolicy,
) -> Result<LawGateReport, LawGateError> {
    graph
        .validate_alignments_and_slm(policy.hw_slm_bytes)
        .map_err(LawGateError::TensorGraphInvalid)?;
    for law in laws {
        verify_law_declaration(law, policy)?;
    }

    let mut graph_has_dp = policy.dp_enabled;
    let mut graph_has_det_v1: Option<NodeId> = None;
    let mut dp_nodes: Vec<(usize, NodeId, f32)> = Vec::new();
    let mut opt_nodes: Vec<(usize, NodeId, bool, PcGradScope)> = Vec::new();

    for (topo_idx, node) in graph.nodes.iter().enumerate() {
        if !node.output_scale_factor.is_finite() || node.output_scale_factor == 0.0 {
            return Err(LawGateError::DeadZeroScaleBypass { context: format!("node:{}", node.id.0) });
        }
        let has_det = (node.op_flags & TAPE_FLAG_DETERMINISTIC_V1_TREE) != 0;
        let has_dp_flag = (node.op_flags & TAPE_FLAG_DP_CSPRNG_NOISE) != 0;
        if has_det && has_dp_flag {
            return Err(LawGateError::MutuallyExclusiveDeterministicAndDpNoise { node: node.id });
        }
        if has_det && graph_has_det_v1.is_none() {
            graph_has_det_v1 = Some(node.id);
        }
        if has_dp_flag {
            graph_has_dp = true;
        }

        match node.op {
            ForgeTensorOp::ForgeLogLogicHorn { .. } => {
                for &tid in core::iter::once(&node.output).chain(node.inputs().iter()) {
                    let dt = graph.tensor(tid).dtype;
                    if !dt.is_exact_fp32_or_higher() {
                        return Err(LawGateError::LowBitSymbolicLogicForbidden { node: node.id, dtype: dt });
                    }
                }
            }
            ForgeTensorOp::FusedResidualRmsNormFp8 { .. } if node.inputs().len() >= 2 => {
                let t0 = graph.tensor(node.inputs()[0]);
                for &other_tid in &node.inputs()[1..] {
                    let t1 = graph.tensor(other_tid);
                    if t0.unit.checked_add_compat(t1.unit).is_err() {
                        return Err(LawGateError::DimensionalMismatch {
                            context: format!("node:{}", node.id.0),
                            lhs: t0.unit,
                            rhs: t1.unit,
                        });
                    }
                    if let (Some(f0), Some(f1)) = (t0.coord_frame, t1.coord_frame) {
                        if f0.checked_frame_compat(f1).is_err() {
                            return Err(LawGateError::CoordFrameMismatch {
                                context: format!("node:{}", node.id.0),
                                lhs: f0,
                                rhs: f1,
                            });
                        }
                    }
                }
            }
            ForgeTensorOp::DroplessMoeGemm { rounding, .. } => {
                if (policy.tier_v2_or_rlvr_deterministic || has_det)
                    && rounding == SonicRoundingMode::TileDownDropSecondary
                {
                    return Err(LawGateError::NonDeterministicMoeTileDrop { node: node.id });
                }
            }
            ForgeTensorOp::DpClipAndNoise { clip_norm_c, noise_sigma, min_distinct_persons, in_place_overwrite } => {
                graph_has_dp = true;
                if !in_place_overwrite {
                    return Err(LawGateError::DpInPlaceOverwriteRequired { dp_node: node.id });
                }
                if !clip_norm_c.is_finite() || clip_norm_c <= 0.0 || !noise_sigma.is_finite() || noise_sigma <= 0.0 {
                    return Err(LawGateError::DpInvalidNoiseParameters { dp_node: node.id, clip_norm_c, noise_sigma });
                }
                if min_distinct_persons < policy.dp_min_distinct_persons {
                    return Err(LawGateError::DpInsufficientDistinctPersons {
                        dp_node: node.id,
                        distinct_persons: min_distinct_persons,
                        required: policy.dp_min_distinct_persons,
                    });
                }
                dp_nodes.push((topo_idx, node.id, noise_sigma));
            }
            ForgeTensorOp::OptimizerEpilogue { cautious_mask, pcgrad_scope, .. } => {
                opt_nodes.push((topo_idx, node.id, cautious_mask, pcgrad_scope));
            }
            _ => {}
        }
    }

    if graph_has_dp {
        if let Some(det_node) = graph_has_det_v1 {
            return Err(LawGateError::MutuallyExclusiveDeterministicAndDpNoise { node: det_node });
        }
        for &(opt_idx, opt_id, cautious_mask, pcgrad_scope) in &opt_nodes {
            if pcgrad_scope == PcGradScope::BatchUnclippedIllegal {
                return Err(LawGateError::UnclippedBatchPcGradViolatesPersonDp { optimizer_node: opt_id });
            }
            if dp_nodes.is_empty() {
                return Err(LawGateError::MissingDpClipAndNoiseBeforeOptimizer { optimizer_node: opt_id });
            }
            for &(dp_idx, dp_id, sigma) in &dp_nodes {
                if opt_idx < dp_idx {
                    return Err(LawGateError::OptimizerPrecedesDpClipAndNoise { optimizer_node: opt_id, dp_node: dp_id });
                }
                if cautious_mask && sigma >= policy.dp_cautious_sigma_ceiling {
                    return Err(LawGateError::CautiousMaskForbiddenAtHighDpNoise {
                        optimizer_node: opt_id,
                        noise_sigma: sigma,
                    });
                }
            }
        }
    }

    Ok(LawGateReport {
        laws_verified: laws.len(),
        nodes_verified: graph.nodes.len(),
        dp_gate_active: graph_has_dp,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor_graph::{ForgeTensorDesc, OptimizerKind};
    use crate::SiExponents;

    #[test]
    fn rejects_fictional_law_and_si_dimensional_mismatch_fail_closed() {
        let pol = LawGatePolicy::default();
        let fict = LawDeclarationDesc {
            name: "fictional_rule".to_string(),
            kind: LawKind::Fictional,
            lhs_unit: PhysicalUnit::Length,
            rhs_unit: PhysicalUnit::Length,
            lhs_frame: None,
            rhs_frame: None,
            residual_scale: 1.0,
        };
        assert!(matches!(verify_law_declaration(&fict, &pol), Err(LawGateError::FictionalLawForbidden { .. })));
        assert!(verify_law_declaration(&fict, &LawGatePolicy { fiction_permitted: true, ..pol }).is_ok());

        let bad_units = LawDeclarationDesc {
            name: "radiance_plus_length".to_string(),
            kind: LawKind::Physical,
            lhs_unit: PhysicalUnit::Si(SiExponents::RADIANCE),
            rhs_unit: PhysicalUnit::Length,
            lhs_frame: None,
            rhs_frame: None,
            residual_scale: 1.0,
        };
        assert!(matches!(verify_law_declaration(&bad_units, &pol), Err(LawGateError::DimensionalMismatch { .. })));
    }

    #[test]
    fn enforces_adv15_dp_before_optimizer_cautious_mask_pcgrad_and_adv08_seed_exclusion() {
        let dp_pol = LawGatePolicy { dp_enabled: true, ..LawGatePolicy::default() };
        let mut g = ForgeTensorGraph::new();
        let grad = g.add_tensor(ForgeTensorDesc::new("grad", &[256, 64], ForgeTensorDType::F32, true).unwrap()).unwrap();
        let opt_out = g.add_tensor(ForgeTensorDesc::new("w_out", &[256, 64], ForgeTensorDType::F32, true).unwrap()).unwrap();
        let dp_out = g.add_tensor(ForgeTensorDesc::new("dp_g", &[256, 64], ForgeTensorDType::F32, true).unwrap()).unwrap();
        g.add_node(
            ForgeTensorOp::OptimizerEpilogue { kind: OptimizerKind::NorMuon, cautious_mask: false, pcgrad_scope: PcGradScope::None, amo_ns_steps: 5 },
            &[grad],
            opt_out,
            None,
            0,
            true,
        ).unwrap();
        g.add_node(
            ForgeTensorOp::DpClipAndNoise { clip_norm_c: 1.0, noise_sigma: 0.8, min_distinct_persons: 1_024, in_place_overwrite: true },
            &[grad],
            dp_out,
            None,
            TAPE_FLAG_DP_CSPRNG_NOISE,
            true,
        ).unwrap();
        assert!(matches!(verify_graph_and_laws(&g, &[], &dp_pol), Err(LawGateError::OptimizerPrecedesDpClipAndNoise { .. })));

        let mut g2 = ForgeTensorGraph::new();
        let g2_in = g2.add_tensor(ForgeTensorDesc::new("g", &[256, 64], ForgeTensorDType::F32, true).unwrap()).unwrap();
        let g2_dp = g2.add_tensor(ForgeTensorDesc::new("gdp", &[256, 64], ForgeTensorDType::F32, true).unwrap()).unwrap();
        let g2_opt = g2.add_tensor(ForgeTensorDesc::new("w", &[256, 64], ForgeTensorDType::F32, true).unwrap()).unwrap();
        g2.add_node(
            ForgeTensorOp::DpClipAndNoise { clip_norm_c: 1.0, noise_sigma: 0.8, min_distinct_persons: 1_024, in_place_overwrite: true },
            &[g2_in],
            g2_dp,
            None,
            TAPE_FLAG_DP_CSPRNG_NOISE,
            true,
        ).unwrap();
        let opt_nid = g2.add_node(
            ForgeTensorOp::OptimizerEpilogue { kind: OptimizerKind::NorMuon, cautious_mask: true, pcgrad_scope: PcGradScope::PostNoiseSplitBudget, amo_ns_steps: 5 },
            &[g2_dp],
            g2_opt,
            None,
            0,
            true,
        ).unwrap();
        assert!(matches!(verify_graph_and_laws(&g2, &[], &dp_pol), Err(LawGateError::CautiousMaskForbiddenAtHighDpNoise { .. })));

        if let ForgeTensorOp::OptimizerEpilogue { ref mut cautious_mask, .. } = g2.nodes[opt_nid.0 as usize].op {
            *cautious_mask = false;
        }
        assert!(verify_graph_and_laws(&g2, &[], &dp_pol).is_ok());

        g2.nodes[opt_nid.0 as usize].op_flags |= TAPE_FLAG_DETERMINISTIC_V1_TREE;
        assert!(matches!(verify_graph_and_laws(&g2, &[], &dp_pol), Err(LawGateError::MutuallyExclusiveDeterministicAndDpNoise { .. })));
    }
}
