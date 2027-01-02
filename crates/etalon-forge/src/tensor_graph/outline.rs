// Copyright (c) 2026-2027 Timothy Charles Holborn — CC BY-NC-ND 4.0.

use std::collections::BTreeMap;
use serde::{Deserialize, Serialize};

use super::{
    ForgeTensorDType, ForgeTensorGraph, ForgeTensorOp, NodeId, TensorGraphError, TensorId,
    DEFAULT_TENSOR_ARENA_ALIGN, MAX_NODE_INPUTS,
};

#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OutlinedTemplateOp {
    pub op: ForgeTensorOp,
    pub local_inputs: [u16; MAX_NODE_INPUTS],
    pub input_count: u8,
    pub local_output: u16,
    pub op_flags: u32,
    pub no_grad: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OutlinedLocalTensorSpec {
    pub shape: [u32; 4],
    pub rank: u8,
    pub dtype: ForgeTensorDType,
    pub is_parameter: bool,
    pub requires_grad: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OutlinedBlockTemplate {
    pub template_id: u16,
    pub local_tensors: Vec<OutlinedLocalTensorSpec>,
    pub ops: Vec<OutlinedTemplateOp>,
    pub base_param_offset: u64,
    pub base_activation_offset: u64,
    pub instance_count: u16,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LayerArenaStrideEntry {
    pub layer_group: u16,
    pub template_id: u16,
    pub param_base_offset: u64,
    pub activation_base_offset: u64,
    pub param_stride_bytes: u64,
    pub activation_stride_bytes: u64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OutlinedTensorGraph {
    pub prologue_nodes: Vec<NodeId>,
    pub templates: Vec<OutlinedBlockTemplate>,
    pub layer_dispatch_table: Vec<LayerArenaStrideEntry>,
    pub epilogue_nodes: Vec<NodeId>,
    pub total_layer_nodes: usize,
    pub canonical_template_nodes: usize,
}

impl OutlinedTensorGraph {
    #[inline]
    pub fn dedup_ratio(&self) -> f32 {
        if self.canonical_template_nodes == 0 {
            1.0
        } else {
            (self.total_layer_nodes as f32) / (self.canonical_template_nodes as f32)
        }
    }
}

pub fn outline_repeated_layers(
    graph: &ForgeTensorGraph,
) -> Result<OutlinedTensorGraph, TensorGraphError> {
    for t in &graph.tensors {
        t.validate()?;
    }

    let mut prologue_nodes = Vec::new();
    let mut epilogue_nodes = Vec::new();
    let mut layer_buckets: BTreeMap<u16, Vec<usize>> = BTreeMap::new();
    let mut seen_any_layer = false;

    for (idx, node) in graph.nodes.iter().enumerate() {
        if let Some(lg) = node.layer_group {
            seen_any_layer = true;
            layer_buckets.entry(lg).or_default().push(idx);
        } else if !seen_any_layer {
            prologue_nodes.push(node.id);
        } else {
            epilogue_nodes.push(node.id);
        }
    }

    let mut templates: Vec<OutlinedBlockTemplate> = Vec::new();
    let mut layer_dispatch_table = Vec::with_capacity(layer_buckets.len());
    let mut total_layer_nodes = 0usize;

    for (layer_group, node_indices) in layer_buckets {
        total_layer_nodes += node_indices.len();
        let mut local_map: BTreeMap<TensorId, u16> = BTreeMap::new();
        let mut local_tensors: Vec<OutlinedLocalTensorSpec> = Vec::new();
        let mut ops: Vec<OutlinedTemplateOp> = Vec::with_capacity(node_indices.len());
        let mut min_param_off: Option<u64> = None;
        let mut min_act_off: Option<u64> = None;
        let mut auto_param_cursor = u64::from(layer_group) * 1_048_576;
        let mut auto_act_cursor = u64::from(layer_group) * 262_144;

        let mut bind_tensor = |tid: TensorId| -> Result<u16, TensorGraphError> {
            if let Some(&slot) = local_map.get(&tid) {
                return Ok(slot);
            }
            let t = graph.tensor(tid);
            let off = match t.arena_offset {
                Some(explicit) => {
                    if explicit % DEFAULT_TENSOR_ARENA_ALIGN != 0 {
                        return Err(TensorGraphError::UnalignedArenaOffset {
                            tensor: tid,
                            offset: explicit,
                        });
                    }
                    explicit
                }
                None => {
                    if t.is_parameter {
                        let cur = auto_param_cursor;
                        auto_param_cursor += t.aligned_byte_size();
                        cur
                    } else {
                        let cur = auto_act_cursor;
                        auto_act_cursor += t.aligned_byte_size();
                        cur
                    }
                }
            };
            if t.is_parameter {
                min_param_off = Some(min_param_off.map_or(off, |m| m.min(off)));
            } else {
                min_act_off = Some(min_act_off.map_or(off, |m| m.min(off)));
            }
            let slot = local_tensors.len() as u16;
            local_map.insert(tid, slot);
            local_tensors.push(OutlinedLocalTensorSpec {
                shape: t.shape,
                rank: t.rank,
                dtype: t.dtype,
                is_parameter: t.is_parameter,
                requires_grad: t.requires_grad,
            });
            Ok(slot)
        };

        for &nidx in &node_indices {
            let node = &graph.nodes[nidx];
            let mut local_inputs = [0u16; MAX_NODE_INPUTS];
            for (slot, &tid) in node.inputs().iter().enumerate() {
                local_inputs[slot] = bind_tensor(tid)?;
            }
            let local_output = bind_tensor(node.output)?;
            ops.push(OutlinedTemplateOp {
                op: node.op,
                local_inputs,
                input_count: node.input_count,
                local_output,
                op_flags: node.op_flags,
                no_grad: node.no_grad,
            });
        }

        let param_base_offset = min_param_off.unwrap_or(0);
        let activation_base_offset = min_act_off.unwrap_or(0);

        let matched_template = templates
            .iter_mut()
            .find(|tpl| tpl.local_tensors == local_tensors && tpl.ops == ops);

        let (template_id, base_param, base_act) = if let Some(tpl) = matched_template {
            tpl.instance_count += 1;
            (tpl.template_id, tpl.base_param_offset, tpl.base_activation_offset)
        } else {
            let tid = templates.len() as u16;
            templates.push(OutlinedBlockTemplate {
                template_id: tid,
                local_tensors,
                ops,
                base_param_offset: param_base_offset,
                base_activation_offset: activation_base_offset,
                instance_count: 1,
            });
            (tid, param_base_offset, activation_base_offset)
        };

        layer_dispatch_table.push(LayerArenaStrideEntry {
            layer_group,
            template_id,
            param_base_offset,
            activation_base_offset,
            param_stride_bytes: param_base_offset.saturating_sub(base_param),
            activation_stride_bytes: activation_base_offset.saturating_sub(base_act),
        });
    }

    let canonical_template_nodes = templates.iter().map(|t| t.ops.len()).sum();

    Ok(OutlinedTensorGraph {
        prologue_nodes,
        templates,
        layer_dispatch_table,
        epilogue_nodes,
        total_layer_nodes,
        canonical_template_nodes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor_graph::ForgeTensorDesc;

    #[test]
    fn outlines_28_identical_layers_into_single_canonical_template() {
        let mut g = ForgeTensorGraph::new();
        let mut prev = g
            .add_tensor(ForgeTensorDesc::new("embed", &[512, 256], ForgeTensorDType::Bf16, false).unwrap())
            .unwrap();
        g.tensors[prev.0 as usize].arena_offset = Some(0);

        for layer in 0..28u16 {
            let param_base = 16_777_216 + u64::from(layer) * 262_144;
            let act_base = 262_144 + u64::from(layer) * 262_144;

            let mut norm_t = ForgeTensorDesc::new("norm", &[512, 256], ForgeTensorDType::Fp8E4m3, false).unwrap();
            norm_t.arena_offset = Some(act_base);
            let norm_id = g.add_tensor(norm_t).unwrap();
            g.add_node(
                ForgeTensorOp::FusedResidualRmsNormFp8 {
                    tokens: 512,
                    hidden_dim: 256,
                    eps: 1.0e-6,
                    delta_attn_sources: 0,
                    emit_fp8: true,
                },
                &[prev],
                norm_id,
                Some(layer),
                0,
                false,
            )
            .unwrap();

            let mut w_t = ForgeTensorDesc::new("w", &[256, 256], ForgeTensorDType::Bf16, false).unwrap();
            w_t.is_parameter = true;
            w_t.arena_offset = Some(param_base);
            let w_id = g.add_tensor(w_t).unwrap();

            let mut out_t = ForgeTensorDesc::new("out", &[512, 256], ForgeTensorDType::Bf16, false).unwrap();
            out_t.arena_offset = Some(act_base + 131_072);
            let out_id = g.add_tensor(out_t).unwrap();
            g.add_node(
                ForgeTensorOp::DequantGemm {
                    m: 512,
                    n: 256,
                    k: 256,
                    trans_a: false,
                    trans_b: false,
                    epilogue_scale: 1.0,
                },
                &[norm_id, w_id],
                out_id,
                Some(layer),
                0,
                false,
            )
            .unwrap();
            prev = out_id;
        }

        let loss = g
            .add_tensor(ForgeTensorDesc::new("loss", &[1], ForgeTensorDType::F32, false).unwrap())
            .unwrap();
        g.add_node(
            ForgeTensorOp::ChunkedDualLseCrossEntropy {
                tokens: 512,
                hidden_dim: 256,
                vocab_size: 65_536,
                vocab_tile: 4_096,
                lambda_shacl: 0.25,
                z_loss_coeff: 1.0e-4,
                logit_softcap: 0.0,
            },
            &[prev],
            loss,
            None,
            0,
            false,
        )
        .unwrap();

        let outlined = outline_repeated_layers(&g).unwrap();
        assert_eq!(outlined.templates.len(), 1);
        assert_eq!(outlined.templates[0].instance_count, 28);
        assert_eq!(outlined.total_layer_nodes, 56);
        assert_eq!(outlined.canonical_template_nodes, 2);
        assert!((outlined.dedup_ratio() - 28.0).abs() < 1.0e-5);
        assert_eq!(outlined.layer_dispatch_table.len(), 28);
        assert_eq!(outlined.layer_dispatch_table[1].param_stride_bytes, 262_144);
        assert_eq!(outlined.epilogue_nodes.len(), 1);
    }
}
