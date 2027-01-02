// Copyright (c) 2026-2027 Timothy Charles Holborn — CC BY-NC-ND 4.0.

pub mod outline;
pub mod vjp_rules;

use core::fmt;
use serde::{Deserialize, Serialize};

use crate::{CoordFrame, PhysicalUnit};

pub use outline::{
    outline_repeated_layers, LayerArenaStrideEntry, OutlinedBlockTemplate, OutlinedTensorGraph,
};
pub use vjp_rules::{
    dual_lse_loss_and_grad_f64, eval_gemm_vjp_f64, synthesize_macro_vjp, CublasLtGemmBinding,
    SynthesizedVjpNode, SynthesizedVjpPlan, VjpKernelTemplate, CUBLASLT_STATIC_WORKSPACE_BYTES,
};

pub const DEFAULT_TENSOR_ARENA_ALIGN: u64 = 256;
pub const INNER_VECTOR_ROW_ALIGN: u64 = 16;
pub const P64_PAGE_ALIGN: u64 = 16_384;
pub const PORTABLE_MAX_SLM_BYTES: u32 = 49_152;
pub const DMOS_MAX_HOT_VRAM_SLOTS: u16 = 16;
pub const CARTRIDGE_SLOT_TRUNK: u16 = 0xFFFF;
pub const MAX_NODE_INPUTS: usize = 4;

pub const TAPE_FLAG_REQUIRES_GRAD: u32 = 1 << 0;
pub const TAPE_FLAG_REGISTER_CHECKPOINTED: u32 = 1 << 1;
pub const TAPE_FLAG_DUAL_LSE_SHACL_FUSED: u32 = 1 << 2;
pub const TAPE_FLAG_EMF_ENERGY_CONSERVING: u32 = 1 << 3;
pub const TAPE_FLAG_IFT_IMPLICIT_SURFACE: u32 = 1 << 4;
pub const TAPE_FLAG_DETERMINISTIC_V1_TREE: u32 = 1 << 5;
pub const TAPE_FLAG_REVOLVE_CHECKPOINT: u32 = 1 << 6;
pub const TAPE_FLAG_CUBIN_FAST_PATH: u32 = 1 << 7;
pub const TAPE_FLAG_DP_CSPRNG_NOISE: u32 = 1 << 12;
pub const TAPE_FLAG_MOE_ACT_CHECKPOINT: u32 = 1 << 13;
pub const TAPE_FLAG_HORN_MODUS_TOLLENS: u32 = 1 << 14;
pub const TAPE_FLAG_BELNAP_DUAL_ENERGY: u32 = 1 << 15;
pub const TAPE_FLAG_SPINQUANT_PREFOLDED: u32 = 1 << 19;
pub const TAPE_RESERVED_HIGH_MASK: u32 = !((1u32 << 20) - 1);

#[inline]
pub const fn align_up_u64(value: u64, align: u64) -> u64 {
    debug_assert!(align.is_power_of_two());
    let mask = align - 1;
    (value.saturating_add(mask)) & !mask
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct TensorId(pub u32);

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct NodeId(pub u32);

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ForgeTensorDType {
    F32,
    Bf16,
    F16,
    Fp8E4m3,
    Fp8E5m2,
    Mxfp8E4m3,
    Mxfp4E2m1,
    Nvfp4Razer,
    I8,
    I32,
    U32,
    Q16_16,
    Df64PairedF32,
}

impl ForgeTensorDType {
    #[inline]
    pub const fn element_bits(self) -> u32 {
        match self {
            Self::Mxfp4E2m1 | Self::Nvfp4Razer => 4,
            Self::Fp8E4m3 | Self::Fp8E5m2 | Self::Mxfp8E4m3 | Self::I8 => 8,
            Self::Bf16 | Self::F16 => 16,
            Self::F32 | Self::I32 | Self::U32 | Self::Q16_16 => 32,
            Self::Df64PairedF32 => 64,
        }
    }

    #[inline]
    pub const fn packed_bytes_for_numel(self, numel: u64) -> u64 {
        let payload = numel.saturating_mul(self.element_bits() as u64).div_ceil(8);
        match self {
            Self::Mxfp8E4m3 | Self::Mxfp4E2m1 => payload.saturating_add(numel.div_ceil(32)),
            Self::Nvfp4Razer => payload.saturating_add(numel.div_ceil(16)),
            _ => payload,
        }
    }

    #[inline]
    pub const fn is_exact_fp32_or_higher(self) -> bool {
        matches!(self, Self::F32 | Self::Df64PairedF32)
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum HornGradMode {
    ModusPonens,
    ModusTollens,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SonicRoundingMode {
    TileDownDropSecondary,
    PadUpDroplessExact,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum OptimizerKind {
    NorMuon,
    SramSoap,
    AdamW8Bit,
    Adopt8Bit,
    StiefelQrRetract,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PcGradScope {
    None,
    SinglePersonPreClip,
    PostNoiseSplitBudget,
    BatchUnclippedIllegal,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ForgeTensorDesc {
    pub id: TensorId,
    pub name: String,
    pub shape: [u32; 4],
    pub rank: u8,
    pub dtype: ForgeTensorDType,
    pub requires_grad: bool,
    pub no_grad_barrier: bool,
    pub is_parameter: bool,
    pub cartridge_slot: u16,
    pub unit: PhysicalUnit,
    pub coord_frame: Option<CoordFrame>,
    pub arena_offset: Option<u64>,
}

impl ForgeTensorDesc {
    pub fn new(name: impl Into<String>, dims: &[u32], dtype: ForgeTensorDType, requires_grad: bool) -> Result<Self, TensorGraphError> {
        if dims.is_empty() || dims.len() > 4 {
            return Err(TensorGraphError::InvalidRank(dims.len()));
        }
        let mut shape = [1u32; 4];
        for (i, &d) in dims.iter().enumerate() {
            if d == 0 {
                return Err(TensorGraphError::ZeroDimension { axis: i as u8 });
            }
            shape[i] = d;
        }
        Ok(Self {
            id: TensorId(0),
            name: name.into(),
            shape,
            rank: dims.len() as u8,
            dtype,
            requires_grad,
            no_grad_barrier: false,
            is_parameter: false,
            cartridge_slot: CARTRIDGE_SLOT_TRUNK,
            unit: PhysicalUnit::Dimensionless,
            coord_frame: None,
            arena_offset: None,
        })
    }

    #[inline]
    pub fn dims(&self) -> &[u32] {
        &self.shape[..usize::from(self.rank)]
    }

    #[inline]
    pub fn numel(&self) -> u64 {
        self.dims().iter().fold(1u64, |acc, &d| acc.saturating_mul(u64::from(d)))
    }

    pub fn raw_byte_size(&self) -> u64 {
        let r = usize::from(self.rank);
        if r == 0 {
            return 0;
        }
        let inner = u64::from(self.shape[r - 1]);
        let outer = self.shape[..r - 1].iter().fold(1u64, |acc, &d| acc.saturating_mul(u64::from(d)));
        let pitch = align_up_u64(self.dtype.packed_bytes_for_numel(inner), INNER_VECTOR_ROW_ALIGN);
        outer.saturating_mul(pitch)
    }

    #[inline]
    pub fn aligned_byte_size(&self) -> u64 {
        align_up_u64(self.raw_byte_size(), DEFAULT_TENSOR_ARENA_ALIGN)
    }

    /// ADV-18: sizes Region-4 O-LoRA saved intermediates to `[tokens, r_max_hw_profile]`.
    pub fn olora_envelope_byte_size(&self, r_max_hw_profile: u16) -> u64 {
        let pitch = align_up_u64(self.dtype.packed_bytes_for_numel(u64::from(r_max_hw_profile)), INNER_VECTOR_ROW_ALIGN);
        align_up_u64(u64::from(self.shape[0]).saturating_mul(pitch), DEFAULT_TENSOR_ARENA_ALIGN)
    }

    pub fn validate(&self) -> Result<(), TensorGraphError> {
        if self.rank == 0 || self.rank > 4 {
            return Err(TensorGraphError::InvalidRank(usize::from(self.rank)));
        }
        for (idx, &d) in self.dims().iter().enumerate() {
            if d == 0 {
                return Err(TensorGraphError::ZeroDimension { axis: idx as u8 });
            }
        }
        if self.cartridge_slot >= DMOS_MAX_HOT_VRAM_SLOTS && self.cartridge_slot != CARTRIDGE_SLOT_TRUNK {
            return Err(TensorGraphError::CartridgeSlotOutOfBounds(self.cartridge_slot));
        }
        if let Some(off) = self.arena_offset {
            if off % DEFAULT_TENSOR_ARENA_ALIGN != 0 {
                return Err(TensorGraphError::UnalignedArenaOffset { tensor: self.id, offset: off });
            }
        }
        Ok(())
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum ForgeTensorOp {
    DequantGemm { m: u32, n: u32, k: u32, trans_a: bool, trans_b: bool, epilogue_scale: f32 },
    PagedOLoRaSegGemm { tokens: u32, d_in: u32, d_out: u32, active_rank: u16, r_max_envelope: u16, cartridge_slot: u16 },
    FlashAttnVarlen { total_tokens: u32, num_heads: u16, num_kv_heads: u16, head_dim: u16, causal: bool, pre_rope_qk_rmsnorm: bool },
    ChunkedGdnWy { total_tokens: u32, num_heads: u16, head_dim: u16, chunk_size: u16 },
    DroplessMoeGemm { total_tokens: u32, hidden_dim: u32, inter_dim: u32, num_experts: u16, top_k: u8, tile_m: u16, rounding: SonicRoundingMode },
    ChunkedDualLseCrossEntropy { tokens: u32, hidden_dim: u32, vocab_size: u32, vocab_tile: u32, lambda_shacl: f32, z_loss_coeff: f32, logit_softcap: f32 },
    ForgeLogLogicHorn { clause_count: u32, arity: u8, tau_soft_godel: f32, mode: HornGradMode, belnap_dual: bool },
    ImplicitSdfIft { ray_count: u32, max_steps: u8, cone_pixel_angle_rad: f32, grazing_clamp_eps: f32 },
    RevolveWaveStep { grid_dim: [u32; 3], total_steps: u32, checkpoint_slots: u16 },
    FusedResidualRmsNormFp8 { tokens: u32, hidden_dim: u32, eps: f32, delta_attn_sources: u8, emit_fp8: bool },
    DpClipAndNoise { clip_norm_c: f32, noise_sigma: f32, min_distinct_persons: u32, in_place_overwrite: bool },
    OptimizerEpilogue { kind: OptimizerKind, cautious_mask: bool, pcgrad_scope: PcGradScope, amo_ns_steps: u8 },
}

impl ForgeTensorOp {
    pub const fn semantic_opcode(&self) -> u32 {
        match self {
            Self::DequantGemm { .. } => 0x0101,
            Self::PagedOLoRaSegGemm { .. } => 0x0102,
            Self::FlashAttnVarlen { .. } => 0x0103,
            Self::ChunkedGdnWy { .. } => 0x0104,
            Self::DroplessMoeGemm { .. } => 0x0105,
            Self::ChunkedDualLseCrossEntropy { .. } => 0x0106,
            Self::ForgeLogLogicHorn { .. } => 0x0107,
            Self::ImplicitSdfIft { .. } => 0x0108,
            Self::RevolveWaveStep { .. } => 0x0109,
            Self::FusedResidualRmsNormFp8 { .. } => 0x010A,
            Self::DpClipAndNoise { .. } => 0x010B,
            Self::OptimizerEpilogue { .. } => 0x010C,
        }
    }

    pub fn estimated_flops(&self) -> u64 {
        match *self {
            Self::DequantGemm { m, n, k, .. } => 2u64 * u64::from(m) * u64::from(n) * u64::from(k),
            Self::PagedOLoRaSegGemm { tokens, d_in, d_out, active_rank, .. } => {
                2u64 * u64::from(tokens) * u64::from(active_rank) * u64::from(d_in + d_out)
            }
            Self::FlashAttnVarlen { total_tokens, num_heads, head_dim, causal, .. } => {
                let full = 4u64 * u64::from(total_tokens) * u64::from(total_tokens) * u64::from(num_heads) * u64::from(head_dim);
                if causal { full / 2 } else { full }
            }
            Self::ChunkedGdnWy { total_tokens, num_heads, head_dim, chunk_size } => {
                let (t, h, d, c) = (u64::from(total_tokens), u64::from(num_heads), u64::from(head_dim), u64::from(chunk_size.max(1)));
                4u64 * t * h * d * d + 2u64 * t * h * d * c
            }
            Self::DroplessMoeGemm { total_tokens, hidden_dim, inter_dim, top_k, .. } => {
                6u64 * u64::from(total_tokens) * u64::from(top_k) * u64::from(hidden_dim) * u64::from(inter_dim)
            }
            Self::ChunkedDualLseCrossEntropy { tokens, hidden_dim, vocab_size, .. } => {
                u64::from(tokens) * u64::from(vocab_size) * (2u64 * u64::from(hidden_dim) + 8)
            }
            Self::ForgeLogLogicHorn { clause_count, arity, .. } => 12u64 * u64::from(clause_count) * u64::from(arity.max(1)),
            Self::ImplicitSdfIft { ray_count, max_steps, .. } => 48u64 * u64::from(ray_count) * u64::from(max_steps.max(1)),
            Self::RevolveWaveStep { grid_dim, total_steps, .. } => {
                36u64 * u64::from(grid_dim[0]) * u64::from(grid_dim[1]) * u64::from(grid_dim[2]) * u64::from(total_steps)
            }
            Self::FusedResidualRmsNormFp8 { tokens, hidden_dim, delta_attn_sources, .. } => {
                u64::from(tokens) * u64::from(hidden_dim) * (6u64 + 2u64 * u64::from(delta_attn_sources))
            }
            Self::DpClipAndNoise { min_distinct_persons, .. } => 16u64 * u64::from(min_distinct_persons.max(1)),
            Self::OptimizerEpilogue { amo_ns_steps, .. } => 32u64 * u64::from(amo_ns_steps.max(1)),
        }
    }

    pub const fn static_slm_bytes(&self) -> u32 {
        match *self {
            Self::DequantGemm { .. } | Self::DroplessMoeGemm { .. } | Self::ChunkedGdnWy { .. } => 32_768,
            Self::FlashAttnVarlen { .. } => 49_152,
            Self::ChunkedDualLseCrossEntropy { vocab_tile, .. } => (vocab_tile / 8) + 4_096,
            Self::PagedOLoRaSegGemm { .. } => 16_384,
            Self::FusedResidualRmsNormFp8 { .. } => 4_096,
            _ => 2_048,
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ForgeMacroNode {
    pub id: NodeId,
    pub op: ForgeTensorOp,
    pub input_slots: [TensorId; MAX_NODE_INPUTS],
    pub input_count: u8,
    pub output: TensorId,
    pub layer_group: Option<u16>,
    pub op_flags: u32,
    pub no_grad: bool,
    pub output_scale_factor: f32,
}

impl ForgeMacroNode {
    #[inline]
    pub fn inputs(&self) -> &[TensorId] {
        &self.input_slots[..usize::from(self.input_count)]
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TensorGraphError {
    InvalidRank(usize),
    ZeroDimension { axis: u8 },
    TooManyNodeInputs(usize),
    UnknownTensor(TensorId),
    CartridgeSlotOutOfBounds(u16),
    UnalignedArenaOffset { tensor: TensorId, offset: u64 },
    ReservedHighFlagsSet { node: NodeId, flags: u32 },
    SlmBudgetExceeded { node: NodeId, required: u32, limit: u32 },
    InvalidOLoRaRankEnvelope { node: NodeId, active_rank: u16, r_max_envelope: u16 },
    IftStepCeilingExceeded { node: NodeId, max_steps: u8 },
}

impl fmt::Display for TensorGraphError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for TensorGraphError {}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ForgeTensorGraph {
    pub tensors: Vec<ForgeTensorDesc>,
    pub nodes: Vec<ForgeMacroNode>,
    pub loss_outputs: Vec<TensorId>,
}

impl ForgeTensorGraph {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_tensor(&mut self, mut desc: ForgeTensorDesc) -> Result<TensorId, TensorGraphError> {
        let id = TensorId(self.tensors.len() as u32);
        desc.id = id;
        desc.validate()?;
        self.tensors.push(desc);
        Ok(id)
    }

    pub fn add_node(
        &mut self,
        op: ForgeTensorOp,
        inputs: &[TensorId],
        output: TensorId,
        layer_group: Option<u16>,
        op_flags: u32,
        no_grad: bool,
    ) -> Result<NodeId, TensorGraphError> {
        if inputs.len() > MAX_NODE_INPUTS {
            return Err(TensorGraphError::TooManyNodeInputs(inputs.len()));
        }
        let mut input_slots = [TensorId(0); MAX_NODE_INPUTS];
        for (i, &tid) in inputs.iter().enumerate() {
            if (tid.0 as usize) >= self.tensors.len() {
                return Err(TensorGraphError::UnknownTensor(tid));
            }
            input_slots[i] = tid;
        }
        if (output.0 as usize) >= self.tensors.len() {
            return Err(TensorGraphError::UnknownTensor(output));
        }
        let id = NodeId(self.nodes.len() as u32);
        if (op_flags & TAPE_RESERVED_HIGH_MASK) != 0 {
            return Err(TensorGraphError::ReservedHighFlagsSet { node: id, flags: op_flags });
        }
        if let ForgeTensorOp::PagedOLoRaSegGemm { active_rank, r_max_envelope, cartridge_slot, .. } = op {
            if cartridge_slot >= DMOS_MAX_HOT_VRAM_SLOTS {
                return Err(TensorGraphError::CartridgeSlotOutOfBounds(cartridge_slot));
            }
            if active_rank == 0 || active_rank > r_max_envelope {
                return Err(TensorGraphError::InvalidOLoRaRankEnvelope { node: id, active_rank, r_max_envelope });
            }
        }
        if let ForgeTensorOp::ImplicitSdfIft { max_steps, .. } = op {
            if max_steps == 0 || max_steps > 31 {
                return Err(TensorGraphError::IftStepCeilingExceeded { node: id, max_steps });
            }
        }
        self.nodes.push(ForgeMacroNode {
            id, op, input_slots, input_count: inputs.len() as u8, output, layer_group, op_flags, no_grad, output_scale_factor: 1.0,
        });
        Ok(id)
    }

    pub fn mark_loss(&mut self, tid: TensorId) -> Result<(), TensorGraphError> {
        if (tid.0 as usize) >= self.tensors.len() {
            return Err(TensorGraphError::UnknownTensor(tid));
        }
        if !self.loss_outputs.contains(&tid) {
            self.loss_outputs.push(tid);
        }
        Ok(())
    }

    #[inline]
    pub fn tensor(&self, id: TensorId) -> &ForgeTensorDesc {
        &self.tensors[id.0 as usize]
    }

    pub fn validate_alignments_and_slm(&self, hw_slm_bytes: u32) -> Result<(), TensorGraphError> {
        for t in &self.tensors {
            t.validate()?;
        }
        let slm_cap = hw_slm_bytes.min(PORTABLE_MAX_SLM_BYTES);
        for node in &self.nodes {
            let req = node.op.static_slm_bytes();
            if req > slm_cap {
                return Err(TensorGraphError::SlmBudgetExceeded { node: node.id, required: req, limit: slm_cap });
            }
        }
        Ok(())
    }
}
