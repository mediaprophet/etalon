// Copyright (c) 2026 Timothy Charles Holborn. Licensed under CC BY-NC-ND 4.0 during active development, transitioning to finite-recoupment commercial licensing (https://github.com/mediaprophet/license — free for natural persons; preserving moral and material interests under UDHR Art. 27(2) and ICESCR Art. 15(1)(c)).

//! Multi-host P64 operator compatibility, Matryoshka LoD slicing, ViT handoff ABI,
//! canonical `InstanceState64`/`ActiveCue64` ABI mirrors, and Q16.16 O-LoRA evaluation.

#![forbid(unsafe_code)]

use core::mem::{align_of, offset_of, size_of};

pub const MAX_GRAPH_OPS: usize = 16;
pub const Q16_ONE: i32 = 1 << 16;
pub const ETALON_VIT_HANDOFF_MAGIC: u32 = 0x4556_4831;
pub const ETALON_VIT_HANDOFF_VERSION: u16 = 1;

/// Canonical `EtalonToVitHandoff.format` discriminants.
pub const VIT_FORMAT_RGBA8_UNORM: u8 = 1;
pub const VIT_FORMAT_RGB8_PACKED: u8 = 2;
pub const VIT_FORMAT_R16_FLOAT: u8 = 3;
/// Mask of currently defined `EtalonToVitHandoff.flags` bits (unknown bits are rejected).
pub const VIT_HANDOFF_KNOWN_FLAGS_MASK: u8 = 0;

/// Canonical `InstanceState64` / `ActiveCue64` ABI size and alignment constants (matching `qualia-p64-runtime`).
pub const INSTANCE_STATE_64_BYTES: usize = 64;
pub const INSTANCE_STATE_64_ALIGN: usize = 64;
pub const ACTIVE_CUE_64_BYTES: usize = 64;
pub const ACTIVE_CUE_64_ALIGN: usize = 64;

/// 64-byte cache-line-aligned per-individual ethology state mirror matching `qualia_p64_runtime::InstanceState64`.
#[repr(C, align(64))]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct InstanceState64 {
    pub entity_nquin_id: u64,
    pub kinematic_regime: u16,
    pub active_lod_tier: u8,
    pub state_flags: u8,
    pub vigilance_arousal_f16: [u16; 4],
    pub physiological_state_f16: [u16; 6],
    pub recurrent_digest: [u8; 32],
}

impl InstanceState64 {
    pub const ZERO: Self = Self {
        entity_nquin_id: 0, kinematic_regime: 0, active_lod_tier: 0, state_flags: 0,
        vigilance_arousal_f16: [0; 4], physiological_state_f16: [0; 6], recurrent_digest: [0; 32],
    };
}

impl Default for InstanceState64 {
    fn default() -> Self { Self::ZERO }
}

const _: () = {
    assert!(size_of::<InstanceState64>() == INSTANCE_STATE_64_BYTES);
    assert!(align_of::<InstanceState64>() == INSTANCE_STATE_64_ALIGN);
    assert!(offset_of!(InstanceState64, entity_nquin_id) == 0);
    assert!(offset_of!(InstanceState64, kinematic_regime) == 8);
    assert!(offset_of!(InstanceState64, active_lod_tier) == 10);
    assert!(offset_of!(InstanceState64, state_flags) == 11);
    assert!(offset_of!(InstanceState64, vigilance_arousal_f16) == 12);
    assert!(offset_of!(InstanceState64, physiological_state_f16) == 20);
    assert!(offset_of!(InstanceState64, recurrent_digest) == 32);
};

/// 64-byte cache-line-aligned async ethology cue mirror matching `qualia_p64_runtime::ActiveCue64`.
#[repr(C, align(64))]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ActiveCue64 {
    pub source_entity_id: u64,
    pub valid_horizon_ms: u32,
    pub target_posture_id: u16,
    pub cue_flags: u16,
    pub acoustic_call_uri_hash: u64,
    pub locomotion_vector_q16: [i32; 4],
    pub reserved: [u8; 24],
}

impl ActiveCue64 {
    pub const ZERO: Self = Self {
        source_entity_id: 0, valid_horizon_ms: 0, target_posture_id: 0, cue_flags: 0,
        acoustic_call_uri_hash: 0, locomotion_vector_q16: [0; 4], reserved: [0; 24],
    };
}

impl Default for ActiveCue64 {
    fn default() -> Self { Self::ZERO }
}

const _: () = {
    assert!(size_of::<ActiveCue64>() == ACTIVE_CUE_64_BYTES);
    assert!(align_of::<ActiveCue64>() == ACTIVE_CUE_64_ALIGN);
    assert!(offset_of!(ActiveCue64, source_entity_id) == 0);
    assert!(offset_of!(ActiveCue64, valid_horizon_ms) == 8);
    assert!(offset_of!(ActiveCue64, target_posture_id) == 12);
    assert!(offset_of!(ActiveCue64, cue_flags) == 14);
    assert!(offset_of!(ActiveCue64, acoustic_call_uri_hash) == 16);
    assert!(offset_of!(ActiveCue64, locomotion_vector_q16) == 24);
    assert!(offset_of!(ActiveCue64, reserved) == 40);
};

#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum HostFamilyArch {
    Qwen4HybridGdnMoe = 1,
    Gemma4UnifiedMoe = 2,
    Qwen35CompactVlm = 3,
    QualiaMicroP64 = 4,
}

impl HostFamilyArch {
    #[inline]
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v { 1 => Some(Self::Qwen4HybridGdnMoe), 2 => Some(Self::Gemma4UnifiedMoe), 3 => Some(Self::Qwen35CompactVlm), 4 => Some(Self::QualiaMicroP64), _ => None }
    }
    #[inline] pub const fn as_u8(self) -> u8 { self as u8 }
}

#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum P64ExecutionModality { HostLoRaStack = 1, StandaloneOntology = 2, BehaviouralMicroModel = 3 }

impl P64ExecutionModality {
    #[inline]
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v { 1 => Some(Self::HostLoRaStack), 2 => Some(Self::StandaloneOntology), 3 => Some(Self::BehaviouralMicroModel), _ => None }
    }
    #[inline] pub const fn as_u8(self) -> u8 { self as u8 }
}

#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum P64PrimitiveOp {
    Gqa = 1, GatedDeltaNet = 2, SwiGluDense = 3, SwiGluMoe = 4, RmsNorm = 5,
    RopeNope = 6, MtpDraftHead = 7, VisionPatchProj = 8, AudioMelProj = 9,
}

impl P64PrimitiveOp {
    #[inline]
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            1 => Some(Self::Gqa), 2 => Some(Self::GatedDeltaNet), 3 => Some(Self::SwiGluDense),
            4 => Some(Self::SwiGluMoe), 5 => Some(Self::RmsNorm), 6 => Some(Self::RopeNope),
            7 => Some(Self::MtpDraftHead), 8 => Some(Self::VisionPatchProj), 9 => Some(Self::AudioMelProj),
            _ => None,
        }
    }
    #[inline] pub const fn as_u8(self) -> u8 { self as u8 }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum P64KernelError {
    EmptyOperatorGraph, TooManyOps, UnknownPrimitiveOp(u8),
    IncompatibleOpForArch { arch: HostFamilyArch, op: P64PrimitiveOp },
    IncompatibleModalityForArch { arch: HostFamilyArch, modality: P64ExecutionModality },
    InvalidGraphDimension, InvalidLodTier(u8), NonMonotonicLodOffsets, EmptyPayload,
    InvalidHandoffHeader, InvalidHandoffFormat(u8), InvalidHandoffFlags(u8),
    InvalidHandoffGeometry, HandoffOverflow, InvalidHandoffNormalization,
    DimensionMismatch, NegativeTolerance, ArithmeticOverflow,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct P64OperatorGraph {
    pub arch: HostFamilyArch,
    pub modality: P64ExecutionModality,
    pub hidden_dim: u32,
    pub layer_count: u16,
    pub op_count: u8,
    pub ops: [u8; MAX_GRAPH_OPS],
}

impl P64OperatorGraph {
    pub const fn new(arch: HostFamilyArch, modality: P64ExecutionModality, hidden_dim: u32, layer_count: u16) -> Self {
        Self { arch, modality, hidden_dim, layer_count, op_count: 0, ops: [0; MAX_GRAPH_OPS] }
    }

    pub const fn from_ops(
        arch: HostFamilyArch, modality: P64ExecutionModality, hidden_dim: u32, layer_count: u16, src: &[P64PrimitiveOp],
    ) -> Result<Self, P64KernelError> {
        if src.len() > MAX_GRAPH_OPS { return Err(P64KernelError::TooManyOps); }
        let mut graph = Self::new(arch, modality, hidden_dim, layer_count);
        let mut i = 0;
        while i < src.len() { graph.ops[i] = src[i].as_u8(); i += 1; }
        graph.op_count = src.len() as u8;
        Ok(graph)
    }

    pub fn push_op(&mut self, op: P64PrimitiveOp) -> Result<(), P64KernelError> {
        let idx = self.op_count as usize;
        if idx >= MAX_GRAPH_OPS { return Err(P64KernelError::TooManyOps); }
        self.ops[idx] = op.as_u8();
        self.op_count += 1;
        Ok(())
    }
}

#[inline]
pub const fn op_allowed_on_arch(arch: HostFamilyArch, op: P64PrimitiveOp) -> bool {
    use P64PrimitiveOp::*;
    match arch {
        HostFamilyArch::Qwen4HybridGdnMoe => matches!(op, Gqa | GatedDeltaNet | SwiGluDense | SwiGluMoe | RmsNorm | RopeNope | MtpDraftHead | VisionPatchProj),
        HostFamilyArch::Gemma4UnifiedMoe => matches!(op, Gqa | SwiGluDense | SwiGluMoe | RmsNorm | RopeNope | VisionPatchProj | AudioMelProj),
        HostFamilyArch::Qwen35CompactVlm => matches!(op, Gqa | GatedDeltaNet | SwiGluDense | RmsNorm | RopeNope | MtpDraftHead | VisionPatchProj),
        HostFamilyArch::QualiaMicroP64 => matches!(op, Gqa | GatedDeltaNet | SwiGluDense | RmsNorm | RopeNope | MtpDraftHead),
    }
}

pub const fn validate_operator_graph(graph: &P64OperatorGraph) -> Result<(), P64KernelError> {
    if graph.hidden_dim == 0 || graph.layer_count == 0 { return Err(P64KernelError::InvalidGraphDimension); }
    if graph.op_count == 0 { return Err(P64KernelError::EmptyOperatorGraph); }
    if (graph.op_count as usize) > MAX_GRAPH_OPS { return Err(P64KernelError::TooManyOps); }
    if matches!(graph.arch, HostFamilyArch::QualiaMicroP64) && matches!(graph.modality, P64ExecutionModality::HostLoRaStack) {
        return Err(P64KernelError::IncompatibleModalityForArch { arch: graph.arch, modality: graph.modality });
    }
    let mut i = 0usize;
    while i < graph.op_count as usize {
        let raw = graph.ops[i];
        let op = match P64PrimitiveOp::from_u8(raw) { Some(op) => op, None => return Err(P64KernelError::UnknownPrimitiveOp(raw)) };
        if !op_allowed_on_arch(graph.arch, op) {
            return Err(P64KernelError::IncompatibleOpForArch { arch: graph.arch, op });
        }
        i += 1;
    }
    Ok(())
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct MatryoshkaSlice { pub tier: u8, pub prefix_start: u64, pub prefix_end: u64, pub delta_start: u64, pub delta_end: u64 }

/// Slices monotonic `LoD 3..0` offsets `[end_lod3, end_lod2, end_lod1, end_lod0]` for `tier` (`0..=3`).
/// Rejects `lod_offsets[0] == 0` (including `[0, 0, 0, 0]`).
pub const fn slice_matryoshka_lod(lod_offsets: &[u64; 4], tier: u8, total_len: u64) -> Result<MatryoshkaSlice, P64KernelError> {
    if total_len == 0 { return Err(P64KernelError::EmptyPayload); }
    if tier > 3 { return Err(P64KernelError::InvalidLodTier(tier)); }
    if lod_offsets[0] == 0
        || !(lod_offsets[0] <= lod_offsets[1]
            && lod_offsets[1] <= lod_offsets[2]
            && lod_offsets[2] <= lod_offsets[3]
            && lod_offsets[3] <= total_len)
    {
        return Err(P64KernelError::NonMonotonicLodOffsets);
    }
    let idx = (3 - tier) as usize;
    let prefix_end = lod_offsets[idx];
    let delta_start = if idx == 0 { 0 } else { lod_offsets[idx - 1] };
    Ok(MatryoshkaSlice { tier, prefix_start: 0, prefix_end, delta_start, delta_end: prefix_end })
}

/// Zero-copy Etalon-to-ViT perceptual patch descriptor (72 bytes, align 8, Q16.16 normalization).
#[repr(C, align(8))]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct EtalonToVitHandoff {
    pub magic: u32,
    pub version: u16,
    pub format: u8,
    pub flags: u8,
    pub buffer_offset: u64,
    pub buffer_len: u64,
    pub width_px: u32,
    pub height_px: u32,
    pub patch_size_px: u16,
    pub channel_count: u16,
    pub frame_index: u32,
    pub norm_mean_q16: [i32; 4],
    pub norm_inv_std_q16: [i32; 4],
}

const _: () = {
    assert!(size_of::<EtalonToVitHandoff>() == 72);
    assert!(align_of::<EtalonToVitHandoff>() == 8);
    assert!(offset_of!(EtalonToVitHandoff, magic) == 0);
    assert!(offset_of!(EtalonToVitHandoff, version) == 4);
    assert!(offset_of!(EtalonToVitHandoff, format) == 6);
    assert!(offset_of!(EtalonToVitHandoff, flags) == 7);
    assert!(offset_of!(EtalonToVitHandoff, buffer_offset) == 8);
    assert!(offset_of!(EtalonToVitHandoff, buffer_len) == 16);
    assert!(offset_of!(EtalonToVitHandoff, width_px) == 24);
    assert!(offset_of!(EtalonToVitHandoff, height_px) == 28);
    assert!(offset_of!(EtalonToVitHandoff, patch_size_px) == 32);
    assert!(offset_of!(EtalonToVitHandoff, channel_count) == 34);
    assert!(offset_of!(EtalonToVitHandoff, frame_index) == 36);
    assert!(offset_of!(EtalonToVitHandoff, norm_mean_q16) == 40);
    assert!(offset_of!(EtalonToVitHandoff, norm_inv_std_q16) == 56);
};

impl EtalonToVitHandoff {
    pub const fn validate(&self) -> Result<(), P64KernelError> {
        if self.magic != ETALON_VIT_HANDOFF_MAGIC || self.version != ETALON_VIT_HANDOFF_VERSION {
            return Err(P64KernelError::InvalidHandoffHeader);
        }
        if (self.flags & !VIT_HANDOFF_KNOWN_FLAGS_MASK) != 0 {
            return Err(P64KernelError::InvalidHandoffFlags(self.flags));
        }
        let (expected_channels, bytes_per_channel): (u16, u64) = match self.format {
            VIT_FORMAT_RGBA8_UNORM => (4, 1),
            VIT_FORMAT_RGB8_PACKED => (3, 1),
            VIT_FORMAT_R16_FLOAT => (1, 2),
            other => return Err(P64KernelError::InvalidHandoffFormat(other)),
        };
        if self.width_px == 0 || self.height_px == 0 || self.patch_size_px == 0 || self.channel_count != expected_channels {
            return Err(P64KernelError::InvalidHandoffGeometry);
        }
        let patch = self.patch_size_px as u32;
        if self.width_px % patch != 0 || self.height_px % patch != 0 { return Err(P64KernelError::InvalidHandoffGeometry); }
        let mut c = 0usize;
        while c < self.channel_count as usize {
            if self.norm_inv_std_q16[c] <= 0 { return Err(P64KernelError::InvalidHandoffNormalization); }
            c += 1;
        }
        let px_count = match (self.width_px as u64).checked_mul(self.height_px as u64) {
            Some(v) => v,
            None => return Err(P64KernelError::HandoffOverflow),
        };
        let total_channels = match px_count.checked_mul(self.channel_count as u64) {
            Some(v) => v,
            None => return Err(P64KernelError::HandoffOverflow),
        };
        let required = match total_channels.checked_mul(bytes_per_channel) {
            Some(v) => v,
            None => return Err(P64KernelError::HandoffOverflow),
        };
        if self.buffer_offset.checked_add(self.buffer_len).is_none() { return Err(P64KernelError::HandoffOverflow); }
        if self.buffer_len < required { return Err(P64KernelError::InvalidHandoffGeometry); }
        Ok(())
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct LeafContribution<'a> { pub alpha_q16: i32, pub delta_q16: &'a [i32] }

#[inline] pub const fn q16_mul_i64(a_q16: i32, b_q16: i32) -> i64 { ((a_q16 as i64) * (b_q16 as i64)) >> 16 }

#[inline]
const fn clamp_i64_to_i32(value: i64) -> i32 {
    if value > i32::MAX as i64 { i32::MAX } else if value < i32::MIN as i64 { i32::MIN } else { value as i32 }
}

/// Evaluates `y = w_host_x + trunk + alpha_pillar * pillar + sum_k alpha_k * leaf_k` in Q16.16 fixed-point.
pub fn eval_stacked_olora_q16(
    w_host_x_q16: &[i32], trunk_q16: &[i32], alpha_pillar_q16: i32, pillar_q16: &[i32],
    leaves: &[LeafContribution<'_>], out_q16: &mut [i32],
) -> Result<(), P64KernelError> {
    let n = w_host_x_q16.len();
    if trunk_q16.len() != n || pillar_q16.len() != n || out_q16.len() != n || leaves.iter().any(|l| l.delta_q16.len() != n) {
        return Err(P64KernelError::DimensionMismatch);
    }
    for i in 0..n {
        let mut acc = (w_host_x_q16[i] as i64).saturating_add(trunk_q16[i] as i64).saturating_add(q16_mul_i64(alpha_pillar_q16, pillar_q16[i]));
        for leaf in leaves { acc = acc.saturating_add(q16_mul_i64(leaf.alpha_q16, leaf.delta_q16[i])); }
        out_q16[i] = clamp_i64_to_i32(acc);
    }
    Ok(())
}

/// Validates full `k x d` basis row-set pairwise orthogonality (`|<r_i, r_j>| <= eps_q16` for `i != j`)
/// AND strictly non-zero row norms (`<r_i, r_i> > 0`) using checked Q16.16 integer math.
pub fn check_lora_orthogonality(
    basis_rows_q16: &[i32],
    k_rows: usize,
    d_cols: usize,
    eps_q16: i32,
) -> Result<bool, P64KernelError> {
    if k_rows == 0 || d_cols == 0 {
        return Err(P64KernelError::DimensionMismatch);
    }
    let expected = k_rows.checked_mul(d_cols).ok_or(P64KernelError::DimensionMismatch)?;
    if basis_rows_q16.len() != expected {
        return Err(P64KernelError::DimensionMismatch);
    }
    if eps_q16 < 0 {
        return Err(P64KernelError::NegativeTolerance);
    }
    let tol_q32 = (eps_q16 as u128) << 16;
    for i in 0..k_rows {
        let ri = &basis_rows_q16[i * d_cols..(i + 1) * d_cols];
        let mut norm_sq: i128 = 0;
        for &x in ri {
            let prod = (x as i128).checked_mul(x as i128).ok_or(P64KernelError::ArithmeticOverflow)?;
            norm_sq = norm_sq.checked_add(prod).ok_or(P64KernelError::ArithmeticOverflow)?;
        }
        if norm_sq <= 0 {
            return Ok(false);
        }
        for j in (i + 1)..k_rows {
            let rj = &basis_rows_q16[j * d_cols..(j + 1) * d_cols];
            let mut dot_q32: i128 = 0;
            for (&x, &y) in ri.iter().zip(rj.iter()) {
                let prod = (x as i128).checked_mul(y as i128).ok_or(P64KernelError::ArithmeticOverflow)?;
                dot_q32 = dot_q32.checked_add(prod).ok_or(P64KernelError::ArithmeticOverflow)?;
            }
            if dot_q32.abs_diff(0) > tol_q32 {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

#[path = "p64_multi_host_wgsl.rs"]
pub(crate) mod p64_multi_host_wgsl;

#[path = "p64_multi_host_kernels.rs"]
pub mod kernels;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_all_four_host_families_and_canonical_abi_mirrors() {
        assert_eq!((size_of::<InstanceState64>(), align_of::<InstanceState64>()), (64, 64));
        assert_eq!((size_of::<ActiveCue64>(), align_of::<ActiveCue64>()), (64, 64));
        assert_eq!(InstanceState64::default(), InstanceState64::ZERO);
        assert_eq!(ActiveCue64::default(), ActiveCue64::ZERO);

        let qwen4 = P64OperatorGraph::from_ops(HostFamilyArch::Qwen4HybridGdnMoe, P64ExecutionModality::HostLoRaStack, 2048, 32, &[P64PrimitiveOp::GatedDeltaNet, P64PrimitiveOp::SwiGluMoe, P64PrimitiveOp::MtpDraftHead, P64PrimitiveOp::RmsNorm, P64PrimitiveOp::VisionPatchProj]).unwrap();
        let gemma4 = P64OperatorGraph::from_ops(HostFamilyArch::Gemma4UnifiedMoe, P64ExecutionModality::HostLoRaStack, 2048, 28, &[P64PrimitiveOp::Gqa, P64PrimitiveOp::SwiGluMoe, P64PrimitiveOp::VisionPatchProj, P64PrimitiveOp::AudioMelProj]).unwrap();
        let qwen35 = P64OperatorGraph::from_ops(HostFamilyArch::Qwen35CompactVlm, P64ExecutionModality::HostLoRaStack, 1024, 24, &[P64PrimitiveOp::GatedDeltaNet, P64PrimitiveOp::SwiGluDense, P64PrimitiveOp::VisionPatchProj]).unwrap();
        let micro = P64OperatorGraph::from_ops(HostFamilyArch::QualiaMicroP64, P64ExecutionModality::BehaviouralMicroModel, 256, 6, &[P64PrimitiveOp::GatedDeltaNet, P64PrimitiveOp::MtpDraftHead, P64PrimitiveOp::RopeNope]).unwrap();
        for g in [&qwen4, &gemma4, &qwen35, &micro] { assert_eq!(validate_operator_graph(g), Ok(())); }

        let empty = P64OperatorGraph::new(HostFamilyArch::Qwen4HybridGdnMoe, P64ExecutionModality::StandaloneOntology, 512, 8);
        assert_eq!(validate_operator_graph(&empty), Err(P64KernelError::EmptyOperatorGraph));
        let bad_gemma = P64OperatorGraph::from_ops(HostFamilyArch::Gemma4UnifiedMoe, P64ExecutionModality::HostLoRaStack, 1024, 8, &[P64PrimitiveOp::GatedDeltaNet]).unwrap();
        assert_eq!(validate_operator_graph(&bad_gemma), Err(P64KernelError::IncompatibleOpForArch { arch: HostFamilyArch::Gemma4UnifiedMoe, op: P64PrimitiveOp::GatedDeltaNet }));
        let bad_micro_mod = P64OperatorGraph::from_ops(HostFamilyArch::QualiaMicroP64, P64ExecutionModality::HostLoRaStack, 256, 4, &[P64PrimitiveOp::Gqa]).unwrap();
        assert_eq!(validate_operator_graph(&bad_micro_mod), Err(P64KernelError::IncompatibleModalityForArch { arch: HostFamilyArch::QualiaMicroP64, modality: P64ExecutionModality::HostLoRaStack }));
    }

    #[test]
    fn matryoshka_slice_checks_monotonic_bounds() {
        let offsets = [100, 400, 1_200, 4_000];
        let s3 = slice_matryoshka_lod(&offsets, 3, 4_000).unwrap();
        let s0 = slice_matryoshka_lod(&offsets, 0, 4_000).unwrap();
        assert_eq!((s3.prefix_start, s3.prefix_end, s3.delta_start, s3.delta_end), (0, 100, 0, 100));
        assert_eq!((s0.prefix_start, s0.prefix_end, s0.delta_start, s0.delta_end), (0, 4_000, 1_200, 4_000));
        assert_eq!(slice_matryoshka_lod(&[400, 100, 1_200, 4_000], 2, 4_000), Err(P64KernelError::NonMonotonicLodOffsets));
        assert_eq!(slice_matryoshka_lod(&offsets, 4, 4_000), Err(P64KernelError::InvalidLodTier(4)));
        assert_eq!(slice_matryoshka_lod(&offsets, 1, 2_000), Err(P64KernelError::NonMonotonicLodOffsets));
        assert_eq!(slice_matryoshka_lod(&[0, 0, 0, 0], 0, 4_000), Err(P64KernelError::NonMonotonicLodOffsets));
        assert_eq!(slice_matryoshka_lod(&[0, 400, 1_200, 4_000], 3, 4_000), Err(P64KernelError::NonMonotonicLodOffsets));
    }

    #[test]
    fn vit_handoff_validates_formats_flags_geometry_and_layout() {
        let h = EtalonToVitHandoff {
            magic: ETALON_VIT_HANDOFF_MAGIC, version: ETALON_VIT_HANDOFF_VERSION, format: VIT_FORMAT_RGB8_PACKED, flags: 0,
            buffer_offset: 0, buffer_len: 224 * 224 * 3, width_px: 224, height_px: 224,
            patch_size_px: 14, channel_count: 3, frame_index: 7,
            norm_mean_q16: [Q16_ONE / 2; 4], norm_inv_std_q16: [Q16_ONE * 2; 4],
        };
        assert_eq!(h.validate(), Ok(()));
        assert_eq!(EtalonToVitHandoff { format: VIT_FORMAT_RGBA8_UNORM, channel_count: 4, buffer_len: 224 * 224 * 4, ..h }.validate(), Ok(()));
        assert_eq!(EtalonToVitHandoff { format: VIT_FORMAT_R16_FLOAT, channel_count: 1, buffer_len: 224 * 224 * 2, ..h }.validate(), Ok(()));
        assert_eq!(EtalonToVitHandoff { format: VIT_FORMAT_R16_FLOAT, channel_count: 1, buffer_len: 224 * 224, ..h }.validate(), Err(P64KernelError::InvalidHandoffGeometry));
        assert_eq!(EtalonToVitHandoff { format: 99, ..h }.validate(), Err(P64KernelError::InvalidHandoffFormat(99)));
        assert_eq!(EtalonToVitHandoff { format: VIT_FORMAT_RGBA8_UNORM, channel_count: 3, ..h }.validate(), Err(P64KernelError::InvalidHandoffGeometry));
        assert_eq!(EtalonToVitHandoff { flags: 0x01, ..h }.validate(), Err(P64KernelError::InvalidHandoffFlags(0x01)));
        assert_eq!(EtalonToVitHandoff { patch_size_px: 15, ..h }.validate(), Err(P64KernelError::InvalidHandoffGeometry));
        assert_eq!(EtalonToVitHandoff { norm_inv_std_q16: [Q16_ONE, 0, Q16_ONE, Q16_ONE], ..h }.validate(), Err(P64KernelError::InvalidHandoffNormalization));
        assert_eq!(EtalonToVitHandoff { norm_inv_std_q16: [Q16_ONE, Q16_ONE, Q16_ONE, 0], ..h }.validate(), Ok(()));
        let big = u32::MAX & !0xFu32;
        assert_eq!(EtalonToVitHandoff { format: VIT_FORMAT_RGBA8_UNORM, width_px: big, height_px: big, patch_size_px: 16, channel_count: 4, buffer_len: u64::MAX, ..h }.validate(), Err(P64KernelError::HandoffOverflow));
        assert_eq!(EtalonToVitHandoff { buffer_offset: u64::MAX, ..h }.validate(), Err(P64KernelError::HandoffOverflow));
    }

    #[test]
    fn olora_stack_and_orthogonality_fixed_point() {
        let leaves = [
            LeafContribution { alpha_q16: Q16_ONE / 4, delta_q16: &[Q16_ONE * 2, 0] },
            LeafContribution { alpha_q16: Q16_ONE / 2, delta_q16: &[0, -Q16_ONE] },
        ];
        let mut out = [0i32; 2];
        eval_stacked_olora_q16(&[Q16_ONE, -Q16_ONE], &[Q16_ONE / 2, Q16_ONE / 4], Q16_ONE / 2, &[Q16_ONE, Q16_ONE * 2], &leaves, &mut out).unwrap();
        assert_eq!(out, [163_840, -16_384]);
        assert_eq!(check_lora_orthogonality(&[Q16_ONE, Q16_ONE, Q16_ONE, -Q16_ONE], 2, 2, 0), Ok(true));
        assert_eq!(check_lora_orthogonality(&[Q16_ONE, 0, 0, 0, Q16_ONE, 0, 0, 0, Q16_ONE], 3, 3, 0), Ok(true));
        assert_eq!(check_lora_orthogonality(&[Q16_ONE, 0, 1_024, 0], 2, 2, 1_024), Ok(true));
        assert_eq!(check_lora_orthogonality(&[Q16_ONE, 0, 1_024, 0], 2, 2, 1_023), Ok(false));
        assert_eq!(check_lora_orthogonality(&[Q16_ONE, 0, 0, 0], 2, 2, 1_024), Ok(false));
        assert_eq!(check_lora_orthogonality(&[0, 0], 1, 2, 0), Ok(false));
        assert_eq!(check_lora_orthogonality(&[Q16_ONE], 2, 2, 0), Err(P64KernelError::DimensionMismatch));
        assert_eq!(check_lora_orthogonality(&[Q16_ONE], 1, 1, -1), Err(P64KernelError::NegativeTolerance));
    }
}
