// Copyright (c) 2026 Timothy Charles Holborn. Licensed under CC BY-NC-ND 4.0 during active development, transitioning to finite-recoupment commercial licensing (https://github.com/mediaprophet/license — free for natural persons; preserving moral and material interests under UDHR Art. 27(2) and ICESCR Art. 15(1)(c)).

//! Multi-host P64 operator compatibility, Matryoshka LoD slicing, ViT handoff ABI, and Q16.16 O-LoRA evaluation.

#![forbid(unsafe_code)]

pub const MAX_GRAPH_OPS: usize = 16;
pub const Q16_ONE: i32 = 1 << 16;
pub const ETALON_VIT_HANDOFF_MAGIC: u32 = 0x4556_4831;
pub const ETALON_VIT_HANDOFF_VERSION: u16 = 1;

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
    InvalidHandoffHeader, InvalidHandoffGeometry, HandoffOverflow, InvalidHandoffNormalization,
    DimensionMismatch, NegativeTolerance,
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
        HostFamilyArch::Qwen4HybridGdnMoe => matches!(op, Gqa | GatedDeltaNet | SwiGluDense | SwiGluMoe | RmsNorm | RopeNope | MtpDraftHead),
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
pub const fn slice_matryoshka_lod(lod_offsets: &[u64; 4], tier: u8, total_len: u64) -> Result<MatryoshkaSlice, P64KernelError> {
    if total_len == 0 { return Err(P64KernelError::EmptyPayload); }
    if tier > 3 { return Err(P64KernelError::InvalidLodTier(tier)); }
    if !(lod_offsets[0] <= lod_offsets[1] && lod_offsets[1] <= lod_offsets[2] && lod_offsets[2] <= lod_offsets[3] && lod_offsets[3] <= total_len) {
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
    assert!(core::mem::size_of::<EtalonToVitHandoff>() == 72);
    assert!(core::mem::align_of::<EtalonToVitHandoff>() == 8);
    assert!(core::mem::offset_of!(EtalonToVitHandoff, magic) == 0);
    assert!(core::mem::offset_of!(EtalonToVitHandoff, version) == 4);
    assert!(core::mem::offset_of!(EtalonToVitHandoff, format) == 6);
    assert!(core::mem::offset_of!(EtalonToVitHandoff, flags) == 7);
    assert!(core::mem::offset_of!(EtalonToVitHandoff, buffer_offset) == 8);
    assert!(core::mem::offset_of!(EtalonToVitHandoff, buffer_len) == 16);
    assert!(core::mem::offset_of!(EtalonToVitHandoff, width_px) == 24);
    assert!(core::mem::offset_of!(EtalonToVitHandoff, height_px) == 28);
    assert!(core::mem::offset_of!(EtalonToVitHandoff, patch_size_px) == 32);
    assert!(core::mem::offset_of!(EtalonToVitHandoff, channel_count) == 34);
    assert!(core::mem::offset_of!(EtalonToVitHandoff, frame_index) == 36);
    assert!(core::mem::offset_of!(EtalonToVitHandoff, norm_mean_q16) == 40);
    assert!(core::mem::offset_of!(EtalonToVitHandoff, norm_inv_std_q16) == 56);
};

impl EtalonToVitHandoff {
    pub const fn validate(&self) -> Result<(), P64KernelError> {
        if self.magic != ETALON_VIT_HANDOFF_MAGIC || self.version != ETALON_VIT_HANDOFF_VERSION {
            return Err(P64KernelError::InvalidHandoffHeader);
        }
        if self.width_px == 0 || self.height_px == 0 || self.patch_size_px == 0 || self.channel_count == 0 || self.channel_count > 4 {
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
        let required = match px_count.checked_mul(self.channel_count as u64) {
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

/// Checks `|<a_i, a_j>| <= eps_q16` using exact Q16.16 integer accumulation.
pub fn check_lora_orthogonality(a_i_q16: &[i32], a_j_q16: &[i32], eps_q16: i32) -> Result<bool, P64KernelError> {
    if a_i_q16.is_empty() || a_i_q16.len() != a_j_q16.len() { return Err(P64KernelError::DimensionMismatch); }
    if eps_q16 < 0 { return Err(P64KernelError::NegativeTolerance); }
    let mut acc: i128 = 0;
    for (&x, &y) in a_i_q16.iter().zip(a_j_q16.iter()) { acc = acc.saturating_add((x as i128) * (y as i128)); }
    Ok(acc.unsigned_abs() <= ((eps_q16 as u128) << 16))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_all_four_host_families_and_rejects_bad_combos() {
        let qwen4 = P64OperatorGraph::from_ops(HostFamilyArch::Qwen4HybridGdnMoe, P64ExecutionModality::HostLoRaStack, 2048, 32, &[P64PrimitiveOp::GatedDeltaNet, P64PrimitiveOp::SwiGluMoe, P64PrimitiveOp::MtpDraftHead, P64PrimitiveOp::RmsNorm]).unwrap();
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
    }

    #[test]
    fn vit_handoff_validates_geometry_and_layout() {
        let h = EtalonToVitHandoff {
            magic: ETALON_VIT_HANDOFF_MAGIC, version: ETALON_VIT_HANDOFF_VERSION, format: 1, flags: 0,
            buffer_offset: 0, buffer_len: 224 * 224 * 3, width_px: 224, height_px: 224,
            patch_size_px: 14, channel_count: 3, frame_index: 7,
            norm_mean_q16: [Q16_ONE / 2; 4], norm_inv_std_q16: [Q16_ONE * 2; 4],
        };
        assert_eq!(h.validate(), Ok(()));
        assert_eq!(EtalonToVitHandoff { patch_size_px: 15, ..h }.validate(), Err(P64KernelError::InvalidHandoffGeometry));
        assert_eq!(EtalonToVitHandoff { width_px: 225, ..h }.validate(), Err(P64KernelError::InvalidHandoffGeometry));
        assert_eq!(EtalonToVitHandoff { height_px: 225, ..h }.validate(), Err(P64KernelError::InvalidHandoffGeometry));
        assert_eq!(EtalonToVitHandoff { norm_inv_std_q16: [Q16_ONE, 0, Q16_ONE, Q16_ONE], ..h }.validate(), Err(P64KernelError::InvalidHandoffNormalization));
        assert_eq!(EtalonToVitHandoff { norm_inv_std_q16: [-1, Q16_ONE, Q16_ONE, Q16_ONE], ..h }.validate(), Err(P64KernelError::InvalidHandoffNormalization));
        assert_eq!(EtalonToVitHandoff { norm_inv_std_q16: [Q16_ONE, Q16_ONE, Q16_ONE, 0], ..h }.validate(), Ok(()));
        let big = u32::MAX & !0xFu32;
        assert_eq!(EtalonToVitHandoff { width_px: big, height_px: big, patch_size_px: 16, channel_count: 4, buffer_len: u64::MAX, ..h }.validate(), Err(P64KernelError::HandoffOverflow));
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
        assert_eq!(check_lora_orthogonality(&[Q16_ONE, Q16_ONE], &[Q16_ONE, -Q16_ONE], 0), Ok(true));
        assert_eq!(check_lora_orthogonality(&[Q16_ONE, 0], &[1_024, 0], 1_024), Ok(true));
        assert_eq!(check_lora_orthogonality(&[Q16_ONE, 0], &[1_024, 0], 1_023), Ok(false));
        assert_eq!(check_lora_orthogonality(&[Q16_ONE], &[Q16_ONE], -1), Err(P64KernelError::NegativeTolerance));
    }
}
