//! Copyright (c) 2026-2027 Timothy Charles Holborn. CC BY-NC-ND 4.0.
//! `VK_NV_cooperative_vector` inline NTC / micro-MLP forward & backward descriptor planner,
//! `{1024..16384}` `G1` varlen specialization-constant emitter, and `M <= 4` GEMV fallback (`D19-08`, `D19-36`).

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::anvil_profile::AnvilCapabilityProfile;
use crate::emit::coopmat::{should_use_coopmat, CoopMatShape};

pub const G1_VARLEN_BUCKETS: [u32; 5] = [1024, 2048, 4096, 8192, 16384];
pub const COOPVEC_MATRIX_ALIGN_BYTES: u32 = 64;
pub const COOPVEC_VECTOR_ALIGN_BYTES: u32 = 16;
pub const COOPVEC_ARENA_ALIGN_BYTES: u32 = 256;
pub const MAX_COOPVEC_DIM: u32 = 256;

#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum G1VarlenBucket { B1024 = 0, B2048 = 1, B4096 = 2, B8192 = 3, B16384 = 4 }

impl G1VarlenBucket {
    pub const fn tokens(self) -> u32 { G1_VARLEN_BUCKETS[self as usize] }
    pub const fn bucket_id(self) -> u8 { self as u8 }
    pub const fn select_for_tokens(token_count: u32) -> Result<Self, CoopVecError> {
        if token_count == 0 || token_count > 16384 {
            return Err(CoopVecError::TokenCountOutOfRange { token_count });
        }
        if token_count <= 1024 { Ok(Self::B1024) }
        else if token_count <= 2048 { Ok(Self::B2048) }
        else if token_count <= 4096 { Ok(Self::B4096) }
        else if token_count <= 8192 { Ok(Self::B8192) }
        else { Ok(Self::B16384) }
    }
}

#[repr(u32)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CoopVecMatrixLayout { RowMajor = 0, ColumnMajor = 1, InferencingOptimal = 2, TrainingOptimal = 3 }

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CoopVecComponentType { F16, BF16, F32, Fp8E4M3, Fp8E5M2, I8, I32 }

impl CoopVecComponentType {
    pub const fn elem_bytes(self) -> u32 {
        match self { Self::Fp8E4M3 | Self::Fp8E5M2 | Self::I8 => 1, Self::F16 | Self::BF16 => 2, Self::F32 | Self::I32 => 4 }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CoopVecActivation { Identity, Relu, Silu, Tanh, ClampUnit }

impl CoopVecActivation {
    fn eval_f64(self, x: f64) -> (f64, f64) {
        match self {
            Self::Identity => (x, 1.0),
            Self::Relu => if x > 0.0 { (x, 1.0) } else { (0.0, 0.0) },
            Self::Silu => {
                let s = 1.0 / (1.0 + (-x).exp());
                (x * s, s * (1.0 + x * (1.0 - s)))
            }
            Self::Tanh => {
                let t = x.tanh();
                (t, 1.0 - t * t)
            }
            Self::ClampUnit => {
                if x < -1.0 { (-1.0, 0.0) } else if x > 1.0 { (1.0, 0.0) } else { (x, 1.0) }
            }
        }
    }

    const fn wgsl_fwd_bwd(self) -> (&'static str, &'static str) {
        match self {
            Self::Identity => ("z", "1.0"),
            Self::Relu => ("max(z, 0.0)", "select(0.0, 1.0, (z > 0.0))"),
            Self::Silu => (
                "(z / (1.0 + exp(-z)))",
                "((1.0 / (1.0 + exp(-z))) * (1.0 + z * (1.0 - (1.0 / (1.0 + exp(-z))))))",
            ),
            Self::Tanh => ("tanh(z)", "(1.0 - tanh(z) * tanh(z))"),
            Self::ClampUnit => ("clamp(z, -1.0, 1.0)", "select(0.0, 1.0, (z >= -1.0 && z <= 1.0))"),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CoopVecLayerSpec {
    pub in_dim: u32,
    pub out_dim: u32,
    pub weight_type: CoopVecComponentType,
    pub accum_type: CoopVecComponentType,
    pub layout: CoopVecMatrixLayout,
    pub activation: CoopVecActivation,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CoopVecPlannedLayer {
    pub spec: CoopVecLayerSpec,
    pub weight_offset_bytes: u32,
    pub weight_size_bytes: u32,
    pub bias_offset_bytes: u32,
    pub bias_size_bytes: u32,
    pub grad_weight_offset_bytes: Option<u32>,
    pub grad_bias_offset_bytes: Option<u32>,
    pub supports_bwd_transpose: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CoopVecNetworkPlan {
    pub layers: Vec<CoopVecPlannedLayer>,
    pub requires_backward: bool,
    pub param_slab_bytes_aligned_256: u32,
    pub grad_slab_bytes_aligned_256: u32,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CoopVecExecutionRoute {
    VkNvCooperativeVector,
    SubgroupGemvFallback,
    TiledCoopMat,
}

#[derive(Error, Debug, Clone, PartialEq, Eq)]
pub enum CoopVecError {
    #[error("coopvec network must contain at least 1 layer")]
    EmptyNetwork,
    #[error("invalid layer {layer} dimensions {in_dim}->{out_dim} (max {MAX_COOPVEC_DIM}) or chain mismatch")]
    InvalidLayerDimensions { layer: usize, in_dim: u32, out_dim: u32 },
    #[error("InferencingOptimal layout on layer {layer} forbids backward transpose and outer-product accumulation")]
    InferencingLayoutForbidsBackward { layer: usize },
    #[error("G1 token count {token_count} outside supported range 1..=16384")]
    TokenCountOutOfRange { token_count: u32 },
    #[error("WGSL/SPIR-V lowering error: {0}")]
    Lowering(String),
}

#[inline]
const fn align_up(v: u32, a: u32) -> u32 {
    let r = v % a;
    if r == 0 { v } else { v.saturating_add(a - r) }
}

pub fn plan_coopvec_network(
    specs: &[CoopVecLayerSpec],
    requires_backward: bool,
) -> Result<CoopVecNetworkPlan, CoopVecError> {
    if specs.is_empty() {
        return Err(CoopVecError::EmptyNetwork);
    }
    let (mut p_cursor, mut g_cursor) = (0u32, 0u32);
    let mut layers = Vec::with_capacity(specs.len());
    for (idx, sp) in specs.iter().enumerate() {
        if sp.in_dim == 0
            || sp.out_dim == 0
            || sp.in_dim > MAX_COOPVEC_DIM
            || sp.out_dim > MAX_COOPVEC_DIM
            || (idx > 0 && sp.in_dim != specs[idx - 1].out_dim)
        {
            return Err(CoopVecError::InvalidLayerDimensions {
                layer: idx,
                in_dim: sp.in_dim,
                out_dim: sp.out_dim,
            });
        }
        if requires_backward && sp.layout == CoopVecMatrixLayout::InferencingOptimal {
            return Err(CoopVecError::InferencingLayoutForbidsBackward { layer: idx });
        }
        let w_off = align_up(p_cursor, COOPVEC_MATRIX_ALIGN_BYTES);
        let w_bytes = sp.in_dim * sp.out_dim * sp.weight_type.elem_bytes();
        let b_off = align_up(w_off.saturating_add(w_bytes), COOPVEC_VECTOR_ALIGN_BYTES);
        let b_bytes = sp.out_dim * sp.accum_type.elem_bytes();
        p_cursor = b_off.saturating_add(b_bytes);

        let (gw_off, gb_off) = if requires_backward {
            let gwo = align_up(g_cursor, COOPVEC_MATRIX_ALIGN_BYTES);
            let gw_bytes = sp.in_dim * sp.out_dim * 4;
            let gbo = align_up(gwo.saturating_add(gw_bytes), COOPVEC_VECTOR_ALIGN_BYTES);
            let gb_bytes = sp.out_dim * 4;
            g_cursor = gbo.saturating_add(gb_bytes);
            (Some(gwo), Some(gbo))
        } else {
            (None, None)
        };
        layers.push(CoopVecPlannedLayer {
            spec: sp.clone(),
            weight_offset_bytes: w_off,
            weight_size_bytes: w_bytes,
            bias_offset_bytes: b_off,
            bias_size_bytes: b_bytes,
            grad_weight_offset_bytes: gw_off,
            grad_bias_offset_bytes: gb_off,
            supports_bwd_transpose: sp.layout != CoopVecMatrixLayout::InferencingOptimal,
        });
    }
    Ok(CoopVecNetworkPlan {
        layers,
        requires_backward,
        param_slab_bytes_aligned_256: align_up(p_cursor, COOPVEC_ARENA_ALIGN_BYTES),
        grad_slab_bytes_aligned_256: align_up(g_cursor, COOPVEC_ARENA_ALIGN_BYTES),
    })
}

pub fn plan_cue_micro_mlp_64(hidden_dim: u32, requires_backward: bool) -> Result<CoopVecNetworkPlan, CoopVecError> {
    let layout = if requires_backward {
        CoopVecMatrixLayout::TrainingOptimal
    } else {
        CoopVecMatrixLayout::InferencingOptimal
    };
    plan_coopvec_network(
        &[
            CoopVecLayerSpec {
                in_dim: 64, out_dim: hidden_dim, weight_type: CoopVecComponentType::F16,
                accum_type: CoopVecComponentType::F32, layout, activation: CoopVecActivation::Silu,
            },
            CoopVecLayerSpec {
                in_dim: hidden_dim, out_dim: 64, weight_type: CoopVecComponentType::F16,
                accum_type: CoopVecComponentType::F32, layout, activation: CoopVecActivation::Tanh,
            },
        ],
        requires_backward,
    )
}

pub fn select_coopvec_execution_route(
    batch_m: u32,
    has_vk_nv_coopvec: bool,
    plan: &CoopVecNetworkPlan,
    profile: &AnvilCapabilityProfile,
) -> CoopVecExecutionRoute {
    if has_vk_nv_coopvec {
        return CoopVecExecutionRoute::VkNvCooperativeVector;
    }
    if batch_m <= 4 {
        return CoopVecExecutionRoute::SubgroupGemvFallback;
    }
    let all_tc_aligned = profile.has_coopmat
        && plan.layers.iter().all(|l| {
            let sh = CoopMatShape::f16_16x16x16(batch_m, l.spec.out_dim, l.spec.in_dim);
            should_use_coopmat(&sh)
        });
    if all_tc_aligned {
        CoopVecExecutionRoute::TiledCoopMat
    } else {
        CoopVecExecutionRoute::SubgroupGemvFallback
    }
}

pub const SPEC_ID_G1_BUCKET_TOKENS: u16 = 100;
pub const SPEC_ID_COOPVEC_BATCH_M: u16 = 101;
pub const SPEC_ID_COOPVEC_USE_GEMV_FALLBACK: u16 = 102;

pub fn build_g1_specialization_overrides(
    bucket: G1VarlenBucket,
    batch_m: u32,
    route: CoopVecExecutionRoute,
) -> BTreeMap<String, f64> {
    let mut map = BTreeMap::new();
    map.insert(SPEC_ID_G1_BUCKET_TOKENS.to_string(), bucket.tokens() as f64);
    map.insert(SPEC_ID_COOPVEC_BATCH_M.to_string(), batch_m.max(1) as f64);
    map.insert(
        SPEC_ID_COOPVEC_USE_GEMV_FALLBACK.to_string(),
        if route == CoopVecExecutionRoute::SubgroupGemvFallback || batch_m <= 4 { 1.0 } else { 0.0 },
    );
    map
}

pub fn emit_coopvec_single_layer_wgsl(layer: &CoopVecLayerSpec) -> Result<String, CoopVecError> {
    if layer.in_dim == 0 || layer.out_dim == 0 || layer.in_dim > MAX_COOPVEC_DIM || layer.out_dim > MAX_COOPVEC_DIM {
        return Err(CoopVecError::InvalidLayerDimensions { layer: 0, in_dim: layer.in_dim, out_dim: layer.out_dim });
    }
    let (in_d, out_d) = (layer.in_dim, layer.out_dim);
    let (act_fwd, act_bwd) = layer.activation.wgsl_fwd_bwd();
    let wgsl = format!(
        "@id(100) override G1_BUCKET_TOKENS: u32 = 1024u;\n\
         @id(101) override COOPVEC_BATCH_M: u32 = 1u;\n\
         @id(102) override COOPVEC_USE_GEMV_FALLBACK: bool = true;\n\
         @group(0) @binding(0) var<storage, read> x_in: array<f32>;\n\
         @group(0) @binding(1) var<storage, read> weights: array<f32>;\n\
         @group(0) @binding(2) var<storage, read> bias: array<f32>;\n\
         @group(0) @binding(3) var<storage, read_write> y_out: array<f32>;\n\
         @group(0) @binding(4) var<storage, read> dy_in: array<f32>;\n\
         @group(0) @binding(5) var<storage, read_write> dx_out: array<f32>;\n\
         fn eval_act_fwd(z: f32) -> f32 {{ return {act_fwd}; }}\n\
         fn eval_act_bwd(z: f32) -> f32 {{ return {act_bwd}; }}\n\
         @compute @workgroup_size(64, 1, 1)\n\
         fn cs_coopvec_fwd(@builtin(global_invocation_id) gid: vec3<u32>) {{\n\
           let active_tokens: u32 = min(COOPVEC_BATCH_M, G1_BUCKET_TOKENS);\n\
           let t: u32 = gid.x;\n\
           if (t >= active_tokens) {{ return; }}\n\
           let x_base: u32 = t * {in_d}u;\n\
           let y_base: u32 = t * {out_d}u;\n\
           let gemv_scale: f32 = select(1.0, 1.0, COOPVEC_USE_GEMV_FALLBACK);\n\
           for (var o: u32 = 0u; o < {out_d}u; o = o + 1u) {{\n\
             var acc: f32 = bias[o];\n\
             let w_row: u32 = o * {in_d}u;\n\
             for (var i: u32 = 0u; i < {in_d}u; i = i + 1u) {{\n\
               acc = fma(weights[w_row + i], x_in[x_base + i], acc);\n\
             }}\n\
             y_out[y_base + o] = eval_act_fwd(acc * gemv_scale);\n\
           }}\n\
         }}\n\
         @compute @workgroup_size(64, 1, 1)\n\
         fn cs_coopvec_bwd_dx(@builtin(global_invocation_id) gid: vec3<u32>) {{\n\
           let active_tokens: u32 = min(COOPVEC_BATCH_M, G1_BUCKET_TOKENS);\n\
           let t: u32 = gid.x;\n\
           if (t >= active_tokens) {{ return; }}\n\
           let x_base: u32 = t * {in_d}u;\n\
           let y_base: u32 = t * {out_d}u;\n\
           var dpre: array<f32, {out_d}>;\n\
           for (var o: u32 = 0u; o < {out_d}u; o = o + 1u) {{\n\
             var z: f32 = bias[o];\n\
             let w_row: u32 = o * {in_d}u;\n\
             for (var i: u32 = 0u; i < {in_d}u; i = i + 1u) {{\n\
               z = fma(weights[w_row + i], x_in[x_base + i], z);\n\
             }}\n\
             dpre[o] = dy_in[y_base + o] * eval_act_bwd(z);\n\
           }}\n\
           for (var i: u32 = 0u; i < {in_d}u; i = i + 1u) {{\n\
             var gx: f32 = 0.0;\n\
             for (var o: u32 = 0u; o < {out_d}u; o = o + 1u) {{\n\
               gx = fma(weights[o * {in_d}u + i], dpre[o], gx);\n\
             }}\n\
             dx_out[x_base + i] = gx;\n\
           }}\n\
         }}\n"
    );
    #[cfg(feature = "prism-validate")]
    {
        let module = prism::front::wgsl::parse_str(&wgsl)
            .map_err(|e| CoopVecError::Lowering(e.emit_to_string(&wgsl)))?;
        prism::valid::Validator::new(prism::valid::ValidationFlags::all(), prism::valid::Capabilities::empty())
            .validate(&module)
            .map_err(|e| CoopVecError::Lowering(e.to_string()))?;
    }
    Ok(wgsl)
}

#[cfg(all(feature = "prism-validate", not(target_arch = "wasm32")))]
pub fn specialize_all_g1_buckets_spirv(
    wgsl_source: &str,
    batch_m: u32,
    route: CoopVecExecutionRoute,
) -> Result<[(G1VarlenBucket, Vec<u32>); 5], CoopVecError> {
    let module = prism::front::wgsl::parse_str(wgsl_source)
        .map_err(|e| CoopVecError::Lowering(e.emit_to_string(wgsl_source)))?;
    let info = prism::valid::Validator::new(prism::valid::ValidationFlags::all(), prism::valid::Capabilities::empty())
        .validate(&module)
        .map_err(|e| CoopVecError::Lowering(e.to_string()))?;
    let buckets = [
        G1VarlenBucket::B1024,
        G1VarlenBucket::B2048,
        G1VarlenBucket::B4096,
        G1VarlenBucket::B8192,
        G1VarlenBucket::B16384,
    ];
    let mut out: Vec<(G1VarlenBucket, Vec<u32>)> = Vec::with_capacity(5);
    for b in buckets {
        let ov: hashbrown::HashMap<String, f64> = build_g1_specialization_overrides(b, batch_m, route).into_iter().collect();
        let (spv_mod, spv_info) = prism::back::pipeline_constants::process_overrides(&module, &info, None, &ov)
            .map_err(|e| CoopVecError::Lowering(e.to_string()))?;
        let words = prism::back::spv::write_vec(&spv_mod, &spv_info, &prism::back::spv::Options::default(), None)
            .map_err(|e| CoopVecError::Lowering(e.to_string()))?;
        out.push((b, words));
    }
    out.try_into().map_err(|_| CoopVecError::Lowering("bucket array conversion".into()))
}

pub fn eval_single_layer_fwd_bwd_cpu(
    layer: &CoopVecLayerSpec,
    x: &[f64],
    w: &[f64],
    b: &[f64],
    dy: &[f64],
) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let (in_d, out_d) = (layer.in_dim as usize, layer.out_dim as usize);
    let (mut y, mut dpre) = (vec![0.0; out_d], vec![0.0; out_d]);
    for o in 0..out_d {
        let mut z = b[o];
        for i in 0..in_d {
            z += w[o * in_d + i] * x[i];
        }
        let (f, df) = layer.activation.eval_f64(z);
        y[o] = f;
        dpre[o] = dy[o] * df;
    }
    let (mut dx, mut dw) = (vec![0.0; in_d], vec![0.0; out_d * in_d]);
    for o in 0..out_d {
        for i in 0..in_d {
            dx[i] += w[o * in_d + i] * dpre[o];
            dw[o * in_d + i] = dpre[o] * x[i];
        }
    }
    (y, dx, dw, dpre)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plans_coopvec_cue_mlp_routes_m_le_4_to_gemv_and_specializes_all_5_g1_buckets() {
        let train_plan = plan_cue_micro_mlp_64(32, true).unwrap();
        assert_eq!(train_plan.param_slab_bytes_aligned_256 % 256, 0);
        assert_eq!(train_plan.grad_slab_bytes_aligned_256 % 256, 0);
        assert!(train_plan.layers.iter().all(|l| l.weight_offset_bytes % 64 == 0 && l.bias_offset_bytes % 16 == 0));

        let bad_inf = CoopVecLayerSpec {
            in_dim: 16, out_dim: 16, weight_type: CoopVecComponentType::F16,
            accum_type: CoopVecComponentType::F32, layout: CoopVecMatrixLayout::InferencingOptimal,
            activation: CoopVecActivation::Silu,
        };
        assert!(matches!(plan_coopvec_network(&[bad_inf], true), Err(CoopVecError::InferencingLayoutForbidsBackward { .. })));

        let rdna = AnvilCapabilityProfile::rdna_class();
        for m in 1..=4 {
            assert_eq!(select_coopvec_execution_route(m, false, &train_plan, &rdna), CoopVecExecutionRoute::SubgroupGemvFallback);
        }
        assert_eq!(select_coopvec_execution_route(1, true, &train_plan, &rdna), CoopVecExecutionRoute::VkNvCooperativeVector);
        assert_eq!(select_coopvec_execution_route(16, false, &train_plan, &rdna), CoopVecExecutionRoute::TiledCoopMat);

        assert_eq!(G1VarlenBucket::select_for_tokens(512).unwrap(), G1VarlenBucket::B1024);
        assert_eq!(G1VarlenBucket::select_for_tokens(4096).unwrap(), G1VarlenBucket::B4096);
        assert_eq!(G1VarlenBucket::select_for_tokens(12000).unwrap(), G1VarlenBucket::B16384);
        assert!(G1VarlenBucket::select_for_tokens(16385).is_err());

        let spec = CoopVecLayerSpec {
            in_dim: 4, out_dim: 3, weight_type: CoopVecComponentType::F16,
            accum_type: CoopVecComponentType::F32, layout: CoopVecMatrixLayout::TrainingOptimal,
            activation: CoopVecActivation::Silu,
        };
        let wgsl = emit_coopvec_single_layer_wgsl(&spec).unwrap();
        #[cfg(all(feature = "prism-validate", not(target_arch = "wasm32")))]
        {
            let spv_all = specialize_all_g1_buckets_spirv(&wgsl, 2, CoopVecExecutionRoute::SubgroupGemvFallback).unwrap();
            assert_eq!(spv_all.len(), 5);
            assert_ne!(spv_all[0].1, spv_all[4].1);
        }

        let x = [0.4, -0.3, 0.7, 0.2];
        let w = [0.2, -0.5, 0.3, 0.1, -0.4, 0.6, 0.25, -0.15, 0.35, 0.1, -0.2, 0.45];
        let b = [0.05, -0.1, 0.15];
        let dy = [0.8, -0.5, 1.1];
        let (_, dx, dw, db) = eval_single_layer_fwd_bwd_cpu(&spec, &x, &w, &b, &dy);
        let h = 1.0e-6;
        for i in 0..4 {
            let (mut xp, mut xm) = (x, x);
            xp[i] += h; xm[i] -= h;
            let lp: f64 = eval_single_layer_fwd_bwd_cpu(&spec, &xp, &w, &b, &dy).0.iter().zip(&dy).map(|(u, v)| u * v).sum();
            let lm: f64 = eval_single_layer_fwd_bwd_cpu(&spec, &xm, &w, &b, &dy).0.iter().zip(&dy).map(|(u, v)| u * v).sum();
            assert!((dx[i] - (lp - lm) / (2.0 * h)).abs() <= 1.0e-8);
        }
        assert!(dw.iter().chain(&db).all(|v| v.is_finite()));
    }
}
