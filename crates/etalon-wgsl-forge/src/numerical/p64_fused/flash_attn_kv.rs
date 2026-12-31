//! Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.
//! SLM-tiled FlashAttention KV-cache gather WGSL emitter with online softmax and CPU oracle.

use crate::anvil_profile::AnvilCapabilityProfile;
use crate::numerical::ForgeError;

use super::{
    estimate_telemetry, validate_p64_wgsl, SubgroupMatrixDescriptor, SynthesizedP64Kernel,
};

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct FlashAttnKvConfig {
    pub num_heads: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub seq_len: u32,
    pub tile_kv: u32,
    pub causal: bool,
}

impl FlashAttnKvConfig {
    pub fn validate(&self) -> Result<(), ForgeError> {
        if self.num_heads == 0 || self.num_kv_heads == 0 || self.head_dim == 0 || self.seq_len == 0
        {
            return Err(ForgeError::InvalidSchedule(
                "flash attention dimensions must be non-zero".into(),
            ));
        }
        if !self.num_heads.is_multiple_of(self.num_kv_heads) {
            return Err(ForgeError::InvalidSchedule(
                "num_heads must be divisible by num_kv_heads".into(),
            ));
        }
        if self.head_dim > 256 || self.tile_kv == 0 {
            return Err(ForgeError::InvalidSchedule(
                "head_dim must be <= 256 and tile_kv must be non-zero".into(),
            ));
        }
        Ok(())
    }

    fn effective_tile_kv(&self, profile: &AnvilCapabilityProfile) -> Result<u32, ForgeError> {
        let elem_bytes = if profile.has_f16 { 2u32 } else { 4u32 };
        let wg_size = if profile.subgroup_width >= 32 { 64u32 } else { 32u32 };
        let fixed_bytes = self.head_dim * elem_bytes + wg_size * 4;
        if fixed_bytes >= profile.slm_bytes {
            return Err(ForgeError::InvalidSchedule(
                "flash attention head_dim exceeds SLM budget".into(),
            ));
        }
        let max_tile = ((profile.slm_bytes - fixed_bytes) / (self.head_dim * elem_bytes * 2)).max(1);
        Ok(self.tile_kv.min(max_tile).min(64))
    }
}

pub fn emit_flash_attn_kv(
    config: &FlashAttnKvConfig,
    profile: &AnvilCapabilityProfile,
) -> Result<SynthesizedP64Kernel, ForgeError> {
    config.validate()?;
    if !profile.is_valid() {
        return Err(ForgeError::InvalidSchedule(
            "invalid AnvilCapabilityProfile".into(),
        ));
    }
    let use_f16 = profile.has_f16;
    let use_subgroups = use_f16 && profile.subgroup_width >= 16;
    let wg_size = if profile.subgroup_width >= 32 { 64u32 } else { 32u32 };
    let tile_kv = config.effective_tile_kv(profile)?;
    let head_dim = config.head_dim;
    let elem_bytes = if use_f16 { 2u32 } else { 4u32 };
    let kv_elems = tile_kv * head_dim;
    let d_per_thread = head_dim.div_ceil(wg_size);
    let slm_bytes_used = (kv_elems * 2 + head_dim) * elem_bytes + wg_size * 4;
    if slm_bytes_used > profile.slm_bytes {
        return Err(ForgeError::InvalidSchedule(
            "flash attention SLM usage exceeds profile limit".into(),
        ));
    }

    let mut header = String::new();
    if use_f16 {
        header.push_str("enable f16;\n");
    }
    if use_subgroups {
        header.push_str("enable subgroups;\n");
    }
    let scalar_ty = if use_f16 { "f16" } else { "f32" };
    let cast_in = |expr: &str| {
        if use_f16 {
            format!("f16({expr})")
        } else {
            expr.to_string()
        }
    };
    let cast_out = |expr: &str| {
        if use_f16 {
            format!("f32({expr})")
        } else {
            expr.to_string()
        }
    };
    let reduce_score = if use_subgroups {
        r#"            let sg_sum = subgroupAdd(partial);
            score_red[tid] = sg_sum;
            workgroupBarrier();
            var score: f32 = 0.0;
            for (var s: u32 = 0u; s < WG_SIZE; s = s + sg_size) {
                score = score + score_red[s];
            }
            score = subgroupBroadcast(score, 0u) * params.scale;"#
    } else {
        r#"            score_red[tid] = partial;
            workgroupBarrier();
            var stride: u32 = WG_SIZE >> 1u;
            while (stride > 0u) {
                if (tid < stride) {
                    score_red[tid] = score_red[tid] + score_red[tid + stride];
                }
                workgroupBarrier();
                stride = stride >> 1u;
            }
            let score = score_red[0] * params.scale;"#
    };
    let sg_builtin = if use_subgroups {
        ",\n    @builtin(subgroup_size) sg_size: u32,"
    } else {
        ","
    };
    let q_store = cast_in("q_buf[q_base + d]");
    let k_store = cast_in("k_cache[kv_base + idx]");
    let v_store = cast_in("v_cache[kv_base + idx]");
    let q_zero = cast_in("0.0");
    let q_val = cast_out("q_tile[d]");
    let k_val = cast_out("k_tile[j * HEAD_DIM + d]");
    let v_val = cast_out("v_tile[j * HEAD_DIM + d]");

    let wgsl_source = format!(
        r#"{header}struct FlashAttnParams {{
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    seq_len: u32,
    scale: f32,
    causal: u32,
    _pad0: u32,
    _pad1: u32,
}}

@group(0) @binding(0) var<uniform> params: FlashAttnParams;
@group(0) @binding(1) var<storage, read> q_buf: array<f32>;
@group(0) @binding(2) var<storage, read> k_cache: array<f32>;
@group(0) @binding(3) var<storage, read> v_cache: array<f32>;
@group(0) @binding(4) var<storage, read_write> out_buf: array<f32>;

const WG_SIZE: u32 = {wg_size}u;
const HEAD_DIM: u32 = {head_dim}u;
const TILE_KV: u32 = {tile_kv}u;
const KV_ELEMS: u32 = {kv_elems}u;
const D_PER_THREAD: u32 = {d_per_thread}u;

var<workgroup> q_tile: array<{scalar_ty}, HEAD_DIM>;
var<workgroup> k_tile: array<{scalar_ty}, KV_ELEMS>;
var<workgroup> v_tile: array<{scalar_ty}, KV_ELEMS>;
var<workgroup> score_red: array<f32, WG_SIZE>;

@compute @workgroup_size({wg_size})
fn flash_attn_kv_gather(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>{sg_builtin}
) {{
    let head = wid.x;
    if (head >= params.num_heads) {{
        return;
    }}
    let tid = lid.x;
    let heads_per_kv = params.num_heads / params.num_kv_heads;
    let kv_head = head / heads_per_kv;
    let q_base = head * HEAD_DIM;
    let kv_head_base = kv_head * params.seq_len * HEAD_DIM;
    let query_pos = params.seq_len - 1u;

    var d_load: u32 = tid;
    while (d_load < HEAD_DIM) {{
        let d = d_load;
        q_tile[d] = {q_store};
        d_load = d_load + WG_SIZE;
    }}

    var acc: array<f32, D_PER_THREAD>;
    for (var s: u32 = 0u; s < D_PER_THREAD; s = s + 1u) {{
        acc[s] = 0.0;
    }}
    var m_prev: f32 = -3.402823466e+38;
    var l_acc: f32 = 0.0;

    for (var kv_start: u32 = 0u; kv_start < params.seq_len; kv_start = kv_start + TILE_KV) {{
        let tile_len = min(TILE_KV, params.seq_len - kv_start);
        let load_count = tile_len * HEAD_DIM;
        let kv_base = kv_head_base + kv_start * HEAD_DIM;
        var idx: u32 = tid;
        while (idx < KV_ELEMS) {{
            if (idx < load_count) {{
                k_tile[idx] = {k_store};
                v_tile[idx] = {v_store};
            }} else {{
                k_tile[idx] = {q_zero};
                v_tile[idx] = {q_zero};
            }}
            idx = idx + WG_SIZE;
        }}
        workgroupBarrier();

        for (var j: u32 = 0u; j < tile_len; j = j + 1u) {{
            let kv_pos = kv_start + j;
            var partial: f32 = 0.0;
            for (var s: u32 = 0u; s < D_PER_THREAD; s = s + 1u) {{
                let d = tid + s * WG_SIZE;
                if (d < HEAD_DIM) {{
                    partial = partial + ({q_val}) * ({k_val});
                }}
            }}
{reduce_score}
            let valid = (params.causal == 0u) || (kv_pos <= query_pos);
            if (valid) {{
                let m_new = max(m_prev, score);
                let alpha = select(exp(m_prev - m_new), 0.0, l_acc == 0.0);
                let beta = exp(score - m_new);
                l_acc = l_acc * alpha + beta;
                for (var s: u32 = 0u; s < D_PER_THREAD; s = s + 1u) {{
                    let d = tid + s * WG_SIZE;
                    if (d < HEAD_DIM) {{
                        acc[s] = acc[s] * alpha + beta * ({v_val});
                    }}
                }}
                m_prev = m_new;
            }}
            workgroupBarrier();
        }}
    }}

    let inv_l = 1.0 / max(l_acc, 1.0e-20);
    for (var s: u32 = 0u; s < D_PER_THREAD; s = s + 1u) {{
        let d = tid + s * WG_SIZE;
        if (d < HEAD_DIM) {{
            out_buf[q_base + d] = acc[s] * inv_l;
        }}
    }}
}}
"#
    );

    let validation = validate_p64_wgsl(&wgsl_source, profile)?;
    let (coopmat_tile_wgsl, coopmat_validation) = if profile.has_coopmat {
        let src = if use_f16 {
            crate::emit::matmul_tc_f16_16x16_wgsl()
        } else {
            crate::emit::matmul_tc_wgsl()
        };
        let rep = validate_p64_wgsl(&src, profile)?;
        (Some(src), Some(rep))
    } else {
        (None, None)
    };
    let subgroup_matrix_descriptor = profile.has_subgroup_matrix.then_some(SubgroupMatrixDescriptor {
        extension: if profile.has_coopmat {
            "etalon_cooperative_matrix"
        } else {
            "chromium_experimental_subgroup_matrix"
        },
        intrinsic: "subgroupMatrixMultiplyAccumulate",
        m: if use_f16 { 16 } else { 8 },
        n: if use_f16 { 16 } else { 8 },
        k: if use_f16 { 16 } else { 8 },
        lhs_dtype: if use_f16 { "f16" } else { "f32" },
        rhs_dtype: if use_f16 { "f16" } else { "f32" },
        acc_dtype: "f32",
        subgroup_width: profile.subgroup_width,
        slm_bytes_used,
    });

    let h = u64::from(config.num_heads);
    let hk = u64::from(config.num_kv_heads);
    let d = u64::from(config.head_dim);
    let s = u64::from(config.seq_len);
    let flops = 4 * h * s * d + 5 * h * s;
    let bytes = (h * d * 2 + hk * s * d * 2) * 4;
    let telemetry = estimate_telemetry(flops, bytes, profile);

    Ok(SynthesizedP64Kernel {
        name: "p64_flash_attn_kv_gather",
        entry_point: "flash_attn_kv_gather",
        wgsl_source,
        coopmat_tile_wgsl,
        subgroup_matrix_descriptor,
        slm_bytes_used,
        validation,
        coopmat_validation,
        telemetry,
    })
}

pub fn cpu_flash_attn_kv_oracle(
    config: &FlashAttnKvConfig,
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    scale: f32,
) -> Result<Vec<f32>, ForgeError> {
    config.validate()?;
    let (h, hk, d, s) = (
        config.num_heads as usize,
        config.num_kv_heads as usize,
        config.head_dim as usize,
        config.seq_len as usize,
    );
    if q.len() < h * d || k_cache.len() < hk * s * d || v_cache.len() < hk * s * d {
        return Err(ForgeError::InvalidKernel(
            "flash attention oracle input buffer too small".into(),
        ));
    }
    let tile_kv = config.tile_kv as usize;
    let heads_per_kv = h / hk;
    let query_pos = s - 1;
    let mut out = vec![0.0f32; h * d];
    let mut acc = vec![0.0f32; d];

    for head in 0..h {
        let kv_head = head / heads_per_kv;
        let q_row = &q[head * d..(head + 1) * d];
        let kv_base = kv_head * s * d;
        acc.fill(0.0);
        let mut m_prev = f32::NEG_INFINITY;
        let mut l_acc = 0.0f32;

        let mut start = 0usize;
        while start < s {
            let end = (start + tile_kv).min(s);
            for pos in start..end {
                if config.causal && pos > query_pos {
                    continue;
                }
                let k_row = &k_cache[kv_base + pos * d..kv_base + (pos + 1) * d];
                let v_row = &v_cache[kv_base + pos * d..kv_base + (pos + 1) * d];
                let mut dot = 0.0f32;
                for i in 0..d {
                    dot += q_row[i] * k_row[i];
                }
                let score = dot * scale;
                let m_new = m_prev.max(score);
                let alpha = if l_acc == 0.0 {
                    0.0
                } else {
                    (m_prev - m_new).exp()
                };
                let beta = (score - m_new).exp();
                l_acc = l_acc * alpha + beta;
                for i in 0..d {
                    acc[i] = acc[i] * alpha + beta * v_row[i];
                }
                m_prev = m_new;
            }
            start = end;
        }
        let inv_l = 1.0 / l_acc.max(1.0e-20);
        for i in 0..d {
            out[head * d + i] = acc[i] * inv_l;
        }
    }
    Ok(out)
}

pub fn cpu_flash_attn_kv_naive_ref(
    config: &FlashAttnKvConfig,
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    scale: f32,
) -> Result<Vec<f64>, ForgeError> {
    config.validate()?;
    let (h, hk, d, s) = (
        config.num_heads as usize,
        config.num_kv_heads as usize,
        config.head_dim as usize,
        config.seq_len as usize,
    );
    if q.len() < h * d || k_cache.len() < hk * s * d || v_cache.len() < hk * s * d {
        return Err(ForgeError::InvalidKernel(
            "flash attention reference input buffer too small".into(),
        ));
    }
    let heads_per_kv = h / hk;
    let query_pos = s - 1;
    let mut out = vec![0.0f64; h * d];
    let mut scores = vec![f64::NEG_INFINITY; s];

    for head in 0..h {
        let kv_head = head / heads_per_kv;
        let q_row = &q[head * d..(head + 1) * d];
        let kv_base = kv_head * s * d;
        let mut max_score = f64::NEG_INFINITY;
        for (pos, slot) in scores.iter_mut().enumerate() {
            if config.causal && pos > query_pos {
                *slot = f64::NEG_INFINITY;
                continue;
            }
            let k_row = &k_cache[kv_base + pos * d..kv_base + (pos + 1) * d];
            let mut dot = 0.0f64;
            for i in 0..d {
                dot += f64::from(q_row[i]) * f64::from(k_row[i]);
            }
            let sc = dot * f64::from(scale);
            *slot = sc;
            if sc > max_score {
                max_score = sc;
            }
        }
        let mut denom = 0.0f64;
        for slot in scores.iter_mut() {
            if slot.is_finite() {
                *slot = (*slot - max_score).exp();
                denom += *slot;
            } else {
                *slot = 0.0;
            }
        }
        for i in 0..d {
            let mut num = 0.0f64;
            for (pos, &w) in scores.iter().enumerate() {
                num += w * f64::from(v_cache[kv_base + pos * d + i]);
            }
            out[head * d + i] = num / denom.max(1.0e-30);
        }
    }
    Ok(out)
}
