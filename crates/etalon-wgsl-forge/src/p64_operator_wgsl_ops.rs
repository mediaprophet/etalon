// Copyright (c) 2026 Timothy Charles Holborn. Licensed under CC BY-NC-ND 4.0 during active development, transitioning to finite-recoupment commercial licensing (https://github.com/mediaprophet/license — free for natural persons; preserving moral and material interests under UDHR Art. 27(2) and ICESCR Art. 15(1)(c)).

//! Loop-bounded WGSL compute generators for all 9 `P64PrimitiveOp` primitives plus O-LoRA and ViT norm.

use crate::ir::ForgeError;
use crate::p64_operator_wgsl::{
    check_bound, check_wg, P64_MAX_LOOP_BOUND, P64_MAX_OLORA_LEAVES,
};

/// Exact IEEE-754 decimal representation of `1.0 / 65536.0` (`2^-16`).
pub const Q16_INV_SCALE_WGSL: &str = "0.0000152587890625";

/// Generates a loop-bounded `GQA` (Grouped-Query Attention) online-softmax compute shader.
pub fn generate_gqa_wgsl(
    workgroup_size: u32,
    max_head_dim: u32,
    max_seq_len: u32,
) -> Result<String, ForgeError> {
    let wg = check_wg(workgroup_size)?;
    let d = check_bound(max_head_dim, P64_MAX_LOOP_BOUND, "max_head_dim")?;
    let s = check_bound(max_seq_len, P64_MAX_LOOP_BOUND, "max_seq_len")?;
    Ok(format!(
        "struct GqaParams {{ q_heads: u32, kv_heads: u32, head_dim: u32, seq_len: u32 }};\n\
        @group(0) @binding(0) var<uniform> params: GqaParams;\n\
        @group(0) @binding(1) var<storage, read> q_in: array<f32>;\n\
        @group(0) @binding(2) var<storage, read> k_in: array<f32>;\n\
        @group(0) @binding(3) var<storage, read> v_in: array<f32>;\n\
        @group(0) @binding(4) var<storage, read_write> out_buf: array<f32>;\n\
        @compute @workgroup_size({wg}, 1, 1)\n\
        fn gqa_main(@builtin(global_invocation_id) gid: vec3<u32>) {{\n\
          let hd: u32 = min(params.head_dim, {d}u); let seq: u32 = min(params.seq_len, {s}u);\n\
          if (hd == 0u || seq == 0u || params.q_heads == 0u || params.kv_heads == 0u) {{ return; }}\n\
          if (params.q_heads > 0xffffffffu / hd || params.kv_heads > 0xffffffffu / max(seq * hd, 1u)) {{ return; }}\n\
          let total: u32 = params.q_heads * hd;\n\
          if (gid.x >= total || gid.x >= arrayLength(&out_buf)) {{ return; }}\n\
          let qh: u32 = gid.x / hd; let out_d: u32 = gid.x % hd;\n\
          let group_size: u32 = max(params.q_heads / params.kv_heads, 1u);\n\
          let kvh: u32 = min(qh / group_size, params.kv_heads - 1u);\n\
          let q_base: u32 = qh * hd;\n\
          let q_len: u32 = arrayLength(&q_in); let k_len: u32 = arrayLength(&k_in); let v_len: u32 = arrayLength(&v_in);\n\
          let inv_sqrt_d: f32 = inverseSqrt(f32(hd));\n\
          var m: f32 = 0.0; var denom: f32 = 0.0; var acc: f32 = 0.0;\n\
          for (var t: u32 = 0u; t < {s}u; t = t + 1u) {{ if (t < seq) {{\n\
            let kv_base: u32 = (kvh * seq + t) * hd; var dot: f32 = 0.0;\n\
            for (var j: u32 = 0u; j < {d}u; j = j + 1u) {{ if (j < hd && (q_base + j) < q_len && (kv_base + j) < k_len) {{\n\
              dot = dot + q_in[q_base + j] * k_in[kv_base + j]; }} }}\n\
            let score: f32 = dot * inv_sqrt_d;\n\
            var v_val: f32 = 0.0;\n\
            if ((kv_base + out_d) < v_len) {{ v_val = v_in[kv_base + out_d]; }}\n\
            if (t == 0u) {{ m = score; denom = 1.0; acc = v_val; }} else {{\n\
              let new_m: f32 = max(m, score);\n\
              let rescale: f32 = exp(clamp(m - new_m, -80.0, 0.0));\n\
              let w: f32 = exp(clamp(score - new_m, -80.0, 0.0));\n\
              m = new_m; denom = denom * rescale + w; acc = acc * rescale + w * v_val; }} }}\n\
          }}\n\
          out_buf[gid.x] = acc / max(denom, 0.000001);\n}}"
    ))
}

/// Generates a loop-bounded `GatedDeltaNet` recurrent state step compute shader with separate `query_in`.
/// Computes `s_new = decay * s + lr * (v - decay * dot_kv) * k` and outputs `sum_j s_new * q[j]`.
pub fn generate_gated_delta_net_wgsl(workgroup_size: u32, max_state_dim: u32) -> Result<String, ForgeError> {
    let wg = check_wg(workgroup_size)?;
    let d = check_bound(max_state_dim, P64_MAX_LOOP_BOUND, "max_state_dim")?;
    Ok(format!(
        "struct GdnParams {{ state_dim: u32, head_count: u32, decay_q16: i32, lr_q16: i32 }};\n\
        @group(0) @binding(0) var<uniform> params: GdnParams;\n\
        @group(0) @binding(1) var<storage, read> key_in: array<f32>;\n\
        @group(0) @binding(2) var<storage, read> val_in: array<f32>;\n\
        @group(0) @binding(3) var<storage, read> query_in: array<f32>;\n\
        @group(0) @binding(4) var<storage, read_write> state_buf: array<f32>;\n\
        @group(0) @binding(5) var<storage, read_write> out_buf: array<f32>;\n\
        @compute @workgroup_size({wg}, 1, 1)\n\
        fn gdn_step_main(@builtin(global_invocation_id) gid: vec3<u32>) {{\n\
          let row: u32 = gid.x; let dim: u32 = min(params.state_dim, {d}u);\n\
          if (dim == 0u || params.head_count == 0u || params.head_count > 0xffffffffu / dim) {{ return; }}\n\
          if (row >= params.head_count * dim || row > 0xffffffffu / dim) {{ return; }}\n\
          if (row >= arrayLength(&val_in) || row >= arrayLength(&out_buf)) {{ return; }}\n\
          let head: u32 = row / dim; let base: u32 = row * dim; let k_base: u32 = head * dim;\n\
          let k_len: u32 = arrayLength(&key_in); let q_len: u32 = arrayLength(&query_in); let s_len: u32 = arrayLength(&state_buf);\n\
          let decay: f32 = clamp(f32(params.decay_q16) * {Q16_INV_SCALE_WGSL}, 0.0, 1.0);\n\
          let lr: f32 = clamp(f32(params.lr_q16) * {Q16_INV_SCALE_WGSL}, 0.0, 1.0);\n\
          var dot_kv: f32 = 0.0;\n\
          for (var j: u32 = 0u; j < {d}u; j = j + 1u) {{ if (j < dim && base <= 0xffffffffu - j && k_base <= 0xffffffffu - j) {{\n\
            let s_idx: u32 = base + j; let k_idx: u32 = k_base + j;\n\
            if (s_idx < s_len && k_idx < k_len) {{ dot_kv = dot_kv + state_buf[s_idx] * key_in[k_idx]; }} }} }}\n\
          let delta: f32 = val_in[row] - decay * dot_kv; var acc: f32 = 0.0;\n\
          for (var j: u32 = 0u; j < {d}u; j = j + 1u) {{ if (j < dim && base <= 0xffffffffu - j && k_base <= 0xffffffffu - j) {{\n\
            let s_idx: u32 = base + j; let k_idx: u32 = k_base + j;\n\
            if (s_idx < s_len && k_idx < k_len && k_idx < q_len) {{\n\
              let s_new: f32 = decay * state_buf[s_idx] + lr * delta * key_in[k_idx];\n\
              state_buf[s_idx] = s_new; acc = acc + s_new * query_in[k_idx]; }} }} }}\n\
          out_buf[row] = acc;\n}}"
    ))
}

/// Generates a loop-bounded `SwiGLU_Dense` gated feed-forward compute shader.
pub fn generate_swiglu_dense_wgsl(workgroup_size: u32, max_in_dim: u32) -> Result<String, ForgeError> {
    let wg = check_wg(workgroup_size)?;
    let d = check_bound(max_in_dim, P64_MAX_LOOP_BOUND, "max_in_dim")?;
    Ok(format!(
        "struct SwiGluParams {{ in_dim: u32, out_dim: u32, gate_scale_q16: i32, pad0: u32 }};\n\
        @group(0) @binding(0) var<uniform> params: SwiGluParams;\n\
        @group(0) @binding(1) var<storage, read> x_in: array<f32>;\n\
        @group(0) @binding(2) var<storage, read> w_gate: array<f32>;\n\
        @group(0) @binding(3) var<storage, read> w_up: array<f32>;\n\
        @group(0) @binding(4) var<storage, read_write> out_buf: array<f32>;\n\
        @compute @workgroup_size({wg}, 1, 1)\n\
        fn swiglu_dense_main(@builtin(global_invocation_id) gid: vec3<u32>) {{\n\
          let row: u32 = gid.x; let dim: u32 = min(params.in_dim, {d}u);\n\
          if (dim == 0u || row >= params.out_dim || row > 0xffffffffu / dim || row >= arrayLength(&out_buf)) {{ return; }}\n\
          let base: u32 = row * dim; let x_len: u32 = arrayLength(&x_in);\n\
          let wg_len: u32 = arrayLength(&w_gate); let wu_len: u32 = arrayLength(&w_up);\n\
          var gate_acc: f32 = 0.0; var up_acc: f32 = 0.0;\n\
          for (var j: u32 = 0u; j < {d}u; j = j + 1u) {{ if (j < dim && j < x_len && base <= 0xffffffffu - j) {{\n\
            let w_idx: u32 = base + j;\n\
            if (w_idx < wg_len && w_idx < wu_len) {{\n\
              let xv: f32 = x_in[j]; gate_acc = gate_acc + xv * w_gate[w_idx]; up_acc = up_acc + xv * w_up[w_idx]; }} }} }}\n\
          let g: f32 = gate_acc * (f32(params.gate_scale_q16) * {Q16_INV_SCALE_WGSL});\n\
          let silu: f32 = g / (1.0 + exp(clamp(-g, -80.0, 80.0)));\n\
          out_buf[row] = silu * up_acc;\n}}"
    ))
}

/// Generates a loop-bounded `SwiGLU_MoE` top-k routed expert compute shader.
pub fn generate_swiglu_moe_wgsl(
    workgroup_size: u32,
    max_in_dim: u32,
    max_top_k: u32,
) -> Result<String, ForgeError> {
    let wg = check_wg(workgroup_size)?;
    let d = check_bound(max_in_dim, P64_MAX_LOOP_BOUND, "max_in_dim")?;
    let k = check_bound(max_top_k, P64_MAX_OLORA_LEAVES, "max_top_k")?;
    Ok(format!(
        "struct SwiGluMoeParams {{ in_dim: u32, out_dim: u32, expert_count: u32, top_k: u32 }};\n\
        @group(0) @binding(0) var<uniform> params: SwiGluMoeParams;\n\
        @group(0) @binding(1) var<storage, read> x_in: array<f32>;\n\
        @group(0) @binding(2) var<storage, read> expert_ids: array<u32>;\n\
        @group(0) @binding(3) var<storage, read> expert_weights_q16: array<i32>;\n\
        @group(0) @binding(4) var<storage, read> w_gate: array<f32>;\n\
        @group(0) @binding(5) var<storage, read> w_up: array<f32>;\n\
        @group(0) @binding(6) var<storage, read_write> out_buf: array<f32>;\n\
        @compute @workgroup_size({wg}, 1, 1)\n\
        fn swiglu_moe_main(@builtin(global_invocation_id) gid: vec3<u32>) {{\n\
          let row: u32 = gid.x; let dim: u32 = min(params.in_dim, {d}u); let tk: u32 = min(params.top_k, {k}u);\n\
          if (dim == 0u || params.out_dim == 0u || row >= params.out_dim || row >= arrayLength(&out_buf)) {{ return; }}\n\
          if (params.out_dim > 0xffffffffu / dim) {{ return; }}\n\
          let stride: u32 = params.out_dim * dim;\n\
          let x_len: u32 = arrayLength(&x_in); let eid_len: u32 = arrayLength(&expert_ids);\n\
          let ew_len: u32 = arrayLength(&expert_weights_q16);\n\
          let wg_len: u32 = arrayLength(&w_gate); let wu_len: u32 = arrayLength(&w_up);\n\
          var acc: f32 = 0.0;\n\
          for (var e: u32 = 0u; e < {k}u; e = e + 1u) {{ if (e < tk && e < eid_len && e < ew_len) {{\n\
            let eid: u32 = expert_ids[e];\n\
            if (eid < params.expert_count && eid <= 0xffffffffu / stride && row <= 0xffffffffu / dim && eid * stride <= 0xffffffffu - row * dim) {{\n\
              let base: u32 = eid * stride + row * dim;\n\
              var gate_acc: f32 = 0.0; var up_acc: f32 = 0.0;\n\
              for (var j: u32 = 0u; j < {d}u; j = j + 1u) {{ if (j < dim && j < x_len && base <= 0xffffffffu - j) {{\n\
                let w_idx: u32 = base + j;\n\
                if (w_idx < wg_len && w_idx < wu_len) {{\n\
                  let xv: f32 = x_in[j]; gate_acc = gate_acc + xv * w_gate[w_idx]; up_acc = up_acc + xv * w_up[w_idx]; }} }} }}\n\
              let wt: f32 = f32(expert_weights_q16[e]) * {Q16_INV_SCALE_WGSL};\n\
              let silu: f32 = gate_acc / (1.0 + exp(clamp(-gate_acc, -80.0, 80.0)));\n\
              acc = acc + wt * silu * up_acc; }} }} }}\n\
          out_buf[row] = acc;\n}}"
    ))
}

/// Generates a loop-bounded `RMSNorm` compute shader.
pub fn generate_rms_norm_wgsl(workgroup_size: u32, max_hidden_dim: u32) -> Result<String, ForgeError> {
    let wg = check_wg(workgroup_size)?;
    let d = check_bound(max_hidden_dim, P64_MAX_LOOP_BOUND, "max_hidden_dim")?;
    Ok(format!(
        "struct RmsNormParams {{ hidden_dim: u32, row_count: u32, eps_q16: i32, pad0: u32 }};\n\
        @group(0) @binding(0) var<uniform> params: RmsNormParams;\n\
        @group(0) @binding(1) var<storage, read> x_in: array<f32>;\n\
        @group(0) @binding(2) var<storage, read> gamma: array<f32>;\n\
        @group(0) @binding(3) var<storage, read_write> out_buf: array<f32>;\n\
        @compute @workgroup_size({wg}, 1, 1)\n\
        fn rms_norm_main(@builtin(global_invocation_id) gid: vec3<u32>) {{\n\
          let row: u32 = gid.x; let dim: u32 = min(params.hidden_dim, {d}u);\n\
          if (dim == 0u || row >= params.row_count || row > 0xffffffffu / dim) {{ return; }}\n\
          let base: u32 = row * dim;\n\
          let x_len: u32 = arrayLength(&x_in); let g_len: u32 = arrayLength(&gamma); let o_len: u32 = arrayLength(&out_buf);\n\
          var sq_sum: f32 = 0.0;\n\
          for (var j: u32 = 0u; j < {d}u; j = j + 1u) {{ if (j < dim && base <= 0xffffffffu - j && (base + j) < x_len) {{\n\
            let xv: f32 = x_in[base + j]; sq_sum = sq_sum + xv * xv; }} }}\n\
          let eps: f32 = max(f32(params.eps_q16) * {Q16_INV_SCALE_WGSL}, 0.000001);\n\
          let inv_rms: f32 = inverseSqrt(sq_sum / f32(dim) + eps);\n\
          for (var j: u32 = 0u; j < {d}u; j = j + 1u) {{ if (j < dim && base <= 0xffffffffu - j) {{\n\
            let idx: u32 = base + j;\n\
            if (idx < x_len && j < g_len && idx < o_len) {{ out_buf[idx] = x_in[idx] * inv_rms * gamma[j]; }} }} }}\n}}"
    ))
}

/// Generates a loop-bounded partial `RoPE_NoPE` rotary/passthrough embedding compute shader.
pub fn generate_rope_nope_wgsl(workgroup_size: u32, max_head_dim: u32) -> Result<String, ForgeError> {
    let wg = check_wg(workgroup_size)?;
    let d = check_bound(max_head_dim, P64_MAX_LOOP_BOUND, "max_head_dim")?;
    Ok(format!(
        "struct RopeParams {{ head_dim: u32, rope_dim: u32, head_count: u32, pos_index: u32, rope_theta_q16: u32, pad0: u32, pad1: u32, pad2: u32 }};\n\
        @group(0) @binding(0) var<uniform> params: RopeParams;\n\
        @group(0) @binding(1) var<storage, read> x_in: array<f32>;\n\
        @group(0) @binding(2) var<storage, read_write> out_buf: array<f32>;\n\
        @compute @workgroup_size({wg}, 1, 1)\n\
        fn rope_nope_main(@builtin(global_invocation_id) gid: vec3<u32>) {{\n\
          let head: u32 = gid.x; let dim: u32 = min(params.head_dim, {d}u);\n\
          if (dim == 0u || head >= params.head_count || head > 0xffffffffu / dim) {{ return; }}\n\
          let base: u32 = head * dim; let rope_pairs: u32 = min(params.rope_dim, dim) / 2u;\n\
          let rope_span: u32 = rope_pairs * 2u;\n\
          let theta: f32 = max(f32(params.rope_theta_q16) * {Q16_INV_SCALE_WGSL}, 1.0);\n\
          let log_theta: f32 = log(theta);\n\
          let x_len: u32 = arrayLength(&x_in); let o_len: u32 = arrayLength(&out_buf);\n\
          for (var j: u32 = 0u; j < {d}u; j = j + 1u) {{ if (j < rope_pairs && base <= 0xffffffffu - (2u * j + 1u)) {{\n\
            let idx0: u32 = base + 2u * j; let idx1: u32 = idx0 + 1u;\n\
            if (idx1 < x_len && idx1 < o_len) {{\n\
              let freq: f32 = exp((-f32(2u * j) / max(f32(rope_span), 1.0)) * log_theta);\n\
              let ang: f32 = f32(params.pos_index) * freq; let ca: f32 = cos(ang); let sa: f32 = sin(ang);\n\
              let x0: f32 = x_in[idx0]; let x1: f32 = x_in[idx1];\n\
              out_buf[idx0] = x0 * ca - x1 * sa; out_buf[idx1] = x0 * sa + x1 * ca; }} }} }}\n\
          for (var k: u32 = 0u; k < {d}u; k = k + 1u) {{ if (k >= rope_span && k < dim && base <= 0xffffffffu - k) {{\n\
            let idx: u32 = base + k;\n\
            if (idx < x_len && idx < o_len) {{ out_buf[idx] = x_in[idx]; }} }} }}\n}}"
    ))
}

/// Generates a loop-bounded `MTPDraftHead` multi-token speculative projection compute shader.
pub fn generate_mtp_draft_head_wgsl(
    workgroup_size: u32,
    max_hidden_dim: u32,
    max_draft_steps: u32,
) -> Result<String, ForgeError> {
    let wg = check_wg(workgroup_size)?;
    let d = check_bound(max_hidden_dim, P64_MAX_LOOP_BOUND, "max_hidden_dim")?;
    let steps = check_bound(max_draft_steps, P64_MAX_OLORA_LEAVES, "max_draft_steps")?;
    Ok(format!(
        "struct MtpParams {{ hidden_dim: u32, vocab_dim: u32, draft_steps: u32, temp_inv_q16: i32 }};\n\
        @group(0) @binding(0) var<uniform> params: MtpParams;\n\
        @group(0) @binding(1) var<storage, read> hidden_in: array<f32>;\n\
        @group(0) @binding(2) var<storage, read> proj_weights: array<f32>;\n\
        @group(0) @binding(3) var<storage, read> draft_bias: array<f32>;\n\
        @group(0) @binding(4) var<storage, read_write> logits_out: array<f32>;\n\
        @compute @workgroup_size({wg}, 1, 1)\n\
        fn mtp_draft_head_main(@builtin(global_invocation_id) gid: vec3<u32>) {{\n\
          let vocab: u32 = gid.x; let hd: u32 = min(params.hidden_dim, {d}u); let ds: u32 = min(params.draft_steps, {steps}u);\n\
          if (hd == 0u || params.vocab_dim == 0u || vocab >= params.vocab_dim) {{ return; }}\n\
          if (params.vocab_dim > 0xffffffffu / hd) {{ return; }}\n\
          let temp_inv: f32 = max(f32(params.temp_inv_q16) * {Q16_INV_SCALE_WGSL}, 0.0);\n\
          let h_len: u32 = arrayLength(&hidden_in); let w_len: u32 = arrayLength(&proj_weights);\n\
          let b_len: u32 = arrayLength(&draft_bias); let o_len: u32 = arrayLength(&logits_out);\n\
          for (var st: u32 = 0u; st < {steps}u; st = st + 1u) {{ if (st < ds && st <= 0xffffffffu / params.vocab_dim && st * params.vocab_dim <= 0xffffffffu - vocab) {{\n\
            let out_idx: u32 = st * params.vocab_dim + vocab;\n\
            if (out_idx < o_len && st <= 0xffffffffu / hd && out_idx <= 0xffffffffu / hd) {{\n\
              let h_base: u32 = st * hd; let w_base: u32 = out_idx * hd;\n\
              var acc: f32 = 0.0;\n\
              if (out_idx < b_len) {{ acc = draft_bias[out_idx]; }}\n\
              for (var j: u32 = 0u; j < {d}u; j = j + 1u) {{ if (j < hd && h_base <= 0xffffffffu - j && w_base <= 0xffffffffu - j) {{\n\
                let h_idx: u32 = h_base + j; let w_idx: u32 = w_base + j;\n\
                if (h_idx < h_len && w_idx < w_len) {{ acc = acc + hidden_in[h_idx] * proj_weights[w_idx]; }} }} }}\n\
              logits_out[out_idx] = acc * temp_inv; }} }} }}\n}}"
    ))
}

/// Generates a loop-bounded `VisionPatchProj` linear patch embedding compute shader.
pub fn generate_vision_patch_proj_wgsl(workgroup_size: u32, max_patch_elems: u32) -> Result<String, ForgeError> {
    let wg = check_wg(workgroup_size)?;
    let p = check_bound(max_patch_elems, P64_MAX_LOOP_BOUND, "max_patch_elems")?;
    Ok(format!(
        "struct VisionPatchParams {{ patch_count: u32, patch_elems: u32, out_dim: u32, bias_scale_q16: i32 }};\n\
        @group(0) @binding(0) var<uniform> params: VisionPatchParams;\n\
        @group(0) @binding(1) var<storage, read> patches_in: array<f32>;\n\
        @group(0) @binding(2) var<storage, read> proj_weights: array<f32>;\n\
        @group(0) @binding(3) var<storage, read> bias_in: array<f32>;\n\
        @group(0) @binding(4) var<storage, read_write> out_buf: array<f32>;\n\
        @compute @workgroup_size({wg}, 1, 1)\n\
        fn vision_patch_proj_main(@builtin(global_invocation_id) gid: vec3<u32>) {{\n\
          let pe: u32 = min(params.patch_elems, {p}u);\n\
          if (pe == 0u || params.patch_count == 0u || params.out_dim == 0u || params.patch_count > 0xffffffffu / params.out_dim) {{ return; }}\n\
          let total: u32 = params.patch_count * params.out_dim;\n\
          if (gid.x >= total || gid.x >= arrayLength(&out_buf)) {{ return; }}\n\
          let pid: u32 = gid.x / params.out_dim; let out_c: u32 = gid.x % params.out_dim;\n\
          if (pid > 0xffffffffu / pe || out_c > 0xffffffffu / pe) {{ return; }}\n\
          let p_base: u32 = pid * pe; let w_base: u32 = out_c * pe;\n\
          let p_len: u32 = arrayLength(&patches_in); let w_len: u32 = arrayLength(&proj_weights); let b_len: u32 = arrayLength(&bias_in);\n\
          var acc: f32 = 0.0;\n\
          for (var j: u32 = 0u; j < {p}u; j = j + 1u) {{ if (j < pe && p_base <= 0xffffffffu - j && w_base <= 0xffffffffu - j) {{\n\
            let pi: u32 = p_base + j; let wi: u32 = w_base + j;\n\
            if (pi < p_len && wi < w_len) {{ acc = acc + patches_in[pi] * proj_weights[wi]; }} }} }}\n\
          let bias_scale: f32 = f32(params.bias_scale_q16) * {Q16_INV_SCALE_WGSL};\n\
          var b_val: f32 = 0.0; if (out_c < b_len) {{ b_val = bias_in[out_c] * bias_scale; }}\n\
          out_buf[gid.x] = acc + b_val;\n}}"
    ))
}

/// Generates a loop-bounded `AudioMelProj` log-mel filterbank projection compute shader.
pub fn generate_audio_mel_proj_wgsl(workgroup_size: u32, max_mel_bins: u32) -> Result<String, ForgeError> {
    let wg = check_wg(workgroup_size)?;
    let m = check_bound(max_mel_bins, P64_MAX_LOOP_BOUND, "max_mel_bins")?;
    Ok(format!(
        "struct AudioMelParams {{ frame_count: u32, mel_bins: u32, out_dim: u32, log_floor_q16: i32 }};\n\
        @group(0) @binding(0) var<uniform> params: AudioMelParams;\n\
        @group(0) @binding(1) var<storage, read> mel_in: array<f32>;\n\
        @group(0) @binding(2) var<storage, read> proj_weights: array<f32>;\n\
        @group(0) @binding(3) var<storage, read> bias_in: array<f32>;\n\
        @group(0) @binding(4) var<storage, read_write> out_buf: array<f32>;\n\
        @compute @workgroup_size({wg}, 1, 1)\n\
        fn audio_mel_proj_main(@builtin(global_invocation_id) gid: vec3<u32>) {{\n\
          let mb: u32 = min(params.mel_bins, {m}u);\n\
          if (mb == 0u || params.frame_count == 0u || params.out_dim == 0u || params.frame_count > 0xffffffffu / params.out_dim) {{ return; }}\n\
          let total: u32 = params.frame_count * params.out_dim;\n\
          if (gid.x >= total || gid.x >= arrayLength(&out_buf)) {{ return; }}\n\
          let fid: u32 = gid.x / params.out_dim; let out_c: u32 = gid.x % params.out_dim;\n\
          if (fid > 0xffffffffu / mb || out_c > 0xffffffffu / mb) {{ return; }}\n\
          let m_base: u32 = fid * mb; let w_base: u32 = out_c * mb;\n\
          let m_len: u32 = arrayLength(&mel_in); let w_len: u32 = arrayLength(&proj_weights); let b_len: u32 = arrayLength(&bias_in);\n\
          let log_floor: f32 = max(f32(params.log_floor_q16) * {Q16_INV_SCALE_WGSL}, 0.000001);\n\
          var acc: f32 = 0.0;\n\
          for (var j: u32 = 0u; j < {m}u; j = j + 1u) {{ if (j < mb && m_base <= 0xffffffffu - j && w_base <= 0xffffffffu - j) {{\n\
            let mi: u32 = m_base + j; let wi: u32 = w_base + j;\n\
            if (mi < m_len && wi < w_len) {{ acc = acc + log(max(mel_in[mi], log_floor)) * proj_weights[wi]; }} }} }}\n\
          var b_val: f32 = 0.0; if (out_c < b_len) {{ b_val = bias_in[out_c]; }}\n\
          out_buf[gid.x] = acc + b_val;\n}}"
    ))
}

/// Generates a loop-bounded stacked low-rank O-LoRA adapter projection compute shader.
pub fn generate_olora_stack_wgsl(workgroup_size: u32, max_rank: u32, max_leaves: u32) -> Result<String, ForgeError> {
    let wg = check_wg(workgroup_size)?;
    let r = check_bound(max_rank, P64_MAX_LOOP_BOUND, "max_rank")?;
    let l = check_bound(max_leaves, P64_MAX_OLORA_LEAVES, "max_leaves")?;
    Ok(format!(
        "struct OloraParams {{ out_dim: u32, rank: u32, leaf_count: u32, alpha_pillar_q16: i32 }};\n\
        @group(0) @binding(0) var<uniform> params: OloraParams;\n\
        @group(0) @binding(1) var<storage, read> host_out: array<f32>;\n\
        @group(0) @binding(2) var<storage, read> trunk_out: array<f32>;\n\
        @group(0) @binding(3) var<storage, read> pillar_out: array<f32>;\n\
        @group(0) @binding(4) var<storage, read> leaf_alphas_q16: array<i32>;\n\
        @group(0) @binding(5) var<storage, read> leaf_a: array<f32>;\n\
        @group(0) @binding(6) var<storage, read> leaf_b: array<f32>;\n\
        @group(0) @binding(7) var<storage, read_write> out_buf: array<f32>;\n\
        @compute @workgroup_size({wg}, 1, 1)\n\
        fn olora_stack_main(@builtin(global_invocation_id) gid: vec3<u32>) {{\n\
          let row: u32 = gid.x;\n\
          if (row >= params.out_dim || row >= arrayLength(&host_out) || row >= arrayLength(&trunk_out) || row >= arrayLength(&pillar_out) || row >= arrayLength(&out_buf)) {{ return; }}\n\
          let rank: u32 = min(params.rank, {r}u); let leaves: u32 = min(params.leaf_count, {l}u);\n\
          let la_len: u32 = arrayLength(&leaf_a); let lb_len: u32 = arrayLength(&leaf_b); let alpha_len: u32 = arrayLength(&leaf_alphas_q16);\n\
          let alpha_pillar: f32 = f32(params.alpha_pillar_q16) * {Q16_INV_SCALE_WGSL};\n\
          var acc: f32 = host_out[row] + trunk_out[row] + alpha_pillar * pillar_out[row];\n\
          for (var k: u32 = 0u; k < {l}u; k = k + 1u) {{ if (k < leaves && k < alpha_len && rank > 0u) {{\n\
            let alpha_k: f32 = f32(leaf_alphas_q16[k]) * {Q16_INV_SCALE_WGSL}; var low_rank_sum: f32 = 0.0;\n\
            if (k <= 0xffffffffu / params.out_dim && k * params.out_dim <= 0xffffffffu - row && (k * params.out_dim + row) <= 0xffffffffu / rank && k <= 0xffffffffu / rank) {{\n\
              let b_base: u32 = (k * params.out_dim + row) * rank; let a_base: u32 = k * rank;\n\
              for (var q: u32 = 0u; q < {r}u; q = q + 1u) {{ if (q < rank && b_base <= 0xffffffffu - q && a_base <= 0xffffffffu - q) {{\n\
                let bi: u32 = b_base + q; let ai: u32 = a_base + q;\n\
                if (bi < lb_len && ai < la_len) {{ low_rank_sum = low_rank_sum + leaf_b[bi] * leaf_a[ai]; }} }} }} }}\n\
            acc = acc + alpha_k * low_rank_sum; }} }}\n\
          out_buf[row] = acc;\n}}"
    ))
}

/// Generates a loop-bounded `EtalonToVitHandoff` perceptual patch normalization compute shader.
pub fn generate_vit_handoff_norm_wgsl(workgroup_size: u32, max_channels: u32) -> Result<String, ForgeError> {
    let wg = check_wg(workgroup_size)?;
    let ch = check_bound(max_channels, 4, "max_channels")?;
    Ok(format!(
        "struct VitNormParams {{ pixel_count: u32, channel_count: u32, patch_size_px: u32, width_px: u32, norm_mean_q16: vec4<i32>, norm_inv_std_q16: vec4<i32> }};\n\
        @group(0) @binding(0) var<uniform> params: VitNormParams;\n\
        @group(0) @binding(1) var<storage, read> src_bytes: array<u32>;\n\
        @group(0) @binding(2) var<storage, read_write> dst_patches: array<f32>;\n\
        @compute @workgroup_size({wg}, 1, 1)\n\
        fn vit_handoff_norm_main(@builtin(global_invocation_id) gid: vec3<u32>) {{\n\
          let px: u32 = gid.x;\n\
          if (px >= params.pixel_count || params.width_px == 0u || params.patch_size_px == 0u) {{ return; }}\n\
          if ((params.width_px % params.patch_size_px) != 0u) {{ return; }}\n\
          let ch_count: u32 = min(params.channel_count, {ch}u); let q16_scale: f32 = {Q16_INV_SCALE_WGSL};\n\
          let x: u32 = px % params.width_px; let y: u32 = px / params.width_px;\n\
          let patches_per_row: u32 = params.width_px / params.patch_size_px;\n\
          let patch_id: u32 = (y / params.patch_size_px) * patches_per_row + (x / params.patch_size_px);\n\
          let patch_area: u32 = params.patch_size_px * params.patch_size_px;\n\
          let local_px: u32 = (y % params.patch_size_px) * params.patch_size_px + (x % params.patch_size_px);\n\
          let src_len: u32 = arrayLength(&src_bytes); let dst_len: u32 = arrayLength(&dst_patches);\n\
          if (params.pixel_count > (0xffffffffu - ch_count) / max(ch_count, 1u)) {{ return; }}\n\
          for (var c: u32 = 0u; c < {ch}u; c = c + 1u) {{ if (c < ch_count) {{\n\
            let idx: u32 = px * ch_count + c; let word_idx: u32 = idx >> 2u;\n\
            let dst_idx: u32 = (patch_id * ch_count + c) * patch_area + local_px;\n\
            if (word_idx < src_len && dst_idx < dst_len) {{\n\
              let raw_u8: f32 = f32((src_bytes[word_idx] >> ((idx & 3u) * 8u)) & 255u) / 255.0;\n\
              let mean: f32 = f32(params.norm_mean_q16[c]) * q16_scale;\n\
              let inv_std: f32 = f32(params.norm_inv_std_q16[c]) * q16_scale;\n\
              dst_patches[dst_idx] = (raw_u8 - mean) * inv_std; }} }} }}\n}}"
    ))
}
