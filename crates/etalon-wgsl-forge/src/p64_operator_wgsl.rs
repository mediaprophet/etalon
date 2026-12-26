// Copyright (c) 2026 Timothy Charles Holborn. Licensed under CC BY-NC-ND 4.0 during active development, transitioning to finite-recoupment commercial licensing (https://github.com/mediaprophet/license — free for natural persons; preserving moral and material interests under UDHR Art. 27(2) and ICESCR Art. 15(1)(c)).

//! Loop-bounded WGSL compute generators and static bounds checks for P64 operators.

#![forbid(unsafe_code)]

use crate::ir::ForgeError;

pub const P64_DEFAULT_WORKGROUP_SIZE: u32 = 64;
pub const P64_MAX_WORKGROUP_INVOCATIONS: u32 = 256;
pub const P64_MAX_LOOP_BOUND: u32 = 256;
pub const P64_MAX_OLORA_LEAVES: u32 = 16;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct P64WgslValidationSummary {
    pub entry_points: usize,
    pub bounded_for_loops: usize,
    pub max_workgroup_invocations: u32,
    pub naga_validated: bool,
}

fn check_wg(wg: u32) -> Result<u32, ForgeError> {
    if wg == 0 || wg > P64_MAX_WORKGROUP_INVOCATIONS {
        return Err(ForgeError::InvalidSchedule(format!("workgroup_size {wg} outside 1..={P64_MAX_WORKGROUP_INVOCATIONS}")));
    }
    Ok(wg)
}

fn check_bound(bound: u32, max_allowed: u32, label: &str) -> Result<u32, ForgeError> {
    if bound == 0 || bound > max_allowed {
        return Err(ForgeError::InvalidKernel(format!("{label} {bound} outside 1..={max_allowed}")));
    }
    Ok(bound)
}

/// Generates a loop-bounded `GatedDeltaNet` recurrent state step compute shader.
pub fn generate_gated_delta_net_wgsl(workgroup_size: u32, max_state_dim: u32) -> Result<String, ForgeError> {
    let wg = check_wg(workgroup_size)?;
    let d = check_bound(max_state_dim, P64_MAX_LOOP_BOUND, "max_state_dim")?;
    Ok(format!(
        "struct GdnParams {{ state_dim: u32, head_count: u32, decay_q16: i32, lr_q16: i32 }};\n\
        @group(0) @binding(0) var<uniform> params: GdnParams;\n\
        @group(0) @binding(1) var<storage, read> key_in: array<f32>;\n\
        @group(0) @binding(2) var<storage, read> val_in: array<f32>;\n\
        @group(0) @binding(3) var<storage, read_write> state_buf: array<f32>;\n\
        @group(0) @binding(4) var<storage, read_write> out_buf: array<f32>;\n\
        @compute @workgroup_size({wg}, 1, 1)\n\
        fn gdn_step_main(@builtin(global_invocation_id) gid: vec3<u32>) {{\n\
          let row: u32 = gid.x; let dim: u32 = min(params.state_dim, {d}u);\n\
          if (row >= params.head_count * dim) {{ return; }}\n\
          let head: u32 = row / max(dim, 1u); let base: u32 = row * dim; let k_base: u32 = head * dim;\n\
          let decay: f32 = clamp(f32(params.decay_q16) * 0.000015258789, 0.0, 1.0);\n\
          let lr: f32 = clamp(f32(params.lr_q16) * 0.000015258789, 0.0, 1.0);\n\
          var dot_kv: f32 = 0.0;\n\
          for (var j: u32 = 0u; j < {d}u; j = j + 1u) {{ if (j < dim) {{ dot_kv = dot_kv + state_buf[base + j] * key_in[k_base + j]; }} }}\n\
          let delta: f32 = val_in[row] - dot_kv; var acc: f32 = 0.0;\n\
          for (var j: u32 = 0u; j < {d}u; j = j + 1u) {{ if (j < dim) {{\n\
            let s_new: f32 = decay * state_buf[base + j] + lr * delta * key_in[k_base + j];\n\
            state_buf[base + j] = s_new; acc = acc + s_new * key_in[k_base + j]; }} }}\n\
          out_buf[row] = acc;\n}}"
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
          let row: u32 = gid.x; if (row >= params.out_dim) {{ return; }}\n\
          let rank: u32 = min(params.rank, {r}u); let leaves: u32 = min(params.leaf_count, {l}u);\n\
          let alpha_pillar: f32 = f32(params.alpha_pillar_q16) * 0.000015258789;\n\
          var acc: f32 = host_out[row] + trunk_out[row] + alpha_pillar * pillar_out[row];\n\
          for (var k: u32 = 0u; k < {l}u; k = k + 1u) {{ if (k < leaves) {{\n\
            let alpha_k: f32 = f32(leaf_alphas_q16[k]) * 0.000015258789; var low_rank_sum: f32 = 0.0;\n\
            let b_base: u32 = (k * params.out_dim + row) * rank; let a_base: u32 = k * rank;\n\
            for (var q: u32 = 0u; q < {r}u; q = q + 1u) {{ if (q < rank) {{ low_rank_sum = low_rank_sum + leaf_b[b_base + q] * leaf_a[a_base + q]; }} }}\n\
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
          let ch_count: u32 = min(params.channel_count, {ch}u); let q16_scale: f32 = 0.000015258789;\n\
          let x: u32 = px % params.width_px; let y: u32 = px / params.width_px;\n\
          let patch_id: u32 = (y / params.patch_size_px) * max(params.width_px / params.patch_size_px, 1u) + (x / params.patch_size_px);\n\
          let patch_area: u32 = params.patch_size_px * params.patch_size_px;\n\
          let local_px: u32 = (y % params.patch_size_px) * params.patch_size_px + (x % params.patch_size_px);\n\
          for (var c: u32 = 0u; c < {ch}u; c = c + 1u) {{ if (c < ch_count) {{\n\
            let raw_u8: f32 = f32(src_bytes[px * ch_count + c] & 255u) * 0.0039215686;\n\
            let mean: f32 = f32(params.norm_mean_q16[c]) * q16_scale;\n\
            let inv_std: f32 = f32(params.norm_inv_std_q16[c]) * q16_scale;\n\
            dst_patches[(patch_id * ch_count + c) * patch_area + local_px] = (raw_u8 - mean) * inv_std; }} }}\n}}"
    ))
}

fn strip_wgsl_comments(src: &str) -> String {
    let b = src.as_bytes();
    let (len, mut i, mut depth) = (b.len(), 0usize, 0usize);
    let mut out = String::with_capacity(len);
    while i < len {
        if depth > 0 {
            if i + 1 < len && b[i] == b'/' && b[i + 1] == b'*' { depth += 1; i += 2; }
            else if i + 1 < len && b[i] == b'*' && b[i + 1] == b'/' { depth -= 1; i += 2; }
            else { i += 1; }
        } else if i + 1 < len && b[i] == b'/' && b[i + 1] == b'/' {
            i += 2; while i < len && b[i] != b'\n' { i += 1; } out.push('\n');
        } else if i + 1 < len && b[i] == b'/' && b[i + 1] == b'*' {
            depth = 1; i += 2; out.push(' ');
        } else {
            out.push(if b[i].is_ascii() { b[i] as char } else { ' ' }); i += 1;
        }
    }
    out
}

fn parse_u32_lit(raw: &str) -> Option<u32> {
    let s = raw.trim();
    s.strip_suffix('u').or_else(|| s.strip_suffix('i')).unwrap_or(s).parse::<u32>().ok()
}

fn find_matching_paren(b: &[u8], open_idx: usize) -> Option<usize> {
    let (mut i, mut depth) = (open_idx, 0usize);
    while i < b.len() {
        if b[i] == b'(' { depth += 1; }
        else if b[i] == b')' { depth -= 1; if depth == 0 { return Some(i); } }
        i += 1;
    }
    None
}

fn validate_for_header(header: &str) -> Result<(), ForgeError> {
    let parts: Vec<&str> = header.split(';').collect();
    if parts.len() != 3 || parts[0].trim().is_empty() || parts[2].trim().is_empty() {
        return Err(ForgeError::WgslValidation("Malformed or unbounded for loop header".to_string()));
    }
    let cond = parts[1].trim();
    let rhs = cond.split_once("<=").or_else(|| cond.split_once('<')).map(|(_, r)| r);
    let Some(bound) = rhs.and_then(parse_u32_lit) else {
        return Err(ForgeError::WgslValidation(format!("Unbounded for condition: {cond}")));
    };
    check_bound(bound, P64_MAX_LOOP_BOUND, "for loop bound")?;
    Ok(())
}

fn parse_workgroup_invocations(args: &str) -> Result<u32, ForgeError> {
    let parts: Vec<&str> = args.split(',').collect();
    if parts.is_empty() || parts.len() > 3 {
        return Err(ForgeError::WgslValidation("Invalid @workgroup_size arity".to_string()));
    }
    let mut prod = 1u32;
    for part in parts {
        let dim = parse_u32_lit(part).ok_or_else(|| ForgeError::WgslValidation(format!("Non-literal @workgroup_size: {part}")))?;
        if dim == 0 { return Err(ForgeError::WgslValidation("Zero @workgroup_size dimension".to_string())); }
        prod = prod.saturating_mul(dim);
    }
    if prod > P64_MAX_WORKGROUP_INVOCATIONS {
        return Err(ForgeError::WgslValidation(format!("Oversized @workgroup_size {prod} > {P64_MAX_WORKGROUP_INVOCATIONS}")));
    }
    Ok(prod)
}

/// Rejects `while`/`loop`/`continuing`/`discard`, unbounded `for` loops, and oversized workgroups.
pub fn validate_p64_wgsl_bounds(src: &str) -> Result<P64WgslValidationSummary, ForgeError> {
    if src.trim().is_empty() { return Err(ForgeError::WgslValidation("Empty P64 WGSL source".to_string())); }
    let clean = strip_wgsl_comments(src);
    let b = clean.as_bytes();
    let (mut i, mut bounded_for_loops, mut compute_count, mut max_wg) = (0usize, 0usize, 0usize, 0u32);
    while i < b.len() {
        if b[i] == b'@' {
            let mut j = i + 1;
            while j < b.len() && b[j].is_ascii_whitespace() { j += 1; }
            let start = j;
            while j < b.len() && (b[j].is_ascii_alphanumeric() || b[j] == b'_') { j += 1; }
            match &clean[start..j] {
                "compute" => compute_count += 1,
                "workgroup_size" => {
                    while j < b.len() && b[j].is_ascii_whitespace() { j += 1; }
                    if j >= b.len() || b[j] != b'(' { return Err(ForgeError::WgslValidation("Expected '(' after @workgroup_size".to_string())); }
                    let close = find_matching_paren(b, j).ok_or_else(|| ForgeError::WgslValidation("Unclosed @workgroup_size".to_string()))?;
                    max_wg = max_wg.max(parse_workgroup_invocations(&clean[j + 1..close])?);
                    j = close + 1;
                }
                _ => {}
            }
            i = j;
        } else if b[i].is_ascii_alphabetic() || b[i] == b'_' {
            let start = i;
            i += 1;
            while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') { i += 1; }
            match &clean[start..i] {
                "while" | "loop" | "continuing" | "discard" => return Err(ForgeError::WgslValidation(format!("Forbidden keyword: {}", &clean[start..i]))),
                "for" => {
                    let mut j = i;
                    while j < b.len() && b[j].is_ascii_whitespace() { j += 1; }
                    if j >= b.len() || b[j] != b'(' { return Err(ForgeError::WgslValidation("Expected '(' after for".to_string())); }
                    let close = find_matching_paren(b, j).ok_or_else(|| ForgeError::WgslValidation("Unclosed for header".to_string()))?;
                    validate_for_header(&clean[j + 1..close])?;
                    bounded_for_loops += 1;
                    i = close + 1;
                }
                _ => {}
            }
        } else { i += 1; }
    }
    if compute_count > 0 && max_wg == 0 {
        return Err(ForgeError::WgslValidation("Compute shader missing @workgroup_size".to_string()));
    }
    #[cfg(feature = "naga-validate")]
    {
        let module = naga::front::wgsl::parse_str(src).map_err(|e| ForgeError::WgslParse(e.emit_to_string(src)))?;
        if module.entry_points.is_empty() { return Err(ForgeError::WgslValidation("Missing WGSL entry point".to_string())); }
        let mut validator = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all());
        validator.validate(&module).map_err(|e| ForgeError::WgslValidation(format!("{e:?}")))?;
        return Ok(P64WgslValidationSummary { entry_points: module.entry_points.len(), bounded_for_loops, max_workgroup_invocations: max_wg, naga_validated: true });
    }
    #[cfg(not(feature = "naga-validate"))]
    Ok(P64WgslValidationSummary { entry_points: compute_count, bounded_for_loops, max_workgroup_invocations: max_wg, naga_validated: false })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generated_p64_wgsl_passes_bounds_and_rejects_unbounded() {
        let gdn = generate_gated_delta_net_wgsl(P64_DEFAULT_WORKGROUP_SIZE, 64).unwrap();
        let olora = generate_olora_stack_wgsl(P64_DEFAULT_WORKGROUP_SIZE, 32, 8).unwrap();
        let vit = generate_vit_handoff_norm_wgsl(P64_DEFAULT_WORKGROUP_SIZE, 3).unwrap();
        for (src, expected_loops) in [(gdn.as_str(), 2), (olora.as_str(), 2), (vit.as_str(), 1)] {
            let s = validate_p64_wgsl_bounds(src).expect("generated shader validates");
            assert_eq!((s.bounded_for_loops, s.max_workgroup_invocations, s.naga_validated), (expected_loops, 64, cfg!(feature = "naga-validate")));
        }
        for bad in [
            "@compute @workgroup_size(64) fn m() { while (true) {} }",
            "@compute @workgroup_size(64) fn m() { loop { break; } }",
            "@compute @workgroup_size(64) fn m() { for (var i: u32 = 0u; i < n; i = i + 1u) {} }",
            "@compute @workgroup_size(64) fn m() { for (var i: u32 = 0u; i < 999u; i = i + 1u) {} }",
            "@compute @workgroup_size(512, 1, 1) fn m() {}",
            "@compute fn m() {}",
        ] {
            assert!(validate_p64_wgsl_bounds(bad).is_err(), "must reject: {bad}");
        }
        assert!(generate_gated_delta_net_wgsl(512, 32).is_err());
        assert!(generate_olora_stack_wgsl(64, 512, 4).is_err());
        assert!(generate_vit_handoff_norm_wgsl(64, 5).is_err());
    }
}
