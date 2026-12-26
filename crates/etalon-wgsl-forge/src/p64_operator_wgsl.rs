// Copyright (c) 2026 Timothy Charles Holborn. Licensed under CC BY-NC-ND 4.0 during active development, transitioning to finite-recoupment commercial licensing (https://github.com/mediaprophet/license — free for natural persons; preserving moral and material interests under UDHR Art. 27(2) and ICESCR Art. 15(1)(c)).

//! Loop-bounded WGSL compute generators and static bounds checks for P64 operators.

#![forbid(unsafe_code)]

use crate::ir::ForgeError;

pub const P64_DEFAULT_WORKGROUP_SIZE: u32 = 64;
pub const P64_MAX_WORKGROUP_INVOCATIONS: u32 = 256;
pub const P64_MAX_LOOP_BOUND: u32 = 256;
pub const P64_MAX_LOOP_NESTING: usize = 3;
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
            let idx: u32 = px * ch_count + c;\n\
            let raw_u8: f32 = f32((src_bytes[idx >> 2u] >> ((idx & 3u) * 8u)) & 255u) / 255.0;\n\
            let mean: f32 = f32(params.norm_mean_q16[c]) * q16_scale;\n\
            let inv_std: f32 = f32(params.norm_inv_std_q16[c]) * q16_scale;\n\
            dst_patches[(patch_id * ch_count + c) * patch_area + local_px] = (raw_u8 - mean) * inv_std; }} }}\n}}"
    ))
}

fn strip_wgsl_comments(src: &str) -> Result<String, ForgeError> {
    let b = src.as_bytes();
    let (len, mut i, mut depth) = (b.len(), 0usize, 0usize);
    let mut out = String::with_capacity(len);
    while i < len {
        if depth > 0 {
            if i + 1 < len && b[i] == b'/' && b[i + 1] == b'*' { depth += 1; i += 2; }
            else if i + 1 < len && b[i] == b'*' && b[i + 1] == b'/' { depth -= 1; i += 2; }
            else { i += 1; }
        } else if i + 1 < len && b[i] == b'/' && b[i + 1] == b'/' {
            i += 2;
            while i < len && b[i] != b'\n' && b[i] != b'\r' { i += 1; }
            out.push('\n');
        } else if i + 1 < len && b[i] == b'/' && b[i + 1] == b'*' {
            depth = 1; i += 2; out.push(' ');
        } else {
            out.push(if b[i].is_ascii() { b[i] as char } else { ' ' }); i += 1;
        }
    }
    if depth != 0 {
        return Err(ForgeError::WgslValidation("Unclosed /* block comment".to_string()));
    }
    Ok(out)
}

fn parse_ident(raw: &str) -> Option<(&str, &str)> {
    let s = raw.trim_start();
    let b = s.as_bytes();
    let &first = b.first()?;
    if !(first.is_ascii_alphabetic() || first == b'_') { return None; }
    let mut end = 1usize;
    while end < b.len() && (b[end].is_ascii_alphanumeric() || b[end] == b'_') { end += 1; }
    let ident = &s[..end];
    if ident == "_" { return None; }
    Some((ident, &s[end..]))
}

fn parse_strict_u32_lit(raw: &str) -> Option<u32> {
    let digits = raw.trim().strip_suffix('u')?;
    if digits.is_empty() || !digits.bytes().all(|c| c.is_ascii_digit()) { return None; }
    digits.parse::<u32>().ok()
}

fn parse_u32_lit(raw: &str) -> Option<u32> {
    let s = raw.trim();
    let digits = s.strip_suffix('u').or_else(|| s.strip_suffix('i')).unwrap_or(s);
    if digits.is_empty() || !digits.bytes().all(|c| c.is_ascii_digit()) { return None; }
    digits.parse::<u32>().ok()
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

fn validate_for_header(header: &str) -> Result<&str, ForgeError> {
    let mut parts = header.split(';');
    let (Some(init), Some(cond), Some(step), None) = (parts.next(), parts.next(), parts.next(), parts.next()) else {
        return Err(ForgeError::WgslValidation("Malformed or unbounded for loop header".to_string()));
    };
    let init_err = || ForgeError::WgslValidation(format!("Invalid for loop init: {}", init.trim()));
    let cond_err = || ForgeError::WgslValidation(format!("Invalid for loop condition: {}", cond.trim()));
    let step_err = || ForgeError::WgslValidation(format!("Invalid for loop step: {}", step.trim()));

    let init_rest = init.trim_start().strip_prefix("var").filter(|r| r.starts_with(|c: char| c.is_ascii_whitespace())).ok_or_else(init_err)?;
    let (var_name, init_rest) = parse_ident(init_rest).ok_or_else(init_err)?;
    let init_rest = init_rest.trim_start().strip_prefix(':').ok_or_else(init_err)?;
    let (ty, init_rest) = parse_ident(init_rest).ok_or_else(init_err)?;
    if ty != "u32" { return Err(init_err()); }
    let init_rest = init_rest.trim_start().strip_prefix('=').ok_or_else(init_err)?;
    if init_rest.trim() != "0u" { return Err(init_err()); }

    let (cond_var, cond_rest) = parse_ident(cond).ok_or_else(cond_err)?;
    if cond_var != var_name { return Err(cond_err()); }
    let cond_rest = cond_rest.trim_start().strip_prefix('<').ok_or_else(cond_err)?;
    let bound = parse_strict_u32_lit(cond_rest).ok_or_else(cond_err)?;
    check_bound(bound, P64_MAX_LOOP_BOUND, "for loop bound")?;

    let (step_var, step_rest) = parse_ident(step).ok_or_else(step_err)?;
    if step_var != var_name { return Err(step_err()); }
    let step_rest = step_rest.trim_start();
    if let Some(rhs) = step_rest.strip_prefix("+=") {
        if rhs.trim() != "1u" { return Err(step_err()); }
    } else if let Some(rhs) = step_rest.strip_prefix('=') {
        let (rhs_var, rhs_rest) = parse_ident(rhs).ok_or_else(step_err)?;
        if rhs_var != var_name { return Err(step_err()); }
        let rhs_rest = rhs_rest.trim_start().strip_prefix('+').ok_or_else(step_err)?;
        if rhs_rest.trim() != "1u" { return Err(step_err()); }
    } else {
        return Err(step_err());
    }
    Ok(var_name)
}

fn is_non_value_keyword(ident: &str) -> bool {
    matches!(
        ident,
        "return" | "if" | "else" | "switch" | "case" | "default" | "for" | "let"
            | "var" | "const" | "fn" | "struct" | "break" | "continue" | "override"
            | "alias" | "type"
    )
}

fn preceded_by_byte(b: &[u8], idx: usize, target: u8) -> bool {
    let mut k = idx;
    while k > 0 && b[k - 1].is_ascii_whitespace() { k -= 1; }
    k > 0 && b[k - 1] == target
}

fn preceded_by_incdec(b: &[u8], idx: usize) -> bool {
    let mut k = idx;
    while k > 0 && (b[k - 1].is_ascii_whitespace() || b[k - 1] == b'(') { k -= 1; }
    k >= 2 && ((b[k - 1] == b'+' && b[k - 2] == b'+') || (b[k - 1] == b'-' && b[k - 2] == b'-'))
}

fn followed_by_mutation(b: &[u8], idx: usize) -> bool {
    let mut k = idx;
    while k < b.len() && (b[k].is_ascii_whitespace() || b[k] == b')') { k += 1; }
    if k >= b.len() { return false; }
    match b[k] {
        b'=' => b.get(k + 1) != Some(&b'='),
        b'+' => matches!(b.get(k + 1), Some(b'=') | Some(b'+')),
        b'-' => matches!(b.get(k + 1), Some(b'=') | Some(b'-')),
        b'*' | b'/' | b'%' | b'&' | b'|' | b'^' => b.get(k + 1) == Some(&b'='),
        b'<' => b.get(k + 1) == Some(&b'<') && b.get(k + 2) == Some(&b'='),
        b'>' => b.get(k + 1) == Some(&b'>') && b.get(k + 2) == Some(&b'='),
        _ => false,
    }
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
        prod = prod.checked_mul(dim).ok_or_else(|| ForgeError::WgslValidation("Overflow in @workgroup_size".to_string()))?;
    }
    if prod > P64_MAX_WORKGROUP_INVOCATIONS {
        return Err(ForgeError::WgslValidation(format!("Oversized @workgroup_size {prod} > {P64_MAX_WORKGROUP_INVOCATIONS}")));
    }
    Ok(prod)
}

/// Rejects `while`/`loop`/`continuing`/`discard`, unclosed comments, unbounded/mutated/deep `for` loops, and invalid workgroups.
pub fn validate_p64_wgsl_bounds(src: &str) -> Result<P64WgslValidationSummary, ForgeError> {
    if src.trim().is_empty() { return Err(ForgeError::WgslValidation("Empty P64 WGSL source".to_string())); }
    let clean = strip_wgsl_comments(src)?;
    let b = clean.as_bytes();
    let (mut i, mut bounded_for_loops, mut compute_count, mut max_wg) = (0usize, 0usize, 0usize, 0u32);
    let (mut brace_depth, mut pending_compute, mut pending_wg, mut prev_is_value) = (0usize, false, None::<u32>, false);
    let mut active_loops: Vec<(usize, &str)> = Vec::new();
    while i < b.len() {
        let ch = b[i];
        if ch.is_ascii_whitespace() {
            i += 1;
        } else if ch == b'@' {
            let mut j = i + 1;
            while j < b.len() && b[j].is_ascii_whitespace() { j += 1; }
            let start = j;
            while j < b.len() && (b[j].is_ascii_alphanumeric() || b[j] == b'_') { j += 1; }
            match &clean[start..j] {
                "compute" => {
                    if pending_compute { return Err(ForgeError::WgslValidation("Duplicate @compute attribute".to_string())); }
                    pending_compute = true;
                }
                "workgroup_size" => {
                    while j < b.len() && b[j].is_ascii_whitespace() { j += 1; }
                    if j >= b.len() || b[j] != b'(' { return Err(ForgeError::WgslValidation("Expected '(' after @workgroup_size".to_string())); }
                    let close = find_matching_paren(b, j).ok_or_else(|| ForgeError::WgslValidation("Unclosed @workgroup_size".to_string()))?;
                    if pending_wg.is_some() { return Err(ForgeError::WgslValidation("Duplicate @workgroup_size attribute".to_string())); }
                    let wg = parse_workgroup_invocations(&clean[j + 1..close])?;
                    pending_wg = Some(wg);
                    max_wg = max_wg.max(wg);
                    j = close + 1;
                }
                _ => {}
            }
            prev_is_value = false;
            i = j;
        } else if ch == b'{' {
            brace_depth += 1;
            prev_is_value = false;
            i += 1;
        } else if ch == b'}' {
            if brace_depth == 0 { return Err(ForgeError::WgslValidation("Unmatched '}' in WGSL source".to_string())); }
            if active_loops.last().is_some_and(|(d, _)| *d == brace_depth) { active_loops.pop(); }
            brace_depth -= 1;
            prev_is_value = false;
            i += 1;
        } else if ch == b'&' {
            if b.get(i + 1) == Some(&b'&') || b.get(i + 1) == Some(&b'=') {
                i += 2;
            } else {
                if !prev_is_value && !active_loops.is_empty() {
                    let mut k = i + 1;
                    while k < b.len() && (b[k].is_ascii_whitespace() || b[k] == b'(') { k += 1; }
                    if let Some((target, _)) = parse_ident(&clean[k..]) {
                        if active_loops.iter().any(|(_, v)| *v == target) {
                            return Err(ForgeError::WgslValidation(format!("Loop variable '{target}' cannot be addressed in loop body")));
                        }
                    }
                }
                i += 1;
            }
            prev_is_value = false;
        } else if ch.is_ascii_digit() {
            i += 1;
            while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_' || b[i] == b'.') { i += 1; }
            prev_is_value = true;
        } else if ch.is_ascii_alphabetic() || ch == b'_' {
            let start = i;
            i += 1;
            while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') { i += 1; }
            let ident = &clean[start..i];
            match ident {
                "while" | "loop" | "continuing" | "discard" => return Err(ForgeError::WgslValidation(format!("Forbidden keyword: {ident}"))),
                "fn" => {
                    if pending_compute {
                        if pending_wg.is_none() { return Err(ForgeError::WgslValidation("Compute entry point missing @workgroup_size".to_string())); }
                        compute_count += 1;
                    }
                    pending_compute = false;
                    pending_wg = None;
                    prev_is_value = false;
                }
                "for" => {
                    let mut j = i;
                    while j < b.len() && b[j].is_ascii_whitespace() { j += 1; }
                    if j >= b.len() || b[j] != b'(' { return Err(ForgeError::WgslValidation("Expected '(' after for".to_string())); }
                    let close = find_matching_paren(b, j).ok_or_else(|| ForgeError::WgslValidation("Unclosed for header".to_string()))?;
                    let var_name = validate_for_header(&clean[j + 1..close])?;
                    if active_loops.len() >= P64_MAX_LOOP_NESTING {
                        return Err(ForgeError::WgslValidation(format!("Loop nesting depth exceeds {P64_MAX_LOOP_NESTING}")));
                    }
                    if active_loops.iter().any(|(_, v)| *v == var_name) {
                        return Err(ForgeError::WgslValidation(format!("Nested loop shadows induction variable '{var_name}'")));
                    }
                    let mut k = close + 1;
                    while k < b.len() && b[k].is_ascii_whitespace() { k += 1; }
                    if k >= b.len() || b[k] != b'{' { return Err(ForgeError::WgslValidation("Expected '{' after for header".to_string())); }
                    brace_depth += 1;
                    active_loops.push((brace_depth, var_name));
                    bounded_for_loops += 1;
                    prev_is_value = false;
                    i = k + 1;
                }
                _ => {
                    if !active_loops.is_empty()
                        && !preceded_by_byte(b, start, b'.')
                        && active_loops.iter().any(|(_, v)| *v == ident)
                        && (preceded_by_incdec(b, start) || followed_by_mutation(b, i))
                    {
                        return Err(ForgeError::WgslValidation(format!("Loop induction variable '{ident}' mutated in loop body")));
                    }
                    prev_is_value = !is_non_value_keyword(ident);
                }
            }
        } else {
            prev_is_value = matches!(ch, b')' | b']');
            i += 1;
        }
    }
    if brace_depth != 0 { return Err(ForgeError::WgslValidation("Unclosed '{' in WGSL source".to_string())); }
    if pending_compute { return Err(ForgeError::WgslValidation("Dangling @compute attribute without fn".to_string())); }
    if compute_count == 0 { return Err(ForgeError::WgslValidation("Missing @compute entry point".to_string())); }
    #[cfg(feature = "naga-validate")]
    {
        let module = naga::front::wgsl::parse_str(src).map_err(|e| ForgeError::WgslParse(e.emit_to_string(src)))?;
        if module.entry_points.is_empty() { return Err(ForgeError::WgslValidation("Missing WGSL entry point".to_string())); }
        let mut validator = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty());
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
    fn generated_p64_wgsl_passes_bounds_and_unpacks_bytes() {
        let gdn = generate_gated_delta_net_wgsl(P64_DEFAULT_WORKGROUP_SIZE, 64).unwrap();
        let olora = generate_olora_stack_wgsl(P64_DEFAULT_WORKGROUP_SIZE, 32, 8).unwrap();
        let vit = generate_vit_handoff_norm_wgsl(P64_DEFAULT_WORKGROUP_SIZE, 3).unwrap();
        assert!(vit.contains("src_bytes[idx >> 2u]"));
        assert!(vit.contains("(idx & 3u) * 8u"));
        assert!(vit.contains("255u) / 255.0"));
        for (src, expected_loops) in [(gdn.as_str(), 2), (olora.as_str(), 2), (vit.as_str(), 1)] {
            let s = validate_p64_wgsl_bounds(src).expect("generated shader validates");
            assert_eq!((s.entry_points, s.bounded_for_loops, s.max_workgroup_invocations, s.naga_validated), (1, expected_loops, 64, cfg!(feature = "naga-validate")));
        }
        let nested3 = "/* valid */ @compute @workgroup_size(64) fn m() { for (var a: u32 = 0u; a < 2u; a += 1u) { for (var b: u32 = 0u; b < 2u; b = b + 1u) { for (var c: u32 = 0u; c < 2u; c += 1u) { let x: u32 = a + b + c; } } } }";
        assert_eq!(validate_p64_wgsl_bounds(nested3).unwrap().bounded_for_loops, 3);
        let two_entries = "@compute @workgroup_size(32) fn a() {} @workgroup_size(64) @compute fn b() {}";
        let two_sum = validate_p64_wgsl_bounds(two_entries).unwrap();
        assert_eq!((two_sum.entry_points, two_sum.max_workgroup_invocations), (2, 64));
        assert!(generate_gated_delta_net_wgsl(512, 32).is_err());
        assert!(generate_olora_stack_wgsl(64, 512, 4).is_err());
        assert!(generate_vit_handoff_norm_wgsl(64, 5).is_err());
    }

    #[test]
    fn rejects_static_validation_bypasses() {
        for bad in [
            "@compute @workgroup_size(64) fn m() {} /* unclosed",
            "/* outer /* inner */ @compute @workgroup_size(64) fn m() {}",
            "@compute @workgroup_size(64) fn m() { while (true) {} }",
            "@compute @workgroup_size(64) fn m() { loop { break; } }",
            "@compute @workgroup_size(64) fn m() { for (var i: u32 = 0u; i < n; i = i + 1u) {} }",
            "@compute @workgroup_size(64) fn m() { for (var i: u32 = 0u; i < 999u; i = i + 1u) {} }",
            "@compute @workgroup_size(64) fn m() { for (var i: u32 = 0u; i <= 256u; i = i + 1u) {} }",
            "@compute @workgroup_size(64) fn m() { for (var i: u32 = 0u; i < 257u; i = i + 1u) {} }",
            "@compute @workgroup_size(64) fn m() { for (var i: u32 = 0u; i < 0u; i = i + 1u) {} }",
            "@compute @workgroup_size(64) fn m() { for (var i: u32 = 0u; 0u < 1u; i = i + 1u) {} }",
            "@compute @workgroup_size(64) fn m() { for (var i: u32 = 0u; true; i = i + 1u) {} }",
            "@compute @workgroup_size(64) fn m() { for (var i: u32 = 0u; i < 4u; j = j + 1u) {} }",
            "@compute @workgroup_size(64) fn m() { for (var i: u32 = 0u; i < 4u; i = i - 1u) {} }",
            "@compute @workgroup_size(64) fn m() { for (var i: u32 = 0u; i < 4u; i = i + 2u) {} }",
            "@compute @workgroup_size(64) fn m() { for (var i: i32 = -1i; i < 4i; i = i + 1i) {} }",
            "@compute @workgroup_size(64) fn m() { for (var i: u32 = 1u; i < 4u; i = i + 1u) {} }",
            "@compute @workgroup_size(64) fn m() { for (var i: u32 = 0u; i < 4u; i = i + 1u) { i = 0u; } }",
            "@compute @workgroup_size(64) fn m() { for (var i: u32 = 0u; i < 4u; i = i + 1u) { i += 1u; } }",
            "@compute @workgroup_size(64) fn m() { for (var i: u32 = 0u; i < 4u; i = i + 1u) { i -= 1u; } }",
            "@compute @workgroup_size(64) fn m() { for (var i: u32 = 0u; i < 4u; i = i + 1u) { i *= 2u; } }",
            "@compute @workgroup_size(64) fn m() { for (var i: u32 = 0u; i < 4u; i = i + 1u) { i /= 2u; } }",
            "@compute @workgroup_size(64) fn m() { for (var i: u32 = 0u; i < 4u; i = i + 1u) { i++; } }",
            "@compute @workgroup_size(64) fn m() { for (var i: u32 = 0u; i < 4u; i = i + 1u) { --i; } }",
            "@compute @workgroup_size(64) fn m() { for (var i: u32 = 0u; i < 4u; i = i + 1u) { let p = &i; } }",
            "@compute @workgroup_size(64) fn m() { for (var i: u32 = 0u; i < 4u; i = i + 1u) { (i) = 2u; } }",
            "@compute @workgroup_size(64) fn m() { for (var a: u32 = 0u; a < 2u; a += 1u) { for (var b: u32 = 0u; b < 2u; b += 1u) { for (var c: u32 = 0u; c < 2u; c += 1u) { for (var d: u32 = 0u; d < 2u; d += 1u) {} } } } }",
            "@compute @workgroup_size(512, 1, 1) fn m() {}",
            "@compute fn m() {}",
            "@compute @workgroup_size(64) fn a() {} @compute fn b() {}",
            "@workgroup_size(64) fn a() {} @compute fn b() {}",
        ] {
            assert!(validate_p64_wgsl_bounds(bad).is_err(), "must reject: {bad}");
        }
    }
}
