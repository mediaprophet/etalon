// Copyright (c) 2026 Timothy Charles Holborn. Licensed under CC BY-NC-ND 4.0 during active development, transitioning to finite-recoupment commercial licensing (https://github.com/mediaprophet/license — free for natural persons; preserving moral and material interests under UDHR Art. 27(2) and ICESCR Art. 15(1)(c)).

//! Loop-bounded WGSL compute generators and static Prism validation for P64 operators.

#![forbid(unsafe_code)]

#[path = "p64_operator_wgsl_ops.rs"]
mod ops;

pub use ops::{
    generate_audio_mel_proj_wgsl, generate_gated_delta_net_wgsl, generate_gqa_wgsl,
    generate_mtp_draft_head_wgsl, generate_olora_stack_wgsl, generate_rms_norm_wgsl,
    generate_rope_nope_wgsl, generate_swiglu_dense_wgsl, generate_swiglu_moe_wgsl,
    generate_vision_patch_proj_wgsl, generate_vit_handoff_norm_wgsl, Q16_INV_SCALE_WGSL,
};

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
    pub prism_validated: bool,
}

pub(crate) fn check_wg(wg: u32) -> Result<u32, ForgeError> {
    if wg == 0 || wg > P64_MAX_WORKGROUP_INVOCATIONS {
        return Err(ForgeError::InvalidSchedule(format!(
            "workgroup_size {wg} outside 1..={P64_MAX_WORKGROUP_INVOCATIONS}"
        )));
    }
    Ok(wg)
}

pub(crate) fn check_bound(bound: u32, max_allowed: u32, label: &str) -> Result<u32, ForgeError> {
    if bound == 0 || bound > max_allowed {
        return Err(ForgeError::InvalidKernel(format!(
            "{label} {bound} outside 1..={max_allowed}"
        )));
    }
    Ok(bound)
}

/// Strips WGSL `//` and nested `/* ... */` comments while preserving non-ASCII UTF-8 bytes verbatim.
fn strip_wgsl_comments(src: &str) -> Result<String, ForgeError> {
    let b = src.as_bytes();
    let (len, mut i, mut depth, mut copy_start) = (b.len(), 0usize, 0usize, 0usize);
    let mut out = String::with_capacity(len);
    while i < len {
        if depth > 0 {
            if i + 1 < len && b[i] == b'/' && b[i + 1] == b'*' {
                depth += 1;
                i += 2;
            } else if i + 1 < len && b[i] == b'*' && b[i + 1] == b'/' {
                depth -= 1;
                i += 2;
                if depth == 0 {
                    out.push(' ');
                    copy_start = i;
                }
            } else {
                i += 1;
            }
        } else if i + 1 < len && b[i] == b'/' && b[i + 1] == b'/' {
            out.push_str(&src[copy_start..i]);
            i += 2;
            while i < len && b[i] != b'\n' && b[i] != b'\r' {
                i += 1;
            }
            out.push('\n');
            copy_start = i;
        } else if i + 1 < len && b[i] == b'/' && b[i + 1] == b'*' {
            out.push_str(&src[copy_start..i]);
            depth = 1;
            i += 2;
        } else {
            i += 1;
        }
    }
    if depth != 0 {
        return Err(ForgeError::WgslValidation("Unclosed /* block comment".to_string()));
    }
    out.push_str(&src[copy_start..]);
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

fn parse_u32_digits(digits: &str) -> Option<u32> {
    if let Some(hex) = digits.strip_prefix("0x").or_else(|| digits.strip_prefix("0X")) {
        if hex.is_empty() || !hex.bytes().all(|c| c.is_ascii_hexdigit()) { return None; }
        return u32::from_str_radix(hex, 16).ok();
    }
    if digits.is_empty() || !digits.bytes().all(|c| c.is_ascii_digit()) { return None; }
    digits.parse::<u32>().ok()
}

fn parse_strict_u32_lit(raw: &str) -> Option<u32> {
    parse_u32_digits(raw.trim().strip_suffix('u')?)
}

fn parse_u32_lit(raw: &str) -> Option<u32> {
    let s = raw.trim();
    let digits = s.strip_suffix('u').or_else(|| s.strip_suffix('i')).unwrap_or(s);
    parse_u32_digits(digits)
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
    if parse_strict_u32_lit(init_rest) != Some(0) { return Err(init_err()); }

    let (cond_var, cond_rest) = parse_ident(cond).ok_or_else(cond_err)?;
    if cond_var != var_name { return Err(cond_err()); }
    let cond_rest = cond_rest.trim_start().strip_prefix('<').ok_or_else(cond_err)?;
    let bound = parse_strict_u32_lit(cond_rest).ok_or_else(cond_err)?;
    check_bound(bound, P64_MAX_LOOP_BOUND, "for loop bound")?;

    let (step_var, step_rest) = parse_ident(step).ok_or_else(step_err)?;
    if step_var != var_name { return Err(step_err()); }
    let step_rest = step_rest.trim_start();
    if let Some(rhs) = step_rest.strip_prefix("+=") {
        if parse_strict_u32_lit(rhs) != Some(1) { return Err(step_err()); }
    } else if let Some(rhs) = step_rest.strip_prefix('=') {
        let (rhs_var, rhs_rest) = parse_ident(rhs).ok_or_else(step_err)?;
        if rhs_var != var_name { return Err(step_err()); }
        let rhs_rest = rhs_rest.trim_start().strip_prefix('+').ok_or_else(step_err)?;
        if parse_strict_u32_lit(rhs_rest) != Some(1) { return Err(step_err()); }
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

fn is_non_fn_top_level_decl(ident: &str) -> bool {
    matches!(
        ident,
        "var" | "let" | "const" | "override" | "struct" | "alias" | "type" | "enable" | "requires"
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

/// Rejects forbidden loop keywords, unclosed comments, unbounded/mutated/deep `for` loops,
/// misplaced `@compute`/`@workgroup_size` attributes, and validates via Prism (`Capabilities::empty()`).
/// Fails closed if the `prism-validate` feature is disabled.
pub fn validate_p64_wgsl_bounds(src: &str) -> Result<P64WgslValidationSummary, ForgeError> {
    if src.trim().is_empty() { return Err(ForgeError::WgslValidation("Empty P64 WGSL source".to_string())); }
    let clean = strip_wgsl_comments(src)?;
    let b = clean.as_bytes();
    let (mut i, mut bounded_for_loops, mut compute_count, mut max_wg) = (0usize, 0usize, 0usize, 0u32);
    let (mut brace_depth, mut pending_compute, mut pending_wg, mut prev_is_value) = (0usize, false, None::<u32>, false);
    let mut active_loops: Vec<(usize, &str)> = Vec::new();
    while i < b.len() {
        let ch = b[i];
        if ch >= 0x80 {
            while i < b.len() && b[i] >= 0x80 { i += 1; }
            prev_is_value = false;
        } else if ch.is_ascii_whitespace() {
            i += 1;
        } else if ch == b'@' {
            let mut j = i + 1;
            while j < b.len() && b[j].is_ascii_whitespace() { j += 1; }
            let start = j;
            while j < b.len() && (b[j].is_ascii_alphanumeric() || b[j] == b'_') { j += 1; }
            match &clean[start..j] {
                "compute" => {
                    if brace_depth != 0 { return Err(ForgeError::WgslValidation("@compute must appear at module scope".to_string())); }
                    if pending_compute { return Err(ForgeError::WgslValidation("Duplicate @compute attribute".to_string())); }
                    pending_compute = true;
                }
                "workgroup_size" => {
                    if brace_depth != 0 { return Err(ForgeError::WgslValidation("@workgroup_size must appear at module scope".to_string())); }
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
        } else if ch == b';' && brace_depth == 0 && (pending_compute || pending_wg.is_some()) {
            return Err(ForgeError::WgslValidation("Dangling @compute or @workgroup_size before ';'".to_string()));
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
            if b.get(i + 1) == Some(&b'&') || b.get(i + 1) == Some(&b'=') { i += 2; }
            else {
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
                    } else if pending_wg.is_some() {
                        return Err(ForgeError::WgslValidation("@workgroup_size requires @compute on fn".to_string()));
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
                    if brace_depth == 0 && (pending_compute || pending_wg.is_some()) && is_non_fn_top_level_decl(ident) {
                        return Err(ForgeError::WgslValidation(format!("Misplaced @compute/@workgroup_size before '{ident}'")));
                    }
                    if !active_loops.is_empty() && !preceded_by_byte(b, start, b'.')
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
    if pending_compute || pending_wg.is_some() { return Err(ForgeError::WgslValidation("Dangling @compute/@workgroup_size attribute without fn".to_string())); }
    if compute_count == 0 { return Err(ForgeError::WgslValidation("Missing @compute entry point".to_string())); }
    #[cfg(feature = "prism-validate")]
    {
        let module = prism::front::wgsl::parse_str(src).map_err(|e| ForgeError::WgslParse(e.emit_to_string(src)))?;
        if !module.entry_points.iter().any(|ep| ep.stage == prism::ShaderStage::Compute) {
            return Err(ForgeError::WgslValidation("Missing ShaderStage::Compute entry point".to_string()));
        }
        let mut validator = prism::valid::Validator::new(prism::valid::ValidationFlags::all(), prism::valid::Capabilities::empty());
        validator.validate(&module).map_err(|e| ForgeError::WgslValidation(format!("{e:?}")))?;
        Ok(P64WgslValidationSummary { entry_points: module.entry_points.len(), bounded_for_loops, max_workgroup_invocations: max_wg, prism_validated: true })
    }
    #[cfg(not(feature = "prism-validate"))]
    {
        Err(ForgeError::WgslValidation("prism-validate feature is required for certified P64 WGSL validation".to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_nine_primitives_olora_and_vit_norm_validate_with_prism() {
        let wg = P64_DEFAULT_WORKGROUP_SIZE;
        let shaders = [
            ("gqa", generate_gqa_wgsl(wg, 32, 32).unwrap(), 2),
            ("gdn", generate_gated_delta_net_wgsl(wg, 64).unwrap(), 2),
            ("swiglu_dense", generate_swiglu_dense_wgsl(wg, 64).unwrap(), 1),
            ("swiglu_moe", generate_swiglu_moe_wgsl(wg, 64, 4).unwrap(), 2),
            ("rms_norm", generate_rms_norm_wgsl(wg, 64).unwrap(), 2),
            ("rope_nope", generate_rope_nope_wgsl(wg, 64).unwrap(), 2),
            ("mtp_draft", generate_mtp_draft_head_wgsl(wg, 64, 4).unwrap(), 2),
            ("vision_patch", generate_vision_patch_proj_wgsl(wg, 64).unwrap(), 1),
            ("audio_mel", generate_audio_mel_proj_wgsl(wg, 64).unwrap(), 1),
            ("olora", generate_olora_stack_wgsl(wg, 32, 8).unwrap(), 2),
            ("vit_norm", generate_vit_handoff_norm_wgsl(wg, 3).unwrap(), 1),
        ];
        assert!(shaders[1].1.contains("query_in"));
        assert!(shaders[1].1.contains("decay * dot_kv"));
        assert!(shaders[10].1.contains("width_px % params.patch_size_px"));
        for (name, src, expected_loops) in &shaders {
            if *name != "gqa" {
                assert!(src.contains(Q16_INV_SCALE_WGSL), "{name} missing exact 1/65536 Q16 scale");
            }
            let res = validate_p64_wgsl_bounds(src);
            #[cfg(feature = "prism-validate")]
            {
                let s = res.unwrap_or_else(|e| panic!("{name} failed prism validation: {e}"));
                assert_eq!((s.entry_points, s.bounded_for_loops, s.max_workgroup_invocations, s.prism_validated), (1, *expected_loops, 64, true));
            }
            #[cfg(not(feature = "prism-validate"))]
            assert!(res.is_err(), "{name} must fail closed without prism-validate");
        }
        assert!(strip_wgsl_comments("/* c */ let x: u32 = 1u; // μs\n").unwrap().contains("let x"));
        assert_eq!(parse_strict_u32_lit("0x40u"), Some(64));
        assert_eq!(parse_strict_u32_lit("0x100u"), Some(256));
    }

    #[test]
    fn rejects_attribute_bypasses_and_unbounded_loops() {
        for bad in [
            "@compute @workgroup_size(64) var x: u32; fn m() {}",
            "@compute @workgroup_size(64) const K: u32 = 1u; fn m() {}",
            "@compute @workgroup_size(64) fn m() { for (var i: u32 = 0u; i < 0x101u; i += 1u) {} }",
            "@compute @workgroup_size(64) fn m() {} /* unclosed",
            "@compute @workgroup_size(64) fn m() { while (true) {} }",
            "@compute @workgroup_size(64) fn m() { loop { break; } }",
            "@compute @workgroup_size(64) fn m() { for (var i: u32 = 0u; i < n; i += 1u) {} }",
            "@compute @workgroup_size(64) fn m() { for (var i: u32 = 0u; i < 4u; i += 1u) { i = 0u; } }",
            "@compute @workgroup_size(64) fn m() { for (var i: u32 = 0u; i < 4u; i += 1u) { let p = &i; } }",
            "@workgroup_size(64) fn a() {} @compute fn b() {}",
            "@compute fn m() {}",
        ] {
            assert!(validate_p64_wgsl_bounds(bad).is_err(), "must reject: {bad}");
        }
        let hex_ok = "@compute @workgroup_size(0x40u) fn m() { for (var i: u32 = 0u; i < 0x10u; i += 1u) {} }";
        #[cfg(feature = "prism-validate")]
        assert_eq!(validate_p64_wgsl_bounds(hex_ok).unwrap().bounded_for_loops, 1);
        #[cfg(not(feature = "prism-validate"))]
        assert!(validate_p64_wgsl_bounds(hex_ok).is_err());
    }
}
