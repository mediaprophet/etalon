// Copyright (c) 2026-2027 Timothy Charles Holborn — CC BY-NC-ND 4.0.

use core::fmt;
use std::collections::{BTreeMap, VecDeque};
use serde::{Deserialize, Serialize};

const STATE_UNALLOC: u8 = 1 << 0;
const STATE_ALLOC_NEEDS_WAIT: u8 = 1 << 1;
const STATE_ALLOC_WAITED: u8 = 1 << 2;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TmemCfgReport {
    pub kernels_checked: usize,
    pub basic_block_count: usize,
    pub alloc_sites: usize,
    pub wait_sites: usize,
    pub dealloc_sites: usize,
    pub post_dominance_verified: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TmemVerifyError {
    UnbalancedBraces,
    UndefinedBranchTarget { kernel: String, label: String },
    DoubleAlloc { kernel: String, block_label: String },
    UseWithoutAlloc { kernel: String, block_label: String },
    WaitWithoutAlloc { kernel: String, block_label: String },
    DeallocWithoutAlloc { kernel: String, block_label: String },
    DeallocWithoutWait { kernel: String, block_label: String },
    LeakOnExit { kernel: String, block_label: String, missing_wait: bool },
    InfiniteLoopWithLiveTmem { kernel: String, block_label: String },
}

impl fmt::Display for TmemVerifyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for TmemVerifyError {}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum TmemInstr {
    Alloc { predicated: bool },
    AsyncUse,
    Wait { predicated: bool },
    Dealloc { predicated: bool },
    Branch,
    Return,
}

#[derive(Clone, Debug)]
struct BasicBlock {
    label: String,
    ops: Vec<TmemInstr>,
    succs: Vec<usize>,
}

fn strip_ptx_comments(src: &str) -> String {
    let bytes = src.as_bytes();
    let mut out = String::with_capacity(src.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
        } else if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(bytes.len());
        } else {
            out.push(bytes[i] as char);
            i += 1;
        }
    }
    out
}

fn extract_kernel_bodies(clean: &str) -> Result<Vec<(String, String)>, TmemVerifyError> {
    let mut kernels = Vec::new();
    let mut cursor = 0usize;
    let bytes = clean.as_bytes();

    while cursor < bytes.len() {
        let rest = &clean[cursor..];
        let next_kw = [".entry", ".func"]
            .iter()
            .filter_map(|kw| rest.find(kw).map(|pos| (pos, *kw)))
            .min_by_key(|&(pos, _)| pos);
        let Some((rel_pos, kw)) = next_kw else { break };
        let kw_start = cursor + rel_pos;
        if kw_start > 0 && (bytes[kw_start - 1].is_ascii_alphanumeric() || bytes[kw_start - 1] == b'_') {
            cursor = kw_start + kw.len();
            continue;
        }
        let after_kw = &clean[kw_start + kw.len()..];
        let brace_rel = after_kw.find('{');
        if let Some(s_pos) = after_kw.find(';') {
            if brace_rel.is_none_or(|b_pos| s_pos < b_pos) {
                cursor = kw_start + kw.len() + s_pos + 1;
                continue;
            }
        }
        let Some(b_pos) = brace_rel else { break };
        let header = after_kw[..b_pos].trim();
        let name = header.split('(').next().unwrap_or(header).split_whitespace().last().unwrap_or("<kernel>").to_string();

        let body_start = kw_start + kw.len() + b_pos + 1;
        let (mut depth, mut idx) = (1i32, body_start);
        while idx < bytes.len() && depth > 0 {
            if bytes[idx] == b'{' { depth += 1; } else if bytes[idx] == b'}' { depth -= 1; }
            idx += 1;
        }
        if depth != 0 {
            return Err(TmemVerifyError::UnbalancedBraces);
        }
        kernels.push((name, clean[body_start..idx - 1].to_string()));
        cursor = idx;
    }

    if kernels.is_empty() && !clean.trim().is_empty() {
        if clean.bytes().filter(|&b| b == b'{').count() != clean.bytes().filter(|&b| b == b'}').count() {
            return Err(TmemVerifyError::UnbalancedBraces);
        }
        kernels.push(("<ptx_snippet>".to_string(), clean.to_string()));
    }
    Ok(kernels)
}

fn strip_leading_labels(mut seg: &str) -> (Vec<String>, &str) {
    let mut labels = Vec::new();
    loop {
        seg = seg.trim_start();
        let Some(colon_pos) = seg.find(':') else { break };
        if seg.as_bytes().get(colon_pos + 1) == Some(&b':') {
            break;
        }
        let cand = seg[..colon_pos].trim();
        if cand.is_empty() || !cand.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'$') {
            break;
        }
        labels.push(cand.to_string());
        seg = &seg[colon_pos + 1..];
    }
    (labels, seg.trim())
}

#[derive(Clone, Debug)]
enum RawStmt {
    Alloc { predicated: bool },
    AsyncUse,
    Wait { predicated: bool },
    Dealloc { predicated: bool },
    Branch { target: String, predicated: bool },
    Return { predicated: bool },
    Other,
}

fn parse_raw_stmt(stmt: &str) -> RawStmt {
    let mut rest = stmt.trim();
    if rest.is_empty() {
        return RawStmt::Other;
    }
    let mut predicated = false;
    if rest.starts_with('@') {
        predicated = true;
        let split_at = rest.find(char::is_whitespace).unwrap_or(rest.len());
        rest = rest[split_at..].trim_start();
    }
    let op = rest.split_whitespace().next().unwrap_or("");
    if op.starts_with("tcgen05.alloc") {
        RawStmt::Alloc { predicated }
    } else if op.starts_with("tcgen05.wait") {
        RawStmt::Wait { predicated }
    } else if op.starts_with("tcgen05.dealloc") {
        RawStmt::Dealloc { predicated }
    } else if op.starts_with("tcgen05.mma") || op.starts_with("tcgen05.ld") || op.starts_with("tcgen05.st") || op.starts_with("tcgen05.cp") {
        RawStmt::AsyncUse
    } else if op == "bra" || op.starts_with("bra.") {
        let target = rest.split_whitespace().last().unwrap_or("").trim_end_matches(',').to_string();
        RawStmt::Branch { target, predicated }
    } else if op == "ret" || op.starts_with("ret.") || op == "exit" || op.starts_with("exit.") {
        RawStmt::Return { predicated }
    } else {
        RawStmt::Other
    }
}

fn apply_op_state(kernel: &str, block_label: &str, mut state: u8, op: TmemInstr) -> Result<u8, TmemVerifyError> {
    match op {
        TmemInstr::Alloc { predicated } => {
            if (state & (STATE_ALLOC_NEEDS_WAIT | STATE_ALLOC_WAITED)) != 0 {
                return Err(TmemVerifyError::DoubleAlloc { kernel: kernel.into(), block_label: block_label.into() });
            }
            state = if predicated { state | STATE_ALLOC_NEEDS_WAIT } else { STATE_ALLOC_NEEDS_WAIT };
        }
        TmemInstr::AsyncUse => {
            if (state & STATE_UNALLOC) != 0 {
                return Err(TmemVerifyError::UseWithoutAlloc { kernel: kernel.into(), block_label: block_label.into() });
            }
            state = STATE_ALLOC_NEEDS_WAIT;
        }
        TmemInstr::Wait { predicated } => {
            if !predicated && (state & STATE_UNALLOC) != 0 {
                return Err(TmemVerifyError::WaitWithoutAlloc { kernel: kernel.into(), block_label: block_label.into() });
            }
            if predicated {
                if (state & STATE_ALLOC_NEEDS_WAIT) != 0 { state |= STATE_ALLOC_WAITED; }
            } else {
                state = STATE_ALLOC_WAITED;
            }
        }
        TmemInstr::Dealloc { predicated } => {
            if (state & STATE_UNALLOC) != 0 {
                return Err(TmemVerifyError::DeallocWithoutAlloc { kernel: kernel.into(), block_label: block_label.into() });
            }
            if (state & STATE_ALLOC_NEEDS_WAIT) != 0 {
                return Err(TmemVerifyError::DeallocWithoutWait { kernel: kernel.into(), block_label: block_label.into() });
            }
            state = if predicated { STATE_UNALLOC | STATE_ALLOC_WAITED } else { STATE_UNALLOC };
        }
        TmemInstr::Branch | TmemInstr::Return => {}
    }
    Ok(state)
}

fn verify_single_kernel(kernel_name: &str, body: &str, report: &mut TmemCfgReport) -> Result<(), TmemVerifyError> {
    let flat: String = body.chars().map(|c| if c == '{' || c == '}' { ' ' } else { c }).collect();
    let mut items: Vec<(Vec<String>, RawStmt)> = Vec::new();
    for raw_seg in flat.split(';') {
        let (labels, rest) = strip_leading_labels(raw_seg);
        let stmt = parse_raw_stmt(rest);
        if !labels.is_empty() || !matches!(stmt, RawStmt::Other) || !rest.is_empty() {
            items.push((labels, stmt));
        }
    }
    if items.is_empty() {
        return Ok(());
    }

    let mut starts = vec![true; items.len()];
    for i in 1..items.len() {
        starts[i] = !items[i].0.is_empty() || matches!(items[i - 1].1, RawStmt::Branch { .. } | RawStmt::Return { .. });
    }

    let mut item_to_block = vec![0usize; items.len()];
    let mut blocks: Vec<BasicBlock> = Vec::new();
    let mut label_map: BTreeMap<String, usize> = BTreeMap::new();
    for (i, (labels, _)) in items.iter().enumerate() {
        if starts[i] {
            let b_idx = blocks.len();
            let label = labels.first().cloned().unwrap_or_else(|| format!("bb_{b_idx}"));
            blocks.push(BasicBlock { label, ops: Vec::new(), succs: Vec::new() });
        }
        let b_idx = blocks.len() - 1;
        item_to_block[i] = b_idx;
        for lbl in labels {
            label_map.insert(lbl.clone(), b_idx);
        }
    }

    let exit_node = blocks.len();
    blocks.push(BasicBlock { label: "<EXIT>".into(), ops: Vec::new(), succs: Vec::new() });

    for (i, (_, stmt)) in items.iter().enumerate() {
        let b_idx = item_to_block[i];
        let is_last = i + 1 == items.len() || starts[i + 1];
        let fallthrough = if i + 1 < items.len() { item_to_block[i + 1] } else { exit_node };
        match stmt {
            RawStmt::Alloc { predicated } => {
                report.alloc_sites += 1;
                blocks[b_idx].ops.push(TmemInstr::Alloc { predicated: *predicated });
                if is_last { blocks[b_idx].succs.push(fallthrough); }
            }
            RawStmt::AsyncUse => {
                blocks[b_idx].ops.push(TmemInstr::AsyncUse);
                if is_last { blocks[b_idx].succs.push(fallthrough); }
            }
            RawStmt::Wait { predicated } => {
                report.wait_sites += 1;
                blocks[b_idx].ops.push(TmemInstr::Wait { predicated: *predicated });
                if is_last { blocks[b_idx].succs.push(fallthrough); }
            }
            RawStmt::Dealloc { predicated } => {
                report.dealloc_sites += 1;
                blocks[b_idx].ops.push(TmemInstr::Dealloc { predicated: *predicated });
                if is_last { blocks[b_idx].succs.push(fallthrough); }
            }
            RawStmt::Branch { target, predicated } => {
                let Some(&target_idx) = label_map.get(target) else {
                    return Err(TmemVerifyError::UndefinedBranchTarget { kernel: kernel_name.into(), label: target.clone() });
                };
                blocks[b_idx].ops.push(TmemInstr::Branch);
                blocks[b_idx].succs.push(target_idx);
                if *predicated { blocks[b_idx].succs.push(fallthrough); }
            }
            RawStmt::Return { predicated } => {
                blocks[b_idx].ops.push(TmemInstr::Return);
                blocks[b_idx].succs.push(exit_node);
                if *predicated { blocks[b_idx].succs.push(fallthrough); }
            }
            RawStmt::Other => {
                if is_last { blocks[b_idx].succs.push(fallthrough); }
            }
        }
    }

    report.basic_block_count += exit_node;
    let mut preds = vec![Vec::new(); blocks.len()];
    for (u, blk) in blocks.iter().enumerate() {
        for &v in &blk.succs {
            preds[v].push(u);
        }
    }
    let mut can_reach_exit = vec![false; blocks.len()];
    let mut rev_q = VecDeque::from([exit_node]);
    can_reach_exit[exit_node] = true;
    while let Some(v) = rev_q.pop_front() {
        for &u in &preds[v] {
            if !can_reach_exit[u] {
                can_reach_exit[u] = true;
                rev_q.push_back(u);
            }
        }
    }

    let mut in_state = vec![0u8; blocks.len()];
    in_state[0] = STATE_UNALLOC;
    let mut worklist = VecDeque::from([0usize]);
    while let Some(b_idx) = worklist.pop_front() {
        if b_idx == exit_node {
            continue;
        }
        let mut cur = in_state[b_idx];
        for &op in &blocks[b_idx].ops {
            cur = apply_op_state(kernel_name, &blocks[b_idx].label, cur, op)?;
        }
        if (cur & (STATE_ALLOC_NEEDS_WAIT | STATE_ALLOC_WAITED)) != 0 && !can_reach_exit[b_idx] {
            return Err(TmemVerifyError::InfiniteLoopWithLiveTmem {
                kernel: kernel_name.into(),
                block_label: blocks[b_idx].label.clone(),
            });
        }
        for &succ in &blocks[b_idx].succs {
            if succ == exit_node && (cur & (STATE_ALLOC_NEEDS_WAIT | STATE_ALLOC_WAITED)) != 0 {
                return Err(TmemVerifyError::LeakOnExit {
                    kernel: kernel_name.into(),
                    block_label: blocks[b_idx].label.clone(),
                    missing_wait: (cur & STATE_ALLOC_NEEDS_WAIT) != 0,
                });
            }
            let merged = in_state[succ] | cur;
            if merged != in_state[succ] {
                in_state[succ] = merged;
                worklist.push_back(succ);
            }
        }
    }
    Ok(())
}

pub fn verify_tmem_balanced_cfg(ptx_source: &str) -> Result<TmemCfgReport, TmemVerifyError> {
    let clean = strip_ptx_comments(ptx_source);
    let kernels = extract_kernel_bodies(&clean)?;
    let mut report = TmemCfgReport {
        kernels_checked: kernels.len(),
        basic_block_count: 0,
        alloc_sites: 0,
        wait_sites: 0,
        dealloc_sites: 0,
        post_dominance_verified: true,
    };
    for (name, body) in &kernels {
        verify_single_kernel(name, body, &mut report)?;
    }
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepts_balanced_blackwell_tmem_and_rejects_early_exit_leak_missing_wait_or_double_alloc() {
        let ok_ptx = r#"
        .version 8.7
        .target sm_100a
        .visible .entry fa4_blackwell_fwd() {
            tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%taddr], 128;
            @%p_early bra L_CLEANUP;
            tcgen05.mma.cta_group::1.kind::f16 [%taddr], %desc_a, %desc_b, %idesc;
        L_CLEANUP:
            tcgen05.wait::ld.sync.aligned;
            tcgen05.dealloc.cta_group::1.sync.aligned.b32 %taddr, 128;
            ret;
        }
        "#;
        let rep = verify_tmem_balanced_cfg(ok_ptx).unwrap();
        assert_eq!((rep.kernels_checked, rep.alloc_sites, rep.wait_sites, rep.dealloc_sites), (1, 1, 1, 1));

        let leak_ptx = ".entry bad() { tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%t], 128; @!p bra L_EXIT; tcgen05.wait::ld.sync.aligned; tcgen05.dealloc.cta_group::1.sync.aligned.b32 %t, 128; ret; L_EXIT: ret; }";
        assert!(matches!(verify_tmem_balanced_cfg(leak_ptx), Err(TmemVerifyError::LeakOnExit { missing_wait: true, .. })));

        let no_wait = ".entry nw() { tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%t], 128; tcgen05.dealloc.cta_group::1.sync.aligned.b32 %t, 128; ret; }";
        assert!(matches!(verify_tmem_balanced_cfg(no_wait), Err(TmemVerifyError::DeallocWithoutWait { .. })));

        let loop_dbl = ".entry lp() { L_TOP: tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%t], 128; @p bra L_TOP; tcgen05.wait::ld.sync.aligned; tcgen05.dealloc.cta_group::1.sync.aligned.b32 %t, 128; ret; }";
        assert!(matches!(verify_tmem_balanced_cfg(loop_dbl), Err(TmemVerifyError::DoubleAlloc { .. })));
    }
}
