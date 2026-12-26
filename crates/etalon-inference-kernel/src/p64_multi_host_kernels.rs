// Copyright (c) 2026 Timothy Charles Holborn. Licensed under CC BY-NC-ND 4.0 during active development, transitioning to finite-recoupment commercial licensing (https://github.com/mediaprophet/license — free for natural persons; preserving moral and material interests under UDHR Art. 27(2) and ICESCR Art. 15(1)(c)).

//! Zero-heap, pure-integer Q16.16 reference kernels and hardened static WGSL bounded-loop
//! validator for all 9 `P64PrimitiveOp` variants (zero IEEE-754 tokens in Rust code).

#![forbid(unsafe_code)]

use super::{P64KernelError, Q16_ONE};

pub use super::p64_multi_host_wgsl::{
    wgsl_for_op, MAX_WGSL_LOOP_BOUND, MAX_WGSL_LOOP_NESTING, MAX_WGSL_WORKGROUP_INVOCATIONS,
    WGSL_OP_AUDIO_MEL_PROJ, WGSL_OP_GATED_DELTA_NET, WGSL_OP_GQA, WGSL_OP_MTP_DRAFT_HEAD,
    WGSL_OP_RMS_NORM, WGSL_OP_ROPE_NOPE, WGSL_OP_SWIGLU_DENSE, WGSL_OP_SWIGLU_MOE,
    WGSL_OP_VISION_PATCH_PROJ,
};
use super::p64_multi_host_wgsl::{
    parse_u32_lit, starts_with_assign_or_inc, validate_for_header, WgslCursor,
    MAX_FOR_HEADER_BYTES, MAX_IDENT_BYTES,
};

const TWO_PI_Q16: i64 = 411_775;

/// Canonical exponential RoPE inverse frequencies `round(65536 * 10000^(-2j/64))` for `j = 0..32`.
pub const ROPE_INV_FREQ_Q16: [i32; 32] = [
    65_536, 49_145, 36_854, 27_636, 20_724, 15_541, 11_654, 8_739,
    6_554, 4_915, 3_685, 2_764, 2_072, 1_554, 1_165, 874,
    655, 491, 369, 276, 207, 155, 117, 87,
    66, 49, 37, 28, 21, 16, 12, 9,
];

/// Pure-integer ceiling square root of a `u128`.
#[inline]
pub const fn isqrt_ceil_u128(n: u128) -> u64 {
    if n == 0 { return 0; }
    let shift = (128 - n.leading_zeros() + 1) / 2;
    let mut x = 1u128 << (if shift > 63 { 63 } else { shift });
    if x.saturating_mul(x) < n { x = u64::MAX as u128; }
    loop { let y = (x.saturating_add(n / x)) >> 1; if y >= x { break; } x = y; }
    let r = if x.saturating_mul(x) < n { x.saturating_add(1) } else { x };
    if r > u64::MAX as u128 { u64::MAX } else { r as u64 }
}

#[inline] const fn clamp_i64_i32(v: i64) -> i32 {
    if v > i32::MAX as i64 { i32::MAX } else if v < i32::MIN as i64 { i32::MIN } else { v as i32 }
}
#[inline] const fn q16_mul(a: i32, b: i32) -> i32 { clamp_i64_i32(((a as i64) * (b as i64)) >> 16) }
#[inline] const fn q16_div(a: i32, b: i32) -> i32 {
    if b == 0 { 0 } else { clamp_i64_i32(((a as i64) << 16) / (b as i64)) }
}

fn exp_neg_q16(x_q16: i32) -> i32 {
    if x_q16 >= 0 { return Q16_ONE; }
    let z = x_q16.max(-16 * Q16_ONE) >> 4;
    let (z2, z3) = (q16_mul(z, z), q16_mul(q16_mul(z, z), z));
    let z4 = q16_mul(z2, z2);
    let mut r = ((Q16_ONE as i64) + (z as i64) + ((z2 as i64) / 2) + ((z3 as i64) / 6) + ((z4 as i64) / 24))
        .clamp(0, Q16_ONE as i64) as i32;
    for _ in 0..4 { r = q16_mul(r, r); }
    r
}

fn sigmoid_q16(x: i32) -> i32 {
    if x >= 0 { let e = exp_neg_q16(-x); q16_div(Q16_ONE, Q16_ONE.saturating_add(e)) }
    else { let e = exp_neg_q16(x); q16_div(e, Q16_ONE.saturating_add(e)) }
}

fn cos_sin_q16(theta_q16: i32) -> (i32, i32) {
    const TWO_PI: i32 = 411_775;
    const PI: i32 = 205_887;
    const HALF_PI: i32 = 102_944;
    let mut t = theta_q16 % TWO_PI;
    if t > PI { t -= TWO_PI; } else if t < -PI { t += TWO_PI; }
    let neg_c = t > HALF_PI || t < -HALF_PI;
    if t > HALF_PI { t = PI - t; } else if t < -HALF_PI { t = -PI - t; }
    let (t2, t4) = (q16_mul(t, t), q16_mul(q16_mul(t, t), q16_mul(t, t)));
    let (t3, t5) = (q16_mul(t2, t), q16_mul(t4, t));
    let c = ((Q16_ONE as i64) - ((t2 as i64) / 2) + ((t4 as i64) / 24)).clamp(-Q16_ONE as i64, Q16_ONE as i64) as i32;
    let s = ((t as i64) - ((t3 as i64) / 6) + ((t5 as i64) / 120)).clamp(-Q16_ONE as i64, Q16_ONE as i64) as i32;
    (if neg_c { -c } else { c }, s)
}

fn ln_q16(mut x: i32) -> i32 {
    if x <= 0 { x = 1; }
    let mut k = 0i64;
    while x >= 2 * Q16_ONE { x >>= 1; k += 1; }
    while x < Q16_ONE { x <<= 1; k -= 1; }
    let y = q16_div(x - Q16_ONE, x + Q16_ONE);
    let y2 = q16_mul(y, y);
    let y3 = q16_mul(y2, y);
    let y5 = q16_mul(y3, y2);
    clamp_i64_i32(k * 45_426 + 2i64 * ((y as i64) + (y3 as i64) / 3 + (y5 as i64) / 5))
}

fn dot_q16(a: &[i32], b: &[i32]) -> Result<i32, P64KernelError> {
    if a.len() != b.len() { return Err(P64KernelError::DimensionMismatch); }
    let mut acc = 0i64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        acc = acc.checked_add(((x as i64) * (y as i64)) >> 16).ok_or(P64KernelError::ArithmeticOverflow)?;
    }
    Ok(clamp_i64_i32(acc))
}

/// 1. Grouped-Query Attention (`Gqa`) reference kernel in Q16.16 (max `seq_len <= 64`).
#[allow(clippy::too_many_arguments)]
pub fn eval_gqa_q16(qh: usize, kvh: usize, hd: usize, seq: usize, q: &[i32], k: &[i32], v: &[i32], out: &mut [i32]) -> Result<(), P64KernelError> {
    if qh == 0 || kvh == 0 || hd == 0 || hd > 64 || seq == 0 || seq > 64 { return Err(P64KernelError::InvalidGraphDimension); }
    let q_len = qh.checked_mul(hd).ok_or(P64KernelError::DimensionMismatch)?;
    let kv_len = kvh.checked_mul(seq).and_then(|n| n.checked_mul(hd)).ok_or(P64KernelError::DimensionMismatch)?;
    if q.len() != q_len || out.len() != q_len || k.len() != kv_len || v.len() != kv_len { return Err(P64KernelError::DimensionMismatch); }
    let (group, inv_sd) = ((qh / kvh).max(1), q16_div(Q16_ONE, (isqrt_ceil_u128((hd as u128) << 32) as i32).max(1)));
    let (mut scores, mut weights) = ([0i32; 64], [0i32; 64]);
    for hi in 0..qh {
        let kh = (hi / group).min(kvh - 1);
        let q_row = &q[hi * hd..(hi + 1) * hd];
        let mut max_s = i32::MIN;
        for (t, slot) in scores.iter_mut().enumerate().take(seq) {
            let kb = (kh * seq + t) * hd;
            *slot = q16_mul(dot_q16(q_row, &k[kb..kb + hd])?, inv_sd);
            if *slot > max_s { max_s = *slot; }
        }
        let mut den = 0i64;
        for t in 0..seq { let w = exp_neg_q16(scores[t].saturating_sub(max_s)); weights[t] = w; den = den.saturating_add(w as i64); }
        let den_i = clamp_i64_i32(den.max(1));
        for d in 0..hd {
            let mut acc = 0i64;
            for (t, &w) in weights.iter().enumerate().take(seq) { acc = acc.saturating_add(((w as i64) * (v[(kh * seq + t) * hd + d] as i64)) >> 16); }
            out[hi * hd + d] = q16_div(clamp_i64_i32(acc), den_i);
        }
    }
    Ok(())
}

/// 2. `GatedDeltaNet` recurrent state step kernel in Q16.16.
#[allow(clippy::too_many_arguments)]
pub fn eval_gated_delta_net_q16(hc: usize, sd: usize, decay_q16: i32, lr_q16: i32, key: &[i32], val: &[i32], query: &[i32], state: &mut [i32], out: &mut [i32]) -> Result<(), P64KernelError> {
    let hd = hc.checked_mul(sd).ok_or(P64KernelError::DimensionMismatch)?;
    let st_len = hd.checked_mul(sd).ok_or(P64KernelError::DimensionMismatch)?;
    if hd == 0 || key.len() != hd || val.len() != hd || query.len() != hd || state.len() != st_len || out.len() != hd { return Err(P64KernelError::DimensionMismatch); }
    let (dec, lr) = (decay_q16.clamp(0, Q16_ONE), lr_q16.clamp(0, Q16_ONE));
    for r in 0..hd {
        let (kb, sb) = ((r / sd) * sd, r * sd);
        let delta = val[r].saturating_sub(q16_mul(dec, dot_q16(&state[sb..sb + sd], &key[kb..kb + sd])?));
        let mut acc = 0i64;
        for j in 0..sd {
            let sn = q16_mul(dec, state[sb + j]).saturating_add(q16_mul(q16_mul(lr, delta), key[kb + j]));
            state[sb + j] = sn; acc = acc.saturating_add(((sn as i64) * (query[kb + j] as i64)) >> 16);
        }
        out[r] = clamp_i64_i32(acc);
    }
    Ok(())
}

/// 3. `SwiGLU_Dense` gated feed-forward kernel in Q16.16.
pub fn eval_swiglu_dense_q16(in_d: usize, out_d: usize, gate_scale_q16: i32, x: &[i32], w_gate: &[i32], w_up: &[i32], out: &mut [i32]) -> Result<(), P64KernelError> {
    let wl = out_d.checked_mul(in_d).ok_or(P64KernelError::DimensionMismatch)?;
    if wl == 0 || x.len() != in_d || w_gate.len() != wl || w_up.len() != wl || out.len() != out_d { return Err(P64KernelError::DimensionMismatch); }
    for (r, dst) in out.iter_mut().enumerate().take(out_d) {
        let b = r * in_d;
        let g = q16_mul(dot_q16(x, &w_gate[b..b + in_d])?, gate_scale_q16);
        *dst = q16_mul(q16_mul(g, sigmoid_q16(g)), dot_q16(x, &w_up[b..b + in_d])?);
    }
    Ok(())
}

/// 4. `SwiGLU_MoE` top-k routed expert kernel in Q16.16.
#[allow(clippy::too_many_arguments)]
pub fn eval_swiglu_moe_q16(in_d: usize, out_d: usize, ec: usize, x: &[i32], eids: &[u32], ew_q16: &[i32], w_gate: &[i32], w_up: &[i32], out: &mut [i32]) -> Result<(), P64KernelError> {
    let stride = out_d.checked_mul(in_d).ok_or(P64KernelError::DimensionMismatch)?;
    let tw = ec.checked_mul(stride).ok_or(P64KernelError::DimensionMismatch)?;
    if stride == 0 || x.len() != in_d || eids.len() != ew_q16.len() || w_gate.len() != tw || w_up.len() != tw || out.len() != out_d { return Err(P64KernelError::DimensionMismatch); }
    out.fill(0);
    for (&eid_u, &wt) in eids.iter().zip(ew_q16.iter()) {
        let eid = eid_u as usize;
        if eid >= ec { return Err(P64KernelError::InvalidGraphDimension); }
        let eb = eid * stride;
        for (r, dst) in out.iter_mut().enumerate().take(out_d) {
            let b = eb + r * in_d;
            let g = dot_q16(x, &w_gate[b..b + in_d])?;
            *dst = dst.saturating_add(q16_mul(wt, q16_mul(q16_mul(g, sigmoid_q16(g)), dot_q16(x, &w_up[b..b + in_d])?)));
        }
    }
    Ok(())
}

/// 5. `RMSNorm` kernel in Q16.16.
pub fn eval_rms_norm_q16(hd: usize, rc: usize, eps_q16: i32, x: &[i32], gamma: &[i32], out: &mut [i32]) -> Result<(), P64KernelError> {
    let total = rc.checked_mul(hd).ok_or(P64KernelError::DimensionMismatch)?;
    if total == 0 || x.len() != total || gamma.len() != hd || out.len() != total { return Err(P64KernelError::DimensionMismatch); }
    let eps = (eps_q16.max(1) as u128) << 16;
    for r in 0..rc {
        let b = r * hd;
        let mut sq = 0u128;
        for &xv in &x[b..b + hd] { let m = i64::from(xv).unsigned_abs() as u128; sq = sq.saturating_add(m.saturating_mul(m)); }
        let rms = isqrt_ceil_u128((sq / (hd as u128)).saturating_add(eps)).max(1) as i32;
        for j in 0..hd { out[b + j] = q16_mul(q16_div(x[b + j], rms), gamma[j]); }
    }
    Ok(())
}

/// 6. Partial `RoPE_NoPE` rotary/passthrough embedding kernel using `10000^(-2j/64)` inverse
/// frequencies and `i64` reduction modulo `TWO_PI_Q16` before narrowing to `i32`.
pub fn eval_rope_nope_q16(hc: usize, hd: usize, rd: usize, pos: u32, x: &[i32], out: &mut [i32]) -> Result<(), P64KernelError> {
    let total = hc.checked_mul(hd).ok_or(P64KernelError::DimensionMismatch)?;
    if total == 0 || x.len() != total || out.len() != total { return Err(P64KernelError::DimensionMismatch); }
    let pairs = rd.min(hd) / 2;
    if pairs > ROPE_INV_FREQ_Q16.len() { return Err(P64KernelError::InvalidGraphDimension); }
    for h in 0..hc {
        let b = h * hd;
        for j in 0..pairs {
            let theta_q16 = (((pos as i64) * (ROPE_INV_FREQ_Q16[j] as i64)) % TWO_PI_Q16) as i32;
            let (ca, sa) = cos_sin_q16(theta_q16);
            let (x0, x1) = (x[b + 2 * j], x[b + 2 * j + 1]);
            out[b + 2 * j] = q16_mul(x0, ca).saturating_sub(q16_mul(x1, sa));
            out[b + 2 * j + 1] = q16_mul(x0, sa).saturating_add(q16_mul(x1, ca));
        }
        out[b + pairs * 2..b + hd].copy_from_slice(&x[b + pairs * 2..b + hd]);
    }
    Ok(())
}

/// 7. `MTPDraftHead` multi-token speculative logit projection in Q16.16.
#[allow(clippy::too_many_arguments)]
pub fn eval_mtp_draft_head_q16(hd: usize, vd: usize, ds: usize, temp_inv_q16: i32, h_in: &[i32], w: &[i32], bias: &[i32], out: &mut [i32]) -> Result<(), P64KernelError> {
    let sv = ds.checked_mul(vd).ok_or(P64KernelError::DimensionMismatch)?;
    let (wl, hl) = (sv.checked_mul(hd).ok_or(P64KernelError::DimensionMismatch)?, ds.checked_mul(hd).ok_or(P64KernelError::DimensionMismatch)?);
    if sv == 0 || h_in.len() != hl || w.len() != wl || bias.len() != sv || out.len() != sv { return Err(P64KernelError::DimensionMismatch); }
    let inv_t = temp_inv_q16.max(0);
    for st in 0..ds {
        let hb = st * hd;
        for v in 0..vd {
            let oi = st * vd + v;
            out[oi] = q16_mul(bias[oi].saturating_add(dot_q16(&h_in[hb..hb + hd], &w[oi * hd..(oi + 1) * hd])?), inv_t);
        }
    }
    Ok(())
}

/// 8. `VisionPatchProj` linear patch embedding kernel in Q16.16.
#[allow(clippy::too_many_arguments)]
pub fn eval_vision_patch_proj_q16(pc: usize, pe: usize, od: usize, bias_scale_q16: i32, patches: &[i32], w: &[i32], bias: &[i32], out: &mut [i32]) -> Result<(), P64KernelError> {
    let pl = pc.checked_mul(pe).ok_or(P64KernelError::DimensionMismatch)?;
    let (wl, ol) = (od.checked_mul(pe).ok_or(P64KernelError::DimensionMismatch)?, pc.checked_mul(od).ok_or(P64KernelError::DimensionMismatch)?);
    if ol == 0 || patches.len() != pl || w.len() != wl || bias.len() != od || out.len() != ol { return Err(P64KernelError::DimensionMismatch); }
    for p in 0..pc {
        for c in 0..od {
            out[p * od + c] = dot_q16(&patches[p * pe..(p + 1) * pe], &w[c * pe..(c + 1) * pe])?.saturating_add(q16_mul(bias[c], bias_scale_q16));
        }
    }
    Ok(())
}

/// 9. `AudioMelProj` log-mel filterbank projection kernel in Q16.16.
#[allow(clippy::too_many_arguments)]
pub fn eval_audio_mel_proj_q16(fc: usize, mb: usize, od: usize, log_floor_q16: i32, mel: &[i32], w: &[i32], bias: &[i32], out: &mut [i32]) -> Result<(), P64KernelError> {
    let ml = fc.checked_mul(mb).ok_or(P64KernelError::DimensionMismatch)?;
    let (wl, ol) = (od.checked_mul(mb).ok_or(P64KernelError::DimensionMismatch)?, fc.checked_mul(od).ok_or(P64KernelError::DimensionMismatch)?);
    if ol == 0 || mel.len() != ml || w.len() != wl || bias.len() != od || out.len() != ol { return Err(P64KernelError::DimensionMismatch); }
    let floor = log_floor_q16.max(1);
    for f in 0..fc {
        for c in 0..od {
            let mut acc = 0i64;
            for j in 0..mb { acc = acc.saturating_add(((ln_q16(mel[f * mb + j].max(floor)) as i64) * (w[c * mb + j] as i64)) >> 16); }
            out[f * od + c] = clamp_i64_i32(acc).saturating_add(bias[c]);
        }
    }
    Ok(())
}


fn is_active_loop_var(stack: &[(usize, [u8; MAX_IDENT_BYTES], usize)], sp: usize, name: &[u8]) -> bool {
    stack[..sp].iter().any(|(_, buf, len)| &buf[..*len] == name)
}

/// Zero-heap static verifier over comment-stripped WGSL checking `@compute @workgroup_size(<=256)`,
/// single non-recursive `fn`, balanced braces, zero `while`/`loop`/`continuing`/`discard`,
/// strictly bounded `for` loops (`<= 256`, depth `<= 3`), zero loop-var mutation/aliasing,
/// and zero pointer-dereference writes (`*p = ...`).
pub fn validate_wgsl_bounded_loops(src: &str) -> Result<u32, P64KernelError> {
    if src.bytes().all(|c| c.is_ascii_whitespace()) { return Err(P64KernelError::EmptyPayload); }
    let (mut cur, mut id_buf, mut hdr_buf) = (WgslCursor::new(src.as_bytes()), [0u8; MAX_IDENT_BYTES], [0u8; MAX_FOR_HEADER_BYTES]);
    let (mut brace, mut loops, mut fn_count, mut compute_ok, mut wg_ok) = (0usize, 0u32, 0u32, false, false);
    let (mut cur_fn, mut cur_fn_len, mut sp) = ([0u8; MAX_IDENT_BYTES], 0usize, 0usize);
    let mut stack = [(0usize, [0u8; MAX_IDENT_BYTES], 0usize); MAX_WGSL_LOOP_NESTING];
    while let Some(ch) = cur.next_nc() {
        match ch {
            b'@' => {
                let Some(fc) = cur.skip_ws() else { return Err(P64KernelError::InvalidGraphDimension) };
                let alen = cur.read_ident(fc, &mut id_buf).ok_or(P64KernelError::InvalidGraphDimension)?;
                if &id_buf[..alen] == b"compute" { compute_ok = true; }
                else if &id_buf[..alen] == b"workgroup_size" {
                    if cur.skip_ws() != Some(b'(') { return Err(P64KernelError::InvalidGraphDimension); }
                    let hlen = cur.collect_paren_body(&mut hdr_buf).ok_or(P64KernelError::InvalidGraphDimension)?;
                    let (mut prod, mut cnt) = (1u32, 0usize);
                    for part in hdr_buf[..hlen].split(|&c| c == b',') {
                        let d = parse_u32_lit(part, false).filter(|&v| v > 0).ok_or(P64KernelError::InvalidGraphDimension)?;
                        prod = prod.checked_mul(d).filter(|&v| v <= MAX_WGSL_WORKGROUP_INVOCATIONS).ok_or(P64KernelError::InvalidGraphDimension)?;
                        cnt += 1;
                    }
                    if cnt == 0 || cnt > 3 { return Err(P64KernelError::InvalidGraphDimension); }
                    wg_ok = true;
                }
            }
            b'{' => brace += 1,
            b'}' => {
                if brace == 0 { return Err(P64KernelError::InvalidGraphDimension); }
                if sp > 0 && stack[sp - 1].0 == brace { sp -= 1; }
                brace -= 1;
            }
            b'+' | b'-' if sp > 0 => {
                let mut peek = cur;
                if peek.next_nc() == Some(ch) {
                    let mut tmp = [0u8; MAX_IDENT_BYTES];
                    if let Some(fc) = peek.skip_ws() {
                        if let Some(n) = peek.read_ident(fc, &mut tmp) {
                            if is_active_loop_var(&stack, sp, &tmp[..n]) { return Err(P64KernelError::InvalidGraphDimension); }
                        }
                    }
                }
            }
            b'&' if sp > 0 => {
                let mut peek = cur;
                if peek.next_nc() == Some(b'&') { cur = peek; continue; }
                let mut p = cur;
                let mut fc = p.skip_ws();
                while fc == Some(b'(') { fc = p.skip_ws(); }
                let mut tmp = [0u8; MAX_IDENT_BYTES];
                if let Some(c) = fc.and_then(|c| p.read_ident(c, &mut tmp)) {
                    if is_active_loop_var(&stack, sp, &tmp[..c]) { return Err(P64KernelError::InvalidGraphDimension); }
                }
            }
            b'*' => {
                let mut p = cur;
                let fc = p.skip_ws();
                if fc == Some(b'(') {
                    let mut depth = 1usize;
                    while let Some(c) = p.next_nc() {
                        if c == b'(' { depth += 1; } else if c == b')' { depth -= 1; if depth == 0 { break; } }
                    }
                    if depth == 0 {
                        let mut after = p;
                        while after.clone().skip_ws() == Some(b')') { let _ = after.skip_ws(); }
                        if starts_with_assign_or_inc(after) { return Err(P64KernelError::InvalidGraphDimension); }
                    }
                } else {
                    let mut tmp = [0u8; MAX_IDENT_BYTES];
                    if fc.and_then(|c| p.read_ident(c, &mut tmp)).is_some() {
                        let mut after = p;
                        while after.clone().skip_ws() == Some(b')') { let _ = after.skip_ws(); }
                        if starts_with_assign_or_inc(after) { return Err(P64KernelError::InvalidGraphDimension); }
                    }
                }
            }
            c if c.is_ascii_alphabetic() || c == b'_' => {
                let ilen = cur.read_ident(c, &mut id_buf).ok_or(P64KernelError::InvalidGraphDimension)?;
                let id = &id_buf[..ilen];
                match id {
                    b"while" | b"loop" | b"continuing" | b"discard" => return Err(P64KernelError::InvalidGraphDimension),
                    b"fn" => {
                        fn_count += 1;
                        if fn_count > 1 || brace != 0 { return Err(P64KernelError::InvalidGraphDimension); }
                        let fc = cur.skip_ws().ok_or(P64KernelError::InvalidGraphDimension)?;
                        cur_fn_len = cur.read_ident(fc, &mut cur_fn).ok_or(P64KernelError::InvalidGraphDimension)?;
                    }
                    b"for" => {
                        if cur.skip_ws() != Some(b'(') { return Err(P64KernelError::InvalidGraphDimension); }
                        let hlen = cur.collect_paren_body(&mut hdr_buf).ok_or(P64KernelError::InvalidGraphDimension)?;
                        let var = validate_for_header(&hdr_buf[..hlen]).ok_or(P64KernelError::InvalidGraphDimension)?;
                        if var.len() > MAX_IDENT_BYTES || sp >= MAX_WGSL_LOOP_NESTING || is_active_loop_var(&stack, sp, var) {
                            return Err(P64KernelError::InvalidGraphDimension);
                        }
                        if cur.skip_ws() != Some(b'{') { return Err(P64KernelError::InvalidGraphDimension); }
                        let mut vbuf = [0u8; MAX_IDENT_BYTES];
                        vbuf[..var.len()].copy_from_slice(var);
                        brace += 1; stack[sp] = (brace, vbuf, var.len()); sp += 1; loops += 1;
                    }
                    _ => {
                        if cur_fn_len > 0 && id == &cur_fn[..cur_fn_len] && cur.clone().skip_ws() == Some(b'(') {
                            return Err(P64KernelError::InvalidGraphDimension);
                        }
                        if sp > 0 && is_active_loop_var(&stack, sp, id) && starts_with_assign_or_inc(cur) {
                            return Err(P64KernelError::InvalidGraphDimension);
                        }
                    }
                }
            }
            _ => {}
        }
    }
    if cur.unclosed_cmt || brace != 0 || !compute_ok || !wg_ok || fn_count != 1 || loops == 0 {
        Err(P64KernelError::InvalidGraphDimension)
    } else { Ok(loops) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::P64PrimitiveOp::*;

    #[test]
    fn executes_all_nine_q16_kernels_and_validates_all_nine_wgsl_shaders_with_prism() {
        let mut gqa = [0i32; 8]; // qh=4, kvh=2, hd=2, seq=2 -> two distinct KV heads!
        let q = [Q16_ONE, 0, Q16_ONE, 0, 0, Q16_ONE, 0, Q16_ONE];
        let k = [Q16_ONE, 0, 0, Q16_ONE, Q16_ONE, 0, 0, Q16_ONE];
        let v = [Q16_ONE, 0, Q16_ONE * 2, 0, Q16_ONE * 10, 0, Q16_ONE * 20, 0];
        eval_gqa_q16(4, 2, 2, 2, &q, &k, &v, &mut gqa).unwrap();
        assert_eq!((gqa[0], gqa[4]), (gqa[2], gqa[6]));
        assert!(gqa[0] < Q16_ONE * 2 && gqa[4] > Q16_ONE * 10);

        let (mut st, mut gdn) = ([Q16_ONE, 0, 0, Q16_ONE], [0i32; 2]);
        eval_gated_delta_net_q16(1, 2, Q16_ONE / 2, Q16_ONE / 2, &[Q16_ONE, 0], &[Q16_ONE, Q16_ONE], &[Q16_ONE, Q16_ONE], &mut st, &mut gdn).unwrap();
        let (mut sw, mut moe) = ([0i32; 2], [0i32; 2]);
        eval_swiglu_dense_q16(2, 2, Q16_ONE, &[Q16_ONE, Q16_ONE], &[Q16_ONE, 0, 0, Q16_ONE], &[Q16_ONE, 0, 0, Q16_ONE], &mut sw).unwrap();
        eval_swiglu_moe_q16(2, 2, 2, &[Q16_ONE, Q16_ONE], &[0, 1], &[Q16_ONE / 2, Q16_ONE / 2], &[Q16_ONE; 8], &[Q16_ONE; 8], &mut moe).unwrap();
        let (mut rms, mut rope, mut rope_hi, mut mtp, mut vis, mut mel) = ([0i32; 2], [0i32; 4], [0i32; 4], [0i32; 2], [0i32; 2], [0i32; 1]);
        eval_rms_norm_q16(2, 1, 64, &[Q16_ONE * 2, Q16_ONE * 2], &[Q16_ONE, Q16_ONE], &mut rms).unwrap();
        eval_rope_nope_q16(1, 4, 2, 0, &[Q16_ONE, 0, Q16_ONE * 2, Q16_ONE * 3], &mut rope).unwrap();
        eval_rope_nope_q16(1, 4, 4, 100_000, &[Q16_ONE, 0, Q16_ONE, 0], &mut rope_hi).unwrap();
        assert!(rope_hi[0].abs() <= Q16_ONE && rope_hi[1].abs() <= Q16_ONE && (rope_hi[0] != rope_hi[2] || rope_hi[1] != rope_hi[3]));
        eval_mtp_draft_head_q16(2, 2, 1, Q16_ONE, &[Q16_ONE, 0], &[Q16_ONE, 0, 0, Q16_ONE], &[100, 200], &mut mtp).unwrap();
        eval_vision_patch_proj_q16(1, 2, 2, Q16_ONE, &[Q16_ONE, Q16_ONE], &[Q16_ONE, 0, 0, Q16_ONE], &[50, 75], &mut vis).unwrap();
        eval_audio_mel_proj_q16(1, 2, 1, 1, &[Q16_ONE * 2, Q16_ONE * 2], &[Q16_ONE, Q16_ONE], &[0], &mut mel).unwrap();
        assert!(gdn[0] != 0 && sw[0] > 0 && moe[0] > 0 && (rms[0] - Q16_ONE).abs() < 256);
        assert_eq!(rope, [Q16_ONE, 0, Q16_ONE * 2, Q16_ONE * 3]);
        assert!(mtp == [Q16_ONE + 100, 200] && vis == [Q16_ONE + 50, Q16_ONE + 75] && mel[0] > Q16_ONE);

        for op in [Gqa, GatedDeltaNet, SwiGluDense, SwiGluMoe, RmsNorm, RopeNope, MtpDraftHead, VisionPatchProj, AudioMelProj] {
            let wgsl = wgsl_for_op(op);
            assert!(validate_wgsl_bounded_loops(wgsl).unwrap() >= 1, "failed loop guard for {op:?}");
            let module = prism::front::wgsl::parse_str(wgsl).unwrap_or_else(|e| panic!("prism parse failed for {op:?}: {e:?}"));
            prism::valid::Validator::new(prism::valid::ValidationFlags::all(), prism::valid::Capabilities::default())
                .validate(&module).unwrap_or_else(|e| panic!("prism validate failed for {op:?}: {e:?}"));
        }
        assert!(WGSL_OP_GQA.contains("kh") && WGSL_OP_GQA.contains("max_s") && WGSL_OP_GQA.contains("arrayLength"));
        for bad in [
            "@compute @workgroup_size(64) fn m() { while (true) {} }",
            "@compute @workgroup_size(64) fn m() { for (var i: u32 = 0u; i < 257u; i = i + 1u) {} }",
            "@compute @workgroup_size(64) fn m() { for (var i: u32 = 0u; i < 4u; i = i + 1u) { i /*x*/ = 0u; } }",
            "@compute @workgroup_size(64) fn m() { for (var i: u32 = 0u; i < 4u; i = i + 1u) { i %= 2u; } }",
            "@compute @workgroup_size(64) fn m() { for (var i: u32 = 0u; i < 4u; i = i + 1u) { i >>= 1u; } }",
            "@compute @workgroup_size(64) fn m() { for (var i: u32 = 0u; i < 4u; i = i + 1u) { ++i; } }",
            "@compute @workgroup_size(64) fn m() { for (var i: u32 = 0u; i < 4u; i = i + 1u) { let p = &i; *p = 0u; } }",
            "@compute @workgroup_size(64) fn m() { for (var i: u32 = 0u; i < 4u; i = i + 1u) { let p = & (i); } }",
            "@compute @workgroup_size(64) fn m() { var x = 1u; let p = &x; (*p) = 0u; for (var i: u32 = 0u; i < 4u; i += 1u) {} }",
            "@compute @workgroup_size(64) fn m() { for (var i: u32 = 0u; i < 4u; i = i + 1u) { *(&i) = 0u; } }",
            "@compute @workgroup_size(64) fn m() { var x = 1u; (*(&x)) = 0u; for (var i: u32 = 0u; i < 4u; i += 1u) {} }",
            "@compute @workgroup_size(64) fn m() { var x = 1u; *( & ( x ) ) += 1u; for (var i: u32 = 0u; i < 4u; i += 1u) {} }",
            "@compute @workgroup_size(64) fn m() { m(); for (var i: u32 = 0u; i < 4u; i += 1u) {} }",
            "@compute @workgroup_size(64) fn m() { for (var i: u32 = 0u; i < 4u; i += 1u) {} } fn h() {}",
            "@compute @workgroup_size(512, 1, 1) fn m() { for (var i: u32 = 0u; i < 4u; i = i + 1u) {} }",
            "@compute @workgroup_size(64) fn m() { /* unclosed for (var i: u32 = 0u; i < 4u; i += 1u) {} }",
        ] { assert!(validate_wgsl_bounded_loops(bad).is_err(), "must reject: {bad}"); }
    }
}
