// Copyright (c) 2026 Timothy Charles Holborn. Licensed under CC BY-NC-ND 4.0 during active development, transitioning to finite-recoupment commercial licensing (https://github.com/mediaprophet/license — free for natural persons; preserving moral and material interests under UDHR Art. 27(2) and ICESCR Art. 15(1)(c)).

//! Bounded-loop WGSL compute shaders for all 9 `P64PrimitiveOp` variants.
//! Enforces explicit dimension rejection (no silent truncation), overflow-safe
//! `arrayLength` bounds checks, grouped-query head mapping with two-pass
//! max-subtracted softmax, and canonical exponential `10000^(-2j/64)` RoPE.

#![forbid(unsafe_code)]

use super::P64PrimitiveOp;

macro_rules! op_wgsl {
    ($fn_name:ident, $b:literal, $body:literal) => {
        concat!(
            $b,
            "@compute @workgroup_size(64, 1, 1)\nfn ",
            stringify!($fn_name),
            "(@builtin(global_invocation_id) gid: vec3<u32>) {\n",
            $body,
            "\n}"
        )
    };
}

pub const WGSL_OP_GQA: &str = op_wgsl!(
    gqa_main,
    "struct P { qh: u32, kvh: u32, hd: u32, seq: u32 }\n\
@group(0) @binding(0) var<uniform> p: P;\n\
@group(0) @binding(1) var<storage, read> q: array<f32>;\n\
@group(0) @binding(2) var<storage, read> k: array<f32>;\n\
@group(0) @binding(3) var<storage, read> v: array<f32>;\n\
@group(0) @binding(4) var<storage, read_write> o: array<f32>;\n",
    "let hd = p.hd;
let sq = p.seq;
if (hd == 0u || hd > 64u || sq == 0u || sq > 64u || p.kvh == 0u || p.qh == 0u) { return; }
let q_len = arrayLength(&q);
let k_len = arrayLength(&k);
let v_len = arrayLength(&v);
let o_len = arrayLength(&o);
if (p.qh > q_len / hd || p.qh > o_len / hd || p.kvh > (k_len / hd) / sq || p.kvh > (v_len / hd) / sq) { return; }
if (gid.x >= p.qh * hd) { return; }
let qh_idx = gid.x / hd;
let dim_idx = gid.x % hd;
let group = max(p.qh / max(p.kvh, 1u), 1u);
let kh = min(qh_idx / group, max(p.kvh, 1u) - 1u);
let qb = qh_idx * hd;
let inv_sd = inverseSqrt(f32(hd));
var max_s: f32 = 0.0;
var has_s: bool = false;
for (var t: u32 = 0u; t < 64u; t = t + 1u) {
    if (t < sq) {
        let k_base = (kh * sq + t) * hd;
        var d: f32 = 0.0;
        for (var j: u32 = 0u; j < 64u; j = j + 1u) {
            if (j < hd) {
                d = d + q[qb + j] * k[k_base + j];
            }
        }
        let score = d * inv_sd;
        if (!has_s || score > max_s) {
            max_s = score;
            has_s = true;
        }
    }
}
var acc: f32 = 0.0;
var den: f32 = 0.0;
for (var t: u32 = 0u; t < 64u; t = t + 1u) {
    if (t < sq) {
        let k_base = (kh * sq + t) * hd;
        var d: f32 = 0.0;
        for (var j: u32 = 0u; j < 64u; j = j + 1u) {
            if (j < hd) {
                d = d + q[qb + j] * k[k_base + j];
            }
        }
        let w = exp(clamp(d * inv_sd - max_s, -80.0, 0.0));
        den = den + w;
        let v_base = (kh * sq + t) * hd + dim_idx;
        acc = acc + w * v[v_base];
    }
}
o[gid.x] = acc / max(den, 0.000001);"
);

pub const WGSL_OP_GATED_DELTA_NET: &str = op_wgsl!(
    gdn_main,
    "struct P { dim: u32, hc: u32, decay_q16: i32, lr_q16: i32 }\n\
@group(0) @binding(0) var<uniform> p: P;\n\
@group(0) @binding(1) var<storage, read> k: array<f32>;\n\
@group(0) @binding(2) var<storage, read> v: array<f32>;\n\
@group(0) @binding(3) var<storage, read> q: array<f32>;\n\
@group(0) @binding(4) var<storage, read_write> s: array<f32>;\n\
@group(0) @binding(5) var<storage, read_write> o: array<f32>;\n",
    "let d = p.dim;
if (d == 0u || d > 64u || p.hc == 0u) { return; }
if (p.hc > arrayLength(&k) / d || p.hc > arrayLength(&v) / d || p.hc > arrayLength(&q) / d || p.hc > arrayLength(&o) / d || p.hc > (arrayLength(&s) / d) / d) { return; }
let r = gid.x;
if (r >= p.hc * d) { return; }
let dec = clamp(f32(p.decay_q16) * 0.0000152587890625, 0.0, 1.0);
let lr = clamp(f32(p.lr_q16) * 0.0000152587890625, 0.0, 1.0);
let kb = (r / d) * d;
let sb = r * d;
var dot_kv: f32 = 0.0;
for (var j: u32 = 0u; j < 64u; j = j + 1u) {
    if (j < d) { dot_kv = dot_kv + s[sb + j] * k[kb + j]; }
}
let del = v[r] - dec * dot_kv;
var acc: f32 = 0.0;
for (var j: u32 = 0u; j < 64u; j = j + 1u) {
    if (j < d) {
        let sn = dec * s[sb + j] + lr * del * k[kb + j];
        s[sb + j] = sn;
        acc = acc + sn * q[kb + j];
    }
}
o[r] = acc;"
);

pub const WGSL_OP_SWIGLU_DENSE: &str = op_wgsl!(
    swiglu_dense_main,
    "struct P { id: u32, od: u32, sc_q16: i32, pad: u32 }\n\
@group(0) @binding(0) var<uniform> p: P;\n\
@group(0) @binding(1) var<storage, read> x: array<f32>;\n\
@group(0) @binding(2) var<storage, read> wg: array<f32>;\n\
@group(0) @binding(3) var<storage, read> wu: array<f32>;\n\
@group(0) @binding(4) var<storage, read_write> o: array<f32>;\n",
    "let d = p.id;
if (d == 0u || d > 64u || p.od == 0u) { return; }
if (arrayLength(&x) < d || p.od > arrayLength(&wg) / d || p.od > arrayLength(&wu) / d || p.od > arrayLength(&o)) { return; }
if (gid.x >= p.od) { return; }
let b = gid.x * d;
var g: f32 = 0.0;
var u: f32 = 0.0;
for (var j: u32 = 0u; j < 64u; j = j + 1u) {
    if (j < d) { g = g + x[j] * wg[b + j]; u = u + x[j] * wu[b + j]; }
}
let gs = g * f32(p.sc_q16) * 0.0000152587890625;
o[gid.x] = (gs / (1.0 + exp(clamp(-gs, -80.0, 80.0)))) * u;"
);

pub const WGSL_OP_SWIGLU_MOE: &str = op_wgsl!(
    swiglu_moe_main,
    "struct P { id: u32, od: u32, ec: u32, tk: u32 }\n\
@group(0) @binding(0) var<uniform> p: P;\n\
@group(0) @binding(1) var<storage, read> x: array<f32>;\n\
@group(0) @binding(2) var<storage, read> eid: array<u32>;\n\
@group(0) @binding(3) var<storage, read> ew: array<i32>;\n\
@group(0) @binding(4) var<storage, read> wg: array<f32>;\n\
@group(0) @binding(5) var<storage, read> wu: array<f32>;\n\
@group(0) @binding(6) var<storage, read_write> o: array<f32>;\n",
    "let d = p.id;
let tk = p.tk;
if (d == 0u || d > 64u || p.od == 0u || p.ec == 0u || tk == 0u || tk > 16u) { return; }
if (arrayLength(&x) < d || arrayLength(&eid) < tk || arrayLength(&ew) < tk || p.ec > (arrayLength(&wg) / d) / p.od || p.ec > (arrayLength(&wu) / d) / p.od || arrayLength(&o) < p.od) { return; }
if (gid.x >= p.od) { return; }
var acc: f32 = 0.0;
for (var e: u32 = 0u; e < 16u; e = e + 1u) {
    if (e < tk && eid[e] < p.ec) {
        let b = (eid[e] * p.od + gid.x) * d;
        var g: f32 = 0.0;
        var u: f32 = 0.0;
        for (var j: u32 = 0u; j < 64u; j = j + 1u) {
            if (j < d) { g = g + x[j] * wg[b + j]; u = u + x[j] * wu[b + j]; }
        }
        acc = acc + (f32(ew[e]) * 0.0000152587890625) * (g / (1.0 + exp(clamp(-g, -80.0, 80.0)))) * u;
    }
}
o[gid.x] = acc;"
);

pub const WGSL_OP_RMS_NORM: &str = op_wgsl!(
    rms_norm_main,
    "struct P { hd: u32, rc: u32, eps_q16: i32, pad: u32 }\n\
@group(0) @binding(0) var<uniform> p: P;\n\
@group(0) @binding(1) var<storage, read> x: array<f32>;\n\
@group(0) @binding(2) var<storage, read> g: array<f32>;\n\
@group(0) @binding(3) var<storage, read_write> o: array<f32>;\n",
    "let d = p.hd;
if (d == 0u || d > 64u || p.rc == 0u) { return; }
if (p.rc > arrayLength(&x) / d || arrayLength(&g) < d || p.rc > arrayLength(&o) / d) { return; }
if (gid.x >= p.rc) { return; }
let b = gid.x * d;
var sq: f32 = 0.0;
for (var j: u32 = 0u; j < 64u; j = j + 1u) {
    if (j < d) { let v = x[b + j]; sq = sq + v * v; }
}
let inv = inverseSqrt(sq / f32(d) + max(f32(p.eps_q16) * 0.0000152587890625, 0.000001));
for (var j: u32 = 0u; j < 64u; j = j + 1u) {
    if (j < d) { o[b + j] = x[b + j] * inv * g[j]; }
}"
);

pub const WGSL_OP_ROPE_NOPE: &str = op_wgsl!(
    rope_nope_main,
    "struct P { hd: u32, rd: u32, hc: u32, pos: u32 }\n\
@group(0) @binding(0) var<uniform> p: P;\n\
@group(0) @binding(1) var<storage, read> x: array<f32>;\n\
@group(0) @binding(2) var<storage, read_write> o: array<f32>;\n\
var<private> ROPE_INV_FREQ_Q16: array<i32, 32> = array<i32, 32>(
    65536, 49145, 36854, 27636, 20724, 15541, 11654, 8739,
    6554, 4915, 3685, 2764, 2072, 1554, 1165, 874,
    655, 491, 369, 276, 207, 155, 117, 87,
    66, 49, 37, 28, 21, 16, 12, 9
);\n",
    "let d = p.hd;
if (d == 0u || d > 64u || p.hc == 0u || p.rd > 64u) { return; }
if (p.hc > arrayLength(&x) / d || p.hc > arrayLength(&o) / d) { return; }
if (gid.x >= p.hc) { return; }
let b = gid.x * d;
let pr = min(p.rd, d) / 2u;
for (var j: u32 = 0u; j < 32u; j = j + 1u) {
    if (j < pr) {
        let inv_freq = f32(ROPE_INV_FREQ_Q16[j]) * 0.0000152587890625;
        let a = f32(p.pos) * inv_freq;
        let ca = cos(a);
        let sa = sin(a);
        let x0 = x[b + 2u * j];
        let x1 = x[b + 2u * j + 1u];
        o[b + 2u * j] = x0 * ca - x1 * sa;
        o[b + 2u * j + 1u] = x0 * sa + x1 * ca;
    }
}
for (var k: u32 = 0u; k < 64u; k = k + 1u) {
    if (k >= pr * 2u && k < d) { o[b + k] = x[b + k]; }
}"
);

pub const WGSL_OP_MTP_DRAFT_HEAD: &str = op_wgsl!(
    mtp_draft_main,
    "struct P { hd: u32, vd: u32, ds: u32, ti_q16: i32 }\n\
@group(0) @binding(0) var<uniform> p: P;\n\
@group(0) @binding(1) var<storage, read> h: array<f32>;\n\
@group(0) @binding(2) var<storage, read> w: array<f32>;\n\
@group(0) @binding(3) var<storage, read> bi: array<f32>;\n\
@group(0) @binding(4) var<storage, read_write> o: array<f32>;\n",
    "let hd = p.hd;
let ds = p.ds;
if (hd == 0u || hd > 64u || p.vd == 0u || ds == 0u || ds > 16u) { return; }
if (ds > arrayLength(&h) / hd || ds > arrayLength(&bi) / p.vd || ds > arrayLength(&o) / p.vd || ds > (arrayLength(&w) / hd) / p.vd) { return; }
if (gid.x >= p.vd) { return; }
let ti = max(f32(p.ti_q16) * 0.0000152587890625, 0.0);
for (var st: u32 = 0u; st < 16u; st = st + 1u) {
    if (st < ds) {
        let oi = st * p.vd + gid.x;
        var acc = bi[oi];
        for (var j: u32 = 0u; j < 64u; j = j + 1u) {
            if (j < hd) { acc = acc + h[st * hd + j] * w[oi * hd + j]; }
        }
        o[oi] = acc * ti;
    }
}"
);

pub const WGSL_OP_VISION_PATCH_PROJ: &str = op_wgsl!(
    vision_patch_main,
    "struct P { pc: u32, pe: u32, od: u32, bs_q16: i32 }\n\
@group(0) @binding(0) var<uniform> p: P;\n\
@group(0) @binding(1) var<storage, read> pt: array<f32>;\n\
@group(0) @binding(2) var<storage, read> w: array<f32>;\n\
@group(0) @binding(3) var<storage, read> bi: array<f32>;\n\
@group(0) @binding(4) var<storage, read_write> o: array<f32>;\n",
    "let pe = p.pe;
if (p.pc == 0u || pe == 0u || pe > 64u || p.od == 0u) { return; }
if (p.pc > arrayLength(&pt) / pe || p.od > arrayLength(&w) / pe || arrayLength(&bi) < p.od || p.pc > arrayLength(&o) / p.od) { return; }
if (gid.x >= p.pc * p.od) { return; }
let pid = gid.x / p.od;
let oc = gid.x % p.od;
var acc: f32 = 0.0;
for (var j: u32 = 0u; j < 64u; j = j + 1u) {
    if (j < pe) { acc = acc + pt[pid * pe + j] * w[oc * pe + j]; }
}
o[gid.x] = acc + bi[oc] * (f32(p.bs_q16) * 0.0000152587890625);"
);

pub const WGSL_OP_AUDIO_MEL_PROJ: &str = op_wgsl!(
    audio_mel_main,
    "struct P { fc: u32, mb: u32, od: u32, lf_q16: i32 }\n\
@group(0) @binding(0) var<uniform> p: P;\n\
@group(0) @binding(1) var<storage, read> m: array<f32>;\n\
@group(0) @binding(2) var<storage, read> w: array<f32>;\n\
@group(0) @binding(3) var<storage, read> bi: array<f32>;\n\
@group(0) @binding(4) var<storage, read_write> o: array<f32>;\n",
    "let mb = p.mb;
if (p.fc == 0u || mb == 0u || mb > 64u || p.od == 0u) { return; }
if (p.fc > arrayLength(&m) / mb || p.od > arrayLength(&w) / mb || arrayLength(&bi) < p.od || p.fc > arrayLength(&o) / p.od) { return; }
if (gid.x >= p.fc * p.od) { return; }
let fid = gid.x / p.od;
let oc = gid.x % p.od;
let lf = max(f32(p.lf_q16) * 0.0000152587890625, 0.000001);
var acc: f32 = 0.0;
for (var j: u32 = 0u; j < 64u; j = j + 1u) {
    if (j < mb) { acc = acc + log(max(m[fid * mb + j], lf)) * w[oc * mb + j]; }
}
o[gid.x] = acc + bi[oc];"
);

/// Returns the zero-heap bounded-loop WGSL compute shader for any of the 9 [`P64PrimitiveOp`] variants.
#[inline]
pub const fn wgsl_for_op(op: P64PrimitiveOp) -> &'static str {
    match op {
        P64PrimitiveOp::Gqa => WGSL_OP_GQA,
        P64PrimitiveOp::GatedDeltaNet => WGSL_OP_GATED_DELTA_NET,
        P64PrimitiveOp::SwiGluDense => WGSL_OP_SWIGLU_DENSE,
        P64PrimitiveOp::SwiGluMoe => WGSL_OP_SWIGLU_MOE,
        P64PrimitiveOp::RmsNorm => WGSL_OP_RMS_NORM,
        P64PrimitiveOp::RopeNope => WGSL_OP_ROPE_NOPE,
        P64PrimitiveOp::MtpDraftHead => WGSL_OP_MTP_DRAFT_HEAD,
        P64PrimitiveOp::VisionPatchProj => WGSL_OP_VISION_PATCH_PROJ,
        P64PrimitiveOp::AudioMelProj => WGSL_OP_AUDIO_MEL_PROJ,
    }
}

pub(crate) const MAX_IDENT_BYTES: usize = 64;
pub(crate) const MAX_FOR_HEADER_BYTES: usize = 256;
pub const MAX_WGSL_LOOP_BOUND: u32 = 256;
pub const MAX_WGSL_LOOP_NESTING: usize = 3;
pub const MAX_WGSL_WORKGROUP_INVOCATIONS: u32 = 256;

/// Zero-heap comment-stripping byte cursor replacing `//` and nested `/* */` comments with `b' '`.
#[derive(Copy, Clone)]
pub(crate) struct WgslCursor<'a> { bytes: &'a [u8], pos: usize, pub(crate) unclosed_cmt: bool }

impl<'a> WgslCursor<'a> {
    pub(crate) const fn new(bytes: &'a [u8]) -> Self { Self { bytes, pos: 0, unclosed_cmt: false } }
    pub(crate) fn next_nc(&mut self) -> Option<u8> {
        let b = self.bytes;
        if self.pos >= b.len() { return None; }
        if b.get(self.pos..self.pos + 2) == Some(b"//") {
            self.pos += 2;
            while self.pos < b.len() && b[self.pos] != b'\n' { self.pos += 1; }
            return Some(b' ');
        }
        if b.get(self.pos..self.pos + 2) == Some(b"/*") {
            let mut depth = 1usize;
            self.pos += 2;
            while self.pos < b.len() && depth > 0 {
                if b.get(self.pos..self.pos + 2) == Some(b"/*") { depth += 1; self.pos += 2; }
                else if b.get(self.pos..self.pos + 2) == Some(b"*/") { depth -= 1; self.pos += 2; }
                else { self.pos += 1; }
            }
            if depth != 0 { self.unclosed_cmt = true; return None; }
            return Some(b' ');
        }
        let ch = b[self.pos];
        self.pos += 1;
        Some(ch)
    }
    pub(crate) fn skip_ws(&mut self) -> Option<u8> {
        while let Some(c) = self.next_nc() { if !c.is_ascii_whitespace() { return Some(c); } }
        None
    }
    pub(crate) fn read_ident(&mut self, first: u8, buf: &mut [u8; MAX_IDENT_BYTES]) -> Option<usize> {
        if !(first.is_ascii_alphabetic() || first == b'_') { return None; }
        buf[0] = first;
        let mut len = 1usize;
        loop {
            let mut peek = *self;
            let Some(c) = peek.next_nc() else { break };
            if !(c.is_ascii_alphanumeric() || c == b'_') { break; }
            if len >= MAX_IDENT_BYTES { return None; }
            buf[len] = c; len += 1; *self = peek;
        }
        Some(len)
    }
    pub(crate) fn collect_paren_body(&mut self, out: &mut [u8; MAX_FOR_HEADER_BYTES]) -> Option<usize> {
        let (mut pd, mut len) = (1usize, 0usize);
        while let Some(c) = self.next_nc() {
            if c == b'(' { pd += 1; } else if c == b')' { pd -= 1; if pd == 0 { return Some(len); } }
            if len >= MAX_FOR_HEADER_BYTES { return None; }
            out[len] = c; len += 1;
        }
        None
    }
}

pub(crate) fn starts_with_assign_or_inc(mut cur: WgslCursor<'_>) -> bool {
    let Some(c0) = cur.skip_ws() else { return false };
    let c1 = cur.next_nc();
    let c2 = if matches!((c0, c1), (b'<', Some(b'<')) | (b'>', Some(b'>'))) { cur.next_nc() } else { None };
    match (c0, c1, c2) {
        (b'=', Some(b'='), _) => false,
        (b'=', _, _) | (b'+', Some(b'=' | b'+'), _) | (b'-', Some(b'=' | b'-'), _)
        | (b'*' | b'/' | b'%' | b'&' | b'|' | b'^', Some(b'='), _)
        | (b'<', Some(b'<'), Some(b'=')) | (b'>', Some(b'>'), Some(b'=')) => true,
        _ => false,
    }
}

fn parse_ident_slice(b: &[u8], mut i: usize) -> Option<(&[u8], usize)> {
    while i < b.len() && b[i].is_ascii_whitespace() { i += 1; }
    let s = i;
    if i >= b.len() || !(b[i].is_ascii_alphabetic() || b[i] == b'_') { return None; }
    i += 1;
    while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') { i += 1; }
    Some((&b[s..i], i))
}

pub(crate) fn parse_u32_lit(mut s: &[u8], require_u: bool) -> Option<u32> {
    while let Some(&f) = s.first() { if f.is_ascii_whitespace() { s = &s[1..]; } else { break; } }
    while let Some(&l) = s.last() { if l.is_ascii_whitespace() { s = &s[..s.len() - 1]; } else { break; } }
    let d = if require_u { s.strip_suffix(b"u")? } else { s.strip_suffix(b"u").or_else(|| s.strip_suffix(b"i")).unwrap_or(s) };
    if d.is_empty() || !d.iter().all(|c| c.is_ascii_digit()) { return None; }
    let mut acc = 0u32;
    for &c in d { acc = acc.checked_mul(10)?.checked_add(u32::from(c - b'0'))?; }
    Some(acc)
}

pub(crate) fn validate_for_header(header: &[u8]) -> Option<&[u8]> {
    let mut parts = header.split(|&c| c == b';');
    let (init, cond, step, None) = (parts.next()?, parts.next()?, parts.next()?, parts.next()) else { return None; };
    let (kw, p) = parse_ident_slice(init, 0)?;
    let (var, mut p) = parse_ident_slice(init, p)?;
    if kw != b"var" { return None; }
    while p < init.len() && init[p].is_ascii_whitespace() { p += 1; }
    if init.get(p) != Some(&b':') { return None; }
    let (ty, mut p) = parse_ident_slice(init, p + 1)?;
    while p < init.len() && init[p].is_ascii_whitespace() { p += 1; }
    if ty != b"u32" || init.get(p) != Some(&b'=') || parse_u32_lit(&init[p + 1..], true) != Some(0) { return None; }
    let (cv, mut p) = parse_ident_slice(cond, 0)?;
    while p < cond.len() && cond[p].is_ascii_whitespace() { p += 1; }
    let bound = parse_u32_lit(&cond[p + 1..], true)?;
    if cv != var || cond.get(p) != Some(&b'<') || bound == 0 || bound > MAX_WGSL_LOOP_BOUND { return None; }
    let (sv, mut p) = parse_ident_slice(step, 0)?;
    while p < step.len() && step[p].is_ascii_whitespace() { p += 1; }
    if sv != var { return None; }
    if step.get(p..p + 2) == Some(b"+=") { (parse_u32_lit(&step[p + 2..], true) == Some(1)).then_some(var) }
    else if step.get(p) == Some(&b'=') {
        let (rv, mut p) = parse_ident_slice(step, p + 1)?;
        while p < step.len() && step[p].is_ascii_whitespace() { p += 1; }
        (rv == var && step.get(p) == Some(&b'+') && parse_u32_lit(&step[p + 1..], true) == Some(1)).then_some(var)
    } else { None }
}
