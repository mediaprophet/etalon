// Copyright (c) 2026 Timothy Charles Holborn. Licensed under CC BY-NC-ND 4.0

//! Zero-trust certified WESL effect-node IR (`surface.wesl_graph`).
//! Validates DAG budgets, pin types, acyclicity, and static safety (zero storage/texture
//! writes, zero loops, zero sin/fract hashing, safe pow bases, guarded smoothstep), emits
//! deterministic pure WGSL, computes a 32-byte BLAKE3 cache key, and validates via Prism.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

pub const MAX_GRAPH_NODES: usize = 64;
pub const MAX_GRAPH_EDGES: usize = 128;
pub const MAX_TEXTURE_SAMPLES: usize = 4;
pub const MAX_EST_INSTRUCTIONS: usize = 256;
pub const WESL_GRAPH_CACHE_SCHEMA: &str = "surface.wesl_graph.v1";

const RESERVED_KEYWORDS: &[&str] = &[
    "alias", "break", "case", "const", "const_assert", "continue", "continuing", "default",
    "diagnostic", "discard", "else", "enable", "false", "fn", "for", "if", "let", "loop",
    "override", "requires", "return", "struct", "switch", "true", "var", "while", "uniform",
    "storage", "workgroup", "private", "function", "in", "out", "inout", "attribute", "varying",
    "precision", "highp", "mediump", "lowp", "void", "main", "sampler", "sampler2D", "texture2D",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeslValueType { Scalar, Vec2, Vec3, Vec4 }

impl WeslValueType {
    pub const fn wgsl_name(self) -> &'static str {
        match self {
            Self::Scalar => "f32",
            Self::Vec2 => "vec2<f32>",
            Self::Vec3 => "vec3<f32>",
            Self::Vec4 => "vec4<f32>",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum WeslNodeKind {
    ConstVec4([f32; 4]), UvInput, TimeInput, NormalInput, ViewDirInput,
    SampleAlbedo { uv: u32 }, Add { a: u32, b: u32 }, Sub { a: u32, b: u32 }, Mul { a: u32, b: u32 },
    Mix { a: u32, b: u32, t: u32 }, Clamp { x: u32, lo: u32, hi: u32 }, Saturate { x: u32 },
    Smoothstep { edge0: u32, edge1: u32, x: u32 }, Dot { a: u32, b: u32 },
    FresnelSchlick { normal: u32, view_dir: u32, f0: u32 }, IntegerNoise2D { uv: u32, seed: u32 },
    OutputColor { src: u32 }, OutputRoughness { src: u32 }, OutputEmissive { src: u32 },
}

impl WeslNodeKind {
    fn input_refs(&self) -> [Option<u32>; 3] {
        use WeslNodeKind::*;
        match *self {
            ConstVec4(_) | UvInput | TimeInput | NormalInput | ViewDirInput => [None, None, None],
            SampleAlbedo { uv } | Saturate { x: uv } | IntegerNoise2D { uv, .. }
            | OutputColor { src: uv } | OutputRoughness { src: uv } | OutputEmissive { src: uv } => [Some(uv), None, None],
            Add { a, b } | Sub { a, b } | Mul { a, b } | Dot { a, b } => [Some(a), Some(b), None],
            Mix { a, b, t } => [Some(a), Some(b), Some(t)],
            Clamp { x, lo, hi } => [Some(x), Some(lo), Some(hi)],
            Smoothstep { edge0, edge1, x } => [Some(edge0), Some(edge1), Some(x)],
            FresnelSchlick { normal, view_dir, f0 } => [Some(normal), Some(view_dir), Some(f0)],
        }
    }

    const fn est_instructions(&self) -> usize {
        match *self {
            Self::Mix { .. } | Self::Clamp { .. } | Self::Dot { .. } => 2,
            Self::Smoothstep { .. } => 6, Self::FresnelSchlick { .. } => 7,
            Self::SampleAlbedo { .. } => 8, Self::IntegerNoise2D { .. } => 12,
            _ => 1,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct WeslEffectGraph { pub name: String, pub nodes: Vec<WeslNodeKind> }

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WeslGraphRejectReason {
    EmptyGraph,
    BudgetExceeded { metric: &'static str, actual: usize, limit: usize },
    OutOfBoundsNodeRef { node: usize, target: u32, node_count: usize },
    CycleDetected,
    TypeMismatch { node: usize, pin: &'static str, expected: &'static str, actual: &'static str },
    NonFiniteConstant { node: usize }, DuplicateOutput { kind: &'static str }, MissingOutputColor,
    ForbiddenConstruct { detail: String }, ReservedKeyword { name: String },
    PrismParse(String), PrismValidation(String), GlslEs300Emit(String),
}

impl fmt::Display for WeslGraphRejectReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyGraph => write!(f, "WESL effect graph is empty"),
            Self::BudgetExceeded { metric, actual, limit } => write!(f, "budget exceeded for {metric}: {actual} > {limit}"),
            Self::OutOfBoundsNodeRef { node, target, node_count } => write!(f, "node {node} references out-of-bounds target {target} (len {node_count})"),
            Self::CycleDetected => write!(f, "cycle detected in WESL effect graph"),
            Self::TypeMismatch { node, pin, expected, actual } => write!(f, "type mismatch at node {node} pin {pin}: expected {expected}, got {actual}"),
            Self::NonFiniteConstant { node } => write!(f, "non-finite constant at node {node}"),
            Self::DuplicateOutput { kind } => write!(f, "duplicate output node: {kind}"),
            Self::MissingOutputColor => write!(f, "graph must contain an OutputColor node"),
            Self::ForbiddenConstruct { detail } => write!(f, "forbidden construct: {detail}"),
            Self::ReservedKeyword { name } => write!(f, "reserved keyword identifier: {name}"),
            Self::PrismParse(msg) => write!(f, "Prism WGSL parse error: {msg}"),
            Self::PrismValidation(msg) => write!(f, "Prism validation error: {msg}"),
            Self::GlslEs300Emit(msg) => write!(f, "GLSL ES 300 emission error: {msg}"),
        }
    }
}

impl std::error::Error for WeslGraphRejectReason {}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CertifiedWeslGraph {
    pub name: String, pub wgsl: String, pub glsl_es300: Option<String>, pub cache_key: [u8; 32],
    pub topo_order: Vec<usize>, pub node_count: usize, pub edge_count: usize,
    pub texture_sample_count: usize, pub estimated_instructions: usize,
    pub prism_validated: bool, pub has_roughness_output: bool, pub has_emissive_output: bool,
}

fn fmt_f32(v: f32) -> String {
    format!("{:?}", if v == 0.0 { 0.0 } else { v })
}

fn validate_graph_name(name: &str) -> Result<(), WeslGraphRejectReason> {
    let mut chars = name.chars();
    let Some(first) = chars.next() else {
        return Err(WeslGraphRejectReason::ForbiddenConstruct { detail: "graph name must not be empty".into() });
    };
    if !(first.is_alphabetic() || first == '_') || !chars.all(|c| c.is_alphanumeric() || c == '_') {
        return Err(WeslGraphRejectReason::ForbiddenConstruct { detail: format!("invalid graph name `{name}`") });
    }
    if RESERVED_KEYWORDS.contains(&name) {
        return Err(WeslGraphRejectReason::ReservedKeyword { name: name.into() });
    }
    Ok(())
}

fn check_static_wgsl_safety(wgsl: &str) -> Result<(), WeslGraphRejectReason> {
    const FORBIDDEN: &[&str] = &["var<storage", "textureStore", "sin(", "fract(", "while(", "while (", "for(", "for (", "loop{", "loop {"];
    for needle in FORBIDDEN {
        if wgsl.contains(needle) {
            return Err(WeslGraphRejectReason::ForbiddenConstruct { detail: format!("emitted WGSL contains forbidden token `{needle}`") });
        }
    }
    Ok(())
}

fn kahn_topo_sort(nodes: &[WeslNodeKind]) -> Result<Vec<usize>, WeslGraphRejectReason> {
    let n = nodes.len();
    let mut in_degree = vec![0usize; n];
    let mut dependents: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (idx, node) in nodes.iter().enumerate() {
        for target in node.input_refs().into_iter().flatten() {
            let t = target as usize;
            if t >= n {
                return Err(WeslGraphRejectReason::OutOfBoundsNodeRef { node: idx, target, node_count: n });
            }
            dependents[t].push(idx);
            in_degree[idx] += 1;
        }
    }
    let mut ready: BTreeSet<usize> = in_degree.iter().enumerate().filter(|(_, &d)| d == 0).map(|(i, _)| i).collect();
    let mut order = Vec::with_capacity(n);
    while let Some(cur) = ready.pop_first() {
        order.push(cur);
        for &dep in &dependents[cur] {
            in_degree[dep] -= 1;
            if in_degree[dep] == 0 {
                ready.insert(dep);
            }
        }
    }
    if order.len() != n { return Err(WeslGraphRejectReason::CycleDetected); }
    Ok(order)
}

fn check_node_type(idx: usize, node: &WeslNodeKind, types: &[Option<WeslValueType>]) -> Result<WeslValueType, WeslGraphRejectReason> {
    let ty = |r: u32| types[r as usize].expect("topological order guarantees typed input");
    let expect = |pin: &'static str, actual: WeslValueType, exp: WeslValueType| {
        if actual == exp { Ok(()) } else {
            Err(WeslGraphRejectReason::TypeMismatch { node: idx, pin, expected: exp.wgsl_name(), actual: actual.wgsl_name() })
        }
    };
    match *node {
        WeslNodeKind::ConstVec4(v) => {
            if !v.iter().all(|c| c.is_finite()) { return Err(WeslGraphRejectReason::NonFiniteConstant { node: idx }); }
            Ok(WeslValueType::Vec4)
        }
        WeslNodeKind::UvInput => Ok(WeslValueType::Vec2),
        WeslNodeKind::TimeInput => Ok(WeslValueType::Scalar),
        WeslNodeKind::NormalInput | WeslNodeKind::ViewDirInput => Ok(WeslValueType::Vec3),
        WeslNodeKind::SampleAlbedo { uv } => { expect("uv", ty(uv), WeslValueType::Vec2)?; Ok(WeslValueType::Vec4) }
        WeslNodeKind::Add { a, b } | WeslNodeKind::Sub { a, b } => { let ta = ty(a); expect("b", ty(b), ta)?; Ok(ta) }
        WeslNodeKind::Mul { a, b } => {
            let (ta, tb) = (ty(a), ty(b));
            if ta == tb || tb == WeslValueType::Scalar { Ok(ta) }
            else if ta == WeslValueType::Scalar { Ok(tb) }
            else { Err(WeslGraphRejectReason::TypeMismatch { node: idx, pin: "b", expected: ta.wgsl_name(), actual: tb.wgsl_name() }) }
        }
        WeslNodeKind::Mix { a, b, t } => {
            let (ta, tb, tt) = (ty(a), ty(b), ty(t));
            expect("b", tb, ta)?;
            if tt != WeslValueType::Scalar && tt != ta {
                return Err(WeslGraphRejectReason::TypeMismatch { node: idx, pin: "t", expected: "f32 or matching vector", actual: tt.wgsl_name() });
            }
            Ok(ta)
        }
        WeslNodeKind::Clamp { x, lo, hi } => { let tx = ty(x); expect("lo", ty(lo), tx)?; expect("hi", ty(hi), tx)?; Ok(tx) }
        WeslNodeKind::Saturate { x } => Ok(ty(x)),
        WeslNodeKind::Smoothstep { edge0, edge1, x } => { let te = ty(edge0); expect("edge1", ty(edge1), te)?; expect("x", ty(x), te)?; Ok(te) }
        WeslNodeKind::Dot { a, b } => {
            let ta = ty(a);
            if ta == WeslValueType::Scalar {
                return Err(WeslGraphRejectReason::TypeMismatch { node: idx, pin: "a", expected: "vec2/vec3/vec4", actual: ta.wgsl_name() });
            }
            expect("b", ty(b), ta)?;
            Ok(WeslValueType::Scalar)
        }
        WeslNodeKind::FresnelSchlick { normal, view_dir, f0 } => {
            expect("normal", ty(normal), WeslValueType::Vec3)?;
            expect("view_dir", ty(view_dir), WeslValueType::Vec3)?;
            let tf0 = ty(f0);
            if tf0 != WeslValueType::Scalar && tf0 != WeslValueType::Vec3 {
                return Err(WeslGraphRejectReason::TypeMismatch { node: idx, pin: "f0", expected: "f32 or vec3<f32>", actual: tf0.wgsl_name() });
            }
            Ok(tf0)
        }
        WeslNodeKind::IntegerNoise2D { uv, .. } => { expect("uv", ty(uv), WeslValueType::Vec2)?; Ok(WeslValueType::Scalar) }
        WeslNodeKind::OutputColor { src } | WeslNodeKind::OutputEmissive { src } => {
            let ts = ty(src);
            if ts != WeslValueType::Vec3 && ts != WeslValueType::Vec4 {
                return Err(WeslGraphRejectReason::TypeMismatch { node: idx, pin: "src", expected: "vec3<f32> or vec4<f32>", actual: ts.wgsl_name() });
            }
            Ok(if matches!(node, WeslNodeKind::OutputColor { .. }) { WeslValueType::Vec4 } else { WeslValueType::Vec3 })
        }
        WeslNodeKind::OutputRoughness { src } => { expect("src", ty(src), WeslValueType::Scalar)?; Ok(WeslValueType::Scalar) }
    }
}

fn vec_consts(vt: WeslValueType) -> (&'static str, &'static str, &'static str) {
    match vt {
        WeslValueType::Scalar => ("0.0", "1.0", "1.0e-6"),
        WeslValueType::Vec2 => ("vec2<f32>(0.0)", "vec2<f32>(1.0)", "vec2<f32>(1.0e-6)"),
        WeslValueType::Vec3 => ("vec3<f32>(0.0)", "vec3<f32>(1.0)", "vec3<f32>(1.0e-6)"),
        WeslValueType::Vec4 => ("vec4<f32>(0.0)", "vec4<f32>(1.0)", "vec4<f32>(1.0e-6)"),
    }
}

fn emit_wgsl_node(out: &mut String, idx: usize, node: &WeslNodeKind, types: &[Option<WeslValueType>]) {
    let vt = types[idx].expect("node typed");
    let t = vt.wgsl_name();
    match *node {
        WeslNodeKind::ConstVec4(v) => out.push_str(&format!("  let n{idx}: {t} = vec4<f32>({}, {}, {}, {});\n", fmt_f32(v[0]), fmt_f32(v[1]), fmt_f32(v[2]), fmt_f32(v[3]))),
        WeslNodeKind::UvInput => out.push_str(&format!("  let n{idx}: {t} = uv;\n")),
        WeslNodeKind::TimeInput => out.push_str(&format!("  let n{idx}: {t} = time_sec;\n")),
        WeslNodeKind::NormalInput => out.push_str(&format!("  let n{idx}: {t} = normal;\n")),
        WeslNodeKind::ViewDirInput => out.push_str(&format!("  let n{idx}: {t} = view_dir;\n")),
        WeslNodeKind::SampleAlbedo { uv } => out.push_str(&format!("  let n{idx}: {t} = textureSample(albedo_tex, albedo_samp, n{uv});\n")),
        WeslNodeKind::Add { a, b } => out.push_str(&format!("  let n{idx}: {t} = n{a} + n{b};\n")),
        WeslNodeKind::Sub { a, b } => out.push_str(&format!("  let n{idx}: {t} = n{a} - n{b};\n")),
        WeslNodeKind::Mul { a, b } => out.push_str(&format!("  let n{idx}: {t} = n{a} * n{b};\n")),
        WeslNodeKind::Mix { a, b, t: k } => out.push_str(&format!("  let n{idx}: {t} = mix(n{a}, n{b}, n{k});\n")),
        WeslNodeKind::Clamp { x, lo, hi } => out.push_str(&format!("  let n{idx}: {t} = clamp(n{x}, n{lo}, n{hi});\n")),
        WeslNodeKind::Saturate { x } => { let (z, o, _) = vec_consts(vt); out.push_str(&format!("  let n{idx}: {t} = clamp(n{x}, {z}, {o});\n")); }
        WeslNodeKind::Smoothstep { edge0, edge1, x } => {
            let (z, o, eps) = vec_consts(vt);
            out.push_str(&format!(
                "  let lo{idx}: {t} = min(n{edge0}, n{edge1});\n  let hi{idx}: {t} = max(n{edge0}, n{edge1});\n  let s{idx}: {t} = clamp((n{x} - lo{idx}) / max(hi{idx} - lo{idx}, {eps}), {z}, {o});\n  let p{idx}: {t} = s{idx} * s{idx} * (3.0 - 2.0 * s{idx});\n  let n{idx}: {t} = select(p{idx}, {o} - p{idx}, n{edge0} > n{edge1});\n"
            ));
        }
        WeslNodeKind::Dot { a, b } => out.push_str(&format!("  let n{idx}: {t} = dot(n{a}, n{b});\n")),
        WeslNodeKind::FresnelSchlick { normal, view_dir, f0 } => {
            let one = if vt == WeslValueType::Scalar { "1.0" } else { "vec3<f32>(1.0)" };
            out.push_str(&format!(
                "  let n_len_sq{idx}: f32 = dot(n{normal}, n{normal});\n  let safe_n{idx}: vec3<f32> = select(vec3<f32>(0.0, 0.0, 1.0), n{normal} * inverseSqrt(max(n_len_sq{idx}, 1.0e-12)), n_len_sq{idx} > 1.0e-12);\n  let v_len_sq{idx}: f32 = dot(n{view_dir}, n{view_dir});\n  let safe_v{idx}: vec3<f32> = select(vec3<f32>(0.0, 0.0, 1.0), n{view_dir} * inverseSqrt(max(v_len_sq{idx}, 1.0e-12)), v_len_sq{idx} > 1.0e-12);\n  let ndv{idx}: f32 = clamp(dot(safe_n{idx}, safe_v{idx}), 0.0, 1.0);\n  let fr{idx}: f32 = pow(max(1.0 - ndv{idx}, 1.0e-6), 5.0);\n  let n{idx}: {t} = n{f0} + ({one} - n{f0}) * fr{idx};\n"
            ));
        }
        WeslNodeKind::IntegerNoise2D { uv, seed } => out.push_str(&format!("  let n{idx}: {t} = wesl_hash2d_u32(n{uv}, {seed}u);\n")),
        WeslNodeKind::OutputColor { src } => {
            if types[src as usize] == Some(WeslValueType::Vec3) { out.push_str(&format!("  let n{idx}: vec4<f32> = vec4<f32>(n{src}, 1.0);\n")); }
            else { out.push_str(&format!("  let n{idx}: vec4<f32> = n{src};\n")); }
        }
        WeslNodeKind::OutputRoughness { src } => out.push_str(&format!("  let n{idx}: f32 = clamp(n{src}, 0.0, 1.0);\n")),
        WeslNodeKind::OutputEmissive { src } => {
            if types[src as usize] == Some(WeslValueType::Vec4) { out.push_str(&format!("  let n{idx}: vec3<f32> = n{src}.xyz;\n")); }
            else { out.push_str(&format!("  let n{idx}: vec3<f32> = n{src};\n")); }
        }
    }
}

fn compute_cache_key(name: &str, wgsl: &str) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(WESL_GRAPH_CACHE_SCHEMA.as_bytes()).update(&[0u8]);
    h.update(&(name.len() as u64).to_le_bytes()).update(name.as_bytes());
    h.update(&(wgsl.len() as u64).to_le_bytes()).update(wgsl.as_bytes());
    *h.finalize().as_bytes()
}

pub fn certify_and_emit_wesl_graph(graph: &WeslEffectGraph) -> Result<CertifiedWeslGraph, WeslGraphRejectReason> {
    validate_graph_name(&graph.name)?;
    if graph.nodes.is_empty() { return Err(WeslGraphRejectReason::EmptyGraph); }
    let check_budget = |metric: &'static str, actual: usize, limit: usize| {
        if actual > limit { Err(WeslGraphRejectReason::BudgetExceeded { metric, actual, limit }) } else { Ok(()) }
    };
    check_budget("nodes", graph.nodes.len(), MAX_GRAPH_NODES)?;
    let (mut edge_count, mut texture_sample_count, mut estimated_instructions) = (0usize, 0usize, 0usize);
    let mut uses_integer_noise = false;
    let (mut out_color, mut out_roughness, mut out_emissive) = (None, None, None);
    for (idx, node) in graph.nodes.iter().enumerate() {
        edge_count += node.input_refs().into_iter().flatten().count();
        estimated_instructions += node.est_instructions();
        match node {
            WeslNodeKind::SampleAlbedo { .. } => texture_sample_count += 1,
            WeslNodeKind::IntegerNoise2D { .. } => uses_integer_noise = true,
            WeslNodeKind::OutputColor { .. } if out_color.replace(idx).is_some() => return Err(WeslGraphRejectReason::DuplicateOutput { kind: "OutputColor" }),
            WeslNodeKind::OutputRoughness { .. } if out_roughness.replace(idx).is_some() => return Err(WeslGraphRejectReason::DuplicateOutput { kind: "OutputRoughness" }),
            WeslNodeKind::OutputEmissive { .. } if out_emissive.replace(idx).is_some() => return Err(WeslGraphRejectReason::DuplicateOutput { kind: "OutputEmissive" }),
            _ => {}
        }
    }
    check_budget("edges", edge_count, MAX_GRAPH_EDGES)?;
    check_budget("texture_samples", texture_sample_count, MAX_TEXTURE_SAMPLES)?;
    check_budget("estimated_instructions", estimated_instructions, MAX_EST_INSTRUCTIONS)?;
    let out_color_idx = out_color.ok_or(WeslGraphRejectReason::MissingOutputColor)?;
    let topo_order = kahn_topo_sort(&graph.nodes)?;
    let mut types: Vec<Option<WeslValueType>> = vec![None; graph.nodes.len()];
    for &idx in &topo_order { types[idx] = Some(check_node_type(idx, &graph.nodes[idx], &types)?); }

    let mut wgsl = String::with_capacity(1024);
    wgsl.push_str("struct WeslGraphUniforms { time_sec: f32, pad0: f32, pad1: f32, pad2: f32, };\n@group(0) @binding(0) var<uniform> u_wesl: WeslGraphUniforms;\n");
    if texture_sample_count > 0 { wgsl.push_str("@group(0) @binding(1) var albedo_tex: texture_2d<f32>;\n@group(0) @binding(2) var albedo_samp: sampler;\n"); }
    wgsl.push_str("struct WeslSurfaceOutput { base_color: vec4<f32>, roughness: f32, emissive: vec3<f32>, };\n");
    if uses_integer_noise { wgsl.push_str("fn wesl_hash2d_u32(uv: vec2<f32>, seed: u32) -> f32 {\n  let rx: u32 = bitcast<u32>(uv.x);\n  let ry: u32 = bitcast<u32>(uv.y);\n  let ux: u32 = select(rx, 0u, rx == 0x80000000u);\n  let uy: u32 = select(ry, 0u, ry == 0x80000000u);\n  var h: u32 = ux ^ (uy * 0x9e3779b9u) ^ seed;\n  h = (h ^ (h >> 16u)) * 0x7feb352du;\n  h = (h ^ (h >> 15u)) * 0x846ca68bu;\n  h = h ^ (h >> 16u);\n  return f32(h & 0x00ffffffu) * (1.0 / 16777216.0);\n}\n"); }
    wgsl.push_str("fn eval_wesl_surface(uv: vec2<f32>, normal: vec3<f32>, view_dir: vec3<f32>, time_sec: f32) -> WeslSurfaceOutput {\n");
    for &idx in &topo_order { emit_wgsl_node(&mut wgsl, idx, &graph.nodes[idx], &types); }
    let rough_expr = out_roughness.map(|i| format!("n{i}")).unwrap_or_else(|| "0.5".into());
    let emis_expr = out_emissive.map(|i| format!("n{i}")).unwrap_or_else(|| "vec3<f32>(0.0, 0.0, 0.0)".into());
    wgsl.push_str(&format!(
        "  return WeslSurfaceOutput(n{out_color_idx}, {rough_expr}, {emis_expr});\n}}\n@fragment fn fs_main(@location(0) uv: vec2<f32>, @location(1) normal: vec3<f32>, @location(2) view_dir: vec3<f32>) -> @location(0) vec4<f32> {{\n  let s: WeslSurfaceOutput = eval_wesl_surface(uv, normal, view_dir, u_wesl.time_sec);\n  let rgb: vec3<f32> = s.base_color.xyz + s.emissive + vec3<f32>(s.roughness * 0.0);\n  return vec4<f32>(rgb, s.base_color.w);\n}}\n"
    ));

    check_static_wgsl_safety(&wgsl)?;
    let cache_key = compute_cache_key(&graph.name, &wgsl);
    let (prism_validated, glsl_es300) = validate_with_prism(&wgsl)?;
    Ok(CertifiedWeslGraph {
        name: graph.name.clone(), wgsl, glsl_es300, cache_key, topo_order,
        node_count: graph.nodes.len(), edge_count, texture_sample_count, estimated_instructions,
        prism_validated, has_roughness_output: out_roughness.is_some(), has_emissive_output: out_emissive.is_some(),
    })
}

#[cfg(feature = "prism-validate")]
fn validate_with_prism(wgsl: &str) -> Result<(bool, Option<String>), WeslGraphRejectReason> {
    let module = prism::front::wgsl::parse_str(wgsl).map_err(|err| WeslGraphRejectReason::PrismParse(err.emit_to_string(wgsl)))?;
    let mut validator = prism::valid::Validator::new(prism::valid::ValidationFlags::all(), prism::valid::Capabilities::empty());
    let module_info = validator.validate(&module).map_err(|err| WeslGraphRejectReason::PrismValidation(format!("{err:?}")))?;
    let ep = module.entry_points.iter().find(|e| e.name == "fs_main")
        .ok_or_else(|| WeslGraphRejectReason::PrismValidation("missing fs_main entry".into()))?;
    let glsl_options = prism::back::glsl::Options {
        version: prism::back::glsl::Version::Embedded { version: 300, is_webgl: true },
        writer_flags: prism::back::glsl::WriterFlags::ADJUST_COORDINATE_SPACE,
        binding_map: prism::back::glsl::BindingMap::default(),
        zero_initialize_workgroup_memory: false,
        emulate_readonly_storage_with_textures: true,
    };
    let pipeline_options = prism::back::glsl::PipelineOptions { shader_stage: ep.stage, entry_point: ep.name.clone(), multiview: None };
    let mut glsl_source = String::new();
    let mut writer = prism::back::glsl::Writer::new(&mut glsl_source, &module, &module_info, &glsl_options, &pipeline_options, prism::proc::BoundsCheckPolicies::default())
        .map_err(|err| WeslGraphRejectReason::GlslEs300Emit(err.to_string()))?;
    writer.write().map_err(|err| WeslGraphRejectReason::GlslEs300Emit(err.to_string()))?;
    Ok((true, Some(glsl_source)))
}

#[cfg(not(feature = "prism-validate"))]
fn validate_with_prism(_wgsl: &str) -> Result<(bool, Option<String>), WeslGraphRejectReason> { Ok((false, None)) }

pub fn insert_certified_graph(registry: &mut BTreeMap<[u8; 32], CertifiedWeslGraph>, certified: CertifiedWeslGraph) -> Option<CertifiedWeslGraph> {
    registry.insert(certified.cache_key, certified)
}

#[cfg(test)]
mod tests {
    use super::*;
    use WeslNodeKind::*;

    fn fresnel_emissive_graph() -> WeslEffectGraph {
        WeslEffectGraph {
            name: "fresnel_rim_glow".into(),
            nodes: vec![
                UvInput, NormalInput, ViewDirInput, SampleAlbedo { uv: 0 },
                ConstVec4([0.1, 0.4, 1.0, 0.0]), IntegerNoise2D { uv: 0, seed: 42 },
                Dot { a: 1, b: 2 }, Saturate { x: 6 },
                FresnelSchlick { normal: 1, view_dir: 2, f0: 7 },
                Mul { a: 4, b: 8 }, OutputColor { src: 3 },
                OutputRoughness { src: 5 }, OutputEmissive { src: 9 },
            ],
        }
    }

    #[test]
    fn valid_fresnel_emissive_graph_certifies_and_is_deterministic() {
        let g = fresnel_emissive_graph();
        let c1 = certify_and_emit_wesl_graph(&g).expect("fresnel graph must certify");
        let c2 = certify_and_emit_wesl_graph(&g).expect("second certify must succeed");
        assert_eq!((c1.cache_key, c1.wgsl.as_str(), c1.texture_sample_count), (c2.cache_key, c2.wgsl.as_str(), 1));
        assert!(c1.has_roughness_output && c1.has_emissive_output);
        assert!(c1.wgsl.contains("pow(max(1.0 - ndv") && c1.wgsl.contains("wesl_hash2d_u32"));
        assert!(c1.wgsl.contains("1.0e-12") && c1.wgsl.contains("vec3<f32>(0.0, 0.0, 1.0)") && !c1.wgsl.contains("normalize("));
        assert!(c1.wgsl.contains("0x80000000u"));
        assert!(!c1.wgsl.contains("sin(") && !c1.wgsl.contains("fract("));
        #[cfg(feature = "prism-validate")]
        {
            assert!(c1.prism_validated);
            assert!(c1.glsl_es300.as_deref().unwrap_or("").contains("#version 300 es"));
        }
    }

    #[test]
    fn cycle_is_rejected() {
        let g = WeslEffectGraph { name: "cyclic_fx".into(), nodes: vec![Add { a: 1, b: 1 }, Add { a: 0, b: 0 }, OutputColor { src: 0 }] };
        assert_eq!(certify_and_emit_wesl_graph(&g), Err(WeslGraphRejectReason::CycleDetected));
    }

    #[test]
    fn excess_texture_samples_rejected() {
        let mut nodes = vec![UvInput];
        for _ in 0..=MAX_TEXTURE_SAMPLES { nodes.push(SampleAlbedo { uv: 0 }); }
        nodes.push(OutputColor { src: 1 });
        let g = WeslEffectGraph { name: "too_many_samples".into(), nodes };
        assert_eq!(certify_and_emit_wesl_graph(&g), Err(WeslGraphRejectReason::BudgetExceeded {
            metric: "texture_samples", actual: MAX_TEXTURE_SAMPLES + 1, limit: MAX_TEXTURE_SAMPLES,
        }));
    }

    #[test]
    fn excess_nodes_rejected() {
        let mut nodes: Vec<_> = (0..MAX_GRAPH_NODES).map(|i| ConstVec4([i as f32 * 0.01, 0.0, 0.0, 1.0])).collect();
        nodes.push(OutputColor { src: 0 });
        let g = WeslEffectGraph { name: "too_many_nodes".into(), nodes };
        assert_eq!(certify_and_emit_wesl_graph(&g), Err(WeslGraphRejectReason::BudgetExceeded {
            metric: "nodes", actual: MAX_GRAPH_NODES + 1, limit: MAX_GRAPH_NODES,
        }));
    }

    #[test]
    fn smoothstep_emits_edge_order_guard() {
        let g = WeslEffectGraph {
            name: "guarded_smooth".into(),
            nodes: vec![TimeInput, Smoothstep { edge0: 0, edge1: 0, x: 0 }, ConstVec4([1.0, 1.0, 1.0, 1.0]), Mul { a: 2, b: 1 }, OutputColor { src: 3 }],
        };
        let c = certify_and_emit_wesl_graph(&g).expect("smoothstep graph must certify");
        assert!(c.wgsl.contains("max(hi1 - lo1, 1.0e-6)") && c.wgsl.contains("select(p1, 1.0 - p1, n0 > n0)"));
    }

    #[test]
    fn unicode_international_graph_name_certifies() {
        let mut g = fresnel_emissive_graph();
        g.name = "水面_フレネル_glow".into();
        let c = certify_and_emit_wesl_graph(&g).expect("Unicode UTF-8 WESL graph name must certify");
        assert_eq!(c.name, "水面_フレネル_glow");
        #[cfg(feature = "prism-validate")]
        {
            assert!(c.prism_validated);
            assert!(c.glsl_es300.as_deref().unwrap_or("").contains("#version 300 es"));
        }
    }
}
