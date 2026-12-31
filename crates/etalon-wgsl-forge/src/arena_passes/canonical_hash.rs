//! Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.
//! Alpha-normalized canonical IR serialization and BLAKE3 cache key computation.

use std::collections::BTreeMap;
use serde::{Deserialize, Serialize};

pub const CANONICAL_HASH_SCHEMA_V1: &[u8] = b"etalon-forge-canonical-ir-v1";

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct CanonicalCacheKey(pub [u8; 32]);

impl CanonicalCacheKey {
    pub const fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }

    pub fn to_hex(&self) -> String {
        let mut out = String::with_capacity(64);
        for b in self.0 {
            use std::fmt::Write as _;
            let _ = write!(out, "{b:02x}");
        }
        out
    }

    pub fn from_hex(hex: &str) -> Option<Self> {
        if hex.len() != 64 {
            return None;
        }
        let mut bytes = [0u8; 32];
        for (i, slot) in bytes.iter_mut().enumerate() {
            *slot = u8::from_str_radix(&hex[i * 2..i * 2 + 2], 16).ok()?;
        }
        Some(Self(bytes))
    }
}

#[cfg(feature = "prism-validate")]
struct CanonicalEncoder<'m> {
    module: &'m prism::Module,
    out: Vec<u8>,
    types: BTreeMap<usize, u32>,
    consts: BTreeMap<usize, u32>,
    overrides: BTreeMap<usize, u32>,
    globals: BTreeMap<usize, u32>,
    global_exprs: BTreeMap<usize, u32>,
    functions: BTreeMap<usize, u32>,
}

#[cfg(feature = "prism-validate")]
impl<'m> CanonicalEncoder<'m> {
    fn new(module: &'m prism::Module) -> Self {
        Self {
            module,
            out: Vec::with_capacity(1024),
            types: BTreeMap::new(),
            consts: BTreeMap::new(),
            overrides: BTreeMap::new(),
            globals: BTreeMap::new(),
            global_exprs: BTreeMap::new(),
            functions: BTreeMap::new(),
        }
    }

    fn tag(&mut self, t: u8) { self.out.push(t); }
    fn u32(&mut self, v: u32) { self.out.extend_from_slice(&v.to_le_bytes()); }
    fn u64(&mut self, v: u64) { self.out.extend_from_slice(&v.to_le_bytes()); }
    fn f32(&mut self, v: f32) { self.u32(if v == 0.0 { 0.0f32.to_bits() } else if v.is_nan() { f32::NAN.to_bits() } else { v.to_bits() }); }
    fn f64(&mut self, v: f64) { self.u64(if v == 0.0 { 0.0f64.to_bits() } else if v.is_nan() { f64::NAN.to_bits() } else { v.to_bits() }); }
    fn str(&mut self, s: &str) { self.u32(s.len() as u32); self.out.extend_from_slice(s.as_bytes()); }
    fn opt_str(&mut self, s: &Option<String>) { if let Some(v) = s { self.tag(1); self.str(v); } else { self.tag(0); } }
    fn dbg_binding(&mut self, binding: &Option<prism::Binding>) { if let Some(b) = binding { self.tag(1); self.str(&format!("{b:?}")); } else { self.tag(0); } }
    fn arr_size(&mut self, size: prism::ArraySize) {
        match size { prism::ArraySize::Constant(n) => { self.tag(1); self.u32(n.get()); } prism::ArraySize::Pending(ov) => { self.tag(2); self.encode_override(ov); } prism::ArraySize::Dynamic => self.tag(0) }
    }
    fn encode_module(&mut self) {
        let mut eps: Vec<usize> = (0..self.module.entry_points.len()).collect();
        eps.sort_by(|&a, &b| { let (ea, eb) = (&self.module.entry_points[a], &self.module.entry_points[b]); (stage_ord(ea.stage), ea.name.as_str()).cmp(&(stage_ord(eb.stage), eb.name.as_str())) });
        self.u32(eps.len() as u32);
        for idx in eps {
            let ep = &self.module.entry_points[idx];
            self.tag(stage_ord(ep.stage)); self.str(&ep.name);
            for d in ep.workgroup_size { self.u32(d); }
            if let Some(ov) = ep.workgroup_size_overrides { self.tag(1); for h in ov { if let Some(v) = h { self.tag(1); self.encode_global_expr(v); } else { self.tag(0); } } } else { self.tag(0); }
            self.tag(u8::from(ep.early_depth_test.is_some()));
            self.encode_function(&ep.function);
        }
    }

    fn encode_type(&mut self, handle: prism::Handle<prism::Type>) {
        if let Some(&id) = self.types.get(&handle.index()) {
            self.tag(0); self.u32(id); return;
        }
        let id = self.types.len() as u32;
        self.types.insert(handle.index(), id);
        self.tag(1); self.u32(id);
        match &self.module.types[handle].inner {
            prism::TypeInner::Scalar(s) => { self.tag(1); self.tag(s.kind as u8); self.tag(s.width); }
            prism::TypeInner::Vector { size, scalar } => { self.tag(2); self.tag(*size as u8); self.tag(scalar.kind as u8); self.tag(scalar.width); }
            prism::TypeInner::Matrix { columns, rows, scalar } => { self.tag(3); self.tag(*columns as u8); self.tag(*rows as u8); self.tag(scalar.kind as u8); self.tag(scalar.width); }
            prism::TypeInner::Atomic(s) => { self.tag(4); self.tag(s.kind as u8); self.tag(s.width); }
            prism::TypeInner::Pointer { base, space } => { self.tag(5); self.str(&format!("{space:?}")); self.encode_type(*base); }
            prism::TypeInner::ValuePointer { size, scalar, space } => { self.tag(6); self.tag(size.map_or(0, |s| s as u8)); self.tag(scalar.kind as u8); self.tag(scalar.width); self.str(&format!("{space:?}")); }
            prism::TypeInner::Array { base, size, stride } => { self.tag(7); self.u32(*stride); self.arr_size(*size); self.encode_type(*base); }
            prism::TypeInner::Struct { members, span } => {
                self.tag(8); self.u32(*span); self.u32(members.len() as u32);
                for m in members { self.u32(m.offset); self.dbg_binding(&m.binding); self.encode_type(m.ty); }
            }
            prism::TypeInner::Image { dim, arrayed, class } => { self.tag(9); self.tag(*dim as u8); self.tag(u8::from(*arrayed)); self.str(&format!("{class:?}")); }
            prism::TypeInner::Sampler { comparison } => { self.tag(10); self.tag(u8::from(*comparison)); }
            prism::TypeInner::BindingArray { base, size } => { self.tag(11); self.arr_size(*size); self.encode_type(*base); }
            other => { self.tag(12); self.str(&format!("{other:?}")); }
        }
    }

    fn encode_constant(&mut self, handle: prism::Handle<prism::Constant>) {
        if let Some(&id) = self.consts.get(&handle.index()) {
            self.tag(0); self.u32(id); return;
        }
        let id = self.consts.len() as u32;
        self.consts.insert(handle.index(), id);
        let c = &self.module.constants[handle];
        self.tag(1); self.u32(id); self.encode_type(c.ty); self.encode_global_expr(c.init);
    }

    fn encode_override(&mut self, handle: prism::Handle<prism::Override>) {
        if let Some(&id) = self.overrides.get(&handle.index()) {
            self.tag(0); self.u32(id); return;
        }
        let id = self.overrides.len() as u32;
        self.overrides.insert(handle.index(), id);
        let ov = &self.module.overrides[handle];
        self.tag(1); self.u32(id); self.opt_str(&ov.name);
        if let Some(v) = ov.id { self.tag(1); self.out.extend_from_slice(&v.to_le_bytes()); } else { self.tag(0); }
        self.encode_type(ov.ty);
        if let Some(init) = ov.init { self.tag(1); self.encode_global_expr(init); } else { self.tag(0); }
    }

    fn encode_global(&mut self, handle: prism::Handle<prism::GlobalVariable>) {
        if let Some(&id) = self.globals.get(&handle.index()) {
            self.tag(0); self.u32(id); return;
        }
        let id = self.globals.len() as u32;
        self.globals.insert(handle.index(), id);
        let gv = &self.module.global_variables[handle];
        self.tag(1); self.u32(id); self.str(&format!("{:?}", gv.space));
        if let Some(rb) = gv.binding { self.tag(1); self.u32(rb.group); self.u32(rb.binding); } else { self.tag(0); }
        self.encode_type(gv.ty);
        if let Some(init) = gv.init { self.tag(1); self.encode_global_expr(init); } else { self.tag(0); }
        self.tag(gv.memory_decorations.bits());
    }

    fn encode_global_expr(&mut self, handle: prism::Handle<prism::Expression>) {
        if let Some(&id) = self.global_exprs.get(&handle.index()) {
            self.tag(0); self.u32(id); return;
        }
        let id = self.global_exprs.len() as u32;
        self.global_exprs.insert(handle.index(), id);
        self.tag(1); self.u32(id);
        let expr = &self.module.global_expressions[handle];
        self.encode_expr_body(expr, None, &mut BTreeMap::new(), &mut BTreeMap::new());
    }

    fn encode_function_ref(&mut self, handle: prism::Handle<prism::Function>) {
        if let Some(&id) = self.functions.get(&handle.index()) {
            self.tag(0); self.u32(id); return;
        }
        let id = self.functions.len() as u32;
        self.functions.insert(handle.index(), id);
        self.tag(1); self.u32(id);
        let func = &self.module.functions[handle];
        self.encode_function(func);
    }

    fn encode_function(&mut self, func: &prism::Function) {
        self.u32(func.arguments.len() as u32);
        for arg in &func.arguments { self.encode_type(arg.ty); self.dbg_binding(&arg.binding); }
        if let Some(res) = &func.result { self.tag(1); self.encode_type(res.ty); self.dbg_binding(&res.binding); } else { self.tag(0); }
        let (mut locals, mut exprs) = (BTreeMap::new(), BTreeMap::new());
        self.encode_block(&func.body, func, &mut locals, &mut exprs);
    }

    fn opt_local_expr(
        &mut self,
        h: Option<prism::Handle<prism::Expression>>,
        func: &prism::Function,
        locals: &mut BTreeMap<usize, u32>,
        exprs: &mut BTreeMap<usize, u32>,
    ) {
        if let Some(v) = h { self.tag(1); self.encode_local_expr(v, func, locals, exprs); } else { self.tag(0); }
    }

    fn encode_block(
        &mut self,
        block: &prism::Block,
        func: &prism::Function,
        locals: &mut BTreeMap<usize, u32>,
        exprs: &mut BTreeMap<usize, u32>,
    ) {
        self.u32(block.len() as u32);
        for stmt in block.iter() {
            match stmt {
                prism::Statement::Emit(range) => {
                    self.tag(1);
                    for h in range.clone() { self.encode_local_expr(h, func, locals, exprs); }
                }
                prism::Statement::Block(b) => { self.tag(2); self.encode_block(b, func, locals, exprs); }
                prism::Statement::If { condition, accept, reject } => {
                    self.tag(3);
                    self.encode_local_expr(*condition, func, locals, exprs);
                    self.encode_block(accept, func, locals, exprs);
                    self.encode_block(reject, func, locals, exprs);
                }
                prism::Statement::Switch { selector, cases } => {
                    self.tag(4);
                    self.encode_local_expr(*selector, func, locals, exprs);
                    self.u32(cases.len() as u32);
                    for c in cases {
                        self.str(&format!("{:?}", c.value));
                        self.tag(u8::from(c.fall_through));
                        self.encode_block(&c.body, func, locals, exprs);
                    }
                }
                prism::Statement::Loop { body, continuing, break_if } => {
                    self.tag(5);
                    self.encode_block(body, func, locals, exprs);
                    self.encode_block(continuing, func, locals, exprs);
                    self.opt_local_expr(*break_if, func, locals, exprs);
                }
                prism::Statement::Break => self.tag(6),
                prism::Statement::Continue => self.tag(7),
                prism::Statement::Return { value } => { self.tag(8); self.opt_local_expr(*value, func, locals, exprs); }
                prism::Statement::Kill => self.tag(9),
                prism::Statement::ControlBarrier(b) => { self.tag(10); self.u32(b.bits()); }
                prism::Statement::MemoryBarrier(b) => { self.tag(11); self.u32(b.bits()); }
                prism::Statement::Store { pointer, value } => {
                    self.tag(12);
                    self.encode_local_expr(*pointer, func, locals, exprs);
                    self.encode_local_expr(*value, func, locals, exprs);
                }
                prism::Statement::ImageStore { image, coordinate, array_index, value } => {
                    self.tag(13);
                    self.encode_local_expr(*image, func, locals, exprs);
                    self.encode_local_expr(*coordinate, func, locals, exprs);
                    self.opt_local_expr(*array_index, func, locals, exprs);
                    self.encode_local_expr(*value, func, locals, exprs);
                }
                prism::Statement::Atomic { pointer, fun, value, result } => {
                    self.tag(14);
                    self.encode_local_expr(*pointer, func, locals, exprs);
                    self.str(&format!("{fun:?}"));
                    self.encode_local_expr(*value, func, locals, exprs);
                    self.opt_local_expr(*result, func, locals, exprs);
                }
                prism::Statement::WorkGroupUniformLoad { pointer, result } => {
                    self.tag(15);
                    self.encode_local_expr(*pointer, func, locals, exprs);
                    self.encode_local_expr(*result, func, locals, exprs);
                }
                prism::Statement::Call { function, arguments, result } => {
                    self.tag(16);
                    self.encode_function_ref(*function);
                    self.u32(arguments.len() as u32);
                    for a in arguments { self.encode_local_expr(*a, func, locals, exprs); }
                    self.opt_local_expr(*result, func, locals, exprs);
                }
                other => { self.tag(250); self.str(&format!("{other:?}")); }
            }
        }
    }

    fn encode_local_expr(
        &mut self,
        handle: prism::Handle<prism::Expression>,
        func: &prism::Function,
        locals: &mut BTreeMap<usize, u32>,
        exprs: &mut BTreeMap<usize, u32>,
    ) {
        if let Some(&id) = exprs.get(&handle.index()) {
            self.tag(0); self.u32(id); return;
        }
        let id = exprs.len() as u32;
        exprs.insert(handle.index(), id);
        self.tag(1); self.u32(id);
        self.encode_expr_body(&func.expressions[handle], Some(func), locals, exprs);
    }

    fn sub(
        &mut self,
        h: prism::Handle<prism::Expression>,
        func: Option<&prism::Function>,
        locals: &mut BTreeMap<usize, u32>,
        exprs: &mut BTreeMap<usize, u32>,
    ) {
        if let Some(f) = func { self.encode_local_expr(h, f, locals, exprs); } else { self.encode_global_expr(h); }
    }

    fn opt_sub(
        &mut self,
        h: Option<prism::Handle<prism::Expression>>,
        func: Option<&prism::Function>,
        locals: &mut BTreeMap<usize, u32>,
        exprs: &mut BTreeMap<usize, u32>,
    ) {
        if let Some(v) = h { self.tag(1); self.sub(v, func, locals, exprs); } else { self.tag(0); }
    }

    fn encode_expr_body(
        &mut self,
        expr: &prism::Expression,
        func: Option<&prism::Function>,
        locals: &mut BTreeMap<usize, u32>,
        exprs: &mut BTreeMap<usize, u32>,
    ) {
        match expr {
            prism::Expression::Literal(lit) => {
                self.tag(1);
                match *lit {
                    prism::Literal::F64(v) => { self.tag(1); self.f64(v); }
                    prism::Literal::F32(v) => { self.tag(2); self.f32(v); }
                    prism::Literal::U32(v) => { self.tag(3); self.u32(v); }
                    prism::Literal::I32(v) => { self.tag(4); self.u32(v as u32); }
                    prism::Literal::Bool(v) => { self.tag(5); self.tag(u8::from(v)); }
                    prism::Literal::I64(v) => { self.tag(6); self.u64(v as u64); }
                    prism::Literal::U64(v) => { self.tag(7); self.u64(v); }
                    prism::Literal::AbstractInt(v) => { self.tag(8); self.out.extend_from_slice(&v.to_le_bytes()); }
                    prism::Literal::AbstractFloat(v) => { self.tag(9); self.f64(v); }
                    prism::Literal::F16(v) => { self.tag(10); self.out.extend_from_slice(&v.to_bits().to_le_bytes()); }
                    prism::Literal::U16(v) => { self.tag(11); self.out.extend_from_slice(&v.to_le_bytes()); }
                    prism::Literal::I16(v) => { self.tag(12); self.out.extend_from_slice(&v.to_le_bytes()); }
                }
            }
            prism::Expression::Constant(c) => { self.tag(2); self.encode_constant(*c); }
            prism::Expression::Override(ov) => { self.tag(3); self.encode_override(*ov); }
            prism::Expression::ZeroValue(ty) => { self.tag(4); self.encode_type(*ty); }
            prism::Expression::Compose { ty, components } => {
                self.tag(5); self.encode_type(*ty); self.u32(components.len() as u32);
                for c in components { self.sub(*c, func, locals, exprs); }
            }
            prism::Expression::Access { base, index } => { self.tag(6); self.sub(*base, func, locals, exprs); self.sub(*index, func, locals, exprs); }
            prism::Expression::AccessIndex { base, index } => { self.tag(7); self.sub(*base, func, locals, exprs); self.u32(*index); }
            prism::Expression::Splat { size, value } => { self.tag(8); self.tag(*size as u8); self.sub(*value, func, locals, exprs); }
            prism::Expression::Swizzle { size, vector, pattern } => {
                self.tag(9); self.tag(*size as u8);
                for p in pattern { self.tag(*p as u8); }
                self.sub(*vector, func, locals, exprs);
            }
            prism::Expression::FunctionArgument(i) => { self.tag(10); self.u32(*i); }
            prism::Expression::GlobalVariable(gv) => { self.tag(11); self.encode_global(*gv); }
            prism::Expression::LocalVariable(lv) => {
                self.tag(12);
                if let Some(&id) = locals.get(&lv.index()) {
                    self.tag(0); self.u32(id);
                } else {
                    let id = locals.len() as u32;
                    locals.insert(lv.index(), id);
                    self.tag(1); self.u32(id);
                    if let Some(f) = func {
                        let var = &f.local_variables[*lv];
                        self.encode_type(var.ty);
                        self.opt_local_expr(var.init, f, locals, exprs);
                    }
                }
            }
            prism::Expression::Load { pointer } => { self.tag(13); self.sub(*pointer, func, locals, exprs); }
            prism::Expression::ImageSample { image, sampler, gather, coordinate, array_index, offset, level, depth_ref, clamp_to_edge } => {
                self.tag(14);
                self.sub(*image, func, locals, exprs);
                self.sub(*sampler, func, locals, exprs);
                self.tag(gather.map_or(255, |g| g as u8));
                self.sub(*coordinate, func, locals, exprs);
                self.opt_sub(*array_index, func, locals, exprs);
                if let Some(o) = offset { self.tag(1); self.encode_global_expr(*o); } else { self.tag(0); }
                match level {
                    prism::SampleLevel::Auto => self.tag(0),
                    prism::SampleLevel::Zero => self.tag(1),
                    prism::SampleLevel::Exact(h) => { self.tag(2); self.sub(*h, func, locals, exprs); }
                    prism::SampleLevel::Bias(h) => { self.tag(3); self.sub(*h, func, locals, exprs); }
                    prism::SampleLevel::Gradient { x, y } => { self.tag(4); self.sub(*x, func, locals, exprs); self.sub(*y, func, locals, exprs); }
                }
                self.opt_sub(*depth_ref, func, locals, exprs);
                self.tag(u8::from(*clamp_to_edge));
            }
            prism::Expression::ImageLoad { image, coordinate, array_index, sample, level } => {
                self.tag(15);
                self.sub(*image, func, locals, exprs);
                self.sub(*coordinate, func, locals, exprs);
                for opt in [*array_index, *sample, *level] { self.opt_sub(opt, func, locals, exprs); }
            }
            prism::Expression::Unary { op, expr } => { self.tag(16); self.tag(*op as u8); self.sub(*expr, func, locals, exprs); }
            prism::Expression::Binary { op, left, right } => { self.tag(17); self.tag(*op as u8); self.sub(*left, func, locals, exprs); self.sub(*right, func, locals, exprs); }
            prism::Expression::Select { condition, accept, reject } => {
                self.tag(18); self.sub(*condition, func, locals, exprs); self.sub(*accept, func, locals, exprs); self.sub(*reject, func, locals, exprs);
            }
            prism::Expression::Derivative { axis, ctrl, expr } => { self.tag(19); self.tag(*axis as u8); self.tag(*ctrl as u8); self.sub(*expr, func, locals, exprs); }
            prism::Expression::Relational { fun, argument } => { self.tag(20); self.tag(*fun as u8); self.sub(*argument, func, locals, exprs); }
            prism::Expression::Math { fun, arg, arg1, arg2, arg3 } => {
                self.tag(21); self.str(&format!("{fun:?}")); self.sub(*arg, func, locals, exprs);
                for opt in [*arg1, *arg2, *arg3] { self.opt_sub(opt, func, locals, exprs); }
            }
            prism::Expression::As { expr, kind, convert } => { self.tag(22); self.sub(*expr, func, locals, exprs); self.tag(*kind as u8); self.tag(convert.unwrap_or(0)); }
            prism::Expression::CallResult(f) => { self.tag(23); self.encode_function_ref(*f); }
            prism::Expression::AtomicResult { ty, comparison } => { self.tag(24); self.encode_type(*ty); self.tag(u8::from(*comparison)); }
            prism::Expression::WorkGroupUniformLoadResult { ty } => { self.tag(25); self.encode_type(*ty); }
            prism::Expression::ArrayLength(h) => { self.tag(26); self.sub(*h, func, locals, exprs); }
            other => { self.tag(250); self.str(&format!("{other:?}")); }
        }
    }
}

#[cfg(feature = "prism-validate")]
fn stage_ord(stage: prism::ShaderStage) -> u8 {
    match stage {
        prism::ShaderStage::Vertex => 0,
        prism::ShaderStage::Fragment => 1,
        prism::ShaderStage::Compute => 2,
        prism::ShaderStage::Task => 3,
        prism::ShaderStage::Mesh => 4,
        _ => 5,
    }
}

#[cfg(feature = "prism-validate")]
pub fn canonical_ir_bytes(module: &prism::Module) -> Vec<u8> {
    let mut enc = CanonicalEncoder::new(module);
    enc.encode_module();
    enc.out
}

#[cfg(feature = "prism-validate")]
pub fn compute_canonical_ir_hash(module: &prism::Module) -> [u8; 32] {
    let bytes = canonical_ir_bytes(module);
    let mut hasher = blake3::Hasher::new();
    hasher.update(CANONICAL_HASH_SCHEMA_V1);
    hasher.update(&(bytes.len() as u64).to_le_bytes());
    hasher.update(&bytes);
    *hasher.finalize().as_bytes()
}

#[cfg(feature = "prism-validate")]
pub fn compute_canonical_cache_key(module: &prism::Module, profile_bytes: &[u8]) -> CanonicalCacheKey {
    let ir_bytes = canonical_ir_bytes(module);
    let mut hasher = blake3::Hasher::new();
    hasher.update(CANONICAL_HASH_SCHEMA_V1);
    hasher.update(&(ir_bytes.len() as u64).to_le_bytes());
    hasher.update(&ir_bytes);
    hasher.update(&(profile_bytes.len() as u64).to_le_bytes());
    hasher.update(profile_bytes);
    CanonicalCacheKey(*hasher.finalize().as_bytes())
}

#[cfg(feature = "prism-validate")]
pub fn compact_and_hash(module: &mut prism::Module, profile_bytes: &[u8]) -> CanonicalCacheKey {
    prism::compact::compact(module, prism::compact::KeepUnused::No);
    compute_canonical_cache_key(module, profile_bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cache_key_hex_round_trip() {
        let key = CanonicalCacheKey([0xA5; 32]);
        let hex = key.to_hex();
        assert_eq!(hex.len(), 64);
        assert_eq!(CanonicalCacheKey::from_hex(&hex), Some(key));
        assert_eq!(CanonicalCacheKey::from_hex("bad"), None);
    }

    #[cfg(feature = "prism-validate")]
    #[test]
    fn alpha_normalized_hash_invariant_to_names_dead_code_and_order() {
        let src_a = r#"
            @group(0) @binding(0) var<storage, read_write> out_buf: array<f32>;
            fn helper_a(x: f32) -> f32 { return x * 2.0 + 1.0; }
            @compute @workgroup_size(64)
            fn main(@builtin(global_invocation_id) id: vec3<u32>) {
                out_buf[id.x] = helper_a(f32(id.x));
            }
        "#;
        let src_b = r#"
            @group(0) @binding(1) var<uniform> unused_dead_uniform: vec4<f32>;
            fn unused_dead_fn(z: f32) -> f32 { return z * 99.0; }
            fn renamed_helper(y: f32) -> f32 { return y * 2.0 + 1.0; }
            @group(0) @binding(0) var<storage, read_write> destination_buffer: array<f32>;
            @compute @workgroup_size(64)
            fn main(@builtin(global_invocation_id) thread_id: vec3<u32>) {
                destination_buffer[thread_id.x] = renamed_helper(f32(thread_id.x));
            }
        "#;
        let mut mod_a = prism::front::wgsl::parse_str(src_a).unwrap();
        let mut mod_b = prism::front::wgsl::parse_str(src_b).unwrap();
        let key_a = compact_and_hash(&mut mod_a, b"anvil-rdna3-f16");
        let key_b = compact_and_hash(&mut mod_b, b"anvil-rdna3-f16");
        assert_eq!(key_a, key_b);
        assert_ne!(key_a, compute_canonical_cache_key(&mod_a, b"anvil-apple-m4"));
    }
}
