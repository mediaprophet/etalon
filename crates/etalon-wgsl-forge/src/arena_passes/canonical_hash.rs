//! Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.
//! Alpha-normalized canonical IR serialization and BLAKE3 cache key computation.

use std::collections::BTreeMap;
use serde::{Deserialize, Serialize};

pub const CANONICAL_HASH_SCHEMA_V1: &[u8] = b"etalon-forge-canonical-ir-v1";

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct CanonicalCacheKey(pub [u8; 32]);

impl CanonicalCacheKey {
    pub const fn as_bytes(&self) -> &[u8; 32] { &self.0 }
    pub fn to_hex(&self) -> String {
        let mut out = String::with_capacity(64);
        for b in self.0 { use std::fmt::Write as _; let _ = write!(out, "{b:02x}"); }
        out
    }
    pub fn from_hex(hex: &str) -> Option<Self> {
        if hex.len() != 64 { return None; }
        let mut bytes = [0u8; 32];
        for (i, slot) in bytes.iter_mut().enumerate() { *slot = u8::from_str_radix(&hex[i * 2..i * 2 + 2], 16).ok()?; }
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
        Self { module, out: Vec::with_capacity(1024), types: BTreeMap::new(), consts: BTreeMap::new(), overrides: BTreeMap::new(), globals: BTreeMap::new(), global_exprs: BTreeMap::new(), functions: BTreeMap::new() }
    }
    fn tag(&mut self, t: u8) { self.out.push(t); }
    fn u32(&mut self, v: u32) { self.out.extend_from_slice(&v.to_le_bytes()); }
    fn u64(&mut self, v: u64) { self.out.extend_from_slice(&v.to_le_bytes()); }
    fn f32(&mut self, v: f32) { self.u32(if v == 0.0 { 0.0f32.to_bits() } else if v.is_nan() { f32::NAN.to_bits() } else { v.to_bits() }); }
    fn f64(&mut self, v: f64) { self.u64(if v == 0.0 { 0.0f64.to_bits() } else if v.is_nan() { f64::NAN.to_bits() } else { v.to_bits() }); }
    fn str(&mut self, s: &str) { self.u32(s.len() as u32); self.out.extend_from_slice(s.as_bytes()); }
    fn opt_str(&mut self, s: &Option<String>) { if let Some(v) = s { self.tag(1); self.str(v); } else { self.tag(0); } }
    fn dbg_binding(&mut self, b: &Option<prism::Binding>) { if let Some(v) = b { self.tag(1); self.str(&format!("{v:?}")); } else { self.tag(0); } }
    fn arr_size(&mut self, s: prism::ArraySize) {
        match s { prism::ArraySize::Constant(n) => { self.tag(1); self.u32(n.get()); } prism::ArraySize::Pending(ov) => { self.tag(2); self.encode_override(ov); } prism::ArraySize::Dynamic => self.tag(0) }
    }
    fn encode_diag_chain(&mut self, leaf: Option<prism::Handle<prism::diagnostic_filter::DiagnosticFilterNode>>) {
        let mut cur = leaf;
        let mut depth = 0usize;
        while let Some(h) = cur {
            if depth > 64 || h.index() >= self.module.diagnostic_filters.len() { break; }
            let node = &self.module.diagnostic_filters.try_get(h).unwrap();
            self.tag(1);
            self.tag(node.inner.new_severity as u8);
            match &node.inner.triggering_rule {
                prism::diagnostic_filter::FilterableTriggeringRule::Standard(r) => { self.tag(1); self.tag(*r as u8); }
                prism::diagnostic_filter::FilterableTriggeringRule::Unknown(s) => { self.tag(2); self.str(s); }
                prism::diagnostic_filter::FilterableTriggeringRule::User(p) => { self.tag(3); self.str(&p[0]); self.str(&p[1]); }
            }
            cur = node.parent; depth += 1;
        }
        self.tag(0);
    }
    fn encode_module(&mut self) {
        self.encode_diag_chain(self.module.diagnostic_filter_leaf);
        let mut eps: Vec<usize> = (0..self.module.entry_points.len()).collect();
        eps.sort_by(|&a, &b| { let (ea, eb) = (&self.module.entry_points[a], &self.module.entry_points[b]); (stage_ord(ea.stage), ea.name.as_str()).cmp(&(stage_ord(eb.stage), eb.name.as_str())) });
        self.u32(eps.len() as u32);
        for idx in eps {
            let ep = &self.module.entry_points[idx];
            self.tag(stage_ord(ep.stage)); self.str(&ep.name);
            for d in ep.workgroup_size { self.u32(d); }
            if let Some(ov) = ep.workgroup_size_overrides {
                self.tag(1);
                for h in ov { if let Some(v) = h { self.tag(1); self.encode_global_expr(v); } else { self.tag(0); } }
            } else { self.tag(0); }
            match ep.early_depth_test {
                None => self.tag(0),
                Some(prism::EarlyDepthTest::Force) => self.tag(1),
                Some(prism::EarlyDepthTest::Allow { conservative }) => { self.tag(2); self.tag(conservative as u8); }
            }
            if let Some(ref mi) = ep.mesh_info {
                self.tag(1); self.tag(mi.topology as u8); self.u32(mi.max_vertices); self.u32(mi.max_primitives);
                if let Some(v) = mi.max_vertices_override { self.tag(1); self.encode_global_expr(v); } else { self.tag(0); }
                if let Some(v) = mi.max_primitives_override { self.tag(1); self.encode_global_expr(v); } else { self.tag(0); }
                self.encode_type(mi.vertex_output_type); self.encode_type(mi.primitive_output_type); self.encode_global(mi.output_variable);
            } else { self.tag(0); }
            if let Some(tp) = ep.task_payload { self.tag(1); self.encode_global(tp); } else { self.tag(0); }
            if let Some(rp) = ep.incoming_ray_payload { self.tag(1); self.encode_global(rp); } else { self.tag(0); }
            self.encode_function(&ep.function);
        }
    }
    fn encode_type(&mut self, handle: prism::Handle<prism::Type>) {
        if let Some(&id) = self.types.get(&handle.index()) { self.tag(0); self.u32(id); return; }
        let id = self.types.len() as u32; self.types.insert(handle.index(), id); self.tag(1); self.u32(id);
        match &self.module.types[handle].inner {
            prism::TypeInner::Scalar(s) => { self.tag(1); self.tag(s.kind as u8); self.tag(s.width); }
            prism::TypeInner::Vector { size, scalar } => { self.tag(2); self.tag(*size as u8); self.tag(scalar.kind as u8); self.tag(scalar.width); }
            prism::TypeInner::Matrix { columns, rows, scalar } => { self.tag(3); self.tag(*columns as u8); self.tag(*rows as u8); self.tag(scalar.kind as u8); self.tag(scalar.width); }
            prism::TypeInner::Atomic(s) => { self.tag(4); self.tag(s.kind as u8); self.tag(s.width); }
            prism::TypeInner::Pointer { base, space } => { self.tag(5); self.str(&format!("{space:?}")); self.encode_type(*base); }
            prism::TypeInner::ValuePointer { size, scalar, space } => { self.tag(6); self.tag(size.map_or(0, |s| s as u8)); self.tag(scalar.kind as u8); self.tag(scalar.width); self.str(&format!("{space:?}")); }
            prism::TypeInner::Array { base, size, stride } => { self.tag(7); self.u32(*stride); self.arr_size(*size); self.encode_type(*base); }
            prism::TypeInner::Struct { members, span } => { self.tag(8); self.u32(*span); self.u32(members.len() as u32); for m in members { self.u32(m.offset); self.dbg_binding(&m.binding); self.encode_type(m.ty); } }
            prism::TypeInner::Image { dim, arrayed, class } => { self.tag(9); self.tag(*dim as u8); self.tag(u8::from(*arrayed)); self.str(&format!("{class:?}")); }
            prism::TypeInner::Sampler { comparison } => { self.tag(10); self.tag(u8::from(*comparison)); }
            prism::TypeInner::BindingArray { base, size } => { self.tag(11); self.arr_size(*size); self.encode_type(*base); }
            prism::TypeInner::CooperativeMatrix { columns, rows, scalar, role } => { self.tag(12); self.tag(*columns as u8); self.tag(*rows as u8); self.tag(scalar.kind as u8); self.tag(scalar.width); self.tag(*role as u8); }
            prism::TypeInner::AccelerationStructure { vertex_return } => { self.tag(13); self.tag(u8::from(*vertex_return)); }
            prism::TypeInner::RayQuery { vertex_return } => { self.tag(14); self.tag(u8::from(*vertex_return)); }
        }
    }
    fn encode_constant(&mut self, handle: prism::Handle<prism::Constant>) {
        if let Some(&id) = self.consts.get(&handle.index()) { self.tag(0); self.u32(id); return; }
        let id = self.consts.len() as u32; self.consts.insert(handle.index(), id);
        let c = &self.module.constants[handle];
        self.tag(1); self.u32(id); self.encode_type(c.ty); self.encode_global_expr(c.init);
    }
    fn encode_override(&mut self, handle: prism::Handle<prism::Override>) {
        if let Some(&id) = self.overrides.get(&handle.index()) { self.tag(0); self.u32(id); return; }
        let id = self.overrides.len() as u32; self.overrides.insert(handle.index(), id);
        let ov = &self.module.overrides[handle];
        self.tag(1); self.u32(id); self.opt_str(&ov.name);
        if let Some(v) = ov.id { self.tag(1); self.out.extend_from_slice(&v.to_le_bytes()); } else { self.tag(0); }
        self.encode_type(ov.ty);
        if let Some(init) = ov.init { self.tag(1); self.encode_global_expr(init); } else { self.tag(0); }
    }
    fn encode_global(&mut self, handle: prism::Handle<prism::GlobalVariable>) {
        if let Some(&id) = self.globals.get(&handle.index()) { self.tag(0); self.u32(id); return; }
        let id = self.globals.len() as u32; self.globals.insert(handle.index(), id);
        let gv = &self.module.global_variables[handle];
        self.tag(1); self.u32(id); self.str(&format!("{:?}", gv.space));
        if let Some(rb) = gv.binding { self.tag(1); self.u32(rb.group); self.u32(rb.binding); } else { self.tag(0); }
        self.encode_type(gv.ty);
        if let Some(init) = gv.init { self.tag(1); self.encode_global_expr(init); } else { self.tag(0); }
        self.tag(gv.memory_decorations.bits());
    }
    fn encode_global_expr(&mut self, handle: prism::Handle<prism::Expression>) {
        if let Some(&id) = self.global_exprs.get(&handle.index()) { self.tag(0); self.u32(id); return; }
        let id = self.global_exprs.len() as u32; self.global_exprs.insert(handle.index(), id);
        self.tag(1); self.u32(id);
        self.encode_expr_body(&self.module.global_expressions[handle], None, &mut BTreeMap::new(), &mut BTreeMap::new());
    }
    fn encode_function_ref(&mut self, handle: prism::Handle<prism::Function>) {
        if let Some(&id) = self.functions.get(&handle.index()) { self.tag(0); self.u32(id); return; }
        let id = self.functions.len() as u32; self.functions.insert(handle.index(), id);
        self.tag(1); self.u32(id); self.encode_function(&self.module.functions[handle]);
    }
    fn encode_function(&mut self, func: &prism::Function) {
        self.encode_diag_chain(func.diagnostic_filter_leaf);
        self.u32(func.arguments.len() as u32);
        for arg in &func.arguments { self.encode_type(arg.ty); self.dbg_binding(&arg.binding); }
        if let Some(res) = &func.result { self.tag(1); self.encode_type(res.ty); self.dbg_binding(&res.binding); } else { self.tag(0); }
        let (mut locals, mut exprs) = (BTreeMap::new(), BTreeMap::new());
        self.encode_block(&func.body, func, &mut locals, &mut exprs);
    }
    fn opt_le(&mut self, h: Option<prism::Handle<prism::Expression>>, f: &prism::Function, l: &mut BTreeMap<usize, u32>, e: &mut BTreeMap<usize, u32>) {
        if let Some(v) = h { self.tag(1); self.encode_local_expr(v, f, l, e); } else { self.tag(0); }
    }
    fn encode_atomic_fn(&mut self, fun: prism::AtomicFunction, f: &prism::Function, l: &mut BTreeMap<usize, u32>, e: &mut BTreeMap<usize, u32>) {
        match fun {
            prism::AtomicFunction::Add => self.tag(0),
            prism::AtomicFunction::Subtract => self.tag(1),
            prism::AtomicFunction::And => self.tag(2),
            prism::AtomicFunction::ExclusiveOr => self.tag(3),
            prism::AtomicFunction::InclusiveOr => self.tag(4),
            prism::AtomicFunction::Min => self.tag(5),
            prism::AtomicFunction::Max => self.tag(6),
            prism::AtomicFunction::Exchange { compare } => { self.tag(7); self.opt_le(compare, f, l, e); }
        }
    }
    fn encode_block(&mut self, block: &prism::Block, func: &prism::Function, locals: &mut BTreeMap<usize, u32>, exprs: &mut BTreeMap<usize, u32>) {
        self.u32(block.len() as u32);
        for stmt in block.iter() {
            match stmt {
                prism::Statement::Emit(r) => { self.tag(1); self.u32(r.clone().count() as u32); for h in r.clone() { self.encode_local_expr(h, func, locals, exprs); } }
                prism::Statement::Block(b) => { self.tag(2); self.encode_block(b, func, locals, exprs); }
                prism::Statement::If { condition, accept, reject } => { self.tag(3); self.encode_local_expr(*condition, func, locals, exprs); self.encode_block(accept, func, locals, exprs); self.encode_block(reject, func, locals, exprs); }
                prism::Statement::Switch { selector, cases } => {
                    self.tag(4); self.encode_local_expr(*selector, func, locals, exprs); self.u32(cases.len() as u32);
                    for c in cases { self.str(&format!("{:?}", c.value)); self.tag(u8::from(c.fall_through)); self.encode_block(&c.body, func, locals, exprs); }
                }
                prism::Statement::Loop { body, continuing, break_if } => { self.tag(5); self.encode_block(body, func, locals, exprs); self.encode_block(continuing, func, locals, exprs); self.opt_le(*break_if, func, locals, exprs); }
                prism::Statement::Break => self.tag(6),
                prism::Statement::Continue => self.tag(7),
                prism::Statement::Return { value } => { self.tag(8); self.opt_le(*value, func, locals, exprs); }
                prism::Statement::Kill => self.tag(9),
                prism::Statement::ControlBarrier(b) => { self.tag(10); self.u32(b.bits()); }
                prism::Statement::MemoryBarrier(b) => { self.tag(11); self.u32(b.bits()); }
                prism::Statement::Store { pointer, value } => { self.tag(12); self.encode_local_expr(*pointer, func, locals, exprs); self.encode_local_expr(*value, func, locals, exprs); }
                prism::Statement::ImageStore { image, coordinate, array_index, value } => { self.tag(13); self.encode_local_expr(*image, func, locals, exprs); self.encode_local_expr(*coordinate, func, locals, exprs); self.opt_le(*array_index, func, locals, exprs); self.encode_local_expr(*value, func, locals, exprs); }
                prism::Statement::Atomic { pointer, fun, value, result } => { self.tag(14); self.encode_local_expr(*pointer, func, locals, exprs); self.encode_atomic_fn(*fun, func, locals, exprs); self.encode_local_expr(*value, func, locals, exprs); self.opt_le(*result, func, locals, exprs); }
                prism::Statement::ImageAtomic { image, coordinate, array_index, fun, value } => { self.tag(15); self.encode_local_expr(*image, func, locals, exprs); self.encode_local_expr(*coordinate, func, locals, exprs); self.opt_le(*array_index, func, locals, exprs); self.encode_atomic_fn(*fun, func, locals, exprs); self.encode_local_expr(*value, func, locals, exprs); }
                prism::Statement::WorkGroupUniformLoad { pointer, result } => { self.tag(16); self.encode_local_expr(*pointer, func, locals, exprs); self.encode_local_expr(*result, func, locals, exprs); }
                prism::Statement::Call { function, arguments, result } => { self.tag(17); self.encode_function_ref(*function); self.u32(arguments.len() as u32); for a in arguments { self.encode_local_expr(*a, func, locals, exprs); } self.opt_le(*result, func, locals, exprs); }
                prism::Statement::RayQuery { query, fun } => {
                    self.tag(18); self.encode_local_expr(*query, func, locals, exprs);
                    match fun {
                        prism::RayQueryFunction::Initialize { acceleration_structure, descriptor } => { self.tag(1); self.encode_local_expr(*acceleration_structure, func, locals, exprs); self.encode_local_expr(*descriptor, func, locals, exprs); }
                        prism::RayQueryFunction::Proceed { result } => { self.tag(2); self.encode_local_expr(*result, func, locals, exprs); }
                        prism::RayQueryFunction::GenerateIntersection { hit_t } => { self.tag(3); self.encode_local_expr(*hit_t, func, locals, exprs); }
                        prism::RayQueryFunction::ConfirmIntersection => self.tag(4),
                        prism::RayQueryFunction::Terminate => self.tag(5),
                        prism::RayQueryFunction::Begin => self.tag(6),
                    }
                }
                prism::Statement::RayPipelineFunction(rf) => {
                    self.tag(19);
                    match rf {
                        prism::RayPipelineFunction::TraceRay { acceleration_structure, descriptor, payload } => {
                            self.tag(1); self.encode_local_expr(*acceleration_structure, func, locals, exprs); self.encode_local_expr(*descriptor, func, locals, exprs); self.encode_local_expr(*payload, func, locals, exprs);
                        }
                    }
                }
                prism::Statement::SubgroupBallot { result, predicate } => { self.tag(20); self.encode_local_expr(*result, func, locals, exprs); self.opt_le(*predicate, func, locals, exprs); }
                prism::Statement::SubgroupGather { mode, argument, result } => {
                    self.tag(21);
                    match mode {
                        prism::GatherMode::BroadcastFirst => self.tag(0),
                        prism::GatherMode::Broadcast(h) => { self.tag(1); self.encode_local_expr(*h, func, locals, exprs); }
                        prism::GatherMode::Shuffle(h) => { self.tag(2); self.encode_local_expr(*h, func, locals, exprs); }
                        prism::GatherMode::ShuffleDown(h) => { self.tag(3); self.encode_local_expr(*h, func, locals, exprs); }
                        prism::GatherMode::ShuffleUp(h) => { self.tag(4); self.encode_local_expr(*h, func, locals, exprs); }
                        prism::GatherMode::ShuffleXor(h) => { self.tag(5); self.encode_local_expr(*h, func, locals, exprs); }
                        prism::GatherMode::QuadBroadcast(h) => { self.tag(6); self.encode_local_expr(*h, func, locals, exprs); }
                        prism::GatherMode::QuadSwap(d) => { self.tag(7); self.tag(*d as u8); }
                    }
                    self.encode_local_expr(*argument, func, locals, exprs); self.encode_local_expr(*result, func, locals, exprs);
                }
                prism::Statement::SubgroupCollectiveOperation { op, collective_op, argument, result } => {
                    self.tag(22); self.tag(*op as u8); self.tag(*collective_op as u8); self.encode_local_expr(*argument, func, locals, exprs); self.encode_local_expr(*result, func, locals, exprs);
                }
                prism::Statement::CooperativeStore { target, data } => {
                    self.tag(23); self.encode_local_expr(*target, func, locals, exprs); self.encode_local_expr(data.pointer, func, locals, exprs); self.encode_local_expr(data.stride, func, locals, exprs); self.tag(u8::from(data.row_major));
                }
                prism::Statement::DebugPrintf { format, arguments } => {
                    self.tag(24); self.str(format); self.u32(arguments.len() as u32); for a in arguments { self.encode_local_expr(*a, func, locals, exprs); }
                }
            }
        }
    }
    fn encode_local_expr(&mut self, handle: prism::Handle<prism::Expression>, func: &prism::Function, locals: &mut BTreeMap<usize, u32>, exprs: &mut BTreeMap<usize, u32>) {
        if let Some(&id) = exprs.get(&handle.index()) { self.tag(0); self.u32(id); return; }
        let id = exprs.len() as u32; exprs.insert(handle.index(), id); self.tag(1); self.u32(id);
        self.encode_expr_body(&func.expressions[handle], Some(func), locals, exprs);
    }
    fn sub(&mut self, h: prism::Handle<prism::Expression>, f: Option<&prism::Function>, l: &mut BTreeMap<usize, u32>, e: &mut BTreeMap<usize, u32>) {
        if let Some(func) = f { self.encode_local_expr(h, func, l, e); } else { self.encode_global_expr(h); }
    }
    fn opt_sub(&mut self, h: Option<prism::Handle<prism::Expression>>, f: Option<&prism::Function>, l: &mut BTreeMap<usize, u32>, e: &mut BTreeMap<usize, u32>) {
        if let Some(v) = h { self.tag(1); self.sub(v, f, l, e); } else { self.tag(0); }
    }
    fn encode_expr_body(&mut self, expr: &prism::Expression, f: Option<&prism::Function>, l: &mut BTreeMap<usize, u32>, e: &mut BTreeMap<usize, u32>) {
        match expr {
            prism::Expression::Literal(lit) => {
                self.tag(1);
                match *lit {
                    prism::Literal::F64(v) => { self.tag(1); self.f64(v); } prism::Literal::F32(v) => { self.tag(2); self.f32(v); }
                    prism::Literal::U32(v) => { self.tag(3); self.u32(v); } prism::Literal::I32(v) => { self.tag(4); self.u32(v as u32); }
                    prism::Literal::Bool(v) => { self.tag(5); self.tag(u8::from(v)); } prism::Literal::I64(v) => { self.tag(6); self.u64(v as u64); }
                    prism::Literal::U64(v) => { self.tag(7); self.u64(v); } prism::Literal::AbstractInt(v) => { self.tag(8); self.out.extend_from_slice(&v.to_le_bytes()); }
                    prism::Literal::AbstractFloat(v) => { self.tag(9); self.f64(v); } prism::Literal::F16(v) => { self.tag(10); self.out.extend_from_slice(&v.to_bits().to_le_bytes()); }
                    prism::Literal::U16(v) => { self.tag(11); self.out.extend_from_slice(&v.to_le_bytes()); } prism::Literal::I16(v) => { self.tag(12); self.out.extend_from_slice(&v.to_le_bytes()); }
                }
            }
            prism::Expression::Constant(c) => { self.tag(2); self.encode_constant(*c); }
            prism::Expression::Override(ov) => { self.tag(3); self.encode_override(*ov); }
            prism::Expression::ZeroValue(ty) => { self.tag(4); self.encode_type(*ty); }
            prism::Expression::Compose { ty, components } => { self.tag(5); self.encode_type(*ty); self.u32(components.len() as u32); for c in components { self.sub(*c, f, l, e); } }
            prism::Expression::Access { base, index } => { self.tag(6); self.sub(*base, f, l, e); self.sub(*index, f, l, e); }
            prism::Expression::AccessIndex { base, index } => { self.tag(7); self.sub(*base, f, l, e); self.u32(*index); }
            prism::Expression::Splat { size, value } => { self.tag(8); self.tag(*size as u8); self.sub(*value, f, l, e); }
            prism::Expression::Swizzle { size, vector, pattern } => { self.tag(9); self.tag(*size as u8); for p in pattern { self.tag(*p as u8); } self.sub(*vector, f, l, e); }
            prism::Expression::FunctionArgument(i) => { self.tag(10); self.u32(*i); }
            prism::Expression::GlobalVariable(gv) => { self.tag(11); self.encode_global(*gv); }
            prism::Expression::LocalVariable(lv) => {
                self.tag(12);
                if let Some(&id) = l.get(&lv.index()) { self.tag(0); self.u32(id); } else {
                    let id = l.len() as u32; l.insert(lv.index(), id); self.tag(1); self.u32(id);
                    if let Some(func) = f { let v = &func.local_variables[*lv]; self.encode_type(v.ty); self.opt_le(v.init, func, l, e); }
                }
            }
            prism::Expression::Load { pointer } => { self.tag(13); self.sub(*pointer, f, l, e); }
            prism::Expression::ImageSample { image, sampler, gather, coordinate, array_index, offset, level, depth_ref, clamp_to_edge } => {
                self.tag(14); self.sub(*image, f, l, e); self.sub(*sampler, f, l, e); self.tag(gather.map_or(255, |g| g as u8));
                self.sub(*coordinate, f, l, e); self.opt_sub(*array_index, f, l, e);
                if let Some(o) = offset { self.tag(1); self.encode_global_expr(*o); } else { self.tag(0); }
                match level {
                    prism::SampleLevel::Auto => self.tag(0), prism::SampleLevel::Zero => self.tag(1),
                    prism::SampleLevel::Exact(h) => { self.tag(2); self.sub(*h, f, l, e); }
                    prism::SampleLevel::Bias(h) => { self.tag(3); self.sub(*h, f, l, e); }
                    prism::SampleLevel::Gradient { x, y } => { self.tag(4); self.sub(*x, f, l, e); self.sub(*y, f, l, e); }
                }
                self.opt_sub(*depth_ref, f, l, e); self.tag(u8::from(*clamp_to_edge));
            }
            prism::Expression::ImageLoad { image, coordinate, array_index, sample, level } => {
                self.tag(15); self.sub(*image, f, l, e); self.sub(*coordinate, f, l, e); for opt in [*array_index, *sample, *level] { self.opt_sub(opt, f, l, e); }
            }
            prism::Expression::ImageQuery { image, query } => {
                self.tag(16); self.sub(*image, f, l, e);
                match query {
                    prism::ImageQuery::Size { level } => { self.tag(0); self.opt_sub(*level, f, l, e); }
                    prism::ImageQuery::NumLevels => self.tag(1),
                    prism::ImageQuery::NumLayers => self.tag(2),
                    prism::ImageQuery::NumSamples => self.tag(3),
                }
            }
            prism::Expression::Unary { op, expr } => { self.tag(17); self.tag(*op as u8); self.sub(*expr, f, l, e); }
            prism::Expression::Binary { op, left, right } => { self.tag(18); self.tag(*op as u8); self.sub(*left, f, l, e); self.sub(*right, f, l, e); }
            prism::Expression::Select { condition, accept, reject } => { self.tag(19); self.sub(*condition, f, l, e); self.sub(*accept, f, l, e); self.sub(*reject, f, l, e); }
            prism::Expression::Derivative { axis, ctrl, expr } => { self.tag(20); self.tag(*axis as u8); self.tag(*ctrl as u8); self.sub(*expr, f, l, e); }
            prism::Expression::Relational { fun, argument } => { self.tag(21); self.tag(*fun as u8); self.sub(*argument, f, l, e); }
            prism::Expression::Math { fun, arg, arg1, arg2, arg3 } => { self.tag(22); self.str(&format!("{fun:?}")); self.sub(*arg, f, l, e); for opt in [*arg1, *arg2, *arg3] { self.opt_sub(opt, f, l, e); } }
            prism::Expression::As { expr, kind, convert } => { self.tag(23); self.sub(*expr, f, l, e); self.tag(*kind as u8); self.tag(convert.unwrap_or(0)); }
            prism::Expression::CallResult(fh) => { self.tag(24); self.encode_function_ref(*fh); }
            prism::Expression::AtomicResult { ty, comparison } => { self.tag(25); self.encode_type(*ty); self.tag(u8::from(*comparison)); }
            prism::Expression::WorkGroupUniformLoadResult { ty } => { self.tag(26); self.encode_type(*ty); }
            prism::Expression::ArrayLength(h) => { self.tag(27); self.sub(*h, f, l, e); }
            prism::Expression::RayQueryVertexPositions { query, committed } => { self.tag(28); self.sub(*query, f, l, e); self.tag(u8::from(*committed)); }
            prism::Expression::RayQueryProceedResult => self.tag(29),
            prism::Expression::RayQueryGetIntersection { query, committed } => { self.tag(30); self.sub(*query, f, l, e); self.tag(u8::from(*committed)); }
            prism::Expression::SubgroupBallotResult => self.tag(31),
            prism::Expression::SubgroupOperationResult { ty } => { self.tag(32); self.encode_type(*ty); }
            prism::Expression::CooperativeLoad { columns, rows, role, data } => {
                self.tag(33); self.tag(*columns as u8); self.tag(*rows as u8); self.tag(*role as u8); self.sub(data.pointer, f, l, e); self.sub(data.stride, f, l, e); self.tag(u8::from(data.row_major));
            }
            prism::Expression::CooperativeMultiplyAdd { a, b, c } => { self.tag(34); self.sub(*a, f, l, e); self.sub(*b, f, l, e); self.sub(*c, f, l, e); }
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
        prism::ShaderStage::RayGeneration => 5,
        prism::ShaderStage::Miss => 6,
        prism::ShaderStage::AnyHit => 7,
        prism::ShaderStage::ClosestHit => 8,
    }
}

#[cfg(feature = "prism-validate")]
pub fn canonical_ir_bytes(module: &prism::Module) -> Vec<u8> { let mut enc = CanonicalEncoder::new(module); enc.encode_module(); enc.out }

#[cfg(feature = "prism-validate")]
pub fn compute_canonical_ir_hash(module: &prism::Module) -> [u8; 32] {
    let bytes = canonical_ir_bytes(module);
    let mut h = blake3::Hasher::new(); h.update(CANONICAL_HASH_SCHEMA_V1); h.update(&(bytes.len() as u64).to_le_bytes()); h.update(&bytes);
    *h.finalize().as_bytes()
}

#[cfg(feature = "prism-validate")]
pub fn compute_canonical_cache_key(module: &prism::Module, profile_bytes: &[u8]) -> CanonicalCacheKey {
    let ir = canonical_ir_bytes(module);
    let mut h = blake3::Hasher::new(); h.update(CANONICAL_HASH_SCHEMA_V1);
    h.update(&(ir.len() as u64).to_le_bytes()); h.update(&ir);
    h.update(&(profile_bytes.len() as u64).to_le_bytes()); h.update(profile_bytes);
    CanonicalCacheKey(*h.finalize().as_bytes())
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
        assert_eq!(CanonicalCacheKey::from_hex(&key.to_hex()), Some(key));
        assert_eq!(CanonicalCacheKey::from_hex("bad"), None);
    }

    #[cfg(feature = "prism-validate")]
    #[test]
    fn alpha_normalized_hash_invariant_to_names_and_sensitive_to_diag_and_depth() {
        let src_a = "@group(0) @binding(0) var<storage, read_write> out_buf: array<f32>; fn ha(x: f32) -> f32 { return x * 2.0; } @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3<u32>) { out_buf[id.x] = ha(f32(id.x)); }";
        let src_b = "@group(0) @binding(1) var<uniform> dead_u: vec4<f32>; fn dead_f(z: f32) -> f32 { return z; } fn hb(y: f32) -> f32 { return y * 2.0; } @group(0) @binding(0) var<storage, read_write> dst: array<f32>; @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) t: vec3<u32>) { dst[t.x] = hb(f32(t.x)); }";
        let mut ma = prism::front::wgsl::parse_str(src_a).unwrap();
        let mut mb = prism::front::wgsl::parse_str(src_b).unwrap();
        assert_eq!(compact_and_hash(&mut ma, b"p1"), compact_and_hash(&mut mb, b"p1"));
        assert_ne!(compute_canonical_cache_key(&ma, b"p1"), compute_canonical_cache_key(&ma, b"p2"));

        let mut mc = prism::front::wgsl::parse_str("@fragment fn fs() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }").unwrap();
        let k_none = compute_canonical_cache_key(&mc, b"p");
        mc.entry_points[0].early_depth_test = Some(prism::EarlyDepthTest::Allow { conservative: prism::ConservativeDepth::GreaterEqual });
        let k_ge = compute_canonical_cache_key(&mc, b"p");
        mc.entry_points[0].early_depth_test = Some(prism::EarlyDepthTest::Allow { conservative: prism::ConservativeDepth::LessEqual });
        let k_le = compute_canonical_cache_key(&mc, b"p");
        assert_ne!(k_none, k_ge);
        assert_ne!(k_ge, k_le);

        let rt_stages = [
            prism::ShaderStage::RayGeneration,
            prism::ShaderStage::Miss,
            prism::ShaderStage::AnyHit,
            prism::ShaderStage::ClosestHit,
        ];
        let mut keys = Vec::new();
        for st in rt_stages {
            let mut m = prism::Module::default();
            m.entry_points.push(prism::EntryPoint {
                name: "rt".into(), stage: st, function: prism::Function::default(),
                workgroup_size: [0; 3], workgroup_size_overrides: None, early_depth_test: None,
                mesh_info: None, task_payload: None, incoming_ray_payload: None,
            });
            keys.push(compute_canonical_cache_key(&m, b"p"));
        }
        for i in 0..keys.len() { for j in (i + 1)..keys.len() { assert_ne!(keys[i], keys[j]); } }

        let mut m1 = prism::Module::default();
        let mut f1 = prism::Function::default();
        let lit1 = f1.expressions.append(prism::Expression::Literal(prism::Literal::U32(1)), prism::Span::UNDEFINED);
        f1.body.push(prism::Statement::Emit(prism::Range::new_from_bounds(lit1, lit1)), prism::Span::UNDEFINED);
        m1.entry_points.push(prism::EntryPoint {
            name: "e".into(), stage: prism::ShaderStage::Compute, function: f1,
            workgroup_size: [1; 3], workgroup_size_overrides: None, early_depth_test: None,
            mesh_info: None, task_payload: None, incoming_ray_payload: None,
        });
        let mut m2 = m1.clone();
        let empty = prism::Range::from_index_range(0..0, &m2.entry_points[0].function.expressions);
        let mut new_body = prism::Block::new();
        new_body.push(prism::Statement::Emit(empty), prism::Span::UNDEFINED);
        new_body.extend_block(std::mem::take(&mut m2.entry_points[0].function.body));
        m2.entry_points[0].function.body = new_body;
        assert_ne!(compute_canonical_cache_key(&m1, b"p"), compute_canonical_cache_key(&m2, b"p"));

        let cas_a = "@group(0) @binding(0) var<storage, read_write> cell: atomic<u32>; @compute @workgroup_size(1) fn main() { let expected = 1u; _ = atomicCompareExchangeWeak(&cell, expected, 2u); }";
        let cas_b = "@group(0) @binding(0) var<storage, read_write> slot: atomic<u32>; @compute @workgroup_size(1) fn main() { let prev_val = 1u; _ = atomicCompareExchangeWeak(&slot, prev_val, 2u); }";
        let cas_c = "@group(0) @binding(0) var<storage, read_write> slot: atomic<u32>; @compute @workgroup_size(1) fn main() { let prev_val = 9u; _ = atomicCompareExchangeWeak(&slot, prev_val, 2u); }";
        let ka = compute_canonical_cache_key(&prism::front::wgsl::parse_str(cas_a).unwrap(), b"p");
        let kb = compute_canonical_cache_key(&prism::front::wgsl::parse_str(cas_b).unwrap(), b"p");
        let kc = compute_canonical_cache_key(&prism::front::wgsl::parse_str(cas_c).unwrap(), b"p");
        assert_eq!(ka, kb);
        assert_ne!(ka, kc);
    }
}
