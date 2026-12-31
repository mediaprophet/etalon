//! Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.
//! Direct in-memory `prism::Module` lowering to Anvil NPU tensor graphs (zero WGSL text round-trip).

use std::collections::BTreeMap;
use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NpuDtype { F32, F16, I32, U32, Bool }

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NpuOpKind {
    LoadInput, StoreOutput, Constant, Add, Sub, Mul, Div, Fma, Dot, MatMul,
    ReduceSum, Neg, Exp, Tanh, Clamp, Max, Min, Cast, Select, Compose, Index,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NpuTensorDesc {
    pub id: u32,
    pub name: String,
    pub dtype: NpuDtype,
    pub binding: Option<(u32, u32)>,
    pub shape: Vec<u32>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NpuOpNode {
    pub id: u32,
    pub op: NpuOpKind,
    pub inputs: Vec<u32>,
    pub output: u32,
    pub attrs: BTreeMap<String, String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NpuCapabilities {
    pub max_tensors: usize,
    pub max_ops: usize,
    pub supports_f16: bool,
    pub supports_i8: bool,
}

impl Default for NpuCapabilities {
    fn default() -> Self {
        Self { max_tensors: 4096, max_ops: 16384, supports_f16: true, supports_i8: true }
    }
}

impl NpuCapabilities {
    pub fn to_profile_bytes(&self) -> Vec<u8> {
        let mut b = Vec::with_capacity(18);
        b.extend_from_slice(b"npu");
        b.extend_from_slice(&(self.max_tensors as u64).to_le_bytes());
        b.extend_from_slice(&(self.max_ops as u64).to_le_bytes());
        b.push(u8::from(self.supports_f16));
        b.push(u8::from(self.supports_i8));
        b
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AnvilNpuGraph {
    pub entry_point: String,
    pub canonical_hash: [u8; 32],
    pub workgroup_size: [u32; 3],
    pub tensors: Vec<NpuTensorDesc>,
    pub ops: Vec<NpuOpNode>,
}

impl AnvilNpuGraph {
    pub fn to_canonical_bytes(&self) -> Result<Vec<u8>, serde_json::Error> { serde_json::to_vec(self) }
}

#[derive(Error, Debug, Clone, PartialEq, Eq)]
pub enum NpuLoweringError {
    #[error("no compute entry point found for Anvil NPU lowering")]
    NoComputeEntryPoint,
    #[error("entry point `{0}` not found")]
    EntryPointNotFound(String),
    #[error("unsupported construct for Anvil NPU tensor graph: {0}")]
    UnsupportedConstruct(String),
    #[error("unsupported type for Anvil NPU tensor graph: {0}")]
    UnsupportedType(String),
    #[error("struct field index {field_index} out of bounds for `{struct_name}`")]
    InvalidStructField { struct_name: String, field_index: u32 },
    #[error("Anvil NPU {kind} count {count} exceeds capability limit {limit}")]
    BudgetExceeded { kind: &'static str, count: usize, limit: usize },
}

#[cfg(feature = "prism-validate")]
fn map_scalar_dtype(scalar: prism::Scalar, caps: &NpuCapabilities) -> Result<NpuDtype, NpuLoweringError> {
    match (scalar.kind, scalar.width) {
        (prism::ScalarKind::Float, 4) => Ok(NpuDtype::F32),
        (prism::ScalarKind::Float, 2) if caps.supports_f16 => Ok(NpuDtype::F16),
        (prism::ScalarKind::Float, 2) => Err(NpuLoweringError::UnsupportedType("f16 disabled on target NPU".into())),
        (prism::ScalarKind::Sint, 4) => Ok(NpuDtype::I32),
        (prism::ScalarKind::Uint, 4) => Ok(NpuDtype::U32),
        (prism::ScalarKind::Bool, _) => Ok(NpuDtype::Bool),
        _ => Err(NpuLoweringError::UnsupportedType(format!("{:?}({})", scalar.kind, scalar.width))),
    }
}

#[cfg(feature = "prism-validate")]
fn describe_type_shape(module: &prism::Module, ty_h: prism::Handle<prism::Type>, caps: &NpuCapabilities) -> Result<(NpuDtype, Vec<u32>), NpuLoweringError> {
    match &module.types[ty_h].inner {
        prism::TypeInner::Scalar(s) => Ok((map_scalar_dtype(*s, caps)?, vec![1])),
        prism::TypeInner::Vector { size, scalar } => Ok((map_scalar_dtype(*scalar, caps)?, vec![*size as u32])),
        prism::TypeInner::Matrix { columns, rows, scalar } => Ok((map_scalar_dtype(*scalar, caps)?, vec![*columns as u32, *rows as u32])),
        prism::TypeInner::Array { base, size, .. } => {
            let (dt, mut inner) = describe_type_shape(module, *base, caps)?;
            let dim = match size { prism::ArraySize::Constant(n) => n.get(), _ => 0 };
            let mut shape = Vec::with_capacity(inner.len() + 1);
            shape.push(dim); shape.append(&mut inner);
            Ok((dt, shape))
        }
        prism::TypeInner::Pointer { base, .. } => describe_type_shape(module, *base, caps),
        prism::TypeInner::Struct { members, .. } => {
            if members.is_empty() { return Err(NpuLoweringError::UnsupportedType("empty struct".into())); }
            let first = describe_type_shape(module, members[0].ty, caps)?;
            let mut total_bytes = 0u32;
            for m in members {
                let (mdt, mshape) = describe_type_shape(module, m.ty, caps)?;
                let elems: u32 = mshape.iter().copied().fold(1u32, |a, d| a.saturating_mul(d.max(1)));
                let b = match mdt { NpuDtype::F16 => 2, _ => 4 };
                total_bytes = total_bytes.saturating_add(elems.saturating_mul(b));
            }
            if members.len() == 1 { Ok(first) } else { Ok((first.0, vec![total_bytes])) }
        }
        other => Err(NpuLoweringError::UnsupportedType(format!("{other:?}"))),
    }
}

#[cfg(feature = "prism-validate")]
struct NpuBuilder<'m> {
    module: &'m prism::Module,
    caps: &'m NpuCapabilities,
    tensors: Vec<NpuTensorDesc>,
    ops: Vec<NpuOpNode>,
    expr_to_tensor: BTreeMap<usize, u32>,
    global_to_tensor: BTreeMap<usize, u32>,
    tensor_structs: BTreeMap<u32, prism::Handle<prism::Type>>,
}

#[cfg(feature = "prism-validate")]
impl<'m> NpuBuilder<'m> {
    fn new(module: &'m prism::Module, caps: &'m NpuCapabilities) -> Self {
        Self {
            module, caps, tensors: Vec::new(), ops: Vec::new(),
            expr_to_tensor: BTreeMap::new(), global_to_tensor: BTreeMap::new(), tensor_structs: BTreeMap::new(),
        }
    }

    fn push_tensor(&mut self, name: String, dtype: NpuDtype, binding: Option<(u32, u32)>, shape: Vec<u32>) -> Result<u32, NpuLoweringError> {
        if self.tensors.len() >= self.caps.max_tensors {
            return Err(NpuLoweringError::BudgetExceeded { kind: "tensors", count: self.tensors.len() + 1, limit: self.caps.max_tensors });
        }
        let id = self.tensors.len() as u32;
        self.tensors.push(NpuTensorDesc { id, name, dtype, binding, shape });
        Ok(id)
    }

    fn push_op(&mut self, op: NpuOpKind, inputs: Vec<u32>, output: u32, attrs: BTreeMap<String, String>) -> Result<u32, NpuLoweringError> {
        if self.ops.len() >= self.caps.max_ops {
            return Err(NpuLoweringError::BudgetExceeded { kind: "ops", count: self.ops.len() + 1, limit: self.caps.max_ops });
        }
        let id = self.ops.len() as u32;
        self.ops.push(NpuOpNode { id, op, inputs, output, attrs });
        Ok(id)
    }

    fn unwrap_struct_ty(&self, ty_h: prism::Handle<prism::Type>) -> Option<prism::Handle<prism::Type>> {
        match &self.module.types[ty_h].inner {
            prism::TypeInner::Struct { .. } => Some(ty_h),
            prism::TypeInner::Pointer { base, .. } => self.unwrap_struct_ty(*base),
            _ => None,
        }
    }

    fn lower_expr(&mut self, func: &prism::Function, h: prism::Handle<prism::Expression>) -> Result<u32, NpuLoweringError> {
        if let Some(&tid) = self.expr_to_tensor.get(&h.index()) { return Ok(tid); }
        let tid = match &func.expressions[h] {
            prism::Expression::Literal(lit) => {
                let (dt, val) = match *lit {
                    prism::Literal::F32(v) => (NpuDtype::F32, v.to_string()),
                    prism::Literal::F16(v) => {
                        if !self.caps.supports_f16 { return Err(NpuLoweringError::UnsupportedType("f16 disabled on target NPU".into())); }
                        (NpuDtype::F16, f32::from(v).to_string())
                    }
                    prism::Literal::I32(v) => (NpuDtype::I32, v.to_string()),
                    prism::Literal::U32(v) => (NpuDtype::U32, v.to_string()),
                    prism::Literal::Bool(v) => (NpuDtype::Bool, v.to_string()),
                    other => return Err(NpuLoweringError::UnsupportedType(format!("literal {other:?}"))),
                };
                let out = self.push_tensor(format!("const_{}", h.index()), dt, None, vec![1])?;
                let mut attrs = BTreeMap::new(); attrs.insert("value".into(), val);
                self.push_op(NpuOpKind::Constant, vec![], out, attrs)?;
                out
            }
            prism::Expression::ZeroValue(ty) => {
                let (dt, shape) = describe_type_shape(self.module, *ty, self.caps)?;
                let out = self.push_tensor(format!("zero_{}", h.index()), dt, None, shape)?;
                let mut attrs = BTreeMap::new(); attrs.insert("value".into(), "0".into());
                self.push_op(NpuOpKind::Constant, vec![], out, attrs)?;
                if let Some(st) = self.unwrap_struct_ty(*ty) { self.tensor_structs.insert(out, st); }
                out
            }
            prism::Expression::GlobalVariable(gv) => {
                if let Some(&existing) = self.global_to_tensor.get(&gv.index()) { existing } else {
                    let var = &self.module.global_variables[*gv];
                    let (dt, shape) = describe_type_shape(self.module, var.ty, self.caps)?;
                    let binding = var.binding.map(|b| (b.group, b.binding));
                    let name = var.name.clone().unwrap_or_else(|| format!("g_{}", gv.index()));
                    let out = self.push_tensor(name, dt, binding, shape)?;
                    if let Some(st) = self.unwrap_struct_ty(var.ty) { self.tensor_structs.insert(out, st); }
                    self.global_to_tensor.insert(gv.index(), out);
                    out
                }
            }
            prism::Expression::FunctionArgument(i) => {
                let arg = &func.arguments[*i as usize];
                let (dt, shape) = describe_type_shape(self.module, arg.ty, self.caps)?;
                let out = self.push_tensor(arg.name.clone().unwrap_or_else(|| format!("arg_{i}")), dt, None, shape)?;
                if let Some(st) = self.unwrap_struct_ty(arg.ty) { self.tensor_structs.insert(out, st); }
                self.push_op(NpuOpKind::LoadInput, vec![], out, BTreeMap::new())?;
                out
            }
            prism::Expression::LocalVariable(lv) => {
                let var = &func.local_variables[*lv];
                let (dt, shape) = describe_type_shape(self.module, var.ty, self.caps)?;
                let out = self.push_tensor(var.name.clone().unwrap_or_else(|| format!("local_{}", lv.index())), dt, None, shape)?;
                if let Some(st) = self.unwrap_struct_ty(var.ty) { self.tensor_structs.insert(out, st); }
                out
            }
            prism::Expression::Load { pointer } => self.lower_expr(func, *pointer)?,
            prism::Expression::Access { base, index } => {
                let b = self.lower_expr(func, *base)?;
                let i = self.lower_expr(func, *index)?;
                let dt = self.tensors[b as usize].dtype;
                let shape = if self.tensors[b as usize].shape.len() > 1 { self.tensors[b as usize].shape[1..].to_vec() } else { vec![1] };
                let out = self.push_tensor(format!("idx_{}", h.index()), dt, None, shape)?;
                self.push_op(NpuOpKind::Index, vec![b, i], out, BTreeMap::new())?;
                out
            }
            prism::Expression::AccessIndex { base, index } => {
                let b = self.lower_expr(func, *base)?;
                let (dt, shape, nested_struct) = if let Some(&st_ty) = self.tensor_structs.get(&b) {
                    let prism::TypeInner::Struct { members, .. } = &self.module.types[st_ty].inner else { unreachable!() };
                    let member = members.get(*index as usize).ok_or_else(|| NpuLoweringError::InvalidStructField {
                        struct_name: self.module.types[st_ty].name.clone().unwrap_or_default(),
                        field_index: *index,
                    })?;
                    let (mdt, mshape) = describe_type_shape(self.module, member.ty, self.caps)?;
                    (mdt, mshape, self.unwrap_struct_ty(member.ty))
                } else {
                    (self.tensors[b as usize].dtype, vec![1], None)
                };
                let out = self.push_tensor(format!("field_{}", h.index()), dt, None, shape)?;
                if let Some(st) = nested_struct { self.tensor_structs.insert(out, st); }
                let mut attrs = BTreeMap::new(); attrs.insert("index".into(), index.to_string());
                self.push_op(NpuOpKind::Index, vec![b], out, attrs)?;
                out
            }
            prism::Expression::Swizzle { vector, pattern, size } => {
                let v = self.lower_expr(func, *vector)?;
                let dt = self.tensors[v as usize].dtype;
                let out = self.push_tensor(format!("swz_{}", h.index()), dt, None, vec![*size as u32])?;
                let mut attrs = BTreeMap::new(); attrs.insert("pattern".into(), format!("{pattern:?}"));
                self.push_op(NpuOpKind::Index, vec![v], out, attrs)?;
                out
            }
            prism::Expression::Binary { op, left, right } => {
                let l = self.lower_expr(func, *left)?;
                let r = self.lower_expr(func, *right)?;
                let npu_op = match op {
                    prism::BinaryOperator::Add => NpuOpKind::Add,
                    prism::BinaryOperator::Subtract => NpuOpKind::Sub,
                    prism::BinaryOperator::Multiply => NpuOpKind::Mul,
                    prism::BinaryOperator::Divide => NpuOpKind::Div,
                    other => return Err(NpuLoweringError::UnsupportedConstruct(format!("binary op {other:?}"))),
                };
                let (dt, shape) = (self.tensors[l as usize].dtype, self.tensors[l as usize].shape.clone());
                let out = self.push_tensor(format!("bin_{}", h.index()), dt, None, shape)?;
                self.push_op(npu_op, vec![l, r], out, BTreeMap::new())?;
                out
            }
            prism::Expression::Unary { op: prism::UnaryOperator::Negate, expr } => {
                let x = self.lower_expr(func, *expr)?;
                let (dt, shape) = (self.tensors[x as usize].dtype, self.tensors[x as usize].shape.clone());
                let out = self.push_tensor(format!("neg_{}", h.index()), dt, None, shape)?;
                self.push_op(NpuOpKind::Neg, vec![x], out, BTreeMap::new())?;
                out
            }
            prism::Expression::Math { fun, arg, arg1, arg2, .. } => {
                let a = self.lower_expr(func, *arg)?;
                let mut inputs = vec![a];
                for opt in [arg1, arg2].into_iter().flatten() { inputs.push(self.lower_expr(func, *opt)?); }
                let op = match fun {
                    prism::MathFunction::Fma => NpuOpKind::Fma, prism::MathFunction::Dot => NpuOpKind::Dot,
                    prism::MathFunction::Exp => NpuOpKind::Exp, prism::MathFunction::Tanh => NpuOpKind::Tanh,
                    prism::MathFunction::Clamp => NpuOpKind::Clamp, prism::MathFunction::Max => NpuOpKind::Max,
                    prism::MathFunction::Min => NpuOpKind::Min,
                    other => return Err(NpuLoweringError::UnsupportedConstruct(format!("math op {other:?}"))),
                };
                let (dt, shape) = (self.tensors[a as usize].dtype, self.tensors[a as usize].shape.clone());
                let out = self.push_tensor(format!("math_{}", h.index()), dt, None, shape)?;
                self.push_op(op, inputs, out, BTreeMap::new())?;
                out
            }
            prism::Expression::Select { condition, accept, reject } => {
                let (c, a, b) = (self.lower_expr(func, *condition)?, self.lower_expr(func, *accept)?, self.lower_expr(func, *reject)?);
                let (dt, shape) = (self.tensors[a as usize].dtype, self.tensors[a as usize].shape.clone());
                let out = self.push_tensor(format!("sel_{}", h.index()), dt, None, shape)?;
                self.push_op(NpuOpKind::Select, vec![c, a, b], out, BTreeMap::new())?;
                out
            }
            prism::Expression::As { expr, kind, convert } => {
                let x = self.lower_expr(func, *expr)?;
                let dt = map_scalar_dtype(prism::Scalar { kind: *kind, width: convert.unwrap_or(4) }, self.caps)?;
                let shape = self.tensors[x as usize].shape.clone();
                let out = self.push_tensor(format!("cast_{}", h.index()), dt, None, shape)?;
                self.push_op(NpuOpKind::Cast, vec![x], out, BTreeMap::new())?;
                out
            }
            prism::Expression::Compose { ty, components } => {
                let (dt, shape) = describe_type_shape(self.module, *ty, self.caps)?;
                let mut inputs = Vec::with_capacity(components.len());
                for c in components { inputs.push(self.lower_expr(func, *c)?); }
                let out = self.push_tensor(format!("cmp_{}", h.index()), dt, None, shape)?;
                if let Some(st) = self.unwrap_struct_ty(*ty) { self.tensor_structs.insert(out, st); }
                self.push_op(NpuOpKind::Compose, inputs, out, BTreeMap::new())?;
                out
            }
            prism::Expression::CooperativeMultiplyAdd { a, b, c } => {
                let (ta, tb, tc) = (self.lower_expr(func, *a)?, self.lower_expr(func, *b)?, self.lower_expr(func, *c)?);
                let (dt, shape) = (self.tensors[tc as usize].dtype, self.tensors[tc as usize].shape.clone());
                let out = self.push_tensor(format!("mma_{}", h.index()), dt, None, shape)?;
                self.push_op(NpuOpKind::MatMul, vec![ta, tb, tc], out, BTreeMap::new())?;
                out
            }
            prism::Expression::Derivative { .. } | prism::Expression::ImageSample { .. }
            | prism::Expression::RayQueryGetIntersection { .. } | prism::Expression::RayQueryProceedResult
            | prism::Expression::RayQueryVertexPositions { .. } => {
                return Err(NpuLoweringError::UnsupportedConstruct("graphics-only expression cannot lower to Anvil NPU".into()));
            }
            other => return Err(NpuLoweringError::UnsupportedConstruct(format!("{other:?}"))),
        };
        self.expr_to_tensor.insert(h.index(), tid);
        Ok(tid)
    }

    fn lower_block(&mut self, func: &prism::Function, block: &prism::Block) -> Result<(), NpuLoweringError> {
        for stmt in block.iter() {
            match stmt {
                prism::Statement::Emit(_) | prism::Statement::Return { value: None } => {}
                prism::Statement::Block(b) => self.lower_block(func, b)?,
                prism::Statement::Store { pointer, value } => {
                    let dst = self.lower_expr(func, *pointer)?;
                    let src = self.lower_expr(func, *value)?;
                    self.push_op(NpuOpKind::StoreOutput, vec![src], dst, BTreeMap::new())?;
                }
                prism::Statement::SubgroupCollectiveOperation { op: prism::SubgroupOperation::Add, collective_op, argument, result } => {
                    let src = self.lower_expr(func, *argument)?;
                    let (dt, shape) = (self.tensors[src as usize].dtype, self.tensors[src as usize].shape.clone());
                    let out = self.push_tensor(format!("subgroup_sum_{}", result.index()), dt, None, shape)?;
                    let mut attrs = BTreeMap::new(); attrs.insert("collective".into(), format!("{collective_op:?}"));
                    self.push_op(NpuOpKind::ReduceSum, vec![src], out, attrs)?;
                    self.expr_to_tensor.insert(result.index(), out);
                }
                prism::Statement::Kill | prism::Statement::RayQuery { .. } | prism::Statement::RayPipelineFunction(_) => {
                    return Err(NpuLoweringError::UnsupportedConstruct("graphics/ray-tracing statement cannot lower to Anvil NPU".into()));
                }
                other => return Err(NpuLoweringError::UnsupportedConstruct(format!("{other:?}"))),
            }
        }
        Ok(())
    }
}

#[cfg(feature = "prism-validate")]
pub fn lower_prism_module_to_anvil_npu(module: &prism::Module, caps: &NpuCapabilities) -> Result<AnvilNpuGraph, NpuLoweringError> {
    let ep = module.entry_points.iter().find(|e| e.stage == prism::ShaderStage::Compute).ok_or(NpuLoweringError::NoComputeEntryPoint)?;
    lower_entry_point_to_anvil_npu(module, &ep.name, caps)
}

#[cfg(feature = "prism-validate")]
pub fn lower_entry_point_to_anvil_npu(module: &prism::Module, entry_point: &str, caps: &NpuCapabilities) -> Result<AnvilNpuGraph, NpuLoweringError> {
    let ep = module.entry_points.iter().find(|e| e.name == entry_point && e.stage == prism::ShaderStage::Compute)
        .ok_or_else(|| NpuLoweringError::EntryPointNotFound(entry_point.to_string()))?;
    let mut builder = NpuBuilder::new(module, caps);
    builder.lower_block(&ep.function, &ep.function.body)?;
    let key = crate::arena_passes::canonical_hash::compute_canonical_cache_key(module, &caps.to_profile_bytes());
    Ok(AnvilNpuGraph { entry_point: ep.name.clone(), canonical_hash: key.0, workgroup_size: ep.workgroup_size, tensors: builder.tensors, ops: builder.ops })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "prism-validate")]
    #[test]
    fn npu_hashes_capabilities_and_resolves_struct_fields() {
        let src = r#"
            struct Pair { count: u32, weight: f32 }
            @group(0) @binding(0) var<uniform> p: Pair;
            @group(0) @binding(1) var<storage, read_write> out_buf: array<f32>;
            @compute @workgroup_size(1)
            fn main() { out_buf[0] = p.weight * 2.0; }
        "#;
        let module = prism::front::wgsl::parse_str(src).unwrap();
        let g1 = lower_prism_module_to_anvil_npu(&module, &NpuCapabilities { supports_f16: true, ..Default::default() }).unwrap();
        let g2 = lower_prism_module_to_anvil_npu(&module, &NpuCapabilities { supports_f16: false, ..Default::default() }).unwrap();
        assert_ne!(g1.canonical_hash, g2.canonical_hash);
        assert!(g1.tensors.iter().any(|t| t.name.starts_with("field_") && t.dtype == NpuDtype::F32));
    }
}
