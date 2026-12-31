//! Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.
//! Direct in-memory `prism::Module` lowering to Anvil NPU tensor graphs (zero WGSL text round-trip).

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NpuDtype {
    F32,
    F16,
    I32,
    U32,
    Bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NpuOpKind {
    LoadInput,
    StoreOutput,
    Constant,
    Add,
    Sub,
    Mul,
    Div,
    Fma,
    Dot,
    MatMul,
    ReduceSum,
    Neg,
    Exp,
    Tanh,
    Clamp,
    Max,
    Min,
    Cast,
    Select,
    Compose,
    Index,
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
        Self {
            max_tensors: 4096,
            max_ops: 16384,
            supports_f16: true,
            supports_i8: true,
        }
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
    pub fn to_canonical_bytes(&self) -> Result<Vec<u8>, serde_json::Error> {
        serde_json::to_vec(self)
    }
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
    #[error("Anvil NPU {kind} count {count} exceeds capability limit {limit}")]
    BudgetExceeded {
        kind: &'static str,
        count: usize,
        limit: usize,
    },
}

#[cfg(feature = "prism-validate")]
fn map_scalar_dtype(scalar: prism::Scalar, caps: &NpuCapabilities) -> Result<NpuDtype, NpuLoweringError> {
    match (scalar.kind, scalar.width) {
        (prism::ScalarKind::Float, 4) => Ok(NpuDtype::F32),
        (prism::ScalarKind::Float, 2) => {
            if caps.supports_f16 {
                Ok(NpuDtype::F16)
            } else {
                Err(NpuLoweringError::UnsupportedType("f16 disabled on target NPU".to_string()))
            }
        }
        (prism::ScalarKind::Sint, 4) => Ok(NpuDtype::I32),
        (prism::ScalarKind::Uint, 4) => Ok(NpuDtype::U32),
        (prism::ScalarKind::Bool, _) => Ok(NpuDtype::Bool),
        _ => Err(NpuLoweringError::UnsupportedType(format!("{:?}({})", scalar.kind, scalar.width))),
    }
}

#[cfg(feature = "prism-validate")]
fn describe_type_shape(
    module: &prism::Module,
    ty_h: prism::Handle<prism::Type>,
    caps: &NpuCapabilities,
) -> Result<(NpuDtype, Vec<u32>), NpuLoweringError> {
    match &module.types[ty_h].inner {
        prism::TypeInner::Scalar(s) => Ok((map_scalar_dtype(*s, caps)?, vec![1])),
        prism::TypeInner::Vector { size, scalar } => Ok((map_scalar_dtype(*scalar, caps)?, vec![*size as u32])),
        prism::TypeInner::Matrix { columns, rows, scalar } => {
            Ok((map_scalar_dtype(*scalar, caps)?, vec![*columns as u32, *rows as u32]))
        }
        prism::TypeInner::Array { base, size, .. } => {
            let (dt, mut inner_shape) = describe_type_shape(module, *base, caps)?;
            let dim = match size {
                prism::ArraySize::Constant(n) => n.get(),
                prism::ArraySize::Dynamic => 0,
                prism::ArraySize::Pending(_) => 0,
            };
            let mut shape = Vec::with_capacity(inner_shape.len() + 1);
            shape.push(dim);
            shape.append(&mut inner_shape);
            Ok((dt, shape))
        }
        prism::TypeInner::Pointer { base, .. } => describe_type_shape(module, *base, caps),
        prism::TypeInner::Struct { members, .. } => {
            if let Some(first) = members.first() {
                describe_type_shape(module, first.ty, caps)
            } else {
                Err(NpuLoweringError::UnsupportedType("empty struct".to_string()))
            }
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
}

#[cfg(feature = "prism-validate")]
impl<'m> NpuBuilder<'m> {
    fn new(module: &'m prism::Module, caps: &'m NpuCapabilities) -> Self {
        Self {
            module,
            caps,
            tensors: Vec::new(),
            ops: Vec::new(),
            expr_to_tensor: BTreeMap::new(),
            global_to_tensor: BTreeMap::new(),
        }
    }

    fn push_tensor(
        &mut self,
        name: String,
        dtype: NpuDtype,
        binding: Option<(u32, u32)>,
        shape: Vec<u32>,
    ) -> Result<u32, NpuLoweringError> {
        if self.tensors.len() >= self.caps.max_tensors {
            return Err(NpuLoweringError::BudgetExceeded {
                kind: "tensors",
                count: self.tensors.len() + 1,
                limit: self.caps.max_tensors,
            });
        }
        let id = self.tensors.len() as u32;
        self.tensors.push(NpuTensorDesc { id, name, dtype, binding, shape });
        Ok(id)
    }

    fn push_op(
        &mut self,
        op: NpuOpKind,
        inputs: Vec<u32>,
        output: u32,
        attrs: BTreeMap<String, String>,
    ) -> Result<u32, NpuLoweringError> {
        if self.ops.len() >= self.caps.max_ops {
            return Err(NpuLoweringError::BudgetExceeded {
                kind: "ops",
                count: self.ops.len() + 1,
                limit: self.caps.max_ops,
            });
        }
        let id = self.ops.len() as u32;
        self.ops.push(NpuOpNode { id, op, inputs, output, attrs });
        Ok(id)
    }

    fn lower_expr(
        &mut self,
        func: &prism::Function,
        h: prism::Handle<prism::Expression>,
    ) -> Result<u32, NpuLoweringError> {
        if let Some(&tid) = self.expr_to_tensor.get(&h.index()) {
            return Ok(tid);
        }
        let tid = match &func.expressions[h] {
            prism::Expression::Literal(lit) => {
                let (dt, val) = match *lit {
                    prism::Literal::F32(v) => (NpuDtype::F32, v.to_string()),
                    prism::Literal::F16(v) => (NpuDtype::F16, f32::from(v).to_string()),
                    prism::Literal::I32(v) => (NpuDtype::I32, v.to_string()),
                    prism::Literal::U32(v) => (NpuDtype::U32, v.to_string()),
                    prism::Literal::Bool(v) => (NpuDtype::Bool, v.to_string()),
                    other => {
                        return Err(NpuLoweringError::UnsupportedType(format!("literal {other:?}")));
                    }
                };
                let out = self.push_tensor(format!("const_{}", h.index()), dt, None, vec![1])?;
                let mut attrs = BTreeMap::new();
                attrs.insert("value".to_string(), val);
                self.push_op(NpuOpKind::Constant, vec![], out, attrs)?;
                out
            }
            prism::Expression::ZeroValue(ty) => {
                let (dt, shape) = describe_type_shape(self.module, *ty, self.caps)?;
                let out = self.push_tensor(format!("zero_{}", h.index()), dt, None, shape)?;
                let mut attrs = BTreeMap::new();
                attrs.insert("value".to_string(), "0".to_string());
                self.push_op(NpuOpKind::Constant, vec![], out, attrs)?;
                out
            }
            prism::Expression::GlobalVariable(gv) => {
                if let Some(&existing) = self.global_to_tensor.get(&gv.index()) {
                    existing
                } else {
                    let var = &self.module.global_variables[*gv];
                    let (dt, shape) = describe_type_shape(self.module, var.ty, self.caps)?;
                    let binding = var.binding.map(|b| (b.group, b.binding));
                    let name = var.name.clone().unwrap_or_else(|| format!("g_{}", gv.index()));
                    let out = self.push_tensor(name, dt, binding, shape)?;
                    self.global_to_tensor.insert(gv.index(), out);
                    out
                }
            }
            prism::Expression::FunctionArgument(i) => {
                let arg = &func.arguments[*i as usize];
                let (dt, shape) = describe_type_shape(self.module, arg.ty, self.caps)?;
                let name = arg.name.clone().unwrap_or_else(|| format!("arg_{i}"));
                let out = self.push_tensor(name, dt, None, shape)?;
                self.push_op(NpuOpKind::LoadInput, vec![], out, BTreeMap::new())?;
                out
            }
            prism::Expression::LocalVariable(lv) => {
                let var = &func.local_variables[*lv];
                let (dt, shape) = describe_type_shape(self.module, var.ty, self.caps)?;
                let name = var.name.clone().unwrap_or_else(|| format!("local_{}", lv.index()));
                self.push_tensor(name, dt, None, shape)?
            }
            prism::Expression::Load { pointer } => self.lower_expr(func, *pointer)?,
            prism::Expression::Access { base, index } => {
                let b = self.lower_expr(func, *base)?;
                let i = self.lower_expr(func, *index)?;
                let dt = self.tensors[b as usize].dtype;
                let out = self.push_tensor(format!("idx_{}", h.index()), dt, None, vec![1])?;
                self.push_op(NpuOpKind::Index, vec![b, i], out, BTreeMap::new())?;
                out
            }
            prism::Expression::AccessIndex { base, index } => {
                let b = self.lower_expr(func, *base)?;
                let dt = self.tensors[b as usize].dtype;
                let out = self.push_tensor(format!("field_{}", h.index()), dt, None, vec![1])?;
                let mut attrs = BTreeMap::new();
                attrs.insert("index".to_string(), index.to_string());
                self.push_op(NpuOpKind::Index, vec![b], out, attrs)?;
                out
            }
            prism::Expression::Swizzle { vector, pattern, size } => {
                let v = self.lower_expr(func, *vector)?;
                let dt = self.tensors[v as usize].dtype;
                let out = self.push_tensor(format!("swz_{}", h.index()), dt, None, vec![*size as u32])?;
                let mut attrs = BTreeMap::new();
                attrs.insert("pattern".to_string(), format!("{pattern:?}"));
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
                    other => {
                        return Err(NpuLoweringError::UnsupportedConstruct(format!("binary op {other:?}")));
                    }
                };
                let dt = self.tensors[l as usize].dtype;
                let shape = self.tensors[l as usize].shape.clone();
                let out = self.push_tensor(format!("bin_{}", h.index()), dt, None, shape)?;
                self.push_op(npu_op, vec![l, r], out, BTreeMap::new())?;
                out
            }
            prism::Expression::Unary { op: prism::UnaryOperator::Negate, expr } => {
                let x = self.lower_expr(func, *expr)?;
                let dt = self.tensors[x as usize].dtype;
                let shape = self.tensors[x as usize].shape.clone();
                let out = self.push_tensor(format!("neg_{}", h.index()), dt, None, shape)?;
                self.push_op(NpuOpKind::Neg, vec![x], out, BTreeMap::new())?;
                out
            }
            prism::Expression::Math { fun, arg, arg1, arg2, .. } => {
                let a = self.lower_expr(func, *arg)?;
                let mut inputs = vec![a];
                for opt in [arg1, arg2].into_iter().flatten() {
                    inputs.push(self.lower_expr(func, *opt)?);
                }
                let op = match fun {
                    prism::MathFunction::Fma => NpuOpKind::Fma,
                    prism::MathFunction::Dot => NpuOpKind::Dot,
                    prism::MathFunction::Exp => NpuOpKind::Exp,
                    prism::MathFunction::Tanh => NpuOpKind::Tanh,
                    prism::MathFunction::Clamp => NpuOpKind::Clamp,
                    prism::MathFunction::Max => NpuOpKind::Max,
                    prism::MathFunction::Min => NpuOpKind::Min,
                    other => {
                        return Err(NpuLoweringError::UnsupportedConstruct(format!("math op {other:?}")));
                    }
                };
                let dt = self.tensors[a as usize].dtype;
                let shape = self.tensors[a as usize].shape.clone();
                let out = self.push_tensor(format!("math_{}", h.index()), dt, None, shape)?;
                self.push_op(op, inputs, out, BTreeMap::new())?;
                out
            }
            prism::Expression::Select { condition, accept, reject } => {
                let c = self.lower_expr(func, *condition)?;
                let a = self.lower_expr(func, *accept)?;
                let b = self.lower_expr(func, *reject)?;
                let dt = self.tensors[a as usize].dtype;
                let shape = self.tensors[a as usize].shape.clone();
                let out = self.push_tensor(format!("sel_{}", h.index()), dt, None, shape)?;
                self.push_op(NpuOpKind::Select, vec![c, a, b], out, BTreeMap::new())?;
                out
            }
            prism::Expression::As { expr, kind, convert } => {
                let x = self.lower_expr(func, *expr)?;
                let dt = map_scalar_dtype(
                    prism::Scalar { kind: *kind, width: convert.unwrap_or(4) },
                    self.caps,
                )?;
                let shape = self.tensors[x as usize].shape.clone();
                let out = self.push_tensor(format!("cast_{}", h.index()), dt, None, shape)?;
                self.push_op(NpuOpKind::Cast, vec![x], out, BTreeMap::new())?;
                out
            }
            prism::Expression::Compose { ty, components } => {
                let (dt, shape) = describe_type_shape(self.module, *ty, self.caps)?;
                let mut inputs = Vec::with_capacity(components.len());
                for c in components {
                    inputs.push(self.lower_expr(func, *c)?);
                }
                let out = self.push_tensor(format!("cmp_{}", h.index()), dt, None, shape)?;
                self.push_op(NpuOpKind::Compose, inputs, out, BTreeMap::new())?;
                out
            }
            prism::Expression::CooperativeMultiplyAdd { a, b, c } => {
                let ta = self.lower_expr(func, *a)?;
                let tb = self.lower_expr(func, *b)?;
                let tc = self.lower_expr(func, *c)?;
                let dt = self.tensors[tc as usize].dtype;
                let shape = self.tensors[tc as usize].shape.clone();
                let out = self.push_tensor(format!("mma_{}", h.index()), dt, None, shape)?;
                self.push_op(NpuOpKind::MatMul, vec![ta, tb, tc], out, BTreeMap::new())?;
                out
            }
            prism::Expression::Derivative { .. }
            | prism::Expression::ImageSample { .. }
            | prism::Expression::RayQueryGetIntersection { .. }
            | prism::Expression::RayQueryProceedResult
            | prism::Expression::RayQueryVertexPositions { .. } => {
                return Err(NpuLoweringError::UnsupportedConstruct(
                    "graphics-only expression cannot lower to Anvil NPU".to_string(),
                ));
            }
            other => {
                return Err(NpuLoweringError::UnsupportedConstruct(format!("{other:?}")));
            }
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
                prism::Statement::SubgroupCollectiveOperation {
                    op: prism::SubgroupOperation::Add,
                    argument,
                    ..
                } => {
                    let src = self.lower_expr(func, *argument)?;
                    let dt = self.tensors[src as usize].dtype;
                    let out = self.push_tensor("subgroup_sum".to_string(), dt, None, vec![1])?;
                    self.push_op(NpuOpKind::ReduceSum, vec![src], out, BTreeMap::new())?;
                }
                prism::Statement::Kill
                | prism::Statement::RayQuery { .. }
                | prism::Statement::RayPipelineFunction(_) => {
                    return Err(NpuLoweringError::UnsupportedConstruct(
                        "graphics/ray-tracing statement cannot lower to Anvil NPU".to_string(),
                    ));
                }
                other => {
                    return Err(NpuLoweringError::UnsupportedConstruct(format!("{other:?}")));
                }
            }
        }
        Ok(())
    }
}

#[cfg(feature = "prism-validate")]
pub fn lower_prism_module_to_anvil_npu(
    module: &prism::Module,
    caps: &NpuCapabilities,
) -> Result<AnvilNpuGraph, NpuLoweringError> {
    let ep = module
        .entry_points
        .iter()
        .find(|e| e.stage == prism::ShaderStage::Compute)
        .ok_or(NpuLoweringError::NoComputeEntryPoint)?;
    lower_entry_point_to_anvil_npu(module, &ep.name, caps)
}

#[cfg(feature = "prism-validate")]
pub fn lower_entry_point_to_anvil_npu(
    module: &prism::Module,
    entry_point: &str,
    caps: &NpuCapabilities,
) -> Result<AnvilNpuGraph, NpuLoweringError> {
    let ep = module
        .entry_points
        .iter()
        .find(|e| e.name == entry_point && e.stage == prism::ShaderStage::Compute)
        .ok_or_else(|| NpuLoweringError::EntryPointNotFound(entry_point.to_string()))?;
    let mut builder = NpuBuilder::new(module, caps);
    builder.lower_block(&ep.function, &ep.function.body)?;
    Ok(AnvilNpuGraph {
        entry_point: ep.name.clone(),
        canonical_hash: crate::arena_passes::canonical_hash::compute_canonical_ir_hash(module),
        workgroup_size: ep.workgroup_size,
        tensors: builder.tensors,
        ops: builder.ops,
    })
}
