// Copyright (c) 2026-2027 Timothy Charles Holborn — CC BY-NC-ND 4.0.
#![forbid(unsafe_code)]

pub mod lower;
pub mod wire;

pub use lower::{lower_onnx_model, lower_onnx_model_with_limits};
pub use wire::{ModelWireView, OnnxWireError, OnnxWireLimits};

#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OnnxElemType {
    Float32 = 1,
    Uint8 = 2,
    Int8 = 3,
    Int16 = 5,
    Int32 = 6,
    Int64 = 7,
    Bool = 9,
    Float16 = 10,
    Float64 = 11,
    BFloat16 = 16,
}

impl OnnxElemType {
    pub const fn from_proto(code: i32) -> Result<Self, OnnxSubsetError> {
        match code {
            1 => Ok(Self::Float32),
            2 => Ok(Self::Uint8),
            3 => Ok(Self::Int8),
            5 => Ok(Self::Int16),
            6 => Ok(Self::Int32),
            7 => Ok(Self::Int64),
            9 => Ok(Self::Bool),
            10 => Ok(Self::Float16),
            11 => Ok(Self::Float64),
            16 => Ok(Self::BFloat16),
            other => Err(OnnxSubsetError::UnsupportedElemType(other)),
        }
    }

    pub const fn element_bytes(self) -> usize {
        match self {
            Self::Uint8 | Self::Int8 | Self::Bool => 1,
            Self::Int16 | Self::Float16 | Self::BFloat16 => 2,
            Self::Float32 | Self::Int32 => 4,
            Self::Int64 | Self::Float64 => 8,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StaticTensorSpec {
    pub elem_type: OnnxElemType,
    pub shape: Vec<usize>,
}

impl StaticTensorSpec {
    pub fn element_count(&self) -> Result<usize, OnnxSubsetError> {
        let mut prod = 1usize;
        for &d in &self.shape {
            if d == 0 {
                return Err(OnnxSubsetError::DynamicDimension);
            }
            prod = prod
                .checked_mul(d)
                .ok_or(OnnxSubsetError::ArithmeticOverflow)?;
        }
        Ok(prod)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct StaticInitializer {
    pub name: String,
    pub spec: StaticTensorSpec,
    pub raw_bytes: Vec<u8>,
    pub int64_values: Vec<i64>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum OnnxStaticOp {
    MatMul,
    Gemm {
        alpha: f32,
        beta: f32,
        trans_a: bool,
        trans_b: bool,
    },
    Conv {
        kernel_shape: Vec<usize>,
        strides: Vec<usize>,
        pads: Vec<usize>,
        dilations: Vec<usize>,
        group: usize,
    },
    LayerNorm {
        axis: i64,
        epsilon: f32,
    },
    RmsNorm {
        axis: i64,
        epsilon: f32,
    },
    Relu,
    Silu,
    Gelu,
    Add,
    Mul,
    Transpose {
        perm: Vec<usize>,
    },
    Reshape {
        target_shape: Vec<usize>,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub struct StaticOnnxNode {
    pub name: String,
    pub op: OnnxStaticOp,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    pub output_specs: Vec<StaticTensorSpec>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct StaticOnnxOpGraph {
    pub graph_name: String,
    pub ir_version: i64,
    pub opset_version: i64,
    pub inputs: Vec<(String, StaticTensorSpec)>,
    pub outputs: Vec<(String, StaticTensorSpec)>,
    pub initializers: Vec<StaticInitializer>,
    pub nodes: Vec<StaticOnnxNode>,
}

#[derive(Debug, PartialEq, Eq)]
pub enum OnnxSubsetError {
    Wire(OnnxWireError),
    MissingGraph,
    ExternalDataForbidden,
    DynamicDimension,
    ForbiddenDynamicOp(String),
    UnsupportedOp(String),
    UnsupportedElemType(i32),
    UndefinedValue(String),
    ShapeMismatch,
    InvalidAttribute,
    ArithmeticOverflow,
}

impl From<OnnxWireError> for OnnxSubsetError {
    fn from(err: OnnxWireError) -> Self {
        Self::Wire(err)
    }
}

impl std::fmt::Display for OnnxSubsetError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ONNX static subset error: {:?}", self)
    }
}

impl std::error::Error for OnnxSubsetError {}

#[cfg(test)]
mod tests {
    use super::*;

    fn push_varint(out: &mut Vec<u8>, mut v: u64) {
        loop {
            let mut b = (v & 0x7F) as u8;
            v >>= 7;
            if v != 0 {
                b |= 0x80;
            }
            out.push(b);
            if v == 0 {
                break;
            }
        }
    }

    fn push_len_field(out: &mut Vec<u8>, field: u32, payload: &[u8]) {
        push_varint(out, ((field as u64) << 3) | 2);
        push_varint(out, payload.len() as u64);
        out.extend_from_slice(payload);
    }

    fn push_varint_field(out: &mut Vec<u8>, field: u32, val: u64) {
        push_varint(out, (field as u64) << 3);
        push_varint(out, val);
    }

    fn encode_value_info(name: &str, elem_type: i32, dims: &[Result<i64, &str>]) -> Vec<u8> {
        let mut shape_pb = Vec::new();
        for d in dims {
            let mut dim_pb = Vec::new();
            match d {
                Ok(v) => push_varint_field(&mut dim_pb, 1, *v as u64),
                Err(sym) => push_len_field(&mut dim_pb, 2, sym.as_bytes()),
            }
            push_len_field(&mut shape_pb, 1, &dim_pb);
        }
        let mut tensor_ty = Vec::new();
        push_varint_field(&mut tensor_ty, 1, elem_type as u64);
        push_len_field(&mut tensor_ty, 2, &shape_pb);
        let mut ty_pb = Vec::new();
        push_len_field(&mut ty_pb, 1, &tensor_ty);
        let mut vi = Vec::new();
        push_len_field(&mut vi, 1, name.as_bytes());
        push_len_field(&mut vi, 2, &ty_pb);
        vi
    }

    fn encode_node(op: &str, inputs: &[&str], outputs: &[&str], attrs: &[Vec<u8>]) -> Vec<u8> {
        let mut n = Vec::new();
        for i in inputs {
            push_len_field(&mut n, 1, i.as_bytes());
        }
        for o in outputs {
            push_len_field(&mut n, 2, o.as_bytes());
        }
        push_len_field(&mut n, 4, op.as_bytes());
        for a in attrs {
            push_len_field(&mut n, 5, a);
        }
        n
    }

    fn encode_ints_attr(name: &str, vals: &[i64]) -> Vec<u8> {
        let mut a = Vec::new();
        push_len_field(&mut a, 1, name.as_bytes());
        for &v in vals {
            push_varint_field(&mut a, 8, v as u64);
        }
        push_varint_field(&mut a, 20, 7);
        a
    }

    fn encode_tensor_i64(name: &str, dims: &[i64], vals: &[i64]) -> Vec<u8> {
        let mut t = Vec::new();
        for &d in dims {
            push_varint_field(&mut t, 1, d as u64);
        }
        push_varint_field(&mut t, 2, 7);
        for &v in vals {
            push_varint_field(&mut t, 7, v as u64);
        }
        push_len_field(&mut t, 8, name.as_bytes());
        t
    }

    fn encode_tensor_f32_raw(name: &str, dims: &[i64], elem_count: usize) -> Vec<u8> {
        let mut t = Vec::new();
        for &d in dims {
            push_varint_field(&mut t, 1, d as u64);
        }
        push_varint_field(&mut t, 2, 1);
        push_len_field(&mut t, 8, name.as_bytes());
        push_len_field(&mut t, 9, &vec![0u8; elem_count * 4]);
        t
    }

    fn wrap_model(graph_pb: &[u8]) -> Vec<u8> {
        let mut opset = Vec::new();
        push_varint_field(&mut opset, 2, 19);
        let mut m = Vec::new();
        push_varint_field(&mut m, 1, 9);
        push_len_field(&mut m, 7, graph_pb);
        push_len_field(&mut m, 8, &opset);
        m
    }

    #[test]
    fn lowers_static_dag_and_rejects_dynamic_control_flow_and_unknown_dims() {
        let mut g = Vec::new();
        push_len_field(&mut g, 2, b"static_block");
        push_len_field(&mut g, 11, &encode_value_info("x", 1, &[Ok(2), Ok(4), Ok(8)]));
        push_len_field(&mut g, 5, &encode_tensor_f32_raw("w_mm", &[8, 6], 48));
        push_len_field(&mut g, 5, &encode_tensor_f32_raw("gamma", &[6], 6));
        push_len_field(&mut g, 5, &encode_tensor_i64("target_shape", &[2], &[8, 6]));
        push_len_field(&mut g, 1, &encode_node("MatMul", &["x", "w_mm"], &["h0"], &[]));
        push_len_field(&mut g, 1, &encode_node("RMSNorm", &["h0", "gamma"], &["h1"], &[]));
        push_len_field(&mut g, 1, &encode_node("Silu", &["h1"], &["h2"], &[]));
        push_len_field(
            &mut g,
            1,
            &encode_node(
                "Transpose",
                &["h2"],
                &["h3"],
                &[encode_ints_attr("perm", &[1, 0, 2])],
            ),
        );
        push_len_field(
            &mut g,
            1,
            &encode_node("Reshape", &["h3", "target_shape"], &["y"], &[]),
        );
        push_len_field(&mut g, 12, &encode_value_info("y", 1, &[Ok(8), Ok(6)]));

        let model_bytes = wrap_model(&g);
        let lowered = lower_onnx_model(&model_bytes).unwrap();
        assert_eq!(lowered.nodes.len(), 5);
        assert_eq!(lowered.outputs[0].1.shape, vec![8, 6]);

        for bad_op in ["If", "Loop", "Scan", "NonZero"] {
            let mut bad_g = Vec::new();
            push_len_field(&mut bad_g, 11, &encode_value_info("x", 1, &[Ok(4)]));
            push_len_field(&mut bad_g, 1, &encode_node(bad_op, &["x"], &["y"], &[]));
            push_len_field(&mut bad_g, 12, &encode_value_info("y", 1, &[Ok(4)]));
            assert_eq!(
                lower_onnx_model(&wrap_model(&bad_g)),
                Err(OnnxSubsetError::ForbiddenDynamicOp(bad_op.into()))
            );
        }

        let mut dyn_g = Vec::new();
        push_len_field(
            &mut dyn_g,
            11,
            &encode_value_info("x", 1, &[Err("batch"), Ok(8)]),
        );
        push_len_field(&mut dyn_g, 1, &encode_node("Relu", &["x"], &["y"], &[]));
        push_len_field(&mut dyn_g, 12, &encode_value_info("y", 1, &[Ok(1), Ok(8)]));
        assert_eq!(
            lower_onnx_model(&wrap_model(&dyn_g)),
            Err(OnnxSubsetError::DynamicDimension)
        );
    }

    #[test]
    fn lowers_conv_gemm_layernorm_gelu_add_mul_and_blocks_external_data() {
        let mut g = Vec::new();
        push_len_field(
            &mut g,
            11,
            &encode_value_info("img", 1, &[Ok(1), Ok(4), Ok(6), Ok(6)]),
        );
        push_len_field(&mut g, 5, &encode_tensor_f32_raw("k_conv", &[8, 4, 3, 3], 288));
        push_len_field(&mut g, 5, &encode_tensor_i64("flat_shape", &[2], &[1, 128]));
        push_len_field(&mut g, 5, &encode_tensor_f32_raw("w_gemm", &[16, 128], 2048));
        push_len_field(&mut g, 5, &encode_tensor_f32_raw("b_gemm", &[16], 16));
        push_len_field(&mut g, 5, &encode_tensor_f32_raw("ln_g", &[16], 16));

        push_len_field(&mut g, 1, &encode_node("Conv", &["img", "k_conv"], &["c0"], &[]));
        push_len_field(&mut g, 1, &encode_node("Relu", &["c0"], &["c1"], &[]));
        push_len_field(&mut g, 1, &encode_node("Reshape", &["c1", "flat_shape"], &["f0"], &[]));
        let mut trans_b_attr = Vec::new();
        push_len_field(&mut trans_b_attr, 1, b"transB");
        push_varint_field(&mut trans_b_attr, 3, 1);
        push_len_field(
            &mut g,
            1,
            &encode_node("Gemm", &["f0", "w_gemm", "b_gemm"], &["m0"], &[trans_b_attr]),
        );
        push_len_field(&mut g, 1, &encode_node("LayerNorm", &["m0", "ln_g"], &["m1"], &[]));
        push_len_field(&mut g, 1, &encode_node("Gelu", &["m1"], &["m2"], &[]));
        push_len_field(&mut g, 1, &encode_node("Add", &["m1", "m2"], &["m3"], &[]));
        push_len_field(&mut g, 1, &encode_node("Mul", &["m3", "ln_g"], &["out"], &[]));
        push_len_field(&mut g, 12, &encode_value_info("out", 1, &[Ok(1), Ok(16)]));

        let graph = lower_onnx_model(&wrap_model(&g)).unwrap();
        assert_eq!(graph.nodes.len(), 8);
        assert_eq!(graph.outputs[0].1.shape, vec![1, 16]);

        let mut ext_t = encode_tensor_f32_raw("ext_w", &[4], 4);
        push_varint_field(&mut ext_t, 13, 1);
        let mut ext_g = Vec::new();
        push_len_field(&mut ext_g, 5, &ext_t);
        push_len_field(&mut ext_g, 11, &encode_value_info("x", 1, &[Ok(4)]));
        push_len_field(&mut ext_g, 1, &encode_node("Add", &["x", "ext_w"], &["y"], &[]));
        push_len_field(&mut ext_g, 12, &encode_value_info("y", 1, &[Ok(4)]));
        assert_eq!(
            lower_onnx_model(&wrap_model(&ext_g)),
            Err(OnnxSubsetError::ExternalDataForbidden)
        );
    }
}
