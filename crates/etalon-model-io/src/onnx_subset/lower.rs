// Copyright (c) 2026-2027 Timothy Charles Holborn — CC BY-NC-ND 4.0.

use super::{
    wire::{
        decode_value_info_header, for_each_shape_dim, scan_attr_wire, scan_tensor_wire,
        AttrEventWire, DimWire, GraphItemWire, GraphWireIter, ModelWireView, OnnxWireLimits,
        ProtoCursor, TensorFieldWire,
    },
    OnnxElemType, OnnxStaticOp, OnnxSubsetError, StaticInitializer, StaticOnnxNode,
    StaticOnnxOpGraph, StaticTensorSpec,
};
use std::collections::BTreeMap;

pub fn lower_onnx_model(bytes: &[u8]) -> Result<StaticOnnxOpGraph, OnnxSubsetError> {
    lower_onnx_model_with_limits(bytes, OnnxWireLimits::default())
}

pub fn lower_onnx_model_with_limits(
    bytes: &[u8],
    limits: OnnxWireLimits,
) -> Result<StaticOnnxOpGraph, OnnxSubsetError> {
    let model = ModelWireView::decode(bytes, limits)?;
    let graph_bytes = model.graph_bytes.ok_or(OnnxSubsetError::MissingGraph)?;

    let mut graph_name = String::new();
    let (mut raw_in, mut raw_out, mut raw_init, mut raw_nodes) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());

    for item in GraphWireIter::new(graph_bytes, limits.max_fields) {
        match item? {
            GraphItemWire::Name(s) => graph_name = s.to_string(),
            GraphItemWire::Input(b) => raw_in.push(b),
            GraphItemWire::Output(b) => raw_out.push(b),
            GraphItemWire::Initializer(b) => raw_init.push(b),
            GraphItemWire::Node(b) => raw_nodes.push(b),
            GraphItemWire::ValueInfo(b) => {
                let _ = parse_static_value_info(b)?;
            }
        }
    }

    let mut initializers = Vec::with_capacity(raw_init.len());
    let mut init_map = BTreeMap::new();
    let mut env = BTreeMap::new();

    for b in raw_init {
        let init = parse_initializer(b)?;
        env.insert(init.name.clone(), init.spec.clone());
        init_map.insert(init.name.clone(), initializers.len());
        initializers.push(init);
    }

    let mut inputs = Vec::with_capacity(raw_in.len());
    for b in raw_in {
        let (name, spec) = parse_static_value_info(b)?;
        if !init_map.contains_key(&name) {
            env.insert(name.clone(), spec.clone());
            inputs.push((name, spec));
        }
    }

    let mut nodes = Vec::with_capacity(raw_nodes.len());
    for b in raw_nodes {
        nodes.push(lower_node(b, &mut env, &initializers, &init_map)?);
    }

    let mut outputs = Vec::with_capacity(raw_out.len());
    for b in raw_out {
        let (name, expected) = parse_static_value_info(b)?;
        let actual = env
            .get(&name)
            .ok_or_else(|| OnnxSubsetError::UndefinedValue(name.clone()))?;
        if actual != &expected {
            return Err(OnnxSubsetError::ShapeMismatch);
        }
        outputs.push((name, expected));
    }

    Ok(StaticOnnxOpGraph {
        graph_name,
        ir_version: model.ir_version,
        opset_version: model.opset_version,
        inputs,
        outputs,
        initializers,
        nodes,
    })
}

fn parse_static_value_info(raw: &[u8]) -> Result<(String, StaticTensorSpec), OnnxSubsetError> {
    let (name, elem_code, shape_opt) = decode_value_info_header(raw)?;
    if name.is_empty() {
        return Err(OnnxSubsetError::InvalidAttribute);
    }
    let elem_type = OnnxElemType::from_proto(elem_code)?;
    let shape_bytes = shape_opt.ok_or(OnnxSubsetError::DynamicDimension)?;
    let mut shape = Vec::new();
    let mut bad = false;
    for_each_shape_dim(shape_bytes, |dim| {
        match dim {
            DimWire::Static(v) if v > 0 => match usize::try_from(v) {
                Ok(u) => shape.push(u),
                Err(_) => bad = true,
            },
            _ => bad = true,
        }
        Ok(())
    })?;
    if bad || shape.is_empty() {
        return Err(OnnxSubsetError::DynamicDimension);
    }
    Ok((name.to_string(), StaticTensorSpec { elem_type, shape }))
}

fn parse_initializer(raw: &[u8]) -> Result<StaticInitializer, OnnxSubsetError> {
    let (mut name, mut dt, mut loc) = (String::new(), 0i32, 0i32);
    let (mut dims, mut i64_vals, mut f32_vals) = (Vec::new(), Vec::new(), Vec::new());
    let mut raw_data: Option<&[u8]> = None;
    scan_tensor_wire(raw, |ev| match ev {
        TensorFieldWire::Dim(d) => dims.push(d),
        TensorFieldWire::DataType(t) => dt = t,
        TensorFieldWire::DataLocation(l) => loc = l,
        TensorFieldWire::Name(n) => name = n.to_string(),
        TensorFieldWire::RawData(b) => raw_data = Some(b),
        TensorFieldWire::FloatElem(f) => f32_vals.push(f),
        TensorFieldWire::Int64Elem(v) => i64_vals.push(v),
    })?;
    if loc != 0 {
        return Err(OnnxSubsetError::ExternalDataForbidden);
    }
    let elem_type = OnnxElemType::from_proto(dt)?;
    if dims.is_empty() || dims.iter().any(|&d| d <= 0) {
        return Err(OnnxSubsetError::DynamicDimension);
    }
    let shape: Vec<usize> = dims
        .into_iter()
        .map(|d| usize::try_from(d).map_err(|_| OnnxSubsetError::ArithmeticOverflow))
        .collect::<Result<_, _>>()?;
    let spec = StaticTensorSpec { elem_type, shape };
    let count = spec.element_count()?;
    let bytes_out = if let Some(b) = raw_data {
        if elem_type == OnnxElemType::Int64 && i64_vals.is_empty() && b.len() == count * 8 {
            for c in b.chunks_exact(8) {
                i64_vals.push(i64::from_le_bytes(c.try_into().unwrap()));
            }
        }
        b.to_vec()
    } else if !f32_vals.is_empty() {
        f32_vals.into_iter().flat_map(f32::to_le_bytes).collect()
    } else {
        i64_vals.iter().copied().flat_map(i64::to_le_bytes).collect()
    };
    let expected = count
        .checked_mul(elem_type.element_bytes())
        .ok_or(OnnxSubsetError::ArithmeticOverflow)?;
    if bytes_out.len() != expected {
        return Err(OnnxSubsetError::ShapeMismatch);
    }
    Ok(StaticInitializer {
        name,
        spec,
        raw_bytes: bytes_out,
        int64_values: i64_vals,
    })
}

#[derive(Default)]
struct NodeAttrs {
    ints: BTreeMap<String, Vec<i64>>,
    int_val: BTreeMap<String, i64>,
    float_val: BTreeMap<String, f32>,
    has_subgraph: bool,
}

fn lower_node(
    raw: &[u8],
    env: &mut BTreeMap<String, StaticTensorSpec>,
    initializers: &[StaticInitializer],
    init_map: &BTreeMap<String, usize>,
) -> Result<StaticOnnxNode, OnnxSubsetError> {
    let mut cur = ProtoCursor::new(raw, 1024);
    let (mut inputs, mut outputs) = (Vec::new(), Vec::new());
    let (mut name, mut op_type, mut attrs) = (String::new(), String::new(), NodeAttrs::default());

    while let Some((field, wt)) = cur.next_tag()? {
        match (field, wt) {
            (1, 2) => inputs.push(cur.read_str()?.to_string()),
            (2, 2) => outputs.push(cur.read_str()?.to_string()),
            (3, 2) => name = cur.read_str()?.to_string(),
            (4, 2) => op_type = cur.read_str()?.to_string(),
            (5, 2) => scan_attr_wire(cur.read_bytes()?, |ev| match ev {
                AttrEventWire::Int(k, v) => {
                    attrs.int_val.insert(k.to_string(), v);
                }
                AttrEventWire::Float(k, v) => {
                    attrs.float_val.insert(k.to_string(), v);
                }
                AttrEventWire::IntElem(k, v) => {
                    attrs.ints.entry(k.to_string()).or_default().push(v);
                }
                AttrEventWire::Subgraph => attrs.has_subgraph = true,
            })?,
            _ => cur.skip_value(wt)?,
        }
    }

    if attrs.has_subgraph
        || matches!(
            op_type.as_str(),
            "If" | "Loop" | "Scan" | "NonZero" | "Compress" | "Unique" | "Range" | "OneHot"
        )
    {
        return Err(OnnxSubsetError::ForbiddenDynamicOp(op_type));
    }
    if outputs.len() != 1 || inputs.is_empty() {
        return Err(OnnxSubsetError::ShapeMismatch);
    }
    let get = |nm: &str| {
        env.get(nm)
            .cloned()
            .ok_or_else(|| OnnxSubsetError::UndefinedValue(nm.to_string()))
    };

    let (op, out_spec) = match op_type.as_str() {
        "Relu" | "Silu" | "Gelu" if inputs.len() == 1 => {
            let kind = match op_type.as_str() {
                "Relu" => OnnxStaticOp::Relu,
                "Silu" => OnnxStaticOp::Silu,
                _ => OnnxStaticOp::Gelu,
            };
            (kind, get(&inputs[0])?)
        }
        "Add" | "Mul" if inputs.len() == 2 => {
            let (a, b) = (get(&inputs[0])?, get(&inputs[1])?);
            if a.elem_type != b.elem_type {
                return Err(OnnxSubsetError::ShapeMismatch);
            }
            let kind = if op_type == "Add" {
                OnnxStaticOp::Add
            } else {
                OnnxStaticOp::Mul
            };
            (
                kind,
                StaticTensorSpec {
                    elem_type: a.elem_type,
                    shape: broadcast_shapes(&a.shape, &b.shape)?,
                },
            )
        }
        "MatMul" if inputs.len() == 2 => {
            let (a, b) = (get(&inputs[0])?, get(&inputs[1])?);
            if a.elem_type != b.elem_type
                || a.shape.len() < 2
                || b.shape.len() < 2
                || a.shape[a.shape.len() - 1] != b.shape[b.shape.len() - 2]
            {
                return Err(OnnxSubsetError::ShapeMismatch);
            }
            let mut shape = broadcast_shapes(
                &a.shape[..a.shape.len() - 2],
                &b.shape[..b.shape.len() - 2],
            )?;
            shape.push(a.shape[a.shape.len() - 2]);
            shape.push(b.shape[b.shape.len() - 1]);
            (
                OnnxStaticOp::MatMul,
                StaticTensorSpec {
                    elem_type: a.elem_type,
                    shape,
                },
            )
        }
        "Gemm" if (2..=3).contains(&inputs.len()) => {
            let (a, b) = (get(&inputs[0])?, get(&inputs[1])?);
            if a.elem_type != b.elem_type || a.shape.len() != 2 || b.shape.len() != 2 {
                return Err(OnnxSubsetError::ShapeMismatch);
            }
            let ta = attrs.int_val.get("transA").copied().unwrap_or(0) != 0;
            let tb = attrs.int_val.get("transB").copied().unwrap_or(0) != 0;
            let (m, k1) = if ta { (a.shape[1], a.shape[0]) } else { (a.shape[0], a.shape[1]) };
            let (k2, n) = if tb { (b.shape[1], b.shape[0]) } else { (b.shape[0], b.shape[1]) };
            if k1 != k2 {
                return Err(OnnxSubsetError::ShapeMismatch);
            }
            if inputs.len() == 3 {
                let _ = broadcast_shapes(&[m, n], &get(&inputs[2])?.shape)?;
            }
            (
                OnnxStaticOp::Gemm {
                    alpha: attrs.float_val.get("alpha").copied().unwrap_or(1.0),
                    beta: attrs.float_val.get("beta").copied().unwrap_or(1.0),
                    trans_a: ta,
                    trans_b: tb,
                },
                StaticTensorSpec {
                    elem_type: a.elem_type,
                    shape: vec![m, n],
                },
            )
        }
        "Conv" => lower_conv(&inputs, &attrs, &get)?,
        "LayerNorm" | "LayerNormalization" | "RMSNorm" | "SimplifiedLayerNormalization"
            if inputs.len() >= 2 =>
        {
            let (x, scale) = (get(&inputs[0])?, get(&inputs[1])?);
            let axis = attrs.int_val.get("axis").copied().unwrap_or(-1);
            let epsilon = attrs.float_val.get("epsilon").copied().unwrap_or(1e-5);
            let ax = resolve_axis(axis, x.shape.len())?;
            if x.shape[ax..] != scale.shape[..] {
                return Err(OnnxSubsetError::ShapeMismatch);
            }
            let kind = if matches!(op_type.as_str(), "RMSNorm" | "SimplifiedLayerNormalization") {
                OnnxStaticOp::RmsNorm { axis, epsilon }
            } else {
                OnnxStaticOp::LayerNorm { axis, epsilon }
            };
            (kind, x)
        }
        "Transpose" if inputs.len() == 1 => {
            let x = get(&inputs[0])?;
            let rank = x.shape.len();
            let perm: Vec<usize> = if let Some(raw_p) = attrs.ints.get("perm") {
                raw_p
                    .iter()
                    .map(|&v| usize::try_from(v).map_err(|_| OnnxSubsetError::InvalidAttribute))
                    .collect::<Result<_, _>>()?
            } else {
                (0..rank).rev().collect()
            };
            if perm.len() != rank {
                return Err(OnnxSubsetError::InvalidAttribute);
            }
            let mut seen = vec![false; rank];
            let mut out_shape = Vec::with_capacity(rank);
            for &p in &perm {
                if p >= rank || seen[p] {
                    return Err(OnnxSubsetError::InvalidAttribute);
                }
                seen[p] = true;
                out_shape.push(x.shape[p]);
            }
            (
                OnnxStaticOp::Transpose { perm },
                StaticTensorSpec {
                    elem_type: x.elem_type,
                    shape: out_shape,
                },
            )
        }
        "Reshape" if inputs.len() == 2 => {
            let x = get(&inputs[0])?;
            let idx = *init_map
                .get(&inputs[1])
                .ok_or(OnnxSubsetError::DynamicDimension)?;
            let si = &initializers[idx];
            if si.spec.elem_type != OnnxElemType::Int64
                || si.int64_values.is_empty()
                || si.int64_values.iter().any(|&d| d <= 0)
            {
                return Err(OnnxSubsetError::DynamicDimension);
            }
            let target_shape: Vec<usize> = si
                .int64_values
                .iter()
                .map(|&d| usize::try_from(d).map_err(|_| OnnxSubsetError::ArithmeticOverflow))
                .collect::<Result<_, _>>()?;
            let out_spec = StaticTensorSpec {
                elem_type: x.elem_type,
                shape: target_shape.clone(),
            };
            if x.element_count()? != out_spec.element_count()? {
                return Err(OnnxSubsetError::ShapeMismatch);
            }
            (OnnxStaticOp::Reshape { target_shape }, out_spec)
        }
        "Relu" | "Silu" | "Gelu" | "Add" | "Mul" | "MatMul" | "Gemm" | "LayerNorm"
        | "LayerNormalization" | "RMSNorm" | "SimplifiedLayerNormalization" | "Transpose"
        | "Reshape" => return Err(OnnxSubsetError::ShapeMismatch),
        _ => return Err(OnnxSubsetError::UnsupportedOp(op_type)),
    };

    env.insert(outputs[0].clone(), out_spec.clone());
    Ok(StaticOnnxNode {
        name,
        op,
        inputs,
        outputs,
        output_specs: vec![out_spec],
    })
}

fn lower_conv(
    inputs: &[String],
    attrs: &NodeAttrs,
    get: &impl Fn(&str) -> Result<StaticTensorSpec, OnnxSubsetError>,
) -> Result<(OnnxStaticOp, StaticTensorSpec), OnnxSubsetError> {
    if !(2..=3).contains(&inputs.len()) {
        return Err(OnnxSubsetError::ShapeMismatch);
    }
    let (x, w) = (get(&inputs[0])?, get(&inputs[1])?);
    if x.elem_type != w.elem_type || x.shape.len() < 3 || x.shape.len() != w.shape.len() {
        return Err(OnnxSubsetError::ShapeMismatch);
    }
    let sp = x.shape.len() - 2;
    let group = usize::try_from(attrs.int_val.get("group").copied().unwrap_or(1))
        .map_err(|_| OnnxSubsetError::InvalidAttribute)?;
    if group == 0 || x.shape[1] != w.shape[1].saturating_mul(group) || w.shape[0] % group != 0 {
        return Err(OnnxSubsetError::ShapeMismatch);
    }
    let kernel_shape = w.shape[2..].to_vec();
    let strides = int_list(attrs.ints.get("strides"), sp, 1, 1)?;
    let dilations = int_list(attrs.ints.get("dilations"), sp, 1, 1)?;
    let pads = int_list(attrs.ints.get("pads"), sp * 2, 0, 0)?;

    let mut out_shape = vec![x.shape[0], w.shape[0]];
    for d in 0..sp {
        let eff_k = dilations[d]
            .checked_mul(kernel_shape[d] - 1)
            .and_then(|v| v.checked_add(1))
            .ok_or(OnnxSubsetError::ArithmeticOverflow)?;
        let padded = x.shape[2 + d]
            .checked_add(pads[d])
            .and_then(|v| v.checked_add(pads[sp + d]))
            .ok_or(OnnxSubsetError::ArithmeticOverflow)?;
        if padded < eff_k {
            return Err(OnnxSubsetError::ShapeMismatch);
        }
        out_shape.push((padded - eff_k) / strides[d] + 1);
    }
    Ok((
        OnnxStaticOp::Conv {
            kernel_shape,
            strides,
            pads,
            dilations,
            group,
        },
        StaticTensorSpec {
            elem_type: x.elem_type,
            shape: out_shape,
        },
    ))
}

fn int_list(
    opt: Option<&Vec<i64>>,
    len: usize,
    default_v: usize,
    min_v: i64,
) -> Result<Vec<usize>, OnnxSubsetError> {
    let Some(raw) = opt else {
        return Ok(vec![default_v; len]);
    };
    if raw.len() != len || raw.iter().any(|&v| v < min_v) {
        return Err(OnnxSubsetError::InvalidAttribute);
    }
    raw.iter()
        .map(|&v| usize::try_from(v).map_err(|_| OnnxSubsetError::InvalidAttribute))
        .collect()
}

fn resolve_axis(axis: i64, rank: usize) -> Result<usize, OnnxSubsetError> {
    let r = rank as i64;
    let idx = if axis < 0 { r + axis } else { axis };
    usize::try_from(idx)
        .ok()
        .filter(|&u| u < rank)
        .ok_or(OnnxSubsetError::InvalidAttribute)
}

fn broadcast_shapes(a: &[usize], b: &[usize]) -> Result<Vec<usize>, OnnxSubsetError> {
    let rank = a.len().max(b.len());
    let mut out = vec![1usize; rank];
    for i in 0..rank {
        let da = if i < rank - a.len() { 1 } else { a[i - (rank - a.len())] };
        let db = if i < rank - b.len() { 1 } else { b[i - (rank - b.len())] };
        out[i] = if da == db || db == 1 {
            da
        } else if da == 1 {
            db
        } else {
            return Err(OnnxSubsetError::ShapeMismatch);
        };
    }
    Ok(out)
}
