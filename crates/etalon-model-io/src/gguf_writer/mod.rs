// Copyright (c) 2026-2027 Timothy Charles Holborn — CC BY-NC-ND 4.0.
#![forbid(unsafe_code)]

pub mod lora_emit;
pub mod quant_emit;

pub use lora_emit::{GgufLoraExporter, LoraAdapterConfig, LoraLayerPair};
pub use quant_emit::{
    dequantize_ternary_158, expected_tensor_bytes, f16_bits_to_f32, f32_to_bf16_bits,
    f32_to_f16_bits, quantize_tensor_f32, GgufQuantType,
};

use std::{collections::BTreeSet, io::Write};

pub const GGUF_MAGIC: [u8; 4] = *b"GGUF";
pub const GGUF_VERSION_V3: u32 = 3;
pub const GGUF_DEFAULT_ALIGNMENT: u64 = 32;
pub const GGUF_ALIGNMENT_64: u64 = 64;

#[derive(Clone, Debug, PartialEq)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    ArrayU32(Vec<u32>),
    ArrayI32(Vec<i32>),
    ArrayF32(Vec<f32>),
    ArrayU64(Vec<u64>),
    ArrayString(Vec<String>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl GgufValue {
    pub const fn type_id(&self) -> u32 {
        match self {
            Self::U8(_) => 0,
            Self::I8(_) => 1,
            Self::U16(_) => 2,
            Self::I16(_) => 3,
            Self::U32(_) => 4,
            Self::I32(_) => 5,
            Self::F32(_) => 6,
            Self::Bool(_) => 7,
            Self::String(_) => 8,
            Self::ArrayU32(_)
            | Self::ArrayI32(_)
            | Self::ArrayF32(_)
            | Self::ArrayU64(_)
            | Self::ArrayString(_) => 9,
            Self::U64(_) => 10,
            Self::I64(_) => 11,
            Self::F64(_) => 12,
        }
    }

    fn encode_payload(&self, out: &mut Vec<u8>) {
        match self {
            Self::U8(v) => out.push(*v),
            Self::I8(v) => out.push(*v as u8),
            Self::U16(v) => out.extend_from_slice(&v.to_le_bytes()),
            Self::I16(v) => out.extend_from_slice(&v.to_le_bytes()),
            Self::U32(v) => out.extend_from_slice(&v.to_le_bytes()),
            Self::I32(v) => out.extend_from_slice(&v.to_le_bytes()),
            Self::F32(v) => out.extend_from_slice(&v.to_le_bytes()),
            Self::Bool(v) => out.push(u8::from(*v)),
            Self::String(s) => push_gguf_str(out, s),
            Self::ArrayU32(xs) => {
                out.extend_from_slice(&4u32.to_le_bytes());
                out.extend_from_slice(&(xs.len() as u64).to_le_bytes());
                for x in xs {
                    out.extend_from_slice(&x.to_le_bytes());
                }
            }
            Self::ArrayI32(xs) => {
                out.extend_from_slice(&5u32.to_le_bytes());
                out.extend_from_slice(&(xs.len() as u64).to_le_bytes());
                for x in xs {
                    out.extend_from_slice(&x.to_le_bytes());
                }
            }
            Self::ArrayF32(xs) => {
                out.extend_from_slice(&6u32.to_le_bytes());
                out.extend_from_slice(&(xs.len() as u64).to_le_bytes());
                for x in xs {
                    out.extend_from_slice(&x.to_le_bytes());
                }
            }
            Self::ArrayU64(xs) => {
                out.extend_from_slice(&10u32.to_le_bytes());
                out.extend_from_slice(&(xs.len() as u64).to_le_bytes());
                for x in xs {
                    out.extend_from_slice(&x.to_le_bytes());
                }
            }
            Self::ArrayString(xs) => {
                out.extend_from_slice(&8u32.to_le_bytes());
                out.extend_from_slice(&(xs.len() as u64).to_le_bytes());
                for s in xs {
                    push_gguf_str(out, s);
                }
            }
            Self::U64(v) => out.extend_from_slice(&v.to_le_bytes()),
            Self::I64(v) => out.extend_from_slice(&v.to_le_bytes()),
            Self::F64(v) => out.extend_from_slice(&v.to_le_bytes()),
        }
    }
}

#[derive(Debug)]
pub enum GgufWriterError {
    InvalidAlignment,
    EmptyKey,
    DuplicateKey,
    EmptyTensorName,
    DuplicateTensor,
    InvalidShape,
    PayloadSizeMismatch { expected: usize, actual: usize },
    NonFiniteWeight,
    ArithmeticOverflow,
    Io(std::io::Error),
}

impl std::fmt::Display for GgufWriterError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "GGUF writer error: {:?}", self)
    }
}

impl std::error::Error for GgufWriterError {}

#[derive(Clone, Debug)]
struct PendingTensor {
    name: String,
    dims: Vec<u64>,
    quant: GgufQuantType,
    payload: Vec<u8>,
}

#[derive(Clone, Debug)]
pub struct GgufWriter {
    alignment: u64,
    kvs: Vec<(String, GgufValue)>,
    kv_keys: BTreeSet<String>,
    tensors: Vec<PendingTensor>,
    tensor_names: BTreeSet<String>,
}

impl GgufWriter {
    pub fn new_v3(alignment: u64) -> Result<Self, GgufWriterError> {
        if alignment < 32 || !alignment.is_power_of_two() || alignment > (1 << 20) {
            return Err(GgufWriterError::InvalidAlignment);
        }
        let mut writer = Self {
            alignment,
            kvs: Vec::new(),
            kv_keys: BTreeSet::new(),
            tensors: Vec::new(),
            tensor_names: BTreeSet::new(),
        };
        if alignment != GGUF_DEFAULT_ALIGNMENT {
            writer.add_kv("general.alignment", GgufValue::U32(alignment as u32))?;
        }
        Ok(writer)
    }

    pub fn alignment(&self) -> u64 {
        self.alignment
    }

    pub fn add_kv(
        &mut self,
        key: impl Into<String>,
        value: GgufValue,
    ) -> Result<(), GgufWriterError> {
        let key = key.into();
        if key.is_empty() {
            return Err(GgufWriterError::EmptyKey);
        }
        if !self.kv_keys.insert(key.clone()) {
            return Err(GgufWriterError::DuplicateKey);
        }
        self.kvs.push((key, value));
        Ok(())
    }

    pub fn add_raw_tensor(
        &mut self,
        name: impl Into<String>,
        dims: &[u64],
        quant: GgufQuantType,
        payload: Vec<u8>,
    ) -> Result<(), GgufWriterError> {
        let name = name.into();
        if name.is_empty() {
            return Err(GgufWriterError::EmptyTensorName);
        }
        if dims.is_empty() || dims.len() > 4 || dims.contains(&0) {
            return Err(GgufWriterError::InvalidShape);
        }
        let expected = expected_tensor_bytes(quant, dims)?;
        if payload.len() != expected {
            return Err(GgufWriterError::PayloadSizeMismatch {
                expected,
                actual: payload.len(),
            });
        }
        if !self.tensor_names.insert(name.clone()) {
            return Err(GgufWriterError::DuplicateTensor);
        }
        self.tensors.push(PendingTensor {
            name,
            dims: dims.to_vec(),
            quant,
            payload,
        });
        Ok(())
    }

    pub fn add_quantized_tensor(
        &mut self,
        name: impl Into<String>,
        dims: &[u64],
        quant: GgufQuantType,
        weights_f32: &[f32],
    ) -> Result<(), GgufWriterError> {
        let payload = quantize_tensor_f32(quant, dims, weights_f32)?;
        self.add_raw_tensor(name, dims, quant, payload)
    }

    pub fn write_to<W: Write>(&self, out: &mut W) -> Result<u64, GgufWriterError> {
        let mut meta = Vec::with_capacity(256 + self.kvs.len() * 48 + self.tensors.len() * 64);
        meta.extend_from_slice(&GGUF_MAGIC);
        meta.extend_from_slice(&GGUF_VERSION_V3.to_le_bytes());
        meta.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        meta.extend_from_slice(&(self.kvs.len() as u64).to_le_bytes());

        for (k, v) in &self.kvs {
            push_gguf_str(&mut meta, k);
            meta.extend_from_slice(&v.type_id().to_le_bytes());
            v.encode_payload(&mut meta);
        }

        let mut offsets = Vec::with_capacity(self.tensors.len());
        let mut data_cursor = 0u64;
        for t in &self.tensors {
            data_cursor = align_up_u64(data_cursor, self.alignment)?;
            offsets.push(data_cursor);
            push_gguf_str(&mut meta, &t.name);
            meta.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
            for &d in &t.dims {
                meta.extend_from_slice(&d.to_le_bytes());
            }
            meta.extend_from_slice(&t.quant.ggml_type_id().to_le_bytes());
            meta.extend_from_slice(&data_cursor.to_le_bytes());
            data_cursor = data_cursor
                .checked_add(t.payload.len() as u64)
                .ok_or(GgufWriterError::ArithmeticOverflow)?;
        }

        let meta_len = meta.len() as u64;
        let data_start = align_up_u64(meta_len, self.alignment)?;
        out.write_all(&meta).map_err(GgufWriterError::Io)?;
        write_zero_pad(out, (data_start - meta_len) as usize)?;

        let mut written_data = 0u64;
        for (t, &off) in self.tensors.iter().zip(offsets.iter()) {
            if off > written_data {
                write_zero_pad(out, (off - written_data) as usize)?;
                written_data = off;
            }
            out.write_all(&t.payload).map_err(GgufWriterError::Io)?;
            written_data += t.payload.len() as u64;
        }
        Ok(data_start + written_data)
    }

    pub fn to_bytes(&self) -> Result<Vec<u8>, GgufWriterError> {
        let mut buf = Vec::new();
        let _ = self.write_to(&mut buf)?;
        Ok(buf)
    }
}

fn push_gguf_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

fn align_up_u64(val: u64, align: u64) -> Result<u64, GgufWriterError> {
    val.checked_add(align - 1)
        .map(|v| v & !(align - 1))
        .ok_or(GgufWriterError::ArithmeticOverflow)
}

fn write_zero_pad<W: Write>(out: &mut W, mut count: usize) -> Result<(), GgufWriterError> {
    let zeros = [0u8; 64];
    while count > 0 {
        let step = count.min(zeros.len());
        out.write_all(&zeros[..step]).map_err(GgufWriterError::Io)?;
        count -= step;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf_writer::quant_emit::dequantize_tensor_f32;

    pub(super) fn parse_gguf_v3_directory(
        bytes: &[u8],
        alignment: usize,
    ) -> (usize, Vec<(String, Vec<u64>, u32, u64)>) {
        assert_eq!(&bytes[0..4], b"GGUF");
        assert_eq!(u32::from_le_bytes(bytes[4..8].try_into().unwrap()), 3);
        let tensor_count = u64::from_le_bytes(bytes[8..16].try_into().unwrap()) as usize;
        let kv_count = u64::from_le_bytes(bytes[16..24].try_into().unwrap()) as usize;
        let mut pos = 24usize;
        let read_str = |p: &mut usize| -> String {
            let n = u64::from_le_bytes(bytes[*p..*p + 8].try_into().unwrap()) as usize;
            *p += 8 + n;
            std::str::from_utf8(&bytes[*p - n..*p]).unwrap().to_string()
        };
        let skip_elem = |p: &mut usize, ty: u32| match ty {
            0 | 1 | 7 => *p += 1,
            2 | 3 => *p += 2,
            4..=6 => *p += 4,
            8 => {
                let _ = read_str(p);
            }
            10..=12 => *p += 8,
            _ => panic!("unexpected gguf value type {ty}"),
        };
        for _ in 0..kv_count {
            let _key = read_str(&mut pos);
            let ty = u32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap());
            pos += 4;
            if ty == 9 {
                let elem_ty = u32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap());
                let cnt = u64::from_le_bytes(bytes[pos + 4..pos + 12].try_into().unwrap());
                pos += 12;
                for _ in 0..cnt {
                    skip_elem(&mut pos, elem_ty);
                }
            } else {
                skip_elem(&mut pos, ty);
            }
        }
        let mut tensors = Vec::with_capacity(tensor_count);
        for _ in 0..tensor_count {
            let name = read_str(&mut pos);
            let rank = u32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
            pos += 4;
            let mut dims = Vec::with_capacity(rank);
            for _ in 0..rank {
                dims.push(u64::from_le_bytes(bytes[pos..pos + 8].try_into().unwrap()));
                pos += 8;
            }
            let ggml_type = u32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap());
            let offset = u64::from_le_bytes(bytes[pos + 4..pos + 12].try_into().unwrap());
            pos += 12;
            tensors.push((name, dims, ggml_type, offset));
        }
        let data_start = (pos + alignment - 1) & !(alignment - 1);
        (data_start, tensors)
    }

    #[test]
    fn gguf_v3_roundtrips_wire_layout_and_all_7_quant_formats() {
        let mut w = GgufWriter::new_v3(GGUF_ALIGNMENT_64).unwrap();
        w.add_kv("general.architecture", GgufValue::String("qwen3".into()))
            .unwrap();
        w.add_kv("qwen3.block_count", GgufValue::U32(28)).unwrap();

        let row256: Vec<f32> = (0..256).map(|i| (i as f32 - 128.0) * 0.03125).collect();
        for (name, qt) in [
            ("t.f32", GgufQuantType::F32),
            ("t.f16", GgufQuantType::F16),
            ("t.bf16", GgufQuantType::Bf16),
            ("t.q8_0", GgufQuantType::Q8_0),
            ("t.q4_k", GgufQuantType::Q4_K),
            ("t.mxfp4", GgufQuantType::Mxfp4),
            ("t.ternary", GgufQuantType::Ternary158),
        ] {
            w.add_quantized_tensor(name, &[256, 1], qt, &row256).unwrap();
        }
        let bytes = w.to_bytes().unwrap();
        let (data_start, tensors) = parse_gguf_v3_directory(&bytes, 64);
        assert_eq!(data_start % 64, 0);
        assert_eq!(tensors.len(), 7);

        for (name, dims, ggml_type, offset) in tensors {
            assert_eq!(offset % 64, 0);
            assert_eq!(dims, vec![256, 1]);
            let qt = GgufQuantType::from_ggml_id(ggml_type).unwrap();
            let len = expected_tensor_bytes(qt, &dims).unwrap();
            let start = data_start + offset as usize;
            let decoded = dequantize_tensor_f32(qt, &dims, &bytes[start..start + len]).unwrap();
            if qt == GgufQuantType::Ternary158 {
                assert!(decoded[0] < 0.0 && decoded[255] > 0.0);
            } else {
                let max_err = row256
                    .iter()
                    .zip(decoded.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                let tol = match qt {
                    GgufQuantType::F32 => 1e-6,
                    GgufQuantType::F16 => 5e-3,
                    GgufQuantType::Bf16 => 4e-2,
                    GgufQuantType::Q8_0 => 5e-2,
                    GgufQuantType::Q4_K => 0.35,
                    GgufQuantType::Mxfp4 => 0.85,
                    GgufQuantType::Ternary158 => unreachable!(),
                };
                assert!(max_err <= tol, "{name} max_err={max_err} > {tol}");
            }
        }
    }
}
