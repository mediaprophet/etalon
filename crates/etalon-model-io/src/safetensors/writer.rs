// Copyright (c) 2026-2027 Timothy Charles Holborn — CC BY-NC-ND 4.0.

use super::{
    SafeDtype, SafeTensorsError, MAX_SAFETENSORS_HEADER_BYTES, SAFETENSORS_DATA_ALIGNMENT,
};
use std::{collections::BTreeMap, io::Write};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SafeTensorsAlignment {
    /// Pads `(8 + header_len)` to a 64-byte boundary while packing tensor payloads contiguously.
    Contiguous64Header,
    /// Pads `(8 + header_len)` AND every individual tensor start offset to 64-byte boundaries.
    Aligned64PerTensor,
}

#[derive(Clone, Debug)]
pub struct SafeTensorInput {
    pub dtype: SafeDtype,
    pub shape: Vec<usize>,
    pub data: Vec<u8>,
}

#[derive(Clone, Debug)]
pub struct SafeTensorsWriter {
    alignment: SafeTensorsAlignment,
    metadata: BTreeMap<String, String>,
    tensors: BTreeMap<String, SafeTensorInput>,
}

impl SafeTensorsWriter {
    pub fn new(alignment: SafeTensorsAlignment) -> Self {
        Self {
            alignment,
            metadata: BTreeMap::new(),
            tensors: BTreeMap::new(),
        }
    }

    pub fn insert_metadata(&mut self, key: impl Into<String>, value: impl Into<String>) {
        self.metadata.insert(key.into(), value.into());
    }

    pub fn add_tensor(
        &mut self,
        name: impl Into<String>,
        dtype: SafeDtype,
        shape: Vec<usize>,
        data: &[u8],
    ) -> Result<(), SafeTensorsError> {
        let name = name.into();
        if name.is_empty() || name == "__metadata__" || self.tensors.contains_key(&name) {
            return Err(SafeTensorsError::DuplicateKey);
        }
        let expected = dtype.checked_byte_len(&shape)?;
        if data.len() != expected {
            return Err(SafeTensorsError::ByteLengthMismatch {
                expected,
                actual: data.len(),
            });
        }
        self.tensors.insert(
            name,
            SafeTensorInput {
                dtype,
                shape,
                data: data.to_vec(),
            },
        );
        Ok(())
    }

    pub fn write_to<W: Write>(&self, writer: &mut W) -> Result<usize, SafeTensorsError> {
        let mut cursor = 0usize;
        let mut planned: Vec<(&String, &SafeTensorInput, usize, usize, usize)> =
            Vec::with_capacity(self.tensors.len());

        for (name, tensor) in &self.tensors {
            let pad = if self.alignment == SafeTensorsAlignment::Aligned64PerTensor
                && !tensor.data.is_empty()
            {
                align_pad(cursor, SAFETENSORS_DATA_ALIGNMENT)
            } else {
                0
            };
            let begin = cursor
                .checked_add(pad)
                .ok_or(SafeTensorsError::ArithmeticOverflow)?;
            let end = begin
                .checked_add(tensor.data.len())
                .ok_or(SafeTensorsError::ArithmeticOverflow)?;
            planned.push((name, tensor, pad, begin, end));
            cursor = end;
        }

        let mut json = Vec::with_capacity(256 + planned.len() * 96);
        json.push(b'{');
        let mut first = true;
        if !self.metadata.is_empty() {
            first = false;
            json.extend_from_slice(b"\"__metadata__\":{");
            let mut first_meta = true;
            for (k, v) in &self.metadata {
                if !first_meta {
                    json.push(b',');
                }
                first_meta = false;
                push_json_string(&mut json, k);
                json.push(b':');
                push_json_string(&mut json, v);
            }
            json.push(b'}');
        }

        for &(name, tensor, _, begin, end) in &planned {
            if !first {
                json.push(b',');
            }
            first = false;
            push_json_string(&mut json, name);
            json.extend_from_slice(b":{\"dtype\":\"");
            json.extend_from_slice(tensor.dtype.as_str().as_bytes());
            json.extend_from_slice(b"\",\"shape\":[");
            for (idx, &dim) in tensor.shape.iter().enumerate() {
                if idx > 0 {
                    json.push(b',');
                }
                json.extend_from_slice(dim.to_string().as_bytes());
            }
            json.extend_from_slice(b"],\"data_offsets\":[");
            json.extend_from_slice(begin.to_string().as_bytes());
            json.push(b',');
            json.extend_from_slice(end.to_string().as_bytes());
            json.extend_from_slice(b"]}");
        }
        json.push(b'}');

        let total_prefix = 8usize
            .checked_add(json.len())
            .ok_or(SafeTensorsError::ArithmeticOverflow)?;
        let header_pad = align_pad(total_prefix, SAFETENSORS_DATA_ALIGNMENT);
        json.resize(json.len() + header_pad, b' ');
        if json.len() > MAX_SAFETENSORS_HEADER_BYTES {
            return Err(SafeTensorsError::HeaderTooLarge {
                header_bytes: json.len() as u64,
                max_bytes: MAX_SAFETENSORS_HEADER_BYTES,
            });
        }

        writer
            .write_all(&(json.len() as u64).to_le_bytes())
            .map_err(SafeTensorsError::Io)?;
        writer.write_all(&json).map_err(SafeTensorsError::Io)?;

        let zero_pad = [0u8; SAFETENSORS_DATA_ALIGNMENT];
        for &(_, tensor, pad, _, _) in &planned {
            if pad > 0 {
                writer
                    .write_all(&zero_pad[..pad])
                    .map_err(SafeTensorsError::Io)?;
            }
            writer
                .write_all(&tensor.data)
                .map_err(SafeTensorsError::Io)?;
        }

        8usize
            .checked_add(json.len())
            .and_then(|n| n.checked_add(cursor))
            .ok_or(SafeTensorsError::ArithmeticOverflow)
    }

    pub fn to_bytes(&self) -> Result<Vec<u8>, SafeTensorsError> {
        let mut out = Vec::new();
        let _ = self.write_to(&mut out)?;
        Ok(out)
    }
}

const fn align_pad(offset: usize, alignment: usize) -> usize {
    let rem = offset % alignment;
    if rem == 0 {
        0
    } else {
        alignment - rem
    }
}

fn push_json_string(out: &mut Vec<u8>, s: &str) {
    out.push(b'"');
    for ch in s.chars() {
        match ch {
            '"' => out.extend_from_slice(b"\\\""),
            '\\' => out.extend_from_slice(b"\\\\"),
            '\n' => out.extend_from_slice(b"\\n"),
            '\r' => out.extend_from_slice(b"\\r"),
            '\t' => out.extend_from_slice(b"\\t"),
            c if (c as u32) < 0x20 => {
                let esc = format!("\\u{:04x}", c as u32);
                out.extend_from_slice(esc.as_bytes());
            }
            c => {
                let mut buf = [0u8; 4];
                out.extend_from_slice(c.encode_utf8(&mut buf).as_bytes());
            }
        }
    }
    out.push(b'"');
}
