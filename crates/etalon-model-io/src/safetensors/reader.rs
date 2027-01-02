// Copyright (c) 2026-2027 Timothy Charles Holborn — CC BY-NC-ND 4.0.

use super::{
    reject_pickle_or_zip_magic, validate_offsets_and_gaps, validate_safe_shard_filename, SafeDtype,
    SafeTensorMeta, SafeTensorView, SafeTensorsError, MAX_SAFETENSORS_HEADER_BYTES,
};
use crate::lease::ModelLease;
use std::{collections::BTreeMap, sync::Arc};

#[derive(Clone, Debug)]
struct ParsedDirectory {
    data_start: usize,
    metadata: BTreeMap<String, String>,
    tensors: BTreeMap<String, SafeTensorMeta>,
}

#[derive(Clone, Debug)]
pub struct SafeTensorsView<'a> {
    bytes: &'a [u8],
    dir: ParsedDirectory,
}

impl<'a> SafeTensorsView<'a> {
    pub fn from_bytes(bytes: &'a [u8]) -> Result<Self, SafeTensorsError> {
        Ok(Self {
            bytes,
            dir: parse_directory(bytes)?,
        })
    }

    pub fn from_lease(lease: &'a ModelLease) -> Result<Self, SafeTensorsError> {
        let raw = lease.bytes();
        if raw.len() as u64 != lease.identity().byte_len {
            return Err(SafeTensorsError::TruncatedBuffer);
        }
        Self::from_bytes(raw)
    }

    pub fn data_section_offset(&self) -> usize {
        self.dir.data_start
    }

    pub fn metadata(&self) -> &BTreeMap<String, String> {
        &self.dir.metadata
    }

    pub fn tensor_names(&self) -> impl Iterator<Item = &str> {
        self.dir.tensors.keys().map(String::as_str)
    }

    pub fn len(&self) -> usize {
        self.dir.tensors.len()
    }

    pub fn is_empty(&self) -> bool {
        self.dir.tensors.is_empty()
    }

    pub fn tensor(&self, name: &str) -> Option<SafeTensorView<'_>> {
        lookup_tensor(&self.dir, self.bytes, name)
    }

    pub fn tensor_bytes(&self, name: &str) -> Option<&'a [u8]> {
        let meta = self.dir.tensors.get(name)?;
        Some(&self.bytes[self.dir.data_start..][meta.data_offsets[0]..meta.data_offsets[1]])
    }
}

#[derive(Clone, Debug)]
pub struct LeasedSafeTensors {
    lease: Arc<ModelLease>,
    dir: ParsedDirectory,
}

impl LeasedSafeTensors {
    pub fn open_lease(lease: Arc<ModelLease>) -> Result<Self, SafeTensorsError> {
        let raw = lease.bytes();
        if raw.len() as u64 != lease.identity().byte_len {
            return Err(SafeTensorsError::TruncatedBuffer);
        }
        let dir = parse_directory(raw)?;
        Ok(Self { lease, dir })
    }

    pub fn lease(&self) -> &Arc<ModelLease> {
        &self.lease
    }

    pub fn metadata(&self) -> &BTreeMap<String, String> {
        &self.dir.metadata
    }

    pub fn tensor(&self, name: &str) -> Option<SafeTensorView<'_>> {
        lookup_tensor(&self.dir, self.lease.bytes(), name)
    }
}

fn lookup_tensor<'s>(
    dir: &'s ParsedDirectory,
    bytes: &'s [u8],
    name: &str,
) -> Option<SafeTensorView<'s>> {
    let (key, meta) = dir.tensors.get_key_value(name)?;
    let data_buf = &bytes[dir.data_start..];
    Some(SafeTensorView {
        name: key.as_str(),
        dtype: meta.dtype,
        shape: meta.shape.as_slice(),
        data_offsets: meta.data_offsets,
        data: &data_buf[meta.data_offsets[0]..meta.data_offsets[1]],
    })
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SafeTensorsIndex {
    pub weight_map: BTreeMap<String, String>,
}

impl SafeTensorsIndex {
    pub fn parse_json(bytes: &[u8]) -> Result<Self, SafeTensorsError> {
        reject_pickle_or_zip_magic(bytes)?;
        if bytes.len() > MAX_SAFETENSORS_HEADER_BYTES {
            return Err(SafeTensorsError::HeaderTooLarge {
                header_bytes: bytes.len() as u64,
                max_bytes: MAX_SAFETENSORS_HEADER_BYTES,
            });
        }
        let text = std::str::from_utf8(bytes).map_err(|_| SafeTensorsError::InvalidUtf8Header)?;
        let mut cur = JsonCursor::new(text);
        cur.expect_byte(b'{')?;
        let mut weight_map: Option<BTreeMap<String, String>> = None;
        if !cur.consume_if(b'}') {
            loop {
                let key = cur.parse_string()?;
                cur.expect_byte(b':')?;
                if key == "weight_map" {
                    if weight_map.is_some() {
                        return Err(SafeTensorsError::DuplicateKey);
                    }
                    let map = cur.parse_string_map()?;
                    for shard in map.values() {
                        validate_safe_shard_filename(shard)?;
                    }
                    weight_map = Some(map);
                } else {
                    cur.skip_value(32)?;
                }
                if cur.consume_if(b',') {
                    continue;
                }
                cur.expect_byte(b'}')?;
                break;
            }
        }
        cur.expect_eof()?;
        Ok(Self {
            weight_map: weight_map.ok_or(SafeTensorsError::MissingTensorField)?,
        })
    }
}

#[derive(Clone, Debug)]
pub struct MultiShardSafeTensors {
    index: SafeTensorsIndex,
    shards: BTreeMap<String, LeasedSafeTensors>,
}

impl MultiShardSafeTensors {
    pub fn from_leases(
        index: SafeTensorsIndex,
        leases: BTreeMap<String, Arc<ModelLease>>,
    ) -> Result<Self, SafeTensorsError> {
        let mut shards = BTreeMap::new();
        for shard_name in index.weight_map.values() {
            if !shards.contains_key(shard_name) {
                let lease = leases
                    .get(shard_name)
                    .ok_or(SafeTensorsError::MissingShard)?;
                shards.insert(
                    shard_name.clone(),
                    LeasedSafeTensors::open_lease(Arc::clone(lease))?,
                );
            }
        }
        Ok(Self { index, shards })
    }

    pub fn index(&self) -> &SafeTensorsIndex {
        &self.index
    }

    pub fn tensor(&self, name: &str) -> Option<SafeTensorView<'_>> {
        let shard_name = self.index.weight_map.get(name)?;
        self.shards.get(shard_name)?.tensor(name)
    }
}

fn parse_directory(bytes: &[u8]) -> Result<ParsedDirectory, SafeTensorsError> {
    reject_pickle_or_zip_magic(bytes)?;
    if bytes.len() < 8 {
        return Err(SafeTensorsError::TruncatedBuffer);
    }
    let hdr_u64 = u64::from_le_bytes(bytes[..8].try_into().unwrap());
    if hdr_u64 == 0 {
        return Err(SafeTensorsError::EmptyHeader);
    }
    if hdr_u64 > MAX_SAFETENSORS_HEADER_BYTES as u64 {
        return Err(SafeTensorsError::HeaderTooLarge {
            header_bytes: hdr_u64,
            max_bytes: MAX_SAFETENSORS_HEADER_BYTES,
        });
    }
    let data_start = 8usize
        .checked_add(hdr_u64 as usize)
        .ok_or(SafeTensorsError::ArithmeticOverflow)?;
    if bytes.len() < data_start {
        return Err(SafeTensorsError::TruncatedBuffer);
    }
    let text = std::str::from_utf8(&bytes[8..data_start])
        .map_err(|_| SafeTensorsError::InvalidUtf8Header)?;
    let mut cur = JsonCursor::new(text);
    cur.expect_byte(b'{')?;
    let mut metadata = BTreeMap::new();
    let mut has_meta = false;
    let mut tensors = BTreeMap::new();
    if !cur.consume_if(b'}') {
        loop {
            let key = cur.parse_string()?;
            cur.expect_byte(b':')?;
            if key == "__metadata__" {
                if has_meta {
                    return Err(SafeTensorsError::DuplicateKey);
                }
                has_meta = true;
                metadata = cur.parse_string_map()?;
            } else if tensors.insert(key, cur.parse_tensor_meta()?).is_some() {
                return Err(SafeTensorsError::DuplicateKey);
            }
            if cur.consume_if(b',') {
                continue;
            }
            cur.expect_byte(b'}')?;
            break;
        }
    }
    cur.expect_eof()?;
    validate_offsets_and_gaps(&tensors, &bytes[data_start..])?;
    Ok(ParsedDirectory {
        data_start,
        metadata,
        tensors,
    })
}

struct JsonCursor<'a> {
    src: &'a [u8],
    pos: usize,
}

impl<'a> JsonCursor<'a> {
    fn new(text: &'a str) -> Self {
        Self {
            src: text.as_bytes(),
            pos: 0,
        }
    }

    fn err(&self) -> SafeTensorsError {
        SafeTensorsError::MalformedJson { offset: self.pos }
    }

    fn skip_ws(&mut self) {
        while matches!(self.src.get(self.pos), Some(b' ' | b'\t' | b'\r' | b'\n')) {
            self.pos += 1;
        }
    }

    fn consume_if(&mut self, target: u8) -> bool {
        self.skip_ws();
        if self.src.get(self.pos) == Some(&target) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    fn expect_byte(&mut self, target: u8) -> Result<(), SafeTensorsError> {
        if self.consume_if(target) {
            Ok(())
        } else {
            Err(self.err())
        }
    }

    fn expect_eof(&mut self) -> Result<(), SafeTensorsError> {
        self.skip_ws();
        if self.pos == self.src.len() {
            Ok(())
        } else {
            Err(self.err())
        }
    }

    fn parse_string(&mut self) -> Result<String, SafeTensorsError> {
        self.expect_byte(b'"')?;
        let mut out = String::new();
        while let Some(&b) = self.src.get(self.pos) {
            self.pos += 1;
            match b {
                b'"' => return Ok(out),
                b'\\' => {
                    let esc = *self.src.get(self.pos).ok_or_else(|| self.err())?;
                    self.pos += 1;
                    match esc {
                        b'"' | b'\\' | b'/' => out.push(esc as char),
                        b'b' => out.push('\u{0008}'),
                        b'f' => out.push('\u{000C}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let s = std::str::from_utf8(
                                self.src.get(self.pos..self.pos + 4).ok_or_else(|| self.err())?,
                            )
                            .map_err(|_| self.err())?;
                            let code = u16::from_str_radix(s, 16).map_err(|_| self.err())?;
                            self.pos += 4;
                            out.push(char::from_u32(u32::from(code)).ok_or_else(|| self.err())?);
                        }
                        _ => return Err(self.err()),
                    }
                }
                0x00..=0x1F => return Err(self.err()),
                _ => {
                    let start = self.pos - 1;
                    let ch = std::str::from_utf8(&self.src[start..])
                        .ok()
                        .and_then(|s| s.chars().next())
                        .ok_or_else(|| self.err())?;
                    self.pos = start + ch.len_utf8();
                    out.push(ch);
                }
            }
        }
        Err(self.err())
    }

    fn parse_usize(&mut self) -> Result<usize, SafeTensorsError> {
        self.skip_ws();
        let start = self.pos;
        while matches!(self.src.get(self.pos), Some(b'0'..=b'9')) {
            self.pos += 1;
        }
        if self.pos == start {
            return Err(self.err());
        }
        let v: u64 = std::str::from_utf8(&self.src[start..self.pos])
            .map_err(|_| self.err())?
            .parse()
            .map_err(|_| SafeTensorsError::ArithmeticOverflow)?;
        usize::try_from(v).map_err(|_| SafeTensorsError::ArithmeticOverflow)
    }

    fn parse_usize_array(&mut self) -> Result<Vec<usize>, SafeTensorsError> {
        self.expect_byte(b'[')?;
        let mut vals = Vec::new();
        if self.consume_if(b']') {
            return Ok(vals);
        }
        loop {
            vals.push(self.parse_usize()?);
            if !self.consume_if(b',') {
                self.expect_byte(b']')?;
                return Ok(vals);
            }
        }
    }

    fn parse_string_map(&mut self) -> Result<BTreeMap<String, String>, SafeTensorsError> {
        self.expect_byte(b'{')?;
        let mut map = BTreeMap::new();
        if self.consume_if(b'}') {
            return Ok(map);
        }
        loop {
            let k = self.parse_string()?;
            self.expect_byte(b':')?;
            let v = self.parse_string()?;
            if map.insert(k, v).is_some() {
                return Err(SafeTensorsError::DuplicateKey);
            }
            if !self.consume_if(b',') {
                self.expect_byte(b'}')?;
                return Ok(map);
            }
        }
    }

    fn parse_tensor_meta(&mut self) -> Result<SafeTensorMeta, SafeTensorsError> {
        self.expect_byte(b'{')?;
        let (mut dtype, mut shape, mut offsets) = (None, None, None);
        if self.consume_if(b'}') {
            return Err(SafeTensorsError::MissingTensorField);
        }
        loop {
            let field = self.parse_string()?;
            self.expect_byte(b':')?;
            match field.as_str() {
                "dtype" if dtype.is_none() => {
                    dtype = Some(SafeDtype::from_tag(&self.parse_string()?)?);
                }
                "shape" if shape.is_none() => shape = Some(self.parse_usize_array()?),
                "data_offsets" if offsets.is_none() => {
                    let arr = self.parse_usize_array()?;
                    if arr.len() != 2 {
                        return Err(SafeTensorsError::InvalidOffsets);
                    }
                    offsets = Some([arr[0], arr[1]]);
                }
                "dtype" | "shape" | "data_offsets" => return Err(SafeTensorsError::DuplicateKey),
                _ => return Err(self.err()),
            }
            if !self.consume_if(b',') {
                self.expect_byte(b'}')?;
                break;
            }
        }
        Ok(SafeTensorMeta {
            dtype: dtype.ok_or(SafeTensorsError::MissingTensorField)?,
            shape: shape.ok_or(SafeTensorsError::MissingTensorField)?,
            data_offsets: offsets.ok_or(SafeTensorsError::MissingTensorField)?,
        })
    }

    fn skip_value(&mut self, max_depth: usize) -> Result<(), SafeTensorsError> {
        if max_depth == 0 {
            return Err(self.err());
        }
        self.skip_ws();
        match *self.src.get(self.pos).ok_or_else(|| self.err())? {
            b'"' => self.parse_string().map(|_| ()),
            b'{' => {
                self.pos += 1;
                if self.consume_if(b'}') {
                    return Ok(());
                }
                loop {
                    let _ = self.parse_string()?;
                    self.expect_byte(b':')?;
                    self.skip_value(max_depth - 1)?;
                    if !self.consume_if(b',') {
                        return self.expect_byte(b'}');
                    }
                }
            }
            b'[' => {
                self.pos += 1;
                if self.consume_if(b']') {
                    return Ok(());
                }
                loop {
                    self.skip_value(max_depth - 1)?;
                    if !self.consume_if(b',') {
                        return self.expect_byte(b']');
                    }
                }
            }
            b't' | b'f' | b'n' => {
                for lit in [b"true".as_slice(), b"false", b"null"] {
                    if self.src.get(self.pos..self.pos + lit.len()) == Some(lit) {
                        self.pos += lit.len();
                        return Ok(());
                    }
                }
                Err(self.err())
            }
            b'-' | b'0'..=b'9' => {
                self.pos += 1;
                while let Some(&c) = self.src.get(self.pos) {
                    if c.is_ascii_digit() || matches!(c, b'.' | b'e' | b'E' | b'+' | b'-') {
                        self.pos += 1;
                    } else {
                        break;
                    }
                }
                Ok(())
            }
            _ => Err(self.err()),
        }
    }
}
