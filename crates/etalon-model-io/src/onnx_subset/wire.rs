// Copyright (c) 2026-2027 Timothy Charles Holborn — CC BY-NC-ND 4.0.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OnnxWireLimits {
    pub max_bytes: usize,
    pub max_fields: u64,
}

impl Default for OnnxWireLimits {
    fn default() -> Self {
        Self {
            max_bytes: 512 * 1024 * 1024,
            max_fields: 4_000_000,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OnnxWireError {
    SizeLimitExceeded,
    FieldBudgetExceeded,
    Truncated,
    VarintOverflow,
    UnsupportedWireType(u8),
    InvalidUtf8,
}

#[derive(Clone, Copy, Debug)]
pub struct ProtoCursor<'a> {
    bytes: &'a [u8],
    pos: usize,
    remaining_fields: u64,
}

impl<'a> ProtoCursor<'a> {
    pub fn new(bytes: &'a [u8], remaining_fields: u64) -> Self {
        Self {
            bytes,
            pos: 0,
            remaining_fields,
        }
    }

    pub fn is_eof(&self) -> bool {
        self.pos >= self.bytes.len()
    }

    pub fn remaining_fields(&self) -> u64 {
        self.remaining_fields
    }

    fn charge(&mut self) -> Result<(), OnnxWireError> {
        if self.remaining_fields == 0 {
            return Err(OnnxWireError::FieldBudgetExceeded);
        }
        self.remaining_fields -= 1;
        Ok(())
    }

    pub fn take(&mut self, len: usize) -> Result<&'a [u8], OnnxWireError> {
        let end = self.pos.checked_add(len).ok_or(OnnxWireError::Truncated)?;
        let out = self.bytes.get(self.pos..end).ok_or(OnnxWireError::Truncated)?;
        self.pos = end;
        Ok(out)
    }

    pub fn read_varint(&mut self) -> Result<u64, OnnxWireError> {
        let mut acc = 0u64;
        let mut shift = 0u32;
        for _ in 0..10 {
            let b = *self.bytes.get(self.pos).ok_or(OnnxWireError::Truncated)?;
            self.pos += 1;
            if shift == 63 && (b & 0x7E) != 0 {
                return Err(OnnxWireError::VarintOverflow);
            }
            acc |= u64::from(b & 0x7F) << shift;
            if (b & 0x80) == 0 {
                return Ok(acc);
            }
            shift += 7;
        }
        Err(OnnxWireError::VarintOverflow)
    }

    pub fn read_fixed32(&mut self) -> Result<u32, OnnxWireError> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    pub fn read_fixed64(&mut self) -> Result<u64, OnnxWireError> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    pub fn read_bytes(&mut self) -> Result<&'a [u8], OnnxWireError> {
        let len = usize::try_from(self.read_varint()?).map_err(|_| OnnxWireError::Truncated)?;
        self.take(len)
    }

    pub fn read_str(&mut self) -> Result<&'a str, OnnxWireError> {
        std::str::from_utf8(self.read_bytes()?).map_err(|_| OnnxWireError::InvalidUtf8)
    }

    pub fn next_tag(&mut self) -> Result<Option<(u32, u8)>, OnnxWireError> {
        if self.is_eof() {
            return Ok(None);
        }
        self.charge()?;
        let tag = self.read_varint()?;
        let field = u32::try_from(tag >> 3).map_err(|_| OnnxWireError::VarintOverflow)?;
        if field == 0 {
            return Err(OnnxWireError::VarintOverflow);
        }
        Ok(Some((field, (tag & 0x07) as u8)))
    }

    pub fn skip_value(&mut self, wire_type: u8) -> Result<(), OnnxWireError> {
        match wire_type {
            0 => self.read_varint().map(|_| ()),
            1 => self.read_fixed64().map(|_| ()),
            2 => self.read_bytes().map(|_| ()),
            5 => self.read_fixed32().map(|_| ()),
            other => Err(OnnxWireError::UnsupportedWireType(other)),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct ModelWireView<'a> {
    pub ir_version: i64,
    pub opset_version: i64,
    pub graph_bytes: Option<&'a [u8]>,
}

impl<'a> ModelWireView<'a> {
    pub fn decode(bytes: &'a [u8], limits: OnnxWireLimits) -> Result<Self, OnnxWireError> {
        if bytes.len() > limits.max_bytes {
            return Err(OnnxWireError::SizeLimitExceeded);
        }
        let mut cur = ProtoCursor::new(bytes, limits.max_fields);
        let (mut ir_version, mut opset_version, mut graph_bytes) = (0i64, 0i64, None);
        while let Some((field, wt)) = cur.next_tag()? {
            match (field, wt) {
                (1, 0) => ir_version = cur.read_varint()? as i64,
                (7, 2) => graph_bytes = Some(cur.read_bytes()?),
                (8, 2) => {
                    let mut sc = ProtoCursor::new(cur.read_bytes()?, cur.remaining_fields());
                    let (mut domain, mut ver) = ("", 0i64);
                    while let Some((sf, sw)) = sc.next_tag()? {
                        match (sf, sw) {
                            (1, 2) => domain = sc.read_str()?,
                            (2, 0) => ver = sc.read_varint()? as i64,
                            _ => sc.skip_value(sw)?,
                        }
                    }
                    if domain.is_empty() || domain == "ai.onnx" {
                        opset_version = ver;
                    }
                }
                _ => cur.skip_value(wt)?,
            }
        }
        Ok(Self {
            ir_version,
            opset_version,
            graph_bytes,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DimWire<'a> {
    Static(i64),
    DynamicParam(&'a str),
    UnknownEmpty,
}

#[derive(Clone, Copy, Debug)]
pub enum GraphItemWire<'a> {
    Name(&'a str),
    Node(&'a [u8]),
    Initializer(&'a [u8]),
    Input(&'a [u8]),
    Output(&'a [u8]),
    ValueInfo(&'a [u8]),
}

pub struct GraphWireIter<'a> {
    cur: ProtoCursor<'a>,
}

impl<'a> GraphWireIter<'a> {
    pub fn new(graph_bytes: &'a [u8], field_budget: u64) -> Self {
        Self {
            cur: ProtoCursor::new(graph_bytes, field_budget),
        }
    }
}

impl<'a> Iterator for GraphWireIter<'a> {
    type Item = Result<GraphItemWire<'a>, OnnxWireError>;

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            match self.cur.next_tag() {
                Err(e) => return Some(Err(e)),
                Ok(None) => return None,
                Ok(Some((field, wt))) => match (field, wt) {
                    (1, 2) => return Some(self.cur.read_bytes().map(GraphItemWire::Node)),
                    (2, 2) => return Some(self.cur.read_str().map(GraphItemWire::Name)),
                    (5, 2) => return Some(self.cur.read_bytes().map(GraphItemWire::Initializer)),
                    (11, 2) => return Some(self.cur.read_bytes().map(GraphItemWire::Input)),
                    (12, 2) => return Some(self.cur.read_bytes().map(GraphItemWire::Output)),
                    (13, 2) => return Some(self.cur.read_bytes().map(GraphItemWire::ValueInfo)),
                    _ => {
                        if let Err(e) = self.cur.skip_value(wt) {
                            return Some(Err(e));
                        }
                    }
                },
            }
        }
    }
}

pub fn decode_value_info_header(
    raw: &[u8],
) -> Result<(&str, i32, Option<&[u8]>), OnnxWireError> {
    let mut cur = ProtoCursor::new(raw, 256);
    let (mut name, mut elem_type, mut shape_bytes) = ("", 0i32, None);
    while let Some((field, wt)) = cur.next_tag()? {
        match (field, wt) {
            (1, 2) => name = cur.read_str()?,
            (2, 2) => {
                let mut tc = ProtoCursor::new(cur.read_bytes()?, 128);
                while let Some((tf, tw)) = tc.next_tag()? {
                    if (tf, tw) == (1, 2) {
                        let mut tt = ProtoCursor::new(tc.read_bytes()?, 128);
                        while let Some((ef, ew)) = tt.next_tag()? {
                            match (ef, ew) {
                                (1, 0) => elem_type = tt.read_varint()? as i32,
                                (2, 2) => shape_bytes = Some(tt.read_bytes()?),
                                _ => tt.skip_value(ew)?,
                            }
                        }
                    } else {
                        tc.skip_value(tw)?;
                    }
                }
            }
            _ => cur.skip_value(wt)?,
        }
    }
    Ok((name, elem_type, shape_bytes))
}

pub fn for_each_shape_dim<'a>(
    shape_bytes: &'a [u8],
    mut visit: impl FnMut(DimWire<'a>) -> Result<(), OnnxWireError>,
) -> Result<(), OnnxWireError> {
    let mut cur = ProtoCursor::new(shape_bytes, 256);
    while let Some((field, wt)) = cur.next_tag()? {
        if (field, wt) == (1, 2) {
            let mut dc = ProtoCursor::new(cur.read_bytes()?, 32);
            let mut dim = DimWire::UnknownEmpty;
            while let Some((df, dw)) = dc.next_tag()? {
                match (df, dw) {
                    (1, 0) => dim = DimWire::Static(dc.read_varint()? as i64),
                    (2, 2) => dim = DimWire::DynamicParam(dc.read_str()?),
                    _ => dc.skip_value(dw)?,
                }
            }
            visit(dim)?;
        } else {
            cur.skip_value(wt)?;
        }
    }
    Ok(())
}

#[derive(Clone, Copy, Debug)]
pub enum AttrEventWire<'a> {
    Int(&'a str, i64),
    Float(&'a str, f32),
    IntElem(&'a str, i64),
    Subgraph,
}

pub fn scan_attr_wire<'a>(
    raw: &'a [u8],
    mut visit: impl FnMut(AttrEventWire<'a>),
) -> Result<(), OnnxWireError> {
    let mut nc = ProtoCursor::new(raw, 256);
    let mut name = "";
    while let Some((field, wt)) = nc.next_tag()? {
        if (field, wt) == (1, 2) {
            name = nc.read_str()?;
        } else {
            nc.skip_value(wt)?;
        }
    }
    let mut cur = ProtoCursor::new(raw, 512);
    while let Some((field, wt)) = cur.next_tag()? {
        match (field, wt) {
            (2, 5) => visit(AttrEventWire::Float(name, f32::from_bits(cur.read_fixed32()?))),
            (3, 0) => visit(AttrEventWire::Int(name, cur.read_varint()? as i64)),
            (6, 2) | (10, 2) => {
                visit(AttrEventWire::Subgraph);
                cur.skip_value(wt)?;
            }
            (8, 0) => visit(AttrEventWire::IntElem(name, cur.read_varint()? as i64)),
            (8, 2) => {
                let mut pc = ProtoCursor::new(cur.read_bytes()?, 512);
                while !pc.is_eof() {
                    visit(AttrEventWire::IntElem(name, pc.read_varint()? as i64));
                }
            }
            _ => cur.skip_value(wt)?,
        }
    }
    Ok(())
}

#[derive(Clone, Copy, Debug)]
pub enum TensorFieldWire<'a> {
    Dim(i64),
    DataType(i32),
    DataLocation(i32),
    Name(&'a str),
    RawData(&'a [u8]),
    FloatElem(f32),
    Int64Elem(i64),
}

pub fn scan_tensor_wire<'a>(
    raw: &'a [u8],
    mut visit: impl FnMut(TensorFieldWire<'a>),
) -> Result<(), OnnxWireError> {
    let mut cur = ProtoCursor::new(raw, 65_536);
    while let Some((field, wt)) = cur.next_tag()? {
        match (field, wt) {
            (1, 0) => visit(TensorFieldWire::Dim(cur.read_varint()? as i64)),
            (1, 2) => {
                let mut pc = ProtoCursor::new(cur.read_bytes()?, 4096);
                while !pc.is_eof() {
                    visit(TensorFieldWire::Dim(pc.read_varint()? as i64));
                }
            }
            (2, 0) => visit(TensorFieldWire::DataType(cur.read_varint()? as i32)),
            (4, 5) => visit(TensorFieldWire::FloatElem(f32::from_bits(cur.read_fixed32()?))),
            (4, 2) => {
                let mut pc = ProtoCursor::new(cur.read_bytes()?, 65_536);
                while !pc.is_eof() {
                    visit(TensorFieldWire::FloatElem(f32::from_bits(pc.read_fixed32()?)));
                }
            }
            (7, 0) => visit(TensorFieldWire::Int64Elem(cur.read_varint()? as i64)),
            (7, 2) => {
                let mut pc = ProtoCursor::new(cur.read_bytes()?, 65_536);
                while !pc.is_eof() {
                    visit(TensorFieldWire::Int64Elem(pc.read_varint()? as i64));
                }
            }
            (8, 2) => visit(TensorFieldWire::Name(cur.read_str()?)),
            (9, 2) => visit(TensorFieldWire::RawData(cur.read_bytes()?)),
            (13, 0) => visit(TensorFieldWire::DataLocation(cur.read_varint()? as i32)),
            _ => cur.skip_value(wt)?,
        }
    }
    Ok(())
}
