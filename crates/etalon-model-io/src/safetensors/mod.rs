// Copyright (c) 2026-2027 Timothy Charles Holborn — CC BY-NC-ND 4.0.
#![forbid(unsafe_code)]

pub mod reader;
pub mod writer;

pub use reader::{LeasedSafeTensors, MultiShardSafeTensors, SafeTensorsIndex, SafeTensorsView};
pub use writer::{SafeTensorInput, SafeTensorsAlignment, SafeTensorsWriter};

pub const MAX_SAFETENSORS_HEADER_BYTES: usize = 64 * 1024 * 1024;
pub const SAFETENSORS_DATA_ALIGNMENT: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SafeDtype {
    Bool,
    U8,
    I8,
    F8E4M3,
    F8E5M2,
    U16,
    I16,
    F16,
    BF16,
    U32,
    I32,
    F32,
    U64,
    I64,
    F64,
}

impl SafeDtype {
    pub fn from_tag(tag: &str) -> Result<Self, SafeTensorsError> {
        match tag {
            "BOOL" => Ok(Self::Bool),
            "U8" => Ok(Self::U8),
            "I8" => Ok(Self::I8),
            "F8_E4M3" => Ok(Self::F8E4M3),
            "F8_E5M2" => Ok(Self::F8E5M2),
            "U16" => Ok(Self::U16),
            "I16" => Ok(Self::I16),
            "F16" => Ok(Self::F16),
            "BF16" => Ok(Self::BF16),
            "U32" => Ok(Self::U32),
            "I32" => Ok(Self::I32),
            "F32" => Ok(Self::F32),
            "U64" => Ok(Self::U64),
            "I64" => Ok(Self::I64),
            "F64" => Ok(Self::F64),
            _ => Err(SafeTensorsError::UnsupportedDtype),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Bool => "BOOL",
            Self::U8 => "U8",
            Self::I8 => "I8",
            Self::F8E4M3 => "F8_E4M3",
            Self::F8E5M2 => "F8_E5M2",
            Self::U16 => "U16",
            Self::I16 => "I16",
            Self::F16 => "F16",
            Self::BF16 => "BF16",
            Self::U32 => "U32",
            Self::I32 => "I32",
            Self::F32 => "F32",
            Self::U64 => "U64",
            Self::I64 => "I64",
            Self::F64 => "F64",
        }
    }

    pub const fn element_bytes(self) -> usize {
        match self {
            Self::Bool | Self::U8 | Self::I8 | Self::F8E4M3 | Self::F8E5M2 => 1,
            Self::U16 | Self::I16 | Self::F16 | Self::BF16 => 2,
            Self::U32 | Self::I32 | Self::F32 => 4,
            Self::U64 | Self::I64 | Self::F64 => 8,
        }
    }

    pub fn checked_byte_len(self, shape: &[usize]) -> Result<usize, SafeTensorsError> {
        let mut elems = 1usize;
        for &dim in shape {
            elems = elems
                .checked_mul(dim)
                .ok_or(SafeTensorsError::ArithmeticOverflow)?;
        }
        elems
            .checked_mul(self.element_bytes())
            .ok_or(SafeTensorsError::ArithmeticOverflow)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SafeTensorMeta {
    pub dtype: SafeDtype,
    pub shape: Vec<usize>,
    pub data_offsets: [usize; 2],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SafeTensorView<'a> {
    pub name: &'a str,
    pub dtype: SafeDtype,
    pub shape: &'a [usize],
    pub data_offsets: [usize; 2],
    pub data: &'a [u8],
}

#[derive(Debug)]
pub enum SafeTensorsError {
    PickleFormatRejected,
    TruncatedBuffer,
    EmptyHeader,
    HeaderTooLarge { header_bytes: u64, max_bytes: usize },
    InvalidUtf8Header,
    MalformedJson { offset: usize },
    DuplicateKey,
    UnsupportedDtype,
    MissingTensorField,
    ArithmeticOverflow,
    InvalidOffsets,
    ByteLengthMismatch { expected: usize, actual: usize },
    OutOfBounds { end: usize, data_len: usize },
    OverlappingTensors,
    InvalidDataGap,
    UnsafeShardPath,
    MissingShard,
    Lease(crate::lease::LeaseError),
    Io(std::io::Error),
}

impl std::fmt::Display for SafeTensorsError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "safetensors codec error: {:?}", self)
    }
}
impl std::error::Error for SafeTensorsError {}

pub(crate) fn reject_pickle_or_zip_magic(bytes: &[u8]) -> Result<(), SafeTensorsError> {
    if bytes.len() >= 2 && bytes[0] == 0x80 && (2..=5).contains(&bytes[1]) {
        return Err(SafeTensorsError::PickleFormatRejected);
    }
    if bytes.starts_with(b"PK\x03\x04") {
        return Err(SafeTensorsError::PickleFormatRejected);
    }
    Ok(())
}

pub(crate) fn validate_safe_shard_filename(name: &str) -> Result<(), SafeTensorsError> {
    if name.is_empty()
        || name.contains("..")
        || name.contains('/')
        || name.contains('\\')
        || name.contains(':')
        || name.as_bytes().contains(&0)
    {
        return Err(SafeTensorsError::UnsafeShardPath);
    }
    Ok(())
}

pub(crate) fn validate_offsets_and_gaps(
    tensors: &std::collections::BTreeMap<String, SafeTensorMeta>,
    data_buf: &[u8],
) -> Result<(), SafeTensorsError> {
    let mut intervals = Vec::with_capacity(tensors.len());
    for meta in tensors.values() {
        let [begin, end] = meta.data_offsets;
        if begin > end {
            return Err(SafeTensorsError::InvalidOffsets);
        }
        if end > data_buf.len() {
            return Err(SafeTensorsError::OutOfBounds {
                end,
                data_len: data_buf.len(),
            });
        }
        let expected = meta.dtype.checked_byte_len(&meta.shape)?;
        if end - begin != expected {
            return Err(SafeTensorsError::ByteLengthMismatch {
                expected,
                actual: end - begin,
            });
        }
        if expected > 0 {
            intervals.push((begin, end));
        }
    }
    intervals.sort_unstable();
    let mut cursor = 0usize;
    for (begin, end) in intervals {
        if begin < cursor {
            return Err(SafeTensorsError::OverlappingTensors);
        }
        if begin - cursor >= SAFETENSORS_DATA_ALIGNMENT
            || data_buf[cursor..begin].iter().any(|&b| b != 0)
        {
            return Err(SafeTensorsError::InvalidDataGap);
        }
        cursor = end;
    }
    if data_buf.len() - cursor >= SAFETENSORS_DATA_ALIGNMENT
        || data_buf[cursor..].iter().any(|&b| b != 0)
    {
        return Err(SafeTensorsError::InvalidDataGap);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lease::{LeaseLimits, ModelLease};
    use sha2::{Digest, Sha256};
    use std::{collections::BTreeMap, sync::atomic::AtomicBool, sync::Arc};

    #[test]
    fn rejects_over_64mib_header_pickle_overlap_and_overflow_fail_closed() {
        let over_cap = ((MAX_SAFETENSORS_HEADER_BYTES as u64) + 1).to_le_bytes();
        assert!(matches!(
            SafeTensorsView::from_bytes(&over_cap),
            Err(SafeTensorsError::HeaderTooLarge { .. })
        ));
        assert!(matches!(
            SafeTensorsView::from_bytes(&u64::MAX.to_le_bytes()),
            Err(SafeTensorsError::HeaderTooLarge { .. })
        ));
        assert!(matches!(
            SafeTensorsView::from_bytes(&[0x80, 0x04, 0x95, 0, 0, 0, 0, 0, 0]),
            Err(SafeTensorsError::PickleFormatRejected)
        ));
        assert!(matches!(
            SafeTensorsView::from_bytes(b"PK\x03\x04\x14\x00\x00\x00"),
            Err(SafeTensorsError::PickleFormatRejected)
        ));

        let overlap_json = br#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"b":{"dtype":"F32","shape":[2],"data_offsets":[4,12]}}"#;
        let mut raw = Vec::new();
        raw.extend_from_slice(&(overlap_json.len() as u64).to_le_bytes());
        raw.extend_from_slice(overlap_json);
        raw.extend_from_slice(&[0u8; 12]);
        assert!(matches!(
            SafeTensorsView::from_bytes(&raw),
            Err(SafeTensorsError::OverlappingTensors)
        ));

        let overflow_json =
            br#"{"a":{"dtype":"F32","shape":[4294967296,4294967296,4],"data_offsets":[0,4]}}"#;
        let mut raw_ovf = Vec::new();
        raw_ovf.extend_from_slice(&(overflow_json.len() as u64).to_le_bytes());
        raw_ovf.extend_from_slice(overflow_json);
        raw_ovf.extend_from_slice(&[0u8; 4]);
        assert!(matches!(
            SafeTensorsView::from_bytes(&raw_ovf),
            Err(SafeTensorsError::ArithmeticOverflow)
        ));
        let gap_json = br#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
        let mut raw_gap = Vec::new();
        raw_gap.extend_from_slice(&(gap_json.len() as u64).to_le_bytes());
        raw_gap.extend_from_slice(gap_json);
        raw_gap.extend_from_slice(&[0, 0, 0, 0, 0xAA]);
        assert!(matches!(
            SafeTensorsView::from_bytes(&raw_gap),
            Err(SafeTensorsError::InvalidDataGap)
        ));

        let traversal_idx = br#"{"weight_map":{"w":"../escape.safetensors"}}"#;
        assert!(matches!(
            SafeTensorsIndex::parse_json(traversal_idx),
            Err(SafeTensorsError::UnsafeShardPath)
        ));
    }

    #[test]
    fn writer_64b_aligned_and_multishard_lease_roundtrip() {
        let mut w1 = SafeTensorsWriter::new(SafeTensorsAlignment::Aligned64PerTensor);
        w1.insert_metadata("format", "pt-free-qualia");
        let mut t0_bytes = Vec::new();
        for v in [1.0f32, -2.5, 3.25] {
            t0_bytes.extend_from_slice(&v.to_le_bytes());
        }
        w1.add_tensor("blk.0.norm", SafeDtype::F32, vec![3], &t0_bytes)
            .unwrap();
        w1.add_tensor("blk.0.q", SafeDtype::BF16, vec![2, 4], &[0x3Cu8; 16])
            .unwrap();
        let shard1_bytes = w1.to_bytes().unwrap();

        let view = SafeTensorsView::from_bytes(&shard1_bytes).unwrap();
        assert_eq!(view.data_section_offset() % 64, 0);
        assert_eq!(view.metadata().get("format").unwrap(), "pt-free-qualia");
        let q = view.tensor("blk.0.q").unwrap();
        assert_eq!((view.data_section_offset() + q.data_offsets[0]) % 64, 0);
        assert_eq!(q.data, &[0x3Cu8; 16]);

        #[cfg(any(windows, unix))]
        {
            let dir = tempfile::tempdir().unwrap();
            let p1 = dir.path().join("model-00001-of-00002.safetensors");
            let p2 = dir.path().join("model-00002-of-00002.safetensors");
            let mut w2 = SafeTensorsWriter::new(SafeTensorsAlignment::Contiguous64Header);
            w2.add_tensor("blk.1.v", SafeDtype::F16, vec![4], &[7u8; 8])
                .unwrap();
            let shard2_bytes = w2.to_bytes().unwrap();
            std::fs::write(&p1, &shard1_bytes).unwrap();
            std::fs::write(&p2, &shard2_bytes).unwrap();

            let index_json = br#"{"metadata":{"total_size":200},"weight_map":{"blk.0.norm":"model-00001-of-00002.safetensors","blk.0.q":"model-00001-of-00002.safetensors","blk.1.v":"model-00002-of-00002.safetensors"}}"#;
            let idx = SafeTensorsIndex::parse_json(index_json).unwrap();
            let lim = LeaseLimits {
                max_source_bytes: 1 << 20,
                max_mapped_bytes: 1 << 20,
                max_total_bytes: 1 << 21,
            };
            let cancel = AtomicBool::new(false);
            let mut leases = BTreeMap::new();
            leases.insert(
                "model-00001-of-00002.safetensors".into(),
                Arc::new(
                    ModelLease::open(&p1, Sha256::digest(&shard1_bytes).into(), lim, &cancel)
                        .unwrap(),
                ),
            );
            leases.insert(
                "model-00002-of-00002.safetensors".into(),
                Arc::new(
                    ModelLease::open(&p2, Sha256::digest(&shard2_bytes).into(), lim, &cancel)
                        .unwrap(),
                ),
            );
            let multi = MultiShardSafeTensors::from_leases(idx, leases).unwrap();
            assert_eq!(multi.tensor("blk.0.norm").unwrap().data, t0_bytes);
            assert_eq!(multi.tensor("blk.1.v").unwrap().data, &[7u8; 8]);
        }
    }
}
