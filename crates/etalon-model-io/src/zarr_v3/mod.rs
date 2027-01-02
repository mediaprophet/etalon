// Copyright (c) 2026-2027 Timothy Charles Holborn — CC BY-NC-ND 4.0.
#![forbid(unsafe_code)]

pub mod bitshuffle_lz4;
pub mod shard_index;

pub use bitshuffle_lz4::{
    bitshuffle_lz4_decode, bitshuffle_lz4_encode, bitshuffle_transpose, bitshuffle_untranspose,
    byteshuffle_decode, byteshuffle_encode, byteshuffle_lz4_decode, byteshuffle_lz4_encode,
    lz4_compress_block, lz4_decompress_block,
};
pub use shard_index::{crc32c, ShardChunkEntry, ShardFooterIndex, ZarrShardBuilder};

use crate::lease::ModelLease;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ZarrDataType {
    Uint8,
    Int16,
    Uint16,
    Float16,
    BFloat16,
    Int32,
    Float32,
    Float64,
}

impl ZarrDataType {
    pub fn from_tag(tag: &str) -> Result<Self, ZarrV3Error> {
        match tag {
            "uint8" => Ok(Self::Uint8),
            "int16" => Ok(Self::Int16),
            "uint16" => Ok(Self::Uint16),
            "float16" => Ok(Self::Float16),
            "bfloat16" => Ok(Self::BFloat16),
            "int32" => Ok(Self::Int32),
            "float32" => Ok(Self::Float32),
            "float64" => Ok(Self::Float64),
            _ => Err(ZarrV3Error::UnsupportedDataType),
        }
    }

    pub const fn element_bytes(self) -> usize {
        match self {
            Self::Uint8 => 1,
            Self::Int16 | Self::Uint16 | Self::Float16 | Self::BFloat16 => 2,
            Self::Int32 | Self::Float32 => 4,
            Self::Float64 => 8,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ZarrInnerCodec {
    BytesRaw,
    Lz4Raw,
    BitshuffleLz4,
    ByteshuffleLz4,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ZarrV3ArrayMeta {
    pub shape: Vec<usize>,
    pub shard_shape: Vec<usize>,
    pub inner_chunk_shape: Vec<usize>,
    pub data_type: ZarrDataType,
    pub inner_codec: ZarrInnerCodec,
    pub has_index_crc32c: bool,
    pub fill_value_le: [u8; 8],
}

impl ZarrV3ArrayMeta {
    pub fn inner_chunk_byte_len(&self) -> Result<usize, ZarrV3Error> {
        let mut elems = 1usize;
        for &d in &self.inner_chunk_shape {
            elems = elems.checked_mul(d).ok_or(ZarrV3Error::ArithmeticOverflow)?;
        }
        elems
            .checked_mul(self.data_type.element_bytes())
            .ok_or(ZarrV3Error::ArithmeticOverflow)
    }

    pub fn parse_zarr_json(bytes: &[u8]) -> Result<Self, ZarrV3Error> {
        let text = std::str::from_utf8(bytes).map_err(|_| ZarrV3Error::MalformedZarrJson)?;
        if !find_json_int(text, "\"zarr_format\"").is_some_and(|v| v == 3) {
            return Err(ZarrV3Error::UnsupportedZarrFormat);
        }
        if !find_json_str(text, "\"node_type\"").is_some_and(|s| s == "array") {
            return Err(ZarrV3Error::UnsupportedZarrFormat);
        }
        let shape =
            find_json_usize_array(text, "\"shape\"").ok_or(ZarrV3Error::MalformedZarrJson)?;
        if !(3..=4).contains(&shape.len()) || shape.contains(&0) {
            return Err(ZarrV3Error::InvalidRank);
        }
        let dt_str =
            find_json_str(text, "\"data_type\"").ok_or(ZarrV3Error::MalformedZarrJson)?;
        let data_type = ZarrDataType::from_tag(dt_str)?;

        let cg_pos = text
            .find("\"chunk_grid\"")
            .ok_or(ZarrV3Error::MalformedZarrJson)?;
        let shard_shape = find_json_usize_array(&text[cg_pos..], "\"chunk_shape\"")
            .ok_or(ZarrV3Error::MalformedZarrJson)?;

        let codecs_pos = text
            .find("\"codecs\"")
            .ok_or(ZarrV3Error::MalformedZarrJson)?;
        let codecs_tail = &text[codecs_pos..];
        let inner_chunk_shape = if let Some(sh_pos) = codecs_tail.find("\"sharding_indexed\"") {
            find_json_usize_array(&codecs_tail[sh_pos..], "\"chunk_shape\"")
                .ok_or(ZarrV3Error::MalformedZarrJson)?
        } else {
            shard_shape.clone()
        };
        let _ = ShardFooterIndex::compute_grid_shape(&shard_shape, &inner_chunk_shape)?;

        let has_index_crc32c = codecs_tail.contains("\"crc32c\"");
        let inner_codec = if codecs_tail.contains("\"bitshuffle_lz4\"")
            || (codecs_tail.contains("\"bitshuffle\"") && codecs_tail.contains("\"lz4\""))
        {
            ZarrInnerCodec::BitshuffleLz4
        } else if codecs_tail.contains("\"byteshuffle_lz4\"") {
            ZarrInnerCodec::ByteshuffleLz4
        } else if codecs_tail.contains("\"lz4\"") {
            ZarrInnerCodec::Lz4Raw
        } else {
            ZarrInnerCodec::BytesRaw
        };

        Ok(Self {
            shape,
            shard_shape,
            inner_chunk_shape,
            data_type,
            inner_codec,
            has_index_crc32c,
            fill_value_le: [0u8; 8],
        })
    }
}

#[derive(Debug)]
pub struct ZarrV3ShardStreamer<'a> {
    meta: ZarrV3ArrayMeta,
    shard_bytes: &'a [u8],
    footer: ShardFooterIndex,
}

impl<'a> ZarrV3ShardStreamer<'a> {
    pub fn open_bytes(meta: ZarrV3ArrayMeta, shard_bytes: &'a [u8]) -> Result<Self, ZarrV3Error> {
        let footer = ShardFooterIndex::parse(
            shard_bytes,
            &meta.shard_shape,
            &meta.inner_chunk_shape,
            meta.has_index_crc32c,
        )?;
        Ok(Self {
            meta,
            shard_bytes,
            footer,
        })
    }

    pub fn open_lease(meta: ZarrV3ArrayMeta, lease: &'a ModelLease) -> Result<Self, ZarrV3Error> {
        Self::open_bytes(meta, lease.bytes())
    }

    pub fn footer(&self) -> &ShardFooterIndex {
        &self.footer
    }

    pub fn decode_brick(&self, chunk_coords: &[usize]) -> Result<Vec<u8>, ZarrV3Error> {
        let brick_bytes = self.meta.inner_chunk_byte_len()?;
        let elem_bytes = self.meta.data_type.element_bytes();
        let Some(encoded) = self.footer.slice_chunk(self.shard_bytes, chunk_coords)? else {
            let mut filled = vec![0u8; brick_bytes];
            for slot in filled.chunks_exact_mut(elem_bytes) {
                slot.copy_from_slice(&self.meta.fill_value_le[..elem_bytes]);
            }
            return Ok(filled);
        };
        match self.meta.inner_codec {
            ZarrInnerCodec::BytesRaw => {
                if encoded.len() != brick_bytes {
                    return Err(ZarrV3Error::InvalidChunkRange);
                }
                Ok(encoded.to_vec())
            }
            ZarrInnerCodec::Lz4Raw => lz4_decompress_block(encoded, brick_bytes),
            ZarrInnerCodec::BitshuffleLz4 => {
                bitshuffle_lz4_decode(encoded, brick_bytes, elem_bytes)
            }
            ZarrInnerCodec::ByteshuffleLz4 => {
                byteshuffle_lz4_decode(encoded, brick_bytes, elem_bytes)
            }
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum ZarrV3Error {
    MalformedZarrJson,
    UnsupportedZarrFormat,
    UnsupportedDataType,
    InvalidRank,
    InvalidShardGeometry,
    InvalidCodecConfig,
    TruncatedShard,
    InvalidChunkRange,
    ChunkCoordOutOfBounds,
    IndexCrc32cMismatch { expected: u32, actual: u32 },
    CorruptLz4Block,
    ArithmeticOverflow,
}

impl std::fmt::Display for ZarrV3Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Zarr v3 streamer error: {:?}", self)
    }
}
impl std::error::Error for ZarrV3Error {}

fn find_json_str<'a>(text: &'a str, key: &str) -> Option<&'a str> {
    let tail = &text[text.find(key)? + key.len()..];
    let colon = &tail[tail.find(':')? + 1..];
    let q1 = colon.find('"')? + 1;
    let rest = &colon[q1..];
    let q2 = rest.find('"')?;
    Some(&rest[..q2])
}

fn find_json_int(text: &str, key: &str) -> Option<u64> {
    let tail = &text[text.find(key)? + key.len()..];
    let colon = tail[tail.find(':')? + 1..].trim_start();
    let end = colon
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(colon.len());
    colon[..end].parse().ok()
}

fn find_json_usize_array(text: &str, key: &str) -> Option<Vec<usize>> {
    let tail = &text[text.find(key)? + key.len()..];
    let open = tail.find('[')? + 1;
    let inner = &tail[open..];
    let close = inner.find(']')?;
    let body = inner[..close].trim();
    if body.is_empty() {
        return Some(Vec::new());
    }
    body.split(',')
        .map(|tok| tok.trim().parse::<usize>().ok())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf_writer::f32_to_f16_bits;

    #[test]
    fn zarr_v3_sharded_bitshuffle_lz4_roundtrips_3d_fp16_and_fp32_bricks_losslessly() {
        let zarr_json_fp16 = br#"{
            "zarr_format": 3,
            "node_type": "array",
            "shape": [32, 32, 32],
            "data_type": "float16",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [32, 32, 32]}},
            "codecs": [{
                "name": "sharding_indexed",
                "configuration": {
                    "chunk_shape": [16, 16, 16],
                    "codecs": [{"name": "bitshuffle_lz4"}],
                    "index_codecs": [{"name": "bytes"}, {"name": "crc32c"}]
                }
            }]
        }"#;
        let meta16 = ZarrV3ArrayMeta::parse_zarr_json(zarr_json_fp16).unwrap();
        assert_eq!(meta16.inner_codec, ZarrInnerCodec::BitshuffleLz4);
        assert!(meta16.has_index_crc32c);

        // Smooth 3D DICOM/scientific FP16 brick (16x16x16 = 4096 voxels = 8192 bytes).
        let mut brick_fp16 = Vec::with_capacity(16 * 16 * 16 * 2);
        for z in 0..16 {
            for y in 0..16 {
                for x in 0..16 {
                    let v = 0.25f32 + ((z + y + x) as f32) * 0.0005;
                    brick_fp16.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes());
                }
            }
        }
        let encoded_fp16 = bitshuffle_lz4_encode(&brick_fp16, 2).unwrap();
        assert!(
            encoded_fp16.len() < brick_fp16.len() / 2,
            "bitshuffle+lz4 must compress smooth FP16 brick >2x ({} vs {})",
            encoded_fp16.len(),
            brick_fp16.len()
        );

        let mut builder = ZarrShardBuilder::new(&[32, 32, 32], &[16, 16, 16], true).unwrap();
        builder.put_encoded_chunk(&[0, 1, 1], &encoded_fp16).unwrap();
        let mut shard_bytes = builder.finish();

        let streamer = ZarrV3ShardStreamer::open_bytes(meta16.clone(), &shard_bytes).unwrap();
        assert_eq!(streamer.decode_brick(&[0, 1, 1]).unwrap(), brick_fp16);
        // Unpopulated sparse chunk materializes fill_value zeros.
        assert_eq!(streamer.decode_brick(&[0, 0, 0]).unwrap(), vec![0u8; 8192]);

        // Flip 1 bit in CRC32C footer -> fail closed.
        *shard_bytes.last_mut().unwrap() ^= 0x01;
        assert!(matches!(
            ZarrV3ShardStreamer::open_bytes(meta16, &shard_bytes),
            Err(ZarrV3Error::IndexCrc32cMismatch { .. })
        ));

        // 3D FP32 brick with odd tail length (515 floats = 2060 bytes, 515 % 8 == 3).
        let mut brick_fp32 = Vec::with_capacity(515 * 4);
        for i in 0..515 {
            brick_fp32.extend_from_slice(&(1000.0f32 + (i as f32) * 0.015625).to_le_bytes());
        }
        let enc32 = bitshuffle_lz4_encode(&brick_fp32, 4).unwrap();
        let dec32 = bitshuffle_lz4_decode(&enc32, brick_fp32.len(), 4).unwrap();
        assert_eq!(dec32, brick_fp32);

        // 4D [2, 8, 8, 8] FP32 spacetime shard with byteshuffle_lz4.
        let zarr_4d = br#"{
            "zarr_format": 3,
            "node_type": "array",
            "shape": [2, 8, 8, 8],
            "data_type": "float32",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2, 8, 8, 8]}},
            "codecs": [{
                "name": "sharding_indexed",
                "configuration": {
                    "chunk_shape": [1, 4, 4, 4],
                    "codecs": [{"name": "byteshuffle_lz4"}],
                    "index_codecs": [{"name": "crc32c"}]
                }
            }]
        }"#;
        let meta4d = ZarrV3ArrayMeta::parse_zarr_json(zarr_4d).unwrap();
        let brick4d: Vec<u8> = (0..64u32)
            .flat_map(|i| ((i as f32) * 0.5 - 4.0).to_le_bytes())
            .collect();
        let enc4d = byteshuffle_lz4_encode(&brick4d, 4).unwrap();
        let mut b4 = ZarrShardBuilder::new(&[2, 8, 8, 8], &[1, 4, 4, 4], true).unwrap();
        b4.put_encoded_chunk(&[1, 1, 0, 1], &enc4d).unwrap();
        let shard4d = b4.finish();
        let s4 = ZarrV3ShardStreamer::open_bytes(meta4d, &shard4d).unwrap();
        assert_eq!(s4.decode_brick(&[1, 1, 0, 1]).unwrap(), brick4d);
    }
}
