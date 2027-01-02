// Copyright (c) 2026-2027 Timothy Charles Holborn — CC BY-NC-ND 4.0.

use super::ZarrV3Error;

pub fn crc32c(bytes: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0x82F6_3B78 & mask);
        }
    }
    !crc
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShardChunkEntry {
    pub offset: u64,
    pub nbytes: u64,
}

impl ShardChunkEntry {
    pub const EMPTY: Self = Self {
        offset: u64::MAX,
        nbytes: u64::MAX,
    };

    pub const fn is_empty(self) -> bool {
        self.offset == u64::MAX && self.nbytes == u64::MAX
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShardFooterIndex {
    grid_shape: Vec<usize>,
    entries: Vec<ShardChunkEntry>,
    index_start: usize,
}

impl ShardFooterIndex {
    pub fn compute_grid_shape(
        shard_shape: &[usize],
        inner_chunk_shape: &[usize],
    ) -> Result<(Vec<usize>, usize), ZarrV3Error> {
        if !(3..=4).contains(&shard_shape.len()) || shard_shape.len() != inner_chunk_shape.len() {
            return Err(ZarrV3Error::InvalidRank);
        }
        let mut grid = Vec::with_capacity(shard_shape.len());
        let mut total = 1usize;
        for (&s, &c) in shard_shape.iter().zip(inner_chunk_shape.iter()) {
            if s == 0 || c == 0 || s % c != 0 {
                return Err(ZarrV3Error::InvalidShardGeometry);
            }
            let q = s / c;
            grid.push(q);
            total = total.checked_mul(q).ok_or(ZarrV3Error::ArithmeticOverflow)?;
        }
        Ok((grid, total))
    }

    pub fn parse(
        shard_bytes: &[u8],
        shard_shape: &[usize],
        inner_chunk_shape: &[usize],
        has_crc32c: bool,
    ) -> Result<Self, ZarrV3Error> {
        let (grid_shape, total_chunks) =
            Self::compute_grid_shape(shard_shape, inner_chunk_shape)?;
        let table_bytes = total_chunks
            .checked_mul(16)
            .ok_or(ZarrV3Error::ArithmeticOverflow)?;
        let footer_bytes = table_bytes
            .checked_add(if has_crc32c { 4 } else { 0 })
            .ok_or(ZarrV3Error::ArithmeticOverflow)?;
        if shard_bytes.len() < footer_bytes {
            return Err(ZarrV3Error::TruncatedShard);
        }
        let index_start = shard_bytes.len() - footer_bytes;
        let table_slice = &shard_bytes[index_start..index_start + table_bytes];
        if has_crc32c {
            let expected_crc = u32::from_le_bytes(
                shard_bytes[index_start + table_bytes..].try_into().unwrap(),
            );
            let actual_crc = crc32c(table_slice);
            if actual_crc != expected_crc {
                return Err(ZarrV3Error::IndexCrc32cMismatch {
                    expected: expected_crc,
                    actual: actual_crc,
                });
            }
        }

        let mut entries = Vec::with_capacity(total_chunks);
        for rec in table_slice.chunks_exact(16) {
            let offset = u64::from_le_bytes(rec[0..8].try_into().unwrap());
            let nbytes = u64::from_le_bytes(rec[8..16].try_into().unwrap());
            let entry = ShardChunkEntry { offset, nbytes };
            if !entry.is_empty() {
                if offset == u64::MAX || nbytes == u64::MAX {
                    return Err(ZarrV3Error::InvalidChunkRange);
                }
                let end = offset
                    .checked_add(nbytes)
                    .ok_or(ZarrV3Error::ArithmeticOverflow)?;
                if end > index_start as u64 {
                    return Err(ZarrV3Error::InvalidChunkRange);
                }
            }
            entries.push(entry);
        }

        Ok(Self {
            grid_shape,
            entries,
            index_start,
        })
    }

    pub fn grid_shape(&self) -> &[usize] {
        &self.grid_shape
    }

    pub fn index_start(&self) -> usize {
        self.index_start
    }

    pub fn linear_index(&self, chunk_coords: &[usize]) -> Result<usize, ZarrV3Error> {
        linearize_coords(&self.grid_shape, chunk_coords)
    }

    pub fn entry(&self, chunk_coords: &[usize]) -> Result<ShardChunkEntry, ZarrV3Error> {
        let idx = self.linear_index(chunk_coords)?;
        Ok(self.entries[idx])
    }

    pub fn slice_chunk<'a>(
        &self,
        shard_bytes: &'a [u8],
        chunk_coords: &[usize],
    ) -> Result<Option<&'a [u8]>, ZarrV3Error> {
        let entry = self.entry(chunk_coords)?;
        if entry.is_empty() {
            return Ok(None);
        }
        let start = entry.offset as usize;
        let end = start + (entry.nbytes as usize);
        shard_bytes
            .get(start..end)
            .map(Some)
            .ok_or(ZarrV3Error::TruncatedShard)
    }
}

pub struct ZarrShardBuilder {
    grid_shape: Vec<usize>,
    payload: Vec<u8>,
    entries: Vec<ShardChunkEntry>,
    has_crc32c: bool,
}

impl ZarrShardBuilder {
    pub fn new(
        shard_shape: &[usize],
        inner_chunk_shape: &[usize],
        has_crc32c: bool,
    ) -> Result<Self, ZarrV3Error> {
        let (grid_shape, total_chunks) =
            ShardFooterIndex::compute_grid_shape(shard_shape, inner_chunk_shape)?;
        Ok(Self {
            grid_shape,
            payload: Vec::new(),
            entries: vec![ShardChunkEntry::EMPTY; total_chunks],
            has_crc32c,
        })
    }

    pub fn put_encoded_chunk(
        &mut self,
        chunk_coords: &[usize],
        encoded_bytes: &[u8],
    ) -> Result<(), ZarrV3Error> {
        let idx = linearize_coords(&self.grid_shape, chunk_coords)?;
        let offset = self.payload.len() as u64;
        let nbytes = encoded_bytes.len() as u64;
        self.payload.extend_from_slice(encoded_bytes);
        self.entries[idx] = ShardChunkEntry { offset, nbytes };
        Ok(())
    }

    pub fn finish(mut self) -> Vec<u8> {
        let mut table = Vec::with_capacity(self.entries.len() * 16);
        for entry in &self.entries {
            table.extend_from_slice(&entry.offset.to_le_bytes());
            table.extend_from_slice(&entry.nbytes.to_le_bytes());
        }
        let checksum = crc32c(&table);
        self.payload.extend_from_slice(&table);
        if self.has_crc32c {
            self.payload.extend_from_slice(&checksum.to_le_bytes());
        }
        self.payload
    }
}

fn linearize_coords(grid: &[usize], coords: &[usize]) -> Result<usize, ZarrV3Error> {
    if coords.len() != grid.len() {
        return Err(ZarrV3Error::InvalidRank);
    }
    let mut flat = 0usize;
    for (&c, &g) in coords.iter().zip(grid.iter()) {
        if c >= g {
            return Err(ZarrV3Error::ChunkCoordOutOfBounds);
        }
        flat = flat * g + c;
    }
    Ok(flat)
}
