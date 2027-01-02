// Copyright (c) 2026-2027 Timothy Charles Holborn — CC BY-NC-ND 4.0.

use core::fmt;
use core::mem::{align_of, offset_of, size_of};
use serde::{Deserialize, Serialize};

use crate::FORGE_CACHE_MAGIC;

pub const FORGE_CACHE_ENVELOPE_BYTES: usize = 64;
pub const FORGE_CACHE_ENVELOPE_VERSION: u16 = 1;
const BLAKE3_ENVELOPE_DOMAIN: &[u8] = b"ETALFORG-CACHE-ENVELOPE-V1";

const BLAKE3_IV: [u32; 8] = [
    0x6A09_E667, 0xBB67_AE85, 0x3C6E_F372, 0xA54F_F53A,
    0x510E_527F, 0x9B05_688C, 0x1F83_D9AB, 0x5BE0_CD19,
];
const MSG_PERMUTATION: [usize; 16] = [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8];
const CHUNK_START: u32 = 1 << 0;
const CHUNK_END: u32 = 1 << 1;
const PARENT: u32 = 1 << 2;
const ROOT: u32 = 1 << 3;
const BLOCK_LEN: usize = 64;
const CHUNK_LEN: usize = 1024;

#[inline]
fn g(s: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize, mx: u32, my: u32) {
    s[a] = s[a].wrapping_add(s[b]).wrapping_add(mx);
    s[d] = (s[d] ^ s[a]).rotate_right(16);
    s[c] = s[c].wrapping_add(s[d]);
    s[b] = (s[b] ^ s[c]).rotate_right(12);
    s[a] = s[a].wrapping_add(s[b]).wrapping_add(my);
    s[d] = (s[d] ^ s[a]).rotate_right(8);
    s[c] = s[c].wrapping_add(s[d]);
    s[b] = (s[b] ^ s[c]).rotate_right(7);
}

fn round(s: &mut [u32; 16], m: &[u32; 16]) {
    g(s, 0, 4, 8, 12, m[0], m[1]);
    g(s, 1, 5, 9, 13, m[2], m[3]);
    g(s, 2, 6, 10, 14, m[4], m[5]);
    g(s, 3, 7, 11, 15, m[6], m[7]);
    g(s, 0, 5, 10, 15, m[8], m[9]);
    g(s, 1, 6, 11, 12, m[10], m[11]);
    g(s, 2, 7, 8, 13, m[12], m[13]);
    g(s, 3, 4, 9, 14, m[14], m[15]);
}

fn compress(cv: &[u32; 8], block_words: &[u32; 16], counter: u64, block_len: u32, flags: u32) -> [u32; 16] {
    let mut state = [
        cv[0], cv[1], cv[2], cv[3], cv[4], cv[5], cv[6], cv[7],
        BLAKE3_IV[0], BLAKE3_IV[1], BLAKE3_IV[2], BLAKE3_IV[3],
        counter as u32, (counter >> 32) as u32, block_len, flags,
    ];
    let mut block = *block_words;
    for r in 0..7 {
        round(&mut state, &block);
        if r < 6 {
            let mut permuted = [0u32; 16];
            for i in 0..16 {
                permuted[i] = block[MSG_PERMUTATION[i]];
            }
            block = permuted;
        }
    }
    for i in 0..8 {
        state[i] ^= state[i + 8];
        state[i + 8] ^= cv[i];
    }
    state
}

fn words_from_le_bytes_64(bytes: &[u8; 64]) -> [u32; 16] {
    let mut words = [0u32; 16];
    for (i, slot) in words.iter_mut().enumerate() {
        let off = i * 4;
        *slot = u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]);
    }
    words
}

#[derive(Copy, Clone)]
struct Blake3Output {
    input_cv: [u32; 8],
    block_words: [u32; 16],
    counter: u64,
    block_len: u32,
    flags: u32,
}

impl Blake3Output {
    fn chaining_value(&self) -> [u32; 8] {
        let out = compress(&self.input_cv, &self.block_words, self.counter, self.block_len, self.flags);
        [out[0], out[1], out[2], out[3], out[4], out[5], out[6], out[7]]
    }

    fn root_bytes(&self) -> [u8; 32] {
        let out = compress(&self.input_cv, &self.block_words, 0, self.block_len, self.flags | ROOT);
        let mut bytes = [0u8; 32];
        for i in 0..8 {
            bytes[i * 4..i * 4 + 4].copy_from_slice(&out[i].to_le_bytes());
        }
        bytes
    }
}

#[derive(Copy, Clone)]
struct ChunkState {
    cv: [u32; 8],
    chunk_counter: u64,
    buf: [u8; BLOCK_LEN],
    buf_len: u8,
    blocks_compressed: u8,
}

impl ChunkState {
    fn new(chunk_counter: u64) -> Self {
        Self { cv: BLAKE3_IV, chunk_counter, buf: [0u8; BLOCK_LEN], buf_len: 0, blocks_compressed: 0 }
    }

    fn len(&self) -> usize {
        BLOCK_LEN * usize::from(self.blocks_compressed) + usize::from(self.buf_len)
    }

    fn start_flag(&self) -> u32 {
        if self.blocks_compressed == 0 { CHUNK_START } else { 0 }
    }

    fn update(&mut self, mut input: &[u8]) {
        while !input.is_empty() {
            if usize::from(self.buf_len) == BLOCK_LEN {
                let words = words_from_le_bytes_64(&self.buf);
                let out = compress(&self.cv, &words, self.chunk_counter, BLOCK_LEN as u32, self.start_flag());
                self.cv.copy_from_slice(&out[..8]);
                self.blocks_compressed += 1;
                self.buf = [0u8; BLOCK_LEN];
                self.buf_len = 0;
            }
            let take = (BLOCK_LEN - usize::from(self.buf_len)).min(input.len());
            let start = usize::from(self.buf_len);
            self.buf[start..start + take].copy_from_slice(&input[..take]);
            self.buf_len += take as u8;
            input = &input[take..];
        }
    }

    fn output(&self) -> Blake3Output {
        Blake3Output {
            input_cv: self.cv,
            block_words: words_from_le_bytes_64(&self.buf),
            counter: self.chunk_counter,
            block_len: u32::from(self.buf_len),
            flags: self.start_flag() | CHUNK_END,
        }
    }
}

fn parent_output(left_cv: [u32; 8], right_cv: [u32; 8]) -> Blake3Output {
    let mut block_words = [0u32; 16];
    block_words[..8].copy_from_slice(&left_cv);
    block_words[8..].copy_from_slice(&right_cv);
    Blake3Output { input_cv: BLAKE3_IV, block_words, counter: 0, block_len: BLOCK_LEN as u32, flags: PARENT }
}

/// Pure-Rust specification-exact BLAKE3 incremental hasher.
#[derive(Clone)]
pub struct PureBlake3Hasher {
    chunk_state: ChunkState,
    cv_stack: [[u32; 8]; 54],
    cv_stack_len: u8,
}

impl Default for PureBlake3Hasher {
    fn default() -> Self {
        Self::new()
    }
}

impl PureBlake3Hasher {
    pub fn new() -> Self {
        Self { chunk_state: ChunkState::new(0), cv_stack: [[0u32; 8]; 54], cv_stack_len: 0 }
    }

    pub fn update(&mut self, mut input: &[u8]) {
        while !input.is_empty() {
            if self.chunk_state.len() == CHUNK_LEN {
                let mut new_cv = self.chunk_state.output().chaining_value();
                let total_chunks = self.chunk_state.chunk_counter + 1;
                let mut merge = total_chunks;
                while (merge & 1) == 0 {
                    self.cv_stack_len -= 1;
                    new_cv = parent_output(self.cv_stack[usize::from(self.cv_stack_len)], new_cv).chaining_value();
                    merge >>= 1;
                }
                self.cv_stack[usize::from(self.cv_stack_len)] = new_cv;
                self.cv_stack_len += 1;
                self.chunk_state = ChunkState::new(total_chunks);
            }
            let take = (CHUNK_LEN - self.chunk_state.len()).min(input.len());
            self.chunk_state.update(&input[..take]);
            input = &input[take..];
        }
    }

    pub fn finalize(&self) -> [u8; 32] {
        let mut output = self.chunk_state.output();
        let mut rem = usize::from(self.cv_stack_len);
        while rem > 0 {
            rem -= 1;
            output = parent_output(self.cv_stack[rem], output.chaining_value());
        }
        output.root_bytes()
    }
}

pub fn blake3_hash_pure(data: &[u8]) -> [u8; 32] {
    let mut h = PureBlake3Hasher::new();
    h.update(data);
    h.finalize()
}

#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CachePayloadKind {
    EtalPlchPipeline = 1,
    SpirVModule = 2,
    CudaCubin = 3,
    MetalBinaryArchive = 4,
    DxilModule = 5,
}

impl CachePayloadKind {
    pub const fn from_raw(v: u8) -> Option<Self> {
        match v {
            1 => Some(Self::EtalPlchPipeline),
            2 => Some(Self::SpirVModule),
            3 => Some(Self::CudaCubin),
            4 => Some(Self::MetalBinaryArchive),
            5 => Some(Self::DxilModule),
            _ => None,
        }
    }
}

/// 64-byte `ETALFORG` v1 verified cache envelope wrapping `ETALPLCH`/SPIR-V/CUBIN blobs (`D19-13`, `D19-50`).
#[repr(C, align(8))]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ForgeVerifiedCacheEnvelope {
    pub magic: [u8; 8],
    pub version: u16,
    pub payload_kind: u8,
    pub hw_profile_tier: u8,
    pub sm_or_target_arch: u32,
    pub payload_len: u64,
    pub adapter_key: u64,
    pub blake3_digest: [u8; 32],
}

const _: () = {
    assert!(size_of::<ForgeVerifiedCacheEnvelope>() == FORGE_CACHE_ENVELOPE_BYTES);
    assert!(align_of::<ForgeVerifiedCacheEnvelope>() == 8);
    assert!(offset_of!(ForgeVerifiedCacheEnvelope, magic) == 0);
    assert!(offset_of!(ForgeVerifiedCacheEnvelope, version) == 8);
    assert!(offset_of!(ForgeVerifiedCacheEnvelope, payload_kind) == 10);
    assert!(offset_of!(ForgeVerifiedCacheEnvelope, hw_profile_tier) == 11);
    assert!(offset_of!(ForgeVerifiedCacheEnvelope, sm_or_target_arch) == 12);
    assert!(offset_of!(ForgeVerifiedCacheEnvelope, payload_len) == 16);
    assert!(offset_of!(ForgeVerifiedCacheEnvelope, adapter_key) == 24);
    assert!(offset_of!(ForgeVerifiedCacheEnvelope, blake3_digest) == 32);
};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CacheIntegrityError {
    Truncated { actual_len: usize },
    Blake3Mismatch,
    InvalidMagic([u8; 8]),
    UnsupportedVersion(u16),
    InvalidPayloadKind(u8),
    PayloadLengthMismatch { header_len: u64, actual_len: u64 },
    AdapterKeyMismatch { expected: u64, found: u64 },
}

impl fmt::Display for CacheIntegrityError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for CacheIntegrityError {}

#[inline]
fn ct_eq_32(a: &[u8; 32], b: &[u8; 32]) -> bool {
    let mut diff = 0u8;
    for i in 0..32 {
        diff |= a[i] ^ b[i];
    }
    diff == 0
}

pub fn compute_payload_blake3(
    canonical_dag_hash: &[u8; 32],
    profile_bytes: &[u8],
    device_uuid: &[u8; 16],
    payload_bytes: &[u8],
) -> [u8; 32] {
    let mut h = PureBlake3Hasher::new();
    h.update(canonical_dag_hash);
    h.update(profile_bytes);
    h.update(device_uuid);
    h.update(payload_bytes);
    h.finalize()
}

fn compute_bound_envelope_blake3(
    header_prefix_32: &[u8],
    canonical_dag_hash: &[u8; 32],
    profile_bytes: &[u8],
    device_uuid: &[u8; 16],
    payload_bytes: &[u8],
) -> [u8; 32] {
    let mut h = PureBlake3Hasher::new();
    h.update(BLAKE3_ENVELOPE_DOMAIN);
    h.update(header_prefix_32);
    h.update(canonical_dag_hash);
    h.update(&(profile_bytes.len() as u64).to_le_bytes());
    h.update(profile_bytes);
    h.update(device_uuid);
    h.update(&(payload_bytes.len() as u64).to_le_bytes());
    h.update(payload_bytes);
    h.finalize()
}

impl ForgeVerifiedCacheEnvelope {
    pub fn to_bytes(&self) -> [u8; FORGE_CACHE_ENVELOPE_BYTES] {
        let mut out = [0u8; FORGE_CACHE_ENVELOPE_BYTES];
        out[0..8].copy_from_slice(&self.magic);
        out[8..10].copy_from_slice(&self.version.to_le_bytes());
        out[10] = self.payload_kind;
        out[11] = self.hw_profile_tier;
        out[12..16].copy_from_slice(&self.sm_or_target_arch.to_le_bytes());
        out[16..24].copy_from_slice(&self.payload_len.to_le_bytes());
        out[24..32].copy_from_slice(&self.adapter_key.to_le_bytes());
        out[32..64].copy_from_slice(&self.blake3_digest);
        out
    }

    pub fn from_bytes(bytes: &[u8; FORGE_CACHE_ENVELOPE_BYTES]) -> Self {
        let mut magic = [0u8; 8];
        magic.copy_from_slice(&bytes[0..8]);
        let mut blake3_digest = [0u8; 32];
        blake3_digest.copy_from_slice(&bytes[32..64]);
        Self {
            magic,
            version: u16::from_le_bytes([bytes[8], bytes[9]]),
            payload_kind: bytes[10],
            hw_profile_tier: bytes[11],
            sm_or_target_arch: u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]),
            payload_len: u64::from_le_bytes(bytes[16..24].try_into().unwrap()),
            adapter_key: u64::from_le_bytes(bytes[24..32].try_into().unwrap()),
            blake3_digest,
        }
    }

    pub fn seal_blob(
        payload_kind: CachePayloadKind,
        hw_profile_tier: u8,
        sm_or_target_arch: u32,
        adapter_key: u64,
        canonical_dag_hash: &[u8; 32],
        profile_bytes: &[u8],
        device_uuid: &[u8; 16],
        payload_bytes: &[u8],
    ) -> Vec<u8> {
        let mut env = Self {
            magic: FORGE_CACHE_MAGIC,
            version: FORGE_CACHE_ENVELOPE_VERSION,
            payload_kind: payload_kind as u8,
            hw_profile_tier,
            sm_or_target_arch,
            payload_len: payload_bytes.len() as u64,
            adapter_key,
            blake3_digest: [0u8; 32],
        };
        let hdr_preview = env.to_bytes();
        env.blake3_digest = compute_bound_envelope_blake3(
            &hdr_preview[0..32],
            canonical_dag_hash,
            profile_bytes,
            device_uuid,
            payload_bytes,
        );
        let mut out = Vec::with_capacity(FORGE_CACHE_ENVELOPE_BYTES + payload_bytes.len());
        out.extend_from_slice(&env.to_bytes());
        out.extend_from_slice(payload_bytes);
        out
    }

    pub fn verify_and_open<'a>(
        sealed_bytes: &'a [u8],
        expected_adapter_key: u64,
        canonical_dag_hash: &[u8; 32],
        profile_bytes: &[u8],
        device_uuid: &[u8; 16],
    ) -> Result<(Self, &'a [u8]), CacheIntegrityError> {
        if sealed_bytes.len() < FORGE_CACHE_ENVELOPE_BYTES {
            return Err(CacheIntegrityError::Truncated { actual_len: sealed_bytes.len() });
        }
        let hdr_arr: [u8; FORGE_CACHE_ENVELOPE_BYTES] = sealed_bytes[..FORGE_CACHE_ENVELOPE_BYTES].try_into().unwrap();
        let env = Self::from_bytes(&hdr_arr);
        let payload = &sealed_bytes[FORGE_CACHE_ENVELOPE_BYTES..];

        let expected = compute_bound_envelope_blake3(&hdr_arr[0..32], canonical_dag_hash, profile_bytes, device_uuid, payload);
        if !ct_eq_32(&expected, &env.blake3_digest) {
            return Err(CacheIntegrityError::Blake3Mismatch);
        }
        if env.magic != FORGE_CACHE_MAGIC {
            return Err(CacheIntegrityError::InvalidMagic(env.magic));
        }
        if env.version != FORGE_CACHE_ENVELOPE_VERSION {
            return Err(CacheIntegrityError::UnsupportedVersion(env.version));
        }
        if CachePayloadKind::from_raw(env.payload_kind).is_none() {
            return Err(CacheIntegrityError::InvalidPayloadKind(env.payload_kind));
        }
        if env.payload_len != (payload.len() as u64) {
            return Err(CacheIntegrityError::PayloadLengthMismatch { header_len: env.payload_len, actual_len: payload.len() as u64 });
        }
        if env.adapter_key != expected_adapter_key {
            return Err(CacheIntegrityError::AdapterKeyMismatch { expected: expected_adapter_key, found: env.adapter_key });
        }
        Ok((env, payload))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pure_blake3_matches_official_vectors_and_1bit_flips_fail_closed() {
        let expected_empty: [u8; 32] = [
            0xaf, 0x13, 0x49, 0xb9, 0xf5, 0xf9, 0xa1, 0xa6, 0xa0, 0x40, 0x4d, 0xea, 0x36, 0xdc, 0xc9, 0x49,
            0x9b, 0xcb, 0x25, 0xc9, 0xad, 0xc1, 0x12, 0xb7, 0xcc, 0x9a, 0x93, 0xca, 0xe4, 0x1f, 0x32, 0x62,
        ];
        assert_eq!(blake3_hash_pure(b""), expected_empty);

        for len in [0usize, 1, 63, 64, 65, 512, 1024, 1025, 2048, 4500] {
            let src = "x".repeat(len);
            let ep = "main_ep";
            let dev_id = 0x1234_5678_9ABC_DEF0u64;
            let expected_hex = etalon_wgsl_forge::compute_cache_key(&src, ep, dev_id);
            let mut h = PureBlake3Hasher::new();
            h.update(etalon_wgsl_forge::CACHE_SCHEMA_V2);
            h.update(&dev_id.to_le_bytes());
            h.update(&(src.len() as u64).to_le_bytes());
            h.update(src.as_bytes());
            h.update(&(ep.len() as u64).to_le_bytes());
            h.update(ep.as_bytes());
            let got_key = etalon_wgsl_forge::CanonicalCacheKey(h.finalize());
            assert_eq!(got_key.to_hex(), expected_hex);
        }

        let (dag_hash, profile, uuid, adapter_key) = ([0x42u8; 32], b"H3DesktopDgpu:sm_120".as_slice(), [0x11u8; 16], 0xCAFE_BABEu64);
        let payload = b"ETALPLCH\x01\x00\x00\x00compiled_spirv_or_cubin_payload_bytes";
        let sealed = ForgeVerifiedCacheEnvelope::seal_blob(
            CachePayloadKind::EtalPlchPipeline, 3, 120, adapter_key, &dag_hash, profile, &uuid, payload,
        );
        let (env, opened) = ForgeVerifiedCacheEnvelope::verify_and_open(&sealed, adapter_key, &dag_hash, profile, &uuid).unwrap();
        assert_eq!(env.magic, *b"ETALFORG");
        assert_eq!(opened, payload);

        for byte_idx in 0..sealed.len() {
            for bit in 0..8u8 {
                let mut mutated = sealed.clone();
                mutated[byte_idx] ^= 1u8 << bit;
                assert_eq!(
                    ForgeVerifiedCacheEnvelope::verify_and_open(&mutated, adapter_key, &dag_hash, profile, &uuid),
                    Err(CacheIntegrityError::Blake3Mismatch)
                );
            }
        }
    }
}
