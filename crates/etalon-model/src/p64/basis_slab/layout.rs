use core::mem::{align_of, offset_of, size_of};

use crate::p64::integrity::Crc32c;

pub const P64_BASIS_SLAB_MAGIC: [u8; 4] = *b"P64B";
pub const P64_BASIS_SLAB_VERSION: u16 = 1;
pub const P64_BASIS_SLAB_HEADER_BYTES: usize = 128;
pub const P64_BASIS_LAYER_ENTRY_BYTES: usize = 64;
pub const P64_BASIS_SLAB_ALIGN_BYTES: usize = 64;
pub const P64_BASIS_SLAB_MAX_TOL_Q16: u8 = 16;
pub const P64_BASIS_SLAB_MLDSA_CTX: &[u8] = b"etalon-model/p64-basis-slab/v1";

pub const P64B_FLAG_LITTLE_ENDIAN: u16 = 1 << 0;
pub const P64B_FLAG_DUAL_FP32_Q16: u16 = 1 << 1;
pub const P64B_FLAG_INFLORA_DUAL_GPM: u16 = 1 << 2;
pub const P64B_KNOWN_FLAGS_MASK: u16 =
    P64B_FLAG_LITTLE_ENDIAN | P64B_FLAG_DUAL_FP32_Q16 | P64B_FLAG_INFLORA_DUAL_GPM;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BasisSlabError {
    TruncatedHeader,
    UnalignedSlabSize,
    InvalidMagic,
    UnsupportedVersion(u16),
    UnsupportedFlags(u16),
    NonZeroReserved,
    ZeroDigest,
    InvalidTolerance(u8),
    InvalidOffsets,
    PayloadChecksumMismatch,
    SignatureVerificationFailed,
    InvalidLayerDimensions(usize),
    DuplicateOrUnsortedLayer(usize),
    UnalignedLayerBlob(usize),
    OverlappingOrOutOfBoundsBlob(usize),
    EntryChecksumMismatch(usize),
    BasisNotOrthonormal {
        layer_entry: usize,
        row_a: usize,
        row_b: usize,
    },
    IndexOutOfBounds,
    BufferTooSmall,
    ArithmeticOverflow,
}

impl core::fmt::Display for BasisSlabError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "P64B basis slab error: {self:?}")
    }
}

impl core::error::Error for BasisSlabError {}

/// Zero-dependency `#![no_std]` signature verification boundary for `.p64b` containers.
pub trait BasisSignatureVerifier {
    fn verify_basis_signature(
        &self,
        signed_bytes: &[u8],
        signature_bytes: &[u8],
        signer_pk_digest: &[u8; 32],
    ) -> Result<(), BasisSlabError>;
}

/// 128-byte (`2 x 64 B`) header for a pickle-free `.p64b` orthogonal basis container.
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct P64BasisSlabHeader {
    pub magic: [u8; 4],
    pub version: u16,
    pub flags: u16,
    pub layer_count: u32,
    pub host_arch: u8,
    pub max_tol_q16: u8,
    pub reserved0: [u8; 2],
    pub layer_table_offset: u64,
    pub data_blob_offset: u64,
    pub signature_offset: u64,
    pub total_file_bytes: u64,
    pub epoch: u64,
    pub trunk_sha256: [u8; 32],
    pub signer_pk_digest: [u8; 32],
    pub payload_crc32c: u32,
    pub signature_len: u32,
}

/// 64-byte directory row for one adapted projection's dual `FP32` + `Q16.16` basis matrix.
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct P64BasisLayerEntry {
    pub layer_index: u16,
    pub projection_role: u16,
    pub basis_rows: u16,
    pub entry_flags: u16,
    pub cols: u32,
    pub entry_crc32c: u32,
    pub fp32_offset: u64,
    pub fp32_byte_len: u64,
    pub q16_offset: u64,
    pub q16_byte_len: u64,
    pub fp32_crc32c: u32,
    pub q16_crc32c: u32,
    pub reserved: [u8; 8],
}

const _: () = {
    assert!(size_of::<P64BasisSlabHeader>() == P64_BASIS_SLAB_HEADER_BYTES);
    assert!(align_of::<P64BasisSlabHeader>() == 64);
    assert!(offset_of!(P64BasisSlabHeader, magic) == 0);
    assert!(offset_of!(P64BasisSlabHeader, version) == 4);
    assert!(offset_of!(P64BasisSlabHeader, flags) == 6);
    assert!(offset_of!(P64BasisSlabHeader, layer_count) == 8);
    assert!(offset_of!(P64BasisSlabHeader, host_arch) == 12);
    assert!(offset_of!(P64BasisSlabHeader, max_tol_q16) == 13);
    assert!(offset_of!(P64BasisSlabHeader, reserved0) == 14);
    assert!(offset_of!(P64BasisSlabHeader, layer_table_offset) == 16);
    assert!(offset_of!(P64BasisSlabHeader, data_blob_offset) == 24);
    assert!(offset_of!(P64BasisSlabHeader, signature_offset) == 32);
    assert!(offset_of!(P64BasisSlabHeader, total_file_bytes) == 40);
    assert!(offset_of!(P64BasisSlabHeader, epoch) == 48);
    assert!(offset_of!(P64BasisSlabHeader, trunk_sha256) == 56);
    assert!(offset_of!(P64BasisSlabHeader, signer_pk_digest) == 88);
    assert!(offset_of!(P64BasisSlabHeader, payload_crc32c) == 120);
    assert!(offset_of!(P64BasisSlabHeader, signature_len) == 124);

    assert!(size_of::<P64BasisLayerEntry>() == P64_BASIS_LAYER_ENTRY_BYTES);
    assert!(align_of::<P64BasisLayerEntry>() == 64);
    assert!(offset_of!(P64BasisLayerEntry, layer_index) == 0);
    assert!(offset_of!(P64BasisLayerEntry, projection_role) == 2);
    assert!(offset_of!(P64BasisLayerEntry, basis_rows) == 4);
    assert!(offset_of!(P64BasisLayerEntry, entry_flags) == 6);
    assert!(offset_of!(P64BasisLayerEntry, cols) == 8);
    assert!(offset_of!(P64BasisLayerEntry, entry_crc32c) == 12);
    assert!(offset_of!(P64BasisLayerEntry, fp32_offset) == 16);
    assert!(offset_of!(P64BasisLayerEntry, fp32_byte_len) == 24);
    assert!(offset_of!(P64BasisLayerEntry, q16_offset) == 32);
    assert!(offset_of!(P64BasisLayerEntry, q16_byte_len) == 40);
    assert!(offset_of!(P64BasisLayerEntry, fp32_crc32c) == 48);
    assert!(offset_of!(P64BasisLayerEntry, q16_crc32c) == 52);
    assert!(offset_of!(P64BasisLayerEntry, reserved) == 56);
};

#[inline]
pub fn combined_entry_crc32c(fp32_bytes: &[u8], q16_bytes: &[u8]) -> u32 {
    let mut crc = Crc32c::new();
    crc.update(fp32_bytes);
    crc.update(q16_bytes);
    crc.finish()
}

impl P64BasisSlabHeader {
    pub fn read_le(bytes: &[u8]) -> Result<Self, BasisSlabError> {
        if bytes.len() < P64_BASIS_SLAB_HEADER_BYTES {
            return Err(BasisSlabError::TruncatedHeader);
        }
        let u16a = |o: usize| u16::from_le_bytes(bytes[o..o + 2].try_into().unwrap());
        let u32a = |o: usize| u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap());
        let u64a = |o: usize| u64::from_le_bytes(bytes[o..o + 8].try_into().unwrap());
        let mut magic = [0u8; 4];
        magic.copy_from_slice(&bytes[0..4]);
        let mut trunk_sha256 = [0u8; 32];
        trunk_sha256.copy_from_slice(&bytes[56..88]);
        let mut signer_pk_digest = [0u8; 32];
        signer_pk_digest.copy_from_slice(&bytes[88..120]);
        Ok(Self {
            magic,
            version: u16a(4),
            flags: u16a(6),
            layer_count: u32a(8),
            host_arch: bytes[12],
            max_tol_q16: bytes[13],
            reserved0: [bytes[14], bytes[15]],
            layer_table_offset: u64a(16),
            data_blob_offset: u64a(24),
            signature_offset: u64a(32),
            total_file_bytes: u64a(40),
            epoch: u64a(48),
            trunk_sha256,
            signer_pk_digest,
            payload_crc32c: u32a(120),
            signature_len: u32a(124),
        })
    }

    pub fn write_le(&self, out: &mut [u8]) -> Result<(), BasisSlabError> {
        if out.len() < P64_BASIS_SLAB_HEADER_BYTES {
            return Err(BasisSlabError::BufferTooSmall);
        }
        out[..P64_BASIS_SLAB_HEADER_BYTES].fill(0);
        out[0..4].copy_from_slice(&self.magic);
        out[4..6].copy_from_slice(&self.version.to_le_bytes());
        out[6..8].copy_from_slice(&self.flags.to_le_bytes());
        out[8..12].copy_from_slice(&self.layer_count.to_le_bytes());
        out[12] = self.host_arch;
        out[13] = self.max_tol_q16;
        out[14..16].copy_from_slice(&self.reserved0);
        out[16..24].copy_from_slice(&self.layer_table_offset.to_le_bytes());
        out[24..32].copy_from_slice(&self.data_blob_offset.to_le_bytes());
        out[32..40].copy_from_slice(&self.signature_offset.to_le_bytes());
        out[40..48].copy_from_slice(&self.total_file_bytes.to_le_bytes());
        out[48..56].copy_from_slice(&self.epoch.to_le_bytes());
        out[56..88].copy_from_slice(&self.trunk_sha256);
        out[88..120].copy_from_slice(&self.signer_pk_digest);
        out[120..124].copy_from_slice(&self.payload_crc32c.to_le_bytes());
        out[124..128].copy_from_slice(&self.signature_len.to_le_bytes());
        Ok(())
    }
}

impl P64BasisLayerEntry {
    pub fn read_le(bytes: &[u8]) -> Result<Self, BasisSlabError> {
        if bytes.len() < P64_BASIS_LAYER_ENTRY_BYTES {
            return Err(BasisSlabError::TruncatedHeader);
        }
        let u16a = |o: usize| u16::from_le_bytes(bytes[o..o + 2].try_into().unwrap());
        let u32a = |o: usize| u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap());
        let u64a = |o: usize| u64::from_le_bytes(bytes[o..o + 8].try_into().unwrap());
        let mut reserved = [0u8; 8];
        reserved.copy_from_slice(&bytes[56..64]);
        Ok(Self {
            layer_index: u16a(0),
            projection_role: u16a(2),
            basis_rows: u16a(4),
            entry_flags: u16a(6),
            cols: u32a(8),
            entry_crc32c: u32a(12),
            fp32_offset: u64a(16),
            fp32_byte_len: u64a(24),
            q16_offset: u64a(32),
            q16_byte_len: u64a(40),
            fp32_crc32c: u32a(48),
            q16_crc32c: u32a(52),
            reserved,
        })
    }

    pub fn write_le(&self, out: &mut [u8]) -> Result<(), BasisSlabError> {
        if out.len() < P64_BASIS_LAYER_ENTRY_BYTES {
            return Err(BasisSlabError::BufferTooSmall);
        }
        out[..P64_BASIS_LAYER_ENTRY_BYTES].fill(0);
        out[0..2].copy_from_slice(&self.layer_index.to_le_bytes());
        out[2..4].copy_from_slice(&self.projection_role.to_le_bytes());
        out[4..6].copy_from_slice(&self.basis_rows.to_le_bytes());
        out[6..8].copy_from_slice(&self.entry_flags.to_le_bytes());
        out[8..12].copy_from_slice(&self.cols.to_le_bytes());
        out[12..16].copy_from_slice(&self.entry_crc32c.to_le_bytes());
        out[16..24].copy_from_slice(&self.fp32_offset.to_le_bytes());
        out[24..32].copy_from_slice(&self.fp32_byte_len.to_le_bytes());
        out[32..40].copy_from_slice(&self.q16_offset.to_le_bytes());
        out[40..48].copy_from_slice(&self.q16_byte_len.to_le_bytes());
        out[48..52].copy_from_slice(&self.fp32_crc32c.to_le_bytes());
        out[52..56].copy_from_slice(&self.q16_crc32c.to_le_bytes());
        out[56..64].copy_from_slice(&self.reserved);
        Ok(())
    }
}
