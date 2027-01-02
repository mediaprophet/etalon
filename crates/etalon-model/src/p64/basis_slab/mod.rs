pub mod layout;
pub mod reader;
pub mod writer;

pub use layout::{
    combined_entry_crc32c, BasisSignatureVerifier, BasisSlabError, P64BasisLayerEntry,
    P64BasisSlabHeader, P64B_FLAG_DUAL_FP32_Q16, P64B_FLAG_INFLORA_DUAL_GPM,
    P64B_FLAG_LITTLE_ENDIAN, P64B_KNOWN_FLAGS_MASK, P64_BASIS_LAYER_ENTRY_BYTES,
    P64_BASIS_SLAB_ALIGN_BYTES, P64_BASIS_SLAB_HEADER_BYTES, P64_BASIS_SLAB_MAGIC,
    P64_BASIS_SLAB_MAX_TOL_Q16, P64_BASIS_SLAB_MLDSA_CTX, P64_BASIS_SLAB_VERSION,
};
pub use reader::{P64BasisLayerView, P64BasisSlabView};
pub use writer::{
    encode_basis_slab_vec, quantize_fp32_basis_to_q16_polished, BasisLayerWriteInput,
    BasisSignatureSigner, BasisSlabWriteSpec,
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::p64::integrity::Crc32c;
    use crate::p64::layout::{P64_ROLE_ATTN_Q, P64_ROLE_FFN_UP};

    struct TestMacCodec {
        pk_digest: [u8; 32],
        key: [u8; 16],
    }

    impl TestMacCodec {
        fn tag(&self, signed_bytes: &[u8]) -> [u8; 64] {
            let mut out = [0u8; 64];
            for chunk_i in 0..16 {
                let mut c = Crc32c::new();
                c.update(&self.key);
                c.update(&[chunk_i as u8]);
                c.update(&self.pk_digest);
                c.update(signed_bytes);
                out[chunk_i * 4..chunk_i * 4 + 4].copy_from_slice(&c.finish().to_le_bytes());
            }
            out
        }
    }

    impl BasisSignatureSigner for TestMacCodec {
        fn signer_pk_digest(&self) -> [u8; 32] {
            self.pk_digest
        }
        fn signature_byte_len(&self) -> usize {
            64
        }
        fn sign_basis_payload(
            &self,
            signed_bytes: &[u8],
            out_signature: &mut [u8],
        ) -> Result<(), BasisSlabError> {
            out_signature.copy_from_slice(&self.tag(signed_bytes));
            Ok(())
        }
    }

    impl BasisSignatureVerifier for TestMacCodec {
        fn verify_basis_signature(
            &self,
            signed_bytes: &[u8],
            signature_bytes: &[u8],
            signer_pk_digest: &[u8; 32],
        ) -> Result<(), BasisSlabError> {
            if signer_pk_digest != &self.pk_digest || signature_bytes.len() != 64 {
                return Err(BasisSlabError::SignatureVerificationFailed);
            }
            if signature_bytes != self.tag(signed_bytes) {
                return Err(BasisSlabError::SignatureVerificationFailed);
            }
            Ok(())
        }
    }

    #[test]
    fn p64b_dual_fp32_and_polished_q16_roundtrip_and_tamper_rejection() {
        let codec = TestMacCodec {
            pk_digest: [0x33u8; 32],
            key: [0x7Au8; 16],
        };
        let inv_sqrt2 = core::f32::consts::FRAC_1_SQRT_2;
        let q_fp32 = [
            inv_sqrt2, inv_sqrt2, 0.0, 0.0, // row 0
            inv_sqrt2, -inv_sqrt2, 0.0, 0.0, // row 1
        ];
        let up_fp32 = [
            0.5f32, 0.5, 0.5, 0.5, // row 0
            0.5, -0.5, 0.5, -0.5, // row 1
        ];

        // Intentionally pass unsorted layers to verify writer canonicalizes order.
        let layers = [
            BasisLayerWriteInput {
                layer_index: 2,
                projection_role: P64_ROLE_FFN_UP,
                basis_rows: 2,
                cols: 4,
                fp32_rows: &up_fp32,
                q16_rows: None,
            },
            BasisLayerWriteInput {
                layer_index: 0,
                projection_role: P64_ROLE_ATTN_Q,
                basis_rows: 2,
                cols: 4,
                fp32_rows: &q_fp32,
                q16_rows: None,
            },
        ];
        let spec = BasisSlabWriteSpec {
            flags: 0,
            host_arch: 1,
            max_tol_q16: 4,
            epoch: 1_767_300_000,
            trunk_sha256: [0x55u8; 32],
        };

        let slab = encode_basis_slab_vec(&spec, &layers, &codec).unwrap();
        assert_eq!(slab.len() % 64, 0);

        let view = P64BasisSlabView::parse(&slab, &codec).unwrap();
        assert_eq!(view.layer_count(), 2);
        assert_eq!(view.header().trunk_sha256, [0x55u8; 32]);

        let l0 = view.find_layer_role(0, P64_ROLE_ATTN_Q).unwrap().unwrap();
        assert_eq!(l0.entry().basis_rows, 2);
        assert_eq!(l0.entry().cols, 4);
        assert!((l0.read_fp32(0, 0).unwrap() - inv_sqrt2).abs() < 1e-6);
        l0.check_q16_orthonormality(0, 4).unwrap();

        let l1 = view.find_layer_role(2, P64_ROLE_FFN_UP).unwrap().unwrap();
        l1.check_q16_orthonormality(1, 4).unwrap();

        // Tamper signature -> mandatory BasisSignatureVerifier rejects fail-closed.
        let mut bad_sig = slab.clone();
        let sig_off = view.header().signature_offset as usize;
        bad_sig[sig_off] ^= 0x01;
        assert_eq!(
            P64BasisSlabView::parse(&bad_sig, &codec).unwrap_err(),
            BasisSlabError::SignatureVerificationFailed
        );

        // Tamper payload -> PayloadChecksumMismatch before/during parse.
        let mut bad_payload = slab.clone();
        let fp32_off = l0.entry().fp32_offset as usize;
        bad_payload[fp32_off] ^= 0x80;
        assert_eq!(
            P64BasisSlabView::parse(&bad_payload, &codec).unwrap_err(),
            BasisSlabError::PayloadChecksumMismatch
        );
    }
}
