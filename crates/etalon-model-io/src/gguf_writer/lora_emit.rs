// Copyright (c) 2026-2027 Timothy Charles Holborn — CC BY-NC-ND 4.0.

use super::{GgufQuantType, GgufValue, GgufWriter, GgufWriterError, GGUF_ALIGNMENT_64};
use std::io::Write;

#[derive(Clone, Debug)]
pub struct LoraAdapterConfig {
    pub architecture: String,
    pub alpha: f32,
    pub rank: u32,
    pub rslora: bool,
    pub quant_type: GgufQuantType,
    pub alignment: u64,
    pub backbone_sha256_hex: Option<String>,
    pub basis_slab_sha256_hex: Option<String>,
}

impl LoraAdapterConfig {
    pub fn new(architecture: impl Into<String>, rank: u32, alpha: f32) -> Self {
        Self {
            architecture: architecture.into(),
            alpha,
            rank,
            rslora: true,
            quant_type: GgufQuantType::F16,
            alignment: GGUF_ALIGNMENT_64,
            backbone_sha256_hex: None,
            basis_slab_sha256_hex: None,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct LoraLayerPair<'a> {
    pub target_weight_name: &'a str,
    pub in_features: usize,
    pub out_features: usize,
    /// Row-major `[rank, in_features]` (`ne[0] = in_features, ne[1] = rank` in GGUF).
    pub lora_a: &'a [f32],
    /// Row-major `[out_features, rank]` (`ne[0] = rank, ne[1] = out_features` in GGUF).
    pub lora_b: &'a [f32],
}

#[derive(Clone, Debug)]
pub struct GgufLoraExporter {
    config: LoraAdapterConfig,
    writer: GgufWriter,
}

impl GgufLoraExporter {
    pub fn new(config: LoraAdapterConfig) -> Result<Self, GgufWriterError> {
        if config.architecture.is_empty() {
            return Err(GgufWriterError::EmptyKey);
        }
        if config.rank == 0 || !config.alpha.is_finite() || config.alpha <= 0.0 {
            return Err(GgufWriterError::InvalidShape);
        }
        let mut writer = GgufWriter::new_v3(config.alignment)?;
        writer.add_kv("general.type", GgufValue::String("adapter".into()))?;
        writer.add_kv(
            "general.architecture",
            GgufValue::String(config.architecture.clone()),
        )?;
        writer.add_kv("adapter.type", GgufValue::String("lora".into()))?;
        writer.add_kv("adapter.lora.alpha", GgufValue::F32(config.alpha))?;
        writer.add_kv("adapter.lora.rank", GgufValue::U32(config.rank))?;
        writer.add_kv("adapter.lora.rslora", GgufValue::Bool(config.rslora))?;
        if let Some(ref trunk_hex) = config.backbone_sha256_hex {
            writer.add_kv(
                "qualia.p64.backbone_sha256",
                GgufValue::String(trunk_hex.clone()),
            )?;
        }
        if let Some(ref basis_hex) = config.basis_slab_sha256_hex {
            writer.add_kv(
                "qualia.p64.basis_slab_sha256",
                GgufValue::String(basis_hex.clone()),
            )?;
        }
        Ok(Self { config, writer })
    }

    pub fn add_layer_pair(&mut self, pair: LoraLayerPair<'_>) -> Result<(), GgufWriterError> {
        if pair.target_weight_name.is_empty() {
            return Err(GgufWriterError::EmptyTensorName);
        }
        let r = self.config.rank as usize;
        if pair.in_features == 0 || pair.out_features == 0 {
            return Err(GgufWriterError::InvalidShape);
        }
        let expected_a = r
            .checked_mul(pair.in_features)
            .ok_or(GgufWriterError::ArithmeticOverflow)?;
        if pair.lora_a.len() != expected_a {
            return Err(GgufWriterError::PayloadSizeMismatch {
                expected: expected_a,
                actual: pair.lora_a.len(),
            });
        }
        let expected_b = pair
            .out_features
            .checked_mul(r)
            .ok_or(GgufWriterError::ArithmeticOverflow)?;
        if pair.lora_b.len() != expected_b {
            return Err(GgufWriterError::PayloadSizeMismatch {
                expected: expected_b,
                actual: pair.lora_b.len(),
            });
        }

        let name_a = format!("{}.lora_a", pair.target_weight_name);
        let name_b = format!("{}.lora_b", pair.target_weight_name);
        self.writer.add_quantized_tensor(
            name_a,
            &[pair.in_features as u64, self.config.rank as u64],
            self.config.quant_type,
            pair.lora_a,
        )?;
        self.writer.add_quantized_tensor(
            name_b,
            &[self.config.rank as u64, pair.out_features as u64],
            self.config.quant_type,
            pair.lora_b,
        )?;
        Ok(())
    }

    pub fn write_to<W: Write>(&self, out: &mut W) -> Result<u64, GgufWriterError> {
        self.writer.write_to(out)
    }

    pub fn to_bytes(&self) -> Result<Vec<u8>, GgufWriterError> {
        self.writer.to_bytes()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf_writer::tests::parse_gguf_v3_directory;

    #[test]
    fn lora_exporter_emits_valid_gguf_v3_adapter_package() {
        let mut cfg = LoraAdapterConfig::new("qwen3", 8, 16.0);
        cfg.quant_type = GgufQuantType::Bf16;
        cfg.backbone_sha256_hex = Some("ab".repeat(32));
        let mut exporter = GgufLoraExporter::new(cfg).unwrap();

        let lora_a = vec![0.125f32; 8 * 64];
        let lora_b = vec![-0.25f32; 32 * 8];
        exporter
            .add_layer_pair(LoraLayerPair {
                target_weight_name: "blk.0.attn_q.weight",
                in_features: 64,
                out_features: 32,
                lora_a: &lora_a,
                lora_b: &lora_b,
            })
            .unwrap();

        let bytes = exporter.to_bytes().unwrap();
        let (data_start, tensors) = parse_gguf_v3_directory(&bytes, 64);
        assert_eq!(data_start % 64, 0);
        assert_eq!(tensors.len(), 2);
        assert_eq!(tensors[0].0, "blk.0.attn_q.weight.lora_a");
        assert_eq!(tensors[0].1, vec![64, 8]);
        assert_eq!(tensors[1].0, "blk.0.attn_q.weight.lora_b");
        assert_eq!(tensors[1].1, vec![8, 32]);
    }
}
