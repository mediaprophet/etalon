//! Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.
//! Anvil-specialized fused `.p64` inference kernels and telemetry estimates.

pub mod dequant_matmul;
pub mod flash_attn_kv;
pub mod fused_olora;

use crate::anvil_profile::AnvilCapabilityProfile;
use crate::numerical::{ForgeError, ValidationReport};

pub use dequant_matmul::{
    cpu_dequant_matmul_oracle, cpu_dequant_matmul_unfused_ref, emit_dequant_matmul,
    fp8_e4m3_to_f32, pack_fp8_e4m3_weights, pack_int4_weights, pack_int8_weights,
    DequantMatmulConfig, QuantFormat,
};
pub use flash_attn_kv::{
    cpu_flash_attn_kv_naive_ref, cpu_flash_attn_kv_oracle, emit_flash_attn_kv, FlashAttnKvConfig,
};
pub use fused_olora::{
    cpu_fused_olora_oracle, cpu_unfused_olora_ref, emit_fused_olora, FusedOloraConfig,
};

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct TelemetryEstimate {
    pub estimated_cycles: u64,
    pub estimated_bytes: u64,
    pub est_joules_per_token: f64,
    pub used_subgroup_matrix: bool,
    pub used_f16: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SubgroupMatrixDescriptor {
    pub extension: &'static str,
    pub intrinsic: &'static str,
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub lhs_dtype: &'static str,
    pub rhs_dtype: &'static str,
    pub acc_dtype: &'static str,
    pub subgroup_width: u16,
    pub slm_bytes_used: u32,
}

#[derive(Clone, Debug)]
pub struct SynthesizedP64Kernel {
    pub name: &'static str,
    pub entry_point: &'static str,
    pub wgsl_source: String,
    pub coopmat_tile_wgsl: Option<String>,
    pub subgroup_matrix_descriptor: Option<SubgroupMatrixDescriptor>,
    pub slm_bytes_used: u32,
    pub validation: ValidationReport,
    pub coopmat_validation: Option<ValidationReport>,
    pub telemetry: TelemetryEstimate,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct P64SuiteConfig {
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub group_size: u32,
    pub num_heads: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub seq_len: u32,
    pub tile_kv: u32,
    pub olora_rank: u32,
}

impl Default for P64SuiteConfig {
    fn default() -> Self {
        Self {
            m: 1,
            n: 256,
            k: 256,
            group_size: 32,
            num_heads: 8,
            num_kv_heads: 2,
            head_dim: 64,
            seq_len: 128,
            tile_kv: 32,
            olora_rank: 16,
        }
    }
}

#[derive(Clone, Debug)]
pub struct P64FusedKernelSuite {
    pub profile: AnvilCapabilityProfile,
    pub dequant_int4: SynthesizedP64Kernel,
    pub dequant_int8: SynthesizedP64Kernel,
    pub dequant_fp8: SynthesizedP64Kernel,
    pub flash_attn_kv: SynthesizedP64Kernel,
    pub fused_olora: SynthesizedP64Kernel,
    pub total_telemetry: TelemetryEstimate,
}

impl P64FusedKernelSuite {
    pub fn synthesize(
        profile: AnvilCapabilityProfile,
        cfg: &P64SuiteConfig,
    ) -> Result<Self, ForgeError> {
        let mk_dq = |format| DequantMatmulConfig {
            m: cfg.m,
            n: cfg.n,
            k: cfg.k,
            group_size: cfg.group_size,
            format,
        };
        let dequant_int4 = emit_dequant_matmul(&mk_dq(QuantFormat::Int4), &profile)?;
        let dequant_int8 = emit_dequant_matmul(&mk_dq(QuantFormat::Int8), &profile)?;
        let dequant_fp8 = emit_dequant_matmul(&mk_dq(QuantFormat::Fp8E4M3), &profile)?;
        let flash_attn_kv = emit_flash_attn_kv(
            &FlashAttnKvConfig {
                num_heads: cfg.num_heads,
                num_kv_heads: cfg.num_kv_heads,
                head_dim: cfg.head_dim,
                seq_len: cfg.seq_len,
                tile_kv: cfg.tile_kv,
                causal: true,
            },
            &profile,
        )?;
        let fused_olora = emit_fused_olora(
            &FusedOloraConfig {
                m: cfg.m,
                n: cfg.n,
                k: cfg.k,
                rank: cfg.olora_rank,
                base_format: QuantFormat::Int4,
                group_size: cfg.group_size,
            },
            &profile,
        )?;
        let parts = [
            &dequant_int4.telemetry,
            &dequant_int8.telemetry,
            &dequant_fp8.telemetry,
            &flash_attn_kv.telemetry,
            &fused_olora.telemetry,
        ];
        let total_telemetry = TelemetryEstimate {
            estimated_cycles: parts.iter().fold(0u64, |a, t| a.saturating_add(t.estimated_cycles)),
            estimated_bytes: parts.iter().fold(0u64, |a, t| a.saturating_add(t.estimated_bytes)),
            est_joules_per_token: parts.iter().map(|t| t.est_joules_per_token).sum(),
            used_subgroup_matrix: parts.iter().any(|t| t.used_subgroup_matrix),
            used_f16: parts.iter().any(|t| t.used_f16),
        };
        Ok(Self {
            profile,
            dequant_int4,
            dequant_int8,
            dequant_fp8,
            flash_attn_kv,
            fused_olora,
            total_telemetry,
        })
    }
}

pub(super) fn coopmat_shape_for(m: u32, n: u32, k: u32, use_f16: bool) -> crate::emit::CoopMatShape {
    if use_f16 {
        crate::emit::CoopMatShape::f16_16x16x16(m, n, k)
    } else {
        crate::emit::CoopMatShape::f32_8x8x8(m, n, k)
    }
}

pub(super) fn maybe_emit_coopmat_tile(
    profile: &AnvilCapabilityProfile,
    shape: &crate::emit::CoopMatShape,
) -> Result<(Option<String>, Option<ValidationReport>, Option<SubgroupMatrixDescriptor>), ForgeError> {
    if !profile.has_coopmat || !crate::emit::should_use_coopmat(shape) {
        return Ok((None, None, None));
    }
    let use_f16 = matches!(shape.a_type, crate::ir::DType::F16);
    let src = if use_f16 {
        crate::emit::matmul_tc_f16_16x16_wgsl()
    } else {
        crate::emit::matmul_tc_wgsl()
    };
    let rep = validate_p64_wgsl(&src, profile)?;
    let dtype_name = if use_f16 { "f16" } else { "f32" };
    let desc = SubgroupMatrixDescriptor {
        extension: "etalon_cooperative_matrix",
        intrinsic: "coopMultiplyAdd",
        m: shape.tile_m,
        n: shape.tile_n,
        k: shape.tile_k,
        lhs_dtype: dtype_name,
        rhs_dtype: dtype_name,
        acc_dtype: "f32",
        subgroup_width: profile.subgroup_width,
        slm_bytes_used: 0,
    };
    Ok((Some(src), Some(rep), Some(desc)))
}

pub fn validate_p64_wgsl(
    source: &str,
    profile: &AnvilCapabilityProfile,
) -> Result<ValidationReport, ForgeError> {
    let module = prism::front::wgsl::parse_str(source)
        .map_err(|err| ForgeError::WgslParse(err.emit_to_string(source)))?;
    let mut caps = prism::valid::Capabilities::empty();
    if profile.has_f16 {
        caps |= prism::valid::Capabilities::SHADER_FLOAT16;
        if profile.subgroup_width >= 16 {
            caps |= prism::valid::Capabilities::SUBGROUP;
        }
    }
    if profile.has_coopmat {
        caps |= prism::valid::Capabilities::COOPERATIVE_MATRIX;
    }
    let mut validator = prism::valid::Validator::new(prism::valid::ValidationFlags::all(), caps);
    validator
        .validate(&module)
        .map_err(|err| ForgeError::WgslValidation(format!("{err:?}")))?;
    let mut entry_points: Vec<String> = module.entry_points.iter().map(|e| e.name.clone()).collect();
    entry_points.sort();
    let binding_count = module.global_variables.iter().filter(|(_, v)| v.binding.is_some()).count();
    Ok(ValidationReport {
        source_hash: blake3::hash(source.as_bytes()).to_hex().to_string(),
        entry_points,
        binding_count,
        prism_validated: true,
        native_tool_validated: None,
    })
}

// `used_coopmat` models the companion dense cooperative-matrix tile kernel rather than the scalar dequant loop.
pub(super) fn estimate_telemetry(
    flops: u64,
    bytes: u64,
    profile: &AnvilCapabilityProfile,
    used_f16: bool,
    used_subgroups: bool,
    used_coopmat: bool,
) -> TelemetryEstimate {
    let flops_per_cycle: f64 = match (used_coopmat, used_f16, used_subgroups) {
        (true, true, _) => 256.0,
        (true, false, _) => 128.0,
        (false, true, true) => 96.0,
        (false, true, false) => 64.0,
        (false, false, _) => 32.0,
    };
    let bytes_per_cycle = (profile.subgroup_width.max(16) as f64) * 2.0;
    let compute_cycles = (flops as f64 / flops_per_cycle).ceil() as u64;
    let mem_cycles = (bytes as f64 / bytes_per_cycle).ceil() as u64;
    let pj_per_flop = if used_coopmat {
        0.4
    } else if used_f16 && used_subgroups {
        0.7
    } else if used_f16 {
        0.9
    } else {
        1.8
    };
    let pj_per_byte = if profile.tbdr_tile_budget > 0 { 5.5 } else { 8.0 };
    TelemetryEstimate {
        estimated_cycles: compute_cycles.max(mem_cycles).max(1),
        estimated_bytes: bytes,
        est_joules_per_token: (flops as f64 * pj_per_flop + bytes as f64 * pj_per_byte) * 1.0e-12,
        used_subgroup_matrix: used_coopmat,
        used_f16,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn synthesizes_and_prism_validates_all_profiles() {
        let decode_cfg = P64SuiteConfig::default();
        let profiles = [
            AnvilCapabilityProfile::webgpu_baseline(),
            AnvilCapabilityProfile::adreno_tbdr(),
            AnvilCapabilityProfile::apple_class(),
            AnvilCapabilityProfile::rdna_class(),
        ];
        let mut suites = Vec::new();
        for profile in profiles {
            let suite = P64FusedKernelSuite::synthesize(profile, &decode_cfg).unwrap();
            let kernels = [
                &suite.dequant_int4,
                &suite.dequant_int8,
                &suite.dequant_fp8,
                &suite.flash_attn_kv,
                &suite.fused_olora,
            ];
            for k in kernels {
                assert!(k.validation.prism_validated, "{} failed validation", k.name);
                assert!(k.slm_bytes_used <= profile.slm_bytes, "{} exceeded SLM", k.name);
                assert_eq!(k.telemetry.used_f16, profile.has_f16);
                assert!(!k.telemetry.used_subgroup_matrix);
                assert!(k.coopmat_tile_wgsl.is_none());
                assert!(k.subgroup_matrix_descriptor.is_none());
            }
            assert!(!suite.total_telemetry.used_subgroup_matrix);
            suites.push(suite);
        }

        let base = &suites[0];
        assert!(!base.dequant_int4.wgsl_source.contains("enable f16;"));
        assert!(!base.dequant_int4.wgsl_source.contains("enable subgroups;"));
        assert!(!base.flash_attn_kv.wgsl_source.contains("enable subgroups;"));
        let rdna = &suites[3];
        assert!(rdna.dequant_int4.wgsl_source.contains("enable f16;"));
        assert!(rdna.flash_attn_kv.wgsl_source.contains("subgroupBroadcast"));
        assert!(rdna.fused_olora.wgsl_source.contains("subgroupAdd"));
        assert!(rdna.total_telemetry.estimated_cycles < base.total_telemetry.estimated_cycles);
        assert!(rdna.total_telemetry.est_joules_per_token < base.total_telemetry.est_joules_per_token);

        let m4 = P64FusedKernelSuite::synthesize(
            AnvilCapabilityProfile::rdna_class(),
            &P64SuiteConfig { m: 4, ..decode_cfg },
        )
        .unwrap();
        assert!(!m4.dequant_int4.telemetry.used_subgroup_matrix);
        assert!(m4.dequant_int4.coopmat_tile_wgsl.is_none());

        let prefill_cfg = P64SuiteConfig { m: 16, ..decode_cfg };
        let prefill_rdna =
            P64FusedKernelSuite::synthesize(AnvilCapabilityProfile::rdna_class(), &prefill_cfg)
                .unwrap();
        let coop_src = prefill_rdna.dequant_int4.coopmat_tile_wgsl.as_deref().unwrap();
        let desc = prefill_rdna.dequant_int4.subgroup_matrix_descriptor.as_ref().unwrap();
        assert!(prefill_rdna.dequant_int4.telemetry.used_subgroup_matrix);
        assert!(prefill_rdna.dequant_int4.coopmat_validation.as_ref().unwrap().prism_validated);
        assert!(coop_src.contains(desc.extension));
        assert!(coop_src.contains(desc.intrinsic));
        assert!(coop_src.contains(desc.lhs_dtype));
        assert!(coop_src.contains(desc.rhs_dtype));
        assert!(coop_src.contains(desc.acc_dtype));
        assert_eq!((desc.extension, desc.intrinsic), ("etalon_cooperative_matrix", "coopMultiplyAdd"));
        assert_eq!((desc.lhs_dtype, desc.rhs_dtype, desc.acc_dtype), ("f16", "f16", "f32"));
        assert_eq!(desc.slm_bytes_used, 0);
        assert!(!prefill_rdna.flash_attn_kv.telemetry.used_subgroup_matrix);
        assert!(prefill_rdna.fused_olora.telemetry.used_subgroup_matrix);

        let prefill_apple =
            P64FusedKernelSuite::synthesize(AnvilCapabilityProfile::apple_class(), &prefill_cfg)
                .unwrap();
        assert!(!prefill_apple.dequant_int4.telemetry.used_subgroup_matrix);
        assert!(prefill_apple.dequant_int4.coopmat_tile_wgsl.is_none());
        assert!(
            prefill_rdna.dequant_int4.telemetry.estimated_cycles
                < prefill_apple.dequant_int4.telemetry.estimated_cycles
        );
    }

    #[test]
    fn dequant_matmul_oracles_match_unfused_references() {
        let (m, n, k, gs) = (3u32, 7u32, 64u32, 32u32);
        let activations: Vec<f32> = (0..(m * k) as usize).map(|i| (i as f32 * 0.13).sin() * 1.5).collect();
        let scales: Vec<f32> = (0..(n * (k / gs)) as usize).map(|i| 0.05 + (i % 5) as f32 * 0.03).collect();

        let int4_vals: Vec<i8> = (0..(n * k) as usize).map(|i| ((i as i32 * 7) % 16 - 8) as i8).collect();
        let int4_packed = pack_int4_weights(&int4_vals).unwrap();
        let cfg4 = DequantMatmulConfig { m, n, k, group_size: gs, format: QuantFormat::Int4 };
        for (a, b) in cpu_dequant_matmul_oracle(&cfg4, &activations, &int4_packed, &scales)
            .unwrap()
            .iter()
            .zip(cpu_dequant_matmul_unfused_ref(&cfg4, &activations, &int4_packed, &scales).unwrap())
        {
            assert!((a - b).abs() < 1e-4, "int4 mismatch: {a} vs {b}");
        }

        let int8_vals: Vec<i8> = (0..(n * k) as usize).map(|i| ((i as i32 * 29) % 255 - 127) as i8).collect();
        let int8_packed = pack_int8_weights(&int8_vals).unwrap();
        let cfg8 = DequantMatmulConfig { m, n, k, group_size: gs, format: QuantFormat::Int8 };
        for (a, b) in cpu_dequant_matmul_oracle(&cfg8, &activations, &int8_packed, &scales)
            .unwrap()
            .iter()
            .zip(cpu_dequant_matmul_unfused_ref(&cfg8, &activations, &int8_packed, &scales).unwrap())
        {
            assert!((a - b).abs() < 1e-3, "int8 mismatch: {a} vs {b}");
        }

        let fp8_bytes: Vec<u8> = (0..(n * k) as usize).map(|i| (i * 37) as u8).collect();
        let fp8_packed = pack_fp8_e4m3_weights(&fp8_bytes).unwrap();
        let cfgf = DequantMatmulConfig { m, n, k, group_size: gs, format: QuantFormat::Fp8E4M3 };
        for (a, b) in cpu_dequant_matmul_oracle(&cfgf, &activations, &fp8_packed, &scales)
            .unwrap()
            .iter()
            .zip(cpu_dequant_matmul_unfused_ref(&cfgf, &activations, &fp8_packed, &scales).unwrap())
        {
            assert!((a - b).abs() < 1e-2, "fp8 mismatch: {a} vs {b}");
        }
        assert_eq!((fp8_e4m3_to_f32(0x7F), fp8_e4m3_to_f32(0xFF)), (0.0, 0.0));
    }

    #[test]
    fn flash_attn_online_softmax_matches_naive_f64_with_extreme_logits() {
        let cfg = FlashAttnKvConfig {
            num_heads: 4,
            num_kv_heads: 2,
            head_dim: 16,
            seq_len: 37,
            tile_kv: 8,
            causal: true,
        };
        let q: Vec<f32> = (0..(cfg.num_heads * cfg.head_dim) as usize)
            .map(|i| (i as f32 * 0.31).cos() * 4.0)
            .collect();
        let mut k = vec![0.0f32; (cfg.num_kv_heads * cfg.seq_len * cfg.head_dim) as usize];
        let v: Vec<f32> = (0..k.len()).map(|i| (i as f32 * 0.07).cos() * 3.0).collect();
        for (i, slot) in k.iter_mut().enumerate() {
            *slot = (i as f32 * 0.17).sin() * 2.0 + if i % 97 == 0 { 20.0 } else { 0.0 };
        }
        let scale = 1.0 / (cfg.head_dim as f32).sqrt();
        let online = cpu_flash_attn_kv_oracle(&cfg, &q, &k, &v, scale).unwrap();
        let naive = cpu_flash_attn_kv_naive_ref(&cfg, &q, &k, &v, scale).unwrap();
        for (a, b) in online.iter().zip(&naive) {
            assert!(a.is_finite() && (f64::from(*a) - b).abs() < 1e-4, "attn mismatch: {a} vs {b}");
        }
    }

    #[test]
    fn fused_olora_oracle_matches_unfused_reference() {
        let cfg = FusedOloraConfig {
            m: 2,
            n: 5,
            k: 64,
            rank: 8,
            base_format: QuantFormat::Int4,
            group_size: 32,
        };
        let activations: Vec<f32> = (0..(cfg.m * cfg.k) as usize).map(|i| (i as f32 * 0.19).sin()).collect();
        let w_vals: Vec<i8> = (0..(cfg.n * cfg.k) as usize).map(|i| ((i as i32 * 5) % 16 - 8) as i8).collect();
        let w_packed = pack_int4_weights(&w_vals).unwrap();
        let scales: Vec<f32> = (0..(cfg.n * (cfg.k / cfg.group_size)) as usize)
            .map(|i| 0.04 + (i % 4) as f32 * 0.02)
            .collect();
        let lora_a: Vec<f32> = (0..(cfg.rank * cfg.k) as usize).map(|i| (i as f32 * 0.11).cos() * 0.25).collect();
        let lora_b: Vec<f32> = (0..(cfg.n * cfg.rank) as usize).map(|i| (i as f32 * 0.23).sin() * 0.25).collect();
        let fused = cpu_fused_olora_oracle(&cfg, &activations, &w_packed, &scales, &lora_a, &lora_b, 0.5).unwrap();
        let unfused = cpu_unfused_olora_ref(&cfg, &activations, &w_packed, &scales, &lora_a, &lora_b, 0.5).unwrap();
        for (a, b) in fused.iter().zip(&unfused) {
            assert!((a - b).abs() < 1e-4, "olora mismatch: {a} vs {b}");
        }
    }
}
