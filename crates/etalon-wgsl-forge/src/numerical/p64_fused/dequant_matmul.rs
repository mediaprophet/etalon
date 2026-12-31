//! Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.
//! Register-fused INT4/INT8/FP8 (E4M3) dequant-matmul WGSL emitter and CPU oracle.

use crate::anvil_profile::AnvilCapabilityProfile;
use crate::numerical::ForgeError;

use super::{
    estimate_telemetry, validate_p64_wgsl, SubgroupMatrixDescriptor, SynthesizedP64Kernel,
};

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum QuantFormat {
    Int4,
    Int8,
    Fp8E4M3,
}

impl QuantFormat {
    pub const fn elems_per_u32(self) -> u32 {
        match self {
            Self::Int4 => 8,
            Self::Int8 | Self::Fp8E4M3 => 4,
        }
    }

    pub const fn bytes_per_elem(self) -> f64 {
        match self {
            Self::Int4 => 0.5,
            Self::Int8 | Self::Fp8E4M3 => 1.0,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::Int4 => "int4",
            Self::Int8 => "int8",
            Self::Fp8E4M3 => "fp8_e4m3",
        }
    }

    pub const fn entry_point(self) -> &'static str {
        match self {
            Self::Int4 => "p64_dequant_matmul_int4",
            Self::Int8 => "p64_dequant_matmul_int8",
            Self::Fp8E4M3 => "p64_dequant_matmul_fp8_e4m3",
        }
    }

    pub const fn unpack_wgsl(self) -> &'static str {
        match self {
            Self::Int4 => {
                "fn unpack_weight(word: u32, lane: u32) -> f32 {\n    let nib = (word >> (lane * 4u)) & 0xFu;\n    return f32(i32(nib) - 8);\n}"
            }
            Self::Int8 => {
                "fn unpack_weight(word: u32, lane: u32) -> f32 {\n    let b = (word >> (lane * 8u)) & 0xFFu;\n    let s = select(i32(b), i32(b) - 256, b >= 128u);\n    return f32(s);\n}"
            }
            Self::Fp8E4M3 => {
                "fn unpack_weight(word: u32, lane: u32) -> f32 {\n    let byte = (word >> (lane * 8u)) & 0xFFu;\n    let sign = select(1.0, -1.0, (byte & 0x80u) != 0u);\n    let exp = (byte >> 3u) & 0x0Fu;\n    let mant = byte & 0x07u;\n    if (exp == 0u) {\n        return sign * (1.0 / 64.0) * (f32(mant) * 0.125);\n    }\n    if (exp == 15u && mant == 7u) {\n        return 0.0;\n    }\n    return sign * exp2(f32(i32(exp) - 7)) * (1.0 + f32(mant) * 0.125);\n}"
            }
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct DequantMatmulConfig {
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub group_size: u32,
    pub format: QuantFormat,
}

impl DequantMatmulConfig {
    pub fn validate(&self) -> Result<(), ForgeError> {
        let epw = self.format.elems_per_u32();
        if self.m == 0 || self.n == 0 || self.k == 0 || self.group_size == 0 {
            return Err(ForgeError::InvalidSchedule("dequant matmul dimensions and group_size must be non-zero".into()));
        }
        if !self.k.is_multiple_of(self.group_size) || !self.k.is_multiple_of(epw) {
            return Err(ForgeError::InvalidSchedule("dequant matmul k must be divisible by group_size and packed word width".into()));
        }
        Ok(())
    }
}

#[inline]
pub fn fp8_e4m3_to_f32(byte: u8) -> f32 {
    let sign = if (byte & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = ((byte >> 3) & 0x0F) as i32;
    let mant = (byte & 0x07) as f32;
    if exp == 0 {
        sign * (1.0 / 64.0) * (mant * 0.125)
    } else if exp == 15 && (byte & 0x07) == 0x07 {
        0.0
    } else {
        sign * f32::from_bits(((exp + 120) as u32) << 23) * (1.0 + mant * 0.125)
    }
}

pub fn pack_int4_weights(values: &[i8]) -> Result<Vec<u32>, ForgeError> {
    if !values.len().is_multiple_of(8) {
        return Err(ForgeError::InvalidKernel("INT4 packed weight count must be a multiple of 8".into()));
    }
    let mut out = Vec::with_capacity(values.len() / 8);
    for chunk in values.chunks_exact(8) {
        let mut word = 0u32;
        for (lane, &v) in chunk.iter().enumerate() {
            if !(-8..=7).contains(&v) {
                return Err(ForgeError::InvalidKernel("INT4 weight value outside [-8, 7]".into()));
            }
            word |= (((v + 8) as u32) & 0x0F) << (lane * 4);
        }
        out.push(word);
    }
    Ok(out)
}

pub fn pack_int8_weights(values: &[i8]) -> Result<Vec<u32>, ForgeError> {
    if !values.len().is_multiple_of(4) {
        return Err(ForgeError::InvalidKernel("INT8 packed weight count must be a multiple of 4".into()));
    }
    Ok(values
        .chunks_exact(4)
        .map(|c| c.iter().enumerate().fold(0u32, |w, (l, &v)| w | ((v as u8 as u32) << (l * 8))))
        .collect())
}

pub fn pack_fp8_e4m3_weights(bytes: &[u8]) -> Result<Vec<u32>, ForgeError> {
    if !bytes.len().is_multiple_of(4) {
        return Err(ForgeError::InvalidKernel("FP8 packed weight count must be a multiple of 4".into()));
    }
    Ok(bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

#[inline]
pub fn unpack_weight_cpu(format: QuantFormat, word: u32, lane: usize) -> f32 {
    match format {
        QuantFormat::Int4 => (((word >> (lane * 4)) & 0x0F) as i32 - 8) as f32,
        QuantFormat::Int8 => ((word >> (lane * 8)) & 0xFF) as u8 as i8 as f32,
        QuantFormat::Fp8E4M3 => fp8_e4m3_to_f32(((word >> (lane * 8)) & 0xFF) as u8),
    }
}

pub(super) fn choose_tile_k(profile: &AnvilCapabilityProfile) -> u32 {
    let elem_bytes = if profile.has_f16 { 2u32 } else { 4u32 };
    let max_elems = (profile.slm_bytes / 4) / elem_bytes;
    if max_elems >= 128 && profile.subgroup_width >= 32 {
        128
    } else if max_elems >= 64 {
        64
    } else {
        32
    }
}

pub fn emit_dequant_matmul(
    config: &DequantMatmulConfig,
    profile: &AnvilCapabilityProfile,
) -> Result<SynthesizedP64Kernel, ForgeError> {
    config.validate()?;
    if !profile.is_valid() {
        return Err(ForgeError::InvalidSchedule(
            "invalid AnvilCapabilityProfile".into(),
        ));
    }
    let use_f16 = profile.has_f16;
    let use_subgroups = use_f16 && profile.subgroup_width >= 16;
    let tile_k = choose_tile_k(profile);
    let wg_size = if profile.subgroup_width >= 32 { 64u32 } else { 32u32 };
    let epw = config.format.elems_per_u32();
    let shift = if epw == 8 { 3u32 } else { 2u32 };
    let mask = epw - 1;
    let slm_bytes_used = if use_f16 { tile_k * 2 } else { tile_k * 4 };
    if slm_bytes_used > profile.slm_bytes {
        return Err(ForgeError::InvalidSchedule(
            "dequant matmul tile exceeds SLM budget".into(),
        ));
    }

    let mut header = String::new();
    if use_f16 {
        header.push_str("enable f16;\n");
    }
    if use_subgroups {
        header.push_str("enable subgroups;\n");
    }
    let x_tile_decl = if use_f16 {
        format!(
            "const TILE_K: u32 = {tile_k}u;\nconst TILE_K_VEC4: u32 = {}u;\nvar<workgroup> x_tile: array<vec4<f16>, TILE_K_VEC4>;",
            tile_k / 4
        )
    } else {
        format!("const TILE_K: u32 = {tile_k}u;\nvar<workgroup> x_tile: array<f32, TILE_K>;")
    };
    let load_body = if use_f16 {
        r#"    var lv: u32 = tid;
    while (lv < TILE_K_VEC4) {
        let base_k = kt + lv * 4u;
        var v0: f32 = 0.0;
        var v1: f32 = 0.0;
        var v2: f32 = 0.0;
        var v3: f32 = 0.0;
        if (row < params.m) {
            let row_off = row * params.k;
            if (base_k < params.k) { v0 = activations[row_off + base_k]; }
            if (base_k + 1u < params.k) { v1 = activations[row_off + base_k + 1u]; }
            if (base_k + 2u < params.k) { v2 = activations[row_off + base_k + 2u]; }
            if (base_k + 3u < params.k) { v3 = activations[row_off + base_k + 3u]; }
        }
        x_tile[lv] = vec4<f16>(f16(v0), f16(v1), f16(v2), f16(v3));
        lv = lv + WG_SIZE;
    }"#
    } else {
        r#"    var lt: u32 = tid;
    while (lt < TILE_K) {
        let k_idx = kt + lt;
        if (row < params.m && k_idx < params.k) {
            x_tile[lt] = activations[row * params.k + k_idx];
        } else {
            x_tile[lt] = 0.0;
        }
        lt = lt + WG_SIZE;
    }"#
    };
    let x_read = if use_f16 {
        "f32(x_tile[t >> 2u][t & 3u])"
    } else {
        "x_tile[t]"
    };
    let sg_builtins = if use_subgroups {
        ",\n    @builtin(subgroup_invocation_id) sg_lane: u32,"
    } else {
        ","
    };
    let inner_loop = if use_subgroups {
        format!(
            r#"        var k_sub: u32 = 0u;
        while (k_sub < tile_end) {{
            var x_v: vec4<f32> = vec4<f32>(0.0);
            let vec_idx = (k_sub >> 2u) + (sg_lane & 3u);
            if (vec_idx < TILE_K_VEC4) {{
                x_v = vec4<f32>(x_tile[vec_idx]);
            }}
            let b0 = subgroupBroadcast(x_v, 0u);
            let b1 = subgroupBroadcast(x_v, 1u);
            let b2 = subgroupBroadcast(x_v, 2u);
            let b3 = subgroupBroadcast(x_v, 3u);
            if (in_bounds) {{
                let xs = array<vec4<f32>, 4>(b0, b1, b2, b3);
                for (var vi: u32 = 0u; vi < 4u; vi = vi + 1u) {{
                    let bv = xs[vi];
                    let elems = array<f32, 4>(bv.x, bv.y, bv.z, bv.w);
                    for (var c: u32 = 0u; c < 4u; c = c + 1u) {{
                        let t = k_sub + vi * 4u + c;
                        if (t < tile_end) {{
                            let k_idx = kt + t;
                            let g_idx = k_idx / params.group_size;
                            if (g_idx != last_group) {{
                                last_group = g_idx;
                                cur_scale = scales[s_row_off + g_idx];
                            }}
                            let word = weights_packed[w_row_off + (k_idx >> {shift}u)];
                            acc = acc + elems[c] * unpack_weight(word, k_idx & {mask}u) * cur_scale;
                        }}
                    }}
                }}
            }}
            k_sub = k_sub + 16u;
        }}"#
        )
    } else {
        format!(
            r#"        if (in_bounds) {{
            for (var t: u32 = 0u; t < tile_end; t = t + 1u) {{
                let k_idx = kt + t;
                let g_idx = k_idx / params.group_size;
                if (g_idx != last_group) {{
                    last_group = g_idx;
                    cur_scale = scales[s_row_off + g_idx];
                }}
                let word = weights_packed[w_row_off + (k_idx >> {shift}u)];
                let w = unpack_weight(word, k_idx & {mask}u) * cur_scale;
                acc = acc + ({x_read}) * w;
            }}
        }}"#
        )
    };
    let wgsl_source = format!(
        r#"{header}struct DequantMatmulParams {{
    m: u32,
    n: u32,
    k: u32,
    group_size: u32,
}}

@group(0) @binding(0) var<uniform> params: DequantMatmulParams;
@group(0) @binding(1) var<storage, read> activations: array<f32>;
@group(0) @binding(2) var<storage, read> weights_packed: array<u32>;
@group(0) @binding(3) var<storage, read> scales: array<f32>;
@group(0) @binding(4) var<storage, read_write> output: array<f32>;

const WG_SIZE: u32 = {wg_size}u;
{x_tile_decl}

{unpack_fn}

@compute @workgroup_size({wg_size})
fn {entry}(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>{sg_builtins}
) {{
    let row = wid.x;
    let tid = lid.x;
    let col = wid.y * WG_SIZE + tid;
    let words_per_row = params.k >> {shift}u;
    let groups_per_row = params.k / params.group_size;
    let w_row_off = col * words_per_row;
    let s_row_off = col * groups_per_row;
    let in_bounds = (row < params.m) && (col < params.n);
    var acc: f32 = 0.0;

    for (var kt: u32 = 0u; kt < params.k; kt = kt + TILE_K) {{
{load_body}
        workgroupBarrier();
        let tile_end = min(TILE_K, params.k - kt);
        var last_group: u32 = 0xFFFFFFFFu;
        var cur_scale: f32 = 0.0;
{inner_loop}
        workgroupBarrier();
    }}

    if (in_bounds) {{
        output[row * params.n + col] = acc;
    }}
}}
"#,
        unpack_fn = config.format.unpack_wgsl(),
        entry = config.format.entry_point(),
    );

    let validation = validate_p64_wgsl(&wgsl_source, profile)?;
    let (coopmat_tile_wgsl, coopmat_validation) = if profile.has_coopmat {
        let src = if use_f16 {
            crate::emit::matmul_tc_f16_16x16_wgsl()
        } else {
            crate::emit::matmul_tc_wgsl()
        };
        let rep = validate_p64_wgsl(&src, profile)?;
        (Some(src), Some(rep))
    } else {
        (None, None)
    };
    let subgroup_matrix_descriptor = profile.has_subgroup_matrix.then_some(SubgroupMatrixDescriptor {
        extension: if profile.has_coopmat {
            "etalon_cooperative_matrix"
        } else {
            "chromium_experimental_subgroup_matrix"
        },
        intrinsic: "subgroupMatrixMultiplyAccumulate",
        m: if use_f16 { 16 } else { 8 },
        n: if use_f16 { 16 } else { 8 },
        k: if use_f16 { 16 } else { 8 },
        lhs_dtype: if use_f16 { "f16" } else { "f32" },
        rhs_dtype: config.format.name(),
        acc_dtype: "f32",
        subgroup_width: profile.subgroup_width,
        slm_bytes_used,
    });

    let m = u64::from(config.m);
    let n = u64::from(config.n);
    let k = u64::from(config.k);
    let flops = 2 * m * n * k;
    let w_bytes = ((n * k) as f64 * config.format.bytes_per_elem()) as u64;
    let scale_bytes = (n * (k / u64::from(config.group_size))) * 4;
    let x_bytes = m * k * 4;
    let out_bytes = m * n * 4;
    let telemetry = estimate_telemetry(flops, w_bytes + scale_bytes + x_bytes + out_bytes, profile);

    Ok(SynthesizedP64Kernel {
        name: match config.format {
            QuantFormat::Int4 => "p64_dequant_matmul_int4",
            QuantFormat::Int8 => "p64_dequant_matmul_int8",
            QuantFormat::Fp8E4M3 => "p64_dequant_matmul_fp8_e4m3",
        },
        entry_point: config.format.entry_point(),
        wgsl_source,
        coopmat_tile_wgsl,
        subgroup_matrix_descriptor,
        slm_bytes_used,
        validation,
        coopmat_validation,
        telemetry,
    })
}

pub fn cpu_dequant_matmul_oracle(
    config: &DequantMatmulConfig,
    activations: &[f32],
    weights_packed: &[u32],
    scales: &[f32],
) -> Result<Vec<f32>, ForgeError> {
    config.validate()?;
    let (m, n, k, gs) = (
        config.m as usize,
        config.n as usize,
        config.k as usize,
        config.group_size as usize,
    );
    let epw = config.format.elems_per_u32() as usize;
    let words_per_row = k / epw;
    let groups_per_row = k / gs;
    if activations.len() < m * k
        || weights_packed.len() < n * words_per_row
        || scales.len() < n * groups_per_row
    {
        return Err(ForgeError::InvalidKernel(
            "dequant matmul oracle input buffer too small".into(),
        ));
    }
    let mut out = vec![0.0f32; m * n];
    for row in 0..m {
        let x_row = &activations[row * k..(row + 1) * k];
        for col in 0..n {
            let w_row = &weights_packed[col * words_per_row..(col + 1) * words_per_row];
            let s_row = &scales[col * groups_per_row..(col + 1) * groups_per_row];
            let mut acc = 0.0f32;
            for (g, &sc) in s_row.iter().enumerate() {
                let start = g * gs;
                let mut g_acc = 0.0f32;
                for i in start..start + gs {
                    let word = w_row[i / epw];
                    let w = unpack_weight_cpu(config.format, word, i % epw);
                    g_acc += x_row[i] * w;
                }
                acc += g_acc * sc;
            }
            out[row * n + col] = acc;
        }
    }
    Ok(out)
}

pub fn cpu_dequant_matmul_unfused_ref(
    config: &DequantMatmulConfig,
    activations: &[f32],
    weights_packed: &[u32],
    scales: &[f32],
) -> Result<Vec<f32>, ForgeError> {
    config.validate()?;
    let (m, n, k, gs) = (
        config.m as usize,
        config.n as usize,
        config.k as usize,
        config.group_size as usize,
    );
    let epw = config.format.elems_per_u32() as usize;
    let words_per_row = k / epw;
    let groups_per_row = k / gs;
    if activations.len() < m * k
        || weights_packed.len() < n * words_per_row
        || scales.len() < n * groups_per_row
    {
        return Err(ForgeError::InvalidKernel(
            "dequant matmul reference input buffer too small".into(),
        ));
    }
    let mut dense = vec![0.0f32; n * k];
    for col in 0..n {
        for i in 0..k {
            let word = weights_packed[col * words_per_row + i / epw];
            let sc = scales[col * groups_per_row + i / gs];
            dense[col * k + i] = unpack_weight_cpu(config.format, word, i % epw) * sc;
        }
    }
    let mut out = vec![0.0f32; m * n];
    for row in 0..m {
        for col in 0..n {
            let mut acc = 0.0f64;
            for i in 0..k {
                acc += f64::from(activations[row * k + i]) * f64::from(dense[col * k + i]);
            }
            out[row * n + col] = acc as f32;
        }
    }
    Ok(out)
}
