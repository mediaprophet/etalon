//! Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.
//! Single-pass fused base + O-LoRA adapter WGSL emitter and CPU oracle.

use crate::anvil_profile::AnvilCapabilityProfile;
use crate::numerical::ForgeError;

use super::dequant_matmul::{choose_tile_k, unpack_weight_cpu, QuantFormat};
use super::{
    estimate_telemetry, validate_p64_wgsl, SubgroupMatrixDescriptor, SynthesizedP64Kernel,
};

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct FusedOloraConfig {
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub rank: u32,
    pub base_format: QuantFormat,
    pub group_size: u32,
}

impl FusedOloraConfig {
    pub fn validate(&self) -> Result<(), ForgeError> {
        let epw = self.base_format.elems_per_u32();
        if self.m == 0 || self.n == 0 || self.k == 0 || self.rank == 0 || self.group_size == 0 {
            return Err(ForgeError::InvalidSchedule(
                "fused O-LoRA dimensions, rank, and group_size must be non-zero".into(),
            ));
        }
        if self.rank > 128 {
            return Err(ForgeError::InvalidSchedule(
                "fused O-LoRA rank must be <= 128".into(),
            ));
        }
        if !self.k.is_multiple_of(self.group_size) || !self.k.is_multiple_of(epw) {
            return Err(ForgeError::InvalidSchedule(
                "fused O-LoRA k must be divisible by group_size and packed word width".into(),
            ));
        }
        Ok(())
    }
}

pub fn emit_fused_olora(
    config: &FusedOloraConfig,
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
    let wg_size = if profile.subgroup_width >= 32 { 64u32 } else { 32u32 };
    let tile_k = choose_tile_k(profile);
    let rank = config.rank;
    let epw = config.base_format.elems_per_u32();
    let shift = if epw == 8 { 3u32 } else { 2u32 };
    let mask = epw - 1;
    let x_slm_bytes = if use_f16 { tile_k * 2 } else { tile_k * 4 };
    let slm_bytes_used = x_slm_bytes + rank * 4 + wg_size * 4;
    if slm_bytes_used > profile.slm_bytes {
        return Err(ForgeError::InvalidSchedule(
            "fused O-LoRA SLM usage exceeds profile limit".into(),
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
        r#"        var lv: u32 = tid;
        while (lv < TILE_K_VEC4) {
            let bk = kt + lv * 4u;
            var v0: f32 = 0.0;
            var v1: f32 = 0.0;
            var v2: f32 = 0.0;
            var v3: f32 = 0.0;
            if (batch < params.m) {
                let x_off = batch * params.k;
                if (bk < params.k) { v0 = activations[x_off + bk]; }
                if (bk + 1u < params.k) { v1 = activations[x_off + bk + 1u]; }
                if (bk + 2u < params.k) { v2 = activations[x_off + bk + 2u]; }
                if (bk + 3u < params.k) { v3 = activations[x_off + bk + 3u]; }
            }
            x_tile[lv] = vec4<f16>(f16(v0), f16(v1), f16(v2), f16(v3));
            lv = lv + WG_SIZE;
        }"#
    } else {
        r#"        var lt: u32 = tid;
        while (lt < TILE_K) {
            let k_idx = kt + lt;
            if (batch < params.m && k_idx < params.k) {
                x_tile[lt] = activations[batch * params.k + k_idx];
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
    let sg_builtin = if use_subgroups {
        ",\n    @builtin(subgroup_size) sg_size: u32,"
    } else {
        ","
    };
    let reduce_base = if use_subgroups {
        r#"    let sg_base = subgroupAdd(base_partial);
    red_buf[tid] = sg_base;
    workgroupBarrier();
    var base_total: f32 = 0.0;
    for (var s: u32 = 0u; s < WG_SIZE; s = s + sg_size) {
        base_total = base_total + red_buf[s];
    }
    base_total = subgroupBroadcast(base_total, 0u);"#
    } else {
        r#"    red_buf[tid] = base_partial;
    workgroupBarrier();
    var stride: u32 = WG_SIZE >> 1u;
    while (stride > 0u) {
        if (tid < stride) {
            red_buf[tid] = red_buf[tid] + red_buf[tid + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    let base_total = red_buf[0];"#
    };

    let wgsl_source = format!(
        r#"{header}struct FusedOloraParams {{
    m: u32,
    n: u32,
    k: u32,
    rank: u32,
    group_size: u32,
    scale: f32,
    _pad0: u32,
    _pad1: u32,
}}

@group(0) @binding(0) var<uniform> params: FusedOloraParams;
@group(0) @binding(1) var<storage, read> activations: array<f32>;
@group(0) @binding(2) var<storage, read> w_base_packed: array<u32>;
@group(0) @binding(3) var<storage, read> w_scales: array<f32>;
@group(0) @binding(4) var<storage, read> lora_a: array<f32>;
@group(0) @binding(5) var<storage, read> lora_b: array<f32>;
@group(0) @binding(6) var<storage, read_write> output: array<f32>;

const WG_SIZE: u32 = {wg_size}u;
const RANK: u32 = {rank}u;
{x_tile_decl}
var<workgroup> lora_z: array<f32, RANK>;
var<workgroup> red_buf: array<f32, WG_SIZE>;

{unpack_fn}

@compute @workgroup_size({wg_size})
fn fused_base_olora(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>{sg_builtin}
) {{
    let batch = wid.x;
    let out_row = wid.y;
    let tid = lid.x;
    let in_bounds = (batch < params.m) && (out_row < params.n);
    let words_per_row = params.k >> {shift}u;
    let groups_per_row = params.k / params.group_size;
    let w_row_off = out_row * words_per_row;
    let s_row_off = out_row * groups_per_row;

    var r_init: u32 = tid;
    while (r_init < RANK) {{
        lora_z[r_init] = 0.0;
        r_init = r_init + WG_SIZE;
    }}
    workgroupBarrier();

    var base_partial: f32 = 0.0;
    for (var kt: u32 = 0u; kt < params.k; kt = kt + TILE_K) {{
{load_body}
        workgroupBarrier();
        let tile_end = min(TILE_K, params.k - kt);
        if (in_bounds) {{
            var t: u32 = tid;
            while (t < tile_end) {{
                let k_idx = kt + t;
                let x_val = {x_read};
                let word = w_base_packed[w_row_off + (k_idx >> {shift}u)];
                let sc = w_scales[s_row_off + (k_idx / params.group_size)];
                base_partial = base_partial + x_val * unpack_weight(word, k_idx & {mask}u) * sc;
                t = t + WG_SIZE;
            }}
        }}
        for (var r: u32 = 0u; r < RANK; r = r + 1u) {{
            var z_part: f32 = 0.0;
            if (in_bounds) {{
                let a_row_off = r * params.k;
                var t: u32 = tid;
                while (t < tile_end) {{
                    let k_idx = kt + t;
                    z_part = z_part + lora_a[a_row_off + k_idx] * ({x_read});
                    t = t + WG_SIZE;
                }}
            }}
            red_buf[tid] = z_part;
            workgroupBarrier();
            var rs: u32 = WG_SIZE >> 1u;
            while (rs > 0u) {{
                if (tid < rs) {{
                    red_buf[tid] = red_buf[tid] + red_buf[tid + rs];
                }}
                workgroupBarrier();
                rs = rs >> 1u;
            }}
            if (tid == 0u) {{
                lora_z[r] = lora_z[r] + red_buf[0];
            }}
            workgroupBarrier();
        }}
    }}

{reduce_base}
    if (tid == 0u && in_bounds) {{
        let b_row_off = out_row * RANK;
        var lora_acc: f32 = 0.0;
        for (var r: u32 = 0u; r < RANK; r = r + 1u) {{
            lora_acc = lora_acc + lora_b[b_row_off + r] * lora_z[r];
        }}
        output[batch * params.n + out_row] = base_total + params.scale * lora_acc;
    }}
}}
"#,
        unpack_fn = config.base_format.unpack_wgsl(),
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
        rhs_dtype: config.base_format.name(),
        acc_dtype: "f32",
        subgroup_width: profile.subgroup_width,
        slm_bytes_used,
    });

    let m = u64::from(config.m);
    let n = u64::from(config.n);
    let k = u64::from(config.k);
    let r = u64::from(config.rank);
    let flops = 2 * m * n * k + 2 * m * r * k + 2 * m * n * r;
    let w_bytes = ((n * k) as f64 * config.base_format.bytes_per_elem()) as u64;
    let scale_bytes = (n * (k / u64::from(config.group_size))) * 4;
    let ab_bytes = (r * k + n * r) * 4;
    let io_bytes = (m * k + m * n) * 4;
    let telemetry = estimate_telemetry(flops, w_bytes + scale_bytes + ab_bytes + io_bytes, profile);

    Ok(SynthesizedP64Kernel {
        name: "p64_fused_base_olora",
        entry_point: "fused_base_olora",
        wgsl_source,
        coopmat_tile_wgsl,
        subgroup_matrix_descriptor,
        slm_bytes_used,
        validation,
        coopmat_validation,
        telemetry,
    })
}

pub fn cpu_fused_olora_oracle(
    config: &FusedOloraConfig,
    activations: &[f32],
    w_base_packed: &[u32],
    w_scales: &[f32],
    lora_a: &[f32],
    lora_b: &[f32],
    scale: f32,
) -> Result<Vec<f32>, ForgeError> {
    config.validate()?;
    let (m, n, k, r, gs) = (
        config.m as usize,
        config.n as usize,
        config.k as usize,
        config.rank as usize,
        config.group_size as usize,
    );
    let epw = config.base_format.elems_per_u32() as usize;
    let words_per_row = k / epw;
    let groups_per_row = k / gs;
    if activations.len() < m * k
        || w_base_packed.len() < n * words_per_row
        || w_scales.len() < n * groups_per_row
        || lora_a.len() < r * k
        || lora_b.len() < n * r
    {
        return Err(ForgeError::InvalidKernel(
            "fused O-LoRA oracle input buffer too small".into(),
        ));
    }
    let mut out = vec![0.0f32; m * n];
    let mut lora_z = vec![0.0f32; r];
    for batch in 0..m {
        let x_row = &activations[batch * k..(batch + 1) * k];
        for (ri, z_slot) in lora_z.iter_mut().enumerate() {
            let a_row = &lora_a[ri * k..(ri + 1) * k];
            let mut z = 0.0f32;
            for i in 0..k {
                z += a_row[i] * x_row[i];
            }
            *z_slot = z;
        }
        for row in 0..n {
            let w_row = &w_base_packed[row * words_per_row..(row + 1) * words_per_row];
            let s_row = &w_scales[row * groups_per_row..(row + 1) * groups_per_row];
            let b_row = &lora_b[row * r..(row + 1) * r];
            let mut base_acc = 0.0f32;
            for i in 0..k {
                let w = unpack_weight_cpu(config.base_format, w_row[i / epw], i % epw);
                base_acc += x_row[i] * w * s_row[i / gs];
            }
            let mut lora_acc = 0.0f32;
            for ri in 0..r {
                lora_acc += b_row[ri] * lora_z[ri];
            }
            out[batch * n + row] = base_acc + scale * lora_acc;
        }
    }
    Ok(out)
}

pub fn cpu_unfused_olora_ref(
    config: &FusedOloraConfig,
    activations: &[f32],
    w_base_packed: &[u32],
    w_scales: &[f32],
    lora_a: &[f32],
    lora_b: &[f32],
    scale: f32,
) -> Result<Vec<f32>, ForgeError> {
    let base_cfg = super::dequant_matmul::DequantMatmulConfig {
        m: config.m,
        n: config.n,
        k: config.k,
        group_size: config.group_size,
        format: config.base_format,
    };
    let mut base_out = super::dequant_matmul::cpu_dequant_matmul_unfused_ref(
        &base_cfg,
        activations,
        w_base_packed,
        w_scales,
    )?;
    let (m, n, k, r) = (
        config.m as usize,
        config.n as usize,
        config.k as usize,
        config.rank as usize,
    );
    let mut tmp = vec![0.0f64; m * r];
    for batch in 0..m {
        for ri in 0..r {
            let mut acc = 0.0f64;
            for i in 0..k {
                acc += f64::from(lora_a[ri * k + i]) * f64::from(activations[batch * k + i]);
            }
            tmp[batch * r + ri] = acc;
        }
    }
    for batch in 0..m {
        for row in 0..n {
            let mut acc = 0.0f64;
            for ri in 0..r {
                acc += f64::from(lora_b[row * r + ri]) * tmp[batch * r + ri];
            }
            base_out[batch * n + row] =
                (f64::from(base_out[batch * n + row]) + f64::from(scale) * acc) as f32;
        }
    }
    Ok(base_out)
}
