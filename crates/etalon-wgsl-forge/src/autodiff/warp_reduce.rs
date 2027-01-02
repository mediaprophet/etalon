//! Copyright (c) 2026-2027 Timothy Charles Holborn. CC BY-NC-ND 4.0.
//! Two-level lock-free intra-warp butterfly (`subgroupAdd` / `__shfl_xor_sync`) -> SLM -> fixed
//! Split-K parameter gradient reduction planner and WGSL / CUDA-C / PTX emitters (`D06-12`).

use std::fmt::Write as _;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::anvil_profile::AnvilCapabilityProfile;
use crate::arena_passes::UniformityLevel;

pub const PORTABLE_SLM_CAP_BYTES: u32 = 49_152;
pub const ARENA_SPLIT_K_ALIGN_BYTES: u64 = 256;

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ReduceAccumulatorMode {
    #[default]
    Fp32Butterfly,
    I32ReduxExact,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WarpReduceConfig {
    pub workgroup_size: u32,
    pub subgroup_width: u16,
    pub num_params: u32,
    pub split_k_slices: u32,
    pub control_flow_uniformity: UniformityLevel,
    pub accumulator_mode: ReduceAccumulatorMode,
}

impl WarpReduceConfig {
    pub const fn wave32(workgroup_size: u32, num_params: u32, split_k_slices: u32) -> Self {
        Self {
            workgroup_size,
            subgroup_width: 32,
            num_params,
            split_k_slices,
            control_flow_uniformity: UniformityLevel::SubgroupUniform,
            accumulator_mode: ReduceAccumulatorMode::Fp32Butterfly,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WarpReducePlan {
    pub workgroup_size: u32,
    pub subgroup_width: u16,
    pub warps_per_cta: u32,
    pub butterfly_masks: Vec<u32>,
    pub num_params: u32,
    pub split_k_slices: u32,
    pub slm_staging_bytes: u32,
    pub split_k_workspace_bytes_aligned_256: u64,
    pub accumulator_mode: ReduceAccumulatorMode,
    pub uses_global_atomics: bool,
}

#[derive(Error, Debug, Clone, PartialEq, Eq)]
pub enum WarpReduceError {
    #[error("subgroup reduction requires Uniform or SubgroupUniform control flow, got Varying")]
    NonUniformControlFlow,
    #[error("invalid workgroup/subgroup geometry: wg={workgroup_size}, sg={subgroup_width}")]
    InvalidGeometry { workgroup_size: u32, subgroup_width: u16 },
    #[error("num_params ({num_params}) and split_k_slices ({split_k_slices}) must be >= 1")]
    InvalidProblemShape { num_params: u32, split_k_slices: u32 },
    #[error("SLM staging {required_bytes} B exceeds cap {cap_bytes} B")]
    SlmBudgetExceeded { required_bytes: u32, cap_bytes: u32 },
    #[error("invalid kernel entry point `{0}`")]
    InvalidEntryPoint(String),
    #[error("unsupported CUDA SM target `{0}`")]
    UnsupportedSmArch(String),
    #[error("lane partials length mismatch: expected {expected}, got {got}")]
    PartialsLengthMismatch { expected: usize, got: usize },
    #[error("invalid CTA schedule permutation")]
    InvalidScheduleOrder,
    #[error("WGSL parse error: {0}")]
    WgslParse(String),
    #[error("WGSL validation error: {0}")]
    WgslValidation(String),
}

fn valid_ident(name: &str) -> bool {
    !name.is_empty()
        && name != "_"
        && !name.starts_with("__")
        && name.chars().next().is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
        && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
}

pub fn plan_warp_reduce(cfg: &WarpReduceConfig, profile: &AnvilCapabilityProfile) -> Result<WarpReducePlan, WarpReduceError> {
    if cfg.control_flow_uniformity == UniformityLevel::Varying {
        return Err(WarpReduceError::NonUniformControlFlow);
    }
    let sg = cfg.subgroup_width as u32;
    let valid_wg = (4..=64).contains(&sg) && sg.is_power_of_two()
        && cfg.workgroup_size >= sg && cfg.workgroup_size <= 1024 && cfg.workgroup_size.is_power_of_two();
    if !valid_wg || (cfg.workgroup_size / sg) > sg {
        return Err(WarpReduceError::InvalidGeometry { workgroup_size: cfg.workgroup_size, subgroup_width: cfg.subgroup_width });
    }
    if cfg.num_params == 0 || cfg.split_k_slices == 0 {
        return Err(WarpReduceError::InvalidProblemShape { num_params: cfg.num_params, split_k_slices: cfg.split_k_slices });
    }
    let warps_per_cta = cfg.workgroup_size / sg;
    let (mut butterfly_masks, mut mask) = (Vec::new(), sg >> 1);
    while mask > 0 { butterfly_masks.push(mask); mask >>= 1; }
    let (slm_staging_bytes, slm_cap) = (warps_per_cta * 4, profile.slm_bytes.min(PORTABLE_SLM_CAP_BYTES));
    if slm_staging_bytes > slm_cap {
        return Err(WarpReduceError::SlmBudgetExceeded { required_bytes: slm_staging_bytes, cap_bytes: slm_cap });
    }
    let raw_ws = (cfg.split_k_slices as u64).saturating_mul(cfg.num_params as u64).saturating_mul(4);
    let rem = raw_ws % ARENA_SPLIT_K_ALIGN_BYTES;
    let split_k_workspace_bytes_aligned_256 = if rem == 0 { raw_ws } else { raw_ws.saturating_add(ARENA_SPLIT_K_ALIGN_BYTES - rem) };
    Ok(WarpReducePlan {
        workgroup_size: cfg.workgroup_size, subgroup_width: cfg.subgroup_width, warps_per_cta, butterfly_masks,
        num_params: cfg.num_params, split_k_slices: cfg.split_k_slices, slm_staging_bytes,
        split_k_workspace_bytes_aligned_256, accumulator_mode: cfg.accumulator_mode, uses_global_atomics: false,
    })
}

fn butterfly_reduce_f32(lanes: &mut [f32], masks: &[u32]) {
    let mut next = vec![0.0f32; lanes.len()];
    for &m in masks {
        let mu = m as usize;
        for i in 0..lanes.len() {
            next[i] = lanes[i] + lanes[i ^ mu];
        }
        lanes.copy_from_slice(&next);
    }
}

/// Simulates exact IEEE-754 `f32` Stage-1 butterfly + Stage-2 SLM -> Split-K reduction under an
/// arbitrary CTA completion permutation, proving bit-exact determinism (`0` global atomics).
pub fn simulate_two_level_warp_reduce_f32(
    plan: &WarpReducePlan,
    lane_partials: &[f32],
    cta_schedule_order: &[u32],
) -> Result<(Vec<f32>, Vec<f32>), WarpReduceError> {
    let (wg, sg) = (plan.workgroup_size as usize, plan.subgroup_width as usize);
    let (slices, params) = (plan.split_k_slices as usize, plan.num_params as usize);
    let expected = slices.saturating_mul(params).saturating_mul(wg);
    if lane_partials.len() != expected {
        return Err(WarpReduceError::PartialsLengthMismatch { expected, got: lane_partials.len() });
    }
    if cta_schedule_order.len() != slices {
        return Err(WarpReduceError::InvalidScheduleOrder);
    }
    let mut seen = vec![false; slices];
    for &s in cta_schedule_order {
        let su = s as usize;
        if su >= slices || seen[su] {
            return Err(WarpReduceError::InvalidScheduleOrder);
        }
        seen[su] = true;
    }

    let warps = plan.warps_per_cta as usize;
    let mut split_k_ws = vec![0.0f32; slices * params];
    let mut warp_buf = vec![0.0f32; sg];
    let mut slm_warp_sums = vec![0.0f32; warps];

    for &slice_u32 in cta_schedule_order {
        let k_slice = slice_u32 as usize;
        for p in 0..params {
            let cta_base = (k_slice * params + p) * wg;
            for w in 0..warps {
                warp_buf.copy_from_slice(&lane_partials[cta_base + w * sg..cta_base + (w + 1) * sg]);
                butterfly_reduce_f32(&mut warp_buf, &plan.butterfly_masks);
                slm_warp_sums[w] = warp_buf[0];
            }
            for l in 0..sg {
                warp_buf[l] = if l < warps { slm_warp_sums[l] } else { 0.0 };
            }
            butterfly_reduce_f32(&mut warp_buf, &plan.butterfly_masks);
            split_k_ws[k_slice * params + p] = warp_buf[0];
        }
    }

    let mut grads = vec![0.0f32; params];
    for p in 0..params {
        let mut acc = 0.0f32;
        for k_slice in 0..slices {
            acc += split_k_ws[k_slice * params + p];
        }
        grads[p] = acc;
    }
    Ok((grads, split_k_ws))
}

pub fn emit_warp_reduce_wgsl(
    plan: &WarpReducePlan,
    stage1_entry: &str,
    stage2_entry: &str,
) -> Result<String, WarpReduceError> {
    if !valid_ident(stage1_entry) || !valid_ident(stage2_entry) || stage1_entry == stage2_entry {
        return Err(WarpReduceError::InvalidEntryPoint(format!("{stage1_entry}/{stage2_entry}")));
    }
    let (wg, warps) = (plan.workgroup_size, plan.warps_per_cta);
    let max_warp_idx = warps.saturating_sub(1);
    let scalar = match plan.accumulator_mode {
        ReduceAccumulatorMode::Fp32Butterfly => "f32",
        ReduceAccumulatorMode::I32ReduxExact => "i32",
    };
    let zero_lit = if scalar == "f32" { "0.0" } else { "0i" };
    let wgsl = format!(
        "enable subgroups;\n\
         struct ReduceUniforms {{ num_params: u32, split_k_slices: u32, sample_stride: u32, _pad0: u32 }}\n\
         @group(0) @binding(0) var<storage, read> lane_grads: array<{scalar}>;\n\
         @group(0) @binding(1) var<storage, read_write> split_k_workspace: array<{scalar}>;\n\
         @group(0) @binding(2) var<storage, read_write> param_grads: array<{scalar}>;\n\
         @group(0) @binding(3) var<uniform> params: ReduceUniforms;\n\
         var<workgroup> slm_warp_sums: array<{scalar}, {warps}>;\n\
         @compute @workgroup_size({wg}, 1, 1)\n\
         fn {stage1_entry}(\n\
           @builtin(local_invocation_index) lid: u32,\n\
           @builtin(subgroup_invocation_id) sg_lane: u32,\n\
           @builtin(subgroup_size) sg_size: u32,\n\
           @builtin(workgroup_id) wid: vec3<u32>,\n\
         ) {{\n\
           let param_id: u32 = wid.x;\n\
           let slice_id: u32 = wid.y;\n\
           let in_idx: u32 = (slice_id * params.num_params + param_id) * {wg}u + lid;\n\
           let local_g: {scalar} = select({zero_lit}, lane_grads[in_idx], (param_id < params.num_params && slice_id < params.split_k_slices));\n\
           let warp_sum: {scalar} = subgroupAdd(local_g);\n\
           let warp_id: u32 = min(lid / max(sg_size, 1u), {max_warp_idx}u);\n\
           if (sg_lane == 0u) {{ slm_warp_sums[warp_id] = warp_sum; }}\n\
           workgroupBarrier();\n\
           let active_warps: u32 = ({wg}u + max(sg_size, 1u) - 1u) / max(sg_size, 1u);\n\
           let leader_val: {scalar} = select({zero_lit}, slm_warp_sums[min(lid, {max_warp_idx}u)], (lid < active_warps));\n\
           let cta_sum: {scalar} = subgroupAdd(leader_val);\n\
           if (lid == 0u && param_id < params.num_params && slice_id < params.split_k_slices) {{\n\
             split_k_workspace[slice_id * params.num_params + param_id] = cta_sum;\n\
           }}\n\
         }}\n\
         @compute @workgroup_size(64, 1, 1)\n\
         fn {stage2_entry}(@builtin(global_invocation_id) gid: vec3<u32>) {{\n\
           let p: u32 = gid.x;\n\
           if (p >= params.num_params) {{ return; }}\n\
           var acc: {scalar} = {zero_lit};\n\
           for (var ks: u32 = 0u; ks < params.split_k_slices; ks = ks + 1u) {{\n\
             acc = acc + split_k_workspace[ks * params.num_params + p];\n\
           }}\n\
           param_grads[p] = acc;\n\
         }}\n"
    );

    #[cfg(feature = "prism-validate")]
    {
        let module = prism::front::wgsl::parse_str(&wgsl)
            .map_err(|e| WarpReduceError::WgslParse(e.emit_to_string(&wgsl)))?;
        prism::valid::Validator::new(
            prism::valid::ValidationFlags::all(),
            prism::valid::Capabilities::SUBGROUP,
        )
        .validate(&module)
        .map_err(|e| WarpReduceError::WgslValidation(e.to_string()))?;
        let slm = crate::arena_passes::plan_slm_aliasing(&module, PORTABLE_SLM_CAP_BYTES)
            .map_err(|e| WarpReduceError::WgslValidation(e.to_string()))?;
        debug_assert!(slm.aliased_bytes <= PORTABLE_SLM_CAP_BYTES);
    }
    Ok(wgsl)
}

pub fn emit_warp_reduce_cuda_c(
    plan: &WarpReducePlan,
    stage1_entry: &str,
    stage2_entry: &str,
) -> Result<String, WarpReduceError> {
    if !valid_ident(stage1_entry) || !valid_ident(stage2_entry) || stage1_entry == stage2_entry {
        return Err(WarpReduceError::InvalidEntryPoint(format!("{stage1_entry}/{stage2_entry}")));
    }
    let (wg, sg, warps) = (plan.workgroup_size, plan.subgroup_width as u32, plan.warps_per_cta);
    let mut bfly = String::new();
    for &m in &plan.butterfly_masks {
        let _ = writeln!(bfly, "    val += __shfl_xor_sync(0xffffffffu, val, {m}u);");
    }
    let mut bfly2 = String::new();
    for &m in &plan.butterfly_masks {
        let _ = writeln!(bfly2, "        cta += __shfl_xor_sync(0xffffffffu, cta, {m}u);");
    }
    Ok(format!(
        "extern \"C\" __global__ void {stage1_entry}(\n\
             const float* __restrict__ lane_grads,\n\
             float* __restrict__ split_k_workspace,\n\
             unsigned int num_params,\n\
             unsigned int split_k_slices\n\
         ) {{\n\
             __shared__ float slm_warp_sums[{warps}];\n\
             unsigned int lid = threadIdx.x;\n\
             unsigned int lane = lid & ({sg}u - 1u);\n\
             unsigned int warp_id = lid / {sg}u;\n\
             unsigned int param_id = blockIdx.x;\n\
             unsigned int slice_id = blockIdx.y;\n\
             float val = (param_id < num_params && slice_id < split_k_slices)\n\
                 ? lane_grads[(slice_id * num_params + param_id) * {wg}u + lid] : 0.0f;\n\
         {bfly}\
             if (lane == 0u) {{ slm_warp_sums[warp_id] = val; }}\n\
             __syncthreads();\n\
             if (warp_id == 0u) {{\n\
                 float cta = (lane < {warps}u) ? slm_warp_sums[lane] : 0.0f;\n\
         {bfly2}\
                 if (lane == 0u && param_id < num_params && slice_id < split_k_slices) {{\n\
                     split_k_workspace[slice_id * num_params + param_id] = cta;\n\
                 }}\n\
             }}\n\
         }}\n\
         extern \"C\" __global__ void {stage2_entry}(\n\
             const float* __restrict__ split_k_workspace,\n\
             float* __restrict__ param_grads,\n\
             unsigned int num_params,\n\
             unsigned int split_k_slices\n\
         ) {{\n\
             unsigned int p = blockIdx.x * blockDim.x + threadIdx.x;\n\
             if (p >= num_params) return;\n\
             float acc = 0.0f;\n\
             for (unsigned int ks = 0u; ks < split_k_slices; ++ks) {{\n\
                 acc += split_k_workspace[ks * num_params + p];\n\
             }}\n\
             param_grads[p] = acc;\n\
         }}\n"
    ))
}

pub fn emit_warp_reduce_ptx(
    plan: &WarpReducePlan,
    entry_point: &str,
    sm_arch: &str,
) -> Result<String, WarpReduceError> {
    if !valid_ident(entry_point) {
        return Err(WarpReduceError::InvalidEntryPoint(entry_point.to_string()));
    }
    let ptx_ver = match sm_arch {
        "sm_80" | "sm_86" => "8.0",
        "sm_89" => "8.4",
        "sm_90" | "sm_90a" => "8.5",
        "sm_100" | "sm_100a" | "sm_120" => "8.7",
        _ => return Err(WarpReduceError::UnsupportedSmArch(sm_arch.to_string())),
    };
    let (wg, warps) = (plan.workgroup_size, plan.warps_per_cta);
    let mut s = String::with_capacity(1024);
    let _ = writeln!(
        s,
        ".version {ptx_ver}\n.target {sm_arch}\n.address_size 64\n\
         .visible .entry {entry_point}(\n\
           .param .u64 param_in,\n\
           .param .u64 param_split_k,\n\
           .param .u32 param_num_params\n\
         ) .reqntid {wg}, 1, 1 {{\n\
           .shared .align 16 .b32 slm_warp_sums[{warps}];\n\
           .reg .pred %p<4>;\n\
           .reg .b32 %r<12>;\n\
           .reg .f32 %f<8>;\n\
           .reg .b64 %rd<8>;\n\
           ld.param.u64 %rd1, [param_in];\n\
           ld.param.u64 %rd2, [param_split_k];\n\
           ld.param.u32 %r1, [param_num_params];\n\
           mov.u32 %r2, %tid.x;\n\
           mov.u32 %r3, %ctaid.x;\n\
           mov.u32 %r4, %ctaid.y;\n\
           mad.lo.u32 %r5, %r4, %r1, %r3;\n\
           mad.lo.u32 %r6, %r5, {wg}, %r2;\n\
           mul.wide.u32 %rd3, %r6, 4;\n\
           add.u64 %rd4, %rd1, %rd3;"
    );
    match plan.accumulator_mode {
        ReduceAccumulatorMode::Fp32Butterfly => {
            let _ = writeln!(s, "  ld.global.f32 %f1, [%rd4];");
            for &m in &plan.butterfly_masks {
                let _ = writeln!(
                    s,
                    "  shfl.sync.bfly.b32 %f2, %f1, {m}, 31, 0xffffffff;\n  add.rn.f32 %f1, %f1, %f2;"
                );
            }
            let _ = writeln!(
                s,
                "  and.b32 %r7, %r2, 31;\n  shr.u32 %r8, %r2, 5;\n  setp.eq.u32 %p1, %r7, 0;\n\
                   @%p1 shl.b32 %r9, %r8, 2;\n  @%p1 st.shared.f32 [slm_warp_sums + %r9], %f1;\n\
                   bar.sync 0;\n  setp.lt.u32 %p2, %r2, {warps};\n  mov.f32 %f3, 0f00000000;\n\
                   @%p2 shl.b32 %r10, %r2, 2;\n  @%p2 ld.shared.f32 %f3, [slm_warp_sums + %r10];"
            );
            for &m in &plan.butterfly_masks {
                let _ = writeln!(
                    s,
                    "  shfl.sync.bfly.b32 %f4, %f3, {m}, 31, 0xffffffff;\n  add.rn.f32 %f3, %f3, %f4;"
                );
            }
            let _ = writeln!(
                s,
                "  setp.eq.u32 %p3, %r2, 0;\n  mul.wide.u32 %rd5, %r5, 4;\n  add.u64 %rd6, %rd2, %rd5;\n\
                   @%p3 st.global.f32 [%rd6], %f3;"
            );
        }
        ReduceAccumulatorMode::I32ReduxExact => {
            let _ = writeln!(
                s,
                "  ld.global.s32 %r11, [%rd4];\n  redux.sync.add.s32 %r11, %r11, 0xffffffff;\n\
                   and.b32 %r7, %r2, 31;\n  shr.u32 %r8, %r2, 5;\n  setp.eq.u32 %p1, %r7, 0;\n\
                   @%p1 shl.b32 %r9, %r8, 2;\n  @%p1 st.shared.u32 [slm_warp_sums + %r9], %r11;\n\
                   bar.sync 0;\n  setp.lt.u32 %p2, %r2, {warps};\n  mov.u32 %r11, 0;\n\
                   @%p2 shl.b32 %r10, %r2, 2;\n  @%p2 ld.shared.u32 %r11, [slm_warp_sums + %r10];\n\
                   redux.sync.add.s32 %r11, %r11, 0xffffffff;\n  setp.eq.u32 %p3, %r2, 0;\n\
                   mul.wide.u32 %rd5, %r5, 4;\n  add.u64 %rd6, %rd2, %rd5;\n  @%p3 st.global.u32 [%rd6], %r11;"
            );
        }
    }
    let _ = writeln!(s, "  ret;\n}}");
    Ok(s)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_level_warp_reduce_is_schedule_invariant_atomic_free_and_valid_wgsl() {
        let profile = AnvilCapabilityProfile::rdna_class();
        let cfg = WarpReduceConfig::wave32(256, 4, 8);
        let plan = plan_warp_reduce(&cfg, &profile).unwrap();
        assert_eq!(plan.warps_per_cta, 8);
        assert_eq!(plan.butterfly_masks, vec![16, 8, 4, 2, 1]);
        assert_eq!(plan.slm_staging_bytes, 32);
        assert_eq!(plan.split_k_workspace_bytes_aligned_256 % 256, 0);
        assert!(!plan.uses_global_atomics);

        let total = 8 * 4 * 256;
        let partials: Vec<f32> = (0..total)
            .map(|i| (((i * 73 + 19) % 251) as f32 - 125.0) * 1.0e-3 + ((i % 7) as f32) * 1.0e-6)
            .collect();
        let asc = [0u32, 1, 2, 3, 4, 5, 6, 7];
        let perm = [6u32, 2, 7, 0, 4, 1, 5, 3];
        let (g_asc, _) = simulate_two_level_warp_reduce_f32(&plan, &partials, &asc).unwrap();
        let (g_perm, _) = simulate_two_level_warp_reduce_f32(&plan, &partials, &perm).unwrap();
        for p in 0..4 {
            assert_eq!(g_asc[p].to_bits(), g_perm[p].to_bits());
        }

        let wgsl = emit_warp_reduce_wgsl(&plan, "cs_grad_stage1", "cs_grad_stage2").unwrap();
        assert!(wgsl.contains("subgroupAdd") && !wgsl.contains("atomicAdd"));
        let cuda = emit_warp_reduce_cuda_c(&plan, "cuda_grad_stage1", "cuda_grad_stage2").unwrap();
        assert!(cuda.contains("__shfl_xor_sync(0xffffffffu") && !cuda.contains("atomicAdd"));
        let ptx = emit_warp_reduce_ptx(&plan, "ptx_grad_stage1", "sm_90a").unwrap();
        assert!(ptx.contains("shfl.sync.bfly.b32") && !ptx.contains("atom.global"));

        let mut bad_cfg = cfg;
        bad_cfg.control_flow_uniformity = UniformityLevel::Varying;
        assert!(matches!(plan_warp_reduce(&bad_cfg, &profile), Err(WarpReduceError::NonUniformControlFlow)));
    }
}
