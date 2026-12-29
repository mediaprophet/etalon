// Copyright (c) 2026 Timothy Charles Holborn. Licensed under CC BY-NC-ND 4.0

//! Decision #9 native execution owner contracts (`Vulkan + CUDA` -> `Metal` -> `DX12`).

use serde::{Deserialize, Serialize};

use crate::emit::dxc_cache::cache_key_with_flags;
use crate::emit::emit_msl_kernel;
use crate::ir::{ForgeError, Op};
use crate::routing::CudaRouteSupport;
use crate::schedule::Schedule;
use crate::TargetBackend;

pub const METAL_STORAGE_MODE_SHARED: &str = "MTLStorageModeShared";
pub const DX12_WORK_GRAPH_TARGET_PROFILE: &str = "lib_6_8";
pub const MAX_CUDA_THREADS_PER_BLOCK: u32 = 1024;
pub const MAX_WORK_GRAPH_NODES: usize = 256;
pub const MAX_WORK_GRAPH_RECORD_STRIDE_BYTES: u32 = 16_384;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ExternalMemoryKind {
    Win32Handle,
    OpaqueFd,
}

impl ExternalMemoryKind {
    pub const fn for_current_os() -> Option<Self> {
        if cfg!(target_os = "windows") {
            Some(Self::Win32Handle)
        } else if cfg!(target_os = "linux") {
            Some(Self::OpaqueFd)
        } else {
            None
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct InteropBufferDesc {
    pub id: String,
    pub byte_len: u64,
    pub memory_kind: ExternalMemoryKind,
    pub requires_host_staging_readback: bool,
    pub alignment_bytes: u64,
}

pub fn validate_zero_copy_interop_buffer(desc: &InteropBufferDesc) -> Result<(), ForgeError> {
    if desc.id.trim().is_empty() {
        return Err(ForgeError::Validation("interop buffer id must be non-empty".into()));
    }
    if desc.byte_len == 0 {
        return Err(ForgeError::Validation("interop buffer byte_len must be > 0".into()));
    }
    if desc.alignment_bytes == 0 || !desc.alignment_bytes.is_power_of_two() {
        return Err(ForgeError::Validation("alignment_bytes must be a non-zero power of two".into()));
    }
    if desc.byte_len % desc.alignment_bytes != 0 {
        return Err(ForgeError::Validation("byte_len must be aligned to alignment_bytes".into()));
    }
    if desc.requires_host_staging_readback {
        return Err(ForgeError::GpuValidation("zero-copy interop forbids PCIe host staging readback".into()));
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TimelineSemaphoreSync {
    pub vk_signal_value: u64,
    pub cuda_wait_value: u64,
    pub last_completed_value: u64,
}

impl TimelineSemaphoreSync {
    pub fn new(vk_signal_value: u64, cuda_wait_value: u64) -> Result<Self, ForgeError> {
        if cuda_wait_value > vk_signal_value {
            return Err(ForgeError::GpuValidation("cuda_wait_value cannot exceed vk_signal_value".into()));
        }
        Ok(Self { vk_signal_value, cuda_wait_value, last_completed_value: 0 })
    }

    pub fn advance_vk_signal(&mut self, next_signal: u64) -> Result<u64, ForgeError> {
        if next_signal <= self.vk_signal_value {
            return Err(ForgeError::GpuValidation(format!(
                "vk_signal_value must be monotonic ({next_signal} <= {})", self.vk_signal_value
            )));
        }
        self.vk_signal_value = next_signal;
        Ok(self.vk_signal_value)
    }

    pub fn record_cuda_wait(&mut self, wait_value: u64) -> Result<(), ForgeError> {
        if wait_value == 0 || wait_value > self.vk_signal_value || wait_value < self.cuda_wait_value {
            return Err(ForgeError::GpuValidation(format!(
                "invalid cuda_wait_value {wait_value} for vk_signal_value {}", self.vk_signal_value
            )));
        }
        self.cuda_wait_value = wait_value;
        Ok(())
    }

    pub fn mark_completed(&mut self, completed_value: u64) -> Result<(), ForgeError> {
        if completed_value <= self.last_completed_value || completed_value > self.vk_signal_value {
            return Err(ForgeError::GpuValidation(format!("invalid completed value {completed_value}")));
        }
        self.last_completed_value = completed_value;
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaKernelLaunchPlan {
    pub entry_point: String,
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub shared_mem_bytes: u32,
    pub compute_capability: (u32, u32),
    pub sync: TimelineSemaphoreSync,
    pub buffers: Vec<InteropBufferDesc>,
}

impl CudaKernelLaunchPlan {
    pub fn validate(&self) -> Result<(), ForgeError> {
        if self.entry_point.trim().is_empty() {
            return Err(ForgeError::InvalidKernel("CUDA entry_point must be non-empty".into()));
        }
        if self.grid.contains(&0) || self.block.contains(&0) {
            return Err(ForgeError::InvalidSchedule("CUDA grid and block dims must be > 0".into()));
        }
        let threads = self.block[0]
            .checked_mul(self.block[1])
            .and_then(|xy| xy.checked_mul(self.block[2]))
            .ok_or_else(|| ForgeError::InvalidSchedule("CUDA block thread count overflow".into()))?;
        if threads > MAX_CUDA_THREADS_PER_BLOCK {
            return Err(ForgeError::InvalidSchedule(format!("block threads {threads} > {MAX_CUDA_THREADS_PER_BLOCK}")));
        }
        if !matches!(self.compute_capability, (1..=99, 0..=9)) {
            return Err(ForgeError::GpuValidation("invalid CUDA compute capability".into()));
        }
        if self.sync.vk_signal_value == 0
            || self.sync.cuda_wait_value == 0
            || self.sync.cuda_wait_value > self.sync.vk_signal_value
        {
            return Err(ForgeError::GpuValidation("invalid CUDA timeline semaphore sync".into()));
        }
        if self.buffers.is_empty() {
            return Err(ForgeError::Validation("CUDA launch requires at least one interop buffer".into()));
        }
        let mut seen = hashbrown::HashSet::with_capacity(self.buffers.len());
        for buf in &self.buffers {
            validate_zero_copy_interop_buffer(buf)?;
            if !seen.insert(buf.id.as_str()) {
                return Err(ForgeError::Validation(format!("duplicate interop buffer id: {}", buf.id)));
            }
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CudaExecOwnerState {
    pub lane: NativeExecLane,
    pub memory_kind: ExternalMemoryKind,
    pub sync: TimelineSemaphoreSync,
    pub registered_buffers: Vec<InteropBufferDesc>,
    pub submitted_launches: u64,
}

impl CudaExecOwnerState {
    pub fn new_vulkan_cuda(probe: &NativeHardwareProbe) -> Result<Self, ForgeError> {
        let plan = select_native_exec_lane(probe);
        if plan.lane != NativeExecLane::VulkanCudaInterop {
            return Err(ForgeError::GpuUnavailable("Vulkan+CUDA interop lane unavailable".into()));
        }
        let memory_kind = plan.external_memory.ok_or_else(|| ForgeError::GpuUnavailable("external memory kind missing".into()))?;
        Ok(Self { lane: plan.lane, memory_kind, sync: TimelineSemaphoreSync::default(), registered_buffers: Vec::new(), submitted_launches: 0 })
    }

    pub fn register_buffer(&mut self, desc: InteropBufferDesc) -> Result<(), ForgeError> {
        validate_zero_copy_interop_buffer(&desc)?;
        if desc.memory_kind != self.memory_kind {
            return Err(ForgeError::GpuValidation("buffer memory_kind mismatch".into()));
        }
        if self.registered_buffers.iter().any(|b| b.id == desc.id) {
            return Err(ForgeError::Validation(format!("buffer already registered: {}", desc.id)));
        }
        self.registered_buffers.push(desc);
        Ok(())
    }

    pub fn record_launch(&mut self, plan: &CudaKernelLaunchPlan) -> Result<TimelineSemaphoreSync, ForgeError> {
        plan.validate()?;
        for buf in &plan.buffers {
            if buf.memory_kind != self.memory_kind {
                return Err(ForgeError::GpuValidation("mismatched buffer memory_kind".into()));
            }
            if !self.registered_buffers.iter().any(|r| r.id == buf.id && r.byte_len == buf.byte_len) {
                return Err(ForgeError::GpuValidation(format!("unregistered interop buffer: {}", buf.id)));
            }
        }
        let mut next_sync = self.sync;
        next_sync.advance_vk_signal(plan.sync.vk_signal_value)?;
        next_sync.record_cuda_wait(plan.sync.cuda_wait_value)?;
        self.sync = next_sync;
        self.submitted_launches = self.submitted_launches.saturating_add(1);
        Ok(self.sync)
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MetalSharedBufferDesc {
    pub label: String,
    pub byte_len: u64,
    pub storage_mode: String,
    pub staging_copy_requested: bool,
}

impl MetalSharedBufferDesc {
    pub fn new_shared(label: impl Into<String>, byte_len: u64) -> Self {
        Self { label: label.into(), byte_len, storage_mode: METAL_STORAGE_MODE_SHARED.to_string(), staging_copy_requested: false }
    }

    pub fn validate_unified_memory(&self, budget_bytes: u64) -> Result<(), ForgeError> {
        if self.label.trim().is_empty() || budget_bytes == 0 {
            return Err(ForgeError::GpuUnavailable("invalid Metal shared buffer or zero budget".into()));
        }
        if self.storage_mode != METAL_STORAGE_MODE_SHARED {
            return Err(ForgeError::GpuValidation(format!("Metal requires {METAL_STORAGE_MODE_SHARED}")));
        }
        if self.staging_copy_requested {
            return Err(ForgeError::GpuValidation("Metal unified memory forbids staging copies".into()));
        }
        if self.byte_len == 0 || self.byte_len > budget_bytes {
            return Err(ForgeError::GpuValidation(format!("Metal buffer size {} outside 1..={budget_bytes}", self.byte_len)));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MetalKernelBindingDesc {
    pub entry_point: String,
    pub msl_source: String,
    pub msl_blake3_hex: String,
    pub buffer_indices: Vec<u32>,
    pub total_shared_bytes: u64,
    pub storage_mode: String,
}

pub fn build_msl_kernel_binding(
    op: &Op,
    schedule: Schedule,
    entry_point: &str,
    buffers: &[MetalSharedBufferDesc],
    budget_bytes: u64,
) -> Result<MetalKernelBindingDesc, ForgeError> {
    if entry_point.trim().is_empty() {
        return Err(ForgeError::InvalidKernel("Metal entry_point must be non-empty".into()));
    }
    let mut total_shared_bytes = 0u64;
    for buf in buffers {
        buf.validate_unified_memory(budget_bytes)?;
        total_shared_bytes = total_shared_bytes.checked_add(buf.byte_len)
            .ok_or_else(|| ForgeError::GpuValidation("Metal shared buffer sum overflow".into()))?;
    }
    if total_shared_bytes > budget_bytes {
        return Err(ForgeError::GpuValidation(format!("aggregate Metal buffers ({total_shared_bytes}) > budget ({budget_bytes})")));
    }
    let msl_source = emit_msl_kernel(op, &schedule)?;
    let msl_blake3_hex = blake3::hash(msl_source.as_bytes()).to_hex().to_string();
    Ok(MetalKernelBindingDesc {
        entry_point: entry_point.to_string(), msl_source, msl_blake3_hex,
        buffer_indices: (0..buffers.len() as u32).collect(), total_shared_bytes,
        storage_mode: METAL_STORAGE_MODE_SHARED.to_string(),
    })
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkGraphNodeSpec {
    pub name: String,
    pub max_records: u32,
    pub record_stride_bytes: u32,
    pub local_root_args_bytes: u32,
    pub is_entry: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkGraphDispatchPlan {
    pub graph_name: String,
    pub target_profile: String,
    pub nodes: Vec<WorkGraphNodeSpec>,
    pub dxc_key: String,
    pub total_scratch_bytes: u64,
}

pub fn build_work_graph_dispatch_plan(
    graph_name: &str,
    hlsl_source: &str,
    entry_point: &str,
    nodes: Vec<WorkGraphNodeSpec>,
    flags: &[&str],
) -> Result<WorkGraphDispatchPlan, ForgeError> {
    if graph_name.trim().is_empty() || entry_point.trim().is_empty() || hlsl_source.trim().is_empty() {
        return Err(ForgeError::InvalidKernel("work graph name, entry, and HLSL must be non-empty".into()));
    }
    if nodes.is_empty() || nodes.len() > MAX_WORK_GRAPH_NODES {
        return Err(ForgeError::InvalidSchedule(format!(
            "work graph node count {} outside 1..={MAX_WORK_GRAPH_NODES}", nodes.len()
        )));
    }
    let mut seen = hashbrown::HashSet::with_capacity(nodes.len());
    let mut has_entry = false;
    let mut total_scratch_bytes = 0u64;
    for node in &nodes {
        if node.name.trim().is_empty() || !seen.insert(node.name.as_str()) {
            return Err(ForgeError::InvalidKernel("work graph node names must be unique".into()));
        }
        if node.max_records == 0 || node.record_stride_bytes == 0 || node.record_stride_bytes > MAX_WORK_GRAPH_RECORD_STRIDE_BYTES {
            return Err(ForgeError::InvalidSchedule(format!("invalid bounds for node {}", node.name)));
        }
        has_entry |= node.is_entry;
        let bytes = u64::from(node.max_records).checked_mul(u64::from(node.record_stride_bytes))
            .and_then(|b| b.checked_add(u64::from(node.local_root_args_bytes)))
            .ok_or_else(|| ForgeError::InvalidSchedule("work graph scratch overflow".into()))?;
        total_scratch_bytes = total_scratch_bytes.checked_add(bytes)
            .ok_or_else(|| ForgeError::InvalidSchedule("work graph total scratch overflow".into()))?;
    }
    if !has_entry {
        return Err(ForgeError::InvalidKernel("work graph requires at least one entry node".into()));
    }
    drop(seen);
    let dxc_key = cache_key_with_flags(hlsl_source, entry_point, DX12_WORK_GRAPH_TARGET_PROFILE, flags);
    Ok(WorkGraphDispatchPlan { graph_name: graph_name.to_string(), target_profile: DX12_WORK_GRAPH_TARGET_PROFILE.to_string(), nodes, dxc_key, total_scratch_bytes })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum NativeExecLane { VulkanCudaInterop, MetalUnifiedMemory, Dx12WorkGraphs, VulkanPortable, PortableFallback }

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NativeHardwareProbe {
    pub cuda: CudaRouteSupport,
    pub vulkan_available: bool,
    pub cuda_external_memory_kind: Option<ExternalMemoryKind>,
    pub metal_unified_memory: bool,
    pub metal_shared_budget_bytes: u64,
    pub dx12_sm68_work_graphs: bool,
    pub portable_target: TargetBackend,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NativeExecLanePlan {
    pub lane: NativeExecLane,
    pub target_backend: TargetBackend,
    pub external_memory: Option<ExternalMemoryKind>,
    pub zero_copy_capable: bool,
    pub rationale: &'static str,
}

/// Decision #9 priority: `Vulkan + CUDA` -> `Metal` -> `DX12` -> `Vulkan` -> `Fallback`.
pub fn select_native_exec_lane(probe: &NativeHardwareProbe) -> NativeExecLanePlan {
    let cuda_ready = probe.vulkan_available
        && probe.cuda.driver_available
        && probe.cuda.selected_device_matches
        && probe.cuda.compiler_available
        && matches!(probe.cuda.compute_capability, Some((1..=99, 0..=9)))
        && probe.cuda_external_memory_kind.is_some();
    if cuda_ready {
        return NativeExecLanePlan {
            lane: NativeExecLane::VulkanCudaInterop, target_backend: TargetBackend::CudaC,
            external_memory: probe.cuda_external_memory_kind, zero_copy_capable: true,
            rationale: "decision-9:p1:vulkan+cuda-zero-copy",
        };
    }
    if probe.metal_unified_memory && probe.metal_shared_budget_bytes > 0 {
        return NativeExecLanePlan {
            lane: NativeExecLane::MetalUnifiedMemory, target_backend: TargetBackend::Msl,
            external_memory: None, zero_copy_capable: true,
            rationale: "decision-9:p2:metal-unified-memory",
        };
    }
    if probe.dx12_sm68_work_graphs {
        return NativeExecLanePlan {
            lane: NativeExecLane::Dx12WorkGraphs, target_backend: TargetBackend::Hlsl,
            external_memory: None, zero_copy_capable: true,
            rationale: "decision-9:p3:dx12-sm68-work-graphs",
        };
    }
    if probe.vulkan_available {
        return NativeExecLanePlan {
            lane: NativeExecLane::VulkanPortable, target_backend: TargetBackend::Spirv,
            external_memory: None, zero_copy_capable: false,
            rationale: "decision-9:p4:vulkan-portable",
        };
    }
    NativeExecLanePlan {
        lane: NativeExecLane::PortableFallback, target_backend: probe.portable_target,
        external_memory: None, zero_copy_capable: false,
        rationale: "decision-9:p5:portable-fallback",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cuda_probe() -> NativeHardwareProbe {
        NativeHardwareProbe {
            cuda: CudaRouteSupport { driver_available: true, compiler_available: true, selected_device_matches: true, compute_capability: Some((8, 9)) },
            vulkan_available: true,
            cuda_external_memory_kind: Some(ExternalMemoryKind::Win32Handle),
            metal_unified_memory: true,
            metal_shared_budget_bytes: 1024 * 1024,
            dx12_sm68_work_graphs: true,
            portable_target: TargetBackend::Wgsl,
        }
    }

    #[test]
    fn decision_9_priority_order_is_strict() {
        assert_eq!(select_native_exec_lane(&cuda_probe()).lane, NativeExecLane::VulkanCudaInterop);
        let mut p = cuda_probe();
        p.cuda_external_memory_kind = None;
        assert_eq!(select_native_exec_lane(&p).lane, NativeExecLane::MetalUnifiedMemory);
        p.metal_unified_memory = false;
        assert_eq!(select_native_exec_lane(&p).lane, NativeExecLane::Dx12WorkGraphs);
        p.dx12_sm68_work_graphs = false;
        assert_eq!(select_native_exec_lane(&p).lane, NativeExecLane::VulkanPortable);
        p.vulkan_available = false;
        assert_eq!(select_native_exec_lane(&p).lane, NativeExecLane::PortableFallback);
    }

    #[test]
    fn timeline_sync_monotonic_and_zero_copy_rejects_staging_readback() {
        let mut owner = CudaExecOwnerState::new_vulkan_cuda(&cuda_probe()).unwrap();
        let bad = InteropBufferDesc { id: "buf".into(), byte_len: 4096, memory_kind: ExternalMemoryKind::Win32Handle, requires_host_staging_readback: true, alignment_bytes: 256 };
        assert!(owner.register_buffer(bad).is_err());
        let ok = InteropBufferDesc { id: "buf".into(), byte_len: 4096, memory_kind: ExternalMemoryKind::Win32Handle, requires_host_staging_readback: false, alignment_bytes: 256 };
        owner.register_buffer(ok.clone()).unwrap();
        let plan = CudaKernelLaunchPlan { entry_point: "k_main".into(), grid: [4, 1, 1], block: [256, 1, 1], shared_mem_bytes: 0, compute_capability: (8, 9), sync: TimelineSemaphoreSync::new(2, 2).unwrap(), buffers: vec![ok.clone()] };
        let synced = owner.record_launch(&plan).unwrap();
        assert_eq!((synced.vk_signal_value, synced.cuda_wait_value), (2, 2));
        assert!(owner.record_launch(&plan).is_err());
        let zero_wait = CudaKernelLaunchPlan { sync: TimelineSemaphoreSync::new(3, 0).unwrap(), buffers: vec![ok.clone()], ..plan.clone() };
        assert!(zero_wait.validate().is_err());
        assert!(owner.record_launch(&zero_wait).is_err());
        let regressed_wait = CudaKernelLaunchPlan { sync: TimelineSemaphoreSync::new(5, 1).unwrap(), buffers: vec![ok], ..plan };
        assert!(owner.record_launch(&regressed_wait).is_err());
        assert_eq!((owner.sync.vk_signal_value, owner.sync.cuda_wait_value, owner.submitted_launches), (2, 2, 1));
    }

    #[test]
    fn metal_shared_budget_and_dx12_work_graph_bounds() {
        let bufs = [MetalSharedBufferDesc::new_shared("a", 512), MetalSharedBufferDesc::new_shared("b", 512)];
        let bound = build_msl_kernel_binding(&Op::Gemv { tc: false }, Schedule::default(), "gemv_main", &bufs, 1024).unwrap();
        assert_eq!(bound.buffer_indices, vec![0, 1]);
        assert!(build_msl_kernel_binding(&Op::Gemv { tc: false }, Schedule::default(), "gemv_main", &bufs, 512).is_err());
        let nodes = vec![WorkGraphNodeSpec { name: "entry".into(), max_records: 16, record_stride_bytes: 64, local_root_args_bytes: 16, is_entry: true }];
        let wg = build_work_graph_dispatch_plan("cull", "[Shader(\"node\")] void entry() {}", "entry", nodes, &["-O3"]).unwrap();
        assert_eq!(wg.target_profile, DX12_WORK_GRAPH_TARGET_PROFILE);
        assert_eq!(wg.total_scratch_bytes, 16 * 64 + 16);
        let no_entry = vec![WorkGraphNodeSpec { name: "leaf".into(), max_records: 4, record_stride_bytes: 32, local_root_args_bytes: 0, is_entry: false }];
        assert!(build_work_graph_dispatch_plan("cull", "void leaf() {}", "leaf", no_entry, &[]).is_err());
    }
}
