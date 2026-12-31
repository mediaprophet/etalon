//! Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.
#[cfg(all(target_os = "macos", feature = "native-metal-gpu"))]
use super::*;
#[cfg(all(target_os = "macos", feature = "native-metal-gpu"))]
use std::cell::RefCell;

#[cfg(any(test, all(target_os = "macos", feature = "native-metal-gpu")))]
const MIN_LOGITS_POOL_BYTES: u64 = 4096;
#[cfg(all(target_os = "macos", feature = "native-metal-gpu"))]
const ARGMAX_POLL_SLICE: std::time::Duration = std::time::Duration::from_millis(5);
#[cfg(all(target_os = "macos", feature = "native-metal-gpu"))]
const ARGMAX_POLL_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(5);

#[cfg(any(test, all(target_os = "macos", feature = "native-metal-gpu")))]
#[inline]
fn next_logits_capacity(current: u64, needed: u64, max_bytes: u64) -> Option<u64> {
    let min_needed = needed.max(4);
    if min_needed > max_bytes || max_bytes < 4 {
        return None;
    }
    if current >= min_needed && current <= max_bytes {
        return Some(current);
    }
    let target = min_needed.max(MIN_LOGITS_POOL_BYTES).min(max_bytes);
    match target.checked_next_power_of_two() {
        Some(pow2) if pow2 <= max_bytes => Some(pow2),
        _ => Some(max_bytes),
    }
}

#[cfg(all(target_os = "macos", feature = "native-metal-gpu"))]
struct MetalMegaGpuPipeline {
    // Weak core-device key detects replacement or destroy()-invalidation; cached GPU handles
    // still retain internal Arc<Device> until clear_metal_argmax_pool() or thread exit.
    owner: std::sync::Weak<wgpu::wgc::device::Device>,
    pipeline: wgpu::ComputePipeline,
    bgl: wgpu::BindGroupLayout,
    logits_buf: wgpu::Buffer,
    logits_capacity: u64,
    out_buf: wgpu::Buffer,
    read_buf: wgpu::Buffer,
    params_buf: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
}

#[cfg(any(test, all(target_os = "macos", feature = "native-metal-gpu")))]
#[inline]
fn weak_owner_matches<T>(owner: &std::sync::Weak<T>, current: &std::sync::Arc<T>) -> bool {
    owner
        .upgrade()
        .is_some_and(|prev| std::sync::Arc::ptr_eq(&prev, current))
}

#[cfg(all(target_os = "macos", feature = "native-metal-gpu"))]
impl MetalMegaGpuPipeline {
    fn matches_device(&self, core: &std::sync::Arc<wgpu::wgc::device::Device>) -> bool {
        weak_owner_matches(&self.owner, core) && core.is_valid()
    }
}

#[cfg(all(target_os = "macos", feature = "native-metal-gpu"))]
thread_local! {
    static METAL_ARGMAX_POOL: RefCell<Option<MetalMegaGpuPipeline>> = const { RefCell::new(None) };
}

#[cfg(all(target_os = "macos", feature = "native-metal-gpu"))]
pub fn clear_metal_argmax_pool() {
    METAL_ARGMAX_POOL.with(|cell| {
        *cell.borrow_mut() = None;
    });
}

#[cfg(all(target_os = "macos", feature = "native-metal-gpu"))]
fn create_bind_group(
    device: &wgpu::Device,
    bgl: &wgpu::BindGroupLayout,
    logits_buf: &wgpu::Buffer,
    out_buf: &wgpu::Buffer,
    params_buf: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("metal_mega_bg"),
        layout: bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: logits_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: out_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: params_buf.as_entire_binding(),
            },
        ],
    })
}

#[cfg(all(target_os = "macos", feature = "native-metal-gpu"))]
fn init_argmax_pool(
    device: &wgpu::Device,
    core: &std::sync::Arc<wgpu::wgc::device::Device>,
    needed_bytes: u64,
    max_bytes: u64,
) -> Option<MetalMegaGpuPipeline> {
    const SHADER: &str = r#"
        struct ArgmaxParams {
            len: u32,
            _pad0: u32,
            _pad1: u32,
            _pad2: u32,
        }
        @group(0) @binding(0) var<storage, read> logits: array<f32>;
        @group(0) @binding(1) var<storage, read_write> best_out: array<u32>;
        @group(0) @binding(2) var<uniform> params: ArgmaxParams;
        var<workgroup> s_val: array<f32, 256>;
        var<workgroup> s_idx: array<u32, 256>;
        @compute @workgroup_size(256)
        fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
            let n = min(params.len, arrayLength(&logits));
            let tid = lid.x;
            var local_val: f32 = -3.402823466e+38;
            var local_idx: u32 = 0u;
            var i: u32 = tid;
            while (i < n) {
                let v = logits[i];
                if (v > local_val || (v == local_val && i < local_idx)) {
                    local_val = v;
                    local_idx = i;
                }
                i = i + 256u;
            }
            s_val[tid] = local_val;
            s_idx[tid] = local_idx;
            workgroupBarrier();
            var stride: u32 = 128u;
            while (stride > 0u) {
                if (tid < stride) {
                    let rv = s_val[tid + stride];
                    let ri = s_idx[tid + stride];
                    let lv = s_val[tid];
                    let li = s_idx[tid];
                    if (rv > lv || (rv == lv && ri < li)) {
                        s_val[tid] = rv;
                        s_idx[tid] = ri;
                    }
                }
                workgroupBarrier();
                stride = stride >> 1u;
            }
            if (tid == 0u) {
                best_out[0] = s_idx[0];
            }
        }
    "#;
    let sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("metal_mega_argmax_wgsl"),
        source: wgpu::ShaderSource::Wgsl(SHADER.into()),
    });
    let storage_entry = |binding, read_only| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        count: None,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
    };
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("metal_mega_bgl"),
        entries: &[
            storage_entry(0, true),
            storage_entry(1, false),
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::COMPUTE,
                count: None,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
            },
        ],
    });
    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("metal_mega_pl"),
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("metal_mega_pipeline"),
        layout: Some(&pl),
        module: &sm,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let logits_capacity = next_logits_capacity(0, needed_bytes, max_bytes)?;
    let mk_buf = |label, size, usage| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage,
            mapped_at_creation: false,
        })
    };
    let logits_buf = mk_buf(
        "metal_logits",
        logits_capacity,
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
    );
    let out_buf = mk_buf(
        "metal_best",
        4,
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    );
    let read_buf = mk_buf(
        "metal_read",
        4,
        wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
    );
    let params_buf = mk_buf(
        "metal_argmax_params",
        16,
        wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
    );
    let bind_group = create_bind_group(device, &bgl, &logits_buf, &out_buf, &params_buf);
    Some(MetalMegaGpuPipeline {
        owner: std::sync::Arc::downgrade(core),
        pipeline,
        bgl,
        logits_buf,
        logits_capacity,
        out_buf,
        read_buf,
        params_buf,
        bind_group,
    })
}

#[cfg(all(target_os = "macos", feature = "native-metal-gpu"))]
pub(super) fn try_gpu_single_fence_argmax(logits: &[f32]) -> Option<u32> {
    if logits.is_empty() || logits.len() > u32::MAX as usize {
        return None;
    }
    let needed = (logits.len() as u64).checked_mul(std::mem::size_of::<f32>() as u64)?;
    let ctx = device_source::get()?;
    let core = ctx.device.as_core()?;
    if !core.is_valid() {
        METAL_ARGMAX_POOL.with(|cell| {
            *cell.borrow_mut() = None;
        });
        return None;
    }
    let limits = ctx.device.limits();
    let max_logits_bytes = limits
        .max_buffer_size
        .min(limits.max_storage_buffer_binding_size)
        & !3u64;
    if needed > max_logits_bytes || max_logits_bytes < 4 {
        return None;
    }
    let logits_bytes: &[u8] = bytemuck::cast_slice(logits);

    METAL_ARGMAX_POOL.with(|cell| {
        let mut slot = cell.borrow_mut();
        let needs_init = slot.as_ref().is_none_or(|p| !p.matches_device(&core));
        if needs_init {
            *slot = init_argmax_pool(&ctx.device, &core, needed, max_logits_bytes);
        }
        let pool = slot.as_mut()?;
        if needed > pool.logits_capacity || pool.logits_capacity > max_logits_bytes {
            let new_cap = next_logits_capacity(pool.logits_capacity, needed, max_logits_bytes)?;
            pool.logits_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("metal_logits"),
                size: new_cap,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            pool.logits_capacity = new_cap;
            pool.bind_group = create_bind_group(
                &ctx.device,
                &pool.bgl,
                &pool.logits_buf,
                &pool.out_buf,
                &pool.params_buf,
            );
        }
        let params = [logits.len() as u32, 0u32, 0u32, 0u32];
        ctx.queue.write_buffer(&pool.logits_buf, 0, logits_bytes);
        ctx.queue
            .write_buffer(&pool.params_buf, 0, bytemuck::cast_slice(&params));

        let mut encoder = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("metal_mega_enc"),
            });
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("metal_mega_pass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&pool.pipeline);
            cpass.set_bind_group(0, &pool.bind_group, &[]);
            cpass.dispatch_workgroups(1, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&pool.out_buf, 0, &pool.read_buf, 0, 4);
        let submission = ctx.queue.submit(Some(encoder.finish()));

        let slice = pool.read_buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        if ctx.device.poll(wgpu::PollType::Poll).is_err() {
            pool.read_buf.unmap();
            return None;
        }
        let map_res = match rx.try_recv() {
            Ok(res) => Some(res),
            Err(std::sync::mpsc::TryRecvError::Disconnected) => None,
            Err(std::sync::mpsc::TryRecvError::Empty) => {
                let start = std::time::Instant::now();
                loop {
                    let elapsed = start.elapsed();
                    if elapsed >= ARGMAX_POLL_TIMEOUT {
                        break None;
                    }
                    let wait = ARGMAX_POLL_SLICE.min(ARGMAX_POLL_TIMEOUT - elapsed);
                    match ctx.device.poll(wgpu::PollType::Wait {
                        submission_index: submission.clone(),
                        timeout: Some(wait),
                    }) {
                        Ok(_) | Err(wgpu::PollError::Timeout) => {}
                        Err(_) => break None,
                    }
                    match rx.try_recv() {
                        Ok(res) => break Some(res),
                        Err(std::sync::mpsc::TryRecvError::Empty) => continue,
                        Err(std::sync::mpsc::TryRecvError::Disconnected) => break None,
                    }
                }
            }
        };
        let Some(Ok(())) = map_res else {
            pool.read_buf.unmap();
            return None;
        };
        let mapped = match slice.get_mapped_range() {
            Ok(view) => view,
            Err(_) => {
                pool.read_buf.unmap();
                return None;
            }
        };
        let token = u32::from_le_bytes([mapped[0], mapped[1], mapped[2], mapped[3]]);
        drop(mapped);
        pool.read_buf.unmap();
        Some(token)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn next_logits_capacity_clamps_and_rejects_over_limit() {
        let limit = 128 * 1024 * 1024u64;
        assert_eq!(next_logits_capacity(0, 16, limit), Some(MIN_LOGITS_POOL_BYTES));
        assert_eq!(
            next_logits_capacity(MIN_LOGITS_POOL_BYTES, 1024, limit),
            Some(MIN_LOGITS_POOL_BYTES)
        );
        assert_eq!(next_logits_capacity(4096, 4097, limit), Some(8192));
        assert_eq!(next_logits_capacity(8192, 8192, limit), Some(8192));
        assert_eq!(next_logits_capacity(0, 129 * 1024 * 1024, limit), None);
        let non_pow2 = 120 * 1024 * 1024u64;
        assert_eq!(
            next_logits_capacity(0, 100 * 1024 * 1024, non_pow2),
            Some(non_pow2)
        );
        assert_eq!(next_logits_capacity(0, 16, 1024), Some(1024));
        assert_eq!(next_logits_capacity(0, 16, 2), None);
        assert_eq!(next_logits_capacity(0, u64::MAX, limit), None);
    }

    #[test]
    fn weak_owner_pruning_drops_dead_and_mismatched_owners() {
        let first = std::sync::Arc::new(1u8);
        let second = std::sync::Arc::new(2u8);
        let weak = std::sync::Arc::downgrade(&first);
        assert!(weak_owner_matches(&weak, &first));
        assert!(!weak_owner_matches(&weak, &second));
        drop(first);
        assert!(!weak_owner_matches(&weak, &second));
        assert!(weak.upgrade().is_none());
    }
}
