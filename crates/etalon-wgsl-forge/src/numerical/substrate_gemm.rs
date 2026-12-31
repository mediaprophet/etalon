//! The portable **wgpu f32 GEMM** — the execute half of the bridge. Until now
//! `compute_bridge` only *probed* and *planned*; this actually runs a kernel on the GPU
//! and reads the result back, reusing the exact wgpu idioms the capability benchmark
//! ([`crate::numerical::substrate_gemm`]) already uses on this hardware.
//!
//! It is **f32** by design: portable GPUs (and WGSL) are f32, and this is the precision
//! the throughput-bound consumers (KGE scoring, dense swarm jobs, and later the GGUF
//! inference path) actually want. The f64 scientific kernels stay on the CPU reference —
//! the bridge never silently downcasts them.
//!
//! Correctness is gated against the CPU reference before this path may be a default
//! (§13); see the test and [`super::execute`].

use std::sync::mpsc;
use std::sync::OnceLock;

pub const TILE_SIZE: u32 = 16;

#[inline]
const fn workgroup_dims(m: usize, n: usize) -> (u32, u32, u32) {
    (
        (n as u32).div_ceil(TILE_SIZE),
        (m as u32).div_ceil(TILE_SIZE),
        1,
    )
}

/// A ready-to-dispatch GEMM context: one device/queue/pipeline, built once.
pub struct WgpuGemm {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    /// `maxStorageBufferBindingSize` — a job whose largest buffer exceeds this falls
    /// back to CPU (no tiling yet; a correct fallback, not a stub).
    max_buffer_bytes: u64,
    pub adapter_label: String,
}

fn backend_rank(b: wgpu::Backend) -> u8 {
    match b {
        wgpu::Backend::Metal => 0,
        wgpu::Backend::Dx12 => 1,
        wgpu::Backend::Vulkan => 2,
        wgpu::Backend::Gl => 3,
        _ => 4,
    }
}

impl WgpuGemm {
    /// Build the context on the best available non-CPU adapter, or `None` if headless.
    fn create() -> Option<Self> {
        let instance = wgpu::Instance::default();
        let mut cand: Vec<(u8, wgpu::Adapter, wgpu::AdapterInfo)> = Vec::new();
        for adapter in pollster::block_on(instance.enumerate_adapters(wgpu::Backends::all())) {
            let info = adapter.get_info();
            if info.device_type == wgpu::DeviceType::Cpu || info.device == 0 {
                continue;
            }
            cand.push((backend_rank(info.backend), adapter, info));
        }
        cand.sort_by_key(|(r, _, _)| *r);
        let (_, adapter, info) = cand.into_iter().next()?;
        Self::from_adapter(adapter, info)
    }

    fn from_adapter(adapter: wgpu::Adapter, info: wgpu::AdapterInfo) -> Option<Self> {
        let (device, queue) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).ok()?;
        let max_buffer_bytes = device.limits().max_storage_buffer_binding_size as u64;

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gemm_substrate"),
            source: wgpu::ShaderSource::Wgsl(include_str!("assets/gemm_substrate.wgsl").into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("gemm_substrate_pipeline"),
            layout: None,
            module: &shader,
            entry_point: Some("gemm"),
            compilation_options: Default::default(),
            cache: None,
        });
        Some(Self {
            device,
            queue,
            pipeline,
            max_buffer_bytes,
            adapter_label: format!("{} [{:?}]", info.name, info.backend),
        })
    }

    /// Can this context run an `m×k · k×n` job without exceeding the buffer limit?
    pub fn fits(&self, m: usize, k: usize, n: usize) -> bool {
        let f32_bytes = |elems: usize| (elems * 4) as u64;
        f32_bytes(m * k) <= self.max_buffer_bytes
            && f32_bytes(k * n) <= self.max_buffer_bytes
            && f32_bytes(m * n) <= self.max_buffer_bytes
    }

    /// `C = A · B` on the GPU. `a` is `m×k`, `b` is `k×n`, result is `m×n` row-major.
    /// Returns `None` if the job does not fit (caller falls back to CPU).
    pub fn gemm(&self, m: usize, k: usize, n: usize, a: &[f32], b: &[f32]) -> Option<Vec<f32>> {
        if a.len() != m * k || b.len() != k * n || !self.fits(m, k, n) {
            return None;
        }
        let dev = &self.device;
        let storage_in = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
        let buf = |contents: &[u8], usage: wgpu::BufferUsages| {
            let b = dev.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: contents.len().max(4) as u64,
                usage,
                mapped_at_creation: false,
            });
            self.queue.write_buffer(&b, 0, contents);
            b
        };
        let a_buf = buf(bytemuck::cast_slice(a), storage_in);
        let b_buf = buf(bytemuck::cast_slice(b), storage_in);
        let mut dims = [0u8; 16];
        dims[0..4].copy_from_slice(&(m as u32).to_le_bytes());
        dims[4..8].copy_from_slice(&(k as u32).to_le_bytes());
        dims[8..12].copy_from_slice(&(n as u32).to_le_bytes());
        let dims_buf = buf(
            &dims,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );

        let out_bytes = (m * n * 4).max(4) as u64;
        let out = dev.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: out_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let staging = dev.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: out_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind = dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: a_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: b_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: dims_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: out.as_entire_binding(),
                },
            ],
        });

        let mut enc = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: None,
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bind, &[]);
            let (wx, wy, wz) = workgroup_dims(m, n);
            pass.dispatch_workgroups(wx, wy, wz);
        }
        enc.copy_buffer_to_buffer(&out, 0, &staging, 0, out_bytes);
        self.queue.submit(Some(enc.finish()))?;

        let (tx, rx) = mpsc::channel();
        staging.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        dev.poll(wgpu::PollType::wait_indefinitely()).ok()?;
        rx.recv().ok()?.ok()?;
        let data = staging
            .slice(..)
            .get_mapped_range()
            .expect("wgpu buffer map_range failed");
        let result: Vec<f32> = bytemuck::cast_slice(&data).to_vec();
        drop(data);
        staging.unmap();
        Some(result)
    }
}

/// The process-wide GEMM context — built once on first use (lazily), `None` if headless.
/// `device`/`queue`/`pipeline` are `Send + Sync`, so a single context is shared safely.
static GPU_GEMM: OnceLock<Option<WgpuGemm>> = OnceLock::new();

/// Borrow the shared GPU GEMM context, if a GPU is present.
pub fn shared() -> Option<&'static WgpuGemm> {
    GPU_GEMM.get_or_init(WgpuGemm::create).as_ref()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// CPU reference for the correctness gate.
    fn cpu_gemm(m: usize, k: usize, n: usize, a: &[f32], b: &[f32]) -> Vec<f32> {
        let mut c = vec![0.0f32; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut s = 0.0f32;
                for l in 0..k {
                    s += a[i * k + l] * b[l * n + j];
                }
                c[i * n + j] = s;
            }
        }
        c
    }

    fn test_context() -> Option<WgpuGemm> {
        let instance = wgpu::Instance::default();
        let mut adapters: Vec<(u8, u8, wgpu::Adapter, wgpu::AdapterInfo)> =
            pollster::block_on(instance.enumerate_adapters(wgpu::Backends::all()))
                .into_iter()
                .map(|adapter| {
                    let info = adapter.get_info();
                    let cpu_rank = u8::from(info.device_type == wgpu::DeviceType::Cpu);
                    (cpu_rank, backend_rank(info.backend), adapter, info)
                })
                .collect();
        adapters.sort_by_key(|(cpu_rank, br, _, _)| (*cpu_rank, *br));
        for (_, _, adapter, info) in adapters {
            if let Some(ctx) = WgpuGemm::from_adapter(adapter, info) {
                return Some(ctx);
            }
        }
        None
    }

    #[test]
    fn workgroup_dims_map_cols_to_x_and_rows_to_y() {
        assert_eq!(workgroup_dims(19, 23), (2, 2, 1));
        assert_eq!(workgroup_dims(17, 33), (3, 2, 1));
        assert_eq!(workgroup_dims(16, 16), (1, 1, 1));
        assert_eq!(workgroup_dims(1, 32), (2, 1, 1));
    }

    #[cfg(feature = "prism-validate")]
    fn assert_barriers_uniform(
        func: &prism::Function,
        block: &prism::Block,
        fn_idx: usize,
        mut ctrl: crate::arena_passes::UniformityLevel,
        report: &crate::arena_passes::UniformityReport,
        barrier_count: &mut usize,
        cause: &mut Option<String>,
    ) -> (
        Option<crate::arena_passes::UniformityLevel>,
        Option<crate::arena_passes::UniformityLevel>,
        Option<crate::arena_passes::UniformityLevel>,
    ) {
        use crate::arena_passes::UniformityLevel;
        let join_opt = |a: Option<UniformityLevel>, b: Option<UniformityLevel>| match (a, b) {
            (Some(x), Some(y)) => Some(x.join(y)),
            (Some(x), None) | (None, Some(x)) => Some(x),
            (None, None) => None,
        };
        let level_of = |expr: prism::Handle<prism::Expression>| {
            report
                .expression_levels
                .get(&(fn_idx, expr.index()))
                .copied()
                .unwrap_or(UniformityLevel::Varying)
        };
        let (mut ret, mut brk, mut cont) = (None, None, None);
        for stmt in block.iter() {
            match stmt {
                prism::Statement::ControlBarrier(_) | prism::Statement::MemoryBarrier(_) => {
                    assert!(
                        ctrl.is_uniform(),
                        "barrier reached under non-uniform control flow: {ctrl:?} (cause: {cause:?})"
                    );
                    *barrier_count += 1;
                }
                prism::Statement::Block(inner) => {
                    let (er, eb, ec) = assert_barriers_uniform(
                        func,
                        inner,
                        fn_idx,
                        ctrl,
                        report,
                        barrier_count,
                        cause,
                    );
                    ret = join_opt(ret, er);
                    brk = join_opt(brk, eb);
                    cont = join_opt(cont, ec);
                    if let Some(t) = join_opt(er, join_opt(eb, ec)) {
                        ctrl = ctrl.join(t);
                    }
                }
                prism::Statement::If {
                    condition,
                    accept,
                    reject,
                } => {
                    let cond_lvl = level_of(*condition);
                    let prev_cause = cause.clone();
                    if ctrl.is_uniform() && !cond_lvl.is_uniform() {
                        *cause = Some(format!(
                            "if cond {:?} ({cond_lvl:?})",
                            func.expressions[*condition]
                        ));
                    }
                    let next = ctrl.join(cond_lvl);
                    let (ar, ab, ac) = assert_barriers_uniform(
                        func,
                        accept,
                        fn_idx,
                        next,
                        report,
                        barrier_count,
                        cause,
                    );
                    let (rr, rb, rc) = assert_barriers_uniform(
                        func,
                        reject,
                        fn_idx,
                        next,
                        report,
                        barrier_count,
                        cause,
                    );
                    *cause = prev_cause;
                    let (er, eb, ec) = (join_opt(ar, rr), join_opt(ab, rb), join_opt(ac, rc));
                    ret = join_opt(ret, er);
                    brk = join_opt(brk, eb);
                    cont = join_opt(cont, ec);
                    if let Some(t) = join_opt(er, join_opt(eb, ec)) {
                        if ctrl.is_uniform() && !t.is_uniform() {
                            *cause = Some(format!(
                                "if exit cond {:?} ({cond_lvl:?})",
                                func.expressions[*condition]
                            ));
                        }
                        ctrl = ctrl.join(t);
                    }
                }
                prism::Statement::Loop {
                    body,
                    continuing,
                    break_if,
                } => {
                    let bi_lvl = break_if.map(level_of);
                    let next = break_if.map_or(ctrl, |expr| ctrl.join(level_of(expr)));
                    let prev_cause = cause.clone();
                    if ctrl.is_uniform() && !next.is_uniform() {
                        *cause = Some(format!("loop break_if {break_if:?} ({bi_lvl:?})"));
                    }
                    let (br, bb, bc) = assert_barriers_uniform(
                        func,
                        body,
                        fn_idx,
                        next,
                        report,
                        barrier_count,
                        cause,
                    );
                    let cont_ctrl = join_opt(br, join_opt(bb, bc)).map_or(next, |t| next.join(t));
                    let (cr, cb, _) = assert_barriers_uniform(
                        func,
                        continuing,
                        fn_idx,
                        cont_ctrl,
                        report,
                        barrier_count,
                        cause,
                    );
                    *cause = prev_cause;
                    let er = join_opt(br, cr);
                    let eb = join_opt(bb, cb);
                    ret = join_opt(ret, er);
                    if let Some(t) = join_opt(er, eb) {
                        ctrl = ctrl.join(t);
                    }
                }
                prism::Statement::Switch { selector, cases } => {
                    let next = ctrl.join(level_of(*selector));
                    let (mut er, mut ec) = (None, None);
                    for case in cases {
                        let (cr, _, cc) = assert_barriers_uniform(
                            func,
                            &case.body,
                            fn_idx,
                            next,
                            report,
                            barrier_count,
                            cause,
                        );
                        er = join_opt(er, cr);
                        ec = join_opt(ec, cc);
                    }
                    ret = join_opt(ret, er);
                    cont = join_opt(cont, ec);
                    if let Some(t) = join_opt(er, ec) {
                        ctrl = ctrl.join(t);
                    }
                }
                prism::Statement::Return { .. } | prism::Statement::Kill => {
                    ret = join_opt(ret, Some(ctrl));
                }
                prism::Statement::Break => {
                    brk = join_opt(brk, Some(ctrl));
                }
                prism::Statement::Continue => {
                    cont = join_opt(cont, Some(ctrl));
                }
                _ => {}
            }
        }
        (ret, brk, cont)
    }

    #[cfg(feature = "prism-validate")]
    #[test]
    fn gemm_substrate_wgsl_validates_uniform_tiling_and_coalesced_layout() {
        use crate::arena_passes::uniformity_lattice::{
            analyze_and_lower_uniformity, verify_no_nonuniform_implicit_samples, UniformityLevel,
            UniformityStrategy,
        };

        let src = include_str!("assets/gemm_substrate.wgsl");
        assert!(src.is_ascii(), "gemm_substrate.wgsl must be ASCII only");
        assert!(src.contains("var<workgroup> tile_a: array<f32, 256>;"));
        assert!(src.contains("var<workgroup> tile_b: array<f32, 256>;"));
        assert!(src.contains("@workgroup_size(16, 16, 1)"));
        assert!(src.contains("let row = gid.y;"));
        assert!(src.contains("let col = gid.x;"));
        assert!(src.contains("workgroupBarrier();"));
        assert!(src.contains("fma("));
        assert!(
            !src.contains("return;"),
            "gemm_substrate.wgsl must not early-return around workgroupBarrier()"
        );

        let mut module = prism::front::wgsl::parse_str(src).expect("WGSL parse failed");
        prism::valid::Validator::new(
            prism::valid::ValidationFlags::all(),
            prism::valid::Capabilities::all(),
        )
        .validate(&module)
        .expect("prism validation failed");

        let mut layouter = prism::proc::Layouter::default();
        layouter.update(module.to_ctx()).expect("layouter failed");
        let (dims_handle, dims_ty) = module
            .types
            .iter()
            .find(|(_, t)| t.name.as_deref() == Some("Dims"))
            .expect("Dims struct missing");
        let prism::TypeInner::Struct { members, span } = &dims_ty.inner else {
            panic!("Dims is not a struct");
        };
        assert_eq!(*span, 16);
        assert_eq!(layouter[dims_handle].alignment * 1u32, 4);
        assert_eq!(members.len(), 4);
        assert_eq!(members[0].offset, 0);
        assert_eq!(members[1].offset, 4);
        assert_eq!(members[2].offset, 8);
        assert_eq!(members[3].offset, 12);

        let ep = &module.entry_points[0];
        assert_eq!(ep.name, "gemm");
        assert_eq!(ep.workgroup_size, [16, 16, 1]);

        let report = analyze_and_lower_uniformity(
            &mut module,
            UniformityStrategy::HoistDerivativesToSampleGrad,
        )
        .expect("uniformity analysis failed");
        assert!(report.rewritten_samples.is_empty());
        verify_no_nonuniform_implicit_samples(&module).expect("nonuniform sample check failed");
        let mut barrier_count = 0usize;
        let mut cause = None;
        assert_barriers_uniform(
            &module.entry_points[0].function,
            &module.entry_points[0].function.body,
            module.functions.len(),
            UniformityLevel::Uniform,
            &report,
            &mut barrier_count,
            &mut cause,
        );
        assert_eq!(
            barrier_count, 2,
            "expected two uniform workgroupBarrier calls"
        );
    }

    #[test]
    fn substrate_gemm_matches_cpu_reference_when_gpu_present() {
        let Some(ctx) = test_context() else {
            eprintln!("[skip] no GPU or software adapter present -- substrate GEMM runs on CPU");
            return;
        };
        eprintln!("[substrate GEMM] adapter = {}", ctx.adapter_label);
        for (m, k, n) in [
            (19usize, 37usize, 23usize),
            (33, 17, 41),
            (16, 16, 16),
            (17, 32, 15),
            (1, 33, 1),
            (19, 0, 23),
        ] {
            let a: Vec<f32> = (0..m * k).map(|i| ((i % 13) as f32) * 0.1 - 0.5).collect();
            let b: Vec<f32> = (0..k * n).map(|i| ((i % 7) as f32) * 0.2 - 0.3).collect();
            let gpu = ctx.gemm(m, k, n, &a, &b).expect("job fits");
            let cpu = cpu_gemm(m, k, n, &a, &b);
            assert_eq!(gpu.len(), cpu.len(), "len mismatch for ({m}, {k}, {n})");
            let max_err = gpu
                .iter()
                .zip(&cpu)
                .map(|(g, c)| (g - c).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_err < 1e-3,
                "GPU vs CPU max abs err {max_err} for ({m}, {k}, {n})"
            );
        }
    }
}
