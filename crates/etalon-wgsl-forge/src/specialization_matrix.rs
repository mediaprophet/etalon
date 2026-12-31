//! Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.
//! 4-Tier Specialization Matrix preventing main-thread PSO hitching via instant Tier 3 fallback.

use std::collections::{BTreeMap, BTreeSet};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::mpsc::{self, Receiver, SyncSender, TrySendError};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};

use serde::{Deserialize, Serialize};
use crate::arena_passes::canonical_hash::CanonicalCacheKey;

pub const DEFAULT_TIER4_QUEUE_BOUND: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpecializationTier {
    Tier1DynamicUniform,
    Tier2OverrideConst,
    Tier3BindlessTable,
    Tier4StructuralAst,
}

#[derive(Clone, Debug, PartialEq)]
pub enum SpecializationDelta {
    UniformWrite { buffer_id: u64, offset: u64, payload: Vec<u8> },
    OverrideConstants { overrides: BTreeMap<String, f64> },
    BindlessMaterialUpdate { slot: u32, material_id: u32, table_generation: u64 },
    StructuralAstChange { ast_key: CanonicalCacheKey, reason: String },
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompiledVariant {
    pub ast_key: CanonicalCacheKey,
    pub variant_id: u64,
    pub artifact_bytes_len: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub enum DispatchAction {
    WriteUniform { buffer_id: u64, offset: u64, payload: Vec<u8> },
    BindOverridePipeline { override_hash: [u8; 32], pipeline_id: u64, overrides: BTreeMap<String, f64>, cached: bool },
    UpdateBindlessSlot { slot: u32, material_id: u32, table_generation: u64 },
    BindCompiledTier4 { ast_key: CanonicalCacheKey, variant: CompiledVariant },
    UseFallbackAndCompileAsync { ast_key: CanonicalCacheKey, fallback_ubershader_id: u64, job_id: Option<u64> },
}

type CompileJobFn = Box<dyn FnOnce() -> Result<CompiledVariant, String> + Send + 'static>;

enum WorkerMsg {
    Compile { ast_key: CanonicalCacheKey, job: CompileJobFn },
    Shutdown,
}

struct InflightGuard {
    ast_key: CanonicalCacheKey,
    inflight: Arc<Mutex<BTreeSet<CanonicalCacheKey>>>,
}

impl Drop for InflightGuard {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.inflight.lock() {
            guard.remove(&self.ast_key);
        }
    }
}

pub struct SpecializationMatrix {
    fallback_ubershader_id: u64,
    override_cache: BTreeMap<[u8; 32], u64>,
    next_pipeline_id: u64,
    next_job_id: u64,
    ready_variants: Arc<Mutex<BTreeMap<CanonicalCacheKey, CompiledVariant>>>,
    failed_variants: Arc<Mutex<BTreeMap<CanonicalCacheKey, String>>>,
    inflight: Arc<Mutex<BTreeSet<CanonicalCacheKey>>>,
    tx: Option<SyncSender<WorkerMsg>>,
    workers: Vec<JoinHandle<()>>,
}

impl SpecializationMatrix {
    pub fn new(fallback_ubershader_id: u64, worker_threads: usize) -> Self {
        Self::with_queue_bound(fallback_ubershader_id, worker_threads, DEFAULT_TIER4_QUEUE_BOUND)
    }

    pub fn with_queue_bound(fallback_ubershader_id: u64, worker_threads: usize, queue_bound: usize) -> Self {
        let count = worker_threads.clamp(1, 4);
        let (tx, rx) = mpsc::sync_channel::<WorkerMsg>(queue_bound.max(1));
        let rx = Arc::new(Mutex::new(rx));
        let ready_variants = Arc::new(Mutex::new(BTreeMap::new()));
        let failed_variants = Arc::new(Mutex::new(BTreeMap::new()));
        let inflight = Arc::new(Mutex::new(BTreeSet::new()));
        let mut workers = Vec::with_capacity(count);
        for idx in 0..count {
            let (rx_c, ready_c, failed_c, inf_c) = (
                Arc::clone(&rx), Arc::clone(&ready_variants), Arc::clone(&failed_variants), Arc::clone(&inflight),
            );
            let handle = thread::Builder::new()
                .name(format!("etalon-tier4-{idx}"))
                .spawn(move || worker_loop(rx_c, ready_c, failed_c, inf_c))
                .expect("failed to spawn Tier 4 specialization worker");
            workers.push(handle);
        }
        Self {
            fallback_ubershader_id,
            override_cache: BTreeMap::new(),
            next_pipeline_id: 1,
            next_job_id: 1,
            ready_variants,
            failed_variants,
            inflight,
            tx: Some(tx),
            workers,
        }
    }

    pub const fn classify(delta: &SpecializationDelta) -> SpecializationTier {
        match delta {
            SpecializationDelta::UniformWrite { .. } => SpecializationTier::Tier1DynamicUniform,
            SpecializationDelta::OverrideConstants { .. } => SpecializationTier::Tier2OverrideConst,
            SpecializationDelta::BindlessMaterialUpdate { .. } => SpecializationTier::Tier3BindlessTable,
            SpecializationDelta::StructuralAstChange { .. } => SpecializationTier::Tier4StructuralAst,
        }
    }

    pub const fn fallback_ubershader_id(&self) -> u64 { self.fallback_ubershader_id }

    pub fn hash_overrides(overrides: &BTreeMap<String, f64>) -> [u8; 32] {
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"etalon-tier2-overrides-v1");
        for (k, v) in overrides {
            hasher.update(&(k.len() as u32).to_le_bytes());
            hasher.update(k.as_bytes());
            let norm = if *v == 0.0 { 0.0f64.to_bits() } else { v.to_bits() };
            hasher.update(&norm.to_le_bytes());
        }
        *hasher.finalize().as_bytes()
    }

    pub fn dispatch(&mut self, delta: SpecializationDelta, compile_fn: Option<CompileJobFn>) -> DispatchAction {
        match delta {
            SpecializationDelta::UniformWrite { buffer_id, offset, payload } => {
                DispatchAction::WriteUniform { buffer_id, offset, payload }
            }
            SpecializationDelta::OverrideConstants { overrides } => {
                let override_hash = Self::hash_overrides(&overrides);
                if let Some(&pipeline_id) = self.override_cache.get(&override_hash) {
                    DispatchAction::BindOverridePipeline { override_hash, pipeline_id, overrides, cached: true }
                } else {
                    let pipeline_id = self.next_pipeline_id;
                    self.next_pipeline_id = self.next_pipeline_id.saturating_add(1);
                    self.override_cache.insert(override_hash, pipeline_id);
                    DispatchAction::BindOverridePipeline { override_hash, pipeline_id, overrides, cached: false }
                }
            }
            SpecializationDelta::BindlessMaterialUpdate { slot, material_id, table_generation } => {
                DispatchAction::UpdateBindlessSlot { slot, material_id, table_generation }
            }
            SpecializationDelta::StructuralAstChange { ast_key, reason: _ } => {
                if let Ok(guard) = self.ready_variants.lock() {
                    if let Some(variant) = guard.get(&ast_key) {
                        return DispatchAction::BindCompiledTier4 { ast_key, variant: variant.clone() };
                    }
                }
                let Some(job) = compile_fn else {
                    return DispatchAction::UseFallbackAndCompileAsync {
                        ast_key,
                        fallback_ubershader_id: self.fallback_ubershader_id,
                        job_id: None,
                    };
                };
                let inserted = self.inflight.lock().map(|mut g| g.insert(ast_key)).unwrap_or(false);
                if !inserted {
                    return DispatchAction::UseFallbackAndCompileAsync {
                        ast_key,
                        fallback_ubershader_id: self.fallback_ubershader_id,
                        job_id: None,
                    };
                }
                let job_id = self.next_job_id;
                match self.tx.as_ref().map(|tx| tx.try_send(WorkerMsg::Compile { ast_key, job })) {
                    Some(Ok(())) => {
                        self.next_job_id = self.next_job_id.saturating_add(1);
                        DispatchAction::UseFallbackAndCompileAsync {
                            ast_key,
                            fallback_ubershader_id: self.fallback_ubershader_id,
                            job_id: Some(job_id),
                        }
                    }
                    Some(Err(TrySendError::Full(_))) | Some(Err(TrySendError::Disconnected(_))) | None => {
                        if let Ok(mut g) = self.inflight.lock() { g.remove(&ast_key); }
                        DispatchAction::UseFallbackAndCompileAsync {
                            ast_key,
                            fallback_ubershader_id: self.fallback_ubershader_id,
                            job_id: None,
                        }
                    }
                }
            }
        }
    }

    pub fn poll_completed(&mut self) -> Vec<CompiledVariant> {
        self.ready_variants.lock().map(|g| g.values().cloned().collect()).unwrap_or_default()
    }

    pub fn take_failures(&mut self) -> BTreeMap<CanonicalCacheKey, String> {
        self.failed_variants.lock().map(|mut g| std::mem::take(&mut *g)).unwrap_or_default()
    }

    pub fn inflight_count(&self) -> usize {
        self.inflight.lock().map(|g| g.len()).unwrap_or(0)
    }
}

impl Drop for SpecializationMatrix {
    fn drop(&mut self) {
        if let Some(tx) = self.tx.take() {
            for _ in 0..self.workers.len() { let _ = tx.send(WorkerMsg::Shutdown); }
        }
        for handle in self.workers.drain(..) { let _ = handle.join(); }
    }
}

fn worker_loop(
    rx: Arc<Mutex<Receiver<WorkerMsg>>>,
    ready: Arc<Mutex<BTreeMap<CanonicalCacheKey, CompiledVariant>>>,
    failed: Arc<Mutex<BTreeMap<CanonicalCacheKey, String>>>,
    inflight: Arc<Mutex<BTreeSet<CanonicalCacheKey>>>,
) {
    loop {
        let msg = rx.lock().ok().and_then(|g| g.recv().ok());
        match msg {
            Some(WorkerMsg::Compile { ast_key, job }) => {
                let _guard = InflightGuard { ast_key, inflight: Arc::clone(&inflight) };
                match catch_unwind(AssertUnwindSafe(job)) {
                    Ok(Ok(variant)) => { if let Ok(mut g) = ready.lock() { g.insert(ast_key, variant); } }
                    Ok(Err(err)) => { if let Ok(mut g) = failed.lock() { g.insert(ast_key, err); } }
                    Err(_) => { if let Ok(mut g) = failed.lock() { g.insert(ast_key, "Tier 4 compile worker panicked".into()); } }
                }
            }
            Some(WorkerMsg::Shutdown) | None => break,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

    #[test]
    fn routes_tiers_1_to_3_and_never_blocks_on_tier_4() {
        let mut matrix = SpecializationMatrix::new(0xFA11_BAC0, 2);
        let d1 = SpecializationDelta::UniformWrite { buffer_id: 7, offset: 16, payload: vec![1, 2, 3, 4] };
        assert_eq!(SpecializationMatrix::classify(&d1), SpecializationTier::Tier1DynamicUniform);
        assert!(matches!(matrix.dispatch(d1, None), DispatchAction::WriteUniform { .. }));

        let mut ov = BTreeMap::new(); ov.insert("MAX_STEPS".into(), 31.0);
        assert!(matches!(matrix.dispatch(SpecializationDelta::OverrideConstants { overrides: ov.clone() }, None), DispatchAction::BindOverridePipeline { cached: false, .. }));
        assert!(matches!(matrix.dispatch(SpecializationDelta::OverrideConstants { overrides: ov }, None), DispatchAction::BindOverridePipeline { cached: true, .. }));
        assert!(matches!(matrix.dispatch(SpecializationDelta::BindlessMaterialUpdate { slot: 3, material_id: 42, table_generation: 9 }, None), DispatchAction::UpdateBindlessSlot { material_id: 42, .. }));

        let ast_key = CanonicalCacheKey([0x77; 32]);
        assert!(matches!(matrix.dispatch(SpecializationDelta::StructuralAstChange { ast_key, reason: "no job".into() }, None), DispatchAction::UseFallbackAndCompileAsync { job_id: None, .. }));

        let start = Instant::now();
        let action = matrix.dispatch(
            SpecializationDelta::StructuralAstChange { ast_key, reason: "new bsdf".into() },
            Some(Box::new(move || { thread::sleep(Duration::from_millis(60)); Ok(CompiledVariant { ast_key, variant_id: 99, artifact_bytes_len: 1024 }) })),
        );
        assert!(start.elapsed() < Duration::from_millis(40));
        assert!(matches!(action, DispatchAction::UseFallbackAndCompileAsync { fallback_ubershader_id: 0xFA11_BAC0, job_id: Some(1), .. }));

        let deadline = Instant::now() + Duration::from_secs(2);
        while matrix.poll_completed().is_empty() { assert!(Instant::now() < deadline); thread::sleep(Duration::from_millis(5)); }
        assert!(matches!(matrix.dispatch(SpecializationDelta::StructuralAstChange { ast_key, reason: "reuse".into() }, None), DispatchAction::BindCompiledTier4 { variant: CompiledVariant { variant_id: 99, .. }, .. }));
    }

    #[test]
    fn panic_clears_inflight_and_records_failure() {
        let mut matrix = SpecializationMatrix::new(1, 1);
        let key = CanonicalCacheKey([0x88; 32]);
        let _ = matrix.dispatch(
            SpecializationDelta::StructuralAstChange { ast_key: key, reason: "boom".into() },
            Some(Box::new(|| panic!("simulated worker panic"))),
        );
        let deadline = Instant::now() + Duration::from_secs(2);
        loop {
            let fails = matrix.take_failures();
            if let Some(msg) = fails.get(&key) {
                assert!(msg.contains("panicked"));
                assert_eq!(matrix.inflight_count(), 0);
                break;
            }
            assert!(Instant::now() < deadline);
            thread::sleep(Duration::from_millis(5));
        }
    }
}
