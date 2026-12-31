//! Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.
//! 4-Tier Specialization Matrix preventing main-thread PSO hitching via instant Tier 3 fallback.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};

use serde::{Deserialize, Serialize};

use crate::arena_passes::canonical_hash::CanonicalCacheKey;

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
    UniformWrite {
        buffer_id: u64,
        offset: u64,
        payload: Vec<u8>,
    },
    OverrideConstants {
        overrides: BTreeMap<String, f64>,
    },
    BindlessMaterialUpdate {
        slot: u32,
        material_id: u32,
        table_generation: u64,
    },
    StructuralAstChange {
        ast_key: CanonicalCacheKey,
        reason: String,
    },
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompiledVariant {
    pub ast_key: CanonicalCacheKey,
    pub variant_id: u64,
    pub artifact_bytes_len: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub enum DispatchAction {
    WriteUniform {
        buffer_id: u64,
        offset: u64,
        payload: Vec<u8>,
    },
    BindOverridePipeline {
        override_hash: [u8; 32],
        pipeline_id: u64,
        overrides: BTreeMap<String, f64>,
        cached: bool,
    },
    UpdateBindlessSlot {
        slot: u32,
        material_id: u32,
        table_generation: u64,
    },
    BindCompiledTier4 {
        ast_key: CanonicalCacheKey,
        variant: CompiledVariant,
    },
    UseFallbackAndCompileAsync {
        ast_key: CanonicalCacheKey,
        fallback_ubershader_id: u64,
        job_id: u64,
    },
}

type CompileJobFn = Box<dyn FnOnce() -> Result<CompiledVariant, String> + Send + 'static>;

enum WorkerMsg {
    Compile {
        ast_key: CanonicalCacheKey,
        job: CompileJobFn,
    },
    Shutdown,
}

pub struct SpecializationMatrix {
    fallback_ubershader_id: u64,
    override_cache: BTreeMap<[u8; 32], u64>,
    next_pipeline_id: u64,
    next_job_id: u64,
    ready_variants: Arc<Mutex<BTreeMap<CanonicalCacheKey, CompiledVariant>>>,
    failed_variants: Arc<Mutex<BTreeMap<CanonicalCacheKey, String>>>,
    inflight: BTreeSet<CanonicalCacheKey>,
    tx: Option<Sender<WorkerMsg>>,
    workers: Vec<JoinHandle<()>>,
}

impl SpecializationMatrix {
    pub fn new(fallback_ubershader_id: u64, worker_threads: usize) -> Self {
        let count = worker_threads.clamp(1, 4);
        let (tx, rx) = mpsc::channel::<WorkerMsg>();
        let rx = Arc::new(Mutex::new(rx));
        let ready_variants = Arc::new(Mutex::new(BTreeMap::new()));
        let failed_variants = Arc::new(Mutex::new(BTreeMap::new()));
        let mut workers = Vec::with_capacity(count);
        for idx in 0..count {
            let rx_c = Arc::clone(&rx);
            let ready_c = Arc::clone(&ready_variants);
            let failed_c = Arc::clone(&failed_variants);
            let handle = thread::Builder::new()
                .name(format!("etalon-tier4-{idx}"))
                .spawn(move || worker_loop(rx_c, ready_c, failed_c))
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
            inflight: BTreeSet::new(),
            tx: Some(tx),
            workers,
        }
    }

    pub const fn classify(delta: &SpecializationDelta) -> SpecializationTier {
        match delta {
            SpecializationDelta::UniformWrite { .. } => SpecializationTier::Tier1DynamicUniform,
            SpecializationDelta::OverrideConstants { .. } => SpecializationTier::Tier2OverrideConst,
            SpecializationDelta::BindlessMaterialUpdate { .. } => {
                SpecializationTier::Tier3BindlessTable
            }
            SpecializationDelta::StructuralAstChange { .. } => {
                SpecializationTier::Tier4StructuralAst
            }
        }
    }

    pub const fn fallback_ubershader_id(&self) -> u64 {
        self.fallback_ubershader_id
    }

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

    pub fn dispatch(
        &mut self,
        delta: SpecializationDelta,
        compile_fn: Option<CompileJobFn>,
    ) -> DispatchAction {
        self.reap_finished_inflight();
        match delta {
            SpecializationDelta::UniformWrite {
                buffer_id,
                offset,
                payload,
            } => DispatchAction::WriteUniform {
                buffer_id,
                offset,
                payload,
            },
            SpecializationDelta::OverrideConstants { overrides } => {
                let override_hash = Self::hash_overrides(&overrides);
                if let Some(&pipeline_id) = self.override_cache.get(&override_hash) {
                    DispatchAction::BindOverridePipeline {
                        override_hash,
                        pipeline_id,
                        overrides,
                        cached: true,
                    }
                } else {
                    let pipeline_id = self.next_pipeline_id;
                    self.next_pipeline_id = self.next_pipeline_id.saturating_add(1);
                    self.override_cache.insert(override_hash, pipeline_id);
                    DispatchAction::BindOverridePipeline {
                        override_hash,
                        pipeline_id,
                        overrides,
                        cached: false,
                    }
                }
            }
            SpecializationDelta::BindlessMaterialUpdate {
                slot,
                material_id,
                table_generation,
            } => DispatchAction::UpdateBindlessSlot {
                slot,
                material_id,
                table_generation,
            },
            SpecializationDelta::StructuralAstChange { ast_key, reason: _ } => {
                if let Ok(guard) = self.ready_variants.lock() {
                    if let Some(variant) = guard.get(&ast_key) {
                        return DispatchAction::BindCompiledTier4 {
                            ast_key,
                            variant: variant.clone(),
                        };
                    }
                }
                let job_id = self.next_job_id;
                self.next_job_id = self.next_job_id.saturating_add(1);
                if self.inflight.insert(ast_key) {
                    if let (Some(tx), Some(job)) = (self.tx.as_ref(), compile_fn) {
                        let _ = tx.send(WorkerMsg::Compile { ast_key, job });
                    } else {
                        self.inflight.remove(&ast_key);
                    }
                }
                DispatchAction::UseFallbackAndCompileAsync {
                    ast_key,
                    fallback_ubershader_id: self.fallback_ubershader_id,
                    job_id,
                }
            }
        }
    }

    pub fn poll_completed(&mut self) -> Vec<CompiledVariant> {
        self.reap_finished_inflight();
        let Ok(guard) = self.ready_variants.lock() else {
            return Vec::new();
        };
        guard.values().cloned().collect()
    }

    pub fn take_failures(&mut self) -> BTreeMap<CanonicalCacheKey, String> {
        self.reap_finished_inflight();
        let Ok(mut guard) = self.failed_variants.lock() else {
            return BTreeMap::new();
        };
        std::mem::take(&mut *guard)
    }

    pub fn inflight_count(&self) -> usize {
        self.inflight.len()
    }

    fn reap_finished_inflight(&mut self) {
        if let Ok(ready) = self.ready_variants.lock() {
            self.inflight.retain(|k| !ready.contains_key(k));
        }
        if let Ok(failed) = self.failed_variants.lock() {
            self.inflight.retain(|k| !failed.contains_key(k));
        }
    }
}

impl Drop for SpecializationMatrix {
    fn drop(&mut self) {
        if let Some(tx) = self.tx.take() {
            for _ in 0..self.workers.len() {
                let _ = tx.send(WorkerMsg::Shutdown);
            }
        }
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
    }
}

fn worker_loop(
    rx: Arc<Mutex<Receiver<WorkerMsg>>>,
    ready: Arc<Mutex<BTreeMap<CanonicalCacheKey, CompiledVariant>>>,
    failed: Arc<Mutex<BTreeMap<CanonicalCacheKey, String>>>,
) {
    loop {
        let msg = {
            let Ok(guard) = rx.lock() else {
                break;
            };
            guard.recv()
        };
        match msg {
            Ok(WorkerMsg::Compile { ast_key, job }) => match job() {
                Ok(variant) => {
                    if let Ok(mut guard) = ready.lock() {
                        guard.insert(ast_key, variant);
                    }
                }
                Err(err) => {
                    if let Ok(mut guard) = failed.lock() {
                        guard.insert(ast_key, err);
                    }
                }
            },
            Ok(WorkerMsg::Shutdown) | Err(_) => break,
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

        let d1 = SpecializationDelta::UniformWrite {
            buffer_id: 7,
            offset: 16,
            payload: vec![1, 2, 3, 4],
        };
        assert_eq!(SpecializationMatrix::classify(&d1), SpecializationTier::Tier1DynamicUniform);
        assert!(matches!(matrix.dispatch(d1, None), DispatchAction::WriteUniform { .. }));

        let mut ov = BTreeMap::new();
        ov.insert("MAX_STEPS".to_string(), 31.0);
        let d2a = SpecializationDelta::OverrideConstants { overrides: ov.clone() };
        assert_eq!(SpecializationMatrix::classify(&d2a), SpecializationTier::Tier2OverrideConst);
        assert!(matches!(
            matrix.dispatch(d2a, None),
            DispatchAction::BindOverridePipeline { cached: false, .. }
        ));
        let d2b = SpecializationDelta::OverrideConstants { overrides: ov };
        assert!(matches!(
            matrix.dispatch(d2b, None),
            DispatchAction::BindOverridePipeline { cached: true, .. }
        ));

        let d3 = SpecializationDelta::BindlessMaterialUpdate {
            slot: 3,
            material_id: 42,
            table_generation: 9,
        };
        assert_eq!(SpecializationMatrix::classify(&d3), SpecializationTier::Tier3BindlessTable);
        assert!(matches!(
            matrix.dispatch(d3, None),
            DispatchAction::UpdateBindlessSlot { material_id: 42, .. }
        ));

        let ast_key = CanonicalCacheKey([0x77; 32]);
        let start = Instant::now();
        let action = matrix.dispatch(
            SpecializationDelta::StructuralAstChange {
                ast_key,
                reason: "added new bsdf lobe".to_string(),
            },
            Some(Box::new(move || {
                thread::sleep(Duration::from_millis(60));
                Ok(CompiledVariant {
                    ast_key,
                    variant_id: 99,
                    artifact_bytes_len: 1024,
                })
            })),
        );
        let elapsed = start.elapsed();
        assert!(elapsed < Duration::from_millis(40));
        assert!(matches!(
            action,
            DispatchAction::UseFallbackAndCompileAsync {
                fallback_ubershader_id: 0xFA11_BAC0,
                ..
            }
        ));

        let deadline = Instant::now() + Duration::from_secs(2);
        loop {
            if !matrix.poll_completed().is_empty() {
                break;
            }
            assert!(Instant::now() < deadline, "Tier 4 worker did not complete");
            thread::sleep(Duration::from_millis(5));
        }

        let ready_action = matrix.dispatch(
            SpecializationDelta::StructuralAstChange {
                ast_key,
                reason: "reuse compiled".to_string(),
            },
            None,
        );
        assert!(matches!(
            ready_action,
            DispatchAction::BindCompiledTier4 {
                variant: CompiledVariant { variant_id: 99, .. },
                ..
            }
        ));
    }
}
