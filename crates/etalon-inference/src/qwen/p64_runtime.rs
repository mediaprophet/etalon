//! Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.
use super::{
    validate_qwen4exp_graph, PleNvmeError, PleNvmeReader, Qwen4ExpGraphError, Qwen4ExpRuntime,
    QwenHyperparams, TrunkNvmeError, TrunkNvmeReader,
};
use etalon_model::inference::{
    ModelHyperparams, ModelMetadata, ModelPreparationBudget, PrepareModelError, PreparedP64,
    TensorIndex,
};
use etalon_model::p64::IntegrityMode;
use std::fs::File;
use std::path::Path;

const P64_HEADER_PREFETCH_BYTES: usize = 2 * 1024 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Qwen4ExpWeightResidency {
    Streamed,
    Mapped,
}

#[derive(Debug)]
pub enum Qwen4ExpP64Error {
    Model(PrepareModelError),
    Graph(Qwen4ExpGraphError),
    Trunk(TrunkNvmeError),
    Ple(PleNvmeError),
}
impl core::fmt::Display for Qwen4ExpP64Error {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "Qwen P64 activation: {self:?}")
    }
}
impl std::error::Error for Qwen4ExpP64Error {}

pub fn advise_p64_mmap(map: &memmap2::Mmap, prefetch_bytes: usize) {
    #[cfg(unix)]
    {
        if map.is_empty() {
            return;
        }
        let _ = map.advise(memmap2::Advice::Sequential);
        if prefetch_bytes > 0 {
            let len = prefetch_bytes.min(map.len());
            let _ = map.advise_range(memmap2::Advice::WillNeed, 0, len);
        }
    }
    #[cfg(not(unix))]
    {
        let _ = (map, prefetch_bytes);
    }
}

#[allow(unsafe_code)]
pub fn advise_p64_mapped_slice(bytes: &[u8], prefetch_bytes: usize) {
    #[cfg(any(
        target_os = "linux",
        target_os = "android",
        target_os = "macos",
        target_os = "ios",
        target_os = "freebsd"
    ))]
    {
        const MADV_SEQUENTIAL: core::ffi::c_int = 2;
        const MADV_WILLNEED: core::ffi::c_int = 3;
        const PAGE_ALIGN: usize = 4096;
        extern "C" {
            fn madvise(
                addr: *mut core::ffi::c_void,
                len: usize,
                advice: core::ffi::c_int,
            ) -> core::ffi::c_int;
        }
        if bytes.is_empty() || !(bytes.as_ptr() as usize).is_multiple_of(PAGE_ALIGN) {
            return;
        }
        unsafe {
            let _ = madvise(
                bytes.as_ptr() as *mut core::ffi::c_void,
                bytes.len(),
                MADV_SEQUENTIAL,
            );
            if prefetch_bytes > 0 {
                let len = prefetch_bytes.min(bytes.len());
                let _ = madvise(
                    bytes.as_ptr() as *mut core::ffi::c_void,
                    len,
                    MADV_WILLNEED,
                );
            }
        }
    }
    #[cfg(not(any(
        target_os = "linux",
        target_os = "android",
        target_os = "macos",
        target_os = "ios",
        target_os = "freebsd"
    )))]
    {
        let _ = (bytes, prefetch_bytes);
    }
}

#[allow(unsafe_code)]
fn open_p64_parse_mmap(source: &Path) -> Result<memmap2::Mmap, Qwen4ExpP64Error> {
    let file = File::open(source).map_err(|_| Qwen4ExpP64Error::Trunk(TrunkNvmeError::Io))?;
    let map =
        unsafe { memmap2::Mmap::map(&file) }.map_err(|_| Qwen4ExpP64Error::Trunk(TrunkNvmeError::Io))?;
    advise_p64_mmap(&map, P64_HEADER_PREFETCH_BYTES);
    Ok(map)
}

pub struct Qwen4ExpP64Runtime<H: QwenHyperparams = ModelHyperparams> {
    pub index: TensorIndex<H>,
    pub ple: PleNvmeReader,
    pub trunk: TrunkNvmeReader,
}

impl<H: QwenHyperparams> Qwen4ExpP64Runtime<H> {
    pub fn open(
        source: &Path,
        integrity: IntegrityMode,
        metadata: Option<ModelMetadata>,
        model_budget: ModelPreparationBudget,
        parallel_scratch_bytes: usize,
        residency: Qwen4ExpWeightResidency,
    ) -> Result<Self, Qwen4ExpP64Error> {
        match residency {
            Qwen4ExpWeightResidency::Mapped => {
                let trunk =
                    TrunkNvmeReader::open_mapped_with_budget(source, 0, parallel_scratch_bytes)
                        .map_err(Qwen4ExpP64Error::Trunk)?;
                let mapped = trunk.mapped_bytes().expect("mapped source");
                advise_p64_mapped_slice(mapped, P64_HEADER_PREFETCH_BYTES);
                let prepared = PreparedP64::parse(mapped, integrity, model_budget, metadata)
                    .map_err(Qwen4ExpP64Error::Model)?;
                let index = prepared.into_index();
                let mut contracts = [Default::default(); 64];
                validate_qwen4exp_graph(&index, &mut contracts).map_err(Qwen4ExpP64Error::Graph)?;
                let ple =
                    PleNvmeReader::open_from_index(source, &index).map_err(Qwen4ExpP64Error::Ple)?;
                Ok(Self { index, ple, trunk })
            }
            Qwen4ExpWeightResidency::Streamed => {
                let parse_map = open_p64_parse_mmap(source)?;
                let prepared = PreparedP64::parse(&parse_map, integrity, model_budget, metadata)
                    .map_err(Qwen4ExpP64Error::Model)?;
                let index = prepared.into_index();
                let mut contracts = [Default::default(); 64];
                validate_qwen4exp_graph(&index, &mut contracts).map_err(Qwen4ExpP64Error::Graph)?;
                drop(parse_map);
                let ple =
                    PleNvmeReader::open_from_index(source, &index).map_err(Qwen4ExpP64Error::Ple)?;
                let trunk = TrunkNvmeReader::open(source, 0).map_err(Qwen4ExpP64Error::Trunk)?;
                Ok(Self { index, ple, trunk })
            }
        }
    }

    pub fn engine(&mut self) -> Qwen4ExpRuntime<'_, H> {
        Qwen4ExpRuntime {
            index: &self.index,
            ple: &mut self.ple,
            trunk: &mut self.trunk,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn advise_helpers_handle_empty_and_unaligned_slices() {
        advise_p64_mapped_slice(&[], P64_HEADER_PREFETCH_BYTES);
        let buf = vec![0u8; 8192];
        advise_p64_mapped_slice(&buf[1..], 4096);
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("sample.p64");
        std::fs::write(&path, [0u8; 4096]).unwrap();
        let map = open_p64_parse_mmap(&path).unwrap();
        advise_p64_mmap(&map, P64_HEADER_PREFETCH_BYTES);
        advise_p64_mapped_slice(&map, P64_HEADER_PREFETCH_BYTES);
    }
}
