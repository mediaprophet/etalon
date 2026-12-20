//! Strict verification telemetry, fallback counters, AOV output selection, and live pass-trace emitter.

use serde::{Deserialize, Serialize};

/// Environment variable that hard-fails renders on any silent fallback substitution.
pub const STRICT_NO_FALLBACK_ENV: &str = "ETALON_STRICT_NO_FALLBACK";

/// Optional environment variable specifying a file path for automatic `render_pass_trace.json` dumps.
pub const PASS_TRACE_PATH_ENV: &str = "ETALON_PASS_TRACE_PATH";

/// Returns `true` when `ETALON_STRICT_NO_FALLBACK` is enabled (`1`, `true`, `yes`, or `on`).
#[cfg(not(target_arch = "wasm32"))]
pub fn strict_no_fallback_enabled() -> bool {
    match std::env::var(STRICT_NO_FALLBACK_ENV) {
        Ok(value) => parse_bool_env(&value),
        Err(_) => false,
    }
}

/// Returns `false` on `wasm32` targets without host process environment variables.
#[cfg(target_arch = "wasm32")]
pub fn strict_no_fallback_enabled() -> bool {
    false
}

/// Parses a boolean environment variable string.
pub fn parse_bool_env(value: &str) -> bool {
    let trimmed = value.trim();
    trimmed == "1"
        || trimmed.eq_ignore_ascii_case("true")
        || trimmed.eq_ignore_ascii_case("yes")
        || trimmed.eq_ignore_ascii_case("on")
}

/// Returns the configured pass-trace output path from `ETALON_PASS_TRACE_PATH`, if non-empty.
#[cfg(not(target_arch = "wasm32"))]
pub fn pass_trace_path() -> Option<std::path::PathBuf> {
    let raw = std::env::var(PASS_TRACE_PATH_ENV).ok()?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(std::path::PathBuf::from(trimmed))
    }
}

/// Formats a 32-byte SHA-256 digest as a 64-character lowercase hexadecimal string.
pub fn hex_digest(digest: &[u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for &byte in digest {
        out.push(HEX[(byte >> 4) as usize] as char);
        out.push(HEX[(byte & 0x0f) as usize] as char);
    }
    out
}

/// Counters tracking silent fallbacks, dropped materials, strided decimations, and swallowed GPU errors.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RenderFallbackCounters {
    pub neutral_texture_fallbacks: u64,
    pub missing_sha256_digests: Vec<String>,
    pub dropped_materials: u64,
    pub strided_decimations: u64,
    pub swallowed_gpu_errors: u64,
}

impl RenderFallbackCounters {
    pub fn reset(&mut self) {
        self.neutral_texture_fallbacks = 0;
        self.missing_sha256_digests.clear();
        self.dropped_materials = 0;
        self.strided_decimations = 0;
        self.swallowed_gpu_errors = 0;
    }

    pub fn record_neutral_texture_fallback(&mut self, digest_hex: String) {
        self.neutral_texture_fallbacks = self.neutral_texture_fallbacks.saturating_add(1);
        if !self.missing_sha256_digests.contains(&digest_hex) {
            self.missing_sha256_digests.push(digest_hex);
        }
    }

    pub fn record_dropped_material(&mut self, count: u64) {
        self.dropped_materials = self.dropped_materials.saturating_add(count);
    }

    pub fn record_strided_decimation(&mut self, count: u64) {
        self.strided_decimations = self.strided_decimations.saturating_add(count);
    }

    pub fn record_swallowed_gpu_error(&mut self) {
        self.swallowed_gpu_errors = self.swallowed_gpu_errors.saturating_add(1);
    }

    pub fn total_fallbacks(&self) -> u64 {
        self.neutral_texture_fallbacks
            .saturating_add(self.dropped_materials)
            .saturating_add(self.strided_decimations)
            .saturating_add(self.swallowed_gpu_errors)
    }

    pub fn is_clean(&self) -> bool {
        self.total_fallbacks() == 0 && self.missing_sha256_digests.is_empty()
    }
}

/// Output visualization / AOV capture mode for mesh rendering and optical verification.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u32)]
pub enum AovOutputMode {
    #[default]
    Beauty = 0,
    Albedo = 1,
    Normal = 2,
    Orm = 3,
    Ao = 4,
    Shadow = 5,
    Indirect = 6,
    LodHeatmap = 7,
}

impl AovOutputMode {
    pub const ALL: [Self; 8] = [
        Self::Beauty,
        Self::Albedo,
        Self::Normal,
        Self::Orm,
        Self::Ao,
        Self::Shadow,
        Self::Indirect,
        Self::LodHeatmap,
    ];

    pub const fn as_u32(self) -> u32 {
        self as u32
    }

    pub const fn as_f32(self) -> f32 {
        (self as u32) as f32
    }

    pub const fn from_u32(value: u32) -> Option<Self> {
        match value {
            0 => Some(Self::Beauty),
            1 => Some(Self::Albedo),
            2 => Some(Self::Normal),
            3 => Some(Self::Orm),
            4 => Some(Self::Ao),
            5 => Some(Self::Shadow),
            6 => Some(Self::Indirect),
            7 => Some(Self::LodHeatmap),
            _ => None,
        }
    }

    pub const fn filename_stem(self) -> &'static str {
        match self {
            Self::Beauty => "beauty",
            Self::Albedo => "albedo",
            Self::Normal => "normal",
            Self::Orm => "orm",
            Self::Ao => "ao",
            Self::Shadow => "shadow",
            Self::Indirect => "indirect",
            Self::LodHeatmap => "lod_heatmap",
        }
    }
}

/// One executed GPU render or compute pass recorded during live frame submission.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PassTraceEntry {
    pub pass_name: String,
    pub pipeline: String,
    pub draws: u64,
    pub dispatches: u64,
    pub bound_resources: Vec<String>,
    pub active_tonemap: String,
    pub hdr_active: bool,
    pub ibl_cubemap_bound: bool,
}

/// Complete live-graph pass trace for a submitted frame (`render_pass_trace.json`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct RenderPassTrace {
    pub frame_index: u64,
    pub viewport: [u32; 2],
    pub aov_mode: AovOutputMode,
    pub hdr_active: bool,
    pub active_tonemap: String,
    pub ibl_cubemap_bound: bool,
    pub strict_no_fallback: bool,
    pub fallback_counters: RenderFallbackCounters,
    #[serde(default, skip_serializing_if = "Option::is_none", flatten)]
    pub anvil_summary: Option<crate::anvil_runtime::AnvilTraceSummary>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cluster_sync: Option<serde_json::Value>,
    pub passes: Vec<PassTraceEntry>,
}

impl RenderPassTrace {
    pub fn begin_frame(
        &mut self,
        viewport: [u32; 2],
        aov_mode: AovOutputMode,
        hdr_active: bool,
        active_tonemap: impl Into<String>,
        ibl_cubemap_bound: bool,
        strict_no_fallback: bool,
        fallback_counters: RenderFallbackCounters,
    ) {
        self.frame_index = self.frame_index.saturating_add(1);
        self.viewport = viewport;
        self.aov_mode = aov_mode;
        self.hdr_active = hdr_active;
        self.active_tonemap = active_tonemap.into();
        self.ibl_cubemap_bound = ibl_cubemap_bound;
        self.strict_no_fallback = strict_no_fallback;
        self.fallback_counters = fallback_counters;
        self.passes.clear();
    }

    pub fn set_anvil_summary(&mut self, summary: Option<crate::anvil_runtime::AnvilTraceSummary>) {
        self.anvil_summary = summary;
    }

    pub fn set_cluster_sync(&mut self, telemetry: Option<serde_json::Value>) {
        self.cluster_sync = telemetry;
    }

    pub fn record_pass(&mut self, entry: PassTraceEntry) {
        self.passes.push(entry);
    }

    pub fn find_pass(&self, pass_name: &str) -> Option<&PassTraceEntry> {
        self.passes
            .iter()
            .find(|entry| entry.pass_name == pass_name)
    }

    pub fn total_draws(&self) -> u64 {
        self.passes
            .iter()
            .fold(0u64, |acc, entry| acc.saturating_add(entry.draws))
    }

    pub fn total_dispatches(&self) -> u64 {
        self.passes
            .iter()
            .fold(0u64, |acc, entry| acc.saturating_add(entry.dispatches))
    }

    pub fn to_json_pretty(&self) -> Result<String, String> {
        serde_json::to_string_pretty(self)
            .map_err(|error| format!("serialize RenderPassTrace: {error}"))
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn write_to_path(&self, path: &std::path::Path) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).map_err(|error| {
                    format!(
                        "create pass-trace parent directory `{}`: {error}",
                        parent.display()
                    )
                })?;
            }
        }
        let json = self.to_json_pretty()?;
        std::fs::write(path, json)
            .map_err(|error| format!("write pass-trace `{}`: {error}", path.display()))
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn dump_if_env_configured(&self) -> Result<Option<std::path::PathBuf>, String> {
        let Some(path) = pass_trace_path() else {
            return Ok(None);
        };
        self.write_to_path(&path)?;
        Ok(Some(path))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_bool_env_recognizes_truthy_and_falsy_values() {
        assert!(parse_bool_env("1"));
        assert!(parse_bool_env("true"));
        assert!(parse_bool_env("TRUE"));
        assert!(parse_bool_env(" yes "));
        assert!(parse_bool_env("ON"));
        assert!(!parse_bool_env("0"));
        assert!(!parse_bool_env("false"));
        assert!(!parse_bool_env(""));
    }

    #[test]
    fn hex_digest_encodes_all_32_bytes_lowercase() {
        let mut digest = [0u8; 32];
        digest[0] = 0xab;
        digest[31] = 0x0f;
        let encoded = hex_digest(&digest);
        assert_eq!(encoded.len(), 64);
        assert!(encoded.starts_with("ab"));
        assert!(encoded.ends_with("0f"));
    }

    #[test]
    fn fallback_counters_track_and_deduplicate_digests() {
        let mut counters = RenderFallbackCounters::default();
        assert!(counters.is_clean());
        counters.record_neutral_texture_fallback("deadbeef".to_string());
        counters.record_neutral_texture_fallback("deadbeef".to_string());
        counters.record_dropped_material(1);
        counters.record_strided_decimation(2);
        counters.record_swallowed_gpu_error();
        assert!(!counters.is_clean());
        assert_eq!(counters.neutral_texture_fallbacks, 2);
        assert_eq!(counters.missing_sha256_digests, vec!["deadbeef"]);
        assert_eq!(counters.dropped_materials, 1);
        assert_eq!(counters.strided_decimations, 2);
        assert_eq!(counters.swallowed_gpu_errors, 1);
        assert_eq!(counters.total_fallbacks(), 6);
        counters.reset();
        assert!(counters.is_clean());
    }

    #[test]
    fn pass_trace_roundtrips_through_json() {
        let mut trace = RenderPassTrace::default();
        trace.begin_frame(
            [128, 128],
            AovOutputMode::Beauty,
            true,
            "agx_v1",
            false,
            true,
            RenderFallbackCounters::default(),
        );
        trace.record_pass(PassTraceEntry {
            pass_name: "mesh_opaque".to_string(),
            pipeline: "portal-mesh-hdr".to_string(),
            draws: 3,
            dispatches: 0,
            bound_resources: vec![
                "mesh_frame_bind".to_string(),
                "material_bind_groups".to_string(),
            ],
            active_tonemap: "agx_v1".to_string(),
            hdr_active: true,
            ibl_cubemap_bound: false,
        });
        assert_eq!(trace.total_draws(), 3);
        assert_eq!(trace.total_dispatches(), 0);
        assert!(trace.find_pass("mesh_opaque").is_some());
        let json = trace.to_json_pretty().expect("serialize trace");
        let parsed: RenderPassTrace = serde_json::from_str(&json).expect("deserialize trace");
        assert_eq!(parsed, trace);
    }

    #[test]
    fn aov_output_mode_roundtrips_u32_and_stems() {
        for mode in AovOutputMode::ALL {
            assert_eq!(AovOutputMode::from_u32(mode.as_u32()), Some(mode));
            assert!(!mode.filename_stem().is_empty());
        }
        assert_eq!(AovOutputMode::from_u32(99), None);
    }
}
