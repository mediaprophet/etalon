//! Registry, WESL linking, Prism validation, and fail-closed honesty enforcement
//! for specialist `qinst:SemanticInstrument` capsules.
//!
//! Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::certify::{validate_wgsl, ValidationReport};
use crate::wesl_linker::{LinkedWeslShader, WeslError, WeslModuleRegistry};

use super::{FROZEN_ABI_MODULE_PATH, FROZEN_ABI_WGSL};

/// Canonical `qinst:SemanticInstrument` RDF class specializing `si:SemanticInstrument`.
pub const QINST_SEMANTIC_INSTRUMENT_TYPE: &str =
    "https://ns.civics.au/qualiadb/semantic-instruments#SemanticInstrument";

/// Upstream `si:SemanticInstrument` base RDF class.
pub const SI_SEMANTIC_INSTRUMENT_TYPE: &str =
    "https://ns.webizen.org/semantic-instrument/SemanticInstrument";

/// Canonical finite-recoupment ODRL policy URI (`mediaprophet/license`).
pub const PC_PAYDOWN_POLICY_URI: &str = "https://ns.civics.au/license/PC-PAYDOWN-1.0";

/// Frozen capsule manifest format version aligned with `COLLECTABLE_FORMAT_VERSION`.
pub const SEMANTIC_CAPSULE_FORMAT_VERSION: &str = "1.0.0";

/// Deterministic CPU oracle function signature for verifying `si:TestManifest` vectors.
pub type CapsuleOracleFn =
    fn(&BTreeMap<String, f64>) -> Result<BTreeMap<String, f64>, SemanticCapsuleError>;

/// Declarative manifest binding a `qinst:SemanticInstrument` to a WESL/WGSL entry point.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SemanticCapsuleManifest {
    pub instrument_uri: String,
    pub release_id: String,
    pub format_version: String,
    pub si_entry_point: String,
    pub wesl_module_path: String,
    pub wgsl_entry_point: String,
    pub trait_or_phenomenon_uri: String,
    pub prov_was_attributed_to: String,
    pub odrl_has_policy: String,
    pub required_m64_fields: Vec<String>,
    pub required_emf_fields: Vec<String>,
    pub honesty_fail_closed: bool,
}

impl SemanticCapsuleManifest {
    /// Returns the RDF specialization pair (`qinst:SemanticInstrument`, `si:SemanticInstrument`).
    pub const fn specialization_types(&self) -> (&'static str, &'static str) {
        (QINST_SEMANTIC_INSTRUMENT_TYPE, SI_SEMANTIC_INSTRUMENT_TYPE)
    }

    /// Validates required governance, attribution, policy, and fail-closed honesty fields.
    pub fn validate(&self) -> Result<(), SemanticCapsuleError> {
        let required = [
            ("instrument_uri", self.instrument_uri.as_str()),
            ("release_id", self.release_id.as_str()),
            ("format_version", self.format_version.as_str()),
            ("si_entry_point", self.si_entry_point.as_str()),
            ("wesl_module_path", self.wesl_module_path.as_str()),
            ("wgsl_entry_point", self.wgsl_entry_point.as_str()),
            (
                "trait_or_phenomenon_uri",
                self.trait_or_phenomenon_uri.as_str(),
            ),
        ];
        for (field, value) in required {
            if value.trim().is_empty() {
                return Err(SemanticCapsuleError::MissingManifestField(field));
            }
        }
        if self.instrument_uri == self.release_id {
            return Err(SemanticCapsuleError::InvalidManifest(
                "instrument_uri and release_id must be distinct".to_string(),
            ));
        }
        if self.format_version != SEMANTIC_CAPSULE_FORMAT_VERSION {
            return Err(SemanticCapsuleError::InvalidManifest(format!(
                "unsupported format_version `{}` (expected `{}`)",
                self.format_version, SEMANTIC_CAPSULE_FORMAT_VERSION
            )));
        }
        if self.prov_was_attributed_to.trim().is_empty() {
            return Err(SemanticCapsuleError::MissingAttribution);
        }
        if self.odrl_has_policy.trim().is_empty() {
            return Err(SemanticCapsuleError::MissingPolicy);
        }
        if !self.honesty_fail_closed {
            return Err(SemanticCapsuleError::HonestyPolicyNotFailClosed);
        }
        Ok(())
    }
}

/// Deterministic `si:TestManifest` vector checked against the capsule CPU reference oracle.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeterministicTestVector {
    pub name: String,
    pub inputs: BTreeMap<String, f64>,
    pub expected_outputs: BTreeMap<String, f64>,
    pub tolerance: f64,
}

/// Complete specialist semantic capsule bundling manifest, WESL source, and test vectors.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SemanticCapsule {
    pub manifest: SemanticCapsuleManifest,
    pub wesl_source: String,
    pub test_vectors: Vec<DeterministicTestVector>,
}

/// Verification report emitted after registering and checking a specialist capsule.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CapsuleVerificationReport {
    pub instrument_uri: String,
    pub release_id: String,
    pub si_entry_point: String,
    pub wesl_module_path: String,
    pub wgsl_entry_point: String,
    pub linked_source_hash: String,
    pub validation: ValidationReport,
    pub vectors_passed: usize,
    pub vectors_total: usize,
    pub prov_was_attributed_to: String,
    pub odrl_has_policy: String,
}

/// Fail-closed errors returned during capsule registration, linking, validation, or evaluation.
#[derive(Error, Debug, Clone, PartialEq)]
pub enum SemanticCapsuleError {
    #[error("capsule manifest missing required field `{0}`")]
    MissingManifestField(&'static str),
    #[error("invalid capsule manifest: {0}")]
    InvalidManifest(String),
    #[error("capsule manifest missing required `prov:wasAttributedTo` provenance")]
    MissingAttribution,
    #[error("capsule manifest missing required `odrl:hasPolicy` license policy")]
    MissingPolicy,
    #[error("capsule `si:HonestyPolicy` must be fail-closed (`honesty_fail_closed == true`)")]
    HonestyPolicyNotFailClosed,
    #[error("duplicate semantic capsule registration for `{0}`")]
    DuplicateCapsule(String),
    #[error("unknown semantic capsule `{0}`")]
    UnknownCapsule(String),
    #[error("capsule `{0}` has no registered CPU reference oracle")]
    MissingOracle(String),
    #[error("capsule `{0}` must declare at least one deterministic `si:TestManifest` vector")]
    EmptyTestManifest(String),
    #[error("WESL link error: {0}")]
    WeslLink(#[from] WeslError),
    #[error("Prism WGSL validation failed: {0}")]
    WgslValidation(String),
    #[error("declared WGSL entry point `{entry_point}` not found in Prism report (found: {found:?})")]
    MissingWgslEntryPoint {
        entry_point: String,
        found: Vec<String>,
    },
    #[error("fail-closed `si:HonestyPolicy` rejected missing required `{domain}` input `{field}`")]
    MissingRequiredInput {
        domain: &'static str,
        field: String,
    },
    #[error("fail-closed `si:HonestyPolicy` rejected non-finite input `{field}` = {value}")]
    NonFiniteInput { field: String, value: f64 },
    #[error("fail-closed `si:HonestyPolicy` rejected out-of-bounds input `{field}` = {value} ({reason})")]
    OutOfPhysicalBounds {
        field: String,
        value: f64,
        reason: &'static str,
    },
    #[error("fail-closed spectral energy conservation violated: rho + tau + alpha = {sum} != 1.0")]
    EnergyConservationViolation { sum: f64 },
    #[error("deterministic vector `{vector}` failed for `{output}`: expected {expected}, got {actual} (tol {tolerance})")]
    TestVectorMismatch {
        vector: String,
        output: String,
        expected: f64,
        actual: f64,
        tolerance: f64,
    },
    #[error("deterministic vector `{vector}` missing expected output `{output}`")]
    MissingOracleOutput { vector: String, output: String },
}

#[derive(Clone)]
struct RegisteredCapsule {
    capsule: SemanticCapsule,
    oracle: CapsuleOracleFn,
    linked: LinkedWeslShader,
    report: CapsuleVerificationReport,
}

/// Registry that links WESL capsules, validates WGSL via Prism, and runs CPU oracle checks.
pub struct SemanticCapsuleRegistry {
    wesl: WeslModuleRegistry,
    capsules: BTreeMap<String, RegisteredCapsule>,
    by_si_entry: BTreeMap<String, String>,
}

impl Default for SemanticCapsuleRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl SemanticCapsuleRegistry {
    /// Creates a registry pre-populated with the frozen §6.1–6.4 ABI WESL module.
    pub fn new() -> Self {
        let mut wesl = WeslModuleRegistry::new();
        wesl.register(FROZEN_ABI_MODULE_PATH, FROZEN_ABI_WGSL)
            .expect("frozen ABI WESL module registration is infallible");
        Self {
            wesl,
            capsules: BTreeMap::new(),
            by_si_entry: BTreeMap::new(),
        }
    }

    /// Registers an additional shared WESL support module.
    pub fn register_wesl_module(
        &mut self,
        module_path: impl Into<String>,
        source: impl Into<String>,
    ) -> Result<(), SemanticCapsuleError> {
        self.wesl.register(module_path, source)?;
        Ok(())
    }

    /// Registers, links, Prism-validates, and runs deterministic `si:TestManifest` verification
    /// for a specialist capsule using its deterministic CPU oracle.
    pub fn register_with_oracle(
        &mut self,
        capsule: SemanticCapsule,
        oracle: CapsuleOracleFn,
    ) -> Result<CapsuleVerificationReport, SemanticCapsuleError> {
        capsule.manifest.validate()?;
        let uri = capsule.manifest.instrument_uri.clone();
        if self.capsules.contains_key(&uri) {
            return Err(SemanticCapsuleError::DuplicateCapsule(uri));
        }
        if capsule.test_vectors.is_empty() {
            return Err(SemanticCapsuleError::EmptyTestManifest(uri));
        }

        let flags = BTreeMap::new();
        let linked = self.wesl.link_source(
            &capsule.manifest.wesl_module_path,
            &capsule.wesl_source,
            &flags,
        )?;

        let validation = validate_wgsl(&linked.wgsl)
            .map_err(|err| SemanticCapsuleError::WgslValidation(err.to_string()))?;

        #[cfg(feature = "prism-validate")]
        {
            if !validation.prism_validated
                || !validation
                    .entry_points
                    .iter()
                    .any(|ep| ep == &capsule.manifest.wgsl_entry_point)
            {
                return Err(SemanticCapsuleError::MissingWgslEntryPoint {
                    entry_point: capsule.manifest.wgsl_entry_point.clone(),
                    found: validation.entry_points,
                });
            }
        }

        let vectors_total = capsule.test_vectors.len();
        for vector in &capsule.test_vectors {
            if !vector.tolerance.is_finite() || vector.tolerance < 0.0 {
                return Err(SemanticCapsuleError::OutOfPhysicalBounds {
                    field: format!("vector:{}.tolerance", vector.name),
                    value: vector.tolerance,
                    reason: "tolerance must be finite and non-negative",
                });
            }
            enforce_required_inputs(&capsule.manifest, &vector.inputs)?;
            let actual_outputs = oracle(&vector.inputs)?;
            for (out_key, &expected) in &vector.expected_outputs {
                let Some(&actual) = actual_outputs.get(out_key) else {
                    return Err(SemanticCapsuleError::MissingOracleOutput {
                        vector: vector.name.clone(),
                        output: out_key.clone(),
                    });
                };
                if !actual.is_finite() || (actual - expected).abs() > vector.tolerance {
                    return Err(SemanticCapsuleError::TestVectorMismatch {
                        vector: vector.name.clone(),
                        output: out_key.clone(),
                        expected,
                        actual,
                        tolerance: vector.tolerance,
                    });
                }
            }
        }

        self.wesl.register_or_replace(
            capsule.manifest.wesl_module_path.clone(),
            capsule.wesl_source.clone(),
        )?;

        let report = CapsuleVerificationReport {
            instrument_uri: uri.clone(),
            release_id: capsule.manifest.release_id.clone(),
            si_entry_point: capsule.manifest.si_entry_point.clone(),
            wesl_module_path: capsule.manifest.wesl_module_path.clone(),
            wgsl_entry_point: capsule.manifest.wgsl_entry_point.clone(),
            linked_source_hash: linked.source_hash.clone(),
            validation,
            vectors_passed: vectors_total,
            vectors_total,
            prov_was_attributed_to: capsule.manifest.prov_was_attributed_to.clone(),
            odrl_has_policy: capsule.manifest.odrl_has_policy.clone(),
        };

        self.by_si_entry
            .insert(capsule.manifest.si_entry_point.clone(), uri.clone());
        self.capsules.insert(
            uri,
            RegisteredCapsule {
                capsule,
                oracle,
                linked,
                report: report.clone(),
            },
        );
        Ok(report)
    }

    /// Evaluates a registered capsule with fail-closed `si:HonestyPolicy` input enforcement.
    pub fn evaluate_inputs(
        &self,
        instrument_uri: &str,
        inputs: &BTreeMap<String, f64>,
    ) -> Result<BTreeMap<String, f64>, SemanticCapsuleError> {
        let entry = self
            .capsules
            .get(instrument_uri)
            .ok_or_else(|| SemanticCapsuleError::UnknownCapsule(instrument_uri.to_string()))?;
        enforce_required_inputs(&entry.capsule.manifest, inputs)?;
        let outputs = (entry.oracle)(inputs)?;
        for (k, &v) in &outputs {
            if !v.is_finite() {
                return Err(SemanticCapsuleError::NonFiniteInput {
                    field: format!("output:{k}"),
                    value: v,
                });
            }
        }
        Ok(outputs)
    }

    pub fn get(&self, instrument_uri: &str) -> Option<&SemanticCapsule> {
        self.capsules.get(instrument_uri).map(|e| &e.capsule)
    }

    pub fn get_by_si_entry(&self, si_entry_point: &str) -> Option<&SemanticCapsule> {
        let uri = self.by_si_entry.get(si_entry_point)?;
        self.get(uri)
    }

    pub fn linked_wgsl(&self, instrument_uri: &str) -> Option<&str> {
        self.capsules
            .get(instrument_uri)
            .map(|e| e.linked.wgsl.as_str())
    }

    pub fn verification_report(&self, instrument_uri: &str) -> Option<&CapsuleVerificationReport> {
        self.capsules.get(instrument_uri).map(|e| &e.report)
    }

    pub fn len(&self) -> usize {
        self.capsules.len()
    }

    pub fn is_empty(&self) -> bool {
        self.capsules.is_empty()
    }
}

/// Fail-closed `si:HonestyPolicy` validator: rejects missing or non-finite `.m64`/`.emf` inputs.
pub fn enforce_required_inputs(
    manifest: &SemanticCapsuleManifest,
    inputs: &BTreeMap<String, f64>,
) -> Result<(), SemanticCapsuleError> {
    for field in &manifest.required_m64_fields {
        let Some(&value) = inputs.get(field) else {
            return Err(SemanticCapsuleError::MissingRequiredInput {
                domain: "m64",
                field: field.clone(),
            });
        };
        if !value.is_finite() {
            return Err(SemanticCapsuleError::NonFiniteInput {
                field: field.clone(),
                value,
            });
        }
    }
    for field in &manifest.required_emf_fields {
        let Some(&value) = inputs.get(field) else {
            return Err(SemanticCapsuleError::MissingRequiredInput {
                domain: "emf",
                field: field.clone(),
            });
        };
        if !value.is_finite() {
            return Err(SemanticCapsuleError::NonFiniteInput {
                field: field.clone(),
                value,
            });
        }
    }
    Ok(())
}
