//! Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.
//! `#![no_std]`-compatible Anvil capability profile and L1 I-cache instruction-weight guard.

use anvil_gpu::{AnvilHwProfile, AnvilPipelineOverrides, SpecializerHints};
use serde::{Deserialize, Serialize};

pub const ANVIL_PROFILE_TAG: [u8; 8] = *b"ANVLPRF1";
pub const MIN_L1_ICACHE_BYTES: u32 = 32_768;
pub const MAX_L1_ICACHE_BYTES: u32 = 65_536;
pub const INSTRUCTION_WEIGHT_BYTES_PER_UNIT: u32 = 8;

const FLAG_SUBGROUP_MATRIX: u8 = 1 << 0;
const FLAG_COOPMAT: u8 = 1 << 1;
const FLAG_F16: u8 = 1 << 2;

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct AnvilCapabilityProfile {
    pub subgroup_width: u16,
    pub has_subgroup_matrix: bool,
    pub has_coopmat: bool,
    pub has_f16: bool,
    pub slm_bytes: u32,
    pub tbdr_tile_budget: u32,
    pub max_vgprs_per_thread: u16,
    pub l1_icache_bytes: u32,
}

impl AnvilCapabilityProfile {
    pub const fn webgpu_baseline() -> Self {
        Self {
            subgroup_width: 16,
            has_subgroup_matrix: false,
            has_coopmat: false,
            has_f16: false,
            slm_bytes: 16_384,
            tbdr_tile_budget: 0,
            max_vgprs_per_thread: 32,
            l1_icache_bytes: MIN_L1_ICACHE_BYTES,
        }
    }

    pub const fn rdna_class() -> Self {
        Self {
            subgroup_width: 32,
            has_subgroup_matrix: true,
            has_coopmat: true,
            has_f16: true,
            slm_bytes: 65_536,
            tbdr_tile_budget: 0,
            max_vgprs_per_thread: 64,
            l1_icache_bytes: MIN_L1_ICACHE_BYTES,
        }
    }

    pub const fn adreno_tbdr() -> Self {
        Self {
            subgroup_width: 16,
            has_subgroup_matrix: false,
            has_coopmat: false,
            has_f16: true,
            slm_bytes: 16_384,
            tbdr_tile_budget: 1_048_576,
            max_vgprs_per_thread: 48,
            l1_icache_bytes: MIN_L1_ICACHE_BYTES,
        }
    }

    pub const fn apple_class() -> Self {
        Self {
            subgroup_width: 32,
            has_subgroup_matrix: true,
            has_coopmat: false,
            has_f16: true,
            slm_bytes: 32_768,
            tbdr_tile_budget: 4_194_304,
            max_vgprs_per_thread: 64,
            l1_icache_bytes: MAX_L1_ICACHE_BYTES,
        }
    }

    pub const fn from_hw_profile(hw: AnvilHwProfile) -> Self {
        match hw {
            AnvilHwProfile::H0WasmWebGl2 => Self::webgpu_baseline(),
            AnvilHwProfile::H1MobileWebGpu => Self::adreno_tbdr(),
            AnvilHwProfile::H2DesktopIgpu => Self {
                subgroup_width: 16,
                has_subgroup_matrix: false,
                has_coopmat: false,
                has_f16: true,
                slm_bytes: 32_768,
                tbdr_tile_budget: 524_288,
                max_vgprs_per_thread: 48,
                l1_icache_bytes: MIN_L1_ICACHE_BYTES,
            },
            AnvilHwProfile::H3DesktopDgpu => Self {
                subgroup_width: 32,
                has_subgroup_matrix: false,
                has_coopmat: false,
                has_f16: true,
                slm_bytes: 49_152,
                tbdr_tile_budget: 0,
                max_vgprs_per_thread: 64,
                l1_icache_bytes: MIN_L1_ICACHE_BYTES,
            },
            AnvilHwProfile::H4WorkstationCoop => Self::rdna_class(),
            AnvilHwProfile::H5ExhibitionCinema | AnvilHwProfile::H6MultiDisplay => Self {
                subgroup_width: 32,
                has_subgroup_matrix: true,
                has_coopmat: true,
                has_f16: true,
                slm_bytes: 65_536,
                tbdr_tile_budget: 0,
                max_vgprs_per_thread: 96,
                l1_icache_bytes: MAX_L1_ICACHE_BYTES,
            },
        }
    }

    pub const fn from_anvil_overrides(overrides: &AnvilPipelineOverrides) -> Self {
        let mut profile = Self::from_hw_profile(overrides.anvil_hw_profile);
        if overrides.simd_subgroup_width > 0 {
            profile.subgroup_width = overrides.simd_subgroup_width;
        }
        profile.has_coopmat = overrides.use_coop_matrix;
        profile.has_subgroup_matrix = profile.has_subgroup_matrix || overrides.use_coop_matrix;
        profile
    }

    pub const fn from_specializer_hints(hints: SpecializerHints, hw: AnvilHwProfile) -> Self {
        let mut profile = Self::from_hw_profile(hw);
        if hints.simd_width > 0 {
            profile.subgroup_width = hints.simd_width;
        }
        profile.has_coopmat = hints.use_coop_matrix;
        profile.has_subgroup_matrix = profile.has_subgroup_matrix || hints.use_coop_matrix;
        profile
    }

    pub fn from_pci(vendor_id: u16, device_id: u16) -> Self {
        let overrides = AnvilPipelineOverrides::from_pci(
            vendor_id,
            device_id,
            anvil_gpu::AssuranceClass::A1RealtimeDeterministic,
            anvil_gpu::EmfSinkOverride::Sink0TristimulusDisplayHdr,
        );
        Self::from_anvil_overrides(&overrides)
    }

    pub const fn is_valid(&self) -> bool {
        self.subgroup_width > 0
            && self.subgroup_width.is_power_of_two()
            && self.slm_bytes > 0
            && self.max_vgprs_per_thread > 0
            && self.l1_icache_bytes > 0
    }

    pub const fn effective_l1_icache_bytes(&self) -> u32 {
        if self.l1_icache_bytes < MIN_L1_ICACHE_BYTES {
            MIN_L1_ICACHE_BYTES
        } else if self.l1_icache_bytes > MAX_L1_ICACHE_BYTES {
            MAX_L1_ICACHE_BYTES
        } else {
            self.l1_icache_bytes
        }
    }

    pub const fn instruction_weight_budget(&self) -> InstructionWeightBudget {
        InstructionWeightBudget::for_profile(self)
    }

    pub const fn canonical_bytes(&self) -> [u8; 32] {
        let mut out = [0u8; 32];
        let mut i = 0usize;
        while i < 8 {
            out[i] = ANVIL_PROFILE_TAG[i];
            i += 1;
        }
        let sw = self.subgroup_width.to_le_bytes();
        out[8] = sw[0];
        out[9] = sw[1];
        let mut flags = 0u8;
        if self.has_subgroup_matrix {
            flags |= FLAG_SUBGROUP_MATRIX;
        }
        if self.has_coopmat {
            flags |= FLAG_COOPMAT;
        }
        if self.has_f16 {
            flags |= FLAG_F16;
        }
        out[10] = flags;
        out[11] = 0;
        let slm = self.slm_bytes.to_le_bytes();
        out[12] = slm[0];
        out[13] = slm[1];
        out[14] = slm[2];
        out[15] = slm[3];
        let tbdr = self.tbdr_tile_budget.to_le_bytes();
        out[16] = tbdr[0];
        out[17] = tbdr[1];
        out[18] = tbdr[2];
        out[19] = tbdr[3];
        let vgprs = self.max_vgprs_per_thread.to_le_bytes();
        out[20] = vgprs[0];
        out[21] = vgprs[1];
        out[22] = 0;
        out[23] = 0;
        let icache = self.l1_icache_bytes.to_le_bytes();
        out[24] = icache[0];
        out[25] = icache[1];
        out[26] = icache[2];
        out[27] = icache[3];
        out
    }

    pub fn hash_profile_bytes(&self) -> [u8; 32] {
        let mut hasher = blake3::Hasher::new();
        hasher.update(&self.canonical_bytes());
        *hasher.finalize().as_bytes()
    }
}

impl Default for AnvilCapabilityProfile {
    fn default() -> Self {
        Self::webgpu_baseline()
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LoweringFallback {
    None,
    InhibitInlining,
    PreserveSubroutines,
    Tier2OverrideDynamicLoop,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct InstructionWeightDecision {
    pub estimated_units: u32,
    pub max_weight_units: u32,
    pub allow_inlining: bool,
    pub preserve_subroutines: bool,
    pub icache_guard_triggered: bool,
    pub fallback: LoweringFallback,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct InstructionWeightBudget {
    pub l1_icache_bytes: u32,
    pub max_weight_units: u32,
    pub inline_limit_units: u32,
}

impl InstructionWeightBudget {
    pub const fn for_icache_bytes(raw_bytes: u32) -> Self {
        let clamped = if raw_bytes < MIN_L1_ICACHE_BYTES {
            MIN_L1_ICACHE_BYTES
        } else if raw_bytes > MAX_L1_ICACHE_BYTES {
            MAX_L1_ICACHE_BYTES
        } else {
            raw_bytes
        };
        let total_slots = clamped / INSTRUCTION_WEIGHT_BYTES_PER_UNIT;
        let max_weight_units = (total_slots / 4) * 3;
        let inline_limit_units = max_weight_units / 4;
        Self {
            l1_icache_bytes: clamped,
            max_weight_units,
            inline_limit_units,
        }
    }

    pub const fn for_profile(profile: &AnvilCapabilityProfile) -> Self {
        Self::for_icache_bytes(profile.effective_l1_icache_bytes())
    }

    pub const fn with_limits(
        l1_icache_bytes: u32,
        max_weight_units: u32,
        inline_limit_units: u32,
    ) -> Self {
        let clamped = if l1_icache_bytes < MIN_L1_ICACHE_BYTES {
            MIN_L1_ICACHE_BYTES
        } else if l1_icache_bytes > MAX_L1_ICACHE_BYTES {
            MAX_L1_ICACHE_BYTES
        } else {
            l1_icache_bytes
        };
        let hard_max = clamped / INSTRUCTION_WEIGHT_BYTES_PER_UNIT;
        let safe_max = if max_weight_units > hard_max {
            hard_max
        } else {
            max_weight_units
        };
        let safe_inline = if inline_limit_units > safe_max {
            safe_max
        } else {
            inline_limit_units
        };
        Self {
            l1_icache_bytes: clamped,
            max_weight_units: safe_max,
            inline_limit_units: safe_inline,
        }
    }

    pub const fn clamped(self) -> Self {
        Self::with_limits(
            self.l1_icache_bytes,
            self.max_weight_units,
            self.inline_limit_units,
        )
    }

    pub const fn evaluate(&self, estimated_units: u32) -> InstructionWeightDecision {
        let this = self.clamped();
        if estimated_units > this.max_weight_units {
            InstructionWeightDecision {
                estimated_units,
                max_weight_units: this.max_weight_units,
                allow_inlining: false,
                preserve_subroutines: true,
                icache_guard_triggered: true,
                fallback: LoweringFallback::Tier2OverrideDynamicLoop,
            }
        } else if estimated_units > this.inline_limit_units {
            InstructionWeightDecision {
                estimated_units,
                max_weight_units: this.max_weight_units,
                allow_inlining: false,
                preserve_subroutines: true,
                icache_guard_triggered: false,
                fallback: LoweringFallback::InhibitInlining,
            }
        } else {
            InstructionWeightDecision {
                estimated_units,
                max_weight_units: this.max_weight_units,
                allow_inlining: true,
                preserve_subroutines: false,
                icache_guard_triggered: false,
                fallback: LoweringFallback::None,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn presets_are_valid_and_distinctly_hashed() {
        let presets = [
            AnvilCapabilityProfile::webgpu_baseline(),
            AnvilCapabilityProfile::adreno_tbdr(),
            AnvilCapabilityProfile::apple_class(),
            AnvilCapabilityProfile::rdna_class(),
        ];
        for (i, a) in presets.iter().enumerate() {
            assert!(a.is_valid());
            assert_eq!(a.hash_profile_bytes(), a.hash_profile_bytes());
            for b in presets.iter().skip(i + 1) {
                assert_ne!(a.hash_profile_bytes(), b.hash_profile_bytes());
            }
        }
    }

    #[test]
    fn bridges_anvil_pipeline_overrides() {
        let ov = AnvilPipelineOverrides::for_profile(AnvilHwProfile::H4WorkstationCoop);
        let p = AnvilCapabilityProfile::from_anvil_overrides(&ov);
        assert!(p.is_valid());
        assert!(p.has_coopmat);
        assert!(p.has_subgroup_matrix);
        assert_eq!(p.subgroup_width, ov.simd_subgroup_width);

        let h0 = AnvilPipelineOverrides::for_profile(AnvilHwProfile::H0WasmWebGl2);
        let p0 = AnvilCapabilityProfile::from_anvil_overrides(&h0);
        assert!(!p0.has_coopmat);
        assert!(!p0.has_f16);
    }

    #[test]
    fn icache_budget_clamps_and_guards() {
        let small = InstructionWeightBudget::for_icache_bytes(1024);
        assert_eq!(small.l1_icache_bytes, MIN_L1_ICACHE_BYTES);
        assert_eq!(small.max_weight_units, 3_072);
        assert_eq!(small.inline_limit_units, 768);

        let large = InstructionWeightBudget::for_icache_bytes(1_000_000);
        assert_eq!(large.l1_icache_bytes, MAX_L1_ICACHE_BYTES);
        assert_eq!(large.max_weight_units, 6_144);

        let ok = small.evaluate(100);
        assert!(ok.allow_inlining);
        assert!(!ok.icache_guard_triggered);
        assert_eq!(ok.fallback, LoweringFallback::None);

        let mid = small.evaluate(1_024);
        assert!(!mid.allow_inlining);
        assert!(mid.preserve_subroutines);
        assert!(!mid.icache_guard_triggered);
        assert_eq!(mid.fallback, LoweringFallback::InhibitInlining);

        let over = small.evaluate(4_096);
        assert!(!over.allow_inlining);
        assert!(over.preserve_subroutines);
        assert!(over.icache_guard_triggered);
        assert_eq!(over.fallback, LoweringFallback::Tier2OverrideDynamicLoop);

        let capped = InstructionWeightBudget::with_limits(32_768, u32::MAX, u32::MAX);
        assert_eq!(capped.l1_icache_bytes, 32_768);
        assert_eq!(
            capped.max_weight_units,
            32_768 / INSTRUCTION_WEIGHT_BYTES_PER_UNIT
        );
        assert_eq!(capped.inline_limit_units, capped.max_weight_units);
        let forced = capped.evaluate(capped.max_weight_units + 1);
        assert!(forced.icache_guard_triggered);
        assert_eq!(forced.fallback, LoweringFallback::Tier2OverrideDynamicLoop);
    }
}
