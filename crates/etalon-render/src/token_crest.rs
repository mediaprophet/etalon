// Copyright (c) 2026 Timothy Charles Holborn. Licensed under CC BY-NC-ND 4.0 during active development, transitioning to finite-recoupment commercial licensing (https://github.com/mediaprophet/license — free for natural persons; preserving moral and material interests under UDHR Art. 27(2) and ICESCR Art. 15(1)(c)).

//! Pure render-plan descriptor for 64-crest `<= 8 MiB` portfolio rendering and watchdog fallback.

pub const PORTFOLIO_MAX_CRESTS: usize = 64;
pub const PORTFOLIO_GPU_MEMORY_BUDGET_BYTES: u32 = 8 * 1024 * 1024;
pub const PORTFOLIO_WATCHDOG_THRESHOLD_US: u32 = 2_000;
pub const PER_CREST_SCRATCH_BYTES: u32 = 32_768;
pub const TIER_B_MAX_CONTAINER_BYTES: u32 = 65_536;
pub const STEP_CAP_MATTE_H0: u16 = 1;
pub const STEP_CAP_COMPACT_H1: u16 = 24;
pub const STEP_CAP_STANDARD_H2: u16 = 64;
pub const STEP_CAP_EXTENDED_H3: u16 = 128;
pub const MAX_LIPSCHITZ_Q8_8: u16 = 256;
pub const MAX_HW_TIER: u8 = 5;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CrestPlanError {
    InvalidHwTier(u8),
    ContainerExceedsTierBMax { slot_index: usize, byte_len: u32, max_bytes: u32 },
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CrestPresetKind {
    SoftwareRecoupmentMedallion = 0x01,
    EsgContributionCrystal = 0x02,
    BioregionalStewardshipRipple = 0x03,
    FiscalEscrowSeal = 0x04,
    OpenMedicineHelix = 0x05,
    GuildPatronageEmblem = 0x06,
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CrestRenderTier {
    MatteInlineThumb = 0,
    Compact2D = 1,
    StandardParallax = 2,
    ExtendedVolumetric = 3,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TokenCrestSlot {
    pub preset: CrestPresetKind,
    pub branch_q: u8,
    /// 32B quantized 2D Fourier/SDF descriptor matching `qualia-token-media`'s `SemanticTokenCrestRef`.
    pub inline_sdf_thumb_64: [u8; 32],
    pub container_byte_len: u32,
    /// Capability indicator mirroring `ACCESS_FLAG_CALM_REDUCED_MOTION` (does not force global collapse).
    pub calm_reduced_motion: bool,
    pub anchor128_enabled: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TokenCrestRenderPlan {
    pub tier: CrestRenderTier,
    pub step_cap: u16,
    pub max_steps: u16,
    pub max_lipschitz_q8_8: u16,
    pub slot_count: u16,
    pub estimated_gpu_bytes: u32,
    pub within_8mib_budget: bool,
    pub watchdog_fallback_active: bool,
    pub watchdog_threshold_us: u32,
    pub branch_q: u8,
    /// Active calm-motion rendering (`true` only on H0, watchdog fallback, or explicit user preference).
    pub calm_reduced_motion: bool,
    /// True when every slot advertises calm-motion fallback capability.
    pub all_slots_calm_capable: bool,
    pub anchor128_enabled: bool,
    pub anchor128_slot_count: u16,
}

#[inline]
const fn min_u16(a: u16, b: u16) -> u16 {
    if a < b { a } else { b }
}

/// Maps a validated hardware profile tier (`0..=5`) to its bounded WGSL step cap
/// (`H0 = 1`, `H1 = 24`, `H2 = 64`, `H3..=H5 = 128`).
pub const fn max_steps_for_hw_tier(hw_tier: u8) -> Result<u16, CrestPlanError> {
    match hw_tier {
        0 => Ok(STEP_CAP_MATTE_H0),
        1 => Ok(STEP_CAP_COMPACT_H1),
        2 => Ok(STEP_CAP_STANDARD_H2),
        3..=5 => Ok(STEP_CAP_EXTENDED_H3),
        other => Err(CrestPlanError::InvalidHwTier(other)),
    }
}

/// Maps a validated hardware profile tier (`0..=5`) to its default [`CrestRenderTier`].
pub const fn default_render_tier_for_hw(hw_tier: u8) -> Result<CrestRenderTier, CrestPlanError> {
    match hw_tier {
        0 => Ok(CrestRenderTier::MatteInlineThumb),
        1 => Ok(CrestRenderTier::Compact2D),
        2 => Ok(CrestRenderTier::StandardParallax),
        3..=5 => Ok(CrestRenderTier::ExtendedVolumetric),
        other => Err(CrestPlanError::InvalidHwTier(other)),
    }
}

impl TokenCrestRenderPlan {
    pub const fn step_cap_for_tier(tier: CrestRenderTier) -> u16 {
        match tier {
            CrestRenderTier::MatteInlineThumb => STEP_CAP_MATTE_H0,
            CrestRenderTier::Compact2D => STEP_CAP_COMPACT_H1,
            CrestRenderTier::StandardParallax => STEP_CAP_STANDARD_H2,
            CrestRenderTier::ExtendedVolumetric => STEP_CAP_EXTENDED_H3,
        }
    }

    /// Builds a render plan directly for `hw_tier` (`0..=5`).
    ///
    /// `slot.calm_reduced_motion` indicates fallback capability rather than forcing portfolio-wide
    /// `max_steps = 1`; `max_steps = 1` applies only when `hw_tier == 0` or `prefer_calm_reduced_motion == true`.
    pub const fn build_for_tier(
        slots: &[TokenCrestSlot],
        hw_tier: u8,
        prefer_calm_reduced_motion: bool,
    ) -> Result<Self, CrestPlanError> {
        let tier = match default_render_tier_for_hw(hw_tier) {
            Ok(t) => t,
            Err(e) => return Err(e),
        };
        Self::build_inner(slots, tier, hw_tier, 0, prefer_calm_reduced_motion)
    }

    /// Builds a portfolio render plan enforcing `hw_tier <= 5` and rejecting containers above
    /// [`TIER_B_MAX_CONTAINER_BYTES`] without silently clamping byte counts.
    pub const fn build_checked(
        slots: &[TokenCrestSlot],
        requested_tier: CrestRenderTier,
        hw_tier: u8,
        last_frame_us: u32,
    ) -> Result<Self, CrestPlanError> {
        Self::build_inner(slots, requested_tier, hw_tier, last_frame_us, false)
    }

    const fn build_inner(
        slots: &[TokenCrestSlot],
        requested_tier: CrestRenderTier,
        hw_tier: u8,
        last_frame_us: u32,
        prefer_calm_reduced_motion: bool,
    ) -> Result<Self, CrestPlanError> {
        let hw_step_cap = match max_steps_for_hw_tier(hw_tier) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let watchdog_fallback_active = last_frame_us > PORTFOLIO_WATCHDOG_THRESHOLD_US;
        let calm_active = watchdog_fallback_active || hw_tier == 0 || prefer_calm_reduced_motion;
        let effective_tier = if watchdog_fallback_active || hw_tier == 0 {
            CrestRenderTier::MatteInlineThumb
        } else {
            requested_tier
        };
        let mut total_bytes: u64 = 0;
        let mut max_branch_q: u8 = 0;
        let mut all_calm_capable = !slots.is_empty();
        let mut anchor128_slot_count: u16 = 0;
        let mut idx: usize = 0;
        while idx < slots.len() {
            let slot = slots[idx];
            if slot.branch_q > max_branch_q { max_branch_q = slot.branch_q; }
            if !slot.calm_reduced_motion { all_calm_capable = false; }
            if slot.anchor128_enabled && anchor128_slot_count < u16::MAX {
                anchor128_slot_count += 1;
            }
            if !watchdog_fallback_active && slot.container_byte_len > TIER_B_MAX_CONTAINER_BYTES {
                return Err(CrestPlanError::ContainerExceedsTierBMax {
                    slot_index: idx,
                    byte_len: slot.container_byte_len,
                    max_bytes: TIER_B_MAX_CONTAINER_BYTES,
                });
            }
            let slot_bytes: u64 = if watchdog_fallback_active {
                4_096
            } else {
                (slot.container_byte_len as u64).saturating_add(PER_CREST_SCRATCH_BYTES as u64)
            };
            total_bytes = total_bytes.saturating_add(slot_bytes);
            idx += 1;
        }
        let slot_count = if slots.len() > u16::MAX as usize { u16::MAX } else { slots.len() as u16 };
        let estimated_gpu_bytes = if total_bytes > u32::MAX as u64 { u32::MAX } else { total_bytes as u32 };
        let tier_step_cap = Self::step_cap_for_tier(effective_tier);
        let bounded_steps = min_u16(tier_step_cap, hw_step_cap);
        let max_steps = if calm_active { 1 } else { bounded_steps };
        let within_8mib_budget = slots.len() <= PORTFOLIO_MAX_CRESTS
            && total_bytes <= PORTFOLIO_GPU_MEMORY_BUDGET_BYTES as u64;
        Ok(Self {
            tier: effective_tier,
            step_cap: tier_step_cap,
            max_steps,
            max_lipschitz_q8_8: MAX_LIPSCHITZ_Q8_8,
            slot_count,
            estimated_gpu_bytes,
            within_8mib_budget,
            watchdog_fallback_active,
            watchdog_threshold_us: PORTFOLIO_WATCHDOG_THRESHOLD_US,
            branch_q: max_branch_q,
            calm_reduced_motion: calm_active,
            all_slots_calm_capable: all_calm_capable,
            anchor128_enabled: anchor128_slot_count > 0,
            anchor128_slot_count,
        })
    }

    /// Non-fallible portfolio render plan using actual (unclamped) container lengths and
    /// `prefer_calm_reduced_motion = false`. Prefer [`Self::build_for_tier`] or
    /// [`Self::build_checked`] for explicit `hw_tier` control: without `hw_tier`, this builder
    /// caps `max_steps` at [`STEP_CAP_STANDARD_H2`] (`64`) and clamps over-budget plans
    /// (`!within_8mib_budget`) conservatively to [`STEP_CAP_MATTE_H0`] (`1`). Containers above
    /// [`TIER_B_MAX_CONTAINER_BYTES`] mark `within_8mib_budget = false`.
    pub const fn build(
        slots: &[TokenCrestSlot],
        requested_tier: CrestRenderTier,
        last_frame_us: u32,
    ) -> Self {
        let watchdog_fallback_active = last_frame_us > PORTFOLIO_WATCHDOG_THRESHOLD_US;
        let effective_tier = if watchdog_fallback_active {
            CrestRenderTier::MatteInlineThumb
        } else {
            requested_tier
        };
        let mut total_bytes: u64 = 0;
        let mut any_over_tier_b = false;
        let mut max_branch_q: u8 = 0;
        let mut all_calm_capable = !slots.is_empty();
        let mut anchor128_slot_count: u16 = 0;
        let mut idx: usize = 0;
        while idx < slots.len() {
            let slot = slots[idx];
            if slot.branch_q > max_branch_q { max_branch_q = slot.branch_q; }
            if !slot.calm_reduced_motion { all_calm_capable = false; }
            if slot.anchor128_enabled && anchor128_slot_count < u16::MAX {
                anchor128_slot_count += 1;
            }
            if slot.container_byte_len > TIER_B_MAX_CONTAINER_BYTES { any_over_tier_b = true; }
            let slot_bytes: u64 = if watchdog_fallback_active {
                4_096
            } else {
                (slot.container_byte_len as u64).saturating_add(PER_CREST_SCRATCH_BYTES as u64)
            };
            total_bytes = total_bytes.saturating_add(slot_bytes);
            idx += 1;
        }
        let slot_count = if slots.len() > u16::MAX as usize { u16::MAX } else { slots.len() as u16 };
        let estimated_gpu_bytes = if total_bytes > u32::MAX as u64 { u32::MAX } else { total_bytes as u32 };
        let tier_step_cap = Self::step_cap_for_tier(effective_tier);
        let within_8mib_budget = !any_over_tier_b
            && slots.len() <= PORTFOLIO_MAX_CRESTS
            && total_bytes <= PORTFOLIO_GPU_MEMORY_BUDGET_BYTES as u64;
        let max_steps = if watchdog_fallback_active || !within_8mib_budget {
            STEP_CAP_MATTE_H0
        } else {
            min_u16(tier_step_cap, STEP_CAP_STANDARD_H2)
        };
        Self {
            tier: effective_tier,
            step_cap: tier_step_cap,
            max_steps,
            max_lipschitz_q8_8: MAX_LIPSCHITZ_Q8_8,
            slot_count,
            estimated_gpu_bytes,
            within_8mib_budget,
            watchdog_fallback_active,
            watchdog_threshold_us: PORTFOLIO_WATCHDOG_THRESHOLD_US,
            branch_q: max_branch_q,
            calm_reduced_motion: watchdog_fallback_active,
            all_slots_calm_capable: all_calm_capable,
            anchor128_enabled: anchor128_slot_count > 0,
            anchor128_slot_count,
        }
    }

    #[inline]
    pub const fn matte_thumb_for_slot(&self, slot: &TokenCrestSlot) -> [u8; 32] {
        slot.inline_sdf_thumb_64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn portfolio_64_crests_render_full_tier_without_calm_collapse() {
        let slot = TokenCrestSlot {
            preset: CrestPresetKind::OpenMedicineHelix,
            branch_q: 1,
            inline_sdf_thumb_64: [0x05; 32],
            container_byte_len: 65_536,
            calm_reduced_motion: true,
            anchor128_enabled: true,
        };
        let grid = [slot; PORTFOLIO_MAX_CRESTS];

        let h0 = TokenCrestRenderPlan::build_for_tier(&grid, 0, false).unwrap();
        assert_eq!((h0.tier, h0.max_steps, h0.calm_reduced_motion), (CrestRenderTier::MatteInlineThumb, 1, true));
        let h1 = TokenCrestRenderPlan::build_for_tier(&grid, 1, false).unwrap();
        assert_eq!((h1.tier, h1.max_steps, h1.calm_reduced_motion, h1.all_slots_calm_capable), (CrestRenderTier::Compact2D, 24, false, true));
        let h2 = TokenCrestRenderPlan::build_for_tier(&grid, 2, false).unwrap();
        assert_eq!((h2.tier, h2.max_steps, h2.calm_reduced_motion, h2.within_8mib_budget), (CrestRenderTier::StandardParallax, 64, false, true));
        let h3 = TokenCrestRenderPlan::build_for_tier(&grid, 3, false).unwrap();
        assert_eq!((h3.tier, h3.max_steps, h3.calm_reduced_motion, h3.within_8mib_budget), (CrestRenderTier::ExtendedVolumetric, 128, false, true));
        let h3_calm = TokenCrestRenderPlan::build_for_tier(&grid, 3, true).unwrap();
        assert_eq!((h3_calm.tier, h3_calm.max_steps, h3_calm.calm_reduced_motion), (CrestRenderTier::ExtendedVolumetric, 1, true));

        let active = TokenCrestRenderPlan::build(&grid, CrestRenderTier::StandardParallax, 1_450);
        assert_eq!((active.tier, active.step_cap, active.max_steps), (CrestRenderTier::StandardParallax, 64, 64));
        assert!(!active.calm_reduced_motion && active.all_slots_calm_capable);
        assert!(active.anchor128_enabled && active.anchor128_slot_count == 64 && active.within_8mib_budget);

        let fallback = TokenCrestRenderPlan::build(&grid, CrestRenderTier::ExtendedVolumetric, 2_400);
        assert!(fallback.watchdog_fallback_active && fallback.calm_reduced_motion);
        assert_eq!((fallback.tier, fallback.step_cap, fallback.max_steps), (CrestRenderTier::MatteInlineThumb, 1, 1));
        assert_eq!(fallback.matte_thumb_for_slot(&slot), [0x05; 32]);
    }

    #[test]
    fn rejects_invalid_hw_tier_and_never_clamps_oversized_container() {
        assert_eq!(max_steps_for_hw_tier(0), Ok(1));
        assert_eq!(max_steps_for_hw_tier(1), Ok(24));
        assert_eq!(max_steps_for_hw_tier(2), Ok(64));
        assert_eq!(max_steps_for_hw_tier(3), Ok(128));
        assert_eq!(max_steps_for_hw_tier(5), Ok(128));
        assert_eq!(max_steps_for_hw_tier(6), Err(CrestPlanError::InvalidHwTier(6)));
        assert_eq!(max_steps_for_hw_tier(255), Err(CrestPlanError::InvalidHwTier(255)));

        let dynamic = TokenCrestSlot {
            preset: CrestPresetKind::EsgContributionCrystal,
            branch_q: 0,
            inline_sdf_thumb_64: [0x02; 32],
            container_byte_len: 32_768,
            calm_reduced_motion: false,
            anchor128_enabled: false,
        };
        let clamped_hw = TokenCrestRenderPlan::build_checked(&[dynamic], CrestRenderTier::ExtendedVolumetric, 1, 500).unwrap();
        assert_eq!((clamped_hw.step_cap, clamped_hw.max_steps, clamped_hw.anchor128_enabled), (128, 24, false));
        assert_eq!(TokenCrestRenderPlan::build_checked(&[dynamic], CrestRenderTier::ExtendedVolumetric, 6, 500), Err(CrestPlanError::InvalidHwTier(6)));

        let oversized = TokenCrestSlot { container_byte_len: TIER_B_MAX_CONTAINER_BYTES + 1, ..dynamic };
        let honest = TokenCrestRenderPlan::build(&[oversized], CrestRenderTier::Compact2D, 500);
        assert!(!honest.within_8mib_budget);
        assert_eq!(honest.max_steps, STEP_CAP_MATTE_H0);
        assert_eq!(honest.estimated_gpu_bytes, TIER_B_MAX_CONTAINER_BYTES + 1 + PER_CREST_SCRATCH_BYTES);
        let capped = TokenCrestRenderPlan::build(&[dynamic], CrestRenderTier::ExtendedVolumetric, 500);
        assert_eq!((capped.step_cap, capped.max_steps), (STEP_CAP_EXTENDED_H3, STEP_CAP_STANDARD_H2));
        assert_eq!(
            TokenCrestRenderPlan::build_checked(&[oversized], CrestRenderTier::Compact2D, 3, 500),
            Err(CrestPlanError::ContainerExceedsTierBMax { slot_index: 0, byte_len: TIER_B_MAX_CONTAINER_BYTES + 1, max_bytes: TIER_B_MAX_CONTAINER_BYTES })
        );
    }
}
