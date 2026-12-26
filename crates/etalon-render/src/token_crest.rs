// Copyright (c) 2026 Timothy Charles Holborn. Licensed under CC BY-NC-ND 4.0 during active development, transitioning to finite-recoupment commercial licensing (https://github.com/mediaprophet/license — free for natural persons; preserving moral and material interests under UDHR Art. 27(2) and ICESCR Art. 15(1)(c)).

//! Pure render-plan descriptor for 64-crest `<= 8 MiB` portfolio rendering and watchdog fallback.

pub const PORTFOLIO_MAX_CRESTS: usize = 64;
pub const PORTFOLIO_GPU_MEMORY_BUDGET_BYTES: u32 = 8 * 1024 * 1024;
pub const PORTFOLIO_WATCHDOG_THRESHOLD_US: u32 = 2_000;
pub const PER_CREST_SCRATCH_BYTES: u32 = 32_768;
pub const TIER_B_MAX_CONTAINER_BYTES: u32 = 65_536;
pub const STEP_CAP_COMPACT_H0: u16 = 24;
pub const STEP_CAP_STANDARD_H2: u16 = 64;
pub const STEP_CAP_EXTENDED_H4: u16 = 128;
pub const MAX_LIPSCHITZ_Q8_8: u16 = 256;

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
    pub inline_sdf_thumb_64: [u8; 32],
    pub container_byte_len: u32,
    pub calm_reduced_motion: bool,
    pub anchor128_enabled: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TokenCrestRenderPlan {
    pub tier: CrestRenderTier,
    pub step_cap: u16,
    pub max_lipschitz_q8_8: u16,
    pub slot_count: u16,
    pub estimated_gpu_bytes: u32,
    pub within_8mib_budget: bool,
    pub watchdog_fallback_active: bool,
    pub watchdog_threshold_us: u32,
}

impl TokenCrestRenderPlan {
    pub const fn step_cap_for_tier(tier: CrestRenderTier) -> u16 {
        match tier {
            CrestRenderTier::MatteInlineThumb => 1,
            CrestRenderTier::Compact2D => STEP_CAP_COMPACT_H0,
            CrestRenderTier::StandardParallax => STEP_CAP_STANDARD_H2,
            CrestRenderTier::ExtendedVolumetric => STEP_CAP_EXTENDED_H4,
        }
    }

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
        let mut total_bytes: u32 = 0;
        let mut idx: usize = 0;
        while idx < slots.len() {
            let slot_bytes = if watchdog_fallback_active {
                4_096
            } else {
                let container = if slots[idx].container_byte_len > TIER_B_MAX_CONTAINER_BYTES {
                    TIER_B_MAX_CONTAINER_BYTES
                } else {
                    slots[idx].container_byte_len
                };
                container.saturating_add(PER_CREST_SCRATCH_BYTES)
            };
            total_bytes = total_bytes.saturating_add(slot_bytes);
            idx += 1;
        }
        let slot_count = if slots.len() > u16::MAX as usize {
            u16::MAX
        } else {
            slots.len() as u16
        };
        let within_8mib_budget = slots.len() <= PORTFOLIO_MAX_CRESTS
            && total_bytes <= PORTFOLIO_GPU_MEMORY_BUDGET_BYTES;
        Self {
            tier: effective_tier,
            step_cap: Self::step_cap_for_tier(effective_tier),
            max_lipschitz_q8_8: MAX_LIPSCHITZ_Q8_8,
            slot_count,
            estimated_gpu_bytes: total_bytes,
            within_8mib_budget,
            watchdog_fallback_active,
            watchdog_threshold_us: PORTFOLIO_WATCHDOG_THRESHOLD_US,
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
    fn portfolio_64_crests_under_8mib_and_watchdog_falls_back_to_matte_thumb() {
        let slot = TokenCrestSlot {
            preset: CrestPresetKind::OpenMedicineHelix,
            branch_q: 0,
            inline_sdf_thumb_64: [0x05; 32],
            container_byte_len: 65_536,
            calm_reduced_motion: true,
            anchor128_enabled: true,
        };
        let grid = [slot; PORTFOLIO_MAX_CRESTS];

        let active = TokenCrestRenderPlan::build(&grid, CrestRenderTier::StandardParallax, 1_450);
        assert_eq!(active.tier, CrestRenderTier::StandardParallax);
        assert_eq!(active.step_cap, 64);
        assert_eq!(active.slot_count, 64);
        assert!(active.estimated_gpu_bytes <= PORTFOLIO_GPU_MEMORY_BUDGET_BYTES);
        assert!(active.within_8mib_budget);
        assert!(!active.watchdog_fallback_active);

        let fallback = TokenCrestRenderPlan::build(&grid, CrestRenderTier::ExtendedVolumetric, 2_400);
        assert!(fallback.watchdog_fallback_active);
        assert_eq!(fallback.tier, CrestRenderTier::MatteInlineThumb);
        assert_eq!(fallback.step_cap, 1);
        assert!(fallback.within_8mib_budget);
        assert_eq!(fallback.matte_thumb_for_slot(&slot), [0x05; 32]);
    }
}
